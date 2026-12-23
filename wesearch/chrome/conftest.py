"""Disposable Chrome profiles with the wesearch extension, for acceptance tests.

Each profile is a fresh user data directory: the unpacked extension is loaded
over a DevTools pipe (branded Chrome ignores ``--load-extension``), the native
host is registered in the profile's own ``NativeMessagingHosts``, and the test
plays the user by clicking the extension's own controls. No real profile,
cookie, or history is read or written.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, NotRequired, TypedDict, override

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time

from treekle import PlainTree, from_plain, json_dumps, json_loads

import pytest

from wesearch import browser
from wesearch.chrome import bridge, host
from wesearch.chrome.capture import chrome_executable


_CWD: Final[Path] = Path(__file__).resolve().parent

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from socketserver import BaseServer

    from wesearch.fetch.types import FetchSession


__all__ = ["ChromeProfile", "Site", "chrome_profile", "site"]

_EXTENSION = _CWD / "extension"


class ChromeProfile:
    """A disposable Chrome profile driven over DevTools, the user's hands.

    Args:
      directory: The fresh user data directory.
      display: An X display of the test's own, for a headed Chrome; empty runs
        Chrome headless. Never the person's display.
      labs: ``chrome://flags`` entries to enable, as ``name@1``.
      incognito: Allow the extension in private windows, as a person may in
        chrome://extensions.

    """

    def __init__(
        self,
        directory: Path,
        *,
        display: str,
        labs: tuple[str, ...] = (),
        incognito: bool = False,
    ) -> None:
        executable = chrome_executable()
        if executable is None:
            pytest.skip("No Chrome outside snap, and no Chrome for Testing.")
        self.executable = executable
        self.directory = directory
        self.display = display
        self.downloads = directory / "Downloads"
        host.install(user_data_dir=directory)
        # Without this, Chrome saves into the person's own ~/Downloads.
        (directory / "Default").mkdir(parents=True)
        (directory / "Default" / "Preferences").write_text(
            json_dumps(
                {
                    "download": {
                        "default_directory": str(self.downloads),
                        "prompt_for_download": False,
                    },
                },
            ),
        )
        (directory / "Local State").write_text(
            json_dumps({"browser": {"enabled_labs_experiments": list(labs)}}),
        )
        self.incognito = incognito
        self._start()
        self.extension_id = self._load()
        if self.extension_id != host.EXTENSION_ID:
            raise ValueError(
                f"Extension loaded as {self.extension_id}, not {host.EXTENSION_ID}.",
            )

    def restart(self) -> None:
        """Quit Chrome and start it again on the same profile, as a person would."""
        self.close()
        self._start()
        # Chrome forgets an extension loaded over DevTools when it quits (one a
        # person loads in chrome://extensions stays); its storage stays either way.
        self._load()

    def _load(self) -> str:
        loaded = self.send(
            "Extensions.loadUnpacked",
            {"path": str(_EXTENSION), "enableInIncognito": self.incognito},
        )
        return str(loaded["id"])

    def _start(self) -> None:
        chrome_reads, to_chrome = os.pipe()
        from_chrome, chrome_writes = os.pipe()

        def wire() -> None:
            os.dup2(chrome_reads, 3)
            os.dup2(chrome_writes, 4)

        log = (self.directory.parent / f"{self.directory.name}.log").open("ab")
        self._process = subprocess.Popen(  # noqa: S603 -- A test Chrome on a fresh profile.
            [
                self.executable,
                f"--user-data-dir={self.directory}",
                "--remote-debugging-pipe",
                "--enable-unsafe-extension-debugging",
                *(("--ozone-platform=x11",) if self.display else ("--headless=new",)),
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-sync",
                "--password-store=basic",
                "--use-mock-keychain",
                "about:blank",
            ],
            pass_fds=(3, 4),
            preexec_fn=wire,  # noqa: PLW1509 -- Only dup2 runs before exec.
            env={**os.environ, "DISPLAY": self.display},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log,
        )
        log.close()
        os.close(chrome_reads)
        os.close(chrome_writes)
        self._out = to_chrome
        self._in = from_chrome
        self._ids = iter(range(1, 1 << 30))
        self._replies: dict[int, queue.Queue[_Reply]] = {}
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        self._popup = ""

    def send(
        self,
        method: str,
        params: Mapping[str, PlainTree] | None = None,
        *,
        session: str = "",
        timeout_sec: float = 20,
    ) -> dict[str, PlainTree]:
        """Run one DevTools command; return its result."""
        number = next(self._ids)
        reply: queue.Queue[_Reply] = queue.Queue()
        with self._lock:
            self._replies[number] = reply
        message: dict[str, PlainTree] = {
            "id": number,
            "method": method,
            "params": dict(params or {}),
        }
        if session:
            message["sessionId"] = session
        data = json_dumps(message).encode() + b"\0"
        while data:
            data = data[os.write(self._out, data) :]
        answer = reply.get(timeout=timeout_sec)
        if "error" in answer:
            raise RuntimeError(f"{method}: {answer['error']}")
        return answer.get("result", {})

    def tab(self, url: str) -> None:
        """Open ``url`` in a new tab the user owns, as a person would: unattached."""
        self.send("Target.createTarget", {"url": url})

    def page(self, url: str) -> str:
        """Open ``url`` in a new tab the user owns; return its DevTools session."""
        target = self.send("Target.createTarget", {"url": url})["targetId"]
        return str(
            self.send("Target.attachToTarget", {"targetId": target, "flatten": True})[
                "sessionId"
            ],
        )

    def allow(self, session: FetchSession, origin: str) -> None:
        """Have ``session`` ask for ``origin``; approve it in Chrome as the user."""
        with pytest.raises(browser.BrowserError, match="awaits approval"):
            browser.browser("open", url=f"{origin}/", session=session)
        self.click(f"approve:{origin}")

    def in_extension(self, expression: str) -> PlainTree:
        """Evaluate ``expression`` in the extension's own page, as Chrome sees it."""
        return self.evaluate(self.popup(), expression)

    def attached(self) -> list[str]:
        """Return the URLs of the pages a debugger is attached to."""
        return from_plain(
            self.in_extension(
                # The test's own DevTools pipe holds the controls page.
                "chrome.debugger.getTargets().then(t => t.filter(x => x.attached"
                " && x.type === 'page' && !x.url.startsWith('chrome-extension:'))"
                ".map(x => x.url))",
            ),
            list[str],
        )

    def tab_count(self) -> int:
        """Return how many tabs the profile has open."""
        return from_plain(
            self.in_extension("chrome.tabs.query({}).then(t => t.length)"),
            int,
        )

    def page_urls(self) -> list[str]:
        """Return the URL each open page has committed."""
        targets = from_plain(
            self.send("Target.getTargets")["targetInfos"],
            list[_Target],
        )
        return [target["url"] for target in targets if target["type"] == "page"]

    def attach(self, url: str) -> str:
        """Return a DevTools session on the open page at ``url``: the user's view."""
        targets = from_plain(
            self.send("Target.getTargets")["targetInfos"],
            list[_Target],
        )
        (target,) = [t for t in targets if t["type"] == "page" and t["url"] == url]
        return str(
            self.send(
                "Target.attachToTarget",
                {"targetId": target["targetId"], "flatten": True},
            )["sessionId"],
        )

    def message(self, message: Mapping[str, PlainTree]) -> dict[str, PlainTree]:
        """Send the extension's controls ``message``, as one of its buttons would."""
        return from_plain(
            self.evaluate(
                self.popup(),
                f"chrome.runtime.sendMessage({json_dumps(dict(message))})",
            ),
            dict[str, PlainTree],
        )

    def choose_files(self, request: int, paths: list[Path]) -> None:
        """Choose ``paths`` in an upload request's file chooser, then send them."""
        popup = self.popup()
        selector = json.dumps(f"input[name='files:{request}']")
        self.wait(
            lambda: (
                self.evaluate(popup, f"Boolean(document.querySelector({selector}))")
                is True
            ),
        )
        document = self.send("DOM.getDocument", session=popup)
        root = from_plain(document["root"], _Node)["nodeId"]
        node = self.send(
            "DOM.querySelector",
            {"nodeId": root, "selector": f"input[name='files:{request}']"},
            session=popup,
        )["nodeId"]
        self.send(
            "DOM.setFileInputFiles",
            {"files": [str(p) for p in paths], "nodeId": node},
            session=popup,
        )
        self.evaluate(
            popup,
            f"document.querySelector(\"button[name='upload:{request}']\").click(); true",
        )

    def evaluate(self, session: str, expression: str) -> PlainTree:
        """Evaluate ``expression`` in a page, awaiting a promise; return its value."""
        result = self.send(
            "Runtime.evaluate",
            {"expression": expression, "awaitPromise": True, "returnByValue": True},
            session=session,
        )
        if "exceptionDetails" in result:
            raise ValueError(result)
        return from_plain(result["result"], _Evaluated).get("value")

    def popup(self) -> str:
        """Return the session of the extension's controls, opened once in a tab."""
        if not self._popup:
            self._popup = self.page(
                f"chrome-extension://{self.extension_id}/popup.html",
            )
            # A new target answers from about:blank until the popup commits.
            loaded = (
                "location.protocol === 'chrome-extension:'"
                " && document.readyState === 'complete'"
            )
            self.wait(lambda: self.evaluate(self._popup, loaded) is True)
        return self._popup

    def status(self) -> dict[str, PlainTree]:
        """Return what the extension's controls show."""
        return from_plain(
            self.evaluate(self.popup(), "chrome.runtime.sendMessage({cmd: 'status'})"),
            dict[str, PlainTree],
        )

    def click(self, name: str) -> None:
        """Click the extension control named ``name``, as the user would."""
        selector = json.dumps(f"button[name={json.dumps(name)}]")
        script = (
            "chrome.runtime.sendMessage({cmd: 'status'}).then(render).then(() => {"
            f" const b = document.querySelector({selector});"
            " if (!b) return false; b.click(); return true; })"
        )
        self.wait(lambda: self.evaluate(self.popup(), script) is True)

    def connect(self, label: str) -> str:
        """Pair the profile under ``label``; return its profile id."""
        popup = self.popup()
        self.evaluate(
            popup,
            f"document.getElementById('label').value = {json.dumps(label)}; "
            "document.getElementById('connect').click(); true",
        )
        try:
            self.wait(lambda: _paired(self))
        except AssertionError as error:
            raise AssertionError(f"Pairing failed: {self.status()}") from error
        return str(self.status()["profile"])

    def wait(self, ready: Callable[[], bool], *, timeout_sec: float = 15) -> None:
        """Poll ``ready`` until it holds."""
        deadline = time.monotonic() + timeout_sec
        while not ready():
            if time.monotonic() > deadline:
                raise AssertionError("Chrome did not reach the expected state.")
            time.sleep(0.05)  # house-ignore[sleep] -- Chrome signals none of these.

    def close(self) -> None:
        """Stop Chrome."""
        self._process.terminate()
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        os.close(self._out)
        self._reader.join(timeout=5)
        os.close(self._in)

    def _read(self) -> None:
        buffer = bytearray()
        while chunk := os.read(self._in, 1 << 16):
            buffer.extend(chunk)
            while (end := buffer.find(0)) >= 0:
                message = json_loads(bytes(buffer[:end]), _Reply)
                del buffer[: end + 1]
                with self._lock:
                    reply = self._replies.pop(message.get("id", 0), None)
                if reply is not None:
                    reply.put(message)


class _Reply(TypedDict):
    """A DevTools message: a command's reply carries its ``id``; events none."""

    id: NotRequired[int]
    result: NotRequired[dict[str, PlainTree]]
    error: NotRequired[PlainTree]


class _Evaluated(TypedDict):
    value: NotRequired[PlainTree]


class _Target(TypedDict):
    targetId: str
    type: str
    url: str


class _Node(TypedDict):
    nodeId: int


def _paired(profile: ChromeProfile) -> bool:
    """Whether the profile's host advertises it: the bridge is up end to end."""
    shown = profile.status()
    return shown.get("status") == "connected" and any(
        p.profile == shown.get("profile") for p in bridge.paired_profiles()
    )


@dataclass(slots=True, kw_only=True)
class Site:
    """A fixture origin that records every request it receives.

    Attributes:
      origin: ``http://127.0.0.1:<port>``.
      requests: ``(path, headers)`` of each request, in order.
      pages: Status, headers, and body for each path.
      routes: For each path, what answers a request's headers, when a page
        depends on them (a cookie) or takes time.

    """

    origin: str
    requests: list[tuple[str, dict[str, str]]] = field(default_factory=list)
    pages: dict[str, tuple[int, dict[str, str], bytes]] = field(default_factory=dict)
    routes: dict[str, Callable[[dict[str, str]], tuple[int, dict[str, str], bytes]]] = (
        field(default_factory=dict)
    )

    def paths(self) -> list[str]:
        """Return the requested paths, favicon requests aside."""
        return [path for path, _ in self.requests if path != "/favicon.ico"]


class _Handler(BaseHTTPRequestHandler):
    sites: ClassVar[dict[BaseServer, Site]] = {}

    def do_GET(self) -> None:
        site = self.sites[self.server]
        received = {k.lower(): v for k, v in self.headers.items()}
        site.requests.append((self.path, received))
        path = self.path.split("?")[0]
        route = site.routes.get(path)
        status, headers, body = (
            route(received)
            if route is not None
            else site.pages.get(path, (200, {}, b"<html><body><p>ok</p></body></html>"))
        )
        self.send_response(status)
        for name, value in {"content-type": "text/html", **headers}.items():
            self.send_header(name, value)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: object) -> None:
        del format, args


@pytest.fixture
def site() -> Iterator[Callable[..., Site]]:
    """Start loopback fixture sites on demand; stop them after the test."""
    servers: list[ThreadingHTTPServer] = []

    def start(address: str = "127.0.0.1") -> Site:
        server = ThreadingHTTPServer((address, 0), _Handler)
        servers.append(server)
        port = server.server_address[1]
        made = Site(origin=f"http://{address}:{port}")
        _Handler.sites[server] = made
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return made

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture(scope="session")
def display() -> Iterator[str]:
    """Start an X server of the tests' own, so Chrome runs headed off-screen.

    Headless Chrome lacks features the extension backend serves (WebMCP, tab
    previews). Empty when no ``Xvfb`` is installed: Chrome then runs headless.
    """
    executable = shutil.which("Xvfb")
    if executable is None:
        yield ""
        return
    chosen, told = os.pipe()
    server = subprocess.Popen(  # noqa: S603 -- The test's own X server.
        [
            executable,
            "-displayfd",
            str(told),
            "-screen",
            "0",
            "1280x800x24",
            "-nolisten",
            "tcp",
        ],
        pass_fds=(told,),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    os.close(told)
    with os.fdopen(chosen) as answer:
        number = answer.readline().strip()
    try:
        yield f":{number}"
    finally:
        server.terminate()
        server.wait()


@pytest.fixture
def chrome_profile(
    tmp_path: Path,
    display: str,
    request: pytest.FixtureRequest,
) -> Iterator[Callable[..., ChromeProfile]]:
    """Launch disposable profiles with the extension; stop them after the test."""
    if sys.platform != "linux":
        pytest.skip("The extension backend is built and tested on Linux first.")
    request.getfixturevalue("chrome_test_desktop")
    launched: list[ChromeProfile] = []

    def launch(
        name: str,
        *,
        labs: tuple[str, ...] = (),
        incognito: bool = False,
    ) -> ChromeProfile:
        profile = ChromeProfile(
            tmp_path / name,
            display=display,
            labs=labs,
            incognito=incognito,
        )
        launched.append(profile)
        return profile

    yield launch
    for profile in launched:
        profile.close()
