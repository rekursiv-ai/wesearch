"""Tests for ``wesearch.fetch.transport.zendriver`` (zendriver headless fetch backend).

Hermetic: a fake async browser stands in for zendriver, so the transport logic
(page status, cookie-domain filtering, challenge settling, redirect guard, pool
reuse) is exercised with no Chrome and no network.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import GeneratorType, MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, BinaryIO, ClassVar, Final, cast, override
from unittest.mock import AsyncMock, Mock, patch

import asyncio
import contextlib
import fcntl
import inspect
import logging
import os
import re
import selectors
import socket
import subprocess
import sys
import threading
import time

from treekle import from_plain
from zendriver import Browser, Config, Tab
from zendriver.cdp import fetch, network, page, runtime, security, target
from zendriver.core.browser import CookieJar
from zendriver.core.config import find_executable
from zendriver.core.connection import ProtocolException
from zendriver.core.util import free_port

import asyncio_atexit
import pytest

from wesearch.chrome import capture
from wesearch.chrome.capture import chrome_binary
from wesearch.fetch.challenge import is_shell
from wesearch.fetch.gate import FileGate, GatePolicy
from wesearch.fetch.session import default_session
from wesearch.fetch.transport import zendriver
from wesearch.fetch.transport.zendriver import BrowserPool, _load
from wesearch.fetch.types import FetchSession
from wesearch.lib.posix.systemd import Scoping
from wesearch.lib.testing.clock_fake import FakeClockLoop
from wesearch.lib.userdirs import chrome_for_testing, data_dir
from wesearch.types.errors import CloudflareChallengeError, FetchError, GoogleSorryError
from wesearch.types.params import ignore


if TYPE_CHECKING:
    from collections.abc import (
        Awaitable,
        Callable,
        Coroutine,
        Generator,
        Mapping,
        Sequence,
    )

    from wesearch.fetch.gate import Gate
    from wesearch.fetch.types import Fetch
    from wesearch.types.params import HttpMethod


_CWD: Final[Path] = Path(__file__).resolve().parent


@pytest.fixture(autouse=True)
def _stub_browser_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep fake-browser tests independent of installed Chrome binaries."""

    # Never executed: every test fakes the launch, so nothing needs to exist here.
    def find_fake_browser(browser: object) -> str:
        del browser
        return "/fake/chrome"

    # A string target: `zendriver` names this package's transport module here.
    monkeypatch.setattr("zendriver.core.config.find_executable", find_fake_browser)
    monkeypatch.setattr("zendriver.core.util.free_port", lambda: 4242)
    monkeypatch.setattr(capture, "chrome_binary", lambda: "/fake/chrome")
    # The shared fixture keeps the operator's Chrome for Testing findable, which
    # would replace the fake on macOS.
    monkeypatch.setattr(capture, "chrome_for_testing", _finds(None))
    # A systemd host would put ``systemd-run`` ahead of the fake in every launch.
    monkeypatch.setattr(zendriver, "Scoping", partial(Scoping, run=_no_systemd))


def _no_systemd(argv: Sequence[str]) -> tuple[int, str]:
    del argv
    return 127, ""


_PROFILE = Path("test-profile")

# Captured at import, before the package's ``offline_dns`` fixture answers every
# lookup with port 443, which refuses each local DevTools connection.
_REAL_GETADDRINFO = socket.getaddrinfo


@dataclass(slots=True, kw_only=True)
class _FakeCookie:
    name: str
    value: str
    domain: str


class _FakeCookieJar:
    def __init__(self, cookies: list[_FakeCookie]) -> None:
        self._cookies = cookies
        self.seeded: list[network.CookieParam] = []

    async def get_all(self) -> list[_FakeCookie]:
        return self._cookies

    async def set_all(self, cookies: list[network.CookieParam]) -> None:
        self.seeded = cookies


# The genuine CDP dataclass, not a look-alike: the transport guards on ``isinstance`` (a
# live run delivered a foreign event type to the handler), so a stand-in would satisfy
# the fake and be rejected in production -- the exact direction a test must never fail
# in. Only the two fields the transport reads carry meaning; the rest are the shape the
# class requires.
def _main_frame_navigated(
    url: str = "https://walled.example/",
    *,
    unreachable_url: str | None = None,
) -> page.FrameNavigated:
    """Return a real ``FrameNavigated`` for the MAIN frame (``parent_id is None``)."""
    frame = page.Frame(
        id_=page.FrameId("main"),
        loader_id=network.LoaderId("loader"),
        url=url,
        domain_and_registry="walled.example",
        security_origin="https://walled.example",
        mime_type="text/html",
        secure_context_type=page.SecureContextType.SECURE,
        cross_origin_isolated_context_type=(
            page.CrossOriginIsolatedContextType.NOT_ISOLATED
        ),
        gated_api_features=[],
        parent_id=None,
        unreachable_url=unreachable_url,
    )
    return page.FrameNavigated(frame=frame, type_=page.NavigationType.NAVIGATION)


_TAB_ID = "tab-1"

_CHROME_ERROR_PAGE: Final = (
    '<!DOCTYPE html><html dir="ltr" lang="en"><head><script>loadTimeDataRaw = {};'
    '</script></head><body class="neterror"><div id="main-message"><h1><span>This'
    " example.com page can\u2019t be found</span></h1><p>No webpage was found for the"
    " web address: <strong>https://example.com/gone</strong></p><div"
    ' class="error-code">HTTP ERROR 404</div></div><script>jstProcess();</script>'
    "</body></html>"
)
"""Chrome's own page for an empty 4xx/5xx, cut down: measured, its scripts and short
text (188 visible characters of 185 KB) make ``is_shell`` call it a shell."""


def _document_response(
    url: str,
    status: int,
    headers: dict[str, str] | None = None,
    *,
    frame: str = _TAB_ID,
    kind: network.ResourceType = network.ResourceType.DOCUMENT,
) -> network.ResponseReceived:
    """Return a real ``ResponseReceived`` for a page load in ``frame``."""
    return network.ResponseReceived(
        request_id=network.RequestId("r"),
        loader_id=network.LoaderId("l"),
        timestamp=network.MonotonicTime(0.0),
        type_=kind,
        response=_response(url, status=status, headers=headers),
        has_extra_info=False,
        frame_id=page.FrameId(frame),
    )


def _cdp_error(
    method: str,
    *,
    params: dict[str, object],
    message: str,
) -> ProtocolException:
    """Return Chrome's error for ``method`` as zendriver's ``Connection.send`` raises it."""
    error = ProtocolException({"code": -32_000, "message": message})
    error.message = f"{message}\ncommand:{method}\nparams:{params}"
    return error


def _redirect_sent(
    target: str,
    *,
    origin_url: str,
    status: int,
) -> network.RequestWillBeSent:
    """Return the ``RequestWillBeSent`` Chrome sends for a main-frame redirect hop."""
    return network.RequestWillBeSent(
        request_id=network.RequestId("r"),
        loader_id=network.LoaderId("l"),
        document_url=target,
        request=network.Request(
            url=target,
            method="GET",
            headers=network.Headers({}),
            initial_priority=network.ResourcePriority.HIGH,
            referrer_policy="no-referrer",
        ),
        timestamp=network.MonotonicTime(0.0),
        wall_time=network.TimeSinceEpoch(0.0),
        initiator=network.Initiator(type_="other"),
        redirect_has_extra_info=False,
        redirect_response=_response(
            origin_url,
            status=status,
            headers={"location": target},
        ),
        type_=network.ResourceType.DOCUMENT,
        frame_id=page.FrameId(_TAB_ID),
        has_user_gesture=False,
        render_blocking_behavior=None,
    )


def _response(
    url: str,
    *,
    status: int,
    headers: dict[str, str] | None,
) -> network.Response:
    return network.Response(
        url=url,
        status=status,
        status_text="",
        headers=network.Headers(headers or {}),
        mime_type="text/html",
        charset="utf-8",
        connection_reused=False,
        connection_id=0.0,
        encoded_data_length=0.0,
        security_state=security.SecurityState.SECURE,
    )


class _FakeTab:
    """A tab that replays a scripted document sequence, driven by navigations.

    ``documents`` is the measured Cloudflare handoff, one entry per main-frame
    navigation, the last repeating forever. Live capture of one walled URL::

        nav 1:   5516 bytes  challenge  <- the interstitial, fully loaded
        (the interstitial's JS navigates)
        nav 2: 380404 bytes  clear      <- the real page

    The 386-byte ``readyState == "loading"`` phase between them is modelled by
    ``parsing``: the body a read catches when it lands after the navigation
    commits but before the document parses. A transport that harvests there
    returns a ``<head>`` with the right title and no body, so the fake must be
    able to hand that out or no test can catch it.
    """

    def __init__(
        self,
        *,
        content: str,
        href: str,
        documents: list[str] | None = None,
        parsing: str | None = None,
        paused_events: list[object] | None = None,
        responses: list[object] | None = None,
    ) -> None:
        self._documents = documents if documents is not None else [content]
        self._parsing = parsing
        self._href = href
        self.target_id = _TAB_ID
        self.url = "about:blank"
        self.closed = False
        self.navigations: list[str] = []
        self.navigation_error: str | None = None
        self.commands: list[object] = []
        self.handlers: list[Callable[[object], object]] = []
        self.paused_handlers: list[Callable[[object], object]] = []
        self.network_handlers: dict[type[object], list[Callable[[object], object]]] = {
            network.ResponseReceived: [],
            network.RequestWillBeSent: [],
        }
        self.continued_requests: list[str] = []
        self.failed_requests: list[str] = []
        self.request_failed = asyncio.Event()
        self.event_tasks: set[asyncio.Task[object]] = set()
        self._paused_events: list[object] = list(paused_events or [])
        self._responses: list[object] = list(responses or [])
        self.wire_commands: list[dict[str, object]] = []
        self.content_reads = 0
        self._index = 0
        self._is_parsing = False
        self._page_attached = asyncio.Event()
        self._page_attached.set()
        self._paused: dict[str, fetch.RequestPaused] = {}
        self.user_agent = "Mozilla/5.0 (X11; Linux x86_64) Chrome/158.0.0.0"
        self.visibility = "hidden"

    def add_handler(
        self,
        event_type: type[object],
        handler: Callable[[object], object],
    ) -> None:
        # Routed by event type, mirroring zendriver's own dispatch: the
        # navigation watcher and the per-request guard must not receive each
        # other's events, which a single handler list cannot express.
        if event_type is fetch.RequestPaused:
            self.paused_handlers.append(handler)
            return
        if event_type in (network.ResponseReceived, network.RequestWillBeSent):
            self.network_handlers[event_type].append(handler)
            return
        assert event_type is page.FrameNavigated
        self.handlers.append(handler)

    def remove_handlers(
        self,
        event_type: type[object],
        handler: Callable[[object], object],
    ) -> None:
        if event_type is fetch.RequestPaused:
            self.paused_handlers.remove(handler)
        elif event_type in (network.ResponseReceived, network.RequestWillBeSent):
            self.network_handlers[event_type].remove(handler)
        else:
            self.handlers.remove(handler)

    def pause_request(self, event: object) -> None:
        """Deliver intercepted requests using zendriver's async callback dispatch."""
        if isinstance(event, fetch.RequestPaused):
            self._paused[str(event.request_id)] = event
        self._dispatch(self.paused_handlers, event)

    def _dispatch(
        self,
        handlers: list[Callable[[object], object]],
        event: object,
    ) -> None:
        """Run a coroutine handler as a task, as zendriver's listener does."""
        for handler in handlers:
            result = handler(event)
            if inspect.iscoroutine(result):
                task = asyncio.create_task(result)
                task.add_done_callback(self.event_tasks.discard)
                self.event_tasks.add(task)

    def _navigate_main_frame(self) -> None:
        """Advance to the next document and notify the transport's handler."""
        if self._index + 1 < len(self._documents):
            self._index += 1
        self._is_parsing = self._parsing is not None
        self._dispatch(self.handlers, _main_frame_navigated())

    async def send(self, command: object) -> object:
        self.commands.append(command)
        # A CDP verb is a generator yielding its wire dict; reading that dict is
        # how the fake records the REAL decision (method + request id) rather
        # than trusting the transport's own account of what it sent.
        raw = next(command, None) if isinstance(command, GeneratorType) else None
        if not isinstance(raw, dict):
            return None
        # ``read`` rather than a bare ``.get`` ladder: the CDP verbs are
        # unstubbed, so their wire dict arrives as ``dict[Unknown, Unknown]``
        # and every read off it is partially unknown.
        payload = from_plain(cast(object, raw), dict[str, object])
        self.wire_commands.append(payload)
        params = from_plain(
            payload.get("params"),
            dict[str, object],
            default=dict[str, object](),
        )
        method = from_plain(payload.get("method"), str, default="")
        if (
            method in ("Page.setWebLifecycleState", "Page.getNavigationHistory")
            and not self._page_attached.is_set()
        ):
            raise _cdp_error(
                method,
                params=params,
                message="Not attached to an active page",
            )
        if method == "Page.navigate":
            await self.navigate(from_plain(params["url"], str))
            error_text = self.navigation_error or (
                None if self._page_attached.is_set() else "net::ERR_ACCESS_DENIED"
            )
            if error_text is None:
                # Chrome commits the document after it replies, as a main-frame
                # FrameNavigated carrying the reply's loader.
                asyncio.get_running_loop().call_soon(
                    self._dispatch,
                    self.handlers,
                    _main_frame_navigated(),
                )
            # Measured: no page for ~25ms after these, until the error page commits.
            elif self._page_attached.is_set() and error_text in (
                "net::ERR_ACCESS_DENIED",
                "net::ERR_NAME_NOT_RESOLVED",
                "net::ERR_HTTP_RESPONSE_CODE_FAILURE",
            ):
                self._page_attached.clear()
                asyncio.get_running_loop().call_later(0.01, self._commit_error_page)
            return ("main", "loader", error_text, None)
        if method == "Page.getNavigationHistory":
            return 0, [
                page.NavigationEntry(
                    id_=0,
                    url=self._href,
                    user_typed_url=self._href,
                    title="",
                    transition_type=page.TransitionType.TYPED,
                ),
            ]
        if method == "Browser.getVersion":
            return ("1.3", "Chrome/158.0.0.0", "@0", self.user_agent, "15.8")
        if method == "Page.createIsolatedWorld":
            return runtime.ExecutionContextId(7)
        if method == "Runtime.evaluate" and params == {"expression": "0"}:
            # ``page_url``'s probe of a detached tab: DevTools holds it until the
            # navigation finishes, here the error page's commit.
            await self._page_attached.wait()
            return runtime.RemoteObject(type_="number", value=0), None
        if method == "Runtime.evaluate":
            assert params == {
                "expression": "document.visibilityState",
                "contextId": 7,
                "returnByValue": True,
            }
            return runtime.RemoteObject(type_="string", value=self.visibility), None
        request_id = from_plain(params.get("requestId"), str, default="")
        if method == "Fetch.continueRequest" and request_id:
            self.continued_requests.append(request_id)
        elif method == "Fetch.failRequest" and request_id:
            self.failed_requests.append(request_id)
            self.request_failed.set()
            refused = self._paused.get(request_id)
            if (
                refused is not None
                and refused.resource_type == network.ResourceType.DOCUMENT
                and refused.frame_id == self.target_id
            ):
                self._page_attached.clear()
                asyncio.get_running_loop().call_later(0.01, self._commit_error_page)
        return None

    # Measured (Chrome 158, an empty 404 and 500): the commit names the page
    # ``chrome-error://chromewebdata/`` and the URL it could not show.
    def _commit_error_page(self) -> None:
        """Commit Chrome's error page: the tab has a page again, and says so."""
        self._page_attached.set()
        self._dispatch(
            self.handlers,
            _main_frame_navigated(
                "chrome-error://chromewebdata/",
                unreachable_url=self.navigations[-1] if self.navigations else None,
            ),
        )

    async def wait(self) -> None:
        """Stand in for zendriver's wait for the listener to go idle."""

    async def get(self, url: str) -> _FakeTab:
        await self.navigate(url)
        return self

    async def navigate(self, url: str) -> None:
        """Load ``url`` as Chrome does: deliver its paused requests and responses."""
        self.navigations.append(url)
        if not self._href:
            self._href = url
        # Chrome pauses intercepted requests DURING navigation, so the scripted
        # ones are delivered here rather than after the fetch returns -- the
        # transport answers them on the live loop, which is the only place a
        # CDP reply can be sent.
        for event in self._paused_events:
            self.pause_request(event)
        self._paused_events = []
        for event in self._responses:
            self._dispatch(self.network_handlers[type(event)], event)
        self._responses = []
        # Drained by yielding, never by sleeping: the guard's reply crosses two
        # scheduler stages (``call_soon_threadsafe``, then the task it creates),
        # and these tests run on a 0.02s budget to prove the settle poll gives
        # up -- a wall-clock wait spends half of it and times the fetch out.
        for _ in range(4):
            await asyncio.sleep(0)

    async def wait_for_ready_state(
        self,
        until: str = "interactive",
        timeout: int = 10,  # noqa: ASYNC109 -- mirrors zendriver's Tab API.
    ) -> bool:
        del until, timeout
        # Chrome answers a read of the page only after the navigation commits, so
        # its FrameNavigated, which the fake sends after its reply, comes first.
        for _ in range(4):
            await asyncio.sleep(0)
        self._is_parsing = False  # Parsing finished; the full document is up.
        return True

    async def get_content(self) -> str:
        self.content_reads += 1
        if self._is_parsing and self._parsing is not None:
            return self._parsing
        body = self._documents[self._index]
        # A challenge document replaces itself: schedule the handoff the way
        # Chrome does, right after the wall has been observed once.
        if self._index + 1 < len(self._documents):
            self._navigate_main_frame()
        return body

    async def close(self) -> None:
        self.closed = True


class _FakeListener:
    """Stands in for zendriver's websocket listener task."""

    def __init__(self) -> None:
        self.running = True
        self.task: asyncio.Future[None] | None = None


class _FakeConnection:
    """Stands in for zendriver's browser-level websocket connection."""

    def __init__(self) -> None:
        self.closed = False
        self.listener: _FakeListener | None = _FakeListener()
        self.handlers: dict[type[object], list[Callable[..., object]]] = {}
        self.cookies = _FakeCookieJar([])
        self.user_agent = "Mozilla/5.0 Chrome/156.0.0.0"
        self.created: list[dict[str, object]] = []
        self.closed_targets: list[str] = []

    async def send(
        self,
        command: Generator[dict[str, object], object, object],
    ) -> list[_FakeCookie] | tuple[str, str, str, str, str] | target.TargetID | None:
        payload = next(command)
        method = payload["method"]
        if method == "Target.closeTarget":
            self.closed_targets.append(
                from_plain(payload["params"], dict[str, str])["targetId"],
            )
            return None
        if method == "Target.createTarget":
            self.created.append(from_plain(payload["params"], dict[str, object]))
            return target.TargetID(_TAB_ID)
        if method == "Browser.getVersion":
            return "1.3", "Chrome/156", "revision", self.user_agent, "js"
        if method == "Storage.getCookies":
            return await self.cookies.get_all()
        assert method == "Storage.setCookies"
        params = from_plain(payload["params"], dict[str, object])
        await self.cookies.set_all(
            from_plain(params["cookies"], list[network.CookieParam]),
        )
        return None

    def add_handler(
        self,
        event_type: type[object],
        handler: Callable[..., object],
    ) -> None:
        self.handlers.setdefault(event_type, []).append(handler)

    async def emit(self, event: object) -> None:
        """Deliver ``event`` to its handlers as zendriver's listener does."""
        for handler in self.handlers.get(type(event), []):
            result = handler(event, self)
            if inspect.isawaitable(result):
                await result

    async def aclose(self) -> None:
        self.closed = True


class _FakeBrowser:
    """An async stand-in for ``zendriver.Browser`` with scripted content."""

    def __init__(
        self,
        *,
        content: str = "<html>ok</html>",
        href: str = "",
        cookies: list[_FakeCookie] | None = None,
        documents: list[str] | None = None,
        parsing: str | None = None,
        paused_events: list[object] | None = None,
        responses: list[object] | None = None,
    ) -> None:
        self._content = content
        self._href = href
        self._documents = documents
        self._parsing = parsing
        self._paused_events = paused_events or []
        self._responses = responses or []
        self.cookies = _FakeCookieJar(cookies or [])
        self.connection = _FakeConnection()
        self.connection.cookies = self.cookies
        self.stopped = False
        self.gets: list[str] = []
        self.stop_calls: int = 0
        self.last_tab: _FakeTab | None = None
        self.tabs: list[_FakeTab] = []

    async def update_targets(self) -> None:
        url = from_plain(self.connection.created[-1]["url"], str)
        tab = await self.get(url, new_tab=True)
        tab.url = url
        self.tabs.append(tab)

    async def get(self, url: str, new_tab: bool = False) -> _FakeTab:
        assert new_tab is True
        self.gets.append(url)
        self.last_tab = _FakeTab(
            content=self._content,
            href=self._href,
            documents=self._documents,
            parsing=self._parsing,
            # COPIES: the tab drains its lists once delivered.
            paused_events=list(self._paused_events),
            responses=list(self._responses),
        )
        return self.last_tab

    async def stop(self) -> None:
        self.stop_calls += 1
        self.stopped = True


class _StubPool:
    """A pool whose ``browser`` always yields one preset fake browser."""

    def __init__(self, browser: _FakeBrowser) -> None:
        self._browser = browser
        self.requested: list[tuple[Path, bool]] = []

    async def browser(self, profile_dir: Path, *, headless: bool) -> _FakeBrowser:
        self.requested.append((profile_dir, headless))
        return self._browser


class _RunningPool(_StubPool):
    """A :class:`_StubPool` that also runs a coroutine and shuts down, as the real one."""

    def __init__(self, browser: _FakeBrowser) -> None:
        super().__init__(browser)
        self.waits: list[float] = []
        self.shutdowns = 0

    def run[T](
        self,
        coro: Coroutine[object, object, T],
        *,
        timeout_sec: float = 0,
    ) -> T:
        self.waits.append(timeout_sec)
        return asyncio.run(coro)

    def shutdown(self) -> None:
        self.shutdowns += 1


def _session(pool: object) -> FetchSession:
    """Return a session whose browser pool is ``pool``."""
    return FetchSession(browsers=cast(BrowserPool, pool), profile_dir=_PROFILE)


async def _drive(
    browser: _FakeBrowser,
    url: str = "https://example.com/",
    *,
    timeout_sec: float = 5.0,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    max_redirects: int = 10,
    on_redirect: Callable[[str], None] = ignore,
    on_response: Callable[[int, dict[str, str], str], None] = ignore,
    allow_private_hosts: bool = False,
    shell_wait_sec: float = 5.0,
) -> bytes:
    """Run :func:`_load` on ``browser`` through a stub pool."""
    return await _load(
        cast(BrowserPool, _StubPool(browser)),
        url,
        profile_dir=_PROFILE,
        headless=True,
        headers=headers or {},
        cookies=cookies or {},
        timeout_sec=timeout_sec,
        max_redirects=max_redirects,
        on_redirect=on_redirect,
        on_response=on_response,
        allow_private_hosts=allow_private_hosts,
        shell_wait_sec=shell_wait_sec,
        shell_poll_sec=0.01,
    )


# A load that waits out half a short budget needs ``FakeClockLoop``: on a real clock a
# loaded host outlasts the other half, and the load times out.
def _load_page(
    browser: _FakeBrowser,
    url: str = "https://example.com/",
    *,
    timeout_sec: float = 5.0,
    cookies: dict[str, str] | None = None,
    on_response: Callable[[int, dict[str, str], str], None] = ignore,
    loop_factory: Callable[[], asyncio.AbstractEventLoop] | None = None,
) -> bytes:
    """Run :func:`_drive` to completion."""
    return asyncio.run(
        _drive(
            browser,
            url,
            timeout_sec=timeout_sec,
            cookies=cookies,
            on_response=on_response,
        ),
        loop_factory=loop_factory,
    )


def _send(
    browser: _FakeBrowser,
    *,
    headers: Mapping[str, str | None] = MappingProxyType({}),
    on_response: Callable[[int, dict[str, str], str], None] = ignore,
    url: str = "https://a.example/",
) -> bytes:
    """Call ``fetch_zendriver`` as a :class:`Fetch` on ``browser``."""
    transport: Fetch = zendriver.fetch_zendriver
    return transport(
        url,
        headers=headers,
        timeout_sec=5.0,
        on_response=on_response,
        session=_session(_RunningPool(browser)),
    )


@pytest.fixture
def pooled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let ``fetch_zendriver`` accept a :class:`_RunningPool` as its pool."""
    monkeypatch.setattr(zendriver, "BrowserPool", _RunningPool)


@pytest.mark.usefixtures("pooled")
def test_fetch_zendriver_returns_the_rendered_body() -> None:
    assert _send(_FakeBrowser(content="<html>page</html>")) == b"<html>page</html>"


@pytest.mark.usefixtures("pooled")
def test_fetch_zendriver_reports_landed_cookies_like_a_response() -> None:
    browser = _FakeBrowser(
        href="https://b.example/landing",
        cookies=[_FakeCookie(name="SID", value="1", domain="b.example")],
    )
    seen: list[tuple[int, dict[str, str], str]] = []

    def observe(status: int, headers: dict[str, str], url: str) -> None:
        seen.append((status, headers, url))

    _send(browser, on_response=observe, url="https://a.example/start")
    assert seen == [(200, {"set-cookie": "SID=1"}, "https://b.example/landing")]


@pytest.mark.parametrize(("method", "body"), [("POST", b""), ("GET", b"x")])
def test_fetch_zendriver_refuses_what_a_navigation_cannot_send(
    method: str,
    body: bytes,
) -> None:
    with pytest.raises(ValueError, match="only a bodyless GET"):
        zendriver.fetch_zendriver(
            "https://a.example/",
            method=cast("HttpMethod", method),
            body=body,
        )


def test_fetch_zendriver_refuses_a_private_host_before_any_browser() -> None:
    session = FetchSession(profile_dir=_PROFILE)
    with pytest.raises(ValueError, match="non-public"):
        zendriver.fetch_zendriver("http://127.0.0.1:1/", session=session)
    assert session.browsers is None


@pytest.mark.usefixtures("pooled")
def test_fetch_zendriver_seeds_the_cookie_header_into_chrome() -> None:
    browser = _FakeBrowser()
    _send(browser, headers={"Cookie": "a=YQ==; b=2", "X-Key": "k"})
    assert {(c.name, c.value, c.url) for c in browser.cookies.seeded} == {
        ("a", "YQ==", "https://a.example/"),
        ("b", "2", "https://a.example/"),
    }


@pytest.mark.usefixtures("pooled")
def test_fetch_zendriver_forwards_caller_headers_except_cookie_and_none() -> None:
    """Caller headers, browser identity included, reach the tab; ``Cookie`` is seeded."""
    browser = _FakeBrowser()
    _send(
        browser,
        headers={
            "X-Test": "yes",
            "User-Agent": "caller",
            "Cookie": "SID=cookie",
            "X-Gone": None,
        },
    )
    assert browser.last_tab is not None
    assert _extra_http_headers(browser.last_tab) == {
        "x-test": "yes",
        "user-agent": "caller",
    }


def test_fetch_zendriver_adopts_the_session_pool_and_bounds_its_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The outer ceiling must exceed ``_load``'s own budget.

    At or below it the outer wait fires first, cancelling a load that was about
    to report a wall and turning it into an opaque timeout.
    """
    monkeypatch.setattr(zendriver, "BrowserPool", _RunningPool)
    pool = _RunningPool(_FakeBrowser())
    session = FetchSession(
        browsers=cast(BrowserPool, pool),
        profile_dir=_PROFILE,
        headless=False,
    )
    zendriver.fetch_zendriver("https://a.example/", timeout_sec=7.0, session=session)

    assert pool.waits == [37.0]
    assert pool.requested == [(_PROFILE, False)]
    assert pool.shutdowns == 0, "a caller's session must stay open"


@pytest.mark.parametrize(
    ("defaults", "timeout_sec", "max_redirects"),
    [(False, 7.0, 2), (True, 30.0, 10)],
)
def test_fetch_zendriver_forwards_navigation_policy_and_seeded_cookies(
    monkeypatch: pytest.MonkeyPatch,
    defaults: bool,
    timeout_sec: float,
    max_redirects: int,
) -> None:
    seen: list[tuple[BrowserPool, str, dict[str, object]]] = []

    async def load(pool: BrowserPool, url: str, **kwargs: object) -> bytes:
        seen.append((pool, url, kwargs))
        return b"page"

    monkeypatch.setattr(zendriver, "_load", load)
    monkeypatch.setattr(zendriver, "BrowserPool", _RunningPool)
    pool = _RunningPool(_FakeBrowser())
    session = _session(pool)
    session.headless = False
    redirects: list[str] = []
    responses: list[tuple[int, dict[str, str], str]] = []

    def observe(status: int, headers: dict[str, str], url: str) -> None:
        responses.append((status, headers, url))

    transport = (
        zendriver.fetch_zendriver
        if defaults
        else partial(
            zendriver.fetch_zendriver,
            timeout_sec=timeout_sec,
            max_redirects=max_redirects,
        )
    )
    url = "http://127.0.0.1:8888/search"
    assert (
        transport(
            url,
            headers={"COOKIE": "a=YQ==; b=2", "X-Key": "k", "X-Gone": None},
            on_redirect=redirects.append,
            on_response=observe,
            allow_private_hosts=True,
            session=session,
        )
        == b"page"
    )
    assert seen == [
        (
            pool,
            url,
            {
                "profile_dir": _PROFILE,
                "headless": False,
                "headers": {"X-Key": "k"},
                "cookies": {"a": "YQ==", "b": "2"},
                "timeout_sec": timeout_sec,
                "max_redirects": max_redirects,
                "on_redirect": redirects.append,
                "on_response": observe,
                "allow_private_hosts": True,
            },
        ),
    ]
    assert pool.waits == [timeout_sec + 30]


class _OwnedPool(_RunningPool):
    """A pool ``fetch_zendriver`` builds itself, for a call with no session."""

    made: ClassVar[list[_OwnedPool]] = []

    def __init__(self) -> None:
        super().__init__(_FakeBrowser())
        _OwnedPool.made.append(self)


def test_fetch_zendriver_without_a_session_reuses_the_default_browser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_OwnedPool, "made", [])
    monkeypatch.setattr(zendriver, "BrowserPool", _OwnedPool)
    assert zendriver.fetch_zendriver("https://a.example/") == b"<html>ok</html>"
    assert zendriver.fetch_zendriver("https://b.example/") == b"<html>ok</html>"
    [pool] = _OwnedPool.made
    assert default_session().browsers is pool
    assert pool.shutdowns == 0


def test_fetch_zendriver_reports_a_run_timeout_as_status_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _TimingOutPool(_RunningPool):
        @override
        def run[T](
            self,
            coro: Coroutine[object, object, T],
            *,
            timeout_sec: float = 0,
        ) -> T:
            coro.close()
            raise TimeoutError

    monkeypatch.setattr(zendriver, "BrowserPool", _TimingOutPool)
    with pytest.raises(FetchError) as error:
        zendriver.fetch_zendriver(
            "https://a.example/",
            session=_session(_TimingOutPool(_FakeBrowser())),
        )
    assert error.value.url == "https://a.example/"
    assert error.value.status == 0
    assert error.value.headers == {}
    assert isinstance(error.value.__cause__, TimeoutError)


class _EchoUserAgent(BaseHTTPRequestHandler):
    """Serve a page naming the User-Agent header and what its script sees."""

    def do_GET(self) -> None:
        if self.path == "/empty404":
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        header = self.headers.get("User-Agent", "")
        body = (
            f"<html><body><p id=header>{header}</p><p id=script></p><script>"
            "document.getElementById('script').textContent = navigator.userAgent"
            " + ' brands=' + navigator.userAgentData.brands.length"
            " + ' screen=' + screen.width + 'x' + screen.height"
            "</script></body></html>"
        ).encode()
        self.send_response(404 if self.path == "/missing" else 200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: object) -> None:
        del format, args


class _CrossSiteFrames(BaseHTTPRequestHandler):
    """Serve a page framing another site, whose frame loads a private image."""

    served: ClassVar[list[str]] = []
    frame: ClassVar[str] = ""
    private: ClassVar[str] = ""

    def do_GET(self) -> None:
        self.served.append(f"{self.headers.get('Host', '')}{self.path}")
        body = {
            "/": f'<html><body>outer<iframe src="{self.frame}/frame"></iframe></body></html>',
            "/frame": f'<html><body>inner<img src="{self.private}/pixel"></body></html>',
        }.get(self.path, "x").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: object) -> None:
        del format, args


@pytest.fixture(autouse=True)
def _real_chrome_when_marked(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Give a test marked ``browser_zendriver`` a real Chrome, paged in already."""
    if cast(pytest.Item, request.node).get_closest_marker("browser_zendriver") is None:
        return
    request.getfixturevalue("chrome_test_desktop")
    # The stubs first, so these undo them rather than the other way round.
    request.getfixturevalue("_stub_browser_discovery")
    _undo_browser_stubs(monkeypatch)
    request.getfixturevalue("_paged_in_chrome")


# A fresh CI runner's first Chrome launch pages Chrome in from disk: the first
# real-Chrome test took 1.93-30.12s over 33 jobs (2026-12-03), and failed at the
# fetch's 30s, which also bounds its launch. One launch here, under the launch's own
# budget, pages it in before any real-Chrome test times anything.
@pytest.fixture(scope="session")
def _paged_in_chrome(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Launch Chrome once and stop it, so every later launch starts from memory."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        _undo_browser_stubs(monkeypatch)
        zendriver._shared_chrome(
            tmp_path_factory.mktemp("paged-in") / "profile",
            headless=True,
        )
    BrowserPool().shutdown(stop_launched=True)


@pytest.fixture
def chrome_session(tmp_path: Path) -> Generator[FetchSession]:
    """Yield a session on its own profile, closed after the test."""
    session = FetchSession(profile_dir=tmp_path / "profile", headless=True)
    try:
        yield session
    finally:
        session.close()


def _undo_browser_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point this module's browser stubs back at the real Chrome; skip without one."""
    monkeypatch.setattr(capture, "chrome_binary", chrome_binary)
    monkeypatch.setattr("zendriver.core.util.free_port", free_port)
    monkeypatch.setattr("zendriver.core.config.find_executable", find_executable)
    monkeypatch.setattr(capture, "chrome_for_testing", chrome_for_testing)
    _launchable_chrome_or_skip()
    monkeypatch.setattr(socket, "getaddrinfo", _REAL_GETADDRINFO)


@pytest.mark.browser_zendriver
def test_chrome_keeps_a_public_pages_frames_off_the_private_network(
    monkeypatch: pytest.MonkeyPatch,
    chrome_session: FetchSession,
) -> None:
    """The shared Chrome, as launched, refuses a frame's private request by itself.

    The tab's interception never sees a cross-site frame's requests: Chrome runs
    the frame in a target of its own. Its Local Network Access covers them; the
    test marks the two servers public, as an internet page would be.
    """
    monkeypatch.setattr(_CrossSiteFrames, "served", [])
    _loopback_or_skip("127.0.0.2", "127.0.0.4")
    outer = ThreadingHTTPServer(("127.0.0.1", 0), _CrossSiteFrames)
    frame = ThreadingHTTPServer(("127.0.0.4", 0), _CrossSiteFrames)
    private = ThreadingHTTPServer(("127.0.0.2", 0), _CrossSiteFrames)
    monkeypatch.setattr(
        _CrossSiteFrames,
        "frame",
        f"http://127.0.0.4:{frame.server_port}",
    )
    monkeypatch.setattr(
        _CrossSiteFrames,
        "private",
        f"http://127.0.0.2:{private.server_port}",
    )
    launch_args = Config.__call__
    public = (
        "--ip-address-space-overrides="
        f"127.0.0.1:{outer.server_port}=public,127.0.0.4:{frame.server_port}=public"
    )

    def args_with_public_servers(config: Config) -> list[str]:
        return [*launch_args(config), public]

    monkeypatch.setattr(Config, "__call__", args_with_public_servers)
    servers = (outer, frame, private)
    threads = [
        threading.Thread(target=server.serve_forever, daemon=True) for server in servers
    ]
    for thread in threads:
        thread.start()
    try:
        zendriver.fetch_zendriver(
            f"http://127.0.0.1:{outer.server_port}/",
            allow_private_hosts=True,
            session=chrome_session,
        )
    finally:
        for server in servers:
            server.shutdown()
        for thread in threads:
            thread.join()
    assert f"127.0.0.4:{frame.server_port}/frame" in _CrossSiteFrames.served
    assert f"127.0.0.2:{private.server_port}/pixel" not in _CrossSiteFrames.served


@pytest.mark.browser_zendriver
def test_a_headless_fetch_presents_as_ordinary_chrome(
    chrome_session: FetchSession,
) -> None:
    """Pages and servers must not see ``HeadlessChrome`` from the shared Chrome.

    wesearch launches Chrome itself, then attaches; zendriver removes the token
    and keeps the client hints only on a connection told the browser is headless.
    Reddit blocked every fetch until it was.
    """
    # Undo this module's autouse stubs: this test drives a real Chrome.
    server = ThreadingHTTPServer(("127.0.0.1", 0), _EchoUserAgent)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        page = zendriver.fetch_zendriver(
            f"http://127.0.0.1:{server.server_port}/",
            allow_private_hosts=True,
            session=chrome_session,
        ).decode()
    finally:
        server.shutdown()
        thread.join()
    header = re.search(r"<p id=\"header\">(.*?)</p>", page)
    script = re.search(r"<p id=\"script\">(.*?)</p>", page)
    assert header is not None, page
    assert script is not None, page
    assert "Chrome/" in header[1]
    assert "HeadlessChrome" not in header[1]
    assert "HeadlessChrome" not in script[1]
    assert "brands=0" not in script[1]
    # Headless Chrome's own 800x600 screen is a tell of its own. Width, not an
    # exact size: a host's ``--force-device-scale-factor`` scales the CSS pixels.
    screen = re.search(r"screen=(\d+)x\d+", script[1])
    assert screen is not None, script[1]
    assert int(screen[1]) >= 1280, script[1]


@pytest.mark.browser_zendriver
@pytest.mark.parametrize("path", ["/missing", "/empty404"])
def test_a_real_chrome_fetch_reports_the_page_status(
    chrome_session: FetchSession,
    path: str,
) -> None:
    """The status comes from Network events, which only an enabled domain sends.

    An empty error body also makes Chrome fail the navigation itself.
    """
    server = ThreadingHTTPServer(("127.0.0.1", 0), _EchoUserAgent)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(FetchError) as error:
            zendriver.fetch_zendriver(
                f"http://127.0.0.1:{server.server_port}{path}",
                allow_private_hosts=True,
                session=chrome_session,
            )
    finally:
        server.shutdown()
        thread.join()
    assert error.value.status == 404
    # Not ``chrome-error://chromewebdata/``, where Chrome shows an empty one.
    assert error.value.url == f"http://127.0.0.1:{server.server_port}{path}"


@pytest.mark.browser_zendriver
def test_the_browser_tool_names_an_error_page_by_its_url(
    chrome_session: FetchSession,
) -> None:
    """Measured live: opening an empty 404 failed on scheme ``chrome-error``."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _EchoUserAgent)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/empty404"
    pool = zendriver.get_browser_pool(chrome_session)
    try:
        landed = pool.run(_open_and_read_url(pool, chrome_session, url), timeout_sec=60)
    finally:
        server.shutdown()
        thread.join()
    assert landed == url


async def _open_and_read_url(
    pool: zendriver.BrowserPool,
    session: FetchSession,
    url: str,
) -> str:
    """Load ``url`` in an agent tab as the browser tool does; return its page URL."""
    browser = await pool.browser(session.profile_dir, headless=True)
    tab = await zendriver.open_agent_tab(browser)
    try:
        async with zendriver.guard_requests(
            tab,
            deadline=asyncio.get_running_loop().time() + 30,
            allow_private_hosts=True,
            initial_url=url,
        ) as guard:
            await guard.navigate(url)
            return await guard.page_url()
    finally:
        await tab.close()


# On macOS only Chrome for Testing: the installed Chrome would take the user's link
# clicks while the test runs (``userdirs.chrome_for_testing``).
def _launchable_chrome_or_skip(*, platform: str = sys.platform) -> None:
    """Skip unless a Chrome this test may launch is installed."""
    if platform == "darwin":
        if not chrome_for_testing():
            pytest.skip(
                "No Chrome for Testing; on macOS the installed Chrome would take the"
                " user's link clicks. Install one: npx playwright install chromium",
            )
    elif capture.chrome_executable(platform=platform) is None:
        pytest.skip("No Chrome outside snap, and no Chrome for Testing.")


def _loopback_or_skip(*addresses: str) -> None:
    """Skip unless this host serves on every loopback address given."""
    for address in addresses:
        with socket.socket() as probe:
            try:
                probe.bind((address, 0))
            except OSError as error:
                # Linux routes all of 127/8 to lo; macOS binds 127.0.0.1 alone
                # unless an alias adds another (ifconfig lo0 alias).
                pytest.skip(f"This host serves on no {address}: {error}")


def test_fetch_zendriver_defaults_are_the_fetch_contract() -> None:
    parameters = inspect.signature(zendriver.fetch_zendriver).parameters
    assert cast(object, parameters["timeout_sec"].default) == 30.0
    assert cast(object, parameters["max_redirects"].default) == 10
    assert cast(object, parameters["allow_private_hosts"].default) is False
    assert cast(object, parameters["session"].default) is None


@pytest.mark.parametrize("status", [400, 403, 500])
def test_load_raises_on_a_page_status_of_400_or_more(status: int) -> None:
    """Chrome renders an error page; the transport must report its status.

    Without it a 403 block page reads as a successful fetch of its own markup.
    """
    browser = _FakeBrowser(
        href="https://example.com/final",
        content="<html>Forbidden</html>",
        responses=[_document_response("https://example.com/final", status)],
    )
    with pytest.raises(FetchError) as error:
        _load_page(browser)
    assert error.value.status == status
    assert error.value.url == "https://example.com/final"
    assert error.value.body == b"<html>Forbidden</html>"


def test_load_classifies_a_challenge_status_page() -> None:
    browser = _FakeBrowser(
        content="<html><title>Just a moment...</title></html>",
        responses=[
            _document_response(
                "https://example.com/",
                403,
                {"cf-mitigated": "challenge"},
            ),
        ],
    )
    with pytest.raises(CloudflareChallengeError):
        _load_page(browser, timeout_sec=0.02, loop_factory=FakeClockLoop)


def test_load_reports_every_page_response_and_the_landed_cookies_last() -> None:
    browser = _FakeBrowser(
        href="https://b.example/landing",
        cookies=[_FakeCookie(name="B", value="2", domain="b.example")],
        responses=[
            _document_response("https://a.example/", 302, {"Location": "/x"}),
            _document_response("https://b.example/landing", 200, {"X-Y": "z"}),
            _document_response(
                "https://cdn.example/a.js",
                200,
                kind=network.ResourceType.SCRIPT,
            ),
            _document_response("https://ad.example/", 500, frame="iframe"),
        ],
    )
    seen: list[tuple[int, dict[str, str], str]] = []

    def observe(status: int, headers: dict[str, str], url: str) -> None:
        seen.append((status, headers, url))

    _load_page(browser, "https://a.example/", on_response=observe)
    assert seen == [
        (302, {"location": "/x"}, "https://a.example/"),
        (200, {"x-y": "z", "set-cookie": "B=2"}, "https://b.example/landing"),
    ]


def test_load_returns_body_and_reports_only_domain_cookies() -> None:
    browser = _FakeBrowser(
        content="<html>results</html>",
        cookies=[
            _FakeCookie(name="SID", value="abc", domain=".gated.example"),
            _FakeCookie(name="OTHER", value="zzz", domain="example.com"),
            _FakeCookie(name="EMPTY", value="", domain="gated.example"),
            _FakeCookie(name="NODOMAIN", value="v", domain=""),
            _FakeCookie(name="BOUNDARY", value="bad", domain="ated.example"),
        ],
    )
    seen: list[dict[str, str]] = []
    body = _load_page(
        browser,
        "https://gated.example/page?q=x",
        on_response=lambda _status, headers, _url: seen.append(headers),
    )
    assert body == b"<html>results</html>"
    assert seen == [{"set-cookie": "SID=abc\nEMPTY="}]
    # The per-fetch tab is closed after harvest -- the memory-teardown contract
    # (Chrome process stays warm; the scraped page's tab does not).
    assert browser.last_tab is not None
    assert browser.last_tab.closed is True


def test_load_matches_subdomain_and_exact_host_cookies() -> None:
    browser = _FakeBrowser(
        href="https://www.example.com/",
        cookies=[
            _FakeCookie(name="PARENT", value="1", domain=".example.com"),
            _FakeCookie(name="EXACT", value="2", domain="www.example.com"),
            _FakeCookie(name="PREFIX", value="bad", domain="xwww.example.com"),
        ],
    )
    seen: list[dict[str, str]] = []
    _load_page(browser, on_response=lambda _s, headers, _u: seen.append(headers))
    assert seen == [{"set-cookie": "PARENT=1\nEXACT=2"}]


def test_load_reports_no_set_cookie_when_chrome_holds_none() -> None:
    seen: list[dict[str, str]] = []
    browser = _FakeBrowser(responses=[_document_response("https://example.com/", 200)])
    _load_page(browser, on_response=lambda _s, headers, _u: seen.append(headers))
    assert seen == [{}]


def test_load_never_attributes_a_cookie_to_a_hostless_document() -> None:
    browser = _FakeBrowser(
        href="about:blank",
        cookies=[_FakeCookie(name="foreign", value="secret", domain="XXXX")],
    )
    seen: list[dict[str, str]] = []
    _load_page(browser, on_response=lambda _s, headers, _u: seen.append(headers))
    assert seen == [{}]


def test_load_reports_the_url_its_cookies_belong_to() -> None:
    """The landed response must name the origin its cookies were harvested for.

    Cookies are keyed to the FINAL url, because a cross-origin redirect seats
    the target's. Reporting them under the requested URL filed ``b.example``'s
    session cookie under ``a.example``.
    """
    browser = _FakeBrowser(
        href="https://b.example/landing",
        cookies=[_FakeCookie(name="B_SESSION", value="secret", domain="b.example")],
    )
    seen: list[tuple[str, dict[str, str]]] = []
    _load_page(
        browser,
        "https://a.example/start",
        on_response=lambda _s, headers, url: seen.append((url, headers)),
    )
    assert seen == [("https://b.example/landing", {"set-cookie": "B_SESSION=secret"})]


def test_load_unwraps_chromes_json_viewer() -> None:
    """A JSON response must come back as JSON, not as Chrome's viewer shell.

    ``get_content`` serializes the DOM, and for a non-HTML body Chrome
    SYNTHESIZES a document to display it: the payload is re-wrapped in
    ``<html><head>...</head><body><pre>``. The original bytes are still there,
    inside the ``<pre>``, HTML-escaped.
    """
    payload = '{"query": "x&y", "results": []}'
    browser = _FakeBrowser(
        content=(
            '<html><head><meta name="color-scheme" content="light dark">'
            '<meta charset="utf-8"></head><body>'
            '<pre>{"query": "x&amp;y", "results": []}</pre></body></html>'
        ),
    )
    assert _load_page(browser) == payload.encode()


def test_load_unwraps_the_real_chrome_viewer_markup() -> None:
    """Verbatim shell captured from Chrome, not a hand-written approximation.

    Chrome mounts its JSON formatter in a ``<div>`` AFTER the ``</pre>``, so
    the payload is not the last node in the body.
    """
    payload = '{"query": "opensource", "results": []}'
    browser = _FakeBrowser(
        content=(
            '<html><head><meta name="color-scheme" content="light dark">'
            '<meta charset="utf-8"></head><body>'
            f"<pre>{payload}</pre>"
            '<div class="json-formatter-container"></div>'
            "</body></html>"
        ),
    )
    assert _load_page(browser) == payload.encode()


_FILLED = "<html><body><p>" + "word " * 200 + "</p></body></html>"
_APP_SHELL = (
    '<html><body><div id=root></div><script src="/app.js"></script></body></html>'
)


@pytest.mark.asyncio
async def test_load_waits_for_a_script_to_fill_a_shell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A page whose content a script fills in place must be read once filled.

    claude.com, 2026-10-30: under load, Chrome reported the page complete
    before its scripts ran, and 13 of 16 renders returned 13 visible chars.
    No navigation follows hydration, so only re-reading sees it.
    """

    class _HydratingTab(_ScriptedTab):
        def __init__(self) -> None:
            super().__init__()
            self.reads = 0

        @override
        async def get_content(self) -> str:
            self.reads += 1
            return _APP_SHELL if self.reads < 3 else _FILLED

    _, sleeps = _poll_clock(monkeypatch)
    tab = _HydratingTab()
    body = await _drive(_browser_with(tab), timeout_sec=10.0, shell_wait_sec=2.0)
    assert body == _FILLED.encode()
    assert tab.reads == 3
    assert sleeps == [0.01, 0.01]


def _poll_clock(monkeypatch: pytest.MonkeyPatch) -> tuple[list[float], list[float]]:
    """Advance polling time while retaining real event-loop scheduling."""
    loop = asyncio.get_running_loop()
    # Zero, not the host's uptime: budgets of halves and quarters then add exactly.
    clock = [0.0]
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def sleep(delay: float) -> None:
        sleeps.extend([delay] if delay else [])
        clock[0] += delay
        await real_sleep(0)

    monkeypatch.setattr(loop, "time", lambda: clock[0])
    monkeypatch.setattr(asyncio, "sleep", sleep)
    return clock, sleeps


@pytest.mark.asyncio
async def test_load_default_shell_budget_polls_for_five_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, sleeps = _poll_clock(monkeypatch)
    browser = _FakeBrowser(content=_APP_SHELL)
    assert (
        await _load(
            cast(BrowserPool, _StubPool(browser)),
            "https://example.com/",
            profile_dir=_PROFILE,
            headless=True,
            headers={},
            cookies={},
            timeout_sec=30.0,
            max_redirects=10,
            on_redirect=ignore,
            on_response=ignore,
            allow_private_hosts=False,
        )
        == _APP_SHELL.encode()
    )
    assert sleeps == [0.25] * 20
    assert browser.last_tab is not None
    assert browser.last_tab.content_reads == 21


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "advance", "shell_wait"),
    [
        (_APP_SHELL, 1.0, 1.0),
        ("<html><title>Just a moment...</title></html>", 5.0, 10.0),
    ],
)
async def test_load_stops_at_exact_shell_or_settle_deadline(
    monkeypatch: pytest.MonkeyPatch,
    content: str,
    advance: float,
    shell_wait: float,
) -> None:
    loop = asyncio.get_running_loop()
    clock = [loop.time()]
    monkeypatch.setattr(loop, "time", lambda: clock[0])
    reads: list[str] = []

    class AtDeadline(_FakeTab):
        @override
        async def get_content(self) -> str:
            clock[0] += advance
            reads.append(content)
            return content

    tab = AtDeadline(content=content, href="https://example.com/")
    assert (
        await _drive(_browser_with(tab), timeout_sec=10.0, shell_wait_sec=shell_wait)
        == content.encode()
    )
    assert reads == [content]


@pytest.mark.asyncio
async def test_load_interception_deadline_is_bounded_by_the_whole_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = zendriver._RequestGuard.drain
    checked: list[float] = []

    async def drain(self: zendriver._RequestGuard) -> None:
        now = asyncio.get_running_loop().time()
        assert now < self._deadline <= now + 2.0
        checked.append(self._deadline)
        await original(self)

    monkeypatch.setattr(zendriver._RequestGuard, "drain", drain)
    assert await _drive(_FakeBrowser(), timeout_sec=2.0) == b"<html>ok</html>"
    assert checked


@pytest.mark.asyncio
async def test_load_returns_an_app_shell_that_never_fills_at_its_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock, sleeps = _poll_clock(monkeypatch)
    browser = _FakeBrowser(content=_APP_SHELL)
    started = clock[0]
    body = await _drive(browser, timeout_sec=10.0, shell_wait_sec=0.2)
    assert body == _APP_SHELL.encode()
    assert 0.2 <= clock[0] - started < 0.2 + 2 * 0.01
    assert all(delay in (0.0, 0.01) for delay in sleeps)
    assert browser.last_tab is not None
    assert browser.last_tab.content_reads == 1 + sleeps.count(0.01)
    assert browser.last_tab.closed


def test_load_does_not_wait_on_a_short_page_with_no_script() -> None:
    page = "<html><body>tiny</body></html>"
    browser = _FakeBrowser(content=page)
    started = time.monotonic()
    body = asyncio.run(_drive(browser, timeout_sec=10.0, shell_wait_sec=5.0))
    assert body == page.encode()
    assert time.monotonic() - started < 1.0


def test_load_judges_a_viewed_json_payload_not_chromes_wrapper() -> None:
    """A JSON result naming a vendor must not hold the settle to its deadline.

    The wrapper is HTML, so the payload's ``captcha-delivery.com`` read as a
    DataDome wall and the settle polled for half the budget before returning.
    """
    payload = '{"results": [{"snippet": "blocked by captcha-delivery.com"}]}'
    browser = _FakeBrowser(
        content=(
            '<html><head><meta name="color-scheme" content="light dark">'
            f"</head><body><pre>{payload}</pre></body></html>"
        ),
    )
    assert _load_page(browser, timeout_sec=30.0) == payload.encode()
    assert browser.last_tab is not None
    assert browser.last_tab.content_reads == 1


def test_load_leaves_real_html_alone() -> None:
    """A genuine page containing a ``<pre>`` must not be reduced to it."""
    content = "<html><body><h1>Title</h1><pre>code sample</pre></body></html>"
    assert _load_page(_FakeBrowser(content=content)) == content.encode()


@pytest.mark.parametrize("seed", [False, True])
def test_load_cookie_operations_do_not_borrow_a_closing_sibling_tab(
    monkeypatch: pytest.MonkeyPatch,
    seed: bool,
) -> None:
    class ClosingSibling(_FakeTab):
        @override
        async def send(self, command: object) -> None:
            del command
            await self.close()
            raise RuntimeError("target session was detached")

    sibling = ClosingSibling(content="sibling", href="https://other.example/")
    browser = _FakeBrowser(
        cookies=[_FakeCookie(name="SID", value="1", domain="example.com")],
    )
    monkeypatch.setattr(browser, "tabs", [sibling], raising=False)
    monkeypatch.setattr(browser, "cookies", CookieJar(cast(Browser, browser)))
    seen: list[dict[str, str]] = []
    assert (
        _load_page(
            browser,
            cookies={"CONSENT": "yes"} if seed else {},
            on_response=lambda _s, headers, _u: seen.append(headers),
        )
        == b"<html>ok</html>"
    )
    assert seen == [{"set-cookie": "SID=1"}]
    assert [(c.name, c.value, c.url) for c in browser.connection.cookies.seeded] == (
        [("CONSENT", "yes", "https://example.com/")] if seed else []
    )
    assert not sibling.closed
    assert browser.last_tab is not None
    assert browser.last_tab.closed


def test_load_refuses_a_browser_without_a_devtools_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    browser = _FakeBrowser()
    monkeypatch.setattr(browser, "connection", None)
    with pytest.raises(zendriver.BrowserUnavailableError) as error:
        _load_page(browser)
    assert str(error.value) == "The browser has no DevTools connection."
    assert browser.last_tab is None


def test_load_seeds_cookies_for_the_requested_url() -> None:
    browser = _FakeBrowser()
    _load_page(browser, "https://google.com/search?q=x", cookies={"CONSENT": "YES+"})
    assert [(c.name, c.value, c.url) for c in browser.cookies.seeded] == [
        ("CONSENT", "YES+", "https://google.com/search?q=x"),
    ]


def test_load_seeds_no_cookies_when_none_given() -> None:
    browser = _FakeBrowser()
    _load_page(browser)
    assert browser.cookies.seeded == []


def test_load_opens_the_agent_tab_before_the_requested_url() -> None:
    url = "https://gated.example/page?q=x"
    browser = _FakeBrowser()
    _load_page(browser, url)
    assert browser.gets == ["about:blank#wesearch-agent"]
    assert browser.connection.created == [
        {"url": "about:blank#wesearch-agent", "background": True},
    ]
    assert browser.last_tab is not None
    assert browser.last_tab.navigations == [url]


class _WindowlessBrowser:
    """A headed Chrome left running with every window closed."""

    def __init__(
        self,
        message: str = "Failed to open new tab - no browser is open",
    ) -> None:
        self.message = message
        self.opened: list[tuple[str, bool, bool]] = []

    async def get(
        self,
        url: str,
        new_tab: bool = False,
        new_window: bool = False,
    ) -> _FakeTab:
        self.opened.append((url, new_tab, new_window))
        if new_tab:
            raise _cdp_error(
                "Target.createTarget",
                params={"url": url, "newWindow": False},
                message=self.message,
            )
        return _FakeTab(content="", href=url)


@pytest.mark.asyncio
async def test_a_chrome_with_no_window_open_gets_a_new_window() -> None:
    """Measured: ``webrowser`` failed "Failed to open new tab - no browser is open".

    A new tab needs a window to open in; a new window does not.
    """
    browser = _WindowlessBrowser()
    await zendriver._new_tab(cast(Browser, browser), "about:blank")
    assert browser.opened == [
        ("about:blank", True, False),
        ("about:blank", False, True),
    ]


@pytest.mark.asyncio
async def test_any_other_refusal_to_open_a_tab_is_raised() -> None:
    browser = _WindowlessBrowser(message="Target closed")
    with pytest.raises(ProtocolException, match="Target closed"):
        await zendriver._new_tab(cast(Browser, browser), "about:blank")
    assert len(browser.opened) == 1


@pytest.mark.asyncio
async def test_agent_tab_requires_devtools() -> None:
    with pytest.raises(
        zendriver.BrowserUnavailableError,
        match=r"^The browser has no DevTools connection\.$",
    ):
        await zendriver.open_agent_tab(cast(Browser, _ConnectionlessBrowser()))


@pytest.mark.asyncio
async def test_agent_waits_for_its_own_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    browser = _FakeBrowser()
    other = _tab_showing("other", "visible")
    other.url = "about:blank#wesearch-agent"
    opening = _FakeTab(content="", href="")
    browser.tabs = [other, opening]
    refresh = AsyncMock(side_effect=[None, None])

    async def update() -> None:
        await refresh()
        if refresh.await_count == 2:
            opening.url = other.url

    wait = AsyncMock()
    budgets: list[float] = []
    timeout_at = asyncio.timeout_at

    def record(when: float) -> asyncio.Timeout:
        budgets.append(when - asyncio.get_running_loop().time())
        return timeout_at(when)

    monkeypatch.setattr(browser, "update_targets", update)
    monkeypatch.setattr(browser, "wait", wait, raising=False)
    monkeypatch.setattr(asyncio, "timeout_at", record)
    assert await zendriver.open_agent_tab(cast(Browser, browser)) is opening
    assert opening.url == other.url
    assert budgets == [pytest.approx(10.0, abs=0.5)]
    wait.assert_awaited_once_with(0.05)


@pytest.mark.asyncio
@pytest.mark.parametrize("close_fails", [False, True])
async def test_interrupted_agent_open_closes_only_its_target(
    monkeypatch: pytest.MonkeyPatch,
    close_fails: bool,
) -> None:
    browser = _FakeBrowser()
    send = browser.connection.send
    budgets: list[float | None] = []
    timeout = asyncio.timeout

    async def close(command: Generator[dict[str, object], object, object]) -> object:
        sent = await send(command)
        if close_fails and browser.connection.closed_targets:
            raise ConnectionError("closed")
        return sent

    def record(delay: float | None) -> asyncio.Timeout:
        budgets.append(delay)
        return timeout(delay)

    monkeypatch.setattr(browser.connection, "send", close)
    monkeypatch.setattr(browser, "update_targets", AsyncMock(side_effect=TimeoutError))
    monkeypatch.setattr(asyncio, "timeout", record)
    with pytest.raises(TimeoutError):
        await zendriver.open_agent_tab(cast(Browser, browser))
    assert browser.connection.closed_targets == [_TAB_ID]
    assert budgets == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize("windowless", [True, False])
async def test_only_a_windowless_chrome_retries_in_background(
    monkeypatch: pytest.MonkeyPatch,
    windowless: bool,
) -> None:
    browser = _FakeBrowser()
    error = _cdp_error(
        "Target.createTarget",
        params={},
        message="no browser is open" if windowless else "Target closed",
    )
    calls: list[object] = []
    send = browser.connection.send

    async def create(command: Generator[dict[str, object], object, object]) -> object:
        calls.append(await send(command))
        if len(calls) == 1:
            raise error
        return calls[0]

    monkeypatch.setattr(browser.connection, "send", create)
    if windowless:
        await zendriver.open_agent_tab(cast(Browser, browser))
    else:
        with pytest.raises(ProtocolException, match="Target closed"):
            await zendriver.open_agent_tab(cast(Browser, browser))
    first = {"url": "about:blank#wesearch-agent", "background": True}
    assert browser.connection.created == (
        [first, {**first, "newWindow": True}] if windowless else [first]
    )


def test_load_settles_on_half_the_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """A page still walled at half the budget returns its wall, not a timeout."""
    budgets: list[float] = []
    real_wait_for = asyncio.wait_for

    async def record(
        awaitable: Awaitable[object],
        timeout: float | None = None,  # noqa: ASYNC109 -- mirrors asyncio.wait_for.
    ) -> object:
        budgets.append(-1.0 if timeout is None else timeout)
        return await real_wait_for(awaitable, timeout)

    monkeypatch.setattr(asyncio, "wait_for", record)
    browser = _FakeBrowser(
        documents=["<html><title>Just a moment...</title></html>", "<html>ok</html>"],
    )
    assert _load_page(browser, timeout_sec=8.0) == b"<html>ok</html>"
    assert 3.9 < budgets[0] <= 4.0, budgets


def test_load_timeout_includes_browser_acquisition() -> None:
    """A caller falls back from an absent browser, never from a timed-out page."""

    class _SlowPool:
        async def browser(self, profile_dir: Path, *, headless: bool) -> _FakeBrowser:
            del profile_dir, headless
            await asyncio.Event().wait()
            raise AssertionError("Browser acquisition escaped the timeout.")

    with pytest.raises(zendriver.BrowserUnavailableError, match="still starting"):
        asyncio.run(
            _load(
                cast(BrowserPool, _SlowPool()),
                "https://example.com/",
                profile_dir=_PROFILE,
                headless=True,
                headers={},
                cookies={},
                timeout_sec=0.001,
                max_redirects=10,
                on_redirect=ignore,
                on_response=ignore,
                allow_private_hosts=False,
            ),
        )


class _RaisingCloseTab(_FakeTab):
    """A tab whose ``close`` fails outright rather than hanging."""

    def __init__(self, *, content: str, href: str) -> None:
        super().__init__(content=content, href=href)
        self.error = RuntimeError("close blew up")

    @override
    async def close(self) -> None:
        self.closed = True
        raise self.error


class _RaisingCloseBrowser(_FakeBrowser):
    """A browser handing out :class:`_RaisingCloseTab`."""

    @override
    async def get(self, url: str, new_tab: bool = False) -> _FakeTab:
        del new_tab
        self.gets.append(url)
        self.last_tab = _RaisingCloseTab(
            content="<html><title>Plain</title>ok</html>",
            href="",
        )
        return self.last_tab


def test_a_failing_tab_close_does_not_mask_the_fetch_it_cleans_up_after() -> None:
    """Teardown reports nothing over the caller.

    The tab close runs in ``_load``'s ``finally``, so an exception it let
    escape would replace whatever the fetch was about to return OR raise.
    """
    assert _load_page(_RaisingCloseBrowser()) == b"<html><title>Plain</title>ok</html>"


class _WedgedTab(_FakeTab):
    """A tab whose navigation AND close both never return.

    Models one wedged CDP connection: ``Page.navigate`` waits on a reply that
    never arrives, and ``Tab.close`` then awaits a reply with no ceiling.
    """

    @override
    async def navigate(self, url: str) -> None:
        self.navigations.append(url)
        await asyncio.Event().wait()
        raise AssertionError("The navigation was never cancelled.")

    @override
    async def close(self) -> None:
        self.closed = True
        await asyncio.Event().wait()
        raise AssertionError("The close was never bounded.")


class _WedgedBrowser(_FakeBrowser):
    """A browser handing out :class:`_WedgedTab`."""

    @override
    async def get(self, url: str, new_tab: bool = False) -> _FakeTab:
        del new_tab
        self.gets.append(url)
        self.last_tab = _WedgedTab(content="<html>ok</html>", href="")
        return self.last_tab


def test_load_reports_its_own_timeout_when_teardown_also_wedges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled load must still finish, so the caller sees the budget.

    An ``asyncio.timeout`` scope delivers exactly ONE cancellation. When it
    lands on the navigation, the tab close runs with that cancellation already
    spent -- so an unbounded close parks there forever and the coroutine NEVER
    completes. The close's own 5s ceiling is shrunk to keep this fast.
    """
    browser = _WedgedBrowser()
    real_timeout = asyncio.timeout
    budgets: list[float | None] = []

    def timeout(delay: float | None) -> asyncio.Timeout:
        budgets.append(delay)
        return real_timeout(0.01 if delay == 5.0 else delay)

    monkeypatch.setattr(asyncio, "timeout", timeout)

    async def go() -> float:
        before = asyncio.all_tasks()
        started = time.monotonic()
        with pytest.raises(TimeoutError) as error:
            await _drive(browser, timeout_sec=0.01)
        assert isinstance(error.value.__cause__, asyncio.CancelledError)
        assert asyncio.all_tasks() - before == set(), "the close task was not reaped"
        return time.monotonic() - started

    # Outside ``raises``: an unbounded close must fail on the outer deadline.
    elapsed = asyncio.run(real_timeout_wait(go(), 1.0), loop_factory=FakeClockLoop)
    assert elapsed < 0.5, f"teardown outlived its budget: {elapsed:.2f}s"
    assert budgets == [0.01, 5.0]
    assert browser.last_tab is not None
    assert browser.last_tab.navigations == ["https://example.com/"]
    assert browser.last_tab.closed


async def real_timeout_wait[T](coro: Coroutine[object, object, T], delay: float) -> T:
    """Await ``coro`` under ``asyncio.wait_for``, untouched by a patched timeout."""
    return await asyncio.wait_for(coro, timeout=delay)


@pytest.mark.asyncio
async def test_load_uses_one_overall_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every step wait must shrink against ONE deadline, never restart it."""
    browser = _FakeBrowser(
        documents=["<html><title>Just a moment...</title></html>", "<html>ok</html>"],
    )
    # The host's clock is its uptime. From one just below 256, a 2.5s budget
    # crosses it, and the sum rounds: 2.4999999999999716 failed CI (2026-12-03).
    monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: 254.0 + 2.0**-45)
    clock, _ = _poll_clock(monkeypatch)
    budgets: list[float | None] = []
    real_wait_for = asyncio.wait_for

    async def record_budget(
        awaitable: Awaitable[object],
        timeout: float | None = None,  # noqa: ASYNC109 -- Mirrors asyncio.wait_for.
    ) -> object:
        budgets.append(timeout)
        result = await real_wait_for(awaitable, timeout)
        clock[0] += 0.25
        return result

    monkeypatch.setattr(asyncio, "wait_for", record_budget)
    assert await _drive(browser, timeout_sec=5.0) == b"<html>ok</html>"
    assert budgets == [2.5, 2.25]


def test_load_returns_a_rendered_widget_page_without_classifying_it() -> None:
    body = '<html><div id="cf_chl_widget"></div></html>'
    # Small: this body IS challenge markup, so the settle poll waits out its
    # budget before giving up.
    loaded = _load_page(
        _FakeBrowser(content=body),
        timeout_sec=0.02,
        loop_factory=FakeClockLoop,
    )
    assert loaded == body.encode()


def test_load_waits_out_a_cloudflare_interstitial() -> None:
    # The interstitial reaches readyState "complete" on its own -- it IS a loaded
    # document -- and only then does its JS navigate to the real page (measured
    # live: 5516 bytes at complete, 380404 bytes after the handoff).
    real = "<html><title>Real Page</title>body</html>"
    browser = _FakeBrowser(
        documents=["<html><title>Just a moment...</title></html>", real],
    )
    assert _load_page(browser, "https://walled.example/", timeout_sec=30.0) == (
        real.encode()
    ), "browser transport returned the Cloudflare interstitial"


def test_load_waits_for_the_new_document_to_parse() -> None:
    # A main-frame navigation COMMITS the new document before it parses, so a
    # read right after the event sees a bare <head>: right title, no body.
    real = "<html><title>Real Page</title>the whole body</html>"
    browser = _FakeBrowser(
        documents=["<html><title>Just a moment...</title></html>", real],
        parsing="<html><title>Real Page</title></html>",
    )
    assert _load_page(browser, "https://walled.example/", timeout_sec=30.0) == (
        real.encode()
    ), "harvested the document mid-parse: right title, empty body"


def test_load_returns_promptly_when_no_challenge() -> None:
    browser = _FakeBrowser(content="<html><title>Plain</title>ok</html>")
    assert _load_page(browser, timeout_sec=30.0) == (
        b"<html><title>Plain</title>ok</html>"
    )
    assert browser.last_tab is not None
    assert browser.last_tab.content_reads == 1


def test_load_gives_up_on_an_unclearable_challenge() -> None:
    walled = "<html><title>Just a moment...</title></html>"
    browser = _FakeBrowser(content=walled)
    loaded = _load_page(
        browser,
        "https://walled.example/",
        timeout_sec=0.02,
        loop_factory=FakeClockLoop,
    )
    assert loaded == walled.encode()
    assert browser.last_tab is not None
    assert browser.last_tab.closed is True


def test_load_allows_embedded_captcha_on_rendered_page() -> None:
    body = '<html><div class="g-recaptcha"></div></html>'
    assert _load_page(_FakeBrowser(content=body)) == body.encode()


def _paused_patterns(tab: _FakeTab) -> list[dict[str, str]]:
    """Return the request patterns the tab's ``Fetch.enable`` paused on."""
    enable = next(
        c
        for c in tab.wire_commands
        if from_plain(c.get("method"), str, default="") == "Fetch.enable"
    )
    return from_plain(
        from_plain(
            enable.get("params"),
            dict[str, object],
            default=dict[str, object](),
        ).get("patterns"),
        list[dict[str, str]],
        default=list[dict[str, str]](),
    )


def _continued_headers(tab: _FakeTab) -> dict[str, str]:
    """Return the headers the guard released a continued request with."""
    payload = next(
        (
            c
            for c in tab.wire_commands
            if from_plain(c.get("method"), str, default="") == "Fetch.continueRequest"
        ),
        None,
    )
    assert payload is not None, "the request was never continued"
    entries = from_plain(
        from_plain(
            payload.get("params"),
            dict[str, object],
            default=dict[str, object](),
        ).get("headers"),
        list[object],
        default=list[object](),
    )
    return {
        from_plain(
            from_plain(entry, dict[str, object]).get("name"),
            str,
            default="",
        ).lower(): from_plain(
            from_plain(entry, dict[str, object]).get("value"),
            str,
            default="",
        )
        for entry in entries
    }


# Whether an override was sent AT ALL: ``Cookie`` applies intermittently under one and
# no override survives a redirect hop, so sending one is the hazard.
def _continue_override(tab: _FakeTab) -> dict[str, str] | None:
    """Return the header OVERRIDE the guard sent, or ``None`` if it sent none."""
    payload = next(
        (
            c
            for c in tab.wire_commands
            if from_plain(c.get("method"), str, default="") == "Fetch.continueRequest"
        ),
        None,
    )
    assert payload is not None, "the request was never continued"
    params = from_plain(
        payload.get("params"),
        dict[str, object],
        default=dict[str, object](),
    )
    if "headers" not in params:
        return None
    return _continued_headers(tab)


def _extra_http_headers(tab: _FakeTab) -> dict[str, str]:
    """Return the headers installed tab-wide via ``setExtraHTTPHeaders``."""
    payload = next(
        (
            c
            for c in tab.wire_commands
            if from_plain(c.get("method"), str, default="")
            == "Network.setExtraHTTPHeaders"
        ),
        None,
    )
    if payload is None:
        return {}
    installed = from_plain(
        from_plain(
            payload.get("params"),
            dict[str, object],
            default=dict[str, object](),
        ).get("headers"),
        dict[str, object],
        default=dict[str, object](),
    )
    return {name.lower(): from_plain(value, str) for name, value in installed.items()}


# ``headers`` are the ones Chrome reports ALREADY on the paused request, which include
# whatever ``set_extra_http_headers`` installed on the tab.
def _request_paused(
    url: str,
    headers: dict[str, str] | None = None,
    *,
    request_id: str = "req-1",
    resource_type: network.ResourceType = network.ResourceType.DOCUMENT,
    frame: str = _TAB_ID,
) -> fetch.RequestPaused:
    """Return a real ``RequestPaused``, by default for a main-frame document."""
    request = network.Request(
        url=url,
        method="GET",
        headers=network.Headers(headers or {}),
        initial_priority=network.ResourcePriority.HIGH,
        referrer_policy="no-referrer",
    )
    return fetch.RequestPaused(
        request_id=fetch.RequestId(request_id),
        request=request,
        frame_id=page.FrameId(frame),
        resource_type=resource_type,
        response_error_reason=None,
        response_status_code=None,
        response_status_text=None,
        response_headers=None,
        network_id=None,
        redirected_request_id=None,
    )


def _resolve_one_after_two(
    two_resolved: threading.Event,
    url: str,
    *,
    allow_private_hosts: bool,
) -> None:
    """Resolve ``/one`` only once ``/two`` has, or after 0.05s if it never does."""
    del allow_private_hosts
    if url.endswith("/one"):
        two_resolved.wait(timeout=0.05)
    else:
        two_resolved.set()


class TestBrowserHonorsPrivateHostsPerHop:
    """Chrome follows redirects itself, so each hop must be checked before it runs.

    The header transports re-validate every hop; the browser leg once validated
    only the URL the CALLER passed and then handed navigation to Chrome, which
    fetched every subsequent hop with nothing watching.
    """

    @classmethod
    def _run(
        cls,
        browser: _FakeBrowser,
        *,
        url: str = "https://public.example/start",
        allow_private_hosts: bool = False,
        on_redirect: Callable[[str], None] = ignore,
        headers: dict[str, str] | None = None,
        max_redirects: int = 10,
    ) -> _FakeTab:
        """Drive one load and return the tab that served it."""
        asyncio.run(
            _drive(
                browser,
                url,
                headers=headers,
                allow_private_hosts=allow_private_hosts,
                on_redirect=on_redirect,
                max_redirects=max_redirects,
            ),
        )
        assert browser.last_tab is not None
        return browser.last_tab

    def test_a_hop_adding_no_header_keeps_chromes_own_header_set(self) -> None:
        """A guard that adds nothing must not rewrite the request's headers.

        An override on ``Fetch.continueRequest`` is unreliable: ``Cookie`` is
        overridden INTERMITTENTLY (crbug 40762053), and overrides do not extend
        to later redirect hops. Measured live, an echo override got Cloudflare's
        wall where the no-override control got the page.
        """
        browser = _FakeBrowser(
            paused_events=[
                _request_paused("https://public.example/next", {"accept": "text/html"}),
            ],
        )
        tab = self._run(browser)
        assert tab.continued_requests == ["req-1"]
        assert _continue_override(tab) is None

    def test_caller_headers_do_not_cross_an_origin_boundary(self) -> None:
        """A caller credential must not follow a redirect to another origin.

        ``set_extra_http_headers`` is TAB-scoped, so Chrome re-sends whatever
        was installed on every hop that tab makes. The credential is withheld
        from it and the cross-origin hop continues without an override.
        """
        browser = _FakeBrowser(
            paused_events=[
                _request_paused("https://evil.example/steal", {"accept": "text/html"}),
            ],
        )
        tab = self._run(
            browser,
            headers={"Authorization": "Bearer secret", "Accept": "text/html"},
        )
        assert _continue_override(tab) is None
        assert "authorization" not in _extra_http_headers(tab)
        # A non-credential header is not the hazard and must still travel.
        assert _extra_http_headers(tab).get("accept") == "text/html"

    def test_a_same_origin_subresource_carries_credentials_and_is_not_a_hop(
        self,
    ) -> None:
        """A site behind Basic auth must get its CSS and scripts authenticated.

        SearXNG behind Basic auth, 2026-10-30: its CSS answered an unauthenticated
        request 401, Chrome waited on a login prompt, and the load timed out.
        """
        hops: list[str] = []
        browser = _FakeBrowser(
            paused_events=[
                _request_paused(
                    "https://public.example/static/app.css",
                    resource_type=network.ResourceType.STYLESHEET,
                ),
            ],
        )
        tab = self._run(
            browser,
            headers={"Authorization": "Basic dTpw"},
            on_redirect=hops.append,
            max_redirects=0,
        )
        assert _continued_headers(tab)["authorization"] == "Basic dTpw"
        assert hops == []
        # No resource type: Chrome rejects some of the enum's values in a filter.
        assert {"urlPattern": "*", "requestStage": "Request"} in _paused_patterns(tab)

    def test_without_credentials_every_request_is_paused(self) -> None:
        assert _paused_patterns(self._run(_FakeBrowser())) == [
            {"urlPattern": "*", "requestStage": "Request"},
        ]

    def test_caller_headers_survive_a_same_origin_hop(self) -> None:
        # Same origin is what the header was seeded FOR.
        browser = _FakeBrowser(
            paused_events=[_request_paused("https://public.example/next")],
        )
        tab = self._run(browser, headers={"Authorization": "Bearer secret"})
        assert _continued_headers(tab)["authorization"] == "Bearer secret"

    def test_an_entitled_header_replaces_chromes_row_rather_than_adding_one(
        self,
    ) -> None:
        """One header name must yield ONE row, whatever case the caller used.

        Chrome reports the paused request's headers Title-Cased, so a caller
        spelling one lower-case produced BOTH keys and two rows on the wire.
        """
        browser = _FakeBrowser(
            paused_events=[
                _request_paused(
                    "https://public.example/next",
                    {"Authorization": "chrome-own", "Accept": "text/html"},
                ),
            ],
        )
        tab = self._run(browser, headers={"authorization": "caller"})
        payload = next(
            c
            for c in tab.wire_commands
            if from_plain(c.get("method"), str, default="") == "Fetch.continueRequest"
        )
        entries = from_plain(
            from_plain(
                payload.get("params"),
                dict[str, object],
                default=dict[str, object](),
            ).get("headers"),
            list[object],
            default=list[object](),
        )
        names = [
            from_plain(
                from_plain(e, dict[str, object]).get("name"),
                str,
                default="",
            ).lower()
            for e in entries
        ]
        assert names.count("authorization") == 1, f"duplicate row: {names}"
        assert _continued_headers(tab) == {
            "authorization": "caller",
            "accept": "text/html",
        }

    def test_origin_bound_headers_are_never_installed_tab_wide(self) -> None:
        """An origin-bound header must be attached per hop, never tab-wide.

        ``set_extra_http_headers`` applies to EVERY request the tab makes,
        subresources included, and those are not intercepted.
        """
        browser = _FakeBrowser()
        tab = self._run(
            browser,
            headers={"Authorization": "Bearer secret", "Accept": "text/html"},
        )
        installed = _extra_http_headers(tab)
        assert "authorization" not in installed
        assert installed.get("accept") == "text/html"

    def test_origin_bound_headers_use_the_shared_redirect_contract(self) -> None:
        """The browser leg must withhold what the header transports drop.

        ``ORIGIN_BOUND`` includes the extended client hints, not just
        credentials; a hint treated as origin-free would be installed tab-wide.
        """
        browser = _FakeBrowser(
            paused_events=[
                _request_paused("https://public.example/next", {"accept": "text/html"}),
            ],
        )
        tab = self._run(
            browser,
            headers={"Sec-CH-UA-Model": "Pixel", "Accept": "text/html"},
        )
        assert _extra_http_headers(tab).get("sec-ch-ua-model") is None
        assert _continued_headers(tab).get("sec-ch-ua-model") == "Pixel"

    def test_no_extra_headers_are_installed_without_ambient_headers(self) -> None:
        tab = self._run(_FakeBrowser(), headers={"Authorization": "x"})
        methods = [c["method"] for c in tab.wire_commands]
        assert methods == [
            "Fetch.enable",
            "Page.setWebLifecycleState",
            "Emulation.setFocusEmulationEnabled",
            "Page.navigate",
            "Page.getNavigationHistory",
            "Page.setWebLifecycleState",
            "Fetch.disable",
        ]

    def test_private_redirect_target_is_refused_before_it_is_fetched(self) -> None:
        browser = _FakeBrowser(
            paused_events=[_request_paused("http://127.0.0.1:1/secret")],
        )
        with pytest.raises(ValueError, match="non-public"):
            self._run(browser)
        tab = browser.last_tab
        assert tab is not None
        # Failed, not continued: the loopback hop must never reach the socket.
        assert tab.failed_requests == ["req-1"]
        assert tab.continued_requests == []

    def test_public_redirect_target_is_allowed(self) -> None:
        browser = _FakeBrowser(
            paused_events=[_request_paused("https://example.com/next")],
        )
        tab = self._run(browser)
        assert tab.continued_requests == ["req-1"]
        assert tab.failed_requests == []

    def test_allow_private_hosts_permits_a_private_target(self) -> None:
        # The caller's statement that it authored the URL: a loopback SearXNG
        # instance must still be reachable through the browser.
        browser = _FakeBrowser(
            paused_events=[_request_paused("http://127.0.0.1:8888/next")],
        )
        tab = self._run(
            browser,
            url="http://127.0.0.1:8888/search",
            allow_private_hosts=True,
        )
        assert tab.continued_requests == ["req-1"]
        assert tab.failed_requests == []

    def test_on_redirect_fires_before_the_hop_is_followed(self) -> None:
        browser = _FakeBrowser(
            paused_events=[_request_paused("https://example.com/next")],
        )
        seen: list[str] = []
        tab = self._run(browser, on_redirect=seen.append)
        assert seen == ["https://example.com/next"]
        assert tab.continued_requests == ["req-1"]

    def test_on_redirect_raising_aborts_the_hop(self) -> None:
        def refuse(url: str) -> None:
            del url
            raise RuntimeError("caller refused the hop")

        browser = _FakeBrowser(
            paused_events=[_request_paused("https://example.com/next")],
        )
        with pytest.raises(RuntimeError, match="caller refused the hop"):
            self._run(browser, on_redirect=refuse)
        tab = browser.last_tab
        assert tab is not None
        assert tab.failed_requests == ["req-1"]
        assert tab.continued_requests == []

    def test_a_redirect_refusal_reaches_the_caller(self) -> None:
        """A caller's refusal must surface as its own error, not a dropped connection.

        Google answers a flagged IP with a redirect to /sorry, which
        ``GoogleSorryError`` refuses. Reported as status 0 instead, the gate never
        locked the site and every caller kept retrying into the ban.
        """

        def sorry(url: str) -> None:
            raise GoogleSorryError("flagged", url=url)

        tab = _FakeTab(
            content="",
            href="",
            paused_events=[_request_paused("https://www.google.com/sorry/index")],
        )
        tab.navigation_error = "net::ERR_ACCESS_DENIED"
        with pytest.raises(GoogleSorryError):
            asyncio.run(
                _drive(
                    _browser_with(tab),
                    "https://www.google.com/search?q=x",
                    on_redirect=sorry,
                ),
            )
        assert tab.failed_requests == ["req-1"]

    def test_a_canonicalized_initial_request_is_not_a_hop(self) -> None:
        """Chrome normalizes the URL it was given; that is not a redirect."""
        browser = _FakeBrowser(
            href="https://example.com/",
            paused_events=[_request_paused("https://example.com/")],
        )
        seen: list[str] = []
        self._run(browser, url="https://example.com", on_redirect=seen.append)
        assert seen == []

    def test_a_fragment_only_difference_is_not_a_hop(self) -> None:
        """A fragment is never sent, so its absence on the wire is not a hop."""
        browser = _FakeBrowser(
            paused_events=[_request_paused("https://example.com/page")],
        )
        seen: list[str] = []
        self._run(
            browser,
            url="https://example.com/page#section",
            on_redirect=seen.append,
        )
        assert seen == []

    def test_a_hop_back_to_the_starting_url_is_still_a_hop(self) -> None:
        """``A -> B -> A`` must report both hops, including the return."""
        browser = _FakeBrowser(
            href="https://a.example/start",
            paused_events=[
                _request_paused("https://b.example/next", request_id="hop-1"),
                _request_paused("https://a.example/start", request_id="hop-2"),
            ],
        )
        seen: list[str] = []
        self._run(browser, url="https://a.example/start", on_redirect=seen.append)
        assert seen == ["https://b.example/next", "https://a.example/start"]

    def test_no_hop_reports_nothing(self) -> None:
        seen: list[str] = []
        self._run(
            _FakeBrowser(href="https://example.com/x"),
            url="https://example.com/x",
            on_redirect=seen.append,
        )
        assert seen == []

    def test_a_redirect_budget_of_zero_refuses_the_hop(self) -> None:
        """``max_redirects=0`` must stop the browser leg too."""
        browser = _FakeBrowser(
            paused_events=[_request_paused("https://public.example/next")],
        )
        with pytest.raises(FetchError):
            self._run(browser, max_redirects=0)
        tab = browser.last_tab
        assert tab is not None
        assert tab.failed_requests == ["req-1"]
        assert tab.continued_requests == []

    def test_a_redirect_budget_bounds_the_chain(self) -> None:
        """One hop is allowed at ``max_redirects=1``; the second is refused."""
        browser = _FakeBrowser(
            paused_events=[
                _request_paused("https://public.example/one", request_id="hop-1"),
                _request_paused("https://public.example/two", request_id="hop-2"),
            ],
        )
        with pytest.raises(FetchError):
            self._run(browser, max_redirects=1)
        tab = browser.last_tab
        assert tab is not None
        assert tab.continued_requests == ["hop-1"]
        assert tab.failed_requests == ["hop-2"]

    def test_hops_count_in_arrival_order_whatever_their_lookups_take(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A slow lookup for the first hop must not let the second take its slot."""
        monkeypatch.setattr(
            zendriver,
            "pinned_host",
            partial(_resolve_one_after_two, threading.Event()),
        )
        browser = _FakeBrowser(
            paused_events=[
                _request_paused("https://public.example/one", request_id="hop-1"),
                _request_paused("https://public.example/two", request_id="hop-2"),
            ],
        )
        with pytest.raises(FetchError):
            self._run(browser, max_redirects=1)
        tab = browser.last_tab
        assert tab is not None
        assert tab.continued_requests == ["hop-1"]
        assert tab.failed_requests == ["hop-2"]

    def test_an_iframe_document_is_not_a_hop(self) -> None:
        """An iframe loads beside the page; it does not move the page.

        Measured live: a page with one cross-site iframe reported the iframe's URL
        to ``on_redirect`` and spent a redirect on it.
        """
        browser = _FakeBrowser(
            paused_events=[
                _request_paused("https://ads.example/frame", frame="iframe-1"),
            ],
        )
        seen: list[str] = []
        tab = self._run(browser, on_redirect=seen.append, max_redirects=0)
        assert seen == []
        assert tab.continued_requests == ["req-1"]
        assert tab.failed_requests == []

    def test_a_refused_iframe_is_blocked_without_failing_the_page(self) -> None:
        """A private iframe is refused like any subresource; the page still loads."""
        browser = _FakeBrowser(
            paused_events=[
                _request_paused("http://127.0.0.1:1/router", frame="iframe-1"),
            ],
        )
        tab = self._run(browser)
        assert tab.failed_requests == ["req-1"]
        assert tab.continued_requests == []

    def test_interception_covers_every_resource_type(self) -> None:
        """Subresources must not reach private hosts before policy validation."""
        tab = self._run(_FakeBrowser())
        assert tab.wire_commands[0] == {
            "method": "Fetch.enable",
            "params": {"patterns": [{"requestStage": "Request", "urlPattern": "*"}]},
        }


@pytest.mark.asyncio
async def test_request_guard_keeps_tab_and_other_handlers_for_reuse() -> None:
    tab = _FakeTab(content="ok", href="https://public.example/")
    tab.add_handler(fetch.RequestPaused, ignore)
    for _ in range(2):
        async with zendriver.guard_requests(
            cast(Tab, tab),
            deadline=asyncio.get_running_loop().time() + 1,
        ) as guard:
            assert guard._finished is False
            tab.pause_request(_request_paused("https://public.example/"))
            await guard.drain()
        assert tab.paused_handlers == [ignore]
        assert not tab.closed
        await guard.on_paused(
            _request_paused("https://public.example/late", request_id="late"),
        )
    assert tab.continued_requests == ["req-1", "req-1"]
    assert [c["method"] for c in tab.wire_commands].count("Fetch.disable") == 2
    assert tab.handlers == []


class _CommitLaterTab(_FakeTab):
    """Replies to ``Page.navigate`` with its own loader and commits only when told.

    Chrome replies when the navigation is ready to commit; the commit, a main-frame
    ``FrameNavigated``, follows. The base fake's own commit names its stale loader.
    """

    def __init__(
        self,
        *,
        loader: str | None = None,
        download: bool = False,
        commit_first: bool = False,
    ) -> None:
        super().__init__(content="ok", href="https://public.example/")
        self.loader = loader
        self.download = download
        self.commit_first = commit_first

    @override
    async def send(self, command: object) -> object:
        raw = next(command) if isinstance(command, GeneratorType) else None
        reply = await super().send(_replayed(raw))
        if _wire(raw).get("method") != "Page.navigate":
            return reply
        if self.commit_first and self.loader is not None:
            # The commit's event reaches the client before the reply does.
            self.commit(self.loader)
            for _ in range(4):
                await asyncio.sleep(0)
        return ("main", self.loader, None, self.download)

    def commit(self, loader: str, *, parent: str | None = None) -> None:
        event = _main_frame_navigated()
        event.frame.loader_id = network.LoaderId(loader)
        event.frame.parent_id = None if parent is None else page.FrameId(parent)
        self._dispatch(self.handlers, event)


@pytest.mark.asyncio
async def test_request_guard_counts_main_frame_commits_for_whoever_waits() -> None:
    tab = _CommitLaterTab()
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
    ) as guard:
        assert guard.commits == 0
        tab.commit("child", parent="main")
        tab.commit("first")
        for _ in range(8):
            await asyncio.sleep(0)
        assert guard.commits == 1  # A child frame's commit is not the page's.
        waiting = asyncio.create_task(guard.wait_for_commit(after=1))
        for _ in range(8):
            await asyncio.sleep(0)
        assert not waiting.done()
        tab.commit("second")
        await asyncio.wait_for(waiting, timeout=1)
        assert guard.commits == 2


@pytest.mark.asyncio
async def test_request_guard_navigation_returns_only_once_chrome_commits_it() -> None:
    """Measured on Chrome 158: history reads failed from the reply to the finish.

    Until the commit Chrome's Page domain tracks the new, inactive frame host, and
    ``Page.getNavigationHistory`` fails with "Not attached to an active page". This
    wait covers the reply to the commit; ``page_url`` waits out the rest.
    """
    tab = _CommitLaterTab(loader="next")
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
    ) as guard:
        assert guard.commits == 0
        going = asyncio.create_task(guard.navigate("https://public.example/"))
        # The base fake commits its stale loader right after the reply: give it
        # ample turns to arrive, and to end the wait wrongly.
        for _ in range(32):
            await asyncio.sleep(0)
        assert "loader" in guard._committed
        tab.commit("next", parent="main")
        for _ in range(32):
            await asyncio.sleep(0)
        # Neither the stale loader's commit nor a child frame's ends the wait.
        assert not going.done()
        tab.commit("next")
        await asyncio.wait_for(going, timeout=1)
        # The stale loader's commit and this one; never the child frame's.
        assert guard.commits == 2
    assert tab.handlers == []


@pytest.mark.asyncio
async def test_request_guard_navigation_counts_a_commit_that_lands_before_the_reply() -> (
    None
):
    tab = _CommitLaterTab(loader="next", commit_first=True)
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
    ) as guard:
        await asyncio.wait_for(guard.navigate("https://public.example/"), timeout=1)


@pytest.mark.asyncio
async def test_request_guard_navigation_that_never_commits_ends_at_the_deadline() -> (
    None
):
    tab = _CommitLaterTab(loader="next")
    loop = asyncio.get_running_loop()
    started = loop.time()
    with pytest.raises(TimeoutError):
        async with zendriver.guard_requests(
            cast(Tab, tab),
            deadline=started + 0.05,
        ) as guard:
            await guard.navigate("https://public.example/")
    assert loop.time() - started < 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("loader", "download"),
    [(None, False), ("next", True)],
    ids=["same-document", "download"],
)
async def test_request_guard_navigation_that_commits_no_document_returns_at_once(
    loader: str | None,
    download: bool,
) -> None:
    tab = _CommitLaterTab(loader=loader, download=download)
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
    ) as guard:
        await asyncio.wait_for(guard.navigate("https://public.example/#a"), timeout=1)


class _DetachedTab(_CommitLaterTab):
    """Answers a history read as Chrome does between a navigation's reply and commit."""

    def __init__(
        self,
        *,
        message: str = "Not attached to an active page",
        round_trip_error: str = "",
    ) -> None:
        super().__init__()
        self.message = message
        self.round_trip_error = round_trip_error
        self.detached = True
        # Set when the navigation finishes: DevTools then lets a renderer's
        # command through, after it has switched to the committed frame host.
        self.finished = asyncio.Event()
        self.evaluated: list[object] = []

    @override
    async def send(self, command: object) -> object:
        raw = next(command) if isinstance(command, GeneratorType) else None
        method = _wire(raw).get("method")
        if method == "Runtime.evaluate":
            self.evaluated.append(_wire(raw).get("params"))
            if error := self.round_trip_error:
                # Chromium's sequence: the error once. After a crash the old
                # frame host is live again; a reattach comes at a later
                # navigation's ready-to-commit, which is still to finish.
                self.round_trip_error = ""
                self.detached = not error.startswith("Target crashed")
                raise ProtocolException({"message": error, "code": -32_000})
            await self.finished.wait()
            self.detached = False
            return None
        if self.detached and method == "Page.getNavigationHistory":
            raise ProtocolException({"message": self.message, "code": -32_000})
        return await super().send(_replayed(raw))


def _replayed(raw: object) -> Generator[object]:
    """Yield a CDP verb's wire dict again, for a fake that already read it."""
    yield raw


def _wire(raw: object) -> dict[str, object]:
    """Return a CDP verb's wire dict, or an empty one for a command that has none."""
    return from_plain(raw, dict[str, object], default=dict[str, object]())


@pytest.mark.asyncio
async def test_page_url_reads_the_committed_entry() -> None:
    tab = _CommitLaterTab()
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
    ) as guard:
        assert await guard.page_url() == "https://public.example/"


@pytest.mark.asyncio
async def test_page_url_mid_navigation_reads_once_the_navigation_finishes() -> None:
    """Measured on Chrome 158: a page's own redirect failed reads in 30 of 30 runs."""
    tab = _DetachedTab()
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
    ) as guard:
        reading = asyncio.create_task(guard.page_url())
        # Measured: a read just after the commit's event still failed, so the
        # commit alone must not end the wait.
        tab.commit("redirected")
        for _ in range(32):
            await asyncio.sleep(0)
        assert not reading.done()
        tab.finished.set()
        assert await asyncio.wait_for(reading, timeout=1) == "https://public.example/"
    # A script with no effect on the page: only its round trip matters.
    assert tab.evaluated == [{"expression": "0"}]


@pytest.mark.asyncio
async def test_page_url_raises_any_other_protocol_error() -> None:
    tab = _DetachedTab(message="Cannot find context with specified id")
    with pytest.raises(ProtocolException):
        async with zendriver.guard_requests(
            cast(Tab, tab),
            deadline=asyncio.get_running_loop().time() + 1,
        ) as guard:
            await guard.page_url()


@pytest.mark.asyncio
async def test_page_url_after_a_renderer_crash_raises_rather_than_name_the_page_before() -> (
    None
):
    tab = _DetachedTab(round_trip_error="Target crashed")
    with pytest.raises(ProtocolException) as error:
        async with zendriver.guard_requests(
            cast(Tab, tab),
            deadline=asyncio.get_running_loop().time() + 1,
        ) as guard:
            await guard.page_url()
    assert str(error.value).startswith("Target crashed")
    assert tab.evaluated == [{"expression": "0"}]


@pytest.mark.asyncio
async def test_page_url_reads_again_when_a_reattach_caught_its_command() -> None:
    tab = _DetachedTab(round_trip_error="Inspected target navigated or closed")
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
    ) as guard:
        reading = asyncio.create_task(guard.page_url())
        for _ in range(16):
            await asyncio.sleep(0)
        # The second evaluate waits for the navigation the reattach announced.
        assert len(tab.evaluated) == 2
        assert not reading.done()
        tab.finished.set()
        assert await reading == "https://public.example/"
    assert tab.evaluated == 2 * [{"expression": "0"}]


@pytest.mark.asyncio
async def test_page_url_waits_no_longer_than_the_deadline() -> None:
    tab = _DetachedTab()
    loop = asyncio.get_running_loop()
    started = loop.time()
    with pytest.raises(TimeoutError):
        async with zendriver.guard_requests(
            cast(Tab, tab),
            deadline=started + 0.05,
        ) as guard:
            await guard.page_url()
    assert loop.time() - started < 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind",
    [network.ResourceType.DOCUMENT, network.ResourceType.XHR],
)
async def test_request_guard_surfaces_private_request_before_release(
    kind: network.ResourceType,
) -> None:
    tab = _FakeTab(content="ok", href="https://public.example/")

    async def go() -> None:
        async with zendriver.guard_requests(
            cast(Tab, tab),
            deadline=asyncio.get_running_loop().time() + 1,
        ) as guard:
            tab.pause_request(
                _request_paused("http://169.254.169.254/", resource_type=kind),
            )
            await guard.drain()

    if kind == network.ResourceType.DOCUMENT:
        with pytest.raises(ValueError, match="non-public"):
            await go()
    else:
        await go()
    assert tab.failed_requests == ["req-1"]
    assert not tab.continued_requests
    assert not tab.paused_handlers
    assert not tab.closed


@pytest.mark.asyncio
async def test_page_url_read_before_a_refused_document_s_error_page_commits() -> None:
    """A fast host reaches the read inside the fake's 10 ms gap before the commit."""
    tab = _FakeTab(content="ok", href="https://public.example/")

    async def go() -> None:
        async with zendriver.guard_requests(
            cast(Tab, tab),
            deadline=asyncio.get_running_loop().time() + 1,
        ) as guard:
            tab.pause_request(
                _request_paused(
                    "http://169.254.169.254/",
                    resource_type=network.ResourceType.DOCUMENT,
                ),
            )
            # The refusal waits on the host lookup's worker thread, so no count of
            # yields is enough on a loaded host.
            async with asyncio.timeout(1):
                await tab.request_failed.wait()
            assert tab.failed_requests == ["req-1"]
            assert await guard.page_url() == "https://public.example/"
            await guard.drain()

    with pytest.raises(ValueError, match="non-public"):
        await go()


@pytest.mark.parametrize(
    "kind",
    [
        network.ResourceType.DOCUMENT,
        network.ResourceType.SCRIPT,
        network.ResourceType.IMAGE,
        network.ResourceType.XHR,
    ],
)
@pytest.mark.parametrize("address", ["0.0.0.0", "127.0.0.1", "169.254.169.254"])  # noqa: S104 -- DNS sinkhole fixture, not a listener.
def test_load_blocks_sinkholed_requests_without_losing_the_page(
    monkeypatch: pytest.MonkeyPatch,
    kind: network.ResourceType,
    address: str,
) -> None:
    resolve = socket.getaddrinfo

    def sinkhole(host: str, port: int | None) -> Sequence[tuple[object, ...]]:
        return resolve(address if host == "sinkhole.example" else host, port)

    monkeypatch.setattr(socket, "getaddrinfo", sinkhole)
    browser = _FakeBrowser(
        paused_events=[
            _request_paused("https://sinkhole.example/", resource_type=kind),
        ],
    )
    if kind == network.ResourceType.DOCUMENT:
        with pytest.raises(
            ValueError,
            match=re.escape(f"non-public address {address}"),
        ):
            _load_page(browser)
    else:
        assert _load_page(browser) == b"<html>ok</html>"
    tab = browser.last_tab
    assert tab is not None
    assert tab.failed_requests == ["req-1"]
    assert not tab.continued_requests
    assert ("Page.stopLoading" in [c["method"] for c in tab.wire_commands]) is (
        kind == network.ResourceType.DOCUMENT
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "chrome-extension://mgijmajocgfcbeboacabfgobmjgjcoja/content.min.css",
        "data:text/css,body{}",
        "blob:https://public.example/resource",
        "about:blank",
    ],
)
async def test_request_guard_allows_browser_local_subresources(url: str) -> None:
    tab = _FakeTab(content="ok", href="https://public.example/")
    hops: list[str] = []
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
        initial_url="https://public.example/",
        headers={"Authorization": "secret"},
        max_redirects=0,
        on_redirect=hops.append,
    ):
        tab.pause_request(
            _request_paused(url, resource_type=network.ResourceType.STYLESHEET),
        )
    assert tab.continued_requests == ["req-1"]
    assert not tab.failed_requests
    assert _continue_override(tab) is None
    assert hops == []


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["about:srcdoc", "data:text/html,ad"])
async def test_request_guard_allows_browser_local_iframes(url: str) -> None:
    tab = _FakeTab(content="ok", href="https://public.example/")
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
        initial_url="https://public.example/",
    ):
        tab.pause_request(_request_paused(url, frame="iframe-1"))
    assert tab.continued_requests == ["req-1"]
    assert not tab.failed_requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "kind"),
    [
        ("chrome-extension://extension/page.html", network.ResourceType.DOCUMENT),
        ("data:text/html,hello", network.ResourceType.DOCUMENT),
        ("blob:https://public.example/page", network.ResourceType.DOCUMENT),
        ("about:blank", network.ResourceType.DOCUMENT),
        ("file:///etc/passwd", network.ResourceType.STYLESHEET),
        ("ftp://public.example/file", network.ResourceType.STYLESHEET),
        ("chrome://settings/", network.ResourceType.STYLESHEET),
    ],
)
async def test_request_guard_refuses_non_web_documents_and_file_resources(
    url: str,
    kind: network.ResourceType,
) -> None:
    tab = _FakeTab(content="ok", href="https://public.example/")

    async def go() -> None:
        async with zendriver.guard_requests(
            cast(Tab, tab),
            deadline=asyncio.get_running_loop().time() + 1,
        ):
            tab.pause_request(_request_paused(url, resource_type=kind))

    if kind == network.ResourceType.DOCUMENT:
        with pytest.raises(ValueError, match="Unsupported URL scheme"):
            await go()
    else:
        await go()
    assert tab.failed_requests == ["req-1"]
    assert not tab.continued_requests


@pytest.mark.asyncio
async def test_request_guard_surfaces_reply_failure() -> None:
    class BrokenReply(_FakeTab):
        @override
        async def send(self, command: object) -> None:
            await super().send(command)
            if self.wire_commands[-1]["method"] == "Fetch.continueRequest":
                raise RuntimeError("reply failed")

    tab = BrokenReply(content="ok", href="")

    async def go() -> None:
        async with zendriver.guard_requests(
            cast(Tab, tab),
            deadline=asyncio.get_running_loop().time() + 1,
        ) as guard:
            tab.pause_request(_request_paused("https://public.example/"))
            await guard.drain()

    with pytest.raises(RuntimeError, match="reply failed"):
        await go()
    assert not tab.paused_handlers
    assert not tab.closed


@pytest.mark.asyncio
async def test_request_guard_cancels_pending_replies_without_leaking_tasks() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class HangingReply(_FakeTab):
        @override
        async def send(self, command: object) -> None:
            await super().send(command)
            if self.wire_commands[-1]["method"] == "Fetch.continueRequest":
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

    tab = HangingReply(content="ok", href="")
    before = asyncio.all_tasks()

    async def go() -> None:
        async with (
            asyncio.timeout(0.02),
            zendriver.guard_requests(
                cast(Tab, tab),
                deadline=asyncio.get_running_loop().time() + 0.02,
            ),
        ):
            tab.pause_request(_request_paused("https://public.example/"))
            await started.wait()
            await asyncio.Event().wait()

    with pytest.raises(TimeoutError):
        await go()
    assert cancelled.is_set()
    assert asyncio.all_tasks() == before
    assert not tab.paused_handlers
    assert not tab.closed
    assert tab.wire_commands[-1]["method"] == "Fetch.disable"


@pytest.mark.asyncio
async def test_request_guard_drain_has_its_own_deadline() -> None:
    class HangingReply(_FakeTab):
        @override
        async def send(self, command: object) -> None:
            await super().send(command)
            if self.wire_commands[-1]["method"] == "Fetch.continueRequest":
                await asyncio.Event().wait()

    tab = HangingReply(content="ok", href="")
    before = asyncio.all_tasks()

    async def go() -> None:
        async with zendriver.guard_requests(
            cast(Tab, tab),
            deadline=asyncio.get_running_loop().time() + 0.01,
        ) as guard:
            tab.pause_request(_request_paused("https://public.example/"))
            await guard.drain()

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(go(), timeout=0.5)
    assert time.monotonic() - started < 0.25
    assert asyncio.all_tasks() == before
    assert not tab.closed


@pytest.mark.asyncio
async def test_a_guarded_page_runs_script_only_while_guarded() -> None:
    """Between actions no guard watches a page, so its timers must not run.

    Measured live: a page's delayed ``location.href`` to a private host left
    the browser tool's tab after the action that opened it had returned.
    """
    tab = _FakeTab(content="ok", href="")
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
    ):
        pass
    assert [
        (c["method"], from_plain(c.get("params"), dict[str, object], default={}))
        for c in tab.wire_commands
        if c["method"] != "Fetch.enable"
    ] == [
        ("Page.setWebLifecycleState", {"state": "active"}),
        ("Emulation.setFocusEmulationEnabled", {"enabled": True}),
        ("Page.setWebLifecycleState", {"state": "frozen"}),
        ("Fetch.disable", {}),
    ]
    assert tab.wire_commands[0]["method"] == "Fetch.enable"


@pytest.mark.asyncio
async def test_a_thawed_page_draws_frames_again() -> None:
    """Measured live, Chrome 158: a thawed background tab draws no frame.

    ``active`` alone left ``requestAnimationFrame`` unfired, so every
    ``mouseMoved`` went unanswered and a drag timed out; focus emulation
    restores frames.
    """
    tab = _FakeTab(content="ok", href="")
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
    ):
        methods = [c["method"] for c in tab.wire_commands]
    assert methods.index("Emulation.setFocusEmulationEnabled") > methods.index(
        "Page.setWebLifecycleState",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_agent", "visibility", "left_live"),
    [
        ("Mozilla/5.0 (X11; Linux x86_64) Chrome/158.0.0.0", "visible", True),
        ("Mozilla/5.0 (X11; Linux x86_64) Chrome/158.0.0.0", "hidden", False),
        ("Mozilla/5.0 (X11; Linux x86_64) HeadlessChrome/158.0.0.0", "visible", False),
    ],
)
async def test_a_tab_a_person_can_see_is_left_running(
    user_agent: str,
    visibility: str,
    left_live: bool,
) -> None:
    """Measured live: a tab frozen while on screen shows blank until a tab switch.

    Only a headed Chrome's front tab can be seen; headless, every tab is frozen.
    """
    tab = _FakeTab(content="ok", href="")
    tab.user_agent = user_agent
    tab.visibility = visibility
    live_tabs = {_TAB_ID, "other"}
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
        live_tabs=live_tabs,
    ):
        pass
    frozen = ("Page.setWebLifecycleState", {"state": "frozen"})
    sent = [
        (c["method"], from_plain(c.get("params"), dict[str, object], default={}))
        for c in tab.wire_commands
    ]
    assert (frozen in sent) is not left_live
    assert live_tabs == ({_TAB_ID, "other"} if left_live else {"other"})


@pytest.mark.asyncio
async def test_a_page_request_that_is_no_redirect_records_no_response() -> None:
    tab = _FakeTab(content="ok", href="")
    sent = replace(
        _redirect_sent("https://a.example/", origin_url="", status=0),
        redirect_response=None,
    )
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
    ) as guard:
        await guard.on_document(sent)
    assert guard.responses == []


@pytest.mark.asyncio
async def test_a_tab_whose_visibility_cannot_be_read_counts_as_unseen() -> None:
    """Any doubt freezes: a page Chrome dropped mid-check has no timers to run."""
    tab = _NoWorldTab(content="ok", href="")
    tab.visibility = "visible"
    assert not await zendriver.on_screen(cast(Tab, tab))


class _NoWorldTab(_FakeTab):
    """A tab whose page Chrome cannot make an isolated world in: it has none."""

    @override
    async def send(self, command: object) -> object:
        reply = await super().send(command)
        sent = self.wire_commands[-1]
        if sent["method"] == "Page.createIsolatedWorld":
            raise _cdp_error(
                "Page.createIsolatedWorld",
                params={},
                message="Not attached to an active page",
            )
        return reply


def test_a_page_chrome_dropped_is_not_frozen_over_the_loads_error() -> None:
    """A navigation Chrome abandons leaves no page, and a frozen-state change fails.

    Measured live: WebFetch of ``httpbin.org/redirect/15`` reported Chrome's
    "Not attached to an active page" from the freeze, not the spent 302.
    """
    tab = _FakeTab(
        content="",
        href="https://example.com/one",
        paused_events=[_request_paused("https://example.com/two")],
        responses=[
            _redirect_sent(
                "https://example.com/two",
                origin_url="https://example.com/one",
                status=302,
            ),
        ],
    )
    tab.navigation_error = "net::ERR_ACCESS_DENIED"
    with pytest.raises(FetchError) as error:
        asyncio.run(
            _drive(_browser_with(tab), "https://example.com/one", max_redirects=0),
        )
    assert error.value.status == 302
    assert tab.wire_commands[-1]["method"] == "Fetch.disable"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_text",
    ["net::ERR_ACCESS_DENIED", "net::ERR_NAME_NOT_RESOLVED"],
)
async def test_a_failed_navigation_returns_once_chrome_has_a_page_again(
    error_text: str,
) -> None:
    """The tab has a page again when a failed navigation returns.

    Measured: the browser tool's next action on the tab failed with
    ``Unsupported URL scheme ''`` -- for ~25ms Chrome had no page to report.
    """
    tab = _FakeTab(content="", href="https://example.com/gone")
    tab.navigation_error = error_text
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
        allow_private_hosts=True,
    ) as guard:
        with pytest.raises(FetchError):
            await guard.navigate("https://example.com/gone")
        # Read once, not through ``guard.page_url``, which would wait for a page.
        index, entries = cast(
            tuple[int, list[page.NavigationEntry]],
            await tab.send(page.get_navigation_history()),
        )
        assert entries[index].url == "https://example.com/gone"


@pytest.mark.asyncio
async def test_a_refused_page_navigation_outside_navigate_reports_the_refusal() -> None:
    """A refused click-through is reported, not Chrome's error freezing the dropped page."""
    tab = _FakeTab(content="ok", href="https://public.example/")
    with pytest.raises(ValueError, match="non-public"):
        await _follow_link(tab, "http://127.0.0.1:1/admin")
    assert tab.failed_requests == ["req-1"]


async def _follow_link(tab: _FakeTab, url: str) -> None:
    """Have the page in ``tab`` navigate to ``url``, as a click does, under a guard."""
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
        initial_url="https://public.example/",
    ) as guard:
        tab.pause_request(_request_paused(url))
        await guard.drain()


@pytest.mark.asyncio
async def test_a_failed_freeze_of_a_live_page_is_not_swallowed() -> None:
    """Only a dropped page is exempt: a page that stays unfrozen can run unguarded."""
    tab = _UnfreezableTab(content="ok", href="")
    with pytest.raises(ProtocolException, match="Some other failure"):
        async with zendriver.guard_requests(
            cast(Tab, tab),
            deadline=asyncio.get_running_loop().time() + 1,
        ):
            pass


class _UnfreezableTab(_FakeTab):
    """A tab whose page Chrome refuses to freeze for a reason other than no page."""

    @override
    async def send(self, command: object) -> object:
        reply = await super().send(command)
        sent = self.wire_commands[-1]
        if sent["method"] == "Page.setWebLifecycleState" and sent["params"] == {
            "state": "frozen",
        }:
            raise _cdp_error(
                "Page.setWebLifecycleState",
                params={"state": "frozen"},
                message="Some other failure",
            )
        return reply


@pytest.mark.asyncio
async def test_request_guard_timeout_does_not_wait_for_dns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    started = threading.Event()

    def resolve(url: str, *, allow_private_hosts: bool) -> None:
        del url, allow_private_hosts
        started.set()
        release.wait(timeout=0.5)

    monkeypatch.setattr(zendriver, "pinned_host", resolve)
    tab = _FakeTab(content="ok", href="")

    async def go() -> None:
        async with zendriver.guard_requests(
            cast(Tab, tab),
            deadline=asyncio.get_running_loop().time() + 0.02,
        ) as guard:
            tab.pause_request(_request_paused("https://public.example/"))
            await guard.drain()

    before = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            await go()
        assert started.is_set()
        assert time.monotonic() - before < 0.25
        assert not tab.continued_requests
        assert tab.failed_requests == ["req-1"]
        assert tab.wire_commands[-1]["method"] == "Fetch.disable"
    finally:
        release.set()


@pytest.mark.asyncio
async def test_request_guard_drains_delayed_replies() -> None:
    released = asyncio.Event()

    class DelayedReply(_FakeTab):
        @override
        async def send(self, command: object) -> None:
            await super().send(command)
            if self.wire_commands[-1]["method"] == "Fetch.continueRequest":
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                released.set()

    tab = DelayedReply(content="ok", href="")
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
    ) as guard:
        tab.pause_request(_request_paused("https://public.example/"))
        await guard.drain()
        assert released.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("initial_url", ["", "https://public.example/"])
async def test_request_guard_never_authenticates_a_foreign_subresource(
    initial_url: str,
) -> None:
    tab = _FakeTab(content="ok", href="")
    async with zendriver.guard_requests(
        cast(Tab, tab),
        deadline=asyncio.get_running_loop().time() + 1,
        initial_url=initial_url,
        headers={"Authorization": "secret"},
    ):
        tab.pause_request(
            _request_paused(
                "https://foreign.example/script.js",
                resource_type=network.ResourceType.SCRIPT,
            ),
        )
    assert _continue_override(tab) is None


@pytest.mark.asyncio
async def test_request_guard_preserves_first_policy_error_when_fail_reply_errors() -> (
    None
):
    class BrokenFailure(_FakeTab):
        @override
        async def send(self, command: object) -> None:
            await super().send(command)
            if self.wire_commands[-1]["method"] == "Fetch.failRequest":
                raise RuntimeError("fail reply failed")

    tab = BrokenFailure(content="ok", href="")

    async def go() -> None:
        async with zendriver.guard_requests(
            cast(Tab, tab),
            deadline=asyncio.get_running_loop().time() + 1,
        ) as guard:
            tab.pause_request(_request_paused("http://127.0.0.1/"))
            await guard.drain()

    with pytest.raises(ValueError, match="non-public"):
        await go()
    assert tab.wire_commands[-1]["method"] == "Fetch.disable"
    assert not tab.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["Fetch.enable", "Fetch.disable"])
async def test_request_guard_cleans_handlers_on_setup_or_cleanup_error(
    method: str,
) -> None:
    class BrokenSetup(_FakeTab):
        @override
        async def send(self, command: object) -> None:
            await super().send(command)
            if self.wire_commands[-1]["method"] == method:
                raise RuntimeError("CDP failed")

    tab = BrokenSetup(content="ok", href="")

    async def go() -> None:
        async with zendriver.guard_requests(
            cast(Tab, tab),
            deadline=asyncio.get_running_loop().time() + 1,
        ):
            pass

    with pytest.raises(RuntimeError, match="CDP failed"):
        await go()
    assert not tab.paused_handlers
    assert not tab.closed
    assert tab.wire_commands[-1]["method"] == "Fetch.disable"


@pytest.mark.asyncio
async def test_request_guard_bounds_unresponsive_disable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class HangingDisable(_FakeTab):
        @override
        async def send(self, command: object) -> None:
            await super().send(command)
            if self.wire_commands[-1]["method"] == "Fetch.disable":
                await asyncio.Event().wait()

    timeout_at = asyncio.timeout_at
    loop = asyncio.get_running_loop()
    budgets: list[float] = []

    def short_timeout(deadline: float | None) -> asyncio.Timeout:
        assert deadline is not None
        budgets.append(deadline - loop.time())
        return timeout_at(loop.time() + 0.01)

    monkeypatch.setattr(asyncio, "timeout_at", short_timeout)
    tab = HangingDisable(content="ok", href="")
    before = asyncio.all_tasks()

    async def go() -> None:
        async with zendriver.guard_requests(cast(Tab, tab), deadline=loop.time() + 10):
            pass

    with pytest.raises(TimeoutError):
        await go()
    assert 0.0 < budgets[-1] <= 1.0
    assert asyncio.all_tasks() == before
    assert not tab.paused_handlers
    assert not tab.closed


def test_guard_ignores_events_other_than_paused_requests() -> None:
    request = replace(
        _redirect_sent("https://example.com/", origin_url="", status=0),
        redirect_response=None,
    )
    seen: list[int] = []
    browser = _FakeBrowser(paused_events=[object()], responses=[request])
    _load_page(browser, on_response=lambda status, _h, _u: seen.append(status))
    assert browser.last_tab is not None
    assert browser.last_tab.continued_requests == []
    assert browser.last_tab.failed_requests == []
    assert seen == [200]


def test_load_closes_the_tab_when_loading_fails() -> None:
    class _RefusingTab(_FakeTab):
        @override
        async def navigate(self, url: str) -> None:
            del url
            raise RuntimeError("navigation refused")

    class _Browser(_FakeBrowser):
        @override
        async def get(self, url: str, new_tab: bool = False) -> _FakeTab:
            del new_tab
            self.last_tab = _RefusingTab(content="", href="")
            return self.last_tab

    browser = _Browser()
    with pytest.raises(RuntimeError, match="navigation refused"):
        _load_page(browser)
    assert browser.last_tab is not None
    assert browser.last_tab.closed


def test_load_reports_a_failed_navigation_rather_than_chromes_error_page() -> None:
    """A DNS or network failure must fail the fetch, not return Chrome's page."""
    tab = _FakeTab(content="<html>This site can't be reached</html>", href="")
    tab.navigation_error = "net::ERR_NAME_NOT_RESOLVED"
    with pytest.raises(FetchError) as error:
        _load_page(_browser_with(tab), "https://gone.example/")
    assert error.value.status == 0
    assert error.value.url == "https://gone.example/"
    assert error.value.body == b"net::ERR_NAME_NOT_RESOLVED"
    assert error.value.headers == {}
    assert tab.closed


def test_load_reports_an_empty_error_response_by_its_status() -> None:
    """Chrome flags an empty 4xx/5xx body as a navigation error; the server answered.

    Measured live: ``httpbin.org/status/404`` failed as a connection error,
    status 0, which the fallback chain treats as unreachable. The page shown is
    Chrome's own, which no script of the server's fills: it is read once, not
    polled as a shell for half the budget.
    """
    tab = _FakeTab(
        content=_CHROME_ERROR_PAGE,
        href="https://example.com/gone",
        responses=[_document_response("https://example.com/gone", 404)],
    )
    tab.navigation_error = "net::ERR_HTTP_RESPONSE_CODE_FAILURE"
    # As Chrome's is: a page an app's script would fill, were it the server's.
    assert is_shell(_CHROME_ERROR_PAGE.encode())
    with pytest.raises(FetchError) as error:
        _load_page(_browser_with(tab), "https://example.com/gone")
    assert error.value.status == 404
    assert error.value.url == "https://example.com/gone"
    assert tab.content_reads == 1


@pytest.mark.parametrize("status", [204, 200], ids=["no-content", "download"])
def test_an_aborted_load_reports_the_response_chrome_received(status: int) -> None:
    """Chrome aborts a 204 or a download after its response arrived.

    Measured live: ``responseReceived`` with the status, then ``net::ERR_ABORTED``.
    Reported as status 0, a failed connection, WebFetch sent the URL to the
    third-party reader proxy.
    """
    tab = _FakeTab(
        content="",
        href="https://example.com/file",
        responses=[
            _document_response(
                "https://example.com/file",
                status,
                {"Content-Type": "application/zip"},
            ),
        ],
    )
    tab.navigation_error = "net::ERR_ABORTED"
    with pytest.raises(FetchError) as error:
        _load_page(_browser_with(tab), "https://example.com/file")
    assert error.value.status == status
    assert error.value.url == "https://example.com/file"
    assert error.value.headers == {"content-type": "application/zip"}
    assert error.value.body == b"net::ERR_ABORTED"


def test_a_spent_redirect_budget_reports_the_last_redirect() -> None:
    """The hop past the budget is refused after its redirect response arrived.

    Measured live: ``httpbin.org/redirect/15`` came back status 0 and WebFetch
    sent it to the third-party reader proxy.
    """
    tab = _FakeTab(
        content="",
        href="https://example.com/one",
        paused_events=[_request_paused("https://example.com/two")],
        responses=[
            _redirect_sent(
                "https://example.com/two",
                origin_url="https://example.com/one",
                status=302,
            ),
        ],
    )
    tab.navigation_error = "net::ERR_ACCESS_DENIED"
    with pytest.raises(FetchError) as error:
        asyncio.run(
            _drive(_browser_with(tab), "https://example.com/one", max_redirects=0),
        )
    assert error.value.status == 302
    assert error.value.url == "https://example.com/one"
    assert tab.failed_requests == ["req-1"]


def test_a_hop_that_never_answered_is_a_failed_connection() -> None:
    """A redirect to a host that does not resolve got no response of its own."""
    tab = _FakeTab(
        content="",
        href="https://example.com/one",
        paused_events=[_request_paused("https://gone.example/")],
        responses=[
            _redirect_sent(
                "https://gone.example/",
                origin_url="https://example.com/one",
                status=302,
            ),
        ],
    )
    tab.navigation_error = "net::ERR_NAME_NOT_RESOLVED"
    with pytest.raises(FetchError) as error:
        _load_page(_browser_with(tab), "https://example.com/one")
    assert error.value.status == 0
    assert error.value.url == "https://example.com/one"


def test_a_refused_document_outranks_its_navigation_error() -> None:
    """The guard's refusal names the policy; Chrome only says access was denied.

    Reported as a failed connection, it would send a private URL on to the
    third-party reader proxy, which retries such failures from another IP.
    """
    tab = _FakeTab(
        content="",
        href="",
        paused_events=[_request_paused("http://127.0.0.1:1/secret")],
    )
    tab.navigation_error = "net::ERR_ACCESS_DENIED"
    with pytest.raises(ValueError, match="non-public"):
        _load_page(_browser_with(tab), "https://public.example/start")
    assert tab.failed_requests == ["req-1"]


def test_wire_url_removes_fragment_and_supplies_root_path() -> None:
    assert zendriver._wire_url("https://example.com#frag") == "https://example.com/"
    assert zendriver._wire_url("https://example.com/a#frag") == "https://example.com/a"


class _ScriptedTab(_FakeTab):
    """A :class:`_FakeTab` whose content, handlers, and ready state a test scripts."""

    def __init__(self) -> None:
        super().__init__(content="", href="https://example.com/")


def _browser_with(tab: _FakeTab) -> _FakeBrowser:
    """Return a browser whose every ``get`` hands out ``tab``."""

    class _Browser(_FakeBrowser):
        @override
        async def get(self, url: str, new_tab: bool = False) -> _FakeTab:
            del new_tab
            self.gets.append(url)
            self.last_tab = tab
            return tab

    return _Browser()


def test_load_returns_promptly_when_the_wall_clears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A challenge that clears must be observed then, not at the deadline.

    zendriver's listener delivers the navigation while the loop blocks in its
    selector; the settle wait must wake on it.
    """
    wall = "<html><title>Just a moment...</title></html>"
    cleared = threading.Event()
    waiting = threading.Event()
    selector = selectors.DefaultSelector()
    real_select = selector.select

    def select(timeout: float | None = None) -> list[tuple[selectors.SelectorKey, int]]:
        if timeout is not None and timeout > 0:
            waiting.set()
        return real_select(timeout)

    # Signal only once the loop commits to blocking, so a bare set cannot pass.
    monkeypatch.setattr(selector, "select", select)

    class _ClearsOffLoopTab(_ScriptedTab):
        """Serves the wall until an off-loop navigation event says otherwise.

        Its content never advances on the loop thread, which is the arrangement
        that would hide a wakeup delivered from anywhere else.
        """

        @override
        async def get_content(self) -> str:
            return "<html>ok</html>" if cleared.is_set() else wall

    tab = _ClearsOffLoopTab()

    def clear_from_another_thread(loop: asyncio.AbstractEventLoop) -> None:
        assert waiting.wait(timeout=1.0), "the settle wait never blocked"
        cleared.set()
        loop.call_soon_threadsafe(tab._dispatch, tab.handlers, _main_frame_navigated())

    async def go() -> float:
        started = time.monotonic()
        thread = threading.Thread(
            target=clear_from_another_thread,
            args=(asyncio.get_running_loop(),),
        )
        thread.start()
        try:
            body = await _drive(_browser_with(tab), timeout_sec=2.0)
            assert body == b"<html>ok</html>"
            return time.monotonic() - started
        finally:
            thread.join(timeout=1.0)
            assert not thread.is_alive()

    with asyncio.Runner(
        loop_factory=partial(asyncio.SelectorEventLoop, selector=selector),
    ) as runner:
        assert runner.run(go()) < 0.5


def test_load_waits_for_an_imminent_meta_refresh() -> None:
    # Google's enablejs page, 2026-10-30: the first read landed before its
    # zero-second refresh fired, so the search returned the stub.
    stub = '<html><meta http-equiv="refresh" content="0;url=/next"></html>'
    real = "<html><title>Results</title>ten results</html>"

    class _RefreshingTab(_ScriptedTab):
        def __init__(self) -> None:
            super().__init__()
            self.reads = 0

        @override
        async def get_content(self) -> str:
            self.reads += 1
            if self.reads == 1:
                self._dispatch(self.handlers, _main_frame_navigated())
                return stub
            return real

    tab = _RefreshingTab()
    body = asyncio.run(_drive(_browser_with(tab), timeout_sec=2.0))
    assert body == real.encode()
    assert tab.reads == 2


def test_load_returns_a_slow_meta_refresh_page_at_once() -> None:
    page = '<html><meta http-equiv="refresh" content="300;url=/next">news</html>'
    browser = _FakeBrowser(content=page)
    assert _load_page(browser, timeout_sec=30.0) == page.encode()
    assert browser.last_tab is not None
    assert browser.last_tab.content_reads == 1


def test_load_bounds_a_stalled_document_parse() -> None:
    """The settle budget must bound the whole settle, parse included."""
    wall = "<html><title>Just a moment...</title></html>"

    class _StalledParseTab(_ScriptedTab):
        def __init__(self) -> None:
            super().__init__()
            self.loaded = False

        @override
        async def get_content(self) -> str:
            # Commit a navigation on every read, so the loop always advances to
            # the ready-state wait that has no ceiling of its own.
            self._dispatch(self.handlers, _main_frame_navigated())
            return wall

        @override
        async def wait_for_ready_state(
            self,
            until: str = "interactive",
            timeout: int = 10,
        ) -> bool:
            del until, timeout
            if not self.loaded:
                self.loaded = True
                return True
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    async def go() -> float:
        started = time.monotonic()
        body = await _drive(_browser_with(_StalledParseTab()), timeout_sec=0.04)
        assert body == wall.encode()
        return time.monotonic() - started

    elapsed = asyncio.run(
        asyncio.wait_for(go(), timeout=1.0),
        loop_factory=FakeClockLoop,
    )
    assert elapsed < 0.5


def test_load_settle_ignores_child_frame_and_foreign_events() -> None:
    wall = "<html><title>Just a moment...</title></html>"

    class _NoisyTab(_ScriptedTab):
        @override
        async def get_content(self) -> str:
            child = _main_frame_navigated()
            child.frame.parent_id = page.FrameId("parent")
            self._dispatch(self.handlers, object())
            self._dispatch(self.handlers, child)
            return wall

        @override
        async def wait_for_ready_state(
            self,
            until: str = "interactive",
            timeout: int = 10,
        ) -> bool:
            self.ready_states.append(until)
            return await super().wait_for_ready_state(until, timeout)

        ready_states: ClassVar[list[str]] = []

    tab = _NoisyTab()
    _NoisyTab.ready_states = []
    loaded = _load_page(
        _browser_with(tab),
        timeout_sec=0.04,
        loop_factory=FakeClockLoop,
    )
    assert loaded == wall.encode()
    # Only the initial load: no main-frame navigation reached the settle wait.
    assert _NoisyTab.ready_states == ["complete"]


def test_load_waits_for_complete_after_a_navigation() -> None:
    class RecordingTab(_FakeTab):
        def __init__(self) -> None:
            super().__init__(
                content="",
                href="https://example.com/",
                documents=[
                    "<html><title>Just a moment...</title></html>",
                    "<html>clear</html>",
                ],
            )
            self.ready_states: list[tuple[str, int]] = []

        @override
        async def wait_for_ready_state(
            self,
            until: str = "interactive",
            timeout: int = 10,
        ) -> bool:
            self.ready_states.append((until, timeout))
            return await super().wait_for_ready_state(until)

    tab = RecordingTab()
    assert _load_page(_browser_with(tab), timeout_sec=30.0) == b"<html>clear</html>"
    # The initial load, then the page the challenge navigated to, each with the
    # rest of its budget: zendriver's own 10s default cut a slow page short.
    assert tab.ready_states == [("complete", 30), ("complete", 15)]


def test_load_settle_marks_success_body(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []

    def classify(body: str, *, on_success_body: bool = False) -> None:
        del body
        calls.append(on_success_body)

    monkeypatch.setattr(zendriver, "classify_challenge", classify)
    assert _load_page(_FakeBrowser()) == b"<html>ok</html>"
    assert calls == [True]


class _SlowCancelTab(_FakeTab):
    """A tab whose close hangs, then does real work while cancelling."""

    def __init__(self) -> None:
        super().__init__(content="<html>ok</html>", href="")
        self.finalized = False

    @override
    async def close(self) -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            # A real close releases the target and deregisters its handler;
            # both are awaits, so cancellation does not finish them instantly.
            await asyncio.sleep(0)
            self.finalized = True
            raise


def _shrink_close_budget(monkeypatch: pytest.MonkeyPatch) -> list[float | None]:
    """Shrink ``_load``'s 5s tab-close ceiling to 0.01s; return every budget seen."""
    real_timeout = asyncio.timeout
    budgets: list[float | None] = []

    def timeout(delay: float | None) -> asyncio.Timeout:
        budgets.append(delay)
        return real_timeout(0.01 if delay == 5.0 else delay)

    monkeypatch.setattr(asyncio, "timeout", timeout)
    return budgets


def test_an_abandoned_tab_close_is_reaped_before_load_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timed-out close must not outlive the call that gave up on it.

    ``cancel()`` only REQUESTS cancellation; the pool's loop is persistent, so
    an unawaited task survives and raises into a loop nobody is watching.
    """
    tab = _SlowCancelTab()
    budgets = _shrink_close_budget(monkeypatch)

    async def go() -> int:
        before = asyncio.all_tasks()
        assert await _drive(_browser_with(tab), timeout_sec=2.0) == b"<html>ok</html>"
        return len([t for t in asyncio.all_tasks() - before if not t.done()])

    assert asyncio.run(asyncio.wait_for(go(), timeout=10.0)) == 0
    assert tab.finalized, "the abandoned close never ran its cleanup"
    assert budgets == [2.0, 5.0]


def test_tab_close_logs_timeout_and_failure_exactly(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class HangingTab(_FakeTab):
        @override
        async def close(self) -> None:
            await asyncio.Event().wait()

    _shrink_close_budget(monkeypatch)
    caplog.set_level("DEBUG", logger=zendriver.__name__)
    _load_page(
        _browser_with(HangingTab(content="<html>ok</html>", href="")),
        timeout_sec=2.0,
    )
    browser = _RaisingCloseBrowser()
    assert (
        _load_page(browser, timeout_sec=2.0) == b"<html><title>Plain</title>ok</html>"
    )
    assert [record.getMessage() for record in caplog.records] == [
        "tab close timed out; abandoning the tab",
        "tab close failed; abandoning the tab",
    ]
    assert caplog.records[0].exc_info is None
    assert isinstance(browser.last_tab, _RaisingCloseTab)
    assert browser.last_tab.closed
    error_info = caplog.records[1].exc_info
    assert isinstance(error_info, tuple)
    assert error_info[1] is browser.last_tab.error
    assert error_info[2] is not None


@dataclass(slots=True, kw_only=True)
class _Connects:
    """Fakes for ``_shared_chrome`` and ``zendriver.start`` in ``BrowserPool.browser``."""

    shared: list[tuple[Path, bool]]
    started: list[int]
    browsers: list[_FakeBrowser]
    attached: list[tuple[object, object, object]]
    running_headless: bool = True


@pytest.fixture
def connects(monkeypatch: pytest.MonkeyPatch) -> _Connects:
    """Stub the launch and attach steps; record each."""
    record = _Connects(shared=[], started=[], browsers=[], attached=[])

    def shared(profile_dir: Path, *, headless: bool) -> int:
        record.shared.append((profile_dir, headless))
        return 7777

    async def read_mode(port: int) -> bool:
        assert port == 7777
        return record.running_headless

    async def start(**kwargs: object) -> _FakeBrowser:
        record.started.append(from_plain(kwargs["port"], int))
        assert kwargs["host"] == "127.0.0.1"
        # 3s to give up on a dead Chrome; a live one answers in 0.3s.
        assert kwargs["browser_connection_timeout"] == 0.5
        assert kwargs["browser_connection_max_tries"] == 6
        record.attached.append(
            (
                kwargs["headless"],
                kwargs["user_data_dir"],
                kwargs["browser_executable_path"],
            ),
        )
        await asyncio.sleep(0)
        browser = _FakeBrowser()
        record.browsers.append(browser)
        return browser

    monkeypatch.setattr(zendriver, "_shared_chrome", shared)
    monkeypatch.setattr(zendriver, "_read_mode", read_mode)
    monkeypatch.setattr("zendriver.start", start)
    return record


@pytest.mark.parametrize("running_headless", [True, False])
@pytest.mark.parametrize("requested", [True, False])
def test_pool_attaches_in_the_mode_chrome_runs_in(
    connects: _Connects,
    *,
    running_headless: bool,
    requested: bool,
) -> None:
    """Zendriver hides ``HeadlessChrome`` only on a connection told it is headless.

    The mode is Chrome's, not the caller's: an already-running Chrome keeps the
    mode it was launched in, and a visible window may have replaced it.
    """
    connects.running_headless = running_headless
    pool = BrowserPool()
    try:
        pool.run(pool.browser(_PROFILE, headless=requested))
    finally:
        pool.shutdown()
    assert connects.attached == [(running_headless, _PROFILE, "/fake/chrome")]


@pytest.mark.parametrize(
    ("running", "requested", "restart", "listening", "expected"),
    [
        (True, None, False, True, (True, False)),
        (False, None, False, True, (False, False)),
        (False, False, False, True, (False, False)),
        (True, True, True, True, (True, False)),
        (True, False, True, True, (False, True)),
        (False, True, True, True, (True, True)),
        (None, None, False, True, (True, False)),
        (None, False, False, True, (False, False)),
        (False, None, False, False, (True, False)),
        (True, False, False, False, (False, False)),
    ],
)
def test_mode_transition_uses_actual_mode_and_shared_launch_lock(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    running: bool | None,
    requested: bool | None,
    expected: tuple[bool, bool],
    *,
    restart: bool,
    listening: bool,
) -> None:
    events: list[object] = []

    @contextlib.contextmanager
    def lock(profile_dir: Path) -> Generator[None]:
        assert profile_dir == tmp_path
        events.append("lock")
        yield
        events.append("unlock")

    async def read_mode(port: int) -> bool:
        assert port == 4242
        assert running is not None
        events.append("read")
        return running

    async def close(port: int, *, profile_dir: Path) -> None:
        assert port == 4242
        assert profile_dir == tmp_path
        events.append("close")

    def launch(
        profile_dir: Path,
        *,
        headless: bool,
        restore_session: bool = False,
    ) -> int:
        assert profile_dir == tmp_path
        events.append(("launch", headless, restore_session))
        return 6789

    def port(profile_dir: Path) -> int | None:
        assert profile_dir == tmp_path
        return 4242 if running is not None else None

    def answers(port: int) -> bool:
        return listening and port == 4242

    monkeypatch.setattr(zendriver, "_launch_lock", lock)
    monkeypatch.setattr(zendriver, "_devtools_port", port)
    monkeypatch.setattr(zendriver, "_port_answers", answers)
    monkeypatch.setattr(zendriver, "_read_mode", read_mode, raising=False)
    monkeypatch.setattr(zendriver, "_close_chrome", close)
    monkeypatch.setattr(zendriver, "_start_shared_chrome", launch, raising=False)
    pool = _RunningPool(_FakeBrowser())
    assert (
        zendriver._switch_mode(
            cast(BrowserPool, pool),
            tmp_path,
            headless=requested,
            restart=restart,
        )
        == expected
    )
    transition = ["close", ("launch", requested, True)] if expected[1] else []
    initial = (
        [("launch", expected[0], False)]
        if running is None or not listening
        else ["read"]
    )
    assert events == ["lock", *initial, *transition, "unlock"]
    assert all(timeout and timeout > 0 for timeout in pool.waits)


def test_mode_read_outlasts_a_cold_chrome_that_has_not_answered_yet(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A cold CI runner's Chrome took 6.10s to answer once it accepted connections."""

    async def headless(port: int) -> bool:
        del port
        return True

    pool = _RunningPool(_FakeBrowser())
    monkeypatch.setattr(zendriver, "_devtools_port", _port_4242)
    monkeypatch.setattr(zendriver, "_port_answers", _answers_everywhere)
    monkeypatch.setattr(zendriver, "_read_mode", headless, raising=False)
    zendriver._switch_mode(
        cast(BrowserPool, pool),
        tmp_path,
        headless=None,
        restart=False,
    )
    assert pool.waits[0] > 6.10


def test_mode_transition_requires_consent_before_closing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    async def headed(port: int) -> bool:
        assert port == 4242
        return False

    async def refuse_close(port: int) -> None:
        pytest.fail(f"Closed Chrome on {port} without consent")

    monkeypatch.setattr(zendriver, "_devtools_port", _port_4242)
    monkeypatch.setattr(zendriver, "_port_answers", _answers_everywhere)
    monkeypatch.setattr(zendriver, "_read_mode", headed, raising=False)
    monkeypatch.setattr(zendriver, "_close_chrome", refuse_close)
    pool = _RunningPool(_FakeBrowser())
    with pytest.raises(zendriver.BrowserUnavailableError, match="restart=True"):
        zendriver._switch_mode(
            cast(BrowserPool, pool),
            tmp_path,
            headless=True,
            restart=False,
        )


class _VersionApi:
    """Stands in for zendriver's ``HTTPApi`` on one DevTools address."""

    user_agent: ClassVar[str] = ""
    asked: ClassVar[list[tuple[tuple[str, int], str]]] = []

    def __init__(self, address: tuple[str, int]) -> None:
        self._address = address

    async def get(self, endpoint: str) -> dict[str, str]:
        _VersionApi.asked.append((self._address, endpoint))
        return {"Browser": "Chrome/158.0.0.0", "User-Agent": self.user_agent}


@pytest.mark.parametrize("headless", [False, True])
def test_read_mode_reads_the_user_agent_over_http(
    monkeypatch: pytest.MonkeyPatch,
    *,
    headless: bool,
) -> None:
    """The mode comes from DevTools' version endpoint, without a CDP session."""
    monkeypatch.setattr(_VersionApi, "asked", [])
    monkeypatch.setattr(
        _VersionApi,
        "user_agent",
        "Mozilla/5.0 HeadlessChrome/158.0.0.0"
        if headless
        else "Mozilla/5.0 Chrome/158",
    )
    monkeypatch.setattr(zendriver, "HTTPApi", _VersionApi)
    assert asyncio.run(zendriver._read_mode(4242)) is headless
    assert _VersionApi.asked == [(("127.0.0.1", 4242), "version")]


@pytest.mark.parametrize("cancel", [False, True])
def test_pool_mode_serializes_and_reaps_transition_before_cancellation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    cancel: bool,
) -> None:
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def switch(
        pool: BrowserPool,
        profile_dir: Path,
        *,
        headless: bool | None,
        restart: bool,
    ) -> tuple[bool, bool]:
        assert profile_dir == tmp_path
        assert headless is False
        assert restart is True
        assert pool._connect_lock.locked()
        entered.set()
        assert release.wait(2)
        finished.set()
        return False, True

    monkeypatch.setattr(zendriver, "_switch_mode", switch)
    pool = BrowserPool()
    try:

        async def go() -> None:
            task = asyncio.create_task(
                pool.mode(tmp_path, headless=False, restart=True),
            )
            assert await asyncio.to_thread(entered.wait, 2)
            if cancel:
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            release.set()
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                assert await task == (False, True)
            assert finished.is_set()
            assert not pool._connect_lock.locked()

        pool.run(go(), timeout_sec=5)
    finally:
        release.set()
        pool.shutdown()


def test_pool_attaches_to_the_port_the_shared_chrome_reports(
    connects: _Connects,
) -> None:
    pool = BrowserPool()
    try:
        browser = pool.run(pool.browser(_PROFILE, headless=True))
    finally:
        pool.shutdown()
    assert browser is connects.browsers[0]
    assert connects.shared == [(_PROFILE, True)]
    assert connects.started == [7777]


def test_pool_reuses_browser_per_profile(connects: _Connects) -> None:
    pool = BrowserPool()
    try:

        async def go() -> bool:
            a = await pool.browser(_PROFILE, headless=True)
            b = await pool.browser(_PROFILE, headless=True)
            return a is b

        assert pool.run(go())
    finally:
        pool.shutdown()
    assert len(connects.browsers) == 1


def test_pool_concurrent_first_use_shares_connection(connects: _Connects) -> None:
    pool = BrowserPool()
    try:

        async def go() -> None:
            first, second = await asyncio.gather(
                pool.browser(_PROFILE, headless=True),
                pool.browser(_PROFILE, headless=True),
            )
            assert first is second

        pool.run(go())
    finally:
        pool.shutdown()
    assert len(connects.started) == 1


def test_pool_reuses_session_and_per_tab_locks() -> None:
    session = FetchSession(profile_dir=_PROFILE)
    try:
        pool = zendriver.get_browser_pool(session)
        assert zendriver.get_browser_pool(session) is pool
        assert pool.tab_lock("a") is pool.tab_lock("a")
        assert pool.tab_lock("a") is not pool.tab_lock("b")
        assert isinstance(pool.targets_lock, asyncio.Lock)
    finally:
        session.close()


def test_pool_keys_separate_profiles(connects: _Connects) -> None:
    pool = BrowserPool()
    try:

        async def go() -> None:
            await pool.browser(_PROFILE / "one", headless=True)
            await pool.browser(_PROFILE / "two", headless=True)

        pool.run(go())
    finally:
        pool.shutdown()
    assert len(connects.browsers) == 2


def test_pool_launch_hint_does_not_change_running_mode(connects: _Connects) -> None:
    pool = BrowserPool()
    try:

        async def go() -> None:
            first = await pool.browser(_PROFILE, headless=True)
            assert await pool.browser(_PROFILE, headless=False) is first

        pool.run(go())
    finally:
        pool.shutdown()
    assert len(connects.browsers) == 1


def test_pool_serializes_concurrent_mode_changes(connects: _Connects) -> None:
    pool = BrowserPool()
    try:

        async def go() -> list[object]:
            return list(
                await asyncio.gather(
                    pool.browser(_PROFILE, headless=True),
                    pool.browser(_PROFILE, headless=False),
                    return_exceptions=True,
                ),
            )

        results = pool.run(go())
    finally:
        pool.shutdown()
    assert len(connects.browsers) == 1
    assert results[0] is results[1]
    assert results[0] is connects.browsers[0]


def test_pool_reconnects_a_dead_connection(connects: _Connects) -> None:
    pool = BrowserPool()
    try:

        async def go() -> None:
            first = await pool.browser(_PROFILE, headless=True)
            cast(_FakeBrowser, first).connection.closed = True
            second = await pool.browser(_PROFILE, headless=True)
            assert second is not first

        pool.run(go())
    finally:
        pool.shutdown()
    assert len(connects.browsers) == 2


def test_pool_reports_an_unreachable_devtools_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def start(**kwargs: object) -> _FakeBrowser:
        del kwargs
        raise RuntimeError("Failed to connect to browser")

    def shared(profile_dir: Path, *, headless: bool) -> int:
        del profile_dir, headless
        return 9

    monkeypatch.setattr(zendriver, "_shared_chrome", shared)
    monkeypatch.setattr("zendriver.start", start)
    pool = BrowserPool()
    try:
        with pytest.raises(
            zendriver.BrowserUnavailableError,
            match=r"^Could not attach to Chrome on DevTools port 9: ",
        ):
            pool.run(pool.browser(_PROFILE, headless=True))
    finally:
        pool.shutdown()


@pytest.mark.parametrize("death", ["closed", "listener_stopped", "no_listener"])
def test_pool_reconnects_every_dead_connection_shape(
    connects: _Connects,
    death: str,
) -> None:
    pool = BrowserPool()
    try:

        async def go() -> None:
            first = cast(_FakeBrowser, await pool.browser(_PROFILE, headless=True))
            if death == "closed":
                first.connection.closed = True
            elif death == "listener_stopped":
                assert first.connection.listener is not None
                first.connection.listener.running = False
            else:
                first.connection.listener = None
            assert await pool.browser(_PROFILE, headless=True) is not first

        pool.run(go())
    finally:
        pool.shutdown()
    assert len(connects.browsers) == 2


def test_pool_reconnects_a_browser_without_a_connection(connects: _Connects) -> None:
    pool = BrowserPool()
    key = str(_PROFILE.resolve())
    try:

        async def go() -> None:
            first = await pool.browser(_PROFILE, headless=True)
            pool._browsers[key] = cast(Browser, _ConnectionlessBrowser())
            assert await pool.browser(_PROFILE, headless=True) is not first

        pool.run(go())
    finally:
        pool.shutdown()
    assert len(connects.browsers) == 2


class _ConnectionlessBrowser:
    """A browser whose connection never opened."""

    connection: None = None


def test_pool_run_gives_up_when_its_loop_stopped() -> None:
    """A stopped loop must surface a timeout, never an unbounded wait."""
    pool = BrowserPool()
    try:
        pool._loop.call_soon_threadsafe(pool._loop.stop)
        pool._thread.join(timeout=5)
        assert not pool._thread.is_alive()

        async def never_scheduled() -> str:
            raise AssertionError("A stopped loop must not run the coroutine.")

        work = never_scheduled()
        try:
            with pytest.raises(TimeoutError):
                pool.run(work, timeout_sec=0.05)
        finally:
            work.close()
    finally:
        pool.shutdown()


def test_pool_run_default_timeout_waits_without_a_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeouts: list[float | None] = []
    event_loop = Mock(spec=asyncio.AbstractEventLoop)

    class Future:
        def result(self, timeout: float | None) -> int:
            timeouts.append(timeout)
            return 1

    def submit(
        coroutine: Coroutine[object, object, int],
        loop: asyncio.AbstractEventLoop,
    ) -> Future:
        assert loop is event_loop
        coroutine.close()
        return Future()

    pool = Mock(spec=BrowserPool, _loop=event_loop)
    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", submit)

    async def value() -> int:
        return 1

    assert BrowserPool.run(pool, value()) == 1
    assert timeouts == [None]


@pytest.mark.parametrize("failure", [TimeoutError, KeyboardInterrupt])
def test_pool_run_cancels_work_when_its_caller_is_interrupted(
    monkeypatch: pytest.MonkeyPatch,
    failure: type[BaseException],
) -> None:
    cancelled: list[bool] = []
    event_loop = Mock(spec=asyncio.AbstractEventLoop)
    error = failure()

    class Future:
        def result(self, timeout: float | None) -> None:
            assert timeout == 1
            raise error

        def cancel(self) -> None:
            cancelled.append(True)

    def submit(
        coro: Coroutine[object, object, object],
        loop: asyncio.AbstractEventLoop,
    ) -> Future:
        assert loop is event_loop
        coro.close()
        return Future()

    pool = Mock(spec=BrowserPool, _loop=event_loop)
    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", submit)
    with pytest.raises(failure) as raised:
        BrowserPool.run(pool, asyncio.sleep(0), timeout_sec=1)
    assert raised.value is error
    assert cancelled == [True]


def test_pool_shutdown_finishes_pending_work_before_returning() -> None:
    finalized = threading.Event()

    async def start() -> asyncio.Task[None]:
        entered = asyncio.Event()

        async def work() -> None:
            try:
                entered.set()
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                finalized.set()

        task = asyncio.create_task(work())
        await entered.wait()
        return task

    pool = BrowserPool()
    try:
        pending = pool.run(start())
        pool.shutdown()
        assert finalized.is_set()
        assert pending.cancelled()
    finally:
        pool.shutdown()


def test_pool_shutdown_joins_thread_and_closes_loop() -> None:
    pool = BrowserPool()
    assert pool._thread.name == "loop-web-browser"
    assert pool._thread.daemon is True
    pool.shutdown()
    assert not pool._thread.is_alive()
    assert pool._loop.is_closed()


@pytest.mark.asyncio
async def test_pool_shutdown_under_a_running_loop_runs_its_loop_s_exit_hooks() -> None:
    pool = BrowserPool()
    ran = threading.Event()
    pool.run(_on_exit(ran.set))
    pool.shutdown()
    assert ran.is_set()
    assert pool._loop.is_closed()


async def _on_exit(hook: Callable[[], None]) -> None:
    """Register ``hook`` to run when the running loop closes, as zendriver does."""
    asyncio_atexit.register(hook)


def test_pool_shutdown_twice_is_a_noop() -> None:
    pool = BrowserPool()
    pool.tab_lock("a")
    pool.shutdown()
    pool.shutdown()
    assert pool._loop.is_closed()
    assert pool._tab_locks == {}


@pytest.mark.parametrize("budget_sec", [0.0, 0.5])
def test_pool_shutdown_honors_exact_remaining_budget(
    monkeypatch: pytest.MonkeyPatch,
    budget_sec: float,
) -> None:
    pool = BrowserPool()
    browser = _FakeBrowser()
    pool._browsers["a"] = cast(Browser, browser)
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    pool.shutdown(budget_sec=budget_sec)
    assert browser.connection.closed is (budget_sec > 0)


def test_pool_shutdown_skips_connectionless_without_skipping_the_next() -> None:
    pool = BrowserPool()
    browser = _FakeBrowser()
    pool._browsers["a"] = cast(Browser, _ConnectionlessBrowser())
    pool._browsers["b"] = cast(Browser, browser)
    pool.shutdown()
    assert browser.connection.closed


@pytest.mark.parametrize("nested", [False, True])
def test_only_shutdown_under_a_running_loop_needs_an_executor(
    monkeypatch: pytest.MonkeyPatch,
    nested: bool,
) -> None:
    pool = BrowserPool()
    names: list[str] = []
    close = pool._loop.close

    def record_close() -> None:
        names.append(threading.current_thread().name)
        close()

    async def shutdown() -> None:
        pool.shutdown()

    monkeypatch.setattr(pool._loop, "close", record_close)
    if nested:
        asyncio.run(shutdown())
    else:
        pool.shutdown()
    assert names == ["loop-web-close_0" if nested else threading.current_thread().name]


def test_pool_shutdown_raises_a_failed_loop_close_after_reaping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launched = _Launched(stuck=False)
    monkeypatch.setattr(zendriver, "_launched", [launched])
    pool = BrowserPool()
    close = pool._loop.close

    def fail_after_close() -> None:
        close()
        raise RuntimeError("close failed")

    monkeypatch.setattr(pool._loop, "close", fail_after_close)
    with pytest.raises(RuntimeError, match="close failed"):
        pool.shutdown(stop_launched=True)
    # Test teardown reaps here: a Chrome left up starved a sibling suite.
    assert launched.calls == ["terminate", "wait:5"]


def test_pool_shutdown_disconnects_without_stopping_the_shared_chrome() -> None:
    """Closing this process's pool must leave Chrome up for every other process.

    ``Browser.stop`` sends ``Browser.close``, which shuts Chrome down for every
    process attached to it.
    """
    pool = BrowserPool()
    browser = _FakeBrowser()
    pool._browsers["profile"] = cast(Browser, browser)

    pool.shutdown()

    assert browser.connection.closed, "the websocket was left open"
    assert browser.stop_calls == 0, "shutdown stopped the shared Chrome"


def test_pool_shutdown_skips_a_browser_without_a_connection() -> None:
    pool = BrowserPool()
    pool._browsers["profile"] = cast(Browser, _ConnectionlessBrowser())
    pool.shutdown()
    assert pool._loop.is_closed()


def test_pool_shutdown_logs_a_failed_disconnect_and_still_stops(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _FailingConnection(_FakeConnection):
        @override
        async def aclose(self) -> None:
            raise RuntimeError("socket gone")

    browser = _FakeBrowser()
    browser.connection = _FailingConnection()
    pool = BrowserPool()
    pool._browsers["profile"] = cast(Browser, browser)
    caplog.set_level("WARNING", logger=zendriver.__name__)

    pool.shutdown()

    assert [r.getMessage() for r in caplog.records] == [
        "browser disconnect failed during shutdown",
    ]
    assert isinstance(caplog.records[0].exc_info, tuple)
    assert isinstance(caplog.records[0].exc_info[1], RuntimeError)
    assert str(caplog.records[0].exc_info[1]) == "socket gone"
    assert pool._loop.is_closed()


def test_pool_shutdown_uses_its_literal_default_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = BrowserPool()
    pool._browsers["profile"] = cast(Browser, _FakeBrowser())
    timeouts: list[float] = []

    def run(
        coroutine: Coroutine[object, object, object],
        *,
        timeout_sec: float,
    ) -> object:
        timeouts.append(timeout_sec)
        coroutine.close()
        return object()

    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(pool, "run", run)
    pool.shutdown()

    assert timeouts == [5.0]


def test_pool_shutdown_spends_one_budget_across_every_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = BrowserPool()
    browsers = [_FakeBrowser() for _ in range(3)]
    for index, browser in enumerate(browsers):
        pool._browsers[f"profile-{index}"] = cast(Browser, browser)
    # The loop thread reads the clock too, so this one never runs dry: the first
    # two reads (deadline, first browser) are 0, every later read is past it.
    reads = [0]

    def monotonic() -> float:
        reads[0] += 1
        return 0.0 if reads[0] <= 2 else 10.0

    monkeypatch.setattr(time, "monotonic", monotonic)

    pool.shutdown(budget_sec=5.0)

    assert [browser.connection.closed for browser in browsers] == [True, False, False]


def _tab_showing(tab_id: str, visibility: str) -> _FakeTab:
    tab = _FakeTab(content="ok", href="")
    tab.target_id = tab_id
    tab.visibility = visibility
    return tab


def _frozen(tab: _FakeTab) -> bool:
    return any(
        c["method"] == "Page.setWebLifecycleState"
        and c.get("params") == {"state": "frozen"}
        for c in tab.wire_commands
    )


def test_a_live_tab_no_one_sees_any_more_is_frozen() -> None:
    """A newer tab in front hides the one an earlier action left running."""
    pool = BrowserPool()
    browser = _FakeBrowser()
    browser.tabs = [
        _tab_showing("seen", "visible"),
        _tab_showing("covered", "hidden"),
        _tab_showing("busy", "hidden"),
        _tab_showing("current", "hidden"),
    ]
    pool.live_tabs = {"seen", "covered", "busy", "current", "closed"}

    async def sweep() -> None:
        async with pool.tab_lock("busy"):
            await pool.freeze_unseen(cast(Browser, browser), busy="current")

    try:
        pool.run(sweep(), timeout_sec=5)
    finally:
        pool.shutdown()
    assert {tab.target_id for tab in browser.tabs if _frozen(tab)} == {"covered"}
    assert pool.live_tabs == {"seen", "busy", "current"}


def test_a_failed_freeze_at_shutdown_still_disconnects(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pool = BrowserPool()
    browser = _FakeBrowser()
    stuck = _UnfreezableTab(content="ok", href="")
    stuck.target_id = "stuck"
    browser.tabs = [stuck]
    pool._browsers["profile"] = cast(Browser, browser)
    pool.live_tabs.add("stuck")
    with caplog.at_level(logging.WARNING):
        pool.shutdown(budget_sec=5.0)
    assert browser.connection.closed
    assert "freezing live tabs failed during shutdown" in caplog.text


def test_a_new_pool_runs_its_loop_on_a_daemon_thread_with_nothing_live() -> None:
    """A non-daemon loop thread would hold the interpreter open at exit."""
    pool = BrowserPool()
    try:
        assert pool._thread.daemon
        assert pool._thread.is_alive()
        assert pool.live_tabs == set()
    finally:
        pool.shutdown()


def test_shutdown_freezes_every_tab_it_left_running() -> None:
    """With this process gone, nothing would re-freeze a tab once it is hidden."""
    pool = BrowserPool()
    browser = _FakeBrowser()
    browser.tabs = [_tab_showing("seen", "visible"), _tab_showing("other", "visible")]
    pool._browsers["profile"] = cast(Browser, browser)
    pool.live_tabs.add("seen")
    pool.shutdown(budget_sec=5.0)
    assert [_frozen(tab) for tab in browser.tabs] == [True, False]
    assert not pool.live_tabs


class _Launched:
    """Stands in for a launched Chrome's ``Popen`` in ``_launched``."""

    def __init__(self, *, stuck: bool) -> None:
        self.stuck = stuck
        self.calls: list[str] = []

    def terminate(self) -> None:
        self.calls.append("terminate")

    def wait(self, timeout: float | None = None) -> int:
        self.calls.append(f"wait:{timeout}")
        if self.stuck and timeout is not None:
            raise subprocess.TimeoutExpired("chrome", timeout)
        return 0

    def kill(self) -> None:
        self.calls.append("kill")


def test_pool_shutdown_stop_launched_terminates_then_kills_a_stuck_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    polite, stuck = _Launched(stuck=False), _Launched(stuck=True)
    monkeypatch.setattr(zendriver, "_launched", [polite, stuck])

    BrowserPool().shutdown(stop_launched=True)

    assert polite.calls == ["terminate", "wait:5"]
    assert stuck.calls == ["terminate", "wait:5", "kill", "wait:None"]
    assert zendriver._launched == []


def test_pool_shutdown_reaps_process_when_terminate_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Exited(_Launched):
        @override
        def terminate(self) -> None:
            raise OSError("Already exited")

    process = Exited(stuck=False)
    monkeypatch.setattr(zendriver, "_launched", [process])
    BrowserPool().shutdown(stop_launched=True)
    assert process.calls == ["wait:5"]


def test_a_closed_pool_still_stops_the_chromes_it_was_asked_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``FetchSession.close`` shuts the pool down first, without ``stop_launched``.

    Measured: every probe that closed its session, then asked the pool to stop
    the Chrome it launched, left that Chrome running.
    """
    launched = _Launched(stuck=False)
    monkeypatch.setattr(zendriver, "_launched", [launched])
    pool = BrowserPool()
    pool.shutdown()

    pool.shutdown(stop_launched=True)

    assert launched.calls == ["terminate", "wait:5"]
    assert zendriver._launched == []


def test_pool_shutdown_leaves_launched_chromes_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launched = _Launched(stuck=False)
    monkeypatch.setattr(zendriver, "_launched", [launched])

    BrowserPool().shutdown()

    assert launched.calls == []


@pytest.mark.parametrize("testing", ["", "/cache/CfT"])
def test_no_usable_chrome_is_reported_before_any_launch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    testing: str,
) -> None:
    """Zendriver's own search would pick the snap Chromium; never fall back to it."""

    def popen(*args: object, **kwargs: object) -> object:
        raise AssertionError(f"launched without a usable Chrome: {args} {kwargs}")

    monkeypatch.setattr(capture, "chrome_binary", lambda: None)
    monkeypatch.setattr(
        capture,
        "chrome_for_testing",
        _finds(Path(testing) if testing else None),
    )
    monkeypatch.setattr(zendriver, "_devtools_port", _no_port)
    monkeypatch.setattr(subprocess, "Popen", popen)
    if testing:
        assert capture.chrome_executable() == testing
        return
    with pytest.raises(
        zendriver.BrowserUnavailableError,
        match=r"^No Chrome found; install Google Chrome or a non-snap Chromium\.$",
    ):
        zendriver._shared_chrome(tmp_path / "profile", headless=True)


def _port_4242(profile_dir: Path) -> int:
    del profile_dir
    return 4242


def _answers_on_4242(port: int) -> bool:
    return port == 4242


def _answers_nowhere(port: int) -> bool:
    del port
    return False


def _answers_everywhere(port: int) -> bool:
    del port
    return True


def _no_port(profile_dir: Path) -> int | None:
    del profile_dir
    return None


def _no_sleep(seconds: float) -> None:
    del seconds


def _popen[T](process: T, *args: object, **kwargs: object) -> T:
    del args, kwargs
    return process


def _failed_ps(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
    del args, kwargs
    return subprocess.CompletedProcess([], 1, stdout="")


class _ChromeProcess:
    """Stands in for the launched Chrome's ``Popen``."""

    def __init__(self, *, returncode: int | None = None) -> None:
        self.returncode = returncode
        self.killed = False
        self.waited = False

    def poll(self) -> int | None:
        return self.returncode

    def kill(self) -> None:
        self.killed = True

    def wait(self) -> int:
        self.waited = True
        return -9


@pytest.mark.parametrize("scoped", [True, False], ids=["systemd", "no-systemd"])
def test_shared_chrome_starts_in_a_systemd_scope_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    scoped: bool,
) -> None:
    """The shared Chrome must outlive the terminal of the process that launched it.

    Measured: Chrome moves only its main process out of its launcher's systemd
    scope. Closing a terminal stops that scope, killing the zygote, GPU, and
    renderer processes left in it, and Chrome with them.
    """

    def systemd_run(argv: Sequence[str]) -> tuple[int, str]:
        del argv
        return (0 if scoped else 127), ""

    monkeypatch.setattr(zendriver, "Scoping", partial(Scoping, run=systemd_run))
    captured: list[list[str]] = []

    def popen(args: list[str], **kwargs: object) -> _ChromeProcess:
        del kwargs
        captured.append(args)
        return _ChromeProcess()

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(zendriver, "_port_answers", _answers_on_4242)
    monkeypatch.setattr(zendriver, "_launched", [])
    monkeypatch.setattr(capture, "chrome_for_testing", _finds(None))
    monkeypatch.setattr(capture, "chrome_binary", lambda: "/native/chrome")
    monkeypatch.setattr("zendriver.core.util.free_port", lambda: 4242)

    zendriver._start_shared_chrome(tmp_path / "profile", headless=True)

    scope = ["systemd-run", "--user", "--scope", "--quiet", "--"]
    assert captured[0][: len(scope) + 1] == (
        [*scope, "/native/chrome"] if scoped else ["/native/chrome", *captured[0][1:6]]
    )


def test_shared_chrome_attaches_to_a_running_chrome_instead_of_launching(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A second process must attach to the first one's Chrome, not replace it."""
    asked: list[Path] = []

    def port(profile_dir: Path) -> int:
        asked.append(profile_dir)
        return 4242

    def popen(*args: object, **kwargs: object) -> object:
        raise AssertionError(f"launched despite a live Chrome: {args} {kwargs}")

    monkeypatch.setattr(zendriver, "_devtools_port", port)
    monkeypatch.setattr(zendriver, "_port_answers", _answers_on_4242)
    monkeypatch.setattr(subprocess, "Popen", popen)

    assert zendriver._shared_chrome(tmp_path / "profile", headless=True) == 4242
    assert asked == [tmp_path / "profile"]


@pytest.mark.parametrize("headless", [True, False])
@pytest.mark.parametrize("uid", [0, 1000])
@pytest.mark.parametrize("restore_session", [False, True])
def test_shared_chrome_launches_detached_when_no_chrome_answers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    headless: bool,
    uid: int,
    restore_session: bool,
) -> None:
    """The shared Chrome must survive its launcher's exit and Ctrl-C."""
    profile = tmp_path / "parent" / "profile"
    captured: dict[str, object] = {}
    process = _ChromeProcess()
    profile.mkdir(parents=True)
    (profile / "DevToolsActivePort").write_text("1\n/stale\n")

    def popen(args: list[str], **kwargs: object) -> _ChromeProcess:
        assert "--remote-debugging-port=0" not in args
        captured["args"] = args
        captured.update(kwargs)
        captured["stderr_path"] = cast(BinaryIO, kwargs["stderr"]).name
        assert not (profile / "DevToolsActivePort").exists()
        return process

    def answers(port: int) -> bool:
        return port == 4242

    monkeypatch.setattr(zendriver, "_devtools_port", _port_4242)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(zendriver, "_port_answers", answers)
    monkeypatch.setattr(zendriver, "_launched", [])
    monkeypatch.setattr(capture, "chrome_for_testing", _finds(None))
    monkeypatch.setattr(capture, "chrome_binary", lambda: "/native/chrome")
    monkeypatch.setattr(os, "getuid", lambda: uid)

    assert (
        zendriver._start_shared_chrome(
            profile,
            headless=headless,
            restore_session=restore_session,
        )
        == 4242
    )
    assert captured["start_new_session"] is True
    assert captured["stdin"] == subprocess.DEVNULL
    assert captured["stdout"] == subprocess.DEVNULL
    assert captured["stderr_path"] == str(profile.parent / ".profile.chrome.log")
    assert zendriver._launched == [process]
    args = cast(list[str], captured["args"])
    assert (
        "--screen-info={1920x1080 devicePixelRatio=1 colorDepth=24}" in args
    ) is headless
    assert args[0] == "/native/chrome"
    assert args[-1] == ("--restore-last-session" if restore_session else "about:blank")
    assert [arg for arg in args if arg.startswith("--remote-debugging-port=")] == [
        "--remote-debugging-port=4242",
    ]
    assert f"--user-data-dir={profile}" in args
    assert ("--headless=new" in args) is headless
    # Chrome's sandbox refuses to run as root.
    assert ("--no-sandbox" in args) is (uid == 0)
    assert "--remote-debugging-host=127.0.0.1" in args
    # Chrome warns "unsupported feature flag" on screen; its Local Network Access
    # blocks a cross-site frame's private requests without one.
    assert "--disable-site-isolation-trials" not in args
    # The system-Chrome fallback too: on 2026-12-03 every test launch of stock
    # Chrome raised macOS's keychain dialog on the developer's screen. Linux's
    # keyring prompt is the same class.
    assert "--use-mock-keychain" in args
    assert "--password-store=basic" in args
    assert not any(
        a.startswith(("--proxy-server=", "--host-resolver-rules=")) for a in args
    )
    assert len(zendriver._launched) == 1


def test_shared_chrome_launches_the_chrome_for_testing_it_finds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Chrome must come from the build that does not claim ``https``."""
    profile = tmp_path / "profile"
    captured: list[list[str]] = []

    def popen(args: list[str], **kwargs: object) -> _ChromeProcess:
        del kwargs
        captured.append(args)
        (profile / "DevToolsActivePort").write_text("6789\n/x\n")
        return _ChromeProcess()

    monkeypatch.setattr(zendriver, "_devtools_port", _port_4242)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(zendriver, "_port_answers", partial(int.__eq__, 6789))
    monkeypatch.setattr(zendriver, "_launched", [])
    monkeypatch.setattr(capture, "chrome_for_testing", _finds(Path("/cache/CfT")))
    # No installed Chrome: on Linux too, the download is then the one to launch.
    monkeypatch.setattr(capture, "chrome_binary", lambda: None)
    monkeypatch.setattr("zendriver.core.util.free_port", lambda: 6789)

    zendriver._shared_chrome(profile, headless=True)
    assert captured[0][0] == "/cache/CfT"
    assert "--headless=new" in captured[0]


def test_shared_chrome_waits_for_a_reported_port_to_answer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    profile = tmp_path / "parent" / "profile"

    def popen(args: list[str], **kwargs: object) -> _ChromeProcess:
        del kwargs
        assert profile.is_dir()
        assert args[0] == "/fake/chrome"
        assert args[-1] == "about:blank"
        (profile / "DevToolsActivePort").write_text("4242\n/devtools/browser/x\n")
        return _ChromeProcess()

    answers = iter([False, True])
    sleeps: list[float] = []
    monkeypatch.setattr(zendriver, "_devtools_port", _no_port)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(zendriver, "_launched", [])

    def port_answers(port: int) -> bool:
        del port
        return next(answers)

    monkeypatch.setattr(zendriver, "_port_answers", port_answers)
    monkeypatch.setattr(capture, "chrome_for_testing", _finds(None))
    monkeypatch.setattr(time, "sleep", sleeps.append)
    assert zendriver._start_shared_chrome(profile, headless=True) == 4242
    assert sleeps == [0.05]


# 24.20s is the slowest of 16 first launches timed on fresh CI runners.
@pytest.mark.parametrize("ready_after", [3.0, 24.20, 59.95])
def test_shared_chrome_waits_for_slow_startup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ready_after: float,
) -> None:
    profile = tmp_path / "profile"
    process = _ChromeProcess()
    clock = iter([0.0, 0.0, ready_after])
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        (profile / "DevToolsActivePort").write_text("4242\n/devtools/browser/x\n")

    monkeypatch.setattr(zendriver, "_devtools_port", _no_port)
    monkeypatch.setattr(subprocess, "Popen", partial(_popen, process))
    monkeypatch.setattr(zendriver, "_launched", [])
    monkeypatch.setattr(capture, "chrome_for_testing", _finds(None))

    def answers(port: int) -> bool:
        assert port == 4242
        return bool(sleeps)

    monkeypatch.setattr(zendriver, "_port_answers", answers)
    monkeypatch.setattr(
        zendriver,
        "time",
        SimpleNamespace(monotonic=lambda: next(clock), sleep=sleep),
    )
    assert zendriver._shared_chrome(profile, headless=True) == 4242
    assert sleeps == [0.05]
    assert not process.killed
    assert not process.waited


@pytest.mark.parametrize(
    ("said", "shown"),
    [
        (
            b"noise\n" * 100 + b"ERROR: Failed to create a ProcessSingleton\n",
            ": noise\nERROR: Failed to create a ProcessSingleton",
        ),
        # Chrome writes whatever bytes its libraries hand it.
        (b"\xff bad byte\n", ": \ufffd bad byte"),
        (b"", "."),
    ],
)
def test_shared_chrome_reports_a_chrome_that_exits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    said: bytes,
    shown: str,
) -> None:
    """The exit code alone does not say why; Chrome's own error output does."""

    def popen(args: list[str], **kwargs: object) -> _ChromeProcess:
        del args
        stderr = cast(BinaryIO, kwargs["stderr"])
        stderr.write(said)
        stderr.flush()
        return _ChromeProcess(returncode=21)

    monkeypatch.setattr(zendriver, "_devtools_port", _no_port)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(zendriver, "_launched", [])
    monkeypatch.setattr(capture, "chrome_for_testing", _finds(None))
    with pytest.raises(zendriver.BrowserUnavailableError) as error:
        zendriver._shared_chrome(tmp_path / "profile", headless=True)
    assert str(error.value) == f"Could not launch Chrome: it exited with code 21{shown}"


def test_shared_chrome_kills_a_chrome_that_never_reports_a_port(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    process = _ChromeProcess()
    clock = iter([0.0, 0.0, 60.0])
    monkeypatch.setattr(zendriver, "_devtools_port", _no_port)
    monkeypatch.setattr(subprocess, "Popen", partial(_popen, process))
    monkeypatch.setattr(zendriver, "_launched", [])
    monkeypatch.setattr(capture, "chrome_for_testing", _finds(None))
    monkeypatch.setattr(zendriver, "_port_answers", _answers_nowhere)
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(time, "sleep", _no_sleep)
    with pytest.raises(zendriver.BrowserUnavailableError) as exc:
        zendriver._shared_chrome(tmp_path / "profile", headless=True)
    assert str(exc.value) == "Could not launch Chrome: DevTools did not come up in 60s."
    assert process.killed
    assert process.waited


@pytest.mark.parametrize("contents", ["", "not-a-port"])
def test_shared_chrome_does_not_read_a_port_file_for_an_explicit_port(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    contents: str,
) -> None:
    profile = tmp_path / "profile"
    sleeps: list[float] = []

    def popen(args: list[str], **kwargs: object) -> _ChromeProcess:
        del args, kwargs
        (profile / "DevToolsActivePort").write_text(contents)
        return _ChromeProcess()

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        (profile / "DevToolsActivePort").write_text("4242\n/devtools/browser/x\n")

    monkeypatch.setattr(zendriver, "_devtools_port", _no_port)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(zendriver, "_port_answers", _answers_on_4242)
    monkeypatch.setattr(zendriver, "_launched", [])
    monkeypatch.setattr(capture, "chrome_for_testing", _finds(None))
    monkeypatch.setattr(time, "sleep", sleep)
    assert zendriver._shared_chrome(profile, headless=True) == 4242
    assert sleeps == []


def test_shared_chrome_reports_a_missing_chrome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def popen(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise FileNotFoundError("no chrome")

    monkeypatch.setattr(zendriver, "_devtools_port", _no_port)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(capture, "chrome_for_testing", _finds(None))
    with pytest.raises(zendriver.BrowserUnavailableError, match="no chrome"):
        zendriver._shared_chrome(tmp_path / "profile", headless=True)


def test_the_launch_lock_serializes_processes(tmp_path: Path) -> None:
    """Two processes arriving together must launch one Chrome, not two."""
    with zendriver._launch_lock(tmp_path / "profile"):
        [lock] = tmp_path.glob("*.launch.lock")
        assert not _lock_is_free(lock), "the lock is not exclusive"
    assert _lock_is_free(lock), "the lock outlived its block"


# ``flock`` binds to an open file, not a process, so this open contends with the lock
# exactly as a second process's does, without spawning one.
def _lock_is_free(lock: Path) -> bool:
    """Whether a fresh open of ``lock`` takes it at once."""
    descriptor = os.open(lock, os.O_RDWR | os.O_CLOEXEC)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        os.close(descriptor)
    return True


def test_port_answers_reports_whether_the_port_accepts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Connection:
        def close(self) -> None:
            pass

    def connect(address: tuple[str, int], timeout: float) -> Connection:
        assert address[0] == "127.0.0.1"
        assert timeout == 0.2
        if address[1] != 4242:
            raise ConnectionRefusedError
        return Connection()

    monkeypatch.setattr(socket, "create_connection", connect)
    assert zendriver._port_answers(4242)
    assert not zendriver._port_answers(4243)


def _owned_profile(tmp_path: Path, command: str) -> Path:
    """Make ``tmp_path/profile`` owned by pid 123 running ``command``."""
    profile = tmp_path / "profile"
    proc = tmp_path / "proc" / "123"
    profile.mkdir()
    proc.mkdir(parents=True)
    (profile / "SingletonLock").symlink_to("host-123")
    (proc / "cmdline").write_text(command.format(profile=profile))
    return profile


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_devtools_port_reads_the_singleton_owner_command(
    tmp_path: Path,
    platform: str,
) -> None:
    profile = tmp_path / "profile"
    process = tmp_path / "proc" / "123"
    profile.mkdir()
    process.mkdir(parents=True)
    (profile / "SingletonLock").symlink_to("host-123")
    (process / "cmdline").write_bytes(
        b"/opt/google/chrome/chrome\0"
        + f"--user-data-dir={profile}\0".encode()
        + b"--remote-debugging-port=4567\0"
        + b"about:blank\0",
    )
    other = tmp_path / "proc" / "456"
    hidden = other / "root" / profile.relative_to("/")
    hidden.mkdir(parents=True)
    (hidden / "SingletonLock").symlink_to("host-456")
    (other / "cmdline").write_text(
        f"chrome --user-data-dir={profile} --remote-debugging-port=6789",
    )
    assert (
        zendriver._devtools_port(
            profile,
            proc_root=tmp_path / "proc",
            platform=platform,
        )
        == 4567
    )


@pytest.mark.parametrize("command_port", [0, 4242])
def test_shared_chrome_reuses_profile_in_owners_mount_namespace(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    command_port: int,
) -> None:
    profile = tmp_path / "profile"
    profile.mkdir()
    unrelated = tmp_path / "proc" / "456"
    unrelated.mkdir(parents=True)
    (unrelated / "root").symlink_to(tmp_path / "vanished")
    process = tmp_path / "proc" / "123"
    namespace_profile = process / "root" / profile.relative_to("/")
    namespace_profile.mkdir(parents=True)
    (namespace_profile / "SingletonLock").symlink_to("host-with-dashes-123")
    (namespace_profile / "DevToolsActivePort").write_text(
        "4242\n/devtools/browser/id\n",
    )
    (process / "cmdline").write_bytes(
        f"chrome\0--user-data-dir={profile}\0"
        f"--remote-debugging-port={command_port}\0".encode(),
    )
    monkeypatch.setattr(
        zendriver,
        "_devtools_port",
        partial(
            zendriver._devtools_port,
            proc_root=tmp_path / "proc",
            platform="linux",
        ),
    )
    monkeypatch.setattr(zendriver, "_port_answers", _answers_on_4242)

    def popen(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError(
            "A live namespaced profile must not launch another Chrome.",
        )

    monkeypatch.setattr(subprocess, "Popen", popen)
    with patch.object(Path, "glob", return_value=iter([unrelated, process])):
        assert zendriver._shared_chrome(profile, headless=True) == 4242
    assert not (profile / "SingletonLock").is_symlink()


@pytest.mark.parametrize("owner", [None, "host-456", "host-123"])
@pytest.mark.parametrize("profile_suffix", ["", "-other"])
def test_devtools_port_validates_namespace_owner_and_profile(
    tmp_path: Path,
    owner: str | None,
    profile_suffix: str,
) -> None:
    profile = tmp_path / "profile"
    profile.mkdir()
    process = tmp_path / "proc" / "123"
    namespace_profile = process / "root" / profile.relative_to("/")
    namespace_profile.mkdir(parents=True)
    if owner is not None:
        (namespace_profile / "SingletonLock").symlink_to(owner)
    (process / "cmdline").write_text(
        f"chrome --user-data-dir={profile}{profile_suffix} --remote-debugging-port=4242",
    )
    expected = 4242 if owner == "host-123" and not profile_suffix else None
    assert (
        zendriver._devtools_port(profile, proc_root=tmp_path / "proc", platform="linux")
        == expected
    )


def test_devtools_port_takes_the_pid_after_a_dashed_hostname(tmp_path: Path) -> None:
    # Chrome names the lock ``<hostname>-<pid>``, and hostnames carry dashes.
    profile = tmp_path / "profile"
    process = tmp_path / "proc" / "123"
    profile.mkdir()
    process.mkdir(parents=True)
    (profile / "SingletonLock").symlink_to("my-dev-box-123")
    (process / "cmdline").write_text(
        f"chrome --user-data-dir={profile} --remote-debugging-port=4567",
    )
    assert zendriver._devtools_port(profile, proc_root=tmp_path / "proc") == 4567


def test_devtools_port_parses_owner_and_command_port_exactly(tmp_path: Path) -> None:
    profile = _owned_profile(
        tmp_path,
        "chrome --user-data-dir={profile} "
        "--remote-debugging-port=4567 extra-token another-token",
    )
    assert zendriver._devtools_port(profile, proc_root=tmp_path / "proc") == 4567


def test_devtools_port_uses_the_first_profile_flag(tmp_path: Path) -> None:
    profile = _owned_profile(
        tmp_path,
        "chrome --user-data-dir={profile} --user-data-dir=/second "
        "--remote-debugging-port=9",
    )
    assert zendriver._devtools_port(profile, proc_root=tmp_path / "proc") == 9


def test_devtools_port_keeps_spaces_and_dashes_in_the_profile_path(
    tmp_path: Path,
) -> None:
    profile = tmp_path / "my profile-with-dash"
    proc = tmp_path / "proc" / "123"
    profile.mkdir()
    proc.mkdir(parents=True)
    (profile / "SingletonLock").symlink_to("host-123")
    (proc / "cmdline").write_text(
        f"chrome --user-data-dir={profile} --remote-debugging-port=7",
    )
    assert zendriver._devtools_port(profile, proc_root=tmp_path / "proc") == 7


def test_devtools_port_reads_the_macos_profile_owner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "SingletonLock").symlink_to("host-123")

    def fake_run(
        args: list[str],
        *,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        assert args == ["/bin/ps", "-p", "123", "-o", "command="]
        assert (capture_output, text, check) == (True, True, False)
        return subprocess.CompletedProcess(
            args=args,
            returncode=0,
            stdout=(
                "/opt/google/chrome/chrome "
                f"--user-data-dir={profile} "
                "--remote-debugging-port=4567 about:blank\n"
            ),
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert (
        zendriver._devtools_port(
            profile,
            proc_root=tmp_path / "proc",
            platform="darwin",
        )
        == 4567
    )


def test_devtools_port_reports_a_failed_macos_ps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "SingletonLock").symlink_to("host-123")
    monkeypatch.setattr(subprocess, "run", _failed_ps)
    assert (
        zendriver._devtools_port(
            profile,
            proc_root=tmp_path / "proc",
            platform="darwin",
        )
        is None
    )


def test_devtools_port_never_runs_ps_on_linux(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "SingletonLock").symlink_to("host-123")

    def run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        del args, kwargs
        raise AssertionError("Linux proc lookup must not invoke ps")

    monkeypatch.setattr(subprocess, "run", run)
    assert (
        zendriver._devtools_port(profile, proc_root=tmp_path / "proc", platform="linux")
        is None
    )


def test_devtools_port_rejects_different_profile_with_shared_prefix(
    tmp_path: Path,
) -> None:
    profile = _owned_profile(
        tmp_path,
        "/opt/google/chrome/chrome --user-data-dir={profile}-other "
        "--remote-debugging-port=4567",
    )
    assert zendriver._devtools_port(profile, proc_root=tmp_path / "proc") is None


def test_devtools_port_rejects_stale_marker_without_profile_owner(
    tmp_path: Path,
) -> None:
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "DevToolsActivePort").write_text("4567\n/devtools/browser/id\n")
    assert zendriver._devtools_port(profile, proc_root=tmp_path / "proc") is None


@pytest.mark.parametrize(
    ("owner_alias", "caller_alias"),
    [(True, False), (False, True), (True, True)],
)
def test_devtools_port_recognizes_symlinked_profile_paths(
    tmp_path: Path,
    owner_alias: bool,
    caller_alias: bool,
) -> None:
    profile = _owned_profile(
        tmp_path,
        "chrome --user-data-dir={profile} --remote-debugging-port=0",
    )
    alias = tmp_path / "alias"
    alias.symlink_to(profile, target_is_directory=True)
    if owner_alias:
        (tmp_path / "proc" / "123" / "cmdline").write_text(
            f"chrome --user-data-dir={alias} --remote-debugging-port=0",
        )
    (profile / "DevToolsActivePort").write_text("4567\n/devtools/browser/id\n")
    assert (
        zendriver._devtools_port(
            alias if caller_alias else profile,
            proc_root=tmp_path / "proc",
        )
        == 4567
    )


def test_shared_chrome_preserves_the_aliased_owners_active_port(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    profile = _owned_profile(
        tmp_path,
        "chrome --user-data-dir={profile} --remote-debugging-port=0",
    )
    alias = tmp_path / "alias"
    alias.symlink_to(profile, target_is_directory=True)
    (tmp_path / "proc" / "123" / "cmdline").write_text(
        f"chrome --user-data-dir={alias} --remote-debugging-port=0",
    )
    active_port = profile / "DevToolsActivePort"
    marker = "4242\n/devtools/browser/id\n"
    active_port.write_text(marker)
    monkeypatch.setattr(
        zendriver,
        "_devtools_port",
        partial(zendriver._devtools_port, proc_root=tmp_path / "proc"),
    )
    monkeypatch.setattr(zendriver, "_port_answers", _answers_on_4242)

    def popen(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("A live profile must not launch another Chrome.")

    monkeypatch.setattr(subprocess, "Popen", popen)
    assert zendriver._shared_chrome(profile, headless=True) == 4242
    assert active_port.read_text() == marker


def test_devtools_port_reads_active_port_when_command_has_no_port(
    tmp_path: Path,
) -> None:
    profile = _owned_profile(
        tmp_path,
        "chrome --user-data-dir={profile} --remote-debugging-port=0",
    )
    (profile / "DevToolsActivePort").write_text("4567\n/devtools/browser/id\n")
    assert zendriver._devtools_port(profile, proc_root=tmp_path / "proc") == 4567


def test_devtools_port_needs_a_debugging_port_flag(tmp_path: Path) -> None:
    profile = _owned_profile(tmp_path, "chrome --user-data-dir={profile}")
    assert zendriver._devtools_port(profile, proc_root=tmp_path / "proc") is None


def test_devtools_port_requires_an_explicit_profile_even_in_that_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    profile = _owned_profile(tmp_path, "chrome --remote-debugging-port=4567")
    monkeypatch.chdir(profile)
    assert zendriver._devtools_port(profile, proc_root=tmp_path / "proc") is None


@pytest.mark.parametrize("active", [None, "not-a-port\n"])
def test_devtools_port_without_a_readable_active_port_is_none(
    tmp_path: Path,
    active: str | None,
) -> None:
    profile = _owned_profile(
        tmp_path,
        "chrome --user-data-dir={profile} --remote-debugging-port=0",
    )
    if active is not None:
        (profile / "DevToolsActivePort").write_text(active)
    assert zendriver._devtools_port(profile, proc_root=tmp_path / "proc") is None


_INSTALLED: Final = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


@pytest.mark.parametrize(
    ("platform", "testing", "warned"),
    [("darwin", "", True), ("darwin", "/cache/CfT", False), ("linux", "", False)],
    ids=["mac-installed", "mac-cft", "linux"],
)
def test_a_launch_on_a_mac_without_chrome_for_testing_warns_of_the_click_capture(
    *,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    platform: str,
    testing: str,
    warned: bool,
) -> None:
    # The fetch still runs: a miss costs the user's link clicks while Chrome is up,
    # never the fetch, and the warning names the fix.
    profile = tmp_path / "profile"

    def popen(args: list[str], **kwargs: object) -> _ChromeProcess:
        del args, kwargs
        (profile / "DevToolsActivePort").write_text("6789\n/x\n")
        return _ChromeProcess()

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(zendriver, "_port_answers", partial(int.__eq__, 6789))
    monkeypatch.setattr(zendriver, "_launched", [])
    monkeypatch.setattr(
        capture,
        "chrome_for_testing",
        _finds(Path(testing) if testing else None),
    )
    monkeypatch.setattr(capture, "chrome_binary", lambda: _INSTALLED)
    monkeypatch.setattr("zendriver.core.util.free_port", lambda: 6789)

    with caplog.at_level("WARNING", logger=capture.logger.name):
        zendriver._start_shared_chrome(profile, headless=True, platform=platform)

    # It names the Chrome it launched and the command that ends the capture.
    expected = (
        f"No Chrome for Testing found: launching {_INSTALLED}, which takes the links"
        " you open while it runs. Install one: npx playwright install chromium"
    )
    warnings = [record.getMessage() for record in caplog.records]
    assert warnings == ([expected] if warned else [])


def test_choosing_the_chrome_to_attach_with_warns_of_nothing(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # ``_attach`` and ``_close_chrome`` read it, and launch nothing.
    monkeypatch.setattr(capture, "chrome_for_testing", _finds(None))
    monkeypatch.setattr(capture, "chrome_binary", lambda: _INSTALLED)
    with caplog.at_level("WARNING", logger=capture.logger.name):
        assert capture.chrome_executable() == _INSTALLED
    assert caplog.records == []


@pytest.mark.parametrize(
    ("platform", "testing", "installed", "skipped"),
    [
        ("darwin", "", "/Applications/Google Chrome.app", True),
        ("darwin", "/cache/CfT", None, False),
        ("linux", "", "google-chrome", False),
        ("linux", "", None, True),
    ],
    ids=["mac-installed-only", "mac-cft", "linux-chrome", "linux-none"],
)
def test_a_real_chrome_test_never_launches_a_macs_installed_chrome(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    testing: str,
    installed: str | None,
    skipped: bool,
) -> None:
    monkeypatch.setattr(
        sys.modules[__name__],
        "chrome_for_testing",
        _finds(Path(testing) if testing else None),
    )
    monkeypatch.setattr(
        capture,
        "chrome_for_testing",
        _finds(Path(testing) if testing else None),
    )
    monkeypatch.setattr(capture, "chrome_binary", lambda: installed)
    if skipped:
        with pytest.raises(pytest.skip.Exception):
            _launchable_chrome_or_skip(platform=platform)
    else:
        _launchable_chrome_or_skip(platform=platform)


# -- open_window, _watch_window, _close_chrome -------------------------------


def test_open_window_requests_shared_headed_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[object] = []
    browser = _FakeBrowser()

    async def mode(
        profile_dir: Path,
        *,
        headless: bool | None,
        restart: bool,
    ) -> tuple[bool, bool]:
        events.append(("mode", profile_dir, headless, restart))
        return False, True

    async def attach(profile_dir: Path, *, headless: bool) -> _FakeBrowser:
        events.append(("attach", profile_dir, headless))
        return browser

    runner = _RunningPool(browser)
    pool = Mock(
        spec=BrowserPool,
        mode=mode,
        browser=attach,
        run=runner.run,
        shutdown=runner.shutdown,
    )
    gate = FileGate()

    async def watch(url: str, attached: Browser, *, gate: Gate) -> set[str]:
        assert attached is browser
        events.append(("watch", url, gate))
        return {"visited.example"}

    def clear(host: str, *, gate: Gate) -> int:
        events.append(("clear", host, gate))
        return 1

    monkeypatch.setattr(zendriver, "BrowserPool", lambda: pool)
    monkeypatch.setattr(zendriver, "_watch_window", watch)
    monkeypatch.setattr(zendriver, "clear_host", clear)
    zendriver.open_window("https://gated.example/", profile_dir=tmp_path, gate=gate)
    assert events == [
        ("mode", tmp_path, False, True),
        ("attach", tmp_path, False),
        ("watch", "https://gated.example/", gate),
        ("clear", "visited.example", gate),
    ]
    assert browser.stop_calls == 0
    assert runner.shutdowns == 1


def test_open_window_keeps_the_interrupt_when_its_shutdown_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    browser = _FakeBrowser()
    monkeypatch.setattr(browser, "config", SimpleNamespace(port=7777), raising=False)
    failed = RuntimeError("close failed")
    pool = Mock(
        spec=BrowserPool,
        mode=AsyncMock(return_value=(False, False)),
        browser=AsyncMock(return_value=browser),
        run=_RunningPool(browser).run,
        shutdown=Mock(side_effect=failed),
    )
    interrupted = KeyboardInterrupt()
    monkeypatch.setattr(zendriver, "BrowserPool", lambda: pool)
    monkeypatch.setattr(zendriver, "_watch_window", AsyncMock(side_effect=interrupted))
    monkeypatch.setattr(zendriver, "_close_chrome", AsyncMock(return_value=None))
    with pytest.raises(KeyboardInterrupt) as raised:
        zendriver.open_window("about:blank", profile_dir=tmp_path, gate=FileGate())
    assert raised.value is interrupted
    [record] = caplog.records
    assert record.getMessage() == "browser pool shutdown failed during interruption"
    assert isinstance(record.exc_info, tuple)
    assert record.exc_info[1] is failed


@pytest.mark.parametrize("stop", ["normal", "raises", "hangs"])
def test_open_window_main_thread_interrupt_stops_chrome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    stop: str,
) -> None:
    browser = _FakeBrowser()
    monkeypatch.setattr(browser, "config", SimpleNamespace(port=7777), raising=False)
    runner = _RunningPool(browser)
    mode = AsyncMock(return_value=(False, False))
    attach = AsyncMock(return_value=browser)
    pool = Mock(
        spec=BrowserPool,
        mode=mode,
        browser=attach,
        run=runner.run,
        shutdown=runner.shutdown,
    )
    interrupted = KeyboardInterrupt()
    watch = AsyncMock(side_effect=interrupted)
    error = {"normal": None, "raises": RuntimeError("stop"), "hangs": TimeoutError()}[
        stop
    ]
    close = AsyncMock(return_value=None, side_effect=error)
    gate = FileGate()
    monkeypatch.setattr(zendriver, "BrowserPool", lambda: pool)
    monkeypatch.setattr(zendriver, "_watch_window", watch)
    monkeypatch.setattr(zendriver, "_close_chrome", close)
    with pytest.raises(KeyboardInterrupt) as raised:
        zendriver.open_window("about:blank", profile_dir=tmp_path, gate=gate)
    assert raised.value is interrupted
    mode.assert_awaited_once_with(tmp_path, headless=False, restart=True)
    attach.assert_awaited_once_with(tmp_path, headless=False)
    watch.assert_awaited_once_with("about:blank", browser, gate=gate)
    close.assert_awaited_once_with(7777, profile_dir=tmp_path)
    assert runner.waits == [0, 0, 0, 30]
    assert runner.shutdowns == 1
    if error is None:
        assert not caplog.records
    else:
        [record] = caplog.records
        assert record.getMessage() == "browser stop failed during interruption"
        assert isinstance(record.exc_info, tuple)
        assert record.exc_info[1] is error


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_watch_blocks_for_attached_browser_connection(*, cancel: bool) -> None:
    browser = _FakeBrowser()
    browser.stopped = True
    ended = asyncio.Future[None]()
    assert browser.connection.listener is not None
    browser.connection.listener.task = ended
    watching = asyncio.create_task(
        zendriver._watch_window("about:blank", cast(Browser, browser), gate=FileGate()),
    )
    try:
        done, pending = await asyncio.wait({watching}, timeout=0.01)
        assert done == set()
        assert pending == {watching}
        assert browser.last_tab is not None
        assert browser.last_tab.navigations == ["about:blank"]
        if cancel:
            watching.cancel()
            with pytest.raises(asyncio.CancelledError):
                await watching
            assert not ended.cancelled()
        ended.set_result(None)
        if not cancel:
            assert await asyncio.wait_for(watching, timeout=1) == set()
        assert browser.stop_calls == 0
    finally:
        watching.cancel()
        await asyncio.gather(watching, return_exceptions=True)
        ended.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["create", "navigate"])
async def test_watch_reaps_navigation_when_browser_closes(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    browser = _FakeBrowser()
    ended = asyncio.Future[None]()
    entered = asyncio.Event()
    reaped = asyncio.Event()
    assert browser.connection.listener is not None
    browser.connection.listener.task = ended

    async def stalled(url: str) -> _FakeTab:
        del url
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            reaped.set()
        raise AssertionError("Navigation was not cancelled.")

    async def create(url: str, new_tab: bool = False) -> _FakeTab:
        assert new_tab
        if phase == "create":
            return await stalled(url)
        tab = _FakeTab(content="", href="")
        monkeypatch.setattr(tab, "get", stalled)
        return tab

    monkeypatch.setattr(browser, "get", create)
    watching = asyncio.create_task(
        zendriver._watch_window("about:blank", cast(Browser, browser), gate=FileGate()),
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        ended.set_result(None)
        assert await asyncio.wait_for(watching, timeout=0.1) == set()
        assert reaped.is_set()
    finally:
        watching.cancel()
        await asyncio.gather(watching, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("death", ["closed", "no_listener", "no_task", "finished"])
async def test_watch_returns_when_connection_has_already_ended(
    monkeypatch: pytest.MonkeyPatch,
    death: str,
) -> None:
    browser = _FakeBrowser()
    assert browser.connection.listener is not None
    ended = asyncio.Future[None]()
    browser.connection.listener.task = ended
    if death == "closed":
        browser.connection.closed = True
    elif death == "no_listener":
        browser.connection.listener = None
    elif death == "no_task":
        browser.connection.listener.task = None
    else:
        ended.set_result(None)
    entered = asyncio.Event()

    async def create(url: str, new_tab: bool = False) -> _FakeTab:
        del url, new_tab
        entered.set()
        await asyncio.Event().wait()
        raise AssertionError("Closed browser started navigation.")

    monkeypatch.setattr(browser, "get", create)
    try:
        assert (
            await asyncio.wait_for(
                zendriver._watch_window(
                    "about:blank",
                    cast(Browser, browser),
                    gate=FileGate(),
                ),
                timeout=0.1,
            )
            == set()
        )
        assert not entered.is_set()
        assert not ended.cancelled()
    finally:
        ended.cancel()


async def _headed(port: int) -> bool:
    del port
    return False


def test_close_chrome_starts_and_stops_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[_FakeBrowser] = []

    async def start(**kwargs: object) -> _FakeBrowser:
        assert kwargs["host"] == "127.0.0.1"
        assert kwargs["port"] == 9222
        assert kwargs["user_data_dir"] == _PROFILE
        browser = _FakeBrowser()
        created.append(browser)
        return browser

    def answers(port: int) -> bool:
        assert port == 9222
        assert created[0].stop_calls == 1
        return False

    monkeypatch.setattr("zendriver.start", start)
    monkeypatch.setattr(zendriver, "_read_mode", _headed)
    monkeypatch.setattr(zendriver, "_port_answers", answers)
    asyncio.run(zendriver._close_chrome(9222, profile_dir=_PROFILE))
    assert len(created) == 1
    assert created[0].stop_calls == 1


def test_close_chrome_reports_a_stuck_port(monkeypatch: pytest.MonkeyPatch) -> None:
    async def start(**kwargs: object) -> _FakeBrowser:
        del kwargs
        return _FakeBrowser()

    monkeypatch.setattr(zendriver, "_read_mode", _headed)

    clock = iter([0.0, 0.0, 10.0])
    sleeps: list[float] = []
    real_sleep, mine = asyncio.sleep, threading.get_ident()

    # Only this thread's: another test's browser thread, still winding down,
    # sleeps through ``asyncio.sleep`` too, and would spin on a fake one.
    async def sleep(seconds: float) -> None:
        if threading.get_ident() != mine:
            await real_sleep(seconds)
            return
        sleeps.append(seconds)

    monkeypatch.setattr("zendriver.start", start)
    monkeypatch.setattr(zendriver, "_port_answers", _answers_everywhere)
    # The module's clock only: the event loop reads ``time.monotonic`` too.
    monkeypatch.setattr(
        zendriver,
        "time",
        SimpleNamespace(monotonic=lambda: next(clock), sleep=time.sleep),
    )
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with pytest.raises(
        zendriver.BrowserUnavailableError,
        match=r"^Chrome on DevTools port 9222 did not close\.$",
    ):
        asyncio.run(zendriver._close_chrome(9222, profile_dir=_PROFILE))
    assert sleeps == [0.05]


def _page(target_id: str, url: str, *, opener: str | None = None) -> target.TargetInfo:
    """Build the target info Chrome reports for one page."""
    return target.TargetInfo(
        target_id=target.TargetID(target_id),
        type_="page",
        title="",
        url=url,
        attached=False,
        can_access_opener=False,
        opener_id=None if opener is None else target.TargetID(opener),
    )


class _WatchedBrowser(_FakeBrowser):
    """A window that delivers scripted target events, then closes."""

    def __init__(self, events: Sequence[object]) -> None:
        super().__init__()
        self._events = list(events)

    @override
    async def get(self, url: str, new_tab: bool = False) -> _FakeTab:
        tab = await super().get(url, new_tab=new_tab)
        for event in self._events:
            await self.connection.emit(event)
        self._events = []
        self.stopped = True
        self.connection.closed = True
        assert self.connection.listener is not None
        assert self.connection.listener.task is not None
        self.connection.listener.task.set_result(None)
        return tab


async def _watch_fake(browser: _FakeBrowser) -> set[str]:
    assert browser.connection.listener is not None
    browser.connection.listener.task = asyncio.Future[None]()
    return await zendriver._watch_window(
        "about:blank",
        cast(Browser, browser),
        gate=FileGate(),
    )


def _visits(
    monkeypatch: pytest.MonkeyPatch,
    events: Sequence[object],
) -> tuple[set[str], list[str]]:
    """Feed target events to a watched window; return its visits and clears."""
    cleared: list[str] = []

    def clear(host: str, *, gate: Gate) -> int:
        del gate
        cleared.append(host)
        return 1

    monkeypatch.setattr(zendriver, "clear_host", clear)
    browser = _WatchedBrowser(events)
    visited = asyncio.run(_watch_fake(browser))
    return visited, cleared


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_a_page_the_user_loads_lifts_its_lock(
    monkeypatch: pytest.MonkeyPatch,
    scheme: str,
) -> None:
    url = f"{scheme}://www.google.com/search?q=x"
    visited, cleared = _visits(
        monkeypatch,
        [
            target.TargetCreated(_page("own", "about:blank")),
            target.TargetInfoChanged(_page("own", url)),
            target.TargetInfoChanged(_page("own", url)),
        ],
    )
    assert visited == {"www.google.com"}
    assert cleared == ["www.google.com"]


@pytest.mark.asyncio
async def test_a_user_visit_clears_the_callers_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = FileGate()
    cleared: list[tuple[str, Gate]] = []

    def clear(host: str, *, gate: Gate) -> int:
        cleared.append((host, gate))
        return 1

    monkeypatch.setattr(zendriver, "clear_host", clear)
    browser = _WatchedBrowser(
        [target.TargetCreated(_page("own", "https://public.example/"))],
    )
    assert browser.connection.listener is not None
    browser.connection.listener.task = asyncio.Future[None]()
    assert await zendriver._watch_window(
        "about:blank",
        cast(Browser, browser),
        gate=gate,
    ) == {"public.example"}
    assert cleared == [("public.example", gate)]


def test_an_agent_tab_and_its_popups_never_lift_a_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    visited, cleared = _visits(
        monkeypatch,
        [
            target.TargetCreated(_page("agent", "about:blank#wesearch-agent")),
            target.TargetInfoChanged(_page("agent", "https://www.google.com/")),
            target.TargetCreated(
                _page("popup", "https://popup.example/", opener="agent"),
            ),
        ],
    )
    assert visited == set()
    assert cleared == []


def test_only_web_pages_count_as_visits(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = target.TargetInfo(
        target_id=target.TargetID("worker"),
        type_="service_worker",
        title="",
        url="https://worker.example/sw.js",
        attached=False,
        can_access_opener=False,
    )
    visited, _ = _visits(
        monkeypatch,
        [
            target.TargetCreated(worker),
            target.TargetInfoChanged(_page("own", "chrome://newtab/")),
            target.AttachedToTarget(
                session_id=target.SessionID("s"),
                target_info=_page("x", "https://other.example/"),
                waiting_for_debugger=False,
            ),
        ],
    )
    assert visited == set()


def test_a_misrouted_event_never_counts_as_a_visit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A foreign event type delivered to the handler is ignored (measured live).

    ``AttachedToTarget`` carries a ``target_info`` too, so without the type
    guard it would read as a visit and unlock its host.
    """
    cleared: list[str] = []

    def clear(host: str, *, gate: Gate) -> int:
        del gate
        cleared.append(host)
        return 1

    class _MisroutingBrowser(_FakeBrowser):
        @override
        async def get(self, url: str, new_tab: bool = False) -> _FakeTab:
            tab = await super().get(url, new_tab=new_tab)
            foreign = target.AttachedToTarget(
                session_id=target.SessionID("s"),
                target_info=_page("x", "https://other.example/"),
                waiting_for_debugger=False,
            )
            for handler in self.connection.handlers[target.TargetCreated]:
                result = handler(foreign, self.connection)
                if inspect.isawaitable(result):
                    await result
            self.stopped = True
            self.connection.closed = True
            assert self.connection.listener is not None
            assert self.connection.listener.task is not None
            self.connection.listener.task.set_result(None)
            return tab

    monkeypatch.setattr(zendriver, "clear_host", clear)
    visited = asyncio.run(_watch_fake(_MisroutingBrowser()))
    assert visited == set()
    assert cleared == []


def test_a_watch_needs_a_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    browser = _FakeBrowser()
    monkeypatch.setattr(browser, "connection", None)
    with pytest.raises(
        zendriver.BrowserUnavailableError,
        match=r"^The visible Chrome has no DevTools connection\.$",
    ):
        asyncio.run(
            zendriver._watch_window(
                "about:blank",
                cast(Browser, browser),
                gate=FileGate(),
            ),
        )


def test_the_window_opens_the_url_then_each_challenged_site(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    browser = _FakeBrowser()
    browser.stopped = True
    browser.connection.closed = True
    tabs: list[_FakeTab] = []
    real_get = browser.get

    async def get(url: str, new_tab: bool = False) -> _FakeTab:
        tab = await real_get(url, new_tab=new_tab)
        tabs.append(tab)
        return tab

    monkeypatch.setattr(browser, "get", get)
    gate = FileGate()
    policy = GatePolicy()
    gate.trip("gated.example::", policy, challenge_url="https://gated.example/")
    gate.trip("locked.example::", policy, challenge_url="https://locked.example/a")
    asyncio.run(
        zendriver._open_window_pages(
            "https://gated.example/",
            cast(Browser, browser),
            gate=gate,
        ),
    )
    assert browser.gets == ["about:blank", "about:blank"]
    assert [tab.navigations for tab in tabs] == [
        ["https://gated.example/"],
        ["https://locked.example/a"],
    ]


def test_a_site_that_will_not_open_spares_the_window(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _RefusingBrowser(_FakeBrowser):
        @override
        async def get(self, url: str, new_tab: bool = False) -> _FakeTab:
            raise RuntimeError("refused")

    browser = _RefusingBrowser()
    browser.stopped = True
    browser.connection.closed = True
    asyncio.run(
        zendriver._open_window_pages(
            "https://bad.example/",
            cast(Browser, browser),
            gate=FileGate(),
        ),
    )
    assert browser.stop_calls == 0
    [record] = caplog.records
    assert record.getMessage() == "could not open https://bad.example/"
    assert isinstance(record.exc_info, tuple)
    assert isinstance(record.exc_info[1], RuntimeError)


def test_main_prints_lifecycle_and_opens_url(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    opened: list[tuple[str, Path]] = []

    def open_window(url: str, *, profile_dir: Path, gate: Gate) -> None:
        assert isinstance(gate, FileGate)
        opened.append((url, profile_dir))

    profile = data_dir() / "rekursiv-ai" / "wesearch" / "fetch-zendriver"
    monkeypatch.setattr(zendriver, "open_window", open_window)
    monkeypatch.setattr(sys, "argv", ["webrowser", "https://example.com/"])
    assert zendriver.main() == 0
    assert opened == [("https://example.com/", profile)]
    assert capsys.readouterr().out == (
        f"Opening https://example.com/ in Chrome on {profile}"
        " -- close the window when done.\nWindow closed.\n"
    )


def test_main_defaults_to_a_blank_page(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []

    def open_window(url: str, *, profile_dir: Path, gate: Gate) -> None:
        del profile_dir, gate
        opened.append(url)

    monkeypatch.setattr(zendriver, "open_window", open_window)
    monkeypatch.setattr(sys, "argv", ["webrowser"])
    zendriver.main()
    assert opened == ["about:blank"]


@pytest.mark.parametrize("prog", ["webrowser", "different-name"])
def test_main_help_is_exact(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    prog: str,
) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setattr(sys, "argv", [prog, "--help"])
    with pytest.raises(SystemExit) as error:
        zendriver.main()
    assert error.value.code == 0
    assert capsys.readouterr().out == (
        "usage: webrowser [-h] [url]\n\n"
        "Open a URL in a visible Chrome on the profile the zendriver transport fetches "
        "with, to see what a fetch saw or to log in. Cookies you set persist for later "
        "fetches, readable by anyone who can read the profile directory. Close the "
        "window when done.\n\n"
        "positional arguments:\n"
        "  url         The URL to open; omit for a blank page.\n\n"
        "options:\n"
        "  -h, --help  show this help message and exit\n\n"
        "Examples:\n"
        "  webrowser https://the-site-that-failed.example/\n"
        "  webrowser https://login.example/  # seat a session cookie\n"
        "  webrowser # opens blank; navigate by hand\n"
    )


def test_no_prose_cites_a_line_number_in_this_package() -> None:
    """A ``file:NNN`` citation in prose rots the moment anything shifts.

    A line number is correct for exactly one commit and nothing re-checks it,
    so name the SYMBOL or the setting instead. Matched on the repo's OWN file
    kinds rather than any ``word.word:digits``, which would sweep in
    ``example.com:443``.
    """
    offenders = _cited_lines(_CWD.parent.parent)

    assert offenders == [], (
        "prose cites a line number, which silently rots -- name the symbol "
        f"instead: {offenders}"
    )


def test_the_line_number_scan_reads_the_package_s_own_files_alone(
    tmp_path: Path,
) -> None:
    """The public export copies the monorepo's ``lib`` modules into ``lib/``.

    Their tests hold ``rg`` output, a file's name and a line number, as data, and
    they are no part of this package's prose in the monorepo either.
    """
    # Each citation is built at run time: written whole here, it would cite itself.
    (tmp_path / "lib" / "files").mkdir(parents=True)
    (tmp_path / "lib" / "files" / "grep_test.py").write_text(f'rows = ["a.py:{2}"]\n')
    (tmp_path / "fetch").mkdir()
    (tmp_path / "fetch" / "own.py").write_text(f"# Read fetch/own.py:{12} first.\n")

    assert _cited_lines(tmp_path) == [f"fetch/own.py:{1}: fetch/own.py:{12}"]


def _cited_lines(package: Path) -> list[str]:
    """Return each line of ``package``'s own modules that cites a line number."""
    citation = re.compile(
        r"\b[\w./-]+\.(?:py|pyi|toml|ya?ml|cfg|ini|txt|md|sh|json|lock):\d+",
    )
    return [
        f"{path.relative_to(package)}:{number}: {match.group(0)}"
        for path in sorted(package.rglob("*.py"))
        if path.relative_to(package).parts[0] != "lib"
        for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(),
            start=1,
        )
        for match in [citation.search(line)]
        if match is not None
    ]


def _finds(chrome: Path | None) -> Callable[..., Path | None]:
    """Stand in for ``chrome_for_testing``: ``chrome`` on any platform."""

    def found(*, platform: str | None = None) -> Path | None:
        del platform
        return chrome

    return found


if __name__ == "__main__":
    from wesearch.lib.testing.runner import test_main

    test_main(__file__)
