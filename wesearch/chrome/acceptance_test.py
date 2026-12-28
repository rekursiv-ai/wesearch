"""Acceptance tests of the extension backend in disposable Chrome profiles.

Each test launches fresh profiles with the unpacked extension and its native
host, pairs them through the extension's own controls, and drives them through
wesearch's public API against loopback fixture sites that record every request.
Loopback stands in for the public internet here: ``127.0.0.1`` is treated as a
public host and ``127.0.0.2`` as the private destination the policy refuses.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast
from unittest.mock import patch

import json
import os
import signal
import struct
import subprocess
import threading
import time
import zlib

from treekle import PlainTree, from_plain, json_dumps

import pytest

from wesearch import browser
from wesearch.chrome import bridge, extension
from wesearch.fetch import fetch
from wesearch.fetch.common import pinned_host
from wesearch.fetch.transport import zendriver
from wesearch.fetch.transport.zendriver import BrowserUnavailableError
from wesearch.fetch.types import FetchSession, ValidatedHost
from wesearch.lib.userdirs import RUNTIME_DIR_VARIABLE
from wesearch.types.errors import FetchError
from wesearch.types.params import PolicyParams, RequestParams, RetryParams


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from wesearch.chrome.conftest import ChromeProfile, Site


pytestmark = pytest.mark.browser_chrome

_EGRESS = "203.0.113.1"


def _loopback_is_public(url: str, *, allow_private_hosts: bool) -> ValidatedHost | None:
    """Treat ``127.0.0.1`` as a public host; everything else as it is."""
    if url.startswith("http://127.0.0.1:"):
        return ValidatedHost(host="127.0.0.1", ip="127.0.0.1")
    return pinned_host(url, allow_private_hosts=allow_private_hosts)


def _rebinding(url: str, *, allow_private_hosts: bool) -> ValidatedHost | None:
    """Pass ``127.0.0.2`` too, as a name would before it rebinds privately."""
    if url.startswith("http://127.0.0.2:"):
        return ValidatedHost(host="127.0.0.2", ip="127.0.0.2")
    return _loopback_is_public(url, allow_private_hosts=allow_private_hosts)


@pytest.fixture(autouse=True)
def _public_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    # The pre-flight URL check passes the private site, as for a name that
    # rebinds; only the per-request address check in Chrome's path stops it.
    monkeypatch.setattr(browser, "pinned_host", _rebinding)
    monkeypatch.setattr(extension, "pinned_host", _loopback_is_public)


@pytest.fixture
def sessions() -> Iterator[Callable[..., FetchSession]]:
    made: list[FetchSession] = []

    def make(profile: str = "") -> FetchSession:
        session = FetchSession(
            egress=_EGRESS,
            browser_backend="extension",
            browser_profile=profile,
        )
        made.append(session)
        return session

    yield make
    for session in made:
        session.close()


def _tab_id_at(profile: ChromeProfile, url: str) -> int:
    return from_plain(
        profile.in_extension(f"chrome.tabs.query({{url: '{url}'}}).then(t => t[0].id)"),
        int,
    )


def _opened(session: FetchSession, url: str) -> browser.BrowserResult:
    result = browser.browser("open", url=url, session=session)
    assert result.tab is not None
    return result


def _tab_id(result: browser.BrowserResult) -> str:
    assert result.tab is not None
    return result.tab.tab_id


def test_pairing_then_an_approved_open_reads_only_the_owned_tab(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    with patch.object(subprocess, "Popen", wraps=subprocess.Popen) as launch:
        profile = chrome_profile("a")
    assert launch.call_args is not None
    environ = cast(dict[str, str], launch.call_args.kwargs["env"])
    assert environ["DISPLAY"] == profile.display
    assert not {"WAYLAND_DISPLAY", "WAYLAND_SOCKET", "XAUTHORITY"} & environ.keys()
    runtime = Path(environ[RUNTIME_DIR_VARIABLE])
    assert runtime.is_relative_to(profile.directory.parent.parent)
    assert environ["DBUS_SESSION_BUS_ADDRESS"] == f"unix:path={runtime / 'bus'}"
    page = site()
    page.pages["/"] = (
        200,
        dict[str, str](),
        b"<html><title>Fixture</title><body><p>Hello fixture</p></body></html>",
    )
    profile.tab(f"{page.origin}/mine")
    session = sessions(profile.connect("Profile A"))
    assert browser.browser("tabs", session=session).tabs == ()
    profile.allow(session, page.origin)
    assert page.paths() == ["/mine"]
    opened = _opened(session, f"{page.origin}/")
    assert "Hello fixture" in opened.text
    assert opened.tab is not None
    assert opened.tab.title == "Fixture"
    assert [t.tab_id for t in browser.browser("tabs", session=session).tabs] == [
        opened.tab.tab_id,
    ]
    assert browser.browser("mode", session=session).mode == "headed"
    with pytest.raises(browser.BrowserError, match="cannot change"):
        browser.browser("mode", mode="headless", restart=True, session=session)


def test_pairing_and_listing_attach_no_debugger_and_actions_only_their_tab(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = site()
    page.pages["/red"] = (
        200,
        dict[str, str](),
        b"<html><body style='margin:0;background:#ff0000'><p>red</p></body></html>",
    )
    profile.tab(f"{page.origin}/mine")
    session = sessions(profile.connect("A"))
    browser.browser("tabs", session=session)
    assert profile.attached() == []
    profile.allow(session, page.origin)
    owned = _opened(session, f"{page.origin}/red")
    assert profile.attached() == [f"{page.origin}/red"]
    personal = _tab_id_at(profile, f"{page.origin}/mine")
    profile.in_extension(
        f"chrome.tabs.update({personal}, {{active: true}}).then(() => 1)",
    )
    shot = browser.browser(
        "screenshot",
        tab_id=_tab_id(owned),
        session=session,
    ).screenshot
    assert _first_pixel(shot) == (255, 0, 0)
    active = profile.in_extension(
        "chrome.tabs.query({active: true, lastFocusedWindow: true}).then(t => t[0].url)",
    )
    assert active == f"{page.origin}/mine"


def test_sessions_reach_only_their_own_tabs(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = site()
    profile.tab(f"{page.origin}/mine")
    profile_id = profile.connect("A")
    first, second = sessions(profile_id), sessions(profile_id)
    profile.allow(first, page.origin)
    owned = _tab_id(_opened(first, f"{page.origin}/first"))
    other = _tab_id(_opened(second, f"{page.origin}/second"))
    personal = _tab_id_at(profile, f"{page.origin}/mine")
    # Group membership is a label: moving the personal tab in grants nothing.
    profile.in_extension(
        f"chrome.tabs.query({{url: '{page.origin}/first'}}).then(t =>"
        f" chrome.tabs.group({{tabIds: [{personal}], groupId: t[0].groupId}}))"
        ".then(() => 1)",
    )
    for guessed in (other, str(personal), "0" * 12):
        for action in ("inspect", "screenshot", "close"):
            with pytest.raises(
                browser.BrowserError,
                match="not one this session controls",
            ):
                browser.browser(action, tab_id=guessed, session=first)
    assert [t.tab_id for t in browser.browser("tabs", session=first).tabs] == [owned]
    assert [t.tab_id for t in browser.browser("tabs", session=second).tabs] == [other]
    assert page.paths().count("/mine") == 1


def test_a_disconnect_ends_pending_work_and_every_later_call(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = site()
    page.routes["/slow"] = _slow
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    owned = _tab_id(_opened(session, f"{page.origin}/"))
    failures: list[BaseException] = []
    started = time.monotonic()

    def navigate() -> None:
        try:
            browser.browser(
                "navigate",
                tab_id=owned,
                url=f"{page.origin}/slow",
                timeout_sec=20,
                session=session,
            )
        except (browser.BrowserError, FetchError) as error:
            failures.append(error)

    worker = threading.Thread(target=navigate)
    worker.start()
    profile.wait(lambda: "/slow" in page.paths())
    profile.evaluate(
        profile.popup(),
        "document.getElementById('disconnect').click(); 1",
    )
    worker.join(timeout=10)
    assert not worker.is_alive()
    assert failures
    assert time.monotonic() - started < 10
    profile.wait(lambda: profile.attached() == [])
    for _ in range(2):
        with pytest.raises(
            browser.BrowserError,
            match=r"lost|not connected|disconnected",
        ):
            browser.browser("inspect", tab_id=owned, session=session)
    time.sleep(0.5)  # house-ignore[sleep] -- A silent reattach would show here.
    assert profile.attached() == []
    assert profile.tab_count() >= 2


def test_a_dropped_host_never_reaches_another_profile_or_a_reused_tab(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    first, second = chrome_profile("a"), chrome_profile("b")
    page = site()
    first_id = first.connect("Same")
    second_id = second.connect("Same")
    assert first_id != second_id
    with pytest.raises(ValueError, match="Several"):
        browser.browser("tabs", session=sessions())
    session = sessions(first_id)
    first.allow(session, page.origin)
    owned = _tab_id(_opened(session, f"{page.origin}/a"))
    second_tabs = second.tab_count()
    (pairing,) = [p for p in bridge.paired_profiles() if p.profile == first_id]
    os.kill(pairing.pid, signal.SIGKILL)
    with pytest.raises(browser.BrowserError, match=r"disconnected|lost"):
        browser.browser("click", tab_id=owned, selector="p", session=session)
    with pytest.raises(browser.BrowserError, match=r"not connected|not reachable"):
        browser.browser("click", tab_id=owned, selector="p", session=session)
    assert second.tab_count() == second_tabs
    first.connect("Same")
    with pytest.raises(browser.BrowserError, match="not one this session controls"):
        browser.browser("click", tab_id=owned, selector="p", session=session)
    assert first.attached() == []


def _login(headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
    del headers
    return 200, {"set-cookie": "sid=ada; Path=/; HttpOnly"}, b"<p>Welcome</p>"


def _me(headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
    name = b"Ada" if "sid=ada" in headers.get("cookie", "") else b""
    return 200, {"content-type": "text/plain"}, name


def _missing(headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
    del headers
    return 404, {}, b"<p>not here</p>"


def test_a_browser_fetch_uses_the_selected_profiles_sign_in_in_place(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    signed_in, signed_out = chrome_profile("a"), chrome_profile("b")
    page, elsewhere = site(), site()
    page.routes.update(
        {"/login": _login, "/me": _me, "/missing": _missing, "/slow": _slow},
    )
    page.pages["/"] = (
        200,
        dict[str, str](),
        (
            b"<html><head><script>fetch('/me').then(r => r.text()).then(name => {"
            b" document.getElementById('who').textContent = name ? 'Signed in as ' + name"
            b" : 'Signed out'; })</script></head><body><p id='who'></p></body></html>"
        ),
    )
    page.pages["/hop"] = (302, {"location": f"{elsewhere.origin}/landing"}, b"")
    signed_in.tab(f"{page.origin}/login")
    signed_in.wait(lambda: "/login" in page.paths())
    rendered: dict[str, str] = {}
    for name, profile in (("in", signed_in), ("out", signed_out)):
        session = sessions(profile.connect(name))
        profile.allow(session, page.origin)
        before = profile.tab_count()
        rendered[name] = fetch(
            f"{page.origin}/",
            request=RequestParams(policy=PolicyParams(transport="zendriver")),
            session=session,
        ).decode()
        assert profile.tab_count() == before
        assert session.profiles.load(_EGRESS, "127.0.0.1") is None
    assert "Signed in as Ada" in rendered["in"]
    assert "Signed out" in rendered["out"]
    session = sessions(str(signed_in.status()["profile"]))
    signed_in.allow(session, elsewhere.origin)
    before = signed_in.tab_count()
    with pytest.raises(FetchError) as missing:
        extension.fetch_extension(f"{page.origin}/missing", session=session)
    assert missing.value.status == 404
    with pytest.raises(FetchError, match=r"connection failed|timed out"):
        extension.fetch_extension(f"{page.origin}/slow", timeout_sec=1, session=session)
    hops: list[str] = []
    extension.fetch_extension(
        f"{page.origin}/hop",
        headers={"Authorization": "Bearer origin-bound"},
        on_redirect=hops.append,
        session=session,
    )
    assert hops == [f"{elsewhere.origin}/landing"]
    signed_in.wait(lambda: signed_in.tab_count() == before)
    sent = dict(page.requests)
    landed = dict(elsewhere.requests)
    assert sent["/hop"].get("authorization") == "Bearer origin-bound"
    assert "authorization" not in landed["/landing"]


_CONTROLS = b"""<html><head><title>Controls</title></head><body>
<p id="intro">alpha line</p><p>beta line</p>
<input id="name" type="text" value="old">
<button id="go" onclick="document.getElementById('out').textContent = 'clicked:'
  + document.getElementById('name').value">Go</button>
<input id="enter" onkeydown="if (event.key === 'Enter') document.getElementById('out')
  .textContent = 'entered'">
<input id="slider" type="range" min="0" max="100" value="0" style="width:200px"
  oninput="document.getElementById('out').textContent = 'slid:' + this.value">
<p id="out">idle</p><article>first post</article><article>second post</article>
<button aria-label="Quoted &quot;label&quot;&#10;with a &#92; slash">Multiline label</button>
<div style="height:3000px"></div><p>bottom</p>
</body></html>"""


@pytest.mark.usefixtures("chrome_test_desktop")
@pytest.mark.parametrize("backend", ["isolated", "extension"])
def test_the_common_actions_behave_alike_on_both_backends(
    *,
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backend: str,
) -> None:
    page = site()
    page.pages["/"] = (200, dict[str, str](), _CONTROLS)
    page.routes["/slow"] = _slow
    if backend == "extension":
        profile = chrome_profile("a")
        session = sessions(profile.connect("A"))
        profile.allow(session, page.origin)
    else:
        monkeypatch.setattr(zendriver, "pinned_host", _loopback_is_public)
        session = FetchSession(
            egress=_EGRESS,
            browser_backend="isolated",
            profile_dir=tmp_path / "isolated",
            headless=True,
        )
    try:
        _common_actions(session, page)
    finally:
        session.close()


def _common_actions(session: FetchSession, page: Site) -> None:
    """Run the shared action suite on ``session``'s backend."""
    opened = _opened(session, f"{page.origin}/")
    tab = _tab_id(opened)
    assert "alpha line" in opened.text
    assert {e.selector for e in opened.elements} >= {"#name", "#go", "#slider"}
    (labelled,) = [e for e in opened.elements if e.label.startswith('Quoted "label"')]
    matched_label = browser.browser(
        "inspect",
        tab_id=tab,
        selector=labelled.selector,
        session=session,
    )
    assert matched_label.text == "[1] Multiline label"
    bounded = browser.browser("inspect", tab_id=tab, max_chars=5, session=session)
    assert len(bounded.text) == 5
    assert bounded.truncated
    matched = browser.browser(
        "inspect",
        tab_id=tab,
        selector="article",
        session=session,
    )
    assert matched.text == "[1] first post\n\n[2] second post"
    grepped = browser.browser("inspect", tab_id=tab, pattern="beta", session=session)
    assert grepped.text.startswith("2:")
    assert "beta line" in grepped.text
    with pytest.raises(browser.BrowserError, match="not valid CSS"):
        browser.browser("inspect", tab_id=tab, selector="p!!", session=session)
    with pytest.raises(browser.BrowserError, match="exactly one element"):
        browser.browser("click", tab_id=tab, selector="article", session=session)
    browser.browser("fill", tab_id=tab, selector="#name", text="Ada", session=session)
    clicked = browser.browser("click", tab_id=tab, selector="#go", session=session)
    assert "clicked:Ada" in clicked.text
    pressed = browser.browser(
        "press",
        tab_id=tab,
        selector="#enter",
        key="Enter",
        session=session,
    )
    assert "entered" in pressed.text
    slid = browser.browser(
        "drag",
        tab_id=tab,
        selector="#slider",
        dx=60,
        session=session,
    )
    assert "slid:" in slid.text
    assert "slid:0" not in slid.text
    assert "bottom" in browser.browser("scroll", tab_id=tab, session=session).text
    shot = browser.browser("screenshot", tab_id=tab, session=session).screenshot
    assert shot.startswith(b"\x89PNG\r\n\x1a\n")
    started = time.monotonic()
    with pytest.raises(browser.BrowserError, match="timed out"):
        browser.browser(
            "navigate",
            tab_id=tab,
            url=f"{page.origin}/slow",
            timeout_sec=1,
            session=session,
        )
    assert time.monotonic() - started < 4


_REPAINTED = b"""<title>Repainted</title>
<body style="margin: 0; background: #ff0000"><div style="height: 50px"></div>
<button id="go" onclick="document.body.style.background = '#00ff00'">Go</button>
<input id="slider" type="range" min="0" max="100" value="0" style="width:200px"
  onchange="document.getElementById('out').textContent = 'released'">
<p id="out">idle</p></body>"""


@pytest.mark.usefixtures("chrome_test_desktop")
@pytest.mark.parametrize("action", ["screenshot", "drag"])
def test_an_idle_background_tab_is_drawn_but_never_selected(
    site: Callable[..., Site],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    action: browser.BrowserAction,
) -> None:
    """Chrome stops drawing a background tab once it idles, focus emulation or not.

    Measured, Chrome 159: a screenshot asked sooner waits for one frame, drawn 4 s
    after the load; asked later, it never returns.
    """
    page = site()
    page.pages["/"] = (200, dict[str, str](), _REPAINTED)
    monkeypatch.setattr(zendriver, "pinned_host", _loopback_is_public)
    session = FetchSession(
        egress=_EGRESS,
        browser_backend="isolated",
        profile_dir=tmp_path / "isolated",
        headless=True,
    )
    try:
        pool = zendriver.get_browser_pool(session)
        chrome = pool.run(pool.browser(session.profile_dir, headless=True))
        (front,) = chrome.tabs
        tab = _tab_id(_opened(session, f"{page.origin}/"))
        browser.browser("click", tab_id=tab, selector="#go", session=session)
        _act_once_idle(session, tab, action)
        # Only a window's selected tab reads visible, so this one still is.
        shown = pool.run(front.evaluate("document.visibilityState"), timeout_sec=5)
        assert cast(object, shown) == "visible"
    finally:
        session.close()


@pytest.mark.parametrize("action", ["screenshot", "drag"])
def test_a_tab_the_user_left_is_drawn_but_never_selected(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
    action: browser.BrowserAction,
) -> None:
    profile = chrome_profile("a")
    page = site()
    page.pages["/"] = (200, dict[str, str](), _REPAINTED)
    mine = f"{page.origin}/mine"
    profile.tab(mine)
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    browser.browser("click", tab_id=tab, selector="#go", session=session)
    for url in (f"{page.origin}/", mine):
        chosen = _tab_id_at(profile, url)
        profile.in_extension(
            f"chrome.tabs.update({chosen}, {{active: true}}).then(() => 1)",
        )
    user = profile.attach(mine)
    visible = "document.visibilityState === 'visible'"
    profile.wait(lambda: profile.evaluate(user, visible) is True)
    profile.evaluate(
        user,
        "window.left = []; onblur = () => left.push('blur');"
        " document.onvisibilitychange = () => left.push(document.visibilityState); 1",
    )
    _act_once_idle(session, tab, action)
    assert profile.evaluate(user, "left") == []
    active = "chrome.tabs.query({active: true}).then(t => t.map(x => x.url))"
    assert profile.in_extension(active) == [mine]


def _act_once_idle(
    session: FetchSession,
    tab: str,
    action: browser.BrowserAction,
) -> None:
    """Run ``action`` once Chrome stopped drawing the ``_REPAINTED`` page; check it."""
    time.sleep(6)  # house-ignore[sleep] -- Chrome signals no end to drawing.
    result = browser.browser(
        action,
        tab_id=tab,
        selector="#slider" if action == "drag" else "",
        dx=60 if action == "drag" else 0,
        timeout_sec=5,
        session=session,
    )
    if action == "screenshot":
        assert _first_pixel(result.screenshot) == (0, 255, 0)
    else:
        assert "released" in result.text


_UNPAINTED = b"""<title>Unpainted</title>
<button id="go" style="opacity: 0" onclick="window.clicks = (window.clicks || 0) + 1">
Go</button>"""


def test_clicks_reach_a_document_that_has_not_painted_yet(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = site()
    page.pages["/"] = (200, dict[str, str](), _UNPAINTED)
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    browser.browser("click", tab_id=tab, selector="#go", session=session)
    assert _evaluated(session, tab, "() => window.clicks || 0") == 1
    browser.browser("navigate", tab_id=tab, url=f"{page.origin}/", session=session)
    _flow(session, "double_click", tab=tab, locator={"css": "#go"})
    assert _evaluated(session, tab, "() => window.clicks || 0") == 2


def test_an_isolated_session_overrides_a_configured_extension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WESEARCH_BROWSER_BACKEND", "extension")
    assert FetchSession().browser_backend == "extension"
    chosen = FetchSession(browser_backend="isolated")
    assert chosen.browser_backend == "isolated"
    with pytest.raises(ValueError, match="isolated"):
        extension.connection(chosen)


def test_an_unpaired_extension_session_is_unavailable_not_isolated(
    sessions: Callable[..., FetchSession],
) -> None:
    session = sessions()
    with pytest.raises(BrowserUnavailableError, match="No Chrome profile"):
        fetch(
            "http://127.0.0.1:9/",
            request=RequestParams(
                policy=PolicyParams(transport="zendriver"),
                retry=RetryParams(retries=0),
            ),
            session=session,
        )
    assert session.browsers is None


_FORM = b"""<html><head><title>Form</title></head><body>
<form onsubmit="return false">
<label for="email">Email</label><input id="email" placeholder="you@example.com" data-testid="mail">
<label for="pw">Password</label><input id="pw" type="password" value="hunter2">
<button type="button">Save</button><button type="button">Save</button>
<select id="color"><option value="r">Red</option><option value="g">Green</option></select>
<input id="agree" type="checkbox"><label for="agree">Agree</label>
<button id="later" type="button" disabled onclick="window.clicks = (window.clicks || 0) + 1">Later</button>
</form>
<div id="hov" onmouseover="this.textContent = 'hovered'">hover me</div>
<div id="dbl" ondblclick="this.textContent = 'doubled'">double me</div>
<iframe src="/inner" width="300" height="80"></iframe>
<script>setTimeout(() => { const p = document.createElement('p'); p.id = 'late';
  p.textContent = 'arrived'; document.body.append(p); }, 300);</script>
</body></html>"""


def _flow(
    session: FetchSession,
    operation: str,
    *,
    tab: str = "",
    timeout_sec: float = 10,
    **params: PlainTree,
) -> dict[str, PlainTree]:
    """Run one browser workflow; return its data."""
    return browser.browser(
        "workflow",
        tab_id=tab,
        operation=operation,
        params=params,
        timeout_sec=timeout_sec,
        session=session,
    ).data


def _granted(
    profile: ChromeProfile,
    session: FetchSession,
    operation: str,
    *,
    tab: str = "",
    allow: bool = True,
    **params: PlainTree,
) -> dict[str, PlainTree]:
    """Ask for a consent-gated workflow; answer it in Chrome; return its outcome."""
    asked = browser.browser(
        "workflow",
        tab_id=tab,
        operation=operation,
        params=params,
        session=session,
    ).data
    assert asked["outcome"] == "pending"
    request = from_plain(asked["request"], int)
    profile.click(f"{'allow' if allow else 'deny'}-request:{request}")
    return _settled(session, request)


def _settled(session: FetchSession, request: int) -> dict[str, PlainTree]:
    """Poll a request until it is settled: not pending, running, or choosing."""
    deadline = time.monotonic() + 20
    while True:
        data = _flow(session, "request", request=request)
        waiting = ("pending", "running", "choosing")
        if data["outcome"] not in waiting or time.monotonic() > deadline:
            return data
        time.sleep(0.1)  # house-ignore[sleep] -- The extension signals none.


def _size(png: bytes) -> tuple[int, int]:
    width, height = struct.unpack(">II", png[16:24])
    return width, height


def _form_site(site: Callable[..., Site]) -> Site:
    page = site()
    page.pages.update(
        {
            "/": (200, dict[str, str](), _FORM),
            "/inner": (200, dict[str, str](), b"<button>Inner</button>"),
            "/second": (200, dict[str, str](), b"<title>Second</title><p>second</p>"),
        },
    )
    return page


def test_documents_are_inspected_and_located_without_secrets(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = _form_site(site)
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    # Opening returns once the page is interactive; the frame loads after.
    _flow(session, "wait", tab=tab, until="load")
    snapshot = _flow(session, "snapshot", tab=tab)
    assert "hunter2" not in json_dumps(snapshot)
    nodes = from_plain(snapshot["nodes"], list[dict[str, PlainTree]])
    roles = {(n["role"], n["name"], n["frame"]) for n in nodes}
    assert ("textbox", "Email", "main") in roles
    assert ("button", "Inner", "main/0") in roles
    password = next(n for n in nodes if n["name"] == "Password")
    assert password["has_value"] is True
    assert "value" not in password

    def count(**locator: PlainTree) -> int:
        return from_plain(
            _flow(session, "locate", tab=tab, locator=locator)["count"],
            int,
        )

    assert count(role="button", name="Save") == 2
    assert count(label="Email") == 1
    assert count(placeholder="you@example") == 1
    assert count(test_id="mail") == 1
    assert count(text="double me") == 1
    assert count(css="input", has_text="") >= 3
    assert count(frame="main/0", role="button") == 1
    assert count(role="button", name="Save", index=1) == 1
    with pytest.raises(browser.BrowserError, match="ambiguous"):
        _flow(session, "hover", tab=tab, locator={"role": "button", "name": "Save"})
    with pytest.raises(browser.BrowserError, match="absent"):
        _flow(session, "hover", tab=tab, locator={"role": "button", "name": "Gone"})
    email = from_plain(
        _flow(session, "locate", tab=tab, locator={"label": "Email"})["matches"],
        list[_Located],
    )[0]
    rect = email["rect"]
    hit = from_plain(
        _flow(
            session,
            "hit_test",
            tab=tab,
            x=rect["x"] + rect["width"] / 2,
            y=rect["y"] + rect["height"] / 2,
        )["element"],
        _Located,
    )
    assert hit["name"] == "Email"
    _flow(session, "reload", tab=tab)
    with pytest.raises(browser.BrowserError, match="stale"):
        _flow(session, "hover", tab=tab, locator={"handle": email["handle"]})


class _Rect(TypedDict):
    x: float
    y: float
    width: float
    height: float


class _Located(TypedDict):
    handle: str
    name: str
    rect: _Rect


def test_input_navigation_and_waits_act_once(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = _form_site(site)
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    _flow(session, "hover", tab=tab, locator={"css": "#hov"})
    _flow(session, "double_click", tab=tab, locator={"css": "#dbl"})
    _flow(session, "type", tab=tab, locator={"label": "Email"}, text="ada@example.com")
    assert _flow(
        session,
        "select",
        tab=tab,
        locator={"css": "#color"},
        values=["g"],
    ) == {"values": ["g"]}
    assert _flow(session, "check", tab=tab, locator={"css": "#agree"}) == {
        "checked": True,
    }
    assert _flow(session, "uncheck", tab=tab, locator={"css": "#agree"}) == {
        "checked": False,
    }
    state = _evaluated(
        session,
        tab,
        "() => [hov.textContent, dbl.textContent, email.value, color.value, agree.checked]",
    )
    assert state == ["hovered", "doubled", "ada@example.com", "g", False]
    _flow(session, "wait", tab=tab, until="present", locator={"css": "#late"})
    with pytest.raises(browser.BrowserError, match=r"timed out|deadline"):
        _flow(
            session,
            "wait",
            tab=tab,
            until="hidden",
            locator={"css": "#late"},
            timeout_sec=1,
        )
    with pytest.raises(browser.BrowserError, match=r"disabled|deadline|timed out"):
        _flow(
            session,
            "double_click",
            tab=tab,
            locator={"css": "#later"},
            timeout_sec=1,
        )
    _evaluated(session, tab, "() => { later.disabled = false; return true; }")
    time.sleep(0.3)  # house-ignore[sleep] -- A replayed click would land here.
    assert _evaluated(session, tab, "() => window.clicks || 0") == 0
    browser.browser(
        "navigate",
        tab_id=tab,
        url=f"{page.origin}/second",
        session=session,
    )
    assert str(_flow(session, "back", tab=tab)["url"]).endswith("/")
    assert str(_flow(session, "forward", tab=tab)["url"]).endswith("/second")
    reloaded = _flow(session, "reload", tab=tab)
    assert str(reloaded["url"]).endswith("/second")
    _flow(session, "wait", tab=tab, until="url", url="/second")
    _flow(session, "wait", tab=tab, until="networkidle")


def _evaluated(session: FetchSession, tab: str, function: str) -> PlainTree:
    return _flow(session, "evaluate", tab=tab, function=function)["value"]


def test_evaluation_is_bounded_and_bound_to_its_document(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = _form_site(site)
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    assert _flow(
        session,
        "evaluate",
        tab=tab,
        function="(a, b) => ({sum: a + b, title: document.title})",
        args=[2, 3],
    ) == {"value": {"sum": 5, "title": "Form"}}
    reachable = (
        "() => [typeof chrome === 'undefined' || !chrome.debugger, !window.__ws]"
    )
    assert _evaluated(session, tab, reachable) == [True, True]
    document = _flow(session, "snapshot", tab=tab)["document"]
    with pytest.raises(browser.BrowserError, match="not JSON-serializable"):
        _evaluated(session, tab, "() => () => 1")
    with pytest.raises(browser.BrowserError, match="max_bytes"):
        _flow(
            session,
            "evaluate",
            tab=tab,
            function="() => 'x'.repeat(100)",
            max_bytes=10,
        )
    handle = from_plain(
        _flow(session, "locate", tab=tab, locator={"label": "Email"})["matches"],
        list[_Located],
    )[0]["handle"]
    assert (
        _flow(session, "evaluate", tab=tab, handle=handle, function="(el) => el.id")[
            "value"
        ]
        == "email"
    )
    _flow(session, "reload", tab=tab)
    with pytest.raises(browser.BrowserError, match="stale"):
        _flow(session, "evaluate", tab=tab, document=document, function="() => 1")
    with pytest.raises(browser.BrowserError, match="stale"):
        _flow(session, "evaluate", tab=tab, handle=handle, function="(el) => el.id")
    with pytest.raises(browser.BrowserError, match="not an approved document"):
        _flow(session, "evaluate", tab=tab, frame="frame:nothing", function="() => 1")


def test_a_viewport_override_is_confined_to_its_tab(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = _form_site(site)
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    window = "chrome.windows.getLastFocused().then(w => [w.width, w.height])"
    before = profile.in_extension(window)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    other = _tab_id(_opened(session, f"{page.origin}/second"))
    default = _evaluated(session, other, "() => innerWidth")
    assert _flow(session, "viewport", tab=tab, width=400, height=300) == {
        "viewport": {"width": 400, "height": 300},
    }
    shot = browser.browser("screenshot", tab_id=tab, session=session).screenshot
    assert _size(shot) == (400, 300)
    assert _evaluated(session, other, "() => innerWidth") == default
    assert profile.in_extension(window) == before
    with pytest.raises(ValueError, match="100-7680"):
        _flow(session, "viewport", tab=tab, width=99, height=300)
    browser.browser(
        "navigate",
        tab_id=tab,
        url=f"{page.origin}/second",
        session=session,
    )
    assert _evaluated(session, tab, "() => [innerWidth, innerHeight]") == [400, 300]
    reset = _flow(session, "viewport_reset", tab=tab)
    assert reset["viewport"] != {"width": 400, "height": 300}
    assert _evaluated(session, tab, "() => innerWidth") == default


def test_the_cursor_shows_actions_but_never_their_results(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = _form_site(site)
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    layout = "() => [document.body.scrollHeight, document.body.scrollWidth]"
    before = _evaluated(session, tab, layout)
    _flow(session, "hover", tab=tab, locator={"css": "#hov"})
    shown = "() => Boolean(document.querySelector('wesearch-cursor'))"
    profile.wait(lambda: _evaluated(session, tab, shown) is True)
    assert _evaluated(session, tab, layout) == before
    assert "wesearch" not in json_dumps(_flow(session, "snapshot", tab=tab))
    browser.browser("screenshot", tab_id=tab, session=session)
    assert _evaluated(session, tab, shown) is False
    profile.evaluate(profile.popup(), "document.getElementById('cursor').click(); 1")
    profile.wait(lambda: profile.status()["cursor"] is False)
    _flow(session, "hover", tab=tab, locator={"css": "#dbl"})
    assert _evaluated(session, tab, shown) is False


def test_focus_and_handoff_need_the_user_and_leave_the_page(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = _form_site(site)
    profile.tab(f"{page.origin}/mine")
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    personal = _tab_id_at(profile, f"{page.origin}/mine")
    profile.in_extension(
        f"chrome.tabs.update({personal}, {{active: true}}).then(() => 1)",
    )
    active = "chrome.tabs.query({active: true}).then(t => t.map(x => x.url))"
    assert (
        _granted(profile, session, "focus", tab=tab, allow=False)["outcome"] == "denied"
    )
    assert profile.in_extension(active) == [f"{page.origin}/mine"]
    assert _granted(profile, session, "focus", tab=tab)["outcome"] == "completed"
    assert profile.in_extension(active) == [f"{page.origin}/"]
    _flow(session, "type", tab=tab, locator={"label": "Email"}, text="half")
    returned = _flow(session, "handoff", tab=tab)
    assert returned == {"title": "Form", "url": f"{page.origin}/"}
    assert profile.attached() == []
    with pytest.raises(browser.BrowserError, match="not one this session controls"):
        browser.browser("inspect", tab_id=tab, session=session)
    user = profile.attach(f"{page.origin}/")
    assert profile.evaluate(user, "document.getElementById('email').value") == "half"


def test_a_turn_ends_with_only_its_temporary_tabs_closed(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = _form_site(site)
    profile_id = profile.connect("A")
    session, parallel = sessions(profile_id), sessions(profile_id)
    profile.allow(session, page.origin)
    temporary = _tab_id(_opened(session, f"{page.origin}/?t"))
    _flow(session, "keep", tab=temporary, keep=False)
    kept = _tab_id(_opened(session, f"{page.origin}/?k"))
    handed = _tab_id(_opened(session, f"{page.origin}/?h"))
    _flow(session, "handoff", tab=handed)
    theirs = _tab_id(_opened(parallel, f"{page.origin}/?p"))
    ended = _flow(session, "end_turn")
    assert ended == {"closed": [temporary], "kept": [kept]}
    assert profile.attached() == [f"{page.origin}/?p"]
    with pytest.raises(browser.BrowserError, match="resume the turn"):
        browser.browser("inspect", tab_id=kept, session=session)
    assert _flow(session, "resume_turn") == {"resumed": [kept]}
    assert "second" not in browser.browser("inspect", tab_id=kept, session=session).text
    with pytest.raises(browser.BrowserError, match="not one this session controls"):
        browser.browser("inspect", tab_id=handed, session=session)
    assert [t.tab_id for t in browser.browser("tabs", session=parallel).tabs] == [
        theirs,
    ]
    open_urls = profile.in_extension(
        "chrome.tabs.query({}).then(t => t.map(x => x.url))",
    )
    assert f"{page.origin}/?h" in str(open_urls)
    assert f"{page.origin}/?t" not in str(open_urls)


_LOGIN = b"""<title>Sign in</title>
<form onsubmit="document.cookie = 'sid=1'; location.href = '/account'; return false">
<input name="user" id="user"><input type="password" name="pass" id="pass">
<input name="code" id="code"><button id="go">Sign in</button></form>"""


def test_a_takeover_hands_the_tab_to_the_user_and_back(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = site()
    page.pages["/"] = (200, dict[str, str](), _LOGIN)
    page.pages["/account"] = (200, dict[str, str](), b"<title>Account</title><p>Hi</p>")
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    asked = _flow(session, "takeover", tab=tab, reason="sign in")
    request = from_plain(asked["request"], int)
    profile.click(f"allow-request:{request}")
    profile.wait(
        lambda: _flow(session, "request", request=request)["outcome"] == "user",
    )
    assert profile.attached() == []
    with pytest.raises(browser.BrowserError, match="user has control"):
        browser.browser("inspect", tab_id=tab, session=session)
    assert _flow(session, "resume", tab=tab)["outcome"] == "user"
    user = profile.attach(f"{page.origin}/")
    profile.evaluate(
        user,
        "user.value = 'ada'; pass.value = 's3cret-pw'; code.value = '424242';"
        " go.click(); true",
    )
    # The site sees the request before Chrome commits the page, and until then the tab
    # still names the old one.
    profile.wait(
        lambda: any(
            url.startswith(f"{page.origin}/account") for url in profile.page_urls()
        ),
    )
    profile.click(f"resume:{request}")
    resumed = _flow(session, "resume", tab=tab)
    assert resumed["outcome"] == "completed"
    assert resumed["origin_changed"] is False
    assert resumed["password_fields"] == 0
    assert str(resumed["url"]).startswith(f"{page.origin}/account")
    text = browser.browser("inspect", tab_id=tab, session=session).text
    every = json_dumps(resumed) + text + json_dumps(profile.status())
    for secret in ("s3cret-pw", "424242"):
        assert secret not in every
    again = from_plain(_flow(session, "takeover", tab=tab)["request"], int)
    profile.click(f"allow-request:{again}")
    profile.click(f"keep:{again}")
    with pytest.raises(browser.BrowserError, match="not one this session controls"):
        _flow(session, "resume", tab=tab)


_UPLOAD = b"""<title>Upload</title>
<input type="file" id="f" onchange="this.files[0].text().then(t => got.textContent = t)">
<input type="file" id="other"><p id="got"></p>"""


def test_an_upload_reaches_only_the_approved_control(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
    tmp_path: Path,
) -> None:
    profile = chrome_profile("a")
    page = site()
    page.pages["/"] = (200, dict[str, str](), _UPLOAD)
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    chosen = tmp_path / "note.txt"
    chosen.write_text("fixture bytes")
    canceled = _flow(session, "upload", tab=tab, locator={"css": "#f"})
    first = from_plain(canceled["request"], int)
    profile.click(f"allow-request:{first}")
    profile.click(f"cancel-upload:{first}")
    assert _settled(session, first)["outcome"] == "canceled"
    moved = from_plain(
        _flow(session, "upload", tab=tab, locator={"css": "#f"})["request"],
        int,
    )
    browser.browser("navigate", tab_id=tab, url=f"{page.origin}/", session=session)
    profile.click(f"allow-request:{moved}")
    profile.choose_files(moved, [chosen])
    assert _settled(session, moved)["outcome"] == "canceled"
    assert _evaluated(session, tab, "() => got.textContent") == ""
    good = from_plain(
        _flow(session, "upload", tab=tab, locator={"css": "#f"})["request"],
        int,
    )
    profile.click(f"allow-request:{good}")
    profile.choose_files(good, [chosen])
    done = _settled(session, good)
    assert done["outcome"] == "completed"
    assert done["files"] == [{"name": "note.txt", "size": 13}]
    profile.wait(
        lambda: _evaluated(session, tab, "() => got.textContent") == "fixture bytes",
    )
    assert _evaluated(session, tab, "() => other.files.length") == 0
    with pytest.raises(browser.BrowserError, match="not a file control"):
        _flow(session, "upload", tab=tab, locator={"css": "#got"})


def test_a_download_becomes_an_artifact_only_when_verified(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = site()
    page.pages["/"] = (200, dict[str, str](), b'<a id="get" href="/file.bin">get</a>')
    disposition = {"content-type": "application/octet-stream"}
    page.pages["/file.bin"] = (200, disposition, b"\x00\x01\x02payload")
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    url = f"{page.origin}/file.bin"
    first = _granted(
        profile,
        session,
        "download",
        tab=tab,
        url=url,
        expected_name="file.bin",
    )
    second = _granted(profile, session, "download", tab=tab, locator={"css": "#get"})
    artifacts = [from_plain(d["artifact"], _Artifact) for d in (first, second)]
    assert [Path(a["path"]).read_bytes() for a in artifacts] == [
        b"\x00\x01\x02payload",
    ] * 2
    assert artifacts[0]["path"] != artifacts[1]["path"]
    assert all(a["size"] == 10 for a in artifacts)
    denied = _granted(profile, session, "download", tab=tab, url=url, allow=False)
    assert denied["outcome"] == "denied"
    assert "artifact" not in denied
    small = _granted(profile, session, "download", tab=tab, url=url, max_bytes=3)
    assert "artifact" not in small
    with pytest.raises(browser.BrowserError, match="approved site"):
        _flow(session, "download", tab=tab, url="http://127.0.0.1:9/x.bin")


class _Artifact(TypedDict):
    path: str
    size: int


def test_page_assets_export_from_chrome_without_a_request(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = site()
    page.pages.update(
        {
            "/": (
                200,
                dict[str, str](),
                b'<img src="/a.txt?sig=1"><script src="/b.js"></script>',
            ),
            "/a.txt": (200, {"content-type": "text/plain"}, b"alpha"),
            "/b.js": (200, {"content-type": "text/javascript"}, b"var b = 1;"),
        },
    )
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    assets = from_plain(
        _flow(session, "assets", tab=tab)["assets"],
        list[dict[str, PlainTree]],
    )
    assert all("sig=" not in str(a["source"]) for a in assets)
    script = next(a for a in assets if str(a["source"]).endswith("/b.js"))
    denied = _granted(
        profile,
        session,
        "export_assets",
        tab=tab,
        ids=[script["id"]],
        allow=False,
    )
    assert denied["outcome"] == "denied"
    exported = _granted(profile, session, "export_assets", tab=tab, ids=[script["id"]])
    bundle = Path(str(exported["bundle"]))
    assert json.loads((bundle / "manifest.json").read_text())[0]["file"] == "b.js"
    assert (bundle / "b.js").read_bytes() == b"var b = 1;"
    # The page's own loads run on past the listing: Chrome fetches the favicon,
    # and the text/plain image a second time, at no fixed point.
    assert [p for p in page.paths() if p.startswith("/b.js")] == ["/b.js"]
    browser.browser("navigate", tab_id=tab, url=f"{page.origin}/", session=session)
    stale = _granted(profile, session, "export_assets", tab=tab, ids=[script["id"]])
    assert stale["items"] == [{"id": script["id"], "status": "expired"}]


def test_profile_reads_need_a_revocable_grant(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = _form_site(site)
    profile.tab(f"{page.origin}/second")
    session = sessions(profile.connect("A"))
    profile.wait(lambda: "/second" in page.paths())
    history = _granted(profile, session, "history", text="Second", start_time=0)
    assert history["outcome"] == "completed"
    _flow(session, "history", text="", start_time=0)
    visited = from_plain(
        _flow(session, "history", start_time=0)["items"],
        list[dict[str, PlainTree]],
    )
    assert any(str(i["url"]).endswith("/second") for i in visited)
    profile.click("revoke-grant:history")
    assert _flow(session, "history", start_time=0)["outcome"] == "pending"
    assert _granted(profile, session, "tabs_query")["outcome"] == "completed"
    tabs = _flow(session, "tabs_query", text="second")
    rows = from_plain(tabs["tabs"], list[dict[str, PlainTree]])
    (row,) = rows
    pinned = _granted(
        profile,
        session,
        "layout",
        changes=[{"kind": "pin", "tab": row["ref"]}],
    )
    assert pinned["outcome"] == "completed"
    is_pinned = (
        f"chrome.tabs.query({{url: '{page.origin}/second'}}).then(t => t[0].pinned)"
    )
    assert profile.in_extension(is_pinned) is True
    audit = from_plain(profile.status()["audit"], list[dict[str, PlainTree]])
    assert audit[0]["change"] == "pin"
    tree = _granted(profile, session, "bookmarks")
    assert tree["outcome"] == "completed"
    made = _granted(
        profile,
        session,
        "bookmark_change",
        change={"action": "create", "title": "Fixture", "url": f"{page.origin}/"},
    )
    assert made["outcome"] == "completed"
    with pytest.raises(browser.BrowserError, match="http or https"):
        _flow(
            session,
            "bookmark_change",
            change={"action": "create", "url": "file:///x"},
        )
    with pytest.raises(browser.BrowserError, match="protected"):
        _flow(session, "bookmark_change", change={"action": "remove", "id": "1"})


def test_direct_devtools_reach_only_owned_targets(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = _form_site(site)
    profile_id = profile.connect("A")
    session, other = sessions(profile_id), sessions(profile_id)
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    theirs = _tab_id(_opened(other, f"{page.origin}/second"))
    targets = from_plain(
        _flow(session, "cdp_targets", tab=tab)["targets"],
        list[dict[str, str]],
    )
    handle = targets[0]["target"]
    result = _flow(
        session,
        "cdp",
        target=handle,
        method="Runtime.evaluate",
        params={"expression": "document.title", "returnByValue": True},
    )
    assert json_dumps(result).count("Form") == 1
    for method in ("Target.getTargets", "Network.getAllCookies", "Browser.close"):
        with pytest.raises(
            browser.BrowserError,
            match="ownership, site, or file policy",
        ):
            _flow(session, "cdp", target=handle, method=method)
    with pytest.raises(browser.BrowserError, match="never exposed"):
        _flow(session, "cdp", target="root", method="Browser.getVersion")
    their_handle = from_plain(
        _flow(other, "cdp_targets", tab=theirs)["targets"],
        list[dict[str, str]],
    )[0]["target"]
    with pytest.raises(browser.BrowserError, match="not one this session holds"):
        _flow(session, "cdp", target=their_handle, method="Runtime.evaluate")
    with pytest.raises(browser.BrowserError, match="approved site"):
        _flow(
            session,
            "cdp",
            target=handle,
            method="Page.navigate",
            params={"url": "http://127.0.0.2:9/"},
        )
    _flow(session, "cdp_subscribe", target=handle, events=["Page.lifecycleEvent"])
    _flow(
        session,
        "cdp",
        target=handle,
        method="Page.setLifecycleEventsEnabled",
        params={"enabled": True},
    )
    _flow(session, "reload", tab=tab)
    events = from_plain(
        _flow(session, "cdp_events", target=handle)["events"],
        list[dict[str, PlainTree]],
    )
    assert events
    assert all(e["method"] == "Page.lifecycleEvent" for e in events)
    _flow(session, "handoff", tab=tab)
    with pytest.raises(browser.BrowserError, match="not one this session holds"):
        _flow(session, "cdp", target=handle, method="Runtime.evaluate")


def test_webmcp_is_reported_unavailable_where_chrome_lacks_it(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = _form_site(site)
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    assert _evaluated(session, tab, "() => typeof document.modelContext") == "undefined"
    with pytest.raises(browser.BrowserError, match="does not expose WebMCP"):
        _flow(session, "webmcp_tools", tab=tab)


_TOOLS = b"""<title>Tools</title><script>
window.echo = new AbortController();
const echo = {name: 'echo', description: 'Echo text', inputSchema: {type: 'object',
  properties: {text: {type: 'string'}}, required: ['text'], additionalProperties: false},
  execute: async ({text}) => 'echo:' + text};
document.modelContext.registerTool(echo, {signal: window.echo.signal});
document.modelContext.registerTool({name: 'buy', description: 'Buy', inputSchema: {
  type: 'object', properties: {}}, annotations: {consequentialHint: true},
  execute: async () => { window.bought = (window.bought || 0) + 1; return 'bought'; }});
window.replace = () => { window.echo.abort(); window.echo = new AbortController();
  document.modelContext.registerTool(echo, {signal: window.echo.signal}); };
</script>"""


def test_webmcp_tools_are_called_only_as_registered_and_approved(
    chrome_profile: Callable[..., ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a", labs=("enable-webmcp-testing@1",))
    page = site()
    page.pages["/"] = (200, dict[str, str](), _TOOLS)
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))

    def discover() -> dict[str, dict[str, PlainTree]]:
        listed = _flow(session, "webmcp_tools", tab=tab)["tools"]
        tools = from_plain(listed, list[dict[str, PlainTree]])
        return {str(t["name"]): t for t in tools}

    def call(
        tool: str,
        *,
        input: PlainTree,
        approved_request: int = 0,
    ) -> dict[str, PlainTree]:
        return _flow(
            session,
            "webmcp_call",
            tab=tab,
            tool=tool,
            input=input,
            approved_request=approved_request,
        )

    tools = discover()
    assert set(tools) == {"echo", "buy"}
    assert tools["buy"]["consequential"] is True
    assert tools["echo"]["origin"] == page.origin
    echo = str(tools["echo"]["handle"])
    assert call(echo, input={"text": "hi"}) == {"output": "echo:hi", "untrusted": True}
    with pytest.raises(browser.BrowserError, match="needs text"):
        call(echo, input={})
    with pytest.raises(browser.BrowserError, match="must be a string"):
        call(echo, input={"text": 1})
    with pytest.raises(browser.BrowserError, match="takes no extra"):
        call(echo, input={"text": "a", "extra": 1})
    buy = str(tools["buy"]["handle"])
    request = from_plain(call(buy, input={})["request"], int)
    profile.click(f"deny-request:{request}")
    with pytest.raises(browser.BrowserError, match="denied"):
        call(buy, input={}, approved_request=request)
    assert _evaluated(session, tab, "() => window.bought || 0") == 0
    request = from_plain(call(buy, input={})["request"], int)
    profile.click(f"allow-request:{request}")
    _settled(session, request)
    assert call(buy, input={}, approved_request=request)["output"] == "bought"
    with pytest.raises(browser.BrowserError, match="used"):
        call(buy, input={}, approved_request=request)
    _evaluated(session, tab, "() => { window.replace(); return 1; }")
    with pytest.raises(browser.BrowserError, match="removed or replaced"):
        call(echo, input={"text": "hi"})
    echo = str(discover()["echo"]["handle"])
    _evaluated(session, tab, "() => { window.echo.abort(); return 1; }")
    with pytest.raises(browser.BrowserError, match="removed or replaced"):
        call(echo, input={"text": "hi"})
    buy = str(discover()["buy"]["handle"])
    _flow(session, "reload", tab=tab)
    with pytest.raises(browser.BrowserError, match="stale"):
        call(buy, input={})
    assert set(discover()) == {"echo", "buy"}


_MAKER = b"""<title>Maker</title>
<button id="make" onclick="const a = document.createElement('a');
  a.href = window.URL.createObjectURL(new Blob(['made by page'])); a.download = 'made.txt';
  document.body.append(a); a.click();">Make</button>"""


def test_a_page_generated_download_is_claimed_only_from_its_document(
    chrome_profile: Callable[..., ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = site()
    page.pages["/"] = (200, dict[str, str](), _MAKER)
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    made = _granted(profile, session, "download", tab=tab, locator={"css": "#make"})
    assert made["outcome"] == "completed"
    artifact = from_plain(made["artifact"], _Artifact)
    assert Path(artifact["path"]).read_bytes() == b"made by page"
    assert artifact["size"] == 12
    user = profile.page(f"{page.origin}/")
    button = "document.getElementById('make') !== null"
    profile.wait(lambda: profile.evaluate(user, button) is True)
    profile.evaluate(user, "document.getElementById('make').click(); 1")
    profile.wait(lambda: len(list(profile.downloads.glob("made*.txt"))) == 1)
    asked = _flow(session, "download", tab=tab, locator={"css": "#make"})
    request = from_plain(asked["request"], int)
    _flow(session, "reload", tab=tab)
    profile.click(f"allow-request:{request}")
    stale = _settled(session, request)
    assert stale["outcome"] == "failed"
    assert "artifact" not in stale


def test_profile_reads_cover_recently_closed_top_sites_and_notifications(
    chrome_profile: Callable[..., ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = _form_site(site)
    for visit in range(3):
        profile.tab(f"{page.origin}/second?{visit}")
    profile.wait(lambda: "/second?2" in page.paths())
    closing = _tab_id_at(profile, f"{page.origin}/second?2")
    profile.in_extension(f"chrome.tabs.remove({closing}).then(() => 1)")
    session = sessions(profile.connect("A"))
    assert _granted(profile, session, "recent")["outcome"] == "completed"
    recent = from_plain(_flow(session, "recent")["items"], list[dict[str, PlainTree]])
    assert any(str(r.get("url", "")).endswith("/second?2") for r in recent)
    assert _granted(profile, session, "top_sites")["outcome"] == "completed"
    top = _flow(session, "top_sites", limit=5)["items"]
    assert len(from_plain(top, list[dict[str, PlainTree]])) <= 5
    profile.click("revoke-grant:recent")
    assert _flow(session, "recent")["outcome"] == "pending"
    granted = _granted(profile, session, "notify", title="T", message="M")
    assert granted["outcome"] == "completed"
    shown = "chrome.notifications.getAll().then(n => Object.keys(n).length)"
    done = "Fixture finished."
    assert (
        _flow(session, "notify", title="Done", message=done)["outcome"] == "completed"
    )
    assert _flow(session, "notify", title="Done", message=done) == {
        "outcome": "denied",
        "reason": "duplicate",
    }
    assert _flow(session, "notify", title="Two", message="2.")["outcome"] == "completed"
    assert (
        _flow(session, "notify", title="Three", message="3.")["outcome"] == "completed"
    )
    assert _flow(session, "notify", title="Four", message="4.") == {
        "outcome": "denied",
        "reason": "rate limited",
    }
    assert profile.in_extension(shown) == 3
    with pytest.raises(browser.BrowserError, match="title and a message"):
        _flow(session, "notify", title="", message="x")


def _bookmark(profile: ChromeProfile, ident: str) -> dict[str, PlainTree]:
    return from_plain(
        profile.in_extension(
            f"chrome.bookmarks.get('{ident}').then(([b]) => ({{title: b.title,"
            " url: b.url || '', parent: b.parentId}))",
        ),
        dict[str, PlainTree],
    )


def test_bookmarks_change_only_as_the_user_approves(
    chrome_profile: Callable[..., ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = _form_site(site)
    session = sessions(profile.connect("A"))
    assert _granted(profile, session, "bookmarks")["outcome"] == "completed"

    def change(*, allow: bool = True, **fields: PlainTree) -> dict[str, PlainTree]:
        return _granted(profile, session, "bookmark_change", allow=allow, change=fields)

    folder = str(change(action="create", title="Folder")["id"])
    mark = str(change(action="create", title="Mark", url=f"{page.origin}/")["id"])
    denied = change(allow=False, action="update", id=mark, title="Denied")
    assert denied["outcome"] == "denied"
    assert _bookmark(profile, mark)["title"] == "Mark"
    change(action="update", id=mark, title="Renamed", url=f"{page.origin}/second")
    assert _bookmark(profile, mark) == {
        "title": "Renamed",
        "url": f"{page.origin}/second",
        "parent": _bookmark(profile, folder)["parent"],
    }
    change(action="move", id=mark, parent=folder)
    assert _bookmark(profile, mark)["parent"] == folder
    with pytest.raises(browser.BrowserError, match="not empty"):
        _flow(session, "bookmark_change", change={"action": "remove", "id": folder})
    late = {"action": "update", "id": mark, "title": "Late"}
    request = from_plain(_flow(session, "bookmark_change", change=late)["request"], int)
    profile.in_extension(
        f"chrome.bookmarks.update('{mark}', {{title: 'User'}}).then(() => 1)",
    )
    profile.click(f"allow-request:{request}")
    assert _settled(session, request)["outcome"] == "denied"
    assert _bookmark(profile, mark)["title"] == "User"
    change(action="remove", id=mark)
    change(action="remove", id=folder)
    gone = f"chrome.bookmarks.get('{folder}').then(() => true, () => false)"
    assert profile.in_extension(gone) is False


def _row(session: FetchSession, url: str) -> dict[str, PlainTree]:
    listed = from_plain(
        _flow(session, "tabs_query", text=url.rsplit("/", 1)[1])["tabs"],
        list[dict[str, PlainTree]],
    )
    (row,) = [r for r in listed if r["url"] == url]
    return row


def _tab_layout(profile: ChromeProfile, url: str) -> dict[str, PlainTree]:
    return from_plain(
        profile.in_extension(
            f"chrome.tabs.query({{}}).then(t => t.filter(x => x.url === '{url}')"
            ".map(x => ({index: x.index, pinned: x.pinned, group: x.groupId,"
            " window: x.windowId}))[0])",
        ),
        dict[str, PlainTree],
    )


def test_layout_changes_apply_as_approved_and_reject_stale_targets(
    chrome_profile: Callable[..., ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = _form_site(site)
    first, second = f"{page.origin}/second?a", f"{page.origin}/second?b"
    profile.tab(first)
    profile.tab(second)
    session = sessions(profile.connect("A"))
    assert _granted(profile, session, "tabs_query")["outcome"] == "completed"

    def apply(kind: str, url: str, *, allow: bool = True, **fields: PlainTree) -> str:
        row = _row(session, url)
        on_window = kind in ("focus_window", "window_bounds", "window_state")
        target = {"window": row["window"]} if on_window else {"tab": row["ref"]}
        change: dict[str, PlainTree] = {"kind": kind, **target, **fields}
        outcome = _granted(profile, session, "layout", allow=allow, changes=[change])
        return str(outcome["outcome"])

    assert apply("pin", first, allow=False) == "denied"
    assert _tab_layout(profile, first)["pinned"] is False
    assert apply("pin", first) == "completed"
    assert apply("unpin", first) == "completed"
    assert _tab_layout(profile, first)["pinned"] is False
    assert apply("move_tab", second, index=0) == "completed"
    assert _tab_layout(profile, second)["index"] == 0
    assert apply("group", first, title="Work") == "completed"
    assert _tab_layout(profile, first)["group"] != -1
    assert _tab_layout(profile, first)["pinned"] is False
    assert apply("update_group", first, collapsed=True) == "completed"
    assert apply("ungroup", first) == "completed"
    assert _tab_layout(profile, first)["group"] == -1
    window_before = _tab_layout(profile, second)["window"]
    assert apply("new_window", second) == "completed"
    assert _tab_layout(profile, second)["window"] != window_before
    assert apply("window_state", second, state="maximized") == "completed"
    assert apply("window_state", second, state="normal") == "completed"
    bounded = apply("window_bounds", second, left=10, top=10, width=640, height=480)
    assert bounded == "completed"
    assert apply("focus_window", second) == "completed"
    pin = {"kind": "pin", "tab": _row(session, first)["ref"]}
    request = from_plain(_flow(session, "layout", changes=[pin])["request"], int)
    moved = f"{page.origin}/second?moved"
    user = profile.attach(first)
    profile.evaluate(user, f"location.href = '{moved}'; 1")
    profile.wait(lambda: "/second?moved" in page.paths())
    profile.click(f"allow-request:{request}")
    assert _settled(session, request)["outcome"] == "denied"
    assert _tab_layout(profile, moved)["pinned"] is False
    assert apply("close_tab", moved) == "completed"
    count = (
        f"chrome.tabs.query({{}}).then(t => t.filter(x => x.url === '{moved}').length)"
    )
    assert profile.in_extension(count) == 0
    audit = from_plain(profile.status()["audit"], list[dict[str, PlainTree]])
    assert [a["change"] for a in audit][:3] == [
        "close_tab",
        "focus_window",
        "window_bounds",
    ]


def test_a_preview_shows_only_the_selected_visible_tab_until_it_changes(
    chrome_profile: Callable[..., ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = _form_site(site)
    first, second = f"{page.origin}/second?a", f"{page.origin}/second?b"
    profile.tab(first)
    profile.tab(second)
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    picked = profile.message({"cmd": "picker", "query": "second"})["picker"]
    assert len(from_plain(picked, list[dict[str, PlainTree]])) == 2
    shown, hidden = _tab_id_at(profile, first), _tab_id_at(profile, second)
    profile.in_extension(f"chrome.tabs.update({shown}, {{active: true}}).then(() => 1)")
    seen = from_plain(
        profile.message({"cmd": "preview", "tab": shown})["preview"],
        dict[str, PlainTree],
    )
    assert seen["available"] is True
    assert str(seen["image"]).startswith("data:image/png")
    unseen = profile.message({"cmd": "preview", "tab": hidden})["preview"]
    assert unseen == {"tab": hidden, "available": False}
    profile.message({"cmd": "preview", "tab": shown})
    assert profile.status()["previewing"] == {"tab": shown}
    user = profile.attach(first)
    profile.evaluate(user, f"location.href = '{page.origin}/second?moved'; 1")
    profile.wait(lambda: profile.status()["previewing"] is None)
    assert browser.browser("tabs", session=session).tabs == ()


def test_the_cursor_follows_a_drag_and_leaves_with_the_connection(
    chrome_profile: Callable[..., ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = site()
    page.pages["/"] = (200, dict[str, str](), _CONTROLS)
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    _flow(session, "viewport", tab=tab, width=400, height=300)
    located = _flow(session, "locate", tab=tab, locator={"css": "#slider"})["matches"]
    box = from_plain(located, list[_Located])[0]["rect"]
    browser.browser("drag", tab_id=tab, selector="#slider", dx=60, session=session)
    cursor = (
        "() => { const c = document.querySelector('wesearch-cursor');"
        " return c ? [Number(c.dataset.x), Number(c.dataset.y)] : null; }"
    )
    profile.wait(lambda: _evaluated(session, tab, cursor) is not None)
    x, y = from_plain(_evaluated(session, tab, cursor), list[int])
    assert abs(x - (box["x"] + box["width"] / 2 + 60)) <= 1
    assert abs(y - (box["y"] + box["height"] / 2)) <= 1
    user = profile.attach(f"{page.origin}/")
    profile.evaluate(
        profile.popup(),
        "document.getElementById('disconnect').click(); 1",
    )
    gone = "document.querySelector('wesearch-cursor') === null"
    profile.wait(lambda: profile.evaluate(user, gone) is True)
    profile.wait(lambda: profile.evaluate(user, "innerWidth") != 400)
    # The test's own DevTools session holds the page now, so ask the extension.
    assert profile.status()["sessions"] == []


def test_allow_all_skips_site_prompts_but_not_private_destination_checks(
    chrome_profile: Callable[..., ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page, other, denied, private = site(), site(), site(), site("127.0.0.2")
    page.pages["/hop"] = (302, {"location": f"{other.origin}/"}, b"")
    page.pages["/private"] = (302, {"location": f"{private.origin}/"}, b"")
    other.pages["/"] = (
        200,
        dict[str, str](),
        f'<iframe src="{private.origin}/frame"></iframe>'.encode(),
    )
    session = sessions(profile.connect("A"))
    with pytest.raises(browser.BrowserError, match="awaits approval"):
        _opened(session, f"{denied.origin}/")
    profile.click(f"deny:{denied.origin}")
    assert profile.status()["allow_all"] is False
    with pytest.raises(browser.BrowserError, match="awaits approval"):
        _opened(session, f"{page.origin}/hop")
    profile.evaluate(
        profile.popup(),
        "document.getElementById('allow-all').click(); true",
    )
    profile.wait(lambda: profile.status()["allow_all"] is True)
    assert profile.status()["approvals"] == []
    with pytest.raises(browser.BrowserError, match="was denied"):
        _opened(session, f"{denied.origin}/")
    assert denied.paths() == []
    result = _opened(session, f"{page.origin}/hop")
    assert result.tab is not None
    assert result.tab.url == f"{other.origin}/"
    with pytest.raises((browser.BrowserError, FetchError), match=r"denied|private"):
        _opened(session, f"{page.origin}/private")
    assert private.paths() == []
    profile.restart()
    assert profile.status()["allow_all"] is True
    profile_id = str(profile.status()["profile"])
    profile.wait(lambda: any(p.profile == profile_id for p in bridge.paired_profiles()))
    live = sessions(profile_id)
    tab = _tab_id(_opened(live, f"{other.origin}/"))
    profile.evaluate(
        profile.popup(),
        "document.getElementById('allow-all').click(); true",
    )
    profile.wait(lambda: profile.status()["allow_all"] is False)
    profile.wait(lambda: not browser.browser("tabs", session=live).tabs)
    with pytest.raises(browser.BrowserError, match="not one this session controls"):
        browser.browser("inspect", tab_id=tab, session=live)
    with pytest.raises(browser.BrowserError, match="awaits approval"):
        _opened(live, f"{other.origin}/")


def test_a_site_policy_that_cannot_install_fails_closed(
    chrome_profile: Callable[..., ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = site()
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    # Chrome takes at most 1000 regex rules; one more site cannot be enforced.
    flood = (
        "(async () => { for (let i = 0; i < 1000; i++) await chrome.runtime.sendMessage("
        "{cmd: 'approve-origin', origin: `http://h${i}.test`}); return 1; })()"
    )
    profile.in_extension(flood)
    before = profile.tab_count()
    with pytest.raises(browser.BrowserError, match=r"(?i)regex|rule"):
        browser.browser("open", url=f"{page.origin}/", session=session)
    assert page.paths() == []
    assert profile.tab_count() == before


def _worker(profile: ChromeProfile) -> str:
    targets = from_plain(
        profile.send("Target.getTargets")["targetInfos"],
        list[dict[str, PlainTree]],
    )
    return next(
        str(t["targetId"])
        for t in targets
        if t["type"] == "service_worker" and profile.extension_id in str(t["url"])
    )


def test_a_worker_restart_revokes_sessions_and_replays_nothing(
    chrome_profile: Callable[..., ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = site()
    page.pages["/"] = (200, dict[str, str](), _CONTROLS)
    profile_id = profile.connect("A")
    session = sessions(profile_id)
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    profile.send("Target.closeTarget", {"targetId": _worker(profile)})
    with pytest.raises(browser.BrowserError, match=r"disconnected|lost"):
        browser.browser("click", tab_id=tab, selector="#go", session=session)
    profile.wait(lambda: profile.status().get("status") == "connected")
    profile.wait(lambda: any(p.profile == profile_id for p in bridge.paired_profiles()))
    with pytest.raises(browser.BrowserError, match="not one this session controls"):
        browser.browser("click", tab_id=tab, selector="#go", session=session)
    assert profile.attached() == []
    user = profile.attach(f"{page.origin}/")
    assert (
        profile.evaluate(user, "document.getElementById('out').textContent") == "idle"
    )
    assert browser.browser("tabs", session=sessions(profile_id)).tabs == ()


def test_a_chrome_restart_keeps_the_profile_but_no_session(
    chrome_profile: Callable[..., ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = site()
    profile_id = profile.connect("A")
    session = sessions(profile_id)
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    profile.restart()
    with pytest.raises(browser.BrowserError, match=r"disconnected|lost"):
        browser.browser("inspect", tab_id=tab, session=session)
    profile.wait(lambda: any(p.profile == profile_id for p in bridge.paired_profiles()))
    assert profile.status()["profile"] == profile_id
    with pytest.raises(browser.BrowserError, match="not one this session controls"):
        browser.browser("inspect", tab_id=tab, session=session)
    assert browser.browser("tabs", session=sessions(profile_id)).tabs == ()
    assert profile.attached() == []


def test_a_shared_tab_is_reached_only_after_the_user_shares_it(
    chrome_profile: Callable[[str], ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = _form_site(site)
    profile.tab(f"{page.origin}/second")
    profile_id = profile.connect("A")
    session, other = sessions(profile_id), sessions(profile_id)
    profile.allow(session, page.origin)
    _opened(other, f"{page.origin}/")
    assert browser.browser("tabs", session=session).tabs == ()
    picked = from_plain(
        profile.message({"cmd": "picker", "query": "Second"})["picker"],
        list[dict[str, PlainTree]],
    )
    (candidate,) = picked
    assert candidate["approved"] is True
    receiving = next(
        s["id"]
        for s in from_plain(profile.status()["sessions"], list[dict[str, PlainTree]])
        if s["tabs"] == 0
    )
    profile.message({"cmd": "share", "tab": candidate["id"], "session": receiving})
    (shared,) = browser.browser("tabs", session=session).tabs
    assert (
        "second"
        in browser.browser("inspect", tab_id=shared.tab_id, session=session).text
    )
    assert len(browser.browser("tabs", session=other).tabs) == 1
    with pytest.raises(browser.BrowserError, match="created"):
        browser.browser("close", tab_id=shared.tab_id, session=session)
    assert (
        _flow(session, "release", tab=shared.tab_id)["url"] == f"{page.origin}/second"
    )
    assert browser.browser("tabs", session=session).tabs == ()
    assert profile.attached() == [f"{page.origin}/"]
    blank = _tab_id_at(profile, f"{page.origin}/")
    refused = profile.message({"cmd": "share", "tab": blank, "session": receiving})
    assert "already controls" in str(refused.get("error"))


def test_private_windows_are_seen_but_never_offered_or_reached(
    chrome_profile: Callable[..., ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a", incognito=True)
    page = _form_site(site)
    private = f"{page.origin}/second?private"
    profile.tab(f"{page.origin}/second?normal")
    assert profile.in_extension("chrome.extension.isAllowedIncognitoAccess()") is True
    profile.in_extension(
        f"chrome.windows.create({{incognito: true, url: '{private}'}}).then(() => 1)",
    )
    profile.wait(lambda: "/second?private" in page.paths())
    seen = (
        "chrome.windows.getAll({populate: true}).then(ws => ws.filter(w => w.incognito)"
        ".flatMap(w => w.tabs.map(t => t.url)))"
    )
    profile.wait(lambda: profile.in_extension(seen) == [private])
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    picked = profile.message({"cmd": "picker", "query": "second"})["picker"]
    urls = [
        str(t["origin"]) + str(t["title"])
        for t in from_plain(picked, list[dict[str, PlainTree]])
    ]
    assert len(urls) == 1
    hidden = from_plain(
        profile.in_extension(
            "chrome.tabs.query({}).then(t => t.filter(x => x.incognito)[0].id)",
        ),
        int,
    )
    refused = profile.message({"cmd": "share", "tab": hidden, "session": "any"})
    assert "no longer connected" in str(refused.get("error"))
    receiving = from_plain(profile.status()["sessions"], list[dict[str, PlainTree]])[0][
        "id"
    ]
    refused = profile.message({"cmd": "share", "tab": hidden, "session": receiving})
    assert "private tab cannot be shared" in str(refused.get("error"))
    assert profile.message({"cmd": "preview", "tab": hidden})["preview"] == {
        "tab": hidden,
        "available": False,
    }
    assert _granted(profile, session, "tabs_query")["outcome"] == "completed"
    listed = from_plain(
        _flow(session, "tabs_query")["tabs"],
        list[dict[str, PlainTree]],
    )
    assert private not in [row["url"] for row in listed]
    assert f"{page.origin}/second?normal" in [row["url"] for row in listed]
    opened = _opened(session, f"{page.origin}/")
    owned = profile.in_extension(
        f"chrome.tabs.query({{url: '{page.origin}/'}}).then(t => t.map(x => x.incognito))",
    )
    assert owned == [False]
    assert opened.tab is not None


_RACE = b"""<title>Race</title>
<button id="make" onclick="const q = new window.URLSearchParams(location.search);
  document.title = 'clicked'; setTimeout(() => { const a = document.createElement('a');
  a.href = window.URL.createObjectURL(new Blob([q.get('who')]));
  a.download = 'made.txt'; document.body.append(a); a.click(); }, Number(q.get('ms')));">
Make</button>"""


def test_only_the_agents_download_is_claimed_when_the_user_downloads_too(
    chrome_profile: Callable[..., ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = site()
    page.pages["/"] = (200, dict[str, str](), _RACE)
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    agent = f"{page.origin}/?who=agent&ms=1500"
    tab = _tab_id(_opened(session, agent))
    user = profile.page(f"{page.origin}/?who=user&ms=0")
    button = "document.getElementById('make') !== null"
    profile.wait(lambda: profile.evaluate(user, button) is True)
    request = from_plain(
        _flow(session, "download", tab=tab, locator={"css": "#make"})["request"],
        int,
    )
    profile.click(f"allow-request:{request}")
    clicked = f"chrome.tabs.query({{}}).then(t => t.some(x => x.url === '{agent}' && x.title === 'clicked'))"
    profile.wait(lambda: profile.in_extension(clicked) is True)
    # The agent's download is waiting to begin; the user's begins first.
    profile.evaluate(user, "document.getElementById('make').click(); 1")
    claimed = _settled(session, request)
    assert claimed["outcome"] == "completed"
    artifact = from_plain(claimed["artifact"], _Artifact)
    assert Path(artifact["path"]).read_bytes() == b"agent"
    profile.wait((profile.downloads / "made.txt").exists)
    assert (profile.downloads / "made.txt").read_bytes() == b"user"
    # The user's download began first, inside the agent's approval window.
    begun = (
        "chrome.downloads.search({orderBy: ['startTime']})"
        ".then(d => d.map(x => x.filename))"
    )
    first, second = from_plain(profile.in_extension(begun), list[str])
    assert first == str(profile.downloads / "made.txt")
    assert "/wesearch/" in second


def test_page_download_declines_an_unrelated_url_before_claiming_the_match(
    chrome_profile: Callable[..., ChromeProfile],
    site: Callable[..., Site],
    sessions: Callable[..., FetchSession],
) -> None:
    profile = chrome_profile("a")
    page = site()
    page.pages["/"] = (200, dict[str, str](), _MAKER)
    session = sessions(profile.connect("A"))
    profile.allow(session, page.origin)
    tab = _tab_id(_opened(session, f"{page.origin}/"))
    worker = str(
        profile.send(
            "Target.attachToTarget",
            {"targetId": _worker(profile), "flatten": True},
        )["sessionId"],
    )
    # Deliver the mismatched filename notification before the matching one
    # without relying on relative Chrome event timings.
    assert (
        profile.evaluate(
            worker,
            """(() => {
          const event = chrome.downloads.onDeterminingFilename;
          const add = event.addListener.bind(event);
          const remove = event.removeListener.bind(event);
          const wrapped = new Map();
          event.addListener = listener => {
            const dispatch = (item, suggest) => listener(
              {...item, url: 'blob:unrelated'},
              received => {
                globalThis.unrelatedDownloadClaimed = received !== undefined;
                listener(item, suggest);
              },
            );
            wrapped.set(listener, dispatch);
            add(dispatch);
          };
          event.removeListener = listener => remove(wrapped.get(listener));
          return true;
        })()""",
        )
        is True
    )
    result = _granted(profile, session, "download", tab=tab, locator={"css": "#make"})
    assert profile.evaluate(worker, "globalThis.unrelatedDownloadClaimed") is False
    assert result["outcome"] == "completed"
    artifact = from_plain(result["artifact"], _Artifact)
    assert Path(artifact["path"]).read_bytes() == b"made by page"


def _slow(headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
    del headers
    time.sleep(5)  # house-ignore[sleep] -- The page that outlives its caller.
    return 200, {}, b"<p>late</p>"


def _first_pixel(png: bytes) -> tuple[int, int, int]:
    """Return the top-left pixel of an 8-bit RGB(A) PNG."""
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    chunks: dict[bytes, bytes] = {}
    data = b""
    offset = 8
    while offset < len(png):
        (size,) = struct.unpack(">I", png[offset : offset + 4])
        kind = png[offset + 4 : offset + 8]
        body = png[offset + 8 : offset + 8 + size]
        if kind == b"IDAT":
            data += body
        else:
            chunks[kind] = body
        offset += 12 + size
    _, _, depth, color = struct.unpack(">IIBB", chunks[b"IHDR"][:10])
    assert depth == 8
    assert color in (2, 6)
    raw = zlib.decompress(data)
    # Row 0's filter byte, then its first pixel, which every filter leaves as is:
    # each predicts it from neighbors that are all zero.
    red, green, blue = raw[1:4]
    return red, green, blue


if __name__ == "__main__":
    from wesearch.lib.testing.runner import test_main

    test_main(__file__)
