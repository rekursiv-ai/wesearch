"""Persistent browser actions against an isolated driver boundary."""

from __future__ import annotations

from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, NotRequired, TypedDict, cast
from unittest.mock import AsyncMock

import asyncio
import base64
import itertools
import re
import shutil

from treekle import PlainTree, from_plain
from zendriver.cdp import page, target
from zendriver.cdp.input_ import DragData, DragIntercepted
from zendriver.cdp.page import DomContentEventFired
from zendriver.core.keys import KeyEvents, SpecialKeys

import pytest

from wesearch import browser as api
from wesearch.chrome import extension
from wesearch.chrome.extension import ExtensionError
from wesearch.fetch.transport import zendriver
from wesearch.fetch.types import FetchSession
from wesearch.types.errors import CooldownError, FetchError


if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        Awaitable,
        Callable,
        Coroutine,
        Generator,
    )
    from pathlib import Path

_DRAG_DATA = DragData(items=[], drag_operations_mask=1)

_TAB_REQUIRED = "tab_id is required only for actions on an existing tab."
_URL_REQUIRED = "url is required only for open/navigate."
_SELECTOR_REQUIRED = "selector is required for click/fill/press/drag."
_SELECTOR_ACCEPTED = (
    "selector is accepted only for click/fill/press/drag/inspect/scroll."
)
_ONLY_DRAG = "to_selector, dx or dy is required only for drag."
_ONLY_MODE = "mode and restart are accepted only for mode."
_ONLY_SEARCH = "pattern is accepted only for inspect/scroll."
_BOUNDS = "max_chars and timeout_sec must be positive and finite."


class _Element:
    def __init__(self) -> None:
        self.node_name = "INPUT"
        self.attrs: dict[str, str] = {"type": "email"}
        self.keys: list[SpecialKeys | list[KeyEvents.Payload]] = []
        self.scripts: list[str] = []
        self.scrolled = 0
        self.center: tuple[float, float] | None = (40.0, 12.5)

    async def click(self) -> None:
        raise AssertionError("Element.click dispatches an untrusted script click.")

    async def scroll_into_view(self) -> None:
        self.scrolled += 1

    async def get_position(self) -> SimpleNamespace | None:
        return None if self.center is None else SimpleNamespace(center=self.center)

    async def apply(self, script: str) -> None:
        self.scripts.append(script)

    async def send_keys(self, key: SpecialKeys | list[KeyEvents.Payload]) -> None:
        self.keys.append(key)


class _Tab:
    def __init__(self, tab_id: str, url: str) -> None:
        self.target_id = tab_id
        self.title = "Signup"
        self.url = url
        self.live_url = url
        self.closed = False
        self.element = _Element()
        self.matches = 1
        self.ready = True
        self.ready_state = "interactive"
        self.ready_handlers: list[Callable[..., object]] = []
        self.image = base64.b64encode(b"png-image").decode()
        self.commands: list[dict[str, object]] = []
        self.clicks: list[tuple[float, float]] = []
        self.slot = _Element()
        self.slot.center = (240.0, 37.5)
        self.slot_matches = 1
        self.pointer: list[tuple[str, float, float]] = []
        self.intercepts: list[object] = []
        self.draggable = False
        self.drag_handlers: list[Callable[..., Awaitable[None]]] = []
        self.scrolls = 0
        self.screencast: list[str] = []
        self.matched: list[str] = ["first post\nline two", "second post"]
        self.navigation_error = ""
        self.snapshot: dict[str, object] = {
            "title": "Signup",
            "text": "Signup form",
            "elements": [
                {
                    "selector": "#email",
                    "tag": "input",
                    "role": "textbox",
                    "label": "Email",
                    "kind": "email",
                },
            ],
        }

    async def mouse_click(self, x: float, y: float) -> None:
        self.clicks.append((x, y))

    async def mouse_move(self, x: float, y: float, *, steps: int) -> None:
        assert steps == 1
        self.pointer.append(("move", x, y))

    async def mouse_down(self, x: float, y: float) -> None:
        self.pointer.append(("down", x, y))

    async def mouse_up(self, x: float, y: float) -> None:
        self.screencast.append("drag")
        self.pointer.append(("up", x, y))

    async def evaluate(self, expression: str, *, await_promise: bool = False) -> object:
        if expression == "document.readyState":
            return self.ready_state if self.ready else "loading"
        if "window.scrollBy" in expression:
            assert await_promise
            self.scrolls += 1
            return None
        if expression == api._matches_script("article"):
            return {"title": self.title, "texts": self.matched, "valid": True}
        if expression == api._matches_script("[broken"):
            return {"title": self.title, "texts": list[str](), "valid": False}
        assert "querySelectorAll('input:not([type=hidden])" in expression
        return self.snapshot

    def add_handler(self, event_type: object, handler: Callable[..., object]) -> None:
        if event_type is DragIntercepted:
            self.drag_handlers.append(cast("Callable[..., Awaitable[None]]", handler))
            return
        assert event_type is DomContentEventFired
        self.ready_handlers.append(handler)

    def remove_handlers(
        self,
        event_type: object,
        handler: Callable[..., object],
    ) -> None:
        if event_type is DragIntercepted:
            self.drag_handlers.remove(cast("Callable[..., Awaitable[None]]", handler))
            return
        assert event_type is DomContentEventFired
        self.ready_handlers.remove(handler)

    async def _input(self, payload: dict[str, object]) -> None:
        """Record pointer input as Chrome takes it; intercept a native drag."""
        params = from_plain(payload["params"], dict[str, object])
        if payload["method"] == "Input.setInterceptDrags":
            self.intercepts.append(params["enabled"])
            return
        x, y = from_plain(params["x"], float), from_plain(params["y"], float)
        if payload["method"] == "Input.dispatchDragEvent":
            assert params["data"] == _DRAG_DATA.to_json()
            self.pointer.append((from_plain(params["type"], str), x, y))
            return
        # Chrome starts a native drag only for a move naming its held button.
        assert params == {
            "type": "mouseMoved",
            "x": x,
            "y": y,
            "button": "left",
            "buttons": 1,
        }
        self.pointer.append(("hold", x, y))
        if self.draggable and self.intercepts[-1]:
            self.draggable = False
            for handler in self.drag_handlers:
                await handler(DragIntercepted(data=_DRAG_DATA))

    async def query_selector_all(self, selector: str) -> list[_Element]:
        if selector == "#slot":
            return [self.slot] * self.slot_matches
        assert selector == "#email"
        return [self.element] * self.matches

    async def send(
        self,
        command: Generator[dict[str, object], object, object],
    ) -> tuple[int, list[page.NavigationEntry]] | None:
        payload = next(command)
        if payload["method"] in ("Page.startScreencast", "Page.stopScreencast"):
            self.screencast.append(str(payload["method"]))
            return None
        if str(payload["method"]).startswith("Input.") and payload["method"] != (
            "Input.insertText"
        ):
            await self._input(payload)
            return None
        if payload["method"] != "Page.getNavigationHistory":
            self.commands.append(payload)
            return None
        return 0, [
            page.NavigationEntry(
                id_=0,
                url=self.url,
                user_typed_url=self.url,
                title="",
                transition_type=page.TransitionType.TYPED,
            ),
        ]

    async def screenshot_b64(self, *, format: str) -> str:
        assert format == "png"
        self.screencast.append("screenshot")
        return self.image

    async def close(self) -> None:
        self.closed = True


class _Connection:
    """Answers ``Target.getTargets`` with what Chrome holds for each tab."""

    def __init__(self, browser: _Browser) -> None:
        self._browser = browser
        self.created: list[dict[str, object]] = []

    async def send(
        self,
        command: Generator[dict[str, object], object, object],
    ) -> list[target.TargetInfo] | target.TargetID:
        payload = next(command)
        if payload["method"] == "Target.createTarget":
            params = from_plain(payload["params"], dict[str, object])
            self.created.append(params)
            tab = await self._browser.get(from_plain(params["url"], str), new_tab=True)
            return target.TargetID(tab.target_id)
        assert payload["method"] == "Target.getTargets"
        return [
            target.TargetInfo(
                target_id=target.TargetID(tab.target_id),
                type_="page",
                title=tab.title,
                url=tab.live_url,
                attached=True,
                can_access_opener=False,
            )
            for tab in self._browser.tabs
            if not tab.closed
        ]


class _Browser:
    def __init__(self) -> None:
        self.tabs: list[_Tab] = [_Tab("existing", "https://example.com/account")]
        self.opened: list[str] = []
        self.navigation_error = ""
        self.connection: _Connection | None = _Connection(self)

    async def get(self, url: str, *, new_tab: bool) -> _Tab:
        assert new_tab
        self.opened.append(url)
        tab = _Tab(f"tab-{len(self.tabs)}", url)
        tab.navigation_error = self.navigation_error
        self.tabs.append(tab)
        return tab

    async def update_targets(self) -> None:
        self.tabs = [tab for tab in self.tabs if not tab.closed]


class _Pool:
    def __init__(self) -> None:
        self.chrome = _Browser()
        self.targets_lock = asyncio.Lock()
        self.locks: dict[str, asyncio.Lock] = {}
        self.attached: list[tuple[Path, bool]] = []
        self.guard_calls: list[dict[str, object]] = []
        self.run_timeouts: list[float] = []
        self.check_inner_timeout = False
        self.failure: Exception | None = None
        self.mode_calls: list[tuple[Path, bool | None, bool]] = []
        self.headless = True
        self.live_tabs: set[str] = set()
        self.sweeps: list[str] = []

    async def freeze_unseen(self, browser: _Browser, *, busy: str) -> None:
        assert browser is self.chrome
        assert self.locks[busy].locked(), "Swept outside the acting tab's lock."
        self.sweeps.append(busy)

    async def mode(
        self,
        profile_dir: Path,
        *,
        headless: bool | None,
        restart: bool,
    ) -> tuple[bool, bool]:
        self.mode_calls.append((profile_dir, headless, restart))
        changed = headless is not None and headless != self.headless
        if changed and not restart:
            raise zendriver.BrowserUnavailableError(
                "Changing mode requires restart=True.",
            )
        if headless is not None:
            self.headless = headless
        return self.headless, changed

    def run[T](self, coro: Coroutine[object, object, T], *, timeout_sec: float) -> T:
        assert timeout_sec > 0
        self.run_timeouts.append(timeout_sec)
        if self.failure is not None:
            coro.close()
            raise self.failure
        if self.check_inner_timeout:

            async def bounded() -> T:
                async with asyncio.timeout(0.5) as outer:
                    try:
                        return await coro
                    finally:
                        assert not outer.expired(), (
                            "Action did not enforce its own deadline"
                        )

            return asyncio.run(bounded())
        return asyncio.run(coro)

    async def browser(self, profile_dir: Path, *, headless: bool) -> _Browser:
        self.attached.append((profile_dir, headless))
        return self.chrome

    def tab_lock(self, tab_id: str) -> asyncio.Lock:
        assert any(tab.target_id == tab_id for tab in self.chrome.tabs)
        return self.locks.setdefault(tab_id, asyncio.Lock())

    @asynccontextmanager
    async def guard(self, tab: _Tab, **kwargs: object) -> AsyncGenerator[_Guard]:
        deadline = kwargs["deadline"]
        assert isinstance(deadline, float)
        assert deadline > asyncio.get_running_loop().time()
        self.guard_calls.append({"target": tab.target_id, **kwargs})
        yield _Guard(tab)


class _Guard:
    """Stands in for the request guard on one tab."""

    def __init__(self, tab: _Tab) -> None:
        self._tab = tab

    async def navigate(self, url: str) -> None:
        if self._tab.navigation_error:
            raise FetchError(url, 0, {}, self._tab.navigation_error.encode())
        self._tab.url = url
        self._tab.live_url = url

    async def page_url(self) -> str:
        return self._tab.url

    async def drain(self) -> None:
        pass


@pytest.fixture
def driver(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[_Pool, FetchSession]:
    pool = _Pool()
    session = FetchSession(profile_dir=tmp_path / "profile", headless=False)

    def get_pool(requested: FetchSession) -> _Pool:
        assert requested is session
        return pool

    monkeypatch.setattr(zendriver, "get_browser_pool", get_pool, raising=False)
    monkeypatch.setattr(zendriver, "guard_requests", pool.guard, raising=False)
    monkeypatch.setattr(api, "pinned_host", _public_host, raising=False)
    monkeypatch.setattr(api, "egress_ip", _unknown_egress, raising=False)
    return pool, session


def _whole(message: str) -> str:
    """Return a pattern matching exactly ``message``; a substring passes a mangled one."""
    return f"^{re.escape(message)}$"


def _unknown_egress(session: FetchSession) -> str:
    del session
    return ""


def _public_host(url: str, *, allow_private_hosts: bool) -> str:
    assert allow_private_hosts is False
    if not url.startswith("https://example.com/"):
        raise ValueError("not a public URL")
    return "example.com"


@pytest.mark.parametrize("mode", ["headed", "headless"])
def test_mode_reports_actual_state_and_explicitly_switches(
    driver: tuple[_Pool, FetchSession],
    mode: api.BrowserMode,
) -> None:
    pool, session = driver
    assert api.browser("mode", session=session).mode == "headless"
    switched = api.browser("mode", mode=mode, restart=True, session=session)
    assert switched.mode == mode
    assert switched.restarted is (mode == "headed")
    assert api.browser("mode", session=session).mode == mode
    assert pool.mode_calls == [
        (session.profile_dir, None, False),
        (session.profile_dir, mode == "headless", True),
        (session.profile_dir, None, False),
    ]
    assert not pool.attached
    assert not pool.guard_calls


def test_mode_refuses_restart_without_explicit_consent(
    driver: tuple[_Pool, FetchSession],
) -> None:
    pool, session = driver
    with pytest.raises(api.BrowserError, match="restart=True"):
        api.browser("mode", mode="headed", session=session)
    assert pool.headless


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"action": "tabs", "mode": "headed"}, _ONLY_MODE),
        ({"action": "tabs", "restart": True}, _ONLY_MODE),
        ({"action": "mode", "restart": True}, "restart requires an explicit mode."),
        ({"action": "mode", "tab_id": "existing"}, _TAB_REQUIRED),
    ],
)
def test_mode_arguments_are_action_specific(
    driver: tuple[_Pool, FetchSession],
    arguments: dict[str, object],
    message: str,
) -> None:
    pool, session = driver
    args = from_plain(arguments, _ModeArguments)
    with pytest.raises(ValueError, match=_whole(message)):
        api.browser(
            args["action"],
            tab_id=args.get("tab_id", ""),
            mode=args.get("mode"),
            restart=args.get("restart", False),
            session=session,
        )
    assert not pool.mode_calls
    assert not pool.attached


class _ModeArguments(TypedDict):
    action: api.BrowserAction
    tab_id: NotRequired[str]
    mode: NotRequired[api.BrowserMode]
    restart: NotRequired[bool]


def test_tabs_open_and_inspect_keep_the_existing_browser_and_user_tab(
    driver: tuple[_Pool, FetchSession],
) -> None:
    pool, session = driver
    initial = api.browser("tabs", session=session)
    assert [tab.tab_id for tab in initial.tabs] == ["existing"]
    opened = api.browser("open", url="https://example.com/signup", session=session)
    assert opened.tab is not None
    assert opened.tab.tab_id == "tab-1"
    assert opened.tab.title == "Signup"
    assert not any(tab.closed for tab in pool.chrome.tabs)
    inspected = api.browser("inspect", tab_id=opened.tab.tab_id, session=session)
    assert inspected.tab == opened.tab
    assert inspected.text == "Signup form"
    assert inspected.elements[0].selector == "#email"
    assert all(
        path == session.profile_dir and headless is False
        for path, headless in pool.attached
    )


def test_tabs_report_where_chrome_says_each_tab_is(
    driver: tuple[_Pool, FetchSession],
) -> None:
    """Measured live: ``tabs`` named a navigated tab by its previous URL."""
    pool, session = driver
    pool.chrome.tabs[0].live_url = "https://example.com/moved"
    listed = api.browser("tabs", session=session)
    assert [tab.url for tab in listed.tabs] == ["https://example.com/moved"]
    closed = api.browser("close", tab_id="existing", session=session)
    assert closed.tab is not None
    assert closed.tab.url == "https://example.com/moved"


def test_a_browser_without_devtools_cannot_list_tabs(
    driver: tuple[_Pool, FetchSession],
) -> None:
    pool, session = driver
    pool.chrome.connection = None
    with pytest.raises(
        api.BrowserError,
        match=r"^The browser has no DevTools connection\.$",
    ):
        api.browser("tabs", session=session)


def test_navigate_and_close_affect_only_the_named_tab(
    driver: tuple[_Pool, FetchSession],
) -> None:
    pool, session = driver
    result = api.browser(
        "navigate",
        tab_id="existing",
        url="https://example.com/next",
        session=session,
    )
    assert result.tab is not None
    assert result.tab.url == "https://example.com/next"
    assert pool.guard_calls[-1]["initial_url"] == "https://example.com/next"
    opened = api.browser("open", url="https://example.com/signup", session=session)
    assert opened.tab is not None
    closed = api.browser("close", tab_id=opened.tab.tab_id, session=session)
    assert closed.tab == opened.tab
    assert pool.chrome.tabs[1].closed
    assert not pool.chrome.tabs[0].closed


@pytest.mark.parametrize(
    "kind",
    ["", "text", "search", "tel", "url", "email", "password", "number", "textarea"],
)
def test_fill_uses_native_text_input_not_interpolated_javascript(
    driver: tuple[_Pool, FetchSession],
    kind: str,
) -> None:
    """Fill selects the field's text itself: a select-all shortcut is per-OS.

    Meta+A selects nothing under Chrome on Linux, nor Ctrl+A on macOS, so the
    typed text was appended to the old value there.
    """
    pool, session = driver
    element = pool.chrome.tabs[0].element
    element.node_name = "TEXTAREA" if kind == "textarea" else "INPUT"
    element.attrs = {} if kind == "textarea" else {"type": kind}
    payload = "quote'\";window.hacked=true;\\"
    api.browser(
        "fill",
        tab_id="existing",
        selector="#email",
        text=payload,
        session=session,
    )
    tab = pool.chrome.tabs[0]
    assert tab.commands[-1] == {
        "method": "Input.insertText",
        "params": {"text": payload},
    }
    assert element.scripts == ["(el) => el.select()"]
    assert element.keys == [SpecialKeys.BACKSPACE]
    api.browser("fill", tab_id="existing", selector="#email", text="", session=session)
    assert tab.commands[-1] == {"method": "Input.insertText", "params": {"text": ""}}


def test_click_is_real_input_at_the_controls_center(
    driver: tuple[_Pool, FetchSession],
) -> None:
    """A script ``el.click()`` arrives with ``isTrusted`` false, which pages check."""
    pool, session = driver
    api.browser("click", tab_id="existing", selector="#email", session=session)
    tab = pool.chrome.tabs[0]
    assert tab.element.scrolled == 1
    assert tab.clicks == [(40.0, 12.5)]


def test_click_refuses_a_control_with_no_box(
    driver: tuple[_Pool, FetchSession],
) -> None:
    pool, session = driver
    pool.chrome.tabs[0].element.center = None
    with pytest.raises(api.BrowserError) as caught:
        api.browser("click", tab_id="existing", selector="#email", session=session)
    assert str(caught.value) == "Browser click target is not rendered; inspect again."
    assert not pool.chrome.tabs[0].clicks


def test_drag_presses_moves_and_releases_as_real_input(
    driver: tuple[_Pool, FetchSession],
) -> None:
    """A slider CAPTCHA reads trusted pointer events along a path, not a jump."""
    pool, session = driver
    api.browser(
        "drag",
        tab_id="existing",
        selector="#email",
        to_selector="#slot",
        session=session,
    )
    tab = pool.chrome.tabs[0]
    assert tab.element.scrolled == 1
    path = [(40.0 + 8 * i, 12.5 + i) for i in range(1, 26)]
    assert tab.pointer == [
        ("move", 40.0, 12.5),
        ("down", 40.0, 12.5),
        *(("hold", x, y) for x, y in path),
        ("up", 240.0, 37.5),
    ]
    assert tab.intercepts == [True, False]
    assert not tab.drag_handlers
    assert not tab.clicks


def test_a_native_drag_is_carried_to_its_drop(
    driver: tuple[_Pool, FetchSession],
) -> None:
    """Measured live: an HTML5 ``draggable`` swapped only once drag events took over.

    Chrome hands a native drag to the intercept and drops every later mouse
    move, so the path continues as drag events and ends in a ``drop``.
    """
    pool, session = driver
    tab = pool.chrome.tabs[0]
    tab.draggable = True
    api.browser(
        "drag",
        tab_id="existing",
        selector="#email",
        to_selector="#slot",
        session=session,
    )
    path = [(40.0 + 8 * i, 12.5 + i) for i in range(2, 26)]
    assert tab.pointer == [
        ("move", 40.0, 12.5),
        ("down", 40.0, 12.5),
        ("hold", 48.0, 13.5),
        ("dragEnter", *path[0]),
        *(("dragOver", x, y) for x, y in path),
        ("drop", 240.0, 37.5),
        ("up", 240.0, 37.5),
    ]
    assert tab.intercepts == [True, False]
    assert not tab.drag_handlers


def test_a_failed_drag_stops_intercepting(
    driver: tuple[_Pool, FetchSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Left on, the intercept would swallow every later native drag in the tab."""
    pool, session = driver
    tab = pool.chrome.tabs[0]

    async def lost(x: float, y: float) -> None:
        del x, y
        raise ConnectionError

    monkeypatch.setattr(tab, "mouse_up", lost)
    with pytest.raises(api.BrowserError, match="drag failed"):
        api.browser("drag", tab_id="existing", selector="#email", dx=5, session=session)
    assert tab.intercepts == [True, False]
    assert not tab.drag_handlers


@pytest.mark.parametrize(
    ("to_selector", "released"),
    [("#slot", (250.0, 35.5)), ("", (50.0, 10.5))],
)
def test_drag_offset_moves_the_release_point(
    driver: tuple[_Pool, FetchSession],
    to_selector: str,
    released: tuple[float, float],
) -> None:
    """With no ``to_selector`` the offset is from the pressed control: a slider."""
    pool, session = driver
    api.browser(
        "drag",
        tab_id="existing",
        selector="#email",
        to_selector=to_selector,
        dx=10,
        dy=-2,
        session=session,
    )
    assert pool.chrome.tabs[0].pointer[-1] == ("up", *released)


@pytest.mark.parametrize("unrendered", ["source", "destination"])
def test_drag_refuses_a_control_with_no_box(
    driver: tuple[_Pool, FetchSession],
    unrendered: str,
) -> None:
    pool, session = driver
    tab = pool.chrome.tabs[0]
    (tab.element if unrendered == "source" else tab.slot).center = None
    with pytest.raises(api.BrowserError) as caught:
        api.browser(
            "drag",
            tab_id="existing",
            selector="#email",
            to_selector="#slot",
            session=session,
        )
    assert str(caught.value) == "Browser drag target is not rendered; inspect again."
    assert not tab.pointer


@pytest.mark.parametrize("matches", [0, 2])
def test_drag_destination_must_match_exactly_one_element(
    driver: tuple[_Pool, FetchSession],
    matches: int,
) -> None:
    pool, session = driver
    tab = pool.chrome.tabs[0]
    tab.slot_matches = matches
    with pytest.raises(api.BrowserError, match="exactly one"):
        api.browser(
            "drag",
            tab_id="existing",
            selector="#email",
            to_selector="#slot",
            session=session,
        )
    assert not tab.pointer


def test_open_marks_the_tab_as_an_agents(driver: tuple[_Pool, FetchSession]) -> None:
    """``webrowser`` unlocks each site loaded in a user's tab, never an agent's."""
    pool, session = driver
    api.browser("open", url="https://example.com/signup", session=session)
    assert pool.chrome.opened == ["about:blank#wesearch-agent"]
    assert pool.chrome.connection is not None
    assert pool.chrome.connection.created == [
        {"url": "about:blank#wesearch-agent", "background": True},
    ]


@pytest.mark.parametrize("action", ["open", "navigate"])
def test_a_failed_navigation_is_reported_not_inspected(
    driver: tuple[_Pool, FetchSession],
    action: api.BrowserAction,
) -> None:
    """Chrome's own error page for a DNS failure is not the page asked for."""
    pool, session = driver
    pool.chrome.navigation_error = "net::ERR_NAME_NOT_RESOLVED"
    pool.chrome.tabs[0].navigation_error = pool.chrome.navigation_error
    with pytest.raises(FetchError) as caught:
        api.browser(
            action,
            tab_id="existing" if action == "navigate" else "",
            url="https://example.com/gone",
            session=session,
        )
    assert caught.value.status == 0
    assert caught.value.body == b"net::ERR_NAME_NOT_RESOLVED"
    assert [tab.closed for tab in pool.chrome.tabs] == (
        [False, True] if action == "open" else [False]
    )


def test_click_and_press_reach_the_selected_control(
    driver: tuple[_Pool, FetchSession],
) -> None:
    pool, session = driver
    api.browser("click", tab_id="existing", selector="#email", session=session)
    assert pool.chrome.tabs[0].clicks == [(40.0, 12.5)]
    api.browser(
        "press",
        tab_id="existing",
        selector="#email",
        key="Enter",
        session=session,
    )
    assert len(pool.chrome.tabs[0].element.keys) == 1


def test_scroll_moves_the_page_then_inspects_what_loaded(
    driver: tuple[_Pool, FetchSession],
) -> None:
    """A feed lazy-loads posts only as the page scrolls; no other action moves it."""
    pool, session = driver
    result = api.browser("scroll", tab_id="existing", session=session)
    tab = pool.chrome.tabs[0]
    assert tab.scrolls == 1
    assert not tab.clicks
    assert result.text == "Signup form"
    assert pool.guard_calls[-1]["initial_url"] == "https://example.com/account"


@pytest.mark.parametrize("action", ["open", "navigate"])
def test_a_page_load_takes_a_slot_at_its_sites_gate(
    driver: tuple[_Pool, FetchSession],
    monkeypatch: pytest.MonkeyPatch,
    action: api.BrowserAction,
) -> None:
    """Measured live: ~100 X page loads in 3 minutes rate-limited the account.

    WebFetch already waited its turn per site; the browser's loads did not.
    """
    pool, session = driver
    slots: list[tuple[str, str, object]] = []

    @contextmanager
    def gated(url: str, *, egress: str, gate: object) -> Generator[None]:
        slots.append((url, egress, gate))
        assert not pool.attached
        yield

    monkeypatch.setattr(api, "gated", gated)

    def egress(requested: FetchSession) -> str:
        assert requested is session
        return "203.0.113.7"

    monkeypatch.setattr(api, "egress_ip", egress)
    api.browser(
        action,
        tab_id="existing" if action == "navigate" else "",
        url="https://example.com/next",
        session=session,
    )
    assert slots == [("https://example.com/next", "203.0.113.7", session.gate)]
    assert pool.attached


@pytest.mark.parametrize("action", ["inspect", "scroll", "click"])
def test_actions_that_load_no_page_take_no_slot(
    driver: tuple[_Pool, FetchSession],
    monkeypatch: pytest.MonkeyPatch,
    action: api.BrowserAction,
) -> None:
    _, session = driver

    def gated(url: str, **_kwargs: object) -> AbstractContextManager[None]:
        raise AssertionError(f"gated {url}")

    monkeypatch.setattr(api, "gated", gated)
    api.browser(
        action,
        tab_id="existing",
        selector="#email" if action == "click" else "",
        session=session,
    )


def test_a_site_cooling_down_refuses_the_load_before_chrome(
    driver: tuple[_Pool, FetchSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool, session = driver

    def gated(url: str, **_kwargs: object) -> AbstractContextManager[None]:
        raise CooldownError("example.com is cooling down for 30s.", url=url)

    monkeypatch.setattr(api, "gated", gated)
    with pytest.raises(CooldownError, match="cooling down"):
        api.browser("open", url="https://example.com/next", session=session)
    assert not pool.attached


@pytest.mark.parametrize("action", ["inspect", "scroll"])
def test_selector_scopes_text_to_each_match_without_controls(
    driver: tuple[_Pool, FetchSession],
    action: api.BrowserAction,
) -> None:
    """Measured live: inspecting one X timeline returned ~49k tokens of controls."""
    pool, session = driver
    result = api.browser(action, tab_id="existing", selector="article", session=session)
    assert result.text == "[1] first post\nline two\n\n[2] second post"
    assert result.tab is not None
    assert result.tab.title == "Signup"
    assert not result.elements
    assert not result.truncated
    assert pool.chrome.tabs[0].scrolls == (action == "scroll")


def test_selector_matches_are_bounded_together(
    driver: tuple[_Pool, FetchSession],
) -> None:
    _, session = driver
    result = api.browser(
        "inspect",
        tab_id="existing",
        selector="article",
        max_chars=9,
        session=session,
    )
    assert result.text == "[1] first"
    assert result.truncated


def test_selector_matching_nothing_says_so(driver: tuple[_Pool, FetchSession]) -> None:
    pool, session = driver
    pool.chrome.tabs[0].matched = []
    result = api.browser(
        "inspect",
        tab_id="existing",
        selector="article",
        session=session,
    )
    assert result.text == ""
    assert not result.elements


def test_invalid_selector_is_a_browser_error(
    driver: tuple[_Pool, FetchSession],
) -> None:
    _, session = driver
    with pytest.raises(api.BrowserError) as caught:
        api.browser("inspect", tab_id="existing", selector="[broken", session=session)
    assert str(caught.value) == "Browser selector is not valid CSS."


@pytest.fixture
def posts() -> str:
    return "[1] alpha post\nabout JEPA\n\n[2] beta post\nabout LLMs"


@pytest.mark.parametrize("action", ["inspect", "scroll"])
@pytest.mark.parametrize("rg", [True, False], ids=["rg", "python"])
def test_a_pattern_returns_only_matching_lines_of_the_whole_page(
    driver: tuple[_Pool, FetchSession],
    monkeypatch: pytest.MonkeyPatch,
    posts: str,
    action: api.BrowserAction,
    rg: bool,
) -> None:
    """Measured live: inspecting one X timeline returned ~49k tokens.

    The page is searched whole; ``max_chars`` bounds only what matched.
    """
    pool, session = driver
    found = shutil.which("rg")
    if rg and found is None:
        pytest.skip("ripgrep is not installed")

    def which(name: str) -> str | None:
        del name
        return found if rg else None

    monkeypatch.setattr(shutil, "which", which)
    pool.chrome.tabs[0].snapshot["text"] = "x" * 100 + "\n" + posts
    result = api.browser(
        action,
        tab_id="existing",
        pattern="jepa",
        ignore_case=True,
        before=1,
        max_chars=50,
        session=session,
    )
    assert result.text == "2-[1] alpha post\n3:about JEPA"
    assert not result.truncated
    assert not result.elements


@pytest.mark.parametrize(
    ("flags", "text", "truncated"),
    [
        ({"pattern": "post", "only_matching": True}, "1:post\n4:post", False),
        ({"pattern": "post", "invert": True, "max_count": 1}, "2:about JEPA", False),
        ({"pattern": "LLM", "word": True}, "(no matches)", False),
        ({"pattern": "a.out", "fixed": True}, "(no matches)", False),
        ({"pattern": "a.out"}, "2:about JEPA\n5:about LLMs", False),
        ({"pattern": "zzz", "max_chars": 12}, "(no matches)", False),
        (
            {"pattern": "about", "after": 0, "context": 1},
            "1-[1] alpha post\n2:about JEPA\n3-\n4-[2] beta post\n5:about LLMs",
            False,
        ),
        ({"pattern": "about", "max_chars": 5}, "2:abo", True),
        (
            {"pattern": "alpha.*\\n.*JEPA", "multiline": True},
            "1:[1] alpha post\n2:about JEPA",
            False,
        ),
    ],
)
def test_a_pattern_takes_greps_flags(
    driver: tuple[_Pool, FetchSession],
    posts: str,
    flags: _Search,
    text: str,
    truncated: bool,
) -> None:
    pool, session = driver
    pool.chrome.tabs[0].snapshot["text"] = posts
    result = api.browser(
        "inspect",
        tab_id="existing",
        pattern=flags["pattern"],
        only_matching=flags.get("only_matching", False),
        invert=flags.get("invert", False),
        max_count=flags.get("max_count", 0),
        word=flags.get("word", False),
        fixed=flags.get("fixed", False),
        after=flags.get("after", 0),
        context=flags.get("context", 0),
        multiline=flags.get("multiline", False),
        max_chars=flags.get("max_chars", 20_000),
        session=session,
    )
    assert result.text == text
    assert result.truncated is truncated


class _Search(TypedDict):
    pattern: str
    only_matching: NotRequired[bool]
    invert: NotRequired[bool]
    max_count: NotRequired[int]
    word: NotRequired[bool]
    fixed: NotRequired[bool]
    after: NotRequired[int]
    context: NotRequired[int]
    multiline: NotRequired[bool]
    max_chars: NotRequired[int]


@pytest.mark.parametrize(
    ("pattern", "text"),
    [
        ("jepa", "(no matches)"),
        ("about", "2:about JEPA\n5:about LLMs"),
        ("LLM", "5:about LLMs"),
    ],
)
def test_a_pattern_alone_searches_as_grep_does_by_default(
    driver: tuple[_Pool, FetchSession],
    posts: str,
    pattern: str,
    text: str,
) -> None:
    pool, session = driver
    pool.chrome.tabs[0].snapshot["text"] = posts
    result = api.browser("inspect", tab_id="existing", pattern=pattern, session=session)
    assert result.text == text


def test_a_pattern_spans_lines_only_when_asked(
    driver: tuple[_Pool, FetchSession],
) -> None:
    _, session = driver
    with pytest.raises(ValueError, match="multiline"):
        api.browser(
            "inspect",
            tab_id="existing",
            pattern="post\\nabout",
            session=session,
        )


def test_a_bad_pattern_is_the_callers_error(driver: tuple[_Pool, FetchSession]) -> None:
    _, session = driver
    with pytest.raises(ValueError, match="regex"):
        api.browser("inspect", tab_id="existing", pattern="(", session=session)


@pytest.mark.parametrize(
    ("action", "extra", "message"),
    [
        ("click", {"selector": "#email"}, _ONLY_SEARCH),
        ("screenshot", {}, _ONLY_SEARCH),
        (
            "inspect",
            {"before": -1},
            "before, after, context and max_count must be at least 0.",
        ),
    ],
)
def test_a_search_that_cannot_run_is_refused_before_chrome(
    driver: tuple[_Pool, FetchSession],
    action: api.BrowserAction,
    extra: dict[str, str | int],
    message: str,
) -> None:
    pool, session = driver
    with pytest.raises(ValueError, match=_whole(message)):
        api.browser(
            action,
            tab_id="existing",
            pattern="x",
            selector=str(extra.get("selector", "")),
            before=int(extra.get("before", 0)),
            session=session,
        )
    assert not pool.attached


def test_matches_script_quotes_the_selector_as_data() -> None:
    script = api._matches_script('a"]); alert(1); (["')
    assert 'querySelectorAll("a\\"]); alert(1); ([\\"")' in script


@pytest.mark.parametrize("matches", [0, 2])
def test_controls_must_match_exactly_one_element(
    driver: tuple[_Pool, FetchSession],
    matches: int,
) -> None:
    pool, session = driver
    pool.chrome.tabs[0].matches = matches
    with pytest.raises(api.BrowserError, match="exactly one") as caught:
        api.browser("click", tab_id="existing", selector="#email", session=session)
    assert (
        str(caught.value)
        == "Browser selector must match exactly one element; inspect the tab again."
    )
    assert not pool.chrome.tabs[0].clicks


def test_screenshot_returns_bytes_without_writing_a_file(
    driver: tuple[_Pool, FetchSession],
) -> None:
    _, session = driver
    result = api.browser("screenshot", tab_id="existing", session=session)
    assert result.screenshot == b"png-image"
    assert result.tab is not None
    assert result.tab.tab_id == "existing"


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("action", ["screenshot", "drag"])
def test_an_action_that_waits_on_a_frame_has_chrome_draw_until_it_ends(
    driver: tuple[_Pool, FetchSession],
    monkeypatch: pytest.MonkeyPatch,
    action: api.BrowserAction,
    fails: bool,
) -> None:
    """Measured live, Chrome 159: an idle background tab is not drawn for either."""
    pool, session = driver
    tab = pool.chrome.tabs[0]
    if fails:
        monkeypatch.setattr(
            tab,
            "screenshot_b64" if action == "screenshot" else "mouse_down",
            AsyncMock(side_effect=ConnectionError),
        )
        with pytest.raises(api.BrowserError, match=f"{action} failed"):
            _frame_action(action, session=session)
    else:
        _frame_action(action, session=session)
    assert tab.screencast == [
        "Page.startScreencast",
        *([] if fails else [action]),
        "Page.stopScreencast",
    ]


def _frame_action(action: api.BrowserAction, *, session: FetchSession) -> None:
    dragging = action == "drag"
    api.browser(
        action,
        tab_id="existing",
        selector="#email" if dragging else "",
        dx=5 if dragging else 0,
        session=session,
    )


@pytest.mark.parametrize("max_chars", [1, 3])
def test_inspection_is_bounded(
    driver: tuple[_Pool, FetchSession],
    max_chars: int,
) -> None:
    pool, session = driver
    pool.chrome.tabs[0].snapshot["text"] = "abcdefgh"
    result = api.browser(
        "inspect",
        tab_id="existing",
        max_chars=max_chars,
        session=session,
    )
    assert result.text == "abcdefgh"[:max_chars]
    assert result.truncated


def test_tabs_without_a_title_keep_their_identity(
    driver: tuple[_Pool, FetchSession],
) -> None:
    pool, session = driver
    pool.chrome.tabs[0].title = ""
    assert api.browser("tabs", session=session).tabs == (
        api.BrowserTab(tab_id="existing", url="https://example.com/account", title=""),
    )


def test_unknown_target_never_falls_back_to_the_active_tab(
    driver: tuple[_Pool, FetchSession],
) -> None:
    pool, session = driver
    with pytest.raises(api.BrowserError, match="not found"):
        api.browser("inspect", tab_id="missing", session=session)
    assert not pool.chrome.tabs[0].closed


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"action": "inspect"}, _TAB_REQUIRED),
        ({"action": "open"}, _URL_REQUIRED),
        ({"action": "tabs", "tab_id": "existing"}, _TAB_REQUIRED),
        ({"action": "tabs", "url": "https://example.com/"}, _URL_REQUIRED),
        ({"action": "click", "tab_id": "existing"}, _SELECTOR_REQUIRED),
        ({"action": "fill", "tab_id": "existing"}, _SELECTOR_REQUIRED),
        ({"action": "press", "tab_id": "existing", "key": "Enter"}, _SELECTOR_REQUIRED),
        ({"action": "scroll"}, _TAB_REQUIRED),
        (
            {"action": "screenshot", "tab_id": "existing", "selector": "#email"},
            _SELECTOR_ACCEPTED,
        ),
        (
            {
                "action": "navigate",
                "tab_id": "existing",
                "url": "https://example.com/",
                "selector": "#email",
            },
            _SELECTOR_ACCEPTED,
        ),
        (
            {
                "action": "press",
                "tab_id": "existing",
                "selector": "#email",
                "key": "BadKey",
            },
            "key must name a supported key for press only.",
        ),
        (
            {"action": "inspect", "tab_id": "existing", "text": "payload"},
            "text is accepted only for fill.",
        ),
        ({"action": "tabs", "max_chars": 0}, _BOUNDS),
        ({"action": "tabs", "timeout_sec": 0}, _BOUNDS),
        ({"action": "tabs", "timeout_sec": float("nan")}, _BOUNDS),
        (
            {"action": "drag", "tab_id": "existing", "to_selector": "#slot"},
            _SELECTOR_REQUIRED,
        ),
        ({"action": "drag", "tab_id": "existing", "selector": "#email"}, _ONLY_DRAG),
        (
            {
                "action": "click",
                "tab_id": "existing",
                "selector": "#email",
                "to_selector": "#slot",
            },
            _ONLY_DRAG,
        ),
        (
            {"action": "click", "tab_id": "existing", "selector": "#email", "dy": 3},
            _ONLY_DRAG,
        ),
        (
            {
                "action": "drag",
                "tab_id": "existing",
                "selector": "#email",
                "dx": float("inf"),
            },
            "dx and dy must be finite.",
        ),
    ],
)
def test_invalid_actions_fail_before_browser_attachment(
    driver: tuple[_Pool, FetchSession],
    arguments: dict[str, object],
    message: str,
) -> None:
    pool, session = driver
    args = from_plain(arguments, _Arguments)
    with pytest.raises(ValueError, match=_whole(message)):
        api.browser(
            args["action"],
            tab_id=args.get("tab_id", ""),
            url=args.get("url", ""),
            selector=args.get("selector", ""),
            text=args.get("text", ""),
            key=args.get("key", ""),
            to_selector=args.get("to_selector", ""),
            dx=args.get("dx", 0),
            dy=args.get("dy", 0),
            max_chars=args.get("max_chars", 20_000),
            timeout_sec=args.get("timeout_sec", 30),
            session=session,
        )
    assert not pool.attached


class _Arguments(TypedDict):
    action: api.BrowserAction
    tab_id: NotRequired[str]
    url: NotRequired[str]
    selector: NotRequired[str]
    text: NotRequired[str]
    key: NotRequired[str]
    to_selector: NotRequired[str]
    dx: NotRequired[float]
    dy: NotRequired[float]
    max_chars: NotRequired[int]
    timeout_sec: NotRequired[float]


def test_private_navigation_is_refused_before_attachment(
    driver: tuple[_Pool, FetchSession],
) -> None:
    pool, session = driver
    with pytest.raises(ValueError, match="public URL"):
        api.browser("open", url="http://127.0.0.1/", session=session)
    assert not pool.attached


def test_actions_apply_the_shared_request_guard(
    driver: tuple[_Pool, FetchSession],
) -> None:
    pool, session = driver
    api.browser("click", tab_id="existing", selector="#email", session=session)
    [guard] = pool.guard_calls
    assert guard["initial_url"] == "https://example.com/account"
    assert guard["allow_private_hosts"] is False
    assert guard["headers"] == {}
    assert guard["live_tabs"] is pool.live_tabs


@pytest.mark.parametrize("fails", [False, True])
def test_every_action_sweeps_tabs_left_live_that_it_may_now_hide(
    driver: tuple[_Pool, FetchSession],
    fails: bool,
) -> None:
    """Measured live: a frozen tab on screen is blank; one left live must be re-frozen.

    An action that fails may still have opened a tab in front.
    """
    pool, session = driver
    pool.chrome.tabs[0].ready = not fails
    if fails:
        with pytest.raises(api.BrowserError):
            api.browser("inspect", tab_id="existing", timeout_sec=0.01, session=session)
    else:
        api.browser("inspect", tab_id="existing", session=session)
    assert pool.sweeps == ["existing"]


def test_closing_a_live_tab_forgets_it(driver: tuple[_Pool, FetchSession]) -> None:
    pool, session = driver
    pool.live_tabs.add("existing")
    api.browser("close", tab_id="existing", session=session)
    assert "existing" not in pool.live_tabs


@pytest.mark.parametrize("failure", [TimeoutError("private"), RuntimeError("private")])
def test_driver_failures_do_not_echo_request_or_exception_contents(
    driver: tuple[_Pool, FetchSession],
    failure: Exception,
) -> None:
    pool, session = driver
    pool.failure = failure
    with pytest.raises(api.BrowserError, match="Browser inspect") as caught:
        api.browser("inspect", tab_id="existing", session=session)
    assert "private" not in str(caught.value)
    assert ("RuntimeError" in str(caught.value)) == isinstance(failure, RuntimeError)


def test_default_inspection_budget(driver: tuple[_Pool, FetchSession]) -> None:
    pool, session = driver
    pool.chrome.tabs[0].snapshot["text"] = "x" * 20_001
    result = api.browser("inspect", tab_id="existing", session=session)
    assert result.text == "x" * 20_000
    assert result.truncated
    assert pool.run_timeouts == [60]


def test_already_complete_page_is_ready(driver: tuple[_Pool, FetchSession]) -> None:
    pool, session = driver
    pool.chrome.tabs[0].ready_state = "complete"
    result = api.browser(
        "inspect",
        tab_id="existing",
        timeout_sec=0.02,
        session=session,
    )
    assert result.text == "Signup form"


def test_loading_page_waits_for_dom_ready_and_removes_handler(
    driver: tuple[_Pool, FetchSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool, session = driver
    evaluate = _Tab.evaluate

    async def loading(self: _Tab, expression: str) -> object:
        if expression == "document.readyState":
            assert len(self.ready_handlers) == 1
            callback = self.ready_handlers[0](object())
            assert asyncio.iscoroutine(callback)
            await callback
            return "loading"
        return await evaluate(self, expression)

    monkeypatch.setattr(_Tab, "evaluate", loading)
    assert (
        api.browser("inspect", tab_id="existing", session=session).text == "Signup form"
    )
    assert not pool.chrome.tabs[0].ready_handlers


def test_failed_existing_tab_is_preserved(driver: tuple[_Pool, FetchSession]) -> None:
    pool, session = driver
    pool.chrome.tabs[0].ready = False
    with pytest.raises(api.BrowserError, match="timed out"):
        api.browser("inspect", tab_id="existing", timeout_sec=0.01, session=session)
    assert not pool.chrome.tabs[0].closed


def test_failed_new_tab_is_closed_without_closing_user_tabs(
    driver: tuple[_Pool, FetchSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool, session = driver

    async def unready(self: _Tab, expression: str) -> str:
        del self, expression
        return "loading"

    monkeypatch.setattr(_Tab, "evaluate", unready)
    with pytest.raises(api.BrowserError, match="timed out"):
        api.browser(
            "open",
            url="https://example.com/signup",
            timeout_sec=0.01,
            session=session,
        )
    assert pool.chrome.tabs[1].closed
    assert not pool.chrome.tabs[0].closed


def test_default_session_is_shared(
    driver: tuple[_Pool, FetchSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, session = driver
    monkeypatch.setattr(api, "default_session", lambda: session)
    assert api.browser("inspect", tab_id="existing").text == "Signup form"


def test_corrupt_screenshot_is_not_returned_as_an_image(
    driver: tuple[_Pool, FetchSession],
) -> None:
    pool, session = driver
    pool.chrome.tabs[0].image = "@" + pool.chrome.tabs[0].image
    message = "Browser screenshot failed: invalid image encoding."
    with pytest.raises(api.BrowserError, match=_whole(message)):
        api.browser("screenshot", tab_id="existing", session=session)


def test_exactly_bounded_inspection_is_not_truncated(
    driver: tuple[_Pool, FetchSession],
) -> None:
    pool, session = driver
    pool.chrome.tabs[0].snapshot["text"] = "abc"
    assert not api.browser(
        "inspect",
        tab_id="existing",
        max_chars=3,
        session=session,
    ).truncated


def test_action_deadline_interrupts_a_stalled_driver(
    driver: tuple[_Pool, FetchSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool, session = driver
    pool.check_inner_timeout = True

    async def stalled(self: _Tab, expression: str) -> str:
        del self, expression
        await asyncio.Event().wait()
        return "complete"

    monkeypatch.setattr(_Tab, "evaluate", stalled)
    with pytest.raises(api.BrowserError, match="timed out"):
        api.browser("inspect", tab_id="existing", timeout_sec=0.01, session=session)
    assert not pool.chrome.tabs[0].closed


@pytest.mark.parametrize(
    "key",
    [
        "Enter",
        "Tab",
        "Escape",
        "Backspace",
        "Delete",
        "ArrowLeft",
        "ArrowRight",
        "ArrowUp",
        "ArrowDown",
    ],
)
def test_press_preserves_the_requested_native_key(
    driver: tuple[_Pool, FetchSession],
    key: str,
) -> None:
    pool, session = driver
    api.browser("press", tab_id="existing", selector="#email", key=key, session=session)
    [pressed] = pool.chrome.tabs[0].element.keys
    assert isinstance(pressed, SpecialKeys)
    assert pressed.value[0] == key


@pytest.mark.parametrize(
    ("node_name", "attributes"),
    [
        ("BUTTON", {}),
        ("INPUT", {"disabled": ""}),
        ("TEXTAREA", {"readonly": ""}),
        ("INPUT", {"type": "file"}),
    ],
)
def test_fill_refuses_noneditable_controls_without_typing(
    driver: tuple[_Pool, FetchSession],
    node_name: str,
    attributes: dict[str, str],
) -> None:
    pool, session = driver
    element = pool.chrome.tabs[0].element
    element.node_name = node_name
    element.attrs = attributes
    with pytest.raises(api.BrowserError, match="editable") as caught:
        api.browser(
            "fill",
            tab_id="existing",
            selector="#email",
            text="value",
            session=session,
        )
    assert str(caught.value) == "Fill requires an editable text input or textarea."
    assert not element.keys
    assert not pool.chrome.tabs[0].commands


class _Extension:
    """A connection to a paired profile: scripted results, recorded calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, PlainTree]]] = []
        self.timeouts: list[float] = []
        self.found: dict[str, PlainTree] = {
            "valid": True,
            "count": 1,
            "rendered": True,
            "x": 40.0,
            "y": 12.5,
            "tag": "INPUT",
            "type": "email",
            "readonly": False,
            "disabled": False,
        }
        self.failure: Exception | None = None
        self.png = base64.b64encode(b"png-image").decode()

    def call(
        self,
        op: str,
        params: dict[str, PlainTree],
        *,
        timeout_sec: float,
    ) -> dict[str, PlainTree]:
        self.calls.append((op, params))
        self.timeouts.append(timeout_sec)
        if self.failure is not None:
            raise self.failure
        tab: dict[str, PlainTree] = {
            "tab": "h1",
            "url": "https://example.com/a",
            "title": "A",
        }
        if op == "tabs":
            return {"tabs": [tab]}
        if op in ("tab.open", "tab.navigate", "tab.close", "tab.info"):
            return tab
        if op == "tab.screenshot":
            return {"png": self.png}
        if op == "tab.evaluate":
            expression = str(params["expression"])
            if "window.scrollBy" in expression:
                return {"value": None}
            if "__wesearchLocate" in expression:
                return {"value": self.found}
            if expression == api._matches_script("article"):
                return {"value": {"title": "A", "texts": ["first post"], "valid": True}}
            if expression == api._matches_script("p!!"):
                return {"value": {"title": "A", "texts": [], "valid": False}}
            return {
                "value": {
                    "title": "A",
                    "text": "Signup form\nline two",
                    "elements": [],
                },
            }
        return {}

    def ops(self) -> list[str]:
        return [op for op, _ in self.calls]


@pytest.fixture
def paired(
    monkeypatch: pytest.MonkeyPatch,
    driver: tuple[_Pool, FetchSession],
) -> tuple[_Extension, FetchSession, _Pool]:
    pool, _ = driver
    fake = _Extension()
    session = FetchSession(
        browser_backend="extension",
        browser_profile="0123456789abcdef",
    )

    def connect(requested: FetchSession) -> _Extension:
        assert requested is session
        return fake

    monkeypatch.setattr(extension, "connection", connect)
    return fake, session, pool


def test_an_extension_session_never_touches_the_isolated_chrome(
    paired: tuple[_Extension, FetchSession, _Pool],
) -> None:
    fake, session, pool = paired
    result = api.browser("tabs", session=session)
    assert result.tabs == (
        api.BrowserTab(tab_id="h1", url="https://example.com/a", title="A"),
    )
    assert fake.ops() == ["tabs"]
    assert not pool.attached
    assert not pool.mode_calls


def test_open_through_the_extension_loads_then_inspects_its_own_tab(
    paired: tuple[_Extension, FetchSession, _Pool],
) -> None:
    fake, session, _ = paired
    result = api.browser(
        "open",
        url="https://example.com/signup",
        max_chars=6,
        timeout_sec=7,
        session=session,
    )
    assert result.tab == api.BrowserTab(
        tab_id="h1",
        url="https://example.com/a",
        title="A",
    )
    assert result.text == "Signup"
    assert result.truncated
    assert fake.ops() == ["tab.open", "tab.ready", "tab.evaluate", "tab.info"]
    opened = fake.calls[0][1]
    assert opened["url"] == "https://example.com/signup"
    assert opened["deadline_ms"] == 7000
    assert all(timeout > 7 for timeout in fake.timeouts)


def test_the_extension_reports_headed_and_refuses_mode_changes(
    paired: tuple[_Extension, FetchSession, _Pool],
) -> None:
    fake, session, _ = paired
    assert api.browser("mode", session=session).mode == "headed"
    with pytest.raises(api.BrowserError, match="cannot change"):
        api.browser("mode", mode="headless", restart=True, session=session)
    assert not fake.calls


def test_click_through_the_extension_is_trusted_input_at_the_center(
    paired: tuple[_Extension, FetchSession, _Pool],
) -> None:
    fake, session, _ = paired
    api.browser("click", tab_id="h1", selector="#email", session=session)
    _, sent = next(call for call in fake.calls if call[0] == "tab.input")
    assert sent["events"] == [
        {"kind": "mouse", "type": "mouseMoved", "x": 40.0, "y": 12.5},
        {
            "kind": "mouse",
            "type": "mousePressed",
            "x": 40.0,
            "y": 12.5,
            "button": "left",
            "buttons": 1,
            "click_count": 1,
        },
        {
            "kind": "mouse",
            "type": "mouseReleased",
            "x": 40.0,
            "y": 12.5,
            "button": "left",
            "buttons": 0,
            "click_count": 1,
        },
    ]


@pytest.mark.parametrize(
    ("found", "message"),
    [
        ({"count": 0}, "Browser selector must match exactly one element"),
        ({"count": 2}, "Browser selector must match exactly one element"),
        ({"valid": False}, "Browser selector is not valid CSS."),
        ({"rendered": False}, "Browser click target is not rendered"),
    ],
)
def test_a_click_target_must_be_one_rendered_element(
    paired: tuple[_Extension, FetchSession, _Pool],
    found: dict[str, PlainTree],
    message: str,
) -> None:
    fake, session, _ = paired
    fake.found.update(found)
    with pytest.raises(api.BrowserError, match=re.escape(message)):
        api.browser("click", tab_id="h1", selector="#email", session=session)
    assert "tab.input" not in fake.ops()


def test_fill_through_the_extension_replaces_the_text_natively(
    paired: tuple[_Extension, FetchSession, _Pool],
) -> None:
    fake, session, _ = paired
    api.browser("fill", tab_id="h1", selector="#email", text="a@b.c", session=session)
    _, sent = next(call for call in fake.calls if call[0] == "tab.input")
    assert sent["events"] == [
        {"kind": "key", "key": "Backspace"},
        {"kind": "text", "text": "a@b.c"},
    ]
    located = next(call for call in fake.calls if call[0] == "tab.evaluate")
    assert "a@b.c" not in str(located[1]["expression"])


@pytest.mark.parametrize(
    "found",
    [{"tag": "BUTTON"}, {"disabled": True}, {"readonly": True}, {"type": "file"}],
)
def test_fill_through_the_extension_refuses_noneditable_controls(
    paired: tuple[_Extension, FetchSession, _Pool],
    found: dict[str, PlainTree],
) -> None:
    fake, session, _ = paired
    fake.found.update(found)
    with pytest.raises(api.BrowserError, match="editable"):
        api.browser("fill", tab_id="h1", selector="#email", text="x", session=session)
    assert "tab.input" not in fake.ops()


def test_press_through_the_extension_names_the_key(
    paired: tuple[_Extension, FetchSession, _Pool],
) -> None:
    fake, session, _ = paired
    api.browser("press", tab_id="h1", selector="#email", key="Enter", session=session)
    _, sent = next(call for call in fake.calls if call[0] == "tab.input")
    assert sent["events"] == [{"kind": "key", "key": "Enter"}]


def test_drag_through_the_extension_releases_at_the_offset(
    paired: tuple[_Extension, FetchSession, _Pool],
) -> None:
    fake, session, _ = paired
    api.browser("drag", tab_id="h1", selector="#email", dx=100, dy=-2, session=session)
    _, sent = next(call for call in fake.calls if call[0] == "tab.drag")
    assert sent["start"] == [40.0, 12.5]
    assert sent["end"] == [140.0, 10.5]
    assert sent["steps"] == 25


def test_scroll_and_selector_inspection_through_the_extension(
    paired: tuple[_Extension, FetchSession, _Pool],
) -> None:
    fake, session, _ = paired
    result = api.browser("scroll", tab_id="h1", selector="article", session=session)
    assert result.text == "[1] first post"
    assert fake.ops() == ["tab.evaluate", "tab.ready", "tab.evaluate", "tab.info"]
    assert fake.calls[0][1]["await_promise"] is True


def test_a_pattern_greps_the_extension_page(
    paired: tuple[_Extension, FetchSession, _Pool],
) -> None:
    _, session, _ = paired
    result = api.browser("inspect", tab_id="h1", pattern="line", session=session)
    assert result.text == "2:line two"
    assert result.elements == ()


def test_screenshot_through_the_extension_returns_png_bytes(
    paired: tuple[_Extension, FetchSession, _Pool],
) -> None:
    fake, session, _ = paired
    assert (
        api.browser("screenshot", tab_id="h1", session=session).screenshot
        == b"png-image"
    )
    fake.png = "@" + fake.png
    with pytest.raises(api.BrowserError, match="invalid image encoding"):
        api.browser("screenshot", tab_id="h1", session=session)


def test_close_through_the_extension_reports_the_closed_tab(
    paired: tuple[_Extension, FetchSession, _Pool],
) -> None:
    fake, session, _ = paired
    assert api.browser("close", tab_id="h1", session=session).tab is not None
    assert fake.calls == [("tab.close", {"tab": "h1"})]


@pytest.mark.parametrize(
    ("failure", "raised", "message"),
    [
        (
            ExtensionError(
                "pending",
                "Site access to https://example.com awaits approval.",
            ),
            api.BrowserError,
            "awaits approval",
        ),
        (
            ExtensionError("not_owned", "That tab is not one this session controls."),
            api.BrowserError,
            "not one",
        ),
        (
            ExtensionError("navigation", "net::ERR_FAILED", status=502),
            FetchError,
            "502",
        ),
        (TimeoutError(), api.BrowserError, "timed out"),
        (ExtensionError("timeout", "Deadline."), api.BrowserError, "timed out after"),
        (
            zendriver.BrowserUnavailableError("The Chrome extension disconnected."),
            api.BrowserError,
            "disconnected",
        ),
    ],
)
def test_extension_failures_are_reported_without_another_backend(
    paired: tuple[_Extension, FetchSession, _Pool],
    failure: Exception,
    raised: type[Exception],
    message: str,
) -> None:
    fake, session, pool = paired
    fake.failure = failure
    with pytest.raises(raised, match=message):
        api.browser("open", url="https://example.com/signup", session=session)
    assert not pool.attached


def test_a_workflow_runs_in_the_extension_and_returns_its_data(
    paired: tuple[_Extension, FetchSession, _Pool],
) -> None:
    fake, session, pool = paired
    result = api.browser(
        "workflow",
        tab_id="h1",
        operation="hover",
        params={"locator": {"role": "button"}},
        timeout_sec=4,
        session=session,
    )
    assert result.data == {}
    ((op, params),) = fake.calls
    assert op == "workflow"
    assert params["operation"] == "hover"
    assert params["tab"] == "h1"
    assert params["locator"] == {"role": "button"}
    assert not pool.attached


def test_an_isolated_session_reports_workflows_unsupported(
    driver: tuple[_Pool, FetchSession],
) -> None:
    pool, session = driver
    with pytest.raises(api.BrowserError, match="isolated backend"):
        api.browser("workflow", operation="history", session=session)
    assert not pool.attached


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"action": "workflow"}, "operation is required only for workflow."),
        (
            {"action": "inspect", "tab_id": "h1", "operation": "hover"},
            "operation is required only for workflow.",
        ),
        (
            {"action": "inspect", "tab_id": "h1", "params": {"a": 1}},
            "params are accepted only for workflow.",
        ),
        (
            {"action": "workflow", "operation": "hover", "url": "https://example.com/"},
            "url is required only for open/navigate.",
        ),
    ],
)
def test_workflow_arguments_are_action_specific(
    paired: tuple[_Extension, FetchSession, _Pool],
    arguments: dict[str, PlainTree],
    message: str,
) -> None:
    fake, session, _ = paired
    args = from_plain(arguments, _WorkflowArguments)
    with pytest.raises(ValueError, match=_whole(message)):
        api.browser(
            args["action"],
            tab_id=args.get("tab_id", ""),
            url=args.get("url", ""),
            operation=args.get("operation", ""),
            params=args.get("params", {}),
            session=session,
        )
    assert not fake.calls


class _WorkflowArguments(TypedDict):
    action: api.BrowserAction
    tab_id: NotRequired[str]
    url: NotRequired[str]
    operation: NotRequired[str]
    params: NotRequired[dict[str, PlainTree]]


def test_an_invalid_selector_through_the_extension_is_reported(
    paired: tuple[_Extension, FetchSession, _Pool],
) -> None:
    _, session, _ = paired
    with pytest.raises(api.BrowserError, match="not valid CSS"):
        api.browser("inspect", tab_id="h1", selector="p!!", session=session)


def test_an_extension_action_stops_issuing_calls_at_its_deadline(
    paired: tuple[_Extension, FetchSession, _Pool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake, session, _ = paired
    clock = SimpleNamespace(monotonic=itertools.count(0.0, 10.0).__next__)
    monkeypatch.setattr(api, "time", clock)
    with pytest.raises(api.BrowserError, match="timed out after 15 seconds"):
        api.browser("inspect", tab_id="h1", timeout_sec=15, session=session)
    assert fake.ops() == ["tab.ready"]


if __name__ == "__main__":
    from wesearch.lib.testing.runner import test_main

    test_main(__file__)
