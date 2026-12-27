"""Interact with tabs in the Chrome a fetch session's browser backend selects.

The ``isolated`` backend is wesearch's persistent headed or headless Chrome:
calls share the session's BrowserPool, and tabs belong to Chrome, survive calls
and session disconnects, and close only through an explicit close action. The
``extension`` backend is a Chrome profile the user paired: a session lists and
acts on only the tabs it opened there, on sites the user approved in Chrome
(:mod:`wesearch.chrome.extension`). Neither falls back to the other.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypedDict, cast, get_args

import asyncio
import base64
import binascii
import math
import re
import time

from treekle import PlainTree, from_plain, json_dumps

from wesearch.chrome import extension, workflows
from wesearch.chrome.extension import ExtensionConnection, ExtensionError
from wesearch.fetch.common import pinned_host
from wesearch.fetch.fetch import egress_ip
from wesearch.fetch.gate import gated
from wesearch.fetch.session import default_session
from wesearch.fetch.transport import zendriver
from wesearch.lib.files.grep import GrepError, Query, grep_text
from wesearch.types.errors import FetchError


if TYPE_CHECKING:
    from zendriver import Browser, Tab, cdp
    from zendriver.core import keys
    from zendriver.core.element import Element

    from wesearch.fetch.types import FetchSession
else:
    from wrapt import lazy_import

    cdp = lazy_import("zendriver.cdp")
    keys = lazy_import("zendriver.core.keys")


__all__ = [
    "BrowserAction",
    "BrowserElement",
    "BrowserError",
    "BrowserKey",
    "BrowserMode",
    "BrowserResult",
    "BrowserTab",
    "browser",
]


class BrowserError(Exception):
    """A browser action failed without exposing form contents in its message."""


BrowserAction = Literal[
    "tabs",
    "open",
    "navigate",
    "inspect",
    "click",
    "fill",
    "press",
    "drag",
    "scroll",
    "screenshot",
    "close",
    "mode",
    "workflow",
]
BrowserMode = Literal["headed", "headless"]
BrowserKey = Literal[
    "Enter",
    "Tab",
    "Escape",
    "Backspace",
    "Delete",
    "ArrowLeft",
    "ArrowRight",
    "ArrowUp",
    "ArrowDown",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class BrowserTab:
    """A persistent Chrome page target, addressed by its stable target id."""

    tab_id: str
    url: str
    title: str


@dataclass(frozen=True, slots=True, kw_only=True)
class BrowserElement:
    """A visible control's CSS selector and label, without its field value."""

    selector: str
    tag: str
    role: str
    label: str
    kind: str


@dataclass(frozen=True, slots=True, kw_only=True)
class BrowserResult:
    """Tabs, a bounded page inspection, a PNG screenshot, or a workflow's data."""

    tab: BrowserTab | None = None
    tabs: tuple[BrowserTab, ...] = ()
    text: str = ""
    elements: tuple[BrowserElement, ...] = ()
    truncated: bool = False
    screenshot: bytes = b""
    mode: BrowserMode | None = None
    restarted: bool = False
    data: dict[str, PlainTree] = field(default_factory=dict)


def browser(
    action: BrowserAction,
    *,
    tab_id: str = "",
    url: str = "",
    selector: str = "",
    text: str = "",
    key: str = "",
    to_selector: str = "",
    dx: float = 0,
    dy: float = 0,
    mode: BrowserMode | None = None,
    restart: bool = False,
    max_chars: int = 20_000,
    timeout_sec: float = 30,
    pattern: str = "",
    ignore_case: bool = False,
    before: int = 0,
    after: int = 0,
    context: int = 0,
    invert: bool = False,
    word: bool = False,
    fixed: bool = False,
    only_matching: bool = False,
    max_count: int = 0,
    multiline: bool = False,
    operation: str = "",
    params: Mapping[str, PlainTree] = MappingProxyType({}),
    session: FetchSession | None = None,
) -> BrowserResult:
    """Interact with shared Chrome; change its mode only with restart consent.

    Args:
      action: List tabs, open or navigate a page, inspect it, click or fill a
        control, press a key, drag a control, scroll down one screen, capture a
        screenshot, close a tab, control mode, or run a workflow.
      tab_id: Stable target id; required except for tabs, open, and mode, and
        optional for a workflow that acts on the profile rather than a tab.
      url: Public HTTP(S) destination; required for open/navigate only.
      selector: CSS selector; required for click/fill/press/drag. For
        inspect/scroll, returns each match's numbered text instead of the page
        and its controls.
      text: Replacement field contents for fill, including an empty string.
      key: Enter, Tab, Escape, Backspace, Delete, or an Arrow key for press.
      to_selector: For drag, the one control whose center the drag releases on;
        omitted releases relative to the pressed control's center.
      dx: For drag, CSS pixels right of the release center (negative is left).
      dy: For drag, CSS pixels below the release center (negative is up).
      mode: Headed or headless for the mode action; omitted reports actual mode.
      restart: Permit restarting shared Chrome to change mode. Tabs are restored
        best-effort; target ids and unsaved page state are invalidated.
      max_chars: Maximum inspected text length; must be positive. With
        ``pattern``, it bounds the matching lines, not the page searched.
      timeout_sec: Entire action deadline, including attachment and page loading.
      pattern: For inspect/scroll, return only the lines of the text this regex
        matches, numbered, as Grep does (:func:`grep_text`).
      ignore_case: With ``pattern``: ``rg -i``.
      before: With ``pattern``: lines before each match (``rg -B``).
      after: With ``pattern``: lines after each match (``rg -A``).
      context: With ``pattern``: lines around each match (``rg -C``).
      invert: With ``pattern``: the lines that do not match (``rg -v``).
      word: With ``pattern``: whole words only (``rg -w``).
      fixed: With ``pattern``: literal text, not a regex (``rg -F``).
      only_matching: With ``pattern``: one line per match, just the match
        (``rg -o``).
      max_count: With ``pattern``: stop after this many lines; 0 for no cap.
      multiline: With ``pattern``: a match may span lines (``rg -U``).
      operation: For ``workflow``, which one; see
        :mod:`wesearch.chrome.workflows`. The extension backend runs them;
        the isolated backend reports them unsupported.
      params: For ``workflow``, the operation's arguments.
      session: Existing fetch session; omitted uses wesearch's shared session.

    Returns:
      result: Stable tab identity and inspected controls, tab listing, PNG
        bytes, or a workflow's data.

    Raises:
      ValueError: Arguments do not describe a valid action.
      BrowserError: Browser, target, element, or deadline failure.
      FetchError: An HTTP navigation failed.

    """
    drag = _Drag(to_selector=to_selector, dx=dx, dy=dy)
    if bool(operation) != (action == "workflow"):
        raise ValueError("operation is required only for workflow.")
    if params and action != "workflow":
        raise ValueError("params are accepted only for workflow.")
    _validate(
        action,
        tab_id=tab_id,
        url=url,
        selector=selector,
        text=text,
        key=key,
        drag=drag,
        mode=mode,
        restart=restart,
        max_chars=max_chars,
        timeout_sec=timeout_sec,
        pattern=pattern,
        counts=(before, after, context, max_count),
    )
    query = (
        Query(
            pattern=pattern,
            output_mode="content",
            context_before=max(before, context),
            context_after=max(after, context),
            case_insensitive=ignore_case,
            multiline=multiline,
            invert=invert,
            word=word,
            fixed=fixed,
            only_matching=only_matching,
            max_count=max_count,
        )
        if pattern
        else None
    )
    if url:
        pinned_host(url, allow_private_hosts=False)
    session = session or default_session()
    if action == "workflow" and session.browser_backend != "extension":
        raise BrowserError(
            f"Browser workflow {operation} is not supported by the isolated "
            "backend; select the extension backend.",
        )
    with (
        gated(url, egress=egress_ip(session), gate=session.gate)
        if url
        else nullcontext()
    ):
        try:
            if action == "workflow":
                return BrowserResult(
                    data=workflows.run(
                        extension.connection(session),
                        operation,
                        tab_id=tab_id,
                        params=dict(params),
                        timeout_sec=timeout_sec,
                    ),
                )
            if session.browser_backend == "extension":
                return _perform_extension(
                    extension.connection(session),
                    action,
                    tab_id=tab_id,
                    url=url,
                    selector=selector,
                    text=text,
                    key=key,
                    drag=drag,
                    mode=mode,
                    restart=restart,
                    max_chars=max_chars,
                    timeout_sec=timeout_sec,
                    query=query,
                )
            pool = zendriver.get_browser_pool(session)
            return pool.run(
                _perform(
                    pool,
                    session,
                    action,
                    tab_id=tab_id,
                    url=url,
                    selector=selector,
                    text=text,
                    key=key,
                    drag=drag,
                    mode=mode,
                    restart=restart,
                    max_chars=max_chars,
                    timeout_sec=timeout_sec,
                    query=query,
                ),
                timeout_sec=timeout_sec + 30,
            )
        except TimeoutError as error:
            raise BrowserError(
                f"Browser {action} timed out after {timeout_sec:g} seconds.",
            ) from error
        except ExtensionError as error:
            if error.code == "navigation":
                raise FetchError(url, error.status, {}, str(error).encode()) from error
            if error.code == "timeout":
                raise BrowserError(
                    f"Browser {action} timed out after {timeout_sec:g} seconds.",
                ) from error
            raise BrowserError(str(error)) from error
        except (BrowserError, FetchError, ValueError):
            raise
        except zendriver.BrowserUnavailableError as error:
            raise BrowserError(str(error)) from error
        except Exception as error:
            raise BrowserError(
                f"Browser {action} failed ({type(error).__name__}).",
            ) from error


def _validate(
    action: BrowserAction,
    *,
    tab_id: str,
    url: str,
    selector: str,
    text: str,
    key: str,
    drag: _Drag,
    mode: BrowserMode | None,
    restart: bool,
    max_chars: int,
    timeout_sec: float,
    pattern: str,
    counts: tuple[int, ...],
) -> None:
    if pattern and action not in ("inspect", "scroll"):
        raise ValueError("pattern is accepted only for inspect/scroll.")
    if min(counts) < 0:
        raise ValueError("before, after, context and max_count must be at least 0.")
    if (mode is not None or restart) and action != "mode":
        raise ValueError("mode and restart are accepted only for mode.")
    if restart and mode is None:
        raise ValueError("restart requires an explicit mode.")
    if action != "workflow" and bool(tab_id) != (
        action not in ("tabs", "open", "mode")
    ):
        raise ValueError("tab_id is required only for actions on an existing tab.")
    if bool(url) != (action in ("open", "navigate")):
        raise ValueError("url is required only for open/navigate.")
    if action in ("click", "fill", "press", "drag") and not selector:
        raise ValueError("selector is required for click/fill/press/drag.")
    if selector and action not in (
        "click",
        "fill",
        "press",
        "drag",
        "inspect",
        "scroll",
    ):
        raise ValueError(
            "selector is accepted only for click/fill/press/drag/inspect/scroll.",
        )
    moves = bool(drag.to_selector or drag.dx or drag.dy)
    if moves != (action == "drag"):
        raise ValueError("to_selector, dx or dy is required only for drag.")
    if not (math.isfinite(drag.dx) and math.isfinite(drag.dy)):
        raise ValueError("dx and dy must be finite.")
    if text and action != "fill":
        raise ValueError("text is accepted only for fill.")
    if (action == "press" and key not in get_args(BrowserKey)) or (
        action != "press" and key
    ):
        raise ValueError("key must name a supported key for press only.")
    if max_chars <= 0 or not math.isfinite(timeout_sec) or timeout_sec <= 0:
        raise ValueError("max_chars and timeout_sec must be positive and finite.")


async def _perform(
    pool: zendriver.BrowserPool,
    session: FetchSession,
    action: BrowserAction,
    *,
    tab_id: str,
    url: str,
    selector: str,
    text: str,
    key: str,
    drag: _Drag,
    mode: BrowserMode | None,
    restart: bool,
    max_chars: int,
    timeout_sec: float,
    query: Query | None,
) -> BrowserResult:
    async with asyncio.timeout(timeout_sec):
        deadline = asyncio.get_running_loop().time() + timeout_sec
        if action == "mode":
            headless, restarted = await pool.mode(
                session.profile_dir,
                headless=None if mode is None else mode == "headless",
                restart=restart,
            )
            return BrowserResult(
                mode="headless" if headless else "headed",
                restarted=restarted,
            )
        chrome = await pool.browser(session.profile_dir, headless=session.headless)
        async with pool.targets_lock:
            await chrome.update_targets()
            if action == "tabs":
                return BrowserResult(tabs=tuple((await _live_tabs(chrome)).values()))
            if action == "open":
                tab = await zendriver.open_agent_tab(chrome)
            else:
                tab = next(
                    (tab for tab in chrome.tabs if str(tab.target_id) == tab_id),
                    None,
                )
                if tab is None:
                    raise BrowserError(
                        f"Browser tab {tab_id} not found; list tabs again.",
                    )
        async with pool.tab_lock(str(tab.target_id)):
            info = (await _live_tabs(chrome))[str(tab.target_id)]
            if action == "close":
                await tab.close()
                pool.live_tabs.discard(str(tab.target_id))
                return BrowserResult(tab=info)
            initial_url = url if action in ("open", "navigate") else info.url
            pinned_host(initial_url, allow_private_hosts=False)
            try:
                async with zendriver.guard_requests(
                    tab,
                    initial_url=initial_url,
                    allow_private_hosts=False,
                    headers={},
                    deadline=deadline,
                    live_tabs=pool.live_tabs,
                ) as guard:
                    if action in ("open", "navigate"):
                        _ = await guard.navigate(url)
                    elif action in ("click", "fill", "press", "drag"):
                        await _control(
                            tab,
                            action,
                            selector,
                            text=text,
                            key=key,
                            drag=drag,
                        )
                    elif action == "scroll":
                        await _scroll(tab)
                    await _ready(tab)
                    await guard.drain()
                    if action == "screenshot":
                        return BrowserResult(
                            tab=info,
                            screenshot=await _screenshot(tab),
                        )
                    snapshot = (
                        await _matches(tab, selector)
                        if selector and action in ("inspect", "scroll")
                        else await _inspect(tab)
                    )
                    landed = await guard.page_url()
                    pinned_host(landed, allow_private_hosts=False)
                    shown = (
                        snapshot.text
                        if query is None
                        else await _grepped(snapshot.text, query)
                    )
                    return BrowserResult(
                        tab=BrowserTab(
                            tab_id=str(tab.target_id),
                            url=landed,
                            title=snapshot.title,
                        ),
                        text=shown[:max_chars],
                        elements=snapshot.elements if query is None else (),
                        truncated=len(shown) > max_chars,
                    )
            except BaseException:
                if action == "open":
                    await tab.close()
                raise
            finally:
                await pool.freeze_unseen(chrome, busy=str(tab.target_id))


def _perform_extension(
    connected: ExtensionConnection,
    action: BrowserAction,
    *,
    tab_id: str,
    url: str,
    selector: str,
    text: str,
    key: str,
    drag: _Drag,
    mode: BrowserMode | None,
    restart: bool,
    max_chars: int,
    timeout_sec: float,
    query: Query | None,
) -> BrowserResult:
    """Run ``action`` in the paired profile, in a tab this session owns."""
    if action == "mode":
        if mode is not None or restart:
            raise BrowserError(
                "The extension backend drives a profile the user runs; it reports "
                "headed and cannot change Chrome's mode.",
            )
        return BrowserResult(mode="headed")
    call = _Call(connected=connected, deadline=time.monotonic() + timeout_sec)
    if action == "tabs":
        listed = from_plain(connected.call("tabs", {}, timeout_sec=timeout_sec), _Tabs)
        return BrowserResult(tabs=tuple(_tab(t) for t in listed["tabs"]))
    if action == "close":
        closed = connected.call("tab.close", {"tab": tab_id}, timeout_sec=timeout_sec)
        return BrowserResult(tab=_tab(from_plain(closed, _TabInfo)))
    if action in ("open", "navigate"):
        loaded = from_plain(
            call(f"tab.{action}", url=url, **({"tab": tab_id} if tab_id else {})),
            _TabInfo,
        )
        tab_id = loaded["tab"]
    elif action == "scroll":
        call(
            "tab.evaluate",
            tab=tab_id,
            expression=_scroll_script(),
            await_promise=True,
        )
    elif action in ("click", "fill", "press", "drag"):
        _control_extension(
            call,
            action,
            tab_id,
            selector,
            text=text,
            key=key,
            drag=drag,
        )
    if action == "screenshot":
        shot = call("tab.screenshot", tab=tab_id)
        try:
            image = base64.b64decode(str(shot["png"]), validate=True)
        except binascii.Error as error:
            raise BrowserError(
                "Browser screenshot failed: invalid image encoding.",
            ) from error
        info = from_plain(call("tab.info", tab=tab_id), _TabInfo)
        return BrowserResult(tab=_tab(info), screenshot=image)
    call("tab.ready", tab=tab_id)
    script = (
        _matches_script(selector)
        if selector and action in ("inspect", "scroll")
        else _inspect_script()
    )
    page = call("tab.evaluate", tab=tab_id, expression=script)["value"]
    snapshot = (
        _matched(page)
        if selector and action in ("inspect", "scroll")
        else from_plain(page, _Snapshot)
    )
    info = from_plain(call("tab.info", tab=tab_id), _TabInfo)
    shown = snapshot.text if query is None else _grep_now(snapshot.text, query)
    return BrowserResult(
        tab=BrowserTab(tab_id=tab_id, url=info["url"], title=snapshot.title),
        text=shown[:max_chars],
        elements=snapshot.elements if query is None else (),
        truncated=len(shown) > max_chars,
    )


def _control_extension(
    call: _Call,
    action: BrowserAction,
    tab_id: str,
    selector: str,
    *,
    text: str,
    key: str,
    drag: _Drag,
) -> None:
    """Act on the one element ``selector`` names with trusted browser input."""
    target = _located(call, tab_id, selector, action)
    if action == "fill":
        if not _editable(
            tag=target.tag,
            kind=target.type,
            readonly=target.readonly,
            disabled=target.disabled,
        ):
            raise BrowserError("Fill requires an editable text input or textarea.")
        events: list[PlainTree] = [
            {"kind": "key", "key": "Backspace"},
            {"kind": "text", "text": text},
        ]
    elif action == "press":
        events = [{"kind": "key", "key": key}]
    elif action == "click":
        x, y = target.x, target.y
        events = [
            {"kind": "mouse", "type": "mouseMoved", "x": x, "y": y},
            *(
                {
                    "kind": "mouse",
                    "type": kind,
                    "x": x,
                    "y": y,
                    "button": "left",
                    "buttons": buttons,
                    "click_count": 1,
                }
                for kind, buttons in (("mousePressed", 1), ("mouseReleased", 0))
            ),
        ]
    else:
        end = (
            _located(call, tab_id, drag.to_selector, action)
            if drag.to_selector
            else target
        )
        call(
            "tab.drag",
            tab=tab_id,
            start=[target.x, target.y],
            end=[end.x + drag.dx, end.y + drag.dy],
            steps=25,
        )
        return
    call("tab.input", tab=tab_id, events=events)


def _located(
    call: _Call,
    tab_id: str,
    selector: str,
    action: BrowserAction,
) -> _Located:
    """Return the one element ``selector`` matches, focused and scrolled into view."""
    found = from_plain(
        call("tab.evaluate", tab=tab_id, expression=_locate_script(selector))["value"],
        _Located,
    )
    if not found.valid:
        raise BrowserError("Browser selector is not valid CSS.")
    if found.count != 1:
        raise BrowserError(
            "Browser selector must match exactly one element; inspect the tab again.",
        )
    if not found.rendered:
        raise BrowserError(f"Browser {action} target is not rendered; inspect again.")
    return found


def _locate_script(selector: str) -> str:
    return f"""(function __wesearchLocate() {{
  let found;
  try {{ found = [...document.querySelectorAll({json_dumps(selector)})]; }}
  catch (error) {{ return {{ valid: false, count: 0, rendered: false, x: 0, y: 0, tag: '', type: '', readonly: false, disabled: false }}; }}
  const el = found[0];
  if (found.length !== 1) return {{ valid: true, count: found.length, rendered: false, x: 0, y: 0, tag: '', type: '', readonly: false, disabled: false }};
  el.scrollIntoView({{ block: 'nearest', inline: 'nearest' }});
  if (typeof el.focus === 'function') el.focus();
  const box = el.getBoundingClientRect();
  const rendered = el.getClientRects().length > 0 && box.width > 0 && box.height > 0;
  return {{
    valid: true, count: 1, rendered,
    x: box.left + box.width / 2, y: box.top + box.height / 2,
    tag: el.tagName, type: el.getAttribute('type') || '',
    readonly: el.hasAttribute('readonly'), disabled: el.hasAttribute('disabled'),
  }};
}})()"""


def _grep_now(text: str, query: Query) -> str:
    """Return the lines of ``text`` that ``query`` selects, as Grep prints them."""
    try:
        lines = grep_text(text, query)
    except GrepError as error:
        raise ValueError(str(error)) from error
    return "\n".join(lines) or "(no matches)"


def _editable(*, tag: str, kind: str, readonly: bool, disabled: bool) -> bool:
    """Whether a control takes typed text: a writable text input or textarea."""
    return (
        tag in ("INPUT", "TEXTAREA")
        and not readonly
        and not disabled
        and kind in ("", "text", "search", "tel", "url", "email", "password", "number")
    )


def _tab(info: _TabInfo) -> BrowserTab:
    return BrowserTab(tab_id=info["tab"], url=info["url"], title=info["title"])


async def _control(
    tab: Tab,
    action: BrowserAction,
    selector: str,
    *,
    text: str,
    key: str,
    drag: _Drag,
) -> None:
    element = await _one(tab, selector)
    if action == "click":
        await element.scroll_into_view()
        await tab.mouse_click(*await _center(element, action))
    elif action == "fill":
        await _fill(tab, element, text)
    elif action == "drag":
        async with _drawn(tab):
            await _drag(tab, element, drag)
    else:
        name = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", key).upper()
        await element.send_keys(keys.SpecialKeys[name])


async def _one(tab: Tab, selector: str) -> Element:
    elements = await tab.query_selector_all(selector)
    if len(elements) != 1:
        raise BrowserError(
            "Browser selector must match exactly one element; inspect the tab again.",
        )
    return elements[0]


async def _center(element: Element, action: BrowserAction) -> tuple[float, float]:
    position = await element.get_position()
    if position is None:
        raise BrowserError(f"Browser {action} target is not rendered; inspect again.")
    return position.center


# A native HTML5 drag Chrome hands to the intercept, and then drops every later mouse
# move (measured, Chrome 158), so the path continues as drag events and ends in a
# ``drop``.
async def _drag(tab: Tab, element: Element, drag: _Drag, *, steps: int = 25) -> None:
    """Press ``element``, move along a path, release; trusted input, as a hand's."""
    await element.scroll_into_view()
    start = await _center(element, "drag")
    x, y = (
        await _center(await _one(tab, drag.to_selector), "drag")
        if drag.to_selector
        else start
    )
    end = (x + drag.dx, y + drag.dy)
    native = _NativeDrag()

    async def on_drag(event: cdp.input_.DragIntercepted) -> None:
        native.data = event.data

    register = cast(
        Callable[[type[object], Callable[..., object]], None],
        tab.add_handler,
    )
    remove = cast(
        Callable[[type[object], Callable[..., object]], None],
        tab.remove_handlers,
    )
    register(cdp.input_.DragIntercepted, on_drag)
    await tab.send(cdp.input_.set_intercept_drags(enabled=True))
    try:
        await tab.mouse_move(*start, steps=1)
        await tab.mouse_down(*start)
        # One jump to the end reads as a script: slider CAPTCHAs check the path.
        for i in range(1, steps + 1):
            point = (
                start[0] + (end[0] - start[0]) * i / steps,
                start[1] + (end[1] - start[1]) * i / steps,
            )
            await _drag_step(tab, point, native=native)
        if native.data is not None:
            await tab.send(
                cdp.input_.dispatch_drag_event("drop", *end, data=native.data),
            )
        await tab.mouse_up(*end)
    finally:
        await tab.send(cdp.input_.set_intercept_drags(enabled=False))
        remove(cdp.input_.DragIntercepted, on_drag)


async def _drag_step(
    tab: Tab,
    point: tuple[float, float],
    *,
    native: _NativeDrag,
) -> None:
    """Move the held mouse to ``point``, or the native drag once Chrome took it."""
    if native.data is None:
        # Chrome starts a native drag only for a move naming its held button;
        # zendriver's ``mouse_move`` names none.
        await tab.send(
            cdp.input_.dispatch_mouse_event(
                "mouseMoved",
                *point,
                button=cdp.input_.MouseButton.LEFT,
                buttons=1,
            ),
        )
        return
    if not native.entered:
        native.entered = True
        await tab.send(
            cdp.input_.dispatch_drag_event("dragEnter", *point, data=native.data),
        )
    await tab.send(cdp.input_.dispatch_drag_event("dragOver", *point, data=native.data))


async def _fill(tab: Tab, element: Element, text: str) -> None:
    if not _editable(
        tag=element.node_name,
        kind=cast(str, element.attrs.get("type", "")),
        readonly="readonly" in element.attrs,
        disabled="disabled" in element.attrs,
    ):
        raise BrowserError("Fill requires an editable text input or textarea.")
    await element.apply("(el) => el.select()")
    await element.send_keys(keys.SpecialKeys.BACKSPACE)
    await tab.send(cdp.input_.insert_text(text))


async def _grepped(text: str, query: Query) -> str:
    """Return :func:`_grep_now` of ``text`` off the event loop."""
    return await asyncio.to_thread(_grep_now, text, query)


async def _matches(tab: Tab, selector: str) -> _Snapshot:
    """Return each match's visible text, numbered, without the page's controls."""
    return _matched(cast(object, await tab.evaluate(_matches_script(selector))))


def _matched(evaluated: object) -> _Snapshot:
    """Return what :func:`_matches_script` evaluated to, as numbered text."""
    found = from_plain(evaluated, _Matches)
    if not found.valid:
        raise BrowserError("Browser selector is not valid CSS.")
    return _Snapshot(
        title=found.title,
        text="\n\n".join(f"[{i}] {text}" for i, text in enumerate(found.texts, 1)),
        elements=(),
    )


def _matches_script(selector: str) -> str:
    return f"""(() => {{
  let found;
  try {{ found = [...document.querySelectorAll({json_dumps(selector)})]; }}
  catch (error) {{ return {{ title: document.title, texts: [], valid: false }}; }}
  return {{ title: document.title, texts: found.map(el => el.innerText.trim()), valid: true }};
}})()"""


async def _scroll(tab: Tab) -> None:
    """Scroll down one screen; return once the page grows or two seconds pass."""
    await tab.evaluate(_scroll_script(), await_promise=True)


def _scroll_script() -> str:
    return r"""new Promise(resolve => {
  const height = document.documentElement.scrollHeight;
  window.scrollBy(0, Math.round(window.innerHeight * 0.9));
  let polls = 0;
  const poll = () => (document.documentElement.scrollHeight !== height || ++polls >= 8)
    ? resolve(null) : setTimeout(poll, 250);
  setTimeout(poll, 250);
})"""


async def _inspect(tab: Tab) -> _Snapshot:
    """Return the page's text and its visible controls."""
    return from_plain(cast(object, await tab.evaluate(_inspect_script())), _Snapshot)


def _inspect_script() -> str:
    return r"""(() => {
  const unique = s => document.querySelectorAll(s).length === 1;
  const named = node => {
    if (node.id && unique('#' + CSS.escape(node.id))) return '#' + CSS.escape(node.id);
    const tag = node.tagName.toLowerCase();
    for (const name of ['data-testid', 'aria-label', 'name', 'href']) {
      const value = node.getAttribute(name);
      const s = value && tag + '[' + name + '="' + CSS.escape(value) + '"]';
      if (s && unique(s)) return s;
    }
    return '';
  };
  const selector = el => {
    const own = named(el);
    if (own) return own;
    const path = [];
    for (let node = el; node && node.nodeType === 1; node = node.parentElement) {
      const anchor = node === el ? '' : named(node);
      if (anchor) { path.unshift(anchor); break; }
      const tag = node.tagName.toLowerCase();
      const siblings = node.parentElement ? [...node.parentElement.children].filter(x => x.tagName === node.tagName) : [node];
      path.unshift(tag + ':nth-of-type(' + (siblings.indexOf(node) + 1) + ')');
      if (unique(path.join(' > '))) break;
    }
    return path.join(' > ');
  };
  const elements = [...document.querySelectorAll('input:not([type=hidden]),textarea,select,button,a[href],[role=button],[role=checkbox],[contenteditable=true]')]
    .filter(el => el.getClientRects().length && getComputedStyle(el).visibility !== 'hidden')
    .map(el => ({
      selector: selector(el), tag: el.tagName.toLowerCase(),
      role: el.getAttribute('role') || '',
      label: (el.getAttribute('aria-label') || [...(el.labels || [])].map(x => x.innerText).join(' ') || el.getAttribute('placeholder') || (['INPUT', 'TEXTAREA'].includes(el.tagName) ? '' : el.innerText) || '').trim().slice(0, 300),
      kind: el.getAttribute('type') || '',
    }));
  const body = document.body ? document.body.cloneNode(true) : document.createElement('div');
  body.querySelectorAll('input,textarea,script,style,noscript').forEach(el => el.remove());
  return { title: document.title, text: body.textContent || '', elements };
})()"""


async def _screenshot(tab: Tab) -> bytes:
    async with _drawn(tab):
        image = await tab.screenshot_b64(format="png")
    try:
        return base64.b64decode(image, validate=True)
    except binascii.Error as error:
        raise BrowserError(
            "Browser screenshot failed: invalid image encoding.",
        ) from error


# Focus emulation makes a background tab read ``visible`` and run
# requestAnimationFrame, but once idle Chrome stops presenting its frames, and a
# screenshot or a held drag waits on one (measured, Chrome 159). A screencast has
# Chrome present them; selecting the tab would too, in front of the user.
@asynccontextmanager
async def _drawn(tab: Tab) -> AsyncGenerator[None]:
    """Have Chrome draw ``tab`` meanwhile, in the background too."""
    await tab.send(cdp.page.start_screencast(format_="jpeg"))
    try:
        yield
    finally:
        await tab.send(cdp.page.stop_screencast())


async def _ready(tab: Tab) -> None:
    ready = asyncio.Event()

    async def on_ready(event: object) -> None:
        del event
        ready.set()

    register = cast(
        Callable[[type[object], Callable[..., object]], None],
        tab.add_handler,
    )
    remove = cast(
        Callable[[type[object], Callable[..., object]], None],
        tab.remove_handlers,
    )
    register(cdp.page.DomContentEventFired, on_ready)
    try:
        if await tab.evaluate("document.readyState") not in ("interactive", "complete"):
            await ready.wait()
    finally:
        remove(cdp.page.DomContentEventFired, on_ready)


async def _live_tabs(chrome: Browser) -> dict[str, BrowserTab]:
    """Return each page tab as Chrome holds it, by id."""
    devtools = chrome.connection
    if devtools is None:
        raise BrowserError("The browser has no DevTools connection.")
    return {
        str(info.target_id): BrowserTab(
            tab_id=str(info.target_id),
            url=info.url,
            title=info.title,
        )
        for info in await devtools.send(cdp.target.get_targets())
        if info.type_ == "page"
    }


@dataclass(frozen=True, slots=True, kw_only=True)
class _Drag:
    to_selector: str
    dx: float
    dy: float


@dataclass(slots=True, kw_only=True)
class _NativeDrag:
    """A native drag Chrome intercepted, set from its event as the drag moves."""

    data: cdp.input_.DragData | None = None
    entered: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class _Snapshot:
    title: str
    text: str
    elements: tuple[BrowserElement, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class _Matches:
    title: str
    texts: tuple[str, ...]
    valid: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class _Call:
    """Runs extension operations under one action's deadline."""

    connected: ExtensionConnection
    deadline: float

    def __call__(self, op: str, **params: PlainTree) -> dict[str, PlainTree]:
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        return self.connected.call(
            op,
            {**params, "deadline_ms": round(left * 1000)},
            # Past the extension's own deadline, so it reports the timeout.
            timeout_sec=left + 5,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _Located:
    valid: bool
    count: int
    rendered: bool
    x: float
    y: float
    tag: str
    type: str
    readonly: bool
    disabled: bool


class _TabInfo(TypedDict):
    tab: str
    url: str
    title: str


class _Tabs(TypedDict):
    tabs: list[_TabInfo]
