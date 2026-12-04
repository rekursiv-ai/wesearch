"""Interact with tabs in wesearch's persistent headed or headless Chrome.

Calls share the fetch session's BrowserPool. Tabs belong to Chrome, survive
calls and session disconnects, and close only through an explicit close action.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, cast

import asyncio
import base64
import binascii
import math

from treekle import from_plain, json_dumps

from wesearch.fetch.common import pinned_host
from wesearch.fetch.fetch import egress_ip
from wesearch.fetch.gate import gated
from wesearch.fetch.session import default_session
from wesearch.fetch.transport import zendriver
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
    "scroll",
    "screenshot",
    "close",
    "mode",
]
BrowserMode = Literal["headed", "headless"]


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
    """Tabs, a bounded page inspection, or a PNG screenshot."""

    tab: BrowserTab | None = None
    tabs: tuple[BrowserTab, ...] = ()
    text: str = ""
    elements: tuple[BrowserElement, ...] = ()
    truncated: bool = False
    screenshot: bytes = b""
    mode: BrowserMode | None = None
    restarted: bool = False


def browser(
    action: BrowserAction,
    *,
    tab_id: str = "",
    url: str = "",
    selector: str = "",
    text: str = "",
    key: str = "",
    mode: BrowserMode | None = None,
    restart: bool = False,
    max_chars: int = 20_000,
    timeout_sec: float = 30,
    session: FetchSession | None = None,
) -> BrowserResult:
    """Interact with shared Chrome; change its mode only with restart consent.

    Args:
      action: List tabs, open or navigate a page, inspect it, click or fill a
        control, press a key, scroll down one screen, capture a screenshot,
        close a tab, or control mode.
      tab_id: Stable target id; required except for tabs, open, and mode.
      url: Public HTTP(S) destination; required for open/navigate only.
      selector: CSS selector; required for click/fill/press. For inspect/scroll,
        returns each match's numbered text instead of the page and its controls.
      text: Replacement field contents for fill, including an empty string.
      key: Enter, Tab, Escape, Backspace, Delete, or an Arrow key for press.
      mode: Headed or headless for the mode action; omitted reports actual mode.
      restart: Permit restarting shared Chrome to change mode. Tabs are restored
        best-effort; target ids and unsaved page state are invalidated.
      max_chars: Maximum inspected text length; must be positive.
      timeout_sec: Entire action deadline, including attachment and page loading.
      session: Existing fetch session; omitted uses wesearch's shared session.

    Returns:
      result: Stable tab identity and inspected controls, tab listing, or PNG bytes.

    Raises:
      ValueError: Arguments do not describe a valid action.
      BrowserError: Browser, target, element, or deadline failure.
      FetchError: An HTTP navigation failed.

    """
    _validate(
        action,
        tab_id=tab_id,
        url=url,
        selector=selector,
        text=text,
        key=key,
        mode=mode,
        restart=restart,
        max_chars=max_chars,
        timeout_sec=timeout_sec,
    )
    if url:
        pinned_host(url, allow_private_hosts=False)
    session = session or default_session()
    pool = zendriver.get_browser_pool(session)
    # A page load waits its turn at the site's gate, as every fetch does; a 429
    # or bot wall it meets locks the site for both.
    with (
        gated(url, egress=egress_ip(session), gate=session.gate)
        if url
        else nullcontext()
    ):
        try:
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
                    mode=mode,
                    restart=restart,
                    max_chars=max_chars,
                    timeout_sec=timeout_sec,
                ),
                # Let the action's timeout finish interception cleanup before this
                # waiter expires.
                timeout_sec=timeout_sec + 30,
            )
        except TimeoutError as error:
            raise BrowserError(
                f"Browser {action} timed out after {timeout_sec:g} seconds.",
            ) from error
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
    mode: BrowserMode | None,
    restart: bool,
    max_chars: int,
    timeout_sec: float,
) -> None:
    if (mode is not None or restart) and action != "mode":
        raise ValueError("mode and restart are accepted only for mode.")
    if restart and mode is None:
        raise ValueError("restart requires an explicit mode.")
    if bool(tab_id) != (action not in ("tabs", "open", "mode")):
        raise ValueError("tab_id is required only for actions on an existing tab.")
    if bool(url) != (action in ("open", "navigate")):
        raise ValueError("url is required only for open/navigate.")
    if action in ("click", "fill", "press") and not selector:
        raise ValueError("selector is required for click/fill/press.")
    if selector and action not in ("click", "fill", "press", "inspect", "scroll"):
        raise ValueError(
            "selector is accepted only for click/fill/press/inspect/scroll.",
        )
    if text and action != "fill":
        raise ValueError("text is accepted only for fill.")
    if (action == "press" and key not in _KEY_NAMES) or (action != "press" and key):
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
    mode: BrowserMode | None,
    restart: bool,
    max_chars: int,
    timeout_sec: float,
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
                    # A person watching the tab sees it, not a frozen blank.
                    live_tabs=pool.live_tabs,
                ) as guard:
                    if action in ("open", "navigate"):
                        await guard.navigate(url)
                    elif action in ("click", "fill", "press"):
                        await _control(tab, action, selector, text, key)
                    elif action == "scroll":
                        await tab.evaluate(_SCROLL, await_promise=True)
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
                        else from_plain(
                            cast(object, await tab.evaluate(_INSPECT)),
                            _Snapshot,
                        )
                    )
                    landed = await guard.page_url()
                    pinned_host(landed, allow_private_hosts=False)
                    return BrowserResult(
                        tab=BrowserTab(
                            tab_id=str(tab.target_id),
                            url=landed,
                            title=snapshot.title,
                        ),
                        text=snapshot.text[:max_chars],
                        elements=snapshot.elements,
                        truncated=len(snapshot.text) > max_chars,
                    )
            except BaseException:
                if action == "open":
                    await tab.close()
                raise
            finally:
                # This tab, newly in front, may hide one an earlier action left live.
                await pool.freeze_unseen(chrome, busy=str(tab.target_id))


async def _control(
    tab: Tab,
    action: BrowserAction,
    selector: str,
    text: str,
    key: str,
) -> None:
    elements = await tab.query_selector_all(selector)
    if len(elements) != 1:
        raise BrowserError(
            "Browser selector must match exactly one element; inspect the tab again.",
        )
    element = elements[0]
    if action == "click":
        await _click(tab, element)
    elif action == "fill":
        await _fill(tab, element, text)
    else:
        await element.send_keys(keys.SpecialKeys[_KEY_NAMES[key]])


# Not ``Element.click``: it flashes a dot on the page and clicks from a script,
# which pages read as ``isTrusted`` false.
async def _click(tab: Tab, element: Element) -> None:
    await element.scroll_into_view()
    position = await element.get_position()
    if position is None:
        raise BrowserError("Browser click target is not rendered; inspect again.")
    await tab.mouse_click(*position.center)


async def _fill(tab: Tab, element: Element, text: str) -> None:
    if (
        element.node_name not in ("INPUT", "TEXTAREA")
        or "readonly" in element.attrs
        or "disabled" in element.attrs
        or element.attrs.get("type", "")
        not in ("", "text", "search", "tel", "url", "email", "password", "number")
    ):
        raise BrowserError("Fill requires an editable text input or textarea.")
    # Not a select-all shortcut: Chrome binds it per OS, so either one leaves the
    # old text on some host.
    await element.apply("(el) => el.select()")
    await element.send_keys(keys.SpecialKeys.BACKSPACE)
    await tab.send(cdp.input_.insert_text(text))


async def _matches(tab: Tab, selector: str) -> _Snapshot:
    """Return each match's visible text, numbered, without the page's controls."""
    found = from_plain(
        cast(object, await tab.evaluate(_matches_script(selector))),
        _Matches,
    )
    if not found.valid:
        raise BrowserError("Browser selector is not valid CSS.")
    return _Snapshot(
        title=found.title,
        text="\n\n".join(f"[{i}] {text}" for i, text in enumerate(found.texts, 1)),
        elements=(),
    )


def _matches_script(selector: str) -> str:
    # The selector is model-written: it enters the page only as a JSON string.
    return f"""(() => {{
  let found;
  try {{ found = [...document.querySelectorAll({json_dumps(selector)})]; }}
  catch (error) {{ return {{ title: document.title, texts: [], valid: false }}; }}
  return {{ title: document.title, texts: found.map(el => el.innerText.trim()), valid: true }};
}})()"""


async def _screenshot(tab: Tab) -> bytes:
    try:
        return base64.b64decode(await tab.screenshot_b64(format="png"), validate=True)
    except binascii.Error as error:
        raise BrowserError(
            "Browser screenshot failed: invalid image encoding.",
        ) from error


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


# Not zendriver's ``Tab.url``: a long-lived connection's copy goes stale.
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
class _Snapshot:
    title: str
    text: str
    elements: tuple[BrowserElement, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class _Matches:
    title: str
    texts: tuple[str, ...]
    valid: bool


_KEY_NAMES: Final = MappingProxyType(
    {
        "Enter": "ENTER",
        "Tab": "TAB",
        "Escape": "ESCAPE",
        "Backspace": "BACKSPACE",
        "Delete": "DELETE",
        "ArrowLeft": "ARROW_LEFT",
        "ArrowRight": "ARROW_RIGHT",
        "ArrowUp": "ARROW_UP",
        "ArrowDown": "ARROW_DOWN",
    },
)


# Waits for the page to grow, not a fixed sleep: a feed fetches its next posts
# only after the scroll, and inspecting at once returns the old screen. Timers
# in a background tab fire at most once a second, so the cap is in polls.
_SCROLL: Final = r"""new Promise(resolve => {
  const height = document.documentElement.scrollHeight;
  window.scrollBy(0, Math.round(window.innerHeight * 0.9));
  let polls = 0;
  const poll = () => (document.documentElement.scrollHeight !== height || ++polls >= 8)
    ? resolve(null) : setTimeout(poll, 250);
  setTimeout(poll, 250);
})"""


_INSPECT: Final = r"""(() => {
  const unique = s => document.querySelectorAll(s).length === 1;
  // A page's own handle for a node -- id, test id, label, form name, link --
  // is short and survives a re-render; an nth-of-type path from <html> is neither.
  const named = node => {
    if (node.id && unique('#' + CSS.escape(node.id))) return '#' + CSS.escape(node.id);
    const tag = node.tagName.toLowerCase();
    for (const name of ['data-testid', 'aria-label', 'name', 'href']) {
      const value = node.getAttribute(name);
      const s = value && tag + '[' + name + '="' + value.replace(/["\\]/g, '\\$&') + '"]';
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
