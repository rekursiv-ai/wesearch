"""Fetch in a real headless Chrome, for pages behind JavaScript or a bot challenge.

One Chrome per profile serves every process on the host; each fetch runs in its
own tab, and the profile keeps Chrome's cookies.

Run ``webrowser URL`` to open URL in a visible Chrome on the same profile, to
see what a fetch saw, clear a block, or log in.
"""

# ruff: noqa: T201 -- Browser command lifecycle output.

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable, Coroutine, Generator, Mapping
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol, cast
from urllib.parse import urlparse, urlsplit, urlunsplit

import argparse
import asyncio
import contextlib
import fcntl
import logging
import math
import os
import re
import socket
import subprocess
import sys
import threading
import time

from treekle import from_plain

from wesearch.chrome.capture import chrome_executable, chrome_to_launch
from wesearch.fetch.challenge import (
    classify_challenge,
    classify_http_error,
    is_shell,
    redirects_soon,
)
from wesearch.fetch.common import ORIGIN_BOUND, cookie_header, origin, pinned_host
from wesearch.fetch.gate import challenged_urls, clear_host
from wesearch.fetch.session import default_session
from wesearch.fetch.types import FetchSession
from wesearch.lib.posix.systemd import Scoping
from wesearch.types.errors import FetchError
from wesearch.types.params import ignore, no_cookies


if TYPE_CHECKING:
    from concurrent.futures import Future

    from zendriver.core import connection, util
    from zendriver.core.browser import HTTPApi

    import zendriver

    from wesearch.fetch.gate import Gate
    from wesearch.types.params import HttpMethod
else:
    from wrapt import lazy_import

    zendriver = lazy_import("zendriver")  # 214ms.
    util = lazy_import("zendriver.core.util")
    connection = lazy_import("zendriver.core.connection")
    HTTPApi = lazy_import("zendriver.core.browser", "HTTPApi")


__all__ = [
    "BrowserPool",
    "BrowserUnavailableError",
    "fetch_zendriver",
    "freeze",
    "get_browser_pool",
    "guard_requests",
    "on_screen",
    "open_agent_tab",
    "open_window",
    "unwrap_viewer",
]

logger = logging.getLogger(__name__)

_AGENT_TAB: Final = "about:blank#wesearch-agent"

_launched: list[subprocess.Popen[bytes]] = []


class BrowserUnavailableError(OSError):
    """Chrome could not be launched or connected to on this host."""


def fetch_zendriver(
    url: str,
    *,
    method: HttpMethod = "GET",
    headers: Mapping[str, str | None] = MappingProxyType({}),
    body: bytes = b"",
    timeout_sec: float = 30.0,
    connect_timeout_sec: float = 10.0,
    max_redirects: int = 10,
    on_redirect: Callable[[str], None] = ignore,
    on_response: Callable[[int, dict[str, str], str], None] = ignore,
    allow_private_hosts: bool = False,
    session: FetchSession | None = None,
    cookies_for_host: Callable[[str], Mapping[str, str]] = no_cookies,
) -> bytes:
    """Load ``url`` in a real headless Chrome; return the rendered page.

    For pages that need JavaScript or a bot challenge solved. Slower than
    ``fetch_curl``: the first call launches Chrome, which later calls and
    processes reuse.

    Args:
      url: Fully-qualified URL.
      method: Must be ``GET``.
      headers: Sent over Chrome's own for the whole tab, so a ``User-Agent``
        replaces Chrome's on every subresource; a ``None`` value is ignored. A
        ``Cookie`` header's cookies are set in Chrome for ``url``.
      body: Must be empty.
      timeout_sec: Seconds allowed for the whole load.
      connect_timeout_sec: Ignored; Chrome connects on its own schedule.
      max_redirects: Redirects Chrome may follow; past it the load fails.
      on_redirect: Called with each redirect target; raise to stop.
      on_response: Called with ``(status, headers, url)`` for each page
        response; the last carries Chrome's cookies for where the page landed.
      allow_private_hosts: Allow loopback, private, and link-local addresses;
        leave ``False`` for any URL you did not write.
      session: The browser to reuse, and its Chrome profile; ``None`` uses the
        process's shared session.
      cookies_for_host: Ignored; Chrome sends its own cookies on a redirect.

    Returns:
      body: The rendered page, or the payload of a non-HTML response.

    Raises:
      ValueError: On a non-GET method or a body.
      FetchError: On a page status of 400 or more, or a failed load (status 0).
      BrowserUnavailableError: When Chrome cannot be launched or reached.

    """
    del connect_timeout_sec, cookies_for_host
    if method != "GET" or body:
        raise ValueError("The zendriver transport supports only a bodyless GET.")
    pinned_host(url, allow_private_hosts=allow_private_hosts)
    session = default_session() if session is None else session
    sent = {name: value for name, value in headers.items() if value is not None}
    cookie = cookie_header(sent, {})
    pairs = (pair.strip().partition("=") for pair in cookie.split(";"))
    pool = get_browser_pool(session)
    try:
        page = pool.run(
            _load(
                pool,
                url,
                profile_dir=session.profile_dir,
                headless=session.headless,
                headers={k: v for k, v in sent.items() if k.lower() != "cookie"},
                cookies={name: value for name, eq, value in pairs if eq and name},
                timeout_sec=timeout_sec,
                max_redirects=max_redirects,
                on_redirect=on_redirect,
                on_response=on_response,
                allow_private_hosts=allow_private_hosts,
            ),
            # Past ``_load``'s own timeout, so that one fires and closes the tab.
            timeout_sec=timeout_sec + 30,
        )
    except TimeoutError as error:
        raise FetchError(url, 0, {}, b"timed out") from error
    return page


def get_browser_pool(session: FetchSession) -> BrowserPool:
    """Return the session's browser pool, creating it once under its lock."""
    with session.lock:
        pool = session.browsers
        if not isinstance(pool, BrowserPool):
            pool = session.browsers = BrowserPool()
        return pool


@contextlib.asynccontextmanager
async def guard_requests(
    tab: zendriver.Tab,
    *,
    deadline: float,
    allow_private_hosts: bool = False,
    headers: Mapping[str, str] = MappingProxyType({}),
    initial_url: str = "",
    max_redirects: int = 10,
    on_redirect: Callable[[str], None] = ignore,
    live_tabs: set[str] | None = None,
) -> AsyncGenerator[_RequestGuard]:
    """Intercept requests for one operation without taking ownership of its tab.

    Policy refusals abort subresources and iframes locally; a refused page
    navigation fails the operation. The page is frozen after, so its timers
    cannot navigate it unguarded -- unless ``live_tabs`` is given and a person
    can see it (:func:`on_screen`), when its id goes in ``live_tabs`` instead.

    Args:
      tab: Tab whose actions the caller serializes.
      deadline: Absolute event-loop deadline for request replies, for the
        commit of a :meth:`_RequestGuard.navigate`, and for
        :meth:`_RequestGuard.page_url`.
      allow_private_hosts: Permit private addresses through the shared host policy.
      headers: Credentials to inject only on the initial URL's origin.
      initial_url: Original navigation URL, never inferred from event order.
      max_redirects: Maximum document hops away from the current URL.
      on_redirect: Callback before following each document hop; raising aborts it.
      live_tabs: Where to record the tab, left running, when a person can see
        it; ``None`` freezes it regardless.

    Yields:
      guard: Await ``drain()`` before trusting an action's successful output.

    Raises:
      ValueError: A request violates the shared host policy.
      TimeoutError: Request replies, a navigation's commit, a page-URL read, or
        bounded cleanup exceed their deadline.

    """
    guard = _RequestGuard(
        tab,
        deadline=deadline,
        allow_private_hosts=allow_private_hosts,
        headers=headers,
        initial_url=initial_url,
        max_redirects=max_redirects,
        on_redirect=on_redirect,
        live_tabs=live_tabs,
    )
    register = cast(
        Callable[[type[object], Callable[..., object]], None],
        tab.add_handler,
    )
    remove = cast(
        Callable[[type[object], Callable[..., object]], None],
        tab.remove_handlers,
    )
    register(zendriver.cdp.fetch.RequestPaused, guard.on_paused)
    register(zendriver.cdp.network.ResponseReceived, guard.on_document)
    register(zendriver.cdp.network.RequestWillBeSent, guard.on_document)
    register(zendriver.cdp.page.FrameNavigated, guard.on_navigated)
    try:
        async with asyncio.timeout_at(deadline):
            await tab.send(
                zendriver.cdp.fetch.enable(
                    patterns=[
                        zendriver.cdp.fetch.RequestPattern(
                            url_pattern="*",
                            request_stage=zendriver.cdp.fetch.RequestStage.REQUEST,
                        ),
                    ],
                ),
            )
            # After interception: a page an earlier guard froze resumes its timers.
            await tab.send(zendriver.cdp.page.set_web_lifecycle_state("active"))
            # ``active`` alone leaves a background tab drawing no frame (Chrome 158):
            # its requestAnimationFrame never fires, and no mouseMoved is answered.
            await tab.send(zendriver.cdp.emulation.set_focus_emulation_enabled(True))
        yield guard
        await guard.drain()
    finally:
        remove(zendriver.cdp.fetch.RequestPaused, guard.on_paused)
        remove(zendriver.cdp.network.ResponseReceived, guard.on_document)
        remove(zendriver.cdp.network.RequestWillBeSent, guard.on_document)
        remove(zendriver.cdp.page.FrameNavigated, guard.on_navigated)
        await guard.finish()


async def on_screen(tab: zendriver.Tab) -> bool:
    """Return whether a person can see ``tab``: Chrome is headed and it is in front.

    Measured on Chrome 158, headed and headless: only each window's front tab
    reads ``visible``. Read in an isolated world, since a page can redefine its
    own ``document.visibilityState``; and headless, no tab is seen.

    Args:
      tab: The tab.

    Returns:
      shown: ``False`` also when Chrome cannot say, so doubt freezes.

    """
    try:
        _, _, _, user_agent, _ = await tab.send(zendriver.cdp.browser.get_version())
        if "HeadlessChrome/" in user_agent:
            return False
        world = await tab.send(
            zendriver.cdp.page.create_isolated_world(
                zendriver.cdp.page.FrameId(str(tab.target_id)),
                world_name="wesearch",
            ),
        )
        shown, _ = await tab.send(
            zendriver.cdp.runtime.evaluate(
                "document.visibilityState",
                context_id=world,
                return_by_value=True,
            ),
        )
    except connection.ProtocolException:
        return False
    return cast(object, shown.value) == "visible"


async def freeze(tab: zendriver.Tab) -> None:
    """Stop ``tab``'s page running, so its timers cannot navigate it unguarded.

    Chrome thaws it again when a person switches to it (measured, Chrome 158).

    Args:
      tab: The tab.

    Raises:
      ProtocolException: Chrome refused for a reason other than having no page.

    """
    try:
        await tab.send(zendriver.cdp.page.set_web_lifecycle_state("frozen"))
    except connection.ProtocolException as error:
        # `zendriver` appends the command to Chrome's message.
        if not str(error).startswith("Not attached to an active page"):
            raise


async def open_agent_tab(browser: zendriver.Browser) -> zendriver.Tab:
    """Open a background tab that :func:`open_window` knows is an agent's.

    A site loaded in a user's tab is unlocked; one loaded in an agent's is not,
    or a blocked fetch would lift its own block.

    Args:
      browser: The connected Chrome.

    Returns:
      tab: The new tab, at ``about:blank#wesearch-agent``.

    """
    devtools = browser.connection
    if devtools is None:
        raise BrowserUnavailableError("The browser has no DevTools connection.")
    # Browser.get always selects the new tab, even in a shared visible window.
    create = zendriver.cdp.target.create_target
    try:
        target_id = await devtools.send(create(_AGENT_TAB, background=True))
    except connection.ProtocolException as error:
        if "no browser is open" not in str(error):
            raise
        target_id = await devtools.send(
            create(_AGENT_TAB, background=True, new_window=True),
        )
    # Chrome may announce about:blank before the agent marker commits.
    try:
        async with asyncio.timeout_at(asyncio.get_running_loop().time() + 10):
            while True:
                await browser.update_targets()
                for tab in browser.tabs:
                    if tab.target_id == target_id and tab.url == _AGENT_TAB:
                        return tab
                await browser.wait(0.05)
    except BaseException:
        with contextlib.suppress(Exception):
            async with asyncio.timeout(1):
                await devtools.send(zendriver.cdp.target.close_target(target_id))
        raise


def open_window(url: str, *, profile_dir: Path, gate: Gate) -> None:
    """Open ``url`` in a visible Chrome on ``profile_dir``; block until it closes.

    Replaces the profile's headless Chrome; fetches meanwhile run in this
    window. Each site a bot challenge locked opens in its own tab, and each site
    you load is unlocked. Cookies you set (a login) persist for later fetches,
    under Chrome's fixed mock key rather than the keychain's: anyone who can read
    ``profile_dir`` can read them.

    Args:
      url: The page to open.
      profile_dir: Chrome profile, e.g. :attr:`FetchSession.profile_dir`.
      gate: The locks to show and lift, e.g. :attr:`FetchSession.gate`.

    """
    pool = BrowserPool()
    try:
        _show_window(pool, url, profile_dir=profile_dir, gate=gate)
    except BaseException:
        # A failed shutdown must not replace the error that ended the window.
        try:
            pool.shutdown()
        except Exception:
            logger.warning(
                "browser pool shutdown failed during interruption",
                exc_info=True,
            )
        raise
    pool.shutdown()


def unwrap_viewer(
    page: str,
    *,
    # Chrome's JSON formatter mounts empty divs after the </pre>.
    viewer: re.Pattern[str] = re.compile(
        r"^<html[^>]*>\s*<head>.*?color-scheme.*?</head>\s*"
        r"<body[^>]*>\s*<pre[^>]*>(?P<payload>.*)</pre>"
        r"(?:\s*<div[^>]*></div>)*\s*</body>\s*</html>$",
        re.DOTALL | re.IGNORECASE,
    ),
) -> str:
    """Return the payload Chrome wraps a non-HTML response in, else ``page``."""
    match = viewer.match(page.strip())
    return unescape(match["payload"]) if match else page


class BrowserPool:
    """Connections to shared Chromes, one per profile, on one event-loop thread.

    Shutting down disconnects; Chrome stays up for other processes.
    """

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._browsers: dict[str, zendriver.Browser] = {}
        self._connect_lock = asyncio.Lock()
        self.targets_lock = asyncio.Lock()
        self._tab_locks: dict[str, asyncio.Lock] = {}
        self.live_tabs: set[str] = set()
        """Tabs an action left running because a person could see them."""
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="loop-web-browser",
            daemon=True,
        )
        self._thread.start()

    def tab_lock(self, tab_id: str) -> asyncio.Lock:
        """Return the lock serializing actions on ``tab_id`` on the pool's loop."""
        return self._tab_locks.setdefault(tab_id, asyncio.Lock())

    async def freeze_unseen(self, browser: zendriver.Browser, *, busy: str) -> None:
        """Freeze each tab left running that no person sees any more.

        A newer tab in front, or a person switching away, hides one; else it
        would run unguarded until its next action.

        Args:
          browser: The connection the tabs were acted on through.
          busy: The tab the caller holds; its own action decides it.

        """
        for tab_id in sorted(self.live_tabs - {busy}):
            lock = self.tab_lock(tab_id)
            if lock.locked():
                continue
            async with lock:
                tab = next(
                    (t for t in browser.tabs if str(t.target_id) == tab_id),
                    None,
                )
                if tab is not None and await on_screen(tab):
                    continue
                if tab is not None:
                    await freeze(tab)
                self.live_tabs.discard(tab_id)

    def run[T](
        self,
        coro: Coroutine[object, object, T],
        *,
        timeout_sec: float = 0,
    ) -> T:
        """Run ``coro`` on the pool's loop; return its result.

        Args:
          coro: The coroutine.
          timeout_sec: Longest wait; ``0`` waits forever. A coroutine with its
            own timeout still needs one: a stopped loop never runs it.

        Returns:
          result: What ``coro`` returned.

        Raises:
          TimeoutError: If the wait exceeds ``timeout_sec``.

        """
        future: Future[T] = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=timeout_sec or None)
        except BaseException:
            future.cancel()
            raise

    async def browser(self, profile_dir: Path, *, headless: bool) -> zendriver.Browser:
        """Return a live connection to the Chrome on ``profile_dir``, launching one.

        Args:
          profile_dir: Chrome profile.
          headless: Launch mode, if no Chrome runs on the profile yet.

        Returns:
          browser: The connection.

        Raises:
          BrowserUnavailableError: When Chrome cannot be launched or attached.

        """
        key = str(profile_dir.resolve())  # noqa: ASYNC240 -- The browser driver owns the blocking operation on its dedicated worker.
        async with self._connect_lock:
            with self._lock:
                existing = self._browsers.get(key)
            # Not ``Browser.stopped``: it reads a process handle an attached
            # connection lacks.
            live = (
                existing is not None
                and (devtools := existing.connection) is not None
                and not devtools.closed
                and devtools.listener is not None
                and devtools.listener.running
            )
            if existing is not None and live:
                return existing
            port = await asyncio.to_thread(
                _shared_chrome,
                profile_dir,
                headless=headless,
            )
            try:
                connected = await _attach(port, profile_dir=profile_dir)
            except Exception as error:
                raise BrowserUnavailableError(
                    f"Could not attach to Chrome on DevTools port {port}: {error}",
                ) from error
            with self._lock:
                self._browsers[key] = connected
            return connected

    async def mode(
        self,
        profile_dir: Path,
        *,
        headless: bool | None,
        restart: bool,
    ) -> tuple[bool, bool]:
        """Report or change Chrome's actual mode with explicit restart consent.

        A mode change interrupts shared tabs. Profile data persists, but page
        state and target ids do not; Chrome restores its last session best-effort.
        Cancellation waits for the transition to release the shared launch lock.

        Args:
          profile_dir: Shared Chrome profile.
          headless: Desired mode; None only reports the running mode.
          restart: Consent to interrupt Chrome when its mode differs.

        Returns:
          headless: Actual Chrome mode.
          restarted: Whether an existing Chrome was replaced.

        """
        async with self._connect_lock:
            transition = asyncio.create_task(
                asyncio.to_thread(
                    _switch_mode,
                    self,
                    profile_dir,
                    headless=headless,
                    restart=restart,
                ),
            )
            try:
                return await asyncio.shield(transition)
            except asyncio.CancelledError:
                await asyncio.shield(transition)
                raise

    def shutdown(self, *, budget_sec: float = 5.0, stop_launched: bool = False) -> None:
        """Disconnect from every Chrome and stop the loop thread.

        Args:
          budget_sec: Seconds allowed for all disconnects together.
          stop_launched: Also stop every Chrome this process launched, though
            other processes may use it; for test teardown.

        Raises:
          Exception: The loop's close failed, raised after every launched Chrome
            was stopped.

        """
        try:
            if not self._loop.is_closed():
                self._close_loop(budget_sec=budget_sec)
        finally:
            while stop_launched and _launched:
                process = _launched.pop()
                with contextlib.suppress(OSError):
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    def _close_loop(self, *, budget_sec: float) -> None:
        """Disconnect every browser within ``budget_sec``, then stop the loop thread."""
        with self._lock:
            browsers = list(self._browsers.values())
            self._browsers.clear()
        deadline = time.monotonic() + budget_sec
        for browser in browsers:
            remaining = deadline - time.monotonic()
            devtools = browser.connection
            if remaining <= 0 or devtools is None:
                continue
            if self.live_tabs:
                try:
                    self.run(self._freeze_live(browser), timeout_sec=remaining)
                except Exception:
                    logger.warning(
                        "freezing live tabs failed during shutdown",
                        exc_info=True,
                    )
                remaining = deadline - time.monotonic()
            # Not ``Browser.stop``: it closes Chrome for every attached process.
            try:
                self.run(devtools.aclose(), timeout_sec=remaining)
            except Exception:
                logger.warning(
                    "browser disconnect failed during shutdown",
                    exc_info=True,
                )
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()
        self._tab_locks.clear()
        # Zendriver's asyncio_atexit makes ``close`` run the loop, which fails on
        # a thread with a loop of its own running, as a caller's often has. At
        # interpreter exit no loop runs, and Python has shut down its executors.
        with asyncio.Runner(loop_factory=lambda: self._loop) as runner:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return
            with ThreadPoolExecutor(thread_name_prefix="loop-web-close") as closer:
                closer.submit(runner.close).result()

    async def _freeze_live(self, browser: zendriver.Browser) -> None:
        """Freeze every tab this process left running, seen or not."""
        for tab in browser.tabs:
            if str(tab.target_id) in self.live_tabs:
                await freeze(tab)
                self.live_tabs.discard(str(tab.target_id))

    def _run_loop(self) -> None:
        """Run the pool's loop until :meth:`shutdown`."""
        self._loop.run_forever()


def main() -> int:
    """Open a URL in a visible Chrome on the fetch profile.

    Returns:
      code: The process exit code, ``0``.

    """
    parser = argparse.ArgumentParser(
        prog="webrowser",
        description=(
            "Open a URL in a visible Chrome on the profile the zendriver "
            "transport fetches with, to see what a fetch saw or to log in. "
            "Cookies you set persist for later fetches, readable by anyone who can "
            "read the profile directory. Close the window when done."
        ),
        # Placeholders: a real site here would be a recipe for getting past it.
        epilog=(
            "Examples:\n"
            "  webrowser https://the-site-that-failed.example/\n"
            "  webrowser https://login.example/  # seat a session cookie\n"
            "  webrowser # opens blank; navigate by hand"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(_Flags, parser.parse_args())
    session = FetchSession()
    print(
        f"Opening {flags.url} in Chrome on {session.profile_dir} -- close the window"
        " when done.",
    )
    open_window(flags.url, profile_dir=session.profile_dir, gate=session.gate)
    print("Window closed.")
    return 0


async def _load(
    pool: BrowserPool,
    url: str,
    *,
    profile_dir: Path,
    headless: bool,
    headers: dict[str, str],
    cookies: dict[str, str],
    timeout_sec: float,
    max_redirects: int,
    on_redirect: Callable[[str], None],
    on_response: Callable[[int, dict[str, str], str], None],
    allow_private_hosts: bool,
    shell_wait_sec: float = 5.0,
    shell_poll_sec: float = 0.25,
) -> bytes:
    """Load ``url`` in a new tab, closed after; report and return its page."""
    loop = asyncio.get_running_loop()
    request_deadline = loop.time() + timeout_sec
    try:
        async with asyncio.timeout(timeout_sec):
            browser = await pool.browser(profile_dir, headless=headless)
    except TimeoutError as error:
        # Not a timed-out page: callers fall back only from an absent browser, and
        # the launch goes on for the next call.
        raise BrowserUnavailableError(
            f"Chrome was still starting after {timeout_sec:g}s.",
        ) from error
    async with asyncio.timeout_at(request_deadline):
        devtools = browser.connection
        if devtools is None:
            raise BrowserUnavailableError("The browser has no DevTools connection.")
        # CookieJar borrows an arbitrary page, which another fetch can close.
        if cookies:
            await devtools.send(
                zendriver.cdp.storage.set_cookies(
                    [
                        zendriver.cdp.network.CookieParam(
                            name=name,
                            value=value,
                            url=url,
                        )
                        for name, value in cookies.items()
                    ],
                ),
            )
        tab = await open_agent_tab(browser)
        async with contextlib.AsyncExitStack() as stack:
            stack.push_async_callback(_close_tab, tab)
            guard = await stack.enter_async_context(
                guard_requests(
                    tab,
                    deadline=request_deadline,
                    allow_private_hosts=allow_private_hosts,
                    headers=headers,
                    initial_url=url,
                    max_redirects=max_redirects,
                    on_redirect=on_redirect,
                ),
            )
            # Tab-wide headers reach cross-origin resources; credentials must not.
            ambient = {
                k: v for k, v in headers.items() if k.lower() not in ORIGIN_BOUND
            }
            if ambient:
                await tab.send(
                    zendriver.cdp.network.set_extra_http_headers(
                        zendriver.cdp.network.Headers(ambient),
                    ),
                )
            error_page = await guard.navigate(url)
            # zendriver's own 10s default would cut short a load with more budget.
            await tab.wait_for_ready_state(
                "complete",
                timeout=math.ceil(request_deadline - loop.time()),
            )
            # A challenge's script, and a meta refresh (Google's enablejs page,
            # PyTorch's docs), load the real page after their own load completes;
            # mid-parse that page is an empty <head>, so wait for its ready state
            # too. Half the budget, so a page still walled returns its wall, not a
            # timeout. ``on_success_body``: a rendered page's CAPTCHA widget (a
            # login form's) is not a wall.
            deadline = loop.time() + timeout_sec / 2
            shell_deadline = loop.time() + shell_wait_sec
            while True:
                # Before the read: a navigation between read and wait must count.
                seen = guard.commits
                page = await tab.get_content()
                payload = unwrap_viewer(page)
                remaining = deadline - loop.time()
                walled = classify_challenge(
                    payload,
                    on_success_body=True,
                ) is not None or redirects_soon(page)
                # Ready state "complete" can come before an app's scripts fill the
                # page in place, with no navigation to wait on; not Chrome's own
                # error page.
                filling = (
                    not walled
                    and not error_page
                    and is_shell(payload.encode())
                    and loop.time() < shell_deadline
                )
                if remaining <= 0 or not (walled or filling):
                    break
                if filling:
                    await asyncio.sleep(
                        shell_poll_sec,
                    )  # house-ignore[sleep] -- A remote render signals no end.
                    continue
                try:
                    await asyncio.wait_for(
                        guard.wait_for_commit(after=seen),
                        timeout=remaining,
                    )
                    left = max(deadline - loop.time(), 0.0)
                    await asyncio.wait_for(
                        tab.wait_for_ready_state("complete", timeout=math.ceil(left)),
                        timeout=left,
                    )
                except TimeoutError:
                    page = await tab.get_content()
                    break
            landed = await guard.page_url() or url
            host = urlparse(landed).hostname or ""
            jar = {
                cookie.name: cookie.value or ""
                for cookie in await devtools.send(zendriver.cdp.storage.get_cookies())
                if (domain := cookie.domain.removeprefix("."))
                and (host == domain or host.endswith(f".{domain}"))
            }
            await guard.drain()
    pages = guard.responses
    status, received, _ = pages[-1] if pages else (200, {}, landed)
    if jar:
        received = {
            **received,
            "set-cookie": "\n".join(f"{k}={v}" for k, v in jar.items()),
        }
    for hop_status, hop_headers, hop_url in pages[:-1]:
        on_response(hop_status, hop_headers, hop_url)
    on_response(status, received, landed)
    content = unwrap_viewer(page).encode()
    if status >= 400:
        raise classify_http_error(landed, status, received, content)
    return content


async def _close_tab(tab: zendriver.Tab) -> None:
    """Close a fetch-owned tab without replacing the load's result or error."""
    closing = asyncio.ensure_future(tab.close())
    try:
        async with asyncio.timeout(5.0):
            await asyncio.shield(closing)
    except TimeoutError:
        closing.cancel()
        await asyncio.gather(asyncio.shield(closing), return_exceptions=True)
        logger.debug("tab close timed out; abandoning the tab")
    except Exception:
        logger.debug("tab close failed; abandoning the tab", exc_info=True)


def _with_credentials(
    event: zendriver.cdp.fetch.RequestPaused,
    credentials: dict[str, str],
) -> object:
    """Return the command continuing ``event``'s request with ``credentials``."""
    replaced = {name.lower() for name in credentials}
    kept = {
        k: v
        for k, v in from_plain(event.request.headers, dict[str, str]).items()
        if k.lower() not in replaced
    }
    return zendriver.cdp.fetch.continue_request(
        event.request_id,
        headers=[
            zendriver.cdp.fetch.HeaderEntry(name=k, value=v)
            for k, v in (kept | credentials).items()
        ],
    )


def _wire_url(url: str) -> str:
    """Return ``url`` as it goes on the wire: no fragment, path never empty."""
    parts = urlsplit(url)
    return urlunsplit(parts._replace(fragment="", path=parts.path or "/"))


@contextlib.contextmanager
def _launch_lock(profile_dir: Path) -> Generator[None]:
    """Hold the host-wide lock serializing Chrome launches on ``profile_dir``."""
    profile_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = profile_dir.parent / f".{profile_dir.name}.launch.lock"
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def _devtools_port(
    profile_dir: Path,
    *,
    proc_root: Path = Path("/proc"),
    platform: str = sys.platform,
) -> int | None:
    """Return the DevTools port of the Chrome owning ``profile_dir``, if any."""
    lock_dir = profile_dir
    if (
        platform.startswith("linux")
        and not (profile_dir / "SingletonLock").is_symlink()
    ):
        lock_dir = _namespace_profile(profile_dir, proc_root=proc_root)
    try:
        owner = (lock_dir / "SingletonLock").readlink()
        pid = int(str(owner).rsplit("-", 1)[1])
        command_file = proc_root / str(pid) / "cmdline"
        if command_file.is_file() or platform != "darwin":
            command = command_file.read_bytes().replace(b"\0", b" ").decode()
        else:
            ps = subprocess.run(  # noqa: S603 -- PID is parsed as an integer.
                ["/bin/ps", "-p", str(pid), "-o", "command="],
                capture_output=True,
                text=True,
                check=False,
            )
            if ps.returncode:
                return None
            command = ps.stdout
    except (IndexError, OSError, ValueError):
        return None

    def flag(marker: str) -> str:
        return command.partition(marker)[2].partition(" --")[0].strip()

    owner_profile = flag("--user-data-dir=")
    if not owner_profile or Path(owner_profile).resolve() != profile_dir.resolve():
        return None
    try:
        port = int(flag("--remote-debugging-port=").split()[0])
        return port or int((lock_dir / "DevToolsActivePort").read_text().split()[0])
    except (FileNotFoundError, IndexError, ValueError):
        return None


def _namespace_profile(profile_dir: Path, *, proc_root: Path) -> Path:
    """Locate a profile hidden by its owner's private mount namespace."""
    # Snap's private /tmp hides SingletonLock from the host, causing duplicate launches.
    relative = profile_dir.resolve().relative_to("/")
    for process in proc_root.glob("[0-9]*"):
        candidate = process / "root" / relative
        try:
            owner = (candidate / "SingletonLock").readlink()
        except OSError:
            continue
        if str(owner).rsplit("-", 1)[-1] == process.name:
            return candidate
    return profile_dir


def _port_answers(port: int) -> bool:
    """Whether something accepts connections on the DevTools ``port``."""
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
    except OSError:
        return False
    return True


# `zendriver` hides a headless Chrome's ``HeadlessChrome`` token, and keeps its client
# hints, only on a connection whose config says headless; attached without, every page
# and request names the browser headless. The executable is passed because zendriver
# otherwise searches for one even to attach; attaching launches nothing.
async def _attach(port: int, *, profile_dir: Path) -> zendriver.Browser:
    """Connect to the Chrome on DevTools ``port``, which runs on ``profile_dir``."""
    return await zendriver.start(
        host="127.0.0.1",
        port=port,
        headless=await _read_mode(port),
        user_data_dir=profile_dir,
        browser_executable_path=chrome_executable(),
        browser_connection_timeout=0.5,
        browser_connection_max_tries=6,
    )


async def _close_chrome(port: int, *, profile_dir: Path) -> None:
    """Stop the Chrome on DevTools ``port`` and wait until it is gone."""
    browser = await _attach(port, profile_dir=profile_dir)
    await browser.stop()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if not await asyncio.to_thread(_port_answers, port):
            return
        await asyncio.sleep(0.05)  # house-ignore[sleep] -- Only the port shows it.
    raise BrowserUnavailableError(f"Chrome on DevTools port {port} did not close.")


def _show_window(pool: BrowserPool, url: str, *, profile_dir: Path, gate: Gate) -> None:
    """Run :func:`open_window` on ``pool``; stop its Chrome if interrupted."""
    pool.run(pool.mode(profile_dir, headless=False, restart=True))
    browser = pool.run(pool.browser(profile_dir, headless=False))
    try:
        visited = pool.run(_watch_window(url, browser, gate=gate))
    except BaseException:
        try:
            port = browser.config.port
            assert isinstance(port, int)
            pool.run(_close_chrome(port, profile_dir=profile_dir), timeout_sec=30)
        except Exception:
            logger.warning("browser stop failed during interruption", exc_info=True)
        raise
    # Again at close: an agent may have relocked a site meanwhile.
    for host in visited:
        clear_host(host, gate=gate)


async def _watch_window(
    url: str,
    browser: zendriver.Browser,
    *,
    gate: Gate,
) -> set[str]:
    """Show ``url`` and each locked site until closed; return the hosts loaded."""
    devtools = browser.connection
    if devtools is None:
        raise BrowserUnavailableError("The visible Chrome has no DevTools connection.")
    # Agent fetches run in this window too; a blocked one must not unlock its
    # own block. Agent tabs open at ``about:blank#wesearch-agent``, and tabs
    # they open are theirs.
    agent_tabs: set[str] = set()
    current: dict[str, str] = {}
    visited: set[str] = set()

    async def on_target(event: object, *_unused: object) -> None:
        if not isinstance(
            event,
            zendriver.cdp.target.TargetCreated | zendriver.cdp.target.TargetInfoChanged,
        ):
            return
        info = event.target_info
        if info.type_ != "page" or info.target_id in agent_tabs:
            return
        if info.url == _AGENT_TAB or info.opener_id in agent_tabs:
            agent_tabs.add(info.target_id)
            return
        # Re-fired as the title changes; only a new URL is a visit.
        if current.get(info.target_id) == info.url:
            return
        current[info.target_id] = info.url
        parsed = urlparse(info.url)
        if parsed.scheme in ("http", "https") and parsed.hostname is not None:
            visited.add(parsed.hostname)
            await asyncio.to_thread(clear_host, parsed.hostname, gate=gate)

    register = cast(
        Callable[[type[object], Callable[..., object]], None],
        devtools.add_handler,
    )
    register(zendriver.cdp.target.TargetCreated, on_target)
    register(zendriver.cdp.target.TargetInfoChanged, on_target)
    listener = devtools.listener
    if (
        devtools.closed
        or listener is None
        or listener.task is None
        or listener.task.done()
    ):
        return visited
    opening = asyncio.create_task(_open_window_pages(url, browser, gate=gate))
    try:
        # Tab.get can remain in its idle wait after Chrome has closed.
        await asyncio.wait(
            {opening, listener.task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if opening.done():
            opening.result()
        await asyncio.shield(listener.task)
    finally:
        opening.cancel()
        await asyncio.gather(opening, return_exceptions=True)
    return visited


async def _open_window_pages(
    url: str,
    browser: zendriver.Browser,
    *,
    gate: Gate,
) -> None:
    locked = [page for page in challenged_urls(gate=gate) if page != url]
    for page in (url, *locked):
        try:
            tab = await _new_tab(browser, "about:blank")
            await tab.get(page)
        except Exception:
            logger.warning("could not open %s", page, exc_info=True)


def _switch_mode(
    pool: BrowserPool,
    profile_dir: Path,
    *,
    headless: bool | None,
    restart: bool,
) -> tuple[bool, bool]:
    with _launch_lock(profile_dir):
        port = _devtools_port(profile_dir)
        if port is None or not _port_answers(port):
            desired = True if headless is None else headless
            _start_shared_chrome(profile_dir, headless=desired)
            return desired, False
        # A cold Chrome accepts connections up to 6s before it first answers one.
        actual = pool.run(_read_mode(port), timeout_sec=15)
        if headless is None or actual == headless:
            return actual, False
        if not restart:
            raise BrowserUnavailableError(
                "Changing shared Chrome mode requires restart=True; tabs will be interrupted.",
            )
        pool.run(_close_chrome(port, profile_dir=profile_dir), timeout_sec=15)
        _start_shared_chrome(profile_dir, headless=headless, restore_session=True)
        return headless, True


async def _read_mode(port: int) -> bool:
    """Whether the Chrome on DevTools ``port`` runs headless."""
    version = from_plain(
        cast(object, await HTTPApi(("127.0.0.1", port)).get("version")),
        dict[str, str],
    )
    return "HeadlessChrome/" in version["User-Agent"]


def _shared_chrome(profile_dir: Path, *, headless: bool) -> int:
    """Return the DevTools port of the Chrome on ``profile_dir``, launching one."""
    with _launch_lock(profile_dir):
        port = _devtools_port(profile_dir)
        if port is not None and _port_answers(port):
            return port
        return _start_shared_chrome(profile_dir, headless=headless)


def _start_shared_chrome(
    profile_dir: Path,
    *,
    headless: bool,
    restore_session: bool = False,
    error_lines: int = 2,
    platform: str = sys.platform,
) -> int:
    """Launch Chrome while the caller holds the profile launch lock."""
    profile_dir.mkdir(parents=True, exist_ok=True)
    (profile_dir / "DevToolsActivePort").unlink(missing_ok=True)
    executable = chrome_to_launch(platform=platform)
    if executable is None:
        raise BrowserUnavailableError(
            "No Chrome found; install Google Chrome or a non-snap Chromium.",
        )
    port = util.free_port()
    config = zendriver.Config(
        port=port,
        headless=headless,
        user_data_dir=str(profile_dir),
        browser_executable_path=executable,
        browser_args=[
            # Every launch, whichever Chrome was found: on macOS a profile's Safe
            # Storage key otherwise comes from the login keychain, whose dialog pops
            # on the user's screen (Chrome for Testing; stock Chrome on a test
            # profile, 2026-12-03) and stalls startup. zendriver's defaults already
            # pass --password-store=basic, the same for Linux's keyring. The cost,
            # Chrome for Testing's all along: the profile's cookies, a webrowser
            # login's included, sit under a fixed key anyone with the directory has.
            "--use-mock-keychain",
        ],
        host="127.0.0.1",
        # Headless Chrome otherwise reports an 800x600 screen, which no desktop has.
        screen=zendriver.Screen(1920, 1080),
    )
    # A file, not a pipe: the detached Chrome outlives this process, and a pipe
    # nobody drains would block it once full.
    log = profile_dir.parent / f".{profile_dir.name}.chrome.log"
    try:
        with log.open("wb") as stderr:
            # Port zero exposes navigator.webdriver even in headed Chrome. Chrome moves
            # only its main process out of the launcher's scope, so stopping that scope
            # (a closed terminal) would kill the zygote, GPU and renderers left in it.
            process = subprocess.Popen(  # noqa: S603 -- argv is zendriver's own launch config.
                Scoping().argv(
                    [
                        str(config.browser_executable_path),
                        *config(),
                        *(
                            ["--restore-last-session"]
                            if restore_session
                            else ["about:blank"]
                        ),
                    ],
                ),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr,
                start_new_session=True,
            )
    except OSError as error:
        raise BrowserUnavailableError(f"Could not launch Chrome: {error}") from error
    _launched.append(process)
    # Paging Chrome in from a cold disk took fresh CI runners up to 24s, against
    # 0.2s warm, and a kill makes the next launch pay most of that again. Callers
    # stop waiting at their own deadlines; this bound only frees the launch lock
    # from a Chrome that will never answer.
    budget_sec = 60
    deadline = time.monotonic() + budget_sec
    while time.monotonic() < deadline:
        if process.poll() is not None:
            said = log.read_text(errors="replace").strip().splitlines()[-error_lines:]
            raise BrowserUnavailableError(
                f"Could not launch Chrome: it exited with code {process.returncode}"
                + (f": {chr(10).join(said)}" if said else "."),
            )
        if _port_answers(port):
            return port
        time.sleep(0.05)  # house-ignore[sleep] -- Only the DevTools port shows it up.
    process.kill()
    process.wait()
    raise BrowserUnavailableError(
        f"Could not launch Chrome: DevTools did not come up in {budget_sec}s.",
    )


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "url",
        nargs="?",
        default="about:blank",
        help="The URL to open; omit for a blank page.",
    )


class _Flags(Protocol):
    url: str


class _RequestGuard:
    """Track intercepted replies and surface their first failure to the caller."""

    def __init__(
        self,
        tab: zendriver.Tab,
        *,
        deadline: float,
        allow_private_hosts: bool,
        headers: Mapping[str, str],
        initial_url: str,
        max_redirects: int,
        on_redirect: Callable[[str], None],
        live_tabs: set[str] | None,
    ) -> None:
        self._tab = tab
        self._deadline = deadline
        self._live_tabs = live_tabs
        self._allow_private_hosts = allow_private_hosts
        self._credentials = {
            k: v for k, v in headers.items() if k.lower() in ORIGIN_BOUND
        }
        self._initial_url = initial_url
        self._position = initial_url
        self._followed = 0
        self._max_redirects = max_redirects
        self._on_redirect = on_redirect
        self._tasks: set[asyncio.Task[object]] = set()
        self._unchecked: set[zendriver.cdp.fetch.RequestId] = set()
        self._errors: list[Exception] = []
        self._finished = False
        self.responses: list[tuple[int, dict[str, str], str]] = []
        self._answered = False  # pragma: no mutate[truthiness] -- Read as a bool.
        self._budget_spent = False  # pragma: no mutate[truthiness] -- Read as a bool.
        self._committed: set[str] = set()
        self._commits = 0
        self._commit = asyncio.Event()

    @property
    def commits(self) -> int:
        """Main-frame commits this guard has seen."""
        return self._commits

    async def wait_for_commit(self, *, after: int) -> None:
        """Return once more than ``after`` main-frame commits have been seen."""
        while self._commits <= after:
            self._commit.clear()
            await self._commit.wait()

    async def navigate(self, url: str) -> bool:
        """Navigate the tab to ``url``; return once Chrome commits its document.

        zendriver's ``Tab.get`` discards Chrome's ``errorText``, so a DNS or
        network failure would read as Chrome's error page served with success.

        Args:
          url: Destination.

        Returns:
          error_page: Whether the tab shows Chrome's own page for an empty 4xx/5xx
            body, which runs no script of the server's.

        Raises:
          Exception: A request this guard refused, before the failure it caused.
          FetchError: Chrome did not render ``url``: the status of the response
            it abandoned (a 204, a download, a redirect past the budget), else 0;
            the body is Chrome's ``errorText``.
          TimeoutError: The document did not commit before the deadline.

        """
        _, loader_id, error_text, download = await self._tab.send(
            zendriver.cdp.page.navigate(url),
        )
        # Chrome replies when the navigation is ready to commit, not once it has,
        # its error page's included (~25ms later). Until the commit its Page domain
        # tracks the new frame host, still inactive, so Page.getNavigationHistory
        # fails with "Not attached to an active page". A same-document navigation,
        # a download, or ERR_ABORTED (a 204) commits no document. The commit does
        # not end the failures: until the navigation finishes a read can still
        # fail, which ``page_url`` waits out.
        if (
            loader_id is not None
            and download in (None, False)
            and error_text != "net::ERR_ABORTED"
        ):
            async with asyncio.timeout_at(self._deadline):
                while loader_id not in self._committed:
                    self._commit.clear()
                    await self._commit.wait()
        # Chrome's name for an empty 4xx/5xx body: the server answered, so its
        # status, reported by the Network domain, is the outcome.
        if error_text not in (None, "net::ERR_HTTP_RESPONSE_CODE_FAILURE"):
            await self.drain()
            # A server that answered is no failed connection, which the reader-proxy
            # fallback would send on to a third party.
            if self._answered or (self._budget_spent and self.responses):
                status, headers, answered_url = self.responses[-1]
                raise FetchError(answered_url, status, headers, error_text.encode())
            raise FetchError(url, 0, {}, error_text.encode())
        await self._tab.wait()
        return error_text is not None

    async def on_navigated(self, event: object, *_unused: object) -> None:
        """Record each main-frame commit and its loader, for :meth:`navigate`.

        Args:
          event: CDP event supplied by zendriver's listener.
          *_unused: Optional connection supplied by the listener.

        """
        if (
            isinstance(event, zendriver.cdp.page.FrameNavigated)
            and event.frame.parent_id is None
        ):
            self._committed.add(event.frame.loader_id)
            self._commits += 1
            self._commit.set()

    async def page_url(self) -> str:
        """Return the URL of the page the tab shows, once Chrome has committed it.

        Not ``location.href``: for a failed load, Chrome's error page names itself
        ``chrome-error://chromewebdata/``, while its history keeps the URL loaded.
        While any navigation is between ready-to-commit and finished, one the
        page started itself included (a self-redirect: 30 of 30 runs, measured),
        Chrome answers "Not attached to an active page", even just after the
        commit's event. :meth:`navigate` waits for the commit; this read then
        waits for the navigation to finish and reads again; a crashed renderer's
        error is raised.

        Returns:
          url: The current history entry's URL.

        Raises:
          TimeoutError: The navigation did not finish before the deadline.
          ProtocolException: Any other error, or the new document's renderer crashed.

        """
        async with asyncio.timeout_at(self._deadline):
            while True:
                try:
                    index, entries = await self._tab.send(
                        zendriver.cdp.page.get_navigation_history(),
                    )
                except connection.ProtocolException as error:
                    # Its text starts with Chrome's message.
                    if not str(error).startswith("Not attached to an active page"):
                        raise
                    # DevTools holds a renderer's command until the navigation
                    # finishes, and switches to the committed frame host before
                    # it lets the command through: the reply is that switch.
                    try:
                        await self._tab.send(zendriver.cdp.runtime.evaluate("0"))
                    except connection.ProtocolException as failed:
                        # Chrome sends "Target crashed" once, when the old
                        # frame host is live again after the new document's
                        # renderer crashed: reading again would name the page
                        # before (in ``_load``, ``_AGENT_TAB``), not the one
                        # loaded. Any other failure (a command a later
                        # navigation's reattach caught in flight, at its
                        # ready-to-commit) reads again, which waits for it.
                        if str(failed).startswith("Target crashed"):
                            raise
                    continue
                return entries[index].url

    async def drain(self) -> None:
        """Wait for pending request replies and raise their first failure.

        Raises:
          Exception: The first blocked-host or reply error recorded by the guard.
          TimeoutError: Pending replies exceeded the operation's deadline.

        """
        async with asyncio.timeout_at(self._deadline):
            await asyncio.sleep(0)
            while self._tasks:
                await asyncio.gather(*self._tasks)
                await asyncio.sleep(0)
        if self._errors:
            raise self._errors[0]

    async def on_document(self, event: object, *_unused: object) -> None:
        """Record each response the tab's page received, redirects included.

        Args:
          event: CDP event supplied by zendriver's listener.
          *_unused: Optional connection supplied by the listener.

        """
        if isinstance(event, zendriver.cdp.network.ResponseReceived):
            response, answered = event.response, True
        elif (
            isinstance(event, zendriver.cdp.network.RequestWillBeSent)
            and event.redirect_response is not None
        ):
            response, answered = event.redirect_response, False
        else:
            return
        if (
            event.type_ != zendriver.cdp.network.ResourceType.DOCUMENT
            or event.frame_id != self._tab.target_id
        ):
            return
        headers = from_plain(response.headers, dict[str, str])
        self.responses.append(
            (response.status, {k.lower(): v for k, v in headers.items()}, response.url),
        )
        self._answered = answered

    async def on_paused(self, event: object, *_unused: object) -> None:
        """Answer an intercepted request and retain errors for ``drain``.

        Args:
          event: CDP event supplied by zendriver's listener.
          *_unused: Optional connection supplied by the listener.

        """
        if self._finished or not isinstance(event, zendriver.cdp.fetch.RequestPaused):
            return
        task = asyncio.current_task()
        assert isinstance(task, asyncio.Task)
        self._tasks.add(task)
        self._unchecked.add(event.request_id)
        try:
            command = await self._command(event)
            self._unchecked.remove(event.request_id)
            await self._tab.send(
                cast(Generator[dict[str, object], dict[str, object], None], command),
            )
        except Exception as error:  # noqa: BLE001 -- Retrieved and raised by drain, never discarded.
            self._errors.append(error)
        finally:
            self._tasks.discard(task)

    async def _command(self, event: zendriver.cdp.fetch.RequestPaused) -> object:
        target = event.request.url
        # A page target's main frame shares its id; an iframe's document is a subresource.
        page_document = (
            event.resource_type == zendriver.cdp.network.ResourceType.DOCUMENT
            and event.frame_id == self._tab.target_id
        )
        # Browser-local subresources use no network host; the page remains HTTP(S).
        if not page_document and urlsplit(target).scheme in (
            "chrome-extension",
            "data",
            "blob",
            "about",
        ):
            return zendriver.cdp.fetch.continue_request(event.request_id)
        refuse = zendriver.cdp.fetch.fail_request(
            event.request_id,
            zendriver.cdp.network.ErrorReason.ACCESS_DENIED,
        )
        # Hops count before the host lookup awaits: counted after it, concurrent
        # hops would count in lookup-completion order, not arrival order.
        if page_document and not self._admits_hop(target):
            return refuse
        try:
            await asyncio.to_thread(
                pinned_host,
                target,
                allow_private_hosts=self._allow_private_hosts,
            )
        except ValueError as error:
            if page_document:
                self._errors.append(error)
            return refuse
        if (
            self._credentials
            and self._initial_url
            and origin(target) == origin(self._initial_url)
        ):
            return _with_credentials(event, self._credentials)
        return zendriver.cdp.fetch.continue_request(event.request_id)

    def _admits_hop(self, target: str) -> bool:
        """Move the page to ``target``; refuse a hop past the budget or the callback."""
        is_hop = bool(self._position) and _wire_url(target) != _wire_url(self._position)
        self._position = target
        if not is_hop:
            return True
        self._followed += 1
        if self._followed > self._max_redirects:
            self._budget_spent = True
            return False
        try:
            self._on_redirect(target)
        except Exception as error:  # noqa: BLE001 -- The callback's refusal aborts the hop; ``drain`` raises it.
            self._errors.append(error)
            return False
        return True

    async def finish(self) -> None:
        """Reap pending replies and disable interception without closing the tab.

        Raises:
          TimeoutError: Cleanup exceeded its independent one-second deadline.

        """
        async with asyncio.timeout_at(asyncio.get_running_loop().time() + 1.0):
            await asyncio.sleep(0)
            self._finished = True
            tasks = tuple(self._tasks)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            # Disabling Fetch resumes paused requests, including cancelled DNS checks.
            for request_id in self._unchecked:
                await self._tab.send(
                    zendriver.cdp.fetch.fail_request(
                        request_id,
                        zendriver.cdp.network.ErrorReason.ACCESS_DENIED,
                    ),
                )
            if tasks or self._errors:
                await self._tab.send(zendriver.cdp.page.stop_loading())
            # Frozen on screen, a page shows blank; one a person sees runs anyway,
            # since Chrome thaws a frozen tab the moment it is shown.
            if self._live_tabs is not None and await on_screen(self._tab):
                self._live_tabs.add(str(self._tab.target_id))
            else:
                await freeze(self._tab)
                if self._live_tabs is not None:
                    self._live_tabs.discard(str(self._tab.target_id))
            await self._tab.send(zendriver.cdp.fetch.disable())


async def _new_tab(browser: zendriver.Browser, url: str) -> zendriver.Tab:
    """Open ``url`` in a new tab, or a new window when Chrome has none open."""
    try:
        return await browser.get(url, new_tab=True)
    except connection.ProtocolException as error:
        if "no browser is open" not in str(error):
            raise
    return await browser.get(url, new_window=True)
