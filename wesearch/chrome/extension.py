"""A wesearch session's connection to the Chrome profile the user paired.

The ``extension`` browser backend. :func:`connection` opens it on a session's
first browser use, against the profile the session selects, and never another:
a profile that is not connected is an error, as is a choice among several
left unmade. Calls run in the extension, which enforces tab ownership and the
user's site approvals; this side answers the extension's per-request address
checks with wesearch's own host policy (:func:`wesearch.fetch.common.pinned_host`).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Generator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, NotRequired, TypedDict

import itertools
import logging
import os
import secrets
import socket
import threading
import time

from treekle import PlainTree, from_plain

from wesearch.chrome import bridge
from wesearch.fetch.challenge import (
    classify_challenge,
    classify_http_error,
    is_shell,
    redirects_soon,
)
from wesearch.fetch.common import ORIGIN_BOUND, pinned_host
from wesearch.fetch.session import default_session
from wesearch.fetch.transport.zendriver import BrowserUnavailableError, unwrap_viewer
from wesearch.types.errors import FetchError
from wesearch.types.params import ignore, no_cookies


if TYPE_CHECKING:
    from wesearch.chrome.bridge import Frame
    from wesearch.fetch.types import FetchSession
    from wesearch.types.params import HttpMethod


__all__ = [
    "MAX_EVENTS",
    "ExtensionConnection",
    "ExtensionError",
    "TabPolicy",
    "connection",
    "fetch_extension",
]

logger = logging.getLogger(__name__)

MAX_EVENTS: Final = 100
"""Events a connection keeps; older ones are dropped."""

_GONE: Final = "The Chrome extension disconnected."

_CONTENT: Final = (
    "(document.doctype ? new XMLSerializer().serializeToString(document.doctype) : '')"
    " + document.documentElement.outerHTML"
)


class ExtensionError(Exception):
    """The extension refused or failed a call.

    Attributes:
      code: Why, stably: ``pending`` and ``denied`` (site approval),
        ``not_owned``, ``unsupported``, ``invalid``, ``navigation``,
        ``script``, ``timeout``, ``revoked``, ``scope``, or ``failed``.
      status: For ``navigation``, the page status Chrome abandoned; else 0.

    """

    def __init__(self, code: str, message: str, *, status: int = 0) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass(slots=True, kw_only=True)
class TabPolicy:
    """How the requests of one owned tab are judged during an operation.

    Attributes:
      allow_private_hosts: Admit loopback, private, and link-local addresses.
      max_redirects: Document redirects the operation may follow.
      on_redirect: Called with each redirect target; raising refuses it.
      error: The first refusal :attr:`on_redirect` or the budget caused.

    """

    allow_private_hosts: bool = False
    max_redirects: int = 10
    on_redirect: Callable[[str], None] = ignore
    error: Exception | None = None
    hops: int = field(default=0, repr=False)


class ExtensionConnection:
    """One wesearch session in one paired Chrome profile.

    Use :meth:`open` on a connected socket, or :func:`connection`.

    Attributes:
      session: The session's id at the extension.
      profile: The paired profile's id.
      label: The profile's name in the extension.

    """

    def __init__(
        self,
        sock: socket.socket,
        *,
        session: str,
        profile: str,
        label: str,
    ) -> None:
        self.session = session
        self.profile = profile
        self.label = label
        self._sock = sock
        self._ids = itertools.count(1)
        self._pending: dict[int, Future[Frame]] = {}
        self._policies: dict[str, TabPolicy] = {}
        self._events: deque[dict[str, PlainTree]] = deque(maxlen=MAX_EVENTS)
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._ended = False
        self.reported = False
        """Whether a call has told its caller the connection is gone."""
        self._judges = ThreadPoolExecutor(
            max_workers=4,
            thread_name_prefix="wesearch-judge",
        )
        self._reader = threading.Thread(
            target=self._read,
            name="wesearch-extension",
            daemon=True,
        )
        self._reader.start()

    @classmethod
    def open(
        cls,
        sock: socket.socket,
        *,
        token: str,
        label: str,
        profile: str = "",
        timeout_sec: float = 15,
    ) -> ExtensionConnection:
        """Authenticate on ``sock`` and open a session there.

        Args:
          sock: Connected to the profile's native host.
          token: The pairing's token.
          label: Names the session's tab group in Chrome.
          profile: The profile the session must land in; empty accepts any.
          timeout_sec: How long the host and extension may take to open it.

        Returns:
          connection: The open session.

        Raises:
          BrowserUnavailableError: The host refused, hung up, or answered for
            another profile.

        """
        try:
            sock.settimeout(timeout_sec)
            sock.sendall(
                bridge.encode({"type": "hello", "token": token, "label": label}),
            )
            welcome = bridge.receive_frame(sock)
            sock.settimeout(None)
        except OSError as error:
            sock.close()
            raise BrowserUnavailableError(
                f"Could not connect to the Chrome extension: {error}",
            ) from error
        if welcome is None or welcome["type"] != "welcome":
            sock.close()
            reason = (welcome or {}).get("error", {"code": "", "message": "no answer"})
            raise BrowserUnavailableError(
                f"Could not connect to the Chrome extension: {reason['message']}",
            )
        if profile and welcome.get("profile") != profile:
            sock.close()
            raise BrowserUnavailableError(
                "The Chrome extension answered for another profile; reconnect it.",
            )
        return cls(
            sock,
            session=welcome.get("session", ""),
            profile=welcome.get("profile", ""),
            label=welcome.get("label", ""),
        )

    @property
    def alive(self) -> bool:
        """Whether calls can still reach the extension."""
        return not self._closed.is_set()

    def call(
        self,
        op: str,
        params: dict[str, PlainTree],
        *,
        timeout_sec: float,
    ) -> dict[str, PlainTree]:
        """Run ``op`` in the extension once; never resend it.

        Args:
          op: The extension operation.
          params: Its arguments.
          timeout_sec: How long to wait for its result. The extension bounds
            the operation itself; past this the result is abandoned.

        Returns:
          value: What the operation returned.

        Raises:
          ExtensionError: The extension refused or failed the call.
          BrowserUnavailableError: The connection is gone.
          TimeoutError: No result came in time.

        """
        number = next(self._ids)
        future: Future[Frame] = Future()
        with self._lock:
            gone = self._closed.is_set()
            if not gone:
                self._pending[number] = future
        if gone:
            self.reported = True
            raise BrowserUnavailableError(_GONE)
        try:
            self._send({"type": "call", "call": number, "op": op, "params": params})
            result = future.result(timeout=timeout_sec)
        except BrowserUnavailableError:
            self.reported = True
            raise
        finally:
            with self._lock:
                self._pending.pop(number, None)
        if result.get("ok", False):
            return result.get("value", {})
        error = result.get("error", {"code": "failed", "message": "The call failed."})
        raise ExtensionError(
            error["code"],
            error["message"],
            status=error.get("status", 0),
        )

    @contextmanager
    def policy(self, ticket: str, policy: TabPolicy) -> Generator[TabPolicy]:
        """Judge the requests of the operation given ``ticket`` by ``policy``.

        Pass the ticket as the operation's ``ticket`` parameter; the extension
        names it in each request it asks about while that operation runs.

        Args:
          ticket: A value the operation alone carries.
          policy: How its requests are judged; it records the first refusal.

        Yields:
          policy: The policy, in force until the block ends.

        """
        with self._lock:
            self._policies[ticket] = policy
        try:
            yield policy
        finally:
            with self._lock:
                del self._policies[ticket]

    def events(self) -> list[dict[str, PlainTree]]:
        """Return the events the extension sent this session, oldest first."""
        with self._lock:
            return list(self._events)

    def shutdown(self) -> None:
        """End the session: Chrome closes its unkept temporary tabs; then close."""
        with self._lock:
            ending = not self._ended and not self._closed.is_set()
            self._ended = True
        if ending:
            try:
                self.call("session.end", {"reason": "end"}, timeout_sec=5)
            except (ExtensionError, OSError):
                logger.debug("session end was not confirmed", exc_info=True)
        self.close()

    def close(self) -> None:
        """Drop the connection; the extension revokes the session's control."""
        self._closed.set()
        with suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)
        # The reader ends at the shutdown; joined, nothing of this connection
        # runs after it closes.
        self._reader.join()
        self._sock.close()
        self._fail_pending()

    def _send(self, frame: Frame) -> None:
        try:
            self._sock.sendall(bridge.encode(frame))
        except OSError as error:
            self.close()
            raise BrowserUnavailableError(_GONE) from error

    def _read(self) -> None:
        try:
            while (frame := bridge.receive_frame(self._sock)) is not None:
                self._dispatch(frame)
        except OSError:
            logger.debug("extension connection ended", exc_info=True)
        finally:
            self._closed.set()
            self._fail_pending()
            # Here, not in close: this thread alone submits judgments.
            self._judges.shutdown(wait=False, cancel_futures=True)

    def _dispatch(self, frame: Frame) -> None:
        kind = frame["type"]
        if kind == "result":
            # Popped under the lock, a future has one owner: this or a close.
            with self._lock:
                future = self._pending.pop(frame.get("call", 0), None)
            if future is not None:
                future.set_result(frame)
        elif kind == "decide":
            self._judges.submit(self._decide, frame)
        elif kind == "event":
            with self._lock:
                self._events.append(frame.get("event", {}))

    def _decide(self, frame: Frame) -> None:
        details = from_plain(frame.get("details", {}), _Details)
        self._send(
            {
                "type": "decision",
                "request": frame.get("request", 0),
                "allow": self._admits(details),
            },
        )

    def _admits(self, details: _Details) -> bool:
        """Judge one request by its tab's policy and wesearch's host rules."""
        with self._lock:
            policy = self._policies.get(details.get("ticket", "")) or TabPolicy()
        url = details["url"]
        if details.get("document", False) and details.get("redirect", False):
            policy.hops += 1
            if policy.hops > policy.max_redirects:
                policy.error = policy.error or ExtensionError(
                    "navigation",
                    f"Stopped after {policy.max_redirects} redirects.",
                )
                return False
            try:
                policy.on_redirect(url)
            except Exception as error:  # noqa: BLE001 -- The callback's refusal is the operation's error.
                policy.error = policy.error or error
                return False
        try:
            pinned_host(url, allow_private_hosts=policy.allow_private_hosts)
        except ValueError:
            return False
        return True

    def _fail_pending(self) -> None:
        with self._lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for future in pending:
            future.set_exception(BrowserUnavailableError(_GONE))


def fetch_extension(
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
    shell_wait_sec: float = 5.0,
    shell_poll_sec: float = 0.25,
) -> bytes:
    """Load ``url`` in a temporary tab of the paired profile; return the page.

    The browser transport of an ``extension`` session: the page loads with the
    profile's own sign-in, in place. No cookie moves either way -- a
    ``Cookie`` header is dropped, and Chrome's cookies are never reported --
    and origin-bound credentials go only to ``url``'s origin. The tab closes
    whether the load succeeds, fails, or times out.

    Args:
      url: Fully-qualified URL; its origin needs the user's approval in Chrome.
      method: Must be ``GET``.
      headers: Sent with the page's requests; a ``None`` value is ignored.
      body: Must be empty.
      timeout_sec: Seconds allowed for the whole load.
      connect_timeout_sec: Ignored; Chrome connects on its own schedule.
      max_redirects: Document redirects the load may follow.
      on_redirect: Called with each redirect target; raise to stop.
      on_response: Called with ``(status, headers, url)`` for each page
        response, without its cookies.
      allow_private_hosts: Allow loopback, private, and link-local addresses.
      session: Selects the profile; ``None`` uses the process's shared session.
      cookies_for_host: Ignored; Chrome sends the profile's own cookies.
      shell_wait_sec: How long a page that scripts fill may take to fill.
      shell_poll_sec: How often such a page is read again.

    Returns:
      body: The rendered page, or the payload of a non-HTML response.

    Raises:
      ValueError: On a non-GET method, a body, a refused host, or a site the
        user has not approved (pending) or denied.
      FetchError: On a page status of 400 or more, or a failed load (status 0).
      BrowserUnavailableError: When the paired profile cannot be reached.

    """
    del connect_timeout_sec, cookies_for_host
    if method != "GET" or body:
        raise ValueError("The browser transport supports only a bodyless GET.")
    pinned_host(url, allow_private_hosts=allow_private_hosts)
    connected = connection(default_session() if session is None else session)
    sent = {k: v for k, v in headers.items() if v is not None and k.lower() != "cookie"}
    started = time.monotonic()
    ticket = secrets.token_hex(8)
    policy = TabPolicy(
        allow_private_hosts=allow_private_hosts,
        max_redirects=max_redirects,
        on_redirect=on_redirect,
    )
    with connected.policy(ticket, policy):
        try:
            loaded = from_plain(
                connected.call(
                    "tab.open",
                    {
                        "url": url,
                        "keep": False,
                        "ticket": ticket,
                        "headers": {
                            k: v
                            for k, v in sent.items()
                            if k.lower() not in ORIGIN_BOUND
                        },
                        "credentials": {
                            k: v for k, v in sent.items() if k.lower() in ORIGIN_BOUND
                        },
                        "deadline_ms": round(timeout_sec * 1000),
                    },
                    timeout_sec=timeout_sec + 5,
                ),
                _Loaded,
            )
        except ExtensionError as error:
            raise policy.error or _fetch_failure(url, error) from error
        try:
            page = _rendered(
                connected,
                loaded,
                deadline=started + timeout_sec,
                half=started + timeout_sec / 2,
                shell_deadline=started + shell_wait_sec,
                poll_sec=shell_poll_sec,
            )
        except ExtensionError as error:
            raise policy.error or _fetch_failure(url, error) from error
        finally:
            _close_quietly(connected, loaded["tab"])
    if policy.error is not None:
        raise policy.error
    for hop in loaded["hops"]:
        on_response(hop["status"], _cookieless(hop["headers"]), hop["url"])
    received = _cookieless(loaded["headers"])
    on_response(loaded["status"], received, loaded["url"])
    content = unwrap_viewer(page).encode()
    if loaded["status"] >= 400:
        raise classify_http_error(loaded["url"], loaded["status"], received, content)
    return content


def connection(session: FetchSession) -> ExtensionConnection:
    """Return ``session``'s connection to its paired profile, opening it once.

    A lost connection is reported once -- by the call that found it gone, or
    else by this one -- and replaced only after: the extension revoked the
    lost session, so its tab ids name nothing in the new one.

    Args:
      session: Selects the backend and the paired profile.

    Returns:
      connection: The session's open connection to that profile.

    Raises:
      ValueError: ``session`` selects the isolated backend, or no profile while
        several are connected.
      BrowserUnavailableError: The selected profile is not connected, or the
        session's connection was lost.

    """
    if session.browser_backend != "extension":
        raise ValueError("This session drives the isolated browser backend.")
    with session.lock:
        existing = session.extension
        if isinstance(existing, ExtensionConnection):
            if existing.alive:
                return existing
            session.extension = None
            if not existing.reported:
                raise BrowserUnavailableError(
                    "The Chrome extension connection was lost; its tab ids are no "
                    "longer valid. The next call reconnects.",
                )
        try:
            pairing = bridge.select_pairing(session.browser_profile)
        except bridge.BridgeError as error:
            raise BrowserUnavailableError(str(error)) from error
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(pairing.address)
        except OSError as error:
            sock.close()
            raise BrowserUnavailableError(
                f"Chrome profile {pairing.profile} is not reachable: {error}",
            ) from error
        if bridge.peer_uid(sock) != os.getuid():
            sock.close()
            raise BrowserUnavailableError("The extension host runs as another user.")
        opened = ExtensionConnection.open(
            sock,
            token=pairing.token,
            label=f"wesearch {os.getpid()}",
            profile=pairing.profile,
        )
        session.extension = opened
        return opened


class _Details(TypedDict):
    url: str
    ticket: NotRequired[str]
    document: NotRequired[bool]
    redirect: NotRequired[bool]


class _Hop(TypedDict):
    status: int
    headers: dict[str, str]
    url: str


class _Loaded(TypedDict):
    tab: str
    url: str
    status: int
    headers: dict[str, str]
    hops: list[_Hop]
    error_page: bool


# Half the budget, so a page still walled returns its wall, not a timeout.
def _rendered(
    connected: ExtensionConnection,
    loaded: _Loaded,
    *,
    deadline: float,
    half: float,
    shell_deadline: float,
    poll_sec: float,
) -> str:
    """Read the loaded page once it is past a wall or a shell scripts fill."""
    tab = loaded["tab"]
    connected.call(
        "tab.ready",
        {"tab": tab, "complete": True, "deadline_ms": _remaining_ms(deadline)},
        timeout_sec=_remaining_ms(deadline) / 1000 + 5,
    )
    while True:
        page = str(
            connected.call(
                "tab.evaluate",
                {
                    "tab": tab,
                    "expression": _CONTENT,
                    "deadline_ms": _remaining_ms(deadline),
                },
                timeout_sec=_remaining_ms(deadline) / 1000 + 5,
            )["value"],
        )
        payload = unwrap_viewer(page)
        walled = classify_challenge(
            payload,
            on_success_body=True,
        ) is not None or redirects_soon(page)
        filling = (
            not walled
            and not loaded["error_page"]
            and is_shell(payload.encode())
            and time.monotonic() < shell_deadline
        )
        if time.monotonic() >= half or not (walled or filling):
            return page
        time.sleep(poll_sec)  # house-ignore[sleep] -- A remote render signals no end.


def _remaining_ms(deadline: float) -> int:
    left = deadline - time.monotonic()
    if left <= 0:
        raise ExtensionError("timeout", "The page did not load in time.")
    return round(left * 1000)


def _fetch_failure(url: str, error: ExtensionError) -> Exception:
    """Return what a browser fetch raises for the extension's refusal."""
    if error.code in ("pending", "denied", "invalid"):
        return ValueError(str(error))
    if error.code == "navigation":
        return FetchError(url, error.status, {}, str(error).encode())
    if error.code == "timeout":
        return FetchError(url, 0, {}, b"timed out")
    return BrowserUnavailableError(str(error))


def _close_quietly(connected: ExtensionConnection, tab: str) -> None:
    """Close a fetch's tab without replacing the load's result or error."""
    try:
        connected.call("tab.close", {"tab": tab}, timeout_sec=5)
    except (ExtensionError, OSError):
        logger.debug("fetch tab close failed", exc_info=True)


def _cookieless(headers: dict[str, str]) -> dict[str, str]:
    return {
        k: v for k, v in headers.items() if k.lower() not in ("set-cookie", "cookie")
    }
