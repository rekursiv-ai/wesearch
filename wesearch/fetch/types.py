"""Types shared by :mod:`wesearch.fetch` and its transports."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, Self, get_args

import asyncio
import os
import threading

from wesearch.fetch.gate import FileGate, Gate
from wesearch.lib.userdirs import data_dir
from wesearch.profile import ProfileStore
from wesearch.types.params import ignore, no_cookies


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from wesearch.types.params import HttpMethod


__all__ = ["BrowserBackend", "Fetch", "FetchSession", "Shutdownable", "ValidatedHost"]

BrowserBackend = Literal["isolated", "extension"]
"""Which Chrome a session's browser paths drive.

``isolated`` is wesearch's own managed profile; ``extension`` is a running
Chrome profile the user paired through the wesearch extension.
"""


class Shutdownable(Protocol):
    """A connection pool :meth:`FetchSession.close` shuts down."""

    def shutdown(self) -> None:
        """Close every connection in the pool."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ValidatedHost:
    """A hostname and the public IP it resolved to."""

    host: str
    ip: str


@dataclass(slots=True, kw_only=True)
class FetchSession:
    """Connections, cookies, and the egress IP that fetches share.

    Pass one session to every fetch that should share cookies and the browser; a fetch given none uses the process's shared one (see
    :func:`wesearch.fetch.session.default_session`). Thread-safe. Close a
    session you made when done: ``with`` or, under a running event loop,
    ``async with``, which closes it on a worker thread so the loop runs on.

    Typical usage example:

      async with FetchSession() as session:
          body = await asyncio.to_thread(fetch, url, session=session)

    Every browser path -- the browser transport, :func:`wesearch.browser.browser`,
    and the tools built on them -- drives the backend this session selects, and
    never another: an unavailable backend is an error, not a fallback.

    Attributes:
      profiles: Where cookies persist, per egress IP and host, across processes.
      browser_backend: The Chrome every browser path of this session drives;
        defaults to ``WESEARCH_BROWSER_BACKEND``, else ``isolated``.
      browser_profile: For ``extension``, the paired profile's id; empty selects
        the only paired profile and refuses a choice among several. Defaults to
        ``WESEARCH_BROWSER_PROFILE``.
      profile_dir: Chrome profile the ``isolated`` backend uses.
      headless: Run that Chrome without a window.
      egress: This host's public IP once probed; ``""`` before.
      egress_retry_at: Monotonic time before which a failed probe is not
        repeated; ``0.0`` when none failed.
      browsers: Connections to Chrome, opened by the first browser fetch.
      extension: The connection to the paired profile, opened by the first
        browser use of an ``extension`` session; closing it ends the session's
        control there.
      tokens: Bearer tokens by service, with their monotonic expiry.
      lock: Guards ``egress``, ``browsers``, ``extension``, and ``tokens``.
      gate: Paces each site and locks one that blocked this IP, for every
        caller on the host that shares its state.

    """

    profiles: ProfileStore = field(default_factory=ProfileStore)
    gate: Gate = field(default_factory=FileGate)
    browser_backend: BrowserBackend = field(
        default_factory=lambda: _configured_backend(
            os.environ.get("WESEARCH_BROWSER_BACKEND", "isolated"),
        ),
    )
    browser_profile: str = field(
        default_factory=lambda: os.environ.get("WESEARCH_BROWSER_PROFILE", ""),
    )
    profile_dir: Path = field(
        default_factory=lambda: (
            data_dir() / "rekursiv-ai" / "wesearch" / "fetch-zendriver"
        ),
    )
    headless: bool = True
    egress: str = ""
    egress_retry_at: float = 0.0
    browsers: Shutdownable | None = None
    extension: Shutdownable | None = None
    tokens: dict[str, tuple[str, float]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    _selections: dict[tuple[BrowserBackend, str], FetchSession] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if self.browser_backend not in get_args(BrowserBackend):
            raise ValueError(
                f"Unknown browser backend {self.browser_backend!r}; "
                f"choose one of {get_args(BrowserBackend)}.",
            )
        if self.browser_profile and self.browser_backend != "extension":
            raise ValueError("A browser profile is chosen only for the extension.")

    def select_browser(
        self,
        *,
        backend: BrowserBackend | None = None,
        profile: str = "",
    ) -> FetchSession:
        """Return this session or its reusable session for a browser selection.

        Args:
          backend: Override the current backend; a profile implies extension.
          profile: Paired Chrome profile ID, or empty to use the backend default.

        Returns:
          session: The session for this selection, owned by this session.

        """
        chosen = backend or ("extension" if profile else self.browser_backend)
        if chosen == "extension" and not profile and self.browser_backend == chosen:
            profile = self.browser_profile
        if (chosen, profile) == (self.browser_backend, self.browser_profile):
            return self
        key = (chosen, profile)
        with self.lock:
            if key not in self._selections:
                self._selections[key] = FetchSession(
                    profiles=self.profiles,
                    gate=self.gate,
                    browser_backend=chosen,
                    browser_profile=profile,
                    profile_dir=self.profile_dir,
                    headless=self.headless,
                    egress=self.egress,
                    egress_retry_at=self.egress_retry_at,
                )
            return self._selections[key]

    def close(self) -> None:
        """Close the browsers and end this session's extension control.

        A Chrome stays up for other processes, and the extension's tabs stay
        open except the session's unkept temporary ones.
        """
        with self.lock:
            browsers, self.browsers = self.browsers, None
            extension, self.extension = self.extension, None
            selections = tuple(self._selections.values())
            self._selections.clear()
        with ExitStack() as cleanup:
            for session in selections:
                _ = cleanup.callback(session.close)
            if extension is not None:
                _ = cleanup.callback(extension.shutdown)
            if browsers is not None:
                browsers.shutdown()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self

    # Closing joins the browser's thread and disconnects Chrome; done on the
    # caller's loop, it would stall every task the loop runs meanwhile.
    async def __aexit__(self, *exc: object) -> None:
        await asyncio.to_thread(self.close)


class Fetch(Protocol):
    """A transport implementing the common HTTP request contract.

    Implemented by :func:`wesearch.fetch.transport.curl.fetch_curl`,
    :func:`wesearch.fetch.transport.stdlib.fetch_stdlib`, and
    :func:`wesearch.fetch.transport.zendriver.fetch_zendriver`.
    """

    def __call__(
        self,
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
        """Fetch ``url``, following redirects; return the response body.

        Args:
          url: Fully-qualified URL.
          method: HTTP method.
          headers: Sent over the transport's own Chrome headers, names in any
            case; a ``None`` value removes that header. A ``Cookie`` header is
            the request's cookies.
          body: Request body.
          timeout_sec: Seconds allowed for the whole request.
          connect_timeout_sec: Seconds allowed to connect.
          max_redirects: Redirects to follow; at 0 the redirect is returned.
          on_redirect: Called with each redirect target; raise to stop.
          on_response: Called with ``(status, headers, url)`` for every
            response; ``headers`` names are lower-case.
          allow_private_hosts: Allow loopback, private, and link-local
            addresses; leave ``False`` for any URL you did not write.
          session: Connections to reuse; ``None`` uses the process's shared session.
          cookies_for_host: Returns the cookies to send a host a redirect moves
            to; the caller's ``Cookie`` stays with the first origin.

        Returns:
          body: The response body, decompressed.

        """
        ...


def _configured_backend(value: str) -> BrowserBackend:
    """Return the backend ``WESEARCH_BROWSER_BACKEND`` names."""
    if value == "extension":
        return "extension"
    if value == "isolated":
        return "isolated"
    raise ValueError(
        f"WESEARCH_BROWSER_BACKEND is {value!r}; set it to isolated or extension.",
    )
