"""Fetch a URL: the one way ``wesearch`` reaches the network.

Usage::

    from wesearch.fetch import fetch

    html = fetch(url).decode()
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import urlencode, urlparse, urlsplit, urlunsplit

import ipaddress
import json
import logging
import time

from wesearch.fetch.challenge import (
    classify_challenge,
    is_shell,
    is_unmarked_block,
    visible_chars,
)
from wesearch.fetch.common import cookie_header, merge_headers
from wesearch.fetch.gate import gated
from wesearch.fetch.session import default_session
from wesearch.fetch.transport import transport_routing
from wesearch.fetch.transport.curl import curl_available, fetch_curl
from wesearch.fetch.transport.stdlib import fetch_stdlib
from wesearch.profile import Profile, parse_set_cookie
from wesearch.types.errors import BotDetectionError, FetchError
from wesearch.types.params import (
    NO_BODY,
    ContentParams,
    RequestParams,
    RetryParams,
    Transport,
)
from wesearch.types.urls import without_userinfo


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from wesearch.chrome import extension
    from wesearch.fetch.transport import zendriver
    from wesearch.fetch.types import Fetch, FetchSession
    from wesearch.types.params import HttpMethod
else:
    from wrapt import lazy_import

    zendriver = lazy_import("wesearch.fetch.transport.zendriver")  # 62ms.
    extension = lazy_import("wesearch.chrome.extension")  # Imports zendriver's.


__all__ = ["egress_ip", "fetch", "resolve_transport"]

logger = logging.getLogger(__name__)


def fetch(
    url: str,
    *,
    request: RequestParams | None = None,
    session: FetchSession | None = None,
) -> bytes:
    """Fetch ``url``; return the response body.

    Cookies a site sets are kept, per this host's public IP and the site, and
    sent back on later fetches, also from other processes.

    Args:
      url: Fully-qualified URL.
      request: What to send and how; ``None`` is a plain GET.
      session: Connections to reuse across fetches; ``None`` uses the
        process's shared session.

    Returns:
      body: The response body, decompressed.

    Raises:
      FetchError: On a status of 400 or more after the retries, or a failed
        connection (status 0).
      BotDetectionError: When the site served a block instead of the page.
      CooldownError: When a recent block on this IP holds the site shut; no
        request was sent.
      ValueError: When the host is not public and ``allow_private_hosts`` is
        not set, or the body cannot be decompressed.

    """
    params = RequestParams() if request is None else request
    session = default_session() if session is None else session
    # Raw requests probe the egress itself, so they must not wait on one.
    egress = session.egress if params.content.raw_headers else egress_ip(session)
    # The gate files the URL a person clears a block at; never its credentials.
    bare, _ = without_userinfo(url)
    with gated(bare, egress=egress, gate=session.gate):
        try:
            return _fetch_as_profile(
                url,
                params,
                transport=params.policy.transport,
                session=session,
            )
        except BotDetectionError as block:
            if block.url:
                raise
            # A provider's body validator sees only bytes; without the page its
            # error cannot say where a person clears the block.
            raise type(block)(
                str(block),
                url=bare,
                status=block.status,
                headers=block.headers,
                body=block.body,
            ) from block


def resolve_transport(
    transport: Transport,
    *,
    method: HttpMethod = "GET",
    raw_headers: bool = False,
    has_body: bool = False,
    domain: str = "",
) -> Transport:
    """Return the transport ``auto`` and an unavailable curl stand for.

    Args:
      transport: The requested transport.
      method: HTTP method; only a GET can go to the browser.
      raw_headers: Whether the request must go out byte for byte.
      has_body: Whether the request has a body.
      domain: The request's host; a host known to block curl goes to the browser.

    Returns:
      transport: A transport that can send this request.

    """
    if transport == "auto":
        browsable = method == "GET" and not raw_headers and not has_body
        transport = "curl-then-zendriver" if browsable else "curl"
    if (
        transport == "curl-then-zendriver"
        and domain in transport_routing.zendriver_domains()
    ):
        return "zendriver"
    if transport == "curl" and not curl_available():
        return "stdlib"
    return transport


def egress_ip(
    session: FetchSession,
    *,
    refresh: bool = False,
    ipv6: bool = False,
    v4_echoes: Sequence[str] = ("https://ipv4.icanhazip.com", "https://api.ipify.org"),
    v6_echoes: Sequence[str] = (
        "https://ipv6.icanhazip.com",
        "https://api64.ipify.org",
    ),
    timeout_sec: float = 5.0,
    retry_after_sec: float = 60.0,
) -> str:
    """Return this host's public IP, or ``""`` when none resolves.

    The IPv4 answer is kept on ``session``. When no echo answers, the next probe
    waits ``retry_after_sec`` unless ``refresh``.

    Args:
      session: Holds the last IPv4 answer.
      refresh: Probe even when ``session`` already knows it.
      ipv6: Return the IPv6 address instead; never kept.
      v4_echoes: Services that answer with the caller's IPv4 address.
      v6_echoes: Services that answer with the caller's IPv6 address.
      timeout_sec: Seconds allowed per probe.
      retry_after_sec: Seconds an IPv4 probe that found nothing is not repeated.

    Returns:
      ip: The public address, or ``""``.

    """
    if (
        not refresh
        and not ipv6
        and (session.egress or time.monotonic() < session.egress_retry_at)
    ):
        return session.egress
    for echo in v6_echoes if ipv6 else v4_echoes:
        try:
            ip = (
                fetch(
                    echo,
                    request=RequestParams(
                        content=ContentParams(raw_headers=True),
                        retry=RetryParams(timeout_sec=timeout_sec),
                    ),
                    session=session,
                )
                .decode()
                .strip()
            )
            if ipaddress.ip_address(ip).version != (6 if ipv6 else 4):
                continue
        except (FetchError, ValueError):
            continue
        if not ipv6 and ip != session.egress:
            with session.lock:
                session.egress = ip
        return ip
    if not ipv6:
        session.egress_retry_at = time.monotonic() + retry_after_sec
    return ""


def _fetch_as_profile(
    url: str,
    params: RequestParams,
    *,
    transport: Transport,
    session: FetchSession,
) -> bytes:
    """Fetch on ``transport``, recovering stored identities unless the request is raw."""
    domain = urlparse(url).hostname or ""
    transport = resolve_transport(
        transport,
        method=params.content.method,
        raw_headers=params.content.raw_headers,
        has_body=params.content.has_body,
        domain=domain,
    )
    browser = _browser(session)
    if transport == "curl-then-zendriver":
        # The browser clears blocks curl cannot; anything else it would not help.
        try:
            body = _fetch_as_profile(url, params, transport="curl", session=session)
        except BotDetectionError as block:
            browser_clears = block.browser_clears
        except FetchError as error:
            # Learned only once the browser gets past it: until then the
            # refusal may be the site's own.
            if not is_unmarked_block(error, requested=url):
                raise
            body = _send(url, params, transport=browser, session=session)
            if domain:
                transport_routing.remember_zendriver_domain(domain)
            return body
        else:
            # A 200 or 202 can be a wall (AWS WAF) or a shell only JavaScript fills.
            wall = classify_challenge(body, on_success_body=True)
            if wall is None:
                return (
                    _render_shell(url, body, params, session=session)
                    if is_shell(body)
                    else body
                )
            browser_clears = wall.browser_clears
        if domain and browser_clears:
            transport_routing.remember_zendriver_domain(domain)
        return _send(url, params, transport=browser, session=session)
    if transport == "zendriver":
        return _send(url, params, transport=browser, session=session)
    send = fetch_stdlib if transport == "stdlib" else fetch_curl
    try:
        return _send(url, params, transport=send, session=session)
    except BotDetectionError:
        # A stored identity may be what got blocked: forget it and retry once
        # from a freshly probed egress. The browser's wall is final.
        if (
            params.content.raw_headers
            or session.profiles.load(session.egress, domain) is None
        ):
            raise
        session.profiles.discard(session.egress, domain)
        egress_ip(session, refresh=True)
        return _send(url, params, transport=send, session=session)


# A render that fails raises: the shell has no content, so returning it would pass the
# failure off as the page. Only where no browser can run at all is the shell, curl's
# whole view of the page, returned.
def _render_shell(
    url: str,
    shell: bytes,
    params: RequestParams,
    *,
    session: FetchSession,
) -> bytes:
    """Return the browser's render of ``url`` when it has more text than ``shell``."""
    try:
        rendered = _send(url, params, transport=_browser(session), session=session)
    except zendriver.BrowserUnavailableError:
        logger.warning(
            "No browser to render %s; keeping its shell.",
            url,
            exc_info=True,
        )
        return shell
    return rendered if visible_chars(rendered) > visible_chars(shell) else shell


def _browser(session: FetchSession) -> Fetch:
    """Return the browser transport of the backend ``session`` selects; no other."""
    if session.browser_backend == "extension":
        return extension.fetch_extension
    return zendriver.fetch_zendriver


def _send(
    url: str,
    params: RequestParams,
    *,
    transport: Fetch,
    session: FetchSession,
) -> bytes:
    """Send ``params`` once, with retries; a raw request sends and files no profile."""
    url, credentials = without_userinfo(url)
    parts = urlsplit(url)
    if params.content.params:
        query = urlencode(params.content.params)
        url = urlunsplit(
            parts._replace(query=f"{parts.query}&{query}" if parts.query else query),
        )
    content = params.content
    body, content_type = b"", ""
    if content.data is not None:
        body, content_type = (
            urlencode(content.data).encode(),
            "application/x-www-form-urlencoded",
        )
    elif content.json is not NO_BODY:
        body, content_type = json.dumps(content.json).encode(), "application/json"
    headers: dict[str, str | None] = {}
    if content_type and not content.raw_headers:
        headers["Content-Type"] = content_type
    if credentials:
        headers["Authorization"] = credentials

    def stored_cookies(host: str) -> Mapping[str, str]:
        profile = (
            None if content.raw_headers else session.profiles.load(session.egress, host)
        )
        return dict[str, str]() if profile is None else profile.cookies

    headers.update(content.headers)
    stored = (
        dict[str, str]() if parts.hostname is None else stored_cookies(parts.hostname)
    )
    if stored or content.cookies:
        # In any case: "cookie" beside "Cookie" sends two headers, a bot tell.
        # Later pairs win: the profile, then the caller's header, then ``cookies=``.
        written = cookie_header({k: v for k, v in headers.items() if v is not None}, {})
        # pragma: no mutate[case-insensitive] start -- Cookie matching in `cookie_header` ignores case.
        under_caller = {"Cookie": f"{cookie_header({}, stored)}; {written}"}
        # pragma: no mutate end
        cookie = cookie_header(under_caller, content.cookies)
        headers = (
            merge_headers(
                {},
                {k: v for k, v in headers.items() if k.lower() != "cookie"},
            )
            | {"Cookie": cookie}
            | {k: v for k, v in headers.items() if v is None}
        )
    landed: dict[str, dict[str, str]] = {}

    def on_response(status: int, received: dict[str, str], hop: str) -> None:
        set_cookie = received.get("set-cookie")
        host = urlparse(hop).hostname
        if set_cookie is not None and host is not None:
            landed.setdefault(host, {}).update(parse_set_cookie(set_cookie))
        params.observe.on_response(status, received)

    attempt = 0
    while True:
        try:
            body_out = transport(
                url,
                method=content.method,
                headers=headers,
                body=body,
                timeout_sec=params.retry.timeout_sec,
                connect_timeout_sec=params.retry.connect_timeout_sec,
                max_redirects=params.retry.max_redirects,
                on_redirect=params.observe.on_redirect,
                on_response=on_response,
                allow_private_hosts=params.policy.allow_private_hosts,
                session=session,
                cookies_for_host=stored_cookies,
            )
            break
        except FetchError as error:
            # A block refuses this IP, whatever its status says; another try deepens it.
            retryable = not isinstance(error, BotDetectionError) and error.status in (
                0,
                429,
                500,
                502,
                503,
                504,
            )
            if not retryable or attempt == params.retry.retries:
                raise
            delay_sec = params.retry.backoff_delay(attempt, error.headers)
            logger.debug("fetch %s -> %d, retry in %.1fs", url, error.status, delay_sec)
            attempt += 1
            time.sleep(delay_sec)
    # Per attempt, so a 200 that is really a block sends ``auto`` to the browser.
    params.observe.body_validator(body_out)
    if session.egress and not content.raw_headers:
        for host, cookies_set in landed.items():
            # The body already arrived: losing a cookie must not fail the fetch.
            try:
                if session.profiles.load(session.egress, host) is None:
                    session.profiles.save(
                        session.egress,
                        host,
                        Profile(cookies=cookies_set),
                    )
                else:
                    session.profiles.update_cookies(session.egress, host, cookies_set)
            except OSError:
                logger.warning("could not save cookies for %s", host, exc_info=True)
    return body_out
