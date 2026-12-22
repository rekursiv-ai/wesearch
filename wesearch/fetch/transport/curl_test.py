"""Tests for curl requests, response handling, and per-request pinned connections."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import abc
from pathlib import Path
from threading import Barrier, Lock, Thread
from typing import TYPE_CHECKING, cast, override
from unittest.mock import Mock, PropertyMock, patch
from urllib.parse import urlparse

import importlib
import os
import socket
import stat
import sys
import typing

from curl_cffi import (
    CurlError,
    CurlOpt,
    requests as cc_requests,
)
from curl_cffi.requests import Headers

import pytest

from wesearch.chrome.headers import (
    chrome_headers_for_google,
    chrome_identity_headers,
    host_platform,
)
from wesearch.fetch import (
    ContentParams,
    FetchSession,
    ObserveParams,
    PolicyParams,
    RequestParams,
    RetryParams,
    fetch,
)
from wesearch.fetch.transport import curl
from wesearch.fetch.transport.curl import fetch_curl
from wesearch.fetch.types import ValidatedHost
from wesearch.types.errors import FetchError


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Mapping

    from curl_cffi.requests import Response

    from wesearch.types.params import HttpMethod


# A public egress, so ``fetch`` never probes for one.
_EGRESS = "203.0.113.1"


def lower_headers(kw: Mapping[str, object]) -> dict[str, str]:
    """Return the request headers of a ``Session.request`` mock call, lower-cased.

    Args:
      kw: The call's keyword arguments.

    Returns:
      headers: Header names lower-cased, mapped to their values.

    """
    headers = cast(dict[str, str | None], kw["headers"])
    return {k.lower(): v for k, v in headers.items() if v is not None}


@pytest.fixture(name="session")
def session_fixture() -> Iterator[FetchSession]:
    """Return a session that already knows its egress; close it after."""
    session = FetchSession(egress=_EGRESS)
    yield session
    session.close()


def _response(
    status: int = 200,
    content: bytes | None = b"ok",
    headers: list[tuple[str, str]] | None = None,
) -> Mock:
    """Return a curl_cffi response stand-in with real ``Headers``."""
    return Mock(status_code=status, content=content, headers=Headers(headers or []))


@contextmanager
def _serve(*responses: Mock | Exception) -> Generator[Mock]:
    """Patch every curl_cffi Session to answer with ``responses`` in order."""
    request = Mock(side_effect=list(responses))
    with patch.object(cc_requests.Session, "request", request):
        yield request


@contextmanager
def _pins() -> Generator[list[object]]:
    """Record the ``RESOLVE`` pin of each curl Session ``fetch_curl`` opens."""
    pins: list[object] = []
    recorded = partial(_pinned, pins=pins, opened=curl._opened)
    with patch.object(curl, "_opened", side_effect=recorded):
        yield pins


def _pinned(
    url: str,
    *,
    allow_private_hosts: bool,
    pins: list[object],
    opened: Callable[..., cc_requests.Session[Response]],
) -> cc_requests.Session[Response]:
    """Open a Session as ``opened`` does; append its pin to ``pins``."""
    connection = opened(url, allow_private_hosts=allow_private_hosts)
    pins.append(cast("object", connection.curl_options.get(CurlOpt.RESOLVE)))
    return connection


def _read(events: list[str]) -> bytes:
    """Note in ``events`` that the body was read; return it."""
    events.append("read")
    return b"ok"


def _closed(events: list[str], connection: object) -> None:
    """Note in ``events`` that ``connection`` was closed."""
    del connection
    events.append("close")


def _curl(
    *,
    content: ContentParams | None = None,
    retry: RetryParams | None = None,
    observe: ObserveParams | None = None,
) -> RequestParams:
    """Return request params on the curl transport."""
    return RequestParams(
        content=content or ContentParams(),
        retry=retry or RetryParams(),
        observe=observe or ObserveParams(),
        policy=PolicyParams(transport="curl"),
    )


class TestFetchCurl:
    """The arguments ``fetch_curl`` hands curl_cffi, and how it reads the answer."""

    def test_a_request_hands_curl_cffi_the_whole_contract(
        self,
        session: FetchSession,
    ) -> None:
        with _serve(_response(content=b"body")) as request:
            assert (
                fetch_curl(
                    "https://example.com/path",
                    method="POST",
                    headers={"X-Test": "yes"},
                    body=b"payload",
                    timeout_sec=9.0,
                    connect_timeout_sec=3.0,
                    max_redirects=0,
                    session=session,
                )
                == b"body"
            )
        major = int(cc_requests.impersonate.REAL_TARGET_MAP["chrome"][len("chrome") :])
        request.assert_called_once_with(
            "POST",
            "https://example.com/path",
            headers={
                **chrome_identity_headers(major=major, platform=host_platform()),
                "Origin": "https://example.com",
                "X-Test": "yes",
                "Cache-Control": None,
            },
            data=b"payload",
            impersonate="chrome",
            timeout=(3.0, 9.0),
            allow_redirects=False,
            discard_cookies=True,
        )

    def test_the_defaults_reach_curl_cffi(self, session: FetchSession) -> None:
        hop = _response(302, b"hop", [("Location", "https://example.com/")])
        with _serve(*[hop] * 12) as request:
            # Ten redirects followed; the eleventh 302 is returned as the body.
            assert fetch_curl("https://example.com/", session=session) == b"hop"
        assert request.call_count == 11
        assert request.call_args.kwargs["timeout"] == (10.0, 30.0)
        assert "origin" not in lower_headers(request.call_args_list[0].kwargs)

    @pytest.mark.parametrize("method", ["GET", "HEAD"])
    def test_navigation_sends_no_origin_and_no_data(
        self,
        session: FetchSession,
        method: HttpMethod,
    ) -> None:
        with _serve(_response()) as request:
            fetch_curl("https://example.com/", method=method, session=session)
        assert "origin" not in lower_headers(request.call_args.kwargs)
        assert request.call_args.kwargs["data"] is None

    @pytest.mark.parametrize("host", ["www.google.com", "example.com"])
    def test_only_google_gets_its_matching_browser_integrity_headers(
        self,
        session: FetchSession,
        host: str,
    ) -> None:
        with _serve(_response()) as request:
            fetch_curl(f"https://{host}/", session=session)
        target = cc_requests.impersonate.REAL_TARGET_MAP["chrome"]
        expected = chrome_headers_for_google(
            major=int(target.removeprefix("chrome")),
            platform=host_platform(),
        )
        sent = lower_headers(request.call_args.kwargs)
        if host == "www.google.com":
            assert {name: sent[name] for name in expected} == expected
        else:
            assert not expected.keys() & sent.keys()

    def test_a_none_header_reaches_curl_cffi_so_it_drops_its_own(
        self,
        session: FetchSession,
    ) -> None:
        with _serve(_response()) as request:
            fetch_curl(
                "https://example.com/",
                headers={"Accept-Encoding": None, "User-Agent": None},
                session=session,
            )
        sent = cast(dict[str, str | None], request.call_args.kwargs["headers"])
        assert sent["Accept-Encoding"] is None
        assert sent["User-Agent"] is None

    def test_curl_cffi_is_told_to_drop_a_header_chrome_sends_only_on_reload(
        self,
        session: FetchSession,
    ) -> None:
        with _serve(_response()) as request:
            fetch_curl("https://example.com/", session=session)
        sent = cast(dict[str, str | None], request.call_args.kwargs["headers"])
        assert "Cache-Control" in sent
        assert sent["Cache-Control"] is None

    def test_a_cache_control_the_caller_sets_is_sent(
        self,
        session: FetchSession,
    ) -> None:
        with _serve(_response()) as request:
            fetch_curl(
                "https://example.com/",
                headers={
                    "cache-control": "no-cache",
                    "User-Agent": "Android GSA",
                    "sec-ch-ua-platform": '"Android"',
                },
                session=session,
            )
        sent = cast(dict[str, str | None], request.call_args.kwargs["headers"])
        assert {k.lower(): v for k, v in sent.items()}["cache-control"] == "no-cache"
        assert [k for k in sent if k.lower() == "cache-control"] == ["cache-control"]
        assert lower_headers(request.call_args.kwargs)["user-agent"] == "Android GSA"
        assert (
            lower_headers(request.call_args.kwargs)["sec-ch-ua-platform"] == '"Android"'
        )

    def test_a_status_of_400_raises(self, session: FetchSession) -> None:
        classified = FetchError("https://example.com/path", 400, {}, b"bad")
        with (
            _serve(_response(400, b"bad")),
            patch.object(
                curl,
                "classify_http_error",
                return_value=classified,
            ) as classify,
            pytest.raises(FetchError) as error,
        ):
            fetch_curl("https://example.com/path", session=session)
        assert error.value is classified
        classify.assert_called_once_with("https://example.com/path", 400, {}, b"bad")
        assert (error.value.status, error.value.body) == (400, b"bad")

    def test_an_error_keeps_the_url_and_an_empty_body(
        self,
        session: FetchSession,
    ) -> None:
        with _serve(_response(400, None)), pytest.raises(FetchError) as error:
            fetch_curl("https://example.com/path", session=session)
        assert error.value.url == "https://example.com/path"
        assert error.value.body == b""

    def test_a_curl_error_is_status_zero_at_the_url_it_reached(
        self,
        session: FetchSession,
    ) -> None:
        with (
            _serve(
                _response(302, b"", [("Location", "https://example.com/fail")]),
                CurlError("broken"),
            ),
            pytest.raises(FetchError) as error,
        ):
            fetch_curl("https://example.com/start", session=session)
        assert (error.value.url, error.value.status) == ("https://example.com/fail", 0)
        assert error.value.body == b"broken"

    def test_every_set_cookie_header_is_reported_one_per_line(
        self,
        session: FetchSession,
    ) -> None:
        seen: list[dict[str, str]] = []
        with _serve(
            _response(headers=[("Set-Cookie", "A=1, comma"), ("Set-Cookie", "B=2")]),
        ):
            fetch_curl(
                "https://example.com/",
                on_response=lambda _s, headers, _u: seen.append(headers),
                session=session,
            )
        assert [headers["set-cookie"] for headers in seen] == ["A=1, comma\nB=2"]

    def test_set_cookie_is_read_by_its_lower_case_name(
        self,
        session: FetchSession,
    ) -> None:
        def get_list(name: str) -> list[str]:
            return ["A=1", "B=2"] if name == "set-cookie" else []

        response = _response()
        response.headers = Mock(
            items=Mock(return_value=[("set-cookie", "A=1, B=2")]),
            get_list=Mock(side_effect=get_list),
        )
        seen: list[dict[str, str]] = []
        with _serve(response):
            fetch_curl(
                "https://example.com/",
                on_response=lambda _s, headers, _u: seen.append(headers),
                session=session,
            )
        assert [headers["set-cookie"] for headers in seen] == ["A=1\nB=2"]

    def test_a_response_without_set_cookie_reports_none(
        self,
        session: FetchSession,
    ) -> None:
        seen: list[dict[str, str]] = []
        with _serve(_response(headers=[("X-Test", "yes")])):
            fetch_curl(
                "https://example.com/",
                on_response=lambda _s, headers, _u: seen.append(headers),
                session=session,
            )
        assert seen == [{"x-test": "yes"}]

    def test_the_body_is_read_before_its_connection_closes(
        self,
        session: FetchSession,
    ) -> None:
        events: list[str] = []
        response = _response()
        type(response).content = PropertyMock(side_effect=partial(_read, events))
        with (
            _serve(response) as request,
            patch.object(
                cc_requests.Session,
                "close",
                autospec=True,
                side_effect=partial(_closed, events),
            ),
        ):
            assert fetch_curl("https://example.com/", session=session) == b"ok"
        assert events == ["read", "close"]
        assert "stream" not in request.call_args.kwargs


class TestConnections:
    """One pinned curl_cffi Session per request hop, closed when the hop ends."""

    def test_a_public_only_request_pins_the_ip_it_validated(
        self,
        session: FetchSession,
    ) -> None:
        with _pins() as pins, _serve(_response()):
            fetch_curl("https://example.com/x", session=session)
        assert pins == [["example.com:443:93.184.216.34"]]

    @pytest.mark.parametrize(
        ("url", "resolve"),
        [
            ("https://example.com:8443/x", "example.com:8443:93.184.216.34"),
            ("http://example.com/x", "example.com:80:93.184.216.34"),
        ],
    )
    def test_the_pin_names_the_real_port(
        self,
        session: FetchSession,
        url: str,
        resolve: str,
    ) -> None:
        """``RESOLVE`` is per host:port, so the pin must name the real port.

        An entry naming 443 does not apply to a request on 8443 -- curl falls
        back to its own resolution and the connection is unpinned, with nothing
        reporting that the guard lapsed.
        """
        with _pins() as pins, _serve(_response()):
            fetch_curl(url, session=session)
        assert pins == [[resolve]]

    def test_an_ipv6_pin_is_bracketed(self, session: FetchSession) -> None:
        # `curl` mis-parses an unbracketed IPv6: its colons collide with host:port.
        with (
            patch.object(
                curl,
                "pinned_host",
                return_value=ValidatedHost(host="v6.example", ip="2606:4700:20::1"),
            ),
            _pins() as pins,
            _serve(_response()),
        ):
            fetch_curl("https://v6.example/", session=session)
        assert pins == [["v6.example:443:[2606:4700:20::1]"]]

    def test_an_ipv6_literal_host_is_bracketed(self, session: FetchSession) -> None:
        """Measured: curl refused ``2606:4700:4700::1111:443:[...]`` with error 49."""
        with _pins() as pins, _serve(_response()):
            fetch_curl("https://[2606:4700:4700::1111]/", session=session)
        assert pins == [["[2606:4700:4700::1111]:443:[2606:4700:4700::1111]"]]

    def test_allowing_private_hosts_skips_the_pin(self, session: FetchSession) -> None:
        with _pins() as pins, _serve(_response()):
            fetch_curl(
                "http://127.0.0.1:8080/",
                allow_private_hosts=True,
                session=session,
            )
        assert pins == [None]

    def test_private_hosts_are_refused_by_default(self, session: FetchSession) -> None:
        with (
            _pins() as pins,
            _serve() as request,
            pytest.raises(ValueError, match="non-public"),
        ):
            fetch_curl("http://127.0.0.1/", session=session)
        request.assert_not_called()
        assert pins == []

    def test_a_cross_host_redirect_opens_a_second_pinned_connection(
        self,
        session: FetchSession,
    ) -> None:
        with (
            _pins() as pins,
            _serve(
                _response(302, b"", [("Location", "https://other.com/final")]),
                _response(content=b"done"),
            ),
        ):
            assert fetch_curl("https://example.com/start", session=session) == b"done"
        assert pins == [
            ["example.com:443:93.184.216.34"],
            ["other.com:443:93.184.216.34"],
        ]

    def test_a_same_origin_redirect_opens_a_pinned_connection_of_its_own(
        self,
        session: FetchSession,
    ) -> None:
        with (
            _pins() as pins,
            _serve(_response(302, b"", [("Location", "/next")]), _response()),
        ):
            fetch_curl("https://example.com/start", session=session)
        assert pins == [["example.com:443:93.184.216.34"]] * 2

    @pytest.mark.usefixtures("curl_warm")
    @pytest.mark.parametrize(
        ("path", "outcome"),
        [("/ok", b"ok"), ("/fail", 500), ("/hop", b"ok"), ("", 0)],
        ids=["ok", "http_error", "redirected", "refused"],
    )
    def test_a_fetch_leaves_no_pipe_or_socket_open_while_the_session_lives(
        self,
        session: FetchSession,
        path: str,
        outcome: bytes | int,
    ) -> None:
        """Each hop's curl handle closes as the hop ends, on whichever thread.

        A handle holds two pipes and a socket. Kept per thread and host for the
        session's life, they ran a long-lived agent out of macOS's 256 descriptors.
        """
        before = _pipes_and_sockets()
        start = Barrier(4, timeout=5)
        with (
            patch.object(curl, "pinned_host", side_effect=_loopback_pin),
            ThreadPoolExecutor(4) as pool,
        ):
            with _serving() as server:
                port = server.server_address[1] if path else _closed_port()
                url = f"http://{{host}}.test:{port}{path}"
                answers = [
                    pool.submit(_fetch_each_host, url, start=start, session=session)
                    for _ in range(4)
                ]
                answered = [answer.result() for answer in answers]
            # Counted while the pool's threads and the session live, as a server's do.
            left = _pipes_and_sockets() - before
        assert answered == [[outcome] * 6] * 4
        assert left == set()


@pytest.fixture(name="curl_warm", scope="module")
def curl_warm_fixture() -> None:
    """Send one request, so the socket the first request opens for good is not counted.

    Measured on macOS: a Unix socket that outlives every Session.
    """
    with (
        _serving() as server,
        FetchSession() as session,
        patch.object(curl, "pinned_host", side_effect=_loopback_pin),
    ):
        fetch_curl(f"http://warm.test:{server.server_address[1]}/ok", session=session)


class _Server(ThreadingHTTPServer):
    """A loopback server that joins every connection's thread when closed."""

    # ``ThreadingHTTPServer`` makes them daemons, which ``server_close`` does not
    # join, so a connection's socket could outlive the count of what is left open.
    daemon_threads = False

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Answer)
        self._lock = Lock()
        self._connections: set[socket.socket] = set()

    @override
    def process_request(
        self,
        request: socket.socket | tuple[bytes, socket.socket],
        client_address: tuple[str, int] | str,
    ) -> None:
        assert isinstance(request, socket.socket)
        with self._lock:
            self._connections.add(request)
        super().process_request(request, client_address)

    @override
    def shutdown_request(
        self,
        request: socket.socket | tuple[bytes, socket.socket],
    ) -> None:
        assert isinstance(request, socket.socket)
        with self._lock:
            self._connections.discard(request)
        super().shutdown_request(request)

    def hang_up(self) -> None:
        """End every kept-alive connection, so its thread stops waiting to read."""
        with self._lock:
            connections = list(self._connections)
        for connection in connections:
            with suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)


class _Answer(BaseHTTPRequestHandler):
    """Answers ``/fail`` with 500, ``/hop`` with a redirect to ``/ok``, others 200.

    Kept alive, as real servers keep it, so a handle left open holds its socket.
    No read deadline: a loaded client can take long to send its request, and a
    deadline hung up on it first. ``_Server.hang_up`` ends idle connections.
    """

    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        if self.path == "/hop":
            self.send_response(302)
            self.send_header("Location", "/ok")
        else:
            self.send_response(500 if self.path == "/fail" else 200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    @override
    def log_message(self, format: str, *args: object) -> None:
        del format, args


@contextmanager
def _serving() -> Generator[_Server]:
    """Serve on loopback; on exit, stop once every connection has ended."""
    server = _Server()
    thread = Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.01},
        daemon=True,
    )
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.hang_up()
        server.server_close()


# Four threads over six hosts, each host fetched from each thread.
def _fetch_each_host(
    url: str,
    *,
    start: Barrier,
    session: FetchSession,
) -> list[bytes | int]:
    """Fetch ``url`` for hosts a to f; return each body or error status."""
    start.wait()
    answers: list[bytes | int] = []
    for host in "abcdef":
        try:
            answers.append(fetch_curl(url.format(host=host), session=session))
        except FetchError as error:
            answers.append(error.status)
    return answers


def _loopback_pin(url: str, *, allow_private_hosts: bool) -> ValidatedHost:
    """Pin ``url``'s host to loopback, as a validated public address would be."""
    del allow_private_hosts
    return ValidatedHost(host=urlparse(url).hostname or "", ip="127.0.0.1")


def _closed_port() -> int:
    """Return a loopback port nothing listens on."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return cast(tuple[str, int], probe.getsockname())[1]


def _pipes_and_sockets() -> set[tuple[int, int, int]]:
    """Return this process's open pipes and sockets as ``(fd, device, inode)``."""
    held: set[tuple[int, int, int]] = set()
    for entry in Path("/dev/fd").iterdir():
        fd = int(entry.name)
        try:
            info = os.fstat(fd)
        except OSError:  # The listing's own descriptor, closed once it is read.
            continue
        if stat.S_ISFIFO(info.st_mode) or stat.S_ISSOCK(info.st_mode):
            held.add((fd, info.st_dev, info.st_ino))
    return held


class TestThroughFetch:
    """``fetch`` on the curl transport: cookies, redirects, and retries."""

    def test_a_get_impersonates_chrome_and_returns_the_body(
        self,
        session: FetchSession,
    ) -> None:
        with _serve(_response(content=b"hello")) as request:
            assert fetch("https://example.com", session=session) == b"hello"
        kwargs = request.call_args.kwargs
        assert kwargs["impersonate"] == "chrome"
        assert kwargs["allow_redirects"] is False
        assert kwargs["discard_cookies"] is True

    def test_caller_cookies_ride_one_cookie_header(self, session: FetchSession) -> None:
        with _serve(_response()) as request:
            fetch(
                "https://example.com",
                request=_curl(
                    content=ContentParams(
                        headers={"cookie": "a=1"},
                        cookies={"b": "2", "CONSENT": "YES+"},
                    ),
                ),
                session=session,
            )
        kwargs = request.call_args.kwargs
        sent = cast(dict[str, str], kwargs["headers"])
        assert [v for k, v in sent.items() if k.lower() == "cookie"] == [
            "a=1; b=2; CONSENT=YES+",
        ]
        assert "cookies" not in kwargs
        assert kwargs["discard_cookies"] is True

    def test_a_post_redirected_cross_origin_names_the_new_origin(
        self,
        session: FetchSession,
    ) -> None:
        with _serve(
            _response(307, b"", [("Location", "https://b.com/land")]),
            _response(content=b"done"),
        ) as request:
            fetch(
                "https://a.com/submit",
                request=_curl(content=ContentParams(method="POST", data={"x": "1"})),
                session=session,
            )
        assert lower_headers(request.call_args.kwargs)["origin"] == "https://b.com"

    def test_the_redirect_cap_returns_the_last_3xx_body(
        self,
        session: FetchSession,
    ) -> None:
        seen: list[str] = []
        with _serve(
            _response(302, b"", [("Location", "https://a.com/1")]),
            _response(302, b"", [("Location", "https://a.com/2")]),
            _response(302, b"final 3xx", [("Location", "/3")]),
        ):
            body = fetch(
                "https://a.com/start",
                request=_curl(
                    retry=RetryParams(max_redirects=2),
                    observe=ObserveParams(on_redirect=seen.append),
                ),
                session=session,
            )
        assert body == b"final 3xx"
        assert seen == ["https://a.com/1", "https://a.com/2"]

    def test_max_redirects_zero_returns_the_3xx_body(
        self,
        session: FetchSession,
    ) -> None:
        with _serve(
            _response(302, b"redirect body", [("Location", "https://example.com/o")]),
        ) as request:
            body = fetch(
                "https://example.com",
                request=_curl(retry=RetryParams(max_redirects=0)),
                session=session,
            )
        assert body == b"redirect body"
        assert request.call_count == 1

    def test_a_challenge_status_raises_with_its_body(
        self,
        session: FetchSession,
    ) -> None:
        # ``classify_challenge`` matches on markup, so the error body must be the
        # page curl_cffi already decoded.
        html = b"<!DOCTYPE html><html>Just a moment...</html>"
        with (
            _serve(_response(403, html, [("server", "cloudflare")])),
            pytest.raises(FetchError) as error,
        ):
            fetch("https://example.com", request=_curl(), session=session)
        assert (error.value.status, error.value.body) == (403, html)

    def test_raw_headers_keep_a_caller_user_agent(self, session: FetchSession) -> None:
        with _serve(_response()) as request:
            fetch(
                "https://example.com",
                request=_curl(
                    content=ContentParams(
                        headers={"User-Agent": "custom"},
                        raw_headers=True,
                    ),
                ),
                session=session,
            )
        sent = lower_headers(request.call_args.kwargs)
        assert sent["user-agent"] == "custom"
        assert "content-type" not in sent

    @pytest.mark.parametrize(
        "content",
        [
            ContentParams(method="POST", data={"x": "1"}),
            ContentParams(method="POST", json={"x": 1}),
        ],
    )
    def test_a_303_turns_the_post_into_a_bodyless_get(
        self,
        session: FetchSession,
        content: ContentParams,
    ) -> None:
        with _serve(
            _response(303, b"", [("Location", "https://example.com/result")]),
            _response(content=b"got it"),
        ) as request:
            body = fetch(
                "https://example.com/submit",
                request=_curl(content=content),
                session=session,
            )
        assert body == b"got it"
        first, second = request.call_args_list
        assert "content-type" in lower_headers(first.kwargs)
        assert second.args[0] == "GET"
        assert second.kwargs["data"] is None
        assert "content-type" not in lower_headers(second.kwargs)

    def test_a_connection_error_is_retried(self, session: FetchSession) -> None:
        with (
            _serve(CurlError("connection refused"), _response(content=b"ok")),
            patch("wesearch.fetch.fetch.time.sleep"),
        ):
            assert (
                fetch(
                    "https://example.com",
                    request=_curl(retry=RetryParams(retries=1)),
                    session=session,
                )
                == b"ok"
            )

    def test_a_persistent_connection_error_raises_after_the_retries(
        self,
        session: FetchSession,
    ) -> None:
        with (
            _serve(*[CurlError("refused")] * 3),
            patch("wesearch.fetch.fetch.time.sleep"),
            pytest.raises(FetchError) as error,
        ):
            fetch(
                "https://example.com",
                request=_curl(retry=RetryParams(retries=2)),
                session=session,
            )
        assert error.value.status == 0
        assert b"refused" in error.value.body


def test_curl_is_available_where_it_imports() -> None:
    curl.curl_available.cache_clear()
    try:
        assert curl.curl_available()
    finally:
        curl.curl_available.cache_clear()


def test_curl_is_unavailable_where_its_native_library_fails(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(name: str) -> object:
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", broken)
    curl.curl_available.cache_clear()
    try:
        assert not curl.curl_available()
        assert not curl.curl_available()
    finally:
        curl.curl_available.cache_clear()
    assert caplog.text.count("curl_cffi is unavailable") == 1


class _NoCurlCffi(abc.MetaPathFinder):
    """Refuse every ``curl_cffi`` import, as an interpreter without it would."""

    @override
    def find_spec(self, fullname: str, path: object, target: object = None) -> None:
        """Raise for ``curl_cffi`` and its modules; leave any other to the next finder."""
        del path, target
        if fullname.partition(".")[0] == "curl_cffi":
            raise ModuleNotFoundError(fullname, name=fullname)


def test_fetch_imports_and_resolves_stdlib_without_curl_cffi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The package imports afresh with no curl_cffi to import, and falls back.

    In process, not a fresh interpreter (147 ms): every ``wesearch`` and
    ``curl_cffi`` module is dropped, any import of ``curl_cffi`` raises, and the
    fetch package is imported anew; all of it is put back after.
    """
    for name in [*sys.modules]:
        if name.partition(".")[0] == "curl_cffi" or name.startswith("wesearch"):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_NoCurlCffi(), *sys.meta_path])
    before = set(sys.modules)
    try:
        from wesearch.fetch import (  # noqa: PLC0415 -- imported anew, without curl_cffi.
            ContentParams as FreshParams,
            resolve_transport,
        )

        hints = typing.get_type_hints(FreshParams)
        transport = resolve_transport("curl")
    finally:
        for name in set(sys.modules) - before:
            del sys.modules[name]

    assert FreshParams is not ContentParams
    assert hints
    assert transport == "stdlib"


if __name__ == "__main__":
    from wesearch.lib.testing.runner import test_main

    test_main(__file__)
