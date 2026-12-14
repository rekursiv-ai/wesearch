"""Tests for a wesearch session's connection to a paired Chrome profile."""

from __future__ import annotations

from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, override

import os
import secrets
import socket
import threading

import pytest

from wesearch.chrome import bridge, extension
from wesearch.chrome.bridge import Frame, Pairing
from wesearch.fetch.transport.zendriver import BrowserUnavailableError
from wesearch.fetch.types import FetchSession
from wesearch.types.errors import FetchError


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Sequence

    from treekle import PlainTree


_PROFILE = "0123456789abcdef"
_TOKEN = secrets.token_hex(8)


class _Host:
    """A scripted native host on the far end of a socket pair."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.received: list[Frame] = []
        self.answer: Callable[[Frame], Frame | None] = _ok
        self.arrived = threading.Condition()

    def send(self, frame: Frame) -> None:
        self.sock.sendall(bridge.encode(frame))

    def receive(self) -> Frame | None:
        self.sock.settimeout(2)
        return bridge.receive_frame(self.sock)

    def welcome(self, profile: str = _PROFILE) -> None:
        hello = self.receive()
        if hello is None:
            return
        self.received.append(hello)
        self.send(
            {"type": "welcome", "session": "s1", "profile": profile, "label": "Work"},
        )

    def serve(self) -> None:
        """Answer each call with ``self.answer`` until the session goes."""
        self.sock.settimeout(None)
        try:
            while (frame := bridge.receive_frame(self.sock)) is not None:
                with self.arrived:
                    self.received.append(frame)
                    self.arrived.notify_all()
                reply = self.answer(frame) if frame["type"] == "call" else None
                if reply is not None:
                    self.send(reply)
        except OSError:
            return

    def wait_for(self, kind: str, *, request: int = 0, op: str = "") -> Frame:
        """Return the first frame received of ``kind`` (and ``request`` or ``op``)."""

        def found() -> Frame | None:
            return next(
                (
                    f
                    for f in self.received
                    if f["type"] == kind
                    and (not request or f.get("request") == request)
                    and (not op or f.get("op") == op)
                ),
                None,
            )

        with self.arrived:
            assert self.arrived.wait_for(lambda: found() is not None, timeout=2)
            frame = found()
        assert frame is not None
        return frame


def _silent(frame: Frame) -> Frame | None:
    del frame
    return None


def _not_owned(frame: Frame) -> Frame:
    return {
        "type": "result",
        "call": frame.get("call", 0),
        "ok": False,
        "error": {"code": "not_owned", "message": "Tab not found.", "status": 0},
    }


def _ok(frame: Frame) -> Frame:
    return {
        "type": "result",
        "call": frame.get("call", 0),
        "ok": True,
        "value": {"op": frame.get("op", "")},
    }


@pytest.fixture(autouse=True)
def readers_end_with_their_test() -> Iterator[None]:
    """Join every connection's reader before the test ends.

    A reader runs until its socket closes, which a test's own teardown does; a
    failure in it then belongs to that test rather than to no test at all.
    """
    yield
    for thread in _readers():
        thread.join(timeout=5)


@pytest.fixture
def connected() -> Iterator[tuple[extension.ExtensionConnection, _Host]]:
    ours, theirs = socket.socketpair()
    far = _Host(theirs)
    # Teardown only hangs up the sockets, which ends the reader as a host
    # hang-up would: it runs none of the code under test, so cannot fail in
    # its place.
    with theirs, ours:
        welcomed = threading.Thread(target=far.welcome)
        welcomed.start()
        connection = extension.ExtensionConnection.open(
            ours,
            token=_TOKEN,
            label="agent",
        )
        welcomed.join()
        serving = threading.Thread(target=far.serve, daemon=True)
        serving.start()
        yield connection, far
        _hang_up((ours, theirs), threads=(serving, *_readers()))


def _readers() -> list[threading.Thread]:
    """Return the running readers of every extension connection."""
    return [t for t in threading.enumerate() if t.name == "wesearch-extension"]


def _hang_up(
    socks: Sequence[socket.socket],
    *,
    threads: Sequence[threading.Thread],
) -> None:
    """Wake the ``threads`` reading ``socks``, join them, then close ``socks``."""
    # A shutdown, not a close alone, wakes a thread blocked reading.
    for sock in socks:
        with suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
    # Joined before the close: a thread the scheduler has yet to run would
    # otherwise find its socket closed (EBADF) or its number reused.
    for thread in threads:
        thread.join(timeout=5)
    stuck = [thread.name for thread in threads if thread.is_alive()]
    assert not stuck, f"Threads did not end at the hang-up: {stuck}"
    for sock in socks:
        sock.close()


class _LateThread(threading.Thread):
    """Serves ``far`` only once joined, as if the scheduler started it late."""

    def __init__(self, far: _Host) -> None:
        super().__init__(target=far.serve, daemon=True)
        self.joined = threading.Event()

    @override
    def run(self) -> None:
        self.joined.wait()
        super().run()

    @override
    def join(self, timeout: float | None = None) -> None:
        self.joined.set()
        super().join(timeout)


def test_a_hang_up_closes_a_socket_only_once_its_thread_is_done() -> None:
    ours, theirs = socket.socketpair()
    late = _LateThread(_Host(theirs))
    late.start()
    _hang_up((ours, theirs), threads=(late,))
    assert not late.is_alive()
    assert theirs.fileno() == -1


def test_open_authenticates_with_the_pairing_token(
    connected: tuple[extension.ExtensionConnection, _Host],
) -> None:
    connection, far = connected
    assert far.received[0] == {"type": "hello", "token": _TOKEN, "label": "agent"}
    assert connection.session == "s1"
    assert connection.profile == _PROFILE
    assert connection.label == "Work"


def test_open_reports_a_refused_session() -> None:
    ours, theirs = socket.socketpair()
    far = _Host(theirs)

    def refuse() -> None:
        far.receive()
        far.send(
            {
                "type": "result",
                "call": 0,
                "ok": False,
                "error": {"code": "invalid", "message": "Refused."},
            },
        )

    thread = threading.Thread(target=refuse)
    thread.start()
    with pytest.raises(BrowserUnavailableError, match="Refused"):
        extension.ExtensionConnection.open(ours, token=_TOKEN, label="agent")
    thread.join()
    theirs.close()


def test_open_refuses_a_host_that_answers_for_another_profile() -> None:
    ours, theirs = socket.socketpair()
    far = _Host(theirs)
    thread = threading.Thread(target=far.welcome, args=("fedcba9876543210",))
    thread.start()
    with pytest.raises(BrowserUnavailableError, match="another profile"):
        extension.ExtensionConnection.open(
            ours,
            token=_TOKEN,
            label="agent",
            profile=_PROFILE,
        )
    thread.join()
    theirs.close()


def test_open_reports_a_host_that_hangs_up() -> None:
    ours, theirs = socket.socketpair()
    theirs.close()
    with pytest.raises(BrowserUnavailableError, match="connect"):
        extension.ExtensionConnection.open(ours, token=_TOKEN, label="agent")


def test_a_call_returns_its_own_result(
    connected: tuple[extension.ExtensionConnection, _Host],
) -> None:
    connection, far = connected
    assert connection.call("tabs", {}, timeout_sec=2) == {"op": "tabs"}
    sent = far.wait_for("call", op="tabs")
    assert sent.get("params") == {}


def test_a_failed_call_raises_its_code_and_message(
    connected: tuple[extension.ExtensionConnection, _Host],
) -> None:
    connection, far = connected
    far.answer = _not_owned
    with pytest.raises(extension.ExtensionError, match="Tab not found") as error:
        connection.call("tab.close", {"tab": "x"}, timeout_sec=2)
    assert error.value.code == "not_owned"


def test_a_call_that_outlives_its_deadline_is_not_sent_again(
    connected: tuple[extension.ExtensionConnection, _Host],
) -> None:
    connection, far = connected
    far.answer = _silent
    with pytest.raises(TimeoutError):
        connection.call("tab.mouse", {"tab": "x"}, timeout_sec=0.05)
    far.answer = _ok
    assert connection.call("tabs", {}, timeout_sec=2) == {"op": "tabs"}
    calls = [f.get("op") for f in far.received if f["type"] == "call"]
    assert calls == ["tab.mouse", "tabs"]


def test_a_lost_host_fails_pending_and_later_calls(
    connected: tuple[extension.ExtensionConnection, _Host],
) -> None:
    connection, far = connected

    def hang_up(frame: Frame) -> None:
        del frame
        far.sock.shutdown(socket.SHUT_RDWR)

    far.answer = hang_up
    with pytest.raises(BrowserUnavailableError, match="disconnected"):
        connection.call("tabs", {}, timeout_sec=2)
    assert not connection.alive
    with pytest.raises(BrowserUnavailableError, match="disconnected"):
        connection.call("tabs", {}, timeout_sec=2)


def test_close_ends_the_session_once(
    connected: tuple[extension.ExtensionConnection, _Host],
) -> None:
    connection, far = connected
    connection.shutdown()
    connection.shutdown()
    ends = [f for f in far.received if f.get("op") == "session.end"]
    assert len(ends) == 1
    assert ends[0].get("params") == {"reason": "end"}
    assert not connection.alive


def _decision(far: _Host, details: dict[str, PlainTree]) -> bool:
    request = len(far.received) + 1
    far.send({"type": "decide", "request": request, "details": details})
    return far.wait_for("decision", request=request).get("allow", False)


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("http://93.184.216.34/", True),
        ("http://10.0.0.1/", False),
        ("http://127.0.0.1:8080/", False),
        ("file:///etc/passwd", False),
    ],
)
def test_requests_reach_only_public_hosts(
    connected: tuple[extension.ExtensionConnection, _Host],
    url: str,
    allowed: bool,
) -> None:
    _, far = connected
    assert _decision(far, {"ticket": "t", "url": url, "document": False}) is allowed


def test_a_tab_policy_may_admit_private_hosts(
    connected: tuple[extension.ExtensionConnection, _Host],
) -> None:
    connection, far = connected
    with connection.policy("t", extension.TabPolicy(allow_private_hosts=True)):
        assert _decision(far, {"ticket": "t", "url": "http://127.0.0.1:1/"})
    far.received.clear()
    assert not _decision(far, {"ticket": "t", "url": "http://127.0.0.1:1/"})


def test_redirects_past_the_budget_or_the_callback_are_refused(
    connected: tuple[extension.ExtensionConnection, _Host],
) -> None:
    connection, far = connected
    seen: list[str] = []

    def on_redirect(url: str) -> None:
        seen.append(url)
        if "stop" in url:
            raise ValueError("stopped")

    policy = extension.TabPolicy(max_redirects=1, on_redirect=on_redirect)
    with connection.policy("t", policy):
        hop: dict[str, PlainTree] = {"ticket": "t", "document": True, "redirect": True}
        assert _decision(far, {**hop, "url": "http://93.184.216.34/a"})
        assert not _decision(far, {**hop, "url": "http://93.184.216.34/b"})
    assert seen == ["http://93.184.216.34/a"]
    assert isinstance(policy.error, extension.ExtensionError)
    stop = extension.TabPolicy(on_redirect=on_redirect)
    with connection.policy("u", stop):
        url = "http://93.184.216.34/stop"
        redirect: dict[str, PlainTree] = {
            "ticket": "u",
            "document": True,
            "redirect": True,
        }
        assert not _decision(far, {**redirect, "url": url})
    assert isinstance(stop.error, ValueError)


def test_events_are_kept_boundedly(
    connected: tuple[extension.ExtensionConnection, _Host],
) -> None:
    connection, far = connected
    for n in range(extension.MAX_EVENTS + 3):
        far.send({"type": "event", "event": {"n": n}})
    # Frames arrive in order: once this call's result is back, every event is in.
    assert connection.call("tabs", {}, timeout_sec=2) == {"op": "tabs"}
    events = connection.events()
    assert len(events) == extension.MAX_EVENTS
    assert events[-1] == {"n": extension.MAX_EVENTS + 2}


def test_stray_frames_reach_no_call(
    connected: tuple[extension.ExtensionConnection, _Host],
) -> None:
    connection, far = connected

    def stray_first(frame: Frame) -> Frame:
        far.send({"type": "result", "call": 999, "ok": True, "value": {}})
        far.send({"type": "noise"})
        return _ok(frame)

    far.answer = stray_first
    assert connection.call("tabs", {}, timeout_sec=2) == {"op": "tabs"}


def test_a_malformed_frame_ends_the_connection(
    connected: tuple[extension.ExtensionConnection, _Host],
) -> None:
    connection, far = connected

    def garble(frame: Frame) -> None:
        del frame
        far.sock.sendall(b"\x01\x00\x00\x00[")

    far.answer = garble
    with pytest.raises(BrowserUnavailableError, match="disconnected"):
        connection.call("tabs", {}, timeout_sec=2)
    assert not connection.alive


def test_a_session_whose_end_fails_still_closes(
    connected: tuple[extension.ExtensionConnection, _Host],
) -> None:
    connection, far = connected
    far.answer = _not_owned
    connection.shutdown()
    assert not connection.alive
    assert far.wait_for("call", op="session.end").get("params") == {"reason": "end"}
    connection.close()


def test_a_closed_session_ends_without_a_call() -> None:
    ours, theirs = socket.socketpair()
    with theirs:
        connection = extension.ExtensionConnection(
            ours,
            session="s",
            profile=_PROFILE,
            label="L",
        )
        connection.close()
        connection.shutdown()
        theirs.settimeout(2)
        assert bridge.receive_frame(theirs) is None


def test_a_call_that_cannot_be_written_reports_the_loss() -> None:
    ours, theirs = socket.socketpair()
    with theirs:
        connection = extension.ExtensionConnection(
            ours,
            session="s",
            profile=_PROFILE,
            label="L",
        )
        ours.shutdown(socket.SHUT_WR)
        with pytest.raises(BrowserUnavailableError, match="disconnected"):
            connection.call("tabs", {}, timeout_sec=2)
        assert connection.reported
        assert not connection.alive


@pytest.fixture
def pair() -> Iterator[Callable[..., None]]:
    """Advertise profiles whose hosts accept on abstract sockets."""
    opened: list[socket.socket] = []

    def advertise(*profiles: str) -> None:
        for profile in profiles:
            listener = socket.socket(socket.AF_UNIX)
            address = f"\0wesearch-test-{secrets.token_hex(8)}"
            listener.bind(address)
            listener.listen()
            opened.append(listener)
            bridge.write_pairing(
                Pairing(
                    profile=profile,
                    label="Same",
                    address=address,
                    token=f"token-{profile}",
                    pid=os.getpid(),
                ),
            )
            accepting = threading.Thread(
                target=_accept,
                args=(listener, profile, opened),
                daemon=True,
            )
            accepting.start()
            threads.append(accepting)

    threads: list[threading.Thread] = []
    yield advertise
    # A shutdown also wakes a thread blocked in accept.
    _hang_up(opened, threads=threads)


def _accept(listener: socket.socket, profile: str, opened: list[socket.socket]) -> None:
    try:
        conn = listener.accept()[0]
    except OSError:
        return
    opened.append(conn)
    far = _Host(conn)
    # The test may shut the host's socket down before or while it answers.
    with suppress(OSError):
        far.welcome(profile)
        far.serve()


def test_a_session_connects_to_its_selected_profile_and_keeps_it(
    pair: Callable[..., None],
) -> None:
    pair(_PROFILE, "fedcba9876543210")
    session = FetchSession(browser_backend="extension", browser_profile=_PROFILE)
    try:
        first = extension.connection(session)
        assert extension.connection(session) is first
        assert first.profile == _PROFILE
    finally:
        session.close()


def test_an_ambiguous_profile_is_refused_before_connecting(
    pair: Callable[..., None],
) -> None:
    pair(_PROFILE, "fedcba9876543210")
    session = FetchSession(browser_backend="extension")
    with pytest.raises(ValueError, match="Several"):
        extension.connection(session)
    assert session.extension is None


def _another_user(sock: socket.socket) -> int:
    del sock
    return os.getuid() + 1


def test_a_host_that_is_gone_or_another_users_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    pair: Callable[..., None],
) -> None:
    bridge.write_pairing(
        Pairing(
            profile=_PROFILE,
            label="Gone",
            address=f"\0wesearch-test-{secrets.token_hex(8)}",
            token=_TOKEN,
            pid=os.getpid(),
        ),
    )
    session = FetchSession(browser_backend="extension", browser_profile=_PROFILE)
    with pytest.raises(BrowserUnavailableError, match="not reachable"):
        extension.connection(session)
    pair(_PROFILE)
    monkeypatch.setattr(bridge, "peer_uid", _another_user)
    with pytest.raises(BrowserUnavailableError, match="another user"):
        extension.connection(session)
    assert session.extension is None


def test_a_loss_a_call_already_reported_reconnects_at_once(
    pair: Callable[..., None],
) -> None:
    pair(_PROFILE)
    session = FetchSession(browser_backend="extension", browser_profile=_PROFILE)
    try:
        first = extension.connection(session)
        first.close()
        with pytest.raises(BrowserUnavailableError, match="disconnected"):
            first.call("tabs", {}, timeout_sec=2)
        pair(_PROFILE)
        second = extension.connection(session)
        assert second is not first
        assert second.alive
    finally:
        session.close()


def test_an_isolated_session_has_no_extension_connection() -> None:
    session = FetchSession(browser_backend="isolated")
    with pytest.raises(ValueError, match="isolated"):
        extension.connection(session)


def test_an_unpaired_profile_is_unavailable_not_replaced() -> None:
    session = FetchSession(browser_backend="extension", browser_profile=_PROFILE)
    with pytest.raises(BrowserUnavailableError, match="not connected"):
        extension.connection(session)


def test_a_lost_connection_is_reported_once_then_reconnected_afresh(
    pair: Callable[..., None],
) -> None:
    pair(_PROFILE)
    session = FetchSession(browser_backend="extension", browser_profile=_PROFILE)
    try:
        first = extension.connection(session)
        first.close()
        with pytest.raises(BrowserUnavailableError, match="lost"):
            extension.connection(session)
        assert session.extension is None
    finally:
        session.close()


class _Fetcher:
    """A paired profile that loads pages from a script."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, PlainTree]]] = []
        self.pages = ["<html><body><p>Signed in as Ada</p></body></html>"]
        self.status = 200
        self.failure: Exception | None = None
        self.render_failure: Exception | None = None
        self.close_failure: Exception | None = None
        self.policies: dict[str, extension.TabPolicy] = {}
        self.after_open: Callable[[dict[str, PlainTree]], None] = _unchanged

    def call(
        self,
        op: str,
        params: dict[str, PlainTree],
        *,
        timeout_sec: float,
    ) -> dict[str, PlainTree]:
        assert timeout_sec > 0
        self.calls.append((op, params))
        if op == "tab.open":
            if self.failure is not None:
                raise self.failure
            self.after_open(params)
            return {
                "tab": "temp",
                "url": "https://site.example/home",
                "title": "Home",
                "status": self.status,
                "headers": {"content-type": "text/html", "set-cookie": "sid=secret"},
                "hops": [
                    {
                        "status": 302,
                        "headers": {"location": "/home", "set-cookie": "a=b"},
                        "url": "https://site.example/",
                    },
                ],
                "error_page": False,
            }
        if op == "tab.evaluate":
            if self.render_failure is not None:
                raise self.render_failure
            page = self.pages.pop(0) if len(self.pages) > 1 else self.pages[0]
            return {"value": page}
        if op == "tab.ready":
            return {}
        assert op == "tab.close"
        if self.close_failure is not None:
            raise self.close_failure
        return {"tab": "temp", "url": "", "title": ""}

    @contextmanager
    def policy(
        self,
        ticket: str,
        policy: extension.TabPolicy,
    ) -> Generator[extension.TabPolicy]:
        self.policies[ticket] = policy
        yield policy

    def ops(self) -> list[str]:
        return [op for op, _ in self.calls]


@pytest.fixture
def fetcher(monkeypatch: pytest.MonkeyPatch) -> tuple[_Fetcher, FetchSession]:
    fake = _Fetcher()
    session = FetchSession(browser_backend="extension")

    def connect(requested: FetchSession) -> _Fetcher:
        assert requested is session
        return fake

    monkeypatch.setattr(extension, "connection", connect)
    monkeypatch.setattr(extension, "pinned_host", _public)
    return fake, session


def _unchanged(params: dict[str, PlainTree]) -> None:
    del params


def _public(url: str, *, allow_private_hosts: bool) -> str:
    del allow_private_hosts
    if "private" in url:
        raise ValueError("Refusing a private host.")
    return "site.example"


def test_a_browser_fetch_reads_the_page_in_a_temporary_tab_and_closes_it(
    fetcher: tuple[_Fetcher, FetchSession],
) -> None:
    fake, session = fetcher
    seen: list[tuple[int, dict[str, str], str]] = []
    body = extension.fetch_extension(
        "https://site.example/",
        headers={
            "Authorization": "Basic dXNlcjpwYXNz",
            "Cookie": "copied=1",
            "Accept-Language": "en",
            "X-Gone": None,
        },
        timeout_sec=5,
        on_response=lambda status, headers, url: seen.append((status, headers, url)),
        session=session,
    )
    assert body == b"<html><body><p>Signed in as Ada</p></body></html>"
    assert fake.ops()[0] == "tab.open"
    assert fake.ops()[-1] == "tab.close"
    opened = fake.calls[0][1]
    assert opened["keep"] is False
    assert opened["url"] == "https://site.example/"
    assert opened["credentials"] == {"Authorization": "Basic dXNlcjpwYXNz"}
    assert opened["headers"] == {"Accept-Language": "en"}
    ticket = str(opened["ticket"])
    assert fake.policies[ticket].allow_private_hosts is False
    # The profile's sign-in stays in Chrome: no cookie reaches the HTTP side.
    assert seen == [
        (302, {"location": "/home"}, "https://site.example/"),
        (200, {"content-type": "text/html"}, "https://site.example/home"),
    ]


def test_a_browser_fetch_waits_out_a_shell_until_it_fills(
    fetcher: tuple[_Fetcher, FetchSession],
) -> None:
    fake, session = fetcher
    shell = "<html><head><script src=app.js></script></head><body><div id=root></div></body></html>"
    fake.pages = [
        shell,
        "<html><body><article>" + "Filled. " * 40 + "</article></body></html>",
    ]
    body = extension.fetch_extension(
        "https://site.example/",
        shell_poll_sec=0,
        session=session,
    )
    assert b"Filled." in body
    assert fake.ops().count("tab.evaluate") == 2


@pytest.mark.parametrize("status", [404, 503])
def test_a_browser_fetch_reports_the_page_status(
    fetcher: tuple[_Fetcher, FetchSession],
    status: int,
) -> None:
    fake, session = fetcher
    fake.status = status
    with pytest.raises(FetchError) as error:
        extension.fetch_extension("https://site.example/", session=session)
    assert error.value.status == status
    assert fake.ops()[-1] == "tab.close"


@pytest.mark.parametrize(
    ("failure", "raised"),
    [
        (
            extension.ExtensionError("pending", "Site access awaits approval."),
            ValueError,
        ),
        (extension.ExtensionError("denied", "Site access was denied."), ValueError),
        (
            extension.ExtensionError("navigation", "net::ERR_FAILED", status=0),
            FetchError,
        ),
        (extension.ExtensionError("timeout", "Too slow."), FetchError),
    ],
)
def test_a_browser_fetch_that_never_loaded_leaves_no_tab(
    fetcher: tuple[_Fetcher, FetchSession],
    failure: Exception,
    raised: type[Exception],
) -> None:
    fake, session = fetcher
    fake.failure = failure
    with pytest.raises(raised):
        extension.fetch_extension("https://site.example/", session=session)
    assert fake.ops() == ["tab.open"]


def test_a_browser_fetch_refuses_what_a_browser_cannot_send(
    fetcher: tuple[_Fetcher, FetchSession],
) -> None:
    fake, session = fetcher
    with pytest.raises(ValueError, match="GET"):
        extension.fetch_extension(
            "https://site.example/",
            method="POST",
            session=session,
        )
    with pytest.raises(ValueError, match="private"):
        extension.fetch_extension("https://private.example/", session=session)
    assert not fake.calls


def test_a_render_that_fails_or_runs_out_still_closes_the_tab(
    fetcher: tuple[_Fetcher, FetchSession],
) -> None:
    fake, session = fetcher
    fake.render_failure = extension.ExtensionError("revoked", "Control revoked.")
    with pytest.raises(BrowserUnavailableError, match="Control revoked"):
        extension.fetch_extension("https://site.example/", session=session)
    assert fake.ops()[-1] == "tab.close"
    fake.render_failure = None
    fake.close_failure = extension.ExtensionError("not_owned", "Already gone.")
    with pytest.raises(FetchError, match="timed out"):
        extension.fetch_extension(
            "https://site.example/",
            timeout_sec=1e-9,
            session=session,
        )
    assert fake.ops()[-1] == "tab.close"


def test_a_refused_redirect_is_the_fetchs_error(
    fetcher: tuple[_Fetcher, FetchSession],
) -> None:
    fake, session = fetcher

    def refuse(open_params: dict[str, PlainTree]) -> None:
        fake.policies[str(open_params["ticket"])].error = ValueError(
            "Redirect refused.",
        )

    fake.after_open = refuse
    with pytest.raises(ValueError, match="Redirect refused"):
        extension.fetch_extension("https://site.example/", session=session)
    assert fake.ops()[-1] == "tab.close"


if __name__ == "__main__":
    from wesearch.lib.testing.runner import test_main

    test_main(__file__)
