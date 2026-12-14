"""Tests for the native host that routes frames between a profile and sessions."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import asyncio
import base64
import functools
import io
import json
import os
import socket
import stat
import sys

from treekle import from_plain

import pytest
import pytest_asyncio

from wesearch.chrome import bridge, host


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from treekle import PlainTree

    from wesearch.chrome.bridge import Frame


_PROFILE = "0123456789abcdef"


class _Extension:
    """The extension's side of native messaging: records what the host sends."""

    def __init__(self) -> None:
        self.frames: asyncio.Queue[Frame] = asyncio.Queue()

    async def send(self, frame: Frame) -> None:
        await self.frames.put(frame)

    async def next(self, kind: str) -> Frame:
        async with asyncio.timeout(2):
            while True:
                frame = await self.frames.get()
                if frame["type"] == kind:
                    return frame


class _Client:
    """A session's socket to the host."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        self.reader = reader
        self.writer = writer

    async def send(self, frame: Frame) -> None:
        self.writer.write(bridge.encode(frame))
        await self.writer.drain()

    async def receive(self) -> Frame | None:
        async with asyncio.timeout(2):
            return await bridge.read_frame(self.reader)


@pytest_asyncio.fixture
async def paired() -> AsyncIterator[tuple[host.Host, _Extension]]:
    extension = _Extension()
    routed = host.Host(to_extension=extension.send)
    await routed.on_extension({"type": "hello", "profile": _PROFILE, "label": "Work"})
    try:
        yield routed, extension
    finally:
        await routed.close()


async def _connect(routed: host.Host, *, uid: int | None = None) -> _Client:
    ours, theirs = socket.socketpair()
    server_reader, server_writer = await asyncio.open_connection(sock=ours)
    task = asyncio.create_task(
        routed.serve(
            server_reader,
            server_writer,
            peer_uid=os.getuid() if uid is None else uid,
        ),
    )
    routed.tasks.add(task)
    reader, writer = await asyncio.open_connection(sock=theirs)
    return _Client(reader, writer)


async def _session(
    routed: host.Host,
    extension: _Extension,
    *,
    label: str = "agent",
) -> tuple[_Client, str]:
    assert routed.pairing is not None
    client = await _connect(routed)
    await client.send({"type": "hello", "token": routed.pairing.token, "label": label})
    opened = await extension.next("call")
    assert opened.get("op") == "session.open"
    assert opened.get("params") == {"label": label}
    session = opened.get("session", "")
    await routed.on_extension(
        {"type": "result", "call": opened.get("call", 0), "ok": True, "value": {}},
    )
    welcome = await client.receive()
    assert welcome is not None
    assert welcome["type"] == "welcome"
    assert welcome.get("session") == session
    assert welcome.get("profile") == _PROFILE
    assert welcome.get("label") == "Work"
    return client, session


@pytest.mark.asyncio
async def test_hello_advertises_the_profile_to_this_user_only(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, _ = paired
    (pairing,) = bridge.paired_profiles()
    assert pairing == routed.pairing
    assert pairing.profile == _PROFILE
    assert pairing.label == "Work"
    assert pairing.pid == os.getpid()
    assert len(pairing.token) >= 32
    directory = (
        Path(os.environ["XDG_STATE_HOME"]) / "rekursiv-ai" / "wesearch" / "chrome"
    ) / "profiles"
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE((directory / f"{_PROFILE}.json").stat().st_mode) == 0o600


@pytest.mark.asyncio
async def test_a_second_hello_relabels_without_a_new_token(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, _ = paired
    assert routed.pairing is not None
    token = routed.pairing.token
    await routed.on_extension({"type": "hello", "profile": _PROFILE, "label": "Home"})
    (pairing,) = bridge.paired_profiles()
    assert pairing.label == "Home"
    assert pairing.token == token


@pytest.mark.asyncio
async def test_a_hello_for_another_profile_is_refused(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, _ = paired
    with pytest.raises(bridge.BridgeError, match="profile"):
        await routed.on_extension(
            {"type": "hello", "profile": "fedcba9876543210", "label": "Other"},
        )


@pytest.mark.asyncio
async def test_closing_withdraws_the_profile(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, _ = paired
    await routed.close()
    assert bridge.paired_profiles() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("wrong", ["token", "uid", "kind"])
async def test_an_unauthenticated_session_reaches_nothing(
    paired: tuple[host.Host, _Extension],
    wrong: str,
) -> None:
    routed, extension = paired
    assert routed.pairing is not None
    client = await _connect(routed, uid=os.getuid() + 1 if wrong == "uid" else None)
    await client.send(
        {
            "type": "call" if wrong == "kind" else "hello",
            "token": "forged" if wrong == "token" else routed.pairing.token,
            "label": "agent",
        },
    )
    assert await client.receive() is None
    assert extension.frames.empty()


@pytest.mark.asyncio
async def test_a_session_the_extension_refuses_is_closed(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, extension = paired
    assert routed.pairing is not None
    client = await _connect(routed)
    await client.send({"type": "hello", "token": routed.pairing.token, "label": "x"})
    opened = await extension.next("call")
    await routed.on_extension(
        {
            "type": "result",
            "call": opened.get("call", 0),
            "ok": False,
            "error": {"code": "invalid", "message": "Refused."},
        },
    )
    refused = await client.receive()
    assert refused is not None
    assert refused.get("error") == {"code": "invalid", "message": "Refused."}
    assert await client.receive() is None


@pytest.mark.asyncio
async def test_calls_route_back_to_their_own_session_only(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, extension = paired
    first, first_id = await _session(routed, extension, label="one")
    second, second_id = await _session(routed, extension, label="two")
    await first.send({"type": "call", "call": 7, "op": "tabs", "params": {}})
    forwarded = await extension.next("call")
    assert forwarded.get("session") == first_id
    assert forwarded.get("op") == "tabs"
    assert forwarded.get("call") != 7
    await routed.on_extension(
        {
            "type": "result",
            "call": forwarded.get("call", 0),
            "ok": True,
            "value": {"n": 1},
        },
    )
    answer = await first.receive()
    assert answer == {"type": "result", "call": 7, "ok": True, "value": {"n": 1}}
    # A result id is honored once: a replay reaches no session.
    await routed.on_extension(
        {"type": "result", "call": forwarded.get("call", 0), "ok": True, "value": {}},
    )
    await second.send({"type": "call", "call": 7, "op": "tabs", "params": {}})
    other = await extension.next("call")
    assert other.get("session") == second_id
    await routed.on_extension(
        {"type": "result", "call": other.get("call", 0), "ok": True, "value": {"n": 2}},
    )
    answer = await second.receive()
    assert answer is not None
    assert answer.get("value") == {"n": 2}


@pytest.mark.asyncio
async def test_a_session_cannot_end_another_or_open_a_second(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, extension = paired
    client, _ = await _session(routed, extension)
    await client.send(
        {"type": "call", "call": 1, "op": "session.open", "params": {}, "session": "x"},
    )
    answer = await client.receive()
    assert answer is not None
    assert answer.get("ok") is False
    assert answer.get("error", {"code": ""})["code"] == "invalid"
    assert extension.frames.empty()


@pytest.mark.asyncio
async def test_decisions_come_only_from_the_owning_session(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, extension = paired
    owner, owner_id = await _session(routed, extension, label="one")
    other, _ = await _session(routed, extension, label="two")
    details: dict[str, PlainTree] = {"url": "https://a.example/", "tab": "t1"}
    await routed.on_extension(
        {"type": "decide", "session": owner_id, "request": 5, "details": details},
    )
    asked = await owner.receive()
    assert asked == {"type": "decide", "request": 5, "details": details}
    await other.send({"type": "decision", "request": 5, "allow": True})
    await owner.send({"type": "decision", "request": 5, "allow": False})
    # A decision is honored once; the sentinel call shows nothing came before it.
    await owner.send({"type": "decision", "request": 5, "allow": True})
    await owner.send({"type": "call", "call": 8, "op": "tabs", "params": {}})
    assert await extension.frames.get() == {
        "type": "decision",
        "request": 5,
        "allow": False,
    }
    assert (await extension.frames.get()).get("op") == "tabs"


@pytest.mark.asyncio
async def test_a_decision_for_a_gone_session_is_a_denial(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, extension = paired
    await routed.on_extension(
        {"type": "decide", "session": "gone", "request": 9, "details": {}},
    )
    assert await extension.next("decision") == {
        "type": "decision",
        "request": 9,
        "allow": False,
    }


@pytest.mark.asyncio
async def test_events_reach_only_their_session(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, extension = paired
    owner, owner_id = await _session(routed, extension, label="one")
    other, _ = await _session(routed, extension, label="two")
    await routed.on_extension(
        {"type": "event", "session": owner_id, "event": {"kind": "popup-blocked"}},
    )
    assert await owner.receive() == {
        "type": "event",
        "event": {"kind": "popup-blocked"},
    }
    other.writer.close()
    await other.writer.wait_closed()


@pytest.mark.asyncio
async def test_a_dropped_session_is_ended_as_a_drop(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, extension = paired
    client, session = await _session(routed, extension)
    client.writer.close()
    await client.writer.wait_closed()
    ended = await extension.next("call")
    assert ended.get("op") == "session.end"
    assert ended.get("session") == session
    assert ended.get("params") == {"reason": "drop"}


@pytest.mark.asyncio
async def test_an_ended_session_is_not_ended_again_on_close(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, extension = paired
    client, session = await _session(routed, extension)
    await client.send(
        {"type": "call", "call": 3, "op": "session.end", "params": {"reason": "end"}},
    )
    ended = await extension.next("call")
    assert ended.get("session") == session
    assert ended.get("params") == {"reason": "end"}
    await client.send({"type": "call", "call": 4, "op": "tabs", "params": {}})
    after = await client.receive()
    assert after is not None
    assert after.get("error", {"code": ""})["code"] == "invalid"
    client.writer.close()
    await client.writer.wait_closed()
    await asyncio.gather(*routed.tasks)
    assert extension.frames.empty()


@pytest.mark.asyncio
async def test_a_revoked_session_is_disconnected(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, extension = paired
    client, session = await _session(routed, extension)
    await routed.on_extension({"type": "revoked", "session": session})
    assert await client.receive() is None
    await routed.on_extension(
        {"type": "decide", "session": session, "request": 2, "details": {}},
    )
    decided = await extension.next("decision")
    assert decided.get("allow") is False


@pytest.mark.asyncio
async def test_closing_disconnects_every_session(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, extension = paired
    client, _ = await _session(routed, extension)
    await routed.close()
    assert await client.receive() is None


@pytest.mark.asyncio
async def test_a_session_on_the_hosts_socket_is_checked_by_its_peer_user(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, extension = paired
    assert routed.pairing is not None
    server = await asyncio.start_unix_server(
        functools.partial(host._accept, routed),
        path=routed.pairing.address,
    )
    async with server:
        reader, writer = await asyncio.open_unix_connection(path=routed.pairing.address)
        writer.write(
            bridge.encode(
                {"type": "hello", "token": routed.pairing.token, "label": "a"},
            ),
        )
        opened = await extension.next("call")
        assert opened.get("op") == "session.open"
        await routed.on_extension(
            {"type": "result", "call": opened.get("call", 0), "ok": True, "value": {}},
        )
        welcome = await bridge.read_frame(reader)
        assert welcome is not None
        assert welcome["type"] == "welcome"
        writer.close()
        await writer.wait_closed()


@pytest.mark.asyncio
async def test_frames_for_no_session_reach_no_one(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, extension = paired
    frames: list[Frame] = [
        {"type": "event", "session": "none", "event": {"kind": "x"}},
        {"type": "revoked", "session": "none"},
        {"type": "result", "call": 99, "ok": True, "value": {}},
        {"type": "unknown"},
    ]
    for frame in frames:
        await routed.on_extension(frame)
    assert extension.frames.empty()


@pytest.mark.asyncio
async def test_a_session_that_hangs_up_mid_open_is_forgotten_with_its_questions(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, extension = paired
    assert routed.pairing is not None
    routed.open_timeout_sec = 0.01
    client = await _connect(routed)
    await client.send({"type": "hello", "token": routed.pairing.token, "label": "x"})
    opened = await extension.next("call")
    client.writer.close()
    await client.writer.wait_closed()
    await asyncio.gather(*routed.tasks)
    # Unanswered in time, the open is ended as a drop; a late answer finds no one.
    ended = await extension.frames.get()
    assert ended.get("op") == "session.end"
    assert ended.get("session") == opened.get("session")
    await routed.on_extension(
        {"type": "result", "call": opened.get("call", 0), "ok": True, "value": {}},
    )
    assert extension.frames.empty()
    routed.open_timeout_sec = 10
    asker, session = await _session(routed, extension)
    await routed.on_extension(
        {"type": "decide", "session": session, "request": 7, "details": {}},
    )
    assert await asker.receive() == {"type": "decide", "request": 7, "details": {}}
    asker.writer.close()
    await asker.writer.wait_closed()
    assert (await extension.frames.get()).get("op") == "session.end"
    assert await extension.frames.get() == {
        "type": "decision",
        "request": 7,
        "allow": False,
    }


@pytest.mark.asyncio
async def test_chosen_upload_files_are_stored_privately_and_removed_at_close(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, extension = paired
    files: list[PlainTree] = [
        {"name": "../../etc/report.txt", "data": base64.b64encode(b"one").decode()},
        {"name": "report.txt", "data": base64.b64encode(b"two").decode()},
        {"name": "", "data": base64.b64encode(b"three").decode()},
    ]
    await routed.on_extension(
        {"type": "store", "request": 3, "details": {"files": files}},
    )
    stored = await extension.next("stored")
    assert stored.get("request") == 3
    paths = [Path(p) for p in from_plain(stored.get("value", {})["paths"], list[str])]
    assert [p.read_bytes() for p in paths] == [b"one", b"two", b"three"]
    assert [p.name for p in paths] == ["report.txt", "report-1.txt", "upload"]
    assert len({p.parent for p in paths}) == 1
    assert stat.S_IMODE(paths[0].parent.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in paths)
    await routed.close()
    assert not paths[0].parent.exists()


@pytest.mark.asyncio
async def test_unreadable_upload_files_are_refused(
    paired: tuple[host.Host, _Extension],
) -> None:
    routed, extension = paired
    await routed.on_extension(
        {
            "type": "store",
            "request": 4,
            "details": {"files": [{"name": "a", "data": "@@"}]},
        },
    )
    assert await extension.next("stored") == {"type": "stored", "request": 4}


@pytest.mark.asyncio
async def test_a_host_closed_before_its_hello_withdraws_nothing() -> None:
    extension = _Extension()
    unpaired = host.Host(to_extension=extension.send)
    await unpaired.close()
    assert unpaired.pairing is None


@pytest.mark.asyncio
async def test_run_serves_the_extension_until_it_goes() -> None:
    to_host = asyncio.StreamReader()
    sent: list[Frame] = []

    async def write(frame: Frame) -> None:
        sent.append(frame)

    to_host.feed_data(
        bridge.encode({"type": "hello", "profile": _PROFILE, "label": "Work"})
        + bridge.encode({"type": "decide", "session": "none", "request": 1}),
    )
    to_host.feed_eof()
    async with asyncio.timeout(2):
        await host.run(to_host, write)
    assert sent == [{"type": "decision", "request": 1, "allow": False}]
    assert bridge.paired_profiles() == ()


@pytest.mark.asyncio
async def test_run_refuses_a_first_frame_that_is_not_a_hello() -> None:
    to_host = asyncio.StreamReader()
    to_host.feed_data(bridge.encode({"type": "event", "session": "s"}))
    to_host.feed_eof()

    async def write(frame: Frame) -> None:
        del frame

    with pytest.raises(bridge.BridgeError, match="hello"):
        await host.run(to_host, write)


def test_install_registers_the_host_for_the_extension_only(tmp_path: Path) -> None:
    user_data = tmp_path / "chrome"
    manifest = host.install(user_data_dir=user_data, python="/usr/bin/python3")
    assert manifest == user_data / "NativeMessagingHosts" / "ai.rekursiv.wesearch.json"
    written = cast(dict[str, object], json.loads(manifest.read_text()))
    assert written["name"] == "ai.rekursiv.wesearch"
    assert written["type"] == "stdio"
    assert written["allowed_origins"] == [f"chrome-extension://{host.EXTENSION_ID}/"]
    launcher = Path(cast(str, written["path"]))
    assert launcher.is_absolute()
    assert os.access(launcher, os.X_OK)
    script = launcher.read_text()
    assert script.startswith("#!/bin/sh\n")
    assert "'/usr/bin/python3' -P -m wesearch.chrome serve" in script


def test_the_extension_id_is_derived_from_its_manifest_key() -> None:
    assert host.extension_id(host.extension_key()) == host.EXTENSION_ID


def test_the_install_command_registers_and_says_where_to_load_from(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert host.main(["install", "--user-data-dir", str(tmp_path)]) == 0
    printed = capsys.readouterr().out
    assert (
        str(tmp_path / "NativeMessagingHosts" / "ai.rekursiv.wesearch.json") in printed
    )
    assert str(Path(host.__file__).parent / "extension") in printed


def test_the_profiles_command_lists_connected_profiles(
    capsys: pytest.CaptureFixture[str],
) -> None:
    bridge.write_pairing(
        bridge.Pairing(
            profile=_PROFILE,
            label="Work",
            address="\0x",
            token=_PROFILE[::-1],
            pid=os.getpid(),
        ),
    )
    assert host.main(["profiles"]) == 0
    assert capsys.readouterr().out == f"{_PROFILE}\tWork\n"


@pytest.mark.parametrize(
    ("frames", "code"),
    [
        (bridge.encode({"type": "hello", "profile": _PROFILE, "label": "W"}), 0),
        (b"", 1),
    ],
    ids=["served", "hung-up"],
)
def test_the_serve_command_speaks_native_messaging_on_stdio(
    monkeypatch: pytest.MonkeyPatch,
    frames: bytes,
    code: int,
) -> None:
    to_host, chrome_writes = os.pipe()
    from_host, host_writes = os.pipe()
    with os.fdopen(chrome_writes, "wb") as chrome:
        chrome.write(frames)
    with (
        os.fdopen(to_host, "rb") as stdin,
        os.fdopen(host_writes, "wb") as stdout,
        os.fdopen(from_host, "rb") as replies,
    ):
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=stdin))
        monkeypatch.setattr(sys, "stdout", SimpleNamespace(buffer=stdout))
        assert host.main(["serve", "chrome-extension://x/"]) == code
        stdout.close()
        assert replies.read() == b""


@pytest.mark.asyncio
async def test_a_frame_to_chrome_is_flushed_and_bounded() -> None:
    written = io.BytesIO()
    await host._to_chrome(written, {"type": "decision", "request": 1, "allow": True})
    assert bridge.decode(written.getvalue()[4:])["type"] == "decision"
    with pytest.raises(bridge.BridgeError, match="exceeds"):
        await host._to_chrome(written, {"type": "x" * (1 << 20)})


if __name__ == "__main__":
    from wesearch.lib.testing.runner import test_main

    test_main(__file__)
