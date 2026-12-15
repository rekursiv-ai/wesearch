"""Tests for the native host that routes frames between a profile and sessions."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import argparse
import asyncio
import base64
import functools
import io
import json
import os
import re
import secrets
import shutil
import socket
import stat
import subprocess
import sys

from treekle import from_plain, json_loads

import pytest
import pytest_asyncio

from wesearch.chrome import bridge, host
from wesearch.lib.userdirs import config_dir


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
    assert len(base64.urlsafe_b64decode(pairing.token + "=")) == 32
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
    with pytest.raises(
        bridge.BridgeError,
        match=r"^The extension changed its profile id\.$",
    ):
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
    # The host numbers its own calls from one: two opens, then this one.
    assert forwarded.get("call") == 3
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
    assert routed.open_timeout_sec == 10.0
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
    extension = _Extension()
    to_host.feed_data(
        bridge.encode({"type": "hello", "profile": _PROFILE, "label": "Work"})
        + bridge.encode({"type": "decide", "session": "none", "request": 1}),
    )
    serving = asyncio.create_task(host.run(to_host, extension.send))
    async with asyncio.timeout(2):
        try:
            assert await extension.next("decision") == {
                "type": "decision",
                "request": 1,
                "allow": False,
            }
            (pairing,) = bridge.paired_profiles()
            reader, writer = await asyncio.open_unix_connection(path=pairing.address)
            try:
                client = _Client(reader, writer)
                await client.send({"type": "hello", "token": pairing.token})
                request = await extension.next("call")
                assert request.get("op") == "session.open"
                to_host.feed_data(
                    bridge.encode(
                        {"type": "result", "call": request.get("call", 0), "ok": True},
                    ),
                )
                welcome = await client.receive()
                assert welcome is not None
                assert welcome["type"] == "welcome"
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            to_host.feed_eof()
            await serving
    assert bridge.paired_profiles() == ()


@pytest.mark.asyncio
async def test_run_withdraws_the_profile_while_a_session_is_still_connected() -> None:
    to_host = asyncio.StreamReader()
    extension = _Extension()
    to_host.feed_data(
        bridge.encode({"type": "hello", "profile": _PROFILE, "label": "Work"})
        + bridge.encode({"type": "decide", "session": "none", "request": 1}),
    )
    serving = asyncio.create_task(host.run(to_host, extension.send))
    try:
        await extension.next("decision")
        (pairing,) = bridge.paired_profiles()
        reader, writer = await asyncio.open_unix_connection(path=pairing.address)
        client = _Client(reader, writer)
        await client.send({"type": "hello", "token": pairing.token})
        request = await extension.next("call")
        to_host.feed_data(
            bridge.encode(
                {"type": "result", "call": request.get("call", 0), "ok": True},
            ),
        )
        assert await client.receive() is not None
        to_host.feed_eof()
        async with asyncio.timeout(2):
            await serving
        assert bridge.paired_profiles() == ()
        assert await client.receive() is None
        with pytest.raises(ConnectionRefusedError):
            await asyncio.open_unix_connection(path=pairing.address)
        writer.close()
        await writer.wait_closed()
    finally:
        serving.cancel()


@pytest.mark.asyncio
async def test_run_refuses_a_first_frame_that_is_not_a_hello() -> None:
    to_host = asyncio.StreamReader()
    to_host.feed_data(bridge.encode({"type": "event", "session": "s"}))
    to_host.feed_eof()

    async def write(frame: Frame) -> None:
        del frame

    with pytest.raises(
        bridge.BridgeError,
        match=r"^The extension must open with a hello\.$",
    ):
        await host.run(to_host, write)


@pytest.mark.asyncio
async def test_run_advertises_the_profile_only_while_it_listens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reachable: list[bool] = []
    write, remove = bridge.write_pairing, bridge.remove_pairing

    def reach(address: str) -> None:
        with socket.socket(socket.AF_UNIX) as probe:
            reachable.append(probe.connect_ex(address) == 0)

    def advertise(pairing: bridge.Pairing) -> Path:
        reach(pairing.address)
        return write(pairing)

    def withdraw(profile: str, *, pid: int) -> None:
        (pairing,) = bridge.paired_profiles()
        reach(pairing.address)
        remove(profile, pid=pid)

    monkeypatch.setattr(bridge, "write_pairing", advertise)
    monkeypatch.setattr(bridge, "remove_pairing", withdraw)
    to_host = asyncio.StreamReader()
    to_host.feed_data(
        bridge.encode({"type": "hello", "profile": _PROFILE, "label": "Work"}),
    )
    to_host.feed_eof()
    async with asyncio.timeout(2):
        await host.run(to_host, _Extension().send)
    assert reachable == [True, True]
    assert bridge.paired_profiles() == ()


@pytest.mark.asyncio
async def test_run_that_cannot_listen_advertises_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def refuse(*args: object, **kwargs: object) -> asyncio.Server:
        del args, kwargs
        raise OSError("Address already in use")

    monkeypatch.setattr(asyncio, "start_unix_server", refuse)
    to_host = asyncio.StreamReader()
    to_host.feed_data(
        bridge.encode({"type": "hello", "profile": _PROFILE, "label": "Work"}),
    )
    extension = _Extension()
    with pytest.raises(OSError, match="already in use"):
        await host.run(to_host, extension.send)
    assert bridge.paired_profiles() == ()
    assert extension.frames.empty()


def test_install_registers_the_host_for_the_extension_only(tmp_path: Path) -> None:
    user_data = tmp_path / "chrome"
    manifest = host.install(user_data_dir=user_data, python="/usr/bin/python3")
    assert manifest == user_data / "NativeMessagingHosts" / "ai.rekursiv.wesearch.json"
    written = cast(dict[str, object], json.loads(manifest.read_text()))
    launcher = Path(cast(str, written["path"]))
    assert launcher.is_absolute()
    assert manifest.read_text() == json.dumps(
        {
            "name": "ai.rekursiv.wesearch",
            "description": "wesearch browser bridge",
            "path": str(launcher),
            "type": "stdio",
            "allowed_origins": [f"chrome-extension://{host.EXTENSION_ID}/"],
        },
        indent=2,
    )
    assert stat.S_IMODE(launcher.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(launcher.stat().st_mode) == 0o755
    assert launcher.read_text() == (
        "#!/bin/sh\nexec '/usr/bin/python3' -P -m wesearch.chrome serve \"$@\"\n"
    )


def test_the_extension_id_is_derived_from_its_manifest_key() -> None:
    assert host.extension_id(host.extension_key()) == host.EXTENSION_ID


def test_the_install_command_registers_and_says_where_to_load_from(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert host.main(["install", "--unpacked", "--user-data-dir", str(tmp_path)]) == 0
    printed = capsys.readouterr().out
    assert (
        str(tmp_path / "NativeMessagingHosts" / "ai.rekursiv.wesearch.json") in printed
    )
    assert str(Path(host.__file__).parent / "extension") in printed


@pytest.mark.parametrize(
    ("platform", "directory"),
    [("darwin", "Google/Chrome"), ("linux", "google-chrome")],
)
def test_install_defaults_to_the_platform_chrome_directory(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    directory: str,
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    assert host.main(["install", "--unpacked"]) == 0
    config = config_dir()
    assert (
        config / directory / "NativeMessagingHosts" / f"{host.HOST_NAME}.json"
    ).is_file()


def test_default_install_only_registers_the_packaged_extension(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files: dict[str, bytes] = {}

    def run(*command: str) -> bytes:
        if command[0] == "/chrome":
            source = Path(command[1].split("=", 1)[1])
            assert (source / "background.js").is_file()
            source.with_suffix(".pem").write_bytes(b"key")
            source.with_suffix(".crx").write_bytes(b"Cr24")
        elif command[0] == "/openssl":
            return b"test public key"
        else:
            assert command[:5] == ("sudo", "/usr/bin/install", "-D", "-m", "0644")
            files[command[-1]] = Path(command[-2]).read_bytes()
        return b""

    def executable(name: str) -> str:
        return "/openssl" if name == "openssl" else "/chrome"

    def approve(prompt: str) -> str:
        assert "sudo" in prompt
        return "yes"

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", executable)
    monkeypatch.setattr("builtins.input", approve)
    monkeypatch.setattr(host, "_run_install", run)
    command = ["install", "--user-data-dir", str(tmp_path)]
    assert host.main(command) == 0
    assert host.main(command) == 0
    chrome_id = host.extension_id(base64.b64encode(b"test public key").decode())
    policy = files["/etc/opt/chrome/policies/managed/rekursiv-wesearch.json"]
    assert json_loads(policy, dict[str, list[str]]) == {
        "ExtensionInstallForcelist": [
            f"{chrome_id};file:///etc/opt/chrome/wesearch/updates.xml",
        ],
    }
    assert files["/etc/opt/chrome/wesearch/wesearch.crx"] == b"Cr24"
    registration = tmp_path / "NativeMessagingHosts" / f"{host.HOST_NAME}.json"
    allowed = json_loads(registration.read_bytes(), dict[str, object])
    assert allowed["allowed_origins"] == [f"chrome-extension://{chrome_id}/"]


@pytest.mark.parametrize("available", [True, False])
def test_managed_install_writes_nothing_before_consent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    available: bool,
) -> None:
    def executable(name: str) -> str | None:
        return f"/{name}" if available else None

    def decline(prompt: str) -> str:
        assert "sudo" in prompt
        return "no"

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", executable)
    monkeypatch.setattr("builtins.input", decline)
    assert host.main(["install", "--user-data-dir", str(tmp_path)]) == 1
    assert not list(tmp_path.iterdir())


def test_uninstall_reports_a_failed_removal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text("{}")

    def fail(*command: str) -> bytes:
        raise subprocess.CalledProcessError(1, command)

    def approve(prompt: str) -> str:
        assert "sudo" in prompt
        return "yes"

    monkeypatch.setattr(host, "_POLICY", policy)
    monkeypatch.setattr(host, "_PACKAGES", tmp_path / "packages")
    monkeypatch.setattr(host, "_run_install", fail)
    monkeypatch.setattr("builtins.input", approve)
    assert host.main(["uninstall", "--user-data-dir", str(tmp_path / "chrome")]) == 1
    assert "Wesearch uninstall failed" in capsys.readouterr().err


def test_uninstall_removes_what_unpacked_install_wrote(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def refuse(*command: str) -> bytes:
        raise AssertionError(command)

    monkeypatch.setattr(host, "_POLICY", tmp_path / "policy.json")
    monkeypatch.setattr(host, "_PACKAGES", tmp_path / "packages")
    monkeypatch.setattr(host, "_run_install", refuse)
    chrome = tmp_path / "chrome"
    assert host.main(["install", "--unpacked", "--user-data-dir", str(chrome)]) == 0
    registration = chrome / "NativeMessagingHosts" / "ai.rekursiv.wesearch.json"
    launcher = Path(
        from_plain(
            json_loads(registration.read_bytes(), dict[str, object])["path"],
            str,
        ),
    )
    key = config_dir() / "rekursiv-ai" / "secrets" / "chrome-wesearch.pem"
    key.parent.mkdir(parents=True)
    key.write_bytes(b"key")
    capsys.readouterr()
    assert host.main(["uninstall", "--user-data-dir", str(chrome)]) == 0
    assert not registration.exists()
    assert not launcher.exists()
    assert key.exists()
    assert str(key) in capsys.readouterr().out


@pytest.mark.parametrize(("answer", "code"), [("yes", 0), ("no", 1)])
def test_uninstall_removes_managed_files_only_with_consent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
    code: int,
) -> None:
    policy = tmp_path / "policy.json"
    policy.write_text("{}")
    packages = tmp_path / "packages"
    packages.mkdir()
    commands: list[tuple[str, ...]] = []

    def run(*command: str) -> bytes:
        commands.append(command)
        return b""

    def ask(prompt: str) -> str:
        assert "sudo" in prompt
        return answer

    monkeypatch.setattr(host, "_POLICY", policy)
    monkeypatch.setattr(host, "_PACKAGES", packages)
    monkeypatch.setattr(host, "_run_install", run)
    monkeypatch.setattr("builtins.input", ask)
    chrome = tmp_path / "chrome"
    host.install(user_data_dir=chrome)
    registration = chrome / "NativeMessagingHosts" / "ai.rekursiv.wesearch.json"
    assert host.main(["uninstall", "--user-data-dir", str(chrome)]) == code
    removal = [("sudo", "/bin/rm", "-rf", "--", str(policy), str(packages))]
    assert commands == (removal if code == 0 else [])
    assert registration.exists() == (code == 1)


def test_install_command_collects_subprocess_output() -> None:
    assert host._run_install(sys.executable, "--version").startswith(b"Python ")


def test_default_install_explains_when_managed_install_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    assert host.main(["install"]) == 1
    assert "Chrome Web Store" in capsys.readouterr().err


def test_cli_requires_a_command_and_documents_each_command(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as missing:
        host.main([])
    assert missing.value.code == 2
    with pytest.raises(SystemExit) as help_exit:
        host.main(["--help"])
    assert help_exit.value.code == 0
    top_help = capsys.readouterr().out
    assert "Register the native host." in top_help
    assert "List connected profiles." in top_help
    assert "Remove what install wrote." in top_help
    assert "Run as Chrome's native host." in top_help
    with pytest.raises(SystemExit) as serve_help:
        host.main(["serve", "--help"])
    assert serve_help.value.code == 0
    assert "What Chrome passes." in capsys.readouterr().out


def test_serve_accepts_optional_chrome_arguments() -> None:
    parser = argparse.ArgumentParser()
    host._add_arguments(parser)
    assert vars(parser.parse_args(["serve"])) == {"command": "serve", "origin": []}
    assert vars(parser.parse_args(["serve", "chrome-extension://x/", "extra"])) == {
        "command": "serve",
        "origin": ["chrome-extension://x/", "extra"],
    }


@pytest.mark.asyncio
async def test_mac_host_socket_uses_a_private_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    extension = _Extension()
    routed = host.Host(to_extension=extension.send)
    try:
        await routed.on_extension(
            {"type": "hello", "profile": _PROFILE, "label": "Work"},
        )
        address = Path(routed.address)
        assert address.is_absolute()
        assert address.name == "host.sock"
        assert address.parent.name.startswith("wesearch-")
        assert stat.S_IMODE(address.parent.stat().st_mode) == 0o700
    finally:
        await routed.close()
    assert not address.parent.exists()


def test_linux_host_socket_is_an_abstract_name_with_128_random_bits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    routed = host.Host(to_extension=_Extension().send)
    assert re.fullmatch(r"\0rekursiv-ai-wesearch-[0-9a-f]{32}", routed.address)


@pytest.mark.asyncio
async def test_the_session_token_holds_32_random_bytes_whatever_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(secrets, "DEFAULT_ENTROPY", 16)
    routed = host.Host(to_extension=_Extension().send)
    try:
        await routed.on_extension(
            {"type": "hello", "profile": _PROFILE, "label": "Work"},
        )
        assert routed.pairing is not None
        assert len(base64.urlsafe_b64decode(routed.pairing.token + "=")) == 32
    finally:
        await routed.close()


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
