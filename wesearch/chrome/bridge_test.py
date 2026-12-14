"""Tests for the bridge's frames and pairing records."""

from __future__ import annotations

from pathlib import Path

import asyncio
import os
import socket
import stat
import struct
import sys

import pytest

from wesearch.chrome import bridge
from wesearch.chrome.bridge import Frame, Pairing
from wesearch.lib.userdirs import state_dir


_FRAME: Frame = {"type": "call", "call": 3, "op": "tabs", "params": {"x": [1, None]}}


def _pairing(profile: str, *, label: str = "Work", pid: int | None = None) -> Pairing:
    return Pairing(
        profile=profile,
        label=label,
        address=f"\0test-{profile}",
        token=profile[::-1],
        pid=os.getpid() if pid is None else pid,
    )


def test_a_frame_round_trips_with_a_native_length() -> None:
    data = bridge.encode(_FRAME)
    (size,) = struct.unpack("=I", data[:4])
    assert size == len(data) - 4
    assert bridge.decode(data[4:]) == _FRAME


def test_a_frame_over_the_limit_is_refused() -> None:
    assert bridge.encode({"type": "x"}, limit=13)
    with pytest.raises(bridge.BridgeError, match="exceeds 12"):
        bridge.encode({"type": "x"}, limit=12)


@pytest.mark.parametrize("body", [b"[1]", b"{", b'{"call": 1}', b'{"type": 1}'])
def test_a_body_that_is_not_a_frame_is_refused(body: bytes) -> None:
    with pytest.raises(bridge.BridgeError, match="Malformed"):
        bridge.decode(body)


async def _read(data: bytes, *, limit: int = 1 << 20) -> Frame | None:
    reader = asyncio.StreamReader()
    reader.feed_data(data)
    reader.feed_eof()
    return await bridge.read_frame(reader, limit=limit)


def _receive(data: bytes, *, limit: int = 1 << 20) -> Frame | None:
    ours, theirs = socket.socketpair()
    with ours, theirs:
        theirs.sendall(data)
        theirs.shutdown(socket.SHUT_WR)
        return bridge.receive_frame(ours, limit=limit)


@pytest.mark.asyncio
async def test_read_frame_reads_one_frame_and_ends_cleanly() -> None:
    assert await _read(bridge.encode(_FRAME)) == _FRAME
    assert await _read(b"") is None
    assert _receive(bridge.encode(_FRAME)) == _FRAME
    assert _receive(b"") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"\x05\x00", "header"),
        (struct.pack("=I", 50) + b"{}", "Truncated bridge frame."),
        (struct.pack("=I", 1 << 21), "exceeds"),
    ],
    ids=["header", "body", "oversized"],
)
async def test_a_broken_stream_is_refused(data: bytes, message: str) -> None:
    with pytest.raises(bridge.BridgeError, match=message):
        await _read(data)
    with pytest.raises(bridge.BridgeError, match=message):
        _receive(data)


def test_receive_frame_takes_an_empty_body_as_malformed() -> None:
    with pytest.raises(bridge.BridgeError, match="Malformed"):
        _receive(struct.pack("=I", 0))


def test_peer_uid_names_the_other_processs_user() -> None:
    ours, theirs = socket.socketpair()
    with ours, theirs:
        assert bridge.peer_uid(ours) == os.getuid()


def test_mac_peer_uid_uses_local_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    def credentials(sock: socket.socket, level: int, option: int, size: int) -> bytes:
        del sock
        assert (level, option) == (0, 1)
        return struct.pack("=II", 0, 501).ljust(size, b"\0")

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(socket.socket, "getsockopt", credentials)
    ours, theirs = socket.socketpair()
    with ours, theirs:
        assert bridge.peer_uid(ours) == 501


def test_a_pairing_is_private_to_its_user_and_read_back() -> None:
    written = bridge.write_pairing(_pairing("0123456789abcdef"))
    assert (
        written
        == (state_dir() / "rekursiv-ai" / "wesearch" / "chrome" / "profiles")
        / "0123456789abcdef.json"
    )
    assert stat.S_IMODE(written.stat().st_mode) == 0o600
    assert (
        stat.S_IMODE(
            (state_dir() / "rekursiv-ai" / "wesearch" / "chrome" / "profiles")
            .stat()
            .st_mode,
        )
        == 0o700
    )
    assert bridge.paired_profiles() == (_pairing("0123456789abcdef"),)
    assert [
        p.name
        for p in (
            state_dir() / "rekursiv-ai" / "wesearch" / "chrome" / "profiles"
        ).iterdir()
    ] == ["0123456789abcdef.json"]


@pytest.mark.parametrize(
    "profile",
    ["", "0123456789ABCDEF", "../../etc/passwd", "1" * 17],
)
def test_a_profile_id_the_extension_never_makes_is_refused(profile: str) -> None:
    with pytest.raises(bridge.BridgeError, match="16 lowercase hex"):
        bridge.write_pairing(_pairing(profile))
    with pytest.raises(bridge.BridgeError, match="16 lowercase hex"):
        bridge.remove_pairing(profile, pid=os.getpid())


def test_a_failed_write_leaves_no_temporary_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(self: Path, target: Path) -> Path:
        del self, target
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        bridge.write_pairing(_pairing("0123456789abcdef"))
    assert (
        list(
            (
                state_dir() / "rekursiv-ai" / "wesearch" / "chrome" / "profiles"
            ).iterdir(),
        )
        == []
    )


def test_only_the_owning_host_removes_a_pairing() -> None:
    bridge.write_pairing(_pairing("0123456789abcdef"))
    bridge.remove_pairing("0123456789abcdef", pid=os.getpid() + 1)
    assert len(bridge.paired_profiles()) == 1
    bridge.remove_pairing("0123456789abcdef", pid=os.getpid())
    assert bridge.paired_profiles() == ()
    bridge.remove_pairing("0123456789abcdef", pid=os.getpid())


def test_only_live_readable_pairings_are_listed_by_label() -> None:
    bridge.write_pairing(_pairing("bbbbbbbbbbbbbbbb", label="Beta"))
    bridge.write_pairing(_pairing("aaaaaaaaaaaaaaaa", label="Beta"))
    bridge.write_pairing(_pairing("cccccccccccccccc", label="Alpha"))
    # Above any pid_max Linux allows, so no process has it.
    bridge.write_pairing(_pairing("dddddddddddddddd", pid=(1 << 31) - 1))
    (
        (state_dir() / "rekursiv-ai" / "wesearch" / "chrome" / "profiles")
        / "eeeeeeeeeeeeeeee.json"
    ).write_text("{not json")
    assert [(p.label, p.profile) for p in bridge.paired_profiles()] == [
        ("Alpha", "cccccccccccccccc"),
        ("Beta", "aaaaaaaaaaaaaaaa"),
        ("Beta", "bbbbbbbbbbbbbbbb"),
    ]


def test_selection_takes_the_named_or_the_only_profile() -> None:
    with pytest.raises(bridge.BridgeError, match="No Chrome profile"):
        bridge.select_pairing("")
    bridge.write_pairing(_pairing("aaaaaaaaaaaaaaaa"))
    assert bridge.select_pairing("").profile == "aaaaaaaaaaaaaaaa"
    assert bridge.select_pairing("aaaaaaaaaaaaaaaa").profile == "aaaaaaaaaaaaaaaa"
    with pytest.raises(bridge.BridgeError, match="bbbbbbbbbbbbbbbb is not connected"):
        bridge.select_pairing("bbbbbbbbbbbbbbbb")
    bridge.write_pairing(_pairing("bbbbbbbbbbbbbbbb"))
    with pytest.raises(ValueError, match="aaaaaaaaaaaaaaaa \\(Work\\), bbbb"):
        bridge.select_pairing("")
    assert bridge.select_pairing("bbbbbbbbbbbbbbbb").profile == "bbbbbbbbbbbbbbbb"


if __name__ == "__main__":
    from wesearch.lib.testing.runner import test_main

    test_main(__file__)
