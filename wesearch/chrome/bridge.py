"""The local bridge between wesearch and its Chrome extension.

Three legs carry one frame format, a 4-byte native-order length and a JSON
object: Chrome's native messaging between the extension and
:mod:`wesearch.chrome.host`, and a Unix socket between that host and each
wesearch session. A pairing record, written by the host while a profile is
connected, names the socket and the token a session must present.

Frames (``type``):

- extension to host: ``hello`` (``profile``, ``label``), ``result`` (``call``,
  ``ok``, ``value`` or ``error``), ``decide`` (``session``, ``request``,
  ``details``), ``event`` (``session``, ``event``), ``revoked`` (``session``).
- host to extension: ``call`` (``call``, ``session``, ``op``, ``params``),
  ``decision`` (``request``, ``allow``).
- session to host: ``hello`` (``token``, ``label``), ``call``, ``decision``.
- host to session: ``welcome`` (``session``, ``profile``, ``label``),
  ``result``, ``decide``, ``event``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

import asyncio
import os
import re
import socket
import struct
import sys
import tempfile

from treekle import PlainTree, json_dumps, json_loads, to_plain

from wesearch.lib.userdirs import state_dir


if TYPE_CHECKING:
    from asyncio.trsock import TransportSocket


__all__ = [
    "BridgeError",
    "Frame",
    "FrameError",
    "Pairing",
    "decode",
    "encode",
    "paired_profiles",
    "peer_uid",
    "read_frame",
    "receive_frame",
    "remove_pairing",
    "select_pairing",
    "write_pairing",
]


class FrameError(TypedDict):
    """Why a call failed: a stable ``code``, a message, and any page status."""

    code: str
    message: str
    status: NotRequired[int]


class Frame(TypedDict):
    """One message on any leg of the bridge; ``type`` says which keys it has."""

    type: str
    call: NotRequired[int]
    session: NotRequired[str]
    op: NotRequired[str]
    params: NotRequired[dict[str, PlainTree]]
    ok: NotRequired[bool]
    value: NotRequired[dict[str, PlainTree]]
    error: NotRequired[FrameError]
    request: NotRequired[int]
    allow: NotRequired[bool]
    details: NotRequired[dict[str, PlainTree]]
    event: NotRequired[dict[str, PlainTree]]
    token: NotRequired[str]
    label: NotRequired[str]
    profile: NotRequired[str]


class BridgeError(OSError):
    """A bridge frame, pairing, or peer could not be read or trusted."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Pairing:
    """A connected Chrome profile, as its native host advertises it.

    Attributes:
      profile: The profile's random id, chosen by the extension at pairing;
        it tells apart two profiles whose labels match.
      label: The name the user gave the profile in the extension.
      address: The host's socket; on Linux, an abstract name.
      token: What a session presents to the host.
      pid: The host process.

    """

    profile: str
    label: str
    address: str
    token: str
    pid: int


def encode(frame: Frame, *, limit: int = 64 << 20) -> bytes:
    """Return ``frame`` as length-prefixed JSON.

    Args:
      frame: The message.
      limit: Largest body the receiver takes; Chrome takes 64 MiB from the
        extension's host and sends at most 1 MiB to it.

    Returns:
      data: A 4-byte native-order length, then the JSON body.

    Raises:
      BridgeError: The frame exceeds ``limit`` bytes.

    """
    body = json_dumps(to_plain(frame)).encode()
    if len(body) > limit:
        raise BridgeError(f"Bridge frame of {len(body)} bytes exceeds {limit}.")
    return struct.pack("=I", len(body)) + body


def decode(body: bytes) -> Frame:
    """Return the frame ``body`` holds.

    Args:
      body: A frame's JSON body, without its length.

    Returns:
      frame: The message.

    Raises:
      BridgeError: ``body`` is not a frame.

    """
    try:
        return json_loads(body, Frame)
    except (TypeError, ValueError) as error:
        raise BridgeError("Malformed bridge frame.") from error


async def read_frame(
    reader: asyncio.StreamReader,
    *,
    limit: int = 64 << 20,
) -> Frame | None:
    """Read one frame; ``None`` at a clean end of stream.

    Args:
      reader: The stream.
      limit: Largest body accepted.

    Returns:
      frame: The message, or ``None`` when the stream ended between frames.

    Raises:
      BridgeError: A frame is truncated, oversized, or malformed.

    """
    try:
        head = await reader.readexactly(4)
    except asyncio.IncompleteReadError as error:
        if error.partial:
            raise BridgeError("Truncated bridge frame header.") from error
        return None
    (size,) = struct.unpack("=I", head)
    if size > limit:
        raise BridgeError(f"Bridge frame of {size} bytes exceeds {limit}.")
    try:
        body = await reader.readexactly(size)
    except asyncio.IncompleteReadError as error:
        raise BridgeError("Truncated bridge frame.") from error
    return decode(body)


def receive_frame(sock: socket.socket, *, limit: int = 64 << 20) -> Frame | None:
    """Read one frame from a blocking socket; ``None`` at a clean end of stream.

    Args:
      sock: The connected socket.
      limit: Largest body accepted.

    Returns:
      frame: The message, or ``None`` when the peer closed between frames.

    Raises:
      BridgeError: A frame is truncated, oversized, or malformed.

    """
    head = sock.recv(4, socket.MSG_WAITALL)
    if not head:
        return None
    if len(head) < 4:
        raise BridgeError("Truncated bridge frame header.")
    (size,) = struct.unpack("=I", head)
    if size > limit:
        raise BridgeError(f"Bridge frame of {size} bytes exceeds {limit}.")
    body = sock.recv(size, socket.MSG_WAITALL) if size else b""
    if len(body) < size:
        raise BridgeError("Truncated bridge frame.")
    return decode(body)


def peer_uid(sock: socket.socket | TransportSocket) -> int:
    """Return the user id of the process on the other end of a Unix socket.

    Args:
      sock: A connected Unix socket.

    Returns:
      uid: The peer's user id, as the kernel reports it.

    """
    if sys.platform == "darwin":
        # Darwin's SOL_LOCAL/LOCAL_PEERCRED returns xucred: version, then uid.
        credentials = sock.getsockopt(0, 1, 128)
        _, uid = struct.unpack_from("=II", credentials)
        return uid
    credentials = sock.getsockopt(
        socket.SOL_SOCKET,
        socket.SO_PEERCRED,
        struct.calcsize("3i"),
    )
    _, uid, _ = struct.unpack("3i", credentials)
    return uid


def write_pairing(pairing: Pairing) -> Path:
    """Advertise ``pairing`` to sessions of this user.

    Args:
      pairing: The connected profile.

    Returns:
      path: Its record, readable by this user alone.

    Raises:
      BridgeError: The profile id is not one the extension makes.

    """
    path = _record(pairing.profile)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(json_dumps(asdict(pairing)))
        Path(temporary).replace(path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return path


def remove_pairing(profile: str, *, pid: int) -> None:
    """Remove ``profile``'s record if host ``pid`` still owns it."""
    path = _record(profile)
    pairing = _read(path)
    if pairing is not None and pairing.pid == pid:
        path.unlink(missing_ok=True)


def paired_profiles() -> tuple[Pairing, ...]:
    """Return every connected profile.

    Returns:
      pairings: Those whose host still runs, ordered by label then id.

    """
    directory = state_dir() / "rekursiv-ai" / "wesearch" / "chrome" / "profiles"
    found = (_read(path) for path in sorted(directory.glob("*.json")))
    return tuple(
        sorted(
            (p for p in found if p is not None and _alive(p.pid)),
            key=lambda p: (p.label, p.profile),
        ),
    )


def select_pairing(profile: str) -> Pairing:
    """Return the connected profile a session targets.

    Args:
      profile: The profile id; empty chooses the only connected profile.

    Returns:
      pairing: The selected profile; never inferred from window focus or from
        whichever host answers first.

    Raises:
      BridgeError: No such profile is connected, or none is.
      ValueError: ``profile`` is empty and several are connected.

    """
    live = paired_profiles()
    if profile:
        chosen = [p for p in live if p.profile == profile]
        if not chosen:
            raise BridgeError(
                f"Chrome profile {profile} is not connected; open the wesearch "
                "extension in that profile and connect it.",
            )
        return chosen[0]
    if len(live) > 1:
        names = ", ".join(f"{p.profile} ({p.label})" for p in live)
        raise ValueError(
            f"Several Chrome profiles are connected; choose one by id: {names}.",
        )
    if not live:
        raise BridgeError(
            "No Chrome profile is connected; open the wesearch extension in a "
            "profile and connect it.",
        )
    (only,) = live
    return only


def _record(profile: str) -> Path:
    if re.fullmatch(r"[0-9a-f]{16}", profile) is None:
        # pragma: no mutate[diagnostic-text] start -- Only a person reads it.
        raise BridgeError("A Chrome profile id is 16 lowercase hex digits.")
        # pragma: no mutate end
    return (
        state_dir()
        / "rekursiv-ai"
        / "wesearch"
        / "chrome"
        / "profiles"
        / f"{profile}.json"
    )


def _read(path: Path) -> Pairing | None:
    """Read a pairing record; ``None`` if absent or unreadable."""
    try:
        return json_loads(path.read_bytes(), Pairing)
    except (OSError, TypeError, ValueError):
        return None


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True
