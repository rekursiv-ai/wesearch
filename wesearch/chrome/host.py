"""Native messaging host: routes frames between one Chrome profile and its sessions.

Chrome starts this host when the wesearch extension connects a profile, and
stops it when the extension disconnects. The host owns no browser authority of
its own: it authenticates each local session (same user, pairing token), opens
it at the extension, and routes calls, results, policy questions, and events so
that a session sees only its own. See :mod:`wesearch.chrome.bridge`.

Commands (``python -m wesearch.chrome``):

- ``install``: register the host for the extension in a Chrome user data
  directory; Chrome reads it when the extension connects.
- ``profiles``: list the connected profiles.
- ``serve``: what Chrome runs; not for people.
"""

# ruff: noqa: T201 -- The install and profiles commands report to the person.

from __future__ import annotations

from asyncio.trsock import TransportSocket
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Final, Protocol, TypedDict, cast

import argparse
import asyncio
import base64
import contextlib
import functools
import hashlib
import hmac
import itertools
import json
import logging
import os
import re
import secrets
import shutil
import sys
import tempfile

from treekle import PlainTree, from_plain, json_loads

from wesearch.chrome import bridge
from wesearch.chrome.bridge import Frame, FrameError, Pairing
from wesearch.lib.userdirs import config_dir, data_dir, state_dir


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


_CWD: Final[Path] = Path(__file__).resolve().parent

__all__ = [
    "EXTENSION_ID",
    "HOST_NAME",
    "Host",
    "extension_id",
    "extension_key",
    "install",
    "main",
    "run",
]

logger = logging.getLogger(__name__)

HOST_NAME: Final = "ai.rekursiv.wesearch"
"""The native messaging host's registered name."""

EXTENSION_ID: Final = "pedibkhflddaenkogjafghicdbmefbhb"
"""The extension's id, fixed by the public key in its manifest."""


class Host:
    """Route frames between the extension and the sessions it serves.

    Args:
      to_extension: Sends a frame to the extension.

    """

    def __init__(self, *, to_extension: Callable[[Frame], Awaitable[None]]) -> None:
        self._to_extension = to_extension
        self._sessions: dict[str, _Session] = {}
        self._calls: dict[int, _Route] = {}
        self._requests: dict[int, str] = {}
        self._ids = itertools.count(1)
        self.pairing: Pairing | None = None
        self.address = ""
        self.tasks: set[asyncio.Task[None]] = set()
        """Session connections being served; :meth:`close` cancels them."""
        self.open_timeout_sec = 10.0
        """How long the extension may take to open a session."""
        self.uploads: list[Path] = []
        """Directories holding files the user chose to upload."""

    async def on_extension(self, frame: Frame) -> None:
        """Act on one frame from the extension.

        Args:
          frame: A hello, a call's result, a policy question, an event, or a
            session's revocation.

        Raises:
          BridgeError: A hello names a different profile than this host serves.

        """
        kind = frame["type"]
        if kind == "hello":
            self._hello(frame.get("profile", ""), frame.get("label", ""))
        elif kind == "result":
            await self._result(frame)
        elif kind == "decide":
            await self._decide(frame)
        elif kind == "event":
            session = self._sessions.get(frame.get("session", ""))
            if session is not None:
                await session.send({"type": "event", "event": frame.get("event", {})})
        elif kind == "revoked":
            session = self._sessions.pop(frame.get("session", ""), None)
            if session is not None:
                session.ended = True
                session.close()
        elif kind == "store":
            await self._to_extension(self._store(frame))

    async def serve(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        peer_uid: int,
    ) -> None:
        """Serve one session connection until either side ends it.

        Args:
          reader: The session's frames.
          writer: Where its replies go.
          peer_uid: The user running the session; only this host's is served.

        """
        session = _Session(writer=writer)
        try:
            hello = await asyncio.wait_for(bridge.read_frame(reader), timeout=5)
            pairing = self._authentic(hello, peer_uid=peer_uid)
            if hello is None or pairing is None:
                return
            if not await self._open(session, hello.get("label", ""), pairing=pairing):
                return
            while (frame := await bridge.read_frame(reader)) is not None:
                await self._from_session(session, frame)
        except OSError:
            logger.debug("session connection ended", exc_info=True)
        finally:
            await self._drop(session)

    async def close(self) -> None:
        """Disconnect every session and withdraw the profile's pairing."""
        for session in list(self._sessions.values()):
            session.ended = True
            session.close()
        self._sessions.clear()
        for task in list(self.tasks):
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        if self.pairing is not None:
            bridge.remove_pairing(self.pairing.profile, pid=self.pairing.pid)
        for directory in self.uploads:
            shutil.rmtree(directory, ignore_errors=True)
        self.uploads.clear()

    # Chrome hands a page's file control only paths, so the bytes the extension read
    # from the user's choice land here, private to this user, until the host exits.
    def _store(self, frame: Frame) -> Frame:
        """Write files the user chose for an upload; answer with their paths."""
        request = frame.get("request", 0)
        try:
            files = from_plain(frame.get("details", {}).get("files", []), list[_Upload])
            contents = [base64.b64decode(f["data"], validate=True) for f in files]
        except (TypeError, ValueError):
            return {"type": "stored", "request": request}
        uploads = state_dir() / "rekursiv-ai" / "wesearch" / "chrome" / "uploads"
        uploads.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="host-", dir=uploads))
        self.uploads.append(directory)
        paths: list[PlainTree] = []
        names: set[str] = set()
        for upload, content in zip(files, contents, strict=True):
            name = _safe_name(upload["name"], taken=names)
            descriptor = os.open(
                directory / name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC,
                0o600,
            )
            with os.fdopen(descriptor, "wb") as out:
                out.write(content)
            paths.append(str(directory / name))
        return {"type": "stored", "request": request, "value": {"paths": paths}}

    def _hello(self, profile: str, label: str) -> None:
        if self.pairing is not None and profile != self.pairing.profile:
            raise bridge.BridgeError("The extension changed its profile id.")
        self.pairing = Pairing(
            profile=profile,
            label=label,
            address=self.address or f"\0rekursiv-ai-wesearch-{secrets.token_hex(16)}",
            token=self.pairing.token if self.pairing else secrets.token_urlsafe(32),
            pid=os.getpid(),
        )
        self.address = self.pairing.address
        bridge.write_pairing(self.pairing)

    def _authentic(self, hello: Frame | None, *, peer_uid: int) -> Pairing | None:
        """Return the pairing ``hello`` proves this user holds, else ``None``."""
        pairing = self.pairing
        if (
            hello is None
            or pairing is None
            or hello["type"] != "hello"
            or peer_uid != os.getuid()
        ):
            return None
        presented = hello.get("token", "").encode()
        return (
            pairing if hmac.compare_digest(presented, pairing.token.encode()) else None
        )

    async def _open(self, session: _Session, label: str, *, pairing: Pairing) -> bool:
        """Open ``session`` at the extension; tell the session how it went."""
        session.id = secrets.token_hex(8)
        opened: asyncio.Future[Frame] = asyncio.Future()
        session.opening = opened
        self._sessions[session.id] = session
        await self._call(session, op="session.open", params={"label": label}, call=0)
        result = await asyncio.wait_for(opened, timeout=self.open_timeout_sec)
        if not result.get("ok", False):
            session.ended = True
            await session.send(
                {
                    "type": "result",
                    "call": 0,
                    "ok": False,
                    "error": result.get(
                        "error",
                        {"code": "invalid", "message": "Session refused."},
                    ),
                },
            )
            return False
        await session.send(
            {
                "type": "welcome",
                "session": session.id,
                "profile": pairing.profile,
                "label": pairing.label,
            },
        )
        return True

    async def _from_session(self, session: _Session, frame: Frame) -> None:
        kind = frame["type"]
        if kind == "decision":
            request = frame.get("request", 0)
            if self._requests.get(request) == session.id:
                del self._requests[request]
                await self._to_extension(
                    {
                        "type": "decision",
                        "request": request,
                        "allow": frame.get("allow", False),
                    },
                )
            return
        op = frame.get("op", "")
        if kind != "call" or op == "session.open" or session.ended:
            await session.send(
                {
                    "type": "result",
                    "call": frame.get("call", 0),
                    "ok": False,
                    "error": _invalid("The bridge does not accept that frame."),
                },
            )
            return
        if op == "session.end":
            session.ended = True
        await self._call(
            session,
            op=op,
            params=frame.get("params", {}),
            call=frame.get("call", 0),
        )

    async def _call(
        self,
        session: _Session,
        *,
        op: str,
        params: dict[str, PlainTree],
        call: int,
    ) -> None:
        number = next(self._ids)
        self._calls[number] = _Route(session=session.id, call=call)
        await self._to_extension(
            {
                "type": "call",
                "call": number,
                "session": session.id,
                "op": op,
                "params": params,
            },
        )

    async def _result(self, frame: Frame) -> None:
        route = self._calls.pop(frame.get("call", 0), None)
        if route is None:
            return
        session = self._sessions.get(route.session)
        if session is None:
            return
        if session.opening is not None and not session.opening.done():
            session.opening.set_result(frame)
            return
        await session.send({**frame, "call": route.call})

    async def _decide(self, frame: Frame) -> None:
        request = frame.get("request", 0)
        session = self._sessions.get(frame.get("session", ""))
        if session is None or session.ended:
            await self._to_extension(
                {"type": "decision", "request": request, "allow": False},
            )
            return
        self._requests[request] = session.id
        await session.send(
            {"type": "decide", "request": request, "details": frame.get("details", {})},
        )

    async def _drop(self, session: _Session) -> None:
        """Forget ``session``; tell the extension when it went without ending."""
        if self._sessions.get(session.id) is session:
            del self._sessions[session.id]
            if not session.ended and session.opening is not None:
                session.ended = True
                await self._call(
                    session,
                    op="session.end",
                    params={"reason": "drop"},
                    call=0,
                )
        for request in [r for r, s in self._requests.items() if s == session.id]:
            del self._requests[request]
            await self._to_extension(
                {"type": "decision", "request": request, "allow": False},
            )
        session.close()


async def run(
    stdin: asyncio.StreamReader,
    to_extension: Callable[[Frame], Awaitable[None]],
) -> None:
    """Serve the extension on ``stdin`` until it disconnects.

    Args:
      stdin: Frames from the extension.
      to_extension: Sends a frame to the extension.

    Raises:
      BridgeError: The extension's first frame is not a hello.

    """
    first = await bridge.read_frame(stdin)
    if first is None or first["type"] != "hello":
        raise bridge.BridgeError("The extension must open with a hello.")
    routed = Host(to_extension=to_extension)
    await routed.on_extension(first)

    server = await asyncio.start_unix_server(
        functools.partial(_accept, routed),
        path=routed.address,
    )
    try:
        while (frame := await bridge.read_frame(stdin)) is not None:
            await routed.on_extension(frame)
    finally:
        server.close()
        await routed.close()


def extension_key() -> str:
    """Return the public key in the extension's manifest, base64 DER."""
    manifest = _CWD / "extension" / "manifest.json"
    return json_loads(manifest.read_bytes(), _Manifest)["key"]


def extension_id(key: str) -> str:
    """Return the id Chrome gives an extension whose manifest holds ``key``."""
    digest = hashlib.sha256(base64.b64decode(key)).hexdigest()[:32]
    return "".join(chr(ord("a") + int(digit, 16)) for digit in digest)


def install(*, user_data_dir: Path, python: str = sys.executable) -> Path:
    """Register this host for the extension in a Chrome user data directory.

    Writes a launcher under wesearch's data directory and the host manifest
    Chrome reads when the extension connects. Grants no browser session:
    the user still connects a profile from the extension.

    Args:
      user_data_dir: Chrome's user data directory, e.g. ``~/.config/google-chrome``.
      python: The interpreter the launcher runs.

    Returns:
      manifest: The host manifest written.

    """
    (data_dir() / "rekursiv-ai" / "wesearch" / "chrome").mkdir(
        mode=0o700,
        parents=True,
        exist_ok=True,
    )
    launcher = data_dir() / "rekursiv-ai" / "wesearch" / "chrome" / "native-host"
    package = Host.__module__.rpartition(".")[0]
    launcher.write_text(
        f'#!/bin/sh\nexec {_quote(python)} -P -m {package} serve "$@"\n',
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    manifest = user_data_dir / "NativeMessagingHosts" / f"{HOST_NAME}.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "name": HOST_NAME,
                "description": "wesearch browser bridge",
                "path": str(launcher),
                "type": "stdio",
                "allowed_origins": [f"chrome-extension://{EXTENSION_ID}/"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    """Run a bridge command.

    Args:
      argv: The command line after the program name; ``None`` reads
        ``sys.argv``.

    Returns:
      code: The process exit code; 1 when Chrome hung up before its hello.

    """
    parser = argparse.ArgumentParser(
        prog="python -m wesearch.chrome",
        description=(__doc__ or "").strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args(argv))
    if flags.command == "install":
        manifest = install(user_data_dir=flags.user_data_dir)
        print(f"Registered {HOST_NAME} in {manifest}.")
        print(
            "Load the unpacked extension from "
            f"{_CWD / 'extension'} in chrome://extensions,"
            " then connect the profile from its toolbar button.",
        )
        return 0
    if flags.command == "profiles":
        for pairing in bridge.paired_profiles():
            print(f"{pairing.profile}\t{pairing.label}")
        return 0
    try:
        asyncio.run(_serve_stdio())
    except bridge.BridgeError:
        logger.warning("Chrome's connection ended unexpectedly.", exc_info=True)
        return 1
    return 0


class Flags(Protocol):
    """Parsed command-line flags."""

    command: str
    user_data_dir: Path


class _Manifest(TypedDict):
    key: str


@dataclass(slots=True, kw_only=True)
class _Route:
    session: str
    call: int


@dataclass(slots=True, kw_only=True)
class _Session:
    """One authenticated session connection."""

    writer: asyncio.StreamWriter
    id: str = ""
    ended: bool = False
    opening: asyncio.Future[Frame] | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def send(self, frame: Frame) -> None:
        async with self.lock:
            with contextlib.suppress(OSError):
                self.writer.write(bridge.encode(frame))
                await self.writer.drain()

    def close(self) -> None:
        with contextlib.suppress(OSError, RuntimeError):
            self.writer.close()


async def _accept(
    routed: Host,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> None:
    """Serve one session that connected to ``routed``'s socket."""
    task = asyncio.current_task()
    assert isinstance(task, asyncio.Task)
    routed.tasks.add(task)
    try:
        connection = cast(TransportSocket, writer.get_extra_info("socket"))
        await routed.serve(reader, writer, peer_uid=bridge.peer_uid(connection))
    finally:
        routed.tasks.discard(task)


class _Upload(TypedDict):
    name: str
    data: str


def _safe_name(name: str, *, taken: set[str]) -> str:
    """Return ``name`` as a plain file name, unique among ``taken``; record it."""
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", Path(name).name).strip(". ")[:100]
    base = base or "upload"
    stem, dot, suffix = base.rpartition(".")
    stem, suffix = (stem, dot + suffix) if stem else (base, "")
    chosen = base
    copies = itertools.count(1)
    while chosen in taken:
        chosen = f"{stem}-{next(copies)}{suffix}"
    taken.add(chosen)
    return chosen


def _invalid(message: str) -> FrameError:
    return {"code": "invalid", "message": message}


def _quote(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="command", required=True)
    installing = commands.add_parser("install", help="Register the native host.")
    installing.add_argument(
        "--user-data-dir",
        type=Path,
        default=config_dir() / "google-chrome",
        help="Chrome's user data directory (default: Google Chrome's).",
    )
    commands.add_parser("profiles", help="List connected profiles.")
    serving = commands.add_parser("serve", help="Run as Chrome's native host.")
    serving.add_argument("origin", nargs="*", help="What Chrome passes.")


async def _serve_stdio() -> None:
    loop = asyncio.get_running_loop()
    stdin = asyncio.StreamReader()
    await loop.connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(stdin),
        sys.stdin.buffer,
    )
    await run(stdin, functools.partial(_to_chrome, sys.stdout.buffer))


async def _to_chrome(stdout: BinaryIO, frame: Frame) -> None:
    """Write ``frame`` to Chrome, which takes at most 1 MiB from a host."""
    stdout.write(bridge.encode(frame, limit=1 << 20))
    stdout.flush()
