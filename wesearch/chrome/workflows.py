"""Browser workflows a paired profile runs for a session, beyond the common actions.

Each workflow is one call into the extension, which enforces tab ownership,
site approval, and the user's consent; see ``extension/workflows.js``. This
side validates arguments before anything reaches Chrome and turns what the
user approved into local files: a finished download becomes an artifact only
once its bytes are verified, and exported page assets become a bundle with a
manifest. A workflow that needs consent answers ``{"outcome": "pending",
"request": N}``; ``request`` with that ``N`` reports ``pending``, ``denied``,
or ``completed`` and the result.

Operations:

- Documents: ``snapshot``, ``locate``, ``hit_test``, ``evaluate``.
- Input: ``hover``, ``double_click``, ``click_at``, ``move``, ``type``,
  ``select``, ``check``, ``uncheck``, ``shortcut``.
- Navigation: ``back``, ``forward``, ``reload``, ``wait``.
- Viewport and cursor: ``viewport``, ``viewport_reset``, ``cursor``.
- Lifecycle: ``keep``, ``release``, ``handoff``, ``end_turn``, ``resume_turn``,
  ``focus``, ``takeover``, ``resume``, ``request``.
- Files: ``upload``, ``download``, ``assets``, ``export_assets``.
- Profile: ``tabs_query``, ``history``, ``bookmarks``, ``bookmark_change``,
  ``recent``, ``top_sites``, ``notify``, ``layout``.
- DevTools: ``cdp_targets``, ``cdp``, ``cdp_subscribe``, ``cdp_events``.
- WebMCP: ``webmcp_tools``, ``webmcp_call``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, NotRequired, Protocol, TypedDict, get_args

import base64
import itertools
import json
import re
import secrets
import shutil

from treekle import PlainTree, from_plain

from wesearch.lib.userdirs import cache_dir


__all__ = ["BrowserOperation", "Connected", "run"]

BrowserOperation = Literal[
    "snapshot",
    "locate",
    "hit_test",
    "evaluate",
    "hover",
    "double_click",
    "click_at",
    "move",
    "type",
    "select",
    "check",
    "uncheck",
    "shortcut",
    "back",
    "forward",
    "reload",
    "wait",
    "viewport",
    "viewport_reset",
    "cursor",
    "keep",
    "release",
    "handoff",
    "end_turn",
    "resume_turn",
    "focus",
    "takeover",
    "resume",
    "request",
    "upload",
    "download",
    "assets",
    "export_assets",
    "tabs_query",
    "history",
    "bookmarks",
    "bookmark_change",
    "recent",
    "top_sites",
    "notify",
    "layout",
    "cdp_targets",
    "cdp",
    "cdp_subscribe",
    "cdp_events",
    "webmcp_tools",
    "webmcp_call",
]


class Connected(Protocol):
    """What a workflow needs of a session's connection to its profile."""

    @property
    def session(self) -> str:
        """The session's id at the extension."""
        ...

    def call(
        self,
        op: str,
        params: dict[str, PlainTree],
        *,
        timeout_sec: float,
    ) -> dict[str, PlainTree]:
        """Run ``op`` in the extension once."""
        ...


def run(
    connected: Connected,
    operation: str,
    *,
    tab_id: str,
    params: dict[str, PlainTree],
    timeout_sec: float,
) -> dict[str, PlainTree]:
    """Run ``operation`` in the session's profile once; never resend it.

    Args:
      connected: The session's connection to its paired profile.
      operation: One of :data:`BrowserOperation`.
      tab_id: The owned tab it acts on; empty for profile-wide operations.
      params: The operation's arguments.
      timeout_sec: The whole operation's deadline.

    Returns:
      data: What the extension answered; for a finished download or export,
        the local artifact or bundle in place of the transferred bytes.

    Raises:
      ValueError: The operation or its arguments are invalid.
      ExtensionError: The extension refused or failed it.

    """
    if operation not in get_args(BrowserOperation):
        raise ValueError(f"Unknown browser workflow {operation!r}.")
    if {"tab", "operation", "deadline_ms"} & params.keys():
        raise ValueError("Pass the tab as tab_id and the operation as operation.")
    if operation == "viewport":
        _check_viewport(params)
    answer = connected.call(
        "workflow",
        {
            **params,
            "operation": operation,
            **({"tab": tab_id} if tab_id else {}),
            "deadline_ms": round(timeout_sec * 1000),
        },
        # Past the extension's own deadline, so it reports the timeout.
        timeout_sec=timeout_sec + 5,
    )
    if answer.get("kind") == "download" and answer.get("outcome") in (
        "completed",
        "failed",
    ):
        return _artifact(connected.session, answer)
    if answer.get("kind") == "export" and answer.get("outcome") == "completed":
        return _bundle(answer)
    return answer


def _check_viewport(params: dict[str, PlainTree]) -> None:
    width, height = params.get("width"), params.get("height")
    if (
        not isinstance(width, int)
        or not isinstance(height, int)
        or isinstance(width, bool)
        or isinstance(height, bool)
    ):
        raise TypeError("A viewport is whole CSS pixels: integer width and height.")
    if width < 100 or width > 7680 or height < 100 or height > 4320:
        raise ValueError("A viewport is 100-7680 by 100-4320 CSS pixels.")


def _downloads(session: str) -> Path:
    """Return the session's download directory, made private to this user."""
    directory = cache_dir() / "rekursiv-ai" / "wesearch" / "downloads" / session
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return directory


# Chrome saved it under its downloads folder in ``wesearch/<session>/``, a name the
# extension chose; anything elsewhere is not this session's.
def _artifact(session: str, answer: dict[str, PlainTree]) -> dict[str, PlainTree]:
    """Claim a finished download's file once its bytes match what Chrome reported."""
    finished = from_plain(answer, _Download)
    written = Path(finished.get("filename", ""))
    if (
        not written.is_absolute()
        or written.parent.name != session
        or written.parent.parent.name != "wesearch"
        or ".." in written.parts
    ):
        return {**answer, "reason": "Chrome attributed no file to the download."}
    size = written.stat().st_size if written.is_file() else -1
    reason = (
        f"The download was {finished.get('state', 'not finished')}."
        if finished.get("state") != "completed"
        else "The download is incomplete."
        if size != finished.get("received_bytes", -2)
        or size != finished.get("total_bytes", size)
        else f"The download exceeds the {finished.get('max_bytes', 0)}-byte limit."
        if size > finished.get("max_bytes", 0)
        else ""
    )
    if reason:
        written.unlink(missing_ok=True)
        return {**answer, "reason": reason}
    directory = _downloads(session)
    name = _free_name(directory, written.name)
    shutil.move(written, directory / name)
    path: PlainTree = str(directory / name)
    return {**answer, "artifact": {"path": path, "name": name, "size": size}}


def _bundle(answer: dict[str, PlainTree]) -> dict[str, PlainTree]:
    """Write exported assets to a new bundle with a manifest of their files."""
    items = from_plain(answer.get("items", []), list[_Asset])
    assets = cache_dir() / "rekursiv-ai" / "wesearch" / "assets"
    assets.mkdir(mode=0o700, parents=True, exist_ok=True)
    bundle = assets / secrets.token_hex(8)
    bundle.mkdir(mode=0o700)
    manifest: list[PlainTree] = []
    for item in items:
        if item["status"] != "ok":
            manifest.append({"id": item["id"], "status": item["status"]})
            continue
        name = _free_name(bundle, item.get("source", "").rsplit("/", 1)[-1])
        (bundle / name).write_bytes(base64.b64decode(item.get("data", "")))
        manifest.append(
            {
                "id": item["id"],
                "file": name,
                "size": item.get("size", 0),
                "media_type": item.get("media_type", ""),
            },
        )
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return {
        "outcome": "completed",
        "request": answer.get("request", 0),
        "bundle": str(bundle),
        "items": manifest,
    }


def _free_name(directory: Path, wanted: str) -> str:
    """Return a safe file name for ``wanted`` that names no file in ``directory``."""
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", Path(wanted).name).strip(". ")[:100]
    base = base or "download"
    stem, dot, suffix = base.rpartition(".")
    stem, suffix = (stem, dot + suffix) if stem else (base, "")
    chosen = base
    copies = itertools.count(1)
    while (directory / chosen).exists():
        chosen = f"{stem}-{next(copies)}{suffix}"
    return chosen


class _Download(TypedDict):
    filename: NotRequired[str]
    state: NotRequired[str]
    received_bytes: NotRequired[int]
    total_bytes: NotRequired[int]
    max_bytes: NotRequired[int]


class _Asset(TypedDict):
    id: str
    status: str
    media_type: NotRequired[str]
    size: NotRequired[int]
    data: NotRequired[str]
    source: NotRequired[str]
