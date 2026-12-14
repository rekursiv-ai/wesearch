"""Tests for the browser workflows a paired profile runs for a session."""

from __future__ import annotations

from pathlib import Path

import base64
import stat

from treekle import PlainTree, json_loads

import pytest

from wesearch.chrome import workflows
from wesearch.lib.userdirs import cache_dir


class _Connected:
    """A paired profile: records each call, answers from a script."""

    def __init__(self, answer: dict[str, PlainTree] | None = None) -> None:
        self.session = "s1"
        self.calls: list[tuple[str, dict[str, PlainTree], float]] = []
        self.answer: dict[str, PlainTree] = answer or {"outcome": "completed"}

    def call(
        self,
        op: str,
        params: dict[str, PlainTree],
        *,
        timeout_sec: float,
    ) -> dict[str, PlainTree]:
        self.calls.append((op, params, timeout_sec))
        return self.answer


def test_a_workflow_runs_once_in_the_extension_under_its_deadline() -> None:
    connected = _Connected({"nodes": []})
    data = workflows.run(
        connected,
        "snapshot",
        tab_id="h1",
        params={"limit": 5},
        timeout_sec=7,
    )
    assert data == {"nodes": []}
    ((op, params, timeout),) = connected.calls
    assert op == "workflow"
    assert params == {
        "limit": 5,
        "operation": "snapshot",
        "tab": "h1",
        "deadline_ms": 7000,
    }
    assert timeout > 7


def test_a_profile_wide_workflow_names_no_tab() -> None:
    connected = _Connected()
    workflows.run(connected, "history", tab_id="", params={}, timeout_sec=1)
    assert "tab" not in connected.calls[0][1]


@pytest.mark.parametrize(
    ("operation", "params", "message"),
    [
        ("teleport", {}, "Unknown browser workflow"),
        ("viewport", {"width": 99, "height": 600}, "100-7680"),
        ("viewport", {"width": 800, "height": 4321}, "100-4320"),
        ("snapshot", {"tab": "other"}, "tab_id"),
        ("snapshot", {"operation": "evaluate"}, "operation"),
    ],
)
def test_invalid_workflows_never_reach_the_browser(
    operation: str,
    params: dict[str, PlainTree],
    message: str,
) -> None:
    connected = _Connected()
    with pytest.raises(ValueError, match=message):
        workflows.run(connected, operation, tab_id="h1", params=params, timeout_sec=1)
    assert not connected.calls


@pytest.mark.parametrize(
    "params",
    [{"width": 800.5, "height": 600}, {"width": True, "height": 600}, {"width": 800}],
)
def test_a_viewport_is_whole_pixels(params: dict[str, PlainTree]) -> None:
    connected = _Connected()
    with pytest.raises(TypeError, match="whole"):
        workflows.run(connected, "viewport", tab_id="h1", params=params, timeout_sec=1)
    assert not connected.calls


@pytest.mark.parametrize(("width", "height"), [(100, 100), (7680, 4320)])
def test_a_viewport_within_the_limits_reaches_the_browser(
    width: int,
    height: int,
) -> None:
    connected = _Connected()
    params: dict[str, PlainTree] = {"width": width, "height": height}
    workflows.run(connected, "viewport", tab_id="h1", params=params, timeout_sec=1)
    assert connected.calls[0][1]["width"] == width


def _finished(
    filename: Path,
    *,
    size: int = 3,
    state: str = "completed",
    max_bytes: int = 100,
) -> dict[str, PlainTree]:
    return {
        "outcome": "completed" if state == "completed" else "failed",
        "request": 3,
        "kind": "download",
        "filename": str(filename),
        "state": state,
        "received_bytes": size,
        "total_bytes": size,
        "max_bytes": max_bytes,
    }


@pytest.fixture
def chrome_downloads(tmp_path: Path) -> Path:
    """Chrome's downloads folder, with the session's own subfolder."""
    folder = tmp_path / "Downloads" / "wesearch" / "s1"
    folder.mkdir(parents=True)
    return folder


def test_a_finished_download_becomes_a_verified_artifact_without_overwriting(
    chrome_downloads: Path,
) -> None:
    kept = cache_dir() / "rekursiv-ai" / "wesearch" / "downloads" / "s1"
    kept.mkdir(mode=0o700, parents=True)
    (kept / "report.pdf").write_bytes(b"old")
    (chrome_downloads / "report.pdf").write_bytes(b"new")
    connected = _Connected(_finished(chrome_downloads / "report.pdf"))
    data = workflows.run(
        connected,
        "request",
        tab_id="",
        params={"request": 3},
        timeout_sec=1,
    )
    artifact = data["artifact"]
    assert isinstance(artifact, dict)
    assert artifact["name"] == "report-1.pdf"
    assert artifact["size"] == 3
    assert Path(str(artifact["path"])).read_bytes() == b"new"
    assert (kept / "report.pdf").read_bytes() == b"old"
    assert not (chrome_downloads / "report.pdf").exists()


def test_an_artifact_folder_is_private_to_this_user(chrome_downloads: Path) -> None:
    (chrome_downloads / "a.txt").write_bytes(b"abc")
    data = workflows.run(
        _Connected(_finished(chrome_downloads / "a.txt")),
        "request",
        tab_id="",
        params={"request": 3},
        timeout_sec=1,
    )
    artifact = data["artifact"]
    assert isinstance(artifact, dict)
    folder = Path(str(artifact["path"])).parent
    assert folder == cache_dir() / "rekursiv-ai" / "wesearch" / "downloads" / "s1"
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700


@pytest.mark.parametrize(
    ("written", "finished", "reason"),
    [
        (b"", {"state": "canceled"}, "canceled"),
        (b"abc", {"size": 4}, "incomplete"),
        (b"abcdef", {"size": 6, "max_bytes": 5}, "exceeds the 5-byte limit"),
        (None, {}, "incomplete"),
    ],
)
def test_a_download_that_is_not_verified_yields_no_artifact(
    chrome_downloads: Path,
    written: bytes | None,
    finished: dict[str, int | str],
    reason: str,
) -> None:
    file = chrome_downloads / "f.bin"
    if written is not None:
        file.write_bytes(written)
    answer = _finished(
        file,
        size=int(finished.get("size", 3)),
        state=str(finished.get("state", "completed")),
        max_bytes=int(finished.get("max_bytes", 100)),
    )
    data = workflows.run(
        _Connected(answer),
        "request",
        tab_id="",
        params={"request": 3},
        timeout_sec=1,
    )
    assert "artifact" not in data
    assert reason in str(data["reason"])
    assert not file.exists()


@pytest.mark.parametrize(
    ("filename", "absolute"),
    [
        ("wesearch/s1/f.bin", False),
        ("wesearch/s2/f.bin", True),
        ("other/s1/f.bin", True),
    ],
)
def test_a_file_outside_the_sessions_folder_is_not_claimed(
    tmp_path: Path,
    filename: str,
    absolute: bool,
) -> None:
    written = tmp_path / filename if absolute else Path(filename)
    data = workflows.run(
        _Connected(_finished(written)),
        "request",
        tab_id="",
        params={"request": 3},
        timeout_sec=1,
    )
    assert "artifact" not in data
    assert "attributed no file" in str(data["reason"])


def test_exported_assets_become_a_bundle_with_a_manifest() -> None:
    answer: dict[str, PlainTree] = {
        "outcome": "completed",
        "request": 4,
        "kind": "export",
        "items": [
            {
                "id": "d:0",
                "status": "ok",
                "media_type": "image/png",
                "size": 3,
                "data": base64.b64encode(b"png").decode(),
                "source": "https://a.example/img/../logo.png",
            },
            {"id": "d:1", "status": "expired"},
            {
                "id": "d:2",
                "status": "ok",
                "media_type": "text/css",
                "size": 2,
                "data": base64.b64encode(b"a{").decode(),
                "source": "https://a.example/logo.png",
            },
        ],
    }
    data = workflows.run(
        _Connected(answer),
        "request",
        tab_id="",
        params={"request": 4},
        timeout_sec=1,
    )
    bundle = Path(str(data["bundle"]))
    assert bundle.parent == cache_dir() / "rekursiv-ai" / "wesearch" / "assets"
    manifest = json_loads((bundle / "manifest.json").read_text(), list[PlainTree])
    assert manifest == [
        {"id": "d:0", "file": "logo.png", "size": 3, "media_type": "image/png"},
        {"id": "d:1", "status": "expired"},
        {"id": "d:2", "file": "logo-1.png", "size": 2, "media_type": "text/css"},
    ]
    assert (bundle / "logo.png").read_bytes() == b"png"
    assert data["items"] == manifest


if __name__ == "__main__":
    from wesearch.lib.testing.runner import test_main

    test_main(__file__)
