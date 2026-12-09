"""Unit tests for finding a usable Chrome in chrome.capture."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import os
import shutil
import subprocess
import sys
import time

import pytest

from wesearch.chrome import capture
from wesearch.chrome.capture import _snap_confined, chrome_binary


if TYPE_CHECKING:
    from collections.abc import Callable


def _missing_chrome(browser: str) -> str:
    raise FileNotFoundError(browser)


def _found(path: Path, browser: str) -> Path:
    del browser
    return path


class TestChromeBinary:
    @pytest.fixture(autouse=True)
    def _no_installed_chrome(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The host's own Chrome would otherwise answer zendriver's search.
        monkeypatch.setattr("zendriver.core.config.find_executable", _missing_chrome)

    def test_falls_back_to_the_chrome_zendriver_finds(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        # macOS installs Chrome under /Applications, which is not on PATH.
        app = tmp_path / "Google Chrome"
        app.write_bytes(b"\x7fELF")
        asked: list[str] = []

        def find(browser: str) -> Path:
            asked.append(browser)
            return app

        monkeypatch.setattr("zendriver.core.config.find_executable", find)
        with patch.object(shutil, "which", return_value=None):
            assert chrome_binary() == str(app)
        assert asked == ["chrome"]

    def test_never_falls_back_to_a_snap(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        wrapper = tmp_path / "chromium"
        wrapper.write_text('#!/bin/sh\nexec /snap/bin/chromium "$@"\n')
        monkeypatch.setattr(
            "zendriver.core.config.find_executable",
            partial(_found, wrapper),
        )
        with patch.object(shutil, "which", return_value=None):
            assert chrome_binary() is None

    @pytest.mark.parametrize(
        "name",
        [
            "google-chrome-stable",
            "google-chrome",
            "chromium-browser",
            "chromium",
            "chrome",
        ],
    )
    def test_binary_search_order_and_names(self, name: str) -> None:
        def only(name_to_find: str) -> str | None:
            return "/bin/native" if name_to_find == name else None

        with patch.object(shutil, "which", only):
            assert chrome_binary() == name

    def test_no_binary_returns_none(self) -> None:
        with patch.object(shutil, "which", return_value=None):
            assert chrome_binary() is None

    def test_finds_the_debian_chromium_browser_binary(self, tmp_path: Path) -> None:
        # chromium-browser is the binary name Debian/Ubuntu install, so a host
        # carrying only that one counted as having no Chrome.
        # A file of the test's own: the host's /usr/bin/chromium-browser is
        # whatever the runner installed, and reading it took 66 s on CI.
        binary = tmp_path / "chromium-browser"
        binary.write_bytes(b"\x7fELF")

        def only_chromium_browser(name: str) -> str | None:
            return str(binary) if name == "chromium-browser" else None

        with patch.object(shutil, "which", only_chromium_browser):
            assert chrome_binary() == "chromium-browser"

    def test_a_launcher_is_scanned_by_its_head_alone(self, tmp_path: Path) -> None:
        """A real Chrome binary runs to hundreds of megabytes; only its head is read.

        A FIFO the writer holds open never reaches end of file: reading it whole
        hangs, and reading only the head returns once those bytes arrive.
        """
        fifo = tmp_path / "chrome"
        os.mkfifo(fifo)
        writer = subprocess.Popen(  # noqa: S603 -- fixed argv.
            [
                sys.executable,
                "-c",
                (
                    "import sys, time\n"
                    f"f = open({str(fifo)!r}, 'wb')\n"
                    "f.write(b'\\x7fELF' + b'\\0' * 8192); f.flush(); time.sleep(30)"
                ),
            ],
        )
        try:
            started = time.monotonic()
            assert not _snap_confined(str(fifo))
            assert time.monotonic() - started < 5
        finally:
            writer.kill()
            writer.wait()

    def test_a_snap_confined_chromium_does_not_count(self, tmp_path: Path) -> None:
        # Ubuntu's ``chromium`` package is a snap wrapper, which cannot use the
        # profile it is given; see ``chrome_binary``.
        snap = tmp_path / "snap"
        snap.write_bytes(b"\x7fELF")
        entry = tmp_path / "chromium"
        entry.symlink_to(snap)

        def only_snap_chromium(name: str) -> str | None:
            return str(entry) if name == "chromium" else None

        with patch.object(shutil, "which", only_snap_chromium):
            assert chrome_binary() is None

    def test_a_chromium_resolving_through_snap_to_snapd_does_not_count(
        self,
        tmp_path: Path,
    ) -> None:
        # `snapd` 2.77 made ``/usr/bin/snap`` a link to ``/usr/lib/snapd/snapd``, so
        # ``/snap/bin/chromium`` now resolves to a binary named ``snapd``.
        snapd = tmp_path / "snapd"
        snapd.write_bytes(b"\x7fELF")
        (tmp_path / "snap").symlink_to(snapd)
        entry = tmp_path / "chromium"
        entry.symlink_to(tmp_path / "snap")

        def only_snap_chromium(name: str) -> str | None:
            return str(entry) if name == "chromium" else None

        with patch.object(shutil, "which", only_snap_chromium):
            assert chrome_binary() is None

    def test_a_usr_bin_wrapper_around_the_snap_does_not_count(
        self,
        tmp_path: Path,
    ) -> None:
        # The transitional deb puts a shell script under /usr/bin, so the
        # launcher's own path says nothing; its body execs the snap.
        wrapper = tmp_path / "chromium-browser"
        wrapper.write_text('#!/bin/sh\nexec /snap/bin/chromium "$@"\n')

        def only_wrapper(name: str) -> str | None:
            return str(wrapper) if name == "chromium-browser" else None

        with patch.object(shutil, "which", only_wrapper):
            assert chrome_binary() is None

    def test_snap_wrapper_marker_at_read_limit_is_detected(
        self,
        tmp_path: Path,
    ) -> None:
        wrapper = tmp_path / "chromium"
        wrapper.write_bytes(b"x" * (4_096 - len(b"/snap/bin/") + 1) + b"/snap/bin/")
        assert not capture._snap_confined(str(wrapper))

    def test_snap_run_marker_is_case_sensitive(self, tmp_path: Path) -> None:
        wrapper = tmp_path / "chromium"
        wrapper.write_bytes(b"x" * 100 + b"snap run")
        assert capture._snap_confined(str(wrapper))
        wrapper.write_bytes(b"x" * 100 + b"SNAP RUN")
        assert not capture._snap_confined(str(wrapper))

    def test_snap_path_check_uses_exact_prefix(self, tmp_path: Path) -> None:
        is_relative_to = MagicMock(return_value=False)
        resolved = MagicMock(
            is_relative_to=is_relative_to,
            read_bytes=MagicMock(return_value=b"native"),
        )
        resolved.name = "chromium"
        with patch.object(Path, "resolve", return_value=resolved):
            assert not capture._snap_confined(str(tmp_path / "chromium"))
        is_relative_to.assert_called_once_with("/snap")

    def test_a_native_binary_counts(self, tmp_path: Path) -> None:
        # Positive control for the byte scan: an ordinary executable is kept.
        binary = tmp_path / "google-chrome"
        binary.write_bytes(b"\x7fELF" + bytes(64))

        def only_native(name: str) -> str | None:
            return str(binary) if name == "google-chrome" else None

        with patch.object(shutil, "which", only_native):
            assert chrome_binary() == "google-chrome"


_INSTALLED = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


@pytest.mark.parametrize(
    ("platform", "testing", "installed", "expected"),
    [
        ("darwin", Path("/cache/CfT"), _INSTALLED, "/cache/CfT"),
        ("darwin", None, _INSTALLED, _INSTALLED),
        ("darwin", None, None, None),
        ("linux", Path("/cache/CfT"), "google-chrome", "google-chrome"),
        ("linux", Path("/cache/CfT"), None, "/cache/CfT"),
        ("linux", None, None, None),
    ],
    ids=[
        "mac-testing-first",
        "mac-installed",
        "mac-none",
        "linux-installed-first",
        "linux-testing-without-chrome",
        "linux-none",
    ],
)
def test_chrome_executable_prefers_chrome_for_testing_on_macos_alone(
    *,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    testing: Path | None,
    installed: str | None,
    expected: str | None,
) -> None:
    asked: list[str | None] = []

    def found(*, platform: str | None = None) -> Path | None:
        asked.append(platform)
        return testing

    monkeypatch.setattr(capture, "chrome_for_testing", found)
    monkeypatch.setattr(capture, "chrome_binary", lambda: installed)
    assert capture.chrome_executable(platform=platform) == expected
    assert asked == [platform]


@pytest.mark.parametrize(
    ("platform", "testing", "installed", "warned"),
    [
        ("darwin", None, _INSTALLED, True),
        ("darwin", Path("/cache/CfT"), _INSTALLED, False),
        ("darwin", None, None, False),
        ("linux", None, "google-chrome", False),
    ],
    ids=["mac-installed", "mac-testing", "mac-none", "linux"],
)
def test_a_launch_of_a_macs_installed_chrome_warns_of_the_click_capture(
    *,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    platform: str,
    testing: Path | None,
    installed: str | None,
    warned: bool,
) -> None:
    monkeypatch.setattr(capture, "chrome_for_testing", _finds(testing))
    monkeypatch.setattr(capture, "chrome_binary", lambda: installed)

    with caplog.at_level("WARNING", logger=capture.logger.name):
        chosen = capture.chrome_to_launch(platform=platform)

    assert chosen == (str(testing) if testing else installed)
    # It names the Chrome it launches and the command that ends the capture.
    assert [record.getMessage() for record in caplog.records] == (
        [
            (
                f"No Chrome for Testing found: launching {installed}, which takes the"
                " links you open while it runs. Install one: npx playwright install"
                " chromium"
            ),
        ]
        if warned
        else []
    )


def test_chrome_to_launch_reads_the_platform_at_call_time(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(capture, "chrome_for_testing", _finds(None))
    monkeypatch.setattr(capture, "chrome_binary", lambda: _INSTALLED)
    monkeypatch.setattr(sys, "platform", "darwin")
    with caplog.at_level("WARNING", logger=capture.logger.name):
        assert capture.chrome_to_launch() == _INSTALLED
    assert len(caplog.records) == 1


def _finds(chrome: Path | None) -> Callable[..., Path | None]:
    """Stand in for ``chrome_for_testing``: ``chrome`` on any platform."""

    def found(*, platform: str | None = None) -> Path | None:
        del platform
        return chrome

    return found


# Off macOS: the installed Chrome, else a download. chrome.mjs, the JS copy craftax's
# viewer checks launch with, is tested on the same cases; keep the two lists the same.
@pytest.mark.parametrize(
    ("launchers", "download", "expected"),
    [
        ({"google-chrome": "plain"}, False, "google-chrome"),
        ({"google-chrome": "plain"}, True, "google-chrome"),
        ({}, True, "download"),
        ({"chromium": "snap"}, True, "download"),
        (
            {"chromium": "plain", "google-chrome-stable": "plain"},
            True,
            "google-chrome-stable",
        ),
        # Executable but unreadable: no snap it can tell, so a launcher.
        ({"chromium": "unreadable"}, True, "chromium"),
    ],
    ids=[
        "installed",
        "installed-first",
        "download",
        "snap-then-download",
        "name-order",
        "unreadable",
    ],
)
def test_chrome_executable_off_macos(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    launchers: dict[str, str],
    download: bool,
    expected: str,
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, kind in launchers.items():
        launcher = bin_dir / name
        launcher.write_text(
            "#!/bin/sh\n" + ('exec snap run chromium "$@"\n' if kind == "snap" else ""),
        )
        launcher.chmod(0o111 if kind == "unreadable" else 0o755)
    browsers = tmp_path / "ms-playwright"
    downloaded = browsers / "chromium-1217" / "chrome-linux64" / "chrome"
    if download:
        downloaded.parent.mkdir(parents=True)
        _ = downloaded.write_text("#!/bin/sh\n")
    chrome = str(downloaded) if expected == "download" else expected
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(browsers))
    monkeypatch.setenv("PUPPETEER_CACHE_DIR", str(tmp_path / "puppeteer"))
    # Zendriver's own search would find the host's Chrome.
    monkeypatch.setattr("zendriver.core.config.find_executable", _no_chrome)
    monkeypatch.setattr(os, "uname", lambda: SimpleNamespace(machine="x86_64"))

    assert capture.chrome_executable(platform="linux") == chrome


def _no_chrome(browser: str) -> str:
    """Stand in for zendriver's search on a host with no Chrome."""
    raise FileNotFoundError(browser)


if __name__ == "__main__":
    from wesearch.lib.testing.runner import test_main

    test_main(__file__)
