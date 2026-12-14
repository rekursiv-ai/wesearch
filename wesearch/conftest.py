"""Package-level pytest fixtures for wesearch.

Binds the autouse XDG isolation fixture at the package root: wesearch keeps
cookies, the Chrome profile, and caches under ``wesearch.lib.userdirs``, and an
unisolated test would write into the developer's real directories. Each test
also gets its own default session, so no egress or connection leaks between tests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from xml.sax.saxutils import escape

import shutil
import subprocess
import sys

import pytest

from wesearch.fetch.session import close_default_session
from wesearch.fetch.transport.zendriver import BrowserPool
from wesearch.lib.testing.resources import (
    isolate_user_dirs,
    pytest_collection_modifyitems,
    pytest_configure,
)
from wesearch.lib.userdirs import RUNTIME_DIR_VARIABLE


if TYPE_CHECKING:
    from collections.abc import Iterator


# Re-exported: an autouse fixture reaches only its conftest's directory.
__all__ = [
    "chrome_test_desktop",
    "fresh_default_session",
    "isolate_user_dirs",
    "pytest_collection_modifyitems",
    "pytest_configure",
    "stop_launched_chromes",
]


@pytest.fixture(scope="session")
def chrome_test_bus(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[str, str]]:
    """Start a private bus with no host desktop service activation."""
    runtime = tmp_path_factory.mktemp("chrome-desktop")
    address = f"unix:path={runtime / 'bus'}"
    executable = shutil.which("dbus-daemon")
    if sys.platform != "linux" or executable is None:
        yield str(runtime), address
        return
    config = runtime / "bus.conf"
    config.write_text(
        f"<busconfig><type>session</type><listen>{escape(address)}</listen>"
        '<policy context="default"><allow send_destination="*"/><allow receive_sender="*"/><allow own="*"/>'
        "</policy></busconfig>",
    )
    with subprocess.Popen(  # noqa: S603 -- The test's private session bus.
        [
            executable,
            f"--config-file={config}",
            "--nofork",
            f"--address={address}",
            "--print-address=1",
        ],
        stdout=subprocess.PIPE,
    ) as bus:
        try:
            if bus.stdout is None or not bus.stdout.readline():
                raise RuntimeError("The Chrome test session bus did not start.")
            yield str(runtime), address
        finally:
            bus.terminate()


@pytest.fixture
def chrome_test_desktop(
    monkeypatch: pytest.MonkeyPatch,
    chrome_test_bus: tuple[str, str],
) -> None:
    """Keep real Chrome tests off the user's Linux desktop session."""
    if sys.platform != "linux":
        return
    runtime, address = chrome_test_bus
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "WAYLAND_SOCKET", "XAUTHORITY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(RUNTIME_DIR_VARIABLE, runtime)
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", address)


@pytest.fixture(scope="module", autouse=True)
def stop_launched_chromes() -> Iterator[None]:
    """Stop every Chrome a test module launched.

    Module scope: 22 Chromes left running until session end starved a sibling
    suite of memory.
    """
    yield
    BrowserPool().shutdown(stop_launched=True)


@pytest.fixture(autouse=True)
def fresh_default_session() -> Iterator[None]:
    """Give each test its own default session, closed when the test ends."""
    close_default_session()
    yield
    close_default_session()
