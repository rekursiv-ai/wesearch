"""Find a Chrome that honors the profile it is launched with.

A snap-confined Chromium does not count: it ignores a ``--user-data-dir``
outside its sandbox.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import shutil


if TYPE_CHECKING:
    from zendriver.core import config
else:
    from wrapt import lazy_import

    config = lazy_import("zendriver.core.config")


__all__ = ["chrome_binary"]


def chrome_binary() -> str | None:
    """Return the first usable Chrome, or ``None``.

    Returns:
        binary: A native Chrome launcher name on PATH, else the installed Chrome
          zendriver finds (macOS and Windows install outside PATH), or ``None``.

    """
    for name in (
        "google-chrome-stable",
        "google-chrome",
        "chromium-browser",
        "chromium",
        "chrome",
    ):
        found = shutil.which(name)
        # A snap-confined Chromium ignores a ``--user-data-dir`` outside its
        # sandbox and falls back to its persistent profile, so runs are not
        # discarded and concurrent launches abort on its ``SingletonLock``.
        if found is None or _snap_confined(found):
            continue
        return name
    # Zendriver prefers the shortest path, which is the snap's /snap/bin/chromium
    # whenever one is installed.
    try:
        installed = str(config.find_executable("chrome"))
    except FileNotFoundError:
        return None
    return None if _snap_confined(installed) else installed


# The byte scan catches Ubuntu's ``/usr/bin/chromium-browser`` shell wrapper,
# which execs the snap but passes a ``/snap/`` path check. ``snapd``: since snapd
# 2.77 ``/usr/bin/snap`` links to ``/usr/lib/snapd/snapd``, where a snap resolves.
def _snap_confined(launcher: str) -> bool:
    """Whether ``launcher`` is the snap entry point or a wrapper that execs it."""
    resolved = Path(launcher).resolve()
    if resolved.name in {"snap", "snapd"} or resolved.is_relative_to("/snap"):
        return True
    # The head alone: a Chrome binary is hundreds of megabytes, and reading one
    # whole took 66 s on a CI runner (2026-11-19).
    try:
        with resolved.open("rb") as launcher_file:
            head = launcher_file.read(4096)
    except OSError:
        return False
    return b"snap run" in head or b"/snap/bin/" in head
