"""Chrome request headers: User-Agent, client hints, and Google-only headers.

- :func:`chrome_identity_headers` / :func:`chrome_navigation_headers` -- the
  User-Agent and basic client hints, alone or in a full request header set.
- :func:`chrome_client_hints` -- the extended client hints (``sec-ch-ua-arch``
  etc.) Chrome sends only to an origin that requested them via ``Accept-CH``.
- :func:`chrome_headers_for_google` -- the ``x-browser-*`` + ``x-client-data``
  headers Chrome sends ONLY to Google-owned hosts; never send them elsewhere.

Every function takes the Chrome major version as an argument.

References:
    https://github.com/dsekz/chrome-x-browser-validation-header
        Reverse engineering of Chrome's ``x-browser-validation`` header.

"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Final, Literal

import base64
import hashlib
import sys


__all__ = [
    "STABLE_CHROME_MAJOR",
    "ChromePlatform",
    "chrome_brands",
    "chrome_client_hints",
    "chrome_headers_for_google",
    "chrome_headers_for_host",
    "chrome_identity_headers",
    "chrome_navigation_headers",
    "chrome_user_agent",
    "host_platform",
    "is_google_property",
]

type ChromePlatform = Literal["Windows", "Linux", "macOS"]

# The Chrome a transport with no browser of its own presents. Stable as of
# 2026-12-02 (chromiumdash.appspot.com); bump by hand when convenient -- a version
# a few weeks old is ordinary traffic, one not yet released is not.
STABLE_CHROME_MAJOR: Final = 158


_UA_OS: Final[dict[ChromePlatform, str]] = {
    "Windows": "Windows NT 10.0; Win64; x64",
    "Linux": "X11; Linux x86_64",
    "macOS": "Macintosh; Intel Mac OS X 10_15_7",
}


def host_platform(host: str = sys.platform) -> ChromePlatform:
    """Return the OS a desktop Chrome on ``host`` presents.

    Args:
      host: The machine's ``sys.platform``.

    Returns:
      platform: ``"macOS"``, ``"Windows"``, or ``"Linux"`` for any other host.

    """
    platforms: dict[str, ChromePlatform] = {"darwin": "macOS", "win32": "Windows"}
    return platforms.get(host, "Linux")


def chrome_brands(major: int, *, full_version: str = "") -> str:
    """Return Chrome's ``sec-ch-ua`` brand list for ``major``.

    Mirrors Chromium's ``GenerateBrandVersionList``, which derives the GREASE
    brand and list order from the major version alone.

    Args:
      major: Chrome major version.
      full_version: Full version for ``sec-ch-ua-full-version-list``; empty
        gives the ``sec-ch-ua`` form, which carries majors only.

    Returns:
      brands: The header value, e.g. ``"Chromium";v="146", ...``.

    """
    chars = " (:-./);=?_"
    grease = f"Not{chars[major % 11]}A{chars[(major + 1) % 11]}Brand"
    grease_version = ("8", "99", "24")[major % 3] + (".0.0.0" if full_version else "")
    version = full_version or str(major)
    named = (
        f'"{grease}";v="{grease_version}"',
        f'"Chromium";v="{version}"',
        f'"Google Chrome";v="{version}"',
    )
    order = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (2, 0, 1), (1, 2, 0), (2, 1, 0))[
        major % 6
    ]
    return ", ".join(named[index] for index in order)


def chrome_identity_headers(*, major: int, platform: ChromePlatform) -> dict[str, str]:
    """Return the basic client hints and User-Agent, cased as Chrome sends them.

    Args:
      major: Chrome major version.
      platform: The impersonated OS.

    Returns:
      headers: ``sec-ch-ua``, ``-mobile``, ``-platform``, and ``User-Agent``.

    """
    return {
        "sec-ch-ua": chrome_brands(major),
        "sec-ch-ua-mobile": "?0",
        "sec-ch-ua-platform": f'"{platform}"',
        "User-Agent": chrome_user_agent(major, platform),
    }


def chrome_user_agent(major: int, platform: str) -> str:
    """Return the User-Agent string a Chrome of this major/platform presents.

    Args:
      major: Chrome major version number.
      platform: OS platform (Windows/Linux/macOS).

    Returns:
      user_agent: The reduced User-Agent, e.g. ``... Chrome/146.0.0.0 ...``.

    Raises:
      ValueError: If ``platform`` is not a :data:`ChromePlatform`.

    """
    if platform not in _UA_OS:
        raise ValueError(f"Unsupported platform {platform!r}.")
    return (
        f"Mozilla/5.0 ({_UA_OS[platform]}) AppleWebKit/537.36 "
        f"(KHTML, like Gecko) Chrome/{major}.0.0.0 Safari/537.36"
    )


def chrome_navigation_headers(
    *,
    major: int,
    platform: ChromePlatform,
    method: str = "GET",
    content_type: str = "",
    origin: str = "",
    http2: bool = False,
) -> dict[str, str]:
    """Return the full Chrome header set for a request, in exact wire order.

    Covers the basic client hints, User-Agent, Accept, Sec-Fetch-*, Priority,
    and Accept-Encoding/Language, for a client with no impersonation of its own.

    Args:
      major: Chrome major version.
      platform: The impersonated OS (selects UA + ``sec-ch-ua-platform``).
      method: HTTP method; GET/HEAD get the navigation shape, others the
        fetch/XHR shape (``Accept: */*``, ``Origin``, cross-site Sec-Fetch).
      content_type: Request body content type, added for a non-GET/HEAD.
      origin: The request origin (``scheme://host``) for a non-GET/HEAD.
      http2: Whether the request rides HTTP/2; adds ``Priority``, which Chrome
        omits on HTTP/1.1.

    Returns:
      headers: The ordered Chrome header map.

    """
    headers = chrome_identity_headers(major=major, platform=platform)
    user_agent = headers.pop("User-Agent")
    if method in ("GET", "HEAD"):
        headers["Upgrade-Insecure-Requests"] = "1"
        headers["User-Agent"] = user_agent
        headers["Accept"] = (
            "text/html,application/xhtml+xml,application/xml;q=0.9,"
            "image/avif,image/webp,image/apng,*/*;q=0.8,"
            "application/signed-exchange;v=b3;q=0.7"
        )
        headers["Sec-Fetch-Site"] = "none"
        headers["Sec-Fetch-Mode"] = "navigate"
        headers["Sec-Fetch-User"] = "?1"
        headers["Sec-Fetch-Dest"] = "document"
    else:
        headers["User-Agent"] = user_agent
        headers["Accept"] = "*/*"
        if content_type:
            headers["Content-Type"] = content_type
        if origin:
            headers["Origin"] = origin
        headers["Sec-Fetch-Site"] = "cross-site"
        headers["Sec-Fetch-Mode"] = "cors"
        headers["Sec-Fetch-Dest"] = "empty"
    headers["Accept-Encoding"] = "gzip, deflate, br, zstd"
    headers["Accept-Language"] = "en-US,en;q=0.9"
    if http2:
        headers["Priority"] = "u=0, i"
    return headers


def chrome_client_hints(
    *,
    major: int,
    platform: ChromePlatform = "Linux",
    full_version: str = "",
) -> dict[str, str]:
    """Return the extended UA client-hint headers an origin opts into.

    The basic hints come from :func:`chrome_identity_headers`.

    Args:
      major: Chrome major version; must match the impersonated UA.
      platform: The impersonated OS; must be one Chrome reports.
      full_version: Full Chrome version (e.g. ``"146.0.7379.0"``) for
        ``sec-ch-ua-full-version-list``; defaults to ``"<major>.0.0.0"``.

    Returns:
      headers: The extended client-hint header map, in Chrome's wire order.

    Raises:
      ValueError: If ``platform`` is not a :data:`ChromePlatform`.

    """
    if platform not in _UA_OS:
        raise ValueError(f"Unsupported platform {platform!r}.")
    full_list = chrome_brands(major, full_version=full_version or f"{major}.0.0.0")
    # Key order is Chrome's wire order; do not sort.
    return {
        "sec-ch-ua-arch": '"x86"',
        "sec-ch-ua-platform-version": '""',
        "sec-ch-ua-model": '""',
        "sec-ch-ua-bitness": '"64"',
        "sec-ch-ua-wow64": "?0",
        "sec-ch-ua-full-version-list": full_list,
    }


def is_google_property(host: str) -> bool:
    """Whether a real Chrome sends its ``x-browser-*`` integrity headers to ``host``.

    Matches ``host`` by suffix against the Google domains this library fetches.

    Args:
      host: The bare DNS hostname of the request target.

    Returns:
      is_google: True when ``host`` is a Google-owned property.

    """
    host = host.rstrip(".").casefold()
    return any(
        host == suffix or host.endswith(f".{suffix}")
        # Not exhaustive: only the Google properties this library fetches.
        for suffix in (
            "google.com",
            "gstatic.com",
            "googleapis.com",
            "googleusercontent.com",
        )
    )


def chrome_headers_for_google(
    *,
    major: int,
    platform: ChromePlatform,
    x_client_data: str = "CInbygE=",
) -> dict[str, str]:
    """Return the Google-ONLY Chrome headers (``x-browser-*`` + ``x-client-data``).

    Send only to a host for which :func:`is_google_property` is true.

    Args:
      major: Chrome major version; must match the impersonated UA.
      platform: The impersonated OS; selects the validation API key + UA.
      x_client_data: The opaque ``x-client-data`` install token; the default
        is a low-entropy value shared across many real installs.

    Returns:
      headers: The Google-only header map.

    """
    return {
        "x-browser-channel": "stable",
        "x-browser-year": str(datetime.now(UTC).year),
        "x-browser-validation": _validation(
            chrome_user_agent(major, platform),
            platform,
        ),
        "x-client-data": x_client_data,
    }


def chrome_headers_for_host(
    host: str | None,
    *,
    major: int,
    platform: ChromePlatform,
) -> dict[str, str]:
    """Return the Google-only headers Chrome sends to ``host``; empty off Google.

    Args:
      host: Bare hostname of the request, as ``urlparse`` gives it.
      major: Chrome major version; must match the impersonated UA.
      platform: The impersonated OS.

    Returns:
      headers: :func:`chrome_headers_for_google` on a Google property, else ``{}``.

    """
    if host is not None and is_google_property(host):
        return chrome_headers_for_google(major=major, platform=platform)
    return {}


def _validation(user_agent: str, platform: ChromePlatform) -> str:
    """Compute ``x-browser-validation``: ``base64(sha1(api_key + UA))``."""
    # Per-platform Google API keys hard-coded in Chrome (see the module References).
    api_key = {
        "Windows": "AIzaSyA2KlwBX3mkFo30om9LUFYQhpqLoa_BNhE",
        "Linux": "AIzaSyBqJZh-7pA44blAaAkH6490hUFOwX0KCYM",
        "macOS": "AIzaSyDr2UxVnv_U85AbhhY8XSHSIavUW0DC-sY",
    }[platform]
    data = (api_key + user_agent).encode()
    return base64.b64encode(hashlib.sha1(data).digest()).decode()  # noqa: S324 -- Chrome compatibility requires this exact SHA-1 validation formula.
