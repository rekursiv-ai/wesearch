"""Render a page through r.jina.ai, which returns it as Markdown.

For pages that render only in a browser the local one cannot use. The proxy
sees the URL, so it is off unless ``JINA_AI_API_KEY`` or
``WESEARCH_ALLOW_THIRD_PARTY_RENDER`` is set.
"""

from __future__ import annotations

from urllib.parse import quote

import os
import re

from wesearch.fetch import (
    ContentParams,
    FetchSession,
    PolicyParams,
    RequestParams,
    fetch,
)
from wesearch.fetch.challenge import is_wall_title, visible_chars
from wesearch.fetch.common import pinned_host
from wesearch.types.errors import (
    CloudflareChallengeError,
    FetchError,
    PuzzleChallengeError,
)


__all__ = ["fetch_reader_proxy", "third_party_render_allowed"]


def third_party_render_allowed() -> bool:
    """Return whether ``JINA_AI_API_KEY`` or ``WESEARCH_ALLOW_THIRD_PARTY_RENDER`` is set.

    Returns:
      allowed: True when the key is set, or the variable is 1, true, yes, or on.

    """
    if os.environ.get("JINA_AI_API_KEY", "").strip():
        return True
    value = os.environ.get("WESEARCH_ALLOW_THIRD_PARTY_RENDER")
    return value is not None and value.strip().lower() in ("1", "true", "yes", "on")


def fetch_reader_proxy(
    url: str,
    *,
    policy: PolicyParams,
    session: FetchSession | None = None,
    max_wall_text_chars: int = 2_000,
) -> bytes:
    """Render ``url`` through the reader proxy; return its markdown bytes.

    Args:
      url: The target URL to render.
      policy: How to fetch the proxy.
      session: Connections to reuse; ``None`` uses the process's shared session.
      max_wall_text_chars: Most visible characters a page the proxy flags as a
        CAPTCHA may carry and still be the wall rather than the content.

    Returns:
      markdown: The proxy's extracted-markdown response bytes.

    Raises:
      FetchError: When third-party rendering is not permitted, or when the
        proxy signals a soft failure (a ``Warning:`` sentinel in a 200 body).
      ValueError: When ``url``'s host is not public, whatever ``policy`` allows.

    """
    # Not ``policy.allow_private_hosts``: that permits a local fetch, but the proxy
    # cannot reach a private host, so sending one would only disclose it.
    pinned_host(url, allow_private_hosts=False)
    if not third_party_render_allowed():
        raise FetchError(
            url,
            0,
            {},
            (
                b"Reader-proxy render requires third-party egress to "
                b"https://r.jina.ai/...; set JINA_AI_API_KEY or "
                b"WESEARCH_ALLOW_THIRD_PARTY_RENDER=1 to allow."
            ),
        )
    proxy_url = f"https://r.jina.ai/{quote(url, safe=':/')}"  # pragma: no mutate[diagnostic-text] -- Letters are never escaped, so a padded safe set quotes alike.
    key = os.environ.get("JINA_AI_API_KEY") or ""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    body = fetch(
        proxy_url,
        request=RequestParams(
            content=ContentParams(headers=headers),
            # The proxy is another URL than the caller's page.
            policy=policy.unpinned(),
        ),
        session=session,
    )
    # The proxy reports its own failure inside a 200 body.
    if re.search(rb"[Ww]arning:\s*Target URL returned error \d{3}", body):
        raise FetchError(url, 502, {}, body[:200])
    # And renders a wall the target served it as if it were the page (Quora).
    title = re.match(rb"\s*Title:\s*(.*)", body)
    if title is not None and is_wall_title(title[1].decode(errors="replace")):
        raise CloudflareChallengeError(url=url, status=200, body=body[:2000])
    # Any other wall (Reddit's "Prove your humanity") it flags only with a warning,
    # which it also puts on a page that merely embeds a CAPTCHA widget.
    if (
        re.search(rb"Warning:\s*This page maybe requiring CAPTCHA", body)
        and visible_chars(body.partition(b"Markdown Content:")[2])
        <= max_wall_text_chars
    ):
        raise PuzzleChallengeError(url=url, status=200, body=body[:2000])
    return body
