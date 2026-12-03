"""Unit tests for the reader-proxy provider."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from wesearch.fetch import FetchSession, PolicyParams, RequestParams, RetryParams
from wesearch.fetch.challenge import visible_chars
from wesearch.fetch.providers import reader_proxy
from wesearch.types.errors import (
    CloudflareChallengeError,
    FetchError,
    PuzzleChallengeError,
)


# Verbatim shape of the proxy's render of a Reddit thread on 2026-12-02.
_REDDIT_WALL = (
    b"Title: Reddit - Prove your humanity\n\n"
    b"URL Source: https://www.reddit.com/r/BudgetAudiophile/comments/1/x/\n\n"
    b"Warning: This page maybe requiring CAPTCHA, please make sure you are "
    b"authorized to access this page.\n\n"
    b"Markdown Content:\n"
    b"[![Image 1](blob:http://localhost/77f24a5f)](https://www.reddit.com/)\n\n"
    b"# Prove your humanity\n\n"
    b"We\xe2\x80\x99re committed to safety and security. But not for bots. "
    b"Complete the challenge below and let us know you\xe2\x80\x99re a real "
    b"person.\n\n"
    b'[Reddit, Inc. \xc2\xa9 "2026". All rights reserved.]'
    b"(https://www.redditinc.com/)\n"
)


class TestThirdPartyConsent:
    @pytest.fixture(autouse=True)
    def _no_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Clear the ambient key so consent reflects only the case under test.
        monkeypatch.delenv("JINA_AI_API_KEY", raising=False)

    def test_refuses_without_consent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("WESEARCH_ALLOW_THIRD_PARTY_RENDER", raising=False)
        with pytest.raises(FetchError) as raised:
            reader_proxy.fetch_reader_proxy("https://x.com/a", policy=PolicyParams())
        assert raised.value.url == "https://x.com/a"
        assert raised.value.status == 0
        assert raised.value.headers == {}
        assert raised.value.body == (
            b"Reader-proxy render requires third-party egress to "
            b"https://r.jina.ai/...; set JINA_AI_API_KEY or "
            b"WESEARCH_ALLOW_THIRD_PARTY_RENDER=1 to allow."
        )

    @pytest.mark.parametrize("value", ["1", "true", "YES", "on"])
    def test_allows_on_truthy(
        self,
        value: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("WESEARCH_ALLOW_THIRD_PARTY_RENDER", value)
        assert reader_proxy.third_party_render_allowed()

    @pytest.mark.parametrize("value", ["0", "false", "", "no"])
    def test_refuses_on_falsy(
        self,
        value: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("WESEARCH_ALLOW_THIRD_PARTY_RENDER", value)
        assert not reader_proxy.third_party_render_allowed()

    def test_api_key_implies_consent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A configured key is consent on its own -- no separate flag needed.
        monkeypatch.delenv("WESEARCH_ALLOW_THIRD_PARTY_RENDER", raising=False)
        monkeypatch.setenv("JINA_AI_API_KEY", "jina_secret")
        assert reader_proxy.third_party_render_allowed()


class TestFetch:
    @pytest.fixture(autouse=True)
    def _consent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("WESEARCH_ALLOW_THIRD_PARTY_RENDER", "1")

    def test_wraps_target_in_proxy_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("JINA_AI_API_KEY", raising=False)
        seen: dict[str, object] = {}

        def fake_fetch(
            url: str,
            *,
            request: RequestParams,
            session: FetchSession | None = None,
        ) -> bytes:
            del session
            seen["url"] = url
            seen["headers"] = request.content.headers
            return b"# rendered"

        with patch.object(reader_proxy, "fetch", fake_fetch):
            body = reader_proxy.fetch_reader_proxy(
                "https://x.com/user",
                policy=PolicyParams(),
            )
        assert body == b"# rendered"
        assert seen["url"] == "https://r.jina.ai/https://x.com/user"
        assert seen["headers"] == {}

    def test_injects_bearer_when_key_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("JINA_AI_API_KEY", "jina_secret")
        seen: dict[str, object] = {}

        def fake_fetch(
            url: str,
            *,
            request: RequestParams,
            session: FetchSession | None = None,
        ) -> bytes:
            del url, session
            seen["headers"] = request.content.headers
            return b"ok"

        with patch.object(reader_proxy, "fetch", fake_fetch):
            reader_proxy.fetch_reader_proxy("https://x.com/a", policy=PolicyParams())
        assert seen["headers"] == {"Authorization": "Bearer jina_secret"}

    @pytest.mark.parametrize(
        ("title", "walled"),
        [
            (b"Just a moment...", True),
            (b"Just a moment: a history", False),
            (b"Article \xff", False),
        ],
    )
    def test_a_rendered_cloudflare_wall_raises(
        self,
        title: bytes,
        walled: bool,
    ) -> None:
        # Verbatim shape of the proxy's render of Quora on 2026-10-30.
        body = (
            b"Title: " + title + b"\n\nURL Source: https://quora.com/\n\n"
            b"Markdown Content:\nVerify you are human."
        ).ljust(2001, b"x")

        def fake_fetch(
            url: str,
            *,
            request: RequestParams,
            session: FetchSession | None = None,
        ) -> bytes:
            del url, request, session
            return body

        with patch.object(reader_proxy, "fetch", fake_fetch):
            if not walled:
                assert (
                    reader_proxy.fetch_reader_proxy(
                        "https://quora.com/",
                        policy=PolicyParams(),
                    )
                    == body
                )
                return
            with pytest.raises(CloudflareChallengeError) as raised:
                reader_proxy.fetch_reader_proxy(
                    "https://quora.com/",
                    policy=PolicyParams(),
                )
        assert raised.value.url == "https://quora.com/"
        assert raised.value.status == 200
        assert raised.value.body == body[:2000]

    @pytest.mark.parametrize(
        ("extra", "walled"),
        [
            ("none", True),
            ("article", False),
            ("at-bound", True),
            ("past-bound", False),
            # Text quoting the proxy's own marker is still the content.
            ("article-quoting-marker", False),
        ],
    )
    def test_a_rendered_captcha_wall_raises(self, extra: str, walled: bool) -> None:
        shown = visible_chars(_REDDIT_WALL.partition(b"Markdown Content:")[2])
        article = b"\n\n" + b"An article paragraph. " * 100
        body = (
            _REDDIT_WALL
            + {
                "none": b"",
                "article": article,
                "at-bound": b"x" * (2_000 - shown),
                "past-bound": b"x" * (2_001 - shown),
                "article-quoting-marker": article + b"Markdown Content:",
            }[extra]
        )

        def fake_fetch(
            url: str,
            *,
            request: RequestParams,
            session: FetchSession | None = None,
        ) -> bytes:
            del url, request, session
            return body

        url = "https://www.reddit.com/r/BudgetAudiophile/comments/1/x/"
        with patch.object(reader_proxy, "fetch", fake_fetch):
            if not walled:
                assert (
                    reader_proxy.fetch_reader_proxy(url, policy=PolicyParams()) == body
                )
                return
            with pytest.raises(PuzzleChallengeError) as raised:
                reader_proxy.fetch_reader_proxy(url, policy=PolicyParams())
        assert raised.value.url == url
        assert raised.value.status == 200
        assert raised.value.body == body[:2000]

    @pytest.mark.parametrize("warning", [b"Warning:", b"warning:"])
    def test_soft_fail_sentinel_raises(self, warning: bytes) -> None:
        soft = b"A" * 200 + warning + b" Target URL returned error 404 while fetching"

        def fake_fetch(
            url: str,
            *,
            request: RequestParams,
            session: FetchSession | None = None,
        ) -> bytes:
            del url, request, session
            return soft

        with (
            patch.object(reader_proxy, "fetch", fake_fetch),
            pytest.raises(FetchError) as exc,
        ):
            reader_proxy.fetch_reader_proxy("https://x.com/a", policy=PolicyParams())
        assert exc.value.status == 502
        assert exc.value.url == "https://x.com/a"
        assert exc.value.headers == {}
        assert exc.value.body == soft[:200]

    def test_proxy_request_preserves_url_delimiters_and_policy(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("JINA_AI_API_KEY", raising=False)
        # The proxy is wesearch's own request: the caller's transport names how to
        # fetch its page, and the browser would wrap the proxy's Markdown.
        policy = PolicyParams(transport="zendriver", allow_private_hosts=True)
        session = FetchSession()
        seen: list[object] = []

        def fake_fetch(
            url: str,
            *,
            request: RequestParams,
            session: FetchSession | None = None,
        ) -> bytes:
            seen.extend((url, request, session))
            return b"ok"

        with patch.object(reader_proxy, "fetch", fake_fetch):
            assert (
                reader_proxy.fetch_reader_proxy(
                    "https://x.com/a?q=1&x=2",
                    policy=policy,
                    session=session,
                )
                == b"ok"
            )
        assert seen[0] == "https://r.jina.ai/https://x.com/a%3Fq%3D1%26x%3D2"
        assert isinstance(seen[1], RequestParams)
        assert seen[1].policy == policy.unpinned()
        assert seen[1].retry == RetryParams(timeout_sec=30)
        assert seen[2] is session

    @pytest.mark.parametrize(
        "url",
        ["http://10.0.0.5/admin", "http://127.0.0.1:8000/", "http://[fc00::1]/"],
    )
    def test_a_private_url_never_reaches_the_proxy(self, url: str) -> None:
        """The proxy cannot reach a private host; sending one only discloses it."""
        proxied: list[str] = []

        def fake_fetch(
            url: str,
            *,
            request: RequestParams,
            session: FetchSession | None = None,
        ) -> bytes:
            del request, session
            proxied.append(url)
            return b"ok"

        with (
            patch.object(reader_proxy, "fetch", fake_fetch),
            pytest.raises(ValueError, match="non-public address"),
        ):
            reader_proxy.fetch_reader_proxy(
                url,
                policy=PolicyParams(allow_private_hosts=True),
            )
        assert proxied == []

    @pytest.mark.parametrize("value", [" TRUE ", "YeS", "ON"])
    def test_consent_strips_and_casefolds(
        self,
        value: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("WESEARCH_ALLOW_THIRD_PARTY_RENDER", value)
        assert reader_proxy.third_party_render_allowed() is True


if __name__ == "__main__":
    from wesearch.lib.testing.runner import test_main

    test_main(__file__)
