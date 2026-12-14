"""Tests for the connections a fetch session owns."""

from __future__ import annotations

from typing import cast
from unittest.mock import Mock

import asyncio

import pytest

from wesearch.fetch.types import BrowserBackend, FetchSession


class _Browsers:
    def __init__(self) -> None:
        self.shutdowns = 0
        self.under_a_loop: list[bool] = []

    def shutdown(self) -> None:
        self.shutdowns += 1
        self.under_a_loop.append(_loop_running())


def _loop_running() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def test_a_session_used_with_with_closes_on_exit() -> None:
    browsers = _Browsers()
    with FetchSession(browsers=browsers) as session:
        assert browsers.shutdowns == 0
    assert browsers.shutdowns == 1
    assert session.browsers is None


@pytest.mark.asyncio
async def test_a_session_used_with_async_with_closes_off_the_running_loop() -> None:
    browsers = _Browsers()
    async with FetchSession(browsers=browsers) as session:
        assert browsers.shutdowns == 0
    assert browsers.under_a_loop == [False]
    assert session.browsers is None


def test_close_shuts_the_browsers_once() -> None:
    browsers = _Browsers()
    session = FetchSession(browsers=browsers)

    session.close()
    session.close()

    assert browsers.shutdowns == 1
    assert session.browsers is None


def test_isolated_is_the_default_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WESEARCH_BROWSER_BACKEND", raising=False)
    monkeypatch.delenv("WESEARCH_BROWSER_PROFILE", raising=False)
    session = FetchSession()
    assert session.browser_backend == "isolated"
    assert session.browser_profile == ""


def test_the_configured_backend_is_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WESEARCH_BROWSER_BACKEND", "extension")
    monkeypatch.setenv("WESEARCH_BROWSER_PROFILE", "a1b2")
    session = FetchSession()
    assert session.browser_backend == "extension"
    assert session.browser_profile == "a1b2"


def test_an_explicit_backend_overrides_the_configured_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WESEARCH_BROWSER_BACKEND", "extension")
    monkeypatch.setenv("WESEARCH_BROWSER_PROFILE", "a1b2")
    session = FetchSession(browser_backend="isolated", browser_profile="")
    assert session.browser_backend == "isolated"
    assert session.browser_profile == ""


@pytest.mark.parametrize(("backend", "profile"), [("chrome", ""), ("isolated", "a1b2")])
def test_an_invalid_backend_choice_is_refused(backend: str, profile: str) -> None:
    with pytest.raises(ValueError, match="browser"):
        FetchSession(
            browser_backend=cast(BrowserBackend, backend),
            browser_profile=profile,
        )


def test_a_misconfigured_backend_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WESEARCH_BROWSER_BACKEND", "Extension ")
    with pytest.raises(ValueError, match="WESEARCH_BROWSER_BACKEND"):
        FetchSession()


def test_close_shuts_the_extension_connection_once() -> None:
    extension = _Browsers()
    session = FetchSession(extension=extension)
    session.close()
    session.close()
    assert extension.shutdowns == 1
    assert session.extension is None


def test_close_forgets_browsers_that_fail_to_shut() -> None:
    shutdown = Mock(side_effect=OSError("browser"))
    session = FetchSession(browsers=Mock(shutdown=shutdown))
    with pytest.raises(OSError, match="browser"):
        session.close()
    assert session.browsers is None
    session.close()
    shutdown.assert_called_once_with()


def test_browser_selections_share_lifetime_but_not_connections() -> None:
    base = FetchSession(browser_backend="extension", browser_profile="work")
    assert base.select_browser() is base
    assert base.select_browser(backend="extension") is base
    personal = base.select_browser(profile="personal")
    isolated = base.select_browser(backend="isolated")
    assert isolated.browser_profile == ""
    assert personal is base.select_browser(backend="extension", profile="personal")
    assert personal is not base
    assert personal.gate is base.gate
    with pytest.raises(ValueError, match="only for the extension"):
        base.select_browser(backend="isolated", profile="work")
    extension = _Browsers()
    personal.extension = extension
    base.close()
    assert extension.shutdowns == 1
    assert base.select_browser(profile="personal") is not personal


if __name__ == "__main__":
    from wesearch.lib.testing.runner import test_main

    test_main(__file__)
