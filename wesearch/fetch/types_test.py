"""Tests for the connections a fetch session owns."""

from __future__ import annotations

from unittest.mock import Mock

import asyncio

import pytest

from wesearch.fetch.types import FetchSession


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


def test_close_forgets_browsers_that_fail_to_shut() -> None:
    shutdown = Mock(side_effect=OSError("browser"))
    session = FetchSession(browsers=Mock(shutdown=shutdown))
    with pytest.raises(OSError, match="browser"):
        session.close()
    assert session.browsers is None
    session.close()
    shutdown.assert_called_once_with()


if __name__ == "__main__":
    from wesearch.lib.testing.runner import test_main

    test_main(__file__)
