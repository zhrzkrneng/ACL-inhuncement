"""The downloader retries a rate limit and nothing else."""

from __future__ import annotations

import pytest

from scripts.download_bhm import is_rate_limited, with_backoff


class Fake(Exception):
    def __init__(self, status: int | None) -> None:
        super().__init__(f"HTTP {status}")
        if status is not None:
            self.response = type("R", (), {"status_code": status})()


def flaky(failures: list[Exception], result: str = "done"):
    calls = {"n": 0}

    def call() -> str:
        calls["n"] += 1
        if failures:
            raise failures.pop(0)
        return result

    return call, calls


def test_only_429_counts_as_rate_limited():
    assert is_rate_limited(Fake(429))
    assert not is_rate_limited(Fake(404))
    assert not is_rate_limited(Fake(500))
    assert not is_rate_limited(Fake(None))


def test_a_429_is_waited_out_and_retried():
    waits: list[float] = []
    call, calls = flaky([Fake(429), Fake(429)])
    assert with_backoff(call, pause=10, sleep=waits.append) == "done"
    assert calls["n"] == 3
    assert waits == [10, 20]


def test_the_wait_never_exceeds_the_cap():
    waits: list[float] = []
    call, _ = flaky([Fake(429)] * 5)
    with_backoff(call, attempts=6, pause=100, cap=250, sleep=waits.append)
    assert waits == [100, 200, 250, 250, 250]


def test_any_other_failure_is_raised_immediately():
    waits: list[float] = []
    call, calls = flaky([Fake(404)])
    with pytest.raises(Fake):
        with_backoff(call, sleep=waits.append)
    assert calls["n"] == 1 and waits == []


def test_giving_up_raises_the_last_rate_limit():
    call, calls = flaky([Fake(429)] * 10)
    with pytest.raises(Fake):
        with_backoff(call, attempts=3, sleep=lambda _: None)
    assert calls["n"] == 3
