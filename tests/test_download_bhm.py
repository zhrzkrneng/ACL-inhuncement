"""The downloader retries a rate limit and nothing else."""

from __future__ import annotations

import os
import sys
import types

import pytest

from scripts import download_bhm
from scripts.download_bhm import is_rate_limited, retry_after, with_backoff


class Fake(Exception):
    def __init__(self, status: int | None) -> None:
        super().__init__(f"HTTP {status}")
        if status is not None:
            self.response = type("R", (), {"status_code": status})()


def fake_hub(monkeypatch, snapshot):
    """Stand in for huggingface_hub, which CI does not install."""
    module = types.ModuleType("huggingface_hub")
    module.snapshot_download = snapshot
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)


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


def test_the_wait_comes_from_the_hubs_own_header():
    error = Fake(429)
    error.response.headers = {"RateLimit": '"api";r=0;t=123'}
    assert retry_after(error, default=30) == 124


def test_without_a_header_the_default_is_used_and_capped():
    assert retry_after(Fake(429), default=30) == 30
    error = Fake(429)
    error.response.headers = {"RateLimit": '"api";r=0;t=9000'}
    assert retry_after(error, default=30, cap=300) == 300


def test_download_avoids_the_per_file_api_token_and_limits_workers(
    monkeypatch, tmp_path
):
    seen: dict = {}
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    fake_hub(monkeypatch, lambda **kw: seen.update(kw))
    download_bhm.download(tmp_path, workers=3)
    assert seen["max_workers"] == 3
    assert seen["local_dir"] == tmp_path
    assert os.environ["HF_HUB_DISABLE_XET"] == "1"


def test_a_choice_made_by_the_caller_about_xet_is_kept(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "0")
    fake_hub(monkeypatch, lambda **kw: None)
    download_bhm.download(tmp_path)
    assert os.environ["HF_HUB_DISABLE_XET"] == "0"
