"""Shared fixtures: a tiny review DataFrame and a fake LLM client (no network)."""
from __future__ import annotations

import json

import pandas as pd
import pytest


class FakeLLM:
    """Stands in for GeminiClient. Returns valid labels for every review in the prompt.

    `fail_times` makes the first N calls raise, to exercise the retry logic.
    `bad_json_times` makes the first N calls return invalid output.
    """

    def __init__(self, fail_times: int = 0, bad_json_times: int = 0, fail_exc: Exception | None = None):
        self.calls = 0
        self.fail_times = fail_times
        self.bad_json_times = bad_json_times
        self.fail_exc = fail_exc or ConnectionError("network down")

    def generate_json(self, prompt: str, response_schema: object | None = None) -> str:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.fail_exc
        if self.calls <= self.fail_times + self.bad_json_times:
            return "not json"
        items = json.loads(prompt[prompt.index("["):])
        return json.dumps([
            {"review_id": i["review_id"], "category": "bug" if i["rating"] <= 2 else "praise",
             "topics": ["crashes"] if i["rating"] <= 2 else [], "sentiment": "negative" if i["rating"] <= 2 else "positive",
             "severity": "high" if i["rating"] <= 2 else None, "summary_en": "Summary."}
            for i in items
        ])

    def generate_text(self, prompt: str) -> str:
        self.calls += 1
        return "### Dev team\n- Fix crashes."


@pytest.fixture
def reviews() -> pd.DataFrame:
    n = 45
    return pd.DataFrame({
        "app_id": ["com.test.game"] * n,
        "app_name": ["Test Game"] * n,
        "review_id": [f"r{i}" for i in range(n)],
        "text": [f"review text {i}" for i in range(n)],
        "rating": [1 if i % 3 == 0 else 5 for i in range(n)],
        "date": pd.date_range("2026-11-01", periods=n, freq="6h"),
        "language": ["tr" if i % 2 else "en" for i in range(n)],
        "app_version": ["1.0"] * n,
        "thumbs_up": [0] * n,
    })


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Make the retry backoff instant so retry tests run fast."""
    from tenacity import wait_none

    import src.classify

    monkeypatch.setattr(src.classify, "RETRY_WAIT", wait_none())
