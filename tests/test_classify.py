"""Batching, caching and retry behaviour of the classifier, using a fake LLM."""
import pytest

from src.classify import FatalLLMError, batched, classify_reviews, load_cache
from tests.conftest import FakeLLM


class HTTPError(Exception):
    def __init__(self, code: int):
        super().__init__(f"HTTP {code}")
        self.code = code


def test_batched_sizes():
    assert [len(b) for b in batched(list(range(45)), 20)] == [20, 20, 5]
    assert list(batched([], 20)) == []
    with pytest.raises(ValueError):
        list(batched([1], 0))


def test_classifies_in_batches_and_caches(reviews, tmp_path):
    cache = tmp_path / "c.jsonl"
    llm = FakeLLM()
    out = classify_reviews(reviews, llm, cache_path=cache, batch_size=20)
    assert llm.calls == 3                      # 45 reviews / 20 per batch
    assert len(out) == 45
    assert len(load_cache(cache)) == 45


def test_rerun_uses_cache_without_api_calls(reviews, tmp_path):
    cache = tmp_path / "c.jsonl"
    classify_reviews(reviews, FakeLLM(), cache_path=cache)
    llm = FakeLLM()
    classify_reviews(reviews, llm, cache_path=cache)
    assert llm.calls == 0


def test_only_new_reviews_are_sent(reviews, tmp_path):
    cache = tmp_path / "c.jsonl"
    classify_reviews(reviews.head(20), FakeLLM(), cache_path=cache, batch_size=20)
    llm = FakeLLM()
    out = classify_reviews(reviews, llm, cache_path=cache, batch_size=20)
    assert llm.calls == 2 and len(out) == 45   # 25 new reviews -> 2 batches


def test_transient_errors_are_retried(reviews, tmp_path):
    llm = FakeLLM(fail_times=2, fail_exc=HTTPError(429))
    out = classify_reviews(reviews.head(10), llm, cache_path=tmp_path / "c.jsonl")
    assert len(out) == 10 and llm.calls == 3


def test_invalid_model_output_is_retried(reviews, tmp_path):
    llm = FakeLLM(bad_json_times=1)
    out = classify_reviews(reviews.head(10), llm, cache_path=tmp_path / "c.jsonl")
    assert len(out) == 10 and llm.calls == 2


def test_permanent_error_stops_the_run(reviews, tmp_path):
    llm = FakeLLM(fail_times=99, fail_exc=HTTPError(404))
    with pytest.raises(FatalLLMError):
        classify_reviews(reviews, llm, cache_path=tmp_path / "c.jsonl")
    assert llm.calls == 1                      # no pointless retries on a 404


def test_corrupt_cache_line_is_skipped(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"review_id": "a", "category": "bug"}\nnot json\n', encoding="utf-8")
    assert list(load_cache(p)) == ["a"]


def _daily_quota_error() -> HTTPError:
    exc = HTTPError(429)
    exc.args = ("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier",)
    return exc


def test_daily_quota_stops_without_failing_the_run(reviews, tmp_path):
    llm = FakeLLM(fail_times=99, fail_exc=_daily_quota_error())
    out = classify_reviews(reviews, llm, cache_path=tmp_path / "c.jsonl")
    assert llm.calls == 1          # not retried, and no further batches are tried
    assert len(out) == 0


def test_daily_quota_keeps_batches_done_before_it(reviews, tmp_path):
    class QuotaAfterFirstBatch(FakeLLM):
        def generate_json(self, prompt, response_schema=None):
            if self.calls >= 1:
                self.calls += 1
                raise _daily_quota_error()
            return super().generate_json(prompt, response_schema)

    cache = tmp_path / "c.jsonl"
    llm = QuotaAfterFirstBatch()
    out = classify_reviews(reviews, llm, cache_path=cache, batch_size=20)
    assert len(out) == 20 and len(load_cache(cache)) == 20
    assert llm.calls == 2
    # Next run continues with the rest.
    rest = FakeLLM()
    assert len(classify_reviews(reviews, rest, cache_path=cache, batch_size=20)) == 45
    assert rest.calls == 2


def test_connection_reset_is_retried(reviews, tmp_path):
    llm = FakeLLM(fail_times=1, fail_exc=ConnectionResetError(104, "Connection reset by peer"))
    out = classify_reviews(reviews.head(10), llm, cache_path=tmp_path / "c.jsonl")
    assert len(out) == 10 and llm.calls == 2
