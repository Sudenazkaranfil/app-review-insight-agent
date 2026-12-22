"""Classify reviews with an LLM in batches, with retries and a JSONL cache.

Usage:
    python -m src.classify                # classify everything not yet in the cache
    python -m src.classify --limit 40     # only the first 40 unclassified reviews (quick test)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

import pandas as pd
from pydantic import ValidationError
from tenacity import (
    before_sleep_log, retry, retry_if_exception, stop_after_attempt, wait_exponential,
)

from src.config import CLASSIFIED_JSONL, PROMPTS_DIR, RAW_REVIEWS_CSV, setup_logging
from src.llm import GeminiClient, LLMClient
from src.schemas import ReviewLabel, parse_batch_response

logger = logging.getLogger(__name__)

BATCH_SIZE = 120  # free tier counts requests, not tokens: big batches stretch the daily quota
MAX_CHARS = 1000  # long reviews are truncated to keep prompts small


def batched(items: list, size: int) -> Iterator[list]:
    """Yield consecutive chunks of `size` items (the last one may be shorter)."""
    if size < 1:
        raise ValueError("batch size must be >= 1")
    for i in range(0, len(items), size):
        yield items[i:i + size]


def load_cache(path: Path = CLASSIFIED_JSONL) -> dict[str, dict]:
    """Read already-classified reviews from the JSONL cache, keyed by review_id."""
    cache: dict[str, dict] = {}
    if not path.exists():
        return cache
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Skipping corrupt cache line")
                continue
            cache[rec["review_id"]] = rec
    return cache


def append_cache(labels: list[ReviewLabel], model: str, path: Path = CLASSIFIED_JSONL) -> None:
    """Append labels to the cache right away, so a crash never loses finished batches."""
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(path, "a", encoding="utf-8") as f:
        for label in labels:
            rec = label.model_dump(mode="json") | {"model": model, "classified_at": now}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_prompt(batch: pd.DataFrame, template: str) -> str:
    """Fill the prompt template with the batch's reviews as compact JSON."""
    items = [
        {"review_id": r.review_id, "rating": int(r.rating), "language": r.language,
         "text": str(r.text)[:MAX_CHARS]}
        for r in batch.itertuples()
    ]
    return template.replace("{reviews_json}", json.dumps(items, ensure_ascii=False, indent=1))


RETRYABLE_STATUS = {429, 500, 502, 503, 504}
RETRY_WAIT = wait_exponential(multiplier=2, min=4, max=60)  # 4s, 8s, 16s, ... capped at 60s
# Unattended runs (CI) can afford to wait out longer demand spikes: set LLM_RETRY_ATTEMPTS=8.
RETRY_ATTEMPTS = int(os.getenv("LLM_RETRY_ATTEMPTS", "5"))


class FatalLLMError(RuntimeError):
    """An error that retrying will not fix (bad model name, invalid key, ...): stop the run."""


class DailyQuotaExceeded(FatalLLMError):
    """The API's requests-per-day limit is used up: stop classifying, keep what is done."""


def is_daily_quota(exc: BaseException) -> bool:
    return "PerDay" in str(exc) or "per day" in str(exc)


def is_retryable(exc: BaseException) -> bool:
    """Retry rate limits, server errors and malformed model output; not permanent 4xx errors."""
    if isinstance(exc, (ValidationError, json.JSONDecodeError)):
        return True
    if is_daily_quota(exc):
        return False  # daily quota: waiting seconds won't help, resume tomorrow (cache keeps progress)
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code in RETRYABLE_STATUS
    # Network-level failures (connection reset, read timeout, ...) from the stdlib or httpx.
    if isinstance(exc, (OSError, TimeoutError)):
        return True
    module = type(exc).__module__.split(".")[0]
    return module.startswith(("httpx", "httpcore"))  # also matches vendored names like httpx2


def classify_batch(client: LLMClient, batch: pd.DataFrame, template: str) -> list[ReviewLabel]:
    """Classify one batch, retrying with exponential backoff on API or validation errors."""
    prompt = build_prompt(batch, template)
    ids = batch["review_id"].tolist()

    @retry(
        retry=retry_if_exception(is_retryable),
        stop=stop_after_attempt(RETRY_ATTEMPTS),
        wait=RETRY_WAIT,
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _call() -> list[ReviewLabel]:
        text = client.generate_json(prompt, response_schema=list[ReviewLabel])
        return parse_batch_response(text, ids)

    try:
        return _call()
    except Exception as exc:
        if is_daily_quota(exc):
            raise DailyQuotaExceeded(str(exc)) from exc
        if not is_retryable(exc):
            raise FatalLLMError(str(exc)) from exc
        raise


def classify_reviews(
    df: pd.DataFrame,
    client: LLMClient,
    cache_path: Path = CLASSIFIED_JSONL,
    batch_size: int = BATCH_SIZE,
    limit: int | None = None,
    model_name: str = "unknown",
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Classify every review in `df` that is not cached yet; return labels for all of `df`.

    `progress(done_batches, total_batches)` is called after each batch (used by the UI).
    """
    template = (PROMPTS_DIR / "classify.txt").read_text(encoding="utf-8")
    cache = load_cache(cache_path)
    todo = df[~df["review_id"].isin(cache.keys())]
    if limit is not None:
        todo = todo.head(limit)
    batches = list(batched(list(range(len(todo))), batch_size))
    logger.info("%d reviews cached, %d to classify in %d batches",
                len(df) - len(df[~df["review_id"].isin(cache.keys())]), len(todo), len(batches))

    for i, idx in enumerate(batches, start=1):
        batch = todo.iloc[idx]
        try:
            labels = classify_batch(client, batch, template)
        except DailyQuotaExceeded:
            # Not a bug: the free tier allows a fixed number of requests per day. Keep what is
            # classified so far; the remaining reviews stay uncached and are picked up next run.
            logger.warning("Daily API quota reached at batch %d/%d; the remaining reviews "
                           "will be classified on the next run.", i, len(batches))
            break
        except FatalLLMError:
            logger.error("Non-retryable LLM error; stopping. Check GEMINI_MODEL / API key.")
            raise
        except Exception as exc:  # noqa: BLE001 - keep going; failed batches retry next run
            logger.error("Batch %d/%d failed after retries: %s", i, len(batches), exc)
            if progress:
                progress(i, len(batches))
            continue
        append_cache(labels, model_name, cache_path)
        if len(labels) < len(batch):
            logger.warning("Batch %d: %d/%d reviews labeled", i, len(labels), len(batch))
        logger.info("Batch %d/%d done", i, len(batches))
        if progress:
            progress(i, len(batches))

    cache = load_cache(cache_path)
    labeled = pd.DataFrame([cache[r] for r in df["review_id"] if r in cache])
    return labeled


def load_labeled(raw_path: Path = RAW_REVIEWS_CSV, cache_path: Path = CLASSIFIED_JSONL) -> pd.DataFrame:
    """Join raw reviews with their cached labels (inner join: only classified reviews)."""
    raw = pd.read_csv(raw_path, parse_dates=["date"])
    cache = load_cache(cache_path)
    if not cache:
        return raw.iloc[0:0]
    labels = pd.DataFrame(cache.values()).drop(columns=["classified_at"], errors="ignore")
    return raw.merge(labels, on="review_id", how="inner")


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser(description="Classify reviews with Gemini.")
    p.add_argument("--limit", type=int, help="Max reviews to classify this run")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = p.parse_args()
    df = pd.read_csv(RAW_REVIEWS_CSV)
    client = GeminiClient()
    labeled = classify_reviews(df, client, batch_size=args.batch_size, limit=args.limit,
                               model_name=client.model)
    logger.info("%d / %d reviews have labels", len(labeled), len(df))


if __name__ == "__main__":
    main()
