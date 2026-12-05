"""Create a stratified random sample of reviews for manual (human) labeling.

Usage:
    python -m src.sample_labels --n 50

The LLM's labels are intentionally NOT included in the file, so the human labeler
isn't anchored by the model's answer (that would inflate the measured accuracy).
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.config import LABELS_SAMPLE_CSV, RAW_REVIEWS_CSV, setup_logging

logger = logging.getLogger(__name__)

SAMPLE_COLUMNS = ["review_id", "app_name", "language", "rating", "text",
                  "human_category", "human_sentiment", "notes"]


def make_sample(raw: pd.DataFrame, n: int = 50, seed: int = 42, min_chars: int = 3) -> pd.DataFrame:
    """Sample `n` reviews spread evenly over every (app, language) group.

    Remainders are given to the first groups, so 50 over 6 groups -> 9,9,8,8,8,8.
    """
    pool = raw[raw["text"].astype(str).str.strip().str.len() >= min_chars]
    groups = sorted(pool.groupby(["app_name", "language"]).groups.keys())
    base, extra = divmod(n, len(groups))
    parts = []
    for i, key in enumerate(groups):
        k = base + (1 if i < extra else 0)
        g = pool[(pool["app_name"] == key[0]) & (pool["language"] == key[1])]
        parts.append(g.sample(n=min(k, len(g)), random_state=seed))
    sample = pd.concat(parts).sample(frac=1, random_state=seed)  # shuffle the order
    sample = sample.assign(human_category="", human_sentiment="", notes="")
    return sample[SAMPLE_COLUMNS].reset_index(drop=True)


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser(description="Create the human-labeling sample.")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", help="Overwrite an existing sample")
    args = p.parse_args()
    out: Path = LABELS_SAMPLE_CSV
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists (it may contain your labels). Use --force to overwrite.")
    sample = make_sample(pd.read_csv(RAW_REVIEWS_CSV), n=args.n, seed=args.seed)
    sample.to_csv(out, index=False)
    logger.info("Wrote %d reviews to %s", len(sample), out)
    logger.info("Per group:\n%s", sample.groupby(["app_name", "language"]).size().to_string())


if __name__ == "__main__":
    main()
