"""End-to-end pipeline: collect -> classify -> report.

Usage:
    python -m src.pipeline --config config/apps.yaml
    python -m src.pipeline --config config/apps.yaml --steps classify report
    python -m src.pipeline --app com.supercell.clashroyale --lang en --count 100

Every step is idempotent: classification only calls the API for reviews that are not
cached yet, so the whole pipeline can be scheduled (e.g. weekly cron) and re-run safely.
"""
from __future__ import annotations

import argparse
import logging
import os

import pandas as pd

from src.classify import classify_reviews
from src.collect import DEFAULT_COUNTRY, AppSpec, CollectConfig, collect, load_config
from src.config import RAW_REVIEWS_CSV, setup_logging
from src.llm import GeminiClient
from src.notify import notify
from src.report import generate_all

logger = logging.getLogger("pipeline")
STEPS = ["collect", "classify", "report", "notify"]


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser(description="App Review Insight Agent pipeline.")
    p.add_argument("--config", default="config/apps.yaml", help="YAML config with apps/languages/count")
    p.add_argument("--app", nargs="+", help="App ids (overrides the apps in --config)")
    p.add_argument("--lang", nargs="+", help="Review languages (overrides config)")
    p.add_argument("--count", type=int, help="Reviews per app per language (overrides config)")
    p.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS)
    p.add_argument("--limit", type=int, help="Max reviews to classify this run")
    p.add_argument("--no-llm", action="store_true", help="Skip AI suggestions in the reports")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.app:
        cfg.apps = [AppSpec(id=a) for a in args.app]
    if args.lang:
        cfg.languages = {l: DEFAULT_COUNTRY.get(l, "us") for l in args.lang}
    if args.count:
        cfg.count = args.count

    if "collect" in args.steps:
        logger.info("Step 1/4: collecting reviews for %d app(s)", len(cfg.apps))
        collect(cfg)
    if "classify" in args.steps:
        logger.info("Step 2/4: classifying")
        df = pd.read_csv(RAW_REVIEWS_CSV)
        client = GeminiClient()
        out = classify_reviews(df, client, limit=args.limit, model_name=client.model)
        logger.info("%d / %d reviews labeled", len(out), len(df))
        if len(out) < len(df):
            msg = (f"{len(df) - len(out)} of {len(df)} reviews are not classified yet "
                   "(API quota or temporary API errors); reports use the classified ones.")
            logger.warning(msg)
            if os.getenv("GITHUB_ACTIONS") == "true":
                print(f"::warning title=Partial classification::{msg}")  # shows on the run page
    if "report" in args.steps:
        logger.info("Step 3/4: writing reports")
        for path in generate_all(use_llm=not args.no_llm):
            logger.info("  %s", path)
    if "notify" in args.steps:
        logger.info("Step 4/4: Slack digest")
        notify()


if __name__ == "__main__":
    main()
