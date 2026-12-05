"""Central settings: paths, environment variables and logging setup."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"
PROMPTS_DIR = ROOT / "prompts"
CONFIG_DIR = ROOT / "config"

RAW_REVIEWS_CSV = DATA_DIR / "raw_reviews.csv"
CLASSIFIED_JSONL = DATA_DIR / "classified.jsonl"
LABELS_SAMPLE_CSV = DATA_DIR / "labels_sample.csv"

load_dotenv(ROOT / ".env")

DEFAULT_MODEL = "gemini-3.7-flash"
DEFAULT_INSIGHTS_MODEL = "gemini-3.5-flash-lite"  # separate daily quota from classification


def get_api_key() -> str:
    """Return the Gemini API key from the environment, or raise a clear error."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "your-key-here":
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return key


def get_model_name() -> str:
    """Return the Gemini model name (overridable via GEMINI_MODEL)."""
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL)


def get_insights_model_name() -> str:
    """Model for the report suggestions (overridable via GEMINI_INSIGHTS_MODEL)."""
    return os.getenv("GEMINI_INSIGHTS_MODEL", DEFAULT_INSIGHTS_MODEL)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure a simple, readable log format for the whole project."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
