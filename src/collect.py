"""Collect recent Google Play reviews for one or more apps.

Usage:
    python -m src.collect --config config/apps.yaml
    python -m src.collect --app com.supercell.brawlstars --lang tr en --count 100
"""
from __future__ import annotations

import argparse
import logging
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml
from google_play_scraper import Sort, app as gp_app, reviews as gp_reviews

from src.config import RAW_REVIEWS_CSV, setup_logging

logger = logging.getLogger(__name__)

# Default store country for each review language.
DEFAULT_COUNTRY = {"tr": "tr", "en": "us", "de": "de", "es": "es", "fr": "fr", "pt": "br"}

RAW_COLUMNS = [
    "app_id", "app_name", "review_id", "text", "rating",
    "date", "language", "app_version", "thumbs_up",
]


@dataclass
class AppSpec:
    """One app to collect: its Play Store id and a display name."""
    id: str
    name: str | None = None


@dataclass
class CollectConfig:
    """What to collect: apps, languages (lang -> country) and count per language."""
    apps: list[AppSpec]
    languages: dict[str, str] = field(default_factory=lambda: {"tr": "tr", "en": "us"})
    count: int = 300


def load_config(path: str | Path) -> CollectConfig:
    """Read a YAML config file into a CollectConfig."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    apps = [AppSpec(**a) for a in raw["apps"]]
    return CollectConfig(
        apps=apps,
        languages=raw.get("languages", {"tr": "tr", "en": "us"}),
        count=int(raw.get("count", 300)),
    )


def get_app_name(app_id: str) -> str:
    """Look up an app's title on Google Play (falls back to the id)."""
    try:
        return gp_app(app_id, lang="en", country="us")["title"]
    except Exception as exc:  # noqa: BLE001 - network/parsing errors are non-fatal here
        logger.warning("Could not fetch title for %s: %s", app_id, exc)
        return app_id


def search_apps(query: str, n_hits: int = 8) -> list[dict]:
    """Search Google Play and return [{app_id, title, developer, icon, score, installs}].

    google-play-scraper's search() sometimes returns appId=None for the top hit,
    so we read the app ids from the search page ourselves and fetch details for each.
    """
    url = "https://play.google.com/store/search?" + urllib.parse.urlencode(
        {"q": query, "c": "apps", "hl": "en", "gl": "us"}
    )
    html = urllib.request.urlopen(url, timeout=20).read().decode("utf-8", "ignore")
    ids: list[str] = []
    for app_id in re.findall(r"details\?id=([\w\.]+)", html):
        if app_id not in ids:
            ids.append(app_id)
    results = []
    for app_id in ids[:n_hits]:
        try:
            d = gp_app(app_id, lang="en", country="us")
        except Exception:  # noqa: BLE001
            continue
        results.append({
            "app_id": app_id, "title": d["title"], "developer": d["developer"],
            "icon": d["icon"], "score": d.get("score"), "installs": d.get("installs"),
        })
    return results


def fetch_reviews(app_id: str, app_name: str, lang: str, country: str, count: int) -> pd.DataFrame:
    """Fetch the newest `count` reviews of one app in one language."""
    result, _ = gp_reviews(app_id, lang=lang, country=country, sort=Sort.NEWEST, count=count)
    rows = [{
        "app_id": app_id,
        "app_name": app_name,
        "review_id": r["reviewId"],
        "text": (r.get("content") or "").strip(),
        "rating": r["score"],
        "date": r["at"],
        "language": lang,
        "app_version": r.get("reviewCreatedVersion") or r.get("appVersion"),
        "thumbs_up": r.get("thumbsUpCount", 0),
    } for r in result]
    logger.info("%s [%s]: fetched %d reviews", app_name, lang, len(rows))
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def collect(config: CollectConfig, out_path: Path = RAW_REVIEWS_CSV) -> pd.DataFrame:
    """Collect reviews for every app/language and merge them into the raw CSV.

    Rows of apps collected now replace their old rows; other apps already in the
    CSV are kept, so the file can grow as new apps are analyzed (e.g. from the UI).
    """
    frames = []
    for spec in config.apps:
        name = spec.name or get_app_name(spec.id)
        for lang, country in config.languages.items():
            frames.append(fetch_reviews(spec.id, name, lang, country, config.count))
    new = pd.concat(frames, ignore_index=True)
    new = new[new["text"].str.len() > 0]
    # The same review can show up under two languages; keep its first occurrence.
    new = new.drop_duplicates(subset="review_id", keep="first")

    if out_path.exists():
        old = pd.read_csv(out_path)
        old = old[~old["app_id"].isin(new["app_id"].unique())]
        new = pd.concat([old, new], ignore_index=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(out_path, index=False)
    logger.info("Saved %d reviews to %s", len(new), out_path)
    return new


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect Google Play reviews.")
    p.add_argument("--config", help="YAML config file (see config/apps.yaml)")
    p.add_argument("--app", nargs="+", help="One or more app ids (instead of --config)")
    p.add_argument("--lang", nargs="+", default=["tr", "en"], help="Review languages")
    p.add_argument("--count", type=int, default=300, help="Reviews per app per language")
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    if args.config:
        cfg = load_config(args.config)
    elif args.app:
        cfg = CollectConfig(
            apps=[AppSpec(id=a) for a in args.app],
            languages={l: DEFAULT_COUNTRY.get(l, "us") for l in args.lang},
            count=args.count,
        )
    else:
        raise SystemExit("Give --config or --app")
    collect(cfg)


if __name__ == "__main__":
    main()
