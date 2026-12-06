"""Send a weekly summary (and spike alerts) to Slack via an incoming webhook.

Usage:
    python -m src.notify              # posts if SLACK_WEBHOOK_URL is set
    python -m src.notify --dry-run    # prints the message instead of posting

Create a webhook at https://api.slack.com/messaging/webhooks and put it in SLACK_WEBHOOK_URL
(.env locally, a repository secret in GitHub Actions). It is a secret: never commit it.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import urllib.request

import pandas as pd

from src import analytics as an
from src.classify import load_labeled
from src.config import setup_logging

logger = logging.getLogger(__name__)

# Alert when the negative share or bug share rises by at least this many percentage points.
SPIKE_THRESHOLD = 0.10
# ...and only when both weeks have enough reviews for the change to mean something.
MIN_REVIEWS = 20


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def _delta(cur: float | None, prev: float | None) -> str:
    if cur is None or prev is None:
        return ""
    d = (cur - prev) * 100
    return f" ({'+' if d >= 0 else ''}{d:.0f} pp)"


def find_spikes(wow: dict, threshold: float = SPIKE_THRESHOLD, min_reviews: int = MIN_REVIEWS) -> list[str]:
    """Human-readable alerts for metrics that jumped week over week (with enough data)."""
    cur, prev = wow["current"], wow["previous"]
    alerts: list[str] = []
    if min(cur["n"], prev["n"]) < min_reviews:
        return alerts
    for key, label in [("pct_negative", "negative reviews"), ("pct_bug", "bug reports")]:
        if cur[key] is not None and prev[key] is not None and cur[key] - prev[key] >= threshold:
            alerts.append(f"{label} up from {prev[key]:.0%} to {cur[key]:.0%}")
    return alerts


def app_section(d: pd.DataFrame, app_name: str) -> str:
    """Slack text for one app.

    Week-over-week changes are computed per language: each language's "newest N reviews" window
    covers a different time span, so mixing languages would turn a change in language mix into a
    fake trend (Simpson's paradox). Top issues are taken from the last 7 days only.
    """
    end = d["date"].max()
    week = d[d["date"] > end - pd.Timedelta(days=7)]
    lines = [f"*{app_name}*: {len(week)} reviews in the last 7 days"
             + (f", avg {week['rating'].mean():.2f}★" if len(week) else "")]
    spikes = []
    for lang in sorted(d["language"].unique()):
        wow = an.week_over_week(d[d["language"] == lang])
        cur, prev = wow["current"], wow["previous"]
        lines.append(f"• [{lang}] negative {_pct(cur['pct_negative'])}{_delta(cur['pct_negative'], prev['pct_negative'])}"
                     f" · bugs {_pct(cur['pct_bug'])}{_delta(cur['pct_bug'], prev['pct_bug'])}"
                     f" · n={cur['n']}")
        spikes += [f"[{lang}] {a}" for a in find_spikes(wow)]
    issues = an.top_issues(week, k=3, n_examples=0) if len(week) else []
    lines.append("• Top issues this week: " + (", ".join(f"{i['issue']} ({i['reviews']})" for i in issues) or "none"))
    if spikes:
        lines.append("🚨 *Spike:* " + "; ".join(spikes))
    return "\n".join(lines)


def build_message(df: pd.DataFrame, report_url: str | None = None) -> dict:
    """Build a Slack Block Kit payload with one section per app."""
    blocks = [{"type": "header", "text": {"type": "plain_text", "text": "📊 Weekly app review digest"}}]
    for app_name in sorted(df["app_name"].unique()):
        text = app_section(df[df["app_name"] == app_name], app_name)
        blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": text}})
    footer = "pp = percentage points vs. the previous 7 days, per language"
    if report_url:
        footer = f"<{report_url}|Full reports> · " + footer
    blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": footer}]})
    return {"text": "Weekly app review digest", "blocks": blocks}


def post_to_slack(payload: dict, webhook_url: str) -> None:
    """POST the payload to a Slack incoming webhook."""
    req = urllib.request.Request(webhook_url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Slack returned HTTP {resp.status}")


def notify(dry_run: bool = False) -> dict:
    """Build the digest and post it (or print it when dry_run / no webhook configured)."""
    payload = build_message(load_labeled(), os.getenv("REPORT_URL"))
    url = os.getenv("SLACK_WEBHOOK_URL", "").strip()
    if dry_run or not url:
        if not url and not dry_run:
            logger.info("SLACK_WEBHOOK_URL not set; printing the message instead of posting.")
        print(json.dumps(payload, indent=1, ensure_ascii=False))
    else:
        post_to_slack(payload, url)
        logger.info("Posted weekly digest to Slack")
    return payload


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser(description="Post the weekly digest to Slack.")
    p.add_argument("--dry-run", action="store_true")
    notify(dry_run=p.parse_args().dry_run)


if __name__ == "__main__":
    main()
