"""Generate weekly Markdown reports per app plus a cross-app comparison.

Usage:
    python -m src.report               # all apps, with AI suggestions
    python -m src.report --no-llm      # skip the AI suggestions (no API calls)
"""
from __future__ import annotations

import argparse
import logging
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from src import analytics as an
from src import charts
from src.classify import load_labeled
from src.config import CHARTS_DIR, RAW_REVIEWS_CSV, REPORTS_DIR, get_insights_model_name, setup_logging
from src.insights import AI_LABEL, build_data_block, generate_suggestions
from src.llm import GeminiClient, LLMClient

logger = logging.getLogger(__name__)


def slug(name: str) -> str:
    """'Royal Match' -> 'royal_match' (safe file name)."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _quote(text: str, limit: int = 220) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def _pct_table(counts: pd.Series, total: int, label: str) -> str:
    rows = [f"| {label} | Reviews | Share |", "|---|---:|---:|"]
    rows += [f"| {k} | {v} | {v / total:.0%} |" for k, v in counts.items()]
    return "\n".join(rows)


def _coverage_note(n_labeled: int, n_collected: int | None) -> str:
    if not n_collected or n_labeled >= n_collected:
        return ""
    return (f"> ⚠️ **Partial data:** {n_labeled} of {n_collected} collected reviews are classified so far "
            f"(classification resumes on the next run). Numbers below cover classified reviews only.\n")


def app_report(df: pd.DataFrame, app_name: str, client: LLMClient | None,
               out_dir: Path = REPORTS_DIR, n_collected: int | None = None) -> Path:
    """Write reports/<app>_weekly_report.md with charts for one app."""
    s = an.summary(df)
    sl = slug(app_name)
    cats, topics = an.category_counts(df), an.topic_counts(df)
    issues = an.top_issues(df)
    weekly = an.weekly_trend(df)

    c_trend = charts.rating_trend(df, f"{app_name}: rating trend", CHARTS_DIR / f"{sl}_rating_trend.png")
    c_cat = charts.hbar(cats, f"{app_name}: review categories", f"{s['n']} classified reviews",
                        CHARTS_DIR / f"{sl}_categories.png", pct_of=s["n"])
    c_top = charts.hbar(topics.head(8), f"{app_name}: problem topics",
                        "Bug + complaint reviews mentioning each topic",
                        CHARTS_DIR / f"{sl}_topics.png", pct_of=s["n"])

    langs = ", ".join(f"{k}: {v}" for k, v in df["language"].value_counts().items())
    md = [
        f"# {app_name}: weekly review report",
        f"_App id `{df['app_id'].iloc[0]}` · reviews from {s['date_min']:%Y-%m-%d} to "
        f"{s['date_max']:%Y-%m-%d} · generated {datetime.now():%Y-%m-%d}_\n",
        _coverage_note(s["n"], n_collected),
        "## At a glance\n",
        "| Reviews | Avg rating | Negative | Bugs | High severity | Mention crashes |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {s['n']} ({langs}) | {s['avg_rating']:.2f} ★ | {s['pct_negative']:.0%} | {s['n_bugs']} | "
        f"{s['n_high']} | {s['pct_crash']:.0%} |\n",
        "## Rating trend\n",
        f"![rating trend](charts/{c_trend.name})\n",
        "| Week starting | Reviews | Avg rating | Negative |", "|---|---:|---:|---:|",
        *[f"| {w} | {int(r.reviews)} | {r.avg_rating:.2f} | {r.pct_negative:.0%} |" for w, r in weekly.iterrows()],
        "",
        "## Categories\n", f"![categories](charts/{c_cat.name})\n", _pct_table(cats, s["n"], "Category"), "",
        "## Problem topics\n", f"![topics](charts/{c_top.name})\n",
        "_Topics mentioned in bug and complaint reviews (one review can mention several)._\n",
        "## Top 5 issues\n",
        "_Ranked by severity-weighted volume (high = 3, medium = 2, low = 1)._\n",
    ]
    for i, issue in enumerate(issues, 1):
        md.append(f"### {i}. {issue['issue']}: {issue['reviews']} reviews "
                  f"({issue['share']:.0%}), {issue['high']} high severity, avg {issue['avg_rating']:.1f} ★\n")
        for e in issue["examples"]:
            md.append(f"> “{_quote(e['text'])}” ({e['language']}, {e['rating']}★)  \n"
                      f"> → _{e['summary_en']}_\n")
    versions = an.by_version(df)
    if not versions.empty:
        md += ["## By app version\n",
               "_Most-reviewed versions (≥15 reviews). A jump in bugs or crashes on a new version "
               "points to a regression._\n",
               "| Version | Reviews | Avg rating | Negative | Bugs | Crash mentions |",
               "|---|---:|---:|---:|---:|---:|",
               *[f"| {v} | {int(r.reviews)} | {r.avg_rating:.2f} | {r.pct_negative:.0%} | {r.pct_bug:.0%} | "
                 f"{r.pct_crash:.0%} |" for v, r in versions.iterrows()], ""]
    md.append("## Suggestions for the teams\n")
    sugg = generate_suggestions(
        app_name, build_data_block(app_name, s, cats.to_dict(), topics.to_dict(), issues), client)
    md += [AI_LABEL, "", sugg] if sugg else ["_Not generated (run without --no-llm)._"]

    path = out_dir / f"{sl}_weekly_report.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.info("Wrote %s", path)
    return path


def comparison_report(df: pd.DataFrame, out_dir: Path = REPORTS_DIR,
                      collected: dict[str, int] | None = None) -> Path:
    """Write reports/comparison.md: side-by-side metrics, charts and data-driven findings."""
    apps = sorted(df["app_name"].unique())
    rows = []
    for a in apps:
        d = df[df["app_name"] == a]
        s = an.summary(d)
        top = ", ".join(i["issue"] for i in an.top_issues(d, k=3))
        n_col = (collected or {}).get(a, s["n"])
        rows.append({"App": a, "Reviews": s["n"] if n_col <= s["n"] else f"{s['n']} of {n_col} ⚠️", "Avg rating": s["avg_rating"],
                     "Negative": s["pct_negative"], "Bug reports": (d["category"] == "bug").mean(),
                     "Crash mentions": s["pct_crash"],
                     "Ads mentions": d["topics"].apply(lambda t: "ads" in t).mean(),
                     "High severity": s["n_high"], "Top 3 issues": top})
    t = pd.DataFrame(rows).set_index("App")

    c_cat = charts.category_share_by_app(an.share_table(df, "category"), CHARTS_DIR / "comparison_categories.png")
    c_sent = charts.sentiment_by_app(an.share_table(df, "sentiment").T, CHARTS_DIR / "comparison_sentiment.png")
    c_top = charts.topic_heatmap(an.topic_share_by_app(df).head(8), CHARTS_DIR / "comparison_topics.png")

    def best(col: str, high: bool = True) -> str:
        a = t[col].idxmax() if high else t[col].idxmin()
        return f"**{a}** ({t.loc[a, col]:.0%})"

    findings = [
        f"- Most crash mentions: {best('Crash mentions')}; fewest: {best('Crash mentions', False)}.",
        f"- Most bug reports: {best('Bug reports')}.",
        f"- Most negative sentiment: {best('Negative')}; least negative: {best('Negative', False)}.",
        f"- Most ad-related feedback: {best('Ads mentions')}.",
        f"- Highest average rating: **{t['Avg rating'].idxmax()}** ({t['Avg rating'].max():.2f} ★); "
        f"lowest: **{t['Avg rating'].idxmin()}** ({t['Avg rating'].min():.2f} ★).",
    ]
    lang = df.groupby(["app_name", "language"])["sentiment"].apply(lambda s: (s == "negative").mean()).unstack()
    gaps = (lang.max(axis=1) - lang.min(axis=1)).sort_values(ascending=False)
    if len(gaps) and gaps.iloc[0] >= 0.1:
        a = gaps.index[0]
        findings.append(f"- Biggest language gap: **{a}**, negative share "
                        + " vs ".join(f"{l}: {v:.0%}" for l, v in lang.loc[a].items()) + ".")

    fmt = t.copy()
    for c in ["Negative", "Bug reports", "Crash mentions", "Ads mentions"]:
        fmt[c] = fmt[c].map("{:.0%}".format)
    fmt["Avg rating"] = fmt["Avg rating"].map("{:.2f}".format)

    md = [
        "# Cross-app comparison",
        f"_{len(df)} classified reviews · {', '.join(apps)} · generated {datetime.now():%Y-%m-%d}_\n",
        ("> ⚠️ Some apps are only partly classified (marked ⚠️); their numbers may shift.\n"
         if any("⚠️" in str(r["Reviews"]) for r in rows) else ""),
        "## Key findings\n", "_Computed directly from the data (not LLM-generated)._\n", *findings, "",
        "## Side by side\n", fmt.to_markdown(), "",
        f"![categories](charts/{c_cat.name})\n", f"![sentiment](charts/{c_sent.name})\n",
        f"![topics](charts/{c_top.name})\n",
        "_Problem-topic shares are relative to each app's own bug + complaint reviews._\n",
    ]
    path = out_dir / "comparison.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.info("Wrote %s", path)
    return path


def generate_all(use_llm: bool = True) -> list[Path]:
    """Generate every per-app report plus the comparison report."""
    df = load_labeled()
    if df.empty:
        raise SystemExit("No classified reviews yet. Run classification first.")
    collected = pd.read_csv(RAW_REVIEWS_CSV).groupby("app_name").size().to_dict()
    client = GeminiClient(model=get_insights_model_name()) if use_llm else None
    paths = [app_report(df[df["app_name"] == a], a, client, n_collected=collected.get(a))
             for a in sorted(df["app_name"].unique())]
    if df["app_name"].nunique() > 1:
        paths.append(comparison_report(df, collected=collected))
    return paths


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser(description="Generate Markdown reports.")
    p.add_argument("--no-llm", action="store_true", help="Skip AI-generated suggestions")
    args = p.parse_args()
    generate_all(use_llm=not args.no_llm)


if __name__ == "__main__":
    main()
