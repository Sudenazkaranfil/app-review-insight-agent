"""Static matplotlib charts (PNG) embedded in the Markdown reports.

Colors follow one fixed palette: categorical hues are assigned to apps / categories
in a fixed order (never by rank), magnitudes use a single blue hue, and sentiment
uses a diverging blue - gray - red scale.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: render to files, no window
import matplotlib.dates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402

# Validated categorical order (light mode) and chrome.
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_BLUE = "#257de0"
SENTIMENT_COLORS = {"positive": "#257de0", "neutral": "#bdbdbd", "negative": "#ec4647"}
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
CATEGORY_ORDER = ["bug", "complaint", "feature_request", "praise", "other"]


def _style(ax: plt.Axes, title: str, subtitle: str | None = None) -> None:
    """Recessive axes: no box, hairline grid, secondary-ink ticks."""
    ax.set_title(title, loc="left", fontsize=13, color=INK, fontweight="bold", pad=22 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK_2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9.5, length=0)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def hbar(counts: pd.Series, title: str, subtitle: str, path: Path, pct_of: int) -> Path:
    """Horizontal bar chart of counts (one series, one hue), labeled with count and share."""
    counts = counts.sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(counts) + 1.3))
    ax.barh(counts.index, counts.values, color=SEQ_BLUE, height=0.62)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    for y, v in enumerate(counts.values):
        ax.text(v, y, f"  {v}  ({v / pct_of:.0%})", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, counts.max() * 1.28 if len(counts) else 1)
    _style(ax, title, subtitle)
    return _save(fig, path)


def rating_trend(df: pd.DataFrame, title: str, path: Path) -> Path:
    """Daily average star rating (line) for one app; days with <5 reviews are dropped."""
    daily = df.groupby(df["date"].dt.date).agg(avg=("rating", "mean"), n=("rating", "size"))
    daily = daily[daily["n"] >= 5]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(daily.index, daily["avg"], color=SEQ_BLUE, linewidth=2, marker="o", markersize=5)
    ax.set_ylim(1, 5.2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    if len(daily):
        last = daily.iloc[-1]
        ax.annotate(f"{last['avg']:.2f}★", (daily.index[-1], last["avg"]), textcoords="offset points",
                    xytext=(6, 6), fontsize=9, color=INK)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(matplotlib.dates.AutoDateLocator(maxticks=8))
    _style(ax, title, "Average star rating per day (days with ≥5 reviews)")
    return _save(fig, path)


def category_share_by_app(share: pd.DataFrame, path: Path) -> Path:
    """Grouped horizontal bars: share of each category (rows) per app (colors, fixed order)."""
    share = share.reindex([c for c in CATEGORY_ORDER if c in share.index])
    apps = list(share.columns)
    n = len(apps)
    h = 0.8 / n
    fig, ax = plt.subplots(figsize=(7.5, 0.9 * len(share) + 1.4))
    for i, app_name in enumerate(apps):
        ys = [y + (i - (n - 1) / 2) * h for y in range(len(share))]
        ax.barh(ys, share[app_name].values, height=h * 0.9, color=CATEGORICAL[i % 8], label=app_name)
    ax.set_yticks(range(len(share)), share.index)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    _style(ax, "Review categories by app", "Share of each app's classified reviews")
    return _save(fig, path)


def sentiment_by_app(share: pd.DataFrame, path: Path) -> Path:
    """100% stacked bars per app: negative / neutral / positive (diverging colors)."""
    order = ["negative", "neutral", "positive"]
    share = share.reindex(columns=order, fill_value=0)
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(share) + 1.5))
    left = pd.Series(0.0, index=share.index)
    for s in order:
        ax.barh(share.index, share[s], left=left, color=SENTIMENT_COLORS[s], label=s,
                height=0.6, edgecolor=SURFACE, linewidth=2)
        for y, (l, v) in enumerate(zip(left, share[s])):
            if v >= 0.07:
                ax.text(l + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=9,
                        color=INK if s == "neutral" else "#ffffff")
        left += share[s]
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.02),
              labelcolor=INK)
    _style(ax, "Sentiment by app", "Share of classified reviews")
    return _save(fig, path)


def topic_heatmap(share: pd.DataFrame, path: Path) -> Path:
    """Heatmap: share of each app's problem reviews (bug/complaint) mentioning each topic."""
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(share) + 1.6))
    im = ax.imshow(share.values, cmap="Blues", aspect="auto", vmin=0)
    ax.set_xticks(range(share.shape[1]), share.columns)
    ax.set_yticks(range(share.shape[0]), share.index)
    vmax = share.values.max() if share.size else 1
    for (y, x), v in pd.DataFrame(share.values).stack().items():
        ax.text(x, y, f"{v:.0%}", ha="center", va="center", fontsize=9,
                color="#ffffff" if v > vmax * 0.55 else INK)
    ax.tick_params(axis="x", labeltop=True, labelbottom=False)
    _style(ax, "Problem topics by app", "Share of each app's bug + complaint reviews mentioning the topic")
    ax.spines["bottom"].set_visible(False)
    ax.set_title("")
    fig.suptitle("Problem topics by app", x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK)
    del im
    return _save(fig, path)
