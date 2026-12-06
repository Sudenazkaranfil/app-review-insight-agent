"""Pure pandas aggregations shared by the Markdown reports and the Streamlit app."""
from __future__ import annotations

import pandas as pd

PROBLEM_CATEGORIES = ("bug", "complaint")
SEVERITY_WEIGHT = {"high": 3, "medium": 2, "low": 1}


def summary(df: pd.DataFrame) -> dict:
    """Headline numbers for a set of classified reviews."""
    n = len(df)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "avg_rating": df["rating"].mean(),
        "pct_negative": (df["sentiment"] == "negative").mean(),
        "pct_positive": (df["sentiment"] == "positive").mean(),
        "n_bugs": int((df["category"] == "bug").sum()),
        "n_high": int((df["severity"] == "high").sum()),
        "pct_crash": df["topics"].apply(lambda t: "crashes" in t).mean(),
        "date_min": df["date"].min(),
        "date_max": df["date"].max(),
    }


def category_counts(df: pd.DataFrame) -> pd.Series:
    return df["category"].value_counts()


def topic_counts(df: pd.DataFrame, problems_only: bool = True) -> pd.Series:
    """How many reviews mention each topic (optionally only bug/complaint reviews)."""
    d = df[df["category"].isin(PROBLEM_CATEGORIES)] if problems_only else df
    return d["topics"].explode().dropna().value_counts()


def weekly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Per ISO week: number of reviews, average rating, share negative."""
    week = df["date"].dt.to_period("W-SUN").dt.start_time.dt.date
    out = df.groupby(week).agg(reviews=("rating", "size"), avg_rating=("rating", "mean"),
                               pct_negative=("sentiment", lambda s: (s == "negative").mean()))
    out.index.name = "week_start"
    return out


def top_issues(df: pd.DataFrame, k: int = 5, n_examples: int = 2) -> list[dict]:
    """Rank (category, topic) problem groups by severity-weighted volume.

    An issue is e.g. "bug · crashes" or "complaint · ads". Score = sum of severity weights
    (high=3, medium=2, low=1), so a few blocking bugs can outrank many minor complaints.
    Examples are the most severe, most up-voted, most detailed reviews in the group.
    """
    d = df[df["category"].isin(PROBLEM_CATEGORIES)].copy()
    if d.empty:
        return []
    d["topic"] = d["topics"].apply(lambda t: t if len(t) else ["other"])
    d = d.explode("topic")
    d["weight"] = d["severity"].map(SEVERITY_WEIGHT).fillna(1)
    d["len"] = d["text"].astype(str).str.len()
    groups = []
    for (cat, topic), g in d.groupby(["category", "topic"]):
        groups.append((float(g["weight"].sum()), cat, topic, g))
    groups.sort(key=lambda x: x[0], reverse=True)
    issues, used = [], set()
    for score, cat, topic, g in groups[:k]:
        # Prefer examples not already shown for a higher-ranked issue.
        ranked = g.sort_values(["weight", "thumbs_up", "len"], ascending=False)
        fresh = ranked[~ranked["review_id"].isin(used)]
        ex = pd.concat([fresh, ranked[ranked["review_id"].isin(used)]]).head(n_examples)
        used.update(ex["review_id"])
        issues.append({
            "issue": f"{cat} · {topic}", "category": cat, "topic": topic,
            "reviews": len(g), "share": len(g) / len(df), "high": int((g["severity"] == "high").sum()),
            "score": score, "avg_rating": g["rating"].mean(),
            "examples": ex[["text", "language", "rating", "summary_en"]].to_dict("records"),
        })
    return issues


def share_table(df: pd.DataFrame, column: str, by: str = "app_name") -> pd.DataFrame:
    """Rows = values of `column`, columns = groups of `by`, cells = share within the group."""
    return pd.crosstab(df[column], df[by], normalize="columns")


def topic_share_by_app(df: pd.DataFrame) -> pd.DataFrame:
    """Rows = topics, columns = apps: share of the app's problem reviews mentioning the topic."""
    d = df[df["category"].isin(PROBLEM_CATEGORIES)]
    totals = d.groupby("app_name").size()
    counts = d.explode("topics").groupby(["topics", "app_name"]).size().unstack(fill_value=0)
    return (counts / totals).fillna(0).sort_values(by=list(counts.columns), ascending=False)


def week_over_week(df: pd.DataFrame, days: int = 7) -> dict:
    """Compare the last `days` days with the `days` before them (relative to the newest review).

    Returns counts and rates for both periods; rates are None when a period has no reviews
    (apps with many reviews per day may not have a full previous week in the newest-N window).
    """
    end = df["date"].max()
    cur = df[df["date"] > end - pd.Timedelta(days=days)]
    prev = df[(df["date"] <= end - pd.Timedelta(days=days)) & (df["date"] > end - pd.Timedelta(days=2 * days))]

    def stats(d: pd.DataFrame) -> dict:
        if d.empty:
            return {"n": 0, "avg_rating": None, "pct_negative": None, "pct_bug": None}
        return {"n": len(d), "avg_rating": d["rating"].mean(),
                "pct_negative": (d["sentiment"] == "negative").mean(),
                "pct_bug": (d["category"] == "bug").mean()}

    return {"current": stats(cur), "previous": stats(prev), "end": end}


def by_version(df: pd.DataFrame, min_reviews: int = 15, k: int = 6) -> pd.DataFrame:
    """Per app version (most reviewed first): reviews, avg rating, negative share, bug share, crash share."""
    d = df.dropna(subset=["app_version"])
    if d.empty:
        return pd.DataFrame()
    g = d.groupby("app_version")
    out = pd.DataFrame({
        "reviews": g.size(),
        "avg_rating": g["rating"].mean(),
        "pct_negative": g["sentiment"].apply(lambda s: (s == "negative").mean()),
        "pct_bug": g["category"].apply(lambda s: (s == "bug").mean()),
        "pct_crash": g["topics"].apply(lambda t: t.apply(lambda x: "crashes" in x).mean()),
    })
    return out[out["reviews"] >= min_reviews].sort_values("reviews", ascending=False).head(k)
