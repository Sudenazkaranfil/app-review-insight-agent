"""Report aggregations and the labeling sample."""
import pandas as pd

from src import analytics as an
from src.sample_labels import make_sample


def _labeled(reviews: pd.DataFrame) -> pd.DataFrame:
    bad = reviews["rating"] <= 2
    return reviews.assign(
        category=bad.map({True: "bug", False: "praise"}),
        sentiment=bad.map({True: "negative", False: "positive"}),
        severity=bad.map({True: "high", False: None}),
        topics=bad.map({True: ["crashes"], False: []}),
        summary_en="s",
    )


def test_top_issues_ranked_with_examples(reviews):
    issues = an.top_issues(_labeled(reviews))
    assert issues[0]["issue"] == "bug · crashes"
    assert issues[0]["reviews"] == 15 and len(issues[0]["examples"]) == 2


def test_summary_numbers(reviews):
    s = an.summary(_labeled(reviews))
    assert s["n"] == 45 and s["n_bugs"] == 15 and round(s["pct_negative"], 2) == 0.33


def test_sample_is_stratified_and_unlabeled(reviews):
    two_apps = pd.concat([reviews, reviews.assign(app_name="Other", review_id=reviews["review_id"] + "x")])
    sample = make_sample(two_apps, n=10)
    assert len(sample) == 10
    assert sample.groupby(["app_name", "language"]).size().tolist() == [3, 3, 2, 2]
    assert (sample["human_category"] == "").all()


def test_by_version_table(reviews):
    df = _labeled(reviews).assign(app_version=["1.0"] * 30 + ["1.1"] * 15)
    t = an.by_version(df, min_reviews=10)
    assert list(t.index) == ["1.0", "1.1"] and t.loc["1.0", "reviews"] == 30
