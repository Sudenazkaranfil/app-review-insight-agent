"""Week-over-week stats, spike detection and the Slack payload (no network)."""
import json

import pandas as pd

from src import analytics as an
from src.notify import build_message, find_spikes, post_to_slack


def _week_data(neg_prev: int, neg_cur: int, n: int = 30, lang: str = "tr") -> pd.DataFrame:
    """n reviews in the previous week and n in the current week, with given negative counts."""
    end = pd.Timestamp("2026-12-01")
    rows = []
    for period, neg, offset in [("prev", neg_prev, 10), ("cur", neg_cur, 2)]:
        for i in range(n):
            bad = i < neg
            rows.append({"app_name": "Game", "language": lang, "review_id": f"{period}{lang}{i}",
                         "date": end - pd.Timedelta(days=offset, hours=i), "rating": 1 if bad else 5,
                         "sentiment": "negative" if bad else "positive",
                         "category": "complaint" if bad else "praise", "severity": "medium" if bad else None,
                         "topics": ["ads"] if bad else [], "text": "t", "summary_en": "s", "thumbs_up": 0})
    return pd.DataFrame(rows)


def test_week_over_week_splits_periods():
    wow = an.week_over_week(_week_data(neg_prev=6, neg_cur=15))
    assert wow["previous"]["n"] == 30 and wow["current"]["n"] == 30
    assert round(wow["previous"]["pct_negative"], 2) == 0.2 and wow["current"]["pct_negative"] == 0.5


def test_spike_detected_when_negative_share_jumps():
    spikes = find_spikes(an.week_over_week(_week_data(neg_prev=6, neg_cur=15)))
    assert spikes == ["negative reviews up from 20% to 50%"]


def test_no_spike_on_small_samples():
    assert find_spikes(an.week_over_week(_week_data(neg_prev=1, neg_cur=8, n=10))) == []


def test_language_mix_does_not_create_fake_trend():
    # Same negative rate per language in both weeks, but the language mix shifts:
    # pooled numbers would show a fake drop; per-language sections must show no spike.
    tr = _week_data(neg_prev=15, neg_cur=15, lang="tr")
    en = _week_data(neg_prev=0, neg_cur=0, lang="en")
    en = en[en["review_id"].str.startswith("cur")]  # English only in the current week
    payload = build_message(pd.concat([tr, en]))
    text = payload["blocks"][1]["text"]["text"]
    assert "Spike" not in text and "[tr] negative 50% (+0 pp)" in text


def test_post_to_slack_sends_json(monkeypatch):
    sent = {}

    class Resp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout):
        sent["body"] = json.loads(req.data)
        sent["url"] = req.full_url
        return Resp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    post_to_slack({"text": "hi"}, "https://hooks.slack.com/services/T/B/X")
    assert sent["body"] == {"text": "hi"} and sent["url"].startswith("https://hooks.slack.com")
