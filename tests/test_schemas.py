"""JSON parsing and Pydantic validation of the LLM output."""
import json

import pytest
from pydantic import ValidationError

from src.schemas import ReviewLabel, parse_batch_response


def _label(**overrides) -> dict:
    base = {"review_id": "a", "category": "bug", "topics": ["crashes"], "sentiment": "negative",
            "severity": "high", "summary_en": "Game crashes on start."}
    return base | overrides


def test_valid_batch_is_parsed():
    out = parse_batch_response(json.dumps([_label(), _label(review_id="b", category="praise",
                                                            sentiment="positive", severity=None)]), ["a", "b"])
    assert [l.review_id for l in out] == ["a", "b"]
    assert out[0].category.value == "bug"


def test_markdown_code_fence_is_stripped():
    text = "```json\n" + json.dumps([_label()]) + "\n```"
    assert len(parse_batch_response(text, ["a"])) == 1


def test_invalid_category_raises():
    with pytest.raises(ValidationError):
        parse_batch_response(json.dumps([_label(category="rant")]), ["a"])


def test_broken_json_raises():
    with pytest.raises(json.JSONDecodeError):
        parse_batch_response("[{oops", ["a"])


def test_unknown_topics_map_to_other_and_dedupe():
    label = ReviewLabel(**_label(topics=["Crashes", "weather", "lore", "crashes"]))
    assert [t.value for t in label.topics] == ["crashes", "other"]


def test_severity_removed_for_non_problem_categories():
    label = ReviewLabel(**_label(category="praise", sentiment="positive", severity="high"))
    assert label.severity is None


def test_hallucinated_and_duplicate_ids_are_dropped():
    data = [_label(), _label(), _label(review_id="zzz")]
    out = parse_batch_response(json.dumps(data), ["a", "b"])
    assert [l.review_id for l in out] == ["a"]  # 'b' missing -> retried on next run


def test_wrapped_object_is_accepted():
    assert len(parse_batch_response(json.dumps({"reviews": [_label()]}), ["a"])) == 1
