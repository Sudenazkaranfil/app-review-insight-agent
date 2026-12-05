"""Pydantic schemas for the LLM's structured output, plus parsing/validation helpers."""
from __future__ import annotations

import json
from enum import Enum

from pydantic import BaseModel, Field, TypeAdapter, field_validator, model_validator


class Category(str, Enum):
    bug = "bug"
    feature_request = "feature_request"
    complaint = "complaint"
    praise = "praise"
    other = "other"


class Topic(str, Enum):
    performance = "performance"
    crashes = "crashes"
    matchmaking = "matchmaking"
    cheating = "cheating"
    ads = "ads"
    monetization = "monetization"
    controls = "controls"
    graphics = "graphics"
    servers_lag = "servers_lag"
    updates = "updates"
    content = "content"
    other = "other"


class Sentiment(str, Enum):
    positive = "positive"
    neutral = "neutral"
    negative = "negative"


class Severity(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


CATEGORIES = [c.value for c in Category]
TOPICS = [t.value for t in Topic]
SENTIMENTS = [s.value for s in Sentiment]
SEVERITY_CATEGORIES = {Category.bug, Category.complaint}


class ReviewLabel(BaseModel):
    """The labels the LLM must return for one review."""

    review_id: str
    category: Category
    topics: list[Topic] = Field(default_factory=list)
    sentiment: Sentiment
    severity: Severity | None = None
    summary_en: str

    @field_validator("topics", mode="before")
    @classmethod
    def _clean_topics(cls, v: object) -> list[str]:
        """Map unknown topics to 'other' and drop duplicates instead of failing the batch."""
        if v is None:
            return []
        out: list[str] = []
        for t in v if isinstance(v, list) else [v]:
            t = str(t).strip().lower()
            t = t if t in TOPICS else "other"
            if t not in out:
                out.append(t)
        return out

    @model_validator(mode="after")
    def _severity_only_for_problems(self) -> "ReviewLabel":
        """Severity only makes sense for bugs/complaints; null it out otherwise."""
        if self.category not in SEVERITY_CATEGORIES:
            self.severity = None
        return self


_LABEL_LIST = TypeAdapter(list[ReviewLabel])


def parse_batch_response(text: str, expected_ids: list[str]) -> list[ReviewLabel]:
    """Parse and validate the LLM's JSON answer for one batch.

    - Strips ```json fences if the model added them.
    - Validates every object against ReviewLabel (raises pydantic.ValidationError).
    - Keeps only labels whose review_id was actually in the batch (drops hallucinated ids).
    Missing ids are not an error: they simply stay unclassified and are retried next run.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned[cleaned.find("\n") + 1:] if "\n" in cleaned else cleaned
    data = json.loads(cleaned)
    if isinstance(data, dict):  # tolerate {"reviews": [...]}
        data = next((v for v in data.values() if isinstance(v, list)), [data])
    labels = _LABEL_LIST.validate_python(data)
    wanted = set(expected_ids)
    seen: set[str] = set()
    result = []
    for label in labels:
        if label.review_id in wanted and label.review_id not in seen:
            seen.add(label.review_id)
            result.append(label)
    return result
