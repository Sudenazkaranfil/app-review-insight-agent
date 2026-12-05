"""LLM-generated, clearly labeled suggestions for dev / product / marketing teams.

Results are cached by a hash of the prompt, so re-running the report on unchanged data
does not call the API again.
"""
from __future__ import annotations

import hashlib
import json
import logging

from src.config import DATA_DIR, PROMPTS_DIR
from src.llm import LLMClient

logger = logging.getLogger(__name__)

CACHE_PATH = DATA_DIR / "insights_cache.json"
AI_LABEL = "> 🤖 **AI-generated** by an LLM from the aggregated data above. Review before acting on it."


def build_data_block(app_name: str, stats: dict, categories: dict, topics: dict, issues: list[dict]) -> str:
    """Compact, factual input for the suggestions prompt."""
    lines = [
        f"Reviews analyzed: {stats['n']}, average rating {stats['avg_rating']:.2f}/5, "
        f"{stats['pct_negative']:.0%} negative, {stats['n_high']} high-severity problems.",
        f"Categories: {json.dumps(categories)}",
        f"Problem topics (bug/complaint reviews): {json.dumps(topics)}",
        "Top issues:",
    ]
    for i in issues:
        lines.append(f"- {i['issue']}: {i['reviews']} reviews ({i['high']} high severity); "
                     f"examples: " + " | ".join(e["summary_en"] for e in i["examples"]))
    return "\n".join(lines)


def generate_suggestions(app_name: str, data_block: str, client: LLMClient | None) -> str | None:
    """Return Markdown suggestions (cached); None if no client and nothing cached."""
    template = (PROMPTS_DIR / "suggestions.txt").read_text(encoding="utf-8")
    prompt = template.replace("{app_name}", app_name).replace("{data}", data_block)
    key = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    if key in cache:
        return cache[key]
    if client is None:
        return None
    try:
        text = client.generate_text(prompt).strip()
    except Exception as exc:  # noqa: BLE001 - the report is still useful without suggestions
        logger.error("Suggestion generation failed for %s: %s", app_name, exc)
        return None
    cache[key] = text
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return text
