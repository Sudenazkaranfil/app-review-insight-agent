"""Thin LLM client layer so the rest of the code (and the tests) don't depend on Gemini directly."""
from __future__ import annotations

import logging
import time
from typing import Protocol

from src.config import get_api_key, get_model_name

logger = logging.getLogger(__name__)


class LLMClient(Protocol):
    """Anything that turns a prompt into a JSON string. Tests use a fake implementation."""

    def generate_json(self, prompt: str, response_schema: object | None = None) -> str: ...

    def generate_text(self, prompt: str) -> str: ...


class GeminiClient:
    """Google Gemini via the google-genai SDK, with JSON mode and simple client-side throttling."""

    def __init__(self, model: str | None = None, min_interval_s: float = 6.5,
                 timeout_s: int = 120) -> None:
        from google import genai  # imported lazily so tests don't need the SDK configured
        from google.genai import types

        self.model = model or get_model_name()
        # A request that hangs longer than this raises, and the caller's retry logic takes over.
        self._client = genai.Client(api_key=get_api_key(),
                                    http_options=types.HttpOptions(timeout=timeout_s * 1000))
        # Free tier allows ~10 requests/minute; spacing requests avoids most 429s up front.
        self.min_interval_s = min_interval_s
        self._last_call = 0.0

    def _throttle(self) -> None:
        wait = self.min_interval_s - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def generate_json(self, prompt: str, response_schema: object | None = None) -> str:
        from google.genai import types

        self._throttle()
        config = types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=response_schema,
        )
        resp = self._client.models.generate_content(model=self.model, contents=prompt, config=config)
        return resp.text or ""

    def generate_text(self, prompt: str) -> str:
        from google.genai import types

        self._throttle()
        config = types.GenerateContentConfig(temperature=0.3)
        resp = self._client.models.generate_content(model=self.model, contents=prompt, config=config)
        return resp.text or ""
