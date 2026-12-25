"""Groq LLM structured feedback analyzer with strict Pydantic validation, retries, and rate-limit handling."""

from __future__ import annotations

import json
import logging
import time
from typing import Optional

import httpx
from pydantic import ValidationError

from app.config import Settings, redact_secrets
from app.models import AnalysisResult, FeedbackRecord

logger = logging.getLogger(__name__)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

SYSTEM_PROMPT = """You are a precise product feedback analyst.
Analyze a single customer feedback item and return ONLY a valid JSON object matching this exact schema:
{
  "sentiment": "positive" | "neutral" | "negative",
  "sentiment_score": <float between -1.0 and 1.0>,
  "confidence": <float between 0.0 and 1.0>,
  "uncertainty_reason": <string or null if confidence >= 0.8>,
  "topics": [<1 to 5 short lowercase topic strings>],
  "pain_points": [<0 to 5 short lowercase pain point strings>],
  "feature_requests": [<0 to 5 short lowercase feature request strings>],
  "product_category": <short lowercase category string, e.g. "checkout", "billing", "mobile", "performance", "auth", "onboarding", "general">
}

Rules:
- Base your output strictly on the provided feedback text. Do not invent facts or numbers.
- If the feedback is ambiguous, mixed, sarcastic, or very short, lower "confidence" (< 0.75) and explain why in "uncertainty_reason".
- Return valid JSON only. No markdown fences or extra commentary."""


class LLMNotConfiguredError(RuntimeError):
    """Raised when GROQ_API_KEY is missing."""


class LLMAnalysisError(RuntimeError):
    """Raised when Groq analysis fails after bounded retries."""


class GroqFeedbackAnalyzer:
    """Client for Groq structured feedback analysis with bounded retries and timeouts."""

    def __init__(self, settings: Settings, http_client: Optional[httpx.Client] = None) -> None:
        self._settings = settings
        self._external_client = http_client

    def analyze(self, record: FeedbackRecord) -> AnalysisResult:
        """Analyze a single FeedbackRecord using Groq and validate strictly with Pydantic."""
        if not self._settings.groq_configured:
            raise LLMNotConfiguredError(
                "GROQ_API_KEY is not configured in backend/.env. Set GROQ_API_KEY to run AI analysis."
            )

        user_prompt = (
            f"Feedback ID: {record.feedback_id}\n"
            f"Date: {record.date}\n"
            f"Source: {record.source}\n"
            f"Provided Category: {record.product_category}\n"
            f"Feedback Text: {record.feedback_text}"
        )

        payload = {
            "model": self._settings.groq_model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._settings.groq_api_key}",
            "Content-Type": "application/json",
        }

        last_error: Optional[str] = None
        max_attempts = max(1, self._settings.max_retries)

        for attempt in range(1, max_attempts + 1):
            try:
                response = self._post_chat(payload, headers)
                if response.status_code == 429 or response.status_code >= 500:
                    retry_after = self._parse_retry_after(response.headers.get("Retry-After"))
                    last_error = f"Groq API returned HTTP {response.status_code}"
                    if attempt < max_attempts:
                        time.sleep(retry_after if retry_after is not None else min(2**attempt, 8))
                        continue
                    raise LLMAnalysisError(last_error)

                if response.status_code >= 400:
                    detail = ""
                    try:
                        err_msg = response.json().get("error", {}).get("message", "")
                        if err_msg:
                            detail = f": {redact_secrets(str(err_msg)[:200], self._settings)}"
                    except Exception:
                        pass
                    raise LLMAnalysisError(f"Groq API rejected request with HTTP {response.status_code}{detail}")

                data = response.json()
                content = data["choices"][0]["message"]["content"]
                return self._parse_and_validate(content)

            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = redact_secrets(f"Groq network error: {type(exc).__name__}", self._settings)
                logger.warning("Groq attempt %d/%d failed: %s", attempt, max_attempts, last_error)
                if attempt < max_attempts:
                    time.sleep(min(2**attempt, 8))
                    continue
                raise LLMAnalysisError(last_error) from exc
            except (KeyError, IndexError, TypeError, json.JSONDecodeError, ValidationError) as exc:
                last_error = f"Invalid structured output from Groq: {type(exc).__name__}"
                logger.warning("Groq schema validation failed on attempt %d/%d: %s", attempt, max_attempts, last_error)
                if attempt < max_attempts:
                    time.sleep(1.0)
                    continue
                raise LLMAnalysisError(last_error) from exc

        raise LLMAnalysisError(last_error or "Groq analysis failed")

    def _post_chat(self, payload: dict, headers: dict) -> httpx.Response:
        if self._external_client is not None:
            return self._external_client.post(
                GROQ_CHAT_URL,
                json=payload,
                headers=headers,
                timeout=self._settings.request_timeout_seconds,
            )
        with httpx.Client(timeout=self._settings.request_timeout_seconds) as client:
            return client.post(GROQ_CHAT_URL, json=payload, headers=headers)

    @staticmethod
    def _parse_and_validate(raw_content: str) -> AnalysisResult:
        cleaned = raw_content.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
        parsed = json.loads(cleaned)
        return AnalysisResult.model_validate(parsed)

    @staticmethod
    def _parse_retry_after(header_value: Optional[str]) -> Optional[float]:
        if not header_value:
            return None
        try:
            seconds = float(header_value)
            return max(0.5, min(seconds, 15.0))
        except ValueError:
            return None
