"""Tests for Groq schema validation, retry/redaction, and Hindsight memory deduplication."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from app.config import Settings, redact_secrets
from app.hindsight_service import HindsightService, deduplicate_memories
from app.llm_analyzer import GroqFeedbackAnalyzer, LLMAnalysisError, LLMNotConfiguredError
from app.models import FeedbackRecord, HindsightMemoryItem


def _make_settings(tmp_path: Path, groq_key: str = "gsk_test_secret_123456") -> Settings:
    return Settings(
        hindsight_api_url="https://api.hindsight.ai",
        hindsight_api_key="hsk_test_secret_123456",
        hindsight_bank_id="feedback-synthesizer",
        groq_api_key=groq_key,
        groq_model="llama-3.3-70b-versatile",
        database_path=tmp_path / "test.db",
        max_upload_bytes=1024 * 1024,
        request_timeout_seconds=5.0,
        max_retries=2,
        pii_salt="test-salt-value",
        cors_origins=("http://localhost:5173",),
    )


def _sample_record() -> FeedbackRecord:
    return FeedbackRecord(
        feedback_id="fb_abc123",
        customer_ref="cust_1234567890ab",
        feedback_text="Checkout freezes when I apply a promo code.",
        date="2026-12-15",
        source="support_ticket",
        product_category="checkout",
        is_demo=False,
        created_at="2026-12-15T10:00:00+00:00",
    )


def test_secret_redaction(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    raw = "Failed with key gsk_test_secret_123456 and hsk_test_secret_123456"
    redacted = redact_secrets(raw, cfg)
    assert "gsk_test_secret_123456" not in redacted
    assert "hsk_test_secret_123456" not in redacted
    assert "[REDACTED]" in redacted


def test_groq_missing_key_raises_config_error(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, groq_key="")
    analyzer = GroqFeedbackAnalyzer(cfg)
    with pytest.raises(LLMNotConfiguredError):
        analyzer.analyze(_sample_record())


def test_groq_retries_on_429_and_validates_schema(tmp_path: Path) -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0.5"}, json={"error": "rate_limit"})
        body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "sentiment": "negative",
                                "sentiment_score": -0.85,
                                "confidence": 0.92,
                                "uncertainty_reason": None,
                                "topics": ["checkout", "promo codes"],
                                "pain_points": ["checkout freeze on promo code"],
                                "feature_requests": [],
                                "product_category": "checkout",
                            }
                        )
                    }
                }
            ]
        }
        return httpx.Response(200, json=body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    analyzer = GroqFeedbackAnalyzer(_make_settings(tmp_path), http_client=client)
    result = analyzer.analyze(_sample_record())

    assert attempts["count"] == 2
    assert result.sentiment == "negative"
    assert result.confidence == 0.92
    assert "checkout freeze on promo code" in result.pain_points


def test_groq_rejects_invalid_schema_after_retries(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"sentiment": "unknown_value"}'}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    analyzer = GroqFeedbackAnalyzer(_make_settings(tmp_path), http_client=client)
    with pytest.raises(LLMAnalysisError, match="Invalid structured output"):
        analyzer.analyze(_sample_record())


def test_groq_404_surfaces_safe_error_without_secret(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": {"message": "Model not found for key gsk_test_secret_123456"}},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    analyzer = GroqFeedbackAnalyzer(_make_settings(tmp_path), http_client=client)
    with pytest.raises(LLMAnalysisError) as exc_info:
        analyzer.analyze(_sample_record())
    assert "HTTP 404" in str(exc_info.value)
    assert "gsk_test_secret_123456" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_hindsight_deduplicate_memories_and_close_lifecycle(tmp_path: Path) -> None:
    items = [
        HindsightMemoryItem(text="The checkout page freezes when applying discount coupons. | When: 2026-12-15"),
        HindsightMemoryItem(text="The checkout page freezes when applying discount coupons."),
        HindsightMemoryItem(text="The customer wants a smoother checkout experience. | Involving: customer"),
        HindsightMemoryItem(text="The customer wants a smoother checkout experience."),
    ]
    deduped = deduplicate_memories(items)
    assert len(deduped) == 2

    closed_count = {"n": 0}

    class FakeRecallResult:
        results = [type("Mem", (), {"text": i.text, "metadata": {"source": "ticket"}})() for i in items]

    class FakeClient:
        def recall(self, bank_id: str, query: str):
            return FakeRecallResult()

        def close(self):
            closed_count["n"] += 1

    service = HindsightService(_make_settings(tmp_path), client_factory=lambda: FakeClient())
    recalled = service.recall_context("checkout freeze")
    assert len(recalled) == 2
    assert closed_count["n"] == 1
