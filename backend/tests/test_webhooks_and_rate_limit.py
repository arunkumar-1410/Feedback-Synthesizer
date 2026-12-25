"""Tests for Phase 2 live webhooks (Zendesk, Typeform), X-API-Key auth, and rate limiting."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.hindsight_service import HindsightService
from app.llm_analyzer import GroqFeedbackAnalyzer
from app.main import app, get_analyzer, get_hindsight, get_rate_limiter, get_settings
from app.rate_limiter import SlidingWindowRateLimiter


def _settings(tmp_path: Path, ingest_key: str = "ingest_secret_phase2", max_req: int = 30) -> Settings:
    return Settings(
        hindsight_api_url="https://api.hindsight.ai",
        hindsight_api_key="hsk_secret_do_not_leak",
        hindsight_bank_id="feedback-synthesizer",
        groq_api_key="gsk_secret_do_not_leak",
        groq_model="openai/gpt-oss-20b",
        database_path=tmp_path / "webhooks_test.db",
        max_upload_bytes=1024 * 1024,
        request_timeout_seconds=5.0,
        max_retries=1,
        pii_salt="phase2-salt",
        cors_origins=("http://localhost:5173",),
        ingest_api_key=ingest_key,
        rate_limit_requests=max_req,
        rate_limit_window_seconds=60,
    )


def _mock_analyzer(settings: Settings, calls: dict[str, int]) -> GroqFeedbackAnalyzer:
    def handler(request: httpx.Request) -> httpx.Response:
        calls["groq"] += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "sentiment": "negative",
                                    "sentiment_score": -0.7,
                                    "confidence": 0.9,
                                    "uncertainty_reason": None,
                                    "topics": ["checkout"],
                                    "pain_points": ["checkout hang"],
                                    "feature_requests": [],
                                    "product_category": "checkout",
                                }
                            )
                        }
                    }
                ]
            },
        )

    return GroqFeedbackAnalyzer(settings, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def _mock_hindsight(settings: Settings, calls: dict[str, int]) -> HindsightService:
    class FakeClient:
        def retain(self, **kwargs):
            calls["hindsight"] += 1
            return None

        def recall(self, **kwargs):
            return type("R", (), {"results": []})()

        def close(self):
            return None

    return HindsightService(settings, client_factory=lambda: FakeClient())


def test_zendesk_webhook_auth_normalization_and_dedup(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    calls = {"groq": 0, "hindsight": 0}
    limiter = SlidingWindowRateLimiter(max_requests=30, window_seconds=60)

    app.dependency_overrides[get_settings] = lambda: cfg
    app.dependency_overrides[get_analyzer] = lambda: _mock_analyzer(cfg, calls)
    app.dependency_overrides[get_hindsight] = lambda: _mock_hindsight(cfg, calls)
    app.dependency_overrides[get_rate_limiter] = lambda: limiter

    try:
        client = TestClient(app)
        payload = {
            "ticket": {
                "id": 1042,
                "subject": "Checkout hang",
                "description": "Coupon freezes Safari on checkout",
                "created_at": "2026-12-25T10:00:00Z",
                "requester": {"email": "cust@acme.com"},
                "tags": ["checkout"],
            }
        }

        assert client.post("/api/v1/webhooks/zendesk", json=payload).status_code == 401
        assert client.post("/api/v1/webhooks/zendesk", json=payload, headers={"X-API-Key": "bad"}).status_code == 401

        r1 = client.post("/api/v1/webhooks/zendesk", json=payload, headers={"X-API-Key": "ingest_secret_phase2"})
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["status"] == "ingested"
        assert d1["source"] == "zendesk"
        assert d1["product_category"] == "checkout"
        assert d1["analyzed"] is True
        assert d1["hindsight_retained"] is True
        assert "cust@acme.com" not in d1["customer_ref"]
        assert "ingest_secret_phase2" not in r1.text

        # Duplicate webhook suppression
        r2 = client.post("/api/v1/webhooks/zendesk", json=payload, headers={"X-API-Key": "ingest_secret_phase2"})
        assert r2.status_code == 200
        assert r2.json()["status"] == "duplicate"
        assert calls == {"groq": 1, "hindsight": 1}
    finally:
        app.dependency_overrides.clear()


def test_typeform_webhook_normalization_dedup_and_validation(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    calls = {"groq": 0, "hindsight": 0}
    limiter = SlidingWindowRateLimiter(max_requests=30, window_seconds=60)

    app.dependency_overrides[get_settings] = lambda: cfg
    app.dependency_overrides[get_analyzer] = lambda: _mock_analyzer(cfg, calls)
    app.dependency_overrides[get_hindsight] = lambda: _mock_hindsight(cfg, calls)
    app.dependency_overrides[get_rate_limiter] = lambda: limiter

    try:
        client = TestClient(app)
        payload = {
            "form_response": {
                "submitted_at": "2026-12-25T11:30:00Z",
                "hidden": {"customer_id": "tf_user_99", "product_category": "mobile"},
                "answers": [{"type": "text", "text": "Mobile app logs me out on tab switch"}],
            }
        }

        r1 = client.post("/api/v1/webhooks/typeform", json=payload, headers={"X-API-Key": "ingest_secret_phase2"})
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["status"] == "ingested"
        assert d1["source"] == "typeform"
        assert d1["product_category"] == "mobile"
        assert d1["analyzed"] is True
        assert d1["hindsight_retained"] is True
        assert "tf_user_99" not in d1["customer_ref"]

        # Duplicate suppression
        r2 = client.post("/api/v1/webhooks/typeform", json=payload, headers={"X-API-Key": "ingest_secret_phase2"})
        assert r2.status_code == 200
        assert r2.json()["status"] == "duplicate"
        assert calls == {"groq": 1, "hindsight": 1}

        # Invalid empty payload -> 422
        bad = client.post(
            "/api/v1/webhooks/typeform",
            json={"form_response": {"answers": []}},
            headers={"X-API-Key": "ingest_secret_phase2"},
        )
        assert bad.status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_rate_limiting_enforced_per_ip_and_key(tmp_path: Path) -> None:
    cfg = _settings(tmp_path, max_req=2)
    calls = {"groq": 0, "hindsight": 0}
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)

    app.dependency_overrides[get_settings] = lambda: cfg
    app.dependency_overrides[get_analyzer] = lambda: _mock_analyzer(cfg, calls)
    app.dependency_overrides[get_hindsight] = lambda: _mock_hindsight(cfg, calls)
    app.dependency_overrides[get_rate_limiter] = lambda: limiter

    try:
        client = TestClient(app)
        headers = {"X-API-Key": "ingest_secret_phase2"}
        for i in range(2):
            res = client.post(
                "/api/v1/feedback",
                json={
                    "feedback_text": f"Rate limit test message {i}",
                    "source": "web_widget",
                    "customer_id": f"rl_{i}",
                },
                headers=headers,
            )
            assert res.status_code == 200

        blocked = client.post(
            "/api/v1/feedback",
            json={
                "feedback_text": "Rate limit test message 3",
                "source": "web_widget",
                "customer_id": "rl_3",
            },
            headers=headers,
        )
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers
    finally:
        app.dependency_overrides.clear()
