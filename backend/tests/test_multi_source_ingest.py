"""Tests for public feedback form submission, external REST API auth, and multi-source filtering."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.hindsight_service import HindsightService
from app.llm_analyzer import GroqFeedbackAnalyzer
from app.main import app, get_analyzer, get_hindsight, get_settings


def _test_settings(tmp_path: Path, ingest_key: str = "") -> Settings:
    return Settings(
        hindsight_api_url="https://api.hindsight.ai",
        hindsight_api_key="hsk_secret_do_not_leak",
        hindsight_bank_id="feedback-synthesizer",
        groq_api_key="gsk_secret_do_not_leak",
        groq_model="openai/gpt-oss-20b",
        database_path=tmp_path / "multi_source.db",
        max_upload_bytes=1024 * 1024,
        request_timeout_seconds=5.0,
        max_retries=1,
        pii_salt="multi-source-salt",
        ingest_api_key=ingest_key,
        cors_origins=("http://localhost:5173",),
    )


def _mock_analyzer(settings: Settings, call_counter: dict[str, int]) -> GroqFeedbackAnalyzer:
    def handler(request: httpx.Request) -> httpx.Response:
        call_counter["groq"] += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "sentiment": "negative",
                                    "sentiment_score": -0.6,
                                    "confidence": 0.91,
                                    "uncertainty_reason": None,
                                    "topics": ["export"],
                                    "pain_points": ["csv export timeout"],
                                    "feature_requests": [],
                                    "product_category": "export",
                                }
                            )
                        }
                    }
                ]
            },
        )

    return GroqFeedbackAnalyzer(settings, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def _mock_hindsight(settings: Settings, call_counter: dict[str, int]) -> HindsightService:
    class FakeClient:
        def retain(self, **kwargs):
            call_counter["hindsight"] += 1
            return None

        def close(self):
            return None

    return HindsightService(settings, client_factory=lambda: FakeClient())


def test_public_form_submit_dedup_and_source_filter(tmp_path: Path) -> None:
    cfg = _test_settings(tmp_path)
    calls = {"groq": 0, "hindsight": 0}
    app.dependency_overrides[get_settings] = lambda: cfg
    app.dependency_overrides[get_analyzer] = lambda: _mock_analyzer(cfg, calls)
    app.dependency_overrides[get_hindsight] = lambda: _mock_hindsight(cfg, calls)

    try:
        client = TestClient(app)
        payload = {
            "feedback_text": "CSV export times out on large tables",
            "customer_id": "dana@example.com",
            "product_category": "export",
        }
        r1 = client.post("/api/feedback/submit", json=payload)
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["status"] == "ingested"
        assert d1["source"] == "public_form"
        assert d1["analyzed"] is True
        assert d1["hindsight_retained"] is True
        assert "dana@example.com" not in d1["customer_ref"]
        assert calls == {"groq": 1, "hindsight": 1}

        # Re-submitting identical feedback must deduplicate without calling Groq or Hindsight again
        r2 = client.post("/api/feedback/submit", json=payload)
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
        assert d2["status"] == "duplicate"
        assert calls == {"groq": 1, "hindsight": 1}

        # Filter by source=public_form
        listed = client.get("/api/feedback?source=public_form")
        assert listed.status_code == 200
        assert listed.json()["total"] == 1
        assert listed.json()["items"][0]["source"] == "public_form"
    finally:
        app.dependency_overrides.clear()


def test_external_rest_api_enforces_api_key_when_configured(tmp_path: Path) -> None:
    cfg = _test_settings(tmp_path, ingest_key="ingest_secret_key_999")
    calls = {"groq": 0, "hindsight": 0}
    app.dependency_overrides[get_settings] = lambda: cfg
    app.dependency_overrides[get_analyzer] = lambda: _mock_analyzer(cfg, calls)
    app.dependency_overrides[get_hindsight] = lambda: _mock_hindsight(cfg, calls)

    try:
        client = TestClient(app)
        body = {
            "feedback_text": "In-app widget fails to attach screenshot",
            "source": "web_widget",
            "customer_id": "user_88",
            "product_category": "mobile",
        }

        missing = client.post("/api/v1/feedback", json=body)
        assert missing.status_code == 401

        wrong = client.post("/api/v1/feedback", json=body, headers={"X-API-Key": "wrong_key"})
        assert wrong.status_code == 401

        ok = client.post("/api/v1/feedback", json=body, headers={"X-API-Key": "ingest_secret_key_999"})
        assert ok.status_code == 200, ok.text
        data = ok.json()
        assert data["status"] == "ingested"
        assert data["source"] == "web_widget"
        assert data["analyzed"] is True
        assert data["hindsight_retained"] is True
        assert "ingest_secret_key_999" not in ok.text
    finally:
        app.dependency_overrides.clear()
