"""Tests for Phase 3 Executive Summary Markdown export and Sentiment Spike Alerting."""

from __future__ import annotations

from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.database import FeedbackRepository
from app.main import app, get_settings
from app.models import AnalysisResult, FeedbackIn
from app.reports import detect_sentiment_spikes, dispatch_spike_alerts


def _settings(tmp_path: Path, webhook_url: str = "https://hooks.slack.com/services/T000/B000/secret_webhook_token") -> Settings:
    return Settings(
        hindsight_api_url="https://api.hindsight.ai",
        hindsight_api_key="hsk_secret_do_not_leak",
        hindsight_bank_id="feedback-synthesizer",
        groq_api_key="gsk_secret_do_not_leak",
        groq_model="openai/gpt-oss-20b",
        database_path=tmp_path / "phase3_test.db",
        max_upload_bytes=1024 * 1024,
        request_timeout_seconds=5.0,
        max_retries=1,
        pii_salt="phase3-salt",
        cors_origins=("http://localhost:5173",),
        alert_webhook_url=webhook_url,
        alert_negative_threshold_pct=60.0,
        alert_min_sample_size=5,
    )


def _seed_feedback(repo: FeedbackRepository, area: str, count: int, negative_count: int) -> None:
    items = [
        FeedbackIn(
            feedback_text=f"{area} issue feedback item {i}",
            date=f"2026-12-{10 + (i % 10):02d}",
            source="support_ticket",
            customer_id=f"alice_{area}_{i}@example.com",
            product_category=area,
        )
        for i in range(count)
    ]
    ids, _ = repo.insert_feedback_batch(items)
    for idx, fb_id in enumerate(ids):
        is_neg = idx < negative_count
        repo.save_analysis(
            fb_id,
            AnalysisResult(
                sentiment="negative" if is_neg else "positive",
                sentiment_score=-0.8 if is_neg else 0.8,
                confidence=0.92,
                topics=[area],
                pain_points=[f"{area} friction"] if is_neg else [],
                feature_requests=[],
                product_category=area,
            ),
            model_name="openai/gpt-oss-20b",
        )


def test_markdown_summary_deterministic_and_zero_pii(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    repo = FeedbackRepository(cfg.database_path, pii_salt=cfg.pii_salt)
    _seed_feedback(repo, "checkout", count=6, negative_count=4)

    app.dependency_overrides[get_settings] = lambda: cfg
    try:
        client = TestClient(app)
        res = client.get("/api/v1/reports/summary?format=markdown&window_days=14")
        assert res.status_code == 200
        assert "text/markdown" in res.headers["content-type"]
        body = res.text

        assert "**Total Feedback:** 6" in body
        assert "**Unique Customers:** 6" in body
        assert "**Negative:** 66.7% (n=4)" in body
        assert "correlation does not imply causation" in body.lower()
        # Zero PII or webhook secrets leaked
        assert "@example.com" not in body
        assert "secret_webhook_token" not in body
    finally:
        app.dependency_overrides.clear()


def test_sentiment_spike_threshold_and_webhook_dispatch(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    repo = FeedbackRepository(cfg.database_path, pii_salt=cfg.pii_salt)

    # mobile: 4/4 negative = 100%, but n=4 < min_sample_size=5 -> must NOT alert
    _seed_feedback(repo, "mobile", count=4, negative_count=4)
    # checkout: 4/5 negative = 80% >= 60% and n=5 >= 5 -> MUST alert
    _seed_feedback(repo, "checkout", count=5, negative_count=4)

    records = repo.get_all_records()
    spikes = detect_sentiment_spikes(records, threshold_pct=60.0, min_sample_size=5)
    assert len(spikes) == 1
    assert spikes[0]["product_area"] == "checkout"
    assert spikes[0]["negative_pct"] == 80.0

    posted: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        posted.append({"url": str(request.url), "body": request.content.decode("utf-8")})
        return httpx.Response(200, text="ok")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = dispatch_spike_alerts(records, cfg, http_client=client)
    assert result["dispatched"] is True
    assert len(posted) == 1
    assert "checkout" in posted[0]["body"]
    assert "80.0%" in posted[0]["body"]

    # Also verify GET /api/v1/alerts/spikes never leaks ALERT_WEBHOOK_URL
    app.dependency_overrides[get_settings] = lambda: cfg
    try:
        api = TestClient(app)
        resp = api.get("/api/v1/alerts/spikes")
        assert resp.status_code == 200
        assert resp.json()["webhook_configured"] is True
        assert len(resp.json()["spikes"]) == 1
        assert "secret_webhook_token" not in resp.text
    finally:
        app.dependency_overrides.clear()
