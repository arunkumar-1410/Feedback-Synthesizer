"""Tests for deterministic analytics, equivalent-window trends, recommendations, and API endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.analytics import build_recommendations, compute_overview, compute_trends
from app.config import Settings
from app.main import app, get_settings
from app.models import AnalysisResult, FeedbackRecord


def _make_analyzed_record(
    idx: int,
    date_str: str,
    sentiment: str,
    pain_points: list[str],
    category: str = "checkout",
    is_demo: bool = True,
) -> FeedbackRecord:
    return FeedbackRecord(
        feedback_id=f"fb_{idx:04d}",
        customer_ref=f"cust_{idx:04d}",
        feedback_text=f"Sample feedback {idx} about {category}",
        date=date_str,
        source="support_ticket",
        product_category=category,
        is_demo=is_demo,
        created_at="2026-12-15T00:00:00+00:00",
        analysis=AnalysisResult(
            sentiment=sentiment,  # type: ignore[arg-type]
            sentiment_score=-0.7 if sentiment == "negative" else 0.7,
            confidence=0.9,
            topics=[category],
            pain_points=pain_points,
            feature_requests=[],
            product_category=category,
        ),
        hindsight_retained=True,
    )


def test_deterministic_overview_and_trends_with_low_data_warning() -> None:
    records = [
        _make_analyzed_record(1, "2026-12-15", "negative", ["coupon freeze"]),
        _make_analyzed_record(2, "2026-12-14", "negative", ["coupon freeze"]),
        _make_analyzed_record(3, "2026-12-13", "positive", []),
        _make_analyzed_record(4, "2026-11-25", "positive", []),
    ]

    overview = compute_overview(records)
    assert overview.total_feedback == 4
    assert overview.analyzed_count == 4
    assert overview.demo_count == 4
    assert overview.sentiment.negative == 2
    assert overview.sentiment.negative_pct == 50.0
    assert "demo" in overview.data_notice.lower()

    trends = compute_trends(records, window_days=14)
    assert trends.sample_size_current == 3
    assert trends.sample_size_previous == 1
    assert trends.low_data_warning is True
    assert trends.low_data_message is not None
    assert "correlation does not imply causation" in trends.methodology_note.lower()


def test_evidence_backed_recommendations_exact_counts() -> None:
    records = [
        _make_analyzed_record(1, "2026-12-15", "negative", ["coupon freeze"]),
        _make_analyzed_record(2, "2026-12-14", "negative", ["coupon freeze"]),
        _make_analyzed_record(3, "2026-12-13", "negative", ["slow search"], category="search"),
    ]
    recs = build_recommendations(records, hindsight_service=None)
    assert recs.total_feedback_evaluated == 3
    assert len(recs.recommendations) == 2
    top = recs.recommendations[0]
    assert top.supporting_count == 2
    assert len(top.supporting_feedback_ids) == 2
    assert top.priority == "high"
    assert len(top.supporting_quotes) == 2


def test_fastapi_upload_and_health_endpoints(tmp_path: Path) -> None:
    test_settings = Settings(
        hindsight_api_url="https://api.hindsight.ai",
        hindsight_api_key="hsk_secret_do_not_leak",
        hindsight_bank_id="feedback-synthesizer",
        groq_api_key="",
        groq_model="llama-3.3-70b-versatile",
        database_path=tmp_path / "api_test.db",
        max_upload_bytes=1024 * 1024,
        request_timeout_seconds=5.0,
        max_retries=2,
        pii_salt="test-salt",
        cors_origins=("http://localhost:5173",),
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    try:
        client = TestClient(app)
        health = client.get("/api/health")
        assert health.status_code == 200
        health_json = health.json()
        assert health_json["status"] == "ok"
        assert "hsk_secret_do_not_leak" not in health.text

        csv_bytes = (
            b"feedback_text,date,source,customer_id,product_category\n"
            b"App crashes on export,2026-12-15,app_review,user1@test.com,export\n"
        )
        upload1 = client.post(
            "/api/feedback/upload",
            files={"file": ("demo.csv", csv_bytes, "text/csv")},
            data={"is_demo": "true"},
        )
        assert upload1.status_code == 200
        assert upload1.json()["inserted_count"] == 1
        assert upload1.json()["skipped_duplicates"] == 0

        # Re-upload same CSV -> idempotent skip
        upload2 = client.post(
            "/api/feedback/upload",
            files={"file": ("demo.csv", csv_bytes, "text/csv")},
            data={"is_demo": "true"},
        )
        assert upload2.status_code == 200
        assert upload2.json()["inserted_count"] == 0
        assert upload2.json()["skipped_duplicates"] == 1

        overview = client.get("/api/analytics/overview")
        assert overview.status_code == 200
        assert overview.json()["total_feedback"] == 1
        assert overview.json()["demo_count"] == 1
    finally:
        app.dependency_overrides.clear()
