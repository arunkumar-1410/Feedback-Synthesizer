"""Tests for CSV ingestion adapter, PII pseudonymization, idempotency, and SQLite pagination."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from app.adapters import AdapterValidationError, CSVFeedbackAdapter
from app.database import FeedbackRepository
from app.models import AnalysisResult, FeedbackIn


def test_csv_adapter_rejects_non_csv_and_oversized() -> None:
    with pytest.raises(AdapterValidationError, match="Only .csv"):
        CSVFeedbackAdapter.validate_upload_metadata("notes.txt", "text/plain", 100, 1024)

    with pytest.raises(AdapterValidationError, match="maximum allowed size"):
        CSVFeedbackAdapter.validate_upload_metadata("data.csv", "text/csv", 2048, 1024)


def test_csv_adapter_streaming_and_row_validation() -> None:
    csv_data = (
        "feedback_text,date,source,customer_id,product_category\n"
        "Checkout freezes on coupon apply,2026-12-01,support_ticket,alice@example.com,checkout\n"
        "Bad date row,not-a-date,app_store,bob@example.com,mobile\n"
        "Great onboarding flow!,2026-12-02,survey,carol@example.com,\n"
    ).encode("utf-8")

    adapter = CSVFeedbackAdapter(io.BytesIO(csv_data), is_demo=True)
    rows = list(adapter.iter_items())

    assert len(rows) == 3
    assert isinstance(rows[0][1], FeedbackIn)
    assert rows[0][1].product_category == "checkout"
    assert rows[0][1].is_demo is True
    assert isinstance(rows[1][1], str)
    assert "date" in rows[1][1]
    assert isinstance(rows[2][1], FeedbackIn)
    assert rows[2][1].product_category == "general"


def test_idempotent_ingestion_and_pii_pseudonymization(tmp_path: Path) -> None:
    repo = FeedbackRepository(tmp_path / "test.db", pii_salt="unit-test-salt")
    items = [
        FeedbackIn(
            feedback_text="Checkout freezes when applying coupon",
            date="2026-12-01",
            source="support_ticket",
            customer_id="alice@example.com",
            product_category="checkout",
        ),
        FeedbackIn(
            feedback_text="Dark mode is missing in settings",
            date="2026-12-02",
            source="app_review",
            customer_id="bob@example.com",
            product_category="mobile",
        ),
    ]

    inserted_1, skipped_1 = repo.insert_feedback_batch(items)
    assert len(inserted_1) == 2
    assert skipped_1 == 0

    # Re-ingesting identical items must skip all duplicates
    inserted_2, skipped_2 = repo.insert_feedback_batch(items)
    assert len(inserted_2) == 0
    assert skipped_2 == 2

    records, total = repo.list_feedback(page=1, page_size=10)
    assert total == 2
    for rec in records:
        assert rec.customer_ref.startswith("cust_")
        assert "alice@example.com" not in rec.customer_ref
        assert "bob@example.com" not in rec.customer_ref


def test_pagination_and_analysis_caching(tmp_path: Path) -> None:
    repo = FeedbackRepository(tmp_path / "test_pag.db")
    items = [
        FeedbackIn(
            feedback_text=f"Feedback item number {i}",
            date=f"2026-12-{10 + i:02d}",
            source="survey",
            customer_id=f"user-{i}",
            product_category="general",
        )
        for i in range(1, 6)
    ]
    inserted_ids, _ = repo.insert_feedback_batch(items)
    assert len(repo.get_unanalyzed_feedback(limit=10)) == 5

    repo.save_analysis(
        inserted_ids[0],
        AnalysisResult(
            sentiment="negative",
            sentiment_score=-0.7,
            confidence=0.9,
            topics=["latency"],
            pain_points=["slow load"],
            feature_requests=[],
            product_category="performance",
        ),
        model_name="llama-3.3-70b-versatile",
    )
    assert len(repo.get_unanalyzed_feedback(limit=10)) == 4

    page1, total = repo.list_feedback(page=1, page_size=2)
    assert total == 5
    assert len(page1) == 2
    assert repo.compute_total_pages(total, 2) == 3
