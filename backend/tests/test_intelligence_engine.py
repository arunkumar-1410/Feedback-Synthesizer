"""Regression tests for FeedbackIntelligenceEngine, theme deduplication, and reliability."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.database import FeedbackRepository
from app.hindsight_service import HindsightService
from app.intelligence import FeedbackIntelligenceEngine
from app.main import app, get_settings
from app.models import AnalysisResult, FeedbackIn


def _settings(tmp_path: Path, groq_key: str = "gsk_test_123456") -> Settings:
    return Settings(
        hindsight_api_url="https://api.hindsight.ai",
        hindsight_api_key="hsk_test_123456",
        hindsight_bank_id="feedback-synthesizer",
        groq_api_key=groq_key,
        groq_model="openai/gpt-oss-20b",
        database_path=tmp_path / "intel_test.db",
        max_upload_bytes=1024 * 1024,
        request_timeout_seconds=5.0,
        max_retries=1,
        pii_salt="intel-salt",
        cors_origins=("http://localhost:5173",),
    )


def _insert_and_analyze(
    repo: FeedbackRepository,
    text: str,
    customer: str,
    date_str: str,
    source: str = "public_form",
    category: str = "desktop",
    pain_point: str = "slowness",
) -> str:
    ids, _ = repo.insert_feedback_batch(
        [
            FeedbackIn(
                feedback_text=text,
                date=date_str,
                source=source,
                customer_id=customer,
                product_category=category,
            )
        ]
    )
    fb_id = ids[0]
    repo.save_analysis(
        fb_id,
        AnalysisResult(
            sentiment="negative",
            sentiment_score=-0.75,
            confidence=0.9,
            topics=[category, pain_point],
            pain_points=[pain_point],
            feature_requests=[],
            product_category=category,
        ),
        model_name="openai/gpt-oss-20b",
    )
    return fb_id


def test_unique_customers_not_double_counted_and_duplicate_links_prevented(tmp_path: Path) -> None:
    cfg = _settings(tmp_path, groq_key="")
    repo = FeedbackRepository(cfg.database_path, pii_salt=cfg.pii_salt)
    hs = HindsightService(cfg, client_factory=lambda: type("C", (), {"recall": lambda *a, **k: type("R", (), {"results": []})(), "close": lambda s: None})())
    engine = FeedbackIntelligenceEngine(cfg, repo, hs)

    fb1 = _insert_and_analyze(repo, "The desktop application becomes very slow.", "same_user@test.com", "2026-12-10")
    fb2 = _insert_and_analyze(repo, "The desktop application becomes slow after 2 hours.", "same_user@test.com", "2026-12-12")

    t1 = engine.connect_feedback(repo.get_feedback_by_id(fb1))
    t2 = engine.connect_feedback(repo.get_feedback_by_id(fb2))
    # Re-connecting fb2 must not create duplicate link
    t2_again = engine.connect_feedback(repo.get_feedback_by_id(fb2))

    assert t1 == t2 == t2_again
    themes = repo.list_issue_themes()
    assert len(themes) == 1
    assert themes[0].report_count == 2
    assert themes[0].unique_customers == 1  # Same customer_ref counted once!


def test_hindsight_failure_does_not_corrupt_db_and_strips_hallucinated_ids(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    repo = FeedbackRepository(cfg.database_path, pii_salt=cfg.pii_salt)

    class FailingHindsightClient:
        def recall(self, bank_id: str, query: str):
            raise RuntimeError("Hindsight 503 unavailable")

        def close(self):
            return None

    hs = HindsightService(cfg, client_factory=lambda: FailingHindsightClient())

    def groq_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "matched_theme_id": None,
                                    "proposed_theme_name": "Desktop Performance & Reliability",
                                    "product_area": "desktop",
                                    "theme_summary": "Users report slowness and freezing symptoms on desktop.",
                                    "link_status": "confirmed",
                                    "confidence": 0.88,
                                    "explanation": "Matches desktop performance symptoms without assuming one root cause.",
                                    "related_feedback_ids": ["fb_hallucinated_999"],
                                }
                            )
                        }
                    }
                ]
            },
        )

    engine = FeedbackIntelligenceEngine(
        cfg, repo, hs, http_client=httpx.Client(transport=httpx.MockTransport(groq_handler))
    )
    fb1 = _insert_and_analyze(repo, "Calls frequently freeze on desktop.", "cust_b@test.com", "2026-12-14")
    theme_id = engine.connect_feedback(repo.get_feedback_by_id(fb1))

    detail = repo.get_issue_theme_detail(theme_id)
    assert detail is not None
    theme, evidence = detail
    assert theme.status == "possible"  # Single isolated report cannot be confirmed
    assert evidence[0].related_feedback_ids == []  # Hallucinated ID stripped!


def test_empty_intelligence_endpoints_graceful(tmp_path: Path) -> None:
    cfg = _settings(tmp_path, groq_key="")
    app.dependency_overrides[get_settings] = lambda: cfg
    try:
        client = TestClient(app)
        res = client.get("/api/intelligence/themes")
        assert res.status_code == 200
        assert res.json()["total_themes"] == 0
        assert res.json()["themes"] == []

        not_found = client.get("/api/intelligence/themes/theme_nonexistent")
        assert not_found.status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_related_checkout_complaints_group_together(tmp_path: Path) -> None:
    cfg = _settings(tmp_path, groq_key="")
    repo = FeedbackRepository(cfg.database_path, pii_salt=cfg.pii_salt)
    hs = HindsightService(cfg, client_factory=lambda: type("C", (), {"recall": lambda *a, **k: type("R", (), {"results": []})(), "close": lambda s: None})())
    engine = FeedbackIntelligenceEngine(cfg, repo, hs)

    fb1 = _insert_and_analyze(repo, "The checkout page freezes when applying a discount coupon.", "c1@test.com", "2026-12-10", category="checkout")
    fb2 = _insert_and_analyze(repo, "Promo code box disappears when switching shipping address.", "c2@test.com", "2026-12-11", category="checkout")
    fb3 = _insert_and_analyze(repo, "Coupon field hangs and clears my cart.", "c3@test.com", "2026-12-12", category="checkout")

    t1 = engine.connect_feedback(repo.get_feedback_by_id(fb1))
    t2 = engine.connect_feedback(repo.get_feedback_by_id(fb2))
    t3 = engine.connect_feedback(repo.get_feedback_by_id(fb3))

    assert t1 == t2 == t3
    themes = repo.list_issue_themes()
    assert len(themes) == 1
    assert themes[0].unique_customers == 3
    assert themes[0].report_count == 3


def test_unrelated_billing_feedback_stays_separate(tmp_path: Path) -> None:
    cfg = _settings(tmp_path, groq_key="")
    repo = FeedbackRepository(cfg.database_path, pii_salt=cfg.pii_salt)
    hs = HindsightService(cfg, client_factory=lambda: type("C", (), {"recall": lambda *a, **k: type("R", (), {"results": []})(), "close": lambda s: None})())
    engine = FeedbackIntelligenceEngine(cfg, repo, hs)

    fb_charge = _insert_and_analyze(repo, "Billing page charged us twice on retry.", "b1@test.com", "2026-12-07", category="billing", pain_point="double charge")
    fb_vat = _insert_and_analyze(repo, "Billing receipts do not show our VAT tax ID on PDF.", "b2@test.com", "2026-12-08", category="billing", pain_point="missing vat id")

    # Positive praise must also stay separate
    ids, _ = repo.insert_feedback_batch([
        FeedbackIn(
            feedback_text="Love the new instant invoice PDF export.",
            date="2026-12-09",
            source="survey",
            customer_id="b3@test.com",
            product_category="billing",
        )
    ])
    repo.save_analysis(
        ids[0],
        AnalysisResult(
            sentiment="positive",
            sentiment_score=0.9,
            confidence=0.95,
            topics=["invoice pdf"],
            pain_points=[],
            feature_requests=[],
            product_category="billing",
        ),
        model_name="openai/gpt-oss-20b",
    )

    t1 = engine.connect_feedback(repo.get_feedback_by_id(fb_charge))
    t2 = engine.connect_feedback(repo.get_feedback_by_id(fb_vat))
    t3 = engine.connect_feedback(repo.get_feedback_by_id(ids[0]))

    assert len({t1, t2, t3}) == 3


def test_unique_customer_count_uses_distinct_ids_and_kpi_accuracy(tmp_path: Path) -> None:
    cfg = _settings(tmp_path, groq_key="")
    app.dependency_overrides[get_settings] = lambda: cfg
    try:
        repo = FeedbackRepository(cfg.database_path, pii_salt=cfg.pii_salt)
        hs = HindsightService(cfg, client_factory=lambda: type("C", (), {"recall": lambda *a, **k: type("R", (), {"results": []})(), "close": lambda s: None})())
        engine = FeedbackIntelligenceEngine(cfg, repo, hs)

        # 2 reports from same customer + 1 from another customer
        fb1 = _insert_and_analyze(repo, "Checkout freezes on coupon.", "repeat@test.com", "2026-12-10", category="checkout")
        fb2 = _insert_and_analyze(repo, "Checkout promo code fails.", "repeat@test.com", "2026-12-11", category="checkout")
        fb3 = _insert_and_analyze(repo, "Mobile app crashes on CSV upload.", "other@test.com", "2026-12-12", category="mobile")

        engine.connect_feedback(repo.get_feedback_by_id(fb1))
        engine.connect_feedback(repo.get_feedback_by_id(fb2))
        engine.connect_feedback(repo.get_feedback_by_id(fb3))

        client = TestClient(app)
        ov = client.get("/api/analytics/overview").json()
        intel = client.get("/api/intelligence/themes").json()

        assert ov["total_feedback"] == 3
        assert ov["unique_customers"] == 2
        assert intel["total_linked_feedback"] == 3
        assert intel["total_themes"] == 2
        assert intel["multi_customer_themes"] == 0  # Checkout has 2 reports from 1 customer!
        assert intel["single_customer_themes"] == 2
    finally:
        app.dependency_overrides.clear()
