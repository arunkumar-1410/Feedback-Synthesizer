"""FastAPI application for User Feedback Synthesizer."""

from __future__ import annotations

import datetime as dt
import logging
import secrets
from typing import Any, Optional

from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from app.adapters import AdapterValidationError, CSVFeedbackAdapter, SupportTicketAdapter, SurveyAdapter
from app.analytics import build_recommendations, compute_overview, compute_trends
from app.config import Settings, get_settings, redact_secrets
from app.database import FeedbackRepository
from app.hindsight_service import HindsightService, HindsightServiceError
from app.intelligence import FeedbackIntelligenceEngine
from app.llm_analyzer import GroqFeedbackAnalyzer, LLMAnalysisError, LLMNotConfiguredError
from app.rate_limiter import SlidingWindowRateLimiter
from app.reports import build_executive_summary_markdown, detect_sentiment_spikes, dispatch_spike_alerts
from app.models import (
    AnalyzeBatchResponse,
    ExternalFeedbackIngestRequest,
    FeedbackIn,
    IngestionSummary,
    IntelligenceOverviewResponse,
    IssueThemeDetailResponse,
    MemoryRecallResponse,
    OverviewAnalyticsResponse,
    PaginatedFeedbackResponse,
    PublicFeedbackSubmitRequest,
    RecommendationsResponse,
    SingleIngestResponse,
    TrendsResponse,
    compute_feedback_id,
    pseudonymize_customer_id,
)

logger = logging.getLogger("feedback_synthesizer")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(
    title="User Feedback Synthesizer API",
    version="1.0.0",
    description="Secure, evidence-backed customer feedback synthesis with Groq and Hindsight Cloud.",
)

_initial_settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_initial_settings.cors_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


def get_repo(settings: Settings = Depends(get_settings)) -> FeedbackRepository:
    return FeedbackRepository(db_path=settings.database_path, pii_salt=settings.pii_salt)


def get_hindsight(settings: Settings = Depends(get_settings)) -> HindsightService:
    return HindsightService(settings=settings)


def get_analyzer(settings: Settings = Depends(get_settings)) -> GroqFeedbackAnalyzer:
    return GroqFeedbackAnalyzer(settings=settings)


def get_intelligence(
    settings: Settings = Depends(get_settings),
    repo: FeedbackRepository = Depends(get_repo),
    hindsight: HindsightService = Depends(get_hindsight),
) -> FeedbackIntelligenceEngine:
    return FeedbackIntelligenceEngine(settings=settings, repo=repo, hindsight=hindsight)


_ingest_rate_limiter = SlidingWindowRateLimiter(
    max_requests=_initial_settings.rate_limit_requests,
    window_seconds=_initial_settings.rate_limit_window_seconds,
)


def get_rate_limiter() -> SlidingWindowRateLimiter:
    return _ingest_rate_limiter


def _verify_ingest_auth_and_rate_limit(
    request: Request,
    x_api_key: Optional[str],
    settings: Settings,
    rate_limiter: SlidingWindowRateLimiter,
) -> None:
    """Enforce constant-time X-API-Key validation (when configured) and per-IP/key rate limiting."""
    if settings.ingest_key_configured:
        if not x_api_key or not secrets.compare_digest(x_api_key.strip(), settings.ingest_api_key):
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")

    rate_limiter.configure(settings.rate_limit_requests, settings.rate_limit_window_seconds)
    client_ip = request.client.host if request.client else "unknown"
    subject = rate_limiter.make_subject_key(client_ip, x_api_key)
    allowed, retry_after = rate_limiter.allow(subject)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please retry later.",
            headers={"Retry-After": str(retry_after)},
        )


@app.exception_handler(Exception)
async def safe_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    settings = get_settings()
    safe_detail = redact_secrets(f"{type(exc).__name__}", settings)
    logger.error("Unhandled error on %s %s: %s", request.method, request.url.path, safe_detail)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred while processing the request."},
    )


@app.get("/api/health")
def health_check(
    settings: Settings = Depends(get_settings),
    repo: FeedbackRepository = Depends(get_repo),
) -> dict[str, object]:
    """Return service health and configuration readiness without exposing any secrets."""
    db_ok = repo.health_check()
    return {
        "status": "ok" if db_ok else "degraded",
        "database": "connected" if db_ok else "error",
        "hindsight_configured": settings.hindsight_configured,
        "hindsight_bank_id": settings.hindsight_bank_id,
        "groq_configured": settings.groq_configured,
        "groq_model": settings.groq_model,
        "ingest_key_configured": settings.ingest_key_configured,
    }


@app.post("/api/feedback/upload", response_model=IngestionSummary)
def upload_feedback_csv(
    file: UploadFile = File(...),
    is_demo: bool = Form(False),
    settings: Settings = Depends(get_settings),
    repo: FeedbackRepository = Depends(get_repo),
) -> IngestionSummary:
    """Ingest a CSV file using streaming parsing and idempotent deduplication."""
    # Check declared size if present, and enforce streaming byte limit
    declared_size = getattr(file, "size", None)
    try:
        CSVFeedbackAdapter.validate_upload_metadata(
            filename=file.filename,
            content_type=file.content_type,
            size_bytes=declared_size,
            max_upload_bytes=settings.max_upload_bytes,
        )
    except AdapterValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Verify actual stream size without loading entire file into memory
    file.file.seek(0, 2)
    actual_size = file.file.tell()
    file.file.seek(0)
    if actual_size > settings.max_upload_bytes:
        max_mb = settings.max_upload_bytes / (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {max_mb:.1f} MB.",
        )

    adapter = CSVFeedbackAdapter(stream=file.file, is_demo=is_demo)
    batch: list[FeedbackIn] = []
    batch_size = 100
    total_rows = 0
    inserted_count = 0
    skipped_duplicates = 0
    invalid_rows = 0
    errors: list[str] = []

    try:
        for _row_num, parsed in adapter.iter_items():
            total_rows += 1
            if isinstance(parsed, str):
                invalid_rows += 1
                if len(errors) < 20:
                    errors.append(parsed)
                continue

            batch.append(parsed)
            if len(batch) >= batch_size:
                inserted_ids, skipped = repo.insert_feedback_batch(batch)
                inserted_count += len(inserted_ids)
                skipped_duplicates += skipped
                batch.clear()

        if batch:
            inserted_ids, skipped = repo.insert_feedback_batch(batch)
            inserted_count += len(inserted_ids)
            skipped_duplicates += skipped
    except AdapterValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        file.file.close()

    return IngestionSummary(
        total_rows=total_rows,
        inserted_count=inserted_count,
        skipped_duplicates=skipped_duplicates,
        invalid_rows=invalid_rows,
        is_demo=is_demo,
        errors=errors,
    )


@app.post("/api/feedback/analyze", response_model=AnalyzeBatchResponse)
def analyze_pending_feedback(
    batch_size: int = Query(default=20, ge=1, le=100),
    sync_hindsight: bool = Query(default=True),
    settings: Settings = Depends(get_settings),
    repo: FeedbackRepository = Depends(get_repo),
    analyzer: GroqFeedbackAnalyzer = Depends(get_analyzer),
    hindsight: HindsightService = Depends(get_hindsight),
    intelligence: FeedbackIntelligenceEngine = Depends(get_intelligence),
) -> AnalyzeBatchResponse:
    """Analyze unanalyzed feedback items with Groq and retain deduplicated items in Hindsight."""
    pending = repo.get_unanalyzed_feedback(limit=batch_size)
    already_analyzed = repo.count_analyzed_feedback()
    analyzed_count = 0
    errors: list[str] = []

    if pending and not settings.groq_configured:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is not configured in backend/.env. Cannot run AI analysis.",
        )

    for record in pending:
        try:
            result = analyzer.analyze(record)
            repo.save_analysis(record.feedback_id, result, model_name=settings.groq_model)
            analyzed_count += 1
            updated = repo.get_feedback_by_id(record.feedback_id)
            if updated is not None:
                try:
                    intelligence.connect_feedback(updated)
                except Exception as exc:
                    if len(errors) < 10:
                        errors.append(f"intelligence({record.feedback_id}): {type(exc).__name__}")
        except LLMNotConfiguredError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMAnalysisError as exc:
            if len(errors) < 10:
                errors.append(f"{record.feedback_id}: {exc}")

    retained_count = 0
    if sync_hindsight and settings.hindsight_configured:
        unretained = repo.get_unretained_feedback(limit=batch_size)
        for record in unretained:
            try:
                hindsight.retain_feedback(record)
                repo.mark_hindsight_retained(record.feedback_id)
                retained_count += 1
            except HindsightServiceError as exc:
                if len(errors) < 10:
                    errors.append(f"hindsight({record.feedback_id}): {exc}")

    return AnalyzeBatchResponse(
        processed_count=len(pending),
        analyzed_count=analyzed_count,
        hindsight_retained_count=retained_count,
        skipped_already_analyzed=already_analyzed,
        errors=errors,
    )


@app.get("/api/feedback", response_model=PaginatedFeedbackResponse)
def list_feedback(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    sentiment: Optional[str] = Query(default=None),
    source: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None, max_length=100),
    repo: FeedbackRepository = Depends(get_repo),
) -> PaginatedFeedbackResponse:
    """List stored feedback with pagination, raw text traceability, and AI confidence."""
    items, total = repo.list_feedback(
        page=page,
        page_size=page_size,
        sentiment=sentiment,
        source=source,
        category=category,
        search=search,
    )
    return PaginatedFeedbackResponse(
        items=items,
        page=page,
        page_size=page_size,
        total=total,
        total_pages=repo.compute_total_pages(total, page_size),
    )


@app.get("/api/analytics/overview", response_model=OverviewAnalyticsResponse)
def get_overview_analytics(
    repo: FeedbackRepository = Depends(get_repo),
) -> OverviewAnalyticsResponse:
    """Return deterministic KPIs computed directly from SQLite."""
    records = repo.get_all_records()
    return compute_overview(records)


@app.get("/api/analytics/trends", response_model=TrendsResponse)
def get_trends_analytics(
    window_days: int = Query(default=14, ge=3, le=90),
    category: Optional[str] = Query(default=None),
    repo: FeedbackRepository = Depends(get_repo),
) -> TrendsResponse:
    """Return deterministic equivalent-window trend comparisons with low-data warnings."""
    records = repo.get_all_records()
    return compute_trends(records, window_days=window_days, category=category)


@app.get("/api/recommendations", response_model=RecommendationsResponse)
def get_recommendations(
    include_hindsight: bool = Query(default=True),
    limit: int = Query(default=6, ge=1, le=15),
    settings: Settings = Depends(get_settings),
    repo: FeedbackRepository = Depends(get_repo),
    hindsight: HindsightService = Depends(get_hindsight),
) -> RecommendationsResponse:
    """Return evidence-backed product recommendations grounded in stored feedback and Hindsight."""
    records = repo.get_all_records()
    hs = hindsight if (include_hindsight and settings.hindsight_configured) else None
    return build_recommendations(records, hindsight_service=hs, max_recommendations=limit)


@app.get("/api/memory/recall", response_model=MemoryRecallResponse)
def recall_hindsight_memory(
    query: str = Query(min_length=2, max_length=300),
    limit: int = Query(default=8, ge=1, le=20),
    settings: Settings = Depends(get_settings),
    hindsight: HindsightService = Depends(get_hindsight),
) -> MemoryRecallResponse:
    """Query the existing Hindsight bank and return deduplicated historical memories."""
    if not settings.hindsight_configured:
        raise HTTPException(status_code=503, detail="Hindsight Cloud is not configured.")
    try:
        results = hindsight.recall_context(query=query, max_results=limit)
    except HindsightServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return MemoryRecallResponse(query=query, count=len(results), results=results)


def _ingest_and_process_single(
    item: FeedbackIn,
    settings: Settings,
    repo: FeedbackRepository,
    analyzer: GroqFeedbackAnalyzer,
    hindsight: HindsightService,
    intelligence: FeedbackIntelligenceEngine,
) -> SingleIngestResponse:
    """Normalize, deduplicate, analyze with Groq, and retain a single feedback item in Hindsight."""
    cust_ref = pseudonymize_customer_id(item.customer_id, settings.pii_salt)
    fb_id = compute_feedback_id(
        feedback_text=item.feedback_text,
        date_str=item.date,
        source=item.source,
        customer_ref=cust_ref,
    )
    inserted_ids, skipped = repo.insert_feedback_batch([item])
    if skipped > 0 or not inserted_ids:
        existing = repo.get_feedback_by_id(fb_id)
        return SingleIngestResponse(
            status="duplicate",
            feedback_id=fb_id,
            source=existing.source if existing else item.source.lower(),
            date=existing.date if existing else item.date,
            product_category=existing.product_category if existing else (item.product_category or "general"),
            customer_ref=cust_ref,
            analyzed=bool(existing and existing.analysis is not None),
            hindsight_retained=bool(existing and existing.hindsight_retained),
            analysis=existing.analysis if existing else None,
            warnings=["Duplicate feedback detected; skipped redundant AI analysis and Hindsight retention."],
        )

    record = repo.get_feedback_by_id(fb_id)
    if record is None:
        raise HTTPException(status_code=500, detail="Failed to retrieve stored feedback record.")

    warnings: list[str] = []
    analyzed = False
    if settings.groq_configured:
        try:
            analysis = analyzer.analyze(record)
            repo.save_analysis(fb_id, analysis, model_name=settings.groq_model)
            analyzed = True
            record = repo.get_feedback_by_id(fb_id) or record
        except (LLMNotConfiguredError, LLMAnalysisError) as exc:
            warnings.append(redact_secrets(f"AI analysis deferred: {exc}", settings))
    else:
        warnings.append("GROQ_API_KEY is not configured; feedback saved without AI analysis.")

    retained = False
    if settings.hindsight_configured:
        try:
            hindsight.retain_feedback(record)
            repo.mark_hindsight_retained(fb_id)
            retained = True
        except HindsightServiceError as exc:
            warnings.append(redact_secrets(f"Hindsight retention deferred: {exc}", settings))

    try:
        intelligence.connect_feedback(record)
    except Exception as exc:
        warnings.append(redact_secrets(f"Theme connection deferred: {type(exc).__name__}", settings))

    if analyzed and settings.alert_webhook_url:
        dispatch_spike_alerts(repo.get_all_records(), settings)

    return SingleIngestResponse(
        status="ingested",
        feedback_id=fb_id,
        source=record.source,
        date=record.date,
        product_category=record.product_category,
        customer_ref=record.customer_ref,
        analyzed=analyzed,
        hindsight_retained=retained,
        analysis=record.analysis,
        warnings=warnings,
    )


@app.post("/api/feedback/submit", response_model=SingleIngestResponse)
def submit_public_feedback(
    payload: PublicFeedbackSubmitRequest,
    settings: Settings = Depends(get_settings),
    repo: FeedbackRepository = Depends(get_repo),
    analyzer: GroqFeedbackAnalyzer = Depends(get_analyzer),
    hindsight: HindsightService = Depends(get_hindsight),
    intelligence: FeedbackIntelligenceEngine = Depends(get_intelligence),
) -> SingleIngestResponse:
    """Public feedback submission form endpoint: deduplicates, analyzes, and retains in Hindsight."""
    try:
        item = FeedbackIn(
            feedback_text=payload.feedback_text,
            date=payload.date or dt.date.today().isoformat(),
            source="public_form",
            customer_id=payload.customer_id or "anonymous",
            product_category=payload.product_category or "general",
            is_demo=False,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return _ingest_and_process_single(item, settings, repo, analyzer, hindsight, intelligence)


@app.post("/api/v1/feedback", response_model=SingleIngestResponse)
def ingest_external_feedback(
    request: Request,
    payload: ExternalFeedbackIngestRequest,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_settings),
    repo: FeedbackRepository = Depends(get_repo),
    analyzer: GroqFeedbackAnalyzer = Depends(get_analyzer),
    hindsight: HindsightService = Depends(get_hindsight),
    intelligence: FeedbackIntelligenceEngine = Depends(get_intelligence),
    rate_limiter: SlidingWindowRateLimiter = Depends(get_rate_limiter),
) -> SingleIngestResponse:
    """Secure REST API endpoint for external applications (validates X-API-Key when configured)."""
    _verify_ingest_auth_and_rate_limit(request, x_api_key, settings, rate_limiter)

    try:
        item = FeedbackIn(
            feedback_text=payload.feedback_text,
            date=payload.date or dt.date.today().isoformat(),
            source=payload.source,
            customer_id=payload.customer_id,
            product_category=payload.product_category or "general",
            is_demo=False,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return _ingest_and_process_single(item, settings, repo, analyzer, hindsight, intelligence)


@app.post("/api/v1/webhooks/zendesk", response_model=SingleIngestResponse)
def ingest_zendesk_webhook(
    request: Request,
    payload: dict[str, Any] = Body(...),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_settings),
    repo: FeedbackRepository = Depends(get_repo),
    analyzer: GroqFeedbackAnalyzer = Depends(get_analyzer),
    hindsight: HindsightService = Depends(get_hindsight),
    intelligence: FeedbackIntelligenceEngine = Depends(get_intelligence),
    rate_limiter: SlidingWindowRateLimiter = Depends(get_rate_limiter),
) -> SingleIngestResponse:
    """Normalize and ingest Zendesk ticket webhook payloads into the unified pipeline."""
    _verify_ingest_auth_and_rate_limit(request, x_api_key, settings, rate_limiter)
    try:
        item = SupportTicketAdapter.normalize_zendesk_payload(payload)
    except AdapterValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _ingest_and_process_single(item, settings, repo, analyzer, hindsight, intelligence)


@app.post("/api/v1/webhooks/typeform", response_model=SingleIngestResponse)
def ingest_typeform_webhook(
    request: Request,
    payload: dict[str, Any] = Body(...),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_settings),
    repo: FeedbackRepository = Depends(get_repo),
    analyzer: GroqFeedbackAnalyzer = Depends(get_analyzer),
    hindsight: HindsightService = Depends(get_hindsight),
    intelligence: FeedbackIntelligenceEngine = Depends(get_intelligence),
    rate_limiter: SlidingWindowRateLimiter = Depends(get_rate_limiter),
) -> SingleIngestResponse:
    """Normalize and ingest Typeform survey webhook payloads into the unified pipeline."""
    _verify_ingest_auth_and_rate_limit(request, x_api_key, settings, rate_limiter)
    try:
        item = SurveyAdapter.normalize_typeform_payload(payload)
    except AdapterValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _ingest_and_process_single(item, settings, repo, analyzer, hindsight, intelligence)


@app.get("/api/intelligence/themes", response_model=IntelligenceOverviewResponse)
def get_intelligence_themes(
    repo: FeedbackRepository = Depends(get_repo),
) -> IntelligenceOverviewResponse:
    """Return connected issue themes, unique customer counts, trends, and Hindsight highlights."""
    themes = repo.list_issue_themes()
    confirmed = sum(1 for t in themes if t.status == "confirmed")
    possible = len(themes) - confirmed
    multi_customer = sum(1 for t in themes if t.unique_customers >= 2)
    single_customer = sum(1 for t in themes if t.unique_customers == 1)
    return IntelligenceOverviewResponse(
        total_themes=len(themes),
        confirmed_themes=confirmed,
        possible_themes=possible,
        multi_customer_themes=multi_customer,
        single_customer_themes=single_customer,
        total_linked_feedback=repo.count_linked_feedback(),
        themes=themes,
        issue_growth=repo.get_issue_growth_series(),
        methodology_note=(
            "Themes connect semantically related user symptoms across customers, sources, and time. "
            "'Confirmed' requires >=2 independent customers or >=2 reports with high-confidence alignment; "
            "'Possible' signals require more evidence and do not imply a single technical root cause."
        ),
    )


@app.get("/api/intelligence/themes/{theme_id}", response_model=IssueThemeDetailResponse)
def get_intelligence_theme_detail(
    theme_id: str,
    repo: FeedbackRepository = Depends(get_repo),
) -> IssueThemeDetailResponse:
    """Return full supporting evidence, AI explanations, and Hindsight context for a theme."""
    detail = repo.get_issue_theme_detail(theme_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Issue theme not found.")
    theme, evidence = detail
    return IssueThemeDetailResponse(theme=theme, evidence=evidence)


@app.post("/api/intelligence/connect")
def connect_unlinked_feedback(
    batch_size: int = Query(default=10, ge=1, le=50),
    repo: FeedbackRepository = Depends(get_repo),
    intelligence: FeedbackIntelligenceEngine = Depends(get_intelligence),
) -> dict[str, object]:
    """Connect any analyzed feedback items that are not yet linked to an issue theme."""
    pending = repo.get_unlinked_analyzed_feedback(limit=batch_size)
    connected = 0
    errors: list[str] = []
    for record in pending:
        try:
            intelligence.connect_feedback(record)
            connected += 1
        except Exception as exc:
            if len(errors) < 10:
                errors.append(f"{record.feedback_id}: {type(exc).__name__}")
    return {
        "processed_count": len(pending),
        "connected_count": connected,
        "errors": errors,
    }


@app.get("/api/v1/reports/summary")
def get_executive_summary_report(
    format: str = Query(default="markdown", pattern="^(markdown|json)$"),
    window_days: int = Query(default=14, ge=3, le=90),
    repo: FeedbackRepository = Depends(get_repo),
):
    """Generate a deterministic executive summary report in Markdown or JSON."""
    records = repo.get_all_records()
    themes = repo.list_issue_themes()
    markdown = build_executive_summary_markdown(records, themes, window_days=window_days)
    if format == "json":
        return {"window_days": window_days, "markdown": markdown}
    return PlainTextResponse(
        content=markdown,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="feedback-executive-summary.md"'},
    )


@app.get("/api/v1/alerts/spikes")
def get_sentiment_spikes(
    settings: Settings = Depends(get_settings),
    repo: FeedbackRepository = Depends(get_repo),
) -> dict[str, object]:
    """Return deterministic sentiment spike alerts where negative % >= threshold and n >= min_sample_size."""
    records = repo.get_all_records()
    spikes = detect_sentiment_spikes(
        records,
        threshold_pct=settings.alert_negative_threshold_pct,
        min_sample_size=settings.alert_min_sample_size,
    )
    return {
        "threshold_pct": settings.alert_negative_threshold_pct,
        "min_sample_size": settings.alert_min_sample_size,
        "webhook_configured": bool(settings.alert_webhook_url),
        "spikes": spikes,
    }
