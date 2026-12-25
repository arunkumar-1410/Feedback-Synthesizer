"""Strict Pydantic schemas for ingestion, AI analysis, memory, and analytics."""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


SentimentLabel = Literal["positive", "neutral", "negative"]
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(value: str) -> str:
    """Collapse repeated whitespace and strip ends."""
    return _WHITESPACE_RE.sub(" ", value.strip())


def pseudonymize_customer_id(customer_id: str, salt: str) -> str:
    """Create a deterministic non-reversible customer reference (PII protection)."""
    normalized = normalize_text(customer_id).lower()
    digest = hashlib.sha256(f"{salt}:{normalized}".encode("utf-8")).hexdigest()
    return f"cust_{digest[:12]}"


def compute_feedback_id(
    feedback_text: str,
    date_str: str,
    source: str,
    customer_ref: str,
) -> str:
    """Compute a stable deterministic ID for idempotent deduplication."""
    canonical = "|".join(
        [
            normalize_text(feedback_text).lower(),
            date_str.strip(),
            normalize_text(source).lower(),
            customer_ref.strip().lower(),
        ]
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"fb_{digest[:20]}"


class FeedbackIn(BaseModel):
    """Validated incoming feedback item from any source adapter."""

    feedback_text: str = Field(min_length=3, max_length=4000)
    date: str = Field(description="ISO-8601 date YYYY-MM-DD")
    source: str = Field(min_length=1, max_length=100)
    customer_id: str = Field(min_length=1, max_length=200)
    product_category: Optional[str] = Field(default="general", max_length=100)
    is_demo: bool = Field(default=False)

    @field_validator("feedback_text", "source", "customer_id")
    @classmethod
    def strip_required_text(cls, v: str) -> str:
        cleaned = normalize_text(v)
        if not cleaned:
            raise ValueError("Field must not be empty")
        return cleaned

    @field_validator("product_category")
    @classmethod
    def normalize_category(cls, v: Optional[str]) -> str:
        if not v or not v.strip():
            return "general"
        return normalize_text(v).lower()

    @field_validator("date")
    @classmethod
    def validate_iso_date(cls, v: str) -> str:
        cleaned = v.strip()
        try:
            parsed = dt.date.fromisoformat(cleaned[:10])
        except ValueError as exc:
            raise ValueError("date must be in YYYY-MM-DD format") from exc
        return parsed.isoformat()


class AnalysisResult(BaseModel):
    """Strict schema for Groq structured feedback analysis."""

    sentiment: SentimentLabel
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty_reason: Optional[str] = Field(default=None, max_length=300)
    topics: list[str] = Field(default_factory=list, max_length=6)
    pain_points: list[str] = Field(default_factory=list, max_length=6)
    feature_requests: list[str] = Field(default_factory=list, max_length=6)
    product_category: str = Field(default="general", min_length=1, max_length=100)

    @field_validator("topics", "pain_points", "feature_requests")
    @classmethod
    def clean_string_list(cls, items: list[str]) -> list[str]:
        seen: set[str] = set()
        cleaned: list[str] = []
        for item in items:
            norm = normalize_text(item).lower()
            if norm and norm not in seen:
                seen.add(norm)
                cleaned.append(norm[:100])
        return cleaned

    @field_validator("product_category")
    @classmethod
    def clean_category(cls, v: str) -> str:
        norm = normalize_text(v).lower()
        return norm or "general"


class FeedbackRecord(BaseModel):
    """Stored feedback record with pseudonymized customer reference and optional analysis."""

    feedback_id: str
    customer_ref: str
    feedback_text: str
    date: str
    source: str
    product_category: str
    is_demo: bool = False
    created_at: str
    analysis: Optional[AnalysisResult] = None
    model_name: Optional[str] = None
    analyzed_at: Optional[str] = None
    hindsight_retained: bool = False


class IngestionSummary(BaseModel):
    """Result returned by CSV ingestion endpoint."""

    total_rows: int
    inserted_count: int
    skipped_duplicates: int
    invalid_rows: int
    is_demo: bool
    errors: list[str] = Field(default_factory=list)


class AnalyzeBatchResponse(BaseModel):
    """Result returned by batch analysis + Hindsight retention endpoint."""

    processed_count: int
    analyzed_count: int
    hindsight_retained_count: int
    skipped_already_analyzed: int
    errors: list[str] = Field(default_factory=list)


class PaginatedFeedbackResponse(BaseModel):
    """Paginated list of stored feedback items."""

    items: list[FeedbackRecord]
    page: int
    page_size: int
    total: int
    total_pages: int


class SentimentBreakdown(BaseModel):
    positive: int
    neutral: int
    negative: int
    positive_pct: float
    neutral_pct: float
    negative_pct: float


class OverviewAnalyticsResponse(BaseModel):
    """Deterministic overview KPIs computed solely from SQLite records."""

    total_feedback: int
    unique_customers: int
    analyzed_count: int
    unanalyzed_count: int
    demo_count: int
    hindsight_retained_count: int
    low_confidence_count: int
    sentiment: SentimentBreakdown
    sources: list[dict[str, int | str]]
    categories: list[dict[str, int | str]]
    data_notice: str


class ThemeTrendItem(BaseModel):
    theme: str
    current_count: int
    previous_count: int
    delta: int
    direction: Literal["rising", "declining", "stable", "new"]


class SentimentPoint(BaseModel):
    date: str
    total: int
    positive: int
    neutral: int
    negative: int


class TrendsResponse(BaseModel):
    """Deterministic equivalent-window trend comparison."""

    window_days: int
    current_window_start: str
    current_window_end: str
    previous_window_start: str
    previous_window_end: str
    sample_size_current: int
    sample_size_previous: int
    low_data_warning: bool
    low_data_message: Optional[str]
    negative_rate_current_pct: float
    negative_rate_previous_pct: float
    negative_rate_delta_pct: float
    emerging_themes: list[ThemeTrendItem]
    daily_sentiment: list[SentimentPoint]
    methodology_note: str


class SupportingQuote(BaseModel):
    feedback_id: str
    feedback_text: str
    source: str
    date: str
    product_category: str
    sentiment: Optional[str] = None
    confidence: Optional[float] = None


class RecommendationItem(BaseModel):
    id: str
    title: str
    priority: Literal["high", "medium", "low"]
    signal_type: Literal["confirmed_theme", "repeated_issue", "possible_emerging", "single_customer_signal"]
    category: str
    supporting_count: int
    unique_customers: int
    supporting_feedback_ids: list[str]
    supporting_quotes: list[SupportingQuote]
    rationale: str
    hindsight_context: list[str] = Field(default_factory=list)


class RecommendationsResponse(BaseModel):
    total_feedback_evaluated: int
    recommendations: list[RecommendationItem]
    synthesis_mode: Literal["deterministic_with_hindsight", "groq_grounded_with_hindsight"]
    disclaimer: str


class HindsightMemoryItem(BaseModel):
    text: str
    metadata: dict[str, str] = Field(default_factory=dict)


class MemoryRecallResponse(BaseModel):
    query: str
    count: int
    results: list[HindsightMemoryItem]


class PublicFeedbackSubmitRequest(BaseModel):
    """Payload for the public customer feedback submission form."""

    feedback_text: str = Field(min_length=3, max_length=4000)
    customer_id: Optional[str] = Field(default="anonymous", max_length=200)
    product_category: Optional[str] = Field(default="general", max_length=100)
    date: Optional[str] = Field(default=None, description="Optional YYYY-MM-DD; defaults to today")


class ExternalFeedbackIngestRequest(BaseModel):
    """Payload for external application REST API feedback ingestion."""

    feedback_text: str = Field(min_length=3, max_length=4000)
    source: str = Field(min_length=1, max_length=100)
    customer_id: str = Field(min_length=1, max_length=200)
    product_category: Optional[str] = Field(default="general", max_length=100)
    date: Optional[str] = Field(default=None, description="Optional YYYY-MM-DD; defaults to today")


class SingleIngestResponse(BaseModel):
    """Result of single-item ingestion (public form or external REST API)."""

    status: Literal["ingested", "duplicate"]
    feedback_id: str
    source: str
    date: str
    product_category: str
    customer_ref: str
    analyzed: bool
    hindsight_retained: bool
    analysis: Optional[AnalysisResult] = None
    warnings: list[str] = Field(default_factory=list)


class ConnectionDecision(BaseModel):
    """Strict Pydantic schema for Groq semantic feedback connection output."""

    matched_theme_id: Optional[str] = Field(default=None, max_length=100)
    proposed_theme_name: str = Field(min_length=3, max_length=120)
    product_area: str = Field(default="general", min_length=1, max_length=80)
    theme_summary: str = Field(min_length=5, max_length=400)
    link_status: Literal["confirmed", "possible"] = "possible"
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(min_length=5, max_length=500)
    related_feedback_ids: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("proposed_theme_name", "product_area", "theme_summary", "explanation")
    @classmethod
    def clean_text_fields(cls, v: str) -> str:
        cleaned = normalize_text(v)
        if not cleaned:
            raise ValueError("Field must not be empty")
        return cleaned

    @field_validator("product_area")
    @classmethod
    def lower_area(cls, v: str) -> str:
        return v.lower()


class IssueThemeSummary(BaseModel):
    """Product-manager view of a connected issue/theme."""

    theme_id: str
    canonical_name: str
    product_area: str
    summary: str
    status: Literal["confirmed", "possible"]
    first_observed: str
    last_observed: str
    report_count: int
    unique_customers: int
    trend_direction: Literal["new", "increasing", "decreasing", "stable"]
    sources: list[str] = Field(default_factory=list)
    hindsight_highlights: list[str] = Field(default_factory=list)
    recommended_investigation: str


class LinkedFeedbackEvidence(BaseModel):
    """Individual feedback item linked to an issue theme with explanation."""

    feedback_id: str
    feedback_text: str
    date: str
    source: str
    product_category: str
    customer_ref: str
    sentiment: Optional[str] = None
    ai_confidence: Optional[float] = None
    link_status: Literal["confirmed", "possible"]
    link_confidence: float
    explanation: str
    related_feedback_ids: list[str] = Field(default_factory=list)
    hindsight_context: list[str] = Field(default_factory=list)


class IssueGrowthPoint(BaseModel):
    """Deterministic daily and cumulative linked issue report counts."""

    date: str
    reports: int
    cumulative_reports: int


class IntelligenceOverviewResponse(BaseModel):
    """Summary of all connected issue themes for the PM dashboard."""

    total_themes: int
    confirmed_themes: int
    possible_themes: int
    multi_customer_themes: int
    single_customer_themes: int
    total_linked_feedback: int
    themes: list[IssueThemeSummary]
    issue_growth: list[IssueGrowthPoint] = Field(default_factory=list)
    methodology_note: str


class IssueThemeDetailResponse(BaseModel):
    """Detailed evidence explorer view for a single issue theme."""

    theme: IssueThemeSummary
    evidence: list[LinkedFeedbackEvidence]
