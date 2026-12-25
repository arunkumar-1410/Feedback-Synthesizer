"""Deterministic analytics, equivalent-window trend detection, and evidence-backed recommendations."""

from __future__ import annotations

import datetime as dt
from collections import Counter, defaultdict
from typing import Optional

from app.hindsight_service import HindsightService, HindsightServiceError
from app.models import (
    FeedbackRecord,
    OverviewAnalyticsResponse,
    RecommendationItem,
    RecommendationsResponse,
    SentimentBreakdown,
    SentimentPoint,
    SupportingQuote,
    ThemeTrendItem,
    TrendsResponse,
)

MIN_SAMPLE_FOR_COMPARISON = 5


def compute_overview(records: list[FeedbackRecord]) -> OverviewAnalyticsResponse:
    """Compute deterministic KPIs and distributions solely from stored database records."""
    total = len(records)
    analyzed = [r for r in records if r.analysis is not None]
    analyzed_count = len(analyzed)
    unanalyzed_count = total - analyzed_count
    demo_count = sum(1 for r in records if r.is_demo)
    hindsight_retained_count = sum(1 for r in records if r.hindsight_retained)
    low_confidence_count = sum(1 for r in analyzed if r.analysis and r.analysis.confidence < 0.75)

    pos = sum(1 for r in analyzed if r.analysis and r.analysis.sentiment == "positive")
    neu = sum(1 for r in analyzed if r.analysis and r.analysis.sentiment == "neutral")
    neg = sum(1 for r in analyzed if r.analysis and r.analysis.sentiment == "negative")

    def pct(part: int, whole: int) -> float:
        return round((part / whole) * 100.0, 1) if whole > 0 else 0.0

    source_counts = Counter(r.source for r in records)
    cat_counts = Counter(r.product_category for r in records)

    if total == 0:
        notice = "No feedback records ingested yet."
    elif demo_count == total:
        notice = f"All {total} records are labeled as demo/sample CSV data."
    elif demo_count > 0:
        notice = f"{demo_count} of {total} records are labeled as demo/sample CSV data."
    else:
        notice = f"Metrics computed deterministically from {total} stored customer feedback records."

    return OverviewAnalyticsResponse(
        total_feedback=total,
        unique_customers=len({r.customer_ref for r in records}),
        analyzed_count=analyzed_count,
        unanalyzed_count=unanalyzed_count,
        demo_count=demo_count,
        hindsight_retained_count=hindsight_retained_count,
        low_confidence_count=low_confidence_count,
        sentiment=SentimentBreakdown(
            positive=pos,
            neutral=neu,
            negative=neg,
            positive_pct=pct(pos, analyzed_count),
            neutral_pct=pct(neu, analyzed_count),
            negative_pct=pct(neg, analyzed_count),
        ),
        sources=[{"name": k, "count": v} for k, v in source_counts.most_common()],
        categories=[{"name": k, "count": v} for k, v in cat_counts.most_common()],
        data_notice=notice,
    )


def compute_trends(
    records: list[FeedbackRecord],
    window_days: int = 14,
    category: Optional[str] = None,
) -> TrendsResponse:
    """Compare two equivalent contiguous time windows deterministically."""
    filtered = [
        r for r in records
        if not category or r.product_category.lower() == category.strip().lower()
    ]

    if filtered:
        anchor_date = max(dt.date.fromisoformat(r.date) for r in filtered)
    else:
        anchor_date = dt.date.today()

    curr_end = anchor_date
    curr_start = curr_end - dt.timedelta(days=window_days - 1)
    prev_end = curr_start - dt.timedelta(days=1)
    prev_start = prev_end - dt.timedelta(days=window_days - 1)

    curr_records: list[FeedbackRecord] = []
    prev_records: list[FeedbackRecord] = []
    daily_buckets: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "positive": 0, "neutral": 0, "negative": 0}
    )

    for r in filtered:
        d = dt.date.fromisoformat(r.date)
        if curr_start <= d <= curr_end:
            curr_records.append(r)
        elif prev_start <= d <= prev_end:
            prev_records.append(r)

        if prev_start <= d <= curr_end:
            bucket = daily_buckets[r.date]
            bucket["total"] += 1
            if r.analysis is not None:
                bucket[r.analysis.sentiment] += 1

    n_curr = len(curr_records)
    n_prev = len(prev_records)
    low_data = n_curr < MIN_SAMPLE_FOR_COMPARISON or n_prev < MIN_SAMPLE_FOR_COMPARISON
    low_data_msg: Optional[str] = None
    if low_data:
        low_data_msg = (
            f"Insufficient sample size for reliable trend comparison "
            f"(current n={n_curr}, previous n={n_prev}; recommended minimum n>={MIN_SAMPLE_FOR_COMPARISON} per window)."
        )

    def neg_rate(items: list[FeedbackRecord]) -> float:
        analyzed = [i for i in items if i.analysis is not None]
        if not analyzed:
            return 0.0
        neg = sum(1 for i in analyzed if i.analysis and i.analysis.sentiment == "negative")
        return round((neg / len(analyzed)) * 100.0, 1)

    neg_curr = neg_rate(curr_records)
    neg_prev = neg_rate(prev_records)

    curr_themes = Counter(
        t
        for r in curr_records
        if r.analysis is not None
        for t in (r.analysis.pain_points + r.analysis.topics)
    )
    prev_themes = Counter(
        t
        for r in prev_records
        if r.analysis is not None
        for t in (r.analysis.pain_points + r.analysis.topics)
    )

    all_themes = set(curr_themes.keys()) | set(prev_themes.keys())
    theme_trends: list[ThemeTrendItem] = []
    for theme in all_themes:
        c_cnt = curr_themes.get(theme, 0)
        p_cnt = prev_themes.get(theme, 0)
        delta = c_cnt - p_cnt
        if p_cnt == 0 and c_cnt > 0:
            direction = "new"
        elif delta > 0:
            direction = "rising"
        elif delta < 0:
            direction = "declining"
        else:
            direction = "stable"
        theme_trends.append(
            ThemeTrendItem(
                theme=theme,
                current_count=c_cnt,
                previous_count=p_cnt,
                delta=delta,
                direction=direction,
            )
        )

    theme_trends.sort(key=lambda x: (abs(x.delta), x.current_count), reverse=True)

    daily_sentiment = [
        SentimentPoint(
            date=date_str,
            total=counts["total"],
            positive=counts["positive"],
            neutral=counts["neutral"],
            negative=counts["negative"],
        )
        for date_str, counts in sorted(daily_buckets.items())
    ]

    return TrendsResponse(
        window_days=window_days,
        current_window_start=curr_start.isoformat(),
        current_window_end=curr_end.isoformat(),
        previous_window_start=prev_start.isoformat(),
        previous_window_end=prev_end.isoformat(),
        sample_size_current=n_curr,
        sample_size_previous=n_prev,
        low_data_warning=low_data,
        low_data_message=low_data_msg,
        negative_rate_current_pct=neg_curr,
        negative_rate_previous_pct=neg_prev,
        negative_rate_delta_pct=round(neg_curr - neg_prev, 1),
        emerging_themes=theme_trends[:12],
        daily_sentiment=daily_sentiment,
        methodology_note=(
            f"Compares equivalent {window_days}-day windows. "
            "Observed deltas reflect stored counts only; correlation does not imply causation."
        ),
    )


def build_recommendations(
    records: list[FeedbackRecord],
    hindsight_service: Optional[HindsightService] = None,
    max_recommendations: int = 6,
) -> RecommendationsResponse:
    """Generate evidence-backed recommendations grounded in stored feedback and Hindsight memory."""
    analyzed = [r for r in records if r.analysis is not None]
    theme_groups: dict[str, list[FeedbackRecord]] = defaultdict(list)

    for r in analyzed:
        assert r.analysis is not None
        # Prioritize pain points and feature requests; fall back to topics for negative items
        keys = list(r.analysis.pain_points) + list(r.analysis.feature_requests)
        if not keys and r.analysis.sentiment == "negative":
            keys = list(r.analysis.topics)
        for key in set(keys):
            theme_groups[key].append(r)

    ranked = sorted(
        theme_groups.items(),
        key=lambda kv: (
            len(kv[1]),
            sum(1 for item in kv[1] if item.analysis and item.analysis.sentiment == "negative"),
        ),
        reverse=True,
    )[:max_recommendations]

    recommendations: list[RecommendationItem] = []
    for idx, (theme, items) in enumerate(ranked, start=1):
        count = len(items)
        unique_custs = len({i.customer_ref for i in items})
        neg_count = sum(1 for i in items if i.analysis and i.analysis.sentiment == "negative")
        cat_counts = Counter(i.product_category for i in items)
        primary_category = cat_counts.most_common(1)[0][0] if cat_counts else "general"

        if unique_custs >= 3:
            signal_type = "confirmed_theme"
        elif unique_custs >= 2 or count >= 2:
            signal_type = "repeated_issue"
        elif count == 1 and unique_custs == 1:
            signal_type = "single_customer_signal"
        else:
            signal_type = "possible_emerging"

        if unique_custs >= 3 or (unique_custs >= 2 and neg_count >= 2):
            priority = "high"
        elif unique_custs >= 2 or count >= 2:
            priority = "medium"
        else:
            priority = "low"

        is_feature = any(
            i.analysis and theme in i.analysis.feature_requests for i in items
        )
        action_verb = "Evaluate and prioritize feature:" if is_feature else "Investigate and resolve:"
        title = f"{action_verb} {theme.title()}"

        quotes = [
            SupportingQuote(
                feedback_id=i.feedback_id,
                feedback_text=i.feedback_text,
                source=i.source,
                date=i.date,
                product_category=i.product_category,
                sentiment=i.analysis.sentiment if i.analysis else None,
                confidence=i.analysis.confidence if i.analysis else None,
            )
            for i in items[:5]
        ]

        hindsight_context: list[str] = []
        if hindsight_service is not None:
            try:
                memories = hindsight_service.recall_context(
                    query=f"Recurring customer feedback about {theme} in {primary_category}",
                    max_results=3,
                )
                hindsight_context = [m.text for m in memories]
            except HindsightServiceError:
                hindsight_context = []

        rationale = (
            f"Observed in n={count} analyzed feedback entries across {unique_custs} unique customer(s) "
            f"({neg_count} negative) primarily in '{primary_category}'."
        )

        recommendations.append(
            RecommendationItem(
                id=f"rec_{idx}",
                title=title,
                priority=priority,
                signal_type=signal_type,
                category=primary_category,
                supporting_count=count,
                unique_customers=unique_custs,
                supporting_feedback_ids=[i.feedback_id for i in items],
                supporting_quotes=quotes,
                rationale=rationale,
                hindsight_context=hindsight_context,
            )
        )

    return RecommendationsResponse(
        total_feedback_evaluated=len(analyzed),
        recommendations=recommendations,
        synthesis_mode="deterministic_with_hindsight",
        disclaimer=(
            "Every recommendation is deterministically linked to stored feedback IDs and raw quotes (n). "
            "Human review is recommended before roadmap commitment."
        ),
    )
