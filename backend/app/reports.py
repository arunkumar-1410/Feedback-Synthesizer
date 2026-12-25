"""Deterministic Executive Summary Markdown generator and Sentiment Spike Alerting."""

from __future__ import annotations

import datetime as dt
import logging
from collections import Counter, defaultdict
from typing import Optional

import httpx

from app.analytics import build_recommendations, compute_overview, compute_trends
from app.config import Settings, redact_secrets
from app.models import FeedbackRecord, IssueThemeSummary

logger = logging.getLogger(__name__)


def build_executive_summary_markdown(
    records: list[FeedbackRecord],
    themes: list[IssueThemeSummary],
    window_days: int = 14,
) -> str:
    """Generate a deterministic Markdown executive report with zero PII leakage."""
    overview = compute_overview(records)
    trends = compute_trends(records, window_days=window_days)
    recs = build_recommendations(records, hindsight_service=None, max_recommendations=5)

    multi_themes = [t for t in themes if t.unique_customers >= 2]
    single_themes = [t for t in themes if t.unique_customers == 1]

    pain_counter: Counter[str] = Counter(
        p
        for r in records
        if r.analysis is not None
        for p in r.analysis.pain_points
    )

    generated_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# User Feedback Synthesizer — Executive Summary",
        f"_Generated: {generated_at}_",
        "",
        f"> **Data Notice:** {overview.data_notice}",
        "",
        "## 1. Executive KPIs",
        f"- **Total Feedback:** {overview.total_feedback}",
        f"- **Unique Customers:** {overview.unique_customers}",
        f"- **Analysed Feedback:** {overview.analyzed_count} (Pending: {overview.unanalyzed_count})",
        f"- **Total Themes:** {len(themes)} (Multi-Customer Issues: {len(multi_themes)}, Single-Customer Signals: {len(single_themes)})",
        f"- **Hindsight Retained:** {overview.hindsight_retained_count}",
        "",
        "## 2. Sentiment Distribution",
        f"- **Positive:** {overview.sentiment.positive_pct}% (n={overview.sentiment.positive})",
        f"- **Neutral:** {overview.sentiment.neutral_pct}% (n={overview.sentiment.neutral})",
        f"- **Negative:** {overview.sentiment.negative_pct}% (n={overview.sentiment.negative})",
        "",
        "## 3. Top Pain Points",
    ]

    if pain_counter:
        for pain, cnt in pain_counter.most_common(8):
            lines.append(f"- **{pain}** (n={cnt})")
    else:
        lines.append("- No pain points extracted yet.")

    lines.extend(
        [
            "",
            f"## 4. Emerging Themes & Trends ({trends.current_window_start} to {trends.current_window_end})",
            f"- **Sample Sizes:** Current window n={trends.sample_size_current} vs. Previous window n={trends.sample_size_previous}",
            f"- **Negative Sentiment Rate:** {trends.negative_rate_current_pct}% (delta: {trends.negative_rate_delta_pct:+.1f}%)",
        ]
    )

    if trends.low_data_warning and trends.low_data_message:
        lines.append(f"- **Low-Data Warning:** {trends.low_data_message}")

    if multi_themes:
        lines.append("- **Multi-Customer Issues:**")
        for t in multi_themes[:5]:
            lines.append(
                f"  - **{t.canonical_name}** (`{t.product_area}`) — {t.unique_customers} unique customers, "
                f"n={t.report_count}, trend: `{t.trend_direction}` ({t.first_observed} to {t.last_observed})"
            )
    else:
        lines.append("- No multi-customer issues confirmed yet.")

    lines.extend(
        [
            "",
            f"> **Methodology & Disclaimer:** {trends.methodology_note}",
            "",
            "## 5. Evidence-Backed Recommendations",
        ]
    )

    if recs.recommendations:
        for rec in recs.recommendations:
            lines.append(
                f"- **[{rec.priority.upper()}] {rec.title}** (`{rec.signal_type}`, {rec.unique_customers} customer(s), n={rec.supporting_count}) — {rec.rationale}"
            )
    else:
        lines.append("- No recommendations generated yet.")

    lines.append("")
    return "\n".join(lines)


def detect_sentiment_spikes(
    records: list[FeedbackRecord],
    threshold_pct: float = 60.0,
    min_sample_size: int = 5,
) -> list[dict[str, object]]:
    """Detect product areas exceeding negative sentiment threshold with sufficient sample size (n >= min_sample_size)."""
    by_area: dict[str, list[FeedbackRecord]] = defaultdict(list)
    for r in records:
        if r.analysis is not None:
            by_area[r.product_category].append(r)

    spikes: list[dict[str, object]] = []
    for area, items in sorted(by_area.items()):
        total_n = len(items)
        if total_n < min_sample_size:
            continue
        neg_n = sum(1 for i in items if i.analysis and i.analysis.sentiment == "negative")
        neg_pct = round((neg_n / total_n) * 100.0, 1)
        if neg_pct >= threshold_pct:
            spikes.append(
                {
                    "product_area": area,
                    "total_n": total_n,
                    "negative_n": neg_n,
                    "negative_pct": neg_pct,
                    "threshold_pct": threshold_pct,
                }
            )
    return spikes


def dispatch_spike_alerts(
    records: list[FeedbackRecord],
    settings: Settings,
    http_client: Optional[httpx.Client] = None,
) -> dict[str, object]:
    """Check for sentiment spikes and post a Slack/Discord-compatible webhook if ALERT_WEBHOOK_URL is set."""
    spikes = detect_sentiment_spikes(
        records,
        threshold_pct=settings.alert_negative_threshold_pct,
        min_sample_size=settings.alert_min_sample_size,
    )
    if not spikes or not settings.alert_webhook_url:
        return {"spikes": spikes, "dispatched": False}

    lines = ["**User Feedback Synthesizer — Negative Sentiment Spike Alert**"]
    for s in spikes:
        lines.append(
            f"- Area `{s['product_area']}`: {s['negative_pct']}% negative "
            f"(n={s['negative_n']}/{s['total_n']}, threshold={s['threshold_pct']}%)"
        )
    message = "\n".join(lines)
    payload = {"text": message, "content": message}

    try:
        if http_client is not None:
            resp = http_client.post(settings.alert_webhook_url, json=payload, timeout=10.0)
        else:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(settings.alert_webhook_url, json=payload)
        return {"spikes": spikes, "dispatched": resp.status_code < 400, "status_code": resp.status_code}
    except Exception as exc:
        safe = redact_secrets(f"Alert webhook error: {type(exc).__name__}", settings)
        logger.warning("%s", safe)
        return {"spikes": spikes, "dispatched": False, "error": safe}
