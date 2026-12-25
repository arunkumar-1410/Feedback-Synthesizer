"""Semantic Feedback Intelligence & Connection Engine."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Optional

import httpx
from pydantic import ValidationError

from app.config import Settings, redact_secrets
from app.database import FeedbackRepository
from app.hindsight_service import HindsightService, HindsightServiceError
from app.llm_analyzer import GROQ_CHAT_URL
from app.models import ConnectionDecision, FeedbackRecord, IssueThemeSummary

logger = logging.getLogger(__name__)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "when", "after",
        "very", "too", "take", "takes", "becomes", "become", "issue", "issues", "problem",
        "app", "application", "page", "field", "box", "code", "still", "more", "than",
    }
)

_CONCEPT_SYNONYMS = {
    "coupon": "concept_promo_discount",
    "coupons": "concept_promo_discount",
    "promo": "concept_promo_discount",
    "discount": "concept_promo_discount",
    "slow": "concept_perf_hang",
    "slowness": "concept_perf_hang",
    "lag": "concept_perf_hang",
    "lags": "concept_perf_hang",
    "unresponsive": "concept_perf_hang",
    "freeze": "concept_perf_hang",
    "freezes": "concept_perf_hang",
    "hang": "concept_perf_hang",
    "hangs": "concept_perf_hang",
    "memory": "concept_perf_hang",
    "spike": "concept_perf_hang",
    "spikes": "concept_perf_hang",
}

CONNECTION_SYSTEM_PROMPT = """You are a senior Product Intelligence analyst connecting customer feedback across customers, sources, and time.
Given:
1. A new customer feedback item (with its AI sentiment/topics/pain points).
2. Existing issue themes already tracked in the database.
3. Recent stored feedback items from the database.
4. Historical memories recalled from Hindsight Cloud.

Return ONLY a valid JSON object matching this exact schema:
{
  "matched_theme_id": <existing theme_id string if this feedback belongs to an existing theme, or null if it is a new theme>,
  "proposed_theme_name": <concise 3-6 word theme title, e.g. "Desktop Performance & Reliability">,
  "product_area": <short lowercase area, e.g. "desktop", "checkout", "billing", "mobile", "auth", "search", "ui", "general">,
  "theme_summary": <1-2 sentence summary of the connected user-facing symptoms>,
  "link_status": "confirmed" | "possible",
  "confidence": <float between 0.0 and 1.0>,
  "explanation": <1-2 sentences explaining WHY this feedback connects to older feedback/Hindsight context and what changed over time>,
  "related_feedback_ids": [<0 to 5 feedback_id strings from the provided stored feedback list that are semantically related>]
}

Critical Rules:
- Connect semantically related symptoms (e.g., slowness, freezing calls, slow message loading, unresponsiveness after hours, memory spikes on desktop -> "Desktop Performance & Reliability"; coupon freeze, promo box disappearing, discount validation failure -> "Checkout Coupon & Promo Code Issues"), not just exact keyword matches.
- Prefer matching an existing theme in the same product_area when the feedback describes another symptom of the same user-facing problem.
- NEVER merge positive praise, unrelated feature requests, and negative bug reports into the same theme merely because they share a product_area.
- NEVER claim that different symptoms definitely share a single technical root cause; frame connections as related user-facing symptoms or reliability patterns.
- NEVER invent feedback_ids. Only cite feedback_id values explicitly present in the provided stored feedback list.
- Use "confirmed" only when there is clear semantic alignment (confidence >= 0.75) with an existing theme or multiple stored reports; otherwise use "possible".
- Return valid JSON only."""


def slugify_theme_id(name: str) -> str:
    """Create a deterministic canonical theme_id from a theme name."""
    slug = _NON_ALNUM_RE.sub("-", name.strip().lower()).strip("-")
    if not slug:
        slug = "general-feedback"
    return f"theme_{slug[:48]}"


def _tokenize(text: str) -> set[str]:
    raw_tokens = [t for t in _NON_ALNUM_RE.split(text.lower()) if len(t) >= 3 and t not in _STOPWORDS]
    return {_CONCEPT_SYNONYMS.get(t, t) for t in raw_tokens}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class FeedbackIntelligenceEngine:
    """Connects incoming feedback to historical Hindsight memories and SQLite issue themes."""

    def __init__(
        self,
        settings: Settings,
        repo: FeedbackRepository,
        hindsight: HindsightService,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self._settings = settings
        self._repo = repo
        self._hindsight = hindsight
        self._external_client = http_client

    def connect_feedback(self, record: FeedbackRecord) -> str:
        """Analyze relationships for a feedback record and persist theme/link deterministically."""
        # 1. Recall Hindsight historical context safely
        hindsight_context: list[str] = []
        if self._settings.hindsight_configured:
            query_parts = [record.product_category, record.feedback_text[:180]]
            if record.analysis and record.analysis.pain_points:
                query_parts.extend(record.analysis.pain_points[:2])
            try:
                memories = self._hindsight.recall_context(" ".join(query_parts), max_results=5)
                hindsight_context = [m.text for m in memories]
            except HindsightServiceError as exc:
                logger.warning("Hindsight recall skipped during connection: %s", exc)

        # 2. Fetch existing themes and candidate stored feedback from SQLite
        existing_themes = self._repo.list_issue_themes()
        candidates = self._repo.get_candidate_related_feedback(
            exclude_feedback_id=record.feedback_id,
            product_area=record.product_category,
            limit=20,
        )

        # 3. Decide semantic connection (Groq with strict Pydantic validation, or deterministic fallback)
        decision = self._decide_connection(record, existing_themes, candidates, hindsight_context)

        # 4. Prevent duplicate themes & strip any hallucinated feedback IDs
        theme_id, canonical_name = self._resolve_theme_identity(record, decision, existing_themes)
        valid_related_ids = sorted(
            self._repo.existing_feedback_ids(
                [fid for fid in decision.related_feedback_ids if fid != record.feedback_id]
            )
        )

        # Distinguish confirmed vs possible honestly: a single isolated report cannot be "confirmed"
        effective_status = decision.link_status
        if not valid_related_ids and theme_id not in {t.theme_id for t in existing_themes}:
            effective_status = "possible"

        self._repo.upsert_theme_and_link(
            theme_id=theme_id,
            canonical_name=canonical_name,
            product_area=decision.product_area,
            summary=decision.theme_summary,
            feedback_id=record.feedback_id,
            feedback_date=record.date,
            link_status=effective_status,
            confidence=decision.confidence,
            explanation=decision.explanation,
            related_feedback_ids=valid_related_ids,
            hindsight_context=hindsight_context,
        )
        return theme_id

    def _decide_connection(
        self,
        record: FeedbackRecord,
        existing_themes: list[IssueThemeSummary],
        candidates: list[FeedbackRecord],
        hindsight_context: list[str],
    ) -> ConnectionDecision:
        if self._settings.groq_configured:
            try:
                return self._call_groq_connection(record, existing_themes, candidates, hindsight_context)
            except Exception as exc:
                safe = redact_secrets(f"{type(exc).__name__}", self._settings)
                logger.warning("Groq connection fallback triggered: %s", safe)

        return self._deterministic_fallback(record, existing_themes, candidates, hindsight_context)

    def _call_groq_connection(
        self,
        record: FeedbackRecord,
        existing_themes: list[IssueThemeSummary],
        candidates: list[FeedbackRecord],
        hindsight_context: list[str],
    ) -> ConnectionDecision:
        themes_block = [
            {
                "theme_id": t.theme_id,
                "canonical_name": t.canonical_name,
                "product_area": t.product_area,
                "summary": t.summary,
                "report_count": t.report_count,
            }
            for t in existing_themes[:15]
        ]
        candidates_block = [
            {
                "feedback_id": c.feedback_id,
                "date": c.date,
                "source": c.source,
                "category": c.product_category,
                "text": c.feedback_text[:220],
            }
            for c in candidates[:15]
        ]
        analysis_block = record.analysis.model_dump() if record.analysis else {}

        user_prompt = json.dumps(
            {
                "new_feedback": {
                    "feedback_id": record.feedback_id,
                    "date": record.date,
                    "source": record.source,
                    "category": record.product_category,
                    "text": record.feedback_text,
                    "analysis": analysis_block,
                },
                "existing_themes": themes_block,
                "stored_feedback_candidates": candidates_block,
                "hindsight_memories": hindsight_context,
            },
            ensure_ascii=False,
        )

        payload = {
            "model": self._settings.groq_model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": CONNECTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._settings.groq_api_key}",
            "Content-Type": "application/json",
        }

        max_attempts = max(1, self._settings.max_retries)
        for attempt in range(1, max_attempts + 1):
            resp = self._post_chat(payload, headers)
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt < max_attempts:
                    time.sleep(min(2**attempt, 6))
                    continue
                raise RuntimeError(f"Groq HTTP {resp.status_code}")
            if resp.status_code >= 400:
                raise RuntimeError(f"Groq HTTP {resp.status_code}")

            content = resp.json()["choices"][0]["message"]["content"]
            cleaned = content.strip().strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
            return ConnectionDecision.model_validate(json.loads(cleaned))

        raise RuntimeError("Groq connection failed")

    def _post_chat(self, payload: dict, headers: dict) -> httpx.Response:
        timeout = max(self._settings.request_timeout_seconds, 30.0)
        if self._external_client is not None:
            return self._external_client.post(
                GROQ_CHAT_URL,
                json=payload,
                headers=headers,
                timeout=timeout,
            )
        with httpx.Client(timeout=timeout) as client:
            return client.post(GROQ_CHAT_URL, json=payload, headers=headers)

    @staticmethod
    def _resolve_theme_identity(
        record: FeedbackRecord,
        decision: ConnectionDecision,
        existing_themes: list[IssueThemeSummary],
    ) -> tuple[str, str]:
        by_id = {t.theme_id: t for t in existing_themes}
        if decision.matched_theme_id and decision.matched_theme_id in by_id:
            existing = by_id[decision.matched_theme_id]
            return existing.theme_id, existing.canonical_name

        proposed_id = slugify_theme_id(decision.proposed_theme_name)
        if proposed_id in by_id:
            existing = by_id[proposed_id]
            return existing.theme_id, existing.canonical_name

        # Never merge positive praise into negative/bug themes via heuristic matching
        if record.analysis and record.analysis.sentiment == "positive":
            return proposed_id, decision.proposed_theme_name

        # Semantic concept + token overlap check within the same product_area
        proposed_tokens = _tokenize(f"{decision.proposed_theme_name} {decision.theme_summary} {record.feedback_text}")
        proposed_concepts = {t for t in proposed_tokens if t.startswith("concept_")}
        for existing in existing_themes:
            if existing.product_area == decision.product_area:
                existing_tokens = _tokenize(f"{existing.canonical_name} {existing.summary}")
                existing_concepts = {t for t in existing_tokens if t.startswith("concept_")}
                if proposed_concepts and existing_concepts and (proposed_concepts & existing_concepts):
                    return existing.theme_id, existing.canonical_name
                sim = _jaccard(proposed_tokens, existing_tokens)
                if sim >= 0.45:
                    return existing.theme_id, existing.canonical_name

        return proposed_id, decision.proposed_theme_name

    @staticmethod
    def _deterministic_fallback(
        record: FeedbackRecord,
        existing_themes: list[IssueThemeSummary],
        candidates: list[FeedbackRecord],
        hindsight_context: list[str],
    ) -> ConnectionDecision:
        rec_tokens = _tokenize(record.feedback_text)
        if record.analysis:
            for t in record.analysis.pain_points + record.analysis.topics:
                rec_tokens |= _tokenize(t)

        is_positive = bool(record.analysis and record.analysis.sentiment == "positive")
        rec_concepts = {t for t in rec_tokens if t.startswith("concept_")}

        best_theme: Optional[IssueThemeSummary] = None
        best_score = 0.0
        if not is_positive:
            for theme in existing_themes:
                if theme.product_area != record.product_category:
                    continue
                theme_tokens = _tokenize(f"{theme.canonical_name} {theme.summary}")
                theme_concepts = {t for t in theme_tokens if t.startswith("concept_")}
                if rec_concepts and theme_concepts and (rec_concepts & theme_concepts):
                    score = 0.85
                else:
                    score = _jaccard(rec_tokens, theme_tokens)
                if score > best_score:
                    best_score = score
                    best_theme = theme

        related_ids = [
            c.feedback_id
            for c in candidates
            if (
                not is_positive
                and c.product_category == record.product_category
                and (
                    _jaccard(rec_tokens, _tokenize(c.feedback_text)) >= 0.25
                    or bool(rec_concepts & {t for t in _tokenize(c.feedback_text) if t.startswith("concept_")})
                )
            )
        ][:4]

        if best_theme is not None and best_score >= 0.35:
            return ConnectionDecision(
                matched_theme_id=best_theme.theme_id,
                proposed_theme_name=best_theme.canonical_name,
                product_area=best_theme.product_area,
                theme_summary=best_theme.summary,
                link_status="possible",
                confidence=round(min(0.74, 0.45 + best_score), 2),
                explanation=(
                    f"Grouped deterministically with '{best_theme.canonical_name}' based on shared "
                    f"area '{record.product_category}' and overlapping symptom terms."
                ),
                related_feedback_ids=related_ids,
            )

        label_seed = (
            record.analysis.pain_points[0]
            if record.analysis and record.analysis.pain_points
            else (
                record.analysis.topics[0]
                if record.analysis and record.analysis.topics
                else record.product_category
            )
        )
        theme_name = f"{record.product_category.title()} - {label_seed.title()}"[:100]
        return ConnectionDecision(
            matched_theme_id=None,
            proposed_theme_name=theme_name,
            product_area=record.product_category,
            theme_summary=f"Reports involving {label_seed} in {record.product_category}.",
            link_status="possible",
            confidence=0.6,
            explanation=(
                "Initial emerging signal recorded; awaiting additional independent reports "
                + (f"and {len(hindsight_context)} Hindsight context item(s) recalled." if hindsight_context else ".")
            ),
            related_feedback_ids=related_ids,
        )
