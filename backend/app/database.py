"""SQLite repository layer with idempotent ingestion, pagination, and analysis caching."""

from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from app.models import (
    AnalysisResult,
    FeedbackIn,
    FeedbackRecord,
    IssueGrowthPoint,
    IssueThemeSummary,
    LinkedFeedbackEvidence,
    compute_feedback_id,
    pseudonymize_customer_id,
)


class FeedbackRepository:
    """Thread-safe SQLite persistence layer for feedback, AI analyses, and Hindsight sync state."""

    def __init__(self, db_path: Path, pii_salt: str = "feedback-synthesizer-local-salt") -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._pii_salt = pii_salt
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS feedback_items (
                    feedback_id TEXT PRIMARY KEY,
                    customer_ref TEXT NOT NULL,
                    feedback_text TEXT NOT NULL,
                    date TEXT NOT NULL,
                    source TEXT NOT NULL,
                    product_category TEXT NOT NULL,
                    is_demo INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_feedback_date ON feedback_items(date);
                CREATE INDEX IF NOT EXISTS idx_feedback_source ON feedback_items(source);
                CREATE INDEX IF NOT EXISTS idx_feedback_category ON feedback_items(product_category);

                CREATE TABLE IF NOT EXISTS feedback_analyses (
                    feedback_id TEXT PRIMARY KEY REFERENCES feedback_items(feedback_id) ON DELETE CASCADE,
                    sentiment TEXT NOT NULL,
                    sentiment_score REAL NOT NULL,
                    confidence REAL NOT NULL,
                    uncertainty_reason TEXT,
                    topics_json TEXT NOT NULL,
                    pain_points_json TEXT NOT NULL,
                    feature_requests_json TEXT NOT NULL,
                    product_category TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    analyzed_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_analyses_sentiment ON feedback_analyses(sentiment);

                CREATE TABLE IF NOT EXISTS hindsight_sync (
                    feedback_id TEXT PRIMARY KEY REFERENCES feedback_items(feedback_id) ON DELETE CASCADE,
                    retained_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS issue_themes (
                    theme_id TEXT PRIMARY KEY,
                    canonical_name TEXT NOT NULL,
                    product_area TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'possible',
                    first_observed TEXT NOT NULL,
                    last_observed TEXT NOT NULL,
                    report_count INTEGER NOT NULL DEFAULT 1,
                    unique_customers INTEGER NOT NULL DEFAULT 1,
                    trend_direction TEXT NOT NULL DEFAULT 'new',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feedback_theme_links (
                    feedback_id TEXT NOT NULL REFERENCES feedback_items(feedback_id) ON DELETE CASCADE,
                    theme_id TEXT NOT NULL REFERENCES issue_themes(theme_id) ON DELETE CASCADE,
                    link_status TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    explanation TEXT NOT NULL,
                    related_feedback_ids_json TEXT NOT NULL,
                    hindsight_context_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (feedback_id, theme_id)
                );

                CREATE INDEX IF NOT EXISTS idx_theme_links_theme ON feedback_theme_links(theme_id);
                """
            )

    def health_check(self) -> bool:
        """Verify SQLite database is reachable."""
        with self._connect() as conn:
            row = conn.execute("SELECT 1").fetchone()
            return row is not None

    def insert_feedback_batch(self, items: list[FeedbackIn]) -> tuple[list[str], int]:
        """Insert feedback items idempotently. Returns (inserted_ids, skipped_duplicates)."""
        if not items:
            return [], 0

        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        inserted_ids: list[str] = []
        skipped = 0

        with self._connect() as conn:
            for item in items:
                cust_ref = pseudonymize_customer_id(item.customer_id, self._pii_salt)
                fb_id = compute_feedback_id(
                    feedback_text=item.feedback_text,
                    date_str=item.date,
                    source=item.source,
                    customer_ref=cust_ref,
                )
                cursor = conn.execute(
                    """
                    INSERT INTO feedback_items (
                        feedback_id, customer_ref, feedback_text, date,
                        source, product_category, is_demo, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(feedback_id) DO NOTHING
                    """,
                    (
                        fb_id,
                        cust_ref,
                        item.feedback_text,
                        item.date,
                        item.source.lower(),
                        (item.product_category or "general").lower(),
                        1 if item.is_demo else 0,
                        now_iso,
                    ),
                )
                if cursor.rowcount == 1:
                    inserted_ids.append(fb_id)
                else:
                    skipped += 1

        return inserted_ids, skipped

    def save_analysis(self, feedback_id: str, analysis: AnalysisResult, model_name: str) -> None:
        """Persist validated Groq analysis and update category if refined."""
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback_analyses (
                    feedback_id, sentiment, sentiment_score, confidence,
                    uncertainty_reason, topics_json, pain_points_json,
                    feature_requests_json, product_category, model_name, analyzed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(feedback_id) DO UPDATE SET
                    sentiment = excluded.sentiment,
                    sentiment_score = excluded.sentiment_score,
                    confidence = excluded.confidence,
                    uncertainty_reason = excluded.uncertainty_reason,
                    topics_json = excluded.topics_json,
                    pain_points_json = excluded.pain_points_json,
                    feature_requests_json = excluded.feature_requests_json,
                    product_category = excluded.product_category,
                    model_name = excluded.model_name,
                    analyzed_at = excluded.analyzed_at
                """,
                (
                    feedback_id,
                    analysis.sentiment,
                    analysis.sentiment_score,
                    analysis.confidence,
                    analysis.uncertainty_reason,
                    json.dumps(analysis.topics),
                    json.dumps(analysis.pain_points),
                    json.dumps(analysis.feature_requests),
                    analysis.product_category,
                    model_name,
                    now_iso,
                ),
            )
            # Keep product_category in sync if item was originally "general"
            conn.execute(
                """
                UPDATE feedback_items
                SET product_category = ?
                WHERE feedback_id = ? AND product_category = 'general'
                """,
                (analysis.product_category, feedback_id),
            )

    def mark_hindsight_retained(self, feedback_id: str) -> None:
        """Record that a feedback item has been retained in Hindsight."""
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO hindsight_sync (feedback_id, retained_at)
                VALUES (?, ?)
                ON CONFLICT(feedback_id) DO NOTHING
                """,
                (feedback_id, now_iso),
            )

    def get_unanalyzed_feedback(self, limit: int = 50) -> list[FeedbackRecord]:
        """Fetch feedback items that have not yet been analyzed (cache/skip redundant LLM calls)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.*, NULL AS sentiment, NULL AS sentiment_score, NULL AS confidence,
                       NULL AS uncertainty_reason, NULL AS topics_json, NULL AS pain_points_json,
                       NULL AS feature_requests_json, NULL AS analyzed_category,
                       NULL AS model_name, NULL AS analyzed_at,
                       CASE WHEN h.feedback_id IS NOT NULL THEN 1 ELSE 0 END AS hindsight_retained
                FROM feedback_items f
                LEFT JOIN feedback_analyses a ON f.feedback_id = a.feedback_id
                LEFT JOIN hindsight_sync h ON f.feedback_id = h.feedback_id
                WHERE a.feedback_id IS NULL
                ORDER BY f.date DESC, f.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_unretained_feedback(self, limit: int = 50) -> list[FeedbackRecord]:
        """Fetch feedback items not yet retained in Hindsight."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.*, a.sentiment, a.sentiment_score, a.confidence,
                       a.uncertainty_reason, a.topics_json, a.pain_points_json,
                       a.feature_requests_json, a.product_category AS analyzed_category,
                       a.model_name, a.analyzed_at,
                       0 AS hindsight_retained
                FROM feedback_items f
                LEFT JOIN feedback_analyses a ON f.feedback_id = a.feedback_id
                LEFT JOIN hindsight_sync h ON f.feedback_id = h.feedback_id
                WHERE h.feedback_id IS NULL
                ORDER BY f.date DESC, f.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def count_analyzed_feedback(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM feedback_analyses").fetchone()
            return int(row["cnt"]) if row else 0

    def get_feedback_by_id(self, feedback_id: str) -> Optional[FeedbackRecord]:
        """Fetch a single feedback record by its deterministic feedback_id."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT f.*, a.sentiment, a.sentiment_score, a.confidence,
                       a.uncertainty_reason, a.topics_json, a.pain_points_json,
                       a.feature_requests_json, a.product_category AS analyzed_category,
                       a.model_name, a.analyzed_at,
                       CASE WHEN h.feedback_id IS NOT NULL THEN 1 ELSE 0 END AS hindsight_retained
                FROM feedback_items f
                LEFT JOIN feedback_analyses a ON f.feedback_id = a.feedback_id
                LEFT JOIN hindsight_sync h ON f.feedback_id = h.feedback_id
                WHERE f.feedback_id = ?
                """,
                (feedback_id,),
            ).fetchone()
        return self._row_to_record(row) if row else None

    def list_feedback(
        self,
        page: int = 1,
        page_size: int = 20,
        sentiment: Optional[str] = None,
        source: Optional[str] = None,
        category: Optional[str] = None,
        search: Optional[str] = None,
    ) -> tuple[list[FeedbackRecord], int]:
        """Return paginated feedback records with optional filters."""
        where_clauses: list[str] = []
        params: list[object] = []

        if sentiment:
            where_clauses.append("a.sentiment = ?")
            params.append(sentiment.lower())
        if source:
            where_clauses.append("f.source = ?")
            params.append(source.lower())
        if category:
            where_clauses.append("f.product_category = ?")
            params.append(category.lower())
        if search:
            where_clauses.append("f.feedback_text LIKE ?")
            params.append(f"%{search.strip()}%")

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        offset = (max(page, 1) - 1) * page_size

        with self._connect() as conn:
            count_row = conn.execute(
                f"""
                SELECT COUNT(*) AS cnt
                FROM feedback_items f
                LEFT JOIN feedback_analyses a ON f.feedback_id = a.feedback_id
                {where_sql}
                """,
                params,
            ).fetchone()
            total = int(count_row["cnt"]) if count_row else 0

            rows = conn.execute(
                f"""
                SELECT f.*, a.sentiment, a.sentiment_score, a.confidence,
                       a.uncertainty_reason, a.topics_json, a.pain_points_json,
                       a.feature_requests_json, a.product_category AS analyzed_category,
                       a.model_name, a.analyzed_at,
                       CASE WHEN h.feedback_id IS NOT NULL THEN 1 ELSE 0 END AS hindsight_retained
                FROM feedback_items f
                LEFT JOIN feedback_analyses a ON f.feedback_id = a.feedback_id
                LEFT JOIN hindsight_sync h ON f.feedback_id = h.feedback_id
                {where_sql}
                ORDER BY f.date DESC, f.created_at DESC
                LIMIT ? OFFSET ?
                """,
                [*params, page_size, offset],
            ).fetchall()

        return [self._row_to_record(r) for r in rows], total

    def get_all_records(self) -> list[FeedbackRecord]:
        """Return all stored feedback records for deterministic analytics."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.*, a.sentiment, a.sentiment_score, a.confidence,
                       a.uncertainty_reason, a.topics_json, a.pain_points_json,
                       a.feature_requests_json, a.product_category AS analyzed_category,
                       a.model_name, a.analyzed_at,
                       CASE WHEN h.feedback_id IS NOT NULL THEN 1 ELSE 0 END AS hindsight_retained
                FROM feedback_items f
                LEFT JOIN feedback_analyses a ON f.feedback_id = a.feedback_id
                LEFT JOIN hindsight_sync h ON f.feedback_id = h.feedback_id
                ORDER BY f.date DESC, f.created_at DESC
                """
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_unlinked_analyzed_feedback(self, limit: int = 30) -> list[FeedbackRecord]:
        """Fetch analyzed feedback items that are not yet linked to any issue theme."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.*, a.sentiment, a.sentiment_score, a.confidence,
                       a.uncertainty_reason, a.topics_json, a.pain_points_json,
                       a.feature_requests_json, a.product_category AS analyzed_category,
                       a.model_name, a.analyzed_at,
                       CASE WHEN h.feedback_id IS NOT NULL THEN 1 ELSE 0 END AS hindsight_retained
                FROM feedback_items f
                INNER JOIN feedback_analyses a ON f.feedback_id = a.feedback_id
                LEFT JOIN hindsight_sync h ON f.feedback_id = h.feedback_id
                LEFT JOIN feedback_theme_links l ON f.feedback_id = l.feedback_id
                WHERE l.feedback_id IS NULL
                ORDER BY f.date ASC, f.created_at ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_candidate_related_feedback(
        self,
        exclude_feedback_id: str,
        product_area: Optional[str] = None,
        limit: int = 20,
    ) -> list[FeedbackRecord]:
        """Fetch recent stored feedback items as candidates for semantic connection."""
        with self._connect() as conn:
            if product_area and product_area != "general":
                rows = conn.execute(
                    """
                    SELECT f.*, a.sentiment, a.sentiment_score, a.confidence,
                           a.uncertainty_reason, a.topics_json, a.pain_points_json,
                           a.feature_requests_json, a.product_category AS analyzed_category,
                           a.model_name, a.analyzed_at,
                           CASE WHEN h.feedback_id IS NOT NULL THEN 1 ELSE 0 END AS hindsight_retained
                    FROM feedback_items f
                    LEFT JOIN feedback_analyses a ON f.feedback_id = a.feedback_id
                    LEFT JOIN hindsight_sync h ON f.feedback_id = h.feedback_id
                    WHERE f.feedback_id != ?
                    ORDER BY CASE WHEN f.product_category = ? THEN 0 ELSE 1 END,
                             f.date DESC, f.created_at DESC
                    LIMIT ?
                    """,
                    (exclude_feedback_id, product_area.lower(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT f.*, a.sentiment, a.sentiment_score, a.confidence,
                           a.uncertainty_reason, a.topics_json, a.pain_points_json,
                           a.feature_requests_json, a.product_category AS analyzed_category,
                           a.model_name, a.analyzed_at,
                           CASE WHEN h.feedback_id IS NOT NULL THEN 1 ELSE 0 END AS hindsight_retained
                    FROM feedback_items f
                    LEFT JOIN feedback_analyses a ON f.feedback_id = a.feedback_id
                    LEFT JOIN hindsight_sync h ON f.feedback_id = h.feedback_id
                    WHERE f.feedback_id != ?
                    ORDER BY f.date DESC, f.created_at DESC
                    LIMIT ?
                    """,
                    (exclude_feedback_id, limit),
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def existing_feedback_ids(self, candidate_ids: list[str]) -> set[str]:
        """Return only feedback_ids that genuinely exist in feedback_items."""
        if not candidate_ids:
            return set()
        placeholders = ",".join("?" for _ in candidate_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT feedback_id FROM feedback_items WHERE feedback_id IN ({placeholders})",
                candidate_ids,
            ).fetchall()
        return {str(r["feedback_id"]) for r in rows}

    def upsert_theme_and_link(
        self,
        *,
        theme_id: str,
        canonical_name: str,
        product_area: str,
        summary: str,
        feedback_id: str,
        feedback_date: str,
        link_status: str,
        confidence: float,
        explanation: str,
        related_feedback_ids: list[str],
        hindsight_context: list[str],
    ) -> None:
        """Idempotently create/update an issue theme, link the feedback, and recompute deterministic stats."""
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO issue_themes (
                    theme_id, canonical_name, product_area, summary, status,
                    first_observed, last_observed, report_count, unique_customers,
                    trend_direction, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'possible', ?, ?, 1, 1, 'new', ?, ?)
                ON CONFLICT(theme_id) DO UPDATE SET
                    summary = CASE
                        WHEN length(excluded.summary) > length(issue_themes.summary) THEN excluded.summary
                        ELSE issue_themes.summary
                    END,
                    updated_at = excluded.updated_at
                """,
                (
                    theme_id,
                    canonical_name,
                    product_area.lower(),
                    summary,
                    feedback_date,
                    feedback_date,
                    now_iso,
                    now_iso,
                ),
            )

            conn.execute(
                """
                INSERT INTO feedback_theme_links (
                    feedback_id, theme_id, link_status, confidence, explanation,
                    related_feedback_ids_json, hindsight_context_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(feedback_id, theme_id) DO UPDATE SET
                    link_status = excluded.link_status,
                    confidence = excluded.confidence,
                    explanation = excluded.explanation,
                    related_feedback_ids_json = excluded.related_feedback_ids_json,
                    hindsight_context_json = excluded.hindsight_context_json
                """,
                (
                    feedback_id,
                    theme_id,
                    link_status,
                    confidence,
                    explanation,
                    json.dumps(related_feedback_ids),
                    json.dumps(hindsight_context),
                    now_iso,
                ),
            )

            self._recompute_theme_stats_in_tx(conn, theme_id, now_iso)

    @staticmethod
    def _recompute_theme_stats_in_tx(conn: sqlite3.Connection, theme_id: str, now_iso: str) -> None:
        """Deterministically recompute counts, unique customers, status, and trend from stored links."""
        rows = conn.execute(
            """
            SELECT f.feedback_id, f.customer_ref, f.date, l.link_status, l.confidence
            FROM feedback_theme_links l
            INNER JOIN feedback_items f ON l.feedback_id = f.feedback_id
            WHERE l.theme_id = ?
            ORDER BY f.date ASC
            """,
            (theme_id,),
        ).fetchall()

        if not rows:
            return

        report_count = len(rows)
        unique_customers = len({str(r["customer_ref"]) for r in rows})
        dates = [str(r["date"]) for r in rows]
        first_obs = min(dates)
        last_obs = max(dates)
        confirmed_links = sum(1 for r in rows if r["link_status"] == "confirmed")

        status = "confirmed" if (unique_customers >= 2 or (report_count >= 2 and confirmed_links >= 1)) else "possible"

        # Deterministic trend based on recent 7-day window vs prior 7-day window anchored at last_obs
        anchor = dt.date.fromisoformat(last_obs)
        curr_start = anchor - dt.timedelta(days=6)
        prev_end = curr_start - dt.timedelta(days=1)
        prev_start = prev_end - dt.timedelta(days=6)

        curr_cnt = sum(1 for d in dates if curr_start <= dt.date.fromisoformat(d) <= anchor)
        prev_cnt = sum(1 for d in dates if prev_start <= dt.date.fromisoformat(d) <= prev_end)

        if report_count == 1 or (prev_cnt == 0 and curr_cnt <= 1):
            trend = "new"
        elif curr_cnt > prev_cnt:
            trend = "increasing"
        elif curr_cnt < prev_cnt:
            trend = "decreasing"
        else:
            trend = "stable"

        conn.execute(
            """
            UPDATE issue_themes
            SET status = ?,
                first_observed = ?,
                last_observed = ?,
                report_count = ?,
                unique_customers = ?,
                trend_direction = ?,
                updated_at = ?
            WHERE theme_id = ?
            """,
            (status, first_obs, last_obs, report_count, unique_customers, trend, now_iso, theme_id),
        )

    def list_issue_themes(self) -> list[IssueThemeSummary]:
        """Return all persisted issue themes ordered by unique customers and report count."""
        with self._connect() as conn:
            theme_rows = conn.execute(
                """
                SELECT * FROM issue_themes
                ORDER BY unique_customers DESC, report_count DESC, last_observed DESC
                """
            ).fetchall()

            summaries: list[IssueThemeSummary] = []
            for t in theme_rows:
                tid = str(t["theme_id"])
                link_rows = conn.execute(
                    """
                    SELECT f.source, l.hindsight_context_json
                    FROM feedback_theme_links l
                    INNER JOIN feedback_items f ON l.feedback_id = f.feedback_id
                    WHERE l.theme_id = ?
                    """,
                    (tid,),
                ).fetchall()

                sources = sorted({str(r["source"]) for r in link_rows})
                hindsight_seen: set[str] = set()
                hindsight_highlights: list[str] = []
                for r in link_rows:
                    for mem in json.loads(r["hindsight_context_json"] or "[]"):
                        if mem not in hindsight_seen:
                            hindsight_seen.add(mem)
                            hindsight_highlights.append(mem)
                            if len(hindsight_highlights) >= 4:
                                break
                    if len(hindsight_highlights) >= 4:
                        break

                uc = int(t["unique_customers"])
                rc = int(t["report_count"])
                area = str(t["product_area"])
                if uc >= 2:
                    rec = (
                        f"Multi-customer issue across {uc} unique customers ({rc} reports) in '{area}'. "
                        "Inspect supporting quotes and reproduce across affected surfaces without assuming a single root cause."
                    )
                else:
                    rec = (
                        f"Single-customer signal ({uc} customer, {rc} report) in '{area}'. "
                        "Do not treat as a recurring customer problem until additional independent customers report similar symptoms."
                    )

                summaries.append(
                    IssueThemeSummary(
                        theme_id=tid,
                        canonical_name=str(t["canonical_name"]),
                        product_area=area,
                        summary=str(t["summary"]),
                        status=t["status"],
                        first_observed=str(t["first_observed"]),
                        last_observed=str(t["last_observed"]),
                        report_count=rc,
                        unique_customers=uc,
                        trend_direction=t["trend_direction"],
                        sources=sources,
                        hindsight_highlights=hindsight_highlights,
                        recommended_investigation=rec,
                    )
                )
        return summaries

    def get_issue_theme_detail(self, theme_id: str) -> Optional[tuple[IssueThemeSummary, list[LinkedFeedbackEvidence]]]:
        """Return a theme summary and all linked feedback evidence items."""
        themes = [t for t in self.list_issue_themes() if t.theme_id == theme_id]
        if not themes:
            return None

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.feedback_id, f.feedback_text, f.date, f.source, f.product_category,
                       f.customer_ref, a.sentiment, a.confidence AS ai_confidence,
                       l.link_status, l.confidence AS link_confidence, l.explanation,
                       l.related_feedback_ids_json, l.hindsight_context_json
                FROM feedback_theme_links l
                INNER JOIN feedback_items f ON l.feedback_id = f.feedback_id
                LEFT JOIN feedback_analyses a ON f.feedback_id = a.feedback_id
                WHERE l.theme_id = ?
                ORDER BY f.date DESC, f.created_at DESC
                """,
                (theme_id,),
            ).fetchall()

        evidence = [
            LinkedFeedbackEvidence(
                feedback_id=str(r["feedback_id"]),
                feedback_text=str(r["feedback_text"]),
                date=str(r["date"]),
                source=str(r["source"]),
                product_category=str(r["product_category"]),
                customer_ref=str(r["customer_ref"]),
                sentiment=r["sentiment"],
                ai_confidence=float(r["ai_confidence"]) if r["ai_confidence"] is not None else None,
                link_status=r["link_status"],
                link_confidence=float(r["link_confidence"]),
                explanation=str(r["explanation"]),
                related_feedback_ids=json.loads(r["related_feedback_ids_json"] or "[]"),
                hindsight_context=json.loads(r["hindsight_context_json"] or "[]"),
            )
            for r in rows
        ]
        return themes[0], evidence

    def count_linked_feedback(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(DISTINCT feedback_id) AS cnt FROM feedback_theme_links").fetchone()
            return int(row["cnt"]) if row else 0

    def get_issue_growth_series(self) -> list[IssueGrowthPoint]:
        """Compute daily and cumulative linked issue report counts deterministically."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.date, COUNT(DISTINCT l.feedback_id) AS reports
                FROM feedback_theme_links l
                INNER JOIN feedback_items f ON l.feedback_id = f.feedback_id
                GROUP BY f.date
                ORDER BY f.date ASC
                """
            ).fetchall()
        cumulative = 0
        series: list[IssueGrowthPoint] = []
        for r in rows:
            cnt = int(r["reports"])
            cumulative += cnt
            series.append(
                IssueGrowthPoint(
                    date=str(r["date"]),
                    reports=cnt,
                    cumulative_reports=cumulative,
                )
            )
        return series

    @staticmethod
    def compute_total_pages(total: int, page_size: int) -> int:
        if total <= 0:
            return 1
        return math.ceil(total / max(page_size, 1))

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> FeedbackRecord:
        analysis: Optional[AnalysisResult] = None
        if row["sentiment"] is not None:
            analysis = AnalysisResult(
                sentiment=row["sentiment"],
                sentiment_score=float(row["sentiment_score"]),
                confidence=float(row["confidence"]),
                uncertainty_reason=row["uncertainty_reason"],
                topics=json.loads(row["topics_json"] or "[]"),
                pain_points=json.loads(row["pain_points_json"] or "[]"),
                feature_requests=json.loads(row["feature_requests_json"] or "[]"),
                product_category=row["analyzed_category"] or row["product_category"],
            )
        return FeedbackRecord(
            feedback_id=row["feedback_id"],
            customer_ref=row["customer_ref"],
            feedback_text=row["feedback_text"],
            date=row["date"],
            source=row["source"],
            product_category=row["product_category"],
            is_demo=bool(row["is_demo"]),
            created_at=row["created_at"],
            analysis=analysis,
            model_name=row["model_name"],
            analyzed_at=row["analyzed_at"],
            hindsight_retained=bool(row["hindsight_retained"]),
        )
