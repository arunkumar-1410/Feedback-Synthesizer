"""Hindsight Cloud memory service reusing the verified bank and safe connection lifecycle."""

from __future__ import annotations

import logging
import re
import time
from typing import Callable, Optional

from hindsight_client import Hindsight

from app.config import Settings, redact_secrets
from app.models import FeedbackRecord, HindsightMemoryItem

logger = logging.getLogger(__name__)

_MEMORY_SUFFIX_RE = re.compile(r"\s*\|\s*(?:When|Where|Involving):.*$", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")


class HindsightServiceError(RuntimeError):
    """Raised when Hindsight Cloud operations fail."""


def normalize_memory_key(text: str) -> str:
    """Normalize memory text for deduplicating repeated/overlapping Hindsight recall results."""
    base = _MEMORY_SUFFIX_RE.sub("", text.strip())
    return _SPACE_RE.sub(" ", base).strip().lower().rstrip(".")


def deduplicate_memories(items: list[HindsightMemoryItem]) -> list[HindsightMemoryItem]:
    """Deduplicate overlapping or repeated Hindsight recall results while preserving order."""
    seen: set[str] = set()
    deduped: list[HindsightMemoryItem] = []
    for item in items:
        key = normalize_memory_key(item.text)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


class HindsightService:
    """Manages retain and recall against the existing `feedback-synthesizer` Hindsight bank."""

    def __init__(
        self,
        settings: Settings,
        client_factory: Optional[Callable[[], Hindsight]] = None,
    ) -> None:
        self._settings = settings
        self._client_factory = client_factory

    def _create_client(self) -> Hindsight:
        if self._client_factory is not None:
            return self._client_factory()
        if not self._settings.hindsight_configured:
            raise HindsightServiceError("Hindsight credentials are not configured.")
        return Hindsight(
            base_url=self._settings.hindsight_api_url,
            api_key=self._settings.hindsight_api_key,
        )

    def retain_feedback(self, record: FeedbackRecord) -> None:
        """Retain a single deduplicated feedback record with full metadata and document_id."""
        content = (
            f"Customer feedback ({record.date}, source: {record.source}, "
            f"category: {record.product_category}): {record.feedback_text}"
        )
        metadata: dict[str, str] = {
            "source": record.source,
            "date": record.date,
            "category": record.product_category,
            "feedback_id": record.feedback_id,
        }
        if record.analysis is not None:
            metadata["sentiment"] = record.analysis.sentiment

        self._with_retry(
            operation_name="retain",
            fn=lambda client: client.retain(
                bank_id=self._settings.hindsight_bank_id,
                content=content,
                timestamp=record.date,
                document_id=record.feedback_id,
                metadata=metadata,
            ),
        )

    def recall_context(self, query: str, max_results: int = 10) -> list[HindsightMemoryItem]:
        """Recall and deduplicate historical context from the existing Hindsight bank."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        result = self._with_retry(
            operation_name="recall",
            fn=lambda client: client.recall(
                bank_id=self._settings.hindsight_bank_id,
                query=cleaned_query,
            ),
        )

        raw_items: list[HindsightMemoryItem] = []
        for mem in getattr(result, "results", []) or []:
            text = getattr(mem, "text", None)
            if not text:
                continue
            raw_meta = getattr(mem, "metadata", None) or {}
            safe_meta = {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}
            raw_items.append(HindsightMemoryItem(text=str(text).strip(), metadata=safe_meta))

        return deduplicate_memories(raw_items)[:max_results]

    def _with_retry(self, operation_name: str, fn: Callable[[Hindsight], object]):
        max_attempts = max(1, self._settings.max_retries)
        last_err: Optional[str] = None

        for attempt in range(1, max_attempts + 1):
            client = self._create_client()
            try:
                return fn(client)
            except Exception as exc:
                safe_msg = redact_secrets(f"Hindsight {operation_name} error: {type(exc).__name__}", self._settings)
                last_err = safe_msg
                logger.warning("Hindsight %s attempt %d/%d failed: %s", operation_name, attempt, max_attempts, safe_msg)
                if attempt < max_attempts:
                    time.sleep(min(1.5 * attempt, 5.0))
                    continue
                raise HindsightServiceError(safe_msg) from exc
            finally:
                try:
                    client.close()
                except Exception:
                    pass

        raise HindsightServiceError(last_err or f"Hindsight {operation_name} failed")
