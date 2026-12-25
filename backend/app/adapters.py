"""Modular feedback ingestion adapters with streaming CSV parsing and strict validation."""

from __future__ import annotations

import csv
import io
from abc import ABC, abstractmethod
from typing import BinaryIO, Iterator

from pydantic import ValidationError

from app.models import FeedbackIn

REQUIRED_CSV_COLUMNS = frozenset({"feedback_text", "date", "source", "customer_id"})
ALLOWED_CSV_CONTENT_TYPES = frozenset(
    {
        "text/csv",
        "application/csv",
        "application/vnd.ms-excel",
        "text/plain",
        "application/octet-stream",
    }
)


class AdapterValidationError(ValueError):
    """Raised when an input file fails header, type, or size validation."""


class FeedbackSourceAdapter(ABC):
    """Abstract adapter interface for feedback sources (CSV, app reviews, support tickets, surveys)."""

    source_type: str

    @abstractmethod
    def iter_items(self) -> Iterator[tuple[int, FeedbackIn | str]]:
        """Yield (row_number, FeedbackIn | error_message) lazily."""


class CSVFeedbackAdapter(FeedbackSourceAdapter):
    """Streaming CSV adapter that validates headers and parses rows without loading full files."""

    source_type = "csv"

    def __init__(self, stream: BinaryIO, is_demo: bool = False) -> None:
        self._stream = stream
        self._is_demo = is_demo

    @staticmethod
    def validate_upload_metadata(
        filename: str | None,
        content_type: str | None,
        size_bytes: int | None,
        max_upload_bytes: int,
    ) -> None:
        """Validate filename extension, MIME type, and file size before parsing."""
        if not filename or not filename.lower().endswith(".csv"):
            raise AdapterValidationError("Only .csv files are supported.")
        if content_type and content_type.split(";")[0].strip().lower() not in ALLOWED_CSV_CONTENT_TYPES:
            raise AdapterValidationError("Unsupported file content type for CSV upload.")
        if size_bytes is not None and size_bytes > max_upload_bytes:
            max_mb = max_upload_bytes / (1024 * 1024)
            raise AdapterValidationError(f"File exceeds maximum allowed size of {max_mb:.1f} MB.")

    def iter_items(self) -> Iterator[tuple[int, FeedbackIn | str]]:
        """Stream CSV rows and yield validated FeedbackIn objects or safe error strings."""
        text_stream = io.TextIOWrapper(self._stream, encoding="utf-8-sig", newline="")
        try:
            reader = csv.DictReader(text_stream)
            if not reader.fieldnames:
                raise AdapterValidationError("CSV file is empty or missing a header row.")

            normalized_headers = {h.strip().lower(): h for h in reader.fieldnames if h}
            missing = REQUIRED_CSV_COLUMNS - set(normalized_headers.keys())
            if missing:
                missing_str = ", ".join(sorted(missing))
                raise AdapterValidationError(f"Missing required CSV columns: {missing_str}")

            for row_num, raw_row in enumerate(reader, start=2):
                # Map columns case-insensitively
                row = {
                    (k.strip().lower() if k else ""): (v.strip() if isinstance(v, str) else "")
                    for k, v in raw_row.items()
                }
                # Skip completely blank lines
                if not any(row.values()):
                    continue

                try:
                    item = FeedbackIn(
                        feedback_text=row.get("feedback_text", ""),
                        date=row.get("date", ""),
                        source=row.get("source", ""),
                        customer_id=row.get("customer_id", ""),
                        product_category=row.get("product_category") or "general",
                        is_demo=self._is_demo,
                    )
                    yield row_num, item
                except ValidationError as exc:
                    first_err = exc.errors()[0]
                    loc = ".".join(str(p) for p in first_err.get("loc", []))
                    msg = first_err.get("msg", "Invalid value")
                    yield row_num, f"Row {row_num} ({loc}): {msg}"
        except UnicodeDecodeError as exc:
            raise AdapterValidationError("CSV file must be valid UTF-8 encoded text.") from exc
        finally:
            text_stream.detach()


class AppReviewAdapter(FeedbackSourceAdapter):
    """Placeholder interface for future App Store / Play Store review ingestion."""

    source_type = "app_review"

    def iter_items(self) -> Iterator[tuple[int, FeedbackIn | str]]:
        raise NotImplementedError("AppReviewAdapter is reserved for future integration.")


class SupportTicketAdapter(FeedbackSourceAdapter):
    """Placeholder interface for future Zendesk / Intercom ticket ingestion."""

    source_type = "support_ticket"

    def iter_items(self) -> Iterator[tuple[int, FeedbackIn | str]]:
        raise NotImplementedError("SupportTicketAdapter is reserved for future integration.")


class SurveyAdapter(FeedbackSourceAdapter):
    """Placeholder interface for future NPS / CSAT survey ingestion."""

    source_type = "survey"

    def iter_items(self) -> Iterator[tuple[int, FeedbackIn | str]]:
        raise NotImplementedError("SurveyAdapter is reserved for future integration.")
