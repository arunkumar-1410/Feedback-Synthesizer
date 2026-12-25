"""Modular feedback ingestion adapters with streaming CSV parsing and strict validation."""

from __future__ import annotations

import csv
import datetime as dt
import io
from abc import ABC, abstractmethod
from typing import Any, BinaryIO, Iterator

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
    """Adapter for Zendesk support ticket webhook payloads."""

    source_type = "zendesk"

    @staticmethod
    def normalize_zendesk_payload(payload: dict[str, Any]) -> FeedbackIn:
        """Normalize nested or flat Zendesk webhook JSON into a validated FeedbackIn."""
        if not isinstance(payload, dict):
            raise AdapterValidationError("Zendesk webhook payload must be a JSON object.")

        ticket = payload.get("ticket") if isinstance(payload.get("ticket"), dict) else payload
        subject = str(ticket.get("subject") or "").strip()
        description = str(ticket.get("description") or ticket.get("comment") or "").strip()

        if subject and description and subject.lower() not in description.lower():
            feedback_text = f"{subject}: {description}"
        else:
            feedback_text = description or subject

        if not feedback_text:
            raise AdapterValidationError("Zendesk payload must include ticket subject or description.")

        requester = ticket.get("requester") if isinstance(ticket.get("requester"), dict) else {}
        customer_id = str(
            requester.get("email")
            or requester.get("id")
            or ticket.get("requester_email")
            or ticket.get("requester_id")
            or ticket.get("customer_id")
            or ticket.get("id")
            or "zendesk_anonymous"
        ).strip()

        raw_date = str(ticket.get("created_at") or ticket.get("updated_at") or "").strip()
        date_str = raw_date[:10] if len(raw_date) >= 10 else dt.date.today().isoformat()

        tags = ticket.get("tags") if isinstance(ticket.get("tags"), list) else []
        category = str(ticket.get("product_category") or ticket.get("category") or (tags[0] if tags else "general"))

        try:
            return FeedbackIn(
                feedback_text=feedback_text,
                date=date_str,
                source="zendesk",
                customer_id=customer_id,
                product_category=category,
                is_demo=False,
            )
        except ValidationError as exc:
            raise AdapterValidationError(f"Invalid Zendesk ticket payload: {exc.errors()[0].get('msg', 'invalid')}") from exc

    def iter_items(self) -> Iterator[tuple[int, FeedbackIn | str]]:
        raise NotImplementedError("Use normalize_zendesk_payload for webhook ingestion.")


class SurveyAdapter(FeedbackSourceAdapter):
    """Adapter for Typeform / survey webhook payloads."""

    source_type = "typeform"

    @staticmethod
    def normalize_typeform_payload(payload: dict[str, Any]) -> FeedbackIn:
        """Normalize Typeform webhook JSON or flat survey JSON into a validated FeedbackIn."""
        if not isinstance(payload, dict):
            raise AdapterValidationError("Typeform webhook payload must be a JSON object.")

        form_resp = payload.get("form_response") if isinstance(payload.get("form_response"), dict) else None
        if form_resp is not None:
            answers = form_resp.get("answers") if isinstance(form_resp.get("answers"), list) else []
            text_parts: list[str] = []
            email_val: str | None = None
            for ans in answers:
                if not isinstance(ans, dict):
                    continue
                if ans.get("type") == "email" and ans.get("email"):
                    email_val = str(ans["email"]).strip()
                elif ans.get("text"):
                    text_parts.append(str(ans["text"]).strip())
                elif isinstance(ans.get("choice"), dict) and ans["choice"].get("label"):
                    text_parts.append(str(ans["choice"]["label"]).strip())

            feedback_text = " | ".join(p for p in text_parts if p)
            hidden = form_resp.get("hidden") if isinstance(form_resp.get("hidden"), dict) else {}
            customer_id = str(
                hidden.get("customer_id")
                or hidden.get("email")
                or email_val
                or form_resp.get("token")
                or "typeform_anonymous"
            ).strip()
            raw_date = str(form_resp.get("submitted_at") or "").strip()
            date_str = raw_date[:10] if len(raw_date) >= 10 else dt.date.today().isoformat()
            category = str(hidden.get("product_category") or hidden.get("category") or "general").strip()
        else:
            feedback_text = str(payload.get("feedback_text") or payload.get("answer") or "").strip()
            customer_id = str(
                payload.get("customer_id") or payload.get("email") or payload.get("response_id") or "typeform_anonymous"
            ).strip()
            raw_date = str(payload.get("submitted_at") or payload.get("date") or "").strip()
            date_str = raw_date[:10] if len(raw_date) >= 10 else dt.date.today().isoformat()
            category = str(payload.get("product_category") or payload.get("category") or "general").strip()

        if not feedback_text:
            raise AdapterValidationError("Typeform payload must include at least one text answer or feedback_text.")

        try:
            return FeedbackIn(
                feedback_text=feedback_text,
                date=date_str,
                source="typeform",
                customer_id=customer_id,
                product_category=category,
                is_demo=False,
            )
        except ValidationError as exc:
            raise AdapterValidationError(f"Invalid Typeform payload: {exc.errors()[0].get('msg', 'invalid')}") from exc

    def iter_items(self) -> Iterator[tuple[int, FeedbackIn | str]]:
        raise NotImplementedError("Use normalize_typeform_payload for webhook ingestion.")
