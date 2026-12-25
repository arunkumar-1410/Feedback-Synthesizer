"""Configuration and secret redaction utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BACKEND_DIR / ".env"

# Load backend/.env without overriding existing process env vars
load_dotenv(dotenv_path=ENV_PATH, override=False)


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    hindsight_api_url: str
    hindsight_api_key: str
    hindsight_bank_id: str
    groq_api_key: str
    groq_model: str
    database_path: Path
    max_upload_bytes: int
    request_timeout_seconds: float
    max_retries: int
    pii_salt: str
    cors_origins: tuple[str, ...]
    ingest_api_key: str = ""
    rate_limit_requests: int = 30
    rate_limit_window_seconds: int = 60
    alert_webhook_url: str = ""
    alert_negative_threshold_pct: float = 60.0
    alert_min_sample_size: int = 5

    @property
    def hindsight_configured(self) -> bool:
        return bool(self.hindsight_api_url and self.hindsight_api_key and self.hindsight_bank_id)

    @property
    def groq_configured(self) -> bool:
        return bool(self.groq_api_key)

    @property
    def ingest_key_configured(self) -> bool:
        return bool(self.ingest_api_key)

    def secret_values(self) -> tuple[str, ...]:
        """Return non-empty secret values for log/error redaction."""
        candidates = (
            self.hindsight_api_key,
            self.groq_api_key,
            self.pii_salt,
            self.ingest_api_key,
            self.alert_webhook_url,
        )
        return tuple(s for s in candidates if s and len(s) >= 6)


def get_settings() -> Settings:
    """Build Settings from current environment variables."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    default_db = BACKEND_DIR / "data" / "feedback.db"
    db_path = Path(os.getenv("DATABASE_PATH", str(default_db)))
    cors_raw = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173",
    )
    cors_origins = tuple(o.strip() for o in cors_raw.split(",") if o.strip())

    return Settings(
        hindsight_api_url=os.getenv("HINDSIGHT_API_URL", "").strip(),
        hindsight_api_key=os.getenv("HINDSIGHT_API_KEY", "").strip(),
        hindsight_bank_id=os.getenv("HINDSIGHT_BANK_ID", "feedback-synthesizer").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip(),
        database_path=db_path,
        max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024))),
        request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "20.0")),
        max_retries=int(os.getenv("MAX_RETRIES", "3")),
        pii_salt=os.getenv("PII_SALT", "feedback-synthesizer-local-salt").strip(),
        cors_origins=cors_origins,
        ingest_api_key=os.getenv("INGEST_API_KEY", "").strip(),
        rate_limit_requests=int(os.getenv("RATE_LIMIT_REQUESTS", "30")),
        rate_limit_window_seconds=int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60")),
        alert_webhook_url=os.getenv("ALERT_WEBHOOK_URL", "").strip(),
        alert_negative_threshold_pct=float(os.getenv("ALERT_NEGATIVE_THRESHOLD_PCT", "60.0")),
        alert_min_sample_size=int(os.getenv("ALERT_MIN_SAMPLE_SIZE", "5")),
    )


def redact_secrets(message: str, settings: Settings | None = None) -> str:
    """Replace any configured secret substrings in a message with [REDACTED]."""
    if not message:
        return message
    cfg = settings or get_settings()
    sanitized = message
    for secret in cfg.secret_values():
        if secret in sanitized:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized
