"""Thread-safe in-memory sliding-window rate limiter for ingestion endpoints."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import defaultdict, deque


class SlidingWindowRateLimiter:
    """Limits requests per (client_ip, key_fingerprint) within a rolling time window."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self._max_requests = max(1, max_requests)
        self._window_seconds = max(1, window_seconds)
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    @staticmethod
    def make_subject_key(client_ip: str, api_key: str | None = None) -> str:
        """Build a non-reversible subject key without storing raw API keys."""
        ip_part = (client_ip or "unknown").strip()
        if api_key:
            key_fp = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]
            return f"{ip_part}:{key_fp}"
        return f"{ip_part}:anon"

    def allow(self, subject_key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self._window_seconds

        with self._lock:
            q = self._buckets[subject_key]
            while q and q[0] <= cutoff:
                q.popleft()

            if len(q) >= self._max_requests:
                retry_after = max(1, int(self._window_seconds - (now - q[0])) + 1)
                return False, retry_after

            q.append(now)
            return True, 0

    def configure(self, max_requests: int, window_seconds: int) -> None:
        with self._lock:
            self._max_requests = max(1, max_requests)
            self._window_seconds = max(1, window_seconds)

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
