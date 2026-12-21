"""Small shared helpers for the Trioxide Test server."""

from __future__ import annotations

import hashlib
import threading
import time
import urllib.parse
from pathlib import Path


def now_ts() -> float:
    return time.time()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def safe_http_url(value: str) -> str | None:
    try:
        parsed = urllib.parse.urlparse(value)
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    if len(value) > 300:
        return None
    return value


class RateLimiter:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.hits: dict[str, list[float]] = {}
        self.calls = 0

    def allow(self, key: str, limit: int, window_seconds: float = 60.0) -> bool:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self.lock:
            self.calls += 1
            if self.calls % 256 == 0 or len(self.hits) > 4096:
                stale = [
                    bucket for bucket, stamps in self.hits.items()
                    if not stamps or stamps[-1] <= now - 3600.0
                ]
                for bucket in stale:
                    del self.hits[bucket]
            entries = [stamp for stamp in self.hits.get(key, []) if stamp > cutoff]
            if len(entries) >= limit:
                self.hits[key] = entries
                return False
            entries.append(now)
            self.hits[key] = entries
            return True


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    value = int(max(0, seconds))
    if value < 60:
        return f"{value}s"
    if value < 3600:
        return f"{value // 60}m"
    if value < 86400:
        return f"{value // 3600}h {value % 3600 // 60}m"
    return f"{value // 86400}d {value % 86400 // 3600}h"
