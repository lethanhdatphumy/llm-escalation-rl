"""Rate limiting and retry with exponential backoff."""
from __future__ import annotations

import random
import time
import urllib.error

TRANSIENT_CODES = {429, 500, 502, 503, 504}


class DailyLimitReached(Exception):
    """Raised when this run has used up the tier's per-day request budget."""


class GaveUp(Exception):
    """Raised when a call still fails after all retries."""


class RateLimiter:
    """Spaces calls to respect requests/minute, and counts requests/day."""

    def __init__(self, rpm: int | None, rpd: int | None):
        self.min_gap = 60.0 / rpm if rpm else 0.0
        self.rpd = rpd
        self.calls_today = 0
        self._last = 0.0

    def wait(self) -> None:
        if self.rpd is not None and self.calls_today >= self.rpd:
            raise DailyLimitReached(f"used {self.calls_today} of {self.rpd} requests")
        gap = time.monotonic() - self._last
        if gap < self.min_gap:
            time.sleep(self.min_gap - gap)
        self._last = time.monotonic()
        self.calls_today += 1


def is_transient(err: Exception) -> bool:
    """True for errors worth retrying: overload, rate limit, server or network trouble."""
    code = getattr(err, "code", None)  # Google SDK errors and urllib HTTPError have .code
    if code is not None:
        return code in TRANSIENT_CODES
    return isinstance(err, (urllib.error.URLError, TimeoutError, ConnectionError))


def call_with_backoff(fn, *args, limiter: RateLimiter | None = None,
                      max_tries: int = 8, base: float = 5.0, cap: float = 300.0):
    """Call fn(*args). On a transient error wait base*2**k seconds (+ jitter) and retry."""
    for attempt in range(max_tries):
        if limiter is not None:
            limiter.wait()
        try:
            return fn(*args)
        except Exception as err:
            if not is_transient(err):
                raise
            if attempt == max_tries - 1:
                raise GaveUp(f"still failing after {max_tries} tries: {err}") from err
            delay = min(cap, base * 2 ** attempt) + random.uniform(0, 1)
            print(f"  transient error ({str(err)[:60]}); retry in {delay:.0f}s", flush=True)
            time.sleep(delay)