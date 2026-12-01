from __future__ import annotations

import threading
import time


class RateLimiter:
    """Per-group minimum spacing (1/rate seconds) between calls. Safe to share between
    threads: callers of one group queue behind each other, other groups are not held up."""

    def __init__(self, rates: dict[str, float]):
        self._interval = {g: 1.0 / r for g, r in rates.items()}
        self._next_ok: dict[str, float] = {}
        self._locks = {g: threading.Lock() for g in rates}

    def acquire(self, group: str) -> None:
        interval = self._interval[group]  # KeyError on unknown group is intentional
        with self._locks[group]:
            now = time.monotonic()
            wait = self._next_ok.get(group, now) - now
            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
            self._next_ok[group] = now + interval
