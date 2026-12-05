"""The app's threads (engine, auto-sell, pages) may all want the calendar first at once;
building it concurrently corrupts it (seen live as `Length of values ... does not match`)."""
from __future__ import annotations

import threading
import time

import exchange_calendars as xc

from autotrade.data import sessions


def test_the_calendar_is_built_once_and_never_by_two_threads_at_once(monkeypatch):
    real, inside, seen = xc.get_calendar, [], []

    def slow(*args, **kwargs):
        inside.append(1)
        seen.append(len(inside))
        time.sleep(0.2)
        try:
            return real(*args, **kwargs)
        finally:
            inside.pop()

    monkeypatch.setattr(xc, "get_calendar", slow)
    sessions._build.cache_clear()
    out, gate = [], threading.Barrier(4)

    def run():
        gate.wait()
        out.append(len(sessions.sessions("kr", "2026-12-07", "2026-12-07")))

    threads = [threading.Thread(target=run) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    sessions._build.cache_clear()
    assert out == [1, 1, 1, 1] and seen == [1]
