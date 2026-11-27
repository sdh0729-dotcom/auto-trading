"""Day-trade event helpers (autotrade.rules.daytrade._events)."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from autotrade.disclosure import events as E
from autotrade.rules.daytrade._events import intraday_times, negative_blocked, open_pairs
from tests.fixtures import make_panel

SYMS = ["A", "B"]


def panel(rows=()):
    """rows: dicts with symbol, row, and optional direction / bundle / size_ok / at."""
    p = make_panel(40, SYMS, seed=3)
    recs = []
    for n, r in enumerate(rows):
        d = r.get("direction", 1)
        b = r.get("bundle", "positive" if d == 1 else None)
        recs.append({"symbol": r["symbol"], "signal_date": p.close.index[r["row"]],
                     "event": "e", "direction": d, "size": np.nan,
                     "size_ok": r.get("size_ok", True),
                     "bundle_a": b == "bundle_a" or (d == 1 and b != "bundle_b"),
                     "bundle_b": b == "bundle_b", "positive": d == 1,
                     "filing_id": f"x{n}",
                     "accepted_at": pd.Timestamp(r["at"], tz="UTC") if "at" in r
                     else pd.NaT})
    ev = pd.DataFrame(recs, columns=E.EVENT_COLUMNS)
    ev["accepted_at"] = pd.to_datetime(ev["accepted_at"], utc=True)
    return replace(p, events=ev)


def test_open_pairs_are_next_row():
    p = panel([{"symbol": "A", "row": 10}])
    assert list(open_pairs(p, "positive")) == [(p.close.index[11], "A")]


def test_open_pairs_respect_bundle_and_size():
    p = panel([{"symbol": "A", "row": 10, "bundle": "bundle_b"},
               {"symbol": "B", "row": 12, "size_ok": False}])
    assert len(open_pairs(p, "bundle_a")) == 0
    assert list(open_pairs(p, "bundle_b")) == [(p.close.index[11], "A")]


def test_open_pairs_drop_event_on_last_row():
    p = panel([{"symbol": "A", "row": len(make_panel(40, SYMS, seed=3).close) - 1}])
    out = open_pairs(p, "positive")
    assert len(out) == 0 and list(out.names) == ["day", "symbol"]


def test_intraday_times_earliest_per_symbol_day():
    p = panel([{"symbol": "A", "row": 5, "at": "2024-01-08 15:02"},
               {"symbol": "A", "row": 5, "at": "2024-01-08 14:10"},
               {"symbol": "A", "row": 5},
               {"symbol": "B", "row": 7}])
    out = intraday_times(p, "positive")
    assert len(out) == 1
    assert out.loc[(p.close.index[5], "A")] == pd.Timestamp("2024-01-08 14:10", tz="UTC")


def test_negative_blocked_rows():
    p = panel([{"symbol": "A", "row": 10, "direction": -1}])
    idx = p.close.index
    assert list(negative_blocked(p)) == [(idx[11], "A"), (idx[12], "A")]


def test_helpers_need_events():
    p = replace(panel(), events=None)
    for fn in (lambda: open_pairs(p, "positive"), lambda: intraday_times(p, "positive"),
               lambda: negative_blocked(p)):
        with pytest.raises(ValueError):
            fn()
