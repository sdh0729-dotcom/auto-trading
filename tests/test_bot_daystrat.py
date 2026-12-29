from datetime import date, datetime
from decimal import Decimal

import numpy as np
import pandas as pd

from autotrade.app.paper.ledger import KST
from autotrade.bot import daystrat as s
from autotrade.bot.intraday import Candle


def cd(h, m, o, hi, lo, cl, v):
    return Candle(datetime(2026, 12, 23, h, m, tzinfo=KST), o, hi, lo, cl, v)


def first15(high=110):
    return [cd(9, m, 100, high if m == 5 else 105, 99, 100, 10) for m in range(1, 16)]


def test_d1_breaks_after_0915_with_volume():
    cs = first15() + [cd(9, 16, 110, 112, 109, 111, 100)]
    assert s.d1_signal(cs, 111, avg_daily_volume=1000)          # 250 >= 100
    assert not s.d1_signal(cs, 110, avg_daily_volume=1000)      # not above 110
    assert not s.d1_signal(cs, 111, avg_daily_volume=5000)      # volume short of 10%
    assert not s.d1_signal(first15(), 111, avg_daily_volume=1)  # still inside 09:15


def test_d1_ignores_untraded_minutes_but_needs_the_window_to_end():
    cs = first15()[3:] + [cd(9, 16, 110, 112, 109, 111, 100)]
    assert s.d1_signal(cs, 200, avg_daily_volume=1)
    assert not s.d1_signal(first15()[:10], 200, avg_daily_volume=1)


def test_windows_follow_a_late_open():
    from datetime import time
    assert s.shifted(s.D1_WINDOW, time(10, 0)) == (time(10, 15), time(12, 0))
    assert s.shifted(s.D4_WINDOW, time(9, 0)) == s.D4_WINDOW


def test_d2_gap_and_d4_gap_bounds():
    assert s.d2_gap_ok(98, 100) and s.d2_gap_ok(105, 100)
    assert not s.d2_gap_ok(97, 100) and not s.d2_gap_ok(106, 100)
    assert s.d4_gap_ok(105, 100) and not s.d4_gap_ok(106, 100)
    assert s.d4_gap_ok(90, 100)


def bars(prices):
    return [cd(9, 10 + i, p, p, p, p, 100) for i, p in enumerate(prices)]


def test_d2_states():
    prev = 10000
    assert s.d2_state(bars([10100, 10200]), prev) == "waiting"
    assert s.d2_state(bars([10400, 10500, 10600]), prev) == "strong"
    assert s.d2_state(bars([10400, 10400, 10400, 10340]), prev) == "pulled"
    assert s.d2_state(bars([10400, 10400, 10400, 10340, 10440]), prev) == "buy"


def test_d2_excluded_when_far_below_vwap():
    assert s.d2_state(bars([10400, 10400, 10400, 10300]), 10000) == "excluded"
    assert s.d2_state(bars([10400, 10400, 10400, 10300, 10500]), 10000) == "excluded"


def table(vals, idx):
    return pd.DataFrame(vals, index=idx)


def test_d3_candidates_filters_and_orders():
    idx = pd.bdate_range("2026-11-01", periods=22)
    names = [f"{i:06d}" for i in range(1, 121)]
    close = pd.DataFrame(1000.0, index=idx, columns=names)
    volume = pd.DataFrame({n: 1000.0 * (200 - i) for i, n in enumerate(names)}, index=idx)
    foreign = pd.DataFrame(1.0, index=idx, columns=names)
    inst = pd.DataFrame(1.0, index=idx, columns=names)
    asof = idx[-1]
    for n in ("000001", "000002", "000050", "000110"):
        close.loc[asof, n] = 900.0                      # -10%
    inst.loc[asof, "000002"] = -5.0
    foreign.loc[asof, "000002"] = 1.0                   # sum -4: out
    close.loc[asof, "000003"] = 960.0                   # -4%: out
    got = s.d3_candidates(close, volume, foreign, inst, asof)
    assert got == ["000001", "000050"]                  # 000110 is outside the top 100


def test_d3_candidates_skips_names_without_flow_data():
    """Top-turnover names the flow tables do not cover (new codes, ETFs) cannot qualify;
    they must be skipped, not crash the whole list (12-28: KeyError '0158J0')."""
    idx = pd.bdate_range("2026-11-01", periods=22)
    names = [f"{i:06d}" for i in range(1, 11)] + ["0158J0"]
    close = pd.DataFrame(1000.0, index=idx, columns=names)
    volume = pd.DataFrame({n: 1000.0 * (100 - i) for i, n in enumerate(names)}, index=idx)
    volume["0158J0"] = 1e9                              # biggest turnover, no flow data
    covered = [n for n in names if n != "0158J0"]
    foreign = pd.DataFrame(1.0, index=idx, columns=covered)
    inst = pd.DataFrame(1.0, index=idx, columns=covered)
    asof = idx[-1]
    close.loc[asof, "0158J0"] = 900.0
    close.loc[asof, "000002"] = 900.0
    assert s.d3_candidates(close, volume, foreign, inst, asof) == ["000002"]


def test_d3_signal():
    cs = [cd(9, 1, 100, 101, 95, 96, 5), cd(9, 6, 96, 97, 95, 97, 5)]
    assert s.d3_signal(cs, 101)                      # >= 95*1.01 and > open 100
    assert not s.d3_signal(cs, 99)
    assert not s.d3_signal([], 101)
