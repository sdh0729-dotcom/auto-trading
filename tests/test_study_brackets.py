"""Exit rules compared on the same entries (descriptive study)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from autotrade.config import load_market_raw
from autotrade.costs import CostModel
from autotrade.study import brackets
from autotrade.types import META_COLUMNS, Panel

DATES = pd.bdate_range("2023-01-02", periods=10)
MARKET = replace(load_market_raw("kr"), commission_rate=0.001)


def panel(close: list, **changes) -> Panel:
    base = pd.DataFrame({"A": close}, index=DATES, dtype=float)
    frames = {c: base.copy() for c in ("open", "high", "low", "close")}
    for column, values in changes.items():
        for i, v in values.items():
            frames[column].iat[i, 0] = v
    meta = pd.DataFrame(index=pd.Index(["A"], name="symbol"), columns=META_COLUMNS)
    return Panel(frames["open"], frames["high"], frames["low"], frames["close"], base * 0 + 1, meta)


def one(p: Panel, horizon=3, stop=None, take=None, target_first=False, day=0) -> dict:
    mask = pd.DataFrame(False, index=DATES, columns=["A"])
    mask.iat[day, 0] = True
    got = brackets.trades(p, mask, horizon, stop, take, target_first)
    assert len(got) == 1
    return got.iloc[0].to_dict()


FLAT = [10_000] * 10


def test_hold_enters_next_open_and_leaves_after_horizon():
    got = one(panel(FLAT, open={1: 9_000, 4: 9_900}))
    assert got["entry"] == 9_000 and got["exit"] == 9_900
    assert got["days"] == 3 and got["reason"] == "time" and got["date"] == DATES[0]


def test_stop_and_target_and_same_day():
    p = panel(FLAT, low={2: 9_000}, high={2: 11_000})
    assert one(p, stop=0.03, take=0.06)["reason"] == "stop"
    assert one(p, stop=0.03, take=0.06)["exit"] == pytest.approx(9_700)
    first = one(p, stop=0.03, take=0.06, target_first=True)
    assert first["reason"] == "target" and first["exit"] == pytest.approx(10_600)
    assert one(p, take=0.06)["reason"] == "target"
    assert one(p, stop=0.03)["reason"] == "stop"


def test_gaps_fill_at_the_open():
    down = one(panel(FLAT, open={2: 8_000}, low={2: 8_000}), stop=0.03, take=0.06)
    assert down["reason"] == "stop" and down["exit"] == 8_000
    up = one(panel(FLAT, open={2: 12_000}, high={2: 12_000}), stop=0.03, take=0.06)
    assert up["reason"] == "target" and up["exit"] == 12_000


def test_the_exit_day_open_comes_before_its_range():
    got = one(panel(FLAT, low={4: 9_000}), stop=0.03, take=0.06)
    assert got["reason"] == "time" and got["exit"] == 10_000


def test_halted_exit_waits_for_the_next_open_and_a_gone_symbol_takes_the_last_close():
    halted = FLAT[:4] + [np.nan, np.nan] + [10_500] + FLAT[7:]
    got = one(panel(halted))
    assert got["exit"] == 10_500 and got["days"] == 5
    gone = FLAT[:2] + [9_100] + [np.nan] * 7
    got = one(panel(gone))
    assert got["exit"] == 9_100


def test_no_entry_without_an_open_or_without_enough_days_left():
    mask = pd.DataFrame(False, index=DATES, columns=["A"])
    mask.iloc[[0, 8], 0] = True                      # day 8: no horizon left
    p = panel(FLAT, open={1: np.nan})                # day 0: no open to buy at
    assert brackets.trades(p, mask, 3, None, None).empty


def test_net_matches_the_cost_model():
    p = panel(FLAT, open={4: 11_000})
    got = brackets.returns(brackets.trades(p, pd.DataFrame(
        True, index=DATES[:1], columns=["A"]), 3, None, None), MARKET)
    costs = CostModel(MARKET, lambda s: "stock")
    expected = costs.fill_cash("A", "sell", 1, 11_000) / costs.fill_cash("A", "buy", 1, 10_000) - 1
    assert got["net"].iloc[0] == pytest.approx(expected)
    assert got["gross"].iloc[0] == pytest.approx(0.10)


def test_newey_west_t_shrinks_for_overlapping_series():
    rng = np.random.default_rng(0)
    base = rng.normal(0.2, 1.0, 400)
    smooth = pd.Series(base).rolling(10).mean().dropna().to_numpy()
    assert brackets.newey_west_t(smooth, 10) < 0.6 * brackets.newey_west_t(smooth, 0)
    assert np.isnan(brackets.newey_west_t(np.ones(5), 2))


def test_study_and_report_over_both_groups():
    dates = pd.bdate_range("2016-01-04", periods=200)
    rng = np.random.default_rng(1)
    close = pd.DataFrame(10_000 * np.exp(np.cumsum(rng.normal(0, 0.02, (200, 3)), axis=0)),
                         index=dates, columns=["100001", "100002", "100003"])
    meta = pd.DataFrame(index=pd.Index(close.columns, name="symbol"), columns=META_COLUMNS)
    p = Panel(close, close * 1.02, close * 0.98, close, close * 0 + 1, meta)
    mask = pd.DataFrame(True, index=dates, columns=close.columns)
    large = mask.copy()
    large[["100002", "100003"]] = False
    rows = brackets.study(p, mask, large, MARKET)
    assert len(rows) == len(brackets.HORIZONS) * len(brackets.RULES) * 2
    holds = [r for r in rows if r["rule"] == "hold"]
    assert all(r["vs_hold"] == 0 and r["net"] < r["gross"] for r in holds)
    assert holds[0]["n"] == 3 * holds[1]["n"]                # all against large
    text = brackets.report(rows, dates[0].date(), dates[-1].date())
    assert "bracket" in text and "100001" not in text
