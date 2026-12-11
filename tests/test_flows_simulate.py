"""Account simulator of the flow model: fills, exits, limits and costs."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from autotrade.config import load_market_raw
from autotrade.costs import CostModel
from autotrade.flows import simulate
from autotrade.types import META_COLUMNS, Panel

DATES = pd.bdate_range("2023-01-02", periods=12)
COSTS = CostModel(replace(load_market_raw("kr"), commission_rate=0.001), lambda s: "stock")
ONE = simulate.Account(capital=1_000_000, slots=1, max_per_name=1_000_000, max_price=None)


def panel(prices: dict[str, list], **overrides) -> Panel:
    """Flat bars at `prices` (open = high = low = close) unless a column is overridden."""
    close = pd.DataFrame(prices, index=DATES, dtype=float)
    frames = {c: close.copy() for c in ("open", "high", "low", "close")}
    for column, values in overrides.items():
        for (i, symbol), v in values.items():
            frames[column].iat[i, close.columns.get_loc(symbol)] = v
    volume = close * 0 + 1_000
    meta = pd.DataFrame(index=pd.Index(close.columns, name="symbol"), columns=META_COLUMNS)
    return Panel(frames["open"], frames["high"], frames["low"], frames["close"], volume, meta)


def scores(entries: dict[tuple[int, str], float]) -> pd.Series:
    index = pd.MultiIndex.from_tuples([(DATES[i], s) for i, s in entries],
                                      names=["date", "symbol"])
    return pd.Series(list(entries.values()), index=index)


def run(p, s, account=ONE, horizon=3, exit="time"):
    return simulate.run(s, p, COSTS, account, horizon, exit)


FLAT = [10_000] * 12


def test_signal_t_fills_next_open():
    p = panel({"A": FLAT}, open={(3, "A"): 9_000})
    fill = run(p, scores({(2, "A"): 1.0})).fills.iloc[0]
    assert fill.entry_date == DATES[3] and fill.entry_price == 9_000


def test_time_exit_at_open_after_horizon():
    p = panel({"A": FLAT}, open={(6, "A"): 11_000})
    fill = run(p, scores({(2, "A"): 1.0})).fills.iloc[0]
    assert fill.exit_date == DATES[6] and fill.exit_price == 11_000      # t + 1 + 3
    assert fill.exit_reason == "max_hold"


def test_stop_before_target_same_day():
    p = panel({"A": FLAT}, low={(4, "A"): 9_000}, high={(4, "A"): 12_000})
    fill = run(p, scores({(2, "A"): 1.0}), exit="bracket").fills.iloc[0]
    assert fill.exit_reason == "stop" and fill.exit_date == DATES[4]
    assert fill.exit_price == pytest.approx(9_700)


def test_target_and_stop_on_the_entry_day_count():
    p = panel({"A": FLAT}, high={(3, "A"): 10_700})
    fill = run(p, scores({(2, "A"): 1.0}), exit="bracket").fills.iloc[0]
    assert fill.exit_reason == "target" and fill.exit_date == DATES[3]
    assert fill.exit_price == pytest.approx(10_600)


def test_gap_fills_at_open():
    p = panel({"A": FLAT}, open={(4, "A"): 8_000}, low={(4, "A"): 8_000})
    fill = run(p, scores({(2, "A"): 1.0}), exit="bracket").fills.iloc[0]
    assert fill.exit_reason == "gap_stop" and fill.exit_price == 8_000
    p = panel({"A": FLAT}, open={(4, "A"): 13_000}, high={(4, "A"): 13_000})
    fill = run(p, scores({(2, "A"): 1.0}), exit="bracket").fills.iloc[0]
    assert fill.exit_reason == "target" and fill.exit_price == 13_000


def test_no_duplicate_symbol():
    two = replace(ONE, slots=2, max_per_name=500_000)
    p = panel({"A": FLAT, "B": FLAT})
    got = run(p, scores({(1, "A"): 1.0, (2, "A"): 1.0, (2, "B"): 0.5}), account=two)
    assert list(got.fills.symbol) == ["A", "B"]


def test_best_scores_fill_the_free_slots():
    p = panel({"A": FLAT, "B": FLAT})
    got = run(p, scores({(1, "A"): 0.1, (1, "B"): 0.9}))
    assert list(got.fills.symbol) == ["B"]


def test_whole_shares_and_caps():
    small = simulate.SMALL
    p = panel({"A": [60_000] * 12, "B": [30_000] * 12, "C": [7_000] * 12})
    got = run(p, scores({(1, "A"): 0.9, (1, "B"): 0.8, (1, "C"): 0.7}), account=small)
    assert list(got.fills.symbol) == ["B", "C"]               # A is above the price cap
    assert list(got.fills.qty) == [1, 7]                      # 50,000 won per name
    assert (got.skipped.reason == "price").any()


def test_costs_reduce_cash():
    got = run(panel({"A": FLAT}), scores({(2, "A"): 1.0}))
    fill = got.fills.iloc[0]
    assert fill.qty == 99                                     # 100th share does not fit costs
    assert fill.net_pnl < 0
    assert got.equity.iloc[-1] == pytest.approx(1_000_000 + fill.net_pnl)


def test_halt_then_data_end():
    halted = FLAT[:5] + [np.nan] * 3 + FLAT[8:]
    fill = run(panel({"A": halted}), scores({(2, "A"): 1.0})).fills.iloc[0]
    assert fill.exit_date == DATES[8]                         # first open after the halt
    gone = FLAT[:4] + [9_000] + [np.nan] * 7
    got = run(panel({"A": gone}), scores({(2, "A"): 1.0}))
    fill = got.fills.iloc[0]
    assert fill.exit_reason == "data_end"
    assert fill.exit_price == 9_000 and fill.exit_date == DATES[4]      # its last bar


def test_open_position_closed_at_period_end():
    p = panel({"A": FLAT[:-1] + [10_500]})
    got = run(p, scores({(9, "A"): 1.0}), horizon=20)
    fill = got.fills.iloc[0]
    assert fill.exit_reason == "period_end" and fill.exit_price == 10_500
    assert got.equity.index.max() == DATES[-1]


def test_start_and_end_bound_the_account():
    got = simulate.run(scores({(2, "A"): 1.0}), panel({"A": FLAT}), COSTS, ONE, 20, "time",
                       end=DATES[7].date())
    assert got.fills.iloc[0].exit_date == DATES[7]
    assert got.equity.index.min() == DATES[3] and got.equity.index.max() == DATES[7]


THREE = simulate.Account(capital=3_000_000, slots=3, max_per_name=1_000_000, max_price=None)


def test_daily_cap_default_none_keeps_old_result():
    p = panel({"A": FLAT, "B": FLAT, "C": FLAT})
    s = scores({(1, "A"): 3.0, (1, "B"): 2.0, (1, "C"): 1.0})
    old = run(p, s, THREE)
    same = run(p, s, replace(THREE, max_buys_per_day=None))
    pd.testing.assert_frame_equal(old.fills, same.fills)
    assert (old.fills.entry_date == DATES[2]).all() and len(old.fills) == 3


def test_daily_cap_limits_filled_entries_and_fills_the_rest_later():
    p = panel({"A": FLAT, "B": FLAT, "C": FLAT})
    s = scores({(d, k): v for d in (1, 2, 3) for k, v in (("A", 3.0), ("B", 2.0), ("C", 1.0))})
    res = run(p, s, replace(THREE, max_buys_per_day=1), horizon=8)
    entries = res.fills.sort_values("entry_date")
    assert list(entries.symbol) == ["A", "B", "C"]
    assert list(entries.entry_date) == [DATES[2], DATES[3], DATES[4]]
    capped = res.skipped[res.skipped.reason == "daily_cap"]
    assert list(capped.symbol) == ["B", "C"]          # one row per capped day


def test_daily_cap_counts_fills_not_attempts():
    p = panel({"A": FLAT, "B": FLAT}, open={(2, "A"): np.nan})
    s = scores({(1, "A"): 3.0, (1, "B"): 2.0})
    res = run(p, s, replace(THREE, max_buys_per_day=1))
    assert list(res.fills.symbol) == ["B"]            # A had no price: not counted
