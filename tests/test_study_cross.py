"""Golden / dead cross past test (descriptive): signals, the signal exit, the report."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from autotrade.config import load_market_raw
from autotrade.costs import CostModel
from autotrade.flows import simulate
from autotrade.study import cross
from autotrade.types import META_COLUMNS, Panel

DATES = pd.bdate_range("2021-01-04", periods=40)


def frame(values: list) -> pd.DataFrame:
    return pd.DataFrame({"A": values}, index=DATES[:len(values)], dtype=float)


def test_crosses_are_the_days_the_5_day_line_changes_side():
    golden, dead = cross.crosses(frame([100] * 25 + [130] + [100] * 4 + [40] + [40] * 3))
    assert list(golden.index[golden["A"]]) == [DATES[25]]
    assert dead["A"].sum() == 1 and dead.index[dead["A"]][0] > DATES[25]


def test_a_day_without_trades_is_left_out_of_the_lines():
    values = [100] * 25 + [np.nan, 130] + [130] * 3
    golden, _ = cross.crosses(frame(values))
    assert list(golden.index[golden["A"]]) == [DATES[26]]


def panel(close: list, opens: list | None = None) -> Panel:
    base = frame(close)
    first = frame(opens) if opens else base.copy()
    meta = pd.DataFrame(index=pd.Index(["A"], name="symbol"), columns=META_COLUMNS)
    return Panel(first, base.copy(), base.copy(), base.copy(), base * 0 + 1, meta)


def run(p: Panel, sell_days: list):
    costs = CostModel(replace(load_market_raw("kr"), commission_rate=0.0), lambda s: "stock")
    scores = pd.Series([1.0], index=pd.MultiIndex.from_tuples([(DATES[0], "A")],
                                                               names=["date", "symbol"]))
    signal = pd.DataFrame(False, index=p.close.index, columns=["A"])
    for i in sell_days:
        signal.iat[i, 0] = True
    return simulate.run(scores, p, costs, simulate.SIGNAL, 10**6, "time", sell_signal=signal)


def test_a_sell_signal_sells_at_the_next_open():
    p = panel([10_000] * 10, opens=[10_000] * 4 + [11_000] + [10_000] * 5)
    [fill] = run(p, [3]).fills.to_dict("records")
    assert fill["exit_date"] == DATES[4] and fill["exit_price"] == 11_000
    assert fill["exit_reason"] == "signal"


def test_a_halted_signal_sale_waits_for_the_next_open():
    close = [10_000] * 4 + [np.nan] + [9_000] * 5
    [fill] = run(panel(close), [3]).fills.to_dict("records")
    assert fill["exit_date"] == DATES[5] and fill["exit_reason"] == "signal"


def test_the_report_has_totals_and_no_symbols():
    rows = {name: {"total": 0.1, "annual": 0.05, "mdd": 0.2, "n_trades": 7,
                   "profit_factor": 1.1, "wins": 0.4} for name in cross.EXITS}
    text = cross.report(rows, {"total": 0.3, "annual": 0.14, "mdd": 0.35})
    assert "검증 안 됨" in text and "KODEX200" in text and "10.0%" in text and "7" in text
