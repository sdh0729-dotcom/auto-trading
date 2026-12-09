"""Famous strategies on the combined model's footing: point-in-time inputs, each strategy's
score, and the fixed-window account figures. Tiny synthetic frames, no stored data."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autotrade.study import famous as M

DAYS = pd.bdate_range("2020-01-01", periods=300)


def frame(values, days=DAYS, symbols=("A", "B")) -> pd.DataFrame:
    return pd.DataFrame(values, index=days, columns=list(symbols), dtype=float)


# ---------------------------------------------------------------- inputs
def test_krx_pivot_places_rows_on_the_panel_grid():
    rows = pd.DataFrame({"date": [DAYS[0], DAYS[0], DAYS[2]], "symbol": ["A", "Z", "B"],
                         "mktcap": [10, 99, 20], "shares": [1, 9, 2]})
    got = M.krx_pivot(rows, DAYS[:3], ["A", "B"], "mktcap")
    assert got.loc[DAYS[0], "A"] == 10 and got.loc[DAYS[2], "B"] == 20
    assert np.isnan(got.loc[DAYS[1], "A"]) and list(got.columns) == ["A", "B"]


def test_share_change_ignores_splits_and_sees_issuance():
    adjusted = frame(100.0)
    cap = frame(1000.0)
    cap.loc[DAYS[100]:, "B"] = 1100.0           # 10% new shares, adjusted price unchanged
    # A splits 1:2 on day 100: market cap and adjusted close both unchanged
    got = M.share_change(cap, adjusted, 250)
    assert got.loc[DAYS[260], "A"] == pytest.approx(0.0)
    assert got.loc[DAYS[260], "B"] == pytest.approx(0.1)
    assert np.isnan(got.loc[DAYS[100], "B"])    # no value 250 rows back yet


def test_with_previous_joins_earlier_years_of_the_same_symbol():
    t = pd.DataFrame({"symbol": ["A", "A", "A", "A", "B"], "year": [2016, 2017, 2018, 2019, 2019],
                      "net_income": [1.0, 2.0, 3.0, 8.0, 5.0], "assets": [10.0, 20, 30, 40, 50],
                      "liabilities": [1.0, 2, 3, 4, 5], "op_income": [1.0, 2, 3, 4, 5],
                      "op_income_prev": [0.5, 1, 2, 3, 4]})
    got = M.with_previous(t).set_index(["symbol", "year"])
    assert got.loc[("A", 2019), "net_income_1"] == 3.0
    assert got.loc[("A", 2019), "assets_1"] == 30.0
    assert got.loc[("A", 2019), "net_income_3"] == 1.0
    assert got.loc[("A", 2019), "op_income_2"] == 2.0
    assert np.isnan(got.loc[("B", 2019), "net_income_1"])


def test_as_of_starts_after_filing_and_keeps_the_newest_year():
    days = pd.bdate_range("2021-03-01", periods=600)
    t = pd.DataFrame({"symbol": ["A", "A"], "year": [2020, 2019],
                      "rcept_date": [days[5], days[10]], "x": [1.0, 2.0]})
    got = M.as_of(t, days, ["A"], ["x"], stale_days=30)["x"]["A"]
    assert np.isnan(got.iloc[5]) and got.iloc[6] == 1.0
    assert got.iloc[11] == 1.0                   # a late filing of an older year is ignored
    assert np.isnan(got.iloc[40])                # stale after 30 calendar days


# ---------------------------------------------------------------- statement signals
def statements(**over) -> pd.DataFrame:
    base = {"symbol": "A", "year": 2019, "revenue": 100.0, "revenue_prev": 90.0,
            "op_income": 20.0, "op_income_prev": 15.0, "net_income": 10.0, "assets": 100.0,
            "liabilities": 40.0, "equity": 60.0, "net_income_1": 8.0, "assets_1": 100.0,
            "liabilities_1": 50.0, "net_income_3": 5.0, "op_income_1": 15.0,
            "op_income_prev_1": 10.0, "op_income_2": 10.0, "op_income_prev_2": 7.0}
    return pd.DataFrame([{**base, **over}])


def test_piotroski_statement_part_counts_five_signals():
    got = M.statement_signals(statements())
    # roa>0, roa up, leverage down, margin up (20/100 > 15/90), turnover up (100/100 > 90/100)
    assert got["f_stmt"].iloc[0] == 5
    worse = M.statement_signals(statements(net_income=-1.0, liabilities=60.0))
    assert worse["f_stmt"].iloc[0] == 2           # only margin and turnover left
    missing = M.statement_signals(statements(net_income_1=np.nan))
    assert np.isnan(missing["f_stmt"].iloc[0])


def test_annual_growth_needs_three_years_of_25_percent():
    ok = M.statement_signals(statements())        # 20/15, 15/10, 10/7 all >= 1.25? 10/7=1.43
    assert ok["a_ok"].iloc[0] == 1.0
    slow = M.statement_signals(statements(op_income_prev=17.0))   # 20/17 < 1.25
    assert slow["a_ok"].iloc[0] == 0.0
    loss = M.statement_signals(statements(op_income_prev_2=-3.0))
    assert loss["a_ok"].iloc[0] == 0.0
    assert np.isnan(M.statement_signals(statements(op_income_2=np.nan))["a_ok"].iloc[0])


def test_peg_growth_is_three_year_net_income_cagr():
    got = M.statement_signals(statements(net_income=40.0, net_income_3=5.0))
    assert got["ni_cagr"].iloc[0] == pytest.approx(1.0)          # 5 -> 40 in 3 years
    assert np.isnan(M.statement_signals(statements(net_income_3=-1.0))["ni_cagr"].iloc[0])


# ---------------------------------------------------------------- strategies
def inputs(**over) -> SimpleNamespace:
    days = DAYS[:3]
    base = dict(
        mask=frame(True, days).astype(bool),
        close=frame([[10.0, 10.0]] * 3, days), high=frame([[10.0, 10.0]] * 3, days),
        mktcap=frame([[100.0, 100.0]] * 3, days), share_chg=frame([[0.0, 0.0]] * 3, days),
        stat={k: frame([[1.0, 1.0]] * 3, days) for k in
              ("op_income", "net_income", "assets", "liabilities", "equity", "f_stmt",
               "a_ok", "a1_ok", "ni_cagr")},
        q_op=frame([[2.0, 2.0]] * 3, days), q_op_prev=frame([[1.0, 1.0]] * 3, days),
        inst_60=frame([[1.0, 1.0]] * 3, days),
        ret_250=frame([[0.5, 0.1]] * 3, days), ret_12_1=frame([[0.5, 0.1]] * 3, days),
        vol_250=frame([[0.02, 0.01]] * 3, days), high_250=frame([[10.0, 10.0]] * 3, days),
        market_ret_250=pd.Series([0.1, -0.1, 0.1], index=days),
        market_above_200=pd.Series([True, True, False], index=days))
    base.update(over)
    return SimpleNamespace(**base)


def test_magic_formula_adds_the_two_ranks():
    x = inputs()
    x.stat["op_income"] = frame([[30.0, 10.0]] * 3, DAYS[:3])     # A: better EY and ROC
    score, known = M.magic_formula(x)
    assert (score["A"] > score["B"]).all() and known.all().all()


def test_piotroski_takes_the_cheapest_fifth_and_high_scores_only():
    days = DAYS[:1]
    symbols = list("ABCDEFGHIJ")
    equity = frame([np.arange(1, 11, dtype=float)], days, symbols)        # J cheapest
    x = SimpleNamespace(mask=frame(True, days, symbols).astype(bool),
                        mktcap=frame(100.0, days, symbols),
                        share_chg=frame([[0.0] * 9 + [0.05]], days, symbols),
                        stat={"equity": equity,
                              "f_stmt": frame([[5.0] * 8 + [4.0, 5.0]], days, symbols)})
    score, known = M.piotroski(x)
    row = score.iloc[0]
    # top fifth by book/market is I and J; J issued shares (F=5), I has F=4+1=5
    assert set(row.dropna().index) == {"I", "J"}
    assert row["J"] > row["I"]                    # tie on F broken by book/market
    x.stat["f_stmt"] = frame([[5.0] * 8 + [3.0, 3.0]], days, symbols)
    assert M.piotroski(x)[0].iloc[0].dropna().empty     # F 4 or less is not bought
    assert known.iloc[0].all()


def test_dual_momentum_stays_in_cash_when_the_market_is_down():
    score, known = M.dual_momentum(inputs())
    assert score.iloc[0]["A"] > score.iloc[0]["B"]
    assert score.iloc[1].isna().all() and known.iloc[1].all()


def test_canslim_needs_every_condition():
    x = inputs()
    score, _ = M.canslim(x)
    # B: relative strength 0.5 percentile < 0.8; day 3: market below its 200-day average
    assert score.iloc[0]["A"] > 0 and np.isnan(score.iloc[0]["B"])
    assert score.iloc[2].isna().all()
    x.q_op_prev = frame([[1.9, 1.0]] * 3, DAYS[:3])                 # A: quarter +5% only
    assert np.isnan(M.canslim(x)[0].iloc[0]["A"])
    x = inputs(close=frame([[8.0, 8.0]] * 3, DAYS[:3]))             # 20% under the high
    assert np.isnan(M.canslim(x)[0].iloc[0]["A"])


def test_peg_prefers_low_peg_and_drops_one_or_more():
    x = inputs()
    x.stat["net_income"] = frame([[10.0, 10.0]] * 3, DAYS[:3])      # PER 10
    x.stat["ni_cagr"] = frame([[0.20, 0.08]] * 3, DAYS[:3])         # PEG 0.5 and 1.25
    score, known = M.peg(x)
    assert score.iloc[0]["A"] == pytest.approx(-0.5) and np.isnan(score.iloc[0]["B"])
    assert known.all().all()


def test_low_volatility_and_value_momentum():
    score, _ = M.low_volatility(inputs())
    assert (score["B"] > score["A"]).all()
    x = inputs()
    x.stat["equity"] = frame([[50.0, 10.0]] * 3, DAYS[:3])          # A cheaper and stronger
    score, _ = M.value_momentum(x)
    assert (score["A"] > score["B"]).all()


# ---------------------------------------------------------------- accounts
def test_fixed_window_pads_a_late_start_with_cash():
    days = pd.bdate_range("2021-01-04", periods=10)
    equity = pd.Series([110.0, 121.0], index=days[8:], name="equity")
    result = SimpleNamespace(equity=equity, fills=pd.DataFrame(
        {"net_pnl": [21.0], "exit_reason": ["period_end"]}))
    got = M.padded(result, 100.0, days)
    assert len(got.equity) == 10 and got.equity.iloc[0] == 100.0
    assert got.equity.iloc[-1] == 121.0
    empty = SimpleNamespace(equity=pd.Series(dtype=float), fills=pd.DataFrame(
        {"net_pnl": [], "exit_reason": []}))
    assert (M.padded(empty, 100.0, days).equity == 100.0).all()


def test_stack_keeps_the_period_and_the_universe():
    score = frame([[1.0, 2.0]] * 3, DAYS[:3])
    mask = frame([[True, False]] * 3, DAYS[:3]).astype(bool)
    got = M.stack(score, mask, DAYS[1].date(), DAYS[2].date())
    assert list(got.index) == [(DAYS[1], "A"), (DAYS[2], "A")]


def test_relaxed_canslim_needs_only_the_latest_year():
    assert M.statement_signals(statements(op_income_prev_2=-3.0))["a1_ok"].iloc[0] == 1.0
    assert M.statement_signals(statements(op_income_prev=17.0))["a1_ok"].iloc[0] == 0.0
    x = inputs()
    x.stat["a_ok"] = frame([[0.0, 0.0]] * 3, DAYS[:3])
    x.stat["a1_ok"] = frame([[1.0, 1.0]] * 3, DAYS[:3])
    assert np.isnan(M.canslim(x)[0].iloc[0]["A"])
    assert M.canslim_relaxed(x)[0].iloc[0]["A"] > 0
