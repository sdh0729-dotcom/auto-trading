from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from autotrade.config import load_market_raw
from autotrade.costs.model import CostModel
from autotrade.study import shortterm as st


def _costs():
    market = replace(load_market_raw("kr"), commission_rate=0.00015)
    product = {"069500": "etf", "005930": "stock"}
    return CostModel(market, lambda s: product.get(s, "stock"))


# ---------------------------------------------------------------- seal guard
def test_guard_refuses_any_end_inside_a_sealed_period():
    st.guard(date(2024, 9, 5), "swing")
    st.guard(date(2026, 2, 3), "daytrade")
    with pytest.raises(ValueError):
        st.guard(date(2024, 9, 6), "swing")
    with pytest.raises(ValueError):
        st.guard(date(2026, 2, 4), "daytrade")


def test_every_fixed_period_ends_before_its_seal():
    for pocket, periods in st.PERIODS.items():
        for start, end in periods.values():
            assert start <= end
            st.guard(end, pocket)


# ---------------------------------------------------------------- costs
def test_etf_round_trip_has_no_sell_tax_and_matches_the_cost_model():
    costs = _costs()
    entry, exit_ = np.array([35000.0, 35000.0]), np.array([35000.0, 36000.0])
    got = st.net_returns(costs, ["069500", "069500"], entry, exit_)
    # flat price: 0.015% x 2 commission + one 5-won tick each side, no tax
    buy, sell = 35005.0, 34995.0
    assert got[0] == pytest.approx(sell * (1 - 0.00015) / (buy * 1.00015) - 1)
    assert -got[0] == pytest.approx(0.0003 + 10 / 35000, rel=0.02)
    trades = pd.DataFrame({"symbol": ["069500"] * 2, "entry_price": entry,
                           "exit_price": exit_, "stop_pct": 1.0})
    assert got == pytest.approx(costs.net_returns(trades)["net_return"].to_numpy())


def test_stock_round_trip_pays_the_sell_tax():
    costs = _costs()
    got = st.net_returns(costs, ["005930"], np.array([70000.0]), np.array([70000.0]))[0]
    # tick 100 on 70,000 each side, commission x 2, tax 0.20%
    assert -got == pytest.approx(0.0003 + 0.0020 + 200 / 70000, rel=0.02)


# ---------------------------------------------------------------- metrics
def test_summary_compounds_and_measures_drawdown_and_profit_factor():
    s = st.summarize(np.array([0.10, -0.05, 0.02]), n_days=252)
    assert s["trades"] == 3
    assert s["total"] == pytest.approx(1.10 * 0.95 * 1.02 - 1)
    assert s["annual"] == pytest.approx(s["total"])
    assert s["mdd"] == pytest.approx(0.05)
    assert s["profit_factor"] == pytest.approx(0.12 / 0.05)
    assert s["win_rate"] == pytest.approx(2 / 3)


def test_summary_of_no_trades_is_flat():
    s = st.summarize(np.array([]), n_days=100)
    assert s["trades"] == 0 and s["annual"] == 0.0 and s["mdd"] == 0.0


# ---------------------------------------------------------------- candidate 1
def _day_minutes(day: str, open_: float, base: float, sig: float, entry: float, last: float,
                 close: str = "15:30"):
    tz = "Asia/Seoul"
    start = pd.Timestamp(f"{day} 09:01", tz=tz)
    end = pd.Timestamp(f"{day} {close}", tz=tz)
    idx = pd.date_range(start, end, freq="1min")
    px = pd.Series(float(base), index=idx)
    df = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "volume": 1.0})
    auction = end - pd.Timedelta(minutes=10)
    s_ts = auction - pd.Timedelta(minutes=30)
    df.loc[s_ts, "close"] = sig
    df.loc[s_ts + pd.Timedelta(minutes=1), "open"] = entry
    df.loc[auction, "close"] = last
    df.loc[end, "close"] = last
    df.iloc[0, df.columns.get_loc("open")] = open_
    return df


def _sessions(days, close="15:30"):
    tz = "Asia/Seoul"
    rows = {}
    for d in days:
        c = pd.Timestamp(f"{d} {close}", tz=tz)
        rows[pd.Timestamp(d)] = {"open": pd.Timestamp(f"{d} 09:00", tz=tz), "close": c,
                                 "auction": c - pd.Timedelta(minutes=10)}
    return pd.DataFrame.from_dict(rows, orient="index")


def test_close30_uses_signal_bar_close_next_bar_open_and_last_continuous_close():
    m = pd.concat([_day_minutes("2024-03-04", 100, 100, 100, 100, 100),
                   _day_minutes("2024-03-05", 100, 101, 102, 102.5, 104)])
    daily = pd.Series([100.0, 104.0], index=pd.to_datetime(["2024-03-04", "2024-03-05"]))
    t = st.close30_days(m, _sessions(["2024-03-04", "2024-03-05"]), daily)
    assert list(t.index) == [pd.Timestamp("2024-03-05")]
    row = t.iloc[0]
    assert row["signal"] == pytest.approx(102 / 100 - 1)
    assert row["entry"] == 102.5 and row["exit"] == 104


def test_close30_follows_a_late_session_and_skips_adjusted_days():
    m = pd.concat([_day_minutes("2024-03-04", 100, 100, 100, 100, 100),
                   _day_minutes("2024-03-05", 100, 101, 99, 99.5, 98, close="16:30"),
                   _day_minutes("2024-03-06", 100, 100, 100, 100, 100)])
    # day 3: daily close / minute close ratio moves (ex-dividend style adjustment)
    daily = pd.Series([100.0, 98.0, 99.0],
                      index=pd.to_datetime(["2024-03-04", "2024-03-05", "2024-03-06"]))
    sess = pd.concat([_sessions(["2024-03-04"]), _sessions(["2024-03-05"], "16:30"),
                      _sessions(["2024-03-06"])])
    t = st.close30_days(m, sess, daily)
    assert list(t.index) == [pd.Timestamp("2024-03-05")]
    assert t.iloc[0]["signal"] == pytest.approx(-0.01)
    assert t.iloc[0]["exit"] == 98


def test_close30_skips_a_day_missing_its_entry_bar():
    a = _day_minutes("2024-03-04", 100, 100, 100, 100, 100)
    b = _day_minutes("2024-03-05", 100, 101, 102, 102.5, 104)
    b = b.drop(pd.Timestamp("2024-03-05 14:51", tz="Asia/Seoul"))
    daily = pd.Series([100.0, 104.0], index=pd.to_datetime(["2024-03-04", "2024-03-05"]))
    t = st.close30_days(pd.concat([a, b]), _sessions(["2024-03-04", "2024-03-05"]), daily)
    assert t.empty


def test_close30_directions():
    days = pd.DataFrame({"signal": [0.01, -0.02, 0.0]})
    assert st.close30_take(days, "momentum").tolist() == [True, False, False]
    assert st.close30_take(days, "reversal").tolist() == [False, True, False]


# ---------------------------------------------------------------- candidate 2
def test_overnight_and_intraday_legs():
    idx = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    bars = pd.DataFrame({"open": [10.0, 11.0, 12.0], "close": [10.5, 11.5, 12.5]}, index=idx)
    night = st.overnight_legs(bars, date(2020, 1, 2), date(2020, 1, 6))
    assert night["entry"].tolist() == [10.5, 11.5] and night["exit"].tolist() == [11.0, 12.0]
    day = st.intraday_legs(bars, date(2020, 1, 3), date(2020, 1, 6))
    assert day["entry"].tolist() == [11.0, 12.0] and day["exit"].tolist() == [11.5, 12.5]


# ---------------------------------------------------------------- candidates 3 / 4 helpers
def test_exit_price_falls_forward_then_back_to_last_close():
    open_ = np.array([[1.0], [np.nan], [3.0], [np.nan]])
    close = np.array([[1.5], [2.5], [3.5], [np.nan]])
    assert st.exit_price(open_, close, 0, 1) == 3.0
    assert st.exit_price(open_, close, 0, 3) == 3.5


def test_reversal_picks_the_biggest_losers_among_the_most_traded():
    idx = pd.bdate_range("2020-01-01", periods=30)
    cols = [f"s{i}" for i in range(5)]
    close = pd.DataFrame(10000.0, index=idx, columns=cols)
    close.iloc[-1] = [9000.0, 8000.0, 11000.0, 7000.0, 9500.0]
    volume = pd.DataFrame(1e6, index=idx, columns=cols)
    volume["s3"] = 1.0                               # least traded: out of the top 4
    ok = pd.Series(True, index=cols)
    picks = st.reversal_picks(close, volume, ok, row=len(idx) - 1, lookback=5, top=4, n=2)
    assert picks == ["s1", "s0"]


def test_surprise_threshold_uses_only_earlier_filings():
    filed = pd.to_datetime(["2020-01-01"] * 300 + ["2020-06-01", "2020-06-01"])
    s = np.r_[np.arange(300) / 300.0, 0.95, 0.5]
    q = pd.DataFrame({"filed_date": filed, "surprise": s})
    th = st.surprise_threshold(q, min_rows=200)
    assert np.isnan(th[0])                           # nothing earlier
    assert th[300] == pytest.approx(np.quantile(np.arange(300) / 300.0, 0.9))
    assert th[300] == th[301]                        # same-day filings do not see each other


def test_slot_account_skips_when_full_and_compounds_each_slot():
    entries = np.array([0, 0, 1, 5])
    exits = np.array([4, 4, 3, 9])
    rets = np.array([0.10, -0.10, 0.5, 0.20])
    total, used = st.slot_account(entries, exits, rets, slots=2)
    assert used.tolist() == [True, True, False, True]
    # slot 0: 1.1 then 1.1*1.2; slot 1: 0.9; each started at 0.5
    assert total == pytest.approx(0.5 * 1.1 * 1.2 + 0.5 * 0.9 - 1)
