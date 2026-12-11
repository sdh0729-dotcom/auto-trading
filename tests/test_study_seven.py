from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from autotrade.study import seven
from tests.fixtures import make_panel


def _bars(close, high=None, low=None, volume=None) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    return pd.DataFrame({"open": close, "high": close if high is None else high,
                         "low": close if low is None else low,
                         "volume": np.full(len(close), 1000.0) if volume is None else volume,
                         "close": close})


def _states(v):
    return {k: float(x) for k, x in seven.states(v).items()}


# ---------------------------------------------------------------- known values
def test_rising_series_known_states():
    c = np.arange(1, 61, dtype=float)
    v = seven.window_values(_bars(c))
    assert v["rsi"] == 100.0                                   # no loss at all
    assert v["ma5"] == pytest.approx(58.0) and v["ma20"] == pytest.approx(50.5)
    assert v["ma60"] == pytest.approx(30.5)
    assert v["macd_hist"] > 0                                  # signal line lags a rising MACD
    # %B by hand: last 20 closes 41..60, mean 50.5, population sd sqrt((20^2-1)/12)
    sd = math.sqrt((20 ** 2 - 1) / 12)
    assert v["pct_b"] == pytest.approx((60 - (50.5 - 2 * sd)) / (4 * sd))
    assert v["k"] == 100.0                                     # close at the 14-day high
    s = _states(v)
    assert s == {"ma5_20": 1, "ma20_60": 1, "rsi": -1, "macd": 1, "bb": -1, "stoch": -1,
                 "vol": 0}
    assert seven.total(s) == 0 and seven.verdict(seven.total(s)) == 0


def test_falling_series_rsi_zero_and_bullish_reversal_states():
    c = np.arange(60, 0, -1, dtype=float)
    v = seven.window_values(_bars(c))
    assert v["rsi"] == 0.0
    s = _states(v)
    assert s["rsi"] == 1 and s["bb"] == 1 and s["stoch"] == 1
    assert s["ma5_20"] == -1 and s["ma20_60"] == -1 and s["macd"] == -1


def test_flat_series_is_neutral():
    v = seven.window_values(_bars(np.full(60, 50.0)))
    assert v["rsi"] == 50.0 and v["macd_hist"] == pytest.approx(0.0, abs=1e-12)
    assert math.isnan(v["pct_b"]) and math.isnan(v["k"])
    assert all(x == 0 for x in _states(v).values())


def test_stochastic_and_bollinger_by_hand():
    rng = np.random.default_rng(3)
    c = 100 + rng.normal(0, 1, 60).cumsum()
    h, lo = c + 1.0, c - 2.0
    v = seven.window_values(_bars(c, h, lo))
    hh, ll = h[-14:].max(), lo[-14:].min()
    assert v["k"] == pytest.approx((c[-1] - ll) / (hh - ll) * 100)
    m, sd = c[-20:].mean(), c[-20:].std()
    assert v["pct_b"] == pytest.approx((c[-1] - m + 2 * sd) / (4 * sd))
    ks = [(c[i] - lo[i - 13:i + 1].min()) / (h[i - 13:i + 1].max() - lo[i - 13:i + 1].min()) * 100
          for i in (57, 58, 59)]
    assert v["d"] == pytest.approx(np.mean(ks))


def test_rsi_matches_wilder_recursion():
    rng = np.random.default_rng(1)
    c = 100 + rng.normal(0, 1, 60).cumsum()
    d = np.diff(c)
    g, lo = max(d[0], 0), max(-d[0], 0)                       # started at the window's first change
    for x in d[1:]:
        g = g * 13 / 14 + max(x, 0) / 14
        lo = lo * 13 / 14 + max(-x, 0) / 14
    assert seven.window_values(_bars(c))["rsi"] == pytest.approx(100 - 100 / (1 + g / lo))


def test_macd_from_ema_definition():
    rng = np.random.default_rng(2)
    c = 100 + rng.normal(0, 1, 60).cumsum()

    def ema(x, span):
        a, out = 2 / (span + 1), [x[0]]
        for y in x[1:]:
            out.append(a * y + (1 - a) * out[-1])
        return np.array(out)

    macd = ema(c, 12) - ema(c, 26)
    assert seven.macd_hist_last(c) == pytest.approx((macd - ema(macd, 9))[-1])
    assert seven.MACD_W @ c == pytest.approx(seven.macd_hist_last(c))


@pytest.mark.parametrize("ratio,state", [(1.3, 1), (1.29, 0), (0.7, -1), (0.71, 0), (1.0, 0)])
def test_volume_ratio_boundaries(ratio, state):
    vol = np.full(60, 1000.0)
    vol[-5:] = 1000.0 * ratio
    v = seven.window_values(_bars(np.arange(1, 61), volume=vol))
    assert v["vol_ratio"] == pytest.approx(ratio)
    assert _states(v)["vol"] == state


@pytest.mark.parametrize("value,bull,bear", [(29.99, 1, 0), (30.0, 0, 0), (70.0, 0, 0),
                                             (70.01, 0, -1)])
def test_rsi_bands(value, bull, bear):
    s = seven.states({"ma5": 1, "ma20": 1, "ma60": 1, "rsi": value, "macd_hist": 0,
                      "pct_b": 0.5, "k": 50, "vol_ratio": 1})
    assert float(s["rsi"]) == bull + bear


def test_bollinger_and_stochastic_bands():
    base = {"ma5": 1, "ma20": 1, "ma60": 1, "rsi": 50, "macd_hist": 0, "vol_ratio": 1}
    assert float(seven.states({**base, "pct_b": 0.2, "k": 20})["bb"]) == 1    # within the lower 20%
    assert float(seven.states({**base, "pct_b": 0.8, "k": 20})["bb"]) == 0
    assert float(seven.states({**base, "pct_b": 0.81, "k": 20})["bb"]) == -1
    assert float(seven.states({**base, "pct_b": 0.5, "k": 19.9})["stoch"]) == 1
    assert float(seven.states({**base, "pct_b": 0.5, "k": 20})["stoch"]) == 0
    assert float(seven.states({**base, "pct_b": 0.5, "k": 80.1})["stoch"]) == -1


def test_verdict_thresholds():
    assert [seven.verdict(s) for s in (-3, -2, -1, 0, 1, 2, 3)] == [-1, -1, 0, 0, 0, 1, 1]


# ---------------------------------------------------------------- vectorized == window reference
def test_frames_match_window_reference():
    panel = make_panel(140, ["A", "B", "C"], seed=5)
    raw = seven.raw_frames(panel)
    sig = seven.signal_frames(panel)
    for t in (59, 60, 90, 139):
        for s in ("A", "B", "C"):
            bars = pd.DataFrame({k: getattr(panel, k)[s].iloc[t - 59:t + 1]
                                 for k in ("open", "high", "low", "close", "volume")})
            ref = seven.window_values(bars)
            for k, x in ref.items():
                assert raw[k][s].iloc[t] == pytest.approx(x, rel=1e-9, abs=1e-9), (k, t, s)
            st = _states(ref)
            for k in seven.INDICATORS:
                assert sig[k][s].iloc[t] == st[k]
            assert sig["sum"][s].iloc[t] == seven.total(st)
    assert sig["sum"].iloc[:59].isna().all().all()             # no partial score in warm-up


def test_gap_in_window_gives_no_score():
    panel = make_panel(130, ["A"], seed=6)
    panel.close.iloc[70, 0] = np.nan
    s = seven.signal_frames(panel)["sum"]["A"]
    assert s.iloc[70:130].isna().all()                         # 60 rows from the gap
    assert s.iloc[59:70].notna().all()


def test_no_lookahead():
    panel = make_panel(160, ["A", "B"], seed=7)
    full = seven.signal_frames(panel)
    cut = panel.slice(panel.close.index[0].date(), panel.close.index[110].date())
    part = seven.signal_frames(cut)
    for k in (*seven.INDICATORS, "sum"):
        pd.testing.assert_frame_equal(part[k], full[k].iloc[:111])
    # changing the future leaves the past unchanged
    panel.close.iloc[120:, :] *= 3
    later = seven.signal_frames(panel)
    pd.testing.assert_frame_equal(later["sum"].iloc[:120], full["sum"].iloc[:120])


# ---------------------------------------------------------------- statistics and accounts
def test_forward_excess_uses_next_open():
    panel = make_panel(30, ["A", "B"], seed=8)
    mask = pd.DataFrame(True, index=panel.close.index, columns=["A", "B"])
    f = seven.forward_excess(panel, mask, 5)
    o = panel.open
    raw = o.shift(-6) / o.shift(-1) - 1
    assert f["A"].iloc[3] == pytest.approx(raw["A"].iloc[3] - raw.iloc[3].mean())
    assert f.iloc[-6:].isna().all().all()


def test_daily_ic_perfect_and_reversed():
    idx = pd.bdate_range("2020-01-01", periods=3)
    s = pd.DataFrame(np.tile(np.arange(12.0), (3, 1)), index=idx)
    assert list(seven.daily_ic(s, s * 2)) == pytest.approx([1.0] * 3)
    assert list(seven.daily_ic(s, -s)) == pytest.approx([-1.0] * 3)


def test_newey_west_lag_zero_is_plain():
    x = np.random.default_rng(0).normal(0.1, 1, 500)
    m, se, t = seven.newey_west_t(x, 0)
    assert se == pytest.approx(x.std() / math.sqrt(len(x)))
    assert t == pytest.approx(m / se)
    _, se5, _ = seven.newey_west_t(np.repeat(x[:100], 5), 4)
    assert se5 > seven.newey_west_t(np.repeat(x[:100], 5), 0)[1]   # overlap widens the error


def test_holm():
    out = seven.holm({"a": 4.0, "b": 2.2, "c": 0.5})
    assert out["a"]["holm_pass"] and not out["b"]["holm_pass"] and not out["c"]["holm_pass"]


def test_entry_scores_bullish_only_and_sum_first():
    idx = pd.bdate_range("2020-01-01", periods=2)
    total = pd.DataFrame([[3, 2, 1, -2], [2, 7, np.nan, 2]], index=idx,
                         columns=list("ABCD"), dtype=float)
    mask = pd.DataFrame(True, index=idx, columns=list("ABCD"))
    mask.loc[idx[1], "B"] = False
    s = seven.entry_scores(total, mask, idx[0].date(), idx[1].date(), seed=1)
    assert set(s.index) == {(idx[0], "A"), (idx[0], "B"), (idx[1], "A"), (idx[1], "D")}
    assert s[(idx[0], "A")] > s[(idx[0], "B")]                 # 3 always ranks above 2
    assert ((s - np.floor(s)) < seven.JITTER).all() and (np.floor(s) >= seven.BULL).all()
    assert seven.bearish(total).loc[idx[0], "D"] and not seven.bearish(total).loc[idx[1], "C"]


def test_account_sells_on_bearish_day():
    panel = make_panel(120, ["A", "B"], seed=9)
    idx = panel.close.index
    scores = pd.Series([2.0], index=pd.MultiIndex.from_tuples([(idx[70], "A")],
                                                              names=["date", "symbol"]))
    sell = pd.DataFrame(False, index=idx, columns=panel.close.columns)
    sell.loc[idx[75], "A"] = True

    class Free:
        def fill_cash(self, symbol, side, qty, price):
            return qty * price

    fig, fills = seven.account(scores, panel, Free(), idx[70].date(), idx[110].date(), sell)
    assert len(fills) == 1 and fills["exit_reason"].iloc[0] == "signal"
    assert fills["exit_date"].iloc[0] == idx[76]
    fig, fills = seven.account(scores, panel, Free(), idx[70].date(), idx[110].date())
    assert fills["exit_date"].iloc[0] == idx[71 + 20]


def test_concentration_and_yearly():
    fills = pd.DataFrame({"symbol": ["A", "A", "B", "C"], "net_pnl": [100.0, 50.0, -30.0, 10.0],
                          "exit_date": pd.to_datetime(["2020-01-05", "2020-02-05", "2020-02-06",
                                                       "2021-03-01"]),
                          "exit_reason": ["max_hold", "signal", "max_hold", "max_hold"]})
    c = seven.concentration(fills)
    assert c["net"] == 130 and c["top1_symbol"] == 150 and c["top5_symbols"] == 130
    r = pd.Series([0.1, 0.1, -0.5], index=pd.to_datetime(["2020-01-02", "2020-06-01",
                                                          "2021-01-04"]))
    assert seven.yearly(r) == {2020: pytest.approx(0.21), 2021: pytest.approx(-0.5)}
