import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from autotrade.alloc import backtest as bt
from autotrade.alloc.allocate import ewm_corr, target_weights
from autotrade.alloc.backtest import baseline_weights, one_way_rate, run_backtest
from autotrade.alloc.config import load_alloc_config
from autotrade.alloc.targets import weekly_anchors
from autotrade.config import load_market_raw
from autotrade.costs import CostModel
from autotrade.types import Panel
from tests.fixtures import make_panel

CFG = load_alloc_config("us")
DAYS = pd.bdate_range("2024-01-01", periods=30, name="date")
US0 = replace(load_market_raw("us"), commission_rate=0.0, sec_fee_rate=0.0,
              slippage_min_pct=0.0, slippage_min_abs=0.0)
US_T = replace(load_market_raw("us"), commission_rate=0.001)
FREE = CostModel(US0, lambda s: "etf")
COSTLY = CostModel(US_T, lambda s: "etf")


def _panel(closes: dict, opens: dict | None = None) -> Panel:
    """closes/opens: symbol -> scalar or per-day list (len 30). opens default to closes."""
    def frame(d):
        return pd.DataFrame({s: (v if np.ndim(v) else [v] * len(DAYS)) for s, v in d.items()},
                            index=DAYS, dtype=float)
    c = frame(closes)
    o = frame(opens) if opens is not None else c.copy()
    o = o.reindex(columns=c.columns)
    vol = pd.DataFrame(1e6, index=DAYS, columns=c.columns)
    return Panel(o, np.maximum(o, c), np.minimum(o, c), c, vol, pd.DataFrame())


def _logret(close: pd.DataFrame) -> pd.DataFrame:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(close / close.shift(1))


def _port_vol(w: pd.Series, upper: pd.Series, corr: pd.DataFrame) -> float:
    s = upper.reindex(w.index).to_numpy()
    c = corr.reindex(index=w.index, columns=w.index).to_numpy()
    v = w.to_numpy()
    return float(np.sqrt(v @ (s[:, None] * c * s[None, :]) @ v))


def _tw(up: pd.Series, corr: pd.DataFrame, cfg) -> pd.Series:
    """Rule A with point == upper and no check (U = ∞): capped inverse-vol weights scaled
    to the target on that one vol vector."""
    w, bound = target_weights(up, up, corr, cfg, math.inf)
    assert bound is False
    return w


# --- allocator ---------------------------------------------------------------------------

def test_weights_sum_to_one_and_cap():
    up = pd.Series({"A": 0.01, "B": 0.012, "C": 0.009})
    w = _tw(up, pd.DataFrame(np.eye(3), index=up.index, columns=up.index), CFG)
    assert list(w.index) == ["A", "B", "C", "BIL"]
    assert w.sum() == pytest.approx(1.0, abs=1e-12)
    assert (w[["A", "B", "C"]] <= CFG.asset_cap + 1e-12).all()
    assert w[["A", "B", "C"]].to_numpy() == pytest.approx([0.2, 0.2, 0.2])
    assert w["BIL"] == pytest.approx(0.4)


def test_cap_redistributes_to_uncapped():
    # inverse vol 1/0.01 dominates: A capped at 0.2, the excess goes to the others by 1/σ̂
    up = pd.Series({"A": 0.001, "B": 0.01, "C": 0.01, "D": 0.01, "E": 0.01, "F": 0.02})
    eye = pd.DataFrame(np.eye(6), index=up.index, columns=up.index)
    w = _tw(up, eye, CFG)
    risky = w.drop("BIL")
    assert (risky <= 0.2 + 1e-12).all()
    assert risky.sum() == pytest.approx(1.0)        # tiny vol -> c = 1, fully invested
    assert risky["B"] == pytest.approx(risky["C"])
    assert risky["F"] == pytest.approx(risky["B"] / 2)   # 1/σ̂ proportional below the cap


def test_scale_to_target():
    cfg = replace(CFG, asset_cap=1.0)
    up = pd.Series({"A": 0.20, "B": 0.20})
    corr = pd.DataFrame(np.eye(2), index=up.index, columns=up.index)
    w = _tw(up, corr, cfg)
    risky = w.drop("BIL")
    assert _port_vol(risky, up, corr) == pytest.approx(0.10, abs=1e-9)
    assert risky.to_numpy() == pytest.approx([0.5 / np.sqrt(2)] * 2, abs=1e-12)
    assert w.sum() == pytest.approx(1.0, abs=1e-12)


def test_scale_to_target_with_correlation_and_cap():
    up = pd.Series({s: v for s, v in zip("ABCDEF", [0.15, 0.2, 0.25, 0.3, 0.18, 0.22])})
    rng = np.random.default_rng(3)
    x = rng.normal(size=(500, 6)) + rng.normal(size=(500, 1))
    corr = pd.DataFrame(np.corrcoef(x.T), index=up.index, columns=up.index)
    w = _tw(up, corr, CFG)
    risky = w.drop("BIL")
    assert (risky <= 0.2 + 1e-12).all()
    assert _port_vol(risky, up, corr) == pytest.approx(0.10, abs=1e-9)
    assert w.sum() == pytest.approx(1.0, abs=1e-12)


def test_no_leverage():
    syms = [f"S{i}" for i in range(10)]
    up = pd.Series(1e-3, index=syms)
    w = _tw(up, pd.DataFrame(np.eye(10), index=syms, columns=syms), CFG)
    assert w.drop("BIL").sum() <= 1.0 + 1e-12
    assert w["BIL"] >= -1e-12
    assert w.sum() == pytest.approx(1.0, abs=1e-12)


def test_unusable_upper_goes_to_cash():
    up = pd.Series({"A": np.nan, "B": 0.0, "C": -0.05, "D": 5e-5, "E": 0.15})
    corr = pd.DataFrame(np.eye(5), index=up.index, columns=up.index)
    w = _tw(up, corr, CFG)
    assert (w[["A", "B", "C", "D"]] == 0.0).all()
    assert w["E"] == pytest.approx(0.2)
    assert w["BIL"] == pytest.approx(0.8)
    # nothing usable -> all cash
    w0 = _tw(pd.Series({"A": np.nan, "B": -1.0}), pd.DataFrame(), CFG)
    assert w0["BIL"] == 1.0 and w0.drop("BIL").eq(0).all()


def test_missing_corr_pairs_treated_as_zero():
    up = pd.Series({"A": 0.2, "B": 0.2})
    cfg = replace(CFG, asset_cap=1.0)
    w_missing = _tw(up, pd.DataFrame(), cfg)
    w_eye = _tw(up, pd.DataFrame(np.eye(2), index=up.index, columns=up.index), cfg)
    pd.testing.assert_series_equal(w_missing, w_eye)


# --- rule A (spec 6.5a): weights from point, calibrated upper as a check -----------------

def _eye(syms) -> pd.DataFrame:
    return pd.DataFrame(np.eye(len(syms)), index=list(syms), columns=list(syms))


def test_rule_a_scales_by_point():
    cfg = replace(CFG, asset_cap=1.0)
    point = pd.Series({"A": 0.20, "B": 0.20})
    upper = pd.Series({"A": 0.25, "B": 0.25})
    w, bound = target_weights(point, upper, _eye("AB"), cfg, math.inf)
    risky = w.drop("BIL")
    assert bound is False
    assert _port_vol(risky, point, _eye("AB")) == pytest.approx(0.10, abs=1e-9)   # σ_mid
    assert _port_vol(risky, upper, _eye("AB")) == pytest.approx(0.125, abs=1e-9)  # σ_up
    assert w.sum() == pytest.approx(1.0, abs=1e-12)
    # weights ∝ 1/point, not 1/upper
    w2, _ = target_weights(pd.Series({"A": 0.10, "B": 0.20}), upper, _eye("AB"), cfg,
                           math.inf)
    assert w2["A"] == pytest.approx(2 * w2["B"])


def test_rule_a_check_binds():
    cfg = replace(CFG, asset_cap=1.0)
    point = pd.Series({"A": 0.20, "B": 0.20})
    upper = pd.Series({"A": 0.40, "B": 0.40})
    w, bound = target_weights(point, upper, _eye("AB"), cfg, 1.5)
    risky = w.drop("BIL")
    assert bound is True
    assert _port_vol(risky, upper, _eye("AB")) == pytest.approx(0.15, abs=1e-9)   # U·10%
    assert _port_vol(risky, point, _eye("AB")) == pytest.approx(0.075, abs=1e-9)
    assert w.sum() == pytest.approx(1.0, abs=1e-12)
    # σ_up = 0.125 <= 1.5 · 10%: the check does not bind, weights equal the U = ∞ weights
    up2 = pd.Series({"A": 0.25, "B": 0.25})
    w3, b3 = target_weights(point, up2, _eye("AB"), cfg, 1.5)
    w4, _ = target_weights(point, up2, _eye("AB"), cfg, math.inf)
    assert b3 is False
    pd.testing.assert_series_equal(w3, w4)


def test_rule_a_check_not_binding_inf():
    cfg = replace(CFG, asset_cap=1.0)
    point = pd.Series({"A": 0.20, "B": 0.20})
    for u in (0.40, 5.0, 1e6):
        w, bound = target_weights(point, pd.Series({"A": u, "B": u}), _eye("AB"), cfg,
                                  math.inf)
        assert bound is False
        assert _port_vol(w.drop("BIL"), point, _eye("AB")) == pytest.approx(0.10, abs=1e-9)


def test_rule_a_unusable_point_or_upper():
    cfg = replace(CFG, asset_cap=1.0)
    syms = "ABCDEF"
    point = pd.Series({"A": np.nan, "B": 0.20, "C": 5e-5, "D": 0.20, "E": 0.20, "F": 0.20})
    upper = pd.Series({"A": 0.25, "B": np.nan, "C": 0.25, "D": 0.0, "E": 0.25, "F": 0.25})
    w, bound = target_weights(point, upper, _eye(syms), cfg, math.inf)
    assert (w[list("ABCD")] == 0.0).all()
    assert bound is False
    ref, _ = target_weights(point[["E", "F"]], upper[["E", "F"]], _eye("EF"), cfg, math.inf)
    assert w[["E", "F"]].to_numpy() == pytest.approx(ref[["E", "F"]].to_numpy(), abs=1e-12)
    assert _port_vol(w[["E", "F"]], point, _eye(syms)) == pytest.approx(0.10, abs=1e-9)
    assert w.sum() == pytest.approx(1.0, abs=1e-12)
    # upper missing from the Series entirely -> unusable too; nothing usable -> all cash
    w0, b0 = target_weights(point, pd.Series(dtype=float), _eye(syms), cfg, 1.5)
    assert w0["BIL"] == 1.0 and w0.drop("BIL").eq(0).all() and b0 is False


def test_ewm_corr_matches_pandas_pairwise():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2020-01-01", periods=300)
    base = rng.normal(size=(300, 1))
    r = pd.DataFrame(0.01 * (rng.normal(size=(300, 4)) + base), index=idx,
                     columns=["A", "B", "C", "D"])
    r.iloc[:50, 1] = np.nan          # B starts late
    r.iloc[120:130, 2] = np.nan      # C has a gap
    r.iloc[:260, 3] = np.nan         # D has only 40 rows -> too short
    asof = idx[280]
    got = ewm_corr(r, asof, 126)
    hist = r.loc[:asof]
    for a in "ABC":
        for b in "ABC":
            if a == b:
                assert got.loc[a, b] == 1.0
                continue
            x = hist[[a, b]].dropna()
            exp = x[a].ewm(span=126).corr(x[b]).iloc[-1]
            assert got.loc[a, b] == pytest.approx(exp, abs=1e-10)
    assert got.loc["D", "D"] == 1.0
    assert (got.loc["D", ["A", "B", "C"]] == 0.0).all()
    assert (got.loc[["A", "B", "C"], "D"] == 0.0).all()
    # returns after asof are never read
    r2 = r.copy()
    r2.loc[r2.index > asof] = 5.0
    pd.testing.assert_frame_equal(ewm_corr(r2, asof, 126), got)


# --- backtest ----------------------------------------------------------------------------

def test_cost_charged_on_turnover():
    p = _panel({"SPY": 100.0, "BIL": 100.0})
    r = _logret(p.close)
    wb = {DAYS[2]: pd.Series({"SPY": 1.0, "BIL": 0.0}),
          DAYS[7]: pd.Series({"SPY": 0.0, "BIL": 1.0})}
    res = run_backtest(wb, p, r, COSTLY, DAYS[0], DAYS[-1])
    buy = one_way_rate(COSTLY, "SPY", 100.0, "buy")
    sell = one_way_rate(COSTLY, "SPY", 100.0, "sell")
    assert buy == pytest.approx(0.001 + 0.0005)
    assert sell == pytest.approx(0.001 + 0.0005 + 0.0000206)
    assert res.equity.index[0] == DAYS[3]
    assert list(res.costs.index) == [DAYS[3], DAYS[8]]
    assert res.costs[DAYS[3]] == pytest.approx(buy)
    assert res.costs[DAYS[8]] == pytest.approx(sell + buy)        # ≈ 2 × one-way
    assert res.costs[DAYS[8]] == pytest.approx(2 * buy, rel=0.01)
    assert res.turnover[DAYS[3]] == pytest.approx(1.0)
    assert res.turnover[DAYS[8]] == pytest.approx(1.0)
    assert res.equity[DAYS[7]] == pytest.approx(1 - buy)
    assert res.equity.iloc[-1] == pytest.approx((1 - buy) * (1 - sell - buy))
    assert res.weights.loc[DAYS[8], "BIL"] == pytest.approx(1.0)
    assert res.weights.loc[DAYS[8], "SPY"] == 0.0


def test_fill_next_open_overnight_old_intraday_new():
    a = [100.0] * 30
    b = [50.0] * 5 + [54.0] * 25
    a[4] = 110.0
    a[5:] = [120.0] * 25
    oa, ob = list(a), list(b)
    oa[5], ob[5] = 115.0, 52.0
    p = _panel({"A": a, "B": b, "BIL": 100.0}, {"A": oa, "B": ob, "BIL": 100.0})
    r = _logret(p.close)
    wb = {DAYS[1]: pd.Series({"A": 1.0}), DAYS[4]: pd.Series({"B": 1.0})}
    res = run_backtest(wb, p, r, FREE, DAYS[0], DAYS[-1])
    e = res.equity
    assert e[DAYS[4]] == pytest.approx(110.0 / 100.0)
    assert e[DAYS[5]] / e[DAYS[4]] == pytest.approx((115.0 / 110.0) * (54.0 / 52.0), abs=1e-12)
    assert e[DAYS[6]] == pytest.approx(e[DAYS[5]])
    assert res.weights.loc[DAYS[5], "B"] == pytest.approx(1.0)


def test_weights_drift_between_rebalances():
    a = [100.0] * 3 + [100.0 * 1.01 ** k for k in range(27)]
    p = _panel({"A": a, "BIL": 100.0})
    r = _logret(p.close)
    res = run_backtest({DAYS[1]: pd.Series({"A": 0.5, "BIL": 0.5})}, p, r, FREE,
                       DAYS[0], DAYS[-1])
    g = a[10] / a[2]
    assert res.weights.loc[DAYS[10], "A"] == pytest.approx(0.5 * g / (0.5 * g + 0.5))
    assert res.weights.sum(axis=1).to_numpy() == pytest.approx(np.ones(len(res.weights)))


def test_no_trade_band():
    a = [100.0] * 30
    p = _panel({"A": a, "B": a, "BIL": 100.0})
    r = _logret(p.close)
    wb = {DAYS[1]: pd.Series({"A": 0.5, "B": 0.3, "BIL": 0.2}),
          DAYS[5]: pd.Series({"A": 0.505, "B": 0.3, "BIL": 0.195}),   # |Δ| < 0.01: no trade
          DAYS[9]: pd.Series({"A": 0.509, "B": 0.32, "BIL": 0.171})}  # A kept, B traded
    res = run_backtest(wb, p, r, COSTLY, DAYS[0], DAYS[-1])
    assert res.costs[DAYS[6]] == 0.0 and res.turnover[DAYS[6]] == 0.0
    assert res.weights.loc[DAYS[6], "A"] == pytest.approx(0.5)
    assert res.weights.loc[DAYS[10], "A"] == pytest.approx(0.5)      # banded: drifted kept
    assert res.weights.loc[DAYS[10], "B"] == pytest.approx(0.32)
    assert res.weights.loc[DAYS[10], "BIL"] == pytest.approx(0.18)   # residual to cash
    buy = one_way_rate(COSTLY, "B", 100.0, "buy")
    sell = one_way_rate(COSTLY, "BIL", 100.0, "sell")
    assert res.costs[DAYS[10]] == pytest.approx(0.02 * buy + 0.02 * sell)
    assert res.turnover[DAYS[10]] == pytest.approx(0.02)


def test_band_never_leaves_negative_cash():
    tgt = np.array([0.5, 0.5, 0.0])
    drifted = np.array([0.509, 0.47, 0.021])
    new = bt._rebalance(tgt, drifted, np.array([True, True, True]), 0.01, 2)
    assert new.sum() == pytest.approx(1.0, abs=1e-12)
    assert new[2] >= -1e-12
    assert (new[:2] <= 1.0).all()


def test_delisted_goes_to_cash():
    x = [100.0 + k for k in range(10)] + [np.nan] * 20
    p = _panel({"X": x, "BIL": 100.0})
    r = _logret(p.close)
    wb = {DAYS[2]: pd.Series({"X": 0.5, "BIL": 0.5}),
          DAYS[12]: pd.Series({"X": 0.5, "BIL": 0.5})}   # X has no valid open -> not re-entered
    res = run_backtest(wb, p, r, COSTLY, DAYS[0], DAYS[-1])
    assert not res.equity.isna().any()
    assert not res.weights.isna().any().any()
    buy_x = one_way_rate(COSTLY, "X", x[3], "buy")
    buy_c = one_way_rate(COSTLY, "BIL", 100.0, "buy")
    c1 = 0.5 * buy_x + 0.5 * buy_c
    assert res.costs[DAYS[3]] == pytest.approx(c1)
    last = (1 - c1) * (0.5 * x[9] / x[3] + 0.5)
    assert res.equity[DAYS[9]] == pytest.approx(last)
    assert res.equity.loc[DAYS[10]:].to_numpy() == pytest.approx(last)
    assert (res.weights.loc[DAYS[10]:, "X"] == 0.0).all()
    assert res.weights.loc[DAYS[10]:, "BIL"].to_numpy() == pytest.approx(1.0)
    assert res.costs[DAYS[13]] == 0.0          # closing into cash and the skipped re-entry are free
    assert res.closed_out[DAYS[10]] == 1
    assert res.closed_out.drop(DAYS[10]).eq(0).all()
    assert res.closed_out.index.equals(res.equity.index)


def test_nan_cash_return_earns_zero():
    bil = [100.0] * 5 + [np.nan] + [101.0] * 24
    p = _panel({"A": 100.0, "BIL": bil})
    r = _logret(p.close)
    res = run_backtest({DAYS[1]: pd.Series({"A": 0.0, "BIL": 1.0})}, p, r, FREE,
                       DAYS[0], DAYS[-1])
    assert not res.equity.isna().any()
    assert res.equity[DAYS[5]] == pytest.approx(1.0)
    assert res.equity[DAYS[6]] == pytest.approx(1.0)   # NaN close on day 5 -> r[6] NaN too
    assert res.equity[DAYS[7]] == pytest.approx(1.0)


def test_start_end_window():
    p = _panel({"A": [100.0 + k for k in range(30)], "BIL": 100.0})
    r = _logret(p.close)
    wb = {DAYS[1]: pd.Series({"A": 1.0}), DAYS[8]: pd.Series({"A": 0.5, "BIL": 0.5})}
    res = run_backtest(wb, p, r, FREE, DAYS[5], DAYS[20])
    assert res.equity.index[0] == DAYS[9]       # first fill day >= start
    assert res.equity.index[-1] == DAYS[20]
    assert list(res.costs.index) == [DAYS[9]]
    assert res.returns.iloc[0] == pytest.approx(res.equity.iloc[0] - 1.0)


def test_no_lookahead():
    p = make_panel(80, ["SPY", "IEF", "BIL"], seed=5,
                   products={"SPY": "etf", "IEF": "etf", "BIL": "etf"})
    r = _logret(p.close)
    idx = p.close.index
    anchors = weekly_anchors(idx)
    wb = baseline_weights("6040", anchors, p, CFG)
    wb.update({a: pd.Series({"SPY": 0.3, "IEF": 0.5, "BIL": 0.2}) for a in anchors[3::2]})
    base = run_backtest(wb, p, r, COSTLY, idx[0], idx[-1])
    k = idx[50]
    p2 = make_panel(80, ["SPY", "IEF", "BIL"], seed=99,
                    products={"SPY": "etf", "IEF": "etf", "BIL": "etf"})
    keep = pd.Series(idx <= k, index=idx)
    o = p.open.where(keep, p2.open, axis=0)
    c = p.close.where(keep, p2.close, axis=0)
    pp = Panel(o, p.high, p.low, c, p.volume, p.meta)
    res = run_backtest(wb, pp, _logret(c), COSTLY, idx[0], idx[-1])
    pd.testing.assert_series_equal(res.equity.loc[:k], base.equity.loc[:k])
    assert not res.equity.loc[k:].equals(base.equity.loc[k:])


def test_spy_baseline_matches_buy_and_hold():
    p = make_panel(60, ["SPY", "IEF", "BIL"], seed=1,
                   products={"SPY": "etf", "IEF": "etf", "BIL": "etf"})
    r = _logret(p.close)
    idx = p.close.index
    anchors = weekly_anchors(idx)
    wb = baseline_weights("spy", anchors, p, CFG)
    assert list(wb) == [anchors[0]]
    res = run_backtest(wb, p, r, COSTLY, idx[0], idx[-1])
    d0 = idx[idx.get_loc(anchors[0]) + 1]
    o0 = p.open.loc[d0, "SPY"]
    entry = one_way_rate(COSTLY, "SPY", o0, "buy")
    exp = (1 - entry) * (p.close.loc[d0:, "SPY"] / o0)
    np.testing.assert_allclose(res.equity.to_numpy(), exp.to_numpy(), rtol=1e-12)
    assert res.equity.index[0] == d0
    assert list(res.costs.index) == [d0]
    assert res.costs[d0] == pytest.approx(entry)


def test_6040_and_equal_baselines():
    p = make_panel(120, ["SPY", "IEF", "QQQ", "BIL"], seed=2,
                   products={s: "etf" for s in ["SPY", "IEF", "QQQ", "BIL"]})
    p.close.iloc[:30, p.close.columns.get_loc("QQQ")] = np.nan    # QQQ lists late
    idx = p.close.index
    anchors = weekly_anchors(idx)
    w6040 = baseline_weights("6040", anchors, p, CFG)
    months = pd.Series(anchors, index=anchors).groupby(anchors.to_period("M")).first()
    assert list(w6040) == list(months)
    for w in w6040.values():
        assert w["SPY"] == 0.6 and w["IEF"] == 0.4 and w["BIL"] == 0.0
    weq = baseline_weights("equal", anchors, p, CFG)
    assert list(weq) == list(anchors)
    early, late = anchors[0], anchors[-1]
    assert set(weq[early].drop("BIL").index) == {"SPY", "IEF"}      # only ETFs with a close
    assert weq[early]["SPY"] == pytest.approx(0.5)
    assert weq[late][["SPY", "IEF", "QQQ"]].to_numpy() == pytest.approx([1 / 3] * 3)
    assert weq[late]["BIL"] == 0.0
    wfix = baseline_weights("equal", anchors, p, CFG, assets=["SPY", "QQQ"])
    assert wfix[late][["SPY", "QQQ"]].to_numpy() == pytest.approx([0.5, 0.5])
    wcall = baseline_weights("equal", anchors, p, CFG, assets=lambda a: ["IEF"])
    assert wcall[late]["IEF"] == 1.0
    with pytest.raises(ValueError):
        baseline_weights("nope", anchors, p, CFG)
    res = run_backtest(weq, p, _logret(p.close), COSTLY, idx[0], idx[-1])
    assert not res.equity.isna().any()


def test_band_does_not_block_exit_to_zero_target():
    # reviewer repro: target 0 / absent (NaN) with a drifted weight < band must be sold
    new = bt._rebalance(np.array([0.0, 0.5, np.nan]), np.array([0.008, 0.5, 0.492]),
                        np.array([True, True, True]), 0.01, 2)
    assert new[0] == 0.0
    assert new[1] == pytest.approx(0.5)
    assert new[2] == pytest.approx(0.5)
    # absent from the anchor's weights (NaN after reindex) is also liquidated
    new2 = bt._rebalance(np.array([np.nan, 0.5, 0.5]), np.array([0.008, 0.5, 0.492]),
                         np.array([True, True, True]), 0.01, 2)
    assert new2[0] == 0.0 and new2[2] == pytest.approx(0.5)
    # an untradable symbol is still kept (no valid open)
    new3 = bt._rebalance(np.array([0.0, 0.5, 0.5]), np.array([0.008, 0.5, 0.492]),
                         np.array([False, True, True]), 0.01, 2)
    assert new3[0] == pytest.approx(0.008)


def test_small_holding_leaving_universe_is_sold():
    # S drifts below the band (0.02 -> ~0.008 after a 60% fall), then leaves the universe
    s_px = [100.0] * 5 + [40.0] * 25
    p = _panel({"S": s_px, "A": 100.0, "BIL": 100.0})
    r = _logret(p.close)
    wb = {DAYS[1]: pd.Series({"S": 0.02, "A": 0.5, "BIL": 0.48}),
          DAYS[7]: pd.Series({"A": 0.5, "BIL": 0.5})}                 # S absent
    res = run_backtest(wb, p, r, COSTLY, DAYS[0], DAYS[-1])
    held = res.weights.loc[DAYS[7], "S"]
    assert 0 < held < 0.01
    assert res.weights.loc[DAYS[8]:, "S"].eq(0.0).all()
    assert res.weights.loc[DAYS[8], "BIL"] > res.weights.loc[DAYS[7], "BIL"]
    a_w = res.weights.loc[DAYS[7], "A"]
    sell = one_way_rate(COSTLY, "S", 40.0, "sell")
    buy = one_way_rate(COSTLY, "BIL", 100.0, "buy")
    assert abs(a_w - 0.5) < 0.01                                      # A banded: kept
    assert res.costs[DAYS[8]] == pytest.approx(held * sell + held * buy)
