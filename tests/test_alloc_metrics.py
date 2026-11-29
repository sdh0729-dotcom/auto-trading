import math

import numpy as np
import pandas as pd
import pytest

from autotrade.alloc.backtest import BacktestResult
from autotrade.alloc.metrics import alloc_metrics, forecast_metrics, high_vol_anchors, passes


def _res(rets, cash_w=None, turnover=None):
    idx = pd.bdate_range("2024-01-01", periods=len(rets))
    eq = pd.Series(np.cumprod(1 + np.asarray(rets, float)), index=idx)
    w = pd.DataFrame({"SPY": 1 - (cash_w if cash_w is not None else 0.0),
                      "BIL": cash_w if cash_w is not None else 0.0}, index=idx)
    t = pd.Series(turnover if turnover is not None else [1.0], index=idx[: len(turnover or [1.0])])
    return BacktestResult(equity=eq, weights=w, turnover=t,
                          costs=pd.Series(dtype=float), closed_out=pd.Series(0, index=idx))


def test_forecast_metrics_hand_computed():
    a = pd.to_datetime(["2024-01-05", "2024-01-12", "2024-01-19", "2024-01-26"])
    cal = pd.DataFrame({"anchor": a, "symbol": "SPY", "model": "m",
                        "point": [0.1, 0.1, 0.1, 0.1], "y": [0.1, 0.3, 0.2, np.nan],
                        "upper": [0.2, 0.2, 0.15, 0.2], "lower": [0.05, 0.05, 0.05, 0.05],
                        "upper2": [0.25, 0.25, 0.25, 0.25]})
    m = forecast_metrics(cal, 0.9, pd.DatetimeIndex([a[1]]))
    assert m["n"] == 3
    assert m["coverage"] == pytest.approx(1 / 3)
    assert m["coverage_gap"] == pytest.approx(1 / 3 - 0.9)
    assert m["mean_width"] == pytest.approx((0.1 + 0.1 + 0.05) / 3)
    assert m["coverage_high_vol"] == 0.0
    assert m["two_sided_coverage"] == pytest.approx(2 / 3)
    assert m["two_sided_width"] == pytest.approx(0.2)


def test_high_vol_anchors_top_20pct():
    a = pd.bdate_range("2024-01-01", periods=10)
    idx = pd.MultiIndex.from_product([a, ["SPY", "QQQ"]], names=["anchor", "symbol"])
    feats = pd.DataFrame({"mkt_rv22": np.repeat(np.arange(10.0), 2)}, index=idx)
    out = high_vol_anchors(feats, 0.8)
    assert list(out) == list(a[-2:])


def test_cvar_mdd_cagr_sharpe_cash_turnover():
    rets = [-0.05] + [0.01] * 19
    res = _res(rets, cash_w=0.25, turnover=[1.0, 0.5])
    cash_r = pd.Series(0.0, index=res.equity.index)
    m = alloc_metrics(res, cash_r, 0.10, [])
    assert m["cvar95"] == pytest.approx(0.05)
    assert m["mdd"] == pytest.approx(0.05)
    assert m["cagr"] == pytest.approx(np.prod(1 + np.array(rets)) ** (252 / 20) - 1)
    r = np.array(rets)
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(252))
    assert m["turnover"] == pytest.approx(1.5 * 252 / 20)
    assert m["cash_share"] == pytest.approx(0.25)
    assert math.isnan(m["exceed_rate"])


def test_mdd_includes_start_and_cash_nan():
    res = _res([-0.1, 0.05, 0.05])
    cash_r = pd.Series([np.nan, 0.0, 0.0], index=res.equity.index)
    m = alloc_metrics(res, cash_r, 0.1, [])
    assert m["mdd"] == pytest.approx(0.1)


def test_exceed_rate():
    rets = [0.0] * 5 + [0.02] * 5 + [0.0] * 5
    res = _res(rets)
    idx = res.equity.index
    anchors = [idx[4], idx[9], idx[12]]  # idx[12] has only 2 following rows -> skipped
    m = alloc_metrics(res, pd.Series(0.0, index=idx), 0.10, anchors)
    realized = math.sqrt(252 / 5 * 5 * math.log(1.02) ** 2)
    assert realized > 0.10
    # anchor idx[4]: next 5 rows are 0.02 -> exceed; idx[9]: zeros -> no
    assert m["exceed_rate"] == pytest.approx(0.5)


def test_passes_thresholds():
    spy = dict(mdd=0.3, cvar95=0.05, sharpe=0.5, exceed_rate=0.5)
    raw = dict(exceed_rate=0.3)
    base = dict(mdd=0.1, cvar95=0.02, sharpe=0.6)
    assert passes({**base, "exceed_rate": 0.15}, spy, raw, 0.9)["exceed"] is True
    assert passes({**base, "exceed_rate": 0.151}, spy, raw, 0.9)["exceed"] is False
    p = passes({**base, "exceed_rate": 0.15}, spy, raw, 0.9)
    assert p["downside"] and p["sharpe"] and p["beats_raw"] and p["all"]
    p = passes({**base, "mdd": 0.4, "exceed_rate": 0.1}, spy, raw, 0.9)
    assert p["downside"] is False and p["all"] is False
    p = passes({**base, "exceed_rate": 0.1}, spy, None, 0.9)
    assert p["beats_raw"] is None and p["all"] is True


def _base():
    return (dict(mdd=0.1, cvar95=0.02, sharpe=0.6, exceed_rate=0.1),
            dict(mdd=0.3, cvar95=0.05, sharpe=0.5, exceed_rate=0.5), dict(exceed_rate=0.3))


def test_passes_individual_failures():
    m, spy, raw = _base()
    p = passes({**m, "exceed_rate": 0.4}, spy, {"exceed_rate": 0.3}, 0.9)
    assert p["beats_raw"] is False and p["exceed"] is False and p["all"] is False
    p = passes({**m, "exceed_rate": 0.12}, spy, {"exceed_rate": 0.1}, 0.9)
    assert p["beats_raw"] is False and p["exceed"] is True and p["all"] is False
    p = passes({**m, "sharpe": 0.4}, spy, raw, 0.9)
    assert p["sharpe"] is False and p["all"] is False
    p = passes({**m, "cvar95": 0.06}, spy, raw, 0.9)
    assert p["downside"] is False and p["all"] is False
    p = passes({**m, "sharpe": 0.4}, spy, None, 0.9)
    assert p["beats_raw"] is None and p["all"] is False


def test_passes_nan_is_unknown():
    nan = float("nan")
    m, spy, raw = _base()
    p = passes({**m, "exceed_rate": nan}, spy, raw, 0.9)
    assert p["exceed"] is None and p["beats_raw"] is None and p["all"] is None
    p = passes(m, spy, {"exceed_rate": nan}, 0.9)
    assert p["beats_raw"] is None and p["all"] is None
    assert passes({**m, "sharpe": nan}, spy, raw, 0.9)["sharpe"] is None
    assert passes({**m, "mdd": nan}, spy, raw, 0.9)["downside"] is None
    assert passes(m, {**spy, "cvar95": nan}, raw, 0.9)["downside"] is None
    # False wins over unknown
    assert passes({**m, "exceed_rate": nan, "sharpe": 0.1}, spy, raw, 0.9)["all"] is False
    # raw None with NaN in another criterion
    assert passes({**m, "sharpe": nan}, spy, None, 0.9)["all"] is None
