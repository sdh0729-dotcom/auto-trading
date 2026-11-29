"""Forecast-quality metrics, allocation performance metrics and pass criteria."""
from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd

from autotrade.alloc.backtest import BacktestResult

EPS = 1e-12


def forecast_metrics(cal: pd.DataFrame, alpha: float, high_vol_anchors) -> dict:
    d = cal[np.isfinite(cal["y"]) & np.isfinite(cal["upper"])]
    nan = float("nan")
    if d.empty:
        return dict(n=0, coverage=nan, coverage_gap=nan, mean_width=nan,
                    coverage_high_vol=nan, two_sided_coverage=nan, two_sided_width=nan)
    cov = float((d["y"] <= d["upper"]).mean())
    hv = d[d["anchor"].isin(pd.DatetimeIndex(high_vol_anchors))]
    cov_hv = float((hv["y"] <= hv["upper"]).mean()) if len(hv) else nan
    two = d[np.isfinite(d["lower"]) & np.isfinite(d["upper2"])]
    ts_cov = float(((two["lower"] <= two["y"]) & (two["y"] <= two["upper2"])).mean()) if len(two) else nan
    ts_w = float((two["upper2"] - two["lower"]).mean()) if len(two) else nan
    return dict(n=int(len(d)), coverage=cov, coverage_gap=cov - alpha,
                mean_width=float((d["upper"] - d["point"]).mean()),
                coverage_high_vol=cov_hv, two_sided_coverage=ts_cov, two_sided_width=ts_w)


def high_vol_anchors(feats: pd.DataFrame, q: float = 0.8) -> pd.DatetimeIndex:
    per = feats["mkt_rv22"].groupby(level="anchor").first().dropna()
    if per.empty:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(per.index[per >= per.quantile(q)])


def alloc_metrics(res: BacktestResult, cash_r: pd.Series, target_vol: float,
                  anchors: Iterable, cash: str = "BIL") -> dict:
    ret = res.returns.astype(float)
    n = len(ret)
    nan = float("nan")
    if n == 0:
        return dict(exceed_rate=nan, cvar95=nan, mdd=nan, sharpe=nan, cagr=nan,
                    turnover=nan, cash_share=nan)
    k = max(1, math.ceil(0.05 * n))
    cvar = -float(np.sort(ret.to_numpy())[:k].mean())
    eq = np.concatenate([[1.0], res.equity.to_numpy()])
    mdd = float((1 - eq / np.maximum.accumulate(eq)).max())
    ex = ret - cash_r.reindex(ret.index).fillna(0.0)
    sd = ex.std(ddof=1)
    sharpe = float(ex.mean() / sd * math.sqrt(252)) if n > 1 and sd > 0 else nan
    cagr = float(np.prod(1 + ret.to_numpy()) ** (252 / n) - 1)
    turn = float(res.turnover.sum() * 252 / n)
    cash_share = float(res.weights[cash].mean()) if cash in res.weights else nan

    lr = np.log1p(ret.to_numpy())
    idx = ret.index
    flags = []
    for a in anchors:
        pos = int(idx.searchsorted(pd.Timestamp(a), side="right"))
        if pos + 5 > n:
            continue
        realized = math.sqrt(252 / 5 * float((lr[pos:pos + 5] ** 2).sum()))
        flags.append(realized > target_vol)
    exceed = float(np.mean(flags)) if flags else nan
    return dict(exceed_rate=exceed, cvar95=cvar, mdd=mdd, sharpe=sharpe, cagr=cagr,
                turnover=turn, cash_share=cash_share)


def _nan(*xs) -> bool:
    return any(x is None or (isinstance(x, float) and math.isnan(x)) for x in xs)


def passes(m: dict, spy: dict, raw: dict | None, alpha: float) -> dict:
    """Each criterion is True/False, or None (unknown) when an input is NaN.
    `all` is False if any criterion is False, else None if any non-skipped one is
    None, else True. beats_raw is None (skipped for `all`) when raw is None; a NaN
    input makes it None (unknown)."""
    exceed = None if _nan(m["exceed_rate"]) else bool(m["exceed_rate"] <= 1 - alpha + 0.05 + EPS)
    downside = (None if _nan(m["mdd"], m["cvar95"], spy["mdd"], spy["cvar95"])
                else bool(m["mdd"] < spy["mdd"] and m["cvar95"] < spy["cvar95"]))
    sharpe = None if _nan(m["sharpe"], spy["sharpe"]) else bool(m["sharpe"] >= spy["sharpe"])
    if raw is None:
        beats, vals = None, [exceed, downside, sharpe]
    else:
        beats = (None if _nan(m["exceed_rate"], raw["exceed_rate"])
                 else bool(m["exceed_rate"] < raw["exceed_rate"]))
        vals = [exceed, downside, sharpe, beats]
    allp = False if any(v is False for v in vals) else (None if any(v is None for v in vals) else True)
    return dict(exceed=exceed, downside=downside, sharpe=sharpe, beats_raw=beats, all=allp)
