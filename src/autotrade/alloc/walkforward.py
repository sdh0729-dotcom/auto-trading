"""Walk-forward forecasts: quarterly refits on realized history, weekly anchors in between.

At each refit date R (first anchor of each calendar quarter) every model's parameters are
fit per symbol using only (a) returns up to and including R and (b) past anchors whose
label had already ended strictly before R (label_end < R). Until the next refit the
parameters stay frozen; at each anchor only the inputs (returns through the anchor, that
anchor's features) advance. A model that cannot fit at R (GARCH: < 250 returns, error or
no convergence; HAR: < 52 realized samples or missing features) emits its stand-in's
values (GARCH -> EWMA, HAR -> HV) with fallback=True. No row is emitted at an anchor where
the symbol has no valid return (before listing, after delisting, or on a halt). Each
model's y/point ratio pool holds only points that model issued itself (no fallbacks, no
HAR points clipped at the floor).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from autotrade.alloc import models as md

COLUMNS = ["anchor", "symbol", "model", "point", "q90", "q95", "y", "label_end", "fallback"]
_PERIOD = {"QS": "Q", "MS": "M", "YS": "Y", "AS": "Y"}


def refit_dates(anchors, refit: str = "QS") -> pd.Series:
    """anchor -> the refit date governing it (first anchor of its period)."""
    anchors = pd.DatetimeIndex(anchors).sort_values()
    per = anchors.to_period(_PERIOD.get(refit, refit))
    first = pd.Series(anchors, index=anchors).groupby(np.asarray(per)).transform("min")
    return first


def walk_forward(r: pd.DataFrame, feats: pd.DataFrame, y: pd.DataFrame, label_end: pd.Series,
                 anchors, models=md.MODELS, refit: str = "QS", *, alphas=md.ALPHAS,
                 params_out: dict | None = None) -> pd.DataFrame:
    """Long frame COLUMNS, one row per (anchor, symbol, model) with a finite point.

    params_out, if given, is filled with {(model, symbol, refit_date): params or None}.
    """
    models = tuple(models)
    unknown = set(models) - set(md.MODELS)
    if unknown:
        raise ValueError(f"unknown models: {sorted(unknown)}")
    if tuple(md.qkey(a) for a in alphas) != ("q90", "q95"):
        raise ValueError("alphas must be (0.90, 0.95)")
    # stand-ins are computed even when not requested, so fallbacks match them exactly
    needed = tuple(m for m in md.MODELS
                   if m in models or any(md.FALLBACK.get(k) == m for k in models))

    anchors = pd.DatetimeIndex(anchors).sort_values()
    gov = refit_dates(anchors, refit)
    le = pd.Series(label_end).reindex(anchors)
    le_vals = le.to_numpy()
    feat_syms = set(feats.index.get_level_values("symbol"))
    rows = []
    for s in [c for c in r.columns if c in feat_syms]:
        rs = r[s].astype(float).dropna()
        fs = feats.xs(s, level="symbol").reindex(anchors)
        ys = (y[s] if s in y.columns else pd.Series(np.nan, index=anchors)).reindex(anchors)
        issued = {m: pd.Series(np.nan, index=anchors) for m in needed}
        for R, block in gov.groupby(gov.to_numpy(), sort=True):
            R = pd.Timestamp(R)
            done = np.asarray(pd.notna(le_vals) & (le_vals < np.datetime64(R)), dtype=bool)
            base = fs[done].assign(y=ys[done])
            r_fit = rs.loc[:R]
            params = {}
            for m in needed:
                hist = base.assign(point=issued[m][done])
                params[m] = md.FIT[m](r_fit, hist, alphas)
                if params_out is not None and m in models:
                    params_out[(m, s, R)] = params[m]
            for a in block.index:
                if a not in rs.index:  # delisted, not yet listed, or halted: no forecast
                    continue
                r_hist = rs.loc[:a]
                fnow = fs.loc[a]
                vals: dict[str, tuple[dict, bool]] = {}
                for m in needed:  # MODELS order: stand-ins (hv, ewma) come first
                    out, fb = _forecast(m, params[m], r_hist, fnow, alphas, vals)
                    vals[m] = (out, fb)
                    if _own_point(m, out["point"], fb):
                        issued[m][a] = out["point"]
                for m in models:
                    out, fb = vals[m]
                    if not np.isfinite(out["point"]):
                        continue
                    rows.append((a, s, m, out["point"], out["q90"], out["q95"],
                                 ys[a], le[a], fb))
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["anchor"] = pd.to_datetime(df["anchor"])
    df["label_end"] = pd.to_datetime(df["label_end"])
    df["fallback"] = df["fallback"].astype(bool)
    for c in ("point", "q90", "q95", "y"):
        df[c] = df[c].astype(float)
    return df


def _own_point(m: str, point: float, fallback: bool) -> bool:
    """Whether a point enters the model's own y/point ratio pool: never a stand-in's value
    (fallback), never non-finite, and never a HAR point clipped at its floor."""
    if fallback or not np.isfinite(point):
        return False
    return not (m == "har" and point <= md.HAR_FLOOR)


def _forecast(m, params, r_hist, fnow, alphas, done: dict) -> tuple[dict, bool]:
    stand_in = md.FALLBACK.get(m)
    if stand_in is not None:
        ok = params is not None
        if ok and m == "har":
            ok = np.isfinite(md.har_point(params["coef"], fnow))
        if not ok:
            return done[stand_in][0], True
    return md.FORECAST[m](r_hist, None, fnow, alphas, params=params), False
