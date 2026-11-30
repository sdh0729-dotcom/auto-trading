"""Walk-forward forecasts: quarterly refits on realized history, weekly anchors in between.

At each refit date R (first anchor of each calendar quarter) every model's parameters are
fit using only (a) returns up to and including R and (b) past anchors whose label had
already ended strictly before R (label_end < R). Until the next refit the parameters stay
frozen; at each anchor only the inputs (returns through the anchor, that anchor's
features) advance. A model that cannot fit at R (GARCH: < 250 returns, error or no
convergence; HAR: < 52 realized samples or missing features; LightGBM: < 500 pooled
samples) emits its stand-in's values (GARCH -> EWMA, HAR -> HV, lgbm / qlgbm -> EWMA) with
fallback=True. No row is emitted at an anchor where the symbol has no valid return (before
listing, after delisting, or on a halt). Each model's y/point ratio pool holds only points
that model issued itself for that symbol (no fallbacks, no HAR points clipped at the floor).

HV, EWMA, GARCH and HAR are fit per symbol. lgbm and qlgbm are pooled: at R one model is fit
on the (anchor, symbol) rows of every symbol already in the pool at R (`pool_since`: symbol ->
the date it joined the pool, None = always; a symbol joins once, at the first quarter start
it enters the stock universe, so membership after R never shapes R's fit) with label_end < R
and finite y > 0, finite features and a finite EWMA point (the EWMA point this walk-forward
issued at that anchor);
features = the 7 FEATURE_COLUMNS + log(EWMA point) + the symbol's category code (its
position among the sorted input symbols); target = log y. It predicts every anchor of R's
block in one batch; a row whose features are not all finite at its anchor gets the EWMA
values with fallback=True.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from autotrade.alloc import models as md
from autotrade.alloc.targets import FEATURE_COLUMNS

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
                 pool_since: dict | None = None,
                 params_out: dict | None = None) -> pd.DataFrame:
    """Long frame COLUMNS, one row per (anchor, symbol, model) with a finite point, ordered
    by (input symbol order, anchor, `models` order).

    pool_since: {symbol: Timestamp or None}; a symbol's rows enter the pooled fit at R
    only when its value is None (always pooled) or <= R. It must cover every forecast
    symbol (KeyError otherwise). Omitted (None) = every symbol always pooled.

    params_out, if given, is filled with {(model, symbol, refit_date): params or None}; for
    the pooled models params are {"booster": ..., "ratio": ...} (lgbm, ratio = that symbol's)
    and {"boosters": (q50, q90, q95)} (qlgbm), shared across symbols, None on a fallback.
    """
    models = tuple(models)
    unknown = set(models) - set(md.MODELS)
    if unknown:
        raise ValueError(f"unknown models: {sorted(unknown)}")
    if tuple(md.qkey(a) for a in alphas) != ("q90", "q95"):
        raise ValueError("alphas must be (0.90, 0.95)")
    # stand-ins are computed even when not requested, so fallbacks match them exactly
    needed = tuple(m for m in md.MODELS if m not in md.POOLED
                   and (m in models or any(md.FALLBACK.get(k) == m for k in models)))
    pooled = tuple(m for m in models if m in md.POOLED)
    order = {m: i for i, m in enumerate(models)}

    anchors = pd.DatetimeIndex(anchors).sort_values()
    gov = refit_dates(anchors, refit)
    le = pd.Series(label_end).reindex(anchors)
    le_vals = le.to_numpy()
    pos = pd.Series(np.arange(len(anchors)), index=anchors)
    feat_syms = set(feats.index.get_level_values("symbol"))
    syms = [c for c in r.columns if c in feat_syms]
    n_s, n_a = len(syms), len(anchors)
    if pooled:  # per (symbol, anchor): features, y, and the issued EWMA values
        F = np.full((n_s, n_a, len(FEATURE_COLUMNS)), np.nan)
        Y = np.full((n_s, n_a), np.nan)
        E = np.full((n_s, n_a, 3), np.nan)
    rows = []  # ((symbol pos, anchor pos, model pos), row)
    for si, s in enumerate(syms):
        rs = r[s].astype(float).dropna()
        fs = feats.xs(s, level="symbol").reindex(anchors)
        ys = (y[s] if s in y.columns else pd.Series(np.nan, index=anchors)).reindex(anchors)
        if pooled:
            F[si] = fs.reindex(columns=FEATURE_COLUMNS).to_numpy(dtype=float)
            Y[si] = ys.to_numpy(dtype=float)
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
                ai = int(pos[a])
                r_hist = rs.loc[:a]
                fnow = fs.loc[a]
                vals: dict[str, tuple[dict, bool]] = {}
                for m in needed:  # MODELS order: stand-ins (hv, ewma) come first
                    out, fb = _forecast(m, params[m], r_hist, fnow, alphas, vals)
                    vals[m] = (out, fb)
                    if _own_point(m, out["point"], fb):
                        issued[m][a] = out["point"]
                if pooled:
                    e = vals["ewma"][0]
                    E[si, ai] = (e["point"], e["q90"], e["q95"])
                for m in models:
                    if m in md.POOLED:
                        continue
                    out, fb = vals[m]
                    if not np.isfinite(out["point"]):
                        continue
                    rows.append(((si, ai, order[m]),
                                 (a, s, m, out["point"], out["q90"], out["q95"],
                                  ys[a], le[a], fb)))
    if pooled:
        since = [None if pool_since is None else pool_since[s] for s in syms]
        rows += _pooled_rows(pooled, syms, anchors, gov, le, F, Y, E, alphas, order,
                             params_out, since)
    rows.sort(key=lambda kv: kv[0])
    df = pd.DataFrame([row for _, row in rows], columns=COLUMNS)
    df["anchor"] = pd.to_datetime(df["anchor"])
    df["label_end"] = pd.to_datetime(df["label_end"])
    df["fallback"] = df["fallback"].astype(bool)
    for c in ("point", "q90", "q95", "y"):
        df[c] = df[c].astype(float)
    return df


def _pooled_rows(pooled, syms, anchors, gov, le, F, Y, E, alphas, order, params_out,
                 since):
    """Rows of the pooled LightGBM models (see the module docstring). E[s, a] holds the
    EWMA (point, q90, q95) issued at (a, s), NaN where the symbol had no forecast.
    since[i]: the date syms[i] joins the pool (None = always)."""
    n_s, n_a = Y.shape
    code_of = {s: i for i, s in enumerate(sorted(syms))}
    codes = np.repeat(np.array([code_of[s] for s in syms], dtype=float), n_a)
    X = md.pooled_matrix(F.reshape(n_s * n_a, -1), E[..., 0].reshape(-1), codes)
    X = X.reshape(n_s, n_a, -1)
    finite_x = np.isfinite(X).all(axis=-1)                  # implies EWMA point > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        log_y = np.where(Y > 0, np.log(np.where(Y > 0, Y, 1.0)), np.nan)
    trainable = finite_x & np.isfinite(log_y)
    emit = np.isfinite(E[..., 0])                           # the symbol has a forecast
    le_vals = le.to_numpy()
    issued = np.full((n_s, n_a), np.nan)                    # lgbm's own points
    pos = pd.Series(np.arange(n_a), index=anchors)
    rows = []
    for R, block in gov.groupby(gov.to_numpy(), sort=True):
        R = pd.Timestamp(R)
        done = np.asarray(pd.notna(le_vals) & (le_vals < np.datetime64(R)), dtype=bool)
        in_pool = np.array([d is None or pd.Timestamp(d) <= R for d in since], dtype=bool)
        tr = trainable & done[None, :] & in_pool[:, None]
        fits: dict = {m: None for m in pooled}
        if int(tr.sum()) >= md.LGBM_MIN_SAMPLES:
            Xtr, ytr = X[tr], log_y[tr]
            if "lgbm" in pooled:
                ratio = np.array([md.ratio_quantiles_arrays(Y[i, done], issued[i, done],
                                                            alphas) for i in range(n_s)])
                fits["lgbm"] = (md.fit_lgbm(Xtr, ytr), ratio)
            if "qlgbm" in pooled:
                fits["qlgbm"] = md.fit_qlgbm(Xtr, ytr)
        if params_out is not None:
            for i, s in enumerate(syms):
                if "lgbm" in pooled:
                    f = fits["lgbm"]
                    params_out[("lgbm", s, R)] = (None if f is None else
                                                  {"booster": f[0], "ratio": tuple(f[1][i])})
                if "qlgbm" in pooled:
                    f = fits["qlgbm"]
                    params_out[("qlgbm", s, R)] = None if f is None else {"boosters": f}
        bi = pos[block.index].to_numpy()
        si, aj = np.nonzero(emit[:, bi])
        ai = bi[aj]
        if len(si) == 0:
            continue
        pred = finite_x[si, ai]
        for m in pooled:
            vals = E[si, ai].copy()                          # fallback: the EWMA's values
            fb = np.ones(len(si), dtype=bool)
            if fits[m] is not None and pred.any():
                Xp = X[si[pred], ai[pred]]
                if m == "lgbm":
                    booster, ratio = fits[m]
                    vals[pred] = md.predict_lgbm(booster, Xp, ratio[si[pred]])
                    issued[si[pred], ai[pred]] = vals[pred, 0]
                else:
                    vals[pred] = md.predict_qlgbm(fits[m], Xp)
                fb[pred] = False
            for k in range(len(si)):
                a = anchors[ai[k]]
                rows.append(((int(si[k]), int(ai[k]), order[m]),
                             (a, syms[si[k]], m, vals[k, 0], vals[k, 1], vals[k, 2],
                              Y[si[k], ai[k]], le.iloc[ai[k]], bool(fb[k]))))
    return rows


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
