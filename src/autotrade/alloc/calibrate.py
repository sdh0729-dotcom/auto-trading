"""Conformal upper-bound calibration of the walk-forward vol forecasts (4 methods).

Score s = y - q̂ (q̂ = the model's own q90/q95), signed residual e = y - point. Scores are
pooled per (model, symbol). At anchor t a score is usable only if its label has ended by
t's close (label_end <= t) and its y is finite - the same rule for every method, so no
label that ends after t is ever seen. Calibrated upper = q̂ + Q_w(s, α); two-sided band
lower = point + Q_w(e, (1-α)/2), upper2 = point + Q_w(e, (1+α)/2) with the same weights.
Fewer than MIN_SCORES (20) usable scores, or method "none": upper = q̂ and the band is the
model's own symmetric fallback lower = point - (q̂ - point), upper2 = q̂.

Methods (rolling / time / regime share one buffer: the last cfg.rolling_w = 250 usable
scores, counted in scores, in anchor order - the paper's window I_t of size m):
- none:    q̂ unchanged.
- rolling: equal weights on the buffer (the paper's SWC: λ = 0, h = ∞).
- time:    w = 0.5 ** (age / cfg.halflife), age = trading days from the score's label_end
           to the anchor (positions in `calendar` if given, else numpy business days via
           busday_count - an approximation that ignores exchange holidays). Paper's TWC.
- regime:  time weight × regime-similarity kernel (paper's RWC), below.

Weighted quantile Q_w(v, q): the smallest v_i whose cumulative normalized weight reaches q
(numpy's method="inverted_cdf" when weights are equal; NOT numpy's "higher", which uses the
(n-1) grid). It always returns an observed score and never interpolates, which is the
paper's definition and the conservative conformal convention.

Regime weighting - paper-faithful (Schmitt, "Taming Tail Risk in Financial Markets:
Conformal Calibration for Nonstationary Portfolio VaR", arXiv:2602.03903v3, read
2026-11-29). Taken from the paper:
- score s_i = y_i - q̂_i, bound U_t = q̂_t + ĉ_t, ĉ_t a weighted quantile of past scores
  over a window of the last m scores;
- weights w_i(t) = exp(-λ(t - i)) · exp(-‖z_i - z_t‖² / (2h²)) (recency × Gaussian kernel),
  TWC = RWC with h = ∞, SWC = TWC with λ = 0;
- regime map z = (21-day realized vol, 5-day mean absolute return) of the asset itself,
  using information up to the forecast time only, each coordinate standardized with fixed
  pre-out-of-sample statistics (not a rolling window); h is in SD units;
- h tuned on the in-sample period over the sweep {0.5, 1, 2} (the paper also sweeps ∞,
  which is the "time" method here);
- ESS safeguard: n_eff = (Σw)² / Σw²; if n_eff < n_min the kernel is dropped for that
  step and TWC weights are used.
Deviations (and why):
- z = (rv22, rv5) of the symbol (REGIME_FEATURES): rv22 is our 22-day RV (paper: 21);
  rv5 is a 5-day root-mean-square return where the paper uses mean absolute return
  (features are only computed at anchors, so MAR5 is not available). Features use rows
  <= anchor close; the forecast is issued at that close for days t+1..t+5, which is the
  paper's "through t-1" timing. The spec's fallback vector (mkt_rv22, mkt_ret63, rv22) is
  available as SPEC_REGIME_FEATURES via `regime_features=`.
- λ = ln 2 / cfg.halflife per trading day of score age (half-life 60), shared with "time".
- Standardization: per symbol (each series by its own statistics, as the paper does for
  its single series), mean/std (ddof=0) over that symbol's frame rows with
  label_end <= `fit_end` (the fitting boundary, e.g. the train end); a zero or undefined
  std becomes 1. `regime_stats=(mean, std)` supplies fixed statistics instead - either
  DataFrames (index symbol, columns features) or the {symbol: {feature: v}} dicts that
  df.attrs["regime_stats"] holds, so a train-period fit can be fed back. A score whose z has
  a NaN gets kernel weight 0; an anchor whose z has a NaN (or a symbol without stats)
  uses TWC weights.
- h is chosen per model, minimizing |coverage - α| of `upper` over the frame's rows with
  finite y, >= 20 usable scores and label_end <= `fit_end` (paper: |Exc - α| +
  0.5·max(0, RollMax - α) on a validation period). Ties go to the larger h. Rows after
  fit_end are still calibrated (with the fitted h and stats) but never influence the fit.
  Whenever something must be fitted (regime_h or regime_stats not given), fit_end is
  required - there is no implicit "the whole frame is train" default. `regime_h=` (float
  or {model: h}) fixes h. Chosen h: df.attrs["regime_h"] = {model: h}; per-candidate TWC
  fallback counts: df.attrs["regime_twc_rows_by_h"] = {h: rows}.
- n_min = REGIME_MIN_ESS = 10 (the paper does not report its value).
- Finite-sample level: the paper uses ρ_t = min(1, α(1 + 1/W_t)), W_t = Σ unnormalized
  weights, in every experiment. The plan's binding rule is the plain α-quantile, so that
  is the default; `finite_sample=True` applies ρ_t (to all of rolling/time/regime; for the
  band, upper level u' = min(1, u(1 + 1/W_t)) and lower level 1 - u'). With weekly
  scores and a 60-day half-life W_t ≈ 18, so ρ_t = 1 (the max score) at α = 0.95.
- The paper is one-sided; the two-sided band is our extension with the same weights.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from autotrade.alloc.config import AllocConfig

CALIBRATIONS = ("none", "rolling", "time", "regime")
MIN_SCORES = 20
REGIME_FEATURES = ("rv22", "rv5")
SPEC_REGIME_FEATURES = ("mkt_rv22", "mkt_ret63", "rv22")
REGIME_H_GRID = (0.5, 1.0, 2.0)
REGIME_MIN_ESS = 10.0
_QCOL = {0.90: "q90", 0.95: "q95"}
_TOL = 1e-12


def weighted_quantile(values, weights, q: float) -> float:
    """Smallest value whose cumulative normalized weight reaches q (NaN if no weight)."""
    v = np.asarray(values, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    if v.shape != w.shape:
        raise ValueError("values and weights must have the same length")
    if np.any(w < 0):
        raise ValueError("weights must be non-negative")
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return float("nan")
    v, w = v[ok], w[ok]
    order = np.argsort(v, kind="stable")
    c = np.cumsum(w[order])
    i = int(np.argmax(c >= q * c[-1] * (1 - _TOL)))
    return float(v[order][i])


def calibrate(fc: pd.DataFrame, feats: pd.DataFrame, method: str, alpha: float,
              cfg: AllocConfig, *, calendar=None, regime_h=None, regime_stats=None,
              regime_features=REGIME_FEATURES, finite_sample: bool = False,
              fit_end=None) -> pd.DataFrame:
    """Copy of fc with columns upper, lower, upper2 and n_scores (usable scores in the
    buffer at that anchor). See the module docstring for the rules."""
    if method not in CALIBRATIONS:
        raise ValueError(f"unknown calibration {method!r}; expected one of {CALIBRATIONS}")
    qcol = next((c for a, c in _QCOL.items() if np.isclose(alpha, a)), None)
    if qcol is None or not any(np.isclose(alpha, a) for a in cfg.alphas):
        raise ValueError(f"alpha must be one of {cfg.alphas}")
    alpha = float(alpha)
    out = fc.copy()
    qhat = out[qcol].to_numpy(float)
    point = out["point"].to_numpy(float)
    out["upper"] = qhat
    out["lower"] = 2 * point - qhat
    out["upper2"] = qhat
    out["n_scores"] = 0
    out.attrs = {"method": method, "alpha": alpha}
    if method == "none" or out.empty:
        return out

    regime_features = tuple(regime_features)
    if method == "regime":
        missing = [c for c in regime_features if c not in feats.columns]
        if missing:
            raise ValueError(f"feats lacks regime features {missing}")
        if fit_end is None and (regime_h is None or regime_stats is None):
            raise ValueError("regime calibration needs fit_end to fit h / z statistics "
                             "(or pass both regime_h and regime_stats)")
        le_all = pd.to_datetime(out["label_end"])
        fit_rows = (np.zeros(len(out), dtype=bool) if fit_end is None else
                    (le_all.notna() & (le_all <= pd.Timestamp(fit_end))).to_numpy())
        z, stats = _standardized(out, feats, regime_features, regime_stats, fit_rows)
        h_grid = _h_candidates(regime_h, out["model"].unique())
    else:
        z, stats, h_grid = None, None, None

    cal = None if calendar is None else pd.DatetimeIndex(calendar).sort_values()
    anchor = pd.to_datetime(out["anchor"]).to_numpy("datetime64[ns]")
    le = pd.to_datetime(out["label_end"]).to_numpy("datetime64[ns]")
    yv = out["y"].to_numpy(float)
    n_rows = len(out)
    n_scores = np.zeros(n_rows, dtype=int)
    # results per h (a single key None for rolling/time)
    keys = [None] if method != "regime" else sorted({h for hs in h_grid.values() for h in hs})
    res = {k: np.tile(np.c_[qhat, 2 * point - qhat, qhat], 1) for k in keys}
    twc = {k: np.zeros(n_rows, dtype=bool) for k in keys}

    models_arr = out["model"].to_numpy()
    for _, rows in out.groupby(["model", "symbol"], sort=False).indices.items():
        rows = np.asarray(rows)
        rows = rows[np.argsort(anchor[rows], kind="stable")]
        a, l_, y_ = anchor[rows], le[rows], yv[rows]
        valid = np.isfinite(y_) & ~np.isnat(l_)
        cols = np.flatnonzero(valid)
        if cols.size == 0:
            continue
        s = y_[cols] - qhat[rows][cols]
        e = y_[cols] - point[rows][cols]
        usable = l_[cols][None, :] <= a[:, None]
        rc = np.cumsum(usable[:, ::-1], axis=1)[:, ::-1]
        keep = usable & (rc <= cfg.rolling_w)
        cnt = keep.sum(axis=1)
        n_scores[rows] = cnt
        ok = cnt >= MIN_SCORES
        if not ok.any():
            continue
        if method == "rolling":
            wsets = {None: keep.astype(float)}
            fb = {None: np.zeros(len(rows), dtype=bool)}
        else:
            age = _age(a, l_[cols], cal)
            tw = np.where(keep, 0.5 ** (np.clip(age, 0, None) / cfg.halflife), 0.0)
            if method == "time":
                wsets, fb = {None: tw}, {None: np.zeros(len(rows), dtype=bool)}
            else:
                zr = z[rows]
                zc = zr[cols]
                d2 = ((zr[:, None, :] - zc[None, :, :]) ** 2).sum(axis=2)
                d2 = np.where(np.isnan(d2), np.inf, d2)
                anchor_nan = np.isnan(zr).any(axis=1)
                model = models_arr[rows[0]]
                wsets, fb = {}, {}
                for h in h_grid[model]:
                    w = tw * np.exp(-d2 / (2.0 * h * h))
                    sw = w.sum(axis=1)
                    sq = (w * w).sum(axis=1)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ess = np.where(sq > 0, sw * sw / sq, 0.0)
                    use_t = anchor_nan | (ess < REGIME_MIN_ESS)
                    wsets[h] = np.where(use_t[:, None], tw, w)
                    fb[h] = use_t
        for k, w in wsets.items():
            r_ok = rows[ok]
            wk = w[ok]
            tot = wk.sum(axis=1)
            lo_lv, hi_lv = (1 - alpha) / 2, (1 + alpha) / 2
            if finite_sample:
                up_lv = np.minimum(1.0, alpha * (1 + 1 / tot))
                hi_lv = np.minimum(1.0, hi_lv * (1 + 1 / tot))
                lo_lv = 1 - hi_lv
            else:
                up_lv = np.full(len(r_ok), alpha)
                hi_lv = np.full(len(r_ok), hi_lv)
                lo_lv = np.full(len(r_ok), lo_lv)
            res[k][r_ok, 0] = qhat[r_ok] + _row_wq(s, wk, up_lv)
            res[k][r_ok, 1] = point[r_ok] + _row_wq(e, wk, lo_lv)
            res[k][r_ok, 2] = point[r_ok] + _row_wq(e, wk, hi_lv)
            twc[k][r_ok] = fb[k][ok]

    out["n_scores"] = n_scores
    if method != "regime":
        final = res[None]
    else:
        calibrated = (n_scores >= MIN_SCORES) & np.isfinite(yv) & fit_rows
        models = out["model"].to_numpy()
        final = np.tile(np.c_[qhat, 2 * point - qhat, qhat], 1)
        chosen, cover = {}, {}
        used_twc = np.zeros(n_rows, dtype=bool)
        for m in out["model"].unique():
            mm = models == m
            sel = mm & calibrated
            cover[m] = {h: (float(np.mean(yv[sel] <= res[h][sel, 0])) if sel.any() else None)
                        for h in h_grid[m]}
            best = None
            for h in sorted(h_grid[m], reverse=True):  # ties -> larger h
                c = cover[m][h]
                if c is None:
                    continue
                if best is None or abs(c - alpha) < abs(cover[m][best] - alpha):
                    best = h
            if best is None:
                best = 1.0 if 1.0 in h_grid[m] else h_grid[m][0]
            chosen[m] = best
            final[mm] = res[best][mm]
            used_twc[mm] = twc[best][mm]
        out.attrs.update({
            "regime_h": chosen, "regime_coverage": cover,
            "regime_features": regime_features, "regime_stats": stats,
            "regime_min_ess": REGIME_MIN_ESS,
            "regime_twc_rows": int((used_twc & (n_scores >= MIN_SCORES)).sum()),
            "regime_twc_rows_by_h": {h: int((twc[h] & (n_scores >= MIN_SCORES)).sum())
                                     for h in keys},
            "regime_fit_end": None if fit_end is None else str(pd.Timestamp(fit_end).date()),
        })
    out["upper"] = final[:, 0]
    out["lower"] = final[:, 1]
    out["upper2"] = final[:, 2]
    return out


def _row_wq(v: np.ndarray, w: np.ndarray, q: np.ndarray) -> np.ndarray:
    """weighted_quantile of the same values v for every row of weights w at levels q."""
    order = np.argsort(v, kind="stable")
    c = np.cumsum(w[:, order], axis=1)
    tot = c[:, -1]
    idx = np.argmax(c >= (q * tot * (1 - _TOL))[:, None], axis=1)
    outv = v[order][idx]
    return np.where(tot > 0, outv, np.nan)


def _age(anchors: np.ndarray, label_ends: np.ndarray, cal) -> np.ndarray:
    """Trading days from each score's label_end (columns) to each anchor (rows)."""
    if cal is not None:
        pa = cal.searchsorted(anchors)
        pl = cal.searchsorted(label_ends)
        return (pa[:, None] - pl[None, :]).astype(float)
    ad = anchors.astype("datetime64[D]")
    ld = label_ends.astype("datetime64[D]")
    return np.busday_count(ld[None, :], ad[:, None]).astype(float)


def _h_candidates(regime_h, models) -> dict:
    if regime_h is None:
        return {m: REGIME_H_GRID for m in models}
    if isinstance(regime_h, dict):
        missing = [m for m in models if m not in regime_h]
        if missing:
            raise ValueError(f"regime_h lacks models {missing}")
        return {m: (float(regime_h[m]),) for m in models}
    return {m: (float(regime_h),) for m in models}


def _standardized(out: pd.DataFrame, feats: pd.DataFrame, cols: tuple, regime_stats,
                  fit_rows: np.ndarray):
    """Per-row z (n_rows × d) and the stats used, as {"mean"/"std": {symbol: {feat: v}}}."""
    key = pd.MultiIndex.from_arrays([pd.to_datetime(out["anchor"]), out["symbol"]],
                                    names=["anchor", "symbol"])
    raw = feats[list(cols)].reindex(key)
    raw.index = out.index
    if regime_stats is None:
        base = raw[fit_rows].assign(_a=out["anchor"].to_numpy()[fit_rows],
                                    _s=out["symbol"].to_numpy()[fit_rows])
        base = base.drop_duplicates(["_a", "_s"]).drop(columns="_a")
        mean = base.groupby("_s")[list(cols)].mean()
        std = base.groupby("_s")[list(cols)].std(ddof=0)
    else:
        mean, std = (_stats_frame(x)[list(cols)] for x in regime_stats)
    std = std.where(std > 0, 1.0)
    syms = out["symbol"].to_numpy()
    m_rows = mean.reindex(syms).to_numpy(float)
    s_rows = std.reindex(syms).to_numpy(float)
    z = (raw.to_numpy(float) - m_rows) / s_rows
    stats = {"mean": {str(k): {c: float(v) for c, v in r.items()}
                      for k, r in mean.to_dict("index").items()},
             "std": {str(k): {c: float(v) for c, v in r.items()}
                     for k, r in std.to_dict("index").items()}}
    return z, stats


def _stats_frame(x) -> pd.DataFrame:
    """Stats as a DataFrame (index symbol, columns features) from a frame or nested dict."""
    if isinstance(x, pd.DataFrame):
        return x
    return pd.DataFrame.from_dict(dict(x), orient="index")
