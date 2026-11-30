"""5-day volatility forecasters: HV, EWMA, GARCH(1,1)-t, HAR (per symbol) and LightGBM,
quantile LightGBM (pooled across symbols).

Every forecaster answers at one anchor with the annualized 5-day vol
sqrt(252/5 * sum_{k=1..5} sigma^2_{t+k}) and two upper quantiles, using only the returns
up to and including the anchor (`r_hist`) and the realized history (`feats_hist`: one row
per past anchor whose label had already ended, with columns FEATURE_COLUMNS + "y" and,
optionally, "point" = the point this model issued at that anchor).

Each model splits into `fit_<name>(r_fit, feats_hist, alphas)` -> params (frozen between
refits; None = cannot fit) and `forecast_<name>(r_hist, feats_hist, feat_now, alphas,
params=None)`; with params=None the forecaster fits itself on the inputs it was given.

The pooled models (POOLED: lgbm, qlgbm) are fit by walkforward once per refit on the
realized (anchor, symbol) rows of all symbols; this module holds their design matrix
(`pooled_matrix`: the 7 FEATURE_COLUMNS + log(EWMA point) + symbol category code), their
fits (`fit_lgbm` / `fit_qlgbm`: target log y, fixed LGBM_PARAMS, LightGBM's native API) and
batch predictions.
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from arch import arch_model
from scipy.signal import lfilter

from autotrade.alloc.targets import FEATURE_COLUMNS

MODELS = ("hv", "ewma", "garch", "har", "lgbm", "qlgbm")
POOLED = ("lgbm", "qlgbm")
ALPHAS = (0.90, 0.95)
ANN = 252
H = 5
HV_WINDOW = 22
EWMA_LAMBDA = 0.94
EWMA_INIT = 22
GARCH_MIN_OBS = 250
GARCH_SIMS = 4000
HAR_X = ["rv1", "rv5", "rv22"]
HAR_MIN_OBS = 52
HAR_FLOOR = 1e-4
RATIO_MIN_OBS = 20
# pooled LightGBM: fixed hyperparameters (LightGBM accepts these sklearn-style aliases)
LGBM_PARAMS = {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15,
               "min_child_samples": 50, "subsample": 0.8, "subsample_freq": 1,
               "colsample_bytree": 0.8, "verbosity": -1, "random_state": 0}
# runtime only (not a model hyperparameter): one thread is faster at these sizes (OpenMP
# overhead dominates; measured 0.14 s vs 1.75 s for 4 fits on 800 rows) and keeps the
# summation order, hence the forecasts, independent of the machine's core count
LGBM_RUNTIME = {"num_threads": 1}
LGBM_MIN_SAMPLES = 500
QLGBM_QUANTILES = (0.5, 0.90, 0.95)          # -> point, q90, q95
POOLED_COLUMNS = FEATURE_COLUMNS + ["log_point_ewma", "symbol_code"]
SYMBOL_CODE_COL = len(POOLED_COLUMNS) - 1


def qkey(alpha: float) -> str:
    return f"q{int(round(alpha * 100))}"


def _clean(r: pd.Series) -> pd.Series:
    return pd.Series(r, dtype=float).dropna()


def _bands(point: float, quants, alphas) -> dict:
    """point plus upper quantiles, forced monotone: point <= q_a1 <= q_a2 ..."""
    out = {"point": float(point)}
    lo = point
    for a, q in zip(alphas, quants):
        lo = max(float(q), lo)
        out[qkey(a)] = lo
    return out


def ratio_quantiles(feats_hist: pd.DataFrame | None, alphas) -> tuple[float, ...]:
    """Empirical alpha-quantiles of realized y / issued point (1.0 with < 20 ratios)."""
    ones = tuple(1.0 for _ in alphas)
    if feats_hist is None or "y" not in feats_hist or "point" not in feats_hist:
        return ones
    return ratio_quantiles_arrays(feats_hist["y"], feats_hist["point"], alphas)


def ratio_quantiles_arrays(y, p, alphas) -> tuple[float, ...]:
    """ratio_quantiles on plain arrays of realized y and issued points."""
    ones = tuple(1.0 for _ in alphas)
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p) & (p > 0)
    if ok.sum() < RATIO_MIN_OBS:
        return ones
    ratios = y[ok] / p[ok]
    return tuple(float(np.quantile(ratios, a)) for a in alphas)


def _with_points(r_fit: pd.Series, feats_hist: pd.DataFrame, point_fn) -> pd.DataFrame:
    """feats_hist with a "point" column, recomputed from r_fit when the caller gave none."""
    if feats_hist is None or "point" in feats_hist or "y" not in feats_hist:
        return feats_hist
    r = _clean(r_fit)
    pts = [point_fn(r.loc[:a]) for a in feats_hist.index]
    return feats_hist.assign(point=pts)


# ---------------------------------------------------------------- HV
def hv_point(r_hist: pd.Series) -> float:
    r = _clean(r_hist)
    if len(r) < HV_WINDOW:
        return np.nan
    return float(r.iloc[-HV_WINDOW:].std() * np.sqrt(ANN))


def fit_hv(r_fit: pd.Series, feats_hist: pd.DataFrame, alphas=ALPHAS) -> dict:
    return {"ratio": ratio_quantiles(_with_points(r_fit, feats_hist, hv_point), alphas)}


def forecast_hv(r_hist, feats_hist, feat_now, alphas, params=None) -> dict:
    params = params if params is not None else fit_hv(r_hist, feats_hist, alphas)
    p = hv_point(r_hist)
    return _bands(p, [p * k for k in params["ratio"]], alphas)


# ---------------------------------------------------------------- EWMA
def ewma_var(r_hist: pd.Series) -> float:
    """RiskMetrics variance after the last return: seed = variance of the first 22."""
    v = _clean(r_hist).to_numpy()
    if len(v) < EWMA_INIT:
        return np.nan
    s2 = float(np.var(v[:EWMA_INIT]))
    rest = v[EWMA_INIT:]
    if len(rest) == 0:
        return s2
    lam = EWMA_LAMBDA
    out, _ = lfilter([1 - lam], [1, -lam], rest ** 2, zi=[lam * s2])
    return float(out[-1])


def ewma_point(r_hist: pd.Series) -> float:
    # flat variance forecast: sqrt(252/5 * 5 * s2)
    return float(np.sqrt(ANN * ewma_var(r_hist)))


def fit_ewma(r_fit: pd.Series, feats_hist: pd.DataFrame, alphas=ALPHAS) -> dict:
    return {"ratio": ratio_quantiles(_with_points(r_fit, feats_hist, ewma_point), alphas)}


def forecast_ewma(r_hist, feats_hist, feat_now, alphas, params=None) -> dict:
    params = params if params is not None else fit_ewma(r_hist, feats_hist, alphas)
    p = ewma_point(r_hist)
    return _bands(p, [p * k for k in params["ratio"]], alphas)


# ---------------------------------------------------------------- GARCH(1,1)-t
def fit_garch(r_fit: pd.Series, feats_hist: pd.DataFrame | None = None,
              alphas=ALPHAS) -> dict | None:
    """Student-t GARCH(1,1) on returns x100; None if < 250 returns, error or no convergence."""
    v = _clean(r_fit)
    if len(v) < GARCH_MIN_OBS:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(v * 100, vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    except Exception:
        return None
    if getattr(res, "convergence_flag", 0) != 0:
        return None
    prm = res.params
    try:
        out = {"mu": float(prm["mu"]), "omega": float(prm["omega"]),
               "alpha": float(prm["alpha[1]"]), "beta": float(prm["beta[1]"]),
               "nu": float(prm["nu"])}
        cv = np.asarray(res.conditional_volatility, dtype=float)
        out["s2_last"] = float(cv[-1] ** 2)
    except (KeyError, IndexError):
        return None
    out["eps_last"] = float(v.iloc[-1] * 100 - out["mu"])
    out["fit_end"] = v.index[-1]
    vals = [out[k] for k in ("mu", "omega", "alpha", "beta", "nu", "s2_last", "eps_last")]
    if not np.all(np.isfinite(vals)) or out["omega"] <= 0 or out["nu"] <= 2:
        return None
    return out


def garch_next_var(params: dict, r_hist: pd.Series) -> float:
    """sigma^2 (x100 units) for the day after r_hist's last row, filtering with frozen params."""
    new = _clean(r_hist)
    new = new[new.index > params["fit_end"]].to_numpy() * 100 - params["mu"]
    w, a, b = params["omega"], params["alpha"], params["beta"]
    s2, e = params["s2_last"], params["eps_last"]
    for x in new:
        s2 = w + a * e * e + b * s2
        e = x
    return w + a * e * e + b * s2


def forecast_garch(r_hist, feats_hist, feat_now, alphas, params=None) -> dict:
    if params is None:
        params = fit_garch(r_hist)
        if params is None:
            return forecast_ewma(r_hist, feats_hist, feat_now, alphas)
    w, a, b, nu = params["omega"], params["alpha"], params["beta"], params["nu"]
    s1 = garch_next_var(params, r_hist)
    tot, cur = 0.0, s1
    for _ in range(H):
        tot += cur
        cur = w + (a + b) * cur
    point = np.sqrt(ANN / H * tot) / 100
    # model-own quantiles: simulate 5-day paths with standardized t shocks
    rng = np.random.default_rng(0)
    z = rng.standard_t(nu, size=(GARCH_SIMS, H)) * np.sqrt((nu - 2) / nu)
    s2 = np.full(GARCH_SIMS, s1)
    acc = np.zeros(GARCH_SIMS)
    for k in range(H):
        e = np.sqrt(s2) * z[:, k]
        acc += e * e
        s2 = w + a * e * e + b * s2
    rv = np.sqrt(ANN / H * acc) / 100
    return _bands(point, [np.quantile(rv, al) for al in alphas], alphas)


# ---------------------------------------------------------------- HAR
def har_point(coef: np.ndarray, feat_now: pd.Series) -> float:
    x = pd.Series(feat_now).reindex(HAR_X).to_numpy(dtype=float)
    if not np.all(np.isfinite(x)):
        return np.nan
    return float(max(HAR_FLOOR, coef[0] + x @ coef[1:]))


def fit_har(r_fit: pd.Series | None, feats_hist: pd.DataFrame,
            alphas=ALPHAS) -> dict | None:
    """OLS y ~ 1 + rv1 + rv5 + rv22 on realized rows; None with fewer than 52 usable."""
    if feats_hist is None or "y" not in feats_hist or not set(HAR_X) <= set(feats_hist):
        return None
    d = feats_hist[HAR_X + ["y"]].astype(float)
    d = d[np.isfinite(d.to_numpy()).all(axis=1)]
    if len(d) < HAR_MIN_OBS:
        return None
    X = np.column_stack([np.ones(len(d)), d[HAR_X].to_numpy()])
    coef = np.linalg.lstsq(X, d["y"].to_numpy(), rcond=None)[0]
    hist = feats_hist
    if "point" not in hist:  # standalone use: in-sample fitted points
        hist = hist.assign(point=[har_point(coef, row) for _, row in hist.iterrows()])
    return {"coef": coef, "ratio": ratio_quantiles(hist, alphas)}


def forecast_har(r_hist, feats_hist, feat_now, alphas, params=None) -> dict:
    params = params if params is not None else fit_har(r_hist, feats_hist, alphas)
    p = har_point(params["coef"], feat_now) if params is not None else np.nan
    if not np.isfinite(p):
        return forecast_hv(r_hist, feats_hist, feat_now, alphas)
    return _bands(p, [p * k for k in params["ratio"]], alphas)


# ---------------------------------------------------------------- LightGBM (pooled)
def pooled_matrix(feats: np.ndarray, point_ewma: np.ndarray, code: np.ndarray) -> np.ndarray:
    """Rows of POOLED_COLUMNS: feats (n, 7) in FEATURE_COLUMNS order, log of the EWMA point
    (NaN unless finite and > 0) and the integer symbol code (a categorical feature)."""
    e = np.asarray(point_ewma, dtype=float)
    pos = np.isfinite(e) & (e > 0)
    log_e = np.full(e.shape, np.nan)
    log_e[pos] = np.log(e[pos])
    return np.column_stack([np.asarray(feats, dtype=float).reshape(len(e), -1), log_e,
                            np.asarray(code, dtype=float)])


def _train(X: np.ndarray, log_y: np.ndarray, extra: dict) -> lgb.Booster:
    ds = lgb.Dataset(X, label=log_y, categorical_feature=[SYMBOL_CODE_COL],
                     params={"verbosity": -1})
    return lgb.train({**LGBM_PARAMS, **LGBM_RUNTIME, **extra}, ds)


def fit_lgbm(X: np.ndarray, log_y: np.ndarray) -> lgb.Booster:
    """L2 regression of log y on the pooled matrix."""
    return _train(X, log_y, {"objective": "regression"})


def fit_qlgbm(X: np.ndarray, log_y: np.ndarray) -> tuple[lgb.Booster, ...]:
    """One quantile regressor of log y per QLGBM_QUANTILES."""
    return tuple(_train(X, log_y, {"objective": "quantile", "alpha": q})
                 for q in QLGBM_QUANTILES)


def predict_lgbm(booster: lgb.Booster, X: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """(n, 3) point = exp(prediction), q90/q95 = point x the per-row ratio quantiles
    (ratio: (n, 2)), forced monotone like _bands."""
    point = np.exp(booster.predict(X))
    ratio = np.asarray(ratio, dtype=float).reshape(-1, 2)
    q90 = np.maximum(point * ratio[:, 0], point)
    q95 = np.maximum(point * ratio[:, 1], q90)
    return np.column_stack([point, q90, q95])


def predict_qlgbm(boosters, X: np.ndarray) -> np.ndarray:
    """(n, 3) point, q90, q95: the exponentiated quantile predictions, sorted per row."""
    return np.sort(np.column_stack([np.exp(b.predict(X)) for b in boosters]), axis=1)


FIT = {"hv": fit_hv, "ewma": fit_ewma, "garch": fit_garch, "har": fit_har}
FORECAST = {"hv": forecast_hv, "ewma": forecast_ewma, "garch": forecast_garch,
            "har": forecast_har}
# model -> the model whose values stand in when it cannot fit (fallback=True)
FALLBACK = {"garch": "ewma", "har": "hv", "lgbm": "ewma", "qlgbm": "ewma"}
