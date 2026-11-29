"""Volatility-target allocator: capped inverse-vol weights scaled to the target vol.

At an anchor, given each risky asset's calibrated annualized vol upper bound σ̂ᵢ and a
correlation matrix:
1. Usable assets: σ̂ᵢ finite and > MIN_UPPER (1e-4). Calibrated uppers are not floored and
   can be <= 0 or NaN; an unusable asset gets weight 0 and its share goes to cash.
2. wᵢ ∝ 1/σ̂ᵢ over the usable assets, normalized to 1, then capped at cfg.asset_cap by water
   filling: the excess of a capped asset is spread over the uncapped ones in proportion to
   their weight, repeated until none exceeds the cap. If every asset is capped
   (n · cap < 1) the remainder stays unallocated (cash).
3. σ̂_p = sqrt(wᵀ Σ w), Σ = diag(σ̂) C diag(σ̂). Missing / NaN correlations are 0 and the
   diagonal is 1. If the quadratic form is not positive (a pairwise matrix that is not PSD),
   the diagonal variance Σ wᵢ² σ̂ᵢ² is used instead.
4. c = min(1, target_vol / σ̂_p); risky weights c · w; cash = 1 − Σ risky. No leverage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from autotrade.alloc.config import AllocConfig

MIN_UPPER = 1e-4
MIN_CORR_ROWS = 60
# ewm_corr reads at most this many spans of history before the anchor. The weight of a row
# that old is (1 - 2/(span+1)) ** (10·span) ≈ e^-20 of the newest row: negligible.
CORR_LOOKBACK_SPANS = 10


def ewm_corr(r: pd.DataFrame, asof, span: int) -> pd.DataFrame:
    """EWMA correlation of the columns of `r` from rows <= asof (no later row is read).

    Per pair, on the rows where both returns are finite, equal to pandas
    ``x.ewm(span=span).corr(y).iloc[-1]`` (adjust=True: weight (1-α)^k on the k-th most
    recent pairwise-available row, α = 2/(span+1)), within the last CORR_LOOKBACK_SPANS·span
    rows. A pair with fewer than MIN_CORR_ROWS (60) pairwise rows, or zero variance, gets 0.
    Diagonal 1."""
    cols = list(r.columns)
    n = len(cols)
    hist = r.loc[r.index <= pd.Timestamp(asof)].iloc[-CORR_LOOKBACK_SPANS * span:]
    x = hist.to_numpy(dtype=float)
    out = np.zeros((n, n))
    if n and len(x):
        m = np.isfinite(x)
        xf = np.where(m, x, 0.0)
        pair = m[:, :, None] & m[:, None, :]                    # T × n × n
        k = np.cumsum(pair[::-1], axis=0)[::-1]                 # pairwise rows from t to end
        w = np.where(pair, (1.0 - 2.0 / (span + 1)) ** np.maximum(k - 1, 0), 0.0)
        sw = w.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mx = np.einsum("tij,ti->ij", w, xf) / sw
            my = np.einsum("tij,tj->ij", w, xf) / sw
            vx = np.einsum("tij,ti,ti->ij", w, xf, xf) / sw - mx * mx
            vy = np.einsum("tij,tj,tj->ij", w, xf, xf) / sw - my * my
            cxy = np.einsum("tij,ti,tj->ij", w, xf, xf) / sw - mx * my
            c = cxy / np.sqrt(vx * vy)
        ok = (pair.sum(axis=0) >= MIN_CORR_ROWS) & (vx > 0) & (vy > 0) & np.isfinite(c)
        out = np.where(ok, np.clip(c, -1.0, 1.0), 0.0)
    np.fill_diagonal(out, 1.0)
    return pd.DataFrame(out, index=cols, columns=cols)


def _cap(w: np.ndarray, cap: float) -> np.ndarray:
    """Water-fill `w` (non-negative, sums to 1) under a per-element cap."""
    w = w.astype(float).copy()
    capped = np.zeros(len(w), dtype=bool)
    for _ in range(len(w)):
        over = (w > cap) & ~capped
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        capped |= over
        free = ~capped
        tot = float(w[free].sum())
        if not free.any() or tot <= 0:
            break
        w[free] += excess * w[free] / tot
    return np.minimum(w, cap)


def target_weights(upper: pd.Series, corr: pd.DataFrame, cfg: AllocConfig) -> pd.Series:
    """Target weights for the risky symbols of `upper` (in order) plus cfg.cash (last).
    Sums to 1; Σ risky <= 1. A cash entry in `upper` is ignored."""
    up = pd.Series(upper, dtype=float).drop(cfg.cash, errors="ignore")
    syms = list(up.index)
    v = up.to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(v) & (v > MIN_UPPER)
    w = np.zeros(len(syms))
    if ok.any():
        s = v[ok]
        names = [sym for sym, keep in zip(syms, ok) if keep]
        inv = 1.0 / s
        base = _cap(inv / inv.sum(), cfg.asset_cap)
        cm = corr.reindex(index=names, columns=names).to_numpy(dtype=float) \
            if len(corr) else np.full((len(names), len(names)), np.nan)
        cm = np.where(np.isfinite(cm), cm, 0.0)
        np.fill_diagonal(cm, 1.0)
        var = float(base @ (s[:, None] * cm * s[None, :]) @ base)
        if not var > 0:
            var = float(np.sum((base * s) ** 2))
        sp = np.sqrt(var)
        c = min(1.0, cfg.target_vol / sp) if sp > 0 else 1.0
        w[ok] = c * base
    out = pd.Series(w, index=pd.Index(syms, dtype=object), dtype=float)
    out[cfg.cash] = 1.0 - float(w.sum())
    return out
