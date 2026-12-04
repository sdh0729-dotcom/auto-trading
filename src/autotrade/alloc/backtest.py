"""Weekly rebalanced backtest of anchor weights on daily simple total returns.

Timing. Weights set at an anchor's close are filled at the next trading day's open (the
fill day d). Daily simple total return R_t = exp(r_t) − 1 (r = log total return). On d the
return splits exactly into an overnight part (1 + R_d) · open_d / close_d − 1 (anchor close
→ fill open, dividend included), earned by the OLD drifted weights, and an intraday part
close_d / open_d − 1 earned by the NEW weights; the two multiply to 1 + R_d. Other days:
drifted weights × R_t. Held weights drift with returns between rebalances. Each day uses
rows <= that day only.

Window. Anchors whose fill day falls in [start, end] are used (later anchors with the same
fill day win). The equity series covers trading days from the first such fill day through
`end`; equity is 1.0 just before that first fill (nothing held), so its first value already
includes the entry cost and the fill day's intraday return. `BacktestResult.returns` gives
the daily simple returns with that first day included.

Rebalance at the open of d, per risky symbol i, against the drifted weight wᵢ:
- tradable i: open_d, close_d and R_d finite and the prices > 0. A non-tradable symbol keeps
  its drifted weight (0 if it was closed out), so a symbol is never (re-)entered without a
  valid open.
- no-trade band: if |targetᵢ − wᵢ| < band, keep wᵢ; else move to targetᵢ. Exception: a
  symbol whose target is 0, or that is absent from that anchor's weights (left the universe,
  unusable upper), bypasses the band and is fully sold - otherwise sub-band residuals would
  never be sold, keep earning returns outside σ̂_p and push realized vol over target.
- cash (the `cash` symbol) is the residual 1 − Σ risky; its target in the input is ignored.
  If the band leaves the residual negative, the band is dropped for that rebalance; if it is
  still negative (non-tradable holdings), the tradable risky weights are scaled down so cash
  is 0. Never leveraged.
- cost (fraction of equity) = Σᵢ |Δwᵢ| · one_way_rate(i), over risky symbols and cash.
  Price for the rate: open_d, else the previous close, else commission (+ SEC fee) only.
  Turnover (one-way) = (Σ |Δw| + unallocated before the trade) / 2; "unallocated" is 1
  before the first fill and 0 after, so the first entry counts as turnover 1.

Missing data. A held risky symbol with NaN return on day t (halt, delisting) is closed at its
last close (previous close) at the start of t: its weight moves to cash with no cost charged
(conservative: neither the missing return nor a sell cost is modelled). Cash with NaN return
earns 0 that day. Equity never carries NaN. `BacktestResult.closed_out` counts these
close-outs per day.

Consumers (metrics) must use `BacktestResult.returns`, not `equity.pct_change()`: the latter
drops the first day, which carries the entry cost.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from autotrade.alloc.config import AllocConfig
from autotrade.costs.model import CostModel
from autotrade.types import Panel


@dataclass(frozen=True)
class BacktestResult:
    equity: pd.Series        # daily post-close equity, relative to 1.0 before the first fill
    weights: pd.DataFrame    # daily post-close (drifted) held weights, risky symbols + cash
    turnover: pd.Series      # per fill day, one-way
    costs: pd.Series         # per fill day, fraction of equity
    closed_out: pd.Series    # per day, number of held symbols closed into cash (NaN return)

    @property
    def returns(self) -> pd.Series:
        """Daily simple returns of `equity`; the first is equity[0] − 1 (entry cost
        included). Use this, not equity.pct_change()."""
        if self.equity.empty:
            return self.equity.copy()
        prev = self.equity.shift(1)
        prev.iloc[0] = 1.0
        return self.equity / prev - 1.0


def one_way_rate(cost_model: CostModel, symbol: str, price: float, side: str) -> float:
    """Commission + slippage fraction at `price` (+ SEC fee on sells)."""
    cm = cost_model
    if side == "buy":
        return cm.commission + (cm.buy_fill(symbol, price) - price) / price
    if side == "sell":
        return cm.commission + (price - cm.sell_fill(symbol, price)) / price + cm.sec_fee
    raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")


def _rate(cost_model: CostModel, symbol: str, price: float, side: str) -> float:
    if np.isfinite(price) and price > 0:
        return one_way_rate(cost_model, symbol, float(price), side)
    return cost_model.commission + (cost_model.sec_fee if side == "sell" else 0.0)


def _rebalance(target: np.ndarray, drifted: np.ndarray, tradable: np.ndarray, band: float,
               cash_i: int) -> np.ndarray:
    """New weights (sum 1) from targets, drifted weights and the tradable mask; cash = residual."""
    risky = np.arange(len(drifted)) != cash_i
    tgt = np.where(np.isfinite(target), np.maximum(target, 0.0), 0.0)
    can = risky & tradable

    def residual(new):
        new[cash_i] = 1.0 - float(new[risky].sum())
        return new

    new = drifted.copy()
    exit_ = can & (tgt <= 0) & (drifted != 0)       # target 0 / absent: sell fully, no band
    move = can & ((np.abs(tgt - drifted) >= band) | exit_)
    new[move] = tgt[move]
    new = residual(new)
    if new[cash_i] < -1e-12:                       # band would leverage: drop it
        new = drifted.copy()
        new[can] = tgt[can]
        new = residual(new)
    if new[cash_i] < -1e-12:                       # still over 1: scale the tradable down
        room = max(0.0, 1.0 - float(new[risky & ~can].sum()))
        tot = float(new[can].sum())
        if tot > 0:
            new[can] *= room / tot
        new = residual(new)
    if -1e-12 <= new[cash_i] < 0:
        new[cash_i] = 0.0
    return new


def run_backtest(weights_by_anchor: dict[pd.Timestamp, pd.Series], panel: Panel,
                 r_total: pd.DataFrame, cost_model: CostModel, start, end, *,
                 cash: str = "BIL", band: float = 0.01) -> BacktestResult:
    """See the module docstring. `r_total`: wide daily log total returns; its index is the
    trading calendar. Defaults for `cash` / `band` are the alloc config's (BIL, 0.01)."""
    idx = pd.DatetimeIndex(r_total.index)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    names: list[str] = []
    for w in weights_by_anchor.values():
        names += [s for s in w.index if s != cash and s not in names]
    cols = names + [cash]
    n, ci = len(cols), len(cols) - 1

    fills: dict[int, np.ndarray] = {}
    for a in sorted(pd.Timestamp(k) for k in weights_by_anchor):
        p = int(idx.searchsorted(a, side="right"))
        if p >= len(idx) or not (start <= idx[p] <= end):
            continue
        w = pd.Series(weights_by_anchor[a], dtype=float).reindex(cols)
        fills[p] = w.to_numpy(dtype=float)

    empty_w = pd.DataFrame(columns=cols, dtype=float)
    if not fills:
        e = pd.Series(dtype=float, name="equity")
        return BacktestResult(e, empty_w, pd.Series(dtype=float, name="turnover"),
                              pd.Series(dtype=float, name="costs"),
                              pd.Series(dtype=int, name="closed_out"))

    rr = r_total.reindex(columns=cols).to_numpy(dtype=float)
    with np.errstate(invalid="ignore", over="ignore"):
        R = np.expm1(rr)
    O = panel.open.reindex(index=idx, columns=cols).to_numpy(dtype=float)
    C = panel.close.reindex(index=idx, columns=cols).to_numpy(dtype=float)

    p0 = min(fills)
    p_end = int(idx.searchsorted(end, side="right")) - 1
    w = np.zeros(n)
    unalloc, eq = 1.0, 1.0
    eq_out, w_out, days, closed = [], [], [], []
    t_out, c_out, f_days = [], [], []

    def grow(w, unalloc, eq, ret):
        vals = w * (1.0 + ret)
        tot = unalloc + float(vals.sum())
        if tot <= 0:
            return w, unalloc, 0.0
        return vals / tot, unalloc / tot, eq * tot

    for p in range(p0, p_end + 1):
        Rt = R[p].copy()
        if not np.isfinite(Rt[ci]):
            Rt[ci] = 0.0
        dead = ~np.isfinite(Rt) & (w != 0)
        closed.append(int(dead.sum()))
        if dead.any():                               # closed at last close into cash, no cost
            w[ci] += float(w[dead].sum())
            w[dead] = 0.0
        Rt = np.where(np.isfinite(Rt), Rt, 0.0)
        if p in fills:
            with np.errstate(invalid="ignore", divide="ignore"):
                valid = (np.isfinite(O[p]) & (O[p] > 0) & np.isfinite(C[p]) & (C[p] > 0)
                         & np.isfinite(R[p]))
                on = np.where(valid, (1.0 + Rt) * O[p] / C[p] - 1.0, Rt)
                intra = np.where(valid, C[p] / O[p] - 1.0, 0.0)
            w, unalloc, eq = grow(w, unalloc, eq, on)
            new = _rebalance(fills[p], w, valid, band, ci)
            dw = new - w
            cost = 0.0
            for i in np.flatnonzero(np.abs(dw) > 0):
                price = O[p, i] if valid[i] else (C[p - 1, i] if p > 0 else np.nan)
                side = "buy" if dw[i] > 0 else "sell"
                cost += abs(float(dw[i])) * _rate(cost_model, cols[i], price, side)
            t_out.append((float(np.abs(dw).sum()) + unalloc) / 2.0)
            c_out.append(cost)
            f_days.append(idx[p])
            eq *= 1.0 - cost
            w, unalloc = new, 0.0
            w, unalloc, eq = grow(w, unalloc, eq, intra)
        else:
            w, unalloc, eq = grow(w, unalloc, eq, Rt)
        eq_out.append(eq)
        w_out.append(w.copy())
        days.append(idx[p])

    di = pd.DatetimeIndex(days, name=idx.name)
    fi = pd.DatetimeIndex(f_days, name=idx.name)
    return BacktestResult(
        equity=pd.Series(eq_out, index=di, name="equity", dtype=float),
        weights=pd.DataFrame(np.array(w_out).reshape(len(days), n), index=di, columns=cols),
        turnover=pd.Series(t_out, index=fi, name="turnover", dtype=float),
        costs=pd.Series(c_out, index=fi, name="costs", dtype=float),
        closed_out=pd.Series(closed, index=di, name="closed_out", dtype=int))


def baseline_weights(kind: str, anchors, panel: Panel, cfg: AllocConfig,
                     assets: Sequence[str] | Callable[[pd.Timestamp], Sequence[str]] | None = None
                     ) -> dict[pd.Timestamp, pd.Series]:
    """Baseline anchor weights.
    - "spy":  100% SPY at the first anchor, never rebalanced.
    - "6040": SPY 0.6 / IEF 0.4 at the first anchor of each calendar month.
    - "equal": every anchor, equal weight over the asset set (no cash): `assets` (a list, or
      a callable anchor -> list; default cfg.etfs), restricted to panel symbols with a finite
      close at the anchor. No such symbol -> all cash."""
    anchors = pd.DatetimeIndex(sorted(pd.DatetimeIndex(anchors)))
    if len(anchors) == 0:
        return {}
    cash = cfg.cash
    if kind == "spy":
        return {anchors[0]: pd.Series({cfg.benchmark: 1.0, cash: 0.0})}
    if kind == "6040":
        firsts = pd.Series(anchors, index=anchors).groupby(anchors.to_period("M")).first()
        return {pd.Timestamp(a): pd.Series({cfg.benchmark: 0.6, cfg.bond: 0.4, cash: 0.0})
                for a in firsts}
    if kind == "equal":
        close = panel.close
        out = {}
        for a in anchors:
            names = assets(a) if callable(assets) else (assets if assets is not None
                                                         else cfg.etfs)
            row = close.loc[a] if a in close.index else pd.Series(dtype=float)
            live = [s for s in dict.fromkeys(names)
                    if s != cash and s in row.index and np.isfinite(row[s])]
            if live:
                w = pd.Series(1.0 / len(live), index=live)
                w[cash] = 0.0
            else:
                w = pd.Series({cash: 1.0})
            out[a] = w
        return out
    raise ValueError(f"unknown baseline kind {kind!r} (spy, 6040, equal)")
