"""Four short-term candidates on Korean data: last-30-minute index ETF trade, ETF overnight
holding, short-term reversal of large liquid stocks, and a simple post-earnings drift.
Definitions, periods and baselines are fixed in
docs/superpowers/specs/2026-12-10-short-term-candidates-design.md (committed before any return
was computed). Nothing here reads a day inside a sealed period: every load passes `guard`."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from autotrade.costs.model import CostModel

# ---------------------------------------------------------------- periods and seal guard
SEALED_START = {"daytrade": date(2026, 2, 4), "swing": date(2024, 9, 6)}
PERIODS = {
    "daytrade": {"train": (date(2022, 11, 23), date(2025, 4, 16)),
                 "valid": (date(2025, 4, 17), date(2026, 2, 3))},
    "swing": {"train": (date(2016, 1, 4), date(2022, 7, 7)),
              "valid": (date(2022, 7, 8), date(2024, 9, 5))},
}
TRADING_DAYS = 252


def guard(end: date, pocket: str) -> None:
    """Refuse an end date inside (or after the start of) the pocket's sealed period."""
    if pd.Timestamp(end) >= pd.Timestamp(SEALED_START[pocket]):
        raise ValueError(f"{end} reaches the sealed {pocket} period ({SEALED_START[pocket]}~)")


# ---------------------------------------------------------------- costs
def _ticks(costs: CostModel, symbols, prices: np.ndarray) -> np.ndarray:
    m = costs.market
    out = np.empty(len(prices))
    products = np.array([costs.product_of(s) for s in symbols])
    for product in set(products):
        sel = products == product
        bounds = np.array([u for u, _ in m.tick_table[product]])
        ticks = np.array([t for _, t in m.tick_table[product]])
        out[sel] = ticks[np.searchsorted(bounds, prices[sel], side="right")]
    return out * (m.slippage_ticks or 0)


def net_returns(costs: CostModel, symbols, entry: np.ndarray, exit_: np.ndarray) -> np.ndarray:
    """Vectorised `CostModel.net_returns`: buy one slippage above, sell one below, commission
    both ways, sell tax (stock 0.20%, ETF 0) and SEC fee (0 in KR) on the sale."""
    symbols = list(symbols)
    entry, exit_ = np.asarray(entry, float), np.asarray(exit_, float)
    if not len(entry):
        return np.zeros(0)
    if costs.market.slippage_ticks is None:
        raise ValueError("vectorised costs need a tick slippage model")
    buy = entry + _ticks(costs, symbols, entry)
    sell = exit_ - _ticks(costs, symbols, exit_)
    tax = np.array([costs.market.sell_tax_rate[costs.product_of(s)] for s in symbols])
    c = costs.commission
    return sell * (1 - c - tax - costs.sec_fee) / (buy * (1 + c)) - 1


# ---------------------------------------------------------------- metrics
def annualized(growth: float, n_days: int) -> float:
    if n_days <= 0 or growth <= 0:
        return -1.0 if growth <= 0 else 0.0
    return growth ** (TRADING_DAYS / n_days) - 1


def max_drawdown(equity: np.ndarray) -> float:
    if not len(equity):
        return 0.0
    path = np.r_[1.0, equity]
    return float(np.max(1 - path / np.maximum.accumulate(path)))


def summarize(net: np.ndarray, n_days: int) -> dict:
    """Trades taken one after another with all the money: compounded."""
    net = np.asarray(net, float)
    n = len(net)
    if n == 0:
        return {"trades": 0, "mean": 0.0, "t": 0.0, "win_rate": 0.0, "profit_factor": 0.0,
                "total": 0.0, "annual": 0.0, "mdd": 0.0}
    equity = np.cumprod(1 + net)
    gains, losses = net[net > 0].sum(), -net[net < 0].sum()
    sd = net.std(ddof=1) if n > 1 else 0.0
    return {"trades": n, "mean": float(net.mean()),
            "t": float(net.mean() / (sd / np.sqrt(n))) if sd > 0 else 0.0,
            "win_rate": float((net > 0).mean()),
            "profit_factor": float(gains / losses) if losses > 0 else float("inf"),
            "total": float(equity[-1] - 1), "annual": annualized(float(equity[-1]), n_days),
            "mdd": max_drawdown(equity)}


def hold_annual(close: pd.Series, start: date, end: date) -> tuple[float, int]:
    """Buy-and-hold annualised return over the period's trading days, and that day count."""
    c = close.loc[pd.Timestamp(start):pd.Timestamp(end)].dropna()
    return annualized(float(c.iloc[-1] / c.iloc[0]), len(c) - 1), len(c) - 1


# ---------------------------------------------------------------- candidate 1: last 30 minutes
SIGNAL_LEAD = pd.Timedelta(minutes=30)
ADJUST_TOL = 1e-4


def close30_days(minutes: pd.DataFrame, sessions: pd.DataFrame,
                 daily_close: pd.Series) -> pd.DataFrame:
    """Per session day: signal = close of the bar ending 30 min before the closing auction /
    previous session's last close - 1; entry = open of the next bar; exit = close of the bar
    ending at the auction start (last continuous price). Days missing any of those bars, or
    whose daily/minute close ratio moved from the day before (price adjustment), are left out."""
    bars = minutes.sort_index()
    rows = {}
    prev_day, prev_close, prev_ratio = None, np.nan, np.nan
    for day, s in sessions.sort_index().iterrows():
        last = bars["close"].get(s["close"], np.nan)
        dc = daily_close.get(day, np.nan)
        ratio = dc / last if np.isfinite(last) and np.isfinite(dc) and last > 0 else np.nan
        sig_ts = s["auction"] - SIGNAL_LEAD
        sig = bars["close"].get(sig_ts, np.nan)
        entry = bars["open"].get(sig_ts + pd.Timedelta(minutes=1), np.nan)
        exit_ = bars["close"].get(s["auction"], np.nan)
        if (prev_day is not None and np.isfinite([prev_close, sig, entry, exit_]).all()
                and np.isfinite(ratio) and np.isfinite(prev_ratio)
                and abs(ratio / prev_ratio - 1) <= ADJUST_TOL):
            rows[day] = {"signal": sig / prev_close - 1, "entry": entry, "exit": exit_}
        prev_day, prev_close, prev_ratio = day, last, ratio
    out = pd.DataFrame.from_dict(rows, orient="index", columns=["signal", "entry", "exit"])
    out.index = pd.DatetimeIndex(out.index, name="day")
    return out


def close30_take(days: pd.DataFrame, direction: str) -> pd.Series:
    if direction == "momentum":
        return days["signal"] > 0
    if direction == "reversal":
        return days["signal"] < 0
    raise ValueError(direction)


# ---------------------------------------------------------------- candidate 2: overnight
def overnight_legs(bars: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Buy at day t's close, sell at day t+1's open; t and t+1 both in [start, end]."""
    b = bars.loc[pd.Timestamp(start):pd.Timestamp(end), ["open", "close"]].dropna()
    return pd.DataFrame({"entry": b["close"].to_numpy()[:-1], "exit": b["open"].to_numpy()[1:]},
                        index=b.index[:-1])


def intraday_legs(bars: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    b = bars.loc[pd.Timestamp(start):pd.Timestamp(end), ["open", "close"]].dropna()
    return pd.DataFrame({"entry": b["open"].to_numpy(), "exit": b["close"].to_numpy()},
                        index=b.index)


# ---------------------------------------------------------------- candidates 3 / 4 helpers
def exit_price(open_: np.ndarray, close: np.ndarray, col: int, row: int) -> float:
    """Open on `row`, else the next available open, else the last available close."""
    after = open_[row:, col]
    ok = np.flatnonzero(np.isfinite(after))
    if len(ok):
        return float(after[ok[0]])
    closes = close[:, col]
    ok = np.flatnonzero(np.isfinite(closes))
    return float(closes[ok[-1]]) if len(ok) else float("nan")


def reversal_picks(close: pd.DataFrame, volume: pd.DataFrame, ok: pd.Series, row: int,
                   lookback: int, top: int, n: int, min_price: float = 1000.0,
                   value_days: int = 20) -> list[str]:
    """The n lowest `lookback`-day returns among the `top` most traded (20-day mean value)
    eligible stocks on `row`; only data through `row` is read."""
    universe = eligible_universe(close, volume, ok, row, top, min_price, value_days, lookback)
    if not universe:
        return []
    ret = close.iloc[row][universe] / close.iloc[row - lookback][universe] - 1
    return list(ret.sort_values(kind="mergesort").index[:n])


def eligible_universe(close: pd.DataFrame, volume: pd.DataFrame, ok: pd.Series, row: int,
                      top: int, min_price: float = 1000.0, value_days: int = 20,
                      lookback: int = 0) -> list[str]:
    if row < max(value_days - 1, lookback):
        return []
    c = close.iloc[row]
    value = (close.iloc[row - value_days + 1:row + 1] * volume.iloc[row - value_days + 1:row + 1])
    mean = value.mean(skipna=False)
    good = ok.reindex(close.columns).fillna(False).astype(bool) & (c >= min_price) \
        & (volume.iloc[row] > 0) & mean.notna()
    if lookback:
        good &= close.iloc[row - lookback].notna()
    return list(mean[good].sort_values(ascending=False, kind="mergesort").index[:top])


def surprise_threshold(q: pd.DataFrame, min_rows: int = 200, window_days: int = 365,
                       pct: float = 0.9) -> np.ndarray:
    """For every row: the `pct` quantile of the surprises filed in the `window_days` before
    its filing day (same-day filings excluded); NaN with fewer than `min_rows` of them."""
    filed = pd.DatetimeIndex(q["filed_date"]).values.astype("datetime64[D]")
    s = q["surprise"].to_numpy(float)
    order = np.argsort(filed, kind="mergesort")
    fs, ss = filed[order], s[order]
    out = np.full(len(q), np.nan)
    cache: dict = {}
    for i, d in enumerate(filed):
        if d not in cache:
            lo = np.searchsorted(fs, d - np.timedelta64(window_days, "D"), "left")
            hi = np.searchsorted(fs, d, "left")
            window = ss[lo:hi]
            window = window[np.isfinite(window)]
            cache[d] = np.quantile(window, pct) if len(window) >= min_rows else np.nan
        out[i] = cache[d]
    return out


def slot_account(entries: np.ndarray, exits: np.ndarray, rets: np.ndarray,
                 slots: int = 10) -> tuple[float, np.ndarray]:
    """Trades in the given order go to the first slot free on their entry row (its last exit
    row <= entry row); none free -> skipped. Each slot starts with 1/slots and compounds.
    Returns (total return, which trades were taken)."""
    free_at = np.full(slots, -1)
    equity = np.full(slots, 1.0 / slots)
    used = np.zeros(len(entries), dtype=bool)
    for i, (e, x, r) in enumerate(zip(entries, exits, rets)):
        open_slots = np.flatnonzero(free_at <= e)
        if not len(open_slots):
            continue
        k = open_slots[0]
        equity[k] *= 1 + r
        free_at[k] = x
        used[i] = True
    return float(equity.sum() - 1), used


def slot_equity_path(entries, exits, rets, slots: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Realised account value after each taken trade's exit, in exit order (for drawdown)."""
    free_at = np.full(slots, -1)
    equity = np.full(slots, 1.0 / slots)
    events = []
    for e, x, r in zip(entries, exits, rets):
        open_slots = np.flatnonzero(free_at <= e)
        if not len(open_slots):
            continue
        k = open_slots[0]
        free_at[k] = x
        events.append((x, k, r))
    events.sort(key=lambda t: t[0])
    path = []
    for x, k, r in events:
        equity[k] *= 1 + r
        path.append(equity.sum())
    return np.array(path), np.array([x for x, _, _ in events])
