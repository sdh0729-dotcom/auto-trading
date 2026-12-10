"""The external 'seven-indicator sum' signal, tested as written.
Definitions are fixed in docs/superpowers/specs/2026-12-10-seven-indicator-design.md before any
result. Each indicator is computed from the last 60 daily bars through t (data through t's
close only); EMA and Wilder smoothing restart at the first bar of that window, as a 60-bar
download would. Nothing is written to research/ logs; the runner prints aggregates only."""
from __future__ import annotations

import math
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from autotrade.flows import evaluate, simulate
from autotrade.types import Panel

WINDOW = 60
HORIZON = 20
BULL, BEAR = 2, -2
RSI_N, RSI_LOW, RSI_HIGH = 14, 30.0, 70.0
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
BB_N, BB_K, BB_LOW, BB_HIGH = 20, 2.0, 0.2, 0.8
STOCH_N, STOCH_D, STOCH_LOW, STOCH_HIGH = 14, 3, 20.0, 80.0
VOL_N, VOL_UP, VOL_DOWN = 5, 1.3, 0.7
JITTER = 0.5                         # ties inside one sum broken at random (seeded)
INDICATORS = ("ma5_20", "ma20_60", "rsi", "macd", "bb", "stoch", "vol")
TREND = ("ma5_20", "ma20_60", "macd")
REVERSAL = ("rsi", "bb", "stoch")
NAMES = {"ma5_20": "MA5/MA20", "ma20_60": "MA20/MA60", "rsi": "RSI14", "macd": "MACD 히스토그램",
         "bb": "볼린저 %B", "stoch": "스토캐스틱 %K", "vol": "거래량비 5/5"}


# ---------------------------------------------------------------- one 60-bar window (reference)
def _ema_last(x: np.ndarray, **kw) -> pd.Series:
    return pd.Series(x, dtype=float).ewm(adjust=False, **kw).mean()


def macd_hist_last(close: np.ndarray) -> float:
    """MACD 12/26/9 histogram on the last bar, EMAs started at the window's first close."""
    macd = _ema_last(close, span=MACD_FAST) - _ema_last(close, span=MACD_SLOW)
    signal = macd.ewm(span=MACD_SIGNAL, adjust=False).mean()
    return float((macd - signal).iloc[-1])


def _rsi(gain: float, loss: float) -> float:
    if loss == 0:
        return 50.0 if gain == 0 else 100.0
    return 100.0 - 100.0 / (1.0 + gain / loss)


def window_values(bars: pd.DataFrame) -> dict[str, float]:
    """Raw indicator values of the last row of a 60-row frame (open/high/low/close/volume),
    computed plainly with pandas: the reference the vectorized version is tested against."""
    if len(bars) != WINDOW or bars[["high", "low", "close", "volume"]].isna().any().any():
        raise ValueError("needs exactly 60 complete bars")
    c, h, lo, v = (bars[k].to_numpy(dtype=float) for k in ("close", "high", "low", "volume"))
    d = np.diff(c)
    gain = _ema_last(np.maximum(d, 0), alpha=1 / RSI_N).iloc[-1]
    loss = _ema_last(np.maximum(-d, 0), alpha=1 / RSI_N).iloc[-1]
    ma20 = c[-BB_N:].mean()
    sd = c[-BB_N:].std(ddof=0)
    hh, ll = h[-STOCH_N:].max(), lo[-STOCH_N:].min()
    ks = [(c[i] - lo[i - STOCH_N + 1:i + 1].min())
          / (h[i - STOCH_N + 1:i + 1].max() - lo[i - STOCH_N + 1:i + 1].min()) * 100
          if h[i - STOCH_N + 1:i + 1].max() > lo[i - STOCH_N + 1:i + 1].min() else np.nan
          for i in range(WINDOW - STOCH_D, WINDOW)]
    before = v[-2 * VOL_N:-VOL_N].sum()
    return {"ma5": c[-5:].mean(), "ma20": ma20, "ma60": c.mean(), "rsi": _rsi(gain, loss),
            "macd_hist": macd_hist_last(c),
            "pct_b": (c[-1] - (ma20 - BB_K * sd)) / (2 * BB_K * sd) if sd > 0 else np.nan,
            "k": (c[-1] - ll) / (hh - ll) * 100 if hh > ll else np.nan,
            "d": float(np.mean(ks)),
            "vol_ratio": v[-VOL_N:].sum() / before if before > 0 else np.nan}


# ---------------------------------------------------------------- states (scalars or frames)
def _sign(x):
    return np.sign(x)


def _band(x, low_bull: float, high_bear: float, bull_inclusive: bool, bear_inclusive: bool):
    """+1 below the low line, -1 above the high line, 0 between or unknown value."""
    x = np.asarray(x, dtype=float)
    bull = x <= low_bull if bull_inclusive else x < low_bull
    bear = x >= high_bear if bear_inclusive else x > high_bear
    return np.where(bull, 1.0, np.where(bear, -1.0, 0.0))


def states(v: dict) -> dict:
    """Each indicator's -1/0/+1 from raw values (scalars or equally shaped arrays). A raw value
    that is NaN by construction (flat band, flat range, no earlier volume) is neutral."""
    return {
        "ma5_20": _sign(np.asarray(v["ma5"], float) - np.asarray(v["ma20"], float)),
        "ma20_60": _sign(np.asarray(v["ma20"], float) - np.asarray(v["ma60"], float)),
        "rsi": _band(v["rsi"], RSI_LOW, RSI_HIGH, False, False),
        "macd": _sign(np.asarray(v["macd_hist"], float)),
        "bb": _band(v["pct_b"], BB_LOW, BB_HIGH, True, False),
        "stoch": _band(v["k"], STOCH_LOW, STOCH_HIGH, False, False),
        "vol": np.where(np.asarray(v["vol_ratio"], float) >= VOL_UP, 1.0,
                        np.where(np.asarray(v["vol_ratio"], float) <= VOL_DOWN, -1.0, 0.0)),
    }


def total(s: dict, names=INDICATORS):
    return sum(s[n] for n in names)


def verdict(score: float) -> int:
    return 1 if score >= BULL else (-1 if score <= BEAR else 0)


# ---------------------------------------------------------------- vectorized over a panel
def _kernel(last_of, n: int) -> np.ndarray:
    """Weights w with last_of(x) == w @ x for a linear, zero-offset map of an n-window."""
    return np.array([last_of(np.eye(n)[i]) for i in range(n)])


def _wilder_last(x: np.ndarray) -> float:
    return float(_ema_last(x, alpha=1 / RSI_N).iloc[-1])


MACD_W = _kernel(macd_hist_last, WINDOW)
WILDER_W = _kernel(_wilder_last, WINDOW - 1)   # 59 changes in 60 closes


def _windowed(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(T, N) -> (T, N): w @ the last len(w) rows ending at each row; NaN before or with a gap."""
    n = len(w)
    out = np.full(a.shape, np.nan)
    if a.shape[0] >= n:
        for j in range(0, a.shape[1], 256):            # bounded memory
            out[n - 1:, j:j + 256] = sliding_window_view(a[:, j:j + 256], n, axis=0) @ w
    return out


def raw_frames(panel: Panel) -> dict[str, pd.DataFrame]:
    """Raw values (date x symbol) on every row with 60 complete bars through it, else NaN."""
    c, h, lo, v = panel.close, panel.high, panel.low, panel.volume
    complete = (c.notna() & h.notna() & lo.notna() & v.notna()).astype(float)
    full = complete.rolling(WINDOW, min_periods=WINDOW).sum().eq(WINDOW)
    a = c.to_numpy(dtype=float)
    d = np.vstack([np.full((1, a.shape[1]), np.nan), np.diff(a, axis=0)])
    gain = _windowed(np.where(np.isnan(d), np.nan, np.maximum(d, 0)), WILDER_W)
    loss = _windowed(np.where(np.isnan(d), np.nan, np.maximum(-d, 0)), WILDER_W)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = np.where(loss == 0, np.where(gain == 0, 50.0, 100.0), 100 - 100 / (1 + gain / loss))
    rsi = np.where(np.isnan(gain) | np.isnan(loss), np.nan, rsi)
    like = lambda x: pd.DataFrame(x, index=c.index, columns=c.columns)      # noqa: E731
    ma20 = c.rolling(BB_N).mean()
    sd = c.rolling(BB_N).std(ddof=0)
    lower = ma20 - BB_K * sd
    hh, ll = h.rolling(STOCH_N).max(), lo.rolling(STOCH_N).min()
    k = ((c - ll) / (hh - ll).where(hh > ll)) * 100
    before = v.shift(VOL_N).rolling(VOL_N).sum()
    out = {"ma5": c.rolling(5).mean(), "ma20": ma20, "ma60": c.rolling(WINDOW).mean(),
           "rsi": like(rsi), "macd_hist": like(_windowed(a, MACD_W)),
           "pct_b": (c - lower) / (2 * BB_K * sd).where(sd > 0),
           "k": k, "d": k.rolling(STOCH_D).mean(),
           "vol_ratio": v.rolling(VOL_N).sum() / before.where(before > 0)}
    return {name: f.where(full) for name, f in out.items()}


def signal_frames(panel: Panel) -> dict[str, pd.DataFrame]:
    """{indicator: -1/0/+1, 'sum': -7..+7} (date x symbol); NaN without 60 complete bars."""
    raw = raw_frames(panel)
    known = raw["ma60"].notna()
    st = states({k: f.to_numpy() for k, f in raw.items()})
    out = {name: pd.DataFrame(st[name], index=known.index, columns=known.columns).where(known)
           for name in INDICATORS}
    out["sum"] = total(out)
    return out


# ---------------------------------------------------------------- statistics
def forward_excess(panel: Panel, mask: pd.DataFrame, h: int) -> pd.DataFrame:
    """open(t+1+h)/open(t+1) - 1 less the same day's mean over the universe rows that have it."""
    o = panel.open
    r = (o.shift(-(1 + h)) / o.shift(-1) - 1).where(mask)
    return r.sub(r.mean(axis=1), axis=0)


def daily_ic(score: pd.DataFrame, fwd: pd.DataFrame, min_n: int = 10) -> pd.Series:
    """Spearman rank correlation per day over rows where both are known."""
    joint = score.notna() & fwd.notna()
    a = score.where(joint).rank(axis=1)
    b = fwd.where(joint).rank(axis=1)
    a = a.sub(a.mean(axis=1), axis=0)
    b = b.sub(b.mean(axis=1), axis=0)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    ic = num / den.where(den > 0)
    return ic.where(joint.sum(axis=1) >= min_n).dropna()


def newey_west_t(x, lag: int) -> tuple[float, float, float]:
    """(mean, Newey-West standard error with Bartlett weights, t). NaN with n < 3."""
    a = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(a)
    if n < 3:
        return float("nan"), float("nan"), float("nan")
    e = a - a.mean()
    s = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    se = math.sqrt(s / n) if s > 0 else float("nan")
    return float(a.mean()), se, float(a.mean() / se) if se == se and se > 0 else float("nan")


def summary(x, lag: int) -> dict:
    m, se, t = newey_west_t(x, lag)
    return {"mean": m, "lo": m - 1.96 * se, "hi": m + 1.96 * se, "t": t,
            "n": int(pd.Series(x).notna().sum())}


def spread(score: pd.DataFrame, fwd: pd.DataFrame, top=BULL, bottom=BEAR) -> pd.Series:
    """Daily mean of fwd over score >= top less the mean over score <= bottom."""
    hi = fwd.where(score >= top).mean(axis=1)
    lo = fwd.where(score <= bottom).mean(axis=1)
    return (hi - lo).dropna()


def by_score(score: pd.DataFrame, fwd: pd.DataFrame, lag: int) -> list[dict]:
    """Per sum value: rows, pooled mean, and the daily-mean series' NW mean/t."""
    rows = []
    for s in range(-7, 8):
        cell = fwd.where(score == s)
        n = int(cell.notna().sum().sum())
        if not n:
            continue
        rows.append({"score": s, "rows": n, **summary(cell.mean(axis=1).dropna(), lag)})
    return rows


def holm(tests: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Two-sided normal p of each t, Holm step-down at `alpha`."""
    p = {k: math.erfc(abs(t) / math.sqrt(2)) if t == t else 1.0 for k, t in tests.items()}
    order = sorted(p, key=p.get)
    m, out, alive = len(order), {}, True
    for i, k in enumerate(order):
        alive = alive and p[k] <= alpha / (m - i)
        out[k] = {"t": tests[k], "p": p[k], "holm_pass": alive}
    return out


# ---------------------------------------------------------------- accounts
def entry_scores(total_sum: pd.DataFrame, mask: pd.DataFrame, start: date, end: date,
                 seed: int = 0) -> pd.Series:
    """(date, symbol) -> sum + U[0, JITTER) for bullish universe rows in [start, end]."""
    rows = (total_sum.index >= pd.Timestamp(start)) & (total_sum.index <= pd.Timestamp(end))
    part = total_sum.loc[rows].where(mask.loc[rows] & (total_sum.loc[rows] >= BULL))
    rng = np.random.default_rng(seed)
    part = part + rng.random(part.shape) * JITTER
    out = part.stack().dropna()
    out.index.names = ["date", "symbol"]
    return out


def bearish(total_sum: pd.DataFrame) -> pd.DataFrame:
    return total_sum.le(BEAR).fillna(False)


def window(panel: Panel, start: date, end: date) -> pd.DatetimeIndex:
    """Trading days of an account: the day after the first signal day to `end`."""
    idx = panel.close.index
    return idx[(idx > pd.Timestamp(start)) & (idx <= pd.Timestamp(end))]


def padded(result, capital: float, days: pd.DatetimeIndex) -> SimpleNamespace:
    """The equity on every day of the fixed window: cash before the first entry."""
    equity = result.equity.astype(float).reindex(days).ffill().fillna(capital)
    return SimpleNamespace(equity=equity.rename("equity"), fills=result.fills)


def account(scores: pd.Series, panel: Panel, costs, start: date, end: date,
            sell_signal: pd.DataFrame | None = None) -> tuple[dict, pd.DataFrame]:
    """(figures with daily 'returns', fills) of the 10-slot account, 20-day time exit."""
    result = simulate.run(scores, panel, costs, simulate.SIGNAL, HORIZON, "time", end=end,
                          sell_signal=sell_signal)
    fig = evaluate._figures(padded(result, simulate.SIGNAL.capital, window(panel, start, end)),
                            simulate.SIGNAL.capital)
    return fig, result.fills


def concentration(fills: pd.DataFrame) -> dict:
    """Shares of the net P&L from the best symbol, best 5 symbols and best 3 exit months."""
    if fills.empty:
        return {}
    pnl = fills["net_pnl"].astype(float)
    net = float(pnl.sum())
    by_symbol = pnl.groupby(fills["symbol"]).sum().sort_values(ascending=False)
    month = pd.to_datetime(fills["exit_date"]).dt.to_period("M")
    by_month = pnl.groupby(month).sum().sort_values(ascending=False)
    return {"net": net, "symbols": int(len(by_symbol)),
            "top1_symbol": float(by_symbol.iloc[:1].sum()),
            "top5_symbols": float(by_symbol.iloc[:5].sum()),
            "top3_months": float(by_month.iloc[:3].sum()),
            "exit_reasons": {str(k): int(v) for k, v in
                             fills["exit_reason"].value_counts().items()}}


def yearly(returns: pd.Series) -> dict[int, float]:
    return {int(y): float((1 + r).prod() - 1) for y, r in returns.groupby(returns.index.year)}


def regime(index_close: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """True when KODEX200's close is above its 200-day simple average on that day."""
    c = index_close.reindex(dates).ffill()
    return (c > c.rolling(200, min_periods=200).mean()).reindex(dates)
