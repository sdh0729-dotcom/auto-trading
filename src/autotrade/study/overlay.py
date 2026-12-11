"""Overlays of parts of the seven-indicator signal on the combined model's ranking.
Variants are fixed in docs/superpowers/specs/2026-12-10-seven-overlay-design.md before their
results. Every overlay reads indicator values dated t (data through t's close); the account
buys at t+1's open. Records go to research/seven-overlay-log.jsonl only."""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from autotrade import pipeline
from autotrade.study import seven

TOP_K = 20
LAMBDAS = (0.25, 0.5, 1.0, 2.0)
IC_HORIZON = 20
REVERSAL = ("rsi", "bb", "stoch")


# ---------------------------------------------------------------- lookups
def lookup(frame: pd.DataFrame, index: pd.MultiIndex) -> pd.Series:
    """frame (date x symbol) values at the (date, symbol) rows of `index`; a row whose date or
    symbol is not in the frame is an error, never a silent neighbour."""
    r = frame.index.get_indexer(index.get_level_values("date"))
    c = frame.columns.get_indexer(index.get_level_values("symbol"))
    if (r < 0).any() or (c < 0).any():
        raise ValueError("score rows missing from the indicator frame")
    return pd.Series(frame.to_numpy(dtype=float)[r, c], index=index)


def centred_rank(frame: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """Per-day percentile rank over the universe rows, minus 0.5 (-0.5..+0.5); NaN elsewhere."""
    m = mask.reindex(index=frame.index, columns=frame.columns, fill_value=False).astype(bool)
    return frame.where(m).rank(axis=1, pct=True) - 0.5


# ---------------------------------------------------------------- bonus frames
def reversal_states(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """RSI / Bollinger / stochastic states (+1 oversold, -1 overbought, 0), NaN without 60 bars."""
    known = raw["ma60"].notna()
    st = seven.states({k: f.to_numpy() for k, f in raw.items()})
    return {k: pd.DataFrame(st[k], index=known.index, columns=known.columns).where(known)
            for k in REVERSAL}


def reversal_values(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Continuous values signed so that larger = more oversold."""
    return {"rsi": -raw["rsi"], "bb": -raw["pct_b"], "stoch": -raw["k"]}


def ma_reversed(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Moving-average gaps with the sign flipped: larger = further below / falling (V2)."""
    return {"ma5_20": -(raw["ma5"] / raw["ma20"] - 1), "ma20_60": -(raw["ma20"] / raw["ma60"] - 1)}


def weighted(parts: dict[str, pd.DataFrame], weights: dict[str, float]) -> pd.DataFrame:
    """Sum of w_i * part_i; a NaN part counts 0 where any part is known, else NaN."""
    known = None
    out = None
    for k, w in weights.items():
        f = parts[k]
        known = f.notna() if known is None else known | f.notna()
        term = f.fillna(0.0) * w
        out = term if out is None else out + term
    return out.where(known)


def ic_weights(ics: dict[str, float]) -> dict[str, float] | None:
    """max(IC, 0) normalised; None when no IC is positive (the variant drops out)."""
    pos = {k: max(v, 0.0) if v == v else 0.0 for k, v in ics.items()}
    total = sum(pos.values())
    return None if total <= 0 else {k: v / total for k, v in pos.items()}


def train_ics(parts: dict[str, pd.DataFrame], fwd: pd.DataFrame, mask: pd.DataFrame,
              start: date, last: date) -> dict[str, float]:
    """Mean daily Spearman IC of each part against `fwd` on universe rows in [start, last]."""
    rows = (fwd.index >= pd.Timestamp(start)) & (fwd.index <= pd.Timestamp(last))
    m = mask.reindex(index=fwd.index, columns=fwd.columns, fill_value=False).loc[rows]
    out = {}
    for k, f in parts.items():
        score = f.reindex(index=fwd.index, columns=fwd.columns).loc[rows].where(m)
        out[k] = float(seven.daily_ic(score, fwd.loc[rows].where(m)).mean())
    return out


def ic_last_day(dates: pd.DatetimeIndex, end: date, horizon: int = IC_HORIZON) -> date:
    """Last day whose t+1+h open is still on or before `end`."""
    inside = dates[dates <= pd.Timestamp(end)]
    return inside[-(horizon + 2)].date()


# ---------------------------------------------------------------- phase 2 inputs
SEVEN_FEATURES = ("s7_rsi", "s7_pct_b", "s7_k", "s7_macd", "s7_ma5_20", "s7_ma20_60", "s7_vol")
SHORT_FEATURES = ("ret_1", "ret_3")
RSWEAK_FEATURES = ("rs_dn20", "rs_up20")
RS_WINDOW = 20


def extra_features(panel, mask: pd.DataFrame, kind: str) -> pd.DataFrame:
    """(date, symbol) rows of `mask` with the V3 ('seven') or V5 ('short') columns; values
    dated t read bars through t only."""
    from autotrade.flows import features
    if kind == "seven":
        raw = seven.raw_frames(panel)
        wide = {"s7_rsi": raw["rsi"], "s7_pct_b": raw["pct_b"], "s7_k": raw["k"],
                "s7_macd": raw["macd_hist"] / panel.close,
                "s7_ma5_20": raw["ma5"] / raw["ma20"] - 1,
                "s7_ma20_60": raw["ma20"] / raw["ma60"] - 1, "s7_vol": raw["vol_ratio"]}
    elif kind == "short":
        c = panel.close
        wide = {"ret_1": c / c.shift(1) - 1, "ret_3": c / c.shift(3) - 1}
    elif kind == "rsweak":
        wide = rsweak_frames(panel, mask)
    else:
        raise KeyError(kind)
    return features._stack(wide, mask)


def rsweak_frames(panel, mask: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """V8 (docs/superpowers/specs/2026-12-11-relative-strength-design.md): a stock's daily return
    less the market's (the mean over that day's `mask` rows), summed over the last RS_WINDOW
    days separately for market-down and market-up days, divided by RS_WINDOW. A day missing a
    bar leaves the window missing. Values dated t read bars through t only."""
    r = panel.close.pct_change(fill_method=None)
    inside = mask.reindex(index=r.index, columns=r.columns, fill_value=False)
    market = r.where(inside).mean(axis=1)
    excess = r.sub(market, axis=0)
    down = (market < 0).astype(float)
    parts = {"rs_dn20": excess.mul(down, axis=0), "rs_up20": excess.mul(1.0 - down, axis=0)}
    return {name: part.rolling(RS_WINDOW).sum() / RS_WINDOW for name, part in parts.items()}


def surge(close: pd.DataFrame, mask: pd.DataFrame, q: float) -> pd.DataFrame:
    """True where the 5-day return (close t / close t-5) is in the day's top `q` share of the
    universe rows."""
    r = close / close.shift(5) - 1
    m = mask.reindex(index=r.index, columns=r.columns, fill_value=False).astype(bool)
    pct = r.where(m).rank(axis=1, pct=True)
    return (pct > 1 - q).fillna(False)


# ---------------------------------------------------------------- variants on a score series
def top_k(scores: pd.Series, k: int = TOP_K) -> pd.Series:
    """The k best rows of each day (ties: symbol order, as simulate.run)."""
    df = scores.dropna().rename("s").reset_index()
    df = df.sort_values(["date", "s", "symbol"], ascending=[True, False, True])
    df = df.groupby("date", sort=False).head(k)
    return df.set_index(["date", "symbol"])["s"].sort_index()


def rerank(scores: pd.Series, bonus: pd.Series, lam: float, k: int = TOP_K) -> pd.Series:
    """Top-k rows only; key = the row's rank percentile among the day's k (1/k..1) + lam*bonus
    (a missing bonus counts 0)."""
    top = top_k(scores, k)
    pct = top.groupby(level="date").rank(pct=True)
    b = bonus.reindex(top.index).fillna(0.0)
    return (pct + lam * b).rename("score")


def blend(scores: pd.Series, bonus: pd.Series, lam: float) -> pd.Series:
    """Every row kept; key = the row's daily rank percentile among all scored rows + lam*bonus
    (a missing bonus counts 0)."""
    s = scores.dropna()
    pct = s.groupby(level="date").rank(pct=True)
    return (pct + lam * bonus.reindex(s.index).fillna(0.0)).rename("score")


def random_blend(scores: pd.Series, lam: float, seed: int) -> pd.Series:
    """Null for blending: the same lambda on a uniform(-0.5, 0.5) bonus."""
    s = scores.dropna()
    rng = np.random.default_rng(seed)
    return blend(s, pd.Series(rng.random(len(s)) - 0.5, index=s.index), lam)


def drop(scores: pd.Series, flag: pd.Series) -> pd.Series:
    """Rows of `scores` whose flag is not True; the order of the rest is unchanged."""
    f = flag.reindex(scores.index).fillna(False).astype(bool)
    return scores[~f.to_numpy()]


def random_rerank(scores: pd.Series, seed: int, k: int = TOP_K) -> pd.Series:
    """Null for re-ranking: the same top-k rows in a random order."""
    top = top_k(scores, k)
    rng = np.random.default_rng(seed)
    return pd.Series(rng.random(len(top)), index=top.index, name="score")


def random_drop(scores: pd.Series, share: float, seed: int) -> pd.Series:
    """Null for filtering: drop the same share of rows at random."""
    rng = np.random.default_rng(seed)
    return scores[rng.random(len(scores)) >= share]


# ---------------------------------------------------------------- path-free views
def pick_excess(scores: pd.Series, fwd: pd.DataFrame, n: int = 10) -> pd.Series:
    """Daily mean of `fwd` (date x symbol) over the n best-scored rows of each day: what the
    ranking picks, without the account's slots and holding path. Days without any known fwd
    among the picks are left out."""
    top = top_k(scores, n)
    top = top[top.index.get_level_values("date").isin(fwd.index)]   # days fwd covers
    vals = lookup(fwd, top.index)
    return vals.groupby(level="date").mean().dropna()


def offset_scores(scores: pd.Series, dates: pd.DatetimeIndex, start, k: int) -> pd.Series:
    """Scores from the k-th trading day on or after `start` (a later first entry)."""
    inside = dates[dates >= pd.Timestamp(start)]
    day = scores.index.get_level_values("date")
    return scores[day >= inside[k]]


# ---------------------------------------------------------------- statistics
def diff_stats(a: pd.Series, b: pd.Series, nw_lag: int = 10) -> dict:
    """Daily return difference a - b: mean, t, 95% interval (annualised x252), NW t."""
    d = (a - b).dropna()
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 and sd > 0 else float("nan")
    t = mean / se if se == se and se > 0 else float("nan")
    _, _, nw = seven.newey_west_t(d, nw_lag)
    return {"n": n, "mean_daily": mean, "annual_diff": mean * 252, "t": t,
            "lo": (mean - 1.96 * se) * 252, "hi": (mean + 1.96 * se) * 252, "nw_t": nw}


def holm_bh(tests: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Two-sided normal p of each t; Holm step-down and Benjamini-Hochberg at `alpha`."""
    out = seven.holm(tests, alpha)
    order = sorted(out, key=lambda k: out[k]["p"])
    m = len(order)
    passed = 0
    for i, k in enumerate(order, start=1):
        if out[k]["p"] <= alpha * i / m:
            passed = i
    for i, k in enumerate(order, start=1):
        out[k]["bh_pass"] = i <= passed
        out[k]["holm_p"] = min(1.0, max(out[j]["p"] * (m - order.index(j))
                                        for j in order[:i]))
    return out


def rank_in(value: float, values: list[float]) -> int:
    """How many of `values` are below `value` (0..len)."""
    return int(sum(v < value for v in values))


# ---------------------------------------------------------------- the log
def log_path() -> Path:
    return pipeline.research_root() / "seven-overlay-log.jsonl"


def read_log(path: Path | None = None) -> list[dict]:
    path = path or log_path()
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def validated(variant: str, path: Path | None = None) -> bool:
    return any(r["variant"] == variant and r["stage"] == "valid" for r in read_log(path))


def append(row: dict, path: Path | None = None) -> None:
    """Append one row; a second 'valid' row of one variant is refused."""
    path = path or log_path()
    if row["stage"] == "valid" and validated(row["variant"], path):
        raise pipeline.LabError(f"{row['variant']} was already validated once")
    row = {"ts": datetime.now(timezone.utc).isoformat(), **row}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=float) + "\n")
