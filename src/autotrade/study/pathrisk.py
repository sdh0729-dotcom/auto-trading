"""Path risk of the combined model's account, and the fixed way to compare accounts.
Fixed in docs/superpowers/specs/2026-12-11-path-risk-design.md before any variant was run.

Two views that do not hang on one start day:
  ① start_spread: the same scores with the first entry delayed 0..19 trading days, 20 accounts;
     their annual-return spread and the "averaged account" (the 20 daily returns averaged).
  ② path_free: the daily mean 20-day excess of the n best-scored rows (no slots, no path).
Records go to research/path-risk-log.jsonl only."""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from autotrade import pipeline
from autotrade.flows import evaluate, simulate
from autotrade.study import overlay, seven

CAPITAL = 5_000_000
HORIZON = 20
OFFSETS = 20
NW_LAG = 19
SD_RATIO_MAX = 0.70          # (a) start-spread sd, variant / baseline, both windows
MEAN_LOSS_MIN = -0.02        # (b) annualised averaged-account difference, point estimate
TOO_SMALL_MAX = 0.05         # (c) too_small candidates / filled entries
BASELINE = "S10c3"
REFERENCE = "R"
VARIANTS = ("S15c3", "S20c3", "S10c1", "S10c2", "S15c2", "S20c1")


def account_of(slots: int, cap: int | None, capital: float = CAPITAL) -> simulate.Account:
    """Equal slots of capital / slots won (not compounded), `cap` filled entries a day."""
    return simulate.Account(capital, slots, capital / slots, None, cap)


ACCOUNTS = {REFERENCE: account_of(10, None), BASELINE: account_of(10, 3),
            "S15c3": account_of(15, 3), "S20c3": account_of(20, 3),
            "S10c1": account_of(10, 1), "S10c2": account_of(10, 2),
            "S15c2": account_of(15, 2), "S20c1": account_of(20, 1)}


# ---------------------------------------------------------------- one account
def run_account(scores: pd.Series, panel, costs, start: date, end: date,
                account: simulate.Account) -> tuple[dict, object]:
    """(figures with daily 'returns' on the fixed window, the simulator's result)."""
    result = simulate.run(scores, panel, costs, account, HORIZON, "time", end=end)
    days = seven.window(panel, start, end)
    fig = evaluate._figures(seven.padded(result, account.capital, days), account.capital)
    return fig, result


def usage(result, account: simulate.Account, days: pd.DatetimeIndex) -> dict:
    """Entries, skips by reason, slot fill ratio (spent / slot amount) and mean held slots.
    The simulator's 'too_small' mixes two things: one share costs more than the slot amount
    (too_small_price, the pre-registered feasibility count) and the cash left is below one
    share (too_small_cash: then every later candidate of that day is listed)."""
    fills, skipped = result.fills, result.skipped
    reasons = skipped["reason"].value_counts() if len(skipped) else pd.Series(dtype=int)
    small = skipped[skipped["reason"] == "too_small"] if len(skipped) else skipped
    by_price = int((small["entry_price"].astype(float) > account.max_per_name).sum()) \
        if len(small) else 0
    spent = (fills["qty"].astype(float) * fills["entry_price"].astype(float)
             if len(fills) else pd.Series(dtype=float))
    held = np.zeros(len(days))
    for a, b in zip(fills.get("entry_date", []), fills.get("exit_date", [])):
        i, j = days.searchsorted(pd.Timestamp(a)), days.searchsorted(pd.Timestamp(b))
        held[i:j] += 1
    first_full = next((k for k, h in enumerate(held) if h >= account.slots), None)
    return {"buys": int(len(fills)), "too_small": int(reasons.get("too_small", 0)),
            "too_small_price": by_price,
            "too_small_cash": int(reasons.get("too_small", 0)) - by_price,
            "daily_cap_days": int(reasons.get("daily_cap", 0)),
            "fill_ratio": float((spent / account.max_per_name).mean()) if len(spent) else math.nan,
            "mean_held": float(held.mean()) if len(held) else math.nan,
            "days_to_full": first_full}


# ---------------------------------------------------------------- ① start spread
def spread_stats(values) -> dict:
    a = np.asarray(list(values), dtype=float)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "min": float(a.min()),
            "max": float(a.max()), "sd": float(a.std(ddof=1)) if len(a) > 1 else math.nan,
            "range": float(a.max() - a.min()), "n": int(len(a))}


def start_spread(scores: pd.Series, panel, costs, start: date, end: date,
                 account: simulate.Account, offsets: int = OFFSETS) -> dict:
    """The account run `offsets` times, first entry delayed 0..offsets-1 trading days from
    `start` (the same fixed window each time). 'averaged' = the daily returns averaged over
    the runs: one account that does not hang on one start day."""
    dates = panel.close.index
    days = seven.window(panel, start, end)
    annual, mdd, trades, pf, rets, uses = [], [], [], [], [], []
    for k in range(offsets):
        fig, result = run_account(overlay.offset_scores(scores, dates, start, k), panel, costs,
                                  start, end, account)
        annual.append(fig["annual"])
        mdd.append(fig["mdd"])
        trades.append(fig["n_trades"])
        pf.append(fig["profit_factor"])
        rets.append(fig["returns"].rename(k))
        uses.append(usage(result, account, days))
    averaged = pd.concat(rets, axis=1).mean(axis=1).rename("averaged")
    total = {k: sum(u[k] for u in uses) for k in ("buys", "too_small", "too_small_price",
                                                  "too_small_cash", "daily_cap_days")}
    return {"annual": [float(x) for x in annual], "stats": spread_stats(annual),
            "mdd_mean": float(np.mean(mdd)), "trades_mean": float(np.mean(trades)),
            "offset0": {"annual": float(annual[0]), "mdd": float(mdd[0]),
                        "n_trades": int(trades[0]), "profit_factor": float(pf[0])},
            "averaged": averaged,
            "averaged_annual": evaluate._annual(float((1 + averaged).prod() - 1), len(averaged)),
            **total,
            "too_small_share": total["too_small_price"] / max(total["buys"], 1),
            "fill_ratio": float(np.nanmean([u["fill_ratio"] for u in uses])),
            "mean_held": float(np.mean([u["mean_held"] for u in uses])),
            "days_to_full_offset0": uses[0]["days_to_full"]}


def compare(a: pd.Series, b: pd.Series, lag: int = NW_LAG) -> dict:
    """Daily difference a - b (averaged accounts): NW mean, 95% interval and t, annualised."""
    d = (a - b).dropna()
    s = seven.summary(d, lag)
    return {**s, "annual_diff": s["mean"] * 252, "annual_lo": s["lo"] * 252,
            "annual_hi": s["hi"] * 252}


# ---------------------------------------------------------------- ② path-free
def path_free(scores: pd.Series, fwd: pd.DataFrame, n: int = 10, lag: int = NW_LAG) -> dict:
    """NW summary of the daily mean forward excess of the n best rows (fwd already cut so that
    no forward return ends after the window)."""
    return seven.summary(overlay.pick_excess(scores, fwd, n), lag)


def path_free_diff(a: pd.Series, b: pd.Series, fwd: pd.DataFrame, n: int = 10,
                   lag: int = NW_LAG) -> dict:
    """The same for the daily difference of two rankings' picks (a - b)."""
    d = (overlay.pick_excess(a, fwd, n) - overlay.pick_excess(b, fwd, n)).dropna()
    return seven.summary(d, lag)


def forward_window(panel, mask: pd.DataFrame, end: date, h: int = HORIZON) -> pd.DataFrame:
    """20-day forward excess with the days whose forward return would end after `end` cut."""
    fwd = seven.forward_excess(panel, mask, h)
    last = overlay.ic_last_day(panel.close.index, end, h)
    return fwd.loc[fwd.index <= pd.Timestamp(last)]


# ---------------------------------------------------------------- the decision rule
def sd_ratio(variant: dict, baseline: dict) -> float:
    b = baseline["stats"]["sd"]
    return variant["stats"]["sd"] / b if b and b == b else math.nan


def train_pick(rows: dict[str, dict]) -> str | None:
    """rows: id -> {'sd_ratio', 'annual_diff', 'sd', 'mean'} on the train window. The variant
    with the smallest sd among those with sd_ratio <= SD_RATIO_MAX and annual_diff >=
    MEAN_LOSS_MIN (ties: the larger mean); None when none qualifies."""
    ok = [(r["sd"], -r["mean"], k) for k, r in rows.items()
          if r["sd_ratio"] <= SD_RATIO_MAX and r["annual_diff"] >= MEAN_LOSS_MIN]
    return min(ok)[2] if ok else None


def verdict(train_ratio: float, valid_ratio: float, annual_diff: float, t: float,
            holm_significant: bool, too_small_share: float) -> dict:
    """(a) spread down in both windows, (b) mean not significantly lower (Holm) and the point
    loss within MEAN_LOSS_MIN, (c) too_small within TOO_SMALL_MAX."""
    a = bool(train_ratio <= SD_RATIO_MAX and valid_ratio <= SD_RATIO_MAX)
    b = bool(not (holm_significant and t < 0) and annual_diff >= MEAN_LOSS_MIN)
    c = bool(too_small_share <= TOO_SMALL_MAX)
    return {"a_spread": a, "b_mean": b, "c_feasible": c, "all": a and b and c}


def share_above(last_close: pd.Series, amounts) -> dict:
    """Share of symbols whose last close is above each slot amount (one share unbuyable)."""
    c = last_close.dropna()
    return {str(int(round(a))): float((c > a).mean()) if len(c) else math.nan for a in amounts}


# ---------------------------------------------------------------- the log
def log_path() -> Path:
    return pipeline.research_root() / "path-risk-log.jsonl"


def append(row: dict, path: Path | None = None) -> None:
    """One row of research/path-risk-log.jsonl; a second 'valid' row of an id is refused."""
    overlay.append(row, path or log_path())


def validated(variant: str, path: Path | None = None) -> bool:
    return overlay.validated(variant, path or log_path())


def read_log(path: Path | None = None) -> list[dict]:
    return overlay.read_log(path or log_path())


def family(path: Path | None = None) -> dict:
    """Holm (primary) and BH over every 'valid' row's averaged-account t."""
    tests = {r["variant"]: r["diff"]["t"] for r in read_log(path) if r["stage"] == "valid"}
    return {"hypotheses": len(tests), "tests": overlay.holm_bh(tests) if tests else {}}
