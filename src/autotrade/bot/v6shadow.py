"""Forward record of the V6 variant (docs/superpowers/specs/2026-12-21-v6-shadow-design.md).

V6 is the combined model refit with seven extra columns: four of market state and three of
sector momentum. Each night, after `lab bot score`, the top 10 of V6 and the top 10 of the stored
original score are recorded, nothing else. No order, account or AI input reads this file, and
`bot.score` does not know it exists. `report` compares the two tops by their 20-day excess
return once 20 trading days have passed, and says nothing before enough days are in."""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

from autotrade.app import portfolio
from autotrade.bot import score, shadow_common, v5shadow
from autotrade.bot.paths import VERSION, bot_root, scores_dir
from autotrade.config import load_lab
from autotrade.data.store import load_panel
from autotrade.flows import data, features
from autotrade.study import combined, seven

TOP = v5shadow.TOP
HORIZON = v5shadow.HORIZON
MIN_DAYS = v5shadow.MIN_DAYS
FEATURES = ("mkt_ret_20", "mkt_breadth_200", "mkt_vol_20", "beta_60",
            "sec_ret_20", "sec_ret_60", "rel_sec_20")
MIN_PEERS = 5                         # same-sector eligible peers (self left out) for a value
DAY_CLIP = 0.3                        # a daily return is cut to +-30% before the market mean
SECTOR_CLIP = (-0.5, 1.0)             # a 20/60-day return is cut to this before sector means


def v6_dir():
    return bot_root() / "v6shadow"


def records_path():
    return v6_dir() / "records.jsonl"


def read_records() -> list[dict]:
    return shadow_common.read_records(records_path())


# ---------------------------------------------------------------- features
def _broadcast(series: pd.Series, like: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(np.repeat(series.to_numpy(float)[:, None], like.shape[1], axis=1),
                        index=like.index, columns=like.columns)


def market_frames(close: pd.DataFrame, elig: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Market state from the eligible stocks' own bars; a value dated t reads bars through t."""
    e = elig.reindex(index=close.index, columns=close.columns, fill_value=False).astype(bool)
    r = close.pct_change(fill_method=None).clip(-DAY_CLIP, DAY_CLIP)
    m = r.where(e).mean(axis=1)
    ret20 = np.expm1(np.log1p(m).rolling(20, min_periods=16).sum())
    sma = close.rolling(200, min_periods=160).mean()
    known = e & sma.notna() & close.notna()
    above = ((close > sma) & known).sum(axis=1)
    breadth = above / known.sum(axis=1).replace(0, np.nan)
    vol = m.rolling(20, min_periods=16).std()
    cov = (r.mul(m, axis=0).rolling(60, min_periods=48).mean()
           - r.rolling(60, min_periods=48).mean().mul(m.rolling(60, min_periods=48).mean(), axis=0))
    beta = cov.div(m.rolling(60, min_periods=48).var(ddof=0).replace(0, np.nan), axis=0)
    return {"mkt_ret_20": _broadcast(ret20, close), "mkt_breadth_200": _broadcast(breadth, close),
            "mkt_vol_20": _broadcast(vol, close), "beta_60": beta}


def _leave_one_out(ret: pd.DataFrame, elig: pd.DataFrame,
                   labels: pd.Series) -> pd.DataFrame:
    """Mean of each stock's same-sector eligible peers (itself left out), NaN below MIN_PEERS."""
    e = elig.reindex(index=ret.index, columns=ret.columns, fill_value=False).astype(bool)
    vals = ret.where(e).to_numpy(float)
    out = np.full(vals.shape, np.nan)
    codes = labels.reindex(ret.columns)
    for name in codes.dropna().unique():
        idx = np.flatnonzero((codes == name).to_numpy())
        block = vals[:, idx]
        ok = ~np.isnan(block)
        zeroed = np.where(ok, block, 0.0)
        peers = ok.sum(axis=1, keepdims=True) - ok
        total = zeroed.sum(axis=1, keepdims=True) - zeroed
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(peers >= MIN_PEERS, total / np.maximum(peers, 1), np.nan)
        out[:, idx] = mean
    return pd.DataFrame(out, index=ret.index, columns=ret.columns)


def sector_frames(close: pd.DataFrame, elig: pd.DataFrame,
                  sectors: dict[str, str]) -> dict[str, pd.DataFrame]:
    labels = pd.Series(sectors, dtype=object)
    lo, hi = SECTOR_CLIP
    r20 = (close / close.shift(20) - 1).clip(lo, hi)
    r60 = (close / close.shift(60) - 1).clip(lo, hi)
    s20 = _leave_one_out(r20, elig, labels)
    return {"sec_ret_20": s20, "sec_ret_60": _leave_one_out(r60, elig, labels),
            "rel_sec_20": r20 - s20}


def extra_features(panel, mask: pd.DataFrame, sectors: dict[str, str]) -> pd.DataFrame:
    """(date, symbol) rows of `mask` with the FEATURES columns; values dated t read bars
    through t only."""
    elig = data.eligible(panel)
    wide = {**market_frames(panel.close, elig), **sector_frames(panel.close, elig, sectors)}
    return features._stack({name: wide[name] for name in FEATURES}, mask)


# ---------------------------------------------------------------- record
def _sectors_updated() -> str:
    try:
        return str(json.loads(portfolio.sectors_path().read_text("utf-8")).get("updated", ""))
    except (OSError, ValueError):
        return ""


def _v6_ranking(asof: pd.Timestamp) -> tuple[list[str], pd.Index]:
    """(V6's top symbols of `asof`, the symbols the original score may rank). Same inputs, same
    training block, same rows and tie order as `score._compute`; only seven columns are added."""
    return shadow_common.ranking(
        asof, lambda panel, mask: extra_features(panel, mask, portfolio.load_sectors()), "V6", TOP)


def record(asof: date | None = None, *, backfilled: bool = False) -> dict:
    """Record the day of the latest stored score (or `asof`'s) once. A day already recorded is
    skipped without computing and never overwritten. Returns {"status", "asof"}."""
    stored = v5shadow._stored(asof)
    day = stored["asof"]
    if any(r["asof"] == day for r in read_records()):
        return {"status": "skipped", "asof": day}
    base = [r["symbol"] for r in stored["top"][:TOP]]
    top, usable = _v6_ranking(pd.Timestamp(day))
    if not set(base) <= set(map(str, usable)):
        raise score.NotReady("저장된 점수와 입력이 달라요: 기록하지 않았어요")
    row = {"asof": day, "version": VERSION, "features": list(FEATURES),
           "sectors_updated": _sectors_updated(),
           "v6": [{"rank": i + 1, "symbol": s} for i, s in enumerate(top)],
           "base": [{"rank": i + 1, "symbol": s} for i, s in enumerate(base)]}
    if backfilled:
        row["backfilled"] = True
    shadow_common.append_record(records_path(), row)
    return {"status": "recorded", "asof": day}


def backfill() -> list[dict]:
    """Record every stored score day not yet recorded, oldest first (marked `backfilled`)."""
    out = []
    for path in sorted(scores_dir().glob("*.json")) if scores_dir().exists() else []:
        day = date.fromisoformat(path.stem)
        try:
            out.append(record(day, backfilled=True))
        except score.NotReady as e:
            out.append({"status": f"건너뜀: {e}", "asof": path.stem})
    return out


# ---------------------------------------------------------------- report
def summarize(rows: list[dict], recorded: int) -> str:
    return shadow_common.summarize(rows, recorded, name="V6", top=TOP, min_days=MIN_DAYS,
                                   horizon=HORIZON)


def report() -> str:
    records = read_records()
    if not records:
        return "아직 0일 쌓임 (기록이 없어요)"
    panel = load_panel("kr", data.stock_symbols(), load_lab().history_start, date.today())
    mask = combined.universe(panel)
    fwd = seven.forward_excess(panel, mask, HORIZON)
    as_v5 = [{**r, "v5": r["v6"]} for r in records]   # reuse V5's maturity and overlap code
    return summarize(v5shadow.matured_rows(as_v5, panel.close.index, fwd), len(records))
