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
from autotrade.bot import score, v5shadow
from autotrade.bot.paths import VERSION, bot_root, scores_dir
from autotrade.config import load_lab
from autotrade.data.store import load_panel
from autotrade.flows import data, features, model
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
    path = records_path()
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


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
    panel, flows = data.load(until=asof.date())
    if len(panel.close.index) < 2 or panel.close.index[-1] != asof:
        raise score.NotReady(f"일봉이 {asof.date()}까지 없어요")
    panel, X, mask = combined.frames(panel, flows, score._statements(), asof.date())
    if asof not in X.index.get_level_values("date"):
        raise score.NotReady("후보가 없어요")
    _, usable = score._check(panel, X, mask, asof)
    add = extra_features(panel, mask, portfolio.load_sectors())
    if not add.index.equals(X.index):
        raise score.NotReady("V6 특징의 행이 결합 모델과 달라요")
    dates = panel.close.index
    start = score.block_start(dates, asof)
    y = features.label(panel, mask, combined.HORIZON)
    scores = model.walk_forward(X.join(add), y, dates, start.date(), asof.date(),
                                combined.HORIZON)
    day = scores.loc[asof]
    ranked = day[day.index.isin(usable)].sort_index().sort_values(ascending=False, kind="stable")
    return [str(s) for s in ranked.head(TOP).index], usable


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
    records_path().parent.mkdir(parents=True, exist_ok=True)
    with records_path().open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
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
    n = len(rows)
    if n < MIN_DAYS:
        return (f"아직 {n}일 쌓임 (기록 {recorded}일 중 20거래일이 지난 날). "
                f"{MIN_DAYS}일 이상 쌓이기 전에는 비교하지 않아요.")
    v6 = pd.Series([r["v5"] for r in rows])        # matured_rows names the variant "v5"
    base = pd.Series([r["base"] for r in rows])
    diff = v6 - base
    _, _, t = seven.newey_west_t(diff, HORIZON - 1)
    return "\n".join([
        f"표본 {n}일 (기록 {recorded}일), {rows[0]['asof']} ~ {rows[-1]['asof']}",
        f"V6 상위 {TOP} 20일 초과수익 평균   {v6.mean() * 100:+.2f}%",
        f"원본 상위 {TOP} 20일 초과수익 평균 {base.mean() * 100:+.2f}%",
        f"차이(V6 - 원본)                   {diff.mean() * 100:+.2f}%p  (뉴이-웨스트 t {t:+.2f})",
        f"겹치는 종목 비율 평균             "
        f"{sum(r['overlap'] for r in rows) / n:.0%}",
        "이웃한 날의 20일 구간은 겹쳐서 사실상 독립 표본은 이보다 적어요."])


def report() -> str:
    records = read_records()
    if not records:
        return "아직 0일 쌓임 (기록이 없어요)"
    panel = load_panel("kr", data.stock_symbols(), load_lab().history_start, date.today())
    mask = combined.universe(panel)
    fwd = seven.forward_excess(panel, mask, HORIZON)
    as_v5 = [{**r, "v5": r["v6"]} for r in records]   # reuse V5's maturity and overlap code
    return summarize(v5shadow.matured_rows(as_v5, panel.close.index, fwd), len(records))
