"""Forward record of the V5 variant (research/seven-overlay-report-kr.md, next candidate 2).

V5 is the combined model refit with two extra features (`ret_1`, `ret_3`; the same
`study.overlay.extra_features` the research used). Each night, after `lab bot score`, the top 10
of V5 and the top 10 of the stored original score are recorded, nothing else. No order, account
or AI input reads this file, and `bot.score` does not know it exists. `report` compares the two
tops by their 20-day excess return once 20 trading days have passed, and says nothing before
enough days are in."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from autotrade.bot import score, shadow_common
from autotrade.bot.paths import VERSION, bot_root
from autotrade.config import load_lab
from autotrade.data.store import load_panel
from autotrade.flows import data
from autotrade.study import combined, overlay, seven

TOP = 10
HORIZON = combined.HORIZON            # 20 trading days, open(t+1) to open(t+21)
MIN_DAYS = 20                         # matured days before the report compares anything
FEATURES = overlay.SHORT_FEATURES


def v5_dir() -> Path:
    return bot_root() / "v5shadow"


def records_path() -> Path:
    return v5_dir() / "records.jsonl"


def read_records() -> list[dict]:
    return shadow_common.read_records(records_path())


def _stored(asof: date | None) -> dict:
    return shadow_common.stored(asof)


def _v5_ranking(asof: pd.Timestamp) -> tuple[list[str], pd.Index]:
    """(V5's top symbols of `asof`, the symbols the original score may rank). Same inputs, same
    training block, same rows and tie order as `score._compute`; only two columns are added."""
    return shadow_common.ranking(asof, lambda panel, mask: overlay.extra_features(panel, mask, "short"),
                                 "V5", TOP)


def record(asof: date | None = None) -> dict:
    """Record the day of the latest stored score (or `asof`'s) once. A day already recorded is
    skipped without computing and never overwritten. Returns {"status", "asof"}."""
    stored = _stored(asof)
    day = stored["asof"]
    if any(r["asof"] == day for r in read_records()):
        return {"status": "skipped", "asof": day}
    base = [r["symbol"] for r in stored["top"][:TOP]]
    top, usable = _v5_ranking(pd.Timestamp(day))
    if not set(base) <= set(map(str, usable)):
        raise score.NotReady("저장된 점수와 입력이 달라요: 기록하지 않았어요")
    row = {"asof": day, "version": VERSION, "features": list(FEATURES),
           "v5": [{"rank": i + 1, "symbol": s} for i, s in enumerate(top)],
           "base": [{"rank": i + 1, "symbol": s} for i, s in enumerate(base)]}
    shadow_common.append_record(records_path(), row)
    return {"status": "recorded", "asof": day}


# ---------------------------------------------------------------- report
def overlap(row: dict) -> float:
    a, b = {r["symbol"] for r in row["v5"]}, {r["symbol"] for r in row["base"]}
    return len(a & b) / max(len(a), 1)


def _excess(fwd: pd.DataFrame, day: str, picks: list[dict]) -> float | None:
    """Mean excess return of the picks that have one (None when none do)."""
    vals = fwd.loc[pd.Timestamp(day)].reindex([p["symbol"] for p in picks]).dropna()
    return float(vals.mean()) if len(vals) else None


def matured_rows(records: list[dict], dates: pd.DatetimeIndex, fwd: pd.DataFrame) -> list[dict]:
    """Records whose open(t+1+20) exists: {asof, v5, base, overlap} with the excess returns."""
    out = []
    for r in records:
        t = pd.Timestamp(r["asof"])
        if t not in dates or dates.get_loc(t) + 1 + HORIZON >= len(dates):
            continue
        v5, base = _excess(fwd, r["asof"], r["v5"]), _excess(fwd, r["asof"], r["base"])
        if v5 is None or base is None:
            continue
        out.append({"asof": r["asof"], "v5": v5, "base": base, "overlap": overlap(r)})
    return out


def summarize(rows: list[dict], recorded: int) -> str:
    return shadow_common.summarize(rows, recorded, name="V5", top=TOP, min_days=MIN_DAYS,
                                   horizon=HORIZON)


def report() -> str:
    records = read_records()
    if not records:
        return "아직 0일 쌓임 (기록이 없어요)"
    panel = load_panel("kr", data.stock_symbols(), load_lab().history_start, date.today())
    mask = combined.universe(panel)
    fwd = seven.forward_excess(panel, mask, HORIZON)
    return summarize(matured_rows(records, panel.close.index, fwd), len(records))
