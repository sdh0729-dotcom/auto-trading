"""Forward record of the V5 variant (research/seven-overlay-report-kr.md, next candidate 2).

V5 is the combined model refit with two extra features (`ret_1`, `ret_3`; the same
`study.overlay.extra_features` the research used). Each night, after `lab bot score`, the top 10
of V5 and the top 10 of the stored original score are recorded, nothing else. No order, account
or AI input reads this file, and `bot.score` does not know it exists. `report` compares the two
tops by their 20-day excess return once 20 trading days have passed, and says nothing before
enough days are in."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from autotrade.bot import score
from autotrade.bot.paths import VERSION, bot_root, scores_dir
from autotrade.config import load_lab
from autotrade.data.store import load_panel
from autotrade.flows import data, features, model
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
    path = records_path()
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _stored(asof: date | None) -> dict:
    if asof is None:
        files = sorted(scores_dir().glob("*.json")) if scores_dir().exists() else []
        if not files:
            raise score.NotReady("저장된 점수가 없어요: `lab bot score`를 먼저")
        return json.loads(files[-1].read_text(encoding="utf-8"))
    path = scores_dir() / f"{asof.isoformat()}.json"
    if not path.exists():
        raise score.NotReady(f"{asof} 점수가 없어요: `lab bot score`를 먼저")
    return json.loads(path.read_text(encoding="utf-8"))


def _v5_ranking(asof: pd.Timestamp) -> tuple[list[str], pd.Index]:
    """(V5's top symbols of `asof`, the symbols the original score may rank). Same inputs, same
    training block, same rows and tie order as `score._compute`; only two columns are added."""
    panel, flows = data.load(until=asof.date())
    if len(panel.close.index) < 2 or panel.close.index[-1] != asof:
        raise score.NotReady(f"일봉이 {asof.date()}까지 없어요")
    panel, X, mask = combined.frames(panel, flows, score._statements(), asof.date())
    if asof not in X.index.get_level_values("date"):
        raise score.NotReady("후보가 없어요")
    _, usable = score._check(panel, X, mask, asof)
    add = overlay.extra_features(panel, mask, "short")
    if not add.index.equals(X.index):
        raise score.NotReady("V5 특징의 행이 결합 모델과 달라요")
    dates = panel.close.index
    start = score.block_start(dates, asof)
    y = features.label(panel, mask, combined.HORIZON)
    scores = model.walk_forward(X.join(add), y, dates, start.date(), asof.date(),
                                combined.HORIZON)
    day = scores.loc[asof]
    ranked = day[day.index.isin(usable)].sort_index().sort_values(ascending=False, kind="stable")
    return [str(s) for s in ranked.head(TOP).index], usable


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
    records_path().parent.mkdir(parents=True, exist_ok=True)
    with records_path().open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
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
    n = len(rows)
    if n < MIN_DAYS:
        return (f"아직 {n}일 쌓임 (기록 {recorded}일 중 20거래일이 지난 날). "
                f"{MIN_DAYS}일 이상 쌓이기 전에는 비교하지 않아요.")
    v5 = pd.Series([r["v5"] for r in rows])
    base = pd.Series([r["base"] for r in rows])
    diff = v5 - base
    _, _, t = seven.newey_west_t(diff, HORIZON - 1)
    return "\n".join([
        f"표본 {n}일 (기록 {recorded}일), {rows[0]['asof']} ~ {rows[-1]['asof']}",
        f"V5 상위 {TOP} 20일 초과수익 평균   {v5.mean() * 100:+.2f}%",
        f"원본 상위 {TOP} 20일 초과수익 평균 {base.mean() * 100:+.2f}%",
        f"차이(V5 - 원본)                   {diff.mean() * 100:+.2f}%p  (뉴이-웨스트 t {t:+.2f})",
        f"겹치는 종목 비율 평균             {sum(r['overlap'] for r in rows) / n:.0%}",
        "이웃한 날의 20일 구간은 겹쳐서 사실상 독립 표본은 이보다 적어요."])


def report() -> str:
    records = read_records()
    if not records:
        return "아직 0일 쌓임 (기록이 없어요)"
    panel = load_panel("kr", data.stock_symbols(), load_lab().history_start, date.today())
    mask = combined.universe(panel)
    fwd = seven.forward_excess(panel, mask, HORIZON)
    return summarize(matured_rows(records, panel.close.index, fwd), len(records))
