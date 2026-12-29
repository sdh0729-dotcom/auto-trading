"""Code shared by the record-only shadows (v5shadow, v6shadow). Nothing here touches an order,
an account or an AI input; the shadows pass their own constants and paths in."""
from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd

from autotrade.bot import score
from autotrade.bot.paths import scores_dir
from autotrade.flows import data, features, model
from autotrade.study import combined, seven


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def stored(asof: date | None) -> dict:
    if asof is None:
        files = sorted(scores_dir().glob("*.json")) if scores_dir().exists() else []
        if not files:
            raise score.NotReady("저장된 점수가 없어요: `lab bot score`를 먼저")
        return json.loads(files[-1].read_text(encoding="utf-8"))
    path = scores_dir() / f"{asof.isoformat()}.json"
    if not path.exists():
        raise score.NotReady(f"{asof} 점수가 없어요: `lab bot score`를 먼저")
    return json.loads(path.read_text(encoding="utf-8"))


def ranking(asof: pd.Timestamp, add_features: Callable, name: str,
            top: int) -> tuple[list[str], pd.Index]:
    """(the variant's top symbols of `asof`, the symbols the original score may rank). Same
    inputs, same training block, same rows and tie order as `score._compute`; only the columns
    returned by `add_features(panel, mask)` are added."""
    panel, flows = data.load(until=asof.date())
    if len(panel.close.index) < 2 or panel.close.index[-1] != asof:
        raise score.NotReady(f"일봉이 {asof.date()}까지 없어요")
    panel, X, mask = combined.frames(panel, flows, score._statements(), asof.date())
    if asof not in X.index.get_level_values("date"):
        raise score.NotReady("후보가 없어요")
    _, usable = score._check(panel, X, mask, asof)
    add = add_features(panel, mask)
    if not add.index.equals(X.index):
        raise score.NotReady(f"{name} 특징의 행이 결합 모델과 달라요")
    dates = panel.close.index
    start = score.block_start(dates, asof)
    y = features.label(panel, mask, combined.HORIZON)
    scores = model.walk_forward(X.join(add), y, dates, start.date(), asof.date(),
                                combined.HORIZON)
    day = scores.loc[asof]
    ranked = day[day.index.isin(usable)].sort_index().sort_values(ascending=False, kind="stable")
    return [str(s) for s in ranked.head(top).index], usable


def append_record(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(rows: list[dict], recorded: int, *, name: str, top: int, min_days: int,
              horizon: int) -> str:
    """`rows` come from v5shadow.matured_rows, which names the variant column "v5"."""
    n = len(rows)
    if n < min_days:
        return (f"아직 {n}일 쌓임 (기록 {recorded}일 중 20거래일이 지난 날). "
                f"{min_days}일 이상 쌓이기 전에는 비교하지 않아요.")
    var = pd.Series([r["v5"] for r in rows])
    base = pd.Series([r["base"] for r in rows])
    diff = var - base
    _, _, t = seven.newey_west_t(diff, horizon - 1)
    return "\n".join([
        f"표본 {n}일 (기록 {recorded}일), {rows[0]['asof']} ~ {rows[-1]['asof']}",
        f"{name} 상위 {top} 20일 초과수익 평균   {var.mean() * 100:+.2f}%",
        f"원본 상위 {top} 20일 초과수익 평균 {base.mean() * 100:+.2f}%",
        f"차이({name} - 원본)                   {diff.mean() * 100:+.2f}%p  (뉴이-웨스트 t {t:+.2f})",
        f"겹치는 종목 비율 평균             {sum(r['overlap'] for r in rows) / n:.0%}",
        "이웃한 날의 20일 구간은 겹쳐서 사실상 독립 표본은 이보다 적어요."])
