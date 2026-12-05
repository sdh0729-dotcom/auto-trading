"""Today's ranking by the combined model (spec 2026-12-05-ai-paper-account-design.md).

The inputs, label and model are the validated ones (`study.combined`, `flows.model`). The
62 sessions after a block starts reuse its training cut, as in the validation. A day whose
inputs are missing or old gets no ranking, and a stock whose flows or filings of the day are
missing is not ranked."""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from autotrade import pipeline
from autotrade.bot import refresh
from autotrade.data.store import data_root, load_meta
from autotrade.disclosure import store as events_store
from autotrade.flows import data, evaluate, features, model
from autotrade.study import combined, fundamentals
from autotrade.types import Panel

VERSION = "combined-1"
TOP = 20
MIN_CANDIDATES = 100
MIN_SHARE = 0.9                 # of yesterday's symbols with a bar, of candidates with inputs


class NotReady(Exception):
    """The day cannot be scored; the message says why."""


def bot_root() -> Path:
    return data_root() / "bot"


def scores_dir() -> Path:
    return bot_root() / "scores"


def failures_path() -> Path:
    return bot_root() / "failures.jsonl"


def block_start(dates: pd.DatetimeIndex, asof: pd.Timestamp) -> pd.Timestamp:
    """First session of `asof`'s retraining block, counted from the validation start."""
    first = dates.searchsorted(pd.Timestamp(evaluate.VALID[0]))
    at = dates.get_loc(asof)
    return dates[first + (at - first) // model.RETRAIN_DAYS * model.RETRAIN_DAYS]


def _statements() -> pd.DataFrame:
    table = fundamentals.load()
    if refresh.live_financials_path().exists():
        table = pd.concat([table, pd.read_parquet(refresh.live_financials_path())],
                          ignore_index=True)
    return table.drop_duplicates(["symbol", "year"], keep="last")


def _filings_current(symbols: pd.Index, asof: pd.Timestamp) -> pd.Series:
    """Whether each symbol's filing collection ran after `asof`: a run on the day itself can
    miss what was filed later that day."""
    state = events_store.read_json(events_store.state_path("kr"), {})
    return pd.Series([state.get(s, {}).get("done_through", "") > asof.date().isoformat()
                      for s in symbols], index=symbols, dtype=bool)


def _check(panel: Panel, X: pd.DataFrame, mask: pd.DataFrame,
           asof: pd.Timestamp) -> tuple[dict, pd.Index]:
    """(the figures of the inputs on `asof`, the symbols that may be ranked), or NotReady."""
    before = panel.close.iloc[-2].notna()
    bars = float((panel.close.iloc[-1].notna() & before).sum() / max(before.sum(), 1))
    if bars < MIN_SHARE:
        raise NotReady(f"일봉이 일부만 있어요 ({bars:.0%})")
    candidates = int(mask.loc[asof].sum())
    if candidates < MIN_CANDIDATES:
        raise NotReady(f"후보가 너무 적어요 ({candidates}곳): 일봉·수급·공시 수집을 확인하세요")
    rows = X.loc[asof]
    out = {"bars": asof.date().isoformat(), "bar_share": bars, "candidates": candidates,
           "investor_share": float(rows["foreigner_net_1"].notna().mean()),
           "short_share": float(rows["short_rate_5"].notna().mean()),
           "program_share": float(rows["program_net_1"].notna().mean()),
           "financial_share": float(rows[fundamentals.FINANCIALS].notna().mean().min())}
    if out["investor_share"] < MIN_SHARE:
        raise NotReady(f"{asof.date()} 수급이 덜 들어왔어요 ({out['investor_share']:.0%})")
    if out["program_share"] < MIN_SHARE:
        raise NotReady(f"{asof.date()} 프로그램 매매가 덜 들어왔어요 ({out['program_share']:.0%})")
    if out["financial_share"] < combined.MIN_FINANCIAL_SHARE:
        raise NotReady(f"재무 값이 비어 있어요 ({out['financial_share']:.0%})")
    filed = pd.to_datetime(events_store.load_filings("kr")["filed_date"])
    through = filed[filed <= asof].max()
    if not through >= asof or not (rows[list(combined.DISCLOSURE_FEATURES)] > 0).to_numpy().any():
        raise NotReady(f"공시가 {asof.date()}까지 없어요: `lab collect-events --market kr`")
    current = _filings_current(rows.index, asof)
    out["filings_share"] = float(current.mean())
    if out["filings_share"] < MIN_SHARE:
        raise NotReady(f"공시를 다 받지 못했어요 ({out['filings_share']:.0%}): "
                       "`lab collect-events --market kr`")
    out["filings_through"] = through.date().isoformat()
    usable = rows.index[current.to_numpy() & rows["foreigner_net_1"].notna().to_numpy()]
    out["left_out"] = len(rows) - len(usable)
    return out, usable


def _compute(today: date) -> dict:
    panel, flows = data.load(until=today - timedelta(days=1))
    if len(panel.close.index) < 2:
        raise NotReady("일봉이 없어요")
    asof = panel.close.index[-1]
    path = scores_dir() / f"{asof.date()}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    panel, X, mask = combined.frames(panel, flows, _statements(), asof.date())
    if asof not in X.index.get_level_values("date"):
        raise NotReady("후보가 없어요")
    got, usable = _check(panel, X, mask, asof)
    dates = panel.close.index
    start = block_start(dates, asof)
    y = features.label(panel, mask, combined.HORIZON)
    scores = model.walk_forward(X, y, dates, start.date(), asof.date(), combined.HORIZON)
    day = scores.loc[asof]
    ranked = day[day.index.isin(usable)].sort_index().sort_values(ascending=False,
                                                                 kind="stable")
    names = load_meta("kr")["name"]
    out = {"asof": asof.date().isoformat(), "version": VERSION,
           "block_start": start.date().isoformat(),
           "train_through": dates[dates.get_loc(start) - combined.HORIZON - 2].date().isoformat(),
           "candidates": got.pop("candidates"), "data": got,
           "top": [{"rank": i + 1, "symbol": str(s), "name": str(names.get(s, s)),
                    "score": float(v)} for i, (s, v) in enumerate(ranked.head(TOP).items())]}
    events_store.write_json(path, out)
    return out


def run(today: date) -> dict:
    """Score the last session before `today` (once; a stored ranking is returned as is)."""
    try:
        return _compute(today)
    except (NotReady, pipeline.LabError, FileNotFoundError) as e:
        failures_path().parent.mkdir(parents=True, exist_ok=True)
        with failures_path().open("a", encoding="utf-8") as f:
            f.write(json.dumps({"date": today.isoformat(), "reason": str(e)},
                               ensure_ascii=False) + "\n")
        raise NotReady(str(e)) from None
