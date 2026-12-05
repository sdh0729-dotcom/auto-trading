"""One ranking model over prices, flows, financial statements and disclosures.
Settings and pass rules are fixed in docs/superpowers/specs/2026-12-05-combined-model-design.md."""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from autotrade import pipeline
from autotrade.config import load_lab
from autotrade.disclosure import events as disclosure
from autotrade.disclosure import store as events_store
from autotrade.flows import data, evaluate, features, model, simulate
from autotrade.study import fundamentals, us_stocks
from autotrade.types import Panel
from autotrade.validate.experiments import ExperimentLog
from autotrade.validate.stats import t_stat

SETTINGS = ("time", "bracket")
HORIZON = 20
STOP, TARGET = 0.06, 0.12
RANDOM_RUNS = 200
DISCLOSURE_FEATURES = ("pos_5", "pos_20", "neg_20", "neg_60", "big_pos_20")
MIN_FINANCIAL_SHARE = 0.5           # of the feature rows each figure must be known on
CHECKS = ("beats_index", "beats_random", "profit_factor", "mdd", "min_trades", "top_removed")


# ---------------------------------------------------------------- inputs
def disclosure_features(panel: Panel, mask: pd.DataFrame) -> pd.DataFrame:
    """Counts of good / bad filings whose signal date lies in the last n rows including t."""
    ev = panel.events
    index, columns = panel.close.index, panel.close.columns

    def counts(selected: pd.DataFrame, window: int) -> pd.DataFrame:
        table = np.zeros((len(index), len(columns)))
        r = index.get_indexer(pd.DatetimeIndex(selected["signal_date"]))
        c = columns.get_indexer(pd.Index(selected["symbol"]))
        ok = (r >= 0) & (c >= 0)
        np.add.at(table, (r[ok], c[ok]), 1)
        return pd.DataFrame(table, index=index, columns=columns).rolling(
            window, min_periods=1).sum()

    good = ev[ev["direction"] == 1]
    bad = ev[ev["direction"] == -1]
    big = good[good["size"].notna() & good["size_ok"].astype(bool)]
    wide = {"pos_5": counts(good, 5), "pos_20": counts(good, 20), "neg_20": counts(bad, 20),
            "neg_60": counts(bad, 60), "big_pos_20": counts(big, 20)}
    return features._stack(wide, mask)


def covered_symbols() -> set[str]:
    """Symbols whose filing collection finished: elsewhere "no filing" means nothing."""
    state = events_store.read_json(events_store.state_path("kr"), {})
    return {s for s, v in state.items() if v.get("complete")}


def universe(panel: Panel, listed_only: bool = True) -> pd.DataFrame:
    mask = data.eligible(panel, listed_only)
    mask.loc[:, ~mask.columns.isin(covered_symbols())] = False
    return mask


def inputs(end: date) -> tuple[Panel, pd.DataFrame, pd.DataFrame]:
    """(panel with events, features, universe mask), nothing dated after `end` or CUTOFF."""
    end = min(end, data.CUTOFF)
    panel, flows = data.load_research()
    return frames(panel, flows, fundamentals.load(), end)


def frames(panel: Panel, flows: dict[str, pd.DataFrame], table: pd.DataFrame,
           end: date) -> tuple[Panel, pd.DataFrame, pd.DataFrame]:
    """The same from already loaded data, nothing dated after `end`. The one place the
    features are built, for the study and for the live score."""
    panel = panel.slice(date(1900, 1, 1), end)
    flows = {s: f.loc[f.index <= pd.Timestamp(end)] for s, f in flows.items()}
    panel = disclosure.attach_events(panel, "kr", end)
    if panel.events is None:
        raise pipeline.LabError("no filings stored: run `lab collect-events --market kr`")
    mask = universe(panel)
    mask.loc[mask.index < pd.Timestamp(evaluate.TRAIN[0])] = False
    if not mask.to_numpy().any():
        raise pipeline.LabError("no symbol has both flows and collected filings")
    X = features.price_features(panel, mask)
    X = X.join(features.flow_features(panel, flows, mask))
    table = table[table["rcept_date"] <= pd.Timestamp(end)]
    statements = fundamentals.factors(table, panel.close.index, list(panel.close.columns))
    row = panel.close.index.get_indexer(X.index.get_level_values("date"))
    col = panel.close.columns.get_indexer(X.index.get_level_values("symbol"))
    X = X.join(pd.DataFrame({name: statements[name].to_numpy(dtype=np.float32)[row, col]
                             for name in fundamentals.FINANCIALS}, index=X.index))
    X = X.join(disclosure_features(panel, mask))
    _check_filled(X)
    return panel, X, mask


def _check_filled(X: pd.DataFrame) -> None:
    """A source that silently joined nothing would spend the one validation on less than the
    combined model."""
    share = X[fundamentals.FINANCIALS].notna().mean()
    empty = list(share[~(share >= MIN_FINANCIAL_SHARE)].index)
    nonzero = (X[list(DISCLOSURE_FEATURES)] > 0).any()
    empty += list(nonzero[~nonzero].index)
    if empty:
        raise pipeline.LabError("features are mostly empty, check the stored data: "
                                + ", ".join(empty))


def _scores(panel: Panel, X: pd.DataFrame, mask: pd.DataFrame, start: date,
            end: date) -> pd.Series:
    y = features.label(panel, mask, HORIZON)
    return model.walk_forward(X, y, panel.close.index, start, end, HORIZON)


# ---------------------------------------------------------------- accounts
def _account(scores: pd.Series, panel: Panel, costs, setting: str, end: date,
             account: simulate.Account = simulate.SIGNAL) -> dict:
    """Aggregate figures of one simulated account (no symbols, no prices)."""
    result = simulate.run(scores, panel, costs, account, HORIZON, setting, end=end,
                          stop=STOP, target=TARGET)
    if result.equity.empty:
        raise pipeline.LabError("the account never traded: check the stored data")
    return evaluate._figures(result, account.capital)


# ---------------------------------------------------------------- study
def log_path() -> Path:
    return pipeline.research_root() / "combined-experiments.jsonl"


def report_path() -> Path:
    return pipeline.research_root() / "combined-report-kr.md"


def _rows(stage: str) -> list[dict]:
    if not log_path().exists():
        return []
    lines = log_path().read_text(encoding="utf-8").splitlines()
    return [r for r in map(json.loads, filter(str.strip, lines)) if r["stage"] == stage]


def _row(setting: str, stage: str, period: tuple[date, date], metrics: dict) -> str:
    return ExperimentLog.format_row(
        "combined", "kr", "combined", f"combined:{setting}", {"setting": setting}, stage,
        (period[0].isoformat(), period[1].isoformat()), metrics)


def select() -> dict:
    """Run the two settings on the train period and record them; return the best."""
    if _rows("validate"):
        raise pipeline.LabError("this study was already validated: no more selection")
    start, end = evaluate.TRAIN_PREDICT_FROM, evaluate.TRAIN[1]
    panel, X, mask = inputs(end)
    scores = _scores(panel, X, mask, start, end)
    costs = evaluate._costs(panel)
    results, lines = [], []
    for setting in SETTINGS:
        got = evaluate._plain(_account(scores, panel, costs, setting, end))
        results.append({"setting": setting, **got})
        lines.append(_row(setting, "screen", (start, end), got))
    ExperimentLog(log_path()).append_lines(lines)
    return {**evaluate._best(results), "variants": results}


def judge(m: dict) -> dict:
    """The pass rules; a NaN figure fails its rule."""
    c = load_lab().criteria
    return {
        "beats_index": bool(m["annual"] - m["bias"] > m["index_annual"]),
        "beats_random": bool(m["annual"] > m["random_p95"]),
        "profit_factor": bool(m["profit_factor"] >= c.pf_min),
        "mdd": bool(m["mdd"] <= c.mdd_max),
        "min_trades": bool(m["n_trades"] >= c.min_trades),
        "top_removed": bool(m["top_removed"] > 0),
    }


def _survivorship(panel: Panel, costs, setting: str, start: date, end: date) -> float:
    """How much the listed-only universe flatters a price-only model (delisted have no
    flows, so the gap is measured with prices)."""
    annual = []
    for listed_only in (True, False):
        mask = universe(panel, listed_only) if listed_only else data.eligible(panel, False)
        mask.loc[mask.index < pd.Timestamp(evaluate.TRAIN[0])] = False
        scores = _scores(panel, features.price_features(panel, mask), mask, start, end)
        annual.append(_account(scores, panel, costs, setting, end)["annual"])
    return evaluate.bias_haircut(annual[0], annual[1])


def validate() -> dict:
    """The one judgement on the valid period; writes the log row and the report."""
    if _rows("validate"):
        raise pipeline.LabError("this study is validated once; see the report")
    latest = {r["params"]["setting"]: {**r["params"], **r["metrics"]} for r in _rows("screen")}
    if set(latest) != set(SETTINGS):
        raise pipeline.LabError("run `lab combined-select` first")
    setting = evaluate._best([latest[s] for s in SETTINGS])["setting"]
    start, end = evaluate.VALID
    panel, X, mask = inputs(end)
    scores = _scores(panel, X, mask, start, end)
    costs = evaluate._costs(panel)
    got = _account(scores, panel, costs, setting, end)
    small = _account(scores, panel, costs, setting, end, simulate.SMALL)
    days = got["returns"].index
    index = evaluate._index_returns(days)
    index_total = evaluate._total(index)
    window = mask.loc[(mask.index >= pd.Timestamp(start)) & (mask.index <= pd.Timestamp(end))]
    randoms = [_account(us_stocks.random_scores(window, seed), panel, costs, setting,
                        end)["annual"] for seed in range(RANDOM_RUNS)]
    m = {**evaluate._plain(got), "index_total": index_total,
         "index_annual": evaluate._annual(index_total, len(days)),
         "bias": _survivorship(panel, costs, setting, start, end),
         "random_median": float(np.median(randoms)),
         "random_p95": float(np.percentile(randoms, 95)), "random_runs": RANDOM_RUNS,
         "small_annual": small["annual"], "small_mdd": small["mdd"],
         "diff_t": t_stat((got["returns"] - index).to_numpy())}
    checks = judge(m)
    out = {"setting": setting, "passed": all(checks.values()), "checks": checks, **m}
    row = _row(setting, "validate", (start, end), out)
    text = _report(out, _rows("screen"))          # built before anything is written
    ExperimentLog(log_path()).append_lines([row])
    report_path().write_text(text, encoding="utf-8")
    return out


def _report(out: dict, screens: list[dict]) -> str:
    pct, num = evaluate._pct, evaluate._num
    ok = out["checks"]

    def mark(name):
        return "통과" if ok[name] else "실패"

    start, end = evaluate.VALID
    names = {"time": "20거래일 뒤 매도", "bracket": "−6% 손절 / +12% 익절 / 최대 20거래일"}
    lines = [
        f"# 가격·수급·재무·공시 결합 모델 검증: **{'합격' if out['passed'] else '불합격'}**", "",
        f"검증 기간 {start} ~ {end}. 학습 기간에서 고른 설정: {names[out['setting']]}, "
        "500만원 10종목 모의 계좌, 비용 포함.", "",
        "| 기준 | 값 | 판정 |", "|---|---|---|",
        f"| 연환산 − 생존 편향 > KODEX200 | {pct(out['annual'])} − {pct(out['bias'])} 대 "
        f"{pct(out['index_annual'])} (일간 차이 t {num(out['diff_t'])}) | {mark('beats_index')} |",
        f"| 연환산 > 무작위 상위 5% | {pct(out['annual'])} 대 {pct(out['random_p95'])} "
        f"| {mark('beats_random')} |",
        f"| 손익비 ≥ 1.2 | {num(out['profit_factor'])} | {mark('profit_factor')} |",
        f"| 최대 낙폭 ≤ 15% | {pct(out['mdd'])} | {mark('mdd')} |",
        f"| 거래 ≥ 100 | {out['n_trades']} | {mark('min_trades')} |",
        f"| 이익 상위 5건 제외 흑자 | {out['top_removed']:,.0f}원 | {mark('top_removed')} |", "",
        f"총수익 {pct(out['total'])} (KODEX200 {pct(out['index_total'])}). 무작위 "
        f"{out['random_runs']}개 중앙값 연 {pct(out['random_median'])}. 10만원 2종목 계좌(참고): "
        f"연 {pct(out['small_annual'])}, 최대 낙폭 {pct(out['small_mdd'])}. 자료 끝 청산 "
        f"{out['n_data_end']}건({out['data_end_pnl']:,.0f}원).", "",
        "## 학습 기간 2개 설정", "", "| 설정 | 총수익 | 연환산 | 최대 낙폭 | 거래 | 샤프 |",
        "|---|---|---|---|---|---|",
    ]
    for r in screens[-len(SETTINGS):]:
        m = r["metrics"]
        lines.append(f"| {names[r['params']['setting']]} | {pct(m['total'])} | {pct(m['annual'])} "
                     f"| {pct(m['mdd'])} | {m['n_trades']} | {num(m['sharpe'])} |")
    lines += [
        "", "## 한계",
        "- 검증 구간은 이전 판정(규칙·공시 검증, 수급, ETF 배분, 재무 순위)과 설명용 확인 2건에 "
        "이미 쓴 자료다. 통과해도 약한 증거다.",
        "- 수급 자료는 상장폐지 종목이 없다. 생존 편향 추정치는 가격 모델로만 잰 것이다.",
        "- 공시 수집이 끝난 종목만 대상이다. 수집 대상 목록은 오늘까지의 유니버스로 만들어져, "
        "대상 선정에 2024-09-05 뒤의 정보가 일부 섞여 있다.",
        "- 생존 편향 추정치에는 상장폐지뿐 아니라 공시 수집 여부 차이도 섞여 있다.",
        "- 뉴스는 과거 자료가 없어 넣지 않았다.",
        "- 불합격이어도 설정이나 특징을 바꿔 다시 판정하지 않는다.", "",
    ]
    return "\n".join(lines)
