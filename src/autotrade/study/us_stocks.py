"""Ranking US common stocks (reference study: the stored data has almost no delisted ones).
Settings and pass rules are fixed in docs/superpowers/specs/2026-12-05-us-stock-study-design.md."""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from autotrade import pipeline
from autotrade.config import load_lab, load_market
from autotrade.data import store
from autotrade.flows import features, model, simulate
from autotrade.types import Panel
from autotrade.validate.experiments import ExperimentLog
from autotrade.validate.stats import (max_drawdown, profit_factor, profit_without_top, sharpe,
                                      t_stat)

HISTORY_START = date(2016, 1, 4)
CUTOFF = date(2024, 9, 16)           # the US swing pocket's sealed period starts the day after
MODEL_FROM = date(2017, 1, 3)
TRAIN = (date(2018, 1, 2), date(2022, 7, 13))
VALID = (date(2022, 7, 14), CUTOFF)
SETTINGS = ("momentum", "near_high", "low_vol", "model")
TOP = 500
HORIZON = 21
ACCOUNT = simulate.Account(100_000, 10, 10_000, None)
INDEX_SYMBOL = "SPY"
RANDOM_RUNS = 200
CHECKS = ("beats_index", "beats_random", "profit_factor", "mdd", "min_trades", "top_removed")


def stock_symbols() -> list[str]:
    meta = store.load_meta("us")
    keep = meta[(meta["security_type"] == "STOCK") & (meta["is_common_share"] == True)]  # noqa: E712
    have = set(store.stored_symbols("us"))
    return sorted(str(s) for s in keep.index if str(s) in have)


def load_panel(end: date) -> Panel:
    """Common stocks from HISTORY_START through `end`, never past CUTOFF."""
    return store.load_panel("us", stock_symbols(), HISTORY_START, min(end, CUTOFF))


def universe(panel: Panel, top: int) -> pd.DataFrame:
    """The day's `top` symbols by 20-day mean traded value (split-invariant)."""
    value = (panel.close * panel.volume).rolling(20, min_periods=16).mean()
    return (value.rank(axis=1, ascending=False, method="first") <= top) & panel.close.notna()


def _stacked(frame: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    out = frame.where(mask).stack().dropna()
    out.index.names = ["date", "symbol"]
    return out


def rule_scores(setting: str, panel: Panel, mask: pd.DataFrame) -> pd.Series:
    close = panel.close
    if setting == "momentum":
        frame = close.shift(21) / close.shift(252) - 1
    elif setting == "near_high":
        frame = close / panel.high.rolling(252, min_periods=200).max()
    elif setting == "low_vol":
        frame = -close.pct_change(fill_method=None).rolling(120, min_periods=96).std()
    else:
        raise ValueError(f"unknown rule {setting!r}")
    return _stacked(frame, mask)


def random_scores(mask: pd.DataFrame, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    return _stacked(pd.DataFrame(rng.random(mask.shape), index=mask.index,
                                 columns=mask.columns), mask)


def _between(scores: pd.Series, start: date, end: date) -> pd.Series:
    day = scores.index.get_level_values("date")
    return scores[(day >= pd.Timestamp(start)) & (day <= pd.Timestamp(end))]


def _scores(setting: str, panel: Panel, mask: pd.DataFrame, start: date, end: date) -> pd.Series:
    if setting != "model":
        return _between(rule_scores(setting, panel, mask), start, end)
    use = mask.copy()
    use.loc[use.index < pd.Timestamp(MODEL_FROM)] = False
    X = features.price_features(panel, use)
    y = features.label(panel, use, HORIZON)
    return model.walk_forward(X, y, panel.close.index, start, end, HORIZON)


def _costs(panel: Panel):
    return pipeline._cost_model(load_market("us"), panel.meta)


def _annual(total: float, days: int) -> float:
    return float((1 + total) ** (252 / days) - 1) if days and total > -1 else float("nan")


def _account(scores: pd.Series, panel: Panel, costs) -> dict:
    """Aggregate figures of one simulated account (no symbols, no prices)."""
    result = simulate.run(scores, panel, costs, ACCOUNT, HORIZON, "time",
                          end=panel.close.index.max().date())
    if result.equity.empty:
        raise pipeline.LabError("the account never traded: check the stored data")
    full = np.concatenate([[ACCOUNT.capital], result.equity.to_numpy(dtype=float)])
    returns = pd.Series(full[1:] / full[:-1] - 1, index=result.equity.index)
    total = float(full[-1] / ACCOUNT.capital - 1)
    pnl = result.fills["net_pnl"].to_numpy(dtype=float)
    ended = result.fills["exit_reason"].eq("data_end").to_numpy()
    return {"returns": returns, "total": total, "annual": _annual(total, len(returns)),
            "sharpe": sharpe(returns.to_numpy()), "mdd": max_drawdown(pd.Series(full)),
            "n_trades": int(len(pnl)), "profit_factor": profit_factor(pnl),
            "top_removed": float(profit_without_top(pnl, load_lab().criteria.top_removed_n)),
            "n_data_end": int(ended.sum()), "data_end_pnl": float(pnl[ended].sum())}


def _plain(figures: dict) -> dict:
    return {k: v for k, v in figures.items() if k != "returns"}


def index_returns(days: pd.DatetimeIndex) -> pd.Series:
    """SPY bought at the open of the first day and held to the last close (price only)."""
    bars = store.load_bars("us", INDEX_SYMBOL)
    if bars is None:
        raise pipeline.LabError("SPY has no stored prices")
    bars = bars.reindex(days)
    close = bars["close"].ffill()
    previous = close.shift(1)
    previous.iloc[0] = bars["open"].iloc[0]
    return (close / previous - 1).fillna(0.0)


def _equal_weight_total(panel: Panel, mask: pd.DataFrame, days: pd.DatetimeIndex) -> float:
    daily = panel.close.pct_change(fill_method=None)
    held = mask.shift(1, fill_value=False).astype(bool)
    return float((1 + daily.where(held).mean(axis=1).reindex(days).fillna(0.0)).prod() - 1)


def log_path() -> Path:
    return pipeline.research_root() / "us-stocks-experiments.jsonl"


def report_path() -> Path:
    return pipeline.research_root() / "us-stocks-report-kr.md"


def _rows(stage: str) -> list[dict]:
    if not log_path().exists():
        return []
    lines = log_path().read_text(encoding="utf-8").splitlines()
    return [r for r in map(json.loads, filter(str.strip, lines)) if r["stage"] == stage]


def _best(results: list[dict]) -> dict:
    return max(results, key=lambda r: -math.inf if math.isnan(r["sharpe"]) else r["sharpe"])


def _row(setting: str, stage: str, period: tuple[date, date], metrics: dict) -> str:
    return ExperimentLog.format_row(
        "us-stocks", "us", "us-stocks", f"us-stocks:{setting}", {"setting": setting}, stage,
        (period[0].isoformat(), period[1].isoformat()), metrics)


def select() -> dict:
    """Run the four settings on the train period and record them; return the best."""
    if _rows("validate"):
        raise pipeline.LabError("this study was already validated: no more selection")
    panel = load_panel(TRAIN[1])
    mask = universe(panel, TOP)
    costs = _costs(panel)
    results, lines = [], []
    for setting in SETTINGS:
        got = _plain(_account(_scores(setting, panel, mask, *TRAIN), panel, costs))
        results.append({"setting": setting, **got})
        lines.append(_row(setting, "screen", TRAIN, got))
    ExperimentLog(log_path()).append_lines(lines)
    return {**_best(results), "variants": results}


def judge(m: dict) -> dict:
    """The pass rules; a NaN figure fails its rule."""
    c = load_lab().criteria
    return {
        "beats_index": bool(m["annual"] > m["index_annual"]),
        "beats_random": bool(m["annual"] > m["random_p95"]),
        "profit_factor": bool(m["profit_factor"] >= c.pf_min),
        "mdd": bool(m["mdd"] <= c.mdd_max),
        "min_trades": bool(m["n_trades"] >= c.min_trades),
        "top_removed": bool(m["top_removed"] > 0),
    }


def validate() -> dict:
    """The one judgement on the valid period; writes the log row and the report."""
    if _rows("validate"):
        raise pipeline.LabError("this study is validated once; see the report")
    latest = {r["params"]["setting"]: {**r["params"], **r["metrics"]} for r in _rows("screen")}
    if set(latest) != set(SETTINGS):
        raise pipeline.LabError("run `lab us-select` first")
    setting = _best([latest[s] for s in SETTINGS])["setting"]
    panel = load_panel(VALID[1])
    mask = universe(panel, TOP)
    costs = _costs(panel)
    got = _account(_scores(setting, panel, mask, *VALID), panel, costs)
    days = got["returns"].index
    index = index_returns(days)
    index_total = float((1 + index).prod() - 1)
    window = mask.loc[(mask.index >= pd.Timestamp(VALID[0])) & (mask.index <= pd.Timestamp(VALID[1]))]
    randoms = [_account(random_scores(window, seed), panel, costs)["annual"]
               for seed in range(RANDOM_RUNS)]
    equal_total = _equal_weight_total(panel, mask, days)
    m = {**_plain(got), "index_total": index_total,
         "index_annual": _annual(index_total, len(days)),
         "random_median": float(np.median(randoms)),
         "random_p95": float(np.percentile(randoms, 95)),
         "random_runs": RANDOM_RUNS,
         "equal_annual": _annual(equal_total, len(days)),
         "diff_t": t_stat((got["returns"] - index).to_numpy())}
    checks = judge(m)
    out = {"setting": setting, "passed": all(checks.values()), "checks": checks, **m}
    row = _row(setting, "validate", VALID, out)
    text = _report(out, _rows("screen"))          # built before anything is written
    ExperimentLog(log_path()).append_lines([row])
    report_path().write_text(text, encoding="utf-8")
    return out


def _pct(v: float) -> str:
    return "-" if v is None or math.isnan(v) else f"{v * 100:.1f}%"


def _num(v: float) -> str:
    return "-" if v is None or math.isnan(v) else f"{v:.2f}"


def _report(out: dict, screens: list[dict]) -> str:
    ok = out["checks"]

    def mark(name):
        return "통과" if ok[name] else "실패"

    lines = [
        f"# 미국 개별 주식 순위 검증(참고용): **{'합격' if out['passed'] else '불합격'}**", "",
        "**상장폐지 종목의 가격이 거의 없는 자료다. 수익이 실제보다 좋게 나오며, 합격해도 실돈 "
        "근거가 아니다.**", "",
        f"검증 기간 {VALID[0]} ~ {VALID[1]}. 학습 기간에서 고른 설정: `{out['setting']}`, "
        f"{HORIZON}거래일 보유, ${ACCOUNT.capital:,.0f} 모의 계좌, 비용 포함(환율·세금 제외).", "",
        "| 기준 | 값 | 판정 |", "|---|---|---|",
        f"| 연환산 > SPY | {_pct(out['annual'])} 대 {_pct(out['index_annual'])} "
        f"(일간 차이 t {_num(out['diff_t'])}) | {mark('beats_index')} |",
        f"| 연환산 > 무작위 상위 5% | {_pct(out['annual'])} 대 {_pct(out['random_p95'])} "
        f"| {mark('beats_random')} |",
        f"| 손익비 ≥ 1.2 | {_num(out['profit_factor'])} | {mark('profit_factor')} |",
        f"| 최대 낙폭 ≤ 15% | {_pct(out['mdd'])} | {mark('mdd')} |",
        f"| 거래 ≥ 100 | {out['n_trades']} | {mark('min_trades')} |",
        f"| 이익 상위 5건 제외 흑자 | ${out['top_removed']:,.0f} | {mark('top_removed')} |", "",
        f"총수익 {_pct(out['total'])} (SPY {_pct(out['index_total'])}). 무작위 "
        f"{out['random_runs']}개 중앙값 연 {_pct(out['random_median'])}, 대상 동일가중(비용 없음) "
        f"연 {_pct(out['equal_annual'])}. 자료 끝 청산 {out['n_data_end']}건"
        f"(${out['data_end_pnl']:,.0f}).", "",
        "## 학습 기간 4개 설정", "", "| 설정 | 총수익 | 연환산 | 최대 낙폭 | 거래 | 샤프 |",
        "|---|---|---|---|---|---|",
    ]
    for r in screens[-len(SETTINGS):]:
        m = r["metrics"]
        lines.append(f"| {r['params']['setting']} | {_pct(m['total'])} | {_pct(m['annual'])} "
                     f"| {_pct(m['mdd'])} | {m['n_trades']} | {_num(m['sharpe'])} |")
    lines += [
        "", "## 한계",
        "- 상장폐지 종목이 거의 없다(생존 편향). 무작위 비교는 같은 편향을 갖지만 없애 주지는 않는다.",
        "- 분배금을 뺀 가격 수익이다(SPY도 같다).",
        "- 분할 조정가가 1만 달러를 넘는 날의 종목은 못 산다(미래 병합이 반영된 값).",
        "- 검증 구간은 다른 연구에서 여러 번 판정한 자료다.",
        "- 불합격이어도 설정을 바꿔 다시 판정하지 않는다.", "",
    ]
    return "\n".join(lines)
