"""Choose one of four settings on the train period, then judge it once on the valid period.
Periods, settings and pass rules are fixed by docs/superpowers/plans/2026-12-05-flow-model.md.
The log (research/flows-experiments.jsonl) is separate from the rule lab's."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from autotrade import pipeline
from autotrade.config import load_lab, load_market
from autotrade.data.store import load_bars
from autotrade.flows import data, features, model, simulate
from autotrade.types import Panel
from autotrade.validate.experiments import ExperimentLog
from autotrade.validate.stats import (max_drawdown, profit_factor, profit_without_top, sharpe,
                                      t_stat)

TRAIN = (date(2019, 7, 1), date(2022, 7, 7))
TRAIN_PREDICT_FROM = date(2020, 7, 1)
VALID = (date(2022, 7, 8), data.CUTOFF)
VARIANTS = [(5, "time"), (5, "bracket"), (20, "time"), (20, "bracket")]
INDEX_SYMBOL = "069500"             # KODEX 200
SEGMENT_DAYS = 64
MIN_FEATURE_SHARE = 0.5          # of the train rows a flow feature must be known on
CHECKS = ("beats_price", "beats_index", "profit_factor", "mdd", "min_trades", "top_removed")


def log_path() -> Path:
    return pipeline.research_root() / "flows-experiments.jsonl"


def report_path() -> Path:
    return pipeline.research_root() / "flows-report-kr.md"


def _rows(stage: str) -> list[dict]:
    path = log_path()
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [r for r in map(json.loads, filter(str.strip, lines)) if r["stage"] == stage]


def _flow_coverage(panel: Panel, flows: dict) -> float:
    """Lowest known share of the flow features (short ones aside: bans) over the eligible
    train rows. A renamed or missing source column would otherwise pass silently as NaN and
    spend the one validation on two price models."""
    mask = data.eligible(panel)
    mask.loc[mask.index < pd.Timestamp(TRAIN[0])] = False
    X = features.flow_features(panel, flows, mask)
    share = X.drop(columns=features.SHORT_FEATURES).notna().mean()
    empty = share[~(share >= MIN_FEATURE_SHARE)]
    if len(empty):
        raise pipeline.LabError("flow features are mostly empty, check the collected columns: "
                                + ", ".join(f"{k} {v:.0%}" for k, v in empty.items()))
    return float(share.min())


def _costs(panel: Panel, slippage_ticks: int | None = None):
    market = load_market("kr")
    if slippage_ticks is not None:
        market = replace(market, slippage_ticks=slippage_ticks)
    return pipeline._cost_model(market, panel.meta)


def _scores(panel: Panel, flows: dict, horizon: int, start: date, end: date,
            listed_only: bool = True, kind: str = "flow") -> pd.Series:
    """Walk-forward scores of the eligible rows in [start, end]; `kind`: flow | price |
    noshort (flow without the short-selling features). Training starts at TRAIN[0]."""
    mask = data.eligible(panel, listed_only)
    mask.loc[(mask.index < pd.Timestamp(TRAIN[0])) | (mask.index > pd.Timestamp(end))] = False
    X = features.price_features(panel, mask)
    if kind != "price":
        extra = features.flow_features(panel, flows, mask)
        if kind == "noshort":
            extra = extra.drop(columns=features.SHORT_FEATURES)
        X = X.join(extra)
    y = features.label(panel, mask, horizon)
    return model.walk_forward(X, y, panel.close.index, start, end, horizon)


def _account(scores, panel, horizon, exit, end, account=simulate.SIGNAL, ticks=None) -> dict:
    """Aggregate figures of one simulated account (no symbols, no prices)."""
    result = simulate.run(scores, panel, _costs(panel, ticks), account, horizon, exit, end=end)
    if result.equity.empty:
        raise pipeline.LabError("the account never traded: check the stored data")
    return _figures(result, account.capital)


def _figures(result, capital: float) -> dict:
    equity = result.equity.astype(float)
    full = np.concatenate([[capital], equity.to_numpy()])
    returns = pd.Series(full[1:] / full[:-1] - 1, index=equity.index)
    total = float(full[-1] / capital - 1)
    pnl = result.fills["net_pnl"].to_numpy(dtype=float)
    ended = result.fills["exit_reason"].eq("data_end").to_numpy()
    removed = load_lab().criteria.top_removed_n
    return {"returns": returns, "total": total, "annual": _annual(total, len(returns)),
            "sharpe": sharpe(returns.to_numpy()), "mdd": max_drawdown(pd.Series(full)),
            "n_trades": int(len(pnl)), "profit_factor": profit_factor(pnl),
            "top_removed": float(profit_without_top(pnl, removed)),
            # sold at the last bar with hindsight (delisting): shown so its weight is visible
            "n_data_end": int(ended.sum()), "data_end_pnl": float(pnl[ended].sum())}


def _annual(total: float, days: int) -> float:
    return float((1 + total) ** (252 / days) - 1) if days and total > -1 else float("nan")


def _index_returns(days: pd.DatetimeIndex) -> pd.Series:
    """KODEX200 bought at the open of the first day and held to the last close."""
    bars = load_bars("kr", INDEX_SYMBOL)
    if bars is None:
        raise pipeline.LabError("KODEX200 has no stored prices")
    bars = bars.loc[bars.index <= pd.Timestamp(data.CUTOFF)].reindex(days)
    close = bars["close"].ffill()
    previous = close.shift(1)
    previous.iloc[0] = bars["open"].iloc[0]
    return (close / previous - 1).fillna(0.0)


def _equal_weight_returns(panel: Panel, days: pd.DatetimeIndex) -> pd.Series:
    """The eligible symbols held in equal weights, without costs (same survivorship bias)."""
    mask = data.eligible(panel)
    daily = panel.close.pct_change(fill_method=None)[mask.columns]
    held = mask.shift(1, fill_value=False).astype(bool)
    return daily.where(held).mean(axis=1).reindex(days).fillna(0.0)


def _total(returns: pd.Series) -> float:
    return float((1 + returns).prod() - 1)


def bias_haircut(listed_annual: float, full_annual: float) -> float:
    return max(0.0, listed_annual - full_annual)


def judge(m: dict) -> dict:
    """The pass rules; a NaN figure fails its rule."""
    c = load_lab().criteria
    return {
        "beats_price": bool(m["flow_total"] > m["price_total"] and m["diff_t"] >= c.t_min),
        "beats_index": bool(m["flow_annual"] - m["bias"] > m["index_annual"]),
        "profit_factor": bool(m["profit_factor"] >= c.pf_min),
        "mdd": bool(m["mdd"] <= c.mdd_max),
        "min_trades": bool(m["n_trades"] >= c.min_trades),
        "top_removed": bool(m["top_removed"] > 0),
    }


def _plain(figures: dict) -> dict:
    return {k: v for k, v in figures.items() if k != "returns"}


def select() -> dict:
    """Run the four settings on the train period and record them; return the best."""
    if _rows("validate"):
        raise pipeline.LabError("the flow model was already validated: no more selection")
    panel, flows = data.load_research()
    panel = panel.slice(date.min.replace(year=1900), TRAIN[1])
    flows = {s: f.loc[f.index <= pd.Timestamp(TRAIN[1])] for s, f in flows.items()}
    coverage = _flow_coverage(panel, flows)
    scores: dict[int, pd.Series] = {}
    results, lines = [], []
    for horizon, exit in VARIANTS:
        if horizon not in scores:
            scores[horizon] = _scores(panel, flows, horizon, TRAIN_PREDICT_FROM, TRAIN[1])
        got = _plain(_account(scores[horizon], panel, horizon, exit, TRAIN[1]))
        results.append({"horizon": horizon, "exit": exit, **got})
        lines.append(ExperimentLog.format_row(
            "flows", "kr", "flows", f"flows:{horizon}-{exit}",
            {"horizon": horizon, "exit": exit}, "screen",
            (TRAIN_PREDICT_FROM.isoformat(), TRAIN[1].isoformat()),
            {**got, "min_flow_feature_share": coverage}))
    ExperimentLog(log_path()).append_lines(lines)
    return {**_best(results), "variants": results}


def _best(results: list[dict]) -> dict:
    return max(results, key=lambda r: -math.inf if math.isnan(r["sharpe"]) else r["sharpe"])


def _chosen() -> tuple[int, str]:
    latest = {r["rule_id"]: {**r["params"], **r["metrics"]} for r in _rows("screen")}
    if len(latest) != len(VARIANTS):
        raise pipeline.LabError("run `lab flows-select` first")
    best = _best(list(latest.values()))
    return int(best["horizon"]), best["exit"]


def validate() -> dict:
    """The one judgement on the valid period; writes the report and the log row."""
    if _rows("validate"):
        raise pipeline.LabError("the flow model is validated once; see the report")
    horizon, exit = _chosen()
    panel, flows = data.load_research()
    start, end = VALID

    def scored(**kw):
        return _scores(panel, flows, horizon, start, end, **kw)

    flow_scores, price_scores = scored(), scored(kind="price")

    def account(s, **kw):
        return _account(s, panel, horizon, exit, end, **kw)

    flow, price = account(flow_scores), account(price_scores)
    full = account(scored(listed_only=False, kind="price"))
    noshort = account(scored(kind="noshort"))
    slipped = account(flow_scores, ticks=2)
    small_flow = account(flow_scores, account=simulate.SMALL)
    small_price = account(price_scores, account=simulate.SMALL)

    days = flow["returns"].index
    index_returns = _index_returns(days)
    equal_returns = _equal_weight_returns(panel, days)
    difference = flow["returns"] - price["returns"].reindex(days).fillna(0.0)
    m = {"flow_total": flow["total"], "price_total": price["total"],
         "diff_t": t_stat(difference.to_numpy()), "flow_annual": flow["annual"],
         "bias": bias_haircut(price["annual"], full["annual"]),
         "index_annual": _annual(_total(index_returns), len(days)),
         "profit_factor": flow["profit_factor"], "mdd": flow["mdd"],
         "n_trades": flow["n_trades"], "top_removed": flow["top_removed"]}
    checks = judge(m)
    accounts = {"수급 모델": flow, "가격 모델": price, "가격 모델(상장폐지 포함)": full,
                "수급 모델(공매도 특징 제외)": noshort, "수급 모델(슬리피지 2호가)": slipped,
                "소액 계좌 수급 모델": small_flow, "소액 계좌 가격 모델": small_price}
    plain = {"index_total": _total(index_returns), "equal_total": _total(equal_returns)}
    segments = [[_total(r.iloc[i:i + SEGMENT_DAYS]) for r in
                 (flow["returns"], price["returns"].reindex(days).fillna(0.0), index_returns)]
                + [days[i].date(), days[min(i + SEGMENT_DAYS, len(days)) - 1].date()]
                for i in range(0, len(days), SEGMENT_DAYS)]
    out = {"horizon": horizon, "exit": exit, "passed": all(checks.values()), "checks": checks,
           **m, **plain, "accounts": {k: _plain(v) for k, v in accounts.items()}}
    # serialize first: nothing is written unless the row that blocks a second run can be
    row = ExperimentLog.format_row(
        "flows", "kr", "flows", f"flows:{horizon}-{exit}",
        {"horizon": horizon, "exit": exit}, "validate",
        (start.isoformat(), end.isoformat()), out)
    ExperimentLog(log_path()).append_lines([row])
    report_path().write_text(_report(out, segments), encoding="utf-8")
    return out


def _pct(v: float) -> str:
    return "-" if v is None or math.isnan(v) else f"{v * 100:.1f}%"


def _num(v: float) -> str:
    return "-" if v is None or math.isnan(v) else f"{v:.2f}"


def _report(out: dict, segments: list) -> str:
    exit_name = "기간 매도" if out["exit"] == "time" else "−3% 손절 / +6% 익절"
    verdict = "합격" if out["passed"] else "불합격"
    ok = out["checks"]

    def mark(name):
        return "통과" if ok[name] else "실패"

    lines = [
        f"# 수급 순위 모델 검증: **{verdict}**",
        "",
        f"검증 기간 {VALID[0]} ~ {VALID[1]}. 설정(학습 기간에서 선택): "
        f"보유 {out['horizon']}거래일, {exit_name}. 비용 포함.",
        "",
        "## 합격 기준",
        "| 기준 | 값 | 판정 |",
        "|---|---|---|",
        f"| 가격 모델보다 수익이 높고 일간 차이 t ≥ 2 | {_pct(out['flow_total'])} 대 "
        f"{_pct(out['price_total'])}, t {_num(out['diff_t'])} | {mark('beats_price')} |",
        f"| 연환산 − 생존 편향 추정 > KODEX200 | {_pct(out['flow_annual'])} − "
        f"{_pct(out['bias'])} 대 {_pct(out['index_annual'])} | {mark('beats_index')} |",
        f"| 손익비 ≥ 1.2 | {_num(out['profit_factor'])} | {mark('profit_factor')} |",
        f"| 최대 낙폭 ≤ 15% | {_pct(out['mdd'])} | {mark('mdd')} |",
        f"| 거래 ≥ 100 | {out['n_trades']} | {mark('min_trades')} |",
        f"| 이익 상위 5건을 빼도 흑자 | {out['top_removed']:,.0f}원 | {mark('top_removed')} |",
        "",
        "## 계좌별 결과",
        "| 계좌 | 총수익 | 연환산 | 최대 낙폭 | 거래 | 손익비 | 자료 끝 청산(건, 손익) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, a in out["accounts"].items():
        lines.append(f"| {name} | {_pct(a['total'])} | {_pct(a['annual'])} | {_pct(a['mdd'])} "
                     f"| {a['n_trades']} | {_num(a['profit_factor'])} "
                     f"| {a['n_data_end']}건, {a['data_end_pnl']:,.0f}원 |")
    lines += [
        f"| KODEX200 보유 | {_pct(out['index_total'])} | {_pct(out['index_annual'])} | | | | |",
        f"| 대상 종목 동일비중(비용 없음) | {_pct(out['equal_total'])} | | | | | |",
        "",
        f"## {SEGMENT_DAYS}거래일 구간별 수익",
        "| 구간 | 수급 모델 | 가격 모델 | KODEX200 |",
        "|---|---|---|---|",
    ]
    for flow, price, index, first, last in segments:
        lines.append(f"| {first} ~ {last} | {_pct(flow)} | {_pct(price)} | {_pct(index)} |")
    lines += [
        "",
        "## 한계",
        "- 생존 편향: 수급 자료는 상장폐지 종목이 없다. 위 추정치는 가격 모델로만 잰 것이다.",
        "- 검증 구간은 다른 가격 규칙 검증에도 쓴 자료다.",
        "- 상장폐지로 가격이 끊긴 종목은 마지막 봉에서 팔린 것으로 친다(자료 끝 청산). 정리매매 "
        "폭락이 자료에 없으면 생존 편향 추정이 실제보다 작다.",
        "- 설정은 수급 모델의 학습 성적으로 골라 가격 모델에는 그만큼 불리할 수 있다.",
        "- 공매도 금지 기간(2020-04~2021-04, 2023-11 이후)이 학습·검증에 걸쳐 있다.",
        "- 오래된 수급 행은 나중에 갱신된 것이라 당시 값과 같은지 확인할 수 없다.",
        "- 소액 계좌의 가격 제한은 분할 반영 가격 기준이라 과거 시점에는 부정확하다.",
        "- 불합격이어도 설정이나 특징을 바꿔 다시 판정하지 않는다.",
        "",
    ]
    return "\n".join(lines)
