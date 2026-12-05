"""Ranking stocks by their annual financial statements (profitability, safety, growth).
Settings and pass rules are fixed in docs/superpowers/specs/2026-12-05-more-study-design.md
(step 3). No valuation ratios: there is no historical market cap."""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from autotrade import pipeline
from autotrade.config import load_lab
from autotrade.data.store import data_root, load_meta, load_panel, write_parquet_atomic
from autotrade.flows import data, evaluate, features, model
from autotrade.types import Panel
from autotrade.validate.experiments import ExperimentLog
from autotrade.validate.stats import t_stat

YEARS = range(2015, 2024)
ACCOUNTS = {"매출액": "revenue", "영업이익": "op_income", "당기순이익": "net_income",
            "자산총계": "assets", "부채총계": "liabilities", "자본총계": "equity"}
WITH_PREVIOUS = ("revenue", "op_income")
BATCH = 100                         # corporations per DART call
STALE_DAYS = 450                    # calendar days after filing a statement is used
QUALITY = ["roe", "roa", "margin", "debt"]
GROWTH = ["sales_growth", "op_growth", "ret_250"]
FINANCIALS = QUALITY + ["sales_growth", "op_growth"]
LOWER_IS_BETTER = ("debt",)
SETTINGS = ("quality", "growth", "quality_growth", "model")
HORIZON = 60
MODEL_FROM = date(2016, 7, 1)
SELECT_FROM = date(2018, 1, 1)
MIN_TRADES = 60
MIN_COVERED = 0.5                   # share of eligible stock-days with all six figures
CHECKS = ("beats_index", "profit_factor", "mdd", "min_trades", "top_removed")


# ---------------------------------------------------------------- collection and storage
def financials_path() -> Path:
    return data_root() / "kr" / "financials.parquet"


def save(table: pd.DataFrame, path: Path | None = None) -> None:
    write_parquet_atomic(table.reset_index(drop=True), path or financials_path())


def load() -> pd.DataFrame:
    if not financials_path().exists():
        raise pipeline.LabError("no financial statements stored: run `lab collect-financials`")
    return pd.read_parquet(financials_path())


def _amount(text) -> float:
    try:
        return float(str(text).replace(",", "").strip())
    except ValueError:
        return float("nan")


def _parse(rows: list[dict], symbol_of: dict[str, str], year: int) -> list[dict]:
    by_corp: dict[str, list[dict]] = {}
    for r in rows:
        by_corp.setdefault(r["corp_code"], []).append(r)
    out = []
    for corp, items in by_corp.items():
        consolidated = [r for r in items if r.get("fs_div") == "CFS"]
        use = consolidated or [r for r in items if r.get("fs_div") == "OFS"]
        if not use:
            continue
        rec = {"symbol": symbol_of[corp], "year": year, "fs": use[0]["fs_div"],
               "rcept_date": pd.Timestamp(str(use[0]["rcept_no"])[:8])}
        for column in ACCOUNTS.values():
            rec[column] = float("nan")
            if column in WITH_PREVIOUS:
                rec[f"{column}_prev"] = float("nan")
        seen = set()
        for r in sorted(use, key=lambda r: int(r.get("ord") or 0)):
            name = str(r.get("account_nm", "")).split("(")[0].strip()
            column = ACCOUNTS.get(name)
            if column is None or column in seen:
                continue
            seen.add(column)
            rec[column] = _amount(r.get("thstrm_amount"))
            if column in WITH_PREVIOUS:
                rec[f"{column}_prev"] = _amount(r.get("frmtrm_amount"))
        out.append(rec)
    return out


def collect(client, symbols: list[str], years=YEARS, progress=None,
            path: Path | None = None) -> dict:
    """Annual main accounts of `symbols` (delisted ones included) from DART, stored."""
    codes = client.corp_codes()
    codes = codes[codes["stock_code"].isin(set(symbols))]
    symbol_of = dict(zip(codes["corp_code"], codes["stock_code"]))
    corps = sorted(symbol_of)
    records: list[dict] = []
    for year in years:
        for i in range(0, len(corps), BATCH):
            records += _parse(client.multi_accounts(corps[i:i + BATCH], year), symbol_of, year)
        if progress:
            progress(year, len(records))
    if not records:
        raise pipeline.LabError("DART returned no financial statements")
    save(pd.DataFrame(records).sort_values(["symbol", "year"]), path)
    return {"symbols": len({r["symbol"] for r in records}), "rows": len(records)}


# ---------------------------------------------------------------- point-in-time factors
def _ratios(t: pd.DataFrame) -> pd.DataFrame:
    def over(top, bottom, positive=True):
        return top / bottom.where(bottom > 0 if positive else bottom != 0)

    return pd.DataFrame({
        "roe": over(t["net_income"], t["equity"]),
        "roa": over(t["op_income"], t["assets"]),
        "margin": over(t["op_income"], t["revenue"]),
        "debt": over(t["liabilities"], t["assets"]),
        "sales_growth": over(t["revenue"] - t["revenue_prev"], t["revenue_prev"].abs()),
        "op_growth": over(t["op_income"] - t["op_income_prev"], t["op_income_prev"].abs()),
    }, index=t.index)


def factors(table: pd.DataFrame, dates: pd.DatetimeIndex,
            symbols: list[str]) -> dict[str, pd.DataFrame]:
    """{factor: date x symbol}. A statement is used from the trading day after its filing
    date for STALE_DAYS; a later filing of an older year never replaces a newer year."""
    wide = {name: np.full((len(dates), len(symbols)), np.nan) for name in FINANCIALS}
    column = {s: j for j, s in enumerate(symbols)}
    ratios = pd.concat([table, _ratios(table)], axis=1)
    for symbol, group in ratios.groupby("symbol"):
        j = column.get(symbol)
        if j is None:
            continue
        newest = -1
        for r in group.sort_values(["rcept_date", "year"]).to_dict("records"):
            if r["year"] < newest:
                continue
            newest = r["year"]
            start = dates.searchsorted(r["rcept_date"], side="right")
            stop = dates.searchsorted(r["rcept_date"] + pd.Timedelta(days=STALE_DAYS),
                                      side="right")
            for name in FINANCIALS:
                wide[name][start:stop, j] = r[name]          # a newer filing overwrites
    return {name: pd.DataFrame(v, index=dates, columns=symbols) for name, v in wide.items()}


def rank_scores(values: dict[str, pd.DataFrame], mask: pd.DataFrame,
                names: list[str]) -> pd.Series:
    """Mean of the day's percentile ranks among the rows that have every input."""
    complete = mask.copy()
    for name in names:
        complete &= values[name].reindex_like(mask).notna()
    total = 0
    for name in names:
        frame = values[name].reindex_like(mask).where(complete)
        total = total + frame.rank(axis=1, pct=True, ascending=name not in LOWER_IS_BETTER)
    out = (total / len(names)).where(complete).stack().dropna()
    out.index.names = ["date", "symbol"]
    return out


# ---------------------------------------------------------------- study
def log_path() -> Path:
    return pipeline.research_root() / "fundamentals-experiments.jsonl"


def report_path() -> Path:
    return pipeline.research_root() / "fundamentals-report-kr.md"


def _rows(stage: str) -> list[dict]:
    if not log_path().exists():
        return []
    lines = log_path().read_text(encoding="utf-8").splitlines()
    return [r for r in map(json.loads, filter(str.strip, lines)) if r["stage"] == stage]


def _inputs(end: date) -> tuple[Panel, dict[str, pd.DataFrame], pd.DataFrame, float]:
    """(panel, factors incl. ret_250, mask of rows with all six figures, covered share),
    everything dated <= end."""
    lab = load_lab()
    panel = load_panel("kr", data.stock_symbols(), lab.history_start, end)
    table = load()
    table = table[table["rcept_date"] <= pd.Timestamp(end)]
    values = factors(table, panel.close.index, list(panel.close.columns))
    values["ret_250"] = panel.close / panel.close.shift(250) - 1
    eligible = data.eligible(panel, listed_only=False)
    complete = eligible.copy()
    for name in FINANCIALS:
        complete &= values[name][eligible.columns].notna()
    start = pd.Timestamp(SELECT_FROM)
    covered = float(complete.loc[start:].to_numpy().sum()
                    / max(eligible.loc[start:].to_numpy().sum(), 1))
    if not covered >= MIN_COVERED:
        raise pipeline.LabError(f"only {covered:.0%} of the eligible stock-days have financial "
                                "figures: check `lab collect-financials`")
    return panel, values, complete, covered


def _scores(setting: str, panel: Panel, values: dict, mask: pd.DataFrame, start: date,
            end: date) -> pd.Series:
    names = {"quality": QUALITY, "growth": GROWTH, "quality_growth": QUALITY + GROWTH}
    if setting != "model":
        out = rank_scores(values, mask, names[setting])
        day = out.index.get_level_values("date")
        return out[(day >= pd.Timestamp(start)) & (day <= pd.Timestamp(end))]
    use = mask.copy()
    use.loc[use.index < pd.Timestamp(MODEL_FROM)] = False
    X = features.price_features(panel, use)
    stacked = {}
    row = panel.close.index.get_indexer(X.index.get_level_values("date"))
    col = panel.close.columns.get_indexer(X.index.get_level_values("symbol"))
    for name in FINANCIALS:
        stacked[name] = values[name].to_numpy(dtype=np.float32)[row, col]
    X = X.join(pd.DataFrame(stacked, index=X.index))
    y = features.label(panel, use, HORIZON)
    return model.walk_forward(X, y, panel.close.index, start, end, HORIZON)


def _account(scores: pd.Series, panel: Panel, end: date) -> dict:
    return evaluate._account(scores, panel, HORIZON, "time", end)


def select() -> dict:
    """Run the four settings on the train period and record them; return the best."""
    if _rows("validate"):
        raise pipeline.LabError("this study was already validated: no more selection")
    end = evaluate.TRAIN[1]
    panel, values, mask, covered = _inputs(end)
    results, lines = [], []
    for setting in SETTINGS:
        got = evaluate._plain(_account(_scores(setting, panel, values, mask, SELECT_FROM, end),
                                       panel, end))
        results.append({"setting": setting, **got})
        lines.append(ExperimentLog.format_row(
            "fundamentals", "kr", "fundamentals", f"fundamentals:{setting}",
            {"setting": setting}, "screen", (SELECT_FROM.isoformat(), end.isoformat()),
            {**got, "covered": covered}))
    ExperimentLog(log_path()).append_lines(lines)
    return {**evaluate._best(results), "variants": results, "covered": covered}


def judge(m: dict) -> dict:
    c = load_lab().criteria
    return {
        "beats_index": bool(m["annual"] > m["index_annual"]),
        "profit_factor": bool(m["profit_factor"] >= c.pf_min),
        "mdd": bool(m["mdd"] <= c.mdd_max),
        "min_trades": bool(m["n_trades"] >= MIN_TRADES),
        "top_removed": bool(m["top_removed"] > 0),
    }


def validate() -> dict:
    """The one judgement on the valid period; writes the log row and the report."""
    if _rows("validate"):
        raise pipeline.LabError("this study is validated once; see the report")
    latest = {r["params"]["setting"]: {**r["params"], **r["metrics"]} for r in _rows("screen")}
    if set(latest) != set(SETTINGS):
        raise pipeline.LabError("run `lab fundamentals-select` first")
    setting = evaluate._best([latest[s] for s in SETTINGS])["setting"]
    start, end = evaluate.VALID
    panel, values, mask, covered = _inputs(end)
    got = _account(_scores(setting, panel, values, mask, start, end), panel, end)
    days = got["returns"].index
    index = evaluate._index_returns(days)
    index_total = evaluate._total(index)
    m = {**evaluate._plain(got), "index_total": index_total,
         "index_annual": evaluate._annual(index_total, len(days)),
         "diff_t": t_stat((got["returns"] - index).to_numpy())}
    checks = judge(m)
    out = {"setting": setting, "passed": all(checks.values()), "checks": checks,
           "covered": covered, **m}
    row = ExperimentLog.format_row(
        "fundamentals", "kr", "fundamentals", f"fundamentals:{setting}", {"setting": setting},
        "validate", (start.isoformat(), end.isoformat()), out)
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
    t = "-" if math.isnan(out["diff_t"]) else num(out["diff_t"])
    lines = [
        f"# 재무 자료 순위 검증: **{'합격' if out['passed'] else '불합격'}**", "",
        f"검증 기간 {start} ~ {end}. 학습 기간에서 고른 설정: `{out['setting']}`, "
        f"{HORIZON}거래일 보유, 500만원 모의 계좌, 비용 포함.", "",
        "| 기준 | 값 | 판정 |", "|---|---|---|",
        f"| 연환산 > KODEX200 | {pct(out['annual'])} 대 {pct(out['index_annual'])} "
        f"(일간 차이 t {t}) | {mark('beats_index')} |",
        f"| 손익비 ≥ 1.2 | {num(out['profit_factor'])} | {mark('profit_factor')} |",
        f"| 최대 낙폭 ≤ 15% | {pct(out['mdd'])} | {mark('mdd')} |",
        f"| 거래 ≥ {MIN_TRADES} | {out['n_trades']} | {mark('min_trades')} |",
        f"| 이익 상위 5건 제외 흑자 | {out['top_removed']:,.0f}원 | {mark('top_removed')} |", "",
        f"총수익 {pct(out['total'])} (KODEX200 {pct(out['index_total'])}). "
        f"재무 값이 있는 대상 비율 {out['covered']:.0%}. 자료 끝 청산 {out['n_data_end']}건"
        f"({out['data_end_pnl']:,.0f}원).", "",
        "## 학습 기간 4개 설정", "", "| 설정 | 총수익 | 연환산 | 최대 낙폭 | 거래 | 샤프 |",
        "|---|---|---|---|---|---|",
    ]
    for r in screens[-len(SETTINGS):]:
        m = r["metrics"]
        lines.append(f"| {r['params']['setting']} | {pct(m['total'])} | {pct(m['annual'])} "
                     f"| {pct(m['mdd'])} | {m['n_trades']} | {num(m['sharpe'])} |")
    lines += [
        "", "## 한계",
        "- 과거 시가총액이 없어 PER·PBR 같은 가치 지표는 시험하지 않았다.",
        "- 정정 공시는 최신본만 남아 값이 바뀌었을 수 있고, 정정일 전에는 그 해 자료가 없는 것으로 "
        "친다(나중에 정정할 회사가 그동안 빠지는 셈이다).",
        "- 재무 6개가 모두 있는 종목만 대상이라 자본잠식·매출 0 종목은 모든 설정에서 빠진다.",
        "- 검증 구간은 다른 시험에도 여러 번 쓴 자료다. 통과해도 약한 증거다.",
        "- 상장폐지 직전 폭락이 가격 자료에 없으면 실제보다 좋게 나온다.",
        "- 불합격이어도 설정을 바꿔 다시 판정하지 않는다.", "",
    ]
    return "\n".join(lines)
