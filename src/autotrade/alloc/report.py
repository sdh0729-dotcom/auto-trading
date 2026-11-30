"""`lab alloc report`: research/alloc-report-{market}.md, built from the experiments log.

Sources (all read only): the alloc period record (the current valid period), the
`alloc_validate` rows of the latest run on it (final.latest_validate, the same "latest" as
verify --final), every alloc `final` row of the market (each shown with its own period),
config/alloc/{market}.yaml (alphas for the row order, target_vol) and criteria.pbo_max.
No price file is read.

Only metric keys named here are ever rendered, so nothing else a log row may carry reaches
the (public) report. Every finding sentence is computed from the rows. The output depends
on the inputs only (no clock, no row order), and the report file is overwritten.

LabError (nothing written) when there is no period record or latest run, when the record
counts a later run than the log holds, or when the run is not exactly one row per
setting x variant with one upper_tol.
"""
from __future__ import annotations

import math
from pathlib import Path

from autotrade import pipeline
from autotrade.alloc import record as rec_mod
from autotrade.alloc.calibrate import CALIBRATIONS
from autotrade.alloc.config import load_alloc_config
from autotrade.alloc.final import DECISION_VARIANT, SURVIVORSHIP, latest_validate
from autotrade.alloc.models import MODELS
from autotrade.alloc.run import PBO_SPLITS, VARIANTS, setting_id
from autotrade.config import load_lab
from autotrade.validate.experiments import ExperimentLog
from autotrade.validate.periods import PeriodError

VARIANT_NAMES = tuple(v for v, _ in VARIANTS)
CALIBRATED = tuple(m for m in CALIBRATIONS if m != "none")
BENCHMARKS = (("SPY", "spy_"), ("60/40", "b6040_"))
TIE = 1e-12


def report_path(market: str) -> Path:
    return pipeline.research_root() / f"alloc-report-{market}.md"


# ------------------------------------------------------------------ formatting
def _num(v) -> float:
    """A logged metric as float; NaN for None / missing / non-numeric."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return math.nan
    return f if math.isfinite(f) else math.nan


def _f(v, digits: int = 3) -> str:
    f = _num(v)
    return "-" if math.isnan(f) else f"{f:.{digits}f}"


def _signed(v, digits: int = 3) -> str:
    f = _num(v)
    return "-" if math.isnan(f) else f"{f:+.{digits}f}"


def _metric(m: dict, key: str) -> str:
    return _f(m.get(key), 4 if key.endswith("cvar95") else 3)


def _verdict(v) -> str:
    return "yes" if v is True else "no" if v is False else "unknown"


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"
    return [line(head), "|" + "---|" * len(head), *[line(r) for r in rows], ""]


def _mean(values) -> float:
    ok = [v for v in values if not math.isnan(v)]
    return sum(ok) / len(ok) if ok else math.nan


def _compare(pairs) -> tuple[int, int, int, int]:
    """(a < b, tied, a > b, not comparable) over the (a, b) pairs."""
    lower = equal = higher = na = 0
    for a, b in pairs:
        if math.isnan(a) or math.isnan(b):
            na += 1
        elif abs(a - b) <= TIE:
            equal += 1
        elif a < b:
            lower += 1
        else:
            higher += 1
    return lower, equal, higher, na


# ------------------------------------------------------------------ inputs
def _load(market: str) -> dict:
    pipeline._check_market(market)
    cfg = load_alloc_config(market)
    try:
        rec = rec_mod.alloc_record(market)
    except PeriodError as e:
        raise pipeline.LabError(str(e)) from e
    v0, v1 = rec.periods.valid
    latest = latest_validate(market, (v0.isoformat(), v1.isoformat()))
    if latest.empty:
        raise pipeline.LabError(f"no `lab alloc validate` run on the current valid period "
                                f"{v0}~{v1} in the experiments log: run `lab alloc validate`")
    runs = int(latest["metrics"].iloc[0]["validate_runs"])
    if runs != rec.validate_runs:
        raise pipeline.LabError(f"the alloc record counts {rec.validate_runs} validate runs "
                                f"but the latest logged run is run {runs}: its rows are "
                                "missing, re-run `lab alloc validate`")
    rows, rule_ids, tols = {}, {}, set()
    for r in latest.to_dict("records"):
        p = r["params"]
        key = (p["model"], p["method"], float(p["alpha"]), p["variant"])
        if key in rows:
            raise pipeline.LabError(f"the latest validate run has two rows for {key}")
        rows[key], rule_ids[key] = r["metrics"], r["rule_id"]
        tols.add(float(p["upper_tol"]))          # may be inf (no check)
    expected = {(m, c, a, v) for m in MODELS for c in CALIBRATIONS for a in cfg.alphas
                for v in VARIANT_NAMES}
    if set(rows) != expected:
        raise pipeline.LabError(f"the latest validate run is not one row per setting x "
                                f"variant ({len(set(rows) & expected)} of {len(expected)} "
                                f"present, {len(set(rows) - expected)} unexpected): re-run "
                                "`lab alloc validate`")
    if len(tols) != 1:
        raise pipeline.LabError("the latest validate run logs more than one upper_tol")
    log = ExperimentLog(pipeline.experiments_path()).rows("alloc", market)
    return {"cfg": cfg, "rec": rec, "runs": runs, "rows": rows, "rule_ids": rule_ids,
            "u_tol": tols.pop(), "final": log[log["stage"] == "final"].to_dict("records"),
            "pbo_max": float(load_lab().criteria.pbo_max)}


def _cells(d: dict) -> list[tuple[str, float]]:
    """(model, alpha) in report order."""
    return [(m, a) for m in MODELS for a in d["cfg"].alphas]


def _candidates(d: dict) -> list[tuple[str, str, float]]:
    return [(m, c, a) for m, a in _cells(d) for c in CALIBRATED]


# ------------------------------------------------------------------ sections
def _header(market: str, d: dict) -> list[str]:
    rec, u = d["rec"], d["u_tol"]
    (t0, t1), (v0, v1), (s0, s1) = rec.periods.train, rec.periods.valid, rec.periods.sealed
    target = d["cfg"].target_vol
    check = ("U = inf (상한 점검 없음)" if math.isinf(u)
             else f"U = {u:g} (상한 포트폴리오 변동성 허용치 = U × 목표 {target:.0%})")
    return [
        f"# 자산배분 연구 보고서 ({market})", "",
        "시장 국면에 적응하는 변동성 예측 상한 보정과 목표변동성 자산배분의 결과입니다. 실험 기록"
        "(`research/experiments.jsonl`)에서 `lab alloc report`가 만들었고, 지표만 싣습니다"
        "(시세·비중·보유 내역 없음). 표의 `-`는 값이 없거나 계산할 수 없다는 뜻입니다.", "",
        "## 실행 조건", "",
        f"- 학습(train) {t0} ~ {t1} | 검증(valid) {v0} ~ {v1} | 봉인(sealed) {s0} ~ {s1} | "
        f"데이터 마감 {rec.data_cutoff}",
        f"- 사용한 실행: 현재 검증 기간의 가장 최근 `alloc_validate` — 검증 기간에 validate 실행 "
        f"{d['runs']}회 중 마지막" + (" (여러 번 실행했으므로 검증 숫자는 그만큼 낙관적일 수 "
                                  "있습니다)" if d["runs"] > 1 else ""),
        f"- 모형: {', '.join(MODELS)} | 보정: {', '.join(CALIBRATIONS)} (`none`은 무보정 비교 기준) "
        f"| α: {', '.join(f'{a:.2f}' for a in d['cfg'].alphas)}",
        "- 변형: `with_stocks`(ETF + 개별 주식, 판정 기준), `etf_only`(ETF만, 병행 보고)",
        f"- 배분: 점예측 역변동성 비중을 목표변동성 {target:.0%}에 맞추고, 보정 상한으로 점검합니다. "
        f"{check}.",
        "- U 선택: 사용자가 학습 기간에서 U ∈ {1.25, 1.5, 2.0, ∞}를 비교해 하나를 고르고 검증 기간을 "
        "열기 전에 고정했습니다. 설정 후보가 아니므로 PBO에는 이 선택이 반영되지 않습니다.",
        "- regime h: 국면 가중의 대역폭 h는 학습 기간 안에서(in-sample) coverage가 목표에 가장 "
        "가깝게 고른 값이며, 검증·봉인 기간에는 고정합니다. 학습 기간의 regime 성적은 그만큼 "
        "낙관적입니다.", ""]


def _q1(d: dict) -> list[str]:
    rows = d["rows"]
    out = ["## 질문 1. 보정한 상한은 목표 coverage를 지키는가, 폭은 얼마인가", "",
           "- `coverage`: 실현 변동성이 상한 이하인 비율(목표 α). `coverage_gap` = coverage − α.",
           "- `mean_width`: 상한 − 점예측의 평균(연율 변동성 단위).",
           "- `two_sided_coverage`, `two_sided_width`: 양측 구간의 coverage(보정 방식의 목표 α)와 "
           "폭. `none`의 양측 구간은 모형 상한을 점예측에 대칭으로 접은 것이라 α를 목표로 보정한 "
           "구간이 아닙니다.",
           "- `fallback`: 모형 대신 대체 모형 값을 쓴 표본 수.", ""]
    for v in VARIANT_NAMES:
        out += [f"### {v}", ""]
        body = []
        for m, a in _cells(d):
            for c in CALIBRATIONS:
                x = rows[(m, c, a, v)]
                body.append([m, c, f"{a:.2f}", _f(x.get("n"), 0), _f(x.get("coverage")),
                             _signed(x.get("coverage_gap")), _f(x.get("mean_width")),
                             _f(x.get("two_sided_coverage")), _f(x.get("two_sided_width")),
                             _f(x.get("fallback"), 0)])
        out += _table(["model", "method", "α", "n", "coverage", "coverage_gap", "mean_width",
                       "two_sided_coverage", "two_sided_width", "fallback"], body)

        gap = {(m, c, a): abs(_num(rows[(m, c, a, v)].get("coverage_gap")))
               for m, a in _cells(d) for c in CALIBRATIONS}
        common = [(m, a) for m, a in _cells(d)
                  if not any(math.isnan(gap[(m, c, a)]) for c in CALIBRATIONS)]
        mean_gap, summary = {}, []
        for c in CALIBRATIONS:
            xs = [(rows[(m, c, a, v)], a) for m, a in common]
            mean_gap[c] = _mean(gap[(m, c, a)] for m, a in common)
            summary.append([
                c, _f(mean_gap[c]),
                _signed(_mean(_num(x.get("coverage_gap")) for x, _ in xs)),
                _f(_mean(_num(x.get("mean_width")) for x, _ in xs)),
                _f(_mean(abs(_num(x.get("two_sided_coverage")) - a) for x, a in xs)),
                _f(_mean(_num(x.get("two_sided_width")) for x, _ in xs))])
        out += [f"보정 방식별 평균 ({v}, 네 방식 모두 값이 있는 {len(common)}칸 = model × α):", ""]
        out += _table(["method", "평균 |coverage_gap|", "평균 coverage_gap", "평균 mean_width",
                       "평균 |two_sided_coverage − α|", "평균 two_sided_width"], summary)
        for c in CALIBRATED:
            near, same, far, na = _compare((gap[(m, c, a)], gap[(m, "none", a)])
                                           for m, a in _cells(d))
            narrow, eq, wide, _ = _compare(
                (_num(rows[(m, c, a, v)].get("mean_width")),
                 _num(rows[(m, "none", a, v)].get("mean_width"))) for m, a in _cells(d))
            out.append(f"- {c}: none보다 목표에 가까운 칸 {near}개, 같은 칸 {same}개, 먼 칸 {far}개"
                       + (f", 비교 불가 {na}칸" if na else "")
                       + f". mean_width는 none보다 좁은 칸 {narrow}개, 같은 칸 {eq}개, 넓은 칸 "
                         f"{wide}개.")
        if common:
            def listed(methods):
                return ", ".join(f"{c} {_f(mean_gap[c], 4)}" for c in methods) or "없음"
            better = [c for c in CALIBRATED if mean_gap[c] < mean_gap["none"] - TIE]
            rest = [c for c in CALIBRATED if c not in better]
            out.append(f"- 요약: 평균 |coverage_gap|(목표와의 거리)은 none "
                       f"{_f(mean_gap['none'], 4)}입니다. 이보다 작은 보정 방식: {listed(better)}. "
                       f"작지 않은 보정 방식: {listed(rest)}.")
        out.append("")
    return out


def _q2(d: dict) -> list[str]:
    rows = d["rows"]
    out = ["## 질문 2. 국면 가중 보정은 고변동 구간에서 도움이 되는가", "",
           "`coverage_high_vol`은 평가 구간 안에서 SPY 22일 실현변동성이 상위 20%인 주만 모은 "
           "coverage입니다(목표 α). 전체 표본의 약 5분의 1이라 표본이 작고, 기준이 구간 내 상대값이라 "
           "위기 수준의 변동성을 뜻하지는 않습니다. `regime`은 `time`의 시간 가중에 국면 유사도 가중을 "
           "곱한 것이므로, 국면 가중의 효과는 `time`과의 비교로 봅니다.", ""]
    for v in VARIANT_NAMES:
        out += [f"### {v}", ""]
        hv = {(m, c, a): _num(rows[(m, c, a, v)].get("coverage_high_vol"))
              for m, a in _cells(d) for c in CALIBRATIONS}
        body = []
        for m, a in _cells(d):
            reg = rows[(m, "regime", a, v)]
            body.append([m, f"{a:.2f}", *[_f(hv[(m, c, a)]) for c in CALIBRATIONS],
                         _f(reg.get("regime_h"), 1), _f(reg.get("regime_twc_rows"), 0)])
        out.append("coverage_high_vol (오른쪽 두 열은 regime 설정의 값: `regime_h`는 학습에서 고른 h, "
                   "`regime_twc_rows`는 국면 값이 없거나 유효 표본이 부족해 시간 가중으로 대신한 행 수이며 준비(warm-up) "
                   "구간의 행도 포함합니다):")
        out.append("")
        out += _table(["model", "α", *CALIBRATIONS, "regime_h", "regime_twc_rows"], body)

        dist = {k: abs(x - k[2]) for k, x in hv.items()}
        common = [(m, a) for m, a in _cells(d)
                  if not any(math.isnan(dist[(m, c, a)]) for c in CALIBRATIONS)]
        mean_dist = {c: _mean(dist[(m, c, a)] for m, a in common) for c in CALIBRATIONS}
        out += [f"보정 방식별 평균 ({v}, 네 방식 모두 값이 있는 {len(common)}칸):", ""]
        out += _table(["method", "평균 coverage_high_vol − α", "평균 |coverage_high_vol − α|"],
                      [[c, _signed(_mean(hv[(m, c, a)] - a for m, a in common)),
                        _f(mean_dist[c])] for c in CALIBRATIONS])
        counts = {}
        for other in ("time", "rolling", "none"):
            counts[other] = _compare((dist[(m, "regime", a)], dist[(m, other, a)])
                                     for m, a in _cells(d))
            near, same, far, na = counts[other]
            out.append(f"- regime이 {other}보다 목표에 가까운 칸 {near}개, 같은 칸 {same}개, 먼 칸 "
                       f"{far}개" + (f", 비교 불가 {na}칸" if na else "") + ".")
        near, _, far, _ = counts["time"]
        diff = mean_dist["regime"] - mean_dist["time"]
        if not common or (near + far == 0 and not abs(diff) > TIE):
            said = ("비교할 값이 없습니다" if not common
                    else "고변동 주의 coverage에서 regime과 time의 목표와의 거리는 차이가 없었습니다")
        elif near > far and diff < -TIE:
            said = "이 구간의 고변동 주에서는 regime이 time보다 목표에 가까웠습니다"
        elif far > near and diff > TIE:
            said = "이 구간의 고변동 주에서는 regime이 time보다 목표에서 더 멀었습니다"
        else:
            said = ("칸 수와 평균 거리가 같은 방향을 가리키지 않아, 국면 가중이 낫다거나 못하다고 "
                    "말할 수 없습니다")
        out += [f"- 요약: {said} (평균 거리 regime {_f(mean_dist['regime'], 4)}, time "
                f"{_f(mean_dist['time'], 4)}, 차이 regime − time {_signed(diff, 4)}). 통계적 유의성 "
                "검정은 하지 않았으므로 차이의 크기를 함께 보아야 합니다.", ""]
    return out


def _q3(d: dict) -> list[str]:
    rows, target = d["rows"], d["cfg"].target_vol
    cands = _candidates(d)
    out = ["## 질문 3. 보정은 자산배분에 도움이 되는가", "",
           f"- `exceed_rate`: 배분일 다음 5거래일의 실현 변동성(연율)이 {target:.0%}를 넘은 주의 비율.",
           "- `cvar95`: 일간 손실 하위 5%의 평균(클수록 나쁨). `mdd`: 최대 낙폭. `sharpe`: 현금성 자산"
           "(BIL) 초과수익 기준 연율. `cagr`: 연환산 수익률. `turnover`: 연환산 편도 회전율. "
           "`cash_share`: 평균 현금 비중.",
           "- 합격선: ① exceed_rate ≤ 1−α + 5%p(`pass_exceed`) ② mdd와 cvar95가 모두 SPY보다 "
           "작음(`pass_downside`) ③ sharpe ≥ SPY(`pass_sharpe`) ④ 같은 모형·α·변형의 `none`보다 "
           "exceed_rate가 낮음(`pass_beats_raw`). `pass_all`은 넷 모두입니다.",
           "- 보정의 기여는 `none` 쌍둥이와의 비교로 봅니다. SPY·60/40과의 비교에는 목표변동성 배분과 "
           "현금 비중 자체의 효과가 섞여 있습니다. 수익률·샤프는 비용 차감 후 값입니다.", ""]
    for v in VARIANT_NAMES:
        out += [f"### {v}", "", "#### 초과율: 보정 설정 대 none 쌍둥이", ""]
        body, pairs = [], []
        for m, c, a in cands:
            x, raw = rows[(m, c, a, v)], rows[(m, "none", a, v)]
            e, e0 = _num(x.get("exceed_rate")), _num(raw.get("exceed_rate"))
            pairs.append((e, e0))
            body.append([m, c, f"{a:.2f}", f"{1 - a + 0.05:.3f}", _f(e), _f(e0),
                         _signed(e - e0), _verdict(x.get("pass_exceed")),
                         _verdict(x.get("pass_beats_raw")), _f(x.get("check_bind_share"))])
        out += _table(["model", "method", "α", "한도", "exceed_rate", "none exceed_rate", "차이",
                       "pass_exceed", "pass_beats_raw", "check_bind_share"], body)
        out += ["`check_bind_share`는 상한 점검이 실제로 비중을 줄인 주의 비율입니다.", ""]

        summary = []
        for c in CALIBRATED:
            mine = [(rows[(m, c, a, v)], rows[(m, "none", a, v)]) for m, a in _cells(d)]
            lo, eq, hi, na = _compare((_num(x.get("exceed_rate")), _num(r.get("exceed_rate")))
                                      for x, r in mine)
            delta = [_signed(_mean(_num(x.get(k)) - _num(r.get(k)) for x, r in mine))
                     for k in ("exceed_rate", "sharpe", "cagr", "cash_share")]
            summary.append([c, lo, eq, hi, na, *delta,
                            sum(x.get("pass_all") is True for x, _ in mine)])
        out += ["보정 방식별 (none 쌍둥이 대비, 차이 = 보정 − none의 평균):", ""]
        out += _table(["method", "초과율 낮음", "같음", "높음", "비교 불가", "Δexceed_rate",
                       "Δsharpe", "Δcagr", "Δcash_share", "pass_all"], summary)
        lo, eq, hi, na = _compare(pairs)
        passed = sum(rows[(m, c, a, v)].get("pass_all") is True for m, c, a in cands)
        s_lo, s_eq, s_hi, s_na = _compare(
            (_num(rows[(m, c, a, v)].get("sharpe")), _num(rows[(m, "none", a, v)].get("sharpe")))
            for m, c, a in cands)
        out.append(f"- 보정 설정 {len(cands)}개 중 none 쌍둥이보다 exceed_rate가 낮은 것 {lo}개, 같은 "
                   f"것 {eq}개, 높은 것 {hi}개" + (f", 비교 불가 {na}개" if na else "") + ".")
        if na == len(pairs):
            said = "초과율은 비교할 값이 없습니다."
        elif lo > hi:
            said = "초과율이 낮아진 설정이 높아진 설정보다 많았습니다."
        elif hi > lo:
            said = "초과율이 높아진 설정이 낮아진 설정보다 많았습니다."
        else:
            said = "초과율이 낮아진 설정과 높아진 설정의 수가 같았습니다."
        out.append(f"- 요약: {said} 초과율 차이는 현금 비중 차이(Δcash_share)와 함께 보아야 하며, 통계적 "
                   "유의성 검정은 하지 않았습니다.")
        out.append(f"- 같은 비교에서 sharpe가 높은 것 {s_hi}개, 같은 것 {s_eq}개, 낮은 것 {s_lo}개"
                   + (f", 비교 불가 {s_na}개" if s_na else "") + ".")
        out += [f"- 네 합격선을 모두 통과한 보정 설정: pass_all {passed}개 / {len(cands)}개.", ""]

        out += ["#### 배분 지표: 모든 설정과 SPY·60/40", ""]
        keys = ("exceed_rate", "cvar95", "mdd", "sharpe", "cagr", "turnover", "cash_share")
        body = []
        for m, a in _cells(d):
            for c in CALIBRATIONS:
                x = rows[(m, c, a, v)]
                allp = "비교 기준" if c == "none" else _verdict(x.get("pass_all"))
                body.append([setting_id(m, c, a), *[_metric(x, k) for k in keys],
                             _verdict(x.get("pass_downside")), _verdict(x.get("pass_sharpe")),
                             allp])
        first = rows[(MODELS[0], "none", d["cfg"].alphas[0], v)]
        for name, pre in BENCHMARKS:
            body.append([name, *[_metric(first, pre + k) for k in keys], "-", "-", "-"])
        out += _table(["setting", *keys, "pass_downside", "pass_sharpe", "pass_all"], body)

        versus = []
        for label, k, want_lower in (("exceed_rate 낮음", "exceed_rate", True),
                                     ("cvar95 작음", "cvar95", True), ("mdd 작음", "mdd", True),
                                     ("sharpe 높음", "sharpe", False),
                                     ("cagr 높음", "cagr", False)):
            cells = [label]
            for _, pre in BENCHMARKS:
                lo, _, hi, na = _compare((_num(rows[(m, c, a, v)].get(k)),
                                          _num(rows[(m, c, a, v)].get(pre + k)))
                                         for m, c, a in cands)
                total = len(cands) - na
                cells.append(f"{lo if want_lower else hi}/{total}" if total else "-")
            versus.append(cells)
        out += ["보정 설정 중 벤치마크보다 나은 개수 (개수/비교 가능한 설정 수):", ""]
        out += _table(["지표", *[f"{n} 대비" for n, _ in BENCHMARKS]], versus)
        nones = [rows[(m, "none", a, v)] for m, a in _cells(d)]
        out += [f"참고로 무보정 `none` {len(nones)}개 중 pass_exceed "
                f"{sum(x.get('pass_exceed') is True for x in nones)}개, pass_downside "
                f"{sum(x.get('pass_downside') is True for x in nones)}개, pass_sharpe "
                f"{sum(x.get('pass_sharpe') is True for x in nones)}개가 통과했습니다.", ""]
    return out


def _pbo_values(d: dict) -> dict[str, float]:
    out = {}
    for v in VARIANT_NAMES:
        vals = {_f(d["rows"][(m, c, a, v)].get("pbo"), 12) for m, c, a in _candidates(d)}
        if len(vals) != 1:
            raise pipeline.LabError(f"the latest validate run logs several PBO values for {v}")
        out[v] = _num(d["rows"][(*_candidates(d)[0], v)].get("pbo"))
    return out


def _pbo(d: dict) -> list[str]:
    pbo = _pbo_values(d)
    out = ["## 과최적화 점검 (PBO)", "",
           f"PBO는 보정 설정 {len(_candidates(d))}개의 검증 기간 주간 순수익률을 {PBO_SPLITS}조각으로 나눠 "
           "절반씩 조합하는 교차검증(CSCV)에서, 표본 안 샤프 1등 설정의 표본 밖 순위가 중앙값 이하가 "
           f"되는 조합의 비율입니다. 낮을수록 좋고, 현재 설정의 허용 한도는 {d['pbo_max']:g}입니다. "
           "한도 안이라고 과최적화가 없다는 뜻은 아닙니다. `-`는 주 수나 후보가 부족해 계산하지 못한 "
           "경우입니다.", ""]
    for v in VARIANT_NAMES:
        role = "판정 기준" if v == DECISION_VARIANT else "참고 보고"
        out.append(f"- PBO {v}: {_f(pbo[v])} ({role})")
    return out + [""]


def _recommendations(d: dict) -> list[str]:
    rows = d["rows"]
    rec = [k for k in _candidates(d)
           if rows[(*k, DECISION_VARIANT)].get("recommended") is True]

    def order(k):
        s = _num(rows[(*k, DECISION_VARIANT)].get("sharpe"))
        return (math.isnan(s), 0.0 if math.isnan(s) else -s)
    rec.sort(key=order)
    out = ["## 추천 설정", "",
           "규칙: `with_stocks`에서 pass_all인 보정 설정을 검증 sharpe 순으로 최대 3개. with_stocks "
           "PBO가 한도를 넘거나 계산되지 않으면 추천하지 않습니다.", ""]
    if not rec:
        return out + ["이 실행에서는 추천된 설정이 없습니다.", ""]
    body = []
    for i, k in enumerate(rec, 1):
        x, e = rows[(*k, DECISION_VARIANT)], rows[(*k, "etf_only")]
        body.append([i, setting_id(*k), d["rule_ids"][(*k, DECISION_VARIANT)],
                     *[_metric(x, m) for m in ("exceed_rate", "cvar95", "mdd", "sharpe",
                                               "cagr")],
                     _metric(e, "sharpe"), _verdict(e.get("pass_all"))])
    out += _table(["순위", "setting", "rule_id", "exceed_rate", "cvar95", "mdd", "sharpe",
                   "cagr", "etf_only sharpe", "etf_only pass_all"], body)
    return out + ["추천은 검증 기간 성적으로 고른 것이라 같은 기간의 숫자는 낙관적으로 치우칩니다. "
                  "판정은 봉인 기간 결과로만 합니다.", ""]


def _final(d: dict) -> list[str]:
    out = ["## 최종 판정 (봉인 기간)", ""]
    if not d["final"]:
        return out + ["실험 기록에 stage final 행이 없습니다. 최종 판정은 아직 없으며, 이 보고서의 성과 "
                      "숫자는 모두 검증 기간의 것입니다.", ""]
    groups: dict = {}
    for r in d["final"]:
        m = r["metrics"]
        key = (str(m.get("ticket_opened_at")), r["rule_id"], tuple(r["period"]))
        groups.setdefault(key, {})[r["params"]["variant"]] = r
    out += ["봉인 기간은 설정마다 한 번만 엽니다. 판정은 `with_stocks`의 pass_all이며 `etf_only`는 "
            "함께 보고합니다. 기록된 모든 최종 판정을 싣습니다.", ""]
    keys = ("exceed_rate", "cvar95", "mdd", "sharpe", "cagr")
    for (opened, rule_id, period), by_v in sorted(groups.items()):
        any_row = by_v.get(DECISION_VARIANT) or next(iter(by_v.values()))
        p = any_row["params"]
        sid = setting_id(p["model"], p["method"], float(p["alpha"]))
        passed = any_row["metrics"].get("passed")
        verdict = "PASS" if passed is True else "FAIL" if passed is False else "unknown"
        out += [f"### `{sid}` — {verdict}", "",
                f"- rule_id: `{rule_id}` | U = {_num(p.get('upper_tol')):g}",
                f"- 봉인 기간 {period[0]} ~ {period[1]} | 봉인 개봉 {opened}", ""]
        body = []
        for v in VARIANT_NAMES:
            if v not in by_v:
                continue
            m = by_v[v]["metrics"]
            body.append([v, "설정", *[_metric(m, k) for k in keys], _f(m.get("coverage"))])
            for name, pre in (("none 쌍둥이", "raw_"), *BENCHMARKS):
                body.append([v, name, *[_metric(m, pre + k) for k in keys], "-"])
        out += _table(["variant", "row", *keys, "coverage"], body)
        for v in VARIANT_NAMES:
            if v in by_v:
                m = by_v[v]["metrics"]
                out.append(f"- {v}: " + ", ".join(
                    f"{k} {_verdict(m.get(k))}" for k in
                    ("pass_exceed", "pass_downside", "pass_sharpe", "pass_beats_raw",
                     "pass_all")))
        out.append("")
    return out


def _limits(d: dict) -> list[str]:
    rows, cands = d["rows"], _candidates(d)
    out = ["## 한계", "", f"- {SURVIVORSHIP}",
           "- 아래 `with_stocks − etf_only` 차이에는 생존편향뿐 아니라 개별 주식을 넣어 생긴 분산·구성 "
           "효과가 함께 들어 있어, 차이 전부를 편향의 크기로 볼 수는 없습니다.", ""]
    body = []
    for k in ("coverage", "exceed_rate", "cvar95", "mdd", "sharpe", "cagr"):
        diffs = [_num(rows[(*c, "with_stocks")].get(k)) - _num(rows[(*c, "etf_only")].get(k))
                 for c in cands]
        n = sum(not math.isnan(x) for x in diffs)
        body.append([k, _signed(_mean(diffs), 4), n])
    out += _table(["지표", "평균 차이 (with_stocks − etf_only)", "비교한 보정 설정 수"], body)
    out += [
        "- 배당 이력을 받지 못한 종목은 가격수익률로 계산합니다. 해당 종목 목록은 실험 기록에 남지 않아 "
        "이 보고서에는 표시하지 못합니다.",
        "- 배분 규칙은 학습 기간 결과를 본 뒤 한 번 개정했고(비중은 점예측, 보정 상한은 점검용), U도 "
        "학습 기간에서 골랐습니다. 두 결정은 검증 기간을 열기 전의 것입니다.",
        "- 검증 기간은 한 구간뿐이고 통계적 유의성 검정은 하지 않았습니다. coverage 표본은 여러 종목을 "
        "합친 것이라 같은 주의 표본끼리 상관되어 있어, 표본 수(n)만큼 독립적인 정보는 아닙니다.",
        "- 과거 시세 시뮬레이션 결과이며 실제 매매 성과가 아닙니다. 앞으로의 성과를 보장하지 않습니다.",
        ""]
    return out



def render(market: str, d: dict) -> str:
    lines: list[str] = []
    for part in (_header(market, d), _q1(d), _q2(d), _q3(d), _pbo(d), _recommendations(d),
                 _final(d), _limits(d)):
        lines += part
    return "\n".join(lines)


def write_report(market: str) -> Path:
    """Build the report from the experiments log and overwrite report_path(market)."""
    text = render(market, _load(market))              # may raise: nothing written
    path = report_path(market)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path
