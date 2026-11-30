"""Alloc research report built from a synthetic experiments log (hermetic)."""
import math
from datetime import date

import pandas as pd
import pytest
from typer.testing import CliRunner

from autotrade import pipeline
from autotrade.alloc import record as rec_mod
from autotrade.alloc import report
from autotrade.alloc.calibrate import CALIBRATIONS
from autotrade.alloc.final import SURVIVORSHIP
from autotrade.alloc.models import MODELS
from autotrade.cli import app
from autotrade.validate import periods as ps
from autotrade.validate.experiments import ExperimentLog
from autotrade.validate.split import Periods

P = Periods((date(2016, 1, 4), date(2022, 7, 13)), (date(2022, 7, 14), date(2024, 9, 16)),
            (date(2024, 9, 17), date(2026, 11, 20)))
VALID = ("2022-07-14", "2024-09-16")
SEALED = ("2024-09-17", "2026-11-20")
VARIANTS = ("with_stocks", "etf_only")
ALPHAS = (0.90, 0.95)
REC = ("qlgbm|rolling|0.90", "qlgbm|time|0.95")
NAN = math.nan


def save_record(runs=2):
    ps.save_record(pipeline.periods_path("alloc", "us"), ps.PeriodRecord(
        "alloc", "us", P, date(2026, 11, 20), "2026-11-30T00:00:00+00:00",
        validate_runs=runs))


def frame(runs=2, better=True, recommended=REC, pbo=0.204, coverage=None):
    """48 settings x 2 variants. better=True: every calibrated row beats its `none` twin
    (exceed rate, coverage gap, high-vol gap: regime closest); better=False: the opposite."""
    sign = 1 if better else -1
    rows = []
    for m in MODELS:
        for method in CALIBRATIONS:
            for a in ALPHAS:
                sid = f"{m}|{method}|{a:.2f}"
                for v in VARIANTS:
                    cand = method != "none"
                    gap = {"none": 0.040, "rolling": 0.040 - sign * 0.020,
                           "time": 0.040 - sign * 0.025,
                           "regime": 0.040 - sign * 0.030}[method]
                    cov = a - gap if coverage is None else coverage
                    exceed = 0.120 - (sign * 0.030 if cand else 0.0)
                    r = {"setting": sid, "model": m, "method": method, "alpha": a,
                         "variant": v, "exceed_rate": exceed, "cvar95": 0.0101,
                         "mdd": 0.0702, "sharpe": 0.97, "cagr": 0.121, "turnover": 1.26,
                         "cash_share": 0.39, "closed_out": 0, "check_bind_share": 0.99,
                         "candidate": cand, "pass_exceed": True, "pass_downside": True,
                         "pass_sharpe": True, "pass_beats_raw": better if cand else None,
                         "pass_all": better if cand else None,
                         "pbo": pbo if cand else NAN,
                         "recommended": v == "with_stocks" and sid in recommended,
                         "n": 4520, "coverage": cov, "coverage_gap": cov - a,
                         "mean_width": 0.224, "coverage_high_vol": cov,
                         "two_sided_coverage": cov, "two_sided_width": 0.489,
                         "fallback": 0, "regime_h": 2.0 if method == "regime" else NAN,
                         "regime_twc_rows": 17 if method == "regime" else NAN,
                         "spy_exceed_rate": 0.708, "spy_cvar95": 0.0209, "spy_mdd": 0.1668,
                         "spy_sharpe": 0.955, "spy_cagr": 0.203,
                         "b6040_exceed_rate": 0.389, "b6040_cvar95": 0.0138,
                         "b6040_mdd": 0.1349, "b6040_sharpe": 0.727, "b6040_cagr": 0.126,
                         "validate_runs": runs,
                         # never reported: not in the whitelist
                         "last_close": 123456.789, "capital": 7654321.0}
                    rows.append(r)
    return pd.DataFrame(rows)


def log(df, period=VALID):
    rec_mod.append_lines(rec_mod.validate_lines("us", df, period, 1.25))


def log_final(setting, passed, opened="2026-12-01T00:00:00+00:00"):
    model, method, a = setting.split("|")
    lines = []
    for v in VARIANTS:
        metrics = {"exceed_rate": 0.0777, "cvar95": 0.0111, "mdd": 0.0888, "sharpe": 1.111,
                   "cagr": 0.0999, "turnover": 1.1, "cash_share": 0.4,
                   "check_bind_share": 0.9, "coverage": 0.9, "mean_width": 0.2,
                   "pass_exceed": True, "pass_downside": True, "pass_sharpe": passed,
                   "pass_beats_raw": True, "pass_all": passed, "passed": passed,
                   "raw_exceed_rate": 0.0999, "raw_sharpe": 1.0, "spy_exceed_rate": 0.5,
                   "spy_cvar95": 0.02, "spy_mdd": 0.15, "spy_sharpe": 0.9, "spy_cagr": 0.2,
                   "b6040_sharpe": 0.8, "ticket_opened_at": opened,
                   "last_close": 123456.789}
        params = {"model": model, "method": method, "alpha": float(a), "upper_tol": 1.25,
                  "variant": v}
        lines.append(ExperimentLog.format_row(
            "alloc", "us", "alloc", rec_mod.alloc_rule_id(setting, 1.25), params, "final",
            SEALED, metrics))
    rec_mod.append_lines(lines)


def text():
    return report.write_report("us").read_text(encoding="utf-8")


def section(t, head):
    body = t.split(f"\n## {head}", 1)[1]
    return body.split("\n## ", 1)[0]


@pytest.fixture
def basic():
    save_record()
    log(frame())


def test_headings_pbo_recommendations_and_caveats(basic):
    path = report.write_report("us")
    assert path == pipeline.research_root() / "alloc-report-us.md"
    t = path.read_text(encoding="utf-8")
    for head in ("## 질문 1", "## 질문 2", "## 질문 3", "## 과최적화 점검", "## 추천 설정",
                 "## 최종 판정", "## 한계"):
        assert head in t
    assert "PBO with_stocks: 0.204" in t and "PBO etf_only: 0.204" in t
    rec = section(t, "추천 설정")
    for sid in REC:
        assert sid.replace("|", "\\|") in rec
        assert rec_mod.alloc_rule_id(sid, 1.25) in rec
    assert SURVIVORSHIP in t
    assert "in-sample" in t and "regime h" in t
    assert "U = 1.25" in t and "학습 기간" in t
    for d in (*VALID, *SEALED):
        assert d in t
    assert "validate 실행 2회" in t
    for token in (*MODELS, *CALIBRATIONS, "with_stocks", "etf_only", "spy", "60/40",
                  "coverage_high_vol", "two_sided_width", "mean_width"):
        assert token.lower() in t.lower()


def test_tables_are_well_formed(basic):
    t = text()
    block: list[str] = []
    for line in t.split("\n") + [""]:
        if line.startswith("|"):
            block.append(line)
            continue
        if block:
            counts = {x.replace("\\|", "").count("|") for x in block}
            assert len(counts) == 1 and len(block) >= 3, block[:3]
            block = []
    assert "nan" not in t.lower()


def test_cvar95_is_defined_as_the_largest_losses(basic):
    assert ("`cvar95`: 일간 수익률 하위 5%(손실이 가장 큰 5%)의 평균 손실(클수록 나쁨)"
            in section(text(), "질문 3"))


def test_twc_fallback_count_is_not_shown_per_variant(basic):
    # the logged count covers all symbols and the whole forecast history, so it is not
    # comparable with a variant's n and is left out
    t = text()
    assert "regime_twc_rows" not in t
    assert "| model | α | none | rolling | time | regime | regime_h |" in section(t, "질문 2")


def test_metrics_only(basic):
    log_final(REC[0], True)
    t = text()
    for s in ("123456", "7654321", "last_close", "capital"):
        assert s not in t


def test_deterministic_overwrite(basic):
    a = report.write_report("us")
    first = a.read_bytes()
    a.write_text("stale", encoding="utf-8")
    b = report.write_report("us")
    assert a == b and b.read_bytes() == first
    assert [p.name for p in a.parent.glob("alloc-report*")] == ["alloc-report-us.md"]


def test_log_row_order_does_not_matter(basic):
    first = text()
    pipeline.experiments_path().unlink()
    log(frame().iloc[::-1])
    assert text() == first


def test_only_the_latest_run_of_the_current_valid_period():
    save_record(runs=2)
    old = frame(runs=1, recommended=("hv|time|0.90",))
    old["exceed_rate"] = 0.6543
    log(old)
    stale = frame(runs=9)
    stale["exceed_rate"] = 0.5432
    log(stale, ("2021-01-01", "2021-12-31"))
    swing = ExperimentLog.format_row("swing", "us", "alloc", "x", {}, "alloc_validate",
                                     VALID, {"validate_runs": 50, "exceed_rate": 0.4321})
    rec_mod.append_lines([swing])
    log(frame(runs=2))
    t = text()
    for s in ("0.654", "0.543", "0.432"):
        assert s not in t
    assert rec_mod.alloc_rule_id("hv|time|0.90", 1.25) not in t


def test_findings_follow_the_numbers():
    save_record()
    log(frame(better=True))
    good = text()
    pipeline.experiments_path().unlink()
    log(frame(better=False, recommended=()))
    bad = text()
    q3g, q3b = section(good, "질문 3"), section(bad, "질문 3")
    assert "보정 설정 36개 중 none 쌍둥이보다 exceed_rate가 낮은 것 36개, 같은 것 0개, 높은 것 0개" in q3g
    assert "보정 설정 36개 중 none 쌍둥이보다 exceed_rate가 낮은 것 0개, 같은 것 0개, 높은 것 36개" in q3b
    assert "pass_all 36개" in q3g and "pass_all 0개" in q3b
    q2g, q2b = section(good, "질문 2"), section(bad, "질문 2")
    assert "regime이 time보다 목표에 가까운 칸 12개, 같은 칸 0개, 먼 칸 0개" in q2g
    assert "regime이 time보다 목표에 가까운 칸 0개, 같은 칸 0개, 먼 칸 12개" in q2b
    assert "regime이 time보다 목표에 가까웠습니다" in q2g
    assert "regime이 time보다 목표에서 더 멀었습니다" in q2b
    q1g, q1b = section(good, "질문 1"), section(bad, "질문 1")
    assert "rolling: none보다 목표에 가까운 칸 12개, 같은 칸 0개, 먼 칸 0개" in q1g
    assert "rolling: none보다 목표에 가까운 칸 0개, 같은 칸 0개, 먼 칸 12개" in q1b
    assert "초과율이 낮아진 설정이 높아진 설정보다 많았습니다" in q3g
    assert "초과율이 높아진 설정이 낮아진 설정보다 많았습니다" in q3b
    assert "이보다 작은 보정 방식: 없음." in q1b and "작지 않은 보정 방식: 없음." in q1g
    rec = section(bad, "추천 설정")
    assert "추천된 설정이 없습니다" in rec


def test_ties_are_reported_as_ties():
    save_record()
    log(frame(coverage=0.9))
    q2 = section(text(), "질문 2")
    assert "regime이 time보다 목표에 가까운 칸 0개, 같은 칸 12개, 먼 칸 0개" in q2
    assert "가까웠습니다" not in q2 and "더 멀었습니다" not in q2


def test_missing_values():
    save_record()
    df = frame(pbo=NAN, recommended=())
    hit = (df["setting"] == "hv|none|0.90")
    df.loc[hit, "exceed_rate"] = NAN
    df.loc[df["model"] == "garch", "coverage_high_vol"] = NAN
    log(df)
    t = text()
    assert "PBO with_stocks: -" in t
    # hv|*|0.90 candidates have no comparable twin: 3 of 36 drop out of the comparison
    assert "보정 설정 36개 중 none 쌍둥이보다 exceed_rate가 낮은 것 33개, 같은 것 0개, 높은 것 0개" in t
    assert "비교 불가 3개" in t
    assert "regime이 time보다 목표에 가까운 칸 10개" in section(t, "질문 2")


def test_final_rows(basic):
    none = section(text(), "최종 판정")
    assert "stage final 행이 없습니다" in none and "PASS" not in none
    log_final(REC[0], True)
    log_final(REC[1], False, "2026-12-02T00:00:00+00:00")
    t = section(text(), "최종 판정")
    assert "PASS" in t and "FAIL" in t and "0.078" in t
    for s in ("2026-12-01T00:00:00+00:00", "2026-12-02T00:00:00+00:00", *SEALED):
        assert s in t
    for sid in REC:
        assert rec_mod.alloc_rule_id(sid, 1.25) in t
    assert "stage final 행이 없습니다" not in t


@pytest.mark.parametrize("case", ["no_record", "no_rows", "missing_run", "partial"])
def test_refusals_write_nothing(case):
    if case != "no_record":
        save_record(runs=3 if case == "missing_run" else 2)
    if case in ("no_record", "missing_run"):
        log(frame())
    if case == "partial":
        log(frame().iloc[1:])
    with pytest.raises(pipeline.LabError):
        report.write_report("us")
    assert not (pipeline.research_root() / "alloc-report-us.md").exists()


def test_reads_only(basic):
    before = {p.name: p.read_bytes() for p in pipeline.research_root().iterdir()}
    report.write_report("us")
    after = {p.name: p.read_bytes() for p in pipeline.research_root().iterdir()
             if p.name != "alloc-report-us.md"}
    assert after == before


def test_cli(basic):
    r = CliRunner().invoke(app, ["alloc", "report", "--market", "us"])
    assert r.exit_code == 0, r.output
    assert "alloc-report-us.md" in r.output


def test_cli_expected_error():
    r = CliRunner().invoke(app, ["alloc", "report", "--market", "us"])
    assert r.exit_code == 1 and "lab alloc validate" in r.output
