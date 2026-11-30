"""`lab alloc verify --final`: one recommended alloc setting on the sealed period.

Opening the sealed period is irreversible, so everything that can refuse refuses before the
seal ticket is opened (nothing is written then):
- the setting must parse as `model|method|alpha` (alpha as logged, `.2f`) of a calibrated
  method (the `none` rows are comparison rows, never candidates);
- config upper_tol must be set; the alloc period record (research/periods-alloc-{market}.json)
  must exist with train < valid < sealed;
- the latest `alloc_validate` run on the record's valid period = the experiment-log rows with
  stage alloc_validate, that period and the max `validate_runs` metric, which must equal the
  record's validate_runs (a run whose rows are missing is not the latest one we can see);
  every row of it must carry upper_tol == the config's, and the setting must be one of its
  `recommended` (with_stocks) rows;
- rule_id = alloc_rule_id(setting, upper_tol) must equal that row's logged rule_id;
- the seal is not already used for that rule_id, nor its quota (early SealReuseError /
  SealLimitError; registry.open enforces both again);
- cheap data checks that read no price: every ETF and the cash symbol is stored and its
  stored dates (the `source` column only, store.stored_dates) reach the sealed end, the
  trading calendar (dates only) ends its sealed part on the sealed end, and yfinance is
  importable (a sealed-period stock without a cached dividend history needs a fetch);
- preflight: the train-frozen choices (run.frozen_choices: data through the train end) and
  run.evaluate_window over the VALID window (data through the valid end only) for the
  setting and its `none` twin - the exact subset path the sealed run takes. Its with_stocks
  and etf_only rows (validate's log layout) must reproduce the setting's rows of the latest
  validate run (PREFLIGHT_METRICS within PREFLIGHT_REL_TOL / PREFLIGHT_ABS_TOL; NaN == NaN),
  else the stored data or code changed since validate. Any preflight failure (dividends of
  an ETF / cash not fetchable without a cache, no anchors, a crash) refuses too.

Then SealRegistry(seal_path(), criteria.max_final_candidates).open("alloc", ...) (at most
3 tickets per pocket x market and cycle, never twice for one rule_id; cycle >= 2 only the
previous cycle's finalists), and only after that the panel through the sealed end is loaded
(nothing later is read) and registry.load_sealed validates the ticket. The evaluation is
validate's (run.evaluate_window) over the sealed window for the setting, its `none` twin
(same model / α) and the spy / 6040 / equal baselines, both variants; no PBO. passed = the
with_stocks row's pass_all is True (decision variant; etf_only is reported).

Writes, only after the evaluation succeeded and every line is serialized: 2 experiment-log
rows (stage "final", family "alloc", one per variant, both carrying the decision `passed`),
then the metrics-only card research/cards/alloc-{market}-{hash}.md. A failure after the
ticket opened leaves the ticket (the look happened) and raises SealOpenedError; an interrupt
(Ctrl-C) raises SealOpenedInterrupt, a KeyboardInterrupt with the same message.
"""
from __future__ import annotations

import importlib.util
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from autotrade import pipeline
from autotrade.alloc import record as rec_mod
from autotrade.alloc import run as alloc_run
from autotrade.alloc.calibrate import CALIBRATIONS
from autotrade.alloc.config import load_alloc_config
from autotrade.alloc.models import MODELS
from autotrade.config import load_lab
from autotrade.data.store import stored_dates, stored_symbols, trading_dates
from autotrade.validate.experiments import ExperimentLog
from autotrade.validate.periods import PeriodError
from autotrade.validate.seal import SealLimitError, SealRegistry, SealReuseError

POCKET = "alloc"
DECISION_VARIANT = "with_stocks"
CARD_METRICS = ("exceed_rate", "cvar95", "mdd", "sharpe", "cagr", "turnover", "cash_share",
                "check_bind_share", "closed_out")
RAW_LOG_METRICS = ("exceed_rate", "cvar95", "mdd", "sharpe", "cagr")
PREFLIGHT_METRICS = ("exceed_rate", "cvar95", "mdd", "sharpe", "cagr", "turnover",
                     "cash_share", "check_bind_share", "coverage", "mean_width")
# the log stores floats as json repr (exact round trip); the tolerance only absorbs
# floating-point noise between processes, never a data or code change
PREFLIGHT_REL_TOL, PREFLIGHT_ABS_TOL = 1e-6, 1e-9
SURVIVORSHIP = ("생존편향(사용자 결정 A): 토스 저장소에 상장폐지 미국 주식이 거의 없어 인수·폐지된 "
                "대형주가 빠진다. 판정은 주식 포함(with_stocks) 버전 기준이고, ETF만(etf_only) "
                "버전을 같은 설정으로 나란히 보고해 편향의 크기를 잰다.")


class SealOpenedError(pipeline.LabError):
    """The seal ticket was opened, then the run failed: the ticket stays used."""


class SealOpenedInterrupt(KeyboardInterrupt):
    """Interrupted after the seal ticket was opened: the ticket stays used."""


def card_path(market: str, rule_id: str) -> Path:
    return pipeline.research_root() / "cards" / f"alloc-{market}-{rule_id.split(':', 1)[1]}.md"


def parse_setting(setting: str, alphas) -> tuple[str, str, float, str]:
    """`model|method|alpha` -> (model, method, alpha, canonical id); LabError otherwise."""
    parts = str(setting).strip().split("|")
    if len(parts) != 3:
        raise pipeline.LabError(f"setting must be model|method|alpha, got {setting!r}")
    model, method, a = parts
    try:
        alpha = float(a)
    except ValueError:
        raise pipeline.LabError(f"setting alpha must be a number, got {a!r}") from None
    if model not in MODELS:
        raise pipeline.LabError(f"unknown model {model!r} (models: {', '.join(MODELS)})")
    if method not in CALIBRATIONS:
        raise pipeline.LabError(f"unknown method {method!r} (methods: {', '.join(CALIBRATIONS)})")
    if method == "none":
        raise pipeline.LabError("a `none` (uncalibrated) setting is a comparison row, not a "
                                "candidate: verify --final opens only recommended settings")
    match = [x for x in alphas if math.isclose(x, alpha)]
    if not match:
        raise pipeline.LabError(f"alpha {a} is not one of {', '.join(f'{x:.2f}' for x in alphas)}")
    return model, method, match[0], alloc_run.setting_id(model, method, match[0])


def _row_setting(params: dict) -> str:
    return alloc_run.setting_id(params["model"], params["method"], float(params["alpha"]))


def latest_validate(market: str, valid: tuple[str, str]) -> pd.DataFrame:
    """The rows of the latest alloc_validate run on the valid period `valid` (ISO dates):
    stage alloc_validate, that period, the max validate_runs metric. Empty when none."""
    rows = ExperimentLog(pipeline.experiments_path()).rows(POCKET, market)
    val = rows[(rows["stage"] == "alloc_validate")
               & rows["period"].map(lambda p: list(p) == list(valid))]
    if val.empty:
        return val
    runs = val["metrics"].map(lambda m: m.get("validate_runs") if isinstance(m, dict) else None)
    if runs.isna().all():
        return val.iloc[0:0]
    return val[runs == runs.max()]


def _refuse(market: str, setting: str) -> dict:
    """Every check that can refuse before the seal opens (see the module docstring); reads
    config, the alloc record and the experiment log only. -> the run's inputs."""
    pipeline._check_market(market)
    pipeline._refuse_limited(market)
    cfg = load_alloc_config(market)
    model, method, alpha, sid = parse_setting(setting, cfg.alphas)
    if cfg.upper_tol is None:
        raise pipeline.LabError(f"upper_tol is not set in config/alloc/{market}.yaml: "
                                "validate first")
    u_tol, _ = alloc_run.resolve_upper_tol(None, cfg.upper_tol)
    try:
        rec = rec_mod.alloc_record(market)
    except PeriodError as e:
        raise pipeline.LabError(str(e)) from e
    (t0, t1), (v0, v1), (s0, s1) = rec.periods.train, rec.periods.valid, rec.periods.sealed
    if not (t1 < v0 <= v1 < s0 <= s1):
        raise pipeline.LabError(f"alloc periods out of order: train {t0}~{t1}, valid "
                                f"{v0}~{v1}, sealed {s0}~{s1}")
    if rec.data_cutoff < s1:
        raise pipeline.LabError(f"the alloc record's data cutoff {rec.data_cutoff} is before "
                                f"the sealed end {s1}")
    valid = (v0.isoformat(), v1.isoformat())
    latest = latest_validate(market, valid)
    if latest.empty:
        raise pipeline.LabError(f"no `lab alloc validate` run on the current valid period "
                                f"{v0}~{v1} (a run on an older valid period is stale): "
                                "validate first")
    runs = int(latest["metrics"].iloc[0]["validate_runs"])
    if runs != rec.validate_runs:
        raise pipeline.LabError(f"the alloc record counts {rec.validate_runs} validate runs "
                                f"but the latest logged run on {v0}~{v1} is run {runs}: the "
                                "latest run's rows are missing, re-run `lab alloc validate`")
    tols = {float(p.get("upper_tol", math.nan)) for p in latest["params"]}
    if tols != {u_tol}:
        raise pipeline.LabError(f"upper_tol changed since validate (logged "
                                f"{', '.join(f'{t:g}' for t in sorted(tols))}, config "
                                f"{u_tol:g}): re-run `lab alloc validate`")
    rec_rows = latest[[bool(m.get("recommended")) and p.get("variant") == DECISION_VARIANT
                       for p, m in zip(latest["params"], latest["metrics"])]]
    recommended = [_row_setting(p) for p in rec_rows["params"]]
    if sid not in recommended:
        raise pipeline.LabError(f"setting {sid} is not recommended by the latest `lab alloc "
                                f"validate` run (run {runs}) on the valid period {v0}~{v1} "
                                f"(recommended: {', '.join(recommended) or 'none'}): "
                                "verify --final opens only those")
    rule_id = rec_mod.alloc_rule_id(sid, u_tol)
    logged = rec_rows.iloc[recommended.index(sid)]["rule_id"]
    if logged != rule_id:
        raise pipeline.LabError(f"rule_id mismatch for {sid}: logged {logged}, now {rule_id}")
    logged_rows = {}
    for p, m in zip(latest["params"], latest["metrics"]):
        if _row_setting(p) == sid:
            logged_rows[p.get("variant")] = m
    missing = [v for v, _ in alloc_run.VARIANTS if v not in logged_rows]
    if missing:
        raise pipeline.LabError(f"the latest validate run has no {', '.join(missing)} row "
                                f"for {sid}: re-run `lab alloc validate`")
    return {"cfg": cfg, "rec": rec, "model": model, "method": method, "alpha": alpha,
            "setting": sid, "twin": alloc_run.setting_id(model, "none", alpha),
            "u_tol": u_tol, "rule_id": rule_id, "validate_runs": runs,
            "logged": logged_rows}


def _yfinance_available() -> bool:
    return importlib.util.find_spec("yfinance") is not None


def _check_data(market: str, cfg, sealed) -> None:
    """Pre-open data checks that read no price value (dates and file presence only)."""
    s0, s1 = pd.Timestamp(sealed[0]), pd.Timestamp(sealed[1])
    need = cfg.etfs + [cfg.cash]
    stored = set(stored_symbols(market))
    lacking = [s for s in need if s not in stored]
    if lacking:
        raise pipeline.LabError(f"no stored {market} prices for {', '.join(lacking)}: run "
                                f"`lab collect --market {market}` first (the seal was NOT "
                                "opened)")
    short = []
    for sym in need:
        d = stored_dates(market, sym)
        if d is None or not len(d) or d.max() < s1:
            short.append(sym)
    if short:
        raise pipeline.LabError(f"stored dates of {', '.join(short)} do not reach the sealed "
                                f"end {s1.date()} (the seal was NOT opened)")
    cal = trading_dates(market, s0, s1)
    if not len(cal) or cal.max() != s1:
        raise pipeline.LabError(f"the stored trading calendar does not reach the sealed end "
                                f"{s1.date()} (the seal was NOT opened)")
    if not _yfinance_available():
        raise pipeline.LabError("yfinance is not installed (dividends of sealed-period "
                                "symbols may need a fetch): `uv sync --extra alloc` (the "
                                "seal was NOT opened)")


def _preflight_diffs(pre: dict, sid: str, logged: dict) -> list[str]:
    """Differences between the preflight's rows of `sid` (validate's log layout) and the
    logged validate rows, per variant and PREFLIGHT_METRICS."""
    nan_pbo = {v: math.nan for v in pre["alloc"]["variant"].unique()}
    rows = alloc_run._log_frame(pre["forecast"], pre["alloc"], nan_pbo)
    rows = rows[rows["setting"] == sid]
    diffs = []
    for r in rows.to_dict("records"):
        v = r["variant"]
        m = logged.get(v, {})
        for k in PREFLIGHT_METRICS:
            if k not in m:
                diffs.append(f"{v} {k}: not logged")
                continue
            a, b = r.get(k), m[k]
            a = math.nan if a is None else float(a)
            b = math.nan if b is None else float(b)
            if math.isnan(a) and math.isnan(b):
                continue
            if math.isnan(a) or math.isnan(b) or not math.isclose(
                    a, b, rel_tol=PREFLIGHT_REL_TOL, abs_tol=PREFLIGHT_ABS_TOL):
                diffs.append(f"{v} {k}: now {a!r}, logged {b!r}")
    if len(rows) != len(alloc_run.VARIANTS):
        diffs.append(f"preflight produced {len(rows)} rows for {sid}")
    return diffs


def _preflight(market: str, info: dict, say) -> tuple[dict, dict]:
    """Frozen choices + the valid-window re-run (see the module docstring); LabError
    (nothing opened) on any failure or mismatch. -> (frozen, preflight result)."""
    cfg, rec, sid = info["cfg"], info["rec"], info["setting"]
    train, valid = rec.periods.train, rec.periods.valid
    settings = [sid, info["twin"]]
    try:
        say("train-frozen choices (data through the train end) ...")
        frozen = alloc_run.frozen_choices(market, cfg, train, settings, say)
        say("preflight: the valid window again (data through the valid end) ...")
        pre = alloc_run.evaluate_window(market, cfg, train, valid[0], valid[1],
                                        info["u_tol"], settings, frozen, say,
                                        "valid (preflight)")
    except Exception as e:
        raise pipeline.LabError(f"preflight on the valid window failed (the seal was NOT "
                                f"opened): {type(e).__name__}: {e}") from e
    diffs = _preflight_diffs(pre, sid, info["logged"])
    if diffs:
        raise pipeline.LabError(
            f"the valid-window preflight of {sid} does not reproduce the latest validate run "
            f"(the seal was NOT opened; stored data, dividends or code changed since "
            f"validate): {'; '.join(diffs[:6])}{' ...' if len(diffs) > 6 else ''} - re-run "
            "`lab alloc validate`")
    return frozen, pre


def _final_rows(ev: dict, setting: str, passed: bool, opened_at: str, extra: dict
                ) -> pd.DataFrame:
    """One log row per variant of `setting`: validate's row layout (_log_frame: alloc and
    forecast metrics, spy_* / b6040_*) without pbo, plus the `none` twin's raw_* metrics,
    `passed` (the decision), `ticket_opened_at` and `extra`."""
    alloc = ev["alloc"]
    nan_pbo = {v: math.nan for v in alloc["variant"].unique()}
    rows = alloc_run._log_frame(ev["forecast"], alloc, nan_pbo).drop(columns=["pbo"])
    rows = rows[rows["setting"] == setting].reset_index(drop=True)
    if len(rows) != len(alloc_run.VARIANTS):
        raise RuntimeError(f"expected {len(alloc_run.VARIANTS)} rows for {setting}, got "
                           f"{len(rows)}")
    twin = alloc[(alloc["kind"] == "forecast") & (alloc["method"] == "none")]
    for k in RAW_LOG_METRICS:
        rows["raw_" + k] = [float(twin.loc[twin["variant"] == v, k].iloc[0])
                            for v in rows["variant"]]
    rows["passed"] = bool(passed)
    rows["decision_variant"] = DECISION_VARIANT
    rows["ticket_opened_at"] = opened_at
    for k, v in extra.items():
        rows[k] = v
    return rows


def _final_lines(market: str, rows: pd.DataFrame, rule_id: str, sealed: tuple[str, str],
                 upper_tol: float) -> list[str]:
    ident = ("setting", "model", "method", "alpha", "variant")
    out = []
    for r in rows.to_dict("records"):
        params = {"model": r["model"], "method": r["method"], "alpha": r["alpha"],
                  "upper_tol": float(upper_tol), "variant": r["variant"]}
        metrics = {k: v for k, v in r.items() if k not in ident}
        out.append(ExperimentLog.format_row(POCKET, market, "alloc", rule_id, params, "final",
                                            sealed, metrics))
    return out


def _fmt(v) -> str:
    if v is None:
        return "unknown"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "nan" if not math.isfinite(f) else f"{f:.4f}"


def render_card(market: str, info: dict, ticket, ev: dict, passed: bool,
                remaining: int) -> str:
    """The metrics-only markdown card (no price, weight or position values)."""
    rec, alloc = info["rec"], ev["alloc"]
    (t0, t1), (v0, v1), (s0, s1) = rec.periods.train, rec.periods.valid, rec.periods.sealed
    lines = [f"# alloc {market} 최종 검증 — {info['setting']}", "",
             f"- setting: `{info['setting']}` (twin `{info['twin']}`)",
             f"- rule_id: `{info['rule_id']}` | upper_tol: {info['u_tol']:g}",
             f"- seal ticket opened_at: {ticket.opened_at} (cycle {ticket.cycle}; "
             f"tickets remaining for {POCKET}/{market}: {remaining})",
             f"- sealed window: {s0} ~ {s1} | train {t0} ~ {t1} | valid {v0} ~ {v1} | "
             f"data cutoff {rec.data_cutoff}",
             f"- latest validate run: {info['validate_runs']} | sealed anchors: "
             f"{ev['n_anchors']} | symbols: {ev['n_symbols']}",
             f"- decision variant: {DECISION_VARIANT}; etf_only reported",
             f"- **verdict: {'PASS' if passed else 'FAIL'}** (with_stocks pass_all "
             f"{_fmt(_pass(alloc, info['setting'], DECISION_VARIANT, 'pass_all'))})", ""]
    labels = [(info["setting"], "setting"), (info["twin"], "none twin"),
              ("spy", "SPY"), ("6040", "60/40"), ("equal", "equal weight")]
    for variant, _ in alloc_run.VARIANTS:
        lines += [f"## {variant}", "",
                  "| row | " + " | ".join(CARD_METRICS) + " |",
                  "|---|" + "---|" * len(CARD_METRICS)]
        for sid, label in labels:
            r = alloc[(alloc["setting"] == sid) & (alloc["variant"] == variant)].iloc[0]
            lines.append(f"| {label} | " + " | ".join(_fmt(r[k]) for k in CARD_METRICS) + " |")
        lines.append("")
        lines.append("pass (vs SPY and the none twin): " + ", ".join(
            f"{k} {_fmt(_pass(alloc, info['setting'], variant, 'pass_' + k))}"
            for k in alloc_run.PASS_KEYS))
        lines.append("")
    lines += ["## 한계", "", f"- {SURVIVORSHIP}",
              "- 지표만 싣는다(가격·비중 값 없음). PBO는 봉인 기간에서 계산하지 않는다.", ""]
    return "\n".join(lines)


def _pass(alloc: pd.DataFrame, sid: str, variant: str, col: str):
    return alloc[(alloc["setting"] == sid) & (alloc["variant"] == variant)][col].iloc[0]


def verify_final(market: str, setting: str, progress: Callable[[str], None] | None = None
                 ) -> dict:
    """See the module docstring. -> {rule_id, setting, ticket, alloc, forecast, passed,
    card_path, tickets_remaining, sealed, n_log_rows, ...}."""
    say = progress or (lambda msg: None)
    info = _refuse(market, setting)                     # every refusal: nothing written
    cfg, rec, sid, rule_id = info["cfg"], info["rec"], info["setting"], info["rule_id"]
    settings = [sid, info["twin"]]
    train, sealed = rec.periods.train, rec.periods.sealed
    sealed_iso = (sealed[0].isoformat(), sealed[1].isoformat())
    lab = load_lab()
    registry = SealRegistry(pipeline.seal_path(), lab.criteria.max_final_candidates)
    used = [t for t in registry.tickets(POCKET, market) if t.cycle == rec.cycle]
    if any(t.rule_id == rule_id for t in used):     # early, before the slow preflight;
        raise SealReuseError(f"seal already opened for {POCKET}/{market} rule {rule_id} "
                             f"({sid})")             # registry.open enforces it again
    if len(used) >= registry.max_per_pocket_market:
        raise SealLimitError(f"{POCKET}/{market} already opened the seal {len(used)} times "
                             f"(max {registry.max_per_pocket_market})")
    _check_data(market, cfg, sealed)
    frozen, pre = _preflight(market, info, say)

    allowed = None
    if rec.cycle > 1:        # spec 7.9: re-validate only the previous cycle's final candidates
        allowed = {t.rule_id for t in registry.tickets(POCKET, market)
                   if t.cycle == rec.cycle - 1}
    ticket = registry.open(POCKET, market, rule_id, sealed=sealed_iso,
                           data_cutoff=rec.data_cutoff.isoformat(),
                           n_symbols=len(stored_symbols(market)), cycle=rec.cycle,
                           allowed_rules=allowed)      # before any sealed price is read
    logged = False
    remaining = registry.max_per_pocket_market - len(used) - 1
    try:
        remaining = registry.max_per_pocket_market - sum(
            t.cycle == rec.cycle for t in registry.tickets(POCKET, market))
        say(f"seal opened for {POCKET}/{market} {rule_id} ({sid}) at {ticket.opened_at}")
        panel = alloc_run.load_run_panel(market, cfg, sealed[1])
        part = registry.load_sealed(panel, rec.periods, ticket)   # validates the ticket
        if part.close.empty or part.close.index.max() != pd.Timestamp(sealed[1]):
            raise pipeline.LabError(f"stored prices do not reach the sealed end {sealed[1]}")
        ev = alloc_run.evaluate_window(market, cfg, train, sealed[0], sealed[1],
                                       info["u_tol"], settings, frozen, say, "sealed",
                                       panel=panel)
        alloc = ev["alloc"]
        passed = _pass(alloc, sid, DECISION_VARIANT, "pass_all") is True
        rows = _final_rows(ev, sid, passed, ticket.opened_at,
                           {"validate_runs": info["validate_runs"], "cycle": rec.cycle})
        lines = _final_lines(market, rows, rule_id, sealed_iso, info["u_tol"])
        card = render_card(market, info, ticket, ev, passed, remaining)
        rec_mod.append_lines(lines)                     # log rows first, then the card
        logged = True
        out_path = card_path(market, rule_id)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(card, encoding="utf-8")
    except BaseException as e:
        state = ("the final log rows were written but the card was not"
                 if logged else "no final log row was written")
        message = (f"the seal WAS opened for {POCKET}/{market} {rule_id} ({sid}) at "
                   f"{ticket.opened_at} - the ticket stays used ({remaining} remaining) - "
                   f"but the run failed: {type(e).__name__}: {e}; {state}")
        if isinstance(e, Exception):
            raise SealOpenedError(message) from e
        if isinstance(e, KeyboardInterrupt):
            raise SealOpenedInterrupt(message) from e
        say(message)                      # SystemExit etc.: report, keep the exception
        raise
    return {"rule_id": rule_id, "setting": sid, "twin": info["twin"], "ticket": ticket,
            "alloc": alloc, "forecast": ev["forecast"], "passed": passed,
            "card_path": out_path, "tickets_remaining": remaining, "sealed": sealed,
            "upper_tol": info["u_tol"], "n_log_rows": len(lines), "regime": ev["regime"],
            "n_anchors": ev["n_anchors"], "missing_dividends": ev["missing_dividends"],
            "no_dividend_history": ev["no_dividend_history"],
            "preflight": pre["alloc"]}
