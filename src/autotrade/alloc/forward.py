"""Alloc paper forward test (전진 시험): the settings that passed `verify --final`, scored on
days that did not exist when they were chosen. No order API is involved.

`register` writes research/forward-alloc-{market}.json once. It takes every setting whose
with_stocks `final` log row on the alloc record's sealed period and cycle has `passed` true
(none -> LabError); the row's upper_tol and rule_id must still match the config. The start is
the registration date (market tz), which must lie after the record's data cutoff. Frozen in
the file: the settings (each with its `none` twin and, for the regime method, the h chosen
on train), upper_tol, the whole alloc config, the periods, the forecast symbol order of
the sealed window (the verify run's) and the paper capital (lab.capital.paper in KRW).
Costs are the current ones, as in the other forward test.

FX. research/ is public and the synced usd_krw is Toss data, so neither the rate nor
anything it can be derived from goes into the registration. The rate and the converted
capital go into a gitignored local file, <data root>/forward/alloc-{market}-{id}.json, tied
to the registration by its random registration_id. The capital is converted once; later FX
moves are not modelled. The local file is written first and under a name of its own, so a
failed or raced registration leaves at most an unused local file, never a registration
without one. `run` takes the capital from that file only and raises LabError when it is
missing or does not match the registration (a new rate is never used instead).

Notice. Registration happens once, so `register` also returns plain lines (never written):
how many settings it registers, how many alloc seal tickets the cycle has and which
recommended settings of the latest validate run have no `final` row.

`run` reads those two files and the stored data (never the experiment log or the seal
registry) and writes nothing to research/. It evaluates the registered rules from the start
to the latest bar stored for every ETF and the cash symbol, through run.evaluate_window:
weekly anchors from the start whose fill day (the next trading day) is stored, each using data
up to the anchor only; walk-forward refits and calibration scores use realized labels only;
earlier history (train, valid, sealed) is warm-up. The pooled models bag rows, so their fits
depend on the symbols' order: the registered sealed-window order comes first and later pool
members are appended as they join. Forecasts over the sealed window therefore equal the
verify run's (same stored data), and a later universe change does not alter the fits of
earlier quarters.
Dividends: register and run use a forward-only cache (<alloc cache>/forward/, seeded from the
shared cache, which is never written) that refetches every time and only appends ex-dates
after the last cached one, so new distributions reach the total returns.

Equity = capital at the close of the first anchor (nothing held yet), then capital × the
backtest equity of every following day, net of costs. SPY = buy-and-hold from the same fill,
same costs, same days. Metrics: n_weeks (filled weekly rebalances), n_complete_weeks (those
with all 5 following days: the exceed_rate sample), return, vol (annualized daily), mdd,
exceed_rate, sharpe, cvar95, turnover, cash_share, check_bind_share, closed_out.
"""
from __future__ import annotations

import json
import math
import secrets
from collections.abc import Callable
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from autotrade import forward as base_forward
from autotrade import pipeline
from autotrade.alloc import record as rec_mod
from autotrade.alloc import run as alloc_run
from autotrade.alloc.config import AllocConfig, load_alloc_config
from autotrade.alloc.final import DECISION_VARIANT, latest_validate
from autotrade.alloc.targets import purge, weekly_anchors
from autotrade.config import load_lab, load_market, load_synced
from autotrade.data.store import data_root, stored_dates, trading_dates
from autotrade.forward import _write_once, forward_path
from autotrade.validate.experiments import ExperimentLog
from autotrade.validate.periods import PeriodError
from autotrade.validate.seal import SealRegistry

POCKET = "alloc"
BENCHMARK = alloc_run.MARKET_SYMBOL
# the registration fields the local FX file repeats; run requires them to be equal
LOCAL_KEYS = ("registration_id", "pocket", "market", "start", "registered_at", "capital_krw")
ROW_METRICS = ("exceed_rate", "mdd", "sharpe", "cvar95", "turnover", "cash_share",
               "check_bind_share", "closed_out")


def _today(market: str) -> date:
    return pipeline.market_today(market).date()


def _final_decisions(market: str, rec) -> list[dict]:
    """The with_stocks `final` log rows on the record's sealed period and cycle."""
    sealed = [d.isoformat() for d in rec.periods.sealed]
    rows = ExperimentLog(pipeline.experiments_path()).rows(POCKET, market)
    return [r for r in rows[rows["stage"] == "final"].to_dict("records")
            if r["family"] == POCKET and list(r["period"]) == sealed
            and r["metrics"].get("cycle") == rec.cycle
            and r["params"].get("variant") == DECISION_VARIANT]


def _passed_settings(market: str, rec, u_tol: float) -> list[dict]:
    """One entry per setting with a passed with_stocks `final` row on the record's sealed
    period and cycle, in log order."""
    out: dict[str, dict] = {}
    for r in _final_decisions(market, rec):
        p, m = r["params"], r["metrics"]
        if m.get("passed") is not True:
            continue
        model, method, alpha = p["model"], p["method"], float(p["alpha"])
        sid = alloc_run.setting_id(model, method, alpha)
        if float(p.get("upper_tol", math.nan)) != u_tol:
            raise pipeline.LabError(
                f"upper_tol changed since verify --final of {sid} (logged "
                f"{p.get('upper_tol')}, config {u_tol:g}): restore the verified value")
        if r["rule_id"] != rec_mod.alloc_rule_id(sid, u_tol):
            raise pipeline.LabError(f"rule_id mismatch for {sid}: logged {r['rule_id']}, now "
                                    f"{rec_mod.alloc_rule_id(sid, u_tol)}")
        out[sid] = {"setting": sid, "rule_id": r["rule_id"], "model": model,
                    "method": method, "alpha": alpha,
                    "twin": alloc_run.setting_id(model, "none", alpha),
                    "ticket_opened_at": m.get("ticket_opened_at"), "regime_h": None}
    return list(out.values())


def _notice(market: str, rec, n_settings: int) -> list[str]:
    """What the user should know about a registration that cannot be extended."""
    limit = load_lab().criteria.max_final_candidates
    registry = SealRegistry(pipeline.seal_path(), limit)
    opened = sum(t.cycle == rec.cycle for t in registry.tickets(POCKET, market))
    latest = latest_validate(market, tuple(d.isoformat() for d in rec.periods.valid))
    verified = {alloc_run.setting_id(r["params"]["model"], r["params"]["method"],
                                     float(r["params"]["alpha"]))
                for r in _final_decisions(market, rec)}
    missing = []
    for p, m in zip(latest["params"], latest["metrics"]):
        if m.get("recommended") and p.get("variant") == DECISION_VARIANT:
            sid = alloc_run.setting_id(p["model"], p["method"], float(p["alpha"]))
            if sid not in verified:
                missing.append(sid)
    return [f"notice: registration happens once - registering {n_settings} setting(s); "
            f"alloc tickets opened in cycle {rec.cycle}: {opened} of {limit}",
            "notice: recommended by the latest validate run with no `final` row: "
            f"{', '.join(missing) or 'none'}"
            + (" - these can never be added to this forward test" if missing else "")]


def local_path(market: str, registration_id: str) -> Path:
    """The gitignored FX file of one registration (see the module docstring)."""
    return data_root() / "forward" / f"{POCKET}-{market}-{registration_id}.json"


def _write_local(path: Path, local: dict) -> None:
    base_forward._write_once(path, local)          # atomic and fsynced


def _local_capital(market: str, capital_krw: float, usd_krw: float) -> float:
    return capital_krw if load_market(market).currency == "KRW" else capital_krw / usd_krw


def load_local(rec: dict) -> dict:
    """The local FX file of a registration record; LabError when it is missing, unreadable
    or does not belong to that record."""
    market, rid = rec["market"], rec.get("registration_id")
    advice = ("the capital frozen at registration is needed and a newer exchange rate is "
              "never used instead: restore the file under the data root")
    if not isinstance(rid, str) or not rid.isalnum():
        raise pipeline.LabError(f"the forward registration of {POCKET}/{market} has no usable "
                                "registration_id, so no local forward file can match it")
    path = local_path(market, rid)
    if not path.exists():
        raise pipeline.LabError(f"local forward file {path} is missing: {advice}")
    try:
        local = json.loads(path.read_text(encoding="utf-8"))
        bad = [k for k in LOCAL_KEYS if local[k] != rec[k]]
        usd_krw, capital = float(local["usd_krw"]), float(local["capital"])
        if not bad and not (math.isfinite(usd_krw) and usd_krw > 0 and math.isclose(
                capital, _local_capital(market, rec["capital_krw"], usd_krw))):
            bad = ["usd_krw / capital"]
    except (ValueError, KeyError, TypeError) as e:
        raise pipeline.LabError(f"local forward file {path} is unreadable "
                                f"({type(e).__name__}): {advice}") from e
    if bad:
        raise pipeline.LabError(f"local forward file {path} does not match the registration "
                                f"({', '.join(bad)}): {advice}")
    return local


def register(market: str, progress: Callable[[str], None] | None = None) -> dict:
    """Freeze the passed settings (see the module docstring); refuses a second
    registration. -> the written record plus `local` (the FX file's content) and `notice`
    (lines for the user); neither is part of the research file."""
    say = progress or (lambda msg: None)
    pipeline._check_market(market)
    pipeline._refuse_limited(market)
    path = forward_path(POCKET, market)
    if path.exists():
        raise pipeline.LabError(f"forward test {POCKET}/{market} already registered "
                                f"({path.name}); its rules are frozen")
    cfg = load_alloc_config(market)
    if cfg.upper_tol is None:
        raise pipeline.LabError(f"upper_tol is not set in config/alloc/{market}.yaml")
    u_tol, _ = alloc_run.resolve_upper_tol(None, cfg.upper_tol)
    try:
        rec = rec_mod.alloc_record(market)
    except PeriodError as e:
        raise pipeline.LabError(str(e)) from e
    start = _today(market)
    if start <= rec.data_cutoff:
        raise pipeline.LabError(f"forward start {start} must be after the data cutoff "
                                f"{rec.data_cutoff} of {POCKET}/{market}")
    settings = _passed_settings(market, rec, u_tol)
    if not settings:
        raise pipeline.LabError(
            f"no setting of {POCKET}/{market} has a `final` row with passed = true on the "
            "current sealed period: only settings that passed `lab alloc verify --final` "
            "can be registered")
    train = rec.periods.train
    frozen = alloc_run.frozen_choices(market, cfg, train, [s["setting"] for s in settings],
                                      say, forward_dividends=True)   # data to the train end
    # the sealed run's row order (the seal was opened for these settings by verify --final)
    order = alloc_run.forecast_symbol_order(market, cfg, *rec.periods.sealed)
    for s in settings:
        if s["method"] == "regime":
            s["regime_h"] = {v: float(h) for v, h in frozen["regime_h"][s["setting"]].items()}
    usd_krw = load_synced().usd_krw
    capital_krw = load_lab().capital["paper"]
    notice = _notice(market, rec, len(settings))
    out = {"version": 1, "pocket": POCKET, "market": market, "start": start.isoformat(),
           "registration_id": secrets.token_hex(16),
           "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "data_cutoff": rec.data_cutoff.isoformat(), "cycle": rec.cycle,
           **{k: [d.isoformat() for d in getattr(rec.periods, k)]
              for k in ("train", "valid", "sealed")},
           "capital_krw": capital_krw,
           "scenario": "paper", "benchmark": BENCHMARK, "upper_tol": u_tol,
           "config": asdict(cfg), "settings": settings, "symbol_order": order}
    local = {**{k: out[k] for k in LOCAL_KEYS}, "usd_krw": usd_krw,
             "capital": _local_capital(market, capital_krw, usd_krw)}
    # local first: a registration must never exist without its FX file
    _write_local(local_path(market, out["registration_id"]), local)
    try:
        _write_once(path, out)
    except FileExistsError as e:
        raise pipeline.LabError(f"forward test {POCKET}/{market} already registered "
                                f"({path.name}); its rules are frozen") from e
    return {**json.loads(path.read_text(encoding="utf-8")), "local": local, "notice": notice}


def load_record(market: str) -> dict:
    path = forward_path(POCKET, market)
    if not path.exists():
        raise pipeline.LabError(f"no forward test for {POCKET}/{market}: run `lab alloc "
                                f"forward register --market {market}` first")
    return json.loads(path.read_text(encoding="utf-8"))


def registered_config(rec: dict) -> AllocConfig:
    """The alloc config frozen in a registration record."""
    return AllocConfig(**{**rec["config"], "alphas": tuple(rec["config"]["alphas"])})


def _last_bar(market: str, cfg: AllocConfig) -> pd.Timestamp:
    """The latest date stored for every ETF and the cash symbol (dates only)."""
    ends = {}
    for sym in cfg.etfs + [cfg.cash]:
        d = stored_dates(market, sym)
        if d is None or not len(d):
            raise pipeline.LabError(f"no stored {market} prices for {sym}: run `lab collect "
                                    f"--market {market}` first")
        ends[sym] = d.max()
    return pd.Timestamp(min(ends.values()))


def _scored(returns: pd.Series, base: pd.Timestamp, capital: float, row: pd.Series,
            n_weeks: int, n_complete: int) -> tuple[pd.Series, dict]:
    """(equity, metrics) of one backtest: `returns` its daily net returns, `base` the first
    anchor, `row` its row of the evaluation's alloc table."""
    rel = (1.0 + returns).cumprod()
    equity = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([base])), rel]) * capital
    equity.index.name, equity.name = "date", "equity"
    vol = float(returns.std(ddof=1) * math.sqrt(252)) if len(returns) > 1 else math.nan
    m = {"n_weeks": n_weeks, "n_complete_weeks": n_complete,
         "return": float(equity.iloc[-1] / capital - 1.0), "vol": vol}
    for k in ROW_METRICS:
        v = row[k]
        m[k] = math.nan if v is None or pd.isna(v) else float(v)
    return equity, m


def run(market: str, progress: Callable[[str], None] | None = None) -> dict:
    """See the module docstring. -> {record, start, last_bar, message, n_weeks, capital,
    equity, spy_equity, metrics, spy_metrics, settings, missing_dividends}. `equity` /
    `metrics` are the first registered setting's (with_stocks); `settings` lists every one:
    {setting, rule_id, equity, metrics, etf_only: {equity, metrics}}. Nothing to score yet
    (no bar since the start, or no filled week) -> `message` says so, empty values."""
    say = progress or (lambda msg: None)
    pipeline._check_market(market)
    pipeline._refuse_limited(market)
    rec = load_record(market)
    capital = float(load_local(rec)["capital"])
    cfg = registered_config(rec)
    start = pd.Timestamp(rec["start"])
    last = _last_bar(market, cfg)
    empty = pd.Series(dtype=float, name="equity")
    out = {"record": rec, "start": rec["start"], "last_bar": last, "message": None,
           "n_weeks": 0, "capital": capital, "equity": empty, "spy_equity": empty,
           "metrics": {}, "spy_metrics": {}, "settings": [], "missing_dividends": []}
    days = trading_dates(market, start, last)
    if len(days) == 0:
        out["message"] = "no bars after start"
        return out
    filled = purge(weekly_anchors(days), days, last, 1)      # their fill day is stored
    if len(filled) == 0:
        out["message"] = ("no filled week yet (the first weekly weights fill on the trading "
                          "day after the first week's last close)")
        return out

    settings = rec["settings"]
    ids = [x for s in settings for x in (s["setting"], s["twin"])]
    frozen = {"regime_h": {s["setting"]: s["regime_h"] for s in settings
                           if s["method"] == "regime"}}
    train = tuple(date.fromisoformat(d) for d in rec["train"])
    ev = alloc_run.evaluate_window(
        market, cfg, train, start.date(), last.date(), float(rec["upper_tol"]), ids, frozen,
        say, "forward", purge_h=1, forward_dividends=True, symbol_order=rec["symbol_order"])
    alloc, returns = ev["alloc"], ev["returns"]
    n_weeks = int(ev["n_anchors"])
    n_complete = len(purge(filled, days, last, cfg.horizon))
    base = filled[0]

    def scored(setting, variant, key):
        row = alloc[(alloc["setting"] == setting) & (alloc["variant"] == variant)].iloc[0]
        return _scored(returns[key], base, capital, row, n_weeks, n_complete)

    for s in settings:
        sid = s["setting"]
        equity, metrics = scored(sid, "with_stocks", (sid, "with_stocks"))
        etf_eq, etf_m = scored(sid, "etf_only", (sid, "etf_only"))
        out["settings"].append({"setting": sid, "rule_id": s["rule_id"], "equity": equity,
                                "metrics": metrics,
                                "etf_only": {"equity": etf_eq, "metrics": etf_m}})
    spy_eq, spy_m = scored("spy", "with_stocks", ("spy", None))
    first = out["settings"][0]
    out.update(n_weeks=n_weeks, equity=first["equity"], metrics=first["metrics"],
               spy_equity=spy_eq, spy_metrics=spy_m,
               missing_dividends=ev["missing_dividends"])
    return out
