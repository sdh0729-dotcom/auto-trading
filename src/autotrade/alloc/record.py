"""Alloc period record (research/periods-alloc-us.json) and validate log rows.

The record is created by tool code on the first `alloc validate` as a copy of the swing
record's train / valid / sealed and data cutoff, and never overwritten afterwards.
"""
from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import datetime, timezone

import pandas as pd

from autotrade import pipeline
from autotrade.validate import periods as period_store
from autotrade.validate.experiments import ExperimentLog

_IDENTITY = ("setting", "model", "method", "alpha", "variant")


def _swing_copy(market: str) -> period_store.PeriodRecord:
    """The alloc record built from the swing record, in memory only."""
    swing = period_store.load_record(pipeline.periods_path("swing", market))
    if swing is None:
        raise pipeline.LabError(f"no swing period record for {market}: run `lab screen` "
                                "(swing) first; the alloc periods are copied from it")
    return period_store.PeriodRecord(
        "alloc", market, swing.periods, swing.data_cutoff,
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        cycle=swing.cycle, validate_runs=0, history=())


def pending_alloc_record(market: str) -> tuple[period_store.PeriodRecord, bool]:
    """(record, exists): the stored alloc record, else the copy of the swing record that
    alloc_record(create=True) would write. Nothing is written - a validate run reads its
    boundaries here and creates the file only after all computation succeeded."""
    rec = period_store.load_record(pipeline.periods_path("alloc", market))
    if rec is not None:
        return rec, True
    return _swing_copy(market), False


def alloc_record(market: str, create: bool = False) -> period_store.PeriodRecord:
    path = pipeline.periods_path("alloc", market)
    rec = period_store.load_record(path)
    if rec is not None:
        return rec
    if not create:
        raise pipeline.LabError(f"no alloc period record for {market}: run `lab alloc validate` "
                                "to create it")
    rec = _swing_copy(market)
    period_store.save_record(path, rec)
    return rec


def bump_validate_runs(market: str) -> period_store.PeriodRecord:
    rec = alloc_record(market)
    rec = replace(rec, validate_runs=rec.validate_runs + 1)
    period_store.save_record(pipeline.periods_path("alloc", market), rec)
    return rec


def alloc_rule_id(setting_id: str, upper_tol: float) -> str:
    h = hashlib.sha1(f"{setting_id}|{float(upper_tol)!r}".encode("utf-8")).hexdigest()
    return f"alloc:{h[:8]}"


def validate_lines(market: str, rows: pd.DataFrame, period: tuple[str, str],
                   upper_tol: float) -> list[str]:
    """The serialized experiment-log lines of the validate rows (one per row); writes
    nothing and raises on a value json cannot encode."""
    metric_cols = [c for c in rows.columns if c not in _IDENTITY]
    out = []
    for r in rows.to_dict("records"):
        params = {"model": r["model"], "method": r["method"], "alpha": r["alpha"],
                  "upper_tol": float(upper_tol), "variant": r["variant"]}
        out.append(ExperimentLog.format_row(
            "alloc", market, "alloc", alloc_rule_id(r["setting"], upper_tol), params,
            "alloc_validate", period, {c: r[c] for c in metric_cols}))
    return out


def append_lines(lines: list[str]) -> int:
    ExperimentLog(pipeline.experiments_path()).append_lines(lines)
    return len(lines)


def log_validate_rows(market: str, rows: pd.DataFrame, period: tuple[str, str],
                      upper_tol: float) -> int:
    """Serialize every row first, then append them all (nothing written on an error)."""
    return append_lines(validate_lines(market, rows, period, upper_tol))
