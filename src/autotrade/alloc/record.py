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


def alloc_record(market: str, create: bool = False) -> period_store.PeriodRecord:
    path = pipeline.periods_path("alloc", market)
    rec = period_store.load_record(path)
    if rec is not None:
        return rec
    if not create:
        raise pipeline.LabError(f"no alloc period record for {market}: run `lab alloc validate` "
                                "to create it")
    swing = period_store.load_record(pipeline.periods_path("swing", market))
    if swing is None:
        raise pipeline.LabError(f"no swing period record for {market}: run `lab screen` "
                                "(swing) first; the alloc periods are copied from it")
    rec = period_store.PeriodRecord(
        "alloc", market, swing.periods, swing.data_cutoff,
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        cycle=swing.cycle, validate_runs=0, history=())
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


def log_validate_rows(market: str, rows: pd.DataFrame, period: tuple[str, str],
                      upper_tol: float) -> int:
    log = ExperimentLog(pipeline.experiments_path())
    metric_cols = [c for c in rows.columns if c not in _IDENTITY]
    for r in rows.to_dict("records"):
        params = {"model": r["model"], "method": r["method"], "alpha": r["alpha"],
                  "upper_tol": float(upper_tol), "variant": r["variant"]}
        log.record("alloc", market, "alloc", alloc_rule_id(r["setting"], upper_tol), params,
                   "alloc_validate", period, {c: r[c] for c in metric_cols})
    return len(rows)
