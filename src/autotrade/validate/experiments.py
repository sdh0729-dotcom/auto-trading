"""Append-only experiment log (jsonl). Every screened parameter set is one trial for DSR.
Besides the research stages it holds one "cycle_started" row per `lab periods --new-cycle`
(the new cycle's periods), so a lost periods file can be rebuilt in that cycle."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

Stage = Literal["screen", "precheck", "validate", "final", "cycle_started", "alloc_validate"]
STAGES = ("screen", "precheck", "validate", "final", "cycle_started", "alloc_validate")
_FIELDS = ["ts", "pocket", "market", "family", "rule_id", "params", "stage", "period", "metrics"]


def _default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


class ExperimentLog:
    def __init__(self, path: Path):
        self.path = Path(path)

    def record(self, pocket: str, market: str, family: str, rule_id: str, params: dict,
               stage: Stage, period: tuple[str, str], metrics: dict) -> None:
        """Append one line. Non-finite floats are written as NaN/Infinity (Python json)."""
        self.append_lines([self.format_row(pocket, market, family, rule_id, params, stage,
                                           period, metrics)])

    @staticmethod
    def format_row(pocket: str, market: str, family: str, rule_id: str, params: dict,
                   stage: Stage, period: tuple[str, str], metrics: dict) -> str:
        """The serialized line `record` would append (no newline); writes nothing, so a
        caller can serialize every row before its first side effect."""
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
        row = {"ts": datetime.now(timezone.utc).isoformat(), "pocket": pocket, "market": market,
               "family": family, "rule_id": rule_id, "params": params, "stage": stage,
               "period": [str(period[0]), str(period[1])], "metrics": metrics}
        return json.dumps(row, default=_default, ensure_ascii=False)

    def append_lines(self, lines: list[str]) -> None:
        """Append already serialized lines (format_row) in one write."""
        if not lines:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write("".join(line + "\n" for line in lines))

    def _all(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def rows(self, pocket: str, market: str) -> pd.DataFrame:
        rows = [r for r in self._all() if r["pocket"] == pocket and r["market"] == market]
        return pd.DataFrame(rows, columns=_FIELDS)

    def n_trials(self, pocket: str, market: str) -> int:
        """Distinct rule_ids tried for this pocket x market (DSR trial count): every grid
        point generated counts, including those the cost precheck skipped. An event-family
        rule re-screened on a changed event table (another `events_table` hash in its
        metrics) is a new trial (spec 2026-11-24 §8); rows without that key count by
        rule_id alone, as before."""
        rows = self.rows(pocket, market)
        tried = rows[rows["stage"].isin(("screen", "precheck"))]
        table = [m.get("events_table") if isinstance(m, dict) else None
                 for m in tried["metrics"]]
        return len(set(zip(tried["rule_id"], table)))
