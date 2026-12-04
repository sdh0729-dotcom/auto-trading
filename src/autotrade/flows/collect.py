"""Daily flow series of Korean stocks (who bought, short selling, program trades), stored
under data/kr/flows/<kind>/<symbol>.parquet. Read-only Toss calls; resumable.

Today's record is provisional until the evening, so only days before today are stored."""
from __future__ import annotations

import fcntl
import logging
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import pandas as pd

from autotrade.data.store import data_root, load_bars, load_meta, write_parquet_atomic
from autotrade.disclosure.store import read_json, write_json

KINDS = ("investor-trading", "short-selling", "program-trades")
LIQUIDITY_BARS = 60
MAX_PAGES = 100                  # 10,000 days: far beyond what exists
MAX_FAILURES_IN_A_ROW = 20       # e.g. the registered IP changed: stop instead of hammering
SAVE_EVERY = 25
log = logging.getLogger(__name__)


class Busy(RuntimeError):
    """Another flow collection is running."""


def flows_root() -> Path:
    return data_root() / "kr" / "flows"


def flow_path(kind: str, symbol: str) -> Path:
    return flows_root() / kind / f"{symbol}.parquet"


def state_path() -> Path:
    return flows_root() / "state.json"


@contextmanager
def collect_lock():
    flows_root().mkdir(parents=True, exist_ok=True)
    with open(flows_root() / ".collect.lock", "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Busy("a flow collection is already running") from None
        yield


def universe() -> list[str]:
    """Listed common shares of KOSPI and KOSDAQ, the most traded (recent value) first, so
    that an unfinished collection already covers the liquid ones."""
    meta = load_meta("kr")
    keep = meta[meta["market_board"].isin(["KOSPI", "KOSDAQ"])
                & (meta["security_type"] == "STOCK")
                & (meta["is_common_share"] == True)          # noqa: E712
                & ~meta["delisted"].fillna(False).astype(bool)]

    def traded(symbol: str) -> float:
        bars = load_bars("kr", symbol)
        if bars is None or not len(bars):
            return 0.0
        recent = bars.sort_index().tail(LIQUIDITY_BARS)
        value = (recent["close"] * recent["volume"]).median()
        return float(value) if pd.notna(value) else 0.0

    return sorted((str(s) for s in keep.index), key=lambda s: (-traded(s), s))


def _flat(record: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flat(value, f"{name}."))
        else:
            out[name] = value
    return out


def _frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([_flat(r) for r in records])
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("date")), name="date")
    for column in df.columns:
        if column != "updatedAt":
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def _fetch(client, symbol: str, kind: str, today: date, known: date | None) -> list[dict]:
    """Records before `today`, newest first, back to `known` (or to the first there is)."""
    out: list[dict] = []
    until = None
    for _ in range(MAX_PAGES):
        page = client.get_trading_trend(symbol, kind, until=until)
        records = page["records"]
        out.extend(r for r in records if date.fromisoformat(r["date"]) < today)
        following = page.get("nextUntil")
        if not following or not records:
            return out
        if known is not None and date.fromisoformat(records[-1]["date"]) <= known:
            return out
        if until is not None and following >= until:
            break
        until = following
    raise ValueError("the pages do not move back")


def _collect_one(client, symbol: str, kind: str, today: date) -> None:
    path = flow_path(kind, symbol)
    old = pd.read_parquet(path) if path.exists() else None
    known = None if old is None or not len(old) else old.index.max().date()
    records = _fetch(client, symbol, kind, today, known)
    if not records:
        return
    df = _frame(records)
    if old is not None:
        df = pd.concat([old, df])
    df = df[~df.index.duplicated(keep="last")].sort_index()      # a newer answer wins
    write_parquet_atomic(df, path)


def collect(client, symbols: list[str], today: date, progress=None) -> dict:
    """Every kind for every symbol, skipping what was already done today."""
    state = read_json(state_path(), {})
    out = {"symbols": len(symbols), "complete": 0, "not_found": 0, "failed": 0,
           "stopped": False}
    in_a_row = 0
    stamp = today.isoformat()
    try:
        for number, symbol in enumerate(symbols, 1):
            for kind in KINDS:
                key = f"{kind}/{symbol}"
                entry = state.get(key, {})
                if entry.get("not_found"):
                    out["not_found"] += 1
                    continue
                if entry.get("through") == stamp:
                    out["complete"] += 1
                    continue
                try:
                    _collect_one(client, symbol, kind, today)
                except Exception as e:
                    if getattr(e, "status", None) == 404:
                        state[key] = {"not_found": True}
                        out["not_found"] += 1
                        in_a_row = 0
                        continue
                    # only the type and code: a message could carry request details
                    log.warning("%s failed: %s %s", key, type(e).__name__,
                                getattr(e, "code", ""))
                    out["failed"] += 1
                    in_a_row += 1
                    if in_a_row >= MAX_FAILURES_IN_A_ROW:
                        out["stopped"] = True
                        return out
                    continue
                state[key] = {"through": stamp}
                out["complete"] += 1
                in_a_row = 0
            if number % SAVE_EVERY == 0:
                write_json(state_path(), state)
                if progress:
                    progress(number, out)
        return out
    finally:
        write_json(state_path(), state)
