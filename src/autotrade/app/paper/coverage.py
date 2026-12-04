"""What the paper engine has watched: its sidecar file and session-time helpers.

`data/app/paper/engine.json` (mode 0600, written tmp + fsync + rename) keeps what the ledger
has no event for:
- `cursors`: per symbol, the END of the last 1-minute bar checked (applied, or declared a
  gap). The engine never sends a bar at or before it again; after a restart it replays from
  there.
- `limits`: the day price limits fetched per KRX day and symbol, so a replay of an earlier
  day (after a restart) still uses that day's real limits. Never today's for another day.
- `days`: per KRX day and symbol the bars applied, live prices applied, gap minutes and
  no-trade minutes (a minute between returned bars without a bar of its own, but with a live
  price applied for the symbol in it: evaluated, not a gap) (for the report), plus under `_engine` the engine's steps that day (`steps`, `first`, `last`),
  the distinct continuous-trading minutes it ran in (`session_minutes`) and the errors it
  hit (`errors`, counted every time, also when the ledger already has the incident).
- `exits`: the stop / take fractions chosen when a symbol was bought (new buys only; the
  current fractions are in `data/app/settings.json`).
- `gap_open`: per symbol the KST day of the gap episode still open (no bar applied since):
  further missing minutes extend it (coverage counts grow) without a new incident.
- `live_minutes`: per symbol the bar END times (after the cursor) in which a live price was
  applied. Only this record makes a bar-less minute "evaluated"; it is saved with the cycle,
  so a restart can never turn a gap into an evaluated minute.
- `unprotected`: per symbol the start of the current unprotected episode and whether it was
  reported; `eod`: the last day `end_of_day` ran; `last_step`: the last cycle's time.

A missing file is a fresh start (the engine derives cursors from the ledger); an unreadable
one is reported by `EngineFile.error` and also treated as fresh (replay from the ledger is the
conservative side: more minutes are checked, none skipped).
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

from autotrade.app.paper.ledger import KST
from autotrade.app.paper.market import KrSession
from autotrade.data.store import data_root

MINUTE = timedelta(minutes=1)


def default_path() -> Path:
    return data_root() / "app" / "paper" / "engine.json"


def floor_minute(at: datetime) -> datetime:
    return at.astimezone(KST).replace(second=0, microsecond=0)


def _days(a: datetime, b: datetime):
    d = a.astimezone(KST).date()
    last = b.astimezone(KST).date()
    while d <= last:
        yield d
        d += timedelta(days=1)


def continuous_minutes(session: KrSession, after: datetime, until: datetime) -> list[datetime]:
    """END times of the continuous-trading 1-minute bars with after < end <= until."""
    out = []
    if until <= after:
        return out
    for d in _days(after, until):
        day = session.for_day(d)
        if day is None:
            continue
        end = max(day.open + MINUTE, floor_minute(after) + MINUTE)
        last = min(day.continuous_end, until)
        while end <= last:
            out.append(end)
            end += MINUTE
    return out


def continuous_seconds(session: KrSession, a: datetime, b: datetime) -> float:
    """Seconds of continuous trading inside [a, b]."""
    total = 0.0
    if b <= a:
        return total
    for d in _days(a, b):
        day = session.for_day(d)
        if day is None:
            continue
        lo, hi = max(a, day.open), min(b, day.continuous_end)
        if hi > lo:
            total += (hi - lo).total_seconds()
    return total


def _empty() -> dict:
    return {"version": 1, "cursors": {}, "limits": {}, "days": {}, "exits": {},
            "unprotected": {}, "gap_open": {}, "live_minutes": {}, "eod": None,
            "last_step": None}


class EngineFile:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else default_path()
        self.error: str | None = None
        self.data = self._load()

    def _load(self) -> dict:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return _empty()
        except (OSError, ValueError) as e:
            self.error = f"엔진 상태 파일을 읽을 수 없어 장부 기준으로 다시 확인합니다 ({e})"
            return _empty()
        if not isinstance(raw, dict) or raw.get("version") != 1:
            self.error = "엔진 상태 파일 형식이 달라 장부 기준으로 다시 확인합니다"
            return _empty()
        data = _empty()
        data.update({k: v for k, v in raw.items() if k in data})
        return data

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        body = json.dumps(self.data, ensure_ascii=False, sort_keys=True).encode("utf-8")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, body)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, self.path)

    # -- cursors
    def cursor(self, symbol: str) -> datetime | None:
        v = self.data["cursors"].get(symbol)
        return datetime.fromisoformat(v) if v else None

    def set_cursor(self, symbol: str, at: datetime) -> None:
        self.data["cursors"][symbol] = at.isoformat()

    def drop_cursors(self, keep: set[str]) -> None:
        for sym in list(self.data["cursors"]):
            if sym not in keep:
                del self.data["cursors"][sym]
        for sym in list(self.data["gap_open"]):
            if sym not in keep:
                del self.data["gap_open"][sym]      # a new watch starts a new episode
        for sym in list(self.data["live_minutes"]):
            if sym not in keep:
                del self.data["live_minutes"][sym]

    # -- live minutes
    def mark_live(self, symbol: str, end: datetime) -> None:
        """A live price was applied for `symbol` inside the bar ending at `end`."""
        got = self.data["live_minutes"].setdefault(symbol, [])
        v = end.isoformat()
        if v not in got:
            got.append(v)

    def live_minutes(self, symbol: str) -> set[datetime]:
        return {datetime.fromisoformat(v) for v in self.data["live_minutes"].get(symbol, [])}

    def prune_live(self, symbol: str, upto: datetime) -> None:
        """Minutes at or before the cursor are judged: forget them."""
        keep = [v for v in self.data["live_minutes"].get(symbol, [])
                if datetime.fromisoformat(v) > upto]
        if keep:
            self.data["live_minutes"][symbol] = keep
        else:
            self.data["live_minutes"].pop(symbol, None)

    # -- limits
    def limits(self, symbol: str, day: date) -> tuple[int, int] | None:
        v = self.data["limits"].get(day.isoformat(), {}).get(symbol)
        return (int(v[0]), int(v[1])) if v else None

    def set_limits(self, symbol: str, day: date, lower: int, upper: int) -> None:
        self.data["limits"].setdefault(day.isoformat(), {})[symbol] = [lower, upper]

    def prune_limits(self, before: date) -> None:
        for d in list(self.data["limits"]):
            if date.fromisoformat(d) < before:
                del self.data["limits"][d]

    def all_limits(self):
        for d, per in self.data["limits"].items():
            for sym, (lo, up) in per.items():
                yield sym, date.fromisoformat(d), int(lo), int(up)

    # -- coverage
    def _cov(self, day: date, symbol: str) -> dict:
        per = self.data["days"].setdefault(day.isoformat(), {})
        return per.setdefault(symbol, {"bars": 0, "live": 0, "gap_minutes": 0,
                                           "no_trade_minutes": 0})

    def count(self, day: date, symbol: str, key: str, n: int = 1) -> None:
        cov = self._cov(day, symbol)
        cov[key] = cov.get(key, 0) + n      # older files lack the newer keys

    def _engine_day(self, at: datetime) -> dict:
        per = self.data["days"].setdefault(at.astimezone(KST).date().isoformat(), {})
        return per.setdefault("_engine", {"steps": 0, "first": at.isoformat(),
                                          "last": at.isoformat()})

    def step_done(self, at: datetime, *, in_session: bool = False) -> None:
        eng = self._engine_day(at)
        eng["steps"] += 1
        eng["last"] = at.isoformat()
        minute = floor_minute(at).isoformat()
        if in_session and eng.get("minute") != minute:
            eng["minute"] = minute
            eng["session_minutes"] = eng.get("session_minutes", 0) + 1
        self.data["last_step"] = at.isoformat()

    def mark_error(self, at: datetime) -> None:
        eng = self._engine_day(at)
        eng["errors"] = eng.get("errors", 0) + 1

    def coverage(self, day: date) -> dict:
        return json.loads(json.dumps(self.data["days"].get(day.isoformat(), {})))

    @property
    def last_step(self) -> datetime | None:
        v = self.data["last_step"]
        return datetime.fromisoformat(v) if v else None

    @property
    def eod(self) -> date | None:
        v = self.data["eod"]
        return date.fromisoformat(v) if v else None

    @eod.setter
    def eod(self, day: date) -> None:
        self.data["eod"] = day.isoformat()


__all__ = ["EngineFile", "continuous_minutes", "continuous_seconds", "floor_minute",
           "default_path", "MINUTE"]
