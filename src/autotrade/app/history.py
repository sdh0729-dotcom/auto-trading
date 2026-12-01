"""Daily account value, one total per KST date, in data/app/value-history.json."""
from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import date
from decimal import ROUND_HALF_UP
from pathlib import Path

from autotrade.app.account import KST, Snapshot
from autotrade.data.store import data_root

_lock = threading.Lock()     # record() reads, changes and rewrites the whole file


def _path() -> Path:
    return data_root() / "app" / "value-history.json"


def _read(path: Path) -> dict[date, int] | None:
    """The stored values: empty without a file, None when the file cannot be read."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or any(type(v) is not int for v in raw.values()):
            return None
        return {date.fromisoformat(k): v for k, v in raw.items()}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        return None


def _write(path: Path, values: dict[date, int]) -> None:
    """Atomic: a temp file next to `path`, then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({d.isoformat(): v for d, v in sorted(values.items())}, f)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def record(snapshot: Snapshot) -> None:
    """Keep the snapshot's total as the value of its KST date (the last one of a day wins).
    An unknown total is skipped. An unreadable file is renamed to `<name>.broken` before a
    new one is written."""
    if snapshot.total_krw is None:
        return
    day = snapshot.taken_at.astimezone(KST).date()
    total = int(snapshot.total_krw.to_integral_value(rounding=ROUND_HALF_UP))
    path = _path()
    with _lock:
        values = _read(path)
        if values is None:
            os.replace(path, path.with_name(path.name + ".broken"))
            values = {}
        values[day] = total
        _write(path, values)


def load() -> list[tuple[date, int]]:
    """(date, total in KRW) sorted by date; empty when unreadable. Never changes the file."""
    return sorted((_read(_path()) or {}).items())
