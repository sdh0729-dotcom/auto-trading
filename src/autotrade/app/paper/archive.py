"""Starting the paper account over: its files are moved aside, never deleted."""
from __future__ import annotations

import fcntl
import os
from datetime import datetime
from pathlib import Path

from autotrade.app.paper import coverage, ledger
from autotrade.app.paper.engine import EngineBusy, lock_path_default
from autotrade.data.store import data_root


def archive_root() -> Path:
    """Beside `paper/`, not inside it: removing that folder must not take the archives."""
    return data_root() / "app" / "paper-archive"


def reset(now: datetime) -> Path | None:
    """Move the ledger, its started marker and the engine sidecar into a new
    `paper-archive/<time>/`. Holds the engine lock meanwhile (`EngineBusy` when the app has
    it). Returns the folder, or None when there was nothing to move.

    Order: the sidecar, the ledger, then the marker. Cut short, the old account either goes
    on (the engine replays from its ledger) or is refused as "missing ledger" until the
    command is run again; it never starts silently over."""
    ledger_path = ledger.default_path()
    lock = lock_path_default()
    lock.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise EngineBusy("engine lock held") from None
        files = [p for p in (coverage.default_path(), ledger_path,
                             ledger.marker_path(ledger_path)) if p.exists()]
        if not files:
            return None
        root = archive_root()
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        stamp, n = f"{now:%Y%m%d-%H%M%S}", 1
        target = root / stamp
        while True:
            try:
                target.mkdir(mode=0o700)
                break
            except FileExistsError:           # never write into an earlier archive
                n += 1
                target = root / f"{stamp}-{n}"
        for path in files:
            os.rename(path, target / path.name)
        return target
    finally:
        os.close(fd)


__all__ = ["reset", "archive_root"]
