"""Emergency stop flag (`data/app/stop.json`).

The flag blocks every new buy. It lives under `data/app/` (not `paper/`) so the same flag
also covers live orders later. It is engaged from the app or the CLI, released only from the
Mac CLI (`lab app resume`). Fail-safe: anything other than "the file is certainly absent"
counts as active — an unreadable directory, a directory where the file should be, a broken
data root.
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from autotrade.data.store import data_root

KST = ZoneInfo("Asia/Seoul")
UNREADABLE = "정지 표시 파일을 읽을 수 없습니다"


def stop_path() -> Path:
    return data_root() / "app" / "stop.json"


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError:
        pass  # some file systems refuse directory fsync
    finally:
        os.close(fd)


def engage_stop(reason: str, *, now: datetime | None = None) -> None:
    """Write the flag atomically (tmp + fsync + rename, mode 0600)."""
    if not isinstance(reason, str):
        raise TypeError("reason must be a string")
    at = now or datetime.now(KST)
    p = stop_path()
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex}.tmp")
    data = json.dumps({"reason": reason, "at": at.isoformat()}, ensure_ascii=False).encode()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, p)
    _sync_dir(p.parent)


def release_stop() -> None:
    """CLI only. Removing an absent flag is harmless."""
    p = stop_path()
    try:
        p.unlink()
    except FileNotFoundError:
        return
    _sync_dir(p.parent)


def stop_active() -> bool:
    """True unless the flag file is certainly absent."""
    try:
        os.stat(stop_path())
    except FileNotFoundError:
        return False
    except Exception:
        return True
    return True


def stop_info() -> dict | None:
    """{"reason", "at"} for display, None when inactive; unreadable → a generic reason."""
    if not stop_active():
        return None
    try:
        d = json.loads(stop_path().read_text(encoding="utf-8"))
        if isinstance(d, dict) and isinstance(d.get("reason"), str):
            return {"reason": d["reason"], "at": d.get("at")}
    except Exception:
        pass
    return {"reason": UNREADABLE, "at": None}
