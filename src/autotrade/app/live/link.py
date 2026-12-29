"""The link file: which Toss order / conditional order belongs to which ledger order /
protection, and how sure we are of it.

The paper ledger names its orders `paper-<seq>` and protections `oco-<seq>`; Toss answers with
opaque ids. The ledger's event vocabulary is left alone and this file sits beside it
(`<app dir>/paper/toss-link.json`, written atomically, mode 0600). `state` of an entry:
- `sending`   : the request is about to go (or went and nothing is known): treated as unknown
                after a restart
- `accepted`  : Toss answered with its id
- `unknown`   : sent, no usable answer: look it up, never send it again
- `refused`   : Toss refused it (the ledger order is rejected)
- `void`      : a person closed it without knowing what became of it (`live/resolve.py`)
Every write replaces the file whole (tmp + fsync + rename) under one lock."""
from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime
from pathlib import Path

from autotrade.data.store import app_dir

STATES = ("sending", "accepted", "unknown", "refused", "void")
KINDS = ("orders", "protections")


class LinkError(Exception):
    """The link file cannot be read or is inconsistent: the live app takes no orders."""


def default_path() -> Path:
    return app_dir() / "paper" / "toss-link.json"


class LinkFile:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else default_path()
        self._lock = threading.RLock()

    # ------------------------------------------------------------ reading
    def _read(self) -> dict:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"orders": {}, "protections": {}}
        except (OSError, ValueError) as e:
            raise LinkError(f"대응 파일을 읽을 수 없습니다({type(e).__name__})") from None
        if (not isinstance(raw, dict) or set(raw) != set(KINDS)
                or not all(isinstance(raw[k], dict) for k in KINDS)):
            raise LinkError("대응 파일의 모양이 올바르지 않습니다")
        for kind in KINDS:
            for key, entry in raw[kind].items():
                if (not isinstance(entry, dict) or entry.get("state") not in STATES
                        or not isinstance(entry.get("client_order_id"), str)):
                    raise LinkError(f"대응 파일의 {kind} {key!r} 항목이 올바르지 않습니다")
        return raw

    def snapshot(self) -> dict:
        with self._lock:
            return self._read()

    def get(self, kind: str, key: str) -> dict | None:
        entry = self.snapshot()[kind].get(key)
        return dict(entry) if entry is not None else None

    def find(self, kind: str, **match) -> list[tuple[str, dict]]:
        return [(k, dict(v)) for k, v in self.snapshot()[kind].items()
                if all(v.get(f) == want for f, want in match.items())]

    # ------------------------------------------------------------ writing
    def put(self, kind: str, key: str, **fields) -> dict:
        """Create or update one entry (fields given replace those stored)."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if "state" in fields and fields["state"] not in STATES:
            raise ValueError(f"state must be one of {STATES}")
        for name, value in fields.items():
            if isinstance(value, datetime):
                fields[name] = value.isoformat()
        with self._lock:
            data = self._read()
            entry = {**data[kind].get(key, {}), **fields}
            if "state" not in entry or "client_order_id" not in entry:
                raise ValueError("a new entry needs a state and a client_order_id")
            data[kind][key] = entry
            self._write(data)
            return dict(entry)

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                os.fchmod(f.fileno(), 0o600)
                json.dump(data, f, ensure_ascii=False, sort_keys=True, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
