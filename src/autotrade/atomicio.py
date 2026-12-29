"""Write a file whole or not at all: a temp file in the same folder, fsync, then rename."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def atomic_write_text(path: Path, text: str, *, mode: int = 0o600, fsync: bool = True,
                      dir_mode: int | None = None) -> None:
    """Replace `path` with `text` at once. The temp name is unique, so two writers never share
    one; the file is readable by this user only unless `mode` says otherwise."""
    path = Path(path)
    if dir_mode is None:
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True, mode=dir_mode)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            os.fchmod(f.fileno(), mode)
            f.write(text)
            if fsync:
                f.flush()
                os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, data: Any, *, mode: int = 0o600, fsync: bool = True,
                      dir_mode: int | None = None, **dump) -> None:
    atomic_write_text(path, json.dumps(data, **dump), mode=mode, fsync=fsync, dir_mode=dir_mode)
