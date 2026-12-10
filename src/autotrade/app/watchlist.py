"""The watchlist: stock codes the user follows, in data/app/watchlist.json (a JSON list of codes
in the order they were added).

Only for looking: it is not the paper auto-buy basket (data/app/basket.json, `basket.py`) and
nothing in the engine or the auto rules reads it."""
from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path

from autotrade.app import stocks
from autotrade.data.store import data_root

MAX_ITEMS = 30        # equal to what one page asks Toss for (tossview.MAX_SYMBOLS)
UNREADABLE = "관심 종목 파일(watchlist.json)을 읽을 수 없어 바꾸지 않았습니다"
_lock = threading.Lock()


def path() -> Path:
    return data_root() / "app" / "watchlist.json"


def load() -> list[str] | None:
    """The codes in the order added: [] without a file, None when it cannot be read or is not
    a list of stock codes."""
    try:
        items = json.loads(path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        return None
    if not isinstance(items, list) or not all(
            isinstance(s, str) and stocks.SYMBOL_RE.fullmatch(s) for s in items):
        return None
    return items


def _write(items: list[str]) -> None:
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")   # 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(items, f)
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def add(symbol: str) -> str | None:
    """None when `symbol` is on the list now, else why it was not added."""
    if stocks.lookup(symbol) is None:
        return "저장된 국내 종목이 아니라 담지 않았습니다"
    with _lock:
        items = load()
        if items is None:
            return UNREADABLE
        if symbol in items:
            return None
        if len(items) >= MAX_ITEMS:
            return f"관심 종목은 {MAX_ITEMS}개까지입니다"
        _write([*items, symbol])
    return None


def remove(symbol: str) -> str | None:
    with _lock:
        items = load()
        if items is None:
            return UNREADABLE
        if symbol in items:
            _write([s for s in items if s != symbol])
    return None
