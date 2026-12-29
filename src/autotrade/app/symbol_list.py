"""A short, ordered list of stock codes kept in one JSON file of the app folder."""
from __future__ import annotations

import json
import threading
from pathlib import Path

from autotrade.app import stocks
from autotrade.atomicio import atomic_write_json
from autotrade.data.store import app_dir


class SymbolList:
    def __init__(self, filename: str, *, full_message: str, unreadable: str,
                 max_items: int = 30):
        self.filename = filename
        self.MAX_ITEMS = max_items
        self.UNREADABLE = unreadable
        self._full = full_message
        self._lock = threading.Lock()

    def path(self) -> Path:
        return app_dir() / self.filename

    def load(self) -> list[str] | None:
        """The codes in the order they were added: [] without a file, None when it cannot be
        read or is not a list of stock codes."""
        try:
            items = json.loads(self.path().read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError):
            return None
        if not isinstance(items, list) or not all(
                isinstance(s, str) and stocks.SYMBOL_RE.fullmatch(s) for s in items):
            return None
        return items

    def _write(self, items: list[str]) -> None:
        atomic_write_json(self.path(), items, dir_mode=0o700)

    def add(self, symbol: str) -> str | None:
        """None when `symbol` is on the list now, else why it was not added."""
        if stocks.lookup(symbol) is None:
            return "저장된 국내 종목이 아니라 담지 않았습니다"
        with self._lock:
            items = self.load()
            if items is None:
                return self.UNREADABLE
            if symbol in items:
                return None
            if len(items) >= self.MAX_ITEMS:
                return self._full.format(n=self.MAX_ITEMS)
            self._write([*items, symbol])
        return None

    def remove(self, symbol: str) -> str | None:
        with self._lock:
            items = self.load()
            if items is None:
                return self.UNREADABLE
            if symbol in items:
                self._write([s for s in items if s != symbol])
        return None
