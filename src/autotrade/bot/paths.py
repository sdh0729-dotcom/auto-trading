"""Where the bot's files are, and the ranking's version. Imports nothing heavy: the app reads
these at start and must not load the model library."""
from __future__ import annotations

from pathlib import Path

from autotrade.data.store import data_root

VERSION = "combined-1"


def bot_root() -> Path:
    return data_root() / "bot"


def scores_dir() -> Path:
    return bot_root() / "scores"
