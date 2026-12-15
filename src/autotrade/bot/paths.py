"""Where the bot's files are, and the ranking's version. Imports nothing heavy: the app reads
these at start and must not load the model library."""
from __future__ import annotations

from pathlib import Path

from autotrade.data.store import data_root

VERSION = "combined-1"
SURGE_VERSION = "surge-1"            # of the volume-surge ranking AI-4 buys
PROMPT_VERSION = "pick-1"            # of what AI-2 asks Claude


def bot_root() -> Path:
    return data_root() / "bot"


def scores_dir() -> Path:
    return bot_root() / "scores"


def picks_dir() -> Path:
    return bot_root() / "picks"


def surge_dir() -> Path:
    return bot_root() / "surge"


PLAN_VERSION = "plan-1"              # of what AI-3 asks Claude


def plans_dir() -> Path:
    return bot_root() / "plans"
