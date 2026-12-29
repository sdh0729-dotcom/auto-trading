"""The live app's own switches (`live-state.json`) and its buy limits (`limits.json`).

`enabled` is off until the user turns it on (PIN). `first_order_done` stays False until a first
real buy has filled AND its protection is registered: until then a buy is limited to 1 share.
Limits have no defaults: all five must be given, as whole won (or a count), above 0."""
from __future__ import annotations

import json
from pathlib import Path

from autotrade.atomicio import atomic_write_json
from autotrade.app.paper.limits import LIMIT_KEYS, limits_path
from autotrade.data.store import app_dir


def _state_path() -> Path:
    return app_dir() / "live-state.json"


def _atomic(path: Path, content: dict) -> None:
    atomic_write_json(path, content, ensure_ascii=False, indent=1, sort_keys=True)


def load_state() -> dict:
    """{"enabled": bool, "first_order_done": bool}; a missing or damaged file is the safe
    default (off, first order not done)."""
    try:
        raw = json.loads(_state_path().read_text(encoding="utf-8"))
        if (isinstance(raw, dict) and type(raw.get("enabled")) is bool
                and type(raw.get("first_order_done")) is bool):
            return {"enabled": raw["enabled"], "first_order_done": raw["first_order_done"]}
    except (OSError, ValueError):
        pass
    return {"enabled": False, "first_order_done": False}


def _save(state: dict) -> None:
    _atomic(_state_path(), state)


def set_enabled(on: bool) -> None:
    _save({**load_state(), "enabled": bool(on)})


def mark_first_order_done() -> None:
    _save({**load_state(), "first_order_done": True})


def write_limits(values: dict) -> None:
    if set(values) != set(LIMIT_KEYS):
        raise ValueError("한도 다섯 가지를 모두 넣어 주십시오")
    for k, v in values.items():
        if type(v) is not int or v <= 0:
            raise ValueError(f"{k}는 0보다 큰 정수여야 합니다")
    _atomic(limits_path(), {k: values[k] for k in LIMIT_KEYS})
