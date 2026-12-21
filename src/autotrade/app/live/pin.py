"""The live app's PIN: a second secret (6 digits) asked for when live trading is switched on,
when limits change, when an emergency stop is lifted and on every real order. Stored as a
scrypt hash in the live folder (`pin.json`, mode 0600). Five wrong PINs in a row lock every
PIN check, the same way the login does (`security.LoginLimiter`)."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
from pathlib import Path
from typing import Literal

from autotrade.app.security import KEY_BYTES, SALT_BYTES, SCRYPT, LoginLimiter
from autotrade.data.store import app_dir

PIN_RE = re.compile(r"[0-9]{6}")


def _path() -> Path:
    return app_dir() / "pin.json"


def _hash(pin: str, salt: bytes) -> bytes:
    return hashlib.scrypt(pin.encode("ascii"), salt=salt, **SCRYPT)


def _load() -> tuple[bytes, bytes] | None:
    try:
        raw = json.loads(_path().read_text(encoding="utf-8"))
        salt, digest = bytes.fromhex(raw["salt"]), bytes.fromhex(raw["hash"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return (salt, digest) if (len(salt), len(digest)) == (SALT_BYTES, SCRYPT["dklen"]) else None


def has_pin() -> bool:
    return _load() is not None


def set_pin(pin: str) -> None:
    if not isinstance(pin, str) or not PIN_RE.fullmatch(pin):
        raise ValueError("PIN은 숫자 6자리여야 합니다")
    salt = secrets.token_bytes(SALT_BYTES)
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".pin.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            os.fchmod(f.fileno(), 0o600)
            json.dump({"salt": salt.hex(), "hash": _hash(pin, salt).hex()}, f)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _stamp():
    loaded = _load()
    return None if loaded is None else loaded[0]


def _check(pin: str) -> bool:
    loaded = _load()
    if loaded is None or not isinstance(pin, str) or not PIN_RE.fullmatch(pin):
        return False
    return hmac.compare_digest(_hash(pin, loaded[0]), loaded[1])


class PinGuard:
    """One guard per process: the failure count lives in memory, like the login's."""

    def __init__(self, limiter: LoginLimiter | None = None):
        self._limiter = limiter or LoginLimiter(stamp=_stamp)

    def verify(self, pin: str) -> Literal["ok", "wrong", "locked", "unset"]:
        if not has_pin():
            return "unset"
        return self._limiter.attempt(lambda: _check(pin))

    def locked_for(self) -> int:
        return self._limiter.locked_for()


__all__ = ["PinGuard", "has_pin", "set_pin", "PIN_RE", "KEY_BYTES"]
