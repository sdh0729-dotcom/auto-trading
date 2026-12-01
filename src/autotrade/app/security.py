"""Password, session cookie and login limiter of the app.

data/app/auth.json (mode 0600) holds a salted scrypt hash of the password and a random key
that signs session cookies; the password itself is never stored. The file is read on every
use, so `lab app set-password` ends the sessions of a running server at once. A missing or
unreadable file refuses everything."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import tempfile
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from autotrade.data.store import data_root

MIN_PASSWORD = 8
SESSION_S = 12 * 3600
CLOCK_SKEW_S = 60            # how far the clock may step back under a live session
MAX_FAILURES = 5
LOCK_S = 300
SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1, "dklen": 32}     # 16 MB of memory per check
SALT_BYTES = 16
KEY_BYTES = 32


@dataclass(frozen=True)
class _Auth:
    salt: bytes
    hash: bytes
    session_key: bytes


def _path() -> Path:
    return data_root() / "app" / "auth.json"


def _load() -> _Auth | None:
    try:
        raw = json.loads(_path().read_text(encoding="utf-8"))
        auth = _Auth(*(bytes.fromhex(raw[k]) for k in ("salt", "hash", "session_key")))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    sizes = (len(auth.salt), len(auth.hash), len(auth.session_key))
    return auth if sizes == (SALT_BYTES, SCRYPT["dklen"], KEY_BYTES) else None


def _hash(password: str, salt: bytes) -> bytes:
    # NFC: the same Korean password may arrive composed or decomposed, depending on the device
    data = unicodedata.normalize("NFC", password).encode("utf-8", "surrogatepass")
    return hashlib.scrypt(data, salt=salt, **SCRYPT)


def has_password() -> bool:
    return _load() is not None


def set_password(pw: str) -> None:
    """Store a new password and a new session key, which ends every existing session."""
    if len(pw) < MIN_PASSWORD:
        raise ValueError(f"비밀번호는 {MIN_PASSWORD}자 이상이어야 합니다")
    salt = secrets.token_bytes(SALT_BYTES)
    content = {"salt": salt.hex(), "hash": _hash(pw, salt).hex(),
               "session_key": secrets.token_bytes(KEY_BYTES).hex()}
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            os.fchmod(f.fileno(), 0o600)
            json.dump(content, f)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def check_password(pw: str) -> bool:
    auth = _load()
    return auth is not None and hmac.compare_digest(_hash(pw, auth.salt), auth.hash)


def _sign(key: bytes, payload: str) -> str:
    return hmac.new(key, payload.encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()


def make_session(now: float) -> str:
    """A cookie value `<expiry>.<random>.<HMAC-SHA256>`, valid for 12 hours from `now`."""
    auth = _load()
    if auth is None:
        raise RuntimeError("no password is set")
    payload = f"{int(now) + SESSION_S}.{secrets.token_hex(16)}"
    return f"{payload}.{_sign(auth.session_key, payload)}"


def valid_session(cookie: str | None, now: float) -> bool:
    auth = _load()
    if auth is None or not cookie:
        return False
    payload, _, signature = cookie.rpartition(".")
    # bytes: compare_digest raises on non-ASCII str
    if not hmac.compare_digest(_sign(auth.session_key, payload).encode(),
                               signature.encode("utf-8", "surrogatepass")):
        return False
    # signed by us, so the expiry is the number make_session wrote
    expires = int(payload.partition(".")[0])
    return now < expires <= now + SESSION_S + CLOCK_SKEW_S


class LoginLimiter:
    """5 failed logins in a row lock every login for 5 minutes. One counter for everybody:
    behind the proxy all requests come from this Mac. Kept in memory."""

    def __init__(self, clock: Callable[[], float] = time.time):
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._locked_until: float | None = None

    def attempt(self, check: Callable[[], bool]) -> Literal["ok", "wrong", "locked"]:
        """Run `check` (is the password right?) unless locked. One attempt at a time, so
        that parallel requests cannot get more guesses than the limit."""
        with self._lock:
            if self._locked_until is not None:
                if self._clock() < self._locked_until:
                    return "locked"
                self._locked_until, self._failures = None, 0
            if check():
                self._failures = 0
                return "ok"
            self._failures += 1
            if self._failures >= MAX_FAILURES:
                self._locked_until = self._clock() + LOCK_S
            return "wrong"
