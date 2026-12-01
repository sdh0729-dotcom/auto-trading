"""Password, session cookie and login limiter of the app.

data/app/auth.json (mode 0600) holds a salted scrypt hash of the password, a random key
that signs session cookies and CSRF tokens, and a session generation; the password itself is
never stored. The file is read on every use, so `lab app set-password` ends the sessions of a
running server at once and clears its login lock, and a logout (`revoke_sessions`) ends the
sessions of every device. A missing or unreadable file refuses everything."""
from __future__ import annotations

import fcntl
import hashlib
import hmac
import json
import math
import os
import secrets
import tempfile
import threading
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Literal

from autotrade.data.store import data_root

MIN_PASSWORD = 8
SESSION_S = 12 * 3600
CLOCK_SKEW_S = 60            # how far the clock may step back under a live session
MAX_FAILURES = 5
LOCK_STEPS_S = (300, 900, 3600)    # consecutive lockouts; the last one repeats
SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1, "dklen": 32}     # 16 MB of memory per check
SALT_BYTES = 16
KEY_BYTES = 32


@dataclass(frozen=True)
class _Auth:
    salt: bytes
    hash: bytes
    session_key: bytes
    generation: int = 0


def _path() -> Path:
    return data_root() / "app" / "auth.json"


def _load() -> _Auth | None:
    try:
        raw = json.loads(_path().read_text(encoding="utf-8"))
        generation = raw.get("generation", 0)
        auth = _Auth(*(bytes.fromhex(raw[k]) for k in ("salt", "hash", "session_key")),
                     generation=generation)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if type(generation) is not int or generation < 0:      # bool is no generation
        return None
    sizes = (len(auth.salt), len(auth.hash), len(auth.session_key))
    return auth if sizes == (SALT_BYTES, SCRYPT["dklen"], KEY_BYTES) else None


def _write(auth: _Auth) -> None:
    """Replace the file at once (never half written), readable by this user only."""
    content = {"salt": auth.salt.hex(), "hash": auth.hash.hex(),
               "session_key": auth.session_key.hex(), "generation": auth.generation}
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


@contextmanager
def _exclusive():
    """One writer of auth.json at a time, across processes: a logout in the server must not
    write back the old password over a `lab app set-password` that ran in between. The lock is
    taken on the folder itself, so that no lock file is left next to auth.json."""
    folder = _path().parent
    folder.mkdir(parents=True, exist_ok=True)
    fd = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)                     # closing releases the lock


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
    auth = _Auth(salt, _hash(pw, salt), secrets.token_bytes(KEY_BYTES))
    with _exclusive():
        _write(auth)


def revoke_sessions() -> None:
    """End every session on every device (a logout); the password stays. Nothing happens
    without a valid password file: then no session is valid anyway."""
    if _load() is None:
        return
    with _exclusive():
        auth = _load()
        if auth is not None:
            _write(replace(auth, generation=auth.generation + 1))


class PasswordChanged(RuntimeError):
    """The password was set again between checking it and signing the session."""


def verify_password(pw: str) -> bytes | None:
    """The salt of the password `pw` was checked against, when it is right; else None. Hand
    it to `make_session`, so that a cookie is only signed for the password that was checked."""
    auth = _load()
    if auth is None or not hmac.compare_digest(_hash(pw, auth.salt), auth.hash):
        return None
    return auth.salt


def check_password(pw: str) -> bool:
    return verify_password(pw) is not None


def _sign(key: bytes, payload: str) -> str:
    return hmac.new(key, payload.encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()


def _session_mac(auth: _Auth, payload: str) -> str:
    # the generation is signed but not in the cookie: a logout changes it, which ends the
    # cookies of every device. "session|" keeps these apart from the CSRF tokens.
    return _sign(auth.session_key, f"session|{auth.generation}|{payload}")


def make_session(now: float, verified: bytes | None = None) -> str:
    """A cookie value `<expiry>.<random>.<HMAC-SHA256>`, valid for 12 hours from `now` and
    until the next logout. With `verified` (from `verify_password`) it raises PasswordChanged
    when the stored password is no longer the one that was checked."""
    auth = _load()
    if auth is None:
        raise RuntimeError("no password is set")
    if verified is not None and not hmac.compare_digest(auth.salt, verified):
        raise PasswordChanged("the password changed after it was checked")
    payload = f"{int(now) + SESSION_S}.{secrets.token_hex(16)}"
    return f"{payload}.{_session_mac(auth, payload)}"


def valid_session(cookie: str | None, now: float) -> bool:
    auth = _load()
    if auth is None or not cookie:
        return False
    payload, _, signature = cookie.rpartition(".")
    # bytes: compare_digest raises on non-ASCII str
    if not hmac.compare_digest(_session_mac(auth, payload).encode(),
                               signature.encode("utf-8", "surrogatepass")):
        return False
    # signed by us, so the expiry is the number make_session wrote
    expires = int(payload.partition(".")[0])
    return now < expires <= now + SESSION_S + CLOCK_SKEW_S


def csrf_token(cookie: str) -> str:
    """The token every form of the session's pages carries: an HMAC of the session cookie."""
    auth = _load()
    if auth is None:
        raise RuntimeError("no password is set")
    return _csrf_mac(auth, cookie)


def _csrf_mac(auth: _Auth, cookie: str) -> str:
    # "csrf|": a token shown in a page must never be a valid session signature
    return _sign(auth.session_key, f"csrf|{cookie}")


def check_csrf(cookie: str | None, token: str | None) -> bool:
    auth = _load()
    if auth is None or not cookie or not token:
        return False
    # bytes: compare_digest raises on non-ASCII str
    return hmac.compare_digest(_csrf_mac(auth, cookie).encode(),
                               token.encode("utf-8", "surrogatepass"))


def _password_stamp() -> bytes | None:
    """The salt of the stored password: new with every `set_password`, even of the same text."""
    auth = _load()
    return None if auth is None else auth.salt


class LoginLimiter:
    """5 failed logins in a row lock every login: 5 minutes, then 15 minutes, then an hour
    for each further lockout in a row. A correct login resets the escalation, and so does a
    new password (`lab app set-password` on the Mac), which also lifts a running lock. One
    counter for everybody: behind the proxy all requests come from this Mac. Kept in memory.

    A new password is a stamp (salt) other than the last one read. A read that fails (None:
    no file, a broken one, no file descriptor left) changes nothing, so that failing reads
    cannot be used to clear the lock; the first stamp read is taken as it is."""

    def __init__(self, clock: Callable[[], float] = time.time,
                 stamp: Callable[[], object] = _password_stamp):
        self._clock, self._stamp = clock, stamp
        self._lock = threading.Lock()
        self._seen: object = stamp()
        self._failures = 0
        self._lockouts = 0
        self._locked_until: float | None = None

    def _follow_password(self) -> None:
        stamp = self._stamp()
        if stamp is None:
            return
        if self._seen is None:
            self._seen = stamp
        elif stamp != self._seen:
            self._seen = stamp
            self._failures, self._lockouts, self._locked_until = 0, 0, None

    def locked_for(self) -> int:
        """Whole seconds until logins open again (rounded up), 0 when not locked."""
        with self._lock:
            self._follow_password()
            if self._locked_until is None:
                return 0
            return max(0, math.ceil(self._locked_until - self._clock()))

    def attempt(self, check: Callable[[], bool]) -> Literal["ok", "wrong", "locked"]:
        """Run `check` (is the password right?) unless locked. One attempt at a time, so
        that parallel requests cannot get more guesses than the limit."""
        with self._lock:
            self._follow_password()
            if self._locked_until is not None:
                if self._clock() < self._locked_until:
                    return "locked"
                self._locked_until, self._failures = None, 0
            if check():
                self._failures = self._lockouts = 0
                return "ok"
            self._failures += 1
            if self._failures >= MAX_FAILURES:
                step = LOCK_STEPS_S[min(self._lockouts, len(LOCK_STEPS_S) - 1)]
                self._lockouts += 1
                self._locked_until = self._clock() + step
            return "wrong"
