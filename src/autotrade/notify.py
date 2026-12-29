"""A short macOS notification for what needs a person (never raises, never sends a secret).

Rate limited: the same key is shown once per `every` (default an hour), so a standing problem
does not ring all day. Off under pytest and when AUTOTRADE_NOTIFY=0 (set 'webhook' support
later if wanted: only this module would change)."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time

log = logging.getLogger(__name__)

_last: dict[str, float] = {}
_lock = threading.Lock()


def enabled() -> bool:
    return (sys.platform == "darwin" and os.environ.get("AUTOTRADE_NOTIFY", "1") != "0"
            and "PYTEST_CURRENT_TEST" not in os.environ)


def alert(key: str, text: str, *, every: float = 3600, now=time.monotonic,
          send=None) -> bool:
    """True when a notification was sent now."""
    with _lock:
        last = _last.get(key)
        if last is not None and now() - last < every:
            return False
        _last[key] = now()
    if send is None:
        if not enabled():
            return False
        send = _osascript
    try:
        send(text)
    except Exception as e:
        log.info("notification failed: %s", type(e).__name__)
        return False
    return True


def _osascript(text: str) -> None:
    clean = text.replace("\\", " ").replace('"', "'")[:180]
    subprocess.run(["/usr/bin/osascript", "-e",
                    f'display notification "{clean}" with title "auto-trading"'],
                   timeout=5, check=False, capture_output=True)
