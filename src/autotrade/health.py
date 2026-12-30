"""`lab health`: one screen on whether the running app and its daily inputs look alright.

Reads only: the app's own /healthz (no login, says nothing but ok), the two emergency-stop
flags, how fresh the app log and the daily-run markers are, and which AI accounts are on. It
never prints a secret and never changes anything. Each line is (level, text); level is
"ok", "warn" or "fail"."""
from __future__ import annotations

import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

from autotrade.data.store import data_root, use_mode

LOG_FRESH = timedelta(minutes=15)       # the app writes its log while it works
DAILY_FRESH = timedelta(days=4)         # weekend + a holiday between two daily runs


def _age(path: Path, now: datetime) -> timedelta | None:
    try:
        return now - datetime.fromtimestamp(path.stat().st_mtime)
    except OSError:
        return None


def check_app(url: str, fetch=None) -> tuple[str, str]:
    try:
        if fetch is not None:
            ok = fetch(url)
        else:
            with urllib.request.urlopen(url, timeout=3) as r:     # noqa: S310 (local only)
                ok = r.status == 200
    except Exception as e:
        return "fail", f"앱이 응답하지 않습니다 ({type(e).__name__})"
    return ("ok", "앱이 응답합니다") if ok else ("fail", "앱이 이상한 응답을 했습니다")


def check_stops() -> list[tuple[str, str]]:
    from autotrade.app.paper import control

    out = []
    for mode in ("paper", "live"):
        with use_mode(mode):
            on = control.stop_active()
        out.append(("warn", f"{mode} 비상 정지가 켜져 있습니다") if on
                   else ("ok", f"{mode} 비상 정지 꺼짐"))
    return out


def check_files(now: datetime, root: Path | None = None) -> list[tuple[str, str]]:
    root = root or data_root()
    out = []
    # the app writes app.log only at start-up; during the session its AI accounts and the mirror
    # write their own logs, so the freshest of them shows it is working
    paths = [root / "logs" / "app.log", *root.glob("bot/accounts/*/log.jsonl"),
             *root.glob("bot/accounts/*/ledger.jsonl"), root / "live" / "app" / "mirror-log.jsonl"]
    ages = [a for a in (_age(p, now) for p in paths) if a is not None]
    age = min(ages) if ages else None
    if age is None:
        out.append(("warn", "app.log가 없습니다"))
    elif age > LOG_FRESH and now.weekday() < 5 and 9 <= now.hour < 16:
        out.append(("warn", f"장중인데 앱 기록이 {int(age.total_seconds() // 60)}분째 조용합니다"))
    else:
        out.append(("ok", "앱 기록이 최근에 갱신됐습니다" if age <= LOG_FRESH else "앱 기록 (장 밖이라 조용함)"))
    done = sorted((root / "logs").glob("kr-done-*"), key=lambda p: p.stat().st_mtime)
    last = _age(done[-1], now) if done else None
    if last is None:
        out.append(("warn", "일일 국내 수집 완료 표시가 없습니다"))
    elif last > DAILY_FRESH:
        out.append(("fail", f"일일 국내 수집이 {last.days}일째 없습니다 ({done[-1].name})"))
    else:
        out.append(("ok", f"일일 국내 수집 최근: {done[-1].name}"))
    return out


def check_ai() -> list[tuple[str, str]]:
    from autotrade.bot import account

    names = list(account.ACCOUNTS)
    on, broken = [], []
    for n in names:
        settings, error = account.load(n)
        if error:
            broken.append(n)
        elif settings.on:
            on.append(n)
    out = [("ok", "켜진 AI 계좌: " + (", ".join(on) or "없음"))]
    if broken:
        out.append(("fail", "설정을 읽지 못한 AI 계좌: " + ", ".join(broken)))
    return out


def run(now: datetime | None = None, url: str = "http://127.0.0.1:8765/healthz",
        fetch=None) -> list[tuple[str, str]]:
    now = now or datetime.now()
    return [check_app(url, fetch), *check_stops(), *check_files(now), *check_ai()]
