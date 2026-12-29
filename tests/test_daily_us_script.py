"""daily_us.sh: static checks and hermetic runs with a stub `uv`, `date` and `osascript`
(no network, no real data)."""
import os
import plistlib
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from autotrade.data.collect import market_today

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "daily_us.sh"
PLIST = ROOT / "scripts" / "com.autotrade.daily-us.plist"
KST = ZoneInfo("Asia/Seoul")
# Tuesday 15:00 KST = Tuesday 01:00 New York (winter)
NOW, DAY = "2026-12-01 15:00", "2026-12-01"


def _epoch(kst: str) -> int:
    return int(datetime.fromisoformat(kst).replace(tzinfo=KST).timestamp())


def test_daily_us_script_syntax():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_daily_us_files_never_collide_with_kr():
    text = SCRIPT.read_text()
    assert text.index("lab collect --market us") < text.index("lab alloc forward run --market us")
    assert "alloc-forward-us-latest.txt" in text
    assert '"$LOGDIR/.lock-us"' in text and '"$LOGDIR/.lock"' not in text
    assert "us-done-" in text and "us-fail-" in text
    assert "kr-done" not in text and "kr-fail" not in text


def test_daily_us_plist():
    d = plistlib.loads(PLIST.read_bytes())
    assert d["Label"] == "com.autotrade.daily-us"
    assert d["ProgramArguments"] == ["/bin/bash", "__ROOT__/scripts/daily_us.sh"]
    assert d["StandardOutPath"] == d["StandardErrorPath"] == "__ROOT__/data/logs/launchd-us.log"
    assert d["StartInterval"] == 3600 and d["RunAtLoad"] is True


def _exe(path: Path, body: str) -> Path:
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(0o755)
    return path


class Sandbox:
    def __init__(self, root: Path, registered=True, fail=""):
        self.root = root
        (root / "scripts").mkdir()
        shutil.copy(SCRIPT, root / "scripts" / "daily_us.sh")
        if registered:
            (root / "research").mkdir()
            (root / "research" / "forward-alloc-us.json").write_text("{}")
        bin_ = root / "bin"
        bin_.mkdir()
        # the real date at a fixed instant (BSD -r, else GNU -d @), honouring the caller's TZ
        _exe(bin_ / "date", '/bin/date -r "$FAKE_EPOCH" "$@" 2>/dev/null || '
             '/bin/date -d "@$FAKE_EPOCH" "$@"\n')
        self.uv = _exe(root / "uv", f'echo "$*" >>"{root}/calls"\n'
                       f'case "$*" in *"{fail or "never-matches"}"*) echo boom 403; exit 1 ;; '
                       'esac\necho "report of $*"\n')
        self.notify = _exe(root / "osascript", f'echo "$*" >>"{root}/notes"\n')
        self.logs = root / "data" / "logs"

    def run(self, kst=NOW):
        env = {"PATH": f"{self.root}/bin:/usr/bin:/bin", "HOME": str(self.root),
               "UV": str(self.uv), "OSASCRIPT": str(self.notify),
               "FAKE_EPOCH": str(_epoch(kst))}
        return subprocess.run(["/bin/bash", str(self.root / "scripts" / "daily_us.sh")],
                              env=env, check=True, capture_output=True, text=True)

    def lines(self, name):
        p = self.root / name
        return p.read_text().splitlines() if p.exists() else []


@pytest.mark.parametrize("kst", [
    "2026-07-07 07:00",     # summer: Tue morning KST is still Monday in New York
    "2026-07-07 12:59",     # summer: New York Mon 23:59
    "2026-12-01 07:00",     # winter: New York Mon 17:00, Monday's bar not storable yet
    "2026-12-01 13:59",     # winter: New York Mon 23:59
    "2026-12-06 14:00",     # New York Sunday 00:00
    "2026-12-07 20:00",     # New York Monday 06:00
])
def test_waits_until_the_session_can_be_stored(tmp_path, kst):
    box = Sandbox(tmp_path)
    box.run(kst)
    assert box.lines("calls") == []
    assert not list(box.logs.glob("us-done-*"))


@pytest.mark.parametrize("kst,day", [
    ("2026-07-07 13:00", "2026-07-07"),     # summer: New York Tue 00:00
    ("2026-12-01 14:00", "2026-12-01"),     # winter: New York Tue 00:00
    ("2026-07-11 13:00", "2026-07-11"),     # summer Saturday: Friday's bar
    ("2026-12-05 14:00", "2026-12-05"),     # winter Saturday: Friday's bar
    ("2026-12-06 13:59", "2026-12-05"),     # still Saturday in New York
    ("2026-11-03 14:00", "2026-11-03"),     # first Tuesday after DST ends
    ("2027-03-16 13:00", "2027-03-16"),     # first Tuesday after DST starts
])
def test_runs_once_per_new_york_date(tmp_path, kst, day):
    box = Sandbox(tmp_path)
    box.logs.mkdir(parents=True)
    (box.logs / ".lock").mkdir()                       # a KR run in progress
    r = box.run(kst)
    assert r.stderr == ""
    assert box.lines("calls") == ["run lab collect --market us",
                                  "run lab alloc forward run --market us"]
    assert [p.name for p in box.logs.glob("us-done-*")] == [f"us-done-{day}"]
    assert (box.logs / f"us-{day}.log").exists()
    assert (box.logs / "alloc-forward-us-latest.txt").read_text().startswith(
        "report of run lab alloc forward run")
    assert not (box.logs / ".lock-us").exists() and (box.logs / ".lock").exists()
    box.run(kst)
    assert len(box.lines("calls")) == 2
    # collect stores bars dated before New York's date: the session before `day` is in
    now = pd.Timestamp(_epoch(kst), unit="s", tz="UTC")
    assert market_today("us", now) == pd.Timestamp(day)


def test_skips_forward_until_registered(tmp_path):
    box = Sandbox(tmp_path, registered=False)
    box.run()
    assert box.lines("calls") == ["run lab collect --market us"]
    assert (box.logs / f"us-done-{DAY}").exists()
    assert "not registered" in (box.logs / f"us-{DAY}.log").read_text()


@pytest.mark.parametrize("fail", ["lab collect", "alloc forward run"])
def test_failure_notifies_and_stops_after_three(tmp_path, fail):
    box = Sandbox(tmp_path, fail=fail)
    for _ in range(5):
        box.run()
    assert sum("collect --market us" in c for c in box.lines("calls")) == 3
    assert (box.logs / f"us-fail-{DAY}").read_text().strip() == "3"
    assert not (box.logs / f"us-done-{DAY}").exists()
    assert len(box.lines("notes")) == 3


def test_a_held_lock_blocks(tmp_path):
    box = Sandbox(tmp_path)
    (box.logs / ".lock-us").mkdir(parents=True)
    (box.logs / ".lock-us" / "pid").write_text(str(os.getpid()))      # a live owner
    box.run()
    assert box.lines("calls") == [] and (box.logs / ".lock-us").exists()


def test_a_lock_left_by_a_dead_process_is_cleared(tmp_path):
    box = Sandbox(tmp_path)
    (box.logs / ".lock-us").mkdir(parents=True)
    (box.logs / ".lock-us" / "pid").write_text("999999")             # nobody has this pid
    box.run()
    assert box.lines("calls") != []
