"""daily_us.sh: static checks and hermetic runs with a stub `uv`, `date` and `osascript`
(no network, no real data)."""
import plistlib
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "daily_us.sh"
PLIST = ROOT / "scripts" / "com.autotrade.daily-us.plist"
DAY = "2026-12-01"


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
        _exe(bin_ / "date", 'case "${1:-}" in\n  +%F) echo ' + DAY + ' ;;\n'
             '  +%u) echo "$FAKE_DOW" ;;\n  +%H) echo "$FAKE_HOUR" ;;\n'
             '  *) echo now ;;\nesac\n')
        self.uv = _exe(root / "uv", f'echo "$*" >>"{root}/calls"\n'
                       f'case "$*" in *"{fail or "never-matches"}"*) echo boom 403; exit 1 ;; '
                       'esac\necho "report of $*"\n')
        self.notify = _exe(root / "osascript", f'echo "$*" >>"{root}/notes"\n')
        self.logs = root / "data" / "logs"

    def run(self, dow=2, hour="08"):
        env = {"PATH": f"{self.root}/bin:/usr/bin:/bin", "HOME": str(self.root),
               "UV": str(self.uv), "OSASCRIPT": str(self.notify), "FAKE_DOW": str(dow),
               "FAKE_HOUR": hour}
        return subprocess.run(["/bin/bash", str(self.root / "scripts" / "daily_us.sh")],
                              env=env, check=True, capture_output=True, text=True)

    def lines(self, name):
        p = self.root / name
        return p.read_text().splitlines() if p.exists() else []


@pytest.mark.parametrize("dow,hour", [(1, "09"), (7, "09"), (2, "00"), (2, "06")])
def test_waits_for_a_closed_us_session(tmp_path, dow, hour):
    box = Sandbox(tmp_path)
    box.run(dow, hour)
    assert box.lines("calls") == [] and not (box.logs / f"us-done-{DAY}").exists()


@pytest.mark.parametrize("dow,hour", [(2, "07"), (6, "08"), (4, "09"), (3, "23")])
def test_runs_once_after_the_close(tmp_path, dow, hour):
    box = Sandbox(tmp_path)
    box.logs.mkdir(parents=True)
    (box.logs / ".lock").mkdir()                       # a KR run in progress
    r = box.run(dow, hour)
    assert r.stderr == ""
    assert box.lines("calls") == ["run lab collect --market us",
                                  "run lab alloc forward run --market us"]
    assert (box.logs / f"us-done-{DAY}").exists()
    assert (box.logs / "alloc-forward-us-latest.txt").read_text().startswith(
        "report of run lab alloc forward run")
    assert not (box.logs / ".lock-us").exists() and (box.logs / ".lock").exists()
    box.run(dow, hour)
    assert len(box.lines("calls")) == 2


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
    box.run()
    assert box.lines("calls") == [] and (box.logs / ".lock-us").exists()
