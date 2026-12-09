"""daily_kr.sh 정적 검사 (네트워크·실데이터 없음)."""
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "daily_kr.sh"


def test_daily_script_collects_events_after_bars():
    text = SCRIPT.read_text()
    collect = text.index("lab collect --market kr")
    events = text.index("collect-events --market kr")
    forward = text.index("lab forward --market kr")
    assert collect < events < forward
    # best-effort step: never joined by && / || into the chain guarding kr-done
    for line in text.splitlines():
        if "collect-events --market kr" in line and not line.lstrip().startswith("#"):
            assert "&&" not in line and "||" not in line
    assert events < text.index('touch "$LOGDIR/kr-done-$TODAY"')


def test_daily_script_syntax():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def run_twice(tmp_path, pick_exit=0, score_exit=0, dow=2, events_failed=False):
    """Run the script twice with a fake uv and clock, the day's bars already done."""
    import os
    import shutil
    import subprocess

    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPT, root / "scripts" / SCRIPT.name)
    logs = root / "data" / "logs"
    logs.mkdir(parents=True)
    (logs / "kr-done-2026-12-08").touch()
    if events_failed:
        (logs / "events-fail-2026-12-08").touch()
    calls = tmp_path / "calls"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = (f'echo "$@" >>"{calls}"\ncase "$3 $4" in "bot pick") exit {pick_exit};; '
          f'"bot score") exit {score_exit};; esac')
    for name, body in (("uv", uv),
                       ("date", f'case "$1" in +%F) echo 2026-12-08;; +%u) echo {dow};; '
                                '*) echo now;; esac')):
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    env = {**os.environ, "UV": str(bin_dir / "uv"), "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    for _ in range(2):
        subprocess.run(["bash", str(root / "scripts" / SCRIPT.name)], env=env, check=True)
    return calls.read_text().splitlines(), logs


STEPS = ["run lab bot refresh", "run lab bot score", "run lab bot pick"]


def test_bot_steps_follow_a_finished_day_once(tmp_path):
    calls, logs = run_twice(tmp_path)
    assert calls == STEPS
    assert (logs / "bot-done-2026-12-08").exists() and (logs / "pick-done-2026-12-08").exists()


def test_pick_while_ai2_is_off_is_neither_done_nor_failed(tmp_path):
    calls, logs = run_twice(tmp_path, pick_exit=3)
    assert calls == [*STEPS, "run lab bot pick"]
    assert not list(logs.glob("pick-*"))


def test_a_failed_pick_is_counted_apart_from_the_score(tmp_path):
    calls, logs = run_twice(tmp_path, pick_exit=1)
    assert calls == [*STEPS, "run lab bot pick"]
    assert (logs / "pick-fail-2026-12-08").read_text().strip() == "2"
    assert (logs / "bot-done-2026-12-08").exists()


def test_no_pick_without_a_score(tmp_path):
    calls, _ = run_twice(tmp_path, score_exit=1)
    assert "run lab bot pick" not in calls


@pytest.mark.parametrize("dow", [7, 1])             # Sunday, Monday: no bars, no score
def test_sunday_and_monday_only_ask_for_the_pick(tmp_path, dow):
    calls, logs = run_twice(tmp_path, dow=dow)
    assert calls == ["run lab bot pick"]
    assert (logs / "pick-done-2026-12-08").exists()


def test_filings_that_failed_at_night_are_fetched_again_before_the_score(tmp_path):
    """2026-12-09: DART timed out once at night, and the three score tries never asked again."""
    calls, logs = run_twice(tmp_path, events_failed=True)
    assert calls == ["run lab collect-events --market kr", *STEPS]
    assert not (logs / "events-fail-2026-12-08").exists()
