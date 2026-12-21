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


def run_twice(tmp_path, pick_exit=0, score_exit=0, dow=2, events_failed=False, read_exit=0,
              bot_done=False, plan_exit=0, sync_exit=0, v5_exit=0, v6_exit=0, sectors_exit=0, weekly_exit=0, surge_exit=0):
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
    if bot_done:
        for marker in ("bot-done", "pick-done", "surge-done"):
            (logs / f"{marker}-2026-12-08").touch()
    if events_failed:
        (logs / "events-fail-2026-12-08").touch()
    calls = tmp_path / "calls"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = (f'echo "$@" >>"{calls}"\ncase "$3 $4" in "bot pick") exit {pick_exit};; '
          f'"bot score") exit {score_exit};; "bot surge") exit {surge_exit};; "filings-read ") exit {read_exit};; '
          f'"bot plan") exit {plan_exit};; "sync ") exit {sync_exit};; '
          f'"sectors ") exit {sectors_exit};; "weekly ") exit {weekly_exit};; "v5-record ") exit {v5_exit};; "v6-record ") exit {v6_exit};; esac')
    for name, body in (("uv", uv),
                       ("date", f'case "$1" in +%F) echo 2026-12-08;; +%u) echo {dow};; +%G-W%V) echo 2026-W50;; '
                                '*) echo now;; esac')):
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    env = {**os.environ, "UV": str(bin_dir / "uv"), "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    for _ in range(2):
        subprocess.run(["bash", str(root / "scripts" / SCRIPT.name)], env=env, check=True)
    # the rates sync is checked on its own (see the sync tests); the steps below leave it out
    return [c for c in calls.read_text().splitlines() if c not in (SYNC, SECTORS, WEEKLY)], logs


SYNC = "run lab sync"
SECTORS = "run lab sectors"
WEEKLY = "run lab weekly"
SURGE = "run lab bot surge"
BOT = ["run lab bot refresh", "run lab bot score", SURGE, "run lab bot pick"]
READ = "run lab filings-read"
PLAN = "run lab bot plan"
V5 = "run lab v5-record"
V6 = "run lab v6-record"
STEPS = [*BOT, READ, PLAN, V5, V6]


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
def test_sunday_and_monday_only_ask_for_the_pick_and_the_plan(tmp_path, dow):
    calls, logs = run_twice(tmp_path, dow=dow)
    assert calls == ["run lab bot pick", PLAN]           # no new filings on a weekend
    assert (logs / "pick-done-2026-12-08").exists() and (logs / "plan-done-2026-12-08").exists()


def test_filings_that_failed_at_night_are_fetched_again_before_the_score(tmp_path):
    """2026-12-09: DART timed out once at night, and the three score tries never asked again."""
    calls, logs = run_twice(tmp_path, events_failed=True)
    assert calls == ["run lab collect-events --market kr", *STEPS]
    assert not (logs / "events-fail-2026-12-08").exists()


def test_the_filing_read_runs_once_a_day_before_the_plan(tmp_path):
    calls, logs = run_twice(tmp_path)
    assert calls[-4:] == [READ, PLAN, V5, V6] and calls.count(READ) == 1
    assert (logs / "reads-done-2026-12-08").exists()


def test_a_failing_read_is_counted_and_touches_nothing_else(tmp_path):
    """Record only: whatever it does, the score and the pick are already done and stay so."""
    calls, logs = run_twice(tmp_path, read_exit=1)
    assert calls == [*STEPS, READ]                       # asked again the next hour
    assert (logs / "plan-done-2026-12-08").exists()      # the plan does not wait for reads
    assert (logs / "reads-fail-2026-12-08").read_text().strip() == "2"
    assert not (logs / "reads-done-2026-12-08").exists()
    assert (logs / "bot-done-2026-12-08").exists() and (logs / "pick-done-2026-12-08").exists()


def test_partial_reads_are_asked_again_but_only_three_times_a_day(tmp_path):
    import subprocess
    calls, logs = run_twice(tmp_path, read_exit=2)
    assert calls.count(READ) == 2
    (logs / "reads-fail-2026-12-08").write_text("3")
    before = len((tmp_path / "calls").read_text().splitlines())
    env = {**__import__("os").environ, "UV": str(tmp_path / "bin" / "uv"),
           "PATH": f"{tmp_path / 'bin'}:{__import__('os').environ['PATH']}"}
    subprocess.run(["bash", str(tmp_path / "repo" / "scripts" / SCRIPT.name)], env=env, check=True)
    assert len((tmp_path / "calls").read_text().splitlines()) == before


def test_the_read_alone_still_runs_when_the_bot_steps_are_done(tmp_path):
    calls, logs = run_twice(tmp_path, bot_done=True)
    assert calls == [READ, PLAN, V5, V6]


def test_plan_while_ai3_is_off_is_neither_done_nor_failed(tmp_path):
    calls, logs = run_twice(tmp_path, plan_exit=3)
    assert calls == [*STEPS, PLAN]
    assert not list(logs.glob("plan-*"))


def test_a_failed_plan_is_tried_at_most_four_times_a_day(tmp_path):
    import os
    import subprocess
    calls, logs = run_twice(tmp_path, plan_exit=1)
    assert calls == [*STEPS, PLAN]
    assert (logs / "plan-fail-2026-12-08").read_text().strip() == "2"
    assert (logs / "bot-done-2026-12-08").exists() and (logs / "pick-done-2026-12-08").exists()
    env = {**os.environ, "UV": str(tmp_path / "bin" / "uv"),
           "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    for _ in range(4):
        subprocess.run(["bash", str(tmp_path / "repo" / "scripts" / SCRIPT.name)], env=env,
                       check=True)
    every = (tmp_path / "calls").read_text().splitlines()
    assert every.count(PLAN) == 4                        # 1 try + 3 retries, then no more
    assert (logs / "plan-fail-2026-12-08").read_text().strip() == "4"


def test_no_plan_without_a_score(tmp_path):
    calls, _ = run_twice(tmp_path, score_exit=1)
    assert PLAN not in calls


def sync_calls(tmp_path, **kw):
    run_twice(tmp_path, **kw)
    return [c for c in (tmp_path / "calls").read_text().splitlines() if c == SYNC]


def test_rates_sync_runs_once_a_day(tmp_path):
    assert len(sync_calls(tmp_path)) == 1                    # two runs, one sync
    assert (tmp_path / "repo" / "data" / "logs" / "sync-done-2026-12-08").exists()


def test_rates_sync_runs_on_sunday_and_monday_too(tmp_path):
    assert len(sync_calls(tmp_path, dow=7)) == 1


def test_a_failing_rates_sync_is_counted_and_blocks_nothing(tmp_path):
    calls, logs = run_twice(tmp_path, sync_exit=1)
    assert calls == STEPS                                    # the day's steps still ran
    assert (logs / "sync-fail-2026-12-08").read_text().strip() == "2"
    assert not (logs / "sync-done-2026-12-08").exists()


def test_v5_record_comes_after_the_score_and_the_plan_and_runs_once_a_day(tmp_path):
    calls, logs = run_twice(tmp_path)
    assert calls.count(V5) == 1 and calls[-2:] == [V5, V6]
    assert (logs / "v5-done-2026-12-08").exists()
    assert (logs / "v5-2026-12-08.log").exists()


def test_v6_record_runs_once_a_day_after_v5_and_a_failure_blocks_nothing(tmp_path):
    calls, logs = run_twice(tmp_path)
    assert calls.count(V6) == 1 and (logs / "v6-done-2026-12-08").exists()
    assert (logs / "v6-2026-12-08.log").exists()
    bad = tmp_path / "bad"
    bad.mkdir()
    calls, logs = run_twice(bad, v6_exit=1)
    assert calls == [*STEPS, V6]                         # asked again the next hour
    assert (logs / "v6-fail-2026-12-08").read_text().strip() == "2"
    assert not (logs / "v6-done-2026-12-08").exists()
    for marker in ("bot-done", "pick-done", "reads-done", "plan-done", "v5-done"):
        assert (logs / f"{marker}-2026-12-08").exists()


def test_a_failing_v5_record_is_counted_apart_and_blocks_nothing(tmp_path):
    calls, logs = run_twice(tmp_path, v5_exit=1)
    assert calls == [*STEPS, V5]                         # asked again the next hour
    assert (logs / "v5-fail-2026-12-08").read_text().strip() == "2"
    assert not (logs / "v5-done-2026-12-08").exists()
    for marker in ("bot-done", "pick-done", "reads-done", "plan-done"):
        assert (logs / f"{marker}-2026-12-08").exists()


def test_v5_record_gives_up_after_three_tries_a_day(tmp_path):
    import os
    import subprocess
    run_twice(tmp_path, v5_exit=1)
    env = {**os.environ, "UV": str(tmp_path / "bin" / "uv"),
           "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    for _ in range(3):
        subprocess.run(["bash", str(tmp_path / "repo" / "scripts" / SCRIPT.name)], env=env,
                       check=True)
    every = (tmp_path / "calls").read_text().splitlines()
    assert every.count(V5) == 3


def test_no_v5_record_without_a_score(tmp_path):
    calls, _ = run_twice(tmp_path, score_exit=1)
    assert V5 not in calls


@pytest.mark.parametrize("dow", [7, 1])
def test_no_v5_record_on_sunday_and_monday(tmp_path, dow):
    calls, _ = run_twice(tmp_path, dow=dow)
    assert V5 not in calls


def sectors_calls(tmp_path, **kw):
    run_twice(tmp_path, **kw)
    return [c for c in (tmp_path / "calls").read_text().splitlines() if c == SECTORS]


def test_sectors_sync_runs_once_a_week(tmp_path):
    assert len(sectors_calls(tmp_path)) == 1                 # two runs, one sync
    assert (tmp_path / "repo" / "data" / "logs" / "sectors-done-2026-W50").exists()


def test_sectors_sync_runs_on_sunday_too(tmp_path):
    assert len(sectors_calls(tmp_path, dow=7)) == 1


def test_a_failing_sectors_sync_is_counted_and_blocks_nothing(tmp_path):
    calls, logs = run_twice(tmp_path, sectors_exit=1)
    assert calls == STEPS
    assert (logs / "sectors-fail-2026-12-08").read_text().strip() == "2"
    assert not (logs / "sectors-done-2026-W50").exists()


def weekly_calls(tmp_path, **kw):
    run_twice(tmp_path, **kw)
    return [c for c in (tmp_path / "calls").read_text().splitlines() if c == WEEKLY]


def test_weekly_scorecard_runs_once_a_week_on_the_first_run(tmp_path):
    assert len(weekly_calls(tmp_path)) == 1                  # two runs, one report
    assert (tmp_path / "repo" / "data" / "logs" / "weekly-done-2026-W50").exists()


def test_weekly_scorecard_runs_on_monday_too(tmp_path):
    assert len(weekly_calls(tmp_path, dow=1)) == 1


def test_a_failing_weekly_scorecard_is_counted_and_blocks_nothing(tmp_path):
    calls, logs = run_twice(tmp_path, weekly_exit=1)
    assert calls == STEPS
    assert (logs / "weekly-fail-2026-12-08").read_text().strip() == "2"
    assert not (logs / "weekly-done-2026-W50").exists()


def test_the_surge_ranking_follows_the_score_and_comes_before_the_pick_once_a_day(tmp_path):
    calls, logs = run_twice(tmp_path)
    assert calls.count(SURGE) == 1
    assert calls.index("run lab bot score") < calls.index(SURGE) < calls.index("run lab bot pick")
    assert (logs / "surge-done-2026-12-08").exists() and (logs / "surge-2026-12-08.log").exists()


def test_a_failing_surge_ranking_is_counted_apart_and_blocks_nothing(tmp_path):
    calls, logs = run_twice(tmp_path, surge_exit=1)
    assert calls == [*BOT, READ, PLAN, V5, V6, SURGE]        # asked again the next hour, the rest ran
    assert (logs / "surge-fail-2026-12-08").read_text().strip() == "2"
    assert not (logs / "surge-done-2026-12-08").exists()
    for marker in ("bot-done", "pick-done", "reads-done", "plan-done", "v5-done"):
        assert (logs / f"{marker}-2026-12-08").exists()


def test_no_surge_ranking_without_a_score(tmp_path):
    calls, _ = run_twice(tmp_path, score_exit=1)
    assert SURGE not in calls


@pytest.mark.parametrize("dow", [7, 1])
def test_no_surge_ranking_on_sunday_and_monday(tmp_path, dow):
    calls, _ = run_twice(tmp_path, dow=dow)
    assert SURGE not in calls
