"""daily_kr.sh 정적 검사 (네트워크·실데이터 없음)."""
import subprocess
from pathlib import Path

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


def test_bot_steps_follow_a_finished_day_once(tmp_path):
    """Run the script with a fake uv and clock: the day is already done, so only the AI
    account's two steps run, once."""
    import os
    import shutil
    import subprocess

    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPT, root / "scripts" / SCRIPT.name)
    logs = root / "data" / "logs"
    logs.mkdir(parents=True)
    (logs / "kr-done-2026-12-08").touch()
    calls = tmp_path / "calls"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("uv", f'echo "$@" >>"{calls}"'),
                       ("date", 'case "$1" in +%F) echo 2026-12-08;; +%u) echo 2;; '
                                '*) echo now;; esac')):
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    env = {**os.environ, "UV": str(bin_dir / "uv"), "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    for _ in range(2):
        subprocess.run(["bash", str(root / "scripts" / SCRIPT.name)], env=env, check=True)
    assert calls.read_text().splitlines() == ["run lab bot refresh", "run lab bot score"]
    assert (logs / "bot-done-2026-12-08").exists()
