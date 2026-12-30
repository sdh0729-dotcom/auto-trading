from datetime import datetime, timedelta
from pathlib import Path

from autotrade import health

NOON = datetime(2026, 12, 29, 12, 0)       # a Tuesday during the session


def touch(path: Path, at: datetime):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")
    import os
    os.utime(path, (at.timestamp(), at.timestamp()))


def test_app_answer_and_failure():
    assert health.check_app("u", fetch=lambda u: True)[0] == "ok"
    assert health.check_app("u", fetch=lambda u: False)[0] == "fail"

    def boom(u):
        raise OSError("down")
    assert health.check_app("u", fetch=boom)[0] == "fail"


def test_a_quiet_log_during_the_session_warns_but_not_at_night(tmp_path):
    touch(tmp_path / "logs" / "app.log", NOON - timedelta(hours=1))
    touch(tmp_path / "logs" / "kr-done-2026-12-29", NOON)
    assert health.check_files(NOON, tmp_path)[0][0] == "warn"
    # app.log is written only at start-up: a fresh AI account log shows the app is working
    touch(tmp_path / "bot" / "accounts" / "ai6" / "log.jsonl", NOON - timedelta(minutes=2))
    assert health.check_files(NOON, tmp_path)[0][0] == "ok"
    night = datetime(2026, 12, 29, 22, 0)
    touch(tmp_path / "logs" / "app.log", night - timedelta(hours=3))
    assert health.check_files(night, tmp_path)[0][0] == "ok"


def test_old_daily_marker_fails(tmp_path):
    touch(tmp_path / "logs" / "app.log", NOON)
    touch(tmp_path / "logs" / "kr-done-2026-12-20", NOON - timedelta(days=9))
    assert health.check_files(NOON, tmp_path)[1][0] == "fail"
    assert health.check_files(NOON, tmp_path / "none")[1][0] == "warn"


def test_run_collects_every_check(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADE_DATA", str(tmp_path))
    lines = health.run(NOON, fetch=lambda u: True)
    assert lines[0] == ("ok", "앱이 응답합니다")
    assert any("비상 정지" in t for _, t in lines) and any("AI 계좌" in t for _, t in lines)
