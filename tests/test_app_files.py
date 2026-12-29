"""The files for running the app: the launchd job and the Korean run / phone access guide.
Static checks, plus one hermetic run of the job's command with a stub `uv` (nothing is
installed, started or sent over the network)."""
import plistlib
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLIST = ROOT / "scripts" / "com.autotrade.app.plist"
DOC = ROOT / "docs" / "app.md"


def _plist() -> dict:
    return plistlib.loads(PLIST.read_bytes())


def _section(heading: str) -> str:
    """The text under one `## ` heading of the guide, up to the next one."""
    [body] = re.findall(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)",
                        DOC.read_text(encoding="utf-8"), re.M | re.S)
    return body


def test_app_plist():
    d = _plist()
    assert d["Label"] == "com.autotrade.app"
    assert d["RunAtLoad"] is True and d["KeepAlive"] is True
    assert d["StandardOutPath"] == d["StandardErrorPath"] == "__ROOT__/data/logs/app.log"
    assert d["WorkingDirectory"] == "__ROOT__"
    args = d["ProgramArguments"]
    assert args[:2] == ["/bin/bash", "-c"] and len(args) == 3
    # never another bind address; uv by path, because launchd's PATH does not have it
    assert "--host" not in " ".join(args)
    assert args[2] == 'exec "$HOME/.local/bin/uv" run lab app run'


def test_app_plist_command_runs_the_app_in_the_repo(tmp_path):
    home, root = tmp_path / "home", tmp_path / "repo with space"
    uv = home / ".local" / "bin" / "uv"
    uv.parent.mkdir(parents=True)
    root.mkdir()
    uv.write_text('#!/bin/bash\necho "$PWD|$*"\n')
    uv.chmod(0o755)
    d = plistlib.loads(PLIST.read_bytes().replace(b"__ROOT__", str(root).encode()))
    r = subprocess.run(d["ProgramArguments"], cwd=d["WorkingDirectory"], check=True,
                       env={"HOME": str(home), "PATH": "/usr/bin:/bin"},
                       capture_output=True, text=True)
    assert r.stdout.strip() == f"{root.resolve()}|run lab app run"


def test_app_doc_covers_setup_and_phone_access():
    text = DOC.read_text(encoding="utf-8")
    for needed in (
            "cd ~/claude-workspace/auto-trading",
            "uv run lab app set-password",
            "uv run lab app run",
            "http://127.0.0.1:8765",
            "tailscale serve --bg 8765",
            "tailscale serve status",
            ".ts.net",
            "scripts/com.autotrade.app.plist",
            "launchctl bootstrap",
            "launchctl bootout",
            "data/logs/app.log",
            "잠자기",
            "403",
            "보기 전용",
    ):
        assert needed in text, needed


def test_app_doc_only_forbids_funnel():
    lines = [line for line in DOC.read_text(encoding="utf-8").splitlines()
             if "funnel" in line.lower()]
    assert any("tailscale funnel" in line for line in lines)
    assert all("마십시오" in line for line in lines), lines


def test_app_doc_quotes_the_apps_own_messages():
    """What the guide tells the user to look for is what the program really prints."""
    text = DOC.read_text(encoding="utf-8")
    sources = "".join((ROOT / "src" / "autotrade" / p).read_text(encoding="utf-8")
                      for p in ("cli.py", "app/account.py", "app/web.py"))
    for message in ("비밀번호를 저장했습니다. 다시 로그인해 주십시오",
                    "비밀번호가 없습니다",
                    "토스 설정이 없습니다. .env 파일을 확인해 주십시오",
                    "토스 연결 거부(403): 집 IP가 바뀌었을 수 있습니다",
                    "다음 단계에서 열립니다"):
        assert message in text and message in sources, message


def test_app_doc_installs_the_job_from_the_template(tmp_path):
    """The documented `sed` line really turns the template into a job for the main checkout."""
    text = DOC.read_text(encoding="utf-8")
    [command] = [line for line in text.splitlines() if line.startswith("sed ")]
    (tmp_path / "scripts").mkdir()
    shutil.copy(PLIST, tmp_path / "scripts")
    (tmp_path / "home" / "Library" / "LaunchAgents").mkdir(parents=True)
    subprocess.run(["/bin/bash", "-c", command], cwd=tmp_path, check=True,
                   env={"HOME": str(tmp_path / "home"), "PATH": "/usr/bin:/bin"})
    installed = tmp_path / "home" / "Library" / "LaunchAgents" / PLIST.name
    d = plistlib.loads(installed.read_bytes())
    assert Path(d["WorkingDirectory"]).resolve() == tmp_path.resolve()
    assert "__ROOT__" not in installed.read_text()


def test_app_doc_lists_every_file_the_app_writes():
    body = _section("저장되는 것")
    for needed in ("data/app/", "data/toss.token.json", ".lock", "data/logs/app.log"):
        assert needed in body, needed
    assert "아래에만" not in body


def test_app_doc_can_turn_the_stopped_job_on_again():
    rows = [line for line in _section("5. 자동으로 켜 두기 (launchd)").splitlines()
            if line.startswith("|")]
    [restart] = [r for r in rows if "launchctl kickstart" in r]
    assert restart.startswith("| 재시작")
    [stop] = [i for i, r in enumerate(rows) if "launchctl bootout" in r]
    again = rows[stop + 1]
    assert again.startswith("| 다시 켜기")
    assert ("`launchctl bootstrap gui/$(id -u) "
            "~/Library/LaunchAgents/com.autotrade.app.plist`") in again


def test_app_doc_has_a_first_run_checklist():
    body = _section("처음 한 번 확인할 것")
    for needed in ("대기 중인 주문", "총 평가금액", "현금(매수 가능 금액)", "원화", "달러", "두 번",
                   "알려 주십시오", "rm data/app/value-history.json", ".ts.net",
                   "data/logs/kr-done-", "data/logs/us-done-"):
        assert needed in body, needed
    assert len(re.findall(r"^- \[ \] ", body, re.M)) == 3


def test_readme_says_the_app_cannot_place_or_change_orders():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "주문 API를 호출하지 않" not in readme
    assert "계좌에 주문을 내지 않습니다" in readme   # lab commands; the live app has its own rules


def test_readme_links_the_guide():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert re.search(r"\]\(docs/app\.md\)", readme)


# --- paper trading (phase 2) ---------------------------------------------------------------

def test_app_doc_covers_paper_trading_and_its_commands():
    text = DOC.read_text(encoding="utf-8")
    for needed in (
            "uv run lab app stop", "uv run lab app resume", "uv run lab app paper-report",
            "uv run lab app paper-reset --yes", "uv run lab sync", "해제", "비상 정지",
            "100,000원", "50,000원", "3,000원", "data/app/limits.json", "09:00", "15:20",
            "16:00", "10거래일", "5건",
            "Mac과 앱이 장 시간의 절반 이상 켜져 있던 날만 세고, 오류·감시 공백이 있으면 처음부터 다시 셉니다",
            "세는 날", "건너뜀", "처음부터 다시", "판정 보류", "아직 처리 전", "보유가 없는 날도 셉니다",
            "손절은 지정가라 급락하면 체결되지 않거나 손실이 더 클 수 있습니다",
            "모의 자동 매도는 Mac과 앱이 켜져 있을 때만 감시합니다",
    ):
        assert needed in text, needed
    assert "8시 50분" not in text and "90%" not in text


def test_app_doc_lists_the_labelled_assumptions():
    body = _section("모의 체결의 가정")
    for needed in (
            "동시호가", "장 마감까지", "NXT",
            "손절은 보호 매도를 등록한 1분봉부터", "익절은 그 1분봉에서는 보지 않습니다",
            "익절은 1분봉으로만", "빠진 1분", "거래정지", "60초", "20초"):
        assert needed in body, needed


def test_app_doc_says_what_paper_cannot_tell_and_that_real_orders_do_not_exist():
    assert "실제" in _section("모의로는 알 수 없는 것")
    assert "실전 주문 기능은 아직 없습니다" in DOC.read_text(encoding="utf-8")
    assert "이 앱은 보기 전용입니다" not in DOC.read_text(encoding="utf-8")


def test_app_doc_operational_notes():
    body = _section("운영할 때 주의할 것")
    for needed in ("data/app/paper/", "paper-reset", "2027-11-18", "session_overrides",
                   "launchctl kickstart -k gui/$(id -u)/com.autotrade.app", "다시 로그인",
                   "모든 기기"):
        assert needed in body, needed


def test_app_doc_stored_files_include_the_paper_account():
    body = _section("저장되는 것")
    for needed in ("data/app/paper/", "ledger.jsonl", "engine.json", "data/app/paper-archive/",
                   "settings.json", "limits.json", "stop.json"):
        assert needed in body, needed


def test_readme_separates_the_real_account_from_paper():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "모의" in readme and "실전 주문" in readme
    assert "주문 기능은 없습니다." not in readme


def test_app_doc_reset_commands_start_in_the_repo():
    [block] = [b for b in re.findall(r"^```\n(.*?)^```", DOC.read_text(encoding="utf-8"),
                                     re.M | re.S) if "paper-reset --yes" in b]
    assert block.splitlines()[0] == "cd ~/claude-workspace/auto-trading"
