"""The [AI 모의] page and its wiring: off by default, view only, switched off by every stop."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import timedelta

import pytest
from typer.testing import CliRunner

from autotrade import cli
from autotrade.app.paper import archive, control
from autotrade.app.paper import ledger as ledger_module
from autotrade.bot import account, paths, score, trader

from tests.test_app_paper_pages import (Web, env, fresh_cache, meta, section)  # noqa: F401
from tests.test_paper_engine import DAY, STOCK, t

BEFORE = DAY - timedelta(days=1)


@pytest.fixture
def web(env):
    w = Web(env.engine, env.client)
    w.app.state.ai = {name: trader.AiTrader.for_engine(env.engine, name=name,
                                                       closes=lambda s: None)
                      for name in account.ACCOUNTS}
    return w


def score_file():
    path = score.scores_dir() / f"{BEFORE.isoformat()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"asof": BEFORE.isoformat(), "version": score.VERSION, "top": [
        {"rank": 1, "symbol": STOCK, "name": "삼성전자", "score": 0.9}]}), encoding="utf-8")


def switch(web, action, name="ai1"):
    return web.post("/ai/switch", {"action": action, "account": name})


def switched_on(env, web, *names):
    env.at(18, 0, day=BEFORE)
    for name in names or ("ai1",):
        assert switch(web, "on", name).status_code == 303
    env.at(9, 5)


def all_off():
    return not any(account.load(name)[0].on for name in account.ACCOUNTS)


def test_off_by_default_with_the_warnings_shown(env, web):
    text = web.get("/ai")
    for words in ("AI 모의", "꺼짐", "60거래일", "AI-2", "Claude", "5,000,000원", "불합격"):
        assert words in text
    assert 'href="/ai"' in web.get("/paper")
    assert not account.root().joinpath("ledger.jsonl").exists()


def test_login_is_needed_and_the_form_is_protected(env, web):
    assert web.post("/ai/switch", {"action": "on", "account": "ai1"},
                    csrf=False).status_code == 403
    web.http.cookies.clear()
    assert web.http.get("/ai").status_code == 303


def test_switched_on_it_buys_and_shows_it_without_touching_mine(env, web):
    score_file()
    switched_on(env, web)
    web.app.state.ai["ai1"].step()
    text = web.get("/ai")
    assert "켜짐" in text and "삼성전자" in text and "49주" in text and "1거래일" in text
    assert not env.led.state().positions
    assert "49주" not in web.get("/paper")
    assert switch(web, "off").status_code == 303
    assert not account.load()[0].on


def test_the_emergency_button_switches_it_off_and_it_stays_off(env, web):
    switched_on(env, web, "ai1", "ai2")
    web.post("/paper/stop")
    assert control.stop_active() and all_off()
    for name in account.ACCOUNTS:
        assert switch(web, "on", name).status_code == 409
    control.release_stop()
    assert all_off()


@pytest.mark.parametrize("engage", [True, False])
def test_the_mac_commands_switch_it_off(env, engage):
    def on():
        for name in account.ACCOUNTS:
            account.save(account.Settings(on=True, from_day=DAY.isoformat()), name)

    on()
    if engage:
        result = CliRunner().invoke(cli.app, ["app", "stop"])
    else:
        control.engage_stop("test", now=t(9, 4))
        on()
        result = CliRunner().invoke(cli.app, ["app", "resume"], input="해제\n")
        assert not control.stop_active()
    assert result.exit_code == 0 and all_off()


def test_without_a_running_account_nothing_changes(env):
    w = Web(env.engine, env.client)
    assert switch(w, "on").status_code == 409
    assert "꺼짐" in w.get("/ai")


def test_resetting_my_account_leaves_the_ai_ledger(env, web):
    score_file()
    switched_on(env, web)
    web.app.state.ai["ai1"].step()
    mine = ledger_module.default_path()
    env.engine.release()
    env.led.append({"type": "incident", "kind": "engine_error", "detail": "x"})
    ai_file = account.ledger().path
    before = ai_file.read_bytes()
    archive.reset(t(18, 0))
    assert ai_file.read_bytes() == before and not mine.exists()


def test_the_app_starts_without_loading_the_model_library():
    code = ("import sys, autotrade.cli, autotrade.app.web, autotrade.bot.trader\n"
            "print('lightgbm' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == "False"


def test_each_account_has_its_own_switch(env, web):
    switched_on(env, web, "ai2")
    assert account.load("ai2")[0].on and not account.load("ai1")[0].on
    refused = switch(web, "on", "ai5")
    assert refused.status_code == 400 and refused.text.count("알 수 없는 요청입니다") == 1
    assert web.post("/ai/switch", {"action": "on"}).status_code == 400


def test_claudes_choice_and_reasons_are_shown(env, web):
    score_file()
    path = paths.picks_dir() / f"{BEFORE.isoformat()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "asof": BEFORE.isoformat(), "score_version": paths.VERSION,
        "prompt_version": paths.PROMPT_VERSION, "model": "claude-opus-5-5",
        "picked_at": "2026-12-02T00:30:00+09:00",
        "buys": [{"symbol": STOCK, "reason": "자사주를 <b>삽니다</b>"}],
        "skips": [{"symbol": "000660", "reason": "유상증자 결정"}], "dropped": []}),
        encoding="utf-8")
    switched_on(env, web, "ai2")
    web.app.state.ai["ai2"].step()
    text = web.get("/ai")
    for words in ("claude-opus-5-5", "자사주를 &lt;b&gt;삽니다", "유상증자 결정", "Claude 선택 1번째"):
        assert words in text
    assert not account.ledger("ai1").state().positions


def test_the_app_never_calls_claude():
    code = ("import sys, autotrade.cli, autotrade.app.web, autotrade.bot.trader\n"
            "print('autotrade.bot.pick' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == "False"


def test_the_pick_command_tells_off_and_failure_apart(env, monkeypatch):
    result = CliRunner().invoke(cli.app, ["bot", "pick"])
    assert result.exit_code == 3
    account.save(account.Settings(on=True, from_day=DAY.isoformat()), "ai2")
    result = CliRunner().invoke(cli.app, ["bot", "pick"])       # no score: nothing is asked
    assert result.exit_code == 1 and "점수가 없습니다" in result.output


def test_the_ai2_switch_says_what_is_attached_to_the_request(env, web):
    section_text = web.get("/ai").split('id="ai2"')[1].split("</section>")[0]
    for words in ("공시 제목", "계정 이메일", "날짜", "OS", "Anthropic"):
        assert words in section_text


# ---------------------------------------------------------------- AI-3

def test_ai3_is_shown_off_with_what_it_sends_and_its_own_trader(env, web):
    from autotrade.bot import trader3

    assert isinstance(web.app.state.ai["ai3"], trader3.Ai3Trader)
    assert not isinstance(web.app.state.ai["ai2"], trader3.Ai3Trader)
    section_text = web.get("/ai").split('id="ai3"')[1].split("</section>")[0]
    for words in ("AI-3", "꺼짐", "공시 읽기", "보유 거래일", "계정 이메일", "Anthropic", "0.2달러"):
        assert words in section_text
    assert not account.load("ai3")[0].on


def test_ai3_switches_on_alone_and_every_stop_switches_it_off(env, web):
    switched_on(env, web, "ai3")
    assert account.load("ai3")[0].on and not account.load("ai1")[0].on
    web.post("/paper/stop")
    assert all_off()
    assert switch(web, "on", "ai3").status_code == 409


def test_ai3s_plan_and_the_rejected_proposals_are_shown(env, web):
    path = paths.plans_dir() / f"{BEFORE.isoformat()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "asof": BEFORE.isoformat(), "score_version": paths.VERSION,
        "plan_version": paths.PLAN_VERSION, "model": "claude-sonnet-5-5",
        "planned_at": "2026-12-02T03:00:00+09:00", "cost_usd": 0.041, "market_data": False,
        "inputs": {"candidates": 20, "held": 1, "filings": 7, "reads": 3},
        "orders": [{"symbol": STOCK, "action": "buy", "amount_won": 300_000,
                    "reason": "자사주 <b>매입</b>"}],
        "holds": [], "rejected": ["999999 buy: 후보 밖"],
        "reply": {"decisions": [{"symbol": "999999", "action": "buy", "amount_won": 300000,
                                 "reason": "<i>환각</i> 종목"}], "note": "조용한 날"}}),
        encoding="utf-8")
    text = web.get("/ai").split('id="aiplan"')[1].split("</section>")[0]
    for words in ("claude-sonnet-5-5", "자사주 &lt;b&gt;매입", "300,000원", "999999 buy: 후보 밖",
                  "조용한 날", "후보 20곳", "시세 보내지 않음", "$0.041", "제안 원문",
                  "&lt;i&gt;환각&lt;/i&gt; 종목"):
        assert words in text


def test_the_plan_command_tells_off_and_failure_apart(env):
    result = CliRunner().invoke(cli.app, ["bot", "plan"])
    assert result.exit_code == 3
    account.save(account.Settings(on=True, from_day=DAY.isoformat()), "ai3")
    result = CliRunner().invoke(cli.app, ["bot", "plan"])       # no score: nothing is asked
    assert result.exit_code == 1 and "점수가 없습니다" in result.output


def test_the_app_never_imports_the_planner():
    code = ("import sys, autotrade.cli, autotrade.app.web, autotrade.app.ai_web, "
            "autotrade.bot.trader, autotrade.bot.trader3\n"
            "print('autotrade.bot.plan' in sys.modules, 'autotrade.bot.pick' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == "False False"


def test_ai4_is_shown_off_with_no_claude_and_its_own_ordinary_trader(env, web):
    from autotrade.bot import trader3

    assert not isinstance(web.app.state.ai["ai4"], trader3.Ai3Trader)
    section_text = web.get("/ai").split('id="ai4"')[1].split("</section>")[0]
    assert "AI-4" in section_text and "꺼짐" in section_text
    assert "Anthropic" not in section_text and not account.load("ai4")[0].on


def test_ai4_switches_on_alone_and_every_stop_switches_it_off(env, web):
    switched_on(env, web, "ai4")
    assert account.load("ai4")[0].on and not account.load("ai1")[0].on
    web.post("/paper/stop")
    assert all_off()
