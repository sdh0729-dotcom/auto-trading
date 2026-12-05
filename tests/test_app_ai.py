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
from autotrade.bot import account, score, trader

from tests.test_app_paper_pages import (Web, env, fresh_cache, meta, section)  # noqa: F401
from tests.test_paper_engine import DAY, STOCK, t

BEFORE = DAY - timedelta(days=1)


@pytest.fixture
def web(env):
    w = Web(env.engine, env.client)
    w.app.state.ai = trader.AiTrader.for_engine(env.engine, closes=lambda s: None)
    return w


def score_file():
    path = score.scores_dir() / f"{BEFORE.isoformat()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"asof": BEFORE.isoformat(), "version": score.VERSION, "top": [
        {"rank": 1, "symbol": STOCK, "name": "삼성전자", "score": 0.9}]}), encoding="utf-8")


def switched_on(env, web):
    env.at(18, 0, day=BEFORE)
    assert web.post("/ai/switch", {"action": "on"}).status_code == 303
    env.at(9, 5)


def test_off_by_default_with_the_warnings_shown(env, web):
    text = web.get("/ai")
    for words in ("AI 모의", "꺼짐", "60거래일", "준비 중", "5,000,000원", "불합격"):
        assert words in text
    assert 'href="/ai"' in web.get("/paper")
    assert not account.root().joinpath("ledger.jsonl").exists()


def test_login_is_needed_and_the_form_is_protected(env, web):
    assert web.post("/ai/switch", {"action": "on"}, csrf=False).status_code == 403
    web.http.cookies.clear()
    assert web.http.get("/ai").status_code == 303


def test_switched_on_it_buys_and_shows_it_without_touching_mine(env, web):
    score_file()
    switched_on(env, web)
    web.app.state.ai.step()
    text = web.get("/ai")
    assert "켜짐" in text and "삼성전자" in text and "49주" in text and "1거래일" in text
    assert not env.led.state().positions
    assert "49주" not in web.get("/paper")
    assert web.post("/ai/switch", {"action": "off"}).status_code == 303
    assert not account.load()[0].on


def test_the_emergency_button_switches_it_off_and_it_stays_off(env, web):
    switched_on(env, web)
    web.post("/paper/stop")
    assert control.stop_active() and not account.load()[0].on
    refused = web.post("/ai/switch", {"action": "on"})
    assert refused.status_code == 409 and not account.load()[0].on


@pytest.mark.parametrize("engage", [True, False])
def test_the_mac_commands_switch_it_off(env, engage):
    account.save(account.Settings(on=True, from_day=DAY.isoformat()))
    if engage:
        result = CliRunner().invoke(cli.app, ["app", "stop"])
    else:
        control.engage_stop("test", now=t(9, 4))
        account.save(account.Settings(on=True, from_day=DAY.isoformat()))
        result = CliRunner().invoke(cli.app, ["app", "resume"], input="해제\n")
        assert not control.stop_active()
    assert result.exit_code == 0 and not account.load()[0].on


def test_without_a_running_account_nothing_changes(env):
    w = Web(env.engine, env.client)
    assert w.post("/ai/switch", {"action": "on"}).status_code == 409
    assert "꺼짐" in w.get("/ai")


def test_resetting_my_account_leaves_the_ai_ledger(env, web):
    score_file()
    switched_on(env, web)
    web.app.state.ai.step()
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
