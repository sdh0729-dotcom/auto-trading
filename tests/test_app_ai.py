"""The AI accounts (/api/ai, POST /api/ai/switch) and their wiring: off by default, view only,
switched off by every stop. Other test files import `web`, `env`, `meta`, `score_file`,
`switched_on`, `switch`, `BEFORE` from here."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import timedelta
from decimal import Decimal
from urllib.parse import urlencode

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from autotrade import cli
from autotrade.app import security, stocks
from autotrade.app.account import AccountCache, Snapshot
from autotrade.app.paper import archive, control
from autotrade.app.paper import ledger as ledger_module
from autotrade.app.web import create_app
from autotrade.bot import account, paths, score, trader
from autotrade.data.store import data_root, save_meta

from tests.test_paper_engine import DAY, ETF, STOCK, Env, t

BEFORE = DAY - timedelta(days=1)
PASSWORD = "correct horse 비밀번호"
LOCAL = "http://localhost"
FORM = {"content-type": "application/x-www-form-urlencoded", "origin": LOCAL}


# The next fixtures and `Web` are copies of the ones in test_app_paper_pages.py, kept here so
# the tests that import them from this file do not depend on that file's layout.
@pytest.fixture(autouse=True)
def fresh_cache():
    stocks.clear_cache()
    yield
    stocks.clear_cache()


@pytest.fixture(autouse=True)
def meta():
    rows = {STOCK: ("삼성전자", False, "stock"), ETF: ("KODEX 200", False, "etf")}
    save_meta("kr", pd.DataFrame(
        {"name": [r[0] for r in rows.values()], "delisted": [r[1] for r in rows.values()],
         "product": [r[2] for r in rows.values()]},
        index=pd.Index(list(rows), name="symbol")))


@pytest.fixture
def env(tmp_path):
    e = Env(data_root() / "app" / "paper")
    e.tmp.mkdir(parents=True, exist_ok=True)
    e.at(9, 5)
    yield e
    e.engine.release()


class Web:
    """A logged-in browser on the app."""

    def __init__(self, engine, client=None, note=None):
        self.now = 1_800_000_000.0
        snapshot = Snapshot(total_krw=Decimal("1214538"), day_pnl_krw=Decimal("-3500"),
                            cash_krw=Decimal("200000"), holdings=(), fills=(), usd_krw=None,
                            taken_at=t(9, 0), problems=())
        self.cache = AccountCache(lambda: snapshot)
        security.set_password(PASSWORD)
        self.app = create_app(self.cache, client, clock=lambda: self.now, engine=engine,
                              engine_note=note)
        self.http = TestClient(self.app, base_url=LOCAL, follow_redirects=False)
        done = self.http.post("/login", content=urlencode({"password": PASSWORD}),
                              headers=FORM)
        assert done.status_code == 303
        self.csrf = security.csrf_token(self.http.cookies["session"])

    def get(self, path, status=200):
        r = self.http.get(path)
        assert r.status_code == status, (path, r.status_code)
        return r.text

    def post(self, path, fields=None, csrf=True):
        fields = dict(fields or {})
        if csrf:
            fields["csrf"] = self.csrf
        return self.http.post(path, content=urlencode(fields), headers=FORM)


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
    """POST /api/ai/switch: 200 JSON {"ok": true} when done, 400/409 {"ok": false, "error"}."""
    return web.post("/api/ai/switch", {"action": action, "account": name})


def switched_on(env, web, *names):
    env.at(18, 0, day=BEFORE)
    for name in names or ("ai1",):
        r = switch(web, "on", name)
        assert r.status_code == 200 and r.json() == {"ok": True}
    env.at(9, 5)


def all_off():
    return not any(account.load(name)[0].on for name in account.ACCOUNTS)


def ai(web, name="ai1"):
    r = web.http.get("/api/ai")
    assert r.status_code == 200
    return next(a for a in r.json()["accounts"] if a["name"] == name)


def test_off_by_default_with_its_limits_in_the_data(env, web):
    body = web.http.get("/api/ai").json()
    assert [a["name"] for a in body["accounts"]] == list(account.ACCOUNTS)
    assert not any(a["on"] for a in body["accounts"])
    assert body["judge_after"] == 60 and body["start"] == 5_000_000
    assert body["accounts"][1]["title"] == "AI-2 (모델+Claude)"
    assert not account.root().joinpath("ledger.jsonl").exists()


def test_login_is_needed_and_the_form_is_protected(env, web):
    assert web.post("/api/ai/switch", {"action": "on", "account": "ai1"},
                    csrf=False).status_code == 403
    assert all_off()
    web.http.cookies.clear()
    r = web.http.get("/api/ai")
    assert r.status_code == 401 and r.json() == {"ok": False}
    assert web.post("/api/ai/switch", {"action": "on", "account": "ai1"}).status_code in (401, 403)
    assert all_off()


def test_switched_on_it_buys_and_shows_it_without_touching_mine(env, web):
    score_file()
    switched_on(env, web)
    web.app.state.ai["ai1"].step()
    one = ai(web)
    assert one["on"] is True and one["summary"]["sessions"] == 1
    assert [(h["name"], h["quantity"]) for h in one["holdings"]] == [("삼성전자", 199)]
    assert not env.led.state().positions
    assert switch(web, "off").status_code == 200
    assert not account.load()[0].on


def test_the_emergency_button_switches_it_off_and_it_stays_off(env, web):
    switched_on(env, web, "ai1", "ai2")
    assert web.post("/api/paper/stop").status_code == 200
    assert control.stop_active() and all_off()
    for name in account.ACCOUNTS:
        r = switch(web, "on", name)
        assert r.status_code == 409 and r.json()["ok"] is False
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
    r = switch(w, "on")
    assert r.status_code == 409 and r.json()["ok"] is False
    assert ai(w)["on"] is False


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
    refused = switch(web, "on", "ai6")
    assert refused.status_code == 400 and refused.json() == {
        "ok": False, "error": "알 수 없는 요청입니다"}
    assert web.post("/api/ai/switch", {"action": "on"}).status_code == 400


def test_claudes_choice_and_reasons_are_in_the_data(env, web):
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
    body = web.http.get("/api/ai").json()
    pick = body["pick"]
    assert pick["model"] == "claude-opus-5-5"
    assert pick["buys"] == [{"symbol": STOCK, "name": "삼성전자",
                             "reason": "자사주를 <b>삽니다</b>"}]    # raw text; the app escapes
    assert [s["reason"] for s in pick["skips"]] == ["유상증자 결정"]
    records = " ".join(r["text"] for r in ai(web, "ai2")["records"])
    assert "Claude 선택 1번째" in records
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


# ---------------------------------------------------------------- AI-3

def test_ai3_is_off_and_has_its_own_trader(env, web):
    from autotrade.bot import trader3

    assert isinstance(web.app.state.ai["ai3"], trader3.Ai3Trader)
    assert not isinstance(web.app.state.ai["ai2"], trader3.Ai3Trader)
    assert ai(web, "ai3")["on"] is False and not account.load("ai3")[0].on


def test_ai3_switches_on_alone_and_every_stop_switches_it_off(env, web):
    switched_on(env, web, "ai3")
    assert account.load("ai3")[0].on and not account.load("ai1")[0].on
    web.post("/api/paper/stop")
    assert all_off()
    assert switch(web, "on", "ai3").status_code == 409


def test_ai3s_plan_and_the_rejected_proposals_are_in_the_data(env, web):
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
    plan = web.http.get("/api/ai").json()["plan"]
    assert plan["model"] == "claude-sonnet-5-5" and plan["cost"] == 0.041
    assert plan["market_data"] is False and plan["note"] == "조용한 날"
    assert plan["inputs"] == {"candidates": 20, "held": 1, "filings": 7, "reads": 3}
    assert plan["orders"][0]["amount_won"] == 300_000 and plan["orders"][0]["name"] == "삼성전자"
    assert plan["orders"][0]["reason"] == "자사주 <b>매입</b>"
    assert plan["rejected"] == ["999999 buy: 후보 밖"]
    assert "<i>환각</i> 종목" in plan["reply"]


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


def test_ai4_is_off_and_has_its_own_ordinary_trader(env, web):
    from autotrade.bot import trader3

    assert not isinstance(web.app.state.ai["ai4"], trader3.Ai3Trader)
    assert ai(web, "ai4")["on"] is False and not account.load("ai4")[0].on


def test_ai4_switches_on_alone_and_every_stop_switches_it_off(env, web):
    switched_on(env, web, "ai4")
    assert account.load("ai4")[0].on and not account.load("ai1")[0].on
    web.post("/api/paper/stop")
    assert all_off()
