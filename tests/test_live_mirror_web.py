"""The live app's AI-follow switch: raising an account to `live` needs the PIN and is refused
during the emergency stop; `watch` and `off` need nothing; only ai1, ai4, ai5 and ai6 exist."""
from __future__ import annotations

from urllib.parse import urlencode

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from autotrade.app import live_web
from autotrade.app.live import mirror, pin
from tests.test_live_mirror import FakeEngine

FORM = {"Content-Type": "application/x-www-form-urlencoded"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADE_APP_DIR", str(tmp_path))
    monkeypatch.setattr(live_web.control, "stop_active", lambda: False)
    app = FastAPI()
    app.state.engine = None
    app.state.mirror = mirror.AiMirror(FakeEngine(), path=tmp_path / "mirror.json",
                                       log_path=tmp_path / "log.jsonl",
                                       orders_path=tmp_path / "orders.txt",
                                       ai_ledger_path=lambda a: tmp_path / f"{a}.jsonl",
                                       snapshot=lambda: None)
    live_web.register(app)
    pin.set_pin("123456")
    c = TestClient(app)
    c.mirror = app.state.mirror
    return c


def post_(c, **f):
    return c.post("/api/live/mirror", content=urlencode(f), headers=FORM)


def modes(c):
    return {a: v["mode"] for a, v in c.get("/api/live/mirror").json()["accounts"].items()}


def test_get_lists_the_four_accounts_all_off_by_default(client):
    d = client.get("/api/live/mirror").json()
    assert d["ok"] is True and d["records"] == []
    assert modes(client) == {"ai1": "off", "ai4": "off", "ai5": "off", "ai6": "off"}


def test_live_needs_the_pin_but_watch_and_off_do_not(client):
    assert post_(client, account="ai4", mode="live").status_code == 403
    assert post_(client, account="ai4", mode="live", pin="000000").status_code == 403
    assert modes(client)["ai4"] == "off"
    assert post_(client, account="ai4", mode="watch").json()["ok"] is True
    assert modes(client)["ai4"] == "watch"
    assert post_(client, account="ai4", mode="live", pin="123456").json()["ok"] is True
    assert modes(client)["ai4"] == "live"
    assert post_(client, account="ai4", mode="off").json()["ok"] is True
    assert modes(client)["ai4"] == "off"


def test_live_is_refused_during_the_emergency_stop(client, monkeypatch):
    monkeypatch.setattr(live_web.control, "stop_active", lambda: True)
    r = post_(client, account="ai4", mode="live", pin="123456")
    assert r.status_code == 409 and modes(client)["ai4"] == "off"
    assert post_(client, account="ai4", mode="watch").json()["ok"] is True      # still allowed


@pytest.mark.parametrize("account,mode", [("ai2", "live"), ("d4", "watch"), ("ai4", "banana")])
def test_unlisted_accounts_and_unknown_modes_are_refused(client, account, mode):
    assert post_(client, account=account, mode=mode, pin="123456").status_code == 400
    assert modes(client) == {"ai1": "off", "ai4": "off", "ai5": "off", "ai6": "off"}


def test_without_a_mirror_the_api_says_so(client):
    client.app.state.mirror = None
    assert client.get("/api/live/mirror").json()["available"] is False
    assert post_(client, account="ai4", mode="watch").status_code == 409


def test_create_app_keeps_the_mirror_on_its_state(tmp_path, monkeypatch):
    from autotrade.app.account import AccountCache
    from autotrade.app.web import create_app
    monkeypatch.setenv("AUTOTRADE_APP_DIR", str(tmp_path))
    marker = object()
    app = create_app(AccountCache(type("C", (), {"get": lambda s: (None, "x")})()),
                     mirror=marker, mode="live")
    assert app.state.mirror is marker


def test_a_broken_settings_file_is_refused_not_overwritten(client, tmp_path):
    (tmp_path / "mirror.json").write_text("{broken", encoding="utf-8")
    r = post_(client, account="ai4", mode="off")
    assert r.status_code == 409 and "mirror.json" in r.json()["error"]
    assert (tmp_path / "mirror.json").read_text(encoding="utf-8") == "{broken"
    assert client.get("/api/live/mirror").json()["error"]


def test_get_shows_what_the_mirror_holds(client, tmp_path):
    mirror.save(tmp_path / "mirror.json", mirror.Settings(
        modes={"ai1": "off", "ai4": "live", "ai5": "off"}, owners={"031820": ("ai4",)},
        qty={"031820": 16}, base={"031820": 0}))
    d = client.get("/api/live/mirror").json()
    assert d["holdings"] == [{"symbol": "031820", "owners": ["ai4"], "qty": 16}]
