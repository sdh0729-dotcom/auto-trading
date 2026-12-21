"""Paper and live are two apps: separate folders, separate passwords, the live one starts
without the paper engine, the AI accounts or the auto rules (stage 1 of real orders)."""
from __future__ import annotations

import pytest
from typer.testing import CliRunner

from autotrade import cli
from autotrade.app import security
from autotrade.data.store import app_dir, app_mode, data_root


def test_paper_is_the_default_and_keeps_its_old_folder(monkeypatch):
    monkeypatch.delenv("AUTOTRADE_MODE", raising=False)
    monkeypatch.delenv("AUTOTRADE_APP_DIR", raising=False)
    assert app_mode() == "paper"
    assert app_dir() == data_root() / "app"


def test_live_has_its_own_folder_that_shares_nothing_with_paper(monkeypatch):
    monkeypatch.delenv("AUTOTRADE_APP_DIR", raising=False)
    monkeypatch.setenv("AUTOTRADE_MODE", "live")
    live = app_dir()
    monkeypatch.setenv("AUTOTRADE_MODE", "paper")
    paper = app_dir()
    assert live == data_root() / "live" / "app" and live != paper
    assert not live.is_relative_to(paper) and not paper.is_relative_to(live)


@pytest.mark.parametrize("bad", ["Live", "real", "prod", "paper,live"])
def test_an_unknown_mode_is_an_error_not_a_fallback(monkeypatch, bad):
    monkeypatch.setenv("AUTOTRADE_MODE", bad)
    with pytest.raises(ValueError, match="AUTOTRADE_MODE"):
        app_mode()


def test_every_app_file_follows_the_mode(monkeypatch):
    from autotrade.app import basket, history, watchlist
    from autotrade.app.paper import auto, control, ledger, limits

    monkeypatch.delenv("AUTOTRADE_APP_DIR", raising=False)
    getters = [basket.path, history._path, watchlist.path, control.stop_path,
               limits.limits_path, ledger.default_path, auto.default_path,
               auto.default_log_path]
    monkeypatch.setenv("AUTOTRADE_MODE", "paper")
    paper = [g() for g in getters]
    monkeypatch.setenv("AUTOTRADE_MODE", "live")
    live = [g() for g in getters]
    assert all(a != b for a, b in zip(paper, live))
    assert all(p.is_relative_to(data_root() / "app") for p in paper)
    assert all(p.is_relative_to(data_root() / "live" / "app") for p in live)
    assert security._path() == data_root() / "app" / "auth.json"   # one login for both


def test_one_login_serves_both_apps(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOTRADE_DATA", str(tmp_path))
    monkeypatch.delenv("AUTOTRADE_APP_DIR", raising=False)
    monkeypatch.setenv("AUTOTRADE_MODE", "paper")
    security.set_password("paper-password-1")
    monkeypatch.setenv("AUTOTRADE_MODE", "live")
    assert security.has_password()


def test_the_run_command_refuses_an_unknown_mode():
    result = CliRunner().invoke(cli.app, ["app", "run", "--mode", "real"])
    assert result.exit_code != 0 and "both, paper, live" in result.output


def test_live_starts_no_paper_engine_or_ai_and_the_rules_only_in_live_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOTRADE_DATA", str(tmp_path))
    monkeypatch.delenv("AUTOTRADE_APP_DIR", raising=False)
    monkeypatch.delenv("AUTOTRADE_MODE", raising=False)
    started, served = [], {}
    for name in ("_start_paper_engine", "_start_auto_sell", "_start_auto_buy", "_start_ai"):
        monkeypatch.setattr(cli, name, lambda *a, _n=name, **k: started.append(_n))
    import threading
    monkeypatch.setattr(cli, "_start_live_engine", lambda c: (
        None, cli.LIVE_NOT_CONNECTED, threading.Event(), None))
    monkeypatch.setattr(cli.pipeline, "make_client_from_env", lambda *a, **k: object())
    monkeypatch.setattr("autotrade.app.web.create_app",
                        lambda *a, **k: served.update(k, args=a) or object())
    monkeypatch.setattr("uvicorn.run", lambda app, **k: served.update(port=k["port"]))
    monkeypatch.setenv("AUTOTRADE_MODE", "live")
    security.set_password("live-password-22")
    result = CliRunner().invoke(cli.app, ["app", "run", "--mode", "live"])
    assert result.exit_code == 0, result.output
    assert started == ["_start_auto_sell", "_start_auto_buy"]    # live rules (engine is None here)
    assert served["port"] == 8766 and served["engine"] is None
    assert served["engine_note"] == cli.LIVE_NOT_CONNECTED
    assert served["ai"] is None
    assert "[실전]" in result.output


def test_one_process_serves_two_apps_with_one_login(monkeypatch, tmp_path):
    """The paper app at / and the live app at /live in one server: one login opens both, and
    each answers as its own mode."""
    from fastapi.testclient import TestClient

    from autotrade.app.account import AccountCache
    from autotrade.app.dual import DualApp
    from autotrade.app.web import create_app

    monkeypatch.setenv("AUTOTRADE_DATA", str(tmp_path))
    monkeypatch.delenv("AUTOTRADE_APP_DIR", raising=False)
    monkeypatch.delenv("AUTOTRADE_MODE", raising=False)
    security.set_password("shared-password-11")

    def make(mode):
        return create_app(AccountCache(lambda: None, first_wait=0), None, mode=mode)

    client = TestClient(DualApp(make("paper"), make("live")), base_url="http://127.0.0.1",
                        follow_redirects=False, headers={"origin": "http://127.0.0.1"})
    assert client.get("/api/session").status_code == 401
    assert client.get("/live/api/session").status_code == 401
    r = client.post("/login", data={"password": "shared-password-11"})
    assert r.status_code == 303
    assert client.get("/api/session").json()["mode"] == "paper"
    assert client.get("/live/api/session").json()["mode"] == "live"   # no second login
    assert client.get("/api/live/settings").status_code == 404        # the paper app has none
    assert client.get("/live/api/live/settings").json()["enabled"] is False


def test_the_live_login_page_posts_to_the_live_address(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from autotrade.app.account import AccountCache
    from autotrade.app.dual import DualApp
    from autotrade.app.web import create_app

    monkeypatch.setenv("AUTOTRADE_DATA", str(tmp_path))
    monkeypatch.delenv("AUTOTRADE_APP_DIR", raising=False)
    monkeypatch.delenv("AUTOTRADE_MODE", raising=False)

    def make(mode):
        return create_app(AccountCache(lambda: None, first_wait=0), None, mode=mode)

    client = TestClient(DualApp(make("paper"), make("live")), base_url="http://127.0.0.1",
                        follow_redirects=False)
    assert 'action="/live/login"' in client.get("/live/login").text
    assert 'action="/login"' in client.get("/login").text
