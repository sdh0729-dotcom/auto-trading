import json
import os
import stat

import pytest

from autotrade.app.live import pin, settings
from autotrade.app.paper.limits import load_limits


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADE_APP_DIR", str(tmp_path))
    return tmp_path


def test_pin_must_be_six_digits_and_is_stored_hashed_and_private(folder):
    for bad in ("12345", "1234567", "12345a", ""):
        with pytest.raises(ValueError):
            pin.set_pin(bad)
    pin.set_pin("123456")
    text = (folder / "pin.json").read_text()
    assert "123456" not in text and stat.S_IMODE(os.stat(folder / "pin.json").st_mode) == 0o600


def test_verify_right_wrong_unset_and_lockout():
    g = pin.PinGuard()
    assert g.verify("123456") == "unset"
    pin.set_pin("123456")
    assert g.verify("000000") == "wrong" and g.verify("123456") == "ok"
    for _ in range(5):
        g.verify("999999")
    assert g.verify("123456") == "locked" and g.locked_for() > 0


def test_state_defaults_off_and_survives_damage(folder):
    assert settings.load_state() == {"enabled": False, "first_order_done": False}
    settings.set_enabled(True)
    assert settings.load_state()["enabled"] is True
    (folder / "live-state.json").write_text("{oops")
    assert settings.load_state() == {"enabled": False, "first_order_done": False}


def test_first_order_flag_is_kept_when_switching():
    settings.mark_first_order_done()
    settings.set_enabled(True)
    settings.set_enabled(False)
    assert settings.load_state() == {"enabled": False, "first_order_done": True}


def test_limits_need_all_five_positive_whole_numbers(folder):
    full = dict(total_invested=300000, per_order=100000, daily_buys=200000, max_positions=3,
                daily_loss=10000)
    settings.write_limits(full)
    assert load_limits().total_invested == 300000
    for bad in ({**full, "per_order": 0}, {**full, "per_order": 1.5}, {**full, "per_order": True},
                {k: v for k, v in full.items() if k != "daily_loss"}):
        with pytest.raises(ValueError):
            settings.write_limits(bad)
    assert json.loads((folder / "limits.json").read_text())["per_order"] == 100000
