"""Following the AI paper accounts on the real account: reading their fills, sizing a buy,
the settings file, and the mirror that places the orders."""
from __future__ import annotations

import json
from decimal import Decimal

import pytest

from autotrade.app.live import mirror


def write(path, rows, tail=""):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + tail, encoding="utf-8")


def created(seq, oid, symbol, side):
    return {"type": "order_created", "seq": seq, "order_id": oid, "symbol": symbol, "side": side,
            "at": "2026-12-29T09:01:10+09:00"}


def fill(seq, oid, price, qty):
    return {"type": "order_fill", "seq": seq, "order_id": oid, "price": price, "quantity": qty,
            "at": "2026-12-29T09:01:10+09:00"}


def ledger_rows():
    return [{"type": "start", "seq": 1},
            created(2, "paper-2", "031820", "BUY"), fill(3, "paper-2", 6030, 82),
            created(4, "paper-3", "031820", "SELL"), fill(5, "paper-3", 6500, 82)]


# ---- Task 1: reading fills, sizing -------------------------------------------------------

def test_read_fills_pairs_orders_with_fills(tmp_path):
    path = tmp_path / "ledger.jsonl"
    write(path, ledger_rows())
    fills = mirror.read_fills(path, account="ai4")
    assert [(f.seq, f.order_id, f.symbol, f.side, f.qty, f.price, f.account) for f in fills] == [
        (3, "paper-2", "031820", "BUY", 82, 6030, "ai4"),
        (5, "paper-3", "031820", "SELL", 82, 6500, "ai4")]
    assert [f.seq for f in mirror.read_fills(path, after_seq=3, account="ai4")] == [5]
    assert mirror.last_seq(path) == 5


def test_read_fills_ignores_a_half_written_last_line_and_a_missing_file(tmp_path):
    path = tmp_path / "ledger.jsonl"
    write(path, ledger_rows(), tail='{"type": "order_fill", "seq": 6, "order_')
    assert [f.seq for f in mirror.read_fills(path)] == [3, 5]
    assert mirror.last_seq(path) == 5
    gone = tmp_path / "nothing.jsonl"
    assert mirror.read_fills(gone) == []
    assert mirror.last_seq(gone) == 0


def test_buy_amount_is_the_smallest_of_ten_percent_limit_and_cash():
    assert mirror.buy_amount(1_000_000, 500_000, 50_000) == 50_000
    assert mirror.buy_amount(1_000_000, 500_000, 300_000) == 100_000
    assert mirror.buy_amount(1_000_000, 30_000, 300_000) == 30_000


def test_one_share_is_bought_when_price_exceeds_amount_but_cash_covers_it():
    cost = lambda q, p: q * p                         # noqa: E731  no commission
    assert mirror.buy_quantity(cost, 15_000, 10_000, 20_000) == 1
    assert mirror.buy_quantity(cost, 15_000, 10_000, 14_000) == 0
    assert mirror.buy_quantity(cost, 5_000, 50_000, 500_000) == 10
    assert mirror.buy_quantity(cost, 5_000, 52_000, 500_000) == 10


# ---- Task 2: the settings file ------------------------------------------------------------

def test_missing_settings_file_means_everything_off(tmp_path):
    settings, why = mirror.load(tmp_path / "mirror.json")
    assert why is None
    assert settings.modes == {a: "off" for a in mirror.MIRRORED}
    assert settings.owners == {} and settings.qty == {}


def test_broken_settings_file_means_everything_off_with_a_reason(tmp_path):
    path = tmp_path / "mirror.json"
    for text in ("{not json", json.dumps({"modes": {"ai1": "banana"}}), json.dumps([1])):
        path.write_text(text, encoding="utf-8")
        settings, why = mirror.load(path)
        assert why == mirror.UNREADABLE
        assert set(settings.modes.values()) == {"off"}


def test_settings_round_trip_through_save_and_load(tmp_path):
    path = tmp_path / "mirror.json"
    s = mirror.Settings(modes={"ai1": "off", "ai4": "live", "ai5": "watch"},
                        cursors={"ai4": 21}, owners={"031820": ("ai4",)}, qty={"031820": 82})
    mirror.save(path, s)
    assert mirror.load(path) == (s, None)
    assert oct(path.stat().st_mode & 0o777) == "0o600"


def test_raising_a_mode_puts_the_cursor_at_the_end_of_the_ai_ledger():
    s = mirror.Settings.off()
    out = mirror.set_mode(s, "ai4", "live", tail=40)
    assert out.modes["ai4"] == "live" and out.cursors["ai4"] == 40
    assert mirror.set_mode(out, "ai4", "off", tail=50).cursors["ai4"] == 40   # lowering keeps it
    assert mirror.set_mode(out, "ai4", "watch", tail=60).cursors["ai4"] == 40  # live -> watch is lower
    watching = mirror.set_mode(s, "ai4", "watch", tail=45)
    assert watching.cursors["ai4"] == 45
    assert mirror.set_mode(watching, "ai4", "live", tail=70).cursors["ai4"] == 70  # raised again


def test_only_ai1_ai4_ai5_can_be_mirrored():
    s = mirror.Settings.off()
    for account in ("ai2", "ai3", "d4"):
        with pytest.raises(ValueError):
            mirror.set_mode(s, account, "live", tail=1)
    with pytest.raises(ValueError):
        mirror.set_mode(s, "ai4", "banana", tail=1)
