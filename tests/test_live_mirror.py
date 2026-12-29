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


# ---- Task 3: the mirror -------------------------------------------------------------------

from dataclasses import dataclass as _dc
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from autotrade.app.paper.engine import Result
from autotrade.app.paper.ledger import client_order_id_for

KST = timezone(timedelta(hours=9))
DAY = datetime(2026, 12, 29, 9, 5, tzinfo=KST)


class Rates:
    def slippage(self, symbol, price):
        return Decimal(0)

    def buy_amount(self, symbol, qty, price):
        return qty * price


@_dc
class Snap:
    total_krw: Decimal | None
    cash_krw: Decimal | None


class FakeEngine:
    """Just what `AiMirror` touches: a clock, a session, held shares, and the two requests."""

    def __init__(self, held=None):
        self.now = DAY
        self.running = True
        self.phase = "continuous"
        self.held = dict(held or {})
        self.used = {}
        self.orders = {}
        self.calls = []
        self.refuse = None                      # a Result to answer every request with
        self._rates = Rates()
        self.prices = {}
        self.client = SimpleNamespace(
            get_prices=lambda syms: [{"symbol": s, "lastPrice": str(self.prices[s])}
                                     for s in syms if s in self.prices])
        self.session = SimpleNamespace(phase=lambda now: self.phase)
        engine = self
        self.ledger = SimpleNamespace(state=lambda: SimpleNamespace(
            held=lambda s: engine.held.get(s, 0), used_tokens=engine.used, orders=engine.orders))

    def clock(self):
        return self.now

    def interval(self):
        return 1

    def _send(self, side, symbol, qty, token, limits=None):
        self.calls.append(dict(side=side, symbol=symbol, qty=qty, token=token, limits=limits))
        if self.refuse is not None:
            return self.refuse
        oid = f"live-{len(self.calls)}"
        self.used[client_order_id_for(token)] = oid
        self.orders[oid] = SimpleNamespace(quantity=qty)
        self.held[symbol] = self.held.get(symbol, 0) + (qty if side == "BUY" else -qty)
        return Result(True, "체결되었습니다")

    def request_buy(self, symbol, qty, order_type, price, token, **kw):
        return self._send("BUY", symbol, qty, token, kw.get("limits"))

    def request_sell(self, symbol, qty, order_type, price, token):
        return self._send("SELL", symbol, qty, token)


class World:
    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.engine = FakeEngine()
        self.snap = Snap(Decimal(1_000_000), Decimal(500_000))
        self.rows = {"ai4": [{"type": "start", "seq": 1}]}
        self.engine.prices = {"031820": 6000, "091810": 3000, "099390": 15_000}

    def ai_path(self, account):
        return self.tmp / f"{account}.jsonl"

    def ai(self, account, side, symbol, qty=10, price=6000, day=DAY):
        rows = self.rows.setdefault(account, [{"type": "start", "seq": 1}])
        seq = rows[-1]["seq"] + 1
        oid = f"paper-{seq}"
        at = day.isoformat()
        rows.append({"type": "order_created", "seq": seq, "order_id": oid, "symbol": symbol,
                     "side": side, "at": at})
        rows.append({"type": "order_fill", "seq": seq + 1, "order_id": oid, "price": price,
                     "quantity": qty, "at": at})
        write(self.ai_path(account), rows)

    def mirror(self):
        return mirror.AiMirror(self.engine, path=self.tmp / "mirror.json",
                               log_path=self.tmp / "log.jsonl",
                               orders_path=self.tmp / "orders.txt",
                               ai_ledger_path=self.ai_path, snapshot=lambda: self.snap)

    def raise_(self, m, account="ai4", mode="live"):
        m.apply(account, mode)

    def texts(self, m):
        return [r["text"] for r in m.records(50)]


@pytest.fixture
def w(tmp_path, monkeypatch):
    monkeypatch.setattr(mirror.control, "stop_active", lambda: False)
    return World(tmp_path)


def test_a_buy_after_switching_on_is_followed_with_the_derived_limits(w):
    m = w.mirror()
    w.raise_(m)
    w.ai("ai4", "BUY", "031820")
    m.step()
    [call] = w.engine.calls
    assert (call["side"], call["symbol"], call["qty"]) == ("BUY", "031820", 16)   # 100,000 / 6,000
    limits = call["limits"]
    assert (limits.per_order, limits.total_invested, limits.daily_buys, limits.max_positions,
            limits.daily_loss) == (100_000, 1_000_000, 1_000_000, 10, 200_000)
    settings, _ = m.settings()
    assert settings.owners == {"031820": ("ai4",)} and settings.qty == {"031820": 16}
    assert call["token"].startswith("auto-mirror-buy-ai4-")
    assert call["token"] and client_order_id_for(call["token"]) in mirror.auto_orders(w.tmp / "orders.txt")


def test_holdings_from_before_switching_on_are_not_followed_and_their_sale_is_ignored(w):
    w.ai("ai4", "BUY", "031820")                      # bought by the AI before it was switched on
    m = w.mirror()
    w.raise_(m)
    m.step()
    w.ai("ai4", "SELL", "031820")
    m.step()
    assert w.engine.calls == []


def test_price_above_the_amount_buys_one_share_when_cash_allows_and_skips_when_it_does_not(w):
    m = w.mirror()
    w.raise_(m)
    w.engine.prices["099390"] = 150_000               # more than a tenth of the account
    w.snap = Snap(Decimal(1_000_000), Decimal(200_000))
    w.ai("ai4", "BUY", "099390")
    m.step()
    assert [(c["symbol"], c["qty"]) for c in w.engine.calls] == [("099390", 1)]
    w.snap = Snap(Decimal(1_000_000), Decimal(100_000))
    w.ai("ai4", "BUY", "091810")
    w.engine.prices["091810"] = 150_000
    m.step()
    assert len(w.engine.calls) == 1
    assert any("1주를 살 수 없" in t for t in w.texts(m))


def test_snapshot_unavailable_skips_the_buy_and_records_why(w):
    m = w.mirror()
    w.raise_(m)
    w.snap = Snap(None, None)
    w.ai("ai4", "BUY", "031820")
    m.step()
    assert w.engine.calls == []
    assert any("총자산" in t for t in w.texts(m))


def test_two_ais_buying_the_same_symbol_buy_once_and_sell_after_both_sold(w):
    m = w.mirror()
    w.raise_(m, "ai4")
    w.raise_(m, "ai1")
    w.ai("ai4", "BUY", "031820")
    w.ai("ai1", "BUY", "031820")
    m.step()
    assert [c["side"] for c in w.engine.calls] == ["BUY"]
    assert set(m.settings()[0].owners["031820"]) == {"ai4", "ai1"}
    w.ai("ai4", "SELL", "031820")
    m.step()
    assert [c["side"] for c in w.engine.calls] == ["BUY"]          # ai1 still holds it
    w.ai("ai1", "SELL", "031820")
    m.step()
    assert [c["side"] for c in w.engine.calls] == ["BUY", "SELL"]
    assert m.settings()[0].owners == {} and m.settings()[0].qty == {}


def test_sell_is_capped_at_the_shares_actually_held(w):
    m = w.mirror()
    w.raise_(m)
    w.ai("ai4", "BUY", "031820")
    m.step()
    w.engine.held["031820"] = 4                        # the user sold the rest in the Toss app
    w.ai("ai4", "SELL", "031820")
    m.step()
    assert (w.engine.calls[-1]["side"], w.engine.calls[-1]["qty"]) == ("SELL", 4)
    # now nothing is held at all
    w.ai("ai4", "BUY", "091810")
    m.step()
    w.engine.held["091810"] = 0
    n = len(w.engine.calls)
    w.ai("ai4", "SELL", "091810")
    m.step()
    assert len(w.engine.calls) == n
    assert m.settings()[0].qty == {} and m.settings()[0].owners == {}


def test_the_same_ai_fill_is_never_ordered_twice(w):
    m = w.mirror()
    w.raise_(m)
    w.ai("ai4", "BUY", "031820")
    m.step()
    m.step()
    w.mirror().step()                                  # a restart
    assert len(w.engine.calls) == 1


def test_a_crash_after_the_order_but_before_the_book_does_not_order_again(w):
    m = w.mirror()
    w.raise_(m)
    w.ai("ai4", "BUY", "031820")
    m.step()
    again = w.mirror()
    settings, _ = again.settings()
    mirror.save(w.tmp / "mirror.json", mirror.replace(settings, cursors={"ai4": 1}, owners={}, qty={}))
    again.step()                                       # the book was lost; the token is known
    assert len(w.engine.calls) == 1
    assert again.settings()[0].qty == {"031820": 16}


def test_emergency_stop_blocks_buys_but_not_sells(w, monkeypatch):
    m = w.mirror()
    w.raise_(m)
    w.ai("ai4", "BUY", "031820")
    m.step()
    monkeypatch.setattr(mirror.control, "stop_active", lambda: True)
    w.ai("ai4", "BUY", "091810")
    w.ai("ai4", "SELL", "031820")
    m.step()
    assert [(c["side"], c["symbol"]) for c in w.engine.calls] == [("BUY", "031820"),
                                                                  ("SELL", "031820")]


def test_watch_mode_records_without_ordering(w):
    m = w.mirror()
    w.raise_(m, mode="watch")
    w.ai("ai4", "BUY", "031820")
    m.step()
    assert w.engine.calls == []
    assert any("지켜보기" in t and "031820" in t for t in w.texts(m))
    assert m.settings()[0].owners == {}


def test_off_mode_does_nothing(w):
    m = w.mirror()
    w.ai("ai4", "BUY", "031820")
    m.step()
    assert w.engine.calls == [] and w.texts(m) == []


def test_a_buy_that_could_not_be_sent_today_is_dropped_the_next_day_but_a_sell_keeps_retrying(w):
    m = w.mirror()
    w.raise_(m)
    w.ai("ai4", "BUY", "031820")
    w.engine.refuse = Result(False, "현재가를 받지 못해 주문을 받을 수 없습니다.", code="invalid-request")
    m.step()
    assert len(w.engine.calls) == 1 and m.settings()[0].cursors["ai4"] < mirror.last_seq(w.ai_path("ai4"))
    w.engine.now = DAY + timedelta(minutes=6)           # after the retry gap, still the same day
    m.step()
    assert len(w.engine.calls) == 2
    w.engine.now = DAY + timedelta(days=1)              # the next day: given up on, said so
    m.step()
    assert len(w.engine.calls) == 2
    assert m.settings()[0].cursors["ai4"] == mirror.last_seq(w.ai_path("ai4"))
    assert any("그날" in t for t in w.texts(m))
    # a sell is never dropped
    w.engine.refuse = None
    w.engine.now = DAY + timedelta(days=1, hours=1)
    w.engine.held["091810"] = 10
    mirror.save(w.tmp / "mirror.json", mirror.replace(m.settings()[0], owners={"091810": ("ai4",)},
                                                     qty={"091810": 10}))
    w.ai("ai4", "SELL", "091810", day=w.engine.now)
    w.engine.refuse = Result(False, "일시 오류", code="invalid-request")
    m.step()
    first = len(w.engine.calls)
    w.engine.now += timedelta(days=3)
    m.step()
    assert len(w.engine.calls) == first + 1
    assert m.settings()[0].cursors["ai4"] < mirror.last_seq(w.ai_path("ai4"))
