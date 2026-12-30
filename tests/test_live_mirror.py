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


def test_buy_amount_is_the_smallest_of_a_fifth_limit_and_cash():
    assert mirror.SHARE == 5
    assert mirror.buy_amount(1_000_000, 500_000, 50_000) == 50_000
    assert mirror.buy_amount(1_000_000, 500_000, 300_000) == 200_000
    assert mirror.buy_amount(1_000_000, 30_000, 300_000) == 30_000
    assert mirror.buy_amount(100_000, 100_000, 100_000) == 20_000      # the 100,000 won account


def test_the_derived_limit_follows_a_fifth_of_the_account():
    assert mirror.derived_limits(100_000).per_order == 21_000
    assert mirror.derived_limits(100_000, one_share=30_000).per_order == 31_500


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
    s = mirror.Settings(modes={"ai1": "off", "ai4": "live", "ai5": "watch", "ai6": "off"},
                        cursors={"ai4": 21}, owners={"031820": ("ai4",)}, qty={"031820": 82},
                        base={"031820": 5})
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


def test_only_the_rule_accounts_can_be_mirrored():
    s = mirror.Settings.off()
    assert mirror.MIRRORED == ("ai1", "ai4", "ai5", "ai6") and s.modes["ai6"] == "off"
    assert mirror.set_mode(s, "ai6", "live", tail=7).cursors["ai6"] == 7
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
    """Just what `AiMirror` touches: a clock, a session, held shares, and the two requests.
    Orders look like the real ledger's: a token is used as soon as an order is created, even
    when Toss then rejects it, and a fill only counts once its status is FILLED."""

    def __init__(self, held=None):
        self.now = DAY
        self.running = True
        self.phase = "continuous"
        self.held = dict(held or {})
        self.used = {}
        self.orders = {}
        self.calls = []
        self.refuse = None                      # a Result answered before any order is created
        self.partial = None                     # a SELL fills this many shares, then is canceled
        self.incidents = []
        self.mode = "filled"                    # "filled" | "pending" | "rejected"
        self._rates = Rates()
        self.prices = {}
        self.client = SimpleNamespace(
            get_prices=lambda syms: [{"symbol": s, "lastPrice": str(self.prices[s])}
                                     for s in syms if s in self.prices])
        self.session = SimpleNamespace(phase=lambda now: self.phase)
        engine = self
        self.ledger = SimpleNamespace(
            append=lambda ev: engine.incidents.append(ev),
            state=lambda: SimpleNamespace(
                held=lambda s: engine.held.get(s, 0), used_tokens=engine.used,
                orders=engine.orders,
                open_sell_quantity=lambda s: sum(o.quantity - o.filled_quantity
                                                 for o in engine.orders.values()
                                                 if o.is_open and o.side == "SELL"
                                                 and o.symbol == s),
                open_orders=lambda side=None: [o for o in engine.orders.values()
                                               if o.is_open and (side is None or o.side == side)]))

    def clock(self):
        return self.now

    def interval(self):
        return 1

    def _apply(self, o):
        o.filled_quantity = o.quantity
        o.status, o.is_open = "FILLED", False
        self.held[o.symbol] = self.held.get(o.symbol, 0) + (o.quantity if o.side == "BUY"
                                                              else -o.quantity)

    def fill_pending(self):
        for o in list(self.orders.values()):
            if o.is_open:
                self._apply(o)

    def _send(self, side, symbol, qty, token, limits=None):
        self.calls.append(dict(side=side, symbol=symbol, qty=qty, token=token, limits=limits))
        if self.refuse is not None:
            return self.refuse
        oid = f"live-{len(self.calls)}"
        o = SimpleNamespace(symbol=symbol, side=side, quantity=qty, filled_quantity=0,
                            status="PENDING", is_open=True)
        self.used[client_order_id_for(token)] = oid
        self.orders[oid] = o
        if self.partial is not None and side == "SELL":
            part, self.partial = self.partial, None
            o.filled_quantity, o.status, o.is_open = part, "CANCELED", False
            self.held[symbol] = self.held.get(symbol, 0) - part
            return Result(True, "일부만 체결되었습니다")
        if self.mode == "filled":
            self._apply(o)
        elif self.mode == "rejected":
            o.status, o.is_open = "REJECTED", False
            return Result(False, "토스가 주문을 거절했습니다", code="invalid-request")
        return Result(True, "접수되었습니다" if self.mode == "pending" else "체결되었습니다")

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
    monkeypatch.setattr(mirror, "SHARE", 10)    # these cases were written for a tenth of the account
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
            limits.daily_loss) == (105_000, 1_000_000, 1_000_000, 10, 200_000)  # 10% + a 5% margin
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
    assert any("제때" in t for t in w.texts(m))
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


# ---- the review's findings: each of these failed before the fix ----------------------------

def test_a_rejected_buy_is_not_booked_and_the_users_own_shares_are_never_sold(w):
    m = w.mirror()
    w.raise_(m)
    w.engine.held["031820"] = 20                       # shares the user bought himself
    w.engine.mode = "rejected"
    w.ai("ai4", "BUY", "031820")
    m.step()
    assert m.settings()[0].qty == {} and m.settings()[0].owners == {}
    w.engine.mode = "filled"
    w.engine.now += timedelta(minutes=6)               # after the retry gap: a new attempt
    m.step()
    settings, _ = m.settings()
    assert settings.qty == {"031820": 16}              # booked from the fill, not the request
    assert settings.base == {"031820": 20}             # what was held outside the mirror


def test_a_rejected_buy_never_books_and_never_sells_users_shares_when_the_ai_sells(w):
    m = w.mirror()
    w.raise_(m)
    w.engine.held["031820"] = 20
    w.engine.mode = "rejected"
    w.ai("ai4", "BUY", "031820")
    m.step()
    w.engine.mode = "filled"
    w.engine.now += timedelta(minutes=45)              # past the 30-minute window: given up
    w.ai("ai4", "SELL", "031820", day=w.engine.now)
    m.step()
    assert all(c["side"] == "BUY" for c in w.engine.calls)
    assert w.engine.held["031820"] == 20


def test_a_rejected_sell_is_retried_with_a_new_token_and_the_book_is_kept(w):
    m = w.mirror()
    w.raise_(m)
    w.ai("ai4", "BUY", "031820")
    m.step()
    w.engine.mode = "rejected"
    w.ai("ai4", "SELL", "031820")
    m.step()
    assert m.settings()[0].qty == {"031820": 16}       # still booked: the shares are still held
    w.engine.mode = "filled"
    w.engine.now += timedelta(minutes=6)
    m.step()
    sells = [c for c in w.engine.calls if c["side"] == "SELL"]
    assert len(sells) == 2 and sells[0]["token"] != sells[1]["token"]
    assert m.settings()[0].qty == {} and w.engine.held["031820"] == 0


def test_the_one_share_fallback_passes_limits_that_allow_one_share(w):
    m = w.mirror()
    w.raise_(m)
    w.engine.prices["099390"] = 150_000                # a tenth of the account is 100,000
    w.snap = Snap(Decimal(1_000_000), Decimal(200_000))
    w.ai("ai4", "BUY", "099390")
    m.step()
    [call] = w.engine.calls
    assert call["qty"] == 1 and call["limits"].per_order >= 150_000
    assert call["limits"].total_invested == 1_000_000


def test_a_refusal_that_will_not_go_away_does_not_block_the_next_fills(w):
    m = w.mirror()
    w.raise_(m)
    w.engine.refuse = Result(False, "동시 보유 한도", code="account-restricted")
    w.ai("ai4", "BUY", "031820")
    m.step()
    w.engine.refuse = None
    w.ai("ai4", "BUY", "091810")
    m.step()
    assert [c["symbol"] for c in w.engine.calls] == ["031820", "091810"]
    assert m.settings()[0].qty.get("091810")


def test_a_sell_waits_while_the_buy_it_follows_is_not_filled_yet(w):
    m = w.mirror()
    w.raise_(m)
    w.engine.mode = "pending"
    w.ai("ai4", "BUY", "031820")
    w.ai("ai4", "SELL", "031820")
    m.step()
    assert [c["side"] for c in w.engine.calls] == ["BUY"]
    assert m.settings()[0].qty == {}                   # not booked before it filled
    w.engine.fill_pending()
    w.engine.mode = "filled"
    m.step()
    assert [c["side"] for c in w.engine.calls] == ["BUY", "SELL"]
    assert w.engine.held["031820"] == 0 and m.settings()[0].qty == {}


def test_the_book_follows_actual_exits_and_the_users_own_shares_are_never_sold(w):
    m = w.mirror()
    w.raise_(m)
    w.engine.held["031820"] = 30                       # the user's own
    w.ai("ai4", "BUY", "031820")
    m.step()
    assert w.engine.held["031820"] == 46
    w.engine.held["031820"] = 0                        # a protection sold the whole position
    m.step()                                           # the next look reconciles the book
    assert m.settings()[0].qty == {} and m.settings()[0].owners == {}
    w.ai("ai4", "SELL", "031820")
    m.step()
    assert w.engine.held["031820"] == 0 and [c["side"] for c in w.engine.calls] == ["BUY"]
    w.ai("ai4", "BUY", "031820")                       # a new AI buy is followed again
    m.step()
    assert [c["side"] for c in w.engine.calls] == ["BUY", "BUY"]


def test_a_sell_never_takes_more_than_was_added_above_the_users_own_shares(w):
    m = w.mirror()
    w.raise_(m)
    w.engine.held["031820"] = 30
    w.ai("ai4", "BUY", "031820")
    m.step()
    w.engine.held["031820"] = 40                       # the user sold 6 of his own shares
    w.ai("ai4", "SELL", "031820")
    m.step()
    sell = [c for c in w.engine.calls if c["side"] == "SELL"][-1]
    assert sell["qty"] == 10


def test_lowering_a_mode_keeps_following_the_sells_of_what_is_already_held(w):
    m = w.mirror()
    w.raise_(m, "ai4")
    w.raise_(m, "ai1")
    w.ai("ai4", "BUY", "031820")
    w.ai("ai1", "BUY", "031820")
    m.step()
    w.raise_(m, "ai4", "off")
    w.ai("ai4", "SELL", "031820")
    w.ai("ai4", "BUY", "091810")                       # a new buy is not followed while off
    m.step()
    assert [c["side"] for c in w.engine.calls] == ["BUY"]
    w.ai("ai1", "SELL", "031820")
    m.step()
    assert [c["side"] for c in w.engine.calls] == ["BUY", "SELL"]    # nothing was stranded
    w.raise_(m, "ai1", "watch")
    w.ai("ai1", "BUY", "099390")
    m.step()
    assert len(w.engine.calls) == 2


def test_apply_refuses_to_overwrite_a_broken_settings_file(w):
    m = w.mirror()
    (w.tmp / "mirror.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError):
        m.apply("ai4", "off")
    assert (w.tmp / "mirror.json").read_text(encoding="utf-8") == "{broken"


def test_apply_refuses_when_the_ai_ledger_cannot_be_read(w):
    m = w.mirror()
    w.ai_path("ai4").mkdir()                           # exists but is not a readable file
    with pytest.raises(OSError):
        m.apply("ai4", "live")


def test_a_failed_sell_keeps_the_owner_so_another_ais_buy_does_not_buy_a_second_lot(w):
    m = w.mirror()
    w.raise_(m, "ai1")
    w.raise_(m, "ai4")
    w.ai("ai1", "BUY", "031820")
    m.step()
    w.engine.mode = "rejected"
    w.ai("ai1", "SELL", "031820")
    w.ai("ai4", "BUY", "031820")
    m.step()
    buys = [c for c in w.engine.calls if c["side"] == "BUY"]
    assert len(buys) == 1
    assert "ai1" in m.settings()[0].owners["031820"]


def test_a_buy_is_given_up_after_thirty_minutes_even_on_the_same_day(w):
    m = w.mirror()
    w.raise_(m)
    w.ai("ai4", "BUY", "031820")
    w.engine.refuse = Result(False, "현재가를 받지 못해", code="invalid-request")
    m.step()
    w.engine.now = DAY + timedelta(minutes=31)
    m.step()
    assert len(w.engine.calls) == 1
    assert m.settings()[0].cursors["ai4"] == mirror.last_seq(w.ai_path("ai4"))


# ---- review fixes (Phase 1-2) -------------------------------------------------------------

def test_a_partly_filled_sell_is_finished_with_the_rest_not_forgotten(w):
    m = w.mirror()
    w.raise_(m)
    w.ai("ai4", "BUY", "031820")
    m.step()                                            # the mirror holds 16
    w.engine.partial = 6                                # the sell fills 6, the rest is canceled
    w.ai("ai4", "SELL", "031820")
    m.step()
    assert w.engine.held["031820"] == 10
    for _ in range(3):
        w.engine.now += timedelta(minutes=5)
        m.step()
    assert w.engine.held["031820"] == 0                 # the other ten were sold too
    assert [c["qty"] for c in w.engine.calls if c["side"] == "SELL"] == [16, 10]
    assert m.settings()[0].qty == {} and m.settings()[0].owners == {}


def test_a_buy_still_open_does_not_hold_back_another_names_sell(w):
    m = w.mirror()
    w.raise_(m)
    w.ai("ai4", "BUY", "031820")
    m.step()                                            # 031820 is held
    w.engine.mode = "pending"
    w.ai("ai4", "BUY", "091810")
    m.step()                                            # 091810 sent, not settled
    w.engine.mode = "filled"
    w.ai("ai4", "SELL", "031820")
    m.step()
    assert ("SELL", "031820") in [(c["side"], c["symbol"]) for c in w.engine.calls]


def test_a_buy_given_up_after_a_hundred_attempts_is_recorded_and_skipped(w, monkeypatch):
    monkeypatch.setattr(mirror, "RETRY_AFTER", timedelta(0))
    m = w.mirror()
    w.raise_(m)
    w.engine.mode = "rejected"
    w.ai("ai4", "BUY", "031820")
    for _ in range(130):
        m.step()
    assert len([c for c in w.engine.calls if c["side"] == "BUY"]) <= mirror.MAX_ATTEMPTS
    assert any("그만두었습니다" in t for t in w.texts(m))
    assert w.engine.incidents


def test_a_name_still_held_keeps_its_place_when_the_mode_is_raised_again():
    s = mirror.Settings(modes={"ai1": "off", "ai4": "off", "ai5": "off"}, cursors={"ai4": 10},
                        owners={"031820": ("ai4",)}, qty={"031820": 16})
    assert mirror.set_mode(s, "ai4", "live", tail=99).cursors["ai4"] == 10
    empty = mirror.Settings(modes=s.modes, cursors={"ai4": 10})
    assert mirror.set_mode(empty, "ai4", "live", tail=99).cursors["ai4"] == 99


def test_a_buy_filled_in_parts_is_booked_once(w):
    m = w.mirror()
    w.raise_(m)
    rows = w.rows["ai4"]
    rows.append({"type": "order_created", "seq": 2, "order_id": "paper-2", "symbol": "031820",
                 "side": "BUY", "at": DAY.isoformat()})
    rows.append({"type": "order_fill", "seq": 3, "order_id": "paper-2", "price": 6000,
                 "quantity": 40, "at": DAY.isoformat()})
    rows.append({"type": "order_fill", "seq": 4, "order_id": "paper-2", "price": 6000,
                 "quantity": 42, "at": DAY.isoformat()})
    write(w.ai_path("ai4"), rows)
    m.step()
    assert len(w.engine.calls) == 1 and m.settings()[0].qty == {"031820": 16}
    assert m.settings()[0].cursors["ai4"] == 4


def test_the_emergency_stop_switches_every_account_off_but_keeps_following_sells(w, monkeypatch):
    m = w.mirror()
    w.raise_(m)
    w.ai("ai4", "BUY", "031820")
    m.step()
    monkeypatch.setattr(mirror.control, "stop_active", lambda: True)
    m.step()
    assert set(m.settings()[0].modes.values()) == {"off"}
    monkeypatch.setattr(mirror.control, "stop_active", lambda: False)
    w.ai("ai4", "SELL", "031820")
    m.step()
    assert [c["side"] for c in w.engine.calls] == ["BUY", "SELL"]       # the held name is sold


def test_shares_the_user_sold_from_his_own_are_not_taken_from_the_book(w):
    w.engine.held = {"031820": 5}                       # five of his own
    m = w.mirror()
    w.raise_(m)
    w.ai("ai4", "BUY", "031820")
    m.step()
    assert w.engine.held["031820"] == 21 and m.settings()[0].base == {"031820": 5}
    w.engine.held["031820"] = 18                        # he sold three, in the Toss app
    m.step()
    settings = m.settings()[0]
    assert settings.qty == {"031820": 16} and settings.base == {"031820": 2}


def test_the_account_read_survives_a_missing_exchange_rate_and_reads_won_cash_once(tmp_path):
    reads = []

    class Client:
        account_seq = 1

        def get_holdings(self):
            return {"items": [{"currency": "KRW", "symbol": "005930", "marketCountry": "KR"},
                              {"currency": "USD", "symbol": "NVDA", "marketCountry": "US"}],
                    "marketValue": {"amount": {"krw": "900000", "usd": "100.5"}}}

        def get_buying_power(self, currency):
            reads.append(currency)
            return "250000" if currency == "KRW" else "10"

        def get_exchange_rate(self):
            raise RuntimeError("no rate")

    engine = FakeEngine()
    engine.client = Client()
    m = mirror.AiMirror(engine, path=tmp_path / "m.json", log_path=tmp_path / "l.jsonl",
                        orders_path=tmp_path / "o.txt")
    snap = m._read_snapshot()
    assert snap.total_krw == 1_150_000 and snap.cash_krw == 250_000     # won only: no rate
    assert reads == ["KRW"]


def test_lag_is_how_far_the_cursor_is_behind_the_ai_ledger(tmp_path, monkeypatch):
    from autotrade.app.live import mirror
    monkeypatch.setattr(mirror, "last_seq", lambda p: 12)
    s = mirror.Settings(modes={"ai1": "real", "ai4": "off", "ai5": "show"},
                        cursors={"ai1": 9, "ai5": 12})
    assert mirror.lag(s) == {"ai1": 3, "ai5": 0}      # off accounts are not followed
