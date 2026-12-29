from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

from autotrade.app.live.engine import LiveSyncer
from autotrade.app.live.link import LinkFile
from autotrade.app.paper.ledger import Ledger
from autotrade.app.paper.types import OrderRequest
from autotrade.toss.orders import ConditionalInfo, OrderInfo

KST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 22, 9, 5, tzinfo=KST)


class Fake:
    def __init__(self):
        self.order = {}
        self.open = []
        self.closed = []
        self.open_protections = []
        self.cond = {}

    def get_order(self, oid):
        return self.order[oid]

    def list_open_orders(self, symbol=None):
        return self.open

    def list_closed_orders(self, symbol=None):
        return self.closed

    def list_open_protections(self, symbol=None):
        return self.open_protections

    def cancel_protection(self, cid):
        self.canceled = getattr(self, "canceled", []) + [cid]

    def get_protection(self, cid):
        return self.cond[cid]


def info(**kw):
    base = dict(order_id="o1", symbol="005930", side="BUY", order_type="LIMIT", status="PENDING",
                price=70000, quantity=10, filled_quantity=0, average_price=None,
                filled_amount=None, commission=None, tax=None, ordered_at=NOW)
    return OrderInfo(**{**base, **kw})


def setup(tmp_path):
    clock = {"t": NOW}
    ledger = Ledger(tmp_path / "l.jsonl", clock=lambda: clock["t"], starting_cash=1_000_000_000)
    link, fake = LinkFile(tmp_path / "k.json"), Fake()
    o, _ = ledger.create_order("tk", OrderRequest("005930", "BUY", "LIMIT", 10, 70000), at=NOW)
    return LiveSyncer(ledger, fake, link, lambda: clock["t"]), ledger, link, fake, o, clock


def test_a_fill_in_toss_reaches_the_ledger_once(tmp_path):
    s, ledger, link, fake, o, _ = setup(tmp_path)
    link.put("orders", o.id, state="accepted", client_order_id=o.client_order_id,
             toss_order_id="o1")
    fake.order["o1"] = info(status="FILLED", filled_quantity=10, average_price=Decimal(70000),
                            filled_amount=700000, commission=105, tax=0)
    s.sync_once()
    s.sync_once()
    st = ledger.state()
    assert st.orders[o.id].status == "FILLED" and st.positions["005930"].qty == 10
    assert s.fresh()


def test_a_mismatch_writes_no_fill_records_an_incident_and_blocks(tmp_path):
    s, ledger, link, fake, o, _ = setup(tmp_path)
    link.put("orders", o.id, state="accepted", client_order_id=o.client_order_id,
             toss_order_id="o1")
    fake.order["o1"] = info(symbol="000660")
    s.sync_once()
    assert ledger.state().orders[o.id].filled_quantity == 0
    assert s.problem and not s.fresh() and ledger.state().incidents[-1].kind == "engine_error"


def test_freshness_expires_after_sixty_seconds(tmp_path):
    s, ledger, link, fake, o, clock = setup(tmp_path)
    s.sync_once()
    assert s.fresh()
    clock["t"] = NOW + timedelta(seconds=61)
    assert not s.fresh()


def test_an_unknown_order_is_bound_when_exactly_one_matches(tmp_path):
    s, ledger, link, fake, o, _ = setup(tmp_path)
    link.put("orders", o.id, state="unknown", client_order_id=o.client_order_id, sent_at=NOW)
    fake.open = [info(order_id="o7")]
    fake.order["o7"] = info(order_id="o7")
    s.sync_once()
    assert link.get("orders", o.id)["toss_order_id"] == "o7"
    assert link.get("orders", o.id)["state"] == "accepted"


def test_an_unknown_order_matches_when_toss_gives_the_time_as_text(tmp_path):
    s, ledger, link, fake, o, _ = setup(tmp_path)
    link.put("orders", o.id, state="unknown", client_order_id=o.client_order_id, sent_at=NOW)
    fake.open = [info(order_id="o7", ordered_at="2026-12-22T09:05:03+09:00")]
    fake.order["o7"] = info(order_id="o7")
    s.sync_once()
    assert s.problem is None and link.get("orders", o.id)["toss_order_id"] == "o7"


def test_a_market_order_that_already_filled_is_found_among_the_closed_ones(tmp_path):
    s, ledger, link, fake, o, _ = setup(tmp_path)
    link.put("orders", o.id, state="unknown", client_order_id=o.client_order_id, sent_at=NOW)
    fake.closed = [info(order_id="o8", status="FILLED", filled_quantity=10, average_price=70000,
                        filled_amount=700000, commission=105, tax=0,
                        ordered_at="2026-12-22T09:05:01+09:00")]
    fake.order["o8"] = fake.closed[0]
    s.sync_once()
    assert link.get("orders", o.id)["state"] == "accepted"
    assert ledger.state().orders[o.id].status == "FILLED"


def test_an_order_stuck_in_sending_is_looked_for_after_two_minutes(tmp_path):
    s, ledger, link, fake, o, clock = setup(tmp_path)
    link.put("orders", o.id, state="sending", client_order_id=o.client_order_id, sent_at=NOW)
    fake.open = [info(order_id="o9", ordered_at="2026-12-22T09:05:03+09:00")]
    fake.order["o9"] = info(order_id="o9")
    clock["t"] = NOW + timedelta(seconds=30)
    s.sync_once()
    assert link.get("orders", o.id)["state"] == "sending"       # still being sent: left alone
    clock["t"] = NOW + timedelta(minutes=3)
    s.sync_once()
    assert link.get("orders", o.id)["state"] == "accepted"


def test_an_unknown_order_not_found_after_ten_minutes_is_a_problem(tmp_path):
    s, ledger, link, fake, o, clock = setup(tmp_path)
    link.put("orders", o.id, state="unknown", client_order_id=o.client_order_id, sent_at=NOW)
    s.sync_once()
    assert s.problem is None                       # young: just wait
    clock["t"] = NOW + timedelta(minutes=11)
    s.sync_once()
    assert s.problem and link.get("orders", o.id)["state"] == "unknown"


def test_a_fired_stop_creates_the_ledger_sell_and_binds_the_toss_order(tmp_path):
    s, ledger, link, fake, o, _ = setup(tmp_path)
    ledger.append({"type": "order_fill", "fill_id": "f", "order_id": o.id, "quantity": 10,
                   "price": 70000, "commission": 0, "tax": 0, "at": NOW})
    from autotrade.app.paper.types import Leg
    ledger.append({"type": "protection_registered", "protection_id": "oco-9",
                   "symbol": "005930", "quantity": 10, "client_order_id": "p-1",
                   "expire_date": date(2027, 6, 22),
                   "first": {"order_side": "SELL", "trigger_price": 74200, "order_price": 74200},
                   "second": {"order_side": "SELL", "trigger_price": 67900, "order_price": 67900},
                   "at": NOW})
    link.put("protections", "oco-9", state="accepted", client_order_id="p-1",
             toss_conditional_id="c1")
    leg = {"status": "X", "side": "SELL", "trigger": 1, "price": 1, "order_id": None}
    fake.cond["c1"] = ConditionalInfo("c1", "OCO", "ORDERED", "005930", 10,
                                      (leg, {**leg, "order_id": "9001"}), "2027-06-22")
    s.sync_once()
    st = ledger.state()
    new = st.protections["oco-9"].order_id
    assert st.protections["oco-9"].status == "ORDERED" and st.orders[new].side == "SELL"
    assert link.get("orders", new)["toss_order_id"] == "9001"


# --- LiveEngine ----------------------------------------------------------------------

import threading  # noqa: E402

from autotrade.app.live.broker import TossBroker  # noqa: E402
from autotrade.app.live.engine import LiveEngine, load_live_limits  # noqa: E402
from autotrade.app.paper.limits import CostRates  # noqa: E402
from autotrade.app.paper.market import KrSession  # noqa: E402


class Client:
    power = "100000000"

    def get_buying_power(self, currency):
        return self.power

    def get_warnings(self, symbol):
        return []

    def get_prices(self, symbols):
        raise RuntimeError("no network in tests")

    def get_price_limits(self, symbol):
        raise RuntimeError("no network in tests")


class Sent:
    def __init__(self):
        self.calls = []

    def place_order(self, **kw):
        self.calls.append(kw)
        raise AssertionError("no order may be sent in this test")


def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADE_APP_DIR", str(tmp_path / "app"))
    clock = lambda: NOW  # noqa: E731
    ledger = Ledger(tmp_path / "l.jsonl", clock=clock, starting_cash=1_000_000_000)
    link = LinkFile(tmp_path / "k.json")
    orders = Sent()
    broker = TossBroker(ledger, orders, link, clock=clock, stop_active=lambda: False)
    syncer = LiveSyncer(ledger, Fake(), link, clock)
    rates = CostRates(commission=Decimal("0.00015"), sell_tax={"stock": Decimal("0.0018")},
                      slippage_ticks=1)
    e = LiveEngine(broker, ledger, Client(), KrSession(), clock, threading.Event().wait,
                   state_path=tmp_path / "e.json", lock_path=tmp_path / "e.lock", rates=rates,
                   settings_path=tmp_path / "s.json", syncer=syncer)
    return e, syncer, orders


def test_without_live_limits_every_buy_is_refused_and_nothing_is_sent(tmp_path, monkeypatch):
    e, syncer, orders = engine(tmp_path, monkeypatch)
    assert load_live_limits().error
    e.acquire()
    syncer.sync_once()
    r = e.request_buy("005930", 1, "LIMIT", 70000, "tok1")
    assert not r.ok and orders.calls == []


def test_a_buy_needs_a_fresh_sync(tmp_path, monkeypatch):
    e, syncer, orders = engine(tmp_path, monkeypatch)
    e.acquire()
    from autotrade.app.live import settings as st
    st.set_enabled(True)
    r = e.request_buy("005930", 1, "LIMIT", 70000, "tok1")
    assert not r.ok and "60초" in r.message and orders.calls == []


def test_a_cycle_runs_without_bars_and_marks_the_sync_fresh(tmp_path, monkeypatch):
    e, syncer, orders = engine(tmp_path, monkeypatch)
    e.acquire()
    e.step()
    assert syncer.fresh()


def test_a_sync_problem_and_a_stale_sync_are_shown_as_alerts(tmp_path, monkeypatch):
    e, syncer, orders = engine(tmp_path, monkeypatch)
    e.acquire()
    syncer.sync_once = lambda: setattr(syncer, "problem", "장부 10주, 토스 4주")
    e.step()
    assert any("장부 10주" in a for a in e.status()["alerts"])
    syncer.sync_once = lambda: setattr(syncer, "problem", None)      # healed, but never "fresh"
    e.step()
    assert not any("장부 10주" in a for a in e.status()["alerts"])


def test_the_prices_of_all_watched_names_come_in_one_request(tmp_path, monkeypatch):
    e, syncer, orders = engine(tmp_path, monkeypatch)
    e.acquire()
    calls = []

    class C(Client):
        def get_prices(self, symbols):
            calls.append(list(symbols))
            raise RuntimeError("boom")
    e.client = C()
    e._watched = lambda state: ["005930", "000660"]
    e.step()
    assert calls == [["005930", "000660"]]
    assert any("prices" in a or "RuntimeError" in a for a in e.status()["alerts"])


# --- switches ------------------------------------------------------------------------

from autotrade.app.live import settings as live_settings  # noqa: E402


def test_a_buy_is_refused_while_live_is_off(tmp_path, monkeypatch):
    e, syncer, orders = engine(tmp_path, monkeypatch)
    e.acquire()
    syncer.sync_once()
    r = e.request_buy("005930", 1, "LIMIT", 70000, "tok1")
    assert not r.ok and "꺼져" in r.message


def test_the_first_order_is_limited_to_one_share(tmp_path, monkeypatch):
    e, syncer, orders = engine(tmp_path, monkeypatch)
    e.acquire()
    syncer.sync_once()
    live_settings.set_enabled(True)
    r = e.request_buy("005930", 2, "LIMIT", 70000, "tok1")
    assert not r.ok and "1주" in r.message and orders.calls == []
    live_settings.mark_first_order_done()
    r = e.request_buy("005930", 2, "LIMIT", 70000, "tok2")
    assert "1주" not in r.message          # now it fails later (no live limits), not on the 1-share rule


# --- reconcile and a protection cancelled in the Toss app --------------------------------

from autotrade.toss.auth import TossApiError  # noqa: E402


def with_position(tmp_path):
    s, ledger, link, fake, o, clock = setup(tmp_path)
    ledger.append({"type": "order_fill", "fill_id": "f", "order_id": o.id, "quantity": 10,
                   "price": 70000, "commission": 0, "tax": 0, "at": NOW})
    return s, ledger, link, fake, o


def test_toss_holding_fewer_shares_than_the_ledger_is_a_problem(tmp_path):
    s, ledger, link, fake, o = with_position(tmp_path)
    s.holdings = lambda: {"items": [{"marketCountry": "KR", "symbol": "005930", "quantity": "4"}]}
    s.sync_once()
    assert s.problem and ledger.state().incidents[-1].kind in ("engine_error", "reconcile_mismatch")
    assert any(i.kind == "reconcile_mismatch" for i in ledger.state().incidents)


def test_matching_holdings_pass_and_toss_only_positions_are_ignored(tmp_path):
    s, ledger, link, fake, o = with_position(tmp_path)
    s.holdings = lambda: {"items": [
        {"marketCountry": "KR", "symbol": "005930", "quantity": "10"},
        {"marketCountry": "KR", "symbol": "000660", "quantity": "5"}]}
    s.sync_once()
    assert s.problem is None and s.fresh()


def test_a_protection_gone_from_toss_is_closed_in_the_ledger(tmp_path):
    s, ledger, link, fake, o = with_position(tmp_path)
    ledger.append({"type": "protection_registered", "protection_id": "oco-9",
                   "symbol": "005930", "quantity": 10, "client_order_id": "p-1",
                   "expire_date": date(2027, 6, 22),
                   "first": {"order_side": "SELL", "trigger_price": 74200, "order_price": 74200},
                   "second": {"order_side": "SELL", "trigger_price": 67900, "order_price": 67900},
                   "at": NOW})
    link.put("protections", "oco-9", state="accepted", client_order_id="p-1",
             toss_conditional_id="c1")

    def gone(cid):
        raise TossApiError(404, "conditional-order-not-found", "r")
    fake.get_protection = gone
    s.sync_once()
    assert ledger.state().protections["oco-9"].status == "CANCELED"


def at(s, ledger, when):
    s.clock = ledger.clock = lambda: when


def test_a_standing_mismatch_is_written_down_once_not_every_look(tmp_path):
    s, ledger, link, fake, o = with_position(tmp_path)
    s.holdings = lambda: {"items": [{"marketCountry": "KR", "symbol": "005930", "quantity": "4"}]}
    for n in range(6):
        at(s, ledger, NOW + timedelta(seconds=10 * n))
        s.sync_once()
    kinds = [i.kind for i in ledger.state().incidents]
    assert s.problem and kinds.count("reconcile_mismatch") == 1 and kinds.count("engine_error") == 1


def test_holdings_are_compared_again_during_the_day(tmp_path):
    s, ledger, link, fake, o = with_position(tmp_path)
    s.holdings = lambda: {"items": [{"marketCountry": "KR", "symbol": "005930", "quantity": "10"}]}
    s.sync_once()
    assert s.problem is None
    s.holdings = lambda: {"items": [{"marketCountry": "KR", "symbol": "005930", "quantity": "4"}]}
    at(s, ledger, NOW + timedelta(minutes=2))
    s.sync_once()
    assert s.problem is None                                # too soon to look again
    at(s, ledger, NOW + timedelta(minutes=10))
    s.sync_once()
    assert s.problem


def test_reducing_a_held_position_ends_its_protection_first(tmp_path):
    s, ledger, link, fake, o = with_position(tmp_path)
    ledger.append({"type": "protection_registered", "protection_id": "oco-9",
                   "symbol": "005930", "quantity": 10, "client_order_id": "p-1",
                   "expire_date": date(2027, 6, 22),
                   "first": {"order_side": "SELL", "trigger_price": 74200, "order_price": 74200},
                   "second": {"order_side": "SELL", "trigger_price": 67900, "order_price": 67900},
                   "at": NOW})
    link.put("protections", "oco-9", state="accepted", client_order_id="p-1",
             toss_conditional_id="c1")
    s.holdings = lambda: {"items": [{"marketCountry": "KR", "symbol": "005930", "quantity": "4"}]}
    s.reduce("005930")
    assert fake.canceled == ["c1"]
    state = ledger.state()
    assert state.protections["oco-9"].status == "CANCELED" and state.positions["005930"].qty == 4


def test_a_replaced_order_is_closed_and_a_finished_protection_that_never_fired_too(tmp_path):
    s, ledger, link, fake, o, _ = setup(tmp_path)
    link.put("orders", o.id, state="accepted", client_order_id=o.client_order_id,
             toss_order_id="o5")
    fake.order["o5"] = info(order_id="o5", status="REPLACED")
    s.sync_once()
    assert not ledger.state().orders[o.id].is_open


def test_a_completed_conditional_order_without_a_fired_leg_is_closed(tmp_path):
    from autotrade.toss.orders import ConditionalInfo
    s, ledger, link, fake, o = with_position(tmp_path)
    ledger.append({"type": "protection_registered", "protection_id": "oco-9",
                   "symbol": "005930", "quantity": 10, "client_order_id": "p-1",
                   "expire_date": date(2027, 6, 22),
                   "first": {"order_side": "SELL", "trigger_price": 74200, "order_price": 74200},
                   "second": {"order_side": "SELL", "trigger_price": 67900, "order_price": 67900},
                   "at": NOW})
    link.put("protections", "oco-9", state="accepted", client_order_id="p-1",
             toss_conditional_id="c1")
    fake.cond["c1"] = ConditionalInfo(conditional_id="c1", type="OCO", status="COMPLETED",
                                      symbol="005930", quantity=10,
                                      legs=({"status": "CANCELED"}, {"status": "CANCELED"}),
                                      expire_date="2027-06-22")
    s.sync_once()
    assert ledger.state().protections["oco-9"].status == "CANCELED"


def unknown_protection(tmp_path, state="unknown"):
    s, ledger, link, fake, o = with_position(tmp_path)
    ledger.append({"type": "protection_registered", "protection_id": "oco-9",
                   "symbol": "005930", "quantity": 10, "client_order_id": "p-1",
                   "expire_date": date(2027, 6, 22),
                   "first": {"order_side": "SELL", "trigger_price": 74200, "order_price": 74200},
                   "second": {"order_side": "SELL", "trigger_price": 67900, "order_price": 67900},
                   "at": NOW})
    link.put("protections", "oco-9", state=state, client_order_id="p-1", sent_at=NOW)
    return s, ledger, link, fake


def cond(cid="c7", quantity=10):
    from autotrade.toss.orders import ConditionalInfo
    return ConditionalInfo(conditional_id=cid, type="OCO", status="WATCHING", symbol="005930",
                           quantity=quantity, legs=(), expire_date="2027-06-22")


def test_an_unconfirmed_protection_found_open_at_toss_is_bound(tmp_path):
    s, ledger, link, fake = unknown_protection(tmp_path)
    fake.open_protections = [cond()]
    fake.cond["c7"] = cond()
    s.sync_once()
    assert link.get("protections", "oco-9")["state"] == "accepted"
    assert link.get("protections", "oco-9")["toss_conditional_id"] == "c7"
    assert ledger.state().protections["oco-9"].status == "WATCHING"


def test_an_unconfirmed_protection_toss_never_had_is_closed_after_ten_minutes(tmp_path):
    s, ledger, link, fake = unknown_protection(tmp_path)
    s.sync_once()
    assert ledger.state().protections["oco-9"].status == "WATCHING"     # young: wait
    later = NOW + timedelta(minutes=11)
    s.clock = ledger.clock = lambda: later
    s.sync_once()
    assert ledger.state().protections["oco-9"].status == "CANCELED"
    assert link.get("protections", "oco-9")["state"] == "refused"


# --- shares bought in the Toss app are adopted into the ledger (never sent as an order) ---

def held(qty="3", avg="71250.5", symbol="005930"):
    return {"items": [{"marketCountry": "KR", "symbol": symbol, "name": "삼성전자",
                       "quantity": qty, "averagePurchasePrice": avg}]}


def test_adopting_records_the_toss_holding_without_touching_cash(tmp_path):
    s, ledger, link, fake, o, clock = setup(tmp_path)
    ledger.append({"type": "order_canceled", "order_id": o.id, "at": NOW})
    s.holdings = lambda: held()
    s.sync_once()
    before = ledger.state()
    assert [h["symbol"] for h in s.adoptable()] == ["005930"]
    s.adopt("005930")
    st = ledger.state()
    pos = st.positions["005930"]
    assert pos.qty == 3 and pos.avg_price == Decimal("71250.5") and st.cash == before.cash
    assert sum(st.bought.values()) == 0 and s.adoptable() == []   # not a buy against the day's limit


def test_adopting_only_the_part_the_ledger_lacks(tmp_path):
    s, ledger, link, fake, o = with_position(tmp_path)          # ledger holds 10
    s.holdings = lambda: held(qty="14", avg="70500")
    assert s.adoptable()[0]["quantity"] == 4
    s.adopt("005930")
    pos = ledger.state().positions["005930"]
    assert pos.qty == 14 and pos.avg_price == (Decimal(70000) * 10 + Decimal(70500) * 4) / 14


def test_adopting_is_refused_while_an_order_of_that_symbol_is_open(tmp_path):
    s, ledger, link, fake, o, clock = setup(tmp_path)           # a BUY order is still open
    s.holdings = lambda: held()
    assert s.adoptable() == []
    try:
        s.adopt("005930")
    except ValueError as e:
        assert "주문" in str(e)
    else:
        raise AssertionError("must refuse")


def test_adopting_a_symbol_toss_does_not_hold_is_refused(tmp_path):
    s, ledger, link, fake, o, clock = setup(tmp_path)
    ledger.append({"type": "order_canceled", "order_id": o.id, "at": NOW})
    s.holdings = lambda: held(symbol="000660")
    try:
        s.adopt("005930")
    except ValueError:
        pass
    else:
        raise AssertionError("must refuse")
    assert ledger.state().positions == {}


# --- shares sold in the Toss app are taken out of the ledger the same way ---

def test_reducible_lists_what_the_ledger_holds_beyond_toss(tmp_path):
    s, ledger, link, fake, o = with_position(tmp_path)          # ledger holds 10
    s.holdings = lambda: held(qty="4")
    assert [(r["symbol"], r["quantity"]) for r in s.reducible()] == [("005930", 6)]
    s.holdings = lambda: {"items": []}                          # sold everything
    assert s.reducible()[0]["quantity"] == 10
    s.holdings = lambda: held(qty="10")
    assert s.reducible() == []


def test_reducing_removes_the_shares_without_cash_or_profit(tmp_path):
    s, ledger, link, fake, o = with_position(tmp_path)
    s.holdings = lambda: held(qty="4")
    before = ledger.state()
    s.reduce("005930")
    st = ledger.state()
    assert st.positions["005930"].qty == 4 and st.cash == before.cash
    assert st.positions["005930"].cost == before.positions["005930"].cost * 4 / 10
    assert st.realized == before.realized
    s.holdings = lambda: {"items": []}
    s.reduce("005930")
    assert "005930" not in ledger.state().positions


def test_a_reduced_ledger_makes_the_sync_healthy_again(tmp_path):
    s, ledger, link, fake, o = with_position(tmp_path)
    s.holdings = lambda: held(qty="4")
    s.sync_once()
    assert s.problem and not s.fresh()
    s.reduce("005930")
    s.sync_once()
    assert s.problem is None and s.fresh()


def test_reducing_is_refused_with_nothing_to_reduce_or_an_open_order(tmp_path):
    s, ledger, link, fake, o = with_position(tmp_path)
    s.holdings = lambda: held(qty="10")
    for call in (lambda: s.reduce("005930"), lambda: s.reduce("000660")):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("must refuse")
    s.holdings = lambda: held(qty="4")
    ledger.create_order("sell1", OrderRequest("005930", "SELL", "LIMIT", 2, 80000), at=NOW)
    assert s.reducible() == []
    try:
        s.reduce("005930")
    except ValueError as e:
        assert "주문" in str(e)
    else:
        raise AssertionError("must refuse")


def test_a_sell_filled_in_toss_is_applied_before_holdings_are_compared(tmp_path):
    """Toss already holds 0 of a symbol whose sell filled; the ledger only learns it in this
    same look. The comparison must come after the fill, or the sync stops for good."""
    s, ledger, link, fake, o = with_position(tmp_path)           # ledger holds 10
    sell, _ = ledger.create_order("sell9", OrderRequest("005930", "SELL", "LIMIT", 10, 69000),
                                  at=NOW)
    link.put("orders", sell.id, state="accepted", client_order_id=sell.client_order_id,
             toss_order_id="s9")
    fake.order["s9"] = info(order_id="s9", side="SELL", status="FILLED", price=69000,
                            quantity=10, filled_quantity=10, average_price=Decimal(69500),
                            filled_amount=695000, commission=104, tax=1251)
    s.holdings = lambda: {"items": []}
    s.sync_once()
    assert s.problem is None and s.fresh()
    assert "005930" not in ledger.state().positions


# --- the live exit rates apply to every holding, not only to new buys -------------------

def protected_engine(tmp_path, monkeypatch, take_trigger, stop_trigger):
    from types import SimpleNamespace
    e, syncer, orders = engine(tmp_path, monkeypatch)
    e.ledger.append({"type": "position_adopted", "symbol": "005930", "quantity": 3,
                     "avg_price": "177700", "at": NOW})
    e.ledger.append({"type": "protection_registered", "protection_id": "oco-9",
                     "symbol": "005930", "quantity": 3, "client_order_id": "p-1",
                     "expire_date": date(2027, 3, 22),
                     "first": {"order_side": "SELL", "trigger_price": take_trigger,
                               "order_price": take_trigger},
                     "second": {"order_side": "SELL", "trigger_price": stop_trigger,
                                "order_price": stop_trigger - 500}, "at": NOW})
    e._quotes["005930"] = (178600, NOW)
    seen = {"cancel": [], "place": []}
    e.broker.price_limits = lambda s, d: None
    e.broker.product = lambda s: "stock"
    e.broker.cancel_conditional = lambda pid: seen["cancel"].append(pid)
    e.broker.place_conditional = lambda req, current: (
        seen["place"].append(req) or SimpleNamespace(status="WATCHING"))
    return e, seen


def test_a_protection_made_at_old_rates_is_remade_at_the_new_ones(tmp_path, monkeypatch):
    e, seen = protected_engine(tmp_path, monkeypatch, 188300, 172400)   # +6% / -3%
    e.set_exit_rates(Decimal("0.03"), Decimal("0.03"))
    e._protect("005930")
    assert seen["cancel"] == ["oco-9"]
    [req] = seen["place"]
    assert 177700 < req.first.trigger_price < 188300 and req.quantity == 3


def test_a_protection_already_at_the_rates_is_left_alone(tmp_path, monkeypatch):
    e, seen = protected_engine(tmp_path, monkeypatch, 183000, 172400)
    e.set_exit_rates(Decimal("0.03"), Decimal("0.03"))
    e._protect("005930")
    assert seen == {"cancel": [], "place": []}


# --- orders of the AI mirror ----------------------------------------------------------------

from autotrade.app.paper.limits import Limits  # noqa: E402

MIRROR_LIMITS = Limits(total_invested=1_000_000, per_order=100_000, daily_buys=1_000_000,
                       max_positions=10, daily_loss=200_000)


def test_mirror_token_skips_the_first_order_rules(tmp_path, monkeypatch):
    e, syncer, orders = engine(tmp_path, monkeypatch)
    e.acquire()
    syncer.sync_once()
    live_settings.set_enabled(True)
    r = e.request_buy("005930", 2, "MARKET", None, "auto-mirror-buy-ai4-paper-2")
    assert "1주" not in r.message and "자동 매수를 하지" not in r.message
    r = e.request_buy("005930", 2, "MARKET", None, "auto-buy-x")
    assert not r.ok and "자동 매수를 하지" in r.message        # other rules still wait


def test_request_buy_uses_the_limits_it_is_given(tmp_path, monkeypatch):
    from autotrade.app.live.engine import NO_LIVE_LIMITS
    e, syncer, orders = engine(tmp_path, monkeypatch)
    e.acquire()
    syncer.sync_once()
    live_settings.set_enabled(True)
    monkeypatch.setattr(e, "_fetch_quote", lambda symbol: 70_000)
    r = e.request_buy("005930", 1, "MARKET", None, "auto-mirror-buy-ai4-a")
    assert not r.ok and NO_LIVE_LIMITS in r.message and orders.calls == []
    with __import__("pytest").raises(AssertionError, match="no order may be sent"):
        e.request_buy("005930", 1, "MARKET", None, "auto-mirror-buy-ai4-b",
                      limits=MIRROR_LIMITS)                 # passed the limits: it reached Toss
    assert len(orders.calls) == 1


def test_the_live_engine_previews_a_market_buy_and_a_sell_without_crashing(tmp_path, monkeypatch):
    e, _, _ = engine(tmp_path, monkeypatch)
    buy = e.preview("005930", "BUY", 10, "MARKET", None, 70000)
    assert buy["unit"] == 70100                         # one tick of slippage on 70,000
    assert buy["commission"] == 106                     # 701,000 * 0.00015, rounded up
    assert buy["total"] == 701_000 + 106 and buy["tax"] == 0
    sell = e.preview("005930", "SELL", 10, "MARKET", None, 70000)
    assert sell["unit"] == 69900 and sell["tax"] == 1259     # 699,000 * 0.0018, rounded up
    limit = e.preview("005930", "BUY", 1, "LIMIT", 70000, 70000)
    assert limit["unit"] == 70000


def test_the_fee_rate_of_a_live_engine_is_not_zero(tmp_path, monkeypatch):
    e, _, _ = engine(tmp_path, monkeypatch)
    assert e.cost_rates.commission == Decimal("0.00015")


def test_live_messages_never_call_the_ledger_paper(tmp_path, monkeypatch):
    from autotrade.app.live.engine import LiveEngine
    from autotrade.app.paper.engine import Engine
    assert LiveEngine.LABEL == "실전" and Engine.LABEL == "모의"


def test_a_buy_larger_than_the_real_buying_power_is_refused_before_anything_is_sent(
        tmp_path, monkeypatch):
    e, syncer, orders = engine(tmp_path, monkeypatch)
    e.acquire()
    syncer.sync_once()
    live_settings.set_enabled(True)
    live_settings.mark_first_order_done()
    e.client.power = "50000"
    r = e.request_buy("005930", 1, "LIMIT", 70000, "tok1")
    assert not r.ok and "주문가능금액" in r.message and orders.calls == []


def test_unreadable_buying_power_refuses_the_buy(tmp_path, monkeypatch):
    e, syncer, orders = engine(tmp_path, monkeypatch)
    e.acquire()
    syncer.sync_once()
    live_settings.set_enabled(True)
    live_settings.mark_first_order_done()

    def boom(c):
        raise RuntimeError("down")
    e.client.get_buying_power = boom
    r = e.request_buy("005930", 1, "LIMIT", 70000, "tok1")
    assert not r.ok and "확인할 수 없어" in r.message
