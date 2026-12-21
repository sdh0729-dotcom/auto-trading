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
        self.cond = {}

    def get_order(self, oid):
        return self.order[oid]

    def list_open_orders(self, symbol=None):
        return self.open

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
