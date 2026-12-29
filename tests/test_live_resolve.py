"""`lab app link-list` / `link-resolve`: a person settles an order whose fate at Toss is
unknown. Fake Toss objects only."""
import os
import re
import stat
from datetime import date, datetime, timedelta

import pytest
from typer.testing import CliRunner

from autotrade import cli
from autotrade.app.live import pin
from autotrade.app.live.engine import LiveSyncer
from autotrade.app.live.link import LinkFile
from autotrade.app.live.resolve import engine_lock
from autotrade.app.paper import control
from autotrade.app.paper.ledger import KST, Ledger, LedgerError
from autotrade.app.paper.types import OrderRequest
from autotrade.app.runtime import LIVE_START_CASH
from autotrade.data.store import use_mode
from autotrade.toss.auth import TossApiError
from autotrade.toss.orders import ConditionalInfo, OrderInfo

PIN, WRONG = "271828", "314159"
SYM = "005930"


class FakeToss:
    def __init__(self):
        self.open, self.closed, self.protections = [], [], []
        self.error = None
        self.looks = 0

    def _answer(self, value):
        self.looks += 1
        if self.error:
            raise self.error
        return value

    def list_open_orders(self, symbol=None):
        return self._answer(self.open)

    def list_closed_orders(self, symbol=None, *, since=None):
        assert since is not None                 # the whole list, not Toss's first page
        return self._answer(self.closed)

    def list_open_protections(self, symbol=None):
        return self._answer(self.protections)

    def get_order(self, order_id):
        for o in self._answer(self.open + self.closed):
            if o.order_id == order_id:
                return o
        raise TossApiError(404, "order-not-found", "no such order")

    def get_protection(self, cid):
        for c in self._answer(self.protections):
            if c.conditional_id == cid:
                return c
        raise TossApiError(404, "conditional-order-not-found", "no such order")


class World:
    def __init__(self, toss):
        self.toss = toss
        self.sent = datetime.now(KST) - timedelta(minutes=30)
        self.clock = lambda: datetime.now(KST)
        self.ledger = Ledger(clock=lambda: self.sent, starting_cash=LIVE_START_CASH)
        self.link = LinkFile()

    def order(self, state="unknown", token="t1"):
        o, _ = self.ledger.create_order(token, OrderRequest(SYM, "BUY", "LIMIT", 10, 70000),
                                        at=self.sent)
        self.link.put("orders", o.id, state=state, client_order_id=o.client_order_id,
                      sent_at=self.sent)
        return o.id

    def protection(self):
        oid = self.order(state="accepted")
        self.ledger.append({"type": "order_fill", "fill_id": "f", "order_id": oid,
                            "quantity": 10, "price": 70000, "commission": 0, "tax": 0,
                            "at": self.sent})
        self.ledger.append({
            "type": "protection_registered", "protection_id": "oco-9", "symbol": SYM,
            "quantity": 10, "client_order_id": "p-1", "expire_date": date(2100, 1, 1),
            "first": {"order_side": "SELL", "trigger_price": 74200, "order_price": 74200},
            "second": {"order_side": "SELL", "trigger_price": 67900, "order_price": 67900},
            "at": self.sent})
        self.link.put("protections", "oco-9", state="unknown", client_order_id="p-1",
                      sent_at=self.sent)
        return "oco-9"

    def info(self, **kw):
        base = dict(order_id="toss-1", symbol=SYM, side="BUY", order_type="LIMIT",
                    status="PENDING", price=70000, quantity=10, filled_quantity=0,
                    average_price=None, filled_amount=None, commission=None, tax=None,
                    ordered_at=self.sent.isoformat())
        return OrderInfo(**{**base, **kw})

    def files(self):
        return self.link.path.read_bytes(), self.ledger.path.read_bytes()

    def backups(self):
        return sorted((self.link.path.parent / "toss-link-backup").glob("*"))

    def events(self, n=2):
        return self.ledger.events(n)


@pytest.fixture
def world(monkeypatch):
    toss = FakeToss()
    monkeypatch.setattr(cli, "_toss_orders", lambda: toss)
    with use_mode("live"):
        pin.set_pin(PIN)
        control.engage_stop("시험")
        yield World(toss)


def run(*args, text=f"{PIN}\nyes\n"):
    return CliRunner().invoke(cli.app, ["app", *args], input=text)


def resolve(key, outcome, *more, **kw):
    return run("link-resolve", key, "--as", outcome, *more, **kw)


# --- the three outcomes ------------------------------------------------------------------

def test_accepted_binds_the_toss_order_and_the_next_sync_takes_its_fills(world):
    oid = world.order()
    world.toss.closed = [world.info(status="FILLED", filled_quantity=10, average_price=70000,
                                    filled_amount=700000, commission=105, tax=0)]
    r = resolve(oid, "accepted", "--toss-id", "toss-1")
    assert r.exit_code == 0, r.output
    entry = world.link.get("orders", oid)
    assert (entry["state"], entry["toss_order_id"]) == ("accepted", "toss-1")
    assert world.ledger.state().orders[oid].is_open
    [ev] = world.events(1)
    assert (ev["type"], ev["order_id"], ev["outcome"]) == ("manual_resolved", oid, "accepted")
    ledger = Ledger(starting_cash=LIVE_START_CASH)
    syncer = LiveSyncer(ledger, world.toss, world.link, world.clock)
    syncer.sync_once()
    assert syncer.problem is None and ledger.state().positions[SYM].qty == 10


@pytest.mark.parametrize("state", ["unknown", "sending"])
@pytest.mark.parametrize("outcome,closing,status", [
    ("refused", "order_rejected", "REJECTED"), ("void", "order_canceled", "CANCELED")])
def test_refused_and_void_close_the_ledger_order(world, state, outcome, closing, status):
    oid = world.order(state=state)
    before = world.link.path.read_bytes()
    r = resolve(oid, outcome)
    assert r.exit_code == 0, r.output
    assert world.link.get("orders", oid)["state"] == outcome
    assert world.ledger.state().orders[oid].status == status
    last, closed = world.events()
    assert (last["type"], last["outcome"]) == ("manual_resolved", outcome)
    assert closed["type"] == closing and "수동 정리" in closed["reason"]
    [copy] = world.backups()
    assert copy.read_bytes() == before and stat.S_IMODE(os.stat(copy).st_mode) == 0o600
    assert control.stop_active() and "resume --mode live" in r.output


@pytest.mark.parametrize("outcome", ["refused", "void"])
def test_a_protection_is_closed_in_the_ledger(world, outcome):
    pid = world.protection()
    r = resolve(pid, outcome)
    assert r.exit_code == 0, r.output
    assert world.link.get("protections", pid)["state"] == outcome
    assert world.ledger.state().protections[pid].status == "CANCELED"


def test_a_protection_seen_at_toss_is_bound(world):
    pid = world.protection()
    world.toss.protections = [ConditionalInfo("cond-1", "OCO", "WATCHING", SYM, 10, (), None)]
    before = world.files()
    r = resolve(pid, "void")
    assert r.exit_code == 1 and "cond-1" in r.output and world.files() == before
    assert resolve(pid, "accepted", "--toss-id", "cond-1").exit_code == 0
    assert world.link.get("protections", pid)["toss_conditional_id"] == "cond-1"
    assert world.ledger.state().protections[pid].status == "WATCHING"


# --- what Toss says ----------------------------------------------------------------------

@pytest.mark.parametrize("outcome", ["refused", "void"])
@pytest.mark.parametrize("where", ["open", "closed"])
def test_an_order_toss_shows_can_only_be_accepted(world, outcome, where):
    oid = world.order()
    setattr(world.toss, where, [world.info()])
    before = world.files()
    r = resolve(oid, outcome)
    assert r.exit_code == 1 and "accepted로만" in r.output and "toss-1" in r.output
    assert world.files() == before and not world.backups()


def test_an_order_appearing_while_the_question_is_open_stops_it(world, monkeypatch):
    oid = world.order()
    before = world.files()
    answers = iter([PIN, "yes"])

    def prompt(*a, **k):
        answer = next(answers)
        if answer == "yes":
            world.toss.open = [world.info()]
        return answer
    monkeypatch.setattr(cli.typer, "prompt", prompt)
    r = resolve(oid, "void")
    assert r.exit_code == 1 and "accepted로만" in r.output and world.files() == before


def test_when_toss_cannot_be_read_refused_is_denied_and_void_warns(world):
    oid = world.order()
    world.toss.error = RuntimeError("secret-token-abc")
    before = world.files()
    r = resolve(oid, "refused")
    assert r.exit_code == 1 and "조회에 실패" in r.output and world.files() == before
    v = resolve(oid, "void")
    assert v.exit_code == 0 and "주의" in v.output
    assert "secret-token-abc" not in r.output + v.output


def test_without_a_client_accepted_is_allowed_with_a_warning(world, monkeypatch):
    oid = world.order()
    monkeypatch.setattr(cli, "_toss_orders", lambda: None)
    assert resolve(oid, "refused").exit_code == 1
    r = resolve(oid, "accepted", "--toss-id", "toss-1")
    assert r.exit_code == 0 and "주의" in r.output


@pytest.mark.parametrize("args,why", [
    (("accepted",), "--toss-id"),
    (("refused", "--toss-id", "toss-1"), "--toss-id"),
    (("accepted", "--toss-id", "a/b"), "형식"),
    (("accepted", "--toss-id", "nowhere"), "그 번호의 주문이 없습니다"),
    (("accepted", "--toss-id", "other"), "다릅니다"),
    (("accepted", "--toss-id", "taken"), "이미 다른 주문"),
    (("maybe",), "--as")])
def test_a_wrong_outcome_or_toss_id_changes_nothing(world, args, why):
    oid = world.order()
    world.link.put("orders", "paper-99", state="accepted", client_order_id="c",
                   toss_order_id="taken")
    world.toss.closed = [world.info(order_id="other", quantity=3), world.info(order_id="taken")]
    before = world.files()
    r = resolve(oid, *args)
    assert r.exit_code == 1 and why in r.output, r.output
    assert world.files() == before


def test_an_order_already_bound_elsewhere_is_not_this_one(world):
    oid = world.order()
    world.link.put("orders", "paper-99", state="accepted", client_order_id="c",
                   toss_order_id="toss-1")
    world.toss.closed = [world.info()]
    assert resolve(oid, "refused").exit_code == 0


# --- the gates ---------------------------------------------------------------------------

def test_wrong_pins_lock_and_change_nothing(world):
    oid = world.order()
    before = world.files()
    r = resolve(oid, "void", text=f"{WRONG}\n" * 5 + f"{PIN}\nyes\n")
    assert r.exit_code == 1 and "잠겼습니다" in r.output
    assert world.files() == before and world.toss.looks == 0 and not world.backups()
    assert WRONG not in r.output and PIN not in r.output


def test_a_wrong_pin_then_nothing_changes_nothing(world):
    oid = world.order()
    before = world.files()
    r = resolve(oid, "void", text=f"{WRONG}\n")
    assert r.exit_code == 1 and world.files() == before


def test_without_a_pin_nothing_runs(world):
    oid = world.order()
    (control.stop_path().parent / "pin.json").unlink()
    before = world.files()
    r = resolve(oid, "void")
    assert r.exit_code == 1 and "set-pin" in r.output and world.files() == before


def test_it_needs_the_live_stop(world):
    oid = world.order()
    control.release_stop()
    with use_mode("paper"):
        control.engage_stop("모의만")
    before = world.files()
    r = resolve(oid, "void")
    assert r.exit_code == 1 and "stop --mode live" in r.output
    assert "PIN" not in r.output and world.files() == before


def test_it_needs_the_app_off(world):
    oid = world.order()
    before = world.files()
    with engine_lock():
        r = resolve(oid, "void")
    assert r.exit_code == 1 and "앱이 켜져" in r.output and world.files() == before


@pytest.mark.parametrize("answer", ["", "y", "YES", "no"])
def test_only_a_typed_yes_applies(world, answer):
    oid = world.order()
    before = world.files()
    r = resolve(oid, "void", text=f"{PIN}\n{answer}\n")
    assert r.exit_code == 1 and world.files() == before and not world.backups()


def test_a_settled_entry_is_not_settled_again(world):
    oid = world.order()
    assert resolve(oid, "void").exit_code == 0
    before = world.files()
    for outcome in ("void", "refused"):
        r = resolve(oid, outcome)
        assert r.exit_code == 1 and "이미 정리" in r.output and world.files() == before
    assert resolve("paper-77", "void").exit_code == 1


def test_an_order_sent_a_moment_ago_waits(world):
    world.sent = datetime.now(KST) - timedelta(seconds=30)
    oid = world.order()
    before = world.files()
    r = resolve(oid, "void")
    assert r.exit_code == 1 and "2분" in r.output and world.files() == before


# --- a write that fails ------------------------------------------------------------------

def test_a_failed_backup_writes_nothing(world):
    oid = world.order()
    (world.link.path.parent / "toss-link-backup").write_text("in the way")
    before = world.files()
    r = resolve(oid, "void")
    assert r.exit_code == 1 and world.files() == before


def test_a_failed_link_write_keeps_the_file_and_the_same_command_finishes(world, monkeypatch):
    oid = world.order()
    before = world.link.path.read_bytes()

    def full(self, data):
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m:
        m.setattr(LinkFile, "_write", full)
        r = resolve(oid, "refused")
    assert r.exit_code == 1 and world.link.path.read_bytes() == before
    r = resolve(oid, "refused")
    assert r.exit_code == 0, r.output
    assert world.link.get("orders", oid)["state"] == "refused"
    assert world.ledger.state().orders[oid].status == "REJECTED"


# --- the list ----------------------------------------------------------------------------

def test_the_list_shows_open_entries_and_what_toss_says_and_asks_no_pin(world):
    pid = world.protection()
    oid = world.order(token="t2")
    world.toss.open = [world.info()]
    world.link.put("orders", "paper-99", state="sending", client_order_id="c")
    control.release_stop()
    before = world.files()
    r = run("link-list", text="")
    assert r.exit_code == 0, r.output
    lines = {line.split()[0]: line for line in r.output.splitlines()}
    assert re.search(r"unknown .*005930 매수 10주 .*30분 지남 .*있음\(toss-1\)", lines[oid])
    assert re.search(r"unknown .*005930 보호 매도 10주 .*없음", lines[pid])
    assert "장부에 없음" in lines["paper-99"] and "조회 실패" in lines["paper-99"]
    assert world.files() == before


def test_the_list_survives_a_failing_toss_and_an_empty_file(world):
    assert "정리할 항목이 없습니다" in run("link-list", text="").output
    world.order()
    world.toss.error = TossApiError(500, "x", "secret-token-abc")
    r = run("link-list", text="")
    assert r.exit_code == 0 and "조회 실패" in r.output and "secret-token-abc" not in r.output


def test_a_damaged_link_file_is_reported(world):
    world.link.path.parent.mkdir(parents=True, exist_ok=True)
    world.link.path.write_text("{oops")
    r = run("link-list", text="")
    assert r.exit_code == 1 and "대응 파일" in r.output


def test_an_unusable_client_names_the_problem_not_the_value(monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("secret-token-abc")
    monkeypatch.setattr(cli.pipeline, "make_client_from_env", broken)
    with use_mode("live"):
        World(None).order()
    r = run("link-list", text="")
    assert r.exit_code == 0 and "RuntimeError" in r.output and "조회 실패" in r.output
    assert "secret-token-abc" not in r.output


# --- the ledger event --------------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    {"outcome": "maybe", "order_id": "paper-2"}, {"outcome": "void"},
    {"outcome": "void", "order_id": "paper-77"},
    {"outcome": "void", "order_id": "paper-2", "protection_id": "oco-1"}])
def test_the_ledger_refuses_a_malformed_manual_event(world, bad):
    world.order()
    with pytest.raises(LedgerError):
        world.ledger.append({"type": "manual_resolved", **bad})
