"""One look at Toss, written into the ledger: `LiveSyncer.sync_once()`.

It reads what Toss says about every order and protection the ledger holds open, turns the
differences into ledger events with the pure rules of `sync.py`, binds orders Toss placed on its
own (a triggered protection) to their ledger orders, and looks up orders whose outcome was
unknown. It never sends an order. Anything that does not add up writes nothing, records an
`engine_error` incident and sets `problem`, which keeps new buys shut until a person looks."""
from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Callable

from autotrade.app.live.link import LinkFile
from autotrade.toss.auth import TossApiError
from autotrade.app.live.sync import SyncProblem, order_events, protection_events
from autotrade.app.paper.ledger import Ledger, LedgerError

MIRROR_TOKEN = "auto-mirror-"        # orders of `app.live.mirror`
FRESH = timedelta(seconds=60)
UNKNOWN_WAIT = timedelta(minutes=10)
RECONCILE_EVERY = timedelta(minutes=5)       # holdings are compared this often
REPEAT_INCIDENT = timedelta(hours=1)        # the same standing problem is written once an hour
SENDING_WAIT = timedelta(minutes=2)         # a request still on its way is left alone


def _when(value) -> datetime | None:
    """Toss's order time (ISO text, maybe ending in Z) as a time with a zone."""
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


class LiveSyncer:
    def __init__(self, ledger: Ledger, orders, link: LinkFile, clock: Callable[[], datetime],
                 holdings: Callable[[], dict] | None = None):
        self.ledger, self.orders, self.link, self.clock = ledger, orders, link, clock
        self.holdings = holdings
        self._reconciled: datetime | None = None
        self._noted: dict[str, datetime] = {}
        self.last_ok: datetime | None = None
        self.problem: str | None = None

    def fresh(self) -> bool:
        """New orders are accepted only while the last full look succeeded within 60 s."""
        return (self.last_ok is not None and self.problem is None
                and self.clock() - self.last_ok <= FRESH)

    def _write_once(self, kind: str, detail: str) -> None:
        """An incident line, but the same one only once per REPEAT_INCIDENT: a standing problem
        seen every 10 seconds must not fill the ledger."""
        now = self.clock()
        key = f"{kind}:{detail[:300]}"
        last = self._noted.get(key)
        if last is not None and now - last < REPEAT_INCIDENT:
            return
        self._noted[key] = now
        self.ledger.append({"type": "incident", "kind": kind, "detail": detail[:300], "at": now})
        from autotrade import notify
        notify.alert(f"live:{kind}", f"실전 사고({kind}): {detail[:100]}")

    def _incident(self, detail: str) -> None:
        self.problem = detail
        self._write_once("engine_error", detail)

    def sync_once(self) -> None:
        now = self.clock()
        try:
            self._resolve_unknown(now)
            self._resolve_unknown_protections(now)
            self._orders(now)
            self._protections(now)
            self._reconcile(now)          # last: a fill still on its way would look like a gap
        except SyncProblem as e:
            self._incident(str(e))
            return
        self.problem = None                  # a clean look: an earlier problem is over
        self.last_ok = now

    # -- once a day (and at start): does Toss hold what the ledger says it bought?
    def _reconcile(self, now: datetime) -> None:
        if self.holdings is None or (self._reconciled is not None
                                     and now - self._reconciled < RECONCILE_EVERY):
            return
        held: dict[str, int] = {}
        for item in self.holdings().get("items", []):
            if item.get("marketCountry") == "KR":
                try:
                    held[item["symbol"]] = int(Decimal(str(item.get("quantity", "0"))))
                except (InvalidOperation, ValueError):
                    raise SyncProblem(f"{item.get('symbol')}: 토스 보유 수량을 읽을 수 없습니다")
        for sym, pos in self.ledger.state().positions.items():
            if held.get(sym, 0) < pos.qty:
                self._write_once("reconcile_mismatch",
                                 f"{sym}: 장부 {pos.qty}주, 토스 {held.get(sym, 0)}주")
                raise SyncProblem(f"{sym}: 장부 보유 {pos.qty}주가 토스 보유 {held.get(sym, 0)}주"
                                  "보다 많습니다. 토스 앱에서 확인해 주십시오")
        self._reconciled = now

    # -- shares bought in the Toss app: taken into the ledger only on the user's say-so
    def _toss_holdings(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        if self.holdings is None:
            return out
        for item in self.holdings().get("items", []):
            if item.get("marketCountry") != "KR":
                continue
            try:
                qty = int(Decimal(str(item.get("quantity", "0"))))
                avg = Decimal(str(item["averagePurchasePrice"]))
            except (InvalidOperation, ValueError, KeyError):
                continue                                # unreadable: never adopted
            if qty > 0 and avg > 0 and avg.is_finite():
                out[item["symbol"]] = {"symbol": item["symbol"], "name": item.get("name") or
                                       item["symbol"], "toss_quantity": qty, "avg_price": avg}
        return out

    def adoptable(self) -> list[dict]:
        """Toss holdings the ledger lacks (quantity = the missing part), without an open order
        of that symbol (a fill still on its way would be counted twice)."""
        state = self.ledger.state()
        busy = {o.symbol for o in state.open_orders()}
        out = []
        for sym, h in self._toss_holdings().items():
            have = state.positions[sym].qty if sym in state.positions else 0
            if h["toss_quantity"] > have and sym not in busy:
                out.append({**h, "quantity": h["toss_quantity"] - have})
        return out

    def adopt(self, symbol: str) -> None:
        item = next((h for h in self.adoptable() if h["symbol"] == symbol), None)
        if item is None:
            state = self.ledger.state()
            if any(o.symbol == symbol for o in state.open_orders()):
                raise ValueError("이 종목에 아직 끝나지 않은 주문이 있어 가져올 수 없습니다")
            raise ValueError("토스에 있고 장부에 없는 수량이 없습니다")
        self.ledger.append({"type": "position_adopted", "symbol": symbol,
                            "quantity": item["quantity"], "avg_price": str(item["avg_price"]),
                            "at": self.clock()})

    def _toss_quantities(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for item in self.holdings().get("items", []) if self.holdings else []:
            if item.get("marketCountry") != "KR":
                continue
            try:
                out[item["symbol"]] = int(Decimal(str(item.get("quantity", "0"))))
            except (InvalidOperation, ValueError, KeyError):
                out[item.get("symbol", "")] = None      # unreadable: never reduced
        return out

    def reducible(self) -> list[dict]:
        """Ledger positions holding more shares than Toss (sold in the Toss app); quantity =
        the surplus. Not offered while an order of that symbol is open."""
        state = self.ledger.state()
        busy = {o.symbol for o in state.open_orders()}
        toss = self._toss_quantities()
        out = []
        for sym, pos in state.positions.items():
            have = toss.get(sym, 0)
            if have is None or sym in busy or pos.qty <= have:
                continue
            out.append({"symbol": sym, "name": sym, "quantity": pos.qty - have})
        return out

    def reduce(self, symbol: str) -> None:
        item = next((r for r in self.reducible() if r["symbol"] == symbol), None)
        if item is None:
            if any(o.symbol == symbol for o in self.ledger.state().open_orders()):
                raise ValueError("이 종목에 아직 끝나지 않은 주문이 있어 반영할 수 없습니다")
            raise ValueError("장부가 토스보다 많은 수량이 없습니다")
        try:
            prot = self.ledger.state().active_protection(symbol)
            if prot is not None:           # the shares it watches are going: end it first
                entry = self.link.get("protections", prot.id)
                if entry and entry.get("toss_conditional_id"):
                    try:
                        self.orders.cancel_protection(entry["toss_conditional_id"])
                    except TossApiError as e:
                        if e.status != 404:
                            raise ValueError("토스의 보호 매도를 취소하지 못해 반영하지 않았습니다. "
                                             "토스 앱에서 확인해 주십시오") from None
                self.ledger.append({"type": "protection_canceled", "protection_id": prot.id,
                                    "reason": "장부 정리를 위해 닫았습니다", "at": self.clock()})
            self.ledger.append({"type": "position_reduced", "symbol": symbol,
                                "quantity": item["quantity"], "at": self.clock()})
        except LedgerError as e:
            raise ValueError(str(e)) from None

    # -- orders
    def _orders(self, now: datetime) -> None:
        for o in list(self.ledger.state().orders.values()):
            entry = self.link.get("orders", o.id)
            if not o.is_open or entry is None or entry["state"] != "accepted":
                continue
            events = order_events(o, self.orders.get_order(entry["toss_order_id"]), now)
            if events:
                self.ledger.append_many(events)

    def _resolve_unknown(self, now: datetime) -> None:
        """Orders whose answer never came ("unknown", or "sending" for over SENDING_WAIT: the
        app stopped mid-request) are looked for among Toss's open AND finished orders, since a
        market order may have filled at once."""
        state = self.ledger.state()
        waiting = list(self.link.find("orders", state="unknown"))
        for oid, entry in self.link.find("orders", state="sending"):
            if now - datetime.fromisoformat(entry["sent_at"]) > SENDING_WAIT:
                waiting.append((oid, entry))
        for oid, entry in waiting:
            o = state.orders[oid]
            sent = datetime.fromisoformat(entry["sent_at"])
            seen = (self.orders.list_open_orders(o.symbol)
                    + self.orders.list_closed_orders(o.symbol))
            hits = []
            for i in seen:
                at = _when(i.ordered_at)
                if ((i.side, i.quantity, i.price) == (o.side, o.quantity, o.price)
                        and at is not None and at.tzinfo is not None
                        and at >= sent - timedelta(seconds=5)):
                    hits.append(i)
            if len(hits) == 1:
                self.link.put("orders", oid, state="accepted", toss_order_id=hits[0].order_id)
            elif len(hits) > 1:
                raise SyncProblem(f"{oid}: 같은 조건의 주문이 {len(hits)}개라 어느 것인지 모릅니다")
            elif now - sent > UNKNOWN_WAIT:
                raise SyncProblem(f"{oid}: 보낸 지 10분이 지나도 토스 주문 목록에서 찾지 못했습니다. "
                                  "토스 앱에서 확인해 주십시오")

    def _resolve_unknown_protections(self, now: datetime) -> None:
        """A protection whose registration was never confirmed ("unknown", or "sending" for
        over SENDING_WAIT) is matched to an open Toss OCO of the same symbol and quantity. Not
        found after UNKNOWN_WAIT: Toss never had it, so the ledger closes it (the engine then
        sees an unprotected holding and registers a new one)."""
        state = self.ledger.state()
        bound = {e.get("toss_conditional_id") for _, e in self.link.find("protections",
                                                                          state="accepted")}
        waiting = list(self.link.find("protections", state="unknown"))
        for pid, entry in self.link.find("protections", state="sending"):
            if now - datetime.fromisoformat(entry["sent_at"]) > SENDING_WAIT:
                waiting.append((pid, entry))
        for pid, entry in waiting:
            p = state.protections.get(pid)
            if p is None or p.status != "WATCHING":
                continue
            hits = [c for c in self.orders.list_open_protections(p.symbol)
                    if c.type == "OCO" and c.conditional_id not in bound
                    and Decimal(str(c.quantity)) == Decimal(p.quantity)]
            sent = datetime.fromisoformat(entry["sent_at"])
            if len(hits) == 1:
                self.link.put("protections", pid, state="accepted",
                              toss_conditional_id=hits[0].conditional_id)
                bound.add(hits[0].conditional_id)
            elif len(hits) > 1:
                raise SyncProblem(f"{pid}: 같은 종목·수량의 열린 조건주문이 {len(hits)}개라 "
                                  "어느 것인지 모릅니다")
            elif now - sent > UNKNOWN_WAIT:
                self.ledger.append_many([
                    {"type": "protection_canceled", "protection_id": pid,
                     "reason": "접수를 확인하지 못했고 토스에서도 찾지 못해 닫았습니다", "at": now},
                    {"type": "incident", "kind": "engine_error",
                     "detail": f"{p.symbol} 보호 매도 접수를 확인하지 못해 장부에서 닫았습니다",
                     "at": now}])
                self.link.put("protections", pid, state="refused")

    # -- protections
    def _protections(self, now: datetime) -> None:
        for p in list(self.ledger.state().protections.values()):
            entry = self.link.get("protections", p.id)
            if p.status != "WATCHING" or entry is None or entry["state"] != "accepted":
                continue
            try:
                info = self.orders.get_protection(entry["toss_conditional_id"])
            except TossApiError as e:
                if e.status != 404:
                    raise
                # gone from Toss (cancelled in the Toss app): the ledger follows; the engine
                # then sees an unprotected holding and registers a new protection
                self.ledger.append_many([
                    {"type": "protection_canceled", "protection_id": p.id,
                     "reason": "토스에서 사라졌습니다(앱에서 취소했을 수 있음)", "at": now},
                    {"type": "incident", "kind": "engine_error",
                     "detail": f"{p.symbol} 보호 매도가 토스에서 사라졌습니다", "at": now}])
                continue
            events, trigger = protection_events(p, info, now)
            if not events:
                continue
            state = self.ledger.append_many(events)
            if trigger is not None:
                new = state.protections[p.id].order_id
                self.link.put("orders", new, state="accepted", toss_order_id=trigger[1],
                              client_order_id=state.orders[new].client_order_id)


# ------------------------------------------------------------------------------------------
from autotrade.app.live import settings as live_settings  # noqa: E402
from autotrade.app.paper import feed  # noqa: E402
from autotrade.app.paper.engine import LIMITS_KEEP_DAYS, Engine  # noqa: E402
from autotrade.app.paper.ledger import kst_day  # noqa: E402
from autotrade.app.paper.limits import Limits, limits_path, load_limits  # noqa: E402
from autotrade.app.paper.engine import Result  # noqa: E402

NO_LIVE_LIMITS = ("실전 매수 한도가 아직 설정되지 않아 매수를 막았습니다. 설정 화면에서 "
                  "한도를 정해야 실주문이 나갑니다")
NOT_ENABLED = "실전 매매가 꺼져 있어 매수를 받지 않습니다. 설정 화면에서 켜 주십시오(PIN 필요)"
FIRST_ORDER_ONE = ("첫 실전 주문은 1주만 낼 수 있습니다. 체결과 보호 매도 등록이 확인되면 "
                   "제한이 풀립니다")
AUTO_NEEDS_FIRST = "첫 실전 주문(직접 낸 1주)이 끝나기 전에는 자동 매수를 하지 않습니다"
STALE_SYNC = ("토스와의 마지막 확인이 60초를 넘었거나 맞지 않는 부분이 있어 주문을 받을 수 없습니다. "
              "잠시 뒤 다시 시도해 주십시오")


def load_live_limits() -> Limits:
    """The live app has NO default limits: until the user writes `limits.json` in the live
    folder every buy is refused (the paper defaults must never apply to real money)."""
    if not limits_path().exists():
        return Limits.invalid(NO_LIVE_LIMITS)
    return load_limits()


class LiveEngine(Engine):
    """The paper `Engine` with its bar-replay cycle replaced by one look at Toss. User requests
    (`request_buy`, `request_sell`, `cancel_order`, protection upkeep) run unchanged on the live
    broker. A buy needs a fresh, problem-free sync."""

    LABEL = "실전"

    def __init__(self, *args, syncer: LiveSyncer, **kw):
        kw.setdefault("limits_loader", load_live_limits)
        super().__init__(*args, **kw)
        self.syncer = syncer

    def _cycle(self) -> None:
        now = self.clock()
        self._guard("sync", self.syncer.sync_once)
        state = self._state()
        if state is None:
            return
        symbols = self._watched(state)
        for sym in symbols:
            self._guard(f"limits:{sym}", lambda s=sym: self._limits_today(s, now))
        if symbols:
            self._guard("prices", lambda: self._fetch_quotes(list(symbols)))
        self.file.prune_limits(kst_day(now) - timedelta(days=LIMITS_KEEP_DAYS))
        if self.syncer.problem:
            self._alerts["sync"] = f"토스와 장부가 맞지 않습니다: {self.syncer.problem}"
        elif not self.syncer.fresh():
            self._alerts["sync"] = "토스와의 마지막 확인이 60초를 넘었습니다(새 주문을 받지 않습니다)"
        else:
            self._alerts.pop("sync", None)
        self._watch_unprotected(self.ledger.state(), now)
        for sym in sorted(self.ledger.state().positions):
            self._guard(f"protect:{sym}", lambda s=sym: self._protect(s))
        self._watch_unprotected(self.ledger.state(), now)
        self._guard("first-order", self._first_order_check)
        self.file.step_done(now, in_session=self.session.phase(now) == "continuous")
        self._save()

    def _fetch_quotes(self, symbols: list[str]) -> None:
        """One request for every watched name; a failure is raised so the alert shows it."""
        got = feed.prices(self.client.get_prices(symbols), symbols)
        at = self.clock()
        for sym, price in got.items():
            self._quotes[sym] = (price, at)
            if self.session.phase(at) == "continuous":
                self._apply_price(sym, price, at, self.ledger.state())

    def _exit_rates(self, symbol):
        """Live: the saved ratios rule every holding (also shares adopted from the Toss app)."""
        return self.exit_rates()

    def _rates_changed(self, symbol, pos, protection) -> bool:
        """A protection made at other ratios (the user changed them) is remade at the new ones."""
        from autotrade.app.paper.market import protection_prices
        stop, take = self._exit_rates(symbol)
        try:
            want = protection_prices(pos.avg_price, self.broker.product(symbol), stop, take, None)
        except ValueError:
            return False                        # `_protect` reports a price it cannot set
        return (protection.first.trigger_price != want.take_trigger
                or protection.second.trigger_price != want.stop_trigger)

    def _bars_ready(self, symbol, now) -> bool:      # no bar replay in the live app
        return True

    def _apply_price(self, symbol, price, at, state) -> None:   # nothing simulates fills here
        return None

    def request_sell(self, symbol, qty, order_type, price, token) -> Result:
        # a person may always sell; a rule (token "auto-...") only while live trading is on
        if token.startswith("auto-") and not live_settings.load_state()["enabled"]:
            return Result(False, NOT_ENABLED, code="account-restricted")
        return super().request_sell(symbol, qty, order_type, price, token)

    def request_buy(self, symbol, qty, order_type, price, token, **kw) -> Result:
        state = live_settings.load_state()
        if not state["enabled"]:
            return Result(False, NOT_ENABLED, code="account-restricted")
        mirror = token.startswith(MIRROR_TOKEN)         # the AI mirror waits for no first order
        if token.startswith("auto-") and not mirror and not state["first_order_done"]:
            return Result(False, AUTO_NEEDS_FIRST, code="account-restricted")
        if not state["first_order_done"] and qty != 1 and not mirror:
            return Result(False, FIRST_ORDER_ONE, code="account-restricted")
        if not self.syncer.fresh():
            return Result(False, STALE_SYNC, code="invalid-request")
        refusal = self._short_of_cash(symbol, qty, order_type, price)
        if refusal:
            return Result(False, refusal, code="invalid-request")
        return super().request_buy(symbol, qty, order_type, price, token, **kw)

    def _short_of_cash(self, symbol, qty, order_type, price) -> str | None:
        """Why Toss would refuse for lack of money, decided here so no order and no token is
        spent: the real KRW buying power against the order's cost (a market order uses the
        last price we know). Unreadable buying power refuses too."""
        unit = price if order_type == "LIMIT" else (self._quotes.get(symbol) or (None,))[0]
        try:
            power = Decimal(str(self.client.get_buying_power("KRW")))
        except Exception as e:
            return f"주문가능금액을 확인할 수 없어 매수를 막았습니다({type(e).__name__})"
        if unit is not None and Decimal(unit) * qty > power:
            return (f"주문가능금액 {int(power):,}원이 주문 금액 {int(Decimal(unit) * qty):,}원보다 "
                    "적어 매수를 막았습니다")
        return None

    def _first_order_check(self) -> None:
        """The 1-share limit ends once a real buy filled and its protection is registered."""
        if live_settings.load_state()["first_order_done"]:
            return
        state = self.ledger.state()
        if any(p.status == "WATCHING" and state.positions.get(p.symbol) is not None
               for p in state.protections.values()):
            live_settings.mark_first_order_done()
