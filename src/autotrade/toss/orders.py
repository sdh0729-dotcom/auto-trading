"""Order writes to the Toss Open API: place and cancel orders, place and cancel conditional
orders (OCO protective sells), and read them back. The only module that sends anything but a
GET; `toss/client.py` stays read-only.

Rules this module keeps (research/2026-11-19-prior-art.md, docs/superpowers/specs/
2026-12-21-real-orders-design.md):
- Every order carries a `clientOrderId` (required here, the server's idempotency key for 10
  minutes) and is sent ONCE. A refused request (a 4xx answer) raises `TossApiError`; a request
  whose fate is unknown (timeout, connection error, 5xx) raises `OrderUnconfirmed`, and the
  caller must look the order up (`list_open_orders` / `get_order`) before anything else. Nothing
  is retried automatically, 429 included. The one exception is a 401 on a fresh token request:
  the request was rejected unauthenticated, so it was not processed and is sent again once.
- Whole won and whole shares only; `confirmHighValueOrder` is never sent, so an order of
  100 million won or more is refused by Toss itself.
- No call here reads or decides anything about money limits: that is the caller's.
Tests never reach the network (respx)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Literal

import httpx

from autotrade.toss.auth import BASE, parse_error
from autotrade.toss.client import TossClient

CLIENT_ORDER_ID_RE = re.compile(r"[A-Za-z0-9_\-]{1,36}")
SYMBOL_RE = re.compile(r"[A-Za-z0-9]{6}")
US_SYMBOL_RE = re.compile(r"[A-Z][A-Z0-9.\-]{0,9}")
MAX_EXPIRE_DAYS = 365

Side = Literal["BUY", "SELL"]
OrderType = Literal["LIMIT", "MARKET"]


class OrderUnconfirmed(Exception):
    """The request may or may not have been accepted (no answer, or a server error). Do NOT send
    it again: look the order up first. `client_order_id` is what the request carried."""

    def __init__(self, client_order_id: str | None, reason: str):
        self.client_order_id = client_order_id
        super().__init__(f"주문 접수 여부를 알 수 없습니다({reason}): 다시 보내지 말고 주문 목록에서 확인하십시오")


@dataclass(frozen=True)
class Placed:
    order_id: str
    client_order_id: str | None


@dataclass(frozen=True)
class OrderInfo:
    order_id: str
    symbol: str
    side: str
    order_type: str
    status: str
    price: int | None
    quantity: int
    filled_quantity: int
    average_price: Decimal | None        # a weighted average: may carry a fraction
    filled_amount: int | None            # whole won, the total of quantity x price
    commission: int | None
    tax: int | None
    ordered_at: str

    @property
    def is_open(self) -> bool:
        return self.status in ("PENDING", "PARTIAL_FILLED", "PENDING_CANCEL", "PENDING_REPLACE")

    @property
    def is_filled(self) -> bool:
        return self.status == "FILLED"


@dataclass(frozen=True)
class ConditionalInfo:
    conditional_id: str
    type: str
    status: str
    symbol: str
    quantity: int | Decimal
    legs: tuple[dict, ...]            # {"status", "side", "trigger", "price", "order_id"}
    expire_date: str | None


def _whole(value, name: str) -> int:
    """A decimal string from Toss as a whole number (a fraction is an error, never rounded)."""
    if value is None:
        raise ValueError(f"{name} is missing")
    text = str(value)
    if not re.fullmatch(r"\d+(\.0+)?", text):
        raise ValueError(f"{name} is not a whole number: {text!r}")
    return int(text.split(".")[0])


def _decimal_or_none(value, name: str) -> Decimal | None:
    if value in (None, ""):
        return None
    try:
        d = Decimal(str(value))
    except InvalidOperation:
        raise ValueError(f"{name} is not a number: {value!r}") from None
    if not d.is_finite() or d < 0:
        raise ValueError(f"{name} is not usable: {value!r}")
    return d


def _num_or_none(value, name: str) -> int | Decimal | None:
    """A price or quantity from Toss: an int when whole (KRW), else a Decimal (US dollars)."""
    d = _decimal_or_none(value, name)
    if d is None:
        return None
    return int(d) if d == d.to_integral_value() else d


def _whole_or_none(value, name: str) -> int | None:
    return None if value in (None, "") else _whole(value, name)


def _int_arg(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive whole number")
    return value


def _check_common(client_order_id: str, symbol: str) -> None:
    if not isinstance(client_order_id, str) or not CLIENT_ORDER_ID_RE.fullmatch(client_order_id):
        raise ValueError("client_order_id is required: 1-36 of letters, digits, '-' and '_'")
    if not isinstance(symbol, str) or not SYMBOL_RE.fullmatch(symbol):
        raise ValueError("symbol must be a 6-character KRX code")


class TossOrderClient:
    def __init__(self, client: TossClient):
        if client.account_seq is None:
            raise ValueError("orders need an account: set TOSS_ACCOUNT_SEQ")
        self._c = client

    # ------------------------------------------------------------ the one write path
    def _write(self, method: str, path: str, group: str, *, body: dict | None,
               client_order_id: str | None) -> dict:
        headers_for = lambda token: {"Authorization": f"Bearer {token}",
                                     **self._c._account_headers()}
        reauthed = False
        while True:
            self._c._limiter.acquire(group)
            token = self._c._auth.token()
            try:
                resp = self._c._http.request(method, f"{BASE}{path}", json=body,
                                             headers=headers_for(token))
            except httpx.HTTPError as e:                       # timeout, connection reset ...
                raise OrderUnconfirmed(client_order_id, type(e).__name__) from None
            if resp.status_code == 401 and not reauthed:
                reauthed = True
                self._c._auth.invalidate(token)
                continue
            if resp.status_code >= 500:
                raise OrderUnconfirmed(client_order_id, f"HTTP {resp.status_code}")
            if resp.status_code == 204 and method == "DELETE":      # documented: no body
                return {}
            if resp.status_code != 200:
                raise parse_error(resp)
            try:
                return resp.json()["result"]
            except (ValueError, KeyError):
                raise OrderUnconfirmed(client_order_id, "unreadable answer") from None

    # ------------------------------------------------------------ orders
    def place_order(self, *, client_order_id: str, symbol: str, side: Side,
                    order_type: OrderType, quantity: int, price: int | None = None) -> Placed:
        _check_common(client_order_id, symbol)
        if side not in ("BUY", "SELL") or order_type not in ("LIMIT", "MARKET"):
            raise ValueError("side is BUY or SELL, order_type is LIMIT or MARKET")
        _int_arg(quantity, "quantity")
        if order_type == "LIMIT":
            _int_arg(price, "price")
        elif price is not None:
            raise ValueError("a MARKET order has no price")
        body = {"clientOrderId": client_order_id, "symbol": symbol, "side": side,
                "orderType": order_type, "timeInForce": "DAY", "quantity": str(quantity)}
        if price is not None:
            body["price"] = str(price)
        res = self._write("POST", "/api/v1/orders", "ORDER", body=body,
                          client_order_id=client_order_id)
        return Placed(str(res["orderId"]), res.get("clientOrderId"))

    def cancel_order(self, order_id: str) -> str:
        """Cancel; the answer is the new order id the cancel was given."""
        self._check_id(order_id)
        res = self._write("POST", f"/api/v1/orders/{order_id}/cancel", "ORDER", body={},
                          client_order_id=None)
        return str(res["orderId"])

    @staticmethod
    def _check_id(value: str) -> None:
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_\-:.]{1,200}", value):
            raise ValueError("an order id is letters, digits and - _ : .")

    @staticmethod
    def _order(raw: dict) -> OrderInfo:
        ex = raw.get("execution") or {}
        filled = _whole(ex.get("filledQuantity") or "0", "filledQuantity")
        amount = _whole_or_none(ex.get("filledAmount"), "filledAmount")
        if filled and amount is None:
            raise ValueError("filledAmount is missing for a filled order")
        return OrderInfo(
            order_id=str(raw["orderId"]), symbol=raw["symbol"], side=raw["side"],
            order_type=raw["orderType"], status=raw["status"],
            price=_whole_or_none(raw.get("price"), "price"),
            quantity=_whole(raw["quantity"], "quantity"),
            filled_quantity=filled,
            average_price=_decimal_or_none(ex.get("averageFilledPrice"), "averageFilledPrice"),
            filled_amount=amount,
            commission=_whole_or_none(ex.get("commission"), "commission"),
            tax=_whole_or_none(ex.get("tax"), "tax"), ordered_at=raw["orderedAt"])

    def get_order(self, order_id: str) -> OrderInfo:
        self._check_id(order_id)
        return self._order(self._c._get(f"/api/v1/orders/{order_id}", "ORDER_HISTORY",
                                        headers=self._c._account_headers()))

    def list_open_orders(self, symbol: str | None = None) -> list[OrderInfo]:
        return self._list("OPEN", symbol)

    def list_closed_orders(self, symbol: str | None = None, *,
                           since: date | None = None) -> list[OrderInfo]:
        """Finished orders (filled, canceled, rejected): where a market order that filled at
        once is found when its answer never came. One page (Toss's default, 20 orders) unless
        `since` is given: then every order made on or after that KST day."""
        if since is None:
            return self._list("CLOSED", symbol)
        extra = {"from": since.isoformat(), "limit": 100}
        out: list[OrderInfo] = []
        for _ in range(20):
            res = self._page("CLOSED", symbol, extra)
            out += self._won_orders(res)
            if not res.get("hasNext"):
                return out
            if not res.get("nextCursor"):
                break                           # more to come, no way to ask: incomplete
            extra = {**extra, "cursor": res["nextCursor"]}
        raise RuntimeError("the list of finished orders is incomplete")

    def _list(self, status: str, symbol: str | None) -> list[OrderInfo]:
        return self._won_orders(self._page(status, symbol, {}))

    def _page(self, status: str, symbol: str | None, extra: dict) -> dict:
        params = {"status": status, **({"symbol": symbol} if symbol else {}), **extra}
        return self._c._get("/api/v1/orders", "ORDER_HISTORY", params,
                            headers=self._c._account_headers())

    def _won_orders(self, res: dict) -> list[OrderInfo]:
        return [self._order(o) for o in res["orders"]
                if o.get("currency", "KRW") == "KRW"]       # dollar orders are not this app's

    # ------------------------------------------------------------ conditional orders
    def place_protection(self, *, client_order_id: str, symbol: str, quantity: int,
                         take_trigger: int, take_price: int, stop_trigger: int,
                         stop_price: int, expire_date: date, today: date) -> Placed:
        """An OCO sell: when the price reaches `take_trigger` a limit sell at `take_price`, or
        falls to `stop_trigger` a limit sell at `stop_price`; the other leg is cancelled at once.
        The first leg is the take-profit (its trigger above the price), the second the stop."""
        _check_common(client_order_id, symbol)
        _int_arg(quantity, "quantity")
        for name, value in (("take_trigger", take_trigger), ("take_price", take_price),
                            ("stop_trigger", stop_trigger), ("stop_price", stop_price)):
            _int_arg(value, name)
        if not take_trigger > stop_trigger:
            raise ValueError("the take-profit trigger must be above the stop trigger")
        if stop_price > stop_trigger:
            raise ValueError("the stop's sell price must not be above its trigger")
        if take_price > take_trigger * 2 or take_price < stop_trigger:
            raise ValueError("the take-profit's sell price is out of range")
        if not today <= expire_date <= today + timedelta(days=MAX_EXPIRE_DAYS):
            raise ValueError("expire_date must be within a year from today")
        body = {"clientOrderId": client_order_id, "symbol": symbol, "type": "OCO",
                "quantity": str(quantity), "orderType": "LIMIT",
                "expireDate": expire_date.isoformat(),
                "first": {"orderSide": "SELL", "triggerPrice": str(take_trigger),
                          "orderPrice": str(take_price)},
                "second": {"orderSide": "SELL", "triggerPrice": str(stop_trigger),
                           "orderPrice": str(stop_price)}}
        res = self._write("POST", "/api/v1/conditional-orders", "CONDITIONAL_ORDER", body=body,
                          client_order_id=client_order_id)
        return Placed(str(res["conditionalOrderId"]), res.get("clientOrderId"))

    def place_us_protection(self, *, client_order_id: str, symbol: str, quantity: int,
                            take_trigger: Decimal, take_price: Decimal,
                            stop_trigger: Decimal, stop_price: Decimal,
                            expire_date: date, today: date) -> Placed:
        """The same OCO sell for a US ticker: whole shares, dollar prices in whole cents."""
        if not isinstance(client_order_id, str) or not CLIENT_ORDER_ID_RE.fullmatch(client_order_id):
            raise ValueError("client_order_id is required: 1-36 of letters, digits, '-' and '_'")
        if not isinstance(symbol, str) or not US_SYMBOL_RE.fullmatch(symbol):
            raise ValueError("symbol must be a US ticker")
        _int_arg(quantity, "quantity")
        for name, value in (("take_trigger", take_trigger), ("take_price", take_price),
                            ("stop_trigger", stop_trigger), ("stop_price", stop_price)):
            if (not isinstance(value, Decimal) or not value.is_finite() or value <= 0
                    or value != value.quantize(Decimal("0.01"))):
                raise ValueError(f"{name} must be a positive dollar price in whole cents")
        if not take_trigger > stop_trigger:
            raise ValueError("the take-profit trigger must be above the stop trigger")
        if stop_price > stop_trigger:
            raise ValueError("the stop's sell price must not be above its trigger")
        if take_price > take_trigger * 2 or take_price < stop_trigger:
            raise ValueError("the take-profit's sell price is out of range")
        if not today <= expire_date <= today + timedelta(days=MAX_EXPIRE_DAYS):
            raise ValueError("expire_date must be within a year from today")
        body = {"clientOrderId": client_order_id, "symbol": symbol, "type": "OCO",
                "quantity": str(quantity), "orderType": "LIMIT",
                "expireDate": expire_date.isoformat(),
                "first": {"orderSide": "SELL", "triggerPrice": f"{take_trigger:.2f}",
                          "orderPrice": f"{take_price:.2f}"},
                "second": {"orderSide": "SELL", "triggerPrice": f"{stop_trigger:.2f}",
                           "orderPrice": f"{stop_price:.2f}"}}
        res = self._write("POST", "/api/v1/conditional-orders", "CONDITIONAL_ORDER", body=body,
                          client_order_id=client_order_id)
        return Placed(str(res["conditionalOrderId"]), res.get("clientOrderId"))

    def cancel_protection(self, conditional_id: str) -> None:
        self._check_id(conditional_id)
        self._write("DELETE", f"/api/v1/conditional-orders/{conditional_id}",
                    "CONDITIONAL_ORDER", body=None, client_order_id=None)

    @staticmethod
    def _conditional(raw: dict) -> ConditionalInfo:
        legs = tuple({"status": leg["status"], "side": leg["orderSide"],
                      "trigger": _num_or_none(leg.get("triggerPrice"), "triggerPrice"),
                      "price": _num_or_none(leg.get("orderPrice"), "orderPrice"),
                      "order_id": leg.get("triggeredOrderId")}
                     for leg in (raw.get("first"), raw.get("second")) if leg)
        return ConditionalInfo(
            conditional_id=str(raw["conditionalOrderId"]), type=raw["type"],
            status=raw["status"], symbol=raw["symbol"],
            quantity=_num_or_none(raw["quantity"], "quantity"), legs=legs,
            expire_date=raw.get("expireDate"))

    def get_protection(self, conditional_id: str) -> ConditionalInfo:
        self._check_id(conditional_id)
        return self._conditional(self._c._get(
            f"/api/v1/conditional-orders/{conditional_id}", "CONDITIONAL_ORDER_HISTORY",
            headers=self._c._account_headers()))

    def list_open_protections(self, symbol: str | None = None) -> list[ConditionalInfo]:
        """Open conditional orders of every channel (also those made in the Toss app)."""
        params = {"status": "OPEN", "limit": 100, **({"symbol": symbol} if symbol else {})}
        out: list[ConditionalInfo] = []
        for _ in range(20):
            res = self._c._get("/api/v1/conditional-orders", "CONDITIONAL_ORDER_HISTORY",
                               params, headers=self._c._account_headers())
            out += [self._conditional(o) for o in res["conditionalOrders"]]
            if not res.get("hasNext") or not res.get("nextCursor"):
                return out
            params = {**params, "cursor": res["nextCursor"]}
        raise RuntimeError("too many conditional orders to list")
