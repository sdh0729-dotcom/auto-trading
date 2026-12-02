"""Order types for paper (and later live) trading. Field meanings mirror the Toss Open API
(`OrderCreateRequest`, `ConditionalOrderCreateRequest`, order statuses); names are snake_case.

KR only: whole shares and whole-won prices, so quantities and prices are `int` (never `bool`,
never `float`). Averages that can carry fractions are `Decimal`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Literal

Side = Literal["BUY", "SELL"]
OrderType = Literal["LIMIT", "MARKET"]
OrderStatus = Literal["PENDING", "PARTIAL_FILLED", "FILLED", "CANCELED", "REJECTED"]

SIDES = ("BUY", "SELL")
ORDER_TYPES = ("LIMIT", "MARKET")
ORDER_STATUSES = ("PENDING", "PARTIAL_FILLED", "FILLED", "CANCELED", "REJECTED")
OPEN_STATUSES = ("PENDING", "PARTIAL_FILLED")

_SYMBOL = re.compile(r"[0-9A-Z]{6}")
_CLIENT_ORDER_ID = re.compile(r"[A-Za-z0-9_-]{1,36}")


def check_symbol(symbol) -> str:
    if not isinstance(symbol, str) or not _SYMBOL.fullmatch(symbol):
        raise ValueError(f"symbol must be 6 characters of 0-9 or A-Z, got {symbol!r}")
    return symbol


def check_client_order_id(value) -> str:
    if not isinstance(value, str) or not _CLIENT_ORDER_ID.fullmatch(value):
        raise ValueError("client_order_id must be 1-36 characters of A-Z, a-z, 0-9, '-', '_'")
    return value


def check_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive whole number, got {value!r}")
    return value


@dataclass(frozen=True)
class OrderRequest:
    symbol: str
    side: Side
    order_type: OrderType
    quantity: int
    price: int | None = None
    time_in_force: Literal["DAY"] = "DAY"
    client_order_id: str | None = None

    def __post_init__(self):
        check_symbol(self.symbol)
        if self.side not in SIDES:
            raise ValueError(f"side must be BUY or SELL, got {self.side!r}")
        if self.order_type not in ORDER_TYPES:
            raise ValueError(f"order_type must be LIMIT or MARKET, got {self.order_type!r}")
        check_positive_int(self.quantity, "quantity")
        if self.order_type == "LIMIT":
            check_positive_int(self.price, "price")
        elif self.price is not None:
            raise ValueError("a MARKET order must not carry a price")
        if self.time_in_force != "DAY":
            raise ValueError(f"time_in_force must be DAY, got {self.time_in_force!r}")
        if self.client_order_id is not None:
            check_client_order_id(self.client_order_id)


@dataclass(frozen=True)
class Leg:
    """One OCO condition: when the price touches `trigger_price`, a LIMIT order at
    `order_price` is placed on `order_side`. Protective exits are always SELL."""
    order_side: Side
    trigger_price: int
    order_price: int

    def __post_init__(self):
        if self.order_side != "SELL":
            raise ValueError("protective legs must be SELL")
        check_positive_int(self.trigger_price, "trigger_price")
        check_positive_int(self.order_price, "order_price")


def check_leg_relations(first: Leg, second: Leg) -> None:
    """first = take-profit, second = stop: take trigger above stop trigger, take order price
    equal to its trigger, stop order price not above its trigger."""
    if first.trigger_price <= second.trigger_price:
        raise ValueError("take-profit trigger must be above the stop trigger")
    if first.order_price != first.trigger_price:
        raise ValueError("take-profit order price must equal its trigger")
    if second.order_price > second.trigger_price:
        raise ValueError("stop order price must not be above the stop trigger")


@dataclass(frozen=True)
class ConditionalRequest:
    """OCO protective exit: `first` = take-profit, `second` = stop. The price-range check
    (first.trigger > current > second.trigger) needs the current price: the broker does it."""
    symbol: str
    quantity: int
    client_order_id: str
    expire_date: date
    first: Leg
    second: Leg
    type: Literal["OCO"] = "OCO"
    order_type: Literal["LIMIT"] = "LIMIT"

    def __post_init__(self):
        check_symbol(self.symbol)
        check_positive_int(self.quantity, "quantity")
        check_client_order_id(self.client_order_id)
        if type(self.expire_date) is not date:
            raise ValueError("expire_date must be a date")
        if self.type != "OCO":
            raise ValueError("only OCO conditional orders are supported")
        if self.order_type != "LIMIT":
            raise ValueError("OCO orders are LIMIT only")
        if not isinstance(self.first, Leg) or not isinstance(self.second, Leg):
            raise ValueError("first and second must be Leg")
        check_leg_relations(self.first, self.second)


@dataclass(frozen=True)
class Order:
    """An order as the ledger knows it (Toss `Order` + `OrderExecution` meanings)."""
    id: str
    client_order_id: str
    symbol: str
    side: Side
    order_type: OrderType
    quantity: int
    price: int | None
    time_in_force: str
    status: OrderStatus
    created_at: datetime
    filled_quantity: int = 0
    filled_amount: Decimal = Decimal(0)      # sum of qty x price over fills
    commission: Decimal = Decimal(0)
    tax: Decimal = Decimal(0)
    reason: str | None = None                # cancel / reject reason

    @property
    def remaining(self) -> int:
        return self.quantity - self.filled_quantity

    @property
    def average_filled_price(self) -> Decimal | None:
        if not self.filled_quantity:
            return None
        return self.filled_amount / self.filled_quantity

    @property
    def is_open(self) -> bool:
        return self.status in OPEN_STATUSES
