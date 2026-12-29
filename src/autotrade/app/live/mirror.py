"""The real account follows the AI paper accounts' fills.

It only reads an AI account's paper ledger (`data/bot/accounts/<name>/ledger.jsonl`) and asks the
live engine, through `request_buy` / `request_sell`, for the same buys and sells. Nothing here
sends an order by itself or touches an AI account. Every account is off until the user raises it;
a missing or broken settings file means everything is off."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

MIRRORED = ("ai1", "ai4", "ai5")           # rule-based accounts only: Claude never reaches orders


@dataclass(frozen=True)
class Fill:
    account: str
    seq: int
    order_id: str
    symbol: str
    side: str                               # "BUY" or "SELL"
    qty: int
    price: int
    at: str


def _rows(path: Path):
    """The readable rows of an AI ledger; the first half-written or broken line ends the read."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            return
        if isinstance(row, dict):
            yield row


def read_fills(path: Path, after_seq: int = 0, account: str = "") -> list[Fill]:
    """The fills after `after_seq`, oldest first, each joined with its order's symbol and side."""
    orders: dict[str, tuple[str, str]] = {}
    out: list[Fill] = []
    for row in _rows(path):
        kind = row.get("type")
        if kind == "order_created":
            orders[row["order_id"]] = (str(row["symbol"]), str(row["side"]))
        elif kind == "order_fill" and row.get("order_id") in orders:
            seq = int(row["seq"])
            if seq <= after_seq:
                continue
            symbol, side = orders[row["order_id"]]
            out.append(Fill(account, seq, row["order_id"], symbol, side, int(row["quantity"]),
                            int(row["price"]), str(row.get("at", ""))))
    return out


def last_seq(path: Path) -> int:
    """The `seq` of the last readable row, 0 for a missing or empty ledger."""
    seq = 0
    for row in _rows(path):
        seq = max(seq, int(row.get("seq", 0)))
    return seq


def buy_amount(total: int, cash: int, per_order: int) -> int:
    """What one name may cost: a tenth of the account, never above the per-order cap or the cash."""
    return min(total // 10, per_order, cash)


def buy_quantity(cost: Callable[[int, int], int], price: int, amount: int, cash: int) -> int:
    """The most shares whose total cost (`cost(qty, price)`, commission included) stays within
    `amount`. When not even one share fits `amount` but the cash covers one, one share."""
    qty = amount // price if price > 0 else 0
    while qty and cost(qty, price) > amount:
        qty -= 1
    if qty == 0 and price > 0 and cost(1, price) <= cash:
        return 1
    return qty
