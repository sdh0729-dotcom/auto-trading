"""Buy limits for paper (and later live) trading, computed from the paper ledger.

Defaults are fixed in code; `data/app/limits.json` (on the Mac) may override any of them. An
invalid file does NOT fall back to the defaults: buys are blocked with the reason.

Amounts count costs: every buy amount is qty × price + commission rounded UP to the won (the
paper broker's rounding). Pending buys count at their remaining quantity × limit price
(MARKET: current quote + slippage ticks). Partial fills
count at their actual cost (fills) plus the remainder as pending. Limits are inclusive: an
amount equal to the limit is allowed, one won more is refused.

Daily loss = today's (KST) realized net P/L + the unrealized net P/L of open positions
(quote − slippage, less commission and sell tax, minus the cost basis). At −limit or worse,
new buys are blocked.

Anything that cannot be evaluated refuses the buy: an unreadable ledger, an active or
unreadable stop flag, an invalid limits file, a missing or invalid quote for a held symbol
(or a pending MARKET buy), a position that is not protected, invalid inputs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Callable, Mapping

from autotrade.app.paper import control
from autotrade.app.paper.ledger import KST, State
from autotrade.app.paper.market import tick_size
from autotrade.app.paper.types import check_symbol
from autotrade.config import MarketConfig
from autotrade.data.store import data_root

LIMIT_KEYS = ("total_invested", "per_order", "daily_buys", "max_positions", "daily_loss")

STATUS_LABELS = {
    "unprotected": "보호 없음",
    "partially_protected": "일부만 보호됨",
    "out_of_range": "보호 없음(가격이 범위 밖)",
    "stop_unfilled": "손절 주문 미체결",
    "protection_failed": "보호 등록 실패",
    "exiting": "보호 매도 진행 중",
}


@dataclass(frozen=True)
class Limits:
    total_invested: int = 100_000
    per_order: int = 50_000
    daily_buys: int = 100_000
    max_positions: int = 2
    daily_loss: int = 3_000
    error: str | None = None    # set when limits.json is invalid: every buy is refused

    @classmethod
    def invalid(cls, reason: str) -> "Limits":
        return cls(error=reason)


def limits_path() -> Path:
    return data_root() / "app" / "limits.json"


def _reject_number(text: str):
    raise ValueError(f"not a whole number: {text}")


def load_limits(path: Path | None = None) -> Limits:
    try:
        p = path or limits_path()
        try:
            text = p.read_text(encoding="utf-8")
        except FileNotFoundError:
            return Limits()
        raw = json.loads(text, parse_float=_reject_number, parse_constant=_reject_number)
    except (OSError, ValueError, RuntimeError) as e:
        return Limits.invalid(f"한도 파일(limits.json)을 읽을 수 없어 매수를 막았습니다: {e}")
    if not isinstance(raw, dict):
        return Limits.invalid("한도 파일(limits.json)은 항목:값 형식이어야 합니다")
    unknown = sorted(set(raw) - set(LIMIT_KEYS))
    if unknown:
        return Limits.invalid(f"한도 파일(limits.json)에 모르는 항목이 있습니다: {', '.join(unknown)}")
    for k, v in raw.items():
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            return Limits.invalid(f"한도 파일(limits.json)의 {k} 값은 0보다 큰 정수여야 합니다")
    return Limits(**raw)


@dataclass(frozen=True)
class CostRates:
    """Exact (Decimal) cost rates for limit arithmetic, from the market config."""
    commission: Decimal
    sell_tax: Mapping[str, Decimal]
    slippage_ticks: int
    sec_fee: Decimal = Decimal(0)
    product_of: Callable[[str], str] | None = field(default=None, compare=False)

    @classmethod
    def from_market(cls, mc: MarketConfig,
                    product_of: Callable[[str], str] | None = None) -> "CostRates":
        if mc.commission_rate is None:
            raise ValueError("commission_rate is not synced; run `lab sync` first")
        if mc.slippage_ticks is None:
            raise ValueError(f"market {mc.market} has no slippage_ticks")
        return cls(commission=Decimal(str(mc.commission_rate)),
                   sell_tax={k: Decimal(str(v)) for k, v in mc.sell_tax_rate.items()},
                   slippage_ticks=int(mc.slippage_ticks),
                   sec_fee=Decimal(str(mc.sec_fee_rate or 0)),
                   product_of=product_of)

    def product(self, symbol: str) -> str:
        p = self.product_of(symbol) if self.product_of else "stock"
        return p if p in self.sell_tax else "stock"

    def slippage(self, symbol: str, price: Decimal) -> Decimal:
        return Decimal(self.slippage_ticks * tick_size(price, self.product(symbol)))

    def buy_amount(self, symbol: str, qty: int, price: Decimal) -> Decimal:
        """qty × price + commission rounded UP to the won (as the paper broker fills)."""
        gross = qty * price
        return gross + _ceil(gross * self.commission)

    def sell_net(self, symbol: str, qty: int, quote: Decimal) -> Decimal:
        """Net proceeds at quote − slippage; commission and tax each rounded UP to the won."""
        gross = qty * (quote - self.slippage(symbol, quote))
        return (gross - _ceil(gross * self.commission)
                - _ceil(gross * (self.sell_tax[self.product(symbol)] + self.sec_fee)))


def _ceil(x: Decimal) -> Decimal:
    return x.to_integral_value(rounding=ROUND_CEILING)


def _won(x: Decimal) -> str:
    return f"{int(x.to_integral_value(rounding=ROUND_CEILING)):,}원"


def _price(value) -> Decimal | None:
    """A positive finite Decimal from Decimal/int (never float/bool), else None."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        return None
    d = Decimal(value)
    if not d.is_finite() or d <= 0:
        return None
    return d


def check_buy(state, symbol, qty, price, quotes, limits, now, *, costs: CostRates) -> list[str]:
    """Reasons (Korean) to refuse a buy of `qty` × `price`; empty list = allowed.

    `state` is the ledger State, or None / a LedgerError when the ledger cannot be read.
    `price` is the limit price, or current price + slippage for a market buy. `quotes` maps
    symbols to current prices (Decimal/int). `now` must carry a zone; days are KST days."""
    reasons: list[str] = []
    if control.stop_active():
        reasons.append("비상 정지가 켜져 있어 새 매수를 할 수 없습니다")
    if not isinstance(limits, Limits):
        reasons.append("매수 한도를 확인할 수 없어 매수를 막았습니다")
        limits = None
    elif limits.error:
        reasons.append(limits.error if any("가" <= c <= "힣" for c in limits.error)
                       else f"매수 한도 설정이 잘못되어 매수를 막았습니다: {limits.error}")
        limits = None
    if not isinstance(state, State):
        detail = f" ({state})" if isinstance(state, Exception) else ""
        reasons.append(f"모의 장부를 읽을 수 없어 매수를 막았습니다{detail}")
        state = None
    if not isinstance(costs, CostRates):
        reasons.append("수수료·세금 설정을 확인할 수 없어 매수를 막았습니다")
        costs = None
    try:
        check_symbol(symbol)
    except ValueError:
        reasons.append("종목 코드가 올바르지 않습니다")
        symbol = None
    if isinstance(qty, bool) or not isinstance(qty, int) or qty <= 0:
        reasons.append("수량은 1주 이상의 정수여야 합니다")
        qty = None
    price = _price(price)
    if price is None:
        reasons.append("매수 가격을 확인할 수 없습니다")
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        reasons.append("현재 시각을 확인할 수 없어 매수를 막았습니다")
        now = None
    if not isinstance(quotes, Mapping):
        reasons.append("현재가 목록을 확인할 수 없어 매수를 막았습니다")
        quotes = {}
    if None in (limits, state, costs, symbol, qty, price, now):
        return reasons

    today = now.astimezone(KST).date()

    # positions must all be protected
    for sym, pos in sorted(state.positions.items()):
        if pos.status != "protected":
            label = STATUS_LABELS.get(pos.status, pos.status)
            reasons.append(f"{sym} 보유분이 '{label}' 상태라 새 매수를 막았습니다")

    # quotes of held symbols (needed for the daily loss)
    held_quotes: dict[str, Decimal] = {}
    for sym in sorted(state.positions):
        q = _price(quotes.get(sym))
        if q is None:
            reasons.append(f"{sym}의 현재가가 없어 당일 손실을 계산할 수 없습니다")
        else:
            held_quotes[sym] = q
    loss_known = len(held_quotes) == len(state.positions)

    # pending buys
    pending = state.open_orders("BUY")
    pending_amount = Decimal(0)
    pending_known = True
    for o in pending:
        if o.order_type == "LIMIT":
            pending_amount += costs.buy_amount(o.symbol, o.remaining, Decimal(o.price))
            continue
        q = _price(quotes.get(o.symbol))
        if q is None:
            reasons.append(f"미체결 시장가 매수({o.symbol})의 현재가가 없어 한도를 계산할 수 없습니다")
            pending_known = False
        else:
            pending_amount += costs.buy_amount(o.symbol, o.remaining,
                                               q + costs.slippage(o.symbol, q))

    amount = costs.buy_amount(symbol, qty, price)
    if amount > limits.per_order:
        reasons.append(f"1회 매수 한도 {limits.per_order:,}원을 넘습니다(이번 주문 {_won(amount)})")

    if pending_known:
        invested = sum((p.cost for p in state.positions.values()), Decimal(0))
        total = invested + pending_amount + amount
        if total > limits.total_invested:
            reasons.append(f"총 투입 한도 {limits.total_invested:,}원을 넘습니다"
                           f"(보유·미체결·이번 주문 합계 {_won(total)})")
        daily = state.bought.get(today, Decimal(0)) + pending_amount + amount
        if daily > limits.daily_buys:
            reasons.append(f"1일 매수 한도 {limits.daily_buys:,}원을 넘습니다"
                           f"(오늘 체결·미체결·이번 주문 합계 {_won(daily)})")
        if pending_amount + amount > state.cash:
            reasons.append(f"모의 현금이 부족합니다(필요 {_won(pending_amount + amount)}, "
                           f"보유 {_won(state.cash)})")

    symbols = set(state.positions) | {o.symbol for o in pending} | {symbol}
    if len(symbols) > limits.max_positions:
        reasons.append(f"동시 보유는 {limits.max_positions}종목까지입니다"
                       f"(미체결 매수 포함)")

    if loss_known:
        unrealized = sum((costs.sell_net(sym, pos.qty, held_quotes[sym]) - pos.cost
                          for sym, pos in state.positions.items()), Decimal(0))
        pnl = state.realized.get(today, Decimal(0)) + unrealized
        if pnl <= -limits.daily_loss:
            reasons.append(f"오늘 손실이 {limits.daily_loss:,}원에 도달해 새 매수를 멈췄습니다"
                           f"(실현+평가 {_won(-pnl)} 손실)")
    return reasons
