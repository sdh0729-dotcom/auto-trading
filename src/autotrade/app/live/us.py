"""Stop / take-profit protection for US shares bought in the Toss app.

Toss is the source of truth here: the won ledger is not touched. The user approves one symbol at
a time (the PIN is checked by the web layer); this puts ONE OCO conditional sell on it (take-profit
first, then stop), whole shares, dollar prices in cents. A request whose answer is lost is never
sent again (`unknown`): it is looked up in Toss's open conditional orders first. A symbol that
already has an open conditional order (from the Toss app or from here) is never protected twice.

Known limit: Toss triggers US conditional orders in every tradable session, so a stop can fill in
a thin pre/after-market. The stop's limit sits 1% under its trigger to favour a fill."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import ROUND_DOWN, ROUND_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Callable

from autotrade.data.store import app_dir
from autotrade.toss.auth import TossApiError
from autotrade.toss.orders import OrderUnconfirmed

CENT = Decimal("0.01")
STOP_SLIP = Decimal("0.01")          # the stop's limit price: 1% under its trigger
MIN_PRICE = Decimal("1")             # under a dollar the tick is not 0.01: refused
EXPIRE_DAYS = 90
UNKNOWN_WAIT = timedelta(minutes=10)


@dataclass(frozen=True)
class UsPrices:
    take_trigger: Decimal
    take_price: Decimal
    stop_trigger: Decimal
    stop_price: Decimal


def us_prices(avg: Decimal, stop: Decimal, take: Decimal) -> UsPrices:
    """Take-profit trigger rounded DOWN and stop trigger UP to the cent (neither is ever looser
    than asked); the stop's limit is 1% under its trigger, rounded down."""
    if not (isinstance(avg, Decimal) and avg.is_finite()) or avg <= MIN_PRICE:
        raise ValueError("평균 단가가 1달러 이하라 호가 단위를 확신할 수 없어 보호를 걸지 않습니다")
    if not (0 < stop < 1) or take <= 0:
        raise ValueError("손절·익절 비율이 올바르지 않습니다")
    take_trigger = (avg * (1 + take)).quantize(CENT, ROUND_DOWN)
    stop_trigger = (avg * (1 - stop)).quantize(CENT, ROUND_UP)
    if not take_trigger > avg > stop_trigger:
        raise ValueError("익절·손절 가격이 평균 단가와 겹쳐 보호를 걸 수 없습니다")
    stop_price = (stop_trigger * (1 - STOP_SLIP)).quantize(CENT, ROUND_DOWN)
    return UsPrices(take_trigger, take_trigger, stop_trigger, stop_price)


def default_path() -> Path:
    return app_dir() / "paper" / "us-link.json"


class UsProtector:
    def __init__(self, *, orders, holdings: Callable[[], dict], prices: Callable[[list], list],
                 path: str | Path | None, clock: Callable[[], datetime],
                 stop_active: Callable[[], bool]):
        self.orders, self._holdings, self._prices = orders, holdings, prices
        self.path = Path(path) if path is not None else default_path()
        self.clock, self.stop_active = clock, stop_active
        self._lock = threading.RLock()

    # -- the small state file: symbol -> request state ---------------------------------
    def _read(self) -> dict:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            raise ValueError("해외 보호 기록 파일을 읽을 수 없어 새로 걸지 않습니다") from None
        if not isinstance(raw, dict):
            raise ValueError("해외 보호 기록 파일의 모양이 올바르지 않습니다")
        return raw

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".us-link-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    # -- reading Toss ---------------------------------------------------------------------
    def _us_holdings(self) -> dict[str, dict]:
        out = {}
        for item in self._holdings().get("items", []):
            if item.get("marketCountry") != "US":
                continue
            try:
                qty = Decimal(str(item.get("quantity")))
                avg = Decimal(str(item.get("averagePurchasePrice")))
            except InvalidOperation:
                continue
            if qty > 0 and avg.is_finite():
                out[item["symbol"]] = {"symbol": item["symbol"],
                                       "name": item.get("name") or item["symbol"],
                                       "qty": qty, "avg": avg}
        return out

    def _last(self, symbol: str) -> Decimal | None:
        for item in self._prices([symbol]):
            if item.get("symbol") == symbol:
                try:
                    price = Decimal(str(item.get("lastPrice")))
                except InvalidOperation:
                    return None
                return price if price.is_finite() and price > 0 else None
        return None

    def _open(self, symbol: str) -> list:
        return [o for o in self.orders.list_open_protections(symbol) if o.symbol == symbol]

    # -- what the screen shows --------------------------------------------------------
    def view(self, stop: Decimal, take: Decimal) -> list[dict]:
        link = self._read()
        rows = []
        for sym, h in self._us_holdings().items():
            row = {"symbol": sym, "name": h["name"], "quantity": str(h["qty"]),
                   "avg_price": str(h["avg"]), "last_price": None, "plan": None,
                   "problem": None, "protection": None, "request": link.get(sym, {}).get("state")}
            if h["qty"] != h["qty"].to_integral_value():
                row["problem"] = "소수점 수량이라 지정가 보호를 걸 수 없습니다"
            else:
                try:
                    p = us_prices(h["avg"], stop, take)
                    row["plan"] = {k: f"{v:.2f}" for k, v in vars(p).items()}
                except ValueError as e:
                    row["problem"] = str(e)
            last = self._last(sym)
            row["last_price"] = None if last is None else str(last)
            opened = self._open(sym)
            if opened:
                mine = link.get(sym, {}).get("conditional_id")
                o = opened[0]
                row["protection"] = {
                    "source": "app" if o.conditional_id == mine else "other",
                    "status": o.status, "quantity": str(o.quantity),
                    "take": None if not o.legs else str(o.legs[0]["trigger"]),
                    "stop": None if len(o.legs) < 2 else str(o.legs[1]["trigger"])}
            rows.append(row)
        return rows

    # -- protect / cancel ----------------------------------------------------------------
    def protect(self, symbol: str, stop: Decimal, take: Decimal) -> None:
        with self._lock:
            if self.stop_active():
                raise ValueError("비상 정지 중이라 보호를 걸지 않습니다")
            h = self._us_holdings().get(symbol)
            if h is None:
                raise ValueError("토스에 이 해외 종목 보유가 없습니다")
            if h["qty"] != h["qty"].to_integral_value():
                raise ValueError("소수점 수량이라 지정가 보호를 걸 수 없습니다")
            qty = int(h["qty"])
            plan = us_prices(h["avg"], stop, take)
            last = self._last(symbol)
            if last is None:
                raise ValueError("현재가를 읽지 못해 보호를 걸지 않습니다")
            if not plan.take_trigger > last > plan.stop_trigger:
                raise ValueError(f"현재가 {last}달러가 손절 {plan.stop_trigger}달러와 익절 "
                                 f"{plan.take_trigger}달러 사이에 있지 않아 걸 수 없습니다")
            link = self._read()
            prev = link.get(symbol, {})
            now = self.clock()
            if self._open(symbol):
                raise ValueError("이 종목에는 이미 열린 조건 주문이 있습니다")
            if prev.get("state") in ("sending", "unknown"):
                sent = datetime.fromisoformat(prev["sent_at"])
                if now - sent < UNKNOWN_WAIT:
                    raise ValueError("이전 요청의 접수 여부를 아직 확인하고 있습니다. 잠시 뒤 확인해 주십시오")
            n = int(prev.get("n", 0)) + 1
            cid = "us-" + hashlib.sha256(f"{symbol}:{qty}:{now.date()}:{n}".encode()).hexdigest()[:30]
            link[symbol] = {"state": "sending", "client_order_id": cid, "n": n,
                            "sent_at": now.isoformat(), "quantity": qty}
            self._write(link)
            try:
                placed = self.orders.place_us_protection(
                    client_order_id=cid, symbol=symbol, quantity=qty,
                    take_trigger=plan.take_trigger, take_price=plan.take_price,
                    stop_trigger=plan.stop_trigger, stop_price=plan.stop_price,
                    expire_date=now.date() + timedelta(days=EXPIRE_DAYS), today=now.date())
            except OrderUnconfirmed:
                link[symbol]["state"] = "unknown"
                self._write(link)
                raise ValueError("접수 여부를 확인하지 못했습니다. 다시 보내지 않았으니 토스 앱에서 "
                                 "조건 주문을 확인해 주십시오") from None
            except TossApiError as e:
                link[symbol]["state"] = "refused"
                self._write(link)
                raise ValueError(f"토스가 거절했습니다({e.code})") from None
            link[symbol].update(state="accepted", conditional_id=placed.order_id)
            self._write(link)

    def cancel(self, symbol: str) -> None:
        with self._lock:
            link = self._read()
            mine = link.get(symbol, {}).get("conditional_id")
            if mine is None or not any(o.conditional_id == mine for o in self._open(symbol)):
                raise ValueError("이 앱이 건 열린 보호 주문이 없습니다")
            self.orders.cancel_protection(mine)
            link[symbol]["state"] = "canceled"
            self._write(link)
