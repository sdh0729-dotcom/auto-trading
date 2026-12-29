"""The real account follows the AI paper accounts' fills.

It only reads an AI account's paper ledger (`data/bot/accounts/<name>/ledger.jsonl`) and asks the
live engine, through `request_buy` / `request_sell`, for the same buys and sells. Nothing here
sends an order by itself or touches an AI account. Every account is off until the user raises it;
a missing or broken settings file means everything is off."""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Callable

from autotrade.app.paper import control, feed
from autotrade.app.paper.auto import RETRY_AFTER, RecordLog
from autotrade.app.paper.ledger import client_order_id_for, kst_day
from autotrade.app.paper.limits import Limits
from autotrade.data.store import app_dir

MIRRORED = ("ai1", "ai4", "ai5")           # rule-based accounts only: Claude never reaches orders
PERMANENT = ("stock-restricted", "insufficient-buying-power")   # asking again will not help
log = logging.getLogger(__name__)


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


# ---- the settings file -------------------------------------------------------------------

MODES = ("off", "watch", "live")           # watch: records what it would do, sends nothing
UNREADABLE = "따라하기 설정 파일(mirror.json)을 읽을 수 없어 모두 꺼 두었습니다"


@dataclass(frozen=True)
class Settings:
    modes: dict
    cursors: dict = field(default_factory=dict)      # account -> last AI ledger seq handled
    owners: dict = field(default_factory=dict)       # symbol -> the AI accounts holding it
    qty: dict = field(default_factory=dict)          # symbol -> shares this feature bought

    @classmethod
    def off(cls) -> "Settings":
        return cls(modes={a: "off" for a in MIRRORED})


def default_path() -> Path:
    return app_dir() / "mirror.json"


def _parse(body) -> Settings:
    if not isinstance(body, dict):
        raise ValueError("body")
    modes = {a: body["modes"].get(a, "off") for a in MIRRORED}
    if any(m not in MODES for m in modes.values()):
        raise ValueError("mode")
    cursors = {a: int(v) for a, v in body.get("cursors", {}).items() if a in MIRRORED}
    owners = {str(s): tuple(a for a in accs if a in MIRRORED)
              for s, accs in body.get("owners", {}).items()}
    qty = {str(s): int(v) for s, v in body.get("qty", {}).items()}
    if any(v < 0 for v in cursors.values()) or any(v < 0 for v in qty.values()):
        raise ValueError("negative")
    return Settings(modes, cursors, owners, qty)


def load(path: Path | str) -> tuple[Settings, str | None]:
    """(settings, why the file cannot be used). A missing file is everything off, no reason;
    anything unusable is everything off with a reason."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return Settings.off(), None
    except OSError:
        return Settings.off(), UNREADABLE
    try:
        return _parse(json.loads(text)), None
    except Exception:
        return Settings.off(), UNREADABLE


def save(path: Path | str, settings: Settings) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    body = {"modes": settings.modes, "cursors": settings.cursors,
            "owners": {s: list(a) for s, a in settings.owners.items()}, "qty": settings.qty}
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")  # 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(body, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def set_mode(settings: Settings, account: str, mode: str, tail: int) -> Settings:
    """The account in `mode`. Raising it (off -> watch -> live) starts it at the end of the AI
    ledger (`tail`): only what the AI does from now on is followed."""
    if account not in MIRRORED:
        raise ValueError(f"{account}는 따라 할 수 없는 계좌입니다")
    if mode not in MODES:
        raise ValueError(f"모르는 모드입니다: {mode}")
    cursors = dict(settings.cursors)
    if MODES.index(mode) > MODES.index(settings.modes.get(account, "off")):
        cursors[account] = tail
    return replace(settings, modes={**settings.modes, account: mode}, cursors=cursors)


# ---- the mirror ---------------------------------------------------------------------------

def default_orders_path() -> Path:
    return app_dir() / "auto-orders.txt"


def auto_orders(path: Path | str | None = None) -> set[str]:
    """The client order ids of every order the mirror sent (the same file the auto buys use, so
    the live-readiness count can leave them out)."""
    try:
        text = Path(path or default_orders_path()).read_text(encoding="utf-8")
    except FileNotFoundError:
        return set()
    return {line.strip() for line in text.splitlines() if line.strip()}


def derived_limits(total: int) -> Limits:
    """The limits a mirrored buy is checked against: nothing is set by hand, they follow the
    account (spec 2026-12-29, section 5)."""
    return Limits(total_invested=total, per_order=total // 10, daily_buys=total,
                  max_positions=10, daily_loss=total // 5)


def _ai_ledger(account: str) -> Path:
    from autotrade.bot import account as bot_account
    return bot_account.root(account) / "ledger.jsonl"


class AiMirror:
    """Follows `MIRRORED` AI paper accounts: what one buys, the real account buys; when every AI
    that held a name has sold it, the real account sells it. Only `request_buy` and
    `request_sell` are called, so the engine's own checks (live switch, fresh sync, warnings,
    emergency stop file, duplicate tokens) apply to every order."""

    def __init__(self, engine, *, path: Path | str | None = None,
                 log_path: Path | str | None = None, orders_path: Path | str | None = None,
                 ai_ledger_path: Callable[[str], Path] = _ai_ledger,
                 snapshot: Callable[[], object] | None = None):
        self.engine = engine
        self.path = Path(path) if path is not None else default_path()
        self.orders_path = (Path(orders_path) if orders_path is not None
                            else default_orders_path())
        self._log = RecordLog(log_path if log_path is not None
                              else app_dir() / "mirror-log.jsonl")
        self._ai_path = ai_ledger_path
        self._snapshot = snapshot or self._read_snapshot
        self._lock = threading.RLock()
        self._retry: dict[str, datetime] = {}
        self._failed: set[str] = set()

    def _read_snapshot(self):
        from autotrade.app import account
        return account.fetch_snapshot(self.engine.client, kst_day(self.engine.clock()))

    def settings(self) -> tuple[Settings, str | None]:
        return load(self.path)

    def records(self, n: int) -> list[dict]:
        return self._log.latest(n)

    def _record(self, symbol: str, text: str, rule: str = "mirror") -> None:
        self._log.add(self.engine.clock(), symbol, rule, text)

    # ------------------------------------------------------------ switching
    def apply(self, account: str, mode: str) -> None:
        """Set one account's mode; raising it starts it at the end of the AI ledger."""
        with self._lock:
            current, _ = load(self.path)
            save(self.path, set_mode(current, account, mode, last_seq(self._ai_path(account))))

    # ------------------------------------------------------------ the loop
    def step(self) -> None:
        with self._lock:
            try:
                self._step()
            except Exception as e:
                self._error(e)

    def _error(self, e: Exception) -> None:
        sig = f"{type(e).__name__}: {e}"[:200]
        log.warning("ai mirror failed: %s", type(e).__name__)
        if sig in self._failed:
            return
        self._failed.add(sig)
        try:
            self.engine.ledger.append({"type": "incident", "kind": "engine_error",
                                       "detail": f"AI 따라하기: {sig}"})
        except Exception as again:
            log.warning("ai mirror could not record an incident: %s", type(again).__name__)

    def _step(self) -> None:
        settings, error = load(self.path)
        if error or not self.engine.running:
            return
        for account in MIRRORED:
            mode = settings.modes.get(account, "off")
            if mode == "off":
                continue
            for fill in read_fills(self._ai_path(account), settings.cursors.get(account, 0),
                                   account):
                handled, settings = (self._watch(settings, fill) if mode == "watch"
                                     else self._follow(settings, fill))
                if not handled:
                    break
                settings = replace(settings, cursors={**settings.cursors, account: fill.seq})
                save(self.path, settings)

    def _write_down(self, client_order_id: str) -> None:
        if client_order_id in auto_orders(self.orders_path):
            return
        self.orders_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.orders_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, (client_order_id + "\n").encode("ascii"))
            os.fsync(fd)
        finally:
            os.close(fd)

    # ------------------------------------------------------------ one fill
    def _watch(self, settings: Settings, fill: Fill) -> tuple[bool, Settings]:
        verb = "샀" if fill.side == "BUY" else "팔았"
        self._record(fill.symbol, f"지켜보기: {fill.account}가 {fill.symbol}을 {verb}습니다 "
                     f"({fill.qty}주, {fill.price:,}원). 실제 주문은 내지 않습니다")
        return True, settings

    def _follow(self, settings: Settings, fill: Fill) -> tuple[bool, Settings]:
        if fill.side == "BUY":
            return self._follow_buy(settings, fill)
        return self._follow_sell(settings, fill)

    def _expired(self, fill: Fill) -> bool:
        """A buy is worth following only on the day the AI made it."""
        try:
            return kst_day(datetime.fromisoformat(fill.at)) != kst_day(self.engine.clock())
        except ValueError:
            return False

    def _follow_buy(self, settings: Settings, fill: Fill) -> tuple[bool, Settings]:
        symbol, now = fill.symbol, self.engine.clock()
        token = f"auto-mirror-buy-{fill.account}-{fill.order_id}"
        client_order_id = client_order_id_for(token)
        state = self.engine.ledger.state()
        if client_order_id in state.used_tokens:           # sent before (a crash lost the book)
            order = state.orders.get(state.used_tokens[client_order_id])
            sent = int(getattr(order, "quantity", 0) or 0)
            return True, self._bought(settings, fill, sent)
        if symbol in settings.owners and settings.owners[symbol]:
            owners = tuple(dict.fromkeys((*settings.owners[symbol], fill.account)))
            self._record(symbol, f"{fill.account}도 샀지만 이미 따라 산 종목이라 다시 사지 않습니다")
            return True, replace(settings, owners={**settings.owners, symbol: owners})
        if self._expired(fill):
            self._record(symbol, f"{fill.account}가 산 {symbol}을 그날 따라 사지 못했습니다")
            return True, settings
        if control.stop_active():
            self._record(symbol, "비상 정지 중이라 따라 사지 않았습니다")
            return True, settings
        if now < self._retry.get(token, now) or self.engine.session.phase(now) != "continuous":
            return False, settings
        try:
            snap = self._snapshot()
            total, cash = snap.total_krw, snap.cash_krw
        except Exception as e:                              # a network hiccup: tried again
            log.warning("ai mirror could not read the account: %s", type(e).__name__)
            total = cash = None
        if total is None or cash is None:
            self._record(symbol, "계좌 총자산·현금을 읽지 못해 아직 사지 못했습니다")
            self._retry[token] = now + RETRY_AFTER
            return False, settings
        total, cash = int(total), int(cash)
        try:
            price = feed.prices(self.engine.client.get_prices([symbol]), [symbol])[symbol]
        except Exception as e:
            log.warning("ai mirror could not read a price: %s", type(e).__name__)
            self._record(symbol, "현재가를 받지 못해 아직 사지 못했습니다")
            self._retry[token] = now + RETRY_AFTER
            return False, settings
        rates = self.engine._rates
        unit = Decimal(price) + rates.slippage(symbol, Decimal(price))
        cost = lambda q, p: int(rates.buy_amount(symbol, q, unit))   # noqa: E731
        limits = derived_limits(total)
        amount = buy_amount(total, cash, limits.per_order)
        qty = buy_quantity(cost, price, amount, cash)
        if qty < 1:
            self._record(symbol, "남은 현금으로 1주를 살 수 없어 따라 사지 않았습니다")
            return True, settings
        self._write_down(client_order_id)                   # before it is sent
        result = self.engine.request_buy(symbol, qty, "MARKET", None, token, limits=limits)
        if result.ok:
            self._retry.pop(token, None)
            self._record(symbol, f"{fill.account}를 따라 {qty}주 시장가 매수: {result.message}")
            return True, self._bought(settings, fill, qty)
        if getattr(result, "code", None) in PERMANENT:
            self._record(symbol, f"사지 못했습니다: {result.message}")
            return True, settings
        self._retry[token] = now + RETRY_AFTER
        self._record(symbol, f"사지 못했습니다(다시 시도합니다): {result.message}")
        return False, settings

    def _bought(self, settings: Settings, fill: Fill, qty: int) -> Settings:
        owners = tuple(dict.fromkeys((*settings.owners.get(fill.symbol, ()), fill.account)))
        return replace(settings, owners={**settings.owners, fill.symbol: owners},
                       qty={**settings.qty, fill.symbol: settings.qty.get(fill.symbol, 0) + qty})

    def _follow_sell(self, settings: Settings, fill: Fill) -> tuple[bool, Settings]:
        symbol, now = fill.symbol, self.engine.clock()
        owners = tuple(a for a in settings.owners.get(symbol, ()) if a != fill.account)
        book = settings.qty.get(symbol, 0)
        if book <= 0:                                       # never bought by the mirror
            return True, settings
        if owners:
            self._record(symbol, f"{', '.join(owners)}가 아직 갖고 있어 팔지 않습니다")
            return True, replace(settings, owners={**settings.owners, symbol: owners})
        token = f"auto-mirror-sell-{fill.account}-{symbol}-{fill.order_id}"
        if client_order_id_for(token) in self.engine.ledger.state().used_tokens:
            return True, self._cleared(settings, symbol, book)      # sent before
        if now < self._retry.get(token, now) or self.engine.session.phase(now) != "continuous":
            return False, replace(settings, owners={**settings.owners, symbol: owners})
        held = self.engine.ledger.state().held(symbol)
        qty = min(book, held)
        if qty < 1:
            self._record(symbol, "이미 실계좌에 없어 팔지 않습니다(장부만 정리했습니다)")
            return True, self._cleared(settings, symbol, book)
        self._write_down(client_order_id_for(token))
        result = self.engine.request_sell(symbol, qty, "MARKET", None, token)
        if result.ok:
            self._retry.pop(token, None)
            self._record(symbol, f"{fill.account}를 따라 {qty}주 시장가 매도: {result.message}")
            return True, self._cleared(settings, symbol, book)
        self._retry[token] = now + RETRY_AFTER
        self._record(symbol, f"팔지 못했습니다(다시 시도합니다): {result.message}")
        return False, replace(settings, owners={**settings.owners, symbol: owners})

    def _cleared(self, settings: Settings, symbol: str, book: int) -> Settings:
        owners = {s: a for s, a in settings.owners.items() if s != symbol}
        qty = {s: q for s, q in settings.qty.items() if s != symbol}
        return replace(settings, owners=owners, qty=qty)

    def run(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            self.step()
            try:
                delay = self.engine.interval()
            except Exception as e:
                self._error(e)
                delay = 60
            stop_event.wait(delay)
