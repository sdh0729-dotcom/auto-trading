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
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Callable

from autotrade.app.paper import control, feed
from autotrade.app.paper.auto import RETRY_AFTER, RecordLog
from autotrade.app.paper.ledger import client_order_id_for, kst_day
from autotrade.app.paper.limits import Limits
from autotrade.data.store import app_dir

MIRRORED = ("ai1", "ai4", "ai5", "ai6")           # rule-based accounts only: Claude never reaches orders
RETRYABLE = ("invalid-request",)           # a refusal that may pass (no quote, stale sync); others will not
MAX_ATTEMPTS = 100                         # orders tried for one wish before it is given up
BUY_WINDOW = timedelta(minutes=30)         # a buy is followed only this long after the AI made it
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
    except FileNotFoundError:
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


SHARE = 5     # one name may cost a fifth of the account (was a tenth until 2026-12-30)


def buy_amount(total: int, cash: int, per_order: int) -> int:
    """What one name may cost: a fifth of the account, never above the per-order cap or the cash."""
    return min(total // SHARE, per_order, cash)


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
    base: dict = field(default_factory=dict)         # symbol -> shares held outside the mirror
    done: dict = field(default_factory=dict)         # account -> seqs above the cursor handled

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
    base = {str(s): int(v) for s, v in body.get("base", {}).items()}
    if any(v < 0 for v in (*cursors.values(), *qty.values(), *base.values())):
        raise ValueError("negative")
    done = {a: tuple(sorted({int(v) for v in vs}))
            for a, vs in body.get("done", {}).items() if a in MIRRORED}
    return Settings(modes, cursors, owners, qty, base, done)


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
            "owners": {s: list(a) for s, a in settings.owners.items()}, "qty": settings.qty,
            "base": settings.base, "done": {a: list(v) for a, v in settings.done.items()}}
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
    ledger (`tail`): only what the AI does from now on is followed. An account whose names are
    still held keeps its place: the sells it has not made yet must not be jumped over."""
    if account not in MIRRORED:
        raise ValueError(f"{account}는 따라 할 수 없는 계좌입니다")
    if mode not in MODES:
        raise ValueError(f"모르는 모드입니다: {mode}")
    cursors = dict(settings.cursors)
    holds = any(account in a for a in settings.owners.values())
    if MODES.index(mode) > MODES.index(settings.modes.get(account, "off")) and not holds:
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


def derived_limits(total: int, one_share: int = 0) -> Limits:
    """The limits a mirrored buy is checked against: nothing is set by hand, they follow the
    account (spec 2026-12-29, section 5). `one_share` is the cost of the single share bought
    when a name costs more than a fifth of the account: the cap must let that one through. A
    5% margin covers a price that moved a tick between sizing and the engine's own quote."""
    per_order = int(max(total // SHARE, one_share) * 1.05)
    return Limits(total_invested=total, per_order=per_order, daily_buys=total,
                  max_positions=10, daily_loss=total // 5)


def _ai_ledger(account: str) -> Path:
    from autotrade.bot import account as bot_account
    return bot_account.root(account) / "ledger.jsonl"


def lag(settings: Settings) -> dict[str, int]:
    """For each followed account (not "off"): how many AI ledger rows the cursor is behind."""
    return {a: max(last_seq(_ai_ledger(a)) - int(settings.cursors.get(a, 0)), 0)
            for a in MIRRORED if settings.modes.get(a, "off") != "off"}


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
        """Total assets and cash in won. Only the holdings overview and the won buying power are
        read (once each); dollar holdings are added at the exchange rate when it can be read,
        and left out when it cannot, so a rate failure never stops a won buy."""
        from types import SimpleNamespace

        from autotrade.app import account
        client = self.engine.client
        overview = client.get_holdings()
        currencies = {i["currency"] for i in overview["items"]}
        value_krw, value_usd = account._by_currency(overview, "marketValue", currencies)
        if value_krw is None:
            raise ValueError("국내 평가금액을 읽을 수 없습니다")
        cash = account._read_cash(client, "KRW")
        total = value_krw + cash
        if value_usd:
            try:
                total += value_usd * account._read_rate(client)
            except Exception as e:
                log.warning("ai mirror counted no dollar holdings: %s", type(e).__name__)
        return SimpleNamespace(total_krw=total, cash_krw=cash)

    def settings(self) -> tuple[Settings, str | None]:
        return load(self.path)

    def records(self, n: int) -> list[dict]:
        return self._log.latest(n)

    def _record(self, symbol: str, text: str, rule: str = "mirror") -> None:
        self._log.add(self.engine.clock(), symbol, rule, text)

    # ------------------------------------------------------------ switching
    def apply(self, account: str, mode: str) -> None:
        """Set one account's mode; raising it starts it at the end of the AI ledger. A settings
        file that cannot be read is never written over (the books in it would be lost), and an
        AI ledger that cannot be read gives no end to start from."""
        with self._lock:
            current, why = load(self.path)
            if why:
                raise ValueError(why)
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
        settings = self._stop_all(settings)
        settings = self._reconcile(settings, self._unfinished(settings))
        for account in MIRRORED:
            mode = settings.modes.get(account, "off")
            holds = any(account in a for a in settings.owners.values())
            if mode == "off" and not holds:
                continue
            groups = self._groups(read_fills(self._ai_path(account),
                                             settings.cursors.get(account, 0), account))
            blocked: set[str] = set()                # names whose buy is not settled yet
            for first, seqs in groups:
                if set(seqs) <= set(settings.done.get(account, ())):
                    continue
                if first.side == "SELL" and first.symbol in blocked:
                    continue                          # its buy comes first
                if mode == "live":
                    handled, settings = self._follow(settings, first)
                elif first.side == "SELL" and account in settings.owners.get(first.symbol, ()):
                    handled, settings = self._follow_sell(settings, first)   # never stranded
                elif mode == "watch":
                    handled, settings = self._watch(settings, first)
                else:
                    handled = True
                if not handled:                       # one stuck fill never holds the others
                    if first.side == "BUY":
                        blocked.add(first.symbol)
                    continue
                settings = self._mark(settings, account, seqs, groups)
                save(self.path, settings)

    @staticmethod
    def _groups(fills: list[Fill]) -> list[tuple[Fill, list[int]]]:
        """Fills grouped by the AI order they belong to (one order may fill in parts): the first
        fill stands for the order, `seqs` are all its fills' numbers."""
        by_order: dict[str, tuple[Fill, list[int]]] = {}
        for f in fills:
            if f.order_id in by_order:
                by_order[f.order_id][1].append(f.seq)
            else:
                by_order[f.order_id] = (f, [f.seq])
        return list(by_order.values())

    @staticmethod
    def _mark(settings: Settings, account: str, seqs: list[int],
              groups: list[tuple[Fill, list[int]]]) -> Settings:
        """Note the handled fills; the cursor moves over every fill handled in an unbroken run."""
        done = set(settings.done.get(account, ())) | set(seqs)
        cursor = settings.cursors.get(account, 0)
        for _, group_seqs in groups:
            if not set(group_seqs) <= done:
                break
            cursor = max(cursor, *group_seqs)
        done = {q for q in done if q > cursor}
        return replace(settings, cursors={**settings.cursors, account: cursor},
                       done={**settings.done, account: tuple(sorted(done))})

    def _unfinished(self, settings: Settings) -> set[str]:
        """Names with an AI fill not handled yet: the books of these are the follow's to settle."""
        out: set[str] = set()
        for account in MIRRORED:
            done = set(settings.done.get(account, ()))
            out |= {f.symbol for f in read_fills(self._ai_path(account),
                                                  settings.cursors.get(account, 0), account)
                    if f.seq not in done}
        return out

    def _stop_all(self, settings: Settings) -> Settings:
        """The emergency stop switches every account off, so lifting it never restarts the
        buying by itself. Names already held are still sold as the AI sells them."""
        if not control.stop_active() or all(m == "off" for m in settings.modes.values()):
            return settings
        settings = replace(settings, modes={a: "off" for a in MIRRORED})
        save(self.path, settings)
        self._record("", "비상 정지로 따라하기를 모두 껐습니다. 이미 산 종목의 매도는 계속 따라 하고, "
                     "다시 켜려면 직접 올려 주십시오")
        return settings

    def _reconcile(self, settings: Settings, skip: set[str] = frozenset()) -> Settings:
        """Shrink the book to what the real account still holds. Shares missing from the real
        account are taken from the user's own first (the mirror sells only by its own orders,
        a whole position by a protection), then from the book. Names with an AI fill still
        being followed are left to that follow."""
        sync = getattr(self.engine, "syncer", None)
        if not settings.qty or (sync is not None and not sync.fresh()):
            return settings
        state = self.engine.ledger.state()
        busy = {o.symbol for o in state.open_orders()}
        qty, owners, base, changed = (dict(settings.qty), dict(settings.owners),
                                      dict(settings.base), False)
        for symbol, book in settings.qty.items():
            if symbol in busy or symbol in skip:
                continue
            mine = settings.base.get(symbol, 0)
            short = mine + book - state.held(symbol)
            if short <= 0:
                continue
            changed = True
            from_mine = min(short, mine)
            left = book - (short - from_mine)
            if left > 0:
                qty[symbol], base[symbol] = left, mine - from_mine
                continue
            self._record(symbol, "실계좌에서 이미 정리된 종목이라 따라하기 장부에서 뺐습니다")
            qty.pop(symbol), owners.pop(symbol, None), base.pop(symbol, None)
        if not changed:
            return settings
        settings = replace(settings, qty=qty, owners=owners, base=base)
        save(self.path, settings)
        return settings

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

    def _attempts(self, base_token: str) -> tuple[int, bool, str, bool]:
        """What the tokens of one wish have come to: (shares filled so far, whether an order is
        still open, the token the next attempt must use, whether the attempts ran out). Toss may
        reject an order after the ledger wrote it, which uses its token up; an attempt that ended
        without a fill is followed by a new token (`-1`, `-2`, ...), never by reusing the old."""
        state = self.engine.ledger.state()
        filled = 0
        for k in range(MAX_ATTEMPTS):
            token = base_token if k == 0 else f"{base_token}-{k}"
            oid = state.used_tokens.get(client_order_id_for(token))
            if oid is None:
                return filled, False, token, False
            order = state.orders.get(oid)
            if order is None or order.is_open:
                return filled, True, token, False
            filled += int(order.filled_quantity or 0)
        return filled, False, base_token, True

    def _alert(self, text: str) -> None:
        """A line in the ledger's incidents, once per text (the screen shows incidents)."""
        if text in self._failed:
            return
        self._failed.add(text)
        from autotrade import notify
        notify.alert(f"mirror:{text[:60]}", f"AI 따라하기: {text[:120]}")
        try:
            self.engine.ledger.append({"type": "incident", "kind": "engine_error",
                                       "detail": f"AI 따라하기: {text}"[:300]})
        except Exception as again:
            log.warning("ai mirror could not record an incident: %s", type(again).__name__)

    def _too_late(self, fill: Fill) -> bool:
        """A buy is worth following only shortly after the AI made it, and on the same day."""
        try:
            at = datetime.fromisoformat(fill.at)
        except ValueError:
            return False
        now = self.engine.clock()
        return kst_day(at) != kst_day(now) or now - at > BUY_WINDOW

    def _follow_buy(self, settings: Settings, fill: Fill) -> tuple[bool, Settings]:
        symbol, now = fill.symbol, self.engine.clock()
        base_token = f"auto-mirror-buy-{fill.account}-{fill.order_id}"
        filled, waiting, token, exhausted = self._attempts(base_token)
        if waiting:                                         # sent, not settled yet
            return False, settings
        if filled:                                          # what really filled, not what was asked
            self._record(symbol, f"{fill.account}를 따라 산 {filled}주가 체결된 것을 확인했습니다")
            return True, self._bought(settings, fill, filled)
        if exhausted:
            text = (f"{fill.account}가 산 {symbol}을 {MAX_ATTEMPTS}번 시도해도 사지 못해 그만두었습니다. "
                    "토스 앱에서 확인해 주십시오")
            self._record(symbol, text)
            self._alert(text)
            return True, settings
        if settings.owners.get(symbol):
            owners = tuple(dict.fromkeys((*settings.owners[symbol], fill.account)))
            self._record(symbol, f"{fill.account}도 샀지만 이미 따라 산 종목이라 다시 사지 않습니다")
            return True, replace(settings, owners={**settings.owners, symbol: owners})
        if self._too_late(fill):
            self._record(symbol, f"{fill.account}가 산 {symbol}을 제때 따라 사지 못해 그만두었습니다")
            return True, settings
        if control.stop_active():
            self._record(symbol, "비상 정지 중이라 따라 사지 않았습니다")
            return True, settings
        if now < self._retry.get(base_token, now) or self.engine.session.phase(now) != "continuous":
            return False, settings
        try:
            snap = self._snapshot()
            total, cash = snap.total_krw, snap.cash_krw
        except Exception as e:                              # a network hiccup: tried again
            log.warning("ai mirror could not read the account: %s", type(e).__name__)
            total = cash = None
        if total is None or cash is None:
            self._record(symbol, "계좌 총자산·현금을 읽지 못해 아직 사지 못했습니다")
            self._retry[base_token] = now + RETRY_AFTER
            return False, settings
        total, cash = int(total), int(cash)
        try:
            price = feed.prices(self.engine.client.get_prices([symbol]), [symbol])[symbol]
        except Exception as e:
            log.warning("ai mirror could not read a price: %s", type(e).__name__)
            self._record(symbol, "현재가를 받지 못해 아직 사지 못했습니다")
            self._retry[base_token] = now + RETRY_AFTER
            return False, settings
        rates = self.engine._rates
        unit = Decimal(price) + rates.slippage(symbol, Decimal(price))
        cost = lambda q, p: int(rates.buy_amount(symbol, q, unit))   # noqa: E731
        amount = buy_amount(total, cash, total // SHARE)
        qty = buy_quantity(cost, price, amount, cash)
        if qty < 1:
            self._record(symbol, "남은 현금으로 1주를 살 수 없어 따라 사지 않았습니다")
            return True, settings
        limits = derived_limits(total, one_share=cost(1, price) if qty == 1 else 0)
        self._write_down(client_order_id_for(token))        # before it is sent
        result = self.engine.request_buy(symbol, qty, "MARKET", None, token, limits=limits)
        filled, waiting, _, _ = self._attempts(base_token)
        if waiting:
            self._record(symbol, f"{fill.account}를 따라 {qty}주 시장가 매수를 접수했습니다. "
                         "체결을 확인하는 중입니다")
            return False, settings
        if filled:
            self._retry.pop(base_token, None)
            self._record(symbol, f"{fill.account}를 따라 {filled}주 시장가 매수: {result.message}")
            return True, self._bought(settings, fill, filled)
        if getattr(result, "code", None) not in RETRYABLE:
            self._record(symbol, f"사지 못했습니다: {result.message}")
            return True, settings
        self._retry[base_token] = now + RETRY_AFTER
        self._record(symbol, f"사지 못했습니다(다시 시도합니다): {result.message}")
        return False, settings

    def _bought(self, settings: Settings, fill: Fill, qty: int) -> Settings:
        """Book `qty` filled shares; the shares held above them are the user's own."""
        symbol = fill.symbol
        outside = (settings.base[symbol] if symbol in settings.base and settings.qty.get(symbol)
                   else max(0, self.engine.ledger.state().held(symbol) - qty))
        owners = tuple(dict.fromkeys((*settings.owners.get(symbol, ()), fill.account)))
        return replace(settings, owners={**settings.owners, symbol: owners},
                       qty={**settings.qty, symbol: settings.qty.get(symbol, 0) + qty},
                       base={**settings.base, symbol: outside})

    def _follow_sell(self, settings: Settings, fill: Fill) -> tuple[bool, Settings]:
        """Sell what the mirror holds of the name, whatever earlier attempts did: the amount is
        always the shares the real account holds above the user's own (never more than the
        book), so a partial fill is simply followed by another sell for the rest."""
        symbol, now = fill.symbol, self.engine.clock()
        book = settings.qty.get(symbol, 0)
        if book <= 0:                                       # never bought by the mirror
            return True, settings
        others = tuple(a for a in settings.owners.get(symbol, ()) if a != fill.account)
        if others:
            self._record(symbol, f"{', '.join(others)}가 아직 갖고 있어 팔지 않습니다")
            return True, replace(settings, owners={**settings.owners, symbol: others})
        base_token = f"auto-mirror-sell-{fill.account}-{symbol}-{fill.order_id}"
        sold, waiting, token, exhausted = self._attempts(base_token)
        if waiting:
            return False, settings
        state = self.engine.ledger.state()
        ours = max(0, state.held(symbol) - settings.base.get(symbol, 0))
        if ours < 1:
            if sold:
                self._record(symbol, f"{fill.account}를 따라 판 {sold}주가 체결되어 모두 정리했습니다")
            else:
                self._record(symbol, "이미 실계좌에 없어 팔지 않습니다(장부만 정리했습니다)")
            return True, self._cleared(settings, symbol)
        if exhausted:
            self._alert(f"{symbol} 매도를 {MAX_ATTEMPTS}번 시도해도 팔지 못했습니다. "
                        "토스 앱에서 직접 확인해 주십시오")
            return False, settings
        if now < self._retry.get(base_token, now) or self.engine.session.phase(now) != "continuous":
            return False, settings
        if (any(o.symbol == symbol for o in state.open_orders("BUY"))
                or state.open_sell_quantity(symbol) > 0):
            return False, settings                          # an order of this name is not settled
        qty = min(book, ours)
        self._write_down(client_order_id_for(token))
        result = self.engine.request_sell(symbol, qty, "MARKET", None, token)
        sold, waiting, _, _ = self._attempts(base_token)
        if waiting:
            return False, settings
        if max(0, self.engine.ledger.state().held(symbol) - settings.base.get(symbol, 0)) < 1:
            self._retry.pop(base_token, None)
            self._record(symbol, f"{fill.account}를 따라 {sold or qty}주 시장가 매도: {result.message}")
            return True, self._cleared(settings, symbol)
        code = getattr(result, "code", None)
        if not getattr(result, "ok", True) or code:
            if code not in RETRYABLE and code is not None:
                self._alert(f"{symbol} 매도가 거절되었습니다({code}): {result.message}")
        self._retry[base_token] = now + RETRY_AFTER
        self._record(symbol, f"팔지 못했습니다(다시 시도합니다): {result.message}")
        return False, settings

    def _cleared(self, settings: Settings, symbol: str) -> Settings:
        return replace(settings,
                       owners={s: a for s, a in settings.owners.items() if s != symbol},
                       qty={s: q for s, q in settings.qty.items() if s != symbol},
                       base={s: q for s, q in settings.base.items() if s != symbol})

    def run(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            self.step()
            try:
                delay = self.engine.interval()
            except Exception as e:
                self._error(e)
                delay = 60
            stop_event.wait(delay)
