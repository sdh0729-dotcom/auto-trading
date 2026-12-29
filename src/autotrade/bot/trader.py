"""The AI paper accounts (spec 2026-12-05-ai-paper-account-design.md), one trader each.

AI-1 buys the day's ranking from the top; AI-2 buys only what Claude chose from that ranking's
candidates (the stored pick; Claude is not called here, and a name it chose that cannot be
bought is not replaced). Up to three new names a morning; sold on the 20th session. No stop or take (AI-5 has a stop loss of 15%, spec 2026-12-18-ai5-stop-design.md; AI-6 buys like AI-4 and sells only by a stop and a trailing line judged on closes, spec 2026-12-30-ai6-exit-design.md): the emergency stop and the drawdown stop only end the buying. It
only ever places market orders on the paper broker of its own ledger; the user's paper
account is never touched. The paper engine is not used: it would add protective sells.

A name is passed over for a reason that will not change today; a lookup that failed is tried
again before anything lower in the ranking is bought."""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Callable

import pandas as pd

from autotrade import notify
from autotrade.app.paper import control, feed
from autotrade.app.paper.auto import (RecordLog, holding_due, lots, previous_session,
                                      stored_closes)
from autotrade.app.paper.auto_buy import next_open_day
from autotrade.app.paper.broker import BrokerError, PaperBroker
from autotrade.app.paper.ledger import Ledger, State, client_order_id_for, kst_day
from autotrade.app.paper.types import OrderRequest
from autotrade.bot import account, paths

MAX_POSITIONS = 10
PER_NAME = 2_000_000                  # won spent on one position, commission included
DAILY_BUYS = 3
MIN_CASH = 10_000                    # below this no name is looked up: nothing could be bought
HOLD_DAYS = 20
DRAWDOWN = 0.25
LIQUIDATE_PATIENCE = 3              # sessions a liquidation may wait on a name that cannot be sold
TAKE_PROFIT = 0.25                  # AI-4 sells everything when the account is this far up
BUY_AFTER = timedelta(minutes=1)    # after the open: the validation bought at the open
BUY_FOR = timedelta(minutes=60)
NO_TRADE_AFTER = timedelta(minutes=10)      # still no trade by then: the next name
PERMANENT = ("stock-restricted", "insufficient-buying-power")
PICKER = "ai2"                      # buys Claude's picks, not the ranking
SURGER = "ai4"                      # buys the volume-surge ranking, not the model score
STOPPER = "ai5"                     # AI-1's buys, and a stop loss on top
STOP_LOSS = Decimal("0.15")         # AI-5 sells a holding worth this much less than it cost
TRAILER = "ai6"                     # AI-4's buys, sold only by the closing-price rule below
CLOSE_STOP = Decimal("0.92")        # AI-6: a close at or under this times the average price
TRAIL_FROM = Decimal("1.10")        # AI-6: a close this far up starts the trailing line
TRAIL_LINE = Decimal("0.93")        # AI-6: ... which is this times the highest close since
SAME_SCALE = (Decimal("0.53"), Decimal("1.87"))    # buy-day close / price paid within a day's limits
NOTHING = "Claude가 살 곳을 고르지 않았습니다"
STOPPED = "비상 정지 중에는 AI 계좌를 켤 수 없습니다. Mac에서 해제한 뒤 켜 주십시오"
HELD = "낙폭 정지 중이라 사지 않았습니다"
log = logging.getLogger(__name__)


class _Wait(Exception):
    """Something could not be looked up now: try again before going on."""


def _fills(state: State, side: str, day: date) -> set[str]:
    """Symbols with a fill of `side` on `day`."""
    return {state.orders[f[0]].symbol for f in state.fill_ids.values()
            if state.orders[f[0]].side == side and kst_day(f[5]) == day}


def close_exit(closes: pd.Series, average: Decimal) -> tuple[date, str] | None:
    """AI-6's rule over the closes since the buy, oldest first: (the session, why) of the first
    close that calls for a sale at the next open, else None. The first one stands: a later
    recovery does not take it back. The peak only rises, so the line does too."""
    peak = None
    for at, value in closes.items():
        close = Decimal(str(float(value)))
        if close <= average * CLOSE_STOP:
            return at.date(), f"손절: 종가 {close:,.0f}원이 평균 매수가 {average:,.0f}원의 -8% 이하"
        if peak is not None or close >= average * TRAIL_FROM:
            peak = close if peak is None else max(peak, close)
            if close <= peak * TRAIL_LINE:
                return at.date(), (f"트레일링: 종가 {close:,.0f}원이 최고 종가 {peak:,.0f}원의 "
                                   f"-7%({peak * TRAIL_LINE:,.0f}원) 이하")
    return None


class AiTrader:
    def __init__(self, broker: PaperBroker, ledger: Ledger, client, session,
                 clock: Callable[[], datetime], *, name: str = "ai1",
                 closes: Callable[[str], pd.Series | None] = stored_closes):
        if not isinstance(broker, PaperBroker) or broker.ledger is not ledger:
            raise TypeError("the AI account trades on the paper broker of its own ledger only")
        if ledger.path.resolve() != account.ledger(name).path.resolve():
            raise ValueError("not the AI account's ledger")
        self.broker, self.ledger, self.client = broker, ledger, client
        self.session, self.clock, self.name = session, clock, name
        self._closes = closes
        self._log = RecordLog(account.root(name) / "log.jsonl")
        self._lock = threading.RLock()          # a switch-off waits for a running step
        self._why: dict[date, str] = {}
        self._last_wait: dict[tuple, str] = {}
        self._history: dict[tuple, pd.Series] = {}

    @classmethod
    def for_engine(cls, engine, **kwargs) -> "AiTrader":
        """On its own ledger, with the app's costs, session, clock and read-only client."""
        name = kwargs.get("name", "ai1")
        if cls is AiTrader and name == "ai3":            # Claude's own buys and sells
            from autotrade.bot.trader3 import Ai3Trader

            return Ai3Trader.for_engine(engine, **kwargs)
        if cls is AiTrader and name in account.DAY_NAMES:     # same-day accounts
            from autotrade.bot.daytrader import DayTrader

            return DayTrader.for_engine(engine, **kwargs)
        mine = account.ledger(name, clock=engine.clock)
        broker = PaperBroker(mine, engine.broker.costs, engine.session, clock=engine.clock,
                             restricted=engine.broker.restricted)
        return cls(broker, mine, engine.client, engine.session, engine.clock, **kwargs)

    def _max_positions(self) -> int:          # a same-day account has its own limits
        return MAX_POSITIONS

    def _daily_buys(self) -> int:
        return DAILY_BUYS

    def _buys_today(self, state: State, today: date) -> int:
        return len(_fills(state, "BUY", today))

    def _buy_token(self, symbol: str, today: date) -> str:
        return f"{self.name}-buy-{symbol}-{today:%Y%m%d}"

    def _sell_token(self, symbol: str, today: date) -> str:
        return f"{self.name}-sell-{symbol}-{today:%Y%m%d}"

    def records(self, n: int) -> list[dict]:
        return self._log.latest(n)

    def settings(self) -> tuple[account.Settings, str | None]:
        return account.load(self.name)

    def _record(self, symbol: str, rule: str, text: str) -> None:
        self._log.add(self.clock(), symbol, rule, text)

    def _save(self, settings: account.Settings) -> None:
        account.save(settings, self.name)

    def _note(self, days: dict | None = None, **changes) -> account.Settings:
        """Write what a step found onto the file as it is now. The step's own copy is not
        saved back: `lab app stop` / `resume` may have switched it off in the meantime."""
        latest, error = account.load(self.name)
        if error:
            return latest
        latest = replace(latest, days={**latest.days, **(days or {})}, **changes)
        self._save(latest)
        return latest

    # ------------------------------------------------------------ switching
    def switch(self, on: bool) -> str | None:
        """None when done, else why not. Switching on starts with the next session that has
        not opened yet, and counts the drawdown from today again."""
        with self._lock:
            if not on:
                if account.switch_off(self.name):
                    self._record("", "switch", "AI 계좌를 껐습니다. 가진 종목은 만기에 팝니다")
                return None
            if control.stop_active():
                return STOPPED
            settings, error = account.load(self.name)
            if error:
                return error
            if settings.on and not settings.tripped:
                return None
            now = self.clock()
            first = next_open_day(self.session, now)
            self._save(replace(settings, on=True, tripped=None, from_day=first.isoformat(),
                               peak_from=kst_day(now).isoformat()))
            self._record("", "switch", f"AI 계좌를 켰습니다. {first:%m-%d}부터 삽니다")
            return None

    def switch_off(self) -> bool:
        with self._lock:
            return account.switch_off(self.name)

    # ------------------------------------------------------------ the loop
    def step(self) -> None:
        with self._lock:
            try:
                self._step()
            except Exception as e:
                self._error(e)

    def _error(self, e: Exception) -> None:
        text = f"{type(e).__name__}: {e}"[:200]
        log.warning("AI account failed: %s", type(e).__name__)
        try:
            self._why[kst_day(self.clock())] = f"오류가 났습니다({type(e).__name__})"
            self._record("", "error", f"AI 계좌 오류: {text}")
        except Exception as again:
            log.warning("AI account could not record: %s", type(again).__name__)

    def run(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            self.step()
            try:
                delay = 20 if self.session.phase(self.clock()) == "continuous" else 60
            except Exception as e:
                self._error(e)
                delay = 60
            stop_event.wait(delay)

    def _step(self) -> None:
        now = self.clock()
        settings, error = account.load(self.name)
        if settings.on and control.stop_active():
            account.switch_off(self.name)
            self._record("", "stop", "비상 정지로 AI 계좌를 껐습니다. 다시 하려면 직접 켜 주십시오")
            settings, error = account.load(self.name)
        today = kst_day(now)
        day = self.session.for_day(today)
        if day is None:
            return
        state = self.ledger.state()
        if not settings.on and not state.positions:
            return
        if settings.on and not error and settings.from_day is not None:
            settings = self._note_absent_days(settings, today)
        due = (settings.on and not error and settings.from_day is not None
               and today >= date.fromisoformat(settings.from_day)
               and today.isoformat() not in settings.days)
        if due and now >= day.open + BUY_FOR:
            self._missed(settings, today)
            due = False
        if self.session.phase(now) != "continuous":
            return
        waiting = False
        if self.name != TRAILER:
            self._sell_pass(state, today)
        elif now >= day.open + BUY_AFTER:
            waiting = self._close_sells(state, today)
        if self.name == SURGER and not error and (settings.on or settings.liquidate):
            settings = self._take_profit(settings, today)
            if settings.liquidate:                 # still selling: nothing is bought meanwhile
                return
        if not settings.on or settings.tripped:
            return
        settings = self._drawdown_stop(settings, self.ledger.state(), today)
        if settings is None or settings.tripped or not settings.on:
            return
        if waiting and now < day.open + NO_TRADE_AFTER:
            return                      # AI-6: the money of a sale still to come buys today too
        if due and now >= day.open + BUY_AFTER:
            self._buy_pass(settings, today, now, day.open)

    def _note_absent_days(self, settings: account.Settings, today: date) -> account.Settings:
        """Sessions since it was switched on that nothing was written for: never made up."""
        why = HELD if settings.tripped else "놓침: 앱이 꺼져 있었습니다"
        absent, day = {}, date.fromisoformat(settings.from_day)
        while day < today:
            if day.isoformat() not in settings.days and self.session.for_day(day) is not None:
                absent[day.isoformat()] = why
            day += timedelta(days=1)
        if not absent:
            return settings
        settings = self._note(days=absent)
        if not settings.tripped:
            for gone in absent:
                self._record("", "missed", f"{gone} {why}")
        return settings

    def _missed(self, settings: account.Settings, today: date) -> None:
        if settings.tripped:
            text = HELD
        else:
            why = self._why.get(today, "매수 시간에 앱이 꺼져 있었습니다")
            count = len(_fills(self.ledger.state(), "BUY", today))
            text = f"놓침({count}종목 매수 뒤): {why}" if count else f"놓침: {why}"
            self._record("", "missed", text)
        self._note(days={today.isoformat(): text})

    def _wait(self, today: date, symbol: str, why: str) -> None:
        self._why[today] = why
        if self._last_wait.get((today, symbol)) == why:
            return                      # the same wait every 30 s must not flood the log
        self._last_wait[(today, symbol)] = why
        self._record(symbol, "wait", why)

    # ------------------------------------------------------------ lookups and orders
    def _quote(self, symbol: str, today: date, opened: datetime):
        """(price, (lower, upper), traded today, when the price was asked), or _Wait. The
        price is asked last: the broker refuses one that has grown old on the way."""
        try:
            limits = feed.price_limits(self.client.get_price_limits(symbol), today)
            bars = feed.bars(self.client.get_candles(symbol, "1m", count=2))
            asked = self.clock()
            price = feed.prices(self.client.get_prices([symbol]), [symbol])[symbol]
        except Exception as e:
            raise _Wait(f"시세를 받지 못했습니다({type(e).__name__})") from None
        if limits is None:
            raise _Wait("오늘의 가격 제한폭을 받지 못했습니다")
        return price, limits, any(b.end > opened for b in bars), asked

    def _place(self, symbol: str, side: str, quantity: int, price: int, limits,
               asked: datetime, token: str, check=None):
        today = kst_day(self.clock())
        self.broker.set_price_limits(symbol, today, lower=limits[0], upper=limits[1])
        self.broker.on_price(symbol, price, asked)
        request = OrderRequest(symbol=symbol, side=side, order_type="MARKET",
                               quantity=quantity)
        return self.broker.place(request, token=token, check=check)

    # ------------------------------------------------------------ selling
    def _sell_pass(self, state: State, today: date) -> None:
        for symbol, (_, bought) in sorted(lots(state).items()):
            if not holding_due(self.session, bought, today, HOLD_DAYS):
                continue
            late = holding_due(self.session, bought, previous_session(self.session, today),
                               HOLD_DAYS)
            self._sell_one(state, symbol, today, "만기 매도",
                           " (만기일이 지나 처음 기회에 팔았습니다)" if late else "")
        if self.name == STOPPER:
            self._stop_sells(self.ledger.state(), today)

    def _take_profit(self, settings: account.Settings, today: date) -> account.Settings:
        """AI-4: when the account is TAKE_PROFIT above its base, sell everything; once nothing
        is left the cash is the new base and the buying starts over."""
        state = self.ledger.state()
        if not settings.liquidate:
            held = sorted(state.positions)
            if not held:                    # flat: the cash is the value; above the line, move the base
                base = settings.base or account.START
                if float(state.cash) >= base * (1 + TAKE_PROFIT):
                    self._record("", "profit", f"쉬는 동안 현금 {int(state.cash):,}원이 기준을 넘어 "
                                 "이 금액을 새 기준으로 삼습니다")
                    return self._note(base=int(state.cash))
                return settings
            try:
                quotes = feed.prices(self.client.get_prices(held), held)
            except Exception as e:
                log.info("AI-4 prices unavailable: %s", type(e).__name__)
                return settings
            if set(held) - set(quotes):
                return settings
            current = float(state.cash) + sum(state.positions[s].qty * quotes[s] for s in held)
            base = settings.base or account.START
            if current < base * (1 + TAKE_PROFIT):
                return settings
            text = (f"계좌가 기준 {base:,}원보다 {current / base - 1:.0%} 올라 "
                    f"{TAKE_PROFIT:.0%}를 넘어 전량 매도합니다")
            settings = self._note(liquidate=text, liquidate_from=today.isoformat())
            self._record("", "profit", text)
            notify.alert(f"{self.name}:liquidate:{today}", f"{self.name}: {text}", every=60)
        if not settings.liquidate:
            return settings
        for symbol in sorted(state.positions):
            self._sell_one(self.ledger.state(), symbol, today, "수익 달성 전량 매도")
        state = self.ledger.state()
        if state.positions:
            if self._sessions_since(settings.liquidate_from or today.isoformat(), today) \
                    > LIQUIDATE_PATIENCE:       # a halted name: stop waiting, keep it, move on
                stuck = ", ".join(sorted(state.positions))
                cost = sum(int(p.cost) for p in state.positions.values())
                self._record("", "profit", f"{stuck}은 {LIQUIDATE_PATIENCE}거래일이 지나도 팔지 "
                             "못해 전량 매도를 멈추고, 현금과 이 종목의 매수 원가를 새 기준으로 삼습니다")
                return self._note(liquidate=None, liquidate_from=None,
                                  base=int(state.cash) + cost)
            return settings
        cash = int(state.cash)
        self._record("", "profit", f"전량 매도를 마쳤습니다. 현금 {cash:,}원을 새 기준으로 다시 시작합니다")
        notify.alert(f"{self.name}:flat:{today}", f"{self.name}: 전량 매도 완료, 현금 {cash:,}원", every=60)
        return self._note(liquidate=None, liquidate_from=None, base=cash)

    def _sessions_since(self, since: str, today: date) -> int:
        n, day = 0, date.fromisoformat(since)
        while day < today:
            day += timedelta(days=1)
            if self.session.for_day(day) is not None:
                n += 1
        return n

    def _stop_sells(self, state: State, today: date) -> None:
        """AI-5: sell what is worth STOP_LOSS less than it cost. No price: nothing is sold on
        a guess, and the next step looks again."""
        held = sorted(state.positions)
        if not held:
            return
        try:
            quotes = feed.prices(self.client.get_prices(held), held)
        except Exception as e:
            log.info("AI-5 prices unavailable: %s", type(e).__name__)
            return
        for symbol in held:
            position, price = state.positions[symbol], quotes.get(symbol)
            if price is None or position.cost <= 0:
                continue
            if Decimal(price) * position.qty <= position.cost * (1 - STOP_LOSS):
                self._sell_one(self.ledger.state(), symbol, today,
                               f"원가 대비 {STOP_LOSS:.0%} 하락 손절(코드)")

    def _close_sells(self, state: State, today: date) -> bool:
        """AI-6: sell what a close since the buy called for (`close_exit`). True while such a
        sale has not gone through. Without the last session's close nothing is judged."""
        previous, waiting = previous_session(self.session, today), False
        for symbol, (_, bought) in sorted(lots(state).items()):
            if bought >= today:
                continue
            average = state.positions[symbol].avg_price
            try:
                closes = self._closes(symbol)
            except Exception as e:
                log.info("AI-6 closes unavailable: %s", type(e).__name__)
                closes = None
            if closes is not None:
                closes = closes[(closes.index >= pd.Timestamp(bought))
                                & (closes.index <= pd.Timestamp(previous))].dropna()
            if closes is None or closes.empty:
                self._record(symbol, "wait", f"{previous:%m-%d} 종가가 없어 매도 판정을 보류합니다")
                continue
            first = Decimal(str(float(closes.iloc[0]))) / average
            if (closes.index[0].date() == bought
                    and not SAME_SCALE[0] <= first <= SAME_SCALE[1]):
                self._record(symbol, "wait", "저장된 종가와 매수가의 기준이 달라(액면분할 등) "
                             "매도 판정을 보류합니다. 직접 확인해 주십시오")
                continue
            found = close_exit(closes, average)
            if found is None:
                if closes.index[-1].date() != previous:
                    self._record(symbol, "wait",
                                 f"{previous:%m-%d} 종가가 없어 매도 판정을 보류합니다")
                continue
            on, why = found
            if not self._sell_one(state, symbol, today, f"{why} ({on:%m-%d} 종가 판정)"):
                waiting = True
        return waiting

    def _sell_one(self, state: State, symbol: str, today: date, label: str,
                  note: str = "") -> bool:
        """Sell all of it at market, once a day: True when sold now."""
        token = self._sell_token(symbol, today)
        if client_order_id_for(token) in state.used_tokens or not state.held(symbol):
            return False
        quantity = state.positions[symbol].qty
        try:
            price, limits, traded, asked = self._quote(symbol, today,
                                                       self.session.for_day(today).open)
            if not traded:
                raise _Wait("오늘 거래가 없어 아직 팔지 못했습니다")
            order = self._place(symbol, "SELL", quantity, price, limits, asked, token)
        except _Wait as e:
            self._record(symbol, "wait", f"{label} 대기: {e}")
            return False
        except BrokerError as e:
            self._record(symbol, "wait", f"{label} 실패: {e.message}")
            return False
        self._record(symbol, "sell", f"{order.quantity}주 {label}{note}")
        return True

    # ------------------------------------------------------------ the drawdown stop
    def _drawdown_stop(self, settings: account.Settings, state: State,
                       today: date) -> account.Settings | None:
        """The settings, tripped when the account fell DRAWDOWN from its peak since it was
        switched on; None when a holding has no price (no buying then)."""
        held = sorted(state.positions)
        quotes: dict[str, int] = {}
        if held:
            try:
                quotes = feed.prices(self.client.get_prices(held), held)
            except Exception as e:
                log.info("AI account prices unavailable: %s", type(e).__name__)
            if set(held) - set(quotes):
                self._wait(today, "", "보유 종목의 현재가를 받지 못해 아직 사지 않았습니다")
                return None
        current = float(state.cash) + sum(state.positions[s].qty * quotes[s] for s in held)
        key = (today, settings.peak_from)       # the days before today do not change today
        history = self._history.get(key)
        if history is None:
            days, day = [], date.fromisoformat(settings.peak_from or today.isoformat())
            while day < today:
                if self.session.for_day(day) is not None:
                    days.append(day)
                day += timedelta(days=1)
            history = account.values(state, days, self._closes)
            self._history = {key: history}
        series = pd.concat([history, pd.Series([current], index=[pd.Timestamp(today)])])
        fall = account.drawdown(series)
        if fall < DRAWDOWN:
            return settings
        text = f"최고점보다 {fall:.0%} 내려가 새 매수를 멈췄습니다. 계속하려면 직접 다시 켜 주십시오"
        settings = self._note(tripped=text)
        self._record("", "trip", text)
        return settings

    # ------------------------------------------------------------ buying
    def _ranking(self, today: date) -> list[dict] | None:
        """What may be bought today, in order: [{symbol, rank, reason?}], or None while the
        previous session's score (AI-2: or pick) is not there."""
        previous = previous_session(self.session, today)

        def read(folder) -> dict:
            body = json.loads((folder / f"{previous.isoformat()}.json")
                              .read_text(encoding="utf-8"))
            if body["asof"] != previous.isoformat():
                raise ValueError("another day")
            return body

        missing = "점수"
        try:
            if self.name in (SURGER, TRAILER):
                missing = "급증 순위"
                surged = read(paths.surge_dir())
                if surged["version"] != paths.SURGE_VERSION:
                    raise ValueError("another version")
                return list(surged["top"])
            ranked = read(paths.scores_dir())
            if ranked["version"] != paths.VERSION:
                raise ValueError("another version")
            if self.name != PICKER:
                return list(ranked["top"])
            missing = "Claude 선택"
            chosen = read(paths.picks_dir())
            if (chosen["score_version"] != paths.VERSION
                    or chosen["prompt_version"] != paths.PROMPT_VERSION):
                raise ValueError("another version")
            candidates = {str(r["symbol"]) for r in ranked["top"]}
            return [{"symbol": str(r["symbol"]), "rank": i, "reason": str(r["reason"])}
                    for i, r in enumerate(chosen["buys"], 1) if str(r["symbol"]) in candidates]
        except Exception:
            self._wait(today, "", f"{previous:%m-%d} {missing}이 없어 아직 사지 않았습니다"
                       if missing == "Claude 선택" else
                       f"{previous:%m-%d} {missing}가 없어 아직 사지 않았습니다")
            return None

    def _buy_pass(self, settings: account.Settings, today: date, now: datetime,
                  opened: datetime) -> None:
        if self.ledger.state().cash < MIN_CASH:
            self._note(days={today.isoformat(): "살 현금이 없었습니다"})
            return
        ranking = self._ranking(today)
        if ranking is None:
            return
        for row in ranking:
            state = self.ledger.state()
            bought = _fills(state, "BUY", today)
            if len(bought) >= DAILY_BUYS or len(state.positions) >= MAX_POSITIONS:
                break
            symbol = str(row["symbol"])
            if symbol in bought:
                continue
            if state.held(symbol) or symbol in _fills(state, "SELL", today):
                self._record(symbol, "skip", "이미 가졌거나 오늘 판 종목이라 건너뜁니다")
                continue
            try:
                label = (f"Claude 선택 {row['rank']}번째" if self._by_claude()
                         else f"{row['rank']}위")
                self._buy(symbol, label, str(row.get("reason", "")), today, now, opened,
                          min(PER_NAME, int(row.get("amount", PER_NAME))))
            except _Wait as e:
                self._wait(today, symbol, str(e))
                return                          # the same name first, next time
        count = len(_fills(self.ledger.state(), "BUY", today))
        nothing = "살 수 있는 종목이 없었습니다"
        if self._by_claude() and not ranking:
            nothing = NOTHING
            self._record("", "skip", NOTHING)
        text = f"{count}종목 매수" if count else nothing
        self._note(days={today.isoformat(): text})

    def _by_claude(self) -> bool:
        return self.name == PICKER

    def _buy(self, symbol: str, label: str, reason: str, today: date, now: datetime,
             opened: datetime, limit: int = PER_NAME) -> None:
        """Buy it for at most `limit` won, record why it is passed over, or _Wait."""
        token = self._buy_token(symbol, today)
        if client_order_id_for(token) in self.ledger.state().used_tokens:
            return

        def skip(why: str) -> None:
            self._record(symbol, "skip", f"{label}: {why}")

        try:
            warnings = feed.warning_codes(self.client.get_warnings(symbol))
        except Exception as e:
            raise _Wait(f"유의 종목 여부를 확인하지 못했습니다({type(e).__name__})") from None
        if warnings:
            return skip(f"유의 종목이라 사지 않습니다({', '.join(warnings)})")
        price, limits, traded, asked = self._quote(symbol, today, opened)
        if not traded:
            if now < opened + NO_TRADE_AFTER:
                raise _Wait("아직 오늘 거래가 없습니다")
            return skip("오늘 거래가 없어 사지 않습니다")
        if price >= limits[1]:
            return skip("상한가라 사지 않습니다")
        unit = min(self.broker._ticks_up(price, symbol), limits[1])      # the fill price
        budget = min(Decimal(min(limit, PER_NAME)), self.ledger.state().cash)
        quantity = int(budget // unit)
        while quantity and self._cost(quantity, unit) > budget:
            quantity -= 1
        if quantity < 1:
            return skip(f"{min(limit, PER_NAME):,}원(또는 남은 현금)으로 1주를 살 수 없습니다")
        cost = self._cost(quantity, unit)

        def check(state: State) -> list[str]:          # again, under the ledger lock
            reasons = []
            if state.held(symbol):
                reasons.append("이미 가진 종목입니다")
            if len(state.positions) >= self._max_positions():
                reasons.append("보유 종목 수 한도입니다")
            if self._buys_today(state, today) >= self._daily_buys():
                reasons.append("하루 매수 종목 수 한도입니다")
            if cost > PER_NAME:
                reasons.append("1종목 금액 한도입니다")
            return reasons

        try:
            self._place(symbol, "BUY", quantity, price, limits, asked, token, check)
        except BrokerError as e:
            if e.code in PERMANENT:
                return skip(e.message)
            raise _Wait(e.message) from None
        self._record(symbol, "buy", f"{label}: {quantity}주 시장가 매수"
                     + (f" — {reason}" if reason else ""))

    def _cost(self, quantity: int, price: int) -> Decimal:
        return Decimal(quantity * price + self.broker.commission(quantity, price))
