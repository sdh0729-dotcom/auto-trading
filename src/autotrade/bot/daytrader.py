"""The same-day AI paper accounts d1-d5 (spec 2026-12-23-day-trade-ai-accounts-design.md).

What they share: 500,000 won a name, at most 3 new names a day, market orders on the paper
broker of their own ledger, a -2% stop, no take profit, everything sold from 15:15, nothing
bought after 15:00, off until the user switches them on. Only the entry differs by account
(`_entries_<name>`). The exits run whether the account is on or not, so a position is never
left overnight by a switch-off, an emergency stop or an app that was down at 15:15.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, time
from decimal import Decimal

from autotrade.app.paper import control, feed
from autotrade.app.paper.auto import lots
from autotrade.app.paper.broker import PaperBroker
from autotrade.app.paper.ledger import State, kst_day
from autotrade.bot import account
from autotrade.bot.daystrat import NO_BUY_AFTER
from autotrade.bot.trader import BUY_AFTER, AiTrader, _fills, _Wait

log = logging.getLogger(__name__)

PER_NAME = 500_000                  # won spent on one position, commission included
STOP = Decimal("0.02")              # sold when worth this much less than it cost
FLATTEN_AT = time(15, 15)
NO_SIGNAL = "신호가 나온 종목이 없었습니다"


class DayTrader(AiTrader):
    def __init__(self, broker: PaperBroker, ledger, client, session, clock, *, name: str,
                 **kwargs):
        if name not in account.DAY_NAMES:
            raise ValueError("not a same-day account")
        super().__init__(broker, ledger, client, session, clock, name=name, **kwargs)

    # ------------------------------------------------------------ the loop
    def run(self, stop_event) -> None:
        while not stop_event.is_set():
            self.step()
            try:
                delay = 30 if self.session.phase(self.clock()) == "continuous" else 60
            except Exception as e:
                self._error(e)
                delay = 60
            stop_event.wait(delay)

    def _step(self) -> None:
        now = self.clock()
        settings, error = account.load(self.name)
        if settings.on and control.stop_active():
            account.switch_off(self.name)
            self._record("", "stop", "비상 정지로 계좌를 껐습니다. 다시 하려면 직접 켜 주십시오")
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
        if self.session.phase(now) != "continuous":
            return
        self._exit_pass(state, today, now)
        active = (settings.on and not error and settings.from_day is not None
                  and today >= date.fromisoformat(settings.from_day))
        if not active:
            return
        if now.time() >= FLATTEN_AT:
            self._summary(today)
            return
        if settings.tripped:
            return
        settings = self._drawdown_stop(settings, self.ledger.state(), today)
        if settings is None or settings.tripped or not settings.on:
            return
        if now.time() >= NO_BUY_AFTER or now < day.open + BUY_AFTER:
            return
        entries = getattr(self, f"_entries_{self.name}", None)
        if entries is not None:
            entries(settings, today, now, day.open)

    # ------------------------------------------------------------ exits
    def _exit_pass(self, state: State, today: date, now: datetime) -> None:
        held = sorted(state.positions)
        if not held:
            return
        bought_on = lots(state)
        quotes = None
        for symbol in held:
            lot = bought_on.get(symbol)
            if lot is not None and lot[1] < today:
                self._sell_one(self.ledger.state(), symbol, today, "밤을 넘긴 보유 청산",
                               " (어제 못 판 종목을 처음 기회에 팔았습니다)")
                continue
            if now.time() >= FLATTEN_AT:
                self._sell_one(self.ledger.state(), symbol, today, "15:15 전량 청산")
                continue
            if quotes is None:
                try:
                    quotes = feed.prices(self.client.get_prices(held), held)
                except Exception as e:
                    log.info("%s prices unavailable: %s", self.name, type(e).__name__)
                    quotes = {}
            price, position = quotes.get(symbol), state.positions[symbol]
            if price is None or position.cost <= 0:
                continue
            if Decimal(price) * position.qty <= position.cost * (1 - STOP):
                self._sell_one(self.ledger.state(), symbol, today,
                               f"원가 대비 {STOP:.0%} 하락 손절(코드)")

    def _summary(self, today: date) -> None:
        settings, error = account.load(self.name)
        if error or today.isoformat() in settings.days:
            return
        count = len(_fills(self.ledger.state(), "BUY", today))
        why = self._why.get(today, NO_SIGNAL)
        text = f"{count}종목 매수" if count else f"거래 없음: {why}"
        self._note(days={today.isoformat(): text})

    # ------------------------------------------------------------ entry helpers
    def _try_buy(self, symbol: str, label: str, reason: str, today: date, now: datetime,
                 opened: datetime) -> bool:
        """Buy one name unless today's limits or an earlier trade say no. True when bought."""
        state = self.ledger.state()
        bought = _fills(state, "BUY", today)
        if symbol in bought or len(bought) >= 3:
            return False
        if state.held(symbol) or symbol in _fills(state, "SELL", today):
            return False
        before = len(bought)
        try:
            self._buy(symbol, label, reason, today, now, opened, PER_NAME)
        except _Wait as e:
            self._wait(today, symbol, str(e))
            return False
        return len(_fills(self.ledger.state(), "BUY", today)) > before
