"""The same-day AI paper accounts d1-d5 (spec 2026-12-23-day-trade-ai-accounts-design.md).

What they share: 500,000 won a name, at most 3 new names a day, market orders on the paper
broker of their own ledger, a -2% stop, no take profit, everything sold from 15:15, nothing
bought after 15:00, off until the user switches them on. Only the entry differs by account
(`_entries_<name>`). The exits run whether the account is on or not, so a position is never
left overnight by a switch-off, an emergency stop or an app that was down at 15:15.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal

import pandas as pd

from autotrade.app.paper import control, feed
from autotrade.app.paper.auto import lots, previous_session
from autotrade.app.paper.broker import PaperBroker
from autotrade.app.paper.ledger import State, kst_day
from autotrade.bot import account, daystrat, intraday, morning, premarket, refresh, surge
from autotrade.bot.daystrat import NO_BUY_AFTER
from autotrade.bot.trader import BUY_AFTER, AiTrader, _fills, _Wait

log = logging.getLogger(__name__)

PER_NAME = 500_000                  # won spent on one position, commission included
STOP = Decimal("0.02")              # sold when worth this much less than it cost
FLATTEN_AT = time(15, 15)
NO_SIGNAL = "신호가 나온 종목이 없었습니다"


@dataclass(frozen=True)
class Daily:
    """Daily data through the last session before today (what d1 and d3 rank on)."""
    close: pd.DataFrame
    volume: pd.DataFrame
    foreign: pd.DataFrame
    inst: pd.DataFrame
    mask: pd.DataFrame


def load_daily(today: date) -> Daily:
    """Like `surge._inputs`, plus the closes. Raises `surge.NotReady` when not complete."""
    from autotrade.flows import data

    panel, flows = data.load(until=today - timedelta(days=1))
    index = panel.close.index
    if len(index) < surge.RECENT + surge.BASE:
        raise surge.NotReady("일봉이 모자라요")
    covered = set(refresh.flow_symbols())
    mask = pd.DataFrame(False, index=index, columns=panel.close.columns)
    mask.loc[:, mask.columns.isin(covered)] = True

    def net(column: str) -> pd.DataFrame:
        return pd.DataFrame({s: f[column].reindex(index) for s, f in flows.items()
                             if column in f}, index=index)

    foreign, inst = net(surge.FOREIGN), net(surge.INSTITUTION)
    inside = mask.loc[index[-1]]
    have = foreign.loc[index[-1]].notna().reindex(inside.index, fill_value=False)
    share = float((have & inside).sum() / max(int(inside.sum()), 1))
    if share < surge.MIN_SHARE:
        raise surge.NotReady(f"{index[-1].date()} 수급이 덜 들어왔어요 ({share:.0%})")
    return Daily(panel.close, panel.volume, foreign, inst, mask)


def _make_dart():
    from autotrade.disclosure.dart import make_dart_client_from_env

    return make_dart_client_from_env()


def _common_stock(symbol: str) -> bool:
    from autotrade.data.store import load_meta

    meta = load_meta("kr")
    if symbol not in meta.index:
        return False
    row = meta.loc[symbol]
    return (row["security_type"] == "STOCK" and bool(row["is_common_share"])
            and not bool(row["delisted"]))


class DayTrader(AiTrader):
    def __init__(self, broker: PaperBroker, ledger, client, session, clock, *, name: str,
                 daily=load_daily, muse=None, valid=None, ask=None, dart=None, **kwargs):
        if name not in account.DAY_NAMES:
            raise ValueError("not a same-day account")
        self.daily = daily
        self.muse = muse or morning.log_path       # the shared log (read only), d4 and d5
        self.valid = valid or _common_stock        # domestic common stock?
        self.dart = dart or _make_dart            # d2's DART client factory
        self.ask = ask                             # d5's Claude call (None: the real one)
        self._cache: dict[tuple, object] = {}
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
        if self.name == "d2":
            try:
                premarket.save_seen(account.root(self.name), self.dart(), today)
            except Exception as e:
                log.info("d2 could not save the day's filings: %s", type(e).__name__)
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

    def _once(self, key: str, today: date, make):
        """`make()` once a day; a failure is remembered as its message (a string)."""
        k = (key, today)
        if k not in self._cache:
            try:
                self._cache[k] = make()
            except surge.NotReady as e:
                self._cache[k] = str(e)
            except Exception as e:
                self._cache[k] = f"자료를 읽지 못했습니다({type(e).__name__})"
        return self._cache[k]

    def _prices(self, symbols: list[str]) -> dict[str, int]:
        out: dict[str, int] = {}
        for i in range(0, len(symbols), 20):
            chunk = symbols[i:i + 20]
            try:
                out.update(feed.prices(self.client.get_prices(chunk), chunk))
            except Exception as e:
                log.info("%s prices unavailable: %s", self.name, type(e).__name__)
        return out

    def _scan(self, today: date, now: datetime, opened: datetime, symbols: list[str],
              label: str, signal) -> None:
        """Buy, in list order, the names whose `signal(symbol, candles, price)` is true now."""
        if not symbols:
            return
        prices = self._prices(symbols)
        for symbol in symbols:
            state = self.ledger.state()
            if len(_fills(state, "BUY", today)) >= 3:
                return
            if symbol in prices and symbol not in _fills(state, "BUY", today) \
                    and not state.held(symbol) and symbol not in _fills(state, "SELL", today):
                try:
                    cs = intraday.day_candles(self.client, symbol, today)
                except Exception as e:
                    self._why[today] = f"분봉을 받지 못했습니다({type(e).__name__})"
                    continue
                if signal(symbol, cs, prices[symbol]):
                    self._try_buy(symbol, label, "", today, now, opened)

    # ------------------------------------------------------------ d1: surge + breakout
    def _d1_list(self, today: date):
        def make():
            d = self.daily(today)
            asof = d.volume.index[-1]
            found = surge.candidates(d.volume, d.foreign, d.inst, d.mask, asof)
            turn = (d.close.iloc[-1] * d.volume.iloc[-1]).reindex(found.index).fillna(0)
            order = turn.sort_values(ascending=False, kind="stable").index
            return [(str(s), float(d.volume[s].iloc[-20:].mean())) for s in order]
        return self._once("d1", today, make)

    def _entries_d1(self, settings, today: date, now: datetime, opened: datetime) -> None:
        if not daystrat.D1_WINDOW[0] <= now.time() <= daystrat.D1_WINDOW[1]:
            return
        found = self._d1_list(today)
        if isinstance(found, str):
            self._why[today] = found
            return
        if not found:
            self._why[today] = "수급 후보 종목이 없었습니다"
            return
        avg = dict(found)
        self._scan(today, now, opened, [s for s, _ in found], "수급 확인 돌파",
                   lambda s, cs, price: daystrat.d1_signal(cs, price, avg[s]))

    # ------------------------------------------------------------ d3: big fall, rebound
    def _d3_list(self, today: date):
        def make():
            d = self.daily(today)
            asof = d.close.index[-1]
            found = daystrat.d3_candidates(d.close, d.volume, d.foreign, d.inst, asof)
            return [str(s) for s in found]
        return self._once("d3", today, make)

    def _entries_d3(self, settings, today: date, now: datetime, opened: datetime) -> None:
        if not daystrat.D3_WINDOW[0] <= now.time() <= daystrat.D3_WINDOW[1]:
            return
        found = self._d3_list(today)
        if isinstance(found, str):
            self._why[today] = found
            return
        if not found:
            self._why[today] = "낙폭 후보 종목이 없었습니다"
            return
        self._scan(today, now, opened, found, "낙폭 수급 반등",
                   lambda s, cs, price: daystrat.d3_signal(cs, price))

    # ------------------------------------------------------------ d4 / d5: the morning block
    def _morning(self, today: date):
        """The day's block of the shared log, read once: a Morning, None (no block), or an
        error message."""
        def make():
            m = morning.read_morning(self.muse(), today, self.valid)
            if m is None:
                self._record("", "read", "뮤즈의 오늘 아침 자료가 없습니다")
            else:
                note = f" ({m.problem})" if m.problem else ""
                self._record("", "read", f"뮤즈 자료를 읽었습니다: 코드 {', '.join(m.picks) or '없음'}"
                             f", 해시 {m.digest}, 작성 {m.at:%H:%M}{note}")
            return m
        return self._once("morning", today, make)

    def _enter_picks(self, today: date, now: datetime, opened: datetime,
                     picks: list[tuple[str, str]], who: str) -> None:
        """Buy at the open each name whose open is at most 5% above yesterday's close."""
        if now.time() > daystrat.D4_WINDOW[1]:
            self._why.setdefault(today, "매수 시간(09:30)이 지나 사지 않았습니다")
            return
        for n, (symbol, reason) in enumerate(picks, 1):
            key = ("pick", today, symbol)
            if key in self._cache:
                continue
            try:
                cs = intraday.day_candles(self.client, symbol, today)
                series = self._closes(symbol)
                prev = None
                if series is not None:
                    before = series[series.index < pd.Timestamp(today)].dropna()
                    prev = int(before.iloc[-1]) if len(before) else None
                opening = intraday.day_open(cs)
            except Exception as e:
                self._why[today] = f"자료를 읽지 못했습니다({type(e).__name__})"
                continue
            if opening is None:
                self._why[today] = "아직 오늘 거래가 없습니다"
                continue
            self._cache[key] = True
            if prev is None:
                self._record(symbol, "skip", f"{who} {n}번째: 전일 종가를 몰라 사지 않습니다")
                continue
            if not daystrat.d4_gap_ok(opening, prev):
                self._record(symbol, "skip", f"{who} {n}번째: 시초가가 전일보다 5% 넘게 올라 "
                             "사지 않습니다")
                continue
            self._try_buy(symbol, f"{who} {n}번째", reason, today, now, opened)

    def _entries_d4(self, settings, today: date, now: datetime, opened: datetime) -> None:
        m = self._morning(today)
        if m is None or isinstance(m, str):
            self._why[today] = "뮤즈의 아침 자료가 없었습니다" if m is None else m
            return
        if not m.picks:
            self._why[today] = m.problem or "뮤즈가 고른 종목이 없었습니다"
            return
        self._enter_picks(today, now, opened, [(c, m.reasons.get(c, "")) for c in m.picks],
                          "뮤즈 추천")

    def _entries_d5(self, settings, today: date, now: datetime, opened: datetime) -> None:
        m = self._morning(today)
        if m is None or isinstance(m, str):
            self._why[today] = "아침 자료가 없었습니다" if m is None else m
            return

        def make():
            picks, why, cost = morning.ask_claude(m, self.valid, self.ask)
            self._record("", "read", f"Claude 선택 {len(picks)}종목" + (f": {why}" if why else "")
                         + (f" (비용 ${cost:.2f})" if cost else ""))
            return picks, why
        got = self._once("claude", today, make)
        if isinstance(got, str):
            self._why[today] = got
            return
        picks, why = got
        if not picks:
            self._why[today] = why or "Claude가 고른 종목이 없었습니다"
            return
        self._enter_picks(today, now, opened, picks, "Claude 선택")

    # ------------------------------------------------------------ d2: filing, pullback to VWAP
    def _d2_list(self, today: date):
        def make():
            previous = previous_session(self.session, today)
            seen = premarket.load_seen(account.root(self.name), previous)
            found = premarket.candidates(self.dart(), today, previous, seen)
            if seen is None:
                self._record("", "read", "어제 저장한 공시 목록이 없어 오늘 공시만 봅니다")
            return found
        return self._once("d2", today, make)

    def _prev_close(self, symbol: str, today: date) -> int | None:
        series = self._closes(symbol)
        if series is None:
            return None
        before = series[series.index < pd.Timestamp(today)].dropna()
        return int(before.iloc[-1]) if len(before) else None

    def _entries_d2(self, settings, today: date, now: datetime, opened: datetime) -> None:
        if not daystrat.D2_WINDOW[0] <= now.time() <= daystrat.D2_WINDOW[1]:
            return
        found = self._d2_list(today)
        if isinstance(found, str):
            self._why[today] = found
            return
        if not found:
            self._why[today] = "장 시작 전 좋은 공시가 있는 종목이 없었습니다"
            return
        titles = {c["symbol"]: c["title"] for c in found}

        def signal(symbol, cs, price) -> bool:
            prev, opening = self._prev_close(symbol, today), intraday.day_open(cs)
            if prev is None or opening is None or not daystrat.d2_gap_ok(opening, prev):
                return False
            if daystrat.d2_state(cs, prev) == "buy":
                self._why[today] = f"{titles[symbol]}"
                return True
            return False
        self._scan(today, now, opened, [c["symbol"] for c in found], "공시 확인 눌림", signal)
