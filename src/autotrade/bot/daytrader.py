"""The same-day AI paper accounts d1-d5 (spec 2026-12-23-day-trade-ai-accounts-design.md,
changed 2026-12-24: they trade all morning).

What they share: 500,000 won a buy, at most 3 names held at once and 10 buys a day, market
orders on the paper broker of their own ledger, a -2% stop, a +3% take profit, everything
sold at 11:50, nothing bought after 11:30, off until the user switches them on. d1-d3 may buy
a name again 15 minutes after selling it (never after a stop loss that day); d4/d5 buy each
chosen name once. Only the entry differs by account (`_entries_<name>`). The exits run
whether the account is on or not, so a position is never left overnight by a switch-off, an
emergency stop or an app that was down at 11:50.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal

import pandas as pd

from autotrade import notify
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
TAKE = Decimal("0.03")              # sold when worth this much more than it cost
FLATTEN_AT = time(11, 50)           # everything is sold before noon
MAX_HELD = 3                        # at the same time
DAILY_BUYS = 10                     # buys a day (a name may be bought again)
COOLDOWN = timedelta(minutes=15)    # after selling a name, before it may be bought again
REENTRY = ("d1", "d2", "d3")        # d4/d5 buy a chosen name once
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
        self._stops: set[tuple[date, str]] = set()   # sold at the stop loss today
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
                if not self._sell_one(self.ledger.state(), symbol, today, "11:50 전량 청산") \
                        and self.ledger.state().held(symbol):
                    notify.alert(f"{self.name}:flatten:{symbol}:{today}",
                                 f"{self.name}: 11:50 청산이 안 된 종목 {symbol}")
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
            value = Decimal(price) * position.qty
            if value <= position.cost * (1 - STOP):
                self._stops.add((today, symbol))
                self._sell_one(self.ledger.state(), symbol, today,
                               f"원가 대비 {STOP:.0%} 하락 손절(코드)", f" {now:%H:%M}")
            elif value >= position.cost * (1 + TAKE):
                self._sell_one(self.ledger.state(), symbol, today,
                               f"원가 대비 {TAKE:.0%} 상승 익절(코드)", f" {now:%H:%M}")

    def _summary(self, today: date) -> None:
        settings, error = account.load(self.name)
        if error or today.isoformat() in settings.days:
            return
        if self.name == "d2":
            try:
                premarket.save_seen(account.root(self.name), self.dart(), today)
            except Exception as e:
                log.info("d2 could not save the day's filings: %s", type(e).__name__)
        stats = self._day_stats(self.ledger.state(), today)
        why = self._why.get(today, NO_SIGNAL)
        text = stats if stats else f"거래 없음: {why}"
        self._note(days={today.isoformat(): text})
        self._snapshot(today, text, why)

    def _candidates(self, today: date) -> list[str]:
        """The codes this account looked at today, whatever its entry rule (no prices)."""
        out: list[str] = []
        for (key, day), got in self._cache.items():
            if day != today or isinstance(got, (str, bool)) or got is None:
                continue
            if key in ("d1",):
                out += [s for s, _ in got]
            elif key == "d3":
                out += list(got)
            elif key == "d2":
                out += [c["symbol"] for c in got]
            elif key == "morning":
                out += list(got.picks)
            elif key == "claude":
                out += [s for s, _ in got[0]]
        return list(dict.fromkeys(out))

    def _snapshot(self, today: date, text: str, why: str) -> None:
        """`days/<date>.json`: the day's candidates, why nothing was bought, the log lines of
        the day. For checking afterwards; quotes and candles are never stored."""
        from autotrade.atomicio import atomic_write_json

        records = [{"at": r["at"].isoformat(), "symbol": r["symbol"], "rule": r["rule"],
                    "text": r["text"]}
                   for r in reversed(self._log.latest(2000)) if kst_day(r["at"]) == today]
        try:
            atomic_write_json(account.root(self.name) / "days" / f"{today.isoformat()}.json",
                              {"day": today.isoformat(), "account": self.name,
                               "candidates": self._candidates(today), "why": why,
                               "summary": text, "records": records},
                              ensure_ascii=False, indent=1)
        except OSError as e:
            log.info("%s could not save the day's snapshot: %s", self.name, type(e).__name__)

    def _day_stats(self, state: State, today: date) -> str | None:
        """One line on the day's trades (None when there were none): buys, sells, wins and
        losses (a sale above its average cost, after its own fees), profit after all fees."""
        qty: dict[str, int] = {}
        cost: dict[str, Decimal] = {}
        buys = sells = wins = losses = 0
        gross = fees = Decimal(0)
        names: set[str] = set()
        for oid, q, price, comm, tax, at in sorted(state.fill_ids.values(), key=lambda f: f[5]):
            order, price = state.orders[oid], Decimal(str(price))
            fee = Decimal(str(comm)) + Decimal(str(tax))
            mine = kst_day(at) == today
            if order.side == "BUY":
                qty[order.symbol] = qty.get(order.symbol, 0) + q
                cost[order.symbol] = cost.get(order.symbol, Decimal(0)) + price * q
                if mine:
                    buys += 1
                    names.add(order.symbol)
                    fees += fee
                continue
            held = qty.get(order.symbol, 0)
            avg = cost.get(order.symbol, Decimal(0)) / held if held else price
            qty[order.symbol] = held - q
            cost[order.symbol] = avg * (held - q)
            if mine:
                sells += 1
                fees += fee
                made = (price - avg) * q
                gross += made
                wins, losses = (wins + 1, losses) if made - fee > 0 else (wins, losses + 1)
        if not buys and not sells:
            return None
        return (f"{len(names)}종목 {buys}회 매수·{sells}회 매도, {wins}승 {losses}패, "
                f"손익 {gross - fees:+,.0f}원 (수수료·세금 {fees:,.0f}원)")

    # ------------------------------------------------------------ limits and re-entry
    def _max_positions(self) -> int:
        return MAX_HELD

    def _daily_buys(self) -> int:
        return DAILY_BUYS

    def _buy_orders(self, state: State, today: date, symbol: str | None = None) -> int:
        ids = {f[0] for f in state.fill_ids.values()
               if state.orders[f[0]].side == "BUY" and kst_day(f[5]) == today
               and (symbol is None or state.orders[f[0]].symbol == symbol)}
        return len(ids)

    def _buys_today(self, state: State, today: date) -> int:
        return self._buy_orders(state, today)

    def _buy_token(self, symbol: str, today: date) -> str:
        n = self._buy_orders(self.ledger.state(), today, symbol)
        return f"{self.name}-buy-{symbol}-{today:%Y%m%d}-{n + 1}"

    def _sell_token(self, symbol: str, today: date) -> str:
        n = self._buy_orders(self.ledger.state(), today, symbol)
        return f"{self.name}-sell-{symbol}-{today:%Y%m%d}-{n}"

    def _last_sell(self, state: State, symbol: str, today: date) -> datetime | None:
        times = [f[5] for f in state.fill_ids.values()
                 if state.orders[f[0]].side == "SELL" and state.orders[f[0]].symbol == symbol
                 and kst_day(f[5]) == today]
        if not times:
            return None
        last = max(times)
        return last if isinstance(last, datetime) else datetime.fromisoformat(last)

    def _stopped_today(self, symbol: str, today: date) -> bool:
        if (today, symbol) in self._stops:
            return True
        return any(r["symbol"] == symbol and r["rule"] == "sell" and "손절" in r["text"]
                   and kst_day(r["at"]) == today for r in self._log.latest(5000))

    def _can_enter(self, symbol: str, today: date, now: datetime) -> bool:
        """No: held, full (3 held, 10 buys), stopped out today, still cooling down, or (d4/d5)
        bought once today already."""
        state = self.ledger.state()
        if state.held(symbol) or len(state.positions) >= MAX_HELD:
            return False
        if self._buy_orders(state, today) >= DAILY_BUYS:
            return False
        if self.name not in REENTRY:
            return self._buy_orders(state, today, symbol) == 0
        if self._stopped_today(symbol, today):
            return False
        last = self._last_sell(state, symbol, today)
        return last is None or now - last >= COOLDOWN

    # ------------------------------------------------------------ entry helpers
    def _try_buy(self, symbol: str, label: str, reason: str, today: date, now: datetime,
                 opened: datetime) -> bool:
        """Buy one name unless the day's rules say no. True when bought."""
        if not self._can_enter(symbol, today, now):
            return False
        before = self._buys_today(self.ledger.state(), today)
        try:
            self._buy(symbol, f"{label} {now:%H:%M}", reason, today, now, opened, PER_NAME)
        except _Wait as e:
            self._wait(today, symbol, str(e))
            return False
        return self._buys_today(self.ledger.state(), today) > before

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

    def _once_unlocked(self, key: str, today: date, make):
        """Like `_once`, but the step's lock is let go while `make()` runs (a slow outside
        call): a switch-off must not wait for it. The caller checks the account is still on."""
        if (key, today) in self._cache:
            return self._cache[(key, today)]
        try:
            self._lock.release()
        except RuntimeError:                    # not called from `step()`: nothing to let go
            return self._once(key, today, make)
        try:
            return self._once(key, today, make)
        finally:
            self._lock.acquire()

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
            if self._buys_today(self.ledger.state(), today) >= DAILY_BUYS:
                return
            if symbol in prices and self._can_enter(symbol, today, now):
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
        lo, hi = daystrat.shifted(daystrat.D1_WINDOW, opened.time())
        if not lo <= now.time() <= hi:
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
                   lambda s, cs, price: daystrat.d1_signal(cs, price, avg[s], opened.time()))

    # ------------------------------------------------------------ d3: big fall, rebound
    def _d3_list(self, today: date):
        def make():
            d = self.daily(today)
            asof = d.close.index[-1]
            found = daystrat.d3_candidates(d.close, d.volume, d.foreign, d.inst, asof)
            return [str(s) for s in found]
        return self._once("d3", today, make)

    def _entries_d3(self, settings, today: date, now: datetime, opened: datetime) -> None:
        lo, hi = daystrat.shifted(daystrat.D3_WINDOW, opened.time())
        if not lo <= now.time() <= hi:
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
            path = self.muse()
            m = morning.read_morning(path, today, self.valid)
            if m is None and not path.exists():
                self._record("", "read", f"뮤즈 로그 파일이 없습니다 ({path.name}): 지워졌는지 확인하세요")
            elif m is None:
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
        if now.time() > daystrat.shifted(daystrat.D4_WINDOW, opened.time())[1]:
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
            if prev is None:
                self._cache[key] = True
                self._record(symbol, "skip", f"{who} {n}번째: 전일 종가를 몰라 사지 않습니다")
                continue
            if not daystrat.d4_gap_ok(opening, prev):
                self._cache[key] = True
                self._record(symbol, "skip", f"{who} {n}번째: 시초가가 전일보다 5% 넘게 올라 "
                             "사지 않습니다")
                continue
            if self._try_buy(symbol, f"{who} {n}번째", reason, today, now, opened) \
                    or not self._can_enter(symbol, today, now):
                self._cache[key] = True     # bought, or no longer allowed: decided for the day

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
        got = self._once_unlocked("claude", today, make)
        settings, error = account.load(self.name)
        if error or not settings.on:            # switched off while Claude was thinking
            return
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
        lo, hi = daystrat.shifted(daystrat.D2_WINDOW, opened.time())
        if not lo <= now.time() <= hi:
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
