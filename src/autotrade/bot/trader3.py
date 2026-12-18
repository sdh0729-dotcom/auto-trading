"""AI-3's trader (spec 2026-12-10-ai3-account-design.md): Claude's checked plan, placed by code.

It reads the plan `lab bot plan` stored for the previous session (Claude is not called here),
and in the buying window sells what the plan sells, then buys what it buys, in its order, for
at most the plan's amount and never more than 2,000,000 won, three names a day, ten held. Every
limit is checked again here: the plan file is only a proposal that passed a first check.

Two sales are the code's own and run in every step, switched on or not, after an emergency
stop too: a holding worth 25% less than it cost, and a holding on its 30th session. There is
no automatic sale on the 20th session (that is Claude's call until the 30th). Everything else
(switching, the window, the drawdown stop on buying, missed days) is `AiTrader`'s."""
from __future__ import annotations

import json
from datetime import date
from decimal import Decimal

from autotrade.app.paper import feed
from autotrade.app.paper.auto import holding_due, lots, previous_session
from autotrade.app.paper.ledger import State, client_order_id_for
from autotrade.bot import account, paths
from autotrade.bot.trader import BUY_AFTER, BUY_FOR, MAX_POSITIONS, AiTrader, log

NAME = "ai3"
MAX_HOLD = 30                       # sessions: sold by code on the 30th
STOP_LOSS = Decimal("0.25")         # sold by code when worth this much less than it cost
NO_PLAN = "Claude 계획"


class Ai3Trader(AiTrader):
    def __init__(self, broker, ledger, client, session, clock, *, name: str = NAME, **kwargs):
        if name != NAME:
            raise ValueError("Ai3Trader trades the AI-3 account only")
        super().__init__(broker, ledger, client, session, clock, name=name, **kwargs)

    def _by_claude(self) -> bool:
        return True

    # ------------------------------------------------------------ the plan
    def _plan(self, today: date) -> dict | None:
        """The checked plan of the previous session, or None."""
        previous = previous_session(self.session, today)
        try:
            body = json.loads((paths.plans_dir() / f"{previous.isoformat()}.json")
                              .read_text(encoding="utf-8"))
            if (body["asof"] != previous.isoformat() or body["score_version"] != paths.VERSION
                    or body["plan_version"] != paths.PLAN_VERSION
                    or not isinstance(body["orders"], list)):
                return None
            return body
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _candidates(self, today: date) -> set[str] | None:
        """The previous session's model candidates (the score file), or None."""
        previous = previous_session(self.session, today)
        try:
            body = json.loads((paths.scores_dir() / f"{previous.isoformat()}.json")
                              .read_text(encoding="utf-8"))
            if body["asof"] != previous.isoformat() or body["version"] != paths.VERSION:
                return None
            return {str(r["symbol"]) for r in body["top"]}
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _ranking(self, today: date) -> list[dict] | None:
        plan = self._plan(today)
        candidates = self._candidates(today)
        if plan is None or candidates is None:
            previous = previous_session(self.session, today)
            self._wait(today, "", f"{previous:%m-%d} {NO_PLAN}이 없어 아직 사지 않았습니다")
            return None
        out = []
        for row in plan["orders"]:
            if not isinstance(row, dict) or row.get("action") != "buy":
                continue
            symbol, amount = str(row.get("symbol")), row.get("amount_won")
            if symbol not in candidates or not isinstance(amount, int) or amount <= 0:
                self._record(symbol[:20], "skip", "계획의 매수 줄이 후보·금액 확인을 통과하지 못했습니다")
                continue
            out.append({"symbol": symbol, "rank": len(out) + 1, "amount": amount,
                        "reason": str(row.get("reason", ""))})
        # The plan made room by selling: while a planned sale has not gone through and the
        # buys would not fit without it, wait (the day is not marked, the window still ends it)
        state = self.ledger.state()
        pending = [s for s in self._planned_sell_symbols(plan) if state.held(s)
                   and client_order_id_for(f"{self.name}-sell-{s}-{today:%Y%m%d}")
                   not in state.used_tokens]
        wanted = [r for r in out if not state.held(r["symbol"])]
        if pending and wanted and len(state.positions) + len(wanted) > MAX_POSITIONS:
            self._wait(today, "", "계획된 매도가 아직 끝나지 않아 자리가 날 때까지 사지 않았습니다")
            return None
        return out

    @staticmethod
    def _planned_sell_symbols(plan: dict) -> list[str]:
        return [str(r.get("symbol")) for r in plan["orders"]
                if isinstance(r, dict) and r.get("action") == "sell"]

    # ------------------------------------------------------------ selling
    def _sell_pass(self, state: State, today: date) -> None:
        self._forced_sells(state, today)
        self._planned_sells(today)

    def _forced_sells(self, state: State, today: date) -> None:
        opened = lots(state)
        held = sorted(state.positions)
        if not held:
            return
        quotes: dict[str, int] = {}
        try:
            quotes = feed.prices(self.client.get_prices(held), held)
        except Exception as e:                  # the 30th session is still sold
            log.info("AI-3 prices unavailable: %s", type(e).__name__)
        for symbol in held:
            position = state.positions[symbol]
            bought = opened[symbol][1] if symbol in opened else None
            if bought is not None and holding_due(self.session, bought, today, MAX_HOLD):
                self._sell_one(self.ledger.state(), symbol, today,
                               f"보유 상한 {MAX_HOLD}거래일 매도(코드)")
                continue
            price = quotes.get(symbol)
            if price is None or position.cost <= 0:
                continue
            if Decimal(price) * position.qty <= position.cost * (1 - STOP_LOSS):
                self._sell_one(self.ledger.state(), symbol, today,
                               f"원가 대비 {STOP_LOSS:.0%} 하락 손절(코드)")

    def _planned_sells(self, today: date) -> None:
        settings, error = account.load(self.name)
        if (error or not settings.on or settings.from_day is None
                or today < date.fromisoformat(settings.from_day)):
            return
        now, day = self.clock(), self.session.for_day(today)
        if not day.open + BUY_AFTER <= now < day.open + BUY_FOR:
            return
        plan = self._plan(today)
        if plan is None:
            return
        reasons = {str(r.get("symbol")): str(r.get("reason", "")) for r in plan["orders"]
                   if isinstance(r, dict) and r.get("action") == "sell"}
        for symbol in self._planned_sell_symbols(plan):
            row = {"reason": reasons.get(symbol, "")}
            state = self.ledger.state()
            if not state.held(symbol):
                continue
            self._sell_one(state, symbol, today, "Claude 매도",
                           f" — {str(row.get('reason', ''))[:200]}")
