"""A cash account that buys the best-scored symbols at the next open.

Not `sizing.run_portfolio`: that one may hold a symbol twice. Per day: exits at the open
(gap_stop / target / max_hold), entries at the open (scores of the day before), then (bracket)
intraday stop before target. A halted symbol is sold at its next open; one without any later
price at its last close (data_end); what is left on the last day at that close (period_end).
Daily bars cannot order a day's high and low, so a day reaching both counts as the stop."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd

from autotrade.costs import CostModel
from autotrade.sizing.portfolio import FILL_COLUMNS, SKIP_COLUMNS, PortfolioResult
from autotrade.types import Panel

STOP_PCT = 0.03
TARGET_PCT = 0.06


@dataclass(frozen=True)
class Account:
    capital: float
    slots: int
    max_per_name: float             # won spent on one position, costs included (not compounded)
    max_price: float | None         # per share; on split-adjusted prices
    max_buys_per_day: int | None = None   # filled entries a day; None = only the slots limit


SIGNAL = Account(5_000_000, 10, 500_000, None)
SMALL = Account(100_000, 2, 50_000, 50_000)


def run(scores: pd.Series, panel: Panel, costs: CostModel, account: Account, horizon: int,
        exit: Literal["time", "bracket"], end: date | None = None,
        stop: float = STOP_PCT, target: float = TARGET_PCT,
        sell_signal: pd.DataFrame | None = None) -> PortfolioResult:
    """`scores`: (date, symbol) -> score. Trading starts the day after the first score and
    stops on `end` (default: the panel's last day). `sell_signal`: date x symbol; a True on a
    held symbol's day sells it at the next open that exists."""
    if exit not in ("time", "bracket"):
        raise ValueError(f"exit must be 'time' or 'bracket', got {exit!r}")
    dates = panel.close.index
    if end is not None:
        dates = dates[dates <= pd.Timestamp(end)]
    column = {s: j for j, s in enumerate(panel.close.columns)}
    n = len(dates)
    opens, highs, lows, closes = (f.to_numpy(dtype=float)[:n] for f in
                                  (panel.open, panel.high, panel.low, panel.close))
    leave = (None if sell_signal is None else
             sell_signal.reindex(index=dates, columns=panel.close.columns,
                                 fill_value=False).to_numpy(dtype=bool))
    last_close = pd.DataFrame(closes).ffill().to_numpy()
    present = ~np.isnan(closes)
    last_bar = np.where(present.any(axis=0), n - 1 - np.argmax(present[::-1], axis=0), -1)

    ranked: dict[int, list[tuple[float, str]]] = {}
    for (day, symbol), score in scores.dropna().items():
        i = dates.searchsorted(day)
        if i < n - 1 and dates[i] == day and symbol in column:
            ranked.setdefault(i + 1, []).append((float(score), symbol))
    if not ranked:
        return PortfolioResult(pd.Series(dtype=float, name="equity",
                                         index=pd.DatetimeIndex([], name="date")),
                               pd.DataFrame(columns=FILL_COLUMNS),
                               pd.DataFrame(columns=SKIP_COLUMNS))

    cash = float(account.capital)
    held: dict[str, dict] = {}
    fills: list[dict] = []
    skipped: list[dict] = []
    equity: list[float] = []
    first = min(ranked)

    def sell(symbol: str, i: int, price: float, reason: str) -> None:
        nonlocal cash
        pos = held.pop(symbol)
        proceeds = costs.fill_cash(symbol, "sell", pos["qty"], price)
        cash += proceeds
        pnl = proceeds - pos["cost"]
        fills.append({"symbol": symbol, "entry_date": dates[pos["i"]],
                      "entry_price": pos["price"], "exit_date": dates[i], "exit_price": price,
                      "exit_reason": reason, "stop_pct": stop, "confidence": pos["score"],
                      "qty": pos["qty"], "net_pnl": pnl,
                      "net_r": pnl / (pos["qty"] * pos["price"] * stop)})

    for i in range(first, n):
        sold: set[str] = set()
        for symbol, pos in list(held.items()):
            if leave is not None and i - 1 >= pos["i"] and leave[i - 1, column[symbol]]:
                pos["leaving"] = True                # kept over days without a price
            price = opens[i, column[symbol]]
            if math.isnan(price):
                continue
            if exit == "bracket" and price <= pos["price"] * (1 - stop):
                reason = "gap_stop"
            elif exit == "bracket" and price >= pos["price"] * (1 + target):
                reason = "target"
            elif pos.get("leaving"):
                reason = "signal"
            elif i >= pos["i"] + horizon:
                reason = "max_hold"
            else:
                continue
            sell(symbol, i, price, reason)
            sold.add(symbol)

        bought = 0
        for score, symbol in sorted(ranked.get(i, []), key=lambda x: (-x[0], x[1])):
            if len(held) >= account.slots:
                break
            if symbol in held or symbol in sold:
                continue
            if account.max_buys_per_day is not None and bought >= account.max_buys_per_day:
                # the first candidate the daily cap kept out (one row per capped day)
                skipped.append({"symbol": symbol, "entry_date": dates[i],
                                "entry_price": opens[i, column[symbol]], "confidence": score,
                                "reason": "daily_cap"})
                break
            price = opens[i, column[symbol]]
            reason = None
            qty = 0
            if math.isnan(price):
                reason = "no_price"
            elif account.max_price is not None and price > account.max_price:
                reason = "price"
            else:
                unit = costs.fill_cash(symbol, "buy", 1, price)
                qty = math.floor(min(account.max_per_name, cash) / unit)
                if qty < 1:
                    reason = "too_small"
            if reason:
                skipped.append({"symbol": symbol, "entry_date": dates[i], "entry_price": price,
                                "confidence": score, "reason": reason})
                continue
            cost = costs.fill_cash(symbol, "buy", qty, price)
            cash -= cost
            held[symbol] = {"i": i, "price": price, "qty": qty, "cost": cost, "score": score}
            bought += 1

        for symbol, pos in list(held.items()):
            j = column[symbol]
            if exit == "bracket":
                low_level = pos["price"] * (1 - stop)
                high_level = pos["price"] * (1 + target)
                if lows[i, j] <= low_level:            # NaN (halt) compares False
                    sell(symbol, i, low_level, "stop")
                    continue
                if highs[i, j] >= high_level:
                    sell(symbol, i, high_level, "target")
                    continue
            if i >= last_bar[j] and i < n - 1:
                sell(symbol, i, last_close[i, j], "data_end")
            elif i == n - 1:
                sell(symbol, i, last_close[i, j],
                     "period_end" if present[i, j] else "data_end")

        equity.append(cash + sum(p["qty"] * last_close[i, column[s]] for s, p in held.items()))

    series = pd.Series(equity, index=pd.DatetimeIndex(dates[first:n], name="date"),
                       name="equity")
    return PortfolioResult(series, pd.DataFrame(fills, columns=FILL_COLUMNS),
                           pd.DataFrame(skipped, columns=SKIP_COLUMNS))
