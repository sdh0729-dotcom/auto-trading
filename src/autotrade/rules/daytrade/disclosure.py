"""Disclosure-driven day-trade families (event-day opening-range breakout)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from autotrade.rules.daytrade._events import open_pairs
from autotrade.rules.daytrade.base import DAY_SYMBOL, IntradayRule
from autotrade.rules.daytrade.orb import orb_candidates
from autotrade.types import Panel


class DiscOpen(IntradayRule):
    """Opening-range breakout on the trading day after a `bundle` company filing; exits at
    the session exit. `stop` is an ATR14 multiple."""
    family = "disc_open"
    PARAM_KEYS = ("bundle", "or_minutes", "stop")

    @classmethod
    def grid(cls) -> list[dict]:
        return [{"bundle": b, "or_minutes": m, "stop": s}
                for b in ("bundle_a", "bundle_b", "positive") for m in (5, 15) for s in (0.5, 1.0)]

    def select(self, day_features: pd.DataFrame, daily: Panel,
               eligible: pd.DataFrame) -> pd.MultiIndex:
        stacked = eligible.stack()
        elig = stacked[stacked.astype(bool)].index.set_names(DAY_SYMBOL)
        return open_pairs(daily, self.params["bundle"]).intersection(elig)

    def candidates(self, symbol: str, bars: pd.DataFrame, days: pd.DatetimeIndex,
                   daily: Panel) -> pd.DataFrame:
        return orb_candidates(symbol, bars, days, daily, self.params["or_minutes"],
                              self.params["stop"], np.nan)
