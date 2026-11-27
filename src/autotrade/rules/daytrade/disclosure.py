"""Disclosure-driven day-trade families (event-day opening-range breakout)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from autotrade.rules.daytrade._bars import _continuous_end, _session_days
from autotrade.rules.daytrade._events import intraday_times, open_pairs
from autotrade.rules.daytrade.base import DAY_SYMBOL, IntradayRule, candidate_frame, empty_candidates
from autotrade.rules.daytrade.orb import _MAX_STOP_PCT, _prior_atr, orb_candidates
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


_TIMES_CACHE: dict = {}


def _times_cached(daily: Panel, bundle: str) -> pd.Series:
    """`intraday_times` once per (events frame, bundle): `candidates` runs per symbol and grid
    point, the groupby spans the whole event table. Keyed on the frame's identity and length
    and holding the frame itself so its id cannot be reused while the entry lives."""
    ev = daily.events
    key = (id(ev), len(ev), bundle)
    hit = _TIMES_CACHE.get(key)
    if hit is None or hit[0] is not ev:
        if len(_TIMES_CACHE) >= 8:
            _TIMES_CACHE.clear()
        hit = _TIMES_CACHE[key] = (ev, intraday_times(daily, bundle))
    return hit[1]


class DiscIntraday(IntradayRule):
    """Breakout after a positive filing accepted DURING the regular session: the level is the
    high of the last `window` minutes up to the filing's bar (end stamp = acceptance ceiled to
    the minute); the signal is the first later bar, wholly after the filing, whose high
    exceeds it. `stop` is an ATR14 multiple; exits at the session exit."""
    family = "disc_intraday"
    PARAM_KEYS = ("bundle", "window", "stop")
    markets = ("us",)

    @classmethod
    def grid(cls) -> list[dict]:
        return [{"bundle": b, "window": w, "stop": s}
                for b in ("bundle_a", "bundle_b", "positive") for w in (5, 15) for s in (0.5, 1.0)]

    def select(self, day_features: pd.DataFrame, daily: Panel,
               eligible: pd.DataFrame) -> pd.MultiIndex:
        stacked = eligible.stack()
        elig = stacked[stacked.astype(bool)].index.set_names(DAY_SYMBOL)
        return intraday_times(daily, self.params["bundle"]).index.intersection(elig)

    def candidates(self, symbol: str, bars: pd.DataFrame, days: pd.DatetimeIndex,
                   daily: Panel) -> pd.DataFrame:
        if bars.empty or not len(days):
            return empty_candidates()
        times = _times_cached(daily, self.params["bundle"])
        atr_s = _prior_atr(daily, symbol)
        want = set(pd.DatetimeIndex(days))
        window = pd.Timedelta(minutes=self.params["window"])
        minute = pd.Timedelta(minutes=1)
        rows = []
        for d, db, sess in _session_days(bars):
            if d not in want or (d, symbol) not in times.index:
                continue
            a = times.loc[(d, symbol)].tz_convert(bars.index.tz)
            # full timestamps: the filing may be keyed to a day whose session it missed
            if not (sess["open"] < a < _continuous_end(sess)):
                continue
            atr_d = atr_s.get(d, np.nan)
            if not np.isfinite(atr_d):
                continue
            a_end = a.ceil("min")
            win = db[(db.index > max(sess["open"], a_end - window)) & (db.index <= a_end)]
            if win.empty:
                continue
            level = float(win["high"].max())
            stop_pct = min(self.params["stop"] * atr_d / level, _MAX_STOP_PCT)
            if not stop_pct > 0:
                continue
            later = db[db.index >= a_end + minute]
            hit = later.index[(later["high"] > level).to_numpy()]
            if not len(hit):
                continue
            rows.append({"day": d, "signal_ts": hit[0], "stop_pct": stop_pct,
                         "target_pct": np.nan, "exit_ts": pd.NaT, "confidence": 1.0})
        return candidate_frame(rows)
