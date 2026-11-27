"""Day-trade `_negf` variants: a price family that skips symbol-days after bad news.

`with_negative_filter_intraday(base)` returns a subclass of `base` (family `<base>_negf`,
same PARAM_KEYS, grid and `markets`, so rule ids carry the new family name and never collide
with the base's). `select` = the base's selection minus `negative_blocked(daily)`: no trade
on day d of a symbol with a direction -1 event signalled in the 2 daily rows before d (an
event signalled on d itself is not yet known at d's open). `day_features` / `candidates` are
the base's, so `needs_features()` is unchanged. Needs Panel.events (ValueError otherwise).
"""
from __future__ import annotations

import pandas as pd

from autotrade.rules.daytrade._events import negative_blocked
from autotrade.rules.daytrade.base import IntradayRule
from autotrade.types import Panel

NEGATIVE_LOOKBACK = 2


def with_negative_filter_intraday(base: type[IntradayRule]) -> type[IntradayRule]:
    def select(self, day_features: pd.DataFrame, daily: Panel,
               eligible: pd.DataFrame) -> pd.MultiIndex:
        if daily.events is None:
            raise ValueError(f"{self.family} rules need Panel.events")
        picked = base.select(self, day_features, daily, eligible)
        blocked = negative_blocked(daily, NEGATIVE_LOOKBACK)
        return picked[~picked.isin(blocked)]

    return type(f"{base.__name__}Negf", (base,),
                {"family": f"{base.family}_negf", "select": select,
                 "__doc__": f"{base.__name__} that skips symbol-days after negative events."})
