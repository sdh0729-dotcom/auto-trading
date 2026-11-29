from __future__ import annotations

import pandas as pd

from autotrade.alloc.config import AllocConfig
from autotrade.types import Panel

MIN_ADV_ROWS = 20


def stock_universe(panel: Panel, meta: pd.DataFrame, cfg: AllocConfig) -> pd.DataFrame:
    """Top `n_stocks` common stocks by mean dollar volume over the `adv_days` rows strictly
    before each calendar quarter's first trading day. Index = quarter starts, column
    `symbols`. Symbols with fewer than 20 observed rows in the window are not eligible."""
    idx = panel.close.index
    ok = meta.index[(meta["product"] == "stock") & (meta["is_common_share"].astype(bool))]
    cols = [s for s in panel.close.columns if s in set(ok)]
    dollar = (panel.close[cols] * panel.volume[cols])
    quarters = pd.Series(idx.to_period("Q"), index=idx)
    starts = idx[~quarters.duplicated().to_numpy()]
    rows = {}
    for d in starts:
        pos = idx.get_loc(d)
        win = dollar.iloc[max(0, pos - cfg.adv_days):pos]
        n = win.notna().sum()
        adv = win.mean()[n >= MIN_ADV_ROWS].dropna()
        top = adv.sort_values(ascending=False, kind="stable").head(cfg.n_stocks)
        rows[d] = list(top.index)
    out = pd.DataFrame({"symbols": pd.Series(rows, dtype=object)})
    out.index.name = "date"
    return out


def assets_on(date, universe: pd.DataFrame, cfg: AllocConfig, with_stocks: bool) -> list[str]:
    """The ETFs plus (if with_stocks) the stock list of the latest quarter start <= date.
    Cash is never included."""
    assets = list(cfg.etfs)
    if with_stocks and len(universe):
        prior = universe.index[universe.index <= pd.Timestamp(date)]
        if len(prior):
            assets += [s for s in universe.loc[prior[-1], "symbols"] if s not in assets]
    return assets
