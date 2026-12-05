"""What the flow model research reads. `load_research` returns nothing dated after CUTOFF: the
days after it are the Korean swing pocket's sealed period. Only the live score of the AI paper
account asks `load` for later days."""
from __future__ import annotations

from dataclasses import replace
from datetime import date

import pandas as pd

from autotrade.config import load_lab, load_market_raw, load_pocket
from autotrade.data.store import load_meta, load_panel, stored_symbols
from autotrade.flows import collect
from autotrade.types import Panel
from autotrade.universe.build import eligible_mask

CUTOFF = date(2024, 9, 5)
BOARDS = ("KOSPI", "KOSDAQ")
PROGRAM_PREFIX = "program."


def stock_symbols() -> list[str]:
    """Stored common shares of KOSPI and KOSDAQ, delisted ones included."""
    meta = load_meta("kr")
    keep = meta[meta["market_board"].isin(BOARDS) & (meta["security_type"] == "STOCK")
                & (meta["is_common_share"] == True)]          # noqa: E712
    have = set(stored_symbols("kr"))
    return sorted(str(s) for s in keep.index if str(s) in have)


def _read_flows(symbol: str, until: date = CUTOFF) -> pd.DataFrame | None:
    """The kinds of one symbol side by side (a day a kind lacks stays NaN); None without
    investor data, which every flow feature but the short ones needs."""
    parts = []
    for kind in collect.KINDS:
        path = collect.flow_path(kind, symbol)
        if not path.exists():
            if kind == "investor-trading":
                return None
            continue
        df = pd.read_parquet(path)
        df = df.loc[df.index <= pd.Timestamp(until)]
        df = df.drop(columns=[c for c in df.columns if c == "updatedAt" or c.startswith("cfd")])
        if kind == "program-trades":
            df = df.add_prefix(PROGRAM_PREFIX)
        parts.append(df)
    out = pd.concat(parts, axis=1).sort_index()
    return out if len(out) else None


def load(symbols: list[str] | None = None,
         until: date = CUTOFF) -> tuple[Panel, dict[str, pd.DataFrame]]:
    """Prices from the signal warm-up start and flows, both through `until`."""
    symbols = stock_symbols() if symbols is None else list(symbols)
    panel = load_panel("kr", symbols, load_lab().history_start, until)
    if panel.calendar is not None:
        panel = replace(panel, calendar=panel.calendar[panel.calendar <= pd.Timestamp(until)])
    flows = {}
    for symbol in panel.symbols:
        frame = _read_flows(symbol, until)
        if frame is not None:
            flows[symbol] = frame
    return panel, flows


def load_research(symbols: list[str] | None = None) -> tuple[Panel, dict[str, pd.DataFrame]]:
    """Prices and flows through CUTOFF."""
    return load(symbols, CUTOFF)


def eligible(panel: Panel, listed_only: bool = True) -> pd.DataFrame:
    """Point-in-time universe (date x symbol). Unlike the swing screen the tick-cost filter is
    off (costs already charge one tick) and no ETF is added. `listed_only` also drops the
    symbols without flow data (delisted ones have none)."""
    market = replace(load_market_raw("kr"), max_tick_cost_pct=None, always_include=[])
    lab = load_lab()
    stocks = panel.meta["product"].reindex(panel.close.columns).eq("stock")
    columns = stocks.index[stocks.to_numpy()]
    index = panel.close.index
    part = panel.slice(lab.swing_start, index.max())
    part = replace(part, open=part.open[columns], high=part.high[columns],
                   low=part.low[columns], close=part.close[columns],
                   volume=part.volume[columns], meta=part.meta.reindex(columns))
    mask = eligible_mask(part, market, load_pocket("swing"), lab, "paper", usd_krw=0.0)
    mask = mask.reindex(index=index, columns=columns, fill_value=False).astype(bool)
    if listed_only:
        have = [s for s in columns if collect.flow_path("investor-trading", s).exists()]
        mask.loc[:, ~mask.columns.isin(have)] = False
    return mask
