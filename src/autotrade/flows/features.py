"""Features and label of the flow ranking model. A value dated t uses data through t only.

Prices and volumes of the bars are split-adjusted, flow quantities are not: flow ratios are
divided by totals of the same flow file, never by the bars' volume."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from autotrade.types import Panel

WINDOWS = (1, 5, 20, 60)
GROUPS = ("individual", "foreigner", "institution", "otherCorporation")
NET_COLUMNS = {
    "foreigner_net": "foreigner.netBuyVolume",
    "institution_net": "institution.netBuyVolume",
    "individual_net": "individual.netBuyVolume",
    "trust_net": "institution.breakdown.trust.netBuyVolume",
    "pension_net": "institution.breakdown.pensionFund.netBuyVolume",
    "pef_net": "institution.breakdown.privateEquityFund.netBuyVolume",
}
MIN_SHARE = 0.8                       # of a window that must be present (halts)

FEATURES_PRICE = (
    [f"ret_{n}" for n in (5, 20, 60, 120, 250)]
    + ["vol_20", "vol_60", "log_value_20", "volume_ratio"]
    + [f"sma_gap_{n}" for n in (20, 50, 150, 200)]
    + ["from_high_252", "from_low_252", "minervini", "weinstein2", "darvas", "oneil"])
FEATURES_FLOW = (
    [f"{name}_{w}" for name in NET_COLUMNS for w in WINDOWS]
    + [f"holding_chg_{w}" for w in (5, 20, 60)]
    + [f"program_net_{w}" for w in (1, 5, 20)]
    + [f"short_rate_{w}" for w in (5, 20, 60)])
SHORT_FEATURES = [f"short_rate_{w}" for w in (5, 20, 60)]


def _need(window: int) -> int:
    return math.ceil(window * MIN_SHARE)


def _stack(columns: dict[str, pd.DataFrame], mask: pd.DataFrame | None) -> pd.DataFrame:
    first = next(iter(columns.values()))
    dates, symbols = first.index, first.columns
    keep = np.ones(first.shape, dtype=bool) if mask is None else (
        mask.reindex(index=dates, columns=symbols, fill_value=False).to_numpy(dtype=bool))
    rows, cols = np.nonzero(keep)
    index = pd.MultiIndex.from_arrays([dates[rows], symbols[cols]], names=["date", "symbol"])
    return pd.DataFrame({name: frame.to_numpy(dtype=np.float32)[rows, cols]
                         for name, frame in columns.items()}, index=index)


def price_features(panel: Panel, mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """(date, symbol) rows, FEATURES_PRICE columns; `mask` limits the rows returned."""
    close, high, low, volume = panel.close, panel.high, panel.low, panel.volume
    out: dict[str, pd.DataFrame] = {}

    def roll(frame, n):
        return frame.rolling(n, min_periods=_need(n))

    def flag(condition: pd.DataFrame, *inputs: pd.DataFrame) -> pd.DataFrame:
        known = np.logical_and.reduce([x.notna().to_numpy() for x in inputs])
        return condition.astype(float).where(known)

    for n in (5, 20, 60, 120, 250):
        out[f"ret_{n}"] = close / close.shift(n) - 1
    daily = close.pct_change(fill_method=None)
    for n in (20, 60):
        out[f"vol_{n}"] = roll(daily, n).std()
    out["log_value_20"] = np.log(roll(close * volume, 20).mean().where(lambda x: x > 0))
    out["volume_ratio"] = roll(volume, 5).mean() / roll(volume, 60).mean().where(lambda x: x > 0)
    sma = {n: roll(close, n).mean() for n in (20, 50, 150, 200)}
    for n in (20, 50, 150, 200):
        out[f"sma_gap_{n}"] = close / sma[n] - 1
    high_252 = roll(high, 252).max()
    low_252 = roll(low, 252).min()
    out["from_high_252"] = close / high_252 - 1
    out["from_low_252"] = close / low_252 - 1

    # Minervini's trend template (8 conditions; relative strength = percentile of ret_250)
    rs = out["ret_250"].rank(axis=1, pct=True)
    rising = sma[200].shift(20)
    conditions = [
        (close > sma[150]) & (close > sma[200]),
        sma[150] > sma[200],
        sma[200] > rising,
        (sma[50] > sma[150]) & (sma[50] > sma[200]),
        close > sma[50],
        close >= 1.30 * low_252,
        close >= 0.75 * high_252,
        rs >= 0.7,
    ]
    count = sum(c.astype(float) for c in conditions)
    known = (close.notna() & rising.notna() & rs.notna() & high_252.notna()
             & sma[50].notna())
    out["minervini"] = count.where(known)
    # Weinstein stage 2: above a rising 150-day average
    earlier = sma[150].shift(20)
    out["weinstein2"] = flag((close > sma[150]) & (sma[150] > earlier), close, sma[150], earlier)
    # Darvas box: position in the prior 20 days' range
    top = roll(high, 20).max().shift(1)
    bottom = roll(low, 20).min().shift(1)
    out["darvas"] = (close - bottom) / (top - bottom).where(lambda x: x > 0)
    # O'Neil: a new 50-day high on at least 1.5x the usual volume
    prior_high = roll(high, 50).max().shift(1)
    usual = roll(volume, 50).mean().shift(1)
    out["oneil"] = flag((close > prior_high) & (volume >= 1.5 * usual), close, prior_high, usual)

    out = {name: out[name].where(close.notna()) for name in FEATURES_PRICE}
    return _stack(out, mask)


def flow_features(panel: Panel, flows: dict[str, pd.DataFrame],
                  mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """(date, symbol) rows, FEATURES_FLOW columns. A day without a record of the kind a
    feature reads is NaN: nothing is carried forward."""
    dates, symbols = panel.close.index, panel.close.columns
    values = np.full((len(FEATURES_FLOW), len(dates), len(symbols)), np.nan, dtype=np.float32)
    position = {name: i for i, name in enumerate(FEATURES_FLOW)}

    for j, symbol in enumerate(symbols):
        raw = flows.get(symbol)
        if raw is None:
            continue
        f = raw.reindex(dates)

        def column(name):
            return f[name] if name in f.columns else pd.Series(np.nan, index=dates)

        def put(name, series, present):
            values[position[name], :, j] = series.where(present).to_numpy(dtype=np.float32)

        total = sum(column(f"{g}.buyVolume") for g in GROUPS)
        investor_here = total.notna()

        def ratio(net: pd.Series, w: int) -> tuple[pd.Series, pd.Series]:
            both = net.notna() & total.notna()
            top = net.where(both).rolling(w, min_periods=_need(w)).sum()
            bottom = total.where(both).rolling(w, min_periods=_need(w)).sum()
            return top / bottom.where(bottom > 0), both & (total > 0 if w == 1 else both)

        for name, source in NET_COLUMNS.items():
            for w in WINDOWS:
                series, present = ratio(column(source), w)
                put(f"{name}_{w}", series, present)
        rate = column("foreignerHolding.holdingRate")
        for w in (5, 20, 60):
            put(f"holding_chg_{w}", rate - rate.shift(w), investor_here)
        program = column("program.nonArbitrage.netBuyVolume")
        for w in (1, 5, 20):
            series, present = ratio(program, w)
            put(f"program_net_{w}", series, present)
        short = column("shortSellingVolumeRate")
        for w in (5, 20, 60):
            put(f"short_rate_{w}", short.rolling(w, min_periods=_need(w)).mean(), short.notna())

    wide = {name: pd.DataFrame(values[i], index=dates, columns=symbols)
            for name, i in position.items()}
    return _stack(wide, mask)


def label(panel: Panel, eligible: pd.DataFrame, horizon: int) -> pd.Series:
    """Percentile (0..1], among the day's eligible symbols, of the return from the next open
    to the open `horizon` trading days after it. Rows whose return is unknown are left out."""
    open_ = panel.open
    future = open_.shift(-(horizon + 1)) / open_.shift(-1) - 1
    mask = eligible.reindex(index=future.index, columns=future.columns, fill_value=False)
    ranked = future.where(mask.astype(bool)).rank(axis=1, pct=True)
    out = ranked.stack().dropna()
    out.index.names = ["date", "symbol"]
    out.name = "label"
    return out
