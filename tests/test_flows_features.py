"""Research loader (nothing after the cutoff) and point-in-time features. Tmp data root."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autotrade.data.store import save_daily, save_meta, write_parquet_atomic
from autotrade.flows import collect, data, features

DAYS = pd.bdate_range(end="2024-09-20", periods=400)      # runs past the cutoff
SYMBOLS = ["000001", "000002", "000003"]
GROUPS = ("individual", "foreigner", "institution", "otherCorporation")


def bars(seed: int, days=DAYS, price=10_000.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = price * np.exp(np.cumsum(rng.normal(0, 0.02, len(days))))
    open_ = close * (1 + rng.normal(0, 0.005, len(days)))
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.01,
                         "low": np.minimum(open_, close) * 0.99, "close": close,
                         "volume": rng.integers(1_000, 9_000, len(days)).astype(float)},
                        index=days)


def investor(seed: int, days=DAYS) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 100)
    out = {}
    for g in GROUPS:
        out[f"{g}.buyVolume"] = rng.integers(100, 500, len(days)).astype(float)
        out[f"{g}.netBuyVolume"] = rng.integers(-50, 50, len(days)).astype(float)
    for k in ("trust", "pensionFund", "privateEquityFund"):
        out[f"institution.breakdown.{k}.netBuyVolume"] = rng.integers(-9, 9, len(days)).astype(float)
    out["foreignerHolding.holdingRate"] = rng.random(len(days))
    out["cfd.buyBalanceRate"] = rng.random(len(days))
    return pd.DataFrame(out, index=pd.DatetimeIndex(days, name="date"))


def program(seed: int, days=DAYS) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 200)
    return pd.DataFrame({"nonArbitrage.netBuyVolume": rng.integers(-40, 40, len(days)).astype(float)},
                        index=pd.DatetimeIndex(days, name="date"))


def short(seed: int, days=DAYS) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 300)
    return pd.DataFrame({"shortSellingVolumeRate": rng.random(len(days))},
                        index=pd.DatetimeIndex(days, name="date"))


def write_flows(symbol: str, kind: str, df: pd.DataFrame) -> None:
    write_parquet_atomic(df, collect.flow_path(kind, symbol))


def write_all(symbols=SYMBOLS) -> None:
    meta = []
    for i, s in enumerate(symbols):
        save_daily("kr", s, bars(i))
        write_flows(s, "investor-trading", investor(i))
        write_flows(s, "program-trades", program(i))
        write_flows(s, "short-selling", short(i))
    for s in symbols:
        meta.append({"symbol": s, "name": s, "security_type": "STOCK", "product": "stock",
                     "is_common_share": True, "delisted": False, "source": "toss",
                     "market_board": "KOSPI"})
    save_daily("kr", "069500", bars(9))
    meta.append({"symbol": "069500", "name": "ETF", "security_type": "ETF", "product": "etf",
                 "is_common_share": True, "delisted": False, "source": "toss",
                 "market_board": "KOSPI"})
    save_meta("kr", pd.DataFrame(meta).set_index("symbol"))


def test_nothing_after_cutoff():
    write_all()
    panel, flows = data.load_research()
    cut = pd.Timestamp(data.CUTOFF)
    assert DAYS.max() > cut
    assert panel.close.index.max() <= cut
    assert panel.calendar.max() <= cut
    assert all(f.index.max() <= cut for f in flows.values())
    assert sorted(panel.symbols) == SYMBOLS                    # stocks only
    assert sorted(flows) == SYMBOLS
    assert "program.nonArbitrage.netBuyVolume" in flows["000001"]
    assert not [c for c in flows["000001"] if c.startswith("cfd")]


def test_features_ignore_future():
    write_all()
    panel, flows = data.load_research()
    t = panel.close.index[320]
    before_p = features.price_features(panel)
    before_f = features.flow_features(panel, flows)
    for frame in (panel.open, panel.high, panel.low, panel.close, panel.volume):
        frame.loc[frame.index > t] *= 3.0
    for f in flows.values():
        f.loc[f.index > t] *= 7.0
    after_p = features.price_features(panel)
    after_f = features.flow_features(panel, flows)
    for a, b in ((before_p, after_p), (before_f, after_f)):
        upto = a.index.get_level_values("date") <= t
        pd.testing.assert_frame_equal(a[upto], b[upto])
    assert list(before_p.columns) == features.FEATURES_PRICE
    assert list(before_f.columns) == features.FEATURES_FLOW
    assert before_p.loc[(t, "000001")].notna().all()
    assert before_f.loc[(t, "000001")].notna().all()


def test_flow_ratio_uses_flow_totals():
    write_all()
    panel, flows = data.load_research()
    before = features.flow_features(panel, flows)
    panel.volume.loc[:, :] *= 10.0                             # e.g. split-adjusted bars
    pd.testing.assert_frame_equal(before, features.flow_features(panel, flows))
    t, f = panel.close.index[300], flows["000002"]
    window = f.loc[:t].tail(5)
    total = window[[f"{g}.buyVolume" for g in GROUPS]].sum().sum()
    expected = window["foreigner.netBuyVolume"].sum() / total
    assert before.loc[(t, "000002"), "foreigner_net_5"] == pytest.approx(expected)


def test_zero_total_is_nan():
    write_all()
    panel, flows = data.load_research()
    t = panel.close.index[300]
    for g in GROUPS:
        flows["000001"].loc[t, f"{g}.buyVolume"] = 0.0
    got = features.flow_features(panel, flows).loc[(t, "000001")]
    assert np.isnan(got["foreigner_net_1"]) and np.isnan(got["program_net_1"])
    assert not np.isinf(got.to_numpy(dtype=float)).any()


def test_missing_flow_day_is_nan():
    write_all()
    panel, flows = data.load_research()
    t = panel.close.index[300]
    flows["000001"] = flows["000001"].drop(t)
    del flows["000003"]
    got = features.flow_features(panel, flows)
    assert got.loc[(t, "000001")].isna().all()                 # not carried forward
    assert got.loc[(t, "000003")].isna().all()
    assert got.loc[(t, "000002")].notna().all()


def test_label_is_next_open_rank():
    write_all()
    panel, _ = data.load_research()
    mask = pd.DataFrame(True, index=panel.close.index, columns=panel.close.columns)
    y = features.label(panel, mask, 5)
    i = 100
    t = panel.open.index[i]
    ret = panel.open.iloc[i + 6] / panel.open.iloc[i + 1] - 1
    pd.testing.assert_series_equal(y.loc[t].sort_index(), ret.rank(pct=True).sort_index(),
                                   check_names=False)
    assert panel.open.index[-6] not in y.index.get_level_values("date")


def test_eligible_has_no_etf_and_keeps_cheap_stocks():
    write_all()
    save_daily("kr", "000001", bars(0, price=3_000.0))         # 5 won tick: above 0.1%
    save_daily("kr", "000002", bars(1))
    collect.flow_path("investor-trading", "000002").unlink()   # e.g. delisted
    panel, _ = data.load_research()
    t = panel.close.index[-1]
    listed = data.eligible(panel)
    full = data.eligible(panel, listed_only=False)
    assert "069500" not in listed.columns
    assert bool(listed.at[t, "000001"]) and not bool(listed.at[t, "000002"])
    assert bool(full.at[t, "000002"])
