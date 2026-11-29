from datetime import date

import numpy as np
import pandas as pd
import pytest

from autotrade.alloc import targets as tg
from tests.fixtures import make_panel


def _r(vals, cols=("A",)):
    idx = pd.bdate_range("2024-01-01", periods=len(vals))
    return pd.DataFrame({c: vals for c in cols}, index=idx)


def test_forward_rv_value():
    r = _r([0.0] * 3 + [0.01] * 5 + [0.0] * 2)
    y = tg.forward_rv(r, r.index[[2]], 5)
    assert y["A"].iloc[0] == pytest.approx(np.sqrt(0.0252))


def test_forward_rv_nan_on_gap():
    v = [0.0] * 3 + [0.01] * 5 + [0.0] * 2
    v[5] = np.nan
    r = _r(v)
    assert np.isnan(tg.forward_rv(r, r.index[[2]], 5)["A"].iloc[0])


def test_forward_rv_nan_past_data_end():
    r = _r([0.01] * 8)
    assert np.isnan(tg.forward_rv(r, r.index[[5]], 5)["A"].iloc[0])


def test_label_end():
    r = _r([0.01] * 8)
    le = tg.label_end(r.index, r.index[[1, 5]], 5)
    assert le.iloc[0] == r.index[6]
    assert pd.isna(le.iloc[1])


def test_purge_drops_crossing_anchor():
    idx = pd.bdate_range("2024-01-01", periods=12)
    anchors = idx[[2, 6, 9]]
    kept = tg.purge(anchors, idx, idx[8].date(), 5)
    assert list(kept) == [idx[2]]  # idx[6] ends at idx[11] > end; idx[9] runs past data


def test_weekly_anchors_last_day_of_week():
    idx = pd.DatetimeIndex(["2024-12-23", "2024-12-24", "2024-12-26", "2024-12-27",
                            "2024-12-30", "2024-12-31"])
    # Wed 12-25 missing; make Fri-less week: drop 12-27
    idx = idx.drop(pd.Timestamp("2024-12-27"))
    a = tg.weekly_anchors(idx)
    assert list(a) == [pd.Timestamp("2024-12-26"), pd.Timestamp("2024-12-31")]


def _setup():
    panel = make_panel(80, ["SPY", "A"], seed=1)
    r = np.log(panel.close).diff()
    return panel, r


def test_features_no_lookahead():
    panel, r = _setup()
    anchor = r.index[[60]]
    f1 = tg.features(r, panel, anchor)
    for df in (panel.open, panel.high, panel.low, panel.close, r):
        df.iloc[61:] = df.iloc[61:] * 1.7 + 0.3
    f2 = tg.features(r, panel, anchor)
    pd.testing.assert_frame_equal(f1, f2)


def test_features_values():
    panel, r = _setup()
    a = r.index[[70]]
    f = tg.features(r, panel, a)
    assert list(f.columns) == ["rv1", "rv5", "rv22", "parkinson22", "gk22", "mkt_rv22",
                               "mkt_ret63"]
    assert f.index.names == ["anchor", "symbol"]
    row = f.loc[(a[0], "A")]
    assert row["rv1"] == pytest.approx(np.sqrt(252) * abs(r["A"].iloc[70]))
    assert row["rv5"] == pytest.approx(np.sqrt(252 * (r["A"].iloc[66:71] ** 2).mean()))
    assert row["rv22"] == pytest.approx(np.sqrt(252 * (r["A"].iloc[49:71] ** 2).mean()))
    assert row["mkt_rv22"] == f.loc[(a[0], "SPY"), "rv22"]
    assert row["mkt_ret63"] == pytest.approx(r["SPY"].iloc[8:71].sum())
    hl = np.log(panel.high["A"] / panel.low["A"]).iloc[49:71]
    assert row["parkinson22"] == pytest.approx(np.sqrt(252 * (hl ** 2).mean() / (4 * np.log(2))))
    assert row["gk22"] > 0


def test_features_nan_in_window():
    panel, r = _setup()
    r.iloc[58, 1] = np.nan  # A
    f = tg.features(r, panel, r.index[[60]])
    assert np.isnan(f.loc[(r.index[60], "A"), "rv5"])
    assert not np.isnan(f.loc[(r.index[60], "SPY"), "rv5"])
