from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from autotrade import pipeline
from autotrade.study import overlay, seven
from tests.fixtures import make_panel


def _scores(rows: dict[tuple[str, str], float]) -> pd.Series:
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp(d), s) for d, s in rows],
                                    names=["date", "symbol"])
    return pd.Series(list(rows.values()), index=idx, name="score")


# ---------------------------------------------------------------- lookups and ranks
def test_lookup_reads_the_right_cell_and_refuses_missing_rows():
    frame = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=["A", "B"],
                         index=pd.to_datetime(["2021-01-04", "2021-01-05"]))
    s = _scores({("2021-01-05", "A"): 0.0, ("2021-01-04", "B"): 0.0})
    assert list(overlay.lookup(frame, s.index)) == [3.0, 2.0]
    with pytest.raises(ValueError):
        overlay.lookup(frame, _scores({("2021-01-06", "A"): 0.0}).index)
    with pytest.raises(ValueError):
        overlay.lookup(frame, _scores({("2021-01-04", "C"): 0.0}).index)


def test_centred_rank_is_within_universe_and_centred():
    frame = pd.DataFrame([[1.0, 2.0, 3.0, 9.0]], columns=list("ABCD"),
                         index=pd.to_datetime(["2021-01-04"]))
    mask = pd.DataFrame([[True, True, True, False]], columns=list("ABCD"), index=frame.index)
    r = overlay.centred_rank(frame, mask).iloc[0]
    assert r["A"] == pytest.approx(1 / 3 - 0.5) and r["C"] == pytest.approx(0.5)
    assert math.isnan(r["D"])


def test_weighted_treats_missing_part_as_zero_only_when_another_is_known():
    idx = pd.to_datetime(["2021-01-04"])
    a = pd.DataFrame([[1.0, np.nan]], columns=["A", "B"], index=idx)
    b = pd.DataFrame([[np.nan, np.nan]], columns=["A", "B"], index=idx)
    out = overlay.weighted({"a": a, "b": b}, {"a": 0.5, "b": 0.5})
    assert out.iloc[0, 0] == 0.5 and math.isnan(out.iloc[0, 1])


def test_ic_weights():
    assert overlay.ic_weights({"a": 0.03, "b": -0.01, "c": 0.01}) == pytest.approx(
        {"a": 0.75, "b": 0.0, "c": 0.25})
    assert overlay.ic_weights({"a": -0.03, "b": float("nan")}) is None


def test_ic_last_day_keeps_the_forward_return_inside():
    dates = pd.bdate_range("2021-01-01", periods=100)
    last = overlay.ic_last_day(dates, dates[79].date(), horizon=20)
    i = dates.get_loc(pd.Timestamp(last))
    assert i + 1 + 20 == 79                       # its t+1+h open is the window's last day


def test_train_ics_sign():
    dates = pd.bdate_range("2021-01-01", periods=30)
    cols = [f"S{i}" for i in range(12)]
    rng = np.random.default_rng(0)
    fwd = pd.DataFrame(rng.normal(size=(30, 12)), index=dates, columns=cols)
    mask = pd.DataFrame(True, index=dates, columns=cols)
    ics = overlay.train_ics({"good": fwd, "bad": -fwd}, fwd, mask, dates[0].date(),
                            dates[-1].date())
    assert ics["good"] == pytest.approx(1.0) and ics["bad"] == pytest.approx(-1.0)


# ---------------------------------------------------------------- variant definitions
def _day(values: dict[str, float], day="2021-01-04") -> pd.Series:
    return _scores({(day, s): v for s, v in values.items()})


def test_top_k_keeps_the_best_rows_of_each_day():
    s = pd.concat([_day({"A": 3, "B": 2, "C": 1}), _day({"A": 1, "B": 5, "C": 4}, "2021-01-05")])
    top = overlay.top_k(s, 2)
    assert set(top.index) == {(pd.Timestamp("2021-01-04"), "A"), (pd.Timestamp("2021-01-04"), "B"),
                              (pd.Timestamp("2021-01-05"), "B"), (pd.Timestamp("2021-01-05"), "C")}


def test_rerank_keeps_order_with_no_bonus_and_lets_bonus_reorder():
    s = _day({"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.1})
    bonus = _day({"A": -0.5, "B": 0.0, "C": 0.5, "D": 0.5})
    plain = overlay.rerank(s, bonus * 0, 1.0, k=3)
    assert list(plain.sort_values(ascending=False).index.get_level_values(1)) == ["A", "B", "C"]
    moved = overlay.rerank(s, bonus, 2.0, k=3)
    assert list(moved.sort_values(ascending=False).index.get_level_values(1)) == ["C", "B", "A"]
    assert "D" not in moved.index.get_level_values(1)          # outside the top 3 stays out
    small = overlay.rerank(s, bonus, 0.25, k=3)                # a small lambda only nudges
    assert small.idxmax()[1] == "A"


def test_blend_keeps_every_row_and_order_without_bonus():
    s = _day({"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.1})
    plain = overlay.blend(s, s * 0, 1.0)
    assert len(plain) == 4
    assert list(plain.sort_values(ascending=False).index.get_level_values(1)) == list("ABCD")
    moved = overlay.blend(s, _day({"D": 0.5}), 1.0)            # D: 0.25 + 0.5 beats B (0.75)?
    assert moved.loc[(pd.Timestamp("2021-01-04"), "D")] == pytest.approx(0.75)
    assert moved.idxmax()[1] == "A"
    a, b = overlay.random_blend(s, 0.1, 2), overlay.random_blend(s, 0.1, 2)
    pd.testing.assert_series_equal(a, b)
    assert (a - plain).abs().max() <= 0.05 + 1e-12


def test_rerank_missing_bonus_counts_zero():
    s = _day({"A": 0.9, "B": 0.8})
    out = overlay.rerank(s, _day({"B": 1.0}), 1.0, k=2)
    assert out.idxmax()[1] == "B"
    assert out.loc[(pd.Timestamp("2021-01-04"), "A")] == pytest.approx(1.0)


def test_drop_removes_flagged_rows_only():
    s = _day({"A": 3, "B": 2, "C": 1})
    out = overlay.drop(s, _day({"A": True, "B": False}).astype(bool))
    assert list(out.index.get_level_values(1)) == ["B", "C"]
    assert list(out) == [2, 1]


def test_random_nulls_are_seeded_and_shaped():
    s = _day({c: float(i) for i, c in enumerate("ABCDEFGH")})
    a, b = overlay.random_rerank(s, 3, k=4), overlay.random_rerank(s, 3, k=4)
    pd.testing.assert_series_equal(a, b)
    assert set(a.index.get_level_values(1)) == set("EFGH")
    assert 0 < len(overlay.random_drop(s, 0.5, 1)) < len(s)


def test_reversal_states_are_seven_states():
    panel = make_panel(120, ["A", "B"], seed=3)
    raw = seven.raw_frames(panel)
    sig = seven.signal_frames(panel)
    st = overlay.reversal_states(raw)
    for k in overlay.REVERSAL:
        pd.testing.assert_frame_equal(st[k], sig[k])
    vals = overlay.reversal_values(raw)
    t = 100
    assert vals["rsi"].iloc[t, 0] == -raw["rsi"].iloc[t, 0]
    ma = overlay.ma_reversed(raw)
    assert ma["ma20_60"].iloc[t, 0] == pytest.approx(-(raw["ma20"].iloc[t, 0]
                                                       / raw["ma60"].iloc[t, 0] - 1))


def test_bonus_frames_have_no_lookahead():
    panel = make_panel(160, ["A", "B", "C"], seed=8)
    mask = pd.DataFrame(True, index=panel.close.index, columns=panel.close.columns)

    def frames(p):
        raw = seven.raw_frames(p)
        parts = {k: overlay.centred_rank(f, mask) for k, f in overlay.reversal_values(raw).items()}
        ma = {k: overlay.centred_rank(f, mask) for k, f in overlay.ma_reversed(raw).items()}
        st = overlay.reversal_states(raw)
        w = {k: 1 / 3 for k in overlay.REVERSAL}
        return (overlay.weighted(parts, w), overlay.weighted(ma, {"ma5_20": .5, "ma20_60": .5}),
                overlay.weighted(st, w))

    full = frames(panel)
    later = make_panel(160, ["A", "B", "C"], seed=8)
    later.close.iloc[120:, :] *= 2.5
    later.high.iloc[120:, :] *= 3
    later.volume.iloc[120:, :] *= 4
    changed = frames(later)
    for a, b in zip(full, changed):
        pd.testing.assert_frame_equal(a.iloc[:120], b.iloc[:120])


def test_extra_features_values_and_no_lookahead():
    panel = make_panel(150, ["A", "B"], seed=9)
    mask = pd.DataFrame(True, index=panel.close.index, columns=panel.close.columns)
    seven_x = overlay.extra_features(panel, mask, "seven")
    short_x = overlay.extra_features(panel, mask, "short")
    assert tuple(seven_x.columns) == overlay.SEVEN_FEATURES
    assert tuple(short_x.columns) == overlay.SHORT_FEATURES
    raw = seven.raw_frames(panel)
    day, t = panel.close.index[100], 100
    assert seven_x.loc[(day, "A"), "s7_rsi"] == pytest.approx(raw["rsi"]["A"].iloc[t], rel=1e-6)
    c = panel.close["B"]
    assert short_x.loc[(day, "B"), "ret_3"] == pytest.approx(c.iloc[t] / c.iloc[t - 3] - 1,
                                                             rel=1e-6)
    later = make_panel(150, ["A", "B"], seed=9)
    later.close.iloc[110:, :] *= 2
    later.volume.iloc[110:, :] *= 3
    for kind in ("seven", "short", "rsweak"):
        a = overlay.extra_features(panel, mask, kind)
        b = overlay.extra_features(later, mask, kind)
        early = a.index.get_level_values("date") < panel.close.index[110]
        pd.testing.assert_frame_equal(a[early], b[early])


def test_surge_flags_the_top_share_of_five_day_returns():
    dates = pd.bdate_range("2021-01-01", periods=7)
    cols = list("ABCDEFGHIJ")
    close = pd.DataFrame(100.0, index=dates, columns=cols)
    close.iloc[6] = [100 + i for i in range(10)]              # J rose most, then I
    mask = pd.DataFrame(True, index=dates, columns=cols)
    mask.loc[:, "J"] = False                                  # outside the universe
    flag = overlay.surge(close, mask, 0.2)
    assert list(flag.iloc[6][flag.iloc[6]].index) == ["H", "I"]
    assert not flag.iloc[:5].any().any()                      # no 5-day return yet


def test_pick_excess_averages_the_top_rows():
    days = pd.to_datetime(["2021-01-04", "2021-01-05"])
    fwd = pd.DataFrame([[0.1, 0.2, 0.3], [0.0, np.nan, 0.6]], index=days, columns=list("ABC"))
    s = pd.concat([_day({"A": 3, "B": 2, "C": 1}), _day({"A": 1, "B": 9, "C": 5}, "2021-01-05")])
    got = overlay.pick_excess(s, fwd, n=2)
    assert got.iloc[0] == pytest.approx(0.15)
    assert got.iloc[1] == pytest.approx(0.6)                  # B unknown is skipped


def test_offset_scores_starts_later():
    s = pd.concat([_day({"A": 1}, d) for d in ("2021-01-04", "2021-01-05", "2021-01-06")])
    dates = pd.bdate_range("2021-01-04", periods=3)
    got = overlay.offset_scores(s, dates, dates[0].date(), 1)
    assert list(got.index.get_level_values("date")) == list(dates[1:])


# ---------------------------------------------------------------- statistics and the log
def test_diff_stats():
    a = pd.Series([0.01, 0.02, 0.03, 0.00])
    b = pd.Series([0.0, 0.0, 0.0, 0.0])
    d = overlay.diff_stats(a, b, nw_lag=0)
    se = np.std([0.01, 0.02, 0.03, 0.0], ddof=1) / 2
    assert d["t"] == pytest.approx(0.015 / se)
    assert d["lo"] == pytest.approx((0.015 - 1.96 * se) * 252)
    assert d["annual_diff"] == pytest.approx(0.015 * 252)


def test_holm_and_bh():
    out = overlay.holm_bh({"a": 3.5, "b": 2.2, "c": 0.5})
    assert out["a"]["holm_pass"] and not out["b"]["holm_pass"] and not out["c"]["holm_pass"]
    assert out["a"]["bh_pass"] and out["b"]["bh_pass"] and not out["c"]["bh_pass"]
    assert out["b"]["holm_p"] == pytest.approx(2 * out["b"]["p"])


def test_log_refuses_a_second_validation(tmp_path):
    path = tmp_path / "log.jsonl"
    overlay.append({"variant": "V1a", "stage": "train", "selected": 0.5}, path)
    overlay.append({"variant": "V1a", "stage": "valid", "annual": 0.1}, path)
    assert overlay.validated("V1a", path) and not overlay.validated("V1b", path)
    with pytest.raises(pipeline.LabError):
        overlay.append({"variant": "V1a", "stage": "valid", "annual": 0.2}, path)
    assert len(overlay.read_log(path)) == 2


def test_rsweak_splits_the_excess_over_the_market_by_down_and_up_days():
    panel = make_panel(150, ["A", "B", "C"], seed=4)
    mask = pd.DataFrame(True, index=panel.close.index, columns=panel.close.columns)
    got = overlay.extra_features(panel, mask, "rsweak")
    assert tuple(got.columns) == overlay.RSWEAK_FEATURES == ("rs_dn20", "rs_up20")
    r = panel.close.pct_change(fill_method=None)
    m = r.mean(axis=1)
    ex = r.sub(m, axis=0)
    t = 100
    window = slice(t - 19, t + 1)
    down = (m < 0).iloc[window]
    for symbol in ("A", "C"):
        e = ex[symbol].iloc[window]
        day = panel.close.index[t]
        assert got.loc[(day, symbol), "rs_dn20"] == pytest.approx(e[down].sum() / 20, abs=1e-6)
        assert got.loc[(day, symbol), "rs_up20"] == pytest.approx(e[~down].sum() / 20, abs=1e-6)
        both = got.loc[(day, symbol), "rs_dn20"] + got.loc[(day, symbol), "rs_up20"]
        assert both == pytest.approx(e.sum() / 20, abs=1e-6)


def test_rsweak_market_is_the_mean_of_the_masked_rows_only():
    panel = make_panel(150, ["A", "B", "C"], seed=4)
    full = pd.DataFrame(True, index=panel.close.index, columns=panel.close.columns)
    part = full.copy()
    part["C"] = False
    a = overlay.extra_features(panel, full, "rsweak")
    b = overlay.extra_features(panel, part, "rsweak")
    day = panel.close.index[100]
    assert (day, "C") not in b.index
    assert not np.isclose(a.loc[(day, "A"), "rs_dn20"], b.loc[(day, "A"), "rs_dn20"])


def test_rsweak_is_missing_until_twenty_days_are_in():
    panel = make_panel(150, ["A", "B"], seed=4)
    mask = pd.DataFrame(True, index=panel.close.index, columns=panel.close.columns)
    got = overlay.extra_features(panel, mask, "rsweak")
    early = got.loc[panel.close.index[10]]
    assert early.isna().all().all()
