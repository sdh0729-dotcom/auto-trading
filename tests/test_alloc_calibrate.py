import numpy as np
import pandas as pd
import pytest

from autotrade.alloc import calibrate as cb
from autotrade.alloc import targets as tg
from autotrade.alloc.config import load_alloc_config

CFG = load_alloc_config("us")


def _frame(scores, *, symbol="A", model="hv", q=0.2, point=0.15, step=5, h=5,
           z=None, start="2010-01-04"):
    """One (model, symbol) frame: anchors every `step` business days, label_end h days later.

    y = q + score for both q90 and q95 (so s = y - q̂ is exactly `score`).
    """
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    cal = pd.bdate_range(start, periods=n * step + h + 1)
    pos = np.arange(n) * step
    anchors, le = cal[pos], cal[pos + h]
    fc = pd.DataFrame({
        "anchor": anchors, "symbol": symbol, "model": model,
        "point": point, "q90": q, "q95": q, "y": q + scores,
        "label_end": le, "fallback": False,
    })
    zz = np.zeros(n) if z is None else np.asarray(z, dtype=float)
    feats = pd.DataFrame(
        {c: 0.0 for c in tg.FEATURE_COLUMNS},
        index=pd.MultiIndex.from_arrays([anchors, [symbol] * n], names=["anchor", "symbol"]))
    for c in cb.REGIME_FEATURES:
        feats[c] = zz
    return fc, feats, cal


def _unit_stats(feats):
    syms = sorted(set(feats.index.get_level_values("symbol")))
    cols = list(cb.REGIME_FEATURES)
    mean = pd.DataFrame(0.0, index=syms, columns=cols)
    std = pd.DataFrame(1.0, index=syms, columns=cols)
    return mean, std


# --- weighted quantile ------------------------------------------------------------------

def test_weighted_quantile_uniform_equals_np_quantile():
    rng = np.random.default_rng(0)
    for n in (1, 7, 20, 101, 250):
        v = rng.normal(size=n)
        for q in (0.05, 0.1, 0.5, 0.9, 0.95, 1.0):
            got = cb.weighted_quantile(v, np.ones(n), q)
            # smallest value whose cumulative (normalized) weight reaches q
            assert got == np.quantile(v, q, method="inverted_cdf")


def test_weighted_quantile_weights_and_edges():
    v = np.array([3.0, 1.0, 2.0])
    assert cb.weighted_quantile(v, [0.0, 0.0, 1.0], 0.9) == 2.0
    assert cb.weighted_quantile(v, [1.0, 1.0, 2.0], 0.5) == 2.0   # cum 0.25, 0.75
    assert cb.weighted_quantile(v, [1.0, 1.0, 2.0], 0.76) == 3.0
    assert np.isnan(cb.weighted_quantile([], [], 0.9))
    assert np.isnan(cb.weighted_quantile(v, [0, 0, 0], 0.9))
    with pytest.raises(ValueError):
        cb.weighted_quantile(v, [1, -1, 1], 0.9)


# --- shared rules -----------------------------------------------------------------------

def test_none_returns_raw():
    fc, feats, _ = _frame(np.random.default_rng(1).normal(0, 0.02, 60))
    fc["q95"] = fc["q90"] + 0.03
    for alpha, col in ((0.90, "q90"), (0.95, "q95")):
        out = cb.calibrate(fc, feats, "none", alpha, CFG)
        assert np.array_equal(out["upper"].to_numpy(), fc[col].to_numpy())
        assert np.allclose(out["lower"], 2 * fc["point"] - fc[col])
        assert np.array_equal(out["upper2"].to_numpy(), fc[col].to_numpy())
        assert list(out.columns[:9]) == list(fc.columns)


@pytest.mark.parametrize("method", ["rolling", "time", "regime"])
def test_too_few_scores_falls_back(method):
    fc, feats, _ = _frame(np.full(25, 0.5))  # huge scores: calibration would move upper
    out = cb.calibrate(fc, feats, method, 0.90, CFG, regime_stats=_unit_stats(feats),
                       fit_end=fc["anchor"].max())
    few = out["n_scores"] < 20
    assert few.any() and (~few).any()
    assert np.array_equal(out.loc[few, "upper"].to_numpy(), fc.loc[few, "q90"].to_numpy())
    assert np.allclose(out.loc[few, "lower"], 2 * fc.loc[few, "point"] - fc.loc[few, "q90"])
    assert np.array_equal(out.loc[few, "upper2"].to_numpy(), fc.loc[few, "q90"].to_numpy())
    assert np.allclose(out.loc[~few, "upper"], fc.loc[~few, "q90"] + 0.5)
    # the very first anchor never has a realized score and never errors
    assert out["n_scores"].iloc[0] == 0


@pytest.mark.parametrize("method", ["rolling", "time", "regime"])
def test_calibration_uses_only_realized_scores(method):
    rng = np.random.default_rng(2)
    fc, feats, cal = _frame(rng.normal(0, 0.02, 120), z=np.tile([0.0, 1.0], 60))
    # irregular label ends: some labels end later than the next anchor
    fc.loc[fc.index % 7 == 3, "label_end"] += pd.offsets.BDay(4)
    # and some end one day after their own anchor, before the next anchor
    fc.loc[fc.index % 7 == 5, "label_end"] -= pd.offsets.BDay(4)
    kw = dict(regime_stats=_unit_stats(feats), regime_h=1.0, calendar=cal)
    base = cb.calibrate(fc, feats, method, 0.90, CFG, **kw)
    for i in (40, 41, 77, 119):
        t = fc["anchor"].iloc[i]
        bad = fc.copy()
        bad.loc[bad["label_end"] > t, "y"] = 1e6
        out = cb.calibrate(bad, feats, method, 0.90, CFG, **kw)
        upto = fc["anchor"] <= t
        for c in ("upper", "lower", "upper2", "n_scores"):
            assert np.array_equal(out.loc[upto, c].to_numpy(), base.loc[upto, c].to_numpy())


def test_score_ending_at_anchor_close_is_usable():
    fc, feats, _ = _frame(np.zeros(30))  # label_end of anchor i == anchor i+1
    out = cb.calibrate(fc, feats, "rolling", 0.90, CFG)
    assert out["n_scores"].tolist() == list(range(30))


def test_scores_need_label_end_and_finite_y():
    fc, feats, _ = _frame(np.full(40, 0.01))
    fc.loc[5:9, "y"] = np.nan
    fc.loc[10:12, "label_end"] = pd.NaT
    out = cb.calibrate(fc, feats, "rolling", 0.90, CFG)
    assert out["n_scores"].iloc[-1] == 39 - 5 - 3


def test_rolling_window_counts_last_w_scores():
    n = 300
    fc, feats, _ = _frame(np.full(n, 0.01))
    out = cb.calibrate(fc, feats, "rolling", 0.90, CFG)
    assert out["n_scores"].max() == CFG.rolling_w
    # scores older than the last 250 are ignored
    bad = fc.copy()
    bad.loc[:n - 1 - CFG.rolling_w - 1, "y"] = 1e6
    out2 = cb.calibrate(bad, feats, "rolling", 0.90, CFG)
    assert out2["upper"].iloc[-1] == pytest.approx(out["upper"].iloc[-1])


def test_time_weights_decay_with_age():
    # old scores large, recent scores small: time weighting tracks the recent ones
    scores = np.r_[np.full(100, 0.3), np.full(60, 0.0)]
    fc, feats, cal = _frame(scores)
    roll = cb.calibrate(fc, feats, "rolling", 0.90, CFG)
    tim = cb.calibrate(fc, feats, "time", 0.90, CFG, calendar=cal)
    assert roll["upper"].iloc[-1] == pytest.approx(0.2 + 0.3)
    assert tim["upper"].iloc[-1] == pytest.approx(0.2 + 0.0)
    # with no calendar, business days approximate trading days (same here)
    tim2 = cb.calibrate(fc, feats, "time", 0.90, CFG)
    assert np.allclose(tim2["upper"], tim["upper"])


def test_pooled_per_model_symbol():
    fa, xa, _ = _frame(np.full(40, 0.0), symbol="A", model="hv")
    fb, xb, _ = _frame(np.full(40, 0.4), symbol="B", model="hv")
    fc_, xc, _ = _frame(np.full(40, 0.8), symbol="A", model="ewma")
    fc = pd.concat([fa, fb, fc_], ignore_index=True)
    feats = pd.concat([xa, xb])
    out = cb.calibrate(fc, feats, "rolling", 0.90, CFG)
    last = out.groupby(["model", "symbol"])["upper"].last()
    assert last[("hv", "A")] == pytest.approx(0.2)
    assert last[("hv", "B")] == pytest.approx(0.6)
    assert last[("ewma", "A")] == pytest.approx(1.0)
    assert out.index.equals(fc.index)


def test_two_sided_uses_signed_residuals():
    rng = np.random.default_rng(4)
    e = rng.normal(0, 0.03, 200)
    fc, feats, _ = _frame(e - 0.05)  # y = 0.2 + e - 0.05 = point + e
    out = cb.calibrate(fc, feats, "rolling", 0.90, CFG)
    i = len(fc) - 1
    past = (fc["label_end"] <= fc["anchor"].iloc[i]).to_numpy()
    res = (fc["y"] - fc["point"]).to_numpy()[past][-CFG.rolling_w:]
    w = np.ones(len(res))
    assert out["lower"].iloc[i] == pytest.approx(0.15 + cb.weighted_quantile(res, w, 0.05))
    assert out["upper2"].iloc[i] == pytest.approx(0.15 + cb.weighted_quantile(res, w, 0.95))
    assert (out["lower"] <= out["upper2"]).all()


def test_bad_inputs_raise():
    fc, feats, _ = _frame(np.zeros(30))
    with pytest.raises(ValueError):
        cb.calibrate(fc, feats, "bogus", 0.90, CFG)
    with pytest.raises(ValueError):
        cb.calibrate(fc, feats, "rolling", 0.80, CFG)
    with pytest.raises(ValueError):
        cb.calibrate(fc, feats.drop(columns=["rv22"]), "regime", 0.90, CFG)


# --- coverage and regimes ---------------------------------------------------------------

def test_coverage_near_alpha_iid():
    rng = np.random.default_rng(5)
    fc, feats, _ = _frame(rng.standard_t(6, 2000) * 0.02)
    out = cb.calibrate(fc, feats, "rolling", 0.90, CFG)
    ok = out["n_scores"] >= 20
    cov = (out.loc[ok, "y"] <= out.loc[ok, "upper"]).mean()
    assert abs(cov - 0.90) <= 0.02


def _two_regimes(seed=6, n_blocks=40, block=10):
    rng = np.random.default_rng(seed)
    z = np.repeat(np.tile([0.0, 3.0], n_blocks // 2), block)
    sd = np.where(z == 0, 0.01, 0.1)
    fc, feats, cal = _frame(rng.normal(0, 1, len(z)) * sd, z=z)
    return fc, feats, cal, z


def test_regime_weights_follow_regime():
    fc, feats, cal, z = _two_regimes()
    stats = _unit_stats(feats)
    reg = cb.calibrate(fc, feats, "regime", 0.90, CFG, regime_stats=stats, calendar=cal,
                       fit_end=fc["anchor"].max())
    tim = cb.calibrate(fc, feats, "time", 0.90, CFG, calendar=cal)
    assert set(reg.attrs["regime_h"]) == {"hv"}
    assert reg.attrs["regime_h"]["hv"] in cb.REGIME_H_GRID
    buf_r = reg["upper"] - reg["q90"]
    buf_t = tim["upper"] - tim["q90"]
    late = (reg["n_scores"] >= 20).to_numpy()
    hi, lo = late & (z == 3.0), late & (z == 0.0)
    # a z = 3 anchor 6 weeks into a late high-vol block
    i = np.flatnonzero(hi)[-5]
    assert buf_r.iloc[i] > buf_t.iloc[i]
    assert buf_r[hi].mean() > buf_t[hi].mean()
    # and in the calm regime it is tighter than the time-weighted buffer
    assert buf_r[lo].mean() < buf_t[lo].mean()


def test_regime_h_selected_by_coverage():
    fc, feats, cal, _ = _two_regimes(seed=7)
    stats = _unit_stats(feats)
    fit_end = fc["anchor"].iloc[300]
    out = cb.calibrate(fc, feats, "regime", 0.90, CFG, regime_stats=stats, calendar=cal,
                       fit_end=fit_end)
    h = out.attrs["regime_h"]["hv"]
    ok = (out["n_scores"] >= 20) & (out["label_end"] <= fit_end)
    gaps = {}
    for cand in cb.REGIME_H_GRID:
        o = cb.calibrate(fc, feats, "regime", 0.90, CFG, regime_stats=stats, calendar=cal,
                         regime_h=cand)
        gaps[cand] = abs((o.loc[ok, "y"] <= o.loc[ok, "upper"]).mean() - 0.90)
    assert gaps[h] == min(gaps.values())
    fixed = cb.calibrate(fc, feats, "regime", 0.90, CFG, regime_stats=stats, calendar=cal,
                         regime_h=h)
    assert np.allclose(fixed["upper"], out["upper"])


def test_regime_standardizes_on_frame_rows():
    fc, feats, cal, _ = _two_regimes(seed=8)
    feats = feats.copy()
    feats["rv22"] = 0.1 + 0.05 * feats["rv22"]
    feats["rv5"] = 0.2 + 0.07 * feats["rv5"]
    out = cb.calibrate(fc, feats, "regime", 0.90, CFG, calendar=cal, regime_h=1.0,
                       fit_end=fc["anchor"].max())
    st = out.attrs["regime_stats"]
    assert st["mean"]["A"]["rv22"] == pytest.approx(0.1 + 0.05 * 1.5, rel=0.01)
    assert st["std"]["A"]["rv22"] == pytest.approx(0.05 * 1.5, rel=0.01)
    assert out.attrs["regime_features"] == cb.REGIME_FEATURES


def test_regime_missing_z_uses_time_weights():
    fc, feats, cal, _ = _two_regimes(seed=9)
    feats = feats.copy()
    feats["rv22"] = np.nan
    stats = _unit_stats(feats)
    reg = cb.calibrate(fc, feats, "regime", 0.90, CFG, regime_stats=stats, calendar=cal,
                       regime_h=1.0)
    tim = cb.calibrate(fc, feats, "time", 0.90, CFG, calendar=cal)
    assert np.allclose(reg["upper"], tim["upper"])
    assert reg.attrs["regime_twc_rows"] == int((reg["n_scores"] >= 20).sum())


def test_finite_sample_option_inflates_level():
    rng = np.random.default_rng(10)
    fc, feats, _ = _frame(rng.normal(0, 0.02, 300))
    plain = cb.calibrate(fc, feats, "rolling", 0.95, CFG)
    corr = cb.calibrate(fc, feats, "rolling", 0.95, CFG, finite_sample=True)
    ok = plain["n_scores"] >= 20
    assert (corr.loc[ok, "upper"] >= plain.loc[ok, "upper"]).all()
    assert (corr.loc[ok, "upper"] > plain.loc[ok, "upper"]).any()


def test_real_frame_shape_is_fast():
    # 41 symbols x 340 anchors x 4 models, regime (3 h candidates) under a few seconds
    import time
    rng = np.random.default_rng(11)
    frames, fx = [], []
    for k in range(41):
        for m in ("hv", "ewma", "garch", "har"):
            f, x, _ = _frame(rng.normal(0, 0.02, 340), symbol=f"S{k}", model=m,
                             z=rng.normal(size=340))
            frames.append(f)
            if m == "hv":
                fx.append(x)
    fc, feats = pd.concat(frames, ignore_index=True), pd.concat(fx)
    t0 = time.perf_counter()
    out = cb.calibrate(fc, feats, "regime", 0.95, CFG, fit_end=fc["anchor"].max())
    assert time.perf_counter() - t0 < 30
    assert out["upper"].notna().all()


def test_regime_requires_fit_end_when_fitting():
    fc, feats, cal, _ = _two_regimes(seed=12)
    with pytest.raises(ValueError, match="fit_end"):
        cb.calibrate(fc, feats, "regime", 0.90, CFG, calendar=cal)
    with pytest.raises(ValueError, match="fit_end"):
        cb.calibrate(fc, feats, "regime", 0.90, CFG, calendar=cal, regime_h=1.0)
    with pytest.raises(ValueError, match="fit_end"):
        cb.calibrate(fc, feats, "regime", 0.90, CFG, calendar=cal,
                     regime_stats=_unit_stats(feats))
    # fully fitted parameters need no fit_end
    cb.calibrate(fc, feats, "regime", 0.90, CFG, calendar=cal, regime_h=1.0,
                 regime_stats=_unit_stats(feats))


def test_regime_attrs_round_trip():
    fc, feats, cal, _ = _two_regimes(seed=13)
    feats = feats.copy()
    feats["rv22"] = 0.1 + 0.05 * feats["rv22"]
    fit_end = fc["anchor"].iloc[250]
    fit = cb.calibrate(fc, feats, "regime", 0.90, CFG, calendar=cal, fit_end=fit_end)
    st = fit.attrs["regime_stats"]
    again = cb.calibrate(fc, feats, "regime", 0.90, CFG, calendar=cal,
                         regime_stats=(st["mean"], st["std"]), regime_h=fit.attrs["regime_h"])
    for c in ("upper", "lower", "upper2"):
        assert np.array_equal(again[c].to_numpy(), fit[c].to_numpy())
    assert set(fit.attrs["regime_twc_rows_by_h"]) == set(cb.REGIME_H_GRID)
    h = fit.attrs["regime_h"]["hv"]
    assert fit.attrs["regime_twc_rows_by_h"][h] == fit.attrs["regime_twc_rows"]


def test_regime_fit_ignores_data_after_fit_end():
    fc, feats, cal, _ = _two_regimes(seed=14)
    fit_end = fc["anchor"].iloc[200]
    kw = dict(calendar=cal, fit_end=fit_end)
    base = cb.calibrate(fc, feats, "regime", 0.90, CFG, **kw)
    late = (fc["label_end"] > fit_end).to_numpy()
    bad, bfeats = fc.copy(), feats.copy()
    rng = np.random.default_rng(0)
    bad.loc[late, "y"] = bad.loc[late, "q90"] + rng.normal(0, 5.0, late.sum())
    after = bfeats.index.get_level_values("anchor") > fit_end
    bfeats.loc[after, list(cb.REGIME_FEATURES)] = 50.0
    out = cb.calibrate(bad, bfeats, "regime", 0.90, CFG, **kw)
    assert out.attrs["regime_h"] == base.attrs["regime_h"]
    assert out.attrs["regime_coverage"] == base.attrs["regime_coverage"]
    assert out.attrs["regime_stats"] == base.attrs["regime_stats"]
    upto = (fc["anchor"] <= fit_end).to_numpy()
    for c in ("upper", "lower", "upper2"):
        assert np.array_equal(out.loc[upto, c].to_numpy(), base.loc[upto, c].to_numpy())
    # rows after fit_end are still calibrated with the fitted h and stats
    assert (out.loc[~upto, "n_scores"] >= 20).all()
