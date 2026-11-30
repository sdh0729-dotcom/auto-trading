import numpy as np
import pandas as pd
import pytest

from autotrade.alloc import models as md
from autotrade.alloc import targets as tg
from autotrade.alloc.walkforward import walk_forward
from tests.fixtures import make_panel

ALPHAS = (0.90, 0.95)
COLS = ["anchor", "symbol", "model", "point", "q90", "q95", "y", "label_end", "fallback"]


def _ret(n, seed=0, scale=0.012):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n, name="date")
    return pd.Series(rng.standard_t(5, n) * scale, index=idx)


def _inputs(n_days=620, symbols=("SPY", "A", "B"), seed=3):
    panel = make_panel(n_days, list(symbols), seed=seed)
    r = np.log(panel.close).diff()
    anchors = tg.weekly_anchors(r.index)
    feats = tg.features(r, panel, anchors)
    y = tg.forward_rv(r, anchors, 5)
    le = tg.label_end(r.index, anchors, 5)
    return r, feats, y, le, anchors


def _empty_hist():
    return pd.DataFrame(columns=tg.FEATURE_COLUMNS + ["y"], dtype=float)


def test_hv_matches_std():
    r = _ret(100)
    out = md.forecast_hv(r, _empty_hist(), pd.Series(dtype=float), ALPHAS)
    assert out["point"] == pytest.approx(r.iloc[-22:].std() * np.sqrt(252))
    # fewer than 20 realized ratios -> ratio quantile 1.0
    assert out["q90"] == pytest.approx(out["point"])
    assert out["q95"] == pytest.approx(out["point"])
    assert set(out) == {"point", "q90", "q95"}


def test_ewma_lambda_094():
    r = _ret(120, seed=1)
    out = md.forecast_ewma(r, _empty_hist(), pd.Series(dtype=float), ALPHAS)
    v = r.to_numpy()
    s2 = np.var(v[:22])
    for x in v[22:]:
        s2 = 0.94 * s2 + 0.06 * x * x
    assert out["point"] == pytest.approx(np.sqrt(252 * s2))
    # a shock on the last day moves the variance by exactly (1 - 0.94) * r^2
    r2 = r.copy()
    r2.iloc[-1] = 0.08
    out2 = md.forecast_ewma(r2, _empty_hist(), pd.Series(dtype=float), ALPHAS)
    prev = (out["point"] ** 2 / 252 - 0.06 * v[-1] ** 2) / 0.94
    assert out2["point"] ** 2 / 252 == pytest.approx(0.94 * prev + 0.06 * 0.08 ** 2)


def test_ratio_quantiles_scale_point():
    r = _ret(200, seed=2)
    idx = pd.bdate_range("2019-01-01", periods=40)
    hist = pd.DataFrame({"y": np.linspace(0.1, 0.4, 40), "point": 0.2}, index=idx)
    out = md.forecast_hv(r, hist, pd.Series(dtype=float), ALPHAS)
    ratios = hist["y"] / hist["point"]
    assert out["q90"] == pytest.approx(out["point"] * np.quantile(ratios, 0.90))
    assert out["q95"] == pytest.approx(out["point"] * np.quantile(ratios, 0.95))


def test_garch_point_and_quantiles():
    r = _ret(600, seed=4)
    out = md.forecast_garch(r, _empty_hist(), pd.Series(dtype=float), ALPHAS)
    assert set(out) == {"point", "q90", "q95"}
    assert 0 < out["point"] <= out["q90"] <= out["q95"]
    # same order of magnitude as the sample vol
    hv = r.std() * np.sqrt(252)
    assert 0.3 * hv < out["point"] < 3 * hv


def test_garch_filters_forward_with_frozen_params():
    r = _ret(600, seed=5)
    p = md.fit_garch(r.iloc[:500])
    a = md.forecast_garch(r.iloc[:540], _empty_hist(), pd.Series(dtype=float), ALPHAS,
                          params=p)
    # recompute by hand from the frozen parameters
    eps = r.iloc[500:540].to_numpy() * 100 - p["mu"]
    s2, e = p["s2_last"], p["eps_last"]
    for x in eps:
        s2 = p["omega"] + p["alpha"] * e * e + p["beta"] * s2
        e = x
    nxt = p["omega"] + p["alpha"] * e * e + p["beta"] * s2
    tot, cur = 0.0, nxt
    for _ in range(5):
        tot += cur
        cur = p["omega"] + (p["alpha"] + p["beta"]) * cur
    assert a["point"] == pytest.approx(np.sqrt(252 / 5 * tot) / 100)


def test_garch_too_short_returns_none():
    assert md.fit_garch(_ret(200)) is None


def test_garch_fallback_on_failure(monkeypatch):
    class Boom:
        def fit(self, *a, **k):
            raise RuntimeError("no convergence")

    monkeypatch.setattr(md, "arch_model", lambda *a, **k: Boom())
    r, feats, y, le, anchors = _inputs(n_days=420, symbols=("SPY", "A"))
    out = walk_forward(r, feats, y, le, anchors, ("ewma", "garch"))
    g = out[out.model == "garch"].set_index(["anchor", "symbol"]).sort_index()
    e = out[out.model == "ewma"].set_index(["anchor", "symbol"]).sort_index()
    assert len(g) > 0 and g["fallback"].all()
    for c in ("point", "q90", "q95"):
        np.testing.assert_allclose(g[c].to_numpy(), e[c].to_numpy())


def test_garch_nonconvergence_counts_as_fallback(monkeypatch):
    real = md.arch_model

    class NotConverged:
        def __init__(self, *a, **k):
            self.m = real(*a, **k)

        def fit(self, *a, **k):
            res = self.m.fit(*a, **k)
            res.convergence_flag = 4
            return res

    monkeypatch.setattr(md, "arch_model", NotConverged)
    assert md.fit_garch(_ret(400)) is None


def test_walk_forward_columns_and_garch_used():
    r, feats, y, le, anchors = _inputs()
    out = walk_forward(r, feats, y, le, anchors, md.MODELS)
    assert list(out.columns) == COLS
    assert set(out.model) == set(md.MODELS)
    g = out[out.model == "garch"]
    assert (~g["fallback"]).any() and g["fallback"].any()  # early quarters lack 250 returns
    h = out[out.model == "har"]
    assert (~h["fallback"]).any()
    assert not out[out.model.isin(["hv", "ewma"])]["fallback"].any()
    # y and label_end carried through unchanged
    row = out[(out.model == "hv") & (out.symbol == "A")].iloc[10]
    assert row["label_end"] == le[row["anchor"]]
    np.testing.assert_allclose(row["y"], y.loc[row["anchor"], "A"])


def _refits(anchors):
    s = pd.Series(anchors, index=anchors)
    return pd.DatetimeIndex(s.groupby(anchors.to_period("Q")).min().to_numpy())


def test_walk_forward_refit_uses_realized_only():
    r, feats, y, le, anchors = _inputs()
    refits = _refits(anchors)
    p_true: dict = {}
    base = walk_forward(r, feats, y, le, anchors, ("har",), params_out=p_true)
    R = next(d for d in refits if p_true[("har", "A", d)] is not None)
    R_next = refits[refits > R][0]
    # the latest anchor before R: its label ends on/after R (not yet realized at R)
    a = anchors[anchors < R][-1]
    assert le[a] >= R
    y2 = y.copy()
    y2.loc[a, "A"] = 1e6
    p_bad: dict = {}
    bad = walk_forward(r, feats, y2, le, anchors, ("har",), params_out=p_bad)
    np.testing.assert_array_equal(p_true[("har", "A", R)]["coef"],
                                  p_bad[("har", "A", R)]["coef"])
    assert p_true[("har", "A", R)]["ratio"] == p_bad[("har", "A", R)]["ratio"]
    cols = ["point", "q90", "q95", "fallback"]
    m = base.anchor < R_next
    pd.testing.assert_frame_equal(base.loc[m, cols], bad.loc[m, cols])
    # not vacuous: once realized, the poisoned value does enter the next refit
    assert not np.allclose(p_true[("har", "A", R_next)]["coef"],
                           p_bad[("har", "A", R_next)]["coef"])


def test_walk_forward_no_lookahead_on_returns():
    r, feats, y, le, anchors = _inputs()
    out = walk_forward(r, feats, y, le, anchors, md.MODELS)
    cut = anchors[80]
    r2 = r.copy()
    r2.loc[r2.index > cut] = r2.loc[r2.index > cut] * 3 + 0.01
    out2 = walk_forward(r2, feats, y, le, anchors, md.MODELS)
    cols = ["point", "q90", "q95", "fallback"]
    m = out.anchor <= cut
    pd.testing.assert_frame_equal(out.loc[m, cols], out2.loc[m, cols])


def test_quantiles_ordered():
    r, feats, y, le, anchors = _inputs(seed=11)
    out = walk_forward(r, feats, y, le, anchors, md.MODELS)
    assert len(out) > 0
    assert out[["point", "q90", "q95"]].notna().all().all()
    assert (out["point"] > 0).all()
    assert (out["point"] <= out["q90"]).all()
    assert (out["q90"] <= out["q95"]).all()


def test_no_rows_after_delisting_or_on_halted_anchor():
    r, feats, y, le, anchors = _inputs()
    r = r.copy()
    last = r.index[400]
    r.loc[r.index > last, "A"] = np.nan  # A delists after day 400
    halt = anchors[anchors < last][-10]
    r.loc[halt, "A"] = np.nan  # A halted on one anchor day
    out = walk_forward(r, feats, y, le, anchors, md.MODELS)
    a = out[out.symbol == "A"]
    assert len(a) > 0
    assert (a.anchor <= last).all()
    assert not (a.anchor == halt).any()
    spy = out[out.symbol == "SPY"]
    assert (spy.anchor > last).any() and (spy.anchor == halt).any()


def test_har_ratio_pool_only_har_issued_points():
    r, feats, y, le, anchors = _inputs(n_days=900)
    p: dict = {}
    out = walk_forward(r, feats, y, le, anchors, ("har",), params_out=p)
    fitted = [d for d in _refits(anchors) if p[("har", "A", d)] is not None]
    # first real fit: no HAR-issued point is realized yet -> the rule's ratio 1.0
    assert p[("har", "A", fitted[0])]["ratio"] == (1.0, 1.0)
    h = out[(out.symbol == "A") & (out.model == "har")]
    checked = 0
    for R in fitted:
        own = h[~h.fallback & (h.label_end < R) & h.y.notna() & (h.point > md.HAR_FLOOR)]
        ratios = (own.y / own.point).to_numpy()
        exp = ((1.0, 1.0) if len(ratios) < 20
               else tuple(np.quantile(ratios, al) for al in ALPHAS))
        assert p[("har", "A", R)]["ratio"] == pytest.approx(exp)
        checked += len(ratios) >= 20
    assert checked > 0


# ---------------------------------------------------------------- LightGBM (pooled)
POOLED_MODELS = ("ewma", "lgbm", "qlgbm")
POOLED_SYMBOLS = ("SPY", "A", "B", "C", "D")


@pytest.fixture(scope="module")
def pooled():
    """5 symbols x 180 weekly anchors: early refits have < 500 pooled realized samples
    (EWMA fallback), later ones fit LightGBM."""
    inputs = _inputs(n_days=900, symbols=POOLED_SYMBOLS)
    p: dict = {}
    out = walk_forward(*inputs, POOLED_MODELS, params_out=p)
    return {"inputs": inputs, "out": out, "params": p}


def _fitted_refits(p, anchors, model="lgbm"):
    return [d for d in _refits(anchors) if p[(model, "A", d)] is not None]


def test_lgbm_refit_uses_realized_only(pooled):
    r, feats, y, le, anchors = pooled["inputs"]
    base, p = pooled["out"], pooled["params"]
    refits = _refits(anchors)
    R = _fitted_refits(p, anchors)[0]
    R_next = refits[refits > R][0]
    R_after = refits[refits > R_next][0]
    assert le[anchors[anchors < R][-1]] >= R         # some label still open at R
    y2 = y.copy()
    late = (le >= R).to_numpy()                      # not realized at R (all symbols)
    y2.loc[late] = 1e6
    bad = walk_forward(r, feats, y2, le, anchors, POOLED_MODELS)
    cols = ["anchor", "symbol", "model", "point", "q90", "q95", "fallback"]
    pd.testing.assert_frame_equal(base.loc[base.anchor < R_next, cols].reset_index(drop=True),
                                  bad.loc[bad.anchor < R_next, cols].reset_index(drop=True))
    # not vacuous: once realized, the poisoned labels do move the next refit's forecasts
    for m in ("lgbm", "qlgbm"):
        sel_b = (base.anchor >= R_next) & (base.anchor < R_after) & (base.model == m)
        sel_x = (bad.anchor >= R_next) & (bad.anchor < R_after) & (bad.model == m)
        assert not base.loc[sel_b, "fallback"].any()
        assert not np.allclose(base.loc[sel_b, "point"].to_numpy(),
                               bad.loc[sel_x, "point"].to_numpy())


def test_lgbm_no_lookahead_on_returns(pooled):
    r, feats, y, le, anchors = pooled["inputs"]
    base, p = pooled["out"], pooled["params"]
    R = _fitted_refits(p, anchors)[1]
    cut = anchors[anchors > R][3]                     # inside a fitted block
    r2 = r.copy()
    r2.loc[r2.index > cut] = r2.loc[r2.index > cut] * 3 + 0.01
    out2 = walk_forward(r2, feats, y, le, anchors, POOLED_MODELS)
    cols = ["anchor", "symbol", "model", "point", "q90", "q95", "fallback"]
    m1, m2 = base.anchor <= cut, out2.anchor <= cut
    pd.testing.assert_frame_equal(base.loc[m1, cols].reset_index(drop=True),
                                  out2.loc[m2, cols].reset_index(drop=True))
    assert not base.loc[m1 & (base.model == "lgbm"), "fallback"].all()


def test_qlgbm_quantiles_ordered(pooled):
    out = pooled["out"]
    for m in ("lgbm", "qlgbm"):
        q = out[out.model == m]
        assert len(q) > 0 and (~q.fallback).any() and q.fallback.any()
        assert q[["point", "q90", "q95"]].notna().all().all()
        assert (q["point"] > 0).all()
        assert (q["point"] <= q["q90"]).all() and (q["q90"] <= q["q95"]).all()
    fit = out[(out.model == "qlgbm") & ~out.fallback]
    assert (fit["q95"] > fit["point"]).mean() > 0.9   # real quantile spread, not collapsed


def _pooled_count(inputs, out, R):
    """Pooled realized samples at refit R: (anchor, symbol) with label_end < R, finite y > 0,
    finite features and a finite EWMA point."""
    r, feats, y, le, anchors = inputs
    ew = out[out.model == "ewma"].set_index(["anchor", "symbol"])["point"]
    n = 0
    for s in POOLED_SYMBOLS:
        f = feats.xs(s, level="symbol").reindex(anchors)
        ok = (le < R).to_numpy() & np.isfinite(f.to_numpy(float)).all(axis=1)
        ys = y[s].reindex(anchors).to_numpy(float)
        ok &= np.isfinite(ys) & (ys > 0)
        e = ew.xs(s, level="symbol").reindex(anchors).to_numpy(float)
        ok &= np.isfinite(e) & (e > 0)
        n += int(ok.sum())
    return n


def test_lgbm_fallback_few_samples(pooled):
    # tiny run: never 500 pooled samples -> every lgbm/qlgbm row is the EWMA, flagged
    inputs = _inputs(n_days=420, symbols=("SPY", "A", "B"))
    p: dict = {}
    out = walk_forward(*inputs, ("ewma", "lgbm", "qlgbm"), params_out=p)
    assert all(v is None for (m, _, _), v in p.items() if m in ("lgbm", "qlgbm"))
    e = out[out.model == "ewma"].set_index(["anchor", "symbol"]).sort_index()
    for m in ("lgbm", "qlgbm"):
        g = out[out.model == m].set_index(["anchor", "symbol"]).sort_index()
        assert len(g) == len(e) > 0 and g["fallback"].all()
        for c in ("point", "q90", "q95"):
            np.testing.assert_allclose(g[c].to_numpy(), e[c].to_numpy())
    # the 500-sample rule decides fit vs fallback at every refit
    base, pp = pooled["out"], pooled["params"]
    seen = set()
    for R in _refits(pooled["inputs"][4]):
        enough = _pooled_count(pooled["inputs"], base, R) >= 500
        for m in ("lgbm", "qlgbm"):
            assert (pp[(m, "A", R)] is not None) == enough, (m, R)
        seen.add(enough)
    assert seen == {True, False}


def test_lgbm_ratio_pool_own_points(pooled):
    out, p, anchors = pooled["out"], pooled["params"], pooled["inputs"][4]
    h = out[(out.symbol == "A") & (out.model == "lgbm")]
    checked = 0
    for R in _fitted_refits(p, anchors):
        own = h[~h.fallback & (h.label_end < R) & h.y.notna()]
        ratios = (own.y / own.point).to_numpy()
        exp = ((1.0, 1.0) if len(ratios) < 20
               else tuple(np.quantile(ratios, al) for al in ALPHAS))
        assert p[("lgbm", "A", R)]["ratio"] == pytest.approx(exp)
        checked += len(ratios) >= 20
    assert checked > 0


def test_lgbm_deterministic(pooled):
    out2 = walk_forward(*pooled["inputs"], POOLED_MODELS)
    pd.testing.assert_frame_equal(pooled["out"], out2)


@pytest.mark.filterwarnings("error")
def test_no_lightgbm_warnings(pooled, capfd):
    out = walk_forward(*pooled["inputs"], ("lgbm", "qlgbm"))
    assert (~out.fallback).any()
    cap = capfd.readouterr()
    assert "LightGBM" not in cap.out + cap.err
    assert cap.out == "" and cap.err == ""


def test_lgbm_pool_excludes_future_members(pooled):
    """A symbol whose pool_since is after a refit R contributes no rows to R's pooled fit
    (every other row up to that join is unchanged when its labels are perturbed); from the
    join on it does, and without pool_since the same perturbation moves earlier refits."""
    r, feats, y, le, anchors = pooled["inputs"]
    fitted = _fitted_refits(pooled["params"], anchors)
    R_join = fitted[-1]
    refits = _refits(anchors)
    R_prev = refits[refits < R_join][-1]
    since = {s: None for s in POOLED_SYMBOLS} | {"D": R_join}
    y2 = y.copy()
    y2["D"] = y["D"] * np.where(np.arange(len(y)) % 2, 3.0, 0.3)
    a = walk_forward(r, feats, y, le, anchors, POOLED_MODELS, pool_since=since)
    b = walk_forward(r, feats, y2, le, anchors, POOLED_MODELS, pool_since=since)
    cols = ["anchor", "symbol", "model", "point", "q90", "q95", "fallback"]
    pooled_m = a.model.isin(["lgbm", "qlgbm"])
    pre = (a.anchor < R_join) & pooled_m
    others = pre & (a.symbol != "D")
    pd.testing.assert_frame_equal(a.loc[others, cols].reset_index(drop=True),
                                  b.loc[others, cols].reset_index(drop=True))
    # D's own labels set its lgbm ratio and the EWMA quantiles its fallback rows carry;
    # its points and fitted qlgbm values come from the fit without D, so they stay put
    d_pre = pre & (a.symbol == "D")
    np.testing.assert_allclose(a.loc[d_pre, "point"], b.loc[d_pre, "point"])
    q = d_pre & (a.model == "qlgbm") & ~a.fallback
    assert q.any()
    np.testing.assert_allclose(a.loc[q, ["q90", "q95"]], b.loc[q, ["q90", "q95"]])
    assert not a.loc[(a.anchor >= R_prev) & pre, "fallback"].any()     # really fitted
    # joined at R_join: D's (perturbed) rows now shape the fit for the other symbols
    post = (a.anchor >= R_join) & pooled_m & (a.symbol != "D")
    assert post.any() and not a.loc[post, "fallback"].any()
    assert not np.allclose(a.loc[post, "point"], b.loc[post, "point"])
    # control: always pooled -> the perturbation already moves the block before R_join
    c = walk_forward(r, feats, y2, le, anchors, POOLED_MODELS)
    base = pooled["out"]
    sel = (base.anchor >= R_prev) & (base.anchor < R_join) & (base.model == "lgbm") \
        & (base.symbol != "D")
    sel_c = (c.anchor >= R_prev) & (c.anchor < R_join) & (c.model == "lgbm") & (c.symbol != "D")
    assert not np.allclose(base.loc[sel, "point"], c.loc[sel_c, "point"])
    # the same pool with D always in equals the default (no pool_since)
    full = walk_forward(r, feats, y, le, anchors, POOLED_MODELS,
                        pool_since={s: None for s in POOLED_SYMBOLS})
    pd.testing.assert_frame_equal(full, base)


def test_pool_since_must_cover_every_symbol(pooled):
    r, feats, y, le, anchors = pooled["inputs"]
    with pytest.raises(KeyError):
        walk_forward(r, feats, y, le, anchors, ("ewma", "lgbm"), pool_since={"SPY": None})
