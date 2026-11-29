"""One train-period run of the alloc pocket: forecasts -> calibration -> allocation backtest.

Data. The train period is read (never written) from research/periods-swing-{market}.json;
prices of every stored common stock plus the ETFs and cash (the stock universe's candidates) are loaded from
`lab.history_start` (the swing warm-up, so the 22/63/126-day windows are warm at the train
start) through the train end only - nothing after the train end is read.

Anchors. Train anchors = weekly anchors in [train start, train end], purged at the train end
(no label window crosses it). Warm-up anchors = the weekly anchors of the loaded history
before the train start (a model emits rows only where it has enough data). Warm-up anchors
are fit history (walk-forward refits) and calibration score history ONLY: forecast metrics,
the regime-h choice, allocation and the backtest use train anchors only.

Forecasts. The walk-forward runs once over every symbol that is ever in the with_stocks
asset set at a train anchor (ETFs + any quarter's top-30 stocks; cash is never forecast),
over warm-up + train anchors, and is reused for all 4 calibration methods × 2 α. The
pooled models (lgbm, qlgbm) fit across all of those symbols at each refit.

Calibration (calibrate_setting). none / rolling / time pool scores per (model, symbol), so
one calibrate call serves both variants. regime: one calibrate per h in REGIME_H_GRID
(h fixed; z statistics per symbol from rows with label_end <= the train end), then h is
chosen per variant with calibrate's rule (min |coverage − α|, ties -> larger h) on that
variant's rows only: with_stocks on train rows whose (anchor, symbol) is in the asset set at
that anchor, etf_only on train ETF rows - so stock rows never set the ETF-only h (spec
decision A). The h is chosen in-sample on the train period.

Settings. id = f"{model}|{method}|{alpha:.2f}", 6 models (hv, ewma, garch, har, lgbm,
qlgbm) × 4 methods × 2 α = 48.
- forecast table: one row per setting. Unprefixed metric columns pool the train rows in the
  with_stocks asset set; `etf_` columns pool the train ETF rows (calibrated with the ETF h
  for regime). `fallback` / `etf_fallback` = rows carrying a stand-in's values (GARCH ->
  EWMA, HAR -> HV, lgbm / qlgbm -> EWMA) in that pool; `regime_h` / `etf_regime_h` and
  `regime_twc_rows` / `etf_regime_twc_rows` (TWC-fallback rows of the chosen h, over all
  calibrated rows) for the regime method, NaN otherwise.
- alloc table: one row per setting × variant (with_stocks, etf_only) plus the baselines
  spy / 6040 / equal × variant (spy and 6040 do not depend on the variant and are listed for
  both). At each train anchor the asset set is assets_on(anchor, ...) (etf_only: ETFs only);
  weights are rule A (allocate.target_weights, spec 6.5a): the model's `point` sets the
  weights and the setting's calibrated `upper` of the variant is the check, for those symbols
  (point or upper not issued / unusable -> weight 0 / cash), with ewm_corr on returns <= the
  anchor and the upper tolerance U (resolve_upper_tol: the argument, else the config's
  upper_tol, else ∞ = no check). check_bind_share = share of train anchors at which the
  check reduced the scale (NaN for baselines).
  pass_* = metrics.passes against the SPY baseline of the same variant and raw = the same
  model's `none` row of the same α and variant. `candidate` is True only for calibrated
  settings (rolling / time / regime): the `none` rows (uncalibrated, spec §6.11) and the
  baselines are comparison rows, not candidates, so their pass_all is None; baselines have
  no α, so their pass_exceed is None too. A pass value is True / False / None (unknown,
  never a pass).
Nothing is written anywhere (no research/ file, no experiment log).
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd

from autotrade import pipeline
from autotrade.alloc import dividends as dv
from autotrade.alloc.allocate import ewm_corr, target_weights
from autotrade.alloc.backtest import baseline_weights, run_backtest
from autotrade.alloc.calibrate import CALIBRATIONS, MIN_SCORES, REGIME_H_GRID, calibrate
from autotrade.alloc.config import AllocConfig, load_alloc_config
from autotrade.alloc.dividends import load_dividends, total_log_returns
from autotrade.alloc.metrics import alloc_metrics, forecast_metrics, high_vol_anchors, passes
from autotrade.alloc.models import MODELS
from autotrade.alloc.targets import features, forward_rv, label_end, purge, weekly_anchors
from autotrade.alloc.universe import assets_on, stock_universe
from autotrade.alloc.walkforward import walk_forward
from autotrade.config import load_lab, load_market
from autotrade.data.store import load_meta, load_panel, stored_symbols
from autotrade.validate import periods as period_store
from autotrade.validate.periods import PeriodError

VARIANTS = (("with_stocks", True), ("etf_only", False))
BASELINES = ("spy", "6040", "equal")
VARIANT_FREE = ("spy", "6040")       # baselines whose backtest does not depend on the variant
PASS_KEYS = ("exceed", "downside", "sharpe", "beats_raw", "all")
MARKET_SYMBOL = "SPY"


def setting_id(model: str, method: str, alpha: float) -> str:
    return f"{model}|{method}|{alpha:.2f}"


def resolve_upper_tol(arg: float | None, configured: float | None) -> tuple[float, str]:
    """U for rule A: `arg` if given ("arg"), else the config's upper_tol ("config"), else
    math.inf ("unset": not chosen yet, no check). U must be > 1 (inf allowed)."""
    if arg is not None:
        u, src = float(arg), "arg"
    elif configured is not None:
        u, src = float(configured), "config"
    else:
        return math.inf, "unset"
    if not u > 1:
        raise pipeline.LabError(f"upper_tol must be > 1 (or inf), got {u!r}")
    return u, src


def _train_period(market: str):
    path = pipeline.periods_path("swing", market)
    try:
        rec = period_store.load_record(path)
    except PeriodError as e:
        raise pipeline.LabError(str(e)) from e
    if rec is None:
        raise pipeline.LabError(f"{path} is missing: the alloc run takes its train period "
                                "from the swing split (run `lab screen` first)")
    return rec.periods.train


def _panel_symbols(market: str, need: list[str]) -> list[str] | None:
    """Symbols the run can use: common stocks (the only stock-universe candidates) plus the
    ETFs and cash. None (load every stored symbol) when there is no meta file."""
    try:
        meta = load_meta(market)
    except FileNotFoundError:
        return None
    ok = meta.index[(meta["product"] == "stock") & (meta["is_common_share"].astype(bool))]
    keep = set(ok) | set(need)
    return [s for s in stored_symbols(market) if s in keep]


def _choose_h(by_h: dict, sel: np.ndarray, alpha: float) -> tuple[float, dict]:
    """calibrate's h rule restricted to the rows `sel`: min |coverage − α| of `upper` over
    rows with finite y and >= MIN_SCORES usable scores; ties -> larger h; none -> 1.0."""
    cover = {}
    for h, c in by_h.items():
        y = c["y"].to_numpy(float)
        ok = sel & np.isfinite(y) & (c["n_scores"].to_numpy() >= MIN_SCORES)
        cover[h] = float(np.mean(y[ok] <= c["upper"].to_numpy(float)[ok])) if ok.any() else None
    best = None
    for h in sorted(by_h, reverse=True):
        if cover[h] is not None and (best is None
                                     or abs(cover[h] - alpha) < abs(cover[best] - alpha)):
            best = h
    if best is None:
        best = 1.0 if 1.0 in by_h else sorted(by_h)[0]
    return best, cover


def calibrate_setting(fm: pd.DataFrame, feats: pd.DataFrame, method: str, alpha: float,
                      cfg: AllocConfig, calendar, fit_end,
                      selections: dict[str, np.ndarray]) -> tuple[dict, dict]:
    """Calibrated frame per variant for one model's rows `fm` (see the module docstring).
    selections: variant -> boolean mask over fm's rows choosing the regime h.
    -> ({variant: calibrated frame}, regime info {} for other methods)."""
    if method != "regime":
        cal = calibrate(fm, feats, method, alpha, cfg, calendar=calendar, fit_end=fit_end)
        return {v: cal for v in selections}, {}
    by_h = {h: calibrate(fm, feats, "regime", alpha, cfg, calendar=calendar, regime_h=h,
                         fit_end=fit_end) for h in REGIME_H_GRID}
    info = {"regime_h": {}, "regime_coverage": {}, "regime_twc_rows": {},
            "regime_twc_rows_by_h": {h: int(c.attrs["regime_twc_rows"])
                                     for h, c in by_h.items()}}
    out = {}
    for v, sel in selections.items():
        h, cover = _choose_h(by_h, np.asarray(sel, dtype=bool), alpha)
        out[v] = by_h[h]
        info["regime_h"][v] = h
        info["regime_coverage"][v] = cover
        info["regime_twc_rows"][v] = info["regime_twc_rows_by_h"][h]
    return out, info


def train_run(market: str, progress: Callable[[str], None] | None = None,
              upper_tol: float | None = None) -> dict:
    """See the module docstring. -> {forecast, alloc, fallbacks, fallbacks_by_model,
    closed_out_total, missing_dividends, no_dividend_history, regime, weight_symbols, train, n_anchors,
    n_warmup_anchors, n_symbols, last_anchor_label_end, upper_tol, upper_tol_source}."""
    say = progress or (lambda msg: None)
    pipeline._check_market(market)
    pipeline._refuse_limited(market)
    cfg = load_alloc_config(market)
    u_tol, u_src = resolve_upper_tol(upper_tol, cfg.upper_tol)
    t0, t1 = _train_period(market)
    lab, mc = load_lab(), load_market(market)

    need = cfg.etfs + [cfg.cash]
    panel = load_panel(market, _panel_symbols(market, need), lab.history_start, t1)
    lacking = [s for s in need
               if s not in panel.close.columns or panel.close[s].notna().sum() == 0]
    if lacking:
        raise pipeline.LabError(f"no stored {market} prices for {', '.join(lacking)}: run "
                                f"`lab collect --market {market}` first")
    idx = panel.close.index
    universe = stock_universe(panel, panel.meta, cfg)
    all_anchors = purge(weekly_anchors(idx), idx, t1, cfg.horizon)
    anchors = all_anchors[all_anchors >= pd.Timestamp(t0)]           # train anchors
    warmup = all_anchors[all_anchors < pd.Timestamp(t0)]             # fit / score history
    if len(anchors) == 0:
        raise pipeline.LabError(f"no weekly anchors in the train period {t0}~{t1}")
    members = {a: {ws: assets_on(a, universe, cfg, ws) for _, ws in VARIANTS} for a in anchors}
    ever = list(dict.fromkeys(s for a in anchors for s in members[a][True]))
    say(f"train {t0}~{t1}: {len(anchors)} anchors (+{len(warmup)} warm-up), "
        f"{len(ever)} symbols")

    dv.reset_missing()
    divs = load_dividends(ever + [cfg.cash])
    missing_divs = dv.missing_dividends()
    no_history = dv.no_dividend_history()
    failed = [s for s in need if s in missing_divs and divs[s].empty]
    if failed:
        raise pipeline.LabError(
            f"dividend fetch failed for {', '.join(failed)} and no cache exists: total "
            "returns would silently exclude distributions; check the network and retry")
    r_all = total_log_returns(panel.close[ever + [cfg.cash]], divs)
    r = r_all[ever]
    feats = features(r, panel, all_anchors, market_symbol=MARKET_SYMBOL)
    y = forward_rv(r, all_anchors, cfg.horizon)
    le = label_end(idx, all_anchors, cfg.horizon)
    say("walk-forward forecasts ...")
    fc = walk_forward(r, feats, y, le, all_anchors, models=MODELS, alphas=cfg.alphas)
    fc_train = fc[fc["anchor"] >= pd.Timestamp(t0)]
    fallbacks_by_model = {m: int(fc_train.loc[fc_train["model"] == m, "fallback"].sum())
                          for m in MODELS}

    train_feats = feats[feats.index.get_level_values("anchor").isin(anchors)]
    hv_anchors = high_vol_anchors(train_feats)
    mem_ws = pd.MultiIndex.from_tuples([(a, s) for a in anchors for s in members[a][True]],
                                       names=["anchor", "symbol"])
    say("correlations ...")
    corr = {(a, ws): ewm_corr(r_all[members[a][ws]], a, cfg.corr_span)
            for a in anchors for _, ws in VARIANTS}
    cm = pipeline._cost_model(mc, panel.meta)
    cash_r = np.expm1(r_all[cfg.cash])

    def backtest(weights):
        res = run_backtest(weights, panel, r_all, cm, t0, t1, cash=cfg.cash,
                           band=cfg.no_trade_band)
        m = alloc_metrics(res, cash_r, cfg.target_vol, anchors, cfg.cash)
        m["closed_out"] = int(res.closed_out.sum())
        return m

    f_rows, a_rows, regime, held = [], [], {}, {}
    for model in MODELS:
        fm = fc[fc["model"] == model].reset_index(drop=True)
        in_train = (fm["anchor"] >= pd.Timestamp(t0)).to_numpy()
        in_ws = pd.MultiIndex.from_arrays([fm["anchor"], fm["symbol"]]).isin(mem_ws) & in_train
        in_etf = fm["symbol"].isin(cfg.etfs).to_numpy() & in_train
        sel = {"with_stocks": in_ws, "etf_only": in_etf}
        for method in CALIBRATIONS:
            for alpha in cfg.alphas:
                sid = setting_id(model, method, alpha)
                say(f"setting {sid}")
                cals, info = calibrate_setting(fm, feats, method, alpha, cfg, idx, t1, sel)
                cw, ce = cals["with_stocks"], cals["etf_only"]
                row = {"setting": sid, "model": model, "method": method, "alpha": alpha}
                row.update(forecast_metrics(cw[in_ws], alpha, hv_anchors))
                row.update({f"etf_{k}": v for k, v in
                            forecast_metrics(ce[in_etf], alpha, hv_anchors).items()})
                row["fallback"] = int(cw.loc[in_ws, "fallback"].sum())
                row["etf_fallback"] = int(ce.loc[in_etf, "fallback"].sum())
                for pre, v in (("", "with_stocks"), ("etf_", "etf_only")):
                    row[f"{pre}regime_h"] = info["regime_h"][v] if info else np.nan
                    row[f"{pre}regime_twc_rows"] = info["regime_twc_rows"][v] if info else np.nan
                if info:
                    regime[sid] = info
                f_rows.append(row)

                for variant, ws in VARIANTS:
                    c = cals[variant][sel[variant]]
                    point = c.pivot(index="anchor", columns="symbol", values="point")
                    upper = c.pivot(index="anchor", columns="symbol", values="upper")
                    weights, binds = {}, []
                    for a in anchors:
                        names = members[a][ws]
                        pt, up = (frame.loc[a].reindex(names) if a in frame.index
                                  else pd.Series(np.nan, index=names)
                                  for frame in (point, upper))
                        weights[a], bound = target_weights(pt, up, corr[(a, ws)], cfg, u_tol)
                        binds.append(bound)
                    held[(sid, variant)] = sorted({s for w in weights.values()
                                                   for s, x in w.items() if x > 0})
                    a_rows.append({"setting": sid, "kind": "forecast", "model": model,
                                   "method": method, "alpha": alpha, "variant": variant,
                                   **backtest(weights),
                                   "check_bind_share": float(np.mean(binds))})

    say("baselines ...")
    fixed = {k: backtest(baseline_weights(k, anchors, panel, cfg)) for k in VARIANT_FREE}
    for variant, ws in VARIANTS:
        for kind in BASELINES:
            if kind in fixed:
                m = dict(fixed[kind])
            else:
                m = backtest(baseline_weights(
                    "equal", anchors, panel, cfg,
                    assets=lambda a, ws=ws: members[pd.Timestamp(a)][ws]))
            a_rows.append({"setting": kind, "kind": "baseline", "model": None,
                           "method": None, "alpha": np.nan, "variant": variant, **m,
                           "check_bind_share": np.nan})

    alloc = pd.DataFrame(a_rows)
    _add_passes(alloc, cfg.alphas[0])
    dup = (alloc["setting"].isin(VARIANT_FREE) & (alloc["variant"] != VARIANTS[0][0]))
    return {"forecast": pd.DataFrame(f_rows), "alloc": alloc,
            "fallbacks": int(sum(fallbacks_by_model.values())),
            "fallbacks_by_model": fallbacks_by_model,
            "closed_out_total": int(alloc.loc[~dup, "closed_out"].sum()),
            "missing_dividends": missing_divs,
            "no_dividend_history": no_history, "regime": regime, "weight_symbols": held,
            "train": (t0, t1), "n_anchors": len(anchors), "n_warmup_anchors": len(warmup),
            "n_symbols": len(ever), "last_anchor_label_end": pd.Timestamp(le.max()),
            "upper_tol": u_tol, "upper_tol_source": u_src}


def _metric_dict(row: pd.Series) -> dict:
    return {k: (float(v) if v is not None else np.nan) for k, v in row.items()}


def _add_passes(alloc: pd.DataFrame, baseline_alpha: float) -> None:
    """`candidate` and pass_* columns (object: True / False / None) in place; see the
    module docstring."""
    cols = ["exceed_rate", "cvar95", "mdd", "sharpe"]
    spy = {v: _metric_dict(alloc.loc[(alloc["setting"] == "spy")
                                     & (alloc["variant"] == v), cols].iloc[0])
           for v in alloc["variant"].unique()}
    out = {k: [] for k in PASS_KEYS}
    cand = []
    for _, row in alloc.iterrows():
        m = _metric_dict(row[cols])
        raw, alpha = None, baseline_alpha
        is_cand = row["kind"] == "forecast" and row["method"] != "none"
        if row["kind"] == "forecast":
            alpha = float(row["alpha"])
        if is_cand:
            sel = alloc[(alloc["kind"] == "forecast") & (alloc["model"] == row["model"])
                        & (alloc["method"] == "none") & (alloc["alpha"] == row["alpha"])
                        & (alloc["variant"] == row["variant"])]
            raw = _metric_dict(sel[cols].iloc[0])
        p = passes(m, spy[row["variant"]], raw, alpha)
        if not is_cand:
            p["all"] = None                  # comparison row, not a candidate
        if row["kind"] == "baseline":
            p["exceed"] = None               # baselines have no α
        cand.append(bool(is_cand))
        for k in PASS_KEYS:
            out[k].append(p[k])
    alloc["candidate"] = cand
    for k in PASS_KEYS:
        alloc[f"pass_{k}"] = pd.Series(out[k], index=alloc.index, dtype=object)
