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

Forecasts. The walk-forward runs once over warm-up + train anchors and is reused for all 4
calibration methods × 2 α. Its forecast rows kept for everything downstream are those of the
symbols ever in the with_stocks asset set at a train anchor (ETFs + any quarter's top-30
stocks; cash is never forecast). The pooled models (lgbm, qlgbm) fit at each refit R across
the symbols already in the pool at R: every symbol in the with_stocks set at any anchor
(warm-up included) joins it at the first stock-universe quarter start that lists it (ETFs
always pooled), so a stock that enters the top-30 only after R never shapes R's fit and one
that left before the train start still does (its rows are forecast for training only).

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
train_run writes nothing to research/ (no file there, no experiment log).

Data source (train_run only). source="toss" (default) is everything above. source="yahoo"
(alloc.yahoo, spec 6.9: public reproduction, never a decision) takes prices and meta from
yahoo_panel, the train period and commission rate from the config's yahoo_* keys and its
own dividend cache, and reads or writes nothing under data/ or research/. Symbols Yahoo
does not deliver are skipped and listed; every ETF and the cash symbol must be there.
Symbols delivered only in part (yahoo.incomplete_symbols) are used and listed.

Validate (validate_run). Periods come from research/periods-alloc-{market}.json (a copy of
the swing record's train / valid / sealed; if it does not exist yet the copy is built in
memory and the file is created only at the end). upper_tol must be set in the config
(null -> LabError). Train-frozen choices:
- regime h per setting and variant: recomputed exactly as train_run chooses it (a separate
  preparation through the train end only: same symbols, same walk-forward, calibrate_setting
  with fit_end = train end on each variant's train rows);
- regime z statistics: per symbol from rows with label_end <= the train end (calibrate's
  fit_end = train end; feature values only, so no valid label is involved), which also covers
  stocks that enter the asset set only in the valid period;
- upper_tol from the config. Non-regime methods have nothing fitted.
The valid preparation is the same as train_run's with end = the valid end: prices through the
valid end only, anchors purged at the valid end, eval anchors = valid anchors (all earlier
anchors, train included, are warm-up: fit / score history only; walk-forward refits and
calibration scores use only labels realized before each refit / anchor). Forecast metrics,
allocation, the backtest (window valid start..valid end) and the metrics use valid anchors only.
PBO per variant = pbo_cscv(n_splits=16) of the 36 candidates' weekly net returns over the
valid window (spec §6.11): the daily net returns compounded per anchor-to-anchor week (each
day belongs to the latest valid anchor whose fill day, the next trading day, is <= it);
weeks missing any day for any candidate dropped for all; < 32 weeks or < 2 candidates ->
NaN. Recommended = with_stocks candidates with pass_all True by valid Sharpe, at most 3,
none when the with_stocks PBO > criteria.pbo_max or NaN. Only after all of that succeeded:
create the alloc record if needed, bump validate_runs, append 96 log rows (48 settings × 2
variants; baselines not logged, but each row carries its variant's SPY and 60/40 metrics as
spy_* / b6040_*) - a crashed run writes nothing; the rows are serialized before the first
side effect. missing_dividends / no_dividend_history are the union over the frozen-train and
valid preparations.

Any window (evaluate_window; used by verify --final on the sealed period and by the
forward test): validate's path
for a subset of settings over [start, end] - the same frozen choices (frozen_choices: the
regime h of _frozen_regime_h restricted to the settings' models, whose rows do not depend on
the other models since stand-ins are always computed), _prepare with end = the window end
(every earlier anchor warm-up), _frozen_calib, _evaluate on the window's anchors. No PBO,
writes nothing.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from autotrade import pipeline
from autotrade.alloc import dividends as dv
from autotrade.alloc import record as rec_mod
from autotrade.alloc import yahoo
from autotrade.alloc.allocate import ewm_corr, target_weights
from autotrade.alloc.backtest import baseline_weights, run_backtest
from autotrade.alloc.calibrate import CALIBRATIONS, MIN_SCORES, REGIME_H_GRID, calibrate
from autotrade.alloc.config import AllocConfig, load_alloc_config
from autotrade.alloc.dividends import (load_dividends, load_forward_dividends,
                                       total_log_returns)
from autotrade.alloc.metrics import alloc_metrics, forecast_metrics, high_vol_anchors, passes
from autotrade.alloc.models import MODELS
from autotrade.alloc.targets import features, forward_rv, label_end, purge, weekly_anchors
from autotrade.alloc.universe import assets_on, stock_universe
from autotrade.alloc.walkforward import walk_forward
from autotrade.config import load_lab, load_market, load_market_raw
from autotrade.costs import CostModel
from autotrade.data.store import load_meta, load_panel, stored_symbols
from autotrade.validate import periods as period_store
from autotrade.validate.pbo import pbo_cscv
from autotrade.validate.periods import PeriodError

VARIANTS = (("with_stocks", True), ("etf_only", False))
BASELINES = ("spy", "6040", "equal")
SOURCES = ("toss", "yahoo")          # train_run's data sources
VARIANT_FREE = ("spy", "6040")       # baselines whose backtest does not depend on the variant
PASS_KEYS = ("exceed", "downside", "sharpe", "beats_raw", "all")
MARKET_SYMBOL = "SPY"
PBO_SPLITS = 16
MIN_PBO_WEEKS = 32        # 2 rows per CSCV block at PBO_SPLITS = 16
BASELINE_LOG = (("spy", "spy_"), ("6040", "b6040_"))
BASELINE_LOG_METRICS = ("exceed_rate", "cvar95", "mdd", "sharpe", "cagr")
MAX_RECOMMENDED = 3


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


def load_run_panel(market: str, cfg: AllocConfig, end):
    """The panel a run over a period ending at `end` uses: _panel_symbols from
    `lab.history_start` through `end` only."""
    need = cfg.etfs + [cfg.cash]
    return load_panel(market, _panel_symbols(market, need), load_lab().history_start, end)


def _prepare(market: str, cfg: AllocConfig, start, end, label: str,
               say: Callable[[str], None], models=MODELS, panel=None,
             purge_h: int | None = None, forward_dividends: bool = False,
             symbol_order: list[str] | None = None,
             dividend_dir: Path | None = None) -> dict:
    """Shared preparation of a run over the evaluation period [start, end]: prices from
    `lab.history_start` through `end` only, weekly anchors purged at `end` (eval anchors >=
    start, the rest warm-up), the asset sets at the eval anchors, total returns, features,
    labels and one walk-forward over all anchors (see the module docstring).
    models: the walk-forward's models (stand-ins are always computed, so a model's rows do
    not depend on which others run). panel: load_run_panel(market, cfg, end), already
    loaded by the caller (verify --final loads it only after opening the seal); it must
    not extend past `end`.
    purge_h (forward test): keep an anchor when its purge_h-th following row is <= end
    instead of requiring the whole label window (cfg.horizon); 1 = its fill day is stored.
    Unfinished labels are NaN / NaT, so no refit or calibration score ever uses them.
    forward_dividends (forward test): dividends.load_forward_dividends (refetched into the
    forward-only cache; the shared cache is never written) instead of load_dividends.
    symbol_order (forward test): the forecast symbols' order - these first, in this order,
    then every other pool member in the order it joins the pool - instead of eval members
    first. The pooled fits bag rows, so they depend on the training rows' order: with the
    sealed run's order (forecast_symbol_order) the forward window reproduces its forecasts,
    and a later eval member never moves, so earlier refits stay identical as the window
    grows.
    dividend_dir (Yahoo path): load_dividends' cache directory instead of the shared one."""
    need = cfg.etfs + [cfg.cash]
    if panel is None:
        panel = load_run_panel(market, cfg, end)
    elif len(panel.close.index) and panel.close.index.max() > pd.Timestamp(end):
        raise pipeline.LabError(f"panel extends past the {label} end {end}")
    lacking = [s for s in need
               if s not in panel.close.columns or panel.close[s].notna().sum() == 0]
    if lacking:
        raise pipeline.LabError(f"no stored {market} prices for {', '.join(lacking)}: run "
                                f"`lab collect --market {market}` first")
    idx = panel.close.index
    universe = stock_universe(panel, panel.meta, cfg)
    all_anchors = purge(weekly_anchors(idx), idx, end,
                        cfg.horizon if purge_h is None else purge_h)
    anchors = all_anchors[all_anchors >= pd.Timestamp(start)]        # eval anchors
    warmup = all_anchors[all_anchors < pd.Timestamp(start)]          # fit / score history
    if len(anchors) == 0:
        raise pipeline.LabError(f"no weekly anchors in the {label} period {start}~{end}")
    members, ever, pool_since, syms = _forecast_symbols(universe, all_anchors, anchors, cfg)
    extras = [s for s in pool_since if s not in set(ever)]
    if symbol_order is not None:
        known = set(symbol_order)
        syms = ([s for s in symbol_order if s in pool_since]
                + [s for s in pool_since if s not in known])
    say(f"{label} {start}~{end}: {len(anchors)} anchors (+{len(warmup)} warm-up), "
        f"{len(ever)} symbols (+{len(extras)} warm-up-only pool members)")

    dv.reset_missing()
    wanted = syms + [cfg.cash]
    if not cfg.dividends:
        divs = {}
    elif forward_dividends:
        divs = load_forward_dividends(wanted)
    else:
        divs = load_dividends(wanted, directory=dividend_dir)
    missing_divs = dv.missing_dividends()
    no_history = dv.no_dividend_history()
    failed = [s for s in need if s in missing_divs and divs[s].empty]
    if failed:
        raise pipeline.LabError(
            f"dividend fetch failed for {', '.join(failed)} and no cache exists: total "
            "returns would silently exclude distributions; check the network and retry")
    r_all = total_log_returns(panel.close[syms + [cfg.cash]], divs)
    r = r_all[syms]
    feats = features(r, panel, all_anchors, market_symbol=cfg.benchmark)
    y = forward_rv(r, all_anchors, cfg.horizon)
    le = label_end(idx, all_anchors, cfg.horizon)
    say("walk-forward forecasts ...")
    fc = walk_forward(r, feats, y, le, all_anchors, models=models, alphas=cfg.alphas,
                      pool_since=pool_since)
    # warm-up-only pool members are LightGBM training rows only: nothing downstream sees them
    fc = fc[fc["symbol"].isin(ever)].reset_index(drop=True)
    fc_eval = fc[fc["anchor"] >= pd.Timestamp(start)]
    fallbacks_by_model = {m: int(fc_eval.loc[fc_eval["model"] == m, "fallback"].sum())
                          for m in models}
    mem_ws = pd.MultiIndex.from_tuples([(a, s) for a in anchors for s in members[a][True]],
                                       names=["anchor", "symbol"])
    return {"start": start, "end": end, "panel": panel, "idx": idx, "anchors": anchors,
            "warmup": warmup, "members": members, "ever": ever, "mem_ws": mem_ws,
            "pool_since": pool_since,
            "missing_divs": missing_divs, "no_history": no_history, "r_all": r_all,
            "feats": feats, "le": le, "fc": fc, "fallbacks_by_model": fallbacks_by_model}


def _forecast_symbols(universe: pd.DataFrame, all_anchors, anchors, cfg: AllocConfig
                      ) -> tuple[dict, list, dict, list]:
    """(asset sets at the eval `anchors`, the symbols ever in a with_stocks set there,
    _pool_since over all anchors, the forecast symbols: eval members first, then the
    warm-up-only pool members)."""
    members = {a: {ws: assets_on(a, universe, cfg, ws) for _, ws in VARIANTS} for a in anchors}
    ever = list(dict.fromkeys(s for a in anchors for s in members[a][True]))
    pool_since = _pool_since(all_anchors, universe, cfg)
    return members, ever, pool_since, ever + [s for s in pool_since if s not in set(ever)]


def forecast_symbol_order(market: str, cfg: AllocConfig, start, end) -> list[str]:
    """The forecast symbols, in order, of a validate / verify evaluation over [start, end]
    (_prepare's default: anchors purged by the whole label window). Forecasts nothing."""
    panel = load_run_panel(market, cfg, end)
    idx = panel.close.index
    all_anchors = purge(weekly_anchors(idx), idx, end, cfg.horizon)
    anchors = all_anchors[all_anchors >= pd.Timestamp(start)]
    universe = stock_universe(panel, panel.meta, cfg)
    return _forecast_symbols(universe, all_anchors, anchors, cfg)[3]


def _pool_since(all_anchors, universe: pd.DataFrame, cfg: AllocConfig) -> dict:
    """{symbol: date it joins the LightGBM pool} over every symbol in the with_stocks asset
    set at any of `all_anchors` (warm-up included): ETFs None (always pooled); a stock the
    first stock-universe quarter start (<= its first member anchor) whose top list holds it.
    The universe at a quarter start uses only rows before it, so the date is known then."""
    out: dict = {s: None for s in cfg.etfs}
    starts = universe.index
    for a in pd.DatetimeIndex(all_anchors).sort_values():
        prior = starts[starts <= a]
        if not len(prior):
            continue
        q = pd.Timestamp(prior[-1])
        for s in assets_on(a, universe, cfg, True):
            if s not in out:
                out[s] = q
    return out


def _model_rows(p: dict, cfg: AllocConfig, model: str) -> tuple[pd.DataFrame, dict]:
    """One model's walk-forward rows and the variant selections over them: with_stocks =
    eval rows whose (anchor, symbol) is in the asset set, etf_only = eval ETF rows."""
    fm = p["fc"][p["fc"]["model"] == model].reset_index(drop=True)
    in_eval = (fm["anchor"] >= pd.Timestamp(p["start"])).to_numpy()
    in_ws = pd.MultiIndex.from_arrays([fm["anchor"], fm["symbol"]]).isin(p["mem_ws"]) & in_eval
    in_etf = fm["symbol"].isin(cfg.etfs).to_numpy() & in_eval
    return fm, {"with_stocks": in_ws, "etf_only": in_etf}


def _evaluate(p: dict, market: str, cfg: AllocConfig, u_tol: float, calib,
              say: Callable[[str], None], settings=None,
              cost_model: CostModel | None = None) -> dict:
    """Forecast metrics, rule A allocation and backtest of every setting (+ baselines) on
    the eval anchors of `p`, backtest window [start, end]. calib(model, method, alpha, fm,
    feats, sel) -> ({variant: calibrated frame}, regime info {} for non-regime methods).
    settings: only these setting ids (None = all 48); a calibrated one needs its `none`
    twin in the set (the beats_raw criterion). cost_model (Yahoo path): used instead of the
    synced market config's.
    -> {forecast, alloc (with candidate / pass_*), regime, held, returns: daily net returns
    keyed (setting, variant), plus (spy / 6040, None)}."""
    start, end, anchors, members = p["start"], p["end"], p["anchors"], p["members"]
    panel, r_all, feats = p["panel"], p["r_all"], p["feats"]
    eval_feats = feats[feats.index.get_level_values("anchor").isin(anchors)]
    hv_anchors = high_vol_anchors(eval_feats)
    say("correlations ...")
    corr = {(a, ws): ewm_corr(r_all[members[a][ws]], a, cfg.corr_span)
            for a in anchors for _, ws in VARIANTS}
    cm = (cost_model if cost_model is not None
          else pipeline._cost_model(load_market(market), panel.meta))
    cash_r = np.expm1(r_all[cfg.cash])
    returns = {}

    def backtest(weights, key=None):
        res = run_backtest(weights, panel, r_all, cm, start, end, cash=cfg.cash,
                           band=cfg.no_trade_band)
        if key is not None:
            returns[key] = res.returns
        m = alloc_metrics(res, cash_r, cfg.target_vol, anchors, cfg.cash)
        m["closed_out"] = int(res.closed_out.sum())
        return m

    f_rows, a_rows, regime, held = [], [], {}, {}
    for model in MODELS:
        if settings is not None and not any(s.split("|")[0] == model for s in settings):
            continue
        fm, sel = _model_rows(p, cfg, model)
        in_ws, in_etf = sel["with_stocks"], sel["etf_only"]
        for method in CALIBRATIONS:
            for alpha in cfg.alphas:
                sid = setting_id(model, method, alpha)
                if settings is not None and sid not in settings:
                    continue
                say(f"setting {sid}")
                cals, info = calib(model, method, alpha, fm, feats, sel)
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
                                   **backtest(weights, (sid, variant)),
                                   "check_bind_share": float(np.mean(binds))})

    say("baselines ...")
    fixed = {k: backtest(baseline_weights(k, anchors, panel, cfg), (k, None))
             for k in VARIANT_FREE}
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
    return {"forecast": pd.DataFrame(f_rows), "alloc": alloc, "regime": regime,
            "held": held, "returns": returns}


def _summary(p: dict, ev: dict) -> dict:
    alloc = ev["alloc"]
    dup = (alloc["setting"].isin(VARIANT_FREE) & (alloc["variant"] != VARIANTS[0][0]))
    fb = p["fallbacks_by_model"]
    return {"forecast": ev["forecast"], "alloc": alloc,
            "fallbacks": int(sum(fb.values())), "fallbacks_by_model": fb,
            "closed_out_total": int(alloc.loc[~dup, "closed_out"].sum()),
            "missing_dividends": p["missing_divs"], "no_dividend_history": p["no_history"],
            "weight_symbols": ev["held"], "n_anchors": len(p["anchors"]),
            "n_warmup_anchors": len(p["warmup"]), "n_symbols": len(p["ever"]),
            "last_anchor_label_end": pd.Timestamp(p["le"].max())}


def _yahoo_inputs(market: str, cfg: AllocConfig, say: Callable[[str], None]) -> tuple:
    """The Yahoo path's (YahooConfig, panel, cost model, skipped symbols, incomplete symbols)
    for the train run: prices from `lab.history_start` through the yahoo train end."""
    ycfg = yahoo.load_yahoo_config(market)
    need = cfg.etfs + [cfg.cash]
    wanted = need + [s for s in ycfg.stocks if s not in need]
    say("Yahoo prices (cached after the first fetch) ...")
    start = load_lab().history_start
    panel = yahoo.yahoo_panel(wanted, start, ycfg.train[1])
    skipped = [s for s in wanted if s not in panel.close.columns]
    lacking = [s for s in need if s in skipped]
    if lacking:
        raise pipeline.LabError(f"Yahoo returned no prices for {', '.join(lacking)} (every "
                                "ETF and the cash symbol are required): check the network "
                                "and retry")
    if skipped:
        say(f"skipped (no Yahoo prices): {', '.join(skipped)}")
    partial = yahoo.incomplete_symbols(panel, start, ycfg.train[1])
    if partial:
        say("warning: incomplete Yahoo prices: "
            + ", ".join(f"{s} ({why})" for s, why in partial.items()))
    mc = replace(load_market_raw(market), commission_rate=ycfg.commission_rate)
    return ycfg, panel, pipeline._cost_model(mc, panel.meta), skipped, partial


def train_run(market: str, progress: Callable[[str], None] | None = None,
              upper_tol: float | None = None, source: str = "toss") -> dict:
    """See the module docstring. -> {forecast, alloc, fallbacks, fallbacks_by_model,
    closed_out_total, missing_dividends, no_dividend_history, regime, weight_symbols, train, n_anchors,
    n_warmup_anchors, n_symbols, last_anchor_label_end, upper_tol, upper_tol_source, source,
    skipped_symbols (Yahoo symbols without prices; [] for toss), incomplete_symbols
    ({symbol: what is missing} among the Yahoo prices used; {} for toss), commission_rate (the Yahoo
    path's assumed rate; None for toss)}."""
    say = progress or (lambda msg: None)
    if source not in SOURCES:
        raise pipeline.LabError(f"unknown source {source!r} (choose from "
                                f"{', '.join(SOURCES)})")
    pipeline._check_market(market)
    if source == "yahoo" and market != yahoo.MARKET:
        raise pipeline.LabError(f"the Yahoo source is {yahoo.MARKET} only, not {market}")
    if source == "toss":
        pipeline._refuse_limited(market)
    cfg = load_alloc_config(market)
    u_tol, u_src = resolve_upper_tol(upper_tol, cfg.upper_tol)
    skipped, partial, rate, cost_model = [], {}, None, None
    if source == "toss":
        t0, t1 = _train_period(market)
        p = _prepare(market, cfg, t0, t1, "train", say)
    else:
        ycfg, panel, cost_model, skipped, partial = _yahoo_inputs(market, cfg, say)
        (t0, t1), rate = ycfg.train, ycfg.commission_rate
        p = _prepare(market, cfg, t0, t1, "train", say, panel=panel,
                     dividend_dir=yahoo.dividend_dir())

    def calib(model, method, alpha, fm, feats, sel):
        return calibrate_setting(fm, feats, method, alpha, cfg, p["idx"], t1, sel)
    ev = _evaluate(p, market, cfg, u_tol, calib, say, cost_model=cost_model)
    return {**_summary(p, ev), "regime": ev["regime"], "train": (t0, t1),
            "upper_tol": u_tol, "upper_tol_source": u_src, "source": source,
            "skipped_symbols": skipped, "incomplete_symbols": partial,
            "commission_rate": rate}


def _frozen_regime_h(market: str, cfg: AllocConfig, t0, t1,
                     say: Callable[[str], None], models=MODELS,
                     forward_dividends: bool = False) -> tuple[dict, dict]:
    """The train run's regime-h choice, recomputed exactly as train_run makes it (same
    data through the train end, same symbols, same walk-forward, calibrate_setting with
    fit_end = train end on each variant's train rows), for the regime settings of `models`.
    -> ({setting id: {variant: h}}, that preparation's {"missing_divs", "no_history"})."""
    p = _prepare(market, cfg, t0, t1, "train (frozen regime h)", say, models=models,
                 forward_dividends=forward_dividends)
    out = {}
    for model in models:
        fm, sel = _model_rows(p, cfg, model)
        for alpha in cfg.alphas:
            _, info = calibrate_setting(fm, p["feats"], "regime", alpha, cfg, p["idx"], t1,
                                        sel)
            out[setting_id(model, "regime", alpha)] = dict(info["regime_h"])
    return out, {k: list(p[k]) for k in ("missing_divs", "no_history")}


def weekly_returns(returns: dict[str, pd.Series], anchors, calendar) -> pd.DataFrame:
    """Daily net returns (one series per candidate) compounded per anchor-to-anchor week:
    day d belongs to the latest anchor whose fill day (the next `calendar` day after it)
    is <= d; days before the first fill day belong to no week. Rows = the week's anchor;
    a week is NaN for a candidate missing (or NaN on) any day another candidate has in it."""
    daily = pd.DataFrame(returns).sort_index()
    cal = pd.DatetimeIndex(calendar).sort_values()
    anchors = pd.DatetimeIndex(anchors).sort_values()
    p = cal.searchsorted(anchors, side="right")
    ok = p < len(cal)
    fills, anchors = cal[p[ok]], anchors[ok]
    if daily.empty or len(fills) == 0:
        return pd.DataFrame(columns=daily.columns, dtype=float)
    wk = fills.searchsorted(pd.DatetimeIndex(daily.index), side="right") - 1
    keep = wk >= 0
    daily, wk = daily[keep], wk[keep]
    # a fill day shared by several anchors: the week is labelled by the last of them
    label = pd.Series(anchors).groupby(np.asarray(fills)).transform("max").to_numpy()
    key = pd.DatetimeIndex(label[wk], name="week")
    growth = (1.0 + daily).groupby(key)
    out = growth.prod(min_count=1) - 1.0
    bad = daily.isna().groupby(key).any()
    return out.mask(bad)


def _variant_pbo(returns: dict[str, pd.Series], anchors, calendar) -> float:
    """PBO (CSCV, PBO_SPLITS blocks) of weekly net returns (weekly_returns), one column
    per candidate. Weeks missing for any candidate are dropped for all; fewer than
    MIN_PBO_WEEKS weeks or fewer than 2 candidates -> NaN."""
    if len(returns) < 2:
        return math.nan
    perf = weekly_returns(returns, anchors, calendar).dropna(how="any")
    if len(perf) < MIN_PBO_WEEKS:
        return math.nan
    return float(pbo_cscv(perf, n_splits=PBO_SPLITS))


def _recommend(alloc: pd.DataFrame, pbo_with_stocks: float, pbo_max: float,
               n: int = MAX_RECOMMENDED) -> list[str]:
    """with_stocks candidates with pass_all True, by valid Sharpe (desc), at most n; none
    when the with_stocks PBO exceeds pbo_max or is NaN."""
    if not pbo_with_stocks <= pbo_max:
        return []
    ok = alloc[(alloc["variant"] == "with_stocks") & alloc["candidate"].astype(bool)
               & alloc["pass_all"].map(lambda v: v is True)]
    ok = ok.sort_values("sharpe", ascending=False, kind="stable", na_position="last")
    return [str(s) for s in ok["setting"].head(n)]


def _log_frame(ev_forecast: pd.DataFrame, alloc: pd.DataFrame, pbo: dict) -> pd.DataFrame:
    """One row per setting × variant (baselines not logged): identity columns + alloc
    metrics + that variant's forecast metrics (etf_only: the etf_ columns) + pbo + that
    variant's SPY and 60/40 baseline metrics (BASELINE_LOG prefixes, BASELINE_LOG_METRICS)."""
    ident = ["setting", "model", "method", "alpha"]
    fcm = ev_forecast.set_index("setting")
    ws_cols = [c for c in fcm.columns if c not in ident and not c.startswith("etf_")]
    base = {}
    for v in alloc["variant"].unique():
        d = {}
        for kind, pre in BASELINE_LOG:
            b = alloc[(alloc["kind"] == "baseline") & (alloc["setting"] == kind)
                      & (alloc["variant"] == v)]
            if len(b) != 1:
                raise RuntimeError(f"expected one {kind} baseline row for {v}, got {len(b)}")
            d.update({pre + k: float(b[k].iloc[0]) for k in BASELINE_LOG_METRICS})
        base[v] = d
    rows = []
    for r in alloc[alloc["kind"] == "forecast"].to_dict("records"):
        f = fcm.loc[r["setting"]]
        pre = "" if r["variant"] == "with_stocks" else "etf_"
        fmet = {c: f[pre + c] for c in ws_cols}
        clash = set(fmet) & set(r)
        if clash:
            raise RuntimeError(f"log metric name clash: {sorted(clash)}")
        row = {k: v for k, v in r.items() if k != "kind"}
        row.update(fmet)
        row["pbo"] = pbo[r["variant"]]
        clash = set(base[r["variant"]]) & set(row)
        if clash:
            raise RuntimeError(f"log metric name clash: {sorted(clash)}")
        row.update(base[r["variant"]])
        rows.append(row)
    return pd.DataFrame(rows)


def validate_run(market: str, progress: Callable[[str], None] | None = None) -> dict:
    """The alloc validate run (see the module docstring). Every side effect (creating the
    alloc period record, bumping validate_runs, appending the log rows) happens only after
    all computation succeeded. -> {forecast, alloc, pbo, pbo_max, recommended, regime,
    upper_tol, validate_runs, train, valid, n_anchors, ...}."""
    say = progress or (lambda msg: None)
    pipeline._check_market(market)
    pipeline._refuse_limited(market)
    cfg = load_alloc_config(market)
    if cfg.upper_tol is None:
        raise pipeline.LabError(
            f"upper_tol is not chosen yet (null in config/alloc/{market}.yaml): explore it on "
            f"train with `lab alloc forecast --upper-tol`, set it, then validate")
    u_tol, _ = resolve_upper_tol(None, cfg.upper_tol)
    try:
        rec, exists = rec_mod.pending_alloc_record(market)
    except PeriodError as e:
        raise pipeline.LabError(str(e)) from e
    (t0, t1), (v0, v1) = rec.periods.train, rec.periods.valid
    if not (t1 < v0 <= v1 < rec.periods.sealed[0]):
        raise pipeline.LabError(f"alloc periods out of order: train {t0}~{t1}, valid "
                                f"{v0}~{v1}, sealed starts {rec.periods.sealed[0]}")
    pbo_max = float(load_lab().criteria.pbo_max)

    frozen, train_divs = _frozen_regime_h(market, cfg, t0, t1, say)
    p = _prepare(market, cfg, v0, v1, "valid", say)
    for k in ("missing_divs", "no_history"):    # both stages' dividend gaps
        p[k] = sorted(set(train_divs[k]) | set(p[k]))
    ev = _evaluate(p, market, cfg, u_tol, _frozen_calib(cfg, p["idx"], t1, frozen), say)

    alloc = ev["alloc"]
    say("PBO ...")
    pbo = {}
    for v, _ in VARIANTS:
        cands = alloc.loc[(alloc["variant"] == v) & alloc["candidate"], "setting"]
        pbo[v] = _variant_pbo({s: ev["returns"][(s, v)] for s in cands}, p["anchors"],
                              p["idx"])
    alloc["pbo"] = [pbo[v] if c else np.nan
                    for v, c in zip(alloc["variant"], alloc["candidate"])]
    recommended = _recommend(alloc, pbo["with_stocks"], pbo_max)
    alloc["recommended"] = (alloc["setting"].isin(recommended)
                            & (alloc["variant"] == "with_stocks") & alloc["candidate"])
    log_rows = _log_frame(ev["forecast"], alloc, pbo)
    regime = {sid: {v: {"h": info["regime_h"][v], "stats": info["regime_stats"][v]}
                    for v in info["regime_h"]} for sid, info in ev["regime"].items()}

    period = (str(v0), str(v1))
    runs = rec.validate_runs + 1                  # the value the bump below will write
    log_rows["validate_runs"] = runs
    lines = rec_mod.validate_lines(market, log_rows, period, u_tol)   # may raise: no writes yet

    # side effects, only now that everything is computed and serialized
    if not exists:
        made = rec_mod.alloc_record(market, create=True)
        if made.periods != rec.periods:
            raise pipeline.LabError("the swing period record changed during the run; "
                                    "rerun `lab alloc validate`")
    bumped = rec_mod.bump_validate_runs(market)
    if bumped.validate_runs != runs:              # another run bumped in between
        log_rows["validate_runs"] = bumped.validate_runs
        lines = rec_mod.validate_lines(market, log_rows, period, u_tol)
    rec_mod.append_lines(lines)
    return {**_summary(p, ev), "regime": regime, "pbo": pbo, "pbo_max": pbo_max,
            "recommended": recommended, "upper_tol": u_tol,
            "validate_runs": bumped.validate_runs, "train": (t0, t1), "valid": (v0, v1),
            "n_log_rows": len(log_rows)}


def _frozen_calib(cfg: AllocConfig, calendar, t1, frozen: dict):
    """validate's calib with the train-frozen choices: non-regime methods as calibrate_setting
    (fit_end = train end t1); regime with h fixed to frozen[setting][variant] and the z
    statistics fitted on rows with label_end <= t1 (feature values only)."""
    def calib(model, method, alpha, fm, feats, sel):
        if method != "regime":
            return calibrate_setting(fm, feats, method, alpha, cfg, calendar, t1, sel)
        hs = frozen[setting_id(model, method, alpha)]
        cache, out = {}, {}
        info = {"regime_h": {}, "regime_twc_rows": {}, "regime_stats": {}}
        for v in sel:
            h = float(hs[v])
            if h not in cache:   # h fixed; z statistics from rows with label_end <= t1
                cache[h] = calibrate(fm, feats, "regime", alpha, cfg, calendar=calendar,
                                     regime_h=h, fit_end=t1)
            out[v] = cache[h]
            info["regime_h"][v] = h
            info["regime_twc_rows"][v] = int(cache[h].attrs["regime_twc_rows"])
            info["regime_stats"][v] = cache[h].attrs["regime_stats"]
        return out, info
    return calib


def frozen_choices(market: str, cfg: AllocConfig, train, settings,
                   say: Callable[[str], None] | None = None,
                   forward_dividends: bool = False) -> dict:
    """The train-frozen choices validate uses, for `settings` only: regime h per regime
    setting and variant via _frozen_regime_h (data through the train end only; nothing is
    prepared when no setting is a regime one). -> {"regime_h": {setting: {variant: h}},
    "missing_divs", "no_history"}."""
    say = say or (lambda msg: None)
    models = tuple(m for m in MODELS
                   if any(s.split("|")[:2] == [m, "regime"] for s in settings))
    if not models:
        return {"regime_h": {}, "missing_divs": [], "no_history": []}
    h, divs = _frozen_regime_h(market, cfg, train[0], train[1], say, models=models,
                               forward_dividends=forward_dividends)
    return {"regime_h": h, **divs}


def evaluate_window(market: str, cfg: AllocConfig, train, start, end, u_tol: float,
                    settings, frozen: dict, say: Callable[[str], None] | None = None,
                    label: str = "window", panel=None, purge_h: int | None = None,
                    forward_dividends: bool = False,
                    symbol_order: list[str] | None = None) -> dict:
    """`settings` (each calibrated one with its `none` twin) evaluated exactly as validate
    evaluates the valid period, over the window [start, end]: prices through `end` only (or
    the caller's `panel`, see _prepare), every anchor before `start` is warm-up (walk-forward
    refits and calibration scores use only labels realized by then), the train-frozen
    choices `frozen` (frozen_choices) and U = u_tol; allocation, backtest (window start..end)
    and metrics on the window's anchors only, plus the baselines. No PBO. purge_h /
    forward_dividends / symbol_order: see _prepare (forward test only).
    -> {**_summary, "regime", "returns", "start", "end"}."""
    say = say or (lambda msg: None)
    settings = list(dict.fromkeys(settings))
    models = tuple(m for m in MODELS if any(s.split("|")[0] == m for s in settings))
    p = _prepare(market, cfg, start, end, label, say, models=models, panel=panel,
                 purge_h=purge_h, forward_dividends=forward_dividends,
                 symbol_order=symbol_order)
    for k in ("missing_divs", "no_history"):    # both stages' dividend gaps
        p[k] = sorted(set(frozen.get(k, [])) | set(p[k]))
    calib = _frozen_calib(cfg, p["idx"], train[1], frozen["regime_h"])
    ev = _evaluate(p, market, cfg, u_tol, calib, say, settings=set(settings))
    regime = {sid: {v: {"h": info["regime_h"][v], "stats": info["regime_stats"][v]}
                    for v in info["regime_h"]} for sid, info in ev["regime"].items()}
    return {**_summary(p, ev), "regime": regime, "returns": ev["returns"],
            "start": start, "end": end}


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
