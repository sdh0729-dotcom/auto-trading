"""One train-period run of the alloc pocket: forecasts -> calibration -> allocation backtest.

Data. The train period is read (never written) from research/periods-swing-{market}.json;
prices of every stored symbol (the stock universe needs them all) are loaded from
`lab.history_start` (the swing warm-up, so the 22/63/126-day windows are warm at the train
start) through the train end only. Anchors = weekly anchors in [train start, train end],
purged at the train end (no label window crosses it).

Forecasts. The walk-forward runs once over every symbol that is ever in the with_stocks
asset set at a train anchor (ETFs + any quarter's top-30 stocks; cash is never forecast) and
is reused for all 4 calibration methods × 2 α; calibrate runs once per (model, method, α)
with calendar = the trading index and fit_end = the train end.

Settings. id = "model|method|alpha", 4 models × 4 methods × 2 α = 32.
- forecast table: one row per setting. The unprefixed metric columns pool the rows whose
  (anchor, symbol) is in the with_stocks asset set of that anchor; the `etf_` columns pool
  the ETF rows only. `fallback` / `etf_fallback` = rows that carry a stand-in's values
  (GARCH -> EWMA, HAR -> HV) in that pool; `regime_h` / `regime_twc_rows` are calibrate's
  attrs for the regime method (NaN otherwise).
- alloc table: one row per setting × variant (with_stocks, etf_only) plus the baselines
  spy / 6040 / equal × variant (spy and 6040 do not depend on the variant and are listed
  for both). At each anchor the asset set is assets_on(anchor, ...); weights use the
  calibrated `upper` of that setting for those symbols (none issued -> weight 0 / cash) and
  ewm_corr on returns <= the anchor. pass_* = metrics.passes against the SPY baseline of the
  same variant and raw = the same model's `none` row of the same α and variant; rows of the
  `none` method themselves (they are the raw) and the baselines get raw=None, so their
  beats_raw is skipped. Baselines have no α: their exceed criterion uses cfg.alphas[0].
  A pass value is True / False / None (unknown, never a pass).
Nothing is written anywhere (no research/ file, no experiment log).
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from autotrade import pipeline
from autotrade.alloc import dividends as dv
from autotrade.alloc.allocate import ewm_corr, target_weights
from autotrade.alloc.backtest import baseline_weights, run_backtest
from autotrade.alloc.calibrate import CALIBRATIONS, calibrate
from autotrade.alloc.config import load_alloc_config
from autotrade.alloc.dividends import load_dividends, total_log_returns
from autotrade.alloc.metrics import alloc_metrics, forecast_metrics, high_vol_anchors, passes
from autotrade.alloc.models import MODELS
from autotrade.alloc.targets import features, forward_rv, label_end, purge, weekly_anchors
from autotrade.alloc.universe import assets_on, stock_universe
from autotrade.alloc.walkforward import walk_forward
from autotrade.config import load_lab, load_market
from autotrade.data.store import load_panel
from autotrade.validate import periods as period_store
from autotrade.validate.periods import PeriodError

VARIANTS = (("with_stocks", True), ("etf_only", False))
BASELINES = ("spy", "6040", "equal")
PASS_KEYS = ("exceed", "downside", "sharpe", "beats_raw", "all")
MARKET_SYMBOL = "SPY"


def setting_id(model: str, method: str, alpha: float) -> str:
    return f"{model}|{method}|{alpha}"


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


def train_run(market: str, progress: Callable[[str], None] | None = None) -> dict:
    """See the module docstring. -> {forecast, alloc, fallbacks, fallbacks_by_model,
    missing_dividends, regime, train, n_anchors, n_symbols, last_anchor_label_end}."""
    say = progress or (lambda msg: None)
    pipeline._check_market(market)
    pipeline._refuse_limited(market)
    cfg = load_alloc_config(market)
    t0, t1 = _train_period(market)
    lab, mc = load_lab(), load_market(market)

    panel = load_panel(market, None, lab.history_start, t1)
    need = cfg.etfs + [cfg.cash]
    lacking = [s for s in need
               if s not in panel.close.columns or panel.close[s].notna().sum() == 0]
    if lacking:
        raise pipeline.LabError(f"no stored {market} prices for {', '.join(lacking)}: run "
                                f"`lab collect --market {market}` first")
    idx = panel.close.index
    universe = stock_universe(panel, panel.meta, cfg)
    anchors = weekly_anchors(idx)
    anchors = anchors[(anchors >= pd.Timestamp(t0)) & (anchors <= pd.Timestamp(t1))]
    anchors = purge(anchors, idx, t1, cfg.horizon)
    if len(anchors) == 0:
        raise pipeline.LabError(f"no weekly anchors in the train period {t0}~{t1}")
    members = {a: {ws: assets_on(a, universe, cfg, ws) for _, ws in VARIANTS} for a in anchors}
    ever = list(dict.fromkeys(s for a in anchors for s in members[a][True]))
    say(f"train {t0}~{t1}: {len(anchors)} anchors, {len(ever)} symbols")

    dv.reset_missing()
    divs = load_dividends(ever + [cfg.cash])
    missing_divs = dv.missing_dividends()
    r_all = total_log_returns(panel.close[ever + [cfg.cash]], divs)
    r = r_all[ever]
    feats = features(r, panel, anchors, market_symbol=MARKET_SYMBOL)
    y = forward_rv(r, anchors, cfg.horizon)
    le = label_end(idx, anchors, cfg.horizon)
    say("walk-forward forecasts ...")
    fc = walk_forward(r, feats, y, le, anchors, models=MODELS, alphas=cfg.alphas)
    fallbacks_by_model = {m: int(fc.loc[fc["model"] == m, "fallback"].sum()) for m in MODELS}

    hv_anchors = high_vol_anchors(feats)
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

    f_rows, a_rows, regime = [], [], {}
    for model in MODELS:
        fm = fc[fc["model"] == model].reset_index(drop=True)
        key = pd.MultiIndex.from_arrays([fm["anchor"], fm["symbol"]])
        in_ws = key.isin(mem_ws)
        in_etf = fm["symbol"].isin(cfg.etfs).to_numpy()
        for method in CALIBRATIONS:
            for alpha in cfg.alphas:
                sid = setting_id(model, method, alpha)
                say(f"setting {sid}")
                cal = calibrate(fm, feats, method, alpha, cfg, calendar=idx, fit_end=t1)
                row = {"setting": sid, "model": model, "method": method, "alpha": alpha}
                row.update(forecast_metrics(cal[in_ws], alpha, hv_anchors))
                row.update({f"etf_{k}": v for k, v in
                            forecast_metrics(cal[in_etf], alpha, hv_anchors).items()})
                row["fallback"] = int(cal.loc[in_ws, "fallback"].sum())
                row["etf_fallback"] = int(cal.loc[in_etf, "fallback"].sum())
                row["regime_h"] = float(cal.attrs["regime_h"][model]) \
                    if method == "regime" else np.nan
                row["regime_twc_rows"] = cal.attrs.get("regime_twc_rows", np.nan)
                if method == "regime":
                    regime[sid] = {k: cal.attrs[k] for k in
                                   ("regime_h", "regime_twc_rows", "regime_twc_rows_by_h")}
                f_rows.append(row)

                upper = cal.pivot(index="anchor", columns="symbol", values="upper")
                for variant, ws in VARIANTS:
                    weights = {}
                    for a in anchors:
                        names = members[a][ws]
                        up = (upper.loc[a].reindex(names) if a in upper.index
                              else pd.Series(np.nan, index=names))
                        weights[a] = target_weights(up, corr[(a, ws)], cfg)
                    a_rows.append({"setting": sid, "kind": "forecast", "model": model,
                                   "method": method, "alpha": alpha, "variant": variant,
                                   **backtest(weights)})

    say("baselines ...")
    fixed = {k: backtest(baseline_weights(k, anchors, panel, cfg)) for k in ("spy", "6040")}
    for variant, ws in VARIANTS:
        for kind in BASELINES:
            if kind in fixed:
                m = dict(fixed[kind])
            else:
                m = backtest(baseline_weights(
                    "equal", anchors, panel, cfg,
                    assets=lambda a, ws=ws: members[pd.Timestamp(a)][ws]))
            a_rows.append({"setting": kind, "kind": "baseline", "model": None,
                           "method": None, "alpha": np.nan, "variant": variant, **m})

    alloc = pd.DataFrame(a_rows)
    _add_passes(alloc, cfg.alphas[0])
    return {"forecast": pd.DataFrame(f_rows), "alloc": alloc,
            "fallbacks": int(sum(fallbacks_by_model.values())),
            "fallbacks_by_model": fallbacks_by_model, "missing_dividends": missing_divs,
            "regime": regime, "train": (t0, t1), "n_anchors": len(anchors),
            "n_symbols": len(ever), "last_anchor_label_end": pd.Timestamp(le.max())}


def _metric_dict(row: pd.Series) -> dict:
    return {k: (float(v) if v is not None else np.nan) for k, v in row.items()}


def _add_passes(alloc: pd.DataFrame, baseline_alpha: float) -> None:
    """pass_* columns (object: True / False / None) in place; see the module docstring."""
    cols = ["exceed_rate", "cvar95", "mdd", "sharpe"]
    spy = {v: _metric_dict(alloc.loc[(alloc["setting"] == "spy")
                                     & (alloc["variant"] == v), cols].iloc[0])
           for v in alloc["variant"].unique()}
    out = {k: [] for k in PASS_KEYS}
    for _, row in alloc.iterrows():
        m = _metric_dict(row[cols])
        raw, alpha = None, baseline_alpha
        if row["kind"] == "forecast":
            alpha = float(row["alpha"])
            if row["method"] != "none":
                sel = alloc[(alloc["kind"] == "forecast") & (alloc["model"] == row["model"])
                            & (alloc["method"] == "none") & (alloc["alpha"] == row["alpha"])
                            & (alloc["variant"] == row["variant"])]
                raw = _metric_dict(sel[cols].iloc[0])
        p = passes(m, spy[row["variant"]], raw, alpha)
        for k in PASS_KEYS:
            out[k].append(p[k])
    for k in PASS_KEYS:
        alloc[f"pass_{k}"] = pd.Series(out[k], index=alloc.index, dtype=object)
