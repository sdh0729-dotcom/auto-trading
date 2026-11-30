"""The calibrated upper bound of one symbol's next-5-day volatility, for other pockets
(spec §6.6: a public function, not wired into swing sizing).

Anchor. The week of the last Friday <= asof; its anchor is the last stored trading day of
that week (a Thursday when Friday is a holiday). A running week is never used, even when
its bars are stored. Prices are loaded from `lab.history_start` through that Friday only,
so nothing after asof is read; forecasts and calibration at the anchor use returns up to it
and labels realized by it (run's walk-forward and calibration).

Setting. Without `setting`, model|method come from the forward registration's first setting,
else from the best (valid Sharpe) recommendation of the latest `alloc validate` run on the
current valid period, else ewma|time; the `alpha` argument decides the level. An explicit
setting is used as given and must carry that alpha.
With a forward registration, its frozen config and train period are used for every call.

Rows. A per-symbol model (hv, ewma, garch, har) runs on the symbol and SPY (which keeps the
trading calendar): its rows do not depend on other symbols. A pooled model (lgbm, qlgbm)
runs on the research pool as of the anchor, in the order symbols joined it (the registered
order for anchors after the registration's data cutoff, as `forward run`); a symbol that
never joined the pool is forecast but never trained on (its presence still shifts the
category codes of the symbols sorted after it).

Regime calibration uses the train-frozen h (the registered one for a registered setting,
else run.frozen_choices) and z statistics from rows ending by the train end, with the
with_stocks choice; asof before the train end is refused.

Seal. With an alloc period record, every asof after the valid end is refused unless the
current cycle already opened an alloc seal ticket for the market: such a call reads the
sealed window (also for asof after the data cutoff, through its history and calibration).
The refusal comes before any price read. Without a record nothing is sealed.

Dividends come from the forward-only cache (dividends.load_forward_dividends: refetched on
every call; the shared cache and research/ are never written).
"""
from __future__ import annotations

import math
from datetime import date, timedelta

import pandas as pd

from autotrade import pipeline
from autotrade.alloc import dividends as dv
from autotrade.alloc import forward as alloc_forward
from autotrade.alloc import run as alloc_run
from autotrade.alloc.calibrate import CALIBRATIONS, MIN_SCORES
from autotrade.alloc.config import AllocConfig, load_alloc_config
from autotrade.alloc.final import DECISION_VARIANT, latest_validate
from autotrade.alloc.models import MODELS, POOLED
from autotrade.alloc.record import pending_alloc_record
from autotrade.alloc.targets import features, forward_rv, label_end, weekly_anchors
from autotrade.alloc.universe import stock_universe
from autotrade.alloc.walkforward import walk_forward
from autotrade.config import load_lab
from autotrade.data.store import load_panel, stored_dates
from autotrade.forward import forward_path
from autotrade.validate import periods as period_store
from autotrade.validate.periods import PeriodError
from autotrade.validate.seal import SealRegistry

DEFAULT_MODEL_METHOD = ("ewma", "time")
NEVER = pd.Timestamp.max          # pool_since of a symbol that never trains a pooled model


def upper_vol(symbol: str, asof: date, alpha: float = 0.90, market: str = "us",
              setting: str | None = None) -> float:
    """Calibrated annualized 5-day vol upper bound of `symbol` at the last weekly anchor
    <= asof, from data <= asof only (see the module docstring). NaN when the symbol has no
    stored data or no bar at the anchor, the week is not stored, or the history is too short
    (no forecast, or fewer than MIN_SCORES scores for a calibrated method). LabError: bad
    setting or alpha, asof after the valid end without a seal ticket, regime before the
    train end."""
    pipeline._check_market(market)
    pipeline._refuse_limited(market)
    asof = pd.Timestamp(asof).date()
    rec = _alloc_record(market)
    _guard_seal(market, rec, asof)
    reg = (alloc_forward.load_record(market)
           if forward_path(alloc_forward.POCKET, market).exists() else None)
    cfg = (alloc_forward.registered_config(reg) if reg else load_alloc_config(market))
    model, method, alpha = _resolve(market, cfg, rec, reg, alpha, setting)
    sid = alloc_run.setting_id(model, method, alpha)

    friday = asof - timedelta(days=(asof.weekday() - 4) % 7)
    monday = pd.Timestamp(friday - timedelta(days=4))
    dates = stored_dates(market, symbol)
    if dates is None or not ((dates >= monday) & (dates <= pd.Timestamp(friday))).any():
        return math.nan

    train_end, frozen = None, {}
    if method == "regime":
        train_end, frozen = _regime_choices(market, cfg, reg, sid, asof)

    loaded = _load(market, cfg, model, symbol, friday)
    if loaded is None:
        return math.nan
    panel, symbols, pool_since = loaded
    idx = panel.close.index
    anchors = weekly_anchors(idx)
    anchor = anchors[-1]
    if reg and anchor > pd.Timestamp(reg["data_cutoff"]):         # forward run's row order
        order = [s for s in reg["symbol_order"] if s in symbols]
        symbols = order + [s for s in symbols if s not in set(order)]

    divs = dv.load_forward_dividends(symbols)
    failed = [s for s in cfg.etfs
              if s in symbols and s in dv.missing_dividends() and divs[s].empty]
    if failed:
        raise pipeline.LabError(
            f"dividend fetch failed for {', '.join(failed)} and no cache exists: total "
            "returns would silently exclude distributions; check the network and retry")
    r = dv.total_log_returns(panel.close[symbols], divs)
    feats = features(r, panel, anchors, market_symbol=alloc_run.MARKET_SYMBOL)
    fc = walk_forward(r, feats, forward_rv(r, anchors, cfg.horizon),
                      label_end(idx, anchors, cfg.horizon), anchors, models=(model,),
                      alphas=cfg.alphas, pool_since=pool_since)
    fm = fc[fc["symbol"] == symbol].reset_index(drop=True)    # scores pool per symbol
    at = (fm["anchor"] == anchor).to_numpy()
    if not at.any():
        return math.nan
    calib = alloc_run._frozen_calib(cfg, idx, train_end, frozen)
    cals, _ = calib(model, method, alpha, fm, feats, {DECISION_VARIANT: at})
    row = cals[DECISION_VARIANT][at].iloc[0]
    if method != "none" and row["n_scores"] < MIN_SCORES:
        return math.nan
    upper = float(row["upper"])
    return upper if math.isfinite(upper) and upper > 0 else math.nan


def _alloc_record(market: str) -> period_store.PeriodRecord | None:
    try:
        return period_store.load_record(pipeline.periods_path("alloc", market))
    except PeriodError as e:
        raise pipeline.LabError(str(e)) from e


def _guard_seal(market: str, rec, asof: date) -> None:
    """LabError for an asof after the valid end while the seal is unopened; reads no
    price."""
    if rec is None or asof <= rec.periods.valid[1]:
        return
    registry = SealRegistry(pipeline.seal_path(), load_lab().criteria.max_final_candidates)
    if not any(t.cycle == rec.cycle for t in registry.tickets("alloc", market)):
        raise pipeline.LabError(
            f"asof {asof} is after the valid end {rec.periods.valid[1]} of alloc/{market}, "
            f"so it reads the sealed window, and the seal is not opened in cycle "
            f"{rec.cycle}: upper_vol reads nothing there before `lab alloc verify --final`")


def _resolve(market: str, cfg: AllocConfig, rec, reg, alpha: float,
             setting: str | None) -> tuple[str, str, float]:
    """(model, method, alpha) of the call (see the module docstring)."""
    level = next((a for a in cfg.alphas if math.isclose(a, alpha)), None)
    if level is None:
        raise pipeline.LabError(f"alpha {alpha!r} is not one of "
                                f"{', '.join(f'{a:.2f}' for a in cfg.alphas)}")
    if setting is None:
        base = reg["settings"][0]["setting"] if reg else _recommended(market, rec)
        model, method = base.split("|")[:2] if base else DEFAULT_MODEL_METHOD
        return model, method, level
    parts = setting.strip().split("|")
    if len(parts) != 3:
        raise pipeline.LabError(f"setting must be model|method|alpha, got {setting!r}")
    model, method, text = parts
    if model not in MODELS or method not in CALIBRATIONS:
        raise pipeline.LabError(f"unknown model or method in setting {setting!r}")
    try:
        own = float(text)
    except ValueError:
        raise pipeline.LabError(f"setting alpha must be a number, got {text!r}") from None
    if not math.isclose(own, level):
        raise pipeline.LabError(f"setting {setting} conflicts with alpha={alpha}: pass the "
                                "matching alpha")
    return model, method, level


def _recommended(market: str, rec) -> str | None:
    """The recommended setting with the best valid Sharpe of the latest validate run."""
    if rec is None:
        return None
    rows = latest_validate(market, tuple(d.isoformat() for d in rec.periods.valid))
    best, best_sharpe = None, -math.inf
    for p, m in zip(rows["params"], rows["metrics"]):
        if m.get("recommended") and p.get("variant") == DECISION_VARIANT:
            sharpe = float(m.get("sharpe", math.nan))
            if best is None or sharpe > best_sharpe:
                best = alloc_run.setting_id(p["model"], p["method"], float(p["alpha"]))
                best_sharpe = sharpe
    return best


def _regime_choices(market: str, cfg: AllocConfig, reg, sid: str,
                    asof: date) -> tuple[date, dict]:
    """(train end, {sid: {variant: h}}), frozen on the train period."""
    if reg:
        train = tuple(date.fromisoformat(d) for d in reg["train"])
    else:
        try:
            train = pending_alloc_record(market)[0].periods.train
        except PeriodError as e:
            raise pipeline.LabError(str(e)) from e
    if asof < train[1]:
        raise pipeline.LabError(
            f"regime choices are fitted on the train period ending {train[1]}: they are not "
            f"available for asof {asof} (use another method)")
    for s in reg["settings"] if reg else ():
        if s["setting"] == sid and s["regime_h"]:
            return train[1], {sid: s["regime_h"]}
    frozen = alloc_run.frozen_choices(market, cfg, train, [sid], forward_dividends=True)
    return train[1], frozen["regime_h"]


def _load(market: str, cfg: AllocConfig, model: str, symbol: str, end: date):
    """(panel through `end`, forecast symbols, pool_since) for one model; None when the
    week of `end` has no stored trading day."""
    market_symbol = alloc_run.MARKET_SYMBOL
    if stored_dates(market, market_symbol) is None:
        return None
    start = load_lab().history_start
    if model in POOLED:
        lacking = [s for s in cfg.etfs if stored_dates(market, s) is None]
        if lacking:
            raise pipeline.LabError(f"no stored {market} prices for {', '.join(lacking)}: "
                                    f"run `lab collect --market {market}` first")
        names = alloc_run._panel_symbols(market, cfg.etfs + [cfg.cash, symbol])
    else:
        names = list(dict.fromkeys([market_symbol, symbol]))
    panel = load_panel(market, names, start, end)
    idx = panel.close.index
    if not len(idx) or idx[-1] < pd.Timestamp(end - timedelta(days=4)):
        return None
    if model not in POOLED:
        return panel, names, None
    pool = alloc_run._pool_since(weekly_anchors(idx), stock_universe(panel, panel.meta, cfg),
                                 cfg)
    if symbol not in pool:
        pool[symbol] = NEVER
    return panel, list(pool), pool
