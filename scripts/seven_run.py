"""Seven-indicator sum study runner (docs/superpowers/specs/2026-12-10-seven-indicator-design.md).

  uv run python scripts/seven_run.py OUT.json [RANDOM_RUNS]

Prints and writes aggregate figures only (no symbols, no prices). Data comes from
AUTOTRADE_DATA through data.CUTOFF; nothing is written under research/."""
from __future__ import annotations

import json
import sys
import time
from datetime import date

import numpy as np
import pandas as pd

from autotrade.data.store import load_bars
from autotrade.flows import data, evaluate
from autotrade.study import combined, seven, us_stocks
from autotrade.validate.stats import t_stat

RANDOM_RUNS = 200
BAND_SEEDS = range(1, 21)
B_START = date(2016, 1, 4)
A_START = evaluate.TRAIN_PREDICT_FROM
WINDOWS = {"train": (evaluate.TRAIN_PREDICT_FROM, evaluate.TRAIN[1]),
           "valid": evaluate.VALID}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def plain(fig: dict) -> dict:
    return evaluate._plain(fig)


def between(frame: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    return frame.loc[(frame.index >= pd.Timestamp(start)) & (frame.index <= pd.Timestamp(end))]


def vs_index(fig: dict) -> dict:
    days = fig["returns"].index
    index = evaluate._index_returns(days)
    total = evaluate._total(index)
    return {"index_annual": evaluate._annual(total, len(days)),
            "diff_t": t_stat((fig["returns"] - index).to_numpy())}


def randoms(mask: pd.DataFrame, panel, costs, start, end, runs) -> dict:
    part = between(mask, start, end)
    got = [seven.account(us_stocks.random_scores(part, s), panel, costs, start, end)[0]["annual"]
           for s in range(runs)]
    return {"median": float(np.median(got)), "p95": float(np.percentile(got, 95)),
            "p05": float(np.percentile(got, 5)), "runs": runs, "values": got}


def rule(total_sum, mask, panel, costs, start, end, seed=0, sell=True):
    scores = seven.entry_scores(total_sum, mask, start, end, seed)
    return seven.account(scores, panel, costs, start, end,
                         seven.bearish(total_sum) if sell else None)


def crossing(total_sum: pd.DataFrame) -> pd.DataFrame:
    """Exploratory: bullish only on the day the sum reaches +2 from below."""
    prev = total_sum.shift(1)
    return total_sum.where((total_sum >= seven.BULL) & (prev < seven.BULL))


def rule_block(total_sum, mask, panel, costs, start, end, runs, band=True) -> dict:
    fig, fills = rule(total_sum, mask, panel, costs, start, end)
    out = {**plain(fig), **vs_index(fig), "concentration": seven.concentration(fills),
           "yearly": seven.yearly(fig["returns"]),
           "index_yearly": seven.yearly(evaluate._index_returns(fig["returns"].index))}
    rows = between(mask, start, end)
    out["bull_per_day"] = float(between(total_sum, start, end).where(rows).ge(seven.BULL)
                                .sum(axis=1).mean())
    out["universe_per_day"] = float(rows.sum(axis=1).mean())
    if band:
        vals = [rule(total_sum, mask, panel, costs, start, end, s)[0]["annual"]
                for s in BAND_SEEDS]
        out["seed_band"] = {"min": min(vals), "median": float(np.median(vals)), "max": max(vals)}
    if runs:
        out["random_common"] = randoms(mask, panel, costs, start, end, runs)
        own = mask & total_sum.notna()
        out["random_own"] = randoms(own, panel, costs, start, end, runs)
    out["_returns"] = fig["returns"]
    return out


def prediction(sig, panel, mask, start, end) -> dict:
    out = {}
    score = between(sig["sum"], start, end).where(between(mask, start, end))
    for h in (1, 5, 20):
        fwd = between(seven.forward_excess(panel, mask, h), start, end)
        ic = seven.daily_ic(score, fwd)
        sp = seven.spread(score, fwd)
        sp3 = seven.spread(score, fwd, 3, -3)
        out[h] = {"ic": seven.summary(ic, h - 1), "spread": seven.summary(sp, h - 1),
                  "spread_3": seven.summary(sp3, h - 1),
                  "by_score": seven.by_score(score, fwd, h - 1),
                  "_ic": ic, "_spread": sp}
    return out


def contributions(sig, panel, mask, start, end, h) -> dict:
    rows = between(mask, start, end)
    fwd = between(seven.forward_excess(panel, mask, h), start, end)
    part = {k: between(sig[k], start, end).where(rows) for k in (*seven.INDICATORS, "sum")}
    full_ic = seven.daily_ic(part["sum"], fwd)
    out = {"full": seven.summary(full_ic, h - 1), "single": {}, "loo": {}, "loo_diff": {}}
    for k in seven.INDICATORS:
        out["single"][k] = seven.summary(seven.daily_ic(part[k], fwd), h - 1)
        out["single"][k]["bull_share"] = float((part[k] == 1).sum().sum() / part[k].notna().sum().sum())
        out["single"][k]["bear_share"] = float((part[k] == -1).sum().sum() / part[k].notna().sum().sum())
        loo = seven.total(part, [n for n in seven.INDICATORS if n != k])
        loo_ic = seven.daily_ic(loo, fwd)
        out["loo"][k] = seven.summary(loo_ic, h - 1)
        diff = (full_ic - loo_ic).dropna()
        out["loo_diff"][k] = seven.summary(diff, h - 1)
        sp = seven.spread(loo, fwd)
        out["loo"][k]["spread"] = seven.summary(sp, h - 1)["mean"]
    trend, rev = seven.total(part, seven.TREND), seven.total(part, seven.REVERSAL)
    out["trend"] = seven.summary(seven.daily_ic(trend, fwd), h - 1)
    out["reversal"] = seven.summary(seven.daily_ic(rev, fwd), h - 1)
    a, b = trend.sub(trend.mean(axis=1), axis=0), rev.sub(rev.mean(axis=1), axis=0)
    corr = (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    out["trend_rev_corr"] = float(corr.mean())
    known = trend.notna() & rev.notna()
    both = known & (trend != 0) & (rev != 0)
    opposite = both & (np.sign(trend) != np.sign(rev))
    out["opposite_share"] = float(opposite.sum().sum() / known.sum().sum())
    out["both_nonzero_share"] = float(both.sum().sum() / known.sum().sum())
    out["_full_ic"] = full_ic
    return out


def by_regime(series: pd.Series, up: pd.Series, lag: int) -> dict:
    up = up.reindex(series.index)
    return {"up": seven.summary(series[up == True], lag),            # noqa: E712
            "down": seven.summary(series[up == False], lag)}         # noqa: E712


def yearly_stats(series: pd.Series, lag: int) -> dict:
    return {int(y): seven.summary(s, lag) for y, s in series.groupby(series.index.year)}


def strip(obj):
    if isinstance(obj, dict):
        return {str(k): strip(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [strip(v) for v in obj]
    return obj


def main(path: str, runs: int) -> None:
    np.seterr(all="ignore")
    panel, _ = data.load_research()
    log("panel", panel.close.shape)
    sig = seven.signal_frames(panel)
    costs = evaluate._costs(panel)
    bars = load_bars("kr", evaluate.INDEX_SYMBOL)
    index_close = bars["close"].loc[bars.index <= pd.Timestamp(data.CUTOFF)]
    up = seven.regime(index_close, panel.close.index)
    out: dict = {"hypotheses": {}}
    end = data.CUTOFF

    # ---------------- universe B: listed and delisted, 2016-2024
    mask_b = data.eligible(panel, False)
    mask_b.loc[mask_b.index < pd.Timestamp(B_START)] = False
    log("B prediction")
    pred_b = prediction(sig, panel, mask_b, B_START, end)
    contrib = {h: contributions(sig, panel, mask_b, B_START, end, h) for h in (20, 5)}
    log("B rule")
    rb = rule_block(sig["sum"], mask_b, panel, costs, B_START, end, runs)
    ex = rb["_returns"] - evaluate._index_returns(rb["_returns"].index)
    out["B"] = {
        "prediction": pred_b, "contributions": contrib, "rule": rb,
        "regime_share_up": float(up.loc[between(mask_b, B_START, end).index].mean()),
        "yearly_ic20": yearly_stats(pred_b[20]["_ic"], 19),
        "yearly_spread20": yearly_stats(pred_b[20]["_spread"], 19),
        "regime_ic20": by_regime(pred_b[20]["_ic"], up, 19),
        "regime_spread20": by_regime(pred_b[20]["_spread"], up, 19),
        "regime_ic5": by_regime(pred_b[5]["_ic"], up, 4),
        "regime_account_excess": by_regime(ex, up.shift(1), 0),
        "windows": {},
        "explore": {},
    }
    for name, (s, e) in WINDOWS.items():
        fig, fills = rule(sig["sum"], mask_b, panel, costs, s, e)
        out["B"]["windows"][name] = {**plain(fig), **vs_index(fig)}
    trend = seven.total(sig, seven.TREND)
    rev = seven.total(sig, seven.REVERSAL)
    for label, frame in (("crossing", crossing(sig["sum"])), ("trend_only", trend),
                         ("reversal_only", rev)):
        sell = frame if label != "crossing" else sig["sum"]
        scores = seven.entry_scores(frame, mask_b, B_START, end, 0)
        fig, _ = seven.account(scores, panel, costs, B_START, end, seven.bearish(sell))
        out["B"]["explore"][label] = {**plain(fig), **vs_index(fig)}
    fig, _ = rule(sig["sum"], mask_b, panel, costs, B_START, end, sell=False)
    out["B"]["explore"]["no_bear_sell"] = {**plain(fig), **vs_index(fig)}
    log("B done")

    # ---------------- universe A: the combined model's
    mask_a = combined.universe(panel)
    mask_a.loc[mask_a.index < pd.Timestamp(evaluate.TRAIN[0])] = False
    out["A"] = {"prediction": prediction(sig, panel, mask_a, A_START, end), "windows": {}}
    for name, (s, e) in WINDOWS.items():
        log("A", name)
        w = {"rule": rule_block(sig["sum"], mask_a, panel, costs, s, e, runs)}
        p_a, X, m_a = combined.inputs(e)
        cs = combined._scores(p_a, X, m_a, s, e)
        cfig, cfills = seven.account(cs, panel, costs, s, e)
        w["combined"] = {**plain(cfig), **vs_index(cfig),
                         "concentration": seven.concentration(cfills)}
        total_sum = sig["sum"]
        r = total_sum.index.get_indexer(cs.index.get_level_values("date"))
        c = total_sum.columns.get_indexer(cs.index.get_level_values("symbol"))
        s_at = pd.Series(total_sum.to_numpy()[r, c], index=cs.index)
        ofig, _ = seven.account(cs[~(s_at <= seven.BEAR)], panel, costs, s, e)
        w["overlay_drop_bear"] = {**plain(ofig), **vs_index(ofig),
                                  "diff_t_vs_combined": t_stat(
                                      (ofig["returns"] - cfig["returns"]).to_numpy()),
                                  "dropped_share": float((s_at <= seven.BEAR).mean())}
        bfig, _ = seven.account(cs[s_at >= seven.BULL], panel, costs, s, e)
        w["explore_combined_bull_only"] = {**plain(bfig), **vs_index(bfig),
                                           "diff_t_vs_combined": t_stat(
                                               (bfig["returns"] - cfig["returns"]).to_numpy())}
        w["universe_random"] = w["rule"]["random_common"]
        out["A"]["windows"][name] = w
        log("A", name, "rule", round(w["rule"]["annual"], 3), "combined", round(w["combined"]["annual"], 3))

    # ---------------- hypothesis family (24), Holm
    tests = {}
    for h in (1, 5, 20):
        tests[f"ic_h{h}"] = pred_b[h]["ic"]["t"]
        tests[f"spread_h{h}"] = pred_b[h]["spread"]["t"]
    for k in seven.INDICATORS:
        tests[f"single_{k}"] = contrib[20]["single"][k]["t"]
        tests[f"loo_diff_{k}"] = contrib[20]["loo_diff"][k]["t"]
    tests["trend_ic"] = contrib[20]["trend"]["t"]
    tests["reversal_ic"] = contrib[20]["reversal"]["t"]
    tests["rule_vs_index_B"] = rb["diff_t"]
    tests["overlay_vs_combined"] = out["A"]["windows"]["valid"]["overlay_drop_bear"]["diff_t_vs_combined"]
    out["hypotheses"] = seven.holm(tests)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(strip(out), f, ensure_ascii=False, indent=1, default=float)
    log("written", path)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else RANDOM_RUNS)
