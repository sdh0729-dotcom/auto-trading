"""Seven-indicator overlays on the combined model
(docs/superpowers/specs/2026-12-10-seven-overlay-design.md).

  uv run python scripts/seven_overlay_run.py train OUT.json VARIANT...   # grids on the train window
  uv run python scripts/seven_overlay_run.py valid OUT.json VARIANT...   # once per variant
  uv run python scripts/seven_overlay_run.py diag OUT.json VARIANT...    # descriptive checks
  uv run python scripts/seven_overlay_run.py replicate OUT.json          # V5r, 2017-2019
  uv run python scripts/seven_overlay_run.py family OUT.json             # Holm/BH over the log

Data through data.CUTOFF only. Combined-model scores are cached under OVERLAY_CACHE (default: a
`cache` folder next to OUT.json). Writes research/seven-overlay-log.jsonl (aggregates only, no
symbols or prices) and OUT.json."""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from autotrade.data.store import load_bars
from autotrade.flows import data, evaluate, features, model
from autotrade.study import combined, overlay, seven, us_stocks

RANDOM_RUNS = 200
WINDOWS = {"train": (evaluate.TRAIN_PREDICT_FROM, evaluate.TRAIN[1]), "valid": evaluate.VALID}
H0 = {"variant": "H0_drop_bear", "t": -0.94,
      "note": "seven-indicator study: drop combined candidates with seven-sum <= -2 (valid)"}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ---------------------------------------------------------------- shared inputs
class Ctx:
    def __init__(self, cache: Path):
        np.seterr(all="ignore")
        self.panel, _ = data.load_research()
        self.raw = seven.raw_frames(self.panel)
        self.mask = combined.universe(self.panel)
        self.mask.loc[self.mask.index < pd.Timestamp(evaluate.TRAIN[0])] = False
        self.costs = evaluate._costs(self.panel)
        bars = load_bars("kr", evaluate.INDEX_SYMBOL)
        close = bars["close"].loc[bars.index <= pd.Timestamp(data.CUTOFF)]
        self.up = seven.regime(close, self.panel.close.index)
        self.cache = cache
        self._scores: dict[str, pd.Series] = {}
        self._weights: dict[str, dict] = {}
        log("inputs", self.panel.close.shape)

    def scores(self, window: str) -> pd.Series:
        if window not in self._scores:
            path = self.cache / f"combined_{window}.parquet"
            if path.exists():
                s = pd.read_parquet(path).iloc[:, 0]
            else:
                start, end = WINDOWS[window]
                p, X, m = combined.inputs(end)
                s = combined._scores(p, X, m, start, end)
                self.cache.mkdir(parents=True, exist_ok=True)
                s.to_frame().to_parquet(path)
            self._scores[window] = s.rename("score")
        return self._scores[window]

    def account(self, scores: pd.Series, window: str):
        start, end = WINDOWS[window]
        return seven.account(scores, self.panel, self.costs, start, end)


# ---------------------------------------------------------------- variants
def parts_of(variant: str, ctx: Ctx) -> dict[str, pd.DataFrame]:
    if variant == "V1a":
        return overlay.reversal_states(ctx.raw)
    if variant in ("V1b", "V6"):
        return overlay.reversal_values(ctx.raw)
    if variant in ("V2", "V7"):
        return overlay.ma_reversed(ctx.raw)
    raise KeyError(variant)


GRIDS = {"V1a": overlay.LAMBDAS, "V1b": overlay.LAMBDAS, "V2": overlay.LAMBDAS, "V1c": (1, 2),
         "V3": (None,), "V4": (0.1, 0.2), "V5": (None,),
         "V6": (0.05, 0.1, 0.25), "V7": (0.05, 0.1, 0.25), "V8": (None,)}
BLENDS = ("V6", "V7")
EXPLORE = ("V2", "V7")
MODEL_VARIANTS = {"V3": "seven", "V5": "short", "V8": "rsweak"}
GATED = ("V8",)             # train gate fixed in 2026-12-11-relative-strength-design.md
GATE_T = 1.0
PASS_T = 2.0
FILTERS = ("V1c", "V4")
NO_WEIGHTS = ("V1c", "V3", "V4", "V5", "V8")


def model_scores(variant: str, ctx: Ctx, window: str) -> pd.Series:
    """The combined model refit walking forward with the variant's extra features."""
    path = ctx.cache / f"{variant}_{window}.parquet"
    if path.exists():
        return pd.read_parquet(path).iloc[:, 0].rename("score")
    start, end = WINDOWS[window]
    p, X, m = combined.inputs(end)
    add = overlay.extra_features(p, m, MODEL_VARIANTS[variant])
    if not add.index.equals(X.index):
        raise SystemExit("extra feature rows differ from the combined model's rows")
    X = X.join(add)
    y = features.label(p, m, combined.HORIZON)
    s = model.walk_forward(X, y, p.close.index, start, end, combined.HORIZON)
    ctx.cache.mkdir(parents=True, exist_ok=True)
    s.to_frame().to_parquet(path)
    log(variant, window, "model scores", len(s), "features", X.shape[1])
    return s.rename("score")


def weights_of(variant: str, ctx: Ctx) -> dict:
    """IC weights measured on the train data only (dates up to the last day whose 20-day
    forward return ends inside the train window)."""
    if variant not in ctx._weights:
        if variant in NO_WEIGHTS:
            ctx._weights[variant] = {"ics": {}, "weights": {}}
        else:
            parts = parts_of(variant, ctx)
            fwd = seven.forward_excess(ctx.panel, ctx.mask, overlay.IC_HORIZON)
            last = overlay.ic_last_day(ctx.panel.close.index, evaluate.TRAIN[1])
            ics = overlay.train_ics(parts, fwd, ctx.mask, evaluate.TRAIN[0], last)
            ctx._weights[variant] = {"ics": ics, "weights": overlay.ic_weights(ics),
                                     "ic_last_day": last.isoformat()}
    return ctx._weights[variant]


def bonus_frame(variant: str, ctx: Ctx, weights: dict) -> pd.DataFrame:
    parts = parts_of(variant, ctx)
    if variant != "V1a":                       # continuous values enter as daily ranks
        parts = {k: overlay.centred_rank(f, ctx.mask) for k, f in parts.items()}
    return overlay.weighted(parts, weights)


def build(variant: str, param, ctx: Ctx, window: str) -> pd.Series:
    if variant in MODEL_VARIANTS:
        return model_scores(variant, ctx, window)
    s = ctx.scores(window)
    if variant == "V4":
        return overlay.drop(s, overlay.lookup(overlay.surge(ctx.panel.close, ctx.mask, param),
                                              s.index))
    if variant == "V1c":
        st = overlay.reversal_states(ctx.raw)
        total = st["rsi"].fillna(0) + st["bb"].fillna(0) + st["stoch"].fillna(0)
        return overlay.drop(s, overlay.lookup(total, s.index) <= -param)
    w = weights_of(variant, ctx)["weights"]
    bonus = overlay.lookup(bonus_frame(variant, ctx, w), s.index)
    if variant in BLENDS:
        return overlay.blend(s, bonus, param)
    return overlay.rerank(s, bonus, param)


def pick_diff(ctx: Ctx, variant: str, window: str) -> dict:
    """Path-free top-10 20-day excess, variant less the combined score (NW lag 19): the
    pre-registered primary measure of the gated variants."""
    start, end = WINDOWS[window]
    days = ctx.panel.close.index
    fwd = seven.forward_excess(ctx.panel, ctx.mask, overlay.IC_HORIZON)
    fwd = fwd.loc[fwd.index <= pd.Timestamp(overlay.ic_last_day(days, end))]
    base = overlay.pick_excess(ctx.scores(window), fwd)
    mine = overlay.pick_excess(build(variant, None, ctx, window), fwd)
    return seven.summary((mine - base).dropna(), 19)


def quintiles(ctx: Ctx, window: str) -> dict:
    """Descriptive only: mean next-20-day excess by rs_dn20 quintile of each day."""
    start, end = WINDOWS[window]
    days = ctx.panel.close.index
    fwd = seven.forward_excess(ctx.panel, ctx.mask, overlay.IC_HORIZON)
    fwd = fwd.loc[(fwd.index <= pd.Timestamp(overlay.ic_last_day(days, end)))
                  & (fwd.index >= pd.Timestamp(start)) & (fwd.index <= pd.Timestamp(end))]
    rs = overlay.rsweak_frames(ctx.panel, ctx.mask)["rs_dn20"].reindex(
        index=fwd.index, columns=fwd.columns).where(ctx.mask.reindex(
            index=fwd.index, columns=fwd.columns, fill_value=False))
    rank = rs.rank(axis=1, pct=True)
    out = {}
    for q in range(5):
        sel = (rank > q / 5) & (rank <= (q + 1) / 5)
        out[q + 1] = seven.summary(fwd.where(sel).mean(axis=1).dropna(), 19)["mean"]
    return out


def short(fig: dict) -> dict:
    keep = ("total", "annual", "sharpe", "mdd", "n_trades", "profit_factor", "top_removed")
    return {k: fig[k] for k in keep}


# ---------------------------------------------------------------- stages
def train(ctx: Ctx, variants: list[str]) -> dict:
    base, _ = ctx.account(ctx.scores("train"), "train")
    out = {"baseline": short(base), "variants": {}}
    log("train baseline", round(base["annual"], 4), round(base["sharpe"], 3))
    for v in variants:
        w = weights_of(v, ctx)
        if v not in NO_WEIGHTS and w["weights"] is None:
            row = {"variant": v, "stage": "train", "dropped": "no positive train IC", **w}
            overlay.append(row)
            out["variants"][v] = row
            log(v, "dropped")
            continue
        grid = []
        for p in GRIDS[v]:
            fig, _ = ctx.account(build(v, p, ctx, "train"), "train")
            grid.append({"param": p, **short(fig),
                         "diff": overlay.diff_stats(fig["returns"], base["returns"])})
            log(v, p, round(fig["annual"], 4), round(fig["sharpe"], 3))
        best = max(grid, key=lambda r: -np.inf if r["sharpe"] != r["sharpe"] else r["sharpe"])
        row = {"variant": v, "stage": "train", "window": [str(d) for d in WINDOWS["train"]],
               "explore": v in EXPLORE, "grid_size": len(grid), "selected": best["param"],
               "baseline": short(base), "grid": grid, **w,
               "beats_baseline_on_train": bool(best["sharpe"] > base["sharpe"])}
        if v in GATED:
            gate = pick_diff(ctx, v, "train")
            row.update({"pick_diff": gate, "train_gate": bool(gate["mean"] > 0
                                                              and gate["t"] >= GATE_T),
                        "quintiles": quintiles(ctx, "train")})
            log(v, "train gate", row["train_gate"], round(gate["mean"] * 100, 3),
                round(gate["t"], 2))
        overlay.append(row)
        out["variants"][v] = row
    return out


def selected(variant: str):
    rows = [r for r in overlay.read_log() if r["variant"] == variant and r["stage"] == "train"]
    if not rows or "selected" not in rows[-1]:
        raise SystemExit(f"{variant}: no train selection in the log")
    return rows[-1]["selected"]


def yearly(r: pd.Series) -> dict:
    return {int(y): float((1 + x).prod() - 1) for y, x in r.groupby(r.index.year)}


def overlap(a: pd.DataFrame, b: pd.DataFrame) -> float:
    ka = set(zip(a["symbol"], a["entry_date"]))
    kb = set(zip(b["symbol"], b["entry_date"]))
    return len(ka & kb) / max(len(kb), 1)


def valid(ctx: Ctx, variants: list[str], randoms: dict) -> dict:
    s = ctx.scores("valid")
    base, base_fills = ctx.account(s, "valid")
    days = base["returns"].index
    index = evaluate._index_returns(days)
    if "common" not in randoms:
        start, end = WINDOWS["valid"]
        part = ctx.mask.loc[(ctx.mask.index >= pd.Timestamp(start))
                            & (ctx.mask.index <= pd.Timestamp(end))]
        randoms["common"] = [ctx.account(us_stocks.random_scores(part, k), "valid")[0]["annual"]
                             for k in range(RANDOM_RUNS)]
        log("random common done")
    up = ctx.up.shift(1).reindex(days)
    out = {"baseline": {**short(base), "index_annual": evaluate._annual(
        evaluate._total(index), len(days)), "yearly": yearly(base["returns"]),
        "concentration": seven.concentration(base_fills),
        "random_rank": overlay.rank_in(base["annual"], randoms["common"])},
        "random_common": {"median": float(np.median(randoms["common"])),
                          "p95": float(np.percentile(randoms["common"], 95))},
        "variants": {}}
    for v in variants:
        if overlay.validated(v):
            raise SystemExit(f"{v} was already validated once")
        p = selected(v)
        if v in GATED:
            gated = [r for r in overlay.read_log() if r["variant"] == v and r["stage"] == "train"]
            if not gated or gated[-1].get("train_gate") is not True:
                raise SystemExit(f"{v}: the train gate was not passed; not validated")
        scores = build(v, p, ctx, "valid")
        fig, fills = ctx.account(scores, "valid")
        if v in FILTERS:
            share = 1 - len(scores) / len(s)
            null = [ctx.account(overlay.random_drop(s, share, k), "valid")[0]["annual"]
                    for k in range(RANDOM_RUNS)]
            extra = {"dropped_share": share}
        elif v in BLENDS:
            null = [ctx.account(overlay.random_blend(s, p, k), "valid")[0]["annual"]
                    for k in range(RANDOM_RUNS)]
            extra = {"null": "rank pct + lambda * uniform(-0.5, 0.5)"}
        elif v in MODEL_VARIANTS:
            null = randoms["common"]
            extra = {"null": "universe random (same as random_common)"}
        else:
            null = [ctx.account(overlay.random_rerank(s, k), "valid")[0]["annual"]
                    for k in range(RANDOM_RUNS)]
            plain_top, _ = ctx.account(overlay.top_k(s), "valid")
            extra = {"top20_only_annual": plain_top["annual"]}
        d = overlay.diff_stats(fig["returns"], base["returns"])
        reg = {}
        for name, flag in (("up", True), ("down", False)):
            sel = (up == flag).to_numpy()
            reg[name] = overlay.diff_stats(fig["returns"][sel], base["returns"][sel])
            reg[name]["days"] = int(sel.sum())
        gated_extra = {}
        if v in GATED:
            pd_valid = pick_diff(ctx, v, "valid")
            train_row = [r for r in overlay.read_log()
                         if r["variant"] == v and r["stage"] == "train"][-1]
            gated_extra = {"pick_diff": pd_valid, "quintiles": quintiles(ctx, "valid"),
                           "same_sign_as_train": bool(
                               (pd_valid["mean"] > 0) == (train_row["pick_diff"]["mean"] > 0)),
                           "primary_pass": bool(pd_valid["mean"] > 0 and pd_valid["t"] >= PASS_T)}
        res = {"variant": v, "stage": "valid", **gated_extra, "window": [str(x) for x in WINDOWS["valid"]],
               "param": p, "explore": v in EXPLORE, **short(fig),
               "index_annual": out["baseline"]["index_annual"],
               "vs_index_t": overlay.diff_stats(fig["returns"], index)["t"],
               "baseline": short(base), "diff": d, "regime_diff": reg,
               "yearly": yearly(fig["returns"]), "concentration": seven.concentration(fills),
               "random_common_rank": overlay.rank_in(fig["annual"], randoms["common"]),
               "null_rank": overlay.rank_in(fig["annual"], null),
               "null_median": float(np.median(null)), "null_p95": float(np.percentile(null, 95)),
               "random_runs": RANDOM_RUNS, "same_entries_as_baseline": overlap(fills, base_fills),
               **extra}
        overlay.append(res)
        out["variants"][v] = res
        log(v, "valid", round(fig["annual"], 4), "t", round(d["t"], 2))
    return out


def diag(ctx: Ctx, variants: list[str]) -> dict:
    """Descriptive only (not in the corrected family): start-offset spread of the account and
    the path-free top-10 comparison, for the baseline and validated variants, both windows."""
    fwd = seven.forward_excess(ctx.panel, ctx.mask, overlay.IC_HORIZON)
    out = {}
    for window in ("train", "valid"):
        start, end = WINDOWS[window]
        days = ctx.panel.close.index
        last = overlay.ic_last_day(days, end)
        f = fwd.loc[fwd.index <= pd.Timestamp(last)]
        base = ctx.scores(window)
        base_pick = overlay.pick_excess(base, f)
        res = {}
        for v in ["baseline", *variants]:
            p = None if v == "baseline" else selected(v)
            s = base if v == "baseline" else build(v, p, ctx, window)
            ann = [ctx.account(overlay.offset_scores(s, days, start, k), window)[0]["annual"]
                   for k in range(20)]
            pick = overlay.pick_excess(s, f)
            row = {"offset_annual": {"min": min(ann), "median": float(np.median(ann)),
                                     "max": max(ann), "mean": float(np.mean(ann))},
                   "pick_mean": seven.summary(pick, 19)}
            if v != "baseline":
                d = (pick - base_pick).dropna()
                row["pick_diff"] = seven.summary(d, 19)
                row["offset_diff_mean"] = row["offset_annual"]["mean"] - res["baseline"][
                    "offset_annual"]["mean"]
            res[v] = row
            log("diag", window, v, round(row["offset_annual"]["median"], 4),
                round(row["pick_mean"]["mean"] * 100, 3))
        out[window] = res
    return out


REP_TRAIN_FROM, REP_START, REP_END = date(2016, 1, 4), date(2017, 1, 2), date(2019, 6, 28)


def replicate() -> dict:
    """V5r: the price-only model with and without ret_1/ret_3 on universe B, panel cut at
    REP_END (nothing later is read). Primary: path-free top-10 difference, NW lag 19."""
    if overlay.validated("V5r"):
        raise SystemExit("V5r was already validated once")
    np.seterr(all="ignore")
    panel, _ = data.load_research()
    panel = panel.slice(date(1900, 1, 1), REP_END)
    mask = data.eligible(panel, False)
    mask.loc[mask.index < pd.Timestamp(REP_TRAIN_FROM)] = False
    X = features.price_features(panel, mask)
    add = overlay.extra_features(panel, mask, "short")
    if not add.index.equals(X.index):
        raise SystemExit("extra feature rows differ")
    y = features.label(panel, mask, combined.HORIZON)
    days = panel.close.index
    scores = {"base": model.walk_forward(X, y, days, REP_START, REP_END, combined.HORIZON),
              "V5r": model.walk_forward(X.join(add), y, days, REP_START, REP_END,
                                        combined.HORIZON)}
    log("replicate scores", {k: len(v) for k, v in scores.items()})
    fwd = seven.forward_excess(panel, mask, overlay.IC_HORIZON)
    last = overlay.ic_last_day(days, REP_END)
    fwd = fwd.loc[fwd.index <= pd.Timestamp(last)]
    pick = {k: overlay.pick_excess(s, fwd) for k, s in scores.items()}
    d = (pick["V5r"] - pick["base"]).dropna()
    costs = evaluate._costs(panel)
    offsets = {}
    for k, s in scores.items():
        ann = [seven.account(overlay.offset_scores(s, days, REP_START, j), panel, costs,
                             REP_START, REP_END)[0]["annual"] for j in range(20)]
        offsets[k] = {"min": min(ann), "median": float(np.median(ann)), "max": max(ann),
                      "mean": float(np.mean(ann)), "offset0": ann[0]}
    primary = seven.summary(d, 19)
    row = {"variant": "V5r", "stage": "valid", "window": [str(REP_START), str(REP_END)],
           "universe": "B (listed and delisted), price-only model", "metric":
           "path-free top-10 20-day excess difference, NW lag 19",
           "diff": {**primary, "t": primary["t"]},
           "pick_base": seven.summary(pick["base"], 19), "pick_V5r": seven.summary(pick["V5r"], 19),
           "pick_diff_yearly": {int(yr): seven.summary(x, 19) for yr, x in d.groupby(d.index.year)},
           "offset_annual": offsets, "ic_last_day": last.isoformat()}
    overlay.append(row)
    log("V5r", "diff %", round(primary["mean"] * 100, 3), "t", round(primary["t"], 2))
    return row


def family() -> dict:
    tests = {H0["variant"]: H0["t"]}
    for r in overlay.read_log():
        if r["stage"] == "valid":
            tests[r["variant"]] = r["diff"]["t"]
    return {"hypotheses": len(tests), "tests": overlay.holm_bh(tests)}


def main(argv: list[str]) -> None:
    stage, path, variants = argv[0], Path(argv[1]), argv[2:]
    if stage == "family":
        res = family()
    elif stage == "replicate":
        res = replicate()
        res["family"] = family()
    else:
        ctx = Ctx(Path(os.environ.get("OVERLAY_CACHE", path.parent / "cache")))
        if stage == "diag":
            res = diag(ctx, variants)
        else:
            res = train(ctx, variants) if stage == "train" else valid(ctx, variants, {})
        res["family"] = family()
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log("written", path)


if __name__ == "__main__":
    main(sys.argv[1:])
