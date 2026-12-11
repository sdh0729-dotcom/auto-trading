"""Path risk of the combined model's account (docs/superpowers/specs/2026-12-11-path-risk-design.md).

  uv run python scripts/path_risk_run.py train OUT.json   # every account on the train window
  uv run python scripts/path_risk_run.py train_usage OUT.json  # train usage, too_small split
  uv run python scripts/path_risk_run.py valid OUT.json   # once per variant (a second run is refused)
  uv run python scripts/path_risk_run.py family OUT.json  # Holm/BH over the log

Data through data.CUTOFF only. Combined-model scores are cached under PATHRISK_CACHE (default: a
`cache` folder next to OUT.json; computed when missing). Writes research/path-risk-log.jsonl
(aggregates only: no symbols, no prices) and OUT.json."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from autotrade.flows import data, evaluate
from autotrade.study import combined, pathrisk, seven

WINDOWS = {"train": (evaluate.TRAIN_PREDICT_FROM, evaluate.TRAIN[1]), "valid": evaluate.VALID}
ORDER = (pathrisk.REFERENCE, pathrisk.BASELINE, *pathrisk.VARIANTS)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


class Ctx:
    def __init__(self, cache: Path):
        np.seterr(all="ignore")
        self.panel, _ = data.load_research()
        self.mask = combined.universe(self.panel)
        self.mask.loc[self.mask.index < pd.Timestamp(evaluate.TRAIN[0])] = False
        self.costs = evaluate._costs(self.panel)
        self.cache = cache
        log("inputs", self.panel.close.shape)

    def scores(self, window: str) -> pd.Series:
        path = self.cache / f"combined_{window}.parquet"
        if path.exists():
            return pd.read_parquet(path).iloc[:, 0].rename("score")
        start, end = WINDOWS[window]
        p, X, m = combined.inputs(end)
        s = combined._scores(p, X, m, start, end)
        self.cache.mkdir(parents=True, exist_ok=True)
        s.to_frame().to_parquet(path)
        return s.rename("score")


def plain(res: dict) -> dict:
    """The spread result without the daily series (kept out of the log)."""
    return {k: v for k, v in res.items() if k != "averaged"}


def window_run(ctx: Ctx, window: str) -> tuple[dict, dict]:
    start, end = WINDOWS[window]
    s = ctx.scores(window)
    runs = {}
    for k in ORDER:
        runs[k] = pathrisk.start_spread(s, ctx.panel, ctx.costs, start, end, pathrisk.ACCOUNTS[k])
        st = runs[k]["stats"]
        log(window, k, "mean", round(st["mean"], 4), "sd", round(st["sd"], 4),
            "min", round(st["min"], 4), "max", round(st["max"], 4))
    fwd = pathrisk.forward_window(ctx.panel, ctx.mask, end)
    free = {n: pathrisk.path_free(s, fwd, n) for n in (10, 15, 20)}
    free["11-20_minus_top10"] = pathrisk.path_free_diff(
        s.groupby(level="date", group_keys=False).apply(
            lambda x: x.sort_values(ascending=False).iloc[10:20]), s, fwd, 10)
    return runs, free


def rows_of(runs: dict, window: str) -> dict:
    base = runs[pathrisk.BASELINE]
    out = {}
    for k in ORDER:
        r = runs[k]
        d = pathrisk.compare(r["averaged"], base["averaged"])
        out[k] = {"variant": k, "stage": window, "window": [str(x) for x in WINDOWS[window]],
                  "account": {"slots": pathrisk.ACCOUNTS[k].slots,
                              "per_slot": pathrisk.ACCOUNTS[k].max_per_name,
                              "cap": pathrisk.ACCOUNTS[k].max_buys_per_day},
                  "reference": k == pathrisk.REFERENCE, **plain(r),
                  "sd_ratio": pathrisk.sd_ratio(r, base), "diff": d,
                  "yearly_averaged": seven.yearly(r["averaged"])}
    return out


def train(ctx: Ctx) -> dict:
    if any(r["stage"] == "train" for r in pathrisk.read_log()):
        raise SystemExit("the train window was already recorded")
    runs, free = window_run(ctx, "train")
    rows = rows_of(runs, "train")
    pick_rows = {k: {"sd_ratio": rows[k]["sd_ratio"], "annual_diff": rows[k]["diff"]["annual_diff"],
                     "sd": rows[k]["stats"]["sd"], "mean": rows[k]["stats"]["mean"]}
                 for k in pathrisk.VARIANTS}
    pick = pathrisk.train_pick(pick_rows)
    for k in ORDER:
        pathrisk.append(rows[k])
    pathrisk.append({"variant": "train_pick", "stage": "train_pick", "pick": pick,
                     "candidates": pick_rows, "path_free_baseline": free})
    log("train pick", pick)
    return {"rows": rows, "pick": pick, "path_free_baseline": free}


USAGE_KEYS = ("buys", "too_small", "too_small_price", "too_small_cash", "too_small_share",
              "daily_cap_days", "fill_ratio", "mean_held", "days_to_full_offset0")


def train_usage(ctx: Ctx) -> dict:
    """The train window's usage counts with too_small split into price / cash (the first train
    run counted both as too_small). Descriptive; the train selection does not use them."""
    if any(r["stage"] == "train_usage" for r in pathrisk.read_log()):
        raise SystemExit("train usage already recorded")
    start, end = WINDOWS["train"]
    s = ctx.scores("train")
    out = {}
    for k in ORDER:
        r = pathrisk.start_spread(s, ctx.panel, ctx.costs, start, end, pathrisk.ACCOUNTS[k])
        out[k] = {"variant": k, "stage": "train_usage", **{x: r[x] for x in USAGE_KEYS},
                  "annual_check": r["stats"]["mean"]}
        log("train usage", k, out[k]["too_small_price"], out[k]["too_small_cash"])
    for k in ORDER:
        pathrisk.append(out[k])
    return out


def train_selection():
    rows = [r for r in pathrisk.read_log() if r["stage"] == "train_pick"]
    if not rows:
        raise SystemExit("run the train stage first")
    train_rows = {r["variant"]: r for r in pathrisk.read_log() if r["stage"] == "train"}
    return rows[-1]["pick"], train_rows


def valid(ctx: Ctx) -> dict:
    pick, train_rows = train_selection()
    for k in pathrisk.VARIANTS:
        if pathrisk.validated(k):
            raise SystemExit(f"{k} was already validated once")
    runs, free = window_run(ctx, "valid")
    rows = rows_of(runs, "valid")
    start, end = WINDOWS["valid"]
    days = runs[pathrisk.BASELINE]["averaged"].index
    index_annual = evaluate._annual(evaluate._total(evaluate._index_returns(days)), len(days))
    last = ctx.panel.close.loc[ctx.panel.close.index <= pd.Timestamp(end)]
    last_day = last.index[-1]
    universe_last = last.iloc[-1].where(ctx.mask.loc[last_day].reindex(last.columns,
                                                                       fill_value=False))
    above = pathrisk.share_above(universe_last, sorted({a.max_per_name for a in
                                                        pathrisk.ACCOUNTS.values()}))
    # computed in full before any row is written: a failure leaves no half validation
    for k in ORDER:
        stage = "valid" if k in pathrisk.VARIANTS else "valid_ref"
        pathrisk.append({**rows[k], "stage": stage, "index_annual": index_annual})
    fam = pathrisk.family()
    verdicts = {}
    for k in pathrisk.VARIANTS:
        t = fam["tests"][k]
        verdicts[k] = pathrisk.verdict(train_rows[k]["sd_ratio"], rows[k]["sd_ratio"],
                                       rows[k]["diff"]["annual_diff"], rows[k]["diff"]["t"],
                                       bool(t["holm_pass"]),
                                       rows[k]["too_small_share"])
    final = pick if pick and verdicts[pick]["all"] else None
    pathrisk.append({"variant": "verdict", "stage": "verdict", "train_pick": pick,
                     "recommended": final, "verdicts": verdicts, "family": fam,
                     "path_free_baseline": free, "share_above_slot": above,
                     "share_above_day": str(last_day.date()), "index_annual": index_annual})
    log("valid done; recommended", final)
    return {"rows": rows, "verdicts": verdicts, "recommended": final, "family": fam,
            "path_free_baseline": free, "share_above_slot": above, "index_annual": index_annual}


def main(argv: list[str]) -> None:
    stage, path = argv[0], Path(argv[1])
    if stage == "family":
        res = pathrisk.family()
    else:
        ctx = Ctx(Path(os.environ.get("PATHRISK_CACHE", path.parent / "cache")))
        res = {"train": train, "train_usage": train_usage, "valid": valid}[stage](ctx)
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log("written", path)


if __name__ == "__main__":
    main(sys.argv[1:])
