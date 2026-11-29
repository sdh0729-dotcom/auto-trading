# Alloc Pocket Plan 2a — Rule A, LightGBM, Validate

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Switch the allocator to rule A (weights from point forecasts, calibrated upper only as a capped check), add LightGBM / Quantile LightGBM, and add `lab alloc validate --market us`, which evaluates the 36 calibrated settings on the valid period with frozen train-period choices, PBO and an experiments-log record.

**Architecture:** Extends `src/autotrade/alloc/` from Plan 1 (merged at b4354c0). Rule A lives in `allocate.py`; LightGBM models plug into `walkforward.py`'s model registry; `run.py` is split into a shared preparation step and two entry points (`train_run`, `validate_run`); a new `alloc/record.py` owns the alloc period record and log rows. Plan 2b (later) adds `alloc verify --final`, forward test, report, Yahoo adapter/README and `upper_vol`.

**Tech Stack:** Python via `uv`, pandas/numpy, `arch`, `lightgbm` (new core dependency), typer, pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-vol-target-alloc-design.md` — §6.5a (rule A, U), §6.3 stage 2, §6.7, §6.8, §6.11.

## Global Constraints

- `uv` only; `uv run pytest -q` passes with zero warnings before every commit. Commit locally only, never push. Messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Never print/log/commit secrets; never commit `data/`. Tests never touch the network or the real `data/`/`research/` (conftest makes them hermetic).
- Never hand-edit `research/periods-*.json`, `research/experiments.jsonl`, `research/seal-registry.json`; only tool code appends/creates them. No code in this plan reads or opens the sealed period or touches the seal registry.
- Rule A: wᵢ ∝ 1/pointᵢ (cap 0.20, overflow redistributed as today); σ_mid = sqrt(wᵀ D_p R D_p w); c_mid = min(1, 0.10/σ_mid); σ_up = same weights c_mid·w with D_u = diag(upper); if σ_up > U·0.10 then c = c_mid·U·0.10/σ_up else c = c_mid. U = `upper_tol`, one value, not a candidate.
- `upper_tol` lives in `config/alloc/us.yaml`; `null` means "not chosen yet". `alloc forecast` accepts `--upper-tol {1.25,1.5,2.0,inf}` to explore on train; `alloc validate` refuses (LabError) while `upper_tol` is null.
- Settings: models hv, ewma, garch, har, lgbm, qlgbm × methods none, rolling, time, regime × α 0.90, 0.95 = 48; candidates = the 36 with method ≠ none.
- Validate uses train-frozen choices only: regime h and regime z-stats fitted with `fit_end = train end` per variant (exactly as `train_run` does), `upper_tol` from config. Walk-forward refits and calibration scores during the valid period use only labels realized before each refit/anchor (existing rules). Data loaded through the valid end only; anchors purged at the valid end.
- Validate period boundaries come from `research/periods-alloc-us.json`, created by tool code on first validate as a copy of `periods-swing-us.json`'s train/valid/sealed and data_cutoff with `pocket = "alloc"`, `validate_runs = 0`; each validate run increments `validate_runs`.
- Pass criteria and PBO: existing `metrics.passes` vs the SPY baseline and the same model/α/variant `none` row; PBO via `autotrade.validate.pbo.pbo_cscv(perf, n_splits=16)` on daily net returns (valid days × 36 candidates) of the `with_stocks` variant (decision variant) and, reported only, of `etf_only`. Recommended = with_stocks candidates whose `pass_all is True`, ranked by valid Sharpe, at most 3; none when PBO > `criteria.pbo_max` (0.5, `config/lab.yaml`).
- Log: one `ExperimentLog.record` row per setting × variant (48 × 2) with `pocket="alloc"`, `family="alloc"`, `stage="alloc_validate"` (new STAGES value), `rule_id = "alloc:" + sha1(setting_id + "|" + repr(upper_tol))[:8]`, params `{model, method, alpha, upper_tol, variant}`, period = valid, metrics = alloc + forecast metrics + `pbo` + `recommended`.

## Review Focus

1. Valid-period frames that also contain warm-up/train rows — h and z-stats must stay the train-fitted ones (a test perturbs valid y and checks h/stats unchanged).
2. A symbol whose point is NaN/≤1e-4 but upper is finite (or vice versa) under rule A — weight 0, no crash.
3. LightGBM with too few pooled realized samples at an early refit — fallback (EWMA), flagged, no exception; zero warnings from lightgbm (verbosity -1).
4. Running `alloc validate` twice — `validate_runs` increments, log rows append, period record boundaries never change.
5. `upper_tol = inf` — check never binds; `check_bind_share` = 0.

---

### Task 1: Rule A allocator, upper_tol, check_bind_share

**Files:** Modify `src/autotrade/alloc/allocate.py`, `src/autotrade/alloc/config.py`, `config/alloc/us.yaml`, `src/autotrade/alloc/backtest.py` (only if needed to carry the bind flag), `src/autotrade/alloc/run.py`, `src/autotrade/cli.py`. Tests: `tests/test_alloc_backtest.py`, `tests/test_alloc_universe.py` (config), `tests/test_alloc_run.py`.

**Interfaces:**
- Produces: `AllocConfig.upper_tol: float | None` (yaml `null` → None, `inf`/`.inf` → math.inf, must be > 1 when set); `target_weights(point: pd.Series, upper: pd.Series, corr, cfg, upper_tol: float) -> tuple[pd.Series, bool]` (weights incl. cash; bool = check bound); `train_run(market, progress=None, upper_tol: float | None = None)` uses `upper_tol` if given else `cfg.upper_tol` else math.inf, and adds column `check_bind_share` (share of train anchors where the check bound) to alloc rows; result dict gains `"upper_tol"`. CLI `lab alloc forecast --market us [--upper-tol X]`.

- [ ] Step 1: failing tests — `test_rule_a_scales_by_point`: two uncorrelated assets point 0.20 each, upper 0.25, U=∞ → σ_mid of c·w == 0.10 within 1e-9; `test_rule_a_check_binds`: same with upper 0.40, U=1.5 → σ_up of final weights == 0.15 within 1e-9 and bound True; `test_rule_a_check_not_binding_inf` (U=∞ never binds); `test_rule_a_unusable_point_or_upper` (point NaN or upper NaN → that asset 0, rest normal); `test_upper_tol_config` (null → None, `.inf` → inf, 0.9 → ConfigError); `test_train_run_upper_tol_column` (alloc rows have `check_bind_share`, all 0 at U=∞).
- [ ] Step 2: run → FAIL. Step 3: implement. Step 4: PASS + full suite. Step 5: commit `feat(alloc): rule A — point-scaled weights with calibrated-upper check`.
- [ ] Step 6 (controller): run `alloc forecast --market us --upper-tol` for 1.25, 1.5, 2.0, inf on real data and report to the user; the user picks U; controller writes it into `config/alloc/us.yaml` and commits.

### Task 2: LightGBM and Quantile LightGBM

**Files:** Modify `pyproject.toml` (+`lightgbm`), `src/autotrade/alloc/models.py`, `src/autotrade/alloc/walkforward.py`. Test: `tests/test_alloc_models.py`.

**Interfaces:**
- Produces: `MODELS = ("hv", "ewma", "garch", "har", "lgbm", "qlgbm")`. Both are pooled cross-symbol models refit at the same quarterly refits on realized samples (label_end < refit) of all symbols; features = the 7 `features` columns + `log(point_ewma)` + symbol category code; target = log(y). `lgbm`: point = exp(L2-regression prediction), q90/q95 = point × the model's own realized y/point ratio quantiles (same rule as HV/EWMA/HAR, ≥20 own ratios else 1.0). `qlgbm`: three quantile regressors (0.5 → point, 0.90 → q90, 0.95 → q95) on log(y), outputs exponentiated and sorted to keep point ≤ q90 ≤ q95. Fixed hyperparameters: `n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbosity=-1, random_state=0`. Fewer than 500 pooled realized samples at a refit → EWMA fallback with `fallback=True`.

- [ ] Step 1: failing tests — `test_lgbm_refit_uses_realized_only` (y with label_end ≥ refit set to 1e6 → identical predictions); `test_qlgbm_quantiles_ordered`; `test_lgbm_fallback_few_samples`; `test_lgbm_deterministic` (two runs identical); `test_no_lightgbm_warnings` (pytest `-W error` on a tiny run).
- [ ] Step 2: FAIL → Step 3: implement → Step 4: PASS + full suite → Step 5: commit `feat(alloc): LightGBM and quantile LightGBM forecasts`.

### Task 3: Alloc period record and log rows

**Files:** Create `src/autotrade/alloc/record.py`. Modify `src/autotrade/validate/experiments.py` (add `"alloc_validate"` to `Stage`/`STAGES`). Test: `tests/test_alloc_record.py`.

**Interfaces:**
- Produces: `alloc_record(market: str, create: bool) -> PeriodRecord` (path `pipeline.periods_path("alloc", market)`; create = copy of the swing record's periods + data_cutoff with pocket "alloc", validate_runs 0, cycle copied, history []; refuse with LabError if the swing record is missing; never overwrite an existing alloc record); `bump_validate_runs(market) -> PeriodRecord` (atomic save via existing `save_record`); `alloc_rule_id(setting_id: str, upper_tol: float) -> str`; `log_validate_rows(market, rows: pd.DataFrame, period: tuple[str, str], upper_tol: float) -> int` (one `ExperimentLog.record` per row, returns count).

- [ ] Step 1: failing tests — create copies boundaries exactly and pocket "alloc"; second create returns the existing record unchanged; bump increments by 1 per call; rule_id stable and differs by upper_tol; log rows appended with stage "alloc_validate" and parse back via `ExperimentLog.rows("alloc", "us")`; existing STAGES behavior unchanged.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `feat(alloc): alloc period record and validate log rows`.

### Task 4: Validate run and CLI

**Files:** Modify `src/autotrade/alloc/run.py` (extract a shared preparation helper used by both runs), `src/autotrade/cli.py` (`lab alloc validate --market us`). Test: `tests/test_alloc_validate.py`.

**Interfaces:**
- Consumes: Tasks 1–3; `pbo_cscv`; `load_lab_config()` (or however `criteria.pbo_max` is read today — use the existing loader).
- Produces: `validate_run(market: str, progress=None) -> dict` with `forecast` and `alloc` tables over the valid anchors (same columns as train plus `pbo` on candidate rows), `pbo: {"with_stocks": float, "etf_only": float}`, `recommended: list[str]` (setting ids, with_stocks), `regime: {sid: {variant: {"h": float}}}` (train-fitted), `upper_tol`, `validate_runs`. Order of side effects: all computation first; only on success, `bump_validate_runs` then `log_validate_rows` (a crashed run writes nothing). CLI prints both tables, PBO, recommendations ("(none)" if empty) and the reminder that `alloc verify --final` needs explicit user confirmation and does not exist yet.

- [ ] Step 1: failing tests (synthetic store as in `test_alloc_run.py`, with a periods-swing-us.json whose valid period exists): `test_validate_refuses_without_upper_tol`; `test_validate_never_reads_past_valid_end`; `test_validate_uses_train_frozen_regime` (perturbing valid-period y leaves each variant's h and z-stats unchanged); `test_validate_metrics_only_valid_anchors`; `test_validate_writes_record_and_log_once` (validate_runs 1, 96 log rows; a second run → 2 and 192); `test_validate_crash_writes_nothing` (monkeypatch backtest to raise → no record bump, no log rows); `test_validate_recommendation_rules` (none when pbo > 0.5; ≤ 3, only pass_all True, sorted by Sharpe); `test_cli_alloc_validate`.
- [ ] Step 2–4: FAIL → implement → PASS + full suite.
- [ ] Step 5: commit `feat(alloc): lab alloc validate with frozen train choices, PBO and log`.
- [ ] Step 6 (controller, after user confirmation of U): run `lab alloc validate --market us` on real data (writes research/periods-alloc-us.json and log rows), commit those research files, report to the user in Korean.
