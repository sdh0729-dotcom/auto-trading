# Alloc Pocket Core (Plan 1 of 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Weekly 5-day volatility forecasts (HV, EWMA, GARCH, HAR) with four conformal upper-bound calibrations, a 10% vol-target allocator and a cost-aware weekly backtest, runnable on the US **train period only** via `lab alloc forecast --market us`.

**Architecture:** New subpackage `src/autotrade/alloc/` reading the existing Toss daily store (`autotrade.data.store`) plus dividend history cached outside the repo. Pure functions per stage (universe → total returns → targets/features → walk-forward forecasts → calibration → weights → backtest → metrics), glued by `alloc/run.py` and one CLI sub-app. Plan 2 (separate) adds LightGBM/Quantile LightGBM, `alloc validate` (+PBO, experiments log), `alloc verify --final`, forward test, report, Yahoo adapter/README and `upper_vol` for the swing pocket.

**Tech Stack:** Python via `uv`, pandas/numpy/scipy, `arch` (GARCH), `yfinance` (dividends only, optional extra), typer, pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-vol-target-alloc-design.md` (Korean; §6.1–6.5, 6.8, 6.11 are implemented here).

## Global Constraints

- `uv` only; `uv run pytest -q` passes with no warnings before every commit. Commit locally only, never push. Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Never print/log/commit secrets (.env, tokens). Never commit anything under `data/`. Dividend cache lives at `~/.cache/autotrade-alloc/` (overridable by env `AUTOTRADE_ALLOC_CACHE`), never in the repo.
- Never write to `research/` in this plan (no experiments log, no period record, no seal). Never read data after the train end in this plan's CLI run.
- Tests never touch the network (yfinance is monkeypatched) and never read the real `data/` (conftest already points `AUTOTRADE_DATA` at a tmp dir).
- ETFs: SPY QQQ EFA EEM TLT IEF LQD GLD DBC VNQ; cash: BIL.
- Stocks: every quarter's first trading day, top 30 common stocks (`product == "stock"` and `is_common_share`) by mean dollar volume (close×volume) over the prior 60 trading days, using only data before that day.
- Target y(t) = sqrt(252/5 · Σ_{k=1..5} r_{t+k}²), r = daily log **total** return. Forecast anchors = last trading day of each calendar week.
- Calibration: α ∈ {0.90, 0.95}; score s = y − q̂; calibrated upper = q̂ + weighted α-quantile of past scores whose label end date ≤ anchor. Rolling W = 250 scores; time-weighted half-life 60 trading days.
- Allocation: wᵢ ∝ 1/σ̂ᵢ, per-asset cap 20%; 126-day EWMA correlation; c = min(1, 0.10/σ̂_p); risky weights c·w, rest BIL; skip a trade when |Δw| < 0.01. Weights set at anchor close, filled at the next trading day's open.
- Costs: one-way rate = synced commission + slippage fraction from `CostModel` (+ `sec_fee` on sells). No leverage: Σ risky ≤ 1.
- Sharpe is on excess return over BIL total return; Sharpe/CVaR/MDD use daily total-return equity.
- Every result is produced twice: `with_stocks` and `etf_only` (spec decision A).
- Purge: anchors whose 5-day label window crosses the train end are dropped.

## Review Focus

1. A symbol with missing days (halts, IPO mid-period, delisting) inside a 5-day window — y must be NaN, not computed from fewer returns; the anchor drops for that symbol only.
2. Calibration at an anchor must not use a score whose label ends after the anchor (look-ahead) — pinned by `test_calibration_uses_only_realized_scores`.
3. Fewer than 20 realized scores (start of history) — calibrated upper falls back to the raw q̂, never errors.
4. A stock leaving the top-30 or delisting mid-quarter — its weight goes to BIL at its last close, the backtest never carries NaN equity.
5. GARCH fit failure / non-convergence — falls back to EWMA for that symbol and anchor and counts the fallback.

---

### Task 1: Config, dependencies, universe

**Files:**
- Create: `config/alloc/us.yaml`, `src/autotrade/alloc/__init__.py`, `src/autotrade/alloc/config.py`, `src/autotrade/alloc/universe.py`
- Modify: `pyproject.toml` (dependencies: `arch`; optional extra `alloc = ["yfinance"]`)
- Test: `tests/test_alloc_universe.py`

**Interfaces:**
- Produces: `AllocConfig` dataclass (fields `market: str, etfs: list[str], cash: str, n_stocks: int, adv_days: int, target_vol: float, asset_cap: float, corr_span: int, no_trade_band: float, alphas: tuple[float, float], rolling_w: int, halflife: int, horizon: int`); `load_alloc_config(market: str) -> AllocConfig`; `stock_universe(panel: Panel, meta: pd.DataFrame, cfg: AllocConfig) -> pd.DataFrame` (index = quarter start dates, column `symbols: list[str]`); `assets_on(date, universe, cfg, with_stocks: bool) -> list[str]`.

- [ ] **Step 1: Failing tests** — `test_load_alloc_config_us` asserts etfs == the 10 tickers in Global Constraints, cash == "BIL", n_stocks == 30, adv_days == 60, target_vol == 0.10, asset_cap == 0.20, no_trade_band == 0.01, alphas == (0.90, 0.95), rolling_w == 250, halflife == 60, horizon == 5. `test_stock_universe_point_in_time`: make_panel with 40 stock symbols where symbol "Z" has huge volume only **on and after** the quarter start → "Z" not in that quarter's list, in the next one. `test_stock_universe_excludes_etf_and_non_common`: ETF and `is_common_share=False` symbols never appear. `test_assets_on_etf_only` returns only the 10 ETFs (without BIL).
- [ ] **Step 2:** `uv run pytest tests/test_alloc_universe.py -q` → FAIL (module missing).
- [ ] **Step 3:** Implement. `corr_span` = 126 is the EWMA span for correlation (spec "126거래일 EWMA"; use pandas `ewm(span=126)`). Add `arch` and the `alloc` extra; `uv lock` + `uv sync --extra alloc`.
- [ ] **Step 4:** tests PASS; full suite clean.
- [ ] **Step 5:** commit `feat(alloc): config and point-in-time universe`.

### Task 2: Dividends and total returns

**Files:**
- Create: `src/autotrade/alloc/dividends.py`
- Test: `tests/test_alloc_dividends.py`

**Interfaces:**
- Produces: `cache_dir() -> Path`; `load_dividends(symbols: list[str], refresh: bool = False) -> dict[str, pd.Series]` (ex-date → cash amount; fetch via `yfinance.Ticker(sym).dividends`, tz dropped, cached as one parquet per symbol; symbols the fetch fails for get an empty Series and are listed in `missing_dividends()`); `total_log_returns(close: pd.DataFrame, divs: dict[str, pd.Series]) -> pd.DataFrame` where r_t = ln((close_t + D_t)/close_{t−1}), D_t = dividend with ex-date t (ex-dates not in the index are moved to the next index date).

- [ ] **Step 1: Failing tests** — `test_total_return_adds_dividend_on_ex_date`: close [100, 100, 99], dividend 1.0 on day 3 → r_3 == ln(100/100) == 0.0, r_2 == 0.0. `test_ex_date_on_holiday_moves_forward`. `test_fetch_failure_is_empty_and_reported` (monkeypatch the fetch to raise). `test_cache_reused_without_network` (second call with fetch monkeypatched to raise still returns the cached series). Use `monkeypatch.setenv("AUTOTRADE_ALLOC_CACHE", tmp)`.
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3:** implement; import yfinance lazily inside the fetch function so the base install works without the extra.
- [ ] **Step 4:** PASS. **Step 5:** commit `feat(alloc): dividend cache and total returns`.

### Task 3: Anchors, targets, features

**Files:**
- Create: `src/autotrade/alloc/targets.py`
- Test: `tests/test_alloc_targets.py`

**Interfaces:**
- Consumes: `total_log_returns` output.
- Produces: `weekly_anchors(index: pd.DatetimeIndex) -> pd.DatetimeIndex`; `forward_rv(r: pd.DataFrame, anchors, h: int = 5) -> pd.DataFrame` (anchors × symbols, NaN if any of the h returns is NaN or the window runs past the data); `label_end(index, anchors, h) -> pd.Series` (anchor → date of its h-th forward row); `features(r: pd.DataFrame, panel: Panel, anchors, market_symbol: str = "SPY") -> pd.DataFrame` (long: index (anchor, symbol); columns `rv1, rv5, rv22, parkinson22, gk22, mkt_rv22`, all annualized, using rows ≤ anchor only); `purge(anchors, index, end: date, h: int) -> pd.DatetimeIndex` (drop anchors whose label end > end).

- [ ] **Step 1: Failing tests** — `test_forward_rv_value`: returns 0.01 for 5 rows after the anchor → y == sqrt(252/5·5·1e-4) == sqrt(0.0252). `test_forward_rv_nan_on_gap` (one NaN in the window → NaN). `test_features_no_lookahead`: changing every value after the anchor leaves that anchor's feature row identical. `test_purge_drops_crossing_anchor`. `test_weekly_anchors_last_day_of_week` (a week whose Friday is a holiday anchors on Thursday).
- [ ] **Step 2–5:** run FAIL → implement → PASS → commit `feat(alloc): weekly anchors, 5-day RV target, features`.

### Task 4: Baseline models and walk-forward forecasts

**Files:**
- Create: `src/autotrade/alloc/models.py`, `src/autotrade/alloc/walkforward.py`
- Test: `tests/test_alloc_models.py`

**Interfaces:**
- Produces: `MODELS = ("hv", "ewma", "garch", "har")`; each model is a function `forecast_<name>(r_hist: pd.Series, feats_hist: pd.DataFrame, feat_now: pd.Series, alphas) -> dict` returning `{"point": float, "q90": float, "q95": float}` (annualized 5-day vol). HV = 22-day std; EWMA λ=0.94; GARCH(1,1) with Student-t via `arch` on returns×100, 5-step variance sum; HAR = OLS of y on (rv1, rv5, rv22) fit on history. Model-own quantiles: GARCH from its t distribution (simulate or analytic, builder's choice); HV/EWMA/HAR = point × empirical quantile of past ratio y/point over that symbol's realized history (≥20 obs, else ratio quantile 1.0).
- `walk_forward(r, feats, y, label_end, anchors, models, refit: str = "QS") -> pd.DataFrame` long frame columns `[anchor, symbol, model, point, q90, q95, y, label_end, fallback]`. Parameters refit at each quarter start using only anchors whose `label_end` < refit date; between refits, parameters stay fixed and only the input data advances. GARCH failure → EWMA values with `fallback=True`.

- [ ] **Step 1: Failing tests** — `test_hv_matches_std`; `test_ewma_lambda_094`; `test_garch_fallback_on_failure` (monkeypatch arch fit to raise → fallback True, values equal EWMA); `test_walk_forward_refit_uses_realized_only`: a y value whose label_end ≥ the refit date is set to 1e6; HAR coefficients at that refit are unchanged vs. with the true value. `test_quantiles_ordered` (point ≤ q90 ≤ q95 for every row on a random panel).
- [ ] **Step 2–5:** FAIL → implement → PASS → commit `feat(alloc): HV/EWMA/GARCH/HAR walk-forward forecasts`.

### Task 5: Conformal calibration (4 methods)

**Files:**
- Create: `src/autotrade/alloc/calibrate.py`
- Test: `tests/test_alloc_calibrate.py`

**Interfaces:**
- Consumes: walk-forward frame (Task 4), features (Task 3).
- Produces: `CALIBRATIONS = ("none", "rolling", "time", "regime")`; `weighted_quantile(values, weights, q) -> float`; `calibrate(fc: pd.DataFrame, feats: pd.DataFrame, method: str, alpha: float, cfg: AllocConfig) -> pd.DataFrame` adding columns `upper` (calibrated α upper bound) and `lower`/`upper2` (two-sided (1−α)/2, (1+α)/2 interval, same method, using model point ± quantiles of signed scores). Scores are pooled per (model, symbol). Fewer than 20 realized scores → `upper = q̂`.
- Regime weights: **first read Schmitt, arXiv:2602.03903** ("Taming Tail Risk in Financial Markets: Conformal Risk Control for Nonstationary Portfolio VaR") and implement its regime-weighting as closely as possible; write in the module docstring what was taken from the paper and any deviation. If the paper can't be retrieved or is unclear: weight = time weight × exp(−‖z_t − z_s‖²/(2h²)), z = standardized (mkt_rv22, SPY 63-day log return, symbol rv22) using train-period mean/std, h chosen on the train period by minimizing |coverage − α| over h ∈ {0.5, 1, 2}.

- [ ] **Step 1: Failing tests** — `test_weighted_quantile_uniform_equals_np_quantile` (method "higher"-style conservative quantile documented in the docstring); `test_calibration_uses_only_realized_scores` (scores with label_end > anchor changed to 1e6 → identical `upper`); `test_none_returns_raw`; `test_too_few_scores_falls_back`; `test_regime_weights_follow_regime`: synthetic two regimes (z = 0 with scores ~N(0, 0.01), z = 3 with scores ~N(0, 0.1)), alternating blocks; at an anchor with z = 3 the regime-calibrated upper − q̂ exceeds the time-weighted one; `test_coverage_near_alpha_iid`: iid scores, 2,000 anchors → empirical coverage of `rolling` within ±0.02 of 0.90.
- [ ] **Step 2–5:** FAIL → implement → PASS → commit `feat(alloc): conformal upper-bound calibration (none/rolling/time/regime)`.

### Task 6: Allocator and weekly backtest

**Files:**
- Create: `src/autotrade/alloc/allocate.py`, `src/autotrade/alloc/backtest.py`
- Test: `tests/test_alloc_backtest.py`

**Interfaces:**
- Produces: `target_weights(upper: pd.Series, corr: pd.DataFrame, cfg) -> pd.Series` (risky symbols + cash symbol, sums to 1); `ewm_corr(r: pd.DataFrame, asof, span: int) -> pd.DataFrame`; `run_backtest(weights_by_anchor: dict[pd.Timestamp, pd.Series], panel: Panel, r_total: pd.DataFrame, cost_model: CostModel, start, end) -> BacktestResult` with `equity: pd.Series` (daily, starts at 1.0), `weights: pd.DataFrame` (daily held), `turnover: pd.Series` (per rebalance, one-way), `costs: pd.Series`. Fill at next open: the anchor-close→next-open overnight return accrues to the old weights, open→close to the new. Held weights drift with returns between rebalances. A symbol with NaN return on a held day is closed at its last close into cash (Review Focus 4). No-trade band applies per symbol vs. the drifted weight.
- Baselines: `baseline_weights(kind: str, anchors, panel, cfg) -> dict` for `"spy"` (100% SPY once), `"6040"` (SPY 0.6 / IEF 0.4, rebalanced on the first anchor of each month), `"equal"` (equal over the asset set, weekly).

- [ ] **Step 1: Failing tests** — `test_weights_sum_to_one_and_cap`: 3 assets with tiny vol → each ≤ 0.20, rest in BIL; `test_scale_to_target`: two uncorrelated assets σ̂ = 0.20 each, cap off → c·w gives σ̂_p == 0.10 within 1e-9; `test_no_leverage` (Σ risky ≤ 1 when σ̂ tiny); `test_cost_charged_on_turnover`: one switch 100% SPY→100% BIL costs ≈ 2 × one-way rate; `test_no_trade_band`; `test_delisted_goes_to_cash` (equity has no NaN, weight → BIL); `test_spy_baseline_matches_buy_and_hold` (equity == cumulative total return minus one entry cost).
- [ ] **Step 2–5:** FAIL → implement → PASS → commit `feat(alloc): vol-target allocator and weekly backtest with baselines`.

### Task 7: Metrics and pass criteria

**Files:**
- Create: `src/autotrade/alloc/metrics.py`
- Test: `tests/test_alloc_metrics.py`

**Interfaces:**
- Produces: `forecast_metrics(cal: pd.DataFrame, alpha, high_vol_anchors) -> dict` (`coverage`, `coverage_gap`, `mean_width` (upper − point), `coverage_high_vol`, `two_sided_coverage`, `two_sided_width`); `alloc_metrics(res: BacktestResult, cash_r: pd.Series, target_vol: float, anchors) -> dict` (`exceed_rate` = share of anchors whose next-5-day realized annualized portfolio vol > target, `cvar95` (mean of worst 5% daily returns, reported positive), `mdd`, `sharpe` (excess over cash, ×√252), `cagr`, `turnover` (annualized), `cash_share` (mean BIL weight)); `high_vol_anchors(feats, q=0.8) -> DatetimeIndex` (SPY rv22 top 20% of anchors); `passes(m: dict, spy: dict, raw: dict, alpha: float) -> dict[str, bool]` with keys `exceed` (≤ 1−α+0.05), `downside` (mdd and cvar95 both smaller than SPY's), `sharpe` (≥ SPY's), `beats_raw` (exceed_rate < raw's), and `all`.

- [ ] **Step 1: Failing tests** — hand-computed values for each metric on tiny series (e.g. returns [−0.05, 0.01, …] → cvar95 equals the worst value when n=20); `test_passes_thresholds` at α=0.9 with exceed 0.15 → True, 0.151 → False.
- [ ] **Step 2–5:** FAIL → implement → PASS → commit `feat(alloc): forecast and allocation metrics, pass criteria`.

### Task 8: Train-period run and CLI

**Files:**
- Create: `src/autotrade/alloc/run.py`
- Modify: `src/autotrade/cli.py` (add `alloc_app = typer.Typer()`; `app.add_typer(alloc_app, name="alloc")`; command `forecast`)
- Test: `tests/test_alloc_run.py`

**Interfaces:**
- Consumes: everything above; train period boundaries read (never written) from `research/periods-swing-us.json` via `autotrade.validate.periods.load_record(pipeline.periods_path("swing", market))` — fail with LabError if missing.
- Produces: `train_run(market: str) -> dict` with `forecast: pd.DataFrame` (per model×method×α: forecast metrics, ETF-only and with-stocks pooled), `alloc: pd.DataFrame` (per setting × {with_stocks, etf_only} + baselines: alloc metrics and `passes`), `fallbacks: int`, `missing_dividends: list[str]`. Settings = 4 models × 4 methods × 2 α = 32 (LightGBM settings come in Plan 2). CLI `lab alloc forecast --market us` prints both tables (to_string, 3 decimals) and the counts; writes nothing to `research/`.
- Data loaded only through the train end (`load_panel(..., end=train_end)`); anchors purged at the train end.

- [ ] **Step 1: Failing tests** — on a synthetic store (write a make_panel to the tmp `AUTOTRADE_DATA` with the 10 ETFs + BIL + 35 stocks, meta with products, a minimal periods-swing-us.json in tmp `AUTOTRADE_RESEARCH`, dividends monkeypatched empty): `test_train_run_shapes` (alloc rows == 32×2 + 3 baselines×2; forecast rows == 32); `test_train_run_never_reads_past_train_end` (monkeypatch `load_panel` to assert `end <= train_end`); `test_train_run_writes_nothing_to_research` (directory listing unchanged); `test_cli_alloc_forecast` via typer CliRunner exits 0 and prints "exceed_rate".
- [ ] **Step 2–4:** FAIL → implement → PASS; full suite clean.
- [ ] **Step 5:** commit `feat(alloc): train-period run and lab alloc forecast`.
- [ ] **Step 6 (controller, not a code task):** run `uv run lab alloc forecast --market us` on real data under nohup, log to `data/logs/alloc-forecast-us.log`, report results to the user in Korean.
