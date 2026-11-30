# Alloc Pocket Plan 2b — Final Verify, Forward Test, Report, Public Reproduction

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `lab alloc verify --final` (opens the sealed period once per setting through the existing SealRegistry), the alloc paper forward test, a research report answering the plan's three questions, `upper_vol` for the swing pocket, and a Yahoo data path + README so outsiders can reproduce the method.

**Architecture:** New modules `alloc/final.py`, `alloc/forward.py`, `alloc/report.py`, `alloc/forecast.py`, `alloc/yahoo.py`, each built on `alloc/run.py`'s shared preparation/evaluation helpers (merged at 9b278df). CLI sub-commands under `lab alloc`. A `scripts/daily_us.sh` collects US daily bars and runs the alloc forward test; installing it as a launchd job is a controller step that needs the user's OK.

**Tech Stack:** Python via `uv`, pandas/numpy, existing `autotrade.validate.seal.SealRegistry`, typer, pytest; `yfinance` (alloc extra) for the Yahoo path.

**Spec:** `docs/superpowers/specs/2026-11-29-vol-target-alloc-design.md` §6.6, §6.7, §6.9, §6.10, §6.11.

## Global Constraints

- `uv` only; `uv run pytest -q` must show no failures and zero warnings before every commit. Commit locally only, never push. Messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Never print/log/commit secrets; never commit `data/`. Toss price values never appear in any committed or published file (report = metrics only). Tests are hermetic (no network, no real `data/`/`research/`/seal registry).
- Never hand-edit `research/periods-*.json`, `research/experiments.jsonl`, `research/seal-registry.json`. Tool code only appends.
- The sealed period is opened only via `SealRegistry.open` → `load_sealed`, pocket `"alloc"`, at most 3 tickets per pocket×market (existing limit `criteria.max_final_candidates`), never twice for the same rule_id. The ticket is opened before any sealed price is read. `lab alloc verify --final` refuses to run without the explicit flag `--i-confirm-opening-the-seal` (the user confirms in conversation first; the flag records it).
- verify --final only accepts a setting recommended by the LATEST `alloc_validate` run on the current valid period, whose logged `upper_tol` equals the config's; frozen choices exactly as validate (regime h/z-stats from train via the same code path, U from config); walk-forward/calibration continue with realized labels only; evaluation window = sealed period; pass criteria = `metrics.passes` vs SPY and the same model/α/variant `none` row computed on the sealed window; decision variant with_stocks, etf_only reported.
- verify output: one experiments-log row per (setting, variant) with stage `"final"`, family `"alloc"`, the alloc rule_id, metrics incl. `passed` (bool, with_stocks `pass_all is True`), `ticket_opened_at`; plus a markdown card `research/cards/alloc-us-<rule_id without "alloc:">.md` with metrics only.
- Forward test: `research/forward-alloc-us.json` written once (refuse a second registration); registers only settings with a `final` row `passed: true`; start = today (market tz) and must be after the alloc record's data_cutoff; `run` evaluates from start to the latest stored bar, weekly rebalance, same rule/frozen choices, paper capital `lab.capital.paper`, reports equity vs SPY and the forward metrics (n weeks, return, vol, max drawdown, exceed rate); prints, writes nothing to research/.
- Yahoo path writes only under `~/.cache/autotrade-alloc/` (env `AUTOTRADE_ALLOC_CACHE`), never `research/`, and is never used for decisions.

## Review Focus

1. verify --final invoked for a setting not in the latest recommendation, with a stale valid period, or with a mismatched upper_tol → LabError before any ticket is opened (registry unchanged).
2. A crash after the ticket opened → the ticket stays (by design: the look happened) but no `final` log row is written; the CLI says so.
3. Forward `run` when no new bars exist since start → clear message, no crash.
4. `upper_vol` asked for a date before enough history, or a symbol without data → NaN, not an exception.
5. Yahoo fetch failure for some symbols → those are skipped and listed; the run continues if all 10 ETFs + BIL exist.

---

### Task 1: `lab alloc verify --final`

**Files:** Create `src/autotrade/alloc/final.py`; modify `src/autotrade/alloc/run.py` (expose an evaluation entry for an arbitrary window reusing validate's frozen-choice path, no behavior change for train/validate), `src/autotrade/cli.py`. Test `tests/test_alloc_final.py`.

**Interfaces:**
- Produces: `verify_final(market: str, setting: str, progress=None) -> dict` with `rule_id`, `ticket`, `alloc` table for the setting, its `none` twin and baselines over the sealed window (both variants), `passed: bool`, `card_path`. CLI `lab alloc verify --final --market us --setting "qlgbm|rolling|0.90" --i-confirm-opening-the-seal`.

- [ ] Step 1: failing tests (synthetic store with train/valid/sealed periods and a prior synthetic alloc validate log): refuses without the confirm flag (registry file untouched); refuses a non-recommended setting / stale valid period / upper_tol mismatch before opening (registry untouched); opens exactly one ticket and reads data through the sealed end only; second call for the same setting → SealReuseError; fourth distinct setting → SealLimitError; log rows stage final ×2 with `passed`; card has no price values (assert no column named close/open and no float equal to any stored price); crash after open → ticket present, no final rows.
- [ ] Step 2–4: FAIL → implement → PASS + full suite. Step 5: commit `feat(alloc): verify --final on the sealed period via SealRegistry`.

### Task 2: Alloc forward test + daily US script

**Files:** Create `src/autotrade/alloc/forward.py`, `scripts/daily_us.sh`; modify `src/autotrade/cli.py`. Test `tests/test_alloc_forward.py`.

**Interfaces:**
- Produces: `register(market) -> dict`, `run(market) -> dict` (equity Series, spy equity, metrics dict, n_weeks, last_bar). CLI `lab alloc forward register --market us`, `lab alloc forward run --market us`. `scripts/daily_us.sh` mirrors `scripts/daily_kr.sh` structure (lock, log under data/logs, `lab collect --market us`, then `lab alloc forward run --market us > data/logs/alloc-forward-us-latest.txt`, macOS notification on failure like daily_kr).

- [ ] Step 1: failing tests: register refuses without a passed final row, refuses twice, start must be > data_cutoff; run before any new bar → message "no bars after start" and empty metrics; run with synthetic new bars → weekly weights only from data ≤ each anchor, equity starts at capital, SPY comparison aligned; nothing written to research/ by run; `bash -n scripts/daily_us.sh` passes.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `feat(alloc): paper forward test and daily US script`.
- [ ] Step 6 (controller, needs the user's OK): install a launchd job for `scripts/daily_us.sh` like the KR one.

### Task 3: Research report

**Files:** Create `src/autotrade/alloc/report.py`; modify `src/autotrade/cli.py`. Test `tests/test_alloc_report.py`.

**Interfaces:**
- Produces: `write_report(market) -> Path` writing `research/alloc-report-us.md` from the experiments log (`alloc_validate` rows of the latest run + any `final` rows): Q1 coverage/width by model × method × α (with_stocks pool and ETF-only), Q2 high-vol coverage by method, Q3 exceed rate vs the `none` twin and alloc metrics vs SPY/60-40 (from the rows' `spy_`/`b6040_` metrics), PBO, recommendations, final verdicts, the survivorship caveat (spec decision A), the in-sample regime-h note, and the U choice. Metrics only. CLI `lab alloc report --market us`.

- [ ] Step 1: failing tests: report built from a synthetic log contains the three question headings, the PBO line, recommended ids, the caveat lines; contains no price values; running twice overwrites the same file deterministically.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `feat(alloc): research report from the experiments log`.

### Task 4: `upper_vol` for the swing pocket

**Files:** Create `src/autotrade/alloc/forecast.py`. Test `tests/test_alloc_forecast.py`.

**Interfaces:**
- Produces: `upper_vol(symbol: str, asof: date, alpha: float = 0.90, market: str = "us", setting: str | None = None) -> float` — calibrated annualized 5-day vol upper bound at the last weekly anchor ≤ asof, computed with data ≤ asof only, using `setting` (default: the forward-registered setting if any, else the latest recommended one, else `"ewma|time|<alpha>"`). Returns NaN when the symbol has no data or too little history. Not wired into swing sizing (spec §6.6: function + tests only).

- [ ] Step 1: failing tests: no look-ahead (changing data after asof leaves the value unchanged); NaN for unknown symbol / short history; alpha 0.95 ≥ alpha 0.90 value.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `feat(alloc): upper_vol for swing sizing`.

### Task 5: Yahoo reproduction path + README

**Files:** Create `src/autotrade/alloc/yahoo.py`; modify `src/autotrade/alloc/run.py` (data source switch for train_run only), `src/autotrade/cli.py` (`--source toss|yahoo` on `alloc forecast`, default toss), `README.md`. Test `tests/test_alloc_yahoo.py`.

**Interfaces:**
- Produces: `yahoo_panel(symbols, start, end) -> Panel` (OHLCV from yfinance auto_adjust=False, cached per symbol in the alloc cache) and `yahoo_meta(symbols) -> DataFrame` (product etf/stock from config lists; stocks = a fixed list of 30 current US large caps in `config/alloc/us.yaml` key `yahoo_stocks`, documented as survivorship-biased). `train_run(market, source="toss"|"yahoo")`; the Yahoo path never touches `data/` or `research/`. README section "자산배분 연구 재현 (Yahoo 데이터)": install (`uv sync --extra alloc`, macOS `brew install libomp`), command, what it reproduces, survivorship caveat, that real decisions use Toss data which is not published.

- [ ] Step 1: failing tests (yfinance monkeypatched): panel shape/columns; cache reuse without network; train_run(source="yahoo") runs on a synthetic Yahoo fixture and writes nothing to research/ or data/; README contains the section heading and the libomp line.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `feat(alloc): Yahoo reproduction path and README`.
