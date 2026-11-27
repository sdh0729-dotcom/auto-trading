# Daytrade Disclosure Rules Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the three day-trade disclosure rule groups of spec §7 #3-#5 — `disc_open` (KR+US), `disc_intraday` (US) and `<family>_negf` day-trade variants — so `lab screen/validate --pocket daytrade --family events` can test them.

**Architecture:** Events stay as they are (`Panel.events`, attached to the DAILY panel the day-trade path already passes to every rule's `select` / `candidates`); one new column `accepted_at` carries the US acceptance time. New helpers in `rules/daytrade/_events.py` turn events into (day, symbol) pairs; the new families reuse the ORB candidate logic; the day-trade screen logs `events_table` like the swing one so the existing validate gate (`_refuse_changed_table`) works unchanged.

**Tech Stack:** Python 3 / pandas / numpy, pytest, `uv`.

**Spec:** `docs/superpowers/specs/2026-11-24-disclosure-lab-design.md` (§4 signal timing, §7 #3-#5, §8 integrity). Day-trade lab: `docs/superpowers/plans/2026-11-24-daytrade-lab.md`.

## Global Constraints

- `uv` only; `uv run pytest -q` passes with NO warnings before every commit. Commit locally; never push.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- No order API code; no LLM in any order path; no secrets printed / logged / committed; `data/` never committed.
- Never hand-edit `research/seal-registry.json`, `research/periods-*.json`, `research/experiments.jsonl`; never run `lab screen/validate/verify` against real data in a task (tests use tmp envs).
- Point-in-time: a rule acting on day d uses only events known before the moment it acts (KR: signal_date < d; US intraday: `accepted_at` strictly before the first bar it may signal on).
- Existing rule ids must not change: refactors of `orb.py` keep `Orb` / `OrbStocksInPlay` params, grids and outputs identical (existing tests pin them).
- ETFs have no company filings (spec §7): `close_mom` gets no `_negf` variant.
- Grids stay small (every grid point is a logged trial, DSR): `disc_open` 12, `disc_intraday` 12, `_negf` = the base grid.
- Bars are END-stamped; the executor enters at the next traded bar's open (unchanged).

## Review Focus

1. A positive event whose signal date is the daily panel's LAST row has no next day → `disc_open` must drop it, not raise or wrap. (Task 2 test `test_open_pairs_drop_event_on_last_row`.)
2. US filing accepted after the close, on a half-day after 13:00, or pre-open → never a `disc_intraday` candidate on that day (pre-open ones are `disc_open`'s next-open trade). (Task 3 `test_intraday_ignores_filings_outside_the_session`.)
3. Several qualifying filings for one symbol-day → exactly one candidate, from the EARLIEST acceptance. (Task 3 `test_intraday_uses_the_earliest_filing`.)
4. A filing in the last minutes with no later bar, or no bar breaking the level → no candidate, no error. (Task 3 `test_intraday_no_bar_after_filing_no_candidate`.)
5. An event-family day-trade rule validated after the event table changed must be refused (screen logged `events_table`). (Task 4 `test_daytrade_event_validate_refuses_changed_table`.)

---

### Task 1: `accepted_at` on events + day-trade event helpers

**Files:**
- Modify: `src/autotrade/disclosure/events.py` (EVENT_COLUMNS, `_empty`, `load_events`, module docstring)
- Create: `src/autotrade/rules/daytrade/_events.py`
- Test: `tests/test_events.py`, create `tests/test_daytrade_events.py`

**Interfaces:**
- Produces: `EVENT_COLUMNS` gains a LAST column `accepted_at` (tz-aware UTC `datetime64[ns, UTC]`; US = the filing's `accepted_at`, KR = NaT).
- Produces (all in `autotrade.rules.daytrade._events`, `DAY_SYMBOL` names):
  - `open_pairs(daily: Panel, bundle: str) -> pd.MultiIndex` — (day, symbol) where an event of `bundle` (bundle_a / bundle_b / positive) with `size_ok` has signal_date = the daily row BEFORE `day` (day = next row of `daily.close.index` after signal_date; none on the last row). Deduplicated, sorted.
  - `intraday_times(daily: Panel, bundle: str) -> pd.Series` — index (day, symbol), value = earliest `accepted_at` (UTC) among `bundle` events with `size_ok` and non-NaT `accepted_at` whose signal_date = day. (Session filtering is the rule's job, it has the session.)
  - `negative_blocked(daily: Panel, lookback: int = 2) -> pd.MultiIndex` — (day, symbol) for every `daily.close.index` day such that a direction -1 event has signal_date in the `lookback` rows strictly before day (rows d-2, d-1: known at the open of d-1 or d).
  - All three raise `ValueError` when `daily.events is None` (reuse `events._events`).

- [ ] **Step 1: Write failing tests**
  - `tests/test_events.py::test_us_events_carry_accepted_at` — US filing accepted `2024-02-01 13:30` UTC → event row `accepted_at == pd.Timestamp("2024-02-01 13:30", tz="UTC")`; `test_kr_events_have_nat_accepted_at` → `ev["accepted_at"].isna().all()`; existing `list(ev.columns) == E.EVENT_COLUMNS` assertions still hold, and `E.EVENT_COLUMNS[-1] == "accepted_at"`.
  - `tests/test_daytrade_events.py` (build events with `pd.DataFrame([...dicts...], columns=E.EVENT_COLUMNS)` on `make_panel`):
    - `test_open_pairs_are_next_row` — positive event at row 10 of symbol A → `open_pairs(p, "positive")` == `[(p.close.index[11], "A")]`.
    - `test_open_pairs_respect_bundle_and_size` — bundle_b event not in `open_pairs(p, "bundle_a")`; `size_ok=False` event excluded.
    - `test_open_pairs_drop_event_on_last_row` — event on the last row → empty MultiIndex.
    - `test_intraday_times_earliest_per_symbol_day` — two A events on row 5 at 14:10 and 15:02 UTC → one entry, 14:10; NaT rows ignored.
    - `test_negative_blocked_rows` — -1 event of A at row 10 → blocked days are rows 11 and 12 only (not 10, not 13).
    - `test_helpers_need_events` — `daily.events = None` → `ValueError` for all three.

- [ ] **Step 2: Run** `uv run pytest tests/test_events.py tests/test_daytrade_events.py -q` — Expected: FAIL (missing column / module).

- [ ] **Step 3: Implement** the column in `load_events` (US: `pd.to_datetime(df["accepted_at"], utc=True)`; KR: NaT series with UTC dtype) and `_empty`; then the three helpers. Update the module docstring (column meaning: acceptance time, US only).

- [ ] **Step 4: Run** `uv run pytest -q` — Expected: all pass, no warnings.

- [ ] **Step 5: Commit** `feat(events): accepted_at column and day-trade event helpers`

---

### Task 2: `disc_open` family

**Files:**
- Modify: `src/autotrade/rules/daytrade/orb.py` (extract the shared breakout candidate loop)
- Create: `src/autotrade/rules/daytrade/disclosure.py`
- Test: `tests/test_daytrade_rules.py`

**Interfaces:**
- Consumes: `open_pairs` (Task 1); `_opening_range`, `_breakout`, `_prior_atr`, `_session_days` (orb.py / _bars.py).
- Produces: `orb_candidates(symbol, bars, days, daily, or_minutes: int, stop, target_r: float) -> pd.DataFrame` in `orb.py` — exactly `Orb.candidates`' current body with params passed in (`stop` = "or_low" or an ATR multiple); `Orb.candidates` calls it.
- Produces: `class DiscOpen(IntradayRule)` in `rules/daytrade/disclosure.py`: `family = "disc_open"`, `PARAM_KEYS = ("bundle", "or_minutes", "stop")`, grid = bundle {`bundle_a`, `bundle_b`, `positive`} × or_minutes {5, 15} × stop {0.5, 1.0} (ATR14 multiples) = 12; `select` = `open_pairs(daily, bundle)` ∩ eligible True pairs; `candidates` = `orb_candidates(..., target_r=np.nan)` (exit at the session exit).

- [ ] **Step 1: Write failing tests** in `tests/test_daytrade_rules.py`:
  - `test_orb_refactor_keeps_candidates` — for 3 Orb grid points on the existing `day_bars` fixture, `Orb(p).candidates(...)` equals `orb_candidates(..., p["or_minutes"], p["stop"], p["target_r"])` (`pd.testing.assert_frame_equal`).
  - `test_disc_open_grid` — 12 points, all distinct rule ids, none equal to any `Orb` rule id.
  - `test_disc_open_selects_only_the_day_after_the_event` — positive event for "A" at signal date DAYS[3] → `select` returns `[(DAYS[4], "A")]` (daily panel index = DAYS); symbol with eligible False on DAYS[4] → dropped.
  - `test_disc_open_candidate_is_range_breakout` — on DAYS[4] bars with breakout at 09:50 → one candidate, signal_ts 09:50, `stop_pct == stop * ATR14_prior / range_high`, `target_pct` NaN.

- [ ] **Step 2: Run** `uv run pytest tests/test_daytrade_rules.py -q` — Expected: new tests FAIL.

- [ ] **Step 3: Implement** the extraction, then `DiscOpen`. Do not register it yet (Task 4).

- [ ] **Step 4: Run** `uv run pytest -q` — Expected: all pass (existing Orb tests unchanged), no warnings.

- [ ] **Step 5: Commit** `feat(daytrade): disc_open family (event-day opening-range breakout)`

---

### Task 3: `disc_intraday` family (US)

**Files:**
- Modify: `src/autotrade/rules/daytrade/disclosure.py`
- Test: `tests/test_daytrade_rules.py`

**Interfaces:**
- Consumes: `intraday_times` (Task 1), `_session_days`, `_continuous_end`, `_prior_atr`, `_MAX_STOP_PCT`.
- Produces: `class DiscIntraday(IntradayRule)`: `family = "disc_intraday"`, `PARAM_KEYS = ("bundle", "window", "stop")`, grid = bundle {`bundle_a`, `bundle_b`, `positive`} × window {5, 15} minutes × stop {0.5, 1.0} = 12; class attribute `markets = ("us",)` (used by Task 4).
- Rule (exact):
  - `select` = index of `intraday_times(daily, bundle)` ∩ eligible True pairs.
  - `candidates`: for each selected day with session `sess`, `a` = that pair's acceptance converted to the bars' tz, `a_end` = `a` ceiled to the minute (the END stamp of the bar containing it). Skip unless `sess["open"] < a` and `a < _continuous_end(sess)`.
  - `level` = max high of the bars ending in `(max(sess.open, a_end - window), a_end]`. Skip if there are none.
  - Signal = the first bar ending `>= a_end + 1 min` whose high `> level` (the first bar that lies wholly after the filing; the executor fills at the next bar).
  - `stop_pct = min(stop * ATR14_prior / level, _MAX_STOP_PCT)`; `target_pct` NaN; `exit_ts` NaT.

- [ ] **Step 1: Write failing tests:**
  - `test_intraday_signal_after_the_filing` — filing 10:03:20 NY, window 5: level = max high of bars ending 09:59..10:04; spike on the bar ending 10:20 → signal_ts 10:20; a spike on the bar ending 10:04 alone (the filing's own bar) gives NO earlier signal.
  - `test_intraday_ignores_filings_outside_the_session` — accepted 16:05 NY, and 08:00 NY → no candidates; on a US half-day (find one with `sessions("us", ...)` close 13:00) accepted 13:30 → none.
  - `test_intraday_uses_the_earliest_filing` — two filings 10:00 and 11:00 → candidate built from 10:00.
  - `test_intraday_no_bar_after_filing_no_candidate` — filing 15:59:30 → none; no breakout → none.
  - `test_intraday_grid_and_markets` — 12 points; `DiscIntraday.markets == ("us",)`.

- [ ] **Step 2: Run** `uv run pytest tests/test_daytrade_rules.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement** `DiscIntraday`.
- [ ] **Step 4: Run** `uv run pytest -q` — all pass, no warnings.
- [ ] **Step 5: Commit** `feat(daytrade): disc_intraday family (US in-session filing breakout)`

---

### Task 4: day-trade `_negf`, registry, markets filter, screen logging, docs

**Files:**
- Create: `src/autotrade/rules/daytrade/negf.py`
- Modify: `src/autotrade/rules/daytrade/base.py` (`markets` attribute), `src/autotrade/rules/daytrade/gap.py` (`OpenReversal.markets = ("kr",)`), `src/autotrade/rules/registry.py`, `src/autotrade/screen/run.py` (`screen_intraday` `extra_metrics`), `src/autotrade/pipeline.py` (`screen` daytrade branch), `src/autotrade/report/limitations.py`, `README.md`, spec §10 (append rulings of this plan)
- Test: `tests/test_daytrade_rules.py`, `tests/test_daytrade_pipeline.py`, `tests/test_report.py`

**Interfaces:**
- Consumes: `negative_blocked` (Task 1), `DiscOpen`, `DiscIntraday` (Tasks 2-3), `_events_hash`, `EVENT_FAMILIES`.
- Produces:
  - `IntradayRule.markets: tuple[str, ...] | None = None` (None = every market).
  - `with_negative_filter_intraday(base: type[IntradayRule]) -> type[IntradayRule]` in `rules/daytrade/negf.py`: family `f"{base.family}_negf"`, same PARAM_KEYS / grid / markets; `select` = base `select` minus `negative_blocked(daily)`; ValueError without events.
  - Registry: `DAYTRADE_FAMILIES` adds `disc_open`, `disc_intraday` and `_negf` of `orb_sip`, `orb`, `intraday_mom`, `gap_go`, `gap_fade`, `kr_open_rev` (NOT `close_mom`); all eight names join `EVENT_FAMILIES`.
  - `screen_intraday(..., extra_metrics: dict | None = None)`: merged into every logged `screen` row (as `screen_family`). `pipeline.screen` passes `{"events_table": table}` for event families in the daytrade branch.
  - `pipeline.screen`: for `all` / `events`, families whose `markets` exclude `market` are skipped; naming such a family explicitly → `LabError("<family> is not available for <market>")`. Swing families have no `markets` (unaffected).

- [ ] **Step 1: Write failing tests:**
  - `test_intraday_negf_drops_blocked_pairs` — Orb base select on 3 days for A, B; a -1 event of A at signal date DAYS[1] → `orb_negf` select lacks (DAYS[2], A), (DAYS[3], A) and keeps every B pair and (DAYS[1], A).
  - `test_intraday_negf_family_names_and_ids` — `orb_negf` grid size 18, rule ids disjoint from `orb`'s; `"close_mom_negf" not in DAYTRADE_FAMILIES`; every new name in `EVENT_FAMILIES`.
  - `test_daytrade_all_excludes_event_families` (pipeline, existing `env` fixture) — `screen("daytrade", "kr", "all")` logs no row of an event family.
  - `test_daytrade_events_screen_logs_events_table` — with fixture filings stored, `screen(..., "events")` rows carry `metrics["events_table"] == events_table_hash("kr")`; `disc_intraday` is not screened for kr; `screen(..., "disc_intraday")` on kr → LabError.
  - `test_daytrade_event_validate_refuses_changed_table` — screen events, then rewrite the event table file → `validate` raises LabError "events table changed".
  - `test_daytrade_events_screen_refuses_incomplete_events` — targets incomplete → LabError before the periods file is written.
  - `test_report_limitations_daytrade_disclosure` — the limitations list for a daytrade event family contains "국내 공시 시각 없음 → 공시 다음 거래일 시초 돌파만 시험" for kr and "미국 접수 시각 기준: 접수 1분 뒤 봉부터" for us.

  (Reuse the swing event-pipeline fixtures in `tests/test_events.py` / `tests/test_disclosure_rule.py` for stored filings + targets.)

- [ ] **Step 2: Run** `uv run pytest tests/test_daytrade_rules.py tests/test_daytrade_pipeline.py tests/test_report.py -q` — FAIL.
- [ ] **Step 3: Implement** in the order: `markets` + OpenReversal, negf wrapper, registry, `screen_intraday` extra_metrics, pipeline screen branch + markets filter, limitations text, README (one line under the day-trade bullet: `lab screen --pocket daytrade --market kr|us --family events`), spec §10 rulings: (a) `disc_intraday` level = high of the `window` minutes up to the filing's bar, signal from the first wholly-later bar; (b) day-trade negative filter = -1 events signalled in the 2 rows before d; (c) sized fixed to the table minimum (`size_ok`) for both families; (d) `markets` attribute skips inapplicable families.
- [ ] **Step 4: Run** `uv run pytest -q` — all pass, no warnings.
- [ ] **Step 5: Commit** `feat(daytrade): event families registered, _negf variants, events_table logging`

---

## After the plan (not tasks; each needs the user's go)

1. `uv run lab screen --pocket daytrade --market kr --family events` (background) → report → user decides on `validate`.
2. US: after the minute collection clears `.limited` (~11/28), `lab sync`, then the price families and `--family events` screens.
