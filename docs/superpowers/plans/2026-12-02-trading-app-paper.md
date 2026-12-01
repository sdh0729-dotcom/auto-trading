# Trading App Phase 2 — Paper Orders and Protective Exits Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Buy and sell with paper money in the app, with −3% / +6% protective exits, limits, an emergency stop and hardened login, on a paper account that cannot reach Toss's order APIs.

**Architecture:** New package `src/autotrade/app/paper/`: pure market rules → an append-only ledger → a `PaperBroker` whose request/response types mirror Toss's → one engine thread (inside the app process, guarded by a file lock) that fills, protects, reconciles and catches up → server-rendered pages. Market data comes from the existing GET-only `TossClient`.

**Tech Stack:** Python 3.12 via `uv`, FastAPI + Jinja2 (no JavaScript, current CSP), exchange_calendars (XKRX), pytest.

**Spec:** `docs/superpowers/specs/2026-12-01-trading-app-design.md` (§5, §6.1–6.3, §7 단계 2). Phase 1 plan: `2026-12-01-trading-app-view.md`.

## Global Constraints

- **No real order code.** Nothing in this phase sends a non-GET request to Toss except the existing token POST. `toss/client.py` keeps containing no `.post(`, `.put(`, `.delete(`, `.patch(`. The live broker, the PIN and the single priority queue belong to the phase 3 plan.
- `uv` only; `uv run pytest -q` shows no failures and zero warnings before every commit. Commit locally only. Tests never call the network, never read real `data/`, `.env` or tokens, and never sleep for real intervals (inject clocks).
- Never print, log, render or commit secrets or the account number. All files under `data/app/` (gitignored), mode 0600 for secrets.
- Domestic (KR) stocks and ETFs only, whole shares. Symbols come from stored KR meta; delisted refused; tick table and sell tax by meta `product` (unknown → `stock`).
- Defaults: stop −3%, take-profit +6% (editable on 자동 tab: stop 1–10%, take 2–30%; applies to new buys only). Stop order price = stop trigger − 5 ticks.
- Limits (fixed in code defaults, overridable only by `data/app/limits.json` on the Mac, shown read-only in the app): total invested 100,000 · per order 50,000 · buys per KST day 100,000 · at most 2 positions · daily loss 3,000 → block new buys. Paper starting cash 100,000.
- All limits are computed from the paper ledger, including costs, pending buys (at their limit price, or current price + slippage for market) and partial fills. A value that cannot be evaluated blocks new buys.
- Daily loss = today's (KST) realized net P/L + current unrealized net P/L of open paper positions.
- Costs and slippage come from the existing `autotrade.costs.CostModel` with `config/markets/kr.yaml` and the synced commission.
- Real account pages keep the badge `보기 전용`; every paper page shows `모의`. Real and paper numbers are never added together or shown in the same card.
- Every order or protection screen shows: `−3% 손절은 지정가라 급락하면 체결되지 않거나 손실이 더 클 수 있습니다`; paper pages also show `모의 자동 매도는 Mac과 앱이 켜져 있을 때만 감시합니다(실전의 토스 서버 감시와 다릅니다)`.
- Korean 존댓말, works at 360px, dark design as in phase 1.

## Pinned market rules (Task 2 implements; later tasks consume)

- **Ticks:** from `config/markets/kr.yaml` tick table, walking across band boundaries.
- **Triggers:** take-profit trigger = avg fill × (1 + take) rounded **down** to a valid tick; stop trigger = avg fill × (1 − stop) rounded **up** to a valid tick (both toward the entry, so the stop is never looser than −3% and the take never asks more than +6%).
- **Stop order price:** 5 ticks below the stop trigger, not below the day's lower price limit. Take-profit order price = its trigger.
- **Registration check:** take trigger > current price > stop trigger. Otherwise do **not** register: mark `보호 없음`, show it and ask the user whether to sell. Never sell automatically.
- **Session:** KRX regular session from `exchange_calendars` XKRX plus `session_overrides`; continuous trading ends 10 minutes before the close (15:20), then the closing auction. New orders are accepted only during continuous trading. DAY orders expire at the close.
- **1-minute candles** are stamped at the bar **end** and mix KRX and NXT trades. Only bars ending after the open through 15:20, and the auction bar (15:31), are used (shifted with session overrides).
- **Paper fill model (never better than live):**
  - Market buy/sell: fills at once at current price ± `slippage_ticks`. Limit buy: fills at its limit only when a later price or bar low is strictly **below** the limit; limit sell: strictly **above**.
  - Take-profit: triggers when bar high ≥ trigger; fills at the limit only if high is strictly above the limit; otherwise it stays an open limit sell. Not evaluated on the auction bar.
  - Stop: triggers when bar low ≤ trigger (including the auction bar). If the bar opened at or above the stop limit and (low ≥ limit or close ≥ limit) it fills at the limit price; otherwise it stays an open limit sell that fills later only when a bar high is strictly above the limit. No automatic market sell; show `손절 주문 미체결`.
  - Both legs touched in one bar: the stop wins.
  - A trigger cancels the sibling leg. A triggered order still unfilled at the close expires: the position is `보호 없음`.
  - The bar containing the buy fill never triggers the exit.
- **Labelled assumptions** (not settled by Toss docs; list them in `docs/app.md`): conditional orders may or may not trigger in the closing auction; a triggered order lives until the close; NXT trades inside session bars are treated as if they triggered.

## Definition of "오류 0건" (spec §7, Task 5 records, Task 7 reports)

An **incident** is one of: `engine_error` (unhandled exception in an engine cycle), `unprotected` (a filled position without a protective order for more than 60 s of continuous trading, for any reason except the user's own cancel or a price already outside the range or an unfilled triggered stop), `reconcile_mismatch` (ledger positions, orders and protections disagree), `monitoring_gap` (continuous-trading minutes with a position or pending order that were neither evaluated live nor replayed from candles). An unfilled stop after a gap is market behaviour: reported, not an incident. The phase passes with 10 KRX trading days of zero incidents during which at least 5 paper buys got protective exits (designer's addition, told to the user).

## Review Focus

1. Double tap, browser resubmit or retry of the confirm button → exactly one order. (Tasks 3, 6)
2. Crash between a buy fill and registering its protection → on restart the position is found, protected or marked `보호 없음`; new buys blocked meanwhile. (Tasks 3, 5)
3. Mac asleep or app down through a stop → missed minutes replayed in order, or a recorded gap; never a better fill than the replay allows. (Tasks 4, 5)
4. Gap down below the stop limit → no fill, red `손절 주문 미체결`, no automatic market sell. (Tasks 4, 6)
5. Price already outside the take/stop range when the buy fills → no registration, no auto sell, user asked. (Tasks 4, 5, 6)

---

### Task 1: Login and session hardening

**Files:** Modify `src/autotrade/app/security.py`, `web.py`, `cli.py`. Test `tests/test_app_hardening.py` (update phase 1 tests where behaviour changes).

**Interfaces:**
- `security.py`: `auth.json` gains `generation: int` (missing = 0). `make_session` signs it; `valid_session` requires the current one. `revoke_sessions() -> None` (atomic, keeps hash). `csrf_token(cookie: str) -> str` (HMAC of the session cookie with the session key), `check_csrf(cookie, token) -> bool`. `LoginLimiter`: lock durations 300 s, 900 s, then 3600 s for consecutive lockouts; a success resets; a changed password file (different salt) resets all counters and locks.
- `web.py`: logout calls `revoke_sessions()` (ends every device); an ASGI wrapper refuses non-http, non-lifespan scopes; the 500 path falls back to a plain `Response` if the template fails; every state-changing POST except `/login` requires form field `csrf` valid for the session (403 otherwise).

- [ ] Step 1: failing tests: logout invalidates a copied cookie; set_password during a lockout → next correct login succeeds without restart; escalation 300/900/3600 with injected clock; missing/wrong csrf → 403; websocket scope refused; template failure in the 500 path → 500 with no traceback.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `feat(app): session revocation, CSRF tokens, escalating lockout`.

### Task 2: Pure KR market rules

**Files:** Create `src/autotrade/app/paper/__init__.py`, `paper/market.py`; add `get_price_limits(symbol) -> dict` (GET `/api/v1/price-limits`) to `toss/client.py` with its rate group from `docs/toss/openapi.json` (read-only). Test `tests/test_paper_market.py`.

**Interfaces:**
- `round_to_tick(price: Decimal, product, direction: Literal["down","up"]) -> int`; `ticks_below(price: int, n: int, product) -> int`; `protection_prices(avg: Decimal, product, stop: Decimal, take: Decimal, lower_limit: int | None) -> Protection(take_trigger, take_price, stop_trigger, stop_price)`; `can_register(p: Protection, current: int) -> bool`.
- `class KrSession` with `for_day(day: date) -> Day(open, continuous_end, close) | None`, `phase(at: datetime) -> Literal["closed","continuous","auction"]`, `usable_bar(end: datetime) -> Literal["continuous","auction",None]`; all times KST-aware.

- [ ] Step 1: failing tests including: avg 10,000 stock → take 10,600, stop 9,700, stop price 9,650 (5 ticks of 10); a stop crossing the 20,000 and 2,000 band boundaries; ETF ticks; lower-limit clamp; rounding directions; holidays, a `session_overrides` day (10:00–16:30), 15:19:59 / 15:20 / 15:30 phases; bar ends 09:00 (unused), 09:01, 15:20, 15:25 (unused), 15:31.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `feat(paper): KR ticks, protection prices and session clock`.

### Task 3: Paper ledger, limits, stop flag

**Files:** Create `paper/ledger.py`, `paper/limits.py`, `paper/control.py`. Test `tests/test_paper_ledger.py`, `tests/test_paper_limits.py`.

**Interfaces:**
- `Ledger(path=data/app/paper/ledger.jsonl)`: append-only JSON lines, each written with flush+fsync under a process lock; a torn last line is ignored and truncated on the next write; any other corrupt line → `LedgerError` (trading blocked). `append(event: dict)`, `state() -> State(cash, positions{symbol: qty, avg_price, cost, protection | None, status}, orders{id: …}, protections{id: …}, used_tokens, incidents)`.
- `Ledger.create_order(token: str, request: OrderRequest) -> tuple[Order, bool]`: atomic check-and-append; a seen token returns the existing order and `False`. `client_order_id` = `p-` + first 32 hex of SHA-256(token) (≤36 chars, Toss's format).
- `limits.check_buy(state, symbol, qty, price: Decimal, quotes: dict, limits, now) -> list[str]` (Korean reasons; empty = allowed). Unprotected position, active stop flag, ledger error, missing quote for a held symbol → refused. `load_limits()` reads `data/app/limits.json` over the defaults; an invalid file → defaults are **not** assumed: buys blocked with the reason.
- `control.py`: `engage_stop(reason)`, `release_stop()` (CLI only), `stop_active() -> bool` (unreadable flag file → active).

- [ ] Step 1: failing tests: replay reproduces state; torn tail ignored; mid-file corruption raises; same token twice from two threads → one order; each limit at its exact boundary (50,000 allowed, 50,001 refused, etc.); pending buys count; daily loss −3,000 blocks, −2,999 does not; KST day boundary; stop flag unreadable → active.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `feat(paper): ledger, limits and emergency stop`.

### Task 4: Broker interface and PaperBroker

**Files:** Create `paper/broker.py`. Test `tests/test_paper_broker.py`.

**Interfaces:**
- Types mirror `docs/toss/openapi.json` field meanings: `OrderRequest(symbol, side "BUY"|"SELL", order_type "LIMIT"|"MARKET", quantity: int, price: int | None, time_in_force "DAY", client_order_id)`; `ConditionalRequest(symbol, type "OCO", quantity, order_type "LIMIT", client_order_id, expire_date, first: Leg(order_side, trigger_price, order_price), second: Leg)`; OCO requires both SELL and `first.trigger > current > second.trigger`.
- `class Broker(Protocol)`: `place(OrderRequest)`, `cancel(order_id)`, `place_conditional(ConditionalRequest)`, `cancel_conditional(id)`. `PaperBroker(ledger, costs: CostModel, session)`: refusals use Toss error codes (`invalid-request`, `insufficient-buying-power`, `order-hours-closed`, `price-out-of-range`, `opposite-pending-order-exists`, `stock-restricted`) with Korean messages; re-checks `stop_active()` immediately before accepting any BUY.
- `PaperBroker.on_price(symbol, price, at)` and `on_bar(symbol, bar(end, open, high, low, close), kind)` apply the pinned fill model, writing fill/trigger/expire events; `end_of_day(day)`.

- [ ] Step 1: failing tests, one per bullet of the paper fill model (including both-legs-one-bar, gap-open below stop limit then recovery next bar, buy-fill bar ignored, auction bar stop yes / take no, expiry leaves `보호 없음`), cash and costs for a stock (0.20% sell tax) and an ETF (none), insufficient cash, sell more than held, buy refused with stop active.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `feat(paper): paper broker and fill model`.

### Task 5: Engine

**Files:** Create `paper/engine.py`; modify `cli.py` (`lab app run` starts it). Test `tests/test_paper_engine.py`.

**Interfaces:**
- `Engine(broker, ledger, client, session, clock, sleep)`; `step() -> None` (one cycle) and `run(stop_event)`; interval 10 s in continuous trading and auction, 60 s otherwise. Holds `flock` on `data/app/paper/engine.lock`; if held elsewhere, the web app starts without an engine, shows `매매 엔진이 다른 곳에서 실행 중입니다` and refuses orders.
- Each cycle: fetch quotes (and new usable 1m bars since the last evaluated minute) for symbols with positions or pending orders; apply bars in time order, then latest price; for every filled, unprotected position register an OCO (qty = held, expire +3 months), re-registering when quantity changes and renewing 7 days before expiry; refused registration → retry each cycle and block buys; out-of-range → `보호 없음` + question, no retry until the user answers or the price returns inside.
- Start-up and resume: reconcile (`reconcile_mismatch` incidents), replay missed usable minutes from `get_candles(symbol, "1m", before=…)` in order **before** using live prices; minutes that cannot be fetched → `monitoring_gap` incident. Day coverage is recorded per KRX day for the report.
- `request_buy(symbol, qty, order_type, price, token) -> Result` and `request_sell(symbol, qty, order_type, price, token)` (a sell first cancels that symbol's protection, then re-protects the remainder), `cancel_order(id)`, `emergency_stop()` (engage flag, cancel pending buys and buy conditionals, keep protective sells). All public methods share the engine lock with `step()`. Before a buy: limits, warnings (`LIQUIDATION_TRADING, OVERHEATED, INVESTMENT_WARNING, INVESTMENT_RISK, VI_*` → refuse; warnings unavailable → refuse), price limits, current quote.

- [ ] Step 1: failing tests with a fake client and clock: fill → OCO within one cycle; crash after fill (new engine on same ledger) → protected on start; asleep through a stop → replay fills at the model price; unfetchable minutes → gap incident; out-of-range → no registration, no sale; failed registration blocks buys then recovers; unprotected > 60 s → incident once; second engine refuses; manual sell cancels protection first; stop cancels buys and keeps sells; an exception in a cycle → `engine_error` incident and the loop continues; warnings failure refuses a buy.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `feat(paper): engine with protection, replay and reconcile`.

### Task 6: Pages

**Files:** Modify `web.py`, templates, `app.css`; create `templates/{paper,order,order_confirm,auto}.html`. Test `tests/test_app_paper_pages.py`.

**Interfaces:**
- Tabs unchanged. Home gets a two-way switch `실계좌` (`/`, as today, `보기 전용`) and `모의` (`/paper`). `/paper`: `비상 정지` button at the very top (confirm page first), stop banner, paper value and today's P/L, positions with protection state (`보호 중 · 익절 x / 손절 y`, red `보호 없음` or `손절 주문 미체결` with a `지금 팔기` action), pending orders with cancel, today's fills, limit usage.
- `/orders`: form (symbol, 매수/매도, quantity, 지정가 default at current price / 시장가) → `POST /orders/review` shows estimated amount, costs, take and stop prices, the two notices, `모의` badge → `POST /orders/confirm` with the one-time token and csrf; result via redirect (303) so reload does not resend. Stock detail gets a `모의 매수` link. No release-stop button anywhere; the page says release is on the Mac with `lab app resume`.
- `/auto`: ratio settings (validated ranges, stored `data/app/settings.json`), limits read-only, registered protections, latest 100 events and incidents.
- Auto-refresh only on pages without a form.

- [ ] Step 1: failing tests: full buy flow with fake engine/client; confirm twice → one order and the same result page; GET never changes state; missing csrf 403; refusal reasons shown; `모의` on every paper page and absent from `/`; real totals absent from `/paper` and paper totals absent from `/`; stop flow; no release route; ratio out of range refused; escaping of names.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `feat(app): paper trading pages`.

### Task 7: CLI, report and guide

**Files:** Modify `cli.py`, `docs/app.md`, `README.md`; create `paper/report.py`. Test `tests/test_paper_report.py`, extend `tests/test_app_files.py`.

**Interfaces:**
- `lab app stop`, `lab app resume` (asks for typing `해제`), `lab app paper-report` (per day: covered or not, incidents by kind, buys, protections registered, unfilled stops; total: consecutive incident-free covered days and qualifying buys, verdict against the definition above), `lab app paper-reset --yes` (archives the ledger with a timestamp, never deletes).
- `docs/app.md` in Korean 존댓말: paper trading steps, what `모의` can and cannot tell about real fills, the three labelled assumptions, Mac sleep, stop and resume, report, and that real orders do not exist yet.

- [ ] Step 1: failing tests: report verdict at 9 vs 10 days and 4 vs 5 buys; an incident resets the streak; reset archives; docs contain the assumptions and `lab app resume`.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `docs(app): paper trading guide and report`.
- [ ] Step 6 (controller, needs the user): merge, restart the app, make a first paper buy together during a KRX session.
