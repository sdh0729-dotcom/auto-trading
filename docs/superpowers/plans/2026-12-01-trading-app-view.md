# Trading App Phase 1 — Read-only Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A phone- and Mac-friendly web dashboard on this Mac that shows the user's real Toss account (value, today's P/L, holdings, cash, today's fills, value history) and stock information, with no way to place orders.

**Architecture:** New package `src/autotrade/app/` (FastAPI + Jinja2, server-rendered, inline SVG charts, no external assets). It reads Toss through new GET-only methods on `autotrade.toss.client.TossClient`, caches results, and reads stored market data from `data/`. It listens on loopback only; the phone reaches it through `tailscale serve`.

**Tech Stack:** Python 3.12 via `uv`, FastAPI, uvicorn, Jinja2, httpx, pytest (+ `fastapi.testclient`, `respx`).

**Spec:** `docs/superpowers/specs/2026-12-01-trading-app-design.md` (§3, §5, §6.3 접속, §7 단계 1)

## Global Constraints

- **No order code.** No request other than `GET` goes to Toss except the existing token `POST /oauth2/token`. No route changes anything at Toss.
- Account APIs are used for balance and fill checks only.
- `uv` only; `uv run pytest -q` shows no failures and zero warnings before every commit. Commit locally only, never push. Tests never call the network and never read real `data/`, `.env` or tokens.
- Never print, log, render into error pages or commit secrets or the account number. Everything the app writes goes under `data/app/` (gitignored). Toss data never goes into the repo.
- The server binds `127.0.0.1` only; any other bind address is refused. Allowed `Host` headers: `localhost`, `127.0.0.1` (any port), and names ending `.ts.net`.
- Every page needs a logged-in session except `/login`. Session cookie: `HttpOnly`, `SameSite=Strict`, 12-hour lifetime.
- All user-facing text is Korean in 존댓말. Every page shows the badge `보기 전용`.
- A value the app could not obtain is shown as `확인 불가` — never as 0. Data older than the last successful fetch is labelled with its time and the reason it is stale.
- Pages work at 360px width with no horizontal page scroll; wide screens (≥900px) lay the home cards out in columns.
- Phase 1 deviations from spec §5 (told to the user): no emergency-stop button (nothing to stop yet); the graph is `평가금액 추이 (입출금 포함)`, not cumulative P/L; `주문`·`자동` tabs show `다음 단계에서 열립니다`.

## Review Focus

1. The daily collect job and the app refresh the Toss token at the same time → exactly one token request, both keep working. (Task 1)
2. Toss answers 403 (home IP changed), 429 or times out → pages still load with the last data, its time and a Korean reason; with no data yet, `확인 불가`. (Tasks 2, 4)
3. Account with no holdings, `usd: null` fields, or `TOSS_ACCOUNT_SEQ` unset → correct zero-holding page; the sequence is resolved from the accounts list or a clear message says what to set. (Task 2)
4. A request with a foreign `Host`, no session, a tampered or expired cookie, or repeated wrong passwords → refused; nothing account-related in the response. (Task 3)
5. A stock symbol that is unknown, delisted or has no stored bars; a search containing HTML → clear message, escaped output, no 500. (Task 5)

---

### Task 1: Shared token lock and read-only account methods

**Files:** Modify `src/autotrade/toss/auth.py`, `src/autotrade/toss/client.py`. Test `tests/test_toss_account.py`.

**Interfaces:**
- Produces on `TossClient` (all GET, each returning the API `result` unchanged): `get_accounts() -> list[dict]` (group `ACCOUNT`), `get_holdings() -> dict` (`ASSET`, account header), `get_buying_power(currency: str) -> str` (`ORDER_INFO`, returns `cashBuyingPower`), `get_prices(symbols: list[str]) -> list[dict]` (`MARKET_DATA`, 200 per call), `list_closed_orders(day: date) -> list[dict]` (`ORDER_HISTORY`, `GET /api/v1/orders?status=CLOSED&from=day&to=day`, follows `nextCursor`), `get_warnings(symbol) -> list[dict]` (`STOCK`), `get_indicator_prices(symbols) -> list[dict]` (`MARKET_INDICATOR`).
- `TossClient.account_seq` becomes a settable property. Account-header methods raise `ValueError` when it is None. Constructor docstring updated (no longer "market data only"; still read-only).
- `RATES` gains `ACCOUNT: 1, ASSET: 3, ORDER_HISTORY: 3, MARKET_INDICATOR: 3`.
- `TossAuth.token()` takes an exclusive `fcntl.flock` on `<token_path>.lock` around refresh and re-reads the cache after acquiring it; `invalidate` uses the same lock.

- [ ] Step 1: failing tests — `test_two_auths_one_refresh` (two `TossAuth` on one path, threads, respx counts exactly 1 token POST, both get the same token); `test_invalidate_keeps_newer_token`; one respx test per method asserting method `GET`, path, params, and `X-Tossinvest-Account` header present only on holdings/buying-power/orders; `test_client_sends_no_mutating_requests` (AST/text check: `client.py` contains no `.post(`, `.put(`, `.delete(`, `.patch(`).
- [ ] Step 2: run `uv run pytest -q tests/test_toss_account.py` → FAIL.
- [ ] Step 3: implement. `list_closed_orders` stops after 20 pages.
- [ ] Step 4: focused tests PASS, then full suite.
- [ ] Step 5: commit `feat(toss): shared token lock and read-only account methods`.

### Task 2: Account snapshot, cache and value history

**Files:** Create `src/autotrade/app/__init__.py`, `src/autotrade/app/account.py`, `src/autotrade/app/history.py`. Test `tests/test_app_account.py`.

**Interfaces:**
- Consumes: Task 1 methods; `autotrade.data.store.data_root()`.
- Produces (`account.py`): frozen dataclasses `Holding(symbol, name, market, currency, quantity: Decimal, avg_price, last_price, value_krw, pnl_krw, pnl_rate)`, `Fill(symbol, name, side, quantity, avg_price, filled_at)`, `Snapshot(total_krw, day_pnl_krw, cash_krw, holdings: tuple, fills: tuple, usd_krw: Decimal | None, taken_at: datetime)`; any amount may be `None` (= 확인 불가).
- `resolve_account_seq(client) -> int`: env value if set; else the single `BROKERAGE` account; zero or several → `AccountError` naming `TOSS_ACCOUNT_SEQ` (never an account number).
- `fetch_snapshot(client, today: date) -> Snapshot`: total = KRW market value + USD market value × rate + KRW cash + USD cash × rate; the rate is fetched only when a USD amount is non-zero; if a part fails, totals that need it are `None`. Holding names come from the holdings response; fill names from holdings or stored meta, else the symbol.
- `class AccountCache(fetch: Callable[[], Snapshot], ttl: float = 30.0, clock=time.monotonic)`; `get() -> tuple[Snapshot | None, str | None]` returns the last good snapshot and a Korean error reason when the latest attempt failed. Reasons: 403 → `토스 연결 거부(403): 집 IP가 바뀌었을 수 있습니다`, 429 → `요청이 너무 잦습니다`, timeout/network → `토스에 연결하지 못했습니다`, other → `토스 오류(<status>)`. A failed attempt is not retried for `ttl` seconds. Thread-safe (one fetch at a time).
- Produces (`history.py`): `record(snapshot) -> None` writes `data/app/value-history.json` as `{iso_date: total_krw}` (last of the day wins, atomic, skipped when total is None); `load() -> list[tuple[date, int]]` sorted; unreadable file → empty list and the file is left untouched on the next record only if it can be parsed (otherwise renamed to `.broken`).

- [ ] Step 1: failing tests with a fake client: totals with KR+US holdings (`rate="1400"`); empty holdings and `usd: None` → total = KRW cash, no rate call; buying-power failure → `total_krw is None`, holdings still present; `resolve_account_seq` cases; cache serves last good snapshot with reason after a 403 and does not call again within ttl; history last-of-day, None skipped, broken file renamed.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `feat(app): account snapshot, cache and value history`.

### Task 3: Web server, login and security

**Files:** Create `src/autotrade/app/security.py`, `src/autotrade/app/web.py`, `src/autotrade/app/templates/{base,login,soon}.html`, `src/autotrade/app/static/app.css`; modify `src/autotrade/cli.py`, `pyproject.toml` (add `fastapi`, `uvicorn`, `jinja2` to dependencies; run `uv lock`). Test `tests/test_app_security.py`.

**Interfaces:**
- `security.py`: `set_password(pw: str) -> None` (min 8 chars; scrypt + random salt, plus a random session key, into `data/app/auth.json` mode 0600; resets sessions); `check_password(pw) -> bool`; `make_session(now) -> str`; `valid_session(cookie, now) -> bool` (HMAC-SHA256, constant-time compare, 12 h); `class LoginLimiter` (5 failures → locked 5 minutes).
- `web.py`: `create_app(cache: AccountCache, client=None, clock=time.time) -> FastAPI`. Middleware: Host allowlist (else 400 empty body); session check redirecting to `/login`; headers `Content-Security-Policy: default-src 'self'; style-src 'self' 'unsafe-inline'`, `X-Frame-Options: DENY`, `Cache-Control: no-store`. Routes: `GET/POST /login`, `POST /logout`, `GET /`, `GET /stocks`, `GET /orders`, `GET /auto`, `/static/*`. No API docs routes. POSTs require an `Origin`/`Referer` host equal to `Host`. The login body is parsed with `urllib.parse.parse_qs` (no extra dependency). Cookie `Secure` when the request came over HTTPS (`X-Forwarded-Proto`).
- CLI: `lab app set-password` (hidden prompt twice, never echoed), `lab app run [--port 8765]` (binds `127.0.0.1`; no `--host` option; refuses to start without a password; access log disabled).

- [ ] Step 1: failing tests: foreign Host → 400; `x.tail1234.ts.net` allowed; `/` without cookie → 303 to `/login` and body has no account data; wrong password ×5 → locked even for the right one, unlocked after 300 s (injected clock); correct login sets cookie flags; tampered/expired cookie rejected; cross-origin POST → 403; `/docs` and `/openapi.json` → 404; `auth.json` mode 0600 and contains no password; `/orders`, `/auto` show `다음 단계에서 열립니다`; every page shows `보기 전용`.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `feat(app): loopback web server with login`.

### Task 4: Home page

**Files:** Create `src/autotrade/app/charts.py`, `src/autotrade/app/templates/home.html`; modify `web.py`, `app.css`. Test `tests/test_app_home.py`.

**Interfaces:**
- Consumes: `AccountCache.get()`, `history.record/load`, `create_app`.
- `charts.py`: `line_svg(points: list[tuple[date, float]], width=600, height=180) -> str` — inline SVG polyline with first/last date and min/max labels; fewer than 2 points → empty string.
- Home order (spec §5): 총 평가금액·오늘 손익 → 보유 종목·현금 → 오늘 체결 → `자동 매도` card (`다음 단계에서 열립니다`) → 평가금액 추이 (입출금 포함). Rise `#d83a3a`, fall `#2f6fe0`, sign always shown. Amounts with thousands separators + `원`. Footer: `갱신 HH:MM:SS`, auto-refresh every 60 s, and `수익을 보장하지 않는 도구입니다`. Records history on each fresh snapshot.

- [ ] Step 1: failing tests: values and signs rendered for a snapshot with one rising and one falling holding; `None` total shows `확인 불가` and no `0원`; error reason + last time shown with stale data; no data at all still 200; holdings empty → `보유 종목이 없습니다`; holding name containing `<script>` is escaped; `line_svg` cases (0, 1, 2 points; flat series does not divide by zero).
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `feat(app): home dashboard`.

### Task 5: Stocks page

**Files:** Create `src/autotrade/app/stocks.py`, `src/autotrade/app/templates/{stocks,stock}.html`; modify `web.py`. Test `tests/test_app_stocks.py`.

**Interfaces:**
- Consumes: `store.load_meta("kr")`, `store.load_bars("kr", symbol)`, `disclosure.store.load_filings("kr")` (columns `symbol, filed_date, title, filer`), Task 1 `get_prices/get_warnings/get_indicator_prices`, `charts.line_svg`.
- `stocks.py`: `search(q: str, limit=30) -> list[dict]` (KR, symbol prefix or name substring, case-insensitive, delisted last); `detail(symbol, client) -> dict | None` (name, current price or None, last 250 stored closes, latest 20 filings, warnings in Korean labels — `LIQUIDATION_TRADING 정리매매, OVERHEATED 단기과열, INVESTMENT_WARNING 투자경고, INVESTMENT_RISK 투자위험, VI_* 변동성완화장치, STOCK_WARRANTS 신주인수권`); symbol must match `^[0-9A-Z]{6}$` and exist in meta, else None → 404 page `종목을 찾을 수 없습니다`.
- `/stocks` shows search box, results, KOSPI/KOSDAQ current values; `/stocks/{symbol}` the detail. Filings and meta are cached in memory for 10 minutes. Chart titled `일봉 종가 (저장된 마지막 날짜: YYYY-MM-DD)`.

- [ ] Step 1: failing tests (tmp data root): search by name/code and ordering; query `<b>` escaped; unknown/lowercase/path-like symbol → 404; no bars → `저장된 가격이 없습니다`; price/warning API failure → page 200 with `확인 불가`; filings listed newest first.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `feat(app): stock search and detail`.

### Task 6: Running it and reaching it from the phone

**Files:** Create `scripts/com.autotrade.app.plist` (`__ROOT__` placeholder; `RunAtLoad`, `KeepAlive`; runs `uv run lab app run`; logs to `data/logs/app.log`), `docs/app.md` (Korean: set password, start, `tailscale serve --bg 8765`, open on phone, stop, never use `tailscale funnel`, Mac sleep stops the app); modify `README.md` (link). Test `tests/test_app_files.py`.

**Interfaces:** Consumes the CLI from Task 3.

- [ ] Step 1: failing tests: plist parses with `plistlib`, has the label `com.autotrade.app` and no `--host`; `docs/app.md` contains `set-password`, `tailscale serve`, and a line forbidding `funnel`.
- [ ] Step 2–5: FAIL → implement → PASS + full suite → commit `docs(app): run and phone access guide`.
- [ ] Step 6 (controller, needs the user): set the password (the user types it), install Tailscale, install the launchd job, and compare the home screen with the Toss app (spec §7 단계 1 기준).
