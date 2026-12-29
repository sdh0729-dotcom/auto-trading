# AI 계좌 실계좌 따라하기 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** AI 계좌(ai1·ai4·ai5)가 모의로 사고판 것을 실전 앱이 같은 종목으로 따라 사고판다.

**Architecture:** AI 장부(`data/bot/accounts/<name>/ledger.jsonl`)의 체결을 읽기만 하고, 실전 엔진의 `request_buy`/`request_sell`만 불러 주문한다(`AutoBuyer`와 같은 패턴). 설정·커서·보유 장부는 실전 `app_dir()`의 파일 하나에 저장하고, 자동 매수와 별도 스레드로 돈다.

**Tech Stack:** Python 3, FastAPI(실전 앱 JSON API), React/Vite 프런트(`frontend/`, 빌드는 `auto-trading-ui` worktree), pytest(`uv run pytest -q`).

**Spec:** `docs/superpowers/specs/2026-12-29-ai-real-mirror-design.md`

## Global Constraints

- Python은 `uv`로만 실행한다. `uv run pytest -q`는 경고 없이 전부 통과해야 커밋한다(전체 약 13분, 백그라운드 실행).
- 대상 계좌는 `ai1`, `ai4`, `ai5`뿐. ai2·ai3·d1~d5는 코드에서 거부한다.
- 모든 주문은 `engine.request_buy` / `engine.request_sell`만 지나간다. 토큰 접두사는 `auto-`(실전 엔진의 "자동 주문" 규칙을 따르기 위해).
- 설정 파일 기본값은 전부 꺼짐. `live`로 올리는 데는 PIN 필요, 끄기·`watch`로 내리기는 PIN 없음. 비상 정지 중에는 `live`로 올릴 수 없다.
- 비상 정지 중에는 따라 사기를 멈추고, 따라 팔기는 계속한다.
- 켠(live로 올린) 시점 이후의 AI 체결만 따른다. 이미 있던 보유는 따라 사지 않는다.
- 한 종목 매수액 = `min(실계좌 총자산 × 10%, 실전 1회 한도, 매수 가능 현금)`, 최소 1주. 1주 값이 매수액을 넘어도 현금이 1주 이상이면 1주를 산다. 현금이 1주에도 모자라면 건너뛰고 기록한다.
- 같은 종목을 둘 이상의 AI가 샀으면 실계좌는 한 번만 사고, 그 종목을 가진 AI가 모두 판 뒤에 판다. 팔 수량은 `min(이 기능이 산 수량, 실제 보유)`.
- **(사용자 결정 2026-12-29)** 따라 하기 주문(토큰 `auto-mirror-`)은 ① 첫 실주문 1주 조건을 건너뛰고, ② `limits.json` 없이도 나가며, 대신 스냅샷 총자산 T에서 계산한 한도를 쓴다: `per_order=T//10, total_invested=T, daily_buys=T, max_positions=10, daily_loss=T//5`. 실전 매매 스위치(`enabled`)·비상 정지·60초 신선도·유의 종목 검사는 그대로다. 사용자가 직접 내는 주문의 한도는 바뀌지 않는다.
- 비밀값을 출력·로그에 쓰지 않는다. `data/`의 토스 시세는 커밋하지 않는다. 커밋은 로컬, push는 사용자가 허락할 때만.
- 커밋 문구 끝: `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`
- 앱 재시작은 장 마감(평일 15:30) 이후에만(`launchctl kickstart -k gui/$(id -u)/com.autotrade.app`).

## Rulings (계획 단계의 판단)

- 스펙은 "총자산 = 현금 + 이 기능이 산 보유 평가액"이라 적었지만, 실전 장부의 현금은 상징값(`LIVE_START_CASH = 1_000_000_000`)이라 쓸 수 없다. 사용자 요청이 "실계좌의 10%"이므로 **토스에서 읽은 실계좌 전체 총자산**(`account.fetch_snapshot(client, day).total_krw`)을 쓴다. 매수 가능 현금은 같은 스냅샷의 `cash_krw`. 값이 None이면 그 건은 사지 않고 기록한다. (스펙 4절을 구현 때 이 문장으로 고친다.)
- 스펙 9절의 "읽기 전용 시험"은 계좌별 모드 `watch`로 구현한다: 주문 없이 "무엇을 어떻게 따라 할지"만 기록한다.

## Review Focus

- AI 장부 파일이 없거나, 마지막 줄이 쓰다 만 상태이거나, 깨진 줄이 있다 → 읽을 수 있는 줄까지만 쓰고 죽지 않는다.
- 계좌를 켤 때 이미 모의 보유가 있다 → 따라 사지 않고, 나중에 그 종목을 AI가 팔아도 아무 일도 하지 않는다.
- 사용자가 따라 산 종목을 토스 앱에서 이미 팔았다 → 실제 보유만큼만(0이면 아무것도 안 팔고) 기록하고 장부를 정리한다.
- 1주 값이 매수액보다 크지만 현금은 1주 이상 → 1주를 산다. 현금이 1주 값에 모자라면 건너뛴다.
- 토스 스냅샷(총자산·현금)을 읽지 못함 → 사지 않고 이유를 기록한다.
- 앱이 재시작되거나 같은 체결을 두 번 읽음 → 같은 주문을 두 번 내지 않는다(커서 + 토큰 중복 방지).
- 같은 종목을 두 AI가 샀다 팔았다 함 → 한 번만 사고, 모두 판 뒤에만 판다.

---

## File Structure

- Create `src/autotrade/app/live/mirror.py`: 순수 함수(체결 읽기, 매수액 계산), 설정·보유 장부 파일, `AiMirror` 스레드 클래스. 한 파일에 책임 하나(따라 하기).
- Modify `src/autotrade/cli.py`: 실전 엔진 옆에 `AiMirror` 스레드를 시작하고 `create_app(..., mirror=...)`로 넘긴다.
- Modify `src/autotrade/app/web.py`, `src/autotrade/app/live_web.py`(또는 `paper_web.py`의 자동 매수 등록 자리): `/api/live/mirror` GET·POST.
- Modify `frontend/src/pages/Auto.tsx`, `frontend/src/api.ts`: 실전 자동 탭에 "AI 따라하기" 구역(worktree `auto-trading-ui`에서 빌드).
- Tests: `tests/test_live_mirror.py`(핵심), `tests/test_live_mirror_web.py`(API).

---

### Task 1: 체결 읽기와 매수액 계산 (순수 함수)

**Files:**
- Create: `src/autotrade/app/live/mirror.py`
- Test: `tests/test_live_mirror.py`

**Interfaces:**
- Produces:
  - `MIRRORED = ("ai1", "ai4", "ai5")`
  - `@dataclass(frozen=True) class Fill: account: str; seq: int; order_id: str; symbol: str; side: str; qty: int; price: int; at: str` (`side`는 `"BUY"`/`"SELL"`)
  - `read_fills(path: Path, after_seq: int = 0, account: str = "") -> list[Fill]`: `order_created`(symbol, side)와 `order_fill`(order_id, price, quantity)을 `order_id`로 묶어 체결 단위로 돌려준다. `seq`는 `order_fill` 줄의 seq. `after_seq`보다 큰 것만, seq 오름차순.
  - `last_seq(path: Path) -> int`: 읽을 수 있는 마지막 줄의 seq(없으면 0).
  - `buy_amount(total: int, cash: int, per_order: int) -> int`: `min(total // 10, per_order, cash)`.
  - `buy_quantity(price_with_costs: Callable[[int], int], price: int, amount: int, cash: int) -> int`: 비용 포함 금액이 `amount` 이하인 최대 수량; 0이면서 `cash`로 1주를 살 수 있으면 1.

- [ ] **Step 1: Write the failing tests** (`tests/test_live_mirror.py`)
  - `test_read_fills_pairs_orders_with_fills`: 임시 jsonl에 `start`, `order_created`(BUY 031820), `order_fill`(82주 6030), `order_created`(SELL 031820), `order_fill`을 쓰고 `read_fills`가 `Fill` 2개를 순서대로 돌려준다. `after_seq`로 앞의 것을 건너뛴다.
  - `test_read_fills_ignores_a_half_written_last_line_and_a_missing_file`: 마지막 줄이 잘린 파일은 앞 줄까지만 읽고, 없는 파일은 빈 목록, `last_seq`는 0.
  - `test_buy_amount_is_the_smallest_of_ten_percent_limit_and_cash`: `buy_amount(1_000_000, 500_000, 50_000) == 50_000`, `(1_000_000, 500_000, 300_000) == 100_000`, `(1_000_000, 30_000, 300_000) == 30_000`.
  - `test_one_share_is_bought_when_price_exceeds_amount_but_cash_covers_it`: 수량 계산이 amount 10,000 / 가격 15,000 / cash 20,000이면 1, cash 14,000이면 0.
- [ ] **Step 2: Run to verify they fail** — `uv run pytest tests/test_live_mirror.py -q` → FAIL (module missing)
- [ ] **Step 3: Implement** the four functions above in `mirror.py`. 깨진 줄은 `json.loads` 실패 시 그 줄부터 버린다. `buy_quantity`는 `AutoBuyer._quantity`와 같은 방식(비용 포함 금액이 amount 이하가 될 때까지 수량을 줄임)을 쓰되, 비용 계산은 인자로 받은 함수에 맡긴다.
- [ ] **Step 4: Run to verify they pass** — `uv run pytest tests/test_live_mirror.py -q` → PASS
- [ ] **Step 5: Commit** — `git add src/autotrade/app/live/mirror.py tests/test_live_mirror.py && git commit -m "feat(mirror): AI 장부 체결 읽기와 매수액 계산"`

---

### Task 2: 설정·커서·보유 장부 파일

**Files:**
- Modify: `src/autotrade/app/live/mirror.py`
- Test: `tests/test_live_mirror.py`

**Interfaces:**
- Consumes: Task 1의 `MIRRORED`.
- Produces:
  - `@dataclass(frozen=True) class Settings: modes: dict[str, str]` (계좌 → `"off"|"watch"|"live"`), `cursors: dict[str, int]`, `owners: dict[str, tuple[str, ...]]` (종목 → 그 종목을 가진 AI들), `qty: dict[str, int]` (종목 → 이 기능이 산 수량).
  - `default_path() -> Path` (`app_dir() / "mirror.json"`), `load(path) -> tuple[Settings, str | None]` (읽을 수 없으면 전부 꺼짐 + 이유), `save(path, settings)` (`auto_buy.save`처럼 임시 파일 + `os.replace`, 0600).
  - `set_mode(settings: Settings, account: str, mode: str, tail: int) -> Settings`: `live`로 올릴 때(그리고 `watch`로 올릴 때도) 그 계좌의 커서를 `tail`(= `last_seq`)로 옮긴다. `MIRRORED`에 없는 계좌나 모르는 모드는 `ValueError`.

- [ ] **Step 1: Write the failing tests**
  - `test_missing_settings_file_means_everything_off`
  - `test_broken_settings_file_means_everything_off_with_a_reason`
  - `test_settings_round_trip_through_save_and_load`
  - `test_raising_a_mode_puts_the_cursor_at_the_end_of_the_ai_ledger`: `set_mode(..., "live", tail=40)` 뒤 커서가 40.
  - `test_only_ai1_ai4_ai5_can_be_mirrored`: `ai2`, `ai3`, `d4` → `ValueError`.
- [ ] **Step 2: Run to verify they fail** — `uv run pytest tests/test_live_mirror.py -q` → FAIL
- [ ] **Step 3: Implement** `Settings`, `default_path`, `load`, `save`, `set_mode`. `load`의 검증은 `auto_buy._parse`처럼 형식이 틀리면 전부 꺼짐으로 돌려준다.
- [ ] **Step 4: Run to verify they pass** → PASS
- [ ] **Step 5: Commit** — `git commit -am "feat(mirror): 설정·커서·보유 장부 파일"`

---

### Task 3: AiMirror — 따라 사기·따라 팔기

**Files:**
- Modify: `src/autotrade/app/live/mirror.py`, `src/autotrade/app/paper/engine.py`(`request_buy`에 `limits: Limits | None = None` 키워드 추가: 주어지면 `self._limits_loader()` 대신 사용), `src/autotrade/app/live/engine.py`(`request_buy`: 토큰이 `auto-mirror-`로 시작하면 첫 실주문 조건 둘을 건너뛴다)
- Test: `tests/test_live_mirror.py`, `tests/test_live_engine.py`

**Interfaces:**
- Consumes: Task 1·2의 모든 것; `autotrade.app.paper.auto.RecordLog`, `RETRY_AFTER`; `autotrade.app.paper.ledger.client_order_id_for`, `kst_day`; `autotrade.app.paper import control`; `autotrade.app.account.fetch_snapshot` (`total_krw`, `cash_krw`, 둘 다 `Decimal | None`); 엔진의 `request_buy(symbol, qty, "MARKET", None, token)`, `request_sell(symbol, qty, "MARKET", None, token)`, `engine.ledger.state().held(symbol)`, `engine.session.phase(now)`, `engine.clock()`, `engine._rates`(수량 계산의 비용), `engine.client.get_prices`.
- Produces: `class AiMirror: __init__(self, engine, *, path=None, log_path=None, orders_path=None, ai_ledger_path: Callable[[str], Path] = <bot.account.root(name)/"ledger.jsonl">, snapshot: Callable[[], Snapshot] = <fetch_snapshot를 감싼 것>)`; `settings() -> tuple[Settings, str | None]`; `apply(account: str, mode: str) -> None`; `records(n: int) -> list[dict]`; `step() -> None`; `run(stop_event) -> None`. 주문은 `auto_buy._write_down`처럼 `auto-orders.txt`에 먼저 적는다(실돈 준비 집계에서 자동 주문을 구분하기 위해).

토큰 규칙: 매수 `auto-mirror-buy-{account}-{ai_order_id}`, 매도 `auto-mirror-sell-{symbol}-{ai_order_id}`. 이미 `used_tokens`에 있으면 처리 끝으로 본다.

처리 규칙(순서대로, 한 계좌당 `cursors[account]` 뒤의 체결을 오름차순으로):
- 모드 `off`: 아무것도 하지 않는다. `watch`: 같은 판단을 하되 주문 대신 `기록`만 한다("실전이면 N주 샀을 것"). `live`: 실제 주문.
- AI **매수** 체결: 종목이 이미 `owners`에 있으면 소유자만 더하고 "이미 갖고 있어 사지 않음" 기록. 없으면 매수액을 계산해 사고, 성공하면 `owners[symbol]=(account,)`, `qty[symbol]=산 수량`. 비상 정지 중이면 사지 않고 기록하며 이 체결은 건너뜀으로 처리. 스냅샷이 None이거나 현금이 1주 값 미만이면 기록하고 건너뜀. 현재가·접수 실패 같은 일시 실패는 그날 안에서 `RETRY_AFTER` 간격으로 재시도하고, 그날이 지나면 "그날 따라 사지 못했습니다"를 기록하고 건너뜀.
- AI **매도** 체결: 소유자에서 그 계좌를 뺀다. 소유자가 비었고 `qty[symbol] > 0`이면 `min(qty, 실제 보유)`를 판다(0이면 판 것이 없다고 기록하고 장부만 정리). 장중이 아니거나 일시 실패면 같은 체결에서 멈추고 다음 `step`에 다시 시도한다(매도는 포기하지 않는다). 이 기능이 산 적 없는 종목(`qty`에 없음)은 아무 일도 하지 않는다.
- 처리가 끝난 체결마다 커서를 그 `seq`로 옮기고 저장한다.

- [ ] **Step 0 (엔진 두 곳, 시험 먼저):** `test_live_engine.py`에 `test_mirror_token_skips_the_first_order_rules`(첫 실주문 전에도 `auto-mirror-` 토큰의 매수는 거절되지 않고, 일반 `auto-` 토큰은 여전히 거절됨), `test_request_buy_uses_the_limits_it_is_given`(limits.json이 없어도 `limits=`를 주면 한도 안에서 주문되고, 주지 않으면 기존대로 거절)를 쓰고 실패를 확인한 뒤 위 두 변경을 구현한다.
- [ ] **Step 1: Write the failing tests** (가짜 엔진·가짜 AI 장부 파일·가짜 스냅샷을 쓴다; `tests/test_paper_auto_buy.py`의 가짜 엔진 패턴을 따른다)
  - `test_a_buy_after_switching_on_is_followed_with_ten_percent_of_total`: 총자산 1,000,000(10%=100,000), 현금 500,000, 1회 한도 50,000이면 매수액은 50,000(한도가 가장 작음). 가격 5,000원 종목의 수량은 비용 포함 50,000 이하인 최대 수량(가짜 비용은 0으로 두면 10주) → 매수 수량·`owners`·`qty` 확인.
  - `test_holdings_from_before_switching_on_are_not_followed_and_their_sale_is_ignored`
  - `test_price_above_the_amount_buys_one_share_when_cash_allows_and_skips_when_it_does_not`
  - `test_snapshot_unavailable_skips_the_buy_and_records_why`
  - `test_two_ais_buying_the_same_symbol_buy_once_and_sell_after_both_sold`
  - `test_sell_is_capped_at_the_shares_actually_held`: 장부 qty 10, 실제 보유 4 → 4주 매도; 실제 0 → 주문 없음, 장부 정리.
  - `test_the_same_ai_fill_is_never_ordered_twice`: 같은 `AiMirror`를 두 번 `step`, 그리고 새 `AiMirror`로 다시 `step`해도 주문 1건.
  - `test_emergency_stop_blocks_buys_but_not_sells`
  - `test_watch_mode_records_without_ordering`
  - `test_off_mode_does_nothing`
  - `test_mirror_buys_pass_limits_derived_from_the_total_to_the_engine`: 총자산 1,000,000이면 `request_buy`가 `Limits(per_order=100_000, total_invested=1_000_000, daily_buys=1_000_000, max_positions=10, daily_loss=200_000)`로 불린다.
  - `test_a_buy_that_could_not_be_sent_today_is_dropped_the_next_day_but_a_sell_keeps_retrying`
- [ ] **Step 2: Run to verify they fail** — `uv run pytest tests/test_live_mirror.py -q` → FAIL (`AiMirror` missing)
- [ ] **Step 3: Implement `AiMirror`** following the rules above, modeled on `AutoBuyer` (lock, `step`/`_step`/`_error`, `run` loop with `engine.interval()`).
- [ ] **Step 4: Run to verify they pass** → PASS (이 파일 전체)
- [ ] **Step 5: Commit** — `git commit -am "feat(mirror): AI 체결을 실전 주문으로 따라 하는 AiMirror"`

---

### Task 4: 실전 앱 연결 (스레드 + PIN 있는 API)

**Files:**
- Modify: `src/autotrade/cli.py` (실전 분기 `_start_ai_mirror(engine, stop_event, "live")`, `create_app(..., mirror=...)`)
- Modify: `src/autotrade/app/web.py` (`create_app`에 `mirror` 인자와 `app.state.mirror`), `src/autotrade/app/live_web.py` (API 두 개)
- Test: `tests/test_live_mirror_web.py`

**Interfaces:**
- Consumes: Task 3의 `AiMirror.settings/apply/records`, `live_pin.PinGuard`(`live_web.register`의 `need_pin`).
- Produces:
  - `GET /api/live/mirror` → `{"ok": true, "accounts": {"ai1": {"mode": "off"}, ...}, "records": [...], "error": str|null}`
  - `POST /api/live/mirror` (폼 필드 `account`, `mode`, `pin`) → `watch`·`off`은 PIN 없이, `live`는 PIN 필요하고 비상 정지 중이면 409. `MIRRORED`가 아닌 계좌나 모르는 모드는 400. 성공 시 `{"ok": true}`.

- [ ] **Step 1: Write the failing tests** (`tests/test_live_mirror_web.py`, `tests/test_live_web.py`의 클라이언트 패턴)
  - `test_live_needs_the_pin_but_watch_and_off_do_not`
  - `test_live_is_refused_during_the_emergency_stop`
  - `test_unlisted_accounts_and_unknown_modes_are_refused` (`ai2`, `d4`, `mode=banana`)
  - `test_get_lists_the_three_accounts_all_off_by_default`
- [ ] **Step 2: Run to verify they fail** — `uv run pytest tests/test_live_mirror_web.py -q` → FAIL
- [ ] **Step 3: Implement** the thread starter (`AutoBuyer`의 `_start_auto_buy`와 같은 모양, 엔진이 없으면 `None`), the `create_app` argument, and the two routes.
- [ ] **Step 4: Run to verify they pass** — `uv run pytest tests/test_live_mirror_web.py tests/test_live_web.py tests/test_live_auto.py -q` → PASS
- [ ] **Step 5: Commit** — `git commit -am "feat(mirror): 실전 앱에 따라하기 스레드와 PIN API 연결"`

---

### Task 5: 화면 (실전 자동 탭의 "AI 따라하기")

**Files:**
- Modify: `frontend/src/pages/Auto.tsx`, `frontend/src/api.ts` (worktree `/Users/dhshin/claude-workspace/auto-trading-ui`, 브랜치 `ui-redesign`에서 작업)

**Interfaces:**
- Consumes: Task 4의 두 API.

- [ ] **Step 1: 준비** — worktree에서 main을 ff-only로 merge하고 `frontend/`에서 `npm install`이 필요하면 한다.
- [ ] **Step 2: 화면** — 실전 앱(`mode === 'live'`)의 자동 탭에 구역을 더한다: 계좌 3개 각각 `끔 / 지켜보기 / 실제 주문` 선택, `실제 주문`을 고르면 PIN 입력, 위험 문구("실제 돈이 사람이 보지 않는 동안 움직입니다. 모의와 체결가가 다를 수 있습니다"), 최근 기록 목록(`records`), 서버가 준 오류 문구 그대로 표시.
- [ ] **Step 3: 확인** — `npm run build`가 오류 없이 끝나고, 실전 화면에서 구역이 보이며 `지켜보기`가 PIN 없이 저장되는지 브라우저로 확인한다(`agent-browser` 또는 직접).
- [ ] **Step 4: Commit** — worktree에서 커밋한 뒤 main에 ff-only로 합친다. 빌드 산출물이 추적되면 함께 커밋한다.

---

### Task 6: 전체 시험·재시작·마무리 검토

- [ ] **Step 1:** 전체 시험을 백그라운드로 실행한다 — `uv run pytest -q` → 전부 통과, 경고 없음(약 13분).
- [ ] **Step 2:** 가장 능력 있는 모델로 전체 변경 검토를 한 번 한다(돈이 걸린 코드). Critical·Important는 실패하는 시험을 먼저 만들고 고친다.
- [ ] **Step 3:** 장 마감(15:30) 이후에 앱을 재시작하고, `/live/`에서 `GET /api/live/mirror`가 3계좌 모두 `off`로 나오는지, `app.log`에 시작 오류가 없는지 확인한다. 사용자가 켜기 전에는 어떤 주문도 나가지 않는다.
- [ ] **Step 4:** 사용자에게 보고하고, push는 사용자가 허락하면 한다. 켜기 전에 사용자가 실전 화면에서 정해야 할 것(1회·1일·총 투입·동시 보유 한도, 첫 실주문 1주)을 알린다.
