# 앱 화면 재설계 (1단계) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 왼쪽 메뉴·계좌 탭·요약 카드·보유 종목 표를 입히고, 관심 종목 바구니와 순위를 더한다.

**Architecture:** 지금의 FastAPI + Jinja 서버 렌더링을 그대로 쓰고 템플릿·CSS·읽기용 뷰 함수만 바꾼다.
새 상태는 `data/app/basket.json` 하나다. 매매 엔진과 장부는 건드리지 않는다.

**Tech Stack:** Python 3.12, FastAPI, Jinja2, 손으로 쓴 CSS, pytest. 새 의존성 없음.

**Spec:** `docs/superpowers/specs/2026-12-05-app-redesign-design.md` (§5 1단계)

## Global Constraints

- `src/autotrade/app/paper/` 아래 파일은 하나도 고치지 않는다.
- JavaScript를 넣지 않는다. 지금의 로그인·CSRF·Host 확인(`web._guard`)을 그대로 거친다.
- 모르는 값은 "확인 불가"로 쓰고 0으로 쓰지 않는다.
- 모의 화면과 실계좌 화면의 돈은 한 화면에 섞지 않는다. 실계좌 화면에는 매수·매도 버튼이 없다.
- 상승 빨강(`up`), 하락 파랑(`down`). 색 변수는 `app.css`의 것을 쓴다.
- 아직 없는 기능(자동 매수 등)은 메뉴에 넣지 않는다.
- 휴대폰 아래 메뉴는 홈·종목·주문·자동 4개를 유지한다. 900px 이상에서는 왼쪽 메뉴.
- 바구니는 최대 30종목.
- 테스트는 네트워크·실제 `data/`를 쓰지 않는다. 실행: `uv run --all-extras pytest -q` (경고 없이 통과).
- 커밋은 이 작업 폴더(`app-redesign`)에만. push·병합·앱 재시작은 하지 않는다.
- 기존 테스트는 지우거나 느슨하게 하지 않는다. 화면 구조가 바뀌어 깨지는 단언은 같은 뜻을 지키게 고치고
  커밋 메시지에 적는다.

## Review Focus

1. 현재가를 하나라도 모를 때: 평가금액·평가손익·% 카드가 "확인 불가" (Task 2, 3 테스트).
2. `basket.json`이 깨졌을 때: 오류를 보여 주고 파일을 덮어쓰지 않는다 (Task 4 테스트).
3. 저장 일봉이 며칠 낡았을 때: 순위에 기준 날짜가 보이고, 그 날짜에 거래가 없는 종목은 빠진다 (Task 5 테스트).
4. 종목 목록·일봉이 없을 때: 순위·바구니가 500이 아니라 "확인 불가"/안내 (Task 4, 5 테스트).
5. 휴대폰 폭에서 표가 화면을 옆으로 넘치지 않는다 (Task 6 화면 확인).

---

### Task 1: 화면 틀 — 왼쪽 메뉴와 계좌 탭

**Files:** Modify `src/autotrade/app/templates/{base,home,paper}.html`, `src/autotrade/app/static/app.css`.
Create `src/autotrade/app/templates/_accounts.html`. Test `tests/test_app_home.py`, `tests/test_app_paper_pages.py`.

**Interfaces:**
- Produces: `_accounts.html` (`{% with account="paper"|"real" %}{% include "_accounts.html" %}{% endwith %}`);
  `base.html`의 `<nav>` 안 구성 — 휴대폰용 4개 링크는 그대로, 넓은 화면용 그룹 제목 `<span class="group">`
  (현황: 계좌 `/paper`, 주문 `/orders` / 종목: 검색·순위 `/stocks` / 자동: 자동·기록 `/auto`). Task 4가
  "바구니" `/basket`을 종목 그룹에 더한다. `<body class="app">`(로그인 때) — 로그인 화면에는 메뉴 여백이 없다.

- [ ] **Step 1: 실패하는 테스트**
  - `test_accounts_tabs_say_which_is_view_only`: `/` 본문에 `<a href="/paper">내 모의</a>`와 현재 표시된
    `실계좌 · 보기 전용`(`aria-current="page"`)이 있다. `/paper`는 반대로 `내 모의`가 `aria-current="page"`.
  - `test_menu_has_groups_and_no_unbuilt_items`: `/paper`의 `<nav>`에 `현황`, `종목`, `자동`이 있고
    `자동매수`, `골든크로스`가 없다.
- [ ] **Step 2:** `uv run --all-extras pytest tests/test_app_home.py tests/test_app_paper_pages.py -q` → 새 2개 FAIL.
- [ ] **Step 3:** `.switch` 두 곳을 `_accounts.html`로 바꾸고, `@media (min-width: 900px)`에서 `nav`를 왼쪽 고정
  세로 메뉴(폭 200px)로, `header`/`main`을 그 오른쪽에 둔다. 기존 위쪽 탭 규칙은 지운다.
- [ ] **Step 4:** 같은 명령 → 전부 PASS.
- [ ] **Step 5:** commit `feat(app): sidebar layout and account tabs`.

### Task 2: 내 모의 — 요약 카드 4개와 보유 종목 표

**Files:** Modify `src/autotrade/app/paper_web.py`(`summary_view`, `holdings_view`, `orders`/`order_page`),
`templates/{paper,order}.html`, `static/app.css`. Create `templates/_cards.html`.
Test `tests/test_app_paper_pages.py`.

**Interfaces:**
- Produces:
  - `_cards.html`: 변수 `cards = {"value": ..., "bought": ..., "pnl": ..., "pnl_rate": ..., "cash": ...}`
    (값 또는 None)를 받아 `<div class="cards">` 안에 총 평가금액(강조 `card-main`)·총 매입금액·평가손익(%)·
    예수금 4칸. Task 3도 쓴다.
  - `summary_view`가 기존 키에 더해 `bought: Decimal`(보유 원가 합), `open_pnl: Decimal|None`
    (`rates.sell_net - cost`의 합), `open_rate: Decimal|None`(`open_pnl / bought`, 보유가 없으면 None).
  - `holdings_view` 항목에 `sellable: int`(`state.sellable(symbol)`), `pnl: Decimal|None`,
    `pnl_rate: Decimal|None`(`pnl_rate`와 `pnl`의 계산식은 위와 같음).
  - `GET /orders?symbol=X&side=SELL`: 주문 폼의 매도가 미리 선택된다. 다른 값은 지금처럼 매수.

- [ ] **Step 1: 실패하는 테스트** (모듈의 `env`/`web` 픽스처로 보호된 보유 1종목)
  - `test_paper_cards_show_value_cost_profit_cash`: 4개 제목이 모두 있고, 총 매입금액이 장부의 보유 원가 합과
    같은 원 표기, 평가손익 칸에 `%`가 있다.
  - `test_paper_holdings_table_has_sell_link`: `#holdings`에 `<table`, 열 제목 `보유`, `매도 가능`, `평균 단가`,
    `현재가`, `평가금액`, `평가손익`, 링크 `/orders?symbol=<코드>&amp;side=SELL`, 그리고 기존 `보호 중` 문구.
  - `test_paper_cards_unknown_price_is_not_zero`: 현재가를 못 받으면 총 평가금액·평가손익 칸이 `확인 불가`이고
    총 매입금액·예수금은 숫자.
  - `test_sell_side_is_preselected`: `/orders?symbol=X&side=SELL`의 SELL 라디오에 `checked`.
  - 기존 `test_unfilled_stop_...`에 단언 추가: `stop_unfilled` 보유에는 `side=SELL` 링크가 없다.
- [ ] **Step 2:** `uv run --all-extras pytest tests/test_app_paper_pages.py -q` → 새 테스트 FAIL.
- [ ] **Step 3:** 구현. 표는 900px 미만에서 CSS로 줄 목록처럼 접는다(`td::before { content: attr(data-label) }`).
  [매도] 링크는 `live`이고 `status != "stop_unfilled"/"exiting"`이고 `sellable > 0` 또는 `protected`일 때.
  기존 "지금 팔기" 폼 조건은 그대로.
- [ ] **Step 4:** 같은 명령 → PASS.
- [ ] **Step 5:** commit `feat(app): paper summary cards and holdings table`.

### Task 3: 실계좌 — 같은 카드와 표 (보기 전용)

**Files:** Modify `src/autotrade/app/web.py`(`home`), `templates/home.html`. Test `tests/test_app_home.py`.

**Interfaces:**
- Consumes: Task 2의 `_cards.html`.
- Produces: `web.real_cards(snapshot: Snapshot | None) -> dict` — `value=total_krw`, `cash=cash_krw`,
  `pnl=Σ pnl_krw`, `bought=Σ (value_krw − pnl_krw)`, `pnl_rate=pnl/bought`. 보유 중 하나라도 `value_krw`나
  `pnl_krw`가 None이면 `pnl`·`bought`·`pnl_rate`는 None. 보유가 없으면 `pnl=0, bought=0, pnl_rate=None`.
  `snapshot`이 None이면 전부 None.

- [ ] **Step 1: 실패하는 테스트**
  - `test_real_cards_sum_holdings`: `snap()` → `pnl == D("70000") + D("-20462.4")`,
    `bought == D("720000") + D("294537.6") - pnl`.
  - `test_real_cards_unknown_when_any_holding_is_unknown`: 한 종목 `pnl_krw=None` → `pnl`, `bought`,
    `pnl_rate`가 None, `value`·`cash`는 그대로.
  - `test_real_home_has_a_table_and_no_trade_buttons`: `#holdings`에 `<table`이 있고, 본문에
    `side=SELL`, `/orders/review`가 없다.
- [ ] **Step 2:** `uv run --all-extras pytest tests/test_app_home.py -q` → FAIL.
- [ ] **Step 3:** 구현. 표 열은 종목·보유·평균 단가·현재가·평가금액·평가손익. 오늘 손익, `현금(매수 가능 금액)`,
  환율 안내, 오늘 체결, 추이 그래프는 남긴다. "자동 매도" 카드의 안내 문구는 그대로 둔다.
- [ ] **Step 4:** 같은 명령 → PASS.
- [ ] **Step 5:** commit `feat(app): real account cards and table (view only)`.

### Task 4: 관심 종목 바구니

**Files:** Create `src/autotrade/app/basket.py`, `templates/basket.html`, `tests/test_app_basket.py`.
Modify `web.py`, `templates/{base,stock}.html`, `tests/test_app_paper_pages.py`(POST 경로 목록).

**Interfaces:**
- Produces:
  - `basket.MAX_ITEMS = 30`; `basket.path() -> Path` = `data_root()/"app"/"basket.json"` (JSON 문자열 배열,
    원자적 쓰기, mode 0600).
  - `basket.load() -> list[str] | None` — 파일 없음 `[]`, 못 읽거나 형식이 다르면 `None`.
  - `basket.add(symbol) -> str | None` / `basket.remove(symbol) -> str | None` — 반환은 거절 이유(한국어).
    `add`는 `stocks.lookup`에 없는 코드, 31번째, 깨진 파일을 거절(깨진 파일은 덮어쓰지 않음). 이미 있으면
    성공(None).
  - 경로: `GET /basket`, `POST /basket`(필드 `symbol`, `action`=`add`|`remove`, 성공 303 → `/basket`,
    거절 400 + 이유). `tab="stocks"`.
  - 목록 항목: 이름, 코드, 현재가(`feed.prices` 방식, 모르면 확인 불가), 전일 대비 % =
    `현재가 / (오늘보다 앞선 마지막 저장 종가) − 1`, [매수] `/orders?symbol=`, [빼기].
  - 종목 상세에 [바구니에 담기] 또는 [바구니에서 빼기].

- [ ] **Step 1: 실패하는 테스트** (`tests/test_app_basket.py`)
  - `test_add_remove_roundtrip`: add → load에 포함, 두 번 add해도 1개, remove → `[]`; 파일 mode `0o600`.
  - `test_limit_and_unknown_symbol`: 30개 뒤 31번째 거절, 모르는 코드 거절.
  - `test_broken_file_is_not_overwritten`: `"{oops"` 저장 → `load() is None`, `add`는 이유 반환, 파일 내용 그대로,
    `GET /basket` 200 + `확인 불가`.
  - `test_page_shows_change_from_previous_close`: 어제 종가 100, 현재가 110 → `+10.00%`(기존 퍼센트 필터 표기),
    현재가 없으면 `확인 불가`.
  - `test_post_needs_csrf`: 토큰 없이 403, 파일 안 생김.
- [ ] **Step 2:** `uv run --all-extras pytest tests/test_app_basket.py -q` → FAIL (모듈 없음).
- [ ] **Step 3:** 구현.
- [ ] **Step 4:** `uv run --all-extras pytest tests/test_app_basket.py tests/test_app_paper_pages.py tests/test_app_stocks.py -q`
  → PASS (`test_the_state_changing_routes_are_these_and_none_releases_the_stop`의 목록에 `/basket` 추가).
- [ ] **Step 5:** commit `feat(app): watch basket`.

### Task 5: 순위 — 등락률과 거래대금

**Files:** Modify `src/autotrade/app/stocks.py`, `web.py`(`stock_search`), `templates/stocks.html`.
Test `tests/test_app_stocks.py`.

**Interfaces:**
- Produces:
  - `stocks.RANK_SHOWN = 50`
  - `stocks.rankings() -> dict | None` — `{"date": date, "up": [...], "down": [...], "value": [...]}`,
    항목 `{symbol, name, close: float, change: float, value: float}`. 대상은 `_read_boards()`의 상장 보통주.
    `date`는 저장 일봉의 가장 늦은 마지막 날짜이고, 마지막 봉이 그 날짜이며 앞 봉이 있는 종목만 넣는다.
    `value = close × volume`. 저장 자료를 못 읽거나 대상이 없으면 None. `data_root()`별 `CACHE_S` 캐시.
  - `GET /stocks?rank=cap|up|down|value` (기본 `cap`, 모르는 값도 `cap`; `board`는 cap에서만).
- [ ] **Step 1: 실패하는 테스트**
  - `test_rankings_use_the_latest_date_only`: 세 종목(오르는 것, 내리는 것, 하루 앞에서 끊긴 것) → `date`가 최신,
    끊긴 종목 없음, `up[0]`이 오르는 것, `down[0]`이 내리는 것, `value`가 `close*volume` 큰 순.
  - `test_rankings_none_without_data`: meta 없음 → None, `/stocks?rank=up` 200 + `확인 불가`.
  - `test_rank_page_shows_the_date`: 본문에 기준 날짜 `YYYY-MM-DD`와 `종가×거래량` 설명.
- [ ] **Step 2:** `uv run --all-extras pytest tests/test_app_stocks.py -q` → FAIL.
- [ ] **Step 3:** 구현. 종목 수천 개의 파일을 읽으므로 계산은 백그라운드 스레드 하나로 하고, 첫 계산 중에는
  `"계산 중입니다"`를 보여 준다(`TossCalls`를 재사용). 읽기 전용 시험: 실제 data로 한 번 재서 걸린 초를
  보고한다 (`AUTOTRADE_DATA=<main>/data uv run python -c ...`, 결과의 종목·가격은 출력하지 않고 개수와 시간만).
- [ ] **Step 4:** 같은 명령 → PASS.
- [ ] **Step 5:** commit `feat(app): change and traded-value rankings`.

### Task 6: 문서, 전체 시험, 화면 확인

**Files:** Modify `docs/app.md`. Test `tests/test_app_files.py`.

- [ ] **Step 1:** `docs/app.md`에 화면 구성(왼쪽 메뉴, 계좌 탭, 카드, 바구니, 순위)을 적는다.
- [ ] **Step 2:** `env -u AUTOTRADE_DATA -u AUTOTRADE_DOTENV -u AUTOTRADE_SYNCED uv run --all-extras pytest -q`
  → 전부 PASS, 경고 없음 (약 12분, 백그라운드).
- [ ] **Step 3:** 임시 data 폴더(가짜 종목·가짜 장부)와 다른 포트로 앱을 띄워 390px·1280px 화면을 찍는다.
  실행 중인 앱(8765)과 실제 `data/`는 쓰지 않는다. 가로 넘침이 없고 표가 휴대폰에서 접히는지 확인한다.
- [ ] **Step 4:** commit `docs(app): new screens`.
