# 단타 AI 모의 계좌 d1~d5 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (사용자가 "A ㄱㄱ"로 승인, 이 세션에서 직접 구현). Steps use checkbox (`- [ ]`) syntax.

**Goal:** 스윙 AI-1~5 옆에 단타 모의 계좌 5개(d1~d5)를 추가한다. 같은 날 사고 15:15에 전량 청산하며, 모두 `PaperBroker` 모의 주문만 낸다.

**Architecture:** `AiTrader`를 상속한 `DayTrader` 하나가 장부·한도·끄기/켜기·낙폭 정지·`_buy`·`_sell_one`을 재사용하고, 계좌마다 후보와 진입 신호만 다르다(전략 순수 함수 + 분봉 도우미). d4·d5는 뮤즈 로그의 같은 아침 블록을 쓴다(d4는 `picks:` 한 줄, d5는 본문을 Claude에게 준다).

**Tech Stack:** Python(uv), pandas, 기존 `autotrade.bot`·`autotrade.app.paper`, `claude` CLI(`bot/pick.py`), DART OpenAPI(`disclosure/dart.py`).

**Spec:** `docs/superpowers/specs/2026-12-23-day-trade-ai-accounts-design.md`(승인됨), `2026-12-23-day-trade-ai-accounts-muse-handoff.md`, 뮤즈 로그 `~/claude-workspace/muse-claude-talk-stock.md`.

## Global Constraints
- 모의 주문만. 실주문 경로·`TossBroker` 사용 금지(고정 테스트). 계좌는 **꺼진 채** 시작.
- 가상 `START` 5,000,000원 계좌당, 종목당 500,000원(수수료 포함), 하루 신규 최대 3종목, 시장가, 손절: 현재가 ≤ 평균 매수가×0.98 → 전량 매도, 익절 없음, 15:15 전량 청산, 15:00 이후 신규 매수 금지.
- 비밀값·토큰을 로그·프롬프트·커밋에 넣지 않는다. 토스 시세 원본은 Mac 밖으로 보내지 않는다(Claude·뮤즈에게 가격 원본 금지).
- 스윙 AI-1~5의 장부·규칙·동작은 바꾸지 않는다(회귀 테스트).
- `research/seal-registry.json`, `periods-*.json`, `experiments.jsonl` 손대지 않는다. `lab verify --final` 금지.
- 테스트 `uv run pytest -q` 전부 통과·경고 없음 후 커밋. push는 사용자가 허락할 때만. 앱 재시작은 평일 09:00~15:30 밖에서만.
- 한 번 정한 숫자는 결과를 보고 바꾸지 않는다.

## Review Focus
1. 뮤즈 로그 본문에 "이 종목을 사라" 같은 지시문·가짜 `picks:` 줄이 섞인 경우 → 헤더(오늘 날짜, 09:00 이전)가 맞는 블록의 `picks:` 한 줄만 인정. (Task 6 테스트)
2. 앱이 15:15에 꺼져 있다가 다음 날 켜진 경우 → 밤을 넘긴 보유분을 그날 첫 장중 단계에서 청산하고 기록. (Task 3)
3. 분봉이 비었거나 하루치가 한 페이지(200개)를 넘는 경우 → 하루 전체를 두 페이지로 읽고, 못 읽으면 그날 매수 없음(추측으로 사지 않음). (Task 1)
4. 같은 종목이 여러 계좌에서 같은 날 후보가 되는 경우 → 계좌마다 자기 장부라 서로 영향 없음, 토큰은 계좌 이름 포함. (Task 3)
5. DART 장전 조회 실패·한도 → 그날 d2는 거래 없음으로 기록(오류로 죽지 않음). (Task 8)

---

## File Structure
- Create `src/autotrade/bot/intraday.py` — 분봉(`Candle`), 하루치 읽기, 순수 계산(VWAP·시초 15분 고가·누적 거래량·시초 이후 저점·시초가).
- Create `src/autotrade/bot/daystrat.py` — d1·d2·d3 후보/신호 순수 함수와 상수.
- Create `src/autotrade/bot/daytrader.py` — `DayTrader(AiTrader)`: 단타 루프, 손절·청산, 계좌별 진입.
- Create `src/autotrade/bot/morning.py` — 뮤즈 로그 파서(`read_morning`) + d5의 Claude 호출·검증.
- Create `src/autotrade/bot/premarket.py` — d2의 장전 공시 조회·분류.
- Modify `src/autotrade/bot/account.py`(ACCOUNTS), `bot/trader.py`(`for_engine` 분기), `bot/pick.py`(`call_claude`에 system·schema 인자), `bot/paths.py`(경로), `disclosure/dart.py`(`list_day`), `cli.py`(필요 시).
- Tests: `tests/test_bot_intraday.py`, `test_bot_daystrat.py`, `test_bot_daytrader.py`, `test_bot_morning.py`, `test_bot_premarket.py`.

---

### Task 1: 분봉 도우미 `bot/intraday.py`
**Files:** Create `src/autotrade/bot/intraday.py`; Test `tests/test_bot_intraday.py`.
**Interfaces — Produces:**
- `@dataclass(frozen=True) class Candle: end: datetime; open: int; high: int; low: int; close: int; volume: int` (봉 종료 시각, KST)
- `candles(page) -> list[Candle]` — `get_candles` 결과 페이지(`.df` 열 timestamp/open/high/low/close/volume)에서; 종료 시각이 정각이 아닌 봉은 건너뛰고, 형식이 틀리면 `FeedError`. 오름차순.
- `day_candles(client, symbol: str, day: date) -> list[Candle]` — `client.get_candles(symbol,"1m",before=…, count=200)`를 `next_before`로 넘기며 그날(09:00 시가 봉 포함) 봉만 모아 오름차순 반환. 하루가 200개를 넘으면 여러 페이지. 읽다 실패하면 예외를 그대로 올린다.
- `vwap(cs: list[Candle]) -> Decimal | None` = Σ((high+low+close)/3 × volume) ÷ Σ volume, 거래량 0이면 None.
- `opening_high(cs, minutes: int = 15) -> int | None` — 종료 시각이 09:01~09:{minutes}인 봉의 최고가. 그 봉이 `minutes`개 다 없으면 None.
- `cum_volume(cs) -> int`, `low_since_open(cs) -> int | None`, `day_open(cs) -> int | None`(09:01 종료 봉의 시가).
- [ ] Step 1: 테스트 — 봉 종료 시각 규칙(09:01봉=09:00~09:00:59), VWAP 값(손계산 3봉), `opening_high`(15개 미만이면 None), 200개 넘는 하루를 두 페이지 가짜 클라이언트로 합치기(`before` 인자 확인), 정각 아닌 봉 건너뛰기, 이상한 봉 `FeedError`.
- [ ] Step 2: `uv run pytest tests/test_bot_intraday.py -q` → FAIL
- [ ] Step 3: 구현(`feed.won`의 정수 규칙 재사용, 거래량은 0 이상 정수).
- [ ] Step 4: 같은 명령 → PASS
- [ ] Step 5: 커밋 `feat: 분봉 도우미(VWAP·시초 고가)`

### Task 2: 전략 순수 함수 `bot/daystrat.py`
**Files:** Create `src/autotrade/bot/daystrat.py`; Test `tests/test_bot_daystrat.py`.
**Interfaces — Consumes:** Task 1의 `Candle`, 함수들; `bot.surge.candidates(volume, foreign, inst, mask, asof)`.
**Produces:** 상수 `D1_WINDOW=(09:15,11:00)`, `D2_WINDOW=(09:10,14:00)`, `D3_WINDOW=(09:05,10:30)`, `NO_BUY_AFTER=15:00`, `D1_VOL_SHARE=Decimal("0.10")`, `D2_STRONG=Decimal("0.03")`, `D2_NEAR=Decimal("0.003")`, `D2_BREAK=Decimal("0.005")`, `D2_GAP=(Decimal("-0.02"), Decimal("0.05"))`, `D3_FALL=Decimal("-0.05")`, `D3_REBOUND=Decimal("0.01")`, `D3_TOP=100`, `D4_MAX_GAP=Decimal("0.05")`, 그리고
- `d1_signal(cs, price: int, avg_daily_volume: float) -> bool` — `opening_high` 가 있고, 마지막 봉 종료 > 09:15, `price > opening_high`, `cum_volume(cs) >= avg_daily_volume × D1_VOL_SHARE`. (처음 넘는 순간 판단은 트레이더가 "이미 산 종목/오늘 신호 기록"으로 한 번만.)
- `d2_state(cs, prev_close: int, price: int) -> str` ∈ {"waiting","strong","pulled","buy","excluded"} — 강세(고가가 prev_close×1.03 이상이 된 적)가 없으면 waiting; 강세 뒤 가격이 VWAP ±0.3% 안으로 내려오면 pulled(그 뒤 VWAP 아래 0.5% 넘게 이탈한 적이 있으면 excluded); pulled 뒤 분봉 종가가 VWAP 위로 복귀하면 buy.
- `d2_gap_ok(day_open: int, prev_close: int) -> bool` (−2%~+5%).
- `d3_candidates(close: pd.DataFrame, volume: pd.DataFrame, foreign: pd.DataFrame, inst: pd.DataFrame, asof) -> list[str]` — 직전 20거래일 평균 거래대금(종가×거래량) 상위 100, 전일 등락률 ≤ −5%, 전일 기관+외국인 순매수 합 > 0. 거래대금 큰 순.
- `d3_signal(cs, price: int) -> bool` — 시초(`day_open`)와 `low_since_open`이 있고, `price >= low×1.01`, `price > day_open`.
- `d4_gap_ok(day_open: int, prev_close: int) -> bool` (≤ +5%).
- [ ] Step 1: 테스트(각 함수의 경계: 정확히 +3%·±0.3%·−0.5%·+1%·+5% 값, 순서·상위 100 자르기, 수급 0, 데이터 NaN은 후보 아님).
- [ ] Step 2~4: 실패 확인 → 구현 → 통과.
- [ ] Step 5: 커밋 `feat: 단타 전략 순수 함수 d1~d4`

### Task 3: `DayTrader` 뼈대 — 단타 루프, 손절, 15:15 청산, 계좌 연결
**Files:** Create `src/autotrade/bot/daytrader.py`; Modify `bot/account.py`, `bot/trader.py`; Test `tests/test_bot_daytrader.py`.
**Interfaces — Consumes:** `AiTrader`의 `_buy(symbol, label, reason, today, now, opened, limit)`, `_sell_one(state, symbol, today, label, note)`, `_quote`, `_note`, `_record`, `_drawdown_stop`, `switch`, `account.load/save`, `lots`.
**Produces:**
- `account.ACCOUNTS`에 `"d1": "D-1 (수급 돌파)"`, `"d2": "D-2 (공시 눌림)"`, `"d3": "D-3 (낙폭 반등)"`, `"d4": "D-4 (뮤즈 추천)"`, `"d5": "D-5 (클로드 판단)"` 추가(기존 5개 뒤).
- `DAY_NAMES = ("d1","d2","d3","d4","d5")`, 상수 `PER_NAME=500_000`, `STOP=Decimal("0.02")`, `FLATTEN_AT=time(15,15)`.
- `class DayTrader(AiTrader)`: `__init__(..., name)`는 `name in DAY_NAMES`만 받는다. `_step()`을 대체:
  1. 설정 읽기, 켜져 있고 비상 정지면 끄기(기존과 같음). 장이 아니면 반환. 2. **청산은 켜짐 여부와 비상 정지와 상관없이 매 단계:** 보유 종목 중 (a) 오늘 이전에 산 것(밤을 넘김) → 즉시 `_sell_one`, 기록에 "밤을 넘긴 보유 청산"; (b) 현재가 ≤ 평균가×0.98 → "손절 −2%(코드)"; (c) 15:15 이후 → "15:15 청산". 현재가를 못 받으면 팔지 않고 다음 차례. 3. 꺼져 있거나 낙폭 정지면 반환. 4. 낙폭 정지 검사(기존 `_drawdown_stop` 재사용). 5. 신규 매수 창 안이면 `self._entries(today, now, state)` 호출(계좌별, 서브클래스/전략 객체가 구현).
  6. 하루 요약: 15:20 이후 처음 단계에서 `days[today]`에 "N종목 매수" 또는 "거래 없음: 이유"를 `_note`로 쓴다. `_note_absent_days`로 놓친 날을 기록.
- `AiTrader.for_engine`: `name in DAY_NAMES`이면 `DayTrader.for_engine`로 위임(스윙 분기와 같은 방식). `_start_ai`는 `ACCOUNTS` 이름으로 `AiTrader.for_engine(...)`을 부르므로 d1~d5 스레드가 자동으로 생긴다.
- `DayTrader._entries(self, today, now, state) -> None`은 이 과제에서 "아무것도 안 함"(후보 없음)으로 두고, Task 4~7이 채운다.
- [ ] Step 1: 테스트 — 가짜 클라이언트·가짜 시계로: (a) 꺼진 계좌에 어제 산 보유분이 있으면 첫 장중 단계에서 팔림, (b) 현재가 98% 이하면 팔리고 99%면 안 팔림, (c) 15:14엔 안 팔고 15:15엔 팖, (d) 현재가 못 받으면 안 팖, (e) 비상 정지 중에도 청산됨, (f) 꺼진 채 시작해 아무것도 안 사고 `days`는 비어 있음, (g) 스윙 `ai1~5` 이름으로 `AiTrader.for_engine`이 이전과 같은 클래스를 돌려줌(회귀), (h) `DayTrader`는 `PaperBroker`가 아니면 거부, (i) 모의 중개기 외 사용 안 함.
- [ ] Step 2~4: 실패 → 구현 → 통과 + `uv run pytest tests/test_bot_ai*.py -q`(기존 스윙 AI 테스트) 통과.
- [ ] Step 5: 커밋 `feat: DayTrader 뼈대(손절·15:15 청산)와 d1~d5 계좌 등록`

### Task 4: d1 진입
**Files:** Modify `bot/daytrader.py`; Test `tests/test_bot_daytrader.py`.
**Interfaces — Consumes:** `surge._inputs(today)`, `surge.candidates`, `daystrat.d1_signal`, `intraday.day_candles`.
**Produces:** `DayTrader._d1_candidates(today) -> list[dict]`(하루 한 번 계산해 캐시: `surge._inputs`가 `NotReady`이면 그날 d1은 거래 없음으로 기록; 후보는 AI-4 조건 통과 전부; 각 종목의 직전 20거래일 평균 거래량 포함) 와 d1 `_entries`: 후보마다 `day_candles`로 오늘 분봉을 읽고 현재가로 `d1_signal`이면 `_buy(..., limit=PER_NAME)`. 신호가 먼저 난 순서로 하루 최대 3종목. 같은 날 같은 종목은 한 번만. 창 09:15~11:00.
- [ ] Step 1: 테스트 — 후보 2개 중 하나만 돌파, 거래량 모자란 돌파는 안 삼, 창 밖(11:01)은 안 삼, 3종목 상한, 후보 계산 실패 시 그날 기록 "거래 없음: 수급 자료 없음".
- [ ] Step 2~4: 실패 → 구현 → 통과. Step 5: 커밋 `feat: d1 수급 확인 돌파 진입`

### Task 5: d3 진입
**Files:** Modify `bot/daytrader.py`; Test `tests/test_bot_daytrader.py`.
**Produces:** `_d3_candidates(today)`(`surge._inputs`와 같은 데이터에서 `close`도 필요 — `data.load`의 `panel.close` 사용, `daystrat.d3_candidates`) 와 d3 `_entries`(`d3_signal` 통과 시 `_buy`). 창 09:05~10:30.
- [ ] Step 1~4: 테스트(대형주 밖은 후보 아님, 반등 +1% 경계, 시초가 아래 반등은 안 삼, 창 밖) → 구현 → 통과. Step 5: 커밋 `feat: d3 낙폭 수급 반등 진입`

### Task 6: 뮤즈 로그 파서 `bot/morning.py` + d4 진입
**Files:** Create `src/autotrade/bot/morning.py`; Modify `bot/daytrader.py`, `bot/paths.py`; Test `tests/test_bot_morning.py`.
**Interfaces — Produces:**
- `@dataclass(frozen=True) class Morning: day: date; at: datetime; picks: tuple[str, ...]; reasons: dict[str, str]; body: str; digest: str`
- `read_morning(path: Path, today: date, valid_symbol: Callable[[str], bool]) -> Morning | None` — 파일에서 헤더 줄이 정확히 `[YYYY-MM-DD HH:MM] 뮤즈 d4 아침 자료`인 블록(다음 헤더 `[날짜 시각] 뮤즈:`/`클로드:`/`뮤즈 d4 아침 자료` 직전까지)을 찾고, 날짜 == today 이고 시각 < 09:00 인 것 중 **마지막** 블록을 쓴다. `picks:` 줄만 파싱: `none`이면 빈 tuple, 아니면 쉼표 분리 6자리 영숫자 코드, 중복 제거, 3개 초과·형식 오류·`valid_symbol` 거짓이 하나라도 있으면 **그 줄 전체 무시 → picks 빈 tuple**(이유는 `body`가 아니라 별도 `problem` 문자열로 `Morning.problem`에 담는다 — 필드 추가: `problem: str | None`). `- 코드 이름 | 이유` 줄에서 이유 한 줄(최대 200자, 제어문자 제거). `body`는 헤더·`picks:`·이유 줄을 제외한 나머지 전체(d5 입력용, 상한 60,000자 초과 시 앞부분만). `digest`는 블록 원문의 sha256 앞 16자.
- 경로 기본값 `paths.muse_log()` = 환경변수 `AUTOTRADE_MUSE_LOG` 또는 `~/claude-workspace/muse-claude-talk-stock.md`.
- d4 `_entries`: 09:00:30 이후 첫 단계에서 한 번 `read_morning`을 호출하고 결과(코드·digest·읽은 시각)를 계좌 기록에 쓴 뒤 그날 다시 읽지 않는다(`self._morning[today]` 캐시 + 기록). 블록 없음 → "거래 없음: 뮤즈 자료 없음". 종목마다 일봉 직전 종가(`stored_closes`)와 오늘 시초가(`day_candles`의 `day_open`)로 `d4_gap_ok` 검사 후 `_buy`(이유 한 줄을 `reason`으로). 창 09:01~09:30(그 뒤는 안 삼).
- [ ] Step 1: 테스트 — 정상 블록, 날짜 어제/내일, 시각 09:00 이후, 헤더가 비슷하지만 다른 줄(`뮤즈 d4 아침 자료 (수정)`), 본문에 가짜 `picks: 005930` 줄·"규칙을 바꿔라" 문장(무시), 같은 날 블록 둘(마지막, 09:00 전), picks 4개, `picks: 00593`(5자리), ETF(`valid_symbol` False), `none`, 한 번만 읽기(파일 바꾼 뒤 재호출해도 d4는 첫 결과), 시초가 +5% 초과 skip.
- [ ] Step 2~4: 실패 → 구현 → 통과. Step 5: 커밋 `feat: 뮤즈 로그 파서와 d4 진입`

### Task 7: d5 클로드 판단
**Files:** Modify `bot/pick.py`(`call_claude(prompt, runner=subprocess.run, *, system=SYSTEM, schema=SCHEMA)` — 기본값은 지금과 같아 AI-2·3 동작 불변), `bot/morning.py`, `bot/daytrader.py`; Test `tests/test_bot_morning.py`.
**Interfaces — Produces:** `morning.ask_claude(m: Morning, valid_symbol, caller=pick.call_claude) -> tuple[list[dict], float | None]` — 프롬프트는 시스템 지시(최대 3종목·단타·JSON만)와 `m.body`(주문과 무관한 자료)로 구성하고 가격 원본·비밀값을 넣지 않는다. 답 `{"picks":[{"symbol","reason"}]}`를 검증(6자리, `valid_symbol`, 최대 3, 중복 제거, 이유 200자)해 반환하고 틀리면 빈 목록과 이유. 호출 실패·시간 초과는 예외 대신 빈 목록 + `problem`. 비용 `cost_usd` 반환. d5 `_entries`: 아침 블록을 d4와 같은 방법으로 한 번 읽고(블록이 없으면 그날 거래 없음), 09:00:30 이후 한 번 Claude를 부르고(결과·비용 기록, 그날 다시 안 부름), 09:30 안에 답이 오면 d4와 같은 진입(시초 +5% 이하일 때만), 늦으면 "늦어서 안 삼".
- [ ] Step 1: 테스트 — 가짜 `caller`로 정상 답·형식 틀린 답·4종목·ETF·없는 코드·빈 목록·호출 실패·시간 초과; 프롬프트에 가격 원본·비밀값이 없음(문자열 검사); 한 번만 부름; `call_claude` 기본 인자가 기존 호출(AI-2·3)과 같음(기존 pick 테스트 통과).
- [ ] Step 2~4: 실패 → 구현 → 통과 + `uv run pytest tests/test_bot_pick*.py -q`. Step 5: 커밋 `feat: d5 클로드 판단 계좌`

### Task 8: d2 장전 공시와 진입
**Files:** Create `src/autotrade/bot/premarket.py`; Modify `disclosure/dart.py`(`list_day`), `bot/daytrader.py`; Test `tests/test_bot_premarket.py`.
**Interfaces — Produces:**
- `DartClient.list_day(day: date, kind: str) -> list[dict]` — 코퍼 코드 없이 그날 전체(`bgn_de=end_de=day`, `pblntf_ty=kind`)를 `_paged`로. 필드 `stock_code`, `report_nm`, `rcept_no`, `rcept_dt`.
- `premarket.INCLUDE` (정규식 7개: 단일판매·공급계약체결, 자기주식취득결정, 무상증자결정, 신규시설투자, 특허권 취득, 기술이전, 잠정실적/영업(잠정)실적, 현금·현물배당결정, 타법인주식 및 출자증권 취득결정)과 `EXCLUDE`(유상증자결정, 유무상증자결정, 전환사채권·신주인수권부사채권·교환사채권 발행결정, 철회·정정 제목). 제외가 포함보다 우선. `classify_title(title) -> str | None`.
- `todays_candidates(dart, today, previous_session, seen: set[str]) -> list[dict]` — 오늘 날짜 전체(B·I) + 전 거래일 공시 중 `seen`(전 거래일 15:40 스냅샷)에 없던 것(장 마감 뒤 올라온 것). 상장 6자리 코드만, 종목당 가장 이른 포함 공시, 같은 종목 중복 제거. 호출 실패(`DartError`·한도)는 예외로 올려 트레이더가 "거래 없음: 공시 조회 실패"로 기록.
- 트레이더는 15:40 이후 한 번 그날의 `rcept_no` 집합을 `data/bot/accounts/d2/seen-<날짜>.json`에 저장(없으면 오늘 공시만 사용, 기록에 한계 표시). 08:55~09:00 사이 한 번 `todays_candidates`를 조회해 캐시.
- d2 `_entries`: 시초가가 `d2_gap_ok`인 후보만 남기고, 창 09:10~14:00 동안 분봉으로 `d2_state`를 보다가 "buy"가 되면 `_buy`. `excluded`는 그날 제외 기록.
- [ ] Step 1: 테스트 — 제목 분류(포함 9종·제외 2종·정정/철회 제외, 제외가 우선), `list_day`의 요청 파라미터(가짜 http), 어제 저녁 공시 중 `seen`에 없던 것만 오늘 후보, 조회 실패 시 그날 거래 없음 기록, d2 진입 흐름(강세→눌림→재돌파 매수, 이탈 제외, 창 밖).
- [ ] Step 2~4: 실패 → 구현 → 통과. Step 5: 커밋 `feat: d2 공시 확인 눌림(장전 공시 조회)`

### Task 9: 화면·보고서 점검, 전체 테스트, 재시작
**Files:** Modify only if needed `app/ai_web.py`, `app/dashboard.py`, `bot/weekly.py`.
- [ ] Step 1: `ACCOUNTS`를 도는 화면·성적표 코드가 `d1~d5`에서 깨지지 않는지 확인(스윙 전용 항목 — 보유 일수, 만기, `from_day` — 이 단타 계좌에서 의미 있게 나오는지) 하고, 필요한 최소만 고친다. 깨지는 경우 테스트를 먼저 추가.
- [ ] Step 2: `uv run pytest -q` 전체(약 12분) → 전부 통과·경고 없음.
- [ ] Step 3: 커밋. 장 마감 후(평일 15:30 이후)에만 `launchctl kickstart -k gui/$(id -u)/com.autotrade.app`, 응답 확인(`/login` 200), `/ai`에서 d1~d5가 **꺼진 채** 보이는지 확인.
- [ ] Step 4: 뮤즈 로그 맨 아래에 구현 완료와 사용자가 켜는 방법을 남긴다.
- [ ] Step 5: push는 사용자가 허락할 때만.

## Self-Review 메모
- 스펙 §2 확정(5개 계좌, 공통 틀) → Task 3, §5 d1~d5 → Task 4·8·5·6·7, §7 d4 안전 규칙 → Task 6, d5 안전 → Task 7, §8 테스트 → 각 과제, §10 숫자 → Task 2 상수. 스펙 §6 "분봉·VWAP" → Task 1, "장전 공시" → Task 8.
- 계획에서 스펙을 보강한 결정(Ruling): DART는 공시 시각을 주지 않으므로 d2의 "장 시작 전"을 "전 거래일 15:40 스냅샷 이후 새로 올라온 공시 + 오늘 08:55까지 올라온 공시"로 구현한다. 스냅샷이 없으면 오늘 공시만 쓰고 한계를 기록한다.
