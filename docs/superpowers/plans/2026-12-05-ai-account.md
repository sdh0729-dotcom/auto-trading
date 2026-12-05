# AI 계좌 2단계: AI-1 모의 계좌와 화면 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (Native, 사용자가 선택).

**Goal:** 점수 순위대로 사고 20거래일째 파는 AI-1 모의 계좌를 앱 안에서 돌리고 [AI 모의] 화면에 보인다.

**Architecture:** `Engine`은 쓰지 않는다(보호 주문을 걸고, `check_buy`는 보호 없는 보유가 있으면 매수를 막는다). 계좌마다 `Ledger(data/bot/accounts/ai1/ledger.jsonl, starting_cash=5_000_000)`와 기존 `PaperBroker`(비용·체결 동일)를 만들고, `bot/trader.py`의 스레드가 시장가만 낸다. `bot/account.py`는 설정·평가·기록(주문 없음), `app/ai_web.py`는 화면.

**Spec:** `docs/superpowers/specs/2026-12-05-ai-paper-account-design.md` §5, §6-2.

## Global Constraints
- 모의 중개기만(`PaperBroker`가 아니면 `TypeError`). 처음에는 꺼짐. 실주문 코드 없음. Claude 호출 없음(3단계).
- 10종목, 1종목 500,000원 이하, 하루 새 매수 3, 20거래일째 매도, 손절·익절 없음, 추가·당일 재매수 없음, 낙폭 25% 정지(사용자만 해제).
- 비상 정지: 앱 버튼·`lab app stop`·`lab app resume`·실행 스레드 모두 AI를 끈다. 꺼져 있거나 정지 중에도 만기 매도는 계속.
- 사용자 장부·`data/app/paper`·`limits.json`은 읽지도 쓰지도 않는다. AI 오류는 AI 계좌 기록에만.
- 점수는 `asof == 전 거래일`, `version == score.VERSION`일 때만. 없으면 그날 새 매수 없음, 이유를 남김.

## Rulings
- 매수 시간: 09:01 ~ 10:00(과거 시험은 시가 매수). 넘기면 그날은 "놓침". 켠 뒤에는 **다음에 열리는 장부터**.
- 순위 내려가기: 영구 사유(유의 종목, 상장폐지, 보유·당일 매도, 1주도 못 삼, 상한가, 09:10 뒤에도 당일 거래 없음)는 다음 순위. 일시 사유(조회 실패, 09:10 전 거래 없음)는 그 자리에서 멈추고 다음 번에 같은 종목부터.
- 당일 거래 확인: 오늘 09:00 뒤의 1분봉이 있어야 산다/판다(전일 종가로 체결되지 않게).
- 만기: `auto.holding_due(session, 산 날, 오늘, 20)`. 앱이 꺼져 지났으면 처음 기회에 팔고 기록.
- 평가·낙폭: 장부 체결 + 저장된 일봉 종가로 날짜별 평가, 오늘은 현재가. 최고점은 마지막으로 켠 날부터. 보유 종목 현재가가 없으면 그날 사지 않음. (액면분할이 보유 중에 있으면 평가가 틀릴 수 있음 — 내 모의 계좌와 같은 한계.)
- AI-2는 화면에 "준비 중"만, 스위치·장부는 3단계.
- 앱 엔진이 실행 중일 때만 AI 스레드를 띄운다(앱이 두 개 돌지 않게).

## Review Focus
1. 앱 재시작·반복 실행에도 하루 3종목·같은 종목 한 번.
2. 시세 조회 실패 한 번에 낮은 순위를 사지 않는다.
3. 낡은 점수·점수 없음에서 사지 않는다.
4. 비상 정지 뒤 해제해도 꺼진 채, 만기 매도는 계속.
5. 내 모의 계좌 장부·초기화와 서로 영향 없음.

---

### Task 1: 계좌 (설정·장부·평가)
**Files:** Create `src/autotrade/bot/account.py`; Test `tests/test_bot_account.py`
**Interfaces (Produces):**
- `START = 5_000_000`; `root(name="ai1") -> Path`; `ledger(name, clock) -> Ledger`
- `Settings(on=False, from_day: str|None=None, peak_from: str|None=None, tripped: str|None=None, days: dict)`; `load(name) -> (Settings, error)`(없거나 깨지면 꺼짐), `save(name, s)`, `switch_off(name) -> bool`
- `values(state, days: list[date], closes: Callable[[str], Series|None]) -> Series` (날짜별 평가금액)
- `drawdown(series) -> float` (0..1)
- [ ] 테스트: 파일 없음/깨짐 → 꺼짐; `values`가 매수 전·보유 중·매도 후 손으로 계산한 값; 종가 없는 날은 직전 값; `drawdown([100,120,90]) == 0.25`.
- [ ] 구현, 통과, 커밋.

### Task 2: 실행기
**Files:** Create `src/autotrade/bot/trader.py`; Test `tests/test_bot_trader.py` (`tests.test_paper_engine`의 `Clock`, `FakeClient` 재사용)
**Interfaces:**
- `AiTrader(broker, ledger, client, session, clock, *, name="ai1", closes=stored_closes, scores=score.scores_dir)`; `step()`, `run(stop_event)`, `switch(on: bool) -> str|None`(거절 이유), `switch_off()`
- 상수 `MAX_POSITIONS=10, PER_NAME=500_000, DAILY_BUYS=3, HOLD_DAYS=20, DRAWDOWN=0.25, BUY_FROM=09:01, BUY_UNTIL=10:00, NO_TRADE_SKIP=09:10`
- 토큰 `ai1-buy-{symbol}-{YYYYMMDD}`, `ai1-sell-…`. `place(check=)`에서 한도를 장부 잠금 안에서 다시 확인.
- [ ] 테스트(각각 실패 확인): 모의 중개기가 아니면 TypeError; 기본 꺼짐 → 아무 조회·주문 없음; 켠 당일 장중에는 안 사고 다음 거래일에 순위대로 3종목·각 ≤500,000(수수료 포함)·보호 주문 없음; 재시작 후에도 3종목; 점수 없음/전 거래일 아님/버전 다름 → 0건·기록; 유의·보유·비싼·상한가는 건너뛰고 다음 순위; 조회 실패는 멈췄다가 같은 종목부터; 09:10 전 거래 없음은 대기, 뒤는 건너뜀; 10:00 뒤 → 놓침 기록; 10종목 상한; 20번째 거래일에 매도(19번째는 아님), 놓친 만기는 다음 기회; 꺼짐·정지 중에도 만기 매도; 정지 → 꺼짐, 해제 뒤에도 꺼짐; 25% 하락 → tripped·매수 없음, 다시 켜면 최고점 재설정; 오류는 AI 기록에만.
- [ ] 구현, 통과, 커밋.

### Task 3: 화면·연결
**Files:** Create `src/autotrade/app/ai_web.py`, `templates/ai.html`; Modify `templates/_accounts.html`, `app/web.py`(`create_app(..., ai=None)`, `is_paper`), `app/paper_web.py`(engage에서 AI 끄기), `cli.py`(`_start_ai`, `app stop`/`resume`), `docs/app.md`; Test `tests/test_app_ai.py`
- `GET /ai`(로그인 필요): 평가금액·수익률·같은 기간 KODEX200·최대 낙폭·거래일 수, 보유(산 날·남은 거래일), 최근 거래, 오늘/최신 상위 20, 선택·거른 이유, 못 돈 날, AI-2 "준비 중". 60거래일 전 "판단하지 않습니다". 직접 주문 없음.
- `POST /ai/switch`(CSRF): 켜기/끄기. 정지 중·실행기 없음은 거절.
- [ ] 테스트: 기본 꺼짐과 안내 문구; 켜기/끄기; 정지 중 켜기 거절; 비상 정지 버튼 → 꺼짐; CLI stop/resume → 꺼짐; `paper-reset` 뒤 AI 장부 그대로; AI 매매가 내 모의 화면·장부에 없음.
- [ ] 구현, 전체 테스트, 화면 확인, 커밋, 최종 검토(opus).

병합·앱 재시작·push는 사용자 승인 뒤.
