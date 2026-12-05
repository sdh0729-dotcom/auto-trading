# AI 계좌 3단계: Claude 선택(AI-2) Implementation Plan

> **For agentic workers:** superpowers:executing-plans (Native, 앞 단계와 같은 방식).

**Goal:** 모델 상위 20곳의 DART 공시를 Claude가 읽고 고른 것만 사는 AI-2 모의 계좌.

**Spec:** `docs/superpowers/specs/2026-12-05-ai-paper-account-design.md` §3, §5, §6-3, §9.

**Architecture:** `lab bot pick`(매일 작업만 부른다)이 `claude` CLI를 도구 없이 한 번 불러 `data/bot/picks/<asof>.json`을 쓴다. 앱의 AI-2 실행기(`AiTrader(name="ai2")`)는 그 파일만 읽는다. 앱 프로세스는 Claude를 부르지 않는다.

## Global Constraints
- 보내는 것: 후보 20곳의 DART 회사명·종목코드·공시 제목·접수일, 지금 가진 종목의 이름·코드. **종목코드 순서**(모델 순위가 드러나지 않게). 점수·순위·시세·금액·제출인(`filer`)·비고(`remark`)는 보내지 않는다. 이름은 DART 것만.
- 호출: `claude -p --safe-mode --tools "" --strict-mcp-config --setting-sources "" --no-session-persistence --disable-slash-commands --model claude-opus-5-5 --system-prompt … --output-format json --json-schema …`, 환경은 HOME·USER·PATH만, 빈 폴더에서, 시간 제한 600초, 대체 모델 없음.
- 답 검증: 후보 밖·보유 중·중복은 버리고 기록, 살 곳 3 이하. 0곳도 정상 답.
- 실패하면 그날 AI-2는 새 매수 없음, 이유를 기록. 모델 순위로 대신 사지 않는다.
- AI-2가 꺼져 있으면 부르지 않는다(보내는 것을 줄인다).
- 비상 정지·`app stop`·`app resume`은 두 계좌를 모두 끈다.
- 모의 중개기만. 사용자 장부는 건드리지 않는다.

## Review Focus
1. 프롬프트에 시세·점수·순위·제출인이 섞이지 않는다.
2. Claude 답이 어떻게 이상해도(형식, 후보 밖, 4곳 이상, 호출 실패) 검증 없이 주문이 되지 않는다.
3. 다른 날·다른 지시문 버전의 선택 파일로 사지 않는다.
4. 정지 경로가 두 계좌를 모두 끄고, 해제해도 꺼진 채다.
5. 공시 제목 속 지시문(주입)은 도구가 없고 답이 검증되므로 후보 안 선택 이상의 일을 못 한다.

---

### Task 1: `bot/pick.py`
**Files:** Create `src/autotrade/bot/pick.py`; Modify `bot/paths.py`(`picks_dir()`, `PROMPT_VERSION="pick-1"`), `bot/account.py`(`ACCOUNTS`에 ai2, `switch_off_all()`); Test `tests/test_bot_pick.py`
**Produces:** `run(today, *, call=call_claude, dart=..., force=False) -> dict | None`(꺼져 있으면 None), `PickFailed`, `call_claude(prompt, runner=subprocess.run) -> {"reply", "models", "cost_usd"}`. 파일 키: asof, score_version, prompt_version, model, picked_at, cost_usd, prompt, reply, held, buys, skips, dropped.
- [ ] 테스트: 코드 순서·금지 값 없음·DART 이름; DART 이름 없는 후보는 빠짐; 답 검증; 실패·형식 오류 → PickFailed + AI-2 기록, 파일 없음; 같은 날 두 번째는 호출 없음; 꺼짐 → 호출 없음; CLI 인자·환경 고정.
- [ ] 구현, 통과, 커밋.

### Task 2: AI-2 실행기
**Files:** Modify `bot/trader.py`; Test `tests/test_bot_trader.py`
- [ ] 테스트: 고른 순서대로만 삼; 못 사는 곳은 건너뛰고 모델 순위로 채우지 않음; 0곳 → "Claude가 살 곳을 고르지 않았습니다"; 파일 없음·날짜/버전 다름 → 대기; 점수 상위 20 밖 종목은 무시; AI-1과 장부 분리.
- [ ] 구현, 통과, 커밋.

### Task 3: 화면·연결·매일 작업·문서
**Files:** Modify `app/ai_web.py`, `templates/ai.html`, `app/paper_web.py`, `cli.py`(`_start_ai` → `{name: trader}`, `bot pick [--force]`, stop/resume), `scripts/daily_kr.sh`, `CLAUDE.md`, `docs/app.md`, `2026-12-05-app-redesign-design.md`; Test `tests/test_app_ai.py`, `tests/test_daily_script.py`
- [ ] 테스트: 계좌별 켜기/끄기; 비상 정지·stop·resume → 둘 다 꺼짐; AI-2 선택·이유 표시; 앱 모듈이 `bot.pick`을 import하지 않음; 매일 작업: 점수 성공 뒤 pick, 종료 코드 0=done, 3=꺼짐(표시 없음), 그 밖=실패 3회.
- [ ] 구현, 전체 테스트, 화면 확인, 커밋, 최종 검토(opus).

병합·앱 재시작·push·launchd에서의 실제 pick 한 번은 사용자 승인 뒤.
