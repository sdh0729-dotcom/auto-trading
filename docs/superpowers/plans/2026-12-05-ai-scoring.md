# AI 계좌 1단계: 오늘 날짜 점수 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (Native, 사용자가 선택).

**Goal:** `lab bot refresh`로 수급·재무를 갱신하고, `lab bot score`가 검증 때와 같은 결합 모델로 마지막 거래일의 상위 20곳을 저장한다.

**Architecture:** `combined.inputs`의 계산부를 `combined.frames`로 빼서 연구(CUTOFF까지)와 실사용(제한 없음)이 같은 코드를 쓴다. 새 패키지 `autotrade/bot/`은 자료 갱신, 점검, 점수 저장만 한다. 주문 코드는 이 단계에 없다.

**Tech Stack:** pandas, lightgbm, typer, pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-ai-paper-account-design.md` §5, §6-1.

## Global Constraints
- 특징·설정은 검증 그대로: `HORIZON`, `model.LGBM_PARAMS`, `model.RETRAIN_DAYS`, 특징 목록은 가져다 쓴다(다시 정의하지 않는다).
- 연구 함수(`data.load_research`, `combined.inputs`)는 계속 `data.CUTOFF`에서 끊는다.
- `data/kr/financials.parquet`(연구 자료)와 `research/`는 쓰지 않는다. 점수 명령은 과거 성과 수치를 출력하지 않는다.
- 점수 파일에 시세·금액을 넣지 않는다. `data/bot/`(커밋 안 됨).
- 조용히 빈 자료로 점수를 내지 않는다. 지난 날짜를 나중에 채우지 않는다.

## Rulings (빌더 결정)
- 재학습 간격: 검증 시작일(`evaluate.VALID[0]`)에서 63거래일씩 끊은 구간의 첫날 기준으로 학습 행을 자른다. 매일 다시 맞추지만 학습 자료는 구간 동안 고정이고(결정적 학습), 저장해 둘 모델이 필요 없다.
- 새 재무(2024년~)는 `data/kr/financials-live.parquet`에 따로 둔다(연구 파일을 덮어쓸 위험 없음). 7일마다 갱신.
- 수급 갱신 대상 = 상장 보통주 ∩ 공시 수집이 끝난 종목.
- 점검 기준(점수 날짜 t의 행): 후보 ≥ 100, 투자자 수급이 t까지 있는 비율 ≥ 0.9, 재무 값 비율 ≥ 0.5, 최근 공시 특징이 하나라도 0이 아니고 공시 수집분의 마지막 날짜 ≥ t. 공매도·프로그램은 비율만 기록.
- 최종 검토 반영: 공시 수집이 t 뒤에 돌지 않은 후보와 t의 투자자 수급이 없는 후보는 순위에서 뺀다(학습 자료는 그대로). 공시 수집 완료 비율·프로그램 매매 비율도 0.9 미만이면 점수를 내지 않는다. 공매도는 금지 기간이 있어 기록만 한다. "구간 동안 학습 자료 고정"은 대상 종목·수급 보충이 늘면 조금 달라질 수 있다(미래 참조는 아님).
- t = 저장된 일봉의 마지막 거래일(오늘은 제외). 날짜를 인자로 받지 않는다. 전 거래일인지는 2단계의 앱이 확인한다.
- 성공 파일은 덮어쓰지 않는다. 실패는 `failures.jsonl`에 남기고 같은 날 다시 시도할 수 있다.

## Review Focus
1. 수급이 하루 늦거나 일부만 받아진 날: 점수를 내지 않고 이유를 남긴다.
2. 2024·2025 재무가 없을 때: t 행의 재무가 비어 실패한다.
3. t 뒤 자료가 저장돼 있어도 t의 특징·대상이 같다(미래 참조 없음).
4. 같은 날 두 번 실행: 처음 저장한 순위가 남는다.
5. 새 재무 갱신이 실패해도 이전 파일이 남는다.

---

### Task 1: 연구와 실사용이 같이 쓰는 입력 만들기
**Files:** Modify `src/autotrade/flows/data.py`, `src/autotrade/study/combined.py`; Test `tests/test_bot_score.py`
**Interfaces (Produces):**
- `data.load(symbols=None, until: date = CUTOFF) -> tuple[Panel, dict[str, DataFrame]]`; `load_research(symbols)`는 `load(symbols, CUTOFF)`.
- `combined.frames(panel, flows, table, end: date) -> tuple[Panel, DataFrame, DataFrame]` (자르기·공시 붙이기·특징·`_check_filled`). `combined.inputs(end)`는 `min(end, CUTOFF)`로 `frames`를 부른다.

- [ ] 테스트(실패 확인 후 구현):
  - `test_research_inputs_still_stop_at_the_cutoff`: 합성 자료(2024-09-30까지)에서 `inputs(date(2024,9,30))`의 X 날짜 ≤ CUTOFF, `load_research` 수급 ≤ CUTOFF.
  - `test_live_frames_equal_research_up_to_the_cutoff`: `frames(*data.load(until=CUTOFF), fundamentals.load(), CUTOFF)`의 X·mask가 `inputs(CUTOFF)`와 같다.
  - `test_live_frames_reach_past_the_cutoff_without_lookahead`: `until=date(2024,9,30)`은 CUTOFF 뒤 행이 있고, `end`를 5거래일 앞당겨도 그 날짜의 X·mask 행이 같다.
- [ ] `uv run --all-extras pytest -q tests/test_bot_score.py tests/test_study_combined.py` 통과, 커밋.

### Task 2: 점수와 점검
**Files:** Create `src/autotrade/bot/__init__.py`, `src/autotrade/bot/score.py`; Test 같은 파일
**Interfaces:**
- `score.NotReady(Exception)`; `score.TOP = 20`, `MIN_CANDIDATES = 100`, `MIN_FLOW_SHARE = 0.9`, `VERSION = "combined-1"`.
- `score.block_start(dates: DatetimeIndex, asof: Timestamp) -> Timestamp`
- `score.run(today: date) -> dict` — 성공하면 `data/bot/scores/<asof>.json`: `{asof, version, block_start, train_through, candidates, data:{bars, investor_share, short_share, program_share, financial_share, filings_through}, top:[{rank, symbol, name, score}]}`. 이미 있으면 그 내용을 그대로 돌려준다. 점검 실패는 `data/bot/failures.jsonl`에 `{date, asof, reason}`을 남기고 `NotReady`.
- 재무 = 연구 파일 + `financials-live.parquet`.

- [ ] 테스트: `test_score_is_the_walk_forward_of_that_day`(검증 구간의 t에서 `walk_forward(X, y, dates, VALID[0], t, HORIZON)`의 t 값과 같고 상위가 내림차순), `test_a_day_is_scored_once`, `test_missing_flows_for_the_day_fail`(마지막 날 수급 삭제 → NotReady, 점수 파일 없음, 실패 기록), `test_stale_financials_fail`, `test_old_filings_fail`, `test_the_file_holds_no_prices`(top 항목의 키 집합).
- [ ] 통과, 커밋.

### Task 3: 자료 갱신과 명령, 매일 작업
**Files:** Create `src/autotrade/bot/refresh.py`; Modify `src/autotrade/study/fundamentals.py`(`collect(..., path=None)`), `src/autotrade/cli.py`(`lab bot refresh`, `lab bot score`), `scripts/daily_kr.sh`; Test `tests/test_bot_refresh.py`
**Interfaces:**
- `refresh.flow_symbols() -> list[str]`(`collect.universe()` 순서 유지, `combined.covered_symbols()`만)
- `refresh.live_financials_path() -> Path`; `refresh.financials(client, symbols, today) -> dict | None`(7일 이내면 None; 연도 `range(2024, today.year)`)
- 수급은 기존 `flows.collect.collect`를 `collect_lock` 안에서 부른다.

- [ ] 테스트: 대상 종목이 덮인 상장 보통주만, 새 재무가 연구 파일을 바꾸지 않음, 7일 안에는 다시 받지 않음, DART가 빈 결과면 이전 파일 유지, CLI `bot score` 실패 시 종료 코드 ≠ 0.
- [ ] `daily_kr.sh`: 기존 갱신이 끝난 뒤 `lab bot refresh` → `lab bot score`. 별도 표시 `bot-done-$TODAY`/`bot-fail-$TODAY`(하루 3회까지), 실패해도 기존 갱신의 성공 표시는 그대로. `bash -n`으로 확인.
- [ ] 전체 테스트, 커밋.

### Task 4: 실제 자료로 확인
- [ ] `financials.parquet`를 임시 폴더에 복사해 두고, worktree에서 `AUTOTRADE_*`로 `lab bot refresh` 실행 시간 측정(08:20 전에 끝낼 수 있는지), `lab bot score` 실행: 시간, 점검 비율, 상위 20 확인. 연구 파일이 그대로인지 해시 비교.
- [ ] 최종 검토(opus), 사용자에게 결과 보고. 병합·push는 승인 뒤.
