# 수급 순위 모델: 학습·검증 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 수급 자료를 더한 순위 모델이 가격만 쓴 모델과 KODEX200 보유를 비용 뺀 뒤에도 이기는지 한 번의 검증으로 판정한다.

**Architecture:** `autotrade.flows` 안에 자료 읽기(기간 제한) → 특징 → LightGBM 순위 모델(걸어가며 학습) → 계좌 모의 → 판정·보고. 조회 자료만 읽고 주문 코드는 없다.

**Tech Stack:** Python 3.12, `uv`, pandas, LightGBM, typer, pytest (새 의존성 없음)

**Spec:** docs/superpowers/specs/2026-12-04-flow-model-design.md

## Global Constraints
- 아래 "고정한 것"의 값은 결과를 본 뒤 바꾸지 않는다.
- `lab verify --final`, `lab alloc verify --final`은 실행하지 않는다. research/seal-registry.json, periods-*.json, experiments.jsonl은 손대지 않는다.
- 연구 코드는 2024-09-05 뒤의 가격·수급을 읽지 않는다.
- LLM은 주문 경로에 넣지 않는다. 실주문·계좌 API 코드는 만들지 않는다.
- data/의 토스 시세는 커밋하지 않는다. 보고서에는 합계 지표만 싣는다.
- `unset VIRTUAL_ENV; /Users/dhshin/.local/bin/uv run --all-extras pytest -q`가 경고 없이 통과해야 커밋. push·합치기 안 함.

## 고정한 것

### 기간
| 구간 | 날짜 | 용도 |
|---|---|---|
| 학습 | 2019-07-01 ~ 2022-07-07 | 설정 4개 중 하나 고르기 |
| 검증 | 2022-07-08 ~ 2024-09-05 | 고른 것 하나를 **한 번** 판정 |
| 봉인(이미 열림) | 2024-09-06 ~ 2026-11-20 | 읽지 않음 |
| 앞으로 | 2026-12 ~ | 모의 기록(최종 판단, 다음 계획) |

- 국내 스윙과 같은 경계다. 검증 구간은 다른 가격 규칙 검증에 이미 3번 쓴 자료라 완전히 새 자료는 아니다.
- 걸어가며 학습: 63거래일마다 다시 학습, 그때까지의 자료 전부 사용, 정답 기간이 예측 시작일에 닿는 표본은 제외(H+1거래일).
- 학습 구간 안의 예측 시작일은 2020-07-01.
- 앞으로 쓸 모델은 2024-09-05까지로 학습해 고정한다.

### 시점
날짜 t의 특징은 t까지의 자료만 쓰고, 매매는 t+1 시가. 토스 수급의 `updatedAt`은 최근 자료 기준 다음 거래일 06:50이라 09:00 전에 받을 수 있다.

### 대상 종목
- 날짜별 `eligible_mask`(거래대금 상위 200, 그날 기준)에서 국내 주식 중 수급 파일이 있는 것. ETF 제외.
- `max_tick_cost_pct`는 끈다(호가 1칸 비용을 이미 계산하며, 켜면 5만원 이하 종목이 거의 남지 않는다).
- `flows.collect.universe()`는 쓰지 않는다(최근 거래대금 순서라 미래를 보게 된다).

### 특징
- **가격(두 모델 공통):** 수익률 5·20·60·120·250일, 변동성 20·60일, log 거래대금 20일 평균, 거래량 5일/60일, 종가/이동평균 20·50·150·200, 52주 고점·저점 대비, 미너비니 추세 조건 충족 수(8개, 상대강도는 250일 수익률의 당일 백분위 ≥ 0.7), 와인스타인 2단계(종가 > 150일선이고 150일선이 20일 전보다 높음), 다바스 상자 위치((종가−직전 20일 저가)/(직전 20일 고가−저가)), 오닐(직전 50일 고가 돌파이면서 거래량 ≥ 50일 평균 1.5배).
- **수급(수급 모델만):** 순매수 ÷ 총매수량을 1·5·20·60일 합으로: 외국인, 기관, 개인, 투신, 연기금, 사모. 외국인 보유율 변화 5·20·60일. 프로그램 비차익 순매수 ÷ 총매수량 1·5·20일. 공매도 거래량 비율 평균 5·20·60일.
- 총매수량 = 개인+외국인+기관+기타법인의 `buyVolume`, **같은 수급 파일**에서 계산한다. 가격 파일의 거래량으로 나누지 않는다(카카오 분할 전 비율 0.2, 분할 뒤 0.999로 어긋남 확인). `cfd*`는 버린다(2023-08부터).

### 정답과 모델
- 정답: `open[t+1+H] / open[t+1] − 1`의 그날 대상 종목 안 백분위(0~1).
- LightGBM 회귀: `n_estimators=300, learning_rate=0.03, num_leaves=15, min_data_in_leaf=500, feature_fraction=1.0, seed=0, deterministic=True, force_row_wise=True, num_threads=1`. 조정하지 않는다.

### 설정 4개 (이 밖의 시도 없음)
H ∈ {5, 20} × 나가는 방식 {`time`: t+1+H 시가에 매도, `bracket`: 진입가 −3% 손절 / +6% 익절, 못 닿으면 t+1+H 시가}.
`bracket`은 일봉이라 같은 날 둘 다 닿으면 손절로 본다. 시가가 이미 넘어섰으면 시가 체결.
학습 구간에서 수급 모델 "신호 계좌"의 비용 뺀 샤프가 가장 높은 하나를 고른다. 가격 모델은 같은 설정을 쓴다.

### 계좌 두 가지
| | 신호 계좌(판정) | 소액 계좌(참고) |
|---|---|---|
| 자본 | 5,000,000원 | 100,000원 |
| 동시 보유 | 10 | 2 |
| 종목당 | 자본의 1/10 | 50,000원까지 |
| 수량 | 정수 주 | 정수 주 |

빈 자리는 점수 높은 순으로 채우고 같은 종목은 겹쳐 사지 않는다. 비용: 수수료(`lab sync` 값), 매도세 0.20%, 슬리피지 1호가.
소액 계좌의 가격 제한은 분할 반영 가격으로 하므로 과거 시점에는 부정확하다.

### 합격 기준 (검증 구간, 신호 계좌, 전부 충족)
1. 수급 모델 순수익 > 가격 모델 순수익, 그리고 일간 수익 차이의 t ≥ 2.
2. 수급 모델 연환산 수익 − 생존 편향 추정치 > KODEX200 연환산 수익.
3. 손익비 ≥ 1.2, 최대 낙폭 ≤ 15%, 거래 ≥ 100, 이익 상위 5건을 빼도 흑자.

- 생존 편향 추정치 = max(0, 가격 모델을 현재 상장 종목만으로 돌린 연환산 − 상장폐지 종목까지 넣어 돌린 연환산). 수급 자료는 상장폐지 종목이 없다.
- 함께 보고(판정 아님): 슬리피지 2호가, 공매도 특징을 뺀 수급 모델(금지 기간 2020-04~2021-04, 2023-11 이후), 대상 종목 동일비중 보유, 소액 계좌, 64거래일 구간별 수익.
- **불합격이면** 설정·특징을 바꿔 다시 판정하지 않는다. 모의로라도 돌릴지는 "검증 불합격" 표시를 붙여 사용자가 정한다.
- 남는 한계: 오래된 수급 행은 `updatedAt`이 훨씬 뒤라 당시 값과 같은지 확인할 수 없다.

## Review Focus
- 수급 파일이 중간에 끊기거나 그날 행이 없는 종목 → 특징은 NaN, 앞 값으로 채우지 않는다.
- 총매수량이 0인 날(거래정지) → 비율 NaN, inf가 아니다.
- 보유 중 거래정지·상장폐지 → 매도 가능한 다음 시가에, 끝까지 없으면 마지막 종가에 `data_end`로 정리한다.
- 2024-09-05에 걸친 보유 → 구간 끝 종가에 `period_end`. 그 뒤 날짜는 읽지 않는다.
- 같은 입력으로 두 번 돌리면 결과가 완전히 같다.

---

### Task 1: 기간 제한 자료 읽기와 특징
**Files:** Create `src/autotrade/flows/data.py`, `src/autotrade/flows/features.py`; Test `tests/test_flows_features.py`
**Interfaces:**
- Produces: `data.CUTOFF = date(2024, 9, 5)`; `data.load_research(symbols: list[str] | None = None) -> tuple[Panel, dict[str, pd.DataFrame]]` (패널과 종류별 수급을 합친 종목별 프레임, 모두 `<= CUTOFF`, 가격은 2016-01-01 앞 400일부터); `data.eligible(panel: Panel, listed_only: bool = True) -> pd.DataFrame`
- Produces: `features.price_features(panel: Panel) -> pd.DataFrame`, `features.flow_features(panel: Panel, flows: dict) -> pd.DataFrame` (둘 다 (date, symbol) 인덱스, 열 이름 `FEATURES_PRICE`, `FEATURES_FLOW`); `features.label(panel: Panel, eligible: pd.DataFrame, horizon: int) -> pd.Series`

- [ ] 실패하는 테스트: `test_nothing_after_cutoff`(2024-09-06 행을 저장해 둬도 반환에 없음), `test_features_ignore_future`(t 뒤의 가격·수급을 바꿔도 t까지의 특징이 같음), `test_flow_ratio_uses_flow_totals`(가격 거래량을 10배로 바꿔도 수급 특징 동일), `test_zero_total_is_nan`, `test_missing_flow_day_is_nan`, `test_label_is_next_open_rank`, `test_eligible_has_no_etf_and_keeps_cheap_stocks`
- [ ] `pytest tests/test_flows_features.py -q` 실패 확인 → 구현 → 통과 확인
- [ ] 커밋 `feat(flows): research loader and features`

### Task 2: 걸어가며 학습하는 순위 모델
**Files:** Create `src/autotrade/flows/model.py`; Test `tests/test_flows_model.py`
**Interfaces:**
- Consumes: Task 1의 특징·정답
- Produces: `model.LGBM_PARAMS`, `model.RETRAIN_DAYS = 63`; `model.walk_forward(X: pd.DataFrame, y: pd.Series, dates: pd.DatetimeIndex, start: date, end: date, horizon: int) -> pd.Series` ((date, symbol) 점수)

- [ ] 실패하는 테스트: `test_purge_excludes_labels_reaching_prediction`(각 재학습의 마지막 학습일 + H+1 < 첫 예측일), `test_retrains_every_63_days`, `test_same_input_same_scores`, `test_learns_planted_signal`
- [ ] 실패 확인 → 구현 → 통과 → 커밋 `feat(flows): walk-forward ranking model`

### Task 3: 계좌 모의
**Files:** Create `src/autotrade/flows/simulate.py`; Test `tests/test_flows_simulate.py`
**Interfaces:**
- Consumes: `CostModel.fill_cash(symbol, side, qty, price)`, `Panel`
- Produces: `Account(capital: float, slots: int, max_per_name: float, max_price: float | None)`; `SIGNAL = Account(5_000_000, 10, 500_000, None)`, `SMALL = Account(100_000, 2, 50_000, 50_000)`; `simulate.run(scores: pd.Series, panel: Panel, costs: CostModel, account: Account, horizon: int, exit: Literal["time","bracket"]) -> PortfolioResult` (`autotrade.sizing.portfolio.PortfolioResult`: equity, fills(`TRADE_COLUMNS + qty, net_pnl, net_r`), skipped)
- 기존 `run_portfolio`는 같은 종목 겹침을 막지 않아 쓰지 않는다.

- [ ] 실패하는 테스트: `test_signal_t_fills_next_open`, `test_time_exit_at_open_after_horizon`, `test_stop_before_target_same_day`, `test_gap_fills_at_open`, `test_no_duplicate_symbol`, `test_whole_shares_and_caps`, `test_costs_reduce_cash`, `test_halt_then_data_end`, `test_open_position_closed_at_period_end`
- [ ] 실패 확인 → 구현 → 통과 → 커밋 `feat(flows): account simulator`

### Task 4: 고르기·판정·보고와 명령
**Files:** Create `src/autotrade/flows/evaluate.py`; Modify `src/autotrade/cli.py`; Test `tests/test_flows_evaluate.py`
**Interfaces:**
- Consumes: Task 1~3; `ExperimentLog(research/flows-experiments.jsonl)` (pocket="flows", market="kr", stage "screen" / "validate")
- Produces: `VARIANTS = [(5,"time"), (5,"bracket"), (20,"time"), (20,"bracket")]`; `select() -> dict`(학습 구간 4개 기록, 고른 설정); `validate() -> dict`(판정, `research/flows-report-kr.md` 작성); 명령 `lab flows-select`, `lab flows-validate`

- [ ] 실패하는 테스트: `test_select_reads_only_train`, `test_validate_needs_select`, `test_validate_runs_once`(두 번째는 거절), `test_pass_needs_all_three`(조건별로 하나씩 깨뜨려 불합격), `test_bias_haircut_applied`, `test_report_has_no_symbol_prices`
- [ ] 실패 확인 → 구현 → 전체 테스트 통과 → 커밋 `feat(flows): selection, one-time validation and report`

### Task 5: 실행
- [ ] 실자료 `lab flows-select` (AUTOTRADE_DATA, AUTOTRADE_DOTENV는 본 저장소를 가리킨다). 4개 결과와 고른 설정을 사용자에게 보고.
- [ ] 전체 검토 뒤 `lab flows-validate`를 **한 번** 실행. 불합격 항목까지 그대로 보고.
- [ ] research/flows-experiments.jsonl, flows-report-kr.md 커밋.

## 이 계획 밖 (검증 결과를 본 뒤)
- 앞으로의 모의 기록: 매 거래일 06:50 뒤 수급·가격 수집 → 점수 → 모의 매매. 최소 60거래일·청산 30건 뒤 KODEX200·가격 모델과 비교. 자동 실행(launchd) 등록은 사용자 승인이 필요하다.
- 앱의 자동 계좌(직접 매매 계좌와 분리), 다른 AI와의 비교 조건 맞추기.
