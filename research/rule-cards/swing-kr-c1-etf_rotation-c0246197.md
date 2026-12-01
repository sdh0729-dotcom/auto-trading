# 규칙 카드: etf_rotation:c0246197 (swing / kr, cycle 1)

## 판정

- **② 모의 자격**: 아니오
- **실돈 자격**: 아니오
- paper 탈락 항목: t_stat, dsr, top_removed, mdd, min_trades
- real 탈락 항목: t_stat, dsr, top_removed, profit_factor, mdd, sealed_positive, min_trades
- ⚠ 검증 실행 3회 — 같은 검증 기간을 여러 번 보고 골랐을 수 있음 (선택 편향 주의)

## 규칙

- 계열: etf_rotation
- 파라미터: `{"k": 3.0, "lookback": 63, "rebalance": 20, "top_k": 1}`
- 확신도 산식: (미기재)

## 기간

- train: 2016-01-04 ~ 2022-07-07
- valid: 2022-07-08 ~ 2024-09-05
- sealed: 2024-09-06 ~ 2026-11-20

## 단계별 성적

### screen

| 항목 | 값 |
|---|---|
| n_trades | 61 |
| mean_net_r | 0.4575 |
| t_stat | 2.73 |
| profit_factor | 1.392 |
| win_rate | 0.6066 |
| sum_net_return | 0.3895 |
| n_data_end | 0 |

### validate

| 항목 | 값 |
|---|---|
| screen_mean_net_r | 0.4575 |
| valid_segments | 2022-07-08, 2023-01-20, 2023-01-21, 2023-08-06, 2023-08-07, 2024-02-20, 2024-02-21, 2024-09-05 |
| valid_segment_net_sums | 0.005923, 0.6061, -0.02575, -0.3585 |
| 검증 기간 구간 안정성 (valid_segments_positive: 검증 기간 4개 구간 중 순수익 > 0 구간 수) | 2 |
| valid_n_trades | 8 |
| valid_net_pnl (KRW) | 1,638,640 |
| valid_return | 0.3277 |
| benchmark | 069500 |
| benchmark_return | 0.1652 |
| valid_daily_sharpe | 0.05338 |
| valid_sharpe_annual | 0.8474 |
| valid_mdd | 0.1692 |
| scenario | paper |
| capital_krw (KRW) | 5000000 |
| currency | KRW |
| pbo | 0.3423 |
| pbo_candidates | 158 |
| in_top | 예 |
| recommended | 예 |
| recommended_ids | etf_rotation:8656c8b6, etf_rotation:c0246197, etf_rotation:f04c8cb9 |
| validate_run | 3 |

## 자본 시나리오 (봉인, NautilusTrader, 손익 KRW)

### paper

| 항목 | 값 |
|---|---|
| capital_krw (KRW) | 5000000 |
| currency | KRW |
| amount_ccy | KRW |
| fractional | 아니오 |
| passed | 아니오 |
| failed | t_stat, dsr, top_removed, mdd, min_trades |
| sr_var_trials_source | validate_daily_sharpes |
| mean_cost_r | 0.01183 |
| n_data_end | 0 |
| valid_n_trades | 8 |
| n_trades | 4 |
| t_stat | 0.4064 |
| dsr | 0.01413 |
| pbo | 0.3423 |
| top_removed (KRW) | 0 |
| profit_factor | 4.778 |
| mdd | 0.1685 |
| valid_net_pnl (KRW) | 1,638,550 |
| sealed_net_pnl (KRW) | 1,040,008 |
| sharpe | 0.5973 |
| sr | 0.03763 |
| skew | 1.943 |
| kurt | 33.23 |
| n_obs | 533 |
| n_trials | 361 |
| sr_var_trials | 0.001931 |

### real

| 항목 | 값 |
|---|---|
| capital_krw (KRW) | 50000 |
| currency | KRW |
| amount_ccy | KRW |
| fractional | 아니오 |
| passed | 아니오 |
| failed | t_stat, dsr, top_removed, profit_factor, mdd, sealed_positive, min_trades |
| sr_var_trials_source | validate_daily_sharpes |
| mean_cost_r | 0.02009 |
| n_data_end | 0 |
| valid_n_trades | 17 |
| n_trades | 5 |
| t_stat | -1.264 |
| dsr | 1.117e-05 |
| pbo | 0.3423 |
| top_removed (KRW) | 0 |
| profit_factor | 0.2209 |
| mdd | 0.1624 |
| valid_net_pnl (KRW) | 10,684 |
| sealed_net_pnl (KRW) | -7,014 |
| sharpe | -0.8424 |
| sr | -0.05306 |
| skew | -0.4257 |
| kurt | 17.57 |
| n_obs | 533 |
| n_trials | 361 |
| sr_var_trials | 0.001931 |

## 시뮬레이터 대조 (parity)

### paper

| 항목 | 값 |
|---|---|
| n_ours | 4 |
| n_naut | 4 |
| matched | 4 |
| matched_share | 1 |
| exit_reason_agreement | 1 |
| net_pnl_ours (KRW) | 1,040,013 |
| net_pnl_naut (KRW) | 1,040,008 |
| net_pnl_diff (KRW) | -5.497 |
| net_pnl_rel_diff | -5.285e-06 |
| n_mismatches | 1 |
| mismatches | {"symbol": "458250", "entry_date": "2024-10-04T00:00:00", "exit_date": "2024-10-10T00:00:00", "field": "exit_price", "ours": null, "naut": null} |

### real

| 항목 | 값 |
|---|---|
| n_ours | 5 |
| n_naut | 5 |
| matched | 5 |
| matched_share | 1 |
| exit_reason_agreement | 1 |
| net_pnl_ours (KRW) | -7,012 |
| net_pnl_naut (KRW) | -7,014 |
| net_pnl_diff (KRW) | -1.594 |
| net_pnl_rel_diff | -0.0002273 |
| n_mismatches | 1 |
| mismatches | {"symbol": "364980", "entry_date": "2024-10-04T00:00:00", "exit_date": "2024-10-22T00:00:00", "field": "exit_price", "ours": null, "naut": null} |

## 고정 한계

- 상장폐지 종목(kr): 2026-12-01 수집의 pykrx 일봉 보충 — 대상 477, 받음 458, 빈 응답 10, 실패 8, 건너뜀 1. 대상 목록은 KIND 상장폐지 현황(코스피·코스닥 보통주만 — 상장폐지 ETF·우선주는 없음)이다. 받지 못한 상장폐지 종목은 빠져 있어 생존 편향이 남을 수 있다.
- 미국 시세는 NBBO(전 거래소 최우선 호가)가 아니다 — 토스 제공 시세 기준.
- 과거 거래정지·투자유의(관리)종목 이력이 없다 — 당시 매매할 수 없던 날·종목이 포함됐을 수 있다.
- 국내 일봉: 2025-03-04 이후는 KRX 정규장 시세(pykrx)로 대체 — 2026-12-01 수집 기준 대상 3928, 대체 3864, 척도 불일치 47, 빈 응답 0, 실패 0. 대체하지 못한 종목은 토스 KRX+NXT 통합 시세(NXT 시간대 체결 포함)로 남아 있다.
