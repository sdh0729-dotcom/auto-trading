# 규칙 카드: etf_rotation:f04c8cb9 (swing / kr, cycle 1)

## 판정

- **② 모의 자격**: 아니오
- **실돈 자격**: 아니오
- paper 탈락 항목: dsr, top_removed, mdd, min_trades
- real 탈락 항목: t_stat, dsr, top_removed, profit_factor, mdd, sealed_positive, min_trades
- ⚠ 검증 실행 3회 — 같은 검증 기간을 여러 번 보고 골랐을 수 있음 (선택 편향 주의)

## 규칙

- 계열: etf_rotation
- 파라미터: `{"k": 3.0, "lookback": 252, "rebalance": 20, "top_k": 2}`
- 확신도 산식: (미기재)

## 기간

- train: 2016-01-04 ~ 2022-07-07
- valid: 2022-07-08 ~ 2024-09-05
- sealed: 2024-09-06 ~ 2026-11-20

## 단계별 성적

### screen

| 항목 | 값 |
|---|---|
| n_trades | 107 |
| mean_net_r | 0.3571 |
| t_stat | 2.722 |
| profit_factor | 0.9394 |
| win_rate | 0.5421 |
| sum_net_return | -0.1377 |
| n_data_end | 0 |

### validate

| 항목 | 값 |
|---|---|
| screen_mean_net_r | 0.3571 |
| valid_segments | 2022-07-08, 2023-01-20, 2023-01-21, 2023-08-06, 2023-08-07, 2024-02-20, 2024-02-21, 2024-09-05 |
| valid_segment_net_sums | 0.05196, 0.6504, -0.2958, -0.2252 |
| 검증 기간 구간 안정성 (valid_segments_positive: 검증 기간 4개 구간 중 순수익 > 0 구간 수) | 2 |
| valid_n_trades | 17 |
| valid_net_pnl (KRW) | 1,445,340 |
| valid_return | 0.2891 |
| benchmark | 069500 |
| benchmark_return | 0.1652 |
| valid_daily_sharpe | 0.04926 |
| valid_sharpe_annual | 0.7819 |
| valid_mdd | 0.1691 |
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
| failed | dsr, top_removed, mdd, min_trades |
| sr_var_trials_source | validate_daily_sharpes |
| mean_cost_r | 0.01127 |
| n_data_end | 0 |
| valid_n_trades | 17 |
| n_trades | 4 |
| t_stat | 2.179 |
| dsr | 0.01071 |
| pbo | 0.3423 |
| top_removed (KRW) | 0 |
| profit_factor | inf |
| mdd | 0.1563 |
| valid_net_pnl (KRW) | 1,445,159 |
| sealed_net_pnl (KRW) | 481,237 |
| sharpe | 0.5077 |
| sr | 0.03198 |
| skew | 1.571 |
| kurt | 44.81 |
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
| mean_cost_r | 0.02854 |
| n_data_end | 0 |
| valid_n_trades | 11 |
| n_trades | 16 |
| t_stat | -1.032 |
| dsr | 4.134e-06 |
| pbo | 0.3423 |
| top_removed (KRW) | -11,409 |
| profit_factor | 0.3233 |
| mdd | 0.1714 |
| valid_net_pnl (KRW) | 4,726 |
| sealed_net_pnl (KRW) | -7,721 |
| sharpe | -0.9295 |
| sr | -0.05855 |
| skew | -1.089 |
| kurt | 16.11 |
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
| net_pnl_ours (KRW) | 481,237 |
| net_pnl_naut (KRW) | 481,237 |
| net_pnl_diff (KRW) | -0.1197 |
| net_pnl_rel_diff | -2.487e-07 |
| n_mismatches | 0 |
| mismatches | - |

### real

| 항목 | 값 |
|---|---|
| n_ours | 16 |
| n_naut | 16 |
| matched | 16 |
| matched_share | 1 |
| exit_reason_agreement | 1 |
| net_pnl_ours (KRW) | -7,718 |
| net_pnl_naut (KRW) | -7,721 |
| net_pnl_diff (KRW) | -2.605 |
| net_pnl_rel_diff | -0.0003375 |
| n_mismatches | 2 |
| mismatches | {"symbol": "371460", "entry_date": "2025-03-06T00:00:00", "exit_date": "2025-03-25T00:00:00", "field": "exit_price", "ours": null, "naut": null}, {"symbol": "371160", "entry_date": "2025-09-26T00:00:00", "exit_date": "2025-10-17T00:00:00", "field": "exit_price", "ours": null, "naut": null} |

## 고정 한계

- 상장폐지 종목(kr): 2026-12-01 수집의 pykrx 일봉 보충 — 대상 477, 받음 458, 빈 응답 10, 실패 8, 건너뜀 1. 대상 목록은 KIND 상장폐지 현황(코스피·코스닥 보통주만 — 상장폐지 ETF·우선주는 없음)이다. 받지 못한 상장폐지 종목은 빠져 있어 생존 편향이 남을 수 있다.
- 미국 시세는 NBBO(전 거래소 최우선 호가)가 아니다 — 토스 제공 시세 기준.
- 과거 거래정지·투자유의(관리)종목 이력이 없다 — 당시 매매할 수 없던 날·종목이 포함됐을 수 있다.
- 국내 일봉: 2025-03-04 이후는 KRX 정규장 시세(pykrx)로 대체 — 2026-12-01 수집 기준 대상 3928, 대체 3864, 척도 불일치 47, 빈 응답 0, 실패 0. 대체하지 못한 종목은 토스 KRX+NXT 통합 시세(NXT 시간대 체결 포함)로 남아 있다.
