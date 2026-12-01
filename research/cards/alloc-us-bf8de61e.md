# alloc us 최종 검증 — qlgbm|rolling|0.90

- setting: `qlgbm|rolling|0.90` (twin `qlgbm|none|0.90`)
- rule_id: `alloc:bf8de61e` | upper_tol: 1.25
- seal ticket opened_at: 2026-12-01T03:21:50.597200+00:00 (cycle 1; tickets remaining for alloc/us: 2)
- sealed window: 2024-09-17 ~ 2026-11-20 | train 2016-01-04 ~ 2022-07-13 | valid 2022-07-14 ~ 2024-09-16 | data cutoff 2026-11-20
- latest validate run: 1 | sealed anchors: 113 | symbols: 66
- decision variant: with_stocks; etf_only reported
- **verdict: PASS** (with_stocks pass_all yes)

## with_stocks

| row | exceed_rate | cvar95 | mdd | sharpe | cagr | turnover | cash_share | check_bind_share | closed_out |
|---|---|---|---|---|---|---|---|---|---|
| setting | 0.0796 | 0.0107 | 0.0873 | 0.6082 | 0.0858 | 1.3499 | 0.3913 | 1.0000 | 0 |
| none twin | 0.1150 | 0.0117 | 0.0928 | 0.4260 | 0.0731 | 1.4318 | 0.3561 | 1.0000 | 0 |
| SPY | 0.6283 | 0.0246 | 0.1876 | 0.4364 | 0.1038 | 0.4632 | 0.0000 | nan | 0 |
| 60/40 | 0.2743 | 0.0150 | 0.1043 | 0.3147 | 0.0691 | 0.5498 | 0.0000 | nan | 0 |
| equal weight | 0.9204 | 0.0348 | 0.2545 | 0.5360 | 0.1481 | 1.1872 | 0.0706 | nan | 0 |

pass (vs SPY and the none twin): exceed yes, downside yes, sharpe yes, beats_raw yes, all yes

## etf_only

| row | exceed_rate | cvar95 | mdd | sharpe | cagr | turnover | cash_share | check_bind_share | closed_out |
|---|---|---|---|---|---|---|---|---|---|
| setting | 0.1150 | 0.0115 | 0.0693 | 0.1496 | 0.0492 | 1.8375 | 0.0341 | 0.1239 | 0 |
| none twin | 0.1150 | 0.0115 | 0.0693 | 0.1524 | 0.0494 | 1.8282 | 0.0325 | 0.0885 | 0 |
| SPY | 0.6283 | 0.0246 | 0.1876 | 0.4364 | 0.1038 | 0.4632 | 0.0000 | nan | 0 |
| 60/40 | 0.2743 | 0.0150 | 0.1043 | 0.3147 | 0.0691 | 0.5498 | 0.0000 | nan | 0 |
| equal weight | 0.2389 | 0.0150 | 0.0938 | 0.4660 | 0.0845 | 0.6057 | 0.0130 | nan | 0 |

pass (vs SPY and the none twin): exceed yes, downside yes, sharpe no, beats_raw no, all no

## 한계

- 생존편향(사용자 결정 A): 토스 저장소에 상장폐지 미국 주식이 거의 없어 인수·폐지된 대형주가 빠진다. 판정은 주식 포함(with_stocks) 버전 기준이고, ETF만(etf_only) 버전을 같은 설정으로 나란히 보고해 편향의 크기를 잰다.
- 지표만 싣는다(가격·비중 값 없음). PBO는 봉인 기간에서 계산하지 않는다.
