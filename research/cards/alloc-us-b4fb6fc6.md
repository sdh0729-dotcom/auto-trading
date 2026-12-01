# alloc us 최종 검증 — qlgbm|time|0.95

- setting: `qlgbm|time|0.95` (twin `qlgbm|none|0.95`)
- rule_id: `alloc:b4fb6fc6` | upper_tol: 1.25
- seal ticket opened_at: 2026-12-01T03:26:23.304664+00:00 (cycle 1; tickets remaining for alloc/us: 1)
- sealed window: 2024-09-17 ~ 2026-11-20 | train 2016-01-04 ~ 2022-07-13 | valid 2022-07-14 ~ 2024-09-16 | data cutoff 2026-11-20
- latest validate run: 1 | sealed anchors: 113 | symbols: 66
- decision variant: with_stocks; etf_only reported
- **verdict: FAIL** (with_stocks pass_all no)

## with_stocks

| row | exceed_rate | cvar95 | mdd | sharpe | cagr | turnover | cash_share | check_bind_share | closed_out |
|---|---|---|---|---|---|---|---|---|---|
| setting | 0.0354 | 0.0077 | 0.0652 | 0.1370 | 0.0462 | 1.1926 | 0.5413 | 1.0000 | 0 |
| none twin | 0.0531 | 0.0087 | 0.0742 | 0.4470 | 0.0669 | 1.1205 | 0.4840 | 1.0000 | 0 |
| SPY | 0.6283 | 0.0246 | 0.1876 | 0.4364 | 0.1038 | 0.4632 | 0.0000 | nan | 0 |
| 60/40 | 0.2743 | 0.0150 | 0.1043 | 0.3147 | 0.0691 | 0.5498 | 0.0000 | nan | 0 |
| equal weight | 0.9204 | 0.0348 | 0.2545 | 0.5360 | 0.1481 | 1.1872 | 0.0706 | nan | 0 |

pass (vs SPY and the none twin): exceed yes, downside yes, sharpe no, beats_raw yes, all no

## etf_only

| row | exceed_rate | cvar95 | mdd | sharpe | cagr | turnover | cash_share | check_bind_share | closed_out |
|---|---|---|---|---|---|---|---|---|---|
| setting | 0.0796 | 0.0107 | 0.0622 | -0.0034 | 0.0373 | 2.3005 | 0.0945 | 0.3982 | 0 |
| none twin | 0.1062 | 0.0112 | 0.0703 | 0.0622 | 0.0421 | 2.1081 | 0.0552 | 0.3363 | 0 |
| SPY | 0.6283 | 0.0246 | 0.1876 | 0.4364 | 0.1038 | 0.4632 | 0.0000 | nan | 0 |
| 60/40 | 0.2743 | 0.0150 | 0.1043 | 0.3147 | 0.0691 | 0.5498 | 0.0000 | nan | 0 |
| equal weight | 0.2389 | 0.0150 | 0.0938 | 0.4660 | 0.0845 | 0.6057 | 0.0130 | nan | 0 |

pass (vs SPY and the none twin): exceed yes, downside yes, sharpe no, beats_raw yes, all no

## 한계

- 생존편향(사용자 결정 A): 토스 저장소에 상장폐지 미국 주식이 거의 없어 인수·폐지된 대형주가 빠진다. 판정은 주식 포함(with_stocks) 버전 기준이고, ETF만(etf_only) 버전을 같은 설정으로 나란히 보고해 편향의 크기를 잰다.
- 지표만 싣는다(가격·비중 값 없음). PBO는 봉인 기간에서 계산하지 않는다.
