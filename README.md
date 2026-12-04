# auto-trading

한국·미국 주식 스윙 전략을 토스증권 Open API 시세로 연구·백테스트하는 Python 연구실입니다.
연구실과 앱은 실제 계좌에 주문을 넣거나 바꾸거나 취소할 수 없습니다. 계좌 API는 읽기(GET)로만 쓰며, 용도는
매매 수수료 조회와 보기 전용 화면의 잔고·체결(주문 내역) 확인입니다. 앱의 주문은 Mac 안의 모의 장부에만 적히는
모의 주문이고, 실전 주문 기능은 아직 없습니다.

```
uv sync
cp .env.example .env   # TOSS_CLIENT_ID / TOSS_CLIENT_SECRET 채우기 (TOSS_ACCOUNT_SEQ는 선택)
uv run lab --help      # sync → collect → screen → validate → verify --final → report
```

- 시세 데이터(`data/`)와 토스 API 명세 사본(`docs/toss/`)은 저장소에 포함하지 않습니다.
  토스 데이터는 본인 매매 목적으로만 쓸 수 있어, 각자 자신의 키로 수집해야 합니다.
  명세는 `https://openapi.tossinvest.com/openapi-docs/latest/openapi.json`에서 받을 수 있습니다.
- 국내 일봉은 2025-03-04부터 KRX 정규장 시세(pykrx)로 대체하고, 상장폐지 종목은 KIND 상장폐지 현황으로
  보충합니다. 자세한 내용은 `research/journal/`을 보세요.
- 전진 시험: `uv run lab forward-register --market kr` (한 번) → `uv run lab forward --market kr`. 매일 자동 갱신은 `scripts/daily_kr.sh` + `scripts/com.autotrade.daily-kr.plist`(`__ROOT__`를 저장소 경로로 바꿔 `~/Library/LaunchAgents/`에 두고 `launchctl bootstrap gui/$(id -u) <plist>`).
- 단타 연구실(1분봉): `uv run lab collect-minute --market kr|us`로 1분봉을 모읍니다. 이어받기가 되고, 일일
  작업이 `data/logs/.lock`을 쥐고 있으면 끝날 때까지 기다리며, 전체 유니버스는 며칠 걸립니다. 시장마다
  한 번에 하나만 돕니다(`data/{market}/1m/.collect.lock`). 빨리 받으려면 `--shard 1/3`, `--shard 2/3`,
  `--shard 3/3`을 동시에 띄우고(종목 이름으로 나눔, 토스 한도 초당 20회 안에서 3~4개), 다 끝나면 묶음 없이
  한 번 더 돌려 `.limited` 표시를 지웁니다. 수집이 끝난 뒤(모든 종목 `_complete`, `--limit`
  표시 `.limited` 없음, 수집 중 아님) `uv run lab screen --pocket daytrade --market kr|us` →
  `uv run lab validate --pocket daytrade --market kr|us`. 그 전에는 둘 다 거부합니다.
  단타 `verify --final`(분봉 Nautilus)은 아직 없습니다(계획 2b). 한계는 리포트의 한계 목록을 보세요.
  공시 단타 규칙군(공시 수집이 끝난 뒤): `lab screen --pocket daytrade --market kr|us --family events`.
- 공시 연구(스윙): `uv run lab collect-events --market kr|us`로 공시를 모읍니다(이어받기·잠금; 국내는 매일
  `scripts/daily_kr.sh`가 이어받되, 실패해도 가상 운용은 계속). `uv run lab events --market kr --unmatched N`은
  분류표에 안 걸린 공시 제목 빈도를 보여 줍니다. `uv run lab screen --family events`가 공시 규칙군 전체를 돌리고,
  `--family all`은 가격 규칙군만 돌립니다. `.env`에 `DART_API_KEY`(국내)·`SEC_USER_AGENT`(미국)가 필요합니다.
  공시 데이터를 포함한 `data/`는 저장소에 올리지 않습니다. 설계: `docs/superpowers/specs/2026-11-24-disclosure-lab-design.md`
- 수급 순위 모델(국내, 연구용): `uv run lab collect-flows`(투자자·공매도·프로그램 매매, 이어받기) →
  `uv run lab flows-select`(학습 기간에서 설정 4개 중 선택) → `uv run lab flows-validate`(검증 기간 판정, 한 번만).
  2024-09-05 뒤 자료는 읽지 않습니다. 계획: `docs/superpowers/plans/2026-12-05-flow-model.md`
- 설계: `docs/superpowers/specs/` · 선행 조사: `research/2026-11-19-prior-art.md`

## 앱: 계좌 보기(보기 전용)와 모의 투자

실제 계좌의 평가금액·보유 종목·오늘 체결을 Mac과 휴대폰(Tailscale)에서 봅니다(보기 전용). 모의 계좌에서는
주문과 손절·익절 보호 매도를 연습하고, `uv run lab app paper-report`로 통과 기준을 확인합니다. 실전 주문은 없습니다.
비밀번호 설정, 실행, 휴대폰 접속, 자동 실행, 모의 투자 방법: [앱 안내](docs/app.md)

## 자산배분 연구 재현 (Yahoo 데이터)

미국 ETF·대형주의 변동성 목표 자산배분 연구(설계: `docs/superpowers/specs/2026-11-29-vol-target-alloc-design.md`)는
토스 키 없이 Yahoo Finance 공개 데이터로 다시 돌려 볼 수 있습니다. `.env`, `data/`,
`config/synced.yaml`이 없어도 됩니다.

설치([uv](https://docs.astral.sh/uv/)가 있어야 합니다):

```
brew install libomp          # macOS만: LightGBM이 쓰는 OpenMP 라이브러리
uv sync --extra alloc        # yfinance 포함
```

실행:

```
uv run lab alloc forecast --market us --source yahoo
```

- **재현되는 것:** 학습 기간(2016-01-04~2022-07-13)의 전체 절차. 변동성 예측 6개 모형(hv, ewma, garch, har,
  lgbm, qlgbm) × 보정 4가지(none, rolling, time, regime) × 목표 2개 = 48개 설정의 예측 지표(coverage, 구간 폭)와
  배분 백테스트(목표 초과율, CVaR, 최대 낙폭, 샤프 등), SPY·60/40·동일비중 기준선 비교를 화면에 출력합니다.
  `--upper-tol`로 상한 허용치를 바꿔 볼 수 있습니다.
- **재현되지 않는 것:** 검증·봉인 판정과 전진 시험(`lab alloc validate`, `verify --final`, `forward`)은 Yahoo로
  돌릴 수 없습니다. 데이터가 달라 숫자도 본 연구의 결과와 같지 않습니다.
- **생존편향:** 개별 주식은 *지금의* 미국 대형주 30개를 고정한 목록(`config/alloc/us.yaml`의 `yahoo_stocks`)입니다.
  상장폐지되거나 작아진 종목은 처음부터 빠져 있으므로 주식을 포함한 결과(with_stocks)는 실제보다 좋게 나올 수
  있습니다. ETF만 쓴 결과(etf_only)를 함께 보세요.
- **가정:** 수수료는 편도 0.1%(`yahoo_commission_rate`), 가격은 분할만 반영한 종가에 배당을 더한 총수익입니다.
  받지 못한 종목은 건너뛰고 목록을 출력하며, ETF 10개나 BIL이 빠지면 중단합니다.
  기간 일부만 받은 종목은 `incomplete symbols`로 표시한 채 계산에 쓰므로, 목록이 나오면 다시 실행하거나
  아래 저장 폴더를 지우고 새로 받으세요.
- **저장 위치:** 받은 시세와 배당은 `~/.cache/autotrade-alloc/yahoo/`(환경변수 `AUTOTRADE_ALLOC_CACHE`로 변경)에만
  저장하고, 저장소의 `data/`·`research/`에는 아무것도 쓰지 않습니다. 다시 실행하면 저장한 파일을 씁니다.
- **실제 판정은 토스 데이터로 합니다.** 이 프로젝트의 기록과 판단은 토스증권 Open API 시세를 쓰며, 그 데이터는
  공개하지 않습니다. Yahoo 경로의 결과는 어떤 결정에도 쓰지 않습니다.

투자 권유가 아닙니다. 연구 결과는 과거 데이터 기반이며 미래 수익을 보장하지 않습니다.
