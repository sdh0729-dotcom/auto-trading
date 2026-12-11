"""Seven technical readings of a stock's daily bars, added up into 강세 / 중립 / 약세.

A REFERENCE ONLY, NOT A TRADING SIGNAL. Our own research found that this kind of score earned
nothing after costs, and that a higher score went with a lower later return (see the research
reports). It is shown on the stock screen with that warning and is connected to no order path:
nothing in the paper engine, the auto rules or the AI accounts imports this module.

Pure functions of the bars they are given. Every reading at a day uses that day and earlier
days only (rolling windows and exponential averages look backwards), so adding later bars never
changes an earlier reading (tested). Needs MIN_BARS daily bars; fewer is "데이터 부족"."""
from __future__ import annotations

import math

import pandas as pd

MIN_BARS = 60
BULL_AT, BEAR_AT = 2, -2
WARNING = ("연구 결과 이 신호는 비용을 빼면 수익을 내지 못했고 점수와 이후 수익이 반대로 "
           "움직였습니다(research 보고서 참조). 매수·매도 판단에 쓰지 마세요")
COLUMNS = ("close", "high", "low", "volume")


def indicator_series(df: pd.DataFrame) -> pd.DataFrame:
    """ma5, ma20, ma60, rsi, macd_hist, bb_pos, stoch_k, vol_ratio for every row of `df`
    (columns close, high, low, volume; oldest first). NaN where a window is not full."""
    close, high, low = df["close"].astype(float), df["high"].astype(float), df["low"].astype(float)
    volume = df["volume"].astype(float).fillna(0)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + gain / loss.where(loss != 0))
    rsi = rsi.where(loss != 0, 100.0).where(~((gain == 0) & (loss == 0)), 50.0)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    mid, std = close.rolling(20).mean(), close.rolling(20).std()
    lower, upper = mid - 2 * std, mid + 2 * std
    width = (upper - lower).where((upper - lower) > 0)
    bb_pos = ((close - lower) / width).fillna(0.5).where(mid.notna())
    span_low, span_high = low.rolling(14).min(), high.rolling(14).max()
    rng = (span_high - span_low).where((span_high - span_low) > 0)
    stoch = (100 * (close - span_low) / rng).fillna(50.0).where(span_low.notna())
    recent, before = volume.rolling(5).mean(), volume.shift(5).rolling(5).mean()
    ratio = (recent / before.where(before > 0)).fillna(1.0).where(before.notna())
    return pd.DataFrame({"ma5": close.rolling(5).mean(), "ma20": mid,
                         "ma60": close.rolling(60).mean(), "rsi": rsi, "macd_hist": hist,
                         "bb_pos": bb_pos, "stoch_k": stoch, "vol_ratio": ratio},
                        index=df.index)


def _fmt(n: float) -> str:
    return f"{round(n):,}"


def readings(v: dict) -> tuple[list[dict], int]:
    """(the seven readings, their sum) of one day's values `v`."""
    items: list[dict] = []
    score = 0

    def add(kind: str, label: str, detail: str) -> None:
        nonlocal score
        score += {"bull": 1, "bear": -1, "neu": 0}[kind]
        items.append({"kind": kind, "label": label, "detail": detail})

    if v["ma5"] > v["ma20"]:
        add("bull", "5일 평균이 20일 평균 위", f"MA5 {_fmt(v['ma5'])} > MA20 {_fmt(v['ma20'])}")
    else:
        add("bear", "5일 평균이 20일 평균 아래", f"MA5 {_fmt(v['ma5'])} ≤ MA20 {_fmt(v['ma20'])}")
    if v["ma20"] > v["ma60"]:
        add("bull", "20일 평균이 60일 평균 위", f"MA20 {_fmt(v['ma20'])} > MA60 {_fmt(v['ma60'])}")
    else:
        add("bear", "20일 평균이 60일 평균 아래",
            f"MA20 {_fmt(v['ma20'])} ≤ MA60 {_fmt(v['ma60'])}")
    rsi = v["rsi"]
    if rsi < 30:
        add("bull", f"RSI 과매도 ({rsi:.1f})", "30 아래")
    elif rsi > 70:
        add("bear", f"RSI 과매수 ({rsi:.1f})", "70 위")
    else:
        add("neu", f"RSI 중립 ({rsi:.1f})", "30~70 사이")
    if v["macd_hist"] > 0:
        add("bull", "MACD 히스토그램 양(+)", f"{v['macd_hist']:+.1f}")
    else:
        add("bear", "MACD 히스토그램 음(-)", f"{v['macd_hist']:+.1f}")
    pos = v["bb_pos"]
    if pos < 0.2:
        add("bull", f"볼린저 밴드 하단 근처 ({pos:.0%})", "밴드 아래쪽 20% 안")
    elif pos > 0.8:
        add("bear", f"볼린저 밴드 상단 근처 ({pos:.0%})", "밴드 위쪽 20% 안")
    else:
        add("neu", f"볼린저 밴드 중간 ({pos:.0%})", "밴드 안쪽")
    k = v["stoch_k"]
    if k < 20:
        add("bull", f"스토캐스틱 과매도 ({k:.1f})", "20 아래")
    elif k > 80:
        add("bear", f"스토캐스틱 과매수 ({k:.1f})", "80 위")
    else:
        add("neu", f"스토캐스틱 중립 ({k:.1f})", "20~80 사이")
    ratio = v["vol_ratio"]
    if ratio >= 1.3:
        add("bull", f"거래량 증가 (×{ratio:.1f})", "최근 5일이 그 전 5일보다 많음")
    elif ratio <= 0.7:
        add("bear", f"거래량 감소 (×{ratio:.1f})", "최근 5일이 그 전 5일보다 적음")
    else:
        add("neu", f"거래량 비슷 (×{ratio:.1f})", "큰 변화 없음")
    return items, score


def verdict(score: int) -> str:
    return "강세" if score >= BULL_AT else "약세" if score <= BEAR_AT else "중립"


def compute(df: pd.DataFrame | None) -> dict | None:
    """The reading at the last bar of `df`: {"status": "ok", score, verdict, items, date} or
    {"status": "insufficient", "have"} when there are fewer than MIN_BARS usable bars or a
    value cannot be worked out. None when there are no bars at all (nothing to say)."""
    if df is None or len(df) == 0:
        return None
    if any(c not in df.columns for c in COLUMNS):
        return None
    bars = df[list(COLUMNS)].astype(float)
    bars = bars[(bars[["close", "high", "low"]] > 0).all(axis=1)]
    if len(bars) < MIN_BARS:
        return {"status": "insufficient", "have": len(bars)}
    last = indicator_series(bars).iloc[-1].to_dict()
    if any(not math.isfinite(x) for x in last.values()):
        return {"status": "insufficient", "have": len(bars)}
    items, score = readings(last)
    return {"status": "ok", "score": score, "verdict": verdict(score), "items": items,
            "date": bars.index[-1], "bars": len(bars)}
