import numpy as np
import pandas as pd
import pytest

from autotrade.rules.daytrade.disclosure import DiscOpen
from autotrade.rules.daytrade.orb import Orb, OrbStocksInPlay, orb_candidates
from autotrade.rules.registry import DAYTRADE_FAMILIES
from autotrade.types import Panel
from tests.fixtures import make_panel

TZ = "America/New_York"


def _regular_days(n, start="2024-01-02"):
    """The first `n` days from `start` that are regular sessions on BOTH exchanges (KR
    09:00-15:30, US 09:30-16:00): synthetic bars use the usual clock hours, and holidays /
    late opens / half-days would drop or move them (data/sessions.py)."""
    from autotrade.data.sessions import sessions
    end = pd.Timestamp(start) + pd.Timedelta(days=3 * n + 30)
    kr, us = sessions("kr", start, end), sessions("us", start, end)

    def hours(t):
        return t.dt.strftime("%H:%M")
    kr = kr.index[(hours(kr["open"]) == "09:00") & (hours(kr["close"]) == "15:30")]
    us = us.index[(hours(us["open"]) == "09:30") & (hours(us["close"]) == "16:00")]
    return pd.DatetimeIndex(kr.intersection(us)[:n])


DAYS = _regular_days(30)


def day_bars(day, base=100.0, first_up=True, v5=1000.0, breakout_at="09:50", n=60):
    """US session minutes 09:31.. (END-stamped); OR(5) high = base+1, low = base-1."""
    ends = pd.date_range(f"{day:%Y-%m-%d} 09:31", periods=n, freq="min", tz=TZ)
    o = np.full(n, base)
    c = np.full(n, base)
    h = np.full(n, base + 0.5)
    lo = np.full(n, base - 0.5)
    v = np.full(n, v5 / 5)
    if first_up:
        c[:5] = base + 0.2
    else:
        c[:5] = base - 0.2
    h[2], lo[3] = base + 1.0, base - 1.0
    ts = pd.Timestamp(f"{day:%Y-%m-%d} {breakout_at}", tz=TZ)
    h[list(ends).index(ts)] = base + 3.0
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": v},
                        index=pd.DatetimeIndex(ends, name="ts"))


def daily_panel(symbols, **kw):
    p = make_panel(120, symbols, seed=2, start="2023-11-01")
    for s in symbols:
        p.close[s] = 50.0
        p.open[s] = 50.0
        p.high[s] = 52.0
        p.low[s] = 48.0
        p.volume[s] = 2_000_000.0
    return p


def test_orb_entry_only_after_the_range_ends():
    d = DAYS[10]
    bars = day_bars(d, breakout_at="09:50")
    # a spike INSIDE the range (09:33 bar, high base+1) must never be the signal
    cands = Orb({"or_minutes": 15, "stop": "or_low", "target_r": np.nan}).candidates(
        "X", bars, pd.DatetimeIndex([d]), daily_panel(["X"]))
    assert len(cands) == 1
    assert cands.iloc[0]["signal_ts"] == pd.Timestamp(f"{d:%Y-%m-%d} 09:50", tz=TZ)
    assert cands.iloc[0]["signal_ts"] > pd.Timestamp(f"{d:%Y-%m-%d} 09:45", tz=TZ)
    # the 5 minute range ends 09:35; a breakout bar at 09:36 is accepted, at 09:35 is not
    c5 = Orb({"or_minutes": 5, "stop": "or_low", "target_r": 2.0}).candidates(
        "X", day_bars(d, breakout_at="09:36"), pd.DatetimeIndex([d]), daily_panel(["X"]))
    assert c5.iloc[0]["signal_ts"] == pd.Timestamp(f"{d:%Y-%m-%d} 09:36", tz=TZ)
    assert c5.iloc[0]["stop_pct"] == pytest.approx(2.0 / 101.0)
    assert c5.iloc[0]["target_pct"] == pytest.approx(2 * 2.0 / 101.0)


def _sip_env():
    syms = [f"S{i:02d}" for i in range(25)]
    panel = daily_panel(syms)
    feats = []
    for i, s in enumerate(syms):
        frames = []
        for d in DAYS:
            frames.append(day_bars(d, v5=1000.0 * (1 + (i * 0.1 if d == DAYS[-1] else 0))))
        f = OrbStocksInPlay({"stop_atr": 0.5, "or_minutes": 5}).day_features(
            s, pd.concat(frames))
        feats.append(f.assign(symbol=s).set_index("symbol", append=True))
    stacked = pd.concat(feats)
    stacked.index = stacked.index.set_names(["day", "symbol"])
    elig = pd.DataFrame(True, index=panel.close.index, columns=syms)
    return panel, stacked, elig, syms


def test_orb_sip_picks_top_relative_volume():
    panel, stacked, elig, syms = _sip_env()
    # panel index must contain the feature days
    panel = make_panel(120, syms, seed=2, start="2023-11-01")
    for s in syms:
        panel.close[s], panel.open[s] = 50.0, 50.0
        panel.high[s], panel.low[s], panel.volume[s] = 52.0, 48.0, 2_000_000.0
    elig = pd.DataFrame(True, index=panel.close.index, columns=syms)
    sel = OrbStocksInPlay({"stop_atr": 0.5, "or_minutes": 5}).select(stacked, panel, elig)
    last = [s for d, s in sel if d == DAYS[-1]]
    assert len(last) == 20
    assert set(last) == set(syms[5:])          # rel volume rises with i; S05..S24 are top 20
    per_day = pd.Series(1, index=sel).groupby(level="day").sum()
    assert per_day.max() == 20                 # never more than 20 per day
    assert DAYS[5] not in set(d for d, _ in sel)   # first 14 days have no 14-day mean yet


def test_orb_paper_stop_is_ten_percent_atr():
    d = DAYS[20]
    panel = daily_panel(["X"])
    a = ((panel.high - panel.low).rolling(14).mean().shift(1))["X"]
    atr_d = float(a.loc[d])
    assert atr_d == pytest.approx(4.0)
    cands = OrbStocksInPlay({"stop_atr": 0.10, "or_minutes": 5}).candidates(
        "X", day_bars(d), pd.DatetimeIndex([d]), panel)
    assert cands.iloc[0]["stop_pct"] == pytest.approx(0.10 * atr_d / 101.0)
    # a down first bar gives no trade
    none = OrbStocksInPlay({"stop_atr": 0.10, "or_minutes": 5}).candidates(
        "X", day_bars(d, first_up=False), pd.DatetimeIndex([d]), panel)
    assert none.empty


def test_orb_signal_uses_completed_bars_only():
    d = DAYS[12]
    panel = daily_panel(["X"])
    bars = day_bars(d, breakout_at="09:50")
    cut = pd.Timestamp(f"{d:%Y-%m-%d} 09:50", tz=TZ)
    changed = bars.copy()
    changed.loc[changed.index > cut, ["open", "high", "low", "close"]] = 500.0
    for rule in (Orb({"or_minutes": 5, "stop": 0.5, "target_r": 2.0}),
                 OrbStocksInPlay({"stop_atr": 0.5, "or_minutes": 5})):
        a = rule.candidates("X", bars, pd.DatetimeIndex([d]), panel)
        b = rule.candidates("X", changed, pd.DatetimeIndex([d]), panel)
        pd.testing.assert_frame_equal(a, b)
    # the feature frame of earlier days is unchanged by later bars as well
    f = OrbStocksInPlay({"stop_atr": 0.5, "or_minutes": 5})
    full = pd.concat([day_bars(x) for x in DAYS])
    part = pd.concat([day_bars(x) for x in DAYS[:20]])
    pd.testing.assert_frame_equal(f.day_features("X", full).iloc[:20],
                                  f.day_features("X", part))


def test_families_registered_with_documented_grids():
    assert DAYTRADE_FAMILIES["orb_sip"] is OrbStocksInPlay and DAYTRADE_FAMILIES["orb"] is Orb
    assert len(Orb.grid()) == 18 and len(OrbStocksInPlay.grid()) == 4
    assert len({Orb(p).rule_id for p in Orb.grid()}) == 18


def test_atr_floors_come_from_market_config():
    from autotrade.config import load_market_raw
    assert load_market_raw("us").orb_min_atr == 0.50 and load_market_raw("us").orb_min_atr_pct is None
    assert load_market_raw("kr").orb_min_atr_pct == 0.01 and load_market_raw("kr").orb_min_atr is None


def test_orb_sip_select_applies_the_us_atr_floor_and_trusts_eligible():
    panel, stacked, elig, syms = _sip_env()
    panel = make_panel(120, syms, seed=2, start="2023-11-01")
    for s in syms:
        panel.close[s], panel.open[s] = 50.0, 50.0
        panel.high[s], panel.low[s], panel.volume[s] = 52.0, 48.0, 2_000_000.0
    panel.high["S24"], panel.low["S24"] = 50.1, 49.9          # ATR 0.2 < $0.50
    elig = pd.DataFrame(True, index=panel.close.index, columns=syms)
    elig["S23"] = False                                       # universe says no
    sel = OrbStocksInPlay({"stop_atr": 0.5, "or_minutes": 5}).select(stacked, panel, elig)
    last = {s for d, s in sel if d == DAYS[-1]}
    assert "S24" not in last and "S23" not in last and "S22" in last


# ---- momentum families (Task 7) ----
KR_TZ = "Asia/Seoul"


def _mom_bars(day, tz, start, n, closes):
    ends = pd.date_range(f"{day:%Y-%m-%d} {start}", periods=n, freq="min", tz=tz)
    c = np.asarray(closes(ends), dtype=float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1000.0},
                        index=pd.DatetimeIndex(ends, name="ts"))


def _mom_panel(symbols, prev=100.0, products=None):
    p = make_panel(120, symbols, seed=3, start="2023-11-01", products=products)
    for s in symbols:
        p.close[s] = prev
    return p


def test_intraday_mom_signal_bar_and_exit_kr():
    from autotrade.rules.daytrade.momentum import IntradayMomentum
    d = DAYS[20]
    # prev close 100; closes 101 through the bar ending 09:30, 100 afterwards
    bars = _mom_bars(d, KR_TZ, "09:01", 380,
                     lambda e: np.where(e <= pd.Timestamp(f"{d:%Y-%m-%d} 09:30", tz=KR_TZ), 101.0, 100.0))
    panel = _mom_panel(["069500"], products={"069500": "etf"})
    days = pd.DatetimeIndex([pd.Timestamp(d)])
    c = IntradayMomentum({"threshold": 0.005}).candidates("069500", bars, days, panel)
    assert len(c) == 1
    assert c.iloc[0]["signal_ts"] == pd.Timestamp(f"{d:%Y-%m-%d} 14:50", tz=KR_TZ)
    assert c.iloc[0]["exit_ts"] == pd.Timestamp(f"{d:%Y-%m-%d} 15:20", tz=KR_TZ)
    assert c.iloc[0]["stop_pct"] == 0.02 and c.iloc[0]["confidence"] == pytest.approx(1.0)
    assert IntradayMomentum({"threshold": 0.02}).candidates("069500", bars, days, panel).empty
    # missing 14:50 bar -> last bar at or before it, never a later one
    gap = bars.drop(bars.index[(bars.index > pd.Timestamp(f"{d:%Y-%m-%d} 14:45", tz=KR_TZ))
                               & (bars.index <= pd.Timestamp(f"{d:%Y-%m-%d} 14:50", tz=KR_TZ))])
    g = IntradayMomentum({"threshold": 0.0}).candidates("069500", gap, days, panel)
    assert g.iloc[0]["signal_ts"] == pd.Timestamp(f"{d:%Y-%m-%d} 14:45", tz=KR_TZ)
    # US: signal 15:30, exit at session end
    ub = _mom_bars(d, TZ, "09:31", 390,
                   lambda e: np.where(e <= pd.Timestamp(f"{d:%Y-%m-%d} 10:00", tz=TZ), 101.0, 100.0))
    u = IntradayMomentum({"threshold": 0.0}).candidates(
        "SPY", ub, days, _mom_panel(["SPY"], products={"SPY": "etf"}))
    assert u.iloc[0]["signal_ts"] == pd.Timestamp(f"{d:%Y-%m-%d} 15:30", tz=TZ)
    assert pd.isna(u.iloc[0]["exit_ts"])


def test_close_mom_reversal_goes_long_after_a_down_day():
    from autotrade.rules.daytrade.momentum import CloseMomentum
    d = DAYS[20]
    days = pd.DatetimeIndex([pd.Timestamp(d)])
    panel = _mom_panel(["SPY"], products={"SPY": "etf"})
    down = _mom_bars(d, TZ, "09:31", 390, lambda e: np.full(len(e), 99.0))
    up = _mom_bars(d, TZ, "09:31", 390, lambda e: np.full(len(e), 101.0))
    rev = CloseMomentum({"direction": "reversal", "min_move": 0.0})
    mom = CloseMomentum({"direction": "momentum", "min_move": 0.0})
    assert len(rev.candidates("SPY", down, days, panel)) == 1
    assert rev.candidates("SPY", up, days, panel).empty
    assert len(mom.candidates("SPY", up, days, panel)) == 1
    assert mom.candidates("SPY", down, days, panel).empty
    # min_move 0.005 filters a 0.1% move
    flat = _mom_bars(d, TZ, "09:31", 390, lambda e: np.full(len(e), 99.9))
    assert CloseMomentum({"direction": "reversal", "min_move": 0.005}).candidates(
        "SPY", flat, days, panel).empty
    assert len(CloseMomentum.grid()) == 4


def test_momentum_families_trade_index_etfs_only():
    from autotrade.rules.daytrade.momentum import CloseMomentum, IntradayMomentum
    syms = ["SPY", "QQQ", "XLK", "AAPL"]
    panel = _mom_panel(syms, products={"SPY": "etf", "QQQ": "etf", "XLK": "etf"})
    elig = pd.DataFrame(True, index=panel.close.index, columns=syms)
    elig["QQQ"] = False                                  # universe says no
    feats = pd.DataFrame({"market": "us"},
                         index=pd.MultiIndex.from_product([[DAYS[20]], syms], names=["day", "symbol"]))
    cm = {s for _, s in CloseMomentum({"direction": "momentum", "min_move": 0.0}).select(feats, panel, elig)}
    im = {s for _, s in IntradayMomentum({"threshold": 0.0}).select(feats, panel, elig)}
    assert cm == {"SPY"}
    assert im == {"SPY", "XLK"}
    assert DAYTRADE_FAMILIES["intraday_mom"] is IntradayMomentum
    assert DAYTRADE_FAMILIES["close_mom"] is CloseMomentum and len(IntradayMomentum.grid()) == 3


# ---- gap and KR opening-overreaction families (Task 8) ----

def _ohlc_bars(day, tz, start, rows):
    """rows: (open, high, low, close, volume) per minute from `start` (END-stamped)."""
    ends = pd.date_range(f"{day:%Y-%m-%d} {start}", periods=len(rows), freq="min", tz=tz)
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], index=ends)
    df.index.name = "ts"
    return df


def _gap_day(day, open_px, closes_after, low=None, n=40):
    """US day: first bar opens at open_px; bars close at `closes_after(i)`."""
    rows = []
    for i in range(n):
        c = closes_after(i)
        rows.append((open_px if i == 0 else c, max(c, open_px), c if low is None else low(i), c, 100.0))
    return _ohlc_bars(day, TZ, "09:31", rows)


def test_gap_go_needs_confirmation():
    from autotrade.rules.daytrade.gap import GapGo
    d = DAYS[20]
    days = pd.DatetimeIndex([d])
    panel = _mom_panel(["X"], prev=100.0)
    # +5% gap; confirm bar (09:35) closes above the open -> signal at 09:35
    up = _gap_day(d, 105.0, lambda i: 106.0, low=lambda i: 104.0 if i == 2 else 105.5)
    c = GapGo({"gap": 0.04, "confirm": 5}).candidates("X", up, days, panel)
    assert len(c) == 1
    assert c.iloc[0]["signal_ts"] == pd.Timestamp(f"{d:%Y-%m-%d} 09:35", tz=TZ)
    assert c.iloc[0]["stop_pct"] == pytest.approx((106.0 - 104.0) / 106.0)
    assert pd.isna(c.iloc[0]["exit_ts"]) and pd.isna(c.iloc[0]["target_pct"])
    assert c.iloc[0]["confidence"] == pytest.approx(min(1.0, 0.05 / 0.08))
    # confirmation bar closes below the open -> no trade
    down = _gap_day(d, 105.0, lambda i: 104.0)
    assert GapGo({"gap": 0.04, "confirm": 5}).candidates("X", down, days, panel).empty
    # gap smaller than the threshold -> no trade
    assert GapGo({"gap": 0.04, "confirm": 5}).candidates(
        "X", _gap_day(d, 102.0, lambda i: 103.0), days, panel).empty
    # a bar after the confirm window must not be used: close above open only from 09:36
    late = _gap_day(d, 105.0, lambda i: 106.0 if i >= 5 else 104.0)
    assert GapGo({"gap": 0.04, "confirm": 5}).candidates("X", late, days, panel).empty
    # day-0 prev close uses strictly earlier rows (panel includes d: d's own close is 999)
    p2 = _mom_panel(["X"], prev=100.0)
    p2.close.loc[d, "X"] = 999.0
    assert len(GapGo({"gap": 0.04, "confirm": 5}).candidates("X", up, days, p2)) == 1


def test_gap_fade_target_is_half_gap():
    from autotrade.rules.daytrade.gap import GapFade
    d = DAYS[20]
    days = pd.DatetimeIndex([d])
    panel = _mom_panel(["X"], prev=100.0)
    # -5% gap: opens 95; first bar low 94; signal bar (09:35) closes 95 > 94
    rows = [(95.0, 95.5, 94.0, 95.0, 100.0)] + [(95.0, 95.5, 94.5, 95.0, 100.0)] * 39
    bars = _ohlc_bars(d, TZ, "09:31", rows)
    c = GapFade({"gap": 0.04, "confirm": 5, "stop_pct": 0.02}).candidates("X", bars, days, panel)
    assert len(c) == 1
    assert c.iloc[0]["signal_ts"] == pd.Timestamp(f"{d:%Y-%m-%d} 09:35", tz=TZ)
    assert c.iloc[0]["target_pct"] == pytest.approx(0.05 / 2)
    assert c.iloc[0]["stop_pct"] == 0.02 and pd.isna(c.iloc[0]["exit_ts"])
    assert c.iloc[0]["confidence"] == pytest.approx(min(1.0, 0.05 / 0.08))
    # signal close at/below the first bar's low -> no trade
    rows2 = [(95.0, 95.5, 94.0, 95.0, 100.0)] + [(94.0, 94.0, 93.0, 93.5, 100.0)] * 39
    assert GapFade({"gap": 0.04, "confirm": 5, "stop_pct": 0.02}).candidates(
        "X", _ohlc_bars(d, TZ, "09:31", rows2), days, panel).empty
    # a gap UP is not faded
    assert GapFade({"gap": 0.04, "confirm": 5, "stop_pct": 0.02}).candidates(
        "X", _gap_day(d, 105.0, lambda i: 106.0), days, panel).empty


def _rev_bars(day, tz, first30_close, vol30):
    """KR day: 09:01.. 120 bars; the bar ending 09:30 closes at first30_close."""
    ends = pd.date_range(f"{day:%Y-%m-%d} 09:01", periods=120, freq="min", tz=tz)
    c = np.where(ends <= pd.Timestamp(f"{day:%Y-%m-%d} 09:30", tz=tz), first30_close, 90.0)
    v = np.where(ends <= pd.Timestamp(f"{day:%Y-%m-%d} 09:30", tz=tz), vol30 / 30, 10.0)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": v},
                        index=pd.DatetimeIndex(ends, name="ts"))


def test_kr_open_rev_skips_us():
    from autotrade.rules.daytrade.gap import OpenReversal
    rule = OpenReversal({"drop": 0.03, "hold": 60, "stop_pct": 0.02})
    days_idx = DAYS[:16]
    kr = pd.concat([_rev_bars(x, KR_TZ, 100.0, 3000.0) for x in days_idx[:15]]
                   + [_rev_bars(days_idx[15], KR_TZ, 95.0, 9000.0)])
    panel = _mom_panel(["005930"], prev=100.0)
    feats = rule.day_features("005930", kr)
    # 14 prior days exist only for the 16th day (days 1..14 -> day 15 is the first with 14 priors)
    assert feats["avg14"].iloc[:14].isna().all() and feats["avg14"].iloc[14] == pytest.approx(3000.0)
    stacked = pd.concat({"005930": feats}, names=["symbol"]).swaplevel().sort_index()
    elig = pd.DataFrame(True, index=panel.close.index, columns=panel.close.columns)
    sel = rule.select(stacked, panel, elig)
    assert list(sel) == [(days_idx[15], "005930")]  # only the day with >= 2x the average
    last = days_idx[15]
    c = rule.candidates("005930", kr, pd.DatetimeIndex([last]), panel)
    assert len(c) == 1
    assert c.iloc[0]["signal_ts"] == pd.Timestamp(f"{last:%Y-%m-%d} 09:30", tz=KR_TZ)
    assert c.iloc[0]["exit_ts"] == pd.Timestamp(f"{last:%Y-%m-%d} 10:30", tz=KR_TZ)
    assert c.iloc[0]["stop_pct"] == 0.02 and c.iloc[0]["confidence"] == pytest.approx(0.5)
    # drop not deep enough -> no candidate
    assert OpenReversal({"drop": 0.05, "hold": 60, "stop_pct": 0.02}).candidates(
        "005930", kr, pd.DatetimeIndex([last]), _mom_panel(["005930"], prev=97.0)).empty
    # US bars: nothing selected, nothing generated
    us = pd.concat([_rev_bars(x, TZ, 95.0, 9000.0) for x in days_idx])
    assert rule.day_features("SPY", us).empty or (rule.day_features("SPY", us)["market"] == "us").all()
    ufeat = pd.concat({"SPY": rule.day_features("SPY", us)}, names=["symbol"]).swaplevel().sort_index()
    uelig = pd.DataFrame(True, index=panel.close.index, columns=["SPY"])
    assert len(rule.select(ufeat, panel, uelig)) == 0
    assert rule.candidates("SPY", us, pd.DatetimeIndex(days_idx), _mom_panel(["SPY"])).empty


def test_gap_families_registered_with_documented_grids():
    from autotrade.rules.daytrade.gap import GapFade, GapGo, OpenReversal
    assert DAYTRADE_FAMILIES["gap_go"] is GapGo and DAYTRADE_FAMILIES["gap_fade"] is GapFade
    assert DAYTRADE_FAMILIES["kr_open_rev"] is OpenReversal
    assert len(GapGo.grid()) == 4 and len(GapFade.grid()) == 8 and len(OpenReversal.grid()) == 8


# ---- per-day sessions: late opens, exam days, half-days (data/sessions.py) ----

def _special_panel(symbols, day, prev=100.0, products=None):
    p = make_panel(60, symbols, seed=3, start=f"{pd.Timestamp(day) - pd.Timedelta(days=50):%Y-%m-%d}",
                   products=products)
    assert pd.Timestamp(day) in p.close.index
    for s in symbols:
        p.close[s] = prev
    return p


def test_close_mom_us_half_day_signals_before_the_1300_close():
    from autotrade.data.minute_store import regular_session
    from autotrade.config import load_market_raw
    from autotrade.rules.daytrade.momentum import CloseMomentum, IntradayMomentum
    d = pd.Timestamp("2024-11-29")                  # NYSE closes 13:00; Toss has bars to 20:00
    days = pd.DatetimeIndex([d])
    panel = _special_panel(["SPY"], d, products={"SPY": "etf"})
    raw = _mom_bars(d, TZ, "04:01", 959, lambda e: np.full(len(e), 101.0))    # 04:01..19:59
    mom = CloseMomentum({"direction": "momentum", "min_move": 0.0})
    for bars in (raw, regular_session(raw, load_market_raw("us"))):
        c = mom.candidates("SPY", bars, days, panel)
        assert c.iloc[0]["signal_ts"] == pd.Timestamp("2024-11-29 12:30", tz=TZ)   # close - 30
        assert pd.isna(c.iloc[0]["exit_ts"])
        i = IntradayMomentum({"threshold": 0.0}).candidates("SPY", bars, days, panel)
        assert i.iloc[0]["signal_ts"] == pd.Timestamp("2024-11-29 12:30", tz=TZ)
    # no post-market bar is ever a signal: a post-market-only rally is not seen
    post = _mom_bars(d, TZ, "04:01", 959,
                     lambda e: np.where(e > pd.Timestamp("2024-11-29 13:00", tz=TZ), 101.0, 99.0))
    assert mom.candidates("SPY", post, days, panel).empty


def test_intraday_mom_kr_exam_day_times_follow_the_late_session():
    from autotrade.rules.daytrade.momentum import IntradayMomentum
    d = pd.Timestamp("2024-11-14")                  # CSAT: 10:00-16:30, auction from 16:20
    days = pd.DatetimeIndex([d])
    panel = _special_panel(["069500"], d, products={"069500": "etf"})
    # 101 through the bar ending 10:30 (open + 30), 99 afterwards; 09:01-09:59 padded at 90
    bars = _mom_bars(d, KR_TZ, "09:01", 450,
                     lambda e: np.where(e <= pd.Timestamp("2024-11-14 10:00", tz=KR_TZ), 90.0,
                                        np.where(e <= pd.Timestamp("2024-11-14 10:30", tz=KR_TZ),
                                                 101.0, 99.0)))
    c = IntradayMomentum({"threshold": 0.005}).candidates("069500", bars, days, panel)
    assert len(c) == 1
    assert c.iloc[0]["signal_ts"] == pd.Timestamp("2024-11-14 15:50", tz=KR_TZ)
    assert c.iloc[0]["exit_ts"] == pd.Timestamp("2024-11-14 16:20", tz=KR_TZ)


def test_orb_and_gap_windows_start_at_the_kr_new_year_open():
    from autotrade.rules.daytrade.gap import GapGo
    d = pd.Timestamp("2025-01-02")                  # KRX opens 10:00
    days = pd.DatetimeIndex([d])
    panel = _special_panel(["005930"], d)
    rows = [(105.0, 106.0, 104.0, 105.5, 100.0)] * 5 + [(105.5, 108.0, 105.5, 107.0, 100.0)] \
        + [(107.0, 107.0, 107.0, 107.0, 100.0)] * 60
    bars = _ohlc_bars(d, KR_TZ, "10:01", rows)
    c = Orb({"or_minutes": 5, "stop": "or_low", "target_r": np.nan}).candidates(
        "005930", bars, days, panel)
    assert len(c) == 1 and c.iloc[0]["signal_ts"] == pd.Timestamp("2025-01-02 10:06", tz=KR_TZ)
    g = GapGo({"gap": 0.04, "confirm": 5}).candidates("005930", bars, days, panel)
    assert len(g) == 1 and g.iloc[0]["signal_ts"] == pd.Timestamp("2025-01-02 10:05", tz=KR_TZ)


# ---- first-minutes volume features: late opens, incomplete windows, zero averages ----

def _kr_session_bars(start, end, vol=lambda d: 60.0, drop=lambda d, ends: ends[:0]):
    """KR bars for every KRX session in [start, end], from each day's ACTUAL open to its
    close, volume `vol(day)` per minute; `drop(day, ends)` removes bars (data holes)."""
    from autotrade.data.sessions import sessions
    frames = []
    for d, s in sessions("kr", start, end).iterrows():
        ends = pd.date_range(s["open"] + pd.Timedelta(minutes=1), s["close"], freq="min")
        ends = ends.difference(drop(d, ends))
        frames.append(pd.DataFrame({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.2,
                                    "volume": vol(d)}, index=pd.DatetimeIndex(ends, name="ts")))
    return pd.concat(frames)


def test_orb_sip_late_open_day_keeps_the_14_day_mean():
    d = pd.Timestamp("2025-01-02")                  # KRX opens 10:00
    bars = _kr_session_bars("2024-11-01", "2025-02-28")
    f = OrbStocksInPlay({"stop_atr": 0.5, "or_minutes": 5}).day_features("005930", bars)
    assert f.loc[d, "v5"] == pytest.approx(300.0) and bool(f.loc[d, "up5"])
    assert f["mean_v5"].iloc[14:].notna().all()     # no 14-day blank after the late open
    assert f["mean_v5"].iloc[:14].isna().all()


def test_orb_sip_incomplete_range_is_nan_and_skipped_by_the_mean():
    hole = pd.Timestamp("2024-12-02")               # first 3 bars missing (data hole):
    vol = lambda d: 120.0 if d < hole else 60.0     # noqa: E731   only open+4, open+5 exist
    bars = _kr_session_bars("2024-11-01", "2025-01-31", vol=vol,
                            drop=lambda d, e: e[e <= e[0] + pd.Timedelta(minutes=2)]
                            if d == hole else e[:0])
    f = OrbStocksInPlay({"stop_atr": 0.5, "or_minutes": 5}).day_features("005930", bars)
    assert np.isnan(f.loc[hole, "v5"]) and np.isnan(f.loc[hole, "rel_vol"])  # not a partial sum
    after = f.index[f.index > hole]
    assert f.loc[after, "mean_v5"].notna().all()    # the hole does not blank 14 days
    # day after the hole: mean of the 14 prior VALID days (all before the hole) = 5 x 120
    assert f.loc[after[0], "mean_v5"] == pytest.approx(600.0)
    valid = f["v5"].dropna()
    d = after[20]
    prior = valid[valid.index < d].iloc[-14:]       # excludes day d itself
    assert f.loc[d, "mean_v5"] == pytest.approx(prior.mean())


def test_orb_sip_zero_mean_volume_never_passes():
    first = pd.Timestamp("2024-12-02")
    bars = _kr_session_bars("2024-11-01", "2024-12-31",
                            vol=lambda d: 0.0 if d < first else 50.0)
    f = OrbStocksInPlay({"stop_atr": 0.5, "or_minutes": 5}).day_features("005930", bars)
    assert np.isnan(f.loc[first, "mean_v5"]) and np.isnan(f.loc[first, "rel_vol"])
    assert not (f["rel_vol"] == np.inf).any()


def test_kr_open_rev_late_open_and_incomplete_windows():
    from autotrade.rules.daytrade.gap import OpenReversal
    rule = OpenReversal({"drop": 0.03, "hold": 60, "stop_pct": 0.02})
    hole = pd.Timestamp("2024-12-02")               # bar ending open + 30 missing
    bars = _kr_session_bars("2024-11-01", "2025-02-28",
                            drop=lambda d, e: e[(e > e[0] + pd.Timedelta(minutes=20))
                                                & (e <= e[0] + pd.Timedelta(minutes=29))]
                            if d == hole else e[:0])
    f = rule.day_features("005930", bars)
    assert np.isnan(f.loc[hole, "vol30"])
    assert f.loc[pd.Timestamp("2025-01-02"), "vol30"] == pytest.approx(30 * 60.0)  # 10:01-10:30
    assert np.isnan(f.loc[hole, "avg14"])           # no average on a day without vol30
    assert f["avg14"].iloc[14:].drop(hole).notna().all()   # neither blanks the next 14 days
    assert f.loc[f.index > hole, "avg14"].eq(30 * 60.0).all()


def test_kr_open_rev_zero_average_never_passes_the_volume_filter():
    from autotrade.rules.daytrade.gap import OpenReversal
    rule = OpenReversal({"drop": 0.03, "hold": 60, "stop_pct": 0.02})
    first = pd.Timestamp("2024-12-02")
    bars = _kr_session_bars("2024-11-01", "2024-12-31",
                            vol=lambda d: 0.0 if d < first else 50.0)
    f = rule.day_features("005930", bars)
    assert np.isnan(f.loc[first, "avg14"])
    stacked = pd.concat({"005930": f}, names=["symbol"]).swaplevel().sort_index()
    panel = _special_panel(["005930"], first)
    elig = pd.DataFrame(True, index=panel.close.index, columns=["005930"])
    assert first not in {d for d, _ in rule.select(stacked, panel, elig)}


def test_orb_refactor_keeps_candidates():
    d = DAYS[10]
    bars = day_bars(d)
    days, daily = pd.DatetimeIndex([d]), daily_panel(["X"])
    for p in ({"or_minutes": 5, "stop": "or_low", "target_r": np.nan},
              {"or_minutes": 15, "stop": 0.5, "target_r": 2.0},
              {"or_minutes": 30, "stop": 1.0, "target_r": np.nan}):
        pd.testing.assert_frame_equal(
            Orb(p).candidates("X", bars, days, daily),
            orb_candidates("X", bars, days, daily, p["or_minutes"], p["stop"], p["target_r"]))


def test_disc_open_grid():
    grid = DiscOpen.grid()
    assert len(grid) == 12
    ids = {DiscOpen(g).rule_id for g in grid}
    assert len(ids) == 12
    assert not ids & {Orb(g).rule_id for g in Orb.grid()}


def _disc_panel(symbols, events):
    from dataclasses import replace
    from autotrade.disclosure import events as E
    p = make_panel(len(DAYS), symbols, seed=2, start="2023-11-01")
    for s in symbols:
        p.close[s] = 50.0
        p.open[s] = 50.0
        p.high[s] = 52.0
        p.low[s] = 48.0
        p.volume[s] = 2_000_000.0
    for f in ("open", "high", "low", "close", "volume"):
        getattr(p, f).index = DAYS
    recs = [{"symbol": s, "signal_date": DAYS[r], "event": "e", "direction": 1, "size": np.nan,
             "size_ok": True, "bundle_a": True, "bundle_b": False, "positive": True,
             "filing_id": f"x{n}", "accepted_at": pd.NaT}
            for n, (s, r) in enumerate(events)]
    ev = pd.DataFrame(recs, columns=E.EVENT_COLUMNS)
    ev["accepted_at"] = pd.to_datetime(ev["accepted_at"], utc=True)
    return replace(p, events=ev)


def test_disc_open_selects_only_the_day_after_the_event():
    daily = _disc_panel(["A", "B"], [("A", 3), ("B", 3)])
    rule = DiscOpen({"bundle": "positive", "or_minutes": 5, "stop": 0.5})
    elig = pd.DataFrame(True, index=DAYS, columns=["A", "B"])
    assert list(rule.select(pd.DataFrame(), daily, elig)) == [(DAYS[4], "A"), (DAYS[4], "B")]
    elig.loc[DAYS[4], "B"] = False
    assert list(rule.select(pd.DataFrame(), daily, elig)) == [(DAYS[4], "A")]


def test_disc_open_candidate_is_range_breakout():
    d = DAYS[4]
    daily = daily_panel(["A"])        # enough history for a prior ATR14 on DAYS[4]
    cands = DiscOpen({"bundle": "positive", "or_minutes": 5, "stop": 0.5}).candidates(
        "A", day_bars(d, breakout_at="09:50"), pd.DatetimeIndex([d]), daily)
    assert len(cands) == 1
    row = cands.iloc[0]
    assert row["signal_ts"] == pd.Timestamp(f"{d:%Y-%m-%d} 09:50", tz=TZ)
    from autotrade.rules.daytrade.orb import _prior_atr
    assert row["stop_pct"] == pytest.approx(0.5 * _prior_atr(daily, "A")[d] / 101.0)
    assert np.isnan(row["target_pct"])


def _intraday_panel(day, times, symbol="A", start="2023-11-01"):
    """ATR-ready daily panel whose events are filings accepted at `times` (NY wall clock),
    all keyed (signal_date) to `day`."""
    from dataclasses import replace
    from autotrade.disclosure import events as E
    p = make_panel(120, [symbol], seed=2, start=start)
    for f, v in (("close", 50.0), ("open", 50.0), ("high", 52.0), ("low", 48.0),
                 ("volume", 2_000_000.0)):
        getattr(p, f)[symbol] = v
    assert pd.Timestamp(day) in p.close.index
    recs = [{"symbol": symbol, "signal_date": day, "event": "e", "direction": 1, "size": np.nan,
             "size_ok": True, "bundle_a": True, "bundle_b": False, "positive": True,
             "filing_id": f"x{n}", "accepted_at": pd.Timestamp(t, tz=TZ).tz_convert("UTC")}
            for n, t in enumerate(times)]
    return replace(p, events=pd.DataFrame(recs, columns=E.EVENT_COLUMNS))


def _intraday_rule(window=5, stop=0.5):
    from autotrade.rules.daytrade.disclosure import DiscIntraday
    return DiscIntraday({"bundle": "positive", "window": window, "stop": stop})


def _set_high(bars, day, hhmm, high):
    bars = bars.copy()
    bars.loc[pd.Timestamp(f"{day:%Y-%m-%d} {hhmm}", tz=TZ), "high"] = high
    return bars


def test_intraday_signal_after_the_filing():
    from autotrade.rules.daytrade.orb import _prior_atr
    d = DAYS[4]
    daily = _intraday_panel(d, [f"{d:%Y-%m-%d} 10:03:20"])
    days = pd.DatetimeIndex([d])
    bars = day_bars(d, breakout_at="10:20")
    bars = _set_high(bars, d, "10:02", 100.8)           # level: max high of bars ending 10:00..10:04
    c = _intraday_rule().candidates("A", bars, days, daily)
    assert len(c) == 1
    row = c.iloc[0]
    assert row["signal_ts"] == pd.Timestamp(f"{d:%Y-%m-%d} 10:20", tz=TZ)
    assert row["stop_pct"] == pytest.approx(0.5 * _prior_atr(daily, "A")[d] / 100.8)
    assert np.isnan(row["target_pct"]) and pd.isna(row["exit_ts"])
    # a spike on the filing's own bar (ending 10:04) is no signal: it only raises the level
    own = _set_high(day_bars(d, breakout_at="10:04"), d, "10:04", 103.0)
    assert _intraday_rule().candidates("A", own, days, daily).empty


def _wide_bars(day, spike, start="04:01", end="19:59"):
    """Flat bars over a wide clock range (pre/post-market included) with one spike bar."""
    ends = pd.date_range(f"{day:%Y-%m-%d} {start}", f"{day:%Y-%m-%d} {end}", freq="min", tz=TZ)
    bars = pd.DataFrame({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
                         "volume": 100.0}, index=pd.DatetimeIndex(ends, name="ts"))
    return _set_high(bars, day, spike, 105.0)


def test_intraday_ignores_filings_outside_the_session():
    from autotrade.data.sessions import sessions
    d = DAYS[4]
    days = pd.DatetimeIndex([d])
    # bars exist around and after each acceptance with a later spike, so only the session
    # guard can stop these (without it each would give a candidate)
    cases = [(f"{d:%Y-%m-%d} 16:05", "16:20"), (f"{d:%Y-%m-%d} 08:00", "08:20")]
    for t, spike in cases:
        assert _intraday_rule().candidates(
            "A", _wide_bars(d, spike), days, _intraday_panel(d, [t])).empty
    # control: the same bars with an in-session filing do give a candidate
    assert len(_intraday_rule().candidates(
        "A", _wide_bars(d, "10:20"), days, _intraday_panel(d, [f"{d:%Y-%m-%d} 10:03:20"]))) == 1
    # PRE-OPEN filing on the next day is keyed to d but accepted after d's session
    nxt = pd.Timestamp(d) + pd.Timedelta(days=1)
    assert _intraday_rule().candidates(
        "A", _wide_bars(d, "10:20"), days, _intraday_panel(d, [f"{nxt:%Y-%m-%d} 08:00"])).empty
    # US half-day: closes 13:00, a 13:30 filing is outside (post-close bars with a spike exist)
    tab = sessions("us", "2024-11-01", "2024-12-31")
    half = tab.index[tab["close"].dt.strftime("%H:%M") == "13:00"][0]
    hdaily = _intraday_panel(half, [f"{half:%Y-%m-%d} 13:30"], start="2024-08-01")
    assert _intraday_rule().candidates(
        "A", _wide_bars(half, "13:40"), pd.DatetimeIndex([half]), hdaily).empty
    ok = _intraday_panel(half, [f"{half:%Y-%m-%d} 12:30"], start="2024-08-01")
    assert len(_intraday_rule().candidates(
        "A", _wide_bars(half, "12:40"), pd.DatetimeIndex([half]), ok)) == 1


def test_intraday_window_lower_bound():
    from autotrade.rules.daytrade.orb import _prior_atr
    d = DAYS[4]
    daily = _intraday_panel(d, [f"{d:%Y-%m-%d} 10:03:20"])
    bars = _set_high(day_bars(d, breakout_at="10:20"), d, "09:59", 102.0)   # outside (09:59, 10:04]
    c = _intraday_rule().candidates("A", bars, pd.DatetimeIndex([d]), daily)
    assert len(c) == 1 and c.iloc[0]["signal_ts"] == pd.Timestamp(f"{d:%Y-%m-%d} 10:20", tz=TZ)
    # the level excludes the 09:59 spike (100.5, not 102); including it would change stop_pct
    assert c.iloc[0]["stop_pct"] == pytest.approx(0.5 * _prior_atr(daily, "A")[d] / 100.5)
    assert c.iloc[0]["stop_pct"] != pytest.approx(0.5 * _prior_atr(daily, "A")[d] / 102.0)


def test_intraday_times_cache_is_per_event_frame():
    d = DAYS[4]
    bars = day_bars(d, breakout_at="10:20")
    days = pd.DatetimeIndex([d])
    early = _intraday_panel(d, [f"{d:%Y-%m-%d} 10:03:20"])
    late = _intraday_panel(d, [f"{d:%Y-%m-%d} 11:00"])      # no later spike -> no candidate
    rule = _intraday_rule()
    assert len(rule.candidates("A", bars, days, early)) == 1
    assert rule.candidates("A", bars, days, late).empty
    assert len(rule.candidates("A", bars, days, early)) == 1


def test_intraday_uses_the_earliest_filing():
    d = DAYS[4]
    daily = _intraday_panel(d, [f"{d:%Y-%m-%d} 11:00", f"{d:%Y-%m-%d} 10:00"])
    bars = day_bars(d, breakout_at="10:20")
    c = _intraday_rule().candidates("A", bars, pd.DatetimeIndex([d]), daily)
    assert len(c) == 1 and c.iloc[0]["signal_ts"] == pd.Timestamp(f"{d:%Y-%m-%d} 10:20", tz=TZ)
    late = day_bars(d, breakout_at="10:20")           # a 11:00-only filing sees no later spike
    assert _intraday_rule().candidates(
        "A", late, pd.DatetimeIndex([d]), _intraday_panel(d, [f"{d:%Y-%m-%d} 11:00"])).empty


def test_intraday_no_bar_after_filing_no_candidate():
    d = DAYS[4]
    days = pd.DatetimeIndex([d])
    ends = pd.date_range(f"{d:%Y-%m-%d} 09:31", f"{d:%Y-%m-%d} 16:00", freq="min", tz=TZ)
    full = pd.DataFrame({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
                         "volume": 100.0}, index=pd.DatetimeIndex(ends, name="ts"))
    # filing 15:59:30 -> its bar ends 16:00; no bar lies wholly after it
    daily = _intraday_panel(d, [f"{d:%Y-%m-%d} 15:59:30"])
    assert _intraday_rule().candidates("A", full, days, daily).empty
    # no breakout above the level -> none
    daily = _intraday_panel(d, [f"{d:%Y-%m-%d} 10:03:20"])
    assert _intraday_rule().candidates("A", full, days, daily).empty


def test_intraday_grid_and_markets():
    from autotrade.rules.daytrade.disclosure import DiscIntraday
    grid = DiscIntraday.grid()
    assert len(grid) == 12 and len({DiscIntraday(g).rule_id for g in grid}) == 12
    assert DiscIntraday.markets == ("us",)


# ---------------------------------------------------------------- _negf variants (Task 4)
def test_intraday_negf_drops_blocked_pairs():
    from autotrade.rules.daytrade.negf import with_negative_filter_intraday
    from dataclasses import replace
    from autotrade.disclosure import events as E
    daily = _disc_panel(["A", "B"], [])
    neg = pd.DataFrame([{"symbol": "A", "signal_date": DAYS[1], "event": "e", "direction": -1,
                         "size": np.nan, "size_ok": True, "bundle_a": False,
                         "bundle_b": False, "positive": False, "filing_id": "n0",
                         "accepted_at": pd.NaT}], columns=E.EVENT_COLUMNS)
    neg["accepted_at"] = pd.to_datetime(neg["accepted_at"], utc=True)
    daily = replace(daily, events=neg)
    elig = pd.DataFrame(False, index=DAYS, columns=["A", "B"])
    elig.loc[DAYS[1:4], :] = True
    params = Orb.grid()[0]
    base = Orb(params).select(pd.DataFrame(), daily, elig)
    assert len(base) == 6
    OrbNegf = with_negative_filter_intraday(Orb)
    got = set(OrbNegf(params).select(pd.DataFrame(), daily, elig))
    assert got == set(base) - {(DAYS[2], "A"), (DAYS[3], "A")}
    assert (DAYS[1], "A") in got and {(d, "B") for d in DAYS[1:4]} <= got
    with pytest.raises(ValueError):
        OrbNegf(params).select(pd.DataFrame(), replace(daily, events=None), elig)


def test_negf_pre_open_us_filing_blocks_from_its_acceptance_day():
    from autotrade.rules.daytrade.negf import with_negative_filter_intraday
    from dataclasses import replace
    from autotrade.disclosure import events as E
    daily = _disc_panel(["A"], [])
    # accepted pre-open on DAYS[3]: signal_date is the row before (signal_rows_us)
    neg = pd.DataFrame([{"symbol": "A", "signal_date": DAYS[2], "event": "e", "direction": -1,
                         "size": np.nan, "size_ok": True, "bundle_a": False,
                         "bundle_b": False, "positive": False, "filing_id": "n0",
                         "accepted_at": pd.Timestamp(f"{DAYS[3]:%Y-%m-%d} 08:00", tz=TZ)
                         .tz_convert("UTC")}], columns=E.EVENT_COLUMNS)
    daily = replace(daily, events=neg)
    elig = pd.DataFrame(False, index=DAYS, columns=["A"])
    elig.loc[DAYS[2:6], :] = True
    params = Orb.grid()[0]
    got = set(with_negative_filter_intraday(Orb)(params).select(pd.DataFrame(), daily, elig))
    assert (DAYS[2], "A") in got                       # d-1 stays
    assert (DAYS[3], "A") not in got and (DAYS[4], "A") not in got
    assert (DAYS[5], "A") in got


def test_intraday_negf_family_names_and_ids():
    from autotrade.rules.daytrade.gap import OpenReversal
    from autotrade.rules.daytrade.disclosure import DiscIntraday
    from autotrade.rules.registry import EVENT_FAMILIES
    neg = DAYTRADE_FAMILIES["orb_negf"]
    assert neg.family == "orb_negf" and len(neg.grid()) == 18 and neg.PARAM_KEYS == Orb.PARAM_KEYS
    assert not {neg(g).rule_id for g in neg.grid()} & {Orb(g).rule_id for g in Orb.grid()}
    assert "close_mom_negf" not in DAYTRADE_FAMILIES
    new = {"disc_open", "disc_intraday", "orb_sip_negf", "orb_negf", "intraday_mom_negf",
           "gap_go_negf", "gap_fade_negf", "kr_open_rev_negf"}
    assert new <= set(DAYTRADE_FAMILIES) and new <= EVENT_FAMILIES
    assert DAYTRADE_FAMILIES["disc_intraday"] is DiscIntraday
    assert OpenReversal.markets == ("kr",) and DAYTRADE_FAMILIES["kr_open_rev_negf"].markets == ("kr",)
    assert DAYTRADE_FAMILIES["orb_sip_negf"].needs_features()
    assert DAYTRADE_FAMILIES["kr_open_rev_negf"].needs_features()
    assert not DAYTRADE_FAMILIES["orb_negf"].needs_features()
    assert Orb.markets is None
