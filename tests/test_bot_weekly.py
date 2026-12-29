"""The weekly scorecard: the three AI paper accounts beside KODEX200. Read only."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from autotrade.app.paper.broker import PaperBroker
from autotrade.app.paper.types import OrderRequest
from autotrade.bot import account, weekly

from tests.test_paper_engine import DAY, DAY2, STOCK, Env


def filled_state(tmp_path):
    env = Env(tmp_path)
    broker = PaperBroker(env.led, env.costs, env.session, clock=env.clock)

    def order(side, qty, price, day, token):
        env.at(10, 0, day=day)
        broker.set_price_limits(STOCK, day, lower=7000, upper=13000)
        broker.on_price(STOCK, price, env.clock())
        broker.place(OrderRequest(symbol=STOCK, side=side, order_type="MARKET", quantity=qty),
                     token=token)

    order("BUY", 5, 10_000, DAY, "a")
    order("SELL", 2, 11_000, DAY2, "b")
    return env.led.state()


def index_bars(days, opens, closes):
    return pd.DataFrame({"open": opens, "close": closes},
                        index=pd.DatetimeIndex([pd.Timestamp(d) for d in days]))


def test_no_fill_means_no_figures():
    state = account.ledger("ai3").state()
    row = weekly.measure("ai3", "AI-3", state, account.Settings(), None, lambda s: None,
                         date(2026, 12, 11))
    assert row.start is None and row.value is None and row.rate is None and row.sessions == 0


def test_figures_from_the_fills_and_stored_closes(tmp_path):
    state = filled_state(tmp_path)
    bars = index_bars([DAY, DAY2], [100.0, 104.0], [102.0, 105.0])
    closes = pd.Series([10_500.0], index=[pd.Timestamp(DAY)])
    row = weekly.measure("ai1", "AI-1", state, account.Settings(days={"2026-12-08": "놓침: x"}),
                         bars, lambda s: closes, DAY2)
    values = account.values(state, [DAY, DAY2], lambda s: closes)
    start = float(state.start_cash)
    assert row.start == DAY and row.sessions == 2
    assert row.value == pytest.approx(values.iloc[-1])
    assert row.rate == pytest.approx(values.iloc[-1] / start - 1)
    assert row.index_rate == pytest.approx(105.0 / 100.0 - 1)       # first day's open to the last close
    assert row.excess == pytest.approx(row.rate - row.index_rate)
    assert row.drawdown == pytest.approx(account.drawdown(pd.concat(
        [pd.Series([start]), values.reset_index(drop=True)], ignore_index=True)))
    assert (row.buys, row.sells, row.missed) == (1, 1, 1)


def test_missing_index_bars_leave_the_comparison_blank(tmp_path):
    state = filled_state(tmp_path)
    row = weekly.measure("ai1", "AI-1", state, account.Settings(), None, lambda s: None, DAY2)
    assert row.rate is not None and row.index_rate is None and row.excess is None


def test_the_text_says_when_it_is_too_early_and_where_the_criteria_are(tmp_path):
    state = filled_state(tmp_path)
    bars = index_bars([DAY, DAY2], [100.0, 104.0], [102.0, 105.0])
    rows = [weekly.measure("ai1", "AI-1", state, account.Settings(), bars, lambda s: None, DAY2),
            weekly.measure("ai3", "AI-3", account.ledger("ai3").state(), account.Settings(),
                           bars, lambda s: None, DAY2)]
    text = weekly.render(rows, DAY2)
    assert "AI-1" in text and "AI-3" in text and "아직 매수가 없습니다" in text
    assert "60거래일" in text and "real-money-criteria" in text
    assert "KODEX200" in text


def test_write_adds_the_structure_comparison_and_survives_its_failure(monkeypatch):
    from autotrade.bot import ladder

    monkeypatch.setattr(ladder, "section", lambda today: "구조 비교(기록): 시험\n")
    path = weekly.write(date(2026, 12, 11))
    assert "구조 비교(기록): 시험" in path.read_text(encoding="utf-8")

    def boom(today):
        raise RuntimeError("no bars")

    monkeypatch.setattr(ladder, "section", boom)
    text = weekly.write(date(2026, 12, 11)).read_text(encoding="utf-8")
    assert "AI-1" in text and "구조 비교(기록)를 만들지 못했습니다" in text


def test_ai4_base_and_liquidation_show_in_the_scorecard():
    from datetime import date
    from autotrade.bot import weekly
    row = weekly.Row("ai4", "AI-4", start=date(2026, 12, 1), sessions=20, value=6_000_000.0,
                     rate=0.2, index_rate=0.0, excess=0.2, drawdown=0.0, buys=3, sells=1,
                     base=5_500_000, liquidate="전량 매도 중")
    text = weekly.render([row], date(2026, 12, 29))
    assert "기준 5,500,000원" in text and "전량 매도 중" in text
