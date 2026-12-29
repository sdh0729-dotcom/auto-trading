"""Starting the app's background parts: the paper / live engines, the rule threads and the
AI accounts, each in its own thread and mode, and waiting for them when the server stops.
(Moved out of `cli.py`, which keeps the argument parsing and printing.)"""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import typer

LIVE_NOT_CONNECTED = ("실전 주문 엔진을 시작하지 못했습니다. 보기 전용이며 주문은 받지 않습니다")
LIVE_START_CASH = 1_000_000_000      # symbolic: the real limits, not this, bound what is bought

_WORKERS: list = []          # every background worker thread, joined when the server stops


def _spawn(name: str, mode: str, target, stop_event):
    """Start `target(stop_event)` as the paper or the live app, remembered so shutdown can wait
    for it (a worker may be in the middle of an order)."""
    import threading

    thread = threading.Thread(target=_in_mode(mode, target), args=(stop_event,), name=name,
                              daemon=True)
    thread.start()
    _WORKERS.append(thread)
    return thread


def _join_workers(timeout: float = 30) -> None:
    for t in _WORKERS:
        t.join(timeout=timeout)


def _in_mode(mode: str, target):
    """`target` run as the paper or the live app: a new thread inherits no mode."""
    from autotrade.data.store import use_mode

    def run(*args):
        with use_mode(mode):
            return target(*args)
    return run


def _start_worker(engine, stop_event, what: str, thread_name: str, mode: str, make):
    """One worker thread built by `make(engine)` (everything off until the user switches it
    on), or None without a running engine or when it cannot start: the app still runs."""
    if engine is None:
        return None
    try:
        worker = make(engine)
    except Exception as e:                       # names the problem, never a secret
        typer.echo(f"{what}을(를) 시작하지 못했습니다({type(e).__name__})")
        return None
    _spawn(thread_name, mode, worker.run, stop_event)
    return worker


def _start_auto_sell(engine, stop_event, mode: str = "paper"):
    """The opt-in sell rules' thread."""
    def make(e):
        from autotrade.app.paper.auto import AutoSeller
        return AutoSeller(e)
    return _start_worker(engine, stop_event, "자동 매도", f"{mode}-auto", mode, make)


def _start_auto_buy(engine, stop_event, mode: str = "paper"):
    """The opt-in buy rules' thread."""
    def make(e):
        from autotrade.app.paper.auto_buy import AutoBuyer
        return AutoBuyer(e)
    return _start_worker(engine, stop_event, "자동 매수", f"{mode}-auto-buy", mode, make)


def _start_ai_mirror(engine, stop_event):
    """The live app's AI-follow thread (every account off until the user raises it)."""
    def make(e):
        from autotrade.app.live.mirror import AiMirror
        return AiMirror(e)
    return _start_worker(engine, stop_event, "AI 따라하기", "live-ai-mirror", "live", make)


def _start_ai(engine, stop_event):
    """{name: trader} of the AI paper accounts, one thread each (all off until the user
    switches them on), or None without a running engine. One that cannot start is left out:
    the app still runs."""
    import threading

    if engine is None:
        return None
    from autotrade.bot.account import ACCOUNTS
    from autotrade.bot.trader import AiTrader

    traders = {}
    for name in ACCOUNTS:
        try:
            ai = AiTrader.for_engine(engine, name=name)
        except Exception as e:                   # names the problem, never a secret
            typer.echo(f"AI 모의 계좌({name})를 시작하지 못했습니다({type(e).__name__})")
            continue
        _spawn(f"paper-{name}", "paper", ai.run, stop_event)
        traders[name] = ai
    return traders


def _start_live_engine(client):
    """The live engine thread (real Toss orders), or (None, why). Buys stay refused until the
    live folder holds a limits.json; nothing here sends an order by itself."""
    import threading

    from autotrade.app.live.broker import TossBroker
    from autotrade.app.live.engine import LiveEngine, LiveSyncer
    from autotrade.app.live.link import LinkFile
    from autotrade.app.paper.engine import EngineBusy
    from autotrade.app.paper.ledger import KST, Ledger
    from autotrade.app.paper.limits import CostRates
    from autotrade.app.paper.market import KrSession
    from autotrade.config import load_market
    from autotrade.data.store import load_meta
    from autotrade.toss.orders import TossOrderClient

    stop_event = threading.Event()
    try:
        meta = load_meta("kr")
        product = meta["product"].to_dict() if "product" in meta.columns else {}
        product_of = lambda s: product.get(s) if product.get(s) in ("stock", "etf") else "stock"  # noqa: E731
        clock = lambda: datetime.now(KST)               # noqa: E731
        ledger = Ledger(clock=clock, starting_cash=LIVE_START_CASH)
        link = LinkFile()
        orders = TossOrderClient(client)
        broker = TossBroker(ledger, orders, link, clock=clock, product=product_of)
        syncer = LiveSyncer(ledger, orders, link, clock, holdings=client.get_holdings)
        rates = CostRates.from_market(load_market("kr"), product_of)
        engine = LiveEngine(broker, ledger, client, KrSession(), clock, stop_event.wait,
                            rates=rates, syncer=syncer)
        from autotrade.app.live.us import UsProtector
        from autotrade.app.paper import control
        engine.us = UsProtector(orders=orders, holdings=client.get_holdings,
                                prices=client.get_prices, path=None, clock=clock,
                                stop_active=control.stop_active)
    except Exception as e:                       # names the problem, never a secret
        return None, f"{LIVE_NOT_CONNECTED}({type(e).__name__})", stop_event, None
    try:
        engine.acquire()
    except EngineBusy as e:
        return None, str(e), stop_event, None
    from autotrade.data.store import use_mode

    def run_live():
        with use_mode("live"):                  # a new thread inherits no mode
            engine.run(stop_event)

    thread = threading.Thread(target=run_live, name="live-engine", daemon=True)
    thread.start()
    return engine, None, stop_event, thread


def _start_paper_engine(client):
    """The paper engine thread, or (None, why) when it cannot run here: another engine holds
    the lock (`매매 엔진이 다른 곳에서 실행 중입니다`) or the cost / market setup is missing.
    The dashboard still starts; orders are then refused."""
    import threading

    from autotrade.app.paper.broker import PaperBroker
    from autotrade.app.paper.engine import Engine, EngineBusy
    from autotrade.app.paper.ledger import KST, Ledger
    from autotrade.app.paper.market import KrSession
    from autotrade.config import load_market
    from autotrade.costs.model import CostModel
    from autotrade.data.store import load_meta

    stop_event = threading.Event()
    try:
        meta = load_meta("kr")
        product = meta["product"].to_dict() if "product" in meta.columns else {}
        delisted = ({str(s) for s, d in meta["delisted"].items() if pd.notna(d) and d}
                    if "delisted" in meta.columns else set())
        costs = CostModel(load_market("kr"),
                          lambda s: product.get(s) if product.get(s) in ("stock", "etf")
                          else "stock")
        clock = lambda: datetime.now(KST)               # noqa: E731
        ledger = Ledger(clock=clock)
        session = KrSession()
        broker = PaperBroker(ledger, costs, session, clock=clock,
                             restricted=lambda s: "상장폐지된 종목입니다." if s in delisted
                             else None)
        engine = Engine(broker, ledger, client, session, clock, stop_event.wait)
    except Exception as e:                       # names the problem, never a secret
        return None, f"매매 엔진을 시작하지 못했습니다({type(e).__name__}). 주문은 받지 않습니다", \
            stop_event, None
    try:
        engine.acquire()
    except EngineBusy as e:
        return None, str(e), stop_event, None
    thread = threading.Thread(target=engine.run, args=(stop_event,), name="paper-engine",
                              daemon=True)
    thread.start()
    return engine, None, stop_event, thread
