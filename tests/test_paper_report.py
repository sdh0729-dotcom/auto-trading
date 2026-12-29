"""The paper report (phase 2 pass verdict) and the Mac-only commands: stop, resume,
paper-report, paper-reset. The ledger is the real one; the engine's coverage sidecar is
written as the engine writes it. No network."""
from __future__ import annotations

import fcntl
import os
from datetime import date, datetime, timedelta

import pytest
from typer.testing import CliRunner

from autotrade.app.paper import control, report
from autotrade.app.paper.coverage import EngineFile, continuous_minutes
from autotrade.app.paper.ledger import KST, Ledger, client_order_id_for
from autotrade.app.paper.market import KrSession
from autotrade.app.paper.types import OrderRequest
from autotrade.cli import app
from autotrade.data.store import data_root

SESSION = KrSession()
SYM = "005930"
FIRST = date(2026, 12, 2)                      # a Wednesday


def trading_days(n, start=FIRST):
    out, d = [], start
    while len(out) < n:
        if SESSION.for_day(d) is not None:
            out.append(d)
        d += timedelta(days=1)
    return out


DAYS = trading_days(14)
RULE = ("Mac과 앱이 장 시간의 절반 이상 켜져 있던 날만 세고, 오류·감시 공백이 있으면 "
        "처음부터 다시 셉니다")


def t(day, h, m, s=0):
    return datetime(day.year, day.month, day.day, h, m, s, tzinfo=KST)


class Env:
    """A ledger written through its public API and an engine sidecar written through the
    EngineFile the engine uses."""

    def __init__(self):
        self.now = t(FIRST, 9, 0)
        self.ledger = Ledger(clock=lambda: self.now)
        self.file = EngineFile()
        self.n = 0

    def watched(self, day, *, start=(8, 0), end=(16, 5), skip=(), eod=True):
        """The engine ran on `day`: a step before the open, one every continuous minute not
        in `skip`, one after the close."""
        s = SESSION.for_day(day)
        self.file.step_done(t(day, *start), in_session=False)
        for m in continuous_minutes(SESSION, s.open, s.continuous_end):
            at = m - timedelta(seconds=30)
            if at.hour not in skip and t(day, *start) <= at:
                self.file.step_done(at, in_session=True)
        self.file.step_done(t(day, *end), in_session=False)
        if eod:
            self.file.eod = day
        self.file.save()

    def buy(self, day, *, protect=True, sell=True, hour=10):
        """A filled 1-share market buy, protected, then (by default) sold again."""
        self.now = t(day, hour, 0)
        self.n += 1
        order, _ = self.ledger.create_order(
            f"tok{self.n}", OrderRequest(symbol=SYM, side="BUY", order_type="MARKET",
                                         quantity=1, price=None),
            at=self.now)
        self.fill(order.id)
        if protect:
            self.protect()
        if sell:
            self.sell()
        return order.id

    def fill(self, order_id, price=10_000):
        self.ledger.append({"type": "order_fill", "fill_id": f"{order_id}@x",
                            "order_id": order_id, "quantity": 1, "price": price,
                            "commission": 2, "tax": 0, "at": self.now})

    def protect(self):
        self.n += 1
        pid = f"oco-{self.n}"
        self.ledger.append({
            "type": "protection_registered", "protection_id": pid, "symbol": SYM,
            "quantity": 1, "client_order_id": f"e-{self.n}", "expire_date": date(2027, 3, 1),
            "first": {"order_side": "SELL", "trigger_price": 10_600, "order_price": 10_600},
            "second": {"order_side": "SELL", "trigger_price": 9_700, "order_price": 9_650}})
        return pid

    def sell(self):
        self.n += 1
        protection = self.ledger.state().active_protection(SYM)
        if protection is not None:
            self.ledger.append({"type": "protection_canceled", "protection_id": protection.id})
        order, _ = self.ledger.create_order(
            f"tok{self.n}", OrderRequest(symbol=SYM, side="SELL", order_type="MARKET",
                                         quantity=1, price=None), at=self.now)
        self.fill(order.id)

    def incident(self, at, kind="engine_error", detail="x"):
        self.now = at
        self.ledger.append({"type": "incident", "kind": kind, "detail": detail})

    def run(self, now=None):
        if now is None:
            now = t(self.file.eod, 17, 0)
        return report.build_report(report.read_events(self.ledger),
                                   EngineFile().data, SESSION, now)


@pytest.fixture
def env():
    return Env()


def clean_run(env, days, buys=5, **watched):
    """`days` watched clean days, one qualifying buy on each of the first `buys`."""
    for i, day in enumerate(days):
        env.watched(day, **watched)
        if i < buys:
            env.buy(day)


def row(result, day):
    [found] = [r for r in result.days if r.day == day]
    return found


# --- the verdict -------------------------------------------------------------------------

def test_ten_days_and_five_buys_pass(env):
    clean_run(env, DAYS[:10])
    r = env.run()
    assert (r.streak, r.buys, r.passed) == (10, 5, True)


def test_nine_days_do_not_pass(env):
    clean_run(env, DAYS[:9])
    r = env.run()
    assert (r.streak, r.buys, r.passed) == (9, 5, False)


def test_four_buys_do_not_pass(env):
    clean_run(env, DAYS[:10], buys=4)
    r = env.run()
    assert (r.streak, r.buys, r.passed) == (10, 4, False)


def test_an_unprotected_buy_does_not_count(env):
    clean_run(env, DAYS[:10], buys=4)
    env.buy(DAYS[9], protect=False)
    r = env.run()
    assert (r.buys, r.passed) == (4, False)
    assert row(r, DAYS[9]).buys == 1 and row(r, DAYS[9]).protected_buys == 0


def test_a_protection_after_the_shares_are_gone_does_not_count_the_old_buy(env):
    env.watched(DAYS[0])
    env.buy(DAYS[0], protect=False)            # bought and sold unprotected
    env.buy(DAYS[0], sell=False, hour=11)      # the next one is protected
    r = env.run()
    assert (row(r, DAYS[0]).buys, row(r, DAYS[0]).protected_buys, r.buys) == (2, 1, 1)


@pytest.mark.parametrize("kind", ["engine_error", "unprotected", "reconcile_mismatch",
                                  "monitoring_gap"])
def test_an_incident_resets_the_streak(env, kind):
    clean_run(env, DAYS[:12], buys=12)
    env.incident(t(DAYS[4], 11, 0), kind)
    r = env.run()
    assert (r.streak, r.buys, r.passed) == (7, 7, False)
    assert row(r, DAYS[4]).incidents == {kind: 1}


def test_an_incident_written_on_a_weekend_counts_against_the_next_trading_day(env):
    friday, monday = DAYS[2], DAYS[3]
    saturday = friday + timedelta(days=1)
    assert friday.weekday() == 4 and monday - friday == timedelta(days=3)
    clean_run(env, DAYS[:12])
    env.incident(t(saturday, 10, 0), "reconcile_mismatch")
    r = env.run()
    assert r.streak == 12 - 4                  # Monday is dirty too
    assert row(r, saturday).incidents == {"reconcile_mismatch": 1}
    assert row(r, monday).status == "reset" and "휴장일" in row(r, monday).why


def test_a_weekend_incident_resets_before_monday_arrives(env):
    clean_run(env, DAYS[:3])
    saturday = DAYS[2] + timedelta(days=1)
    env.incident(t(saturday, 10, 0))
    r = env.run(t(saturday, 12, 0))
    assert (r.streak, r.buys) == (0, 0)


# --- the three statuses ------------------------------------------------------------------

def live(env, day, minutes, *, eod=True):
    """The engine ran live in the first `minutes` continuous minutes of `day` only."""
    s = SESSION.for_day(day)
    for m in continuous_minutes(SESSION, s.open, s.continuous_end)[:minutes]:
        env.file.step_done(m - timedelta(seconds=30), in_session=True)
    if eod:
        env.file.eod = day
    env.file.save()


@pytest.mark.parametrize("how", [
    {},
    {"start": (11, 0)},                         # on late, still most of the session
    {"end": (15, 45)},                          # off after the close, processed later
    {"skip": (11,)},                            # asleep for an hour: replayed, no gap
])
def test_a_clean_day_watched_for_half_the_session_counts(env, how):
    env.watched(DAYS[0], **how)
    env.buy(DAYS[0])
    r = env.run()
    assert row(r, DAYS[0]).status == "counted" and row(r, DAYS[0]).why
    assert (r.streak, r.buys) == (1, 1)


@pytest.mark.parametrize("minutes,status", [(190, "counted"), (189, "skipped")])
def test_half_of_the_continuous_minutes_is_the_line(env, minutes, status):
    live(env, DAYS[0], minutes)
    env.buy(DAYS[0])
    assert row(env.run(), DAYS[0]).status == status


@pytest.mark.parametrize("how", ["not at all", "too little"])
def test_a_clean_day_not_watched_enough_is_skipped(env, how):
    """Processed later, but not watched: neither counted nor a reset, its buys do not count."""
    env.watched(DAYS[0])
    env.buy(DAYS[0])
    if how == "too little":
        env.watched(DAYS[1], skip=(9, 10, 11, 12))
    env.buy(DAYS[1])
    env.file.eod = DAYS[1]
    env.file.save()
    r = env.run(t(DAYS[1], 17, 0))
    assert row(r, DAYS[1]).status == "skipped" and row(r, DAYS[1]).why
    assert not row(r, DAYS[1]).in_streak and row(r, DAYS[0]).in_streak
    assert (r.streak, r.buys, r.unprocessed) == (1, 1, False)


HELD = ("판정 보류: 앱이 아직 처리하지 않은 거래일이 있습니다. 앱을 켜고 장 마감 처리가 끝난 뒤 "
        "다시 확인해 주십시오")


def test_no_pass_while_a_later_trading_day_is_unprocessed(env):
    """Ten counted days, then the app ran 09:00-10:00 with an unprotected position and stayed
    off: that day may reset once replayed, so the old pass must not be shown."""
    clean_run(env, DAYS[:10])
    env.watched(DAYS[10], skip=tuple(range(10, 16)), end=(10, 0), eod=False)
    env.buy(DAYS[10], protect=False, sell=False, hour=9)
    r = env.run(t(DAYS[13], 17, 0))
    assert (r.streak, r.buys, r.passed, r.unprocessed) == (10, 5, False, True)
    for day in DAYS[10:14]:
        assert row(r, day).status == "unprocessed", day
    text = report.render(r)
    assert HELD in text and "판정: 통과" not in text and "아직 처리 전" in text
    assert "감시한 기록 없음" not in text


@pytest.mark.parametrize("at,held", [((16, 0), False), ((16, 1), True)])
def test_today_holds_the_verdict_only_once_it_could_be_processed(env, at, held):
    clean_run(env, DAYS[:10])
    r = env.run(t(DAYS[10], *at))
    assert (r.unprocessed, r.passed) == (held, not held)
    assert row(r, DAYS[10]).status == ("unprocessed" if held else "pending")


def test_ten_counted_days_pass_around_a_skipped_one(env):
    clean_run(env, [d for d in DAYS[:11] if d != DAYS[7]])
    r = env.run()
    assert row(r, DAYS[7]).status == "skipped"
    assert (r.streak, r.passed) == (10, True)


@pytest.mark.parametrize("what", ["incident", "gap_minutes", "errors"])
@pytest.mark.parametrize("watched", [True, False])
def test_an_incident_gap_or_error_resets_even_on_a_day_not_watched(env, what, watched):
    """A repeating error is one incident in the ledger and a failed incident write is none:
    the day's own record resets too."""
    clean_run(env, DAYS[:3])
    day = DAYS[3]
    if watched:
        env.watched(day)
    if what == "incident":
        env.incident(t(day, 11, 0))
    elif what == "gap_minutes":
        env.file.count(day, SYM, "gap_minutes", 4)
    else:
        env.file.mark_error(t(day, 11, 0))
    env.file.eod = day
    env.file.save()
    r = env.run(t(day, 17, 0))
    assert row(r, day).status == "reset" and row(r, day).why
    assert (r.streak, r.buys) == (0, 0)


def test_today_in_progress_is_neither_counted_nor_a_reset(env):
    clean_run(env, DAYS[:3])
    env.watched(DAYS[3], end=(15, 0), eod=False)
    env.buy(DAYS[3])
    r = env.run(t(DAYS[3], 15, 0))
    assert row(r, DAYS[3]).status == "pending"
    assert (r.streak, r.buys) == (3, 3)


def test_unfilled_stops_are_reported_but_are_not_incidents(env):
    env.watched(DAYS[0])
    env.buy(DAYS[0], sell=False)
    pid = env.ledger.state().active_protection(SYM).id
    env.now = t(DAYS[0], 11, 0)
    env.ledger.append_many([
        {"type": "protection_triggered", "protection_id": pid, "leg": "second"},
        {"type": "position_status", "symbol": SYM, "status": "stop_unfilled"}])
    r = env.run()
    assert row(r, DAYS[0]).unfilled_stops == 1 and row(r, DAYS[0]).protections == 1
    assert r.streak == 1


def test_a_stop_filled_at_its_trigger_is_not_unfilled(env):
    env.watched(DAYS[0])
    env.buy(DAYS[0], sell=False)
    pid = env.ledger.state().active_protection(SYM).id
    env.now = t(DAYS[0], 11, 0)
    env.ledger.append({"type": "protection_triggered", "protection_id": pid, "leg": "second"})
    [order] = env.ledger.state().open_orders("SELL")
    env.fill(order.id, price=9_650)
    assert row(env.run(), DAYS[0]).unfilled_stops == 0


def test_no_ledger_yet(env):
    env.watched(DAYS[0])
    r = env.run()
    assert (r.days, r.streak, r.buys, r.passed) == ([], 0, 0, False)
    assert "아직" in report.render(r)


def test_render_shows_the_days_totals_verdict_and_rule(env):
    clean_run(env, [d for d in DAYS[:11] if d != DAYS[1]])
    env.incident(t(DAYS[10], 16, 30), "monitoring_gap", "[key] 005930 감시 공백 내용")
    text = report.render(env.run())
    for needed in ("12-02(수)", "세는 날", "건너뜀", "처음부터 다시", "앱이 감시한 기록 없음", RULE, "감시 공백", "세는 거래일(마지막으로 처음부터 다시 센 뒤) 0 / 10", "보호 매도가 걸린 모의 매수 0 / 5",
                   "아직 통과가 아닙니다", "005930 감시 공백 내용", "손절 미체결"):
        assert needed in text, needed
    assert "[key]" not in text


def test_render_pass_says_real_orders_stay_off(env):
    clean_run(env, DAYS[:10])
    text = report.render(env.run())
    assert "판정: 통과" in text and "실전 주문은 켜지지 않습니다" in text


# --- the commands ------------------------------------------------------------------------

def cli(*args, text=None):
    return CliRunner().invoke(app, ["app", *args], input=text)


def hold_engine_lock():
    path = data_root() / "app" / "paper" / "engine.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd


def pending_buy_and_protected_position():
    ledger = Ledger()
    held, _ = ledger.create_order("a", OrderRequest(symbol=SYM, side="BUY", order_type="LIMIT",
                                                    quantity=1, price=10_000))
    ledger.append({"type": "order_fill", "fill_id": "f1", "order_id": held.id, "quantity": 1,
                   "price": 10_000, "commission": 2, "tax": 0, "at": datetime.now(KST)})
    ledger.append({
        "type": "protection_registered", "protection_id": "oco-1", "symbol": SYM,
        "quantity": 1, "client_order_id": "e-1", "expire_date": date(2100, 1, 1),
        "first": {"order_side": "SELL", "trigger_price": 10_600, "order_price": 10_600},
        "second": {"order_side": "SELL", "trigger_price": 9_700, "order_price": 9_650}})
    open_buy, _ = ledger.create_order("b", OrderRequest(symbol="069500", side="BUY",
                                                        order_type="LIMIT", quantity=1,
                                                        price=10_000))
    return ledger, open_buy.id


@pytest.mark.parametrize("running", [True, False])
def test_stop_engages_the_flag_and_cancels_open_buys(running):
    ledger, open_buy = pending_buy_and_protected_position()
    fd = hold_engine_lock() if running else None
    try:
        r = cli("stop")
    finally:
        if fd is not None:
            os.close(fd)
    assert r.exit_code == 0, r.output
    state = ledger.state()
    assert control.stop_active()
    assert state.orders[open_buy].status == "CANCELED" and not state.open_orders("BUY")
    assert state.protections["oco-1"].status == "WATCHING"
    assert "1건" in r.output and "보호 매도" in r.output and "lab app resume" in r.output


def test_stop_with_no_ledger_creates_none():
    r = cli("stop")
    assert r.exit_code == 0 and control.stop_active()
    assert not (data_root() / "app" / "paper" / "ledger.jsonl").exists()


def test_stop_with_a_broken_ledger_still_stops_and_says_so():
    path = data_root() / "app" / "paper" / "ledger.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("broken\n")
    r = cli("stop")
    assert r.exit_code == 1 and control.stop_active()
    assert "정지는 켰지만" in r.output


@pytest.mark.parametrize("running", [True, False])
def test_resume_releases_only_after_typing_the_word(running):
    control.engage_stop("test")
    fd = hold_engine_lock() if running else None
    try:
        for wrong in ("yes\n", "\n"):
            r = cli("resume", text=wrong)
            assert r.exit_code == 1 and control.stop_active(), r.output
        r = cli("resume", text="해제\n")
    finally:
        if fd is not None:
            os.close(fd)
    assert r.exit_code == 0, r.output
    assert not control.stop_active()


def test_resume_when_not_stopped():
    r = cli("resume")
    assert r.exit_code == 0 and "정지 상태가 아닙니다" in r.output


def test_paper_report_command(env):
    clean_run(env, DAYS[:2])
    r = cli("paper-report")
    assert r.exit_code == 0, r.output
    assert "판정" in r.output and "12-02" in r.output


def test_paper_report_on_a_broken_ledger():
    path = data_root() / "app" / "paper" / "ledger.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("broken\n")
    r = cli("paper-report")
    assert r.exit_code == 1 and "error:" in r.output


def test_paper_report_says_when_the_engine_record_is_unreadable(env):
    env.buy(DAYS[0])
    env.file.path.write_text("{")
    r = cli("paper-report")
    assert r.exit_code == 0 and "엔진 상태 파일" in r.output
    assert "판정 보류" in r.output and "판정: 통과" not in r.output


def paper_files():
    paper = data_root() / "app" / "paper"
    names = ("ledger.jsonl", "ledger.jsonl.started", "engine.json")
    return paper, {n: (paper / n).read_bytes() for n in names if (paper / n).exists()}


def archives():
    root = data_root() / "app" / "paper-archive"
    return sorted(root.iterdir()) if root.exists() else []


def test_paper_reset_archives_and_never_deletes(env):
    env.watched(DAYS[0])
    env.buy(DAYS[0])
    control.engage_stop("test")
    paper, before = paper_files()
    assert len(before) == 3

    r = cli("paper-reset", "--yes")
    assert r.exit_code == 0, r.output
    [archive] = archives()
    assert {p.name: p.read_bytes() for p in archive.iterdir()} == before
    assert not paper_files()[1]
    state = Ledger().state()
    assert state.cash == 100_000 and not state.positions and not state.orders
    assert control.stop_active()                # a reset never releases the stop

    Env().buy(DAYS[1])                          # a second reset keeps the first archive
    assert cli("paper-reset", "--yes").exit_code == 0
    assert len(archives()) == 2
    assert {p.name: p.read_bytes() for p in archive.iterdir()} == before


def test_paper_reset_finishes_a_half_moved_account(env):
    """The marker without a ledger (a reset cut short) is archived, not an error."""
    env.buy(DAYS[0])
    paper = data_root() / "app" / "paper"
    (paper / "ledger.jsonl").rename(paper / "elsewhere")
    assert cli("paper-reset", "--yes").exit_code == 0
    assert Ledger().state().cash == 100_000


def test_paper_reset_without_yes_moves_nothing(env):
    env.buy(DAYS[0])
    _, before = paper_files()
    r = cli("paper-reset")
    assert r.exit_code == 1 and "--yes" in r.output
    assert paper_files()[1] == before and not archives()


def test_paper_reset_refuses_while_the_app_runs(env):
    env.buy(DAYS[0])
    _, before = paper_files()
    fd = hold_engine_lock()
    try:
        r = cli("paper-reset", "--yes")
    finally:
        os.close(fd)
    assert r.exit_code == 1
    assert "launchctl bootout gui/$(id -u)/com.autotrade.app" in r.output
    assert paper_files()[1] == before and not archives()


def test_paper_reset_with_nothing_to_reset():
    r = cli("paper-reset", "--yes")
    assert r.exit_code == 0 and not archives()


def test_app_help_lists_the_commands():
    r = cli("--help")
    for command in ("stop", "resume", "paper-report", "paper-reset"):
        assert command in r.output, command


def test_minutes_without_a_trade_are_shown_and_do_not_reset(env):
    clean_run(env, DAYS[:3])
    day = DAYS[3]
    env.watched(day)
    env.file.count(day, SYM, "no_trade_minutes", 2)
    env.file.eod = day
    env.file.save()
    r = env.run(t(day, 17, 0))
    assert row(r, day).status == "counted"
    assert row(r, day).no_trade_minutes == 2
    assert "거래 없던 분 2분" in report.render(r)


# --- automatic buys are not the user's rehearsal -----------------------------------------

def test_automatic_buys_do_not_count_toward_the_verdict(env):
    clean_run(env, DAYS[:10], buys=4)
    env.buy(DAYS[9], hour=11)                       # the fifth, sent by a rule
    sent = {client_order_id_for(f"tok{env.n - 2}")}       # buy, protection, sell
    plain = env.run()
    assert (plain.buys, plain.passed) == (5, True)
    r = report.build_report(report.read_events(env.ledger), EngineFile().data, SESSION,
                            t(env.file.eod, 17, 0), auto_orders=sent)
    assert (r.buys, r.passed) == (4, False)
    assert (row(r, DAYS[9]).buys, row(r, DAYS[9]).auto_buys) == (0, 1)
    assert "자동 매수 1건(판정 제외)" in report.render(r)


def test_the_report_command_reads_the_automatic_orders(env):
    clean_run(env, DAYS[:1], buys=1)
    path = data_root() / "app" / "auto-orders.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(client_order_id_for("tok1") + "\n")
    out = CliRunner().invoke(app, ["app", "paper-report"])
    assert out.exit_code == 0 and "자동 매수 1건(판정 제외)" in out.output
    path.unlink()
    path.mkdir()                                     # there but unreadable
    out = CliRunner().invoke(app, ["app", "paper-report"])
    assert out.exit_code != 0 and "자동 매수" in out.output


def test_releasing_the_stop_leaves_auto_buying_off(env):
    from autotrade.app.paper import auto_buy
    auto_buy.save(auto_buy.default_path(), auto_buy.Settings(master=True, golden=True))
    control.engage_stop("test")
    out = CliRunner().invoke(app, ["app", "resume"], input="해제\n")
    assert out.exit_code == 0 and not control.stop_active()
    settings, error = auto_buy.load(auto_buy.default_path())
    assert error is None and not settings.master and settings.golden


def _live_stopped():
    from autotrade.data.store import use_mode
    with use_mode("live"):
        return control.stop_active()


def test_stop_by_default_stops_both_apps_and_a_mode_can_be_chosen():
    r = cli("stop")
    assert r.exit_code == 0, r.output
    assert control.stop_active() and _live_stopped()


def test_stop_of_one_mode_leaves_the_other_alone():
    r = cli("stop", "--mode", "live")
    assert r.exit_code == 0, r.output
    assert _live_stopped() and not control.stop_active()
    r = cli("stop", "--mode", "nonsense")
    assert r.exit_code != 0


def test_resume_needs_a_mode_when_both_are_stopped_and_lifts_only_that_one():
    from autotrade.bot import account as ai_account
    cli("stop")
    r = cli("resume", text="해제\n")
    assert r.exit_code != 0 and "--mode" in r.output
    ai_account.save(ai_account.Settings(on=True, from_day="2026-12-30"), "ai4")
    r = cli("resume", "--mode", "live", text="해제\n")
    assert r.exit_code == 0, r.output
    assert not _live_stopped() and control.stop_active()
    assert ai_account.load("ai4")[0].on is True            # the paper AI is not the live app's


def test_worker_threads_are_started_in_their_mode_and_joined_at_shutdown():
    import threading
    from autotrade.app import runtime as cli
    from autotrade.data.store import app_mode

    seen, stop = [], threading.Event()
    cli._WORKERS.clear()
    cli._spawn("w1", "paper", lambda ev: (seen.append(app_mode()), ev.wait()), stop)
    cli._spawn("w2", "live", lambda ev: (seen.append(app_mode()), ev.wait()), stop)
    stop.set()
    cli._join_workers(timeout=5)
    assert sorted(seen) == ["live", "paper"] and not any(t.is_alive() for t in cli._WORKERS)
    cli._WORKERS.clear()
