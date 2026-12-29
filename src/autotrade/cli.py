"""`lab` command line: argument parsing and printing only; the work is in `pipeline`."""
from __future__ import annotations

import functools
import os
from datetime import date, datetime
from zoneinfo import ZoneInfo
from typing import Optional

import pandas as pd
import typer

from autotrade import pipeline
from autotrade.config import ConfigError, load_env
from autotrade.disclosure.dart import DartError
from autotrade.disclosure.edgar import EdgarError
from autotrade.validate.seal import SealViolation

# no local variables in tracebacks: they can hold passwords, keys and account data
app = typer.Typer(no_args_is_help=True, add_completion=False,
                  pretty_exceptions_show_locals=False,
                  help="Auto-trading research lab and app (no real orders).")

EXPECTED_ERRORS = (pipeline.LabError, ConfigError, SealViolation, DartError, EdgarError)


@app.callback()
def _startup() -> None:
    """Runs before every command: load .env first, so paths and credentials it sets are seen
    by everything that follows; then warn about an expired synced commission rate."""
    load_env()
    for w in pipeline.commission_warnings():
        typer.echo(w, err=True)


def _expected_errors(fn):
    """Expected failures print one line and exit 1 (no traceback)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except EXPECTED_ERRORS as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(1)
    return wrapper


def _date(value: Optional[str]) -> Optional[date]:
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise typer.BadParameter(f"expected YYYY-MM-DD, got {value!r}")


def _show(df: pd.DataFrame) -> None:
    with pd.option_context("display.max_rows", None, "display.width", 200,
                           "display.max_colwidth", 60):
        typer.echo(df.to_string(index=False, float_format=lambda v: (
            f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}")))


@app.command()
@_expected_errors
def sync(kr_commission: Optional[float] = typer.Option(
             None, help="KR commission as a decimal ratio (when the API is unavailable)"),
         us_commission: Optional[float] = typer.Option(
             None, help="US commission as a decimal ratio (when the API is unavailable)")):
    """Fetch commissions and USD/KRW into config/synced.yaml."""
    out = pipeline.sync(kr_commission, us_commission)
    src = out["source"]["commission_rate"]
    ends = out.get("commission_end_date", {})
    typer.echo(f"wrote {out['path']}: commission kr={out['commission_rate']['kr']} "
               f"({src['kr']}{', until ' + ends['kr'] if ends.get('kr') else ''}), "
               f"us={out['commission_rate']['us']} "
               f"({src['us']}{', until ' + ends['us'] if ends.get('us') else ''}), "
               f"usd_krw={out['usd_krw']}")


@app.command()
@_expected_errors
def sectors():
    """Fill data/kr/sectors.json from Toss's sector list (the portfolio page's sector weights)."""
    from autotrade.app import portfolio, sector_sync

    try:
        n = sector_sync.run(pipeline.make_client_from_env(pipeline.token_path()))
    except ValueError as e:                    # Toss answered nothing: the old file stays
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(f"sectors: {n} stocks written to {portfolio.sectors_path()}")


@app.command("collect-minute")
@_expected_errors
def collect_minute(market: str = typer.Option(..., help="kr | us"),
                   limit: Optional[int] = typer.Option(None, help="first N symbols only"),
                   shard: Optional[str] = typer.Option(
                       None, help="i/n: only shard i of n (run shards side by side, then one "
                                  "full run)")):
    """1-minute bars for the daily universe (resumable; waits while the daily job runs)."""
    sh = None
    if shard is not None:
        try:
            a, b = shard.split("/")
            sh = (int(a), int(b))
        except ValueError:
            raise pipeline.LabError(f"--shard {shard!r}: expected i/n, e.g. 1/3") from None
    s = pipeline.collect_minute(market, limit, sh)
    typer.echo(f"symbols {s['symbols']}, added {s['added']} | complete {s['complete']}, "
               f"not found {s['not_found']}, failed {s['failed']}")


@app.command("collect-flows")
@_expected_errors
def collect_flows(limit: Optional[int] = typer.Option(None, help="first N symbols only")):
    """Daily investor, short-selling and program-trade series of Korean stocks (resumable)."""
    from autotrade.data.collect import market_today
    from autotrade.flows import collect as flows

    client = pipeline.make_client_from_env(pipeline.token_path())
    try:
        with flows.collect_lock():
            symbols = flows.universe()[:limit]
            typer.echo(f"symbols {len(symbols)}")
            s = flows.collect(client, symbols, market_today("kr").date(),
                              progress=lambda n, o: typer.echo(
                                  f"{n}/{len(symbols)} complete {o['complete']}, "
                                  f"not found {o['not_found']}, failed {o['failed']}"))
    except flows.Busy as e:
        raise pipeline.LabError(str(e)) from None
    typer.echo(f"complete {s['complete']}, not found {s['not_found']}, failed {s['failed']}"
               + (" | stopped after repeated failures" if s["stopped"] else ""))


@app.command("flows-select")
@_expected_errors
def flows_select():
    """Flow model: run the four fixed settings on the train period and pick one."""
    from autotrade.flows import evaluate

    got = evaluate.select()
    _show(pd.DataFrame(got["variants"]))
    typer.echo(f"chosen: horizon {got['horizon']}, exit {got['exit']}")


@app.command("flows-validate")
@_expected_errors
def flows_validate():
    """Flow model: the one judgement on the valid period (cannot be repeated)."""
    from autotrade.flows import evaluate

    got = evaluate.validate()
    typer.echo("합격" if got["passed"] else "불합격")
    for name, ok in got["checks"].items():
        typer.echo(f"  {name}: {'통과' if ok else '실패'}")
    typer.echo(f"report: {evaluate.report_path()}")


@app.command("study-brackets")
@_expected_errors
def study_brackets():
    """Compare -3%/+6% exits with plain holding on the same entries (descriptive)."""
    from autotrade.study import brackets

    path = pipeline.research_root() / "study-brackets-kr.md"
    brackets.run(path)
    typer.echo(f"report: {path}")


@app.command("study-cross")
@_expected_errors
def study_cross():
    """What buying golden crosses did on the train period (descriptive)."""
    from autotrade.study import cross

    path = pipeline.research_root() / "study-cross-kr.md"
    cross.run(path)
    typer.echo(f"report: {path}")


@app.command("collect-financials")
@_expected_errors
def collect_financials():
    """Annual financial statements of Korean stocks from DART (DART_API_KEY)."""
    from autotrade.disclosure.dart import make_dart_client_from_env
    from autotrade.flows import data
    from autotrade.study import fundamentals

    s = fundamentals.collect(make_dart_client_from_env(), data.stock_symbols(),
                             progress=lambda y, n: typer.echo(f"{y}: {n} rows so far"))
    typer.echo(f"symbols {s['symbols']}, rows {s['rows']}")


@app.command("fundamentals-select")
@_expected_errors
def fundamentals_select():
    """Financial ranking: run the four fixed settings on the train period and pick one."""
    from autotrade.study import fundamentals

    got = fundamentals.select()
    _show(pd.DataFrame(got["variants"]))
    typer.echo(f"chosen: {got['setting']} (covered {got['covered']:.0%})")


@app.command("fundamentals-validate")
@_expected_errors
def fundamentals_validate():
    """Financial ranking: the one judgement on the valid period (cannot be repeated)."""
    from autotrade.study import fundamentals

    got = fundamentals.validate()
    typer.echo("합격" if got["passed"] else "불합격")
    typer.echo(f"report: {fundamentals.report_path()}")


@app.command("us-select")
@_expected_errors
def us_select():
    """US stock ranking (reference): run the four fixed settings on the train period."""
    from autotrade.study import us_stocks

    got = us_stocks.select()
    _show(pd.DataFrame(got["variants"]))
    typer.echo(f"chosen: {got['setting']}")


@app.command("us-validate")
@_expected_errors
def us_validate():
    """US stock ranking: the one judgement on the valid period (cannot be repeated)."""
    from autotrade.study import us_stocks

    got = us_stocks.validate()
    typer.echo("합격" if got["passed"] else "불합격")
    typer.echo(f"report: {us_stocks.report_path()}")


@app.command("combined-select")
@_expected_errors
def combined_select():
    """Price + flow + financial + disclosure model: choose one of two exits on train."""
    from autotrade.study import combined

    got = combined.select()
    _show(pd.DataFrame(got["variants"]))
    typer.echo(f"chosen: {got['setting']}")


@app.command("combined-validate")
@_expected_errors
def combined_validate():
    """Combined model: the one judgement on the valid period (cannot be repeated)."""
    from autotrade.study import combined

    got = combined.validate()
    typer.echo("합격" if got["passed"] else "불합격")
    typer.echo(f"report: {combined.report_path()}")


@app.command("collect-events")
@_expected_errors
def collect_events(market: str = typer.Option(..., help="kr | us"),
                   limit: Optional[int] = typer.Option(None, help="first N symbols only")):
    """Company filings (DART) for the swing universe stocks (resumable per symbol)."""
    s = pipeline.collect_events(market, limit)
    typer.echo(f"symbols {s['symbols']}, filings {s['filings']} | complete {s['complete']}, "
               f"unmapped {s['unmapped']}" + (f" | sizes {s['sizes_added']}" if "sizes_added" in s else "")
               + (f" | sizes stopped ({s['sizes_stopped']}): rerun later"
                  if s.get("sizes_stopped") else "")
               + (" | DART rate limit hit: rerun later" if s["rate_limited"] else ""))


@app.command("v5-record")
@_expected_errors
def v5_record():
    """Record the V5 variant's top 10 beside the original score's (record only: no order, no
    account, no AI input reads it). Once per scored day; run after `lab bot score`."""
    from autotrade.bot import v5shadow
    from autotrade.bot.score import NotReady

    try:
        out = v5shadow.record()
    except NotReady as e:
        _fail(str(e))
    typer.echo(f"{out['asof']}: {'기록함' if out['status'] == 'recorded' else '이미 기록돼 있어 건너뜀'}")


@app.command("v5-report")
@_expected_errors
def v5_report():
    """V5 vs original top 10: 20-day excess return, once 20 trading days have passed."""
    from autotrade.bot import v5shadow

    typer.echo(v5shadow.report())


@app.command("v6-record")
@_expected_errors
def v6_record(backfill: bool = typer.Option(False, "--backfill",
                                            help="also record stored score days not yet recorded")):
    """Record the V6 variant's top 10 (market state + sector inputs) beside the original score's
    (record only: no order, no account, no AI input reads it). Once per scored day; run after
    `lab bot score`."""
    from autotrade.bot import v6shadow
    from autotrade.bot.score import NotReady

    if backfill:
        for out in v6shadow.backfill():
            typer.echo(f"{out['asof']}: {out['status']}")
        return
    try:
        out = v6shadow.record()
    except NotReady as e:
        _fail(str(e))
    typer.echo(f"{out['asof']}: {'기록함' if out['status'] == 'recorded' else '이미 기록돼 있어 건너뜀'}")


@app.command("v6-report")
@_expected_errors
def v6_report():
    """V6 vs original top 10: 20-day excess return, once 20 trading days have passed."""
    from autotrade.bot import v6shadow

    typer.echo(v6shadow.report())


@app.command("weekly")
@_expected_errors
def weekly_report():
    """Weekly scorecard of the AI paper accounts beside KODEX200 (read only). Prints it and
    writes data/logs/weekly-DATE.txt and weekly-latest.txt."""
    from autotrade.bot import weekly

    today = datetime.now(ZoneInfo("Asia/Seoul")).date()
    path = weekly.write(today)
    typer.echo(path.read_text(encoding="utf-8"))


@app.command("filings-read")
@_expected_errors
def filings_read(limit: int = typer.Option(300, help="most filings read in one run")):
    """Record what Claude makes of each new DART filing (record only: nothing trades).
    Exit 0 = all read; 2 = some failed or left over (asked again next hour)."""
    import pandas as pd

    from autotrade.disclosure import reader
    from autotrade.disclosure import store as events_store
    from autotrade.disclosure.dart import make_dart_client_from_env

    path = events_store.filings_path("kr")
    if not path.exists():
        raise pipeline.LabError("no filings stored: run `lab collect-events --market kr`")
    filings = pd.read_parquet(path)
    directory = reader.reads_dir()
    got = reader.read_new(filings, make_dart_client_from_env(), directory,
                          reader.start_day(directory, filings), limit=limit)
    typer.echo(f"read {got['read']}, failed {got['failed']}, left {got['left']}")
    if got["failed"] or got["left"]:
        raise typer.Exit(2)


@app.command()
@_expected_errors
def events(market: str = typer.Option(..., help="kr | us"),
           unmatched: int = typer.Option(20, help="show the N most frequent unmatched titles")):
    """Classified filings: events by year, target coverage, frequent unmatched titles."""
    r = pipeline.events_report(market, unmatched)
    typer.echo(f"filings {r['filings']}, events {r['events']} (repeats dropped), corrections "
               f"{r['corrections']}, unmatched {r['unmatched_total']}")
    if len(r["counts"]):
        _show(r["counts"].rename_axis(columns=None).reset_index())
    t = r["targets"]
    if t:
        dt = t.get("delisted_targets", 0)
        cov = f"{t.get('delisted_mapped', 0) / dt:.2f}" if dt else "n/a"
        lbl = "delisted" if market == "kr" else "ticker->CIK mapping"
        typer.echo(f"targets {t.get('targets', 0)}, mapped {t.get('mapped', 0)}, incomplete "
                   f"{r['incomplete']} | {lbl} {dt}, mapped {t.get('delisted_mapped', 0)} "
                   f"(coverage {cov})")
    else:
        typer.echo("targets: none recorded (run `lab collect-events`)")
    if r["unmatched"]:
        typer.echo(f"top {len(r['unmatched'])} unmatched:")
        for title, n in r["unmatched"]:
            typer.echo(f"  {n:6d}  {title}")


@app.command()
@_expected_errors
def collect(market: str = typer.Option(..., help="kr | us"),
            since: Optional[str] = typer.Option(None, help="YYYY-MM-DD (default swing_start - warmup_days)"),
            limit: Optional[int] = typer.Option(None, help="first N symbols only")):
    """Instrument meta -> incremental daily bars -> (kr) delisted supplement -> quality."""
    s = pipeline.collect(market, _date(since), limit)
    line = (f"symbols {s['symbols']}, rows added {s['rows_added']} | clean {s['clean']}, "
            f"issues {s['issues']}, warnings {s['warnings']}, missing {s['missing']}")
    failed = [f.split(":")[0] for f in s.get("failed", [])]
    if failed:
        shown = ", ".join(failed[:10]) + (", ..." if len(failed) > 10 else "")
        line += f" | failed {len(failed)} ({shown})"
    dropped = s.get("calendar_dropped", [])
    if dropped:
        shown = ", ".join(dropped[:10]) + (", ..." if len(dropped) > 10 else "")
        line += f" | calendar dropped {len(dropped)} ({shown})"
    if "krx_applied" in s:
        line += (f" | krx overlay applied {s['krx_applied']}, mismatch {s['krx_mismatch']}, "
                 f"empty {s['krx_empty']}, failed {s['krx_failed']}")
    if "delisted_fetched" in s:
        line += (f" | delisted fetched {s['delisted_fetched']}, empty {s['delisted_empty']}, "
                 f"failed {s['delisted_failed']}, skipped {s['delisted_skipped']}")
    typer.echo(line)


@app.command()
@_expected_errors
def universe(market: str = typer.Option(..., help="kr | us"),
             pocket: str = typer.Option("swing"),
             scenario: str = typer.Option("paper", help="paper | real"),
             date_: str = typer.Option(..., "--date", help="YYYY-MM-DD")):
    """Print the eligible symbols of one trading day."""
    syms = pipeline.universe(market, pocket, scenario, _date(date_))
    typer.echo(" ".join(syms))
    typer.echo(f"({len(syms)} symbols)")


@app.command()
@_expected_errors
def screen(pocket: str = typer.Option("swing"), market: str = typer.Option(..., help="kr | us"),
           family: str = typer.Option(
               "all", help="family name, all (price families) or events (filing families)")):
    """Screen rule families on the train period (fixed amount)."""
    df = pipeline.screen(pocket, market, family)
    _show(df[["rule_id", "n_trades", "mean_net_r", "t_stat", "profit_factor", "win_rate",
              "sum_net_return", "n_data_end", "params"]])


@app.command()
@_expected_errors
def validate(pocket: str = typer.Option("swing"),
             market: str = typer.Option(..., help="kr | us"),
             top: int = typer.Option(10, help="screened candidates to validate")):
    """Valid-period segment stability + paper portfolio on the valid period, PBO,
    recommendations."""
    res = pipeline.validate(pocket, market, top)
    _show(res.table)
    typer.echo("valid_net_pnl = 원화(KRW)")
    typer.echo(f"valid_segments_positive = 검증 기간 구간 안정성: 검증 기간 "
               f"{pipeline.VALID_SEGMENTS}개 구간 중 순수익 > 0인 구간 수")
    typer.echo(f"PBO = {res.pbo:.3f} over {res.n_pool} candidates (all screened rules with "
               f">= {pipeline.MIN_TRAIN_TRADES} train trades; --top only limits the list above)")
    if "valid_positive_day_share" in res.table.columns:
        typer.echo("valid_positive_day_share = share of days with return > 0 among the days "
                   "with at least one trade; valid_worst_day = worst daily return")
    if res.benchmark:
        typer.echo(f"benchmark {res.benchmark} buy-and-hold over the valid period: "
                   f"{res.benchmark_return:+.1%} (a rule needs valid_return above it)")
    typer.echo("recommended for verify --final: "
               + (", ".join(res.recommended) if res.recommended else "(none)"))


@app.command()
@_expected_errors
def verify(final: bool = typer.Option(False, "--final",
                                      help="open the sealed period (once per rule)"),
           pocket: str = typer.Option("swing"), market: str = typer.Option(..., help="kr | us"),
           rule_id: str = typer.Option(..., help="rule id from lab validate")):
    """Sealed-period verdict in NautilusTrader for both capital scenarios -> rule card."""
    if not final:
        typer.echo("error: verify reads the sealed period and needs --final "
                   "(the seal opens once per rule)", err=True)
        raise typer.Exit(2)
    card, md, _ = pipeline.verify_final(pocket, market, rule_id)
    for scen, d in card.scenarios.items():
        m = d["metrics"]
        typer.echo(f"{scen}: {'PASS' if d['passed'] else 'FAIL'} trades {m['n_trades']} "
                   f"dsr {m['dsr']:.3f} failed {', '.join(d['failed']) or '-'}")
    for k, v in card.verdict.items():
        typer.echo(f"{k}: {'예' if v else '아니오'}")
    typer.echo(f"rule card: {md}")


@app.command()
@_expected_errors
def periods(pocket: str = typer.Option("swing"),
            market: str = typer.Option(..., help="kr | us"),
            new_cycle: bool = typer.Option(False, "--new-cycle",
                                           help="start a re-validation cycle (spec 7.9)")):
    """Show the persisted train / valid / sealed periods (or start a new cycle)."""
    out = pipeline.periods(pocket, market, new_cycle)
    rec = out["record"]
    if new_cycle:
        typer.echo(f"started cycle {rec.cycle}")
    for name in ("train", "valid", "sealed"):
        a, b = getattr(rec.periods, name)
        typer.echo(f"{name:7s} {a} ~ {b}")
    typer.echo(f"data cutoff {rec.data_cutoff} | cycle {rec.cycle} | validate runs "
               f"{rec.validate_runs} | created {rec.created_at}")
    for h in rec.history:
        typer.echo(f"earlier sealed {h[0]} ~ {h[1]} (cutoff {h[2]})")
    for t in out["tickets"]:
        typer.echo(f"opened: {t.rule_id} cycle {t.cycle} sealed "
                   f"{t.sealed_start or '?'} ~ {t.sealed_end or '?'} at {t.opened_at}")
    typer.echo(f"file: {out['path']}")


@app.command()
@_expected_errors
def report(pocket: str = typer.Option("swing"), market: str = typer.Option(..., help="kr | us")):
    """Write the leaderboard for one pocket x market."""
    typer.echo(f"leaderboard: {pipeline.report(pocket, market)}")


@app.command("forward-register")
@_expected_errors
def forward_register(pocket: str = typer.Option("swing"),
                     market: str = typer.Option(..., help="kr | us")):
    """Freeze the latest validate's recommended rules for a forward (paper) test from today."""
    from autotrade import forward as fw
    rec = fw.register(pocket, market)
    typer.echo(f"forward test {pocket}/{market} from {rec['start']}: "
               + ", ".join(r["rule_id"] for r in rec["rules"])
               + f" | paper {rec['capital_krw']:,} KRW each, benchmark {rec['benchmark']}")


@app.command()
@_expected_errors
def forward(pocket: str = typer.Option("swing"), market: str = typer.Option(..., help="kr | us")):
    """Score the frozen forward-test rules on the days since registration."""
    from autotrade import forward as fw
    res = fw.run(pocket, market)
    start = res.record["start"]
    if res.last_date is None:
        typer.echo(f"forward {pocket}/{market}: no trading day since {start} stored yet "
                   f"(run `lab collect --market {market}`)")
        return
    bench = res.record.get("benchmark")
    typer.echo(f"forward {pocket}/{market}: {start} ~ {res.last_date.date()} "
               f"({len(next(iter(r['equity'] for r in res.rules)))} trading days)")
    _show(pd.DataFrame([{
        "rule_id": r["rule_id"], "return": f"{r['return']:+.2%}",
        "vs_benchmark": f"{r['return'] - res.benchmark_return:+.2%}",
        "closed_trades": r["n_closed"],
        "holding": ", ".join(r["holdings"]["symbol"]) or "-"} for r in res.rules]))
    typer.echo(f"benchmark {bench} buy-and-hold: {res.benchmark_return:+.2%}")
    months = pd.DataFrame({r["rule_id"]: r["monthly"] for r in res.rules})
    months[f"benchmark {bench}"] = res.benchmark_monthly
    typer.echo("monthly returns:")
    _show(months.map(lambda v: f"{v:+.2%}" if pd.notna(v) else "-").reset_index(
        names="month").astype(str))


@app.command()
@_expected_errors
def journal(memo: str = typer.Argument(..., help="note to append")):
    """Append a timestamped note to research/journal/YYYY-MM-DD.md."""
    typer.echo(f"journal: {pipeline.journal(memo, datetime.now())}")


# ---------------------------------------------------------------- alloc pocket
alloc_app = typer.Typer(no_args_is_help=True,
                        help="Volatility-target asset allocation (train exploration, valid run).")
app.add_typer(alloc_app, name="alloc")


def _pass_text(v) -> str:
    """A pass criterion: None is unknown, never a pass."""
    if v is None or (isinstance(v, float) and v != v):
        return "unknown"
    return "yes" if bool(v) else "no"


def _show3(df: pd.DataFrame) -> None:
    with pd.option_context("display.max_rows", None, "display.max_columns", None,
                           "display.width", 400):
        typer.echo(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def _upper_tol_option(v: str | None) -> float | None:
    """--upper-tol: a number > 1 or "inf" (no check)."""
    if v is None:
        return None
    try:
        u = float(v)
    except ValueError:
        raise typer.BadParameter(f"expected a number > 1 or inf, got {v!r}") from None
    if not u > 1:
        raise typer.BadParameter(f"must be > 1 (or inf), got {v!r}")
    return u


def _upper_tol_text(u: float, source: str, market: str) -> str:
    where = {"arg": "--upper-tol", "config": f"config/alloc/{market}.yaml",
             "unset": "not chosen yet"}[source]
    return f"upper_tol: {u:g} ({where})"


def _alloc_display(df: pd.DataFrame) -> pd.DataFrame:
    alloc = df.copy()
    alloc[["model", "method"]] = alloc[["model", "method"]].fillna("-")
    for c in [c for c in alloc.columns if c.startswith("pass_")]:
        alloc[c] = alloc[c].map(_pass_text)
    return alloc


@alloc_app.command("forecast")
@_expected_errors
def alloc_forecast(market: str = typer.Option(..., help="us"),
                   upper_tol: str | None = typer.Option(
                       None, "--upper-tol", callback=_upper_tol_option,
                       help="rule A upper tolerance U to explore on train (> 1 or inf; "
                            "default: config upper_tol, else inf = no check)"),
                   source: str = typer.Option(
                       "toss", "--source",
                       help="toss (stored Toss data) or yahoo (public reproduction: no keys "
                            "or data/ needed, never used for decisions)")):
    """Forecast, calibrate and backtest every setting on the swing train period (nothing is
    written to research/)."""
    from autotrade.alloc.run import train_run
    out = train_run(market, progress=lambda m: typer.echo(m, err=True), upper_tol=upper_tol,
                    source=source)
    t0, t1 = out["train"]
    if out["source"] == "yahoo":
        skipped = out["skipped_symbols"]
        typer.echo("source: yahoo - reproduction only, not used for decisions; the stocks are "
                   "a fixed list of current large caps (survivorship bias); assumed "
                   f"commission {out['commission_rate']:g} per side")
        typer.echo(f"skipped symbols ({len(skipped)}): {', '.join(skipped) or '-'}")
        partial = [f"{s} ({why})" for s, why in out["incomplete_symbols"].items()]
        typer.echo(f"incomplete symbols ({len(partial)}): {', '.join(partial) or '-'}")
    typer.echo(f"alloc {market}: train {t0} ~ {t1} | {out['n_anchors']} anchors "
               f"(+{out['n_warmup_anchors']} warm-up anchors: fit / score history only) | "
               f"{out['n_symbols']} symbols")
    typer.echo(_upper_tol_text(out["upper_tol"], out["upper_tol_source"], market)
               + " | rule A: weights from the point forecast, calibrated upper as the check; "
                 "check_bind_share = share of train anchors where the check cut the scale")
    typer.echo("forecast (unprefixed = with_stocks pool, etf_ = ETFs only; train anchors):")
    _show3(out["forecast"])
    alloc = _alloc_display(out["alloc"])
    typer.echo("alloc (pass_* against SPY and the same model's raw `none`; unknown = not "
               "decidable, not a pass; candidate = calibrated setting - the `none` rows and "
               "the baselines are comparison rows only, so their pass_all is unknown):")
    _show3(alloc)
    typer.echo(f"closed_out total over all runs (spy / 6040 counted once): "
               f"{out['closed_out_total']}")
    by = ", ".join(f"{m} {n}" for m, n in out["fallbacks_by_model"].items())
    typer.echo(f"fallbacks (stand-in rows; all train-anchor forecast rows incl. out-of-set "
               f"stocks): {out['fallbacks']} ({by})")
    miss = out["missing_dividends"]
    typer.echo(f"missing dividends ({len(miss)}): {', '.join(miss) or '-'}")
    nh = out["no_dividend_history"]
    typer.echo(f"no dividend history ({len(nh)}; never paid or a silent yfinance failure, "
               f"not cached): {', '.join(nh) or '-'}")
    typer.echo("regime h is chosen in-sample on the train period (per variant, on that "
               "variant's rows only); the z standardization statistics are in-sample on the "
               "train period too:")
    for sid, attrs in out["regime"].items():
        typer.echo(f"{sid}: regime_h {attrs['regime_h']} | regime_twc_rows "
                   f"{attrs['regime_twc_rows']} | regime_twc_rows_by_h "
                   f"{attrs['regime_twc_rows_by_h']}")


@alloc_app.command("validate")
@_expected_errors
def alloc_validate(market: str = typer.Option(..., help="us")):
    """Run every setting once on the valid period with the train-frozen choices (regime h,
    z statistics, config upper_tol), PBO and recommendations; bumps validate_runs and
    appends one experiment-log row per setting x variant (only when the run succeeds)."""
    from autotrade.alloc import run as alloc_run
    out = alloc_run.validate_run(market, progress=lambda m: typer.echo(m, err=True))
    (t0, t1), (v0, v1) = out["train"], out["valid"]
    typer.echo(f"alloc {market}: valid {v0} ~ {v1} | {out['n_anchors']} valid anchors "
               f"(+{out['n_warmup_anchors']} warm-up / train anchors: fit / score history "
               f"only) | {out['n_symbols']} symbols | frozen on train {t0} ~ {t1}")
    typer.echo(_upper_tol_text(out["upper_tol"], "config", market)
               + " | rule A; check_bind_share = share of valid anchors where the check cut "
                 "the scale")
    typer.echo("forecast (unprefixed = with_stocks pool, etf_ = ETFs only; valid anchors):")
    _show3(out["forecast"])
    typer.echo("alloc (valid period; pass_* against SPY and the same model's raw `none`; "
               "unknown = not decidable, not a pass; pbo = its variant's PBO on candidate "
               "rows):")
    _show3(_alloc_display(out["alloc"]))
    typer.echo(f"closed_out total over all runs (spy / 6040 counted once): "
               f"{out['closed_out_total']}")
    by = ", ".join(f"{m} {n}" for m, n in out["fallbacks_by_model"].items())
    typer.echo(f"fallbacks (stand-in rows, valid anchors): {out['fallbacks']} ({by})")
    miss = out["missing_dividends"]
    typer.echo(f"missing dividends (frozen-train + valid stages, {len(miss)}): "
               f"{', '.join(miss) or '-'}")
    nh = out["no_dividend_history"]
    typer.echo(f"no dividend history (frozen-train + valid stages, {len(nh)}; never paid or "
               f"a silent yfinance failure, not cached): {', '.join(nh) or '-'}")
    typer.echo("regime h and z statistics are frozen from the train period (train_run's "
               "choice per variant, fit_end = train end):")
    for sid, by_v in out["regime"].items():
        typer.echo(f"{sid}: " + ", ".join(f"{v} h={d['h']:g}" for v, d in by_v.items()))
    pbo = out["pbo"]
    typer.echo(f"PBO with_stocks: {pbo['with_stocks']:.3f} (decision; max "
               f"{out['pbo_max']:g}) | etf_only: {pbo['etf_only']:.3f} (reported only) | "
               f"weekly net returns, nan = fewer than {alloc_run.MIN_PBO_WEEKS} weeks")
    rec = out["recommended"]
    typer.echo("recommended (with_stocks, pass_all, by valid Sharpe, at most 3): "
               + (", ".join(rec) if rec else "(none)"))
    typer.echo(f"validate_runs: {out['validate_runs']} | logged {out['n_log_rows']} rows "
               f"(stage alloc_validate; each with its variant's spy_* / b6040_* baseline "
               f"metrics)")
    typer.echo("next: `lab alloc verify --final --market <m> --setting <id> "
               "--i-confirm-opening-the-seal` opens the sealed period once and for all for "
               "one recommended setting - only after the user confirmed it.")


@alloc_app.command("verify")
@_expected_errors
def alloc_verify(final: bool = typer.Option(False, "--final",
                                            help="open the sealed period (once per setting)"),
                 market: str = typer.Option(..., help="us"),
                 setting: str = typer.Option(..., help="recommended setting model|method|alpha"),
                 confirm: bool = typer.Option(
                     False, "--i-confirm-opening-the-seal",
                     help="records that the user confirmed opening the seal (irreversible)")):
    """Open the sealed period for one setting recommended by the latest `alloc validate`
    run (at most 3 settings per market, never twice), evaluate it there, log 2 `final` rows
    and write the metrics-only card. Irreversible: needs --i-confirm-opening-the-seal."""
    if not final:
        typer.echo("error: alloc verify reads the sealed period and needs --final (the seal "
                   "opens once per setting)", err=True)
        raise typer.Exit(1)
    if not confirm:
        typer.echo("error: opening the sealed period is irreversible: confirm with the user "
                   "first, then pass --i-confirm-opening-the-seal (nothing was opened)",
                   err=True)
        raise typer.Exit(1)
    from autotrade.alloc import final as alloc_final
    try:
        out = alloc_final.verify_final(market, setting,
                                       progress=lambda m: typer.echo(m, err=True))
    except alloc_final.SealOpenedInterrupt as e:
        typer.echo(f"error: {e}", err=True)
        raise                                    # still an interrupt: the command aborts
    t, (s0, s1) = out["ticket"], out["sealed"]
    typer.echo(f"seal opened: alloc/{market} {out['rule_id']} ({out['setting']}) at "
               f"{t.opened_at} | sealed {s0} ~ {s1} | tickets remaining for alloc/{market} "
               f"(cycle {t.cycle}): {out['tickets_remaining']}")
    typer.echo(f"upper_tol: {out['upper_tol']:g} | {out['n_anchors']} sealed anchors | "
               "pass_* against SPY and the none twin, same variant")
    _show3(_alloc_display(out["alloc"]))
    typer.echo(f"verdict (with_stocks pass_all): {'PASS' if out['passed'] else 'FAIL'} | "
               f"logged {out['n_log_rows']} rows (stage final)")
    typer.echo(f"card: {out['card_path']}")


@alloc_app.command("report")
@_expected_errors
def alloc_report(market: str = typer.Option(..., help="us")):
    """Write research/alloc-report-<market>.md (metrics only) from the experiments log: the
    latest `alloc validate` run, any `final` rows and the study's limits."""
    from autotrade.alloc import report
    typer.echo(f"report: {report.write_report(market)}")


forward_app = typer.Typer(no_args_is_help=True,
                          help="Paper forward test of the settings that passed verify --final.")
alloc_app.add_typer(forward_app, name="forward")


@forward_app.command("register")
@_expected_errors
def alloc_forward_register(market: str = typer.Option(..., help="us")):
    """Freeze every setting with a passed `final` row for a paper forward test from today
    (once per market)."""
    from autotrade.alloc import forward as alloc_forward
    rec = alloc_forward.register(market, progress=lambda m: typer.echo(m, err=True))
    for line in rec["notice"]:
        typer.echo(line)
    typer.echo(f"forward test alloc/{market} from {rec['start']}: "
               + ", ".join(f"{s['setting']} ({s['rule_id']})" for s in rec["settings"])
               + f" | upper_tol {rec['upper_tol']:g} | paper {rec['capital_krw']:,.0f} KRW = "
                 f"{rec['local']['capital']:,.2f} USD each, benchmark {rec['benchmark']}")


@forward_app.command("run")
@_expected_errors
def alloc_forward_run(market: str = typer.Option(..., help="us")):
    """Score the registered settings from the start to the latest stored bar (paper; prints
    only, writes nothing to research/)."""
    from autotrade.alloc import forward as alloc_forward
    out = alloc_forward.run(market, progress=lambda m: typer.echo(m, err=True))
    start, last = out["start"], out["last_bar"]
    last = "-" if last is None else str(last.date())
    if out["message"]:
        typer.echo(f"alloc forward {market}: {out['message']} (start {start}, latest stored "
                   f"bar {last}; run `lab collect --market {market}`)")
        return
    typer.echo(f"alloc forward {market}: {start} ~ {last} | {out['n_weeks']} filled weeks | "
               f"paper {out['capital']:,.2f} USD each, net of costs")
    rows = []
    for s in out["settings"]:
        for variant, d in (("with_stocks", s), ("etf_only", s["etf_only"])):
            rows.append({"setting": s["setting"], "variant": variant,
                         "equity": f"{d['equity'].iloc[-1]:,.2f}", **d["metrics"]})
    rows.append({"setting": "SPY", "variant": "buy-and-hold",
                 "equity": f"{out['spy_equity'].iloc[-1]:,.2f}", **out["spy_metrics"]})
    _show3(pd.DataFrame(rows))
    typer.echo("exceed_rate = share of the n_complete_weeks weeks (all 5 days stored) whose "
               "realized vol exceeded the target; vol and sharpe are annualized")
    miss = out["missing_dividends"]
    typer.echo(f"dividend refresh failed ({len(miss)}; cached history used where there is "
               f"one): {', '.join(miss) or '-'}")


# ---------------------------------------------------------------- web app
web_app = typer.Typer(no_args_is_help=True,
                      help="Web app: read-only account dashboard and paper trading (this "
                           "Mac only).")
app.add_typer(web_app, name="app")

APP_HOST = "127.0.0.1"          # never another address: phones come in through Tailscale
APP_LIMITS = {"timeout": 10.0, "max_attempts": 2, "max_retry_wait": 10.0}
APP_FIRST_WAIT_S = 15.0         # the longest the first page waits for the account


def _fail(message: str) -> None:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(1)


@web_app.command("set-password")
def app_set_password(mode: str = typer.Option("paper", help="paper (default) or live")):
    """Set the dashboard password (asked twice, never shown). Ends existing sessions and lifts
    a login lock of the running server at once. The paper and the live app each have their own."""
    _use_mode(mode)
    from autotrade.app import security

    first = typer.prompt("새 비밀번호 (8자 이상)", hide_input=True)
    if typer.prompt("한 번 더 입력해 주십시오", hide_input=True) != first:
        _fail("두 비밀번호가 서로 다릅니다")
    try:
        security.set_password(first)
    except ValueError as e:
        _fail(str(e))
    typer.echo("비밀번호를 저장했습니다. 다시 로그인해 주십시오 (모든 기기, 로그인 잠금도 풀렸습니다)")


@web_app.command("set-pin")
def app_set_pin(mode: str = typer.Option("live", help="only the live app has a PIN")):
    """Set the live app's 6-digit PIN (asked twice, never shown). It is asked when live
    trading is switched on, when limits change and on every real order."""
    if mode != "live":
        _fail("PIN은 실전 앱에만 있습니다 (--mode live)")
    _use_mode(mode)
    from autotrade.app.live import pin

    first = typer.prompt("새 PIN (숫자 6자리)", hide_input=True)
    if typer.prompt("한 번 더 입력해 주십시오", hide_input=True) != first:
        _fail("두 PIN이 서로 다릅니다")
    try:
        pin.set_pin(first)
    except ValueError as e:
        _fail(str(e))
    typer.echo("PIN을 저장했습니다 (틀린 횟수 잠금도 풀렸습니다)")


LIVE_NOT_CONNECTED = ("실전 주문 엔진을 시작하지 못했습니다. 보기 전용이며 주문은 받지 않습니다")
LIVE_START_CASH = 1_000_000_000      # symbolic: the real limits, not this, bound what is bought


def _use_mode(mode: str) -> None:
    """Make this process the paper or the live app before anything reads a path. The live app
    has its own folder (own password, limits, stop flag) and shares nothing with the paper one."""
    from autotrade.data.store import MODES

    if mode not in MODES:
        _fail(f"--mode는 {' 또는 '.join(MODES)} 중 하나여야 합니다")
    os.environ["AUTOTRADE_MODE"] = mode


@web_app.command("run")
def app_run(port: Optional[int] = typer.Option(None, min=1, max=65535,
                                                help="default 8765 (both, paper), 8766 (live)"),
            mode: str = typer.Option("both", help="both (default): paper at /, live at /live; "
                                                  "or paper / live alone")):
    """Serve the dashboard on 127.0.0.1. Normally one server carries both apps: the paper app
    at `/` and the real-order app at `/live/` (own password, PIN, ledger, limits, stop flag and
    engine; the AI paper accounts and the auto rules belong to the paper app only)."""
    import threading

    import uvicorn

    if mode not in ("both", "paper", "live"):
        _fail("--mode는 both, paper, live 중 하나여야 합니다")
    if mode != "both":
        _use_mode(mode)
    if port is None:
        port = 8766 if mode == "live" else 8765

    from autotrade.app import account, security
    from autotrade.app.dual import DualApp
    from autotrade.app.web import create_app
    from autotrade.data.store import use_mode

    modes = ("paper", "live") if mode == "both" else (mode,)
    for m in modes:
        with use_mode(m):
            if not security.has_password():
                if m == "live" and mode == "both":
                    typer.echo("[실전] 비밀번호가 없어 /live 로그인은 `uv run lab app set-password "
                               "--mode live` 뒤에 가능합니다")
                    continue
                _fail("비밀번호가 없습니다. 먼저 "
                      f"`uv run lab app set-password{' --mode live' if m == 'live' else ''}`를 "
                      "실행해 주십시오")
    try:
        # the daily jobs' token cache and lock: a second token would revoke theirs
        client = pipeline.make_client_from_env(pipeline.token_path(), **APP_LIMITS)
    except ValueError as e:                      # names the variable, not its value
        _fail(str(e))
    except RuntimeError as e:
        _fail(f"토스 설정이 없습니다. .env 파일을 확인해 주십시오 ({e})")

    # one real account, one look at it: both apps read the same snapshot (the fetch does not
    # depend on the mode), so a `both` run asks Toss once, not twice
    shared_cache = account.AccountCache(
        lambda: account.fetch_snapshot(client, datetime.now(account.KST).date()),
        first_wait=APP_FIRST_WAIT_S)

    apps, stops, threads, engines = {}, [], [], []
    for m in modes:
        with use_mode(m):
            if m == "live":
                engine, note, stop_event, thread = _start_live_engine(client)
                seller = _start_auto_sell(engine, stop_event, "live")
                buyer = _start_auto_buy(engine, stop_event, "live")
                follower = _start_ai_mirror(engine, stop_event)
                ai = None                       # the AI paper accounts are paper only
            else:
                engine, note, stop_event, thread = _start_paper_engine(client)
                seller = _start_auto_sell(engine, stop_event)
                buyer = _start_auto_buy(engine, stop_event)
                follower = None
                ai = _start_ai(engine, stop_event)
            if note:
                typer.echo(f"[{'실전' if m == 'live' else '모의'}] {note}")
            apps[m] = create_app(shared_cache, client, engine=engine, engine_note=note,
                                 auto=seller, buyer=buyer, ai=ai, mirror=follower, mode=m)
        stops.append(stop_event)
        threads.append(thread)
        engines.append(engine)
    root = DualApp(apps["paper"], apps["live"]) if mode == "both" else apps[modes[0]]
    where = {"both": "모의(/) + 실전(/live)", "paper": "모의", "live": "실전"}[mode]
    typer.echo(f"http://{APP_HOST}:{port} 에서 실행합니다 [{where}] (종료: Ctrl+C)")
    try:
        uvicorn.run(root, host=APP_HOST, port=port, access_log=False, server_header=False,
                    ws="none")
    finally:
        for ev in stops:
            ev.set()
        for t in threads:
            if t is not None:
                t.join(timeout=30)
        _join_workers()
        for e in engines:
            if e is not None:
                e.release()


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


# ---------------------------------------------------------------- paper trading, Mac only
CLI_STOP_REASON = "Mac에서 비상 정지를 켰습니다"
RESUME_WORD = "해제"
STOP_APP_HINT = ("앱이 켜져 있어 초기화하지 않았습니다. 먼저 앱을 끄십시오.\n"
                 "  자동 실행: launchctl bootout gui/$(id -u)/com.autotrade.app\n"
                 "  직접 실행: 그 터미널 창에서 Ctrl+C\n"
                 "초기화한 뒤 다시 켜기: launchctl bootstrap gui/$(id -u) "
                 "~/Library/LaunchAgents/com.autotrade.app.plist")


def _stop_modes(mode: str) -> tuple[str, ...]:
    if mode not in ("both", "paper", "live"):
        _fail("--mode는 both, paper, live 중 하나여야 합니다")
    return ("paper", "live") if mode == "both" else (mode,)


@app.command("health")
def health_report(port: int = typer.Option(8765, min=1, max=65535, help="the app's port")):
    """One screen: is the app answering, the emergency stops, how fresh the log and the daily
    run are, which AI accounts are on. Reads only; exit 1 when something failed."""
    from autotrade import health

    lines = health.run(url=f"http://127.0.0.1:{port}/healthz")
    for level, text in lines:
        typer.echo(f"[{ {'ok': ' 정상', 'warn': ' 주의', 'fail': ' 실패'}[level] }] {text}")
    if any(level == "fail" for level, _ in lines):
        raise typer.Exit(1)


@web_app.command("mirror-status")
def app_mirror_status():
    """The real account against the AI follower: each account's mode, how far behind the AI
    ledger it is, the shares it holds for the AIs, and its last lines. Reads only."""
    from autotrade.app.live import mirror
    from autotrade.data.store import use_mode

    with use_mode("live"):
        current, why = mirror.load(mirror.default_path())
        if why:
            typer.echo(f"설정 문제: {why}")
        lag = mirror.lag(current)
        for a in mirror.MIRRORED:
            mode = current.modes.get(a, "off")
            typer.echo(f"{a}: {mode}" + (f" · AI 장부보다 {lag[a]}건 뒤" if a in lag else ""))
        for sym, qty in sorted(current.qty.items()):
            typer.echo(f"  {sym} {qty}주 ({', '.join(current.owners.get(sym, ())) or '-'})")
        if not current.qty:
            typer.echo("  따라하기로 산 보유가 없습니다")


@web_app.command("stop")
def app_stop(mode: str = typer.Option("both", help="both (default), paper or live: which "
                                                   "app's emergency stop to turn on")):
    """Emergency stop: block new buys (app running or not). Paper: also cancel open paper buys
    and switch the AI accounts off. Live: the flag only (open buys at Toss are checked in the
    Toss app). Protective sells stay. Nothing is sold."""
    from autotrade.app.paper import control
    from autotrade.app.paper.ledger import Ledger, LedgerError
    from autotrade.data.store import use_mode

    for m in _stop_modes(mode):
        try:
            with use_mode(m):
                control.engage_stop(CLI_STOP_REASON)
        except OSError as e:
            _fail(f"{m} 비상 정지를 켜지 못했습니다({type(e).__name__})")
    if "live" in _stop_modes(mode):
        typer.echo("실전 비상 정지를 켰습니다. 토스의 미체결 주문은 토스 앱에서 직접 확인해 주십시오.")
    if "paper" not in _stop_modes(mode):
        typer.echo("해제: uv run lab app resume --mode live")
        return
    from autotrade.bot import account as ai_account

    try:
        ai_account.switch_off_all()    # a running app also does this on its next step
    except OSError as e:
        typer.echo(f"AI 계좌 스위치를 끄지 못했습니다({type(e).__name__})", err=True)
    canceled: list[str] = []

    def cancels(state):
        canceled[:] = [o.id for o in state.open_orders("BUY")]
        return [{"type": "order_canceled", "order_id": i, "reason": "canceled"}
                for i in canceled]
    try:
        with use_mode("paper"):
            ledger = Ledger()
            if ledger.state().open_orders("BUY"):   # nothing open: nothing is written
                ledger.transact(cancels)            # safe beside a running app (file lock)
    except (LedgerError, OSError) as e:
        _fail(f"정지는 켰지만 미체결 모의 매수를 취소하지 못했습니다: {e}")
    typer.echo(f"비상 정지를 켰습니다. 미체결 모의 매수 {len(canceled)}건을 취소했습니다.")
    typer.echo("보호 매도(손절·익절)는 남겨 두었고, 보유분은 팔지 않았습니다.")
    typer.echo("해제: uv run lab app resume --mode paper|live")


@web_app.command("resume")
def app_resume(mode: Optional[str] = typer.Option(
        None, help="paper or live: which app's stop to release (needed when both are on)")):
    """Release an emergency stop (asks to type 해제). Only on this Mac. One app at a time."""
    from autotrade.app.paper import control
    from autotrade.data.store import use_mode

    stopped = []
    for m in ("paper", "live"):
        with use_mode(m):
            if control.stop_info() is not None:
                stopped.append(m)
    if mode is None:
        if len(stopped) > 1:
            _fail("모의와 실전이 모두 정지 중입니다. --mode paper 또는 --mode live로 하나를 "
                  "골라 주십시오")
        mode = stopped[0] if stopped else "paper"
    elif mode not in ("paper", "live"):
        _fail("--mode는 paper 또는 live 중 하나여야 합니다")
    with use_mode(mode):
        info = control.stop_info()
    if info is None:
        typer.echo("비상 정지 상태가 아닙니다")
        return
    typer.echo(f"{mode} 비상 정지 중입니다: {info['reason']}")
    answer = typer.prompt(f"해제하려면 {RESUME_WORD} 라고 입력해 주십시오", default="",
                          show_default=False)
    if answer.strip() != RESUME_WORD:
        _fail("해제하지 않았습니다. 정지는 그대로입니다")
    try:
        with use_mode(mode):
            if mode == "paper":
                from autotrade.app.paper import auto_buy
                from autotrade.bot import account as ai_account

                ai_account.switch_off_all()
                auto_buy.switch_off()      # releasing the stop never restarts the buying
            control.release_stop()
    except OSError as e:
        _fail(f"정지를 해제하지 못했습니다({type(e).__name__})")
    typer.echo(f"{mode} 비상 정지를 해제했습니다. 새 매수를 할 수 있습니다"
               + (" (따라하기와 자동 매수는 직접 다시 켜야 합니다)" if mode == "live" else ""))


@web_app.command("paper-report")
def app_paper_report():
    """Per KRX day: watched or not, incidents, buys, protections, unfilled stops; and the
    phase 2 verdict. Reads only."""
    from autotrade.app.paper import auto_buy, report
    from autotrade.app.paper.coverage import EngineFile
    from autotrade.app.paper.ledger import KST, Ledger, LedgerError
    from autotrade.app.paper.market import KrSession

    # the engine record first: the ledger read after it holds every incident of the days
    # that record calls processed, even when the running app writes in between
    sidecar = EngineFile()
    try:
        events = report.read_events(Ledger())
    except LedgerError as e:
        _fail(f"모의 장부를 읽을 수 없어 보고를 만들지 못했습니다: {e}")
    if sidecar.error:
        typer.echo(f"주의: 엔진 상태 파일을 읽을 수 없어 감시 기록이 없는 것으로 봅니다 "
                   f"({sidecar.path})")
    try:                                       # after the ledger: no order is missed
        automatic = auto_buy.auto_orders()
    except (OSError, ValueError) as e:
        _fail(f"자동 매수 기록(auto-orders.txt)을 읽을 수 없어 보고를 만들지 못했습니다: {e}")
    typer.echo(report.render(report.build_report(events, sidecar.data, KrSession(),
                                                 datetime.now(KST), auto_orders=automatic)))


@web_app.command("paper-reset")
def app_paper_reset(yes: bool = typer.Option(False, "--yes",
                                              help="really start a new paper account")):
    """Start the paper account over: move the ledger and the engine record to an archive
    folder (never deleted). The app must be off."""
    from autotrade.app.paper import archive
    from autotrade.app.paper.engine import EngineBusy

    if not yes:
        _fail("모의 계좌를 처음 상태로 돌립니다. 지금 장부와 감시 기록은 data/app/paper-archive/ "
              "로 옮기며 지우지 않습니다. 무사고 일수는 0부터 다시 셉니다. 진행하려면 --yes를 "
              "붙여 주십시오")
    try:
        moved_to = archive.reset(datetime.now())
    except EngineBusy:
        _fail(STOP_APP_HINT)
    except OSError as e:
        _fail(f"초기화를 끝내지 못했습니다({type(e).__name__}). 같은 명령을 다시 실행해 주십시오")
    if moved_to is None:
        typer.echo("초기화할 모의 기록이 없습니다")
        return
    typer.echo(f"이전 기록을 옮겼습니다: {moved_to}")
    typer.echo("모의 계좌는 100,000원에서 다시 시작합니다. 비상 정지와 설정은 그대로입니다")


bot_app = typer.Typer(no_args_is_help=True, add_completion=False,
                      help="AI paper accounts: data refresh, the day's score and pick (no orders).")
app.add_typer(bot_app, name="bot")


@bot_app.command("refresh")
@_expected_errors
def bot_refresh():
    """Newer annual statements (weekly), then the flow series of the stocks the score ranks."""
    from autotrade.bot import refresh
    from autotrade.data.collect import market_today
    from autotrade.disclosure.dart import make_dart_client_from_env
    from autotrade.flows import collect as flows

    today = market_today("kr").date()
    symbols = refresh.flow_symbols()
    broken = False
    try:                                    # the flows must not depend on DART
        got = refresh.financials(make_dart_client_from_env(), symbols, today)
        typer.echo("financials: fresh" if got is None else
                   f"financials: {got['symbols']} symbols, {got['rows']} rows")
    except Exception as e:                  # noqa: BLE001 - messages carry no secrets
        typer.echo(f"error: financials failed ({type(e).__name__})", err=True)
        broken = True
    client = pipeline.make_client_from_env(pipeline.token_path())
    try:
        with flows.collect_lock():
            s = flows.collect(client, symbols, today)
    except flows.Busy as e:
        raise pipeline.LabError(str(e)) from None
    typer.echo(f"flows: symbols {s['symbols']}, complete {s['complete']}, not found "
               f"{s['not_found']}, failed {s['failed']}"
               + (" | stopped after repeated failures" if s["stopped"] else ""))
    if broken or s["stopped"]:
        raise typer.Exit(1)


@bot_app.command("score")
def bot_score():
    """Rank the stocks on the latest session with the combined model and store the top ones."""
    from autotrade.bot import score
    from autotrade.data.collect import market_today

    try:
        out = score.run(market_today("kr").date())
    except score.NotReady as e:
        _fail(str(e))
    typer.echo(f"{out['asof']} 기준, 후보 {out['candidates']}곳")
    for r in out["top"]:
        typer.echo(f"{r['rank']:3d}  {r['symbol']}  {r['name']}")


@bot_app.command("surge")
@_expected_errors
def bot_surge():
    """Rank the stocks AI-4 may buy: 5-day volume at least 3x the 60 sessions before, with
    institutions and foreigners both net buying (record only: no orders, no Claude)."""
    from autotrade.bot import surge
    from autotrade.data.collect import market_today

    try:
        out = surge.run(market_today("kr").date())
    except surge.NotReady as e:
        _fail(str(e))
    typer.echo(f"{out['asof']} 기준, 조건에 맞는 곳 {out['candidates']}곳")
    for r in out["top"]:
        typer.echo(f"{r['rank']:3d}  {r['symbol']}  {r['name']}")


@bot_app.command("pick")
@_expected_errors
def bot_pick(force: bool = typer.Option(False, "--force", help="AI-2가 꺼져 있어도 묻습니다")):
    """Ask Claude to choose AI-2's buys from the latest score's candidates (no orders).
    Exit 3: AI-2 is off, nothing was sent."""
    from autotrade.bot import pick
    from autotrade.data.collect import market_today

    try:
        out = pick.run(market_today("kr").date(), force=force)
    except pick.PickFailed as e:
        _fail(str(e))
    if out is None:
        typer.echo("AI-2가 꺼져 있어 묻지 않았습니다")
        raise typer.Exit(3)
    typer.echo(f"{out['asof']} 기준, 살 곳 {len(out['buys'])}, 거른 곳 {len(out['skips'])}")


@bot_app.command("plan")
@_expected_errors
def bot_plan(force: bool = typer.Option(False, "--force", help="AI-3가 꺼져 있어도 묻습니다")):
    """Ask Claude once for AI-3's buys and sells on the next session; the answer is checked and
    stored (no orders here). Exit 3: AI-3 is off, nothing was sent."""
    from autotrade.bot import plan
    from autotrade.data.collect import market_today

    try:
        out = plan.run(market_today("kr").date(), force=force)
    except plan.PlanFailed as e:
        _fail(str(e))
    if out is None:
        typer.echo("AI-3가 꺼져 있어 묻지 않았습니다")
        raise typer.Exit(3)
    buys = sum(o["action"] == "buy" for o in out["orders"])
    typer.echo(f"{out['asof']} 기준, 매수 {buys}, 매도 {len(out['orders']) - buys}, "
               f"보유 유지 {len(out['holds'])}, 거절 {len(out['rejected'])}")
