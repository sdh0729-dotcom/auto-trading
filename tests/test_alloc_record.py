"""Alloc period record (copy of the swing record) and validate log rows."""
import math
from datetime import date

import pandas as pd
import pytest

from autotrade import pipeline
from autotrade.alloc import record as rec_mod
from autotrade.validate import periods as ps
from autotrade.validate.experiments import STAGES, ExperimentLog
from autotrade.validate.split import Periods

P = Periods((date(2016, 1, 4), date(2016, 12, 30)), (date(2017, 1, 2), date(2017, 3, 31)),
            (date(2017, 4, 3), date(2017, 6, 30)))


@pytest.fixture
def swing():
    r = ps.PeriodRecord("swing", "us", P, date(2017, 6, 30), "2026-11-20T00:00:00+00:00",
                        cycle=2, validate_runs=3, history=(("a", "b", "c"),))
    ps.save_record(pipeline.periods_path("swing", "us"), r)
    return r


def test_create_copies_boundaries(swing):
    r = rec_mod.alloc_record("us", create=True)
    assert (r.pocket, r.market, r.periods, r.data_cutoff) == ("alloc", "us", P, swing.data_cutoff)
    assert (r.validate_runs, r.cycle, r.history) == (0, 2, ())
    assert ps.load_record(pipeline.periods_path("alloc", "us")) == r


def test_second_create_returns_existing(swing):
    a = rec_mod.alloc_record("us", create=True)
    ps.save_record(pipeline.periods_path("swing", "us"),
                   ps.PeriodRecord("swing", "us", P, date(2018, 1, 1), "x"))
    assert rec_mod.alloc_record("us", create=True) == a


def test_missing_records_raise(swing):
    with pytest.raises(pipeline.LabError, match="lab alloc validate"):
        rec_mod.alloc_record("us")
    pipeline.periods_path("swing", "us").unlink()
    with pytest.raises(pipeline.LabError, match="swing"):
        rec_mod.alloc_record("us", create=True)
    assert not pipeline.periods_path("alloc", "us").exists()


def test_bump(swing):
    rec_mod.alloc_record("us", create=True)
    assert rec_mod.bump_validate_runs("us").validate_runs == 1
    r = rec_mod.bump_validate_runs("us")
    assert r.validate_runs == 2 and r.periods == P
    assert rec_mod.alloc_record("us").validate_runs == 2
    assert not list(pipeline.periods_path("alloc", "us").parent.glob("*.tmp"))


def test_rule_id():
    a = rec_mod.alloc_rule_id("hv-rolling-0.95", 1.25)
    assert a == rec_mod.alloc_rule_id("hv-rolling-0.95", 1.25) and a.startswith("alloc:")
    assert len(a) == len("alloc:") + 8
    assert a != rec_mod.alloc_rule_id("hv-rolling-0.95", 1.5)
    assert a != rec_mod.alloc_rule_id("hv-time-0.95", 1.25)


def test_log_rows():
    rows = pd.DataFrame({"setting": ["s1", "s1", "s2"], "model": ["hv", "hv", "ewma"],
                         "method": ["none", "none", "time"], "alpha": [0.9, 0.9, 0.95],
                         "variant": ["with_stocks", "etf_only", "with_stocks"],
                         "sharpe": [1.0, 0.5, math.nan], "pbo": [0.2, 0.2, 0.2]})
    assert rec_mod.log_validate_rows("us", rows, ("2017-01-02", "2017-03-31"), 1.25) == 3
    got = ExperimentLog(pipeline.experiments_path()).rows("alloc", "us")
    assert len(got) == 3 and set(got["stage"]) == {"alloc_validate"}
    assert set(got["family"]) == {"alloc"}
    r0 = got.iloc[0]
    assert r0["rule_id"] == rec_mod.alloc_rule_id("s1", 1.25)
    assert r0["params"] == {"model": "hv", "method": "none", "alpha": 0.9, "upper_tol": 1.25,
                            "variant": "with_stocks"}
    assert r0["period"] == ["2017-01-02", "2017-03-31"]
    assert r0["metrics"] == {"sharpe": 1.0, "pbo": 0.2}
    assert math.isnan(got.iloc[2]["metrics"]["sharpe"])


def test_stages_unchanged():
    assert STAGES == ("screen", "precheck", "validate", "final", "cycle_started", "alloc_validate")
    with pytest.raises(ValueError):
        ExperimentLog(pipeline.experiments_path()).record(
            "alloc", "us", "alloc", "r", {}, "bogus", ("a", "b"), {})


def test_log_rows_serialized_before_any_write():
    """A value json cannot encode in the LAST row: nothing at all is appended."""
    rows = pd.DataFrame({"setting": ["s1", "s2"], "model": ["hv", "ewma"],
                         "method": ["none", "time"], "alpha": [0.9, 0.95],
                         "variant": ["with_stocks", "with_stocks"],
                         "sharpe": [1.0, object()]})
    with pytest.raises(TypeError, match="not JSON serializable"):
        rec_mod.validate_lines("us", rows, ("2017-01-02", "2017-03-31"), 1.25)
    with pytest.raises(TypeError, match="not JSON serializable"):
        rec_mod.log_validate_rows("us", rows, ("2017-01-02", "2017-03-31"), 1.25)
    assert not pipeline.experiments_path().exists()
    lines = rec_mod.validate_lines("us", rows.iloc[:1], ("2017-01-02", "2017-03-31"), 1.25)
    assert len(lines) == 1 and not pipeline.experiments_path().exists()
    assert rec_mod.append_lines(lines) == 1
    got = ExperimentLog(pipeline.experiments_path()).rows("alloc", "us")
    assert len(got) == 1 and got.iloc[0]["metrics"] == {"sharpe": 1.0}
