"""The live score of the combined model: the same inputs and settings as the validation,
not capped at the research cutoff, and never computed from missing inputs."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from autotrade.flows import data
from autotrade.study import combined as C
from autotrade.study import fundamentals

from tests.test_study_combined import lab  # noqa: F401  (synthetic data through 2024-09-30)

CUT = pd.Timestamp(data.CUTOFF)
END = date(2024, 9, 30)


def live(until: date, end: date):
    return C.frames(*data.load(until=until), fundamentals.load(), end)


def test_research_inputs_still_stop_at_the_cutoff(lab):
    panel, X, mask = C.inputs(END)
    assert X.index.get_level_values("date").max() <= CUT and mask.index.max() <= CUT
    _, flows = data.load_research()
    assert max(f.index.max() for f in flows.values()) <= CUT


def test_live_frames_equal_research_up_to_the_cutoff(lab):
    _, X, mask = C.inputs(data.CUTOFF)
    _, other, other_mask = live(data.CUTOFF, data.CUTOFF)
    pd.testing.assert_frame_equal(other, X)
    pd.testing.assert_frame_equal(other_mask, mask)


def test_live_frames_reach_past_the_cutoff_without_lookahead(lab):
    _, X, mask = live(END, END)
    assert X.index.get_level_values("date").max() == pd.Timestamp(END)
    earlier = mask.index[-6]
    _, short, short_mask = live(earlier.date(), earlier.date())
    pd.testing.assert_frame_equal(X.loc[[earlier]], short.loc[[earlier]])
    pd.testing.assert_series_equal(mask.loc[earlier], short_mask.loc[earlier])
