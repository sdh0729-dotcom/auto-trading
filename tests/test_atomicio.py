import json
import os
import stat

import pytest

from autotrade.atomicio import atomic_write_json, atomic_write_text


def test_writes_whole_private_file_and_leaves_no_temp(tmp_path):
    p = tmp_path / "sub" / "a.json"
    atomic_write_json(p, {"가": 1}, ensure_ascii=False)
    assert json.loads(p.read_text(encoding="utf-8")) == {"가": 1}
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    assert [x.name for x in p.parent.iterdir()] == ["a.json"]


def test_a_failed_write_keeps_the_old_file_and_cleans_up(tmp_path):
    p = tmp_path / "a.txt"
    atomic_write_text(p, "old")
    with pytest.raises(TypeError):
        atomic_write_json(p, {"x": object()})
    assert p.read_text() == "old" and [x.name for x in tmp_path.iterdir()] == ["a.txt"]
