import json
import os
import stat

import pytest

from autotrade.app.live.link import LinkError, LinkFile


def test_a_missing_file_is_empty_and_put_creates_it_with_private_mode(tmp_path):
    lf = LinkFile(tmp_path / "x" / "toss-link.json")
    assert lf.snapshot() == {"orders": {}, "protections": {}}
    lf.put("orders", "paper-2", state="sending", client_order_id="c-1")
    assert stat.S_IMODE(os.stat(lf.path).st_mode) == 0o600
    assert lf.get("orders", "paper-2")["state"] == "sending"


def test_put_merges_fields_and_find_matches(tmp_path):
    lf = LinkFile(tmp_path / "l.json")
    lf.put("orders", "paper-2", state="sending", client_order_id="c-1")
    lf.put("orders", "paper-2", state="accepted", toss_order_id="o9")
    assert lf.get("orders", "paper-2") == {"state": "accepted", "client_order_id": "c-1",
                                           "toss_order_id": "o9"}
    assert [k for k, _ in lf.find("orders", state="accepted")] == ["paper-2"]
    assert lf.find("orders", state="unknown") == []


def test_a_new_entry_needs_state_and_client_order_id_and_a_known_state(tmp_path):
    lf = LinkFile(tmp_path / "l.json")
    with pytest.raises(ValueError):
        lf.put("orders", "a", state="sending")
    with pytest.raises(ValueError):
        lf.put("orders", "a", state="maybe", client_order_id="c")


def test_a_damaged_file_is_an_error_not_an_empty_one(tmp_path):
    p = tmp_path / "l.json"
    p.write_text("{oops")
    with pytest.raises(LinkError):
        LinkFile(p).snapshot()
    p.write_text(json.dumps({"orders": {"a": {"state": "weird", "client_order_id": "c"}},
                             "protections": {}}))
    with pytest.raises(LinkError):
        LinkFile(p).snapshot()
