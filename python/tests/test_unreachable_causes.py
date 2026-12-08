# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The cause ledger of the unreachable roughing samples (2026-12-02): the O71 rows of statue_ops.rough_end_check,
studio.causes.unreachable_ledger, the roughing record key and the CAUSE_* records of diagnostics write/explain."""
import json

import numpy as np

from lithocam.diagnostics import explain as X
from lithocam.diagnostics import records as R
from lithocam.studio import causes as CA
from lithocam.studio import statue_ops as SO

VER = {"lithocam": "t", "commit": None, "python": "3", "numpy": "1", "platform": "t"}


def _rows():
    return {"0": [[1.0, 2.0, 3.0, "tool_body_stone_spindle", "body", 4.5, 10.0],
                  [1.5, 2.0, 3.0, "tool_body_stone_spindle", "nose", 2.0, 10.0],
                  [9.0, 9.0, 9.0, "arm_stone", "link_5", 30.0, 50.0]],
            "3": [[0.0, 0.0, 0.0, "tool_body_stone_shank", "shank", None, 10.0]]}


def test_ledger_counts_spread_and_not_classified():
    led = CA.unreachable_ledger(_rows(), unreachable=6)
    assert led["total"] == 4 and led["not_classified"] == 2
    assert led["causes"] == {"tool_body_stone_spindle": 2, "arm_stone": 1, "tool_body_stone_shank": 1}
    s0 = led["setups"]["0"]
    assert s0["gap_mm"]["tool_body_stone_spindle"] == [2.0, 3.25, 4.5]
    assert s0["clearance_mm"]["arm_stone"] == 50.0
    assert s0["bodies"]["tool_body_stone_spindle"] == {"body": 1, "nose": 1}
    assert "tool_body_stone_shank" not in led["setups"]["3"]["gap_mm"]      # a gap not known stays out of the spread
    json.dumps(led, allow_nan=False)
    assert CA.unreachable_ledger({}, 0) == {"total": 0, "causes": {}, "not_classified": 0, "setups": {}}


class _Guard:
    """The parts of a RoughStoneGuard that _cut_rows reads."""
    stack = [("shank", "shank", 10.0, 0.0, 50.0), ("body", "spindle", 60.0, 80.0, 300.0)]
    clearance = {"shank": 10.0, "spindle": 12.0, "arm": 50.0}

    def body_margins(self, tips, axes):
        n = len(tips)
        return np.array([-3.0, np.nan][:n]), np.array([1, 0][:n])

    def _body_need(self):
        return np.array([10.0, 12.0])


def test_cut_rows_name_the_body_gap_and_clearance():
    ck = np.array([4, 7, 9])
    tips, axes = np.zeros((3, 3)), np.tile([0.0, 0.0, 1.0], (3, 1))
    bad_b = np.array([True, True, False])
    bad_a = np.array([False, False, True])
    rest = np.array([2])
    rows = SO._cut_rows(_Guard(), ck, tips, axes, bad_b, bad_a, rest, np.array([12.5]), ["link_6"])
    assert rows == [[4, "tool_body_stone_spindle", "body", 9.0, 12.0],
                    [7, "tool_body_stone_shank", "shank", None, 10.0],
                    [9, "arm_stone", "link_6", 12.5, 50.0]]
    assert all(r[1] in CA.CAUSES for r in rows)


def _header(with_causes=True):
    rr = {"program": "Rough", "chain": {}, "unreachable": 6, "errors": 0, "left_out": 0, "left_out_unknown": False}
    if with_causes:
        rr["unreachable_causes"] = CA.unreachable_ledger(_rows(), 6)
    return {"issues": [], "errors": [], "rough_record": rr}


def test_records_and_explain_show_the_causes(tmp_path):
    recs = R.from_header(_header(), VER)
    by = {}
    for r in recs:
        by.setdefault(r["code"], []).append(r)
    assert "by cause: tool_body_stone_spindle 2" in by["ROUGH_UNREACHABLE"][0]["message"]
    assert "not classified 2" in by["ROUGH_UNREACHABLE"][0]["message"]
    sp = by["CAUSE_TOOL_BODY_STONE_SPINDLE"]
    assert len(sp) == 1 and sp[0]["setup"] == 1 and sp[0]["count"] == 2
    assert sp[0]["gap_mm"] == 2.0 and sp[0]["clearance_mm"] == 10.0
    assert sp[0]["source"] == "rough_record.unreachable_causes" and sp[0]["xyz_mm"] == [1.0, 2.0, 3.0]
    assert by["CAUSE_ARM_STONE"][0]["count"] == 1 and by["CAUSE_TOOL_BODY_STONE_SHANK"][0]["setup"] == 4
    assert by["CAUSE_TOOL_BODY_STONE_SHANK"][0]["gap_mm"] is None
    p = tmp_path / "d.jsonl"
    R.write_jsonl(p, recs)
    text = X.summary(X.load(p))
    assert "CAUSE_TOOL_BODY_STONE_SPINDLE" in text and "gap min/median/max 2.00/3.25/4.50 mm" in text


def test_old_record_without_causes_still_loads():
    recs = R.from_header(_header(with_causes=False), VER)
    assert [r["code"] for r in recs] == ["ROUGH_UNREACHABLE"]
    assert "by cause" not in recs[0]["message"]
