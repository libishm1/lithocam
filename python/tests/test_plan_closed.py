# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""One-button planning (owner plan 2026-12-02, O82): Session.plan_closed runs the roughing closure loop
(studio.rough_closure.close_loop) until the record is clean, nothing changes between two rounds, the round budget
(caller, job data Station.close_rounds, or derived from the chain) or a cancel token; progress per round; the last
good round kept on cancel; a cause summary at the end. A planner stand-in (test_rough_close._fake_plan) on the
small mushroom chain; no statue benchmark."""
import threading

import pytest

from cable_example import example_cable  # noqa: E402

pytest.importorskip("lithocam.studio.core")

from lithocam.studio import api, rough_closure as RC, statue_ops as SO  # noqa: E402

from test_rough_close import _fake_plan, cell  # noqa: E402,F401

ZONE = ([-60.0, -60.0, 45.0], [0.0, 60.0, 80.0])         # the top of the stock on the -x side: never reached


def _session(cell, monkeypatch):
    tmp, st = cell
    monkeypatch.setattr(SO, "_CACHE", {})
    s = example_cable(api.Session(station=st))
    s.save(str(tmp / "st.lcs.json"))
    fp = _fake_plan(RC, ZONE)
    return tmp, s, (lambda cur, pn, idxs, rdir: fp(cur, pn))


def test_plan_closed_ends_clean_with_progress_per_round_and_causes(cell, monkeypatch):
    tmp, s, plan = _session(cell, monkeypatch)
    seen = []
    out = s.plan_closed("Rough", out_dir=tmp / "c1", rounds=8, plan=plan, progress=seen.append)
    assert out["end_code"] == "CLOSURE_CLEAN" and out["end"] == "clean"
    assert out["budget"] == {"rounds": 8, "source": "caller"}
    assert [p["round"] for p in seen] == list(range(len(out["rounds"]))) and len(seen) >= 2
    assert set(seen[0]) >= {"round", "unreachable", "errors", "left_out", "seconds"}
    assert seen[0]["left_out"] > 0 and seen[-1]["left_out"] == 0 and seen[-1]["clean"]
    assert out["last_good"]["clean"] and out["final_station"] == out["last_good"]["station"]
    assert "causes" in out and out["cause_counts"] == {}                # a clean record explains nothing
    assert s.path.endswith("st.lcs.json")                               # the session is not changed


def test_plan_closed_stops_at_the_budget_from_job_data_or_derived(cell, monkeypatch):
    tmp, s, plan = _session(cell, monkeypatch)
    s.station.close_rounds = 0                                          # job data: one plan, no floor round
    out = s.plan_closed("Rough", out_dir=tmp / "c2", plan=plan)
    assert out["end_code"] == "CLOSURE_BUDGET" and len(out["rounds"]) == 1
    assert out["budget"]["source"].startswith("job") and out["budget"]["rounds"] == 0
    assert out["cause_counts"].get("CAUSE_CELL_CONTACT", 0) > 0        # the causes of the last record
    assert "CAUSE_CELL_CONTACT" in out["causes"]
    s.station.close_rounds = None
    seen = []
    out = s.plan_closed("Rough", out_dir=tmp / "c3", plan=plan, progress=seen.append,
                        cancel=_CancelAfter(seen, 1))
    assert out["budget"]["source"].startswith("derived") and out["budget"]["rounds"] >= 1


class _CancelAfter:
    """Set once `n` rounds reported progress."""
    def __init__(self, seen, n):
        self.seen, self.n = seen, n

    def is_set(self):
        return len(self.seen) >= self.n


def test_plan_closed_stops_on_cancel_and_keeps_the_last_good_round(cell, monkeypatch):
    tmp, s, plan = _session(cell, monkeypatch)
    ev = threading.Event()
    seen = []

    def progress(p):
        seen.append(p)
        ev.set()                                                         # Stop pressed during round 0
    out = s.plan_closed("Rough", out_dir=tmp / "c4", rounds=8, plan=plan, progress=progress, cancel=ev)
    assert out["end_code"] == "CLOSURE_CANCELLED" and len(seen) == 1
    assert out["last_good"]["round"] == 0 and out["final_station"] == out["last_good"]["station"]
    assert out["final_station"].endswith("round_00.lcs.json")
    # cancelled before the first round: nothing planned, no good round
    out = s.plan_closed("Rough", out_dir=tmp / "c5", plan=plan, cancel=ev)
    assert out["end_code"] == "CLOSURE_CANCELLED" and out["last_good"] is None and out["rounds"] == []


def test_plan_closed_stops_when_nothing_changes(cell, monkeypatch):
    tmp, s, plan = _session(cell, monkeypatch)

    first = []

    def stuck(cur, pn, idxs, rdir):
        # the planner answers the same whatever the floors: round 1 takes out nothing new, no floor rises
        if not first:
            first.append(plan(cur, pn, idxs, rdir))
        return first[0]
    calls = []

    def counted(*a):
        calls.append(1)
        return stuck(*a)
    out = s.plan_closed("Rough", out_dir=tmp / "c6", rounds=8, plan=counted)
    # the stale posted list keeps taking pixels out as the floors rise, until no floor pixel rises any more
    assert out["end_code"] == "CLOSURE_NO_CHANGE" and len(calls) == len(out["rounds"]) < 9
    last = out["rounds"][-1]
    assert not last["clean"] and (not last["floor_rose"] or not last["taken_out_pixels"])
