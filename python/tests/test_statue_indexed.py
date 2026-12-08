# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Indexed finishing from N table positions (2026-11-21, planner4 item 4; statue_ops.indexed_steps,
indexed_program, sector_report): the program builder replaces a finishing step that runs the table as E1 by one
setup and one step per used table position; every pass point goes to exactly one position or is counted as lost;
the cuts at sector borders are counted; the option is off at n = 0; the built program expands on a cell with the
table as E1 with the table standing still inside each step."""
import math

import numpy as np
import pytest

pytest.importorskip("lithocam.studio.core")

from lithocam.studio import cam, program, statue_ops  # noqa: E402
from lithocam.studio.core import lc  # noqa: E402

from test_statue import mushroom  # noqa: E402
from test_statue_studio import FIN, TOOLS_CSV, _station, _write_stl, engage_measured_clean  # noqa: E402

HOME = [0, 0, 0, 0, 30, 0]


@pytest.fixture()
def cell(tmp_path):
    V, F = mushroom()
    _write_stl(tmp_path / "part.stl", V, F)
    (tmp_path / "tools.csv").write_text(TOOLS_CSV)
    tools = {t.id: t for t in lc.read_tool_library(str(tmp_path / "tools.csv")).tools}
    tris = cam.load_stl(tmp_path / "part.stl")
    return tmp_path, tools, (tris, cam.trimesh(tris))


def _plan_params():
    return {k: v for k, v in FIN.items() if k != "tool"}


@pytest.mark.parametrize("n", [4, 8, 12])
def test_sector_report_accounts_for_every_point(cell, n):
    tmp, tools, part = cell
    rep = statue_ops.sector_report(part[0], tools["B6"], "statue_finish5", 360.0 / n, **_plan_params())
    assert rep["passes"] > 0 and rep["points"] > 0
    assert sum(rep["points_per_sector"].values()) + rep["points_lost"] == rep["points"]
    assert rep["pieces"] >= rep["passes"] - rep["points_lost"]
    assert rep["seams"] >= 1                            # a contour around the cap crosses sector borders
    assert all(abs(math.remainder(a, 360.0 / n)) < 1e-9 for a in rep["sectors"])
    # more positions cut the same passes at more borders
    rep4 = statue_ops.sector_report(part[0], tools["B6"], "statue_finish5", 90.0, **_plan_params())
    assert rep["seams"] >= rep4["seams"]


def test_indexed_steps_one_setup_and_step_per_used_position(cell):
    tmp, tools, part = cell
    steps = statue_ops.indexed_steps("statue_finish5", dict(FIN, table="e1"), part[0], tools["B6"], 4, "Finish",
                                     home=HOME)
    used = statue_ops.sectors_used(part[0], tools["B6"], "statue_finish5", 90.0, **_plan_params())
    kinds = [s["kind"] for s in steps]
    assert kinds == (["setup", "statue_finish5", "movej"] * len(used))[:-1] and len(used) >= 2
    cuts = [s for s in steps if s["kind"] == "statue_finish5"]
    assert [s["params"]["table_deg"] for s in cuts] == used
    assert all(s["params"]["table"] == "index" and s["params"]["sector_deg"] == 90.0 for s in cuts)
    assert [s["params"]["yaw"] for s in steps if s["kind"] == "setup"] == used
    assert all(s["params"]["tool"] == "B6" and s["params"]["region"] == FIN["region"] for s in cuts)
    # the cut points of the steps together are the points the report gives each position
    rep = statue_ops.sector_report(part[0], tools["B6"], "statue_finish5", 90.0, **_plan_params())
    for s in cuts:
        p = {k: v for k, v in s["params"].items() if k != "tool"}
        moves = statue_ops.statue_finish5(part[0], None, tools["B6"], None, **p)
        n_cut = sum(1 for m in moves if m[0] in statue_ops.CUT_KINDS)
        assert n_cut >= rep["points_per_sector"]["{:g}".format(s["params"]["table_deg"])]   # plus plunges
        assert all(m[3]["e1"] == s["params"]["table_deg"] for m in moves)


def test_indexed_program_is_off_at_zero_and_keeps_the_other_steps(cell):
    tmp, tools, part = cell
    src = [program.Step("movej", {"joints": HOME}), program.Step("set_tool", {"tool": "B6"}),
           program.Step("setup", {"yaw": 0.0}), program.Step("statue_finish5", dict(FIN, table="e1"), "Finish B6"),
           program.Step("movej", {"joints": HOME}),
           program.Step("statue_rest", dict(FIN, table="e1", previous_radius=6.0), "Rest"),
           program.Step("movej", {"joints": HOME})]
    same = statue_ops.indexed_program(src, part[0], tools, 0)
    assert [(s["kind"], s["params"]) for s in same] == [(s.kind, s.params) for s in src]
    out = statue_ops.indexed_program(src, part[0], tools, 4)
    kinds = [s["kind"] for s in out]
    used = statue_ops.sectors_used(part[0], tools["B6"], "statue_finish5", 90.0, **_plan_params())
    group = (["setup", "statue_finish5", "movej"] * len(used))[:-1]
    # the group replaces the E1 step; the program's own home follows; the rest step gets its setup back
    assert kinds == ["movej", "set_tool", "setup"] + group + ["movej", "setup", "statue_rest", "movej"]
    assert out[-3]["params"]["yaw"] == 0.0
    assert out[-2]["params"]["table"] == "e1"            # only the kinds asked for are indexed
    assert not any(s["kind"] == "statue_finish5" and s["params"]["table"] == "e1" for s in out)
    with pytest.raises(ValueError):
        statue_ops.indexed_steps("statue_finish5", dict(FIN, table="e1"), part[0], tools["B6"], 0)


@pytest.mark.xfail(strict=True, reason="KNOWN GAP (I, plans/KNOWN_GAPS_0.1.0a3.md): indexed statue_finish5 on the "
                   "mushroom cap undercut band (region 42,54) without a collision backend hits two planner gaps: "
                   "_solve_bounded switches arm/wrist configurations (codes 1, 2, 3, 6, 7 vs HOME code 6) and "
                   "winds the wrist 251-262 deg with no continuous unwind path, and statue_finish5 emits "
                   "non-cutting rapids tilted up to 110.2 deg (above horizontal), refused by the tool-upright "
                   "rule. Expansion refuses (fail closed); the rules are unchanged.")
def test_indexed_program_expands_with_the_table_still_inside_each_step(cell, monkeypatch):
    engage_measured_clean(monkeypatch)       # not about the engagement rule (test_statue_studio)
    tmp, tools, part = cell
    st = _station("irb6700", [2.0, 0.0, 0.9], {"diameter": 0.12, "height": 0.02, "driven": "e1",
                                                "e1_limits_deg": [-400, 400], "e1_speed_deg_s": 30,
                                                "e1_max_step_deg": 10}, tmp)
    src = [program.Step("movej", {"joints": HOME}), program.Step("setup", {"yaw": 0.0}),
           program.Step("statue_finish5", dict(FIN, table="e1"), "Finish B6"),
           program.Step("movej", {"joints": HOME})]
    out = statue_ops.indexed_program(src, part[0], tools, 4)
    prog = program.Program("F", [program.Step(s["kind"], s["params"], s["label"]) for s in out])
    ex = program.expand(st, program.load_robot("irb6700"), prog, tools, part)
    assert not ex.errors, ex.errors
    seen = set()
    for k, s in enumerate(prog.steps):
        if s.kind != "statue_finish5":
            continue
        segs = [g for g in ex.segments if g.step == k and g.feed.any()]
        assert segs
        for g in segs:
            e = np.degrees(np.asarray(g.e1 if g.e1 is not None else [g.yaw], float))
            assert np.ptp(e) < 1e-6                                  # the table does not turn inside a step
            assert abs(math.remainder(float(e[0]) - s.params["table_deg"], 360.0)) < 1e-6
            seen.add(s.params["table_deg"])
    assert len(seen) >= 2
