# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Enclosure and cone fix round 2 (handoffs/enclosure_cone_audit.md, the items left after round 1): the GPU mirror's
token holds the obstacles' own clearances, the plan key holds the enclosure and the cone (an empty one plans as none),
a riser may touch the robot's base and a sump may not (M05), the gate reads the plan's violation records (M19), and
a cell with more than one external axis is refused, not checked with E1 alone. Every enclosure value is EXAMPLE."""
import copy
import dataclasses

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import cellscene  # noqa: E402
from lithocam.studio import enclosure, program  # noqa: E402
from lithocam.studio import post_validator as PV  # noqa: E402
from cable_example import example_cable  # noqa: E402

HOME = np.asarray(program.HOME["ur10e"], float)
W = "EXAMPLE"


def _box(name, typ, centre_mm, size_mm, clearance=0.0, source=W):
    return {"name": name, "type": typ, "shape": "box", "size_mm": list(size_mm),
            "origin": {"xyz": list(centre_mm), "rpy": [0, 0, 0]}, "clearance_mm": clearance, "source": source}


def _backend(st, check=True):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    be = planner.make_backend(st, program.CELLS)
    if be is None:
        pytest.skip("collision checks need tesseract-robotics")
    be.set_tool_mode("spindle")
    errs, _ = cellscene.prepare(be, st)
    if check:
        assert errs == [], errs
    return be, errs


RACK = _box("rack", "tool_rack", [1150, 174, 600], [200, 400, 600], 100.0)


def test_the_gpu_mirror_token_holds_the_obstacle_clearances_and_the_mirror_honours_them():
    """cell_token changes when an enclosure body's own clearance changes (a stale mirror kept the old one); a
    mirror built then thresholds the pair at the new clearance plus its margin. A table driven as E1 next to a body
    is a world pair the mirror does not reproduce: it refuses and every sample goes to Bullet."""
    from lithocam.gpu import clear as GC
    be, _ = _backend(program.Station(robot="ur10e", enclosure={"bodies": [copy.deepcopy(RACK)]}))
    cell = be.cell
    cell.in_collision(HOME)
    t0 = GC.cell_token(cell, 0.0)
    cell.obstacle_clearance_mm = {k: 500.0 for k in cell.obstacle_clearance_mm}
    assert GC.cell_token(cell, 0.0) != t0
    m = GC.SceneMirror(cell, 0.0)
    w = m.world_links.index("encl_tool_rack_rack")
    thr = np.asarray(m.problem.thr)[w]
    # the pair's contact margin carries the touch tolerance (merge of dev/touch-is-hit: robot.margin_data)
    from lithocam.robot import TOUCH_TOL_MM
    assert np.allclose(thr[thr >= 0], 0.5 + (GC.PREFILTER_MARGIN_MM + TOUCH_TOL_MM) / 1000.0)
    st2 = program.Station(robot="ur10e", work_xyz=[0.8, 0.0, 0.2],
                          turntable={"diameter": 0.8, "height": 0.04, "driven": "e1", "e1_limits_deg": [-360, 360],
                                     "e1_speed_deg_s": 30, "e1_max_step_deg": 10},
                          enclosure={"bodies": [_box("splash", "splash_wall", [1260, 0, 200], [20, 800, 300], 100)]})
    be2, _ = _backend(st2)
    be2.cell.in_collision(HOME, ext=[0.0])
    with pytest.raises(GC.CannotMirror):
        GC.SceneMirror(be2.cell, 0.0)


def test_the_plan_key_holds_the_enclosure_and_the_cone():
    prog = program.Program("P", [program.Step("movej", {"joints": [0, -90, 90, -90, -90, 0]})])

    def key(**kw):
        return program.station_key(program.Station(robot="ur10e", **kw), prog, True)
    base = key()
    assert key(enclosure={}) == base and key(tool_direction={}) == base
    a = key(enclosure={"bodies": [copy.deepcopy(RACK)]})
    b2 = copy.deepcopy(RACK)
    b2["clearance_mm"] = 50.0
    assert a != base and key(enclosure={"bodies": [b2]}) != a
    c15 = {"cone": {"name": "c", "preset": "tool_down", "half_angle_deg": 15.0, "source": W}}
    c20 = copy.deepcopy(c15)
    c20["cone"]["half_angle_deg"] = 20.0
    assert key(tool_direction=c15) not in (base, key(tool_direction=c20))


def test_a_riser_may_touch_the_robot_base_and_a_sump_may_not():
    """M05: the robot standing on a riser is not a static error; a sump at the same place touching base_link is."""
    under = ([0, 0, -40], [500, 500, 100])
    _, errs = _backend(program.Station(robot="ur10e", enclosure={"bodies": [_box("plinth", "riser", *under)]}),
                       check=False)
    assert errs == []
    _, errs = _backend(program.Station(robot="ur10e", enclosure={"bodies": [_box("pit", "sump", *under)]}),
                       check=False)
    assert errs and any("base_link" in e for e in errs), errs


def test_the_gate_refuses_a_violation_record_of_the_plan_with_its_errors_stripped():
    """M19: a plan whose records are clear, posted SIMULATION ONLY; the same plan with a body violation in its
    limit records (errors and issues stripped) is refused by the enclosure gate, which reads the records."""
    wall = _box("far wall", "wall", [-3000, 0, 1000], [20, 4000, 2000], 50.0)
    st = program.Station(robot="ur10e", enclosure={"bodies": [wall]})
    example_cable(st)
    be, _ = _backend(st)
    q1 = HOME.copy()
    q1[0] += 0.2
    # a tool mounted first, as a program does (tool-upright round 9: a motion before any tool record is refused)
    from lithocam.studio import api
    tm = api.Session("ur10e")._tool_map()
    prog = program.Program("M", [program.Step("set_tool", {"tool": "W7"}),
                                 program.Step("movej", {"joints": np.degrees(HOME).tolist()}),
                                 program.Step("movej", {"joints": np.degrees(q1).tolist()})])
    ex = program.expand(st, program.load_robot("ur10e"), prog, tm, None, q0=HOME, backend=be)
    assert not ex.has_errors, ex.errors
    # prog: the plan's own program (it is not in st.programs; the gate compares the key with the program's)
    program.gate_records(st, ex, allow_unreachable=True, cable_sim_only=True, prog=prog)
    lim = copy.deepcopy(ex.stats["limits"])
    lim["records"] = list(lim["records"]) + [{
        "move_index": None, "sample": 1, "step": 1, "link_role": "link", "parameter": None, "limit_kind": "clearance",
        "limit_source": "cell body 'far wall panel' (wall, EXAMPLE)", "pair": ["wrist_3_link", "far wall"],
        "measured": 12.0, "limit": 50.0, "margin": -38.0, "unit": "mm", "state": "violation", "certificate": "sampled",
        "proven": True}]
    stripped = dataclasses.replace(ex, errors=[], typed_issues=[], stats=dict(ex.stats, limits=lim))
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st, stripped, allow_unreachable=True, cable_sim_only=True, prog=prog)
    assert "enclosure or zone violation(s) in the plan" in str(e.value)


def test_a_cell_with_two_external_axes_is_refused_not_checked_with_e1_alone():
    """Two driven tables: the body check refuses (a violation record "not checked", the reason named), the plan's
    enclosure check is an error, and the swept pass gives no body result (the gate refuses). One table driven as E1
    carrying the part is supported."""
    st = program.Station(robot="ur10e", enclosure={"bodies": [copy.deepcopy(RACK)]})
    be, _ = _backend(st)
    assert enclosure.ext_axes_problem(be.cell) is None
    be.cell.add_rotary_table("turntable_e1", (0.8, 0.0, 0.2), -6.0, 6.0, 0.5)
    assert enclosure.ext_axes_problem(be.cell) is None
    be.cell.add_rotary_table("turntable_e2", (-0.8, 0.0, 0.2), -6.0, 6.0, 0.5)
    why = enclosure.ext_axes_problem(be.cell)
    assert why and "2 external axes" in why
    seg = program.Segment(0, "t", HOME[None], np.zeros(1, bool), np.ones(1, bool), np.zeros((1, 3)), e1=np.zeros(1))
    recs = enclosure.body_report(be, [seg], enclosure.settings(st))
    assert len(recs) == 1 and recs[0]["state"] == "violation" and "not checked" in recs[0]["certificate"]
    assert "not checked against" in enclosure.record_text(recs[0])
    r = program.load_robot("ur10e")
    fc = enclosure.final_check(r, [], [seg], st, [(0, 0)], be)
    assert any(c == "ENCLOSURE_INVALID" and sev == "error" and "2 external axes" in t for c, sev, _, t, _, _ in
               fc["issues"])
    from lithocam import post
    rr = [post.Rec("tool", {"id": "T", "tcp": np.eye(4).tolist()}), post.Rec("movej", {"q": HOME.tolist()})]
    out = PV.swept_pass(st, rr, r, be)
    assert out["encl_unproven"] == [1] and "encl" not in rr[1].data
