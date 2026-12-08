"""Statue roughing on a two-axis positioner station (step 4): the positioner is planned as a turntable at a fixed E1 tilt
(positioner_plan.effective_station), E2 is the table axis; the positioner clearance class; the post of E1/E2 from that plan.
EXAMPLE parts: a light mushroom on the DKP750-2 HW, a granite-density mushroom on the KP2-HV2600 HW."""
import copy
import math

import numpy as np
import pytest

from cable_example import EXAMPLE_BODY_CLEARANCE, example_cable  # noqa: E402,F401

pytest.importorskip("lithocam.studio.core")
pytest.importorskip("tesseract_robotics")

from lithocam import post  # noqa: E402
from lithocam.studio import cell_limits, load_check, planner, positioner_plan as pp, program, statue_ops  # noqa: E402
from test_statue_studio import cell  # noqa: E402,F401  (the fixture: mushroom STL, tools, part)

HOME = [0, -90, 90, 0, 30, 0]         # the KR 120 folded up over its base, clear of the positioner (EXAMPLE pose); A5 = 30 (A5 = 0 is a singular wrist)
CABLE = {"tilt": {"no_cable": True, "turned_by": "operator"}, "turn": {"no_cable": True, "turned_by": "operator"}}


def _pos_station(tmp, model="DKP750-2 HW", tilt=0.0, clearance=5.0, density=None, **extra):
    load = {"density_kg_m3": density, "fixture_mass_kg": 2.0, "fixture_thickness_mm": 10.0} if density else {}
    pos = {"model": model, "driven": "e1e2", "cable": copy.deepcopy(CABLE), "tilt_deg": tilt, "load": load}
    st = program.Station(robot="kr120", part_path=str(tmp / "part.stl"),
                         stock={"xmin": -56, "xmax": 56, "ymin": -56, "ymax": 56, "zmin": 0, "zmax": 70},
                         tool_library=str(tmp / "tools.csv"), positioner=pos, material="marble",
                         body_clearance=None if clearance is None else {"positioner": clearance}, **extra)
    return example_cable(st)


def _rough_steps(setups="0,0; 90,0"):
    # the tool mounted before the first motion (the tooled stream: a motion before any tool record is refused)
    steps = [program.Step("set_tool", {"tool": "R8"}), program.Step("movej", {"joints": HOME})]
    for k, (tb, tl) in enumerate(statue_ops.parse_setups(setups)):
        steps += [program.Step("setup", {"yaw": tb}),
                  program.Step("statue_rough", {"tool": "R8", "setups": setups, "index": k, "stepdown": 10.0, "stepover": 6.0,
                                                "allowance": 1.0, "stock_cell": 3.0, "facing_deg": 180.0, "feed": 1000.0,
                                                "rpm": 6000.0, "spins": 4, "tolerance": 0.05, "table_radius": 60.0,
                                                "table_height": 20.0}),
                  program.Step("movej", {"joints": HOME})]
    return steps


# ---------------------------------------------------------------- 1: the positioner clearance class
def test_positioner_clearance_class_in_cell_limits():
    assert "positioner" in cell_limits.OBSTACLE_CLASSES
    assert cell_limits.obstacle_class("positioner_turn_link") == "positioner" and cell_limits.body_class("positioner_base_link") is None
    tab, unset = cell_limits.clearance_settings({"positioner": 5.0})
    assert tab[("*", "positioner")] == 5.0 and cell_limits.positioner_gap_mm(tab) == 5.0 and not cell_limits.positioner_clearance_unset({"positioner": 5.0})
    assert cell_limits.positioner_clearance_unset(None) and cell_limits.positioner_clearance_unset({"arm": {"stock": 3.0}})
    # a class scalar covers every obstacle class of that body class only: one class's gap leaves the other body
    # classes at 0 mm off the positioner (audit 2026-12-06 round 2), so every body class needs one
    assert cell_limits.positioner_clearance_unset({"arm": 3.0})
    assert not cell_limits.positioner_clearance_unset({b: 3.0 for b in cell_limits.BODY_CLASSES})
    tab, _ = cell_limits.clearance_settings({"arm": {"positioner": 7.0}})
    assert cell_limits.positioner_gap_mm(tab) == 7.0
    for bad in ({"positioner": -1.0}, {"positioner": "5"}):
        with pytest.raises((ValueError, TypeError)):
            cell_limits.clearance_settings(bad)
    assert "positioner 5 mm" in cell_limits.clearance_text(*cell_limits.clearance_settings({"positioner": 5.0}))
    assert "positioner" not in cell_limits.clearance_text(*cell_limits.clearance_settings({"arm": 3.0}))     # 1-axis text unchanged


def test_no_positioner_clearance_is_the_red_warning(cell):
    tmp, tools, part = cell
    st = _pos_station(tmp, clearance=None)
    e, w = load_check.positioner_problems(st)
    ex = program.expand(st, program.load_robot("kr120"), program.Program("R", [program.Step("movej", {"joints": HOME})]),
                        tools, part)
    assert any("No positioner clearance is set" in m for m in ex.messages), ex.messages
    ok = _pos_station(tmp, clearance=4.0)
    ex2 = program.expand(ok, program.load_robot("kr120"), program.Program("R", [program.Step("movej", {"joints": HOME})]),
                         tools, part)
    assert not any("No positioner clearance" in m for m in ex2.messages)


def test_the_0p6_m_near_contact_is_refused_with_a_clearance_and_clear_without():
    st0 = _pos_station(__import__("pathlib").Path("."), clearance=None)
    be = planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), None,
                             positioner={"model": "DKP750-2 HW", "driven": "e1e2"})
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    # 0.6003 m: 0.35 mm over the plate, clear of the 0.26 mm touch tolerance (touch-is-hit, robot.TOUCH_TOL_MM; at
    # 0.6 m, 0.05 mm over the plate, it is a contact now)
    T[:3, 3] = [0.0, 0.0, 0.6003]
    r = pp.solve_target(be, st0, T, 0.0, 0.0)
    assert r["ok"]                                                    # clear without a gap
    st5 = _pos_station(__import__("pathlib").Path("."), clearance=5.0)
    r5 = pp.solve_target(be, st5, T, 0.0, 0.0)
    assert not r5["ok"] and "positioner clearance of 5 mm" in r5["reason"]
    T[:3, 3] = [0.0, 0.0, 0.75]                                        # 0.75 m: clear by far more than 5 mm
    assert pp.solve_target(be, st5, T, 0.0, 0.0)["ok"]
    # the swept check keeps the gap too: the tool 0.35 mm over the plate is in contact with a 5 mm gap even without motion
    T[:3, 3] = [0.0, 0.0, 0.6003]
    be.cell.set_body_clearance({("*", "positioner"): 5.0}, None)
    assert be.in_collision(r["q"], (0.0, 0.0)) is True and be.in_collision_swept(r["q"], r["q"], (0.0, 0.0), (0.0, 0.0)) is True


# ---------------------------------------------------------------- 2: statue roughing on the positioner
def test_effective_station_is_a_turntable_at_the_fixed_tilt(cell):
    tmp, _, _ = cell
    st = _pos_station(tmp, tilt=30.0)
    eff = pp.effective_station(st)
    assert eff.turntable["driven"] == "e1" and eff.turntable["positioner_derived"] and eff.positioner["fixed_tilt_deg"] == 30.0
    assert eff.turntable["e1_limits_deg"] == [-210.0, 210.0] and "table" in eff.cable_allowance
    import dataclasses
    bare = pp.effective_station(dataclasses.replace(st, cable_allowance=None))             # no arm entry: the turn entry maps to "table"
    assert bare.cable_allowance == {"table": {"no_cable": True, "turned_by": "operator"}}
    W = pp.setup_world_frame(st, 30.0, 0.0)
    assert np.allclose(eff.work_frame(), W, atol=1e-9)
    assert pp.effective_station(eff) is eff                                           # idempotent
    with pytest.raises(Exception):
        pp.effective_station(_pos_station(tmp, tilt=95.0))                              # outside A1 +/-90: refused, not clamped
    be = planner._make_cell_backend(st, program.CELLS)
    assert be.table_axis and be.cell.ext_joints == ["positioner_e2"]


# Measured 2026-12-05 with the collision backend ON (audit B4: the first version ran without one): 224 unreachable-or-colliding
# samples (110 + 114). Re-measured 2026-12-07 (dev/wrist-branch, statue_ops.reach_cut): all 224 lay in the generator's rapids of
# passes whose cuts are beyond the tool's nose reach; those rapids are no longer posted (the link planner joins the gap), so
# nothing is left unreachable and the gate posts the plan with no allow flag. HOME has axis 5 at 30 deg: with axis 5 = 0 the
# wrist is singular. The refusal of unreachable samples with their count stays covered by test_agent_skills.
UNREACHABLE_EXPECTED = 0


@pytest.mark.parametrize("model,tilt,density", [
    pytest.param("DKP750-2 HW", 20.0, 400.0, marks=pytest.mark.xfail(strict=True, reason=(
        "KNOWN GAP (plans/KNOWN_GAPS_0.1.0a3.md, 2026-12-07): the move from HOME into setup 2 keeps the spindle "
        "running and turns axis 1 by 92.6 deg since the last cut, over the 90 deg link travel; the gate refuses it. "
        "a4: stop the spindle (and wait the run-down) on a link that swings axis 1 past the travel"))),
    ("KP2-HV2600 HW", 30.0, 2700.0)])
def test_statue_roughing_on_the_positioner_with_collisions_on_posts_through_the_gate(cell, model, tilt, density):
    tmp, tools, part = cell
    st = _pos_station(tmp, model=model, tilt=tilt, density=density)
    st.body_clearance = dict(EXAMPLE_BODY_CLEARANCE, **st.body_clearance)   # every body class entered (TEST fixture), so it posts
    be = planner.make_backend(st, program.CELLS)
    prog = program.Program("R", _rough_steps())
    ex = program.expand(st, program.load_robot("kr120"), prog, tools, part, backend=be)
    assert ex.collisions is True and not ex.errors, ex.errors[:3]
    assert ex.unreachable == UNREACHABLE_EXPECTED, ex.unreachable
    text = " ".join(ex.messages)
    assert "points unreachable" not in text                                    # re-measured: none left (comment above)
    assert statue_ops.REPORTS["statue_rough[0]"]["moves"] > 0
    # nothing unreachable: the program is written with no allow flag, E1 = the tilt and E2 = the table angle, inside the ranges
    out = program.gate_records(st, ex, prog=prog)            # the plan's own program (its station key)
    mv = [r for r in out if r.kind in ("movej", "movel") and r.data.get("e2") is not None]
    assert mv and all(r.data["e1"] == tilt for r in mv) and {round(r.data["e2"], 3) for r in mv} != {0.0}
    assert pp.record_problems(st, out) == []
    for dialect in ("krl", "rapid"):
        txt = post.write(out, dialect, max_lines=0)
        e1 = [v for v in post.external_axes(txt, dialect, "E1") if v is not None]
        e2 = [v for v in post.external_axes(txt, dialect, "E2") if v is not None]
        assert e1 and all(v == pytest.approx(tilt, abs=1e-3) for v in e1) and len(e2) == len(e1) and max(e2) - min(e2) > 10.0

def test_a_clean_roughing_on_the_positioner_posts_without_any_allowance(cell):
    """Re-audit B4: a clean fixture. EXAMPLE part: a 100 x 100 x 40 mm block under the 70 mm stock, one top-down setup on the
    DKP750-2 HW at tilt 0, collision backend on. Measured 2026-12-05: 0 unreachable or colliding samples, so the gate posts it
    with no allow flag, E1 = 0 and E2 written on every motion."""
    import test_statue_studio as tss
    tmp, tools, _ = cell
    V = np.array([[x, y, z] for z in (0.0, 40.0) for y in (-50.0, 50.0) for x in (-50.0, 50.0)])
    quad = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    F = np.array([t for q in quad for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])
    tss._write_stl(tmp / "part.stl", V, F)
    tris = tss.cam.load_stl(tmp / "part.stl")
    st = _pos_station(tmp, density=400.0)
    # the body clearance of every body class entered (C5: a machine post needs it), the TEST fixture values of
    # cable_example (0 mm, the gap the planner keeps when none is entered), the positioner's 5 mm kept
    from cable_example import EXAMPLE_BODY_CLEARANCE
    st.body_clearance = dict(copy.deepcopy(EXAMPLE_BODY_CLEARANCE), **st.body_clearance)
    # the program is one of the station's: the post gate refuses a plan whose station key is the key of no program of
    # the station now (stale-plan rule, program.gate_records)
    # the tool mounted before the first motion (tool-upright round 9: a motion with no tool record before it is
    # refused, fail closed)
    st.programs = [program.Program("R", [program.Step("set_tool", {"tool": "R8"})] + _rough_steps("0,0"))]
    be = planner.make_backend(st, program.CELLS)
    ex = program.expand(st, program.load_robot("kr120"), st.programs[0], tools,
                        (tris, tss.cam.trimesh(tris)), backend=be)
    prog = st.programs[0]
    assert ex.collisions is True and not ex.errors and ex.unreachable == 0, (ex.errors[:3], ex.unreachable)
    assert statue_ops.REPORTS["statue_rough[0]"]["moves"] > 0
    out = program.gate_records(st, ex, prog=prog)                        # no allow_unreachable, no allow_no_collisions
    mv = [r for r in out if r.kind in ("movej", "movel")]
    assert mv and all(r.data.get("e1") == 0.0 and r.data.get("e2") is not None for r in mv)
    assert pp.record_problems(st, out) == []


def test_the_arm_hitting_the_positioner_turn_link_is_a_collision():
    """Re-audit B4 negative control: the planning backend of a positioner station (E1 fixed, E2 the table axis) reports the
    arm's link 5 inside the turn plate (tool down 50 mm under the plate top, 300 mm off the turn axis). Allowing the
    positioner links against the arm (the ACM mutation) would hide it."""
    import dataclasses
    import pathlib
    from test_positioner_plan import _nearest_mm
    st = dataclasses.replace(_pos_station(pathlib.Path(".")), part_path="")
    be = planner.make_backend(st, program.CELLS)
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [0.3, 0.0, -0.05]
    seed = np.radians(HOME)
    sols = be.cell.ik(pp.effective_station(st).work_frame() @ T, seed)
    q = min(sols, key=lambda v: float(np.linalg.norm(v - seed)))
    assert be.in_collision(q, 0.0) is True
    d = _nearest_mm(be, q, np.zeros(1))
    assert d.get(("link_5", "positioner_turn_link"), 1.0) < 0.0, sorted(d.items())[:8]     # penetration, mm


def test_per_class_positioner_gap_reaches_the_cells_pair_margins():
    """Audit B4 survivor: {"arm": {"positioner": 7}} must become a pair margin of the arm links against the positioner links."""
    from lithocam.robot import Cell
    from lithocam import positioner as pz
    c = Cell("kr120")
    c.add_positioner(pz.load("kp2_hv2600_hw"), {"xyz_mm": [2600.0, 0.0, 0.0], "yaw_deg": 180.0})
    tab, _ = cell_limits.clearance_settings({"arm": {"positioner": 7.0}})
    c.set_body_clearance(tab, None)
    assert c.pair_gap_mm("link_5", "positioner_turn_link") == 7.0 and c.pair_gap_mm("link_5", "positioner_base_link") == 7.0
    assert c.pair_gap_mm("wiresaw_wire", "positioner_turn_link") == 0.0                 # the wire bow has no class: only "positioner" covers it
    m = c.pair_margins()
    assert m[("link_5", "positioner_turn_link")] == 7.0 and not any(a.startswith("positioner") for a, _ in m)
    tab, _ = cell_limits.clearance_settings({"arm": {"positioner": 7.0}, "positioner": 5.0})
    c.set_body_clearance(tab, None)
    assert c.pair_gap_mm("wiresaw_wire", "positioner_turn_link") == 5.0 and c.pair_gap_mm("link_5", "positioner_turn_link") == 7.0
    assert c.pair_gap_mm("link_5", "part") == 0.0 and c.pair_gap_mm("link_5", "turntable_e1_link") == 0.0       # other classes untouched
