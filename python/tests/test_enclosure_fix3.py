# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Enclosure and cone fix round 3 (handoffs/enclosure_fix2_audit.md): a motion's enclosure result is keyed on the
cell's bodies, zones and clearances (a wall moved after planning is refused), a mesh body's file bytes are in the plan
key, the records' external axes beyond E1 are refused, a station file naming a rail is refused, a robot carried by an
axis is refused, the rule-off reason must be text, and a mirrored controller cone does not stand for the cell's cone.
Every enclosure value is EXAMPLE unless a test needs a machine post."""
import copy
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import cellscene, post  # noqa: E402
from lithocam.studio import enclosure, program  # noqa: E402
from lithocam.studio import post_validator as PV  # noqa: E402
from cable_example import example_cable  # noqa: E402

HOME = np.asarray(program.HOME["ur10e"], float)
W = "EXAMPLE"


def _box(name, typ, centre_mm, size_mm, clearance=0.0, source=W):
    return {"name": name, "type": typ, "shape": "box", "size_mm": list(size_mm),
            "origin": {"xyz": list(centre_mm), "rpy": [0, 0, 0]}, "clearance_mm": clearance, "source": source}


def _backend(st):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    be = planner.make_backend(st, program.CELLS)
    if be is None:
        pytest.skip("collision checks need tesseract-robotics")
    be.set_tool_mode("spindle")
    errs, _ = cellscene.prepare(be, st)
    assert errs == [], errs
    return be


def test_a_wall_moved_onto_the_robot_after_planning_is_refused():
    """Plan against a far wall; move the wall onto the robot, or raise its clearance: the records' enclosure results
    are stale and both the validator and gate_records refuse (until 2026-12-07 both passed)."""
    wall = _box("far wall", "wall", [-3000, 0, 1000], [20, 4000, 2000], 50.0)
    st = program.Station(robot="ur10e", enclosure={"bodies": [wall]})
    example_cable(st)
    be = _backend(st)
    q1 = HOME.copy()
    q1[0] += 0.2
    # a tool mounted first, as a program does (tool-upright round 9: a motion before any tool record is refused)
    from lithocam.studio import api
    tm = api.Session("ur10e")._tool_map()
    prog = program.Program("M", [program.Step("set_tool", {"tool": "W7"}),
                                 program.Step("movej", {"joints": np.degrees(HOME).tolist()}),
                                 program.Step("movej", {"joints": np.degrees(q1).tolist()})])
    st.programs = [prog]                     # the program of the station (the C9 station key holds it)
    r = program.load_robot("ur10e")
    ex = program.expand(st, r, prog, tm, None, q0=HOME, backend=be)
    assert not ex.has_errors, ex.errors
    assert PV.validate(st, ex.records, r, require_swept=False) is None
    program.gate_records(st, ex, allow_unreachable=True, cable_sim_only=True)
    moved = copy.deepcopy(st)
    moved.enclosure["bodies"][0].update(size_mm=[2000, 2000, 2000], origin={"xyz": [0, 0, 500], "rpy": [0, 0, 0]})
    wider = copy.deepcopy(st)
    wider.enclosure["bodies"][0]["clearance_mm"] = 5000.0
    classed = copy.deepcopy(st)
    classed.body_clearance = {"arm": {"pedestal": 4000.0}}
    for st2 in (moved, wider, classed):
        v = PV.validate(st2, ex.records, r, require_swept=False)
        assert v is not None and "no enclosure-body check of this motion as posted" in v[0], v
        with pytest.raises(program.PostRefused) as e:
            program.gate_records(st2, ex, allow_unreachable=True, cable_sim_only=True)
        # the plan's station key holds the whole station since the C9 key (enclosure round 4): the gate refuses the
        # changed cell as a stale plan first; the validator above names the stale enclosure-body result
        assert "the station or the program changed since the plan was made" in str(e.value), str(e.value)


def test_a_mesh_body_edited_on_disk_changes_the_plan_key(tmp_path):
    def stl(size):
        s = float(size)
        return ("solid w\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex {s} 0 0\nvertex 0 {s} 0\nendloop\n"
                "endfacet\nendsolid w\n".format(s=s))
    p = tmp_path / "wall.stl"
    p.write_text(stl(100))
    body = {"name": "wall", "type": "wall", "shape": "mesh", "mesh": str(p), "scale": 1.0,
            "origin": {"xyz": [-3000, 0, 0], "rpy": [0, 0, 0]}, "clearance_mm": 50.0, "source": W}
    st = program.Station(robot="ur10e", enclosure={"bodies": [body]})
    prog = program.Program("P", [program.Step("movej", {"joints": [0, -90, 90, -90, -90, 0]})])
    k1, d1 = program.station_key(st, prog, True), enclosure.verdict_digest(st)
    p.write_text(stl(5000))
    k2, d2 = program.station_key(st, prog, True), enclosure.verdict_digest(st)
    assert k1 != k2 and d1 != d2
    # no mesh body: the key as before (a station file keeps its key)
    assert enclosure.mesh_digests(program.Station(robot="ur10e")) == {}


TD_OK = {"cone": {"name": "down", "preset": "tool_down", "half_angle_deg": 60.0, "source": "measured"}}


def test_records_driving_an_axis_beyond_e1_are_refused_everywhere():
    """A start record declaring a rail as E2, or a motion driving E2: final_check, the enclosure gate and the
    validator refuse with the reason (until 2026-12-07 all passed and 11 records were posted)."""
    st = program.Station(robot="ur10e", tool_direction=copy.deepcopy(TD_OK))
    r = program.load_robot("ur10e")
    tool = post.Rec("tool", {"id": "T", "tcp": np.eye(4).tolist()})
    ok = [post.Rec("start", {"name": "x", "axes": {"e1": "table"}}), tool, post.Rec("movej", {"q": HOME.tolist()})]
    assert enclosure.records_axes_problem(ok) is None
    rail = [post.Rec("start", {"name": "x", "axes": {"e1": "table", "e2": "rail"}}), tool,
            post.Rec("movej", {"q": HOME.tolist()})]
    e2 = [post.Rec("start", {"name": "x"}), tool, post.Rec("movej", {"q": HOME.tolist()}),
          post.Rec("movej", {"q": HOME.tolist(), "e2": 90.0})]
    robot_axis = [post.Rec("start", {"name": "x", "axes": {"e1": "rail"}}), tool, post.Rec("movej", {"q": HOME.tolist()})]
    for recs, words in ((rail, "declares the external axes"), (e2, "drives the external axis E2"),
                        (robot_axis, "declares the external axes")):
        fc = enclosure.final_check(r, recs, [], st, [(0, 0)], None)
        assert any(c == "ENCLOSURE_INVALID" and sev == "error" and words in t for c, sev, _, t, _, _ in fc["issues"])
        why, _, _, _ = enclosure.gate(st, SimpleNamespace(records=recs, stats={}), sim_ok=True, robot=r)
        assert why and words in why, why
        v = PV.validate(st, recs, r, require_swept=False)
        assert v is not None and words in v[0], v


def test_a_station_file_naming_a_rail_or_positioner_is_refused():
    # "positioner" is a modelled Station field since the dev/positioner merge (a two-axis tilt-turn positioner, E1/E2);
    # the axis names lithocam still does not model stay refused
    for key in ("rail", "positioners", "track"):
        with pytest.raises(ValueError) as e:
            program.Station.from_json('{"robot": "ur10e", "%s": {"length_mm": 3000}}' % key)
        assert repr(key) in str(e.value)
    # a positioner entry that names no known model is never planned as a turntable or dropped: refused at load naming
    # positioner.model (S4 2026-12-07: it loaded silently and raised a raw KeyError later, in station_axes)
    with pytest.raises(ValueError, match=r"station: positioner\.model is not entered \(known: "):
        program.Station.from_json('{"robot": "kr120", "positioner": {"length_mm": 3000}}')
    with pytest.raises(ValueError, match=r"station: positioner\.model 'KP9-NONE' is no known positioner"):
        program.Station.from_json('{"robot": "kr120", "positioner": {"model": "KP9-NONE"}}')
    with pytest.raises(ValueError, match=r"station: positioner must be an object with a 'model'"):
        program.Station.from_json('{"robot": "kr120", "positioner": "kp2_hv2600_hw"}')
    assert program.Station.from_json('{"robot": "kr120", "positioner": {"model": "kp2_hv2600_hw"}}').positioner
    with pytest.raises(ValueError) as e:
        program.Station.from_json('{"robot": "ur10e", "cell_extra": 1, "tool_direction": %s}' % (
            __import__("json").dumps(TD_OK)))
    assert "'cell_extra'" in str(e.value)
    assert program.Station.from_json('{"robot": "ur10e", "title": "Disc comb"}').robot == "ur10e"


def test_a_prismatic_rail_carrying_the_robot_is_refused():
    """E2_05_EXT_ROBOT: one external axis, a rail under base_link: refused (the zones and cone use the robot base as
    the world). A table carrying the part on the same cell is supported."""
    from tesseract_robotics.tesseract_common import Isometry3d, Translation3d
    from tesseract_robotics.tesseract_environment import AddLinkCommand, MoveJointCommand
    from tesseract_robotics.tesseract_scene_graph import Joint, JointLimits, JointType_PRISMATIC, Link
    st = program.Station(robot="ur10e", enclosure={"bodies": [_box("rack", "tool_rack", [1150, 174, 600],
                                                                   [200, 400, 600], 100.0)]})
    be = _backend(st)
    cell = be.cell
    assert enclosure.ext_axes_problem(cell) is None
    j = Joint("rail_x")
    j.parent_link_name, j.child_link_name = "world", "rail_x_link"
    j.type = JointType_PRISMATIC
    j.axis = np.array([1.0, 0.0, 0.0])
    j.limits = JointLimits(-1.0, 1.0, 0.0, 0.5, 1.0, 1.0)
    j.parent_to_joint_origin_transform = Isometry3d.Identity() * Translation3d(0.0, 0.0, 0.0)
    assert cell.env.applyCommand(AddLinkCommand(Link("rail_x_link"), j))
    cell.ext_joints.append("rail_x")
    assert enclosure.ext_axes_problem(cell) is None          # the rail carries nothing yet
    assert cell.env.applyCommand(MoveJointCommand("world-base", "rail_x_link"))
    why = enclosure.ext_axes_problem(cell)
    assert why and "rail_x carries the robot" in why, why


def test_the_rule_off_reason_must_be_written_text():
    for reason in (True, 123, 1.5, ["x"], "   ", ""):
        st = program.Station(robot="ur10e", tool_direction={"default_rule": {"off": True, "reason": reason}})
        o = enclosure.orientation_limits(st)
        assert o["rule_on"] and o["rule_off_reason"] is None
        assert any("without a written reason" in t for _, t in o["errors"]), (reason, o["errors"])
        why, _, _, _ = enclosure.gate(st, SimpleNamespace(records=[], stats={}), sim_ok=False)
        assert why and "without a written reason" in why
    st = program.Station(robot="ur10e", tool_direction={"default_rule": {"off": True, "reason": " underside "}})
    assert enclosure.orientation_limits(st)["rule_off_reason"] == "underside"


CTRL = {"maker": "UR", "function": "Tool Direction", "axis": [0, 0, 1], "half_angle_deg": 175.0, "margin_deg": 5.0,
        "source": "controller screen"}
OFF = {"off": True, "reason": "inverted mounting, underside milling"}


def test_a_controller_cone_alone_does_not_stand_for_the_cell_cone():
    """Owner rule (2026-12-05): the rule off needs a written reason and then a cell cone. A mirrored controller cone
    (half 175, margin 5: 170 deg) alone leaves the cone required: the machine post is refused, simulation is noted.
    With a cell cone the requirement is met and the controller cone narrows it further (both in force)."""
    ex = SimpleNamespace(records=[], stats={})
    st = program.Station(robot="ur10e", tool_direction={"default_rule": dict(OFF), "controller": dict(CTRL)})
    o = enclosure.orientation_limits(st)
    assert not o["rule_on"] and o["cone_required"] and o["errors"] == []
    assert [c.limit_deg for c in o["cones"]] == [170.0]
    why, place, _, _ = enclosure.gate(st, ex, sim_ok=False)
    assert why and "a cone is required" in why and place == ("station", {"name": "tool_direction"})
    why, _, _, sim = enclosure.gate(st, ex, sim_ok=True)
    assert why is None and any("tool-direction cone" in s for s in sim)
    st.tool_direction["cone"] = {"name": "Up", "preset": "upward_milling", "half_angle_deg": 60.0,
                                 "source": "measured"}
    o = enclosure.orientation_limits(st)
    assert not o["cone_required"] and o["errors"] == []
    assert sorted(c.source for c in o["cones"]) == ["cell cone", "mirrored controller"]
    assert min(c.limit_deg for c in o["cones"]) == 60.0
    why, _, _, sim = enclosure.gate(st, ex, sim_ok=False)
    assert why is None and sim == []


def test_home_direction_of_two_intersecting_cones_lies_in_both():
    """Open item of rounds 1-2: a cell cone tipped 40 deg (limit 25) and a cone straight down (limit 30): neither axis
    lies in the other cone; the home direction lies in both (until 2026-12-07 straight down, 40 deg from the first).
    One cone, or the rule alone: unchanged."""
    from lithocam.studio import upright
    t = np.radians(40.0)
    c1 = upright.Cone((float(np.sin(t)), 0.0, float(-np.cos(t))), 25.0, "cone 'tipped'", "cell cone")
    c2 = upright.Cone((0.0, 0.0, -1.0), 30.0, "controller cone", "mirrored controller")
    d = upright.home_direction((c1, c2))
    for c in (c1, c2):
        assert np.degrees(np.arccos(np.clip(d @ np.asarray(c.axis), -1, 1))) <= c.limit_deg + 1e-6
    assert np.allclose(upright.home_direction((upright.RULE,)), [0, 0, -1])
    assert np.allclose(upright.home_direction((upright.RULE, c1)), c1.axis)
