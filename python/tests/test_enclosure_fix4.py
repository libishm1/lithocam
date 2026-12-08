# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Enclosure and cone fix round 4 (handoffs/enclosure_fix3_audit.md): the plan key and the enclosure results' digest
hold the whole station and the bytes of every file it references (fail closed), the swept result's key holds the
previous row's table angle, external axes beyond E1 by role or a zero value are refused, and the home direction of
the cones in force is found inside all of them or refused. Every enclosure value is EXAMPLE unless a post needs one."""
import copy
import dataclasses
import json
import math

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import cellscene, post  # noqa: E402
from lithocam.studio import enclosure, program, upright  # noqa: E402
from lithocam.studio import post_validator as PV  # noqa: E402
from cable_example import example_cable  # noqa: E402

HOME = np.asarray(program.HOME["ur10e"], float)
W = "EXAMPLE"
PROG = program.Program("P", [program.Step("movej", {"joints": [0, -90, 90, -90, -90, 0]})])


def _box(name, typ, centre_mm, size_mm, clearance=0.0, source=W):
    return {"name": name, "type": typ, "shape": "box", "size_mm": list(size_mm),
            "origin": {"xyz": list(centre_mm), "rpy": [0, 0, 0]}, "clearance_mm": clearance, "source": source}


def _cube_stl(path, size_mm, centre=(0.0, 0.0, 0.0)):
    """A closed ASCII STL cube (mm)."""
    h = size_mm / 2.0
    c = np.asarray(centre, float)
    V = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)]) + c
    F = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
         (1, 5, 7), (1, 7, 3)]
    lines = ["solid c"]
    for a, b, d in F:
        n = np.cross(V[b] - V[a], V[d] - V[a])
        n = n / np.linalg.norm(n)
        lines += ["facet normal {} {} {}".format(*n), "outer loop"] + \
                 ["vertex {} {} {}".format(*V[i]) for i in (a, b, d)] + ["endloop", "endfacet"]
    path.write_text("\n".join(lines + ["endsolid c"]) + "\n")


def _changed(v):
    """A value other than v of a like kind (the generic field probe)."""
    if v is None:
        return {"probe": 1}
    if isinstance(v, bool):
        return not v
    if isinstance(v, (int, float)):
        return v + 1.5
    if isinstance(v, str):
        return v + "_probe"
    if isinstance(v, list):
        return list(v) + [1.0]
    if isinstance(v, dict):
        return dict(v, probe=1)
    raise AssertionError(type(v))


def test_every_station_field_changes_the_key_and_the_digest():
    """E3_08: each station field (all but the listed exclusions, each with its reason) changes both the plan key and
    the enclosure results' digest; the listed exclusions change neither."""
    base = program.Station(robot="ur10e")
    k0, d0 = program.station_key(base, PROG, True), enclosure.verdict_digest(base)
    assert k0 == program.station_key(base, PROG, True) and d0 == enclosure.verdict_digest(base)
    names = [f.name for f in dataclasses.fields(program.Station)]
    for name in names:
        st = copy.deepcopy(base)
        if name == "programs":
            st.programs = [program.Program("Other")]
        else:
            setattr(st, name, _changed(getattr(base, name)))
        k, d = program.station_key(st, PROG, True), enclosure.verdict_digest(st)
        if name in program.KEY_EXCLUDED:
            assert program.KEY_EXCLUDED[name] and (k, d) == (k0, d0), name
        else:
            assert k != k0 and d != d0, name
    for name in ("spindle", "work_rpy", "tool_length", "tool_extensions", "stock", "part_model", "collision_part",
                 "turntable", "work_xyz", "table", "floor_z_mm", "fixtures", "end_effector", "part_path"):
        assert name in names and name not in program.KEY_EXCLUDED
    # an empty enclosure or cone is none (every reader tests it for truth)
    for name in program.KEY_EMPTY_AS_NONE:
        st = copy.deepcopy(base)
        setattr(st, name, {})
        assert program.station_key(st, PROG, True) == k0


def test_referenced_file_bytes_are_in_the_key_and_a_missing_file_never_matches(tmp_path):
    """Edited bytes at the same path: an end-effector file and the mesh file it names, a fixture STL, the part, the
    tool library: the key and the digest change. A missing file: two keys of the same station differ."""
    clamp, part, lib, ee, eemesh = (tmp_path / n for n in ("clamp.stl", "part.stl", "tools.csv", "ee.json",
                                                            "ee_body.stl"))
    _cube_stl(clamp, 20.0)
    _cube_stl(part, 100.0)
    lib.write_text("id,kind\nT1,ball\n")
    _cube_stl(eemesh, 20.0)
    ee.write_text(json.dumps({"bodies": [{"name": "b", "shape": "mesh", "file": "ee_body.stl"}]}))
    st = program.Station(robot="ur10e", part_path=str(part), tool_library=str(lib), end_effector=str(ee),
                         fixtures=[{"name": "clamp", "mesh": str(clamp), "scale": 1.0,
                                    "origin": {"xyz": [0, 0, 0], "rpy": [0, 0, 0]}}])
    files = program.referenced_files(st)
    assert any(w.startswith("end_effector>") and w.endswith("ee_body.stl") for w in files), files
    for f, edit in ((clamp, lambda: _cube_stl(clamp, 250.0)), (part, lambda: _cube_stl(part, 101.0)),
                    (lib, lambda: lib.write_text("id,kind\nT1,flat\n")),
                    (ee, lambda: ee.write_text(json.dumps({"bodies": [{"name": "b", "shape": "mesh",
                                                                       "file": "ee_body.stl", "scale": 60.0}]}))),
                    (eemesh, lambda: _cube_stl(eemesh, 1200.0))):
        k, d = program.station_key(st, PROG, True), enclosure.verdict_digest(st)
        edit()
        assert program.station_key(st, PROG, True) != k and enclosure.verdict_digest(st) != d, f.name
    clamp.unlink()
    assert program.station_key(st, PROG, True) != program.station_key(st, PROG, True)
    assert "unreadable:" in program.file_sha256(clamp)


@pytest.fixture(scope="module")
def planned():
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    wall = _box("far wall", "wall", [-3000, 0, 1000], [20, 4000, 2000], 50.0)
    st = program.Station(robot="ur10e", enclosure={"bodies": [wall]})
    example_cable(st)
    be = planner.make_backend(st, program.CELLS)
    if be is None:
        pytest.skip("collision checks need tesseract-robotics")
    be.set_tool_mode("spindle")
    errs, _ = cellscene.prepare(be, st)
    assert errs == [], errs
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
    return st, ex, r


@pytest.mark.parametrize("change", ["spindle", "work_rpy", "tool_length", "end_effector"])
def test_a_stale_spindle_work_rotation_or_end_effector_is_refused(planned, change, tmp_path):
    """The audit's live proofs: a 900 mm spindle, the work frame turned 90 deg, an end-effector file edited on disk
    (here: named after planning), a tool length: the enclosure results of the plan are stale, the validator and
    gate_records refuse."""
    st, ex, r = planned
    st2 = copy.deepcopy(st)
    if change == "spindle":
        st2.spindle = "kr120_saw_head"           # another spindle preset than the cell default the plan used
    elif change == "work_rpy":
        st2.work_rpy = [0.0, 0.0, 90.0]
    elif change == "tool_length":
        st2.tool_length = 1200.0
    else:
        ee = tmp_path / "ee.json"
        ee.write_text(json.dumps({"bodies": []}))
        st2.end_effector = str(ee)
    assert enclosure.verdict_digest(st2) != enclosure.verdict_digest(st)
    v = PV.validate(st2, ex.records, r, require_swept=False)
    assert v is not None and "no enclosure-body check of this motion as posted" in v[0], v
    with pytest.raises(program.PostRefused):
        program.gate_records(st2, ex, allow_unreachable=True, cable_sim_only=True)


def test_the_previous_rows_table_angle_is_in_the_swept_key(planned):
    """The swept pass turns the table from the previous row's angle: changing it (0 -> 90 deg) with the row's own
    unchanged changes the key (until 2026-12-07 it did not)."""
    st, ex, r = planned
    rows, _ = PV.walk(st, ex.records, r)
    n = next(i for i, row in enumerate(rows) if row["prev"] is not None)
    k = PV.encl_key(rows, n, "s")
    p = rows[rows[n]["prev"]]
    p["table_deg"] = 90.0 if p.get("table_deg") in (None, 0.0) else 0.0
    assert PV.encl_key(rows, n, "s") != k
    p["yaw"] = (p.get("yaw") or 0.0) + 1.0
    rows[n]["tcp"] = np.eye(4)
    assert len({k, PV.encl_key(rows, n, "s")}) == 2


def test_an_edited_fixture_stl_makes_session_post_plan_again_and_refuse(tmp_path):
    """The audit's end-to-end proof: simulate with a 20 mm fixture, overwrite the STL with a 250 mm cube at the
    tool: Session.post plans again (the key holds the bytes) and refuses on the fixture."""
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import api
    clamp = tmp_path / "clamp.stl"
    _cube_stl(clamp, 20.0)
    s = api.Session("ur10e")
    r = program.load_robot("ur10e")
    q1 = HOME.copy()
    q1[0] += 0.2
    r.tcp_offset = np.eye(4)
    flange = np.asarray(r.tcp(HOME), float)[:3, 3]                       # m, robot base
    tip_w = (np.linalg.inv(s.station.work_frame()) @ np.r_[flange, 1.0])[:3] * 1000.0     # mm, work frame
    s.station.fixtures = [{"name": "clamp", "mesh": str(clamp), "scale": 1.0,
                           "origin": {"xyz": [-2000.0, 0.0, 0.0], "rpy": [0, 0, 0]}}]
    s.add_target("a", joints=np.degrees(HOME).tolist())
    s.add_target("b", joints=np.degrees(q1).tolist())
    p = s.program("M")
    p.add("set_tool", tool="W7")                 # a milling tool: the spindle mode (not the cell's wire bow)
    p.add("movej", target="a")
    p.add("movej", target="b")
    example_cable(s)
    res = s.simulate("M", collisions=True)
    assert res.ok, res.errors
    k = res.expansion.key
    _cube_stl(clamp, 250.0, centre=tip_w + np.array([2000.0, 0.0, 0.0]))
    assert program.station_key(s.station, s.station.programs[-1], True) != k
    with pytest.raises(api.ApiError) as e:
        s.post("M", "urscript", collisions=True)
    assert "fixture_clamp" in str(e.value) or "collision" in str(e.value).lower(), str(e.value)


def test_axes_beyond_e1_by_role_or_a_zero_value_are_refused():
    """E3_03: a start record naming E2 a turntable; E3_05: a motion with e2 = 0.0 (a printing move's first value)."""
    tool = post.Rec("tool", {"id": "T", "tcp": np.eye(4).tolist()})
    two = [post.Rec("start", {"name": "x", "axes": {"e1": "table", "e2": "turntable"}}), tool]
    zero = [post.Rec("start", {"name": "x"}), tool, post.Rec("movel", {"q": HOME.tolist(), "e2": 0.0})]
    assert "declares the external axes" in (enclosure.records_axes_problem(two) or "")
    assert "drives the external axis E2 (0.0)" in (enclosure.records_axes_problem(zero) or "")


# ------------------------------------------------------------------ the home direction of the cones in force
def _cone(ax, lim, name="c", src="cell cone"):
    a = np.asarray(ax, float)
    return upright.Cone(tuple(a / np.linalg.norm(a)), float(lim), name, src)


def _check_inside(cones, d):
    for c in cones:
        assert math.degrees(math.acos(max(-1.0, min(1.0, float(d @ np.asarray(c.axis)))))) <= c.limit_deg, c
    if any(c.is_rule for c in cones):
        assert d[2] <= 0.0


def test_the_search_covers_the_sphere_to_its_stated_radius():
    F = upright.fibonacci_sphere(upright.SEARCH_N)
    R = np.random.default_rng(3).normal(size=(20000, 3))
    R /= np.linalg.norm(R, axis=1)[:, None]
    worst = max(float(np.degrees(np.arccos(np.clip((R[i:i + 2000] @ F.T).max(1), -1, 1))).max())
                for i in range(0, len(R), 2000))
    assert worst < upright.COVER_DEG


def test_disjoint_cones_are_refused_by_name():
    t = math.radians(40.0)
    e, w = _cone([math.sin(t), 0, -math.cos(t)], 10, "cone 'E'"), _cone([-math.sin(t), 0, -math.cos(t)], 10, "cone 'W'")
    with pytest.raises(upright.NoCommonDirection) as x:
        upright.home_direction((e, w))
    assert "cone 'E'" in str(x.value) and "cone 'W'" in str(x.value) and "no direction in common" in str(x.value)
    st = program.Station(robot="ur10e", tool_direction={
        "cone": {"name": "E", "axis": list(e.axis), "half_angle_deg": 10.0, "source": "measured"},
        "controller": {"maker": "UR", "function": "TD", "axis": list(w.axis), "half_angle_deg": 15.0,
                       "margin_deg": 5.0, "source": "controller screen"}})
    o = enclosure.orientation_limits(st)
    assert any("no direction in common" in t for _, t in o["errors"]), o["errors"]


def test_three_cone_intersections_are_found():
    """The audit's 13-of-500 triples (RULE, c1, c2): each built around a witness inside all three; the search returns
    a direction inside every cone, below horizontal. The audit's own example included."""
    rng = np.random.default_rng(7)
    triples = [(upright.RULE, _cone([0.194, 0.964, -0.183], 89.0), _cone([0.61, -0.748, 0.261], 63.3))]
    while len(triples) < 60:
        w = rng.normal(size=3)
        w[2] = -abs(w[2])
        w /= np.linalg.norm(w)
        cs = []
        for _ in range(2):
            a = rng.normal(size=3)
            a /= np.linalg.norm(a)
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(a @ w)))))
            if ang + 2.0 >= 180.0:
                break
            cs.append(_cone(a, ang + 2.0))
        if len(cs) == 2 and all(math.degrees(math.acos(float(np.clip(np.asarray(c.axis) @ np.asarray(o.axis), -1, 1))))
                                > c.limit_deg for c in cs for o in [upright.RULE] + cs if o is not c):
            triples.append((upright.RULE,) + tuple(cs))
    for cones in triples:
        _check_inside(cones, upright.home_direction(cones))


def test_opposite_axes_that_overlap_and_the_horizontal_edge():
    """RULE (90 deg about down) with an upward cone of 100 deg: a 10 deg band below horizontal, found. Two cones that
    meet only 0.0002..0.0005 deg above horizontal under the rule: refused (until 2026-12-07 z = +6.5e-6 came back)."""
    cones = (upright.RULE, _cone([0, 0, 1], 100.0, "up"))
    d = upright.home_direction(cones)
    _check_inside(cones, d)
    a89, a91 = math.radians(89.0), math.radians(91.0)
    tight = (upright.RULE, _cone([math.sin(a89), 0, -math.cos(a89)], 1.0005, "c89"),
             _cone([math.sin(a91), 0, -math.cos(a91)], 0.99975, "c91"))
    with pytest.raises(upright.NoCommonDirection):
        upright.home_direction(tight)
    # rule alone and one cone keep the routes' directions
    assert np.allclose(upright.home_direction((upright.RULE,)), [0, 0, -1])
    t = math.radians(40.0)
    c1 = _cone([math.sin(t), 0, -math.cos(t)], 25.0)
    assert np.allclose(upright.home_direction((upright.RULE, c1)), c1.axis)
    # a cone axis a rounding step above horizontal (z = 1e-17: acos gives exactly 90 deg from down) is not taken
    # under the rule: strict z <= 0, no slack upward
    hi = (upright.RULE, upright.Cone((1.0, 0.0, 1e-17), 5.0, "cone 'edge'", "cell cone"))
    d = upright.home_direction(hi)
    assert d[2] <= 0.0
    _check_inside(hi, d)
