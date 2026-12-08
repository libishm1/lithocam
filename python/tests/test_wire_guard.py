# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The wire saw's stock guard and the stations that do not opt in (task 3b, review R1 to R5, owner fix 1)."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from lithocam import endeffector as E
from lithocam.studio import cell_limits, program

ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------------ R1
# The plans of the two wire stations without an end effector, measured with the same core, collisions on, no plan
# cache: joint samples (rounded to 1e-6 rad) and record kinds in order, both sha1 (first 12 hex). Updated from 8abfa11
# after: f6ae8dc (EXAMPLE link_limits/unwind added to both stations, splitting links > 90 deg), 784e500 (swept checks
# on wire moves), and 8a01b34 (wrist_scope on deferred table-index links). Neither station runs the wire stock guard.
BASE_8ABFA11 = {
    "wire_turntable_kr120.lcs.json": {"ok": True, "errors": 0, "unreachable": 0, "segments": 12, "samples": 1079,
                                      "records": 286, "q_sha1": "4d95e2a2d4b8", "kinds_sha1": "9fa170e9b0ed"},
    "wire_turntable_ur10e.lcs.json": {"ok": False, "errors": 5, "unreachable": 372, "segments": 12, "samples": 935,
                                      "records": 452, "q_sha1": "3bbdc1f68f8e", "kinds_sha1": "7ce5f0e7bc71"},
}


@pytest.mark.parametrize("name", sorted(BASE_8ABFA11))
def test_wire_stations_without_end_effector_plan_as_on_8abfa11(name):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import api
    s = api.Session.open(ROOT / "examples" / "studio" / name)
    assert not s.station.end_effector
    prog = s.station.programs[0]
    r = s.simulate(prog.name if hasattr(prog, "name") else prog["name"], collisions=True)
    ex = r.expansion
    assert not any("wire clearance" in m for m in r.messages) and not ex.stats.get("wire_stock_missing")
    hq = hashlib.sha1()
    for sg in ex.segments:
        hq.update(np.round(np.asarray(sg.q, float), 6).tobytes())
    got = {"ok": bool(r.ok), "errors": len(r.errors), "unreachable": int(ex.unreachable),
           "segments": len(ex.segments), "samples": int(sum(len(sg.q) for sg in ex.segments)),
           "records": len(ex.records), "q_sha1": hq.hexdigest()[:12],
           "kinds_sha1": hashlib.sha1("|".join(rc.kind for rc in ex.records).encode()).hexdigest()[:12]}
    assert got == BASE_8ABFA11[name], (got, r.errors[:3])


# ------------------------------------------------------------------------------------------------ fixtures
class _Clear:
    """A collision backend with nothing in it: every verdict comes from the wire guard."""
    checks_collision = True
    table_axis = False

    def __init__(self):
        self.placed = []

    def in_collision(self, q, e1=None):
        return False

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        return False

    def place_part(self, work, yaw):
        self.placed.append(float(yaw))


def _bow_file(tmp_path):
    """The KR120 cell's own bow saw as an end-effector file (from_bow: plate, 980 mm beam at z 65, arms, pulleys,
    motor; wire at z 600 from x -400 to 400) with a 7 mm wire."""
    d = E.from_bow("kr120")
    d["wire"]["diameter_mm"] = 7.0
    p = tmp_path / "bow_kr120_cell.json"
    E.write(d, p)
    return p


def _station(tmp_path, stock, work_x=1.4):
    st = program.Station(robot="kr120")
    st.work_xyz = [work_x, 0.0, 0.0]
    st.stock = dict(stock)
    st.end_effector = str(_bow_file(tmp_path))
    return st


def _q_for(robot, st, P_mm, R):
    """Joints that put tool0 at part-frame position P (mm) and rotation R (table at 0)."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(P_mm, float) / 1000.0
    Tw = st.work_frame() @ T
    robot.tcp_offset = np.eye(4)
    q, ok = robot.solve_pose(Tw, program.HOME["kr120"])
    assert ok
    return np.asarray(q, float)


DOWN_X = np.diag([1.0, -1.0, -1.0])                                   # tool x = part x, tool z down
DOWN_Y = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])   # tool x = part y, tool z down


# ------------------------------------------------------------------------------------------------ R3
def test_bow_beam_crossing_the_block_with_no_corner_inside_is_refused(tmp_path):
    """The 980 mm beam (tool z 30..100, y -35..35) passes through a 40 x 40 x 40 mm block at tool x 150..190: the
    block lies inside the beam, no beam corner, rim sample or guide point is inside the block, the wire is 500 mm
    away. Checked as a body, the beam is refused (on a cutting move too: check_wire False)."""
    robot = program.load_robot("kr120")
    x0, z0 = 300.0, 1000.0
    stock = {"xmin": x0 + 150, "xmax": x0 + 190, "ymin": -20.0, "ymax": 20.0, "zmin": z0 - 85, "zmax": z0 - 45}
    st = _station(tmp_path, stock)
    q = _q_for(robot, st, [x0, 0.0, z0], DOWN_X)
    pts = program.wire_guard_points("kr120", robot, st.end_effector)
    G = np.c_[pts, np.ones(len(pts))] @ (np.linalg.inv(st.work_frame()) @ robot.tcp_many([q])[0]).T
    P = G[:, :3] * 1000.0
    lo = np.array([stock["xmin"], stock["ymin"], stock["zmin"]]) - 2.0
    hi = np.array([stock["xmax"], stock["ymax"], stock["zmax"]]) + 2.0
    assert not np.any(np.all((P >= lo) & (P <= hi), axis=1))           # no sample point in the block (the old miss)
    for check_wire in (True, False):
        g = program._make_wire_stock_guard(st, robot, _Clear(), [0.0], 3.5, check_wire=check_wire, clearance_mm=2.0)
        assert g.in_collision(q), check_wire
    g = program._make_wire_stock_guard(st, robot, _Clear(), [0.0], 3.5, check_wire=True, clearance_mm=2.0)
    c = g.verdict_contact(q)
    assert c["a"] == "bow body beam" and c["b"] == "stock box" and c["gap_mm"] == 0.0


# ------------------------------------------------------------------------------------------------ R4
def test_a_move_that_clips_a_corner_between_two_samples_is_refused(tmp_path):
    """Axis 1 turns 0.9 deg (one sample interval of 1 deg): the radial wire sweeps about 12 mm sideways at its middle.
    A 6 mm block on the wire's middle at mid-move is 6 mm clear of the wire at both ends of the move, inside it
    in the middle. Refused; the same move with the block 80 mm aside is proven clear (not refused)."""
    robot = program.load_robot("kr120")
    x0, z0 = 200.0, 1000.0                    # tool0; the wire's middle at (x0, 0, z0 - 600)
    blk = lambda y: {"xmin": x0 - 3, "xmax": x0 + 3, "ymin": y - 3, "ymax": y + 3,      # noqa: E731
                     "zmin": z0 - 603, "zmax": z0 - 597}
    st = _station(tmp_path, blk(0.0))
    qm = _q_for(robot, st, [x0, 0.0, z0], DOWN_X)
    qa, qb = qm.copy(), qm.copy()
    qa[0] -= math.radians(0.45)
    qb[0] += math.radians(0.45)
    g = program._make_wire_stock_guard(st, robot, _Clear(), [0.0], 3.5, check_wire=True, clearance_mm=2.0)
    assert not g.in_collision(qa) and not g.in_collision(qb)          # both samples keep the gap
    assert g.in_collision(qm)
    assert g.in_collision_swept(qa, qb)
    assert bool(g.in_collision_swept_many([qa], [qb])[0])
    st2 = _station(tmp_path, blk(80.0))
    g2 = program._make_wire_stock_guard(st2, robot, _Clear(), [0.0], 3.5, check_wire=True, clearance_mm=2.0)
    assert not g2.in_collision_swept(qa, qb)


# ------------------------------------------------------------------------------------------------ R2
def _turn_scene(tmp_path, robot):
    """A 400 x 300 mm block on the table axis (corner radius 250 mm at 36.87 deg); a horizontal wire along part y
    at x = X, inside the block's height."""
    stock = {"xmin": -200.0, "xmax": 200.0, "ymin": -150.0, "ymax": 150.0, "zmin": 0.0, "zmax": 300.0}
    st = _station(tmp_path, stock, work_x=1.5)
    return st


def _xmax(deg):
    t = math.radians(deg)
    return 200.0 * math.cos(t) + 150.0 * math.sin(t)


def test_fixed_table_index_checks_the_block_at_every_angle_it_turns_through(tmp_path):
    """The table turns 0 -> 90 deg while the arm holds (links.hold_hits' order: place_part, then in_collision without
    an angle). The block's corner reaches x 250 mm at 36.87 deg; the wire at x 230 mm is clear at 0 and 90 deg. The
    table record sets the angle to 90 deg before the check (yaw_ref): the guard must use the angle placed."""
    robot = program.load_robot("kr120")
    st = _turn_scene(tmp_path, robot)
    X = 230.0
    q = _q_for(robot, st, [X, 0.0, 150.0 + 600.0], DOWN_Y)
    yaw = [math.radians(90.0)]
    g = program._make_wire_stock_guard(st, robot, _Clear(), yaw, 3.5, check_wire=True, clearance_mm=2.0)
    for e in (0.0, 90.0):
        g.place_part(st.work_frame(), math.radians(e))
        g.reset_held()
        assert not g.in_collision(q), e
    hits = []
    for e in np.linspace(0.0, math.radians(90.0), 19):                 # 5 deg steps, as hold_hits
        g.place_part(st.work_frame(), float(e))
        hits.append(bool(g.in_collision(q)))
    assert any(hits)


def test_fixed_table_turn_between_two_checked_angles_is_swept(tmp_path):
    """The corner passes the wire between two checked angles (34.87 and 38.87 deg, the peak at 36.87): the wire is
    placed so its gap is above the 2 mm clearance at both angles and under it at the peak. The held turn between the
    two checks is refused."""
    robot = program.load_robot("kr120")
    st = _turn_scene(tmp_path, robot)
    pk = math.degrees(math.atan2(150.0, 200.0))
    xe, xp = _xmax(pk - 2.0), _xmax(pk)
    X = 3.5 + 2.0 + 0.5 * (xe + xp)                    # gap at the ends 2 + (xp - xe) / 2, at the peak 2 - (xp - xe) / 2
    q = _q_for(robot, st, [X, 0.0, 150.0 + 600.0], DOWN_Y)
    g = program._make_wire_stock_guard(st, robot, _Clear(), [math.radians(pk + 2.0)], 3.5, check_wire=True,
                                       clearance_mm=2.0)
    for e in (pk - 2.0, pk + 2.0):
        g.place_part(st.work_frame(), math.radians(e))
        g.reset_held()
        assert not g.in_collision(q), e
    g.reset_held()
    g.place_part(st.work_frame(), math.radians(pk - 2.0))
    assert not g.in_collision(q)
    g.place_part(st.work_frame(), math.radians(pk + 2.0))
    assert g.in_collision(q)                            # the same joints at the next angle: the turn between, swept


# ------------------------------------------------------------------------------------------------ R5
def test_seg_aabb_distance_exact_cases_and_brute_force():
    d = program._seg_aabb_dist_mm
    lo, hi = np.zeros(3), np.array([10.0, 20.0, 30.0])
    cases = [
        (([-5, 5, 5], [15, 5, 5]), 0.0),                       # through the box
        (([0, 25, 40], [10, 25, 40]), math.hypot(5, 10)),       # parallel to an edge, off two faces
        (([-3, -4, 15], [-3, -4, 15]), 5.0),                    # a point off an edge
        (([13, 24, 42], [20, 30, 50]), math.sqrt(9 + 16 + 144)),   # a corner, the near end
        (([-5, 10, 15], [-1, 10, 15]), 1.0),                    # ends 1 mm short of a face
        (([15, -10, 15], [15, 30, 15]), 5.0),                   # beside a face, longer than it
        (([12, 22, 5], [-2, 22, 5]), 2.0),                      # passes along an edge at 2 mm
        (([0, 20, 30], [5, 25, 35]), 0.0),                      # starts on a corner
    ]
    for (a, b), want in cases:
        got = float(d(np.array([a], float), np.array([b], float), lo, hi)[0])
        assert abs(got - want) < 1e-9, (a, b, got, want)
    rng = np.random.default_rng(3)
    A = rng.uniform(-40, 60, (300, 3))
    B = rng.uniform(-40, 60, (300, 3))
    got = d(A, B, lo, hi)
    t = np.linspace(0, 1, 4001)
    for k in range(len(A)):
        P = A[k] + (B[k] - A[k]) * t[:, None]
        g = np.maximum(0, np.maximum(lo - P, P - hi))
        brute = float(np.sqrt((g * g).sum(1)).min())
        step = float(np.linalg.norm(B[k] - A[k])) / 4000
        assert got[k] <= brute + 1e-9 and brute - got[k] <= step + 1e-9, (k, got[k], brute)


def test_obb_gap_is_a_lower_bound_and_zero_on_overlap():
    from lithocam.studio.wire_guard import obb_aabb_gap_lb_mm
    lo, hi = np.zeros(3), np.array([40.0, 40.0, 40.0])
    rng = np.random.default_rng(5)
    for _ in range(200):
        a = rng.normal(size=3)
        a /= np.linalg.norm(a)
        th = rng.uniform(0, math.pi)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        R = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
        h = rng.uniform(2, 30, 3)
        C = rng.uniform(-60, 100, 3)
        lb = float(obb_aabb_gap_lb_mm(C[None], R[None], h, lo, hi)[0])
        u = rng.uniform(-1, 1, (4000, 3))
        P = C + (u * h) @ R.T                                      # points inside the body
        g = np.maximum(0, np.maximum(lo - P, P - hi))
        assert lb <= float(np.sqrt((g * g).sum(1)).min()) + 1e-9
        if np.any(np.all((P >= lo) & (P <= hi), axis=1)):
            assert lb == 0.0
    # a box inside a long thin box crossing it: overlap, though no corner of either is inside the other
    assert float(obb_aabb_gap_lb_mm(np.array([[20.0, 20.0, 20.0]]), np.eye(3)[None], np.array([500.0, 5.0, 5.0]),
                                    lo, hi)[0]) == 0.0


def test_batched_checks_give_the_single_verdicts(tmp_path):
    robot = program.load_robot("kr120")
    x0, z0 = 200.0, 1000.0
    st = _station(tmp_path, {"xmin": x0 - 30, "xmax": x0 + 30, "ymin": -30.0, "ymax": 30.0,
                             "zmin": z0 - 640, "zmax": z0 - 590})
    qm = _q_for(robot, st, [x0, 0.0, z0], DOWN_X)
    rng = np.random.default_rng(11)
    Q = qm + rng.normal(scale=math.radians(1.5), size=(40, 6))
    B = Q + rng.normal(scale=math.radians(1.0), size=(40, 6))
    g = program._make_wire_stock_guard(st, robot, _Clear(), [0.0], 3.5, check_wire=True, clearance_mm=2.0)
    many = g.in_collision_many(Q)
    single = []
    for q in Q:
        g.reset_held()
        single.append(g.in_collision(q))
    assert many.tolist() == single and 0 < sum(single) < len(single)
    sw_many = g.in_collision_swept_many(Q, B)
    sw_single = [g.in_collision_swept(a, b) for a, b in zip(Q, B)]
    assert sw_many.tolist() == sw_single and 0 < sum(sw_single) < len(sw_single)


# ------------------------------------------------------------------------------------------------ owner fix 1, R6
def test_wire_clearance_setting_parse_and_no_default():
    assert cell_limits.wire_clearance_mm(None) is None
    assert cell_limits.wire_clearance_mm({"arm": 5.0}) is None
    assert cell_limits.wire_clearance_mm({"wire": 25.0}) == 25.0
    assert cell_limits.wire_clearance_mm({"wire": {"stock": 25}}) == 25.0
    for bad in ({"wire": -1.0}, {"wire": "25"}, {"wire": True}, {"wire": {"table": 5.0}}):
        with pytest.raises(ValueError):
            cell_limits.wire_clearance_mm(bad)
    table, unset = cell_limits.clearance_settings({"wire": 25.0, "arm": 5.0})
    assert unset == ["shank", "holder", "spindle"] and table[("arm", "stock")] == 5.0


def test_guard_uses_the_station_setting_as_the_required_gap(tmp_path):
    """The wire 10 mm above the block: refused at a 25 mm setting, kept at 5 mm; with no setting only the floor
    (a gap of 0 or less) is refused."""
    robot = program.load_robot("kr120")
    x0, z0 = 200.0, 1000.0
    st = _station(tmp_path, {"xmin": x0 - 50, "xmax": x0 + 50, "ymin": -50.0, "ymax": 50.0,
                             "zmin": 0.0, "zmax": z0 - 600 - 3.5 - 10.0})
    q = _q_for(robot, st, [x0, 0.0, z0], DOWN_X)
    for clr, want in ((25.0, True), (5.0, False), (None, False)):
        g = program._make_wire_stock_guard(st, robot, _Clear(), [0.0], 3.5, check_wire=True, clearance_mm=clr)
        assert g.in_collision(q) == want, clr
    g = program._make_wire_stock_guard(st, robot, _Clear(), [0.0], 3.5, check_wire=True, clearance_mm=25.0)
    c = g.verdict_contact(q)
    assert c["a"] == "wire" and abs(c["gap_mm"] - 10.0) < 1e-6 and c["clearance_mm"] == 25.0


def _cube_station(tmp_path, clearance):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import api
    from test_end_effector import _cube_stl
    stl = tmp_path / "block.stl"
    _cube_stl(stl, 200.0)
    ruled = tmp_path / "block_ruled.json"
    ruled.write_text(json.dumps({"scale": 1.0, "rules": {"wire_diameter": 7.0}, "faces": [{
        "index": 0, "label": "wire", "coverage": 1.0, "rulings": [
            {"p0": [x, -100.0, 100.0], "p1": [x, 100.0, 100.0], "normal": [0.0, 0.0, 1.0]}
            for x in (-100.0, 0.0, 100.0)]}]}), encoding="utf-8")
    s = api.Session("kr120", material="granite")
    s.set_generation("KR C4")
    s.station.cell_io = "default"
    s.set_end_effector(E.LIBRARY / "bow_saw_truss_kr120.json")
    s.station.turntable = {"diameter": 0.8, "height": 0.04}
    s.set_work_frame([1.45, 0.0, 0.0])
    s.load_part(stl, stock_margin=20.0)
    s.station.stock["zmin"] = 0.0
    s.station.ruled_path = str(ruled)
    if clearance is not None:
        s.set_body_clearance({"wire": clearance})
    return s


def test_a_move_to_a_pose_under_the_setting_is_refused_with_the_reason(tmp_path):
    """A joint move to a pose with the wire 10 mm above the stock: refused at the 25 mm setting, the error names the
    wire against the stock box; at 5 mm it is planned. With no setting the red warning stands."""
    s = _cube_station(tmp_path, 25.0)
    robot = program.load_robot("kr120")
    ee = E.load(E.LIBRARY / "bow_saw_truss_kr120.json")
    w = ee.wire_frame_m()[:3, 3] * 1000.0                        # the wire's middle in tool0 (mm)
    top = float(s.station.stock["zmax"])
    P = np.array([0.0, 0.0, top + 3.5 + 10.0]) - DOWN_X @ w         # tool0 so the wire's middle is 10 mm above
    q = _q_for(robot, s.station, P, DOWN_X)
    p = s.program("Near")
    p.add("set_tool", tool="S17")
    p.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
    p.add("movej", joints=np.degrees(q).round(6).tolist(), speed=40.0)
    r = s.simulate("Near", collisions=True)
    assert not r.ok
    assert any("wire against stock box" in e and "25.0 mm clearance" in e for e in r.errors), r.errors
    s.set_body_clearance({"wire": 5.0})
    r5 = s.simulate("Near", collisions=True)
    assert not any("against stock box" in e for e in r5.errors), r5.errors
    s.set_body_clearance(None)
    r0 = s.simulate("Near", collisions=True)
    assert cell_limits.warning_text("no_wire_clearance") in r0.expansion.cell_warnings


def test_missing_wire_diameter_is_refused_with_the_red_state(tmp_path):
    s = _cube_station(tmp_path, 25.0)
    tl = s._tool_map()                     # this session's own tool objects
    tl["S17"].diameter = 0.0
    assert float(s._tool_map()["S17"].diameter) == 0.0
    p = s.program("NoDia")
    p.add("set_tool", tool="S17")
    p.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
    p.add("wire_ruled", tool="S17", faces="0", feed=60.0, lead=True, lead_clearance_mm=30.0, retract_mm=60.0)
    r = s.simulate("NoDia", collisions=True)
    text = cell_limits.warning_text("wire_diameter_not_set", step=3, tool="S17")
    assert text in r.errors and text in r.expansion.cell_warnings


# ------------------------------------------------------------------------------------------------ cross-check fixes
def _guard_with(prims=None, stock=None, check_wire=False, clearance=None, yaw=None):
    """A guard with the given bodies only (tool0 frame, mm), the work frame at the robot base, the KR120 cell wire
    (guides at x -400 and 400, z 600, radius 3.5 mm)."""
    from lithocam.studio.wire_guard import WireStockGuard
    p = {"box": [], "capsule": [], "sphere": [], "box_names": [], "capsule_names": [], "sphere_names": []}
    p.update(prims or {})
    p["names"] = p["box_names"] + p["capsule_names"] + p["sphere_names"]
    st = stock or {"xmin": 0.0, "xmax": 100.0, "ymin": 0.0, "ymax": 100.0, "zmin": 0.0, "zmax": 100.0}
    return WireStockGuard(_Clear(), program.load_robot("kr120"), np.eye(4), st, [-400.0, 0.0, 600.0],
                          [400.0, 0.0, 600.0], 3.5, p, [0.0] if yaw is None else yaw, clearance,
                          check_wire=check_wire)


def _poses(*ts):
    return np.broadcast_to(np.eye(3), (len(ts), 3, 3)).copy(), np.asarray(ts, dtype=float)


def test_capsule_and_sphere_bodies_are_checked_with_their_exact_gaps():
    """Finding 5: a cylinder as its capsule (axis segment widened by the radius), a sphere exactly."""
    gc = _guard_with({"capsule": [(np.zeros(3), np.array([0.0, 0.0, 200.0]), 10.0)], "capsule_names": ["c"]})
    R, t = _poses([150.0, 50.0, -50.0], [105.0, 50.0, -50.0])
    assert np.allclose(gc.gaps(R, t), [40.0, -5.0])
    assert gc.is_bad(gc.gaps(R, t)).tolist() == [False, True]
    gs = _guard_with({"sphere": [(np.zeros(3), 10.0)], "sphere_names": ["s"]})
    R, t = _poses([150.0, 50.0, 50.0], [105.0, 50.0, 50.0], [150.0, 150.0, 150.0])
    assert np.allclose(gs.gaps(R, t), [40.0, -5.0, 50.0 * math.sqrt(3.0) - 10.0])


def test_mesh_body_is_checked_as_its_bounding_box_and_named(tmp_path):
    """Finding 5: a mesh body of a wire_saw file is checked as its local bounding box (here a 100 mm cube at
    tool (10, 20, 300)), and a contact names it."""
    from test_end_effector import _cube_stl
    from lithocam.studio.wire_guard import body_primitives
    _cube_stl(tmp_path / "cube.stl", 100.0)
    d = E.from_bow("kr120")
    d["wire"]["diameter_mm"] = 7.0
    d["bodies"].append({"name": "blob", "shape": "mesh", "file": "cube.stl", "role": "rigid",
                        "origin": {"xyz": [10.0, 20.0, 300.0], "rpy": [0.0, 0.0, 0.0]}})
    E.write(d, tmp_path / "bow_mesh.json")
    prims = body_primitives(E.load(tmp_path / "bow_mesh.json"))
    k = prims["box_names"].index("blob")
    T, h = prims["box"][k]
    assert np.allclose(T[:3, 3], [10.0, 20.0, 300.0]) and np.allclose(h, [50.0, 50.0, 50.0])
    stock = {"xmin": 70.0, "xmax": 100.0, "ymin": 0.0, "ymax": 40.0, "zmin": 280.0, "zmax": 320.0}
    g = _guard_with({k_: prims[k_] for k_ in ("box", "capsule", "sphere", "box_names", "capsule_names",
                                               "sphere_names")}, stock, clearance=25.0)
    rows = dict(g.body_gaps(np.eye(3), np.zeros(3)))
    assert abs(rows["bow body blob"] - 10.0) < 1e-9
    assert min(rows, key=rows.get) == "bow body blob"


def test_obb_gap_uses_the_edge_cross_axes():
    """Finding 5: a bar passing a box's vertical edge diagonally, tilted 45 deg about its own axis. No face axis of
    either box separates them; only the cross product of the two edge directions does (gap sqrt(2) (15 - 5) mm)."""
    from lithocam.studio.wire_guard import obb_aabb_gap_lb_mm
    lo, hi = np.zeros(3), np.full(3, 40.0)
    s2 = math.sqrt(0.5)
    A = np.column_stack([[s2, -s2, 0.0], [0.5, 0.5, s2], [-0.5, -0.5, s2]])
    h = np.array([200.0, 5.0, 5.0])
    C = np.array([55.0, 55.0, 20.0])
    lb = float(obb_aabb_gap_lb_mm(C[None], A[None], h, lo, hi)[0])
    assert abs(lb - math.sqrt(2.0) * 10.0) < 1e-9
    for L in list(np.eye(3)) + [A[:, k] for k in range(3)]:            # the six face axes overlap
        rb = float(np.sum(h * np.abs(L @ A)))
        ra = float(np.sum(20.0 * np.abs(L)))
        assert abs(float(L @ (C - 20.0))) - rb - ra <= 0.0
    u = np.random.default_rng(7).uniform(-1, 1, (20000, 3))
    P = C + (u * h) @ A.T
    g = np.maximum(0, np.maximum(lo - P, P - hi))
    assert lb <= float(np.sqrt((g * g).sum(1)).min()) + 1e-9


def test_linear_moves_hit_refuses_a_move_through_the_stock_and_proves_a_clear_one():
    """Finding 5: a straight move with both ends 45 mm clear that passes through the box is refused; the same move
    100 mm higher is proven clear."""
    g = _guard_with({"sphere": [(np.zeros(3), 5.0)], "sphere_names": ["s"]}, clearance=10.0)
    RA, tA = _poses([-50.0, 50.0, 50.0], [-50.0, 50.0, 200.0])
    RB, tB = _poses([150.0, 50.0, 50.0], [150.0, 50.0, 200.0])
    assert not g.is_bad(g.gaps(RA, tA)).any() and not g.is_bad(g.gaps(RB, tB)).any()
    assert g.linear_moves_hit(RA, tA, RB, tB).tolist() == [True, False]


def test_a_move_not_proven_within_bisect_max_halvings_is_refused(monkeypatch):
    """Finding 5: an 80 mm move 0.005 mm above the clearance all along cannot be proven in BISECT_MAX (12) halvings
    (the bound loses D / 2 = 80 / 4096 / 2 mm): refused. With 14 halvings it is proven; 1 mm above, proven at 12."""
    from lithocam.studio import wire_guard as WG
    assert WG.BISECT_MAX == 12
    g = _guard_with({"sphere": [(np.zeros(3), 5.0)], "sphere_names": ["s"]}, clearance=10.0)
    z = 100.0 + 5.0 + 10.0 + 0.005
    RA, tA = _poses([10.0, 50.0, z])
    RB, tB = _poses([90.0, 50.0, z])
    assert bool(g.linear_moves_hit(RA, tA, RB, tB)[0])
    RA1, tA1 = _poses([10.0, 50.0, z + 1.0])
    RB1, tB1 = _poses([90.0, 50.0, z + 1.0])
    assert not bool(g.linear_moves_hit(RA1, tA1, RB1, tB1)[0])
    monkeypatch.setattr(WG, "BISECT_MAX", 14)
    assert not bool(g.linear_moves_hit(RA, tA, RB, tB)[0])


def test_a_joint_move_not_proven_within_bisect_max_halvings_is_refused(monkeypatch):
    """Cross-check 3, finding 4 (joint_moves_hit at BISECT_MAX): axis 1 turns 0.9 deg (one sample step); a 1 mm
    sphere at tool0 stays more than 5 mm above a 30 mm clearance all along, but the displacement bound of the whole
    move does not prove it. With no halving left it is refused; with 12 it is proven."""
    from lithocam.studio import wire_guard as WG
    robot = program.load_robot("kr120")
    qa = np.radians([0.0, -90.0, 90.0, 0.0, 45.0, 0.0])
    qb = qa.copy()
    qb[0] += math.radians(0.9)
    c = robot.tcp_many([qa])[0] @ np.linalg.inv(np.asarray(robot.tcp_offset, float))
    p = c[:3, 3] * 1000.0 + np.array([0.0, 0.0, -40.0])               # a 2 mm block 40 mm under tool0 at qa
    stock = {"xmin": p[0] - 1, "xmax": p[0] + 1, "ymin": p[1] - 1, "ymax": p[1] + 1, "zmin": p[2] - 1,
             "zmax": p[2] + 1}
    g = _guard_with({"sphere": [(np.zeros(3), 1.0)], "sphere_names": ["s"]}, stock, clearance=30.0)
    gs = g.gaps_q(qa[None] + (qb - qa)[None] * np.linspace(0, 1, 201)[:, None], 0.0)
    assert float(gs.min()) > 35.0, float(gs.min())                   # clear all along, above the clearance
    Drob = float(np.sum(np.abs(qb - qa) * (g.L + g.R_tool)))
    assert bool(g.is_bad(g._bound(gs[:1], gs[-1:], Drob))[0]), Drob  # the whole-move bound cannot prove it
    assert WG.BISECT_MAX == 12
    assert not bool(g.joint_moves_hit([qa], [qb], [0.0], [0.0])[0])
    monkeypatch.setattr(WG, "BISECT_MAX", 0)
    assert bool(g.joint_moves_hit([qa], [qb], [0.0], [0.0])[0])


def test_a_pure_rotation_linear_move_is_refused_by_the_tool_radius_term():
    """Cross-check 3, finding 4 (theta R_tool in the linear bound): tool0 does not move (|dt| = 0) and turns 0.9 deg
    about its z axis; a 1 mm sphere 800 mm out sweeps 12.6 mm through a 2 mm block at its mid-move position. Both
    ends keep a gap above 0; only the theta R_tool term finds the clip."""
    from lithocam.studio.wire_guard import _rot_angle

    def rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    t = np.array([0.0, 0.0, 0.0])
    c = np.array([800.0, 0.0, 300.0])
    stock = {"xmin": c[0] - 1, "xmax": c[0] + 1, "ymin": c[1] - 1, "ymax": c[1] + 1, "zmin": c[2] - 1,
             "zmax": c[2] + 1}
    g = _guard_with({"sphere": [(c, 1.0)], "sphere_names": ["s"]}, stock)
    RA, RB = rz(-math.radians(0.45))[None], rz(math.radians(0.45))[None]
    ga, gb = float(g.gaps(RA, t[None])[0]), float(g.gaps(RB, t[None])[0])
    gm = float(g.gaps(np.eye(3)[None], t[None])[0])
    assert ga > 3.0 and gb > 3.0 and gm < 0.0, (ga, gm, gb)
    assert abs(float(_rot_angle(RA, RB)[0]) - math.radians(0.9)) < 1e-12
    assert bool(g.linear_moves_hit(RA, t[None], RB, t[None])[0])
    assert bool(g.table_linear_moves_hit(RA, t[None], RB, t[None], [0.0], [0.0])[0])


def test_a_held_table_turn_under_one_sample_step_is_refused_by_the_table_term(tmp_path):
    """Finding 5 (rt term): the arm holds (Drob = 0) while the table turns 0.98 deg, under one 1 deg sample step: the
    block's corner passes the wire between the two angles. Only the |dE| r_table term of the bound refuses it."""
    robot = program.load_robot("kr120")
    st = _turn_scene(tmp_path, robot)
    pk = math.degrees(math.atan2(150.0, 200.0))
    X = 3.5 + 2.0 + 250.0 - 0.003
    q = _q_for(robot, st, [X, 0.0, 150.0 + 600.0], DOWN_Y)
    g = program._make_wire_stock_guard(st, robot, _Clear(), [0.0], 3.5, check_wire=True, clearance_mm=2.0)
    ea, eb = math.radians(pk - 0.49), math.radians(pk + 0.49)
    ga, gm, gb = (float(g.gaps_q([q], e)[0]) for e in (ea, math.radians(pk), eb))
    assert ga > 2.0 and gb > 2.0 and gm < 2.0, (ga, gm, gb)
    assert bool(g.joint_moves_hit([q], [q], [ea], [eb])[0])


def test_a_wrist_only_turn_is_refused_by_the_tool_radius_term():
    """Finding 5 (R_tool term): axis 6 turns 0.9 deg (one sample step); a 1 mm sphere 800 mm from the axis sweeps
    12.6 mm through a 2 mm block placed at its mid-move position; both ends keep a gap above 0. The joint-to-flange
    reach of axis 6 alone does not cover that sweep; L_j + R_tool does."""
    robot = program.load_robot("kr120")
    robot.tcp_offset = np.eye(4)
    qm = np.radians([0.0, -90.0, 90.0, 0.0, 45.0, 0.0])
    T = robot.tcp_many([qm])[0]
    c = (T @ np.array([0.8, 0.0, 0.3, 1.0]))[:3] * 1000.0
    stock = {"xmin": c[0] - 1, "xmax": c[0] + 1, "ymin": c[1] - 1, "ymax": c[1] + 1, "zmin": c[2] - 1,
             "zmax": c[2] + 1}
    g = _guard_with({"sphere": [(np.array([800.0, 0.0, 300.0]), 1.0)], "sphere_names": ["s"]}, stock)
    qa, qb = qm.copy(), qm.copy()
    qa[5] -= math.radians(0.45)
    qb[5] += math.radians(0.45)
    ga, gm, gb = (float(g.gaps_q([x], 0.0)[0]) for x in (qa, qm, qb))
    assert ga > 3.0 and gb > 3.0 and gm < 0.0, (ga, gm, gb)
    assert float(g.L[5]) * math.radians(0.9) < min(ga, gb)            # axis 6's own reach: under the end gaps
    assert bool(g.joint_moves_hit([qa], [qb], [0.0], [0.0])[0])


def test_held_turn_is_found_through_other_checks_in_between(tmp_path):
    """Finding 3: the arm holds q while the table turns 0 -> 180 deg (the corner reaches the wire on the way); a check
    of other joints between the two checks of q (single or batched) does not hide the turn; a batched check finds it
    too."""
    robot = program.load_robot("kr120")
    st = _turn_scene(tmp_path, robot)
    q = _q_for(robot, st, [230.0, 0.0, 150.0 + 600.0], DOWN_Y)
    qp = np.radians([0.0, -130.0, 80.0, 0.0, 50.0, 0.0])
    W = st.work_frame()
    for between in ("single", "many"):
        g = program._make_wire_stock_guard(st, robot, _Clear(), [math.pi], 3.5, check_wire=True, clearance_mm=2.0)
        g.place_part(W, 0.0)
        assert not g.in_collision(q)
        g.in_collision(qp) if between == "single" else g.in_collision_many([qp])
        g.place_part(W, math.pi)
        assert g.in_collision(q), between
    g = program._make_wire_stock_guard(st, robot, _Clear(), [math.pi], 3.5, check_wire=True, clearance_mm=2.0)
    g.place_part(W, 0.0)
    assert not g.in_collision_many([q]).any()
    g.place_part(W, math.pi)
    assert g.in_collision_many([qp, q]).tolist() == [False, True]


def test_a_held_turn_that_collides_stays_refused_and_minus_zero_is_the_same_joints(tmp_path):
    """Cross-check 3, finding 3: the arm holds q while the table turns 0 -> 180 deg (the turn collides). A second check
    at 180 deg is that turn again: True both times (single and batched). Joints with -0.0 where the first check had
    +0.0 are the same joints: the turn is found. A batch holding q at 0 and then at 180 deg finds it too."""
    robot = program.load_robot("kr120")
    st = _turn_scene(tmp_path, robot)
    q = _q_for(robot, st, [230.0, 0.0, 150.0 + 600.0], DOWN_Y)
    q[0] = 0.0
    qn = q.copy()
    qn[0] = -0.0
    assert q.tobytes() != qn.tobytes() and math.copysign(1.0, qn[0]) < 0
    W = st.work_frame()
    for check in ("single", "many"):
        g = program._make_wire_stock_guard(st, robot, _Clear(), [math.pi], 3.5, check_wire=True, clearance_mm=2.0)
        g.place_part(W, 0.0)
        assert not g.in_collision(q)
        g.place_part(W, math.pi)
        assert not bool(g._hits_only([q], [math.pi])[0])                 # at 180 deg alone q is clear
        for _ in range(2):
            assert (g.in_collision(q) if check == "single" else bool(g.in_collision_many([q])[0])), check
        g = program._make_wire_stock_guard(st, robot, _Clear(), [math.pi], 3.5, check_wire=True, clearance_mm=2.0)
        g.place_part(W, 0.0)
        assert not (g.in_collision(q) if check == "single" else bool(g.in_collision_many([q])[0]))
        g.place_part(W, math.pi)
        assert (g.in_collision(qn) if check == "single" else bool(g.in_collision_many([qn])[0])), check
    g = program._make_wire_stock_guard(st, robot, _Clear(), [math.pi], 3.5, check_wire=True, clearance_mm=2.0)
    assert g._held_turns([q, qn], [0.0, math.pi]).tolist() == [False, True]


def test_a_placement_is_not_used_after_the_table_angle_changed(tmp_path):
    """Finding 3: the part placed at 0 deg under a program angle of 90 deg; the program angle goes to 0 and back to
    90 deg (the table turned with no placement on this guard): the guard uses 90 deg, not the stale 0. A TableAngle
    sees the change and back even with no check in between."""
    from lithocam.studio.wire_guard import TableAngle
    robot = program.load_robot("kr120")
    st = _turn_scene(tmp_path, robot)
    for yaw in ([math.radians(90.0)], TableAngle([math.radians(90.0)])):
        g = program._make_wire_stock_guard(st, robot, _Clear(), yaw, 3.5, check_wire=True, clearance_mm=2.0)
        g.place_part(st.work_frame(), 0.0)
        assert g._angle_now() == 0.0
        yaw[0] = 0.0
        if not isinstance(yaw, TableAngle):
            assert g._angle_now() == 0.0                                 # a plain list: the change is seen here
        yaw[0] = math.radians(90.0)
        assert abs(g._angle_now() - math.radians(90.0)) < 1e-15, type(yaw)


def test_e1_linear_move_is_checked_as_posted_not_as_a_part_frame_line():
    """Finding 3: tool0 holds still in the robot root frame while the table turns -1 -> +1 deg as E1 (the post writes
    LIN in the root frame with E1 linear). The vertical wire at radius 1000 mm sweeps an arc whose middle comes
    0.152 mm closer to a block outside it than its ends (25.076 -> 24.924 mm at a 25 mm clearance). The part-frame
    straight line between the two end poses misses it; the posted motion is refused. 0.2 mm further out it is proven."""
    xf = 1000.0 + 3.5 + 25.0 - 0.076
    R = np.column_stack([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    t = np.array([1600.0, 0.0, 0.0])
    ea, eb = math.radians(-1.0), math.radians(1.0)
    for shift, want in ((0.0, True), (0.2, False)):
        stock = {"xmin": xf + shift, "xmax": 1100.0, "ymin": -30.0, "ymax": 30.0, "zmin": -30.0, "zmax": 30.0}
        g = _guard_with(stock=stock, check_wire=True, clearance=25.0)
        Pa, Pb = g._turned(R[None], t[None], ea), g._turned(R[None], t[None], eb)
        ga, gb = float(g.gaps(*Pa)[0]), float(g.gaps(*Pb)[0])
        gm = float(g.gaps(*g._turned(R[None], t[None], 0.0))[0])
        assert ga > 25.0 and gb > 25.0 and abs(ga - (25.076 + shift)) < 2e-3, (ga, gb)
        assert abs(gm - (24.924 + shift)) < 2e-3, gm
        assert not bool(g.linear_moves_hit(Pa[0], Pa[1], Pb[0], Pb[1])[0])      # the part-frame line: passes
        assert bool(g.table_linear_moves_hit(R[None], t[None], R[None], t[None], [ea], [eb])[0]) == want


def _independent_body_gap(ee, bd, Rw, tw, bmin, bmax):
    from lithocam.studio.wire_guard import obb_aabb_gap_lb_mm, point_aabb_dist_mm, seg_aabb_dist_mm
    T = np.asarray(ee.body_frame(bd), float)
    if bd["shape"] == "box":
        return float(obb_aabb_gap_lb_mm((Rw @ T[:3, 3] + tw)[None], (Rw @ T[:3, :3])[None],
                                        0.5 * np.asarray(bd["size"], float), bmin, bmax)[0])
    if bd["shape"] == "cylinder":
        hl = 0.5 * float(bd["length"])
        a, b = (T @ [0, 0, -hl, 1.0])[:3], (T @ [0, 0, hl, 1.0])[:3]
        return float(seg_aabb_dist_mm(Rw @ a + tw, Rw @ b + tw, bmin, bmax)[0]) - 0.5 * float(bd["diameter"])
    assert bd["shape"] == "sphere", bd["shape"]
    return float(point_aabb_dist_mm(Rw @ T[:3, 3] + tw, bmin, bmax)[0]) - 0.5 * float(bd["diameter"])


@pytest.mark.parametrize("bow", ["bow_saw_truss_kr120.json", "bow_saw_truss_v3.json"])
def test_body_gaps_name_every_body_of_the_shipped_truss_bows(tmp_path, bow):
    """Finding 4: each row of body_gaps carries the gap of the body it names (computed here from that body's own
    entry in the file), on both shipped truss bows; a stock box beside pulley_a's rim is named as a pulley_a part
    (the lips, 320 mm, enclose the 300 mm pulley's capsule), never axle_a."""
    robot = program.load_robot("kr120")
    ee = E.load(E.LIBRARY / bow)
    pa = next(b for b in ee.data["bodies"] if b["name"] == "pulley_a")
    c = np.asarray(ee.body_frame(pa), float)[:3, 3]
    x0, z0 = 300.0, 1000.0
    # tool frame: a 25 x 20 x 20 mm block 12 mm outside the lips' rim (radius 160) on the side away from the bow
    lo_t = np.array([c[0] - 160.0 - 12.0 - 25.0, c[1] - 10.0, c[2] - 10.0])
    hi_t = np.array([c[0] - 160.0 - 12.0, c[1] + 10.0, c[2] + 10.0])
    P = np.array([lo_t, hi_t]) @ DOWN_X.T + np.array([x0, 0.0, z0])
    stock = {"xmin": P[:, 0].min(), "xmax": P[:, 0].max(), "ymin": P[:, 1].min(), "ymax": P[:, 1].max(),
             "zmin": P[:, 2].min(), "zmax": P[:, 2].max()}
    st = program.Station(robot="kr120")
    st.work_xyz = [1.4, 0.0, 0.0]
    st.stock = stock
    st.end_effector = str(E.LIBRARY / bow)
    q = _q_for(robot, st, [x0, 0.0, z0], DOWN_X)
    g = program._make_wire_stock_guard(st, robot, _Clear(), [0.0], 3.5, check_wire=True, clearance_mm=25.0)
    Rp, tp = g.part_poses([q], [0.0])
    rows = g.body_gaps(Rp[0], tp[0])
    got = {nm: v for nm, v in rows if nm != "wire"}
    want = {"bow body " + bd["name"]: _independent_body_gap(ee, bd, Rp[0], tp[0], g.bmin, g.bmax)
            for bd in ee.data["bodies"] if bd.get("role") != "cutting"}
    assert len(got) == len(want) == len(rows) - 1
    for nm, v in want.items():
        assert abs(got[nm] - v) < 1e-6, (nm, got[nm], v)
    hit = g.verdict_contact(q)
    assert hit["a"].startswith("bow body pulley_a") and "axle" not in hit["a"], hit
    assert abs(hit["gap_mm"] - 12.0) < 0.5, hit


# ---------------------------------------------------------------- finding 2: live false clears
def test_movel_through_the_stock_with_the_wire_mounted_is_refused(tmp_path):
    """Finding 2: a linear move that takes the wire 40 mm into the stock was posted with ok=True (movel never ran the
    wire guard). Refused, naming the wire clearance; a linear move 150 mm above the stock is posted."""
    s = _cube_station(tmp_path, 25.0)
    robot = program.load_robot("kr120")
    ee = E.load(E.LIBRARY / "bow_saw_truss_kr120.json")
    w = ee.wire_frame_m()[:3, 3] * 1000.0
    top = float(s.station.stock["zmax"])
    P_hi = np.array([0.0, 0.0, top + 3.5 + 150.0]) - DOWN_X @ w
    q_hi = _q_for(robot, s.station, P_hi, DOWN_X)

    def pose(P):
        B = np.eye(4)
        B[:3, :3], B[:3, 3] = DOWN_X, np.asarray(P, float) / 1000.0
        return (s.station.work_frame() @ B).tolist()
    for name, P, bad in (("Into", P_hi - [0.0, 0.0, 190.0], True), ("Over", P_hi + [100.0, 0.0, 0.0], False)):
        p = s.program(name)
        p.add("set_tool", tool="S17")
        p.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
        p.add("movej", joints=np.degrees(q_hi).round(6).tolist(), speed=40.0)
        p.add("movel", pose=pose(P), speed=100.0)
        r = s.simulate(name, collisions=True)
        refused = [e for e in r.errors if "linear move" in e and "not proven clear of the stock box" in e]
        assert bool(refused) == bad and (not r.ok) == bad, (name, r.errors)
        if bad:
            assert "25 mm" in refused[0]


def test_first_step_wire_ruled_into_the_stock_is_refused(tmp_path):
    """Finding 2: wire_ruled with lead=False as the first motion (no move before it to check) put the wire on the
    face inside the stock box with ok=True. The joint move into the first pose is refused."""
    s = _cube_station(tmp_path, 25.0)
    p = s.program("First")
    p.add("set_tool", tool="S17")
    p.add("wire_ruled", tool="S17", faces="0", feed=60.0, lead=False, lead_clearance_mm=30.0, retract_mm=60.0)
    r = s.simulate("First", collisions=True)
    assert not r.ok
    assert any("the first pose puts the wire or the bow in the stock box" in e and "25 mm" in e for e in r.errors), \
        r.errors


# ---------------------------------------------------------------- finding 5: the wire step's swept block runs
def test_wire_step_refuses_a_move_its_swept_check_does_not_prove(tmp_path, monkeypatch):
    """Finding 5 (program.py swept block): the cube's top face planned with leads; every linear move between samples
    goes to the swept check. When that check cannot prove a move, the face's moves are refused with the reason."""
    from lithocam.studio import wire_guard as WG
    s = _cube_station(tmp_path, 25.0)
    p = s.program("Top")
    p.add("set_tool", tool="S17")
    p.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
    p.add("wire_ruled", tool="S17", faces="0", feed=60.0, lead=True, lead_clearance_mm=30.0, retract_mm=60.0)
    msg = "moves between samples are not proven clear of the stock box"
    r = s.simulate("Top", collisions=True)
    assert not any(msg in e for e in r.errors), r.errors
    seen = []
    real = WG.WireStockGuard.table_linear_moves_hit

    def never_proven(self, RA, tA, RB, tB, EA, EB):
        seen.append(len(RA))
        return np.ones(len(RA), bool) | real(self, RA, tA, RB, tB, EA, EB)
    monkeypatch.setattr(WG.WireStockGuard, "table_linear_moves_hit", never_proven)
    r2 = s.simulate("Top", collisions=True)
    assert sum(seen) > 0 and not r2.ok
    assert any(msg in e and "wire face 0" in e for e in r2.errors), r2.errors


def test_the_cuts_go_to_the_bow_guard_and_a_bow_hit_while_cutting_is_refused(tmp_path, monkeypatch):
    """Cross-check 3, finding 4 (program.py wg_cut): the cutting moves of a wire step are checked by the bow-only guard
    (the wire is in the stone there), both at the samples inside a move and swept between the samples. When the bow
    guard finds the bow in the stock box on the cuts, the face's cuts are refused with the reason."""
    from lithocam.studio import wire_guard as WG
    s = _cube_station(tmp_path, 25.0)
    p = s.program("Top")
    p.add("set_tool", tool="S17")
    p.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
    p.add("wire_ruled", tool="S17", faces="0", feed=60.0, lead=True, lead_clearance_mm=30.0, retract_mm=60.0)
    msg = "moves between samples are not proven clear of the stock box"
    seen = {"lin": [], "pt": []}
    real_lin, real_pt = WG.WireStockGuard.table_linear_moves_hit, WG.WireStockGuard.in_collision

    def lin_spy(self, RA, tA, RB, tB, EA, EB):
        out = real_lin(self, RA, tA, RB, tB, EA, EB)
        seen["lin"].append((self.check_wire, len(out)))
        return out | (not self.check_wire and bool(seen.get("bow_hit")))

    def pt_spy(self, q, e1=None):
        seen["pt"].append(self.check_wire)
        return real_pt(self, q, e1)
    monkeypatch.setattr(WG.WireStockGuard, "table_linear_moves_hit", lin_spy)
    monkeypatch.setattr(WG.WireStockGuard, "in_collision", pt_spy)
    r = s.simulate("Top", collisions=True)
    assert r.ok and not any(msg in e for e in r.errors), r.errors
    assert sum(n for cw, n in seen["lin"] if not cw) > 0, seen["lin"]       # the cuts, swept with the bow only
    assert False in seen["pt"], "the samples inside a cut are not checked by the bow guard"
    seen.update(lin=[], pt=[], bow_hit=True)
    r2 = s.simulate("Top", collisions=True)
    assert not r2.ok
    assert any(msg in e and "wire face 0" in e for e in r2.errors), r2.errors


# ---------------------------------------------------------------- finding 6: refusals and warnings of the wire step
def test_wire_step_without_lead_distances_is_refused_no_hidden_default(tmp_path):
    """Finding 6: lead_clearance_mm and retract_mm have no default (the old 20 / 60 mm): missing or 0 is refused."""
    s = _cube_station(tmp_path, 25.0)
    for k, kw in enumerate(({}, {"lead_clearance_mm": 0.0, "retract_mm": 60.0},
                            {"lead_clearance_mm": 30.0, "retract_mm": 0.0})):
        name = "Lead{}".format(k)
        p = s.program(name)
        p.add("set_tool", tool="S17")
        p.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
        p.add("wire_ruled", tool="S17", faces="0", feed=60.0, lead=True, **kw)
        r = s.simulate(name, collisions=True)
        assert not r.ok and any("step 3: the wire step needs lead_clearance_mm and retract_mm" in e
                                for e in r.errors), (kw, r.errors)


def test_wire_guard_off_warning_when_collisions_are_off(tmp_path):
    """Finding 6: with collision checks off the wire guard cannot run: the red warning stands."""
    s = _cube_station(tmp_path, 25.0)
    p = s.program("Off")
    p.add("set_tool", tool="S17")
    p.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
    off = s.simulate("Off", collisions=False)
    on = s.simulate("Off", collisions=True)
    text = cell_limits.warning_text("wire_guard_off")
    assert text in off.expansion.cell_warnings and text not in on.expansion.cell_warnings


def test_wire_face_with_no_reachable_ruling_is_an_error(tmp_path):
    """Finding 6: on a wire_saw station a named face the robot cannot reach is an error, not a silent skip."""
    s = _cube_station(tmp_path, 25.0)
    far = tmp_path / "far_ruled.json"
    far.write_text(json.dumps({"scale": 1.0, "rules": {"wire_diameter": 7.0}, "faces": [{
        "index": 0, "label": "wire", "coverage": 1.0, "rulings": [
            {"p0": [x, -100.0, 100.0], "p1": [x, 100.0, 100.0], "normal": [0.0, 0.0, 1.0]}
            for x in (6000.0, 6100.0, 6200.0)]}]}), encoding="utf-8")
    s.station.ruled_path = str(far)
    p = s.program("Far")
    p.add("set_tool", tool="S17")
    p.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
    p.add("wire_ruled", tool="S17", faces="0", feed=60.0, lead=False)
    r = s.simulate("Far", collisions=True)
    assert not r.ok and "step 3: wire face 0: no reachable ruling: the face is not cut" in r.errors, r.errors


# ---------------------------------------------------------------- cross-check 3, finding 1: a wire tool with no guard
def _wire_poses(s, robot, above_mm):
    """Joints with the wire's middle `above_mm` over the stock top (DOWN_X), and the tool0 pose builder."""
    ee = E.load(E.LIBRARY / "bow_saw_truss_kr120.json")
    w = ee.wire_frame_m()[:3, 3] * 1000.0
    P = np.array([0.0, 0.0, float(s.station.stock["zmax"]) + 3.5 + above_mm]) - DOWN_X @ w

    def pose(P_):
        B = np.eye(4)
        B[:3, :3], B[:3, 3] = DOWN_X, np.asarray(P_, float) / 1000.0
        return (s.station.work_frame() @ B).tolist()
    return P, _q_for(robot, s.station, P, DOWN_X), pose


@pytest.mark.parametrize("dia", [0.0, float("nan"), -7.0, float("inf")])
def test_a_wire_tool_without_a_valid_diameter_is_refused_at_the_mount(tmp_path, dia):
    """Cross-check 3, finding 1: set_tool with a 0 mm (or NaN, negative, infinite) wire left the wire guard None, so a
    movel 40 mm into the stock and a movej to 10 mm above it (under the 25 mm clearance) were posted ok. The mount
    refuses such a tool with a red warning; with the stated 7 mm the same moves are refused by the guard itself."""
    robot = program.load_robot("kr120")
    for diameter in (dia, 7.0):
        s = _cube_station(tmp_path, 25.0)
        s._tool_map()["S17"].diameter = diameter
        P_hi, q_hi, pose = _wire_poses(s, robot, 150.0)
        _, q_lo, _ = _wire_poses(s, robot, 10.0)
        p = s.program("Into")
        p.add("set_tool", tool="S17")
        p.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
        p.add("movej", joints=np.degrees(q_hi).round(6).tolist(), speed=40.0)
        p.add("movel", pose=pose(P_hi - [0.0, 0.0, 190.0]), speed=100.0)
        p2 = s.program("Near")
        p2.add("set_tool", tool="S17")
        p2.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
        p2.add("movej", joints=np.degrees(q_lo).round(6).tolist(), speed=40.0)
        p3 = s.program("Clear")
        p3.add("set_tool", tool="S17")
        p3.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
        p3.add("movej", joints=np.degrees(q_hi).round(6).tolist(), speed=40.0)
        for name in ("Into", "Near", "Clear"):
            r = s.simulate(name, collisions=True)
            refused = [e for e in r.errors if "step 1: the wire tool S17 states no valid diameter" in e]
            if diameter == 7.0:
                assert not refused and r.ok == (name == "Clear"), (name, r.errors)
            else:
                assert not r.ok and refused, (diameter, name, r.errors)
                assert any("states no valid diameter" in w for w in r.expansion.cell_warnings)


def test_a_calibration_move_with_the_wire_mounted_runs_the_wire_guard(tmp_path, monkeypatch):
    """Cross-check 3, finding 1: a step with no wire check of its own (here a calibration step's joint move) while
    the wire is mounted: its moves go to the wire guard, so a move to 10 mm above the stock (25 mm clearance) is
    refused with the reason; a move 150 mm above is not."""
    from lithocam import post
    from lithocam.studio import calib_ops
    robot = program.load_robot("kr120")
    s = _cube_station(tmp_path, 25.0)
    _, q_hi, _ = _wire_poses(s, robot, 150.0)
    _, q_lo, _ = _wire_poses(s, robot, 10.0)
    goal = {}

    def fake_run(i, st, p, station, robot_, backend, q, add, recs, msgs, errors, part=None, issues=None,
                 table_deg=None):
        n = 12
        qs = [q + (goal["q"] - q) * t for t in np.linspace(0, 1, n)]
        add(i, "pin pose 1", qs, [False] * n, [True] * n)
        recs.append(post.Rec("movej", {"q": goal["q"].tolist(), "vj": None}))
        return goal["q"]
    monkeypatch.setattr(calib_ops, "run", fake_run)
    for name, q_goal, bad in (("CalNear", q_lo, True), ("CalClear", q_hi, False)):
        goal["q"] = q_goal
        p = s.program(name)
        p.add("set_tool", tool="S17")
        p.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
        p.add("movej", joints=np.degrees(q_hi).round(6).tolist(), speed=40.0)
        p.add("cal_tcp")
        r = s.simulate(name, collisions=True)
        msg = [e for e in r.errors if e.startswith("step 4: pin pose 1:") and "not proven clear of the stock box" in e]
        assert bool(msg) == bad and (not r.ok) == bad, (bad, r.errors)
        if bad:
            assert "25 mm" in msg[0] and "a wire tool is mounted" in msg[0]


@pytest.mark.parametrize("stock", [None, "no_zmax", "nan", "inf", "flat"])
def test_a_wire_station_without_its_stock_box_is_simulation_only(tmp_path, stock):
    """Claim C5 (cross-check 3): a wire_saw station without a usable stock box planned silently without the wire
    guard. Now a red cell warning names Station.stock, the machine post is refused with the place of the field, and
    a simulation-only post carries the SIMULATION ONLY banner first and _SIMONLY on the name. With the stock box set
    the stock refusal is gone (the cable allowance, not entered here, is what refuses)."""
    from lithocam.studio import api
    robot = program.load_robot("kr120")
    for case in (stock, "set"):
        s = _cube_station(tmp_path, 25.0)
        _, q_hi, _ = _wire_poses(s, robot, 150.0)
        good = dict(s.station.stock)
        s.station.stock = {None: None, "no_zmax": {k: v for k, v in good.items() if k != "zmax"},
                           "nan": dict(good, xmax=float("nan")), "inf": dict(good, xmin=-float("inf")),
                           "flat": dict(good, zmax=good["zmin"]), "set": good}[case]
        p = s.program("NoStock")
        p.add("set_tool", tool="S17")
        p.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
        p.add("movej", joints=np.degrees(q_hi).round(6).tolist(), speed=40.0)
        r = s.simulate("NoStock", collisions=True)
        assert r.ok and not r.errors, (case, r.errors)
        red = [w for w in r.expansion.cell_warnings if w.startswith("Station.stock: ")]
        if case == "set":
            assert not red and not r.expansion.stats.get("wire_stock_missing")
            with pytest.raises(program.PostRefused) as e:
                program.gate_records(s.station, r.expansion, tools=s._tool_map())
            assert str(e.value.place[1]["name"]).startswith("cable_"), e.value.place
            continue
        assert red and "the machine post is refused" in red[0], (case, r.expansion.cell_warnings)
        want = {None: "no stock box is set", "no_zmax": "the stock box has no zmax",
                "nan": "a bound that is not finite", "inf": "a bound that is not finite",
                "flat": "a min not below its max"}[case]
        assert want in r.expansion.stats["wire_stock_missing"] and want in red[0], (case, red)
        with pytest.raises(program.PostRefused) as e:
            program.gate_records(s.station, r.expansion, tools=s._tool_map())
        assert e.value.place == ("station", {"name": "stock"}) and "Station.stock" in str(e.value)
        with pytest.raises(api.ApiError, match="Station.stock"):
            s.post("NoStock", "krl", result=r)
        recs = program.gate_records(s.station, r.expansion, tools=s._tool_map(), cable_sim_only=True)
        assert recs[0].kind == "start" and recs[0].data["name"].endswith("_SIMONLY")
        assert recs[1].kind == "comment" and recs[1].data["text"] == program.WIRE_STOCK_SIM_BANNER
        code = s.post("NoStock", "krl", result=r, cable_sim_only=True)
        assert program.WIRE_STOCK_SIM_BANNER[:60] in code
        # with the cable allowance entered the stock box alone makes it simulation only (banner and _SIMONLY)
        s.station.cable_allowance = {"axis46_sum": {"measured_deg": 220.0, "date": "2026-11-30"},
                                     "table": {"no_cable": True, "turned_by": "continuous axis"}}
        r2 = s.simulate("NoStock", collisions=True)
        assert r2.ok and not r2.errors, (case, r2.errors)
        with pytest.raises(program.PostRefused) as e:
            program.gate_records(s.station, r2.expansion, tools=s._tool_map())
        assert e.value.place == ("station", {"name": "stock"})
        recs = program.gate_records(s.station, r2.expansion, tools=s._tool_map(), cable_sim_only=True)
        texts = [rc.data["text"] for rc in recs if rc.kind == "comment"]
        assert recs[0].data["name"].endswith("_SIMONLY") and texts[0] == program.WIRE_STOCK_SIM_BANNER
        assert program.CABLE_SIM_BANNER not in texts


# ---------------------------------------------------------------- wiresaw fixes 4 (audit of round 3)
CABLE_ENTERED = {"axis46_sum": {"measured_deg": 220.0, "date": "2026-11-30"},
                 "table": {"no_cable": True, "turned_by": "continuous axis"}}


def _expansion_fields(ex):
    """Every program.Expansion field but `origin` (a reloaded plan names its file), as JSON text: the post gate's
    inputs (mode, simulated_only, key, stats, cable, errors, typed issues, samples ok, collisions, records, cell
    warnings) among them."""
    from lithocam.studio import result
    out = {}
    for f in program.Expansion.__dataclass_fields__:
        if f == "origin":
            continue
        v = getattr(ex, f)
        if f == "segments":
            v = [[sg.step, sg.label, sg.tool, sg.yaw, sg.q, sg.feed, sg.ok, sg.tcp, sg.tcp_offset, sg.e1, sg.guard]
                 for sg in v]
        elif f == "records":
            v = [[rc.kind, rc.data] for rc in v]
        elif f == "typed_issues":
            v = [i.to_dict() for i in v]
        out[f] = json.dumps(v, default=result._jsonable, sort_keys=True)
    return out


def _gate(station, ex, tools, **kw):
    """The post gate's outcome: ("refused", text, place) or ("records", the records as JSON text)."""
    from lithocam.studio import result
    try:
        recs = program.gate_records(station, ex, tools=tools, **kw)
    except program.PostRefused as e:
        return ("refused", str(e), e.place)
    return ("records", json.dumps([[rc.kind, rc.data] for rc in recs], default=result._jsonable, sort_keys=True))


@pytest.mark.parametrize("stock", [None, "set"])
def test_a_saved_and_reloaded_wire_plan_keeps_every_gate_input(tmp_path, stock):
    """Wiresaw fixes 4, finding 1: result.save dropped Expansion.stats["wire_stock_missing"], so a stock=None wire
    plan saved, reloaded (not stale) and posted with Session.post wrote a 44-line machine program with no banner.
    Every Expansion field now round-trips, the gate gives the same outcome on the reloaded plan for every post mode,
    and a plan without the stat (a file saved before it was kept) is refused from the station itself."""
    from cable_example import EXAMPLE_BODY_CLEARANCE, example_cell
    from lithocam.studio import api, result
    robot = program.load_robot("kr120")
    s = _cube_station(tmp_path, 25.0)
    # Enter TEST fixture cell setup data (rules 8456b61, 75492a6, da3c641) so the stock box is the only refusal
    example_cell(s)
    s.set_body_clearance(dict(EXAMPLE_BODY_CLEARANCE, wire=25.0))
    _, q_hi, _ = _wire_poses(s, robot, 150.0)
    if stock is None:
        s.station.stock = None
    s.station.cable_allowance = CABLE_ENTERED          # so the stock box is the only refusal
    p = s.program("Saved")
    p.add("set_tool", tool="S17")
    p.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
    p.add("movej", joints=np.degrees(q_hi).round(6).tolist(), speed=40.0)
    r = s.simulate("Saved", collisions=True)
    assert r.ok and not r.errors, r.errors
    prog = next(x for x in s.station.programs if x.name == "Saved")
    path = result.save(tmp_path / "st.Saved.lcr.npz", s.station, prog, r.expansion)
    L = result.open_result(path, s.station, prog)
    assert not L.stale and L.expansion.key == r.expansion.key
    a, b = _expansion_fields(r.expansion), _expansion_fields(L.expansion)
    assert [f for f in a if a[f] != b[f]] == [], [(f, a[f][:200], b[f][:200]) for f in a if a[f] != b[f]]
    tools = s._tool_map()
    for kw in ({}, {"cable_sim_only": True}, {"simulation_only": True},
               {"allow_unreachable": True, "allow_no_collisions": True}):
        assert _gate(s.station, L.expansion, tools, **kw) == _gate(s.station, r.expansion, tools, **kw), kw
    if stock == "set":
        assert _gate(s.station, L.expansion, tools)[0] == "records"
        return
    assert L.expansion.stats["wire_stock_missing"] == "no stock box is set"
    with pytest.raises(api.ApiError, match="Station.stock"):
        s.post("Saved", "krl", result=L.expansion)
    code = s.post("Saved", "krl", result=L.expansion, cable_sim_only=True)
    assert program.WIRE_STOCK_SIM_BANNER[:60] in code
    for ex in (L.expansion, r.expansion):                 # no stat: the gate reads the station's stock box itself
        ex.stats.pop("wire_stock_missing")
        with pytest.raises(program.PostRefused) as e:
            program.gate_records(s.station, ex, tools=tools)
        assert e.value.place == ("station", {"name": "stock"}) and "no stock box is set" in str(e.value)
        recs = program.gate_records(s.station, ex, tools=tools, cable_sim_only=True)
        assert recs[0].data["name"].endswith("_SIMONLY") and recs[1].data["text"] == program.WIRE_STOCK_SIM_BANNER


def test_a_bool_or_text_is_no_wire_diameter_and_no_stock_bound():
    """Audit of round 3, minor gaps: wire_radius_mm(True) was 0.5 mm and wire_stock_problem took bool and text
    bounds (float(True) is 1.0, float("5") is 5.0). Neither is a size."""
    class Tool:
        diameter = 7.0
    t = Tool()
    assert program.wire_radius_mm(t) == 3.5
    for d in (True, False, np.bool_(True), "7", b"7"):
        t.diameter = d
        assert program.wire_radius_mm(t) is None, d
    good = {"xmin": -100.0, "xmax": 100.0, "ymin": -100.0, "ymax": 100.0, "zmin": 0.0, "zmax": 200}
    assert program.wire_stock_problem(good) is None
    for k in program.STOCK_KEYS:
        for v in (True, False, np.bool_(True), "50", b"50"):
            why = program.wire_stock_problem(dict(good, **{k: v}))
            assert why == "the stock box holds a bound that is not a number", (k, v, why)


def _held_guard(tmp_path):
    robot = program.load_robot("kr120")
    st = _turn_scene(tmp_path, robot)
    q = _q_for(robot, st, [230.0, 0.0, 150.0 + 600.0], DOWN_Y)

    def make():
        return program._make_wire_stock_guard(st, robot, _Clear(), [math.pi], 3.5, check_wire=True, clearance_mm=2.0)
    return q, make


def test_a_non_finite_table_angle_is_refused_and_never_hides_a_held_turn(tmp_path):
    """Wiresaw fixes 4, finding 2: _held_turns([q], [nan]) returned False and stored NaN, so the colliding turn of q to
    180 deg after it returned False too. A non-finite angle or joint is refused and not stored."""
    q, make = _held_guard(tmp_path)
    g = make()
    assert g._held_turns([q, q], [0.0, math.pi]).tolist() == [False, True]             # the turn collides (control)
    for bad in (float("nan"), float("inf"), -float("inf")):
        g = make()
        assert g._held_turns([q, q, q], [0.0, bad, math.pi]).tolist() == [False, True, True], bad
        assert len(g._held) == 1 and all(math.isfinite(v) for v in g._held.values()), dict(g._held)
        g = make()
        assert g._held_turns([q], [0.0]).tolist() == [False]
        assert bool(g._held_turns([q], [bad])[0]) and bool(g.in_collision_many([q], [bad])[0]), bad
        assert bool(g._held_turns([q], [math.pi])[0]), bad
    for j in (0, 3):
        qn = q.copy()
        qn[j] = float("nan")
        g = make()
        assert g._held_turns([qn], [0.0]).tolist() == [True] and len(g._held) == 0


def test_a_joint_too_large_to_bin_is_refused_and_never_stored(tmp_path):
    """Wiresaw fixes 5, finding 3 (audit of round 4, mutant M07 survived): a finite joint too large for the int64 key
    (q / HELD_TOL_RAD >= 2**62, e.g. 1e100 rad) is no joint value: refused (True) and never stored, at every angle,
    in each joint, alone and in a batch. Control: the same q with a normal joint is stored and not refused."""
    from lithocam.studio import wire_guard as WG
    q, make = _held_guard(tmp_path)
    edge = 2.0 ** 62 * WG.HELD_TOL_RAD
    g = make()
    assert g._held_turns([q], [0.0]).tolist() == [False] and len(g._held) == 1          # control
    for j in (0, 2, 5):
        for big in (1e100, -1e100, edge * 1.0001, -edge * 1.0001, edge):
            qb = q.copy()
            qb[j] = big
            g = make()
            assert g._held_turns([qb], [0.0]).tolist() == [True] and len(g._held) == 0, (j, big)
            assert g._held_turns([qb, qb], [0.0, math.pi]).tolist() == [True, True] and len(g._held) == 0, (j, big)
            assert g._held_key(qb) is None, (j, big)
            g = make()                                      # a batch: the normal row is stored, the large one is not
            assert g._held_turns([q, qb, q], [0.0, 0.5, 0.0]).tolist() == [False, True, False], (j, big)
            assert len(g._held) == 1, (j, big)
    qs = q.copy()
    qs[0] = edge * 0.5                                      # large but binnable: a key, stored
    g = make()
    assert g._held_key(qs) is not None and g._held_turns([qs], [0.0]).tolist() == [False] and len(g._held) == 1


def test_a_pose_colliding_where_it_stands_is_never_remembered_as_held_joints(tmp_path):
    """Wiresaw fixes 5, finding 3 (audit of round 4): in_collision and in_collision_many combined the static check and
    the held-turn memory with a non-short-circuit "|", so a pose that collides where it stands was stored as held
    joints and a later statically clear check of the same joints was refused as a turn from it. A pose refused where
    it stands is not stored now. A real held turn (clear at both ends, colliding between) is still refused."""
    q, make = _held_guard(tmp_path)
    es = np.radians(np.arange(0.0, 180.0, 1.0))
    static = make()._hits_only(np.repeat(q[None], len(es), axis=0), es)
    assert not static[0] and static.any()                    # premise: clear at 0 deg, colliding at some angle
    k_bad = int(np.nonzero(static)[0][0])
    e_bad = float(es[k_bad])
    k_far = k_bad + int(np.nonzero(~static[k_bad:])[0][0])  # the next clear angle past the colliding ones
    e_far = float(es[k_far])
    for single in (True, False):
        g = make()
        check = (lambda e: g.in_collision(q, e)) if single else (lambda e: bool(g.in_collision_many([q], e)[0]))
        assert check(e_bad) and len(g._held) == 0, single  # refused where it stands, not remembered
        assert not check(0.0) and len(g._held) == 1, single  # clear at 0 deg: not a turn from the refused pose
        assert check(e_bad) and len(g._held) == 1, single  # refused again, the memory keeps 0 deg
        assert not bool(g._hits_only([q], [e_far])[0])
        assert check(e_far), single                         # the held turn 0 -> e_far sweeps the collision
    g = make()                                              # one batch, in order
    assert g.in_collision_many([q, q, q], [e_bad, 0.0, e_far]).tolist() == [True, False, True]
    g = make()
    assert g.in_collision_many([q, q], [e_bad, 0.0]).tolist() == [True, False] and len(g._held) == 1


def test_a_held_turn_is_found_through_rounding_noise_and_other_joints_are_not_the_same(tmp_path):
    """Wiresaw fixes 4, finding 2: the key was the exact bytes of q, so 1 ULP in one joint missed the held turn. Joints
    within rounding noise of each other are the same joints, also across a bin edge of the key; joints 1e-6 rad apart
    (a real move) are not."""
    from lithocam.studio import wire_guard as WG
    q, make = _held_guard(tmp_path)
    for j in range(6):
        for to in (-np.inf, np.inf):
            qu = q.copy()
            qu[j] = np.nextafter(q[j], to)
            assert qu.tobytes() != q.tobytes()
            g = make()
            assert g._held_turns([q], [0.0]).tolist() == [False]
            assert g._held_turns([qu], [math.pi]).tolist() == [True], (j, to)
    # two joints 2e-15 rad apart on either side of a bin edge of joint 2 (they fall in neighbour bins)
    edge = (math.floor(q[1] / WG.HELD_TOL_RAD) + 0.5) * WG.HELD_TOL_RAD
    lo, hi = q.copy(), q.copy()
    lo[1], hi[1] = edge - 1e-15, edge + 1e-15
    assert np.rint(lo[1] / WG.HELD_TOL_RAD) != np.rint(hi[1] / WG.HELD_TOL_RAD)        # premise: two bins
    for first, then in ((lo, hi), (hi, lo)):
        g = make()
        assert g._held_turns([first], [0.0]).tolist() == [False]
        assert g._held_turns([then], [math.pi]).tolist() == [True]
    for j in range(6):                                  # 1e-6 rad in one joint: other joints, no held turn
        qd = q.copy()
        qd[j] += 1e-6
        g = make()
        assert g._held_turns([q], [0.0]).tolist() == [False]
        assert g._held_turns([qd], [math.pi]).tolist() == [False] and len(g._held) == 2, j


def test_a_held_turn_across_a_bin_edge_is_found_in_both_orders_by_tolerance_not_by_a_key(tmp_path):
    """Wiresaw fixes 6, finding 1 (audit of round 5): the binned key missed joints 2e-12 rad apart across a bin edge
    in one order (qa at edge - 0.5e-12, then qb at edge + 1.5e-12: the colliding turn 0 -> 63 deg was clear). The arm
    holds still when every joint is within HELD_TOL_RAD by an explicit comparison; every such turn is checked swept,
    in both orders, single and batched, for every pair of tiny offsets around a bin edge and a bin centre."""
    from lithocam.studio import wire_guard as WG
    q, make = _held_guard(tmp_path)
    e63 = math.radians(63.0)
    assert bool(make().joint_moves_hit([q], [q], [0.0], [e63])[0])               # premise: the turn collides
    assert not bool(make()._hits_only([q], [e63])[0])                             # and q is clear at 63 deg alone
    tol = WG.HELD_TOL_RAD
    edge = (math.floor(q[1] / tol) + 0.5) * tol
    qa, qb = q.copy(), q.copy()
    qa[1], qb[1] = edge - 0.5e-12, edge + 1.5e-12                                # the audit's reproduction
    for first, then in ((qa, qb), (qb, qa)):
        g = make()
        assert g._held_turns([first], [0.0]).tolist() == [False]
        assert g._held_turns([then], [e63]).tolist() == [True]
        assert g._held_turns([then], [e63]).tolist() == [True]                    # again: checked every time
        g = make()
        assert g._held_turns([first, then], [0.0, e63]).tolist() == [False, True]
        g = make()
        assert not g.in_collision(first, 0.0)
        assert g.in_collision(then, e63) and g.in_collision(then, e63)
        g = make()
        assert g.in_collision_many([first, then], [0.0, e63]).tolist() == [False, True]
    offs = (0.0, 1e-15, 5e-13, 1e-12, 1.5e-12, 2e-12, 1e-11, 1e-10, 4.99e-10)
    g = make()
    for j in (1, 4):
        for centre in ((math.floor(q[j] / tol) + 0.5) * tol, math.floor(q[j] / tol) * tol):
            for a in offs:
                for b in offs:
                    lo, hi = q.copy(), q.copy()
                    lo[j], hi[j] = centre - a, centre + b
                    assert abs(hi[j] - lo[j]) <= tol
                    for first, then in ((lo, hi), (hi, lo)):
                        g.reset_held()
                        assert g._held_turns([first, then], [0.0, e63]).tolist() == [False, True], (j, a, b)


def test_every_remembered_joints_within_tolerance_are_checked_swept_not_only_the_first(tmp_path):
    """Wiresaw fixes 7, finding 3 (audit of round 6, mutant W6_03 survived): checking only the first remembered joints
    within HELD_TOL_RAD (turn[:1]) passed every held-turn test. Two remembered joints 1.6e-9 rad apart (two rows), qa
    at 64 deg (its turn to 63 deg is clear; the audit's 62 deg collides where it stands in this scene) and qb at 0 deg
    (its turn to 63 deg collides); q between them, within 0.8e-9 rad of each, at 63 deg holds both: both turns are
    checked swept and q is refused, in either memory order, single and batched."""
    from lithocam.studio import wire_guard as WG
    q, make = _held_guard(tmp_path)
    e64, e63 = math.radians(64.0), math.radians(63.0)
    g = make()
    assert bool(g.joint_moves_hit([q], [q], [0.0], [e63])[0])                     # premise: 0 -> 63 deg collides
    assert not bool(g.joint_moves_hit([q], [q], [e64], [e63])[0])                 # premise: 64 -> 63 deg is clear
    assert not bool(g._hits_only([q], [e64])[0]) and not bool(g._hits_only([q], [0.0])[0])
    qa, qb = q.copy(), q.copy()
    qa[1], qb[1] = q[1] - 0.8e-9, q[1] + 0.8e-9
    assert abs(qb[1] - qa[1]) > WG.HELD_TOL_RAD and max(abs(qa[1] - q[1]), abs(qb[1] - q[1])) <= WG.HELD_TOL_RAD
    for (q1, e1), (q2, e2) in (((qa, e64), (qb, 0.0)), ((qb, 0.0), (qa, e64))):
        g = make()
        assert g._held_turns([q1], [e1]).tolist() == [False] and g._held_turns([q2], [e2]).tolist() == [False]
        assert len(g._held) == 2                                                  # two remembered joints
        assert g._held_turns([q], [e63]).tolist() == [True], (e1, e2)
        g = make()
        assert g._held_turns([q1, q2, q], [e1, e2, e63]).tolist() == [False, False, True], (e1, e2)
    g = make()                                                                    # control: only the clear turn
    assert g._held_turns([qa, q], [e64, e63]).tolist() == [False, False]


def test_a_remembered_row_that_is_not_finite_fails_closed(tmp_path):
    """Wiresaw fixes 7, finding 4 (audit of round 6): a NaN in a remembered row compared False with every joints, so
    _held_near skipped it and a held turn from it went unchecked. A non-finite remembered row refuses every check (no
    comparison holds) and nothing is stored; an unused row does not count. Control: the same check is clear without
    it."""
    q, make = _held_guard(tmp_path)
    q2 = q.copy()
    q2[2] += 1e-6                                                                 # other joints, clear here
    for bad in (float("nan"), float("inf")):
        g = make()
        assert g._held_turns([q], [0.0]).tolist() == [False]
        assert g._held_turns([q2], [0.0]).tolist() == [False]                     # control
        g = make()
        assert g._held_turns([q], [0.0]).tolist() == [False]
        free = int(np.argmin(g._held_on))
        g._held_Q[free, 1] = bad                                                  # an unused row does not count
        assert g._held_turns([q2], [0.0]).tolist() == [False]
        g = make()
        assert g._held_turns([q], [0.0]).tolist() == [False]
        g._held_Q[g._held_row[next(iter(g._held))], 1] = bad
        n = len(g._held)
        assert g._held_turns([q2], [0.0]).tolist() == [True], bad
        assert g._held_turns([q], [math.pi]).tolist() == [True] and len(g._held) == n, bad


def _wire_q(s, robot, P_wire_mm, R):
    """Joints that put the wire's middle at part-frame P (mm) with tool0 rotation R."""
    ee = E.load(E.LIBRARY / "bow_saw_truss_kr120.json")
    w = ee.wire_frame_m()[:3, 3] * 1000.0
    return _q_for(robot, s.station, np.asarray(P_wire_mm, float) - R @ w, R)


@pytest.mark.parametrize("kind", ["cal_tcp", "print_planar"])
def test_a_first_step_of_one_sample_and_a_print_move_are_checked_by_the_wire_guard(tmp_path, monkeypatch, kind):
    """Wiresaw fixes 4, finding 3: wire_add checked only moves between samples, so a first-step calibration or print
    segment of one sample with the wire 10 mm above the stock (25 mm clearance) was ok; and no test ran a print step
    with the wire mounted. Now every sample is checked; a print move between two clear samples whose joint-linear
    path is proven clear but whose straight tool0 line runs through the stock is refused (print steps may post a
    straight move)."""
    from lithocam import post
    from lithocam.studio import calib_ops, print_ops
    robot = program.load_robot("kr120")
    s = _cube_station(tmp_path, 25.0)
    _, q_lo, _ = _wire_poses(s, robot, 10.0)
    _, q_hi, _ = _wire_poses(s, robot, 150.0)
    z = float(s.station.stock["zmax"]) - 20.0
    qa, qb = (_wire_q(s, robot, [x, 0.0, z], DOWN_Y) for x in (-600.0, 600.0))
    g = program._make_wire_stock_guard(s.station, robot, _Clear(), [0.0], 3.5, check_wire=True, clearance_mm=25.0)
    Q2, E2 = np.array([qa, qb]), np.zeros(2)
    Rw, tw = g.work_poses(Q2)
    assert not g._hits_only(Q2, E2).any() and not bool(g.joint_moves_hit(Q2[:1], Q2[1:], E2[:1], E2[1:])[0])
    assert bool(g.table_linear_moves_hit(Rw[:1], tw[:1], Rw[1:], tw[1:], E2[:1], E2[1:])[0])     # premise
    goal = {}

    def emit(i, add, recs):
        qs = goal["qs"]
        add(i, "path 1", qs, [False] * len(qs), [True] * len(qs))
        for x in qs:
            recs.append(post.Rec("movej", {"q": np.asarray(x).tolist(), "vj": None}))
        return np.asarray(qs[-1])

    def fake_cal(i, st, p, station, robot_, backend, q, add, recs, msgs, errors, part=None, issues=None,
                 table_deg=None):
        return emit(i, add, recs)

    def fake_print(i, st, p, station, robot_, backend, q, add, recs, msgs, errors, proc, part, ops_log,
                   motion_hits=None):
        return emit(i, add, recs)
    monkeypatch.setattr(calib_ops, "run", fake_cal)
    monkeypatch.setattr(print_ops, "run", fake_print)
    cases = [("One", [q_lo], "1 of 1 samples"), ("OneClear", [q_hi], None)]
    if kind.startswith("print_"):
        cases += [("Clip", [qa, qb], "0 of 2 samples and 1 of 1 moves"), ("Stay", [q_hi, q_hi], None)]
    for name, qs, bad in cases:
        goal["qs"] = qs
        p = s.program(kind + name)
        p.add("set_tool", tool="S17")
        p.add(kind)                                   # the first motion of the program: no move into it
        r = s.simulate(kind + name, collisions=True)
        msg = [e for e in r.errors if e.startswith("step 2: path 1:") and "not proven clear of the stock box" in e]
        assert bool(msg) == bool(bad) and (not r.ok) == bool(bad), (name, r.errors)
        if bad:
            assert bad in msg[0] and "25 mm" in msg[0] and "a wire tool is mounted" in msg[0], msg
            assert r.expansion.unreachable >= 1


def test_a_payload_mass_not_filled_is_refused_for_the_machine_and_simulation_only_for_simulation(tmp_path):
    """Wiresaw fixes 4 (coordinator): a tool record whose payload mass is 0 kg, missing, NaN or infinite is not
    filled: the machine post (KRL) is refused; a simulation-only post carries PAYLOAD_SIM_BANNER first, _SIMONLY on
    the name and a PLACEHOLDER load line. With the stated mass the post has no such banner (control)."""
    import copy
    from cable_example import EXAMPLE_BODY_CLEARANCE, example_cell
    from lithocam import post
    from lithocam.studio import api
    robot = program.load_robot("kr120")
    s = _cube_station(tmp_path, 25.0)
    # Enter TEST fixture cell setup data (rules 8456b61, 75492a6, da3c641) so only unfilled payload makes it SIMONLY
    example_cell(s)
    s.set_body_clearance(dict(EXAMPLE_BODY_CLEARANCE, wire=25.0))
    _, q_hi, _ = _wire_poses(s, robot, 150.0)
    s.station.cable_allowance = CABLE_ENTERED
    p = s.program("Pay")
    p.add("set_tool", tool="S17")
    p.add("movej", joints=[0.0, -130.0, 80.0, 0.0, 50.0, 0.0], speed=40.0)
    p.add("movej", joints=np.degrees(q_hi).round(6).tolist(), speed=40.0)
    r = s.simulate("Pay", collisions=True)
    assert r.ok and not r.errors, r.errors
    tools = [rc for rc in r.expansion.records if rc.kind == "tool"]
    assert tools and all(post.payload(rc.data)[0] for rc in tools)          # the stated bow load (control)
    code = s.post("Pay", "krl", result=r.expansion, cable_sim_only=True)
    assert "the payload mass of tool" not in code and "_SIMONLY" not in code
    for m in (0.0, None, float("nan"), float("inf")):
        ex = copy.copy(r.expansion)
        ex.records = [post.Rec(rc.kind, dict(rc.data, mass=m)) if rc.kind == "tool" else rc
                      for rc in r.expansion.records]
        assert program.unknown_payload_tools(ex.records) == ["S17"], m
        with pytest.raises(api.ApiError, match="payload .* is not known"):
            s.post("Pay", "krl", result=ex)
        code = s.post("Pay", "krl", result=ex, cable_sim_only=True)
        assert program.PAYLOAD_SIM_BANNER.format("S17")[:80] in code and "_SIMONLY" in code, m
        assert "PLACEHOLDER: payload of tool S17" in code, m
        recs = program.gate_records(s.station, ex, tools=s._tool_map(), cable_sim_only=True)
        assert recs[0].data["name"].endswith("_SIMONLY") and recs[1].data["text"].startswith(
            "SIMULATION ONLY - NOT FOR MACHINING - the payload mass of tool(s) S17"), m


def test_deferred_table_index_link_uses_wrist_window(monkeypatch):
    """Task 108 (S3): _index_with_wire_guard ran links.index outside posture.wrist_scope, so RRT-Connect on a deferred
    turntable index link sampled waypoints outside |q4 + q6| <= 180 deg (wire_twisted_column_kr120 record 99: 197.5 deg)
    that post_validator then refused. links.index now runs inside wrist_scope just like guarded_link."""
    from lithocam import linkplan

    seen = []
    real_plan = linkplan.plan_link

    def spy_plan(robot_, be_, qa, qb, scene, options=None, **kw):
        seen.append((float(np.degrees(robot_.lower[3])), float(np.degrees(robot_.upper[3])),
                     getattr(robot_, "wrist_sum", None)))
        return real_plan(robot_, be_, qa, qb, scene, options=options, **kw)

    monkeypatch.setattr(linkplan, "plan_link", spy_plan)
    st = program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04}, cable_allowance=None)
    robot = program.load_robot("kr120")
    # Out-of-window start (q4 + q6 = 195 deg > 180 deg placeholder): refused by links.index inside wrist_scope
    prog_bad = program.Program("IdxBad", [
        program.Step("movej", {"joints": [0.0, -130.0, 80.0, 100.0, 50.0, 95.0], "speed": 40.0}),
        program.Step("setup", {"yaw": 90.0}),
        program.Step("movej", {"joints": [0.0, -130.0, 80.0, 0.0, 50.0, 0.0], "speed": 40.0}),
    ])
    ex_bad = program.expand(st, robot, prog_bad, {}, None, backend=_Clear())
    assert seen, "links.index did not call linkplan.plan_link"
    lo4, hi4, ws = seen[0]
    assert lo4 == pytest.approx(-180.0) and hi4 == pytest.approx(180.0)
    assert ws is not None and math.degrees(ws[1]) == pytest.approx(180.0)
    assert any("outside the joint or table limits" in e for e in ex_bad.errors), ex_bad.errors
    # Control: in-window start (q4 + q6 = 100 deg <= 180 deg) plans cleanly inside wrist_scope
    seen.clear()
    prog_ok = program.Program("IdxOk", [
        program.Step("movej", {"joints": [0.0, -130.0, 80.0, 50.0, 50.0, 50.0], "speed": 40.0}),
        program.Step("setup", {"yaw": 90.0}),
        program.Step("movej", {"joints": [0.0, -130.0, 80.0, 0.0, 50.0, 0.0], "speed": 40.0}),
    ])
    ex_ok = program.expand(st, robot, prog_ok, {}, None, backend=_Clear())
    assert not ex_ok.errors, ex_ok.errors
    assert seen and seen[0][2] is not None and math.degrees(seen[0][2][1]) == pytest.approx(180.0)
