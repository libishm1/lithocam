# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cell calibration in the studio: scan poses (lithocam.scanpose), the cal_* steps, the api methods, the sheet's
joint-move time, and the session planning on a calibrated UR10e."""
import math
import os
from pathlib import Path

import numpy as np
import pytest

from cable_example import FIXTURE_CABLE, FIXTURE_DATE, example_cable  # noqa: E402,F401

from lithocam import post, scanpose, timelaw, urcal
from lithocam.studio import api, catalog, program, sheet
from lithocam.studio import kinematics as K
from needs_core import needs_core  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CONF = ROOT / "examples" / "data" / "ur10e_calibration_synthetic.conf"
HOME = [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]


def _session(cable=None):
    """The test cell with the 270 deg TEST fixture cable data (tests/cable_example.py), or the fixture data `cable`."""
    s = api.Session("ur10e")
    s.set_work_frame([0.75, 0.0, 0.0])
    s.set_stock(0, 200, 0, 150, 0, 120)
    if cable is not None:
        s.station.cable_allowance = cable
    return example_cable(s)


def _wrist_example(deg):
    """TEST fixture cable data entered by the test (no EXAMPLE label: these tests machine-post; owner 2026-12-06), NOT a
    measurement of any cell: a wrist limit of `deg`, the table as in FIXTURE_CABLE."""
    return {"wrist": {"measured_deg": float(deg), "date": FIXTURE_DATE},
            "table": dict(FIXTURE_CABLE["table"])}


def _pose_moves(recs, is_marker):
    """The calibration-pose joint moves of a program, as calib_ops marks them: the movej right before its pose marker
    (`is_marker(record)`: the capture dwell or pause of a scan view, the "TCP pose" pause of a pin pose). Every other
    movej must be a link the link planner split within the cell's travel ("split": True), so nothing is hidden:
    returns (pose moves, link moves) and asserts that."""
    poses, links = [], []
    for k, x in enumerate(recs):
        if x.kind != "movej":
            continue
        if k + 1 < len(recs) and is_marker(recs[k + 1]):
            poses.append(x)
        else:
            links.append(x)
    assert all(x.data.get("split") is True for x in links), [x.data for x in links]
    return poses, links


def _turn_deg(Q):
    """max(|axis 4|, |axis 6|, |axis 4 + axis 6|) per joint row, deg (the neutral angles are 0 here)."""
    Q = np.degrees(np.asarray(Q, float).reshape(-1, 6))
    return np.maximum(np.maximum(np.abs(Q[:, 3]), np.abs(Q[:, 5])), np.abs(Q[:, 3] + Q[:, 5]))


# ---------------------------------------------------------------- scanpose
def test_ring_viewpoints_look_at_the_centre_from_the_standoff():
    c = np.array([0.8, 0.1, 0.2])
    V = scanpose.ring_viewpoints(c, 0.15, 0.3, (20, 50), 6)
    assert len(V) == 12
    for T in V:
        assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-12) and np.linalg.det(T[:3, :3]) > 0
        d = c - T[:3, 3]
        assert np.linalg.norm(d) == pytest.approx(0.45)
        assert np.allclose(T[:3, 2], d / np.linalg.norm(d)) and abs(T[2, 0]) < 1e-12     # x horizontal
    el = [math.degrees(math.asin((T[2, 3] - c[2]) / 0.45)) for T in V]
    assert np.allclose(el, [20] * 6 + [50] * 6)
    sector = scanpose.ring_viewpoints(c, 0.15, 0.3, (30,), 5, 135.0, 90.0)
    az = [math.degrees(math.atan2(T[1, 3] - c[1], T[0, 3] - c[0])) % 360 for T in sector]
    assert np.allclose(az, [135, 157.5, 180, 202.5, 225])


def test_plan_scan_reaches_the_robot_side_and_checks_every_pose():
    rob = K.load_urdf(ROOT / "cells" / "ur10e.urdf")
    c, box = np.array([0.75, 0.0, 0.1]), (np.array([0.65, -0.1, 0.0]), np.array([0.85, 0.1, 0.2]))
    V = scanpose.ring_viewpoints(c, 0.17, 0.3, (25, 55), 6, 180.0, 360.0)
    sensor = np.eye(4)
    sensor[2, 3] = 0.1
    plan = scanpose.plan_scan(rob, V, sensor, HOME, [HOME], part_box=box, clearance=0.03)
    assert plan.reached >= 6 and len(plan.status) == 12
    r = K.load_urdf(ROOT / "cells" / "ur10e.urdf")
    r.tcp_offset = sensor
    for q, W, s in zip(plan.joints, plan.poses, plan.status):
        if s != "ok":
            continue
        T = r.tcp(q)
        assert np.linalg.norm(T[:3, 3] - W[:3, 3]) < 1e-4 and np.allclose(T[:3, 2], W[:3, 2], atol=1e-3)
        assert not scanpose.simple_collision(r, q, box, 0.03, 0.0)
        assert np.all(q >= r.lower) and np.all(q <= r.upper)
    assert np.allclose(rob.tcp_offset, np.eye(4))                 # the caller's robot is untouched


def test_simple_collision_sees_the_part_box_and_the_floor():
    rob = K.load_urdf(ROOT / "cells" / "ur10e.urdf")
    q = np.array(HOME)
    tip = rob.tcp(q)[:3, 3]
    assert scanpose.simple_collision(rob, q, (tip - 0.05, tip + 0.05), 0.0, None)
    assert not scanpose.simple_collision(rob, q, (tip + 1.0, tip + 1.1), 0.0, None)
    assert scanpose.simple_collision(rob, q, None, 0.0, floor_z=tip[2] + 0.01)


def test_coverage_counts_points_facing_a_view():
    P = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0, 0.0]])
    N = np.array([[0, 0, 1], [0, 0, 1], [0, 0, -1.0]])
    T = scanpose.look_at([0, 0, 0.5], [0, 0, 0])
    assert scanpose.coverage(P, N, [T], fov_deg=60, max_range=1.0).tolist() == [True, True, False]


# ---------------------------------------------------------------- studio steps and api
def test_calibration_steps_are_in_the_catalogue():
    for k in ("cal_tcp", "cal_frame", "cal_scan"):
        spec = catalog.BY_ID[k]
        assert spec.category == "Setup" and spec.status == "done" and spec.doc
    assert api.step("cal_scan")["params"][0]["key"] == "standoff"


@needs_core
def test_cal_scan_step_posts_reached_views_with_a_capture_dwell():
    s = _session()
    p = s.program("Main")
    p.add("cal_scan", standoff=300.0, elevations="25, 55", per_ring=6, dwell=0.5)
    r = s.simulate("Main")
    assert not r.errors, r.messages
    m = [x for x in r.messages if "scan poses:" in x][0]
    reached = int(m.split("scan poses: ")[1].split(" of")[0])
    assert reached >= 4
    recs = r.expansion.records
    # the scan views by their capture dwell (every other joint move is a split link piece: _pose_moves); until
    # 2026-12-06 the test counted every movej as a view, and the link limits' split pieces broke the count
    poses, _ = _pose_moves(recs, lambda x: x.kind == "dwell" and x.data.get("seconds") == 0.5)
    assert len(poses) == reached and sum(x.kind == "dwell" for x in recs) == reached
    # tool-upright round 9 (cb667c2): a station with a spindle preset entered refuses an untooled stream at the gate
    with pytest.raises(api.ApiError, match="no tool record with a TCP before this motion"):
        s.post("Main", "urscript", collisions=False, allow_no_collisions=True)
    # bare flange (calibration exemption, test_upright_fix6): machine post refuses (no spindle entered, 8456b61),
    # SIMULATION ONLY posts every reached view with its capture dwell
    s.station.spindle = None
    with pytest.raises(api.ApiError, match="Spindle and end effector"):
        s.post("Main", "urscript", collisions=False, allow_no_collisions=True)
    text = s.post("Main", "urscript", collisions=False, allow_no_collisions=True, sim_only=True)
    assert text.count("sleep(0.500)") == reached


@needs_core
def test_cal_tcp_posts_pin_poses_and_solves_measured_ones():
    # the step chooses the IK branch, the wrist turn and the spin of every pin pose inside the 270 deg EXAMPLE
    # allowance (studio.wrist_poses); 895be92 turned axis 6 by 421.6 deg here and was refused
    s = _session()
    p = s.program("Main")
    # tool-upright round 9 (cb667c2): mount the tool before calibration motions on a spindle-equipped station
    p.add("set_tool", tool="W7")
    p.add("cal_tcp", poses=4, tilt=20.0)
    r = s.simulate("Main")
    assert not r.errors, r.messages
    assert sum(x.kind == "pause" for x in r.expansion.records) == 4
    assert not [i for i in r.expansion.typed_issues if i.code == "CABLE_ALLOWANCE"]
    assert _turn_deg(r.expansion.joints()).max() <= 270.0 and r.expansion.cable["wrist"]["over"] == 0
    a6 = r.expansion.cable["axes"]["axis6"]
    assert a6["range_deg"] < 90.0, a6                     # the spin about the tool axis is used, not a wrist turn
    assert any("wrist chosen inside the cable allowance (measured limit)" in m for m in r.messages)
    text = s.post("Main", "urscript", collisions=False, allow_no_collisions=True)   # through the Post gate
    assert text.count("movej(") >= 4
    # measured flange poses touching a pin with a 180 mm tip (controller numbers: mm and rotation vectors)
    tip, pin = np.array([0.0, 0.0, 180.0]), np.array([-700.0, 50.0, 30.0])
    rows = []
    for ax, ang in (((1, 0, 0), 180), ((1, 0.2, 0), 160), ((0.9, -0.3, 0.1), 155), ((1, 0, 0.3), 165)):
        a = np.asarray(ax, float) / np.linalg.norm(ax) * math.radians(ang)
        from lithocam.ursim import _rotvec_matrix
        R = _rotvec_matrix(a)
        rows.append(list(pin - R @ tip) + list(a))
    txt = "; ".join(",".join("{:.9f}".format(v) for v in r_) for r_ in rows)
    s2 = _session()
    s2.program("Main").add("cal_tcp", flange_poses=txt)
    r2 = s2.simulate("Main")
    m = [x for x in r2.messages if "TCP (pivot" in x][0]
    assert "x 0.000, y 0.000, z 180.000 mm" in m.replace("-0.000", "0.000")
    d = s2.calibrate_tcp(rows, "sphere")
    assert np.allclose(d["tcp"], tip, atol=1e-6) and np.allclose(d["pivot"], pin, atol=1e-6)


@needs_core
def test_cal_tcp_pose_with_no_solution_inside_the_allowance_is_refused_by_name():
    # an EXAMPLE of a dressing none of the pin poses fits on this cell (10 deg each way): nothing is loosened, the
    # refusal is the typed CABLE_ALLOWANCE and it names the pose and the reason
    s = _session(_wrist_example(10.0))
    s.program("Main").add("cal_tcp", poses=4, tilt=20.0)
    r = s.simulate("Main")
    cab = [i for i in r.expansion.typed_issues if i.code == "CABLE_ALLOWANCE" and i.step == 0]
    assert "the joints before the step are outside" in cab[0].message         # home turns axis 4 by 90 deg itself
    cab = cab[1:]
    assert len(cab) == 4 and all(i.severity == "error" for i in cab), r.errors
    for k, i in enumerate(cab):
        assert "pin pose {} (tilt".format(k + 1) in i.message and "not posted" in i.message
        assert "no solution inside the cable allowance (measured limit)" in i.message and "axis 4" in i.message
        assert i.limit == pytest.approx(10.0) and i.value > 10.0 and i.message in r.errors
    assert not any(x.kind == "pause" for x in r.expansion.records)          # no pin pose is posted
    assert any("fewer than 4 reachable pin poses" in e for e in r.errors)
    with pytest.raises(api.ApiError) as e:
        s.post("Main", "urscript", collisions=False, allow_no_collisions=True)
    assert "cable allowance" in str(e.value)


@needs_core
def test_cal_frame_and_cal_scan_post_inside_a_narrower_example_allowance():
    # 160 deg EXAMPLE: 895be92 posted |axis 4 + axis 6| up to 249.4 deg (probe points) and 240.7 deg (scan views)
    # and was refused; the poses and the joint moves between them now stay inside
    s = _session(_wrist_example(160.0))
    s.program("Probe").add("cal_frame", nominal="0,0,120; 200,0,120; 0,150,120; 200,150,120")
    r = s.simulate("Probe")
    assert not r.errors, r.errors
    labels = [x.data["text"].split(":")[0] for x in r.expansion.records if x.kind == "pause"]
    assert labels == ["Probe point {}".format(k) for k in (1, 2, 3, 4)]      # in the order given
    assert _turn_deg(r.expansion.joints()).max() <= 160.0
    s.program("Scan").add("cal_scan", standoff=300.0, elevations="25, 55", per_ring=6, dwell=0.5)
    r = s.simulate("Scan")
    assert not r.errors, r.errors
    assert sum(x.kind == "dwell" for x in r.expansion.records) >= 4
    assert _turn_deg(r.expansion.joints()).max() <= 160.0
    assert any("0 outside the cable allowance" in m for m in r.messages)
    # a scan view with no solution inside a 20 deg EXAMPLE is named, and the api reports it as "cable"
    s2 = _session(_wrist_example(20.0))
    s2.program("Scan").add("cal_scan", standoff=300.0, elevations="25, 55", per_ring=6, dwell=0.5)
    r2 = s2.simulate("Scan")
    cab = [i for i in r2.expansion.typed_issues if i.code == "CABLE_ALLOWANCE" and i.step == 0]
    assert "the joints before the step are outside" in cab[0].message         # home, under 20 deg
    cab = cab[1:]
    assert cab and all("scan view " in i.message and "not posted" in i.message for i in cab)
    d = s2.scan_poses(standoff=300.0, elevations=(25, 55), per_ring=6)
    assert d["cable"] == len(cab) and [v["status"] for v in d["views"]].count("cable") == d["cable"]


def _codes(r, step=0):
    return [i.code for i in r.expansion.typed_issues if i.severity == "error" and i.step == step]


def _refused_at_the_gate(s, name="Main"):
    with pytest.raises(api.ApiError):
        s.post(name, "urscript", collisions=False, allow_no_collisions=True)


@needs_core
def test_poses_whose_moves_all_leave_the_allowance_are_cable_errors_never_a_quiet_success():
    # review of b51d45f, finding 1: an EXAMPLE limit measured against axis 5 with two dips and a start between them.
    # Every probe point has a hundred solutions inside the limits and no joint move into one that stays inside. The
    # branch gave up after 16n + 16 retries and posted 0 of 3 points with three "out of reach" messages and no error
    tab = [[-180.0, 400.0], [-70.0, 400.0], [-65.0, 20.0], [-50.0, 20.0], [-45.0, 400.0], [-35.0, 400.0],
           [-30.0, 20.0], [-10.0, 20.0], [-5.0, 400.0], [180.0, 400.0]]
    cable = {"wrist": {"by_axis5": tab, "date": FIXTURE_DATE}, "table": dict(FIXTURE_CABLE["table"])}
    q0 = np.radians([0.0, -90.0, 90.0, -90.0, -40.0, 0.0])
    s = _session(cable)
    s.program("Main").add("cal_frame", nominal="0,0,120; 200,0,120; 0,150,120")
    r = s.simulate("Main", q0=q0)
    cab = [i for i in r.expansion.typed_issues if i.code == "CABLE_ALLOWANCE" and i.step == 0]
    assert len(cab) == 3 and not any(x.kind in ("pause", "movej") for x in r.expansion.records), r.errors
    for k, i in enumerate(cab):
        assert "probe point {} ".format(k + 1) in i.message and "no joint move into one stays inside" in i.message
        assert i.message.endswith("not posted") and i.message in r.errors
    assert not any("out of reach" in m for m in r.messages)
    assert "CAL_TOO_FEW" in _codes(r)
    _refused_at_the_gate(s)
    # the same table for the pin poses: each pose is named with the cable as its cause, not "fewer than 4 reachable"
    s = _session(cable)
    s.program("Main").add("cal_tcp", poses=4, tilt=20.0)
    r = s.simulate("Main", q0=q0)
    posted = sum(x.kind == "pause" for x in r.expansion.records)
    assert _codes(r).count("CABLE_ALLOWANCE") >= 4 - posted and posted < 4 and not any(
        "out of reach" in e for e in r.errors)
    _refused_at_the_gate(s)


class _FakeBackend:
    """A collision backend for the tests: in_collision(q) is `rule(q)`."""
    checks_collision = True
    name = "test backend"
    table_axis = False

    def __init__(self, rule):
        self.rule = rule

    def in_collision(self, q, e1=None):
        return bool(self.rule(np.asarray(q, float)))

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        # the rule at the motion's ends (a backend without a continuous check is refused since 2026-12-06: every
        # motion of it counts as not proven)
        return self.in_collision(qa) or self.in_collision(qb)


def _expand(s, backend, name="Main"):
    return program.expand(s.station, s.robot, s._prog(name), s._tool_map(), None, None, backend=backend)


@needs_core
def test_a_pose_that_collides_is_refused_and_colliding_samples_of_a_move_are_marked():
    # review of b51d45f, finding 2: every solution of a pin pose collides at the pose itself (nowhere on the way).
    # The branch posted the pose, said "its motion is marked colliding" and marked nothing
    from lithocam.studio import wrist_poses as WP
    seen = []
    real = WP.WristChoice.candidates

    def spy(self, robot, T, ref):
        out = real(self, robot, T, ref)
        seen.append(out[1])
        return out

    s = _session()
    s.program("Main").add("cal_tcp", poses=4, tilt=20.0)
    mp = pytest.MonkeyPatch()
    mp.setattr(WP.WristChoice, "candidates", spy)
    try:
        ex0 = _expand(s, _FakeBackend(lambda q: False))
    finally:
        mp.undo()
    assert not ex0.errors and sum(x.kind == "movej" for x in ex0.records) == 4 and ex0.unreachable == 0
    C = np.vstack(seen)
    ex = _expand(s, _FakeBackend(lambda q: bool(np.any(np.max(np.abs(C - q), axis=1) < 1e-9))))
    codes = [i.code for i in ex.typed_issues if i.severity == "error"]
    assert codes.count("POSE_COLLISION") == 4 and "CAL_TOO_FEW" in codes
    assert not any(x.kind in ("movej", "pause") for x in ex.records)
    for k, i in enumerate(i for i in ex.typed_issues if i.code == "POSE_COLLISION"):
        assert "pin pose {} (tilt".format(k + 1) in i.message and "collides at the pose: not posted" in i.message
        assert i.step == 0 and i.message in ex.errors
    assert not any("marked colliding" in m for m in ex.messages)
    with pytest.raises(program.PostRefused):
        program.gate_records(s.station, ex, False, False, s._tool_map())
    # the joints the free plan took collide: other solutions are taken, nothing collides at a pose
    took = [np.asarray(x.data["q"], float) for x in ex0.records if x.kind == "movej"]
    hit = lambda q: any(np.allclose(q, t, atol=1e-9) for t in took)  # noqa: E731
    ex1 = _expand(s, _FakeBackend(hit))
    now = [np.asarray(x.data["q"], float) for x in ex1.records if x.kind == "movej"]
    assert not ex1.errors and len(now) == 4 and not any(hit(q) for q in now)
    # a contact on the way (axis 4 between -103 and -97 deg; the poses are beyond -114): every posted sample of the
    # joint moves that collides is marked, so the gate refuses the program
    band = lambda q: abs(math.degrees(q[3]) + 100.0) < 3.0  # noqa: E731
    ex2 = _expand(s, _FakeBackend(band))
    n_hit = n_marked = 0
    for seg in ex2.segments:
        for q, ok in zip(np.asarray(seg.q, float).reshape(-1, 6), np.asarray(seg.ok, bool)):
            if band(q):
                n_hit += 1
                n_marked += int(not ok)
    assert n_hit >= 2 and n_marked == n_hit and ex2.unreachable >= n_hit
    with pytest.raises(program.PostRefused):
        program.gate_records(s.station, ex2, False, False, s._tool_map())
    # the probe points alike
    s = _session()
    s.program("Main").add("cal_frame", nominal="0,0,120; 200,0,120; 0,150,120")
    ex = _expand(s, _FakeBackend(lambda q: True))
    codes = [i.code for i in ex.typed_issues if i.severity == "error"]
    assert codes.count("POSE_COLLISION") == 3 and "CAL_TOO_FEW" in codes and not any(
        x.kind == "movej" for x in ex.records)


@needs_core
def test_cal_frame_refuses_fewer_points_than_the_frame_needs():
    # review of b51d45f, finding 4 (also on 895be92): three points out of reach posted 0 of 3 with messages only
    for nominal, method, code, text in (
            ("100,75,120", "pairs", "CAL_TOO_FEW", "needs 3 or more points"),
            ("0,0,120; 200,0,120", "icp", "CAL_TOO_FEW", "needs 3 or more points"),
            ("0,0,120; 200,0,120; 0,150,120; 200,150,120", "three", "CAL_TOO_FEW", "exactly 3 points"),
            ("0,0,120; 100,0,120; 200,0,120", "pairs", "CAL_DEGENERATE", "collinear")):
        s = _session()
        s.program("Main").add("cal_frame", nominal=nominal, method=method)
        r = s.simulate("Main")
        assert _codes(r) == [code] and text in r.errors[0], (nominal, r.errors)
        assert not any(x.kind in ("movej", "pause") for x in r.expansion.records)
        _refused_at_the_gate(s)
    s = _session()
    s.program("Main").add("cal_frame", nominal="5000,0,120; 5200,0,120; 5000,150,120")
    r = s.simulate("Main")
    assert _codes(r) == ["POSE_UNREACHABLE"] * 3 + ["CAL_TOO_FEW"], r.errors
    assert all("probe point {} is out of reach".format(k + 1) in r.errors[k] for k in range(3))
    assert "fewer than 3 probe points posted" in r.errors[3]
    _refused_at_the_gate(s)
    # one point of four out of reach: three are posted, the fourth is still an error by name
    s = _session()
    s.program("Main").add("cal_frame", nominal="0,0,120; 200,0,120; 0,150,120; 5000,0,120")
    r = s.simulate("Main")
    assert _codes(r) == ["POSE_UNREACHABLE"] and "probe point 4 is out of reach" in r.errors[0]
    assert sum(x.kind == "pause" for x in r.expansion.records) == 3
    _refused_at_the_gate(s)
    # a pin pose out of reach is an error by name too, also while 4 or more are posted
    s = _session()
    s.program("Main").add("cal_tcp", poses=4, tilt=20.0, pin="5000,0,0")
    r = s.simulate("Main")
    assert _codes(r) == ["POSE_UNREACHABLE"] * 4 + ["CAL_TOO_FEW"] and "pin pose 1 (tilt 0 deg) is out of reach" in \
        r.errors[0]


@needs_core
def test_station_wrist_turn_limit_with_a_bad_number_is_refused():
    # review of b51d45f, finding 5: the calibration steps read link_planning.wrist_turn_limit; a NaN neutral angle
    # and an inf limit were taken (the limit switched off) and the program posted
    nan, inf = float("nan"), float("inf")
    for wtl, key in (({"axis4_deg": 200.0, "neutral4_deg": nan}, "neutral4_deg"), ({"axis6_deg": inf}, "axis6_deg"),
                     ({"axis6_deg": 200.0, "neutral6_deg": True}, "neutral6_deg"),
                     ({"axis5_deg": [-inf, inf]}, "axis5_deg")):
        s = _session()
        s.station.link_planning = {"wrist_turn_limit": wtl}
        s.program("Main").add("cal_tcp", poses=4, tilt=20.0)
        r = s.simulate("Main")
        assert len(r.errors) == 1 and "wrist_turn_limit " + key in r.errors[0], (wtl, r.errors)
        assert not any(x.kind in ("movej", "pause") for x in r.expansion.records)
        _refused_at_the_gate(s)
    s = _session()                                        # a good one is kept: axis 6 within 15 deg (21.7 without)
    s.station.link_planning = {"wrist_turn_limit": {"axis6_deg": 15.0}}
    s.program("Main").add("cal_tcp", poses=4, tilt=20.0)
    r = s.simulate("Main")
    assert not r.errors, r.errors
    # the 4 pin poses by their "TCP pose" pause; every joint move (poses and split link pieces) inside the 15 deg
    poses, links = _pose_moves(r.expansion.records, lambda x: x.kind == "pause" and
                               str(x.data.get("text", "")).startswith("TCP pose"))
    a6 = [math.degrees(x.data["q"][5]) for x in poses + links]
    assert len(poses) == 4 and all(abs(v) <= 15.0 + 1e-6 for v in a6), a6


@needs_core
def test_the_typed_home_pose_is_refused_by_a_90_deg_limit_and_the_message_says_by_how_much():
    # review of b51d45f, finding 7. The UR10e home pose is typed -1.5708 rad: axis 4 is at -90.0002 deg. Decision:
    # a true refusal. A limit has no margin (no physical default); the step says which joints and by how much
    s = _session(_wrist_example(90.0))
    s.program("Main").add("cal_tcp", poses=4, tilt=20.0)
    r = s.simulate("Main")
    assert [i.code for i in r.expansion.typed_issues if i.severity == "error"] == ["CABLE_ALLOWANCE"] * 2
    first = r.expansion.typed_issues[0]                   # the step's own error: which joints, by how much
    assert first.step == 0 and "the joints before the step are outside the cable allowance" in first.message
    assert "the start (axis 4 -90.0" in first.message and "(90.0 deg allowed) by 0.0002 deg" in first.message
    assert first.limit == 90.0 and first.value == pytest.approx(90.00021, abs=1e-5)
    assert r.errors[1].startswith("1 posted samples turn the wrist beyond the cable allowance")   # and the gate's
    assert sum(x.kind == "pause" for x in r.expansion.records) == 4          # the poses themselves are inside
    _refused_at_the_gate(s)
    # the station's wrist turn limit alike (the cable check of the expansion does not read it): a start outside it
    s = _session()
    s.station.link_planning = {"wrist_turn_limit": {"axis4_deg": 90.0}}
    s.program("Main").add("cal_frame", nominal="0,0,120; 200,0,120; 0,150,120")
    r = s.simulate("Main")
    assert len(r.errors) == 1 and "the joints before the step are outside" in r.errors[0] and "by 0.0002 deg" in \
        r.errors[0], r.errors
    _refused_at_the_gate(s)
    # from joints on the limit (-90 deg exactly) the same step posts, every sample inside the 90 deg
    s = _session(_wrist_example(90.0))
    p = s.program("Main")
    p.add("set_tool", tool="W7")
    p.add("cal_tcp", poses=4, tilt=20.0)
    r = s.simulate("Main", q0=np.radians([0.0, -90.0, 90.0, -90.0, -90.0, 0.0]))
    assert not r.errors, r.errors
    assert _turn_deg(r.expansion.joints()).max() <= 90.0 + 1e-7
    assert s.post("Main", "urscript", collisions=False, allow_no_collisions=True).count("movej(") >= 4


@needs_core
def test_a_posted_calibration_is_inside_a_table_with_narrow_dips_at_a_fine_sampling():
    # review of b51d45f, finding 3: dips 4 deg wide in an EXAMPLE table; a posted program was 49 deg over between
    # two 2 deg samples. Whatever is posted is inside at 0.02 deg; what is not posted is an error
    from lithocam.studio import cell_limits
    tab = [[-180.0, 270.0], [-62.0, 270.0], [-60.0, 1.0], [-58.0, 270.0], [-2.0, 270.0], [0.0, 1.0], [2.0, 270.0],
           [180.0, 270.0]]
    cable = {"wrist": {"by_axis5": tab, "date": FIXTURE_DATE}, "table": dict(FIXTURE_CABLE["table"])}
    rule = cell_limits.cable_settings(cable, has_table=False)["wrist_rule"]
    posted = 0
    for a5 in (-40.0, -90.0, 90.0, -70.0, 20.0):
        for kind, kw in (("cal_frame", dict(nominal="0,0,120; 200,0,120; 0,150,120")),
                         ("cal_tcp", dict(poses=4, tilt=20.0))):
            q0 = np.radians([0.0, -90.0, 90.0, -90.0, a5, 0.0])
            s = _session(cable)
            s.program("Main").add(kind, **kw)
            r = s.simulate("Main", q0=q0)
            if r.errors:
                assert "CABLE_ALLOWANCE" in [i.code for i in r.expansion.typed_issues], (a5, kind, r.errors)
                continue
            posted += 1
            q, rows = q0, [q0[None]]
            for x in r.expansion.records:
                if x.kind == "movej":
                    t = np.asarray(x.data["q"], float)
                    n = int(math.ceil(np.max(np.abs(t - q)) / math.radians(0.02))) + 2
                    rows.append(q + (t - q) * np.linspace(0, 1, n)[:, None])
                    q = t
            assert not rule.bad(np.vstack(rows)).any(), (a5, kind)
    assert posted >= 2


N3 = "0,0,120; 200,0,120; 0,150,120"


@needs_core
def test_calibration_inputs_out_of_range_are_typed_errors_and_nothing_is_posted():
    # re-verify of b74a7c7, finding A: standoff -50 posted 4 of 4 pin poses inside the stock with the tool axis up
    # (also on 895be92); poses=3 was raised to 4 without a word. Checked: poses, tilt, standoff, pin (cal_tcp);
    # standoff and the points (cal_frame); standoff, elevations, per_ring, sector, clearance, dwell (cal_scan)
    cases = [("cal_tcp", dict(poses=4, tilt=20.0, standoff=-50.0), "standoff"),
             ("cal_tcp", dict(standoff=0.0), "standoff"),
             ("cal_tcp", dict(tilt=0.0), "tilt"), ("cal_tcp", dict(tilt=90.0), "tilt"),
             ("cal_tcp", dict(tilt=-20.0), "tilt"), ("cal_tcp", dict(tilt=120.0), "tilt"),
             ("cal_tcp", dict(poses=3), "poses"), ("cal_tcp", dict(poses=0), "poses"),
             ("cal_tcp", dict(poses=-2), "poses"),
             ("cal_tcp", dict(pin="nan,0,0"), "pin"), ("cal_tcp", dict(pin="0,0,inf"), "pin"),
             ("cal_tcp", dict(pin="0,0,10; 5,5,10"), "pin"), ("cal_tcp", dict(pin="0,x,10"), "pin"),
             ("cal_frame", dict(nominal=N3, standoff=-30.0), "standoff"),
             ("cal_frame", dict(nominal=N3, standoff=0.0), "standoff"),
             ("cal_frame", dict(nominal="0,0,nan; 200,0,120; 0,150,120"), "nominal points"),
             ("cal_scan", dict(standoff=0.0), "standoff"), ("cal_scan", dict(standoff=-300.0), "standoff"),
             ("cal_scan", dict(elevations="95"), "elevations"), ("cal_scan", dict(elevations="20, -90"), "elevations"),
             ("cal_scan", dict(elevations=""), "elevations"), ("cal_scan", dict(elevations="20, x"), "elevations"),
             ("cal_scan", dict(per_ring=0), "per_ring"), ("cal_scan", dict(per_ring=-3), "per_ring"),
             ("cal_scan", dict(sector=0.0), "sector"), ("cal_scan", dict(sector=400.0), "sector"),
             ("cal_scan", dict(clearance=-1.0), "clearance"), ("cal_scan", dict(dwell=-5.0), "dwell"),
             ("cal_scan", dict(sensor="0,0,nan,0,0,0"), "sensor frame")]
    for kind, kw, key in cases:
        s = _session()
        s.program("Main").add(kind, **kw)
        r = s.simulate("Main")
        assert _codes(r) == ["CAL_INPUT"] and len(r.errors) == 1, (kind, kw, r.errors)
        assert r.errors[0].startswith("step 1: " + key) and r.errors[0].endswith("not posted"), (kind, kw, r.errors)
        assert not any(x.kind in ("movej", "pause", "dwell") for x in r.expansion.records), (kind, kw)
        _refused_at_the_gate(s)
    # values the API's own check of a step does not let through reach the step from a station file: the same error
    for kw, key in ((dict(standoff=float("nan")), "standoff"), (dict(standoff=float("inf")), "standoff"),
                    (dict(tilt=float("nan")), "tilt"), (dict(poses=True), "poses"), (dict(poses=4.5), "poses"),
                    (dict(standoff="x"), "standoff")):
        s = _session()
        s.program("Main")
        s._prog("Main").steps.append(program.Step("cal_tcp", dict(kw)))
        r = s.simulate("Main")
        assert _codes(r) == ["CAL_INPUT"] and r.errors[0].startswith("step 1: " + key), (kw, r.errors)
        assert not any(x.kind in ("movej", "pause") for x in r.expansion.records)
    # the scan of the API alike
    s = _session()
    for kw in (dict(standoff=-5.0), dict(standoff=0.0), dict(per_ring=0), dict(elevations=(95.0,)), dict(elevations=()),
               dict(sector=0.0), dict(clearance=-1.0), dict(standoff=float("nan")), dict(per_ring=True),
               dict(sensor=np.full((4, 4), np.nan)), dict(sensor=np.eye(3))):
        with pytest.raises(api.ApiError):
            s.scan_poses(**kw)
    # the smallest inputs that are in range still post, and every stop is above the stock, the tool axis down
    for kind, kw in (("cal_tcp", dict(poses=4, tilt=20.0, standoff=10.0)),
                     ("cal_frame", dict(nominal=N3, standoff=10.0))):
        s = _session()
        s.program("Main").add(kind, **kw)
        r = s.simulate("Main")
        assert not r.errors, r.errors
        Wi = np.linalg.inv(s.station.work_frame())
        T = [Wi @ s.robot.tcp(np.asarray(x.data["q"], float)) for x in r.expansion.records if x.kind == "movej"]
        assert len(T) >= 3 and all(t[2, 3] * 1000 > 120.0 + 1.0 and t[2, 2] < 0 for t in T)


@needs_core
def test_calibration_with_the_table_turned_is_refused_and_posts_at_table_zero():
    # re-verify of b74a7c7, finding B: after `setup yaw=90` the steps posted the points of table angle 0 with no
    # message (also on 895be92). Decision: refuse. The pin, the probe points and the scan views are given in the
    # station's work frame, which is the frame with the table at 0 deg; Session.calibrate_work_frame sets that frame
    def run(yaw, kind, kw):
        s = _session()
        s.set_turntable()
        p = s.program("Main")
        if yaw is not None:
            p.add("setup", yaw=yaw)
        p.add(kind, **kw)
        return s, s.simulate("Main")

    for kind, kw in (("cal_frame", dict(nominal=N3)), ("cal_tcp", dict(poses=4, tilt=20.0)),
                     ("cal_scan", dict(standoff=300.0, elevations="25, 55", per_ring=6, dwell=0.5))):
        _, r0 = run(None, kind, kw)
        _, r1 = run(0.0, kind, kw)
        assert not r0.errors and not r1.errors, (kind, r0.errors, r1.errors)
        q0 = [x.data["q"] for x in r0.expansion.records if x.kind == "movej"]
        q1 = [x.data["q"] for x in r1.expansion.records if x.kind == "movej"]
        assert len(q0) >= 3 and np.allclose(q0, q1)                # at table 0: the same targets
        for yaw in (90.0, -30.0, 0.5):
            s9, r9 = run(yaw, kind, kw)
            assert _codes(r9, step=1) == ["TABLE_ANGLE"] and len(r9.errors) == 1, (kind, yaw, r9.errors)
            assert "step 2: the table is at {:g} deg".format(yaw) in r9.errors[0] and "setup step with yaw 0" in \
                r9.errors[0] and r9.errors[0].endswith("not posted")
            assert not any(x.kind in ("movej", "pause", "dwell") for x in r9.expansion.records), (kind, yaw)
            _refused_at_the_gate(s9)
    # turned and turned back: the step posts
    s = _session()
    s.set_turntable()
    p = s.program("Main")
    p.add("setup", yaw=90.0)
    p.add("setup", yaw=0.0)
    p.add("cal_frame", nominal=N3)
    r = s.simulate("Main")
    assert not r.errors and sum(x.kind == "pause" and "Probe point" in x.data.get("text", "")
                                for x in r.expansion.records) == 3, r.errors
    # a measured fit posts no motion: it is not refused for the table
    s = _session()
    s.set_turntable()
    p = s.program("Main")
    p.add("setup", yaw=90.0)
    p.add("cal_frame", nominal=N3, probed="-750,0,120; -950,0,120; -750,-150,120")
    r = s.simulate("Main")
    assert not r.errors and any("work frame (pairs, 3 points)" in m for m in r.messages), r.errors


class _SceneBackend:
    """Records what a step selects in the collision scene."""
    checks_collision = True

    def __init__(self):
        self.calls = []

    def set_tool_mode(self, mode):
        self.calls.append(("mode", mode))

    def place_part(self, work, yaw):
        self.calls.append(("part", round(float(yaw), 6)))


@needs_core
def test_calibration_selects_the_tool_mode_of_the_tool_in_force():
    from types import SimpleNamespace
    from lithocam.studio import calib_ops
    from lithocam.studio.core import lc
    tools = {"W1": SimpleNamespace(kind=lc.ToolKind.DiamondWire), "B8": SimpleNamespace(kind="a spindle tool")}
    prog = lambda *ids: [program.Program("P", [program.Step("raster", {"tool": t}) for t in ids])]  # noqa: E731
    work = np.eye(4)
    for mounted, progs, mode, text in (("W1", prog("B8"), "wire", "the bow saw (wire tool W1)"),
                                       ("B8", prog("W1"), "spindle", "the spindle (tool B8)"),
                                       (None, prog("W1", "B8"), "wire", "the bow saw (wire tool W1)"),
                                       (None, prog("B8", "W1"), "spindle", "the spindle (tool B8)"),
                                       (None, prog("zz"), "spindle", "the spindle (no tool named by the program)"),
                                       (None, [], "spindle", "the spindle (no tool named by the program)")):
        be = _SceneBackend()
        assert calib_ops.collision_scene(tools, mounted, progs, be, work, 0.25) == text
        assert be.calls == [("mode", mode), ("part", 0.25)], (mounted, be.calls)
    assert calib_ops.collision_scene(tools, "W1", [], None, work, 0.0) == ""


@needs_core
def test_calibration_with_the_real_collision_backend_posts_and_refuses_a_colliding_pose():
    # re-verify of b74a7c7, finding C: no tool mode was selected before the calibration, the spindle and the bow
    # saw plate were both in the scene and overlap, so every pose was POSE_COLLISION with Tesseract
    pytest.importorskip("tesseract_robotics")

    def cell(tool, **kw):
        s = api.Session("ur10e", material="granite",
                        tool_library=str(ROOT / "examples" / "data" / "temple_relief_tools.csv"))
        s.set_work_frame([0.7, 0.0, 0.0])
        s.set_stock(0, 200, 0, 150, 0, 40)
        example_cable(s)
        p = s.program("Main")
        if tool:
            p.add("set_tool", tool=tool)
        p.add("cal_tcp", **kw)
        return s, s.simulate("Main", collisions=True)

    for tool, scene in (("B8", "the spindle (tool B8)"), (None, "the spindle (no tool named by the program)")):
        s, r = cell(tool, poses=4, tilt=20.0, standoff=150.0, pin="100,75,400")
        assert not r.errors and r.expansion.unreachable == 0, r.errors
        assert sum(x.kind == "pause" and "TCP pose" in x.data.get("text", "") for x in r.expansion.records) == 4
        assert any("collision scene of the calibration: " + scene in m for m in r.messages)
        if tool is not None:
            text = s.post("Main", "urscript", result=r)       # through the gate, with the collision checks of the plan
            assert text.count("movej(") >= 4 and "collision check: Tesseract" in text
        else:
            # tool-upright round 9 (cb667c2): a spindle-equipped station without a tool record refuses at the gate
            with pytest.raises(api.ApiError, match="no tool record with a TCP before this motion"):
                s.post("Main", "urscript", result=r)
    # a pin under the floor: the spindle is in the floor at every pin pose. Refused by name, nothing posted
    s, r = cell("B8", poses=4, tilt=20.0, standoff=10.0, pin="100,75,-150")
    codes = [i.code for i in r.expansion.typed_issues if i.severity == "error"]
    assert codes == ["POSE_COLLISION"] * 4 + ["CAL_TOO_FEW"], r.errors
    assert not any(x.kind == "pause" and "TCP pose" in x.data.get("text", "") for x in r.expansion.records)
    with pytest.raises(api.ApiError):
        s.post("Main", "urscript", result=r)
    # the probe points and the scan of the API with the real backend
    s = api.Session("ur10e")
    s.set_work_frame([0.7, 0.0, 0.0])
    s.set_stock(0, 200, 0, 150, 0, 40)
    example_cable(s)
    s.program("Main").add("cal_frame", nominal="0,0,300; 200,0,300; 0,150,300")
    r = s.simulate("Main", collisions=True)
    assert not r.errors and sum(x.kind == "pause" for x in r.expansion.records) == 3, r.errors
    d = s.scan_poses(standoff=300.0, elevations=(25, 55), per_ring=6, collisions=True)
    assert d["reached"] >= 4, d


@needs_core
def test_calibrate_work_frame_from_pendant_points_sets_the_frame():
    s = _session()
    corners = np.array([[x, y, z] for x in (0, 200) for y in (0, 150) for z in (0, 120)], float)
    W = np.eye(4)
    a = math.radians(7.0)
    W[:3, :3] = [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
    W[:3, 3] = [812.0, -35.0, 12.0]
    studio_pts = corners @ W[:3, :3].T + W[:3, 3]
    pendant = studio_pts * np.array([-1.0, -1.0, 1.0])            # the UR10e controller base: z turned 180 deg
    d = s.calibrate_work_frame(corners, pendant)
    assert d["rmse"] < 1e-9 and d["applied"]
    assert np.allclose(s.station.work_xyz, W[:3, 3] / 1000) and s.station.work_rpy[2] == pytest.approx(7.0)
    # the step logs the same fit and posts a comment
    s.program("Main").add("cal_frame", nominal="; ".join(",".join(str(v) for v in c) for c in corners),
                          probed="; ".join(",".join(str(v) for v in c) for c in pendant))
    r = s.simulate("Main")
    assert any("work frame (pairs, 8 points): x 0.8120, y -0.0350, z 0.0120 m" in m for m in r.messages)
    # without probed points it posts one probe move and stop per point
    s.program("Probe").add("cal_frame", nominal="0,0,120; 200,0,120; 0,150,120")
    r = s.simulate("Probe")
    assert sum(x.kind == "pause" for x in r.expansion.records) == 3, r.messages


def test_api_scan_poses():
    s = _session()
    d = s.scan_poses(per_ring=4, elevations=(30,))
    assert d["viewpoints"] == 4 and d["reached"] >= 2 and len(d["views"]) == 4


@needs_core
def test_scan_poses_with_collisions_keep_the_station_body_clearance():
    """At 350 mm standoff a 400 mm spindle-table and spindle-stock clearance refuses views that are free without it,
    as the planner's cell refuses them (stock_guard.apply_clearance). Before 2026-12-05 the scan's cell had no
    clearance: every view read reached (a false clear)."""
    pytest.importorskip("tesseract_robotics")
    s = api.Session("ur10e")
    s.set_work_frame([0.7, 0.0, 0.0])
    s.set_stock(0, 200, 0, 150, 0, 40)
    example_cable(s)
    kw = dict(standoff=350.0, elevations=(25, 55), per_ring=4, collisions=True)
    d0 = s.scan_poses(**kw)
    s.set_body_clearance({"spindle": {"stock": 400.0, "table": 400.0}})
    d1 = s.scan_poses(**kw)
    assert d0["reached"] >= 4 and d0["collision"] == 0, d0
    assert d1["collision"] > 0 and d1["reached"] < d0["reached"], (d0, d1)


# ---------------------------------------------------------------- calibrated session, sheet time
def test_session_plans_on_the_calibrated_arm():
    s = _session()
    T =s.robot.tcp(np.radians([10, -80, 100, -110, -90, 0]))
    s.set_calibration(CONF)
    q, ok = s.robot.solve_pose(T, np.radians([10, -80, 100, -110, -90, 0]))
    assert ok
    cal = urcal.read_calibration(CONF)
    base = np.diag([-1.0, -1.0, 1.0, 1.0])
    assert np.allclose(cal.fk(q)[:3, 3], (base @ T)[:3, 3], atol=1e-6)    # calibrated controller reaches T
    s.set_calibration(None)
    assert np.allclose(s.robot.tcp(np.radians([10, -80, 100, -110, -90, 0])), T)
    with pytest.raises(api.ApiError):
        api.Session("kr120").set_calibration(CONF)


@needs_core
def test_sheet_joint_move_time_is_the_movej_trapezoid():
    recs = [post.Rec("start"), post.Rec("movej", {"q": [0, 0, 0, 0, 0, 0]}),
            post.Rec("movej", {"q": [1.0, 0, 0, 0, 0, 0]}), post.Rec("speed", {"joint": 0.2}),
            post.Rec("movej", {"q": [1.0, 0.5, 0, 0, 0, 0]}), post.Rec("movej", {"q": [0, 0.5, 0, 0, 0, 0], "vj": 0.8})]
    n, t = sheet.joint_move_seconds(recs, 1.0, 1.0)
    want = timelaw.trapezoid_time(1.0, 0.5, 1.0) + timelaw.trapezoid_time(0.5, 0.2, 1.0) + \
        timelaw.trapezoid_time(1.0, 0.8, 1.0)
    assert n == 3 and t == pytest.approx(want)
    s = _session()
    p = s.program("Main")
    p.add("movej", joints=[0, -90, 90, -90, -90, 0])
    p.add("movej", joints=[30, -80, 100, -110, -90, 0])
    assert "Joint moves (movej): 1 moves" in s.setup_sheet("Main")


@pytest.mark.skipif(os.environ.get("LITHOCAM_URSIM") != "1", reason="set LITHOCAM_URSIM=1 with URSim running")
def test_ursim_forward_kinematics_matches():
    from lithocam import ursim
    res = ursim.kinematics_check(docker_host=os.environ.get("LITHOCAM_DOCKER_HOST", ""), n=6)
    assert res["urcal"]["max_mm"] < 0.01 and res["studio"]["max_mm"] < 0.01
