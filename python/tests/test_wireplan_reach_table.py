# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Roll and slide of the wire (lithocam.wireplan.reach) and the table angle (lithocam.wireplan.table): a ruling
reachable only with slide, the slide interval from the usable wire, the continuous choice, the table angle chosen by
reach from comfort poses, and the refusal of a table move inside a cut. A toy cell stands in for the robot (IK only
inside a sphere); the last test uses a real cell when tesseract-robotics is installed."""
import math

import pytest

np = pytest.importorskip("numpy")

from lithocam.wireplan.groups import Group, GroupRuling  # noqa: E402
from lithocam.wireplan.reach import (Bow, ReachRules, cut_extent, group_reach, pose, slide_interval,  # noqa: E402
                                     slide_samples)
from lithocam.wireplan.table import (ComfortPose, TableAxis, check_table_constant, choose_table_angle,  # noqa: E402
                                     program_samples, table_work)


def _rotvec(R):
    a = math.acos(min(1.0, max(-1.0, (np.trace(R) - 1) / 2)))
    if a < 1e-9:
        return np.zeros(3)
    return a / (2 * math.sin(a)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def toy_ik(radius):
    """IK of a toy robot: one solution (position and rotation vector of tool0) when tool0 lies within `radius` of
    the base origin, none otherwise."""
    def ik(T, seed=None):
        if np.linalg.norm(T[:3, 3]) > radius:
            return []
        return [np.r_[T[:3, 3], _rotvec(T[:3, :3])]]
    return ik


BOW = Bow(span=(-0.3, 0.3), depth=0.25, end_margins=(0.02, 0.02), wire_radius=0.0035)
RR = ReachRules(rolls_deg=[-20.0, 0.0, 20.0], slide_step=0.05, max_roll_step_deg=20.0, max_slide_step=0.05,
                max_joint_step=0.5)


def test_slide_interval_is_the_usable_wire_minus_cut_and_margins():
    iv = slide_interval(BOW, -0.1, 0.1)
    assert iv == pytest.approx((-0.3 + 0.02 + 0.1, 0.3 - 0.02 - 0.1))
    assert slide_interval(BOW, -0.29, 0.29) is None               # 0.58 m of stone on 0.56 m of usable wire
    s = slide_samples(iv, 0.05)
    assert np.any(np.abs(s) < 1e-12) and s.min() >= iv[0] - 1e-12 and s.max() <= iv[1] + 1e-12
    # the stock box widens the cut: a 200 mm ruling in a 400 mm block
    c0, c1 = cut_extent([-100, 0, 0], [100, 0, 0], (np.array([-150.0, -50, -50]), np.array([250.0, 50, 50])))
    assert (c0, c1) == pytest.approx((-150.0, 250.0))


def test_slide_keeps_the_wire_line_and_moves_the_bow_along_it():
    p0, p1, n = np.array([0.9, 0, 0]), np.array([1.1, 0, 0]), np.array([0, 0, 1.0])
    T0, T1 = pose(p0, p1, n, 10.0, 0.0, BOW), pose(p0, p1, n, 10.0, 0.12, BOW)
    assert np.allclose(T0[:3, :3], T1[:3, :3])
    assert np.allclose(T0[:3, 3] - T1[:3, 3], 0.12 * T0[:3, 0])     # moved along the wire (tool x) only
    w0 = T0[:3, 3] + T0[:3, 2] * BOW.depth                          # the wire's point at tool x = 0
    w1 = T1[:3, 3] + T1[:3, 2] * BOW.depth
    d = T0[:3, 0]
    assert np.linalg.norm(np.cross(w1 - w0, d)) < 1e-12              # still on the same line


def test_a_ruling_reachable_only_with_slide():
    """Rulings 900..1100 mm along x, 250 mm under the bow: at slide 0 tool0 sits 1.03 m from the base, outside the
    0.95 m toy reach; sliding the bow 0.1 m towards the base along the wire brings it inside."""
    R = np.array([[[900.0, y, 0], [1100.0, y, 0]] for y in (-20.0, 0.0, 20.0)])
    N = np.tile([0, 0, 1.0], (3, 1))
    res = group_reach(R, N, toy_ik(0.95), None, np.eye(4), 1e-3, BOW, RR)
    c = res.counts()
    assert c == {"rulings": 3, "with_slide": 3, "without_slide": 0, "chosen": 3, "breaks": 0}
    assert res.without.counts()["chosen"] == 0
    for r in res.rulings:
        assert r.choice["slide"] > 0.05 and r.slide_interval[0] <= r.choice["slide"] <= r.slide_interval[1]
        assert np.linalg.norm(r.choice["pose"][:3, 3]) <= 0.95
    # with a reach of 1.2 m both work, and the bow stays centred (slide 0) when nothing asks for more
    res2 = group_reach(R, N, toy_ik(1.2), None, np.eye(4), 1e-3, BOW, RR)
    assert res2.counts()["without_slide"] == 3
    assert all(abs(r.choice["slide"]) < 1e-12 for r in res2.rulings)


def test_collision_function_removes_states_and_breaks_are_reported():
    R = np.array([[[400.0, y, 0], [600.0, y, 0]] for y in (-300.0, 0.0, 300.0, 600.0)])
    N = np.tile([0, 0, 1.0], (4, 1))

    def coll(q):                                   # every roll of the third ruling collides (tool0 y near 0.3 m)
        return abs(q[1] - 0.3) < 0.12
    res = group_reach(R, N, toy_ik(1.2), coll, np.eye(4), 1e-3, BOW, RR)
    assert res.missing == [2] and res.rulings[2].choice is None
    assert res.breaks == [3]
    lazy = ReachRules(**{**RR.__dict__, "lazy_collision": True})
    res2 = group_reach(R, N, toy_ik(1.2), coll, np.eye(4), 1e-3, BOW, lazy)
    assert res2.rulings[2].choice is None


def _group_along(direction, normal, centre=(0.0, 0.0, 100.0), n=5):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    s = np.cross(normal, d)
    c = np.asarray(centre, float)
    rs = [GroupRuling(c + s * t - d * 50, c + s * t + d * 50, np.asarray(normal, float), 0, "face")
          for t in np.linspace(-40, 40, n)]
    return Group(0, [0], False, rs)


def test_table_angle_from_comfort_poses_and_reach():
    """A face with vertical rulings facing +x, on a table about z. The robot base lies at -x of the part (work puts
    the part 0.8 m in front of it); the toy reach is a 0.9 m sphere. The comfort pose wants the face to face the robot
    (-x of the base frame): the face must turn 180 degrees, where it is also the only angle with reach."""
    g = _group_along([0, 0, 1], [1.0, 0, 0], centre=(60.0, 0.0, 100.0))
    work = np.eye(4)
    work[:3, 3] = [0.8, 0.0, 0.0]
    axis = TableAxis((0, 0, 0), (0, 0, 1))
    poses = [ComfortPose("vertical wire, face to the robot", (0, 0, 1), (-1, 0, 0))]

    def reach_fn(W):
        return group_reach(g.R, g.N, toy_ik(0.9), None, W, 1e-3, BOW, RR)
    ch = choose_table_angle(g, poses, axis, work, 1e-3, list(range(-180, 180, 30)), 30.0, reach_fn, wrist=(3, 4, 5))
    assert ch.refusal is None
    assert ch.angle_deg in (-180.0, 180.0) and ch.pose == poses[0].name
    assert ch.misalignment_deg == pytest.approx(0.0, abs=1e-6)
    assert {e["angle_deg"] for e in ch.evaluated} == {-180.0, -150.0, 150.0}
    W = table_work(work, axis, 1e-3, ch.angle_deg)
    n = W[:3, :3] @ g.mean_normal()
    assert n @ np.array([-1.0, 0, 0]) == pytest.approx(1.0)
    # no comfort pose: lithocam has none of its own
    none = choose_table_angle(g, [], axis, work, 1e-3, [0.0], 0.0, reach_fn, wrist=(3, 4, 5))
    assert none.refusal is not None and none.refusal.code == "no_comfort_pose"


def test_ties_go_to_the_least_wrist_travel():
    g = _group_along([0, 0, 1], [1.0, 0, 0])
    work = np.eye(4)
    axis = TableAxis((0, 0, 0), (0, 0, 1))
    poses = [ComfortPose("a", (0, 0, 1), (1, 0, 0))]

    class Fake:
        def __init__(self, travel):
            self.travel = np.array(travel, float)

        def counts(self):
            return {"chosen": 5, "with_slide": 5, "without_slide": 5}
    travel = {0.0: [0, 0, 0, 1.0, 1.0, 1.0], 30.0: [5, 5, 5, 0.1, 0.1, 0.1], -30.0: [0, 0, 0, 2.0, 2.0, 2.0]}

    def reach_fn(W):
        a = round(math.degrees(math.atan2(W[1, 0], W[0, 0])))
        return Fake(travel[float(a)])
    ch = choose_table_angle(g, poses, axis, work, 1e-3, [-30.0, 0.0, 30.0], 30.0, reach_fn, wrist=(3, 4, 5))
    assert ch.angle_deg == 30.0                     # equal reach; least travel of joints 3, 4, 5


def test_a_table_move_inside_a_cut_is_refused():
    ok = program_samples([2, 0, 1], {2: 90.0, 0: -30.0, 1: 0.0}, {2: 4, 0: 3, 1: 2})
    assert check_table_constant(ok, 1e-6) is None                     # the table turns only between cuts
    bad = [(None, 0.0), (5, 0.0), (5, 0.0), (5, 10.0), (5, 10.0), (None, 10.0)]
    ref = check_table_constant(bad, 1e-6)
    assert ref is not None and ref.code == "table_move_in_cut"
    assert ref.detail == {"cut": 5, "sample": 3, "from_deg": 0.0, "to_deg": 10.0}
    dicts = [{"cut": 1, "table_deg": 0.0}, {"cut": 1, "table_deg": 0.0005}]
    assert check_table_constant(dicts, 1e-3) is None
    assert check_table_constant(dicts, 1e-4).code == "table_move_in_cut"


def test_real_cell_slide_never_reaches_less():
    robot = pytest.importorskip("lithocam.robot", reason="tesseract-robotics not installed", exc_type=ImportError)
    cell = robot.Cell("ur10e")
    work = np.eye(4)
    work[:3, 3] = [0.75, 0.0, -0.2]
    R = np.array([[[-150.0, y, 300.0], [150.0, y, 300.0]] for y in (-200.0, 0.0, 200.0)])
    N = np.tile([0, 0, 1.0], (3, 1))
    bow = Bow(span=(-0.22, 0.22), depth=0.25, end_margins=(0.01, 0.01), wire_radius=0.0035)
    rr = ReachRules(rolls_deg=[-30.0, 0.0, 30.0], slide_step=0.03, max_roll_step_deg=30.0, max_slide_step=0.03,
                    max_joint_step=1.0)
    res = group_reach(R, N, lambda T, s: cell.ik(T, s), None, work, 1e-3, bow, rr)
    c = res.counts()
    assert c["with_slide"] >= c["without_slide"]
    assert res.without.counts()["chosen"] <= c["chosen"]


def test_a_closed_loop_has_no_mean_normal_and_the_wire_direction_decides():
    from lithocam.wireplan.groups import GroupRules, adjacency_from_json, group_faces
    from lithocam.wireplan.table import misalignment_deg
    from wireplan_shapes import prism
    rep, adj = prism(4, radius=100.0, height=400.0)
    loop = [g for g in group_faces(rep, adjacency_from_json(adj), GroupRules(1.0, 0.05, 0.0)).groups if g.closed][0]
    assert np.allclose(loop.mean_normal(), 0.0)
    axis = TableAxis((0, 0, 0), (0, 0, 1))
    pose = ComfortPose("vertical wire", (0, 0, 1), (-1, 0, 0))
    assert misalignment_deg(loop, pose, np.eye(4), axis, 1e-3, 0.0) == pytest.approx(0.0, abs=1e-6)
