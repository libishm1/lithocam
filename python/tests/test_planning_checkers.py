# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.planning.checkers: the point, segment and distance protocols, their adapters around the existing checks
(backend chain, stone guard, O72 referee), the Composite that returns the first failure typed, and the backend the
link tiers call (PLANNER_INTERFACE_PLAN phase 1, 2026-12-02)."""
import math

import pytest

np = pytest.importorskip("numpy")
from lithocam.planning import checkers as C  # noqa: E402


class Box:
    """A synthetic obstacle in joint space: |q - c| < h on every axis is a contact; distance = the box gap."""

    def __init__(self, c, h, name="box"):
        self.c, self.h, self.name = np.asarray(c, float), np.asarray(h, float), name

    def gap(self, q):
        d = np.abs(np.asarray(q, float) - self.c) - self.h
        out = np.maximum(d, 0.0)
        return float(np.linalg.norm(out)) if np.any(d > 0) else float(np.max(d))

    def check(self, q, e=None):
        g = self.gap(q)
        if g < 0:
            return C.Verdict(False, C.KIND_COLLISION, ("arm", self.name), -g, g, 0.0, "box")
        return C.Verdict(True, distance=g)

    def distance(self, q, e=None):
        return self.gap(q)


def test_protocols_and_verdict_contact_row():
    b = Box([0, 0], [0.5, 0.5])
    assert isinstance(b, C.PointChecker) and isinstance(b, C.DistanceQuery)
    assert isinstance(C.SampledSegment(b, 0.1), C.SegmentChecker)
    v = b.check([0.1, 0.0])
    assert not v and v.kind == C.KIND_COLLISION and v.pair == ("arm", "box") and math.isclose(v.depth, 0.4)
    row = v.contact()
    assert row["a"] == "arm" and row["b"] == "box" and math.isclose(row["depth_mm"], 0.4)
    assert b.check([2.0, 0.0]).contact() is None
    v2 = C.verdict_of_contact({"a": "x", "b": "y", "depth_mm": float("nan"), "gap_mm": 1.0}, "k")
    assert v2.pair == ("x", "y") and v2.depth is None and v2.distance == 1.0


def test_composite_returns_the_first_failure_typed():
    a, b = Box([0, 0], [0.5, 0.5], "a"), Box([0.2, 0], [0.5, 0.5], "b")
    comp = C.Composite(a, b)
    assert comp.check([0.1, 0]).pair == ("arm", "a")                  # both fail: the first in order
    assert C.Composite(b, a).check([0.1, 0]).pair == ("arm", "b")
    assert comp.check([0.65, 0]).pair == ("arm", "b")                 # only the second fails
    assert comp.check([3, 0]).ok
    assert math.isclose(comp.distance([3, 0]), 2.3)                   # the least member distance (b's)


def test_sampled_segment_finds_a_contact_between_its_ends():
    b = Box([0, 0], [0.1, 0.1])
    seg = C.SampledSegment(b, math.radians(2))
    assert not seg.check([-1, 0], [1, 0]).ok                          # both ends clear, the middle is not
    assert seg.check([-1, 1], [1, 1]).ok
    with pytest.raises(ValueError):
        C.SampledSegment(b, 0.0)


def test_checker_backend_applies_the_safe_distance_and_names_the_pair():
    from lithocam import linkplan
    b = Box([0, 0], [0.5, 0.5])
    be = C.CheckerBackend(b, safe_mm=0.3)
    assert be.checks_collision and be.table_axis
    assert be.in_collision([0.6, 0.0])                                # 0.1 gap, under the 0.3 safe distance
    assert be.last.kind == C.KIND_SAFE_DISTANCE and math.isclose(be.last.depth, 0.2)
    assert not be.in_collision([1.0, 0.0])
    assert be.in_collision_swept([-1, 0], [1, 0])
    c = linkplan.contact_detail(be, np.array([0.1, 0.0]))             # contact_detail reads the verdict
    assert c["a"] == "arm" and c["b"] == "box" and math.isclose(c["depth_mm"], 0.4)
    assert linkplan.contact_detail(be, np.array([2.0, 0.0])) is None


def test_backend_checker_wraps_a_planner_backend():
    class _Be:
        checks_collision, table_axis = True, True

        def __init__(self):
            self.calls = []

        def in_collision(self, q, e=None):
            self.calls.append(("p", e))
            return float(q[0]) > 0

        def in_collision_swept(self, qa, qb, ea=None, eb=None):
            self.calls.append(("s", ea, eb))
            return float(qa[0]) * float(qb[0]) < 0
    be = _Be()
    chk = C.BackendChecker(be)
    assert chk.check([-1.0, 0], None, 0.5).ok and be.calls[-1] == ("p", 0.5)
    v = chk.check([1.0, 0], None, 0.5)
    assert not v.ok and v.kind == C.KIND_COLLISION and v.pair is None and v.source == "_Be"
    v = chk.check([-1.0, 0], [1.0, 0], 0.0, 0.1)
    assert not v.ok and be.calls[-1] == ("s", 0.0, 0.1)


def test_stone_guard_checker_reads_the_guard_layer_alone():
    class _Guard:                      # duck-typed StockGuard (as test_link_typed's _Stone)
        table_axis = False
        stack = [("spindle", "spindle", 50.0, 100.0, 300.0)]
        cut_clearance = 2.0
        arm = object()

        def __init__(self):
            self.inner_called = False
            self.robot = type("R", (), {"tcp_many": staticmethod(lambda Q: np.tile(np.eye(4), (len(Q), 1, 1)))})()

        def _angle_now(self):
            return 0.0

        def hits(self, Q, E):
            return np.array([float(np.asarray(Q)[0][0]) > 0])

        def joint_moves_hit(self, QA, QB, EA, EB):
            return np.array([float(QA[0][0]) * float(QB[0][0]) < 0])

        def _arm_swept(self, qa, qb, ea, eb):
            return False

        def _part_poses_many(self, T, E):
            return np.zeros((len(T), 3)), np.tile([0.0, 0.0, 1.0], (len(T), 1))

        def gaps_at(self, tips, axes):
            return np.array([3.0]), np.array([8.0]), np.array([0])

        def arm_gaps(self, Q, E):
            if float(np.asarray(Q)[0][0]) > 0:
                return np.array([-8.1]), np.array([1.9]), ["link_4"]
            return np.array([5.0]), np.array([15.0]), ["link_4"]
    g = _Guard()
    chk = C.StoneGuardChecker(g)
    assert chk.check(np.array([-1.0, 0.0])).ok
    v = chk.check(np.array([1.0, 0.0]))
    assert not v.ok and v.kind == C.KIND_STONE and v.pair == ("link_4", "stone") and math.isclose(v.depth, 8.1)
    assert math.isclose(v.clearance, 10.0)
    assert not chk.check(np.array([-1.0, 0.0]), np.array([1.0, 0.0])).ok
    assert chk.check(np.array([-1.0, 0.0]), np.array([-0.5, 0.0])).ok
    assert math.isclose(chk.distance(np.array([-1.0, 0.0])), 8.0)


def test_referee_checker_types_the_body_under_its_clearance():
    gaps = {"spindle": 12.0, "holder": 3.0}

    def fake_min_distance(manager, bodies, boxes, stone_pose_mm, **kw):
        return {nm: gaps[nm] for nm, _, _ in bodies}
    bodies = lambda q, e: [("spindle", None, np.eye(4)), ("holder", None, np.eye(4))]   # noqa: E731
    ref = C.RefereeChecker(bodies, [], np.eye(4), {"spindle": 10.0, "holder": 5.0}, manager=object(),
                           min_distance=fake_min_distance)
    v = ref.check(np.zeros(6))
    assert not v.ok and v.kind == C.KIND_REFEREE and v.pair == ("holder", "stone") and math.isclose(v.depth, 2.0)
    assert math.isclose(ref.distance(np.zeros(6)), 3.0)
    gaps["holder"] = 6.0
    assert ref.check(np.zeros(6)).ok
    with pytest.raises(KeyError):                         # no default clearance for a body the caller did not name
        C.RefereeChecker(bodies, [], np.eye(4), {"spindle": 10.0}, manager=object(),
                         min_distance=fake_min_distance).check(np.zeros(6))


def test_the_referee_script_loads():
    mod = C.load_referee()
    assert mod is not None and hasattr(mod, "min_distance") and hasattr(mod, "octree_boxes")


def test_cell_checker_names_the_pair():
    pytest.importorskip("tesseract_robotics", reason="tesseract-robotics not installed")
    from lithocam.robot import Cell
    from lithocam.studio import program
    W = program.transform([0.8, 0.0, 0.0], [0, 0, 0])
    cell = Cell("ur10e")
    cell.set_wire_tool(False)
    cell.add_box_obstacle("fin", (0.5, 0.04, 0.35), (0.8, 0.0, 0.175))
    robot = program.load_robot("ur10e")
    robot.tcp_offset = np.eye(4)
    qa, ok = program.solve_start(robot, program.down_pose(W, [-50, -300, 80]), program.HOME["ur10e"])
    assert ok
    inside, ok = program.solve_start(robot, program.down_pose(W, [-50, 0, 150]), qa)
    assert ok
    chk = C.CellChecker(cell)
    assert chk.check(qa).ok
    v = chk.check(inside)
    assert not v.ok and "fin" in v.pair and v.depth > 0
    assert not chk.check(qa, inside).ok
