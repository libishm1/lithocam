# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.linkplan: LinkStatus (the typed outcome, one to one with the refusal types), LinkRequest and
solve(request, checker) on synthetic checkers with known answers, and plan_link's outputs unchanged on a fixed case
(PLANNER_INTERFACE_PLAN phase 1, 2026-12-02)."""
import math

import pytest

np = pytest.importorskip("numpy")
from lithocam import linkplan  # noqa: E402
from lithocam.linkplan import LinkRequest, LinkStatus, solve  # noqa: E402
from lithocam.planning import checkers as C  # noqa: E402

PI = math.pi
LO, HI = np.array([-PI, -PI]), np.array([PI, PI])


class Wall:
    """Joint space with a wall |q0| < 0.2, |q1| < 1 (contact inside); its gap as the distance. The way round it
    lies inside the search's first (pad) box."""

    def __init__(self, half=(0.2, 1.0)):
        self.h = np.asarray(half, float)
        self.calls = 0

    def gap(self, q):
        d = np.abs(np.asarray(q, float)[:2]) - self.h
        return float(np.linalg.norm(np.maximum(d, 0.0))) if np.any(d > 0) else float(np.max(d))

    def check(self, q, e=None):
        self.calls += 1
        g = self.gap(q)
        if g < 0:
            return C.Verdict(False, C.KIND_COLLISION, ("arm", "wall"), -g, g, 0.0, "wall")
        return C.Verdict(True, distance=g)


class Free:
    def check(self, q, e=None):
        return C.OK


def _req(a, b, **kw):
    kw.setdefault("lower", LO)
    kw.setdefault("upper", HI)
    return LinkRequest(start=np.asarray(a, float), goal=np.asarray(b, float), **kw)


def test_status_maps_one_to_one_onto_the_refusal_types():
    pairs = {linkplan.FAIL_START: LinkStatus.INVALID_START, linkplan.FAIL_GOAL: LinkStatus.INVALID_GOAL,
             linkplan.FAIL_TIMEOUT: LinkStatus.TIMEOUT, linkplan.FAIL_ITERATIONS: LinkStatus.ITERS_LIMIT,
             linkplan.FAIL_OTHER: LinkStatus.OTHER}
    for f, s in pairs.items():
        assert LinkStatus.of(False, f) is s and s.value == f
        assert linkplan.LinkResult(False, 0, failure=f).status is s
    assert len(set(pairs.values())) == 5
    assert linkplan.LinkResult(True, 1).status is LinkStatus.EXACT_SOLUTION
    assert {s.name for s in LinkStatus} == {"EXACT_SOLUTION", "INVALID_START", "INVALID_GOAL", "TIMEOUT",
                                            "ITERS_LIMIT", "CANCELED", "OTHER"}
    assert LinkStatus.of(False, "canceled") is LinkStatus.CANCELED        # reserved for the phase 2 cancel token


def test_exact_solution_direct_and_around_a_wall():
    r = solve(_req([-1, 0], [1, 2.5]), Free())
    assert r.ok and r.status is LinkStatus.EXACT_SOLUTION and r.tier == 1 and r.engine == "joint"
    w = Wall()
    r = solve(_req([-1, 0], [1, 0]), w)
    assert r.ok and r.status is LinkStatus.EXACT_SOLUTION and r.tier == 3
    assert np.allclose(r.waypoints[0], [-1, 0]) and np.allclose(r.waypoints[-1], [1, 0])
    assert all(w.gap(q) >= 0 for q in r.samples)                       # every verified sample is outside the wall
    assert r.attempts[0]["tier"] == 1 and not r.attempts[0]["ok"]
    r2 = solve(_req([-1, 0], [1, 0]), Wall())
    assert np.array_equal(r.waypoints, r2.waypoints)                   # seeded: one plan per seed


def test_invalid_start_and_goal_carry_the_checker_pair():
    r = solve(_req([0, 0], [1, 0]), Wall())
    assert not r.ok and r.status is LinkStatus.INVALID_START
    assert r.contact["a"] == "arm" and r.contact["b"] == "wall" and math.isclose(r.contact["depth_mm"], 0.2)
    r = solve(_req([-1, 0], [0.1, 0.5]), Wall())
    assert not r.ok and r.status is LinkStatus.INVALID_GOAL and math.isclose(r.contact["depth_mm"], 0.1)
    r = solve(_req([-1, 0], [1, 0], lower=np.array([-PI, -PI]), upper=np.array([0.5, PI])), Free())
    assert r.status is LinkStatus.INVALID_GOAL and "limits" in r.reason        # the request's limits


def test_timeout_iteration_limit_and_other():
    r = solve(_req([-1, 0], [1, 0], timeout_s=0.0), Wall())
    assert r.status is LinkStatus.TIMEOUT and r.failure == linkplan.FAIL_TIMEOUT
    r = solve(_req([-1, 0], [1, 0]), Wall(), options=linkplan.LinkOptions(tiers=(1, 3), rrt_max_extends=2))
    assert r.status is LinkStatus.ITERS_LIMIT
    r = solve(_req([-1, 0], [1, 0]), Wall(), options=linkplan.LinkOptions(tiers=(1,)))
    assert r.status is LinkStatus.OTHER and r.contact is None
    # a wall across the whole box: the search runs out of nodes (an iteration limit too)
    r = solve(_req([-1, 0], [1, 0]), Wall((0.2, 10.0)),
              options=linkplan.LinkOptions(tiers=(1, 3), rrt_max_nodes=60, rrt_max_extends=100000))
    assert r.status is LinkStatus.ITERS_LIMIT


def test_safe_distance_active_axes_and_alternates():
    r = solve(_req([-0.25, 0], [1, 3], safe_distance_mm=0.1), Wall())
    assert r.status is LinkStatus.INVALID_START and r.contact["source"] == C.KIND_SAFE_DISTANCE
    assert math.isclose(r.contact["depth_mm"], 0.05) and math.isclose(r.contact["clearance_mm"], 0.1)
    assert solve(_req([-0.25, 0], [-0.25, 3]), Wall()).ok
    r = solve(_req([-1, 0], [1, 0], active=[True, False]), Wall())             # q1 may not move: no way round
    assert not r.ok and r.status in (LinkStatus.OTHER, LinkStatus.ITERS_LIMIT)
    r = solve(_req([-1, 0], [-1, 1], active=[True, False]), Free())
    assert r.status is LinkStatus.INVALID_GOAL                                   # the goal moves an inactive axis

    def alts(end, q, e):
        return [(np.array([0.1, 0.0]), "inside"), (np.array([1.0, 2.5]), "above")] if end == "goal" else []
    r = solve(_req([-1, 2.5], [0.0, 0.0], alternates=alts), Wall())
    assert r.ok and r.used["goal"][0] == "above" and [t["ok"] for t in r.tried] == [False, True]


def test_reverse_and_mid():
    w = Wall()
    f = solve(_req([-1, 0], [1, 0]), w)
    r = solve(_req([-1, 0], [1, 0], reverse=True), Wall())
    assert r.ok and r.checks["reversed"] and np.allclose(r.waypoints[0], [-1, 0])
    assert np.allclose(r.waypoints[-1], [1, 0]) and r.kinds[0] == "start"
    assert np.allclose(r.samples[0], [-1, 0]) and r.times[0] == 0.0 and np.all(np.diff(r.times) >= 0)
    assert f.ok
    rb = solve(_req([0.0, 0.0], [1, 0], reverse=True), Wall())
    assert rb.status is LinkStatus.INVALID_START                               # the names swap back
    m = solve(_req([-1, 0], [1, 0], mid=np.array([0.0, 2.5])), Wall())
    assert m.ok and m.tier == 1 and m.engine == "joint+joint" and len(m.waypoints) == 3
    assert np.allclose(m.waypoints[1], [0.0, 2.5]) and m.checks["mid_at"] == 1
    bad = solve(_req([-1, 0], [1, 0], mid=np.array([0.0, 0.0])), Wall())
    assert bad.status is LinkStatus.INVALID_GOAL and bad.reason.startswith("start -> mid: ")


def test_scales_other_than_one_are_refused_not_ignored():
    with pytest.raises(ValueError):
        solve(_req([-1, 0], [1, 0], scales=np.array([1.0, 2.0])), Free())
    assert solve(_req([-1, 0], [1, 0], scales=np.array([1.0, 1.0])), Free()).ok


def test_plan_link_builds_the_request_from_its_arguments():
    opt = linkplan.LinkOptions()
    q = LinkRequest.of_call([0, 0], [1, 1], opt)
    assert q.timeout_s is None and q.mid is None and not q.reverse and q.alternates is None
    q = LinkRequest.of_call([0, 0], [1, 1], linkplan.LinkOptions(tier3_budget="deadline", budget_s=2.5), print)
    assert q.timeout_s == 2.5 and q.alternates is print


def test_plan_link_outputs_unchanged_on_a_fixed_case():
    """The fin cell of test_link_typed, values recorded on dev/planner10 8214718 before the interface layer."""
    pytest.importorskip("tesseract_robotics", reason="tesseract-robotics not installed")
    from lithocam.robot import Cell
    from lithocam.studio import planner, program
    W = program.transform([0.8, 0.0, 0.0], [0, 0, 0])
    cell = Cell("ur10e")
    cell.set_wire_tool(False)
    cell.add_box_obstacle("fin", (0.5, 0.04, 0.35), (0.8, 0.0, 0.175))
    robot = program.load_robot("ur10e")
    robot.tcp_offset = np.eye(4)
    qa, _ = program.solve_start(robot, program.down_pose(W, [-50, -300, 80]), program.HOME["ur10e"])
    qb, _ = program.solve_start(robot, program.down_pose(W, [-50, 300, 80]), qa)
    scene = linkplan.LinkScene(work=W, floor_mm=-5.0, top_mm=350.0)
    be = planner.TesseractBackend(cell, wraps=False)
    r = linkplan.plan_link(robot, be, qa, qb, scene)
    assert (r.ok, r.tier, r.engine, r.kinds) == (True, 2, "pattern", ["start"] + ["movel"] * 5)
    # 249/259 on Windows and Linux since the 1e-9 guard in _line_samples (was 250 on Windows, 252 on Linux)
    assert (len(r.samples), r.checks["discrete_checks"], r.checks["swept_checks"]) == (249, 259, 56)
    assert math.isclose(r.motion_s, 5.295821705, abs_tol=1e-6) and r.status is LinkStatus.EXACT_SOLUTION
    r = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=(3,), seed=3))
    assert (r.ok, r.tier, r.engine, len(r.waypoints), len(r.samples)) == (True, 3, "rrtc", 4, 40)
    assert (r.checks["discrete_checks"], r.checks["swept_checks"]) == (269, 39)
    assert math.isclose(r.motion_s, 2.761581836, abs_tol=1e-6)
    r = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=(1,)))
    assert (r.ok, r.failure, r.checks["discrete_checks"], r.status) == (False, "other", 10, LinkStatus.OTHER)
