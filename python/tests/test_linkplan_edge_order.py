# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Edge check order (2026-11-21, planner3 item 3): the samples of an edge are checked far end, middle, then the
midpoints of the halves ("spread"), in place of from the start. Every sample is still checked until the first
failure, so an edge's answer, and therefore every plan, is the same; a blocked edge costs fewer checks."""
import math

import numpy as np
import pytest

from lithocam import linkplan


@pytest.mark.parametrize("n", list(range(0, 40)))
def test_the_spread_order_is_a_permutation_of_the_samples_after_the_start(n):
    o = linkplan._spread_order(n)
    assert sorted(o) == list(range(1, n))
    if n >= 2:
        assert o[0] == n - 1                                 # the far end first
    if n >= 3:
        assert o[1] == (n - 1) // 2                          # then the middle


class _Box:
    """A fake robot and backend in a 2-joint box world: a configuration collides inside any of the boxes; counts the
    discrete checks."""
    dof = 2
    lower = np.array([-4.0, -4.0])
    upper = np.array([4.0, 4.0])
    checks_collision = True

    def __init__(self, boxes):
        self.boxes = boxes
        self.n = 0

    def in_collision(self, q):
        self.n += 1
        return any(np.all(q >= lo) and np.all(q <= hi) for lo, hi in self.boxes)

    def in_collision_swept(self, qa, qb):
        self.n += 1
        return any(self.in_collision(qa + (qb - qa) * t) for t in np.linspace(0, 1, 9))

    def tcp_many(self, Q):
        T = np.repeat(np.eye(4)[None], len(Q), axis=0)
        T[:, 2, 3] = 1.0                                     # always above the floor
        return T


def _checker(be, order):
    scene = linkplan.LinkScene(work=np.eye(4), floor_mm=None, top_mm=0.0)
    return linkplan._Checker(be, be, scene, linkplan.LinkOptions(edge_order=order))


def test_every_edge_gets_the_same_answer_and_blocked_edges_cost_fewer_checks():
    rng = np.random.default_rng(7)
    boxes = [(c - 0.3, c + 0.3) for c in rng.uniform(-3, 3, (12, 2))]
    spent = {}
    answers = {}
    for order in ("start", "spread"):
        for swept in (False, True):
            be = _Box(boxes)
            chk = _checker(be, order)
            r = np.random.default_rng(1)
            ans = []
            for _ in range(400):
                a = r.uniform(-3.5, 3.5, 2)
                b = a + r.uniform(-1.0, 1.0, 2)
                ans.append(chk.edge_ok(a, b, 0.0, 0.0, swept=swept))
            answers[(order, swept)] = ans
            spent[(order, swept)] = be.n
    for swept in (False, True):
        assert answers[("start", swept)] == answers[("spread", swept)]
        assert any(not a for a in answers[("start", swept)]) and any(answers[("start", swept)])
        assert spent[("spread", swept)] < spent[("start", swept)]


def test_the_default_is_spread_and_the_station_can_set_the_old_order():
    assert linkplan.LinkOptions().edge_order == "spread"
    from lithocam.studio import program
    st = program.Station(robot="ur10e")
    assert program._Links(st, None, None, None, [], [], [], "e1").options().edge_order == "spread"
    st.link_planning = {"edge_order": "start"}
    assert program._Links(st, None, None, None, [], [], [], "e1").options().edge_order == "start"


def test_a_tier3_plan_is_the_same_in_both_orders_on_the_real_cell():
    pytest.importorskip("tesseract_robotics", reason="tesseract-robotics not installed")
    from lithocam.robot import Cell
    from lithocam.studio import planner, program
    W = program.transform([0.8, 0.0, 0.0], [0, 0, 0])
    out = {}
    for order in ("start", "spread"):
        cell = Cell("ur10e")
        cell.set_wire_tool(False)
        cell.add_box_obstacle("fin", (0.5, 0.04, 0.35), (0.8, 0.0, 0.175))
        robot = program.load_robot("ur10e")
        robot.tcp_offset = np.eye(4)
        qa, ok = program.solve_start(robot, program.down_pose(W, [-50, -300, 80]), program.HOME["ur10e"])
        qb, ok2 = program.solve_start(robot, program.down_pose(W, [-50, 300, 80]), qa)
        assert ok and ok2
        scene = linkplan.LinkScene(work=W, floor_mm=-5.0, top_mm=350.0)
        res = linkplan.plan_link(robot, planner.TesseractBackend(cell, wraps=False), qa, qb, scene,
                                 options=linkplan.LinkOptions(tiers=(3,), edge_order=order))
        out[order] = res
    a, b = out["start"], out["spread"]
    assert a.ok and b.ok and a.tier == b.tier == 3
    assert a.waypoints.shape == b.waypoints.shape and np.array_equal(a.waypoints, b.waypoints)
    assert np.array_equal(a.samples, b.samples)
    assert b.checks["discrete_checks"] <= a.checks["discrete_checks"]
