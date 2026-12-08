# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""statue_ops.clear_step_ends: the end postures of a roughing step chosen with the link clearance as a constraint
(2026-12-02, PLANNER_MATH.md section 5). Synthetic: a straight cut on a UR10e at spin 0; a body on the flange meets
the stone at the cut's own end posture (joint 6 within 20 deg of it), so the link from there would start in
collision. The constrained choice turns the spin at the end and walks it back to the step's own postures: the end
passes the link check, every re-solved sample keeps its TCP pose and the joint step limit, the samples before stay."""
import math

import pytest

np = pytest.importorskip("numpy")
from lithocam.studio import program, statue_ops  # noqa: E402

W = program.transform([0.8, 0.0, 0.0], [0, 0, 0])
LIM = math.radians(statue_ops.ROUGH_CUT_JUMP_DEG)


def _step():
    robot = program.load_robot("ur10e")
    robot.tcp_offset = np.eye(4)
    moves = [("feed", [float(x), 0.0, 50.0], [0.0, 0.0, 1.0]) for x in range(-100, 101, 5)]
    moves.append(("rapid", [100.0, 0.0, 100.0], [0.0, 0.0, 1.0]))
    n = len(moves)
    e_deg = np.zeros(n)
    Fr, wk = statue_ops._frames(W, np.eye(4), 0.0)
    qs, q = [], np.asarray(program.HOME["ur10e"], float)
    for m in moves:
        q, ok = robot.solve_pose(statue_ops._pose_of(m, 0.0, 0.0, Fr, wk, 0.0), q)
        assert ok
        qs.append(np.asarray(q, float))
    return robot, moves, qs, [True] * n, [0.0] * n, e_deg, Fr, wk


def test_the_end_posture_keeps_the_link_clearance_and_walks_back_to_the_cut():
    robot, moves, qs, oks, chosen, e_deg, Fr, wk = _step()
    q_end0 = qs[-1].copy()

    def end_bad(q, e):                       # a flange body in the stone unless joint 6 turned 20 deg or more
        return abs(statue_ops._ang(q[5] - q_end0[5])) < math.radians(20.0)
    assert end_bad(qs[-1], 0.0)              # the cut-only choice: the link would start in collision
    before = [q.copy() for q in qs]
    spins = np.radians([0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0])
    rep = statue_ops.clear_step_ends(robot, moves, qs, oks, chosen, e_deg, 0.0, W, np.eye(4), spins, LIM,
                                     end_bad, None, lambda q, e, k: False)
    assert rep["last"] == "fixed" and rep["last_tried"] >= 1 and "first" not in rep
    assert not end_bad(qs[-1], 0.0)          # the constrained choice: the link starts clear
    ch = rep["changed"]
    assert ch and ch[-1] == len(qs) - 1 and ch == list(range(ch[0], len(qs)))
    for k in range(len(qs)):                 # every sample keeps its TCP pose (position and tool axis)
        T = robot.tcp(qs[k])
        T0 = statue_ops._pose_of(moves[k], 0.0, 0.0, Fr, wk, chosen[k])
        assert np.allclose(T[:3, 3], T0[:3, 3], atol=1e-6) and np.allclose(T[:3, 2], T0[:3, 2], atol=1e-6)
        if k:
            assert float(np.max(np.abs(qs[k] - qs[k - 1]))) <= LIM + 1e-9
        if k < ch[0]:
            assert np.array_equal(qs[k], before[k])
    assert abs(chosen[-1]) >= math.radians(15.0) - 1e-9


def test_within_step_keeps_every_joint_inside_the_range_the_step_uses():
    robot, moves, qs, oks, chosen, e_deg, Fr, wk = _step()
    R = np.asarray(qs)
    lo, hi = R.min(axis=0), R.max(axis=0)
    q_end0 = qs[-1].copy()
    rep = statue_ops.clear_step_ends(
        robot, moves, qs, oks, chosen, e_deg, 0.0, W, np.eye(4), np.radians([0.0, 15.0, -15.0, 30.0, -30.0]), LIM,
        lambda q, e: abs(statue_ops._ang(q[5] - q_end0[5])) < math.radians(20.0), None, lambda q, e, k: False,
        within_step=True)
    assert rep["last"] in ("fixed", "not found")
    A = np.asarray(qs)
    assert np.all(A >= lo - 1e-9) and np.all(A <= hi + 1e-9)


def test_an_end_with_no_valid_posture_stays_and_is_reported():
    robot, moves, qs, oks, chosen, e_deg, Fr, wk = _step()
    before = [q.copy() for q in qs]
    rep = statue_ops.clear_step_ends(robot, moves, qs, oks, chosen, e_deg, 0.0, W, np.eye(4),
                                     np.radians([0.0, 30.0]), LIM, lambda q, e: True, None, lambda q, e, k: False)
    assert rep["last"] == "not found" and rep["last_tried"] >= 2 and not rep["changed"]
    assert all(np.array_equal(a, b) for a, b in zip(qs, before)) and chosen == [0.0] * len(qs)


def test_a_sample_check_that_fails_on_the_walk_refuses_the_candidate():
    """No clearance is loosened: when the samples walked back fail the step's sample check, the end is not changed."""
    robot, moves, qs, oks, chosen, e_deg, Fr, wk = _step()
    q_end0 = qs[-1].copy()
    last = len(qs) - 1
    rep = statue_ops.clear_step_ends(
        robot, moves, qs, oks, chosen, e_deg, 0.0, W, np.eye(4), np.radians([0.0, 30.0, -30.0]), LIM,
        lambda q, e: abs(statue_ops._ang(q[5] - q_end0[5])) < math.radians(20.0), None,
        lambda q, e, k: k < last)               # every re-solved sample before the end is "in contact"
    assert rep["last"] == "not found" and np.array_equal(qs[-1], q_end0)


def test_the_first_end_keeps_the_link_goal_clearance():
    robot, moves, qs, oks, chosen, e_deg, Fr, wk = _step()
    q0 = qs[0].copy()
    rep = statue_ops.clear_step_ends(
        robot, moves, qs, oks, chosen, e_deg, 0.0, W, np.eye(4), np.radians([0.0, 30.0, -30.0]), LIM,
        None, lambda q, e: abs(statue_ops._ang(q[5] - q0[5])) < math.radians(20.0), lambda q, e, k: False)
    assert rep["first"] == "fixed" and rep["changed"][0] == 0
    assert abs(statue_ops._ang(qs[0][5] - q0[5])) >= math.radians(20.0)
    for k in range(1, len(qs)):
        assert float(np.max(np.abs(qs[k] - qs[k - 1]))) <= LIM + 1e-9
