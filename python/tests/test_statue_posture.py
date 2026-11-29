# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""One arm posture through a statue step (studio.posture): the posture index, the ladder limited to one posture,
the pass units, the settings and the plan on a small step of an IRB 6700 without collision geometry."""
import math

import pytest

np = pytest.importorskip("numpy")
from lithocam.studio import analytic_ik, planner, posture, program  # noqa: E402
from needs_core import needs_core  # noqa: E402


class _Cell:
    """The closed form of the robot and nothing to collide with."""

    def __init__(self, robot):
        self.robot = robot
        self.analytic = analytic_ik.AnalyticIK(robot)
        self.limits = np.c_[robot.lower, robot.upper]

    def ik(self, T, seed=None):
        return self.analytic.branches(T, seed)

    def in_collision(self, q, ext=None):
        return False


@pytest.fixture(scope="module")
def irb():
    robot = program.load_robot("irb6700")
    return robot, planner.TesseractBackend(_Cell(robot))


def test_settings_default_one_configuration_and_the_modes():
    assert posture.settings(None)["mode"] == "one"
    assert posture.settings("single")["mode"] == "single"
    assert posture.settings("free") is None and posture.settings({"mode": "free"}) is None
    s = posture.settings({"table_deg": [5.0]})
    assert s["table_deg"] == [5.0] and s["mode"] == "one"
    with pytest.raises(ValueError):
        posture.settings("sideways")
    from lithocam.studio import program as P
    assert P.LINK_PLANNING_DEFAULTS["arm_configuration"] == "one"


def test_posture_index_is_the_branch_class_and_home_is_front(irb):
    robot, _ = irb
    ik = analytic_ik.for_robot(robot)
    home = np.asarray(program.HOME["irb6700"], float)
    assert posture.classify(robot, home[None])[0] == 3
    rng = np.random.default_rng(3)
    lo, hi = np.maximum(robot.lower, -math.pi), np.minimum(robot.upper, math.pi)
    Q = rng.uniform(lo, hi, (400, 6))
    P = posture.classify(robot, Q)
    S, V = ik.solve(ik.fk(Q))
    for q, p, s, v in zip(Q, P, S, V):
        code = [c for c in range(8) if v[c] and np.max(np.abs(np.remainder(s[c] - q + math.pi, 2 * math.pi)
                                                                  - math.pi)) < 1e-6]
        assert code and p == code[0] >> 1
    # the shoulder bit of the class is the side of joint 1 the wrist centre is on
    T = ik.fk(Q)
    W = np.einsum("nij,j->ni", T[:, :3, :3], ik.W_tool) + T[:, :3, 3]
    front = (np.cos(Q[:, 0]) * W[:, 0] + np.sin(Q[:, 0]) * W[:, 1]) >= 0
    assert np.array_equal(front, (P >> 1) == 1)


@needs_core
def test_ladder_with_branches_keeps_one_posture(irb):
    robot, be = irb
    ik = analytic_ik.for_robot(robot)
    home = np.asarray(program.HOME["irb6700"], float)
    T0 = ik.fk(home[None])[0]
    rungs = []
    for k in range(30):              # a straight line of tool0 poses in front of the robot
        T = T0.copy()
        T[:3, 3] += [0.0, -0.3 + 0.02 * k, -0.2]
        rungs.append([T])
    for p in range(4):
        if not be.ik_branch_mask(rungs)[:, posture.branches_of(p)].any(axis=1).all():
            continue
        res = planner.ladder(rungs, be, seed=home, max_step=math.radians(10), branches=posture.branches_of(p))
        assert len(res.joints) == 30
        assert set(posture.classify(robot, np.asarray(res.joints)).tolist()) == {p}
    with pytest.raises(ValueError):
        planner.ladder(rungs, planner.NumpyBackend(robot), branches=[6, 7])


def _spin_rungs(robot, turn_deg, n):
    """Tool0 poses at one place, turned about the flange axis from 0 to turn_deg in n steps (one candidate each):
    only axis 6 has to follow."""
    ik = analytic_ik.for_robot(robot)
    T0 = ik.fk(np.asarray(program.HOME["irb6700"], float)[None])[0]
    out = []
    for k in range(n):
        a = math.radians(turn_deg * k / (n - 1))
        Rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
        T = T0.copy()
        T[:3, :3] = T0[:3, :3] @ Rz
        out.append([T])
    return out


def test_wrist_settings_default_is_the_joint_limits():
    assert posture.wrist_settings(None) is None and posture.wrist_settings({}) is None
    robot = program.load_robot("irb6700")
    lo, hi = posture.wrist_window(robot, None)
    assert np.array_equal(lo, robot.lower) and np.array_equal(hi, robot.upper)
    c = posture.wrist_settings({"axis6_deg": 180, "neutral6_deg": 10, "axis5_deg": [-100, 100]})
    lo, hi = posture.wrist_window(robot, c)
    assert math.isclose(math.degrees(lo[5]), -170) and math.isclose(math.degrees(hi[5]), 190)
    assert math.isclose(math.degrees(lo[4]), -100) and np.array_equal(lo[:4], robot.lower[:4])
    assert program.WRIST_TURN_LIMITS["irb6700"] is None and program.LINK_PLANNING_DEFAULTS.get("wrist_turn_limit") is None
    with pytest.raises(ValueError):
        posture.wrist_settings({"axis4_deg": 0})


@needs_core
def test_default_wrist_limit_reproduces_the_plan_and_nothing_shared_changes(irb):
    robot, be = irb
    rungs = _spin_rungs(robot, 300.0, 61)
    home = np.asarray(program.HOME["irb6700"], float)
    ref = planner.ladder(rungs, be, seed=home, max_step=math.radians(10))
    with posture.wrist_scope(robot, be, None) as (rw, bw):
        assert rw is robot and bw is be
        same = planner.ladder(rungs, bw, seed=home, max_step=math.radians(10))
    assert np.array_equal(np.asarray(ref.joints), np.asarray(same.joints))
    assert len(ref.joints) == 61 and not ref.breaks
    assert math.degrees(np.ptp(np.asarray(ref.joints)[:, 5])) > 290      # the wrist follows the whole turn
    lo0, hi0 = robot.lower.copy(), robot.upper.copy()
    ik0 = analytic_ik.for_robot(robot)
    with posture.wrist_scope(robot, be, posture.wrist_settings({"axis6_deg": 180})) as (rw, bw):
        assert math.isclose(math.degrees(rw.upper[5]), 180)
        assert math.isclose(math.degrees(analytic_ik.for_robot(rw).upper[5]), 180)
        assert math.isclose(math.degrees(bw.cell.limits[5, 1]), 180)
        # the shared objects keep their limits while the scope is open (a crash inside cannot leave a change)
        assert np.array_equal(robot.upper, hi0) and np.array_equal(ik0.upper, hi0)
        assert np.array_equal(be.cell.limits[:, 1], hi0) and be.cell.analytic.wrist_sum is None
    assert np.array_equal(robot.lower, lo0) and np.array_equal(robot.upper, hi0)
    assert analytic_ik.for_robot(robot) is ik0 and np.array_equal(ik0.upper, hi0)


def test_the_backend_view_shares_the_state_and_links_get_theirs_back(irb):
    robot, be = irb
    cfg = posture.wrist_settings({"axis4_deg": 90})

    class _L:
        pass
    links = _L()
    links.robot, links.backend = robot, be
    with pytest.raises(RuntimeError):
        with posture.wrist_scope(robot, be, cfg, links) as (rw, bw):
            assert links.robot is rw and links.backend is bw
            assert isinstance(bw, planner.TesseractBackend) and bw.cell is not be.cell
            bw.some_state = 7                 # a write through the view lands on the backend itself
            assert be.some_state == 7 and bw.wraps == be.wraps
            raise RuntimeError("a failure inside the step")
    assert links.robot is robot and links.backend is be
    del be.some_state


@needs_core
def test_a_tight_wrist_limit_breaks_the_path_never_exceeds_it(irb):
    robot, be = irb
    rungs = _spin_rungs(robot, 300.0, 61)
    home = np.asarray(program.HOME["irb6700"], float)
    cfg = posture.wrist_settings({"axis6_deg": 120})
    lo, hi = posture.wrist_window(robot, cfg)
    with posture.wrist_scope(robot, be, cfg) as (rw, bw):
        res = planner.ladder(rungs, bw, seed=home, max_step=math.radians(10))
    Q = np.asarray(res.joints)
    assert not posture.outside_window(Q, lo, hi).any()
    # the turn does not fit: the path breaks (an unwind, planned as a link) or leaves poses out (out of reach)
    assert res.breaks or res.missing


@needs_core
def test_the_combined_wrist_limit_holds_on_every_node(irb):
    """|q4 + q6| <= a limit (the joint restriction of Carlson et al. 2016, 10.1016/j.procir.2016.01.022; the value
    here is an example only)."""
    robot, be = irb
    rungs = _spin_rungs(robot, 300.0, 61)
    home = np.asarray(program.HOME["irb6700"], float)
    cfg = posture.wrist_settings({"axis46_sum_deg": 90})
    assert posture.wrist_sum(cfg) is not None and posture.wrist_settings({"axis46_sum_deg": None}) is None
    lo, hi = posture.wrist_window(robot, cfg)
    with posture.wrist_scope(robot, be, cfg) as (rw, bw):
        res = planner.ladder(rungs, bw, seed=home, max_step=math.radians(10))
        assert analytic_ik.for_robot(rw).wrist_sum is not None and analytic_ik.for_robot(robot).wrist_sum is None
    Q = np.asarray(res.joints)
    assert not posture.outside_window(Q, lo, hi, posture.wrist_sum(cfg)).any()
    assert np.abs(np.degrees(Q[:, 3] + Q[:, 5])).max() <= 90 + 1e-6
    assert res.breaks or res.missing
    assert analytic_ik.for_robot(robot).wrist_sum is None and getattr(robot, "wrist_sum", None) is None


def test_unwinds_name_the_links_that_turn_the_wrist_over_half_a_turn():
    q = np.zeros(6)
    q[4] = 0.5
    turn = q.copy()
    turn[5] = math.radians(200)               # axis 6 turned 200 deg in the air
    flip = turn.copy()
    flip[4] = -0.5                            # the wrist branch changed: a flip, not an unwind
    kinds = ["feed", "feed", "rapid", "rapid", "feed", "rapid", "feed"]
    qs = [q, q, q, turn, turn, flip, flip]
    u = posture.unwinds(kinds, qs)
    assert [x["name"] for x in u] == ["unwind wrist 1"] and u[0]["s"] == 1 and u[0]["g"] == 4
    assert math.isclose(u[0]["axis6_deg"], 200.0)
    assert posture.unwinds(kinds, qs, oks=[True, True, True, True, False, True, True]) == []


def test_units_end_at_the_retract_after_the_last_cut():
    P = np.zeros(3)
    mv = [("rapid", P), ("rapid", P), ("plunge", P), ("feed", P), ("feed", P), ("rapid", P),
          ("rapid", P), ("rapid", P), ("plunge", P), ("feed", P), ("rapid", P)]
    assert posture.units(mv) == [(0, 6), (6, 11)]


@needs_core
def test_plan_on_a_reachable_step_keeps_one_posture_and_the_order(irb):
    robot, be = irb
    work = np.eye(4)
    work[:3, 3] = [1.6, 0.0, 0.6]
    F = np.eye(4)
    moves = []
    for j in range(3):               # three short passes on a vertical axis, a link between them
        y = -100.0 + 100.0 * j
        a = np.array([0.0, 0.0, 1.0])
        moves.append(("rapid", np.array([0.0, y, 40.0]), a, {"e1": 0.0}))
        moves.append(("rapid", np.array([0.0, y, 2.0]), a, {"e1": 0.0}))
        moves.append(("plunge", np.array([0.0, y, 0.0]), a, {"e1": 0.0}))
        for i in range(1, 6):
            moves.append(("feed", np.array([2.0 * i, y, 0.0]), a, {"e1": 0.0}))
        moves.append(("rapid", np.array([10.0, y, 15.0]), a, {"e1": 0.0}))
    home = np.asarray(program.HOME["irb6700"], float)
    spins = [2 * math.pi * k / 8 for k in range(8)]
    got = posture.plan(robot, be, work, F, moves, home, spins, np.zeros(len(moves)), 0.0, 10.0,
                       posture.settings(None))
    # a tight wrist turn limit (an example value): no posted cut sample outside it; the samples with no solution
    # inside it (but one inside the robot's limits) are counted as out of reach within it, with the limit named
    for c, out_of_reach in (({"axis46_sum_deg": 10}, False), ({"axis4_deg": 2, "axis6_deg": 2}, True)):
        cfg = posture.wrist_settings(c)
        lo, hi = posture.wrist_window(robot, cfg)
        with posture.wrist_scope(robot, be, cfg) as (rw, bw):
            mv, e, qs, oks, chosen, rep = posture.plan(rw, bw, work, F, moves, home, spins, np.zeros(len(moves)),
                                                       0.0, 10.0, posture.settings(None))
        Q = np.asarray([q_ for m, q_, ok in zip(mv, qs, oks) if ok and m[0] in posture.CUT_KINDS]).reshape(-1, 6)
        assert len(Q) and not posture.outside_window(Q, lo, hi, posture.wrist_sum(cfg)).any()
        assert rep["wrist_limit"].startswith("wrist turn limit: ")
        assert (rep["wrist_out_of_reach_samples"] > 0) == out_of_reach
        assert rep["posture_left_one"] >= rep["wrist_out_of_reach_samples"]
    assert got is not None
    mv, e, qs, oks, chosen, rep = got
    assert len(mv) == len(moves) and rep["posture_repositioning_moves"] == []
    assert rep["posture_choice"] == "one configuration" and rep["posture_left_one"] == 0
    assert all(np.allclose(a[1], b[1]) for a, b in zip(mv, moves))
    cut = [k for k, m in enumerate(mv) if m[0] in posture.CUT_KINDS]
    assert all(oks[k] for k in cut)
    assert set(posture.classify(robot, np.asarray([qs[k] for k in cut])).tolist()) == {3}
    assert rep["posture_main"] == "front"


@needs_core
def test_plan_with_the_wrist_branch_fixed_keeps_one_branch_code(irb):
    robot, be = irb
    work = np.eye(4)
    work[:3, 3] = [1.6, 0.0, 0.6]
    moves = []
    for j in range(3):
        y = -100.0 + 100.0 * j
        a = np.array([0.0, 0.0, 1.0])
        moves += [("rapid", np.array([0.0, y, 40.0]), a, {"e1": 0.0}), ("rapid", np.array([0.0, y, 2.0]), a, {"e1": 0.0}),
                  ("plunge", np.array([0.0, y, 0.0]), a, {"e1": 0.0})]
        moves += [("feed", np.array([2.0 * i, y, 0.0]), a, {"e1": 0.0}) for i in range(1, 6)]
        moves.append(("rapid", np.array([10.0, y, 15.0]), a, {"e1": 0.0}))
    home = np.asarray(program.HOME["irb6700"], float)
    spins = [2 * math.pi * k / 8 for k in range(8)]
    cfg = posture.settings({"mode": "single", "wrist": "fixed"})
    mv, e, qs, oks, chosen, rep = posture.plan(robot, be, work, np.eye(4), moves, home, spins, np.zeros(len(moves)),
                                               0.0, 10.0, cfg)
    cut = [k for k, m in enumerate(mv) if m[0] in posture.CUT_KINDS and oks[k]]
    assert cut and rep["posture_wrist"] == "fixed"
    assert len(set(posture.classify_code(robot, np.asarray([qs[k] for k in cut])).tolist())) == 1
