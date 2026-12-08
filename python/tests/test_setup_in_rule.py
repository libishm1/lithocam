# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A setup step planned inside the wrist turn limit (studio.posture, planner round 10 option 3): the limit holds
through a pooled backend too, the table is turned by a constant where the IK says more cut samples lie inside the
limit, and the ladder is asked for the least wrist turn. An IRB 6700 with the closed form and nothing to collide
with; the limits are example values of these tests, not of any cell."""
import math
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
from lithocam.studio import analytic_ik, parallel, planner, posture, program  # noqa: E402
from needs_core import needs_core  # noqa: E402

SPINS = [2 * math.pi * k / 8 for k in range(8)]


class _Cell:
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


def _work():
    w = np.eye(4)
    w[:3, 3] = [1.6, 0.0, 0.6]
    return w


def _pass(axis, e=0.0, n=6):
    """One pass near the table axis with the tool axis `axis` (part frame), every move at the table angle e."""
    a = np.asarray(axis, float)
    pts = [np.array([2.0 * i, 0.0, 100.0]) for i in range(n)]
    mv = [("rapid", pts[0] + 40.0 * a, a, {"e1": e}), ("rapid", pts[0] + 2.0 * a, a, {"e1": e}),
          ("plunge", pts[0], a, {"e1": e})]
    mv += [("feed", p, a, {"e1": e}) for p in pts[1:]]
    mv.append(("rapid", pts[-1] + 15.0 * a, a, {"e1": e}))
    return mv


def _setup_cfg(**kw):
    cfg = posture.settings({"table_deg": []})
    cfg.update(mode="single", wrist="fixed", setup_table=True, e1_min=-360.0, e1_max=360.0)
    cfg.update(kw)
    return cfg


def test_the_wrist_limit_holds_through_a_pooled_backend(irb):
    """The parent's backend with workers is parallel.PooledBackend; its wrist view must solve inside the limit as
    the view of the backend itself does (895be92: the view of the pool solved with the robot's own limits)."""
    robot, be = irb
    cfg = posture.wrist_settings({"axis5_deg": [-55.0, 55.0]})
    pooled = parallel.PooledBackend(be, SimpleNamespace(pool=None, key="k", stats={}))
    sol = posture._Solver(robot, be, _work(), np.eye(4), 0.0, SPINS, 10.0)
    mv = _pass([0.0, -1.0, 0.0])
    R = sol.rungs(mv, np.zeros(len(mv)))
    with posture.wrist_scope(robot, be, cfg) as (rw, bw):
        M_view = bw.ik_branch_mask(R)
    with posture.wrist_scope(robot, pooled, cfg) as (rw, bp):
        assert isinstance(bp, parallel.PooledBackend)
        M_pool = bp.ik_branch_mask(R)
        layer = bp.ik_layer_fn(R)
        lo, hi = posture.wrist_window(robot, cfg)
        for k in range(len(R)):
            Q, _ = layer(k, None)
            assert not len(Q) or not posture.outside_window(Q, lo, hi).any()
        assert bp._wb_orig is be                       # the cable counter reads the robot's own limits from it
    M_free = be.ik_branch_mask(R)
    assert np.array_equal(M_pool, M_view)
    assert M_free.sum() > M_view.sum()                 # the limit cuts solutions away here: the check is not vacuous


@needs_core
def test_a_setup_step_turns_the_table_where_the_ik_says_more_cuts_lie_inside_the_limit(irb):
    """A tool tilted 45 degrees to one side: at the generated table angle axis 5 is over 53 degrees on every solution,
    outside a window of 45 (an example value). Turning the table brings it inside; the plan takes the smaller turn
    of those that reach the most cut samples and cuts inside the window."""
    robot, be = irb
    cfg = posture.wrist_settings({"axis5_deg": [-45.0, 45.0]})
    lo, hi = posture.wrist_window(robot, cfg)
    c45 = math.sqrt(0.5)
    mv = _pass([0.0, -c45, c45])
    home = np.asarray(program.HOME["irb6700"], float)
    ncut = sum(m[0] in posture.CUT_KINDS for m in mv)
    with posture.wrist_scope(robot, be, cfg) as (rw, bw):
        m0, e0, q0, ok0, _, rep0 = posture.plan(rw, bw, _work(), np.eye(4), mv, home, SPINS, np.zeros(len(mv)), 0.0,
                                                10.0, _setup_cfg(setup_table=False))
        m1, e1, q1, ok1, _, rep = posture.plan(rw, bw, _work(), np.eye(4), mv, home, SPINS, np.zeros(len(mv)), 0.0,
                                               10.0, _setup_cfg())
    cut = [k for k, m in enumerate(m1) if m[0] in posture.CUT_KINDS]
    assert not any(ok0[k] for k in cut) and "posture_setup_table" not in rep0     # without it: every cut out
    st = rep["posture_setup_table"]
    assert st["in_limit_before"] == 0 and st["in_limit_after"] == ncut == st["cut_samples"]
    assert -120.0 <= st["shift_deg"] <= -60.0 and st["turn_deg_after"] < 60.0     # where the wrist turns least
    assert np.allclose(e1, st["shift_deg"]) and all(float(m[3]["e1"]) == st["shift_deg"] for m in m1)
    assert all(ok1[k] for k in cut)
    Q = np.asarray([q1[k] for k in cut])
    assert not posture.outside_window(Q, lo, hi).any()
    # the table's own range is kept: with no room to turn, nothing is turned and the cuts stay out
    with posture.wrist_scope(robot, be, cfg) as (rw, bw):
        _, e2, _, ok2, _, rep2 = posture.plan(rw, bw, _work(), np.eye(4), mv, home, SPINS, np.zeros(len(mv)), 0.0,
                                              10.0, _setup_cfg(e1_min=-5.0, e1_max=5.0))
    assert rep2["posture_setup_table"]["shift_deg"] == 0 and np.allclose(e2, 0.0) and not any(ok2[k] for k in cut)


@needs_core
def test_a_setup_step_takes_the_least_wrist_turn_whatever_wrist_it_starts_from(irb):
    """The spin is free (a round tool on a spindle coaxial with axis 6): from joints with axis 6 at 170 degrees the
    ladder's least motion keeps axis 6 there; a setup step under a limit takes the spin of the least turn."""
    robot, be = irb
    cfg = posture.wrist_settings({"axis46_sum_deg": 400.0})         # a limit that refuses nothing here
    mv = _pass([0.0, 0.0, 1.0])
    start = np.asarray(program.HOME["irb6700"], float).copy()
    start[5] = math.radians(170.0)

    def turn(Q):
        return np.degrees(np.maximum(np.maximum(np.abs(Q[:, 3]), np.abs(Q[:, 5])), np.abs(Q[:, 3] + Q[:, 5])))
    out = {}
    with posture.wrist_scope(robot, be, cfg) as (rw, bw):
        for name, c in (("plain", _setup_cfg(setup_table=False)), ("setup", _setup_cfg())):
            m, e, q, ok, _, rep = posture.plan(rw, bw, _work(), np.eye(4), mv, start, SPINS, np.zeros(len(mv)), 0.0,
                                               10.0, c)
            cut = [k for k, x in enumerate(m) if x[0] in posture.CUT_KINDS]
            assert all(ok[k] for k in cut)
            out[name] = np.asarray([q[k] for k in cut])
    assert turn(out["plain"]).min() > 120.0
    # eight spins: axis 6 lands within half a spin step of the least turn
    assert np.all(turn(out["setup"]) <= np.degrees(np.abs(out["setup"][:, 3])) + 22.5 + 1e-6)


# ------------------------------------------------------------------------------------------------ a clean roughing record
def test_a_table_angle_outside_the_range_takes_the_equal_angle_inside_it():
    f = program.table_angle_in_range
    assert f(380.0, -360.0, 360.0) == 20.0 and f(-380.0, -360.0, 360.0) == -20.0
    assert f(20.0, -360.0, 360.0) == 20.0 and f(360.0, -360.0, 360.0) == 360.0
    assert f(750.0, -360.0, 360.0) == 30.0            # the nearest of the equal angles inside
    assert f(200.0, -90.0, 90.0) is None and f(380.0, 30.0, 40.0) is None      # none inside: never a guess


class _Hits:
    """A backend in contact where joint 1 is between 0.09 and 0.13 rad."""
    checks_collision = True

    def in_collision_many(self, Q, e1=None, certify=True):
        Q = np.asarray(Q, float)
        return (Q[:, 0] > 0.09) & (Q[:, 0] < 0.13)

    def in_collision(self, q, e1=None):
        return bool(self.in_collision_many(np.asarray(q, float)[None])[0])

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        # the same contact on the motion (joint 1 passes the band); since 2026-12-06 a backend without a continuous
        # check fails closed in statue_ops.check_plain_moves (test_upright_fix5)
        lo, hi = sorted((float(qa[0]), float(qb[0])))
        return lo < 0.13 and hi > 0.09


def test_the_motion_into_non_cutting_samples_is_checked_before_planning():
    """As the expansion samples it afterwards (2 degrees): a contact inside a link marks the link, a contact on the
    exit from a cut is returned, and its run of cuts is left out."""
    from lithocam.studio import statue_ops
    kinds = ["rapid", "plunge", "feed", "feed", "rapid", "rapid", "plunge", "feed", "rapid", "rapid", "rapid"]
    j1 = [0.00, 0.00, 0.01, 0.02, 0.20, 0.21, 0.21, 0.22, 0.23, 0.23, 0.00]
    #                       exit 0.02 -> 0.20 crosses the contact; the last link move 0.23 -> 0.00 crosses it too
    qs = [np.array([v, 0, 0, 0, 0, 0.0]) for v in j1]
    oks = [True] * len(kinds)
    marked, exits = statue_ops.check_plain_moves(_Hits(), kinds, qs, oks, np.zeros(len(kinds)))
    assert exits == [4] and marked == 1 and oks[10] is False and all(oks[:10])
    keep, dropped = statue_ops.drop_exit_runs(kinds, oks, exits)
    assert dropped == 3 and keep.tolist() == [True, False, False, False] + [True] * 7 and oks[4] is False
    # the moves kept: the first run is gone, so every move before the next posted cut that is not reached leads
    # nowhere (program._dead_ends: left out and counted, the dead-end trimming of a roughing step)
    k2 = [k for k, m in zip(kinds, keep) if m]
    o2 = [o for o, m in zip(oks, keep) if m]
    lo, hi = program._dead_ends(k2, o2, posture.CUT_KINDS)
    assert (lo, hi) == (2, 7) and k2[lo:hi] == ["rapid", "plunge", "feed", "rapid", "rapid"]
    # an exit whose sample is not reached is not valid either (it would be posted as not ok): its run is left out;
    # a sample not reached inside a link is the link planner's already
    oks = [True] * len(kinds)
    oks[4] = False
    assert statue_ops.check_plain_moves(_Hits(), kinds, qs, oks, np.zeros(len(kinds)))[1] == [4]
    oks = [True] * len(kinds)
    oks[5] = False
    assert statue_ops.check_plain_moves(_Hits(), kinds, qs, oks, np.zeros(len(kinds)))[1] == [4]     # the contact
    j2 = [0.0] * len(kinds)
    q2 = [np.array([v, 0, 0, 0, 0, 0.0]) for v in j2]
    assert statue_ops.check_plain_moves(_Hits(), kinds, q2, oks, np.zeros(len(kinds))) == (0, [])


@needs_core
def test_an_exit_that_is_not_valid_is_tried_shorter_before_its_cuts_are_dropped():
    """statue_ops.shorten_exits (the first rung for an exit: the retract along the tool axis, shorter). The 40 mm
    retract of a pass is in contact above 15 mm: the retract is made again at half its length, then a quarter, the
    longest that is free; the sample after it is marked for the link planner. With the contact reaching down to
    the cut no shorter retract is free and the exit stays not valid (its run of cuts is then left out, as
    before); a retract after the last cut of the step is not touched."""
    from lithocam.studio import statue_ops
    robot = program.load_robot("irb6700")
    work = np.eye(4)
    work[:3, 3] = [1.6, 0.0, 0.6]
    a = np.array([0.0, 0.0, 1.0])

    def mv(kind, x, z):
        return (kind, np.array([float(x), 0.0, float(z)]), a, {"e1": 0.0})
    moves = [mv("rapid", 0, 40), mv("plunge", 0, 0), mv("feed", 30, 0), mv("rapid", 30, 40), mv("rapid", 60, 40),
             mv("plunge", 60, 0), mv("feed", 90, 0), mv("rapid", 90, 40)]
    Fr, wk = statue_ops._frames(work, np.eye(4), 0.0)
    q = np.asarray(program.HOME["irb6700"], float)
    qs = []
    for m in moves:
        q, ok = robot.solve_pose(statue_ops._pose_of(m, 0.0, 0.0, Fr, wk, 0.0), q)
        assert ok
        qs.append(np.asarray(q, float))
    kinds = [m[0] for m in moves]

    def backend(z_hit):
        def hit(qq):
            return bool(robot.tcp(qq)[2, 3] > work[2, 3] + z_hit / 1000.0)

        class B:
            checks_collision = True

            def in_collision(self, qq, e1=None):
                return hit(np.asarray(qq, float))

            def in_collision_many(self, Q, e1=None, certify=True):
                return np.array([hit(x) for x in np.asarray(Q, float)])

            def in_collision_swept(self, qa, qb, ea=None, eb=None):
                # the contact is above a height: on a short joint move it is at an end (a continuous check is needed
                # since 2026-12-06: without one the statue checks fail closed)
                return hit(np.asarray(qa, float)) or hit(np.asarray(qb, float))
        return B()

    def run(z_hit, exits):
        mv_, q_, ok_ = list(moves), [x.copy() for x in qs], [True] * len(moves)
        for s in exits:
            ok_[s] = False                              # the retract is not reached (held at the cut)
        ch, e = [0.0] * len(moves), np.zeros(len(moves))
        still = statue_ops.shorten_exits(robot, backend(z_hit), work, np.eye(4), 0.0, mv_, q_, ok_, ch, e, exits,
                                         math.radians(10.0))
        return still, mv_, q_, ok_
    still, mv_, q_, ok_ = run(15.0, [3])
    assert still == [] and ok_[3] and not ok_[4]
    assert np.allclose(mv_[3][1], [30.0, 0.0, 10.0]) and mv_[3][0] == "rapid"       # a quarter of 40 mm
    assert abs(robot.tcp(q_[3])[2, 3] - (work[2, 3] + 0.010)) < 1e-6
    # the shortened exit 3 is free; the last retract (7, 40 mm, not touched) runs into the contact above 15 mm, which
    # the continuous check sees since 2026-12-06 (before: only the samples added over 2 deg, none on it)
    assert statue_ops.check_plain_moves(backend(15.0), kinds, q_, [True] * 8, np.zeros(8))[1] == [7]
    still, mv_, q_, ok_ = run(30.0, [3])
    assert still == [] and np.allclose(mv_[3][1], [30.0, 0.0, 20.0])                # half: the longest that is free
    still, mv_, q_, ok_ = run(2.0, [3])
    assert still == [3] and not ok_[3] and np.allclose(mv_[3][1], [30.0, 0.0, 40.0])
    still, mv_, q_, ok_ = run(15.0, [7])
    assert still == [7] and not ok_[7]                                              # after the last cut: not touched
