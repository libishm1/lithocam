# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The motion between link samples of a statue step (2026-11-17, statue_links item 1).

Root cause found on the statue_fast3 run3 plans: the cutter guard checked the link samples and the replanned links,
but not the motion between two consecutive link samples of a span that was not planned again. The expansion's add()
then sampled that motion (<= 2 deg per joint and table) and checked the added samples with the cell only, which lets
the cutting part touch the part: 185 of 185 ok link samples with the ball or flutes more than 0.3 mm in the part were
such samples, e.g. the arm holding while the table turned 18 deg between two clear samples. These tests rebuild that
case on a small part and check that the motion is now refused or planned again, never passed."""
import math

import numpy as np
import pytest

from lithocam import statue as S
from lithocam.studio import program
from lithocam.studio import statue_ops as O
from test_statue import grid_block
from test_statue_links import _TipRobot, _fake_inner, _q


def _ridge_model(nx=61, size=60.0, at=30.0, half=3.0, height=10.0):
    def top(X, Y):
        return np.where(np.abs(X - at) < half, height, 0.0)
    V, F = grid_block(nx, 61, (size, 60.0), 20.0, top)
    return S.make_model(V, F, table_radius=0.0, field_cell=1.0, field_max=20.0)


CUT = S.Cutter("ball", 3.0, 3.0, 10.0, 3.0, 25.0)


def _guard(model, inner=None):
    return O.CutterGuard(inner or _fake_inner(), _TipRobot(), np.eye(4), np.eye(4), 0.0, model, CUT, body=False)


def test_the_table_turning_between_two_clear_link_samples_is_checked():
    """The arm holds while the table turns 40 deg between two link samples. Both samples are clear, the ridge passes
    under the ball on the way (the run3 case: samples 40601 -> 40611 of the fold step, an 18 deg turn). The samples
    alone pass; the motion fails on both models of it (the posted straight move and the joint motion), the later
    sample is marked so the span is planned again, and nothing is refused (an inside move)."""
    model = _ridge_model()
    g = _guard(model)
    e = math.radians(40.0)
    kinds = ["feed", "rapid", "rapid", "rapid", "feed"]
    qs = [_q(10, 50, 20), _q(10, 50, 23), _q(10, 50, 25), _q(10, 50, 25), _q(10, 50, 20)]
    E = np.array([0.0, 0.0, 0.0, e, e])
    poses = [_TipRobot().tcp(q) for q in qs]
    assert not g.hits(qs[1:4], E[1:4]).any()                     # every link sample is clear
    oks = [True] * 5
    rep, refuse = O.check_link_moves(g, kinds, qs, oks, E, poses)
    assert rep["moves_checked"] == 3 and rep["cutter_joint"] == 1 and rep["cutter_line"] == 1
    assert oks == [True, True, True, False, True] and not refuse
    # the old guard reading of the same motion: at most 60 samples, the samples themselves clear; the new one sees it
    assert g.extra_swept(qs[2], qs[3], 0.0, e)


def test_a_retract_through_the_part_is_refused_not_posted():
    """The move from the cut to the span's first sample (its retract) crosses the ridge: the link planner cannot
    move a span's start, so the link is refused (an error), not posted with a not-ok sample."""
    model = _ridge_model()
    g = _guard(model)
    kinds = ["feed", "rapid", "rapid", "feed"]
    qs = [_q(22, 30, 20), _q(40, 30, 25), _q(40, 30, 25), _q(40, 30, 20)]
    oks = [True] * 4
    E = np.zeros(4)
    assert not g.hits(qs[1:3], E[1:3]).any()
    rep, refuse = O.check_link_moves(g, kinds, qs, oks, E, [_TipRobot().tcp(q) for q in qs])
    assert 1 in refuse and "retract" in refuse[1] and not oks[1]
    # _Links.spans refuses it without planning
    st = program.Station(robot="ur10e")
    errors = []
    links = program._Links(st, None, None, None, [], errors, [], "e1")
    links.plan = lambda *a, **k: pytest.fail("a refused span is not planned")
    out = links.spans("step 1: x", kinds, qs, oks, E, cut=O.CUT_KINDS, refuse=refuse)
    assert out == [] and links.refused == 1 and "link refused" in errors[0] and "retract" in errors[0]


def test_a_large_joint_step_between_link_samples_is_planned_again():
    """Two link samples 15 deg apart in a joint: a posted straight move the joints cannot follow as sampled."""
    model = _ridge_model()
    g = _guard(model)
    kinds = ["feed", "rapid", "rapid", "rapid", "feed"]
    qs = [_q(10, 50, 20), _q(10, 50, 25), _q(10, 50, 30), _q(10, 50, 30), _q(10, 50, 20)]
    qs[3] = qs[3].copy()
    qs[3][4] = math.radians(15.0)                                # a wrist joint of the fake robot (no effect on the TCP)
    oks = [True] * 5
    rep, _ = O.check_link_moves(g, kinds, qs, oks, np.zeros(5), [_TipRobot().tcp(q) for q in qs])
    assert rep["jump"] == 1 and not oks[3]


def test_the_cell_at_the_samples_the_expansion_adds_is_checked_before_planning():
    """add() samples a non-cutting move at <= 2 deg and checks those samples with the cell. The same samples are
    checked before the links are planned, so a contact there plans the link again instead of a not-ok sample."""
    model = _ridge_model()
    g = _guard(model)
    calls = []

    class Cell:
        checks_collision = True
        table_axis = True

        def in_collision(self, q, e1=None):
            calls.append(float(e1))
            return 0.1 < float(e1) < 0.2                          # a contact while the table passes 6 to 11 deg

        def in_collision_swept(self, qa, qb, ea=None, eb=None):
            # a continuous check that finds nothing: since 2026-12-06 a cell without one fails closed (every pair
            # marked, test_upright_fix5); this test is about the discrete samples the expansion adds
            return False

    kinds = ["feed", "rapid", "rapid", "rapid", "feed"]
    qs = [_q(10, 50, 20), _q(10, 50, 23), _q(10, 50, 40), _q(10, 50, 40), _q(10, 50, 20)]
    E = np.array([0.0, 0.0, 0.0, math.radians(20.0), math.radians(20.0)])
    oks = [True] * 5
    rep, _ = O.check_link_moves(g, kinds, qs, oks, E, [_TipRobot().tcp(q) for q in qs], cell=Cell())
    assert rep["cell"] == 1 and not oks[3] and len(calls) == 9    # 20 deg in 10 pieces: the 9 inner samples


def test_the_swept_check_is_sampled_at_one_millimetre_on_long_moves():
    """CutterGuard.extra_swept took at most 60 samples: a 116 mm move had 1.93 mm between them and passed over a
    thin fin between two samples. Now no two samples are more than SWEPT_MM apart."""
    model = _ridge_model(nx=121, size=120.0, at=61.0, half=0.5, height=10.0)     # a 2 mm tent, peak z 30 at x 61
    g = _guard(model)
    a, b = _q(2, 30, 29.6), _q(118, 30, 29.6)        # ball centre 32.6: 0.4 mm into the peak, > 0.3 within 0.73 mm
    t60 = np.linspace(0, 1, 61)
    Q60 = np.asarray(a)[None] + (np.asarray(b) - np.asarray(a))[None] * t60[:, None]
    assert not g.hits(Q60, np.zeros(61)).any()                   # the old 60 pieces miss the fin
    assert g.extra_swept(a, b, 0.0, 0.0)
    assert g.pose_moves_hit([_TipRobot().tcp(a)], [_TipRobot().tcp(b)], [0.0], [0.0])[0]


def test_a_check_without_an_angle_uses_the_angle_the_cell_holds():
    """A fixed-table part (no table joint): the link planner places the part per sample and asks in_collision(q).
    The guard turns its part to the angle place_part set, not to the step's angle."""
    model = _ridge_model()
    placed = []
    inner = _fake_inner()
    inner.table_axis = False
    inner.place_part = lambda work, yaw: placed.append(yaw)
    g = _guard(model, inner)
    q = _q(10, 50, 25)
    e = math.radians(25.0)                                       # the ridge under the ball (see the first test)
    assert g.hits([q], [e])[0] and not g.hits([q], [0.0])[0]
    assert not g.in_collision(q)
    g.place_part(np.eye(4), e)
    assert placed == [e] and g.in_collision(q)


def test_pose_interpolation_matches_the_posted_linear_move():
    """pose_moves_hit samples the posted linear move: the TCP on the straight line, the orientation slerped."""
    R = O._rotmat(np.array([[0.0, 0.0, math.radians(90.0)]]))[0]
    rv = O._rotvec(R[None])[0]
    assert np.allclose(rv, [0.0, 0.0, math.radians(90.0)])
    Rpi = O._rotmat(np.array([[math.pi, 0.0, 0.0]]))[0]
    assert np.allclose(O._rotmat(O._rotvec(Rpi[None]))[0], Rpi, atol=1e-9)
    rng = np.random.default_rng(3)
    for _ in range(20):
        v = rng.normal(size=3)
        v *= rng.uniform(0.0, math.pi - 1e-3) / np.linalg.norm(v)
        assert np.allclose(O._rotvec(O._rotmat(v[None]))[0], v, atol=1e-9)
