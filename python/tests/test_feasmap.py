# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.feasmap on a tiny synthetic path (5 poses on a line, 12 spins) with the IRB 6700 closed-form IK: the
first failing test per cell, in order, with every test switched on and off."""
import math

import numpy as np
import pytest

from lithocam import feasmap as FM

EPS = {"wrist": 0.05, "elbow": 0.05, "shoulder": 0.05}       # EXAMPLE values for the test only


@pytest.fixture(scope="module")
def arm():
    pytest.importorskip("tesseract_robotics")
    from lithocam.robot import CELLS, TIP
    from lithocam.studio import analytic_ik
    from lithocam.studio.kinematics import load_urdf
    rb = load_urdf(CELLS / "irb6700.urdf", TIP)
    ik = analytic_ik.AnalyticIK(rb)
    q0 = np.array([0.1, 0.3, 0.2, 0.4, 0.9, -0.3])
    T0 = ik.fk(q0[None])[0]
    T = np.repeat(T0[None], 5, axis=0)
    T[:, 0, 3] += np.linspace(0.0, 0.2, 5)                  # 5 poses along x, 0.2 m
    return ik, q0, T


def test_map_codes(arm):
    ik, q0, T = arm
    phis = np.radians(np.arange(0, 360, 30))
    code, Q = FM.feasibility_map(T, phis, ik.solve, ik.lower, ik.upper, EPS, lambda Q: FM.singular_measures(ik, Q))
    assert code.shape == (5, 12, 8) and Q.shape == (5, 12, 8, 6)
    assert set(np.unique(code)) <= set(range(9))
    # the pose's own joints are one of the clear cells at phi = 0, sample 0
    k = int(np.argmin(np.abs(Q[0, 0] - q0).sum(axis=1)))
    assert np.allclose(Q[0, 0, k], q0, atol=1e-6)
    assert code[0, 0, k] == FM.CLEAR
    # a collision check that hits everything turns every clear cell into that colour, nothing else changes
    c2, _ = FM.feasibility_map(T, phis, ik.solve, ik.lower, ik.upper, EPS, lambda Q: FM.singular_measures(ik, Q),
                               stone_hit=lambda Q, i: np.ones(len(Q), bool))
    assert (c2[code == FM.CLEAR] == FM.STONE).all() and (c2[code != FM.CLEAR] == code[code != FM.CLEAR]).all()
    # the cell check comes first
    c3, _ = FM.feasibility_map(T, phis, ik.solve, ik.lower, ik.upper, EPS, lambda Q: FM.singular_measures(ik, Q),
                               cell_hit=lambda Q, i: np.ones(len(Q), bool), stone_hit=lambda Q, i: np.ones(len(Q), bool))
    assert (c3[code == FM.CLEAR] == FM.CELL).all()
    # a wrist threshold above 1 makes every reachable in-limit cell a wrist singularity
    c4, _ = FM.feasibility_map(T, phis, ik.solve, ik.lower, ik.upper, dict(EPS, wrist=1.01),
                               lambda Q: FM.singular_measures(ik, Q))
    assert (c4[(code == FM.CLEAR)] == FM.WRIST).all()
    # tight joint limits: joint_limit before the rest
    lo, hi = q0 - 1e-3, q0 + 1e-3
    c5, _ = FM.feasibility_map(T, phis, ik.solve, lo, hi, EPS, lambda Q: FM.singular_measures(ik, Q))
    assert c5[0, 0, k] == FM.CLEAR and (c5[1:] != FM.CLEAR).all()
    assert (c5[c5 != FM.UNREACHABLE] != FM.UNREACHABLE).all()
    b = FM.best_code(code)
    assert b.shape == (5, 12) and b[0, 0] == FM.CLEAR


def test_unreachable_and_eps_required(arm):
    ik, q0, T = arm
    far = T.copy()
    far[:, 0, 3] += 20.0                                     # 20 m away
    code, _ = FM.feasibility_map(far, np.radians([0.0, 90.0]), ik.solve, ik.lower, ik.upper, EPS,
                                 lambda Q: FM.singular_measures(ik, Q))
    assert (code == FM.UNREACHABLE).all()
    with pytest.raises(ValueError):
        FM.feasibility_map(T, np.radians([0.0]), ik.solve, ik.lower, ik.upper, {"wrist": 0.1},
                           lambda Q: FM.singular_measures(ik, Q))


def test_singular_measures_straight_arm(arm):
    ik, _, _ = arm
    w, e, s = FM.singular_measures(ik, np.zeros((1, 6)))
    assert w[0] == pytest.approx(0.0, abs=1e-12)            # q5 = 0: axes 4 and 6 in line
    assert 0.0 <= e[0] <= 1.0 and s[0] > 0.1


def test_cable_rule():
    Q = np.zeros((3, 6))
    Q[1, 3] = math.radians(100.0)
    Q[2, 3], Q[2, 5] = math.radians(100.0), math.radians(-100.0)
    cab = {"axis4": {"deg": 90.0}, "axis6": {"deg": None}, "axis46_sum": {"deg": None}, "wrist_rule": None}
    assert FM.cable_ok(Q, cab).tolist() == [True, False, False]
    assert FM.cable_ok(Q, None).all()


def test_plot(tmp_path, arm):
    ik, _, T = arm
    phis = np.radians(np.arange(0, 360, 30))
    code, _ = FM.feasibility_map(T, phis, ik.solve, ik.lower, ik.upper, EPS, lambda Q: FM.singular_measures(ik, Q))
    p = tmp_path / "m.png"
    FM.plot(code, phis, str(p), "test", posted_phi=0.0, panels=[0, 1])
    assert p.stat().st_size > 1000
