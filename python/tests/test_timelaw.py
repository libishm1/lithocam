# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Trapezoid tests ported from RG6-URCAP-GH PlannerKinematicsTests / PlannerMotionTests (same author), relicensed
# under Apache-2.0 by the author.
"""Time laws (lithocam.timelaw) against their closed forms and against sampled limits. Ruckig is the oracle in
test_timelaw_ruckig.py. TOPP-RA is not used as an oracle."""
import math

import numpy as np
import pytest

from lithocam import timelaw as tl

VMAX = np.array([2.094395, 2.094395, 3.141593, 3.141593, 3.141593, 3.141593]) * 0.5   # cells/ur10e.urdf, 50 %
AMAX = np.full(6, 5.0)


def numeric(f, T, n=20001):
    t = np.linspace(0, T, n)
    p, v, a = f(t)
    return t, np.asarray(p), np.asarray(v), np.asarray(a)


@pytest.mark.parametrize("D,v,a", [(2.0, 1.0, 2.0), (0.1, 1.0, 2.0), (1.0, 1.0, 1.0), (3.0, 0.5, 10.0)])
def test_trapezoid_time_closed_form(D, v, a):
    want = D / v + v / a if D >= v * v / a else 2 * math.sqrt(D / a)
    assert tl.trapezoid_time(D, v, a) == pytest.approx(want, rel=1e-12)
    tr = tl.trapezoid(0.3, 0.3 + D, v, a)
    assert tr.T == pytest.approx(want, rel=1e-12)
    t, p, vel, acc = numeric(tr, tr.T)
    assert p[0] == pytest.approx(0.3) and p[-1] == pytest.approx(0.3 + D, abs=1e-12)
    assert vel.max() <= v + 1e-12 and np.abs(acc).max() <= a + 1e-12
    assert np.allclose(np.gradient(p, t), vel, atol=a * (t[1] - t[0]) * 2)      # velocity is dp/dt
    assert vel.max() == pytest.approx(min(v, math.sqrt(D * a)), rel=1e-9)      # the limit (or the triangle) is hit


def test_trapezoid_negative_direction_and_zero_move():
    tr = tl.trapezoid(1.0, -1.0, 1.0, 1.0)
    p, v, _ = tr(np.array([0.0, tr.T / 2, tr.T]))
    assert p[-1] == pytest.approx(-1.0) and v[1] < 0
    assert tl.trapezoid(0.5, 0.5, 1.0, 1.0).T == 0.0
    with pytest.raises(ValueError):
        tl.trapezoid(0, 1, 0.0, 1.0)


def test_synchronised_trapezoid_hits_q1_at_total_time_and_respects_limits():
    q0 = np.zeros(6)
    q1 = np.array([0.5, 1.0, -0.7, 1.1, -0.4, 0.6])           # the C# test's move
    st = tl.trapezoid_sync(q0, q1, VMAX, AMAX)
    T_alone = max(tl.trapezoid_time(d, v, a) for d, v, a in zip(np.abs(q1), VMAX, AMAX))
    # 2026-11-14: phase synchronised (straight joint line). The time is the normalised trapezoid's, which is at least
    # the slowest joint's own time (here joint 2 binds the velocity and joint 4 the acceleration, so it is longer)
    T = tl.trapezoid_time(1.0, float(np.min(VMAX / np.abs(q1))), float(np.min(AMAX / np.abs(q1))))
    assert st.T == pytest.approx(T, rel=1e-12) and st.T >= T_alone - 1e-12
    t, p, v, a = numeric(st, st.T)
    assert np.allclose(p[-1], q1, atol=1e-6)
    assert all(j.T == pytest.approx(T, rel=1e-9) for j in st.joints)          # all joints stop together
    assert np.all(np.abs(v).max(axis=0) <= VMAX + 1e-9) and np.all(np.abs(a).max(axis=0) <= AMAX + 1e-9)


UR_V = np.array([2.094395, 2.094395, 3.141593, 3.141593, 3.141593, 3.141593])      # cells/ur10e.urdf
KR_V = np.array([2.722714, 2.722714, 2.722714, 5.759587, 5.759587, 10.733775])    # kr120 speeds before 2026-11-25


@pytest.mark.parametrize("vmax,q0,q1,T_want", [
    # the Pilz comparison's PTP moves (outputs/2026-11-14/pilz_compare): 50 % velocity, 50 % of an assumed 3 rad/s2.
    # UR: one joint binds both limits, so T is that joint's own trapezoid (Pilz 2.799 s). KR120: A1 binds the
    # velocity, A6 the acceleration: 1/v_n + v_n/a_n (Pilz, with the strictest limit on every joint: 2.377 s)
    (UR_V, [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0], [2.2, -1.0, 1.0, -2.5, -1.0, 1.5],
     2.2 / 1.0471975 + 1.0471975 / 1.5),
    (KR_V, [0.0, -1.5708, 1.5708, 0.0, 0.5, 0.0], [1.8, -1.2, 1.0, 1.5, 1.2, -2.0],
     1.8 / 1.361357 + 1.361357 / 1.8 / 0.75),
])
def test_ptp_is_a_straight_line_in_joint_space(vmax, q0, q1, T_want):
    q0, q1 = np.asarray(q0), np.asarray(q1)
    v, a = 0.5 * vmax, np.full(6, 1.5)
    st = tl.trapezoid_sync(q0, q1, v, a)
    assert st.T == pytest.approx(T_want, rel=1e-6)
    t, p, vel, acc = numeric(st, st.T, 4001)
    s = (p - q0) / (q1 - q0)                                   # progress of every joint along its own span
    assert np.abs(s - s[:, :1]).max() < 1e-12                  # one shared s(t): the straight joint line
    dev = np.abs(p - (q0 + s[:, :1] * (q1 - q0))).max()
    assert math.degrees(dev) < 1e-9                            # was 3.23 deg (UR) and 0.88 deg (KR) before
    assert np.all(np.abs(vel).max(0) <= v + 1e-9) and np.all(np.abs(acc).max(0) <= a + 1e-9)
    assert np.allclose(p[-1], q1, atol=1e-12)
    ratio = np.maximum(np.abs(vel).max(0) / v, np.abs(acc).max(0) / a)
    assert ratio.max() == pytest.approx(1.0, rel=1e-9)         # time-optimal for the straight line: a limit binds


def test_lin_time_counts_the_tool_rotation():
    v, a, v_rot = 100.0, 500.0, math.radians(90.0)             # mm/s, mm/s2, rad/s
    assert tl.lin_time(200.0, 0.0, v, a, v_rot) == pytest.approx(200 / v + v / a)
    turn = math.radians(180.0)                                 # a blade turn at one point: no translation
    rho = v / v_rot                                            # equivalent radius, mm
    assert tl.lin_time(0.0, turn, v, a, v_rot) == pytest.approx(tl.trapezoid_time(rho * turn, v, a), rel=1e-12)
    assert tl.lin_time(0.0, turn, v, a, v_rot) == pytest.approx(turn / v_rot + v_rot / (a * v_rot / v), rel=1e-12)
    assert tl.lin_time(0.0, turn, v, a, None) == 0.0           # rotation not limited: the old 0 s
    # rotation-limited: 10 mm with a 90 deg turn takes the rotation's time, not the translation's
    assert tl.lin_time(10.0, math.radians(90), v, a, v_rot) == pytest.approx(
        tl.trapezoid_time(rho * math.radians(90), v, a)) and tl.trapezoid_time(10.0, v, a) < tl.lin_time(
        10.0, math.radians(90), v, a, v_rot)
    assert tl.rotation_angle(np.eye(3), np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])) == pytest.approx(math.pi / 2)


def test_movej_time_uses_the_leading_joint():
    q0, q1 = np.zeros(6), np.array([0.2, -1.5, 0.3, 0.0, 0.1, 0.0])
    assert tl.movej_time(q0, q1, 1.05, 1.4) == pytest.approx(tl.trapezoid_time(1.5, 1.05, 1.4))


def test_quintic_peaks_and_shortest_time():
    t = np.linspace(0, 1, 200001)
    _, v, a = tl.quintic([0.0], [1.0], 1.0, t)
    assert v.max() == pytest.approx(15 / 8, rel=1e-9)
    assert np.abs(a).max() == pytest.approx(10 / math.sqrt(3), rel=1e-6)
    assert t[np.argmax(a[:, 0])] == pytest.approx(0.5 - math.sqrt(3) / 6, abs=1e-5)
    q0, q1 = np.zeros(6), np.array([0.5, 1.0, -0.7, 1.1, -0.4, 0.6])
    T = tl.quintic_time(q0, q1, VMAX, AMAX)
    want = max(max(15 * d / (8 * v), math.sqrt(10 * d / (math.sqrt(3) * a))) for d, v, a in zip(np.abs(q1), VMAX, AMAX))
    assert T == pytest.approx(want, rel=1e-12)
    t, p, v, a = numeric(lambda s: tl.quintic(q0, q1, T, s), T)
    assert np.allclose(p[0], q0) and np.allclose(p[-1], q1)
    assert np.allclose(v[[0, -1]], 0) and np.allclose(a[[0, -1]], 0)
    ratio = np.maximum(np.abs(v).max(axis=0) / VMAX, np.abs(a).max(axis=0) / AMAX)
    assert ratio.max() <= 1 + 1e-6 and ratio.max() > 1 - 1e-4                # inside the limits, and tight


def test_quintic_is_not_faster_than_the_trapezoid():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q0, q1 = rng.uniform(-2, 2, 6), rng.uniform(-2, 2, 6)
        assert tl.quintic_time(q0, q1, VMAX, AMAX) >= tl.trapezoid_sync(q0, q1, VMAX, AMAX).T - 1e-12


def test_path_times_are_cumulative_and_monotone():
    path = [np.zeros(6), np.full(6, 0.3), np.full(6, 0.3), np.array([1, 0, 0, 0, 0, 0.0])]
    for law in ("trapezoid", "quintic"):
        ts = tl.path_times(path, VMAX, AMAX, law)
        assert ts[0] == 0 and np.all(np.diff(ts) >= 0) and ts[2] == ts[1]
    with pytest.raises(ValueError, match="law"):
        tl.path_times(path, VMAX, AMAX, "s-curve")
