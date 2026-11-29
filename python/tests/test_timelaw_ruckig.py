# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.timelaw against Ruckig (Berscheid and Kroeger 2021, MIT) as an independent oracle.

Ruckig is a test-only dependency (`pip install lithocam[test]`), not vendored. Only its local, offline calculation is
used: Ruckig(dofs, delta_time), InputParameter, Trajectory. Intermediate waypoints are NOT used (`make_input` asserts
that none are set), because those are the one feature that calls Ruckig's cloud API. Nothing here touches the network.

timelaw is rest to rest and has no jerk-limited law, so the comparisons are:
  * jerk-free limit: Ruckig with a huge j_max must reproduce the trapezoid duration (tolerance: the jerk ramps add
    about a / j_max per phase, so 40 a / j_max plus 1e-9 s of solver slack).
  * finite jerk: Ruckig's duration is at least the trapezoid's (the trapezoid is an optimistic lower bound).
  * synchronised joints: Ruckig synchronises in time only, so it may leave the straight line and is never slower than
    lithocam's phase-synchronised straight-line trapezoid.
  * quintic: it is a feasible profile with a known peak jerk, so Ruckig given that jerk cannot be slower.
Nonzero boundary velocities are not supported by timelaw, so they are not compared.
"""
import numpy as np
import pytest

ruckig = pytest.importorskip("ruckig")

from lithocam import timelaw as tl  # noqa: E402

J_FREE = 1e9            # rad/s^3: the jerk-free limit
DT = 1e-3               # Ruckig control period; the offline calculation only needs it to construct the object
N_CASES = 200


def make_input(q0, q1, v, a, j):
    q0, q1 = np.atleast_1d(np.asarray(q0, float)), np.atleast_1d(np.asarray(q1, float))
    n = len(q0)
    inp = ruckig.InputParameter(n)
    inp.current_position = list(q0)
    inp.target_position = list(q1)
    inp.max_velocity = list(np.broadcast_to(np.asarray(v, float), (n,)))
    inp.max_acceleration = list(np.broadcast_to(np.asarray(a, float), (n,)))
    inp.max_jerk = list(np.broadcast_to(np.asarray(j, float), (n,)))
    # offline only: no intermediate waypoints, which would call Ruckig's cloud API
    assert not getattr(inp, "intermediate_positions", None)
    return inp


def ruckig_traj(q0, q1, v, a, j):
    n = len(np.atleast_1d(q0))
    traj = ruckig.Trajectory(n)
    res = ruckig.Ruckig(n, DT).calculate(make_input(q0, q1, v, a, j), traj)
    assert res in (ruckig.Result.Working, ruckig.Result.Finished), res
    return traj


def ruckig_T(q0, q1, v, a, j):
    return ruckig_traj(q0, q1, v, a, j).duration


def sample_ruckig(traj, n=400):
    t = np.linspace(0.0, traj.duration, n)
    out = [traj.at_time(float(x)) for x in t]
    return (t,) + tuple(np.array([o[k] for o in out]) for k in range(3))


def single_cases(seed=11, n=N_CASES):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        v = 10 ** rng.uniform(-1, 1)
        a = 10 ** rng.uniform(-1, 1.3)
        D = 10 ** rng.uniform(-3, 1.5) * rng.choice([-1, 1])
        out.append((D, v, a))
    # edges: tiny moves that never reach v_max, the triangle/trapezoid switch (v^2/a = 0.5), and a long cruise
    out += [(1e-6, 1.0, 2.0), (-1e-4, 3.0, 5.0), (0.5, 1.0, 2.0), (-0.5, 1.0, 2.0), (500.0, 1.0, 2.0)]
    return out


def multi_cases(seed=23, n=N_CASES):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append((rng.uniform(-2, 2, 6), rng.uniform(-2, 2, 6), rng.uniform(0.5, 3.5, 6), rng.uniform(1.0, 8.0, 6)))
    q0 = np.zeros(6)
    v, a = np.full(6, 1.5), np.full(6, 4.0)
    out += [
        (q0, np.array([1e-4, -2e-4, 0, 3e-5, 0, 1e-4]), v, a),                    # tiny: no axis reaches v_max
        (q0, np.array([0.8, 0, 0, -0.5, 0, 0.0]), v, a),                          # zero-distance axes
        (q0, np.array([2.0, 0.01, -0.02, 0.0, 0.015, -0.01]), v, a),               # one dominant axis
        (q0, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 3.0]), v, a),                     # a single moving axis
    ]
    return out


def jerk_free_tol(a):
    return 40 * a / J_FREE + 1e-9


def test_single_dof_jerk_free_limit_matches_trapezoid():
    worst = 0.0
    for D, v, a in single_cases():
        T_l = tl.trapezoid(0.0, D, v, a).T
        T_r = ruckig_T([0.0], [D], v, a, J_FREE)
        worst = max(worst, abs(T_r - T_l))
        assert T_r == pytest.approx(T_l, abs=jerk_free_tol(a)), (D, v, a, T_l, T_r)
    assert worst < 1e-6


def test_single_dof_finite_jerk_is_never_faster_than_the_trapezoid():
    rng = np.random.default_rng(5)
    for D, v, a in single_cases(seed=12):
        j = a * 10 ** rng.uniform(0, 2)                   # j_max from 1x to 100x a_max per second
        T_l = tl.trapezoid_time(D, v, a)
        T_r = ruckig_T([0.0], [D], v, a, j)
        assert T_r >= T_l - 1e-6, (D, v, a, j, T_l, T_r)


def test_single_dof_finite_jerk_gap_scale_for_cruising_moves():
    # For a move that reaches v_max, jerk-limiting adds about a / j to the acceleration ramps (measured bound 3 a / j).
    rng = np.random.default_rng(6)
    for _ in range(N_CASES):
        v, a = 10 ** rng.uniform(-0.5, 0.5), 10 ** rng.uniform(-0.5, 1)
        D = (v * v / a) * 10 ** rng.uniform(0.1, 1.5)
        j = a * 10 ** rng.uniform(0.3, 2)
        gap = ruckig_T([0.0], [D], v, a, j) - tl.trapezoid_time(D, v, a)
        assert -1e-6 <= gap <= 3 * a / j + 1e-6, (D, v, a, j, gap)


def test_quintic_single_dof_is_not_faster_than_ruckig_at_its_own_peak_jerk():
    for D, v, a in single_cases(seed=14):
        D = abs(D)
        T_q = tl.quintic_time([0.0], [D], [v], [a])
        j_peak = 60.0 * D / T_q ** 3                      # the quintic's peak jerk, at tau = 0 and 1
        T_r = ruckig_T([0.0], [D], v, a, j_peak)
        assert T_r <= T_q * (1 + 1e-6) + 1e-9, (D, v, a, T_q, T_r)


def check_sync_case(q0, q1, v, a):
    st = tl.trapezoid_sync(q0, q1, v, a)
    traj = ruckig_traj(q0, q1, v, a, J_FREE)
    T_r = traj.duration
    # Ruckig time-synchronises independent profiles: its duration is the slowest axis's own trapezoid time
    T_alone = max(tl.trapezoid_time(d, vi, ai) for d, vi, ai in zip(np.abs(np.asarray(q1) - q0), v, a))
    assert T_r == pytest.approx(T_alone, abs=1e-5 * max(1.0, T_alone) + 1e-6)
    # lithocam keeps the straight line, so it can only be as fast or slower
    assert st.T >= T_r - 1e-5 * max(1.0, T_r) - 1e-6, (st.T, T_r)
    if st.T > 0:
        p, vel, acc = st(np.linspace(0, st.T, 2001))
        assert np.all(np.abs(vel).max(0) <= v * (1 + 1e-9) + 1e-12)
        assert np.all(np.abs(acc).max(0) <= a * (1 + 1e-9) + 1e-12)
        assert np.allclose(p[-1], q1, atol=1e-9)
    if T_r > 0:
        _, pr, vr, ar = sample_ruckig(traj)
        assert np.all(np.abs(vr).max(0) <= v * (1 + 1e-6) + 1e-6)
        assert np.all(np.abs(ar).max(0) <= a * (1 + 1e-6) + 1e-6)
        assert np.allclose(pr[-1], q1, atol=1e-6)
    return st.T, T_r


def test_multi_dof_synchronised_against_ruckig_seeded():
    ratios = []
    for q0, q1, v, a in multi_cases():
        T_l, T_r = check_sync_case(q0, q1, v, a)
        if T_r > 1e-6:
            ratios.append(T_l / T_r)
    assert min(ratios) >= 1 - 1e-4
    assert max(ratios) > 1.0            # the straight-line price is real in this set


@pytest.mark.parametrize("idx", [-4, -3, -2, -1])
def test_multi_dof_edge_cases(idx):
    q0, q1, v, a = multi_cases()[idx]
    check_sync_case(q0, q1, v, a)


def test_multi_dof_all_zero_move():
    q = np.full(6, 0.3)
    assert tl.trapezoid_sync(q, q, 1.0, 1.0).T == 0.0
    assert ruckig_T(q, q, np.full(6, 1.0), np.full(6, 1.0), J_FREE) == pytest.approx(0.0, abs=1e-9)


def test_multi_dof_finite_jerk_is_never_faster_than_the_slowest_axis_alone():
    rng = np.random.default_rng(31)
    for q0, q1, v, a in multi_cases(seed=24, n=60):
        j = a * 10 ** rng.uniform(0.5, 2, 6)
        T_alone = max(tl.trapezoid_time(d, vi, ai) for d, vi, ai in zip(np.abs(q1 - q0), v, a))
        assert ruckig_T(q0, q1, v, a, j) >= T_alone - 1e-6


def test_multi_dof_quintic_is_feasible_so_ruckig_is_not_slower():
    for q0, q1, v, a in multi_cases(seed=25, n=60):
        T_q = tl.quintic_time(q0, q1, v, a)
        if T_q < 1e-6:
            continue
        j = np.maximum(60.0 * np.abs(q1 - q0) / T_q ** 3, 1e-6)
        assert ruckig_T(q0, q1, v, a, j) <= T_q * (1 + 1e-6) + 1e-9
