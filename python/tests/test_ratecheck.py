# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Joint-rate check after planning (lithocam.ratecheck): a linear move through the UR10e wrist singularity at
100 mm/s exceeds the joint limits; the check slows it down locally and leaves the path unchanged; the same line at
10 mm/s is inside the limits and is not touched."""
import math

import numpy as np
import pytest

from lithocam import ratecheck as rc
from lithocam import timelaw as tl
from lithocam.post import rotvec


def _rot(w):
    a = float(np.linalg.norm(w))
    if a < 1e-15:
        return np.eye(3)
    k = np.asarray(w) / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _trap_s(L, v, a, n):
    """Arc length and time of n+1 samples equally spaced over L on a rest-to-rest trapezoid (v, a)."""
    s = np.linspace(0.0, L, n + 1)
    ta, sa = v / a, 0.5 * v * v / a
    if L < 2 * sa:
        vp = math.sqrt(a * L)
        tp = vp / a
        t = np.where(s <= L / 2, np.sqrt(2 * s / a), 2 * tp - np.sqrt(np.maximum(0.0, 2 * (L - s) / a)))
    else:
        t = np.where(s <= sa, np.sqrt(2 * s / a),
                     np.where(s <= L - sa, ta + (s - sa) / v,
                              ta + (L - 2 * sa) / v + ta - np.sqrt(np.maximum(0.0, 2 * (L - s) / a))))
    return s, t


@pytest.fixture(scope="module")
def wrist_line():
    """The Pilz comparison's wrist test: the line between the UR10e poses at q5 = +0.10 and -0.10 rad, sampled every
    5 mm (lithocam's disc sample spacing), each sample by closed-form IK nearest the previous one."""
    from lithocam.studio.kinematics import load_urdf
    rb = load_urdf(rc.CELLS / "ur10e.urdf")
    qa = np.array([0.0, -1.2, 1.5, -1.87, 0.10, 0.0])
    qb = np.array([0.35, -1.2, 1.5, -1.87, -0.10, 0.0])
    Ta, Tb = rb.tcp(qa), rb.tcp(qb)
    L = float(np.linalg.norm(Tb[:3, 3] - Ta[:3, 3])) * 1000.0
    n = int(math.ceil(L / 5.0))
    w = rotvec(Ta[:3, :3].T @ Tb[:3, :3])
    Q = [qa]
    for f in np.linspace(0, 1, n + 1)[1:]:
        T = np.eye(4)
        T[:3, 3] = Ta[:3, 3] + f * (Tb[:3, 3] - Ta[:3, 3])
        T[:3, :3] = Ta[:3, :3] @ _rot(f * w)
        q, ok = rb.solve_pose(T, Q[-1])
        assert ok
        Q.append(q)
    return np.asarray(Q), L, n


def test_limits_from_the_urdf_and_the_marked_example():
    lim = rc.robot_limits("ur10e")
    assert lim.names[0] == "shoulder_pan_joint" and len(lim.names) == 6
    assert np.allclose(lim.velocity, [2.094395, 2.094395, 3.141593, 3.141593, 3.141593, 3.141593])
    assert lim.example and "example" in lim.acceleration_source and np.all(lim.acceleration == 3.0)
    given = rc.robot_limits("kr120", acceleration=[2.0] * 6)
    # A6 284 deg/s: the KUKA KR 120 R2500 pro value (cells/maker_data.json); 615 deg/s (10.733775) until 2026-11-25
    assert not given.example and given.velocity[5] == pytest.approx(4.956735)
    with pytest.raises(ValueError, match="acceleration"):
        rc.limits_from_urdf(rc.CELLS / "ur10e.urdf")          # no acceleration in the URDF and none given


def test_singular_lin_at_100_mm_s_is_slowed_locally_into_the_limits(wrist_line):
    Q, L, n = wrist_line
    lim = rc.robot_limits("ur10e")
    _, t = _trap_s(L, 100.0, 500.0, n)                        # the estimator's law: one Cartesian trapezoid
    vr, ar = rc.ratios(Q, t, lim.velocity, lim.acceleration)
    assert vr.max() > 1.0 and ar.max() > 1.0                  # the planned law breaks both limits (Pilz refuses it)
    rep = rc.slow_down(Q, t, lim)
    assert rep.converged and rep.ok_after and not rep.ok_before
    vr2, ar2 = rc.ratios(Q, rep.t, lim.velocity, lim.acceleration)
    assert vr2.max() <= 1 + 1e-6 and ar2.max() <= 1 + 1e-6    # now within the limits, same joint samples
    assert np.all(np.diff(rep.t) >= np.diff(t) - 1e-12)       # time only stretched
    # local: the slowdown sits around the singular point (smallest |sin q5|), the ends of the line keep their speed
    k_sing = int(np.argmin(np.abs(np.sin(Q[:, 4]))))
    assert len(rep.spans) == 1 and rep.spans[0].first <= k_sing <= rep.spans[0].last + 1
    slowed = np.flatnonzero(np.diff(rep.t) > np.diff(t) * (1 + 1e-9))
    assert len(slowed) < n and np.allclose(np.diff(rep.t)[:3], np.diff(t)[:3])
    assert rep.added_s > 0 and "example" in rep.summary()
    assert any(s.joint in ("wrist_1_joint", "wrist_2_joint", "wrist_3_joint", "shoulder_pan_joint") for s in rep.spans)


def test_the_same_line_at_10_mm_s_is_untouched(wrist_line):
    Q, L, n = wrist_line
    lim = rc.robot_limits("ur10e")
    _, t = _trap_s(L, 10.0, 500.0, n)
    rep = rc.slow_down(Q, t, lim)
    assert rep.ok_before and not rep.spans and np.allclose(rep.t, t)


def test_check_records_lowers_the_speed_of_the_moves_near_the_singularity(wrist_line):
    """The hook for an expanded program: the records of the wrist line at 100 mm/s get a lower "v" on the slowed
    moves only; at 10 mm/s nothing changes."""
    from lithocam import estimate as EST
    from lithocam.post import Rec
    from lithocam.studio.kinematics import load_urdf
    Q, L, n = wrist_line
    rb = load_urdf(rc.CELLS / "ur10e.urdf")
    lim = rc.robot_limits("ur10e")
    for v, slowed in ((100.0, True), (10.0, False)):
        recs = [Rec("movej", {"q": Q[0].tolist(), "pose": rb.tcp(Q[0]).tolist()})]
        recs += [Rec("movel", {"q": q.tolist(), "pose": rb.tcp(q).tolist(), "v": v}) for q in Q[1:]]
        new, reps = rc.check_records(recs, lim, EST.Limits(linear_accel=0.5))
        changed = [k for k, (a, b) in enumerate(zip(recs, new)) if a.data.get("v") != b.data.get("v")]
        assert bool(changed) == slowed and len(reps) == int(slowed)
        if slowed:
            k_sing = int(np.argmin(np.abs(np.sin(Q[:, 4]))))
            assert min(changed) <= k_sing <= max(changed) and len(changed) < n // 2
            assert all(new[k].data["v"] < v for k in changed) and recs[changed[0]].data["v"] == v
            assert EST.estimate(new).seconds > EST.estimate(recs).seconds


def test_slow_down_on_a_closed_form_case():
    """One joint, constant 2 rad/s steps against vmax 1: the time doubles exactly; the acceleration at the ends of
    a sudden start is spread by stretching the neighbouring steps."""
    Q = np.c_[np.linspace(0.0, 1.0, 11)]
    t = np.linspace(0.0, 0.5, 11)
    rep = rc.slow_down(Q, t, [1.0], [1e9])
    assert rep.t[-1] == pytest.approx(1.0) and len(rep.spans) == 1 and rep.spans[0].limit == "velocity"
    assert rep.spans[0].stretch == pytest.approx(2.0) and rep.spans[0].ratio == pytest.approx(2.0)
    # a rest-to-rest PTP from the phase-synchronised law is inside its own limits: nothing to slow
    st = tl.trapezoid_sync(np.zeros(6), np.array([0.5, 1.0, -0.7, 1.1, -0.4, 0.6]), np.full(6, 1.0), np.full(6, 2.0))
    tt = np.linspace(0.0, st.T, 400)
    qq, _, _ = st(tt)
    rep2 = rc.slow_down(qq, tt, np.full(6, 1.0), np.full(6, 2.0 * 1.01))   # 1 % for the finite differences
    assert not rep2.spans
