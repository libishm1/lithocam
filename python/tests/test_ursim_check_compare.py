# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""tools/ursim_check/run_check.compare on a synthetic trace (no simulator): a movel stop is judged by the TCP pose
(ruling on F2, 2026-12-06), a movej stop by the joints. Planted faults: a movel target shifted by more than its derived
tolerance, in position and in orientation separately, fails."""
import itertools
import math
import os
import sys

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "ursim_check"))
import run_check as rc  # noqa: E402

# the kinematics URSim 5.26.3 reports for the UR10e (record URSIM_UR10E_2026-12-06.md)
CFG = {"dh_a": [0, -0.6127, -0.57155, 0, 0, 0], "dh_d": [0.1807, 0, 0, 0.17415, 0.11985, 0.11655],
       "dh_alpha": [math.pi / 2, 0, 0, math.pi / 2, -math.pi / 2, 0], "dh_theta": [0.0] * 6,
       "joint_min_max_rad": [(-6.3355451848, 6.3355451848)] * 6}
TCP = rc.pose_T([0, 0, 0.27, 0, 0, 0])
Q0 = np.array([-0.112584, -1.729615, 2.311532, -2.152713, -1.570796, -1.683381])
Q1 = np.array([-0.112584, -1.686417, 2.347153, -2.231533, -1.570796, -1.683381])


def _pose(q):
    T = rc.fk(q, CFG, TCP)
    return np.r_[T[:3, 3], rc.R_to_rotvec(T[:3, :3])]


def _rows(end=Q1, q0=Q0, track=0.0):
    """movej to q0 (held), then an ease-out joint move to `end`, held: 2 ms samples as RTDE gives them. `track`:
    a joint tracking error reported on samples 20 to 29 only (away from every match)."""
    qs = [q0] * 50 + [q0 + (end - q0) * (1 - (1 - i / 200.0) ** 3) for i in range(1, 201)] + [end] * 100
    rows = []
    for k, q in enumerate(qs):
        p = _pose(q)
        tq = q + (track if 20 <= k < 30 else 0.0)
        rows.append({"timestamp": 0.002 * k, "actual_q": q, "target_q": tq, "actual_qd": np.zeros(6),
                     "actual_TCP_pose": p, "target_TCP_pose": _pose(tq)})
    return rows


def _text(movel):
    f = lambda v: ", ".join("{:.6f}".format(x) for x in v)  # noqa: E731
    return ("def t():\n  set_tcp(p[0.000000, 0.000000, 0.270000, 0.000000, 0.000000, 0.000000])\n"
            "  movej([{}], a=1.0, v=0.5000, r=0.0000)\n  {}\nend\n".format(f(Q0), movel))


def _movel_pose(p):
    return "movel(p[{}], a=0.5, v=0.0100, r=0.0000)  # q [{}]".format(", ".join("{:.6f}".format(x) for x in p),
                                                                    ", ".join("{:.6f}".format(x) for x in Q1))


def _judge(text, rows=None):
    return rc.compare(rc.parse_program(text), _rows() if rows is None else rows, CFG)["waypoints"]


def test_movel_joint_and_pose_targets_reached_and_judged_by_pose():
    for mv in ("movel([{}], a=0.5, v=0.1000, r=0.0000)".format(", ".join("{:.6f}".format(x) for x in Q1)),
               _movel_pose(_pose(Q1))):
        wp = _judge(_text(mv))
        assert [w["reached"] for w in wp] == [True, True]
        assert "judged_by" not in wp[0] and wp[0]["q_ok"]            # movej: joints, unchanged
        assert wp[1]["judged_by"] == "pose" and wp[1]["pos_ok"] and wp[1]["rot_ok"]
        assert wp[1]["q_dev_rad"] is not None                        # joint residual kept as information


@pytest.mark.parametrize("what", ["position", "orientation"])
def test_movel_target_shifted_beyond_the_derived_tolerance_fails(what):
    p = _pose(Q1)
    w = _judge(_text(_movel_pose(p)))[1]
    p2 = p.copy()
    if what == "position":
        p2[0] += w["tol_pos_m"] + 2e-6          # beyond the tolerance after the 6-decimal text
    else:
        k = int(np.argmax(np.abs(p[3:6]))) + 3   # along the rotation axis: the angle changes by the same amount
        p2[k] += w["tol_rot_rad"] + 2e-6
    w2 = _judge(_text(_movel_pose(p2)))[1]
    assert not w2["reached"]
    if what == "orientation":                   # the position alone still matches: orientation decides
        assert w2["pos_ok"] and not w2["rot_ok"]
    else:
        assert not w2["pos_ok"]


# ---------------------------------------------------------------- round 2 (audit ursim_fix_audit.md, finding 5)
F = lambda v: ", ".join("{:.6f}".format(x) for x in v)  # noqa: E731


def _wrist_flip(q):
    """The other wrist configuration of the same TCP pose: Newton on the pose error from the seed (q4 + pi, -q5,
    q6 + pi) (the UR wrist is not spherical, so the seed alone is not on the pose)."""
    T = rc.fk(q, CFG, TCP)
    f = np.array(q, float)
    f[3] += math.pi
    f[4] = -f[4]
    f[5] += math.pi
    for _ in range(50):
        Tf = rc.fk(f, CFG, TCP)
        err = np.r_[T[:3, 3] - Tf[:3, 3], rc._vee_small(T[:3, :3] @ Tf[:3, :3].T)]
        f = f + np.linalg.solve(rc.jac(f, CFG, TCP), err)
    return f


def test_movep_stop_in_another_configuration_fails_by_joints():          # U13: movep is judged by the joints
    flip = _wrist_flip(Q1)
    assert np.allclose(rc.fk(flip, CFG, TCP), rc.fk(Q1, CFG, TCP), atol=1e-12)
    assert np.max(np.abs(flip - Q1)) > 0.5                                # another configuration
    rows = _rows(end=flip)
    movep = "movep(p[{}], a=0.5, v=0.0100, r=0.0000)  # q [{}]".format(F(_pose(Q1)), F(Q1))
    w = _judge(_text(movep), rows)[1]
    assert "judged_by" not in w and not w["q_ok"] and not w["reached"]
    w = _judge(_text(_movel_pose(_pose(Q1))), rows)[1]                   # the same stop as a movel: pose only
    assert w["judged_by"] == "pose" and w["reached"] and not w["q_ok"]


@pytest.mark.parametrize("kind", ["movej", "movep"])
def test_joint_stop_shifted_beyond_its_tolerance_fails(kind):          # U16
    """Joint 6 turns the tool about its own axis: the TCP point stays, only the joint check sees it."""
    if kind == "movej":
        text = "def t():\n  set_tcp(p[0, 0, 0.27, 0, 0, 0])\n  movej([{}], a=1.0, v=0.5000, r=0.0000)\nend\n"
        text = text.format(F(Q1))
    else:
        text = _text("movep(p[{}], a=0.5, v=0.0100, r=0.0000)  # q [{}]".format(F(_pose(Q1)), F(Q1)))
    w = _judge(text)[-1]
    assert w["reached"] and w["q_ok"]
    end = Q1.copy()
    end[5] += w["tol_q_rad"] + 1e-6
    assert np.linalg.norm(rc.fk(end, CFG, TCP)[:3, 3] - rc.fk(Q1, CFG, TCP)[:3, 3]) < 1e-12   # TCP point unmoved
    w2 = _judge(text, _rows(end=end))[-1]
    assert not w2["q_ok"] and not w2["reached"]


def test_sample_step_term_is_half_the_larger_step():
    """The stop sample's in and out steps are both 2 urad (joint 6 runs down to the closest sample and back up):
    the step term is 0.5 x 2 urad, not 0.5 x 2 + 0.5 x 2. A stop 2 urad + ROUND off then fails."""
    a, d = 2e-6, rc.ROUND + 2e-6
    e6 = np.eye(6)[5]
    rows = _rows(end=Q1 + e6 * (d + 10 * a))
    t0 = rows[-1]["timestamp"]
    path = [d + a * k for k in range(9, -1, -1)] + [d + a * k for k in range(1, 10)]
    for k, off in enumerate(path, 1):
        q = Q1 + e6 * off
        p = _pose(q)
        rows.append({"timestamp": t0 + 0.002 * k, "actual_q": q, "target_q": q, "actual_qd": np.zeros(6),
                     "actual_TCP_pose": p, "target_TCP_pose": p})
    text = "def t():\n  set_tcp(p[0, 0, 0.27, 0, 0, 0])\n  movej([{}], a=1.0, v=0.5000, r=0.0000)\n  movej([{}], " \
           "a=1.0, v=0.5000, r=0.0000)\nend\n".format(F(Q0), F(Q1))
    w = _judge(text, rows)[1]
    assert w["q_dev_rad"] == pytest.approx(d, abs=1e-9)
    assert w["tol_q_rad"] == pytest.approx(rc.ROUND + 0.5 * a, abs=1e-9) and not w["q_ok"]


def test_movel_pose_with_a_wrong_q_note_fails():
    """`# q` must be the joints of the posted pose (audit finding 3): a 0.5 rad wrong note fails."""
    q = Q1.copy()
    q[0] += 0.5
    w = _judge(_text("movel(p[{}], a=0.5, v=0.0100, r=0.0000)  # q [{}]".format(F(_pose(Q1)), F(q))))[1]
    assert w["q_note_ok"] is False and not w["reached"]
    assert _judge(_text(_movel_pose(_pose(Q1))))[1]["q_note_ok"] is True


def test_tolerances_are_the_exact_box_bounds_with_local_tracking():
    """At rest with zero tracking at the match: movej tol = ROUND exactly; a movel to joints: position and
    orientation tolerances = max over the 64 corners of |J s| ROUND. A tracking error during the move (not at the
    match) does not enter."""
    text = _text("movel([{}], a=0.5, v=0.1000, r=0.0000)".format(F(Q1)))
    w = _judge(text, _rows(track=1e-3))
    assert w[0]["tol_q_rad"] == rc.ROUND and w[0]["reached"]
    J = rc.jac(Q1, CFG, TCP)
    corners = [np.array(s) for s in itertools.product((-1.0, 1.0), repeat=6)]
    # + half the last arrival step at the matched sample (the ease-out ends with steps of a few nm / nrad)
    assert w[1]["tol_pos_m"] == pytest.approx(max(np.linalg.norm(J[:3] @ s) for s in corners) * rc.ROUND, abs=5e-9)
    assert w[1]["tol_rot_rad"] == pytest.approx(max(np.linalg.norm(J[3:] @ s) for s in corners) * rc.ROUND, abs=5e-9)
    assert w[1]["tol_pos_m"] < np.sum(np.abs(J[:3]), axis=1).max() * rc.ROUND * math.sqrt(3)   # tighter than before


# ---------------------------------------------------------------- round 3 (audit ursim_round2_audit.md)
def test_wrong_q_note_in_joint_6_only_fails_on_orientation():               # M28
    """Joint 6 turns the tool about its axis: the note's TCP point is right, only its orientation is wrong."""
    q = Q1.copy()
    q[5] += 1e-3
    w = _judge(_text("movel(p[{}], a=0.5, v=0.0100, r=0.0000)  # q [{}]".format(F(_pose(Q1)), F(q))))[1]
    assert np.linalg.norm(rc.fk(q, CFG, TCP)[:3, 3] - rc.fk(Q1, CFG, TCP)[:3, 3]) < 1e-12
    assert w["q_note_ok"] is False and not w["reached"]


def test_pose_targets_use_the_exact_rounding_bounds():                      # M29, M30
    """movel(p) orientation tolerance = the largest rotation over the 8 corners of the rotation-vector rounding box;
    movep joint tolerance = the largest joint change over the 64 corners of the pose rounding box (pseudo-inverse);
    plus half the last arrival step (a few nm / nrad at the end of the ease-out)."""
    p = _pose(Q1)
    v = [float("{:.6f}".format(x)) for x in p[3:6]]
    R0 = rc.rotvec_to_R(v)
    rot = [rc._vee_small(rc.rotvec_to_R(np.array(v) + np.array(s) * rc.ROUND) @ R0.T)
           for s in itertools.product((-1.0, 1.0), repeat=3)]
    r_exact = max(np.linalg.norm(x) for x in rot) * 1.0
    assert r_exact < rc.ROUND * math.sqrt(3) - 1e-7                         # tighter than the plain box norm
    w = _judge(_text(_movel_pose(p)))[1]
    assert w["tol_rot_rad"] == pytest.approx(r_exact, abs=5e-9)
    Ji = np.linalg.pinv(rc.jac(Q1, CFG, TCP))
    q_exact = max(float(np.max(np.abs(Ji @ np.r_[np.array(sp) * rc.ROUND, x])))
                  for sp in itertools.product((-1.0, 1.0), repeat=3) for x in rot)
    assert q_exact < float(np.max(np.abs(Ji) @ np.full(6, rc.ROUND))) - 1e-8    # tighter than the row sums
    movep = "movep(p[{}], a=0.5, v=0.0100, r=0.0000)  # q [{}]".format(F(p), F(Q1))
    w = _judge(_text(movep))[1]
    assert w["tol_q_rad"] == pytest.approx(q_exact, abs=5e-9)


@pytest.mark.parametrize("da", [1e-6, -1e-6, 1e-5, -2e-6])
def test_r_to_rotvec_near_pi_is_exact_to_rounding(da):
    k = np.array([0.69512469, -0.49392734, -0.52233843])
    k /= np.linalg.norm(k)
    R = rc.rotvec_to_R(k * (math.pi + da))
    assert rc.rot_angle(rc.rotvec_to_R(rc.R_to_rotvec(R)), R) < 1e-14


def test_movel_stop_before_an_axis_6_spin_is_matched_on_its_own_orientation():
    """URSim UR20 run of 2026-12-07 (joints program): a movel stop followed by a move that turns only axis 6 (TCP on the
    flange axis: the position stays) was matched to a sample of the spin by position alone and failed by 0.9 rad. The
    window's sample nearest the target orientation is the match. Planted: the held stop samples 1e-9 m off in x (within
    the tolerance), the spin samples exact, so position alone picks a spin sample."""
    spin = Q1.copy()
    spin[5] += 1.5
    rows = _rows()
    for r in rows[-101:]:                      # the ramp's last sample (exactly Q1) and the hold
        r["actual_TCP_pose"] = np.r_[r["actual_TCP_pose"][:3] + [1e-9, 0, 0], r["actual_TCP_pose"][3:]]
        r["target_TCP_pose"] = r["actual_TCP_pose"]
    k0 = len(rows)
    for i in range(1, 201):
        q = Q1 + (spin - Q1) * (i / 200.0)
        p = _pose(q)
        rows.append({"timestamp": 0.002 * (k0 + i - 1), "actual_q": q, "target_q": q, "actual_qd": np.zeros(6),
                     "actual_TCP_pose": p, "target_TCP_pose": p})
    text = _text("movel([{}], a=0.5, v=0.1000, r=0.0000)\n  movej([{}], a=1.0, v=0.5000, r=0.0000)".format(F(Q1), F(spin)))
    wp = _judge(text, rows)
    assert [w["reached"] for w in wp] == [True, True, True]
    assert wp[1]["rot_dev_rad"] < 1e-6 and wp[1]["sample"] < k0