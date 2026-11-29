# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""UR10e with the controller's calibration (lithocam.urcal) against a synthetic calibration file and a synthetic
logged TCP set. The set is made by a separate textbook DH product written here, standing in for the controller."""
import math
from pathlib import Path

import numpy as np
import pytest

from lithocam import post, urcal
from lithocam.studio import kinematics as K

ROOT = Path(__file__).resolve().parents[2]
CONF = ROOT / "examples" / "data" / "ur10e_calibration_synthetic.conf"
URDF = ROOT / "cells" / "ur10e.urdf"
CTRL_BASE = np.diag([-1.0, -1.0, 1.0, 1.0])      # studio base_link -> controller base (program.CONTROLLER_BASE)

URCONTROL_DH = """[DH]
a = [0.0, -0.6127, -0.57155, 0.0, 0.0, 0.0]
d = [0.1807, 0.0, 0.0, 0.17415, 0.11985, 0.11655]
alpha = [1.570796327, 0, 0, 1.570796327, -1.570796327, 0]
q_home_offset = [0, -1.570796327, 0, -1.570796327, 0, 0]
joint_direction = [1, 1, -1, 1, 1, 1]
"""


def textbook_fk(q, a, d, alpha, theta, tcp):
    """Standard DH, the closed 4x4 per joint."""
    T = np.eye(4)
    for i in range(6):
        th, al = theta[i] + q[i], alpha[i]
        A = np.array([[math.cos(th), -math.sin(th) * math.cos(al), math.sin(th) * math.sin(al), a[i] * math.cos(th)],
                      [math.sin(th), math.cos(th) * math.cos(al), -math.cos(th) * math.sin(al), a[i] * math.sin(th)],
                      [0, math.sin(al), math.cos(al), d[i]], [0, 0, 0, 1]])
        T = T @ A
    return T @ tcp


def logged_set(n=200, seed=0):
    """Synthetic 'controller log': joints and the TCP pose the calibrated controller reports for them."""
    text = CONF.read_text()
    dl = urcal.parse_deltas(text)
    nom = urcal.UR10E_DH
    a = np.add(nom["a"], dl["delta_a"])
    d = np.add(nom["d"], dl["delta_d"])
    al = np.add(nom["alpha"], dl["delta_alpha"])
    th = np.asarray(dl["delta_theta"])
    rng = np.random.default_rng(seed)
    Q = rng.uniform(-math.pi, math.pi, (n, 6))
    Q[:, 2] = rng.uniform(-2.6, 2.6, n)
    tcp = np.eye(4)
    tcp[:3, 3] = [0.0, 0.0, 0.25]
    return Q, np.array([textbook_fk(q, a, d, al, th, tcp) for q in Q]), tcp


def test_parse_the_synthetic_conf_and_urcontrol_dh():
    cal = urcal.read_calibration(CONF)
    assert not cal.is_nominal and len(cal.deltas["delta_d"]) == 6
    assert cal.deltas["delta_d"][1] == pytest.approx(0.0412)
    dh = urcal.parse_urcontrol_dh(URCONTROL_DH)
    assert np.allclose(dh.a, urcal.UR10E_DH["a"]) and np.allclose(dh.alpha, urcal.UR10E_DH["alpha"], atol=1e-9)
    with pytest.raises(ValueError, match="delta_a"):
        urcal.parse_deltas("[mounting]\ndelta_theta = [0,0,0,0,0,0]\n")
    assert urcal.Calibration.from_text("", URCONTROL_DH).is_nominal       # URSim ships no calibration.conf


def test_nominal_chain_is_the_studio_urdf():
    rob = K.load_urdf(URDF)
    nom = urcal.Calibration()
    for q in np.random.default_rng(1).uniform(-3, 3, (20, 6)):
        assert np.allclose(CTRL_BASE @ rob.link_transforms(q)["tool0"], nom.fk(q), atol=1e-12)


def test_calibrated_fk_matches_the_logged_tcp_and_nominal_misses_by_mm():
    Q, logged, tcp = logged_set()
    cal, nom = urcal.read_calibration(CONF), urcal.Calibration()
    e_cal = np.array([np.linalg.norm(cal.fk(q, tcp)[:3, 3] - L[:3, 3]) for q, L in zip(Q, logged)]) * 1000
    e_nom = np.array([np.linalg.norm(nom.fk(q, tcp)[:3, 3] - L[:3, 3]) for q, L in zip(Q, logged)]) * 1000
    r_cal = max(np.linalg.norm(K.rotation_error(cal.fk(q, tcp)[:3, :3], L[:3, :3])) for q, L in zip(Q, logged))
    assert e_cal.max() < 1e-6 and r_cal < 1e-9                  # mm, rad: the same chain
    assert 1.0 < e_nom.mean() < 3.0 and e_nom.max() > 2.5        # nominal is mm off (cell: 2.17 mean, 2.81 max)


def test_studio_model_with_the_calibration_matches_the_log():
    Q, logged, tcp = logged_set(60, seed=2)
    rob = urcal.read_calibration(CONF).apply_to_robot(K.load_urdf(URDF))
    rob.tcp_offset = tcp
    err = [np.linalg.norm((CTRL_BASE @ rob.tcp(q))[:3, 3] - L[:3, 3]) for q, L in zip(Q, logged)]
    assert max(err) * 1000 < 1e-6
    # the copy keeps the original nominal
    nom = K.load_urdf(URDF)
    nom.tcp_offset = tcp
    assert max(np.linalg.norm((CTRL_BASE @ nom.tcp(q))[:3, 3] - L[:3, 3]) for q, L in zip(Q, logged)) > 1e-3


def test_correct_puts_the_calibrated_flange_on_the_nominal_plan():
    cal, nom = urcal.read_calibration(CONF), urcal.Calibration()
    for q in np.random.default_rng(4).uniform(-2.5, 2.5, (25, 6)):
        if abs(math.sin(q[4])) < 0.2 or abs(math.sin(q[2])) < 0.2:
            continue                                             # keep away from wrist and elbow singularities
        qc = cal.correct(q)
        assert np.linalg.norm(cal.fk(qc)[:3, 3] - nom.fk(q)[:3, 3]) < 1e-9
        assert np.linalg.norm(K.rotation_error(cal.fk(qc)[:3, :3], nom.fk(q)[:3, :3])) < 1e-9
        assert np.max(np.abs(qc - q)) < 0.1      # same branch; tens of mrad near the shoulder singularity


def test_ros_kinematics_keeps_the_chain_and_round_trips():
    cal = urcal.read_calibration(CONF)
    kin = cal.ros_kinematics()
    assert set(kin) == set(urcal.LINK_NAMES)
    assert kin["upper_arm"]["roll"] == pytest.approx(math.pi / 2, abs=1e-2)   # the shoulder's quarter turn
    for q in np.random.default_rng(6).uniform(-3, 3, (10, 6)):
        T = np.eye(4)
        for i, n in enumerate(urcal.LINK_NAMES):
            e = kin[n]
            M = np.eye(4)
            M[:3, :3] = urcal._rpy_matrix(e["roll"], e["pitch"], e["yaw"])
            M[:3, 3] = (e["x"], e["y"], e["z"])
            T = T @ M @ urcal._rz(q[i])
        assert np.allclose(T, cal.fk(q), atol=1e-12)
    # the shoulder and elbow d offsets moved into the link lengths
    assert abs(kin["upper_arm"]["z"]) < 1e-9 and abs(kin["forearm"]["z"]) < 1e-9


def test_rpy_extraction_avoids_the_pi_pi_pi_form():
    R = urcal._rx(math.pi / 2)[:3, :3] @ urcal._rz(math.pi)[:3, :3]
    r, p, y = urcal.matrix_to_urdf_rpy(R)
    assert np.allclose(urcal._rpy_matrix(r, p, y), R, atol=1e-12) and abs(p) <= math.pi / 2


def test_post_with_a_calibration_file_corrects_the_joint_targets():
    q = [0.2, -1.3, 1.5, -1.6, -1.5, 0.4]
    recs = [post.Rec("start", {"name": "t"}), post.Rec("movej", {"q": q}),
            post.Rec("movel", {"q": [0.25, -1.3, 1.5, -1.6, -1.5, 0.4]}), post.Rec("end")]
    plain = post.joint_targets(post.write(recs, "urscript"), "urscript")
    calib = post.joint_targets(post.write(recs, "urscript", calibration=str(CONF)), "urscript")
    assert np.allclose(plain[0], q, atol=1e-6)
    cal, nom = urcal.read_calibration(CONF), urcal.Calibration()
    assert np.linalg.norm(cal.fk(calib[0])[:3, 3] - nom.fk(q)[:3, 3]) < 1e-5     # 6-decimal program text
    assert np.linalg.norm(cal.fk(plain[0])[:3, 3] - nom.fk(q)[:3, 3]) > 1e-3
