# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from UR-10e_RG6_stacking_ROS2_wsl_gh and robot_ws (same author), relicensed under Apache-2.0 by the author.
"""UR10e kinematics with the controller's own calibration.

Every Universal Robots arm is calibrated at the factory. The controller keeps the result as offsets ("deltas") to
the nominal Denavit-Hartenberg (DH) parameters in `calibration.conf` (section `[mounting]`, arrays `delta_theta`,
`delta_a`, `delta_d`, `delta_alpha`, six values each), and it computes the tool pose from the calibrated chain. A
program planned on the nominal model therefore puts the tool a few millimetres from where the planner thinks it
is: on the author's UR10e cell, nominal forward kinematics missed the controller's logged TCP by 2.17 mm on average
(2.81 mm at most), while the chain built from the cabinet's calibration matched it to 0.003 mm (simulation replay
of logged runs; robot_ws/sim/VERIFICATION_SIM.md). The cell's own calibration file is site data and is not shipped;
`examples/data/ur10e_calibration_synthetic.conf` is a made-up file in the same format.

The chain (standard DH, Denavit and Hartenberg 1955, doi:10.1115/1.4011045), joint i from 0 to 5:

    T = prod_i Rz(theta_i + q_i) Tz(d_i) Tx(a_i) Rx(alpha_i),   p_i = nominal_i + delta_i

from the controller base frame to the flange (the tool frame with a zero TCP). The nominal UR10e table is the one
URSim's `urcontrol.conf` `[DH]` section holds (a, d, alpha), which the ROS `ur_calibration` package also uses.

What this module gives:

- `read_calibration(path)` / `Calibration.from_text`: the deltas of a `calibration.conf`; `Calibration.fk(q)`.
- `Calibration.correct(q)`: joints for the calibrated arm that put the flange where the nominal model puts it at
  q (Newton on the calibrated chain from q). Applied to every joint target of a program planned on the nominal
  model (`calibrated_records`, and `post.write(..., calibration=cal)`), the real arm reaches the planned poses.
- `Calibration.apply_to_robot(robot)`: the studio's UR10e model (studio.kinematics.Robot, from cells/ur10e.urdf)
  with its joint origins replaced by the calibrated chain, so the studio plans on the calibrated arm.
- `Calibration.ros_kinematics()`: the per-link `kinematics` dictionary in the format of the ROS `ur_calibration`
  output (x, y, z, roll, pitch, yaw per link), with the chain correction of `ur_calibration` (axes 1 and 2) and a
  ZYX extraction that round-trips (the upstream Euler extraction can return (pi, pi, pi) for 180-degree rotations).

Port note: the stacking repository's `apply_calibration_quaternion.py` lists the nominal a and alpha one joint
late (alpha pi/2 on joint 1 instead of joint 0, a2 on joint 2): its upper-arm link comes out without the pi/2 roll
and its forearm offset is unphysical. This port uses the controller's table (urcontrol.conf [DH]) instead.
"""
from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

# URSim e-Series urcontrol.conf.UR10 (UR10e) [DH] section, and the ROS ur_calibration UR10e table
UR10E_DH = {"a": [0.0, -0.6127, -0.57155, 0.0, 0.0, 0.0],
            "d": [0.1807, 0.0, 0.0, 0.17415, 0.11985, 0.11655],
            "alpha": [math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0],
            "theta": [0.0] * 6}
# UR20 and UR30: Universal_Robots_ROS2_Description 0eb1a86 config/<robot>/default_kinematics.yaml (d1 line 5, a2
# line 17, a3 line 24, d4 line 26, d5 line 32, d6 line 39), equal to URSim e-Series 5.26.3 urcontrol.conf.UR20 and
# .UR30 [DH] lines 11-13 (read in the image on 2026-12-07). alpha as the UR10e's.
UR20_DH = {"a": [0.0, -0.862, -0.7287, 0.0, 0.0, 0.0],
           "d": [0.2363, 0.0, 0.0, 0.201, 0.1593, 0.1543],
           "alpha": [math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0],
           "theta": [0.0] * 6}
UR30_DH = {"a": [0.0, -0.637, -0.5037, 0.0, 0.0, 0.0],
           "d": [0.2363, 0.0, 0.0, 0.201, 0.1593, 0.1543],
           "alpha": [math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0],
           "theta": [0.0] * 6}
UR_DH = {"ur10e": UR10E_DH, "ur20": UR20_DH, "ur30": UR30_DH}
DELTA_KEYS = ("delta_theta", "delta_a", "delta_d", "delta_alpha")
LINK_NAMES = ["shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3"]
JOINT_NAMES = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
               "wrist_3_joint"]


def _rz(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    M = np.eye(4)
    M[:2, :2] = [[c, -s], [s, c]]
    return M


def _rx(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    M = np.eye(4)
    M[1:3, 1:3] = [[c, -s], [s, c]]
    return M


def seg_d_theta(theta: float, d: float) -> np.ndarray:
    """Rz(theta) with translation (0, 0, d) (ur_calibration buildChain seg1)."""
    M = _rz(theta)
    M[2, 3] = d
    return M


def seg_a_alpha(alpha: float, a: float) -> np.ndarray:
    """Rx(alpha) with translation (a, 0, 0) (ur_calibration buildChain seg2)."""
    M = _rx(alpha)
    M[0, 3] = a
    return M


@dataclass
class DH:
    a: np.ndarray
    d: np.ndarray
    alpha: np.ndarray
    theta: np.ndarray

    @staticmethod
    def of(table: Dict[str, Sequence[float]]) -> "DH":
        return DH(*(np.asarray(table.get(k, [0.0] * 6), dtype=float).reshape(6) for k in ("a", "d", "alpha", "theta")))

    def chain(self) -> List[np.ndarray]:
        """12 segments: [d_theta(0), a_alpha(0), d_theta(1), ...] (joint rotations not included)."""
        out = []
        for i in range(6):
            out += [seg_d_theta(self.theta[i], self.d[i]), seg_a_alpha(self.alpha[i], self.a[i])]
        return out

    def link_origins(self) -> List[np.ndarray]:
        """7 fixed transforms S with T(q) = S0 Rz(q0) S1 Rz(q1) ... S5 Rz(q5) S6: S0 = d_theta(0),
        S_i = a_alpha(i-1) d_theta(i), S6 = a_alpha(5) (ur_calibration getSimplified)."""
        c = self.chain()
        return [c[0]] + [c[i] @ c[i + 1] for i in range(1, 11, 2)] + [c[11]]

    def fk(self, q: Sequence[float]) -> np.ndarray:
        """Controller base frame -> flange."""
        T = np.eye(4)
        for i, qi in enumerate(np.asarray(q, dtype=float).reshape(6)):
            T = T @ seg_d_theta(self.theta[i] + qi, self.d[i]) @ seg_a_alpha(self.alpha[i], self.a[i])
        return T


# ---------------------------------------------------------------- file formats
def _array(value: str) -> List[float]:
    m = re.search(r"\[([^\]]*)\]", value)
    if not m:
        raise ValueError("no [ ... ] array in {!r}".format(value))
    return [float(x) for x in m.group(1).split(",") if x.strip()]


def parse_conf(text: str) -> Dict[str, Dict[str, str]]:
    """INI-like UR controller file: {section: {key: raw value}} (comments after # dropped)."""
    out: Dict[str, Dict[str, str]] = {}
    sec = ""
    for line in text.splitlines():
        s = line.split("#", 1)[0].strip()
        if not s:
            continue
        if s.startswith("[") and s.endswith("]"):
            sec = s[1:-1].strip()
            out.setdefault(sec, {})
        elif "=" in s:
            k, _, v = s.partition("=")
            out.setdefault(sec, {})[k.strip()] = v.strip()
    return out


def parse_deltas(text: str) -> Dict[str, List[float]]:
    """The four delta arrays of a calibration.conf (any section; the controller writes [mounting])."""
    found: Dict[str, List[float]] = {}
    for sec in parse_conf(text).values():
        for k in DELTA_KEYS:
            if k in sec:
                found[k] = _array(sec[k])
    for k in DELTA_KEYS:
        if k not in found or len(found[k]) != 6:
            raise ValueError("calibration file: {} missing or not six values".format(k))
    return found


def parse_urcontrol_dh(text: str) -> DH:
    """Nominal DH of the controller's urcontrol.conf ([DH] a, d, alpha; theta 0)."""
    sec = parse_conf(text).get("DH")
    if not sec or not all(k in sec for k in ("a", "d", "alpha")):
        raise ValueError("urcontrol.conf: no [DH] section with a, d and alpha")
    return DH.of({k: _array(sec[k]) for k in ("a", "d", "alpha")})


# ---------------------------------------------------------------- the calibrated arm
def matrix_to_urdf_rpy(R: np.ndarray):
    """(roll, pitch, yaw) with R = Rz(yaw) Ry(pitch) Rx(roll), pitch in [-pi/2, pi/2]; at gimbal lock yaw = 0."""
    cp = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    pitch = math.atan2(-R[2, 0], cp)
    if cp > 1e-6:
        return math.atan2(R[2, 1], R[2, 2]), pitch, math.atan2(R[1, 0], R[0, 0])
    return math.atan2(-R[1, 2], R[1, 1]), pitch, 0.0


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw),
                              math.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _correct_axis(chain: List[np.ndarray], i: int, theta0: float, alpha0: float):
    """In place, ur_calibration correctAxis: move the d offset of joint i (large on axes 1 and 2 after a real
    calibration) into the link length, keeping the kinematics."""
    dts, aas = chain[2 * i], chain[2 * i + 1]
    d, a = dts[2, 3], aas[0, 3]
    if abs(d) < 1e-12:
        return
    root = dts @ aas
    rp = root[:3, 3].copy()
    # the next joint's axis: through rp along the unit z of its frame (ur_calibration intersects the normalised
    # line with this segment's xy plane; the ported script used the unnormalised d vector, which is zero when the
    # next d is zero)
    direction = root[:3, 2]
    if abs(direction[2]) < 1e-12:
        raise ValueError("correct_axis({}): the next axis is parallel to the xy plane".format(i))
    lam = -rp[2] / direction[2]
    ip = rp + lam * direction
    new_theta = math.atan2(ip[1], ip[0]) - (math.pi if abs(a) > 0 else 0.0)
    dts[:3, :3] = _rz(new_theta)[:3, :3]
    dts[2, 3] = 0.0
    aas[:3, :3] = (_rz(theta0 - new_theta) @ _rx(alpha0))[:3, :3]
    aas[0, 3] = -float(np.linalg.norm(ip))
    chain[2 * i + 2][2, 3] -= lam


def _rotvec_err(R_have: np.ndarray, R_want: np.ndarray) -> np.ndarray:
    from .studio.kinematics import rotation_error
    return rotation_error(R_have, R_want)


@dataclass
class Calibration:
    """Nominal DH plus the controller's deltas."""
    nominal: DH = field(default_factory=lambda: DH.of(UR10E_DH))
    deltas: Dict[str, List[float]] = field(default_factory=lambda: {k: [0.0] * 6 for k in DELTA_KEYS})
    source: str = ""

    @staticmethod
    def from_text(calibration_conf: str, urcontrol_conf: str = "", source: str = "") -> "Calibration":
        nominal = parse_urcontrol_dh(urcontrol_conf) if urcontrol_conf else DH.of(UR10E_DH)
        deltas = parse_deltas(calibration_conf) if calibration_conf.strip() else {k: [0.0] * 6 for k in DELTA_KEYS}
        return Calibration(nominal, deltas, source)

    @property
    def dh(self) -> DH:
        n, d = self.nominal, self.deltas
        return DH(n.a + np.asarray(d["delta_a"]), n.d + np.asarray(d["delta_d"]),
                  n.alpha + np.asarray(d["delta_alpha"]), n.theta + np.asarray(d["delta_theta"]))

    @property
    def is_nominal(self) -> bool:
        return all(abs(v) == 0.0 for k in DELTA_KEYS for v in self.deltas[k])

    def fk(self, q: Sequence[float], tcp: Optional[np.ndarray] = None) -> np.ndarray:
        """Calibrated flange pose (controller base frame), times the TCP offset when given (4x4, flange frame)."""
        T = self.dh.fk(q)
        return T if tcp is None else T @ np.asarray(tcp, dtype=float)

    def correct(self, q: Sequence[float], target: Optional[np.ndarray] = None, tol: float = 1e-12,
                iterations: int = 30) -> np.ndarray:
        """Joints for the calibrated arm reaching `target` (flange, controller base frame; default: where the
        nominal model puts the flange at q), by Newton steps from q with a finite-difference Jacobian."""
        q = np.asarray(q, dtype=float).reshape(6).copy()
        W = self.nominal.fk(q) if target is None else np.asarray(target, dtype=float)
        dh = self.dh

        def err(x):
            T = dh.fk(x)
            return np.concatenate([W[:3, 3] - T[:3, 3], _rotvec_err(T[:3, :3], W[:3, :3])])

        e = err(q)
        for _ in range(iterations):
            if float(e @ e) < tol * tol:
                break
            J = np.empty((6, 6))
            h = 1e-7
            for j in range(6):
                x = q.copy()
                x[j] += h
                J[:, j] = (e - err(x)) / h               # d(T)/dq = -d(err)/dq
            q = q + np.linalg.lstsq(J, e, rcond=None)[0]
            e = err(q)
        return q

    def ros_kinematics(self) -> Dict[str, Dict[str, float]]:
        """Per-link joint origins in the ur_calibration `kinematics` format (shoulder ... wrist_3)."""
        dh = self.dh
        chain = dh.chain()
        for i in (1, 2):
            _correct_axis(chain, i, float(dh.theta[i]), float(dh.alpha[i]))
        S = [chain[0]] + [chain[i] @ chain[i + 1] for i in range(1, 11, 2)]
        out = {}
        for name, M in zip(LINK_NAMES, S):
            r, p, y = matrix_to_urdf_rpy(M[:3, :3])
            out[name] = {"x": float(M[0, 3]), "y": float(M[1, 3]), "z": float(M[2, 3]),
                         "roll": r, "pitch": p, "yaw": y}
        return out

    def apply_to_robot(self, robot, tol: float = 1e-6):
        """A copy of a studio UR model (studio.kinematics.Robot from cells/ur10e.urdf) on the calibrated chain. The
        URDF's link frames must be the nominal DH chain frames (as in the ROS UR description and cells/ur10e.urdf);
        the transform from the URDF base to the DH base and the fixed tool attachments are kept."""
        names = [j.name for j in robot.active]
        if names != JOINT_NAMES:
            raise ValueError("not a UR arm: joints {} (want {})".format(names, JOINT_NAMES))
        Sn, Sc = self.nominal.link_origins(), self.dh.link_origins()
        r = copy.deepcopy(robot)
        for k in range(1, 6):
            if np.max(np.abs(robot.active[k].origin - Sn[k])) > tol:
                raise ValueError("joint {}: the URDF origin is not the nominal DH link transform; the calibration "
                                 "cannot be mapped onto this model".format(names[k]))
        base = robot.active[0].origin @ np.linalg.inv(Sn[0])        # URDF parent link -> DH base
        r.active[0].origin = base @ Sc[0]
        for k in range(1, 6):
            r.active[k].origin = Sc[k].copy()
        flange = Sc[6] @ np.linalg.inv(Sn[6])
        w3 = robot.active[5].child
        for j in r.joints:
            if j.parent == w3 and j.kind == "fixed":
                j.origin = flange @ j.origin
        by_name = {j.name: j for j in r.joints}
        r.active = [by_name[n] for n in names]
        return r


def read_calibration(path, urcontrol=None) -> Calibration:
    """A calibration.conf (and optionally the controller's urcontrol.conf for its nominal DH)."""
    text = Path(path).read_text(encoding="utf-8")
    uc = Path(urcontrol).read_text(encoding="utf-8") if urcontrol else ""
    return Calibration.from_text(text, uc, str(path))


def as_calibration(cal) -> Calibration:
    """A Calibration from a Calibration, a path, or calibration.conf text."""
    if isinstance(cal, Calibration):
        return cal
    s = str(cal)
    if "delta_" in s and "\n" in s:
        return Calibration.from_text(s)
    return read_calibration(s)


def calibrated_records(recs, cal) -> list:
    """Post records (lithocam.post.Rec) with every joint target corrected for the calibrated arm: the flange then
    reaches the pose the nominal model planned (Calibration.correct). Pose targets (movep) are executed by the
    controller's own calibrated IK; their joint note is corrected the same way."""
    from .post import Rec
    cal = as_calibration(cal)
    out = []
    for r in recs:
        if r.kind in ("movej", "movel") and r.data.get("q") is not None and len(r.data["q"]) == 6:
            d = dict(r.data)
            d["q"] = cal.correct(d["q"]).tolist()
            out.append(Rec(r.kind, d))
        else:
            out.append(r)
    return out


def fk_errors(cal_a: Calibration, cal_b: Calibration, qs, tcp=None) -> np.ndarray:
    """Position difference (same unit as the DH, metres) of two models over joint sets."""
    return np.array([np.linalg.norm(cal_a.fk(q, tcp)[:3, 3] - cal_b.fk(q, tcp)[:3, 3]) for q in qs])
