# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Closed-form inverse kinematics of the cell robots: every branch at once, vectorised over many poses (numpy).

Two arm classes, recognised from the URDF chain itself (lithocam.studio.kinematics.Robot), not from a robot name:

  opw  An ortho-parallel base and a spherical wrist: axes 2 and 3 parallel, axes 4, 5 and 6 through one point
       (KUKA KR120 R2500 PRO, KR 480 R3330 MT, KR 500 R2830 MT, ABB IRB 6700). The class and its decomposition are
       those of Brandstoetter, Angerer and Hofbaur [OPW]: the wrist centre fixes axes 1 to 3 (two shoulder and two
       elbow branches), the wrist rotation fixes axes 4 to 6 (two wrist branches): up to 8 solutions.
  ur   Three parallel axes (2, 3, 4), axes 4/5 and 5/6 intersecting (UR10e): the decomposition of Hawkins [UR]
       (axis 1 from the wrist-2 point, axis 5 from the tool axis, axis 6 from the rotation, axes 2 to 4 as a planar
       arm): up to 8 solutions.

Both are written here on the product-of-exponentials model of the chain (Murray, Li and Sastry, A Mathematical
Introduction to Robotic Manipulation, 1994, ch. 3) with the Paden-Kahan subproblems (rotation to a point, to a plane,
to a distance). The joint axes, the wrist points and the tool0 pose at zero come from the cell's URDF, so no DH or
OPW parameter table is typed in by hand; the class conditions are checked on the axes (parallel within 1e-9,
intersecting within 1e-9 m). An arm that fails them (for example a UR on a calibrated chain, whose axes are no longer
exactly parallel) has no closed form here and its caller keeps the damped least-squares solver.

Every solution is verified by forward kinematics of the same chain (position within VERIFY_M, rotation within
VERIFY_RAD) before it is returned, so a wrong branch can never leave this module. At a wrist singularity (axes 4 and
6, or for the UR the parallel axes and axis 6, lined up) only the sum of the two joints is fixed; the solver then
keeps the first of them at the caller's hint (the previous joints), so a path through the singularity stays smooth.

References
[OPW] M. Brandstoetter, A. Angerer, M. Hofbaur. An analytical solution of the inverse kinematics problem of
      industrial serial manipulators with an ortho-parallel basis and a spherical wrist. Proceedings of the Austrian
      Robotics Workshop, Linz, 22-23 May 2014. (No DOI was found for this workshop paper.)
[UR]  K. P. Hawkins. Analytic inverse kinematics for the Universal Robots UR-5/UR-10 arms. Technical report,
      Georgia Institute of Technology, 2013-12-07. http://hdl.handle.net/1853/50782
"""
from __future__ import annotations

import math
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np

VERIFY_M = 1e-8          # FK closure required of a returned solution: position (m)
VERIFY_RAD = 1e-8        # and rotation (rad, Frobenius norm of the rotation difference)
STRUCT_TOL = 1e-9        # class test: parallel axes (|cross|) and intersecting axes (m)
ACOS_TOL = 1e-9          # an acos argument up to 1 + this is taken as 1 (a pose at the edge of reach)
SINGULAR = 1e-7          # projected length below which a subproblem has a free angle (a singularity)
WRAP_TIE_RAD = 1e-3      # two winds of a joint this close to equally far from the reference: the one nearer zero


def wrist_sum_bad(W, ws) -> np.ndarray:
    """Per joint row (..., 6): beyond a combined wrist limit `ws`: a (centre, half width) pair on q4 + q6, or an object
    with bad(W) (studio.posture.WristRule: that pair and the cable rule of studio.cell_limits)."""
    W = np.asarray(W, float)
    if ws is None:
        return np.zeros(W.shape[:-1], bool)
    if isinstance(ws, tuple):
        c, w = ws
        return ~(np.abs(W[..., 3] + W[..., 5] - c) <= w + 1e-9)      # a NaN row is outside
    return np.asarray(ws.bad(W), bool)


class NotAnalytic(ValueError):
    """The chain is not one of the closed-form classes."""



# ---------------------------------------------------------------- rotations and subproblems (rows of vectors)
# Every helper works on M rows at once with a handful of numpy calls (the cost of one pose is call overhead, so the
# branches of all poses go through each stage together).
_I3 = np.eye(3)


def _dot(a, b):
    return np.sum(a * b, axis=-1)


class _Axis:
    """A unit joint axis w with its cross-product matrix: w x v = v @ KT."""

    def __init__(self, w):
        self.w = np.asarray(w, dtype=float)
        K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
        self.K, self.KT, self.K2 = K, K.T.copy(), K @ K

    def rotm(self, th):
        """(M, 3, 3) rotations by th (M,)."""
        s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
        return _I3 + s * self.K + (1.0 - c) * self.K2

    def rotv(self, th, v):
        """v ((M, 3) or (3,)) turned by th (M,)."""
        s, c = np.sin(th)[:, None], np.cos(th)[:, None]
        return v * c + (v @ self.KT) * s + ((v @ self.w)[..., None] * (1.0 - c)) * self.w

    def proj(self, v):
        return v - (v @ self.w)[..., None] * self.w


def _cos_sin(A, B, C):
    """The two th with A cos th + B sin th = C, and a validity mask (A, B, C broadcast)."""
    A, B, C = np.broadcast_arrays(A, B, C)
    R = np.hypot(A, B)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = C / R
    ok = (R > SINGULAR) & (np.abs(x) <= 1.0 + ACOS_TOL)
    a = np.arccos(np.clip(np.where(ok, x, 0.0), -1.0, 1.0))
    phi = np.arctan2(B, A)
    return phi + a, phi - a, ok


def sp1(ax: _Axis, u, v):
    """th with rot(w, th) u = v in the plane across w, and the rows where u has no component across w (any th)."""
    up, vp = ax.proj(u), ax.proj(v)
    up, vp = np.broadcast_arrays(up, vp)
    th = np.arctan2(-_dot(up, vp @ ax.KT), _dot(up, vp))           # (up x vp) . w = -up . (w x vp)
    return th, _dot(up, up) < SINGULAR * SINGULAR


def sp4(ax: _Axis, u, n, d):
    """The two th with n . rot(w, th) u = d (u relative to a point on the axis)."""
    up = ax.proj(u)
    return _cos_sin(up @ n, (up @ ax.KT) @ n, d - (n @ ax.w) * (u @ ax.w))


def sp3(ax: _Axis, u, v, delta):
    """The two th with |rot(w, th) u - v| = delta (u, v relative to a point on the axis)."""
    up, vp = ax.proj(u), ax.proj(v)
    dz = u @ ax.w - v @ ax.w
    C = (_dot(up, up) + _dot(vp, vp) - (np.asarray(delta, dtype=float) ** 2 - dz ** 2)) / 2.0
    return _cos_sin(_dot(up, vp), _dot(up @ ax.KT, vp), C)


def _closest_point(lines) -> Tuple[np.ndarray, float]:
    """Least-squares point of lines [(point, unit direction)] and its largest distance to them."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for p, d in lines:
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ p
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    res = max(float(np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (x - p))) for p, d in lines)
    return x, res


def _wrap(q):
    return np.remainder(q + math.pi, 2 * math.pi) - math.pi


def _tr(R):
    return np.swapaxes(R, 1, 2)


def _two(*arrays):
    """Each array doubled along its first axis (the rows of the second solution after those of the first)."""
    return [np.concatenate([a, a]) for a in arrays]


# ---------------------------------------------------------------- the solver
class AnalyticIK:
    """Closed-form IK of tool0 (the robot's tcp_link without its tcp_offset) in the robot root frame."""

    wrist_sum = None        # (centre, half width) rad of a combined limit on q4 + q6 (studio.posture.limited_robot), or None

    def __init__(self, robot):
        self.robot = robot
        act = list(robot.active)
        if len(act) != 6 or any(j.kind not in ("revolute", "continuous") for j in act):
            raise NotAnalytic("needs 6 revolute joints")
        q0 = np.zeros(6)
        tf = robot.link_transforms(q0)
        self.M = tf[robot.tcp_link].copy()                         # tool0 at zero
        self.Minv = np.linalg.inv(self.M)
        w, p = [], []
        for j in act:
            F = tf[j.parent] @ j.origin
            a = F[:3, :3] @ (np.asarray(j.axis, float) / np.linalg.norm(j.axis))
            w.append(a / np.linalg.norm(a))
            p.append(F[:3, 3].copy())
        self.w, self.p = np.array(w), np.array(p)
        self.ax = [_Axis(a) for a in self.w]
        self.lower, self.upper = np.asarray(robot.lower, float), np.asarray(robot.upper, float)
        par = lambda a, b: np.linalg.norm(np.cross(self.w[a], self.w[b])) < STRUCT_TOL   # noqa: E731
        W, res = _closest_point([(self.p[k], self.w[k]) for k in (3, 4, 5)])
        if par(1, 2) and not par(0, 1) and res < STRUCT_TOL and not par(3, 4) and not par(4, 5):
            self.kind = "opw"
            self.W = W                                              # wrist centre at zero
            self.W_tool = self.Minv[:3, :3] @ W + self.Minv[:3, 3]  # ... in the tool0 frame
            a6 = self.ax[5].proj(self.w[3])
            if np.linalg.norm(a6) < 0.1:
                a6 = self.ax[5].proj(self.w[4])
            self.a6 = a6 / np.linalg.norm(a6)                       # a vector across axis 6
        else:
            P45, r45 = _closest_point([(self.p[3], self.w[3]), (self.p[4], self.w[4])])
            P56, r56 = _closest_point([(self.p[4], self.w[4]), (self.p[5], self.w[5])])
            if (par(1, 2) and par(1, 3) and not par(0, 1) and r45 < STRUCT_TOL and r56 < STRUCT_TOL
                    and not par(3, 4) and not par(4, 5)):
                self.kind = "ur"
                self.P45, self.P56 = P45, P56
                self.P56_tool = self.Minv[:3, :3] @ P56 + self.Minv[:3, 3]
                a4 = self.ax[3].proj(self.w[0])
                if np.linalg.norm(a4) < 0.1:
                    a4 = self.ax[3].proj(self.w[4])
                self.a4 = a4 / np.linalg.norm(a4)                   # a vector across axis 4
            else:
                raise NotAnalytic("axes are neither ortho-parallel with a spherical wrist nor UR-type")
        self._arm = self._pack()
        # the closed form must reproduce the URDF forward kinematics (a check of the model above; both the numpy
        # reference and the C++ kernel when it is used)
        rng = np.random.default_rng(0)
        for q in rng.uniform(-math.pi, math.pi, (8, 6)):
            ref = robot.link_transforms(q)[robot.tcp_link]
            if np.max(np.abs(self._fk_numpy(q[None])[0] - ref)) > 1e-9 or np.max(np.abs(self.fk(q[None])[0] - ref)) > 1e-9:
                raise NotAnalytic("product-of-exponentials model does not match the URDF")
        self.signature = _signature(robot)

    def _pack(self) -> np.ndarray:
        """The arm as the flat float64 vector the C++ kernels take (lc.poe_ik, lc.poe_fk; kinematics.hpp PoeArm)."""
        z = np.zeros(3)
        opw = self.kind == "opw"
        parts = [[0.0 if opw else 1.0], self.w.ravel(), self.p.ravel(), self.M.ravel(), self.Minv.ravel(),
                 self.W if opw else z, self.W_tool if opw else z, self.a6 if opw else z,
                 z if opw else self.P45, z if opw else self.P56, z if opw else self.P56_tool, z if opw else self.a4,
                 [VERIFY_M, VERIFY_RAD, ACOS_TOL, SINGULAR]]
        v = np.ascontiguousarray(np.concatenate([np.asarray(a, dtype=float).ravel() for a in parts]))
        assert v.shape == (94,)
        return v

    # ------------------------------------------------------------ forward kinematics
    def fk(self, Q: np.ndarray) -> np.ndarray:
        """(K, 4, 4) tool0 poses of joint rows Q (K, 6): the C++ kernel when the core has it (LITHOCAM_IK_CXX=0 keeps
        the numpy reference)."""
        lc = _cxx()
        if lc is not None:
            Q = np.ascontiguousarray(np.asarray(Q, dtype=float).reshape(-1, 6))
            return np.asarray(lc.poe_fk(self._arm, Q, _threads(len(Q))))
        return self._fk_numpy(Q)

    def _fk_numpy(self, Q: np.ndarray) -> np.ndarray:
        Q = np.asarray(Q, dtype=float).reshape(-1, 6)
        n = len(Q)
        R = np.broadcast_to(_I3, (n, 3, 3))
        t = np.zeros((n, 3))
        for k in range(6):
            Rk = self.ax[k].rotm(Q[:, k])
            tk = self.p[k] - Rk @ self.p[k]                         # E_k = (Rk, p_k - Rk p_k)
            t = t + np.einsum("nij,nj->ni", R, tk)
            R = R @ Rk
        T = np.zeros((n, 4, 4))
        T[:, :3, :3] = R @ self.M[:3, :3]
        T[:, :3, 3] = R @ self.M[:3, 3] + t
        T[:, 3, 3] = 1.0
        return T

    # ------------------------------------------------------------ inverse kinematics
    def solve(self, T: np.ndarray, hint: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """All branches of the tool0 poses T (N, 4, 4) or (4, 4). Returns (Q (N, 8, 6) in (-pi, pi], valid (N, 8)):
        valid = solved and verified by FK (joint limits are not applied here). `hint` (N, 6) or (6,): joints that
        fix the free angle at a wrist singularity (default zero)."""
        T = np.asarray(T, dtype=float).reshape(-1, 4, 4)
        n = len(T)
        lc = _cxx()
        if lc is not None:                      # the C++ transcription of the code below (kinematics.cpp)
            H = None if hint is None else np.ascontiguousarray(np.broadcast_to(np.asarray(hint, float), (n, 6)))
            Q, V = lc.poe_ik(self._arm, np.ascontiguousarray(T), H, _threads(n))
            return np.asarray(Q), np.asarray(V).astype(bool)
        return self._solve_numpy(T, hint)

    def _solve_numpy(self, T: np.ndarray, hint: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """The numpy reference of solve() (LITHOCAM_IK_CXX=0, or a core without poe_ik)."""
        T = np.asarray(T, dtype=float).reshape(-1, 4, 4)
        n = len(T)
        h = np.zeros((n, 6)) if hint is None else np.broadcast_to(np.asarray(hint, float), (n, 6))
        rows, P, code, ok = (self._solve_opw if self.kind == "opw" else self._solve_ur)(T, h)
        rows = _wrap(rows)
        ok &= np.all(np.isfinite(rows), axis=1)
        F = self._fk_numpy(np.where(ok[:, None], rows, 0.0))
        dp = np.linalg.norm(F[:, :3, 3] - T[P, :3, 3], axis=1)
        dr = np.linalg.norm(F[:, :3, :3] - T[P, :3, :3], axis=(1, 2))
        ok &= (dp < VERIFY_M) & (dr < VERIFY_RAD)
        Q = np.full((n, 8, 6), np.nan)
        V = np.zeros((n, 8), bool)
        Q[P, code] = rows
        V[P, code] = ok
        return Q, V

    def _solve_opw(self, T, h):
        """Rows of solutions: (joints (8N, 6), pose index, branch code 0..7, valid)."""
        n = len(T)
        ax, w, p = self.ax, self.w, self.p
        Wt = T[:, :3, :3] @ self.W_tool + T[:, :3, 3]
        RT = T[:, :3, :3] @ self.Minv[:3, :3]                        # R1 R2 ... R6
        n0 = w[1]
        a, b, v1 = sp4(ax[0], Wt - p[0], n0, n0 @ (self.W - p[0]))   # axis 1: the wrist centre into the arm plane
        P = np.concatenate([np.arange(n), np.arange(n)])
        q1 = -np.concatenate([a, b])
        ok = np.concatenate([v1, v1])
        code = np.repeat([0, 4], n)
        Pp = p[0] + ax[0].rotv(-q1, Wt[P] - p[0])                    # the wrist centre with axis 1 undone
        a, b, v3 = sp3(ax[2], self.W - p[2], p[1] - p[2], np.linalg.norm(Pp - p[1], axis=1))   # elbow
        q3 = np.concatenate([a, b])
        P, q1, Pp = _two(P, q1, Pp)
        ok = np.concatenate([ok & v3, ok & v3])
        code = np.concatenate([code, code + 2])
        q2, _ = sp1(ax[1], (p[2] - p[1]) + ax[2].rotv(q3, self.W - p[2]), Pp - p[1])           # shoulder
        Rw = _tr(ax[0].rotm(q1) @ ax[1].rotm(q2) @ ax[2].rotm(q3)) @ RT[P]                      # R4 R5 R6
        v = Rw @ w[5]
        a, b, v5 = sp4(ax[4], w[5], w[3], v @ w[3])                  # wrist: R4 R5 w6 = v
        q5 = np.concatenate([a, b])
        P, q1, q2, q3, Rw, v = _two(P, q1, q2, q3, Rw, v)
        ok = np.concatenate([ok & v5, ok & v5])
        code = np.concatenate([code, code + 1])
        q4, sing = sp1(ax[3], ax[4].rotv(q5, w[5]), v)
        q4 = np.where(sing, h[P, 3], q4)                             # wrist singularity: q4 from the hint
        R4 = ax[3].rotm(q4)
        # q5 again from the arc tangent (R5 w6 = R4^T v): the arc cosine above loses half the digits near q5 = 0,
        # where the free q4 would carry that error into the pose
        q5, _ = sp1(ax[4], w[5], np.einsum("nji,nj->ni", R4, v))
        R6 = _tr(R4 @ ax[4].rotm(q5)) @ Rw
        q6, _ = sp1(ax[5], self.a6, R6 @ self.a6)
        return np.stack([q1, q2, q3, q4, q5, q6], axis=1), P, code, ok

    def _solve_ur(self, T, h):
        n = len(T)
        ax, w, p = self.ax, self.w, self.p
        n0 = w[1]
        P56t = T[:, :3, :3] @ self.P56_tool + T[:, :3, 3]
        TM = T @ self.Minv                                           # E1 ... E6
        a, b, v1 = sp4(ax[0], P56t - p[0], n0, n0 @ (self.P56 - p[0]))   # axis 1: the wrist-2 point
        P = np.concatenate([np.arange(n), np.arange(n)])
        q1 = -np.concatenate([a, b])
        ok = np.concatenate([v1, v1])
        code = np.repeat([0, 4], n)
        Rw = _tr(ax[0].rotm(q1)) @ TM[P, :3, :3]                    # R2 R3 R4 R5 R6
        v = Rw @ w[5]
        a, b, v5 = sp4(ax[4], w[5], n0, v @ n0)                      # axis 5 from the tool axis
        q5 = np.concatenate([a, b])
        P, q1, Rw = _two(P, q1, Rw)
        ok = np.concatenate([ok & v5, ok & v5])
        code = np.concatenate([code, code + 2])
        u6 = np.einsum("nji,j->ni", Rw, n0)                          # Rw^T n0
        q6, sing = sp1(ax[5], u6, np.einsum("nji,j->ni", ax[4].rotm(q5), n0))
        q6 = np.where(sing, h[P, 5], q6)                             # singularity: q6 from the hint
        R6 = ax[5].rotm(q6)
        q5, _ = sp1(ax[4], np.einsum("nij,nj->ni", R6, u6), n0)      # q5 again from the arc tangent
        R234 = Rw @ _tr(R6) @ _tr(ax[4].rotm(q5))
        # the axis 4/5 point: E2 E3 P45 = E1^-1 (E1..E6) E6^-1 E5^-1 P45, and E5 leaves P45 in place
        Y = p[5] + ax[5].rotv(-q6, self.P45 - p[5])
        X1 = np.einsum("nij,nj->ni", TM[P, :3, :3], Y) + TM[P, :3, 3]
        X = p[0] + ax[0].rotv(-q1, X1 - p[0])
        a, b, v3 = sp3(ax[2], self.P45 - p[2], p[1] - p[2], np.linalg.norm(X - p[1], axis=1))   # elbow
        q3 = np.concatenate([a, b])
        P, q1, q5, q6, R234, X = _two(P, q1, q5, q6, R234, X)
        ok = np.concatenate([ok & v3, ok & v3])
        code = np.concatenate([code, code + 1])
        q2, _ = sp1(ax[1], (p[2] - p[1]) + ax[2].rotv(q3, self.P45 - p[2]), X - p[1])
        R4 = _tr(ax[1].rotm(q2) @ ax[2].rotm(q3)) @ R234
        q4, _ = sp1(ax[3], self.a4, R4 @ self.a4)
        return np.stack([q1, q2, q3, q4, q5, q6], axis=1), P, code, ok

    # ------------------------------------------------------------ joint limits and branch choice
    def wrap_near(self, Q: np.ndarray, ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Q (..., 6) moved by whole turns per joint to the value nearest ref (broadcast) that lies inside the
        limits. Returns (Q, inside)."""
        lo, hi = self.lower - 1e-9, self.upper + 1e-9
        W = Q + 2 * math.pi * np.round((ref - Q) / (2 * math.pi))
        # a joint half a turn from ref either way (within WRAP_TIE_RAD) takes the wind nearer zero, the neutral of
        # the cable allowance (owner 2026-12-05, plan C.1: windup is spent slowly); before, the rounding of ref
        # decided, e.g. HOME's axis 5 of -1.5708 rad sent a tool-down pose to -270 deg instead of +90
        other = np.where(W > ref, W - 2 * math.pi, W + 2 * math.pi)
        tie = np.abs(np.abs(W - ref) - np.abs(other - ref)) <= WRAP_TIE_RAD
        W = np.where(tie & (np.abs(other) < np.abs(W)), other, W)
        for _ in range(2):
            W = np.where(W > hi, W - 2 * math.pi, W)
            W = np.where(W < lo, W + 2 * math.pi, W)
        inside = np.all((W >= lo) & (W <= hi), axis=-1)
        if self.wrist_sum is not None:          # a combined wrist turn limit (studio.posture): |q4 + q6 - c| <= w,
            inside = inside & ~wrist_sum_bad(W, self.wrist_sum)      # and/or the cable rule
        return W, inside

    def branches(self, T: np.ndarray, hint: Optional[np.ndarray] = None) -> List[np.ndarray]:
        """The verified solutions of one tool0 pose inside the joint limits, each joint at the wind nearest zero
        (distinct solutions only)."""
        Q, ok = self.solve(T, hint)
        W, inside = self.wrap_near(Q[0], np.zeros(6))
        out = []
        for q in W[ok[0] & inside]:
            if not any(np.max(np.abs(q - o)) < 1e-9 for o in out):
                out.append(q)
        return out

    def nearest(self, T: np.ndarray, seeds: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Per pose (N, 4, 4) the verified in-limit solution nearest its seed (N, 6) (Euclidean joint distance,
        whole turns chosen per joint towards the seed). Returns (Q (N, 6), ok (N,)); rows without one keep the seed."""
        T = np.asarray(T, dtype=float).reshape(-1, 4, 4)
        S = np.broadcast_to(np.asarray(seeds, dtype=float), (len(T), 6))
        Q, ok = self.solve(T, S)
        W, inside = self.wrap_near(Q, S[:, None, :])
        good = ok & inside
        d = np.where(good, np.sum((W - S[:, None, :]) ** 2, axis=2), np.inf)
        k = np.argmin(d, axis=1)
        q = W[np.arange(len(T)), k]
        found = np.isfinite(d[np.arange(len(T)), k])
        return np.where(found[:, None], q, S), found

    def chain(self, T: np.ndarray, seed: np.ndarray, fallback=None, trace: Optional[dict] = None
              ) -> Tuple[np.ndarray, np.ndarray]:
        """A path through the tool0 poses T (N, 4, 4): each pose takes the solution nearest the one before (the
        first: nearest `seed`), as a seeded solver walking the path would. Branches are solved in one batch; at
        wrist singularities the pose is solved again with the joints before it as hint. Returns (Q (N, 6),
        ok (N,)). A pose without a solution inside the limits gets fallback(k, joints before) -> (q, ok) when given
        (the iterative solver, so a failing sample shows what it showed before), else keeps the joints before it.

        The seed is read only at pose 0: after it the walk depends on (out[0], found[0], branch index) alone (prev
        is out[0] bit for bit in every case). `trace` (a dict, SP3b) receives pose 0's batch row ("Q0", "ok0",
        "T0") and that state ("first": (q, found, j)), so another seed can be tested with chain_first()."""
        T = np.asarray(T, dtype=float).reshape(-1, 4, 4)
        Q, ok = self.solve(T)
        out = np.empty((len(T), 6))
        found = np.zeros(len(T), bool)
        prev = np.asarray(seed, dtype=float)
        lo, hi = self.lower - 1e-9, self.upper + 1e-9
        k, j_last = -1, None
        while k + 1 < len(T):
            k += 1
            if k > 0 and found[k - 1] and j_last is not None:
                m = self._same_branch_run(Q, ok, k, j_last, prev, lo, hi)
                if m:                                         # these poses keep the branch: taken in one go
                    out[k:k + m] = self._run_W
                    found[k:k + m] = True
                    prev = out[k + m - 1].copy()
                    k += m - 1
                    continue
            out[k], found[k], prev, j_last = self._chain_step(Q[k], ok[k], T[k], prev, lo, hi, fallback, k)
            if k == 0 and trace is not None:
                trace.update(Q0=Q[0].copy(), ok0=ok[0].copy(), T0=T[0].copy(), fallback=fallback is not None,
                             first=(out[0].copy(), bool(found[0]), j_last))
        return out, found

    def _chain_step(self, Qk, okk, Tk, prev, lo, hi, fallback=None, k: int = 0):
        """One pose of chain() off its fast path: (joints, found, prev after it, branch index or None)."""
        W = Qk + 2 * math.pi * np.round((prev - Qk) / (2 * math.pi))
        W = np.where(W > hi, W - 2 * math.pi, W)
        W = np.where(W < lo, W + 2 * math.pi, W)
        good = okk & np.all((W >= lo) & (W <= hi), axis=1)
        if not good.any():
            if fallback is not None:
                q1, f1 = fallback(k, prev)
                return q1, bool(f1), np.asarray(q1, dtype=float), None
            return prev, False, prev, None
        d = np.where(good, np.sum((W - prev) ** 2, axis=1), np.inf)
        j = int(np.argmin(d))
        if self._singular_row(Qk[j]):                         # re-solve this pose with the previous joints as hint
            q1, f1 = self.nearest(np.asarray(Tk)[None], prev[None])
            if f1[0]:
                return q1[0], True, q1[0], None
        return W[j], True, W[j], j

    def chain_first(self, trace: dict, seed) -> tuple:
        """chain()'s state after pose 0 for another seed, from a trace of chain(): (q, found, j). Equal to the
        trace's "first" exactly when chain() from this seed gives the same joints at every pose (SP3b)."""
        lo, hi = self.lower - 1e-9, self.upper + 1e-9
        q, f, _, j = self._chain_step(np.asarray(trace["Q0"], float), np.asarray(trace["ok0"], bool),
                                      np.asarray(trace["T0"], float), np.asarray(seed, dtype=float), lo, hi)
        return np.asarray(q, dtype=float).copy(), bool(f), j

    def _same_branch_run(self, Q, ok, k, j, prev, lo, hi, block: int = 2048) -> int:
        """How many poses from k on the loop in chain() would take on branch j without a wrap at a limit, a
        singular wrist or an unsolved pose: their joints (the loop's arithmetic, in one batch) go to self._run_W.
        0 when pose k itself is not such a pose."""
        K = min(len(Q), k + block)
        B, valid = Q[k:K, j], ok[k:K, j]
        Bf = np.where(valid[:, None], B, 0.0)
        tau = 2 * math.pi
        d = np.diff(np.vstack([prev[None], Bf]), axis=0)
        Wc = prev + np.cumsum(d - tau * np.round(d / tau), axis=0)         # continuous along the branch
        Wj = Bf + tau * np.round((Wc - Bf) / tau)                          # the loop's own formula
        P = np.vstack([prev[None], Wj[:-1]])
        Qa = Q[k:K]
        Wa = Qa + tau * np.round((P[:, None, :] - Qa) / tau)
        Wa = np.where(Wa > hi, Wa - tau, Wa)
        Wa = np.where(Wa < lo, Wa + tau, Wa)
        ga = ok[k:K] & np.all((Wa >= lo) & (Wa <= hi), axis=2)
        da = np.where(ga, np.sum((Wa - P[:, None, :]) ** 2, axis=2), np.inf)
        inside = np.all((Wj >= lo) & (Wj <= hi), axis=1)
        accept = valid & inside & ga[:, j] & (np.argmin(da, axis=1) == j) & (np.abs(np.sin(Bf[:, 4])) >= 1e-6)
        m = len(accept) if accept.all() else int(np.argmin(accept))
        self._run_W = Wj[:m]
        return m

    def _singular_row(self, q) -> bool:
        return abs(math.sin(float(q[4]))) < 1e-6


def _cxx():
    """The C++ core when it has the closed-form kernels and LITHOCAM_IK_CXX is not 0, else None (numpy)."""
    if os.environ.get("LITHOCAM_IK_CXX", "1").strip().lower() in ("0", "off", "no", "false", "numpy"):
        return None
    try:
        from .core import lc
    except ImportError:
        return None
    return lc if hasattr(lc, "poe_ik") else None


def _threads(n: int) -> int:
    from .core import threads
    return threads(n)


def _signature(robot):
    return tuple((id(j), id(j.origin), id(j.axis), j.kind) for j in robot.active) + (robot.tcp_link,)


def enabled() -> bool:
    """LITHOCAM_IK=dls forces the damped least-squares solver everywhere (the reference and backup path)."""
    return os.environ.get("LITHOCAM_IK", "").strip().lower() not in ("dls", "numeric", "off", "0")


def for_robot(robot) -> Optional[AnalyticIK]:
    """The robot's closed-form solver (built once and kept on the robot), or None: not a closed-form class, or
    LITHOCAM_IK=dls."""
    if not enabled():
        return None
    sig = _signature(robot)
    if getattr(robot, "_analytic_sig", None) == sig:        # a deep copy or a changed joint has other ids
        return robot._analytic_ik
    try:
        ik = AnalyticIK(robot)
    except NotAnalytic:
        ik = None
    try:
        robot._analytic_ik = ik
        robot._analytic_sig = sig
    except AttributeError:
        pass
    return ik


def tool0_targets(robot, T: np.ndarray) -> np.ndarray:
    """TCP poses (N, 4, 4) as tool0 poses (the robot's tcp_offset removed)."""
    off = np.asarray(getattr(robot, "tcp_offset", np.eye(4)), dtype=float)
    return np.asarray(T, dtype=float) @ np.linalg.inv(off)


def solve_path(robot, targets, q0) -> Tuple[List[np.ndarray], List[bool]]:
    """TCP poses solved one after the other, each from the joints before (the first from q0), as a loop of
    robot.solve_pose calls would: in one closed-form batch when the arm has one, sample by sample otherwise."""
    targets = list(targets)
    if not targets:
        return [], []
    ik = for_robot(robot) if robot.dof == 6 else None
    if ik is None:
        qs, oks = [], []
        q = np.asarray(q0, dtype=float)
        for T in targets:
            q, ok = robot.solve_pose(T, q)
            qs.append(q)
            oks.append(bool(ok))
        return qs, oks
    TT = tool0_targets(robot, np.asarray(targets, dtype=float))
    Q, ok = ik.chain(TT, np.asarray(q0, dtype=float))     # an unreachable pose keeps the joints before it
    return list(Q), [bool(v) for v in ok]


class PoseBank:
    """Every branch of n moves x C candidate TCP poses (a spin or a roll per candidate), solved in chunks of moves
    the first time a move is asked for. solve(k, c, q) is then robot.solve_pose(pose(k, c), q) without solving
    again: the in-limit branch nearest q, or (q, False) at once where there is none, as solve_pose does.
    poses(k0, k1) -> (k1 - k0, C, 4, 4) TCP poses."""

    def __init__(self, robot, n: int, poses, chunk: int = 512):
        self.robot, self.n, self.poses, self.chunk = robot, n, poses, chunk
        self.ik = for_robot(robot)
        self.off_inv = np.linalg.inv(np.asarray(robot.tcp_offset, dtype=float))
        self._k0 = -1
        self.T = self.Q = self.ok = None

    def _load(self, k):
        k0 = (k // self.chunk) * self.chunk
        if k0 == self._k0:
            return
        k1 = min(self.n, k0 + self.chunk)
        T = np.asarray(self.poses(k0, k1), dtype=float)
        C = T.shape[1]
        Q, ok = self.ik.solve((T @ self.off_inv).reshape(-1, 4, 4))
        self.T, self.Q, self.ok = T, Q.reshape(k1 - k0, C, 8, 6), ok.reshape(k1 - k0, C, 8)
        self._k0 = k0

    def pose(self, k, c) -> np.ndarray:
        self._load(k)
        return self.T[k - self._k0, c]

    def solve(self, k, c, q, code: Optional[int] = None) -> Tuple[np.ndarray, bool]:
        """`code`: keep to that branch code (0..7, the arm and wrist configuration; round 7: the nearest branch of
        another configuration hid a same-configuration solution the caller would have taken). None: any branch."""
        self._load(k)
        i = k - self._k0
        q = np.asarray(q, dtype=float)
        Qk, okk = self.Q[i, c], self.ok[i, c]
        if code is not None and int(code) >= 0:
            okk = okk & (np.arange(len(okk)) == int(code))
        lo, hi = self.ik.lower - 1e-9, self.ik.upper + 1e-9
        W = Qk + 2 * math.pi * np.round((q - Qk) / (2 * math.pi))
        W = np.where(W > hi, W - 2 * math.pi, W)
        W = np.where(W < lo, W + 2 * math.pi, W)
        ws = getattr(self.ik, "wrist_sum", None)
        per = 1
        if W.shape[1] == 6:
            # every wind of axes 4 and 6 inside their limits (round 6: one turn each way; round 7: every whole turn
            # the range holds, a multi-turn axis 6 included), so a branch whose nearest wind breaks the combined limit
            # on axis 4 + axis 6 (wrist_sum) is taken on a wind that keeps it
            def turns(j):
                n_ = int(math.ceil(float(hi[j] - lo[j]) / (2 * math.pi))) + 1
                return np.arange(-n_, n_ + 1, dtype=float) * 2 * math.pi
            t4, t6 = turns(3), turns(5)
            per = len(t4) * len(t6)
            Wb = np.repeat(W, per, axis=0)
            Wb[:, 3] += np.tile(np.repeat(t4, len(t6)), len(W))
            Wb[:, 5] += np.tile(np.tile(t6, len(t4)), len(W))
            okb = np.repeat(okk, per)
            W = Wb
        else:
            okb = okk
        good = okb & np.all((W >= lo) & (W <= hi), axis=1) & ~wrist_sum_bad(W, ws)
        if not good.any():
            return q, False                                 # no branch inside the limits: known at once
        j = int(np.argmin(np.where(good, np.sum((W - q) ** 2, axis=1), np.inf)))
        jb = j // per
        if self.ik._singular_row(Qk[jb]):                      # the free wrist angle from q, as solve_pose does
            q1, f1 = self.ik.nearest((self.T[i, c] @ self.off_inv)[None], q[None])
            same = True
            if f1[0] and code is not None and int(code) >= 0:
                # round 8: the free-angle solution only in the configuration asked for, else the branch's own
                from .posture import classify_code
                same = int(classify_code(self.robot, np.asarray(q1[0], float)[None])[0]) == int(code)
            if f1[0] and same and not bool(wrist_sum_bad(q1[0][None], ws)[0]):
                return q1[0], True
        return W[j], True


def solve_pose(robot, target: np.ndarray, seed: Sequence[float]) -> Optional[Tuple[np.ndarray, bool]]:
    """Closed-form counterpart of Robot.solve_pose: the in-limit solution nearest the seed, or None when the robot
    has no closed form. (q, False) when the pose has no solution inside the limits."""
    ik = for_robot(robot)
    if ik is None:
        return None
    q, ok = ik.nearest(tool0_targets(robot, target)[None], np.asarray(seed, dtype=float)[None])
    return q[0], bool(ok[0])
