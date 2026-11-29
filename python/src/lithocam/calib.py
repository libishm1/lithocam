# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Registration maths ported from RG6-URCAP-GH (same author), relicensed under Apache-2.0 by the author.
"""Cell calibration from probed points: frames, the tool centre point, and best-fit registrations.

All functions take and return plain numpy arrays, in whatever length unit the caller uses (mm or m: the same unit
comes back). Poses are 4x4 homogeneous matrices.

**Registration of paired points** (`fit_rigid`): the rotation and translation that minimise the sum of squared
distances between the transformed source points and their targets, by Horn's closed-form unit quaternion method
(Horn 1987, doi:10.1364/JOSAA.4.000629): the optimal quaternion is the eigenvector of the largest eigenvalue of a
symmetric 4x4 matrix built from the cross-covariance. It always returns a proper rotation (det +1), with no
reflection branch.

**Similarity** (`fit_similarity`): the same rotation plus one uniform scale, c = sum(y_i . R x_i) / sum(|x_i|^2) on
centred points (Umeyama 1991, doi:10.1109/34.88573). A scale slightly above 1 on probed points is the signature of
an uncompensated probe-tip radius; the fit reports it as a diagnostic, it is not a correction.

**Unknown correspondences** (`fit_icp`): iterative closest point (Besl and McKay 1992, doi:10.1109/34.121791) from
24 starts, the proper rotations of the cube, so a part probed in any axis-aligned orientation and in any order is
found. With equal counts the assignment is one-to-one (greedy on the sorted distance list). ICP is a local method:
the 24 starts cover axis-aligned orientation differences, not every symmetric point set.

**Tool centre point** (`tcp_pivot`, `tcp_sphere`): the tool tip touches one fixed point (a pin) from several flange
orientations. Pivot calibration solves R_i t + p_i = c for the tip t (flange frame) and the pin c (base frame) by
linear least squares (Yaniv 2015, doi:10.1117/12.2081348); the sphere method fits a sphere to the flange origins
(their centre is the pin, the radius is |t|; algebraic fit as in Pratt 1987, doi:10.1145/37402.37420) and then
reads t from each pose. Four poses is the controller's usual "4-point" method; more poses average the probing error.

**Frames** (`frame_3point`, `work_frame_from_points`, `base_from_points`): the three-point frame (origin, a point on
+x, a point in the xy plane on the +y side), and best-fit frames from three or more probed points whose positions in
the wanted frame are known.

The C# originals (RigidRegistration, SimilarityRegistration, IcpRegistration and their CalibrationTests) were
written for the UR10e cell; this port keeps the method and the tests, not the cell's numbers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np


def _pts(P, name: str = "points") -> np.ndarray:
    A = np.asarray(P, dtype=float)
    if A.ndim != 2 or A.shape[1] != 3:
        A = A.reshape(-1, 3)
    if not np.all(np.isfinite(A)):
        raise ValueError("{} contain non-finite values".format(name))
    return A


@dataclass
class Fit:
    """target ~ scale * R @ source + t, with the per-point residuals of that mapping."""
    R: np.ndarray
    t: np.ndarray
    scale: float = 1.0
    residuals: np.ndarray = field(default_factory=lambda: np.zeros(0))
    correspondences: Optional[np.ndarray] = None   # ICP: target index matched by each source point
    iterations: int = 0
    trials: int = 1

    @property
    def rmse(self) -> float:
        return float(math.sqrt(np.mean(self.residuals ** 2))) if len(self.residuals) else 0.0

    @property
    def max_error(self) -> float:
        return float(np.max(self.residuals)) if len(self.residuals) else 0.0

    @property
    def T(self) -> np.ndarray:
        """4x4 of the mapping (the rotation block carries the scale when it is not 1)."""
        M = np.eye(4)
        M[:3, :3] = self.scale * self.R
        M[:3, 3] = self.t
        return M

    def apply(self, P) -> np.ndarray:
        return _pts(P) @ (self.scale * self.R).T + self.t

    def to_dict(self) -> Dict[str, object]:
        d = {"T": self.T.tolist(), "scale": self.scale, "rmse": self.rmse, "max_error": self.max_error,
             "points": int(len(self.residuals)), "residuals": [float(r) for r in self.residuals]}
        if self.correspondences is not None:
            d["correspondences"] = [int(i) for i in self.correspondences]
            d["iterations"], d["trials"] = self.iterations, self.trials
        return d


def _check_spread(P: np.ndarray, what: str):
    c = P - P.mean(axis=0)
    s = np.linalg.svd(c, compute_uv=False)
    if s[0] < 1e-12 or s[1] < 1e-9 * s[0]:
        raise ValueError("degenerate {}: the points are coincident or collinear; spread them across the "
                         "workspace (at least 3 non-collinear points)".format(what))


def _horn(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Rotation R minimising sum |R (p - pc) - (q - qc)|^2 (Horn 1987, eq. 24 and the quaternion to matrix map)."""
    S = (P - P.mean(axis=0)).T @ (Q - Q.mean(axis=0))          # S[i, j] = sum p_i q_j
    (Sxx, Sxy, Sxz), (Syx, Syy, Syz), (Szx, Szy, Szz) = S
    N = np.array([[Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx],
                  [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz],
                  [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy],
                  [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz]])
    w, V = np.linalg.eigh(N)
    q0, q1, q2, q3 = V[:, int(np.argmax(w))]
    return np.array([[q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
                     [2 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1)],
                     [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3]])


def _paired(source, target, what: str):
    P, Q = _pts(source, "source points"), _pts(target, "target points")
    if len(P) != len(Q):
        raise ValueError("source ({}) and target ({}) must have the same length".format(len(P), len(Q)))
    if len(P) < 3:
        raise ValueError("{} needs at least 3 non-collinear point pairs; got {}".format(what, len(P)))
    _check_spread(P, "source points")
    _check_spread(Q, "target points")
    return P, Q


def fit_rigid(source, target) -> Fit:
    """Best-fit rotation and translation, source[i] paired with target[i] (Horn 1987)."""
    P, Q = _paired(source, target, "rigid registration")
    R = _horn(P, Q)
    t = Q.mean(axis=0) - R @ P.mean(axis=0)
    return Fit(R, t, 1.0, np.linalg.norm(P @ R.T + t - Q, axis=1))


def fit_similarity(source, target) -> Fit:
    """Best-fit rotation, uniform scale and translation (Umeyama 1991): the probe-tip-bias diagnostic."""
    P, Q = _paired(source, target, "similarity registration")
    R = _horn(P, Q)
    X, Y = P - P.mean(axis=0), Q - Q.mean(axis=0)
    c = float(np.sum((X @ R.T) * Y) / np.sum(X * X))
    t = Q.mean(axis=0) - c * R @ P.mean(axis=0)
    return Fit(R, t, c, np.linalg.norm(c * P @ R.T + t - Q, axis=1))


def cube_rotations() -> List[np.ndarray]:
    """The 24 proper rotations that map the unit cube onto itself (signed axis permutations with det +1)."""
    out = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for sx in (1, -1):
            for sy in (1, -1):
                for sz in (1, -1):
                    M = np.zeros((3, 3))
                    for r, (c, s) in enumerate(zip(perm, (sx, sy, sz))):
                        M[r, c] = s
                    if np.linalg.det(M) > 0:
                        out.append(M)
    return out


def _assign(A: np.ndarray, B: np.ndarray, bijective: bool) -> np.ndarray:
    D2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)
    if not bijective:
        return np.argmin(D2, axis=1)
    out = np.full(len(A), -1)
    used = np.zeros(len(B), bool)
    for k in np.argsort(D2, axis=None, kind="stable"):    # greedy: the smallest free pair first
        i, j = divmod(int(k), len(B))
        if out[i] < 0 and not used[j]:
            out[i], used[j] = j, True
            if used.sum() == len(A):
                break
    return out


def fit_icp(source, target, multistart: bool = True, bijective: bool = True, max_iterations: int = 60,
            tol: float = 1e-5, similarity: bool = False) -> Fit:
    """Registration without known correspondences: ICP from the 24 cube rotations about the centroid (one start
    without multistart); the start with the lowest RMS wins. bijective: one-to-one matching when the counts are
    equal. similarity: each iteration fits a uniform scale too. tol: RMS change (input units) that stops a start."""
    P, Q = _pts(source, "source points"), _pts(target, "target points")
    if len(P) < 3 or len(Q) < 3:
        raise ValueError("ICP needs at least 3 source and 3 target points; got {} and {}".format(len(P), len(Q)))
    _check_spread(P, "source points")
    one2one = bijective and len(P) == len(Q)
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    fitter = fit_similarity if similarity else fit_rigid
    best: Optional[Fit] = None
    starts = cube_rotations() if multistart else [np.eye(3)]
    for R0 in starts:
        cur = (P - pc) @ R0.T + qc
        prev, fit, it = math.inf, None, 0
        for it in range(1, max_iterations + 1):
            a = _assign(cur, Q, one2one)
            try:
                fit = fitter(P, Q[a])
            except ValueError:                 # all matched to collinear targets: this start fails
                fit = None
                break
            cur = fit.apply(P)
            if abs(prev - fit.rmse) < tol:
                break
            prev = fit.rmse
        if fit is None:
            continue
        a = _assign(cur, Q, one2one)
        fit = Fit(fit.R, fit.t, fit.scale, np.linalg.norm(cur - Q[a], axis=1), a, it, len(starts))
        if best is None or fit.rmse < best.rmse:
            best = fit
    if best is None:
        raise ValueError("ICP failed from every start; check that both point sets have 3 or more well-spread points")
    return best


# ---------------------------------------------------------------- tool centre point
@dataclass
class TcpFit:
    tcp: np.ndarray            # tool tip in the flange (tool0) frame
    pivot: np.ndarray          # the fixed point touched, in the base frame
    residuals: np.ndarray      # per pose: distance of the predicted tip from the pivot
    method: str

    @property
    def rmse(self) -> float:
        return float(math.sqrt(np.mean(self.residuals ** 2)))

    @property
    def max_error(self) -> float:
        return float(np.max(self.residuals))

    def to_dict(self) -> Dict[str, object]:
        return {"method": self.method, "tcp": self.tcp.tolist(), "pivot": self.pivot.tolist(), "rmse": self.rmse,
                "max_error": self.max_error, "residuals": self.residuals.tolist()}


def _poses(flange_poses, n_min: int):
    F = np.asarray(flange_poses, dtype=float).reshape(-1, 4, 4)
    if len(F) < n_min:
        raise ValueError("TCP calibration needs at least {} flange poses; got {}".format(n_min, len(F)))
    Rs, ps = F[:, :3, :3], F[:, :3, 3]
    spread = max(np.degrees(np.arccos(np.clip((np.trace(Rs[0].T @ R) - 1) / 2, -1, 1))) for R in Rs)
    if spread < 5.0:
        raise ValueError("the flange orientations differ by {:.1f} deg at most; tilt the tool by 20 deg or more "
                         "between poses".format(spread))
    return Rs, ps


def tcp_pivot(flange_poses) -> TcpFit:
    """Tool tip from flange poses (base frame) that all touch one fixed point: least squares on
    [R_i  -I] [t; c] = -p_i (pivot calibration)."""
    Rs, ps = _poses(flange_poses, 3)
    A = np.concatenate([np.concatenate([R, -np.eye(3)], axis=1) for R in Rs])
    x, *_ = np.linalg.lstsq(A, -ps.reshape(-1), rcond=None)
    if np.linalg.matrix_rank(A) < 6:
        raise ValueError("the flange orientations do not determine the tip (rotations about one axis only); "
                         "tilt about two different axes")
    t, c = x[:3], x[3:]
    return TcpFit(t, c, np.linalg.norm(np.einsum("nij,j->ni", Rs, t) + ps - c, axis=1), "pivot")


def tcp_sphere(flange_poses) -> TcpFit:
    """Tool tip from the same poses by fitting a sphere to the flange origins (centre = the pivot), then
    t = mean R_i^T (c - p_i). Needs 4 or more poses whose flange origins are not coplanar."""
    Rs, ps = _poses(flange_poses, 4)
    A = np.concatenate([2 * ps, np.ones((len(ps), 1))], axis=1)
    if np.linalg.matrix_rank(A, tol=1e-9 * max(1.0, float(np.abs(ps).max()))) < 4:
        raise ValueError("the flange origins are coplanar: vary the tilt between poses, not only the direction")
    x, *_ = np.linalg.lstsq(A, (ps ** 2).sum(axis=1), rcond=None)
    c = x[:3]
    ts = np.einsum("nji,nj->ni", Rs, c - ps)                  # R_i^T (c - p_i)
    t = ts.mean(axis=0)
    return TcpFit(t, c, np.linalg.norm(np.einsum("nij,j->ni", Rs, t) + ps - c, axis=1), "sphere")


# ---------------------------------------------------------------- frames
def frame_3point(origin, x_point, xy_point) -> np.ndarray:
    """4x4 frame: origin, +x towards x_point, xy plane through xy_point (on the +y side)."""
    o, a, b = (np.asarray(v, dtype=float).reshape(3) for v in (origin, x_point, xy_point))
    x = a - o
    if np.linalg.norm(x) < 1e-12:
        raise ValueError("the x point coincides with the origin")
    x /= np.linalg.norm(x)
    z = np.cross(x, b - o)
    if np.linalg.norm(z) < 1e-9 * max(1.0, np.linalg.norm(b - o)):
        raise ValueError("the xy-plane point lies on the x axis")
    z /= np.linalg.norm(z)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, o
    return T


@dataclass
class FrameFit:
    T: np.ndarray              # the frame in the probing (robot base or world) frame
    rigid: Fit                 # the fit that gave it (residuals in input units)
    scale: float               # similarity scale of the same points (probe-tip-bias diagnostic)
    method: str

    def to_dict(self) -> Dict[str, object]:
        return {"T": self.T.tolist(), "method": self.method, "rmse": self.rigid.rmse,
                "max_error": self.rigid.max_error, "residuals": self.rigid.residuals.tolist(),
                "similarity_scale": self.scale,
                "correspondences": None if self.rigid.correspondences is None
                else [int(i) for i in self.rigid.correspondences]}


def work_frame_from_points(nominal, probed, method: str = "pairs") -> FrameFit:
    """The work frame in the robot base frame from points known in the work frame (nominal, e.g. stock corners from
    CAD) and the same points probed by the robot (base frame, same unit). method: 'pairs' (probed[i] is nominal[i]),
    'icp' (order unknown) or 'three' (exactly origin, x point, xy point probed; nominal ignored)."""
    if method == "three":
        P = _pts(probed)
        if len(P) != 3:
            raise ValueError("method 'three' takes exactly 3 probed points: origin, a point on +x, a point in xy")
        T = frame_3point(*P)
        return FrameFit(T, Fit(T[:3, :3], T[:3, 3], 1.0, np.zeros(3)), 1.0, "three")
    if method == "pairs":
        rig = fit_rigid(nominal, probed)
        sim = fit_similarity(nominal, probed)
    elif method == "icp":
        rig = fit_icp(nominal, probed)
        sim = fit_icp(nominal, probed, similarity=True)
    else:
        raise ValueError("method is 'pairs', 'icp' or 'three' (got '{}')".format(method))
    return FrameFit(rig.T, rig, sim.scale, method)


def base_from_points(in_base, in_world) -> FrameFit:
    """The robot base frame in the world (cell) frame from points measured in both (e.g. a tracker sees points the
    robot touches): T_world_base."""
    rig = fit_rigid(in_base, in_world)
    return FrameFit(rig.T, rig, fit_similarity(in_base, in_world).scale, "pairs")
