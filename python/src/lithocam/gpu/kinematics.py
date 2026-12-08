# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Batch forward kinematics and closed-form IK (every branch) of UR and OPW arms on the GPU, float32.

The model is the one of studio.analytic_ik.AnalyticIK (joint axes, axis points and the tool0 pose at zero read from
the URDF; the class tests and the wrist points computed there in float64). This module copies those parameters to
the device in float32 and runs the same algebra per pose (lithocam/gpu/_ik_kernels.py).

Float32 bounds (measured by tests/test_gpu_equivalence.py and tools/bench_gpu.py on 10^5 random joint vectors):
  * FK: the position error grows with the reach (unit roundoff 6e-8 times a chain of about 3 m and 6 rotations);
    the default VERIFY_M32 below sits two orders of magnitude above the measured error.
  * IK: every branch is verified by float32 FK against VERIFY_M32 (position, m) and VERIFY_RAD32 (Frobenius norm of
    the rotation difference). These are float32 tolerances, five orders looser than the float64 CPU solver's 1e-8.
    A branch near an elbow or wrist singularity (an arc cosine near +-1) loses about half its digits in float32,
    so its joints can sit up to about 1e-3 rad from the float64 branch while the pose still closes to about 2e-6 m.
    Float32 joints never meet the CPU solver's 1e-8 closure; a caller that needs it re-solves the chosen branch on
    the CPU (`verify64` checks a batch in float64).
Branch completeness and the joint error against the CPU solver are reported by `compare()`.

The CPU solver stays the reference and the default: `solve(..., force_cpu=True)` or LITHOCAM_FORCE_CPU=1 runs it,
and so does a machine without warp or CUDA.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from . import available, device, warp

VERIFY_M32 = 2e-5        # FK closure required of a float32 branch: position (m)
VERIFY_RAD32 = 2e-4      # and rotation (Frobenius norm of the rotation difference)
SINGULAR32 = 1e-5        # projected length below which a subproblem has a free angle (float32)
ACOS_TOL32 = 2e-6        # an arc cosine argument up to 1 + this is taken as 1 (float32)


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


class GpuIK:
    """Float32 GPU twin of an AnalyticIK (studio.analytic_ik). `ik` is the CPU solver (the parameter source and the
    fallback)."""

    def __init__(self, ik, force_cpu: bool = False):
        self.ik = ik
        self.kind = ik.kind
        self.gpu = available(force_cpu)
        if not self.gpu:
            return
        wp = warp()
        from . import _ik_kernels as K
        self._K = K
        self._wp = wp
        d = device()
        self.w = wp.array(_f32(ik.w), dtype=wp.vec3, device=d)
        self.p = wp.array(_f32(ik.p), dtype=wp.vec3, device=d)
        self.MR = wp.mat33(*_f32(ik.M[:3, :3]).ravel())
        self.Mt = wp.vec3(*_f32(ik.M[:3, 3]))
        self.MinvR = wp.mat33(*_f32(ik.Minv[:3, :3]).ravel())
        self.Minvt = wp.vec3(*_f32(ik.Minv[:3, 3]))
        if self.kind == "opw":
            self.extra = (wp.vec3(*_f32(ik.W)), wp.vec3(*_f32(ik.W_tool)), wp.vec3(*_f32(ik.a6)))
        else:
            self.extra = (wp.vec3(*_f32(ik.P45)), wp.vec3(*_f32(ik.P56)), wp.vec3(*_f32(ik.P56_tool)),
                          wp.vec3(*_f32(ik.a4)))

    # ------------------------------------------------------------ forward kinematics
    def fk(self, Q: np.ndarray, force_cpu: bool = False) -> np.ndarray:
        """(K, 4, 4) tool0 poses (float64 array holding float32 values) of joint rows Q (K, 6)."""
        Q = np.asarray(Q, dtype=float).reshape(-1, 6)
        if not self.gpu or not available(force_cpu):
            return self.ik.fk(Q)
        wp, K = self._wp, self._K
        n = len(Q)
        q = wp.array(_f32(Q), dtype=float, device=device())
        R = wp.empty(n, dtype=wp.mat33, device=device())
        t = wp.empty(n, dtype=wp.vec3, device=device())
        wp.launch(K.fk_kernel, dim=n, inputs=[q, self.w, self.p, self.MR, self.Mt], outputs=[R, t], device=device())
        T = np.zeros((n, 4, 4))
        T[:, :3, :3] = R.numpy()
        T[:, :3, 3] = t.numpy()
        T[:, 3, 3] = 1.0
        return T

    # ------------------------------------------------------------ inverse kinematics
    def solve(self, T: np.ndarray, hint: Optional[np.ndarray] = None, force_cpu: bool = False,
              errors: bool = False):
        """All branches of the tool0 poses T (N, 4, 4): (Q (N, 8, 6) in [-pi, pi), valid (N, 8)), as
        AnalyticIK.solve, valid = verified by float32 FK within VERIFY_M32 / VERIFY_RAD32. errors=True also
        returns the float32 FK closure (N, 8, 2): position (m), rotation."""
        T = np.asarray(T, dtype=float).reshape(-1, 4, 4)
        n = len(T)
        if not self.gpu or not available(force_cpu):
            Q, V = self.ik.solve(T, hint)
            return (Q, V, None) if errors else (Q, V)
        wp, K = self._wp, self._K
        h = np.zeros((n, 6)) if hint is None else np.broadcast_to(np.asarray(hint, float), (n, 6))
        Rs = wp.array(_f32(T[:, :3, :3]), dtype=wp.mat33, device=device())
        ts = wp.array(_f32(T[:, :3, 3]), dtype=wp.vec3, device=device())
        hh = wp.array(_f32(h), dtype=float, device=device())
        Q = wp.empty((n, 8, 6), dtype=float, device=device())
        V = wp.empty((n, 8), dtype=wp.int32, device=device())
        E = wp.empty((n, 8, 2), dtype=float, device=device())
        tol = [SINGULAR32, ACOS_TOL32, VERIFY_M32, VERIFY_RAD32]
        if self.kind == "opw":
            kern, inp = K.ik_opw_kernel, [Rs, ts, hh, self.w, self.p, self.MR, self.Mt, self.MinvR, *self.extra, *tol]
        else:
            kern, inp = K.ik_ur_kernel, [Rs, ts, hh, self.w, self.p, self.MR, self.Mt, self.MinvR, self.Minvt,
                                         *self.extra, *tol]
        wp.launch(kern, dim=n, inputs=inp, outputs=[Q, V, E], device=device())
        Qn = Q.numpy().astype(float)
        Vn = V.numpy().astype(bool)
        return (Qn, Vn, E.numpy()) if errors else (Qn, Vn)

    def verify64(self, T: np.ndarray, Q: np.ndarray) -> np.ndarray:
        """(N, 8) the float64 closure check of analytic_ik on the joints Q (N, 8, 6)."""
        from ..studio import analytic_ik as A
        n = len(T)
        fin = np.all(np.isfinite(Q), axis=2)
        F = self.ik.fk(np.where(fin[..., None], Q, 0.0).reshape(-1, 6)).reshape(n, 8, 4, 4)
        dp = np.linalg.norm(F[..., :3, 3] - T[:, None, :3, 3], axis=-1)
        dr = np.linalg.norm(F[..., :3, :3] - T[:, None, :3, :3], axis=(-2, -1))
        return fin & (dp < A.VERIFY_M) & (dr < A.VERIFY_RAD)


def compare(ik, Q: np.ndarray, gik: Optional[GpuIK] = None) -> Dict[str, float]:
    """Equivalence of the GPU solver against the CPU AnalyticIK on the joint rows Q (N, 6): FK pose error, branch
    completeness (CPU-valid branches the GPU also returns valid, per branch code), extra GPU branches, the joint
    difference on branches valid in both, and whether every source joint vector is among the GPU branches."""
    gik = gik or GpuIK(ik)
    Q = np.asarray(Q, dtype=float)
    T64 = ik.fk(Q)
    T32 = gik.fk(Q)
    fk_dp = np.linalg.norm(T32[:, :3, 3] - T64[:, :3, 3], axis=1)
    fk_dr = np.linalg.norm(T32[:, :3, :3] - T64[:, :3, :3], axis=(1, 2))
    Sc, Vc = ik.solve(T64)
    Sg, Vg, E = gik.solve(T64, errors=True)
    both = Vc & Vg
    dq = np.abs(np.remainder(Sg - Sc + np.pi, 2 * np.pi) - np.pi).max(axis=2)
    src = np.abs(np.remainder(Sg - Q[:, None, :] + np.pi, 2 * np.pi) - np.pi).max(axis=2)
    V64 = gik.verify64(T64, Sg)
    out = {
        "n": int(len(Q)),
        "fk_pos_max_m": float(fk_dp.max()), "fk_pos_p99_m": float(np.percentile(fk_dp, 99)),
        "fk_rot_max": float(fk_dr.max()),
        "cpu_valid": int(Vc.sum()), "gpu_valid": int(Vg.sum()),
        "completeness": float(both.sum() / max(Vc.sum(), 1)),          # CPU-valid branches also GPU-valid
        "missed": int((Vc & ~Vg).sum()), "extra": int((Vg & ~Vc).sum()),
        "dq_max_rad": float(dq[both].max()) if both.any() else 0.0,
        "dq_p99_rad": float(np.percentile(dq[both], 99)) if both.any() else 0.0,
        "dq_gt_1e-3": int((both & (dq > 1e-3)).sum()),
        # of those: near a wrist singularity (|sin q5| < 1e-2, the free q4/q6 split) or an elbow one (|sin q3| < 1e-2)
        "dq_gt_1e-3_near_wrist_singular": int((both & (dq > 1e-3) & (np.abs(np.sin(Sc[..., 4])) < 1e-2)).sum()),
        "dq_gt_1e-3_near_elbow_singular": int((both & (dq > 1e-3) & (np.abs(np.sin(Sc[..., 2])) < 1e-2)).sum()),
        "dq_max_rad_away_from_singular": float(dq[both & (np.abs(np.sin(Sc[..., 4])) >= 1e-2)
                                                 & (np.abs(np.sin(Sc[..., 2])) >= 1e-2)].max()) if both.any() else 0.0,
        "missed_near_singular": int((Vc & ~Vg & ((np.abs(np.sin(Sc[..., 4])) < 1e-2)
                                                | (np.abs(np.sin(Sc[..., 2])) < 1e-2))).sum()),
        "gpu_closure_pos_max_m": float(E[..., 0][Vg].max()) if Vg.any() else 0.0,
        "gpu_closure_rot_max": float(E[..., 1][Vg].max()) if Vg.any() else 0.0,
        "source_found": float(np.mean(np.where(Vg, src, np.inf).min(axis=1) < 1e-3)),
        "gpu_branches_pass_float64_check": int(V64.sum()),
        "poses_with_all_cpu_branches": float(np.mean(np.all(~Vc | Vg, axis=1))),
    }
    return out
