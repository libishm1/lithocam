# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The LSCM least-squares solve on the GPU: float32 Jacobi-preconditioned conjugate gradients on the normal
equations A^T A x = A^T b (the CGNR of src/lscm.cpp and conformal._cgnr), with Warp's sparse matrices and CG.

Everything around the solve (pins, start, assembly, normalisation) is conformal.lscm_numpy itself: this module only
passes it a solver. A is stored in float32 CSR with its transpose; the operator applies A then A^T (matrix-free
normal equations, as the C++ does). Like the C++ (true residual every 200 iterations), the CG restarts every `restart`
iterations from the true residual b - N x; without it the float32 recursive residual drifts away from the true one
and the solver stops early.

Float32 limit: the relative normal-equation residual cannot go much below about 1e-6 (unit roundoff times the
condition number of A^T A, which squares that of A), so the default tolerance is TOL32 = 1e-5 instead of the CPU's
1e-10. `info.residual` is recomputed in float64 on the CPU from the returned solution, with the CPU's definition
||A^T (b - A x)|| / ||A^T b||. The comparison against the CPU solution is in `compare()`.
"""
from __future__ import annotations

import time
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from . import available, device, warp

TOL32 = 1e-5


class WarpCGNR:
    """A solver for conformal.lscm_numpy(..., solver=...): the signature and returns of conformal._cgnr."""

    backend = "warp-float32"

    def __init__(self, tol: float = TOL32, check_every: int = 25, restart: Optional[int] = 200):
        self.tol, self.check_every, self.restart = tol, check_every, restart
        self.stats: Dict[str, float] = {}

    def __call__(self, rows, cols, vals, nrows, ncols, b, x0, tol, max_iter):
        wp = warp()
        import warp.sparse as sp
        from warp.optim import linear as L
        t0 = time.perf_counter()
        d = device()
        rows, cols = np.asarray(rows, np.int32), np.asarray(cols, np.int32)
        A = sp.bsr_from_triplets(nrows, ncols, wp.array(rows, dtype=wp.int32, device=d),
                                 wp.array(cols, dtype=wp.int32, device=d),
                                 wp.array(np.asarray(vals, np.float32), dtype=float, device=d))
        AT = sp.bsr_transposed(A)
        diag = np.bincount(cols, np.asarray(vals, float) ** 2, minlength=ncols)
        dinv = np.where(diag > 0, 1.0 / np.where(diag > 0, diag, 1), 1.0)
        atb64 = np.bincount(cols, np.asarray(vals, float) * np.asarray(b, float)[rows], minlength=ncols)
        nb = float(np.linalg.norm(atb64))
        if nb == 0.0:
            return np.zeros(ncols), 0, 0.0, True
        tmp = wp.zeros(nrows, dtype=float, device=d)
        wdinv = wp.array(dinv.astype(np.float32), dtype=float, device=d)

        def normal_mv(x, y, z, alpha, beta):
            sp.bsr_mv(A, x, tmp, alpha=1.0, beta=0.0)
            if beta != 0.0 and y.ptr != z.ptr:
                wp.copy(z, y)
            sp.bsr_mv(AT, tmp, z, alpha=alpha, beta=beta if beta != 0.0 else 0.0)

        def jacobi_mv(x, y, z, alpha, beta):
            wp.launch(_jacobi_kernel(), dim=ncols, inputs=[wdinv, x, y, z, float(alpha), float(beta)], device=d)

        N = L.LinearOperator((ncols, ncols), float, wp.get_device(d), normal_mv)
        M = L.LinearOperator((ncols, ncols), float, wp.get_device(d), jacobi_mv)
        bb = wp.array(atb64.astype(np.float32), dtype=float, device=d)
        x = wp.array(np.asarray(x0, np.float32), dtype=float, device=d)
        max_iter = max_iter if max_iter and max_iter > 0 else 4 * ncols + 100
        t1 = time.perf_counter()
        it, _, _ = L.cg(N, bb, x, tol=max(self.tol, tol), maxiter=max_iter, M=M, check_every=self.check_every,
                        use_cuda_graph=False, restart=self.restart)
        wp.synchronize_device(d)
        t2 = time.perf_counter()
        xs = x.numpy().astype(float)
        r = atb64 - np.bincount(cols, np.asarray(vals, float) *
                                np.bincount(rows, np.asarray(vals, float) * xs[cols], minlength=nrows)[rows],
                                minlength=ncols)
        res = float(np.linalg.norm(r)) / nb
        it = int(it if np.isscalar(it) else np.asarray(it.numpy()).ravel()[0])
        self.stats = {"setup_s": t1 - t0, "solve_s": t2 - t1, "iterations": it, "residual64": res}
        return xs, it, res, res <= 10 * max(self.tol, tol)


_JK = None


def _jacobi_kernel():
    global _JK
    if _JK is None:
        wp = warp()

        @wp.kernel(enable_backward=False)
        def jacobi(dinv: wp.array(dtype=float), x: wp.array(dtype=float), y: wp.array(dtype=float),
                   z: wp.array(dtype=float), alpha: float, beta: float):
            i = wp.tid()
            v = alpha * dinv[i] * x[i]
            if beta != 0.0:
                v = v + beta * y[i]
            z[i] = v
        _JK = jacobi
    return _JK


def lscm(V, F, pins: Optional[Sequence[int]] = None, normalise: bool = True, tol: float = TOL32, max_iter: int = 0,
         force_cpu: bool = False, stats: Optional[Dict] = None, restart: Optional[int] = 200):
    """conformal.lscm_numpy with the float32 GPU solve (or the numpy solve when the GPU path is off).
    Returns (uv, info)."""
    from .. import conformal
    if not available(force_cpu):
        return conformal.lscm_numpy(V, F, pins, normalise, 1e-10 if force_cpu else tol, max_iter)
    s = WarpCGNR(tol, restart=restart)
    out = conformal.lscm_numpy(V, F, pins, normalise, tol, max_iter, solver=s)
    if stats is not None:
        stats.update(s.stats)
    return out


def compare(uv_gpu: np.ndarray, uv_cpu: np.ndarray) -> Dict[str, float]:
    """Largest uv difference (model units) and relative to the uv extent."""
    d = np.linalg.norm(np.asarray(uv_gpu) - np.asarray(uv_cpu), axis=1)
    ext = float(np.ptp(np.asarray(uv_cpu), axis=0).max())
    return {"max_uv_diff": float(d.max()), "rms_uv_diff": float(np.sqrt(np.mean(d * d))),
            "max_rel_extent": float(d.max() / ext) if ext > 0 else 0.0}
