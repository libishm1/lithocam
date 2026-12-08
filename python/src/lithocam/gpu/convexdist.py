# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Batched distance between convex shapes with a rigorous lower and upper bound (GJK, float32 on the GPU).

What it is for. The GPU clear pre-filter (lithocam.gpu.clear) asks one question of many robot poses: is every robot
body farther from every world body than that pair's clearance plus a margin? The answer "yes" is a proof, from the
lower bound alone. Everything else (a pair not proven, a stalled GJK, a non-finite value, a full candidate buffer)
stays unanswered and goes to Bullet. Bullet-free step 2 (LITHOCAM_GPU_CONTACT=1) adds the other verdict: a pair is
certainly in contact when UB - clearance < -m, with UB the GJK upper bound of a separated pair and -depth_LB of an
overlapping one, depth_LB the lower bound of the penetration depth from EPA (epa_cpu is the float64 twin of the
kernel). A bracket that cannot be built is no claim.

Shapes: a vertex set (the convex hull of the vertices; the support function is a scan) or a cylinder along its local
z axis. A boxed shape of a Tesseract cell is a vertex set of its eight corners.

Bounds. GJK on the Minkowski difference A - B gives UB (the simplex's closest point) and LB (the largest u.w over the
iterations); lb <= distance <= ub in exact arithmetic (see _convexdist_kernels). Rounding is the only way LB can
exceed the true distance. Measured on 8,721 pairs (study 2026-12-03): float32 LB over a converged float64 twin by at
most 1.0e-7 m; the bound assumed here is ROUNDING_M = 5e-7 m (5 eps32 of coordinates up to 1.5 m), far under
PREFILTER_MARGIN_MM.

Frames. Each world link has its own frame; its pieces are stored there, each re-centred on its box centre (the
pair-local frame of GJK). The robot bodies' poses are given per sample in that world link's frame, built in float64
by the caller and cast to float32 once. float32 never sees a world coordinate beyond the cell's extent.

CPU twin: gjk_cpu is the same algorithm in float64 (numpy). The GPU path is opt-in (docs/GPU.md); without Warp or
a CUDA device, or with LITHOCAM_FORCE_CPU, `ClearProblem.notclear` raises GpuUnavailable and the caller keeps Bullet.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import available, device, warp

PREFILTER_MARGIN_MM = 1.0   # numerical safety margin of the clear rule (mm): Bullet's observed 0.26 mm distance
#                             overestimate plus float32 rounding (under 0.01 mm). Not a clearance, not a tolerance.
ROUNDING_M = 5e-7           # stated bound of float32 error on LB (m)
TOL_M = 2e-6                # GJK stops when UB - LB is under this (m)
MAXIT = 64                  # GJK iterations at most
BOX_PAD_M = 2e-5            # growth of the broadphase boxes against float32 rounding (m)
MAX_CANDIDATES = 4_000_000  # candidate pairs held per chunk; more flags the sample (not cleared)
CHUNK = 512                 # samples per kernel launch (the default; LITHOCAM_GPU_CHUNK=auto computes it, see below)
AUTO_CHUNK_CAP = 4096       # the computed chunk never exceeds this (candidate buffer, display watchdog)


def _chunk(chunk: int, bytes_per_row: int) -> int:
    """The chunk to launch with. Only the default (CHUNK) is replaced, and only when LITHOCAM_GPU_CHUNK is `auto`
    (rows from the free device memory, lithocam.gpu.devices.chunk_rows) or a positive integer. Verdicts do not depend
    on it (tests/test_gpu_devices.py)."""
    if chunk != CHUNK:
        return chunk
    from . import devices as D
    v = os.environ.get(D.ENV_CHUNK, "").strip().lower()
    if v == "auto":
        free = int(warp().get_device(device()).free_memory)
        return D.chunk_rows(free, bytes_per_row, cap=AUTO_CHUNK_CAP)
    return D.chunk_setting(env=os.environ)

KIND_MESH, KIND_CYL = 0, 1


class GpuUnavailable(RuntimeError):
    """No GPU path (Warp missing, no CUDA device, or LITHOCAM_FORCE_CPU)."""


@dataclass
class Shape:
    """A convex shape in its own frame. Mesh: `verts` (n, 3) centred on the box centre (so `half` is the box's half
    extent about the origin). Cylinder: axis z, `radius`, `half_length`."""
    kind: int
    verts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    radius: float = 0.0
    half_length: float = 0.0
    half: np.ndarray = field(default_factory=lambda: np.zeros(3))


def mesh_shape(V: np.ndarray) -> Tuple[Shape, np.ndarray]:
    """(Shape centred on its box centre, that centre in the input frame). The hull of V is the shape."""
    V = np.asarray(V, dtype=np.float64).reshape(-1, 3)
    lo, hi = V.min(0), V.max(0)
    c = 0.5 * (lo + hi)
    return Shape(KIND_MESH, V - c, 0.0, 0.0, 0.5 * (hi - lo)), c


def cylinder_shape(radius: float, length: float) -> Shape:
    return Shape(KIND_CYL, np.zeros((0, 3)), float(radius), 0.5 * float(length),
                 np.array([radius, radius, 0.5 * length], dtype=np.float64))


# ------------------------------------------------------------------------------------------ CPU twin (float64)
def _support(S: Shape, R: np.ndarray, t: np.ndarray, d: np.ndarray) -> np.ndarray:
    dl = R.T @ d
    if S.kind == KIND_MESH:
        p = S.verts[int(np.argmax(S.verts @ dl))]
    else:
        n = math.hypot(dl[0], dl[1])
        sx, sy = (S.radius * dl[0] / n, S.radius * dl[1] / n) if n > 1e-20 else (0.0, 0.0)
        p = np.array([sx, sy, S.half_length if dl[2] >= 0.0 else -S.half_length])
    return R @ p + t


def _tri_closest(a, b, c):
    ab, ac, ap = b - a, c - a, -a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return np.array([1.0, 0.0, 0.0])
    bp = -b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return np.array([0.0, 1.0, 0.0])
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return np.array([1 - v, v, 0.0])
    cp = -c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return np.array([0.0, 0.0, 1.0])
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return np.array([1 - w, 0.0, w])
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return np.array([0.0, 1 - w, w])
    den = va + vb + vc
    if abs(den) < 1e-30:
        n = [a @ a, b @ b, c @ c]
        w = np.zeros(3)
        w[int(np.argmin(n))] = 1.0
        return w
    v, w = vb / den, vc / den
    return np.array([1 - v - w, v, w])


def _face_out(a, b, c, d) -> int:
    n = np.cross(b - a, c - a)
    sp, sd = (-a) @ n, (d - a) @ n
    return 1 if (sp * sd < 0 or abs(sd) < 1e-14 * (n @ n + 1e-30)) else 0


def _simplex_closest(S: List[np.ndarray]) -> np.ndarray:
    n = len(S)
    w = np.zeros(4)
    if n == 1:
        w[0] = 1.0
    elif n == 2:
        ab = S[1] - S[0]
        den = ab @ ab
        tt = min(max(-(S[0] @ ab) / den, 0.0), 1.0) if den > 1e-30 else 0.0
        w[:2] = [1 - tt, tt]
    elif n == 3:
        w[:3] = _tri_closest(*S)
    else:
        s0, s1, s2, s3 = S
        faces = [((0, 1, 2), _face_out(s0, s1, s2, s3)), ((0, 2, 3), _face_out(s0, s2, s3, s1)),
                 ((0, 3, 1), _face_out(s0, s3, s1, s2)), ((1, 3, 2), _face_out(s1, s3, s2, s0))]
        if not any(o for _, o in faces):
            w[0] = -1.0
            return w
        best = 1e30
        for idx, o in faces:
            if o:
                t = _tri_closest(S[idx[0]], S[idx[1]], S[idx[2]])
                p = t[0] * S[idx[0]] + t[1] * S[idx[1]] + t[2] * S[idx[2]]
                q = p @ p
                if q < best:
                    best = q
                    w[:] = 0.0
                    for j, k in enumerate(idx):
                        w[k] = t[j]
    return w


def gjk_cpu_full(A: Shape, RA, tA, B: Shape, RB, tB, thr: float = math.inf, tol: float = TOL_M,
                 maxit: int = MAXIT) -> Tuple[float, float, int, int, Optional[List[np.ndarray]]]:
    """(lb, ub, iterations, status, tetrahedron) in float64: lb <= distance(A, B) <= ub in exact arithmetic. Stops
    once lb > thr. status 0 separated, 1 the simplex reaches the origin (ub = |v| < 1e-8), 2 the origin is inside the
    tetrahedron (four points of A - B; lb = ub = 0: penetration, see epa_cpu)."""
    RA, RB = np.asarray(RA, float), np.asarray(RB, float)
    tA, tB = np.asarray(tA, float), np.asarray(tB, float)
    d0 = tB - tA
    dn = float(np.linalg.norm(d0))
    d0 = d0 / dn if dn >= 1e-12 else np.array([1.0, 0.0, 0.0])
    s0 = _support(A, RA, tA, d0) - _support(B, RB, tB, -d0)
    S = [s0]
    v = s0
    ub, lb, it = float(np.linalg.norm(v)), 0.0, 0
    for k in range(maxit):
        it = k + 1
        vv = float(v @ v)
        if vv < 1e-16:
            return 0.0, math.sqrt(vv), it, 1, None
        u = v / math.sqrt(vv)
        w = _support(A, RA, tA, -u) - _support(B, RB, tB, u)
        lb = max(lb, float(u @ w))
        if lb > thr or ub - lb <= tol:
            break
        S2 = S + [w]
        wt = _simplex_closest(S2)
        if wt[0] < 0:
            return 0.0, 0.0, it, 2, S2
        vn = sum(wt[i] * S2[i] for i in range(len(S2)))
        ubn = float(np.linalg.norm(vn))
        keep = [S2[i] for i in range(len(S2)) if wt[i] > 0]
        if ubn >= ub - 1e-9:
            ub = min(ub, ubn)
            break
        ub, v, S = ubn, vn, keep
        if not S:
            break
    return lb, ub, it, 0, None


def gjk_cpu(A: Shape, RA, tA, B: Shape, RB, tB, thr: float = math.inf, tol: float = TOL_M,
            maxit: int = MAXIT) -> Tuple[float, float, int]:
    """(lb, ub, iterations): lb <= distance(A, B) <= ub in exact arithmetic, in float64. Stops once lb > thr."""
    r = gjk_cpu_full(A, RA, tA, B, RB, tB, thr, tol, maxit)
    return r[0], r[1], r[2]


# ------------------------------------------------------------------------------------ penetration depth (EPA)
EPA_MAXV = 64                # polytope vertices (the kernel's scratch); 2 V - 4 faces fit in EPA_MAXF
EPA_MAXF = 128
EPA_MAXIT = 60
EPA_TOL_M = 1e-6             # EPA stops when the support point is within this of the nearest face plane (m)
EPA_SLACK_M = 1.5e-5         # the reported depth lower bound is lowered by this (vertex-in-plane check, rounding)
EPA_VERT_TOL_M = 1e-5        # every vertex must lie within this of the inner side of every face plane
OV_CAP = 8192                # overlapping pairs queued for EPA per chunk (more: the sample is left to Bullet)


def _epa_face(V, i, j, k, c0, flip):
    a, b, c = V[i], V[j], V[k]
    n = np.cross(b - a, c - a)
    ln = float(np.linalg.norm(n))
    if not (ln > 1e-4 * np.linalg.norm(b - a) * np.linalg.norm(c - a) and ln > 1e-18):
        return None
    n = n / ln
    sd = float(n @ (c0 * -1.0 + a))
    if flip and sd < 0:
        n, j, k, sd = -n, k, j, -sd
    if sd > 0:
        return [i, j, k, n, float(n @ a)]
    return None


def _has_edge(f, p, q) -> int:
    a, b, c = f[0], f[1], f[2]
    return int((a == p and b == q) or (b == p and c == q) or (c == p and a == q))


def _epa_verify(V, F, tolv=EPA_VERT_TOL_M) -> bool:
    used = {x for f in F for x in f[:3]}
    if len(F) != 2 * len(used) - 4:
        return False
    for f in F:
        for p, q in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            if sum(_has_edge(g, q, p) for g in F) != 1 or sum(_has_edge(g, p, q) for g in F) != 1:
                return False
    for g in F:
        for v in V:
            if float(g[3] @ v) - g[4] > tolv:
                return False
    return True


def tetra_depth_cpu(S) -> float:
    """The least distance from the origin to a face plane of the tetrahedron S (positive: the origin is inside), -1
    for a degenerate one. A lower bound of the penetration depth: the tetrahedron is in A - B."""
    c0 = sum(S) / 4.0
    dm = math.inf
    for i, j, k in ((0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)):
        f = _epa_face(S, i, j, k, c0, True)
        if f is None:
            return -1.0
        dm = min(dm, f[4])
    return dm


def epa_cpu(A: Shape, RA, tA, B: Shape, RB, tB, tet, target: float = math.inf, tol: float = EPA_TOL_M,
            slack: float = EPA_SLACK_M, maxit: int = EPA_MAXIT, maxv: int = EPA_MAXV,
            maxf: int = EPA_MAXF) -> Tuple[float, float, int, int]:
    """(lb, ub, iterations, status) in float64, the algorithm of the kernel: expanding polytope P of points of
    M = A - B started from the tetrahedron `tet` (GJK's, origin inside). lb <= depth <= ub, where lb is the least
    face-plane distance of P (lowered by `slack`) and ub the least support value along a face normal. status 2:
    lb > target (the caller's claim), 1: a valid bracket, 0: none (lb = -1: a sliver face, a full buffer, a
    polytope that failed epa_verify)."""
    RA, RB = np.asarray(RA, float), np.asarray(RB, float)
    tA, tB = np.asarray(tA, float), np.asarray(tB, float)
    V = [np.asarray(p, float) for p in tet]
    c0 = sum(V) / 4.0
    F = [_epa_face(V, i, j, k, c0, True) for i, j, k in ((0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2))]
    bad = (-1.0, math.inf, 0, 0)
    if any(f is None for f in F):
        return bad
    lb, ub, it, done = -1.0, math.inf, 0, 0
    for k in range(maxit):
        it = k + 1
        fm = min(range(len(F)), key=lambda x: F[x][4])
        dm = F[fm][4]
        if not dm > 0.0:
            return (-1.0, math.inf, it, 0)
        lb = dm
        if lb - slack > target:
            done = 1
            break
        n = F[fm][3]
        w = _support(A, RA, tA, n) - _support(B, RB, tB, -n)
        h = float(w @ n)
        if not math.isfinite(h):
            return (-1.0, math.inf, it, 0)
        ub = min(ub, h)
        if h - dm <= tol:
            done = 1
            break
        vis = [float(f[3] @ w) - f[4] > 1e-9 for f in F]
        horizon = []
        for fi, f in enumerate(F):
            if not vis[fi]:
                continue
            for p, q in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                if not any(vis[gi] and gi != fi and _has_edge(g, q, p) for gi, g in enumerate(F)):
                    horizon.append((p, q))
        if len(horizon) > maxf or len(F) - sum(vis) + len(horizon) > maxf or len(V) + 1 > maxv or len(horizon) < 3:
            done = 1
            break
        F = [f for fi, f in enumerate(F) if not vis[fi]]
        V.append(w)
        wi = len(V) - 1
        news = [_epa_face(V, p, q, wi, c0, False) for p, q in horizon]
        if any(f is None for f in news):
            return bad
        F += news
    if done == 0:
        dm = min(f[4] for f in F)
        if dm > 0.0:
            lb, done = dm, 1
        else:
            return (-1.0, math.inf, it, 0)
    if not _epa_verify(V, F):
        return (-1.0, math.inf, it, 0)
    return (lb - slack, ub, it, 2 if lb - slack > target else 1)


def depth_cpu(A: Shape, RA, tA, B: Shape, RB, tB, target: float = math.inf) -> Tuple[float, float, int, int]:
    """(lb, ub, iterations, code) float64 reference of pair_depth_gpu: GJK then EPA. code -1 separated (lb, ub the
    distance bracket), -2 touching (|v| < 1e-8, no depth), 0 overlapping without a bracket, 1 overlapping with the depth
    in [lb, ub], 2 overlapping with lb over `target`."""
    lb, ub, it, st, tet = gjk_cpu_full(A, RA, tA, B, RB, tB)
    if st == 0:
        return lb, ub, it, -1
    if st == 1:
        return lb, ub, it, -2
    return epa_cpu(A, RA, tA, B, RB, tB, tet, target)

# --------------------------------------------------------------------------------------------- GPU pair bounds
def pair_bounds_gpu(shapes_a: Sequence[Shape], RA, tA, shapes_b: Sequence[Shape], RB, tB, thr: float = 1e30,
                    tol: float = TOL_M, maxit: int = MAXIT) -> np.ndarray:
    """(n, 3) float32 kernel results (lb, ub, iterations) of n explicit pairs (poses in one common frame). For tests
    and studies; the clear pre-filter uses ClearProblem."""
    if not available():
        raise GpuUnavailable("no GPU path")
    wp = warp()
    from . import _convexdist_kernels as K
    n = len(shapes_a)

    def pack(shapes):
        v0, v1, vs, off = [], [], [], 0
        for s in shapes:
            v0.append(off)
            off += len(s.verts)
            v1.append(off)
            vs.append(s.verts)
        V = np.concatenate(vs) if vs and off else np.zeros((1, 3))
        return (np.asarray(v0, np.int32), np.asarray(v1, np.int32), V.astype(np.float32),
                np.asarray([s.kind for s in shapes], np.int32), np.asarray([s.radius for s in shapes], np.float32),
                np.asarray([s.half_length for s in shapes], np.float32))
    A, B = pack(shapes_a), pack(shapes_b)
    d = device()
    arr = lambda a, t: wp.array(np.ascontiguousarray(a), dtype=t, device=d)
    out = wp.zeros(n, dtype=wp.vec3, device=d)
    wp.launch(K.pair_bounds, dim=n, inputs=[
        arr(A[3], int), arr(A[4], float), arr(A[5], float), arr(A[0], int), arr(A[1], int), arr(A[2], wp.vec3),
        arr(np.asarray(RA, np.float32).reshape(n, 3, 3), wp.mat33), arr(np.asarray(tA, np.float32).reshape(n, 3), wp.vec3),
        arr(B[3], int), arr(B[4], float), arr(B[5], float), arr(B[0], int), arr(B[1], int), arr(B[2], wp.vec3),
        arr(np.asarray(RB, np.float32).reshape(n, 3, 3), wp.mat33), arr(np.asarray(tB, np.float32).reshape(n, 3), wp.vec3),
        float(thr), float(tol), int(maxit), out], device=d)
    return out.numpy()


def pair_depth_gpu(shapes_a: Sequence[Shape], RA, tA, shapes_b: Sequence[Shape], RB, tB, tol: float = EPA_TOL_M,
                   slack: float = EPA_SLACK_M, maxit: int = MAXIT, epa_maxit: int = EPA_MAXIT) -> np.ndarray:
    """(n, 4) float32 kernel results (lb, ub, epa iterations, code) of n explicit pairs (poses in one common frame),
    full convergence (no early claim). code -1 separated (lb, ub the distance bracket), -2 touching (no depth), 0
    overlapping without a bracket, 1 overlapping with the depth in [lb, ub]. For tests and studies."""
    if not available():
        raise GpuUnavailable("no GPU path")
    wp = warp()
    from . import _convexdist_kernels as K
    n = len(shapes_a)

    def pack(shapes):
        v0, v1, vs, off = [], [], [], 0
        for s in shapes:
            v0.append(off)
            off += len(s.verts)
            v1.append(off)
            vs.append(s.verts)
        V = np.concatenate(vs) if vs and off else np.zeros((1, 3))
        return (np.asarray(v0, np.int32), np.asarray(v1, np.int32), V.astype(np.float32),
                np.asarray([s.kind for s in shapes], np.int32), np.asarray([s.radius for s in shapes], np.float32),
                np.asarray([s.half_length for s in shapes], np.float32))
    A, B = pack(shapes_a), pack(shapes_b)
    d = device()
    arr = lambda a, t: wp.array(np.ascontiguousarray(a), dtype=t, device=d)  # noqa: E731
    out = wp.zeros(n, dtype=wp.vec4, device=d)
    mv, mf = EPA_MAXV, EPA_MAXF
    sv = wp.empty(n * mv, dtype=wp.vec3, device=d)
    fa, fb, fc, fvis = (wp.empty(n * mf, dtype=int, device=d) for _ in range(4))
    hea, heb = (wp.empty(n * mf, dtype=int, device=d) for _ in range(2))
    fnr = wp.empty(n * mf, dtype=wp.vec3, device=d)
    fd = wp.empty(n * mf, dtype=float, device=d)
    wp.launch(K.pair_depth, dim=n, inputs=[
        arr(A[3], int), arr(A[4], float), arr(A[5], float), arr(A[0], int), arr(A[1], int), arr(A[2], wp.vec3),
        arr(np.asarray(RA, np.float32).reshape(n, 3, 3), wp.mat33), arr(np.asarray(tA, np.float32).reshape(n, 3), wp.vec3),
        arr(B[3], int), arr(B[4], float), arr(B[5], float), arr(B[0], int), arr(B[1], int), arr(B[2], wp.vec3),
        arr(np.asarray(RB, np.float32).reshape(n, 3, 3), wp.mat33), arr(np.asarray(tB, np.float32).reshape(n, 3), wp.vec3),
        float(tol), float(slack), int(maxit), int(epa_maxit), mv, mf, sv, fa, fb, fc, fnr, fd, fvis, hea, heb, out],
        device=d)
    return out.numpy()


# ------------------------------------------------------------------------------------- shared EPA scratch (per process)
_SCRATCH: Dict = {}


def _scratch() -> Dict:
    """The queue of overlapping pairs and the polytope scratch of EPA, one per process (OV_CAP slots)."""
    if _SCRATCH:
        return _SCRATCH
    wp, d, n = warp(), device(), OV_CAP
    mv, mf = EPA_MAXV, EPA_MAXF
    _SCRATCH.update(
        ovc=wp.zeros(1, dtype=int, device=d), ov_s=wp.empty(n, dtype=int, device=d),
        ov_ia=wp.empty(n, dtype=int, device=d), ov_ib=wp.empty(n, dtype=int, device=d),
        ov_need=wp.empty(n, dtype=float, device=d), ov_RA=wp.empty(n, dtype=wp.mat33, device=d),
        ov_tA=wp.empty(n, dtype=wp.vec3, device=d), ov_RB=wp.empty(n, dtype=wp.mat33, device=d),
        ov_tB=wp.empty(n, dtype=wp.vec3, device=d), sv=wp.empty(n * mv, dtype=wp.vec3, device=d),
        fa=wp.empty(n * mf, dtype=int, device=d), fb=wp.empty(n * mf, dtype=int, device=d),
        fc=wp.empty(n * mf, dtype=int, device=d), fvis=wp.empty(n * mf, dtype=int, device=d),
        hea=wp.empty(n * mf, dtype=int, device=d), heb=wp.empty(n * mf, dtype=int, device=d),
        fnr=wp.empty(n * mf, dtype=wp.vec3, device=d), fd=wp.empty(n * mf, dtype=float, device=d))
    return _SCRATCH


def scratch_bytes() -> int:
    """Device bytes of the EPA queue and scratch."""
    return int(OV_CAP * (4 * 4 + 4 + 2 * 36 + 2 * 12 + EPA_MAXV * 12 + EPA_MAXF * (6 * 4 + 12 + 4)))


_DUMMY: Dict = {}


def _dummy() -> Dict:
    """One-slot arrays for the kernels' contact arguments when contact mode is off."""
    if _DUMMY:
        return _DUMMY
    wp, d = warp(), device()
    _DUMMY.update(
        ovc=wp.zeros(1, dtype=int, device=d), ov_s=wp.zeros(1, dtype=int, device=d),
        ov_ia=wp.zeros(1, dtype=int, device=d), ov_ib=wp.zeros(1, dtype=int, device=d),
        ov_need=wp.zeros(1, dtype=float, device=d), ov_RA=wp.zeros(1, dtype=wp.mat33, device=d),
        ov_tA=wp.zeros(1, dtype=wp.vec3, device=d), ov_RB=wp.zeros(1, dtype=wp.mat33, device=d),
        ov_tB=wp.zeros(1, dtype=wp.vec3, device=d), sv=wp.zeros(1, dtype=wp.vec3, device=d))
    return _DUMMY


def _pair_cpu(A: Shape, RA, tA, B: Shape, RB, tB, th: float, clr: float, contact: bool) -> Tuple[bool, bool]:
    """(not proven clear, proven contact) of one pair in float64: the rule of the kernels."""
    m = PREFILTER_MARGIN_MM / 1000.0
    lb, ub, _, st, tet = gjk_cpu_full(A, RA, tA, B, RB, tB, th)
    nc = not lb > th
    ct = False
    if contact:
        if st < 2:
            ct = bool(ub < clr - m)
        else:
            need = m - clr
            ct = epa_cpu(A, RA, tA, B, RB, tB, tet, max(need, 0.0))[3] == 2
    return nc, ct


def _unpack_clearance(thr: np.ndarray, clr: Optional[np.ndarray]) -> np.ndarray:
    if clr is not None:
        return np.asarray(clr, dtype=np.float64).reshape(thr.shape)
    return np.where(thr >= 0, np.maximum(thr - PREFILTER_MARGIN_MM / 1000.0, 0.0), -1.0)


def _arr(wp, a, t):
    return wp.array(np.ascontiguousarray(a), dtype=t, device=device())


def _shape_tables(wp, shapes: Sequence[Shape]) -> Dict:
    f = np.float32
    v0, v1, vs, off = [], [], [], 0
    for s in shapes:
        v0.append(off)
        off += len(s.verts)
        v1.append(off)
        vs.append(s.verts)
    v = np.concatenate(vs) if off else np.zeros((1, 3))
    return dict(kind=_arr(wp, [s.kind for s in shapes], int), rad=_arr(wp, np.array([s.radius for s in shapes], f), float),
                hl=_arr(wp, np.array([s.half_length for s in shapes], f), float), v0=_arr(wp, v0, int),
                v1=_arr(wp, v1, int), verts=_arr(wp, v.astype(f), wp.vec3),
                half=_arr(wp, np.array([s.half for s in shapes], f), wp.vec3))


# ------------------------------------------------------------------------------------------- the clear problem
@dataclass
class Piece:
    """One convex piece of a world link, in that link's frame: a Shape and its pose (R, centre)."""
    shape: Shape
    R: np.ndarray
    centre: np.ndarray
    lo: np.ndarray            # world-link-frame box of the piece
    hi: np.ndarray


def vertex_piece(V: np.ndarray) -> Piece:
    """A piece from vertices given in the world link's frame (re-centred on its box centre; identity rotation)."""
    S, c = mesh_shape(V)
    V = np.asarray(V, dtype=np.float64)
    return Piece(S, np.eye(3), c, V.min(0), V.max(0))


def cylinder_piece(radius: float, length: float, T: np.ndarray) -> Piece:
    """A cylinder whose frame is T (4x4) in the world link's frame."""
    S = cylinder_shape(radius, length)
    R, c = np.asarray(T, float)[:3, :3], np.asarray(T, float)[:3, 3]
    e = np.abs(R) @ S.half
    return Piece(S, R, c, c - e, c + e)


class ClearProblem:
    """Robot bodies against the pieces of world links, with a threshold per (world link, body) pair in metres
    (clearance plus margin; negative: the pair is not checked). `notclear` returns, per sample, True unless every
    checked pair is proven over its threshold by the lower bound. `verdicts` also returns the contact verdict: True
    when some checked pair is certainly under its clearance by more than PREFILTER_MARGIN_MM (UB - clearance < -m,
    UB the GJK upper bound of a separated pair or -depth_LB from EPA of an overlapping one). `clr` is the clearance
    per pair (default: thr minus the margin)."""

    def __init__(self, bodies: Sequence[Shape], world: Sequence[Sequence[Piece]], thr: np.ndarray,
                 clr: Optional[np.ndarray] = None):
        self.bodies = list(bodies)
        self.world = [list(w) for w in world]
        self.thr = np.asarray(thr, dtype=np.float64).reshape(len(self.world), len(self.bodies))
        self.clr = _unpack_clearance(self.thr, clr)
        self.nb, self.nw = len(self.bodies), len(self.world)
        self.stats: Dict[str, float] = {"candidates": 0, "overflow_samples": 0, "launches": 0, "seconds": 0.0,
                                        "overlaps": 0, "overlap_overflow": 0}
        self._dev = None

    # ---------------------------------------------------------------- GPU
    def _device(self):
        if self._dev is not None:
            return self._dev
        wp = warp()
        d = device()
        arr = lambda a, t: wp.array(np.ascontiguousarray(a), dtype=t, device=d)  # noqa: E731
        bt = _shape_tables(wp, self.bodies)
        pieces = [p for w in self.world for p in w]
        pw0, pw1, n = [], [], 0
        for w in self.world:
            pw0.append(n)
            n += len(w)
            pw1.append(n)
        q0, q1, qv, o = [], [], [], 0
        for p in pieces:
            q0.append(o)
            o += len(p.shape.verts)
            q1.append(o)
            qv.append(p.shape.verts)
        pv = np.concatenate(qv) if o else np.zeros((1, 3))
        f = np.float32
        self._dev = dict(
            bkind=bt["kind"], brad=bt["rad"], bhl=bt["hl"], bv0=bt["v0"], bv1=bt["v1"], bverts=bt["verts"],
            half=bt["half"], thr=arr(self.thr.astype(f), float), clr=arr(self.clr.astype(f), float),
            pw0=arr(pw0, int), pw1=arr(pw1, int), plo=arr(np.array([p.lo for p in pieces], f), wp.vec3),
            phi=arr(np.array([p.hi for p in pieces], f), wp.vec3),
            pkind=arr([p.shape.kind for p in pieces], int), pcen=arr(np.array([p.centre for p in pieces], f), wp.vec3),
            prot=arr(np.array([p.R for p in pieces], f), wp.mat33),
            prad=arr(np.array([p.shape.radius for p in pieces], f), float),
            phl=arr(np.array([p.shape.half_length for p in pieces], f), float),
            pv0=arr(q0, int), pv1=arr(q1, int), pverts=arr(pv.astype(f), wp.vec3),
            cand_t=wp.empty(MAX_CANDIDATES, dtype=int, device=d), cand_p=wp.empty(MAX_CANDIDATES, dtype=int, device=d),
            counter=wp.zeros(1, dtype=int, device=d))
        return self._dev

    def device_bytes(self, contact: bool = False) -> int:
        """Bytes of the tables and buffers one GPU process holds for this problem (estimate); contact: with the EPA
        queue and scratch."""
        nv = sum(len(s.verts) for s in self.bodies) + sum(len(p.shape.verts) for w in self.world for p in w)
        npc = sum(len(w) for w in self.world)
        return int(nv * 12 + npc * 96 + 8 * MAX_CANDIDATES + CHUNK * self.nw * self.nb * 48 +
                   (scratch_bytes() if contact else 0))

    def verdicts(self, R: np.ndarray, t: np.ndarray, chunk: int = CHUNK, contact: bool = True
                 ) -> Tuple[np.ndarray, np.ndarray]:
        """R (n, nw, nb, 3, 3), t (n, nw, nb, 3): float64 pose of each body's box centre in each world link's frame.
        Returns (notclear, contact), each (n,) bool. notclear: True = not proven clear (Bullet must decide), False =
        every checked pair proven clear; rows with a non-finite pose are True. contact: True = some checked pair is
        certainly under its clearance by more than the margin; False = no certain contact (not: no contact). Always
        False when `contact` is off."""
        if not available():
            raise GpuUnavailable("no GPU path")
        wp = warp()
        chunk = _chunk(chunk, self.nw * self.nb * 48)
        from . import _convexdist_kernels as K
        R = np.asarray(R, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64)
        n = len(R)
        out = np.ones(n, bool)
        ct = np.zeros(n, bool)
        D = self._device()
        X = _scratch() if contact else _dummy()
        mode = 1 if contact else 0
        t0 = time.perf_counter()
        finite = np.isfinite(R).all(axis=(1, 2, 3, 4)) & np.isfinite(t).all(axis=(1, 2, 3))
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            m = s1 - s0
            dR = wp.array(np.ascontiguousarray(R[s0:s1].astype(np.float32)), dtype=wp.mat33, device=device())
            dt = wp.array(np.ascontiguousarray(t[s0:s1].astype(np.float32)), dtype=wp.vec3, device=device())
            flag = wp.zeros(m, dtype=int, device=device())
            cflag = wp.zeros(m, dtype=int, device=device())
            D["counter"].zero_()
            X["ovc"].zero_()
            wp.launch(K.broadphase, dim=m * self.nw * self.nb, inputs=[
                dR, dt, D["half"], D["thr"], D["pw0"], D["pw1"], D["plo"], D["phi"], self.nw, self.nb,
                float(BOX_PAD_M), MAX_CANDIDATES, D["counter"], D["cand_t"], D["cand_p"], flag], device=device())
            nc = int(D["counter"].numpy()[0])
            wp.launch(K.clear_pairs, dim=max(1, min(nc, MAX_CANDIDATES)), inputs=[
                D["cand_t"], D["cand_p"], D["counter"], MAX_CANDIDATES, self.nw, self.nb, dR, dt, D["bkind"],
                D["brad"], D["bhl"], D["bv0"], D["bv1"], D["bverts"], D["thr"], D["clr"], D["pkind"], D["pcen"],
                D["prot"], D["prad"], D["phl"], D["pv0"], D["pv1"], D["pverts"], float(TOL_M), int(MAXIT),
                PREFILTER_MARGIN_MM / 1000.0, float(EPA_SLACK_M), mode, flag, cflag, X["ovc"], OV_CAP, X["ov_s"],
                X["ov_ia"], X["ov_ib"], X["ov_need"], X["ov_RA"], X["ov_tA"], X["ov_RB"], X["ov_tB"], X["sv"],
                EPA_MAXV], device=device())
            if mode:
                run_epa(X, cflag, (D["bkind"], D["brad"], D["bhl"], D["bv0"], D["bv1"], D["bverts"]),
                        (D["pkind"], D["prad"], D["phl"], D["pv0"], D["pv1"], D["pverts"]), self.stats)
            out[s0:s1] = flag.numpy() != 0
            ct[s0:s1] = cflag.numpy() != 0
            self.stats["candidates"] += nc
            self.stats["launches"] += 1
            if nc > MAX_CANDIDATES:
                self.stats["overflow_samples"] += int(np.count_nonzero(out[s0:s1]))
        out |= ~finite
        ct &= finite
        self.stats["seconds"] += time.perf_counter() - t0
        return out, ct

    def notclear(self, R: np.ndarray, t: np.ndarray, chunk: int = CHUNK) -> np.ndarray:
        """(n,) bool, True = not proven clear (Bullet must decide); see `verdicts`."""
        return self.verdicts(R, t, chunk, contact=False)[0]

    # ------------------------------------------------------------ CPU float64 twin
    def verdicts_cpu(self, R: np.ndarray, t: np.ndarray, contact: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """The same two questions on the CPU in float64 (numpy GJK and EPA, all pieces whose box can be within the
        threshold). For tests: slow."""
        R, t = np.asarray(R, float), np.asarray(t, float)
        n = len(R)
        out, ct = np.zeros(n, bool), np.zeros(n, bool)
        for s in range(n):
            if not (np.isfinite(R[s]).all() and np.isfinite(t[s]).all()):
                out[s] = True
                continue
            for w in range(self.nw):
                for b in range(self.nb):
                    th = self.thr[w, b]
                    if th < 0:
                        continue
                    B = self.bodies[b]
                    Rb, c = R[s, w, b], t[s, w, b]
                    e = np.abs(Rb) @ B.half + th + BOX_PAD_M
                    for p in self.world[w]:
                        if np.any(c - e > p.hi) or np.any(c + e < p.lo):
                            continue
                        a, k = _pair_cpu(B, Rb, c - p.centre, p.shape, p.R, np.zeros(3), th, self.clr[w, b], contact)
                        out[s] |= a
                        ct[s] |= k
        return out, ct

    def notclear_cpu(self, R: np.ndarray, t: np.ndarray) -> np.ndarray:
        """The clear question on the CPU in float64; stops at the first pair not proven clear. For tests: slow."""
        R, t = np.asarray(R, float), np.asarray(t, float)
        n = len(R)
        out = np.zeros(n, bool)
        for s in range(n):
            if not (np.isfinite(R[s]).all() and np.isfinite(t[s]).all()):
                out[s] = True
                continue
            for w in range(self.nw):
                for b in range(self.nb):
                    th = self.thr[w, b]
                    if th < 0:
                        continue
                    B = self.bodies[b]
                    Rb, c = R[s, w, b], t[s, w, b]
                    e = np.abs(Rb) @ B.half + th + BOX_PAD_M
                    for p in self.world[w]:
                        if np.any(c - e > p.hi) or np.any(c + e < p.lo):
                            continue
                        lb, _, _ = gjk_cpu(B, Rb, c - p.centre, p.shape, p.R, np.zeros(3), th)
                        if not lb > th:
                            out[s] = True
                            break
                    if out[s]:
                        break
                if out[s]:
                    break
        return out


def run_epa(X: Dict, cflag, a_tabs, b_tabs, stats: Dict):
    """Launch EPA over the queued overlapping pairs of one chunk (X: _scratch()); a pair whose depth lower bound is
    over its need sets the sample's contact flag. a_tabs, b_tabs: (kind, rad, hl, v0, v1, verts) of the two shape
    tables the queue indexes."""
    wp = warp()
    from . import _convexdist_kernels as K
    ovn = int(X["ovc"].numpy()[0])
    if not ovn:
        return
    stats["overlaps"] += min(ovn, OV_CAP)
    stats["overlap_overflow"] += max(0, ovn - OV_CAP)
    wp.launch(K.epa_slots, dim=min(ovn, OV_CAP), inputs=[
        X["ovc"], OV_CAP, X["ov_s"], X["ov_ia"], X["ov_ib"], X["ov_need"], X["ov_RA"], X["ov_tA"], X["ov_RB"],
        X["ov_tB"], *a_tabs, *b_tabs, float(EPA_TOL_M), float(EPA_SLACK_M), int(EPA_MAXIT), EPA_MAXV, EPA_MAXF,
        X["sv"], X["fa"], X["fb"], X["fc"], X["fnr"], X["fd"], X["fvis"], X["hea"], X["heb"], cflag], device=device())


class SelfProblem:
    """Robot body against robot body: pairs (ia, ib) of `bodies`, a threshold (clearance plus margin) and a clearance
    per pair in metres. The caller gives the pose of body ib in the frame of body ia (both boxed-centre frames):
    R (n, npair, 3, 3), t (n, npair, 3), float64. `verdicts` returns (notclear, contact) as ClearProblem does."""

    def __init__(self, bodies: Sequence[Shape], pairs: np.ndarray, thr: np.ndarray, clr: np.ndarray):
        self.bodies = list(bodies)
        self.pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        self.thr = np.asarray(thr, dtype=np.float64).reshape(-1)
        self.clr = np.asarray(clr, dtype=np.float64).reshape(-1)
        self.npair = len(self.pairs)
        self.stats: Dict[str, float] = {"launches": 0, "seconds": 0.0, "overlaps": 0, "overlap_overflow": 0}
        self._dev = None

    def _device(self):
        if self._dev is None:
            wp = warp()
            T = _shape_tables(wp, self.bodies)
            f = np.float32
            T.update(pia=_arr(wp, self.pairs[:, 0], int), pib=_arr(wp, self.pairs[:, 1], int),
                     thr_d=_arr(wp, self.thr.astype(f), float), clr_d=_arr(wp, self.clr.astype(f), float))
            self._dev = T
        return self._dev

    def device_bytes(self, contact: bool = False) -> int:
        nv = sum(len(s.verts) for s in self.bodies)
        return int(nv * 12 + 128 * len(self.bodies) + CHUNK * self.npair * 48 + (scratch_bytes() if contact else 0))

    def verdicts(self, R: np.ndarray, t: np.ndarray, chunk: int = CHUNK, contact: bool = True
                 ) -> Tuple[np.ndarray, np.ndarray]:
        if not available():
            raise GpuUnavailable("no GPU path")
        R = np.asarray(R, dtype=np.float64).reshape(-1, self.npair, 3, 3)
        t = np.asarray(t, dtype=np.float64).reshape(-1, self.npair, 3)
        n = len(R)
        out, ct = np.zeros(n, bool), np.zeros(n, bool)
        if not self.npair or not n:
            return out, ct
        wp = warp()
        chunk = _chunk(chunk, self.npair * 48)
        from . import _convexdist_kernels as K
        D = self._device()
        X = _scratch() if contact else _dummy()
        mode = 1 if contact else 0
        t0 = time.perf_counter()
        finite = np.isfinite(R).all(axis=(1, 2, 3)) &np.isfinite(t).all(axis=(1, 2))
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            m = s1 - s0
            dR = wp.array(np.ascontiguousarray(R[s0:s1].astype(np.float32)), dtype=wp.mat33, device=device())
            dt = wp.array(np.ascontiguousarray(t[s0:s1].astype(np.float32)), dtype=wp.vec3, device=device())
            flag = wp.zeros(m, dtype=int, device=device())
            cflag = wp.zeros(m, dtype=int, device=device())
            X["ovc"].zero_()
            wp.launch(K.self_pairs, dim=m * self.npair, inputs=[
                dR, dt, D["pia"], D["pib"], D["thr_d"], D["clr_d"], D["half"], D["kind"], D["rad"], D["hl"], D["v0"],
                D["v1"], D["verts"], self.npair, float(BOX_PAD_M), float(TOL_M), int(MAXIT),
                PREFILTER_MARGIN_MM / 1000.0, float(EPA_SLACK_M), mode, flag, cflag, X["ovc"], OV_CAP, X["ov_s"],
                X["ov_ia"], X["ov_ib"], X["ov_need"], X["ov_RA"], X["ov_tA"], X["ov_RB"], X["ov_tB"], X["sv"],
                EPA_MAXV], device=device())
            if mode:
                tab = (D["kind"], D["rad"], D["hl"], D["v0"], D["v1"], D["verts"])
                run_epa(X, cflag, tab, tab, self.stats)
            out[s0:s1] = flag.numpy() != 0
            ct[s0:s1] = cflag.numpy() != 0
            self.stats["launches"] += 1
        out |= ~finite
        ct &= finite
        self.stats["seconds"] += time.perf_counter() - t0
        return out, ct

    def verdicts_cpu(self, R: np.ndarray, t: np.ndarray, contact: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """The same questions on the CPU in float64. For tests: slow."""
        R = np.asarray(R, float).reshape(-1, self.npair, 3, 3)
        t = np.asarray(t, float).reshape(-1, self.npair, 3)
        n = len(R)
        out, ct = np.zeros(n, bool), np.zeros(n, bool)
        for s in range(n):
            if not (np.isfinite(R[s]).all() and np.isfinite(t[s]).all()):
                out[s] = True
                continue
            for p in range(self.npair):
                A, B = self.bodies[self.pairs[p, 0]], self.bodies[self.pairs[p, 1]]
                th = self.thr[p]
                e = np.abs(R[s, p]) @ B.half + th + BOX_PAD_M
                c = t[s, p]
                if np.any(c - e > A.half) or np.any(c + e < -A.half):
                    continue
                a, k = _pair_cpu(A, np.eye(3), np.zeros(3), B, R[s, p], c, th, self.clr[p], contact)
                out[s] |= a
                ct[s] |= k
        return out, ct
