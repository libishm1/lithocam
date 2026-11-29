# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from points-as-tori (Feng, Gkioulekas, Crane), MIT License.
#   Source: github.com/nzfeng/points-as-tori, commit 253bf9f (2026-07-29): src/cpp/torus_distance.cpp (torus from
#   fundamental-form coefficients, torus signed distance and gradient, the exponentially weighted blend over the
#   k nearest points) and src/pointsastori/network.py (FundamentalFormPredictor forward pass and input features).
#   Paper: N. Feng, I. Gkioulekas, K. Crane, "Points as Tori: Fast Pointwise Signed Distance for Point Clouds",
#   ACM Trans. Graph. 45(4), 2026, doi 10.1145/3811385.
#   The ported portions are Copyright (c) 2026 Nicole Feng and are used under the MIT License:
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
#   documentation files (the "Software"), to deal in the Software without restriction, including without limitation
#   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
#   to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#   The above copyright notice and this permission notice shall be included in all copies or substantial portions of
#   the Software.
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
#   THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
#   CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
#   IN THE SOFTWARE.
"""Signed distance straight from an oriented point cloud, no mesh: the Points-as-Tori method (PAT), numpy only.

Method (Feng, Gkioulekas and Crane 2026):
  1. at every point p_i with unit normal n_i, a quadric height function over the tangent plane,
     Q(s, t) = a00 + a10 s + a01 t + a20 s^2 + a11 s t + a02 t^2 (the fundamental forms of the surface at p_i);
  2. from it the principal curvatures and directions, and the torus that osculates the surface at p_i: tube radius
     1/|k_max|, ring radius 1/|k_min| -/+ the tube radius, signed so that the torus distance is + outside;
  3. at a query q, the k_eval nearest points (32 in PAT) and the blend
        d(q) = sum_i w_i g_i(q) / sum_i w_i,   w_i = exp(-lambda (|q - p_i| - shift)),
     g_i the signed distance to torus i, shift half the distance to the farthest of the k points,
     lambda = 64 / shift; the gradient is the exact derivative of that blend.
Each query costs k torus distances, so the field can be read at any point and any resolution.

Forms (step 1):
  "jet"  (default) a weighted least-squares fit of the heights of the k_fit neighbours in the tangent frame of n_i
         plus, by default, the slopes their normals imply (an osculating jet; Cazals and Pouget 2005, doi
         10.1016/j.cagd.2004.09.004). Not in PAT, whose README says classical torus fits "proved inadequate";
         python/tests/test_pointsdf.py measures where this one holds (spheres, tori, boxes, noise, holes).
  "pat"  PAT's network (FundamentalFormPredictor: 8 transformer blocks, 64 neighbours) ported to a numpy float32
         forward pass. It needs the trained weights: `pat_weights_from_pickle` converts the repository's
         models/FundamentalFormPredictor.pkl to an .npz without flax or jax (restricted unpickler).

Deviations from the source, all stated here:
  * nearest neighbours by an exact hashed grid built on lithocam.surfcompare.GridNN (nanoflann k-d tree in PAT);
  * |curvature| >= kappa_floor (default 1e-6 / bounding-box diagonal) instead of PAT's 1e-10: a flat patch becomes a
    sphere or torus of radius <= 1e6 diagonals, so the float64 cancellation in |q - c| - r stays below 1e-10
    diagonals whatever the units;
  * principal curvatures and directions by a stable 2x2 symmetric eigen solve; PAT's closed-form eigenvectors give
    one direction twice when the second form is diagonal in the tangent frame with a20 < a02 (see
    `tori_from_forms`), elsewhere the two agree;
  * the torus sign is + exactly when k_max < 0 (PAT: k_max < 0 and k_min != 0; they differ only at k_min == 0), and
    the ring radius follows the centre side, zero curvatures included (PAT: 1/0 = inf tube radius, sgn(0) = 0);
  * at saddle points PAT puts the torus axis on the side given by the sign of k_max, which flips the local sign of
    the field (see `tori_from_forms`); fitted forms use the side of the k_min curvature centre ("geometric"), the
    network keeps PAT's rule ("pat"), since it was trained through it;
  * estimated normals get a majority-vote clean-up of isolated flips (`consistent_normals`);
  * the blend weights are normalised by the nearest point instead of `shift` (same ratios, no overflow);
  * `sdf_stock` evaluates the field only in a narrow band around the samples; beyond it the value is the band clamp
    (SdfStock keeps a clamped band anyway) and the sign comes from the band voxels around each connected far piece.

What PAT needs and where it fails (its README, "Areas of improvement"): consistently oriented normals (flipped normals
flip the local sign); the network was trained on clean 2048-point clouds, and density far from that, noise, outliers
and missing data are out of its distribution. A hole is bridged by the tori at its rim (a smooth fill, not data):
mask what the scan did not see with `PointSdf.covered` (or the exact `coverage` distance). Sharp edges are rounded
over about one fit radius (the k_fit neighbourhood).

Scan-to-rework helpers (ZeMA, IEEE CASE: excess material = scan outside the design by more than a threshold; edge
noise removed with the angle criterion): `boundary_points` (largest angular gap between neighbours projected on the
PCA tangent plane: > 90 deg boundary, > 180 deg corner), `rework_mask`, `regions`.
"""
from __future__ import annotations

import math
import pickle
import time
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from . import surfcompare as sc

_EPS = 1e-10                                  # PAT's NAN_EPSILON
_TINY = 1e-300
_OFFS = np.array([(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)], np.int64)


# ---------------------------------------------------------------- k nearest neighbours (exact, hashed grid)
def knn_cell(P: np.ndarray, k: int, sample: int = 1000) -> float:
    """Grid cell for k-NN queries near the sample: 1.05 x the 95th percentile of the k-th neighbour distance of up to
    `sample` points (searched from a bounding-box guess, spacing * sqrt(k / pi))."""
    P = np.asarray(P, float)
    c0 = max(0.6 * sc._spacing(P) * math.sqrt(max(k, 1) / math.pi), 1e-9)
    if len(P) <= k:
        return c0
    S = P if len(P) <= sample else P[np.random.default_rng(0).choice(len(P), sample, replace=False)]
    D, _ = knn(P, S, k, sc.GridNN(P, c0))
    return max(1.05 * float(np.percentile(D[:, -1], 95)), 1e-9)


def knn(P: np.ndarray, Q: np.ndarray, k: int, nn: Optional[sc.GridNN] = None, budget: int = 4_000_000
        ) -> Tuple[np.ndarray, np.ndarray]:
    """(distances (m, k) ascending, indices (m, k)) of the k nearest points of P for every row of Q; exact.
    Candidates are the points in the 27 grid cells around a query; the answer is exact when the k-th distance is
    within the cell size (every closer point lies in those cells), else the query is repeated on a grid twice as
    coarse (GridNN's own rule). `nn` is a GridNN on P (reused between calls)."""
    P = np.asarray(P, float)
    Q = np.asarray(Q, float).reshape(-1, 3)
    k = int(min(max(k, 1), len(P)))
    if nn is None:
        nn = sc.GridNN(P, knn_cell(P, k))
    m = len(Q)
    D = np.full((m, k), np.inf)
    I = np.full((m, k), -1, np.int64)
    if m == 0:
        return D, I
    lo = np.minimum(P.min(0), Q.min(0))
    hi = np.maximum(P.max(0), Q.max(0))
    ext = float(np.linalg.norm(hi - lo))
    todo = np.arange(m)
    g = nn
    while len(todo):
        d, i = _knn_grid(g, Q[todo], k, budget)
        D[todo], I[todo] = d, i
        if g.cell >= ext:                          # every point lies in the 27 cells: exact
            break
        todo = todo[~(d[:, -1] <= g.cell)]
        if len(todo):
            if g._coarse is None:
                g._coarse = sc.GridNN(P, g.cell * 2.0)
            g = g._coarse
    return D, I


def _knn_grid(g: sc.GridNN, Q: np.ndarray, k: int, budget: int) -> Tuple[np.ndarray, np.ndarray]:
    m = len(Q)
    c = np.floor((Q - g.o) / g.cell).astype(np.int64)
    keys = g._keys((c[:, None, :] + _OFFS[None]).reshape(-1, 3))
    pos = np.minimum(np.searchsorted(g.ukeys, keys), len(g.ukeys) - 1)
    hit = g.ukeys[pos] == keys
    st = np.where(hit, g.start[pos], 0).reshape(m, 27)
    ct = np.where(hit, g.count[pos], 0).reshape(m, 27)
    tot = ct.sum(1)
    D = np.full((m, k), np.inf)
    I = np.full((m, k), -1, np.int64)
    srt = np.argsort(tot, kind="stable")
    ts = tot[srt]
    a = 0
    while a < m:
        n = max(1, int(budget // max(int(ts[a]), 1)))
        while n > 1 and n * int(ts[min(a + n, m) - 1]) > budget:
            n //= 2
        rows = srt[a: a + n]
        a += n
        W = int(tot[rows].max())
        if W == 0:
            continue
        cnt = ct[rows].ravel()
        sto = st[rows].ravel()
        rep = np.repeat(np.arange(len(cnt)), cnt)
        within = np.arange(len(rep)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        pidx = g.order[sto[rep] + within]
        r = rep // 27
        tr = tot[rows]
        col = np.arange(len(rep)) - np.repeat(np.cumsum(tr) - tr, tr)
        dist = np.linalg.norm(g.P[pidx] - Q[rows][r], axis=1)
        M = np.full((len(rows), W), np.inf)
        J = np.full((len(rows), W), -1, np.int64)
        M[r, col] = dist
        J[r, col] = pidx
        if W > k:
            part = np.argpartition(M, k - 1, axis=1)[:, :k]
            M = np.take_along_axis(M, part, 1)
            J = np.take_along_axis(J, part, 1)
        o = np.argsort(M, axis=1, kind="stable")
        M = np.take_along_axis(M, o, 1)
        J = np.take_along_axis(J, o, 1)
        kk = min(k, W)
        D[rows, :kk] = M[:, :kk]
        I[rows, :kk] = J[:, :kk]
    return D, I


def within(P: np.ndarray, Q: np.ndarray, radius: float, nn: Optional[sc.GridNN] = None) -> np.ndarray:
    """True for every row of Q with a point of P within `radius` (one pass on a grid of cell `radius`)."""
    P = np.asarray(P, float)
    if nn is None or nn.cell != float(radius):
        nn = sc.GridNN(P, float(radius))
    d, _ = _knn_grid(nn, np.asarray(Q, float).reshape(-1, 3), 1, 4_000_000)
    return d[:, 0] <= radius


def _self_first(I: np.ndarray) -> np.ndarray:
    """Put each row's own index first (ties at distance 0 can order duplicates before it)."""
    I = I.copy()
    me = np.arange(len(I))
    bad = np.flatnonzero(I[:, 0] != me)
    for r in bad:
        j = np.flatnonzero(I[r] == r)
        if len(j):
            I[r, j[0]] = I[r, 0]
        else:
            I[r, -1] = I[r, 0]
        I[r, 0] = r
    return I


# ---------------------------------------------------------------- frames and forms
def tangent_basis(N: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """PAT's orthonormal_basis(n, 0): u = (0,1,0) if |n_x| > 0.9 else (1,0,0); s = n x u / |.|, t = n x s."""
    N = np.asarray(N, float)
    n = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), _EPS)
    u = np.zeros_like(n)
    big = np.abs(n[..., 0]) > 0.9
    u[..., 1] = big
    u[..., 0] = ~big
    s = np.cross(n, u)
    s /= np.maximum(np.linalg.norm(s, axis=-1, keepdims=True), _EPS)
    return s, np.cross(n, s)


def jet_forms(P: np.ndarray, N: np.ndarray, k: int = 32, normal_weight: float = 1.0,
              nn: Optional[sc.GridNN] = None, chunk: int = 50000) -> np.ndarray:
    """(n, 6) quadric coefficients in PAT's order (a00, a01, a10, a11, a02, a20) of Q(s, t) over the tangent frame of
    each point (s, t from `tangent_basis`), by weighted least squares on the k nearest points: heights, and (weight
    normal_weight) the slopes -n_s/n_n, -n_t/n_n of their normals where n_n > 0.5. Weights exp(-2 (d / d_k)^2)."""
    P = np.asarray(P, float)
    N = np.asarray(N, float)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), _TINY)
    k = int(min(max(k, 6), len(P)))
    D, I = knn(P, P, k, nn)
    S_, T_ = tangent_basis(N)
    out = np.empty((len(P), 6))
    for a in range(0, len(P), chunk):
        sl = slice(a, min(a + chunk, len(P)))
        d, idx = D[sl], I[sl]
        h = np.maximum(d[:, -1], 1e-12)[:, None]
        V = P[idx] - P[sl][:, None, :]
        n0, s0, t0 = N[sl][:, None, :], S_[sl][:, None, :], T_[sl][:, None, :]
        x = np.sum(V * s0, -1) / h
        y = np.sum(V * t0, -1) / h
        z = np.sum(V * n0, -1) / h
        w = np.exp(-2.0 * (d / h) ** 2)
        one, zero = np.ones_like(x), np.zeros_like(x)
        A = np.stack([one, x, y, x * x, x * y, y * y], -1)              # (b, k, 6): b00 b10 b01 b20 b11 b02
        M = np.einsum("bk,bki,bkj->bij", w, A, A)
        r = np.einsum("bk,bki,bk->bi", w, A, z)
        if normal_weight > 0:
            Nj = N[idx]
            nn_ = np.sum(Nj * n0, -1)
            ok = nn_ > 0.5
            wn = np.where(ok, w * normal_weight, 0.0)
            den = np.where(ok, nn_, 1.0)
            gx = -np.sum(Nj * s0, -1) / den
            gy = -np.sum(Nj * t0, -1) / den
            Ax = np.stack([zero, one, zero, 2 * x, y, zero], -1)
            Ay = np.stack([zero, zero, one, zero, x, 2 * y], -1)
            M += np.einsum("bk,bki,bkj->bij", wn, Ax, Ax) + np.einsum("bk,bki,bkj->bij", wn, Ay, Ay)
            r += np.einsum("bk,bki,bk->bi", wn, Ax, gx) + np.einsum("bk,bki,bk->bi", wn, Ay, gy)
        M += np.eye(6)[None] * (1e-9 * np.trace(M, axis1=1, axis2=2)[:, None, None] + 1e-30)
        b = np.linalg.solve(M, r[..., None])[..., 0]
        hh = h[:, 0]
        out[sl, 0] = b[:, 0] * hh           # a00
        out[sl, 1] = b[:, 2]                # a01 (t)
        out[sl, 2] = b[:, 1]                # a10 (s)
        out[sl, 3] = b[:, 4] / hh           # a11
        out[sl, 4] = b[:, 5] / hh           # a02 (t^2)
        out[sl, 5] = b[:, 3] / hh           # a20 (s^2)
    return out


def tori_from_forms(P: np.ndarray, N: np.ndarray, C: np.ndarray, kappa_floor: float, centre: str = "geometric"
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(centres (n,3), unit axes (n,3), ring radii R (n,), signed tube radii r (n,)) of the osculating tori, from the
    form coefficients C (n, 6) in PAT's order (TorusDistanceField::get_torus_parameters_python and
    fit_torus_at_point).

    centre "pat": PAT's centre p + a00 n - (s / |k_min|) n*, s = +1 when k_max < 0 (convex). At a saddle point
    (k_max and k_min of opposite signs) that puts the torus axis on the wrong side of the surface and the local sign
    flips (worked out in the tests: a flat face whose fitted curvatures differ in sign by noise reads -d). The
    network was trained through this formula, so forms="pat" keeps it. centre "geometric" (default for fitted forms):
    the axis lies on the side of the k_min curvature centre, s_min = +1 when k_min < 0; identical to PAT when both
    curvatures have the same sign."""
    P = np.asarray(P, float)
    N = np.asarray(N, float)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), _TINY)
    a00, a01, a10, a11, a02, a20 = (np.asarray(C, float)[:, j] for j in range(6))
    S_, T_ = tangent_basis(N)
    A = np.sqrt(1.0 + a01 * a01 + a10 * a10)
    dQs = S_ + a10[:, None] * N
    dQt = T_ + a01[:, None] * N
    normal = (N - a10[:, None] * S_ - a01[:, None] * T_) / A[:, None]
    # principal curvatures: II v = k I v (first form I, second form II of the quadric at the origin). PAT writes
    # the eigenvectors in closed form; that form returns one direction twice when II is diagonal in the tangent
    # frame with a20 < a02 (its v2 = 0), so both curvatures read k_s. Here: Cholesky I = L L^T, the symmetric
    # M = L^-1 II L^-T and its eigenpairs by the half-angle formula, stable everywhere (same values otherwise).
    I11, I12, I22 = 1.0 + a10 * a10, a10 * a01, 1.0 + a01 * a01
    J11, J12, J22 = 2.0 * a20 / A, a11 / A, 2.0 * a02 / A
    l11 = np.sqrt(I11)
    l21 = I12 / l11
    l22 = np.sqrt(np.maximum(I22 - l21 * l21, _TINY))
    # L^-1 = [[1/l11, 0], [-l21/(l11 l22), 1/l22]]
    i11, i21, i22 = 1.0 / l11, -l21 / (l11 * l22), 1.0 / l22
    m11 = i11 * i11 * J11
    m12 = i11 * (i21 * J11 + i22 * J12)
    m22 = i21 * i21 * J11 + 2.0 * i21 * i22 * J12 + i22 * i22 * J22
    mid = 0.5 * (m11 + m22)
    rad = np.hypot(0.5 * (m11 - m22), m12)
    th = 0.5 * np.arctan2(2.0 * m12, m11 - m22)
    kp, kn = mid + rad, mid - rad
    wp = np.stack([np.cos(th), np.sin(th)], 1)
    wn = np.stack([-np.sin(th), np.cos(th)], 1)

    def back(w):                                   # v = L^-T w in the (dQ/ds, dQ/dt) basis, then 3D
        x = i11 * w[:, 0] + i21 * w[:, 1]
        y = i22 * w[:, 1]
        return x[:, None] * dQs + y[:, None] * dQt

    vp, vn = back(wp), back(wn)
    pmin = np.abs(kp) < np.abs(kn)
    kmin = np.where(pmin, kp, kn)
    kmax = np.where(pmin, kn, kp)
    vmin = np.where(pmin[:, None], vp, vn)
    akmax = np.maximum(np.abs(kmax), kappa_floor)
    akmin = np.maximum(np.abs(kmin), kappa_floor)
    r = 1.0 / akmax
    s = np.where(kmax < 0.0, 1.0, -1.0)
    if centre == "pat":
        s_c = s
        R = 1.0 / akmin - np.where(kmax * kmin >= 0.0, 1.0, -1.0) * r    # PAT; sgn(0) taken as +1, not 0
    elif centre == "geometric":
        s_c = np.where(kmin < 0.0, 1.0, -1.0)
        R = 1.0 / akmin - s * s_c * r              # ring radius consistent with the centre side, zeros included
    else:
        raise ValueError("centre must be 'geometric' or 'pat'")
    cen = P + a00[:, None] * N - (s_c / akmin)[:, None] * normal
    u = np.cross(normal, vmin)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), _EPS)
    return cen, u, R, s * r


def torus_sdf(Q: np.ndarray, centre, axis, R, r, gradient: bool = False):
    """Signed distance (and gradient) of tori at broadcast queries: s (|(v - R, h)| - |r|), v the distance from the
    axis line, h the height along it, s the sign of r."""
    rv = Q - centre
    h = np.sum(rv * axis, -1)
    rad = rv - h[..., None] * axis
    v = np.linalg.norm(rad, axis=-1)
    d1 = v - R
    dd = np.hypot(d1, h)
    sg = np.where(r >= 0.0, 1.0, -1.0)
    g = sg * (dd - np.abs(r))
    if not gradient:
        return g
    dv = rad / np.maximum(v, _TINY)[..., None]
    ddd = np.maximum(dd, _TINY)
    grad = sg[..., None] * ((d1 / ddd)[..., None] * dv + (h / ddd)[..., None] * axis)
    return g, grad


# ---------------------------------------------------------------- the field
class PointSdf:
    """Signed distance of an oriented point cloud (+ outside, along the normals). See the module text.

    points (n, 3); normals (n, 3) unit, outward, or None to estimate them (lithocam.scanreg.estimate_normals with
    k_normals neighbours, then oriented toward `viewpoint`, or outward from the centroid when viewpoint is None).
    forms "jet" | "pat" (needs `weights`, a path or dict from `load_pat_weights`) | an (n, 6) array of coefficients.
    centre: torus centre rule (`tori_from_forms`); default "pat" for the network, "geometric" otherwise.
    fix_normals: majority-vote clean-up of isolated flipped normals (`consistent_normals`); default on for estimated
    normals, off for given ones."""

    def __init__(self, points, normals=None, *, forms="jet", k_fit: int = 32, normal_weight: float = 1.0,
                 k_eval: int = 32, weights=None, viewpoint: Optional[Sequence[float]] = None, k_normals: int = 16,
                 kappa_floor: Optional[float] = None, lambda_scale: float = 1.0, centre: Optional[str] = None,
                 fix_normals: Optional[bool] = None):
        t0 = time.perf_counter()
        P = np.asarray(points, float).reshape(-1, 3)
        keep = np.all(np.isfinite(P), axis=1)
        self.points = P = P[keep]
        if len(P) < 7:
            raise ValueError("PointSdf needs at least 7 points")
        self.timings: Dict[str, float] = {}
        self.nn = sc.GridNN(P, knn_cell(P, max(int(k_eval), int(k_fit))))
        if normals is None:
            from . import scanreg
            N = scanreg.estimate_normals(P, k_normals, viewpoint)
            # the C++ core orients by propagation; the numpy fallback only toward +z, so without a viewpoint it gets
            # the per-point outward rule (right for star-shaped clouds such as blocks and blanks)
            N = orient_normals(P, N, viewpoint, per_point=viewpoint is None and scanreg.engine() == "numpy")
        else:
            N = np.asarray(normals, float).reshape(-1, 3)[keep]
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), _TINY)
        self.flipped = 0
        if fix_normals if fix_normals is not None else normals is None:
            N, self.flipped = consistent_normals(P, N, k_normals, nn=self.nn)
        self.normals = N
        t1 = time.perf_counter()
        self.timings["normals_s"] = t1 - t0
        diag = float(np.linalg.norm(np.ptp(P, axis=0)))
        self.kappa_floor = float(kappa_floor) if kappa_floor else 1e-6 / max(diag, 1e-12)
        self.k_eval = int(min(k_eval, len(P)))
        self.lambda_scale = float(lambda_scale)
        if isinstance(forms, str) and forms == "jet":
            C = jet_forms(P, N, k_fit, normal_weight, self.nn)
        elif isinstance(forms, str) and forms == "pat":
            if weights is None:
                raise ValueError("forms='pat' needs weights (load_pat_weights or a path to the converted .npz)")
            C = PatNetwork(weights).forms(P, N)
        else:
            C = np.asarray(forms, float).reshape(-1, 6)[keep]
        self.forms = C
        t2 = time.perf_counter()
        self.timings["forms_s"] = t2 - t1
        self.centre_rule = centre or ("pat" if (isinstance(forms, str) and forms == "pat") else "geometric")
        self.centres, self.axes, self.R, self.r = tori_from_forms(P, N, C, self.kappa_floor, self.centre_rule)
        self.timings["tori_s"] = time.perf_counter() - t2

    @classmethod
    def from_surface(cls, surface, **kw) -> "PointSdf":
        """From a lithocam.scanreg.Surface (its samples and normals)."""
        return cls(surface.points, surface.normals, **kw)

    def __len__(self):
        return len(self.points)

    def _blend(self, Q: np.ndarray, gradient: bool):
        D, I = knn(self.points, Q, self.k_eval, self.nn)
        shift = np.maximum(0.5 * D[:, -1], 1e-12)
        lam = 64.0 / shift * self.lambda_scale
        W = np.exp(-lam[:, None] * (D - D[:, :1]))
        Ws = W.sum(1)
        out = torus_sdf(Q[:, None, :], self.centres[I], self.axes[I], self.R[I], self.r[I], gradient)
        g, gg = (out if gradient else (out, None))
        dist = np.sum(W * g, 1) / Ws
        if not gradient:
            return dist, None
        rhat = (Q[:, None, :] - self.points[I]) / np.maximum(D, _TINY)[..., None]
        A = np.sum(W[..., None] * (gg - lam[:, None, None] * rhat * g[..., None]), 1) / Ws[:, None]
        B = lam[:, None] * np.sum(W[..., None] * rhat, 1) / Ws[:, None]
        return dist, A + dist[:, None] * B

    def _run(self, Q, gradient: bool, chunk: int):
        Q = np.asarray(Q, float).reshape(-1, 3)
        d = np.empty(len(Q))
        G = np.empty((len(Q), 3)) if gradient else None
        for a in range(0, len(Q), chunk):
            dd, gg = self._blend(Q[a: a + chunk], gradient)
            d[a: a + chunk] = dd
            if gradient:
                G[a: a + chunk] = gg
        return d, G

    def signed_distance(self, Q, chunk: int = 40000) -> np.ndarray:
        """Signed distance at the rows of Q (+ outside)."""
        return self._run(Q, False, chunk)[0]

    def gradient(self, Q, chunk: int = 40000) -> np.ndarray:
        return self._run(Q, True, chunk)[1]

    def distance_and_gradient(self, Q, chunk: int = 40000) -> Tuple[np.ndarray, np.ndarray]:
        return self._run(Q, True, chunk)

    def project(self, Q, iterations: int = 2) -> np.ndarray:
        """Move points onto the zero level along the gradient (q - d grad / |grad|^2), a few Newton steps."""
        X = np.asarray(Q, float).reshape(-1, 3).copy()
        for _ in range(iterations):
            d, G = self.distance_and_gradient(X)
            X -= (d / np.maximum(np.sum(G * G, 1), 1e-12))[:, None] * G
        return X

    def coverage(self, Q) -> np.ndarray:
        """Distance from each query to the nearest sample: large values mark places the scan did not see (holes),
        where the field is the tori's smooth bridge, not data."""
        return knn(self.points, np.asarray(Q, float).reshape(-1, 3), 1, self.nn)[0][:, 0]

    def covered(self, Q, radius: float) -> np.ndarray:
        """True where a sample lies within `radius` (one grid pass of cell `radius`; cheap far from the cloud, where
        `coverage` has to search coarse grids)."""
        g = getattr(self, "_cover_nn", None)
        if g is None or g.cell != float(radius):
            g = self._cover_nn = sc.GridNN(self.points, float(radius))
        return within(self.points, Q, radius, g)

    def nearest(self, Q) -> Tuple[np.ndarray, np.ndarray]:
        """(distance, index) of the nearest sample (exact; slow for queries far from a dense cloud)."""
        D, I = knn(self.points, np.asarray(Q, float).reshape(-1, 3), 1, self.nn)
        return D[:, 0], I[:, 0]


def consistent_normals(P: np.ndarray, N: np.ndarray, k: int = 16, iterations: int = 4,
                       nn: Optional[sc.GridNN] = None) -> Tuple[np.ndarray, int]:
    """Flip normals that disagree with their k neighbours (sum of dot products < 0), a few rounds; returns (normals,
    number flipped). Repairs isolated flips left by orientation propagation; a whole flipped patch stays flipped."""
    P, N = np.asarray(P, float), np.asarray(N, float).copy()
    _, I = knn(P, P, int(min(k + 1, len(P))), nn)
    I = I[:, 1:]
    total = 0
    for _ in range(iterations):
        m = np.einsum("ij,ikj->i", N, N[I])
        flip = m < 0
        n = int(flip.sum())
        if not n:
            break
        N[flip] *= -1.0
        total += n
    return N, total


def orient_normals(P: np.ndarray, N: np.ndarray, viewpoint=None, per_point: bool = False) -> np.ndarray:
    """Flip normals toward `viewpoint` per point; without one, flip the whole set when it points inward on average
    (sum of (p - centroid) . n < 0), keeping the relative orientation (from propagation) intact; per_point=True flips
    each normal away from the centroid instead."""
    P, N = np.asarray(P, float), np.asarray(N, float)
    if viewpoint is not None:
        v = np.asarray(viewpoint, float)[None] - P
        return N * np.where(np.sum(N * v, 1) < 0, -1.0, 1.0)[:, None]
    if per_point:
        return N * np.where(np.sum(N * (P - P.mean(0)), 1) < 0, -1.0, 1.0)[:, None]
    return -N if float(np.sum((P - P.mean(0)) * N)) < 0 else N


# ---------------------------------------------------------------- PAT's network, numpy forward pass
def load_pat_weights(src) -> Dict[str, np.ndarray]:
    """Weights for forms='pat': an .npz from `pat_weights_from_pickle`, or a dict already loaded."""
    if isinstance(src, dict):
        return src
    z = np.load(str(src), allow_pickle=False)
    return {k: z[k] for k in z.files}


class _Stub:
    def __setstate__(self, st):
        self._state = st


def _reconstruct_array(fun, args, arr_state, aval_state):
    v = fun(*args)
    v.__setstate__(arr_state)
    return v


class _WeightsUnpickler(pickle.Unpickler):
    """Only numpy array reconstruction is callable; flax containers become inert stubs; anything else is refused."""

    def find_class(self, module, name):
        if (module, name) in (("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "_reconstruct")):
            return _np_reconstruct
        if (module, name) == ("numpy", "ndarray"):
            return np.ndarray
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if (module, name) == ("jax._src.array", "_reconstruct_array"):
            return _reconstruct_array
        if module.startswith("flax."):
            return type(name, (_Stub,), {})
        raise pickle.UnpicklingError("refused global {}.{}".format(module, name))


def _np_reconstruct(*args):
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:                                   # numpy < 2
        from numpy.core.multiarray import _reconstruct
    return _reconstruct(*args)


def pat_weights_from_pickle(pkl_path, npz_path=None) -> Dict[str, np.ndarray]:
    """Read points-as-tori's models/FundamentalFormPredictor.pkl (a flax nnx State) without flax or jax and return
    {'params/...': array, 'meta/...': value}; with npz_path also save it (np.savez_compressed)."""
    with open(pkl_path, "rb") as f:
        d = _WeightsUnpickler(f).load()
    out: Dict[str, np.ndarray] = {}

    def walk(o, pre):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, "{}/{}".format(pre, k))
        elif isinstance(o, np.ndarray):
            out[pre] = o
        elif isinstance(o, _Stub):
            st = getattr(o, "_state", {}) or {}
            if "_raw_value" in st:
                out[pre] = np.asarray(st["_raw_value"])
            elif "_mapping" in st:
                walk(st["_mapping"], pre)

    for k, v in d.items():
        if k == "params":
            walk(v, "params")
        else:
            out["meta/" + k] = np.asarray(v)
    if npz_path is not None:
        np.savez_compressed(str(npz_path), **out)
    return out


def _layer_norm(x, scale, bias, eps=1e-6):
    m = x.mean(-1, keepdims=True)
    v = np.mean(x * x, -1, keepdims=True) - m * m
    return (x - m) / np.sqrt(np.maximum(v, 0.0) + eps) * scale + bias


def _gelu(x):
    """jax.nn.gelu(approximate=True) (flax nnx.gelu): 0.5 x (1 + tanh(u)) = x / (1 + exp(-2u)),
    u = sqrt(2/pi) (x + 0.044715 x^3); the exp form is the same function and vectorises better."""
    u = np.float32(2.0 * math.sqrt(2.0 / math.pi)) * (x + np.float32(0.044715) * x * x * x)
    with np.errstate(over="ignore"):
        return x / (np.float32(1.0) + np.exp(-u))


class PatNetwork:
    """FundamentalFormPredictor (points-as-tori network.py) forward pass in numpy float32, eval mode (no dropout)."""

    def __init__(self, weights):
        W = load_pat_weights(weights)
        self.W = {k: (np.asarray(v, np.float32) if k.startswith("params/") else v) for k, v in W.items()}
        self.k = int(W["meta/k_neighbors"])
        self.layers = int(W["meta/n_layers"])
        if int(W.get("meta/n_freq", 0)):
            raise ValueError("positional encoding (n_freq > 0) is not ported")

    def _p(self, name):
        return self.W["params/" + name]

    def features(self, pos: np.ndarray, nor: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """InputFeatures: neighbourhood (b, k, 3) positions and normals, centre first -> ((b, k, 6), median)."""
        nn_ = nor / np.maximum(np.linalg.norm(nor, axis=-1, keepdims=True), _EPS)
        cn = nn_[:, :1, :]
        diff = pos - pos[:, :1, :]
        med = np.median(np.linalg.norm(diff, axis=-1), axis=-1)
        rel = diff / np.maximum(med, _TINY)[:, None, None]
        s, t = tangent_basis(cn)
        f = np.concatenate([np.sum(rel * s, -1, keepdims=True), np.sum(rel * t, -1, keepdims=True),
                            np.sum(rel * cn, -1, keepdims=True), np.sum(nn_ * s, -1, keepdims=True),
                            np.sum(nn_ * t, -1, keepdims=True), np.sum(nn_ * cn, -1, keepdims=True)], -1)
        return f.astype(np.float32), med

    def __call__(self, pos: np.ndarray, nor: np.ndarray) -> np.ndarray:
        f, med = self.features(pos, nor)
        p = self._p
        x = (f.reshape(-1, f.shape[-1]) @ p("input_encoder/mlp/layers/0/kernel") +
             p("input_encoder/mlp/layers/0/bias")).reshape(f.shape[0], f.shape[1], -1)
        x = _layer_norm(x, p("input_encoder/mlp/layers/1/scale"), p("input_encoder/mlp/layers/1/bias"))
        nb, nk, nd = x.shape
        for i in range(self.layers):
            b = "blocks/{}/".format(i)
            last = i == self.layers - 1                       # only the centre token is read after the last block
            y = _layer_norm(x, p(b + "norm1/scale"), p(b + "norm1/bias"))
            heads = []
            for name in ("query", "key", "value"):          # LinearGeneral (d) -> (heads, head_dim) as one matmul
                Wk = p(b + "attention/{}/kernel".format(name))
                nh, he = Wk.shape[1], Wk.shape[2]
                yy = y[:, :1] if (last and name == "query") else y
                nq = yy.shape[1]
                bias = p(b + "attention/{}/bias".format(name)).reshape(-1)
                z = yy.reshape(nb * nq, nd) @ Wk.reshape(nd, nh * he) + bias
                heads.append(z.reshape(nb, nq, nh, he).transpose(0, 2, 1, 3))      # (b, h, k, e)
            q, kk, v = heads
            nq = q.shape[2]
            lg = np.matmul(q, kk.transpose(0, 1, 3, 2)) * np.float32(1.0 / math.sqrt(he))
            lg -= lg.max(-1, keepdims=True)
            e = np.exp(lg)
            e /= e.sum(-1, keepdims=True)
            o = np.matmul(e, v).transpose(0, 2, 1, 3).reshape(nb * nq, nh * he)
            Wo = p(b + "attention/out/kernel").reshape(nh * he, nd)
            x = x[:, :nq] + (o @ Wo + p(b + "attention/out/bias")).reshape(nb, nq, nd)
            y = _layer_norm(x, p(b + "norm2/scale"), p(b + "norm2/bias")).reshape(nb * nq, nd)
            y = _gelu(y @ p(b + "ffn/layers/0/kernel") + p(b + "ffn/layers/0/bias"))
            x = x + (y @ p(b + "ffn/layers/3/kernel") + p(b + "ffn/layers/3/bias")).reshape(nb, nq, nd)
        x = _layer_norm(x, p("final_norm/scale"), p("final_norm/bias"))[:, 0, :]
        c = (x @ p("mlp/layers/0/kernel") + p("mlp/layers/0/bias")).astype(np.float64)
        sc_ = med
        return np.stack([c[:, 0] * sc_, c[:, 1], c[:, 2], c[:, 3] / sc_, c[:, 4] / sc_, c[:, 5] / sc_], -1)

    def forms(self, P: np.ndarray, N: np.ndarray, chunk: int = 256) -> np.ndarray:
        """(n, 6) coefficients for every point from its k (64) nearest neighbours, centre first."""
        P, N = np.asarray(P, float), np.asarray(N, float)
        _, I = knn(P, P, self.k)
        I = _self_first(I)
        out = np.empty((len(P), 6))
        for a in range(0, len(P), chunk):
            idx = I[a: a + chunk]
            out[a: a + chunk] = self(P[idx], N[idx])
        return out


# ---------------------------------------------------------------- scan to rework (ZeMA)
def boundary_points(P: np.ndarray, k: int = 16, angle_deg: float = 90.0, nn: Optional[sc.GridNN] = None
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """ZeMA angle criterion: (mask, largest gap in degrees) per point. The k neighbours are projected on the tangent
    plane (the two largest PCA eigenvectors of the neighbourhood), sorted by angle about the point; a largest gap
    between consecutive neighbours above angle_deg marks a boundary point (90) or corner (180)."""
    P = np.asarray(P, float)
    k = int(min(k, len(P) - 1))
    _, I = knn(P, P, k + 1, nn)
    I = _self_first(I)
    X = P[I]
    C = X - X.mean(1, keepdims=True)
    w, V = np.linalg.eigh(np.einsum("bki,bkj->bij", C, C))
    u, v = V[:, :, 2], V[:, :, 1]
    R = X[:, 1:] - X[:, :1]
    th = np.sort(np.arctan2(np.einsum("bki,bi->bk", R, v), np.einsum("bki,bi->bk", R, u)), axis=1)
    gaps = np.diff(th, axis=1)
    wrap = 2 * np.pi - (th[:, -1] - th[:, 0])
    gmax = np.degrees(np.maximum(gaps.max(1) if gaps.shape[1] else 0.0, wrap))
    return gmax > angle_deg, gmax


def rework_mask(deviation: np.ndarray, threshold: float, covered: Optional[np.ndarray] = None,
                near_edge: Optional[np.ndarray] = None) -> np.ndarray:
    """Rework where the scan lies above / outside the design by more than threshold (deviation +), the scan saw the
    place (covered) and it is not edge noise (near_edge)."""
    m = np.asarray(deviation, float) > float(threshold)
    if covered is not None:
        m &= np.asarray(covered, bool)
    if near_edge is not None:
        m &= ~np.asarray(near_edge, bool)
    return m


def regions(Q: np.ndarray, mask: np.ndarray, cell: float, min_points: int = 20) -> Tuple[np.ndarray, list]:
    """Connected rework regions of the masked points (voxels of `cell`, 6-connected): (label per point, -1 outside or
    in a region under min_points; list of dicts with count, bbox lo/hi), largest first. The boxes are the areas a
    zig-zag pass covers (ZeMA)."""
    from .offcut import label
    Q = np.asarray(Q, float)
    mask = np.asarray(mask, bool)
    lab = np.full(len(Q), -1, np.int64)
    if not mask.any():
        return lab, []
    S = Q[mask]
    o = S.min(0) - cell
    C = np.floor((S - o) / cell).astype(np.int64) + 1
    occ = np.zeros(tuple(C.max(0) + 2), bool)
    occ[C[:, 0], C[:, 1], C[:, 2]] = True
    vl, n = label(occ)
    pl = vl[C[:, 0], C[:, 1], C[:, 2]]
    cnt = np.bincount(pl, minlength=n)
    order = [int(i) for i in np.argsort(-cnt) if cnt[i] >= min_points]
    remap = np.full(n, -1, np.int64)
    out = []
    for new, old in enumerate(order):
        remap[old] = new
        X = S[pl == old]
        out.append({"count": int(cnt[old]), "lo": X.min(0).tolist(), "hi": X.max(0).tolist()})
    lab[np.flatnonzero(mask)] = remap[pl]
    return lab, out


# ---------------------------------------------------------------- scanned blank as stock
def _dilate_box(a: np.ndarray, r: int) -> np.ndarray:
    """Dilation by a (2r+1)^3 box, one axis at a time."""
    out = a.copy()
    for ax in range(3):
        src = out.copy()
        n = out.shape[ax]
        for d in range(1, min(r, n - 1) + 1):
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[ax], hi[ax] = slice(0, n - d), slice(d, n)
            out[tuple(hi)] |= src[tuple(lo)]
            out[tuple(lo)] |= src[tuple(hi)]
    return out


def sdf_stock(field: PointSdf, cell: float, lo=None, hi=None, band: float = 3.0, pad: int = 2,
              box: Optional[Tuple[Sequence[float], Sequence[float]]] = None):
    """SdfStock straight from the point cloud: the PAT distance in the narrow band (voxels within band + 1 cells of a
    sample, a box dilation of the sample voxels), the band clamp beyond it, signed per connected piece of the far
    region by the band voxels that touch it (grown layer by layer from the band where a piece touches both signs). `box` = (lo,
    hi) intersects the solid with a box (an open scan of a block standing on a floor: the floor and side cuts close
    it). Returns (SdfStock, info)."""
    from .sdfstock import SdfStock
    t0 = time.perf_counter()
    P = field.points
    lo = P.min(0) if lo is None else np.asarray(lo, float)
    hi = P.max(0) if hi is None else np.asarray(hi, float)
    origin, shape = SdfStock._grid_for(lo, hi, cell, pad)
    occ = np.zeros(shape, bool)
    C = np.floor((P - origin) / cell + 0.5).astype(np.int64)
    ok = np.all((C >= 0) & (C < np.array(shape)), axis=1)
    occ[C[ok, 0], C[ok, 1], C[ok, 2]] = True
    near = _dilate_box(occ, int(math.ceil(band + 1.0)))     # covers every voxel within band + 1 cells of a sample
    idx = np.nonzero(near)
    Qn = origin + cell * np.stack(idx, 1)
    s = np.full(shape, float(band * cell))
    s[idx] = field.signed_distance(Qn)
    ambiguous = 0
    if not near.all():
        # sign of the region beyond the band: each connected far piece takes the majority sign of the band voxels
        # that touch it; a piece touched by both signs over 10 % each (an open scan, or a scan hole, joins the two
        # sides) is filled by growing the band signs layer by layer
        from .offcut import label
        lab, n = label(~near)
        pos = np.zeros(n)
        neg = np.zeros(n)
        neg_band = s < 0
        for ax in range(3):
            for d in (1, -1):
                a = [slice(None)] * 3
                b = [slice(None)] * 3
                if d > 0:
                    a[ax], b[ax] = slice(0, -1), slice(1, None)
                else:
                    a[ax], b[ax] = slice(1, None), slice(0, -1)
                la, nb_, ng = lab[tuple(a)], near[tuple(b)], neg_band[tuple(b)]
                m = (la >= 0) & nb_
                pos += np.bincount(la[m & ~ng], minlength=n)
                neg += np.bincount(la[m & ng], minlength=n)
        tot = np.maximum(pos + neg, 1)
        sign = np.where(neg > pos, -1.0, 1.0)
        amb = (np.minimum(pos, neg) / tot) > 0.1
        fl = lab >= 0
        s[fl] = sign[lab[fl]] * band * cell
        if amb.any():
            # grow the band signs into the ambiguous pieces one voxel layer per round: each voxel takes the sign of
            # the band voxels nearest in grid steps (through a scan hole the two sides meet half way: not data)
            todo = np.isin(lab, np.flatnonzero(amb))
            ambiguous = int(todo.sum())
            known = ~todo
            negk = s < 0
            while todo.any():
                cp = np.zeros(shape, np.int16)
                cn = np.zeros(shape, np.int16)
                for ax in range(3):
                    for d in (1, -1):
                        a = [slice(None)] * 3
                        b = [slice(None)] * 3
                        if d > 0:
                            a[ax], b[ax] = slice(1, None), slice(0, -1)
                        else:
                            a[ax], b[ax] = slice(0, -1), slice(1, None)
                        kb, nb2 = known[tuple(b)], negk[tuple(b)]
                        cp[tuple(a)] += kb & ~nb2
                        cn[tuple(a)] += kb & nb2
                new = todo & ((cp + cn) > 0)
                if not new.any():
                    break
                ng = cn[new] > cp[new]
                s[new] = np.where(ng, -1.0, 1.0) * band * cell
                negk[new] = ng
                known |= new
                todo &= ~new
    if box is not None:
        b0, b1 = np.asarray(box[0], float), np.asarray(box[1], float)
        xs = [origin[k] + cell * np.arange(shape[k]) for k in range(3)]
        c, h = (b0 + b1) / 2, (b1 - b0) / 2
        qx = np.abs(xs[0] - c[0])[:, None, None] - h[0]
        qy = np.abs(xs[1] - c[1])[None, :, None] - h[1]
        qz = np.abs(xs[2] - c[2])[None, None, :] - h[2]
        bs = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2) + \
            np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0)
        s = np.maximum(s, bs)
    st = SdfStock(np.clip(s, -band * cell, band * cell), origin, cell, band)
    info = {"source": "point cloud (pointsdf)", "cell_mm": float(cell), "points": int(len(P)),
            "band_voxels_evaluated": int(len(Qn)), "voxels": int(np.prod(shape)),
            "far_voxels_signed_by_growth": int(ambiguous), "volume_mm3": st.volume(),
            "seconds": time.perf_counter() - t0}
    return st, info


def sample_grid(stock, Q: np.ndarray) -> np.ndarray:
    """Trilinear value of an SdfStock at points (nan outside the grid)."""
    Q = np.asarray(Q, float).reshape(-1, 3)
    f = (Q - stock.origin) / stock.cell
    i0 = np.floor(f).astype(np.int64)
    t = f - i0
    sh = np.array(stock.shape)
    ok = np.all((i0 >= 0) & (i0 < sh - 1), axis=1)
    out = np.full(len(Q), np.nan)
    i, t = i0[ok], t[ok]
    S = stock.sdf
    acc = np.zeros(len(i))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = ((t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) *
                     (t[:, 2] if dz else 1 - t[:, 2]))
                acc += w * S[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz]
    out[ok] = acc
    return out
