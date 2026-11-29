# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# The barycentric lookup (ConformalMap.locate / to_surface) is ported from Frahan StonePack (same author), relicensed
# under Apache-2.0 by the author: Frahan.StonePack.Core/SurfacePacking/BarycentricMapper2DTo3D.cs (face i of the flat
# chart is face i of the surface; points slightly outside the chart fall back to the nearest face within a tolerance;
# a point that maps nowhere is reported, never silently moved).
"""Conformal maps of a triangle mesh to the plane, and the lookup from the plane back to the surface.

LSCM, the least squares conformal map of Levy, Petitjean, Ray and Maillot 2002 (doi 10.1145/566654.566590): per
triangle the Cauchy-Riemann residual of the linear map, summed with the triangle areas; two pinned vertices far apart
fix the similarity and leave the boundary free. The C++ core (include/lithocam/lscm.hpp, `_lithocam.lscm`) solves it
with its own CSR matrix and Jacobi-preconditioned conjugate gradients on the normal equations. This module carries
the same algorithm in numpy (`lscm_numpy`) and uses it until the compiled module exposes `lscm`; the tests compare
the two when both exist.

ConformalMap holds the mesh, its uv map and the per-face scale. A conformal map is locally a similarity, so a small
figure drawn in uv lands on the surface with its angles kept and its size multiplied by the local factor
s = sqrt(3D area / uv area) of the face (s = 1 where the map keeps lengths). `scale_at` gives s; patterns that must
keep their size in 3D (dots spaced evenly on the surface) divide by it (lithocam.drawing.surface).

Units: those of the mesh (mm in lithocam). uv is normalised so that the total uv area equals the total 3D area,
then (align_to_plan) turned and moved by the similarity that best matches uv to the plan (x, y) of the vertices, so
uv reads like plan millimetres on a surface seen from +z.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------- mesh helpers

def weld(tris: np.ndarray, tol: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """(V, F) from a triangle soup (n, 3, 3): vertices closer than tol (on a grid of tol) are merged."""
    P = np.asarray(tris, float).reshape(-1, 3)
    key = np.round(P / max(float(tol), 1e-12)).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V = P[first]
    F = inv.reshape(-1, 3).astype(np.int64)
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return V, F[keep]


def face_normals(V: np.ndarray, F: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(unit normals, areas) per face."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(n, axis=1)
    return n / np.where(a > 0, a, 1.0)[:, None], 0.5 * a


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (unit)."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out = np.zeros_like(V)
    for k in range(3):
        np.add.at(out, F[:, k], n)
    ln = np.linalg.norm(out, axis=1)
    return out / np.where(ln > 0, ln, 1.0)[:, None]


def largest_component(F: np.ndarray, n: int) -> np.ndarray:
    """Face mask of the largest edge-connected component (by face count)."""
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b, c in F:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    roots = np.array([find(i) for i in F[:, 0]])
    vals, cnt = np.unique(roots, return_counts=True)
    return roots == vals[np.argmax(cnt)]


def compact(V: np.ndarray, F: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Drop vertices no face uses and renumber."""
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F]


# ---------------------------------------------------------------- LSCM (numpy mirror of src/lscm.cpp)

def far_pins(V: np.ndarray, F: np.ndarray) -> Tuple[int, int]:
    """Two vertices far apart by a double sweep, on the boundary when the mesh has one (as lscm_far_pins)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    bd = np.unique(u[c == 1])
    cand = bd if len(bd) else np.unique(F)
    P = V[cand]
    a = cand[int(np.argmax(np.sum((P - V[cand[0]]) ** 2, axis=1)))]
    b = cand[int(np.argmax(np.sum((P - V[a]) ** 2, axis=1)))]
    if a == b:
        raise ValueError("lscm: all candidate pin vertices coincide")
    return int(a), int(b)


def _layout(V, F):
    """Per face: local x, y (3,) of the corners (vertex 0 at the origin, vertex 1 on +x), twice the area, ok."""
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    n = np.cross(e1, e2)
    a2 = np.linalg.norm(n, axis=1)
    l1 = np.linalg.norm(e1, axis=1)
    big = np.maximum.reduce([np.sum(e1 * e1, 1), np.sum(e2 * e2, 1), np.sum((p2 - p1) ** 2, 1)])
    ok = (l1 > 0) & (a2 > 1e-12 * big) & (big > 0)
    ex = e1 / np.where(l1 > 0, l1, 1)[:, None]
    ey = np.cross(n / np.where(a2 > 0, a2, 1)[:, None], ex)
    X = np.zeros((len(F), 3))
    Y = np.zeros((len(F), 3))
    X[:, 1] = l1
    X[:, 2] = np.sum(e2 * ex, 1)
    Y[:, 2] = np.sum(e2 * ey, 1)
    return X, Y, a2, ok


def _cgnr(rows, cols, vals, nrows, ncols, b, x0, tol, max_iter):
    """Jacobi-preconditioned CG on the normal equations of the COO matrix (as least_squares_cg)."""
    def A(x):
        return np.bincount(rows, vals * x[cols], minlength=nrows)

    def AT(y):
        return np.bincount(cols, vals * y[rows], minlength=ncols)
    dinv = np.bincount(cols, vals * vals, minlength=ncols)
    dinv = np.where(dinv > 0, 1.0 / np.where(dinv > 0, dinv, 1), 1.0)
    x = np.array(x0, float)
    atb = AT(b)
    nb = float(np.linalg.norm(atb))
    if nb == 0.0:
        return np.zeros(ncols), 0, 0.0, True
    r = atb - AT(A(x))
    z = dinv * r
    p = z.copy()
    rz = float(r @ z)
    res = float(np.linalg.norm(r)) / nb
    if res <= tol:
        return x, 0, res, True
    max_iter = max_iter if max_iter and max_iter > 0 else 4 * ncols + 100
    it = 0
    for it in range(1, max_iter + 1):
        q = A(p)
        qq = float(q @ q)
        if not qq > 0:
            break
        alpha = rz / qq
        x += alpha * p
        if it % 200 == 0:
            r = atb - AT(A(x))
        else:
            r -= alpha * AT(q)
        res = float(np.linalg.norm(r)) / nb
        if res <= tol:
            r = atb - AT(A(x))
            res = float(np.linalg.norm(r)) / nb
            if res <= 10 * tol:
                return x, it, res, True
        z = dinv * r
        rz2 = float(r @ z)
        p = z + (rz2 / rz) * p
        rz = rz2
    return x, it, res, False


@dataclass
class LscmInfo:
    pin_a: int
    pin_b: int
    iterations: int
    residual: float
    converged: bool
    energy: float
    backend: str = "numpy"


def lscm_numpy(V, F, pins: Optional[Sequence[int]] = None, normalise: bool = True, tol: float = 1e-10,
               max_iter: int = 0, solver=None) -> Tuple[np.ndarray, LscmInfo]:
    """LSCM of a connected mesh in numpy (the algorithm of src/lscm.cpp). Returns (uv (n, 2), info).
    `solver` replaces the least-squares solve (default _cgnr, same signature and returns); lithocam.gpu.lscm passes
    its float32 GPU solver here."""
    V = np.asarray(V, float).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    n = len(V)
    if n < 3 or not len(F):
        raise ValueError("lscm: needs at least 3 vertices and a triangle")
    if F.min() < 0 or F.max() >= n:
        raise ValueError("lscm: triangle index out of range")
    a, b = (int(pins[0]), int(pins[1])) if pins is not None else far_pins(V, F)
    if a == b:
        raise ValueError("lscm: the two pins must differ")
    d = float(np.linalg.norm(V[b] - V[a]))
    if not d > 0:
        raise ValueError("lscm: the two pins are at the same point")
    used = np.zeros(n, bool)
    used[F.ravel()] = True
    if not used[a] or not used[b]:
        raise ValueError("lscm: a pin is not on any triangle")
    if not largest_component(F, n).all():
        raise ValueError("lscm: the mesh is not connected")
    # start: projection on the area-weighted plane, similarity putting the pins at (0, 0) and (d, 0)
    nsum = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]).sum(0)
    c = V[used].mean(0)
    nl = float(np.linalg.norm(nsum))
    nz = nsum / nl if nl > 0 else np.array([0.0, 0.0, 1.0])
    tx = np.array([1.0, 0, 0]) if abs(nz[0]) < 0.9 else np.array([0, 1.0, 0])
    tx = tx - nz * (tx @ nz)
    tx /= np.linalg.norm(tx)
    ty = np.cross(nz, tx)
    q = (V - c) @ np.c_[tx, ty]
    zq = q[:, 0] + 1j * q[:, 1]
    den = zq[b] - zq[a]
    s = d / den if abs(den) > 0 else 1.0
    z0 = (zq - zq[a]) * s
    z0[a], z0[b] = 0.0, d
    X, Y, a2, ok = _layout(V, F)
    Ff, X, Y, a2 = F[ok], X[ok], Y[ok], a2[ok]
    if not len(Ff):
        raise ValueError("lscm: every triangle is degenerate")
    w = 1.0 / np.sqrt(a2)
    ex = np.stack([X[:, (k + 2) % 3] - X[:, (k + 1) % 3] for k in range(3)], 1) * w[:, None]
    ey = np.stack([Y[:, (k + 2) % 3] - Y[:, (k + 1) % 3] for k in range(3)], 1) * w[:, None]
    nt = len(Ff)
    r0 = np.repeat(2 * np.arange(nt), 3)
    r1 = r0 + 1
    j = Ff.ravel()
    exr, eyr = ex.ravel(), ey.ravel()
    # full system rows: [ex u - ey v], [ey u + ex v]; columns 2j (u), 2j+1 (v)
    rows = np.concatenate([r0, r0, r1, r1])
    cols = np.concatenate([2 * j, 2 * j + 1, 2 * j, 2 * j + 1])
    vals = np.concatenate([exr, -eyr, eyr, exr])
    free = used.copy()
    free[[a, b]] = False
    col_of = -np.ones(2 * n, np.int64)
    fu = np.nonzero(free)[0]
    m = len(fu)
    col_of[2 * fu] = np.arange(m)
    col_of[2 * fu + 1] = m + np.arange(m)
    full0 = np.empty(2 * n)
    full0[0::2], full0[1::2] = z0.real, z0.imag
    pin_cols = np.isin(cols // 2, [a, b])
    bvec = -np.bincount(rows[pin_cols], vals[pin_cols] * full0[cols[pin_cols]], minlength=2 * nt)
    keep = ~pin_cols
    rr, cc, vv = rows[keep], col_of[cols[keep]], vals[keep]
    x0 = np.r_[z0.real[fu], z0.imag[fu]]
    if m:
        x, it, res, conv = (solver or _cgnr)(rr, cc, vv, 2 * nt, 2 * m, bvec, x0, tol if tol > 0 else 1e-10,
                                             max_iter)
    else:
        x, it, res, conv = x0, 0, 0.0, True
    uv = np.c_[z0.real, z0.imag]
    uv[fu, 0], uv[fu, 1] = x[:m], x[m:]
    full = np.empty(2 * n)
    full[0::2], full[1::2] = uv[:, 0], uv[:, 1]
    e = np.bincount(rows, vals * full[cols], minlength=2 * nt)
    info = LscmInfo(a, b, int(it), float(res), bool(conv), float(e @ e),
                    "numpy" if solver is None else getattr(solver, "backend", "custom"))
    if normalise:
        uv = _normalise(V, F, uv)
    return uv, info


def _normalise(V, F, uv):
    _, _, a2, ok = _layout(V, F)
    G = F[ok]
    e1, e2 = uv[G[:, 1]] - uv[G[:, 0]], uv[G[:, 2]] - uv[G[:, 0]]
    au = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    a3, auv = 0.5 * a2[ok].sum(), au.sum()
    if auv <= 0:
        return uv
    cen = (au[:, None] * uv[G].mean(1)).sum(0) / auv
    return (uv - cen) * math.sqrt(a3 / auv)


def core_lscm():
    """The compiled lscm of _lithocam, or None while the module is older than lithocam/lscm.hpp."""
    try:
        from .studio.core import lc
    except ImportError:
        return None
    return lc if hasattr(lc, "lscm") else None


def lscm(V, F, pins: Optional[Sequence[int]] = None, normalise: bool = True, tol: float = 1e-10, max_iter: int = 0,
         backend: str = "auto") -> Tuple[np.ndarray, LscmInfo]:
    """LSCM: the C++ core when the module has it (backend "auto" or "core"), else numpy. Returns (uv, info)."""
    V = np.asarray(V, float).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    lc = core_lscm() if backend in ("auto", "core") else None
    if lc is None:
        if backend == "core":
            raise ImportError("_lithocam has no lscm: rebuild bindings/ (see bindings/README.md)")
        return lscm_numpy(V, F, pins, normalise, tol, max_iter)
    pa, pb = (int(pins[0]), int(pins[1])) if pins is not None else (-1, -1)
    try:
        r = lc.lscm(V.ravel().tolist(), F.ravel().astype(int).tolist(), pa, pb, bool(normalise), float(tol),
                    int(max_iter))
    except ValueError:
        raise
    uv = np.asarray(r.uv, float).reshape(-1, 2)
    return uv, LscmInfo(r.pin_a, r.pin_b, r.iterations, r.residual, r.converged, r.energy, "core")


def distortion(V, F, uv) -> Dict[str, np.ndarray]:
    """Per face: angle distortion s1/s2 (1 = conformal), area ratio s1*s2 (uv / 3D), flipped (orientation reversed);
    plus area-weighted mean and max of the angle distortion (as lscm_distortion)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    uv = np.asarray(uv, float)
    X, Y, a2, ok = _layout(V, F)
    x1, x2, y1, y2 = X[:, 1], X[:, 2], Y[:, 1], Y[:, 2]
    det = np.where(ok, x1 * y2 - x2 * y1, 1.0)
    u1 = uv[F[:, 1], 0] - uv[F[:, 0], 0]
    u2 = uv[F[:, 2], 0] - uv[F[:, 0], 0]
    v1 = uv[F[:, 1], 1] - uv[F[:, 0], 1]
    v2 = uv[F[:, 2], 1] - uv[F[:, 0], 1]
    A = (u1 * y2 - u2 * y1) / det
    B = (-u1 * x2 + u2 * x1) / det
    C = (v1 * y2 - v2 * y1) / det
    D = (-v1 * x2 + v2 * x1) / det
    Q = np.hypot(0.5 * (A + D), 0.5 * (C - B))
    R = np.hypot(0.5 * (A - D), 0.5 * (C + B))
    s1, s2 = Q + R, np.abs(Q - R)
    jd = A * D - B * C
    ang = np.where(ok, np.where(s2 > 1e-15 * np.maximum(s1, 1e-300), s1 / np.where(s2 > 0, s2, 1), 1e15), 1.0)
    area = np.where(ok, np.abs(jd), 0.0)
    w = 0.5 * a2 * ok
    return {"angle": ang, "area": area, "flipped": (jd < 0) & ok,
            "angle_mean": float((w * ang).sum() / max(w.sum(), 1e-300)),
            "angle_max": float(ang[ok].max()) if ok.any() else 1.0,
            "area_min": float(area[ok].min()) if ok.any() else 0.0,
            "area_max": float(area[ok].max()) if ok.any() else 0.0}


# ---------------------------------------------------------------- the map and its lookup

@dataclass
class ConformalMap:
    V: np.ndarray                 # (n, 3) surface vertices
    F: np.ndarray                 # (m, 3) faces
    uv: np.ndarray                # (n, 2)
    info: LscmInfo
    dist: Dict[str, np.ndarray]
    VN: np.ndarray = None         # vertex normals
    FN: np.ndarray = None         # face normals
    scale: np.ndarray = None      # per face: 3D length per uv length, sqrt(3D area / uv area)
    _grid: dict = field(default_factory=dict, repr=False)

    @staticmethod
    def build(V, F, pins=None, align_to_plan: bool = True, backend: str = "auto", tol: float = 1e-10,
              max_iter: int = 0) -> "ConformalMap":
        V = np.asarray(V, float).reshape(-1, 3)
        F = np.asarray(F, np.int64).reshape(-1, 3)
        uv, info = lscm(V, F, pins, True, tol, max_iter, backend)
        if align_to_plan:
            uv = _align(uv, V[:, :2])
        d = distortion(V, F, uv)
        FN, A3 = face_normals(V, F)
        m = ConformalMap(V, F, uv, info, d, vertex_normals(V, F), FN)
        m.scale = np.sqrt(np.where(d["area"] > 0, 1.0 / np.where(d["area"] > 0, d["area"], 1), 0.0))
        return m

    @staticmethod
    def from_tris(tris, face_mask=None, **kw) -> "ConformalMap":
        """From a triangle soup; face_mask keeps a region; the largest connected piece of it is mapped."""
        T = np.asarray(tris, float).reshape(-1, 3, 3)
        if face_mask is not None:
            T = T[np.asarray(face_mask, bool)]
        if not len(T):
            raise ValueError("no faces to map")
        V, F = weld(T)
        F = F[largest_component(F, len(V))]
        V, F = compact(V, F)
        return ConformalMap.build(V, F, **kw)

    # -------------------------------------------------------- lookup
    def _index(self):
        if self._grid:
            return self._grid
        T = self.uv[self.F]
        lo, hi = self.uv.min(0), self.uv.max(0)
        nf = len(self.F)
        h = max(float(np.sqrt((hi - lo).prod() / max(nf, 1))) * 2.0, 1e-9)
        nx, ny = max(int(np.ceil((hi[0] - lo[0]) / h)), 1), max(int(np.ceil((hi[1] - lo[1]) / h)), 1)
        tlo = np.floor((T.min(1) - lo) / h).astype(np.int64)
        thi = np.floor((T.max(1) - lo) / h).astype(np.int64)
        tlo = np.clip(tlo, 0, [nx - 1, ny - 1])
        thi = np.clip(thi, 0, [nx - 1, ny - 1])
        cells, faces = [], []
        for f in range(nf):
            ii, jj = np.meshgrid(np.arange(tlo[f, 0], thi[f, 0] + 1), np.arange(tlo[f, 1], thi[f, 1] + 1))
            c = (ii * ny + jj).ravel()
            cells.append(c)
            faces.append(np.full(len(c), f))
        cells, faces = np.concatenate(cells), np.concatenate(faces)
        o = np.argsort(cells, kind="stable")
        cells, faces = cells[o], faces[o]
        start = np.searchsorted(cells, np.arange(nx * ny + 1))
        self._grid = {"lo": lo, "h": h, "nx": nx, "ny": ny, "start": start, "faces": faces}
        return self._grid

    def locate(self, P, tol: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """(face index, barycentric (k, 3)) of uv points P (k, 2); face -1 where the point is in no face. With
        tol > 0 a point outside the chart by at most tol (uv units) takes the nearest face of its grid cell."""
        P = np.asarray(P, float).reshape(-1, 2)
        g = self._index()
        ci = np.floor((P - g["lo"]) / g["h"]).astype(np.int64)
        inside_grid = (ci[:, 0] >= 0) & (ci[:, 0] < g["nx"]) & (ci[:, 1] >= 0) & (ci[:, 1] < g["ny"])
        ci = np.clip(ci, 0, [g["nx"] - 1, g["ny"] - 1])
        cell = ci[:, 0] * g["ny"] + ci[:, 1]
        s, e = g["start"][cell], g["start"][cell + 1]
        cnt = np.where(inside_grid | (tol > 0), e - s, 0)
        q = np.repeat(np.arange(len(P)), cnt)
        off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        f = g["faces"][np.repeat(s, cnt) + off]
        bc = _bary(P[q], self.uv[self.F[f]])
        face = -np.ones(len(P), np.int64)
        bary = np.zeros((len(P), 3))
        inside = np.all(bc >= -1e-9, axis=1)
        if inside.any():
            qi, fi, bi = q[inside], f[inside], bc[inside]
            face[qi[::-1]] = fi[::-1]                  # the first hit per point
            bary[qi[::-1]] = bi[::-1]
        if tol > 0:
            miss = np.nonzero(face < 0)[0]
            if len(miss):
                sel = np.isin(q, miss)
                qm, fm = q[sel], f[sel]
                if len(qm):
                    T = self.uv[self.F[fm]]
                    cp, b2 = _closest_on_tri(P[qm], T)
                    d = np.linalg.norm(cp - P[qm], axis=1)
                    o = np.lexsort((d, qm))
                    qm, fm, d, b2 = qm[o], fm[o], d[o], b2[o]
                    firsts = np.r_[True, qm[1:] != qm[:-1]]
                    for qq, ff, dd, bb in zip(qm[firsts], fm[firsts], d[firsts], b2[firsts]):
                        if dd <= tol:
                            face[qq], bary[qq] = ff, bb
        return face, bary

    def to_surface(self, P, tol: float = 0.0, smooth_normals: bool = True):
        """(3D points (k, 3), unit normals (k, 3), ok (k,)) of uv points; points that map nowhere get NaN."""
        face, bary = self.locate(P, tol)
        ok = face >= 0
        X = np.full((len(face), 3), np.nan)
        N = np.full((len(face), 3), np.nan)
        if ok.any():
            tri = self.F[face[ok]]
            X[ok] = np.einsum("kj,kjd->kd", bary[ok], self.V[tri])
            if smooth_normals:
                n = np.einsum("kj,kjd->kd", bary[ok], self.VN[tri])
                N[ok] = n / np.linalg.norm(n, axis=1, keepdims=True)
            else:
                N[ok] = self.FN[face[ok]]
        return X, N, ok

    def scale_at(self, P, tol: float = 0.0) -> np.ndarray:
        """3D length per uv length at uv points (NaN off the chart)."""
        face, _ = self.locate(P, tol)
        out = np.full(len(face), np.nan)
        out[face >= 0] = self.scale[face[face >= 0]]
        return out

    def uv_of_plan(self, xy) -> np.ndarray:
        """uv of plan points (x, y): the face whose plan projection holds the point (the highest when several do),
        barycentric in plan; NaN where none does. For surfaces seen from +z."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        T = self.V[self.F]
        out = np.full((len(xy), 2), np.nan)
        best = np.full(len(xy), -np.inf)
        for k, p in enumerate(xy):
            bc = _bary(np.repeat(p[None], len(T), 0), T[:, :, :2])
            ins = np.nonzero(np.all(bc >= -1e-9, axis=1))[0]
            for f in ins:
                z = bc[f] @ T[f, :, 2]
                if z > best[k]:
                    best[k] = z
                    out[k] = bc[f] @ self.uv[self.F[f]]
        return out

    def summary(self) -> Dict[str, object]:
        ok = self.dist["area"] > 0
        sc = self.scale[ok]
        return {"vertices": int(len(self.V)), "faces": int(len(self.F)), "backend": self.info.backend,
                "cg_iterations": int(self.info.iterations), "cg_residual": float(self.info.residual),
                "converged": bool(self.info.converged), "angle_distortion_mean": round(self.dist["angle_mean"], 5),
                "angle_distortion_max": round(self.dist["angle_max"], 4),
                "scale_min": round(float(sc.min()), 4) if len(sc) else 0.0,
                "scale_max": round(float(sc.max()), 4) if len(sc) else 0.0,
                "flipped_faces": int(self.dist["flipped"].sum())}


def _align(uv, xy):
    """uv turned and moved (no scaling, no mirror) by the similarity that best fits uv to the plan xy."""
    z = uv[:, 0] + 1j * uv[:, 1]
    w = xy[:, 0] + 1j * xy[:, 1]
    zc, wc = z - z.mean(), w - w.mean()
    a = (wc * np.conj(zc)).sum()
    rot = a / abs(a) if abs(a) > 0 else 1.0
    out = rot * zc + w.mean()
    return np.c_[out.real, out.imag]


def _bary(P, T):
    """Barycentric coordinates (k, 3) of 2D points P (k, 2) in triangles T (k, 3, 2) (Frahan TryBarycentricCoords2D)."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    v0, v1, v2 = b - a, c - a, P - a
    d00 = np.sum(v0 * v0, 1)
    d01 = np.sum(v0 * v1, 1)
    d11 = np.sum(v1 * v1, 1)
    d20 = np.sum(v2 * v0, 1)
    d21 = np.sum(v2 * v1, 1)
    den = d00 * d11 - d01 * d01
    bad = np.abs(den) < 1e-300
    den = np.where(bad, 1.0, den)
    wb = (d11 * d20 - d01 * d21) / den
    wc = (d00 * d21 - d01 * d20) / den
    out = np.c_[1.0 - wb - wc, wb, wc]
    out[bad] = -1.0
    return out


def _closest_on_tri(P, T):
    """Closest points of 2D triangles to P, and their barycentric coordinates (clamped)."""
    bc = _bary(P, T)
    inside = np.all(bc >= 0, axis=1)
    best = np.full(len(P), np.inf)
    cp = np.zeros_like(P)
    bb = np.zeros((len(P), 3))
    cp[inside] = P[inside]
    bb[inside] = bc[inside]
    best[inside] = 0.0
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = T[:, i], T[:, j]
        d = b - a
        t = np.clip(np.sum((P - a) * d, 1) / np.maximum(np.sum(d * d, 1), 1e-300), 0, 1)
        q = a + t[:, None] * d
        dist = np.linalg.norm(q - P, axis=1)
        better = (dist < best) & ~inside
        best[better] = dist[better]
        cp[better] = q[better]
        w = np.zeros((len(P), 3))
        w[:, i], w[:, j] = 1 - t, t
        bb[better] = w[better]
    return cp, bb
