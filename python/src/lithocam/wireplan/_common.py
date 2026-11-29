# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Shared data and geometry of lithocam.wireplan: the typed refusal, the face view of a ruled-face report, and small
numpy kernels (unit vectors, segment distances, line clipping, signed distance helpers).

Not a geometry kernel: every function here works on points, segments and boxes in the caller's units.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------- refusal

@dataclass
class Refusal:
    """A typed refusal: `code` names the rule that refused, `reason` says it in words, `detail` holds the numbers."""
    code: str
    reason: str
    detail: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {"code": self.code, "reason": self.reason, "detail": jsonable(self.detail)}


class WirePlanError(ValueError):
    """Raised by `raise_if` with the refusal attached."""

    def __init__(self, refusal: Refusal):
        super().__init__("{}: {}".format(refusal.code, refusal.reason))
        self.refusal = refusal


def raise_if(refusal: Optional[Refusal]) -> None:
    if refusal is not None:
        raise WirePlanError(refusal)


def jsonable(x):
    """numpy arrays, tuples, dataclasses and nested containers as plain JSON values."""
    if isinstance(x, Refusal):
        return x.to_dict()
    if is_dataclass(x) and not isinstance(x, type):
        return jsonable(asdict(x))
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


# ---------------------------------------------------------------- vectors and segments

def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n == 0.0 or not math.isfinite(n):
        raise ValueError("zero-length direction")
    return v / n


def _cross2(a, b) -> float:
    """z of the cross product of two 2D vectors."""
    return float(a[0] * b[1] - a[1] * b[0])


def axial_angle_deg(a, b) -> float:
    """Angle between two lines (0 to 90 degrees): the sign of the directions does not count."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = abs(float(a @ b)) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-300)
    return math.degrees(math.acos(min(1.0, c)))


def point_line_dist(P, a, d) -> np.ndarray:
    """Distance of points P (n, 3) from the infinite line a + t d (d unit)."""
    P = np.atleast_2d(np.asarray(P, float))
    w = P - a
    return np.linalg.norm(w - (w @ d)[:, None] * d, axis=1)


def seg_seg(p0, p1, q0, q1) -> Tuple[float, float, float]:
    """(distance, s, t) of the closest points p0 + s (p1 - p0) and q0 + t (q1 - q0), s, t in [0, 1] (Ericson,
    Real-Time Collision Detection, 5.1.9)."""
    p0, p1, q0, q1 = (np.asarray(v, float) for v in (p0, p1, q0, q1))
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    eps = 1e-300
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r)), 0.0, 0.0
    if a <= eps:
        s, t = 0.0, min(max(f / e, 0.0), 1.0)
    else:
        c = float(d1 @ r)
        if e <= eps:
            t, s = 0.0, min(max(-c / a, 0.0), 1.0)
        else:
            b = float(d1 @ d2)
            den = a * e - b * b
            s = min(max((b * f - c * e) / den, 0.0), 1.0) if den > 1e-12 * a * e else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, min(max(-c / a, 0.0), 1.0)
            elif t > 1.0:
                t, s = 1.0, min(max((b - c) / a, 0.0), 1.0)
    c1, c2 = p0 + d1 * s, q0 + d2 * t
    return float(np.linalg.norm(c1 - c2)), float(s), float(t)


def clip_line_box(a, d, lo, hi) -> Optional[Tuple[float, float]]:
    """Parameters (t0, t1) of the infinite line a + t d inside the box [lo, hi], or None (slab method)."""
    a, d, lo, hi = (np.asarray(v, float) for v in (a, d, lo, hi))
    t0, t1 = -math.inf, math.inf
    for k in range(3):
        if abs(d[k]) < 1e-15:
            if a[k] < lo[k] or a[k] > hi[k]:
                return None
            continue
        u, v = (lo[k] - a[k]) / d[k], (hi[k] - a[k]) / d[k]
        t0, t1 = max(t0, min(u, v)), min(t1, max(u, v))
        if t0 > t1:
            return None
    return t0, t1


def rot_axis(axis, ang: float) -> np.ndarray:
    """3x3 rotation by `ang` radians about the unit axis (Rodrigues)."""
    k = unit(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def rot_about(point, axis, ang: float) -> np.ndarray:
    """4x4 rotation by `ang` radians about the line through `point` along `axis`."""
    R = rot_axis(axis, ang)
    p = np.asarray(point, float)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p - R @ p
    return T


def apply(T, P) -> np.ndarray:
    P = np.asarray(P, float)
    return P @ np.asarray(T, float)[:3, :3].T + np.asarray(T, float)[:3, 3]


# ---------------------------------------------------------------- signed distance helpers (negative inside)

SDF = Callable[[np.ndarray], np.ndarray]


def box_sdf(lo, hi) -> SDF:
    """Exact signed distance of the box [lo, hi]."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c, h = (lo + hi) / 2, (hi - lo) / 2

    def f(P):
        q = np.abs(np.atleast_2d(np.asarray(P, float)) - c) - h
        out = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        return out + np.minimum(q.max(axis=1), 0.0)
    return f


def cylinder_sdf(base, axis, radius: float, height: float) -> SDF:
    """Exact signed distance of a solid cylinder: centre of its bottom disc `base`, unit `axis`, radius, height."""
    b, a = np.asarray(base, float), unit(axis)
    r, hh = float(radius), float(height)

    def f(P):
        w = np.atleast_2d(np.asarray(P, float)) - b
        z = w @ a
        rad = np.linalg.norm(w - z[:, None] * a, axis=1)
        dr, dz = rad - r, np.maximum(-z, z - hh)
        return np.minimum(np.maximum(dr, dz), 0.0) + np.hypot(np.maximum(dr, 0.0), np.maximum(dz, 0.0))
    return f


def union_sdf(*fs: SDF) -> SDF:
    fs = [f for f in fs if f is not None]

    def f(P):
        P = np.atleast_2d(np.asarray(P, float))
        out = np.full(len(P), np.inf)
        for g in fs:
            out = np.minimum(out, g(P))
        return out
    return f


def mesh_sdf(V, F, chunk_rows: int = 4096) -> SDF:
    """Signed distance of a closed triangle mesh: the exact distance to the nearest triangle (lithocam.ruledmesh
    closest_on_triangles), negative inside: by the outward normal of the nearest triangle when the nearest point lies
    inside its face, by the sum of the normals of the triangles sharing it on an edge, else (at a vertex, or when that
    side is ambiguous) by the majority of the crossing parities along three skew rays. Triangles are binned on grids
    of cell `cap` (doubled per pass until each query finds its nearest triangle), so the distance stays exact. Exact
    is needed here (the checks use it as a proof), which is why lithocam.pointsdf (a smooth fit to a point cloud,
    without a bound) is not used."""
    from ..ruledmesh import closest_on_triangles
    V = np.asarray(V, float).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    Ct = (A + B + C) / 3.0
    Rt = np.max(np.linalg.norm(np.stack([A, B, C], 1) - Ct[:, None, :], axis=2), axis=1)
    e1, e2 = B - A, C - A
    rays = [unit(np.asarray(r, float)) for r in ((0.31, 0.77, 0.55), (-0.62, 0.13, 0.77), (0.11, -0.83, -0.29))]
    pre = []
    for ray in rays:                         # three skew rays: the majority survives a ray through a shared edge
        pv = np.cross(ray, e2)
        det = np.einsum("ij,ij->i", e1, pv)
        okd = np.abs(det) > 1e-14
        pre.append((ray, pv, okd, np.where(okd, 1.0 / np.where(okd, det, 1.0), 0.0)))
    nT = len(F)
    kk = min(8, nT)

    def unsigned(P):
        P = np.atleast_2d(np.asarray(P, float))
        out = np.empty(len(P))
        m = max(1, min(chunk_rows, 2_000_000 // max(nT, 1)))
        for s in range(0, len(P), m):
            Q = P[s:s + m]
            k = len(Q)
            lb = np.maximum(np.linalg.norm(Q[:, None, :] - Ct[None], axis=2) - Rt[None], 0.0)
            part = np.argpartition(lb, kk - 1, axis=1)[:, :kk] if kk < nT else np.tile(np.arange(nT), (k, 1))
            rows = np.repeat(np.arange(k), part.shape[1])
            cols = part.reshape(-1)
            X, _ = closest_on_triangles(Q[rows], A[cols], B[cols], C[cols])
            d = np.linalg.norm(Q[rows] - X, axis=1).reshape(k, -1).min(axis=1)
            more = lb < d[:, None]
            more[np.arange(k)[:, None], part] = False
            ri, ci = np.nonzero(more)
            if len(ri):
                X2, _ = closest_on_triangles(Q[ri], A[ci], B[ci], C[ci])
                np.minimum.at(d, ri, np.linalg.norm(Q[ri] - X2, axis=1))
            out[s:s + k] = d
        return out

    def inside(P):
        P = np.atleast_2d(np.asarray(P, float))
        out = np.zeros(len(P), bool)
        m = max(1, 2_000_000 // max(nT, 1))
        for s in range(0, len(P), m):
            Q = P[s:s + m]
            S = Q[:, None, :] - A[None]
            q = np.cross(S, e1[None])
            votes = np.zeros(len(Q), np.int64)
            for ray, pv, okd, inv in pre:
                u = np.einsum("kti,ti->kt", S, pv) * inv
                v = np.einsum("kti,i->kt", q, ray) * inv
                t = np.einsum("kti,ti->kt", q, e2) * inv
                hit = okd & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
                votes += hit.sum(axis=1) % 2 == 1
            out[s:s + len(Q)] = votes >= 2
        return out

    grids: Dict[float, Tuple[np.ndarray, Dict[Tuple[int, int, int], np.ndarray]]] = {}

    def capped(P, cap: float):
        """min(unsigned distance, cap): exact below cap (triangles binned on a grid of cell cap, each query takes the
        triangles of its cell and the 26 around it), cap otherwise; a lower bound everywhere."""
        P = np.atleast_2d(np.asarray(P, float))
        cap = float(cap)
        if cap not in grids:
            lo = np.minimum(np.minimum(A, B), C).min(axis=0) - cap
            T0 = np.floor((np.minimum(np.minimum(A, B), C) - lo) / cap).astype(np.int64)
            T1 = np.floor((np.maximum(np.maximum(A, B), C) - lo) / cap).astype(np.int64)
            cells: Dict[Tuple[int, int, int], List[int]] = {}
            for t, (a, b) in enumerate(zip(T0.tolist(), T1.tolist())):
                for x in range(a[0], b[0] + 1):
                    for y in range(a[1], b[1] + 1):
                        for z in range(a[2], b[2] + 1):
                            cells.setdefault((x, y, z), []).append(t)
            grids[cap] = (lo, {k: np.array(v, np.int64) for k, v in cells.items()})
        lo, cells = grids[cap]
        out = np.full(len(P), cap)
        K = np.floor((P - lo) / cap).astype(np.int64)
        keys, inv = np.unique(K, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        for j, key in enumerate(keys.tolist()):
            cand = [cells.get((key[0] + dx, key[1] + dy, key[2] + dz)) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                    for dz in (-1, 0, 1)]
            cand = [c for c in cand if c is not None]
            if not cand:
                continue
            tri = np.unique(np.concatenate(cand))
            rows = np.nonzero(inv == j)[0]
            Q = P[rows]
            for a in range(0, len(Q), max(1, 2_000_000 // len(tri))):
                q = Q[a:a + max(1, 2_000_000 // len(tri))]
                rr = np.repeat(np.arange(len(q)), len(tri))
                cc = np.tile(tri, len(q))
                X, reg = closest_on_triangles(q[rr], A[cc], B[cc], C[cc])
                D = np.linalg.norm(q[rr] - X, axis=1).reshape(len(q), -1)
                k = np.argmin(D, axis=1)
                sel = np.arange(len(q)) * len(tri) + k
                d = D[np.arange(len(q)), k]
                o = rows[a:a + len(q)]
                out[o] = np.minimum(d, cap)
                if signed:
                    # the side of the nearest triangle when the nearest point is inside its face; on an edge the
                    # sum of the normals of the triangles that share the nearest point (the edge's pseudo-normal,
                    # exact for an edge of two faces); at a vertex the parity of ray crossings
                    rg = reg[sel]
                    face, edge_ = rg == 0, rg >= 4
                    tie = D <= d[:, None] + 1e-9 * np.maximum(d[:, None], 1.0)
                    Nsum = (tie[..., None] * Nf[tri][None, :, :]).sum(axis=1)
                    Nuse = np.where(face[:, None], Nf[cc[sel]], Nsum)
                    dot = np.einsum("ij,ij->i", q - X[sel], Nuse)
                    ins = dot < 0
                    # ambiguous (normals that cancel, as at a point between two opposite faces): the parity vote
                    weak = np.abs(dot) <= 0.5 * d * np.linalg.norm(Nuse, axis=1)
                    vert = (~(face | edge_) | weak) & (d < cap)
                    if vert.any():
                        ins[vert] = inside(q[vert])
                    out[o] = np.where(ins & (d < cap), -d, out[o])
        return out

    # outward face normals (the mesh's own orientation, flipped if its signed volume is negative)
    Nf = np.cross(e1, e2)
    Nf /= np.maximum(np.linalg.norm(Nf, axis=1, keepdims=True), 1e-300)
    if float(np.einsum("ij,ij->", A, np.cross(B, C))) < 0:
        Nf = -Nf
    signed = False

    def capped_signed(P, cap: float):
        """Signed distance where |d| < cap (exact), cap elsewhere (where the sign is not taken)."""
        nonlocal signed
        signed = True
        try:
            return capped(P, cap)
        finally:
            signed = False

    edge = float(np.median(np.linalg.norm(e1, axis=1))) if nT else 1.0
    span = float(np.max(np.ptp(V, axis=0))) if len(V) else 1.0

    def f(P):
        """Exact signed distance: the capped query with a cap doubled from about two edge lengths until every point
        has its nearest triangle within the cap (a few grids, each built once)."""
        P = np.atleast_2d(np.asarray(P, float))
        out = np.empty(len(P))
        todo = np.arange(len(P))
        cap = max(2.0 * edge, 1e-9 * max(span, 1.0))
        while len(todo):
            d = capped_signed(P[todo], cap)
            done = np.abs(d) < cap
            out[todo[done]] = d[done]
            todo = todo[~done]
            cap *= 2.0
            if cap > 64.0 * max(span, 1.0) and len(todo):
                dd = unsigned(P[todo])
                out[todo] = np.where(inside(P[todo]), -dd, dd)
                break
        return out
    f.unsigned, f.inside, f.capped, f.capped_signed = unsigned, inside, capped, capped_signed
    f.box = (V.min(axis=0), V.max(axis=0))
    return f


def _edt_sq(mask: np.ndarray, grow: int = 0) -> np.ndarray:
    """Squared Euclidean distance (in grid steps) from every node to the nearest True node, or with grow = 1 to the
    nearest cube of side 2 steps centred on a True node; separable and exact (brute force per axis line, numpy
    only)."""
    big = float(sum(mask.shape)) ** 2 + 1.0
    D = np.where(mask, 0.0, big)
    for ax in range(3):
        D = np.moveaxis(D, ax, -1)
        n = D.shape[-1]
        j = np.arange(n, dtype=float)
        W = np.maximum(np.abs(j[:, None] - j[None, :]) - grow, 0.0) ** 2      # (i, j)
        flat = D.reshape(-1, n)
        res = np.empty_like(flat)
        for a in range(0, len(flat), 4096):
            res[a:a + 4096] = np.min(flat[a:a + 4096, None, :] + W[None], axis=2)
        D = np.moveaxis(res.reshape(D.shape), -1, ax)
    return D


def grid_sdf(stock, *, kerf_excess: float) -> SDF:
    """A lower bound of the distance to the stone of a voxel stock (lithocam.sdfstock.SdfStock or any object with
    .sdf, .origin, .cell, .band): it never exceeds the distance to the modelled stone, so a test that passes on it
    passes on the stone (the hull proof of lithocam.wireplan.hull needs this).

    Node values. A value below band x cell came from SdfStock's exact box distance and its cuts, max(sdf, -tool):
    each is a lower bound of the true distance. A value at band x cell is not trusted: it is either the clamp far from
    the stone or a node of a piece lithocam.offcut removed (set to +band cells while the stone may be next to it).
    Such a node takes the larger of (a) its exact distance to the cells that have a solid corner (the modelled solid,
    where trilinear interpolation is <= 0, lies in those cells; the 8 cells around a solid node form a cube of side
    2h, so this is a separable transform) and (b) the trusted values carried
    over the grid by f(v) >= f(w) - |v - w| (26 neighbours, a path no shorter than the straight line), and at most
    band x cell.
    Query. f(q) >= max over the 8 corners v of its cell of (f(v) - |q - v|) (1-Lipschitz); outside the grid, also the
    distance to the grid box (the stone lies inside it).
    kerf_excess: how much wider the model's kerf is than the wire's (lithocam.offcut cuts with max(wire radius,
    0.6 cell)); the real stone reaches that much closer to a kerf than the model, so it is subtracted from the bound
    (0 for a stock that is the stone itself). The bound is then a lower bound of the distance to the real stone.
    Error: never above the true distance; below it by at most the distance to the nearest corner, h sqrt(3) / 2, where
    the node values are exact (more where nodes sit at the band x cell clamp: the bound there is the clamp less the
    corner distance), and next to removed pieces by up to the depth of the modelled surface inside its
    cell (at most h sqrt(3))."""
    G0 = np.asarray(stock.sdf, dtype=float)
    o, h = np.asarray(stock.origin, float), float(stock.cell)
    band = float(stock.band)                    # SdfStock's own clamp, in cells (no value assumed here)
    cap = band * h
    shp = np.array(G0.shape)
    hi = o + h * (shp - 1)
    solid = G0 <= 0
    unknown = G0 >= cap * (1 - 1e-6)
    L = G0.copy()
    if unknown.any():
        ds = np.sqrt(_edt_sq(solid, 1)) * h if solid.any() else np.full(G0.shape, cap)
        prop = np.where(unknown, -np.inf, G0)
        steps = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                 if (dx, dy, dz) != (0, 0, 0)]
        for _ in range(int(math.ceil(band)) + 2):
            new = prop.copy()
            for dx, dy, dz in steps:
                ln = h * math.sqrt(dx * dx + dy * dy + dz * dz)
                src = [slice(max(0, -d), n - max(0, d)) for d, n in zip((dx, dy, dz), G0.shape)]
                dst = [slice(max(0, d), n - max(0, -d)) for d, n in zip((dx, dy, dz), G0.shape)]
                new[tuple(dst)] = np.maximum(new[tuple(dst)], prop[tuple(src)] - ln)
            new = np.where(unknown, new, G0)
            if np.array_equal(new, prop):
                break
            prop = new
        L = np.where(unknown, np.minimum(np.maximum(np.maximum(ds, prop), 0.0), cap), G0)
    corners = [(dx, dy, dz) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)]
    excess = float(kerf_excess)
    if not excess >= 0:
        raise ValueError("kerf_excess must be >= 0")

    def f(P):
        P = np.atleast_2d(np.asarray(P, float))
        Q = np.clip(P, o, hi)
        x = (Q - o) / h
        i0 = np.clip(np.floor(x).astype(np.int64), 0, shp - 2)
        best = np.full(len(P), -np.inf)
        for dx, dy, dz in corners:
            idx = i0 + np.array([dx, dy, dz])
            v = o + idx * h
            best = np.maximum(best, L[idx[:, 0], idx[:, 1], idx[:, 2]] - np.linalg.norm(P - v, axis=1))
        outside = np.linalg.norm(P - Q, axis=1)
        return np.where(outside > 0, np.maximum(best, outside), best) - excess
    return f


def hull2(P) -> np.ndarray:
    """Convex hull of 2D points, counter-clockwise (monotone chain), as points; collinear points dropped. The one
    2D hull of lithocam.wireplan."""
    P = np.unique(np.round(np.asarray(P, float).reshape(-1, 2), 9), axis=0)
    if len(P) < 3:
        return P
    P = P[np.lexsort((P[:, 1], P[:, 0]))]

    def half(pts):
        h = []
        for q in pts:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - \
                    (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h
    lo, up = half(P), half(P[::-1])
    return np.array(lo[:-1] + up[:-1])


# ---------------------------------------------------------------- the face view of a ruled-face report

@dataclass
class Face:
    """One face of a ruled-face report (lithocam.ruled RuledReport or lithocam.ruledmesh.wire_ruled_json).

    rulings: (n, 2, 3) end points; normals: (n, 3) outward unit normals (the kerf side: the wire centre runs at the
    ruling plus the wire radius along the normal); planar: the face is a plane (its ruling direction is then free)."""
    index: int
    surface: str
    label: str
    reason: str
    rulings: np.ndarray
    normals: np.ndarray
    planar: bool
    plane: Optional[Tuple[np.ndarray, np.ndarray]] = None     # (point, unit normal) when planar
    coverage: Optional[float] = None
    ordered: bool = False

    @property
    def mids(self) -> np.ndarray:
        return self.rulings.mean(axis=1)

    def mean_normal(self) -> np.ndarray:
        n = self.normals.sum(axis=0) if len(self.normals) else np.zeros(3)
        return n / np.linalg.norm(n) if np.linalg.norm(n) > 0 else n


def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def load_report(report) -> Tuple[List[Face], Dict[str, object]]:
    """Faces and rules of a ruled-face report: a path to its JSON, the JSON dict, a lithocam.ruled.RuledReport or the
    object lithocam.wirepath.load_ruled_json returns. Faces keep their report index."""
    if isinstance(report, (str, Path)):
        report = json.loads(Path(report).read_text(encoding="utf-8"))
    rules = _get(report, "rules", {}) or {}
    if not isinstance(rules, dict):
        rules = asdict(rules) if is_dataclass(rules) else dict(vars(rules))
    faces = []
    for f in _get(report, "faces", []):
        rs = _get(f, "rulings", []) or []
        R = np.array([[np.asarray(_get(r, "p0"), float), np.asarray(_get(r, "p1"), float)] for r in rs],
                     dtype=float).reshape(-1, 2, 3)
        N = np.array([np.asarray(_get(r, "normal"), float) for r in rs], dtype=float).reshape(-1, 3)
        nn = np.linalg.norm(N, axis=1, keepdims=True)
        N = np.where(nn > 0, N / np.maximum(nn, 1e-300), N)
        surface = str(_get(f, "surface", "") or "")
        faces.append(Face(int(_get(f, "index")), surface, str(_get(f, "label", "")), str(_get(f, "reason", "")),
                          R, N, False, None, _get(f, "coverage"), bool(_get(f, "ordered", False))))
    return faces, rules


def fit_plane(P) -> Tuple[np.ndarray, np.ndarray, float]:
    """(centroid, unit normal, largest distance of the points from the plane) of the least-squares plane."""
    P = np.asarray(P, float).reshape(-1, 3)
    c = P.mean(axis=0)
    _, s, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[-1]
    return c, n, float(np.max(np.abs((P - c) @ n))) if len(P) else 0.0


def mark_planar(faces: Sequence[Face], dist_tol: float) -> None:
    """Sets Face.planar and Face.plane: a face is planar when its report says `plane`, or when it is a mesh face whose
    ruling end points all lie within dist_tol of one plane and span it (rank 2). A B-rep face of another surface type
    is never taken as planar."""
    for f in faces:
        P = f.rulings.reshape(-1, 3)
        if len(P) < 3:
            continue
        c, n, dev = fit_plane(P)
        spread = np.linalg.svd(P - c, compute_uv=False)
        spans = len(spread) >= 2 and spread[1] > 1e-9 * max(spread[0], 1e-300)
        if f.surface == "plane" or (f.surface in ("mesh", "") and spans and dev <= dist_tol):
            mn = f.mean_normal()
            if float(n @ mn) < 0:
                n = -n
            f.planar, f.plane = True, (c, n)


def sweep_order(R: np.ndarray) -> np.ndarray:
    """Indices of rulings (n, 2, 3) sorted along the sweep: their midpoints projected on the midpoints' main
    direction (as lithocam.wirepath.order_rulings)."""
    if len(R) < 2:
        return np.arange(len(R))
    m = R.mean(axis=1)
    c = m - m.mean(axis=0)
    ax = np.linalg.svd(c, full_matrices=False)[2][0]
    return np.lexsort((np.arange(len(R)), np.round(c @ ax, 9)))


def align_rulings(R: np.ndarray) -> np.ndarray:
    """Rulings with p0 and p1 swapped where needed so that each points the way of the one before it."""
    R = np.array(R, dtype=float, copy=True)
    for k in range(1, len(R)):
        if float((R[k, 1] - R[k, 0]) @ (R[k - 1, 1] - R[k - 1, 0])) < 0:
            R[k] = R[k, ::-1]
    return R
