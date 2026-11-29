# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
# Sources: Frahan.StonePack.Core/Masonry/Cutting/{Slab,FracturePlane,SlabCutter,SlabCrossSection,FracturePolygon,
# FractureCutter,FractureCutOptions}.cs and Masonry/Quarry/GeoCut/{SlabPlan,SlabYieldOptimizer,BilletCutter}.cs.
"""Slab and billet planning from a block, and splitting convex blocks along fracture planes.

  Slab                 convex polyhedron (flat vertex list, polygon faces counter-clockwise outward)
  cut / cut_many       successive plane decomposition of convex blocks by infinite fracture planes
                       (Goodman and Shi 1985, Block Theory and its Application to Rock Engineering, Prentice-Hall:
                       the block-pyramid decomposition of a jointed mass)
  cross_section        the convex polygon where a plane meets a slab
  FracturePolygon      a finite convex planar fracture; fracture_cut classifies Spans / Miss / Partial
                       (a finite-disc DFN approximation: Spans and Miss are exact, Partial passes through unless
                       extend_partial is set)
  pick_slab_plan       kerf-aware slab count per axis, minus a penalty per fracture parallel to the slab faces
                       inside the block; the best-scoring plan wins
  slab_planes / billet_planes / cut_billets

Convex input only: a non-convex slab can give a non-simple cap. Units are the caller's (mm in lithocam); the plane
classification epsilon defaults to 1e-9 (absolute): pass a scale-aware eps for very large coordinates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_EPS = 1e-9


@dataclass(frozen=True)
class FracturePlane:
    """Oriented plane through `point` with unit `normal`; positive signed distance = "above"."""
    point: Tuple[float, float, float]
    normal: Tuple[float, float, float]

    @staticmethod
    def of(point, normal) -> "FracturePlane":
        n = np.asarray(normal, dtype=float)
        n2 = float(n @ n)
        if n2 < 1e-24:
            raise ValueError("normal must be non-zero")
        n = n / math.sqrt(n2)
        return FracturePlane(tuple(float(x) for x in point), tuple(float(x) for x in n))

    def signed_distance(self, x) -> np.ndarray:
        return (np.asarray(x, dtype=float) - np.asarray(self.point)) @ np.asarray(self.normal)


class Slab:
    """Convex polyhedral slab: vertices (V x 3) and polygon faces counter-clockwise from outside."""

    def __init__(self, verts, faces):
        self.verts = np.asarray(verts, dtype=float).reshape(-1, 3)
        self.faces: List[List[int]] = [list(map(int, f)) for f in faces]
        nv = len(self.verts)
        for i, f in enumerate(self.faces):
            if len(f) < 3:
                raise ValueError("faces[{}] has {} vertices; need at least 3".format(i, len(f)))
            if min(f) < 0 or max(f) >= nv:
                raise ValueError("faces[{}] index out of range [0, {})".format(i, nv))

    @staticmethod
    def box(xmin, ymin, zmin, xmax, ymax, zmax) -> "Slab":
        if not (xmax > xmin and ymax > ymin and zmax > zmin):
            raise ValueError("max must exceed min on every axis")
        v = [(xmin, ymin, zmin), (xmax, ymin, zmin), (xmax, ymax, zmin), (xmin, ymax, zmin),
             (xmin, ymin, zmax), (xmax, ymin, zmax), (xmax, ymax, zmax), (xmin, ymax, zmax)]
        f = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
        return Slab(v, f)

    def signed_volume(self) -> float:
        s = 0.0
        V = self.verts
        for f in self.faces:
            a = V[f[0]]
            for k in range(1, len(f) - 1):
                s += float(a @ np.cross(V[f[k]], V[f[k + 1]]))
        return s / 6.0

    def aabb(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.verts.min(0), self.verts.max(0)

    def triangles(self) -> np.ndarray:
        out = []
        for f in self.faces:
            for k in range(1, len(f) - 1):
                out.append(self.verts[[f[0], f[k], f[k + 1]]])
        return np.asarray(out).reshape(-1, 3, 3)

    def __repr__(self) -> str:
        return "Slab(V={}, F={}, vol={:.6g})".format(len(self.verts), len(self.faces), self.signed_volume())


# ------------------------------------------------------------------ in-plane basis shared by cap / cross-section
def _basis(n) -> Tuple[np.ndarray, np.ndarray]:
    n = np.asarray(n, dtype=float)
    a = np.abs(n)
    if a[0] <= a[1] and a[0] <= a[2]:
        r = np.array([1.0, 0, 0])
    elif a[1] <= a[0] and a[1] <= a[2]:
        r = np.array([0, 1.0, 0])
    else:
        r = np.array([0, 0, 1.0])
    u = np.cross(n, r)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    v /= np.linalg.norm(v)
    return u, v                                         # u x v = +n


def _ccw_order(P: np.ndarray, n) -> np.ndarray:
    u, v = _basis(n)
    C = P.mean(0)
    R = P - C
    return np.argsort(np.arctan2(R @ v, R @ u), kind="stable")


def _drop_dups(f: List[int]) -> List[int]:
    out: List[int] = []
    for x in f:
        if not out or out[-1] != x:
            out.append(x)
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


def _cut_one(slab: Slab, plane: FracturePlane, eps: float) -> List[Slab]:
    V = slab.verts
    d = plane.signed_distance(V)
    cls = np.where(d > eps, 1, np.where(d < -eps, -1, 0))
    if not (np.any(cls > 0) and np.any(cls < 0)):
        return [slab]
    above_map = -np.ones(len(V), dtype=int)
    below_map = -np.ones(len(V), dtype=int)
    above: List[np.ndarray] = []
    below: List[np.ndarray] = []
    for i in range(len(V)):
        if cls[i] >= 0:
            above_map[i] = len(above)
            above.append(V[i])
        if cls[i] <= 0:
            below_map[i] = len(below)
            below.append(V[i])
    e_above, e_below = {}, {}
    cap: List[Tuple[int, int, np.ndarray]] = []
    seen_on = set()
    af, bf = [], []
    for f in slab.faces:
        fa, fb = [], []
        m = len(f)
        for k in range(m):
            a, b = f[k], f[(k + 1) % m]
            ca, cb = cls[a], cls[b]
            if ca >= 0:
                fa.append(int(above_map[a]))
            if ca <= 0:
                fb.append(int(below_map[a]))
            if ca == 0 and a not in seen_on:
                seen_on.add(a)
                cap.append((int(above_map[a]), int(below_map[a]), V[a]))
            if ca * cb < 0:
                key = (min(a, b), max(a, b))
                if key not in e_above:
                    t = -d[a] / (d[b] - d[a])
                    x = V[a] + t * (V[b] - V[a])
                    e_above[key] = len(above)
                    above.append(x)
                    e_below[key] = len(below)
                    below.append(x)
                    cap.append((e_above[key], e_below[key], x))
                fa.append(e_above[key])
                fb.append(e_below[key])
        fa, fb = _drop_dups(fa), _drop_dups(fb)
        if len(fa) >= 3:
            af.append(fa)
        if len(fb) >= 3:
            bf.append(fb)
    if len(cap) >= 3:
        o = _ccw_order(np.asarray([c[2] for c in cap]), plane.normal)
        cb = _drop_dups([cap[i][1] for i in o])            # below piece: outward = +normal
        ca = _drop_dups([cap[i][0] for i in o[::-1]])      # above piece: outward = -normal
        if len(cb) >= 3:
            bf.append(cb)
        if len(ca) >= 3:
            af.append(ca)
    pieces = []
    if len(af) >= 4:
        pieces.append(Slab(np.asarray(above), af))
    if len(bf) >= 4:
        pieces.append(Slab(np.asarray(below), bf))
    return pieces if len(pieces) == 2 else [slab]


def cut(slab: Slab, planes, eps: float = DEFAULT_EPS) -> List[Slab]:
    """Cut one slab by a plane or an ordered list of planes; every plane splits every current piece."""
    if eps < 0:
        raise ValueError("eps must be >= 0")
    if isinstance(planes, FracturePlane):
        planes = [planes]
    cur = [slab]
    for pl in planes:
        cur = [q for s in cur for q in _cut_one(s, pl, eps)]
    return cur


def cut_many(slabs: Sequence[Slab], planes: Sequence[FracturePlane], eps: float = DEFAULT_EPS
             ) -> Tuple[List[Slab], List[int]]:
    """Cut several slabs; returns (pieces, parent index of each piece)."""
    pieces, parents = list(slabs), list(range(len(slabs)))
    for pl in planes:
        np_, nq = [], []
        for s, p in zip(pieces, parents):
            for q in _cut_one(s, pl, eps):
                np_.append(q)
                nq.append(p)
        pieces, parents = np_, nq
    return pieces, parents


def cross_section(slab: Slab, plane: FracturePlane, eps: float = DEFAULT_EPS) -> np.ndarray:
    """The convex polygon (K x 3, counter-clockwise about +normal) where the plane cuts the slab; empty (0 x 3) when
    the plane misses or only touches an edge or vertex."""
    V = slab.verts
    d = plane.signed_distance(V)
    cls = np.where(d > eps, 1, np.where(d < -eps, -1, 0))
    if not (np.any(cls > 0) and np.any(cls < 0)):
        return np.zeros((0, 3))
    pts, seen_e, seen_v = [], set(), set()
    for f in slab.faces:
        m = len(f)
        for k in range(m):
            a, b = f[k], f[(k + 1) % m]
            if cls[a] == 0 and a not in seen_v:
                seen_v.add(a)
                pts.append(V[a])
            if cls[a] * cls[b] < 0:
                key = (min(a, b), max(a, b))
                if key not in seen_e:
                    seen_e.add(key)
                    t = -d[a] / (d[b] - d[a])
                    pts.append(V[a] + t * (V[b] - V[a]))
    if len(pts) < 3:
        return np.zeros((0, 3))
    P = np.asarray(pts)
    return P[_ccw_order(P, plane.normal)]


class FracturePolygon:
    """Finite convex planar fracture. The supporting plane comes from the first three non-collinear vertices, its
    normal by the right-hand rule of the vertex order."""

    def __init__(self, boundary, planarity_tol: float = 1e-6, convexity_tol: float = 1e-9):
        B = np.asarray(boundary, dtype=float).reshape(-1, 3)
        if len(B) < 3:
            raise ValueError("polygon needs at least 3 vertices, got {}".format(len(B)))
        plane = None
        for i in range(1, len(B)):
            for j in range(i + 1, len(B)):
                t = np.cross(B[i] - B[0], B[j] - B[0])
                if float(t @ t) > 1e-20:
                    plane = FracturePlane.of(B[0], t)
                    break
            if plane:
                break
        if plane is None:
            raise ValueError("polygon vertices are collinear; cannot derive the supporting plane")
        dist = np.abs(plane.signed_distance(B))
        if np.any(dist > planarity_tol):
            raise ValueError("polygon vertex {} is {:.3g} from the supporting plane; the polygon must be planar".format(
                int(np.argmax(dist)), float(dist.max())))
        n = np.asarray(plane.normal)
        sign = 0.0
        for i in range(len(B)):
            c = np.cross(B[i] - B[i - 1], B[(i + 1) % len(B)] - B[i]) @ n
            if abs(c) <= convexity_tol:
                continue
            if sign == 0.0:
                sign = math.copysign(1.0, c)
            elif math.copysign(1.0, c) != sign:
                raise ValueError("polygon is non-convex at vertex {}".format(i))
        self.boundary = B
        self.plane = plane

    @staticmethod
    def rectangle_xy(xmin, xmax, ymin, ymax, z) -> "FracturePolygon":
        if not (xmax > xmin and ymax > ymin):
            raise ValueError("max must exceed min on both axes")
        return FracturePolygon([(xmin, ymin, z), (xmax, ymin, z), (xmax, ymax, z), (xmin, ymax, z)])


def _contains_all(poly: FracturePolygon, xs: np.ndarray, tol: float) -> bool:
    u, v = _basis(poly.plane.normal)
    o = np.asarray(poly.plane.point)
    P2 = np.c_[(poly.boundary - o) @ u, (poly.boundary - o) @ v]
    n = len(P2)
    s = 0.0
    for i in range(n):
        e1 = P2[(i + 1) % n] - P2[i]
        e2 = P2[(i + 2) % n] - P2[(i + 1) % n]
        s += e1[0] * e2[1] - e1[1] * e2[0]
    sign = 1.0 if s >= 0 else -1.0
    Q = np.c_[(xs - o) @ u, (xs - o) @ v]
    for q in Q:
        for i in range(n):
            e = P2[(i + 1) % n] - P2[i]
            r = q - P2[i]
            if sign * (e[0] * r[1] - e[1] * r[0]) < -tol:
                return False
    return True


def fracture_cut(slab: Slab, poly: FracturePolygon, extend_partial: bool = False, eps: float = DEFAULT_EPS,
                 containment_tol: float = 1e-7) -> Tuple[List[Slab], str]:
    """Cut a slab by a finite fracture: ("spans": the polygon covers the cross-section, the slab is split),
    ("miss": no cross-section), ("partial": the fracture ends inside the slab, passthrough), or
    ("partial_extended": partial, split along the supporting plane because extend_partial is set)."""
    xs = cross_section(slab, poly.plane, eps)
    if len(xs) == 0:
        return [slab], "miss"
    if _contains_all(poly, xs, containment_tol):
        return cut(slab, poly.plane, eps), "spans"
    if extend_partial:
        return cut(slab, poly.plane, eps), "partial_extended"
    return [slab], "partial"


def fracture_cut_many(slabs: Sequence[Slab], polys: Sequence[FracturePolygon], extend_partial: bool = False,
                      eps: float = DEFAULT_EPS, containment_tol: float = 1e-7) -> List[Slab]:
    cur = list(slabs)
    for p in polys:
        cur = [q for s in cur for q in fracture_cut(s, p, extend_partial, eps, containment_tol)[0]]
    return cur


# ------------------------------------------------------------------ slab and billet plans (GeoCut)
AXES = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class SlabPlan:
    axis: str            # "x", "y" or "z": the slab faces are normal to this axis
    thickness: float
    kerf: float

    def __post_init__(self):
        if self.axis not in AXES:
            raise ValueError("axis must be x, y or z")
        if self.thickness <= 0:
            raise ValueError("thickness must be > 0")
        if self.kerf < 0:
            raise ValueError("kerf must be >= 0")


@dataclass
class SlabYield:
    plan: SlabPlan
    slab_count: int
    yield_fraction: float
    conflicts: int
    score: float


def pick_slab_plan(block: Slab, fractures: Sequence[FracturePlane], candidates: Sequence[SlabPlan],
                   conflict_penalty: float = 0.05, alignment_tol_rad: float = 0.10) -> SlabYield:
    """Best plan by score = yield - penalty x conflicts. Slab count = floor((extent + kerf) / (thickness + kerf));
    a conflict is a fracture whose normal is within alignment_tol of the slab axis and whose point lies in the block
    box (port of SlabYieldOptimizer.PickBest; the first of equal scores wins)."""
    if not candidates:
        raise ValueError("candidates required")
    lo, hi = block.aabb()
    ext = hi - lo
    vol = float(np.prod(ext))
    if not vol > 0:
        raise ValueError("block has a degenerate box")
    best: Optional[SlabYield] = None
    cos_lim = math.cos(alignment_tol_rad)
    for plan in candidates:
        a = AXES[plan.axis]
        others = [ext[i] for i in range(3) if i != a]
        pitch = plan.thickness + plan.kerf
        count = max(0, int(math.floor((ext[a] + plan.kerf) / pitch))) if pitch > 0 else 0
        y = count * plan.thickness * others[0] * others[1] / vol
        conf = 0
        for f in fractures:
            if abs(f.normal[a]) < cos_lim:
                continue
            p = np.asarray(f.point)
            if np.all(p >= lo) and np.all(p <= hi):
                conf += 1
        r = SlabYield(plan, count, y, conf, y - conflict_penalty * conf)
        if best is None or r.score > best.score:
            best = r
    return best


def three_axis_plans(thickness: float, kerf: float) -> List[SlabPlan]:
    return [SlabPlan(a, thickness, kerf) for a in ("x", "y", "z")]


def _axis_planes(block: Slab, axis: str, width: float, kerf: float) -> List[FracturePlane]:
    lo, hi = block.aabb()
    a = AXES[axis]
    n = np.zeros(3)
    n[a] = 1.0
    mid = (lo + hi) / 2.0
    out = []
    off = lo[a] + width
    while off + kerf < hi[a]:
        p = mid.copy()
        p[a] = off
        out.append(FracturePlane.of(p, n))
        off += width + kerf
    return out


def slab_planes(plan: SlabPlan, block: Slab) -> List[FracturePlane]:
    """One plane per slab boundary, every thickness + kerf from the block's low side (SlabYieldOptimizer.
    ToFracturePlanes). The kerf is not removed: the planes are the faces of consecutive slabs."""
    return _axis_planes(block, plan.axis, plan.thickness, plan.kerf)


def billet_planes(slab: Slab, axis: str, width: float, kerf: float) -> List[FracturePlane]:
    if width <= 0:
        raise ValueError("billet width must be > 0")
    if kerf < 0:
        raise ValueError("kerf must be >= 0")
    if axis not in AXES:
        raise ValueError("axis must be x, y or z")
    return _axis_planes(slab, axis, width, kerf)


def cut_billets(slabs: Sequence[Slab], axis: str, width: float, kerf: float) -> List[Slab]:
    """Split each slab into billets of `width` along `axis` (BilletCutter.CutAll)."""
    out: List[Slab] = []
    for s in slabs:
        out += cut(s, billet_planes(s, axis, width, kerf))
    return out
