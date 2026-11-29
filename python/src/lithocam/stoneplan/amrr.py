# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
# Source: Frahan.StonePack.Core/Masonry/Quarry/BlockCutOpt/AmrrPlanner.cs 107-271 (constants from
# BlockCutOptTolerances.cs: AmrrConvergenceFraction 1e-3, MaxCuts 100).
"""In-block plane-sequence cutting toward a target (Shao, Liu, Gao 2022, as ported in Frahan's AmrrPlanner).

    hull = HullTarget.of_points(V)                          # the convex hull of the part (needs manifold3d)
    blank = ConvexPolyhedron.box(*lo, *hi)                  # the block the part is cut from
    plan = plan_cuts(blank, hull, feed_mm_per_min=50.0)     # the feed is the caller's; None gives no times
    for s in plan.steps: s.point, s.normal, s.removed_volume, s.section_diameter, s.time_min

Each step, after Frahan:
1. the vertex of the current polyhedron Q farthest outside the target is found;
2. Q is cut by a plane that touches the target and separates that vertex: for a sphere the tangent plane on the line
   from the centre through the vertex (Frahan); for a convex hull (the extension here) the hull facet plane that the
   vertex violates most, so the hull stays whole on the kept side;
3. the removed volume, the section of Q in the plane (its diameter, Frahan's saw path length, and its area) and a
   time = section diameter / feed are recorded;
4. stop when no vertex lies outside the target, when a cut removes nothing, when Q minus the target holds less than
   `convergence_fraction` of the blank (Frahan 1e-3), or after `max_cuts` (Frahan 100).

Units are the caller's (mm in lithocam; Frahan works in metres). The feed has no default: Frahan's 50 mm/min default
is a placeholder, not a sourced cutting rate. Q only shrinks (each step is a half-space clip,
lithocam/stoneplan/polyhedron.py), and with a hull target it never cuts into the part's convex hull.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .polyhedron import ConvexPolyhedron

GEOMETRIC_EPS = 1e-12
CONVERGENCE_FRACTION = 1e-3        # Frahan BlockCutOptTolerances.AmrrConvergenceFraction
MAX_CUTS = 100                     # Frahan AmrrPlannerOptions.MaxCuts


class SphereTarget:
    """Frahan's v1 target: a sphere (centre, radius)."""

    def __init__(self, center, radius: float):
        if not radius > 0:
            raise ValueError("radius must be > 0")
        self.c = np.asarray(center, float)
        self.r = float(radius)

    @property
    def volume(self) -> float:
        return 4.0 / 3.0 * math.pi * self.r ** 3

    def outside(self, P) -> np.ndarray:
        return np.linalg.norm(np.asarray(P, float) - self.c, axis=-1) - self.r

    def plane_for(self, p) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        d = np.asarray(p, float) - self.c
        L = float(np.linalg.norm(d))
        if L < GEOMETRIC_EPS:
            return None
        n = d / L
        return self.c + n * self.r, n


class HullTarget:
    """A convex target given by its facet planes n . x <= b (outward unit normals), e.g. a part's convex hull."""

    def __init__(self, normals, offsets, volume: float, V=None, F=None):
        self.N = np.asarray(normals, float)
        self.b = np.asarray(offsets, float)
        self._volume = float(volume)
        self.V, self.F = V, F

    @staticmethod
    def of_points(P, merge_tol: float = 1e-9) -> "HullTarget":
        """Convex hull of points by manifold3d (Apache-2.0); coplanar hull triangles share one plane (normals and
        offsets equal within merge_tol, relative to the hull size)."""
        import manifold3d as mf  # noqa: PLC0415
        P = np.ascontiguousarray(np.asarray(P, float))
        h = mf.Manifold.hull_points(P)
        me = h.to_mesh()
        V = np.array(me.vert_properties, dtype=float)[:, :3]
        F = np.array(me.tri_verts, dtype=np.int64)
        # the hull's vertices are input points stored in float32: take the input points themselves (double)
        idx = np.empty(len(V), np.int64)
        for s in range(0, len(V), 256):
            d = ((V[s:s + 256, None, :] - P[None, :, :]) ** 2).sum(-1)
            idx[s:s + 256] = np.argmin(d, axis=1)
        V = P[idx]
        A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        n = np.cross(B - A, C - A)
        L = np.linalg.norm(n, axis=1)
        keep = L > GEOMETRIC_EPS * max(float(np.ptp(V)), 1.0) ** 2
        n = n[keep] / L[keep][:, None]
        cen = V.mean(0)
        b = np.einsum("ij,ij->i", n, A[keep])
        flip = (n @ cen) - b > 0                       # outward: the centre is on the inside
        n[flip], b[flip] = -n[flip], -b[flip]
        size = float(np.linalg.norm(np.ptp(V, axis=0)))
        key = np.round(np.c_[n / merge_tol ** 0.5, b / (size * merge_tol ** 0.5)]).astype(np.int64)
        _, first = np.unique(key, axis=0, return_index=True)
        first = np.sort(first)
        vol = abs(float(np.einsum("ij,ij->i", A, np.cross(B, C)).sum()) / 6.0)
        N = n[first]
        b = (P @ N.T).max(0)          # exact support of the input points (the hull's vertices are float32)
        return HullTarget(N, b, vol, V, F)

    @property
    def volume(self) -> float:
        return self._volume

    def outside(self, P) -> np.ndarray:
        """Largest violation of the facet planes (0 or less: inside). A lower bound of the distance to the hull."""
        P = np.atleast_2d(np.asarray(P, float))
        return (P @ self.N.T - self.b).max(1)

    def plane_for(self, p) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        v = self.N @ np.asarray(p, float) - self.b
        size = max(float(np.abs(self.b).max()), 1e-300)
        k = int(np.argmax(np.round(v / size, 9)))      # ties (symmetric parts) fall the same way at any scale
        if v[k] <= 0:
            return None
        n = self.N[k]
        return n * self.b[k], n


@dataclass
class AmrrStep:
    index: int
    point: np.ndarray                    # a point on the cut plane
    normal: np.ndarray                   # unit; the side it points to is removed
    removed_volume: float
    section_diameter: float              # largest distance across the section of Q (Frahan's saw path length)
    section_area: float
    time_min: Optional[float]            # section_diameter / feed; None without a feed
    volume_after: float

    @property
    def rate(self) -> Optional[float]:
        """Removal rate of this cut (volume per minute)."""
        return self.removed_volume / self.time_min if self.time_min else None


@dataclass
class AmrrPlan:
    steps: List[AmrrStep]
    final: ConvexPolyhedron
    blank_volume: float
    target_volume: float
    removed_total: float
    time_total: Optional[float]
    stop: str
    volumes: List[float] = field(default_factory=list)   # Q's volume before the first and after each cut

    @property
    def removal_percent(self) -> float:
        return 100.0 * self.removed_total / self.blank_volume if self.blank_volume > 0 else 0.0

    @property
    def amrr(self) -> Optional[float]:
        """Average material removal rate: removed volume / total cutting time."""
        return self.removed_total / self.time_total if self.time_total else None

    @property
    def excess_fraction(self) -> float:
        """(final volume - target volume) / blank volume."""
        return (self.final.volume() - self.target_volume) / self.blank_volume if self.blank_volume > 0 else 0.0


def section(poly: ConvexPolyhedron, point, normal) -> np.ndarray:
    """Vertices of the section of a convex polyhedron by a plane, ordered around their centroid ((0, 3) if none)."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    V = poly.verts
    d = (V - np.asarray(point, float)) @ n
    pts = []
    seen = set()
    for f in poly.faces:
        m = len(f)
        for k in range(m):
            a, b = f[k], f[(k + 1) % m]
            key = (min(a, b), max(a, b))
            if key in seen:
                continue
            seen.add(key)
            if (d[a] > 0) != (d[b] > 0):
                t = d[a] / (d[a] - d[b])
                pts.append(V[a] + t * (V[b] - V[a]))
            elif d[a] == 0:
                pts.append(V[a])
    if len(pts) < 2:
        return np.zeros((0, 3))
    P = np.unique(np.round(np.asarray(pts), 12), axis=0)
    c = P.mean(0)
    e = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e /= np.linalg.norm(e)
    g = np.cross(n, e)
    ang = np.arctan2((P - c) @ g, (P - c) @ e)
    return P[np.argsort(ang, kind="stable")]


def _diameter(P) -> float:
    if len(P) < 2:
        return 0.0
    D = P[:, None, :] - P[None, :, :]
    return float(np.sqrt((D * D).sum(-1)).max())


def _area(P, n) -> float:
    if len(P) < 3:
        return 0.0
    c = P.mean(0)
    s = np.zeros(3)
    for i in range(len(P)):
        s += np.cross(P[i] - c, P[(i + 1) % len(P)] - c)
    return 0.5 * abs(float(s @ n))


def plan_cuts(blank: ConvexPolyhedron, target, feed_mm_per_min: Optional[float] = None,
              convergence_fraction: float = CONVERGENCE_FRACTION, max_cuts: int = MAX_CUTS) -> AmrrPlan:
    """The ordered cut planes from the blank toward the target (SphereTarget or HullTarget). See the module text."""
    if feed_mm_per_min is not None and not feed_mm_per_min > 0:
        raise ValueError("feed must be > 0 when given")
    cur = blank
    v0 = cur.volume()
    scale = max(float(np.abs(cur.verts).max()), float(np.ptp(cur.verts)), 1e-300)
    tol = 1e-9 * scale
    steps: List[AmrrStep] = []
    vols = [v0]
    removed_total = 0.0
    time_total = 0.0 if feed_mm_per_min else None
    stop = "max_cuts"
    for it in range(max_cuts):
        out = target.outside(cur.verts)
        k = int(np.argmax(np.round(out / scale, 9)))   # ties (symmetric parts) fall the same way at any scale
        if out[k] <= tol:
            stop = "no vertex outside the target"
            break
        pl = target.plane_for(cur.verts[k])
        if pl is None:
            stop = "degenerate cut direction"
            break
        p, n = pl
        before = cur.volume()
        clipped = cur.clip(p, n)
        after = clipped.volume()
        removed = before - after
        if removed <= GEOMETRIC_EPS * scale ** 3:
            stop = "a cut removed nothing"
            break
        S = section(cur, p, n)
        dia = _diameter(S)
        if dia <= GEOMETRIC_EPS * scale:          # Frahan's fallback: the diameter of Q projected on the plane
            e = np.cross(n, [1.0, 0, 0] if abs(n[2]) < 0.9 else [0, 1.0, 0])
            e /= np.linalg.norm(e)
            f = np.cross(n, e)
            R = cur.verts - p
            dia = math.hypot(float(np.ptp(R @ e)), float(np.ptp(R @ f)))
        t = dia / feed_mm_per_min if feed_mm_per_min else None
        steps.append(AmrrStep(it, np.asarray(p, float), np.asarray(n, float), removed, dia, _area(S, n), t, after))
        removed_total += removed
        if t is not None:
            time_total += t
        cur = clipped
        vols.append(after)
        if after - target.volume < v0 * convergence_fraction:
            stop = "converged: Q exceeds the target by less than {:g} of the blank".format(convergence_fraction)
            break
    return AmrrPlan(steps, cur, v0, float(target.volume), removed_total, time_total, stop, vols)
