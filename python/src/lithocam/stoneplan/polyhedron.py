# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
# Source: Frahan.StonePack.Core/Masonry/Quarry/BlockCutOpt/{ConvexPolyhedron,OrientedBlock}.cs.
"""Convex polyhedron with a half-space clip: the in-block cut model of BlockCutOpt (Shao et al. 2022,
doi:10.3390/pr10040695) and the H-representation used by cut-code (Zhang et al. 2024,
doi:10.1016/j.advengsoft.2024.103762).

Clip contract (Lean: lean/Lithocam/Clip.lean): a clip keeps P intersected with a half-space, so
  clip_subset        the kept vertices lie in P and on the kept side of the plane;
  clip_measure_le    the kept volume never exceeds P's;
  clip_idempotent    clipping twice by the same plane equals clipping once.
Idempotence holds in the floating-point kernel through the no-op guard: a plane that removes nothing beyond 1e-9 of
the coordinate scale (in particular a plane on an existing cap face) returns P unchanged. Frahan's harness found the
pre-guard kernel inflated the volume on about 2.8 % of repeated cuts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

GEOMETRIC_EPS = 1e-12


@dataclass(frozen=True)
class OrientedBlock:
    """Oriented box: centre, orthonormal axes u, v, w and half extents."""
    center: Tuple[float, float, float]
    u: Tuple[float, float, float]
    v: Tuple[float, float, float]
    w: Tuple[float, float, float]
    half: Tuple[float, float, float]

    @staticmethod
    def yawed(cx, cy, cz, psi, hx, hy, hz) -> "OrientedBlock":
        """Box turned by psi about +z (the BlockCutOpt grid orientation)."""
        c, s = math.cos(psi), math.sin(psi)
        return OrientedBlock((cx, cy, cz), (c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0), (hx, hy, hz))

    @property
    def volume(self) -> float:
        return 8.0 * self.half[0] * self.half[1] * self.half[2]

    def local(self, p) -> np.ndarray:
        d = np.asarray(p, dtype=float) - np.asarray(self.center)
        return np.array([d @ np.asarray(self.u), d @ np.asarray(self.v), d @ np.asarray(self.w)])


class ConvexPolyhedron:
    """Vertices (V x 3) + faces (vertex index lists, counter-clockwise seen from outside)."""

    def __init__(self, verts, faces):
        self.verts = np.asarray(verts, dtype=float).reshape(-1, 3)
        self.faces: List[List[int]] = [list(map(int, f)) for f in faces]

    # ---------------------------------------------------------------- construction
    @staticmethod
    def from_oriented_block(b: OrientedBlock) -> "ConvexPolyhedron":
        c, u, v, w = (np.asarray(x, dtype=float) for x in (b.center, b.u, b.v, b.w))
        hx, hy, hz = b.half
        verts = []
        for k in range(8):
            sx = (1 if k & 1 else -1) * hx
            sy = (1 if k & 2 else -1) * hy
            sz = (1 if k & 4 else -1) * hz
            verts.append(c + sx * u + sy * v + sz * w)
        faces = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]]
        return ConvexPolyhedron(verts, faces)

    @staticmethod
    def box(xmin, ymin, zmin, xmax, ymax, zmax) -> "ConvexPolyhedron":
        return ConvexPolyhedron.from_oriented_block(OrientedBlock(
            ((xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2), (1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0),
            ((xmax - xmin) / 2, (ymax - ymin) / 2, (zmax - zmin) / 2)))

    # ---------------------------------------------------------------- measures
    def volume(self) -> float:
        """Volume by the tetrahedron fan from the origin (faces counter-clockwise outward)."""
        s = 0.0
        V = self.verts
        for f in self.faces:
            a = V[f[0]]
            for i in range(1, len(f) - 1):
                s += float(a @ np.cross(V[f[i]], V[f[i + 1]])) / 6.0
        return abs(s)

    # ---------------------------------------------------------------- clip
    def clip(self, point, normal) -> "ConvexPolyhedron":
        """Keep {x : (x - point) . normal <= 0}, the side opposite the normal (port of ClipByHalfSpace)."""
        n = np.asarray(normal, dtype=float)
        n2 = float(n @ n)
        if n2 < GEOMETRIC_EPS:
            raise ValueError("plane normal must be non-zero")
        n = n / math.sqrt(n2)
        p = np.asarray(point, dtype=float)
        V = self.verts
        d = (V - p) @ n
        scale = max(1.0, float(np.abs(V).max())) if len(V) else 1.0
        if not np.any(d > 1e-9 * scale):                       # no-op guard: clip_idempotent
            return ConvexPolyhedron(V.copy(), [list(f) for f in self.faces])
        new_verts: List[np.ndarray] = []
        old_to_new = -np.ones(len(V), dtype=int)
        for i in range(len(V)):
            if d[i] <= 0.0:
                old_to_new[i] = len(new_verts)
                new_verts.append(V[i])
        edge = {}
        cap = []

        def cut(ia, ib):
            key = (min(ia, ib), max(ia, ib))
            if key in edge:
                return edge[key]
            t = d[ia] / (d[ia] - d[ib])
            new_verts.append(V[ia] + t * (V[ib] - V[ia]))
            edge[key] = len(new_verts) - 1
            cap.append(edge[key])
            return edge[key]

        faces = []
        for f in self.faces:
            kept = []
            m = len(f)
            for k in range(m):
                a, b = f[k], f[(k + 1) % m]
                ina, inb = d[a] <= 0.0, d[b] <= 0.0
                if ina:
                    kept.append(int(old_to_new[a]))
                if ina != inb:
                    kept.append(cut(a, b))
            if len(kept) >= 3:
                faces.append(kept)
        if len(cap) >= 3:
            NV = np.asarray(new_verts)
            C = NV[cap].mean(0)
            e = np.array([-n[1], n[0], 0.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            el = float(np.linalg.norm(e))
            if el >= GEOMETRIC_EPS:
                e /= el
                g = np.cross(n, e)
                R = NV[cap] - C
                ang = np.arctan2(R @ g, R @ e)
                faces.append([cap[i] for i in np.argsort(ang, kind="stable")])
        return ConvexPolyhedron(np.asarray(new_verts).reshape(-1, 3), faces)

    def clip_both(self, point, normal) -> Tuple["ConvexPolyhedron", "ConvexPolyhedron"]:
        """(kept, discarded): kept = side opposite the normal, discarded = the normal's side."""
        n = np.asarray(normal, dtype=float)
        return self.clip(point, n), self.clip(point, -n)

    # ---------------------------------------------------------------- H-representation
    def inequalities(self) -> List[Tuple[float, float, float, float]]:
        """Each face as (b, nx, ny, nz) with n . x <= b, n the outward unit normal."""
        rows = []
        V = self.verts
        for f in self.faces:
            if len(f) < 3:
                continue
            a, b, c = V[f[0]], V[f[1]], V[f[2]]
            n = np.cross(b - a, c - a)
            L = float(np.linalg.norm(n))
            if L < GEOMETRIC_EPS:
                continue
            n /= L
            rows.append((float(n @ a), float(n[0]), float(n[1]), float(n[2])))
        return rows

    @staticmethod
    def from_inequalities(rows: Sequence[Tuple[float, float, float, float]], tol: float = 1e-6
                          ) -> Optional["ConvexPolyhedron"]:
        """Vertex enumeration over every plane triple (cut-code Con3_updateByC); None when empty or degenerate."""
        n = len(rows)
        if n < 4:
            return None
        R = np.asarray(rows, dtype=float)
        N, B = R[:, 1:], R[:, 0]
        verts: List[np.ndarray] = []
        fv: List[List[int]] = [[] for _ in range(n)]
        for i in range(n - 2):
            for j in range(i + 1, n - 1):
                for k in range(j + 1, n):
                    M = N[[i, j, k]]
                    det = float(np.linalg.det(M))
                    if det * det < tol * tol:
                        continue
                    x = np.linalg.solve(M, B[[i, j, k]])
                    if np.any(N @ x - B > tol):
                        continue
                    hit = next((q for q, v in enumerate(verts) if np.all(np.abs(v - x) < tol)), -1)
                    if hit < 0:
                        hit = len(verts)
                        verts.append(x)
                    for f in (i, j, k):
                        if hit not in fv[f]:
                            fv[f].append(hit)
        if len(verts) < 4:
            return None
        V = np.asarray(verts)
        faces = []
        for f in range(n):
            if len(fv[f]) < 3:
                continue
            nf = N[f]
            C = V[fv[f]].mean(0)
            e = np.array([-nf[1], nf[0], 0.0]) if abs(nf[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            el = float(np.linalg.norm(e))
            if el < GEOMETRIC_EPS:
                continue
            e /= el
            g = np.cross(nf, e)
            Rr = V[fv[f]] - C
            faces.append([fv[f][i] for i in np.argsort(np.arctan2(Rr @ g, Rr @ e), kind="stable")])
        if len(faces) < 4:
            return None
        return ConvexPolyhedron(V, faces)

    def contains(self, p, tol: float = 0.0) -> bool:
        p = np.asarray(p, dtype=float)
        return all(r[1] * p[0] + r[2] * p[1] + r[3] * p[2] - r[0] <= tol for r in self.inequalities())

    def signed_gap(self, p) -> float:
        """> 0 outside (largest violation), 0 on the boundary, < 0 inside (minus the smallest clearance)."""
        p = np.asarray(p, dtype=float)
        return max(r[1] * p[0] + r[2] * p[1] + r[3] * p[2] - r[0] for r in self.inequalities())

    def triangles(self) -> np.ndarray:
        """Fan triangulation, T x 3 x 3."""
        out = []
        for f in self.faces:
            for i in range(1, len(f) - 1):
                out.append(self.verts[[f[0], f[i], f[i + 1]]])
        return np.asarray(out).reshape(-1, 3, 3)
