# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
# Ported part: the wire-saw metrics of Frahan.StonePack.Core/Fabrication/WireSawFeasibility.cs 67-216 (twist between
# consecutive rulings, developable flag |K| L^2 <= 1e-2, kerf offset (D + delta) / 2). Ruling detection on a mesh is
# new (not in Frahan).
"""Ruled and developable patches on a triangle mesh, for the diamond wire saw (numpy only).

    seg = meshsegment.segment(V, F)
    rp = ruled_patch(seg.V, seg.F, seg.group(gid).faces, bound_mm=0.5, wire_diameter_mm=7.0)
    rp.ruled, rp.coverage, rp.max_deviation_mm, rp.developable, rp.twist_deg
    doc = wire_ruled_json(seg.V, seg.F, [rp], path="part_ruled.json")    # Station.ruled_path for `wire_ruled`

A tensioned wire is straight, so a wire can cut a face only along straight lines that lie on it (rulings). For a
mesh face group this module looks for them:

1. Candidate directions per seed face come from a per-face shape operator S (least squares of the normal change
   against the centroid offset over the faces around it). A direction v with v^T S v = 0 has zero normal curvature
   (an asymptotic direction): both directions where the Gaussian curvature is negative, the direction of the zero
   principal curvature on a developable surface, the patch's two main axes on a plane, else the principal direction
   of the smallest |curvature|. A curvature counts as zero when |k| L^2 / 8 <= bound (the sag of a chord of the
   patch length L). Each candidate is then refined: a golden-section search of its angle about the seed normal
   (within +-refine_deg) that minimises the largest distance of the line from the group, then three least-squares
   refits of the line to the nearest group points along it (this corrects a facet plane tilted from the true
   tangent plane on a coarse mesh, and a seed off the true surface).
2. Each candidate is verified as a straight line near the seed's centroid, sampled every half edge both ways: a
   sample whose nearest point on the group is inside the group must lie within `bound_mm` of it; the line must leave
   the group across its border on both sides. A line that deviates by more than the bound before it reaches the border
   is not a ruling, however short. Ruling ends are refined by bisection.
3. Valid rulings are grouped into at most two families by their direction in the group's main plane. A face is
   covered by a family when one of its rulings passes through it; faces not yet covered get their own seeds in
   further rounds, so a face is uncovered only when its own seed found no ruling (or the seed budget ran out:
   `untested`). The group is ruled when the best family covers every face.

Wire metrics (port of Frahan WireSawFeasibility): the largest twist between consecutive rulings (12 rulings evenly
along the sweep, as Frahan samples 12), the developable flag max |K| L^2 <= 1e-2 (Frahan's bound, here on the 95th
percentile of the angle-defect curvature of the group's interior vertices, because the maximum of a discrete
curvature is noise), the turn of the surface normal along the rulings (zero on a developable surface, where the
tangent plane is constant along each ruling), and the kerf offset (D + delta) / 2 with delta the caller's vibration and
positioning allowance. Frahan cites do Carmo (Differential Geometry of Curves and Surfaces), Steuben, Michopoulos et
al., and "Robotic diamond-wire cutting of natural stone" (J. Computational Design and Engineering, 2024) for these
(citation text as in the Frahan file; not re-checked here).

The deviation bound is the caller's, in mm. With `wire_diameter_mm` the report compares it with the kerf offset; a
bound above the offset means a ruling may sit off the surface by more than the wire's half width.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .meshsegment import Mesh, prepare

_FRAHAN_DEVELOPABLE = 1e-2         # Frahan WireSawFeasibility: max |K| x charLen^2 <= 1e-2


# ---------------------------------------------------------------- Frahan wire metrics (port)

def kerf_offset(wire_diameter: float, deviation: float = 0.0) -> float:
    """Kerf offset Delta = (D + delta) / 2 (Frahan WireSawFeasibility): D the wire diameter, delta the vibration and
    positioning allowance the caller states (no default value is assumed)."""
    return 0.5 * (max(0.0, float(wire_diameter)) + max(0.0, float(deviation)))


def axial_deg(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    c = abs(float(a @ b)) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-300)
    return math.degrees(math.acos(min(1.0, c)))


def max_twist_deg(directions: Sequence) -> float:
    """Largest axial angle between consecutive ruling directions (Frahan BuildRulings)."""
    d = [np.asarray(x, float) for x in directions]
    return max((axial_deg(d[i - 1], d[i]) for i in range(1, len(d))), default=0.0)


def developable_flag(k_max: float, length: float, bound: float = _FRAHAN_DEVELOPABLE) -> Tuple[float, bool]:
    """(|K| L^2, flag) with Frahan's dimensionless bound."""
    s = abs(float(k_max)) * float(length) ** 2
    return s, s <= bound


# ---------------------------------------------------------------- geometry kernels

def closest_on_triangles(P, A, B, C):
    """Closest points of P (n, 3) on triangles (A, B, C) (n, 3 each), and the region: 0 face, 1-3 vertex A, B, C,
    4 edge AB, 5 edge BC, 6 edge CA (Ericson, Real-Time Collision Detection, 5.1.5)."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = P - B
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = P - C
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    with np.errstate(divide="ignore", invalid="ignore"):
        v_ab = np.where(d1 - d3 != 0, d1 / (d1 - d3), 0.0)
        w_ac = np.where(d2 - d6 != 0, d2 / (d2 - d6), 0.0)
        den_bc = (d4 - d3) + (d5 - d6)
        w_bc = np.where(den_bc != 0, (d4 - d3) / den_bc, 0.0)
        den = va + vb + vc
        v_f = np.where(den != 0, vb / den, 0.0)
        w_f = np.where(den != 0, vc / den, 0.0)
    conds = [(d1 <= 0) & (d2 <= 0), (d3 >= 0) & (d4 <= d3), (vc <= 0) & (d1 >= 0) & (d3 <= 0),
             (d6 >= 0) & (d5 <= d6), (vb <= 0) & (d2 >= 0) & (d6 <= 0),
             (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)]
    region = np.select(conds, [1, 2, 4, 3, 6, 5], default=0)
    Q = np.select([region[:, None] == r for r in (1, 2, 4, 3, 6, 5)],
                  [A, B, A + v_ab[:, None] * ab, C, A + w_ac[:, None] * ac, B + w_bc[:, None] * (C - B)],
                  default=A + v_f[:, None] * ab + w_f[:, None] * ac)
    return Q, region


class _Grid:
    """Uniform grid over a set of triangles for nearest-triangle queries within the cell size h."""

    def __init__(self, V, F, tris, h):
        self.V, self.F, self.tris = V, F, np.asarray(tris, np.int64)
        self.h = float(h)
        T = V[F[self.tris]]
        self.lo = T.reshape(-1, 3).min(0) - h
        lo_c = np.floor((T.min(1) - self.lo) / h).astype(np.int64)
        hi_c = np.floor((T.max(1) - self.lo) / h).astype(np.int64)
        cells: Dict[Tuple[int, int, int], List[int]] = {}
        for i, (a, b) in enumerate(zip(lo_c.tolist(), hi_c.tolist())):
            for x in range(a[0], b[0] + 1):
                for y in range(a[1], b[1] + 1):
                    for z in range(a[2], b[2] + 1):
                        cells.setdefault((x, y, z), []).append(i)
        self.cells = cells
        self.cache: Dict[Tuple[int, int, int], np.ndarray] = {}

    def _near(self, key) -> np.ndarray:
        c = self.cache.get(key)
        if c is None:
            x, y, z = key
            s = set()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        s.update(self.cells.get((x + dx, y + dy, z + dz), ()))
            c = np.array(sorted(s), np.int64)
            self.cache[key] = c
        return c

    def query(self, P):
        """(distance, closest point, local triangle index, region) per point; distance inf when no triangle lies
        within the 3 x 3 x 3 cells around the point."""
        P = np.asarray(P, float)
        n = len(P)
        dist = np.full(n, np.inf)
        Q = np.zeros((n, 3))
        tri = -np.ones(n, np.int64)
        reg = -np.ones(n, np.int64)
        K = np.floor((P - self.lo) / self.h).astype(np.int64)
        keys, inv = np.unique(K, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        cl = [self._near(k) for k in map(tuple, keys.tolist())]
        M = max((len(c) for c in cl), default=0)
        if M == 0:
            return dist, Q, tri, reg
        pad = -np.ones((len(keys), M), np.int64)
        for j, c in enumerate(cl):
            pad[j, :len(c)] = c
        if not hasattr(self, "_A"):
            Fv = self.F[self.tris]
            self._A, self._B, self._C = self.V[Fv[:, 0]], self.V[Fv[:, 1]], self.V[Fv[:, 2]]
            self._Ct = (self._A + self._B + self._C) / 3.0
            self._Rt = np.max(np.linalg.norm(np.stack([self._A, self._B, self._C], 1) - self._Ct[:, None, :],
                                             axis=2), axis=1)
        rows = max(1, 400000 // M)
        kk = min(4, M)
        for s in range(0, n, rows):
            e = min(n, s + rows)
            nr = e - s
            Pc = P[s:e]
            cand = pad[inv[s:e]]
            ok = cand >= 0
            ci = np.maximum(cand, 0)
            # exact on the kk candidates with the smallest bounding-sphere lower bound, then on any other whose
            # lower bound is below the best distance found (so the result stays exact)
            lb = np.where(ok, np.maximum(np.linalg.norm(Pc[:, None, :] - self._Ct[ci], axis=2) - self._Rt[ci], 0.0),
                          np.inf)
            part = np.argpartition(lb, kk - 1, axis=1)[:, :kk] if kk < M else np.tile(np.arange(M), (nr, 1))
            pc = np.take_along_axis(cand, part, axis=1)
            pok = pc >= 0
            pi = np.maximum(pc, 0).reshape(-1)
            pp = np.repeat(Pc, kk, axis=0)
            q, r = closest_on_triangles(pp, self._A[pi], self._B[pi], self._C[pi])
            d = np.where(pok.reshape(-1), np.linalg.norm(pp - q, axis=1), np.inf).reshape(nr, kk)
            k = np.argmin(d, axis=1)
            sel = np.arange(nr) * kk + k
            bd = d[np.arange(nr), k]
            bq, br, bt = q[sel], r[sel], pc[np.arange(nr), k]
            more = lb < bd[:, None]
            more[np.arange(nr)[:, None], part] = False
            ri, cj = np.nonzero(more)
            if len(ri):
                t2 = cand[ri, cj]
                q2, r2 = closest_on_triangles(Pc[ri], self._A[t2], self._B[t2], self._C[t2])
                d2 = np.linalg.norm(Pc[ri] - q2, axis=1)
                o = np.lexsort((d2, ri))
                first = o[np.r_[True, ri[o][1:] != ri[o][:-1]]]
                upd = d2[first] < bd[ri[first]]
                w = first[upd]
                bd[ri[w]], bq[ri[w]], br[ri[w]], bt[ri[w]] = d2[w], q2[w], r2[w], t2[w]
            has = np.isfinite(bd)
            dist[s:e] = bd
            Q[s:e] = bq
            tri[s:e] = np.where(has, bt, -1)
            reg[s:e] = np.where(has, br, -1)
        return dist, Q, tri, reg


# ---------------------------------------------------------------- results

@dataclass
class MeshRuling:
    p0: np.ndarray
    p1: np.ndarray
    length: float
    normal: np.ndarray                 # mean outward normal of the faces the ruling runs over
    deviation_mm: float                # largest distance of the ruling's samples from the group
    normal_turn_deg: float             # largest angle between the normals along the ruling
    family: int
    seed_face: int


@dataclass
class RuledPatch:
    faces: np.ndarray                  # the group's triangle ids in the mesh
    ruled: bool                        # the best family covers every face within the bound
    reason: str
    bound_mm: float
    coverage: float                    # area share of the faces the best family covers
    face_covered: np.ndarray           # (len(faces),) bool, best family
    untested: int                      # faces left without a seed of their own when the budget ran out
    max_deviation_mm: float            # over the best family's rulings
    family: int                        # best family index, -1 when none
    families: List[Dict[str, object]]  # per family: direction (main plane), rulings, coverage
    rulings: List[MeshRuling]          # the best family's rulings
    twist_deg: float                   # largest twist between consecutive rulings (12 along the sweep)
    twist_total_deg: float             # between the two rulings at the ends of the sweep
    normal_turn_deg: float             # largest normal turn along a ruling (0 when developable)
    gaussian_scaled: float             # P95 |K| L^2 (angle defect)
    developable: bool
    length_mm: float                   # the group's bounding-box diagonal
    kerf_offset_mm: Optional[float] = None
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        s = "{}: coverage {:.3f}, max deviation {:.4g} mm (bound {:.4g} mm), {} rulings, twist {:.2f} deg, {}".format(
            "ruled" if self.ruled else "not ruled", self.coverage, self.max_deviation_mm, self.bound_mm,
            len(self.rulings), self.twist_deg, "developable" if self.developable else "not developable")
        return s + ("; " + "; ".join(self.notes) if self.notes else "")


# ---------------------------------------------------------------- curvature

def _face_rings(m: Mesh, faces: np.ndarray, max_nb: int = 24) -> np.ndarray:
    """(n, max_nb) faces of the group that share a vertex with each face (-1 pads)."""
    F = m.F[faces]
    nv = len(m.V)
    vf_v = F.reshape(-1)
    vf_f = np.repeat(np.arange(len(faces)), 3)
    o = np.argsort(vf_v, kind="stable")
    vf_v, vf_f = vf_v[o], vf_f[o]
    ptr = np.r_[0, np.cumsum(np.bincount(vf_v, minlength=nv))]
    out = -np.ones((len(faces), max_nb), np.int64)
    for i in range(len(faces)):
        s = set()
        for v in F[i]:
            s.update(vf_f[ptr[v]:ptr[v + 1]].tolist())
        s.discard(i)
        nb = sorted(s)[:max_nb]
        out[i, :len(nb)] = nb
    return out


def _shape_operators(m: Mesh, faces: np.ndarray):
    """Per face (k1, k2, d1, d2, n): principal curvatures k1 <= k2 with directions (d2 = n x d1), from the least-
    squares symmetric S with (dn . e) = S (dc . e) over the vertex ring."""
    FN, FC = m.FN[faces], m.FC[faces]
    ring = _face_rings(m, faces)
    a = np.where(np.abs(FN[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    e1 = np.cross(FN, a)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(FN, e1)
    ok = ring >= 0
    R = np.maximum(ring, 0)
    dc = FC[R] - FC[:, None, :]
    dn = FN[R] - FN[:, None, :]
    u1, u2 = np.einsum("nkj,nj->nk", dc, e1), np.einsum("nkj,nj->nk", dc, e2)
    w1, w2 = np.einsum("nkj,nj->nk", dn, e1), np.einsum("nkj,nj->nk", dn, e2)
    u1, u2, w1, w2 = (x * ok for x in (u1, u2, w1, w2))
    # rows [u1 u2 0] -> w1, [0 u1 u2] -> w2 for unknowns (a, b, c) of S = [[a, b], [b, c]]
    M = np.zeros((len(faces), 3, 3))
    r = np.zeros((len(faces), 3))
    M[:, 0, 0] = (u1 * u1).sum(1)
    M[:, 0, 1] = (u1 * u2).sum(1)
    M[:, 1, 1] = (u2 * u2).sum(1) + (u1 * u1).sum(1)
    M[:, 1, 2] = (u1 * u2).sum(1)
    M[:, 2, 2] = (u2 * u2).sum(1)
    M[:, 1, 0], M[:, 2, 1] = M[:, 0, 1], M[:, 1, 2]
    r[:, 0] = (u1 * w1).sum(1)
    r[:, 1] = (u2 * w1).sum(1) + (u1 * w2).sum(1)
    r[:, 2] = (u2 * w2).sum(1)
    reg = 1e-12 * np.maximum(np.trace(M, axis1=1, axis2=2), 1e-300)
    sol = np.linalg.solve(M + reg[:, None, None] * np.eye(3), r[..., None])[..., 0]
    S = np.stack([np.stack([sol[:, 0], sol[:, 1]], -1), np.stack([sol[:, 1], sol[:, 2]], -1)], -2)
    k, vec = np.linalg.eigh(S)
    d1 = vec[:, 0, 0:1] * e1 + vec[:, 1, 0:1] * e2
    d1 /= np.linalg.norm(d1, axis=1, keepdims=True)
    d2 = np.cross(FN, d1)
    return k[:, 0], k[:, 1], d1, d2, FN


def angle_defect_curvature(m: Mesh, faces: np.ndarray) -> np.ndarray:
    """Gaussian curvature (angle defect / one third of the incident area) at the group's interior vertices."""
    F = m.F[faces]
    P = m.V[F]
    ang = np.zeros(F.shape)
    for i in range(3):
        a, b = P[:, (i + 1) % 3] - P[:, i], P[:, (i + 2) % 3] - P[:, i]
        c = np.einsum("ij,ij->i", a, b) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-300)
        ang[:, i] = np.arccos(np.clip(c, -1, 1))
    nv = len(m.V)
    s = np.bincount(F.reshape(-1), weights=ang.reshape(-1), minlength=nv)
    A = np.bincount(F.reshape(-1), weights=np.repeat(m.FA[faces], 3), minlength=nv) / 3.0
    border = np.zeros(nv, bool)
    he = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    key = np.minimum(he[:, 0], he[:, 1]) * nv + np.maximum(he[:, 0], he[:, 1])
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    once = cnt[inv] == 1
    border[he[once].reshape(-1)] = True
    inner = np.unique(F)
    inner = inner[~border[inner]]
    return (2 * math.pi - s[inner]) / np.maximum(A[inner], 1e-300)


# ---------------------------------------------------------------- ruling detection

def _candidates(k1, k2, d1, d2, n, axes, kz, min_pair_deg: float = 3.0):
    """Per seed: list of (direction, family hint). See the module text."""
    out = []
    for i in range(len(k1)):
        c = []
        z1, z2 = abs(k1[i]) <= kz, abs(k2[i]) <= kz
        if z1 and z2:
            for ax in axes:
                t = ax - (ax @ n[i]) * n[i]
                if np.linalg.norm(t) > 1e-9:
                    c.append(t / np.linalg.norm(t))
        else:
            th = math.atan(math.sqrt(-k1[i] / k2[i])) if k1[i] < 0 < k2[i] else 0.0
            # a pair closer than min_pair_deg to the principal direction is a near-developable surface read as a
            # slight saddle: its one ruling direction is the principal one, which the refinement then finds
            if k1[i] < 0 < k2[i] and not (z1 or z2) and math.degrees(th) >= min_pair_deg:
                c += [math.cos(th) * d1[i] + math.sin(th) * d2[i], math.cos(th) * d1[i] - math.sin(th) * d2[i]]
            else:
                c.append(d1[i] if abs(k1[i]) <= abs(k2[i]) else d2[i])
        out.append(c)
    return out


def _rotate(d, n, deg):
    t = math.radians(deg)
    return math.cos(t) * d + math.sin(t) * np.cross(n, d)


class _Tracer:
    def __init__(self, m: Mesh, faces: np.ndarray, bound: float, step: float, L: float):
        self.m, self.faces, self.bound, self.step, self.L = m, faces, bound, step, L
        h = bound + 1.05 * step               # the sample after the last good one is always within reach
        self.grid = _Grid(m.V, m.F, faces, h)
        F = m.F[faces]
        nv = len(m.V)
        he = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
        key = np.minimum(he[:, 0], he[:, 1]) * nv + np.maximum(he[:, 0], he[:, 1])
        u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        self.border_edge = set(u[cnt == 1].tolist())
        bv = np.zeros(nv, bool)
        bv[he[cnt[inv] == 1].reshape(-1)] = True
        self.border_vertex = bv
        self.nv = nv
        self.tiny = 1e-7 * L

    def status(self, P, D=None):
        """(inside, distance, local tri, nearest point) per point. Outside: the nearest point lies on the group's
        border with a sideways offset, or (with D, the line direction at each point, pointing away from the seed) on
        an interior vertex or edge with the offset along the line (the point lies beyond the surface, not above it)."""
        d, Q, t, reg = self.grid.query(P)
        found = t >= 0
        F = self.m.F[self.faces[np.maximum(t, 0)]]
        n = self.m.FN[self.faces[np.maximum(t, 0)]]
        off = P - Q
        side = np.linalg.norm(off - np.einsum("ij,ij->i", off, n)[:, None] * n, axis=1)
        outside = np.zeros(len(P), bool)
        vreg = (reg >= 1) & (reg <= 3)
        vid = F[np.arange(len(P)), np.clip(reg - 1, 0, 2)]
        outside |= vreg & self.border_vertex[vid]
        ereg = reg >= 4
        ea = F[np.arange(len(P)), np.clip(reg - 4, 0, 2)]
        eb = F[np.arange(len(P)), (np.clip(reg - 4, 0, 2) + 1) % 3]
        ek = np.minimum(ea, eb) * self.nv + np.maximum(ea, eb)
        on_border = np.array([k in self.border_edge for k in ek.tolist()]) if len(ek) else np.zeros(0, bool)
        outside |= ereg & on_border
        outside &= side > self.tiny
        if D is not None:
            # past an interior vertex or edge along the line itself (the distance grows linearly, not quadratically
            # as off a smooth surface): the line ran off a singular point, such as the apex of a cone, or over a
            # crease where the surface turns away; the ruling ends there. Only beyond the bound, so that a small
            # fold between facets does not end a ruling (the end may then lie up to about the bound past the apex)
            ol = np.linalg.norm(off, axis=1)
            outside |= (vreg | ereg) & (np.einsum("ij,ij->i", off, D) > 0.5 * ol) & (ol > self.bound)
        inside = found & ~outside
        return inside, np.where(found, d, np.inf), t, Q

    @staticmethod
    def _away(D, ts):
        """Per sample the line direction pointing away from the line's own point (t = 0: zero)."""
        return (np.sign(ts)[None, :, None] * D[:, None, :]).reshape(-1, 3)

    def _ts(self, stride: int = 1):
        """K and the sample parameters -K..K steps (0 = the line's own point) along a line."""
        st = self.step * stride
        K = int(math.ceil(self.L / st)) + 2
        return K, np.arange(-K, K + 1) * st

    def objective(self, O, D, stride: int = 1) -> np.ndarray:
        """Largest distance from the group over each line's samples (every `stride` steps), from the seed out to
        where the line first leaves the group's footprint on each side, less 0.1 bound x (run length / L) so that a
        longer line wins a tie (what a ruling direction minimises)."""
        nl = len(O)
        K, ts = self._ts(stride)
        P = (O[:, None, :] + ts[None, :, None] * D[:, None, :]).reshape(-1, 3)
        inside, dist, _, _ = self.status(P, self._away(D, ts))
        inside = inside.reshape(nl, -1)
        dist = dist.reshape(nl, -1)
        f = dist[:, K].copy()
        span = np.zeros(nl)
        for idx in (np.arange(K - 1, -1, -1), np.arange(K + 1, 2 * K + 1)):
            ins = inside[:, idx]
            first = np.where((~ins).any(1), np.argmax(~ins, axis=1), K)
            run = np.arange(K)[None, :] < first[:, None]
            f = np.maximum(f, np.where(run, dist[:, idx], 0.0).max(1))
            span += first
        # among lines of equal deviation the longer one wins (a short line across a corner fits in any direction)
        return f - 0.1 * self.bound * span * self.step * stride / self.L

    def refit(self, O, D, iters: int = 3):
        """Least-squares line through the nearest group points along each line (the contiguous run inside the
        footprint), repeated: corrects a direction tilted out of the true tangent plane (a facet's plane on a coarse
        mesh) and a seed point off the true surface. Returns (O, D) with O the point of the new line nearest the old
        one."""
        O, D = O.copy(), D.copy()
        nl = len(O)
        K, ts = self._ts()
        for _ in range(iters):
            P = (O[:, None, :] + ts[None, :, None] * D[:, None, :]).reshape(-1, 3)
            inside, _, _, Q = self.status(P, self._away(D, ts))
            inside = inside.reshape(nl, -1)
            Q = Q.reshape(nl, -1, 3)
            run = np.zeros((nl, 2 * K + 1), bool)
            run[:, K] = inside[:, K]
            for idx in (np.arange(K - 1, -1, -1), np.arange(K + 1, 2 * K + 1)):
                ins = inside[:, idx]
                first = np.where((~ins).any(1), np.argmax(~ins, axis=1), K)
                run[:, idx] = np.arange(K)[None, :] < first[:, None]
            w = run.astype(float)
            cnt = w.sum(1)
            ok = cnt >= 3
            c = (Q * w[..., None]).sum(1) / np.maximum(cnt, 1)[:, None]
            X = (Q - c[:, None, :]) * w[..., None]
            Cm = np.einsum("nki,nkj->nij", X, X)
            _, vec = np.linalg.eigh(Cm)
            nd = vec[:, :, -1]
            nd = np.where((np.einsum("ij,ij->i", nd, D) < 0)[:, None], -nd, nd)
            no = c + np.einsum("ij,ij->i", O - c, nd)[:, None] * nd
            D = np.where(ok[:, None], nd, D)
            O = np.where(ok[:, None], no, O)
        return O, D

    def refine(self, O, D, Nrm, half_deg: float = 6.0, iters: int = 8, stride: int = 2, coarse: int = 13) -> np.ndarray:
        """Golden-section search of the direction (turned about each seed normal within +-half_deg) that minimises
        objective(); all lines in lockstep. Returns the refined directions."""
        g = (math.sqrt(5) - 1) / 2

        def dirs(th):
            t = np.radians(th)[:, None]
            return np.cos(t) * D + np.sin(t) * np.cross(Nrm, D)

        # coarse scan first (the objective has false dips where a line leaves the group early), then golden-section
        # search in the bracket around the best scanned angle
        grid = np.linspace(-half_deg, half_deg, coarse)
        fs = np.stack([self.objective(O, dirs(np.full(len(O), t)), stride) for t in grid], 1)
        best = grid[np.argmin(fs, axis=1)]
        h = grid[1] - grid[0]
        a = best - h
        b = best + h

        c = b - g * (b - a)
        d = a + g * (b - a)
        fc, fd = self.objective(O, dirs(c), stride), self.objective(O, dirs(d), stride)
        for _ in range(iters):
            left = fc <= fd
            b = np.where(left, d, b)
            a = np.where(left, a, c)
            nc = np.where(left, b - g * (b - a), d)
            nd = np.where(left, c, a + g * (b - a))
            fnew = self.objective(O, dirs(np.where(left, nc, nd)), stride)
            fc, fd = np.where(left, fnew, fd), np.where(left, fc, fnew)
            c, d = nc, nd
        th = np.where(fc <= fd, c, d)
        f0 = self.objective(O, D, stride)
        th = np.where(f0 <= np.minimum(fc, fd), 0.0, th)       # keep the predicted direction when it is as good
        return dirs(th)

    def trace(self, O, D):
        """Verify lines O + t D (rows). Returns per line None or ((t_in, t_out) on the negative side, the same on the
        positive side, max deviation, touched local tris)."""
        nl = len(O)
        K, ts = self._ts()
        P = (O[:, None, :] + ts[None, :, None] * D[:, None, :]).reshape(-1, 3)
        inside, dist, tri, _ = self.status(P, self._away(D, ts))
        inside = inside.reshape(nl, -1)
        dist = dist.reshape(nl, -1)
        tri = tri.reshape(nl, -1)
        rows = np.arange(nl)
        valid = inside[:, K] & (dist[:, K] <= self.bound)          # the line's own point near the seed
        ends = []
        keep = np.zeros((nl, 2 * K + 1), bool)
        keep[:, K] = True
        for idx in (np.arange(K - 1, -1, -1), np.arange(K + 1, 2 * K + 1)):   # outwards from the seed, each side
            ins, dev = inside[:, idx], dist[:, idx] > self.bound
            bad = ~ins | dev
            first = np.argmax(bad, axis=1)
            has = bad.any(1)
            left_group = has & ~ins[rows, first]       # the first failing sample lies off the group: a border
            valid &= left_group                        # a deviation first, or no exit, is not a ruling
            last_t = np.where(first > 0, ts[idx[np.maximum(first - 1, 0)]], 0.0)
            ends.append((last_t, ts[idx[first]]))
            keep[:, idx] = np.arange(K)[None, :] < first[:, None]
        out = []
        for i in range(nl):
            if not valid[i]:
                out.append(None)
                continue
            seg = keep[i]
            out.append(((ends[0][0][i], ends[0][1][i]), (ends[1][0][i], ends[1][1][i]),
                        float(dist[i, seg].max()) if seg.any() else 0.0, tri[i, seg]))
        # refine the ends by bisection (both ends of every valid line at once)
        val = [i for i, r in enumerate(out) if r is not None]
        if val:
            a = np.array([[out[i][0][0], out[i][1][0]] for i in val])      # inside params
            b = np.array([[out[i][0][1], out[i][1][1]] for i in val])      # outside params
            Ov, Dv = O[val], D[val]
            for _ in range(5):
                mid = 0.5 * (a + b)
                Pm = (Ov[:, None, :] + mid[..., None] * Dv[:, None, :]).reshape(-1, 3)
                ins, dd, _, _ = self.status(Pm, (np.sign(mid)[..., None] * Dv[:, None, :]).reshape(-1, 3))
                good = (ins & (dd <= self.bound)).reshape(-1, 2)
                a = np.where(good, mid, a)
                b = np.where(good, b, mid)
            for j, i in enumerate(val):
                _, _, dev, tt = out[i]
                out[i] = (float(a[j, 0]), float(a[j, 1]), dev, tt)
        return out


def ruled_patch(V, F, faces=None, bound_mm: float = None, wire_diameter_mm: Optional[float] = None,
                deviation_mm: float = 0.0, max_seeds: int = 900, seeds_per_round: int = 150,
                developable_bound: float = _FRAHAN_DEVELOPABLE, refine_deg: float = 6.0,
                min_round_success: float = 0.25, merge_deg: float = 5.0) -> RuledPatch:
    """Rulings of a mesh face group within `bound_mm`, coverage per face, wire metrics. See the module text."""
    if bound_mm is None or not bound_mm > 0:
        raise ValueError("state the deviation bound in mm (bound_mm > 0)")
    m = V if isinstance(V, Mesh) else prepare(V, F)
    faces = np.arange(len(m.F)) if faces is None else np.asarray(faces, np.int64)
    if not len(faces):
        raise ValueError("empty face group")
    Pv = m.V[np.unique(m.F[faces])]
    L = float(np.linalg.norm(np.ptp(Pv, axis=0)))
    E = m.F[faces]
    el = np.linalg.norm(m.V[E] - m.V[np.roll(E, -1, axis=1)], axis=2)
    step = max(min(0.5 * float(el.mean()), L / 40.0), 1e-9 * L)
    tr = _Tracer(m, faces, bound_mm, step, L)
    k1, k2, d1, d2, n = _shape_operators(m, faces)
    Q = Pv - Pv.mean(0)
    axes = np.linalg.svd(Q, full_matrices=False)[2][:2]
    kz = 8.0 * bound_mm / (L * L)
    A = m.FA[faces]
    tried = np.zeros(len(faces), bool)
    rulings: List[Tuple] = []
    seeds_used = 0
    q = np.floor((m.FC[faces] - m.lo) / max(m.diag, 1e-300) * 1023).astype(np.int64)
    spatial = np.lexsort((q[:, 0], q[:, 1], q[:, 2]))

    def family_cover():
        fam = _label_families(rulings, merge_deg)
        fams, covs = [], []
        for f in range(max(fam) + 1 if fam else 0):
            cov = np.zeros(len(faces), bool)
            for r, ff in zip(rulings, fam):
                if ff == f:
                    cov[r[6]] = True
            covs.append(cov)
            dirs = np.array([r[0] for r, ff in zip(rulings, fam) if ff == f]).reshape(-1, 3)
            if not len(dirs):
                fams.append({"family": f, "direction": None, "rulings": 0, "coverage": 0.0})
                continue
            fams.append({"family": f, "direction": np.linalg.svd(dirs, full_matrices=False)[2][0].tolist(),
                         "rulings": int(sum(1 for x in fam if x == f)), "coverage": float(A[cov].sum() / A.sum())})
        if not fams:
            return fam, fams, covs, -1, np.zeros(len(faces), bool)
        bf = int(max(range(len(fams)), key=lambda i: (fams[i]["coverage"], fams[i]["rulings"], -i)))
        return fam, fams, covs, bf, covs[bf]

    fam, fams, covs, bf, cov = family_cover()
    rounds, stopped = 0, ""
    while seeds_used < max_seeds:
        pool = spatial[~cov[spatial] & ~tried[spatial]]       # faces the best family has not covered yet
        if not len(pool):
            break
        nseed = min(seeds_per_round, max_seeds - seeds_used, len(pool))
        cum = np.cumsum(A[pool])
        pos = (np.arange(nseed) + 0.5) / nseed * cum[-1]
        seeds = np.unique(pool[np.minimum(np.searchsorted(cum, pos), len(pool) - 1)])
        tried[seeds] = True
        seeds_used += len(seeds)
        cands = _candidates(k1[seeds], k2[seeds], d1[seeds], d2[seeds], n[seeds], axes, kz, 0.5 * refine_deg)
        O, D, Nr, owner = [], [], [], []
        for s_, cl in zip(seeds.tolist(), cands):
            for ci, d in enumerate(cl):
                O.append(m.FC[faces[s_]])
                D.append(d)
                Nr.append(n[s_])
                owner.append((s_, ci))
        if not O:
            continue
        O, D, Nr = np.asarray(O), np.asarray(D), np.asarray(Nr)
        D = tr.refine(O, D, Nr, refine_deg)
        O, D = tr.refit(O, D)
        res = tr.trace(O, D)
        ok_seeds = {s_ for (s_, ci), r in zip(owner, res) if r is not None}
        rounds += 1
        for (s_, ci), r, o, d in zip(owner, res, O, D):
            if r is None:
                continue
            t0, t1, dev, tt = r
            tt = np.unique(tt[tt >= 0])
            nn = m.FN[faces[tt]] if len(tt) else n[s_][None, :]
            nm = nn.mean(0)
            nm = nm / max(np.linalg.norm(nm), 1e-300)
            un = np.unique(np.round(nn, 12), axis=0)
            turn = float(np.degrees(np.arccos(np.clip(un @ un.T, -1, 1))).max()) if len(un) > 1 else 0.0
            rulings.append((d, s_, ci, t0, t1, o, tt, dev, nm, turn))
        fam, fams, covs, bf, cov = family_cover()
        if len(ok_seeds) < min_round_success * len(seeds):
            stopped = "seeding stopped after round {}: {} of {} seeds found a ruling".format(
                rounds, len(ok_seeds), len(seeds))
            break
    notes: List[str] = []
    untested = int(np.sum(~cov & ~tried))
    chosen = [r for r, ff in zip(rulings, fam) if ff == bf]
    rl = [MeshRuling(o + t0 * d, o + t1 * d, float(t1 - t0), nm, float(dev), float(turn), bf, int(faces[s]))
          for (d, s, ci, t0, t1, o, tt, dev, nm, turn) in chosen]
    coverage = float(A[cov].sum() / A.sum())
    ruled = bool(cov.all()) and bf >= 0
    if ruled:
        reason = "every face has a ruling within {:.4g} mm".format(bound_mm)
    elif bf < 0:
        reason = "no straight line runs border to border within {:.4g} mm".format(bound_mm)
    else:
        reason = "{} of {} faces have no ruling within {:.4g} mm{}".format(
            int((~cov).sum()), len(faces), bound_mm, " ({} untested: seed budget)".format(untested) if untested else "")
    order = _sweep_order(rl)
    rl = [rl[i] for i in order]
    twist12 = 0.0
    twist_total = 0.0
    if stopped:
        notes.append(stopped)
    # twist and normal turn over the rulings of at least half the median length (short lines across a corner of the
    # group are straight within the bound in any direction, so they say nothing about the family's twist)
    med = float(np.median([r.length for r in rl])) if rl else 0.0
    main = [r for r in rl if r.length >= 0.5 * med]
    if len(main) >= 2:
        pick = pick_even(main, 12)
        twist12 = max_twist_deg([r.p1 - r.p0 for r in pick])
        twist_total = axial_deg(pick[0].p1 - pick[0].p0, pick[-1].p1 - pick[-1].p0)
    K = angle_defect_curvature(m, faces)
    ks = float(np.percentile(np.abs(K), 95)) if len(K) else 0.0
    gscaled, dev_flag = developable_flag(ks, L, developable_bound)
    koff = None
    if wire_diameter_mm is not None:
        koff = kerf_offset(wire_diameter_mm, deviation_mm)
        if bound_mm > koff:
            notes.append("the bound {:.4g} mm exceeds the kerf offset {:.4g} mm: a ruling may sit off the surface by "
                         "more than the wire's half width".format(bound_mm, koff))
    return RuledPatch(faces, ruled, reason, float(bound_mm), coverage, cov, untested,
                      float(max((r.deviation_mm for r in rl), default=0.0)), bf, fams, rl, twist12, twist_total,
                      float(max((r.normal_turn_deg for r in main), default=0.0)), gscaled, dev_flag, L, koff, notes)


def _label_families(rulings, merge_deg: float) -> List[int]:
    """Family of each ruling = its candidate type: 0 for the + asymptotic direction, the zero-curvature direction and
    a plane's first main axis; 1 for the - asymptotic direction and a plane's second axis (with d2 = n x d1 the +
    and - directions keep their identity across a group). When one seed has rulings of both types within merge_deg
    of each other (a near-developable surface read as slightly saddle-shaped), both count as family 0."""
    fam = [int(r[2]) for r in rulings]
    by_seed: Dict[int, List[int]] = {}
    for i, r in enumerate(rulings):
        by_seed.setdefault(int(r[1]), []).append(i)
    for idx in by_seed.values():
        a = [i for i in idx if fam[i] == 0]
        b = [i for i in idx if fam[i] == 1]
        if a and b and axial_deg(rulings[a[0]][0], rulings[b[0]][0]) <= merge_deg:
            for i in b:
                fam[i] = 0
    return fam


def _families(dirs, axes) -> List[int]:
    """At most two families by the axial angle of each direction in the plane of the two main axes: one family when
    all angles lie within 30 degrees of their circular mean, else split at the two largest gaps."""
    if not dirs:
        return []
    a = np.array([math.degrees(math.atan2(d @ axes[1], d @ axes[0])) % 180.0 for d in dirs])
    z = np.exp(2j * np.radians(a))
    mean = math.degrees(np.angle(z.mean())) / 2 % 180.0
    dev = np.abs((a - mean + 90.0) % 180.0 - 90.0)
    if dev.max() <= 30.0:
        return [0] * len(dirs)
    o = np.argsort(a, kind="stable")
    s = a[o]
    gaps = np.diff(np.r_[s, s[0] + 180.0])
    g2 = np.sort(np.argsort(-gaps, kind="stable")[:2])
    lab = np.zeros(len(dirs), np.int64)
    inner = np.zeros(len(s), np.int64)
    inner[g2[0] + 1:g2[1] + 1] = 1
    lab[o] = inner
    # family 0 = the one whose mean is closest to the first main axis
    m0 = np.abs(((a[lab == 0] + 90) % 180) - 90).mean() if (lab == 0).any() else 0
    m1 = np.abs(((a[lab == 1] + 90) % 180) - 90).mean() if (lab == 1).any() else 0
    if m1 < m0:
        lab = 1 - lab
    return lab.tolist()


def pick_even(rl: List[MeshRuling], n: int) -> List[MeshRuling]:
    """Up to n rulings evenly along the sweep: the sweep range split in n equal bins, in each the ruling with the
    smallest deviation (the longer one on ties); returned in sweep order."""
    if len(rl) <= 1 or n <= 0:
        return list(rl)[:max(n, 0)]
    mids = np.array([(r.p0 + r.p1) / 2 for r in rl])
    c = mids - mids.mean(0)
    sweep = np.linalg.svd(c, full_matrices=False)[2][0]
    x = c @ sweep
    lo, hi = float(x.min()), float(x.max())
    b = np.minimum(((x - lo) / max(hi - lo, 1e-300) * n).astype(int), n - 1)
    out = []
    for k in range(n):
        idx = np.nonzero(b == k)[0]
        if len(idx):
            out.append(min(idx, key=lambda i: (rl[i].deviation_mm, -rl[i].length, i)))
    out.sort(key=lambda i: x[i])
    return [rl[i] for i in out]


def _sweep_order(rl: List[MeshRuling]) -> List[int]:
    """Rulings sorted along the sweep: by their midpoints projected on the midpoints' main direction
    (as lithocam.wirepath.order_rulings)."""
    if len(rl) < 2:
        return list(range(len(rl)))
    mids = np.array([(r.p0 + r.p1) / 2 for r in rl])
    c = mids - mids.mean(0)
    sweep = np.linalg.svd(c, full_matrices=False)[2][0]
    return np.lexsort((np.arange(len(rl)), np.round(c @ sweep, 9))).tolist()


# ---------------------------------------------------------------- hand-off to the `wire_ruled` step (B3)

def _segment_hits(V, F, a, b, tri_chunk: int = 200000):
    """Parameters t (in units of |b - a|, any sign) where the infinite line a + t (b - a) crosses the mesh."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    d = b - a
    e1, e2 = B - A, C - A
    p = np.cross(d, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-14 * max(float(np.linalg.norm(d)), 1e-300) * max(float(np.abs(e1).max()), 1e-300)
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = a - A
    u = (s * p).sum(1) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = (e2 * q).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1)
    return t[hit]


def _inside(V, F, p) -> bool:
    """Point in a closed mesh by the parity of crossings along a fixed skew direction."""
    d = np.array([0.5773502691896258, 0.5773502691896257, 0.5773502691896258]) + np.array([1e-3, -2e-3, 0.0])
    t = _segment_hits(V, F, p, p + d)
    return bool(np.sum(t > 0) % 2 == 1)


def _free_sides(V, F, closed, p0, p1, n, r, scale):
    """(centre free on side 0, side 1), (room on side 0, side 1): the lithocam.ruled._Access test on a mesh. The
    ruling is offset by r outward; it and three lines on the tool's surface must meet no material on a side."""
    L = float(np.linalg.norm(p1 - p0))
    if L < 1e-9 * scale:
        return (False, False), (False, False)
    d = (p1 - p0) / L
    b = np.cross(d, n)
    s = r * (1 - 1e-3)
    eps = 1e-6 * scale
    res = []
    for o in (np.zeros(3), s * b, -s * b, s * n):
        a = p0 + n * (r + eps) + o
        e = p1 + n * (r + eps) + o
        if closed and _inside(V, F, 0.5 * (a + e)):
            res.append((False, False))
            continue
        t = _segment_hits(V, F, a, e)
        t = t[(t >= -2 * scale / L) & (t <= 1 + 2 * scale / L)]
        res.append((not np.any(t <= 0.5), not np.any(t > 0.5)))
    return res[0], (all(x[0] for x in res), all(x[1] for x in res))


def _label(rulings, wire_length_max=None):
    """Port of lithocam.ruled._label (same rule; repeated here because lithocam.ruled imports OCP)."""
    if not rulings:
        return "point", "no ruling long enough on the face"
    longest = max(r["length"] for r in rulings)
    flank_ok = all(any(r["tool_free"]) for r in rulings) and any(any(r["tool_room"]) for r in rulings)
    if all(all(r["wire_free"]) for r in rulings) and any(all(r["wire_room"]) for r in rulings):
        if wire_length_max is not None and longest > wire_length_max:
            return ("flank" if flank_ok else "point"), \
                "rulings longer than the wire bow ({:.1f} > {:.1f})".format(longest, wire_length_max)
        return "wire", "every ruling is free on both sides; corners keep the wire radius"
    if flank_ok:
        return "flank", "every ruling is free on one side at the tool radius"
    blocked = sum(1 for r in rulings if not any(r["tool_free"]))
    return "point", "{} of {} rulings blocked on both sides".format(blocked, len(rulings))


def wire_ruled_json(V, F, patches: Sequence[RuledPatch], wire_diameter: float = 7.0, tool_radius: float = 5.0,
                    n_rulings: int = 9, wire_length_max: Optional[float] = None, path: Optional[str] = None,
                    first_index: int = 0) -> Dict[str, object]:
    """The ruled-face JSON that Station.ruled_path holds (lithocam.wirepath.load_ruled_json reads it) for mesh face
    groups: one face entry per patch with `n_rulings` of its rulings evenly along the sweep, the access test of
    lithocam.ruled on the whole mesh (V, F; the inside test needs it closed), and the label rule of lithocam.ruled.
    A patch that is not ruled over every face is labelled `point` with the uncovered face count, so the wire step does
    not cut it; every entry also carries `coverage` and `uncovered_faces` for a caller that wants to refuse itself.
    Defaults for wire_diameter and tool_radius are those of lithocam.ruled.Rules. Units: the mesh's (mm)."""
    m = prepare(V, F)
    scale = m.diag
    out_faces = []
    for k, rp in enumerate(patches):
        rl = rp.rulings
        med = float(np.median([r.length for r in rl])) if rl else 0.0
        pick = pick_even([r for r in rl if r.length >= 0.5 * med], n_rulings)
        rows = []
        for r in pick:
            wc, wr = _free_sides(m.V, m.F, m.closed, r.p0, r.p1, r.normal, wire_diameter / 2, scale)
            tc, trm = _free_sides(m.V, m.F, m.closed, r.p0, r.p1, r.normal, tool_radius, scale)
            rows.append({"p0": [float(x) for x in r.p0], "p1": [float(x) for x in r.p1], "length": float(r.length),
                         "normal": [float(x) for x in r.normal], "wire_free": list(wc), "tool_free": list(tc),
                         "wire_room": list(wr), "tool_room": list(trm)})
        uncovered = [int(f) for f, c in zip(rp.faces, rp.face_covered) if not c]
        if rp.ruled:
            label, reason = _label(rows, wire_length_max)
        else:
            label, reason = "point", "not ruled: " + rp.reason
        if not m.closed:
            reason += "; mesh not closed: the access test skipped the inside check"
        out_faces.append({"index": first_index + k, "surface": "mesh", "ruled": "approx" if rp.ruled else "no",
                          "deviation": rp.max_deviation_mm, "family": str(rp.family) if rp.family >= 0 else None,
                          "label": label, "reason": reason, "max_ruling": max((r["length"] for r in rows), default=0.0),
                          "rulings": rows, "coverage": rp.coverage, "uncovered_faces": uncovered,
                          "mesh_faces": int(len(rp.faces)), "bound_mm": rp.bound_mm, "twist_deg": rp.twist_deg,
                          "developable": rp.developable, "gaussian_scaled": rp.gaussian_scaled,
                          "kerf_offset_mm": rp.kerf_offset_mm, "ordered": False})
    doc = {"faces": out_faces,
           "rules": {"wire_diameter": wire_diameter, "tool_radius": tool_radius, "wire_length_max": wire_length_max,
                     "ruled_tol": max((p.bound_mm for p in patches), default=0.0), "n_rulings": n_rulings,
                     "n_samples": 0, "plane_angles": 0, "trim_step": 0.0, "source": "mesh (lithocam.ruledmesh)"},
           "scale": scale}
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1)
    return doc
