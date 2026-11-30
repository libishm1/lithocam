# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Independent stone check of posted programs: does a Finish or Detail program hit the stone that is really there?

    python tools/stone_check.py --station STATION.lcs.json --blank BLANK.stl --part PART.stl
        --rough ROUGH.lcr.npz | --rough-record RECORD.json --record-axis tips
        --program FINISH.lcr.npz --clearance MM --allowance MM --tol MM --rough-tol MM --out OUT.json
        [--png OUT.png] [--no-arm] [--samples a:b]

All lengths in mm. --clearance, --allowance, --tol and --rough-tol are EXAMPLE values the job states; the code holds
no default for any of them.

Question (the owner's): no posted sample may bring the shank, holder, spindle or arm within the clearance of the stone
that is really there, and no cut may make the bit take real stone deeper than allowance + tol above the finished part.

Independence. This file imports nothing from lithocam: it shares no code with studio.stock_guard, StockModel,
statue.Field or the planner's swept credit. It reads files only: the posted result (.lcr.npz), the station JSON, the
robot URDF and collision meshes under cells/, the tool library CSV, the spindle preset as text from
studio/spindles.py (a regular expression; the module is not imported), the blank and part STL. numpy only.

True stock. The blank minus the exact swept solids of every POSTED Rough cutting move.
- --rough RESULT.lcr.npz: a move is two consecutive posted samples (feed and ok) of one non-link segment. Tip and tool
  axis of each sample by forward kinematics of the posted joints (own code below). The move is credited as the tool's
  cutting part (flat: cylinder r, t in [0, flute]; ball: ball and cylinder above its centre, flat top at the flute
  length) swept along the straight chord of the tips. When the two axes differ by a chord delta, the credited cutter
  is shrunk: radius r - flute * delta, t in [r * delta, flute - r * delta] (it then lies inside the true cutter at
  every axis between the two); a move whose shrunk radius is not positive is not credited.
- --rough-record RECORD.json: the roughing record holds the posted pieces' tips only, no pose. --record-axis tips
  takes each setup's axis as the normal of the plane its posted pieces span (smallest singular vector of the piece
  directions; the setup is refused when the pieces do not span a plane), signed away from the blank's centroid. This
  ASSUMES the tool axis is normal to the cut plane; the result says so ("rough_axis_source"). Setups with any dropped
  run get no credit. Left-out and trimmed pieces are never in "posted".
- Every credited solid is eroded by --rough-tol (the posted move's path tolerance): a cell is credited only when it
  lies deeper than rough_tol inside one solid.

Stone cells (an octree, own code). Root cells of 16 mm over the region any body of any posted sample comes within
reach (clearance + REPORT_MARGIN) of, halved down to LEAF = 0.5 mm. At the cell centre c, half diagonal h:
  FREE  when the depth of c inside ONE credited solid is at least h + rough_tol, or c is outside the blank (ray
        parity, both ways along z, must agree) with no blank triangle within h. The whole cell then holds no stone.
  STONE when c is inside the blank with no blank triangle within h and every credited solid is at least
        h + rough_tol away. The whole ball of radius h about c is then stone.
  else  halved; at 0.5 mm (or, outside the 4 mm voxels near a body, at 4 mm) kept as MAYBE.
Depth inside a solid is exact for a planar move of a flat cutter (closed form) and a lower bound otherwise (golden
section over the chord parameter of a convex function, error bounded and subtracted). Distances to the blank are
exact point-triangle distances (Ericson, own code).

Sampling bound (what the check relies on). Every stone point lies in a STONE or MAYBE cell: a FREE cell holds none by
construction. So for any body K: lower = min over those cells of (dist(K, c) - h) <= dist(K, stone). A body is
flagged when lower < clearance. "upper" = the least distance to points proven to be stone (STONE balls and MAYBE
centres inside the blank and outside every solid dilated by rough_tol); the true gap lies in [lower, upper]. A MAYBE
leaf of 0.5 mm adds at most its half diagonal, 0.433 mm, to the error of `lower`. Nothing finer than a leaf is
resolved: a sliver of stone thinner than a leaf is still caught (its cell stays MAYBE), only its distance carries the
0.433 mm. Near the bodies every MAYBE cell is a 0.5 mm leaf; a 4 mm MAYBE cell (half diagonal 3.46 mm) exists only
where no body comes within reach.

Body distances. Shank, extension, nose (holder), spindle body and plate are flat-ended solid cylinders on the tool axis
(sizes from the tool library, the step's extension and the spindle preset; the TCP offset in the result must equal
their stacked length, checked). Distance of a point to a flat cylinder: exact closed form. Arm: the URDF collision
meshes of every link, posed by the same kinematics; distance of a cell centre to the link's triangles is exact.

Cutter engagement (cut samples only). Excess stone = stone farther than allowance + tol outside the finished part
(signed part distance: exact unsigned distance and ray parity). A cut sample is flagged when a stone cell that may hold
excess stone (signed part distance at c + h > allowance + tol) meets the cutting part (dist(cutter, c) <= h);
"confirmed" when a cell proven stone has its centre inside the cutter at signed part distance > allowance + tol.

Output: JSON with counts, per-class worst cases (sample index, body, lower, upper, position) and, with --png, a picture
of the worst cases over the part (three views).
"""
import argparse
import csv
import json
import math
import re

import time
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np

LEAF = 0.5                 # mm, finest cell
ROOT = 16.0                # mm, root cell (LEAF * 2**5)
NEAR_VOX = 4.0             # mm, voxel of the "near a body" mask; MAYBE cells are halved to LEAF only inside it
REPORT_MARGIN = 5.0        # mm past the clearance: gaps beyond clearance + margin are reported as "beyond"
GOLDEN_IT = 48
SQ3 = math.sqrt(3.0)
HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent


# ------------------------------------------------------------------ small helpers
def _norm(v):
    return np.sqrt(np.einsum("...i,...i->...", v, v))


def _key(I):
    I = np.asarray(I, np.int64) + 1_000_000
    return (I[..., 0] * 2_000_003 + I[..., 1]) * 2_000_003 + I[..., 2]


def _expand_boxes(i0, i1):
    """Integer boxes (n,3) inclusive -> (box index, bin coords (m,3))."""
    n = np.maximum(i1 - i0 + 1, 0)
    cnt = n.prod(1)
    item = np.repeat(np.arange(len(i0)), cnt)
    k = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    ny, nz = n[item, 1], n[item, 2]
    off = np.stack([k // (ny * nz), (k // nz) % ny, k % nz], 1)
    return item, i0[item] + off


class Buckets:
    """Items in integer bins: pairs (query, item) for query bins."""

    def __init__(self, keys, items):
        o = np.argsort(keys, kind="stable")
        self.k = np.asarray(keys)[o]
        self.it = np.asarray(items)[o]

    def pairs(self, qkeys):
        lo = np.searchsorted(self.k, qkeys, "left")
        hi = np.searchsorted(self.k, qkeys, "right")
        n = hi - lo
        q = np.repeat(np.arange(len(qkeys)), n)
        idx = np.repeat(lo - np.cumsum(np.r_[0, n[:-1]]), n) + np.arange(int(n.sum()))
        return q, self.it[idx]


def _box_pairs(buckets, b, P, cap):
    """(point, item) for every item binned (bin edge b) in a bin that meets the cube [P - cap, P + cap]."""
    i0 = np.floor((P - cap) / b).astype(np.int64)
    i1 = np.floor((P + cap) / b).astype(np.int64)
    pi, bins = _expand_boxes(i0, i1)
    q, it = buckets.pairs(_key(bins))
    return pi[q], it


def _min_at(n, q, v, fill=np.inf):
    out = np.full(n, fill)
    if len(q):
        np.minimum.at(out, q, v)
    return out


# ------------------------------------------------------------------ geometry
def pt_tri(P, A, B, C):
    """Exact distance of points P (n,3) to triangles A, B, C (n,3) each, pairwise (Ericson 5.1.5)."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = P - B
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = P - C
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-300, 1e-300, den)
    X = A + ab * (vb / den)[:, None] + ac * (vc / den)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        X = np.where(m[:, None], A + ab * np.nan_to_num(d1 / (d1 - d3))[:, None], X)
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        X = np.where(m[:, None], A + ac * np.nan_to_num(d2 / (d2 - d6))[:, None], X)
        m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
        X = np.where(m[:, None], B + (C - B) * np.nan_to_num((d4 - d3) / ((d4 - d3) + (d5 - d6)))[:, None], X)
    X = np.where(((d1 <= 0) & (d2 <= 0))[:, None], A, X)
    X = np.where(((d3 >= 0) & (d4 <= d3))[:, None], B, X)
    X = np.where(((d6 >= 0) & (d5 <= d6))[:, None], C, X)
    return _norm(X - P)


def sd_cyl(w, u, r, t0, t1):
    """Signed distance of points w (relative to the tip) to the flat-ended solid cylinder on axis u, radius r,
    t0 <= t <= t1. Exact both sides. Broadcasts."""
    t = np.einsum("...i,...i->...", w, u)
    rho = _norm(w - t[..., None] * u)
    a = rho - r
    b = np.maximum(t0 - t, t - t1)
    out = np.hypot(np.maximum(a, 0.0), np.maximum(b, 0.0))
    return np.where((a <= 0) & (b <= 0), np.maximum(a, b), out)


def sd_cutter(w, u, r, L, ball):
    """Signed distance (exact inside, a lower bound outside) of points w to a cutting part: flat (cylinder t in [0, L])
    or ball (ball of radius r about t = r and the cylinder above it, flat top at L). Convex in w."""
    flat = sd_cyl(w, u, r, 0.0, L)
    if not np.any(ball):
        return flat
    t = np.einsum("...i,...i->...", w, u)
    tc = np.clip(t, r, np.maximum(L, r))
    cap = _norm(w - tc[..., None] * u) - r            # capsule on [r, L]
    bl = np.maximum(cap, t - L)
    return np.where(ball, bl, flat)


def sweep_g(P, a, b, u, r, L, ball):
    """For pairs: min over s in [0,1] of sd_cutter(P - a - s (b - a)). Returns (hi, lo): hi is a value the function
    takes (so -hi is a lower bound of the depth), lo <= the true minimum (so lo is a lower bound of the distance)."""
    d = b - a
    w = P - a
    dl = _norm(d)
    du = np.einsum("ij,ij->i", d, u)
    ball = np.broadcast_to(np.asarray(ball, bool), (len(P),))
    # planar up to 1e-6 mm along the axis: the closed form of the move with that component taken out; the true
    # minimum differs by at most |du| (the function is 1-Lipschitz in the end point), which widens hi and lo
    planar = ~ball & (np.abs(du) <= 1e-6)
    hi = np.empty(len(P))
    lo = np.empty(len(P))
    if planar.any():
        i = planar
        t = np.einsum("ij,ij->i", w[i], u[i])
        wp = w[i] - t[:, None] * u[i]
        dp = d[i] - du[i, None] * u[i]
        dd = np.einsum("ij,ij->i", dp, dp)
        s = np.clip(np.einsum("ij,ij->i", wp, dp) / np.where(dd < 1e-300, 1.0, dd), 0.0, 1.0)
        rho = _norm(wp - s[:, None] * dp)
        aa = rho - r[i]
        bb = np.maximum(-t, t - L[i])
        g = np.where((aa <= 0) & (bb <= 0), np.maximum(aa, bb), np.hypot(np.maximum(aa, 0), np.maximum(bb, 0)))
        e = np.abs(du[i])
        hi[i] = g + e
        lo[i] = g - e - 1e-9
    j = ~planar
    if j.any():
        wj, dj, uj, rj, Lj, bj = w[j], d[j], u[j], r[j], L[j], ball[j]

        def f(s):
            return sd_cutter(wj - s[:, None] * dj, uj, rj, Lj, bj)
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        x0 = np.zeros(len(wj))
        x3 = np.ones(len(wj))
        x1 = x3 - phi * (x3 - x0)
        x2 = x0 + phi * (x3 - x0)
        f1, f2 = f(x1), f(x2)
        best = np.minimum(np.minimum(f(x0), f(x3)), np.minimum(f1, f2))
        for _ in range(GOLDEN_IT):
            left = f1 <= f2                       # convex: the minimum lies in [x0, x2]
            n3 = np.where(left, x2, x3)
            n0 = np.where(left, x0, x1)
            n1 = np.where(left, n3 - phi * (n3 - n0), x2)
            n2 = np.where(left, x1, n0 + phi * (n3 - n0))
            fn = f(np.where(left, n1, n2))
            f1, f2 = np.where(left, fn, f2), np.where(left, f1, fn)
            x0, x1, x2, x3 = n0, n1, n2, n3
            best = np.minimum(best, fn)
        hi[j] = best
        lo[j] = best - _norm(dj) * (x3 - x0) - 1e-9
    return hi, lo


# ------------------------------------------------------------------ meshes
def load_stl(path):
    b = Path(path).read_bytes()
    n = int.from_bytes(b[80:84], "little") if len(b) >= 84 else 0
    if 84 + 50 * n == len(b):
        rec = np.frombuffer(b, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n,
                            offset=84)
        return rec["v"].astype(np.float64)
    pts = [list(map(float, ln.split()[1:4])) for ln in b.decode("ascii", "ignore").splitlines()
           if ln.strip().startswith("vertex")]
    return np.asarray(pts, float).reshape(-1, 3, 3)


class Mesh:
    """Closed triangle mesh: capped exact unsigned distance, and inside/outside by ray parity both ways along z."""

    def __init__(self, tris, bin3=8.0, bin2=8.0):
        self.T = np.asarray(tris, float)
        lo, hi = self.T.min(1), self.T.max(1)
        self.lo, self.hi = lo.min(0), hi.max(0)
        self.b3 = float(bin3)
        it, bins = _expand_boxes(np.floor(lo / bin3).astype(np.int64), np.floor(hi / bin3).astype(np.int64))
        self.bk3 = Buckets(_key(bins), it)
        self.b2 = float(bin2)
        l2, h2 = np.floor(lo / bin2).astype(np.int64), np.floor(hi / bin2).astype(np.int64)
        l2[:, 2] = 0
        h2[:, 2] = 0
        it, bins = _expand_boxes(l2, h2)
        self.bk2 = Buckets(_key(bins), it)

    def dist_pairs(self, P, cap):
        q, t = _box_pairs(self.bk3, self.b3, P, cap)
        if not len(q):
            return q, t, np.zeros(0)
        T = self.T[t]
        return q, t, pt_tri(P[q], T[:, 0], T[:, 1], T[:, 2])

    def near(self, P, cap, chunk=20000):
        """Least distance to the mesh, or inf when no triangle lies within cap."""
        out = np.full(len(P), np.inf)
        for c0 in range(0, len(P), chunk):
            Q = P[c0:c0 + chunk]
            q, _, d = self.dist_pairs(Q, cap)
            m = d <= cap
            out[c0:c0 + chunk] = _min_at(len(Q), q[m], d[m])
        return out

    def sign(self, P, chunk=50000):
        """+1 outside, -1 inside, 0 unknown (the two half rays disagree, or the point lies on a crossing)."""
        out = np.zeros(len(P), np.int8)
        eps = np.array([1.3717e-6, 2.7183e-6])
        for c0 in range(0, len(P), chunk):
            Q = P[c0:c0 + chunk]
            n = len(Q)
            xy = Q[:, :2] + eps
            ib = np.floor(xy / self.b2).astype(np.int64)
            q, t = self.bk2.pairs(_key(np.c_[ib, np.zeros(n, np.int64)]))
            T = self.T[t]
            p = xy[q]
            A, B, C = T[:, 0], T[:, 1], T[:, 2]

            def cr(U, V, W):
                return (V[:, 0] - U[:, 0]) * (W[:, 1] - U[:, 1]) - (V[:, 1] - U[:, 1]) * (W[:, 0] - U[:, 0])
            e0, e1, e2 = cr(A, B, p), cr(B, C, p), cr(C, A, p)
            pos = (e0 > 0) & (e1 > 0) & (e2 > 0)
            neg = (e0 < 0) & (e1 < 0) & (e2 < 0)
            hit = pos | neg
            s = e0 + e1 + e2
            with np.errstate(divide="ignore", invalid="ignore"):
                z = (e1 * A[:, 2] + e2 * B[:, 2] + e0 * C[:, 2]) / s
            pz = Q[q, 2]
            up = hit & (z > pz)
            dn = hit & (z < pz)
            on = hit & (z == pz)
            # a zero edge function with the other two of one sign: the ray grazes an edge or a vertex
            graze = ~hit & (((e0 == 0) | (e1 == 0) | (e2 == 0)) & (np.abs(s) > 0))
            nu = np.bincount(q[up], minlength=n)
            nd = np.bincount(q[dn], minlength=n)
            bad = np.bincount(q[on | graze], minlength=n) > 0
            res = np.where(nu % 2 == 1, -1, 1).astype(np.int8)
            res[(nu % 2) != (nd % 2)] = 0
            res[bad] = 0
            out[c0:c0 + chunk] = res
        return out


# ------------------------------------------------------------------ credited solids
class Solids:
    """Cutting parts swept along posted moves: a (n,3), b (n,3) tips, u (n,3) axis tip -> flange, r, L, ball."""

    def __init__(self, a, b, u, r, L, ball, bin_=ROOT):
        self.a, self.b = np.asarray(a, float).reshape(-1, 3), np.asarray(b, float).reshape(-1, 3)
        self.u = np.asarray(u, float).reshape(-1, 3)
        n = len(self.a)
        self.r = np.broadcast_to(np.asarray(r, float), (n,)).copy()
        self.L = np.broadcast_to(np.asarray(L, float), (n,)).copy()
        self.ball = np.broadcast_to(np.asarray(ball, bool), (n,)).copy()
        self.bin = float(bin_)
        if n:
            ends = np.stack([self.a, self.b, self.a + self.L[:, None] * self.u, self.b + self.L[:, None] * self.u], 1)
            self.lo = ends.min(1) - self.r[:, None]
            self.hi = ends.max(1) + self.r[:, None]
            it, bins = _expand_boxes(np.floor(self.lo / bin_).astype(np.int64),
                                     np.floor(self.hi / bin_).astype(np.int64))
            self.bk = Buckets(_key(bins), it)
        else:
            self.bk = None

    def __len__(self):
        return len(self.a)

    def g(self, P, j):
        return sweep_g(P, self.a[j], self.b[j], self.u[j], self.r[j], self.L[j], self.ball[j])

    def cand(self, P, cap):
        if self.bk is None:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        q, j = _box_pairs(self.bk, self.bin, P, cap)
        key = q.astype(np.int64) * (len(self) + 1) + j
        _, first = np.unique(key, return_index=True)
        return q[first], j[first]


# ------------------------------------------------------------------ octree
class Cells:
    """Stone cells: centre (n,3), half diagonal h (n,), stone (True: the ball of radius h about c is stone; False:
    MAYBE), certain (the centre is proven stone), sign (the centre's side of the blank: -1 in, +1 out, 0 unknown)."""

    def __init__(self, c, h, stone, certain, sign=None):
        self.c, self.h = np.asarray(c, float).reshape(-1, 3), np.asarray(h, float)
        self.stone, self.certain = np.asarray(stone, bool), np.asarray(certain, bool)
        self.sign = np.zeros(len(self.h), np.int8) if sign is None else np.asarray(sign, np.int8)

    def __len__(self):
        return len(self.c)

    def take(self, m):
        return Cells(self.c[m], self.h[m], self.stone[m], self.certain[m], self.sign[m])

    @staticmethod
    def cat(parts):
        parts = [p for p in parts if len(p)]
        if not parts:
            return Cells(np.zeros((0, 3)), np.zeros(0), np.zeros(0, bool), np.zeros(0, bool))
        return Cells(np.concatenate([p.c for p in parts]), np.concatenate([p.h for p in parts]),
                     np.concatenate([p.stone for p in parts]), np.concatenate([p.certain for p in parts]),
                     np.concatenate([p.sign for p in parts]))


def seg_cross(P0, P1, A, B, C, eps=1e-9):
    """Pairs: does segment P0-P1 cross triangle ABC in their interiors (Moller-Trumbore)? Returns (cross, unsure):
    unsure when the crossing lies within eps (barycentric and segment parameter) of an edge, a vertex or an end,
    or the segment lies in the triangle's plane."""
    e1, e2, dv = B - A, C - A, P1 - P0
    pv = np.cross(dv, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    tv = P0 - A
    n = np.cross(e1, e2)
    nn = _norm(n)
    par = np.abs(det) <= 1e-12 * (_norm(dv) * nn + 1e-300)
    inplane = par & (np.abs(np.einsum("ij,ij->i", tv, n)) <= 1e-9 * (nn + 1e-300))
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(par, 0.0, 1.0 / np.where(par, 1.0, det))
        u = np.einsum("ij,ij->i", tv, pv) * inv
        qv = np.cross(tv, e1)
        v = np.einsum("ij,ij->i", dv, qv) * inv
        t = np.einsum("ij,ij->i", e2, qv) * inv
    inside = (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)
    near = (u > -eps) & (v > -eps) & (u + v < 1 + eps) & (t > -eps) & (t < 1 + eps)
    cross = ~par & inside
    unsure = inplane | (~par & near & ~inside)
    return cross, unsure


def classify(blank, solids, roots, tau, root=ROOT, leaf=LEAF, root_sign=None, log=None):
    """Octree from root cells (centres, edge `root`) down to edge `leaf`; MIXED cells at `leaf` are kept as MAYBE.
    Signs: the roots' by ray parity (or root_sign); a child of a cell with no blank triangle within its half diagonal
    takes the parent's sign; otherwise the parent's sign flipped once per blank triangle the segment from the parent's
    centre to the child's crosses (every such triangle is among the parent's candidates); unsure: ray parity."""
    parts = []
    stats = {"levels": []}
    C = np.asarray(roots, float).reshape(-1, 3)
    s = float(root)
    hd = s * SQ3 / 2
    sgn = blank.sign(C) if root_sign is None else np.asarray(root_sign, np.int8).copy()
    tq, tt = [], []
    for c0 in range(0, len(C), 20000):
        q, t, d = blank.dist_pairs(C[c0:c0 + 20000], hd)
        m = d < hd
        tq.append(q[m] + c0)
        tt.append(t[m])
    tq = np.concatenate(tq) if tq else np.zeros(0, np.int64)
    tt = np.concatenate(tt) if tt else np.zeros(0, np.int64)
    # a triangle is listed once per bin it spans: one pair per (cell, triangle), or a crossing counts many times
    _, first = np.unique(tq.astype(np.int64) * (len(blank.T) + 1) + tt, return_index=True)
    tq, tt = tq[first], tt[first]
    sq, sj = solids.cand(C, hd + tau)
    off = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    while len(C):
        hd = s * SQ3 / 2
        n = len(C)
        if len(tq):
            T = blank.T[tt]
            d = pt_tri(C[tq], T[:, 0], T[:, 1], T[:, 2])
            keep = d < hd
            tq, tt = tq[keep], tt[keep]
        near_b = np.zeros(n, bool)
        near_b[tq] = True
        if len(sq):
            ghi, glo = solids.g(C[sq], sj)
        else:
            ghi = glo = np.zeros(0)
        deep = np.zeros(n, bool)
        deep[sq[-ghi >= hd + tau]] = True
        touch = glo < hd + tau + 1e-9
        any_touch = np.zeros(n, bool)
        any_touch[sq[touch]] = True
        unsure = np.zeros(n, bool)                      # a solid (dilated by rough_tol) may hold the centre
        unsure[sq[touch & (glo < tau)]] = True
        sq, sj = sq[touch], sj[touch]
        free = deep | (~near_b & (sgn > 0))
        stone = ~free & ~near_b & (sgn < 0) & ~any_touch
        mixed = ~free & ~stone
        cert = (sgn < 0) & ~unsure
        k = int(stone.sum())
        parts.append(Cells(C[stone], np.full(k, hd), np.ones(k, bool), np.ones(k, bool), sgn[stone]))
        lvl = {"edge_mm": s, "cells": n, "free": int(free.sum()), "stone": k, "mixed": int(mixed.sum())}
        go = mixed if s > leaf + 1e-9 else np.zeros(n, bool)
        stop = mixed & ~go
        k = int(stop.sum())
        parts.append(Cells(C[stop], np.full(k, hd), np.zeros(k, bool), cert[stop], sgn[stop]))
        lvl["maybe_kept"] = k
        stats["levels"].append(lvl)
        if log:
            log("  octree {:g} mm: {}".format(s, lvl))
        if not go.any():
            break
        gi = np.nonzero(go)[0]
        newid = np.full(n, -1)
        newid[gi] = np.arange(len(gi))
        C2 = (C[gi][:, None, :] + off[None] * (s / 4)).reshape(-1, 3)

        def kids(q, *arrs):
            m = newid[q] >= 0
            base = newid[q[m]] * 8
            qq = (base[:, None] + np.arange(8)[None]).ravel()
            return (qq,) + tuple(np.repeat(a[m], 8) for a in arrs)
        # child signs: segment parity against the parent's near triangles
        csg = np.repeat(sgn[gi], 8)
        bad = csg == 0
        pq, pt = kids(tq, tt)
        if len(pq):
            par = pq // 8
            T = blank.T[pt]
            cr, un = seg_cross(C[gi][par], C2[pq], T[:, 0], T[:, 1], T[:, 2])
            flips = np.bincount(pq[cr], minlength=len(C2))
            csg = np.where(flips % 2 == 1, -csg, csg).astype(np.int8)
            bad |= np.bincount(pq[un], minlength=len(C2)) > 0
        if bad.any():
            csg[bad] = blank.sign(C2[bad])
        tq, tt = pq, pt
        sq, sj = kids(sq, sj)
        sgn = csg
        C = C2
        s /= 2
    return Cells.cat(parts), stats


# ------------------------------------------------------------------ cell index and body queries
class CellIndex:
    """Cells binned by centre at two levels (coarse SUP mm, fine BIN mm) for least-distance queries."""
    SUP, BIN = 32.0, 8.0

    def __init__(self, cells):
        self.cells = cells
        c = cells.c
        fb = np.floor(c / self.BIN).astype(np.int64)
        o = np.lexsort((fb[:, 2], fb[:, 1], fb[:, 0]))
        self.order = o
        fbo = fb[o]
        self.fkey, start = np.unique(_key(fbo), return_index=True)
        self.fstart = np.r_[start, len(o)]
        self.fcen = (fbo[start] + 0.5) * self.BIN
        hmax = np.maximum.reduceat(cells.h[o], start) if len(o) else np.zeros(0)
        self.frad = self.BIN * SQ3 / 2 + hmax                  # every point of every cell of the bin is within frad
        sb = np.floor(self.fcen / self.SUP).astype(np.int64)
        so = np.lexsort((sb[:, 2], sb[:, 1], sb[:, 0]))
        self.sorder = so
        skey, sst = np.unique(_key(sb[so]), return_index=True)
        self.skey = skey
        self.sstart = np.r_[sst, len(so)]
        self.scen = (sb[so][sst] + 0.5) * self.SUP if len(so) else np.zeros((0, 3))
        self.srad = self.SUP * SQ3 / 2 + np.maximum.reduceat(hmax[so], sst) if len(so) else np.zeros(0)
        self.sbk = Buckets(skey, np.arange(len(skey)))

    @staticmethod
    def _expand(start, ids):
        n = start[ids + 1] - start[ids]
        q = np.repeat(np.arange(len(ids)), n)
        idx = np.repeat(start[ids] - np.cumsum(np.r_[0, n[:-1]]), n) + np.arange(int(n.sum()))
        return q, idx

    def walk(self, dist_fn, lo, hi, reach, prune=True, chunk=4_000_000):
        """Yields (query, cell, distance of the query's body to the cell centre) for every cell whose lower bound
        (distance - h) may be under reach; with prune, bins that cannot hold the least lower bound are skipped."""
        m = len(lo)
        if not len(self.skey) or not m:
            return
        cap = reach + float(self.srad.max())
        i0 = np.floor((lo - cap) / self.SUP).astype(np.int64)
        i1 = np.floor((hi + cap) / self.SUP).astype(np.int64)
        qi, bins = _expand_boxes(i0, i1)
        q, sid = self.sbk.pairs(_key(bins))
        q = qi[q]
        if not len(q):
            return
        d = dist_fn(q, self.scen[sid])
        k = d - self.srad[sid] < reach
        q, sid = q[k], sid[k]
        qq, idx = self._expand(self.sstart, sid)
        q, fid = q[qq], self.sorder[idx]
        d = dist_fn(q, self.fcen[fid])
        k = d - self.frad[fid] < reach
        q, fid, d = q[k], fid[k], d[k]
        if not len(q):
            return
        if prune:
            # any cell of a bin has a lower bound <= the bin centre's distance + frad: bins whose own lower bound
            # exceeds the least such value cannot hold the least lower bound
            ub_bin = _min_at(m, q, d + self.frad[fid])
            k = (d - self.frad[fid]) <= ub_bin[q]
            q, fid = q[k], fid[k]
        qq, idx = self._expand(self.fstart, fid)
        q, ci = q[qq], self.order[idx]
        for c0 in range(0, len(q), chunk):
            qc, cc = q[c0:c0 + chunk], ci[c0:c0 + chunk]
            yield qc, cc, dist_fn(qc, self.cells.c[cc])

    def query(self, dist_fn, lo, hi, reach):
        """Per query: lower bound of the distance to stone, a proven-stone distance (upper), the cell of the lower;
        inf when beyond reach."""
        m = len(lo)
        lower = np.full(m, np.inf)
        upper = np.full(m, np.inf)
        arg = np.full(m, -1)
        for qc, cc, d in self.walk(dist_fn, lo, hi, reach):
            lv = d - self.cells.h[cc]
            uv = np.where(self.cells.stone[cc], d - self.cells.h[cc], np.where(self.cells.certain[cc], d, np.inf))
            o = np.lexsort((lv, qc))
            qs, first = np.unique(qc[o], return_index=True)
            better = lv[o][first] < lower[qs]
            lower[qs[better]] = lv[o][first][better]
            arg[qs[better]] = cc[o][first][better]
            np.minimum.at(upper, qc, uv)
        lower[lower >= reach] = np.inf
        upper[upper >= reach] = np.inf
        return lower, upper, arg

    def near_cells(self, dist_fn, lo, hi, reach):
        """Every cell some query's body may come within reach of (distance - h < reach)."""
        out = [np.zeros(0, np.int64)]
        for qc, cc, d in self.walk(dist_fn, lo, hi, reach, prune=False):
            out.append(np.unique(cc[d - self.cells.h[cc] < reach]))
        return np.unique(np.concatenate(out))


# ------------------------------------------------------------------ robot, tools, programs
def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


class Robot:
    """Serial chain from a URDF (joint origins and axes), with each link's collision mesh when it is an STL."""

    def __init__(self, urdf, tip="tool0"):
        root = ET.parse(urdf).getroot()
        by_child = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            M = np.eye(4)
            M[:3, :3] = _rpy(*rpy)
            M[:3, 3] = xyz
            ax = j.find("axis")
            axis = None if j.get("type") == "fixed" else np.array([float(v) for v in ax.get("xyz").split()])
            by_child[j.find("child").get("link")] = (j.find("parent").get("link"), M, axis)
        chain, link = [], tip
        while link in by_child:
            p, M, axis = by_child[link]
            chain.append((link, M, axis))
            link = p
        self.base = link
        self.chain = chain[::-1]
        self.meshes = {}
        for ln in root.findall("link"):
            col = ln.find("collision")
            if col is None:
                continue
            g = col.find("geometry/mesh")
            if g is None:
                continue
            fn = g.get("filename", "")
            if fn.startswith("package://cells/"):
                path = Path(urdf).parent / fn[len("package://cells/"):]
            else:
                path = Path(urdf).parent / fn
            o = col.find("origin")
            M = np.eye(4)
            if o is not None:
                M[:3, :3] = _rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()])
                M[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
            if path.suffix.lower() == ".stl" and path.exists():
                T = load_stl(path) * 1000.0                      # URDF meshes in m
                T = T @ M[:3, :3].T + M[:3, 3] * 1000.0
                self.meshes[ln.get("name")] = T

    def fk_links(self, Q):
        """{link: (n,4,4)} for every link on the chain, metres, joint rows Q (n, dof) radians."""
        Q = np.atleast_2d(Q)
        n = len(Q)
        T = np.repeat(np.eye(4)[None], n, axis=0)
        out = {self.base: T.copy()}
        j = 0
        for link, M, axis in self.chain:
            T = T @ M[None]
            if axis is not None:
                k = axis / np.linalg.norm(axis)
                K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                s, c = np.sin(Q[:, j])[:, None, None], np.cos(Q[:, j])[:, None, None]
                R = np.repeat(np.eye(4)[None], n, axis=0)
                R[:, :3, :3] = np.eye(3)[None] + s * K[None] + (1 - c) * (K @ K)[None]
                T = T @ R
                j += 1
            out[link] = T
        return out


def spindle_dims(key, path=None):
    path = Path(path) if path else REPO / "python/src/lithocam/studio/spindles.py"
    txt = path.read_text(encoding="utf-8")
    m = re.search(r'"{}": Spindle\((.*?)\),\n'.format(re.escape(key)), txt, re.S)
    if not m:
        raise SystemExit("spindle preset {} not found in {}".format(key, path))
    d = {k: float(v) for k, v in re.findall(r"(plate_thickness|plate_diameter|body_diameter|body_length|nose_diameter|"
                                            r"nose_length)=([0-9.]+)", m.group(1))}
    if len(d) != 6:
        raise SystemExit("spindle preset {}: sizes not all read".format(key))
    return d


def load_tools(csv_path):
    rows = [ln for ln in Path(csv_path).read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    return {r["id"]: r for r in csv.DictReader(rows)}


def cutter_of(row):
    """(ball, r, cutting length along the axis from the tip)."""
    D, fl, so = float(row["diameter"]), float(row["flute_length"]), float(row["stickout"])
    return row["kind"] == "ball_end_mill", D / 2, min(fl, so)


def body_stack(row, ext_text, projection, sp):
    """Rigid bodies [(name, class, r, t0, t1)] along the tool axis (t from the tip), and the stack length."""
    fl, sd, so = float(row["flute_length"]), float(row["shank_diameter"]), float(row["stickout"])
    out = []
    if so > fl:
        out.append(("shank", "shank", sd / 2, fl, so))
    t = so
    segs = []
    for part in str(ext_text or "").replace("\n", ";").split(";"):
        if part.strip():
            dd, ln = (float(x) for x in part.split(","))
            segs.append((dd, ln))
    if segs and abs(sum(ln for _, ln in segs) - projection) > 0.01:
        raise SystemExit("extension segments do not add up to the projection")
    for i, (dd, ln) in enumerate(segs):
        out.append(("extension{}".format(i + 1), "holder", dd / 2, t, t + ln))
        t += ln
    t = so + projection
    for nm, cls, dk, lk in (("nose", "holder", "nose_diameter", "nose_length"),
                            ("spindle body", "spindle", "body_diameter", "body_length"),
                            ("plate", "spindle", "plate_diameter", "plate_thickness")):
        out.append((nm, cls, sp[dk] / 2, t, t + sp[lk]))
        t += sp[lk]
    return out, t


class Result:
    """A posted result (.lcr.npz): samples, segments, poses in the part frame (mm)."""

    def __init__(self, path, station, robot):
        z = np.load(path, allow_pickle=False)
        self.q, self.feed, self.ok = z["q"], z["feed"].astype(bool), z["ok"].astype(bool)
        self.e1, self.seg_end, self.offs = z["e1"], z["seg_end"], z["tcp_offset"]
        self.tcp = z["tcp"] if "tcp" in z.files else None
        self.h = json.loads(bytes(z["header"]).decode())
        self.prog = self.h.get("program")
        self.st = station
        self.robot = robot
        self.work = np.array(station["work_xyz"], float) * 1000.0
        if any(abs(v) > 1e-12 for v in station.get("work_rpy", [0, 0, 0])):
            raise SystemExit("work_rpy not zero: not handled")
        self.segs = []
        a = 0
        for k, seg in enumerate(self.h["segments"]):
            b = int(self.seg_end[k])
            self.segs.append((a, b, seg, np.asarray(self.offs[k], float)))
            a = b
        self.steps = [s for p in station["programs"] if p["name"] == self.prog for s in p["steps"]]

    def poses(self, idx):
        """Tip (n,3), axis tip -> flange (n,3) in the part frame, links {name: (n,4,4) part frame, mm}, FK residual
        against the posted TCP (mm)."""
        idx = np.asarray(idx)
        L = self.robot.fk_links(self.q[idx])
        T0 = L["tool0"]
        segk = np.searchsorted(self.seg_end, idx, side="right")
        off = self.offs[segk]
        T = T0 @ off
        e1 = np.array(self.e1[idx], float)
        yaw = np.array([float(self.h["segments"][k].get("yaw", 0.0)) for k in segk])
        e1 = np.where(np.isfinite(e1), e1, yaw)
        c, s = np.cos(-e1), np.sin(-e1)
        Rz = np.zeros((len(idx), 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
        tip = np.einsum("nij,nj->ni", Rz, T[:, :3, 3] * 1000.0 - self.work)
        axis = np.einsum("nij,nj->ni", Rz, -T[:, :3, 2])
        res = np.nan
        if self.tcp is not None:
            res = float(np.abs(T[:, :3, 3] - self.tcp[idx]).max() * 1000.0)
        W = np.repeat(np.eye(4)[None], len(idx), 0)
        W[:, :3, :3] = Rz
        W[:, :3, 3] = -np.einsum("nij,j->ni", Rz, self.work)
        links = {}
        for nm, TL in L.items():
            M = TL.copy()
            M[:, :3, 3] *= 1000.0
            links[nm] = W @ M
        return tip, axis, links, res


def rough_from_result(res, tools, rough_tol_unused=None):
    """Credited solids of the posted cutting moves of a Rough result, axis from the posted poses."""
    A, B, U, R, Ls, BL = [], [], [], [], [], []
    stats = {"moves": 0, "credited": 0, "axis_delta_max": 0.0, "refused_axis_turn": 0}
    for a, b, seg, off in res.segs:
        tid = str(seg.get("tool") or "")
        if not tid or seg.get("link") or b - a < 2:
            continue
        cut = res.feed[a:b] & res.ok[a:b]
        mv = np.nonzero(cut[:-1] & cut[1:])[0] + a
        if not len(mv):
            continue
        ball, r, L = cutter_of(tools[tid])
        idx = np.unique(np.r_[mv, mv + 1])
        tip, ax, _, _ = res.poses(idx)
        pos = {int(i): k for k, i in enumerate(idx)}
        i0 = np.array([pos[int(i)] for i in mv])
        i1 = np.array([pos[int(i) + 1] for i in mv])
        delta = _norm(ax[i0] - ax[i1])
        stats["moves"] += len(mv)
        stats["axis_delta_max"] = max(stats["axis_delta_max"], float(delta.max()))
        rr = r - L * delta
        ok = rr > 0
        stats["refused_axis_turn"] += int((~ok).sum())
        # shrunk cutter: radius r - L delta, t in [r delta, L - r delta]; a ball tool is credited as its cylinder
        t0 = np.where(ball, r, 0.0) + r * delta
        t1 = L - r * delta
        ok &= t1 > t0
        u = ax[i0][ok]
        A.append(tip[i0][ok] + t0[ok, None] * u)
        B.append(tip[i1][ok] + t0[ok, None] * u)
        U.append(u)
        R.append(rr[ok])
        Ls.append((t1 - t0)[ok])
        BL.append(np.zeros(int(ok.sum()), bool))
        stats["credited"] += int(ok.sum())
    cat = (lambda x, s: np.concatenate(x) if x else np.zeros(s))
    return Solids(cat(A, (0, 3)), cat(B, (0, 3)), cat(U, (0, 3)), cat(R, 0), cat(Ls, 0), cat(BL, 0).astype(bool)), stats


def rough_from_record(rec, tools, blank_centroid):
    """Credited solids of a roughing record's posted pieces; axis per setup = normal of the plane of its pieces."""
    tool = tools[str(rec["chain"]["tool"])]
    ball, r, L = cutter_of(tool)
    A, B, U = [], [], []
    stats = {"setups": {}, "pieces": 0, "credited": 0, "axis_source": "tips: normal of the posted pieces' plane, "
             "ASSUMED to be the tool axis (the record holds no pose)"}
    for k, e in sorted((rec.get("cuts") or {}).items(), key=lambda kv: int(kv[0])):
        P = np.asarray(e.get("posted") or [], float).reshape(-1, 6)
        row = {"posted": len(P), "drop": len(e.get("drop") or []), "credited": 0}
        stats["pieces"] += len(P)
        if row["drop"]:
            row["refused"] = "dropped runs: no credit for this setup"
            stats["setups"][k] = row
            continue
        a, b = P[:, :3], P[:, 3:]
        d = b - a
        ln = _norm(d)
        m = ln > 1e-6
        if m.sum() < 2:
            row["refused"] = "fewer than two pieces of length"
            stats["setups"][k] = row
            continue
        D = d[m] / ln[m, None]
        _, sv, vt = np.linalg.svd(D, full_matrices=True)
        sv = np.r_[sv, np.zeros(3 - len(sv))]
        u = vt[2]
        row["singular"] = [float(x) for x in sv]
        if sv[1] < 0.05 * sv[0]:
            row["refused"] = "pieces along one direction: the plane is not defined"
            stats["setups"][k] = row
            continue
        mid = (a + b) / 2
        if float((mid.mean(0) - blank_centroid) @ u) < 0:
            u = -u
        ax_step = np.abs(d @ u)
        row["axis"] = [float(x) for x in u]
        row["axial_step_max_mm"] = float(ax_step.max())
        lv = mid @ u
        row["first_piece_level_rank"] = float((lv > lv[0] + 1e-6).mean())   # 0: the first piece is the top level
        A.append(a)
        B.append(b)
        U.append(np.repeat(u[None], len(a), 0))
        row["credited"] = len(a)
        stats["credited"] += len(a)
        stats["setups"][k] = row
    cat = (lambda x: np.concatenate(x) if x else np.zeros((0, 3)))
    a, b, u = cat(A), cat(B), cat(U)
    stats["tool"] = {"id": str(rec["chain"]["tool"]), "ball": bool(ball), "r": r, "cutting_length": L}
    return Solids(a, b, u, r, L, ball), stats


# ------------------------------------------------------------------ the check
def program_bodies(res, tools, sp):
    """Per segment: rigid bodies, cutter, sample range. Segments with no tool: the spindle alone, from the flange."""
    out = []
    for k, (a, b, seg, off) in enumerate(res.segs):
        tid = str(seg.get("tool") or "")
        tcpz = off[2, 3] * 1000.0
        if not tid:
            if abs(tcpz) > 1e-9 or abs(off[0, 3]) > 1e-9 or abs(off[1, 3]) > 1e-9:
                raise SystemExit("segment {}: no tool but a TCP offset".format(k))
            L = sp["nose_length"] + sp["body_length"] + sp["plate_thickness"]
            stack = [("nose", "holder", sp["nose_diameter"] / 2, 0.0, sp["nose_length"]),
                     ("spindle body", "spindle", sp["body_diameter"] / 2, sp["nose_length"],
                      sp["nose_length"] + sp["body_length"]),
                     ("plate", "spindle", sp["plate_diameter"] / 2, L - sp["plate_thickness"], L)]
            out.append({"seg": k, "a": a, "b": b, "tool": "", "stack": stack, "cutter": None, "flange_shift": L,
                        "link": bool(seg.get("link"))})
            continue
        # a cut or a link carries the tool of its step: the extension is the step's own
        si = int(seg["step"])
        p = dict((res.steps[si].get("params") or {}) if si < len(res.steps) else {})
        ext = str(p.get("extension", "") or "")
        proj = float((res.st.get("tool_extensions") or {}).get(tid, 0.0)) if ext.strip() else 0.0
        stack, total = body_stack(tools[tid], ext, proj, sp)
        if abs(total - tcpz) > 0.01 or abs(off[0, 3]) > 1e-9 or abs(off[1, 3]) > 1e-9:
            raise SystemExit("segment {}: TCP offset {:.3f} mm differs from the stack length {:.3f} mm".format(
                k, tcpz, total))
        out.append({"seg": k, "a": a, "b": b, "tool": tid, "stack": stack, "cutter": cutter_of(tools[tid]),
                    "flange_shift": 0.0, "link": bool(seg.get("link"))})
    return out


def sphere_cover(T, vox=60.0, step=5.0):
    """Spheres (centres (k,3), radii (k,)) that cover a triangle mesh (link frame): points on every triangle no
    farther than `step` apart (a barycentric grid; every point of a triangle lies within step of one), grouped by
    voxel; radius = farthest grid point of the voxel from its centre + step."""
    e = _norm(T[:, [1, 2, 0]] - T).max(1)
    ns = np.maximum(np.ceil(e / step).astype(int), 1)
    pts = []
    for nsub in np.unique(ns):
        sel = np.nonzero(ns == nsub)[0]
        ij = np.array([(i, j) for i in range(nsub + 1) for j in range(nsub + 1 - i)], float) / nsub
        w = np.c_[1 - ij.sum(1), ij]
        pts.append(np.einsum("kj,mjd->mkd", w, T[sel]).reshape(-1, 3))
    P = np.concatenate(pts)
    u, inv = np.unique(_key(np.floor(P / vox).astype(np.int64)), return_inverse=True)
    lo = np.full((len(u), 3), np.inf)
    hi = np.full((len(u), 3), -np.inf)
    np.minimum.at(lo, inv, P)
    np.maximum.at(hi, inv, P)
    cen = (lo + hi) / 2
    rad = np.zeros(len(u))
    np.maximum.at(rad, inv, _norm(P - cen[inv]))
    return cen, rad + step


def cyl_box(tip, u, r, t0, t1):
    e0, e1 = tip + t0 * u, tip + t1 * u
    return np.minimum(e0, e1) - r, np.maximum(e0, e1) + r


def near_mask_from(points_by_radius, reach, region_lo, region_hi):
    """Boolean voxel mask (NEAR_VOX) of the points within radius + reach of any axis point: per radius a box
    dilation of the voxels holding the points (conservative). points_by_radius: {radius: [voxel index arrays]}.
    Returns a function of centres."""
    n = np.ceil((region_hi - region_lo) / NEAR_VOX).astype(int) + 1
    M = np.zeros(tuple(n), bool)
    for rad, Is in points_by_radius.items():
        if not Is:
            continue
        I = np.unique(np.concatenate(Is), axis=0)
        k = int(math.ceil((rad + reach) / NEAR_VOX)) + 1
        I = np.clip(I, -k, n - 1 + k)
        G = np.zeros(tuple(n + 2 * k), bool)
        G[tuple((I + k).T)] = True
        for ax in range(3):                                  # separable box dilation by k voxels
            N = G.shape[ax]
            c = np.cumsum(G, axis=ax, dtype=np.int32)
            zshape = list(G.shape)
            zshape[ax] = 1
            c = np.concatenate([np.zeros(zshape, np.int32), c], axis=ax)     # c[j] = count of G[0..j-1]
            ar = np.arange(N)
            G = (np.take(c, np.minimum(ar + k + 1, N), axis=ax) - np.take(c, np.maximum(ar - k, 0), axis=ax)) > 0
        M |= G[k:k + n[0], k:k + n[1], k:k + n[2]]

    def f(C):
        I = np.floor((np.asarray(C) - region_lo) / NEAR_VOX).astype(np.int64)
        ok = np.all((I >= 0) & (I < n), 1)
        out = np.zeros(len(C), bool)
        out[ok] = M[tuple(I[ok].T)]
        return out
    f.mask = M
    return f


def run_check(blank_tris, part_tris, solids, samples, clearance, allowance, tol, rough_tol, arm_meshes=None,
              log=print):
    """samples: dict of arrays: idx (n,), tip (n,3), axis (n,3), cut (n,) bool, group (n,) int, groups: list of
    {"stack": [...], "cutter": (ball, r, L) or None}, links: {name: (n,4,4)} (optional, for the arm).
    Returns the report dict and per-sample arrays."""
    t0 = time.perf_counter()
    reach = clearance + REPORT_MARGIN
    blank = Mesh(blank_tris)
    idx, tip, axis = samples["idx"], samples["tip"], samples["axis"]
    grp, groups = samples["group"], samples["groups"]
    n = len(idx)
    # axis points of every body and cutter (every NEAR_VOX mm), as voxels per radius, for the near mask
    rlo = blank.lo - ROOT
    rhi = blank.hi + ROOT
    pts = {}

    def vox(rad, P):
        I = np.unique(np.floor((P - rlo) / NEAR_VOX).astype(np.int64), axis=0)
        pts.setdefault(round(rad, 3), []).append(I)
    for gi, g in enumerate(groups):
        m = np.nonzero(grp == gi)[0]
        if not len(m):
            continue
        parts = [(r, t0_, t1_) for _, _, r, t0_, t1_ in g["stack"]]
        if g["cutter"] is not None:
            parts.append((g["cutter"][1], 0.0, g["cutter"][2]))
        for r, a_, b_ in parts:
            ts = np.linspace(a_, b_, max(2, int(math.ceil((b_ - a_) / NEAR_VOX)) + 1))
            for c0 in range(0, len(m), 20000):
                mm = m[c0:c0 + 20000]
                vox(r + NEAR_VOX / 2, (tip[mm][:, None, :] + axis[mm][:, None, :] * ts[None, :, None]).reshape(-1, 3))
    arm_sph = {}
    for nm, T in (arm_meshes or {}).items():
        cov = sphere_cover(T)
        arm_sph[nm] = cov
        Lk = samples["links"][nm]
        for cc_, rr_ in zip(*cov):
            P = np.einsum("nij,j->ni", Lk[:, :3, :3], cc_) + Lk[:, :3, 3]
            far = np.any((P < blank.lo - rr_ - reach) | (P > blank.hi + rr_ + reach), 1)
            if (~far).any():
                vox(math.ceil(rr_ / ROOT) * ROOT, P[~far])          # radius classes of 16 mm
    near = near_mask_from(pts, reach, rlo, rhi)
    # roots: 16 mm cells over the blank's box that hold a near voxel
    nr = np.ceil((rhi - rlo) / ROOT).astype(int)
    g = np.stack(np.meshgrid(*[np.arange(k) for k in nr], indexing="ij"), -1).reshape(-1, 3)
    M = near.mask
    f = int(ROOT / NEAR_VOX)
    Mp = np.zeros(tuple(nr * f), bool)
    s0 = [min(Mp.shape[i], M.shape[i]) for i in range(3)]
    Mp[:s0[0], :s0[1], :s0[2]] = M[:s0[0], :s0[1], :s0[2]]
    R = Mp.reshape(nr[0], f, nr[1], f, nr[2], f).any((1, 3, 5)).reshape(-1)
    roots = rlo + (g[R] + 0.5) * ROOT
    roots = roots[np.all((roots + ROOT / 2 > blank.lo) & (roots - ROOT / 2 < blank.hi), 1)]
    log("roots {} of {} (near a body, over the blank)".format(len(roots), int(np.prod(nr))))
    # stone cells: 16 mm roots down to 4 mm everywhere near a body; then to LEAF only the 4 mm MAYBE cells that some
    # body (lower bound under the reach) or some cutter (lower bound under 0) may come near
    cells4, ostats = classify(blank, solids, roots, rough_tol, root=ROOT, leaf=NEAR_VOX, log=log)
    acap = reach + ROOT * SQ3 / 2 + 1.0               # past this from a link no cell (h <= ROOT half diagonal) counts

    def body_queries():
        for gi, gg in enumerate(groups):
            m = np.nonzero(grp == gi)[0]
            for nm, cls, r, t0_, t1_ in gg["stack"]:
                for c0 in range(0, len(m), 4000):
                    mm = m[c0:c0 + 4000]
                    T, U = tip[mm], axis[mm]
                    lo, hi = cyl_box(T, U, r, t0_, t1_)

                    def fn(q, X, T=T, U=U, r=r, t0_=t0_, t1_=t1_):
                        return sd_cyl(X - T[q], U[q], r, t0_, t1_)
                    yield mm, lo, hi, fn, nm, cls
        for nm, Tm in (arm_meshes or {}).items():
            scen, srad = arm_sph[nm]
            lm = arm_mesh_of[nm]
            Lk = samples["links"][nm]
            Wall = np.einsum("nij,sj->nsi", Lk[:, :3, :3], scen) + Lk[:, None, :3, 3]        # sphere centres
            lo_all = (Wall - srad[None, :, None]).min(1)
            hi_all = (Wall + srad[None, :, None]).max(1)
            cand = np.nonzero(~np.any((hi_all < blank.lo - reach) | (lo_all > blank.hi + reach), 1))[0]
            for c0 in range(0, len(cand), 2000):
                ii = cand[c0:c0 + 2000]
                Ws = Wall[ii]
                Rm, Tt = Lk[ii, :3, :3], Lk[ii, :3, 3]

                def fn(q, X, Rm=Rm, Tt=Tt, Ws=Ws, lm=lm, srad=srad):
                    # a lower bound from the covering spheres; the exact distance to the link triangles (capped at
                    # acap, a lower bound past it) where the spheres come within acap
                    ds = (_norm(X[:, None, :] - Ws[q]) - srad[None]).min(1)
                    d = np.maximum(ds, 0.0)
                    k = np.nonzero(ds < acap)[0]
                    if len(k):
                        Xl = np.einsum("nji,nj->ni", Rm[q[k]], X[k] - Tt[q[k]])
                        dk = np.full(len(k), acap)
                        for k0 in range(0, len(k), 200000):
                            qq, _, dd = lm.dist_pairs(Xl[k0:k0 + 200000], acap)
                            dk[k0:k0 + 200000] = np.minimum(_min_at(len(Xl[k0:k0 + 200000]), qq, dd), acap)
                        d[k] = np.maximum(d[k], dk)
                    return d
                yield ii, lo_all[ii], hi_all[ii], fn, nm, "arm"

    def cutter_queries():
        ci = np.nonzero(samples["cut"])[0]
        for gi, gg in enumerate(groups):
            m = ci[grp[ci] == gi]
            if not len(m) or gg["cutter"] is None:
                continue
            ball, r, L = gg["cutter"]
            for c0 in range(0, len(m), 4000):
                mm = m[c0:c0 + 4000]
                T, U = tip[mm], axis[mm]
                lo, hi = cyl_box(T, U, r, 0.0, L)

                def fn(q, X, T=T, U=U, r=r, L=L, ball=ball):
                    return sd_cutter(X - T[q], U[q], r, L, ball)
                yield mm, lo, hi, fn, (ball, r, L)
    arm_mesh_of = {nm: Mesh(Tm, bin3=16.0, bin2=16.0) for nm, Tm in (arm_meshes or {}).items()}
    index4 = CellIndex(cells4)
    mark = np.zeros(len(cells4), bool)
    for mm, lo, hi, fn, nm, cls in body_queries():
        mark[index4.near_cells(fn, lo, hi, reach)] = True
    for mm, lo, hi, fn, _ in cutter_queries():
        mark[index4.near_cells(fn, lo, hi, 1e-6)] = True
    ref = mark & ~cells4.stone
    log("4 mm cells {} (stone {}), to refine {}, {:.1f} s".format(len(cells4), int(cells4.stone.sum()),
                                                                  int(ref.sum()), time.perf_counter() - t0))
    cellsR, ostats2 = classify(blank, solids, cells4.c[ref], rough_tol, root=NEAR_VOX, leaf=LEAF,
                               root_sign=cells4.sign[ref], log=log)
    cells = Cells.cat([cells4.take(~ref), cellsR])
    ostats = {"coarse": ostats, "refined": ostats2, "refined_4mm_cells": int(ref.sum())}
    log("cells: stone {} maybe {} (leaves {}), {:.1f} s".format(int(cells.stone.sum()), int((~cells.stone).sum()),
                                                                 int(((~cells.stone) & (cells.h < LEAF)).sum()),
                                                                 time.perf_counter() - t0))
    index = CellIndex(cells)
    # (a) rigid bodies and arm links
    body_lower = np.full(n, np.inf)
    body_upper = np.full(n, np.inf)
    body_name = np.full(n, "", dtype=object)
    body_cls = np.full(n, "", dtype=object)
    body_pos = np.full((n, 3), np.nan)
    per_class = {}
    for mm, lo, hi, fn, nm, cls in body_queries():
        lw, up, ag = index.query(fn, lo, hi, reach)
        better = lw < body_lower[mm]
        body_lower[mm[better]] = lw[better]
        body_name[mm[better]] = nm
        body_cls[mm[better]] = cls
        body_pos[mm[better]] = cells.c[ag[better]]
        body_upper[mm] = np.minimum(body_upper[mm], up)
        pc = per_class.setdefault(cls, np.full(n, np.inf))
        pc[mm] = np.minimum(pc[mm], lw)
    log("bodies done, {:.1f} s".format(time.perf_counter() - t0))
    # (b) cutter engagement on cut samples
    cut = samples["cut"]
    eng_flag = np.zeros(n, bool)
    eng_conf = np.zeros(n, bool)
    eng_depth = np.full(n, np.nan)
    eng_pos = np.full((n, 3), np.nan)
    estats = {}
    if part_tris is not None and cut.any():
        part = Mesh(part_tris)
        lim = allowance + tol
        # stone cells near cutters of cut samples
        meet = [np.zeros(0, np.int64)]
        for mm, lo, hi, fn, _ in cutter_queries():
            meet.append(index.near_cells(fn, lo, hi, 1e-6))      # cells that may meet a cutter
        sel = np.unique(np.concatenate(meet))
        ci = np.nonzero(cut)[0]
        # STONE cells: halve those that straddle the excess level until LEAF
        Cc, Hc, Sc, Ec = [], [], [], []
        X, H = cells.c[sel], cells.h[sel]
        isst, cert = cells.stone[sel], cells.certain[sel]
        while len(X):
            sd = np.empty(len(X))
            for hv in np.unique(H):                               # one cap per cell size: few bins per point
                k = H == hv
                sd[k] = signed_dist(part, X[k], hv + lim + 1.0)
            keep = sd + H > lim                                   # may hold excess stone
            whole = keep & (sd - H > lim)
            leafish = (H <= LEAF * SQ3 / 2 + 1e-9) | ~isst
            done = keep & (whole | leafish)
            Cc.append(X[done])
            Hc.append(H[done])
            Sc.append(sd[done])
            Ec.append((isst[done] & (sd[done] > lim)) | (cert[done] & ~isst[done] & (sd[done] > lim)))
            go = keep & ~done
            off = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
            X = (X[go][:, None, :] + off[None] * (H[go][:, None, None] / SQ3 / 2)).reshape(-1, 3)
            H = np.repeat(H[go] / 2, 8)
            isst = np.repeat(isst[go], 8)
            cert = np.repeat(cert[go], 8)
        Xc = Cells(np.concatenate(Cc) if Cc else np.zeros((0, 3)), np.concatenate(Hc) if Hc else np.zeros(0),
                   np.zeros(sum(len(x) for x in Cc), bool), np.concatenate(Ec) if Ec else np.zeros(0, bool))
        Xsd = np.concatenate(Sc) if Sc else np.zeros(0)
        estats = {"excess_cells": len(Xc), "excess_cells_proven": int(Xc.certain.sum())}
        log("excess cells {} (proven {}), {:.1f} s".format(len(Xc), int(Xc.certain.sum()), time.perf_counter() - t0))
        if len(Xc):
            xi = CellIndex(Xc)
            for gi, gg in enumerate(groups):
                m = ci[grp[ci] == gi]
                if not len(m) or gg["cutter"] is None:
                    continue
                ball, r, L = gg["cutter"]
                for c0 in range(0, len(m), 4000):
                    mm = m[c0:c0 + 4000]
                    T, U = tip[mm], axis[mm]
                    lo, hi = cyl_box(T, U, r, 0.0, L)
                    got = _engage(xi, Xsd, T, U, r, L, ball, lo, hi)
                    eng_flag[mm], eng_conf[mm], eng_depth[mm] = got[0], got[1], got[2]
                    eng_pos[mm] = got[3]
    log("engagement done, {:.1f} s".format(time.perf_counter() - t0))
    flag = body_lower < clearance
    conf = body_upper < clearance
    rep = {"clearance_mm": clearance, "allowance_mm": allowance, "tol_mm": tol, "rough_tol_mm": rough_tol,
           "reach_mm": reach, "leaf_mm": LEAF, "sampling_bound_mm": LEAF * SQ3 / 2,
           "octree": ostats, "cells": {"stone": int(cells.stone.sum()), "maybe": int((~cells.stone).sum())},
           "samples": int(n), "cut_samples": int(cut.sum()),
           "body_flagged": int(flag.sum()), "body_flagged_confirmed": int(conf.sum()),
           "body_flagged_cut": int((flag & cut).sum()), "body_flagged_by_class": {},
           "engagement_flagged": int(eng_flag.sum()), "engagement_confirmed": int(eng_conf.sum()),
           "engagement": estats, "seconds": round(time.perf_counter() - t0, 1)}
    for k, v in per_class.items():
        rep["body_flagged_by_class"][k] = int((v < clearance).sum())
    arrays = {"idx": idx, "body_lower": body_lower, "body_upper": body_upper, "body_name": body_name.astype(str),
              "body_class": body_cls.astype(str), "body_pos": body_pos, "cut": cut, "eng_flag": eng_flag,
              "eng_confirmed": eng_conf, "eng_depth": eng_depth, "eng_pos": eng_pos, "tip": tip}
    for k, v in per_class.items():
        arrays["lower_" + k] = v
    rep["worst_body"] = _worst(arrays, "body_lower", clearance, 12)
    rep["worst_engagement"] = _worst_eng(arrays, 12)
    return rep, arrays, cells


def _engage(xi, Xsd, T, U, r, L, ball, lo, hi):
    """Per cutter: any excess cell meeting it; proven; deepest signed part distance; its position."""
    m = len(T)
    flag = np.zeros(m, bool)
    conf = np.zeros(m, bool)
    depth = np.full(m, np.nan)
    pos = np.full((m, 3), np.nan)

    def dist_fn(q, X):
        return sd_cutter(X - T[q], U[q], r, L, ball)
    # reuse the index walk: lower bound < 0 + cell radius means the cell may meet the cutter
    _, _, _ = None, None, None
    cap = float(xi.srad.max()) + 1.0
    i0 = np.floor((lo - cap) / xi.SUP).astype(np.int64)
    i1 = np.floor((hi + cap) / xi.SUP).astype(np.int64)
    qi, bins = _expand_boxes(i0, i1)
    q, sid = xi.sbk.pairs(_key(bins))
    q = qi[q]
    if not len(q):
        return flag, conf, depth, pos
    k = dist_fn(q, xi.scen[sid]) <= xi.srad[sid]
    q, sid = q[k], sid[k]
    qq, idx = xi._expand(xi.sstart, sid)
    q, fid = q[qq], xi.sorder[idx]
    k = dist_fn(q, xi.fcen[fid]) <= xi.frad[fid]
    q, fid = q[k], fid[k]
    qq, idx = xi._expand(xi.fstart, fid)
    q, cc = q[qq], xi.order[idx]
    d = dist_fn(q, xi.cells.c[cc])
    meet = d <= xi.cells.h[cc]
    q, cc, d = q[meet], cc[meet], d[meet]
    flag[np.unique(q)] = True
    pr = xi.cells.certain[cc] & (d <= 0)
    conf[np.unique(q[pr])] = True
    # depth: confirmed: the largest signed part distance of a proven stone point inside the cutter (a lower bound of
    # the excess, capped at h + allowance + tol + 1); else the upper bound of a cell that may meet it
    sd = np.where(pr, Xsd[cc] + 1e6, Xsd[cc] + xi.cells.h[cc])
    o = np.lexsort((-sd, q))
    qs, first = np.unique(q[o], return_index=True)
    depth[qs] = np.where(sd[o][first] > 1e5, sd[o][first] - 1e6, sd[o][first])
    pos[qs] = xi.cells.c[cc[o][first]]
    return flag, conf, depth, pos


def signed_dist(mesh, P, cap):
    """Signed distance to a closed mesh: exact where a triangle lies within cap, else +-cap; unknown sign: +cap
    (counted as outside, so as possible excess)."""
    cap = np.broadcast_to(np.asarray(cap, float), (len(P),))
    d = np.full(len(P), np.inf)
    for c0 in range(0, len(P), 20000):
        Q = P[c0:c0 + 20000]
        cc = float(cap[c0:c0 + 20000].max())
        q, _, dd = mesh.dist_pairs(Q, cc)
        d[c0:c0 + 20000] = _min_at(len(Q), q, dd)
    d = np.minimum(d, cap)
    s = mesh.sign(P)
    return np.where(s < 0, -d, np.where(s > 0, d, cap))


def _worst(A, key, clearance, k):
    v = A[key]
    o = np.argsort(v)[:k]
    out = []
    for i in o:
        if not np.isfinite(v[i]) or v[i] >= clearance:
            break
        out.append({"sample": int(A["idx"][i]), "body": str(A["body_name"][i]), "class": str(A["body_class"][i]),
                    "lower_mm": round(float(v[i]), 3), "upper_mm": None if not np.isfinite(A["body_upper"][i])
                    else round(float(A["body_upper"][i]), 3), "cut": bool(A["cut"][i]),
                    "stone_at_mm": [round(float(x), 2) for x in A["body_pos"][i]],
                    "tip_mm": [round(float(x), 2) for x in A["tip"][i]]})
    return out


def _worst_eng(A, k):
    v = np.where(A["eng_flag"], A["eng_depth"], -np.inf)
    o = np.argsort(-v)[:k]
    out = []
    for i in o:
        if not A["eng_flag"][i]:
            break
        out.append({"sample": int(A["idx"][i]), "excess_depth_mm": round(float(A["eng_depth"][i]), 3),
                    "confirmed": bool(A["eng_confirmed"][i]), "stone_at_mm": [round(float(x), 2) for x in
                                                                               A["eng_pos"][i]],
                    "tip_mm": [round(float(x), 2) for x in A["tip"][i]]})
    return out


# ------------------------------------------------------------------ picture (numpy raster, zlib PNG)
_DIG = {"0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
        "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001001001",
        "8": "111101111101111", "9": "111101111001111", "-": "000000111000000", ".": "000000000000010",
        " ": "000000000000000", "a": "000111101111101", "e": "000111111100111", "b": "100111101101111",
        "x": "000101010101101", "y": "000101111001111", "z": "000111010100111"}


def _text(img, x, y, s, col, sc=2):
    for ch in s:
        g = _DIG.get(ch, _DIG[" "])
        for k, bit in enumerate(g):
            if bit == "1":
                r, c = divmod(k, 3)
                img[y + r * sc:y + (r + 1) * sc, x + c * sc:x + (c + 1) * sc] = col
        x += 4 * sc


def write_png(path, img):
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[i].astype(np.uint8).tobytes() for i in range(h))

    def chunk(t, d):
        import struct
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    import struct
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def picture(path, part_tris, rep, arrays, size=520):
    """Three views (x-z front, y-z side, x-y top) of the part (grey, density of its vertices) with the worst body
    cases (red: shank, orange: holder, magenta: spindle, blue: arm) and the worst engagements (green), numbered as in
    the JSON lists (body 1.., engagement e1..)."""
    V = part_tris.reshape(-1, 3)
    lo, hi = V.min(0) - 40, V.max(0) + 40
    views = [(0, 2, "xz"), (1, 2, "yz"), (0, 1, "xy")]
    W = size
    img = np.full((W + 30, 3 * W, 3), 255, np.uint8)
    cols = {"shank": (220, 20, 20), "holder": (240, 140, 0), "spindle": (200, 0, 200), "arm": (30, 60, 220)}
    for vi, (i, j, nm) in enumerate(views):
        sc = (W - 20) / max(hi[i] - lo[i], hi[j] - lo[j])

        def px(P):
            return (10 + (P[:, i] - lo[i]) * sc + vi * W).astype(int), (W - 10 - (P[:, j] - lo[j]) * sc).astype(int)
        x, y = px(V)
        ok = (x >= vi * W) & (x < (vi + 1) * W) & (y >= 0) & (y < W)
        dens = np.zeros((W, 3 * W))
        np.add.at(dens, (y[ok], x[ok]), 1.0)
        g = (dens > 0)
        img[:W][g] = (np.clip(200 - 30 * np.log1p(dens[g]), 90, 200)[:, None]).astype(np.uint8)
        _text(img, vi * W + 8, W + 6, nm, (0, 0, 0), 3)

        def mark(P, col, label):
            xx, yy = px(np.asarray(P, float)[None])
            xx, yy = int(xx[0]), int(yy[0])
            for t in range(-7, 8):
                for (a, b) in ((xx + t, yy + t), (xx + t, yy - t)):
                    if 0 <= b < W and vi * W <= a < (vi + 1) * W:
                        img[max(b - 1, 0):b + 1, max(a - 1, 0):a + 1] = col
            _text(img, min(xx + 8, (vi + 1) * W - 30), max(yy - 14, 0), label, col, 2)
        for k, w in enumerate(rep.get("worst_body") or []):
            mark(w["stone_at_mm"], cols.get(w["class"], (0, 0, 0)), str(k + 1))
        for k, w in enumerate(rep.get("worst_engagement") or []):
            mark(w["stone_at_mm"], (0, 150, 0), "e" + str(k + 1))
    write_png(path, img)


# ------------------------------------------------------------------ command line
def samples_of(res, tools, sp, sel=None, with_links=True, cut_only=False):
    groups, gidx = [], {}
    keep = np.nonzero(res.ok)[0]
    if sel is not None:
        keep = keep[(keep >= sel[0]) & (keep < sel[1])]
    segs = program_bodies(res, tools, sp)
    grp = np.full(len(res.q), -1)
    for s in segs:
        key = (s["tool"], tuple(s["stack"]), s["cutter"], s["flange_shift"])
        if key not in gidx:
            gidx[key] = len(groups)
            groups.append({"stack": s["stack"], "cutter": s["cutter"], "tool": s["tool"],
                           "flange_shift": s["flange_shift"]})
        grp[s["a"]:s["b"]] = gidx[key]
    keep = keep[grp[keep] >= 0]
    if cut_only:
        keep = keep[res.feed[keep] & np.array([groups[x]["cutter"] is not None for x in grp[keep]], bool)]
    tips, axes, links, resid = [], [], {}, 0.0
    for c0 in range(0, len(keep), 20000):
        tp, ax, ln, rs = res.poses(keep[c0:c0 + 20000])
        tips.append(tp)
        axes.append(ax)
        resid = max(resid, rs) if np.isfinite(rs) else resid
        if with_links:
            for k, v in ln.items():
                links.setdefault(k, []).append(v)
    tip, axis = np.concatenate(tips), np.concatenate(axes)
    g = grp[keep]
    for gi, gg in enumerate(groups):
        if gg["flange_shift"]:
            m = g == gi                                # no tool: the spindle measured from the flange
            tip[m] = tip[m] - axis[m] * gg["flange_shift"]
    cut = res.feed[keep] & np.array([groups[x]["cutter"] is not None for x in g])
    for k in list(links):
        links[k] = np.concatenate(links[k])
    return {"idx": keep, "tip": tip, "axis": axis, "group": g, "groups": groups, "cut": cut, "links": links,
            "fk_residual_mm": resid}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--station", required=True)
    ap.add_argument("--blank", required=True)
    ap.add_argument("--part", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rough", help="posted Rough result (.lcr.npz): axis from the posted poses")
    g.add_argument("--rough-record", help="roughing record JSON (tips only); needs --record-axis tips")
    ap.add_argument("--record-axis", choices=["tips"])
    ap.add_argument("--program", required=True, help="posted Finish or Detail result (.lcr.npz)")
    ap.add_argument("--clearance", type=float, required=True)
    ap.add_argument("--allowance", type=float, required=True)
    ap.add_argument("--tol", type=float, required=True)
    ap.add_argument("--rough-tol", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--png")
    ap.add_argument("--no-arm", action="store_true")
    ap.add_argument("--cut-only", action="store_true", help="only the cut samples (feed, a tool in the collet)")
    ap.add_argument("--samples", help="a:b, sample index range of the program (default all)")
    ap.add_argument("--urdf", help="default: cells/<robot>.urdf of this repository")
    ap.add_argument("--spindles", help="default: python/src/lithocam/studio/spindles.py of this repository")
    a = ap.parse_args(argv)
    if a.rough_record and a.record_axis != "tips":
        ap.error("--rough-record needs --record-axis tips (the record holds no pose)")
    t0 = time.perf_counter()

    def log(s):
        print("[{:7.1f} s] {}".format(time.perf_counter() - t0, s), flush=True)
    st = json.loads(Path(a.station).read_text(encoding="utf-8"))
    robot = Robot(a.urdf or REPO / "cells" / "{}.urdf".format(st["robot"]))
    tools = load_tools(st["tool_library"])
    sp = spindle_dims(st["spindle"], a.spindles)
    blank_tris = load_stl(a.blank)
    part_tris = load_stl(a.part)
    V = blank_tris.reshape(-1, 3)
    if a.rough:
        rres = Result(a.rough, st, robot)
        solids, rstats = rough_from_result(rres, tools)
        rstats["axis_source"] = "posted poses (forward kinematics of the posted joints)"
    else:
        rec = json.loads(Path(a.rough_record).read_text(encoding="utf-8"))
        solids, rstats = rough_from_record(rec, tools, (V.min(0) + V.max(0)) / 2)
    log("credited solids {}".format(len(solids)))
    res = Result(a.program, st, robot)
    sel = tuple(int(x) for x in a.samples.split(":")) if a.samples else None
    S = samples_of(res, tools, sp, sel, with_links=not a.no_arm, cut_only=a.cut_only)
    log("program {}: {} posted samples, {} cut, FK residual {:.2e} mm".format(res.prog, len(S["idx"]),
                                                                             int(S["cut"].sum()),
                                                                             S["fk_residual_mm"]))
    arm = None
    if not a.no_arm:
        arm = {k: v for k, v in robot.meshes.items() if k in S["links"]}
    rep, arrays, _ = run_check(blank_tris, part_tris, solids, S, a.clearance, a.allowance, a.tol, a.rough_tol, arm,
                               log=log)
    rep.update({"station": a.station, "blank": a.blank, "part": a.part, "rough_input": a.rough or a.rough_record,
                "rough_axis_source": rstats.get("axis_source"), "rough_stats": rstats, "program": a.program,
                "program_name": res.prog, "fk_residual_mm": S["fk_residual_mm"], "credited_solids": len(solids),
                "independent": "imports nothing from lithocam"})
    Path(a.out).write_text(json.dumps(rep, indent=1))
    np.savez_compressed(str(Path(a.out).with_suffix("")) + ".samples.npz", **arrays)
    if a.png:
        picture(a.png, part_tris, rep, arrays)
    log("body flagged {} (confirmed {}), engagement flagged {} (confirmed {})".format(
        rep["body_flagged"], rep["body_flagged_confirmed"], rep["engagement_flagged"], rep["engagement_confirmed"]))
    return rep


if __name__ == "__main__":
    main()
