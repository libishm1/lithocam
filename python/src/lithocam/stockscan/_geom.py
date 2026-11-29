# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Triangle mesh geometry shared by the stockscan modules (numpy only).

Units are those of the caller (the package works in mm). Nothing here repairs or guesses; it measures.

- `edge_table`: undirected edges, the faces on each, and the direction each face walks it.
- `components`: connected components of an index graph (union-find with pointer jumping).
- `closest_on_triangles`: exact closest point on a triangle, per row, with the feature hit (face, edge, corner).
- `MeshDistance`: exact unsigned distance from points to a mesh (a cell broad phase with a proven bound, then the
  exact point-triangle distance), and its sign from the angle-weighted pseudo-normal of the closest feature. The sign
  is correct for a closed, consistently oriented mesh without self-intersections.
- `boundary_loops`, `fit_plane`, `ear_clip`, `slice_mesh`, `sample_surface`, `triangle_pairs_cross`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------- basics
def as_mesh(V, F) -> Tuple[np.ndarray, np.ndarray]:
    V = np.ascontiguousarray(np.asarray(V, dtype=np.float64).reshape(-1, 3))
    F = np.ascontiguousarray(np.asarray(F, dtype=np.int64).reshape(-1, 3))
    if len(F) and (F.min() < 0 or F.max() >= len(V)):
        raise ValueError("face index out of range")
    return V, F


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def face_normals(V, F) -> Tuple[np.ndarray, np.ndarray]:
    """Unit normals (zero rows for zero-area faces) and areas."""
    T = V[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ln = np.linalg.norm(n, axis=1)
    safe = np.where(ln > 0, ln, 1.0)
    return n / safe[:, None] * (ln > 0)[:, None], 0.5 * ln


def signed_volume(V, F) -> float:
    if len(F) == 0:
        return 0.0
    T = V[F]
    c = T.reshape(-1, 3).mean(0)              # about the centroid: smaller roundoff far from the origin
    a, b, d = T[:, 0] - c, T[:, 1] - c, T[:, 2] - c
    return float(dot(a, np.cross(b, d)).sum() / 6.0)


def area(V, F) -> float:
    return float(face_normals(V, F)[1].sum())


def mean_edge(V, F) -> float:
    if len(F) == 0:
        return 0.0
    T = V[F]
    return float(np.mean(np.linalg.norm(T - np.roll(T, -1, axis=1), axis=2)))


def bbox_diag(V) -> float:
    if len(V) == 0:
        return 0.0
    return float(np.linalg.norm(V.max(0) - V.min(0)))


# ---------------------------------------------------------------- topology
@dataclass
class EdgeTable:
    edges: np.ndarray        # (E, 2) undirected, edges[:, 0] < edges[:, 1]
    face_edge: np.ndarray    # (nF, 3) edge index of face corner k -> k+1
    count: np.ndarray        # (E,) faces on the edge
    forward: np.ndarray      # (E,) faces walking the edge low -> high
    order: np.ndarray        # half-edge order sorted by edge (for faces_of)
    starts: np.ndarray       # (E + 1,) CSR into order

    def faces_of(self, e: int) -> np.ndarray:
        return self.order[self.starts[e]:self.starts[e + 1]] // 3


def edge_table(F: np.ndarray) -> EdgeTable:
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    a = F.reshape(-1)
    b = np.roll(F, -1, axis=1).reshape(-1)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    n = int(max(F.max(), 0)) + 1 if len(F) else 1
    key = lo * n + hi
    uniq, inv = np.unique(key, return_inverse=True)
    E = np.stack([uniq // n, uniq % n], axis=1)
    count = np.bincount(inv, minlength=len(uniq))
    forward = np.bincount(inv, weights=(a < b).astype(np.float64), minlength=len(uniq)).astype(np.int64)
    order = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(count)])
    return EdgeTable(E, inv.reshape(-1, 3), count, forward, order, starts)


def components(n: int, pairs: np.ndarray) -> np.ndarray:
    """Connected component label (0 .. k-1, numbered by smallest member) of n nodes joined by index pairs."""
    parent = np.arange(n, dtype=np.int64)
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if len(pairs):
        a, b = pairs[:, 0], pairs[:, 1]
        while True:
            ra, rb = parent[a], parent[b]
            lo, hi = np.minimum(ra, rb), np.maximum(ra, rb)
            m = lo != hi
            if not m.any():
                break
            np.minimum.at(parent, hi[m], lo[m])
            while True:
                pp = parent[parent]
                if np.array_equal(pp, parent):
                    break
                parent = pp
    _, lab = np.unique(parent, return_inverse=True)
    return lab


def manifold_face_pairs(et: EdgeTable) -> np.ndarray:
    """Face pairs across every edge with exactly two faces."""
    two = np.nonzero(et.count == 2)[0]
    s = et.starts[two]
    return np.stack([et.order[s] // 3, et.order[s + 1] // 3], axis=1)


def face_components(F: np.ndarray, et: Optional[EdgeTable] = None) -> np.ndarray:
    """Faces joined across shared edges (any edge, manifold or not) and shared vertices are NOT joined."""
    et = et or edge_table(F)
    pairs = []
    order, starts = et.order, et.starts
    multi = np.nonzero(et.count >= 2)[0]
    for k in range(1, int(et.count.max()) if len(et.count) else 1):
        m = multi[et.count[multi] > k]
        if len(m):
            pairs.append(np.stack([order[starts[m]] // 3, order[starts[m] + k] // 3], axis=1))
    P = np.concatenate(pairs) if pairs else np.zeros((0, 2), np.int64)
    return components(len(F), P)


def vertex_normals(V, F) -> np.ndarray:
    """Angle-weighted vertex normals (unit; zero for unused vertices)."""
    T = V[F]
    Nf, _ = face_normals(V, F)
    Nv = np.zeros_like(V)
    for k in range(3):
        u = T[:, (k + 1) % 3] - T[:, k]
        w = T[:, (k + 2) % 3] - T[:, k]
        nu, nw = np.linalg.norm(u, axis=1), np.linalg.norm(w, axis=1)
        c = dot(u, w) / np.maximum(nu * nw, 1e-300)
        ang = np.arccos(np.clip(c, -1.0, 1.0))
        np.add.at(Nv, F[:, k], Nf * ang[:, None])
    ln = np.linalg.norm(Nv, axis=1)
    return Nv / np.where(ln > 0, ln, 1.0)[:, None]


# ---------------------------------------------------------------- closest point on triangles (exact)
FEAT_FACE, FEAT_EDGE_AB, FEAT_EDGE_BC, FEAT_EDGE_CA, FEAT_A, FEAT_B, FEAT_C = range(7)


def closest_on_triangles(P, A, B, C) -> Tuple[np.ndarray, np.ndarray]:
    """Row-wise closest point on triangle (A, B, C) to P, by the Voronoi regions of the corners, edges and face.
    Returns (Q, feature code)."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp = P - B
    d3, d4 = dot(ab, bp), dot(ac, bp)
    cp = P - C
    d5, d6 = dot(ab, cp), dot(ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    n = len(P)
    Q = np.empty((n, 3))
    feat = np.full(n, -1, dtype=np.int8)
    todo = np.ones(n, dtype=bool)

    def put(mask, q, code):
        nonlocal todo
        m = todo & mask
        Q[m] = q[m] if q.ndim == 2 else q
        feat[m] = code
        todo = todo & ~m

    put((d1 <= 0) & (d2 <= 0), A, FEAT_A)
    put((d3 >= 0) & (d4 <= d3), B, FEAT_B)
    den = np.where(d1 - d3 != 0, d1 - d3, 1.0)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), A + (d1 / den)[:, None] * ab, FEAT_EDGE_AB)
    put((d6 >= 0) & (d5 <= d6), C, FEAT_C)
    den = np.where(d2 - d6 != 0, d2 - d6, 1.0)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), A + (d2 / den)[:, None] * ac, FEAT_EDGE_CA)
    e1, e2 = d4 - d3, d5 - d6
    den = np.where(e1 + e2 != 0, e1 + e2, 1.0)
    put((va <= 0) & (e1 >= 0) & (e2 >= 0), B + (e1 / den)[:, None] * (C - B), FEAT_EDGE_BC)
    s = va + vb + vc
    s = np.where(s != 0, s, 1.0)
    put(np.ones(n, dtype=bool), A + (vb / s)[:, None] * ab + (vc / s)[:, None] * ac, FEAT_FACE)
    return Q, feat


class MeshDistance:
    """Exact distance from points to a triangle mesh.

    Broad phase: the triangles are binned by centroid into cubic cells, the cells into super cells; each keeps the
    box of its triangles. For a query point the exact distance to the triangles of the nearest cell (by box) of the
    nearest super cell is an upper bound U of the true distance; only cells whose box lies within U are opened, so
    the triangle that holds the closest point is always among the candidates. The narrow phase is the exact
    point-triangle distance.

    Sign (`signed`): + outside, - inside, from the angle-weighted pseudo-normal of the closest feature (face normal,
    the sum of the two face normals at an edge, the angle-weighted normal at a corner). It is correct for a closed,
    consistently oriented, outward mesh without self-intersections; elsewhere it is not defined.
    """

    def __init__(self, V, F, cell: Optional[float] = None):
        V, F = as_mesh(V, F)
        if len(F) == 0:
            raise ValueError("mesh has no faces")
        self.V, self.F = V, F
        T = V[F]
        self.A, self.B, self.C = T[:, 0].copy(), T[:, 1].copy(), T[:, 2].copy()
        cen = T.mean(1)
        if cell is None:
            cell = max(mean_edge(V, F), bbox_diag(V) / 256.0, 1e-9)
        self.cell = float(cell)
        lo = cen.min(0)
        ijk = np.floor((cen - lo) / self.cell).astype(np.int64)
        dims = ijk.max(0) + 1
        key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
        order = np.argsort(key, kind="stable")
        ks = key[order]
        first = np.concatenate([[0], np.nonzero(np.diff(ks))[0] + 1])
        self.tri_order = order
        self.cell_start = np.concatenate([first, [len(order)]])
        tmin, tmax = T.min(1)[order], T.max(1)[order]
        self.box_lo = np.minimum.reduceat(tmin, first, axis=0)
        self.box_hi = np.maximum.reduceat(tmax, first, axis=0)
        # super cells: groups of SUPER^3 cells, their boxes and their cells (CSR)
        cij = ijk[order][first] // self.SUPER
        sd = cij.max(0) + 1
        skey = (cij[:, 0] * sd[1] + cij[:, 1]) * sd[2] + cij[:, 2]
        so = np.argsort(skey, kind="stable")
        sk = skey[so]
        sfirst = np.concatenate([[0], np.nonzero(np.diff(sk))[0] + 1])
        self.super_cells = so
        self.super_start = np.concatenate([sfirst, [len(so)]])
        self.sbox_lo = np.minimum.reduceat(self.box_lo[so], sfirst, axis=0)
        self.sbox_hi = np.maximum.reduceat(self.box_hi[so], sfirst, axis=0)
        self._pseudo = None

    SUPER = 6

    @staticmethod
    def _expand(owner, start, stop):
        """Pairs (owner index, k) for k in [start, stop) per row."""
        c = stop - start
        rep = np.repeat(np.arange(len(owner)), c)
        off = np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
        return rep, start[rep] + off

    @staticmethod
    def _box_dist(P, lo, hi):
        g = np.maximum(np.maximum(lo - P, 0.0), P - hi)
        return np.sqrt((g * g).sum(-1))

    # ------------------------------------------------------------ pseudo-normals
    def _pseudo_normals(self):
        if self._pseudo is None:
            Nf, _ = face_normals(self.V, self.F)
            et = edge_table(self.F)
            Ne = np.zeros((len(et.edges), 3))
            np.add.at(Ne, et.face_edge.reshape(-1), np.repeat(Nf, 3, axis=0))
            Nv = vertex_normals(self.V, self.F)
            self._pseudo = (Nf, Ne, et.face_edge, Nv)
        return self._pseudo

    # ------------------------------------------------------------ queries
    def query(self, P, signed: bool = False, pair_budget: int = 3_000_000):
        """Returns (distance, closest point, triangle index, feature code); distance is signed when `signed`."""
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        n = len(P)
        dist = np.empty(n)
        Q = np.empty((n, 3))
        tri = np.empty(n, dtype=np.int64)
        feat = np.empty(n, dtype=np.int8)
        chunk = max(8, int(2_000_000 // max(len(self.sbox_lo), 1)))
        chunk = min(chunk, 4096)
        i = 0
        while i < n:
            j = min(n, i + chunk)
            done = self._query_chunk(P[i:j], dist[i:j], Q[i:j], tri[i:j], feat[i:j], pair_budget)
            i = i + done
        if signed:
            Nf, Ne, fe, Nv = self._pseudo_normals()
            nrm = np.empty((n, 3))
            m = feat == FEAT_FACE
            nrm[m] = Nf[tri[m]]
            for k, code in enumerate((FEAT_EDGE_AB, FEAT_EDGE_BC, FEAT_EDGE_CA)):
                m = feat == code
                nrm[m] = Ne[fe[tri[m], k]]
            for k, code in enumerate((FEAT_A, FEAT_B, FEAT_C)):
                m = feat == code
                nrm[m] = Nv[self.F[tri[m], k]]
            s = np.where(dot(P - Q, nrm) < 0, -1.0, 1.0)
            dist = dist * s
        return dist, Q, tri, feat

    def _query_chunk(self, P, dist, Q, tri, feat, pair_budget) -> int:
        """Fill the outputs for as many leading rows of P as fit the pair budget; returns the row count done."""
        n = len(P)
        cnt = self.cell_start[1:] - self.cell_start[:-1]
        bdS = np.sqrt((np.maximum(np.maximum(self.sbox_lo[None] - P[:, None], 0.0),
                                  P[:, None] - self.sbox_hi[None]) ** 2).sum(-1))
        # upper bound: the exact distance to the triangles of the nearest cell of the nearest super cell
        ss = np.argmin(bdS, axis=1)
        r, k = self._expand(ss, self.super_start[ss], self.super_start[ss + 1])
        cells = self.super_cells[k]
        bdc = self._box_dist(P[r], self.box_lo[cells], self.box_hi[cells])
        best = np.full(n, np.inf)
        np.minimum.at(best, r, bdc)
        m = np.nonzero(bdc == best[r])[0]
        _, f1 = np.unique(r[m], return_index=True)
        cstar = cells[m[f1]]
        r2, k2 = self._expand(cstar, self.cell_start[cstar], self.cell_start[cstar + 1])
        t = self.tri_order[k2]
        q, _ = closest_on_triangles(P[r2], self.A[t], self.B[t], self.C[t])
        d0 = np.full(n, np.inf)
        np.minimum.at(d0, r2, np.sqrt(((P[r2] - q) ** 2).sum(1)))
        ub = d0 * (1 + 1e-12) + 1e-12
        # every cell whose box lies within the bound
        pi, si = np.nonzero(bdS <= ub[:, None])
        r3, k3 = self._expand(si, self.super_start[si], self.super_start[si + 1])
        pc = pi[r3]
        cells = self.super_cells[k3]
        ok = self._box_dist(P[pc], self.box_lo[cells], self.box_hi[cells]) <= ub[pc]
        pc, cells = pc[ok], cells[ok]
        per_pt = np.bincount(pc, weights=cnt[cells], minlength=n)
        take = max(1, int(np.searchsorted(np.cumsum(per_pt), pair_budget, side="right")))
        take = min(take, n)
        keep = pc < take
        pc, cells = pc[keep], cells[keep]
        r4, k4 = self._expand(cells, self.cell_start[cells], self.cell_start[cells + 1])
        p = pc[r4]
        t = self.tri_order[k4]
        o = np.argsort(p, kind="stable")
        p, t = p[o], t[o]
        q, f = closest_on_triangles(P[p], self.A[t], self.B[t], self.C[t])
        d2 = ((P[p] - q) ** 2).sum(1)
        dmin = np.full(take, np.inf)
        np.minimum.at(dmin, p, d2)
        k = np.nonzero(d2 == dmin[p])[0]                # p is ascending: the first minimum per point is kept
        _, f1 = np.unique(p[k], return_index=True)
        firsts = k[f1]
        rows = p[firsts]
        dist[rows] = np.sqrt(d2[firsts])
        Q[rows] = q[firsts]
        tri[rows] = t[firsts]
        feat[rows] = f[firsts]
        return take


# ---------------------------------------------------------------- loops, planes, polygons
def boundary_loops(F: np.ndarray, et: Optional[EdgeTable] = None) -> List[np.ndarray]:
    """Closed chains of boundary edges (edges with one face). Walks the half-edges in face orientation when they
    chain (an oriented mesh), else the undirected edges. Each loop is a vertex index array, first vertex not
    repeated. At a vertex with more than two boundary edges the walk takes the smallest unused edge index."""
    et = et or edge_table(F)
    bnd = np.nonzero(et.count == 1)[0]
    if len(bnd) == 0:
        return []
    h = et.order[et.starts[bnd]]                         # the one half-edge of each boundary edge
    f, k = h // 3, h % 3
    a = F[f, k]
    b = F[f, (k + 1) % 3]
    from collections import defaultdict
    out_dir = defaultdict(list)
    for idx, (u, v) in enumerate(zip(a.tolist(), b.tolist())):
        out_dir[u].append(idx)
    adj = defaultdict(list)
    for idx, (u, v) in enumerate(zip(a.tolist(), b.tolist())):
        adj[u].append(idx)
        adj[v].append(idx)
    used = np.zeros(len(a), dtype=bool)
    loops = []
    for s in range(len(a)):
        if used[s]:
            continue
        used[s] = True
        loop = [int(a[s])]
        cur = int(b[s])
        start = int(a[s])
        guard = 0
        while cur != start and guard <= len(a):
            guard += 1
            loop.append(cur)
            nxt = [e for e in out_dir[cur] if not used[e]]
            if nxt:
                e = min(nxt)
                used[e] = True
                cur = int(b[e])
                continue
            nxt = [e for e in adj[cur] if not used[e]]
            if not nxt:
                break
            e = min(nxt)
            used[e] = True
            cur = int(b[e]) if int(a[e]) == cur else int(a[e])
        loops.append(np.asarray(loop, dtype=np.int64))
    return loops


def fit_plane(P) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Least-squares plane: (centroid, unit normal, rms distance, max distance)."""
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    c = P.mean(0)
    if len(P) < 3:
        return c, np.array([0.0, 0.0, 1.0]), 0.0, 0.0
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[2]
    d = (P - c) @ n
    return c, n, float(np.sqrt(np.mean(d * d))), float(np.abs(d).max())


def plane_basis(n) -> Tuple[np.ndarray, np.ndarray]:
    n = np.asarray(n, float) / np.linalg.norm(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def polygon_area2(Q) -> float:
    x, y = Q[:, 0], Q[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def segments_cross_2d(Q) -> bool:
    """True when two non-adjacent edges of the closed polygon Q (n, 2) cross or touch."""
    n = len(Q)
    if n < 4:
        return False
    A = Q
    B = np.roll(Q, -1, axis=0)
    lo, hi = np.minimum(A, B), np.maximum(A, B)
    for i in range(n):
        j = np.arange(i + 2, n)
        if i == 0:
            j = j[j != n - 1]
        if len(j) == 0:
            continue
        ov = (lo[j, 0] <= hi[i, 0]) & (hi[j, 0] >= lo[i, 0]) & (lo[j, 1] <= hi[i, 1]) & (hi[j, 1] >= lo[i, 1])
        j = j[ov]
        if len(j) == 0:
            continue
        p, r = A[i], B[i] - A[i]
        q, s = A[j], B[j] - A[j]
        den = r[0] * s[:, 1] - r[1] * s[:, 0]
        qp = q - p
        t_num = qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]
        u_num = qp[:, 0] * r[1] - qp[:, 1] * r[0]
        ok = np.abs(den) > 1e-300
        t = np.where(ok, t_num / np.where(ok, den, 1.0), -1.0)
        u = np.where(ok, u_num / np.where(ok, den, 1.0), -1.0)
        if np.any(ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)):
            return True
        col = ~ok & (np.abs(t_num) < 1e-12 * (np.abs(r).sum() + 1e-300) ** 2)
        if np.any(col):
            return True
    return False


def ear_clip(Q) -> Optional[np.ndarray]:
    """Triangulate a simple polygon (n, 2) by ear clipping. Triangles keep the polygon's vertex order (so their
    winding equals the polygon's). Returns (n - 2, 3) local indices, or None when the polygon is not simple."""
    Q = np.asarray(Q, dtype=np.float64)
    n = len(Q)
    if n < 3:
        return None
    if segments_cross_2d(Q):
        return None
    sgn = 1.0 if polygon_area2(Q) > 0 else -1.0
    idx = list(range(n))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    guard = 0
    while len(idx) > 3:
        guard += 1
        if guard > 4 * n * n:
            return None
        m = len(idx)
        P = Q[idx]
        prv, nxt = np.roll(P, 1, axis=0), np.roll(P, -1, axis=0)
        cr = sgn * ((P[:, 0] - prv[:, 0]) * (nxt[:, 1] - prv[:, 1]) - (P[:, 1] - prv[:, 1]) * (nxt[:, 0] - prv[:, 0]))
        convex = cr > 0
        reflex = np.nonzero(~convex)[0]
        found = False
        # best ear: the convex corner with the largest smallest angle proxy (the widest), deterministic
        cand = np.nonzero(convex)[0]
        for k in cand:
            a, b, c = P[(k - 1) % m], P[k], P[(k + 1) % m]
            others = [r for r in reflex if r not in ((k - 1) % m, k, (k + 1) % m)]
            if others:
                R = P[others]
                w1 = sgn * ((b[0] - a[0]) * (R[:, 1] - a[1]) - (b[1] - a[1]) * (R[:, 0] - a[0]))
                w2 = sgn * ((c[0] - b[0]) * (R[:, 1] - b[1]) - (c[1] - b[1]) * (R[:, 0] - b[0]))
                w3 = sgn * ((a[0] - c[0]) * (R[:, 1] - c[1]) - (a[1] - c[1]) * (R[:, 0] - c[0]))
                if np.any((w1 >= 0) & (w2 >= 0) & (w3 >= 0)):
                    continue
            tris.append((idx[(k - 1) % m], idx[k], idx[(k + 1) % m]))
            del idx[k]
            found = True
            break
        if not found:
            return None
    tris.append((idx[0], idx[1], idx[2]))
    return np.asarray(tris, dtype=np.int64)


# ---------------------------------------------------------------- sections and samples
def slice_mesh(V, F, axis: int, value: float) -> np.ndarray:
    """Segments (m, 2, 3) where the plane coordinate[axis] = value cuts the triangles."""
    T = V[F]
    s = T[:, :, axis] - value
    pos = s > 0
    cnt = pos.sum(1)
    m = (cnt == 1) | (cnt == 2)
    T, s, pos = T[m], s[m], pos[m]
    P = np.zeros((len(T), 2, 3))
    fill = np.zeros(len(T), dtype=np.int64)
    for (i, j) in ((0, 1), (1, 2), (2, 0)):
        cr = pos[:, i] != pos[:, j]
        den = np.where(cr, s[:, i] - s[:, j], 1.0)
        t = np.where(cr, s[:, i] / den, 0.0)
        p = T[:, i] + t[:, None] * (T[:, j] - T[:, i])
        r = np.nonzero(cr)[0]
        k = np.minimum(fill[r], 1)
        P[r, k] = p[r]
        fill[r] += 1
    return P


def sample_surface(V, F, spacing: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """Points on the surface: every triangle is split at the midpoint of its longest edge until no edge is longer
    than `spacing`; the corners of the pieces are the samples (one per piece corner, with the source triangle).
    Returns (points, source triangle per point, covering radius). Every point of a triangle lies within its longest
    edge / sqrt(3) of one of its corners (equality for the equilateral triangle; less when obtuse), so every surface
    point is within the covering radius max(longest piece edge) / sqrt(3) of a sample. Long thin triangles get
    samples along their length only."""
    T = V[F].astype(np.float64)
    src = np.arange(len(F))
    done_T, done_s = [], []
    while len(T):
        e = np.linalg.norm(T - np.roll(T, -1, axis=1), axis=2)        # edge k: corner k -> k+1
        k = np.argmax(e, axis=1)
        long = e[np.arange(len(T)), k] > spacing
        done_T.append(T[~long])
        done_s.append(src[~long])
        T, src, k = T[long], src[long], k[long]
        if not len(T):
            break
        r = np.arange(len(T))
        A, B, C = T[r, k], T[r, (k + 1) % 3], T[r, (k + 2) % 3]
        M = 0.5 * (A + B)
        T = np.concatenate([np.stack([A, M, C], 1), np.stack([M, B, C], 1)])
        src = np.concatenate([src, src])
    T = np.concatenate(done_T) if done_T else np.zeros((0, 3, 3))
    src = np.concatenate(done_s) if done_s else np.zeros(0, np.int64)
    P = T.reshape(-1, 3)
    tid = np.repeat(src, 3)
    key = np.round(P / max(spacing, 1e-12) * 1e6).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    first = np.sort(first)
    L = np.linalg.norm(T - np.roll(T, -1, axis=1), axis=2).max(1) if len(T) else np.zeros(1)
    return P[first], tid[first], float(L.max() / math.sqrt(3.0))


def refine(V, F, max_edge: float) -> Tuple[np.ndarray, np.ndarray]:
    """The mesh with every triangle split at the midpoint of its longest edge until no edge exceeds max_edge (for
    display and colour maps). Not conforming where a neighbour is split differently; the shape is unchanged."""
    T = V[F].astype(np.float64)
    done = []
    while len(T):
        e = np.linalg.norm(T - np.roll(T, -1, axis=1), axis=2)
        k = np.argmax(e, axis=1)
        long = e[np.arange(len(T)), k] > max_edge
        done.append(T[~long])
        T, k = T[long], k[long]
        if not len(T):
            break
        r = np.arange(len(T))
        A, B, C = T[r, k], T[r, (k + 1) % 3], T[r, (k + 2) % 3]
        M = 0.5 * (A + B)
        T = np.concatenate([np.stack([A, M, C], 1), np.stack([M, B, C], 1)])
    T = np.concatenate(done)
    key = np.round(T.reshape(-1, 3) / max(max_edge, 1e-12) * 1e6).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return T.reshape(-1, 3)[first], inv.reshape(-1).reshape(-1, 3)


# ---------------------------------------------------------------- triangle pair crossings
def segment_hits_triangles(P0, P1, A, B, C, rel_eps: float = 1e-9) -> np.ndarray:
    """Row-wise: does the open segment P0-P1 cross the open triangle ABC (a proper crossing; touching at an edge or a
    corner and coplanar overlap are not counted)?"""
    d = P1 - P0
    e1, e2 = B - A, C - A
    h = np.cross(d, e2)
    a = dot(e1, h)
    scale = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1) * np.linalg.norm(d, axis=1)
    ok = np.abs(a) > rel_eps * np.maximum(scale, 1e-300)
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = P0 - A
    u = f * dot(s, h)
    q = np.cross(s, e1)
    v = f * dot(d, q)
    t = f * dot(e2, q)
    e = rel_eps * 10
    return ok & (u > e) & (v > e) & (u + v < 1 - e) & (t > e) & (t < 1 - e)


def triangle_pairs_cross(V, F, pairs: np.ndarray) -> np.ndarray:
    """For each face pair: does an edge of one properly cross the other (coplanar overlaps not detected)."""
    if len(pairs) == 0:
        return np.zeros(0, dtype=bool)
    hit = np.zeros(len(pairs), dtype=bool)
    for x, y in ((0, 1), (1, 0)):
        T1 = V[F[pairs[:, x]]]
        T2 = V[F[pairs[:, y]]]
        for k in range(3):
            hit |= segment_hits_triangles(T1[:, k], T1[:, (k + 1) % 3], T2[:, 0], T2[:, 1], T2[:, 2])
    return hit


def candidate_face_pairs(V, F, cell: Optional[float] = None, only: Optional[np.ndarray] = None,
                         max_pairs: int = 20_000_000) -> Tuple[np.ndarray, int]:
    """Face pairs whose boxes share a grid cell and that share no vertex. `only`: a bool mask of faces; then only
    pairs with at least one face in it. Returns (pairs, number of candidate pairs before dropping duplicates)."""
    T = V[F]
    lo, hi = T.min(1), T.max(1)
    if cell is None:
        cell = max(2.0 * mean_edge(V, F), bbox_diag(V) / 512.0, 1e-9)
    g0 = np.floor((lo - lo.min(0)) / cell).astype(np.int64)
    g1 = np.floor((hi - lo.min(0)) / cell).astype(np.int64)
    span = g1 - g0 + 1
    cnt = span.prod(1)
    dims = g1.max(0) + 1
    rep = np.repeat(np.arange(len(F)), cnt)
    off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    sy, sz = span[rep, 1], span[rep, 2]
    ix = g0[rep, 0] + off // (sy * sz)
    iy = g0[rep, 1] + (off // sz) % sy
    iz = g0[rep, 2] + off % sz
    key = (ix * dims[1] + iy) * dims[2] + iz
    o = np.argsort(key, kind="stable")
    key, rep = key[o], rep[o]
    first = np.concatenate([[0], np.nonzero(np.diff(key))[0] + 1, [len(key)]])
    sizes = np.diff(first)
    out = []
    total = 0
    for s in np.unique(sizes):
        if s < 2:
            continue
        starts = first[:-1][sizes == s]
        members = rep[starts[:, None] + np.arange(s)[None, :]]
        iu, ju = np.triu_indices(int(s), 1)
        pr = np.stack([members[:, iu].reshape(-1), members[:, ju].reshape(-1)], axis=1)
        total += len(pr)
        if only is not None:
            pr = pr[only[pr[:, 0]] | only[pr[:, 1]]]
        out.append(pr)
        if total > max_pairs:
            break
    if not out:
        return np.zeros((0, 2), np.int64), 0
    P = np.concatenate(out)
    P = np.sort(P, axis=1)
    P = P[P[:, 0] != P[:, 1]]
    P = np.unique(P, axis=0)
    share = np.zeros(len(P), dtype=bool)
    Fa, Fb = F[P[:, 0]], F[P[:, 1]]
    for i in range(3):
        for j in range(3):
            share |= Fa[:, i] == Fb[:, j]
    P = P[~share]
    bl = (lo[P[:, 0]] <= hi[P[:, 1]]).all(1) & (lo[P[:, 1]] <= hi[P[:, 0]]).all(1)
    return P[bl], total


def rotation_about(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def rotation_aligning(a, b) -> np.ndarray:
    """Smallest rotation taking unit direction a to unit direction b."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        if c > 0:
            return np.eye(3)
        u, _ = plane_basis(a)
        return rotation_about(u, math.pi)
    return rotation_about(v, math.atan2(np.linalg.norm(v), c))


def transform_points(T, P) -> np.ndarray:
    T = np.asarray(T, float)
    return np.asarray(P, float) @ T[:3, :3].T + T[:3, 3]
