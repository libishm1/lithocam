# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Raster helpers for wire roughing (numpy only): a 2D pixel grid in a view plane, conservative triangle
rasterisation, bounded exact Euclidean distance transform, connected components, pixel boundary loops, marching
squares and point-in-polygon rasterisation.

Pixel (i, j) covers [ou + i h, ou + (i + 1) h] x [ov + j h, ov + (j + 1) h]; its centre is at +h/2. Index i runs
along the view plane axis u, j along v.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

_CHUNK = 4_000_000


@dataclass
class Grid2:
    """A pixel grid in a view plane: origin (lower left corner, mm), pixel size h (mm), shape (nu, nv)."""
    origin: np.ndarray
    h: float
    shape: Tuple[int, int]

    @classmethod
    def covering(cls, lo, hi, h: float, pad_mm: float) -> "Grid2":
        lo = np.asarray(lo, float) - pad_mm
        hi = np.asarray(hi, float) + pad_mm
        n = np.maximum(np.ceil((hi - lo) / h).astype(int), 1)
        # an integer origin in pixel units keeps grids of equal h aligned (determinism across runs and views)
        o = np.floor(lo / h) * h
        n = np.maximum(np.ceil((hi - o) / h).astype(int), 1)
        return cls(o, float(h), (int(n[0]), int(n[1])))

    def centres_u(self) -> np.ndarray:
        return self.origin[0] + (np.arange(self.shape[0]) + 0.5) * self.h

    def centres_v(self) -> np.ndarray:
        return self.origin[1] + (np.arange(self.shape[1]) + 0.5) * self.h

    def index_of(self, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixel indices (i, j) of points Q (n, 2) and a flag for points inside the grid."""
        f = (np.asarray(Q, float) - self.origin) / self.h
        i = np.floor(f[:, 0]).astype(np.int64)
        j = np.floor(f[:, 1]).astype(np.int64)
        ok = (i >= 0) & (j >= 0) & (i < self.shape[0]) & (j < self.shape[1])
        return i, j, ok

    def lookup(self, img: np.ndarray, Q: np.ndarray, outside) -> np.ndarray:
        """Value of the pixel holding each point; `outside` for points off the grid."""
        i, j, ok = self.index_of(Q)
        out = np.full(len(i), outside, dtype=img.dtype)
        out[ok] = img[i[ok], j[ok]]
        return out

    def bilinear(self, img: np.ndarray, Q: np.ndarray, outside: float) -> np.ndarray:
        """Bilinear interpolation of a field sampled at pixel centres; `outside` beyond the outer centres."""
        f = (np.asarray(Q, float) - self.origin) / self.h - 0.5
        i0 = np.floor(f[:, 0]).astype(np.int64)
        j0 = np.floor(f[:, 1]).astype(np.int64)
        ok = (i0 >= 0) & (j0 >= 0) & (i0 < self.shape[0] - 1) & (j0 < self.shape[1] - 1)
        out = np.full(len(f), outside, dtype=np.float64)
        if ok.any():
            a, b = i0[ok], j0[ok]
            tu, tv = f[ok, 0] - a, f[ok, 1] - b
            out[ok] = ((1 - tu) * (1 - tv) * img[a, b] + tu * (1 - tv) * img[a + 1, b]
                       + (1 - tu) * tv * img[a, b + 1] + tu * tv * img[a + 1, b + 1])
        return out

    def as_dict(self) -> dict:
        return {"origin_mm": [float(self.origin[0]), float(self.origin[1])], "pixel_mm": self.h,
                "shape": [int(self.shape[0]), int(self.shape[1])]}


# ---------------------------------------------------------------- conservative rasterisation
def _pairs(i0, i1, j0, j1):
    """Expand per-item pixel ranges [i0, i1] x [j0, j1] (inclusive) into (item, i, j) triples, in chunks."""
    wi = np.maximum(i1 - i0 + 1, 0)
    wj = np.maximum(j1 - j0 + 1, 0)
    cnt = wi * wj
    items = np.nonzero(cnt > 0)[0]
    if not len(items):
        return
    csum = np.cumsum(cnt[items])
    start = 0
    while start < len(items):
        base = csum[start - 1] if start else 0
        stop = max(int(np.searchsorted(csum, base + _CHUNK, side="right")), start + 1)
        it = items[start:stop]
        c = cnt[it]
        rep = np.repeat(np.arange(len(it)), c)
        loc = np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
        w = wj[it][rep]
        yield it[rep], i0[it][rep] + loc // w, j0[it][rep] + loc % w
        start = stop


def raster_triangles(T: np.ndarray, grid: Grid2, conservative: bool = True) -> np.ndarray:
    """Raster of 2D triangles T (n, 3, 2). Conservative (default): a pixel is set when its closed square meets a
    closed triangle (separating axis test on the two pixel axes and the three edge normals); a triangle of zero area
    (seen edge on) is rasterised as its three edges; every point of every triangle lies in a set pixel. Not
    conservative: a pixel is set when its centre lies in a triangle (zero-area triangles add nothing)."""
    img = np.zeros(grid.shape, dtype=bool)
    T = np.asarray(T, dtype=np.float64)
    if not len(T):
        return img
    h = grid.h
    P = (T - grid.origin) / h                                   # pixel units
    a2 = ((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
          - (P[:, 1, 1] - P[:, 0, 1]) * (P[:, 2, 0] - P[:, 0, 0]))
    e2 = np.max(np.sum((P - np.roll(P, -1, axis=1)) ** 2, axis=2), axis=1)
    degen = np.abs(a2) <= 1e-12 * np.maximum(e2, 1e-300)
    P = np.where((a2 < 0)[:, None, None], P[:, ::-1], P)        # counter-clockwise
    lo = np.floor(P.min(axis=1)).astype(np.int64)
    hi = np.floor(P.max(axis=1)).astype(np.int64)
    # a point on a pixel border belongs to both pixels: widen the range where the bound is a whole number
    lo -= (P.min(axis=1) == lo)
    nu, nv = grid.shape
    i0, i1 = np.maximum(lo[:, 0], 0), np.minimum(hi[:, 0], nu - 1)
    j0, j1 = np.maximum(lo[:, 1], 0), np.minimum(hi[:, 1], nv - 1)
    full = ~degen
    half = 0.5 if conservative else 0.0
    i0f, i1f = np.where(full, i0, 1), np.where(full, i1, 0)
    for k, ii, jj in _pairs(i0f, i1f, j0, j1):
        cx, cy = ii + 0.5, jj + 0.5
        keep = np.ones(len(k), dtype=bool)
        for e in range(3):
            p, q = P[k, e], P[k, (e + 1) % 3]
            nx, ny = q[:, 1] - p[:, 1], -(q[:, 0] - p[:, 0])        # outward normal of a CCW edge
            s = nx * (cx - p[:, 0]) + ny * (cy - p[:, 1]) - half * (np.abs(nx) + np.abs(ny))
            keep &= s <= 1e-9 * (np.abs(nx) + np.abs(ny) + 1e-300)
        img[ii[keep], jj[keep]] = True
    if degen.any() and conservative:
        S = P[degen]
        segs = np.concatenate([S[:, [0, 1]], S[:, [1, 2]], S[:, [2, 0]]])
        img |= _raster_segments_px(segs, grid.shape)
    return img


def _raster_segments_px(S: np.ndarray, shape) -> np.ndarray:
    """Conservative raster of segments S (n, 2, 2) given in pixel units."""
    img = np.zeros(shape, dtype=bool)
    lo = np.floor(S.min(axis=1)).astype(np.int64)
    hi = np.floor(S.max(axis=1)).astype(np.int64)
    lo -= (S.min(axis=1) == lo)
    nu, nv = shape
    i0, i1 = np.maximum(lo[:, 0], 0), np.minimum(hi[:, 0], nu - 1)
    j0, j1 = np.maximum(lo[:, 1], 0), np.minimum(hi[:, 1], nv - 1)
    for k, ii, jj in _pairs(i0, i1, j0, j1):
        p, q = S[k, 0], S[k, 1]
        nx, ny = q[:, 1] - p[:, 1], -(q[:, 0] - p[:, 0])
        s = nx * (ii + 0.5 - p[:, 0]) + ny * (jj + 0.5 - p[:, 1])
        r = 0.5 * (np.abs(nx) + np.abs(ny))
        keep = np.abs(s) <= r * (1 + 1e-9) + 1e-12
        img[ii[keep], jj[keep]] = True
    return img


def raster_polygons(loops: List[np.ndarray], grid: Grid2) -> np.ndarray:
    """Pixels whose centre is inside the polygon set (even-odd rule over all loops)."""
    img = np.zeros(grid.shape, dtype=bool)
    if not loops:
        return img
    E = np.concatenate([np.stack([L, np.roll(L, -1, axis=0)], axis=1) for L in loops if len(L) >= 3])
    E = (E - grid.origin) / grid.h - 0.5                         # centre-index units
    a, b = E[:, 0], E[:, 1]
    ylo = np.minimum(a[:, 1], b[:, 1])
    yhi = np.maximum(a[:, 1], b[:, 1])
    nu, nv = grid.shape
    j0 = np.maximum(np.ceil(ylo).astype(np.int64), 0)
    j1 = np.minimum(np.ceil(yhi).astype(np.int64) - 1, nv - 1)     # half-open [ylo, yhi)
    flat = a[:, 1] == b[:, 1]
    j1 = np.where(flat, j0 - 1, j1)
    keys = []
    for k, _, jj in _pairs(np.zeros(len(E), np.int64), np.zeros(len(E), np.int64), j0, j1):
        t = (jj - a[k, 1]) / (b[k, 1] - a[k, 1])
        x = a[k, 0] + t * (b[k, 0] - a[k, 0])
        keys.append((jj, x))
    if not keys:
        return img
    jj = np.concatenate([q[0] for q in keys])
    xx = np.concatenate([q[1] for q in keys])
    o = np.lexsort((xx, jj))
    jj, xx = jj[o], xx[o]
    # crossings come in pairs per row: fill centres i with x_{2k} <= i < x_{2k+1}
    starts = np.r_[0, np.nonzero(np.diff(jj))[0] + 1]
    rank = np.arange(len(jj)) - np.repeat(starts, np.diff(np.r_[starts, len(jj)]))
    ev = rank % 2 == 0
    xa, xb, row = xx[ev], xx[~ev], jj[ev]
    n = min(len(xa), len(xb))
    xa, xb, row = xa[:n], xb[:n], row[:n]
    ia = np.maximum(np.ceil(xa).astype(np.int64), 0)
    ib = np.minimum(np.ceil(xb).astype(np.int64) - 1, nu - 1)
    diff = np.zeros((nu + 1, nv), dtype=np.int32)
    ok = ib >= ia
    np.add.at(diff, (ia[ok], row[ok]), 1)
    np.add.at(diff, (ib[ok] + 1, row[ok]), -1)
    return np.cumsum(diff, axis=0)[:nu] > 0


# ---------------------------------------------------------------- distance transform
def edt(mask: np.ndarray, h: float, dmax: float) -> np.ndarray:
    """Euclidean distance (mm) from each pixel centre to the nearest set pixel centre, exact up to dmax and clamped
    at dmax beyond (separable: an exact column pass, then a row pass over shifts up to dmax / h). inf when the mask
    is empty."""
    nu, nv = mask.shape
    if not mask.any():
        return np.full(mask.shape, np.inf)
    K = int(min(math.ceil(dmax / h) + 1, max(nu, nv)))
    big = nu + nv + K + 5
    jj = np.arange(nv, dtype=np.int64)[None, :]
    fwd = np.maximum.accumulate(np.where(mask, jj, -big), axis=1)
    bwd = np.minimum.accumulate(np.where(mask, jj, 2 * big)[:, ::-1], axis=1)[:, ::-1]
    g = np.minimum(jj - fwd, bwd - jj)
    g = np.minimum(g, K + 1).astype(np.float64)
    G2 = g * g
    out = G2.copy()
    for s in range(1, min(K, nu - 1) + 1):
        s2 = float(s * s)
        np.minimum(out[s:], G2[:-s] + s2, out=out[s:])
        np.minimum(out[:-s], G2[s:] + s2, out=out[:-s])
    return np.minimum(np.sqrt(out) * h, dmax)


def signed_field(inside: np.ndarray, h: float, dmax: float) -> np.ndarray:
    """Signed distance (mm, negative inside) of a pixel region's border, sampled at pixel centres: the border is
    taken half a pixel from the centres on either side. Clamped to +-dmax."""
    if not inside.any():
        return np.full(inside.shape, dmax)
    if inside.all():
        return np.full(inside.shape, -dmax)
    dout = edt(inside, h, dmax + h)
    din = edt(~inside, h, dmax + h)
    return np.clip(np.where(inside, -(din - 0.5 * h), dout - 0.5 * h), -dmax, dmax)


# ---------------------------------------------------------------- components
def label4(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """4-connected components of a 2D mask: labels (-1 off the mask) numbered in raster order of their first pixel,
    and the count. Runs along axis 1 are joined to the overlapping runs of the next row, then merged by min-label
    propagation with pointer jumping (no scipy)."""
    mask = np.asarray(mask, bool)
    nu, nv = mask.shape
    d = np.diff(np.pad(mask, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    si, sj = np.nonzero(d == 1)
    ei, ej = np.nonzero(d == -1)
    R = len(si)
    out = np.full(mask.shape, -1, dtype=np.int64)
    if R == 0:
        return out, 0
    j0, j1 = sj, ej - 1
    W = nv + 2
    kend = si * W + j1
    kstart = si * W + j0
    lo = np.searchsorted(kend, (si - 1) * W + j0, side="left")
    hi = np.searchsorted(kstart, (si - 1) * W + j1, side="right")
    cnt = np.maximum(hi - lo, 0)
    rb = np.repeat(np.arange(R), cnt)
    ra = np.repeat(lo, cnt) + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    ok = si[ra] == si[rb] - 1
    ra, rb = ra[ok], rb[ok]
    lab = np.arange(R)
    while True:
        before = lab.copy()
        m = np.minimum(lab[ra], lab[rb])
        np.minimum.at(lab, ra, m)
        np.minimum.at(lab, rb, m)
        while True:
            nxt = lab[lab]
            if np.array_equal(nxt, lab):
                break
            lab = nxt
        if np.array_equal(lab, before):
            break
    roots, inv = np.unique(lab, return_inverse=True)      # roots are run ids: increasing in raster order
    acc = np.zeros((nu, nv + 1), dtype=np.int64)
    np.add.at(acc, (si, j0), inv + 1)
    np.add.at(acc, (si, j1 + 1), -(inv + 1))
    out = np.cumsum(acc, axis=1)[:, :nv] - 1
    return out, int(len(roots))


def fill_holes(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(filled mask, hole mask): holes are the 4-connected background parts that do not touch the grid border."""
    bg = ~mask
    lab, n = label4(bg)
    if n == 0:
        return mask.copy(), np.zeros_like(mask)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    border = border[border >= 0]
    outside = np.isin(lab, border)
    holes = bg & ~outside
    return mask | holes, holes


# ---------------------------------------------------------------- boundary loops
def pixel_loops(mask: np.ndarray, grid: Grid2) -> List[np.ndarray]:
    """Boundary of the union of the set pixels' closed squares as closed loops (mm), the region on the left
    (outer loops counter-clockwise, hole loops clockwise). Collinear vertices removed. Where two set pixels touch
    only at a corner the loop passes through that corner once (8-connected regions give one loop)."""
    m = np.pad(np.asarray(mask, bool), 1)
    edges = []                                       # (start node, end node), nodes as (i, j) of the padded grid
    c = m[1:-1, 1:-1]
    I, J = np.nonzero(c)
    I1, J1 = I + 1, J + 1                            # padded indices of the pixel
    for di, dj, a, b in ((0, -1, (0, 0), (1, 0)), (1, 0, (1, 0), (1, 1)), (0, 1, (1, 1), (0, 1)),
                         (-1, 0, (0, 1), (0, 0))):
        free = ~m[I1 + di, J1 + dj]
        ii, jj = I[free], J[free]
        edges.append(np.stack([ii + a[0], jj + a[1], ii + b[0], jj + b[1]], axis=1))
    E = np.concatenate(edges) if edges else np.zeros((0, 4), np.int64)
    if not len(E):
        return []
    W = mask.shape[1] + 2
    s_key = E[:, 0] * W + E[:, 1]
    order = np.argsort(s_key, kind="stable")
    s_sorted = s_key[order]
    used = np.zeros(len(E), dtype=bool)
    loops = []
    dirs = np.stack([E[:, 2] - E[:, 0], E[:, 3] - E[:, 1]], axis=1)

    def outgoing(node_key):
        lo = int(np.searchsorted(s_sorted, node_key, side="left"))
        hi = int(np.searchsorted(s_sorted, node_key, side="right"))
        return [int(order[t]) for t in range(lo, hi) if not used[order[t]]]

    for e0 in range(len(E)):
        if used[e0]:
            continue
        loop = []
        e = e0
        while True:
            used[e] = True
            loop.append((E[e, 0], E[e, 1]))
            nxt = outgoing(E[e, 2] * W + E[e, 3])
            if not nxt:
                break
            if len(nxt) > 1:                         # corner contact: take the right turn (joins the two pixels)
                dx, dy = dirs[e]
                rt = (dy, -dx)
                nxt.sort(key=lambda k: 0 if (dirs[k, 0], dirs[k, 1]) == rt else 1)
            e = nxt[0]
        P = np.asarray(loop, dtype=np.float64)
        if len(P) >= 3:
            d0 = P - np.roll(P, 1, axis=0)
            d1 = np.roll(P, -1, axis=0) - P
            turn = d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0]
            P = P[turn != 0]
        loops.append(grid.origin + P * grid.h)
    return loops


def polygon_area(P: np.ndarray) -> float:
    """Signed area (counter-clockwise positive)."""
    P = np.asarray(P, float)
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def points_in_polygons(Q: np.ndarray, loops: List[np.ndarray], on_edge_tol: float = 1e-9) -> np.ndarray:
    """Even-odd inside test of points Q (n, 2) against all loops; points within on_edge_tol of an edge count as
    inside."""
    Q = np.asarray(Q, float)
    inside = np.zeros(len(Q), dtype=bool)
    on = np.zeros(len(Q), dtype=bool)
    for L in loops:
        A, B = L, np.roll(L, -1, axis=0)
        for s in range(0, len(A), 512):
            a, b = A[s:s + 512], B[s:s + 512]
            qy = Q[:, 1][:, None]
            qx = Q[:, 0][:, None]
            cond = (a[None, :, 1] > qy) != (b[None, :, 1] > qy)
            dy = b[None, :, 1] - a[None, :, 1]
            xint = a[None, :, 0] + (qy - a[None, :, 1]) * (b[None, :, 0] - a[None, :, 0]) / np.where(dy == 0, 1, dy)
            inside ^= (np.sum(cond & (qx < xint), axis=1) % 2).astype(bool)
            d = seg_dist(Q, np.stack([a, b], axis=1))
            on |= d.min(axis=1) <= on_edge_tol
    return inside | on


def seg_dist(Q: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Distances (n, m) from points Q (n, 2) to segments S (m, 2, 2)."""
    a, b = S[:, 0], S[:, 1]
    ab = b - a
    L2 = np.maximum(np.sum(ab * ab, axis=1), 1e-300)
    px = Q[:, None, 0] - a[None, :, 0]
    py = Q[:, None, 1] - a[None, :, 1]
    t = np.clip((px * ab[None, :, 0] + py * ab[None, :, 1]) / L2[None, :], 0.0, 1.0)
    rx = px - t * ab[None, :, 0]
    ry = py - t * ab[None, :, 1]
    return np.sqrt(rx * rx + ry * ry)


# ---------------------------------------------------------------- marching squares
def iso_loops(field: np.ndarray, grid: Grid2) -> List[np.ndarray]:
    """Zero level of a field sampled at pixel centres (negative inside) as closed loops (mm), the inside on the
    left (outer loops counter-clockwise). The field is padded with a positive border, so every loop closes. Saddle
    cells are split by the mean of their four corners."""
    f = np.pad(np.asarray(field, np.float64), 1, constant_values=1.0)
    f = np.where(f == 0.0, 1e-12, f)                  # no sample exactly on the level
    nu, nv = f.shape
    inside = f < 0
    a = inside[:-1, :-1]
    b = inside[1:, :-1]
    c = inside[1:, 1:]
    d = inside[:-1, 1:]
    case = a * 1 + b * 2 + c * 4 + d * 8
    ci, cj = np.nonzero((case > 0) & (case < 15))
    if not len(ci):
        return []
    # edge ids: bottom (k=0, between (i,j)-(i+1,j)), right (k=1, (i+1,j)-(i+1,j+1)), top (k=2, (i,j+1)-(i+1,j+1)),
    # left (k=3, (i,j)-(i,j+1)); stored as horizontal edges H[i, j] and vertical edges V[i, j]
    def eid(k, i, j):
        if k == 0:
            return ("h", i, j)
        if k == 1:
            return ("v", i + 1, j)
        if k == 2:
            return ("h", i, j + 1)
        return ("v", i, j)

    # segments per case, directed with the inside on the left (counter-clockwise around inside corners)
    table = {1: [(0, 3)], 2: [(1, 0)], 3: [(1, 3)], 4: [(2, 1)], 6: [(2, 0)], 7: [(2, 3)], 8: [(3, 2)],
             9: [(0, 2)], 11: [(1, 2)], 12: [(3, 1)], 13: [(0, 1)], 14: [(3, 0)]}
    cs = case[ci, cj]
    centre = (f[ci, cj] + f[ci + 1, cj] + f[ci + 1, cj + 1] + f[ci, cj + 1]) / 4.0

    def point(key):
        kind, i, j = key
        if kind == "h":
            fa, fb = f[i, j], f[i + 1, j]
            t = fa / (fa - fb)
            return (i + t, float(j))
        fa, fb = f[i, j], f[i, j + 1]
        t = fa / (fa - fb)
        return (float(i), j + t)

    nxt = {}
    for n in range(len(ci)):
        k, i, j = int(cs[n]), int(ci[n]), int(cj[n])
        if k == 5:                                    # a and c inside; joined when the centre is inside
            segs = [(0, 1), (2, 3)] if centre[n] < 0 else [(0, 3), (2, 1)]
        elif k == 10:                                 # b and d inside; joined when the centre is inside
            segs = [(3, 0), (1, 2)] if centre[n] < 0 else [(1, 0), (3, 2)]
        else:
            segs = table[k]
        for s0, s1 in segs:
            nxt[eid(s0, i, j)] = eid(s1, i, j)
    loops = []
    seen = set()
    for start in sorted(nxt.keys()):
        if start in seen:
            continue
        pts = []
        e = start
        while e not in seen and e in nxt:
            seen.add(e)
            pts.append(point(e))
            e = nxt[e]
        if len(pts) >= 3:
            P = np.asarray(pts, dtype=np.float64)
            # padded centre-index units to mm: centre index (i - 1) sits at origin + (i - 1 + 0.5) h
            loops.append(grid.origin + (P - 0.5) * grid.h)
    return loops


# ---------------------------------------------------------------- banded solver (no multi-threaded BLAS call)
def solve_spd_banded(A: np.ndarray, b: np.ndarray, w: int, cyclic: bool = False) -> np.ndarray:
    """Solve A x = b for a symmetric positive definite matrix A whose entries vanish beyond `w` off the diagonal
    (cyclically when `cyclic`). A cyclic band becomes a plain band of width 2 w + 1 in the interleaved order
    0, m-1, 1, m-2, ... Banded Cholesky in O(m w^2) with small element-wise products only: a multi-threaded BLAS
    solve stalls on a busy machine (0.2 s against 0.6 ms for m = 200 measured on 2026-11-24)."""
    m = A.shape[0]
    if cyclic:
        perm = np.empty(m, dtype=np.int64)
        k = np.arange(m)
        perm[0::2] = k[:(m + 1) // 2]
        perm[1::2] = (m - 1 - k)[:m // 2]
        A = A[np.ix_(perm, perm)]
        b = b[perm]
        w = 2 * w + 1
    L = np.zeros((m, m))
    for j in range(m):
        k0 = max(0, j - w)
        r = L[j, k0:j]
        s = A[j, j] - float(np.sum(r * r))
        if s <= 0.0:
            raise np.linalg.LinAlgError("matrix not positive definite")
        d = math.sqrt(s)
        L[j, j] = d
        i1 = min(m, j + w + 1)
        if i1 > j + 1:
            B = L[j + 1:i1, k0:j]
            L[j + 1:i1, j] = (A[j + 1:i1, j] - np.sum(B * r[None, :], axis=1)) / d
    y = np.zeros(b.shape, dtype=np.float64)
    for j in range(m):
        k0 = max(0, j - w)
        y[j] = (b[j] - np.sum(L[j, k0:j, None] * y[k0:j], axis=0)) / L[j, j]
    x = np.zeros_like(y)
    for j in range(m - 1, -1, -1):
        k1 = min(m, j + w + 1)
        x[j] = (y[j] - np.sum(L[j + 1:k1, j, None] * x[j + 1:k1], axis=0)) / L[j, j]
    if cyclic:
        out = np.empty_like(x)
        out[perm] = x
        return out
    return x


def blur(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """Separable Gaussian blur (edge values repeated), radius 3 sigma."""
    r = max(int(math.ceil(3 * sigma_px)), 1)
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma_px) ** 2)
    k /= k.sum()
    out = np.asarray(img, np.float64)
    for ax in (0, 1):
        P = np.pad(out, [(r, r) if a == ax else (0, 0) for a in (0, 1)], mode="edge")
        acc = np.zeros_like(out)
        n = out.shape[ax]
        for i, w in enumerate(k):
            sl = [slice(None), slice(None)]
            sl[ax] = slice(i, i + n)
            acc += w * P[tuple(sl)]
        out = acc
    return out


# ---------------------------------------------------------------- 2D convex hull (the one copy in wirerough)
def hull2d(P: np.ndarray) -> np.ndarray:
    """Convex hull of 2D points, counter-clockwise (monotone chain)."""
    P = np.unique(np.round(np.asarray(P, float).reshape(-1, 2), 9), axis=0)
    P = P[np.lexsort((P[:, 1], P[:, 0]))]

    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    lower, upper = half(P), half(P[::-1])
    return np.array(lower[:-1] + upper[:-1])


def in_convex(Q: np.ndarray, H: np.ndarray, margin: float) -> np.ndarray:
    """Points inside a counter-clockwise convex polygon H, or outside it by at most `margin`."""
    Q = np.asarray(Q, float).reshape(-1, 2)
    inside = np.ones(len(Q), dtype=bool)
    for a, b in zip(H, np.roll(H, -1, axis=0)):
        e = b - a
        n = np.array([e[1], -e[0]]) / max(float(np.hypot(e[0], e[1])), 1e-12)     # outward normal
        inside &= (Q[:, 0] - a[0]) * n[0] + (Q[:, 1] - a[1]) * n[1] <= margin
    return inside
