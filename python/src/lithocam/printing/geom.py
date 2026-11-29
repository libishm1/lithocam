# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Geometry for the robot slicer, numpy only (Manifold's CrossSection offsets when manifold3d is installed).

Meshes are triangle soups (n, 3, 3) in mm. Polygons are (n, 2) arrays without the closing point; a region is a list
of polygons read with the even-odd rule (outer boundaries and holes).
"""
from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------- meshes
def read_stl(path) -> np.ndarray:
    """Triangles (n, 3, 3) of a binary or ASCII STL."""
    data = Path(path).read_bytes()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                count=n)
            return rec["v"].astype(float)
    txt = data.decode("utf-8", errors="replace")
    v = [list(map(float, ln.split()[1:4])) for ln in txt.splitlines() if ln.strip().startswith("vertex")]
    return np.asarray(v, dtype=float).reshape(-1, 3, 3)


def write_stl(path, tris: np.ndarray) -> None:
    tris = np.asarray(tris, dtype=np.float32).reshape(-1, 3, 3)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(tris), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = nrm, tris
    Path(path).write_bytes(b"lithocam".ljust(80, b" ") + struct.pack("<I", len(tris)) + rec.tobytes())


def weld(tris: np.ndarray, tol: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """Indexed mesh (V, F) from a triangle soup, vertices merged on a `tol` grid."""
    P = np.asarray(tris, dtype=float).reshape(-1, 3)
    key = np.round(P / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return P[first], inv.reshape(-1, 3)


def cylinder_mesh(radius: float, height: float, n: int = 64, z0: float = 0.0, radius_top: Optional[float] = None,
                  twist_deg: float = 0.0, rings: int = 1) -> np.ndarray:
    """Closed (optionally tapered and twisted) cylinder as triangles, mm. A test and example part."""
    rt = radius if radius_top is None else radius_top
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    zs = np.linspace(z0, z0 + height, rings + 1)
    rows = []
    for k, z in enumerate(zs):
        t = k / rings
        r = radius + (rt - radius) * t
        tw = math.radians(twist_deg) * t
        rows.append(np.c_[r * np.cos(a + tw), r * np.sin(a + tw), np.full(n, z)])
    tris = []
    for k in range(rings):
        A, B = rows[k], rows[k + 1]
        for i in range(n):
            j = (i + 1) % n
            tris += [[A[i], A[j], B[j]], [A[i], B[j], B[i]]]
    cb, ct = np.array([0, 0, zs[0]]), np.array([0, 0, zs[-1]])
    for i in range(n):
        j = (i + 1) % n
        tris += [[cb, rows[0][j], rows[0][i]], [ct, rows[-1][i], rows[-1][j]]]
    return np.asarray(tris, dtype=float)


def box_mesh(sx: float, sy: float, sz: float, z0: float = 0.0) -> np.ndarray:
    x, y = sx / 2, sy / 2
    V = np.array([[-x, -y, z0], [x, -y, z0], [x, y, z0], [-x, y, z0],
                  [-x, -y, z0 + sz], [x, -y, z0 + sz], [x, y, z0 + sz], [-x, y, z0 + sz]])
    F = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7],
         [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    return V[np.asarray(F)]


def dome_mesh(radius: float, height: float, base: float = 0.0, n: int = 48, rings: int = 16) -> np.ndarray:
    """A solid spherical cap (dome) of base radius `radius` and cap height `height` standing on a cylinder of height
    `base`; mm. A non-planar test part."""
    R = (radius ** 2 + height ** 2) / (2 * height)
    zc = base + height - R
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    rows = []
    for k in range(rings + 1):
        r = radius * (1 - k / rings)
        z = zc + math.sqrt(max(R * R - r * r, 0.0))
        rows.append(np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)])
    tris = []
    for k in range(rings):
        A, B = rows[k], rows[k + 1]
        for i in range(n):
            j = (i + 1) % n
            tris += [[A[i], A[j], B[j]], [A[i], B[j], B[i]]]
    bot = np.c_[radius * np.cos(a), radius * np.sin(a), np.zeros(n)]
    if base > 0:
        for i in range(n):
            j = (i + 1) % n
            tris += [[bot[i], bot[j], rows[0][j]], [bot[i], rows[0][j], rows[0][i]]]
    c = np.zeros(3)
    for i in range(n):
        j = (i + 1) % n
        tris.append([c, bot[j], bot[i]])
    return np.asarray(tris, dtype=float)


# ---------------------------------------------------------------- slicing
def slice_mesh(V: np.ndarray, F: np.ndarray, z: float) -> List[np.ndarray]:
    """Closed loops (n, 2) where the plane at height z cuts the indexed mesh. Vertices lying on the plane are
    nudged up by 1e-7 mm so every crossing is a proper edge crossing."""
    zv = V[:, 2] - z
    zv = np.where(np.abs(zv) < 1e-7, 1e-7, zv)
    s = zv > 0
    cnt = s[F].sum(1)
    tri = np.where((cnt == 1) | (cnt == 2))[0]
    if len(tri) == 0:
        return []
    # each crossing triangle gives one segment between two crossed edges (identified by their vertex pair)
    seg_from, seg_to = {}, {}
    pts: Dict[Tuple[int, int], np.ndarray] = {}

    def ekey(a, b):
        return (a, b) if a < b else (b, a)

    def point(a, b):
        k = ekey(a, b)
        if k not in pts:
            t = zv[a] / (zv[a] - zv[b])
            pts[k] = V[a, :2] + t * (V[b, :2] - V[a, :2])
        return k

    for t in tri:
        f = F[t]
        e = []
        for i in range(3):
            a, b = int(f[i]), int(f[(i + 1) % 3])
            if s[a] != s[b]:
                e.append((a, b))
        if len(e) != 2:
            continue
        # orient: the segment goes from the edge leaving the upper side to the edge entering it, so outer loops run
        # counter-clockwise seen from +z for an outward-facing mesh
        (a0, b0), (a1, b1) = e
        k0, k1 = point(a0, b0), point(a1, b1)
        if s[a0] and not s[b0]:          # first edge goes down: segment from edge 1 to edge 0
            k0, k1 = k1, k0
        seg_from[k0] = k1
    loops = []
    used = set()
    for k in list(seg_from):
        if k in used:
            continue
        loop = [k]
        used.add(k)
        nxt = seg_from.get(k)
        while nxt is not None and nxt not in used:
            loop.append(nxt)
            used.add(nxt)
            nxt = seg_from.get(nxt)
        if len(loop) >= 3:
            loops.append(np.array([pts[q] for q in loop]))
    return loops


def area(P: np.ndarray) -> float:
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def perimeter(P: np.ndarray, closed: bool = True) -> float:
    Q = np.vstack([P, P[:1]]) if closed else P
    return float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum())


def inside(region: Sequence[np.ndarray], Q: np.ndarray) -> np.ndarray:
    """Even-odd point in region for points Q (m, 2)."""
    Q = np.asarray(Q, dtype=float).reshape(-1, 2)
    res = np.zeros(len(Q), dtype=bool)
    for P in region:
        A, B = P, np.roll(P, -1, axis=0)
        for (x0, y0), (x1, y1) in zip(A, B):
            c = (y0 > Q[:, 1]) != (y1 > Q[:, 1])
            if not c.any():
                continue
            xs = x0 + (Q[c, 1] - y0) * (x1 - x0) / (y1 - y0)
            hit = Q[c, 0] < xs
            idx = np.where(c)[0][hit]
            res[idx] = ~res[idx]
    return res


def simplify(P: np.ndarray, tol: float) -> np.ndarray:
    """Drop vertices of a closed loop within `tol` of the line through their neighbours (one pass)."""
    if len(P) < 4 or tol <= 0:
        return P
    keep = np.ones(len(P), bool)
    for _ in range(3):
        idx = np.where(keep)[0]
        if len(idx) < 4:
            break
        Q = P[idx]
        a, b = np.roll(Q, 1, 0), np.roll(Q, -1, 0)
        d = b - a
        L = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
        dist = np.abs(d[:, 0] * (Q[:, 1] - a[:, 1]) - d[:, 1] * (Q[:, 0] - a[:, 0])) / L
        drop = dist < tol
        drop[1::2] = False                         # never two neighbours in one pass
        if not drop.any():
            break
        keep[idx[drop]] = False
    return P[keep]


def offset(region: Sequence[np.ndarray], d: float, join: str = "miter") -> List[np.ndarray]:
    """Region grown (d > 0) or shrunk (d < 0) by |d| mm. Manifold's CrossSection (Clipper2) when installed, else a
    per-loop miter offset that is exact for convex loops and drops loops that turn inside out."""
    region = [np.asarray(P, float) for P in region if len(P) >= 3]
    if not region:
        return []
    try:
        import manifold3d as m3
        jt = {"miter": m3.JoinType.Miter, "round": m3.JoinType.Round, "square": m3.JoinType.Square}[join]
        cs = m3.CrossSection([P for P in region], m3.FillRule.EvenOdd).offset(d, jt, 2.0)
        return [np.asarray(P, float) for P in cs.to_polygons() if len(P) >= 3]
    except ImportError:
        pass
    out = []
    for P in region:
        # the right-hand normal points out of the material for ccw outer loops and cw holes alike
        a, b = np.roll(P, 1, 0), np.roll(P, -1, 0)
        t1 = P - a
        t2 = b - P
        t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
        t2 /= np.maximum(np.linalg.norm(t2, axis=1, keepdims=True), 1e-12)
        n1 = np.c_[t1[:, 1], -t1[:, 0]]
        n2 = np.c_[t2[:, 1], -t2[:, 0]]
        nb = n1 + n2
        nb /= np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-12)
        c = np.maximum(np.einsum("ij,ij->i", nb, n1), 0.5)
        Q = P + d * nb / c[:, None]
        if np.sign(area(Q)) == np.sign(area(P)) and abs(area(Q)) > 1e-9:
            out.append(Q)
    return out


def region_area(region: Sequence[np.ndarray]) -> float:
    return float(abs(sum(area(P) for P in region)))


# ---------------------------------------------------------------- polylines
def resample(P: np.ndarray, step: float, closed: bool = False) -> np.ndarray:
    """Points along a polyline at most `step` apart (the corners kept)."""
    P = np.asarray(P, float)
    Q = np.vstack([P, P[:1]]) if closed else P
    out = [Q[0]]
    for a, b in zip(Q[:-1], Q[1:]):
        L = float(np.linalg.norm(b - a))
        k = max(1, int(math.ceil(L / step)))
        for t in np.linspace(0, 1, k + 1)[1:]:
            out.append(a + (b - a) * t)
    return np.asarray(out)


def arc_param(P: np.ndarray) -> np.ndarray:
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]


def clip_lines(segs: np.ndarray, region: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Parts of segments (m, 2, 2) inside an even-odd region, as (2, 2) segments."""
    segs = np.asarray(segs, float).reshape(-1, 2, 2)
    if not len(segs) or not region:
        return []
    allp = np.vstack(region)
    lo, hi = allp.min(0), allp.max(0)
    smin, smax = segs.min(1), segs.max(1)
    keep = np.all(smax >= lo, axis=1) & np.all(smin <= hi, axis=1)
    segs = segs[keep]
    edges_a = np.vstack([P for P in region])
    edges_b = np.vstack([np.roll(P, -1, 0) for P in region])
    E = edges_b - edges_a
    pieces, mids = [], []
    for s in segs:
        p, q = s[0], s[1]
        d = q - p
        den = d[0] * E[:, 1] - d[1] * E[:, 0]
        ok = np.abs(den) > 1e-15
        w = edges_a - p
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(ok, (w[:, 0] * E[:, 1] - w[:, 1] * E[:, 0]) / np.where(ok, den, 1.0), np.nan)
            u = np.where(ok, (w[:, 0] * d[1] - w[:, 1] * d[0]) / np.where(ok, den, 1.0), np.nan)
        hit = ok & (u >= 0) & (u < 1) & (t > 0) & (t < 1)
        ts = np.sort(np.r_[0.0, t[hit], 1.0])
        for k in range(len(ts) - 1):
            if ts[k + 1] - ts[k] > 1e-9:
                pieces.append(np.array([p + d * ts[k], p + d * ts[k + 1]]))
                mids.append(p + d * (ts[k] + ts[k + 1]) / 2)
    if not pieces:
        return []
    ins = inside(region, np.asarray(mids))
    return [pc for pc, i in zip(pieces, ins) if i]


def hatch(region: Sequence[np.ndarray], spacing: float, angle_deg: float, phase: float = 0.0) -> List[np.ndarray]:
    """Parallel lines at `spacing` and `angle_deg` clipped to the region."""
    if not region:
        return []
    P = np.vstack(region)
    a = math.radians(angle_deg)
    u = np.array([math.cos(a), math.sin(a)])
    v = np.array([-u[1], u[0]])
    pu, pv = P @ u, P @ v
    k0 = math.floor((pv.min() - phase) / spacing)
    k1 = math.ceil((pv.max() - phase) / spacing)
    segs = []
    for k in range(k0, k1 + 1):
        c = phase + k * spacing
        segs.append([u * (pu.min() - 1) + v * c, u * (pu.max() + 1) + v * c])
    return clip_lines(np.asarray(segs), region)


def honeycomb(region: Sequence[np.ndarray], cell: float, angle_deg: float = 0.0) -> List[np.ndarray]:
    """Edges of a hexagonal tiling (side `cell` mm) clipped to the region, as segments."""
    if not region:
        return []
    P = np.vstack(region)
    s = cell
    w = math.sqrt(3) * s
    lo, hi = P.min(0) - 2 * s, P.max(0) + 2 * s
    segs = []
    a = math.radians(angle_deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    c = (lo + hi) / 2
    rad = float(np.linalg.norm(hi - lo)) / 2 + 2 * s
    rows = int(rad / (1.5 * s)) + 2
    cols = int(rad / w) + 2
    rr, qq = np.meshgrid(np.arange(-rows, rows + 1), np.arange(-cols, cols + 1), indexing="ij")
    cx = (qq * w + np.where(rr % 2 == 1, w / 2, 0.0)).ravel()
    cy = (rr * 1.5 * s).ravel()
    ang = np.radians(30 + 60 * np.arange(4))
    cor = np.stack([np.c_[cx + s * np.cos(a), cy + s * np.sin(a)] for a in ang], 1)    # (cells, 4, 2)
    # three edges per cell (corners 0-1, 1-2, 2-3): every edge of the tiling once
    segs = np.concatenate([cor[:, k:k + 2] for k in (0, 1, 2)])
    S = segs @ R.T + c
    return clip_lines(S, region)


def chain(segs: List[np.ndarray], start: Optional[np.ndarray] = None, join: float = 0.0) -> List[np.ndarray]:
    """Order segments nearest-first into polylines; consecutive segments closer than `join` mm are linked into one
    polyline (a short connecting move inside the region)."""
    if not segs:
        return []
    S = [np.asarray(s, float) for s in segs]
    left = list(range(len(S)))
    cur = np.zeros(2) if start is None else np.asarray(start, float)[:2]
    lines: List[List[np.ndarray]] = []
    A = np.array([s[0] for s in S])
    B = np.array([s[-1] for s in S])
    alive = np.ones(len(S), bool)
    while alive.any():
        da = np.linalg.norm(A - cur, axis=1)
        db = np.linalg.norm(B - cur, axis=1)
        da[~alive], db[~alive] = np.inf, np.inf
        i = int(np.argmin(np.minimum(da, db)))
        rev = db[i] < da[i]
        seg = S[i][::-1] if rev else S[i]
        dist = min(da[i], db[i])
        if lines and dist <= join:
            lines[-1].extend(list(seg))
        else:
            lines.append(list(seg))
        cur = seg[-1]
        alive[i] = False
    del left
    return [np.asarray(L) for L in lines]


def start_at(P: np.ndarray, seam: str, ref: Optional[np.ndarray] = None, angle_deg: float = 90.0) -> np.ndarray:
    """Turn a closed loop so it starts at its seam: "back" (largest y), "angle" (furthest along the direction
    angle_deg from the loop centre), "nearest" (closest to `ref`), "random"."""
    if seam == "nearest" and ref is not None:
        i = int(np.argmin(np.linalg.norm(P - np.asarray(ref)[:2], axis=1)))
    elif seam == "random":
        i = int(np.random.default_rng(len(P)).integers(len(P)))
    elif seam == "angle":
        a = math.radians(angle_deg)
        i = int(np.argmax((P - P.mean(0)) @ np.array([math.cos(a), math.sin(a)])))
    else:
        i = int(np.argmax(P[:, 1] + 1e-6 * P[:, 0]))
    return np.roll(P, -i, axis=0)


# ---------------------------------------------------------------- height fields
def heightfield(tris: np.ndarray, xs: np.ndarray, ys: np.ndarray, top: bool = True) -> np.ndarray:
    """Highest (top=True) or lowest z of the mesh over each grid point (len(ys), len(xs)); NaN off the part."""
    T = np.asarray(tris, float)
    Z = np.full((len(ys), len(xs)), np.nan)
    dx = xs[1] - xs[0] if len(xs) > 1 else 1.0
    dy = ys[1] - ys[0] if len(ys) > 1 else 1.0
    for t in T:
        a, b, c = t
        lo, hi = t[:, :2].min(0), t[:, :2].max(0)
        i0, i1 = int(np.searchsorted(xs, lo[0])), int(np.searchsorted(xs, hi[0], "right"))
        j0, j1 = int(np.searchsorted(ys, lo[1])), int(np.searchsorted(ys, hi[1], "right"))
        if i0 >= i1 or j0 >= j1:
            continue
        X, Y = np.meshgrid(xs[i0:i1], ys[j0:j1])
        v0, v1 = b[:2] - a[:2], c[:2] - a[:2]
        den = v0[0] * v1[1] - v0[1] * v1[0]
        if abs(den) < 1e-12:
            continue
        px, py = X - a[0], Y - a[1]
        l1 = (px * v1[1] - py * v1[0]) / den
        l2 = (v0[0] * py - v0[1] * px) / den
        ins = (l1 >= -1e-9) & (l2 >= -1e-9) & (l1 + l2 <= 1 + 1e-9)
        if not ins.any():
            continue
        z = a[2] + l1 * (b[2] - a[2]) + l2 * (c[2] - a[2])
        sub = Z[j0:j1, i0:i1]
        cur = np.where(np.isnan(sub), -np.inf if top else np.inf, sub)
        new = np.maximum(cur, np.where(ins, z, -np.inf)) if top else np.minimum(cur, np.where(ins, z, np.inf))
        new = np.where(np.isfinite(new), new, np.nan)
        Z[j0:j1, i0:i1] = new
    del dx, dy
    return Z


def sample_grid(Z: np.ndarray, xs: np.ndarray, ys: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Bilinear sample of a height field at points P (m, 2); NaN cells propagate."""
    P = np.asarray(P, float).reshape(-1, 2)
    fx = np.clip((P[:, 0] - xs[0]) / (xs[1] - xs[0]), 0, len(xs) - 1.000001)
    fy = np.clip((P[:, 1] - ys[0]) / (ys[1] - ys[0]), 0, len(ys) - 1.000001)
    i, j = np.floor(fx).astype(int), np.floor(fy).astype(int)
    tx, ty = fx - i, fy - j
    z00, z10 = Z[j, i], Z[j, i + 1]
    z01, z11 = Z[j + 1, i], Z[j + 1, i + 1]
    out = (z00 * (1 - tx) + z10 * tx) * (1 - ty) + (z01 * (1 - tx) + z11 * tx) * ty
    # near an edge, fall back to the nearest valid corner
    bad = np.isnan(out)
    if bad.any():
        cs = np.stack([z00, z10, z01, z11], 1)[bad]
        out[bad] = np.array([np.nan if np.all(np.isnan(c)) else np.nanmax(c) for c in cs])
    return out
