# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Statue milling on a robot with a turntable (numpy only): setup planning, roughing in any setup frame on the leftover
voxel stock, holder clearance against the stock, 5-axis ball finishing on the mesh, rest and pencil with a tapered
ball, and feature tracing with a V tool. docs/STATUE_MILLING.md says which paper each method follows.

Frames and units. Millimetres. The part frame is the work frame with the table at angle 0: z up, the table top at
z = 0, the table axis through the origin. A tool axis points from the tip to the holder. A setup is a table angle and a
tool tilt: the robot holds the tool tilted `tilt` from vertical towards itself, and the table turns the part so the
side to cut faces the robot. `facing_deg` is the direction from the table axis to the robot base, in the work frame.
In the part frame a setup's tool axis is

    a = Rz(-table) (sin(tilt) u + cos(tilt) z),   u = (cos facing, sin facing, 0).

Tool moves are (kind, tip point, axis[, attributes]) as in studio/cam.py, in the part frame. A move with the table as
a coordinated axis carries {"e1": table angle in degrees}.

Approximations, stated once:
* Visibility and the roughing height fields come from a z-buffer of the mesh on a square grid (`cell`); pixels are
  sampled at their centres and vertices are splatted, so a feature narrower than a cell can be missed.
* A tool body is a stack of cylinders (flutes, shank, collet nut, spindle) or a cone (taper, V tool). Its clearance
  is checked on a voxel distance field of the part and the table (to about 0.3 cell) with a margin.
* The ball contact and the gouge checks use the exact point-to-triangle distance.
* The planner's own stock after a roughing setup is a voxel carve of the tool footprint per level; the stock
  simulation of the posted program (studio.process) is the verified leftover.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import fastnp as _fastnp
from .sdfstock import SdfStock, _axis_scan

Move = tuple
_Z = np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------- data cache (downloads stay outside the repository)
def cache_dir() -> Path:
    """User cache folder for downloaded data: %LOCALAPPDATA%/lithocam/data on Windows, $XDG_CACHE_HOME/lithocam or
    ~/.cache/lithocam elsewhere. Station files write it as ${LITHOCAM_DATA}."""
    if os.environ.get("LITHOCAM_DATA"):
        return Path(os.environ["LITHOCAM_DATA"])
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "lithocam" / "data"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "lithocam"


def expand_data_path(p: str) -> str:
    """A station path with ${LITHOCAM_DATA} replaced by cache_dir()."""
    return str(p).replace("${LITHOCAM_DATA}", str(cache_dir())) if "${LITHOCAM_DATA}" in str(p) else str(p)


# ---------------------------------------------------------------- mesh basics
def weld(tris, decimals: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Shared vertices (V, F) of a triangle soup (n, 3, 3); degenerate faces dropped."""
    P = np.asarray(tris, dtype=float).reshape(-1, 3)
    V, inv = np.unique(np.round(P, decimals), axis=0, return_inverse=True)
    F = np.asarray(inv).reshape(-1, 3)
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return V, F[keep]


def y_up_to_z_up(V) -> np.ndarray:
    """glTF axes (y up, z to the viewer) to the part frame (z up): (x, y, z) -> (x, -z, y). The front of a glTF model
    then faces -y."""
    V = np.asarray(V, dtype=float)
    return np.c_[V[:, 0], -V[:, 2], V[:, 1]]


def place_on_table(V, height: float) -> np.ndarray:
    """Scale to `height` mm, centre the xy box on the table axis, base on z = 0."""
    V = np.asarray(V, dtype=float)
    V = V * (float(height) / float(np.ptp(V[:, 2])))
    lo, hi = V.min(0), V.max(0)
    return V - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]


def decimate(V, F, tolerance: float) -> Tuple[np.ndarray, np.ndarray]:
    """Fewer triangles within `tolerance` mm of the surface: manifold3d Manifold.simplify (keeps a closed manifold
    closed). Needs manifold3d. LITHOCAM_SIMPLIFY=meshopt: meshsimplify.decimate instead (meshoptimizer, deviation
    measured; docs/TOLERANCE.md)."""
    if os.environ.get("LITHOCAM_SIMPLIFY", "").strip().lower() == "meshopt":
        from .meshsimplify import decimate as _measured_decimate
        return _measured_decimate(V, F, tolerance)
    from .meshfix import to_manifold
    m = to_manifold(V, F)
    if str(m.status()).split(".")[-1] != "NoError":
        raise ValueError("decimate: the mesh is not a closed manifold ({})".format(m.status()))
    s = m.simplify(float(tolerance)).to_mesh()
    return np.asarray(s.vert_properties, dtype=float)[:, :3], np.asarray(s.tri_verts, dtype=np.int64)


def face_geometry(V, F) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centroids, unit normals and areas of the faces."""
    A = V[F]
    c = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    ln = np.linalg.norm(c, axis=1)
    return A.mean(1), c / np.maximum(ln, 1e-30)[:, None], 0.5 * ln


def vertex_normals(V, F) -> np.ndarray:
    """Area-weighted vertex normals."""
    A = V[F]
    c = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    # np.add.at over the corners k = 0, 1, 2 in turn, as one np.bincount per component over the corners in the same
    # order (the same float64 sums)
    N = _fastnp.scatter_add(len(V), np.asarray(F, np.int64).T.reshape(-1), np.tile(c, (3, 1)))
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)


# One-sided planning mesh (2026-11-22). A decimated mesh lies on both sides of the scan it came from (the example
# statue at 0.6 mm: 5.6 % of the scan's vertices more than 0.3 mm outside the planning mesh, the planning surface up
# to 1.29 mm inside the scan), and a tool path planned on it cuts into the part wherever it lies inside. Measured on
# that statue: the decimation saves nothing worth it (150,000 scan triangles; the decimated and closed planning mesh
# has 199,894, the scan closed without decimation 245,460), and pushing a decimated mesh back out of the scan does
# not converge in narrow folds (tried twice, 2026-11-22: after 60 rounds 273 samples still up to 1.4 mm inside and
# 1,021 faces turned over). So the one-sided planning mesh is the scan itself, not decimated, with the machinable
# closing where asked (statue.machinable only adds material and keeps the scan's triangles elsewhere), and without
# the loose pieces the closing leaves (main_body).
def main_body(V, F):
    """The largest body of a closed mesh that is several bodies: (V, F, report). statue.machinable unites its fill
    with the part, but fill pieces that do not reach the part stay as bodies of their own (the example statue:
    about 2,400 of them, under 4 cm3 together, most of them floating in grooves outside the scan, a few inside
    it). They are not part of the part: a planning mesh keeps the largest body only. The report holds the bodies
    found, the triangles and volume kept, and the volume and largest single volume left out (mm3). The vertices
    pass through float32 (manifold3d): they move by less than 1e-4 mm on a part of a metre."""
    from .meshfix import to_manifold
    m = to_manifold(np.asarray(V, float), np.asarray(F, np.int64))
    if str(m.status()).split(".")[-1] != "NoError":
        raise ValueError("main_body: the mesh is not a closed manifold ({})".format(m.status()))
    parts = sorted(m.decompose(), key=lambda q: -abs(q.volume()))
    mesh = parts[0].to_mesh()
    V1 = np.asarray(mesh.vert_properties, dtype=float)[:, :3]
    F1 = np.asarray(mesh.tri_verts, dtype=np.int64)
    rest = [abs(q.volume()) for q in parts[1:]]
    return V1, F1, {"bodies": len(parts), "triangles": int(len(F1)), "volume_mm3": float(abs(parts[0].volume())),
                    "other_bodies": len(rest), "other_bodies_volume_mm3": float(sum(rest)),
                    "other_body_largest_mm3": float(max(rest)) if rest else 0.0,
                    "other_bodies_triangles": int(sum(q.num_tri() for q in parts[1:]))}


def table_mesh(radius: float, height: float = 40.0, n: int = 48) -> Tuple[np.ndarray, np.ndarray]:
    """The turntable top as a closed prism: radius mm, from z = -height to 0."""
    a = 2 * np.pi * np.arange(n) / n
    ring = np.c_[radius * np.cos(a), radius * np.sin(a)]
    V = np.vstack([np.c_[ring, np.zeros(n)], np.c_[ring, np.full(n, -height)], [[0, 0, 0], [0, 0, -height]]])
    F = []
    for k in range(n):
        j = (k + 1) % n
        F += [(2 * n, k, j), (2 * n + 1, n + j, n + k), (k, n + k, n + j), (k, n + j, j)]
    return V, np.asarray(F, dtype=np.int64)


def merge_meshes(*meshes) -> Tuple[np.ndarray, np.ndarray]:
    Vs, Fs, off = [], [], 0
    for V, F in meshes:
        Vs.append(np.asarray(V, float))
        Fs.append(np.asarray(F, np.int64) + off)
        off += len(V)
    return np.vstack(Vs), np.vstack(Fs)


# ---------------------------------------------------------------- frames and setups
def frame_z(d) -> np.ndarray:
    """Rows x', y', z' of a frame whose z' is the unit vector d; x' is horizontal when d is not vertical. R @ p gives
    setup coordinates, R.T @ p' part coordinates."""
    d = np.asarray(d, dtype=float)
    d = d / np.linalg.norm(d)
    if abs(d[2]) < 0.999:
        e1 = np.cross(_Z, d)
        e1 /= np.linalg.norm(e1)
    else:
        e1 = np.array([1.0, 0.0, 0.0])
        e1 = e1 - d * (e1 @ d)
        e1 /= np.linalg.norm(e1)
    return np.array([e1, np.cross(d, e1), d])


def rot_z(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def facing_axis(table_deg: float, tilt_deg: float, facing_deg: float) -> np.ndarray:
    """Tool axis in the part frame of a setup: tilted `tilt_deg` from vertical towards the robot, the table at
    `table_deg`."""
    f, t = math.radians(facing_deg), math.radians(tilt_deg)
    a = np.array([math.sin(t) * math.cos(f), math.sin(t) * math.sin(f), math.cos(t)])
    return rot_z(-table_deg) @ a


def table_for_axis(axis, facing_deg: float, default: float = 0.0) -> float:
    """Table angle (deg, in (-180, 180]) that turns the axis's horizontal part towards the robot; `default` for a
    vertical axis."""
    a = np.asarray(axis, dtype=float)
    if math.hypot(a[0], a[1]) < 1e-6:
        return float(default)
    return float(math.remainder(facing_deg - math.degrees(math.atan2(a[1], a[0])), 360.0))


def tilt_of(axis) -> float:
    """Angle of the axis from vertical, deg."""
    a = np.asarray(axis, dtype=float)
    return math.degrees(math.acos(max(-1.0, min(1.0, a[2] / np.linalg.norm(a)))))


# ---------------------------------------------------------------- z-buffer and dilation
@dataclass
class Grid2:
    """Square pixel grid: pixel (i, j) centre at lo + (i, j) * cell."""
    lo: np.ndarray
    cell: float
    shape: Tuple[int, int]

    @staticmethod
    def around(xy_lo, xy_hi, cell: float, pad: int = 2) -> "Grid2":
        lo = np.asarray(xy_lo, float) - pad * cell
        n = np.ceil((np.asarray(xy_hi, float) - lo) / cell).astype(int) + 1 + pad
        return Grid2(lo, float(cell), (int(n[0]), int(n[1])))

    def ij(self, xy) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nearest pixel of points (n, 2); third value: inside the grid."""
        q = np.rint((np.asarray(xy, float) - self.lo) / self.cell).astype(np.int64)
        ok = (q[:, 0] >= 0) & (q[:, 0] < self.shape[0]) & (q[:, 1] >= 0) & (q[:, 1] < self.shape[1])
        return np.clip(q[:, 0], 0, self.shape[0] - 1), np.clip(q[:, 1], 0, self.shape[1] - 1), ok

    def xy(self, i, j) -> np.ndarray:
        return np.c_[self.lo[0] + self.cell * np.asarray(i, float), self.lo[1] + self.cell * np.asarray(j, float)]


def zbuffer(P, F, grid: Grid2) -> np.ndarray:
    """Highest z of the triangles (P in the view frame, z towards the viewer) over each pixel centre; -inf where
    none. Vertices are splatted too, so a triangle smaller than a pixel still counts."""
    P = np.asarray(P, float)
    F = np.asarray(F, np.int64)
    nx, ny = grid.shape
    H = np.full(nx * ny, -np.inf)
    u = (P[:, 0] - grid.lo[0]) / grid.cell
    v = (P[:, 1] - grid.lo[1]) / grid.cell
    pu, pv, pz = u[F], v[F], P[F, 2]
    i0 = np.maximum(np.ceil(pu.min(1)).astype(np.int64), 0)
    i1 = np.minimum(np.floor(pu.max(1)).astype(np.int64), nx - 1)
    j0 = np.maximum(np.ceil(pv.min(1)).astype(np.int64), 0)
    j1 = np.minimum(np.floor(pv.max(1)).astype(np.int64), ny - 1)
    wi, wj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
    cnt = wi * wj
    tri = np.nonzero(cnt > 0)[0]
    if len(tri):
        csum = np.cumsum(cnt[tri])
        start = 0
        while start < len(tri):
            base = csum[start - 1] if start else 0
            stop = max(int(np.searchsorted(csum, base + 2_000_000, side="right")), start + 1)
            tt = tri[start:stop]
            c = cnt[tt]
            rep = np.repeat(np.arange(len(tt)), c)
            loc = np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
            ii = i0[tt][rep] + loc // wj[tt][rep]
            jj = j0[tt][rep] + loc % wj[tt][rep]
            a0u, a0v = pu[tt, 0][rep], pv[tt, 0][rep]
            a1u, a1v = pu[tt, 1][rep], pv[tt, 1][rep]
            a2u, a2v = pu[tt, 2][rep], pv[tt, 2][rep]
            det = (a1u - a0u) * (a2v - a0v) - (a1v - a0v) * (a2u - a0u)
            ok = np.abs(det) > 1e-12
            det = np.where(ok, det, 1.0)
            w0 = ((a1u - ii) * (a2v - jj) - (a1v - jj) * (a2u - ii)) / det
            w1 = ((a2u - ii) * (a0v - jj) - (a2v - jj) * (a0u - ii)) / det
            w2 = 1.0 - w0 - w1
            ok &= (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
            z = w0 * pz[tt, 0][rep] + w1 * pz[tt, 1][rep] + w2 * pz[tt, 2][rep]
            np.maximum.at(H, (ii * ny + jj)[ok], z[ok])
            start = stop
    iv, jv = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
    ok = (iv >= 0) & (iv < nx) & (jv >= 0) & (jv < ny)
    np.maximum.at(H, (iv * ny + jv)[ok], P[ok, 2])
    return H.reshape(nx, ny)


def _shift_max(A: np.ndarray, r: int, axis: int, op=np.maximum) -> np.ndarray:
    """Max (or `op`: np.maximum or np.logical_or) over a window [-r, r] along one axis, clipped at the array's ends.
    Doubling windows (2026-12-04): G[i] = op over A[i .. i + r] (clipped) in log2(r) passes, then out[i] =
    op(G[i], G[max(i - r, 0)]); the op is exact, commutative and idempotent, so every value equals the one of the
    2 r shifted passes this replaced (tests/test_rough_chain_cache.py holds that version and compares). Equal values
    whose bits differ (-0.0 and 0.0; NaN payloads) would come out by another order, so an array that holds -0.0 or a
    NaN takes the shifted passes."""
    n = A.shape[axis]
    r = min(int(r), n - 1)
    if r <= 0:
        return A.copy()
    if _ties_differ(A):
        out = A.copy()
        for s in range(1, r + 1):
            lo = [slice(None)] * A.ndim
            hi = [slice(None)] * A.ndim
            lo[axis], hi[axis] = slice(0, n - s), slice(s, n)
            lo, hi = tuple(lo), tuple(hi)
            out[lo] = op(out[lo], A[hi])
            out[hi] = op(out[hi], A[lo])
        return out
    return _window_op(A, r, axis, op)


def _ties_differ(A: np.ndarray) -> bool:
    """A float array holding -0.0 or a NaN: equal values whose bits differ, where the order of a max shows."""
    return A.dtype.kind == "f" and bool(np.isnan(A).any() or (np.signbit(A) & (A == 0)).any())


def _window_op(A: np.ndarray, r: int, axis: int, op) -> np.ndarray:
    """_shift_max by doubling windows for 0 < r < A.shape[axis] on an array without -0.0 or NaN (not checked here).
    2026-12-04: the tail rows are copied instead of the whole array per pass, and the last step slices instead of
    take; every value comes from the same op on the same two values."""
    n = A.shape[axis]
    pre = (slice(None),) * axis
    G, p, w = A, 1, r + 1                 # G: op over the p values from each index on (clipped at the end)
    while p < w:
        d = min(p, w - p)                 # extend the window by d: [i, i + p) and [i + d, i + d + p)
        H = np.empty_like(G)
        op(G[pre + (slice(0, n - d),)], G[pre + (slice(d, n),)], out=H[pre + (slice(0, n - d),)])
        H[pre + (slice(n - d, n),)] = G[pre + (slice(n - d, n),)]
        G, p = H, p + d
    out = np.empty_like(G)               # out[i] = op(G[i], G[max(i - r, 0)])
    op(G[pre + (slice(r, n),)], G[pre + (slice(0, n - r),)], out=out[pre + (slice(r, n),)])
    op(G[pre + (slice(0, r),)], G[pre + (slice(0, 1),)], out=out[pre + (slice(0, r),)])
    return out


def dilate(A: np.ndarray, radius_cells: float) -> np.ndarray:
    """Max of a 2D grid over a disc of `radius_cells` (float or bool). The disc is covered by four rectangles (a
    staircase outside the circle), so the result is conservative by under 8 % of the radius at the diagonals.
    2026-12-04: -0.0 and NaN are looked for once (a pass along one axis only holds values of A); an array without
    them takes _window_op directly, else _shift_max as before."""
    r = float(radius_cells)
    if r <= 0:
        return A.copy()
    op = np.logical_or if A.dtype == bool else np.maximum
    sm = _shift_max if _ties_differ(A) else _window_any
    out = None
    m = 4
    for k in range(m):
        a = int(math.ceil(r * math.cos(math.radians(90.0 * k / m)) - 1e-9))
        b = int(math.ceil(r * math.sin(math.radians(90.0 * (k + 1) / m)) - 1e-9))
        D = sm(sm(A, a, 0, op), b, 1, op)
        out = D if out is None else op(out, D, out=out)
    return out


def _window_any(A: np.ndarray, r: int, axis: int, op) -> np.ndarray:
    """_shift_max for an array known to hold no -0.0 or NaN (the clipping and r <= 0 of _shift_max)."""
    r = min(int(r), A.shape[axis] - 1)
    if r <= 0:
        return A.copy()
    return _window_op(A, r, axis, op)


def zbuffer_max(P, F, grid: Grid2) -> np.ndarray:
    """The highest z of the triangles (P in the view frame) over each pixel's closed square (side grid.cell about
    its centre); -inf where no triangle comes. A conservative raster: z is linear on a triangle, so its highest point
    over a square is a corner of the triangle's piece in the square, which is a triangle vertex in the square, a
    square corner in the triangle, or a triangle edge crossing a square side; all three are taken (inclusive by 1e-9
    of a cell, and the value rounded up). A triangle seen edge on (vertical) has no square corner inside; its highest
    point over the square is a vertex or an edge crossing a side's plane. So no point of a triangle stands over a
    square higher than the square's value (zbuffer samples the centres only)."""
    P = np.asarray(P, float)
    F = np.asarray(F, np.int64)
    nx, ny = grid.shape
    H = np.full(nx * ny, -np.inf)
    if not len(F):
        return H.reshape(nx, ny)
    e = 1e-9
    u = (P[:, 0] - grid.lo[0]) / grid.cell
    v = (P[:, 1] - grid.lo[1]) / grid.cell
    pu, pv, pz = u[F], v[F], P[F, 2]
    i0 = np.maximum(np.ceil(pu.min(1) - 0.5 - e).astype(np.int64), 0)
    i1 = np.minimum(np.floor(pu.max(1) + 0.5 + e).astype(np.int64), nx - 1)
    j0 = np.maximum(np.ceil(pv.min(1) - 0.5 - e).astype(np.int64), 0)
    j1 = np.minimum(np.floor(pv.max(1) + 0.5 + e).astype(np.int64), ny - 1)
    # the plane z = z0 + gu (u - u0) + gv (v - v0) and barycentric weights, for triangles seen from above
    du1, dv1, dz1 = pu[:, 1] - pu[:, 0], pv[:, 1] - pv[:, 0], pz[:, 1] - pz[:, 0]
    du2, dv2, dz2 = pu[:, 2] - pu[:, 0], pv[:, 2] - pv[:, 0], pz[:, 2] - pz[:, 0]
    det = du1 * dv2 - du2 * dv1
    flat = np.abs(det) > 1e-9 * np.maximum(np.abs(du1 * dv2) + np.abs(du2 * dv1), 1e-300)
    dsafe = np.where(flat, det, 1.0)
    wi, wj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
    # 2026-12-04: the triangles go in blocks of one padded size of their square range (wi, wj up to 4 as they are,
    # larger ones up to the next power of two), so every term is an array op over (triangle, square) or (triangle,
    # corner / side line) without gathers. Each candidate value is the same arithmetic on the same operands as
    # before (half-integer corner and side coordinates are exact, so a corner or line shared by two squares has one
    # value), taken into the same (triangle, square) under the same test; the max per (triangle, square) does not
    # depend on the order (NaN stays NaN and is dropped; -0.0 and 0.0 both round up to 1e-9 below); squares of the
    # padding are dropped before the scatter. tests/test_rough_chain_cache.py holds the version before.
    tri = np.nonzero((wi > 0) & (wj > 0))[0]
    if len(tri):
        def padded(w):
            return np.where(w <= 4, w, 2 ** np.ceil(np.log2(np.maximum(w, 1))).astype(np.int64))
        pa, pb = padded(wi[tri]), padded(wj[tri])
        key = pa * (int(pb.max()) + 1) + pb
        order = np.argsort(key, kind="stable")
        tri, key = tri[order], key[order]
        cuts = np.r_[0, np.nonzero(key[1:] != key[:-1])[0] + 1, len(tri)]
        for s0, s1 in zip(cuts[:-1], cuts[1:]):
            a, b = int(pa[order[s0]]), int(pb[order[s0]])
            step = max(1_000_000 // ((a + 1) * (b + 1)), 1)
            for c0 in range(s0, s1, step):
                _zbm_block(H, tri[c0:min(c0 + step, s1)], a, b, ny, e, pu, pv, pz, i0, j0, wi, wj, flat, dsafe,
                           du1, dv1, dz1, du2, dv2, dz2)
    return H.reshape(nx, ny)


def _zbm_block(H, T, a, b, ny, e, pu, pv, pz, i0, j0, wi, wj, flat, dsafe, du1, dv1, dz1, du2, dv2, dz2) -> None:
    """zbuffer_max for the triangles T, whose square ranges fit a x b squares from (i0, j0): z per (square row,
    square column, triangle), the triangle axis last (long inner loops), rounded up, taken into H (squares beyond
    the triangle's own range are dropped)."""
    I0, J0 = i0[T], j0[T]
    ra, rb = np.arange(a)[:, None], np.arange(b)[:, None]
    ii = (I0 + ra).astype(float)                                     # (a, n): the squares' centres
    jj = (J0 + rb).astype(float)                                     # (b, n)
    U, W, Z = pu[T].T.copy(), pv[T].T.copy(), pz[T].T.copy()         # (3, n)
    z = np.full((a, b, len(T)), -np.inf)
    for k in range(3):                                               # triangle vertices in the square
        ok = (np.abs(U[k] - ii) <= 0.5 + e)[:, None, :] & (np.abs(W[k] - jj) <= 0.5 + e)[None, :, :]
        np.maximum(z, Z[k], out=z, where=ok)
    # square corners in the triangle (seen from above): corner (ka, kb) is ii + su, jj + sv of the squares beside it
    cu = ((I0 + np.arange(a + 1)[:, None]).astype(float) - 0.5) - U[0]      # (a + 1, n)
    cv = ((J0 + np.arange(b + 1)[:, None]).astype(float) - 0.5) - W[0]      # (b + 1, n)
    cu, cv = cu[:, None, :], cv[None, :, :]
    ds = dsafe[T]
    w1 = (cu * dv2[T] - du2[T] * cv) / ds                            # (a + 1, b + 1, n)
    w2 = (du1[T] * cv - cu * dv1[T]) / ds
    ok = flat[T] & (w1 >= -e) & (w2 >= -e) & (w1 + w2 <= 1 + e)
    val = Z[0] + w1 * dz1[T] + w2 * dz2[T]
    for sa in (0, 1):
        for sb in (0, 1):
            np.maximum(z, val[sa:sa + a, sb:sb + b], out=z, where=ok[sa:sa + a, sb:sb + b])
    # triangle edges across the square sides: side line l is C_ + side of the squares l - 1 (+0.5) and l (-0.5)
    for ax in (0, 1):
        A_, B_ = (U, W) if ax == 0 else (W, U)
        L0, nl, D_ = (I0, a, jj) if ax == 0 else (J0, b, ii)          # D_: the other centre coordinate
        x = (L0 + np.arange(nl + 1)[:, None]).astype(float) - 0.5    # (nl + 1, n)
        for p, q in ((0, 1), (1, 2), (2, 0)):
            d = A_[q] - A_[p]
            nz = np.abs(d) > 1e-15
            dd = np.where(nz, d, 1.0)
            t = (x - A_[p]) / dd
            okt = nz & (t >= -e) & (t <= 1 + e)
            if not okt.any():
                continue
            o = B_[p] + t * (B_[q] - B_[p])
            vz = Z[p] + np.clip(t, 0.0, 1.0) * (Z[q] - Z[p])
            ok = okt[:, None, :] & (np.abs(o[:, None, :] - D_[None, :, :]) <= 0.5 + e)   # (nl + 1, other, n)
            for s in (0, 1):
                if ax == 0:
                    np.maximum(z, vz[s:s + a, None, :], out=z, where=ok[s:s + a])
                else:
                    np.maximum(z, vz[None, s:s + b, :], out=z, where=ok[s:s + b].transpose(1, 0, 2))
    m = np.isfinite(z) & (ra[:, :, None] < wi[T]) & (rb[None, :, :] < wj[T])
    z[m] += 1e-9 * (1.0 + np.abs(z[m]))                              # rounding stays on the high side
    np.maximum.at(H, ((I0 + ra)[:, None, :] * ny + (J0 + rb)[None, :, :])[m], z[m])


def dilate_square(A: np.ndarray, radius_cells: float) -> np.ndarray:
    """Max of a 2D float grid over every pixel whose closed square lies within `radius_cells` of the closed square
    of the pixel itself: offsets (di, dj) with hypot(max(|di| - 1, 0), max(|dj| - 1, 0)) <= radius. Exact for a
    point anywhere in the one square and a point anywhere in the other (no staircase, no extra cell)."""
    R = float(radius_cells)
    if R < 0:
        return A.copy()
    K = int(math.floor(R + 1e-12)) + 1
    out = np.full(A.shape, -np.inf)
    n1 = A.shape[1]
    sm = _shift_max if _ties_differ(A) else _window_any      # 2026-12-04: one look for -0.0 / NaN, one pass per w
    done = {}
    for dj in range(-K, K + 1):
        e = max(abs(dj) - 1, 0)
        if e > R + 1e-12:
            continue
        w = 1 + int(math.floor(math.sqrt(max(R * R - e * e, 0.0)) + 1e-12))
        if w not in done:
            done[w] = sm(A, w, 0, np.maximum)
        D = done[w]
        if dj >= 0:
            out[:, :n1 - dj] = np.maximum(out[:, :n1 - dj], D[:, dj:])
        else:
            out[:, -dj:] = np.maximum(out[:, -dj:], D[:, :n1 + dj])
    return out


# ---------------------------------------------------------------- voxel occupancy and a bounded distance field
def occupancy(V, F, origin, cell: float, shape) -> np.ndarray:
    """Inside test of a closed mesh at the voxel centres origin + index * cell (ray parity along x, y and z, two
    votes of three, as SdfStock.from_mesh). The parity per axis comes from `_axis_parity`, bit for bit the inside
    flag of sdfstock._axis_scan without its distances (`_occupancy_scan` is the reference)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    votes = np.zeros(tuple(shape), dtype=np.int8)
    for axis in range(3):
        votes += _axis_parity(V, F, np.asarray(origin, float), float(cell), tuple(shape), axis).view(np.int8)
    return votes >= 2


def _occupancy_scan(V, F, origin, cell: float, shape) -> np.ndarray:
    """The reference of `occupancy` (the code before 2026-11-21 speed4): sdfstock._axis_scan per axis."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    votes = np.zeros(tuple(shape), dtype=np.int8)
    for axis in range(3):
        _, ins = _axis_scan(V, F, np.asarray(origin, float), float(cell), tuple(shape), axis)
        votes += ins.astype(np.int8)
    return votes >= 2


def _axis_parity(V, F, origin, cell, shape, axis) -> np.ndarray:
    """The inside flag of sdfstock._axis_scan (crossing parity along the grid lines parallel to `axis`, grid layout,
    bool), without the distance. The crossings are found by the same code; _axis_scan then sorts the keys
    key = line * K + clip(t) + 4 and counts, per sample k, the keys below line * K + k + 4 (searchsorted). Here each
    crossing instead toggles the first sample whose key it is below, and a running sum along the line gives the
    parity. The first such sample is found by the same float comparison (key < line * K + k + 4, both sides the same
    float64 values as in _axis_scan; the right side is an exact integer), so the flags are bit for bit the same."""
    u, v = (axis + 1) % 3, (axis + 2) % 3
    nu, nv, na = shape[u], shape[v], shape[axis]
    A = V[F]
    pu = (A[..., u] - origin[u]) / cell - 1.7e-3
    pv = (A[..., v] - origin[v]) / cell - 2.9e-3
    pz = (A[..., axis] - origin[axis]) / cell
    i0 = np.maximum(np.ceil(pu.min(1)).astype(np.int64), 0)
    i1 = np.minimum(np.floor(pu.max(1)).astype(np.int64), nu - 1)
    j0 = np.maximum(np.ceil(pv.min(1)).astype(np.int64), 0)
    j1 = np.minimum(np.floor(pv.max(1)).astype(np.int64), nv - 1)
    wi, wj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
    cnt = wi * wj
    tri = np.nonzero(cnt > 0)[0]
    L = nu * nv
    K = na + 8.0
    slots = []
    if len(tri):
        csum = np.cumsum(cnt[tri])
        start = 0
        while start < len(tri):
            base = csum[start - 1] if start else 0
            stop = int(np.searchsorted(csum, base + 4_000_000, side="right"))
            stop = max(stop, start + 1)
            tt = tri[start:stop]
            c = cnt[tt]
            tot = int(c.sum())
            rep = np.repeat(np.arange(len(tt)), c)
            loc = np.arange(tot) - np.repeat(np.cumsum(c) - c, c)
            w = wj[tt][rep]
            ii = i0[tt][rep] + loc // w
            jj = j0[tt][rep] + loc % w
            a0, a1, a2 = (pu[tt, 0][rep], pv[tt, 0][rep]), (pu[tt, 1][rep], pv[tt, 1][rep]), (pu[tt, 2][rep], pv[tt, 2][rep])
            det = (a1[0] - a0[0]) * (a2[1] - a0[1]) - (a1[1] - a0[1]) * (a2[0] - a0[0])
            ok = np.abs(det) > 1e-14
            det = np.where(ok, det, 1.0)
            w0 = ((a1[0] - ii) * (a2[1] - jj) - (a1[1] - jj) * (a2[0] - ii)) / det
            w1 = ((a2[0] - ii) * (a0[1] - jj) - (a2[1] - jj) * (a0[0] - ii)) / det
            w2 = 1.0 - w0 - w1
            ok &= (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            z = w0 * pz[tt, 0][rep] + w1 * pz[tt, 1][rep] + w2 * pz[tt, 2][rep]
            lid = (ii * nv + jj)[ok]
            B = lid * K                                      # exact integers (float64), as in _axis_scan
            key = B + np.clip(z[ok], -3.5, na + 2.5) + 4.0   # the same float64 key as _axis_scan
            # first sample k with key < B + k + 4 (exact integer right side): start from the rounded estimate and
            # correct it by the comparison itself, so a key within roundoff of a sample decides as in _axis_scan
            k = np.floor(key - B - 4.0).astype(np.int64) + 1
            for _ in range(2):
                up = key >= B + k + 4.0
                k += up
                dn = key < B + (k - 1) + 4.0
                k -= dn
            k = np.clip(k, 0, na)                            # k = na: the crossing toggles no sample of the line
            slots.append(lid * (na + 1) + k)
            start = stop
    tog = np.zeros(L * (na + 1), np.uint8)
    if slots:
        s = np.concatenate(slots)
        if len(s):
            us, cs = _fastnp.unique(s, return_counts=True)
            tog[us] = (cs & 1).astype(np.uint8)
    par = np.cumsum(tog.reshape(L, na + 1)[:, :na], axis=1, dtype=np.uint8) & np.uint8(1)
    back = np.argsort([u, v, axis])
    return par.reshape(nu, nv, na).transpose(back).astype(bool)


def _edt_pass(D: np.ndarray, K: int, axis: int) -> np.ndarray:
    """min over |s| <= K of D shifted by s along `axis` plus s^2 (one pass of a separable squared distance)."""
    out = D.copy()
    n = D.shape[axis]
    for s in range(1, min(K, n - 1) + 1):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(0, n - s), slice(s, n)
        lo, hi = tuple(lo), tuple(hi)
        np.minimum(out[lo], D[hi] + s * s, out=out[lo])
        np.minimum(out[hi], D[lo] + s * s, out=out[hi])
    return out


def _fh_lines(f: np.ndarray) -> np.ndarray:
    """Felzenszwalb-Huttenlocher lower envelope for a block of lines f (L, n) float64, all lines at once."""
    L, n = f.shape
    rows = np.arange(L)
    v = np.zeros((L, n), np.int32)
    z = np.empty((L, n + 1), np.float64)
    z[:, 0], z[:, 1] = -np.inf, np.inf
    k = np.zeros(L, np.intp)
    fv = f[:, 0].copy()          # f[v[k]] + v[k]^2 of the top parabola
    for q in range(1, n):
        fq = f[:, q] + q * q
        vk = v[rows, k].astype(np.float64)
        while True:
            s = (fq - (fv)) / (2.0 * (q - vk))
            pop = s <= z[rows, k]
            if not pop.any():
                break
            k -= pop
            vk = v[rows, k].astype(np.float64)
            fv = f[rows, vk.astype(np.intp)] + vk * vk
        k += 1
        v[rows, k] = q
        z[rows, k] = s
        z[rows, k + 1] = np.inf
        fv = fq
    out = np.empty_like(f)
    k[:] = 0
    for q in range(n):
        while True:
            adv = z[rows, k + 1] < q
            if not adv.any():
                break
            k += adv
        vk = v[rows, k]
        out[:, q] = (q - vk) ** 2 + f[rows, vk]
    return out


def _edt_axis_exact(D: np.ndarray, axis: int) -> np.ndarray:
    """Exact 1-D squared-distance transform along `axis` (Felzenszwalb-Huttenlocher lower envelope of parabolas),
    run for blocks of lines at once. Integer-valued float32 in, same out; equal to the windowed _edt_pass wherever
    the input is at most the cap (K+1)^2, because a source farther than K costs more than the cap. Lines whose
    values are all equal are their own transform and are skipped."""
    M = np.moveaxis(D, axis, -1)
    shp = M.shape
    n = shp[-1]
    if n < 2:
        return D.copy()
    f = np.ascontiguousarray(M, dtype=np.float32).reshape(-1, n)
    res = f.copy()
    act = np.flatnonzero(f.min(axis=1) != f.max(axis=1))
    B = 2048
    for i in range(0, len(act), B):
        idx = act[i:i + B]
        res[idx] = _fh_lines(f[idx].astype(np.float64)).astype(np.float32)
    return np.moveaxis(res.reshape(shp), -1, axis)

def _core_edt():
    """The core's edt_sq_3d or None (no core, an older core, or LITHOCAM_EDT_CORE=0)."""
    if os.environ.get("LITHOCAM_EDT_CORE", "1").strip().lower() in ("0", "off", "false", "no"):
        return None
    try:
        from .studio.core import lc
    except Exception:
        return None
    return getattr(lc, "edt_sq_3d", None)


def _edt_sq(D: np.ndarray) -> np.ndarray:
    """Separable exact squared EDT of a (nx, ny, nz) grid of squared source costs, over all three axes. The C++ core's
    edt_sq_3d (threaded, the same lower envelope in the same arithmetic, so the same bits) when the core has it and the
    grid is float32 with costs below its infinity (5e29); the numpy lower envelope otherwise."""
    fn = _core_edt()
    if fn is not None and D.ndim == 3 and D.dtype == np.float32 and D.size and float(D.max()) < 5e29:
        return fn(np.ascontiguousarray(D))
    for axis in range(3):
        D = _edt_axis_exact(D, axis)
    return D


class Field:
    """Distance from points to an occupied voxel set, exact (Euclidean between voxel centres) up to `max_dist`, then
    clamped. `dist(P)` returns the distance to the solid's surface for points outside it as the centre distance
    minus 0.6 cell (within about 0.3 cell, more on diagonals) and a negative value inside.

    Points outside the grid (O60, 2026-11-28: they read max_dist, so a body just past the grid's end read clear):
    every occupied node lies in the grid, so the segment from such a point to it crosses the grid's box at a point
    within sqrt(2)/2 cell of a border node. In the field's own terms the distance is then at least the distance to
    the box plus the least border value less (0.6 + sqrt(2)/2) cell. It grows with the distance from the grid, so a
    far body still reads clear. Near the grid the value at the nearest grid node less the distance to it is the
    tighter one (alone it would fall with distance and refuse every far body); the larger of the two, capped at
    max_dist. This bound is a lower bound in the field's own terms (of the reading inside the grid), not of the
    exact mesh distance: inside the grid the reading can be up to the stated cell term (about 0.3 cell, more on
    diagonals) clearer than the exact mesh, and so can the bound outside it. A point with a coordinate that is not
    finite (NaN or inf) reads NaN (not clear; before 2026-11-30 an inf coordinate read max_dist, clear)."""

    def __init__(self, occ: np.ndarray, origin, cell: float, max_dist: float):
        self.occ = np.asarray(occ, bool)
        self.origin = np.asarray(origin, float)
        self.cell = float(cell)
        self.max_dist = float(max_dist)
        K = int(math.ceil(max_dist / cell))
        big = np.float32((K + 1) ** 2)
        D = np.where(self.occ, np.float32(0), big).astype(np.float32)
        D = _edt_sq(D)
        self.d = (np.sqrt(np.minimum(D, big)) * self.cell).astype(np.float32)
        self.shape = self.occ.shape
        self.hi = self.origin + (np.array(self.shape) - 1) * self.cell
        dd = self.d
        self.border = float(min(dd[0].min(), dd[-1].min(), dd[:, 0].min(), dd[:, -1].min(), dd[:, :, 0].min(),
                                dd[:, :, -1].min())) if dd.size else 0.0

    def dist(self, P) -> np.ndarray:
        P = np.asarray(P, float)
        with np.errstate(invalid="ignore"):
            q = np.rint((P - self.origin) / self.cell).astype(np.int64)
        ok = np.all((q >= 0) & (q < np.array(self.shape)), axis=-1) & np.all(np.isfinite(P), axis=-1)
        qq = np.where(ok[..., None], q, 0)
        d = self.d[qq[..., 0], qq[..., 1], qq[..., 2]].astype(float)
        inside = self.occ[qq[..., 0], qq[..., 1], qq[..., 2]]
        out = np.where(inside, -self.cell, d - 0.6 * self.cell)
        box = np.linalg.norm(np.maximum(np.maximum(self.origin - P, P - self.hi), 0.0), axis=-1)
        grow = box + self.border - (0.6 + math.sqrt(2.0) / 2.0) * self.cell
        # the nearest grid node n: the distance is at least its own less |x - n| (1-Lipschitz); tight near the grid
        qn = np.clip(q, 0, np.array(self.shape) - 1)
        Pn = self.origin + qn * self.cell
        dn = self.d[qn[..., 0], qn[..., 1], qn[..., 2]].astype(float)
        on = np.where(self.occ[qn[..., 0], qn[..., 1], qn[..., 2]], -self.cell, dn - 0.6 * self.cell) - \
            np.linalg.norm(P - Pn, axis=-1)
        far = np.minimum(np.maximum(grow, on), self.max_dist)
        return np.where(np.all(np.isfinite(P), axis=-1), np.where(ok, out, far), np.nan)


def mesh_field(V, F, cell: float, max_dist: float, margin: float = 0.0, extra=None) -> Field:
    """Field of a closed mesh (and optional extra closed meshes, e.g. the table) on a grid that covers them plus
    `margin` mm."""
    meshes = [(V, F)] + list(extra or [])
    allV = np.vstack([np.asarray(m[0], float) for m in meshes])
    lo, hi = allV.min(0) - margin - 2 * cell, allV.max(0) + margin + 2 * cell
    shape = tuple(int(math.ceil((hi[k] - lo[k]) / cell)) + 1 for k in range(3))
    occ = np.zeros(shape, bool)
    for Vm, Fm in meshes:
        occ |= occupancy(Vm, Fm, lo, cell, shape)
    return Field(occ, lo, cell, max_dist)


# ---------------------------------------------------------------- exact point-to-mesh distance
def _closest_on_tris(P, a, b, c):
    """Closest points on triangles (a, b, c) to points P (all (n, 3)) and their barycentric weights (n, 3)."""
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = np.einsum("ij,ij->i", n, n)
    good = nn > 1e-24
    ap = P - a
    t = np.where(good, np.einsum("ij,ij->i", ap, n) / np.where(good, nn, 1.0), 0.0)
    q = P - t[:, None] * n
    # barycentric of the projection
    d00 = np.einsum("ij,ij->i", ab, ab)
    d01 = np.einsum("ij,ij->i", ab, ac)
    d11 = np.einsum("ij,ij->i", ac, ac)
    aq = q - a
    d20 = np.einsum("ij,ij->i", aq, ab)
    d21 = np.einsum("ij,ij->i", aq, ac)
    den = np.where(good, d00 * d11 - d01 * d01, 1.0)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    u = 1.0 - v - w
    inside = good & (u >= 0) & (v >= 0) & (w >= 0)
    best_q = q.copy()
    best_w = np.c_[u, v, w]
    best_d = np.where(inside, np.einsum("ij,ij->i", P - q, P - q), np.inf)
    for (s0, s1, i0, i1) in ((a, b, 0, 1), (b, c, 1, 2), (c, a, 2, 0)):
        e = s1 - s0
        ee = np.einsum("ij,ij->i", e, e)
        tt = np.clip(np.einsum("ij,ij->i", P - s0, e) / np.maximum(ee, 1e-30), 0.0, 1.0)
        qe = s0 + tt[:, None] * e
        de = np.einsum("ij,ij->i", P - qe, P - qe)
        better = (~inside) & (de < best_d)
        best_d = np.where(better, de, best_d)
        best_q = np.where(better[:, None], qe, best_q)
        wnew = np.zeros((len(P), 3))
        wnew[:, i0] = 1.0 - tt
        wnew[:, i1] = tt
        best_w = np.where(better[:, None], wnew, best_w)
    return best_q, np.sqrt(best_d), best_w


class MeshQuery:
    """Exact closest point on a triangle mesh within a search radius, on a uniform grid of the triangles."""

    def __init__(self, V, F, h: float = 0.0):
        self.V = np.asarray(V, float)
        self.F = np.asarray(F, np.int64)
        A = self.V[self.F]
        if h <= 0:
            e = np.linalg.norm(A[:, 1] - A[:, 0], axis=1)
            h = max(float(np.median(e)) * 1.5, 1e-3)
        self.h = float(h)
        self.VN = vertex_normals(self.V, self.F)
        lo = np.floor(A.min(1) / self.h).astype(np.int64)
        hi = np.floor(A.max(1) / self.h).astype(np.int64)
        self.base = lo.min(0) - 2
        self.dims = (hi.max(0) - self.base) + 3
        n = (hi - lo + 1)
        cnt = n[:, 0] * n[:, 1] * n[:, 2]
        rep = np.repeat(np.arange(len(A)), cnt)
        loc = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        nyz = (n[:, 1] * n[:, 2])[rep]
        ix = lo[rep, 0] + loc // nyz
        iy = lo[rep, 1] + (loc % nyz) // n[rep, 2]
        iz = lo[rep, 2] + loc % n[rep, 2]
        key = self._key(ix, iy, iz)
        order = np.argsort(key, kind="stable")
        self.keys, start = np.unique(key[order], return_index=True)
        self.start = start
        self.end = np.r_[start[1:], len(order)]
        self.tris = rep[order]

    def _key(self, ix, iy, iz):
        d = self.dims
        return ((ix - self.base[0]) * d[1] + (iy - self.base[1])) * d[2] + (iz - self.base[2])

    def closest(self, P, rmax: float):
        """(distance, closest point, face, barycentric) per point; distance inf where no triangle lies within the
        searched cells (at least rmax away)."""
        P = np.atleast_2d(np.asarray(P, float))
        n = len(P)
        dist = np.full(n, np.inf)
        Q = np.zeros((n, 3))
        fid = np.full(n, -1, dtype=np.int64)
        W = np.zeros((n, 3))
        m = max(int(math.ceil(rmax / self.h)), 1)
        offs = np.array([(i, j, k) for i in range(-m, m + 1) for j in range(-m, m + 1) for k in range(-m, m + 1)])
        cells = np.floor(P / self.h).astype(np.int64)
        chunk = max(1, int(2_000_000 // max(len(offs) * 8, 1)))
        for s in range(0, n, chunk):
            idx = np.arange(s, min(n, s + chunk))
            c = (cells[idx][:, None, :] + offs[None, :, :]).reshape(-1, 3)
            qi = np.repeat(idx, len(offs))
            inside = np.all((c >= self.base) & (c < self.base + self.dims), axis=1)   # keys alias outside the grid
            c, qi = c[inside], qi[inside]
            key = self._key(c[:, 0], c[:, 1], c[:, 2])
            pos = np.searchsorted(self.keys, key)
            pos = np.clip(pos, 0, len(self.keys) - 1)
            hit = self.keys[pos] == key
            qi, pos = qi[hit], pos[hit]
            cnt = self.end[pos] - self.start[pos]
            if not len(cnt) or cnt.sum() == 0:
                continue
            rep = np.repeat(np.arange(len(pos)), cnt)
            loc = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            tri = self.tris[self.start[pos][rep] + loc]
            qq = qi[rep]
            # unique (query, triangle) pairs
            pair = np.unique(qq * (len(self.F) + 1) + tri)
            qq, tri = pair // (len(self.F) + 1), pair % (len(self.F) + 1)
            Fv = self.F[tri]
            cq, d, w = _closest_on_tris(P[qq], self.V[Fv[:, 0]], self.V[Fv[:, 1]], self.V[Fv[:, 2]])
            order = np.lexsort((d, qq))
            qs = qq[order]
            first = np.r_[True, qs[1:] != qs[:-1]]
            sel = order[first]
            better = d[sel] < dist[qq[sel]]
            tgt = qq[sel][better]
            dist[tgt] = d[sel][better]
            Q[tgt] = cq[sel][better]
            fid[tgt] = tri[sel][better]
            W[tgt] = w[sel][better]
        return dist, Q, fid, W

    def signed(self, P, rmax: float):
        """Signed distance (negative inside) and the closest points; the sign from the vertex normals interpolated
        at the closest point. Points with nothing within rmax get +inf."""
        d, Q, fid, W = self.closest(P, rmax)
        ok = fid >= 0
        s = np.ones(len(d))
        if ok.any():
            nrm = np.einsum("ij,ijk->ik", W[ok], self.VN[self.F[fid[ok]]])
            s[ok] = np.where(np.einsum("ij,ij->i", np.atleast_2d(P)[ok] - Q[ok], nrm) < 0, -1.0, 1.0)
        return s * d, Q

    def normal_at(self, fid, W) -> np.ndarray:
        nrm = np.einsum("ij,ijk->ik", W, self.VN[self.F[fid]])
        return nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)


# ---------------------------------------------------------------- tool bodies
@dataclass
class Cutter:
    """A cutter in the spindle, along its axis from the tip. kind: "ball", "flat", "bull", "taper" (tapered ball:
    a ball of radius `r` and a flank at `half_angle` from the axis up to `radius`) or "cone" (a V tool: tip radius
    `r`, flank at `half_angle`). `holder`: (radius, length) of the collet nut and the spindle body above the
    stickout, from the spindle model. mm and radians."""
    kind: str
    r: float                       # ball or tip radius; the tool radius of flat and bull cutters
    radius: float                  # largest cutting radius (D / 2)
    flute: float                   # cutting length from the tip
    shank_r: float
    stickout: float                # tip to the collet face
    half_angle: float = 0.0
    corner: float = 0.0
    holder: Tuple[Tuple[float, float], ...] = ()
    name: str = ""

    def centre_offset(self) -> float:
        """Distance from the tip to the reference point the clearance stack starts at (the ball centre)."""
        return self.r if self.kind in ("ball", "taper") else 0.0

    def stack(self, length_limit: float = 1e9) -> List[Tuple[float, float, float]]:
        """(radius, t0, t1) segments of the body along the axis, t measured from the tip, up to length_limit."""
        out = []
        if self.kind in ("taper", "cone"):
            t_full = self.r + (self.radius - self.r) / max(math.tan(self.half_angle), 1e-9)
            t_full = min(t_full, self.flute)
            n = max(int(math.ceil(t_full / 2.0)), 1)
            for k in range(n):
                a, b = t_full * k / n, t_full * (k + 1) / n
                out.append((self.r + max(b - self.r, 0.0) * math.tan(self.half_angle), a, b))
            if self.flute > t_full:
                out.append((self.radius, t_full, self.flute))
        else:
            out.append((self.radius, 0.0, self.flute))
        if self.stickout > self.flute:
            out.append((self.shank_r, self.flute, self.stickout))
        t = self.stickout
        for r, ln in self.holder:
            out.append((r, t, t + ln))
            t += ln
        return [(r, a, min(b, length_limit)) for r, a, b in out if a < length_limit]

    def radius_at(self, t: float) -> float:
        for r, a, b in self.stack():
            if a <= t <= b:
                return r
        return 0.0


def cutter_from_tool(tool, spindle=None, extension=()) -> Cutter:
    """Cutter of a library tool (lithocam core Tool) in a studio spindle (studio.spindles.Spindle, None = no holder
    beyond the shank). extension: [(diameter, length), ...] mm of an extension holder between the tool's collet face
    and the spindle's collet nut, from the tool side back (its head with the small nut, then its shank out of the
    spindle collet; tooling_options gives them); they join the holder stack before the nut and the body."""
    kind = str(getattr(tool, "kind", "")).split(".")[-1]
    D = float(getattr(tool, "diameter", 0.0) or 0.0)
    so = float(getattr(tool, "stickout", 0.0) or 0.0)
    fl = float(getattr(tool, "flute_length", 0.0) or 0.0)
    if so <= 0:
        so = fl + 15.0 if fl > 0 else 40.0
    fl = min(fl if fl > 0 else so, so)
    sh = float(getattr(tool, "shank_diameter", 0.0) or 0.0) or min(D, 12.0) or D
    holder = tuple((float(d) / 2, float(ln)) for d, ln in (extension or ()) if float(ln) > 0)
    if spindle is not None:
        parts = {p[0]: p for p in spindle.parts()}
        holder += tuple((p[1] / 2, p[3]) for p in (parts.get("nose"), parts.get("body")) if p is not None)
    name = str(getattr(tool, "id", ""))
    if kind == "BallEndMill":
        return Cutter("ball", D / 2, D / 2, fl, sh / 2, so, holder=holder, name=name)
    if kind == "FlatEndMill":
        return Cutter("flat", D / 2, D / 2, fl, sh / 2, so, holder=holder, name=name)
    if kind == "BullNoseMill":
        return Cutter("bull", D / 2, D / 2, fl, sh / 2, so, corner=float(getattr(tool, "corner_radius", 0) or 0),
                      holder=holder, name=name)
    if kind == "TaperedBallMill":
        r = float(getattr(tool, "corner_radius", 0.0) or 0.0)
        a = math.radians(float(getattr(tool, "taper_angle", 0.0) or 0.0))
        if r <= 0 or a <= 0:
            raise ValueError("tool {}: a tapered ball needs corner_radius (tip radius) and taper_angle".format(name))
        return Cutter("taper", r, D / 2, fl, sh / 2, so, half_angle=a, holder=holder, name=name)
    if kind in ("Engraver", "ChamferMill"):
        ang = float(getattr(tool, "tip_angle", 0.0) or 0.0)
        if not 0 < ang < 180:
            raise ValueError("tool {}: a V tool needs a tip angle in (0, 180) degrees".format(name))
        return Cutter("cone", max(float(getattr(tool, "tip_diameter", 0.0) or 0.0) / 2, 0.02), D / 2, fl, sh / 2,
                      so, half_angle=math.radians(ang / 2), holder=holder, name=name)
    raise ValueError("tool {}: {} is not a statue milling cutter (ball, flat, bull, tapered ball or V tool)".format(
        name, kind))


def parse_extension(text) -> List[Tuple[float, float]]:
    """'diameter,length; diameter,length' (mm, from the tool side back) -> [(d, l), ...]; empty text -> []."""
    out = []
    for part in str(text or "").replace("\n", ";").split(";"):
        if part.strip():
            v = [float(x) for x in part.split(",")]
            if len(v) != 2 or v[0] <= 0 or v[1] < 0:
                raise ValueError("an extension segment is 'diameter,length' mm (got '{}')".format(part.strip()))
            out.append((v[0], v[1]))
    return out


TOOLING_NUMBERS = ("head_diameter", "head_length", "shank_diameter", "shank_length", "spindle_collet_length",
                   "tool_collet_min", "tool_collet_max", "tool_overall_length", "tool_insertion", "stickout_min",
                   "stickout_max")


def tool_coolant(path) -> Dict[str, Dict[str, object]]:
    """Coolant needs per tool id of a tool library CSV with the columns `wet_only` (yes/no) and `coolant_route`
    (external, through), as examples/data/statue_tools.csv (the plain-water ruling of 2026-11-16: electroplated and
    sintered diamond tools run wet only). The lithocam core reader ignores these columns; a tool without them is
    absent from the result."""
    import csv
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.lstrip().startswith("#")]
    out = {}
    for r in csv.DictReader(lines):
        w = str(r.get("wet_only") or "").strip().lower()
        if not w:
            continue
        out[str(r["id"]).strip()] = {"wet_only": w in ("yes", "true", "1"),
                                     "coolant_route": str(r.get("coolant_route") or "").strip()}
    return out


def tooling_options(path, tools=None) -> List[Dict[str, object]]:
    """Tooling options of a CSV like examples/data/statue_tooling.csv (holder and extension geometry from maker
    datasheets; empty = not sourced). Per option: the numbers (None where empty), `extension` [(d, l), ...] from
    the tool side back (the head over its length, then the shank out of the spindle collet: shank length minus the
    collet length it sits in), `projection_mm` (the extension's length out of the spindle collet face) and
    `status`: "ok", or "skip" with `reason` (the CSV's skip_reason, a missing holder number, a tool missing from
    `tools`, or a tool shank outside the extension collet's clamping range)."""
    import csv
    rows = []
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.lstrip().startswith("#")]
    for r in csv.DictReader(lines):
        o = {k: (v.strip() if isinstance(v, str) else v) for k, v in r.items()}
        for k in TOOLING_NUMBERS:
            o[k] = float(o[k]) if o.get(k) not in (None, "") else None
        o["status"], o["reason"], o["extension"], o["projection_mm"] = "ok", "", [], 0.0
        # the tool's stickout from the extension nut: overall length minus its insertion into the extension collet
        o["tool_stickout_mm"] = (o["tool_overall_length"] - o["tool_insertion"]
                                 if o["tool_overall_length"] is not None and o["tool_insertion"] is not None else None)
        if o.get("skip_reason"):
            o["status"], o["reason"] = "skip", o["skip_reason"]
        elif o.get("holder"):
            need = [k for k in ("head_diameter", "head_length", "shank_diameter", "shank_length",
                                "spindle_collet_length") if o[k] is None]
            if need:
                o["status"], o["reason"] = "skip", "not sourced: " + ", ".join(need)
            else:
                out_len = o["shank_length"] - o["spindle_collet_length"]
                o["extension"] = [(o["head_diameter"], o["head_length"]), (o["shank_diameter"], out_len)]
                o["projection_mm"] = o["head_length"] + out_len
        if o["status"] == "ok" and tools is not None:
            t = tools.get(o.get("tool", ""))
            if t is None:
                o["status"], o["reason"] = "skip", "tool {} is not in the tool library".format(o.get("tool"))
            else:
                sh = float(getattr(t, "shank_diameter", 0.0) or 0.0) or float(t.diameter)
                lo, hi = o["tool_collet_min"], o["tool_collet_max"]
                if lo is not None and hi is not None and not lo <= sh <= hi:
                    o["status"], o["reason"] = "skip", "tool {} shank {:g} mm is outside the collet range {:g}-{:g} " \
                        "mm".format(o["tool"], sh, lo, hi)
                elif o["tool_stickout_mm"] is not None and \
                        abs(float(getattr(t, "stickout", 0.0) or 0.0) - o["tool_stickout_mm"]) > 0.5:
                    o["status"], o["reason"] = "skip", "tool {} stickout {:g} mm in the library differs from its " \
                        "overall length minus insertion, {:g} mm".format(o["tool"], float(t.stickout),
                                                                        o["tool_stickout_mm"])
        rows.append(o)
    return rows


def _mech_text(r) -> str:
    return "'{}' {} {:g}-{:g} {}, {} ({}), {}".format(r["material"], r["quantity"], r["low"], r["high"], r["unit"],
                                                    r["source_type"], r["read"], r["source"])


def cantilever_compliance(segments) -> float:
    """Tip deflection per unit force times the modulus (mm/N x N/mm2 = 1/mm) of a round stepped cantilever clamped
    at its far end: segments [(diameter, length), ...] from the tip back. Euler-Bernoulli, rigid clamp, no shear:
    delta E / F = sum (u_b^3 - u_a^3) / (3 I), u measured from the tip, I = pi d^4 / 64 (the n-segment form of
    interaction.stepped_cantilever_tip_deflection)."""
    u, c = 0.0, 0.0
    for d, ln in segments:
        I = math.pi * float(d) ** 4 / 64.0
        c += ((u + ln) ** 3 - u ** 3) / (3.0 * I)
        u += ln
    return c


def tool_beam(tool, stickout: float, extension=()) -> List[Tuple[float, float]]:
    """The bending beam from the tip back to the spindle collet: the flutes (nominal diameter; the equivalent
    diameter factor of a fluted or diamond-coated part is not sourced), the shank to `stickout`, then the extension
    holder's segments (from the tool side back)."""
    D = float(tool.diameter)
    fl = min(float(getattr(tool, "flute_length", 0.0) or 0.0) or stickout, stickout)
    sh = float(getattr(tool, "shank_diameter", 0.0) or 0.0) or D
    return [(D, fl), (sh, max(stickout - fl, 0.0))] + [(float(d), float(ln)) for d, ln in (extension or ())]


def long_reach_check(material: str, tool, stickout: float, extension=(), ae: float = 0.0, ap: float = 0.0,
                     feed_mm_min: float = 0.0, rpm: float = 0.0, baseline_stickout: float = 0.0,
                     tool_E_gpa: Optional[float] = None) -> Dict[str, object]:
    """Deflection check of a long reach (a long stickout or an extension holder) from lithocam's sourced data.

    Force: the specific milling energy u of `material` and the force ratio Fn/Ft, the highest sourced values over
    its rows (lithocam.materials_mechanics; for marble Yan 2019, a CVD diamond-coated ball mill): Ft = u ae ap vf
    / vc (vf mm/s, vc = pi D rpm / 60000 m/s), F = Ft sqrt(1 + ratio^2). ae x ap is the full cross-section a pass
    removes (stepover times the stock left), so the force is an upper estimate; force_N_low uses the lowest
    sourced energy and ratio (the spread of the sources).
    Stiffness: cantilever_compliance of tool_beam. The tip deflection needs the tool and extension modulus: no
    sourced row exists in lithocam, so without tool_E_gpa it is None and the result says so. The ratio to the
    baseline stickout (same tool, no extension) is independent of the modulus and is always given. Static, linear;
    no chatter, no clamp compliance, no robot compliance (studio.process covers the robot)."""
    out: Dict[str, object] = {"material": material, "tool": str(getattr(tool, "id", "")), "stickout_mm": stickout,
                              "extension": [list(s) for s in extension or ()], "missing": []}
    beam = tool_beam(tool, stickout, extension)
    out["beam_mm"] = [[round(d, 3), round(ln, 3)] for d, ln in beam]
    out["reach_mm"] = round(sum(ln for _, ln in beam), 2)
    c = cantilever_compliance(beam)
    if baseline_stickout > 0:
        out["compliance_vs_baseline"] = round(c / cantilever_compliance(tool_beam(tool, baseline_stickout)), 3)
        out["baseline_stickout_mm"] = baseline_stickout
    from . import materials_mechanics as mm

    def end(q, hi=True):
        """The highest (or lowest) sourced value of quantity q over the rows of this material and its named kinds
        (marble, 'marble (white, CVD diamond-coated ball mill)', ...): materials_mechanics.lookup."""
        rows = [r for r in mm.lookup(material, q) if r["high"] is not None and r["low"] is not None]
        if not rows:
            return None
        r = max(rows, key=lambda x: x["high"]) if hi else min(rows, key=lambda x: x["low"])
        return float(r["high"] if hi else r["low"]), r
    u, ratio = end("specific_energy_milling"), end("force_ratio")
    u_lo, ratio_lo = end("specific_energy_milling", False), end("force_ratio", False)
    F = None
    if u and ratio and ae > 0 and ap > 0 and feed_mm_min > 0 and rpm > 0:
        vc = math.pi * float(tool.diameter) * rpm / 60000.0
        Ft = u[0] * ae * ap * feed_mm_min / 60.0 / vc                # P [W] = u [J/mm3] x MRR [mm3/s]; Ft = P / vc
        F = Ft * math.sqrt(1.0 + ratio[0] ** 2)
        out.update(force_N=round(F, 2), Ft_N=round(Ft, 2), u_J_mm3=u[0], force_ratio=ratio[0],
                   u_source=_mech_text(u[1]), ratio_source=_mech_text(ratio[1]),
                   engagement={"ae_mm": ae, "ap_mm": ap, "feed_mm_min": feed_mm_min, "rpm": rpm})
        Ft_lo = u_lo[0] * ae * ap * feed_mm_min / 60.0 / vc
        out.update(force_N_low=round(Ft_lo * math.sqrt(1.0 + ratio_lo[0] ** 2), 2), u_low_J_mm3=u_lo[0],
                   force_ratio_low=ratio_lo[0], u_low_source=_mech_text(u_lo[1]),
                   ratio_low_source=_mech_text(ratio_lo[1]))
    else:
        out["missing"].append("force: a sourced specific milling energy and force ratio for {} and the engagement "
                              "(ae, ap, feed, rpm)".format(material))
    if tool_E_gpa:
        out["tool_E_gpa"] = tool_E_gpa
        if F is not None:
            out["deflection_mm"] = round(F * c / (tool_E_gpa * 1000.0), 4)
    else:
        out["missing"].append("tool_E: lithocam has no sourced modulus for the tool shank or the extension (steel or "
                              "carbide); the tip deflection in mm is not computed")
    out["flute_note"] = "flutes at their nominal diameter (the equivalent-diameter factor is not sourced): the " \
                        "beam is stiffer than the real tool"
    return out


def body_points(cutter: Cutter, t_from: float, step: float, length_limit: float = 1e9):
    """Sample heights along the axis from the tip and the body radius there: (t (m,), r (m,))."""
    ts, rs = [], []
    for r, a, b in cutter.stack(length_limit):
        a = max(a, t_from)
        if b <= a:
            continue
        n = max(int(math.ceil((b - a) / step)), 1)
        t = np.linspace(a, b, n + 1)
        ts.append(t)
        rs.append(np.full(len(t), r))
    if not ts:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(ts), np.concatenate(rs)


def body_clear(field: Field, tips, axes, cutter: Cutter, t_from: float, margin: float = 0.0,
               length_limit: float = 1e9, chunk: int = 200000) -> np.ndarray:
    """True where the tool body from height t_from (mm from the tip) up keeps clear of the field's solid by its
    radius plus `margin`, for tips (n, 3) and unit axes (n, 3)."""
    tips, axes = np.atleast_2d(tips), np.atleast_2d(axes)
    t, r = body_points(cutter, t_from, max(field.cell, 1.0), length_limit)
    ok = np.ones(len(tips), bool)
    if not len(t):
        return ok
    per = max(1, chunk // len(t))
    for s in range(0, len(tips), per):
        P = tips[s:s + per, None, :] + axes[s:s + per, None, :] * t[None, :, None]
        d = field.dist(P.reshape(-1, 3)).reshape(len(P), len(t))
        ok[s:s + per] = np.all(d >= r[None, :] + margin, axis=1)
    return ok


def holder_need(field: Field, tips, axes, cutter: Cutter, margin: float = 0.0) -> np.ndarray:
    """Shortest stickout (mm, tip to collet face) at which the collet nut and the spindle body clear the field's
    solid, per pose (inf when none up to the tool's stickout + 300 mm): every holder part, placed at its offset above
    the collet face, keeps its radius plus `margin` from the solid along its whole length."""
    tips, axes = np.atleast_2d(tips), np.atleast_2d(axes)
    if not cutter.holder:
        return np.zeros(len(tips))
    dt = max(field.cell, 1.0)
    extra = 300.0                                          # longest stickout searched beyond the tool's own
    total = sum(ln for _, ln in cutter.holder)
    t = np.arange(0.0, cutter.stickout + extra + total + dt, dt)
    m = len(t)
    s_idx = np.arange(int((cutter.stickout + extra) / dt) + 1)
    need = np.full(len(tips), np.inf)
    per = max(1, 400000 // m)
    for s0 in range(0, len(tips), per):
        T0, A0 = tips[s0:s0 + per], axes[s0:s0 + per]
        P = T0[:, None, :] + A0[:, None, :] * t[None, :, None]
        D = field.dist(P.reshape(-1, 3)).reshape(len(T0), m)
        free = np.ones((len(T0), len(s_idx)), bool)
        off = 0.0
        for r, ln in cutter.holder:
            hit = np.c_[np.zeros(len(T0)), np.cumsum(D < r + margin, axis=1)]
            a = np.minimum(s_idx + int(round(off / dt)), m)
            b = np.minimum(s_idx + int(round((off + ln) / dt)) + 1, m)
            free &= (hit[:, b] - hit[:, a]) == 0          # no hit between this part's ends at stickout s
            off += ln
        first = np.where(free.any(1), np.argmax(free, axis=1), -1)
        need[s0:s0 + per] = np.where(first >= 0, s_idx[np.maximum(first, 0)] * dt, np.inf)
    return need


# ---------------------------------------------------------------- 1. setup planner
@dataclass
class Setup:
    table_deg: float           # turntable angle that turns this side of the part to the robot
    tilt_deg: float            # tool axis from vertical (0 from above, 90 horizontal, above 90 from below)
    axis: np.ndarray           # tool axis tip -> holder, part frame
    frame: np.ndarray          # rows x', y', z' (z' = axis): the setup's tool frame in the part frame
    area: float = 0.0          # area this setup adds to the cover, mm2
    faces: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))

    def text(self) -> str:
        return "table {:.0f} deg, tilt {:.0f} deg, axis ({:.2f}, {:.2f}, {:.2f}), adds {:.0f} cm2".format(
            self.table_deg, self.tilt_deg, *self.axis, self.area / 100)


@dataclass
class SetupPlan:
    setups: List[Setup]
    total_area: float
    covered_area: float
    uncovered_faces: np.ndarray
    candidates: List[Tuple[float, float]]
    coverage: np.ndarray                   # (candidates, faces) bool
    face_area: np.ndarray

    @property
    def uncovered_area(self) -> float:
        return float(self.total_area - self.covered_area)

    def uncovered_split(self, faces=None) -> Dict[str, float]:
        """Uncovered area (cm2) split in two: no candidate setup reaches it (line of sight with this cutter, holder
        and spindle over the candidate axes), or an unchosen candidate does (the setup cap). `faces`: a face mask
        (e.g. a height band), None = all."""
        m = np.ones(len(self.face_area), bool) if faces is None else np.asarray(faces, bool)
        unc = np.zeros(len(self.face_area), bool)
        unc[self.uncovered_faces] = True
        union = self.coverage.any(0)
        return {"total_cm2": round(float(self.face_area[m].sum()) / 100, 1),
                "uncovered_cm2": round(float(self.face_area[m & unc].sum()) / 100, 1),
                "line_of_sight_cm2": round(float(self.face_area[m & unc & ~union].sum()) / 100, 1),
                "setup_cap_cm2": round(float(self.face_area[m & unc & union].sum()) / 100, 1)}

    def report(self) -> Dict[str, object]:
        return dict({"setups": [{"table_deg": s.table_deg, "tilt_deg": s.tilt_deg,
                                 "axis": [round(float(v), 4) for v in s.axis],
                                 "area_cm2": round(s.area / 100, 1)} for s in self.setups],
                     "total_area_cm2": round(self.total_area / 100, 1),
                     "uncovered_area_cm2": round(self.uncovered_area / 100, 1),
                     "uncovered_fraction": round(self.uncovered_area / max(self.total_area, 1e-9), 4),
                     "candidates": len(self.candidates)},
                    **{"uncovered_" + k: v for k, v in self.uncovered_split().items()
                       if k in ("line_of_sight_cm2", "setup_cap_cm2")})


def accessible(V, F, axis, cutter: Cutter, max_angle_deg: float = 75.0, cell: float = 4.0, obstacles=(),
               tol: float = 0.0, faces=None) -> np.ndarray:
    """Faces a cutter can touch along the fixed axis `axis` (a 3+2 setup): the angle between the face normal and the
    axis is at most max_angle_deg, and every segment of the body (flutes, shank, collet nut, spindle; Cutter.stack)
    standing on the ball centre clears the part and the obstacles. Line of sight is checked with a z-buffer of the
    part seen along the axis, dilated by each segment's radius: the holder grows with height, so a face in sight can
    still be out of reach (docs/STATUE_MILLING.md)."""
    R = frame_z(axis)
    C, N, _ = face_geometry(V, F)
    if faces is not None:
        C, N = C[faces], N[faces]
    off = cutter.centre_offset()
    Pc = (C + N * off) @ R.T                                  # reference points (ball centres) in the view frame
    allP = [np.asarray(V, float) @ R.T] + [np.asarray(o[0], float) @ R.T for o in obstacles]
    allF = [np.asarray(F)] + [np.asarray(o[1]) for o in obstacles]
    P, FF = merge_meshes(*zip(allP, allF))
    g = Grid2.around(P[:, :2].min(0), P[:, :2].max(0), cell, pad=4)
    H = zbuffer(P, FF, g)
    i, j, _ = g.ij(Pc[:, :2])
    tol = tol if tol > 0 else 0.6 * cell
    ok = (N @ np.asarray(axis, float)) >= math.cos(math.radians(max_angle_deg))
    for r, a, b in cutter.stack():
        a_rel = a - off
        if a_rel < 0 and cutter.kind in ("ball", "taper"):
            a_rel = 0.0                                       # the flute cylinder above the ball centre
        Hd = dilate(H, r / cell)
        ok &= Hd[i, j] <= Pc[:, 2] + a_rel + tol
    return ok


def plan_setups(V, F, cutter: Cutter, facing_deg: float = 180.0, table_step_deg: float = 30.0,
                tilts: Sequence[float] = (0.0, 30.0, 60.0, 90.0, 110.0), max_angle_deg: float = 75.0,
                cell: float = 4.0, obstacles=(), min_gain: float = 0.002, max_setups: int = 12) -> SetupPlan:
    """Setups by greedy set cover: candidates are every table angle (`table_step_deg` apart) times every tilt; each
    covers the faces `accessible` finds for its axis; the candidate that adds the most uncovered area is taken until
    the gain falls under `min_gain` of the total area or `max_setups` are taken (setup planning as a set cover:
    docs/STATUE_MILLING.md). The setups come back ordered by tilt, then table angle (the order to rough in). The
    base standing on the table (faces at the lowest z looking down) counts for nothing."""
    C0, N0, area = face_geometry(V, F)
    area = area.copy()
    on_table = (N0[:, 2] < -0.9) & (C0[:, 2] < float(np.min(np.asarray(V)[:, 2])) + 0.5)
    area[on_table] = 0.0
    cands: List[Tuple[float, float]] = []
    for t in tilts:
        if abs(t) < 1e-9:
            cands.append((0.0, 0.0))
            continue
        cands += [(float(a), float(t)) for a in np.arange(0.0, 360.0 - 1e-9, table_step_deg)]
    cov = np.zeros((len(cands), len(F)), bool)
    for k, (tb, tl) in enumerate(cands):
        cov[k] = accessible(V, F, facing_axis(tb, tl, facing_deg), cutter, max_angle_deg, cell, obstacles)
    total = float(area.sum())
    unc = np.ones(len(F), bool)
    chosen: List[Setup] = []
    while len(chosen) < max_setups:
        gain = (cov & unc[None, :]) @ area
        k = int(np.argmax(gain))
        if gain[k] <= min_gain * total:
            break
        tb, tl = cands[k]
        new = np.nonzero(cov[k] & unc)[0]
        ax = facing_axis(tb, tl, facing_deg)
        chosen.append(Setup(tb, tl, ax, frame_z(ax), float(gain[k]), new))
        unc &= ~cov[k]
    chosen.sort(key=lambda s: (round(s.tilt_deg, 6), s.table_deg))
    return SetupPlan(chosen, total, float(total - area[unc].sum()), np.nonzero(unc & ~on_table)[0], cands, cov, area)


# ---------------------------------------------------------------- 2./3. roughing in a setup frame on the leftover stock
@dataclass
class RoughResult:
    setup: Setup
    moves: List[Move]
    levels: int = 0
    cut_area_mm2: float = 0.0             # area of tool-centre positions cut, summed over levels
    refused_area_mm2: float = 0.0         # wanted, gouge free, but the holder or shank would hit: left for later
    safe_stickout_mm: float = 0.0         # stickout that would cut every wanted position
    carved_mm3: float = 0.0               # stock the planner's voxel carve removed
    gouge_mm: float = 0.0                 # deepest tool sample inside the part (exact distance); 0 = none
    min_clearance_mm: float = math.inf    # nearest approach of the tool to the part
    feed_mm: float = 0.0
    messages: List[str] = field(default_factory=list)
    # (setup frame R, SweptBoxes): boxes inside the volume this setup's cut rows sweep, for the stone model
    # (studio.stock_guard: the depth of a body point inside them); None when the cutter gives none
    swept: Optional[tuple] = None
    # the cut rows as generated, setup frame: (pixel grid, pixels between two rows, [(level z, cut mask of the row
    # pixels (nx, rows))], tool radius, flute length, height of the full disc above the tip or None). The stone
    # model credits the posted part of them (studio.statue_ops.rough_credit); tools/rough_close.py finds in them
    # the cuts that were not posted
    row_cuts: Optional[tuple] = None
    # with a floor: wanted, gouge-free tool positions the floor keeps the tip from, summed over levels; and the row
    # pixels among them per level, [(level z, mask (nx, rows))]
    floor_skipped_mm2: Optional[float] = None
    floor_rows: Optional[list] = None
    # the non-cutting moves at the setup's two ends, along the tool axis (mm; None = the setup has no cut):
    # leadin_mm: how far over the first cut the first move starts; leadin_min_mm: the least the generator accepts
    # there (the height at which the tool is over the part, the floor and the standing stock by its link rule);
    # retract_mm: the length of the retract after the last cut; retract_clear_mm: the retract at which the tool is
    # over the stock standing around the last cut by the same rule, holder terms included (a report: what a link
    # from the retract's end meets is the link planner's question, studio.statue_ops.RoughStoneGuard);
    # plane_mm: the setup's stated local plane distance (rough_setup `plane`), lifted_links: the links between runs
    # that went up to that plane by the `lift` rule
    leadin_mm: Optional[float] = None
    leadin_min_mm: Optional[float] = None
    retract_mm: Optional[float] = None
    retract_clear_mm: Optional[float] = None
    plane_mm: Optional[float] = None
    lifted_links: int = 0
    # boundary_mm2: the cut pixels off the rows that boundary passes visit (round 11, rind; rough_setup)
    boundary_mm2: float = 0.0
    # pass_cuts: the boundary passes in the form of row_cuts with rows = 1 (their pixels only); None = none
    pass_cuts: Optional[tuple] = None

    def report(self) -> Dict[str, object]:
        out = {"table_deg": self.setup.table_deg, "tilt_deg": self.setup.tilt_deg, "levels": self.levels,
               "moves": len(self.moves), "feed_m": round(self.feed_mm / 1000, 2),
               "cut_area_dm2": round(self.cut_area_mm2 / 1e4, 2),
               "refused_area_cm2": round(self.refused_area_mm2 / 100, 1),
               "safe_stickout_mm": round(self.safe_stickout_mm, 1), "carved_dm3": round(self.carved_mm3 / 1e6, 3),
               "gouge_mm": round(self.gouge_mm, 3),
               "min_clearance_mm": None if not math.isfinite(self.min_clearance_mm) else round(self.min_clearance_mm, 3)}
        if self.floor_skipped_mm2 is not None:          # only a setup with a floor reports it
            out["floor_skipped_cm2"] = round(self.floor_skipped_mm2 / 100, 1)
        return out


def _runs_1d(mask_row: np.ndarray) -> List[Tuple[int, int]]:
    """(first, last) index of each run of True in a 1D bool array."""
    m = np.r_[False, mask_row, False].astype(np.int8)
    d = np.diff(m)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1))


def _segment_max(Z: np.ndarray, g: Grid2, p, q) -> float:
    """Largest value of Z on the pixels of the straight segment p-q (setup xy), one pixel either side."""
    L = float(np.hypot(*(np.asarray(q) - np.asarray(p))))
    n = max(int(math.ceil(L / (0.5 * g.cell))), 1)
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    i, j, _ = g.ij(np.asarray(p)[None, :] * (1 - t) + np.asarray(q)[None, :] * t)
    vals = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            vals.append(Z[np.clip(i + di, 0, g.shape[0] - 1), np.clip(j + dj, 0, g.shape[1] - 1)])
    v = np.max(np.stack(vals))
    return float(v) if np.isfinite(v) else -math.inf


def _segment_ok(mask: np.ndarray, g: Grid2, p, q) -> bool:
    """Every pixel whose square the straight segment p-q (setup xy) passes through is set in mask (all of them:
    the segment is cut where it crosses a square's side, and the pixel of each piece's middle is taken, so a point
    of the segment lies in the closed square of a pixel tested; the gouge rule holds for a tool centre anywhere in a
    pixel's square, rough_setup)."""
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    u0, u1 = (p - g.lo) / g.cell, (q - g.lo) / g.cell
    ts = [np.array([0.0, 1.0])]
    for k in range(2):
        d = u1[k] - u0[k]
        if abs(d) > 1e-12:
            a, b = sorted((u0[k], u1[k]))
            h = np.arange(math.ceil(a - 0.5), math.floor(b - 0.5) + 1) + 0.5     # the sides crossed
            t = (h - u0[k]) / d
            ts.append(t[(t > 0) & (t < 1)])
    t = np.unique(np.concatenate(ts))
    t = np.concatenate([t, 0.5 * (t[1:] + t[:-1])])[:, None]
    i, j, ok = g.ij(p[None, :] * (1 - t) + q[None, :] * t)
    return bool(ok.all() and mask[i, j].all())


class SweptBoxes:
    """A set of boxes inside the volume the roughing tool of one setup sweeps, and the exact distance from a point
    to the outside of their union (setup frame, mm). It is the free distance the roughing leaves at a point, from
    the safe side: every box lies in the swept volume, so the stone is outside their union and at least this far.

    The cut of a level is the tool at the level's height along its rows (`rows` pixels apart, runs of `cut` pixels,
    rough_setup). A tool of radius rho with its tip at z holds the full disc of radius rho from z + lift to z + flute
    (lift: 0 for a flat tool, the corner radius of a bull nose, the radius of a ball). The run from x_a to x_b of the
    row at y_r therefore sweeps, in every strip of y whose farthest line lies u <= rho from the row, the box
    [x_a - e, x_b + e] x strip x [z + lift, z + flute] with e = sqrt(rho^2 - u^2). The strips are `sub` per pixel
    and tile y; the heights are split at every level's z + lift and z + flute. So the boxes sit on a lattice of
    strips and height intervals with x intervals in each, and the distance to the outside of the union is the least
    of sqrt(dz^2 + dy^2 + dx^2) over the lattice cells, dx the distance along x to the nearest point of the cell
    that no box holds. Not counted (so the bound stays low): plunges, the links between runs, the round ends of a
    run beyond its boxes, the flutes of a tool that is not flat, bull or ball."""

    def __init__(self, g: Grid2, rows: int, levels, rho: float, flute: float, lift: float = 0.0, sub: int = 2):
        self.ok = False
        rows, sub = max(int(rows), 1), max(int(sub), 1)
        if not levels or not (rho > 0) or not (flute - lift > 0):
            return
        c = float(g.cell)
        zs = np.array([float(z) for z, _ in levels])
        lo_z, hi_z = zs + float(lift), zs + float(flute)
        b = np.unique(np.round(np.r_[lo_z, hi_z], 6))
        if len(b) < 2:
            return
        nt = len(b) - 1
        runs = [np.asarray(m, bool)[:, ::rows] for _, m in levels]
        nx, nr = runs[0].shape
        M = np.zeros((nt, nr, nx), bool)
        for k in range(len(levels)):
            cover = (lo_z[k] <= b[:-1] + 1e-6) & (hi_z[k] >= b[1:] - 1e-6)
            M[cover] |= runs[k].T[None]
        d = np.diff(np.pad(M.reshape(nt * nr, nx), ((0, 0), (1, 1))).astype(np.int8), axis=1)
        ks, i0 = np.nonzero(d == 1)
        _, i1 = np.nonzero(d == -1)
        if not len(ks):
            return
        xa, xb = g.lo[0] + i0 * c, g.lo[0] + (i1 - 1) * c
        tt, rr_ = ks // nr, ks % nr
        sy = c / sub
        nq = int(g.shape[1]) * sub
        ybot = float(g.lo[1]) - 0.5 * c                       # strip q holds y in ybot + [q, q + 1] sy
        yrow = float(g.lo[1]) + rr_ * rows * c
        qc = np.floor((yrow - ybot) / sy + 1e-9).astype(np.int64)       # the strip that starts at the row's line
        K, X0, X1 = [], [], []
        for o in range(-int(math.ceil(rho / sy)) - 1, int(math.ceil(rho / sy)) + 2):
            q = qc + o
            u = np.maximum(np.abs(ybot + q * sy - yrow), np.abs(ybot + (q + 1) * sy - yrow))
            m = (q >= 0) & (q < nq) & (u <= rho)
            if not m.any():
                continue
            e = np.sqrt(np.maximum(rho * rho - u[m] ** 2, 0.0))
            K.append(tt[m] * nq + q[m])
            X0.append(xa[m] - e)
            X1.append(xb[m] + e)
        if not K:
            return
        K, X0, X1 = np.concatenate(K), np.concatenate(X0), np.concatenate(X1)
        self.xmin = float(X0.min())
        self.span = float(X1.max()) - self.xmin + 1.0
        order = np.argsort(K * self.span + (X0 - self.xmin), kind="stable")
        K, X0, X1 = K[order], X0[order], X1[order]
        reach = np.maximum.accumulate(K * self.span + (X1 - self.xmin))     # intervals that meet join
        first = np.nonzero(np.r_[True, (K[1:] * self.span + (X0[1:] - self.xmin)) > reach[:-1]])[0]
        self.X0, self.X1, self.key = X0[first], np.maximum.reduceat(X1, first), K[first]
        self._ord = self.key * self.span + (self.X0 - self.xmin)
        self.b, self.nt, self.nq, self.sy, self.ybot = b, nt, nq, sy, ybot
        self.ok = True

    def _dx(self, key, x) -> np.ndarray:
        """Distance along x from x to the nearest point that no box of the lattice cell `key` holds (0 outside)."""
        q = key * self.span + np.clip(x - self.xmin, 0.0, self.span - 1e-6)
        pos = np.searchsorted(self._ord, q, side="right") - 1
        ps = np.maximum(pos, 0)
        inside = (pos >= 0) & (self.key[ps] == key) & (x >= self.X0[ps]) & (x <= self.X1[ps])
        return np.where(inside, np.minimum(x - self.X0[ps], self.X1[ps] - x), 0.0)

    def depth(self, P, cap: float) -> np.ndarray:
        """Distance (mm, at most `cap`) from the points P (n, 3) to the outside of the boxes' union; 0 outside it."""
        P = np.asarray(P, float).reshape(-1, 3)
        out = np.zeros(len(P))
        if not self.ok or not len(P):
            return out
        b, sy, ybot = self.b, self.sy, self.ybot
        ytop = ybot + self.nq * sy
        sel = np.nonzero((P[:, 2] > b[0]) & (P[:, 2] < b[-1]) & (P[:, 1] > ybot) & (P[:, 1] < ytop) &
                         (P[:, 0] > self.xmin) & (P[:, 0] < self.xmin + self.span))[0]
        if not len(sel):
            return out
        x, y, z = P[sel, 0], P[sel, 1], P[sel, 2]
        t0 = np.clip(np.searchsorted(b, z, side="right") - 1, 0, self.nt - 1)
        q0 = np.clip(np.floor((y - ybot) / sy).astype(np.int64), 0, self.nq - 1)
        D = np.minimum(self._dx(t0 * self.nq + q0, x), float(cap))
        D = np.minimum(D, np.minimum(np.minimum(z - b[0], b[-1] - z), np.minimum(y - ybot, ytop - y)))
        D = np.maximum(D, 0.0)
        live = np.nonzero(D > 0)[0]
        wt = int(max(np.searchsorted(b, b + cap, side="right") - np.arange(len(b)))) + 1
        wq = int(math.ceil(cap / sy)) + 1
        for dt in range(-wt, wt + 1):
            if not len(live):
                break
            t = t0[live] + dt
            okt = (t >= 0) & (t < self.nt)
            tc = np.clip(t, 0, self.nt - 1)
            dz = np.maximum(np.maximum(b[tc] - z[live], z[live] - b[tc + 1]), 0.0)
            okt &= dz < D[live]
            if not okt.any():
                continue
            lv, tc, dz = live[okt], tc[okt], dz[okt]
            q0l, yv, dzz, kt = q0[lv], y[lv], dz * dz, tc * self.nq     # 2026-12-04: the same terms, once per dt
            for dq in range(-wq, wq + 1):
                if dt == 0 and dq == 0:
                    continue
                q = q0l + dq
                okq = (q >= 0) & (q < self.nq)
                qk = np.clip(q, 0, self.nq - 1)
                yl = ybot + qk * sy
                dy = np.maximum(np.maximum(yl - yv, yv - (yl + sy)), 0.0)
                okq &= dzz + dy * dy < D[lv] ** 2
                if not okq.any():
                    continue
                j = lv[okq]
                dx = self._dx(kt[okq] + qk[okq], x[j])
                D[j] = np.minimum(D[j], np.sqrt(dz[okq] ** 2 + dy[okq] ** 2 + dx * dx))
            live = live[D[live] > 0]
        out[sel] = D
        return out


def cutter_full_disc(cutter: "Cutter") -> Optional[float]:
    """Height above the tip from which a cutter holds its full disc of radius `radius` up to its flute length (flat
    0, bull nose its corner radius, ball its radius); None for a cutter that never does over a known height."""
    if cutter.kind == "flat":
        return 0.0
    if cutter.kind == "bull":
        return float(cutter.corner)
    if cutter.kind == "ball":
        return float(cutter.r)
    return None


@dataclass
class Floor:
    """A height map in a setup frame (mm): the lowest height the tool tip may take at a pixel (rough_setup). Pixel
    (i, j) has its centre at lo + (i, j) * cell; -inf = no floor there. It keeps its own pixel lattice: the grid a
    setup is roughed on is built from the stock the setups before it leave, so it can move between two plans."""
    lo: np.ndarray
    cell: float
    z: np.ndarray

    def __post_init__(self):
        self.lo = np.asarray(self.lo, float).reshape(2)
        self.cell = float(self.cell)
        self.z = np.asarray(self.z, float)
        if self.z.ndim != 2 or not (self.cell > 0) or not np.isfinite(self.lo).all():
            raise ValueError("a floor is a 2D height map with a positive cell and a finite origin")
        bad = np.isnan(self.z) | np.isposinf(self.z)
        if bad.any():                  # a value that is not a height never reads as "no floor"
            raise ValueError("the floor holds {} values that are not a height (NaN or +inf)".format(int(bad.sum())))

    def at(self, g: "Grid2") -> np.ndarray:
        """The floor at the pixel centres of g: the largest of the floor pixels around each centre (the one pixel
        when the centre is a floor pixel's centre, else the two per axis that hold it between them, so a floor on
        another lattice never reads lower than it is at a pixel it was written for); -inf where it holds none."""
        nx, ny = self.z.shape

        def pair(n_g, lo_g, lo_f):
            u = (lo_g + g.cell * np.arange(n_g) - lo_f) / self.cell
            r = np.rint(u)
            same = np.abs(u - r) < 1e-6
            return (np.where(same, r, np.floor(u)).astype(np.int64),
                    np.where(same, r, np.floor(u) + 1).astype(np.int64))
        out = np.full(g.shape, -np.inf)
        for ix in pair(g.shape[0], float(g.lo[0]), float(self.lo[0])):
            okx = (ix >= 0) & (ix < nx)
            for iy in pair(g.shape[1], float(g.lo[1]), float(self.lo[1])):
                oky = (iy >= 0) & (iy < ny)
                v = self.z[np.clip(ix, 0, nx - 1)[:, None], np.clip(iy, 0, ny - 1)[None, :]]
                out = np.maximum(out, np.where(okx[:, None] & oky[None, :], v, -np.inf))
        return out

    def save(self, path, **extra) -> None:
        """Write the floor as an .npz file (lo, cell, z), with any extra arrays of the writer beside it."""
        with open(path, "wb") as fh:
            np.savez(fh, lo=self.lo, cell=np.float64(self.cell), z=self.z, **extra)

    @staticmethod
    def load(path) -> "Floor":
        with np.load(str(path), allow_pickle=False) as d:
            return Floor(d["lo"], float(d["cell"]), d["z"])


RAPID_OVER_MM = 2.0      # a rapid towards a cut ends this far over the height that is clear for it (rough_setup; the
#                          value the rapid kept over the level before 2026-11-29)
ROUGH_BOUNDARY_PASSES = True   # rough_setup visits the cut pixels off the rows that the carve claims (round 11, rind;
#                                False: the moves before it, for measurement)


def _plane_heights(T: np.ndarray, Hc: np.ndarray, cutter: Cutter, d: float, c: float,
                   Fe: Optional[np.ndarray] = None) -> np.ndarray:
    """Per pixel of a setup grid (cell c): the lowest tip height at which the tool stands `d` mm outside everything
    standing (T: the part's z-buffer and the stock top), sideways and above: the cutter and the shank (the wider of
    the two radii, from the tip up to the stickout) over T within that radius + d, by d; each holder part (collet
    nut, spindle body) over T within its radius + d, by d; never under the gouge rule of the part (Hc) or the floor
    (Fe). O67(a), the local retract plane (rough_setup `plane`)."""
    rc = max(float(cutter.radius), float(cutter.shank_r))
    Z = np.maximum(Hc, dilate(T, (rc + d) / c + 0.5) + d)
    off = 0.0
    for r, ln in cutter.holder:
        Z = np.maximum(Z, dilate(T, (float(r) + d) / c + 0.5) + d - off - cutter.stickout)
        off += ln
    if Fe is not None:
        Z = np.maximum(Z, Fe)
    return Z


def rough_setup(V, F, setup: Setup, stock: SdfStock, cutter: Cutter, stepdown: float, stepover: float,
                allowance: float, clearance: float = 20.0, cell: float = 0.0, obstacles=(),
                query: Optional[MeshQuery] = None, check_step: float = 0.0,
                part_field: Optional[Field] = None, floor: Optional[Floor] = None,
                leadin: Optional[float] = None, retract: Optional[float] = None,
                plane: Optional[float] = None, lift: Optional[float] = None) -> RoughResult:
    """Z-level roughing of one setup in its own frame (z' = the tool axis), on the leftover stock, which is carved in
    place. Per level (stepdown apart, from the stock top down):

    * gouge free: the flat-bottomed tool (a bull nose is treated as flat, which is conservative) stands where the
      z-buffer of the part and the obstacles, dilated by the tool radius + allowance, lies at or below the level, so
      nothing of the part is above the tool's footprint: an undercut seen from this axis stays uncut;
    * wanted: within the tool radius of stock material in the level's slab;
    * holder: the collet nut and the spindle body clear the part and the stock still standing (the stock top after
      the levels above), and the shank clears them above the flutes. A wanted position the holder cannot reach is
      refused and left for another setup; the stickout that would reach every wanted position is reported.

    Passes are rows along x' `stepover` apart. A link stays at the level when the straight move is gouge free, else
    it retracts along the axis to `clearance` above the stock top (in the setup frame). The tool samples of every
    cut are checked against the part mesh (`query`: exact distance; the tool's bottom disc and side).

    Stock values after the carve (2026-11-28, planner round 10). The sign is the planner's leftover as before (a
    node the footprint of a level covers is cleared). The value of a cleared node, and of a node that was air
    already, is a lower bound of the distance from the node to stone: the distance to the outside of the boxes the
    cut rows sweep (SweptBoxes), at most the stock's band; 0 for a cleared node that no box holds (cleared by the
    footprint, not known to be swept: no free distance is claimed for it). Until then every cleared node carried
    half a cell, which says nothing about the stone around it.

    `floor` (a Floor in the setup frame; None = none: the moves and the stock are what they were before the
    argument existed). The tool tip never goes under it: a level cuts a pixel only where the floor is at or under
    the level, a link at the level does not cross a pixel whose floor is above it, and a link over the stock stays
    over the floor. A pixel between two rows follows the floors of the two row pixels beside it as well as its own,
    so the footprint that carves the stock never comes from beside a position the tip is kept from: the stone of a
    floored cut stays in the stock and out of the swept boxes (the neighbouring cuts still take what their own
    footprint covers). The wanted, gouge-free positions the floor keeps the tip from are counted
    (floor_skipped_mm2).

    The approach to a cut (2026-11-29). The rapid down to a run's first pixel ends RAPID_OVER_MM over the height
    the link rule gives for that pixel (over the part, the floor and the stock standing within the tool radius),
    never under it, and the plunge goes on from there at the plunge feed. Until then it went down to 2 mm over the
    level, and a run's first pixel is only within the tool radius of stock: the rapid could pass through the slab
    the plunge was to cut.

    `leadin`, `retract` (mm along the tool axis; None = to the setup's safe height, as before): the first move of
    the setup starts `leadin` over its first cut, and the retract after its last cut is `retract` long, neither
    beyond the safe height. They change no cutting move and no stock value. A lead-in whose start is under the
    height the link rule gives for the first pixel is refused (ValueError): it would start inside the stock. A
    retract is a straight move up the column the tool stands in, which the cuts above it cleared; how far it must
    go before the tool may move sideways is not decided here (leadin_min_mm and retract_clear_mm are reported).

    `plane` (mm, O67(a), the local retract plane; None = none): the last retract goes along the tool axis to the
    height at which the tool stands `plane` outside everything standing after the setup's last level, sideways and
    above (_plane_heights at the last cut's pixel), and the lead-in starts at that height over the first cut (on
    what stands before the first level), never under the link rule's height and never beyond the safe height. A
    stated `retract` or `leadin` is used in its place for its own end. `lift` (mm; needs `plane`): a link between
    two runs whose straight move across is longer than `lift` goes up to the plane over its whole path
    (_plane_heights); a shorter one stays low as before. Both are job data (the setups text): no value is assumed
    here. They change no cutting move and no stock value."""
    if lift is not None and plane is None:
        raise ValueError("a setup's lift={} needs the plane it lifts to (plane=<mm>)".format(lift))
    for nm, v in (("plane", plane), ("lift", lift)):
        if v is not None and not (math.isfinite(float(v)) and float(v) >= 0):
            raise ValueError("a setup's {} is a length of at least 0 mm (got {})".format(nm, v))
    res = RoughResult(setup, [])
    res.plane_mm = None if plane is None else float(plane)
    R = setup.frame
    axis = setup.axis
    c = float(cell) if cell and cell > 0 else float(stock.cell)
    rr = cutter.radius
    occ = stock.sdf < 0
    if not occ.any():
        res.messages.append("no stock left")
        return res
    idx = np.argwhere(occ)
    Qp = stock.origin + idx * stock.cell                       # stock voxel centres, part frame
    Qs = Qp @ R.T
    allP = [np.asarray(V, float) @ R.T] + [np.asarray(o[0], float) @ R.T for o in obstacles]
    allF = [np.asarray(F)] + [np.asarray(o[1]) for o in obstacles]
    P, FF = merge_meshes(*zip(allP, allF))
    lo = np.minimum(Qs[:, :2].min(0), P[:len(V), :2].min(0)) - rr
    hi = np.maximum(Qs[:, :2].max(0), P[:len(V), :2].max(0)) + rr
    g = Grid2.around(lo, hi, c, pad=int(math.ceil(rr / c)) + 2)
    H = zbuffer(P, FF, g)
    # lowest allowed tip height of the flat tool, for its centre anywhere in a pixel's square: the conservative
    # raster of the part and the obstacles (the highest point over each square), over every square within the tool
    # radius + allowance of the pixel's square, + allowance (round 11, rind; until then the centre z-buffer grown by
    # (radius + allowance) / cell + 1 pixels with a staircase disc: the centre stood up to 2 cells farther off)
    Hc = dilate_square(zbuffer_max(P, FF, g), (rr + allowance) / c) + allowance
    # stock material per pixel and height
    si, sj, sok = g.ij(Qs[:, :2])
    si, sj, sz = si[sok], sj[sok], Qs[sok, 2]
    top = float(sz.max())
    Stop = np.full(g.shape, -np.inf)
    np.maximum.at(Stop, (si, sj), sz + 0.5 * stock.cell)
    Stop = dilate(Stop, 0.75)                                   # voxel cell vs pixel cell
    z_safe = max(top, float(np.max(np.where(np.isfinite(H), H, -np.inf)))) + clearance
    levels = []
    z = top - stepdown
    zmin = float(sz.min())
    while z > zmin - stepdown:
        levels.append(z)
        z -= stepdown
    nlev = len(levels)
    if not nlev:
        return res
    lev_of = np.clip(np.floor((top - sz) / stepdown).astype(np.int64), 0, nlev - 1)
    M = np.zeros((nlev,) + g.shape, bool)
    M[lev_of, si, sj] = True
    rows = max(int(round(stepover / c)), 1)
    Fe = None
    if floor is not None:
        Fz = floor.at(g)
        jj = np.arange(g.shape[1])
        j_lo = (jj // rows) * rows                               # the row at or before each pixel column
        j_hi = np.minimum(j_lo + np.where(jj % rows > 0, rows, 0), ((g.shape[1] - 1) // rows) * rows)
        Fe = np.maximum(Fz, np.maximum(Fz[:, j_lo], Fz[:, j_hi]))
        res.floor_skipped_mm2 = 0.0
        res.floor_rows = []
    moves: List[Move] = []
    pos_retracted = True
    safe_need = 0.0
    holder_r = [(r, ln) for r, ln in cutter.holder]
    carve_cols = []
    cut_rows = []
    pass_rows = []
    for k, zk in enumerate(levels):
        Mk = dilate(M[k], 0.75)
        need = dilate(Mk, rr / c)
        allowed = Hc <= zk + 1e-9
        if Fe is not None:
            under = Fe > zk + 1e-9                               # the tip would be under the floor here
            res.floor_skipped_mm2 += float((allowed & need & under).sum()) * c * c
            res.floor_rows.append((zk, (allowed & need & under)[:, ::rows].copy()))
            allowed &= ~under
        T = np.maximum(np.where(np.isfinite(H), H, -np.inf), Stop)       # everything standing now
        ok_holder = np.ones(g.shape, bool)
        need_so = np.zeros(g.shape)
        off = 0.0
        Tds = []                                                 # 2026-12-04: kept for Zl (the same dilates)
        for r, ln in holder_r:
            Td = dilate(T, r / c + 0.5)
            Tds.append(Td)
            req = Td - zk - off                                 # stickout this holder part needs
            need_so = np.maximum(need_so, np.where(np.isfinite(req), req, 0.0))
            off += ln
        ok_holder &= need_so <= cutter.stickout + 1e-9
        if cutter.shank_r > 0 and cutter.stickout > cutter.flute:
            Ts = dilate(T, cutter.shank_r / c + 0.5)
            ok_holder &= ~(Ts > zk + cutter.flute + 1e-9)
        want = allowed & need
        cut = want & ok_holder
        if want.any():
            safe_need = max(safe_need, float(need_so[want].max()))
        res.refused_area_mm2 += float((want & ~ok_holder).sum()) * c * c
        if not cut.any():
            continue
        res.levels += 1
        res.cut_area_mm2 += float(cut.sum()) * c * c
        # lowest tip height of a link: over the part and the standing stock by the tool radius, the holder clear
        Zl = np.maximum(Hc, dilate(Stop, rr / c + 0.5))
        off = 0.0
        for Td, (r, ln) in zip(Tds, holder_r):
            Zl = np.maximum(Zl, Td - off - cutter.stickout)
            off += ln
        if Fe is not None:
            Zl = np.maximum(Zl, Fe)                              # a link stays over the floor too
        Zp = None if plane is None else np.maximum(Zl, _plane_heights(T, Hc, cutter, float(plane), c, Fe))
        # boundary passes (round 11, rind): the carve below claims the footprint of every cut pixel, the rows visit
        # every `rows`-th column only. A cut pixel off the rows whose footprint reaches stock standing where no
        # row's footprint does is visited by a pass along its own column (its run of cut pixels from the first such
        # pixel to the last). The footprint kernel is symmetric, so every pixel the carve claims is then visited.
        extra = np.zeros(g.shape, bool)
        foot = dilate(cut, rr / c)                               # the tool footprint of this level (the carve below)
        if ROUGH_BOUNDARY_PASSES and rows > 1:
            offrow = np.ones(g.shape[1], bool)
            offrow[::rows] = False
            on = cut & ~offrow[None, :]
            gap = foot & ~dilate(on, rr / c) & (Stop > zk + 1e-9)
            if gap.any():
                E = cut & offrow[None, :] & dilate(gap, rr / c)
                for j in np.nonzero(E.any(0))[0]:
                    for a, b in _runs_1d(cut[:, j]):
                        kk = np.nonzero(E[a:b + 1, j])[0]
                        if len(kk):
                            extra[a + kk[0]:a + kk[-1] + 1, j] = True
        res.boundary_mm2 += float(extra.sum()) * c * c
        cols = sorted(set(range(0, g.shape[1], rows)) | set(int(x) for x in np.nonzero(extra.any(0))[0]))
        # rows along x', boustrophedon (the boundary passes in column order among them)
        flip = False
        for j in cols:
            runs = _runs_1d(cut[:, j] if j % rows == 0 else extra[:, j])
            if not runs:
                continue
            if flip:
                runs = [(b, a) for a, b in reversed(runs)]
            flip = not flip
            for a, b in runs:
                p0 = g.xy([a], [j])[0]
                p1 = g.xy([b], [j])[0]
                s = np.array([p0[0], p0[1], zk])
                e = np.array([p1[0], p1[1], zk])
                if moves and not pos_retracted:
                    last = moves[-1][1] @ R.T                      # setup coordinates of the last tip
                    if abs(last[2] - zk) < 1e-9 and _segment_ok(allowed & ok_holder, g, last[:2], s[:2]):
                        moves.append(("feed", s @ R, axis))
                    else:                                          # up just enough, across, down
                        zl = min(max(_segment_max(Zl, g, last[:2], s[:2]), last[2], zk) + 5.0, z_safe)
                        if lift is not None and float(np.hypot(*(s[:2] - last[:2]))) > float(lift):
                            zl = min(max(zl, _segment_max(Zp, g, last[:2], s[:2])), z_safe)   # up to the plane
                            res.lifted_links += 1
                        moves.append(("rapid", np.array([last[0], last[1], zl]) @ R, axis))
                        moves.append(("rapid", np.array([s[0], s[1], zl]) @ R, axis))
                        za = min(zl, max(zk, float(Zl[a, j])) + RAPID_OVER_MM)     # not into the stock at a rapid
                        if zl > za:
                            moves.append(("rapid", np.array([s[0], s[1], za]) @ R, axis))
                        moves.append(("plunge", s @ R, axis))
                if pos_retracted:
                    z_min = max(zk, float(Zl[a, j]))             # the tool is clear over this pixel from here up
                    if leadin is not None:
                        z0 = min(z_safe, zk + float(leadin))
                    elif Zp is not None:                         # the local plane over the first cut
                        z0 = min(z_safe, max(z_min, float(Zp[a, j])))
                    else:
                        z0 = z_safe
                    if z0 < z_min - 1e-9:
                        raise ValueError("the lead-in of setup {} starts {:.3f} mm over its first cut, inside the "
                                         "stock standing there: the least is {:.3f} mm".format(
                                             setup.text(), z0 - zk, z_min - zk))
                    res.leadin_mm, res.leadin_min_mm = float(z0 - zk), float(z_min - zk)
                    moves.append(("rapid", np.array([s[0], s[1], z0]) @ R, axis))
                    za = min(z0, z_min + RAPID_OVER_MM)
                    if z0 > za:
                        moves.append(("rapid", np.array([s[0], s[1], za]) @ R, axis))
                    moves.append(("plunge", s @ R, axis))
                    pos_retracted = False
                if b != a:
                    moves.append(("feed", e @ R, axis))
        # carve the stock: the tool footprint of this level, from the level up
        carve_cols.append((zk, foot))
        cut_rows.append((zk, cut))
        pass_rows.append((zk, extra))
        Stop = np.where(foot, np.minimum(Stop, zk), Stop)
    if moves and not pos_retracted:
        last = moves[-1][1] @ R.T
        # the link rule on the stock standing after the setup's last level, at the last cut's pixel: over the part
        # and the stock by the tool radius, the holder parts clear (the terms of Zl; missing here before 2026-11-30;
        # at this pixel they add nothing, as the holder check that let the last cut be made read the same stock or
        # more, so retract_clear_mm keeps its values)
        Te = np.maximum(np.where(np.isfinite(H), H, -np.inf), Stop)
        Ze = np.maximum(Hc, dilate(Stop, rr / c + 0.5))
        off = 0.0
        for r_, ln in holder_r:
            Ze = np.maximum(Ze, dilate(Te, r_ / c + 0.5) - off - cutter.stickout)
            off += ln
        if Fe is not None:
            Ze = np.maximum(Ze, Fe)
        li, lj, lok = g.ij(last[None, :2])
        ze = float(Ze[li[0], lj[0]]) if lok[0] else math.inf
        res.retract_clear_mm = float(max(ze - last[2], 0.0)) if ze > -math.inf else 0.0
        if retract is not None:
            z1 = min(z_safe, last[2] + float(retract))
        elif plane is not None:                                  # the local plane over the last cut
            zp = float(_plane_heights(Te, Hc, cutter, float(plane), c, Fe)[li[0], lj[0]]) if lok[0] else math.inf
            z1 = min(z_safe, max(zp, ze, last[2]))
        else:
            z1 = z_safe
        if z1 > last[2]:
            moves.append(("rapid", np.array([last[0], last[1], z1]) @ R, axis))
        res.retract_mm = float(max(z1 - last[2], 0.0))
    res.moves = moves
    res.safe_stickout_mm = safe_need
    res.row_cuts = (g, rows, [(zk, cut[:, ::rows].copy()) for zk, cut in cut_rows], float(rr), float(cutter.flute),
                    cutter_full_disc(cutter))
    if any(e.any() for _, e in pass_rows):    # the boundary passes, as cut rows one pixel apart (only their pixels)
        res.pass_cuts = (g, 1, pass_rows, float(rr), float(cutter.flute), cutter_full_disc(cutter))
    # voxel carve of the stock (the planner's own leftover for the next setup)
    if carve_cols:
        zq = Qs[:, 2]
        gone = np.zeros(len(Qs), bool)
        qi, qj, qok = g.ij(Qs[:, :2])
        for zk, foot in carve_cols:
            gone |= qok & foot[qi, qj] & (zq >= zk - 1e-9) & (zq <= zk + cutter.flute)
        before = float((stock.sdf < 0).sum())
        gi = idx[gone]
        stock.sdf[gi[:, 0], gi[:, 1], gi[:, 2]] = np.float32(0.0)
        res.carved_mm3 = (before - float((stock.sdf < 0).sum())) * stock.cell ** 3
        # the free distance of the nodes that are air now (cleared here or before, or never stone): a lower bound
        lift = cutter_full_disc(cutter)
        boxes = SweptBoxes(g, rows, cut_rows, rr, cutter.flute, lift) if lift is not None else None
        if boxes is not None and boxes.ok:
            res.swept = (np.asarray(R, float).copy(), boxes)
            air = np.argwhere(stock.sdf >= 0)
            d = boxes.depth((stock.origin + air * stock.cell) @ R.T, stock.band * stock.cell)
            m = d > 0
            if m.any():
                a = air[m]
                low = (d[m] * (1.0 - 1e-6)).astype(np.float32)          # float32 rounding stays under the bound
                stock.sdf[a[:, 0], a[:, 1], a[:, 2]] = np.maximum(stock.sdf[a[:, 0], a[:, 1], a[:, 2]], low)
    res.feed_mm = sum(float(np.linalg.norm(b[1] - a[1])) for a, b in zip(moves, moves[1:]) if b[0] in ("feed", "plunge"))
    if query is not None and moves:
        g_mm, clr = gouge_flat(moves, cutter, query, allowance, check_step or c, part_field)
        res.gouge_mm, res.min_clearance_mm = g_mm, clr
    return res


def gouge_flat(moves: Sequence[Move], cutter: Cutter, query: MeshQuery, allowance: float, step: float,
               field: Optional[Field] = None):
    """(deepest penetration into the part, nearest approach) of a flat or bull cutter along the feed moves: samples
    of the bottom disc (rings at 0, r/2, r) and of the side (every `step` up the flutes) along each move, exact signed
    distance to the mesh. Penetration counts below 0, the approach is the smallest signed distance."""
    tl, al = [], []                           # 2026-12-04: per move as arrays (the same products and sums)
    for a, b in zip(moves, moves[1:]):
        if b[0] not in ("feed", "plunge"):
            continue
        L = float(np.linalg.norm(b[1] - a[1]))
        n = max(int(math.ceil(L / step)), 1)
        tl.append(a[1] + (b[1] - a[1]) * np.linspace(0.0, 1.0, n + 1)[:, None])
        al.append(np.repeat(np.asarray(b[2])[None], n + 1, axis=0))
    if not tl:
        return 0.0, math.inf
    tips = np.concatenate(tl)
    axes = np.concatenate(al)
    r = cutter.radius
    if field is not None:                     # only samples whose tool can come near the part need the exact check
        near = field.dist(tips) < r + cutter.flute + allowance + 2.0 * field.cell
        tips, axes = tips[near], axes[near]
        if not len(tips):
            return 0.0, math.inf
    R0 = frame_z(axes[0])
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = np.r_[[[0.0, 0.0]], np.c_[0.5 * r * np.cos(ang[::2]), 0.5 * r * np.sin(ang[::2])],
                 np.c_[r * np.cos(ang), r * np.sin(ang)]]
    hs = np.arange(0.0, cutter.flute + 1e-9, max(step, 1.0))
    loc = np.vstack([np.c_[ring, np.zeros(len(ring))]] +
                    [np.c_[r * np.cos(ang), r * np.sin(ang), np.full(len(ang), h)] for h in hs[1:]])
    same = np.allclose(axes, axes[0])
    if same:
        S = tips[:, None, :] + (loc @ R0)[None, :, :]
    else:
        S = np.stack([t + loc @ frame_z(a) for t, a in zip(tips, axes)])
    S = S.reshape(-1, 3)
    deep = 0.0
    if field is not None:
        # the field is a lower bound of the distance: samples it puts beyond the allowance cannot gouge and are not
        # the nearest approach; the exact check runs on the rest (keep at most 200000 of the nearest)
        fd = field.dist(S)
        if np.any(fd < -0.5 * field.cell):
            deep = field.cell                                  # a sample deep inside: at least a cell of gouge
        near = np.nonzero(fd < allowance + 0.5 * field.cell)[0]
        if len(near) > 200000:
            near = near[np.argsort(fd[near])[:200000]]
        S = S[near]
    d, _ = query.signed(S, query.h) if len(S) else (np.zeros(0), None)
    d = d[np.isfinite(d)]
    if not len(d):
        return deep, math.inf
    return float(max(deep, -d.min(), 0.0)), float(d.min())


def stock_from_box(lo, hi, cell: float) -> SdfStock:
    return SdfStock.from_box(lo, hi, cell)


# ---------------------------------------------------------------- the part model for finishing
@dataclass
class Model:
    """A part ready for finishing: the mesh, its normals, an exact distance query and a voxel distance field of the
    part and the turntable top (the obstacles of the tool body)."""
    V: np.ndarray
    F: np.ndarray
    VN: np.ndarray
    FC: np.ndarray
    FN: np.ndarray
    FA: np.ndarray
    query: MeshQuery
    field: Field
    table_r: float
    table_h: float

    @property
    def r_max(self) -> float:
        return float(np.max(np.hypot(self.V[:, 0], self.V[:, 1])))

    def r_max_between(self, z0: float, z1: float) -> float:
        """Largest horizontal radius of the part between two heights (10 mm bins, cached)."""
        if not hasattr(self, "_rbins"):
            z = self.V[:, 2]
            b = np.floor((z - z.min()) / 10.0).astype(int)
            rb = np.zeros(b.max() + 1)
            np.maximum.at(rb, b, np.hypot(self.V[:, 0], self.V[:, 1]))
            self._rbins, self._z0 = rb, float(z.min())
        i0 = int(np.clip(math.floor((min(z0, z1) - self._z0) / 10.0), 0, len(self._rbins) - 1))
        i1 = int(np.clip(math.floor((max(z0, z1) - self._z0) / 10.0), 0, len(self._rbins) - 1))
        return float(self._rbins[i0:i1 + 1].max())

    @property
    def z_top(self) -> float:
        return float(self.V[:, 2].max())


def make_model(V, F, table_radius: float = 0.0, table_height: float = 40.0, field_cell: float = 4.0,
               field_max: float = 80.0, query_h: float = 0.0) -> Model:
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    FC, FN, FA = face_geometry(V, F)
    extra = [table_mesh(table_radius, table_height)] if table_radius > 0 else []
    fld = mesh_field(V, F, field_cell, field_max, margin=float(field_max), extra=extra)
    return Model(V, F, vertex_normals(V, F), FC, FN, FA, MeshQuery(V, F, query_h), fld, float(table_radius),
                 float(table_height))


# ---------------------------------------------------------------- slicing the mesh with a plane
def slice_plane(V, F, VN, nrm, h: float, face_mask=None) -> List[Tuple[np.ndarray, np.ndarray, bool]]:
    """Polylines where the plane nrm . x = h crosses the faces (of face_mask): (points, interpolated vertex normals,
    closed). Each polyline runs counter-clockwise about nrm seen from its tip (the faces' winding decides)."""
    nrm = np.asarray(nrm, float)
    s = V @ nrm - h
    s = np.where(np.abs(s) < 1e-9, 1e-9, s)
    sF = s[F]
    cross = (sF.min(1) < 0) & (sF.max(1) > 0)
    if face_mask is not None:
        cross &= face_mask
    fi = np.nonzero(cross)[0]
    if not len(fi):
        return []
    nV = len(V)
    keys, pts, nrms = [], [], []
    ends = np.zeros((len(fi), 2), dtype=np.int64)
    found = np.zeros(len(fi), dtype=np.int64)
    ek = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        va, vb = F[fi, a], F[fi, b]
        m = s[va] * s[vb] < 0
        ek.append((m, va, vb))
    allk = []
    for m, va, vb in ek:
        allk.append(np.where(m, np.minimum(va, vb) * nV + np.maximum(va, vb), -1))
    K = np.stack(allk, 1)                                      # (nf, 3), -1 where the edge does not cross
    uk, inv = np.unique(K[K >= 0], return_inverse=True)
    node = np.full(K.shape, -1, dtype=np.int64)
    node[K >= 0] = inv
    pair = np.sort(node, axis=1)[:, 1:]                        # the two crossing edges of each face
    va, vb = uk // nV, uk % nV
    t = s[va] / (s[va] - s[vb])
    P = V[va] + (V[vb] - V[va]) * t[:, None]
    Nn = VN[va] + (VN[vb] - VN[va]) * t[:, None]
    Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-30)
    # segment direction per face: counter-clockwise about nrm seen from outside the solid
    A = V[F[fi]]
    fn = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    want = np.cross(nrm[None, :], fn)
    d = P[pair[:, 1]] - P[pair[:, 0]]
    flip = np.einsum("ij,ij->i", d, want) < 0
    pair[flip] = pair[flip][:, ::-1]
    nxt = np.full(len(uk), -1, dtype=np.int64)
    prv = np.full(len(uk), -1, dtype=np.int64)
    nxt[pair[:, 0]] = pair[:, 1]
    prv[pair[:, 1]] = pair[:, 0]
    seen = np.zeros(len(uk), bool)
    out = []
    starts = list(np.nonzero(prv < 0)[0]) + list(range(len(uk)))
    for s0 in starts:
        if seen[s0]:
            continue
        chain = [s0]
        seen[s0] = True
        cur = s0
        closed = False
        while True:
            n2 = nxt[cur]
            if n2 < 0:
                break
            if n2 == s0:
                closed = True
                break
            if seen[n2]:
                break
            chain.append(n2)
            seen[n2] = True
            cur = n2
        if len(chain) >= 2:
            out.append((P[chain], Nn[chain], closed))
    return out


def resample(P, N, step: float, closed: bool):
    """Points at most `step` apart along a polyline (closed: back to the start), normals interpolated."""
    if closed:
        P, N = np.vstack([P, P[:1]]), np.vstack([N, N[:1]])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] <= 0:
        return P[:1], N[:1]
    n = max(int(math.ceil(s[-1] / step)), 1)
    t = np.linspace(0.0, s[-1], n + 1)
    Q = np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1)
    M = np.stack([np.interp(t, s, N[:, k]) for k in range(3)], 1)
    M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-30)
    return Q, M


# ---------------------------------------------------------------- 4. ball finishing on the mesh
CHORD_TS = (0.25, 0.5, 0.75)        # the fewest fractions of a straight move where the ball is checked
CHORD_TS_MAX = 63                   # the most (a move is checked at 3, 7, 15, 31 or 63 equal fractions)


def chord_counts(length, r: float, tol: float = 0.0) -> np.ndarray:
    """How many equal fractions of a straight move the ball is checked at (3, 7, 15, 31 or 63; each set holds the
    one before, so a finer check sees everything a coarser one saw). The spacing along the move is at most
    sqrt(2 r tol): a ball of radius r that enters a point of the part by d does so over 2 sqrt(2 r d - d^2) of its
    path, so at that spacing a sample lies in every entry deeper than about tol / 4 and reads an entry of depth
    tol at no less than about 3 tol / 4. Until 2026-11-22 every move was checked at a quarter, a half and three
    quarters only: a 2.95 mm move of a 1 mm tapered ball that turned its axis 7.5 degrees entered the part by
    0.060 mm at seven eighths and read 0.008 mm (the head and fold Detail program). tol <= 0: CHORD_TOL / 2."""
    L = np.atleast_1d(np.asarray(length, float))
    h = math.sqrt(2.0 * max(float(r), 1e-6) * (float(tol) if tol and tol > 0 else 0.5 * CHORD_TOL))
    need = np.ceil(L / h) - 1.0
    n = np.full(len(L), 3, np.int64)
    for c in (7, 15, 31, CHORD_TS_MAX):
        n[need > (c - 1) // 2] = c
    return n


def _chord_groups(length, r, tol, ts):
    """[(fractions, move indices)]: the moves grouped by their count of check fractions (chord_counts), or the
    one given set `ts` for every move."""
    m = len(length)
    if ts is not None:
        return [(tuple(ts), np.arange(m))]
    n = chord_counts(length, r, tol)
    return [(tuple(np.arange(1, c + 1) / (c + 1.0)), np.nonzero(n == c)[0]) for c in np.unique(n)]
CHORD_TOL = 0.05                    # mm, the default chord tolerance of the statue passes (step parameter chord_tol)


def ball_centres(query: MeshQuery, P, N, r: float, iters: int = 10):
    """Ball centres touching the mesh: start at P + r N and push out along the direction from the nearest surface
    point until no triangle is nearer than r (alternating projection; in a concave corner the ball settles against
    both sides). Returns (centres, gap): gap is how far the ball stays from P (0 where it touches P)."""
    C = np.asarray(P, float) + r * np.asarray(N, float)
    for _ in range(iters):
        d, Q, fid, _ = query.closest(C, r * 1.05)
        bad = np.isfinite(d) & (d < r - 1e-4)
        if not bad.any():
            break
        u = C[bad] - Q[bad]
        ln = np.linalg.norm(u, axis=1, keepdims=True)
        u = np.where(ln > 1e-9, u / np.maximum(ln, 1e-12), np.asarray(N, float)[bad])
        C[bad] = Q[bad] + u * r
    gap = np.maximum(np.linalg.norm(C - np.asarray(P, float), axis=1) - r, 0.0)
    return C, gap


def _rotate_about(v, k, ang):
    """Rodrigues rotation of vectors v (n, 3) about unit axes k (n, 3) by angles ang (n,)."""
    c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
    return v * c + np.cross(k, v) * s + k * np.einsum("ij,ij->i", k, v)[:, None] * (1 - c)


def _perp(a):
    """A unit vector perpendicular to each row of a."""
    h = np.where(np.abs(a[:, 2:3]) < 0.9, _Z[None, :], np.array([[1.0, 0.0, 0.0]]))
    p = np.cross(a, h)
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def _clamp_tilt(a, tilt_max_deg: float):
    """Pull axes tilted more than tilt_max from vertical back to tilt_max (keeping their azimuth)."""
    tm = math.radians(tilt_max_deg)
    t = np.arccos(np.clip(a[:, 2], -1, 1))
    over = t > tm
    if over.any():
        h = a[over, :2]
        hn = np.linalg.norm(h, axis=1, keepdims=True)
        h = np.where(hn > 1e-9, h / np.maximum(hn, 1e-12), np.array([[1.0, 0.0]]))
        a = a.copy()
        a[over] = np.c_[math.sin(tm) * h, np.full(int(over.sum()), math.cos(tm))]
    return a


def choose_axes(model: Model, C, N, cutter: Cutter, up_bias: float = 0.3, max_angle_deg: float = 75.0,
                tilt_max_deg: float = 110.0, margin: float = 1.0, cones=(10.0, 20.0, 32.0, 45.0, 60.0),
                n_az: int = 8, prev=None, normal_cones=(30.0, 45.0, 60.0, 70.0), n_az_normal: int = 16):
    """Tool axis per ball centre: the surface normal leaned towards +z by `up_bias`, else the nearest of the
    candidates on cones about it, else on wider cones about the normal itself (`normal_cones`, `n_az_normal`
    azimuths: the leaned cones miss axes leaning far the other way), that keeps the body (flutes above the ball,
    shank, collet nut, spindle) clear of the part and the table, within max_angle of the normal and tilt_max of
    vertical. The feasible axes form an accessibility cone per point; the search picks the one nearest the preferred
    axis (docs/STATUE_MILLING.md). Returns (axes, ok)."""
    C, N = np.atleast_2d(C), np.atleast_2d(N)
    pref = N + up_bias * _Z[None, :]
    pref /= np.linalg.norm(pref, axis=1, keepdims=True)
    pref = _clamp_tilt(pref, tilt_max_deg)
    off = cutter.centre_offset()
    # the cutting part touches the stone: the ball by the push-out, a V flank by cone_lift; the body above is checked
    t_from = cutter.flute if cutter.kind == "cone" else off + max(cutter.r, 1.5 * model.field.cell)
    ca = math.cos(math.radians(max_angle_deg))

    def feasible(idx, A):
        good = np.einsum("ij,ij->i", A, N[idx]) >= ca
        good &= A[:, 2] >= math.cos(math.radians(tilt_max_deg)) - 1e-9
        if good.any():
            sel = np.nonzero(good)[0]
            good[sel] = body_clear(model.field, C[idx][sel] - off * A[sel], A[sel], cutter, t_from, margin)
        return good

    A = pref.copy()
    ok = feasible(np.arange(len(C)), A)
    todo = np.nonzero(~ok)[0]
    p1 = _perp(pref)
    for th in cones:
        if not len(todo):
            break
        for k in range(n_az):
            if not len(todo):
                break
            phi = 2 * math.pi * k / n_az
            kax = _rotate_about(p1[todo], pref[todo], np.full(len(todo), phi))
            cand = _rotate_about(pref[todo], kax, np.full(len(todo), math.radians(th)))
            good = feasible(todo, cand)
            A[todo[good]] = cand[good]
            ok[todo[good]] = True
            todo = todo[~good]
    if len(todo) and normal_cones:
        Nn = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        p2 = _perp(Nn)
        for th in normal_cones:
            if not len(todo) or th > max_angle_deg + 1e-9:
                break
            for k in range(n_az_normal):
                if not len(todo):
                    break
                phi = 2 * math.pi * (k + 0.5 * (int(th) % 2)) / n_az_normal
                kax = _rotate_about(p2[todo], Nn[todo], np.full(len(todo), phi))
                cand = _rotate_about(Nn[todo], kax, np.full(len(todo), math.radians(th)))
                good = feasible(todo, cand)
                A[todo[good]] = cand[good]
                ok[todo[good]] = True
                todo = todo[~good]
    return A, ok


def limit_rate(A, C, rate_rad_per_mm: float):
    """Turn the axis at most `rate` radians per mm of travel, forward then backward along the pass (as
    studio.cam._limit_axis_rate)."""
    if rate_rad_per_mm <= 0 or len(A) < 2:
        return A
    A = A.copy()
    ds = np.r_[0.0, np.linalg.norm(np.diff(C, axis=0), axis=1)]
    for fwd in (True, False):
        rng = range(1, len(A)) if fwd else range(len(A) - 2, -1, -1)
        for k in rng:
            j = k - 1 if fwd else k + 1
            lim = rate_rad_per_mm * max(ds[k] if fwd else ds[j], 1e-6)
            cth = float(np.clip(A[k] @ A[j], -1.0, 1.0))
            ang = math.acos(cth)
            if ang > lim:
                w = A[k] - A[j] * cth
                w /= max(np.linalg.norm(w), 1e-12)
                A[k] = math.cos(lim) * A[j] + math.sin(lim) * w
    return A


def smooth_axes(A, window: int):
    if window <= 1 or len(A) < 3:
        return A
    k = int(window)
    pad = np.pad(A, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
    S = np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(3)], 1)
    return S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12)


@dataclass
class Pass:
    tips: np.ndarray        # (n, 3) tool tip, part frame
    axes: np.ndarray        # (n, 3) unit tool axis
    centres: np.ndarray     # (n, 3) ball centre (the tip for a V tool)
    family: str = ""
    closed: bool = False
    gap: Optional[np.ndarray] = None     # how far the ball stays from the slice point (rest marker)


@dataclass
class FinishResult:
    passes: List[Pass]
    points: int = 0
    dropped: int = 0                 # slice points with no collision-free axis (left for another tool or hand)
    dropped_area_mm2: float = 0.0
    fallbacks: int = 0               # points where the smoothed axis collided and the raw one was kept
    max_rate_deg_mm: float = 0.0
    gouge_mm: float = 0.0
    safe_stickout_mm: float = 0.0
    rest_points: int = 0             # points the ball cannot touch (gap above the rest threshold)
    length_mm: float = 0.0
    messages: List[str] = field(default_factory=list)
    # why points were dropped (areas, mm2): no clear axis in the searched cone (the body, holder or spindle meets
    # the part or the table for every axis: line of sight with this tool), a gap narrower than the ball (a smaller
    # tool's work), or a run too short to cut after the splits (a planner refusal)
    dropped_no_axis_mm2: float = 0.0
    dropped_narrow_mm2: float = 0.0
    dropped_short_mm2: float = 0.0
    scallop_mm: float = 0.0          # the cusp target the planes were spaced for (0 = a fixed stepover)
    flat_stepover_mm: float = 0.0    # its surface stepover on a flat face
    plane_count: Optional[Dict[str, int]] = None
    chord_gouge_mm: float = 0.0      # deepest ball penetration on the straight moves between points (in gouge_mm)
    chord: Optional[Dict[str, object]] = None     # refine_chords numbers (ChordStats.report), None = not refined

    def report(self) -> Dict[str, object]:
        extra = {} if not self.scallop_mm else {"scallop_mm": self.scallop_mm,
                                                "flat_stepover_mm": round(self.flat_stepover_mm, 3),
                                                "planes": self.plane_count}
        extra.update(self.chord or {})
        extra["chord_gouge_mm"] = round(self.chord_gouge_mm, 4)
        return {**extra, "passes": len(self.passes), "points": self.points, "dropped_points": self.dropped,
                "dropped_area_cm2": round(self.dropped_area_mm2 / 100, 1),
                "dropped_no_axis_cm2": round(self.dropped_no_axis_mm2 / 100, 1),
                "dropped_narrow_cm2": round(self.dropped_narrow_mm2 / 100, 1),
                "dropped_short_cm2": round(self.dropped_short_mm2 / 100, 1), "axis_fallbacks": self.fallbacks,
                "max_axis_rate_deg_per_mm": round(self.max_rate_deg_mm, 3), "gouge_mm": round(self.gouge_mm, 4),
                "safe_stickout_mm": round(self.safe_stickout_mm, 1), "rest_points": self.rest_points,
                "length_m": round(self.length_mm / 1000, 2)}


def scallop_stepover(radius: float, scallop: float, kappa=0.0):
    """Surface stepover (mm, between two contact curves, across the passes) that keeps the cusp of a ball of
    `radius` at or below `scallop` on a surface of normal curvature kappa across the passes (1/mm, convex > 0): the
    exact two-circle form of studio.ops.local_stepover (Vickers and Quan 1989); flat: 2 sqrt(h (2R - h))."""
    from .studio.ops import local_stepover
    return local_stepover(float(radius), float(scallop), kappa)


def face_plane_spacing(model: Model, e, radius: float, scallop: float, curvature_aware: bool = False) -> np.ndarray:
    """Largest spacing (mm) of iso-planes e . x = h per face that keeps the ball's cusp at or below `scallop`
    there: the surface stepover times the face's slope factor sqrt(1 - (n . e)^2) (two planes h apart cross a plane
    face of normal n h / sqrt(1 - (n . e)^2) apart on the surface). Exact on plane faces. With curvature_aware the
    surface stepover uses the normal curvature across the passes (statue.curvature, averaged over the face's
    vertices); else the flat value, which is conservative on concave faces and short of the target on convex ones
    (the cusp there is larger: Vickers and Quan's effective radius 1/R + kappa)."""
    e = np.asarray(e, float) / np.linalg.norm(e)
    g = np.sqrt(np.maximum(1.0 - (model.FN @ e) ** 2, 0.0))
    if not curvature_aware:
        return scallop_stepover(radius, scallop) * g
    kmax, kmin, dmax, dmin = curvature(model.V, model.F, model.VN)
    t = e[None, :] - (model.VN @ e)[:, None] * model.VN               # the across direction at each vertex
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    kv = kmax * np.einsum("ij,ij->i", t, dmax) ** 2 + kmin * np.einsum("ij,ij->i", t, dmin) ** 2
    return np.asarray(scallop_stepover(radius, scallop, kv[model.F].mean(1))) * g


def plane_levels(V, F, e, spacing, face_mask, descending: bool, min_spacing: float) -> np.ndarray:
    """Heights h of the iso-planes e . x = h over the faces of face_mask, spaced so each strip between two planes
    is no wider than the smallest per-face `spacing` of the faces it crosses (the strip test of
    studio.ops.adaptive_raster_paths): the next spacing d is the largest found by bisection with d <= min(spacing
    of the faces overlapping the strip of width d), never below min_spacing. The first plane lies half a spacing
    inside the extreme face."""
    m = np.nonzero(np.asarray(face_mask, bool))[0]
    if not len(m):
        return np.zeros(0)
    s = V[F[m]] @ np.asarray(e, float)
    fmin, fmax = s.min(1), s.max(1)
    sp = np.maximum(np.asarray(spacing, float)[m], float(min_spacing))
    sgn = -1.0 if descending else 1.0
    end = fmin.min() if descending else fmax.max()
    top = fmax.max() if descending else fmin.min()
    big = float(sp.max())

    def strip_min(h, d):
        a, b = (h - d, h) if descending else (h, h + d)
        hit = (fmax >= a) & (fmin <= b)
        return float(sp[hit].min()) if hit.any() else math.inf

    h = top + sgn * 0.5 * min(strip_min(top, big), big)
    out = []
    while (h > end) if descending else (h < end):
        out.append(h)
        if strip_min(h, big) >= big:
            d = big
        else:
            lo_d, hi_d = max(strip_min(h, big), float(min_spacing)), big   # the wide strip holds the narrow one
            for _ in range(8):
                mid = 0.5 * (lo_d + hi_d)
                if strip_min(h, mid) >= mid:
                    lo_d = mid
                else:
                    hi_d = mid
            d = lo_d
        h = h + sgn * d
    return np.asarray(out)


def slice_passes(model: Model, stepover: float, step: float, threshold_deg: float = 45.0, overlap_deg: float = 5.0,
                 families: Sequence[str] = ("contour", "raster"), face_mask=None, spacing=None,
                 min_spacing: float = 0.5):
    """Iso-planar slices on the mesh: horizontal planes (contours round the table axis) on faces steeper than
    threshold - overlap, vertical planes y = const on faces shallower than threshold + overlap (the steep and
    shallow split). Returns [(points, normals, closed, family)] top-down / front-to-back, resampled at `step`.

    spacing: None = planes `stepover` apart. Else a function (plane normal) -> largest plane spacing per face
    (face_plane_spacing): each family's planes are placed by plane_levels, so the surface distance between two
    passes stays within the scallop stepover on every face of that family (no strip is left between passes)."""
    V, F, VN, FN = model.V, model.F, model.VN, model.FN
    nz = np.abs(FN[:, 2])
    out = []
    lo, hi = V.min(0), V.max(0)
    base = np.ones(len(F), bool) if face_mask is None else np.asarray(face_mask, bool)
    ey = np.array([0.0, 1.0, 0.0])
    if "contour" in families:
        m = base & (nz <= math.cos(math.radians(threshold_deg - overlap_deg)))
        hs = np.arange(hi[2] - 0.5 * stepover, lo[2], -stepover) if spacing is None else \
            plane_levels(V, F, _Z, spacing(_Z), m, True, min_spacing)
        for h in hs:
            for P, Nn, cl in slice_plane(V, F, VN, _Z, h, m):
                Q, M = resample(P, Nn, step, cl)
                if len(Q) >= 2:
                    out.append((Q, M, cl, "contour"))
    if "raster" in families:
        m = base & (nz >= math.cos(math.radians(threshold_deg + overlap_deg)))
        hs = np.arange(lo[1] + 0.5 * stepover, hi[1], stepover) if spacing is None else \
            plane_levels(V, F, ey, spacing(ey), m, False, min_spacing)
        for h in hs:
            for P, Nn, cl in slice_plane(V, F, VN, ey, h, m):
                Q, M = resample(P, Nn, step, cl)
                if len(Q) >= 2:
                    out.append((Q, M, cl, "raster"))
    return out


def _bridge_axes(model: Model, cutter: Cutter, C, A, ok, ax, fits, N, closed: bool, t_from: float, off: float,
                 margin: float, max_angle_deg: float, tilt_max_deg: float, bridge_max: int) -> None:
    """In place, along one slice: a gap of at most bridge_max points without a clear axis (where the ball fits)
    between two points with one gets the axis turned between the gap's ends (normalised linear blend), where that
    axis keeps the body clear and stays within max_angle of the normal and tilt_max of vertical. The cone search
    samples a few axes per point; the blend is often clear where none of them was."""
    n = len(C)
    if bridge_max <= 0 or n < 3 or ok.all() or not ok.any():
        return
    ca, ct = math.cos(math.radians(max_angle_deg)), math.cos(math.radians(tilt_max_deg))
    i = 0
    while i < n:
        if ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and not ok[j + 1]:
            j += 1
        a, b, i = i, j, j + 1
        L = b - a + 1
        lo, hi = a - 1, b + 1
        if L > bridge_max or not fits[a:b + 1].all():
            continue
        if lo < 0 or hi >= n:
            if not closed:
                continue
            lo, hi = lo % n, hi % n
            if not (ok[lo] and ok[hi]):
                continue
        t = np.arange(1, L + 1, dtype=float) / (L + 1)
        Ab = A[lo][None, :] * (1 - t)[:, None] + A[hi][None, :] * t[:, None]
        ln = np.linalg.norm(Ab, axis=1)
        if np.any(ln < 1e-6):
            continue
        Ab = Ab / ln[:, None]
        Nn = N[a:b + 1] / np.maximum(np.linalg.norm(N[a:b + 1], axis=1, keepdims=True), 1e-12)
        if not np.all((np.einsum("ij,ij->i", Ab, Nn) >= ca) & (Ab[:, 2] >= ct - 1e-9)):
            continue
        if body_clear(model.field, C[a:b + 1] - off * Ab, Ab, cutter, t_from, margin).all():
            A[a:b + 1] = Ab
            ok[a:b + 1] = True
            ax[a:b + 1] = True


def finish_passes(model: Model, cutter: Cutter, stepover: float, step: float = 2.0, threshold_deg: float = 45.0,
                  allowance: float = 0.0, up_bias: float = 0.3, max_angle_deg: float = 75.0,
                  tilt_max_deg: float = 110.0, axis_rate_deg_mm: float = 2.0, smooth: int = 7,
                  families: Sequence[str] = ("contour", "raster"), face_mask=None, margin: float = 1.0,
                  rest_threshold: float = 0.3, min_points: int = 6, bridge_max: int = 3, scallop: float = 0.0,
                  curvature_aware: bool = False, min_stepover: float = 0.0,
                  chord_tol: float = CHORD_TOL) -> FinishResult:
    """5-axis ball (or tapered ball) finishing on the mesh, not on a height field. Slices (slice_passes) give the
    contact points; the ball centre is pushed off the mesh until it touches without cutting (ball_centres, exact
    distance), lifted by the allowance; the axis comes from choose_axes (the collision-free cone about the normal),
    is smoothed along the pass (moving average, then a turn-rate limit) and kept only where the smoothed axis is
    still clear, else the raw clear axis is used (a fallback). A gap of up to `bridge_max` points without a clear
    axis between two points with one is bridged where the axis turned between its ends is clear (_bridge_axes).
    Points with no clear axis split the pass and are reported (dropped). A pass of a closed slice stays closed.

    scallop > 0 (mm, the cusp target): the planes are not `stepover` apart; each family's planes are spaced from the
    scallop stepover of the ball (scallop_stepover, Vickers and Quan's two-circle form) times each face's slope to
    the plane (face_plane_spacing, plane_levels), so the passes are no further apart on the surface than the cusp
    allows, on steep (contour) and shallow (raster) faces alike. min_stepover (mm, 0 = a tenth of the flat value)
    bounds the plane spacing from below.

    chord_tol > 0 (mm): the robot cuts the straight line between two points, which on a curved surface enters the
    part (convex) or leaves it (concave) by up to the sagitta. The passes are refined (refine_chords) until the ball
    on every move stays within chord_tol of the surface; gouge_mm then includes the deepest chord penetration
    (chord_deviation), not only the points. 0 = off (the points only, as before 2026-11-16)."""
    res = FinishResult([])
    r = cutter.r
    off = cutter.centre_offset()
    spacing = None
    if scallop and scallop > 0:
        if cutter.kind not in ("ball", "taper") or not 0 < scallop < r:
            raise ValueError("a scallop target needs a ball or tapered ball with radius above it (r {:g} mm, "
                             "scallop {:g} mm)".format(r, scallop))
        flat = float(scallop_stepover(r, scallop))
        min_sp = float(min_stepover) if min_stepover and min_stepover > 0 else 0.1 * flat
        cache = {}

        def _spacing(e):
            k = tuple(np.round(e, 9))
            if k not in cache:
                cache[k] = face_plane_spacing(model, e, r, scallop, curvature_aware)
            return cache[k]
        spacing = _spacing
        res.scallop_mm = float(scallop)
        res.flat_stepover_mm = flat
    else:
        min_sp = 0.5
    slices = slice_passes(model, stepover, step, threshold_deg, 5.0, families, face_mask, spacing, min_sp)
    if spacing is not None and slices:
        res.plane_count = {f: len({round(float(np.mean(sl[0] @ (_Z if f == "contour" else np.array([0, 1.0, 0])))),
                                         3) for sl in slices if sl[3] == f}) for f in families}
    if not slices:
        return res
    allP = np.vstack([s[0] for s in slices])
    allN = np.vstack([s[1] for s in slices])
    C, gap = ball_centres(model.query, allP, allN, r + allowance) if off > 0 else (allP.copy(), np.zeros(len(allP)))
    A, ok = choose_axes(model, C, allN, cutter, up_bias, max_angle_deg, tilt_max_deg, margin)
    ax_ok = ok.copy()
    fits = np.ones(len(C), bool)          # the ball fits there (the push-out freed its centre)
    if off > 0:          # a centre the push-out could not free (a gap narrower than the ball) is not cut
        dmin, *_ = model.query.closest(C, (r + allowance) * 1.05)
        fits = ~(np.isfinite(dmin) & (dmin < r + allowance - 0.02))
        ok &= fits
    cell_a = step * (res.flat_stepover_mm if res.scallop_mm else stepover)   # surface area per point (about)
    nd = {"axis": 0, "narrow": 0, "short": 0}
    res.rest_points = int((gap > rest_threshold).sum())
    t_from = off + max(cutter.r, 1.5 * model.field.cell)
    k0 = 0
    rate = math.radians(axis_rate_deg_mm)
    for P, Nn, closed, fam in slices:
        n = len(P)
        sl = slice(k0, k0 + n)
        k0 += n
        Cs, As, oks, gs = C[sl], A[sl].copy(), ok[sl].copy(), gap[sl]
        axs = ax_ok[sl].copy()
        _bridge_axes(model, cutter, Cs, As, oks, axs, fits[sl], Nn, closed, t_from, off, margin, max_angle_deg,
                     tilt_max_deg, bridge_max)
        nd["axis"] += int((~axs).sum())
        nd["narrow"] += int((axs & ~oks).sum())
        if not oks.any():
            res.dropped += n
            continue
        # split at points without a clear axis
        runs = _runs_1d(oks)
        if closed and oks.all():
            runs = [(0, n - 1)]
        for a, b in runs:
            if b - a + 1 < min_points:
                res.dropped += b - a + 1
                nd["short"] += b - a + 1
                continue
            Cr, Ar = Cs[a:b + 1], As[a:b + 1]
            S = limit_rate(smooth_axes(Ar, smooth), Cr, rate)
            good = body_clear(model.field, Cr - off * S, S, cutter, t_from, margin)
            good &= np.einsum("ij,ij->i", S, Nn[a:b + 1]) >= math.cos(math.radians(max_angle_deg + 5.0))
            res.fallbacks += int((~good).sum())
            S[~good] = Ar[~good]
            tips = Cr - off * S
            # a turn far above the rate limit (a fallback next to smoothed axes, a jump of the slice) splits the pass
            ds = np.linalg.norm(np.diff(Cr, axis=0), axis=1)
            ang = np.arccos(np.clip(np.einsum("ij,ij->i", S[1:], S[:-1]), -1, 1))
            jump = (ang > np.maximum(3 * rate * ds, math.radians(20.0))) | (ds > 4.0 * step)
            cuts = np.r_[0, np.nonzero(jump)[0] + 1, len(Cr)]
            whole = len(cuts) == 2 and bool(closed and a == 0 and b == n - 1)
            for u, v in zip(cuts[:-1], cuts[1:]):
                if v - u < min_points:
                    res.dropped += int(v - u)
                    nd["short"] += int(v - u)
                    continue
                res.passes.append(Pass(tips[u:v], S[u:v], Cr[u:v], fam, whole, gs[a:b + 1][u:v]))
                res.points += int(v - u)
        res.dropped += int((~oks).sum())
    res.dropped_area_mm2 = res.dropped * cell_a
    res.dropped_no_axis_mm2 = nd["axis"] * cell_a
    res.dropped_narrow_mm2 = nd["narrow"] * cell_a
    res.dropped_short_mm2 = nd["short"] * cell_a
    if chord_tol and chord_tol > 0 and off > 0 and res.passes:
        cs = ChordStats()
        res.passes = refine_chords(model, cutter, res.passes, float(chord_tol), allowance, margin=margin, stats=cs,
                                   axis_kw={"up_bias": up_bias, "max_angle_deg": max_angle_deg,
                                            "tilt_max_deg": tilt_max_deg})
        res.chord = cs.report(float(chord_tol))
        res.points = int(sum(len(p.tips) for p in res.passes))
    for p in res.passes:
        if len(p.tips) > 1:
            ds = np.linalg.norm(np.diff(p.centres, axis=0), axis=1)
            res.length_mm += float(ds.sum())
            ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", p.axes[1:], p.axes[:-1]), -1, 1)))
            with np.errstate(divide="ignore", invalid="ignore"):
                rr = np.where(ds > 0.05, ang / np.maximum(ds, 1e-9), 0.0)
            res.max_rate_deg_mm = max(res.max_rate_deg_mm, float(rr.max()) if len(rr) else 0.0)
    if res.passes:
        allC = np.vstack([p.centres for p in res.passes])
        d, _, _, _ = model.query.closest(allC, r + 1.0) if off > 0 else (np.full(len(allC), np.inf), 0, 0, 0)
        res.gouge_mm = float(max(0.0, (r + allowance) - np.min(d))) if np.isfinite(d).any() else 0.0
        if res.chord:        # the straight moves between the points too (chord_deviation, after refinement)
            res.chord_gouge_mm = float(res.chord["chord_pen_after_mm"])
        elif off > 0:
            pen = [chord_deviation(model.query, p.tips, p.axes, off, r + allowance, p.closed)[0]
                   for p in res.passes if len(p.tips) > 1]
            res.chord_gouge_mm = float(np.concatenate(pen).max()) if pen else 0.0
        if off > 0:
            res.gouge_mm = max(res.gouge_mm, res.chord_gouge_mm)
        tips = np.vstack([p.tips for p in res.passes])
        axes = np.vstack([p.axes for p in res.passes])
        need = holder_need(model.field, tips, axes, cutter, margin)
        res.safe_stickout_mm = float(np.max(need[np.isfinite(need)])) if np.isfinite(need).any() else math.inf
    return res


# ---------------------------------------------------------------- chord error of the straight moves between points
def _blend_axes(a0, a1, t):
    a = np.asarray(a0, float) * (1 - t) + np.asarray(a1, float) * t
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def chord_deviation(query: MeshQuery, tips, axes, off: float, r: float, closed: bool = False,
                    ts=None, reach: float = 1.0, tol: float = 0.0):
    """The ball between two points of a pass. The robot moves the tip on the straight line between two posted
    points and turns the axis between them (normalised linear blend, as cam.simplify and the planner model the
    linear move); the ball centre sits `off` up the axis from the tip. Per move, at the fractions `ts` (None: as
    many equal fractions as the length of the move needs for the tolerance `tol`, chord_counts): the exact
    distance d of the ball centre to the mesh. Returns (pen, lift) per move (n - 1, or n when closed): pen = the
    deepest r - d > 0 (the ball enters the part: a gouge), lift = the largest d - r > 0 (it leaves the surface:
    stone left). A centre with no triangle within r + reach counts as lifted by reach."""
    T, A = np.asarray(tips, float), np.asarray(axes, float)
    if closed and len(T) > 2:
        T, A = np.vstack([T, T[:1]]), np.vstack([A, A[:1]])
    if len(T) < 2:
        return np.zeros(0), np.zeros(0)
    return chord_moves(query, T[:-1], A[:-1], T[1:], A[1:], off, r, ts, reach, tol)


def chord_moves(query: MeshQuery, T0, A0, T1, A1, off: float, r: float, ts=None, reach: float = 1.0,
                tol: float = 0.0):
    """chord_deviation of the moves T0[i] -> T1[i] (tips) with axes A0[i] -> A1[i]: (pen, lift) per move."""
    T0, T1 = np.asarray(T0, float).reshape(-1, 3), np.asarray(T1, float).reshape(-1, 3)
    A0, A1 = np.asarray(A0, float).reshape(-1, 3), np.asarray(A1, float).reshape(-1, 3)
    m = len(T0)
    if m < 1:
        return np.zeros(0), np.zeros(0)
    L = np.maximum(np.linalg.norm(T1 - T0, axis=1), np.linalg.norm(T1 + off * A1 - T0 - off * A0, axis=1))
    pen, lift = np.zeros(m), np.zeros(m)
    for fr, idx in _chord_groups(L, r, tol, ts):
        if not len(idx):
            continue
        P = np.vstack([T0[idx] * (1 - t) + T1[idx] * t + off * _blend_axes(A0[idx], A1[idx], t) for t in fr])
        d, *_ = query.closest(P, r + reach)
        dev = np.where(np.isfinite(d), d - r, reach).reshape(len(fr), len(idx))
        pen[idx], lift[idx] = np.maximum(-dev.min(0), 0.0), np.maximum(dev.max(0), 0.0)
    return pen, lift


def _rotvec_between(R0, R1):
    """Rotation vectors w (n, 3) in the frame of R0 with R1 = R0 exp([w]) (angles below pi)."""
    Rr = np.einsum("nji,njk->nik", R0, R1)
    c = np.clip((np.einsum("nii->n", Rr) - 1.0) / 2.0, -1.0, 1.0)
    ang = np.arccos(c)
    v = np.c_[Rr[:, 2, 1] - Rr[:, 1, 2], Rr[:, 0, 2] - Rr[:, 2, 0], Rr[:, 1, 0] - Rr[:, 0, 1]]
    s = np.sin(ang)
    k = np.where((s > 1e-9)[:, None], v / np.maximum(2 * s, 1e-12)[:, None], 0.5 * v)
    return k * np.where(s > 1e-9, ang, 1.0)[:, None]


def posted_chords(query: MeshQuery, tips, rots, off: float, r: float, moves=None, ts=None,
                  reach: float = 1.0, dist=None, tol: float = 0.0):
    """chord_deviation of posted linear moves with their full orientation: the tip on the straight line and the
    tool frame turned by the shortest rotation between the two targets (the controller's orientation slerp, so a
    change of spin about the axis counts); the ball centre `off` along the tool axis (minus the frame's z, which
    points from the flange to the tip). tips (n, 3) mm and rots (n, 3, 3) in the part frame; moves: indices j of
    the moves j -> j + 1 to check (default all). ts: the check fractions (None: per move from its length and the
    tolerance `tol`, chord_counts). dist: (points, rmax) -> distances, default
    query.closest(...)[0] (lithocam.gpu.meshdist.closest_distance is the GPU one). Returns (pen, lift) per checked
    move."""
    T, R = np.asarray(tips, float), np.asarray(rots, float)
    j = np.arange(len(T) - 1) if moves is None else np.asarray(moves, np.int64)
    if not len(j):
        return np.zeros(0), np.zeros(0)
    w = _rotvec_between(R[j], R[j + 1])
    ang = np.linalg.norm(w, axis=1)
    k = w / np.maximum(ang, 1e-12)[:, None]
    ez = np.array([0.0, 0.0, 1.0])
    L = np.maximum(np.linalg.norm(T[j + 1] - T[j], axis=1),
                   np.linalg.norm((T[j + 1] - off * R[j + 1][:, :, 2]) - (T[j] - off * R[j][:, :, 2]), axis=1))
    pen, lift = np.zeros(len(j)), np.zeros(len(j))
    for fr, idx in _chord_groups(L, r, tol, ts):
        if not len(idx):
            continue
        ji, P = j[idx], []
        for t in fr:
            a = ang[idx] * t
            rz = ez[None, :] * np.cos(a)[:, None] + np.cross(k[idx], ez[None, :]) * np.sin(a)[:, None] + \
                k[idx] * k[idx][:, 2:3] * (1 - np.cos(a))[:, None]       # Rodrigues: Rot(k, a) e_z
            z = np.einsum("nij,nj->ni", R[ji], rz)
            P.append(T[ji] * (1 - t) + T[ji + 1] * t - off * z)
        d = query.closest(np.vstack(P), r + reach)[0] if dist is None else dist(np.vstack(P), r + reach)
        dev = np.where(np.isfinite(d), d - r, reach).reshape(len(fr), len(idx))
        pen[idx], lift[idx] = np.maximum(-dev.min(0), 0.0), np.maximum(dev.max(0), 0.0)
    return pen, lift


@dataclass
class ChordStats:
    """What refine_chords did over a set of passes."""
    points_before: int = 0
    points_added: int = 0
    pen_before_mm: float = 0.0           # deepest chord penetration before (mm)
    over_before: int = 0                 # moves over the tolerance before (penetration or lift)
    pen_after_mm: float = 0.0
    lift_after_mm: float = 0.0
    gouge_splits: int = 0                # moves whose gouge could not be refined away: the pass is split there
    lift_left: int = 0                   # moves still lifted over the tolerance (no clear axis there; stone left)
    dropped_points: int = 0              # points of runs left shorter than 2 after a split
    over_after: int = 0                  # moves over the tolerance after (lifts kept, see lift_left)
    # why a gouging move was split: still over after max_depth halvings, shorter than min_len, the surface under it
    # is not near the move (far), the push-out did not free the ball (not_freed), no clear axis there (no_axis)
    split_reasons: Dict[str, int] = field(default_factory=lambda: {"depth": 0, "short": 0, "far": 0,
                                                                   "not_freed": 0, "no_axis": 0})

    def report(self, tol: float) -> Dict[str, object]:
        return {"chord_tol_mm": tol, "chord_points_before": self.points_before,
                "chord_points_added": self.points_added,
                "chord_growth": round(self.points_added / max(self.points_before, 1), 3),
                "chord_pen_before_mm": round(self.pen_before_mm, 3), "chord_moves_over_tol_before": self.over_before,
                "chord_pen_after_mm": round(self.pen_after_mm, 4), "chord_lift_after_mm": round(self.lift_after_mm, 3),
                "chord_moves_over_tol_after": self.over_after,
                "chord_gouge_splits": self.gouge_splits, "chord_split_reasons": dict(self.split_reasons),
                "chord_lift_left": self.lift_left, "chord_dropped_points": self.dropped_points}


FLUTE_STEP_MM = 1.0      # spacing of the spheres along the flutes (the capsule is under-read by <= h^2 / (8 r))


def flute_pen(model: "Model", cutter: Cutter, tips, axes, step: float = FLUTE_STEP_MM) -> np.ndarray:
    """How far (mm) the flutes above the ball enter the part, per pose (tips, unit axes (n, 3), part frame); <= 0 or
    -inf = clear. The flutes are spheres of the cutting radius every `step` mm from one step above the ball centre
    to the flute top (the ball itself is the cut's contact, checked by the chord rules). Exact mesh distance
    (MeshQuery); spheres the part's voxel field puts farther than their radius plus two cells are clear (Field's
    error is under 1.5 cells), and spheres outside the field's grid are always queried. A ball or tapered ball
    only (a V tool cuts with its flank): other kinds give -inf."""
    tips, axes = np.atleast_2d(np.asarray(tips, float)), np.atleast_2d(np.asarray(axes, float))
    pen = np.full(len(tips), -np.inf)
    off = cutter.centre_offset()
    if cutter.kind not in ("ball", "taper") or off <= 0 or cutter.flute <= off + 1e-9 or not len(tips):
        return pen
    n = int(math.ceil((cutter.flute - off) / step))
    t = np.linspace(off, cutter.flute, n + 1)[1:]
    rad = np.array([max(cutter.radius_at(x), cutter.r) for x in t])
    fld = model.field
    for s in range(0, len(tips), 20000):
        P = tips[s:s + 20000, None, :] + axes[s:s + 20000, None, :] * t[None, :, None]
        R = np.broadcast_to(rad[None, :], P.shape[:2])
        q = np.rint((P - fld.origin) / fld.cell).astype(np.int64)
        in_grid = np.all((q >= 0) & (q < np.array(fld.shape)), axis=-1)
        need = ~in_grid | (fld.dist(P) < R + 2.0 * fld.cell)
        if not need.any():
            continue
        d, *_ = model.query.closest(P[need], float(rad.max()) + 1.0)
        full = np.full(P.shape[:2], -np.inf)
        full[need] = np.where(np.isfinite(d), R[need] - d, -np.inf)
        pen[s:s + 20000] = full.max(axis=1)
    return pen


def split_flute_contacts(model: "Model", cutter: Cutter, passes: Sequence["Pass"], tol: float = CHORD_TOL,
                         min_points: int = 2) -> Tuple[List["Pass"], Dict[str, object]]:
    """The passes with no point and no straight move where the flutes above the ball enter the part by more than
    `tol` (flute_pen at each point and at the middle of each move, axis blended). A point over it is left out; a
    move over it splits the pass between its two points; runs shorter than `min_points` are left out. Found by the
    statue fast loop (2026-11-16): at some pass ends in concave folds the cut itself had the flutes 0.3 to 2.3 mm
    in the stone (the ball on the surface), which the ball-only chord check and the field body check (4 mm cells,
    from above the ball) do not see; the retract along the axis then moved the ball through the same stone."""
    rep = {"flute_points_checked": 0, "flute_points_dropped": 0, "flute_moves_split": 0, "flute_pen_max_mm": 0.0,
           "flute_dropped_length_mm": 0.0}
    if cutter.kind not in ("ball", "taper") or cutter.centre_offset() <= 0:
        return list(passes), rep
    out: List[Pass] = []
    for p in passes:
        n = len(p.tips)
        rep["flute_points_checked"] += n
        ppt = flute_pen(model, cutter, p.tips, p.axes)
        bad_pt = ppt > tol
        idx = list(range(n)) + ([0] if p.closed and n > 2 else [])
        a, b = np.asarray(idx[:-1], int), np.asarray(idx[1:], int)
        bad_mv = np.zeros(len(a), bool)
        pm = np.zeros(0)
        if len(a):
            am = p.axes[a] + p.axes[b]
            am /= np.maximum(np.linalg.norm(am, axis=1, keepdims=True), 1e-12)
            pm = flute_pen(model, cutter, 0.5 * (p.tips[a] + p.tips[b]), am)
            bad_mv = pm > tol
        allp = np.r_[ppt, pm]
        allp = allp[np.isfinite(allp)]
        if len(allp):
            rep["flute_pen_max_mm"] = max(rep["flute_pen_max_mm"], float(allp.max()))
        if not bad_pt.any() and not bad_mv.any():
            out.append(p)
            continue
        rep["flute_points_dropped"] += int(bad_pt.sum())
        rep["flute_moves_split"] += int(bad_mv.sum())
        # runs of good points joined by good moves (a closed pass opens where it is cut)
        keep = ~bad_pt
        runs, cur = [], []
        for k in range(n):
            if not keep[k]:
                if cur:
                    runs.append(cur)
                cur = []
                continue
            if cur and bad_mv[k - 1]:
                runs.append(cur)
                cur = []
            cur.append(k)
        if cur:
            runs.append(cur)
        if p.closed and len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == n - 1 and not bad_mv[-1]:
            runs[0] = runs.pop() + runs[0]                  # the cut lies inside: the pass wraps round its start
        for r in runs:
            if len(r) < min_points:
                rep["flute_points_dropped"] += len(r)
                continue
            r = np.asarray(r)
            out.append(Pass(p.tips[r], p.axes[r], p.centres[r], p.family, False,
                            None if p.gap is None else p.gap[r]))
        kept = np.zeros(n, bool)
        for r in runs:
            if len(r) >= min_points:
                kept[np.asarray(r)] = True
        if (~kept).any():
            seg = np.linalg.norm(np.diff(p.tips, axis=0), axis=1)
            rep["flute_dropped_length_mm"] += float(seg[~kept[1:] | ~kept[:-1]].sum())
    rep["flute_pen_max_mm"] = round(rep["flute_pen_max_mm"], 3)
    rep["flute_dropped_length_mm"] = round(rep["flute_dropped_length_mm"], 1)
    return out, rep


def refine_chords(model: "Model", cutter: Cutter, passes: Sequence["Pass"], tol: float = CHORD_TOL,
                  allowance: float = 0.0, max_depth: int = 8, min_len: float = 0.05, margin: float = 1.0,
                  lift: bool = True, stats: Optional[ChordStats] = None,
                  axis_kw: Optional[Dict[str, float]] = None) -> List["Pass"]:
    """Chord-error refinement of ball passes (the adaptive subdivision of a drop-cutter path, lithocam pathdrop.cpp,
    on the 5-axis mesh passes with the axis interpolated). Wherever the ball on the straight move between two points
    (chord_deviation) enters the part by more than `tol`, or leaves the surface by more than `tol` (lift), a point is
    inserted at the middle of the move: the tip and axis interpolated there, the ball centre moved onto the offset
    surface (nearest surface point plus r + allowance along the direction to it, then the push-out of ball_centres),
    the tip r below it along the interpolated axis. The halves are checked again, up to max_depth times, down to
    moves of min_len. An inserted point keeps the interpolated axis when the body is clear there, else takes the
    axis of either end of the move, else the nearest clear axis of choose_axes (axis_kw: its up_bias, max_angle_deg,
    tilt_max_deg); with none, a gouging move splits the pass (it is never posted) and a lifted move is kept (stone
    is left, reported). Returns the new passes; `stats` collects the numbers."""
    st = stats if stats is not None else ChordStats()
    off = cutter.centre_offset()
    if off <= 0 or tol <= 0 or not passes:
        return list(passes)
    re_ = cutter.r + float(allowance)
    q = model.query
    t_from = off + max(cutter.r, 1.5 * model.field.cell)
    # every pass in one set of arrays (pid: the pass of each point; a closed pass repeats its first point at the end)
    Ts, As, Cs, Gs, Ps = [], [], [], [], []
    for j, p in enumerate(passes):
        T, A, C = np.asarray(p.tips, float), np.asarray(p.axes, float), np.asarray(p.centres, float)
        G = np.zeros(len(T)) if p.gap is None else np.asarray(p.gap, float)
        st.points_before += len(T)
        if p.closed and len(T) > 2:
            T, A, C, G = np.vstack([T, T[:1]]), np.vstack([A, A[:1]]), np.vstack([C, C[:1]]), np.r_[G, G[:1]]
        Ts.append(T)
        As.append(A)
        Cs.append(C)
        Gs.append(G)
        Ps.append(np.full(len(T), j))
    T, A, C, G, pid = np.vstack(Ts), np.vstack(As), np.vstack(Cs), np.concatenate(Gs), np.concatenate(Ps)
    valid = pid[1:] == pid[:-1]                        # per move: inside one pass
    brk = np.zeros(len(T) - 1, bool)                   # per move: not posted (the pass splits there)
    check = valid.copy()
    why = st.split_reasons
    for depth in range(max_depth + 1):
        idx = np.nonzero(check)[0]
        if not len(idx):
            break
        pen, lf = chord_moves(q, T[idx], A[idx], T[idx + 1], A[idx + 1], off, re_, tol=tol)
        if depth == 0:
            st.pen_before_mm = max(st.pen_before_mm, float(pen.max()) if len(pen) else 0.0)
            st.over_before += int(((pen > tol) | (lf > tol)).sum())
        # between two checked points h apart a ball can enter a point of the part h^2 / (8 r) deeper than it reads
        # at either (chord_counts: at most tol / 4): a move counts as gouging that much earlier, so a finer check
        # of the refined passes finds none over the tolerance
        Lm = np.maximum(np.linalg.norm(T[idx + 1] - T[idx], axis=1), np.linalg.norm(C[idx + 1] - C[idx], axis=1))
        hh = Lm / (chord_counts(Lm, re_, tol) + 1.0)
        gouge = pen > tol - np.minimum(hh * hh / (8.0 * re_), 0.5 * tol)
        bad = gouge | ((lf > tol) if lift else np.zeros(len(idx), bool))
        L = np.linalg.norm(C[idx + 1] - C[idx], axis=1)
        check[:] = False
        stop = bad & (L <= min_len) if depth < max_depth else bad
        if stop.any():
            brk[idx[stop & gouge]] = True
            why["depth" if depth == max_depth else "short"] += int((stop & gouge).sum())
            st.lift_left += int((stop & ~gouge).sum())
        bad &= ~stop
        if not bad.any():
            break
        k = idx[bad]
        g = gouge[bad]
        tm, am = 0.5 * (T[k] + T[k + 1]), _blend_axes(A[k], A[k + 1], 0.5)
        cm = tm + off * am
        d, Qs, _, _ = q.closest(cm, re_ + 1.5)            # a lift over `reach` (1 mm) is not followed down
        fin = np.isfinite(d)
        u = np.where((d > 1e-9)[:, None], (cm - Qs) / np.maximum(d, 1e-12)[:, None], am)
        Cn = cm.copy()
        if fin.any():
            Cn[fin], _ = ball_centres(q, Qs[fin], u[fin], re_)
        # a centre that went elsewhere (a far surface, a thin feature) is not the surface under this move
        far = ~fin | (np.linalg.norm(Cn - cm, axis=1) > 0.5 * L[bad] + 4 * tol + 0.5)
        dn, *_ = q.closest(Cn, re_ * 1.05)
        stuck = ~far & np.isfinite(dn) & (dn < re_ - 0.02)          # the push-out did not free it
        near = ~far & ~stuck
        An = am.copy()
        clear = near & body_clear(model.field, Cn - off * An, An, cutter, t_from, margin)
        for nb in (A[k], A[k + 1]):                    # else the axis of either end of the move
            redo = near & ~clear
            if not redo.any():
                break
            ri = np.nonzero(redo)[0]
            okn = body_clear(model.field, Cn[ri] - off * nb[ri], nb[ri], cutter, t_from, margin)
            An[ri[okn]] = nb[ri[okn]]
            clear[ri[okn]] = True
        redo = near & ~clear
        if redo.any():                                 # else the nearest clear axis of the cone search
            a2, ok2 = choose_axes(model, Cn[redo], u[redo], cutter, margin=margin, **(axis_kw or {}))
            ri = np.nonzero(redo)[0]
            An[ri[ok2]] = a2[ok2]
            clear[ri[ok2]] = True
        # not insertable: a gouging move is split, a lifted one kept
        no = ~clear
        brk[k[no & g]] = True
        why["far"] += int((far & g).sum())
        why["not_freed"] += int((stuck & g).sum())
        why["no_axis"] += int((no & near & g).sum())
        st.lift_left += int((no & ~g).sum())
        ins = k[clear]
        if not len(ins):
            break
        pos = ins + 1
        T = np.insert(T, pos, Cn[clear] - off * An[clear], axis=0)
        A = np.insert(A, pos, An[clear], axis=0)
        C = np.insert(C, pos, Cn[clear], axis=0)
        G = np.insert(G, pos, 0.0)
        pid = np.insert(pid, pos, pid[ins])
        brk = np.insert(brk, pos, False)               # the inserted point splits move j in two
        valid = np.insert(valid, pos, True)
        check = np.zeros(len(T) - 1, bool)
        new_left = ins + np.arange(len(ins))           # the left half after the insertions; both halves again
        check[new_left] = True
        check[new_left + 1] = True
        st.points_added += len(ins)
    st.gouge_splits = int(sum(why.values()))
    # the passes the splits leave
    out: List[Pass] = []
    starts = np.r_[0, np.nonzero(~valid)[0] + 1]
    ends = np.r_[starts[1:], len(T)]
    for a0, b0 in zip(starts, ends):
        p = passes[int(pid[a0])]
        closed = bool(p.closed and len(p.tips) > 2)
        bk = brk[a0:b0 - 1]
        if closed and not bk.any():
            out.append(Pass(T[a0:b0 - 1], A[a0:b0 - 1], C[a0:b0 - 1], p.family, True, G[a0:b0 - 1]))
            continue
        cuts = np.nonzero(bk)[0]
        runs = []
        s0 = 0
        for c in cuts:
            runs.append(np.arange(s0, c + 1))
            s0 = c + 1
        runs.append(np.arange(s0, b0 - a0))
        if closed and len(runs) > 1:                   # the last run goes on through the closing move into the first
            runs = runs[1:-1] + [np.r_[runs[-1][:-1], runs[0]]]
        for sel in runs:
            if len(sel) < 2:
                st.dropped_points += len(sel)
                continue
            sel = sel + a0
            out.append(Pass(T[sel], A[sel], C[sel], p.family, False, G[sel]))
    if out:
        T0, A0, T1, A1 = [], [], [], []
        for p in out:
            if len(p.tips) > 1:
                Tp, Ap = (np.vstack([p.tips, p.tips[:1]]), np.vstack([p.axes, p.axes[:1]])) if p.closed else \
                    (p.tips, p.axes)
                T0.append(Tp[:-1])
                A0.append(Ap[:-1])
                T1.append(Tp[1:])
                A1.append(Ap[1:])
        if T0:
            a, b = chord_moves(q, np.vstack(T0), np.vstack(A0), np.vstack(T1), np.vstack(A1), off, re_, tol=tol)
            st.pen_after_mm = max(st.pen_after_mm, float(a.max()))
            st.lift_after_mm = max(st.lift_after_mm, float(b.max()))
            st.over_after += int(((a > tol) | (b > tol)).sum())
    return out


# ---------------------------------------------------------------- links between passes and table angles
def _segment_clear(model: Model, cutter: Cutter, p0, a0, p1, a1, margin: float, step: float = 5.0) -> bool:
    """The tool body clears the part and the table along the straight move p0 -> p1 (axis interpolated)."""
    L = float(np.linalg.norm(np.asarray(p1) - np.asarray(p0)))
    n = max(int(math.ceil(L / step)), 1)
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    P = np.asarray(p0)[None, :] * (1 - t) + np.asarray(p1)[None, :] * t
    A = np.asarray(a0)[None, :] * (1 - t) + np.asarray(a1)[None, :] * t
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    return bool(body_clear(model.field, P, A, cutter, 0.0, margin).all())


def _exit_point(p, a, R_safe: float, z_safe: float, limit: float = 2000.0):
    """First point along the axis from p that lies on or outside the safe capped cylinder (radius R_safe about the
    table axis, top z_safe); None when the axis never leaves it (it points down and inwards)."""
    ts = []
    if a[2] > 1e-9:
        ts.append((z_safe - p[2]) / a[2])
    A = a[0] ** 2 + a[1] ** 2
    if A > 1e-12:
        B = 2 * (p[0] * a[0] + p[1] * a[1])
        Cc = p[0] ** 2 + p[1] ** 2 - R_safe ** 2
        disc = B * B - 4 * A * Cc
        if disc >= 0:
            t = (-B + math.sqrt(disc)) / (2 * A)
            ts.append(t)
    ts = [t for t in ts if t >= 0]
    if p[2] >= z_safe or math.hypot(p[0], p[1]) >= R_safe:
        return np.asarray(p, float)
    if not ts:
        return None
    t = min(min(ts), limit)
    q = np.asarray(p, float) + t * np.asarray(a, float)
    return q if q[2] > 0 else None


def _around(q0, q1, R_safe: float, z_safe: float, step_deg: float = 10.0) -> List[np.ndarray]:
    """Points from q0 to q1 over the safe capped cylinder: along the side at radius R_safe (z interpolated), or up to
    the top and across it when either end is on the top."""
    def polar(q):
        return math.atan2(q[1], q[0]), math.hypot(q[0], q[1])
    on_top0, on_top1 = q0[2] >= z_safe - 1e-6, q1[2] >= z_safe - 1e-6
    out: List[np.ndarray] = []
    if on_top0 or on_top1:
        a0, r0 = polar(q0)
        a1, r1 = polar(q1)
        up0 = np.array([q0[0], q0[1], z_safe])
        up1 = np.array([q1[0], q1[1], z_safe])
        out += [up0, up1, q1]
        return out
    a0, _ = polar(q0)
    a1, _ = polar(q1)
    da = math.remainder(a1 - a0, 2 * math.pi)
    n = max(int(math.ceil(abs(math.degrees(da)) / step_deg)), 1)
    for k in range(1, n + 1):
        f = k / n
        a = a0 + da * f
        out.append(np.array([R_safe * math.cos(a), R_safe * math.sin(a), q0[2] + (q1[2] - q0[2]) * f]))
    out[-1] = np.asarray(q1, float)
    return out


def _r_safe(model: Model, cutter: Cutter, pts, axes, clearance: float) -> float:
    """Radius about the table axis beyond which the tool can circle the part: the part's largest radius over the
    heights the tool body spans (the tip region by the holder radius, and the body along the axis), plus the
    clearance and the holder radius."""
    hold = max([r for r, _ in cutter.holder] + [cutter.radius])
    L = max((b for _, _, b in cutter.stack()), default=cutter.stickout)
    zs = []
    for p, a in zip(pts, axes):
        z, az = float(np.asarray(p)[2]), float(np.asarray(a)[2])
        zs += [z - hold + min(0.0, az) * L, z + hold + max(0.0, az) * L]
    return model.r_max_between(min(zs), max(zs)) + clearance + hold


def _lifted(model: Model, cutter: Cutter, p0, a0, p1, a1, clearance: float, margin: float):
    """A short link: up each axis by 1, 2 or 4 clearances, straight across, down; the first that is clear, or None."""
    a0, a1 = np.asarray(a0, float), np.asarray(a1, float)
    for f in (1.0, 2.0, 4.0):
        u0, u1 = p0 + _away(a0) * clearance * f, p1 + _away(a1) * clearance * f
        if _segment_clear(model, cutter, p0, a0, u0, a0, margin) and \
                _segment_clear(model, cutter, u0, a0, u1, a1, margin) and \
                _segment_clear(model, cutter, u1, a1, p1, a1, margin):
            return [(u0, a0), (u1, a1), (np.asarray(p1, float), a1)]
    return None


def link(model: Model, cutter: Cutter, p0, a0, p1, a1, clearance: float, margin: float = 1.0):
    """Rapid moves from the retract point after a pass (p0, axis a0) to the approach point of the next (p1, a1),
    clear of the part where the field says so: a straight move when it is clear; else out along each axis to a safe
    capped cylinder about the table axis (the part's largest radius + clearance + the holder) and round it; else
    sideways outwards first. Returns (points with axes, clear)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    if _segment_clear(model, cutter, p0, a0, p1, a1, margin):
        return [(p1, a1)], True
    lifted = _lifted(model, cutter, p0, a0, p1, a1, clearance, margin)
    if lifted is not None:
        return lifted, True
    R_safe = _r_safe(model, cutter, (p0, p1), (a0, a1), clearance)
    z_safe = model.z_top + clearance + cutter.r
    q0, q1 = _exit_point(p0, _away(a0), R_safe, z_safe), _exit_point(p1, _away(a1), R_safe, z_safe)
    if q0 is None or q1 is None:
        # down and inwards: out horizontally from the table axis first
        def radial(p):
            h = math.hypot(p[0], p[1])
            u = np.array([p[0], p[1], 0.0]) / max(h, 1e-9)
            return np.array([u[0] * R_safe, u[1] * R_safe, max(p[2], 1.0)])
        q0 = radial(p0) if q0 is None else q0
        q1 = radial(p1) if q1 is None else q1
    pts = [q0] + _around(q0, q1, R_safe, z_safe) + [p1]
    out, prev, pa, clear = [], p0, np.asarray(a0, float), True
    for k, q in enumerate(pts):
        f = (k + 1) / len(pts)
        a = np.asarray(a0, float) * (1 - f) + np.asarray(a1, float) * f
        a /= np.linalg.norm(a)
        clear &= _segment_clear(model, cutter, prev, pa, q, a, margin)
        out.append((q, a))
        prev, pa = q, a
    return out, clear


def table_track(passes: Sequence[Pass], facing_deg: float, rate_deg_mm: float = 1.0,
                limits: Tuple[float, float] = (-360.0, 360.0), hold_below: float = 0.35, window: int = 9,
                start: float = 0.0) -> List[np.ndarray]:
    """Table angle (deg) per point of each pass for a table driven as a coordinated axis: the angle that turns the
    tool axis towards the robot (table_for_axis), held where the axis is within acos(hold_below) of vertical (the arm
    reaches the top from any side), unwrapped along the pass, smoothed (moving average of `window`), rate limited to
    rate_deg_mm per mm of travel, and shifted by whole turns to stay inside `limits` (a pass whose span does not fit
    is clamped; the clamp is visible as the arm working off its facing side)."""
    out = []
    cur = float(start)
    for p in passes:
        A = p.axes
        hxy = np.hypot(A[:, 0], A[:, 1])
        raw = np.array([math.remainder(facing_deg - math.degrees(math.atan2(a[1], a[0])), 360.0) for a in A])
        e = np.empty(len(A))
        prev = cur
        for k in range(len(A)):
            if hxy[k] < hold_below:
                e[k] = prev
            else:
                e[k] = prev + math.remainder(raw[k] - prev, 360.0)
            prev = e[k]
        if window > 1 and len(e) > 2:
            kk = min(int(window), len(e))
            pad = np.pad(e, (kk // 2, kk - 1 - kk // 2), mode="edge")
            e = np.convolve(pad, np.ones(kk) / kk, mode="valid")
        ds = np.r_[0.0, np.linalg.norm(np.diff(p.centres, axis=0), axis=1)]
        for fwd in (True, False):
            rng = range(1, len(e)) if fwd else range(len(e) - 2, -1, -1)
            for k in rng:
                j = k - 1 if fwd else k + 1
                lim = rate_deg_mm * max(ds[k] if fwd else ds[j], 1e-6)
                e[k] = e[j] + max(-lim, min(lim, e[k] - e[j]))
        # whole turns: nearest to the present angle that fits the limits
        best = None
        for turns in range(-3, 4):
            f = e + 360.0 * turns
            fits = f.min() >= limits[0] - 1e-9 and f.max() <= limits[1] + 1e-9
            key = (not fits, abs(f[0] - cur))
            if best is None or key < best[0]:
                best = (key, f)
        e = np.clip(best[1], limits[0], limits[1])
        out.append(e)
        cur = float(e[-1])
    return out


def sector_of(angles_deg, sector_deg: float) -> np.ndarray:
    """Table index (the sector centre, deg in [0, 360)) of each angle: sectors of sector_deg centred on multiples of
    it."""
    s = float(sector_deg)
    return (np.round(np.asarray(angles_deg, float) / s) * s) % 360.0


def _away(a) -> np.ndarray:
    """Direction to back away from the stone along: the tool axis, or for an axis pointing down its horizontal part
    (so a retract never heads for the table)."""
    a = np.asarray(a, float)
    if a[2] >= 0:
        return a
    h = np.array([a[0], a[1], 0.0])
    ln = float(np.linalg.norm(h))
    return h / ln if ln > 0.3 else np.array([0.0, 0.0, 1.0])


def passes_to_moves(model: Model, cutter: Cutter, passes: Sequence[Pass], clearance: float = 15.0,
                    e1: Optional[Sequence[np.ndarray]] = None, margin: float = 1.0, entry: float = 2.0,
                    floor_z: float = 1.0):
    """Moves of the passes in order: rapid to clearance along the first axis, rapid to `entry` above the start,
    plunge, feed, retract along the last axis; links by `link`. `e1`: table angle per point of each pass (deg); the
    moves then carry {"e1": angle}, links interpolate it. Returns (moves, links blocked)."""
    moves: List[Move] = []
    blocked = 0
    last = None

    def mv(kind, p, a, e=None):
        p = np.asarray(p, float)
        if kind == "rapid" and p[2] < floor_z:          # a link never goes below the table top
            p = np.array([p[0], p[1], floor_z])
        moves.append((kind, p, np.asarray(a, float)) + (({"e1": float(e)},) if e is not None else ()))

    for k, p in enumerate(passes):
        es = None if e1 is None else np.asarray(e1[k], float)
        a0, t0 = p.axes[0], p.tips[0]
        app = t0 + _away(a0) * clearance
        if last is not None:
            lp, la, le = last
            if es is not None and (abs(es[0] - le) > 60.0 or (
                    not _segment_clear(model, cutter, lp, la, app, a0, margin) and
                    _lifted(model, cutter, lp, la, app, a0, clearance, margin) is None)):
                # with the table turning, a blocked link holds the tool on the robot's side while the table turns
                pts, clear = link_turning(model, cutter, lp, la, le, app, a0, float(es[0]), clearance, margin)
                blocked += 0 if clear else 1
                for q, a, e in pts:
                    mv("rapid", q, a, e)
            else:
                pts, clear = link(model, cutter, lp, la, app, a0, clearance, margin)
                blocked += 0 if clear else 1
                for j, (q, a) in enumerate(pts):
                    f = (j + 1) / len(pts)
                    mv("rapid", q, a, None if es is None else le + (es[0] - le) * f)
        else:
            mv("rapid", app, a0, None if es is None else es[0])
        mv("rapid", t0 + _away(a0) * entry, a0, None if es is None else es[0])
        mv("plunge", t0, a0, None if es is None else es[0])
        for j in range(1, len(p.tips)):
            mv("feed", p.tips[j], p.axes[j], None if es is None else es[j])
        if p.closed:
            mv("feed", p.tips[0], p.axes[0], None if es is None else es[-1])
        ret = p.tips[-1 if not p.closed else 0] + _away(p.axes[-1 if not p.closed else 0]) * clearance
        mv("rapid", ret, p.axes[-1 if not p.closed else 0], None if es is None else es[-1])
        last = (ret, p.axes[-1 if not p.closed else 0], None if es is None else float(es[-1]))
    return moves, blocked


def order_passes(passes: Sequence[Pass], alternate: bool = True) -> List[Pass]:
    """Passes nearest-next from the first; closed contours alternate their direction so a table that follows them
    swings back and forth instead of winding up."""
    todo = list(passes)
    if not todo:
        return []
    out = [todo.pop(0)]
    flip = False
    while todo:
        end = out[-1].tips[-1]
        k = int(np.argmin([min(np.linalg.norm(p.tips[0] - end), np.linalg.norm(p.tips[-1] - end)) for p in todo]))
        p = todo.pop(k)
        if p.closed and alternate:
            flip = not flip
            if flip:
                p = Pass(p.tips[::-1], p.axes[::-1], p.centres[::-1], p.family, True,
                         None if p.gap is None else p.gap[::-1])
        elif not p.closed and np.linalg.norm(p.tips[-1] - end) < np.linalg.norm(p.tips[0] - end):
            p = Pass(p.tips[::-1], p.axes[::-1], p.centres[::-1], p.family, False,
                     None if p.gap is None else p.gap[::-1])
        out.append(p)
    return out


def split_by_sector(passes: Sequence[Pass], angles: Sequence[np.ndarray], sector_deg: float,
                    hysteresis_deg: float = 5.0) -> Dict[float, List[Pass]]:
    """Indexed table: each point goes to the table index nearest its facing angle (sticking with the present index
    while within half a sector plus the hysteresis); passes are cut where the index changes."""
    out: Dict[float, List[Pass]] = {}
    for p, e in zip(passes, angles):
        e = np.asarray(e, float)
        sec = np.empty(len(e))
        cur = float(sector_of([e[0]], sector_deg)[0])
        for k, v in enumerate(e):
            if abs(math.remainder(v - cur, 360.0)) > sector_deg / 2 + hysteresis_deg:
                cur = float(sector_of([v], sector_deg)[0])
            sec[k] = cur
        brk = np.r_[0, np.nonzero(np.diff(sec) != 0)[0] + 1, len(e)]
        whole = len(brk) == 2
        for a, b in zip(brk[:-1], brk[1:]):
            if b - a < 2:
                continue
            q = Pass(p.tips[a:b], p.axes[a:b], p.centres[a:b], p.family, p.closed and whole,
                     None if p.gap is None else p.gap[a:b])
            out.setdefault(float(sec[a]), []).append(q)
    return out


def link_turning(model: Model, cutter: Cutter, p0, a0, e0: float, p1, a1, e1: float, clearance: float,
                 margin: float = 1.0, step_deg: float = 10.0):
    """A link during which a coordinated table turns from e0 to e1 (deg): out along the axis to the safe cylinder,
    then the point is turned against the table (in the part frame) so the tool holds still in the cell while the
    table turns, then in to the next approach point. Returns ([(point, axis, e1)], clear)."""
    R_safe = _r_safe(model, cutter, (p0, p1), (a0, a1), clearance)
    z_safe = model.z_top + clearance + cutter.r
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)

    def out_of(p, a):
        q = _exit_point(p, _away(a), R_safe, z_safe)
        if q is None:
            h = math.hypot(p[0], p[1])
            u = np.array([p[0], p[1], 0.0]) / max(h, 1e-9)
            q = np.array([u[0] * R_safe, u[1] * R_safe, max(p[2], 1.0)])
        return q
    q0, q1 = out_of(p0, a0), out_of(p1, a1)
    d = float(e1 - e0)
    n = max(int(math.ceil(abs(d) / step_deg)), 1)
    pts = [(q0, np.asarray(a0, float), e0)]
    for k in range(1, n + 1):
        f = k / n
        q = rot_z(-d * f) @ q0
        q[2] = q0[2] + (q1[2] - q0[2]) * f
        a = np.asarray(a0, float) * (1 - f) + np.asarray(a1, float) * f
        pts.append((q, a / np.linalg.norm(a), e0 + d * f))
    pts += [(q1, np.asarray(a1, float), e1), (p1, np.asarray(a1, float), e1)]
    clear = True
    prev, pa = p0, np.asarray(a0, float)
    for q, a, _ in pts:
        if math.hypot(q[0], q[1]) < R_safe - 1e-6 and q[2] < z_safe - 1e-6:
            clear &= _segment_clear(model, cutter, prev, pa, q, a, margin)
        prev, pa = q, a
    return pts, clear


# ---------------------------------------------------------------- 5./6. curvature, concave radius, ridge and valley lines
def mesh_edges(F) -> np.ndarray:
    """Unique undirected edges (smaller vertex id first), sorted lexicographically: np.unique(axis=0) of the sorted
    face edges. Computed on a 1-D int64 key a * m + b (m = the largest id + 1, so the key order is the row order)
    with a sort-based unique; the same array as `_mesh_edges_rows` (the reference) in the same dtype."""
    F = np.asarray(F)
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    if not len(E) or E.dtype.kind not in "iu" or int(E.min()) < 0:
        return np.unique(E, axis=0)
    m = int(E.max()) + 1
    if m > 3_037_000_499:                     # m * m would overflow int64
        return np.unique(E, axis=0)
    k = _fastnp.unique(E[:, 0].astype(np.int64) * m + E[:, 1].astype(np.int64))
    return np.stack([k // m, k % m], 1).astype(E.dtype, copy=False)


def _mesh_edges_rows(F) -> np.ndarray:
    """The reference of `mesh_edges` (the code before 2026-11-21 speed4)."""
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    return np.unique(E, axis=0)


def curvature(V, F, VN=None, E=None):
    """Principal curvatures per vertex (k_max >= k_min, 1/mm, positive convex with outward normals) and their unit
    directions, from a least-squares shape operator fitted to the normal changes along the 1-ring edges. E: the
    mesh_edges(F) table when the caller has it (the same values; saves recomputing it)."""
    V = np.asarray(V, float)
    VN = vertex_normals(V, F) if VN is None else VN
    E = mesh_edges(F) if E is None else E
    E = np.vstack([E, E[:, ::-1]])
    i, j = E[:, 0], E[:, 1]
    t1 = _perp(VN)
    t2 = np.cross(VN, t1)
    e = V[j] - V[i]
    dn = VN[j] - VN[i]
    ex, ey = np.einsum("ij,ij->i", e, t1[i]), np.einsum("ij,ij->i", e, t2[i])
    nx, ny = np.einsum("ij,ij->i", dn, t1[i]), np.einsum("ij,ij->i", dn, t2[i])
    # rows r1 = (ex, ey, 0) and r2 = (0, ex, ey) of the fit: ATA += r1 r1^T + r2 r2^T, ATb += r1 nx + r2 ny per edge,
    # summed per vertex. Each entry is the same product and sum as the outer-product form (a*b == b*a in IEEE, so
    # the symmetric entries are equal), accumulated in edge order (np.bincount), without the (m, 3, 3) temporaries.
    z0 = np.zeros_like(ex)
    r1, r2 = (ex, ey, z0), (z0, ex, ey)
    n = len(V)
    ATA = np.empty((n, 3, 3))
    for a_ in range(3):
        for b_ in range(a_, 3):
            ATA[:, a_, b_] = np.bincount(i, weights=r1[a_] * r1[b_] + r2[a_] * r2[b_], minlength=n)
            ATA[:, b_, a_] = ATA[:, a_, b_]
    ATb = np.empty((n, 3))
    for a_ in range(3):
        ATb[:, a_] = np.bincount(i, weights=r1[a_] * nx + r2[a_] * ny, minlength=n)
    scale = np.trace(ATA, axis1=1, axis2=2)[:, None, None]
    sol = np.linalg.solve(ATA + 1e-9 * np.maximum(scale, 1e-12) * np.eye(3)[None], ATb[:, :, None])[:, :, 0]
    a, b, c = sol[:, 0], sol[:, 1], sol[:, 2]
    tr, det = a + c, a * c - b * b
    disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0.0))
    kmax, kmin = tr / 2 + disc, tr / 2 - disc
    # eigenvector of kmax in (t1, t2)
    vx = np.where(np.abs(b) > 1e-12, kmax - c, np.where(a >= c, 1.0, 0.0))
    vy = np.where(np.abs(b) > 1e-12, b, np.where(a >= c, 0.0, 1.0))
    ln = np.maximum(np.hypot(vx, vy), 1e-30)
    dmax = (vx / ln)[:, None] * t1 + (vy / ln)[:, None] * t2
    dmin = np.cross(VN, dmax)
    return kmax, kmin, dmax, dmin


def concave_radius(V, F, VN=None) -> np.ndarray:
    """Smallest concave radius of curvature at each vertex, mm (inf where the surface is not concave): from the
    normal change along each edge, k_e = (n_j - n_i).(p_j - p_i) / |p_j - p_i|^2, negative where the surface is
    concave; the radius is -1 / k_e. A ball of a larger radius cannot touch the bottom there."""
    V = np.asarray(V, float)
    VN = vertex_normals(V, F) if VN is None else VN
    E = mesh_edges(F)
    d = V[E[:, 1]] - V[E[:, 0]]
    k = np.einsum("ij,ij->i", VN[E[:, 1]] - VN[E[:, 0]], d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-30)
    rad = np.where(k < 0, -1.0 / np.minimum(k, -1e-30), np.inf)
    out = np.full(len(V), np.inf)
    np.minimum.at(out, E[:, 0], rad)
    np.minimum.at(out, E[:, 1], rad)
    return out


@dataclass
class FeatureLine:
    kind: str                 # "valley" or "ridge"
    vertices: np.ndarray      # vertex ids along the line
    points: np.ndarray        # (n, 3)
    normals: np.ndarray       # (n, 3)
    strength: np.ndarray      # |principal curvature| across the line, 1/mm

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum()) if len(self.points) > 1 else 0.0


def feature_lines(V, F, VN=None, min_curvature: float = 0.2, min_length: float = 5.0, region=None,
                  angle_deg: float = 50.0, smooth: int = 2, E=None) -> List[FeatureLine]:
    """Ridge and valley lines (after the curvature-extrema definition of ridges and valleys on meshes,
    docs/STATUE_MILLING.md), found by non-maximum suppression: a valley vertex has k_min below -min_curvature and no
    neighbour across the line (along its k_min direction, within 45 degrees) with a more negative k_min; a ridge
    vertex likewise with k_max above min_curvature. Marked vertices are chained along mesh edges that run within
    `angle_deg` of the line direction; chains shorter than min_length (mm) are dropped. `region`: (lo, hi) box mm, or
    a bool mask per vertex. E: the mesh_edges(F) table when the caller has it (the same values; it is computed once
    here otherwise and shared with curvature)."""
    V = np.asarray(V, float)
    VN = vertex_normals(V, F) if VN is None else VN
    E = mesh_edges(F) if E is None else np.asarray(E)
    kmax, kmin, dmax, dmin = curvature(V, F, VN, E=E)
    E2 = np.vstack([E, E[:, ::-1]])
    i, j = E2[:, 0], E2[:, 1]
    d = V[j] - V[i]
    dl = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-30)
    if region is None:
        inreg = np.ones(len(V), bool)
    elif isinstance(region, np.ndarray) and region.dtype == bool:
        inreg = region
    else:
        lo, hi = (np.asarray(x, float) for x in region)
        inreg = np.all((V >= lo) & (V <= hi), axis=1)
    out: List[FeatureLine] = []
    for kind in ("valley", "ridge"):
        k_across = -kmin if kind == "valley" else kmax
        across = dmin if kind == "valley" else dmax
        along = dmax if kind == "valley" else dmin
        cand = inreg & (k_across > min_curvature)
        cross_nb = np.abs(np.einsum("ij,ij->i", dl, across[i])) >= math.cos(math.radians(45.0))
        beat = cross_nb & (k_across[j] > k_across[i] + 1e-12)
        lose = np.zeros(len(V), bool)
        lose[i[beat]] = True
        mark = cand & ~lose
        keep = mark[i] & mark[j] & (np.abs(np.einsum("ij,ij->i", dl, along[i])) >= math.cos(math.radians(angle_deg)))
        a, b = i[keep], j[keep]
        sel = a < b
        a, b = a[sel], b[sel]
        nb: Dict[int, List[int]] = {}
        for u, v in zip(a.tolist(), b.tolist()):
            nb.setdefault(u, []).append(v)
            nb.setdefault(v, []).append(u)
        seen = set()
        ends = [v for v, l in nb.items() if len(l) != 2] + list(nb)
        for s in ends:
            if s in seen:
                continue
            chain = [s]
            seen.add(s)
            cur = s
            while True:
                nxt = [w for w in nb.get(cur, []) if w not in seen]
                if not nxt or (len(nb.get(cur, [])) > 2 and cur != s):
                    break
                if len(nxt) > 1:          # pick the straightest continuation
                    if len(chain) > 1:
                        dprev = V[cur] - V[chain[-2]]
                        nxt.sort(key=lambda w: -float(np.dot(V[w] - V[cur], dprev)))
                cur = nxt[0]
                chain.append(cur)
                seen.add(cur)
            if len(chain) < 2:
                continue
            P = V[chain].copy()
            for _ in range(int(smooth)):
                if len(P) > 2:
                    P[1:-1] = 0.5 * P[1:-1] + 0.25 * (P[:-2] + P[2:])
            fl = FeatureLine(kind, np.asarray(chain), P, VN[chain], k_across[chain])
            if fl.length >= min_length:
                out.append(fl)
    return out


def cone_lift(query: MeshQuery, tips, axes, cutter: Cutter, tol: float = 0.02, max_lift: float = 0.0,
              iters: int = 14, field: Optional[Field] = None):
    """Lift (mm, along the axis) a V tool or tapered ball needs so its flank does not cut the mesh: the smallest
    lift at which every sample of the flank surface (rings up the cone) has a signed distance >= -tol (bisection).
    The tip itself may touch. Returns the lift per pose."""
    tips, axes = np.atleast_2d(tips), np.atleast_2d(axes)
    L = cutter.flute
    max_lift = max_lift if max_lift > 0 else L
    hs = np.linspace(0.0, L, 12)[1:]
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)

    rs = np.array([min(cutter.r + h * math.tan(cutter.half_angle) if cutter.kind == "cone" else
                       cutter.r + max(h - cutter.r, 0.0) * math.tan(cutter.half_angle), cutter.radius) for h in hs])
    e1 = _perp(axes)
    e2 = np.cross(axes, e1)
    cr = (rs[:, None] * np.cos(ang)[None, :]).ravel()          # (m,) ring samples, m = len(hs) * len(ang)
    sr = (rs[:, None] * np.sin(ang)[None, :]).ravel()
    hh = np.repeat(hs, len(ang))
    loc = e1[:, None, :] * cr[None, :, None] + e2[:, None, :] * sr[None, :, None] + axes[:, None, :] * hh[None, :, None]

    def bad(lift):
        P = (tips[:, None, :] + axes[:, None, :] * np.asarray(lift)[:, None, None] + loc).reshape(-1, 3)
        d, _ = query.signed(P, query.h)
        b = np.isfinite(d) & (d < -tol)
        if field is not None:                             # deeper inside than the exact search reaches
            b |= ~np.isfinite(d) & (field.dist(P) < 0)
        return b.reshape(len(tips), -1).any(axis=1)
    lo = np.zeros(len(tips))
    hi = np.full(len(tips), max_lift)
    b0 = bad(lo)
    res = np.where(b0, hi, 0.0)
    if b0.any():
        idx = np.nonzero(b0)[0]
        lo_i, hi_i = lo[idx], hi[idx]
        for _ in range(iters):
            mid = 0.5 * (lo_i + hi_i)
            full = np.zeros(len(tips))
            full[idx] = mid
            bm = bad(full)[idx]
            lo_i = np.where(bm, mid, lo_i)
            hi_i = np.where(bm, hi_i, mid)
        res[idx] = hi_i
    return res


def valley_opening(query: MeshQuery, P, N, across, w: float = 1.5) -> np.ndarray:
    """Opening angle (deg) of a valley at points P: the angle between the two flank planes, from the mesh normals
    found `w` mm to either side across the line (180 = flat)."""
    P, N, across = np.atleast_2d(P), np.atleast_2d(N), np.atleast_2d(across)
    out = []
    ns = []
    for sgn in (1.0, -1.0):
        Q = P + sgn * w * across + 0.5 * w * N
        d, Qc, fid, W = query.closest(Q, 3 * w)
        A = query.V[query.F[np.maximum(fid, 0)]]
        fn = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])           # the flank face itself, not a blend
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
        nn = np.where((fid >= 0)[:, None], fn, N)
        ns.append(nn)
    c = np.clip(np.einsum("ij,ij->i", ns[0], ns[1]), -1, 1)
    return 180.0 - np.degrees(np.arccos(c))


@dataclass
class TraceResult:
    passes: List[Pass]
    lines: int = 0
    ridges_found: int = 0
    length_mm: float = 0.0
    lift_mean_mm: float = 0.0
    lift_max_mm: float = 0.0
    depth_below_ball_mm: float = 0.0     # mean depth the V tool reaches below the fillet the finishing ball left
    opening_median_deg: float = 0.0
    dropped: int = 0

    def report(self) -> Dict[str, object]:
        return {"lines": self.lines, "ridges_found_not_cut": self.ridges_found, "length_m": round(self.length_mm / 1000, 3),
                "lift_mean_mm": round(self.lift_mean_mm, 3), "lift_max_mm": round(self.lift_max_mm, 3),
                "depth_below_ball_finish_mm": round(self.depth_below_ball_mm, 3),
                "valley_opening_median_deg": round(self.opening_median_deg, 1), "dropped_points": self.dropped}


def trace_passes(model: Model, cutter: Cutter, lines: Sequence[FeatureLine], step: float = 1.0,
                 previous_ball_r: float = 0.0, margin: float = 1.0, smooth: int = 5,
                 tilt_max_deg: float = 110.0) -> TraceResult:
    """Feature tracing with a V tool (or a tapered ball) along valley lines: the tip on the line, the axis along the
    smoothed surface normal (the valley's bisector), moved inside the collision-free cone when the holder needs it,
    and the tool lifted along its axis until its flank clears the valley's flanks (cone_lift): where the valley is
    wider than the cone the tip reaches the valley bottom, where it is narrower the depth follows from the cone angle.
    Ridges are found and counted but not cut: a V tool along a ridge would cut a groove into it."""
    res = TraceResult([])
    lifts, depths, opens = [], [], []
    for fl in lines:
        if fl.kind != "valley":
            res.ridges_found += 1
            continue
        P, N = resample(fl.points, fl.normals, step, False)
        N = smooth_axes(N, smooth)
        tang = np.gradient(P, axis=0)
        across = np.cross(tang, N)                                    # across the line, in the tangent plane
        across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-12)
        A, ok = choose_axes(model, P, N, cutter, up_bias=0.0, max_angle_deg=40.0, tilt_max_deg=tilt_max_deg,
                            margin=margin)
        res.dropped += int((~ok).sum())
        for a, b in _runs_1d(ok):
            if b - a < 2:
                continue
            tips, axes = P[a:b + 1], smooth_axes(A[a:b + 1], 3)
            lift = cone_lift(model.query, tips, axes, cutter, field=model.field)
            tips = tips + axes * lift[:, None]
            op = valley_opening(model.query, P[a:b + 1], N[a:b + 1], across[a:b + 1])
            beta = np.radians(np.clip(op, 1.0, 179.0)) / 2
            if previous_ball_r > 0:
                fillet = previous_ball_r * (1.0 / np.sin(beta) - 1.0)
                depths.append(np.maximum(fillet - lift, 0.0))
            lifts.append(lift)
            opens.append(op)
            res.passes.append(Pass(tips, axes, tips.copy(), "trace", False))
            res.length_mm += float(np.linalg.norm(np.diff(tips, axis=0), axis=1).sum())
        res.lines += 1
    if lifts:
        L = np.concatenate(lifts)
        res.lift_mean_mm, res.lift_max_mm = float(L.mean()), float(L.max())
        res.opening_median_deg = float(np.median(np.concatenate(opens)))
    if depths:
        res.depth_below_ball_mm = float(np.concatenate(depths).mean())
    return res


def pencil_passes(model: Model, cutter: Cutter, lines: Sequence[FeatureLine], step: float = 1.0,
                  allowance: float = 0.0, margin: float = 1.0, smooth: int = 5,
                  tilt_max_deg: float = 110.0, chord_tol: float = CHORD_TOL,
                  stats: Optional[ChordStats] = None) -> List[Pass]:
    """Pencil passes on the mesh along valley lines with a ball or tapered ball: the ball pushed off the mesh until it
    touches both flanks (ball_centres), the axis in the collision-free cone about the normal. chord_tol > 0: the
    straight moves between the points are refined to it (refine_chords; `stats` collects the numbers)."""
    out = []
    for fl in lines:
        if fl.kind != "valley":
            continue
        P, N = resample(fl.points, fl.normals, step, False)
        C, _ = ball_centres(model.query, P, N, cutter.r + allowance)
        A, ok = choose_axes(model, C, N, cutter, up_bias=0.2, tilt_max_deg=tilt_max_deg, margin=margin)
        for a, b in _runs_1d(ok):
            if b - a < 2:
                continue
            S = smooth_axes(A[a:b + 1], smooth)
            good = body_clear(model.field, C[a:b + 1] - cutter.centre_offset() * S, S, cutter,
                              cutter.centre_offset() + max(cutter.r, 1.5 * model.field.cell), margin)
            S[~good] = A[a:b + 1][~good]
            out.append(Pass(C[a:b + 1] - cutter.centre_offset() * S, S, C[a:b + 1], "pencil", False))
    if chord_tol and chord_tol > 0 and out:
        out = refine_chords(model, cutter, out, float(chord_tol), allowance, margin=margin, stats=stats,
                            axis_kw={"up_bias": 0.2, "tilt_max_deg": tilt_max_deg})
    return out


def rest_faces(model: Model, previous_radius: float, smallest_radius: float = 0.0, rings: int = 1) -> np.ndarray:
    """Faces a smaller tool must still cut after a ball of previous_radius: a vertex whose concave radius is below
    the previous ball's (and, when smallest_radius > 0, not below the small tool's) marks its faces, grown by `rings`
    rings of neighbours. The concave-radius map chooses where the small tool goes."""
    rho = concave_radius(model.V, model.F, model.VN)
    mark = rho < previous_radius
    if smallest_radius > 0:
        mark &= rho >= smallest_radius * 0.999
    fm = mark[model.F].any(1)
    for _ in range(int(rings)):
        vm = np.zeros(len(model.V), bool)
        vm[model.F[fm].ravel()] = True
        fm = vm[model.F].any(1)
    return fm


def grow_faces(F, fm, rings: int) -> np.ndarray:
    """Face mask grown by `rings` rings of neighbours sharing a vertex."""
    fm = np.asarray(fm, bool).copy()
    nv = int(F.max()) + 1 if len(F) else 0
    for _ in range(int(rings)):
        vm = np.zeros(nv, bool)
        vm[F[fm].ravel()] = True
        fm = vm[F].any(1)
    return fm


# ---------------------------------------------------------------- what the ball left: the envelope of its centres
def pair_min(Q, R, rcut: float, cost=None):
    """For each query point (n, 3): the smallest cost(query indices, reference indices) -> (k,) values over the
    points of R (m, 3) within the 27 hash cells of edge rcut about it, and the index reaching it (inf and -1 where
    none). cost None = the Euclidean distance, with values above rcut set to inf (a nearest-point search)."""
    Q = np.atleast_2d(np.asarray(Q, float))
    R = np.atleast_2d(np.asarray(R, float))
    best = np.full(len(Q), np.inf)
    arg = np.full(len(Q), -1, np.int64)
    if not len(R) or not len(Q) or rcut <= 0:
        return best, arg
    h = float(rcut)
    lo = np.minimum(Q.min(0), R.min(0)) - 2 * h
    dims = np.floor((np.maximum(Q.max(0), R.max(0)) - lo) / h).astype(np.int64) + 3

    def key(I):
        return (I[:, 0] * dims[1] + I[:, 1]) * dims[2] + I[:, 2]
    kr = key(np.floor((R - lo) / h).astype(np.int64))
    order = np.argsort(kr, kind="stable")
    uk, start, cnt = np.unique(kr[order], return_index=True, return_counts=True)
    IQ = np.floor((Q - lo) / h).astype(np.int64)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                kq = key(IQ + np.array([dx, dy, dz]))
                pos = np.clip(np.searchsorted(uk, kq), 0, len(uk) - 1)
                hit = np.nonzero(uk[pos] == kq)[0]
                if not len(hit):
                    continue
                st, ct = start[pos[hit]], cnt[pos[hit]]
                for m in range(int(ct.max())):
                    sel = ct > m
                    qi, ri = hit[sel], order[st[sel] + m]
                    d = np.linalg.norm(Q[qi] - R[ri], axis=1) if cost is None else cost(qi, ri)
                    better = d < best[qi]
                    best[qi[better]] = d[better]
                    arg[qi[better]] = ri[better]
    if cost is None:
        best[best > rcut] = np.inf
    arg[~np.isfinite(best)] = -1
    return best, arg


def nearest_points(Q, R, rcut: float):
    """For each query point (n, 3): distance to the nearest point of R (m, 3) and its index, on a uniform hash grid
    of cell rcut; inf and -1 where none lies within rcut."""
    return pair_min(Q, R, rcut)


def densify_runs(P, runs_break, step: float):
    """Points P (n, 3) of polylines (a new polyline starts where runs_break is True) with extra points so no two
    consecutive points of one polyline are more than `step` apart."""
    P = np.asarray(P, float)
    if len(P) < 2:
        return P
    out = [P[:1]]
    for k in range(1, len(P)):
        L = float(np.linalg.norm(P[k] - P[k - 1]))
        if not runs_break[k] and L > step:
            n = int(math.ceil(L / step))
            t = np.arange(1, n)[:, None] / n
            out.append(P[k - 1] + (P[k] - P[k - 1]) * t)
        out.append(P[k:k + 1])
    return np.vstack(out)


def envelope_gap(FC, FN, centres, radii, rcut_extra: float = 8.0, metric: str = "distance") -> np.ndarray:
    """What the union of the balls (centres (m, 3), radii (m,)) leaves at each face centroid FC (normal FN); inf
    where no ball centre lies within r + rcut_extra. Dense centres (densify_runs) make the union of balls the swept
    volume. Two measures:

    "distance": |point - nearest centre| - r, kept only when that centre lies on the outer side of the face (else
    inf): how close the ball came. 0 or less: it reached the point. Between two passes s apart on a flat face it
    is sqrt(r^2 + (s/2)^2) - r at mid-span (the measure of outputs/2026-11-15/statue_uncovered_split, s3).

    "normal": the stone left above the point along its normal, up to the first ball the normal enters: min over
    the balls of b - sqrt(r^2 - |u|^2 + b^2), u = centre - point, b = u . n (0 inside a ball, inf where the normal
    misses every ball within reach). Between two passes s apart on a flat face it is the cusp r - sqrt(r^2 -
    (s/2)^2), the h of the scallop formula."""
    FC = np.asarray(FC, float)
    FN = np.asarray(FN, float)
    gap = np.full(len(FC), np.inf)
    centres = np.atleast_2d(np.asarray(centres, float))
    radii = np.broadcast_to(np.asarray(radii, float), (len(centres),))
    for r in np.unique(radii):
        C = centres[radii == r]
        r = float(r)
        if metric == "normal":
            def entry(qi, ri, C=C, r=r):
                u = C[ri] - FC[qi]
                b = np.einsum("ij,ij->i", u, FN[qi])
                uu = np.einsum("ij,ij->i", u, u)
                disc = r * r - uu + b * b
                t = b - np.sqrt(np.maximum(disc, 0.0))
                t = np.where(uu <= r * r, 0.0, t)                  # the point is inside this ball
                return np.where((disc >= 0) & (t >= 0), t, np.inf)
            g, _ = pair_min(FC, C, r + float(rcut_extra), entry)
            gap = np.minimum(gap, g)
            continue
        if metric != "distance":
            raise ValueError("metric is 'distance' or 'normal'")
        d, arg = nearest_points(FC, C, r + float(rcut_extra))
        ok = arg >= 0
        front = np.zeros(len(FC), bool)
        front[ok] = np.einsum("ij,ij->i", C[arg[ok]] - FC[ok], FN[ok]) > 0
        gap = np.minimum(gap, np.where(front, d - r, np.inf))
    return gap


def passes_envelope(passes: Sequence["Pass"], radius: float, step: float = 0.0):
    """Ball centres of passes densified to `step` (default a quarter of the radius, at least 0.25 mm)."""
    if not passes:
        return np.zeros((0, 3))
    step = step if step > 0 else max(0.25 * float(radius), 0.25)
    out = []
    for p in passes:
        C = np.asarray(p.centres, float)
        brk = np.zeros(len(C), bool)
        brk[0] = True
        if getattr(p, "closed", False) and len(C) > 2:
            C = np.vstack([C, C[:1]])
            brk = np.r_[brk, False]
        out.append(densify_runs(C, brk, step))
    return np.vstack(out)


# ---------------------------------------------------------------- coverage measured from the posted program
_RAPID_MOVEL = None


def rapid_ball_samples(text: str, tool_radius: Dict[str, float]):
    """MoveL targets of a posted RAPID module: (tcp mm (n, 3), quaternion w x y z (n, 4), eax_a deg (n,), ball
    radius (n,), run id (n,)). The robtarget is the tool tip in the base frame (wobj0); the tool is the last
    argument (t_<id>), its ball radius from `tool_radius` keyed by the tool id (0 when absent). A MoveAbsJ or a
    PROC line starts a new run."""
    import re
    global _RAPID_MOVEL
    if _RAPID_MOVEL is None:
        num = r"([-\d.eE+]+)"
        _RAPID_MOVEL = re.compile(r"MoveL \[\[" + ", ".join([num] * 3) + r"\], \[" + ", ".join([num] * 4) +
                                  r"\], \[[^\]]*\], \[" + num + r",[^\]]*\]\], [^,]+, [^,]+, (t_\w+)")
    rows, run = [], 0
    for ln in text.splitlines():
        m = _RAPID_MOVEL.search(ln)
        if m:
            g = m.groups()
            rows.append([float(x) for x in g[:8]] + [float(tool_radius.get(g[8][2:], 0.0)), run])
        elif "MoveAbsJ" in ln or "PROC" in ln:
            run += 1
    A = np.array(rows, float).reshape(-1, 10)
    return A[:, :3], A[:, 3:7], A[:, 7], A[:, 8], A[:, 9].astype(np.int64)


def _face_patches(F, sel) -> np.ndarray:
    """Patch id per face of `sel` (indices into F): faces of sel that share a vertex are one patch."""
    sel = np.asarray(sel, np.int64)
    pid = np.full(len(sel), -1, np.int64)
    by_vertex: Dict[int, List[int]] = {}
    for i, f in enumerate(sel):
        for v in F[f]:
            by_vertex.setdefault(int(v), []).append(i)
    n = 0
    for i in range(len(sel)):
        if pid[i] >= 0:
            continue
        pid[i] = n
        todo = [i]
        while todo:
            a = todo.pop()
            for v in F[sel[a]]:
                for b in by_vertex[int(v)]:
                    if pid[b] < 0:
                        pid[b] = n
                        todo.append(b)
        n += 1
    return pid


def hand_finish_patches(V, F, gap, cutters, model: "Model", face_mask=None, level: float = 1.0,
                        tilt_max_deg: float = 110.0, margin: float = 1.0, max_normal_deg: float = 75.0,
                        tol: float = CHORD_TOL, cone_step_deg: float = 7.5, n_az: int = 24,
                        plan_query: Optional[MeshQuery] = None) -> Dict[str, object]:
    """The stone the programs left, as patches, each either within reach of a tool or left for hand finishing.

    gap (per face of (V, F), mm): the stone left above the face (envelope_gap or coverage_from_program; inf where
    no ball came near). Faces of face_mask with more than `level` are looked at. For each of them and each cutter
    of `cutters` [(name, Cutter)] (ball and tapered ball tools) a geometric reach test on `model` (the part as
    checked: its exact mesh and its voxel field, which holds the table):
      1. the ball is put on the face (ball_centres: pushed off the mesh until no triangle is nearer than its
         radius); it reaches the face when it stays within `level` of it. Else: "narrow" (the ball does not fit).
      2. a tool direction is looked for with the whole body clear (flutes above the ball, shank, extension, collet
         nut, spindle body: body_clear on the field with `margin`): every direction on cones of cone_step_deg about
         the face normal up to max_normal_deg, n_az round each, within tilt_max_deg of vertical. Then the flutes on
         the exact mesh (flute_pen within tol). No direction: "no clear direction", and whether one exists for the
         tool without its holder (then the holder, nut or spindle body is what touches) or not (the flutes or shank).
    This is wider than the pass generator's own search (choose_axes). It does not test the arm: a face it calls
    within reach may still be out of the robot's reach; a face no tool reaches here is out of reach whatever the
    arm does, since any table angle only turns the same tool direction about the table axis.
    plan_query: the planning mesh's query; a face more than `level` under it lies under the fill of the machinable
    closing (statue.machinable), which the programs never cut by design ("under_fill").

    Returns {"face_class": per face 0 (at most `level` left or outside the mask), 1 (a tool reaches it: not cut),
    2 (no tool reaches it: left for hand finishing), "patches": [...], "summary": {...}}. A patch: class, area_cm2,
    centroid, worst_mm (the largest measured stone left; None when no ball came near any of its faces), faces,
    no_ball_near_cm2, tools (per tool: how many of its faces it reaches and why not the others), under_fill_cm2."""
    import dataclasses
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    gap = np.asarray(gap, float)
    tri = V[F]
    FC = tri.mean(axis=1)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    FN = nrm / np.maximum(2 * area[:, None], 1e-12)
    mask = np.ones(len(F), bool) if face_mask is None else np.asarray(face_mask, bool)
    bad = np.nonzero(mask & ~(gap <= level))[0]
    cls = np.zeros(len(F), np.int8)
    out = {"face_class": cls, "patches": [], "summary": {"level_mm": level, "faces_over": int(len(bad)),
                                                           "area_over_cm2": float(area[bad].sum()) / 100.0}}
    if not len(bad):
        return out
    P, N = FC[bad], FN[bad]
    # the directions tried, per face: cones about its normal
    ths = np.radians(np.arange(0.0, max_normal_deg + 1e-9, cone_step_deg))
    x = np.where(np.abs(N[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    U = np.cross(N, x)
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    W = np.cross(N, U)
    dirs = [N[:, None, :]]
    for th in ths[1:]:
        ph = 2 * math.pi * np.arange(n_az) / n_az
        dirs.append(math.cos(th) * N[:, None, :] + math.sin(th) * (np.cos(ph)[None, :, None] * U[:, None, :] +
                                                                  np.sin(ph)[None, :, None] * W[:, None, :]))
    D = np.concatenate(dirs, axis=1)                       # (faces, directions, 3), nearest the normal first
    nd = D.shape[1]
    up_ok = D[:, :, 2] >= math.cos(math.radians(tilt_max_deg)) - 1e-9
    reach_any = np.zeros(len(bad), bool)
    why = {}
    for name, cut in cutters:
        off = cut.centre_offset()
        if cut.kind not in ("ball", "taper") or off <= 0:
            continue
        C, g = ball_centres(model.query, P, N, cut.r)
        d, *_ = model.query.closest(C, cut.r * 1.05)
        fits = (g <= level) & ~(np.isfinite(d) & (d < cut.r - 0.02))
        t_from = off + max(cut.r, 1.5 * model.field.cell)
        res = np.full(len(bad), "narrow", dtype=object)
        idx = np.nonzero(fits)[0]
        if len(idx):
            tips = (C[idx, None, :] - off * D[idx]).reshape(-1, 3)
            axes = D[idx].reshape(-1, 3)
            clear = body_clear(model.field, tips, axes, cut, t_from, margin).reshape(len(idx), nd) & up_ok[idx]
            bare = dataclasses.replace(cut, holder=())
            for row, i in enumerate(idx):
                ks = np.nonzero(clear[row])[0]
                if not len(ks):
                    b = body_clear(model.field, (C[i] - off * D[i][up_ok[i]]), D[i][up_ok[i]], bare, t_from, margin)
                    res[i] = "no clear direction (holder, nut or spindle body)" if b.any() else \
                        "no clear direction (flutes or shank)"
                    continue
                ks = ks[:12]
                fp = flute_pen(model, cut, C[i] - off * D[i][ks], D[i][ks])
                res[i] = "reach" if (~(fp > tol)).any() else "no clear direction (flutes in the part)"
        why[name] = res
        reach_any |= res == "reach"
    cls[bad] = np.where(reach_any, 1, 2)
    under = np.zeros(len(bad), bool)
    if plan_query is not None:
        dq, *_ = plan_query.closest(P, 12.0)                # the planning mesh never lies inside the part
        under = np.isfinite(dq) & (dq > level)
    patches = []
    for c in (2, 1):
        sel = np.nonzero(cls[bad] == c)[0]
        if not len(sel):
            continue
        pid = _face_patches(F, bad[sel])
        for k in range(int(pid.max()) + 1):
            m = sel[pid == k]
            f = bad[m]
            gg = gap[f]
            fin = np.isfinite(gg)
            a = area[f]
            tools = {}
            for name, res in why.items():
                vals, cnt = np.unique(res[m].astype(str), return_counts=True)
                tools[name] = {str(v): int(n_) for v, n_ in zip(vals, cnt)}
            patches.append({"class": "hand finishing" if c == 2 else "within reach, not cut", "faces": int(len(f)),
                            "area_cm2": float(a.sum()) / 100.0,
                            "centroid": [float(v) for v in (FC[f] * a[:, None]).sum(0) / max(float(a.sum()), 1e-12)],
                            "worst_mm": float(gg[fin].max()) if fin.any() else None,
                            "no_ball_near_cm2": float(a[~fin].sum()) / 100.0,
                            "under_fill_cm2": float(a[under[m]].sum()) / 100.0, "tools": tools,
                            "face_ids": [int(v) for v in f]})
    patches.sort(key=lambda p: (p["class"], -p["area_cm2"]))
    for k, p in enumerate(patches):
        p["id"] = k + 1
    out["patches"] = patches
    for key, c in (("hand_finishing", 2), ("within_reach_not_cut", 1)):
        ps = [p for p in patches if p["class"] == ("hand finishing" if c == 2 else "within reach, not cut")]
        out["summary"][key] = {"patches": len(ps), "area_cm2": float(sum(p["area_cm2"] for p in ps)),
                               "under_fill_cm2": float(sum(p["under_fill_cm2"] for p in ps))}
    return out


def tool_ball_radius(tool) -> float:
    """Radius of the sphere at the tip of a library tool: D / 2 for a ball end mill, the tip (corner) radius of a
    tapered ball, half the tip diameter of a V tool, 0 for other kinds."""
    kind = str(getattr(tool, "kind", "")).split(".")[-1]
    if kind == "BallEndMill":
        return float(tool.diameter) / 2
    if kind == "TaperedBallMill":
        return float(getattr(tool, "corner_radius", 0.0) or 0.0)
    if kind in ("Engraver", "ChamferMill"):
        return float(getattr(tool, "tip_diameter", 0.0) or 0.0) / 2
    return 0.0


def base_contact_faces(V, F, band_mm: float = 12.0) -> np.ndarray:
    """Faces of the base contact face standing on the table: facing down (n_z < -0.9) with the centroid within
    band_mm of the lowest vertex (outputs/2026-11-15/statue_uncovered_split/REPORT.txt: the scan's bottom spans
    z 0 to 10 mm; its section 6 item 4 proposes about 12 mm). No tool reaches them; they are not surface to cut."""
    C, N, _ = face_geometry(V, F)
    return (N[:, 2] < -0.9) & (C[:, 2] < float(np.min(V[:, 2])) + float(band_mm))


def _angle_groups(ang: np.ndarray):
    """(angle, indices) per distinct value of ang, in increasing angle: one sort instead of one full mask per
    angle (a table driven as E1 gives a distinct angle to almost every posted target)."""
    ang = np.asarray(ang)
    order = np.argsort(ang, kind="stable")
    sa = ang[order]
    cut = np.nonzero(sa[1:] != sa[:-1])[0] + 1
    return [(sa[s], order[s:e]) for s, e in zip(np.r_[0, cut], np.r_[cut, len(sa)])] if len(sa) else []


def coverage_from_program(programs, V, F, work_frame, tool_radius: Dict[str, float], tolerances=(1.0, 6.5),
                          base_band_mm: float = 12.0, bands: int = 3, contact_mm: float = 1.0,
                          densify_mm: float = 2.0, face_mask=None) -> Dict[str, object]:
    """Surface area the posted ball reached, measured from the posted RAPID programs (Finish, Detail, ...), not from
    the planner. Each MoveL target is taken to the part frame: p_part = (W Rz(eax_a))^-1 p_base (W = the work frame
    in mm, the table angle undone, as studio.process._turned_work), the tool axis is minus the tool z of the
    quaternion, the ball centre is the tip plus r along the axis. A target whose ball centre lies within
    contact_mm of r from the part is a cutting sample; consecutive cutting samples of one run with the same ball
    are joined by points densify_mm apart (gaps of 2 to 40 mm). Per face of the part: the distance from its centroid
    to the nearest ball centre on the outer side, minus r (envelope_gap, metric "distance"). A face counts as
    reached within h when that is at most h: h = 1 mm finished; h = 6.5 mm, the flat-face value halfway between two
    24 mm passes of an 8 mm ball (sqrt(12^2 + 8^2) - 8), a pass footprint reached it. The base contact face
    (base_contact_faces) is left out of the area. Method and numbers as outputs/2026-11-15/statue_uncovered_split
    (s3_posted.py). programs: [(name, RAPID text)]; work_frame: 4x4, metres or mm (translation scaled to mm when
    its norm is below 50). face_mask: only these faces count (a sub-region; every area figure is of the region)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    W = np.asarray(work_frame, float).copy()
    if np.linalg.norm(W[:3, 3]) < 50.0:
        W[:3, 3] *= 1000.0
    C0, N0, A0 = face_geometry(V, F)
    base = base_contact_faces(V, F, base_band_mm)
    use = ~base
    if face_mask is not None:
        face_mask = np.asarray(face_mask, bool)
        if face_mask.shape != (len(F),):
            raise ValueError("face_mask needs one flag per face ({}), got {}".format(len(F), face_mask.shape))
        use = use & face_mask
        base = base & face_mask
    Q = MeshQuery(V, F)
    gap = np.full(len(F), np.inf)
    per_prog = []
    gpu_rows: List[Dict[str, object]] = []
    for name, text in programs:
        P, q, e, r, run = rapid_ball_samples(text, tool_radius)
        if not len(P):
            per_prog.append({"program": name, "moves": 0})
            continue
        w, x, y, z = q.T
        tz = np.c_[2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]
        ang = np.radians(e)
        tip = np.empty_like(P)
        axis = np.empty_like(P)
        groups = _angle_groups(ang)
        mis = []
        for a, k in groups:
            Rz = np.eye(4)
            Rz[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
            Mi = np.linalg.inv(W @ Rz)
            mis.append(Mi)
            tip[k] = P[k] @ Mi[:3, :3].T + Mi[:3, 3]
            axis[k] = -tz[k] @ Mi[:3, :3].T
        cen = tip + axis * r[:, None]
        gdist, eps = _gpu_distance(Q, len(P))
        rc = float(np.max(r)) + 4.0 * contact_mm
        if gdist is None:
            d, *_ = Q.closest(cen, rc)
        else:          # GPU distances; the points within eps of the contact band's edges again on the CPU
            d = gdist(cen, rc)
            near = np.isfinite(d) & (r > 0) & (np.abs(np.abs(d - r) - contact_mm) <= eps)
            if near.any():
                d[near] = Q.closest(cen[near], rc)[0]
            gpu_rows.append({"program": name, "contact_points_rechecked_on_cpu": int(near.sum())})
        d = np.where(np.isfinite(d), d, np.inf)
        contact = (r > 0) & (np.abs(d - r) < contact_mm)
        idx = np.nonzero(contact)[0]
        pts, rr = [cen[contact]], [r[contact]]
        for i0, i1 in zip(idx[:-1], idx[1:]):
            if i1 != i0 + 1 or run[i0] != run[i1] or r[i0] != r[i1]:
                continue
            L = float(np.linalg.norm(cen[i1] - cen[i0]))
            if densify_mm < L < 40.0:
                n = int(math.ceil(L / densify_mm))
                t = np.arange(1, n)[:, None] / n
                pts.append(cen[i0] + (cen[i1] - cen[i0]) * t)
                rr.append(np.full(n - 1, r[i1]))
        Pc, Rc = np.vstack(pts), np.concatenate(rr)
        g = envelope_gap(C0, N0, Pc, Rc, 8.0, "distance") if len(Pc) else np.full(len(F), np.inf)
        gap = np.minimum(gap, g)
        row = {"program": name, "moves": int(len(P)), "cutting_samples": int(contact.sum()),
               "tools": {"{:g}".format(v): int((r[contact] == v).sum()) for v in np.unique(r[contact])}}
        # the straight moves between consecutive posted targets of one run and one ball, at least one end cutting:
        # the ball on the line (orientation slerp) against the part (posted_chords), so a chord gouge is never silent
        j = np.nonzero((run[:-1] == run[1:]) & (r[:-1] == r[1:]) & (r[:-1] > 0) & (contact[:-1] | contact[1:]))[0]
        if len(j):
            Rb = np.stack([np.c_[1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
                           np.c_[2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], tz], axis=2)
            Rp = np.empty_like(Rb)
            for (a, k), Mi in zip(groups, mis):
                Rp[k] = np.einsum("ij,njk->nik", Mi[:3, :3], Rb[k])
            pen = np.zeros(len(j))
            for rv in np.unique(r[j]):
                kk = r[j] == rv
                pen[kk], _ = posted_chords(Q, tip, Rp, float(rv), float(rv), j[kk], dist=gdist)
            if gdist is not None:       # the moves within eps of a reported threshold or of the deepest, on the CPU
                near = (np.abs(pen - 0.05) <= eps) | (np.abs(pen - 1.0) <= eps) | (pen >= pen.max() - eps)
                for rv in np.unique(r[j][near]):
                    kk = near & (r[j] == rv)
                    pen[kk], _ = posted_chords(Q, tip, Rp, float(rv), float(rv), j[kk])
                gpu_rows[-1]["chord_moves_rechecked_on_cpu"] = int(near.sum())
            row["posted_chords"] = {"moves": int(len(j)), "pen_max_mm": round(float(pen.max()), 3),
                                    "pen_over_0.05mm": int((pen > 0.05).sum()),
                                    "pen_over_1mm": int((pen > 1.0).sum())}
        for h in tolerances:
            row["reached_{:g}mm_cm2".format(h)] = round(float(A0[use & (g <= h)].sum()) / 100, 1)
        per_prog.append(row)
    total = float(A0[use].sum())
    zt = float(V[:, 2].max())
    edges = np.linspace(float(V[:, 2].min()) - 1.0, zt + 1.0, int(bands) + 1)
    out = {"method": "posted ball centres (table angle undone), distance from each face centroid to the nearest "
                     "ball on its outer side minus r; base contact face left out",
           "surface_cm2": round(total / 100, 1), "base_contact_excluded_cm2": round(float(A0[base].sum()) / 100, 1),
           "base_band_mm": base_band_mm, "programs": per_prog, "faces": int(use.sum()),
           "region": face_mask is not None}
    for h in tolerances:
        hit = use & (gap <= h)
        key = "finished" if h == tolerances[0] else "reached"
        out["{}_{:g}mm".format(key, h)] = {
            "cm2": round(float(A0[hit].sum()) / 100, 1),
            "fraction": round(float(A0[hit].sum()) / max(total, 1e-9), 4),
            "by_band": {"z {:.0f}-{:.0f}".format(a, b): {
                "cm2": round(float(A0[hit & (C0[:, 2] >= a) & (C0[:, 2] < b)].sum()) / 100, 1),
                "of_cm2": round(float(A0[use & (C0[:, 2] >= a) & (C0[:, 2] < b)].sum()) / 100, 1)}
                for a, b in zip(edges[:-1], edges[1:])}}
    if gpu_rows:
        from .gpu import meshdist
        out["gpu"] = {"distances": "float32 on the GPU (lithocam.gpu.meshdist); every contact test and posted chord "
                                   "within {:g} mm of a threshold or of the deepest chord recomputed on the CPU, so "
                                   "the figures are the CPU's".format(meshdist.EPS_MM), "programs": gpu_rows}
    out["gap_mm"] = gap
    return out


def _gpu_distance(query: "MeshQuery", n_moves: int):
    """(distance function, its error bound mm) for the posted coverage on the GPU (LITHOCAM_GPU_STOCK, see
    lithocam.gpu.stock), or (None, 0) for the CPU."""
    from .gpu import stock as gstock
    if not gstock.requested() or not gstock.choose(n_moves)[0]:
        return None, 0.0
    from .gpu import meshdist
    return (lambda P, rmax: meshdist.closest_distance(query, P, rmax)), meshdist.EPS_MM


# ---------------------------------------------------------------- stock removal of a tapered ball or a V tool
def cone_model(tool, length: float) -> Dict[str, object]:
    """Stock-removal model of a tapered ball (TaperedBallMill: tip radius corner_radius, flank taper_angle) or a V tool
    (Engraver: tip_angle, flat tip_diameter) for studio.process: a round cone from the tip sphere to the radius D / 2
    or the end of the flutes."""
    c = cutter_from_tool(tool)
    D = float(tool.diameter)
    L = max(float(length), c.r * 2)
    t_full = c.r + (D / 2 - c.r) / max(math.tan(c.half_angle), 1e-9) if c.kind == "taper" else \
        (D / 2 - c.r) / max(math.tan(c.half_angle), 1e-9)
    h = min(L, max(t_full, c.r * 2))
    r2 = min(D / 2, c.r + (h - (c.r if c.kind == "taper" else 0.0)) * math.tan(c.half_angle))
    r2 = max(r2, c.r)
    ab = (r2 - c.r) / math.sin(c.half_angle) if r2 > c.r + 1e-9 else max(h - 2 * c.r, 1e-3)
    return {"kind": "cone", "r1": c.r, "r2": r2, "ab": ab, "h": h, "D": D, "r": c.r, "ball": c.kind == "taper"}


def _round_cone(qx, qy, qz, a, b, r1, r2):
    """Signed distance to the round cone between spheres (a, r1) and (b, r2) (broadcast components)."""
    ba = b - a
    l2 = float(ba @ ba)
    rr = r1 - r2
    a2 = l2 - rr * rr
    if l2 <= 1e-12 or a2 <= 1e-12:
        # degenerate (O91): the spheres coincide or one holds the other: the union of the two spheres, exactly
        da = np.sqrt((qx - a[0]) ** 2 + (qy - a[1]) ** 2 + (qz - a[2]) ** 2) - r1
        db = np.sqrt((qx - b[0]) ** 2 + (qy - b[1]) ** 2 + (qz - b[2]) ** 2) - r2
        return np.minimum(da, db)
    il2 = 1.0 / l2
    px, py, pz = qx - a[0], qy - a[1], qz - a[2]
    y = px * ba[0] + py * ba[1] + pz * ba[2]
    z = y - l2
    wx, wy, wz = px * l2 - ba[0] * y, py * l2 - ba[1] * y, pz * l2 - ba[2] * y
    x2 = wx * wx + wy * wy + wz * wz
    y2 = y * y * l2
    z2 = z * z * l2
    k = math.copysign(1.0, rr) * rr * rr * x2
    d3 = (np.sqrt(np.maximum(x2 * a2 * il2, 0.0)) + y * rr) * il2 - r1
    d1 = np.sqrt(x2 + z2) * il2 - r2
    d2 = np.sqrt(x2 + y2) * il2 - r1
    return np.where(np.sign(z) * a2 * z2 > k, d1, np.where(np.sign(y) * a2 * y2 < k, d2, d3))


def cut_cone(stock: SdfStock, model: Dict[str, object], P0: np.ndarray, P1: np.ndarray) -> float:
    """Sweep a round cone tool (cone_model) between two tool poses (4x4, mm, tool z from the flange to the tip),
    sampled at <= cell / 2 along the move."""
    r1, r2, h = float(model["r1"]), float(model["r2"]), float(model["h"])
    t0, t1 = P0[:3, 3], P1[:3, 3]
    a0, a1 = -P0[:3, 2], -P1[:3, 2]
    n = stock._n_samples(float(np.linalg.norm(t1 - t0)))
    total = 0.0
    for s in np.linspace(0.0, 1.0, n):
        tip = t0 + (t1 - t0) * s
        ax = a0 * (1 - s) + a1 * s
        ax /= np.linalg.norm(ax)
        a = tip + ax * r1
        b = a + ax * float(model["ab"])          # flank tangent to both spheres: sin(half angle) = (r2 - r1) / |ab|
        lo = np.minimum(a, b) - r2
        hi = np.maximum(a, b) + r2
        total += stock._cut(lo, hi, lambda x, y, z, a=a, b=b: _round_cone(x, y, z, a, b, r1, r2))
    return total


def facing_error(p: Pass, e_deg, facing_deg: float, hold_below: float = 0.35) -> np.ndarray:
    """Per point, how far (deg) the tool axis turned with the table points away from the robot; 0 where the axis is
    near vertical (any table angle serves)."""
    A = p.axes
    az = np.degrees(np.arctan2(A[:, 1], A[:, 0]))
    dev = np.abs(np.remainder(az + np.asarray(e_deg, float) - facing_deg + 180.0, 360.0) - 180.0)
    return np.where(np.hypot(A[:, 0], A[:, 1]) < hold_below, 0.0, dev)


def track_split(passes: Sequence[Pass], facing_deg: float, rate_deg_mm: float = 1.0,
                limits: Tuple[float, float] = (-360.0, 360.0), max_dev_deg: float = 45.0, rounds: int = 64,
                min_points: int = 3):
    """table_track, then cut a pass where the rate-limited table falls more than max_dev_deg behind the facing angle
    (a small loop the table cannot follow): the next piece starts facing again, and the link between the pieces
    turns the table. Returns (passes, angles)."""
    ps = list(passes)
    for _ in range(int(rounds)):
        ang = table_track(ps, facing_deg, rate_deg_mm, limits)
        out, changed = [], False
        for p, e in zip(ps, ang):
            bad = facing_error(p, e, facing_deg) > max_dev_deg
            if not bad.any():
                out.append(p)
                continue
            changed = True
            k = int(np.argmax(bad))
            cut = max(k, min_points)
            for a, b in ((0, cut), (cut, len(p.tips))):
                if b - a >= 2:
                    out.append(Pass(p.tips[a:b], p.axes[a:b], p.centres[a:b], p.family, False,
                                    None if p.gap is None else p.gap[a:b]))
        ps = out
        if not changed:
            return ps, ang
    return ps, table_track(ps, facing_deg, rate_deg_mm, limits)


# ---------------------------------------------------------------- machinability: close what no tool can enter
def machinable(V, F, radius: float, cell: float, smooth: int = 3):
    """The part with its tunnels and hidden folds narrower than 2 * radius filled: a morphological closing of the
    part's voxel model (dilate by `radius`, then erode by it, distances exact between voxel centres), the added voxels
    meshed by surface nets, smoothed, grown by half a cell and united with the original mesh (Manifold), so the
    surface keeps its triangles wherever nothing was added. A separate "machinable" part: plan on it, and measure
    the leftover against both. Returns (V, F, report)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    m = radius + 3 * cell
    lo, hi = V.min(0) - m, V.max(0) + m
    lo[2] = V[:, 2].min() - cell                    # nothing is added under the base
    shape = tuple(int(math.ceil((hi[k] - lo[k]) / cell)) + 1 for k in range(3))
    occ = occupancy(V, F, lo, cell, shape)
    dil = Field(occ, lo, cell, radius + 2 * cell).d <= radius + 1e-9
    closed = (Field(~dil, lo, cell, radius + 2 * cell).d > radius + 1e-9) | occ
    zc = lo[2] + cell * np.arange(shape[2])
    closed &= (zc >= V[:, 2].min())[None, None, :]
    add = closed & ~occ
    rep = {"radius_mm": float(radius), "cell_mm": float(cell), "added_dm3": float(add.sum()) * cell ** 3 / 1e6,
           "part_dm3": float(occ.sum()) * cell ** 3 / 1e6}
    if not add.any():
        rep["note"] = "nothing narrower than the radius at this cell size"
        return V, F, rep
    grow = Field(add, lo, cell, 2 * cell).d <= 0.5 * cell + 1e-9   # half a cell more, so the union overlaps
    sdf = np.where(grow, -0.5 * cell, 0.5 * cell).astype(np.float32)
    Vf, Ff = SdfStock(sdf, lo, cell).mesh()
    for _ in range(int(smooth)):                    # Laplacian smoothing of the surface-nets vertices
        acc = np.zeros_like(Vf)
        cnt = np.zeros(len(Vf))
        for i, j in ((0, 1), (1, 2), (2, 0)):
            np.add.at(acc, Ff[:, i], Vf[Ff[:, j]])
            np.add.at(cnt, Ff[:, i], 1.0)
        Vf = 0.5 * Vf + 0.5 * acc / np.maximum(cnt, 1.0)[:, None]
    from .meshfix import to_manifold
    try:
        u = to_manifold(V, F) + to_manifold(Vf, Ff)
        mm = u.to_mesh()
        Vm = np.asarray(mm.vert_properties, float)[:, :3]
        Fm = np.asarray(mm.tri_verts, np.int64)
        rep["union"] = "manifold3d"
        rep["machinable_dm3"] = float(u.volume()) / 1e6
    except Exception as e:   # noqa: BLE001  (the fill mesh is not manifold: report and keep the part as it is)
        rep["note"] = "union failed: {}".format(e)
        return V, F, rep
    return Vm, Fm, rep
