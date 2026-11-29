# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Outer contour of a mesh in an orthographic view (numpy only).

    frame = view_frame(direction, up)
    c = outer_contour(V, F, frame, resolution=1.0, pad_mm=40.0)
    c.outer          closed polygons (mm, view plane), counter-clockwise: the outer boundary of the projection
    c.holes          closed polygons of the holes in the projection (reported; never used for cutting)
    c.distance(Q)    exact distance from view plane points to the projected part (0 inside the filled outline)

Method. Every triangle is projected along the view direction onto the view plane (u, v) and rasterised
CONSERVATIVELY at the stated resolution: a pixel is set when its closed square meets the closed projected triangle
(separating axis test). Overlapping, flipped, duplicated, open or non-manifold triangles need no repair, because
only the union of the projections counts. The outer contour is the boundary of the union of the set pixels after
the holes are filled; it is a polygon on the pixel edges, so it contains every projected vertex and every
projected triangle, and lies at most one pixel diagonal (resolution * sqrt 2) outside the true outline.

Exact distance. The true outline is made of projected mesh edges. An edge whose two triangles project to opposite
sides of it is covered on both sides and cannot be on the outline; every other edge (one triangle, more than two,
or both on one side, which is orientation independent) is an outline candidate. The distance from a point outside
the filled raster to the projected part is the least distance to those candidate segments; it is exact, not a
raster estimate. The raster gives an upper bound (distance to the nearest set pixel centre plus one pixel diagonal)
used only to skip far segments.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import _grid as G


# ---------------------------------------------------------------- view frame
@dataclass
class ViewFrame:
    """Orthonormal frame of an orthographic view: d is the view (wire) direction; eu, ev span the view plane with
    eu x ev = d. Plane coordinates of a point p are (p . eu, p . ev)."""
    d: np.ndarray
    eu: np.ndarray
    ev: np.ndarray

    def to_plane(self, P) -> np.ndarray:
        P = np.asarray(P, float).reshape(-1, 3)
        return np.stack([_dot3(P, self.eu), _dot3(P, self.ev)], axis=1)

    def depth(self, P) -> np.ndarray:
        return _dot3(np.asarray(P, float).reshape(-1, 3), self.d)

    def to_world(self, Q, depth: float = 0.0) -> np.ndarray:
        Q = np.asarray(Q, float).reshape(-1, 2)
        return Q[:, :1] * self.eu + Q[:, 1:] * self.ev + depth * self.d

    def as_dict(self) -> dict:
        return {"direction": [float(x) for x in self.d], "u_axis": [float(x) for x in self.eu],
                "v_axis": [float(x) for x in self.ev]}


def _dot3(P: np.ndarray, e: np.ndarray) -> np.ndarray:
    """P (n, 3) . e element-wise (no BLAS call)."""
    return P[:, 0] * e[0] + P[:, 1] * e[1] + P[:, 2] * e[2]


def _unit(a) -> np.ndarray:
    a = np.asarray(a, float).reshape(3)
    n = float(np.linalg.norm(a))
    if n == 0.0:
        raise ValueError("zero-length direction")
    return a / n


def view_frame(direction, up) -> ViewFrame:
    """Frame of a view along `direction`: ev is `up` made perpendicular to the direction (image up), eu = ev x d.
    When up is along the direction, ev is the world axis least aligned with it, made perpendicular."""
    d = _unit(direction)
    u = np.asarray(up, float).reshape(3)
    ev = u - float(u @ d) * d
    if np.linalg.norm(ev) < 1e-9 * max(np.linalg.norm(u), 1.0):
        ax = np.eye(3)[int(np.argmin(np.abs(d)))]
        ev = ax - float(ax @ d) * d
    ev = ev / np.linalg.norm(ev)
    eu = np.cross(ev, d)
    return ViewFrame(d, eu / np.linalg.norm(eu), ev)


# ---------------------------------------------------------------- mesh edge topology (shared by all views)
@dataclass
class MeshEdges:
    """Unique edges of a triangle mesh with the third vertex of each incident triangle (two-triangle edges) or a
    flag for border and non-manifold edges."""
    E: np.ndarray             # (m, 2) vertex ids
    opp: np.ndarray           # (m, 2) third vertex of the two triangles; -1 where the edge does not have two
    always: np.ndarray        # (m,) bool: border or non-manifold edge (always an outline candidate)
    faces: np.ndarray         # (m, 2) the two triangles of a two-triangle edge; -1 otherwise


def mesh_edges(F) -> MeshEdges:
    F = np.asarray(F, np.int64).reshape(-1, 3)
    a = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    b = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    c = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
    fid = np.tile(np.arange(len(F)), 3)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    n = int(F.max()) + 1 if len(F) else 1
    key = lo * n + hi
    o = np.argsort(key, kind="stable")
    key, lo, hi, c, fid = key[o], lo[o], hi[o], c[o], fid[o]
    start = np.r_[0, np.nonzero(np.diff(key))[0] + 1]
    cnt = np.diff(np.r_[start, len(key)])
    E = np.stack([lo[start], hi[start]], axis=1)
    opp = np.full((len(start), 2), -1, dtype=np.int64)
    two = cnt == 2
    opp[two, 0] = c[start[two]]
    opp[two, 1] = c[start[two] + 1]
    fac = np.full((len(start), 2), -1, dtype=np.int64)
    fac[two, 0] = fid[start[two]]
    fac[two, 1] = fid[start[two] + 1]
    return MeshEdges(E, opp, cnt != 2, fac)


def outline_segments(Q: np.ndarray, me: MeshEdges) -> np.ndarray:
    """Projected edges that can lie on the outline of the projection (see the module text): (k, 2, 2), mm."""
    p, q = Q[me.E[:, 0]], Q[me.E[:, 1]]
    keep = me.always.copy()
    two = ~me.always
    if two.any():
        d = q[two] - p[two]
        r1 = Q[me.opp[two, 0]] - p[two]
        r2 = Q[me.opp[two, 1]] - p[two]
        s1 = d[:, 0] * r1[:, 1] - d[:, 1] * r1[:, 0]
        s2 = d[:, 0] * r2[:, 1] - d[:, 1] * r2[:, 0]
        keep[two] = ~(s1 * s2 < 0)                    # opposite sides: covered on both sides
    seg = np.stack([p[keep], q[keep]], axis=1)
    L = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
    return seg[L > 0] if len(seg) else seg


# ---------------------------------------------------------------- contour
@dataclass
class Contour:
    frame: ViewFrame
    grid: G.Grid2
    part: np.ndarray                    # conservative raster of the projected part (bool, grid shape)
    filled: np.ndarray                  # part with its holes filled
    hole_mask: np.ndarray               # the filled holes
    fixture: np.ndarray                 # conservative raster of the projected fixtures (bool), all False if none
    outer: List[np.ndarray]             # outer boundary loops (mm), counter-clockwise
    holes: List[np.ndarray]             # hole loops (mm), counter-clockwise around each hole
    segments: np.ndarray                # outline candidate segments (k, 2, 2), mm
    vertices: np.ndarray                # projected part vertices (n, 2), mm
    fixture_segments: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 2)))   # fixture outline, mm
    fixture_tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 2)))      # projected fixture triangles
    _dpart: dict = field(default_factory=dict, repr=False)

    @property
    def resolution(self) -> float:
        return self.grid.h

    @property
    def outer_area(self) -> float:
        return float(sum(G.polygon_area(L) for L in self.outer))

    @property
    def hole_areas(self) -> List[float]:
        return [abs(G.polygon_area(L)) for L in self.holes]

    def dist_field(self, dmax: float) -> np.ndarray:
        """Distance (mm) from each pixel centre to the nearest pixel of the FILLED part, clamped at dmax."""
        key = ("filled", round(float(dmax), 9))
        if key not in self._dpart:
            self._dpart[key] = G.edt(self.filled, self.grid.h, dmax)
        return self._dpart[key]

    def _upper_field(self, dmax: float, name: str = "part", mask=None) -> np.ndarray:
        key = (name, round(float(dmax), 9))
        if key not in self._dpart:
            self._dpart[key] = G.edt(self.part if mask is None else mask, self.grid.h, dmax)
        return self._dpart[key]

    def distance(self, Q, dmax: Optional[float] = None, chunk: int = 256) -> np.ndarray:
        """Exact distance from plane points Q (n, 2) to the projected part: 0 for a point in a pixel of the filled
        raster (conservative: inside or within one pixel diagonal of the outline, or in a hole), else the least
        distance to the outline candidate segments."""
        return _exact_distance(self, Q, self.filled, "part", self.part, self.segments, dmax, chunk)

    @property
    def has_fixtures(self) -> bool:
        return len(self.fixture_tris) > 0

    def fixture_distance(self, Q, dmax: Optional[float] = None, chunk: int = 512) -> np.ndarray:
        """Exact distance from plane points Q (n, 2) to the projected fixtures, from their geometry (inside or on
        the raster or not): 0 inside a projected fixture triangle, else the least distance to the fixtures' outline
        candidate segments. inf only when no fixture was given."""
        Q = np.asarray(Q, float).reshape(-1, 2)
        if not self.has_fixtures:
            return np.full(len(Q), np.inf)
        T = self.fixture_tris
        S = self.fixture_segments
        out = np.empty(len(Q))
        for s in range(0, len(Q), chunk):
            P = Q[s:s + chunk]
            ins = np.zeros(len(P), dtype=bool)
            for t in range(0, len(T), 2048):
                Tt = T[t:t + 2048]
                a, b, c = Tt[:, 0], Tt[:, 1], Tt[:, 2]
                def side(p, q):
                    return ((q[None, :, 0] - p[None, :, 0]) * (P[:, None, 1] - p[None, :, 1])
                            - (q[None, :, 1] - p[None, :, 1]) * (P[:, None, 0] - p[None, :, 0]))
                s1, s2, s3 = side(a, b), side(b, c), side(c, a)
                ins |= np.any(((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0)), axis=1)
            d = np.full(len(P), np.inf)
            for t in range(0, len(S), 4096):
                d = np.minimum(d, G.seg_dist(P, S[t:t + 4096]).min(axis=1))
            out[s:s + chunk] = np.where(ins, 0.0, d)
        return out

    def as_dict(self) -> dict:
        return {"frame": self.frame.as_dict(), "grid": self.grid.as_dict(), "resolution_mm": self.grid.h,
                "outer_loops": [[[round(float(x), 4), round(float(y), 4)] for x, y in L] for L in self.outer],
                "outer_area_mm2": round(self.outer_area, 3),
                "holes": [{"area_mm2": round(abs(G.polygon_area(L)), 3),
                           "centroid_uv_mm": [round(float(v), 3) for v in np.mean(L, axis=0)],
                           "used": False} for L in self.holes],
                "outline_segments": int(len(self.segments))}


def _exact_distance(con: "Contour", Q, inside_mask, name, upper_mask, S, dmax, chunk) -> np.ndarray:
    """Exact distance to a projected mesh: 0 in a pixel of `inside_mask`, else the least distance to the outline
    candidate segments S. A raster bound (distance to the nearest pixel of `upper_mask` plus one pixel diagonal)
    only skips far segments."""
    Q = np.asarray(Q, float).reshape(-1, 2)
    h = con.grid.h
    if dmax is None:
        dmax = 64.0 * h
    out = np.zeros(len(Q))
    inside = con.grid.lookup(inside_mask, Q, False)
    up = con.grid.lookup(con._upper_field(dmax, name, upper_mask), Q, np.inf) + h * math.sqrt(2.0)
    up = np.where(up >= dmax, np.inf, up)
    if not len(S):
        out[:] = np.inf
        out[inside] = 0.0
        return out
    slo = S.min(axis=1)
    shi = S.max(axis=1)
    idx = np.nonzero(~inside)[0]
    for s in range(0, len(idx), chunk):
        k = idx[s:s + chunk]
        P = Q[k]
        r = float(np.max(up[k]))
        if math.isfinite(r):
            lo = P.min(axis=0) - r
            hi = P.max(axis=0) + r
            sel = np.all((shi >= lo) & (slo <= hi), axis=1)
            Ssel = S[sel]
        else:
            Ssel = S
        if not len(Ssel):
            out[k] = np.inf
            continue
        best = np.full(len(k), np.inf)
        for t in range(0, len(Ssel), 4096):
            best = np.minimum(best, G.seg_dist(P, Ssel[t:t + 4096]).min(axis=1))
        out[k] = best
    return out


def _project_tris(V, F, frame: ViewFrame) -> np.ndarray:
    Q = frame.to_plane(V)
    return Q[np.asarray(F, np.int64)]


def outer_contour(V, F, frame: ViewFrame, resolution: float, pad_mm: float, extent_points=None,
                  fixtures: Sequence[Tuple[np.ndarray, np.ndarray]] = (),
                  edges: Optional[MeshEdges] = None) -> Contour:
    """Outer contour of mesh (V, F) seen along frame.d at pixel size `resolution` (mm).
    pad_mm: margin of the raster around the part (and around `extent_points`, 3D points the raster must also cover,
    e.g. the stock corners). fixtures: meshes (V, F) in the same frame that no wire line may cross (for example the
    turntable top); they are rasterised separately and conservatively (any pixel a fixture touches is fixture), their
    exact distance is Contour.fixture_distance, and they never count as part."""
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    V = np.asarray(V, float).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    Q = frame.to_plane(V)
    used = np.unique(F)
    Qu = Q[used]
    lo, hi = Qu.min(axis=0), Qu.max(axis=0)
    if extent_points is not None:
        E = frame.to_plane(extent_points)
        lo, hi = np.minimum(lo, E.min(axis=0)), np.maximum(hi, E.max(axis=0))
    grid = G.Grid2.covering(lo, hi, resolution, pad_mm)
    part = G.raster_triangles(Q[F], grid)
    filled, hole_mask = G.fill_holes(part)
    fix = np.zeros(grid.shape, dtype=bool)
    fsegs = np.zeros((0, 2, 2))
    ftris = np.zeros((0, 3, 2))
    if len(fixtures):
        Vs, Fs, off = [], [], 0
        for Vf, Ff in fixtures:
            Vf = np.asarray(Vf, float).reshape(-1, 3)
            Vs.append(Vf)
            Fs.append(np.asarray(Ff, np.int64).reshape(-1, 3) + off)
            off += len(Vf)
        Vf, Ff = np.vstack(Vs), np.vstack(Fs)
        Qf = frame.to_plane(Vf)
        fix = G.raster_triangles(Qf[Ff], grid)
        fsegs = outline_segments(Qf, mesh_edges(Ff))
        ftris = Qf[Ff]
    outer = G.pixel_loops(filled, grid)
    outer = [L for L in outer if G.polygon_area(L) > 0]
    holes = []
    if hole_mask.any():
        lab, n = G.label4(hole_mask)
        for k in range(n):
            loops = G.pixel_loops(lab == k, grid)
            holes += [L for L in loops if G.polygon_area(L) > 0]
    me = edges if edges is not None else mesh_edges(F)
    segs = outline_segments(Q, me)
    return Contour(frame, grid, part, filled, hole_mask, fix, outer, holes, segs, Qu, fsegs, ftris)
