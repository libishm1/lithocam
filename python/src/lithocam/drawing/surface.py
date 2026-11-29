# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A 2D drawing on a 3D surface through a conformal map (lithocam.conformal.ConformalMap), and the pen moves.

Placing. The drawing is laid out in the map's uv plane (after ConformalMap.build, uv reads like plan millimetres on
a surface seen from +z). A conformal map keeps angles and scales lengths by the local factor s (3D length per uv
length, per face). With keep_size the drawing is scaled by 1 / s at its centre, so it has the asked size in 3D
there; elsewhere it grows or shrinks with s (the map's area change), and the report gives the range.

Strokes. Each polyline is sampled in uv at step / s_max (s_max the largest factor of the chart) so consecutive 3D
samples are at most `step` apart, mapped by barycentric lookup, and split where it leaves the chart (the samples
that map nowhere are counted, never moved).

Dots, evenly spaced in 3D. Weighted Lloyd relaxation (stipple.weighted_lloyd) in uv with the density multiplied by
s^2, the 3D area per uv area: a uniform density in uv would put more dots per 3D area where s < 1 and fewer where
s > 1. With the factor the relaxed dots are evenly spread over the 3D area (a centroidal Voronoi spread of the
surface measure). The count follows from the 3D area and the hexagonal packing of the spacing, area / (spacing^2 x
sqrt(3) / 2), unless given. dot_spacing_stats reports the 3D nearest-neighbour distances.

Pen moves (studio move format, cam.py: (kind, tip point mm, tool axis)). The pen axis is the surface normal (from
the tip to the holder). A spring-loaded pen is driven `press` mm below the surface along the normal, so the spring
holds the tip on the surface through small errors of the surface or the robot; `lift` is the pen-up height above
the surface. A stroke: rapid to the lifted start, plunge (pen down) to the pressed start, feed along the pressed
samples, rapid to the lifted end. A dot: rapid to the lifted point, plunge, rapid back up. Links between strokes go
straight between the lifted points when that clears the highest surface under the link by LINK_MIN x lift (a height
grid of the mesh grown by a cell, for surfaces seen from +z); otherwise they rise to `lift` above that highest point,
cross and come down. clearance_z > 0 forces
every link up to that height (a plane above everything).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import Drawing, order_dots, order_paths
from .stipple import weighted_lloyd

HEX = math.sqrt(3.0) / 2.0     # area per point of a hexagonal packing of spacing 1
LINK_MIN = 0.5                 # a straight pen-up link must clear the highest surface under it by this x lift


def place(cmap, drawing: Drawing, centre_uv=(0.0, 0.0), width: float = 0.0, height: float = 0.0,
          rotation_deg: float = 0.0, keep_size: bool = True) -> Tuple[Drawing, float]:
    """The drawing placed in uv (see the module text). Returns (drawing in uv, the factor s at the centre)."""
    c = np.asarray(centre_uv, float).reshape(1, 2)
    s = float(cmap.scale_at(c, tol=1e-6)[0])
    if not np.isfinite(s) or s <= 0:
        raise ValueError("the drawing centre {} is not on the mapped surface".format(list(np.round(c[0], 2))))
    f = 1.0 / s if keep_size else 1.0
    if not width and not height:                 # as drawn, but still at its 3D size at the centre
        lo, hi = drawing.bounds()
        width = float(hi[0] - lo[0])
        if width <= 0:
            height = float(hi[1] - lo[1])
    d = drawing.placed(c[0], width * f if width else 0.0, rotation_deg, height * f if height else 0.0)
    return d, s


def map_polyline(cmap, P2: np.ndarray, step: float) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], int]:
    """3D pieces (points, normals) of a uv polyline sampled so 3D samples are <= step apart; and the number of
    samples that fell off the chart."""
    P2 = np.asarray(P2, float).reshape(-1, 2)
    smax = float(np.max(cmap.scale[cmap.scale > 0])) if np.any(cmap.scale > 0) else 1.0
    duv = max(float(step) / smax, 1e-6)
    pts = [P2[0]]
    for a, b in zip(P2[:-1], P2[1:]):
        L = float(np.hypot(*(b - a)))
        k = max(int(math.ceil(L / duv - 1e-9)), 1)
        pts += [a + (b - a) * (i / k) for i in range(1, k + 1)]
    Q = np.asarray(pts)
    X, N, ok = cmap.to_surface(Q, tol=1e-6)
    pieces = []
    dif = np.diff(np.r_[0, ok.astype(np.int8), 0])
    for s, e in zip(np.nonzero(dif == 1)[0], np.nonzero(dif == -1)[0]):
        if e - s >= 2:
            pieces.append((X[s:e], N[s:e]))
    return pieces, int((~ok).sum())


def map_drawing(cmap, drawing: Drawing, step: float) -> Dict[str, object]:
    """Strokes and dots of a uv drawing on the surface: {"strokes": [(X, N)], "dots": (X, N), "off_chart": int}."""
    strokes, off = [], 0
    for p in drawing.paths:
        if len(p) < 2:
            continue
        pcs, o = map_polyline(cmap, p, step)
        strokes += pcs
        off += o
    D = np.asarray(drawing.dots, float).reshape(-1, 2)
    if len(D):
        X, N, ok = cmap.to_surface(D, tol=1e-6)
        off += int((~ok).sum())
        dots = (X[ok], N[ok])
    else:
        dots = (np.zeros((0, 3)), np.zeros((0, 3)))
    return {"strokes": strokes, "dots": dots, "off_chart": off}


def _region_raster(cmap, region_uv, cell):
    lo, hi = cmap.uv.min(0), cmap.uv.max(0)
    if region_uv is not None:
        r = np.asarray(region_uv, float).ravel()
        lo, hi = np.maximum(lo, r[:2]), np.minimum(hi, r[2:4])
    if np.any(hi <= lo):
        raise ValueError("the dot region does not overlap the mapped surface")
    nx = max(int(math.ceil((hi[0] - lo[0]) / cell)), 1)
    ny = max(int(math.ceil((hi[1] - lo[1]) / cell)), 1)
    xs = lo[0] + (np.arange(nx) + 0.5) * (hi[0] - lo[0]) / nx
    ys = lo[1] + (np.arange(ny) + 0.5) * (hi[1] - lo[1]) / ny
    X, Y = np.meshgrid(xs, ys)
    return (lo[0], lo[1], hi[0], hi[1]), np.c_[X.ravel(), Y.ravel()], (ny, nx)


def dots_on_surface(cmap, spacing: float, region_uv: Optional[Sequence[float]] = None, density=None,
                    count: int = 0, corrected: bool = True, iterations: int = 40, seed: int = 0,
                    max_cells: int = 160000) -> Dict[str, object]:
    """Dots spread over the surface `spacing` mm apart in 3D (see the module text). region_uv: (umin, vmin, umax,
    vmax) or None for the whole chart. density: None (even), a callable f(uv (k, 2)) -> weights >= 0, or a raster
    (rows, cols) over the region (row 0 at vmin). corrected False leaves out the area factor (for comparison).
    Returns {"uv", "X", "N", "requested", "placed", "area_mm2", "iterations"}."""
    if spacing <= 0:
        raise ValueError("spacing must be > 0")
    smin = float(np.min(cmap.scale[cmap.scale > 0]))
    lo, hi = cmap.uv.min(0), cmap.uv.max(0)
    span = (hi - lo) if region_uv is None else np.asarray(region_uv, float).ravel()[2:4] - np.asarray(
        region_uv, float).ravel()[:2]
    # about 10 raster cells across a dot spacing: a coarser raster quantises the Voronoi regions and Lloyd stops on a
    # discrete fixed point well short of the even spread
    cell = max(spacing / smin / 10.0, math.sqrt(max(span[0] * span[1], 1e-12) / max_cells))
    ext, C, shape = _region_raster(cmap, region_uv, cell)
    face, _ = cmap.locate(C)
    on = face >= 0
    J = np.zeros(len(C))
    J[on] = cmap.scale[face[on]] ** 2                       # 3D area per uv area
    cell_area = (ext[2] - ext[0]) / shape[1] * (ext[3] - ext[1]) / shape[0]
    area3 = float(J.sum() * cell_area)
    w = J.copy() if corrected else on.astype(float)
    img = None
    if density is not None:
        if callable(density):
            img = np.asarray(density(C), float).reshape(-1)
        else:
            Dr = np.asarray(density, float)
            ri = np.clip(((C[:, 1] - ext[1]) / (ext[3] - ext[1]) * Dr.shape[0]).astype(int), 0, Dr.shape[0] - 1)
            ci = np.clip(((C[:, 0] - ext[0]) / (ext[2] - ext[0]) * Dr.shape[1]).astype(int), 0, Dr.shape[1] - 1)
            img = Dr[ri, ci]
        img = np.where(np.isfinite(img), np.maximum(img, 0.0), 0.0)
        w = w * img
    if count and count > 0:
        n = int(count)
    else:
        mean = float((J * (img if img is not None else 1.0)).sum() / max(J.sum(), 1e-300))
        n = int(round(area3 * mean / (spacing * spacing * HEX)))
    P, info = weighted_lloyd(w.reshape(shape), ext, n, iterations, seed)
    X, N, ok = cmap.to_surface(P, tol=1e-6)
    return {"uv": P[ok], "X": X[ok], "N": N[ok], "requested": n, "placed": int(ok.sum()), "area_mm2": area3,
            "iterations": info["iterations"]}


def dot_spacing_stats(X: np.ndarray, interior=None) -> Dict[str, float]:
    """3D nearest-neighbour distances of dots: mean, std, coefficient of variation, min, 5th and 95th percentile.
    interior: a mask of the dots to report (e.g. away from the region border)."""
    X = np.asarray(X, float).reshape(-1, 3)
    if len(X) < 2:
        return {"n": len(X)}
    try:
        from scipy.spatial import cKDTree
        d = cKDTree(X).query(X, k=2)[0][:, 1]
    except ImportError:
        d = np.empty(len(X))
        for i in range(0, len(X), 512):
            q = X[i:i + 512]
            D = np.linalg.norm(q[:, None, :] - X[None, :, :], axis=2)
            D[np.arange(len(q)), np.arange(i, i + len(q))] = np.inf
            d[i:i + 512] = D.min(1)
    if interior is not None:
        d = d[np.asarray(interior, bool)]
    return {"n": int(len(d)), "mean": float(d.mean()), "std": float(d.std()), "cv": float(d.std() / d.mean()),
            "min": float(d.min()), "p05": float(np.percentile(d, 5)), "p95": float(np.percentile(d, 95))}


class HeightSkim:
    """Highest surface z over an xy grid (vertices and face centroids of the mesh), for link heights."""

    def __init__(self, V: np.ndarray, F: np.ndarray, cell: float, radius: float = 0.0):
        P = np.concatenate([V, V[F].mean(1)])
        self.lo = P[:, :2].min(0) - cell
        self.cell = float(cell)
        n = np.ceil((P[:, :2].max(0) + cell - self.lo) / cell).astype(int) + 1
        self.Z = np.full((n[0], n[1]), -np.inf)
        ij = np.floor((P[:, :2] - self.lo) / cell).astype(int)
        np.maximum.at(self.Z, (ij[:, 0], ij[:, 1]), P[:, 2])
        k = max(int(math.ceil(radius / cell)), 0) + 1        # grow by the pen holder radius plus one cell
        Z = self.Z.copy()
        for dx in range(-k, k + 1):
            for dy in range(-k, k + 1):
                Z = np.maximum(Z, np.roll(np.roll(self.Z, dx, 0), dy, 1))
        self.Z = Z

    def max_along(self, a, b) -> float:
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.hypot(*(b[:2] - a[:2])))
        n = max(int(L / (self.cell / 2)), 1) + 1
        t = np.linspace(0, 1, n)
        P = a[:2] + t[:, None] * (b[:2] - a[:2])
        ij = np.floor((P - self.lo) / self.cell).astype(int)
        ins = (ij[:, 0] >= 0) & (ij[:, 0] < self.Z.shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < self.Z.shape[1])
        if not ins.any():
            return -np.inf
        return float(self.Z[ij[ins, 0], ij[ins, 1]].max())


@dataclass
class PenReport:
    strokes: int = 0
    dots: int = 0
    draw_mm: float = 0.0
    link_mm: float = 0.0
    raised_links: int = 0


def pen_moves(strokes: List[Tuple[np.ndarray, np.ndarray]], dots: Tuple[np.ndarray, np.ndarray], press: float,
              lift: float, skim: Optional[HeightSkim] = None, clearance_z: float = 0.0,
              start_xy=(0.0, 0.0)) -> Tuple[list, PenReport]:
    """Pen moves (cam.py format) of 3D strokes and dots (see the module text), ordered by nearest ends."""
    rep = PenReport()
    items = []                                     # (points (n,3) pressed, normals, is_dot)
    for X, N in strokes:
        items.append((X - N * press, N, X, False))
    DX, DN = dots
    for x, nrm in zip(np.asarray(DX).reshape(-1, 3), np.asarray(DN).reshape(-1, 3)):
        items.append((x[None] - nrm[None] * press, nrm[None], x[None], True))
    # order: nearest end first (strokes may be reversed); dots are single points
    order, cur = [], np.asarray(start_xy, float)
    left = list(range(len(items)))
    heads = np.array([it[2][0, :2] for it in items]) if items else np.zeros((0, 2))
    tails = np.array([it[2][-1, :2] for it in items]) if items else np.zeros((0, 2))
    alive = np.ones(len(items), bool)
    for _ in range(len(items)):
        dh = np.where(alive, np.linalg.norm(heads - cur, axis=1), np.inf)
        dt = np.where(alive, np.linalg.norm(tails - cur, axis=1), np.inf)
        i = int(np.argmin(np.minimum(dh, dt)))
        rev = dt[i] < dh[i] and not items[i][3]
        alive[i] = False
        order.append((i, rev))
        cur = (heads[i] if rev else tails[i])
    moves = []
    prev_up = None
    prev_n = None
    for i, rev in order:
        Pp, N, X, is_dot = items[i]
        if rev:
            Pp, N, X = Pp[::-1], N[::-1], X[::-1]
        up = X[0] + N[0] * lift
        if prev_up is not None:
            if clearance_z > 0:
                zs, need = clearance_z, clearance_z
            else:
                top = skim.max_along(prev_up, up) if skim is not None else -np.inf
                zs, need = top + lift, top + LINK_MIN * lift
            if need > min(prev_up[2], up[2]) + 1e-9:
                zs = max(zs, prev_up[2], up[2])
                a = np.array([prev_up[0], prev_up[1], zs])
                b = np.array([up[0], up[1], zs])
                moves += [("rapid", a, prev_n), ("rapid", b, N[0])]
                rep.raised_links += 1
                rep.link_mm += float(np.linalg.norm(a - prev_up) + np.linalg.norm(b - a) + np.linalg.norm(up - b))
            else:
                rep.link_mm += float(np.linalg.norm(up - prev_up))
        moves.append(("rapid", up, N[0]))
        moves.append(("plunge", Pp[0], N[0]))
        if is_dot:
            rep.dots += 1
        else:
            rep.strokes += 1
            for p, n in zip(Pp[1:], N[1:]):
                moves.append(("feed", p, n))
            rep.draw_mm += float(np.linalg.norm(np.diff(Pp, axis=0), axis=1).sum())
        end_up = X[-1] + N[-1] * lift
        moves.append(("rapid", end_up, N[-1]))
        prev_up, prev_n = end_up, N[-1]
    return moves, rep
