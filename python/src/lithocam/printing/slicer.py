# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Robot slicer: planar layers, spiral (vase) mode and curved (non-planar) layers with a tilted nozzle.

Coordinates are mm in the part (work) frame, z up, the print bed at z = 0. A print point is the nozzle tip, which
sits on top of the bead it lays: the bead spans [z - h, z].

planar     layers at z = h, 2h, ...; per layer the mesh section, `perimeters` loops inset by half a bead and then a
           bead each, and infill inside them: "lines" (one direction, turned 90 degrees per layer), "grid" (both
           directions every layer), "honeycomb" (a hexagonal tiling) or "none"; the first `solid_bottom` and last
           `solid_top` layers are filled solid (lines at the bead width). The seam of each loop is placed by `seam`
           (back, angle, nearest, random).
spiral     one continuous path with no seam: the outer section at each layer, resampled from a common seam angle,
           blended from the section at z to the one at z + h while z rises by one layer per turn. One planar loop at
           z = h starts it. For one-wall vessels (clay, concrete).
nonplanar  curved top shells for a part that is a height field over the bed (a dome, a relief, a vault): planar
           layers below, then `curved_layers` shells parallel to the top surface z = top(x, y) - j h, j = M-1 .. 0,
           so the last layer follows the surface (the approach of Ahlers et al. 2019, doi 10.1109/coase.2019.8843116,
           written here from the description). The bead under each shell point is the distance to the layer below
           it, between h and 2h in the lowest shell; the flow follows it. The nozzle axis leans toward the surface
           normal, at most `max_tilt_deg` from vertical; a nozzle body (cylinder of `nozzle_body_d` over
           `nozzle_length`, above a cone of `nozzle_tip_d`) is checked against the layers already printed (a height
           map), and the tilt is reduced in steps until it clears; points that collide even vertical are counted.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import geom
from .extrusion import Bead

INFILLS = ("lines", "grid", "honeycomb", "none")
SEAMS = ("back", "angle", "nearest", "random")


@dataclass
class PrintPath:
    points: np.ndarray                    # (n, 3) nozzle tip, mm, work frame
    kind: str                             # perimeter, infill, solid, spiral, shell, gcode feature name
    width: float                          # bead width, mm
    height: object                        # bead height, mm: a float or (n,) per point
    axis: Optional[np.ndarray] = None     # (n, 3) unit tool axis (tip to holder) in the work frame; None = +z
    speed: float = 0.0                    # mm/s; 0 = the job speed
    closed: bool = False
    flow: Optional[np.ndarray] = None     # (n-1,) mm3 per mm of path for each segment; None = from width x height
    continues: bool = False               # printed straight on from the end of the previous path (no stop, no travel)

    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum()) if len(self.points) > 1 else 0.0

    def heights(self) -> np.ndarray:
        h = np.asarray(self.height, dtype=float)
        return np.full(len(self.points), float(h)) if h.ndim == 0 else h


@dataclass
class PrintLayer:
    index: int
    z: float                              # nominal tip height (planar), or the top of the layer (curved)
    paths: List[PrintPath] = field(default_factory=list)


@dataclass
class PrintJob:
    kind: str                             # planar, spiral, nonplanar, gcode
    layers: List[PrintLayer]
    bead: Bead
    speed: float                          # mm/s, print moves
    messages: List[str] = field(default_factory=list)
    meta: Dict[str, object] = field(default_factory=dict)

    def paths(self):
        for L in self.layers:
            for p in L.paths:
                yield L, p

    def stats(self) -> Dict[str, float]:
        n = sum(len(p.points) for _, p in self.paths())
        L = sum(p.length() for _, p in self.paths())
        return {"layers": len(self.layers), "paths": sum(len(l.paths) for l in self.layers), "points": n,
                "extrude_mm": L, "time_s_at_speed": L / self.speed if self.speed > 0 else float("nan"),
                "z_top": max((float(p.points[:, 2].max()) for _, p in self.paths()), default=0.0)}


def _closed(P: np.ndarray) -> np.ndarray:
    return np.vstack([P, P[:1]])


def _section(V, F, z) -> List[np.ndarray]:
    loops = geom.slice_mesh(V, F, z)
    return [geom.simplify(P, 1e-3) for P in loops if abs(geom.area(P)) > 1e-6]


def _layer_paths(region, bead: Bead, z: float, perimeters: int, infill: str, spacing: float, angle: float,
                 seam: str, seam_angle: float, ref, outer_first: bool, solid: bool, step: float):
    """Perimeter loops and infill of one planar layer region (2D) at tip height z."""
    w = bead.width
    paths: List[PrintPath] = []
    loops_by_ring = []
    for k in range(perimeters):
        ring = geom.offset(region, -(w / 2 + k * w))
        if not ring:
            break
        loops_by_ring.append(ring)
    order = loops_by_ring if outer_first else loops_by_ring[::-1]
    for ring in order:
        for P in ring:
            Q = geom.start_at(P, seam, ref, seam_angle)
            Q = _closed(Q)
            if step > 0:
                Q = geom.resample(Q, step)
            paths.append(PrintPath(np.c_[Q, np.full(len(Q), z)], "perimeter", w, bead.height, closed=True))
            ref = Q[-1]
    inner = geom.offset(region, -(perimeters * w)) if perimeters else list(region)
    if inner and (infill != "none" or solid):
        segs: List[np.ndarray] = []
        if solid:
            segs = geom.hatch(inner, w, angle)
            kind = "solid"
        elif infill == "lines":
            segs = geom.hatch(inner, spacing, angle)
            kind = "infill"
        elif infill == "grid":
            segs = geom.hatch(inner, spacing, angle) + geom.hatch(inner, spacing, angle + 90)
            kind = "infill"
        else:
            segs = geom.honeycomb(inner, spacing / math.sqrt(3), 0.0)
            kind = "infill"
        for L in geom.chain(segs, ref, join=1.6 * (w if solid else spacing) if infill != "grid" or solid else 0.0):
            if step > 0:
                L = geom.resample(L, step)
            paths.append(PrintPath(np.c_[L, np.full(len(L), z)], kind, w, bead.height))
            ref = L[-1]
    return paths, ref


def planar(tris: np.ndarray, bead: Bead, speed: float, perimeters: int = 2, infill: str = "lines",
           infill_spacing: float = 0.0, infill_angle: float = 45.0, seam: str = "back", seam_angle: float = 90.0,
           solid_bottom: int = 0, solid_top: int = 0, outer_first: bool = False, step: float = 0.0,
           z_max: Optional[float] = None) -> PrintJob:
    """Planar layers. infill_spacing 0 = solid (the bead width). step > 0 resamples paths (mm)."""
    if infill not in INFILLS:
        raise ValueError("infill must be one of {}".format(INFILLS))
    if seam not in SEAMS:
        raise ValueError("seam must be one of {}".format(SEAMS))
    V, F = geom.weld(tris)
    zmin, zmax = float(V[:, 2].min()), float(V[:, 2].max())
    if z_max is not None:
        zmax = min(zmax, z_max)
    h = bead.height
    spacing = infill_spacing if infill_spacing > 0 else bead.width
    nl = int(math.floor((zmax - zmin) / h + 1e-9))
    layers: List[PrintLayer] = []
    msgs = list(bead.checks())
    ref = None
    for k in range(1, nl + 1):
        z = k * h                                  # tip height above the bed (the part's lowest point)
        region = _section(V, F, zmin + z - h / 2)  # the section in the middle of the bead
        if not region:
            continue
        solid = k <= solid_bottom or k > nl - solid_top
        ang = infill_angle + (90.0 if (k % 2 == 0 and infill == "lines") or (solid and k % 2 == 0) else 0.0)
        paths, ref = _layer_paths(region, bead, z, perimeters, infill, spacing, ang, seam, seam_angle, ref,
                                  outer_first, solid, step)
        if paths:
            layers.append(PrintLayer(len(layers), z, paths))
    if nl * h < zmax - zmin - 1e-6:
        msgs.append("the top {:.2f} mm of the part is below one layer height and is not printed".format(
            zmax - zmin - nl * h))
    return PrintJob("planar", layers, bead, speed, msgs, {"zmin_part": zmin, "infill": infill, "seam": seam,
                                                          "perimeters": perimeters, "spacing": spacing})


def _resample_loop(P: np.ndarray, n: int, seam_angle: float, centre: np.ndarray) -> np.ndarray:
    """n points by arc length along a closed loop, counter-clockwise, from where the ray at seam_angle from the
    centre leaves the loop."""
    if geom.area(P) < 0:
        P = P[::-1]
    a = math.radians(seam_angle)
    d = np.array([math.cos(a), math.sin(a)])
    i = int(np.argmax((P - centre) @ d - 1e-3 * np.abs((P - centre) @ np.array([-d[1], d[0]]))))
    P = np.roll(P, -i, axis=0)
    Q = _closed(P)
    s = geom.arc_param(Q)
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])]


def spiral(tris: np.ndarray, bead: Bead, speed: float, seam_angle: float = 90.0, step: float = 0.0,
           z_max: Optional[float] = None) -> PrintJob:
    """Spiral vase: one planar loop at z = h, then one continuous rising path, one turn per layer."""
    V, F = geom.weld(tris)
    zmin, zmax = float(V[:, 2].min()), float(V[:, 2].max())
    if z_max is not None:
        zmax = min(zmax, z_max)
    h = bead.height
    nl = int(math.floor((zmax - zmin) / h + 1e-9))
    msgs = list(bead.checks())
    loops = []
    zs = []
    for k in range(1, nl + 1):
        sec = _section(V, F, zmin + k * h - h / 2)
        if not sec:
            break
        outer = max(sec, key=lambda P: abs(geom.area(P)))
        if len(sec) > 1 and len(loops) == 0:
            msgs.append("spiral: the section has {} loops; only the largest (the outer wall) is printed".format(
                len(sec)))
        # the wall centre line: half a bead inside the outer surface
        inset = geom.offset([outer], -bead.width / 2)
        if not inset:
            break
        loops.append(max(inset, key=lambda P: abs(geom.area(P))))
        zs.append(k * h)
    if not loops:
        return PrintJob("spiral", [], bead, speed, msgs + ["spiral: the part has no section"], {})
    st = step if step > 0 else max(bead.width / 2, 0.5)
    n = max(24, int(math.ceil(max(geom.perimeter(P) for P in loops) / st)))
    centre = np.mean(np.vstack(loops), axis=0)
    R = [_resample_loop(P, n, seam_angle, centre) for P in loops]
    layers = [PrintLayer(0, zs[0], [PrintPath(np.c_[_closed(R[0]), np.full(n + 1, zs[0])], "spiral", bead.width,
                                              bead.height, closed=True)])]
    s = np.arange(n + 1) / n
    for k in range(len(R) - 1):
        A, B = _closed(R[k]), _closed(R[k + 1])
        P = A * (1 - s)[:, None] + B * s[:, None]
        z = zs[k] + h * s
        layers.append(PrintLayer(k + 1, zs[k + 1], [PrintPath(np.c_[P, z][1:], "spiral", bead.width, bead.height,
                                                              continues=True)]))
    # one continuous path: the turns follow each other with no travel
    return PrintJob("spiral", layers, bead, speed, msgs, {"zmin_part": zmin, "turn_points": n,
                                                          "continuous": True, "seam_angle": seam_angle})


# ---------------------------------------------------------------- curved layers
@dataclass
class Nozzle:
    """Nozzle body for the printed-layer collision check, mm: a cone from the tip (tip_d) to body_d over cone_length,
    then a cylinder of body_d up to `length` from the tip."""
    tip_d: float
    body_d: float
    cone_length: float
    length: float

    def rings(self, n_axial: int = 8, n_ring: int = 12):
        """(distance along the axis, radius) samples and the ring angles."""
        d = np.linspace(0.0, self.length, n_axial)
        r = np.where(d < self.cone_length, self.tip_d / 2 + (self.body_d - self.tip_d) / 2 * d /
                     max(self.cone_length, 1e-9), self.body_d / 2)
        return d, r, np.linspace(0, 2 * math.pi, n_ring, endpoint=False)


def _limit_tilt(n: np.ndarray, max_deg: float) -> np.ndarray:
    """Unit axes within max_deg of +z, leaning toward n."""
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    c = np.clip(n[:, 2], -1, 1)
    ang = np.arccos(c)
    lim = math.radians(max_deg)
    h = np.linalg.norm(n[:, :2], axis=1)
    over = ang > lim
    out = n.copy()
    if over.any():
        out[over, 2] = math.cos(lim)
        out[over, :2] = n[over, :2] / np.maximum(h[over, None], 1e-12) * math.sin(lim)
    return out


def _body_points(tip: np.ndarray, axis: np.ndarray, nozzle: Nozzle, d_min: float) -> np.ndarray:
    d, r, a = nozzle.rings()
    keep = d >= d_min
    d, r = d[keep], r[keep]
    u = np.cross(axis, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(axis, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    ring = np.cos(a)[:, None] * u + np.sin(a)[:, None] * v
    P = tip + d[:, None, None] * axis + r[:, None, None] * ring[None]
    return P.reshape(-1, 3)


def nonplanar(tris: np.ndarray, bead: Bead, speed: float, curved_layers: int = 4, max_tilt_deg: float = 30.0,
              nozzle: Optional[Nozzle] = None, perimeters: int = 1, infill: str = "lines",
              infill_spacing: float = 0.0, infill_angle: float = 45.0, seam: str = "back", grid: float = 0.0,
              step: float = 0.0, clearance: float = 0.2, tilt_steps: int = 4) -> PrintJob:
    """Planar layers below `curved_layers` curved shells that follow the top surface (see the module text)."""
    V, F = geom.weld(tris)
    T = np.asarray(tris, float) - np.array([0, 0, V[:, 2].min()])
    V = V - np.array([0, 0, V[:, 2].min()])
    h, w = bead.height, bead.width
    M = max(1, int(curved_layers))
    msgs = list(bead.checks())
    cell = grid if grid > 0 else max(w / 2, 0.5)
    lo, hi = V[:, :2].min(0) - 2 * cell, V[:, :2].max(0) + 2 * cell
    nx = int(math.ceil((hi[0] - lo[0]) / cell)) + 1
    ny = int(math.ceil((hi[1] - lo[1]) / cell)) + 1
    if nx * ny > 600 * 600:
        cell = max((hi[0] - lo[0]), (hi[1] - lo[1])) / 599
        nx = int(math.ceil((hi[0] - lo[0]) / cell)) + 1
        ny = int(math.ceil((hi[1] - lo[1]) / cell)) + 1
        msgs.append("nonplanar: height-map cell coarsened to {:.2f} mm".format(cell))
    xs = lo[0] + cell * np.arange(nx)
    ys = lo[1] + cell * np.arange(ny)
    top = geom.heightfield(T, xs, ys, top=True)
    bot = geom.heightfield(T, xs, ys, top=False)
    if np.nanmax(np.where(np.isnan(bot), 0, bot)) > h:
        msgs.append("nonplanar: the part is not a height field over the bed (it has undersides above the first "
                    "layer); curved shells follow its top surface only")
    gy, gx = np.gradient(_fill_edges(top), cell, cell)
    Hmax = float(np.nanmax(top))
    st = step if step > 0 else max(min(w / 2, 2.0), 0.5)
    spacing = infill_spacing if infill_spacing > 0 else w
    layers: List[PrintLayer] = []
    printed = np.zeros((ny, nx))                    # height map of what is printed so far
    ref = None
    # planar layers under the shells: layer i exists where top >= i h + M h
    i = 1
    while i * h + M * h <= Hmax + 1e-9:
        region = _section(V, F, i * h + M * h - 1e-6)
        if not region:
            break
        ang = infill_angle + (90.0 if i % 2 == 0 and infill == "lines" else 0.0)
        paths, ref = _layer_paths(region, bead, i * h, perimeters, infill, spacing, ang, seam, 90.0, ref, False,
                                  False, st)
        layers.append(PrintLayer(len(layers), i * h, paths))
        for p in paths:
            _stamp(printed, xs, ys, p.points, w)
        i += 1
    n_planar = len(layers)
    tilt_hist = []
    hits = 0
    reduced = 0
    thick_max = 0.0
    if nozzle is None:
        nozzle = Nozzle(bead.nozzle, bead.nozzle * 3, bead.nozzle * 2, bead.nozzle * 12)
    for j in range(M - 1, -1, -1):
        region = _section(V, F, (j + 1) * h - 1e-6)
        if not region:
            continue
        ang = infill_angle + (90.0 if j % 2 == 0 and infill == "lines" else 0.0)
        flat, ref = _layer_paths(region, bead, 0.0, perimeters, infill, spacing, ang, seam, 90.0, ref, False,
                                 False, st)
        shell_paths = []
        for p in flat:
            xy = p.points[:, :2]
            t = geom.sample_grid(top, xs, ys, xy)
            ok = ~np.isnan(t)
            if not ok.all():
                xy, t = xy[ok], t[ok]
            if len(xy) < 2:
                continue
            z = t - j * h
            # bead under each point: the layer below is shell j+1 where it exists, else the planar layers
            n_pl = np.maximum(np.floor((t - M * h) / h + 1e-9), 0) * h
            below = np.where(t >= (j + 2) * h - 1e-9, t - (j + 1) * h, n_pl)
            below = np.minimum(below, z - 1e-6)
            hh = z - below
            thick_max = max(thick_max, float(hh.max()))
            nx_ = -geom.sample_grid(gx, xs, ys, xy)
            ny_ = -geom.sample_grid(gy, xs, ys, xy)
            nrm = np.c_[nx_, ny_, np.ones(len(xy))]
            nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
            if len(nrm) > 4:                   # the normal averaged over +-2 points: the height-map cells show
                ker = np.ones(5) / 5.0         # in the gradient otherwise
                pad = np.pad(nrm, ((2, 2), (0, 0)), mode="wrap" if p.closed else "edge")
                nrm = np.stack([np.convolve(pad[:, c], ker, mode="valid") for c in range(3)], 1)
            axis = _limit_tilt(nrm, max_tilt_deg)
            pts = np.c_[xy, z]
            full = axis.copy()
            scale = np.ones(len(pts))
            zax = np.array([0, 0, 1.0])
            for k in range(len(pts)):
                a = full[k]
                good = False
                for s in np.linspace(1.0, 0.0, tilt_steps + 1):
                    cand = a * s + zax * (1 - s)
                    cand /= np.linalg.norm(cand)
                    B = _body_points(pts[k], cand, nozzle, max(hh[k], h))
                    zb = geom.sample_grid(printed, xs, ys, B[:, :2])
                    if np.all(np.isnan(zb) | (B[:, 2] >= zb + clearance)):
                        scale[k] = s
                        good = True
                        if s < 1.0:
                            reduced += 1
                        break
                if not good:
                    scale[k] = 0.0
                    hits += 1
            # the least lean of the neighbours: the axis changes smoothly along the path (a lean reduced at one
            # point only would make the wrist swing back and forth)
            win = 4
            scale = np.array([scale[max(0, k - win):k + win + 1].min() for k in range(len(scale))])
            axis = full * scale[:, None] + zax * (1 - scale[:, None])
            axis /= np.linalg.norm(axis, axis=1, keepdims=True)
            tilt_hist.append(np.degrees(np.arccos(np.clip(axis[:, 2], -1, 1))))
            pp = PrintPath(pts, "shell", w, hh, axis=axis, closed=p.closed)
            shell_paths.append(pp)
            _stamp(printed, xs, ys, pts, w)
        layers.append(PrintLayer(len(layers), float(np.max([p.points[:, 2].max() for p in shell_paths]))
                                 if shell_paths else 0.0, shell_paths))
    tilts = np.concatenate(tilt_hist) if tilt_hist else np.zeros(0)
    if thick_max > 2 * h + 1e-6:
        msgs.append("nonplanar: a shell bead is {:.2f} mm thick (more than two layers)".format(thick_max))
    meta = {"planar_layers": n_planar, "curved_layers": M, "max_tilt_used_deg": float(tilts.max()) if len(tilts)
            else 0.0, "mean_tilt_deg": float(tilts.mean()) if len(tilts) else 0.0, "tilt_reduced_points": reduced,
            "nozzle_collisions": hits, "max_bead_height_mm": thick_max, "grid_mm": cell,
            "nozzle": {"tip_d": nozzle.tip_d, "body_d": nozzle.body_d, "cone_length": nozzle.cone_length,
                       "length": nozzle.length}}
    if hits:
        msgs.append("nonplanar: {} shell points: the nozzle meets the printed layers even when vertical".format(hits))
    return PrintJob("nonplanar", layers, bead, speed, msgs, meta)


def _fill_edges(Z: np.ndarray, iters: int = 4) -> np.ndarray:
    """The height map with the cells next to the part filled from their valid neighbours (edge extension), so the
    gradient at the rim is the surface's, not a step down to the bed; cells further out are 0."""
    Z = Z.copy()
    for _ in range(iters):
        nan = np.isnan(Z)
        if not nan.any():
            break
        P = np.pad(Z, 1, constant_values=np.nan)
        nb = np.stack([P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:]])
        cnt = (~np.isnan(nb)).sum(0)
        fill = np.where(cnt > 0, np.nansum(nb, axis=0) / np.maximum(cnt, 1), np.nan)
        Z = np.where(nan & ~np.isnan(fill), fill, Z)
    return np.where(np.isnan(Z), 0.0, Z)


def _stamp(Hm: np.ndarray, xs, ys, pts: np.ndarray, w: float) -> None:
    """Raise the printed height map to the tip height under a bead of width w along the points."""
    cell = xs[1] - xs[0]
    r = max(1, int(math.ceil(w / 2 / cell)))
    ii = np.clip(np.round((pts[:, 0] - xs[0]) / cell).astype(int), 0, len(xs) - 1)
    jj = np.clip(np.round((pts[:, 1] - ys[0]) / cell).astype(int), 0, len(ys) - 1)
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if (di * di + dj * dj) * cell * cell > (w / 2 + cell) ** 2:
                continue
            a = np.clip(ii + di, 0, len(xs) - 1)
            b = np.clip(jj + dj, 0, len(ys) - 1)
            np.maximum.at(Hm, (b, a), pts[:, 2])
