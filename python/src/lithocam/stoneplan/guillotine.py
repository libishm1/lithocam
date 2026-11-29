# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
# Sources: Frahan.StonePack.Core/Masonry/Quarry/GeoPack/StagedGuillotinePacker.cs and the author's numpy twin
# pyfrahan/pack_guillotine.py (FractureBoundedSlabs + PackStagedGuillotine ports).
"""Fracture-following staged guillotine block sequencing for a diamond-wire saw.

The bench is first cut into closed slabs whose top and bottom ARE the mapped fracture (bedding) surfaces: a joint is
a free cut, the saw never crosses it. Each slab is then packed with full-span (guillotine) wire cuts in the saw's
order: stage 1 horizontal bed cuts along z, stage 2 strip cuts along y within a bed, stage 3 block cross-cuts along x
within a strip. Full-span cuts per stage make the layout guillotine-separable by construction (separable fraction
1.0; Lean lean/Lithocam/Guillotine.lean models such a layout as a GuillotineTree). Best of the 6 axis-role
orientations x phase {0, half step} per axis by recovered volume. Each stage takes the largest marketable size that
fits from a per-axis ladder {1, 2/3, 1/2, 1/3} of the block dimension.

Kerf: the cut advance is size + kerf, every block is inset by kerf / 2, so neighbours share one kerf-wide saw gap.
Clearance clr grows each block on all sides before the inside test (a position uncertainty margin).

Fracture following is stepped: positions are a regular staged grid inside each slab's box; a block that would
straddle the wavy slab boundary fails the inside test (centre + 8 grown corners, parity ray cast against the closed
slab mesh), so the surviving blocks form a stepped stack that hugs the bed.

Scores: separable fraction (Gilmore and Gomory 1965, doi:10.1287/opre.13.1.94, guillotine cutting), cutting-face
area A_cut (the I11 numerator of Jalalian et al. 2023, doi:10.1038/s41598-023-49633-w) and the plan-view saw passes.

Units: any consistent length unit. The defaults of min_slab_thickness and plane_tol are in mm; pass metre values when
working in metres (the Frahan defaults were 0.03 m and 1e-4 m).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

Box = Tuple[float, float, float, float, float, float]   # (minx, miny, minz, maxx, maxy, maxz)

_EPS = 1e-9
DIM_FACTORS = (1.0, 0.6667, 0.5, 0.3333)


def size_set(d: float, factors: Sequence[float] = DIM_FACTORS) -> List[float]:
    """The marketable size ladder of one axis, largest first."""
    return [d * f for f in factors]


class MeshInside:
    """Closed triangle mesh (T x 3 x 3) with a batched parity point-in-mesh test along +z."""

    def __init__(self, tri_verts):
        self.tri = np.asarray(tri_verts, dtype=np.float64).reshape(-1, 3, 3)
        a, b, c = self.tri[:, 0], self.tri[:, 1], self.tri[:, 2]
        self.ax, self.ay, self.az = a[:, 0], a[:, 1], a[:, 2]
        self.e1x, self.e1y, self.e1z = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1], b[:, 2] - a[:, 2]
        self.e2x, self.e2y, self.e2z = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1], c[:, 2] - a[:, 2]
        self.det = self.e1x * self.e2y - self.e1y * self.e2x
        t = self.tri
        self.bb = (float(t[:, :, 0].min()), float(t[:, :, 1].min()), float(t[:, :, 2].min()),
                   float(t[:, :, 0].max()), float(t[:, :, 1].max()), float(t[:, :, 2].max()))

    def _uv(self, px, py, tol):
        rx = px - self.ax[None, :]
        ry = py - self.ay[None, :]
        det = self.det[None, :]
        safe = np.abs(det) > 1e-15
        detf = np.where(safe, det, 1.0)
        u = (rx * self.e2y[None, :] - ry * self.e2x[None, :]) / detf
        v = (self.e1x[None, :] * ry - self.e1y[None, :] * rx) / detf
        hit = safe & (u >= -tol) & (v >= -tol) & (u + v <= 1.0 + tol)
        z = self.az[None, :] + u * self.e1z[None, :] + v * self.e2z[None, :]
        return hit, z

    def contains(self, pts, tol: float = 1e-9) -> np.ndarray:
        """pts (P x 3) -> bool (P): an odd number of distinct crossing heights above the point = inside. Crossings at
        the same height (a ray through a shared edge or vertex of the surface) count once; the pyfrahan twin counted
        each triangle, which rejects points whose ray meets a mesh edge."""
        pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        hit, z = self._uv(pts[:, 0][:, None], pts[:, 1][:, None], tol)
        zz = np.sort(np.where(hit & (z > pts[:, 2][:, None] + tol), z, np.inf), axis=1)
        fin = np.isfinite(zz)
        with np.errstate(invalid="ignore"):
            new = fin & np.concatenate([fin[:, :1], np.diff(zz, axis=1) > max(tol, 1e-9)], axis=1)
        return (new.sum(axis=1) % 2) == 1


def block_inside(mesh: MeshInside, box: Box, clr: float) -> bool:
    """The block grown by clr on every side lies inside the closed slab: centre + 8 grown corners."""
    c = (0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5]))
    pts = [c] + [(x, y, z) for x in (box[0] - clr, box[3] + clr) for y in (box[1] - clr, box[4] + clr)
                 for z in (box[2] - clr, box[5] + clr)]
    return bool(np.all(mesh.contains(np.asarray(pts))))


def volume_of(boxes: Sequence[Box]) -> float:
    return float(sum((b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2]) for b in boxes))


def _staged_pass(mesh, bb: Box, Xs, Ys, Zs, kerf, clr, ox, oy, oz) -> List[Box]:
    out: List[Box] = []
    zmin, zmax = bb[2] + oz, bb[5]
    ymin, ymax = bb[1] + oy, bb[4]
    xmin, xmax = bb[0] + ox, bb[3]
    minZ, minY, minX = Zs[-1], Ys[-1], Xs[-1]
    z = zmin
    while z + minZ + kerf <= zmax + _EPS:
        hz = next((s for s in Zs if z + s + kerf <= zmax + _EPS), 0.0)
        if hz == 0.0:
            z += minZ + kerf
            continue
        y = ymin
        while y + minY + kerf <= ymax + _EPS:
            wy = next((s for s in Ys if y + s + kerf <= ymax + _EPS), 0.0)
            if wy == 0.0:
                y += minY + kerf
                continue
            x = xmin
            while x + minX + kerf <= xmax + _EPS:
                placed = False
                for lx in Xs:
                    if x + lx + kerf > xmax + _EPS:
                        continue
                    h = kerf * 0.5
                    box = (x + h, y + h, z + h, x + h + lx, y + h + wy, z + h + hz)
                    if block_inside(mesh, box, clr):
                        out.append(box)
                        x += lx + kerf
                        placed = True
                        break
                if not placed:
                    x += minX + kerf
            y += wy + kerf
        z += hz + kerf
    return out


def pack_staged_guillotine(mesh: MeshInside, bb: Box, Lx: float, Ly: float, Lz: float, kerf: float, clr: float,
                           factors: Sequence[float] = DIM_FACTORS) -> Tuple[List[Box], str]:
    """Best of 6 axis-role orientations x phase {0, half step} per axis; keeps the largest recovered volume (first
    of equals). Returns (blocks, description)."""
    ss = lambda d: size_set(d, factors)  # noqa: E731
    sets = [(ss(Lx), ss(Ly), ss(Lz), "XYZ"), (ss(Lx), ss(Lz), ss(Ly), "XZY"), (ss(Ly), ss(Lx), ss(Lz), "YXZ"),
            (ss(Ly), ss(Lz), ss(Lx), "YZX"), (ss(Lz), ss(Lx), ss(Ly), "ZXY"), (ss(Lz), ss(Ly), ss(Lx), "ZYX")]
    best, best_v, best_nm = None, -1.0, "none"
    for X, Y, Z, nm in sets:
        for fx in (0.0, (X[0] + kerf) * 0.5):
            for fy in (0.0, (Y[0] + kerf) * 0.5):
                for fz in (0.0, (Z[0] + kerf) * 0.5):
                    cand = _staged_pass(mesh, bb, X, Y, Z, kerf, clr, fx, fy, fz)
                    v = volume_of(cand)
                    if v > best_v:
                        best, best_v, best_nm = cand, v, nm
    boxes = best or []
    return boxes, "staged-guillotine %d blk (orient %s)" % (len(boxes), best_nm)


def _count_separable(g: List[Box], eps: float) -> int:
    if len(g) <= 1:
        return len(g)
    for ax in range(3):
        for c in sorted(b[ax + 3] for b in g):
            lo, hi, straddle = [], [], False
            for b in g:
                if b[ax + 3] <= c + eps:
                    lo.append(b)
                elif b[ax] >= c - eps:
                    hi.append(b)
                else:
                    straddle = True
                    break
            if straddle or not lo or not hi:
                continue
            return _count_separable(lo, eps) + _count_separable(hi, eps)
    return 0


def guillotine_separable_fraction(boxes: Sequence[Box], eps: float = 1e-6) -> float:
    """Share of blocks isolable by a sequence of full-span axis cuts (1.0 for a guillotine layout)."""
    if boxes is None or len(boxes) <= 1:
        return 1.0
    return _count_separable(list(boxes), eps) / len(boxes)


def cut_face_area(boxes: Sequence[Box], kerf: float, tol: float = 0.1, plane_decimals: int = 0
                  ) -> Tuple[float, int]:
    """A_cut: every block face counts half its area; a face with no neighbour face within kerf + tol counts the other
    half too. Returns (A_cut, number of distinct cut planes, plane coordinates rounded to plane_decimals)."""
    acut = 0.0
    planes = set()
    n = len(boxes)
    for i, b in enumerate(boxes):
        dx, dy, dz = b[3] - b[0], b[4] - b[1], b[5] - b[2]
        for fax, coord, area, is_max in ((0, b[0], dy * dz, False), (0, b[3], dy * dz, True),
                                         (1, b[1], dx * dz, False), (1, b[4], dx * dz, True),
                                         (2, b[2], dx * dy, False), (2, b[5], dx * dy, True)):
            acut += 0.5 * area
            shared = False
            for j in range(n):
                if j == i:
                    continue
                o = boxes[j]
                oc = o[fax] if is_max else o[fax + 3]
                if abs(oc - coord) > kerf + tol:
                    continue
                if all(min(b[a + 3], o[a + 3]) - max(b[a], o[a]) > tol for a in range(3) if a != fax):
                    shared = True
                    break
            if not shared:
                acut += 0.5 * area
            planes.add((fax, round(coord, plane_decimals)))
    return acut, len(planes)


def saw_pass_lines(boxes: Sequence[Box], kerf: float, decimals: int = 3):
    """Plan-view saw passes: (x_cuts, y_cuts), each a list of (coord, lo, hi) full-span centre lines at the block
    faces +- kerf / 2. Horizontal lifts are the slab boundaries and bed cuts (not listed)."""
    if not boxes:
        return [], []
    xc, yc = {}, {}

    def add(d, coord, lo, hi):
        c = round(coord, decimals)
        if c in d:
            d[c] = (min(d[c][0], lo), max(d[c][1], hi))
        else:
            d[c] = (lo, hi)

    h = kerf * 0.5
    for b in boxes:
        add(xc, b[0] - h, b[1] - h, b[4] + h)
        add(xc, b[3] + h, b[1] - h, b[4] + h)
        add(yc, b[1] - h, b[0] - h, b[3] + h)
        add(yc, b[4] + h, b[0] - h, b[3] + h)
    return ([(c, lo, hi) for c, (lo, hi) in sorted(xc.items())],
            [(c, lo, hi) for c, (lo, hi) in sorted(yc.items())])


# ------------------------------------------------------------------ fracture-bounded slabs
def sample_surface_z(surf: MeshInside, gx, gy, zmid: float) -> np.ndarray:
    """Height of a single-valued surface at (gx, gy): the highest ray hit, nearest-vertex fallback."""
    px, py = np.asarray(gx, dtype=float), np.asarray(gy, dtype=float)
    out = np.full(px.shape[0], zmid)
    hit, z = surf._uv(px[:, None], py[:, None], 1e-9)
    any_hit = hit.any(1)
    zv = np.where(hit, z, -np.inf).max(1)
    out[any_hit] = zv[any_hit]
    miss = np.nonzero(~any_hit)[0]
    if len(miss):
        vx, vy, vz = (surf.tri[:, :, k].ravel() for k in range(3))
        for i in miss:
            out[i] = vz[int(np.argmin((vx - px[i]) ** 2 + (vy - py[i]) ** 2))]
    return out


def _stitch_slab(A, B, xmin, ymin, ex, ey, Nx, Ny, min_thickness):
    verts, ti, bi = [], np.zeros((Nx, Ny), dtype=np.int64), np.zeros((Nx, Ny), dtype=np.int64)
    thk = 0.0
    for i in range(Nx):
        for j in range(Ny):
            gx, gy = xmin + ex * i / (Nx - 1), ymin + ey * j / (Ny - 1)
            zt, zb = A[i, j], B[i, j]
            if zt < zb + min_thickness:                       # never invert a slab
                zt = zb + min_thickness
            ti[i, j] = len(verts)
            verts.append((gx, gy, zt))
            bi[i, j] = len(verts)
            verts.append((gx, gy, zb))
            thk += zt - zb
    V = np.asarray(verts)
    q = []
    for i in range(Nx - 1):
        for j in range(Ny - 1):
            q.append((ti[i, j], ti[i + 1, j], ti[i + 1, j + 1], ti[i, j + 1]))
            q.append((bi[i, j], bi[i, j + 1], bi[i + 1, j + 1], bi[i + 1, j]))
    for i in range(Nx - 1):
        q.append((ti[i, 0], bi[i, 0], bi[i + 1, 0], ti[i + 1, 0]))
        q.append((ti[i, Ny - 1], ti[i + 1, Ny - 1], bi[i + 1, Ny - 1], bi[i, Ny - 1]))
    for j in range(Ny - 1):
        q.append((ti[0, j], ti[0, j + 1], bi[0, j + 1], bi[0, j]))
        q.append((ti[Nx - 1, j], bi[Nx - 1, j], bi[Nx - 1, j + 1], ti[Nx - 1, j + 1]))
    tris = [(a, b, c) for a, b, c, d in q] + [(a, c, d) for a, b, c, d in q]
    return V[np.asarray(tris)], thk / (Nx * Ny)


@dataclass
class FractureSlab:
    mesh: MeshInside
    bbox: Box
    mean_thickness: float
    label: str


def fracture_bounded_slabs(bench: Box, surfaces: Optional[Sequence] = None, grid_res: int = 26,
                           keepout: float = 0.0, min_thickness: float = 30.0) -> List[FractureSlab]:
    """Cut the bench into closed slabs between consecutive fracture surfaces (single-valued height fields given as
    triangles T x 3 x 3), sorted shallow to deep. keepout pulls each bed inward (a fracture-zone margin). No surfaces:
    one slab = the bench box."""
    xmin, ymin, zbot, xmax, ymax, ztop = bench
    ex, ey = xmax - xmin, ymax - ymin
    if ex <= 0 or ey <= 0 or ztop - zbot <= 0:
        return []
    g = max(6, min(120, int(grid_res)))
    Nx = g if ex >= ey else max(4, int(round(g * ex / ey)))
    Ny = g if ey >= ex else max(4, int(round(g * ey / ex)))
    GX, GY = np.meshgrid(np.linspace(xmin, xmax, Nx), np.linspace(ymin, ymax, Ny), indexing="ij")
    zmid = 0.5 * (ztop + zbot)
    fields = []
    for s in surfaces or []:
        m = s if isinstance(s, MeshInside) else MeshInside(s)
        z = sample_surface_z(m, GX.ravel(), GY.ravel(), zmid).reshape(Nx, Ny)
        fields.append((z, float(z.mean())))
    fields.sort(key=lambda f: f[1], reverse=True)
    bounds = [np.full((Nx, Ny), ztop)] + [f[0].copy() for f in fields] + [np.full((Nx, Ny), zbot)]
    out = []
    for k in range(len(bounds) - 1):
        A, B = bounds[k].copy(), bounds[k + 1].copy()
        if k > 0:
            A -= keepout
        if k < len(bounds) - 2:
            B += keepout
        tv, thk = _stitch_slab(A, B, xmin, ymin, ex, ey, Nx, Ny, min_thickness)
        m = MeshInside(tv)
        out.append(FractureSlab(m, m.bb, thk, "slab%d" % k))
    return out


def plane_surface(bench: Box, z0: float, dip_deg: float = 0.0, dipdir_deg: float = 0.0, grid: int = 8):
    """A planar bed through (bench centre x, y, z0) with a dip and dip direction, as triangles over the bench plan
    (a synthetic or mapped bedding plane for fracture_bounded_slabs)."""
    xmin, ymin, _, xmax, ymax, _ = bench
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    t = math.tan(math.radians(dip_deg))
    a = math.radians(dipdir_deg)
    xs, ys = np.linspace(xmin, xmax, grid), np.linspace(ymin, ymax, grid)
    Z = lambda x, y: z0 - t * ((x - cx) * math.sin(a) + (y - cy) * math.cos(a))  # noqa: E731
    tris = []
    for i in range(grid - 1):
        for j in range(grid - 1):
            p = [(xs[i], ys[j]), (xs[i + 1], ys[j]), (xs[i + 1], ys[j + 1]), (xs[i], ys[j + 1])]
            P = [(x, y, Z(x, y)) for x, y in p]
            tris += [(P[0], P[1], P[2]), (P[0], P[2], P[3])]
    return np.asarray(tris)


@dataclass
class GuillotinePlan:
    blocks: List[Box]
    bin_index: List[int]
    slab_blocks: List[List[Box]]
    slabs: List[FractureSlab]
    slab_desc: List[str]
    separable_fraction: List[float]
    cut_area: float
    cut_planes: int
    recovered_volume: float
    tested_volume: float
    kerf: float
    block_volume: float

    @property
    def block_count(self) -> int:
        return len(self.blocks)

    @property
    def recovery_fraction(self) -> float:
        return self.recovered_volume / self.tested_volume if self.tested_volume > 0 else 0.0

    @property
    def min_separable_fraction(self) -> float:
        return min(self.separable_fraction) if self.separable_fraction else 1.0

    def saw_passes(self):
        """Per slab: (x_cuts, y_cuts) of saw_pass_lines."""
        return [saw_pass_lines(b, self.kerf) for b in self.slab_blocks]


def pack_guillotine(bench: Box, surfaces: Optional[Sequence], Lx: float, Ly: float, Lz: float, kerf: float,
                    clearance: float = 0.0, keepout: float = 0.0, slab_grid_res: int = 26,
                    factors: Sequence[float] = DIM_FACTORS, prebuilt_slabs: Optional[Sequence] = None,
                    min_slab_thickness: float = 30.0, plane_tol: float = 0.1, plane_decimals: int = 0) -> GuillotinePlan:
    """Fracture-bounded slabs, then the staged guillotine in each. prebuilt_slabs: closed meshes used as the slabs."""
    if min(Lx, Ly, Lz) <= 0:
        raise ValueError("block dimensions must be > 0")
    if kerf < 0 or clearance < 0:
        raise ValueError("kerf and clearance must be >= 0")
    if prebuilt_slabs is not None:
        slabs = []
        for i, m in enumerate(prebuilt_slabs):
            m = m if isinstance(m, MeshInside) else MeshInside(m)
            slabs.append(FractureSlab(m, m.bb, 0.0, "slab%d" % i))
    else:
        slabs = fracture_bounded_slabs(bench, surfaces, slab_grid_res, keepout, min_slab_thickness)
    blocks, bins, per, desc, sep = [], [], [], [], []
    acut, planes = 0.0, 0
    for si, s in enumerate(slabs):
        bx, d = pack_staged_guillotine(s.mesh, s.bbox, Lx, Ly, Lz, kerf, clearance, factors)
        a, p = cut_face_area(bx, kerf, plane_tol, plane_decimals)
        acut += a
        planes += p
        sep.append(guillotine_separable_fraction(bx))
        blocks += bx
        bins += [si] * len(bx)
        per.append(bx)
        desc.append(d)
    xmin, ymin, zbot, xmax, ymax, ztop = bench
    return GuillotinePlan(blocks, bins, per, slabs, desc, sep, acut, planes, volume_of(blocks),
                          (xmax - xmin) * (ymax - ymin) * (ztop - zbot), kerf, Lx * Ly * Lz)


def analytic_grid_count(bench: Box, Lx: float, Ly: float, Lz: float, kerf: float) -> int:
    """Primary-block count on a fracture-free box: max over the 6 orientations of floor(span / (size + kerf)) per
    axis. The fracture-free pack must reproduce it when the bench is an exact multiple."""
    W, H, D = bench[3] - bench[0], bench[4] - bench[1], bench[5] - bench[2]
    nfit = lambda s, b: int(math.floor((s + _EPS) / (b + kerf)))  # noqa: E731
    return max(nfit(W, a) * nfit(H, b) * nfit(D, c) for a, b, c in
               ((Lx, Ly, Lz), (Lx, Lz, Ly), (Ly, Lx, Lz), (Ly, Lz, Lx), (Lz, Lx, Ly), (Lz, Ly, Lx)))
