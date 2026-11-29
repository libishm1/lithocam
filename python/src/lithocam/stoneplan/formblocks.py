# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
# Sources: Frahan.StonePack.Core/Fabrication/StaggeredBlockLayout.cs 38-111 (running-bond cells) and the interior-skip
# decomposition of Frahan examples/15_statue_to_blocks (README "Interior-skip optimization"), with manifold3d
# (Apache-2.0) in place of the CGAL boolean Frahan used.
"""A closed form cut into blocks on a grid or in running bond (numpy; manifold3d for the boundary blocks).

    lay = form_to_blocks(V, F, layout="grid", size=(500, 500, 500))
    lay = form_to_blocks(V, F, layout="running_bond", course_height=300, block_length=600)
    lay.counts, lay.relative_error          # interior / boundary / empty cells; |sum of blocks - form| / form

Cells: `grid` tiles the form's bounding box from its low corner with blocks of `size`; `running_bond` (Frahan
StaggeredBlockLayout) stacks courses of `course_height` along `up_axis` (bottom first), tiles the larger of the
other two axes with `block_length`, every odd course shifted by `stagger` x block_length so the joints break, and
the third axis spans the full depth (one wythe) unless `depth_length` is given (an addition: the depth is then
tiled from the low side).

Each cell is classified exactly: a cell that no triangle of the form meets (13-axis separating-axis test,
lithocam.stoneplan.blockcut) is interior when its centre lies inside the form (ray parity) and empty otherwise;
an interior cell is emitted as its box with no boolean (Frahan ex15 tested "no surface vertex in the cell and all
corners and the centre inside", which can miss an edge that crosses a cell without a vertex in it). A cell that
the surface meets is intersected with the form by manifold3d; a result of no volume is dropped. The block volumes
then sum to the form's volume; `relative_error` states by how much they do not.

Kerf is not applied here (as in Frahan ex15, it belongs to the cut and pack stage). Units: the form's (mm).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .blockcut import _sat_pairs


@dataclass
class Cell:
    course: int
    index: int
    lo: np.ndarray
    hi: np.ndarray

    @property
    def size(self) -> np.ndarray:
        return self.hi - self.lo


def staggered_cells(lo, hi, course_height: float, block_length: float, stagger: float = 0.5, up_axis: int = 2,
                    depth_length: Optional[float] = None) -> List[Cell]:
    """Port of StaggeredBlockLayout.Build: running-bond cells over the box [lo, hi]."""
    if course_height <= 0:
        raise ValueError("course_height must be > 0")
    if block_length <= 0:
        raise ValueError("block_length must be > 0")
    if up_axis not in (0, 1, 2):
        raise ValueError("up_axis must be 0, 1 or 2")
    stagger = max(0.0, stagger)
    lo, hi = np.minimum(lo, hi).astype(float), np.maximum(lo, hi).astype(float)
    a0, a1 = (up_axis + 1) % 3, (up_axis + 2) % 3
    bond, depth = (a0, a1) if hi[a0] - lo[a0] >= hi[a1] - lo[a1] else (a1, a0)
    eps = 1e-9 * max(float(np.max(hi - lo)), 1e-300)
    n_courses = max(1, int(math.ceil((hi[up_axis] - lo[up_axis]) / course_height - 1e-9)))
    if depth_length:
        dz = np.arange(lo[depth], hi[depth] - eps, depth_length)
        depths = [(float(z), float(min(hi[depth], z + depth_length))) for z in dz]
    else:
        depths = [(float(lo[depth]), float(hi[depth]))]
    cells = []
    for c in range(n_courses):
        u0 = lo[up_axis] + c * course_height
        u1 = min(hi[up_axis], u0 + course_height)
        if u1 - u0 <= eps:
            continue
        off = stagger * block_length if c % 2 == 1 else 0.0
        x = lo[bond] - off
        idx = 0
        while x < hi[bond] - eps:
            b0, b1 = max(lo[bond], x), min(hi[bond], x + block_length)
            x += block_length
            if b1 - b0 <= eps:
                continue
            for d0, d1 in depths:
                a, b = np.zeros(3), np.zeros(3)
                a[up_axis], b[up_axis] = u0, u1
                a[bond], b[bond] = b0, b1
                a[depth], b[depth] = d0, d1
                cells.append(Cell(c, idx, a, b))
                idx += 1
    return cells


def grid_cells(lo, hi, size: Sequence[float]) -> List[Cell]:
    """Axis-aligned grid from the low corner; cells at the high side are cut to the box. `course` = the index along z."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    s = np.asarray(size, float)
    if np.any(s <= 0):
        raise ValueError("block sizes must be > 0")
    n = np.maximum(1, np.ceil((hi - lo) / s - 1e-9).astype(int))
    cells = []
    for k in range(n[2]):
        idx = 0
        for j in range(n[1]):
            for i in range(n[0]):
                a = lo + np.array([i, j, k]) * s
                b = np.minimum(hi, a + s)
                cells.append(Cell(int(k), idx, a, b))
                idx += 1
    return cells


@dataclass
class Block:
    cell: Cell
    kind: str                              # interior | boundary
    volume: float
    V: Optional[np.ndarray] = None
    F: Optional[np.ndarray] = None


@dataclass
class BlockLayout:
    blocks: List[Block]
    form_volume: float
    layout: str
    cells: int
    counts: Dict[str, int]
    booleans: int
    time_s: float
    notes: List[str] = field(default_factory=list)

    @property
    def blocks_volume(self) -> float:
        return float(sum(b.volume for b in self.blocks))

    @property
    def relative_error(self) -> float:
        return abs(self.blocks_volume - self.form_volume) / self.form_volume if self.form_volume > 0 else 0.0


def _crossings(V, F, O, d):
    """Number of mesh crossings of each ray O + t d, t > 0 (Moller-Trumbore, all triangles)."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = B - A, C - A
    p = np.cross(d, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-300
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    out = np.zeros(len(O), np.int64)
    for s in range(0, len(O), 64):
        o = O[s:s + 64, None, :]
        t_ = o - A[None]
        u = (t_ * p[None]).sum(-1) * inv
        q = np.cross(t_, e1[None])
        v = (q @ d) * inv
        t = (e2[None] * q).sum(-1) * inv
        out[s:s + 64] = (ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)).sum(1)
    return out


def _touched(cells: List[Cell], tri: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Per cell: does any triangle meet the box (touching counts)."""
    tmin, tmax = tri.min(1), tri.max(1)
    hit = np.zeros(len(cells), bool)
    I3 = np.eye(3)
    for s in range(0, len(cells), chunk):
        cs = cells[s:s + chunk]
        lo = np.array([c.lo for c in cs])
        hi = np.array([c.hi for c in cs])
        ov = np.all((lo[:, None, :] <= tmax[None]) & (hi[:, None, :] >= tmin[None]), axis=2)
        bi, ti = np.nonzero(ov)
        if not len(bi):
            continue
        cen = 0.5 * (lo + hi)
        hs = 0.5 * (hi - lo)
        meet = np.zeros(len(bi), bool)
        # the SAT takes one set of half sizes: run it per distinct cell size (cells at the box edge are cut short)
        sizes, sinv = np.unique(np.round(hs[bi], 12), axis=0, return_inverse=True)
        sinv = sinv.reshape(-1)
        for k, h in enumerate(sizes):
            sel = np.nonzero(sinv == k)[0]
            meet[sel] = _sat_pairs(cen[bi[sel]], I3[0], I3[1], I3[2], tuple(h), tri[ti[sel]])
        np.logical_or.at(hit, s + bi, meet)
    return hit


def form_to_blocks(V, F, layout: str = "grid", size: Optional[Sequence[float]] = None,
                   course_height: Optional[float] = None, block_length: Optional[float] = None, stagger: float = 0.5,
                   up_axis: int = 2, depth_length: Optional[float] = None, keep_meshes: bool = True) -> BlockLayout:
    """Cut a closed, outward form mesh into blocks. See the module text."""
    import manifold3d as mf  # noqa: PLC0415
    t0 = time.perf_counter()
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    form = mf.Manifold(mf.Mesh(np.array(V, dtype=np.float32), np.array(F, dtype=np.uint32)))
    if form.status().name != "NoError":
        raise ValueError("the form is not a closed manifold mesh (manifold3d: {})".format(form.status().name))
    lo, hi = V.min(0), V.max(0)
    if layout == "grid":
        if size is None:
            raise ValueError("grid layout needs size=(sx, sy, sz)")
        cells = grid_cells(lo, hi, size)
    elif layout == "running_bond":
        if course_height is None or block_length is None:
            raise ValueError("running_bond needs course_height and block_length")
        cells = staggered_cells(lo, hi, course_height, block_length, stagger, up_axis, depth_length)
    else:
        raise ValueError("layout must be 'grid' or 'running_bond'")
    tri = V[F]
    touched = _touched(cells, tri)
    free = np.nonzero(~touched)[0]
    inside = np.zeros(len(cells), bool)
    if len(free):
        cen = np.array([0.5 * (cells[i].lo + cells[i].hi) for i in free])
        d = np.array([0.5773502691896258, 0.5773502691896257, 0.5773502691896258]) + np.array([1e-3, -2e-3, 0.0])
        inside[free] = _crossings(V, F, cen, d) % 2 == 1
    blocks: List[Block] = []
    booleans = 0
    counts = {"interior": 0, "boundary": 0, "empty": 0}
    for i, c in enumerate(cells):
        if not touched[i]:
            if inside[i]:
                vol = float(np.prod(c.size))
                bV = bF = None
                if keep_meshes:
                    me = mf.Manifold.cube(c.size.tolist()).translate(c.lo.tolist()).to_mesh()
                    bV, bF = np.array(me.vert_properties, float)[:, :3], np.array(me.tri_verts, np.int64)
                blocks.append(Block(c, "interior", vol, bV, bF))
                counts["interior"] += 1
            else:
                counts["empty"] += 1
            continue
        box = mf.Manifold.cube(c.size.tolist()).translate(c.lo.tolist())
        part = form ^ box
        booleans += 1
        vol = float(part.volume())
        if vol <= 1e-12 * float(np.prod(c.size)):
            counts["empty"] += 1
            continue
        bV = bF = None
        if keep_meshes:
            me = part.to_mesh()
            bV, bF = np.array(me.vert_properties, float)[:, :3], np.array(me.tri_verts, np.int64)
        blocks.append(Block(c, "boundary", vol, bV, bF))
        counts["boundary"] += 1
    lay = BlockLayout(blocks, float(form.volume()), layout, len(cells), counts, booleans,
                      round(time.perf_counter() - t0, 4))
    if lay.relative_error > 1e-6:
        lay.notes.append("the blocks differ from the form volume by {:.3g} (relative)".format(lay.relative_error))
    return lay
