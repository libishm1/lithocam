# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""SDF voxel stock cuts on the GPU, float32 (the dense narrow-band stock of lithocam.sdfstock).

Supported cuts: ball-end sweeps (exact capsules, `SdfStock.cut_ball`), flat or bull-nose end mills and discs
(rounded-cylinder poses sampled along the move, `SdfStock.cut_cylinder`, `cut_disc`) and round cones (tapered ball and
V tools, `statue.cut_cone`). The primitives are built on the CPU in float64 with the same splitting, clipping, pose
sampling and voxel boxes as sdfstock.py, so the GPU updates the voxels the numpy code updates; only the tool distance
is evaluated in float32 instead of float64 then cast to float32. Each primitive is anchored at its nearest voxel
(integers) and keeps float32 offsets from it, so the roundoff does not grow with the grid size. Many moves go in one
launch; `DeviceGrid.cut` binds them to tiles of 8^3 voxels and one thread per voxel takes the max over its tile's
primitives (no atomics for the field). With per-step tracking, every primitive that raises a voxel adds the drop of
that voxel's smoothed occupancy to its step: the removed volume per move of the sequential cut, as SdfStock returns it.

Error (GPU sdf minus numpy sdf, measured in tests/test_gpu_equivalence.py and tests/test_gpu_stock.py): a POSITIVE
difference means the GPU removed more (over-removal); `compare()` reports both signs and the voxels whose
inside/outside sign differs.
"""
from __future__ import annotations

import math
import time
from typing import Dict, Optional, Sequence

import numpy as np

from . import available, device, warp

TILE = 8
CAPSULE, ROUNDCYL, CONE = 0, 1, 2


class Prims:
    """A batch of tool primitives with their voxel boxes and steps (see _sdf_kernels). Points are local to the grid
    origin (mm, float64); for a rounded cylinder pb is its unit axis."""

    def __init__(self):
        self.kind, self.pa, self.pb, self.par, self.lo, self.hi, self.step = [], [], [], [], [], [], []

    def add(self, kind, pa, pb, par, lo, hi, step=None):
        n = len(pa)
        if not n:
            return
        self.kind.append(np.full(n, kind, np.int32))
        self.pa.append(pa), self.pb.append(pb), self.par.append(par), self.lo.append(lo), self.hi.append(hi)
        self.step.append(np.zeros(n, np.int64) if step is None else np.asarray(step, np.int64).reshape(n))

    def arrays(self):
        if not self.kind:
            return None
        return (np.concatenate(self.kind), np.concatenate(self.pa), np.concatenate(self.pb),
                np.concatenate(self.par), np.concatenate(self.lo), np.concatenate(self.hi),
                np.concatenate(self.step))

    def __len__(self):
        return int(sum(len(k) for k in self.kind))


def _boxes(stock, lo, hi):
    """Integer voxel boxes [i0, i1) of SdfStock._cut for float boxes lo, hi (N, 3); and the non-empty mask."""
    m = (stock.band + 1.0) * stock.cell
    i0 = np.maximum(np.floor((lo - m - stock.origin) / stock.cell).astype(int), 0)
    i1 = np.minimum(np.ceil((hi + m - stock.origin) / stock.cell).astype(int) + 1, np.array(stock.shape))
    return i0, i1, np.all(i1 > i0, axis=1)


def _clip(a, b, lo, hi):
    """Vectorised sdfstock._clip_segment: clipped (a, b) and the mask of segments that meet the box."""
    d = b - a
    t0, t1 = np.zeros(len(a)), np.ones(len(a))
    ok = np.ones(len(a), bool)
    for k in range(3):
        small = np.abs(d[:, k]) < 1e-15
        ok &= ~(small & ((a[:, k] < lo[k]) | (a[:, k] > hi[k])))
        with np.errstate(divide="ignore", invalid="ignore"):
            u0 = (lo[k] - a[:, k]) / d[:, k]
            u1 = (hi[k] - a[:, k]) / d[:, k]
        u0, u1 = np.where(small, -np.inf, np.minimum(u0, u1)), np.where(small, np.inf, np.maximum(u0, u1))
        t0, t1 = np.maximum(t0, u0), np.minimum(t1, u1)
        ok &= t0 <= t1
    return a + t0[:, None] * d, a + t1[:, None] * d, ok


def capsule_prims(stock, a: np.ndarray, b: np.ndarray, r: float, step=None, piece_cells: float = 12.0,
                  prims: Optional[Prims] = None) -> Prims:
    """Capsules of radius r between a[i] and b[i] (N, 3), each split into pieces of at most piece_cells cells and
    clipped to the grid box grown by r, as SdfStock.cut_ball (12 cells) and cut_wire (16) build them."""
    prims = Prims() if prims is None else prims
    a, b = np.asarray(a, float).reshape(-1, 3), np.asarray(b, float).reshape(-1, 3)
    step = np.arange(len(a)) if step is None else np.asarray(step, np.int64)
    if not len(a):
        return prims
    glo, ghi = stock._grid_box()
    pieces = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / (piece_cells * stock.cell)).astype(int), 1)
    rep = np.repeat(np.arange(len(a)), pieces)
    i = np.arange(int(pieces.sum())) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    n = pieces[rep]
    pa = a[rep] + (b[rep] - a[rep]) * (i / n)[:, None]
    pb = a[rep] + (b[rep] - a[rep]) * ((i + 1) / n)[:, None]
    pa, pb, ok = _clip(pa, pb, glo - r, ghi + r)
    pa, pb, st = pa[ok], pb[ok], step[rep][ok]
    i0, i1, live = _boxes(stock, np.minimum(pa, pb) - r, np.maximum(pa, pb) + r)
    par = np.zeros((len(pa), 4))
    par[:, 0] = r
    prims.add(CAPSULE, pa[live] - stock.origin, pb[live] - stock.origin, par[live], i0[live], i1[live], st[live])
    return prims


def ball_prims(stock, moves: np.ndarray, r: float, prims: Optional[Prims] = None, step=None) -> Prims:
    """Capsule pieces of ball-end sweeps (M, 2, 3) of tip centres, as SdfStock.cut_ball builds them."""
    moves = np.asarray(moves, float).reshape(-1, 2, 3)
    return capsule_prims(stock, moves[:, 0], moves[:, 1], r, step, 12.0, prims)


def sweep_samples(cell: float, p0, p1, a0, a1=None):
    """Pose samples of moves p0[i] -> p1[i] (M, 3) as SdfStock._n_samples counts them: n = ceil(|p1 - p0| / (cell / 2)
    - 1e-9) + 1 poses (at least 2), tips linear, axes (M, 3) blended and renormalised (a1 None: a0 kept). Returns
    (owner move (K,), tips (K, 3), axes (K, 3), s (K,) the parameter along the move)."""
    p0, p1 = np.asarray(p0, float).reshape(-1, 3), np.asarray(p1, float).reshape(-1, 3)
    n = np.maximum(np.ceil(np.linalg.norm(p1 - p0, axis=1) / (0.5 * cell) - 1e-9).astype(int), 1) + 1
    rep = np.repeat(np.arange(len(p0)), n)
    i = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
    s = i / (n[rep] - 1.0)
    tips = p0[rep] + s[:, None] * (p1[rep] - p0[rep])
    u0 = np.asarray(a0, float).reshape(-1, 3)
    u0 = u0 / np.linalg.norm(u0, axis=1, keepdims=True)
    u0 = np.broadcast_to(u0, p0.shape)
    if a1 is None:
        axes = u0[rep]
    else:
        u1 = np.asarray(a1, float).reshape(-1, 3)
        u1 = np.broadcast_to(u1 / np.linalg.norm(u1, axis=1, keepdims=True), p0.shape)
        v = (1 - s)[:, None] * u0[rep] + s[:, None] * u1[rep]
        ln = np.linalg.norm(v, axis=1, keepdims=True)
        # O92: opposite end axes blend to zero halfway: keep the start axis there instead of 0/0
        axes = np.where(ln > 1e-12, v / np.where(ln > 1e-12, ln, 1.0), u0[rep])
    return rep, tips, axes, s


def roundcyl_prims(stock, tips, axes, hc: float, hl: float, rr: float, c: float, step=None,
                   prims: Optional[Prims] = None) -> Prims:
    """One rounded cylinder per pose (tip, unit axis), as SdfStock._sweep_round_cyl applies them."""
    prims = Prims() if prims is None else prims
    tips, axes = np.asarray(tips, float).reshape(-1, 3), np.asarray(axes, float).reshape(-1, 3)
    if not len(tips):
        return prims
    step = np.zeros(len(tips), np.int64) if step is None else np.asarray(step, np.int64)
    e = np.sqrt(np.maximum(1.0 - axes * axes, 0.0)) * rr
    c0, c1 = tips + axes * (hc - hl), tips + axes * (hc + hl)
    i0, i1, live = _boxes(stock, np.minimum(c0, c1) - e, np.maximum(c0, c1) + e)
    par = np.tile([rr, hc, hl, c], (len(tips), 1))
    prims.add(ROUNDCYL, tips[live] - stock.origin, axes[live], par[live], i0[live], i1[live], step[live])
    return prims


def cylinder_prims(stock, p0, p1, axis, r: float, length: float, corner_r: float = 0.0, axis1=None,
                   prims: Optional[Prims] = None, step=None) -> Prims:
    """Rounded-cylinder poses of flat or bull-nose moves p0[i] -> p1[i] (or one move), as SdfStock.cut_cylinder
    samples them."""
    p0, p1 = np.asarray(p0, float).reshape(-1, 3), np.asarray(p1, float).reshape(-1, 3)
    rep, tips, axes, _ = sweep_samples(stock.cell, p0, p1, axis, axis1)
    st = rep if step is None else np.asarray(step, np.int64).reshape(-1)[rep] if np.ndim(step) else \
        np.full(len(rep), int(step))
    c = min(max(float(corner_r), 0.0), r, length / 2)
    return roundcyl_prims(stock, tips, axes, length / 2, length / 2, r, c, st, prims)


def cone_prims(stock, a, b, r1: float, r2: float, step=None, prims: Optional[Prims] = None) -> Prims:
    """Round cones between the spheres (a[i], r1) and (b[i], r2), boxes as statue.cut_cone."""
    prims = Prims() if prims is None else prims
    a, b = np.asarray(a, float).reshape(-1, 3), np.asarray(b, float).reshape(-1, 3)
    if not len(a):
        return prims
    step = np.zeros(len(a), np.int64) if step is None else np.asarray(step, np.int64)
    i0, i1, live = _boxes(stock, np.minimum(a, b) - r2, np.maximum(a, b) + r2)
    par = np.zeros((len(a), 4))
    par[:, 0], par[:, 1] = r1, r2
    prims.add(CONE, a[live] - stock.origin, b[live] - stock.origin, par[live], i0[live], i1[live], step[live])
    return prims


class DeviceGrid:
    """The stock's sdf held on the GPU between cuts. `cut` applies primitives there; `sync` copies the field back
    into stock.sdf (call it before reading the stock on the host); `upload` copies stock.sdf to the device after a
    host-side change. Requires available()."""

    def __init__(self, stock, max_pairs: int = 20_000):
        self.wp = warp()
        self.stock = stock
        self.max_pairs = int(max_pairs)
        self.g = self.wp.array(np.ascontiguousarray(stock.sdf, np.float32), dtype=float, device=device())
        self.host_stale = False
        self.info = {"device": device(), "prims": 0, "pairs": 0, "launches": 0, "kernel_s": 0.0, "bin_s": 0.0,
                     "upload_s": 0.0, "download_s": 0.0}

    def upload(self):
        t0 = time.perf_counter()
        self.g.assign(self.wp.array(np.ascontiguousarray(self.stock.sdf, np.float32), dtype=float, device=device()))
        self.host_stale = False
        self.info["upload_s"] += time.perf_counter() - t0

    def sync(self):
        if self.host_stale:
            t0 = time.perf_counter()
            self.stock.sdf[...] = self.g.numpy()
            self.host_stale = False
            self.info["download_s"] += time.perf_counter() - t0
        return self.stock

    def cut(self, prims: Prims, nsteps: int = 0) -> Optional[np.ndarray]:
        """Apply the primitives (in their order) to the device field. With nsteps > 0 returns the removed volume per
        step (nsteps,), mm3 (the steps are Prims.step values); else None."""
        wp = self.wp
        from . import _sdf_kernels as K
        arr = prims.arrays()
        removed = np.zeros(max(int(nsteps), 0))
        if arr is None:
            return removed if nsteps else None
        t0 = time.perf_counter()
        kind, pa, pb, par, lo, hi, step = arr
        st = self.stock
        cell = st.cell
        anc = np.rint(pa / cell).astype(np.int64)
        ref = anc * cell
        pa_r = pa - ref
        pb_r = np.where((kind == ROUNDCYL)[:, None], pb, pb - ref)
        nx, ny, nz = st.shape
        ntx, nty = -(-nx // TILE), -(-ny // TILE)
        d = device()
        rem = wp.zeros(max(int(nsteps), 1), dtype=wp.float64, device=d)
        W = dict(kind=wp.array(kind.astype(np.int32), dtype=wp.int32, device=d),
                 anc=wp.array(anc.astype(np.int32), dtype=wp.vec3i, device=d),
                 pa=wp.array(pa_r.astype(np.float32), dtype=wp.vec3, device=d),
                 pb=wp.array(pb_r.astype(np.float32), dtype=wp.vec3, device=d),
                 par=wp.array(par.astype(np.float32), dtype=wp.vec4, device=d),
                 lo=wp.array(lo.astype(np.int32), dtype=wp.vec3i, device=d),
                 hi=wp.array(hi.astype(np.int32), dtype=wp.vec3i, device=d),
                 step=wp.array(np.clip(step, 0, max(int(nsteps) - 1, 0)).astype(np.int32), dtype=wp.int32, device=d))
        ti0, ti1 = lo // TILE, (hi - 1) // TILE
        span = ti1 - ti0 + 1
        cnt = span.prod(axis=1)
        csum = np.cumsum(cnt)
        k, pairs, launches = 0, 0, 0
        tb = 0.0
        while k < len(kind):
            tb0 = time.perf_counter()
            base = csum[k - 1] if k else 0
            k1 = max(int(np.searchsorted(csum, base + self.max_pairs, side="right")), k + 1)
            c = cnt[k:k1]
            rep = np.repeat(np.arange(k, k1), c)
            loc = np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
            sx, sy = span[rep, 0], span[rep, 1]
            tx = ti0[rep, 0] + loc % sx
            ty = ti0[rep, 1] + (loc // sx) % sy
            tz = ti0[rep, 2] + loc // (sx * sy)
            tid = (tz * nty + ty) * ntx + tx
            order = np.argsort(tid, kind="stable")          # stable: the primitives of a tile stay in step order
            tid, rep = tid[order], rep[order]
            uniq, start = np.unique(tid, return_index=True)
            tstart = np.append(start, len(tid)).astype(np.int32)
            tiles = np.stack([uniq % ntx, (uniq // ntx) % nty, uniq // (ntx * nty)], axis=1).astype(np.int32)
            tb += time.perf_counter() - tb0
            wp.launch(K.sdf_kernel, dim=(len(uniq), TILE ** 3),
                      inputs=[self.g, nx, ny, nz, float(cell), TILE, wp.array(tiles, dtype=wp.vec3i, device=d),
                              wp.array(tstart, dtype=wp.int32, device=d),
                              wp.array(rep.astype(np.int32), dtype=wp.int32, device=d),
                              W["kind"], W["anc"], W["pa"], W["pb"], W["par"], W["lo"], W["hi"], W["step"], rem,
                              1 if nsteps else 0], device=d)
            pairs += len(tid)
            launches += 1
            k = k1
        wp.synchronize_device(d)
        self.host_stale = True
        i = self.info
        i["prims"] += int(len(kind))
        i["pairs"] += int(pairs)
        i["launches"] += launches
        i["bin_s"] += tb
        i["kernel_s"] += time.perf_counter() - t0 - tb
        if nsteps:
            return rem.numpy()[:int(nsteps)] * cell ** 3
        return None


def apply(stock, prims: Prims, max_pairs: int = 20_000, info: Optional[Dict] = None) -> float:
    """Cut the primitives into stock.sdf on the GPU (in place). Returns the removed volume (smoothed occupancy, as
    SdfStock.volume). Requires available()."""
    info = {} if info is None else info
    t0 = time.perf_counter()
    v0 = stock.volume()
    if not len(prims):
        return 0.0
    g = DeviceGrid(stock, max_pairs)
    t1 = time.perf_counter()
    g.cut(prims)
    t2 = time.perf_counter()
    g.sync()
    t3 = time.perf_counter()
    info.update(device=device(), prims=g.info["prims"], pairs=g.info["pairs"], launches=g.info["launches"],
                upload_s=t1 - t0, kernel_s=t2 - t1, download_s=t3 - t2)
    return v0 - stock.volume()


def cut_balls(stock, moves: np.ndarray, r: float, force_cpu: bool = False, info: Optional[Dict] = None) -> float:
    """Ball-end sweeps (M, 2, 3) of tip centres. GPU when available, else SdfStock.cut_ball per move. Returns the
    removed volume."""
    if not available(force_cpu):
        if info is not None:
            info["device"] = "cpu"
        return float(sum(stock.cut_ball(m[0], m[1], r) for m in np.asarray(moves, float).reshape(-1, 2, 3)))
    return apply(stock, ball_prims(stock, moves, r), info=info)


def cut_cylinders(stock, moves: np.ndarray, axis, r: float, length: float, corner_r: float = 0.0,
                  force_cpu: bool = False, info: Optional[Dict] = None) -> float:
    """Flat or bull-nose moves (M, 2, 3) of tips with a fixed tool axis. GPU when available, else
    SdfStock.cut_cylinder per move."""
    moves = np.asarray(moves, float).reshape(-1, 2, 3)
    if not available(force_cpu):
        if info is not None:
            info["device"] = "cpu"
        return float(sum(stock.cut_cylinder(m[0], m[1], axis, r, length, corner_r) for m in moves))
    return apply(stock, cylinder_prims(stock, moves[:, 0], moves[:, 1], axis, r, length, corner_r), info=info)


def compare(sdf_gpu: np.ndarray, sdf_cpu: np.ndarray, cell: float) -> Dict[str, float]:
    """GPU - CPU per voxel: the largest positive (GPU removed more: over-removal) and negative differences, and the
    voxels whose material sign differs where |sdf| > 1e-4 cell."""
    a, b = np.asarray(sdf_gpu, np.float64), np.asarray(sdf_cpu, np.float64)
    d = a - b
    firm = (np.abs(b) > 1e-4 * cell)
    return {"voxels": int(d.size), "max_over_removal": float(d.max()), "max_under_removal": float(-d.min()),
            "max_abs": float(np.abs(d).max()), "max_abs_over_cell": float(np.abs(d).max() / cell),
            "sign_flips_firm": int(((a < 0) != (b < 0))[firm].sum()), "sign_flips_all": int(((a < 0) != (b < 0)).sum())}
