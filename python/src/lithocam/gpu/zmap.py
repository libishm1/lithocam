# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Z-map stamping on the GPU: linear cutter moves lowered into the 2-D height field, float32.

Same semantics as src/zmap.cpp cut_move / cut_passes (milling kernel M5, 3-axis): every cell centre within the
cutter radius of the move is lowered to min over t of tip_z(t) + f(dist), with f the cutter profile (Flat, Ball,
Bull, Cone or a validated Profile; a Disc has no rotational profile and is rejected, as in C++). The field stays a
2-D height field (no voxels).

Parallel layout: the grid is cut into tiles of `tile` x `tile` cells; each move is binned (on the CPU, float64,
with the C++ bounding box formula) to the tiles its box touches; one GPU thread per cell applies the moves of its
tile. A thread owns its cell, so there are no write races and no atomics. Moves are sent in chunks so that one
kernel launch stays far below the Windows display-driver timeout (TDR, 2 s by default under WDDM).

Float32 error (measured by tests/test_gpu_equivalence.py, reported as GPU height minus C++ height, signed):
coordinates are local (x, y from the centre of cell (0, 0); z from the stock top), so the roundoff is that of the
local magnitudes (about 6e-8 times the stock size and the cut depth). The golden-section search stops at a
parameter interval of `ttol` (1e-6 of the move) instead of 1e-14; on a convex envelope that adds at most the
envelope's rise over that interval. A NEGATIVE difference is over-removal (the GPU field lies below the C++ one and
could hide a gouge); `compare()` reports the most negative and most positive cell difference separately.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import available, device, warp

SHRINK = 1e-6       # cut boundary drawn in by this fraction of the radius (rounding never widens the cut)

_KIND = {"Flat": 0, "Ball": 1, "Bull": 2, "Cone": 3, "Profile": 4}


def cutter_params(cutter) -> Tuple[int, float, float, float, np.ndarray, np.ndarray]:
    """(kind, R, corner, cot(half_angle), segA (n, 3) = (r, h, arc), segB (n, 3) = (cr, ch, rho)) of a _lithocam
    Cutter. Raises ValueError for a disc or an empty profile (as the C++ profile())."""
    name = str(cutter.kind).split(".")[-1]
    if name not in _KIND:
        raise ValueError("a {} cutter has no rotational profile".format(name.lower()))
    segs = list(cutter.segs) if name == "Profile" else []
    if name == "Profile" and not segs:
        raise ValueError("profile cutter has no segments (use profile_cutter)")
    sa = np.array([[s.r, s.h, 1.0 if s.arc else 0.0] for s in segs] or [[0.0, 0.0, 0.0]], dtype=np.float32)
    sb = np.array([[s.cr, s.ch, math.hypot(s.r - s.cr, s.h - s.ch)] for s in segs] or [[0.0, 0.0, 0.0]],
                  dtype=np.float32)
    cot = 1.0 / math.tan(cutter.half_angle) if name == "Cone" else 0.0
    return _KIND[name], float(cutter.radius), float(cutter.corner), cot, sa, sb


def moves_from_passes(passes) -> np.ndarray:
    """(M, 2, 3) linear moves of passes as cut_passes takes them: consecutive points of a pass with contact on both
    ends. A pass is a list of CLPoint or an (K, 4) array (x, y, z, contact)."""
    out = []
    for p in passes:
        if len(p) == 0:
            continue
        if isinstance(p, np.ndarray):
            P = np.asarray(p, float)
        else:
            P = np.array([[c.x, c.y, c.z, 1.0 if c.contact else 0.0] for c in p])
        keep = (P[:-1, 3] != 0) & (P[1:, 3] != 0)
        out.append(np.stack([P[:-1, :3], P[1:, :3]], axis=1)[keep])
    return np.concatenate(out) if out else np.zeros((0, 2, 3))


def _boxes(moves, R, x0, y0, cell, nx, ny):
    """Per move the inclusive cell box (i0, i1, j0, j1) of zmap.cpp cut_move (float64)."""
    a, b = moves[:, 0], moves[:, 1]
    i0 = np.maximum(0, np.floor((np.minimum(a[:, 0], b[:, 0]) - R - x0) / cell).astype(np.int64))
    i1 = np.minimum(nx - 1, np.ceil((np.maximum(a[:, 0], b[:, 0]) + R - x0) / cell).astype(np.int64))
    j0 = np.maximum(0, np.floor((np.minimum(a[:, 1], b[:, 1]) - R - y0) / cell).astype(np.int64))
    j1 = np.minimum(ny - 1, np.ceil((np.maximum(a[:, 1], b[:, 1]) + R - y0) / cell).astype(np.int64))
    return np.stack([i0, i1, j0, j1], axis=1)


def _bin(box, tile, ntx):
    """CSR of move indices per tile: (tile ids sorted, move ids)."""
    ti0, ti1, tj0, tj1 = box[:, 0] // tile, box[:, 1] // tile, box[:, 2] // tile, box[:, 3] // tile
    nti, ntj = ti1 - ti0 + 1, tj1 - tj0 + 1
    cnt = nti * ntj
    rep = np.repeat(np.arange(len(box)), cnt)
    off = np.repeat(np.cumsum(cnt) - cnt, cnt)
    loc = np.arange(int(cnt.sum())) - off
    tid = (tj0[rep] + loc // nti[rep]) * ntx + ti0[rep] + loc % nti[rep]
    order = np.argsort(tid, kind="stable")
    return tid[order], rep[order], cnt


def stamp(H: np.ndarray, x0: float, y0: float, cell: float, cutter, moves: np.ndarray, tile: int = 16,
          max_pairs: int = 200_000, iters: int = 48, ttol: float = 1e-6, shrink: float = SHRINK,
          force_cpu: bool = False,
          info: Optional[Dict] = None) -> np.ndarray:
    """Heights H (ny, nx) (row-major, index [j, i], cell (i, j) centred at (x0 + i cell, y0 + j cell)) after the
    moves (M, 2, 3) of `cutter`, as cut_move applied to each move. Returns a new float64 array. `info` (a dict)
    receives the device, the move, pair and launch counts and the stage times."""
    H = np.asarray(H, dtype=float)
    ny, nx = H.shape
    moves = np.asarray(moves, dtype=float).reshape(-1, 2, 3)
    info = {} if info is None else info
    if not available(force_cpu):
        info["device"] = "cpu"
        return _stamp_cpu(H, x0, y0, cell, cutter, moves)
    wp = warp()
    from . import _zmap_kernels as K
    t0 = time.perf_counter()
    kind, R, corner, cot, sa, sb = cutter_params(cutter)
    box = _boxes(moves, R, x0, y0, cell, nx, ny)
    live = (box[:, 0] <= box[:, 1]) & (box[:, 2] <= box[:, 3])
    moves, box = moves[live], box[live]
    if not len(moves):
        # O93: nothing to cut: the float64 heights unchanged (no float32 round trip)
        info.update(device=device(), moves=0, pairs=0, launches=0)
        return H.copy()
    zref = float(np.max(H)) if H.size else 0.0
    # start point as the nearest cell centre (integers) plus a small float remainder; z from the stock top
    anc = np.rint((moves[:, 0, :2] - np.array([x0, y0])) / cell).astype(np.int64)
    rem = np.c_[moves[:, 0, :2] - np.array([x0, y0]) - anc * cell, moves[:, 0, 2] - zref]
    dmv = moves[:, 1] - moves[:, 0]
    ntx, nty = -(-nx // tile), -(-ny // tile)
    d = device()
    h0 = np.ascontiguousarray((H - zref).astype(np.float32).ravel())
    h = wp.array(h0, dtype=float, device=d)
    segA = wp.array(sa, dtype=wp.vec3, device=d)
    segB = wp.array(sb, dtype=wp.vec3, device=d)
    t1 = time.perf_counter()
    pairs = launches = 0
    k = 0
    # chunks of moves with at most max_pairs (tile, move) pairs each
    cnt_all = ((box[:, 1] // tile - box[:, 0] // tile + 1) * (box[:, 3] // tile - box[:, 2] // tile + 1))
    csum = np.cumsum(cnt_all)
    while k < len(moves):
        base = csum[k - 1] if k else 0
        k1 = int(np.searchsorted(csum, base + max_pairs, side="right"))
        k1 = max(k1, k + 1)
        bx = box[k:k1]
        tid, mid, _ = _bin(bx, tile, ntx)
        tstart = np.zeros(ntx * nty + 1, dtype=np.int32)
        np.add.at(tstart, tid + 1, 1)
        tstart = np.cumsum(tstart).astype(np.int32)
        A = wp.array(np.ascontiguousarray(rem[k:k1].astype(np.float32)), dtype=wp.vec3, device=d)
        B = wp.array(np.ascontiguousarray(dmv[k:k1].astype(np.float32)), dtype=wp.vec3, device=d)
        An = wp.array(np.ascontiguousarray(anc[k:k1].astype(np.int32)), dtype=wp.vec2i, device=d)
        wbox = wp.array(np.ascontiguousarray(bx.astype(np.int32)), dtype=wp.vec4i, device=d)
        wp.launch(K.zmap_kernel, dim=nx * ny,
                  inputs=[h, nx, ny, float(cell), tile, ntx, wp.array(tstart, dtype=wp.int32, device=d),
                          wp.array(mid.astype(np.int32), dtype=wp.int32, device=d), A, B, An, wbox, kind, R,
                          R * (1.0 - shrink), corner, cot, segA, segB, len(sa), iters, ttol], device=d)
        pairs += len(tid)
        launches += 1
        k = k1
    wp.synchronize_device(d)
    t2 = time.perf_counter()
    hn = h.numpy()
    # O93: only cells the kernel lowered take the float32 result; every other cell keeps its float64 height
    low = hn < h0
    out = np.asarray(H, dtype=float).copy().ravel()
    out[low] = hn[low].astype(float) + zref
    out = out.reshape(ny, nx)
    t3 = time.perf_counter()
    info.update(device=d, moves=int(len(moves)), pairs=int(pairs), launches=launches, upload_s=t1 - t0,
                kernel_s=t2 - t1, download_s=t3 - t2)
    return out


def _stamp_cpu(H, x0, y0, cell, cutter, moves):
    """The C++ reference: cut_move per move on a ZMap holding H."""
    from ..studio.core import lc
    zm = lc.ZMap()
    zm.x0, zm.y0, zm.cell, zm.nx, zm.ny = float(x0), float(y0), float(cell), int(H.shape[1]), int(H.shape[0])
    zm.z = H.ravel().tolist()
    a, b = lc.CLPoint(), lc.CLPoint()
    a.contact = b.contact = True
    for m in moves:
        a.x, a.y, a.z = map(float, m[0])
        b.x, b.y, b.z = map(float, m[1])
        lc.cut_move(zm, cutter, a, b)
    return np.asarray(zm.z, dtype=float).reshape(H.shape)


def cut_passes(zm, cutter, passes, force_cpu: bool = False, info: Optional[Dict] = None, **kw) -> None:
    """Drop-in for _lithocam.cut_passes(zm, cutter, passes): the GPU when available, else the threaded C++ kernel
    (studio.core.cut_passes: row bands in parallel, bit for bit the serial result; the serial call on an older core)."""
    info = {} if info is None else info
    if not available(force_cpu):
        from ..studio.core import cut_passes as cpu_cut_passes
        cpu_cut_passes(zm, cutter, passes)
        info["device"] = "cpu"
        return
    H = np.asarray(zm.z, dtype=float).reshape(int(zm.ny), int(zm.nx))
    out = stamp(H, zm.x0, zm.y0, zm.cell, cutter, moves_from_passes(passes), info=info, **kw)
    zm.z = out.ravel().tolist()


def compare(H_gpu: np.ndarray, H_cpu: np.ndarray) -> Dict[str, float]:
    """Signed cell differences GPU - CPU: the most negative (over-removal: the GPU cut deeper), the most positive
    (under-removal), the largest absolute value and the counts beyond 1e-4 and 1e-3 model units."""
    d = np.asarray(H_gpu, float) - np.asarray(H_cpu, float)
    return {"cells": int(d.size), "min_diff": float(d.min()), "max_diff": float(d.max()),
            "max_abs": float(np.abs(d).max()), "over_removal_cells_1e-4": int((d < -1e-4).sum()),
            "under_removal_cells_1e-4": int((d > 1e-4).sum()), "cells_abs_gt_1e-3": int((np.abs(d) > 1e-3).sum()),
            "changed_cells": int((np.asarray(H_cpu) != np.asarray(H_cpu).max()).sum())}
