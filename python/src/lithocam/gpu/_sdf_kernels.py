# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Warp kernel of lithocam.gpu.sdf: sdf = max(sdf, -tool) over a batch of tool primitives, one thread per voxel.

Primitives (as lithocam.sdfstock): kind 0 a capsule between a and b of radius r (cut_ball pieces, wire pieces);
kind 1 a rounded cylinder with tip a and unit axis b, centre height hc, half-length hl, radius rr, edge rounding c
(cut_cylinder, cut_disc poses); kind 2 a round cone between the spheres (a, r1) and (b, r2) (statue.cut_cone poses).
Each primitive carries the integer voxel box that SdfStock._cut would update (lo inclusive, hi exclusive).

Coordinates: each primitive is anchored at the voxel nearest to its point a (integers, exact) and keeps a and b as
small float32 offsets from that voxel, so the float32 roundoff is that of the tool size, not of the grid size. A
thread forms (voxel - anchor) in integers before the cast.

Primitives are binned per tile of voxels; a thread owns its voxel and applies the primitives of its tile in their
index order (max is order independent, so no atomics are needed for the field). With `track` set, every primitive
that raises a voxel's value adds the drop of that voxel's smoothed occupancy clamp(0.5 - sdf / cell, 0, 1) to the
removed volume of its step (a float64 atomic add): the per-move removed volume of a sequential cut, since the
primitives of a tile are applied in step order."""
from __future__ import annotations

import warp as wp

# forward only (no adjoint code: shorter compile); the kernels are not differentiated
wp.set_module_options({"enable_backward": False})


@wp.func
def capsule(q: wp.vec3, a: wp.vec3, b: wp.vec3, r: float):
    d = b - a
    dd = wp.dot(d, d)
    p = q - a
    out = float(0.0)
    if dd < 1e-30:
        out = wp.length(p) - r
    else:
        t = wp.clamp(wp.dot(p, d) / dd, 0.0, 1.0)
        out = wp.length(p - t * d) - r
    return out


@wp.func
def round_cyl(q: wp.vec3, ax: wp.vec3, hc: float, hl: float, rr: float, c: float):
    h = wp.dot(q, ax)
    rad = wp.length(q - h * ax)          # radial distance without the cancellation of |q|^2 - h^2
    dx = rad - (rr - c)
    dy = wp.abs(h - hc) - (hl - c)
    mx = wp.max(dx, 0.0)
    my = wp.max(dy, 0.0)
    return wp.sqrt(mx * mx + my * my) + wp.min(wp.max(dx, dy), 0.0) - c


@wp.func
def sgn(x: float):
    out = float(0.0)
    if x > 0.0:
        out = 1.0
    elif x < 0.0:
        out = -1.0
    return out


@wp.func
def round_cone(q: wp.vec3, a: wp.vec3, b: wp.vec3, r1: float, r2: float):
    """statue._round_cone: the round cone between the spheres (a, r1) and (b, r2)."""
    ba = b - a
    l2 = wp.dot(ba, ba)
    rr = r1 - r2
    a2 = l2 - rr * rr
    out = float(0.0)
    if l2 <= 1.0e-12 or a2 <= 1.0e-12:
        # degenerate (O91): the spheres coincide or one holds the other: the union of the two spheres, exactly
        return wp.min(wp.length(q - a) - r1, wp.length(q - b) - r2)
    il2 = 1.0 / l2
    p = q - a
    y = wp.dot(p, ba)
    z = y - l2
    w = p * l2 - ba * y
    x2 = wp.dot(w, w)
    y2 = y * y * l2
    z2 = z * z * l2
    k = rr * wp.abs(rr) * x2
    if sgn(z) * a2 * z2 > k:
        out = wp.sqrt(x2 + z2) * il2 - r2
    elif sgn(y) * a2 * y2 < k:
        out = wp.sqrt(x2 + y2) * il2 - r1
    else:
        out = (wp.sqrt(wp.max(x2 * a2 * il2, 0.0)) + y * rr) * il2 - r1
    return out


@wp.func
def occ(s: float, inv_cell: float):
    return wp.clamp(0.5 - s * inv_cell, 0.0, 1.0)


@wp.kernel
def sdf_kernel(sdf: wp.array3d(dtype=float), nx: int, ny: int, nz: int, cell: float, tile: int,
               tiles: wp.array(dtype=wp.vec3i), tstart: wp.array(dtype=wp.int32), tprims: wp.array(dtype=wp.int32),
               kind: wp.array(dtype=wp.int32), anc: wp.array(dtype=wp.vec3i), pa: wp.array(dtype=wp.vec3),
               pb: wp.array(dtype=wp.vec3), par: wp.array(dtype=wp.vec4), lo: wp.array(dtype=wp.vec3i),
               hi: wp.array(dtype=wp.vec3i), step: wp.array(dtype=wp.int32), removed: wp.array(dtype=wp.float64),
               track: int):
    t, l = wp.tid()
    tc = tiles[t]
    i = tc[0] * tile + l % tile
    j = tc[1] * tile + (l / tile) % tile
    k = tc[2] * tile + l / (tile * tile)
    if i >= nx or j >= ny or k >= nz:
        return
    inv_cell = 1.0 / cell
    acc = sdf[i, j, k]
    for n in range(tstart[t], tstart[t + 1]):
        m = tprims[n]
        a = lo[m]
        b = hi[m]
        if i < a[0] or i >= b[0] or j < a[1] or j >= b[1] or k < a[2] or k >= b[2]:
            continue
        an = anc[m]
        q = wp.vec3(float(i - an[0]) * cell, float(j - an[1]) * cell, float(k - an[2]) * cell)
        pr = par[m]
        kd = kind[m]
        d = float(0.0)
        if kd == 0:
            d = capsule(q, pa[m], pb[m], pr[0])
        elif kd == 1:
            d = round_cyl(q - pa[m], pb[m], pr[1], pr[2], pr[0], pr[3])
        else:
            d = round_cone(q, pa[m], pb[m], pr[0], pr[1])
        nv = -d
        if nv > acc:
            if track != 0:
                drop = occ(acc, inv_cell) - occ(nv, inv_cell)
                if drop > 0.0:
                    wp.atomic_add(removed, step[m], wp.float64(drop))
            acc = nv
    sdf[i, j, k] = acc
