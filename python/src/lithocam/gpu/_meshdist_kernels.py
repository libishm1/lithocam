# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Warp kernel of lithocam.gpu.meshdist: the distance from points to the nearest triangle found in the hash cells
within m cells of each point (the cells and triangles of statue.MeshQuery), one thread per point.

Coordinates: every point and every triangle is anchored at an integer hash cell (the point's own cell; the cell of
the triangle's first vertex) and keeps float32 offsets from it. A thread forms the cell difference in integers, so
the float32 roundoff is that of a few cell sizes, not of the part size."""
from __future__ import annotations

import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.func
def seg_dist2(ap: wp.vec3, ab: wp.vec3):
    """Squared distance from p to the line through a along ab (p inside the edge's region): |ap x ab|^2 / |ab|^2,
    without the cancellation of ap - t ab; |ap|^2 for a zero-length edge."""
    ll = wp.dot(ab, ab)
    out = wp.dot(ap, ap)
    if ll > 1e-30:
        q = wp.cross(ap, ab)
        out = wp.dot(q, q) / ll
    return out


@wp.func
def tri_dist2(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    """Squared distance from p to the triangle abc (closest point by regions, Ericson 2005, 5.1.5)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    out = float(0.0)
    if d1 <= 0.0 and d2 <= 0.0:
        out = wp.dot(ap, ap)
    else:
        bp = p - b
        d3 = wp.dot(ab, bp)
        d4 = wp.dot(ac, bp)
        if d3 >= 0.0 and d4 <= d3:
            out = wp.dot(bp, bp)
        else:
            cp = p - c
            d5 = wp.dot(ab, cp)
            d6 = wp.dot(ac, cp)
            if d6 >= 0.0 and d5 <= d6:
                out = wp.dot(cp, cp)
            else:
                vc = d1 * d4 - d3 * d2
                vb = d5 * d2 - d1 * d6
                va = d3 * d6 - d5 * d4
                # on an edge: the distance to the edge line as |cross| / length (no cancellation)
                if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
                    out = seg_dist2(ap, ab)
                elif vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
                    out = seg_dist2(ap, ac)
                elif va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
                    out = seg_dist2(bp, c - b)
                else:
                    den = va + vb + vc
                    if den == 0.0:
                        # degenerate triangle: the nearest of its edges
                        e1 = ap - wp.clamp(wp.dot(ap, ab) / wp.max(wp.dot(ab, ab), 1e-30), 0.0, 1.0) * ab
                        e2 = ap - wp.clamp(wp.dot(ap, ac) / wp.max(wp.dot(ac, ac), 1e-30), 0.0, 1.0) * ac
                        bc = c - b
                        e3 = bp - wp.clamp(wp.dot(bp, bc) / wp.max(wp.dot(bc, bc), 1e-30), 0.0, 1.0) * bc
                        out = wp.min(wp.min(wp.dot(e1, e1), wp.dot(e2, e2)), wp.dot(e3, e3))
                    else:
                        # inside the face: the plane distance (no in-plane reconstruction, which loses digits in
                        # float32 next to a large triangle)
                        n = wp.cross(ab, ac)
                        s = wp.dot(ap, n)
                        out = s * s / wp.dot(n, n)
    return out


@wp.kernel
def closest_kernel(pcell: wp.array(dtype=wp.vec3i), prel: wp.array(dtype=wp.vec3), m: int, h: float,
                   base: wp.vec3i, dims: wp.vec3i, keys: wp.array(dtype=wp.int64), nkeys: int,
                   start: wp.array(dtype=wp.int32), end: wp.array(dtype=wp.int32), tris: wp.array(dtype=wp.int32),
                   tcell: wp.array(dtype=wp.vec3i), ta: wp.array(dtype=wp.vec3), tb: wp.array(dtype=wp.vec3),
                   tc: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    i = wp.tid()
    cp = pcell[i]
    pr = prel[i]
    best = float(1.0e30)
    found = int(0)
    for dx in range(-m, m + 1):
        for dy in range(-m, m + 1):
            for dz in range(-m, m + 1):
                cx = cp[0] + dx
                cy = cp[1] + dy
                cz = cp[2] + dz
                if cx < base[0] or cy < base[1] or cz < base[2]:
                    continue
                if cx >= base[0] + dims[0] or cy >= base[1] + dims[1] or cz >= base[2] + dims[2]:
                    continue
                key = (wp.int64(cx - base[0]) * wp.int64(dims[1]) + wp.int64(cy - base[1])) * wp.int64(dims[2]) + \
                    wp.int64(cz - base[2])
                lo = int(0)
                hi = nkeys
                while lo < hi:                      # first index with keys[idx] >= key
                    mid = (lo + hi) / 2
                    if keys[mid] < key:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo >= nkeys:
                    continue
                if keys[lo] != key:
                    continue
                for s in range(start[lo], end[lo]):
                    t = tris[s]
                    tcl = tcell[t]
                    o = wp.vec3(float(tcl[0] - cp[0]) * h, float(tcl[1] - cp[1]) * h, float(tcl[2] - cp[2]) * h)
                    d2 = tri_dist2(pr, o + ta[t], o + tb[t], o + tc[t])
                    if d2 < best:
                        best = d2
                    found = 1
    if found == 1:
        out[i] = wp.sqrt(best)
    else:
        out[i] = float(1.0e30)
