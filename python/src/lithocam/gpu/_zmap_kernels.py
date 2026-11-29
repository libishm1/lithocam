# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Warp kernel of lithocam.gpu.zmap: the swept lower envelope of src/zmap.cpp cut_move, one thread per cell.

Each thread owns one cell and applies every move binned to its tile (a CSR list), so no two threads write the same
height and no atomics are needed; min is order independent, so the result does not depend on the move order.
Coordinates are local: x and y from the centre of cell (0, 0), z from the stock top."""
from __future__ import annotations

import warp as wp

# forward only (no adjoint code: shorter compile); the kernels are not differentiated
wp.set_module_options({"enable_backward": False})

FLAT = wp.constant(0)
BALL = wp.constant(1)
BULL = wp.constant(2)
CONE = wp.constant(3)
PROFILE = wp.constant(4)


@wp.func
def sqrt_diff(a: float, b: float):
    """sqrt(max(0, a^2 - b^2)) as sqrt((a - b)(a + b)) (no cancellation in float32)."""
    return wp.sqrt(wp.max(0.0, (a - b) * (a + b)))


@wp.func
def profile(kind: int, R: float, corner: float, cot: float, segA: wp.array(dtype=wp.vec3),
            segB: wp.array(dtype=wp.vec3), nseg: int, d: float):
    """f(d) of src/dropcutter.cpp profile(); segA = (r, h, arc), segB = (cr, ch, rho) per profile piece."""
    out = float(0.0)
    if kind == BALL:
        out = R - sqrt_diff(R, d)
    elif kind == BULL:
        a = R - corner
        if d > a:
            out = corner - sqrt_diff(corner, d - a)
    elif kind == CONE:
        out = d * cot
    elif kind == PROFILE:
        r0 = float(0.0)
        h0 = float(0.0)
        done = int(0)
        for i in range(nseg):
            if done == 0:
                sa = segA[i]
                if d <= sa[0] or i + 1 == nseg:
                    dd = wp.min(d, sa[0])
                    if sa[2] < 0.5:
                        dr = sa[0] - r0
                        if dr > 0.0:
                            out = h0 + (dd - r0) * (sa[1] - h0) / dr
                        else:
                            out = sa[1]
                    else:
                        sb = segB[i]
                        out = sb[1] - sqrt_diff(sb[2], dd - sb[0])
                    done = 1
                else:
                    r0 = sa[0]
                    h0 = sa[1]
    return out


@wp.func
def envelope(fx: float, fy: float, az: float, dx: float, dy: float, dz: float, t: float,
             kind: int, R: float, corner: float, cot: float, segA: wp.array(dtype=wp.vec3),
             segB: wp.array(dtype=wp.vec3), nseg: int):
    """Tip height plus profile at parameter t; (fx, fy) = move start minus cell centre."""
    px = fx + t * dx
    py = fy + t * dy
    d = wp.min(R, wp.sqrt(px * px + py * py))
    return az + t * dz + profile(kind, R, corner, cot, segA, segB, nseg, d)


@wp.kernel
def zmap_kernel(h: wp.array(dtype=float), nx: int, ny: int, cell: float, tile: int, ntx: int,
                tstart: wp.array(dtype=wp.int32), tmoves: wp.array(dtype=wp.int32),
                A: wp.array(dtype=wp.vec3), D: wp.array(dtype=wp.vec3), anchor: wp.array(dtype=wp.vec2i),
                box: wp.array(dtype=wp.vec4i), kind: int, R: float, Rin: float, corner: float, cot: float,
                segA: wp.array(dtype=wp.vec3), segB: wp.array(dtype=wp.vec3), nseg: int, iters: int, ttol: float):
    """A = (start x, y minus the anchor cell centre, start z minus the stock top), D = end minus start, anchor =
    the cell nearest the start: the start-to-cell offset is (anchor - cell) * cell + A, exact to the float32
    roundoff of numbers no larger than the cutter radius. Rin = R (1 - shrink): a cell centre counts as covered
    when its distance to the move is <= Rin, so rounding never moves the cut boundary outward."""
    c = wp.tid()
    i = c % nx
    j = c / nx
    tid = (j / tile) * ntx + i / tile
    s = tstart[tid]
    e = tstart[tid + 1]
    if s == e:
        return
    hv = h[c]
    phi = 0.6180339887498949
    for k in range(s, e):
        m = tmoves[k]
        bx = box[m]
        if i < bx[0] or i > bx[1] or j < bx[2] or j > bx[3]:
            continue
        a = A[m]
        dv = D[m]
        an = anchor[m]
        dx = dv[0]
        dy = dv[1]
        dz = dv[2]
        fx = float(an[0] - i) * cell + a[0]
        fy = float(an[1] - j) * cell + a[1]
        qa = dx * dx + dy * dy
        lo = float(0.0)
        hi = float(1.0)
        if qa > 0.0:
            # covered when the closest point of the move lies within Rin; the covered part [lo, hi] from the
            # closest parameter and the perpendicular distance (the C++ quadratic, rearranged for float32)
            tc = -(fx * dx + fy * dy) / qa
            tcl = wp.clamp(tc, 0.0, 1.0)
            cx = fx + tcl * dx
            cy = fy + tcl * dy
            if cx * cx + cy * cy > Rin * Rin:
                continue
            L = wp.sqrt(qa)
            dp = wp.min(wp.abs(fx * dy - fy * dx) / L, R)
            hw = sqrt_diff(R, dp) / L
            lo = wp.max(0.0, tc - hw)
            hi = wp.min(1.0, tc + hw)
            if lo > hi:
                lo = tcl
                hi = tcl
        elif fx * fx + fy * fy > Rin * Rin:
            continue
        best = float(0.0)
        if hi - lo < 1e-7:
            best = envelope(fx, fy, a[2], dx, dy, dz, lo, kind, R, corner, cot, segA, segB, nseg)
        else:
            x1 = hi - phi * (hi - lo)
            x2 = lo + phi * (hi - lo)
            g1 = envelope(fx, fy, a[2], dx, dy, dz, x1, kind, R, corner, cot, segA, segB, nseg)
            g2 = envelope(fx, fy, a[2], dx, dy, dz, x2, kind, R, corner, cot, segA, segB, nseg)
            for it in range(iters):
                if hi - lo > ttol:
                    if g1 > g2:
                        lo = x1
                        x1 = x2
                        g1 = g2
                        x2 = lo + phi * (hi - lo)
                        g2 = envelope(fx, fy, a[2], dx, dy, dz, x2, kind, R, corner, cot, segA, segB, nseg)
                    else:
                        hi = x2
                        x2 = x1
                        g2 = g1
                        x1 = hi - phi * (hi - lo)
                        g1 = envelope(fx, fy, a[2], dx, dy, dz, x1, kind, R, corner, cot, segA, segB, nseg)
            glo = envelope(fx, fy, a[2], dx, dy, dz, lo, kind, R, corner, cot, segA, segB, nseg)
            ghi = envelope(fx, fy, a[2], dx, dy, dz, hi, kind, R, corner, cot, segA, segB, nseg)
            best = wp.min(wp.min(glo, ghi), wp.min(g1, g2))
        hv = wp.min(hv, best)
    h[c] = hv
