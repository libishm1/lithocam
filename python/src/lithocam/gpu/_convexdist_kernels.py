# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Warp kernels of lithocam.gpu.convexdist: distance between convex shapes by GJK with a rigorous bracket, in float32.

A shape is a vertex set (kind 0) or a cylinder along its local z axis (kind 1: radius, half length), with a pose
(R, t). GJK iterates on the Minkowski difference A - B. With v the closest point of the simplex to the origin and
u = v / |v|:
    UB = |v|                         the simplex lies in A - B, so the distance is at most |v|;
    LB = max over iterations of u.w  w the support of A - B along -v, so every point x of A - B has |x| >= u.x >= u.w.
Both hold in exact arithmetic. The iteration stops when UB - LB <= tol, when LB is over the caller's threshold (the
pair is proven clear), on intersection (UB = LB = 0), or when UB stops falling. Only LB is used to clear a sample,
so a stall or a non-finite value can only keep a pair from being cleared. When the origin is inside the Minkowski
difference GJK returns its tetrahedron (status 2) and EPA (below) brackets the penetration depth for the contact
verdicts; UB is also used for a separated pair under its clearance (pair_verdict).

Frames. The caller passes both poses in a pair-local frame (origin at the centre of the world piece) so that the
float32 coordinates stay small. A mesh body is stored re-centred on its bounding box; its pose is that of the centre.
"""
from __future__ import annotations

import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.func
def sup_cyl(d: wp.vec3, r: float, hl: float):
    dxy = wp.sqrt(d[0] * d[0] + d[1] * d[1])
    sx = float(0.0)
    sy = float(0.0)
    if dxy > 1e-20:
        sx = r * d[0] / dxy
        sy = r * d[1] / dxy
    z = hl
    if d[2] < 0.0:
        z = -hl
    return wp.vec3(sx, sy, z)


@wp.func
def sup_mesh(d: wp.vec3, verts: wp.array(dtype=wp.vec3), i0: int, i1: int):
    best = verts[i0]
    bd = wp.dot(best, d)
    for i in range(i0 + 1, i1):
        p = verts[i]
        dd = wp.dot(p, d)
        if dd > bd:
            bd = dd
            best = p
    return best


@wp.func
def support(kind: int, r: float, hl: float, i0: int, i1: int, verts: wp.array(dtype=wp.vec3), R: wp.mat33,
            t: wp.vec3, d: wp.vec3):
    """The point of the shape (pose R, t) farthest along the world direction d."""
    dl = wp.transpose(R) * d
    p = wp.vec3(0.0, 0.0, 0.0)
    if kind == 0:
        p = sup_mesh(dl, verts, i0, i1)
    else:
        p = sup_cyl(dl, r, hl)
    return R * p + t


@wp.func
def tri_closest(a: wp.vec3, b: wp.vec3, c: wp.vec3):
    # barycentric weights of the point of triangle abc closest to the origin (Ericson 2005, 5.1.5)
    ab = b - a
    ac = c - a
    ap = -a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return wp.vec3(1.0, 0.0, 0.0)
    bp = -b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return wp.vec3(0.0, 1.0, 0.0)
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return wp.vec3(1.0 - v, v, 0.0)
    cp = -c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return wp.vec3(0.0, 0.0, 1.0)
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return wp.vec3(1.0 - w, 0.0, w)
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return wp.vec3(0.0, 1.0 - w, w)
    den = va + vb + vc
    if wp.abs(den) < 1e-30:
        # degenerate (collinear) triangle: the vertex nearest the origin
        na = wp.dot(a, a)
        nb = wp.dot(b, b)
        nc = wp.dot(c, c)
        if na <= nb and na <= nc:
            return wp.vec3(1.0, 0.0, 0.0)
        if nb <= nc:
            return wp.vec3(0.0, 1.0, 0.0)
        return wp.vec3(0.0, 0.0, 1.0)
    inv = 1.0 / den
    v = vb * inv
    w = vc * inv
    return wp.vec3(1.0 - v - w, v, w)


@wp.func
def face_out(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3):
    # 1 when the origin is on the other side of plane abc from d, or the tetrahedron is flat; else 0
    n = wp.cross(b - a, c - a)
    sp = wp.dot(-a, n)
    sd = wp.dot(d - a, n)
    r = int(0)
    if sp * sd < 0.0:
        r = 1
    if wp.abs(sd) < 1e-14 * (wp.dot(n, n) + 1e-30):
        r = 1
    return r


@wp.func
def simplex_closest(n: int, s0: wp.vec3, s1: wp.vec3, s2: wp.vec3, s3: wp.vec3):
    # weights of the closest point of the simplex to the origin; w[0] < 0 when the origin is inside the tetrahedron
    w = wp.vec4(0.0, 0.0, 0.0, 0.0)
    if n == 1:
        w = wp.vec4(1.0, 0.0, 0.0, 0.0)
    elif n == 2:
        ab = s1 - s0
        den = wp.dot(ab, ab)
        tt = float(0.0)
        if den > 1e-30:
            tt = wp.clamp(-wp.dot(s0, ab) / den, 0.0, 1.0)
        w = wp.vec4(1.0 - tt, tt, 0.0, 0.0)
    elif n == 3:
        t3 = tri_closest(s0, s1, s2)
        w = wp.vec4(t3[0], t3[1], t3[2], 0.0)
    else:
        o0 = face_out(s0, s1, s2, s3)
        o1 = face_out(s0, s2, s3, s1)
        o2 = face_out(s0, s3, s1, s2)
        o3 = face_out(s1, s3, s2, s0)
        if o0 + o1 + o2 + o3 == 0:
            w = wp.vec4(-1.0, 0.0, 0.0, 0.0)
        else:
            best = float(1e30)
            if o0 == 1:
                t = tri_closest(s0, s1, s2)
                p = t[0] * s0 + t[1] * s1 + t[2] * s2
                q = wp.dot(p, p)
                if q < best:
                    best = q
                    w = wp.vec4(t[0], t[1], t[2], 0.0)
            if o1 == 1:
                t = tri_closest(s0, s2, s3)
                p = t[0] * s0 + t[1] * s2 + t[2] * s3
                q = wp.dot(p, p)
                if q < best:
                    best = q
                    w = wp.vec4(t[0], 0.0, t[1], t[2])
            if o2 == 1:
                t = tri_closest(s0, s3, s1)
                p = t[0] * s0 + t[1] * s3 + t[2] * s1
                q = wp.dot(p, p)
                if q < best:
                    best = q
                    w = wp.vec4(t[0], t[2], 0.0, t[1])
            if o3 == 1:
                t = tri_closest(s1, s3, s2)
                p = t[0] * s1 + t[1] * s3 + t[2] * s2
                q = wp.dot(p, p)
                if q < best:
                    best = q
                    w = wp.vec4(0.0, t[0], t[2], t[1])
    return w


@wp.func
def gjk(kA: int, rA: float, hA: float, a0: int, a1: int, averts: wp.array(dtype=wp.vec3), RA: wp.mat33, tA: wp.vec3,
        kB: int, rB: float, hB: float, b0: int, b1: int, bverts: wp.array(dtype=wp.vec3), RB: wp.mat33, tB: wp.vec3,
        thr: float, tol: float, maxit: int):
    """((lb, ub, iterations, status), s0, s1, s2, s3) with lb <= distance(A, B) <= ub in exact arithmetic. Stops early
    once lb > thr. status 0: separated (ub the simplex distance), 1: the simplex reaches the origin (ub = |v| < 1e-8, a
    rigorous bound), 2: the origin is inside the tetrahedron s0..s3 of points of A - B (lb = ub = 0, penetration)."""
    d0 = tB - tA
    dn = wp.length(d0)
    if dn < 1e-12:
        d0 = wp.vec3(1.0, 0.0, 0.0)
    else:
        d0 = d0 / dn
    s0 = support(kA, rA, hA, a0, a1, averts, RA, tA, d0) - support(kB, rB, hB, b0, b1, bverts, RB, tB, -d0)
    s1 = s0
    s2 = s0
    s3 = s0
    n = int(1)
    v = s0
    ub = wp.length(v)
    lb = float(0.0)
    it = int(0)
    status = float(0.0)
    for k in range(maxit):
        it = k + 1
        vv = wp.dot(v, v)
        if vv < 1e-16:
            ub = wp.sqrt(vv)
            lb = 0.0
            status = 1.0
            break
        u = v / wp.sqrt(vv)
        w = support(kA, rA, hA, a0, a1, averts, RA, tA, -u) - support(kB, rB, hB, b0, b1, bverts, RB, tB, u)
        lk = wp.dot(u, w)
        if lk > lb:
            lb = lk
        if lb > thr:
            break
        if ub - lb <= tol:
            break
        if n == 1:
            s1 = w
        elif n == 2:
            s2 = w
        else:
            s3 = w
        n = n + 1
        wt = simplex_closest(n, s0, s1, s2, s3)
        if wt[0] < 0.0:
            ub = 0.0
            lb = 0.0
            status = 2.0
            break
        vn = wt[0] * s0 + wt[1] * s1 + wt[2] * s2 + wt[3] * s3
        ubn = wp.length(vn)
        t0 = s0
        t1 = s1
        t2 = s2
        k2 = int(0)
        if wt[0] > 0.0:
            t0 = s0
            k2 = 1
        if wt[1] > 0.0:
            if k2 == 0:
                t0 = s1
            else:
                t1 = s1
            k2 = k2 + 1
        if wt[2] > 0.0:
            if k2 == 0:
                t0 = s2
            elif k2 == 1:
                t1 = s2
            else:
                t2 = s2
            k2 = k2 + 1
        if wt[3] > 0.0:
            if k2 == 0:
                t0 = s3
            elif k2 == 1:
                t1 = s3
            else:
                t2 = s3
            k2 = k2 + 1
        if ubn >= ub - 1e-9:
            if ubn < ub:
                ub = ubn
            break
        ub = ubn
        v = vn
        s0 = t0
        s1 = t1
        s2 = t2
        n = k2
        if n == 0:
            break
    return wp.vec4(lb, ub, float(it), status), s0, s1, s2, s3


@wp.kernel
def broadphase(Rm: wp.array3d(dtype=wp.mat33), tm: wp.array3d(dtype=wp.vec3), half: wp.array(dtype=wp.vec3),
               thr: wp.array2d(dtype=float), pw0: wp.array(dtype=int), pw1: wp.array(dtype=int),
               plo: wp.array(dtype=wp.vec3), phi: wp.array(dtype=wp.vec3), nw: int, nb: int, pad: float, maxc: int,
               counter: wp.array(dtype=int), cand_t: wp.array(dtype=int), cand_p: wp.array(dtype=int),
               notclear: wp.array(dtype=int)):
    """One thread per (sample, world link, body): the world pieces whose box, grown by the pair's threshold and pad (float32 rounding of the boxes), meets the
    body's world-aligned box. A piece is skipped only when its box is separated from the body's by more than the
    threshold on some axis (an explicit comparison, so a NaN never skips a piece); the others are candidates."""
    tid = wp.tid()
    s = tid // (nw * nb)
    r = tid - s * nw * nb
    w = r // nb
    b = r - w * nb
    th = thr[w, b]
    if th < 0.0:
        return                                   # the pair is not checked (allowed, or not a Bullet pair)
    R = Rm[s, w, b]
    c = tm[s, w, b]
    h = half[b]
    ex = wp.abs(R[0, 0]) * h[0] + wp.abs(R[0, 1]) * h[1] + wp.abs(R[0, 2]) * h[2] + th + pad
    ey = wp.abs(R[1, 0]) * h[0] + wp.abs(R[1, 1]) * h[1] + wp.abs(R[1, 2]) * h[2] + th + pad
    ez = wp.abs(R[2, 0]) * h[0] + wp.abs(R[2, 1]) * h[1] + wp.abs(R[2, 2]) * h[2] + th + pad
    lo = wp.vec3(c[0] - ex, c[1] - ey, c[2] - ez)
    hi = wp.vec3(c[0] + ex, c[1] + ey, c[2] + ez)
    ok = wp.isfinite(lo[0]) and wp.isfinite(lo[1]) and wp.isfinite(lo[2]) and wp.isfinite(hi[0]) and \
        wp.isfinite(hi[1]) and wp.isfinite(hi[2])
    if not ok:
        wp.atomic_max(notclear, s, 1)
        return
    for p in range(pw0[w], pw1[w]):
        a = plo[p]
        e = phi[p]
        sep = (lo[0] > e[0]) or (hi[0] < a[0]) or (lo[1] > e[1]) or (hi[1] < a[1]) or (lo[2] > e[2]) or (hi[2] < a[2])
        if not sep:
            k = wp.atomic_add(counter, 0, 1)
            if k < maxc:
                cand_t[k] = tid
                cand_p[k] = p
            else:
                wp.atomic_max(notclear, s, 1)    # no room to test it: the sample cannot be cleared


# ----------------------------------------------------------------------------------------------- penetration (EPA)
# EPA on the Minkowski difference M = A - B when GJK ends with the origin inside a tetrahedron of points of M. The
# polytope P (vertices are points of M, faces a closed triangulated convex surface) is inside M, so:
#     depth >= LB = the least distance from the origin to a face plane of P (origin inside P: the ball of radius LB is in P)
#     depth <= UB = n.w for any unit n and w the support point of M along n (the ray from the origin along n leaves M by then).
# LB is accepted only after epa_verify has checked, on the final polytope, that every directed edge has exactly one
# reverse edge, that the faces number 2 V - 4, and that every vertex lies on the inner side of every face plane (to
# 1e-5 m). The reported LB is lowered by `slack` (1.5e-5 m: that check, plus float32 rounding of the planes). A polytope
# that cannot be built or verified (a sliver face, a full buffer, a non-finite value) reports status 0: no bracket.
EPA_MAXV = 64
EPA_MAXF = 128


@wp.func
def face_has_edge(a: int, b: int, c: int, p: int, q: int):
    r = int(0)
    if a == p and b == q:
        r = 1
    if b == p and c == q:
        r = 1
    if c == p and a == q:
        r = 1
    return r


@wp.func
def tetra_depth(s0: wp.vec3, s1: wp.vec3, s2: wp.vec3, s3: wp.vec3):
    """The least distance from the origin to a face plane of the tetrahedron s0..s3 (positive when the origin is
    inside it), -1 for a degenerate or non-finite tetrahedron. The tetrahedron is in M, so this is a lower bound of the
    penetration depth."""
    c0 = 0.25 * (s0 + s1 + s2 + s3)
    dm = float(1e30)
    ok = int(1)
    for f in range(4):
        a = s0
        b = s1
        c = s2
        if f == 1:
            a = s0
            b = s2
            c = s3
        if f == 2:
            a = s0
            b = s3
            c = s1
        if f == 3:
            a = s1
            b = s3
            c = s2
        n = wp.cross(b - a, c - a)
        ln = wp.length(n)
        if ln > 1e-4 * wp.length(b - a) * wp.length(c - a) and ln > 1e-18:
            n = n / ln
            if wp.dot(n, a - c0) < 0.0:
                n = -n
            d = wp.dot(n, a)
            if d < dm:
                dm = d
        else:
            ok = 0
    r = float(-1.0)
    if ok == 1 and wp.isfinite(dm):
        r = dm
    return r


@wp.func
def add_face(idx: int, i: int, j: int, k: int, flip: int, bv: int, bf: int, c0: wp.vec3,
             sv: wp.array(dtype=wp.vec3), fa: wp.array(dtype=int), fb: wp.array(dtype=int), fc: wp.array(dtype=int),
             fnr: wp.array(dtype=wp.vec3), fd: wp.array(dtype=float)):
    """Face (i, j, k) of the polytope in slot idx, outward from c0 (flip: the winding may be swapped to make it so).
    1 on success, 0 for a sliver, a non-finite value or an inward face."""
    jj = int(j)
    kk = int(k)
    a = sv[bv + i]
    b = sv[bv + jj]
    c = sv[bv + kk]
    n = wp.cross(b - a, c - a)
    ln = wp.length(n)
    ok = int(0)
    if ln > 1e-4 * wp.length(b - a) * wp.length(c - a) and ln > 1e-18:
        n = n / ln
        sd = wp.dot(n, a - c0)
        if flip == 1 and sd < 0.0:
            n = -n
            jj = k
            kk = j
            sd = -sd
        if sd > 0.0:
            fa[bf + idx] = i
            fb[bf + idx] = jj
            fc[bf + idx] = kk
            fnr[bf + idx] = n
            fd[bf + idx] = wp.dot(n, sv[bv + i])
            ok = 1
    return ok


@wp.func
def epa_verify(nv: int, nf: int, bv: int, bf: int, tolv: float, sv: wp.array(dtype=wp.vec3), fa: wp.array(dtype=int),
               fb: wp.array(dtype=int), fc: wp.array(dtype=int), fnr: wp.array(dtype=wp.vec3),
               fd: wp.array(dtype=float)):
    ok = int(1)
    used = int(0)
    for v in range(nv):
        u = int(0)
        for f in range(nf):
            if fa[bf + f] == v or fb[bf + f] == v or fc[bf + f] == v:
                u = 1
        used = used + u
    if nf != 2 * used - 4:
        ok = 0
    for f in range(nf):
        if ok == 0:
            break
        a = fa[bf + f]
        b = fb[bf + f]
        c = fc[bf + f]
        for e in range(3):
            p = int(a)
            q = int(b)
            if e == 1:
                p = b
                q = c
            if e == 2:
                p = c
                q = a
            nrev = int(0)
            nsame = int(0)
            for g in range(nf):
                ga = fa[bf + g]
                gb = fb[bf + g]
                gc = fc[bf + g]
                nrev = nrev + face_has_edge(ga, gb, gc, q, p)
                nsame = nsame + face_has_edge(ga, gb, gc, p, q)
            if nrev != 1 or nsame != 1:
                ok = 0
    if ok == 1:
        for g in range(nf):
            for v in range(nv):
                if wp.dot(fnr[bf + g], sv[bv + v]) - fd[bf + g] > tolv:
                    ok = 0
    return ok


@wp.func
def epa(kA: int, rA: float, hA: float, a0: int, a1: int, averts: wp.array(dtype=wp.vec3), RA: wp.mat33, tA: wp.vec3,
        kB: int, rB: float, hB: float, b0: int, b1: int, bverts: wp.array(dtype=wp.vec3), RB: wp.mat33, tB: wp.vec3,
        target: float, tol: float, slack: float, maxit: int, bv: int, bf: int, maxv: int, maxf: int,
        sv: wp.array(dtype=wp.vec3), fa: wp.array(dtype=int), fb: wp.array(dtype=int), fc: wp.array(dtype=int),
        fnr: wp.array(dtype=wp.vec3), fd: wp.array(dtype=float), fvis: wp.array(dtype=int),
        hea: wp.array(dtype=int), heb: wp.array(dtype=int)):
    """The slot's four starting points are sv[bv..bv+3]. Returns (lb, ub, iterations, status): status 2 when
    lb > target (the caller's claim), 1 for a valid bracket lb <= depth <= ub, 0 for no bracket (lb = -1)."""
    c0 = 0.25 * (sv[bv] + sv[bv + 1] + sv[bv + 2] + sv[bv + 3])
    nv = int(4)
    nf = int(4)
    ok = add_face(0, 0, 1, 2, 1, bv, bf, c0, sv, fa, fb, fc, fnr, fd)
    ok = ok * add_face(1, 0, 2, 3, 1, bv, bf, c0, sv, fa, fb, fc, fnr, fd)
    ok = ok * add_face(2, 0, 3, 1, 1, bv, bf, c0, sv, fa, fb, fc, fnr, fd)
    ok = ok * add_face(3, 1, 3, 2, 1, bv, bf, c0, sv, fa, fb, fc, fnr, fd)
    lb = float(-1.0)
    ub = float(1e30)
    it = int(0)
    status = float(0.0)
    done = int(0)
    if ok == 0:
        done = 2
    for k in range(maxit):
        if done != 0:
            break
        it = k + 1
        fm = int(0)
        dm = float(fd[bf])
        for f in range(1, nf):
            if fd[bf + f] < dm:
                dm = fd[bf + f]
                fm = f
        if not (dm > 0.0):
            done = 2
            break
        lb = dm
        if lb - slack > target:
            done = 1
            break
        n = fnr[bf + fm]
        w = support(kA, rA, hA, a0, a1, averts, RA, tA, n) - support(kB, rB, hB, b0, b1, bverts, RB, tB, -n)
        h = wp.dot(w, n)
        if not wp.isfinite(h):
            done = 2
            break
        if h < ub:
            ub = h
        if h - dm <= tol:
            done = 1
            break
        nvis = int(0)
        for f in range(nf):
            vf = int(0)
            if wp.dot(fnr[bf + f], w) - fd[bf + f] > 1e-9:
                vf = 1
            fvis[bf + f] = vf
            nvis = nvis + vf
        nh = int(0)
        for f in range(nf):
            if fvis[bf + f] == 1:
                a = fa[bf + f]
                b = fb[bf + f]
                c = fc[bf + f]
                for e in range(3):
                    p = int(a)
                    q = int(b)
                    if e == 1:
                        p = b
                        q = c
                    if e == 2:
                        p = c
                        q = a
                    rev = int(0)
                    for g in range(nf):
                        if g != f and fvis[bf + g] == 1:
                            rev = rev + face_has_edge(fa[bf + g], fb[bf + g], fc[bf + g], q, p)
                    if rev == 0:
                        if nh < maxf:
                            hea[bf + nh] = p
                            heb[bf + nh] = q
                        nh = nh + 1
        if nh > maxf or nf - nvis + nh > maxf or nv + 1 > maxv or nh < 3:
            done = 1                                   # no room (or no horizon): the polytope is intact, the bracket wide
            break
        j = int(0)
        for f in range(nf):
            if fvis[bf + f] == 0:
                if j != f:
                    fa[bf + j] = fa[bf + f]
                    fb[bf + j] = fb[bf + f]
                    fc[bf + j] = fc[bf + f]
                    fnr[bf + j] = fnr[bf + f]
                    fd[bf + j] = fd[bf + f]
                j = j + 1
        nf = j
        sv[bv + nv] = w
        wi = nv
        nv = nv + 1
        bad = int(0)
        for q2 in range(nh):
            bad = bad + 1 - add_face(nf, hea[bf + q2], heb[bf + q2], wi, 0, bv, bf, c0, sv, fa, fb, fc, fnr, fd)
            nf = nf + 1
        if bad > 0:
            done = 2
            break
    if done == 0:                                      # the iteration cap: bracket from the final polytope
        dm = float(fd[bf])
        for f in range(1, nf):
            if fd[bf + f] < dm:
                dm = fd[bf + f]
        if dm > 0.0:
            lb = dm
            done = 1
        else:
            done = 2
    if done == 1:
        if epa_verify(nv, nf, bv, bf, 1e-5, sv, fa, fb, fc, fnr, fd) == 1:
            status = 1.0
            if lb - slack > target:
                status = 2.0
        else:
            done = 2
    if done == 2:
        return wp.vec4(-1.0, 1e30, float(it), 0.0)
    return wp.vec4(lb - slack, ub, float(it), status)


# -------------------------------------------------------------------------------------------------- verdict of a pair
@wp.func
def pair_verdict(res: wp.vec4, s0: wp.vec3, s1: wp.vec3, s2: wp.vec3, s3: wp.vec3, th: float, clr: float,
                 msafe: float, slack: float, s: int, ia: int, ib: int, RA: wp.mat33, tA: wp.vec3, RB: wp.mat33,
                 tB: wp.vec3, mode: int, notclear: wp.array(dtype=int), contact: wp.array(dtype=int),
                 ovc: wp.array(dtype=int), ovcap: int, ov_s: wp.array(dtype=int), ov_ia: wp.array(dtype=int),
                 ov_ib: wp.array(dtype=int), ov_need: wp.array(dtype=float), ov_RA: wp.array(dtype=wp.mat33),
                 ov_tA: wp.array(dtype=wp.vec3), ov_RB: wp.array(dtype=wp.mat33), ov_tB: wp.array(dtype=wp.vec3),
                 sv: wp.array(dtype=wp.vec3), maxv: int):
    """The pair's two verdicts. Clear: the sample is flagged unless lb > th (th = clearance + margin). Contact (mode 1):
    the pair is certainly under its clearance by more than the margin m, that is UB - clearance < -m, where UB is the
    GJK upper bound of a separated pair and -depth_LB of an overlapping one. An overlapping pair is decided here when
    the tetrahedron alone proves it (a clearance over m: any positive depth is enough) and otherwise queued for EPA."""
    if not (res[0] > th):
        wp.atomic_max(notclear, s, 1)
    if mode == 1:
        if int(res[3]) < 2:
            if res[1] < clr - msafe:
                wp.atomic_max(contact, s, 1)
        else:
            need = msafe - clr
            claimed = int(0)
            if need < 0.0:
                if tetra_depth(s0, s1, s2, s3) - slack > 0.0:
                    wp.atomic_max(contact, s, 1)
                    claimed = 1
            if claimed == 0 and contact[s] == 0:
                slot = wp.atomic_add(ovc, 0, 1)
                if slot < ovcap:
                    ov_s[slot] = s
                    ov_ia[slot] = ia
                    ov_ib[slot] = ib
                    ov_need[slot] = need
                    ov_RA[slot] = RA
                    ov_tA[slot] = tA
                    ov_RB[slot] = RB
                    ov_tB[slot] = tB
                    sv[slot * maxv] = s0
                    sv[slot * maxv + 1] = s1
                    sv[slot * maxv + 2] = s2
                    sv[slot * maxv + 3] = s3


@wp.kernel
def clear_pairs(cand_t: wp.array(dtype=int), cand_p: wp.array(dtype=int), counter: wp.array(dtype=int), maxc: int,
                nw: int, nb: int, Rm: wp.array3d(dtype=wp.mat33), tm: wp.array3d(dtype=wp.vec3),
                bkind: wp.array(dtype=int), brad: wp.array(dtype=float), bhl: wp.array(dtype=float),
                bv0: wp.array(dtype=int), bv1: wp.array(dtype=int), bverts: wp.array(dtype=wp.vec3),
                thr: wp.array2d(dtype=float), clr: wp.array2d(dtype=float), pkind: wp.array(dtype=int),
                pcen: wp.array(dtype=wp.vec3), prot: wp.array(dtype=wp.mat33), prad: wp.array(dtype=float),
                phl: wp.array(dtype=float), pv0: wp.array(dtype=int), pv1: wp.array(dtype=int),
                pverts: wp.array(dtype=wp.vec3), tol: float, maxit: int, msafe: float, slack: float, mode: int,
                notclear: wp.array(dtype=int), contact: wp.array(dtype=int), ovc: wp.array(dtype=int), ovcap: int,
                ov_s: wp.array(dtype=int), ov_ia: wp.array(dtype=int), ov_ib: wp.array(dtype=int),
                ov_need: wp.array(dtype=float), ov_RA: wp.array(dtype=wp.mat33), ov_tA: wp.array(dtype=wp.vec3),
                ov_RB: wp.array(dtype=wp.mat33), ov_tB: wp.array(dtype=wp.vec3), sv: wp.array(dtype=wp.vec3),
                maxv: int):
    """One thread per candidate pair: GJK in the piece's frame; the sample is flagged (not cleared) unless the pair's
    lower bound is over its threshold (a NaN fails the comparison, so it flags); and, in contact mode, the pair's
    contact verdict (pair_verdict)."""
    i = wp.tid()
    if i >= wp.min(counter[0], maxc):
        return
    tid = cand_t[i]
    p = cand_p[i]
    s = tid // (nw * nb)
    r = tid - s * nw * nb
    w = r // nb
    b = r - w * nb
    th = thr[w, b]
    RA = Rm[s, w, b]
    tA = tm[s, w, b] - pcen[p]
    RB = prot[p]
    tB = wp.vec3(0.0, 0.0, 0.0)
    res, s0, s1, s2, s3 = gjk(bkind[b], brad[b], bhl[b], bv0[b], bv1[b], bverts, RA, tA, pkind[p], prad[p], phl[p],
                              pv0[p], pv1[p], pverts, RB, tB, th, tol, maxit)
    pair_verdict(res, s0, s1, s2, s3, th, clr[w, b], msafe, slack, s, b, p, RA, tA, RB, tB, mode, notclear, contact,
                 ovc, ovcap, ov_s, ov_ia, ov_ib, ov_need, ov_RA, ov_tA, ov_RB, ov_tB, sv, maxv)


@wp.kernel
def self_pairs(Rm: wp.array2d(dtype=wp.mat33), tm: wp.array2d(dtype=wp.vec3), pia: wp.array(dtype=int),
               pib: wp.array(dtype=int), thr: wp.array(dtype=float), clr: wp.array(dtype=float),
               half: wp.array(dtype=wp.vec3), skind: wp.array(dtype=int), srad: wp.array(dtype=float),
               shl: wp.array(dtype=float), sv0: wp.array(dtype=int), sv1: wp.array(dtype=int),
               sverts: wp.array(dtype=wp.vec3), npair: int, pad: float, tol: float, maxit: int, msafe: float,
               slack: float, mode: int, notclear: wp.array(dtype=int), contact: wp.array(dtype=int),
               ovc: wp.array(dtype=int), ovcap: int, ov_s: wp.array(dtype=int), ov_ia: wp.array(dtype=int),
               ov_ib: wp.array(dtype=int), ov_need: wp.array(dtype=float), ov_RA: wp.array(dtype=wp.mat33),
               ov_tA: wp.array(dtype=wp.vec3), ov_RB: wp.array(dtype=wp.mat33), ov_tB: wp.array(dtype=wp.vec3),
               sv: wp.array(dtype=wp.vec3), maxv: int):
    """One thread per (sample, robot-robot pair): body ib's pose R, t in the frame of body ia (its box centre). The
    pair is skipped when the two boxes are separated by more than the threshold on an axis (an explicit comparison,
    so a NaN never skips it); otherwise GJK and pair_verdict, as for a world pair."""
    tid = wp.tid()
    s = tid // npair
    p = tid - s * npair
    a = pia[p]
    b = pib[p]
    th = thr[p]
    R = Rm[s, p]
    c = tm[s, p]
    ha = half[a]
    hb = half[b]
    ex = wp.abs(R[0, 0]) * hb[0] + wp.abs(R[0, 1]) * hb[1] + wp.abs(R[0, 2]) * hb[2] + th + pad
    ey = wp.abs(R[1, 0]) * hb[0] + wp.abs(R[1, 1]) * hb[1] + wp.abs(R[1, 2]) * hb[2] + th + pad
    ez = wp.abs(R[2, 0]) * hb[0] + wp.abs(R[2, 1]) * hb[1] + wp.abs(R[2, 2]) * hb[2] + th + pad
    ok = wp.isfinite(ex) and wp.isfinite(ey) and wp.isfinite(ez) and wp.isfinite(c[0]) and wp.isfinite(c[1]) and \
        wp.isfinite(c[2])
    if not ok:
        wp.atomic_max(notclear, s, 1)
        return
    sep = (c[0] - ex > ha[0]) or (c[0] + ex < -ha[0]) or (c[1] - ey > ha[1]) or (c[1] + ey < -ha[1]) or \
        (c[2] - ez > ha[2]) or (c[2] + ez < -ha[2])
    if sep:
        return
    RA = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    tA = wp.vec3(0.0, 0.0, 0.0)
    res, s0, s1, s2, s3 = gjk(skind[a], srad[a], shl[a], sv0[a], sv1[a], sverts, RA, tA, skind[b], srad[b], shl[b],
                              sv0[b], sv1[b], sverts, R, c, th, tol, maxit)
    pair_verdict(res, s0, s1, s2, s3, th, clr[p], msafe, slack, s, a, b, RA, tA, R, c, mode, notclear, contact, ovc,
                 ovcap, ov_s, ov_ia, ov_ib, ov_need, ov_RA, ov_tA, ov_RB, ov_tB, sv, maxv)


@wp.kernel
def epa_slots(ovc: wp.array(dtype=int), ovcap: int, ov_s: wp.array(dtype=int), ov_ia: wp.array(dtype=int),
              ov_ib: wp.array(dtype=int), ov_need: wp.array(dtype=float), ov_RA: wp.array(dtype=wp.mat33),
              ov_tA: wp.array(dtype=wp.vec3), ov_RB: wp.array(dtype=wp.mat33), ov_tB: wp.array(dtype=wp.vec3),
              akind: wp.array(dtype=int), arad: wp.array(dtype=float), ahl: wp.array(dtype=float),
              av0: wp.array(dtype=int), av1: wp.array(dtype=int), averts: wp.array(dtype=wp.vec3),
              bkind: wp.array(dtype=int), brad: wp.array(dtype=float), bhl: wp.array(dtype=float),
              bv0: wp.array(dtype=int), bv1: wp.array(dtype=int), bverts: wp.array(dtype=wp.vec3), tol: float,
              slack: float, maxit: int, maxv: int, maxf: int, sv: wp.array(dtype=wp.vec3), fa: wp.array(dtype=int),
              fb: wp.array(dtype=int), fc: wp.array(dtype=int), fnr: wp.array(dtype=wp.vec3),
              fd: wp.array(dtype=float), fvis: wp.array(dtype=int), hea: wp.array(dtype=int),
              heb: wp.array(dtype=int), contact: wp.array(dtype=int)):
    """One thread per queued overlapping pair: EPA from the stored tetrahedron; the sample is a GPU contact when the
    depth lower bound is over the pair's need (m - clearance, and over zero)."""
    i = wp.tid()
    if i >= wp.min(ovc[0], ovcap):
        return
    s = ov_s[i]
    if contact[s] != 0:
        return
    a = ov_ia[i]
    b = ov_ib[i]
    target = wp.max(ov_need[i], 0.0)
    res = epa(akind[a], arad[a], ahl[a], av0[a], av1[a], averts, ov_RA[i], ov_tA[i], bkind[b], brad[b], bhl[b],
              bv0[b], bv1[b], bverts, ov_RB[i], ov_tB[i], target, tol, slack, maxit, i * maxv, i * maxf, maxv, maxf,
              sv, fa, fb, fc, fnr, fd, fvis, hea, heb)
    if res[3] > 1.5:
        wp.atomic_max(contact, s, 1)


@wp.kernel
def pair_bounds(kA: wp.array(dtype=int), rA: wp.array(dtype=float), hA: wp.array(dtype=float),
                a0: wp.array(dtype=int), a1: wp.array(dtype=int), averts: wp.array(dtype=wp.vec3),
                RA: wp.array(dtype=wp.mat33), tA: wp.array(dtype=wp.vec3), kB: wp.array(dtype=int),
                rB: wp.array(dtype=float), hB: wp.array(dtype=float), b0: wp.array(dtype=int),
                b1: wp.array(dtype=int), bverts: wp.array(dtype=wp.vec3), RB: wp.array(dtype=wp.mat33),
                tB: wp.array(dtype=wp.vec3), thr: float, tol: float, maxit: int, out: wp.array(dtype=wp.vec3)):
    """Explicit pairs (tests and the study): out[i] = (lb, ub, iterations)."""
    i = wp.tid()
    res, s0, s1, s2, s3 = gjk(kA[i], rA[i], hA[i], a0[i], a1[i], averts, RA[i], tA[i], kB[i], rB[i], hB[i], b0[i],
                              b1[i], bverts, RB[i], tB[i], thr, tol, maxit)
    out[i] = wp.vec3(res[0], res[1], res[2])


@wp.kernel
def pair_depth(kA: wp.array(dtype=int), rA: wp.array(dtype=float), hA: wp.array(dtype=float),
               a0: wp.array(dtype=int), a1: wp.array(dtype=int), averts: wp.array(dtype=wp.vec3),
               RA: wp.array(dtype=wp.mat33), tA: wp.array(dtype=wp.vec3), kB: wp.array(dtype=int),
               rB: wp.array(dtype=float), hB: wp.array(dtype=float), b0: wp.array(dtype=int),
               b1: wp.array(dtype=int), bverts: wp.array(dtype=wp.vec3), RB: wp.array(dtype=wp.mat33),
               tB: wp.array(dtype=wp.vec3), tol: float, slack: float, maxit: int, epa_maxit: int, maxv: int,
               maxf: int, sv: wp.array(dtype=wp.vec3), fa: wp.array(dtype=int), fb: wp.array(dtype=int),
               fc: wp.array(dtype=int), fnr: wp.array(dtype=wp.vec3), fd: wp.array(dtype=float),
               fvis: wp.array(dtype=int), hea: wp.array(dtype=int), heb: wp.array(dtype=int),
               out: wp.array(dtype=wp.vec4)):
    """Explicit pairs (tests): out[i] = (lb, ub, epa iterations, code). code -1: separated, -2: touching (no depth),
    0: overlapping but no bracket, 1: overlapping, depth in [lb, ub] (full convergence, no early claim)."""
    i = wp.tid()
    res, s0, s1, s2, s3 = gjk(kA[i], rA[i], hA[i], a0[i], a1[i], averts, RA[i], tA[i], kB[i], rB[i], hB[i], b0[i],
                              b1[i], bverts, RB[i], tB[i], 1e30, tol, maxit)
    if int(res[3]) == 0:
        out[i] = wp.vec4(res[0], res[1], res[2], -1.0)
    elif int(res[3]) == 1:
        out[i] = wp.vec4(res[0], res[1], res[2], -2.0)
    else:
        sv[i * maxv] = s0
        sv[i * maxv + 1] = s1
        sv[i * maxv + 2] = s2
        sv[i * maxv + 3] = s3
        e = epa(kA[i], rA[i], hA[i], a0[i], a1[i], averts, RA[i], tA[i], kB[i], rB[i], hB[i], b0[i], b1[i], bverts,
                RB[i], tB[i], 1e30, tol, slack, epa_maxit, i * maxv, i * maxf, maxv, maxf, sv, fa, fb, fc, fnr, fd,
                fvis, hea, heb)
        out[i] = wp.vec4(e[0], e[1], e[2], e[3])
