# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Warp kernels of the GPU swept clear (lithocam.gpu.swept): conservative advancement on the GJK lower bound.

Same layout as _convexdist_kernels.broadphase and clear_pairs (one thread per sample, world link, body; then one thread
per candidate pair), with two changes. Each pair has a motion rate (metres of relative displacement per unit of the
segment parameter, an upper bound built on the host from the joint deltas), a constant offset (metres added to the
threshold for the whole segment) and each sample a step `tau` (a segment
parameter span). A pair is proven clear over [t, t + tau] when lb - thr - off > rate * tau. The kernels return, per sample, the
largest span proven for every pair: min over pairs of (lb - thr - off) / rate, never above tau, and -1 when any pair is not
proven (a non-finite pose, a full candidate buffer, lb not over thr).
"""
import warp as wp

from ._convexdist_kernels import gjk


@wp.kernel
def sw_broadphase(Rm: wp.array3d(dtype=wp.mat33), tm: wp.array3d(dtype=wp.vec3), half: wp.array(dtype=wp.vec3),
                  thr: wp.array2d(dtype=float), rate: wp.array3d(dtype=float), off: wp.array3d(dtype=float),
                  tau: wp.array(dtype=float), pw0: wp.array(dtype=int), pw1: wp.array(dtype=int), plo: wp.array(dtype=wp.vec3),
                  phi: wp.array(dtype=wp.vec3), nw: int, nb: int, pad: float, maxc: int,
                  counter: wp.array(dtype=int), cand_t: wp.array(dtype=int), cand_p: wp.array(dtype=int),
                  adv: wp.array(dtype=float)):
    """The pieces whose box, grown by thr + rate * tau and the pad, meets the body's world-aligned box. A piece skipped
    here is farther than thr + rate * tau, so the pair is clear over the whole step."""
    tid = wp.tid()
    s = tid // (nw * nb)
    r = tid - s * nw * nb
    w = r // nb
    b = r - w * nb
    th = thr[w, b]
    if th < 0.0:
        return
    th = th + off[s, w, b]
    reach = th + rate[s, w, b] * tau[s]
    R = Rm[s, w, b]
    c = tm[s, w, b]
    h = half[b]
    ex = wp.abs(R[0, 0]) * h[0] + wp.abs(R[0, 1]) * h[1] + wp.abs(R[0, 2]) * h[2] + reach + pad
    ey = wp.abs(R[1, 0]) * h[0] + wp.abs(R[1, 1]) * h[1] + wp.abs(R[1, 2]) * h[2] + reach + pad
    ez = wp.abs(R[2, 0]) * h[0] + wp.abs(R[2, 1]) * h[1] + wp.abs(R[2, 2]) * h[2] + reach + pad
    lo = wp.vec3(c[0] - ex, c[1] - ey, c[2] - ez)
    hi = wp.vec3(c[0] + ex, c[1] + ey, c[2] + ez)
    ok = wp.isfinite(lo[0]) and wp.isfinite(lo[1]) and wp.isfinite(lo[2]) and wp.isfinite(hi[0]) and \
        wp.isfinite(hi[1]) and wp.isfinite(hi[2]) and wp.isfinite(reach)
    if not ok:
        wp.atomic_min(adv, s, -1.0)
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
                wp.atomic_min(adv, s, -1.0)


@wp.kernel
def sw_pairs(cand_t: wp.array(dtype=int), cand_p: wp.array(dtype=int), counter: wp.array(dtype=int), maxc: int,
             nw: int, nb: int, Rm: wp.array3d(dtype=wp.mat33), tm: wp.array3d(dtype=wp.vec3),
             bkind: wp.array(dtype=int), brad: wp.array(dtype=float), bhl: wp.array(dtype=float),
             bv0: wp.array(dtype=int), bv1: wp.array(dtype=int), bverts: wp.array(dtype=wp.vec3),
             thr: wp.array2d(dtype=float), rate: wp.array3d(dtype=float), off: wp.array3d(dtype=float),
             tau: wp.array(dtype=float), pkind: wp.array(dtype=int), pcen: wp.array(dtype=wp.vec3), prot: wp.array(dtype=wp.mat33),
             prad: wp.array(dtype=float), phl: wp.array(dtype=float), pv0: wp.array(dtype=int),
             pv1: wp.array(dtype=int), pverts: wp.array(dtype=wp.vec3), tol: float, maxit: int,
             adv: wp.array(dtype=float)):
    """One thread per candidate pair: GJK in the piece's frame, stopping once lb > thr + rate * tau. The sample's span
    is lowered to (lb - thr) / rate. A NaN fails the comparison and gives -1."""
    i = wp.tid()
    if i >= wp.min(counter[0], maxc):
        return
    tid = cand_t[i]
    p = cand_p[i]
    s = tid // (nw * nb)
    r = tid - s * nw * nb
    w = r // nb
    b = r - w * nb
    th = thr[w, b] + off[s, w, b]
    rt = rate[s, w, b]
    # gjk returns ((lb, ub, iterations, status), s0, s1, s2, s3) since the EPA contact work (9f13f93); only the bounds
    # are used here: a pair in penetration has lb = 0 and fails the test below
    out, s0, s1, s2, s3 = gjk(bkind[b], brad[b], bhl[b], bv0[b], bv1[b], bverts, Rm[s, w, b], tm[s, w, b] - pcen[p],
                              pkind[p], prad[p], phl[p], pv0[p], pv1[p], pverts, prot[p], wp.vec3(0.0, 0.0, 0.0),
                              th + rt * tau[s], tol, maxit)
    a = float(-1.0)
    if out[0] > th:
        a = tau[s]
        if rt > 1.0e-12:
            a = wp.min(tau[s], (out[0] - th) / rt)
    wp.atomic_min(adv, s, a)
