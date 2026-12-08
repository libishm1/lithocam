# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""GPU swept clear: conservative advancement on the GJK lower bound (Bullet-free path, step 3, clears only).

The rule (owner, 2026-12-03). Bullet decides every contact. The GPU may only CLEAR a motion segment, and only when it
proves the whole segment clear of every world link. A segment that is not proven goes to Bullet's cast
(robot.Cell.in_collision_swept) unchanged. A cleared segment still gets Bullet on what the GPU does not cover (the arm's
own pairs, a cast with the world links disabled), and a deterministic share is also cast in full (spot check); one
disagreement switches the filter off for the run.

The motion model. A segment is the straight line in joint space q(t) = qa + t (qb - qa), t in [0, 1], the external
axes (the table, E1) included: e(t) = ea + t (eb - ea). Cell.in_collision_swept is Bullet's cast of each moving link
between its two end poses, an approximation of the same motion for short segments.

The displacement bound. Take a point p fixed in link X. Its path in the base frame is p(t). For one unit of t every
joint j above X moves it by at most |dq_j| * rho(j, X) where dq = qb - qa and rho is a bound on the distance of p from
the joint's axis that holds for every pose of the joints below j:
    revolute j:  the axis passes through the origin of j's child frame C, so rho = |p - origin(C)| <= e_C
    prismatic j: the point moves by |dq_j| along the axis, rho = 1
    e_X = max over the link's points of |p|, in X's own frame (collision geometry), and walking up the tree
    e_parent = e_child + |translation of the joint origin| + (|q_j| for a prismatic j, the larger end value)
because |A p + t| <= |A p| + |t| for a rotation A. The displacement over [t0, t0 + tau] is then at most
    tau * B_X,   B_X = sum over the moving joints j above X of |dq_j| * rho(j, X)
(path length of a differentiable path: |p(t0 + tau) - p(t0 + s)| <= integral of the speed, and the speed of p is
|sum_j dq_j a_j x (p - o_j)| <= sum_j |dq_j| |p - o_j|_perp <= sum_j |dq_j| rho). A pair (robot body b, world link w) moves
relatively by at most tau (B_b + B_w): the world link moves when it hangs on the table axis. Static links have B = 0.
Tested in tests/test_gpu_swept.py (dense sampling never exceeds the bound; a corrupted bound is caught).

The certificate. At time t, with GJK lower bound LB_pair for every pair, thr_pair = clearance + PREFILTER_MARGIN_MM,
the whole span [t, t + tau] is clear for the pair when
    LB_pair - thr_pair - off_pair > tau * (B_b + B_w)                                        (1)
(the distance never drops by more than the displacement; LB <= distance up to ROUNDING_M, which the margin covers).
The kernels return the largest tau for which (1) holds for every checked pair (Conservative advancement:
tau = min over pairs of (LB - thr - off) / (B_b + B_w)), capped at the span where the broadphase grows its boxes by
REACH_M. The next time is t + tau, shrunk by ADVANCE_SAFETY. [0, 1] is proven when the times reach 1. A segment whose
slack is not positive at some time, that needs more than MAX_ITERS advances, or that meets a non-finite pose or a full
candidate buffer is not proven: it goes to Bullet.

`off` is DEV_FACTOR * (S_b^2 rho_b + S_w^2 rho_w), S = sum of |dq_j| of the revolute joints above the link and rho the
largest of their rho: the allowance for the difference between Bullet's cast (a chord of the link pose, slerped) and the true
joint-linear path, a second order term in the segment length. It is a numerical safety allowance, like the 1 mm margin
(measured in docs/GPU.md), not a clearance.

LITHOCAM_GPU_SWEPT=1 turns it on (default off, needs LITHOCAM_GPU_CLEAR=1, the same scene mirror, slots and memory
reserve); LITHOCAM_FORCE_CPU=1 forces it off.
"""
from __future__ import annotations

import os
import time
import zlib
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import available, device, forced_cpu, warp
from . import clear as GC
from . import convexdist as CD

ENV_SWITCH = "LITHOCAM_GPU_SWEPT"
REACH_M = 0.15              # the broadphase grows its boxes by at most this much beyond the threshold per advance (m)
MAX_ITERS = 24              # advances per segment before it goes to Bullet
MIN_ADVANCE = 1e-5          # a span under this (of the segment) is a stall: the segment goes to Bullet
ADVANCE_SAFETY = 0.999      # the next time is t + 0.999 * (proven span), against float32 rounding of the division
DEV_FACTOR = 0.5            # allowance for Bullet's cast path vs the joint-linear path (see the module doc)
MIN_BATCH = 8               # fewer segments than this go to Bullet (a launch per advance costs more than the casts)

COUNTS: Counter = Counter()   # seg_in, certified, to_bullet, self_cast, self_contact, spot_checked, disagree, calls,
#                               iterations, gpu_ms, host_ms, errors
ISSUES: List[dict] = []


def enabled() -> bool:
    """LITHOCAM_GPU_SWEPT and LITHOCAM_GPU_CLEAR are both on and the CPU is not forced."""
    if forced_cpu():
        return False
    on = lambda k: os.environ.get(k, "").strip().lower() in ("1", "true", "yes", "on")  # noqa: E731
    return on(ENV_SWITCH) and on(GC.ENV_SWITCH)


# ---------------------------------------------------------------------------------------------- motion bound
def link_extents(mirror) -> Tuple[np.ndarray, np.ndarray]:
    """(e_body (nb,), e_world (nw,)): the largest distance from the link's frame origin of any point of the body (or of
    the world link's piece boxes), in the link's own frame. Conservative: a cylinder by its bounding sphere about its
    centre, a world piece by the corners of its axis-aligned box."""
    eb = np.zeros(mirror.nb)
    for b, (S, L) in enumerate(zip(mirror.problem.bodies, mirror.body_L)):
        r = float(np.linalg.norm(L[:3, 3]))
        if S.kind == CD.KIND_MESH:
            r += float(np.max(np.linalg.norm(S.verts, axis=1))) if len(S.verts) else 0.0
        else:
            r += float(np.hypot(S.radius, S.half_length))
        eb[b] = r
    ew = np.zeros(mirror.nw)
    for w, pcs in enumerate(mirror.problem.world):
        r = 0.0
        for p in pcs:
            c = np.array([[x, y, z] for x in (p.lo[0], p.hi[0]) for y in (p.lo[1], p.hi[1]) for z in (p.lo[2], p.hi[2])])
            r = max(r, float(np.max(np.linalg.norm(c, axis=1))))
        ew[w] = r
    return eb, ew


def link_rate(mirror, name: str, extent: float, DQ: np.ndarray, QMAX: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(B, dev): B (n,) = sum over the moving joints above link `name` of |dq_j| rho(j, link): metres of displacement of
    any point of the link (all within `extent` of its frame origin) per unit of the segment parameter. dev (n,) =
    S^2 rho_max with S the sum of |dq| of the revolute joints above. DQ, QMAX: (n, nj) joint deltas and the larger
    absolute end value of each joint (only a prismatic joint uses it)."""
    n = len(DQ)
    e = np.full(n, float(extent))
    B = np.zeros(n)
    S = np.zeros(n)
    rho = np.zeros(n)
    cur = name
    for _ in range(len(mirror.parent) + 2):
        p = mirror.parent.get(cur)
        if p is None:
            break
        pl, O, ax, typ, qi = p
        if typ == 1:
            a = np.abs(DQ[:, qi])
            B += a * e
            S += a
            rho = np.maximum(rho, e)
        elif typ == 2:
            B += np.abs(DQ[:, qi])
        e = e + float(np.linalg.norm(O[:3, 3])) + (QMAX[:, qi] if typ == 2 else 0.0)
        cur = pl
    return B, S * S * rho


def motion_rates(mirror, FA: np.ndarray, FB: np.ndarray, dev_factor: float = DEV_FACTOR,
                 scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """(rate (n, nw, nb), off (n, nw, nb)) float64: the pair's bound on the relative displacement per unit of t and the
    constant allowance, for segments from the full joint rows FA to FB (arm joints then external axes)."""
    DQ = np.asarray(FB, float) - np.asarray(FA, float)
    QMAX = np.maximum(np.abs(FA), np.abs(FB))
    eb, ew = link_extents(mirror)
    cache: Dict[str, tuple] = {}
    Bb = np.zeros((len(DQ), mirror.nb))
    Db = np.zeros_like(Bb)
    for b, ln in enumerate(mirror.body_link):
        key = (ln, eb[b])
        if key not in cache:
            cache[key] = link_rate(mirror, ln, eb[b], DQ, QMAX)
        Bb[:, b], Db[:, b] = cache[key]
    Bw = np.zeros((len(DQ), mirror.nw))
    Dw = np.zeros_like(Bw)
    for w, ln in enumerate(mirror.world_links):
        Bw[:, w], Dw[:, w] = link_rate(mirror, ln, ew[w], DQ, QMAX)
    rate = scale * (Bb[:, None, :] + Bw[:, :, None])
    off = dev_factor * (Db[:, None, :] + Dw[:, :, None])
    return rate, off


# --------------------------------------------------------------------------------------------------- the kernel call
def advance_gpu(problem, R: np.ndarray, t: np.ndarray, rate: np.ndarray, off: np.ndarray, tau: np.ndarray,
                chunk: int = CD.CHUNK) -> np.ndarray:
    """float32 kernel result per sample: the largest span in [.., tau] proven clear for every pair (tau itself when every
    pair is proven over all of it), or -1 (not proven). R (n, nw, nb, 3, 3), t (n, nw, nb, 3): float64 poses."""
    if not available():
        raise CD.GpuUnavailable("no GPU path")
    wp = warp()
    from . import _swept_kernels as K
    n = len(R)
    tau32 = np.asarray(tau, np.float32)
    if problem.nw == 0 or problem.nb == 0:
        return tau32.copy()
    D = problem._device()
    out = np.empty(n, np.float32)
    finite = np.isfinite(R).all(axis=(1, 2, 3, 4)) & np.isfinite(t).all(axis=(1, 2, 3)) & \
        np.isfinite(rate).all(axis=(1, 2)) & np.isfinite(off).all(axis=(1, 2))
    dev = device()                     # the chosen device, looked up at use time (importing this module opens no Warp)
    mk = lambda a, dt: wp.array(np.ascontiguousarray(a), dtype=dt, device=dev)  # noqa: E731
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        m = s1 - s0
        dR = mk(R[s0:s1].astype(np.float32), wp.mat33)
        dt = mk(t[s0:s1].astype(np.float32), wp.vec3)
        dr = mk(rate[s0:s1].astype(np.float32), float)
        do = mk(off[s0:s1].astype(np.float32), float)
        dtau = mk(tau32[s0:s1], float)
        adv = mk(tau32[s0:s1], float)
        D["counter"].zero_()
        wp.launch(K.sw_broadphase, dim=m * problem.nw * problem.nb, inputs=[
            dR, dt, D["half"], D["thr"], dr, do, dtau, D["pw0"], D["pw1"], D["plo"], D["phi"], problem.nw, problem.nb,
            float(CD.BOX_PAD_M), CD.MAX_CANDIDATES, D["counter"], D["cand_t"], D["cand_p"], adv], device=dev)
        nc = int(D["counter"].numpy()[0])
        wp.launch(K.sw_pairs, dim=max(1, min(nc, CD.MAX_CANDIDATES)), inputs=[
            D["cand_t"], D["cand_p"], D["counter"], CD.MAX_CANDIDATES, problem.nw, problem.nb, dR, dt, D["bkind"],
            D["brad"], D["bhl"], D["bv0"], D["bv1"], D["bverts"], D["thr"], dr, do, dtau, D["pkind"], D["pcen"],
            D["prot"], D["prad"], D["phl"], D["pv0"], D["pv1"], D["pverts"], float(CD.TOL_M), int(CD.MAXIT), adv],
            device=dev)
        out[s0:s1] = adv.numpy()
        problem.stats["candidates"] += nc
        problem.stats["launches"] += 1
    out[~finite] = -1.0
    return out


# -------------------------------------------------------------------------------------------------------- the filter
class GpuSwept:
    """The swept clear of one robot.Cell. `certify_many` returns, per segment, True = proven clear of every world link."""

    def __init__(self, cell):
        self.cell = cell
        self.off_reason = ""
        self.info: Dict = {}
        self.rate_scale = 1.0        # tests only: a corrupted (too small) bound
        self.dev_factor = GC._env_float("LITHOCAM_GPU_SWEPT_DEV", DEV_FACTOR)
        self.spot_corrupt = None     # tests: a function(cert) -> cert
        self.spot_share = GC._env_float("LITHOCAM_GPU_CLEAR_SPOT", GC.SPOT_SHARE)

    @property
    def gc(self):
        return self.cell._gpu_clear()

    @property
    def off(self) -> bool:
        return bool(self.off_reason)

    def usable(self, force: bool = False) -> bool:
        on = GC.enabled() if force else enabled()          # force: the replay harness, without LITHOCAM_GPU_SWEPT
        return on and not self.off and self.cell._gpu_clear() is not None

    def disable(self, reason: str):
        self.off_reason = reason
        self.info["off_reason"] = reason

    def certify_many(self, QA, QB, margin: float, EA=None, EB=None, force: bool = False) -> Optional[np.ndarray]:
        """(n,) bool, True = every world pair proven clear along the whole straight joint segment, or None when the
        batch goes to Bullet as it is (off, small, mirror refused, error)."""
        GC.refuse_scene(self.cell)                 # no certificate on a cell with set-up errors
        if not self.usable(force):
            return None
        QA, QB = np.asarray(QA, float), np.asarray(QB, float)
        n = len(QA)
        if n < max(1, int(GC._env_float("LITHOCAM_GPU_SWEPT_MIN_BATCH", MIN_BATCH))):
            COUNTS["small_batches"] += 1
            return None
        gc = self.gc
        try:
            m = gc._mirror(margin)
            if m is None:
                COUNTS["refused"] += 1
                return None
            return self._advance(m, QA, QB, EA, EB)
        except Exception as e:  # noqa: BLE001 - CUDA error, memory, compile: Bullet keeps everything
            COUNTS["errors"] += 1
            self.disable("GPU error: {}: {}".format(type(e).__name__, str(e)[:200]))
            return None

    def _advance(self, m, QA, QB, EA, EB) -> np.ndarray:
        t_all = time.perf_counter()
        n = len(QA)
        FA, FB = m.full_q(QA, EA), m.full_q(QB, EB)
        rate, off = motion_rates(m, FA, FB, self.dev_factor, self.rate_scale)
        DQ = FB - FA
        nq = m.nq
        rmax = rate.reshape(n, -1).max(axis=1) if rate.size else np.zeros(n)
        t = np.zeros(n)
        active = np.isfinite(FA).all(axis=1) & np.isfinite(FB).all(axis=1)
        done = np.zeros(n, bool)
        gpu_s = 0.0
        for it in range(MAX_ITERS):
            idx = np.flatnonzero(active)
            if not len(idx):
                break
            COUNTS["iterations"] += 1
            tau = np.minimum(1.0 - t[idx], REACH_M / np.maximum(rmax[idx], 1e-12))
            F = FA[idx] + t[idx, None] * DQ[idx]
            R, tt = m.poses(F[:, :nq], F[:, nq:] if m.ne else None)
            t0 = time.perf_counter()
            adv = advance_gpu(m.problem, R, tt, rate[idx], off[idx], tau).astype(np.float64)
            gpu_s += time.perf_counter() - t0
            full = adv >= tau.astype(np.float32).astype(np.float64)      # the whole proposed span is proven
            step = np.where(full, tau, adv * ADVANCE_SAFETY)
            bad = ~np.isfinite(adv) | (adv <= 0.0) | (~full & (step <= MIN_ADVANCE))
            t[idx] = np.where(bad, t[idx], t[idx] + step)
            fin = ~bad & (t[idx] >= 1.0 - 1e-9)
            active[idx[bad]] = False
            done[idx[fin]] = True
            active[idx[fin]] = False
        COUNTS["calls"] += 1
        COUNTS["seg_in"] += n
        COUNTS["gpu_ms"] += int(round(1000 * gpu_s))
        COUNTS["host_ms"] += int(round(1000 * (time.perf_counter() - t_all - gpu_s)))
        cert = done
        if self.spot_corrupt is not None:
            cert = self.spot_corrupt(cert)
        return cert

    # -------------------------------------------------------------------------------------------- spot check
    def spot(self, qa, qb) -> bool:
        if self.spot_share <= 0.0:
            return False
        key = np.asarray(qa, float).tobytes() + np.asarray(qb, float).tobytes()
        return zlib.crc32(b"lithocam-gpu-swept-spot-1" + key) < self.spot_share * 4294967296.0

    def disagree(self, qa, qb, ea, eb):
        """Bullet's cast finds a contact on a segment the GPU cleared: off for the run, with the typed record."""
        from ..diagnostics import records
        what = "qa = {}, qb = {}".format([round(float(v), 9) for v in np.asarray(qa).ravel()],
                                         [round(float(v), 9) for v in np.asarray(qb).ravel()])
        msg = ("the GPU cleared a motion segment that Bullet's cast finds in contact: the GPU swept clear is off for "
               "the rest of this run (every segment goes to Bullet)")
        rec = records.record(GC.DISAGREE_CODE, msg, "error", pair=None, depth_mm=None, what=what,
                             source="gpu.swept")
        ISSUES.append(rec)
        COUNTS["disagree"] += 1
        self.disable("spot check disagreement")

    def stats(self) -> dict:
        d = dict(COUNTS)
        d.update(self.info)
        d["spot_share"] = self.spot_share
        return d
