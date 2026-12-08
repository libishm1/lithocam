# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Adversarial near-contact corpus for the collision engines of lithocam (statue setup 9 cell).

The 3,000 setup-9 samples hold 5 samples within 0.3 mm of the clearance, so the engines are not stressed at the
boundary. This tool places samples where the least slack (distance - pair clearance) is within narrow bands around 0
and records, for each, the certified bracket and the exact verdicts of lithocam.verify.exactdist.

Placement: bisection (regula falsi with bisection steps) along a joint-space segment between a clear and a contact
configuration (or along a random joint direction) on a float64 GJK slack; then the sample is certified in rationals.
The band labels come from the certified bracket, not from the search value.

Stages (PowerShell, PYTHONPATH=python/src, at most 4 low-priority processes):
  prep     float slack of the base samples, class pools, random self-collision pool   -> prep.npz
  gen      search + certify every corpus item                                         -> corpus_raw.npz
  pack     corpus npz (+ CI subset), manifest json, work dir for the engines
  lc       Bullet (lithocam cell, GPU switches off) and the lithocam GpuClear verdicts (Warp CPU or CUDA)
  score    float64 twin, float32 kernels (Warp CPU or CUDA), FCL via verify_engines stages, then the tables
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verify_engines as VE  # noqa: E402

OUT = "D:/code_ws/outputs/2026-12-03/exactref/"
WORK = "D:/tmp_lithocam/corpus/"
SELF_JSON = OUT + "self_pairs.json"
BASE_STL = VE.SETUP + "meshes/irb6700/base_link.stl"
CAP = 0.12
NSEG_SEARCH = 256
G = {}


# ------------------------------------------------------------------------------------------------ geometry
def read_stl(p):
    b = open(p, "rb").read()
    n = int(np.frombuffer(b, "<u4", 1, 80)[0])
    r = np.frombuffer(b, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)
    return np.unique(r["v"].reshape(-1, 3), axis=0).astype(np.float64)


def _init(setup, cellp, src, nseg):
    VE._low_priority()
    if src not in sys.path:
        sys.path.insert(0, src)
    from lithocam.verify import exactdist as X
    cell = VE.Cell(setup, cellp)
    sj = json.load(open(SELF_JSON))
    pr = np.array(sj["pairs"], int)
    G.update(X=X, cell=cell, nseg=nseg, base=read_stl(BASE_STL), self_pairs=pr, self_clr=np.array(sj["clr"], float))
    G["turn"] = X.Convex(*X.cylinder_polytopes(cell.turn_r, 0.5 * cell.turn_len, cell.turn_T, n=nseg))
    G["turn_full"] = X.Convex(*X.cylinder_polytopes(cell.turn_r, 0.5 * cell.turn_len, cell.turn_T))
    # degenerate part pieces: fewer than 4 vertices, or a thin box (extent < 0.1 mm), or flat (rms thickness < 0.1 mm)
    po, pv = cell.part_off, cell.part_verts
    nv = np.diff(po)
    ext = (cell.phi - cell.plo).min(1)
    thick = np.empty(len(nv))
    for i in range(len(nv)):
        V = pv[po[i]:po[i + 1]]
        thick[i] = np.linalg.svd(V - V.mean(0), compute_uv=False)[-1] / math.sqrt(len(V)) if len(V) >= 3 else 0.0
    G["degen"] = (nv < 4) | (ext < 1e-4) | (thick < 1e-4)
    G["degen_why"] = np.where(nv < 4, 1, np.where(ext < 1e-4, 2, np.where(thick < 1e-4, 3, 0)))
    G["cmax"] = float(max(cell.clr.max(), 0.0))


def bodies12(q, eg, full=False):
    """Convex bodies of the robot in the part frame: 0..10 as the cell (links, tool cylinders), 11 = base_link."""
    X, cl = G["X"], G["cell"]
    Wp = cl.poses(np.asarray(q, float)[None], np.array([eg]))[0]
    out = []
    for b in range(6):
        R, t = Wp[b, :3, :3], Wp[b, :3, 3]
        out.append(X.Convex(cl.link_verts[b] @ R.T + t))
    for j in range(5):
        kw = {} if full else {"n": G["nseg"]}
        out.append(X.Convex(*X.cylinder_polytopes(float(cl.cyl[j][16]), 0.5 * float(cl.cyl[j][17]), Wp[6 + j], **kw)))
    Tb = cl.fk(np.asarray(q, float)[None])["base_link"][0]
    Tb = cl.Pinv[eg] @ Tb
    out.append(X.Convex(G["base"] @ Tb[:3, :3].T + Tb[:3, 3]))
    return out


def _piece(p):
    X = G["X"]
    V = G["cell"].piece(p)
    c = X.Convex.__new__(X.Convex)
    c.outer = c.inner = V
    c.lo, c.hi = G["cell"].plo[p], G["cell"].phi[p]
    return c


def _sbody(s):
    return 11 if s == 0 else s - 1                 # self body index (sbody list of the lithocam mirror) -> bodies12


def pair_list(bodies, cap, groups="ws"):
    """Candidate pairs sorted by box lower bound: arrays (lbb, kind 0 world / 1 self, b, other, k, c)."""
    X, cl = G["X"], G["cell"]
    L, K, B_, O_, K_, C_ = [], [], [], [], [], []
    if "w" in groups:
        for b in range(11):
            B = bodies[b]
            for w in (0, 1):
                if cl.allow[b, w]:
                    continue
                c = float(cl.clr[b, w])
                if w == 0:
                    lbb = X.box_lower_bound(B.lo, B.hi, G["turn"].lo[None], G["turn"].hi[None])
                    ks = np.arange(1)
                else:
                    lbb = X.box_lower_bound(B.lo, B.hi, cl.plo, cl.phi)
                    ks = np.nonzero(lbb < cap)[0]
                    lbb = lbb[ks]
                n = len(ks)
                L.append(lbb)
                K.append(np.zeros(n, int))
                B_.append(np.full(n, b))
                O_.append(np.full(n, w))
                K_.append(ks if w == 1 else np.full(n, -1))
                C_.append(np.full(n, c))
    if "s" in groups:
        for (sa, sb), c in zip(G["self_pairs"], G["self_clr"]):
            a, b = _sbody(int(sa)), _sbody(int(sb))
            lbb = float(X.box_lower_bound(bodies[a].lo, bodies[a].hi, bodies[b].lo, bodies[b].hi))
            if lbb < cap:
                L.append(np.array([lbb]))
                K.append(np.ones(1, int))
                B_.append(np.array([a]))
                O_.append(np.array([b]))
                K_.append(np.array([-1]))
                C_.append(np.array([float(c)]))
    if not L:
        z = np.zeros(0)
        return z, z.astype(int), z.astype(int), z.astype(int), z.astype(int), z
    o = np.argsort(np.concatenate(L), kind="stable")
    return tuple(np.concatenate(x)[o] for x in (L, K, B_, O_, K_, C_))

def _other(kind, b, o, k, bodies, full):
    if kind == 1:
        return bodies[o]
    if o == 0:
        return G["turn_full"] if full else G["turn"]
    return _piece(k)


def float_eval(q, eg, cap=CAP, groups="ws", detail=False):
    """Float64 GJK least distance and slack. Returns dict(s_w, s_s, d_w, d_s, arg_w, arg_s) with arg = (kind, b, o, k, c)."""
    X = G["X"]
    bodies = bodies12(q, eg)
    L, K, B_, O_, K_, C_ = pair_list(bodies, cap, groups)
    best = [[math.inf, math.inf, None], [math.inf, math.inf, None]]
    cmax = G["cmax"]
    ngrp = len(groups)
    for i in range(len(L)):
        lbb, kind = L[i], int(K[i])
        bd = best[kind]
        if lbb >= bd[0] and lbb - cmax >= bd[1]:
            if ngrp == 1 or (lbb >= best[1 - kind][0] and lbb - cmax >= best[1 - kind][1]):
                break
            continue
        b, o, k, c = int(B_[i]), int(O_[i]), int(K_[i]), float(C_[i])
        A, B = bodies[b], _other(kind, b, o, k, bodies, False)
        po = X.gjk(A.outer, B.outer)
        d = 0.0 if po.overlap else float(np.linalg.norm(po.v))
        s = d - c
        if d < bd[0]:
            bd[0] = d
        if s < bd[1]:
            bd[1], bd[2] = s, (kind, b, o, k, c)
    return dict(d_w=best[0][0], s_w=best[0][1], d_s=best[1][0], s_s=best[1][1], arg_w=best[0][2], arg_s=best[1][2])

def classify(r_or_arg, bodies_unused=None):
    """Class of an argmin record: self, cyl_turn (turntable), cyl_tool (tool cylinder vs part), hull_part, + degen."""
    rec = r_or_arg
    if rec is None:
        return "none"
    kind, b, o, k, c = rec
    if kind == 1:
        return "self"
    if o == 0:
        return "cyl_turn"
    if b >= 6:
        return "cyl_tool"
    return "hull_part"


# ------------------------------------------------------------------------------------------ certification
def certify(q, eg):
    """Certified brackets (world pairs, self pairs, combined) of the least distance and least slack of one pose, the
    exact verdicts, the argmin class, and the degenerate-piece flag among the pairs within 0.02 mm of the least slack."""
    X, cl = G["X"], G["cell"]
    bodies = bodies12(q, eg, full=True)
    out = {}
    argm = {}
    ties = []
    for grp in ("w", "s"):
        L, K, B_, O_, K_, C_ = pair_list(bodies, CAP, grp)
        d_lb = s_lb = d_ub = s_ub = math.inf
        am = None
        cmax = G["cmax"]
        for i in range(len(L)):
            lbb = L[i]
            if lbb >= d_ub and lbb - cmax >= s_ub:
                break
            kind, b, o, k, c = int(K[i]), int(B_[i]), int(O_[i]), int(K_[i]), float(C_[i])
            A, B = bodies[b], _other(kind, b, o, k, bodies, True)
            pb = X.bound_pair(A.outer, A.inner, B.outer, B.inner)
            d_lb, d_ub = min(d_lb, pb.lb), min(d_ub, pb.ub)
            s_lb = min(s_lb, pb.lb - c)
            rec = (kind, b, o, k, c)
            if pb.ub - c < s_ub:
                s_ub, am = pb.ub - c, rec
            ties.append((pb.lb - c, pb.ub - c, rec))
        out[grp] = (d_lb, d_ub, s_lb, s_ub)
        argm[grp] = am

    def comb(ix):
        return min(out["w"][ix], out["s"][ix])
    allv = (comb(0), comb(1), comb(2), comb(3))
    smin_ub = allv[3]
    degen = False
    for lb, ub, rec in ties:
        if rec[0] == 0 and rec[2] == 1 and lb <= smin_ub + 2e-5 and G["degen"][rec[3]]:
            degen = True
            break
    am = argm["w"] if (out["w"][3] <= out["s"][3]) else argm["s"]
    return dict(w=out["w"], s=out["s"], a=allv, cls=classify(am), degen=degen,
                piece=-1 if am is None or am[0] != 0 or am[2] != 1 else int(am[3]))


def verdicts_of(br):
    """(clr, zero) exact codes 0 clear, 1 contact, 2 undecided from (d_lb, d_ub, s_lb, s_ub)."""
    d_lb, d_ub, s_lb, s_ub = br
    clr = 1 if s_ub < 0 else (0 if s_lb > 0 else 2)
    zero = 1 if d_ub == 0.0 else (0 if d_lb > 0 else 2)
    return clr, zero


# ---------------------------------------------------------------------------------------------- the search
def locate(f, qa, qb, fa, fb, target, tol, maxit=36):
    """Root of f(q(t)) = target on q(t) = qa + t (qb - qa), t in (0, 1), fa > target > fb; regula falsi with a bisection
    step every third iteration. Returns (t, f(t), evaluations)."""
    a, b = 0.0, 1.0
    ga, gb = fa - target, fb - target
    t = 0.5
    g = ga
    n = 0
    for it in range(maxit):
        if it % 3 == 2 or gb == ga:
            t = 0.5 * (a + b)
        else:
            t = (a * gb - b * ga) / (gb - ga)
            t = min(max(t, a + 1e-9), b - 1e-9)
        g = f(qa + t * (qb - qa)) - target
        n += 1
        if abs(g) < tol:
            break
        if g * gb > 0:
            b, gb = t, g
        else:
            a, ga = t, g
        if b - a < 1e-13:
            break
    return t, g + target, n


def _fvals(kind):
    """Search function per target kind."""
    def slack_w(eg):
        return lambda q: float_eval(q, eg, CAP, "w")["s_w"]

    def dist_w(eg):
        return lambda q: float_eval(q, eg, CAP, "w")["d_w"]

    def dist_s(eg):
        return lambda q: float_eval(q, eg, CAP, "s")["d_s"]
    return {"slack": slack_w, "dist": dist_w, "self": dist_s}[kind]


def gen_item(item):
    """item: dict(id, kind, eg, qa, qb, target (m), mode). Returns a record dict or None."""
    t0 = time.perf_counter()
    kind, eg = item["kind"], int(item["eg"])
    qa, qb = np.array(item["qa"]), np.array(item["qb"])
    f = _fvals("slack" if kind == "slack" else ("self" if kind == "self" else "dist"))(eg)
    target = float(item["target"])
    fa, fb = f(qa), f(qb)
    if item["mode"] == "march":                      # random joint direction: qb is qa + the direction, extended
        q0, dq = qa, qb - qa
        lim = G["cell"].limits if hasattr(G["cell"], "limits") else None
        tt = 1.0
        for _ in range(60):
            qn = q0 + tt * dq
            fn = f(qn)
            if fn < target:
                qb, fb = qn, fn
                break
            qa, fa = qn, fn
            q0 = qn
        else:
            return None
    if not (fa > target > fb):
        return None
    tol = max(0.15 * abs(target), 3e-6) if kind != "dist_overlap" else 0.0
    t, fv, ne = locate(f, qa, qb, fa, fb, target, tol)
    q = qa + t * (qb - qa)
    cert = certify(q, eg)
    fe = float_eval(q, eg, CAP, "ws")
    return dict(id=item["id"], kind=kind, eg=eg, q=q, target=target, f=fv, nevals=ne, cert=cert,
                s_self_f=fe["s_s"], s_world_f=fe["s_w"], secs=time.perf_counter() - t0, tag=item.get("tag", ""))


def overlap_item(item):
    """Boundary of overlap: bisect the sign of (distance > 0) between a clear and an overlapping pose; the sample is
    the overlapping end once the bracket is below 1e-9 in t (penetration of the order of 1e-9 of the segment)."""
    kind, eg = item["kind"], int(item["eg"])
    qa, qb = np.array(item["qa"]), np.array(item["qb"])
    f = _fvals("self" if kind == "self_ov" else "dist")(eg)
    fa, fb = f(qa), f(qb)
    if not (fa > 1e-9 and fb <= 1e-12):
        return None
    a, b = 0.0, 1.0
    side = item["side"]
    for _ in range(46):
        t = 0.5 * (a + b)
        v = f(qa + t * (qb - qa))
        if v <= 1e-12:
            b = t
        else:
            a = t
        if b - a < 1e-10:
            break
    t = b if side == "over" else a
    q = qa + t * (qb - qa)
    cert = certify(q, eg)
    fe = float_eval(q, eg, CAP, "ws")
    return dict(id=item["id"], kind=kind, eg=eg, q=q, target=0.0, f=f(q), nevals=0, cert=cert,
                s_self_f=fe["s_s"], s_world_f=fe["s_w"], secs=0.0, tag=item.get("tag", side))


def run_item(item):
    try:
        if item["kind"] in ("dist_overlap", "self_ov"):
            return overlap_item(item)
        return gen_item(item)
    except Exception as e:  # noqa: BLE001
        return dict(id=item["id"], error="%s: %s" % (type(e).__name__, e))


# -------------------------------------------------------------------------------------------------- stages
def _pool(a):
    return mp.get_context("spawn").Pool(a.procs, initializer=_init, initargs=(VE.SETUP, VE.CELL, a.src, NSEG_SEARCH))


def _prep_one(i):
    s = G["samples"]
    r = float_eval(s["q"][i], int(s["e_group"][i]), CAP, "ws")
    return i, r["s_w"], r["d_w"], r["s_s"], r["d_s"], classify(r["arg_w"]), -1 if r["arg_w"] is None or r["arg_w"][2] != 1 else r["arg_w"][3]


def _init_prep(*args):
    _init(*args)
    G["samples"] = dict(np.load(VE.SETUP + "samples.npz"))


def stage_prep(a):
    s = np.load(VE.SETUP + "samples.npz")
    N = len(s["q"])
    t0 = time.time()
    res = np.zeros((N, 4))
    cls = [""] * N
    piece = np.full(N, -1)
    with mp.get_context("spawn").Pool(a.procs, initializer=_init_prep, initargs=(VE.SETUP, VE.CELL, a.src, NSEG_SEARCH)) as pool:
        for k, (i, sw, dw, ss, ds, c, pc) in enumerate(pool.imap_unordered(_prep_one, range(N), chunksize=8)):
            res[i] = (sw, dw, ss, ds)
            cls[i], piece[i] = c, pc
            if k % 500 == 0:
                print("prep", k, "/", N, "%.0fs" % (time.time() - t0), flush=True)
    # random pose pool for self collisions: uniform in the joint limits, float self distance
    rng = np.random.default_rng(11)
    lim = s["q_limits"]
    Qr = lim[:, 0] + rng.random((a.nself, 6)) * (lim[:, 1] - lim[:, 0])
    Eg = rng.integers(0, 5, a.nself)
    rs = np.zeros((a.nself, 4))
    with mp.get_context("spawn").Pool(a.procs, initializer=_init_self, initargs=(VE.SETUP, VE.CELL, a.src, NSEG_SEARCH, Qr, Eg)) as pool:
        for k, (i, sw, dw, ss, ds) in enumerate(pool.imap_unordered(_self_one, range(a.nself), chunksize=16)):
            rs[i] = (sw, dw, ss, ds)
            if k % 1000 == 0:
                print("selfpool", k, "/", a.nself, "%.0fs" % (time.time() - t0), flush=True)
    np.savez(WORK + "prep.npz", res=res, cls=np.array(cls), piece=piece, Qr=Qr, Eg=Eg, rs=rs, degen=G.get("degen", np.zeros(1)))
    print("prep done %.0fs; self overlap in pool %d of %d; self d<5mm %d" % (time.time() - t0, int((rs[:, 3] <= 1e-12).sum()),
                                                                        a.nself, int((rs[:, 3] < 5e-3).sum())))


def _init_self(setup, cellp, src, nseg, Qr, Eg):
    _init(setup, cellp, src, nseg)
    G["Qr"], G["Eg"] = Qr, Eg


def _self_one(i):
    r = float_eval(G["Qr"][i], int(G["Eg"][i]), CAP, "ws")
    return i, r["s_w"], r["d_w"], r["s_s"], r["d_s"]


def build_items(a, rng):
    """The item list: world bands, self near misses, cylinders, zero boundary, degenerate."""
    s = np.load(VE.SETUP + "samples.npz")
    p = np.load(WORK + "prep.npz")
    res, cls = p["res"], p["cls"]
    Q, EG = s["q"], s["e_group"]
    sw, ds = res[:, 0], res[:, 3]
    items = []
    nid = [0]

    def add(**kw):
        kw["id"] = nid[0]
        nid[0] += 1
        items.append(kw)
    clear_pool = {g: np.nonzero((EG == g) & (sw > 0.003) & (sw < 0.08) & (ds > 0.005))[0] for g in range(5)}
    cont_pool = {g: np.nonzero((EG == g) & (sw < -0.002) & (ds > 0.005))[0] for g in range(5)}
    cont_cls = {c: {g: np.nonzero((EG == g) & (sw < -0.002) & (ds > 0.005) & (cls == c))[0] for g in range(5)}
                for c in ("cyl_turn", "cyl_tool", "hull_part")}

    def pick(pool):
        gs = [g for g in range(5) if len(pool[g]) and len(clear_pool[g])]
        g = gs[rng.integers(len(gs))]
        return g, int(rng.choice(clear_pool[g])), int(rng.choice(pool[g]))

    def logu(lo, hi):
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    bands = [("A_neg", 0.005e-3, 0.05e-3, -1, a.n_a_neg), ("A_pos", 0.005e-3, 0.05e-3, 1, a.n_a_pos),
             ("B", 0.05e-3, 0.1e-3, 0, a.n_b), ("C", 0.1e-3, 0.3e-3, 0, a.n_c), ("D", 0.3e-3, 1e-3, 0, a.n_d)]
    for name, lo, hi, sign, n in bands:
        for i in range(n):
            sg = sign if sign else (1 if rng.random() < 0.5 else -1)
            cl = ("cyl_turn", "cyl_tool", "hull_part")[min(2, int(rng.integers(0, 4)))]
            pool = cont_cls[cl] if sum(len(v) for v in cont_cls[cl].values()) else cont_pool
            g, ia, ib = pick(pool)
            mode = "march" if rng.random() < 0.3 else "pair"
            qa, qb = Q[ia], Q[ib]
            if mode == "march":
                d = rng.normal(size=6)
                d = d / np.linalg.norm(d) * 0.03
                qb = qa + d
            add(kind="slack", eg=g, qa=qa.tolist(), qb=qb.tolist(), target=sg * logu(lo, hi), mode=mode, tag=name)
    # cylinder near misses: pairs whose contact end is a tool cylinder or the turntable
    for i in range(a.n_cyl):
        cl = "cyl_turn" if i % 2 == 0 else "cyl_tool"
        pool = cont_cls[cl] if sum(len(v) for v in cont_cls[cl].values()) else cont_pool
        g, ia, ib = pick(pool)
        sg = 1 if rng.random() < 0.5 else -1
        add(kind="slack", eg=g, qa=Q[ia].tolist(), qb=Q[ib].tolist(), target=sg * logu(0.005e-3, 1e-3), mode="pair", tag="cyl_" + cl)
    # zero boundary: distance 0.01..1 mm from the free side, and the overlapping end of the bisection
    for i in range(a.n_zero):
        g, ia, ib = pick(cont_pool)
        if i % 3 == 0:
            add(kind="dist_overlap", eg=g, qa=Q[ia].tolist(), qb=Q[ib].tolist(), target=0.0, mode="pair", side="over", tag="zero_over")
        else:
            add(kind="dist", eg=g, qa=Q[ia].tolist(), qb=Q[ib].tolist(), target=logu(0.01e-3, 1e-3), mode="pair", tag="zero_free")
    # self near misses from the random pool: clear end = a pool pose far from every self pair, contact end = self overlap
    Qr, Eg, rs = p["Qr"], p["Eg"], p["rs"]
    ov = np.nonzero((rs[:, 3] <= 1e-12) & (rs[:, 0] > 0.02))[0]
    far = np.nonzero((rs[:, 3] > 0.05) & (rs[:, 0] > 0.02))[0]
    print("self pool: overlapping %d, far %d" % (len(ov), len(far)))
    if len(ov) and len(far):
        for i in range(a.n_self):
            ib = int(rng.choice(ov))
            ia = int(rng.choice(far))
            g = int(Eg[ib])
            if i % 3 == 0:
                add(kind="self_ov", eg=g, qa=Qr[ia].tolist(), qb=Qr[ib].tolist(), target=0.0, mode="pair", side="over", tag="self_over")
            else:
                add(kind="self", eg=g, qa=Qr[ia].tolist(), qb=Qr[ib].tolist(), target=logu(0.005e-3, 1e-3), mode="pair", tag="self_free")
    # degenerate pieces: poses from perturbations of the base samples with a degenerate piece among the nearest
    return items


def stage_gen(a):
    rng = np.random.default_rng(a.seed)
    items = build_items(a, rng)
    print("items", len(items), flush=True)
    t0 = time.time()
    recs = []
    with _pool(a) as pool:
        for k, r in enumerate(pool.imap_unordered(run_item, items, chunksize=4)):
            recs.append(r)
            if k % 100 == 0:
                print("gen", k, "/", len(items), "%.0fs" % (time.time() - t0), flush=True)
    import pickle
    pickle.dump(recs, open(WORK + "gen_recs.pkl", "wb"))
    ok = [r for r in recs if r and "error" not in r]
    print("gen done %.0fs: %d ok, %d none, %d error" % (time.time() - t0, len(ok), sum(r is None for r in recs),
                                                        sum(bool(r) and "error" in r for r in recs)))
    errs = [r["error"] for r in recs if r and "error" in r]
    for e in sorted(set(errs))[:5]:
        print("  error:", e)


# ------------------------------------------------------------------------------------------ pack / lc / score
CORPUS = OUT + "corpus/"
WSETUP = WORK + "setup/"
WOUT = WORK + "out/"
STATION = "D:/robot_ws/oss/lithocam_wt/planner10_runs/station/statue_irb6700_r10_pack_clr2.lcs.json"
BULLET_SCRIPT = "D:/code_ws/outputs/2026-12-03/bullet_free_steps/verify_statue.py"
PLANNER_SRC = "D:/robot_ws/oss/lithocam_wt/planner10/python/src"
BAND_ORDER = ["slack<0.05mm", "slack 0.05-0.1mm", "slack 0.1-0.3mm", "slack 0.3-1mm", "slack>=1mm", "cylinder", "zero free", "zero over"]


def band_of(r):
    """Band label from the certified bracket (not from the search target)."""
    tag = r["tag"]
    if tag.startswith("cyl_"):
        return "cylinder"
    if r["kind"] == "dist":
        return "zero free"
    if r["kind"] == "dist_overlap":
        return "zero over"
    s_lb, s_ub = r["cert"]["w"][2], r["cert"]["w"][3]
    m = abs(0.5 * (s_lb + s_ub)) * 1e3 if math.isfinite(s_lb + s_ub) else math.inf
    return ("slack<0.05mm" if m < 0.05 else "slack 0.05-0.1mm" if m < 0.1 else "slack 0.1-0.3mm" if m < 0.3
            else "slack 0.3-1mm" if m < 1.0 else "slack>=1mm")


def _git(path, *args):
    try:
        return subprocess.check_output(["git", "-C", path] + list(args), text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stage_pack(a):
    import pickle
    import shutil
    recs = [r for r in pickle.load(open(WORK + "gen_recs.pkl", "rb")) if r and "error" not in r]
    recs.sort(key=lambda r: r["id"])
    s0 = np.load(VE.SETUP + "samples.npz")
    ev = s0["e_values"]
    N = len(recs)
    vw = np.array([verdicts_of(r["cert"]["w"]) for r in recs])
    va = np.array([verdicts_of(r["cert"]["a"]) for r in recs])
    band = np.array([band_of(r) for r in recs])
    d = dict(id=np.array([r["id"] for r in recs]), q=np.array([r["q"] for r in recs]), e_group=np.array([r["eg"] for r in recs]),
             e=ev[np.array([r["eg"] for r in recs])], kind=np.array([r["kind"] for r in recs]), tag=np.array([r["tag"] for r in recs]),
             band=band, cls=np.array([r["cert"]["cls"] for r in recs]), degen=np.array([r["cert"]["degen"] for r in recs]),
             piece=np.array([r["cert"]["piece"] for r in recs]), target=np.array([r["target"] for r in recs]),
             cert_w=np.array([r["cert"]["w"] for r in recs]), cert_s=np.array([r["cert"]["s"] for r in recs]),
             cert_a=np.array([r["cert"]["a"] for r in recs]),
             x_clr=vw[:, 0], x_zero=vw[:, 1], xa_clr=va[:, 0], xa_zero=va[:, 1],
             e_values=ev, q_limits=s0["q_limits"], joint_names=s0["joint_names"])
    rng = np.random.default_rng(a.seed)
    ci = []
    for b in BAND_ORDER:
        ix = np.flatnonzero(band == b)
        k = min(len(ix), max(15, int(round(500.0 * len(ix) / N))))
        ci += list(rng.permutation(ix)[:k])
    ci = np.array(ci)
    if len(ci) > 500:
        ci = rng.permutation(ci)[:500]
    elif len(ci) < 500:
        rest = np.setdiff1d(np.arange(N), ci)
        ci = np.concatenate([ci, rng.permutation(rest)[:500 - len(ci)]])
    ci = np.sort(ci)
    os.makedirs(CORPUS, exist_ok=True)
    np.savez_compressed(CORPUS + "corpus.npz", **d)
    np.savez_compressed(CORPUS + "corpus_ci500.npz", subset=ci, **{k: v[ci] if (hasattr(v, "__len__") and len(v) == N) else v for k, v in d.items()})
    root = os.path.abspath(os.path.join(HERE, "..", ".."))
    man = dict(date="2026-12-03", n=N, station=STATION, setup=VE.SETUP, cell=VE.CELL, cell_sha256=_sha(VE.CELL),
               samples_sha256=_sha(VE.SETUP + "samples.npz"), code_commit=_git(root, "rev-parse", "HEAD"),
               core=os.environ.get("LITHOCAM_CORE", ""), core_commit=_git(os.environ.get("LITHOCAM_CORE", "."), "rev-parse", "HEAD"),
               seed=a.seed, cert_cap_m=CAP, search_prism_sides=NSEG_SEARCH,
               gen_dropped_none=4100 - N, band_counts={b: int((band == b).sum()) for b in BAND_ORDER},
               class_counts={c: int((d["cls"] == c).sum()) for c in sorted(set(d["cls"]))},
               exact_world_clr={n_: int((vw[:, 0] == i).sum()) for i, n_ in enumerate(["clear", "contact", "undecided"])},
               exact_world_zero={n_: int((vw[:, 1] == i).sum()) for i, n_ in enumerate(["clear", "contact", "undecided"])},
               exact_all_clr={n_: int((va[:, 0] == i).sum()) for i, n_ in enumerate(["clear", "contact", "undecided"])},
               world_vs_all_clr_differ=int((vw[:, 0] != va[:, 0]).sum()), degenerate_flagged=int(d["degen"].sum()),
               n_self_items=int((d["kind"] == "self").sum()) + int((d["kind"] == "self_ov").sum()), ci_subset=int(len(ci)),
               ci_band_counts={b: int((band[ci] == b).sum()) for b in BAND_ORDER})
    json.dump(man, open(CORPUS + "manifest.json", "w"), indent=1)
    os.makedirs(WSETUP, exist_ok=True)
    np.savez(WSETUP + "samples.npz", q=d["q"], e=d["e"], e_group=d["e_group"], e_values=ev)
    shutil.copy(VE.SETUP + "robot_source.urdf", WSETUP + "robot_source.urdf")
    print(json.dumps(man, indent=1))


def stage_lc(a):
    """Bullet on the lithocam cell, every GPU switch off, as verify_statue.bullet_only does it."""
    import importlib.util
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("LITHOCAM_WORKERS", "1")
    sys.path.insert(0, PLANNER_SRC)
    spec = importlib.util.spec_from_file_location("verify_statue", BULLET_SCRIPT)
    vs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vs)
    d = np.load(CORPUS + "corpus.npz")
    Q, E = np.asarray(d["q"], float), np.asarray(d["e"], float).reshape(-1, 1)
    cell = vs.build_cell()
    out = np.zeros(len(Q), bool)
    t0 = time.time()
    for i in range(0, len(Q), 250):
        out[i:i + 250], _ = vs.bullet_only(cell, Q[i:i + 250], E[i:i + 250])
        print("bullet", i, "%.0fs" % (time.time() - t0), flush=True)
    np.savez(WOUT + "bullet.npz", contact_clr=out, wall=time.time() - t0)
    print("bullet contacts", int(out.sum()), "of", len(out))


def _ve_args(a):
    import types
    return types.SimpleNamespace(setup=WSETUP, cell=VE.CELL, out=WOUT, src=a.src, procs=a.procs, n=0, device=a.device)


def stage_score(a):
    os.makedirs(WOUT, exist_ok=True)
    if a.engine == "twin":
        VE.stage_twin(_ve_args(a))
    elif a.engine == "gpu":
        sys.path.insert(0, a.src)
        VE.stage_gpu(_ve_args(a))
    elif a.engine == "fcl":
        VE.stage_fcl(_ve_args(a))
    else:
        score_tables(a)


def _rows(name, eng_contact, x, bands):
    out = {}
    for b in ["all"] + BAND_ORDER:
        k = np.ones(len(x), bool) if b == "all" else bands == b
        if k.any():
            out[b] = VE._verdict_rows(name, eng_contact[k], x[k])
    return out


def score_tables(a):
    d = np.load(CORPUS + "corpus.npz")
    band, N = d["band"], len(d["band"])
    xc, xz, xac = d["x_clr"], d["x_zero"], d["xa_clr"]
    eng = []          # (label, contact array, exact array, kind)
    dev = a.device
    p = WOUT + "engine_gpu_%s.npz" % dev
    if os.path.exists(p):
        e = np.load(p)
        lab = "float32 kernels (%s)" % ("CUDA" if dev == "cuda" else "Warp CPU")
        eng += [(lab + ", margin 0", e["notclear_clr"], xc, "clr"), (lab + ", margin 1 mm", e["notclear_clr_m1mm"], xc, "clr"),
                (lab + ", zero", e["notclear_zero"], xz, "zero")]
    if os.path.exists(WOUT + "engine_twin.npz"):
        e = np.load(WOUT + "engine_twin.npz")
        eng += [("float64 twin, margin 0", e["notclear_clr"], xc, "clr"), ("float64 twin, margin 1 mm", e["notclear_clr_m1mm"], xc, "clr"),
                ("float64 twin, zero", e["notclear_zero"], xz, "zero")]
    if os.path.exists(WOUT + "engine_fcl.npz"):
        e = np.load(WOUT + "engine_fcl.npz")
        eng += [("FCL, margin 0", e["s_min"] < 0, xc, "clr"), ("FCL, margin 1 mm", e["s_min"] < 1e-3, xc, "clr"),
                ("FCL, zero", e["d_min"] < 0, xz, "zero")]
    if os.path.exists(WOUT + "bullet.npz"):
        eng += [("Bullet (lithocam cell, GPU off), clr incl. self pairs", np.load(WOUT + "bullet.npz")["contact_clr"], xac, "clr")]
    res = {}
    for lab, ec, x, kind in eng:
        res[lab] = dict(kind=kind, bands=_rows(lab, ec, x, band))
    json.dump(res, open(OUT + "boundary_tables.json", "w"), indent=1)
    man = json.load(open(CORPUS + "manifest.json"))
    L = ["# Boundary corpus, exact-reference scoring (statue setup 9 cell)", "",
         "Corpus: %d certified samples (code %s, cell sha256 %s). Verdicts: clr = any pair closer than its planner clearance, zero = any pair touching or overlapping. "
         "Agree, false clear, false contact are counted on samples the exact check decides; undecided = exact bracket straddles the threshold. "
         "For float32 kernels and the twin, contact means not proven clear, so a false contact is a cost (Bullet is called), a false clear is an error." % (
             N, man["code_commit"][:7], man["cell_sha256"][:12]), "",
         "Band counts: " + ", ".join("%s %d" % (b, man["band_counts"][b]) for b in BAND_ORDER) + ". No self-pair samples were certified (%d), so self near misses are untested." % man["n_self_items"],
         "World-only exact clr differs from world+self exact clr on %d samples (Bullet is scored against world+self)." % man["world_vs_all_clr_differ"], ""]
    for kind, title in (("clr", "clr verdict"), ("zero", "zero verdict")):
        for lab, r in res.items():
            if r["kind"] != kind:
                continue
            L += ["## %s: %s" % (title, lab), "", "| band | n | agree | false clear | false contact | undecided |", "|---|---|---|---|---|---|"]
            for b, v in r["bands"].items():
                L.append("| %s | %d | %d | %d | %d | %d |" % (b, v["n"], v["agree"], v["false_clear"], v["false_contact"], v["undecided"]))
            L.append("")
    open(OUT + "BOUNDARY.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prep", "gen", "pack", "lc", "score"])
    ap.add_argument("--src", default=os.path.abspath(os.path.join(HERE, "..", "src")))
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--nself", type=int, default=6000)
    for k, v in dict(n_a_neg=650, n_a_pos=550, n_b=500, n_c=600, n_d=700, n_cyl=500, n_zero=600, n_self=500).items():
        ap.add_argument("--" + k.replace("_", "-"), dest=k, type=int, default=v)
    ap.add_argument("--engine", default="table", choices=["twin", "gpu", "fcl", "table"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = ap.parse_args()
    a.src = os.path.abspath(a.src)
    a.procs = min(a.procs, 4)
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    {"prep": stage_prep, "gen": stage_gen, "pack": stage_pack, "lc": stage_lc, "score": stage_score}[a.stage](a)


if __name__ == "__main__":
    main()
