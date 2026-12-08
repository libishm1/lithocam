# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Score collision engines against the exact-reference verifier (lithocam.verify.exactdist) on a sample set.

Stages (each reads and writes npz files in --out, so they can run in different Python environments):
  exact     exact verdicts for every sample: 'clr' (any checked pair under its clearance) and 'zero' (any checked pair
            touching or overlapping), each clear / contact / undecided. Every pair needed for the verdict is proven in
            rationals (axis boxes in bulk, GJK-proposed certificates otherwise). Stops per sample once the verdict is proven.
  interval  certified bracket of the least distance and the least slack (distance - clearance) per sample.
  gpu       lithocam.gpu.convexdist.ClearProblem (float32 Warp kernels; --device cpu runs the same kernels on the Warp CPU
            device, which needs no GPU lock) and, with --twin, the float64 CPU twin (gjk_cpu).
  fcl       python-fcl (BSD) distance on convex hulls and cylinders (run in D:/tools/refengines_env).
  table     RESULTS.md: per engine agree, false clear, false contact, undecided, distance error vs the interval.
Bullet needs no stage: its verdicts and distances are in the study's samples.npz.

Sample set: a Tesseract-style cell exported by the 2026-12-03 GPU study (cell.npz: link hulls, tool cylinders, 5,073 convex
part pieces, the turntable cylinder, the clearance table). Poses are rebuilt in float64 from the URDF.

Example (PowerShell):  $env:PYTHONPATH="python/src"; python python/tools/verify_engines.py exact --procs 4
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing as mp
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

SETUP = "D:/code_ws/outputs/2026-12-02/curobo_eval/data/setup09/"
CELL = "D:/code_ws/outputs/2026-12-03/gpu_gjk/data/cell.npz"
OUT = "D:/code_ws/outputs/2026-12-03/exactref/"
STUDY_RESULTS = "D:/code_ws/outputs/2026-12-03/gpu_gjk/data/results_AB.npz"
CAP = 0.15
NB = 11
LINKS = ["link_1", "link_2", "link_3", "link_4", "link_5", "link_6"]


# ----------------------------------------------------------------------------------------------- the cell
def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


class Cell:
    """Geometry of the study cell and float64 forward kinematics (rebuilt from the URDF, as the study did)."""

    def __init__(self, setup=SETUP, cell=CELL):
        self.setup = setup
        c = np.load(cell)
        self.clr = c["clr"]
        self.allow = c["allow"]
        self.names = [str(x) for x in c["body_names"]]
        lv, lo = c["link_verts"], c["link_off"]
        self.link_verts = [lv[lo[i]:lo[i + 1]] for i in range(6)]
        self.cyl = c["cyl"]                                   # (5, 18): 4x4 in tool0, radius, length
        self.part_verts, self.part_off = c["part_verts"], c["part_off"]
        self.part_pose = c["part_pose"]
        self.Pinv = np.stack([np.linalg.inv(P) for P in self.part_pose])
        self.turn_T = c["turn_cyl_in_part"]
        self.turn_r, self.turn_len = float(c["turn_cyl_rl"][0]), float(c["turn_cyl_rl"][1])
        self.npieces = len(self.part_off) - 1
        self.plo = np.minimum.reduceat(self.part_verts, self.part_off[:-1], axis=0)
        self.phi = np.maximum.reduceat(self.part_verts, self.part_off[:-1], axis=0)
        root = ET.parse(setup + "robot_source.urdf").getroot()
        self.joints = []
        for j in root.findall("joint"):
            o = j.find("origin")
            ax = j.find("axis")
            self.joints.append((j.find("parent").get("link"), j.find("child").get("link"), j.get("type"),
                                np.array(o.get("xyz").split(), float), np.array(o.get("rpy").split(), float),
                                None if ax is None else np.array(ax.get("xyz").split(), float)))

    def piece(self, p):
        return self.part_verts[self.part_off[p]:self.part_off[p + 1]]

    def fk(self, q):
        N = len(q)
        T = {"world": np.tile(np.eye(4), (N, 1, 1))}
        qi = 0
        for par, ch, typ, xyz, rp, ax in self.joints:
            M = np.eye(4)
            M[:3, :3] = _rpy(*rp)
            M[:3, 3] = xyz
            if typ == "revolute":
                a = q[:, qi]
                qi += 1
                ax = ax / np.linalg.norm(ax)
                K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                R = np.tile(np.eye(4), (N, 1, 1))
                R[:, :3, :3] = np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * (K @ K)
                T[ch] = T[par] @ (M @ R)
            else:
                T[ch] = T[par] @ M
        return T

    def poses(self, q, eg):
        """(N, 11, 4, 4) float64 frame of each robot body in the part frame (link frames, then tool cylinders)."""
        T = self.fk(q)
        W = np.empty((len(q), NB, 4, 4))
        for i in range(6):
            W[:, i] = T["link_%d" % (i + 1)]
        for j in range(5):
            W[:, 6 + j] = T["tool0"] @ self.cyl[j][:16].reshape(4, 4)
        return np.einsum("nij,nbjk->nbik", self.Pinv[eg], W)


# -------------------------------------------------------------------------------------- exact stage workers
G = {}


def _low_priority():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL


def _init_exact(setup, cell, src):
    _low_priority()
    if src and src not in sys.path:
        sys.path.insert(0, src)
    from lithocam.verify import exactdist as X
    s = np.load(setup + "samples.npz")
    cl = Cell(setup, cell)
    G.update(X=X, cell=cl, q=s["q"], eg=s["e_group"])
    G["Wp"] = cl.poses(s["q"], s["e_group"])
    G["turn"] = X.Convex(*X.cylinder_polytopes(cl.turn_r, 0.5 * cl.turn_len, cl.turn_T))


def _bodies(i):
    X, cl, Wp = G["X"], G["cell"], G["Wp"]
    out = []
    for b in range(6):
        R, t = Wp[i, b, :3, :3], Wp[i, b, :3, 3]
        out.append(X.Convex(cl.link_verts[b] @ R.T + t))
    for j in range(5):
        out.append(X.Convex(*X.cylinder_polytopes(float(cl.cyl[j][16]), 0.5 * float(cl.cyl[j][17]), Wp[i, 6 + j])))
    return out


def _piece(p):
    X = G["X"]
    V = G["cell"].piece(p)
    c = X.Convex.__new__(X.Convex)
    c.outer = c.inner = V
    c.lo, c.hi = G["cell"].plo[p], G["cell"].phi[p]
    return c


def _candidates(i, bodies, c_override=None, cap=None):
    """Checked pairs of sample i not yet proven clear by an axis box: (box_lb, b, w, p, c, overlaps_box)."""
    X, cl = G["X"], G["cell"]
    cand = []
    for b in range(NB):
        B = bodies[b]
        for w in (0, 1):
            if cl.allow[b, w]:
                continue
            c = float(cl.clr[b, w]) if c_override is None else float(c_override)
            if w == 0:
                P = G["turn"]
                lo, hi = P.lo[None], P.hi[None]
                idx = np.array([-1])
            else:
                lo, hi = cl.plo, cl.phi
                idx = None
            lbb = X.box_lower_bound(B.lo, B.hi, lo, hi)
            keep = ~X.axis_clear_boxes(B.lo, B.hi, lo, hi, c)
            if cap is not None:
                keep &= lbb < cap
            ov = ~X.axis_clear_boxes(B.lo, B.hi, lo, hi, 0.0)
            for k in np.nonzero(keep)[0]:
                cand.append((float(lbb[k]), b, w, -1 if w == 0 else int(k), c, bool(ov[k])))
    cand.sort(key=lambda r: r[0])
    return cand


def _shape(w, p):
    return G["turn"] if w == 0 else _piece(p)


def exact_sample(i):
    X = G["X"]
    t0 = time.perf_counter()
    bodies = _bodies(i)
    cand = _candidates(i, bodies)
    seen = {}
    verdict, und, n_gjk = "clear", 0, 0
    for lbb, b, w, p, c, ov in cand:
        P = _shape(w, p)
        B = bodies[b]
        s, pb = X.decide_pair(B.outer, B.inner, P.outer, P.inner, c)
        n_gjk += 1
        seen[(b, w, p)] = (s, pb)
        if s == X.UNDER:
            verdict = "contact"
            break
        if s == X.UNDECIDED:
            und += 1
    if verdict != "contact" and und:
        verdict = "undecided"
    v0, und0 = "clear", 0
    if verdict != "clear":
        zc = [r for r in cand if r[5]]
        zc.sort(key=lambda r: seen[(r[1], r[2], r[3])][1].ub if (r[1], r[2], r[3]) in seen else math.inf)
        for lbb, b, w, p, c, ov in zc:
            rec = seen.get((b, w, p))
            if rec is not None and rec[0] == X.CLEAR:
                continue
            P = _shape(w, p)
            B = bodies[b]
            s, pb = X.decide_pair(B.outer, B.inner, P.outer, P.inner, 0.0)
            n_gjk += 1
            if s == X.UNDER:
                v0 = "contact"
                break
            if s == X.UNDECIDED:
                und0 += 1
        if v0 != "contact" and und0:
            v0 = "undecided"
    return i, verdict, v0, len(cand), n_gjk, time.perf_counter() - t0


def interval_sample(i):
    """Certified bracket of the least distance and least slack of sample i (non-allowed pairs)."""
    X, cl = G["X"], G["cell"]
    t0 = time.perf_counter()
    bodies = _bodies(i)
    cand = []
    for b in range(NB):
        B = bodies[b]
        for w in (0, 1):
            if cl.allow[b, w]:
                continue
            c = float(cl.clr[b, w])
            if w == 0:
                lbb = X.box_lower_bound(B.lo, B.hi, G["turn"].lo[None], G["turn"].hi[None])
                ks = [0]
            else:
                lbb = X.box_lower_bound(B.lo, B.hi, cl.plo, cl.phi)
                ks = np.nonzero(lbb < CAP)[0]
            for k in ks:
                cand.append((float(lbb[k]), b, w, -1 if w == 0 else int(k), c))
    cand.sort(key=lambda r: r[0])
    cmax = float(cl.clr.max())
    d_lb = s_lb = d_ub = s_ub = math.inf
    n = 0
    for lbb, b, w, p, c in cand:
        if lbb >= d_ub and lbb - cmax >= s_ub:
            break
        B, P = bodies[b], _shape(w, p)
        pb = X.bound_pair(B.outer, B.inner, P.outer, P.inner)
        n += 1
        d_lb, d_ub = min(d_lb, pb.lb), min(d_ub, pb.ub)
        s_lb, s_ub = min(s_lb, pb.lb - c), min(s_ub, pb.ub - c)
    return i, d_lb, d_ub, s_lb, s_ub, n, time.perf_counter() - t0


def _pool(procs, setup, cell, src):
    return mp.get_context("spawn").Pool(procs, initializer=_init_exact, initargs=(setup, cell, src))


def stage_exact(a):
    src = a.src
    s = np.load(a.setup + "samples.npz")
    N = int(a.n or len(s["q"]))
    t0 = time.time()
    code = {"clear": 0, "contact": 1, "undecided": 2}
    v_clr, v_zero = np.zeros(N, np.int8), np.zeros(N, np.int8)
    npairs, ngjk, secs = np.zeros(N, int), np.zeros(N, int), np.zeros(N)
    with _pool(a.procs, a.setup, a.cell, src) as pool:
        for k, (i, v, v0, npr, ng, sec) in enumerate(pool.imap_unordered(exact_sample, range(N), chunksize=8)):
            v_clr[i], v_zero[i], npairs[i], ngjk[i], secs[i] = code[v], code[v0], npr, ng, sec
            if k % 200 == 0:
                print("exact", k, "/", N, "%.0fs" % (time.time() - t0), flush=True)
    wall = time.time() - t0
    np.savez(a.out + "exact_verdicts.npz", v_clr=v_clr, v_zero=v_zero, npairs=npairs, ngjk=ngjk, secs=secs, wall=wall, N=N)
    print("exact done, wall %.0f s, cpu %.0f s, undecided clr %d zero %d" % (wall, secs.sum(), (v_clr == 2).sum(), (v_zero == 2).sum()))


def stage_interval(a):
    s = np.load(a.setup + "samples.npz")
    N = int(a.n or len(s["q"]))
    sel = np.nonzero((s["d_world_m"][:N] > 0) & (s["d_world_m"][:N] < CAP))[0]
    out = np.full((N, 4), np.nan)
    cnt = np.zeros(N, int)
    t0 = time.time()
    with _pool(a.procs, a.setup, a.cell, a.src) as pool:
        for k, (i, dl, du, sl, su, n, sec) in enumerate(pool.imap_unordered(interval_sample, sel.tolist(), chunksize=4)):
            out[i] = (dl, du, sl, su)
            cnt[i] = n
            if k % 200 == 0:
                print("interval", k, "/", len(sel), "%.0fs" % (time.time() - t0), flush=True)
    np.savez(a.out + "exact_intervals.npz", d_lb=out[:, 0], d_ub=out[:, 1], s_lb=out[:, 2], s_ub=out[:, 3], npairs=cnt,
             wall=time.time() - t0)
    print("interval done, wall %.0f s, %d samples" % (time.time() - t0, len(sel)))


# ---------------------------------------------------------------------------------- gpu / twin engines
def _clear_problem(cell, C, zero, margin):
    bodies, shift = [], []
    for i in range(6):
        S, c = C.mesh_shape(cell.link_verts[i])
        bodies.append(S)
        shift.append(c)
    for j in range(5):
        bodies.append(C.cylinder_shape(float(cell.cyl[j][16]), float(cell.cyl[j][17])))
        shift.append(np.zeros(3))
    turn = [C.cylinder_piece(cell.turn_r, cell.turn_len, cell.turn_T)]
    part = [C.vertex_piece(cell.piece(p)) for p in range(cell.npieces)]
    thr = np.full((2, NB), -1.0)
    for b in range(NB):
        for w in (0, 1):
            if not cell.allow[b, w]:
                thr[w, b] = (0.0 if zero else float(cell.clr[b, w])) + margin
    return C.ClearProblem(bodies, [turn, part], thr), shift


def _centre_poses(cell, Wp, shift):
    N = len(Wp)
    R = np.empty((N, 2, NB, 3, 3))
    t = np.empty((N, 2, NB, 3))
    for b in range(NB):
        Rb = Wp[:, b, :3, :3]
        tb = Wp[:, b, :3, 3] + np.einsum("nij,j->ni", Rb, shift[b])
        R[:, :, b], t[:, :, b] = Rb[:, None], tb[:, None]
    return R, t


CONFIGS = [("clr", False, 0.0), ("clr_m1mm", False, 1e-3), ("zero", True, 0.0)]


def stage_gpu(a):
    sys.path.insert(0, a.src)
    import lithocam.gpu as LG
    from lithocam.gpu import convexdist as C
    if a.device == "cpu":
        import warp as wp
        wp.config.log_level = wp.LOG_WARNING
        wp.init()
        LG._wp = wp
        C.DEVICE = "cpu"
    elif not LG.available():
        raise SystemExit("no CUDA path: " + LG.why_not())
    else:
        print("CUDA path: the caller must hold the GPU lock for this run", flush=True)
    s = np.load(a.setup + "samples.npz")
    N = int(a.n or len(s["q"]))
    cell = Cell(a.setup, a.cell)
    Wp = cell.poses(s["q"][:N], s["e_group"][:N])
    res = {}
    for name, zero, m in CONFIGS:
        prob, shift = _clear_problem(cell, C, zero, m)
        R, t = _centre_poses(cell, Wp, shift)
        t0 = time.time()
        nc = prob.notclear(R, t)
        res["notclear_" + name] = nc
        res["secs_" + name] = time.time() - t0
        print("gpu", a.device, name, "notclear", int(nc.sum()), "%.1fs" % (time.time() - t0), flush=True)
    np.savez(a.out + "engine_gpu_%s.npz" % a.device, **res)


def _init_twin(setup, cell_path, src):
    _low_priority()
    sys.path.insert(0, src)
    from lithocam.gpu import convexdist as C
    s = np.load(setup + "samples.npz")
    cell = Cell(setup, cell_path)
    Wp = cell.poses(s["q"], s["e_group"])
    probs = {}
    for name, zero, m in CONFIGS:
        probs[name], shift = _clear_problem_cpu(cell, C, zero, m)
    G.update(C=C, probs=probs, R_t=_centre_poses(cell, Wp, shift))


def _clear_problem_cpu(cell, C, zero, margin):
    return _clear_problem(cell, C, zero, margin)


def twin_sample(args):
    """notclear of sample i for config name: the float64 twin (gjk_cpu), same rule as ClearProblem.notclear_cpu with the
    box filter vectorised."""
    i, name = args
    C = G["C"]
    prob = G["probs"][name]
    R, t = G["R_t"][0][i], G["R_t"][1][i]
    for w in range(prob.nw):
        pcs = prob.world[w]
        lo = np.array([p.lo for p in pcs])
        hi = np.array([p.hi for p in pcs])
        for b in range(prob.nb):
            th = prob.thr[w, b]
            if th < 0:
                continue
            B = prob.bodies[b]
            Rb, c = R[w, b], t[w, b]
            e = np.abs(Rb) @ B.half + th + C.BOX_PAD_M
            ok = ~(np.any(c - e > hi, axis=1) | np.any(c + e < lo, axis=1))
            for k in np.nonzero(ok)[0]:
                p = pcs[k]
                lb, _, _ = C.gjk_cpu(B, Rb, c - p.centre, p.shape, p.R, np.zeros(3), th)
                if not lb > th:
                    return i, name, True
    return i, name, False


def stage_twin(a):
    s = np.load(a.setup + "samples.npz")
    N = int(a.n or len(s["q"]))
    res = {}
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.procs, initializer=_init_twin, initargs=(a.setup, a.cell, a.src)) as pool:
        for name, zero, m in CONFIGS:
            nc = np.zeros(N, bool)
            for i, _, v in pool.imap_unordered(twin_sample, [(i, name) for i in range(N)], chunksize=8):
                nc[i] = v
            res["notclear_" + name] = nc
            print("twin", name, int(nc.sum()), "%.0fs" % (time.time() - t0), flush=True)
    res["wall"] = time.time() - t0
    np.savez(a.out + "engine_twin.npz", **res)


# ------------------------------------------------------------------------------------------------ FCL
def stage_fcl(a):
    import fcl
    from scipy.spatial import ConvexHull
    s = np.load(a.setup + "samples.npz")
    N = int(a.n or len(s["q"]))
    cell = Cell(a.setup, a.cell)
    Wp = cell.poses(s["q"][:N], s["e_group"][:N])
    patched = []

    def convex(V, tag):
        try:
            h = ConvexHull(V)
        except Exception:                         # flat piece: add a vertex 1e-5 off its plane (as the study did for MuJoCo)
            u, sv, vt = np.linalg.svd(V - V.mean(0))
            V = np.vstack([V, V.mean(0) + 1e-5 * vt[2]])
            h = ConvexHull(V)
            patched.append(tag)
        f = np.hstack([np.full((len(h.simplices), 1), 3), h.simplices]).astype(np.int64).ravel()
        return fcl.Convex(np.ascontiguousarray(V, dtype=np.float64), len(h.simplices), f)
    t0 = time.time()
    body_geom = [convex(cell.link_verts[i], "link%d" % i) for i in range(6)] + \
                [fcl.Cylinder(float(cell.cyl[j][16]), float(cell.cyl[j][17])) for j in range(5)]
    part_obj = []
    for p in range(cell.npieces):
        part_obj.append(fcl.CollisionObject(convex(cell.piece(p), "piece%d" % p), fcl.Transform()))
    Tt = cell.turn_T
    turn_obj = fcl.CollisionObject(fcl.Cylinder(cell.turn_r, cell.turn_len), fcl.Transform(Tt[:3, :3], Tt[:3, 3]))
    print("fcl geometry built %.1fs, patched flat pieces: %s" % (time.time() - t0, patched), flush=True)
    req = fcl.DistanceRequest(enable_nearest_points=False)
    cmax = float(cell.clr.max())
    d_min = np.full(N, np.inf)
    s_min = np.full(N, np.inf)
    t0 = time.time()
    for i in range(N):
        cand = []
        for b in range(NB):
            R, t = Wp[i, b, :3, :3], Wp[i, b, :3, 3]
            if b < 6:
                V = cell.link_verts[b] @ R.T + t
                lo, hi = V.min(0), V.max(0)
            else:
                r, h = float(cell.cyl[b - 6][16]), 0.5 * float(cell.cyl[b - 6][17])
                e = np.abs(R) @ np.array([r, r, h])
                lo, hi = t - e, t + e
            for w in (0, 1):
                if cell.allow[b, w]:
                    continue
                if w == 0:
                    Tc = cell.turn_T
                    e = np.abs(Tc[:3, :3]) @ np.array([cell.turn_r, cell.turn_r, 0.5 * cell.turn_len])
                    plo, phi = (Tc[:3, 3] - e)[None], (Tc[:3, 3] + e)[None]
                else:
                    plo, phi = cell.plo, cell.phi
                g = np.maximum(np.maximum(plo - hi, lo - phi), 0.0)
                lbb = np.sqrt((g * g).sum(1)) * (1 - 1e-9)
                for k in np.nonzero(lbb < CAP)[0]:
                    cand.append((float(lbb[k]), b, w, int(k), float(cell.clr[b, w])))
        cand.sort(key=lambda r: r[0])
        objs = {}
        db = d_min[i]
        sb = s_min[i]
        for lbb, b, w, k, c in cand:
            if lbb >= db and lbb - cmax >= sb:
                break
            if b not in objs:
                R, t = Wp[i, b, :3, :3], Wp[i, b, :3, 3]
                objs[b] = fcl.CollisionObject(body_geom[b], fcl.Transform(R, t))
            o2 = turn_obj if w == 0 else part_obj[k]
            res = fcl.DistanceResult()
            d = fcl.distance(objs[b], o2, req, res)
            db, sb = min(db, d), min(sb, d - c)
        d_min[i], s_min[i] = db, sb
        if i % 500 == 0:
            print("fcl", i, "/", N, "%.0fs" % (time.time() - t0), flush=True)
    np.savez(a.out + "engine_fcl.npz", d_min=d_min, s_min=s_min, wall=time.time() - t0, patched=np.array(patched))
    print("fcl done %.0fs" % (time.time() - t0))


# ------------------------------------------------------------------------------------------------ table
def _verdict_rows(name, e_contact, x, note=""):
    """x: exact codes 0 clear, 1 contact, 2 undecided. e_contact: engine says contact (or not proven clear)."""
    dec = x != 2
    agree = int(((e_contact == (x == 1)) & dec).sum())
    fc = int(((~e_contact) & (x == 1)).sum())
    fk = int((e_contact & (x == 0)).sum())
    n = len(x)
    return dict(engine=name, n=n, decided=int(dec.sum()), agree=agree, false_clear=fc, false_contact=fk,
                undecided=int((~dec).sum()), engine_contact=int(e_contact.sum()), note=note)


def _dist_err(d_eng, lo, hi):
    ok = np.isfinite(lo) & np.isfinite(hi) & (d_eng > 0) & np.isfinite(d_eng)
    if not ok.any():
        return None
    ex = np.maximum(np.maximum(lo[ok] - d_eng[ok], d_eng[ok] - hi[ok]), 0.0)
    mid = 0.5 * (lo[ok] + hi[ok])
    return dict(n=int(ok.sum()), max_outside=float(ex.max()), n_outside=int((ex > 0).sum()),
                max_abs_vs_mid=float(np.abs(d_eng[ok] - mid).max()), max_width=float((hi[ok] - lo[ok]).max()))


def stage_table(a):
    s = np.load(a.setup + "samples.npz")
    ex = np.load(a.out + "exact_verdicts.npz")
    N = int(ex["N"])
    iv = np.load(a.out + "exact_intervals.npz") if os.path.exists(a.out + "exact_intervals.npz") else None
    xc, xz = ex["v_clr"], ex["v_zero"]
    rows = []
    dist = []
    sB = s["d_world_m"][:N]
    slB = -s["depth_clr_m"][:N]
    rows.append(("Bullet (Tesseract, study samples.npz)", _verdict_rows("clr", s["contact_clr"][:N], xc), _verdict_rows("zero", s["contact0"][:N], xz)))
    if iv is not None:
        dist.append(("Bullet", _dist_err(sB, iv["d_lb"][:N], iv["d_ub"][:N]), _dist_err(slB, iv["s_lb"][:N], iv["s_ub"][:N])))
    for dev in ("cuda", "cpu"):
        p = a.out + "engine_gpu_%s.npz" % dev
        if os.path.exists(p):
            e = np.load(p)
            lab = "GPU float32 ClearProblem (%s device)" % ("CUDA" if dev == "cuda" else "Warp CPU")
            rows.append((lab + ", margin 0", _verdict_rows("clr", e["notclear_clr"], xc), _verdict_rows("zero", e["notclear_zero"], xz)))
            rows.append((lab + ", margin 1 mm (planner pre-filter)", _verdict_rows("clr", e["notclear_clr_m1mm"], xc), None))
    if os.path.exists(a.out + "engine_twin.npz"):
        e = np.load(a.out + "engine_twin.npz")
        rows.append(("float64 CPU twin (gjk_cpu), margin 0", _verdict_rows("clr", e["notclear_clr"], xc), _verdict_rows("zero", e["notclear_zero"], xz)))
        rows.append(("float64 CPU twin, margin 1 mm", _verdict_rows("clr", e["notclear_clr_m1mm"], xc), None))
    if os.path.exists(a.out + "engine_fcl.npz"):
        e = np.load(a.out + "engine_fcl.npz")
        rows.append(("FCL (python-fcl, libccd GJK)", _verdict_rows("clr", e["s_min"] < 0, xc), _verdict_rows("zero", e["d_min"] < 0, xz)))
        if iv is not None:
            dist.append(("FCL", _dist_err(e["d_min"], iv["d_lb"][:N], iv["d_ub"][:N]), _dist_err(e["s_min"] + 0.0, iv["s_lb"][:N], iv["s_ub"][:N])))
    if os.path.exists(STUDY_RESULTS) and iv is not None:
        r = np.load(STUDY_RESULTS)
        cell = Cell(a.setup, a.cell)
        for key, lab in (("UB32_cap015", "study GPU kernel float32 (UB)"), ("UB64", "study GPU kernel float64 (UB)")):
            U = np.where(cell.allow[None], np.inf, r[key]).reshape(len(r[key]), -1)
            d = U.min(1)[:N]
            dist.append((lab, _dist_err(np.where(d < CAP, d, np.inf), iv["d_lb"][:N], iv["d_ub"][:N]), None))
    L = ["# Exact-reference verification of collision engines, statue setup 9", "",
         "Samples %d. Exact reference: lithocam.verify.exactdist (GJK proposes, rational arithmetic verifies). Verdict kinds: "
         "clr = any checked pair closer than its planner clearance (10 mm; 0 mm cutter_tip vs turntable; cutter_tip vs part not checked); "
         "zero = any checked pair touching or overlapping." % N, ""]
    nx = {k: int((v == 2).sum()) for k, v in (("clr", xc), ("zero", xz))}
    L += ["Exact verdicts: clr contact %d, clear %d, undecided %d. zero contact %d, clear %d, undecided %d." % (
        (xc == 1).sum(), (xc == 0).sum(), nx["clr"], (xz == 1).sum(), (xz == 0).sum(), nx["zero"]), ""]
    ncand = int(ex["npairs"].sum())
    total = N * (10 * (1 + 5073) + 1)
    L += ["Exact stage: wall %.0f s on 4 low-priority processes, CPU time %.0f s. Of %d checked pairs %d were not proven by an axis box and "
          "went to GJK proposal plus rational check (%d decisions made, early stop per sample); the rest are axis-box proofs." % (
              float(ex["wall"]), float(ex["secs"].sum()), total, ncand, int(ex["ngjk"].sum())), ""]
    if iv is not None:
        sl, su = iv["s_lb"][:N], iv["s_ub"][:N]
        okb = np.isfinite(sl) & np.isfinite(su)
        mid = np.abs(0.5 * (sl + su))
        L += ["Stress of the sample set (non-penetrating samples, certified least slack = distance - clearance): within 0.3 mm of the "
              "clearance %d, within 1 mm %d, within 3 mm %d of %d. Widest certified bracket %.3g mm." % (
                  int((okb & (mid < 3e-4)).sum()), int((okb & (mid < 1e-3)).sum()), int((okb & (mid < 3e-3)).sum()), int(okb.sum()),
                  1e3 * float(np.nanmax((su - sl)[okb]))), ""]
    for kind, idx in (("clr (planner clearances)", 1), ("zero (touch or overlap)", 2)):
        L += ["## Verdict agreement, " + kind, "",
              "| engine | decided by exact | agree | false clear | false contact | undecided by exact | engine contact |", "|---|---|---|---|---|---|---|"]
        for lab, rc, rz in rows:
            r = (rc, rz)[idx - 1]
            if r is None:
                continue
            L.append("| %s | %d | %d | %d | %d | %d (%.2f %%) | %d |" % (lab, r["decided"], r["agree"], r["false_clear"], r["false_contact"],
                                                                      r["undecided"], 100.0 * r["undecided"] / r["n"], r["engine_contact"]))
        L.append("")
    L += ["For the GPU and twin rows the engine is a clear pre-filter: 'contact' means not proven clear, so a false contact is a pair "
          "the pre-filter passed to Bullet although the exact check proves it clear (a cost, not an error).", ""]
    if dist:
        L += ["## Distance against the certified interval (mm, samples with Bullet distance in (0, 0.15) m)", "",
              "outside = how far the engine value lies outside [LB, UB]; 0 means inside the certified bracket.", "",
              "| engine | least distance: n | max outside | n outside | max abs vs midpoint | least slack: max outside | n outside |", "|---|---|---|---|---|---|---|"]
        for lab, dd, ss in dist:
            if dd is None:
                continue
            L.append("| %s | %d | %.4f | %d | %.4f | %s | %s |" % (lab, dd["n"], 1e3 * dd["max_outside"], dd["n_outside"], 1e3 * dd["max_abs_vs_mid"],
                                                                   "-" if ss is None else "%.4f" % (1e3 * ss["max_outside"]),
                                                                   "-" if ss is None else str(ss["n_outside"])))
        L.append("")
        L.append("Widest certified bracket on any sample: %.3g mm." % (1e3 * max(d["max_width"] for _, d, _ in dist if d)))
    open(a.out + "RESULTS.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["exact", "interval", "gpu", "twin", "fcl", "table"])
    ap.add_argument("--setup", default=SETUP)
    ap.add_argument("--cell", default=CELL)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--src", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--n", type=int, default=0, help="first n samples only (0 = all)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="gpu stage: Warp CPU device or CUDA (needs the GPU lock)")
    a = ap.parse_args()
    a.src = os.path.abspath(a.src)
    a.procs = min(a.procs, 4)
    os.makedirs(a.out, exist_ok=True)
    if a.src not in sys.path:
        sys.path.insert(0, a.src)
    {"exact": stage_exact, "interval": stage_interval, "gpu": stage_gpu, "twin": stage_twin, "fcl": stage_fcl, "table": stage_table}[a.stage](a)


if __name__ == "__main__":
    main()
