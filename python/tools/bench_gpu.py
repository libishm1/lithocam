# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""GPU micro-benchmark: each lithocam.gpu kernel against its CPU reference, with the equivalence numbers.

    python tools/bench_gpu.py --smoke                      short versions (each case well under 60 s)
    python tools/bench_gpu.py --out DIR --tag after_restart [--cases ik,zmap,sdf,lscm] [--repeat 5]

Run from python/ (src on the path). Per case and device: the warm-up runs (the first includes Warp's kernel compile
or cache load and the CUDA context) are timed and reported SEPARATELY from the timed repeats; the timed repeats give
the median and p95 wall time, end to end (host-to-device copies, binning on the CPU, kernel, device-to-host copies).
The speed-up is CPU median / GPU median. The 3x rule (docs/GPU.md) is checked per case and printed as a hint only:
the shipping decision is the owner's, per kernel, after the full run.

Thermal guard (D18, tools/gpu_guard.py): before every run the GPU temperature is read; at --pause-at (80 C) the
bench waits until the GPU has cooled to --resume-at (60 C). With --abort-at the case stops instead. nvidia-smi
clocks, power, limits, temperature and clock event reasons are recorded before and after each case.

Cases (fixed seeds; sizes: smoke / full):
  ik    batch FK and all IK branches, UR10e and KR120: 2e4 / 1e6 poses; equivalence on 1e5 random joint vectors for
        every program robot (FK error, branch completeness, joint error). The CPU reference is the fastest numpy
        path (serial, or the batch cut into chunks on 2 or 4 threads; cpu_best picks it and reports it)
  zmap  ball, flat and bull rasters on a 100 mm / 600 mm square at 0.5 mm (40 k / 1.44 M cells) vs the
        THREADED C++ kernel (cut_passes_threaded; thread count = LITHOCAM_THREADS, default all logical CPUs)
  sdf   ball sweeps on a 1 mm SDF block 60 x 60 x 40 mm / 300 x 300 x 200 mm vs sdfstock numpy (the only CPU
        path: SdfStock.cut_ball per move, each move edits the shared grid, so it is serial)
  lscm  a 60 x 60 / 121 x 121 vertex relief sheet: float32 Warp CG vs numpy CGNR (the C++ algorithm)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import gpu_guard  # noqa: E402

CASES = ["ik", "zmap", "sdf", "lscm"]


def _git_hash() -> str:
    try:
        return subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return ""


class Timer:
    def __init__(self, guard: gpu_guard.Guard, abort_at: float = None):
        self.guard, self.abort_at = guard, abort_at

    def run(self, fn, warmup: int, repeat: int, budget_s: float):
        """(warm-up times, timed times, last result). Stops the timed repeats when the budget is spent."""
        warm, times, out = [], [], None
        t_start = time.perf_counter()
        for k in range(warmup + repeat):
            self.guard.check()
            if self.abort_at is not None:
                t = gpu_guard.temperature()
                if t is not None and t >= self.abort_at:
                    raise RuntimeError("GPU at {:.0f} C >= abort-at {:.0f} C".format(t, self.abort_at))
            t0 = time.perf_counter()
            out = fn()
            dt = time.perf_counter() - t0
            (warm if k < warmup else times).append(dt)
            if k >= warmup and time.perf_counter() - t_start > budget_s:
                break
        return warm, times, out


def cpu_best(fn, X, max_threads: int = 4):
    """The fastest CPU path of a batch function fn(X) over the rows of X: the serial numpy call or the same call on
    row chunks in a thread pool (numpy releases the GIL in its array loops). One probe run per thread count picks
    the fastest; ties go to fewer threads. Returns (callable, label). The thread count is capped by
    LITHOCAM_THREADS when that is set, so the CPU numbers use the same cap as the C++ kernels."""
    from concurrent.futures import ThreadPoolExecutor
    cap = os.environ.get("LITHOCAM_THREADS", "")
    if cap.isdigit() and int(cap) > 0:
        max_threads = min(max_threads, int(cap))

    def chunked(th):
        def run():
            if th == 1:
                return fn(X)
            with ThreadPoolExecutor(th) as ex:
                return list(ex.map(fn, np.array_split(X, 2 * th)))
        return run
    best, best_t, label = chunked(1), None, "serial numpy"
    for th in [t for t in (1, 2, 4, 8) if t <= max_threads]:
        f = chunked(th)
        f()                                   # warm
        t0 = time.perf_counter()
        f()
        dt = time.perf_counter() - t0
        if best_t is None or dt < 0.95 * best_t:
            best, best_t, label = f, dt, "serial numpy" if th == 1 else "numpy on {} threads".format(th)
    return best, label


def _stats(warm, times):
    t = np.asarray(times) if times else np.asarray([np.nan])
    return {"warmup_s": [round(x, 6) for x in warm], "n": len(times), "median_s": float(np.median(t)),
            "p95_s": float(np.percentile(t, 95)), "min_s": float(np.min(t))}


# ---------------------------------------------------------------- cases
def case_ik(a, T: Timer):
    from lithocam.gpu import kinematics as G
    from lithocam.studio import analytic_ik, program
    out = {"timing": {}, "equivalence": {}}
    n_eq = a.ik_eq
    for name in program.ROBOTS:
        r = program.load_robot(name)
        ik = analytic_ik.AnalyticIK(r)
        lo, hi = np.maximum(r.lower, -math.pi), np.minimum(r.upper, math.pi)
        Q = np.random.default_rng(11).uniform(lo, hi, (n_eq, 6))
        out["equivalence"][name] = G.compare(ik, Q)
    n = a.ik_n
    for name in ["ur10e", "kr120"]:
        r = program.load_robot(name)
        ik = analytic_ik.AnalyticIK(r)
        gik = G.GpuIK(ik)
        lo, hi = np.maximum(r.lower, -math.pi), np.minimum(r.upper, math.pi)
        Q = np.random.default_rng(12).uniform(lo, hi, (n, 6))
        Tp = ik.fk(Q)
        res = {}
        fk_cpu, res["fk_cpu_path"] = cpu_best(ik.fk, Q)        # fastest CPU path: serial or chunked over threads
        ik_cpu, res["ik_cpu_path"] = cpu_best(ik.solve, Tp)
        for label, fn in [("fk_cpu", fk_cpu), ("fk_gpu", lambda: gik.fk(Q)),
                          ("ik_cpu", ik_cpu), ("ik_gpu", lambda: gik.solve(Tp))]:
            w, t, _ = T.run(fn, a.warmup, a.repeat, a.budget)
            res[label] = _stats(w, t)
        res["fk_speedup"] = res["fk_cpu"]["median_s"] / res["fk_gpu"]["median_s"]
        res["ik_speedup"] = res["ik_cpu"]["median_s"] / res["ik_gpu"]["median_s"]
        out["timing"][name] = dict(res, n=n)
    return out


def _cutters():
    from lithocam.studio.core import lc
    cs = {}
    for name, kind, R, corner in [("ball3", "Ball", 3.0, 0.0), ("flat3", "Flat", 3.0, 0.0),
                                  ("bull3", "Bull", 3.0, 1.0)]:
        c = lc.Cutter()
        c.kind = getattr(lc.CutterKind, kind)
        c.radius = R
        c.corner = corner
        cs[name] = c
    return cs


def _raster(half, step, stepover, seed=0):
    rng = np.random.default_rng(seed)
    passes = []
    for k, y in enumerate(np.arange(-half, half + 1e-9, stepover)):
        xs = np.arange(-half, half + 1e-9, step)
        xs = xs if k % 2 == 0 else xs[::-1]
        z = 2.0 * np.sin(xs / 7.0) * np.cos(y / 9.0) - 3.0 + rng.uniform(-0.05, 0.05, len(xs))
        passes.append(np.c_[xs, np.full_like(xs, y) + rng.uniform(-0.01, 0.01, len(xs)), z, np.ones(len(xs))])
    return passes


def case_zmap(a, T: Timer):
    from lithocam.gpu import zmap as Z
    from lithocam.studio import core
    from lithocam.studio.core import lc
    half = a.zmap_half
    cell = 0.5
    passes = _raster(half - 5.0, 0.5, a.zmap_stepover)
    moves = Z.moves_from_passes(passes)
    cl_passes = []
    for P in passes:
        row = []
        for x, y, z, _ in P:
            c = lc.CLPoint()
            c.x, c.y, c.z, c.contact = float(x), float(y), float(z), True
            row.append(c)
        cl_passes.append(row)
    out = {"moves": int(len(moves)), "cell": cell, "cpu_reference": "cut_passes_threaded",
           "cpu_threads": core.threads(int(half * 2 / cell) ** 2),
           "has_threaded_kernel": hasattr(lc, "cut_passes_threaded")}
    if not out["has_threaded_kernel"]:
        raise RuntimeError("core has no cut_passes_threaded: the 3x rule needs the threaded CPU reference")
    for name, cutter in _cutters().items():
        def cpu():
            zm = lc.make_stock(-half, half, -half, half, cell, 0.0)
            core.cut_passes(zm, cutter, cl_passes)     # the threaded C++ kernel (cut_passes_threaded)
            return np.asarray(zm.z, float).reshape(zm.ny, zm.nx)
        zm0 = lc.make_stock(-half, half, -half, half, cell, 0.0)
        H0 = np.zeros((zm0.ny, zm0.nx))
        info = {}

        def gpu():
            return Z.stamp(H0, zm0.x0, zm0.y0, cell, cutter, moves, info=info)
        wc, tc, Hc = T.run(cpu, a.warmup, a.repeat, a.budget)
        wg, tg, Hg = T.run(gpu, a.warmup, a.repeat, a.budget)
        out[name] = {"cells": int(H0.size), "cpu": _stats(wc, tc), "gpu": _stats(wg, tg), "gpu_stages": dict(info),
                     "speedup": float(np.median(tc) / np.median(tg)), "equivalence": Z.compare(Hg, Hc)}
    return out


def case_sdf(a, T: Timer):
    from lithocam.gpu import sdf as G
    from lithocam.sdfstock import SdfStock
    L = np.array(a.sdf_box, float)
    rng = np.random.default_rng(3)
    P = np.cumsum(rng.normal(0, 1.5, (a.sdf_moves + 1, 3)), 0) + L / 2 + np.array([0, 0, L[2] / 4])
    P = np.clip(P, [-5, -5, L[2] / 4], L + 5)
    moves = np.stack([P[:-1], P[1:]], 1)

    def mk():
        return SdfStock.from_box([0, 0, 0], L, a.sdf_cell)
    ref = {}

    def cpu():
        s = mk()
        ref["v"] = G.cut_balls(s, moves, 3.0, force_cpu=True)
        return s
    info = {}
    got = {}

    def gpu():
        s = mk()
        got["v"] = G.cut_balls(s, moves, 3.0, info=info)
        return s
    wc, tc, sc = T.run(cpu, a.warmup, a.repeat, a.budget)
    wg, tg, sg = T.run(gpu, a.warmup, a.repeat, a.budget)
    eq = G.compare(sg.sdf, sc.sdf, sc.cell)
    eq.update(removed_cpu=ref["v"], removed_gpu=got["v"], removed_rel_diff=(got["v"] - ref["v"]) / ref["v"])
    return {"shape": list(sc.shape), "moves": int(len(moves)), "cpu": _stats(wc, tc), "gpu": _stats(wg, tg),
            "gpu_stages": dict(info), "speedup": float(np.median(tc) / np.median(tg)), "equivalence": eq,
            "note": "times include SdfStock.from_box on both sides"}


def case_lscm(a, T: Timer):
    from lithocam import conformal
    from lithocam.gpu import lscm as G
    n = a.lscm_n
    u = np.linspace(0, 300, n)
    X, Y = np.meshgrid(u, u)
    Z = 30 * np.exp(-((X - 150) ** 2 + (Y - 150) ** 2) / (2 * 60 ** 2)) + 5 * np.sin(X / 25)
    V = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    idx = np.arange(n * n).reshape(n, n)
    q = [idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()]
    F = np.r_[np.c_[q[0], q[1], q[3]], np.c_[q[0], q[3], q[2]]]
    st = {}
    wc, tc, (uvc, ic) = T.run(lambda: conformal.lscm_numpy(V, F), a.warmup, a.repeat, a.budget)
    wm, tm, (uvm, im) = T.run(lambda: conformal.lscm_numpy(V, F, tol=G.TOL32), a.warmup, a.repeat, a.budget)
    wg, tg, (uvg, ig) = T.run(lambda: G.lscm(V, F, stats=st), a.warmup, a.repeat, a.budget)
    return {"vertices": int(len(V)), "faces": int(len(F)),
            "cpu_1e-10": dict(_stats(wc, tc), iterations=ic.iterations, residual=ic.residual),
            "cpu_tol32": dict(_stats(wm, tm), iterations=im.iterations, residual=im.residual,
                              uv_vs_ref=G.compare(uvm, uvc)),
            "gpu": dict(_stats(wg, tg), iterations=ig.iterations, residual=ig.residual, converged=ig.converged,
                        stages=st, uv_vs_ref=G.compare(uvg, uvc)),
            "speedup_vs_cpu_same_tol": float(np.median(tm) / np.median(tg)),
            "speedup_vs_cpu_1e-10": float(np.median(tc) / np.median(tg))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--smoke", action="store_true", help="short sizes; 1 warm-up, 3 repeats, 20 s budget per run set")
    ap.add_argument("--out", help="write DIR/<tag>/<case>.json")
    ap.add_argument("--tag", default="gpu")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--budget", type=float, default=60.0, help="seconds of timed repeats per (case, device)")
    ap.add_argument("--pause-at", type=float, default=gpu_guard.PAUSE_AT)
    ap.add_argument("--resume-at", type=float, default=gpu_guard.RESUME_AT)
    ap.add_argument("--abort-at", type=float, default=None, help="stop a case instead of pausing at this C")
    a = ap.parse_args(argv)
    full = not a.smoke
    a.ik_n = 1_000_000 if full else 20_000
    a.ik_eq = 100_000
    a.zmap_half = 300.0 if full else 50.0
    a.zmap_stepover = 1.0 if full else 1.5
    a.sdf_box = [300, 300, 200] if full else [60, 60, 40]
    a.sdf_cell = 1.0
    a.sdf_moves = 20_000 if full else 400
    a.lscm_n = 121 if full else 60
    if a.smoke:
        a.repeat, a.budget = min(a.repeat, 3), min(a.budget, 20.0)
    from lithocam import gpu
    if not gpu.available():
        print("GPU path off: " + gpu.why_not())
        return 2
    guard = gpu_guard.Guard(a.pause_at, a.resume_at)
    T = Timer(guard, a.abort_at)
    results = {}
    for case in [c.strip() for c in a.cases.split(",") if c.strip()]:
        before = gpu_guard.read()
        t0 = time.perf_counter()
        try:
            r = globals()["case_" + case](a, T)
        except RuntimeError as e:
            r = {"aborted": str(e)}
        r["wall_s"] = time.perf_counter() - t0
        r["nvidia_smi_before"], r["nvidia_smi_after"] = before, gpu_guard.read()
        r["max_temp_c"] = guard.max_seen
        r["paused_s"] = guard.paused_s
        r["meta"] = {"git": _git_hash(), "smoke": a.smoke,
                     "LITHOCAM_FORCE_CPU": os.environ.get("LITHOCAM_FORCE_CPU", ""),
                     "LITHOCAM_THREADS": os.environ.get("LITHOCAM_THREADS", "")}
        results[case] = r
        print(json.dumps({case: r}, indent=1, default=float), flush=True)
        if a.out:
            d = Path(a.out) / a.tag
            d.mkdir(parents=True, exist_ok=True)
            (d / (case + ".json")).write_text(json.dumps(r, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
