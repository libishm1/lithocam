# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Build variants of the C++ core and time them on four workloads (speed step 3 benchmark).

    python tools/bench_variants.py --build [--variants release,lto,native,openmp] [--jobs 4]
    python tools/bench_variants.py --run --out DIR [--reps 7] [--warmup 1] [--workloads a,b] [--threads 0]
    python tools/bench_variants.py --worker WORKLOAD --core DIR --reps N --warmup K     (internal: one process)

Run from python/. --build configures bindings/ into build_bench/<variant> (Release in all of them) with
  release  plain Release (the shipped configuration)
  lto      + link-time optimisation (LITHOCAM_LTO, CMake INTERPROCEDURAL_OPTIMIZATION)
  native   + the host's vector units (LITHOCAM_NATIVE: MSVC /arch:AVX2, else -march=native)
  openmp   + OpenMP thread blocks for the batch kernels (LITHOCAM_OPENMP)
and builds them at below-normal priority with --jobs parallel jobs. --run starts one process per (variant, workload)
with LITHOCAM_CORE pointing at the variant, runs `warmup` untimed and `reps` timed repetitions in that process (warm
caches, the module loaded once) and writes DIR/bench_variants.md (a table: median, p95 and worst wall time per
workload and variant, speed-up of the median against release) and DIR/bench_variants.json (every time).

Workloads (fixed inputs; the result fingerprint of each repetition is compared across variants, so a variant that
changes a result is reported):
  zmap_relief      padma relief (stride 4): drop-cutter field on a 0.5 mm grid, ball zig-zag, Z-map at 0.25 mm,
                   target heights and deviation (C++ kernels only)
  ur10e_contour    UR10e, 5-axis contour of 240 frames around a block on a table, spin free (axis_path; IK and
                   collision checks)
  kr120_wrist      KR120, 240 frames whose tool axis tilts to 60 degrees and turns about z, so the wrist runs near
                   its limits (axis_path)
  finish5_table    statue_irb6700 station, turntable driven as E1, one dense statue_finish5 band (top band,
                   collisions on): the 5-axis finishing ladder with the table angle as a node coordinate
The robot workloads spend most of their time in Python and Tesseract, so the core variants should leave them
unchanged; they are in the table to show that, and to catch a variant that breaks them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VARIANTS = {
    "release": [],
    "lto": ["-DLITHOCAM_LTO=ON"],
    "native": ["-DLITHOCAM_NATIVE=ON"],
    "openmp": ["-DLITHOCAM_OPENMP=ON"],
}
WORKLOADS = ["zmap_relief", "ur10e_contour", "kr120_wrist", "finish5_table"]
BELOW_NORMAL = 0x00004000


def _creationflags() -> int:
    return BELOW_NORMAL if os.name == "nt" else 0


# ------------------------------------------------------------------------------------------------- build

def build(variants, jobs: int, python: str) -> None:
    for v in variants:
        d = ROOT / "build_bench" / v
        cfg = ["cmake", "-S", str(ROOT / "bindings"), "-B", str(d), "-DPython_EXECUTABLE=" + python,
               "-DCMAKE_BUILD_TYPE=Release"] + VARIANTS[v]
        print(" ".join(cfg), flush=True)
        subprocess.run(cfg, check=True, creationflags=_creationflags())
        b = ["cmake", "--build", str(d), "--config", "Release", "--parallel", str(jobs)]
        print(" ".join(b), flush=True)
        subprocess.run(b, check=True, creationflags=_creationflags())


def core_dir(v: str) -> Path:
    d = ROOT / "build_bench" / v
    return d / "Release" if (d / "Release").is_dir() else d


# ------------------------------------------------------------------------------------------------- workloads

def _fingerprint(*arrays) -> str:
    import numpy as np
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a, dtype=float)).tobytes())
    return h.hexdigest()[:16]


def _zmap_relief():
    import numpy as np
    from lithocam.studio import cam, core
    lc = core.lc
    tris = cam.load_part(ROOT / "examples" / "data" / "padma_relief.npz", stride=4)
    mesh = cam.trimesh(tris)
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    ball = lc.Cutter()
    ball.kind, ball.radius = lc.CutterKind.Ball, 3.0

    def run():
        xs = np.arange(lo[0], hi[0], 0.5)
        ys = np.arange(lo[1], hi[1], 0.5)
        H = core.drop_grid(ball, mesh, xs, ys)
        prm = cam._params(0.01, float(lo[2]), 3.0)
        A = core.zigzag_arrays(ball, mesh, lo[0], hi[0], lo[1], hi[1], 2.0, prm)
        zm = lc.make_stock(lo[0], hi[0], lo[1], hi[1], 0.25, float(hi[2]) + 2.0)
        if hasattr(core, "cut_passes_arrays"):          # SP2: the (n, 4) arrays go to the core as they are
            core.cut_passes_arrays(zm, ball, A)
        else:                                            # older trees: CL point objects, as before
            passes = []
            for P in A:
                ps = []
                for x, y, z, c in P:
                    p = lc.CLPoint()
                    p.x, p.y, p.z, p.contact = float(x), float(y), float(z), bool(c)
                    ps.append(p)
                passes.append(ps)
            core.cut_passes(zm, ball, passes)
        tz = lc.target_heights(mesh, zm)
        st = lc.deviation(zm, tz, lo[0] + 5, hi[0] - 5, lo[1] + 5, hi[1] - 5)
        return _fingerprint(np.where(np.isfinite(H), H, -1e9), np.asarray(zm.z), [st.min_dev, st.max_dev])
    return run


def _contour(name: str, place, spindle: float, tilt_deg: float, n: int = 240):
    import numpy as np
    from lithocam import robot
    cell = robot.Cell(name)
    cell.add_box_obstacle("blank", (0.3, 0.3, 0.1), (place[0], place[1], place[2] + 0.05))
    cell.add_box_obstacle("table", (0.8, 0.8, 0.04), (place[0], place[1], place[2] - 0.021))
    tips, axes = [], []
    for k in range(n):
        u = k / (n - 1)
        a = 2 * math.pi * u
        tips.append(np.array([110 * math.cos(a), 110 * math.sin(a), 100.0]))
        t = math.radians(tilt_deg * math.sin(math.pi * u))
        axes.append(np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)]))

    def run():
        jp = robot.axis_path(cell, tips, axes, spindle, place, spin_deg=tuple(range(-180, 180, 15)))
        return _fingerprint(np.array(jp.joints).reshape(-1), jp.missing)
    return run


def _finish5_table():
    import numpy as np
    from lithocam.studio import api, program
    from lithocam.studio.planner import make_backend
    s = api.Session.open(ROOT / "examples" / "studio" / "statue_irb6700.lcs.json")
    pb = s.program("Finish")
    steps = pb.list()
    keep = [i for i, x in enumerate(steps) if x["kind"] == "statue_finish5"][-1:]   # the top band only
    for i in reversed(range(len(steps))):
        if steps[i]["kind"] == "statue_finish5" and i not in keep:
            pb.remove(i)
    be = make_backend(s.station, program.CELLS)

    def run():
        ex = program.expand(s.station, s.robot, s._prog("Finish"), s._tool_map(), s.part, None, backend=be)
        return _fingerprint(ex.joints().reshape(-1), [ex.unreachable])
    return run


def make_workload(name: str):
    if name == "zmap_relief":
        return _zmap_relief()
    if name == "ur10e_contour":
        return _contour("ur10e", (0.7, -0.2, 0.0), 0.2, 40.0)
    if name == "kr120_wrist":
        return _contour("kr120", (1.6, -0.3, 0.5), 0.35, 60.0)
    if name == "finish5_table":
        return _finish5_table()
    raise ValueError(name)


def worker(name: str, reps: int, warmup: int) -> dict:
    run = make_workload(name)
    prints = []
    for _ in range(warmup):
        prints.append(run())
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        prints.append(run())
        times.append(time.perf_counter() - t)
    from lithocam.studio.core import lc
    return {"workload": name, "times": times, "fingerprints": sorted(set(prints)), "core": lc.__file__}


# ------------------------------------------------------------------------------------------------- run + table

def _stats(t):
    import numpy as np
    a = np.sort(np.asarray(t, dtype=float))
    return float(np.median(a)), float(np.percentile(a, 95)), float(a[-1])


def run_all(variants, workloads, reps: int, warmup: int, out: Path, threads: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for v in variants:
        core = core_dir(v)
        if not core.is_dir():
            print("skip {}: {} not built (--build first)".format(v, core), flush=True)
            continue
        for w in workloads:
            env = dict(os.environ, LITHOCAM_CORE=str(core), PYTHONPATH=str(ROOT / "python" / "src"))
            if threads:
                env["LITHOCAM_THREADS"] = threads
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", w, "--core", str(core),
                   "--reps", str(reps), "--warmup", str(warmup)]
            t0 = time.perf_counter()
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, creationflags=_creationflags())
            if p.returncode != 0:
                res[(v, w)] = {"error": p.stderr[-2000:]}
                print("{} {}: FAILED\n{}".format(v, w, p.stderr[-2000:]), flush=True)
                continue
            r = json.loads(p.stdout.strip().splitlines()[-1])
            res[(v, w)] = r
            md, p95, worst = _stats(r["times"])
            print("{} {}: median {:.3f} s, p95 {:.3f} s, worst {:.3f} s ({:.0f} s with startup)".format(
                v, w, md, p95, worst, time.perf_counter() - t0), flush=True)
    L = ["# Core build variants", "",
         "Wall time per repetition in seconds ({} timed after {} warm-up, one process per variant and workload). "
         "Speed-up = release median / variant median. LITHOCAM_THREADS={}.".format(reps, warmup, threads or "unset"),
         "", "| workload | variant | median | p95 | worst | speed-up | result |", "|---|---|---|---|---|---|---|"]
    for w in workloads:
        base = res.get(("release", w))
        bmed = _stats(base["times"])[0] if base and "times" in base else None
        bfp = base.get("fingerprints") if base else None
        for v in variants:
            r = res.get((v, w))
            if r is None:
                continue
            if "error" in r:
                L.append("| {} | {} | failed | | | | |".format(w, v))
                continue
            md, p95, worst = _stats(r["times"])
            same = "same as release" if r["fingerprints"] == bfp else "DIFFERS from release"
            if len(r["fingerprints"]) > 1:
                same += "; not repeatable"
            L.append("| {} | {} | {:.3f} | {:.3f} | {:.3f} | {} | {} |".format(
                w, v, md, p95, worst, "{:.2f}x".format(bmed / md) if bmed else "-", same))
    (out / "bench_variants.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "bench_variants.json").write_text(json.dumps({"{}/{}".format(*k): v for k, v in res.items()}, indent=1),
                                             encoding="utf-8")
    print("\n".join(L))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--workloads", default=",".join(WORKLOADS))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--python", default=sys.executable, help="python with nanobind, for --build")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--threads", default="", help="LITHOCAM_THREADS for the workers (unset: all CPUs)")
    ap.add_argument("--out", default="")
    ap.add_argument("--worker", default="")
    ap.add_argument("--core", default="")
    a = ap.parse_args(argv)
    if a.worker:
        os.environ["LITHOCAM_CORE"] = a.core
        sys.path.insert(0, str(ROOT / "python" / "src"))
        print(json.dumps(worker(a.worker, a.reps, a.warmup)))
        return 0
    variants = [v for v in a.variants.split(",") if v]
    if a.build:
        build(variants, a.jobs, a.python)
    if a.run:
        if not a.out:
            ap.error("--run needs --out")
        run_all(variants, [w for w in a.workloads.split(",") if w], a.reps, a.warmup, Path(a.out), a.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
