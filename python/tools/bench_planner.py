# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Planner benchmark of a statue station: what takes the time, per operation and per stage.

    python tools/bench_planner.py micro STATION.lcs.json OUT.json [--program Finish] [--steps 2,3,4,5] [--repeats 7]
    python tools/bench_planner.py full  STATION.lcs.json OUT_DIR [--programs Finish,Detail] [--no-stages]
                                        [--period 30] [--link JSON]
    python tools/bench_planner.py table OUT_DIR [--micro OUT.json]

Run from python/ (src on the path), with the core as for the studio (LITHOCAM_CORE).

micro: named cases, each with a warm-up, N repeats, the median and the spread, written to one JSON. The inputs are
taken from the station itself, so two runs on the same station compare case by case: the sub-program (--program,
--steps: 1-based step numbers) is expanded serially (LITHOCAM_WORKERS is set to 1 for this), and the first link
each tier accepts (1, 2, 3) is planned
again `repeats` times in place, with the cell exactly as the expansion holds it. At the first tier 3 link the other
cases run on that link's verified samples: forward kinematics, inverse kinematics (one solver call), the cell's
discrete and continuous collision checks, the cutter guard on a pose and on a swept segment (the numpy query and
the compiled one, when built), the distance-field proofs (discrete, swept), the link checker's continuous edge
check, and the guard check the expansion runs after planning (per 1,000 samples). The cell build is timed first.
A case that cannot run on a station (no cutter guard, no field) is listed as skipped with the reason. The first
call of a case is reported apart from the repeats: pose caches make repeats of the same poses cheaper.

full: the programs planned as the studio plans them (workers per LITHOCAM_WORKERS), in a child process. With
stages (the default) the child and its workers load tools/stage_poll (timers on a short list of functions: counts
and accumulated seconds per phase and mechanism, no per-call records) and this process merges their files into
OUT_DIR/status.json every --period seconds while the run goes: elapsed time, the program being planned, seconds
per phase and per mechanism so far, the system CPU load. At the end: OUT_DIR/bench.json (one row per program:
seconds, samples, unreachable, refused links, the ranked mechanism table) and OUT_DIR/bench.md.
--no-stages plans without the timers (the headline times of a benchmark come from such a run, or from a run whose
timer overhead was measured and is small).

table: the ranked tables of a finished run again (and the micro table of --micro), as text.

Every JSON states the commit, the core path, the compiled guard query, thread and worker settings, the logical CPU
count and the system CPU load during the measurement."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

HERE = Path(__file__).resolve().parent
STAGE_DIR = HERE / "stage_poll"


# ------------------------------------------------------------------------------------------------- plain helpers
def bench(name: str, fn: Callable[[], object], repeats: int = 7, warmup: int = 1, unit: str = "call",
          per: float = 1.0, note: str = "") -> dict:
    """Time fn(): `warmup` calls first (the first one is reported as first_s), then `repeats` timed calls. Returns
    the case row: median, min, max and interquartile range of the repeats, each divided by `per` (the number of
    units one call does), in seconds per unit."""
    first = None
    for k in range(max(int(warmup), 0)):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        first = dt if k == 0 else first
    ts = []
    for _ in range(max(int(repeats), 1)):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return stats_row(name, ts, first, unit, per, note)


def stats_row(name: str, ts: List[float], first: Optional[float] = None, unit: str = "call", per: float = 1.0,
              note: str = "") -> dict:
    """The row of a case from its timed repeats `ts` (seconds per call of `per` units)."""
    per = float(per) if per else 1.0
    v = sorted(float(t) / per for t in ts)
    n = len(v)
    q1, q3 = (v[0], v[-1]) if n < 4 else (statistics.quantiles(v, n=4)[0], statistics.quantiles(v, n=4)[2])
    return {"case": name, "unit": unit, "units_per_call": per, "repeats": n,
            "median_s": statistics.median(v), "min_s": v[0], "max_s": v[-1], "iqr_s": q3 - q1,
            "first_s": None if first is None else float(first) / per, "note": note}


def skipped(name: str, why: str) -> dict:
    return {"case": name, "skipped": str(why)}


def sys_times():
    """(idle, kernel, user) system times in 100 ns, or None off Windows."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes
    i, k, u = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u))
    f = lambda t: (t.dwHighDateTime << 32) | t.dwLowDateTime            # noqa: E731
    return f(i), f(k), f(u)


def load_between(a, b) -> Optional[float]:
    """System CPU load (percent of all logical CPUs) between two sys_times() readings."""
    if a is None or b is None:
        return None
    idle, tot = b[0] - a[0], (b[1] - a[1]) + (b[2] - a[2])
    return round(100.0 * (1.0 - idle / tot), 1) if tot > 0 else None


def environment() -> dict:
    """Commit, core path, the compiled guard query, thread and worker settings, CPU count."""
    out = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "python": sys.version.split()[0],
           "cpu_logical": os.cpu_count(),
           "env": {k: os.environ.get(k) for k in ("LITHOCAM_WORKERS", "LITHOCAM_THREADS", "LITHOCAM_GUARD_THREADS",
                                                 "LITHOCAM_FORCE_CPU", "LITHOCAM_GUARD_NATIVE", "LITHOCAM_CORE",
                                                 "LITHOCAM_MESHQUERY_CORE", "LITHOCAM_WORKER_THREADS",
                                                 "LITHOCAM_GPU_CLEAR", "LITHOCAM_GPU_CLEAR_SPOT",
                                                 "LITHOCAM_GPU_CLEAR_PROCS", "LITHOCAM_GPU_SELF",
                                                 "LITHOCAM_GPU_CONTACT", "LITHOCAM_GPU_SERVICE", "LITHOCAM_GPU_CHUNK",
                                                 "LITHOCAM_GPU_SWEPT", "LITHOCAM_GPU_STOCK", "LITHOCAM_PLAN_CACHE",
                                                 "LITHOCAM_DECISIONS")}}
    try:
        r = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        # a copy of the sources outside a repository (a frozen copy for a long run) names its commit itself
        out["commit"] = os.environ.get("LITHOCAM_BENCH_COMMIT") or r.stdout.strip() or None
        d = subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, timeout=20)
        out["dirty"] = bool(d.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        out["commit"] = None
    try:
        import numpy
        out["numpy"] = numpy.__version__
        from lithocam.studio.core import lc
        out["core"] = str(Path(lc.__file__).resolve())
        from lithocam.studio import statue_ops
        m = statue_ops.meshquery_module()
        out["guard_query"] = "numpy" if m is None else str(getattr(m, "__file__", "compiled"))
    except Exception as e:  # noqa: BLE001 - the environment note never stops a benchmark
        out["core_error"] = repr(e)
    return out


# ------------------------------------------------------------------------------------------------- stage files
def merge_stage_files(folder) -> dict:
    """The stage_<pid>.json files of a run (tools/stage_poll) summed: {"acc": {(label, phase, mechanism): [calls,
    inclusive s, exclusive s]}, "processes": n, "counters": {...}, "phase_now": {pid: phase}}."""
    acc: Dict[tuple, list] = {}
    counters: Dict[str, Dict[str, float]] = {}
    dlog: list = []                 # lithocam.decisions LOG of every process (bandit audit), process id first
    now, n = {}, 0
    for f in sorted(Path(folder).glob("stage_*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue                                    # a file being replaced: the next poll reads it
        n += 1
        now[str(d.get("pid"))] = (d.get("phase_now") or ["?"])[-1]
        for lb, ph, nm, c, i, e in d.get("acc", []):
            a = acc.setdefault((lb, ph, nm), [0, 0.0, 0.0])
            a[0] += c
            a[1] += i
            a[2] += e
        for grp in ("collfield", "robot", "guard_query", "gpu_clear", "decisions"):
            for k, v in (d.get(grp) or {}).items():
                if isinstance(v, (int, float)):
                    counters.setdefault(grp, {})[k] = counters.setdefault(grp, {}).get(k, 0) + v
        dlog += [[d.get("pid")] + list(e) for e in d.get("decision_log") or []]
    return {"acc": acc, "processes": n, "counters": counters, "phase_now": now, "decision_log": dlog}


def ranked(acc: Dict[tuple, list], label: Optional[str] = None) -> dict:
    """Ranked tables of merged stage timers for one label (None = all): by mechanism (calls, exclusive seconds,
    share of the wrapped total, seconds per call) and by phase (exclusive seconds of everything booked there)."""
    mech: Dict[str, list] = {}
    phase: Dict[str, float] = {}
    for (lb, ph, nm), (c, i, e) in acc.items():
        if label is not None and lb != label:
            continue
        m = mech.setdefault(nm, [0, 0.0])
        m[0] += c
        m[1] += e
        phase[ph] = phase.get(ph, 0.0) + e
    tot = sum(v[1] for v in mech.values())
    rows = [{"mechanism": k, "calls": int(v[0]), "seconds": round(v[1], 2),
             "share": round(v[1] / tot, 4) if tot > 0 else 0.0,
             "s_per_call": (v[1] / v[0]) if v[0] else None} for k, v in mech.items()]
    rows.sort(key=lambda r: -r["seconds"])
    prow = [{"phase": k, "seconds": round(v, 2), "share": round(v / tot, 4) if tot > 0 else 0.0}
            for k, v in phase.items()]
    prow.sort(key=lambda r: -r["seconds"])
    return {"total_wrapped_s": round(tot, 2), "mechanisms": rows, "phases": prow}


def table_text(rk: dict, title: str = "") -> str:
    """A ranked() result as a text table (markdown)."""
    out = []
    if title:
        out.append("### " + title)
    out += ["", "| mechanism | calls | seconds | share | s per call |", "|---|---|---|---|---|"]
    for r in rk["mechanisms"]:
        out.append("| {} | {} | {:.1f} | {:.1%} | {} |".format(
            r["mechanism"], r["calls"], r["seconds"], r["share"],
            "-" if r["s_per_call"] is None else "{:.3g}".format(r["s_per_call"])))
    out += ["", "| phase | seconds | share |", "|---|---|---|"]
    for r in rk["phases"]:
        out.append("| {} | {:.1f} | {:.1%} |".format(r["phase"], r["seconds"], r["share"]))
    out.append("")
    out.append("Wrapped total {:.1f} s (process seconds summed over the parent and the workers).".format(
        rk["total_wrapped_s"]))
    return "\n".join(out)


def micro_text(cases: List[dict]) -> str:
    """The micro-benchmark rows as a text table; a case named '<x> [numpy]' and '<x> [native]' also gets its ratio."""
    out = ["| case | unit | median | min | max | first call | repeats |", "|---|---|---|---|---|---|---|"]

    def f(v):
        return "-" if v is None else ("{:.3g} s".format(v) if v >= 1 else "{:.3g} ms".format(v * 1e3))
    by = {c["case"]: c for c in cases}
    for c in cases:
        if "skipped" in c:
            out.append("| {} | skipped: {} | | | | | |".format(c["case"], c["skipped"]))
            continue
        out.append("| {} | {} | {} | {} | {} | {} | {} |".format(c["case"], c["unit"], f(c["median_s"]),
                                                               f(c["min_s"]), f(c["max_s"]), f(c["first_s"]),
                                                               c["repeats"]))
    pairs = []
    for name, c in by.items():
        if name.endswith(" [numpy]") and "skipped" not in c:
            o = by.get(name[:-8] + " [native]")
            if o is not None and "skipped" not in o and o["median_s"] > 0:
                pairs.append("| {} | {} | {} | {:.1f}x |".format(name[:-8], f(c["median_s"]), f(o["median_s"]),
                                                              c["median_s"] / o["median_s"]))
    if pairs:
        out += ["", "| case | numpy query | compiled query | ratio |", "|---|---|---|---|"] + pairs
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------- micro
class _Enough(Exception):
    """Every wanted link was seen: the expansion is stopped."""


def run_micro(station_path, out_json, prog="Finish", steps="2,3,4,5", repeats=7, max_poses=400) -> dict:
    import numpy as np
    from lithocam import linkplan as LP
    from lithocam.studio import api, planner, program, statue_ops as SO

    os.environ["LITHOCAM_WORKERS"] = "1"       # serial: the links are planned in this process, where the cases run
    t_all = time.perf_counter()
    load0 = sys_times()
    s = api.Session.open(str(station_path))
    tools = s._tool_map()
    src = s._prog(prog)
    idx = [int(v) - 1 for v in str(steps).split(",")]
    sub = program.Program(prog + "_bench", [copy.deepcopy(src.steps[i]) for i in idx])
    cases: List[dict] = []
    links: Dict[int, dict] = {}
    R = max(int(repeats), 1)

    cases.append(bench("cell build (planner.make_backend)", lambda: planner.make_backend(s.station, program.CELLS),
                       repeats=min(R, 3), warmup=1))
    be = planner.make_backend(s.station, program.CELLS)
    robot = s.robot
    orig = LP.plan_link
    native_ok = SO.meshquery_module() is not None

    def both(name, fn, unit, per, note=""):
        """A guard case with the numpy query and, when built, the compiled one."""
        keep = SO.GUARD_NATIVE
        try:
            SO.GUARD_NATIVE = False
            cases.append(bench(name + " [numpy]", fn, R, 1, unit, per, note))
            if native_ok:
                SO.GUARD_NATIVE = True
                cases.append(bench(name + " [native]", fn, R, 1, unit, per, note))
            else:
                cases.append(skipped(name + " [native]", "_lithocam_meshquery is not built"))
        finally:
            SO.GUARD_NATIVE = keep

    def on_samples(backend, scene, opt, res):
        """The per-operation cases on the verified samples of a link, with the cell as the expansion holds it."""
        Q = np.asarray(res.samples, float)[:max_poses]
        E = (np.asarray(res.samples_e, float) if res.samples_e is not None else
             np.full(len(res.samples), float(scene.e_goal)))[:len(Q)]
        n = len(Q)
        guard = backend if isinstance(backend, SO.CutterGuard) else None
        inner = backend.inner if guard is not None else backend
        note = "{} verified samples of the first tier 3 link".format(n)
        cases.append(bench("forward kinematics (Robot.tcp_many)", lambda: robot.tcp_many(Q), R, 1, "pose", n, note))
        T = robot.tcp_many(Q)
        k_ik = list(range(0, n, max(n // 40, 1)))
        cases.append(bench("inverse kinematics (Robot.solve_pose, one call)",
                           lambda: [robot.solve_pose(T[k], Q[max(k - 1, 0)]) for k in k_ik], R, 1, "call",
                           len(k_ik), note))
        if inner is not None and getattr(inner, "checks_collision", False):
            cases.append(bench("cell discrete collision check (planner.collides)",
                               lambda: [planner.collides(inner, Q[k], float(E[k])) for k in range(n)], R, 1,
                               "pose", n, note + "; repeats hit the pose cache, see first call"))
            if hasattr(inner, "in_collision_swept") and n > 1:
                m = min(n - 1, 40)
                cases.append(bench("cell continuous collision check (in_collision_swept, full cast)",
                                   lambda: [inner.in_collision_swept(Q[k], Q[k + 1], float(E[k]), float(E[k + 1]))
                                            for k in range(m)], min(R, 3), 1, "segment", m, note))
            chk = LP._Checker(robot, backend, scene, opt)
            if n > 1:
                cases.append(bench("link checker continuous edge (swept_free: arm cast, field proof, guard)",
                                   lambda: [chk.swept_free(Q[k], Q[k + 1], float(E[k]), float(E[k + 1]))
                                            for k in range(n - 1)], R, 1, "segment", n - 1, note))
            chk.restore()
        else:
            cases.append(skipped("cell discrete collision check (planner.collides)", "no collision backend"))
        # the distance-field proofs
        try:
            cell = getattr(inner, "cell", None)
            pf = cell._field(0.0) if cell is not None and hasattr(cell, "_field") else None
            if pf is None:
                raise RuntimeError("the cell has no part field")
            names = cell.joint_names + list(cell.ext_joints)
            ext = lambda e: [float(e)] * len(cell.ext_joints)        # noqa: E731
            if cell._mgr is None:
                cell.in_collision(Q[0], 0.0, ext(E[0]))

            def states():
                out = []
                for k in range(min(n, 60)):
                    cell._solver.setState(names, np.concatenate([Q[k], ext(E[k])]))
                    out.append(cell._solver.getState())
                return out
            St = states()
            if getattr(pf, "tree", None) is not None:        # the frames of joint rows in one compiled call
                Ex = np.repeat(E[:, None], len(cell.ext_joints), axis=1) if cell.ext_joints else None
                cases.append(bench("distance-field proof, discrete (PartFieldPrefilter.proofs_q)",
                                   lambda: pf.proofs_q(Q, Ex), R, 1, "pose", n, note))
            else:
                cases.append(bench("distance-field proof, discrete (PartFieldPrefilter.proven_many)",
                                   lambda: pf.proven_many(St), R, 1, "pose", len(St), note))
            if len(St) > 1:
                cases.append(bench("distance-field proof, swept (PartFieldPrefilter.proven_swept)",
                                   lambda: [pf.proven_swept(St[k], St[k + 1]) for k in range(len(St) - 1)], R, 1,
                                   "segment", len(St) - 1, note))
        except Exception as e:  # noqa: BLE001 - a station without the field: listed, not fatal
            cases.append(skipped("distance-field proof", repr(e)[:200]))
        if guard is None:
            for nm in ("cutter guard, discrete pose", "cutter guard, swept segment",
                       "guard check after planning"):
                cases.append(skipped(nm, "the step has no cutter guard (not a statue step)"))
            return
        both("cutter guard, discrete pose (CutterGuard.hits)", lambda: guard.hits(Q, E), "pose", n, note)
        if n > 1:
            m = min(n - 1, 60)
            both("cutter guard, swept segment (CutterGuard.extra_swept)",
                 lambda: [guard.extra_swept(Q[k], Q[k + 1], float(E[k]), float(E[k + 1])) for k in range(m)],
                 "segment", m, note)
            both("guard check after planning (CutterGuard.joint_moves_hit), per 1,000 samples",
                 lambda: guard.joint_moves_hit(Q[:-1], Q[1:], E[:-1], E[1:]), "1,000 samples", (n - 1) / 1000.0,
                 note)

    def hooked(robot_, backend, q_start, goal, station, setup=None, options=None, part=None):
        t0 = time.perf_counter()
        res = orig(robot_, backend, q_start, goal, station, setup, options, part)
        first = time.perf_counter() - t0
        tier = int(res.tier) if res.ok else 0
        if tier in (1, 2, 3) and tier not in links:
            tot, acc_t = [], []
            for _ in range(R):
                t0 = time.perf_counter()
                r2 = orig(robot_, backend, q_start, goal, station, setup, options, part)
                tot.append(time.perf_counter() - t0)
                acc_t.append(next((a["seconds"] for a in r2.attempts if a.get("tier") == tier), float("nan")))
            import hashlib
            h = hashlib.sha1(np.asarray(q_start, float).tobytes() + np.asarray(goal, float).tobytes()).hexdigest()
            note = "link {} of the sub-program, inputs sha1 {}, {} verified samples".format(
                sum(v["count"] for v in seen.values()), h[:12], len(res.samples))
            cases.append(stats_row("one tier {} link (plan_link, all tiers tried)".format(tier), tot, first,
                                   "link", 1.0, note))
            cases.append(stats_row("one tier {} link (the accepted tier alone)".format(tier), acc_t,
                                   next((a["seconds"] for a in res.attempts if a.get("tier") == tier), None),
                                   "link", 1.0, note))
            links[tier] = {"inputs_sha1": h, "samples": int(len(res.samples))}
            if tier == 3:
                scene = station if isinstance(station, LP.LinkScene) else LP.scene_from_station(station, setup, part)
                on_samples(backend, scene, options or LP.LinkOptions(), res)
        seen.setdefault(tier, {"count": 0})["count"] += 1
        if all(t in links for t in (1, 2, 3)):
            raise _Enough()
        return res

    seen: Dict[int, dict] = {}
    LP.plan_link = hooked
    stopped = "the sub-program ended"
    t_exp = time.perf_counter()
    try:
        program.expand(s.station, robot, sub, tools, s.part, backend=be)
    except _Enough:
        stopped = "one link of each tier was measured"
    finally:
        LP.plan_link = orig
    for t in (1, 2, 3):
        if t not in links:
            cases.append(skipped("one tier {} link".format(t), "no link of the sub-program was accepted by tier "
                                 "{} ({} links seen)".format(t, sum(v["count"] for v in seen.values()))))
    out = {"kind": "micro", "station": str(station_path), "program": prog, "steps": steps, "repeats": R,
           "environment": environment(), "links_seen_by_tier": {str(k): v["count"] for k, v in seen.items()},
           "links_measured": {str(k): v for k, v in links.items()}, "stopped": stopped,
           "expand_s": round(time.perf_counter() - t_exp, 1), "wall_s": round(time.perf_counter() - t_all, 1),
           "cpu_load_percent": load_between(load0, sys_times()), "cases": cases}
    Path(out_json).write_text(json.dumps(out, indent=1, default=str))
    return out


# ------------------------------------------------------------------------------------------------- full
def _plan_child(station_path, programs, out_dir, link):
    """The planning itself (the child process of `full`): one row per program, the label file per program."""
    from lithocam.studio import api, planner, program, result, statue_ops
    out_dir = Path(out_dir)
    sp = Path(station_path)
    s = api.Session.open(str(sp))
    if link:
        s.station.link_planning = dict(s.station.link_planning or {}, **link)
    tools = s._tool_map()
    stage = os.environ.get("LITHOCAM_STAGE_DIR")

    def label(text):
        if stage:
            Path(stage, "label.txt").write_text(text)
        (out_dir / "now.json").write_text(json.dumps({"program": text, "since": time.time()}))
    label("setup")
    t0 = time.perf_counter()
    be = planner.make_backend(s.station, program.CELLS)
    rows = {"backend_s": round(time.perf_counter() - t0, 1), "link_planning": s.station.link_planning, "programs": []}
    # the roughing program first, when it is not asked for: the finishing steps check the stone present against the
    # roughing as planned (studio.stock_guard.ROUGH_STATE), and without that record they are refused
    rough = [pr.name for pr in s.station.programs if pr.name not in programs and
             any(st.kind == "statue_rough" for st in pr.steps)]
    for prog in rough:
        label(prog + " (roughing record)")
        t0 = time.perf_counter()
        ex = program.expand(s.station, s.robot, s._prog(prog), tools, s.part, backend=be)
        rec = getattr(ex, "rough_record", None) or {}
        rows.setdefault("roughing_records", []).append(dict(rec, seconds=round(time.perf_counter() - t0, 1)))
        print("{} (roughing record): {:.0f} s, {} unreachable, {} errors, {} left out".format(
            prog, time.perf_counter() - t0, rec.get("unreachable"), rec.get("errors"), rec.get("left_out")), flush=True)
    for prog in programs:
        label(prog)
        statue_ops.REPORTS.clear()
        t0 = time.perf_counter()
        ex = program.expand(s.station, s.robot, s._prog(prog), tools, s.part, backend=be)
        dt = time.perf_counter() - t0
        rf = result.save(out_dir / Path(result.default_path(sp, prog)).name, s.station, s._prog(prog), ex)
        errs = list(ex.errors)
        st = ex.stats or {}
        row = {"program": prog, "seconds": round(dt, 1), "samples": int(sum(len(g.q) for g in ex.segments)),
               "unreachable_or_colliding": int(ex.unreachable), "errors": len(errs),
               "refused_links": sum("link refused" in e for e in errs), "refused_by_step": {},
               "error_texts": [e[:400] for e in errs], "records": len(ex.records),
               "stats": {k: v for k, v in st.items() if not isinstance(v, (list, dict)) or k in ("tier3",)},
               "parallel": None if getattr(ex, "parallel_info", None) is None else
               {k: v for k, v in ex.parallel_info.items() if k != "trace"},
               "issues": [m[:300] for m in ex.messages if "GOUGE" in m],
               "reports": {k: {kk: vv for kk, vv in v.items() if isinstance(vv, (int, float, str, dict)) and (
                   kk.startswith(("gouge", "left_", "plan_left", "posted", "lead_out", "reach_", "link_ends",
                                  "leftover", "checks_on", "posture_")) or kk in ("moves", "passes", "plan_s", "solve_s"))}
                           for k, v in statue_ops.REPORTS.items() if isinstance(v, dict) and k.startswith("statue")},
               "result_file": Path(rf).name}
        for e in errs:
            if "link refused" in e:
                k = e.split(":")[0]
                row["refused_by_step"][k] = row["refused_by_step"].get(k, 0) + 1
        rows["programs"].append(row)
        (out_dir / "rows.json").write_text(json.dumps(rows, indent=1, default=str))
        print("{}: {:.0f} s, {} samples, {} unreachable, {} errors, {} refused links".format(
            prog, dt, row["samples"], row["unreachable_or_colliding"], row["errors"], row["refused_links"]),
            flush=True)
    label("done")


def run_settings(env: dict) -> dict:
    """The run settings this run used, frozen with the run, and the advice it was given (tools/run_advisor.py; a
    file named by LITHOCAM_RUN_ADVICE): the advice is recorded, never applied here, and the keys where the run
    differs from it are listed."""
    out = {"applied": {k: v for k, v in env.items() if k != "LITHOCAM_CORE"}}
    p = os.environ.get("LITHOCAM_RUN_ADVICE")
    if p:
        try:
            adv = json.loads(Path(p).read_text())
            out["advice"] = {k: adv.get(k) for k in ("key", "suggest", "env", "made", "machine", "rule")}
            out["differs_from_advice"] = sorted(k for k, v in (adv.get("env") or {}).items()
                                                if str(env.get(k) or "") != str(v))
        except (OSError, ValueError) as e:
            out["advice_error"] = str(e)
    return out


def run_full(station_path, out_dir, programs, stages=True, period=30.0, link=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage = out_dir / "stages"
    env = dict(os.environ)
    if stages:
        stage.mkdir(exist_ok=True)
        for f in stage.glob("stage_*.json"):
            f.unlink()
        env["LITHOCAM_STAGE_DIR"] = str(stage)
        env["LITHOCAM_STAGE_PERIOD"] = str(max(float(period), 5.0))
        env["PYTHONPATH"] = str(STAGE_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    else:
        env.pop("LITHOCAM_STAGE_DIR", None)
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "_plan", str(station_path), ",".join(programs),
           str(out_dir)] + (["--link", json.dumps(link)] if link else [])
    t0 = time.time()
    a0 = last = sys_times()
    loads = []
    with open(out_dir / "plan.log", "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        while True:
            try:
                p.wait(timeout=max(float(period), 5.0))
            except subprocess.TimeoutExpired:
                pass
            cur = sys_times()
            ld = load_between(last, cur)
            last = cur
            if ld is not None:
                loads.append(ld)
            write_status(out_dir, stage if stages else None, t0, loads, p.poll())
            if p.poll() is not None:
                break
    rows = {}
    try:
        rows = json.loads((out_dir / "rows.json").read_text())
    except (OSError, ValueError):
        pass
    res = {"kind": "full", "station": str(station_path), "programs": programs, "stages": bool(stages),
           "returncode": p.returncode, "wall_s": round(time.time() - t0, 1), "environment": environment(),
           "cpu_load_percent_mean": load_between(a0, sys_times()),
           "cpu_load_percent_max": max(loads) if loads else None, "rows": rows}
    res["run_settings"] = run_settings(res["environment"]["env"])
    try:                                       # all devices, the chosen one and why, driver, toolkit (child process)
        from lithocam.gpu import devices as GD
        p = GD.probe(timeout=120.0)
        res["gpu"] = dict(p.get("info") or {}, status=p.get("status"), report=p.get("report"))
    except Exception as e:  # noqa: BLE001 - the benchmark never fails for the report
        res["gpu"] = {"error": str(e)}
    if stages:
        m = merge_stage_files(stage)
        res["stage_processes"] = m["processes"]
        res["counters"] = m["counters"]
        res["decision_log"] = m["decision_log"]
        res["ranked"] = {lb: ranked(m["acc"], lb) for lb in sorted({k[0] for k in m["acc"]})}
    (out_dir / "bench.json").write_text(json.dumps(res, indent=1, default=str))
    (out_dir / "bench.md").write_text(report_text(res))
    return res


def write_status(out_dir, stage, t0, loads, rc) -> dict:
    """OUT_DIR/status.json: the run so far (replaced atomically, so a reader never sees half a file)."""
    st = {"elapsed_s": round(time.time() - t0, 1), "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
          "running": rc is None, "returncode": rc, "cpu_load_percent_last": loads[-1] if loads else None,
          "cpu_load_percent_mean": round(sum(loads) / len(loads), 1) if loads else None}
    try:
        st["now"] = json.loads((Path(out_dir) / "now.json").read_text())
    except (OSError, ValueError):
        st["now"] = None
    try:
        rows = json.loads((Path(out_dir) / "rows.json").read_text())
        st["programs_done"] = [{k: r.get(k) for k in ("program", "seconds", "refused_links",
                                                      "unreachable_or_colliding", "errors")}
                               for r in rows.get("programs", [])]
    except (OSError, ValueError):
        st["programs_done"] = []
    if stage is not None:
        m = merge_stage_files(stage)
        st["stage_processes"] = m["processes"]
        st["phase_now"] = m["phase_now"]
        st["ranked"] = {lb: ranked(m["acc"], lb) for lb in sorted({k[0] for k in m["acc"]})}
        st["counters"] = m["counters"]
    tmp = Path(out_dir) / "status.json.tmp"
    tmp.write_text(json.dumps(st, indent=1, default=str))
    os.replace(tmp, Path(out_dir) / "status.json")
    return st


def report_text(res: dict, micro: Optional[dict] = None) -> str:
    env = res.get("environment", {})
    out = ["# Planner benchmark", "",
           "Station {}. Commit {}{}. Core {}. Guard query {}. Workers {}, threads {}. {} logical CPUs. System CPU "
           "load mean {} %, max {} %. Stage timers {}.".format(
               res.get("station"), env.get("commit"), " (working tree changed)" if env.get("dirty") else "",
               env.get("core"), env.get("guard_query"), (env.get("env") or {}).get("LITHOCAM_WORKERS"),
               (env.get("env") or {}).get("LITHOCAM_THREADS"), env.get("cpu_logical"),
               res.get("cpu_load_percent_mean"), res.get("cpu_load_percent_max"),
               "on" if res.get("stages") else "off"), "",
           ]
    g = res.get("gpu")
    if g:
        out += ["## GPU", "", "```text", str(g.get("report") or g.get("error") or g.get("status")).rstrip(), "```", ""]
    out += ["| program | planning s | samples | unreachable | refused links | errors |", "|---|---|---|---|---|---|"]
    for r in (res.get("rows") or {}).get("programs", []):
        out.append("| {} | {} | {} | {} | {} | {} |".format(r["program"], r["seconds"], r["samples"],
                                                         r["unreachable_or_colliding"], r["refused_links"],
                                                         r["errors"]))
    cf = (res.get("counters") or {}).get("collfield") or {}
    if cf:                                   # safe-ball certificates (lithocam.collfield, docs/COLLISION.md section 7)
        from lithocam import collfield
        share = collfield.cert_share(cf)
        refused = {k.split(".", 1)[1]: int(v) for k, v in sorted(cf.items()) if k.startswith("cert_refused.")}
        out += ["", "Certificates: {} poses skipped, {} checked in certified sequences, {} issued; share skipped {}; "
                "refused (poses, reason): {}.".format(int(cf.get("certified_skips", 0)), int(cf.get("cert_checked", 0)),
                                                       int(cf.get("certificates", 0)),
                                                       "n/a" if share is None else "{:.1%}".format(share),
                                                       refused or "none")]
    for lb, rk in (res.get("ranked") or {}).items():
        out += ["", table_text(rk, "Stage timers: {}".format(lb or "(no label)"))]
    if micro is not None:
        out += ["", "### Micro-benchmarks", "", micro_text(micro.get("cases", []))]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("micro")
    m.add_argument("station")
    m.add_argument("out")
    m.add_argument("--program", default="Finish")
    m.add_argument("--steps", default="2,3,4,5")
    m.add_argument("--repeats", type=int, default=7)
    f = sub.add_parser("full")
    f.add_argument("station")
    f.add_argument("out_dir")
    f.add_argument("--programs", default="Finish,Detail")
    f.add_argument("--no-stages", action="store_true")
    f.add_argument("--period", type=float, default=30.0)
    f.add_argument("--link", default="")
    c = sub.add_parser("_plan")
    c.add_argument("station")
    c.add_argument("programs")
    c.add_argument("out_dir")
    c.add_argument("--link", default="")
    t = sub.add_parser("table")
    t.add_argument("out_dir")
    t.add_argument("--micro", default="")
    a = ap.parse_args(argv)
    if a.cmd == "micro":
        r = run_micro(a.station, a.out, a.program, a.steps, a.repeats)
        print(micro_text(r["cases"]))
        return 0
    if a.cmd == "full":
        r = run_full(a.station, a.out_dir, [x for x in a.programs.split(",") if x], not a.no_stages, a.period,
                     json.loads(a.link) if a.link else None)
        print(report_text(r))
        return int(r["returncode"] or 0)
    if a.cmd == "_plan":
        _plan_child(a.station, [x for x in a.programs.split(",") if x], a.out_dir,
                    json.loads(a.link) if a.link else None)
        return 0
    res = json.loads((Path(a.out_dir) / "bench.json").read_text())
    micro = json.loads(Path(a.micro).read_text()) if a.micro else None
    print(report_text(res, micro))
    return 0


if __name__ == "__main__":
    if str(HERE.parent / "src") not in sys.path and not any(Path(p).name == "src" for p in sys.path if p):
        sys.path.insert(0, str(HERE.parent / "src"))
    sys.exit(main())
