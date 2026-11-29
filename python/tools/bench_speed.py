# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Planning speed benchmark of the studio: open a station, Generate (expand) with collisions off and on, Post.

    python tools/bench_speed.py --out DIR [--cases a,b] [--profile] [--tag baseline]
    python tools/bench_speed.py --out DIR --report baseline.md --tag baseline
    python tools/bench_speed.py --out DIR --compare baseline,after --report after.md

Run from python/ (src on the path). Every case writes DIR/<tag>/<case>.json (times, samples, unreachable counts,
the cProfile top 20 with --profile) and DIR/<tag>/<case>_{off,on}.npz (joints, ok and feed flags per sample) and
the posted program text, so a later run can be compared sample by sample (--compare).

Work counters (printed per case and mode, stored under "counters" in the JSON, listed in the report): the C++
kernels (drop-cutter queries and candidate triangles; Z-map moves, cells, closed-form cells, g(t) evaluations,
golden-section iterations), the ladder (studio.planner.COUNTS: rungs, candidate poses, batched and per-pose IK,
nodes, solves, collision queries) and the Tesseract cell (lithocam.robot.COUNTS: IK calls by solver, collision
and swept queries, wrap candidates, spins tried). `--counters-only` prints them for one Generate per case.

Cases (seeds are fixed in the planner: solve_start seed 7, the ladder is deterministic):
  relief_kr120   examples/studio/temple_relief_kr120.lcs.json on the coarse relief: every 8th row and column of the
                 height field and the stepovers widened as in tests/test_heightfield.py (the full plan takes ~38 min)
  disc_saw_kr120 examples/studio/disc_saw_kr120.lcs.json as shipped
  disc_comb_ur10e examples/studio/disc_comb_ur10e.lcs.json as shipped
  relief_ur10e   examples/studio/temple_relief_ur10e.lcs.json on the coarse relief (UR10e milling)
  relief_irb6700 the KR120 relief station moved onto the ABB IRB 6700 (work frame 1.6, -0.3, 0.3 m), coarse relief
"""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import pstats
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import numpy as np  # noqa: E402

ROOT = HERE.parents[1]
STUDIO = ROOT / "examples" / "studio"
WIDE = {"rough_plane": 40.0, "steep_shallow": 20.0, "surfacing5": 20.0}
CASES = ["relief_kr120", "disc_saw_kr120", "disc_comb_ur10e", "relief_ur10e", "relief_irb6700"]


def _open(case: str):
    """(session, program name, note) for a case."""
    from lithocam.studio import api, program
    if case == "relief_irb6700":
        st = program.Station.load(STUDIO / "temple_relief_kr120.lcs.json")
        st.robot = "irb6700"
        st.work_xyz = [1.6, -0.3, 0.3]
        home = [float(np.degrees(v)) for v in program.HOME["irb6700"]]
        for s in st.programs[0].steps:
            if s.kind == "movej":
                s.params["joints"] = list(home)
        s = api.Session(station=st)
    else:
        name = {"relief_kr120": "temple_relief_kr120", "disc_saw_kr120": "disc_saw_kr120",
                "disc_comb_ur10e": "disc_comb_ur10e", "relief_ur10e": "temple_relief_ur10e"}[case]
        s = api.Session.open(STUDIO / (name + ".lcs.json"))
    note = "as shipped"
    if case.startswith("relief"):
        s.load_part(s.station.part_path, keep_stock=True, stride=8)
        p = s.program(s.station.programs[0].name)
        for i, x in enumerate(p.list()):
            if x["kind"] in WIDE:
                p.set(i, stepover=WIDE[x["kind"]])
        note = "coarse relief: stride 8, stepovers " + ", ".join("{} {:g} mm".format(k, v) for k, v in WIDE.items())
    return s, s.station.programs[0].name, note


def _top(prof: cProfile.Profile, n: int = 20) -> str:
    buf = io.StringIO()
    pstats.Stats(prof, stream=buf).sort_stats("cumulative").print_stats(n)
    lines = buf.getvalue().splitlines()
    k = next((i for i, ln in enumerate(lines) if ln.strip().startswith("ncalls")), 0)
    return "\n".join(ln.replace(str(ROOT), "").rstrip() for ln in lines[k:k + n + 1])


def _tottime(prof: cProfile.Profile, n: int = 20) -> str:
    buf = io.StringIO()
    pstats.Stats(prof, stream=buf).sort_stats("tottime").print_stats(n)
    lines = buf.getvalue().splitlines()
    k = next((i for i, ln in enumerate(lines) if ln.strip().startswith("ncalls")), 0)
    return "\n".join(ln.replace(str(ROOT), "").rstrip() for ln in lines[k:k + n + 1])


def _save_expansion(path: Path, ex):
    np.savez_compressed(path, q=ex.joints(),
                        ok=np.concatenate([s.ok for s in ex.segments]) if ex.segments else np.zeros(0, bool),
                        feed=np.concatenate([s.feed for s in ex.segments]) if ex.segments else np.zeros(0, bool),
                        seg=np.concatenate([np.full(len(s.q), k) for k, s in enumerate(ex.segments)])
                        if ex.segments else np.zeros(0, int),
                        labels=np.array([s.label for s in ex.segments]))


GEN_T = [0.0]


def reset_counters():
    """Zero every work counter (C++ kernels, ladder, Tesseract cell)."""
    from lithocam.studio import planner
    from lithocam.studio.core import lc
    planner.COUNTS.clear()
    for f in ("reset_drop_counters", "reset_zmap_counters"):
        if hasattr(lc, f):
            getattr(lc, f)()
    try:
        from lithocam import robot
        robot.COUNTS.clear()
    except ImportError:                          # no tesseract-robotics
        pass
    from lithocam import collfield
    collfield.COUNTS.clear()
    if hasattr(lc, "reset_field_counters"):
        lc.reset_field_counters()


def read_counters() -> dict:
    """{group: {counter: value}} since the last reset_counters()."""
    from lithocam.studio import planner
    from lithocam.studio.core import lc
    out = {"ladder": dict(planner.COUNTS)}
    if hasattr(lc, "drop_counters"):
        out["dropcutter"] = dict(lc.drop_counters())
    if hasattr(lc, "zmap_counters"):
        out["zmap"] = dict(lc.zmap_counters())
    try:
        from lithocam import robot
        out["cell"] = dict(robot.COUNTS)
    except ImportError:
        pass
    # distance-field prefilter (lithocam.collfield): proven = part pair skipped, fallback = full Tesseract check
    from lithocam import collfield
    fc = dict(collfield.COUNTS)
    if hasattr(lc, "field_counters"):
        fc.update({"cxx_" + k: v for k, v in dict(lc.field_counters()).items()})
    out["field"] = fc
    return out


def format_counters(c: dict) -> str:
    lines = []
    for g in ("dropcutter", "zmap", "ladder", "cell", "field"):
        if c.get(g):
            lines.append("  {:<10} ".format(g) + ", ".join("{} {}".format(k, v) for k, v in sorted(c[g].items())))
    ld = c.get("ladder", {})
    if ld.get("rungs"):
        lines.append("  per rung: {:.1f} candidate poses (spins x tracks), {:.1f} nodes".format(
            ld.get("candidate_poses", 0) / ld["rungs"], ld.get("nodes", 0) / ld["rungs"]))
    return "\n".join(lines)


def _time_generators():
    """Wrap the CAM path generators so their time is counted apart from the motion planning."""
    from lithocam.studio import cam, program
    for k, f in list(cam.GENERATORS.items()):
        if getattr(f, "_bench", False):
            continue

        def g(*a, _f=f, **kw):
            t = time.perf_counter()
            try:
                return _f(*a, **kw)
            finally:
                GEN_T[0] += time.perf_counter() - t
        g._bench = True
        cam.GENERATORS[k] = g
    f = program._polish_groups
    if not getattr(f, "_bench", False):
        def pg(*a, _f=f, **kw):
            t = time.perf_counter()
            try:
                return _f(*a, **kw)
            finally:
                GEN_T[0] += time.perf_counter() - t
        pg._bench = True
        program._polish_groups = pg


def run_case(case: str, out: Path, profile: bool) -> dict:
    from lithocam import post
    from lithocam.studio import program
    from lithocam.studio.planner import deferred_backend as make_backend   # the studio's path (SP3c): the cell is
    _time_generators()                                                     # built inside Generate
    res = {"case": case, "mode": os.environ.get("LITHOCAM_IK", "") or "closed form"}
    t = time.perf_counter()
    s, prog, note = _open(case)
    res["open_s"] = time.perf_counter() - t
    res["note"] = note
    res["robot"] = s.station.robot
    pr = s._prog(prog)
    tools = s._tool_map()

    def gen(collisions: bool):
        t0 = time.perf_counter()
        be = make_backend(s.station, program.CELLS) if collisions else None
        t1 = time.perf_counter()
        GEN_T[0] = 0.0
        reset_counters()
        ex = program.expand(s.station, s.robot, pr, tools, s.part, None, backend=be)
        t2 = time.perf_counter()
        ex._bench_be = be
        return ex, t1 - t0, t2 - t1

    for mode, coll in (("off", False), ("on", True)):
        ex, tb, tg = gen(coll)
        res[mode] = {"backend_s": tb, "generate_s": tg, "cam_s": GEN_T[0], "plan_s": tg - GEN_T[0],
                     # a deferred cell is built inside Generate (its seconds are in generate_s)
                     "cell_in_generate_s": getattr(getattr(ex, "_bench_be", None), "build_s", None),
                     "samples": int(len(ex.joints())),
                     "unreachable": int(ex.unreachable), "errors": list(ex.errors),
                     "records": len(ex.records), "counters": read_counters()}
        print(format_counters(res[mode]["counters"]), flush=True)
        _save_expansion(out / "{}_{}.npz".format(case, mode), ex)
        # Post: the program text and the joint read-back (Session.post simulates again first; timed apart here)
        dialect = program.ROBOTS[s.station.robot][2]
        t0 = time.perf_counter()
        # one file (max_lines=0): the push gate splits KRL and RAPID at an example 1,400 lines and post.write then
        # refuses; a bench times one text and reads it back
        text = post.write(ex.records, dialect, allow_unknown_payload=True,   # a bench, not a cell program (D10)
                          **dict(program.post_options(s.station.robot, dialect),
                                 **({"max_lines": 0} if dialect in ("krl", "rapid") else {})))
        t1 = time.perf_counter()
        back = post.joint_targets(text, dialect)
        t2 = time.perf_counter()
        res[mode]["post_write_s"] = t1 - t0
        res[mode]["post_readback_s"] = t2 - t1
        res[mode]["post_targets"] = len(back)
        (out / "{}_{}.{}".format(case, mode, {"urscript": "script", "krl": "src", "rapid": "mod"}.get(dialect, "txt"))
         ).write_text(text, encoding="utf-8")
        print("{} collisions {}: {:.1f} s, {} samples, {} unreachable".format(case, mode, tg, res[mode]["samples"],
                                                                         res[mode]["unreachable"]), flush=True)
    if profile:
        for mode, coll in (("off", False), ("on", True)):
            prof = cProfile.Profile()
            prof.enable()
            gen(coll)
            prof.disable()
            res[mode]["profile_cumulative"] = _top(prof)
            res[mode]["profile_tottime"] = _tottime(prof)
    (out / (case + ".json")).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def counters_case(case: str) -> dict:
    """One Generate of a case with collisions when available; prints the time and the work counters."""
    from lithocam.studio import program
    from lithocam.studio.planner import make_backend
    s, prog, note = _open(case)
    be = make_backend(s.station, program.CELLS)
    reset_counters()
    t = time.perf_counter()
    ex = program.expand(s.station, s.robot, s._prog(prog), s._tool_map(), s.part, None, backend=be)
    dt = time.perf_counter() - t
    c = read_counters()
    print("{} ({}; collisions {}): Generate {:.1f} s, {} samples, {} unreachable".format(
        case, note, "on" if be is not None else "off", dt, len(ex.joints()), ex.unreachable))
    print(format_counters(c), flush=True)
    return c


def _fmt(v, nd=1):
    return "-" if v is None else ("{:.%df}" % nd).format(v)


def report(out: Path, tag: str, path: Path):
    rows = [json.loads((out / tag / (c + ".json")).read_text(encoding="utf-8")) for c in CASES
            if (out / tag / (c + ".json")).exists()]
    L = ["# Planning speed: {}".format(tag), "",
         "Machine: {} logical CPUs, {}; Python {}; numpy {}.".format(os.cpu_count(), sys.platform,
                                                                   sys.version.split()[0], np.__version__),
         "Times in seconds, wall clock, one run each, no profiler. Generate = program.expand; collisions on adds the "
         "Tesseract cell build (backend). Post = post.write plus the joint read-back of the posted text.", "",
         "| case | robot | open | gen off | samples off | unreach off | gen on | backend | samples on | "
         "unreach on | post write (on) | read-back (on) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["case"], r["robot"], _fmt(r["open_s"]), _fmt(r["off"]["generate_s"]), r["off"]["samples"],
            r["off"]["unreachable"], _fmt(r["on"]["generate_s"]), _fmt(r["on"]["backend_s"]), r["on"]["samples"],
            r["on"]["unreachable"], _fmt(r["on"]["post_write_s"], 2), _fmt(r["on"]["post_readback_s"], 2)))
    L.append("")
    for r in rows:
        L.append("- {}: {}".format(r["case"], r["note"]))
        for m in ("off", "on"):
            if r[m].get("counters"):
                L.append("  - collisions {} counters:".format(m))
                L += ["    " + ln.strip() for ln in format_counters(r[m]["counters"]).splitlines()]
        for m in ("off", "on"):
            if r[m]["errors"]:
                L.append("  - collisions {} errors: {}".format(m, "; ".join(r[m]["errors"])))
    for r in rows:
        for m in ("off", "on"):
            if "profile_cumulative" in r[m]:
                L += ["", "## {} collisions {}: cProfile top 20 (cumulative)".format(r["case"], m), "", "```",
                      r[m]["profile_cumulative"], "```", "", "Top 20 by own time:", "", "```",
                      r[m]["profile_tottime"], "```"]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def _align(qa, qb, robot_name, tol=1e-5):
    """Cutting samples before and after matched in order by their tool0 position (within tol m): a sample only
    one side has (a plunge sample) is skipped. Returns (matched, largest joint difference deg, matched > 0.01 deg,
    unmatched before, unmatched after)."""
    from lithocam.studio import program
    r = program.load_robot(robot_name)
    pa, pb = r.tcp_many(qa)[:, :3, 3], r.tcp_many(qb)[:, :3, 3]
    i = j = n = big = ua = ub = 0
    dmax = 0.0
    while i < len(pa) and j < len(pb):
        if np.linalg.norm(pa[i] - pb[j]) < tol:
            d = float(np.degrees(np.abs(qa[i] - qb[j]).max()))
            dmax, n, big = max(dmax, d), n + 1, big + (d > 0.01)
            i, j = i + 1, j + 1
        else:                                   # skip the fewest samples on one side that brings them level again
            da = np.nonzero(np.linalg.norm(pa[i:i + 200] - pb[j], axis=1) < tol)[0]
            db = np.nonzero(np.linalg.norm(pb[j:j + 200] - pa[i], axis=1) < tol)[0]
            if len(da) and (not len(db) or da[0] <= db[0]):
                i, ua = i + int(da[0]), ua + int(da[0])
            elif len(db):
                j, ub = j + int(db[0]), ub + int(db[0])
            else:
                i, j, ua, ub = i + 1, j + 1, ua + 1, ub + 1
    return n, dmax, big, ua + len(pa) - i, ub + len(pb) - j


def compare(out: Path, a: str, b: str, path: Path):
    """Before/after table and the joint-path differences per case."""
    L = ["# Planning speed: {} against {}".format(b, a), "",
         "Times in seconds, wall clock, one run each. Speed-up = before / after. Generate = program.expand; plan = "
         "Generate minus the time in the CAM path generators (the same code before and after).", "",
         "| case | gen off before | gen off after | speed-up | gen on before | gen on after | speed-up | samples "
         "off b/a | samples on b/a | unreach off b/a | unreach on b/a |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    P = ["", "Motion planning only (Generate minus CAM generation):", "",
         "| case | plan off before | plan off after | speed-up | plan on before | plan on after | speed-up | CAM s "
         "(off b/a) |", "|---|---|---|---|---|---|---|---|"]
    diffs = []
    for c in CASES:
        pa, pb = out / a / (c + ".json"), out / b / (c + ".json")
        if not (pa.exists() and pb.exists()):
            continue
        ra, rb = json.loads(pa.read_text(encoding="utf-8")), json.loads(pb.read_text(encoding="utf-8"))
        L.append("| {} | {} | {} | {:.1f}x | {} | {} | {:.1f}x | {}/{} | {}/{} | {}/{} | {}/{} |".format(
            c, _fmt(ra["off"]["generate_s"]), _fmt(rb["off"]["generate_s"]),
            ra["off"]["generate_s"] / max(rb["off"]["generate_s"], 1e-9),
            _fmt(ra["on"]["generate_s"]), _fmt(rb["on"]["generate_s"]),
            ra["on"]["generate_s"] / max(rb["on"]["generate_s"], 1e-9),
            ra["off"]["samples"], rb["off"]["samples"], ra["on"]["samples"], rb["on"]["samples"],
            ra["off"]["unreachable"], rb["off"]["unreachable"], ra["on"]["unreachable"], rb["on"]["unreachable"]))
        if "plan_s" in ra["off"] and "plan_s" in rb["off"]:
            P.append("| {} | {} | {} | {:.1f}x | {} | {} | {:.1f}x | {}/{} |".format(
                c, _fmt(ra["off"]["plan_s"]), _fmt(rb["off"]["plan_s"]),
                ra["off"]["plan_s"] / max(rb["off"]["plan_s"], 1e-9), _fmt(ra["on"]["plan_s"]),
                _fmt(rb["on"]["plan_s"]), ra["on"]["plan_s"] / max(rb["on"]["plan_s"], 1e-9),
                _fmt(ra["off"]["cam_s"]), _fmt(rb["off"]["cam_s"])))
        from lithocam import post
        from lithocam.studio import program
        dialect = program.ROBOTS[ra["robot"]][2]
        ext = {"urscript": "script", "krl": "src", "rapid": "mod"}[dialect]
        for m in ("off", "on"):
            za, zb = np.load(out / a / "{}_{}.npz".format(c, m)), np.load(out / b / "{}_{}.npz".format(c, m))
            fa, fb = out / a / "{}_{}.{}".format(c, m, ext), out / b / "{}_{}.{}".format(c, m, ext)
            sa, sb = fa.read_text(encoding="utf-8"), fb.read_text(encoding="utf-8")
            ja, jb = np.asarray(post.joint_targets(sa, dialect)), np.asarray(post.joint_targets(sb, dialect))
            txt = "identical" if sa == sb else "differs"
            if ja.shape == jb.shape and len(ja):
                txt += ", same {} joint targets, largest difference {:.3g} deg".format(
                    len(ja), float(np.degrees(np.abs(ja - jb).max())))
            else:
                txt += ", joint targets {} -> {}".format(len(ja), len(jb))
            line = "- {} collisions {}: ".format(c, m)
            if za["q"].shape == zb["q"].shape:
                d = np.abs(za["q"] - zb["q"]).max(axis=1) if len(za["q"]) else np.zeros(0)
                line += ("same sample count {}; largest joint difference {:.3g} deg; samples differing > 0.01 deg: "
                         "{}; ok flags differ at {}".format(len(d), float(np.degrees(d.max())) if len(d) else 0.0,
                                                          int((d > np.radians(0.01)).sum()),
                                                          int((za["ok"] != zb["ok"]).sum())))
            else:
                line += "samples {} -> {}".format(len(za["q"]), len(zb["q"]))
            fa_, fb_ = za["feed"].astype(bool), zb["feed"].astype(bool)
            qa_, qb_ = za["q"][fa_], zb["q"][fb_]
            if qa_.shape == qb_.shape and len(qa_):
                d = np.abs(qa_ - qb_).max(axis=1)
                line += "; cutting samples {} in both, largest joint difference {:.3g} deg, > 0.01 deg at {}".format(
                    len(d), float(np.degrees(d.max())), int((d > np.radians(0.01)).sum()))
            else:
                n, dmax, nbig, ua, ub = _align(qa_, qb_, ra["robot"])
                line += ("; cutting samples {} -> {} (plunges are links: sampled by joint step too); matched by "
                         "tool0 position {}: largest joint difference {:.3g} deg, > 0.01 deg at {}; unmatched {} "
                         "before, {} after".format(len(qa_), len(qb_), n, dmax, nbig, ua, ub))
            line += "; posted program {}".format(txt)
            diffs.append(line)
    if len(P) > 5:
        L += P
    L += ["", "## Joint paths and posted programs", ""] + diffs
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--counters-only", action="store_true",
                    help="one Generate per case (collisions on when tesseract-robotics imports), print the counters")
    ap.add_argument("--report", default="")
    ap.add_argument("--compare", default="", help="tagA,tagB")
    ap.add_argument("--mode", default="new", choices=("new", "old"),
                    help="old: LITHOCAM_IK=dls and LITHOCAM_LINKS=mm, the solver and link sampling before the "
                         "closed-form IK (damped least squares, seed restarts, Tesseract/KDL branches, 5 mm links)")
    a = ap.parse_args(argv)
    if a.mode == "old":
        os.environ["LITHOCAM_IK"] = "dls"
        os.environ["LITHOCAM_LINKS"] = "mm"
    out = Path(a.out)
    if a.compare:
        ta, tb = a.compare.split(",")
        compare(out, ta, tb, Path(a.report))
        return 0
    if a.report:
        report(out, a.tag, Path(a.report))
        return 0
    if a.counters_only:
        for c in [x for x in a.cases.split(",") if x]:
            counters_case(c)
        return 0
    d = out / a.tag
    d.mkdir(parents=True, exist_ok=True)
    for c in [x for x in a.cases.split(",") if x]:
        run_case(c, d, a.profile)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
