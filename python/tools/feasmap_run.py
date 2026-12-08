# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Feasibility map (lithocam.feasmap) of one roughing setup of the recorded statue Rough run (7faf38b), offline.

Path: the posted cut samples of the setup (feed and reached), evenly thinned to --samples (the last one kept). Spin:
--spins steps over 360 deg about the tool axis, relative to the posted pose (posted spin = 0). Postures: the 8 closed-
form IK branches. Tests, in order: IK, joint limits, cable allowance (the station's cable_allowance through
studio.cell_limits.cable_settings), singularities (EXAMPLE thresholds below, stated on the PNG), the cell (the
planner backend's Tesseract check with the station's body clearances, table angle of the sample), the stone left
after the setup (OUR VOXEL GUARD, RoughStoneGuard after the setup: rigid tool bodies and robot links with the
clearances in use, the O71 rule; the cutting part is not checked, it is in the stone at a cut).

    python tools/feasmap_run.py --setup 5 --out D:/code_ws/outputs/2026-12-02/planner_math/feasmap_setup05
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from lithocam import feasmap as FM

RUN = "D:/robot_ws/oss/lithocam_wt/planner10_runs/"
ST = RUN + "close_pack_plane20_7faf38b/round_06.lcs.json"
REC = RUN + "rough_pack_plane20_7faf38b/round_06.Rough.lcr.npz"
# EXAMPLE singularity thresholds (no defaults in lithocam.feasmap): |sin q5| < sin 5 deg; elbow within 5 deg of
# straight; wrist centre within 0.10 m of axis 1
EPS_EXAMPLE = {"wrist": math.sin(math.radians(5.0)), "elbow": math.sin(math.radians(5.0)), "shoulder": 0.10}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--setup", type=int, default=5)
    ap.add_argument("--samples", type=int, default=240)
    ap.add_argument("--spins", type=int, default=36)
    ap.add_argument("--out", required=True, help="output path without extension (.npz, .png, .json are written)")
    a = ap.parse_args(argv)
    from lithocam.studio import analytic_ik, api, cell_limits, planner, program, result as R, statue_ops as SO
    t0 = time.perf_counter()
    s = api.Session.open(ST)
    station, robot, part = s.station, s.robot, s.part
    tools = s._tool_map()
    prog = next(p for p in station.programs if p.name == "Rough")
    rough_steps = [i for i, st in enumerate(prog.steps) if st.kind == "statue_rough"]
    be = planner.make_backend(station, program.CELLS)
    from lithocam import cellscene             # table, floor, fixtures and clearances, as the planner's cell has
    serr, swarn = cellscene.prepare(be, station)
    print("cell: cellscene.prepare: {} errors, {} warnings".format(len(serr), len(swarn)), *(serr + swarn), sep="\n  ",
          flush=True)
    cellscene.refuse(serr)                     # fail closed: no verdict from a cell with set-up errors
    be.set_tool_mode("spindle")
    tool = tools["R20"]
    robot.tcp_offset = station.tool_tcp(tool)
    be.set_cutter(tool, 0.0, [], False)
    n = a.setup - 1
    gb, ga, why = SO.rough_guards(be, robot, station.work_frame(), np.eye(4), 0.0, station, part, tool,
                                  dict(prog.steps[rough_steps[n]].params))
    segs = R.load(REC).expansion.segments
    ss = [sg for sg in segs if sg.label.startswith("Rough R20 setup {} ".format(a.setup))]
    Q = np.concatenate([np.asarray(sg.q, float)[np.asarray(sg.feed, bool) & np.asarray(sg.ok, bool)] for sg in ss])
    E = np.concatenate([np.asarray(sg.e1, float)[np.asarray(sg.feed, bool) & np.asarray(sg.ok, bool)] for sg in ss])
    sel = np.unique(np.round(np.linspace(0, len(Q) - 1, min(a.samples, len(Q)))).astype(int))
    Qs, Es = Q[sel], E[sel]
    print("setup {}: {} posted cut samples, {} mapped; guard: {}; {:.0f} s".format(
        a.setup, len(Q), len(sel), why, time.perf_counter() - t0), flush=True)
    ik = analytic_ik.for_robot(robot)
    T = robot.tcp_many(Qs)
    phis = np.radians(np.arange(a.spins) * 360.0 / a.spins)

    def solve(Tt):
        return ik.solve(analytic_ik.tool0_targets(robot, Tt))
    cab = cell_limits.cable_settings(getattr(station, "cable_allowance", None), has_table=bool(station.turntable))
    M = len(phis)

    def cell_hit(Qr, i):
        rows = np.asarray(i) // M                 # flat index over (N, M) -> path sample
        return np.array([bool(be.in_collision(q, float(Es[r]))) for q, r in zip(Qr, rows)])

    def stone_hit(Qr, i):
        rows = np.asarray(i) // M
        tips, axes = ga._part_poses_many(robot.tcp_many(Qr), Es[rows])
        bad = ~(ga.gaps_at(tips, axes)[0] >= 0)
        rest = np.nonzero(~bad)[0]
        if len(rest):
            bad[rest] = ~(ga.arm_gaps(Qr[rest], Es[rows][rest])[0] >= 0)
        return bad
    # the map works on (N*M) flat poses: wrap the checks to see the flat row index
    code, Qa = FM.feasibility_map(T, phis, solve, ik.lower, ik.upper, EPS_EXAMPLE,
                                  lambda Qr: FM.singular_measures(ik, Qr), cable=lambda Qr: FM.cable_ok(Qr, cab),
                                  cell_hit=None, stone_hit=None)
    # cell and stone tests with the flat (sample, spin) index: run them here on the cells still clear
    N = len(sel)
    for fn, c in ((cell_hit, FM.CELL), (stone_hit, FM.STONE)):
        idx = np.nonzero(code == FM.CLEAR)
        if not len(idx[0]):
            continue
        t1 = time.perf_counter()
        hit = fn(Qa[idx], idx[0] * M + idx[1])
        code[tuple(x[hit] for x in idx)] = c
        print("{}: {} of {} checked hit, {:.0f} s".format(FM.NAMES[c], int(hit.sum()), len(hit),
                                                         time.perf_counter() - t1), flush=True)
    # the posted posture: the branch at phi = 0 that gives the posted joints
    d = np.abs(Qa[:, 0] - Qs[:, None, :]).max(axis=-1)
    d = np.where(np.isfinite(d), d, np.inf)
    kp = np.argmin(d, axis=1)
    kpost = int(np.bincount(kp).argmax())
    best = FM.best_code(code)
    posted = code[np.arange(N), 0, kp]
    tail = slice(int(0.9 * N), N)
    summary = {
        "setup": a.setup, "posted_cut_samples": int(len(Q)), "mapped": int(N), "spins": int(M),
        "eps_example": EPS_EXAMPLE, "cable": cell_limits.cable_text(cab), "stone_test": "voxel guard (O71 rule)",
        "posted_branch_counts": np.bincount(kp, minlength=8).tolist(), "posted_branch_match_rad": float(d[
            np.arange(N), kp].max()),
        "posted_cells": {FM.NAMES[c]: int((posted == c).sum()) for c in np.unique(posted)},
        "best_cells": {FM.NAMES[c]: int((best == c).sum()) for c in np.unique(best)},
        "last_10pct": {"samples": int(N - int(0.9 * N)),
                       "posted_clear": int((posted[tail] == FM.CLEAR).sum()),
                       "any_spin_any_posture_clear": int((best[tail] == FM.CLEAR).any(axis=1).sum()),
                       "posted_posture_some_spin_clear": int((code[tail, :, kpost] == FM.CLEAR).any(axis=1).sum())},
        "last_sample": {"posted": FM.NAMES[int(posted[-1])],
                        "clear_spins_deg_by_posture": {str(k): [round(math.degrees(p), 1) for p in
                                                                phis[code[-1, :, k] == FM.CLEAR]] for k in range(8)
                                                       if (code[-1, :, k] == FM.CLEAR).any()}},
        "seconds": round(time.perf_counter() - t0, 1)}
    out = Path(a.out)
    np.savez_compressed(str(out) + ".npz", code=code, Q=Qa, phis=phis, samples=sel, q_posted=Qs, e_posted=Es,
                        posted_branch=kp, names=np.array(FM.NAMES))
    title = ("setup {}  posted cuts {} (map {} samples x {} spins x 8 postures)  eps EXAMPLE wrist {:.3f} elbow "
             "{:.3f} shoulder {:.2f} m  stone: voxel guard  posted posture {}").format(
        a.setup, len(Q), N, M, EPS_EXAMPLE["wrist"], EPS_EXAMPLE["elbow"], EPS_EXAMPLE["shoulder"], kpost)
    FM.plot(code, phis, str(out) + ".png", title, posted_phi=0.0, s_label="posted cut sample (thinned)",
            panels=sorted(set([kpost]) | set(int(k) for k in range(8) if (code[:, :, k] == FM.CLEAR).any())))
    with open(str(out) + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
