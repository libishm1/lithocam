# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""O72 follow-up: the guard's tool-body gaps at the referee's last-cut poses (setup 5 #1640, setup 1 #2654 of the
recorded Rough run 7faf38b), the ball cover (old) next to the cylinder read against the nodes' balls (5dbaf6c), the
cylinder read against the nodes' cubes (stock_guard.cylinder_gap) and the referee's Tesseract numbers
(o72_referee.json).

    python tools/o72_cyl.py [--ref D:/code_ws/outputs/2026-12-02/planner_math/o72_referee.json] [--out FILE.json]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

POSES = ((5, 1640), (1, 2654))


def _node_ball_gap(model, tip, axis, r, t0, t1, reach):
    """The cylinder read before the cube read (5dbaf6c): least over the stone nodes of the distance to the cylinder
    less h (each node read as its ball), for comparison."""
    from lithocam.studio import stock_guard as SG
    stone = getattr(model, "stone_all", model.stone)
    tip, a = np.asarray(tip, float), np.asarray(axis, float) / np.linalg.norm(axis)
    A, B = tip + a * t0, tip + a * t1
    i0 = np.maximum(np.floor((np.minimum(A, B) - r - reach - model.origin) / model.cell).astype(int), 0)
    i1 = np.minimum(np.ceil((np.maximum(A, B) + r + reach - model.origin) / model.cell).astype(int) + 1, model.shape)
    best = reach - model.h
    if np.any(i1 <= i0):
        return float(best)
    idx = np.argwhere(stone[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]])
    if not len(idx):
        return float(best)
    d = SG.cylinder_distance(model.origin + (idx + i0) * model.cell, tip, a, r, t0, t1)
    return float(min(best, float(d.min()) - model.h))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", default="D:/code_ws/outputs/2026-12-02/planner_math/o72_referee.json")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    from lithocam.studio import api, planner, program, result as R, statue_ops as SO
    from lithocam.studio import stock_guard as SG
    import o72_referee as REF
    ref = {(r["setup"], r["sample"]): r for r in json.load(open(a.ref))}
    s = api.Session.open(REF.ST)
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
    segs = R.load(REF.REC).expansion.segments
    rows = []
    for setup, i in POSES:
        p = dict(prog.steps[rough_steps[setup - 1]].params)
        gb, ga, why = SO.rough_guards(be, robot, station.work_frame(), np.eye(4), 0.0, station, part, tool, p)
        ss = [sg for sg in segs if sg.label.startswith("Rough R20 setup {} ".format(setup))]
        Q = np.concatenate([np.asarray(sg.q, float)[np.asarray(sg.feed, bool) & np.asarray(sg.ok, bool)]
                            for sg in ss])
        E = np.concatenate([np.asarray(sg.e1, float)[np.asarray(sg.feed, bool) & np.asarray(sg.ok, bool)]
                            for sg in ss])
        tips, axes = ga._part_poses_many(robot.tcp_many(Q[i:i + 1]), E[i:i + 1])
        old = ga.body_gaps(tips, axes, refine=False)[0]
        new = ga.body_gaps(tips, axes)[0]
        pad = ga._pad_of()
        exact, ball, t_ball, t_cube = [], [], 0.0, 0.0
        for k, (nm, cls, r, t0, t1) in enumerate(ga.stack):
            pk = float(pad[ga._body == k].max())
            c0 = time.perf_counter()
            ball.append(_node_ball_gap(ga.model, tips[0], axes[0], r, t0, t1, 250.0) - pk)
            c1 = time.perf_counter()
            exact.append(SG.cylinder_gap(ga.model, tips[0], axes[0], r, t0, t1, 250.0) - pk)
            t_ball += c1 - c0
            t_cube += time.perf_counter() - c1
        m, g, b = ga.gaps_at(tips, axes)
        rr = ref.get((setup, i), {})
        row = {"setup": setup, "sample": i, "margin_new": round(float(m[0]), 2), "refused_new": bool(not m[0] >= 0),
               "margin_old_referee": rr.get("voxel_guard_margin_mm"),
               "read_ms_all_bodies_reach250": {"cylinder_node_ball": round(1e3 * t_ball, 1),
                                               "cylinder_cube": round(1e3 * t_cube, 1)}, "bodies": {}}
        for k, (nm, cls, r, t0, t1) in enumerate(ga.stack):
            key = "{}:{}".format(k, nm)
            row["bodies"][key] = {"need": ga.clearance.get(cls, 0.0), "old_balls": round(float(old[k]), 2),
                                  "new_guard": round(float(new[k]), 2),
                                  "cylinder_node_ball": round(float(ball[k]), 2),
                                  "cylinder_cube": round(float(exact[k]), 2),
                                  "tesseract": rr.get("tesseract_mm", {}).get(key)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rows, fh, indent=1)
    return rows


if __name__ == "__main__":
    main()
