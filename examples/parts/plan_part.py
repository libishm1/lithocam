# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Plan one existing lithocam operation on a modelled part, headless, with collision checks: the proof that a recipe's
output is machinable input.

    python plan_part.py RECIPE PART.stl [--ruled PART.ruled.json] [--out-dir DIR] [--no-collisions]

Runs in the lithocam studio environment (numpy, the _lithocam core, tesseract-robotics for collisions); it does not
need build123d or OCP. The STL and the ruled-face JSON come from check_step.py (--stl, --ruled) in the modelling
environment, so the two environments never meet (docs/PART_MODELLING.md).

PLANS below names, per recipe, the robot, the work frame, the tool library and the step. Feeds and spindle speeds are
EXAMPLE values copied from examples/studio/temple_relief_ur10e.lcs.json, not cutting data. Writes to DIR:
<recipe>.lcs.json (the station; the studio opens it), <recipe>.plan.json (the result) and <recipe>.path.npz (the
planned TCP in the part frame, mm, for render_part.py --path). The last line is `PASS <recipe> <summary>` when the
plan has no error and no unreachable or colliding sample, else `FAIL <recipe> <summary>`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "data" / "temple_relief_tools.csv"      # S1 from the stone library; R12, B8, B6, B3 example sizes
HOME = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]                  # UR10e, as in the shipped example stations
MILL = {"feed": 1500.0, "rpm": 10000.0, "clearance": 10.0}    # example values (B8 in the temple relief station)

# `boundary_grow` (mm): the step's boundary is the part's xy footprint grown by this much. Below the ball radius
# (4 mm for B8), the ball reaches the edges of the top features (chamfers, nosing, band) but never runs down the sawn
# outer faces, which are deeper than the 20 mm flute length (its shank would rub them). The temple relief stations
# use a boundary the same way.
PLANS = {
    "chamfered_block": {"note": "waterline finishing of the 45 degree chamfers inside the footprint, ball D8",
                        "boundary_grow": 3.0, "step": ("waterline", dict(tool="B8", stepdown=1.0, **MILL))},
    "cornice_moulding": {"note": "steep and shallow finishing of the profile, ball D8; passes along the sweep",
                         "boundary_grow": 3.0,
                         "step": ("steep_shallow", dict(tool="B8", threshold_deg=40.0, stepover=2.0, **MILL))},
    "fluted_panel": {"note": "raster finishing along the flutes, ball D8 (flute radius 12)",
                     "boundary_grow": 3.0, "step": ("raster", dict(tool="B8", stepover=2.0, **MILL))},
    "sink_tray": {"note": "z-level roughing of the pocket, groove and drain, flat D12, 1 mm left; stock = the part box",
                  "stock_margin": 0.0,
                  "step": ("rough_plane", dict(tool="R12", stepdown=4.0, stepover=6.0, allowance=1.0, feed=600.0,
                                               rpm=8000.0, clearance=10.0))},
    # surfacing5 (lead 15, tilt 30, stepover 3) was tried on the tread first: 7 unreachable points on the top and a
    # 225 degree wrist turn in a link, so the proof uses the 3-axis split of nosing and top instead
    "bullnose_tread": {"note": "steep and shallow finishing: waterline on the nosing, raster on the top, ball D8",
                       "boundary_grow": 3.0,
                       "step": ("steep_shallow", dict(tool="B8", threshold_deg=40.0, stepover=2.0, **MILL))},
    "voussoir": {"note": "diamond wire along the rulings of the intrados, extrados, joint and arch faces (turntable)",
                 "wire": True, "step": ("wire_ruled", dict(faces="all", max_step_deg=30.0))},
    "hypar_block": {"note": "diamond wire along the rulings of the hyperbolic paraboloid top and the sides (turntable)",
                    "wire": True, "step": ("wire_ruled", dict(faces="all", max_step_deg=30.0))},
}


def part_path(ex, station, step_index: int, robot=None):
    """Cutting moves and links of one step as polylines in the part frame (mm), the TCP of the samples that are
    unreachable or colliding, and for a wire step the wire itself at every cutting sample (its two ends, from the
    segment's guard points in tool0 and the forward kinematics): ([cut], [link], bad (n, 3), [wire (2, 3)])."""
    W = station.work_frame()
    cut, link, bad, wires = [], [], [], []
    for seg in ex.segments:
        if seg.step != step_index or not len(seg.tcp):
            continue
        n = len(seg.tcp)
        e = np.asarray(seg.e1, float) if seg.e1 is not None and len(seg.e1) == n else np.full(n, float(seg.yaw))
        P = np.empty((n, 3))
        f = np.asarray(seg.feed, bool)
        wire = robot is not None and seg.guard is not None and len(seg.guard) >= 3
        for k in range(n):
            c, s = math.cos(e[k]), math.sin(e[k])
            Rz = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
            T = np.linalg.inv(W @ Rz)
            if wire:                                        # guard[1], guard[2]: the wire's ends in tool0 (m)
                F = T @ robot.link_transforms(seg.q[k])[robot.tcp_link]
                ends = (F[:3, :3] @ np.asarray(seg.guard[1:3], float).T).T + F[:3, 3]
                P[k] = ends.mean(axis=0) * 1000.0
                if f[k]:
                    wires.append(ends * 1000.0)
            else:
                P[k] = (T @ np.append(seg.tcp[k], 1.0))[:3] * 1000.0
        bad.extend(P[~np.asarray(seg.ok, bool)])
        k = 0
        while k < n:                                        # split into runs of equal feed flag
            j = k
            while j + 1 < n and f[j + 1] == f[k]:
                j += 1
            run = P[max(k - 1, 0):j + 1]
            if len(run) >= 2:
                (cut if f[k] else link).append(run)
            k = j + 1
    return cut, link, np.asarray(bad, float).reshape(-1, 3), wires


def footprint_boundary(tris, grow: float, n_dir: int = 32) -> str:
    """The convex hull of the part's xy footprint grown by `grow` mm (a polygon round each hull vertex), as a step
    boundary 'x,y; x,y; ...'. It follows a chamfered vertical arris, so the ball stays off that face too."""
    P = np.asarray(tris, float).reshape(-1, 3)[:, :2]
    a = np.linspace(0.0, 2 * math.pi, n_dir, endpoint=False)
    ring = np.column_stack([np.cos(a), np.sin(a)]) * grow
    H = _hull(P)
    H = _hull((H[:, None, :] + ring[None, :, :]).reshape(-1, 2))
    return "; ".join("{:.3f},{:.3f}".format(x, y) for x, y in H)


def _hull(P):
    """Convex hull (Andrew's monotone chain), counter-clockwise, no repeated first point."""
    P = np.unique(np.round(np.asarray(P, float), 6), axis=0)
    if len(P) < 3:
        return P

    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - \
                    (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h
    lower, upper = half(P), half(P[::-1])
    return np.array(lower[:-1] + upper[:-1])


def wire_coverage(messages) -> dict:
    """Per wire face, from the step log: 'k/n' rulings cut, 'none reachable', or 'faces the table'. A wire plan can
    be OK (no error, nothing unreachable) while some faces got no ruling; this makes that visible."""
    import re
    out = {}
    for m in messages:
        g = re.search(r"wire face (\d+): (\d+) of (\d+) rulings", m)
        if g:
            out[int(g.group(1))] = "{}/{}".format(g.group(2), g.group(3))
            continue
        g = re.search(r"wire face (\d+): no reachable ruling", m)
        if g:
            out[int(g.group(1))] = "none reachable"
            continue
        g = re.search(r"wire face (\d+) faces down onto the table", m)
        if g:
            out[int(g.group(1))] = "faces the table"
    return dict(sorted(out.items()))


def session_for(recipe: str, stl: str, ruled: str = ""):
    """(Session, index of the planned step): the station and program of PLANS[recipe], not yet simulated. Every
    step parameter and tool goes through the API's checks here."""
    from lithocam.studio import api
    if recipe not in PLANS:
        raise api.ApiError("no plan for recipe '{}'. Recipes: {}".format(recipe, ", ".join(PLANS)))
    spec = PLANS[recipe]
    kind, params = spec["step"]
    if spec.get("wire"):
        if not ruled:
            raise api.ApiError("recipe '{}' plans a wire step: give --ruled (check_step.py --ruled)".format(recipe))
        s = api.Session("ur10e", material="granite")
        s.load_part(stl)
        s.station.ruled_path = str(Path(ruled).resolve())
        s.set_work_frame([0.5, -0.3, 0.0])                  # as examples/studio/wire_turntable_ur10e.lcs.json
        s.set_turntable(0.8, 0.04)
        p = s.program(recipe)
        p.add("set_tool", tool="S17")
        p.add("movej", joints=HOME, speed=50.0, label="Home")
        p.add("setup", stock_margin=0.0, yaw=0.0, label="Turntable setup")
        idx = p.add(kind, label=spec["note"], **params)
        p.add("movej", joints=HOME, speed=50.0, label="Home")
    else:
        s = api.Session("ur10e", material="granite", tool_library=str(TOOLS))
        s.load_part(stl, stock_margin=spec.get("stock_margin", 5.0))
        lo = s.part[0].reshape(-1, 3).min(0)
        hi = s.part[0].reshape(-1, 3).max(0)
        # the part's x runs along the robot's y (yaw 90), its centre 0.70 m in front of the base, on z = 0
        s.set_work_frame([0.70 + (lo[1] + hi[1]) / 2000.0, -(lo[0] + hi[0]) / 2000.0, 0.0], [0.0, 0.0, 90.0])
        p = s.program(recipe)
        p.add("comment", text="Feeds and spindle speeds are EXAMPLE values, not cutting data")
        p.add("set_tool", tool=params["tool"])
        p.add("movej", joints=HOME, speed=50.0, label="Home")
        p.add("setup", stock_margin=spec.get("stock_margin", 5.0), yaw=0.0, tilt=0.0, label="Setup top")
        if "boundary_grow" in spec:
            params = dict(params, boundary=footprint_boundary(s.part[0], float(spec["boundary_grow"])))
        idx = p.add(kind, label=spec["note"], **params)
        p.add("movej", joints=HOME, speed=50.0, label="Home")
    return s, idx


def plan(recipe: str, stl: str, ruled: str = "", out_dir: str = ".", collisions: bool = True) -> dict:
    s, idx = session_for(recipe, stl, ruled)
    spec = PLANS[recipe]
    kind = spec["step"][0]
    params = dict(s.station.programs[0].steps[idx].params)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    r = s.simulate(recipe, collisions=collisions)
    dt = time.perf_counter() - t0
    station_file = s.save(out / (recipe + ".lcs.json"))
    cut, link, bad, wires = part_path(r.expansion, s.station, idx, s.robot)
    arrays = {"cut_{:05d}".format(i): a for i, a in enumerate(cut)}
    arrays.update({"link_{:05d}".format(i): a for i, a in enumerate(link)})
    arrays.update({"wire_{:05d}".format(i): a for i, a in enumerate(wires)})
    arrays["bad"] = bad
    np.savez_compressed(out / (recipe + ".path.npz"), **arrays)
    res = {
        "recipe": recipe, "step": kind, "params": params, "note": spec["note"], "robot": s.station.robot,
        "collisions": collisions, "collision_path": r.collision, "ok": r.ok, "summary": r.summary(),
        "samples": r.samples, "unreachable_or_colliding": r.unreachable, "max_joint_step_deg": r.max_joint_step_deg,
        "errors": r.errors, "warnings": [i.message for i in r.issues if getattr(i, "severity", "") == "warning"],
        "messages": r.messages, "cut_polylines": len(cut), "cut_points": int(sum(len(c) for c in cut)),
        "plan_seconds": round(dt, 1), "station": station_file,
        "wire_faces": wire_coverage(r.messages) if kind == "wire_ruled" else None,
        "bad_samples_part_frame": {"count": int(len(bad)),
                                   "min_mm": bad.min(0).round(1).tolist() if len(bad) else None,
                                   "max_mm": bad.max(0).round(1).tolist() if len(bad) else None},
    }
    (out / (recipe + ".plan.json")).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recipe", choices=sorted(PLANS))
    ap.add_argument("stl")
    ap.add_argument("--ruled", default="")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--no-collisions", action="store_true")
    a = ap.parse_args(argv)
    try:
        r = plan(a.recipe, a.stl, a.ruled, a.out_dir, not a.no_collisions)
    except Exception as e:                                   # noqa: BLE001  (a refused plan is a FAIL line)
        print("FAIL {} {}: {}".format(a.recipe, type(e).__name__, e))
        return 1
    for m in r["errors"]:
        print("error:", m)
    print("step {} ({}), collisions {} [{}], {:.1f} s".format(r["step"], r["note"], r["collisions"],
                                                             r["collision_path"] or "-", r["plan_seconds"]))
    summary = r["summary"]
    if r["wire_faces"] is not None:
        summary += "; wire faces " + ", ".join("{}: {}".format(k, v) for k, v in r["wire_faces"].items())
    print("{} {} {}".format("PASS" if r["ok"] else "FAIL", a.recipe, summary))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
