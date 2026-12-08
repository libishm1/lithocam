# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Gantry diamond-wire examples on hypar_block and twisted_column (simulation only).

    python examples/wiresaw_hypar_column_gantry.py OUTDIR [--part all|hypar_block|twisted_column]

Machine: examples/wiresaw_machines/example_gantry_xyuvc.json (PLACEHOLDER 5-axis gantry, layout xyuvc: X trolley,
Y/V wire wheel heights on columns 4000 mm apart, U wire yaw on column 1 limited to +-8 deg, wire tilt limited to
+-20 deg, C indexed turntable). Every job value below (stock, riser, stop block, feed, tolerances) is an EXAMPLE
value for simulation; none comes from a real stone process.

What each part shows on this machine:
  1. hypar_block: the doubly-ruled hyperbolic paraboloid saddle face (face 2, 9 rulings + leads = 11 rows, max wire
     tilt 19.99 deg <= 20 deg, yaw 0 deg) on an EXAMPLE 560 mm stillage riser plans with 0 refusals, posts G-code
     (hypar_block_gantry_1.nc), and passes kinematic-chain read-back (lithocam.wiresaw_gantry.write_checked). The
     vertical side faces (faces 1, 3, 4, 5) are reported with their wire_tilt_limit refusals on this horizontal-wire
     gantry.
  2. twisted_column: the top trim cut (face 5, z = 900 mm, table C = 150 deg) plans with 0 refusals, posts G-code
     (twisted_column_top_gantry_1.nc), and passes read-back. The 30 deg twisted side faces (faces 0..3) exceed the
     EXAMPLE machine's 8 deg wire-yaw limit upright and its 20 deg wire-tilt limit lying along the rail; those typed
     refusals are recorded with their exact numbers instead of loosening the machine limits.
  3. twisted_column on example_gantry_xyuvc_wide.json (an EXAMPLE machine, not a product: wire tilt +-35 deg, columns
     2500 mm apart; every value EXAMPLE): the column lies along the rail on an EXAMPLE cradle, turned about its own
     axis so each twisted side face (0..3) faces up in its own setup (an operator re-clamps between setups), and the
     top face (5) is cut upright as on the 20 deg machine. Every face cut is planned, posted and read back. Face 4 is
     the bottom the column stands on (not cut, as in the robot stations).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO / "python" / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "python" / "src"))

from lithocam import offcut                                      # noqa: E402
from lithocam import wiresaw_gantry as wg                        # noqa: E402
from lithocam.machine.refusal import MachineRefused              # noqa: E402
from lithocam.wirepath import load_ruled_json                    # noqa: E402
from lithocam.wireplan._common import box_sdf, mesh_sdf          # noqa: E402
from lithocam.wireplan.groups import (Group, GroupRuling,        # noqa: E402
                                      GroupRules, adjacency_from_json, group_faces)
from lithocam.wireplan.leads import LeadRules, leads             # noqa: E402
from lithocam.wireplan.order import OrderRules, plan_order       # noqa: E402
from lithocam.wireplan.pipeline import ChordRules                # noqa: E402
from lithocam.wireplan.sweep import SweepRules                   # noqa: E402

DATA = HERE / "data" / "wire_pipeline"
MACHINE = HERE / "wiresaw_machines" / "example_gantry_xyuvc.json"
MACHINE_WIDE = HERE / "wiresaw_machines" / "example_gantry_xyuvc_wide.json"   # EXAMPLE 35 deg machine, not a product
LAY_AXIS_HEIGHT_MM = 700.0     # EXAMPLE: the lying column's axis above the table top (the 0 to 1800 mm carriage
#                                travel holds the 33 deg lead rows from 650 to 750 mm; 600 and 850 mm do not)
CRADLE_GAP_MM = 15.0           # EXAMPLE: the cradle top this far under the stock box
LAY_LEAD_CLEARANCE_MM = 60.0   # EXAMPLE: lead-in/out of a lying setup this far off the stone (20 mm left the rapids to
#                                and from park 13.7 mm from the stone, under the 20 mm sweep clearance; 100 mm needs
#                                more tilt or travel than the machine has)
FEED_MM_MIN = 60.0    # EXAMPLE feed across the stone; no public source gives a stone wire feed


def read_stl(path: Path):
    V, F, idx = [], [], {}
    for line in path.read_text(encoding="utf-8").splitlines():
        t = line.split()
        if t and t[0] == "vertex":
            p = tuple(round(float(v), 6) for v in t[1:4])
            if p not in idx:
                idx[p] = len(V)
                V.append(p)
            F.append(idx[p])
    return np.array(V, float), np.array(F, np.int64).reshape(-1, 3)


def _cut_metrics(gp: wg.GantryPlan, feed_mm_min: float) -> Dict[str, object]:
    """Wire span range, cut travel and estimated cutting time (at EXAMPLE feed) for each sweep."""
    sweeps = []
    total_s = 0.0
    for sw in gp.sweeps:
        ends = np.asarray(sw.ends, dtype=float)     # (n_rows, 2, 3) in part frame mm
        lengths = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
        mids = 0.5 * (ends[:, 0] + ends[:, 1])
        travel_mm = float(np.linalg.norm(np.diff(mids, axis=0), axis=1).sum()) if len(mids) > 1 else 0.0
        cut_s = travel_mm / (feed_mm_min / 60.0) if feed_mm_min > 0 else 0.0
        total_s += cut_s
        sweeps.append({
            "group": int(sw.group),
            "table_deg": float(sw.table_deg),
            "rows": int(len(sw.rows)),
            "wire_length_min_mm": round(float(lengths.min()), 1),
            "wire_length_max_mm": round(float(lengths.max()), 1),
            "cut_travel_mm": round(travel_mm, 1),
            "estimated_cut_time_s": round(cut_s, 1),
            "max_tilt_deg": round(float(np.max(np.abs(sw.tilt_deg))), 2),
            "max_yaw_deg": round(float(np.max(np.abs(sw.yaw_deg))), 2),
            "chord_least_mm": round(float(sw.report["chord"]["least_distance_mm"]), 3),
        })
    return {"feed_mm_min_label": "EXAMPLE", "feed_mm_min": feed_mm_min,
            "sweeps": sweeps, "total_cut_time_s": round(total_s, 1)}


def _face_group(face, gid: int = 0) -> Group:
    return Group(gid, [face.index], False,
                 [GroupRuling(np.array(r.p0, float), np.array(r.p1, float), np.array(r.normal, float),
                              face.index, "face") for r in face.rulings])


def run_hypar_gantry(outdir: Optional[Path] = None) -> Dict[str, object]:
    """Plan, post and read back hypar_block on example_gantry_xyuvc.json."""
    t0 = time.perf_counter()
    machine, chain = wg.load(MACHINE)
    rep = load_ruled_json(str(DATA / "hypar_block_ruled.json"))
    adj = adjacency_from_json(DATA / "hypar_block_adjacency.json")
    V, F = read_stl(DATA / "hypar_block.stl")
    psdf = mesh_sdf(V, F)
    gr = group_faces(rep, adj, GroupRules(angle_tol_deg=1.0, dist_tol=0.05, extend=0.0))

    # EXAMPLE 400 x 300 x 250 mm pre-squared granite blank on an EXAMPLE 560 mm riser so the 19.99 deg wire tilt
    # across the 4000 mm column spacing keeps the low wheel carriage above Y = 0 mm on the table.
    riser_h = 560.0
    part_on_table = np.eye(4)
    part_on_table[2, 3] = riser_h
    riser_box = ((-190.0, -140.0, 0.0), (190.0, 140.0, riser_h))
    fixture = box_sdf(*riser_box)
    fixture.box = (np.array(riser_box[0]), np.array(riser_box[1]))
    stock = {"xmin": -200.0, "xmax": 200.0, "ymin": -150.0, "ymax": 150.0, "zmin": 0.0, "zmax": 250.0}
    corners = np.array([[x, y, z] for x in (-200.0, 200.0) for y in (-150.0, 150.0) for z in (0.0, 250.0)])

    # Record why the vertical-ruling side faces (1, 3, 4, 5) are refused on this 20 deg horizontal-wire gantry:
    side_refusals = []
    probe_rules = wg.GantryRules(
        table_candidates_deg=(0.0, 90.0, 180.0, 270.0), x_tol=0.05, end_margins=None, park=None,
        sweep=SweepRules(max_step=80.0, clearance=2.0, grid_step=80.0, min_grid_step=20.0),
        chord=ChordRules(sag_tol=3.5, step=4.0),
    )
    for fi in (1, 3, 4, 5):
        g_side = _face_group(rep.faces[fi], 0)
        try:
            wg.choose_table(g_side, None, machine, chain, probe_rules, None, None, part_on_table=part_on_table)
        except MachineRefused as e:
            c0 = e.refusal.detail["candidates"][0]
            r0 = c0["refusals"][0]
            side_refusals.append({"face": fi, "code": r0["code"], "reason": r0["reason"]})

    # Plan and post the hyperbolic paraboloid saddle cut (face 2):
    gf = _face_group(rep.faces[2], 0)
    fix_part = box_sdf((-190.0, -140.0, -riser_h), (190.0, 140.0, 0.0))
    ldf = leads(gf.R, gf.N, corners, None, machine.wire_radius,
                LeadRules(clearance=12.5, step=0.8, tol=1.5), False, psdf, fix_part)
    park_cfg = {"trolley": 2800.0, "carriage0": 1480.0, "column1": 0.0, "carriage1": 1480.0}
    grules = wg.GantryRules(
        table_candidates_deg=(0.0,), x_tol=0.05, end_margins=None, park=park_cfg,
        sweep=SweepRules(max_step=80.0, clearance=1.0, grid_step=80.0, min_grid_step=1.5),
        chord=ChordRules(sag_tol=3.5, step=4.0),
    )
    order = plan_order([gf], stock, offcut.Support(table_z=0.0),
                       OrderRules(cell=15.0, wire_radius=machine.wire_radius, remove_freed=True,
                                  require_stable=False, max_trials=10, parallel_tol_deg=1.0),
                       keep_stock=False)
    gp = wg.plan([gf], order, {0: ldf}, machine, chain, part_on_table, grules, stock, (V, F), fixture, FEED_MM_MIN,
                 name="hypar_block_gantry")
    if not gp.ok:
        raise RuntimeError("hypar_block_gantry refused: " + "; ".join(r.reason for r in gp.refusals))
    texts, rb = wg.write_checked(gp)
    elapsed_s = round(time.perf_counter() - t0, 2)

    doc = {
        "part": "hypar_block",
        "machine": machine.name,
        "placeholder_machine": True,
        "wireplan_group_count": len(gr.groups),
        "wireplan_groups": [{"id": g.id, "faces": list(g.faces), "closed": g.closed, "rulings": len(g.rulings)}
                            for g in gr.groups],
        "planned_cut_count": len(gp.sweeps),
        "planned_faces": [2],
        "refused_other_faces": side_refusals,
        "metrics": _cut_metrics(gp, FEED_MM_MIN),
        "readback": list(rb.lines),
        "gcode_lines": [len(t.splitlines()) for t in texts],
        "seconds": elapsed_s,
        "plan": gp.to_dict(),
    }
    if outdir is not None:
        outdir.mkdir(parents=True, exist_ok=True)
        for k, text in enumerate(texts, start=1):
            (outdir / "hypar_block_gantry_{}.nc".format(k)).write_text(text, encoding="utf-8")
        (outdir / "hypar_block_gantry.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return {"summary": doc, "plan": gp, "gcode": texts, "readback": rb}


def run_twisted_column_gantry(outdir: Optional[Path] = None) -> Dict[str, object]:
    """Plan, post and read back twisted_column top cut on example_gantry_xyuvc.json, and record side-face refusals."""
    t0 = time.perf_counter()
    machine, chain = wg.load(MACHINE)
    rep = load_ruled_json(str(DATA / "twisted_column_ruled.json"))
    adj = adjacency_from_json(DATA / "twisted_column_adjacency.json")
    V, F = read_stl(DATA / "twisted_column.stl")
    psdf = mesh_sdf(V, F)
    gr = group_faces(rep, adj, GroupRules(angle_tol_deg=1.0, dist_tol=0.05, extend=0.0))

    stock = {"xmin": -244.904, "xmax": 244.904, "ymin": -244.904, "ymax": 244.904, "zmin": 0.0, "zmax": 940.0}
    corners = np.array([[x, y, z] for x in (stock["xmin"], stock["xmax"])
                        for y in (stock["ymin"], stock["ymax"]) for z in (stock["zmin"], stock["zmax"])])
    stop_box = ((-80.0, 650.0, 0.0), (80.0, 770.0, 100.0))
    fixture = box_sdf(*stop_box)
    fixture.box = (np.array(stop_box[0]), np.array(stop_box[1]))
    probe_rules = wg.GantryRules(
        table_candidates_deg=tuple(float(a) for a in range(0, 360, 30)), x_tol=0.05, end_margins=None, park=None,
        sweep=SweepRules(max_step=80.0, clearance=20.0, grid_step=80.0, min_grid_step=20.0),
        chord=ChordRules(sag_tol=3.5, step=4.0),
    )
    grules = wg.GantryRules(
        table_candidates_deg=(150.0,), x_tol=0.05, end_margins=None, park=None,
        sweep=SweepRules(max_step=80.0, clearance=20.0, grid_step=80.0, min_grid_step=10.0),
        chord=ChordRules(sag_tol=3.5, step=4.0),
    )

    # 1. Check the 30 deg twisted side faces (0..3) upright on the table and lying along the rail:
    side_refusals = []
    lay = np.eye(4)
    lay[:3, :3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    lay[:3, 3] = (-450.0, 0.0, 900.0)
    for fi in (0, 1, 2, 3):
        g_side = _face_group(rep.faces[fi], 0)
        for pose_name, T_pose in (("upright_on_table", np.eye(4)), ("horizontal_along_rail", lay)):
            try:
                wg.choose_table(g_side, None, machine, chain, probe_rules, None, None, part_on_table=T_pose)
            except MachineRefused as e:
                # Pick the candidate with the smallest angular violation to show the tightest physical reason:
                best_c = min(
                    e.refusal.detail["candidates"],
                    key=lambda c: (c.get("max_yaw_deg") or 999.0) if pose_name == "upright_on_table"
                    else (c.get("max_tilt_deg") or 999.0),
                )
                r0 = best_c["refusals"][0]
                side_refusals.append({
                    "face": fi,
                    "placement": pose_name,
                    "best_table_deg": best_c["table_deg"],
                    "code": r0["code"],
                    "reason": r0["reason"],
                })

    # 2. Plan, post and read back the planar top trim cut (face 5 at z = 900 mm):
    gf5 = _face_group(rep.faces[5], 0)
    ldf5 = leads(gf5.R, gf5.N, corners, None, machine.wire_radius,
                 LeadRules(clearance=120.0, step=4.0, tol=2.0), False, psdf, fixture)
    order = plan_order([gf5], stock, offcut.Support(table_z=0.0),
                       OrderRules(cell=15.0, wire_radius=machine.wire_radius, remove_freed=True,
                                  require_stable=False, max_trials=10, parallel_tol_deg=1.0),
                       keep_stock=False)
    gp = wg.plan([gf5], order, {0: ldf5}, machine, chain, np.eye(4), grules, stock, (V, F), fixture, FEED_MM_MIN,
                 name="twisted_column_top_gantry")
    if not gp.ok:
        raise RuntimeError("twisted_column_top_gantry refused: " + "; ".join(r.reason for r in gp.refusals))
    texts, rb = wg.write_checked(gp)
    elapsed_s = round(time.perf_counter() - t0, 2)

    doc = {
        "part": "twisted_column",
        "machine": machine.name,
        "placeholder_machine": True,
        "wireplan_group_count": len(gr.groups),
        "wireplan_groups": [{"id": g.id, "faces": list(g.faces), "closed": g.closed, "rulings": len(g.rulings)}
                            for g in gr.groups],
        "planned_cut_count": len(gp.sweeps),
        "planned_faces": [5],
        "refused_twisted_faces": side_refusals,
        "metrics": _cut_metrics(gp, FEED_MM_MIN),
        "readback": list(rb.lines),
        "gcode_lines": [len(t.splitlines()) for t in texts],
        "seconds": elapsed_s,
        "plan": gp.to_dict(),
    }
    if outdir is not None:
        outdir.mkdir(parents=True, exist_ok=True)
        for k, text in enumerate(texts, start=1):
            (outdir / "twisted_column_top_gantry_{}.nc".format(k)).write_text(text, encoding="utf-8")
        (outdir / "twisted_column_gantry.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return {"summary": doc, "plan": gp, "gcode": texts, "readback": rb}


def _turn_about_axis(deg: float) -> np.ndarray:
    T = np.eye(4)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def run_twisted_column_gantry_wide(outdir: Optional[Path] = None, faces=(0, 1, 2, 3, 5)) -> Dict[str, object]:
    """Every face of twisted_column on the EXAMPLE 35 deg machine: faces 0..3 lying along the rail (one setup each,
    the face up), face 5 upright. Each setup is planned, posted and read back on its own."""
    t0 = time.perf_counter()
    machine, chain = wg.load(MACHINE_WIDE)
    rep = load_ruled_json(str(DATA / "twisted_column_ruled.json"))
    V, F = read_stl(DATA / "twisted_column.stl")
    psdf = mesh_sdf(V, F)
    stock = {"xmin": -244.904, "xmax": 244.904, "ymin": -244.904, "ymax": 244.904, "zmin": 0.0, "zmax": 940.0}
    corners = np.array([[x, y, z] for x in (stock["xmin"], stock["xmax"])
                        for y in (stock["ymin"], stock["ymax"]) for z in (stock["zmin"], stock["zmax"])])
    lay = np.eye(4)
    lay[:3, :3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]      # part z along the rail, part -x up
    lay[:3, 3] = (-450.0, 0.0, LAY_AXIS_HEIGHT_MM)
    cr_lo = np.array([-450.0, -150.0, 0.0])                                  # EXAMPLE cradle under the lying column
    cr_hi = np.array([490.0, 150.0, LAY_AXIS_HEIGHT_MM - stock["xmax"] - CRADLE_GAP_MM])
    rules = wg.GantryRules(
        table_candidates_deg=(0.0, 180.0), x_tol=0.05, end_margins=None, park=None,
        sweep=SweepRules(max_step=80.0, clearance=20.0, grid_step=80.0, min_grid_step=10.0),
        chord=ChordRules(sag_tol=3.5, step=4.0))
    setups = []
    # the side faces: turned about the column axis so the face normal (-x, -y, +x, +y) points up
    for fi, turn in ((0, 0.0), (1, -90.0), (2, 180.0), (3, 90.0)):
        P = lay @ _turn_about_axis(turn)
        Pi = np.linalg.inv(P)
        cc = np.array([[x, y, z, 1.0] for x in (cr_lo[0], cr_hi[0]) for y in (cr_lo[1], cr_hi[1])
                       for z in (cr_lo[2], cr_hi[2])])
        pc = (cc @ Pi.T)[:, :3]
        fixture = box_sdf(tuple(cr_lo), tuple(cr_hi))
        fixture.box = (cr_lo.copy(), cr_hi.copy())
        setups.append((fi, "lying along the rail, face {} up".format(fi), P, fixture,
                       box_sdf(tuple(pc.min(0)), tuple(pc.max(0)))))
    plans, texts_all, rbs, rows = [], [], [], []
    for fi, where, P, fixture, fix_part in setups:
        if fi not in faces:
            continue
        gf = _face_group(rep.faces[fi], 0)
        ldf = leads(gf.R, gf.N, corners, None, machine.wire_radius,
                    LeadRules(clearance=LAY_LEAD_CLEARANCE_MM, step=4.0, tol=2.0), False, psdf, fix_part)
        order = plan_order([gf], stock, offcut.Support(table_z=0.0),
                           OrderRules(cell=15.0, wire_radius=machine.wire_radius, remove_freed=True,
                                      require_stable=False, max_trials=10, parallel_tol_deg=1.0), keep_stock=False)
        gp = wg.plan([gf], order, {0: ldf}, machine, chain, P, rules, stock, (V, F), fixture, FEED_MM_MIN,
                     name="twisted_column_wide_face{}".format(fi))
        if not gp.ok:
            raise RuntimeError("twisted_column face {} on {} refused: {}".format(
                fi, machine.name, "; ".join(r.reason for r in gp.refusals)))
        texts, rb = wg.write_checked(gp)
        plans.append(gp)
        texts_all.append(texts)
        rbs.append(rb)
        rows.append({"face": fi, "setup": where, "metrics": _cut_metrics(gp, FEED_MM_MIN)["sweeps"][0],
                     "gcode_lines": [len(x.splitlines()) for x in texts], "readback": rb.lines[-1]})
    if 5 not in faces:
        doc = {"part": "twisted_column", "machine": machine.name, "planned_faces": [r["face"] for r in rows],
               "setups": rows, "seconds": round(time.perf_counter() - t0, 2)}
        return {"summary": doc, "plans": plans, "gcode": texts_all, "readbacks": rbs}
    # the top face upright, as on the 20 deg machine (C = 150 deg)
    stop_box = ((-80.0, 650.0, 0.0), (80.0, 770.0, 100.0))
    fixture = box_sdf(*stop_box)
    fixture.box = (np.array(stop_box[0]), np.array(stop_box[1]))
    gf5 = _face_group(rep.faces[5], 0)
    ldf5 = leads(gf5.R, gf5.N, corners, None, machine.wire_radius,
                 LeadRules(clearance=120.0, step=4.0, tol=2.0), False, psdf, fixture)
    order = plan_order([gf5], stock, offcut.Support(table_z=0.0),
                       OrderRules(cell=15.0, wire_radius=machine.wire_radius, remove_freed=True,
                                  require_stable=False, max_trials=10, parallel_tol_deg=1.0), keep_stock=False)
    rules5 = wg.GantryRules(table_candidates_deg=(150.0,), x_tol=0.05, end_margins=None, park=None,
                            sweep=SweepRules(max_step=80.0, clearance=20.0, grid_step=80.0, min_grid_step=10.0),
                            chord=ChordRules(sag_tol=3.5, step=4.0))
    gp5 = wg.plan([gf5], order, {0: ldf5}, machine, chain, np.eye(4), rules5, stock, (V, F), fixture, FEED_MM_MIN,
                  name="twisted_column_wide_top")
    if not gp5.ok:
        raise RuntimeError("twisted_column top on {} refused: {}".format(
            machine.name, "; ".join(r.reason for r in gp5.refusals)))
    texts5, rb5 = wg.write_checked(gp5)
    plans.append(gp5)
    texts_all.append(texts5)
    rbs.append(rb5)
    rows.append({"face": 5, "setup": "upright on the table, C 150 deg", "metrics":
                 _cut_metrics(gp5, FEED_MM_MIN)["sweeps"][0], "gcode_lines": [len(x.splitlines()) for x in texts5],
                 "readback": rb5.lines[-1]})
    doc = {"part": "twisted_column", "machine": machine.name, "placeholder_machine": True, "example_machine": True,
           "max_wire_tilt_deg": machine.max_wire_tilt_deg, "max_wire_yaw_deg": machine.max_wire_yaw_deg,
           "carriage_spacing_mm": machine.carriage_spacing, "lay_axis_height_mm": LAY_AXIS_HEIGHT_MM,
           "planned_faces": [r["face"] for r in rows], "setups": rows,
           "seconds": round(time.perf_counter() - t0, 2)}
    if outdir is not None:
        outdir.mkdir(parents=True, exist_ok=True)
        for r, texts in zip(rows, texts_all):
            for k, text in enumerate(texts, start=1):
                (outdir / "twisted_column_wide_face{}_{}.nc".format(r["face"], k)).write_text(text, encoding="utf-8")
        (outdir / "twisted_column_gantry_wide.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return {"summary": doc, "plans": plans, "gcode": texts_all, "readbacks": rbs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("outdir", type=Path, help="output directory for G-code (.nc) and plan summary (.json)")
    ap.add_argument("--part", choices=("all", "hypar_block", "twisted_column", "twisted_column_wide"), default="all")
    args = ap.parse_args(argv)

    if args.part in ("all", "hypar_block"):
        res_h = run_hypar_gantry(args.outdir)
        print(res_h["plan"].summary())
        print("  " + res_h["readback"].lines[-1])
        print("  hypar_block elapsed: {:.2f} s\n".format(res_h["summary"]["seconds"]))

    if args.part in ("all", "twisted_column"):
        res_c = run_twisted_column_gantry(args.outdir)
        print(res_c["plan"].summary())
        print("  " + res_c["readback"].lines[-1])
        for r in res_c["summary"]["refused_twisted_faces"][:2]:
            print("  twisted face {} ({}): refused {} ({})".format(
                r["face"], r["placement"], r["code"], r["reason"]))
        print("  twisted_column elapsed: {:.2f} s".format(res_c["summary"]["seconds"]))

    if args.part in ("all", "twisted_column_wide"):
        res_w = run_twisted_column_gantry_wide(args.outdir)
        for r in res_w["summary"]["setups"]:
            print("  wide machine, face {} ({}): tilt {:.2f} deg, {}".format(
                r["face"], r["setup"], r["metrics"]["max_tilt_deg"], r["readback"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
