# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Wire pipeline (lithocam.wireplan) run headless on the ruled example parts, with pictures for a visual check.

    python examples/wire_pipeline.py OUT_DIR [--parts twisted_column,hypar_block] [--cell kr120] [--copy DIR]
    (one part per run stays under five minutes here; the index files gather the parts run into OUT_DIR)
    python examples/wire_pipeline.py --prepare [DIR]       (in a Python with OCP and build123d)

Parts: the twisted column of the ruled tests (python/tests/data/step_ruled/twisted_column.step, its ruled-face JSON in
python/tests/data/ruled_json) and the hypar block of examples/parts/hypar_block.py at its example parameters.

--prepare writes, per part, the ruled-face JSON (lithocam.ruled), the face adjacency (lithocam.wireplan.groups,
B-rep edges) and the part mesh (STL) to DIR (default examples/data/wire_pipeline). It needs OCP and, for the hypar
block, build123d. The run itself needs numpy, tesseract-robotics (the robot cell) and PySide6 (the pictures); it reads
the prepared files.

Per part the run writes <part>_plan.json (lithocam.wireplan.pipeline.Plan.to_dict), <part>_summary.txt,
<part>_groups.png (the groups in colour, numbered in cut order, with their leads, the legend below the drawing) and one
<part>_sweep_G<n>.png per cut (lithocam.wireplan.figure: top and side views of the frame swept over the cut against
the stone, the part, the table and the pedestal, a zoom on the worst contact and the gap along the cut), and
report.json (reach with and without slide) and sweep_figures.json (each figure with its verdict and numbers).

Every value in EXAMPLE is an example value for this visual check (stock margin, tolerances, table angles, comfort
poses, pedestal): the user's cell and process data replace them. None comes from a source.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "python" / "src"))

import numpy as np  # noqa: E402

DATA = HERE / "data" / "wire_pipeline"
TESTS = REPO / "python" / "tests" / "data"

EXAMPLE = {
    "stock_margin_mm": 40.0,               # stock box = part box grown by this on every side
    "group": {"angle_tol_deg": 1.0, "dist_tol": 0.05, "extend": 0.0},
    "order": {"cell": 15.0, "remove_freed": True, "require_stable": False, "max_trials": 60,
              "parallel_tol_deg": 1.0},
    "reach": {"rolls_deg": list(range(-90, 91, 30)), "slide_step": 0.05, "max_roll_step_deg": 30.0,
              "max_slide_step": 0.1, "max_joint_step": 0.8, "lazy_collision": True},
    "leads": {"clearance": 30.0, "step": 5.0, "tol": 1.5},   # tol above the 1.0 mm chord deviation of the STL
    "sweep": {"max_step": 25.0, "clearance": 5.0, "grid_step": 20.0, "min_grid_step": 10.0},
    "wire_diameter_mm": 7.0,
    "end_margin_extra_m": 0.02,            # end margin = pulley radius + this, at both ends of the usable wire
    "work_xyz_m": {"kr120": [1.5, 0.0, 0.0], "ur10e": [0.75, 0.0, -0.3]},
    "table_candidates_deg": list(range(-180, 180, 30)),
    "table_window_deg": 0.0,              # only the best aligned angle of each comfort pose is evaluated
    "comfort_poses": [                      # robot base frame; the robot looks along +x at the table
        {"name": "wire horizontal, from above", "wire_dir": [0, 1, 0], "normal_dir": [0, 0, 1]},
        {"name": "wire vertical, from the side", "wire_dir": [0, 0, 1], "normal_dir": [-1, 0, 0]}],
    "pedestal": {"radius_mm": 150.0, "height_mm": 300.0},     # under the stock, on the table
    "table": {"radius_mm": 400.0, "thickness_mm": 40.0},
    "figure_point_step_mm": 10.0,          # frame surface points for the gaps the figures show
    "chord": {"sag_tol": 2.0, "step": 2.0},     # the wire between rulings: sag tolerance and its sampling step
}


# ---------------------------------------------------------------- prepare (OCP)

def prepare(out: Path) -> int:
    from lithocam import ruled
    from lithocam.mesh import triangles_from_shape, write_stl_ascii
    from lithocam.wireplan.groups import adjacency_from_step
    out.mkdir(parents=True, exist_ok=True)
    steps = {"twisted_column": TESTS / "step_ruled" / "twisted_column.step"}
    hyp = out / "hypar_block.step"
    r = subprocess.run([sys.executable, str(HERE / "parts" / "hypar_block.py"), "--out", str(hyp)],
                       capture_output=True, text=True)
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-400:])
    if hyp.exists():
        steps["hypar_block"] = hyp
    rules = ruled.Rules(wire_diameter=EXAMPLE["wire_diameter_mm"])
    for name, path in steps.items():
        shape = ruled.read_step(str(path))
        rep = ruled.analyse_shape(shape, rules)
        (out / (name + "_ruled.json")).write_text(rep.to_json(), encoding="utf-8")
        adj = adjacency_from_step(shape)
        (out / (name + "_adjacency.json")).write_text(json.dumps(adj.to_dict()), encoding="utf-8")
        write_stl_ascii(triangles_from_shape(shape, 0.1, 0.2), str(out / (name + ".stl")), name)
        print("{}: {} faces {}, {} shared edges".format(name, len(rep.faces), rep.counts(), len(adj.edges)))
    if hyp.exists():
        hyp.unlink()
    return 0


# ---------------------------------------------------------------- run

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


def cell_data(robot_name: str, stock_box):
    from lithocam import robot as rb
    from lithocam.wireplan._common import cylinder_sdf, union_sdf
    from lithocam.wireplan.pipeline import CellData
    from lithocam.wireplan.reach import Bow
    from lithocam.wireplan.sweep import bodies_from_parts
    from lithocam.wireplan.table import ComfortPose, TableAxis
    import importlib.util
    spec = importlib.util.spec_from_file_location("lithocam_make_cells_example", str(REPO / "cells" / "make_cells.py"))
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    t = mc.WIRE_TOOLS[robot_name]
    parts = mc.wire_tool_parts(t)
    bodies = bodies_from_parts(parts, 1.0, 24, skip=("wire",))          # metres, tool0 frame
    cell = rb.Cell(robot_name)
    work = np.eye(4)
    work[:3, 3] = EXAMPLE["work_xyz_m"][robot_name]
    margin = float(t["rp"]) + EXAMPLE["end_margin_extra_m"]
    bow = Bow(span=(-float(t["half"]), float(t["half"])), depth=float(t["depth"]), end_margins=(margin, margin),
              wire_radius=EXAMPLE["wire_diameter_mm"] / 2000.0)
    z0 = stock_box["zmin"]
    ped, tab = EXAMPLE["pedestal"], EXAMPLE["table"]
    fixture = union_sdf(cylinder_sdf([0, 0, z0 - ped["height_mm"]], [0, 0, 1], ped["radius_mm"], ped["height_mm"]),
                        cylinder_sdf([0, 0, z0 - ped["height_mm"] - tab["thickness_mm"]], [0, 0, 1],
                                     tab["radius_mm"], tab["thickness_mm"]))
    return CellData(ik=lambda T, seed: cell.ik(T, seed), in_collision=cell.in_collision, work=work, units=1e-3,
                    bow=bow, bodies=bodies, wrist=(3, 4, 5), table_axis=TableAxis((0, 0, 0), (0, 0, 1)),
                    comfort_poses=[ComfortPose(**p) for p in EXAMPLE["comfort_poses"]],
                    table_candidates_deg=EXAMPLE["table_candidates_deg"],
                    table_window_deg=EXAMPLE["table_window_deg"], fixture_sdf=fixture, fixture_frame="table",
                    table_top=z0,
                    name=robot_name)


def run_part(name: str, robot_name: str, out: Path):
    from lithocam import offcut
    from lithocam.wireplan.groups import GroupRules, adjacency_from_json
    from lithocam.wireplan.leads import LeadRules
    from lithocam.wireplan.order import OrderRules
    from lithocam.wireplan.pipeline import ChordRules, Params, run
    from lithocam.wireplan.reach import ReachRules
    from lithocam.wireplan.sweep import SweepRules
    rep_path = DATA / (name + "_ruled.json")
    adj = adjacency_from_json(DATA / (name + "_adjacency.json"))
    V, F = read_stl(DATA / (name + ".stl"))
    m = EXAMPLE["stock_margin_mm"]
    lo, hi = V.min(axis=0) - m, V.max(axis=0) + m
    stock = {"xmin": lo[0], "xmax": hi[0], "ymin": lo[1], "ymax": hi[1], "zmin": lo[2], "zmax": hi[2]}
    cell = cell_data(robot_name, stock)
    params = Params(GroupRules(**EXAMPLE["group"]),
                    OrderRules(wire_radius=EXAMPLE["wire_diameter_mm"] / 2, **EXAMPLE["order"]),
                    ReachRules(**EXAMPLE["reach"]), LeadRules(**EXAMPLE["leads"]), SweepRules(**EXAMPLE["sweep"]),
                    ChordRules(**EXAMPLE["chord"]))
    t0 = time.time()
    plan = run(rep_path, adj, stock, offcut.Support(table_z=float(lo[2])), cell, params, part_mesh=(V, F))
    dt = time.time() - t0
    doc = plan.to_dict()
    doc["example"] = {"part": name, "cell": robot_name, "stock": stock, "seconds": round(dt, 1), "values": EXAMPLE}
    (out / (name + "_plan.json")).write_text(json.dumps(doc), encoding="utf-8")
    text = plan.summary() + "\n({:.1f} s)\n".format(dt)
    (out / (name + "_summary.txt")).write_text(text, encoding="utf-8")
    print(text)
    figs = pictures(name, plan, V, F, stock, cell, out)
    return plan, dt, figs


# ---------------------------------------------------------------- pictures (QPainter, no window)

COLOURS = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (148, 103, 189), (255, 127, 14), (23, 190, 207),
           (140, 86, 75), (227, 119, 194), (188, 189, 34), (127, 127, 127)]


def view(az=-55.0, el=25.0):
    a, e = math.radians(az), math.radians(el)
    d = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    x = np.cross([0.0, 0.0, 1.0], d)
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(d, x), d])


class Canvas:
    def __init__(self, path: Path, pts, size=(1400, 1000), title="", bottom=0):
        from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter
        self.app = QGuiApplication.instance() or QGuiApplication(["x"])
        self.path, self.M = path, view()
        size = (size[0], size[1] + bottom)
        self.bottom = bottom
        self.img = QImage(size[0], size[1], QImage.Format_ARGB32)
        self.img.fill(QColor(255, 255, 255))
        self.p = QPainter(self.img)
        self.p.setRenderHint(QPainter.Antialiasing)
        Q = np.asarray(pts, float) @ self.M.T
        lo, hi = Q[:, :2].min(0), Q[:, :2].max(0)
        self.s = min((size[0] - 120) / max(hi[0] - lo[0], 1e-9),
                     (size[1] - bottom - 100) / max(hi[1] - lo[1], 1e-9))
        self.o = np.array([60 - lo[0] * self.s, size[1] - bottom - 30 + lo[1] * self.s])
        self.h = size[1]
        f = QFont("Arial", 15)
        f.setBold(True)
        self.p.setFont(f)
        self.p.setPen(QColor(0, 0, 0))
        self.p.drawText(20, 34, title)
        self.p.setFont(QFont("Arial", 11))

    def xy(self, P):
        Q = np.atleast_2d(np.asarray(P, float)) @ self.M.T
        return np.c_[self.o[0] + Q[:, 0] * self.s, self.o[1] - Q[:, 1] * self.s], Q[:, 2]

    def mesh(self, V, F, rgb=(205, 205, 205), alpha=255):
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QBrush, QColor, QPen, QPolygonF
        P, depth = self.xy(V)
        Fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        Fn /= np.maximum(np.linalg.norm(Fn, axis=1, keepdims=True), 1e-12)
        light = np.clip(0.35 + 0.65 * np.abs(Fn @ (self.M[2] + self.M[1] * 0.5) / np.linalg.norm(
            self.M[2] + self.M[1] * 0.5)), 0, 1)
        order = np.argsort(depth[F].mean(axis=1))
        self.p.setPen(QPen(QColor(0, 0, 0, 0)))
        for k in order:
            c = [int(v * light[k]) for v in rgb]
            self.p.setBrush(QBrush(QColor(*c, alpha)))
            self.p.drawPolygon(QPolygonF([QPointF(*P[i]) for i in F[k]]))

    def line(self, a, b, rgb, w=1.5, alpha=255, dash=False):
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtGui import QColor, QPen
        P, _ = self.xy([a, b])
        pen = QPen(QColor(*rgb, alpha))
        pen.setWidthF(w)
        if dash:
            pen.setStyle(Qt.DashLine)
        self.p.setPen(pen)
        self.p.drawLine(QPointF(*P[0]), QPointF(*P[1]))

    def poly(self, P3, rgb, alpha=60, edge=True):
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QBrush, QColor, QPen, QPolygonF
        P, _ = self.xy(P3)
        self.p.setPen(QPen(QColor(*rgb, 200 if edge else 0)))
        self.p.setBrush(QBrush(QColor(*rgb, alpha)))
        self.p.drawPolygon(QPolygonF([QPointF(*q) for q in P]))

    def text(self, P3, s, rgb=(0, 0, 0), big=False, box=False):
        from PySide6.QtCore import QRectF, Qt
        from PySide6.QtGui import QBrush, QColor, QFont, QPen
        P, _ = self.xy(P3)
        if big:
            f = QFont("Arial", 18)
            f.setBold(True)
            self.p.setFont(f)
        if box:
            self.p.setPen(QPen(QColor(*rgb)))
            self.p.setBrush(QBrush(QColor(255, 255, 255, 230)))
            self.p.drawEllipse(QRectF(P[0][0] - 17, P[0][1] - 17, 34, 34))
            self.p.drawText(QRectF(P[0][0] - 17, P[0][1] - 17, 34, 34), Qt.AlignCenter, s)
        else:
            self.p.setPen(QColor(*rgb))
            self.p.drawText(int(P[0][0]), int(P[0][1]), s)
        self.p.setFont(QFont("Arial", 11))

    def legend(self, lines):
        from PySide6.QtGui import QColor
        y = self.h - self.bottom + 24                   # in the band below the drawing, never over it
        for rgb, s in lines:
            self.p.setPen(QColor(*rgb))
            self.p.drawText(20, y, s)
            y += 18

    def save(self):
        self.p.end()
        self.img.save(str(self.path))


def _box_edges(lo, hi):
    C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    E = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    return [(C[a], C[b]) for a, b in E]


def pictures(name, plan, V, F, stock, cell, out: Path):
    lo = np.array([stock["xmin"], stock["ymin"], stock["zmin"]])
    hi = np.array([stock["xmax"], stock["ymax"], stock["zmax"]])
    # 1. groups in cut order
    pts = np.vstack([V] + [np.array(e) for e in _box_edges(lo, hi)] +
                    [np.array(p.leads[k]["ruling"]) for p in plan.plans.values() for k in ("lead_in", "lead_out")
                     if p.leads.get(k)])
    order = plan.order.order if plan.order.refusal is None else [g.id for g in plan.groups.groups]
    leg = []
    by = {g.id: g for g in plan.groups.groups}
    for k, gid in enumerate(order):
        g, p = by[gid], plan.plans.get(gid)
        if p is not None:
            c = p.reach.counts() if p.reach is not None else {"chosen": 0, "rulings": 0}
            leg.append((COLOURS[k % len(COLOURS)], "{}. G{} {} faces {}: table {}, {}/{} rulings reached, frame "
                        "{}{}".format(k + 1, gid, p.kind, g.faces, "-" if p.table_deg is None else
                                      "{:g} deg".format(p.table_deg), c["chosen"], c["rulings"],
                                      "clear" if (p.sweep or {}).get("clear") else "hits",
                                      "; rough cut needed" if (p.rough_cut or {}).get("needed") else "")))
    t = plan.reach_totals()
    leg.append(((0, 0, 0), "reach: {} rulings; reachable {} with slide, {} without; continuous {} with slide, {} "
                           "without".format(t["rulings"], t["with_slide"], t["without_slide"], t["chosen"],
                                            t["chosen_without_slide"])))
    for f, why in sorted(plan.groups.alone.items()):
        leg.append(((90, 90, 90), "face {} alone: {}".format(f, why[:150])))
    cv = Canvas(out / (name + "_groups.png"), pts, title="{}: {} wire groups, numbered in cut order ({})".format(
        name, len(plan.groups.groups), plan.cell), bottom=18 * len(leg) + 30)
    for a, b in _box_edges(lo, hi):
        cv.line(a, b, (150, 150, 150), 1.0, dash=True)
    cv.mesh(V, F, alpha=150)
    for k, gid in enumerate(order):
        g, p = by[gid], plan.plans.get(gid)
        rgb = COLOURS[k % len(COLOURS)]
        for r in g.rulings:
            cv.line(r.p0, r.p1, rgb, 2.2)
        if p is not None:
            for key in ("lead_in", "lead_out"):
                L = p.leads.get(key)
                if L:
                    cv.line(L["ruling"][0], L["ruling"][1], rgb, 1.6, dash=True)
        cv.text(g.R.mean(axis=(0, 1)), str(k + 1), rgb, big=True, box=True)
    cv.legend(leg)
    cv.save()
    # 2. one swept-frame figure per cut (lithocam.wireplan.figure)
    from lithocam.wireplan.figure import SweepFigureData, sweep_figure
    bodies = {k: np.asarray(v, float) / cell.units for k, v in cell.bodies.items()}
    index = []
    for gid in order:
        gp = plan.plans.get(gid)
        if gp is None or not any(x is not None for x in gp.poses_part):
            continue
        R = np.array([[r["p0"], r["p1"]] for r in gp.rulings])
        N = np.array([r["normal"] for r in gp.rulings])
        d = SweepFigureData(name, gid, gp.kind, gp.table_deg, gp.poses_part, R, N,
                            EXAMPLE["wire_diameter_mm"] / 2, bodies, plan.order.stock_before[gid], (V, F),
                            fixtures=fixtures_of(stock), clearance=EXAMPLE["sweep"]["clearance"],
                            max_step=EXAMPLE["sweep"]["max_step"], point_step=EXAMPLE["figure_point_step_mm"],
                            refused_rulings=[r["index"] for r in gp.rulings if r["roll_deg"] is None],
                            plan_verdict=gp.verdict(),
                            kerf_excess=max(0.0, plan.order.kerf_r - EXAMPLE["wire_diameter_mm"] / 2))
        info = sweep_figure(out / "{}_sweep_G{}.png".format(name, gid), d)
        info["file"] = Path(info["file"]).name
        info["plan_sweep_clear"] = (gp.sweep or {}).get("clear")
        info["plan_refusals"] = [r.code for r in gp.refusals]
        index.append(info)
        print("figure", info["file"], ":", info["verdict"])
    return index


def fixtures_of(stock_box):
    """The example's pedestal and table as cylinders (part frame, mm), as cell_data builds them."""
    z0 = stock_box["zmin"]
    ped, tab = EXAMPLE["pedestal"], EXAMPLE["table"]
    return [{"name": "pedestal", "base": [0, 0, z0 - ped["height_mm"]], "axis": [0, 0, 1],
             "radius": ped["radius_mm"], "height": ped["height_mm"]},
            {"name": "table", "base": [0, 0, z0 - ped["height_mm"] - tab["thickness_mm"]], "axis": [0, 0, 1],
             "radius": tab["radius_mm"], "height": tab["thickness_mm"]}]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", nargs="?", default=None)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--parts", default="twisted_column,hypar_block")
    ap.add_argument("--cell", default="kr120")
    ap.add_argument("--copy", default=None, help="a second folder that receives a copy of the run output")
    a = ap.parse_args(argv)
    if a.prepare:
        return prepare(Path(a.out) if a.out else DATA)
    if not a.out:
        ap.error("give OUT_DIR")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if sys.platform == "win32":                 # the offscreen plug-in reads fonts only from here on Windows
        os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # one part per run keeps each run short; the index files gather the parts run into this folder
    def old(fn, empty):
        try:
            return json.loads((out / fn).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return empty
    parts = [p for p in a.parts.split(",") if p]
    report = {k: v for k, v in old("report.json", {}).items() if k not in parts}
    figures = [f for f in old("sweep_figures.json", []) if f.get("part") not in parts]
    for name in parts:
        plan, dt, figs = run_part(name, a.cell, out)
        figures += figs
        t = plan.reach_totals()
        report[name] = {"cell": a.cell, "seconds": round(dt, 1), "sweeps": len(plan.groups.groups),
                        "order": plan.order.order, "order_refusal": plan.order.refusal.to_dict()
                        if plan.order.refusal else None, "reach": t,
                        "refusals": [r.to_dict() for r in plan.refusals]}
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (out / "sweep_figures.json").write_text(json.dumps(figures, indent=1), encoding="utf-8")
    if a.copy:
        dst = Path(a.copy)
        dst.mkdir(parents=True, exist_ok=True)
        for f in out.iterdir():
            if f.is_file():
                shutil.copy2(f, dst / f.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
