# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Scanned stock, stages S1 and S2 (docs/STOCK_SCAN.md): three scanned stones as stock, a part fitted inside each.

    python examples/stock_scan.py --rocks DIR_OF_OBJ --out OUT [--copy-to DIR] [--ids 0000 0010 0100]

Rocks: closed stone meshes of a public dry-stone dataset (OBJ, metres), read in place. For each rock the example
makes a working copy that looks like a raw scan of a rock lying on a table (the underside below a cut height
removed, two holes punched, noise added, a loose speck added) and writes it into OUT; then it runs the chain on that
copy: read (unit stated) -> health -> repair -> registration from six point pairs -> ScannedStock -> fit of a part
with turns about the vertical only, then free. Every value marked EXAMPLE below is an example input, not a
recommendation and not from any source: a user measures and enters their own.

Without --rocks the example makes three synthetic rocks (a noisy deformed ellipsoid, a block with a broken corner,
a boulder with a concavity) and says so in the summary.

Part: the twisted column of the test data (python/tests/data/stl/twisted_column.stl, mm), scaled per rock so its
height is PART_HEIGHT_SHARE of the rock's vertical extent; the scale is written in the report.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python" / "src"))

from lithocam import scanblank  # noqa: E402
from lithocam.stockscan import _geom as G  # noqa: E402
from lithocam.stockscan import render, shapes  # noqa: E402
from lithocam.stockscan.fit import fit_part, verify_placement  # noqa: E402
from lithocam.stockscan.health import health_report  # noqa: E402
from lithocam.stockscan.io import bbox_report, read_scan, write_obj, write_ply, write_stl  # noqa: E402
from lithocam.stockscan.register import fit_point_pairs  # noqa: E402
from lithocam.stockscan.repair import Plane, repair  # noqa: E402
from lithocam.stockscan.stock import ScannedStock  # noqa: E402

# ---------------------------------------------------------------- EXAMPLE inputs (a user enters their own)
EXAMPLE = {
    "scan_noise_sigma_mm": 0.5,            # noise added to make the working copy look like a raw scan
    "unseen_underside_share": 0.08,        # share of the rock height under the scanner's view (removed)
    "hole_radius_mm": 70.0,                # two holes punched in the working copy
    "plausible_extent_mm": [150.0, 2500.0],  # the caller's range for a stone on this cell (bbox warning)
    "containment_tol_mm": 0.01,
    "fill_holes_up_to_mm": 700.0,
    "measurement_noise_sigma_mm": 0.5,     # noise on the six measured cell points
    "max_residual_mm": 2.0,
    "max_scale_error": 0.01,
    "max_predicted_error_mm": 2.0,         # largest predicted placement error accepted anywhere on the rock
    "uncertainty_mm": 3.0,                 # scan + registration uncertainty of the rock surface
    "recess_mm": 20.0,                     # how far the unseen rock behind an opening may recede
    "grid_cell_mm": 8.0,
    "allowance_mm": 5.0,
    "table_top_z_mm": 800.0,               # the cell's table top (the synthetic true placement)
    "true_turn_deg": 35.0,
    "true_shift_xy_mm": [1500.0, -200.0],
}
PART_HEIGHT_SHARE = 0.45
SCANBLANK_CELL_MM = 20.0       # grid of the blank given to scanblank.fit for the comparison
FORMATS = ("ply", "stl", "obj")


def _write(path, V, F):
    {".ply": write_ply, ".stl": write_stl, ".obj": write_obj}[path.suffix](path, V, F)


def read_obj_m(path):
    V, F = [], []
    for line in open(path, encoding="utf-8", errors="replace"):
        t = line.split()
        if t and t[0] == "v":
            V.append([float(x) for x in t[1:4]])
        elif t and t[0] == "f":
            idx = [int(w.split("/")[0]) - 1 for w in t[1:]]
            for i in range(1, len(idx) - 1):
                F.append([idx[0], idx[i], idx[i + 1]])
    return np.asarray(V), np.asarray(F, np.int64)


def synthetic_rocks():
    """Three rocks in metres: a noisy deformed ellipsoid, a block with a broken corner, a boulder with a concavity."""
    out = []
    V, F = shapes.ellipsoid((0.45, 0.3, 0.25), subdiv=4)
    V = V * (1 + 0.08 * np.sin(5 * V[:, :1] / 0.45) * np.cos(4 * V[:, 1:2] / 0.3))
    out.append(("synthetic_ellipsoid", V, F))
    V, F = shapes.box((0.8, 0.5, 0.45), divisions=8)
    c = np.array([0.4, 0.25, 0.225])
    d = (V - c) @ (np.array([-1, -1, -1]) / math.sqrt(3))
    cut = d < 0.12
    V[cut] += np.outer(0.12 - d[cut], np.array([-1, -1, -1]) / math.sqrt(3))
    out.append(("synthetic_broken_block", V, F))
    V, F = shapes.ellipsoid((0.4, 0.38, 0.3), subdiv=4)
    dent = np.exp(-np.sum((V - [0.0, 0.38, 0.05]) ** 2, 1) / 0.02)
    V = V - dent[:, None] * np.array([0, 0.12, 0])
    out.append(("synthetic_boulder", V, F))
    return out


def make_scan_copy(Vm, Fm, seed):
    """Working copy (metres): the rock lying on its lowest point, unseen underside removed, holes, noise, a speck."""
    V = Vm.copy()
    zmin, zmax = V[:, 2].min(), V[:, 2].max()
    zcut = zmin + EXAMPLE["unseen_underside_share"] * (zmax - zmin)
    Vo, Fo = shapes.open_underside(V, Fm, zcut)
    rng = np.random.default_rng(seed)
    side = Vo[np.abs(Vo[:, 2] - (zmin + 0.55 * (zmax - zmin))) < 0.05 * (zmax - zmin)]
    if len(side) >= 2:
        picks = side[[int(np.argmax(side[:, 0])), int(np.argmin(side[:, 1]))]]
        Vo, Fo = shapes.punch_holes(Vo, Fo, picks, EXAMPLE["hole_radius_mm"] / 1000.0)
    Vo = shapes.add_noise(Vo, EXAMPLE["scan_noise_sigma_mm"] / 1000.0, seed)
    sv, sf = shapes.box((0.02, 0.02, 0.01), center=(Vo[:, 0].max() + 0.15, 0.0, zmin + 0.005))
    V2 = np.vstack([Vo, sv])
    F2 = np.vstack([Fo, sf + len(Vo)])
    return V2, F2, float(zmin)


def six_points(V, F, k=6):
    """Six well spread vertices of the upper three quarters (farthest-point order, deterministic)."""
    z0, z1 = V[:, 2].min(), V[:, 2].max()
    P = V[V[:, 2] > z0 + 0.25 * (z1 - z0)]
    sel = [int(np.argmax(P[:, 2]))]
    d = np.linalg.norm(P - P[sel[0]], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        sel.append(i)
        d = np.minimum(d, np.linalg.norm(P - P[i], axis=1))
    return P[sel]


def run_rock(name, Vm, Fm, idx, out: Path, part):
    t0 = time.perf_counter()
    rep = {"rock": name, "example_inputs": EXAMPLE}
    Vs, Fs, zmin_m = make_scan_copy(Vm, Fm, seed=idx)
    scan_path = out / "{}_scan_copy.{}".format(name, FORMATS[idx % 3])
    _write(scan_path, Vs, Fs)
    rep["working_copy"] = {"file": scan_path.name, "unit": "m", "made_from": "closed mesh, underside removed below "
                           "{:.0%} of the height, two holes, noise sigma {} mm, one speck".format(
                               EXAMPLE["unseen_underside_share"], EXAMPLE["scan_noise_sigma_mm"])}
    # S1a read, unit stated
    scan = read_scan(scan_path, unit="m")
    rep["read"] = scan.as_dict()
    rep["bbox"] = bbox_report(scan, EXAMPLE["plausible_extent_mm"])
    # S1b health
    h0 = health_report(scan.V, scan.F)
    rep["health_before"] = h0.as_dict()
    rep["health_before_summary"] = h0.summary()
    # S1c repair
    table = Plane((0.0, 0.0, zmin_m * 1000.0), (0.0, 0.0, 1.0))
    rr = repair(scan.V, scan.F, containment_tol_mm=EXAMPLE["containment_tol_mm"], merge_tol_mm=0.001, keep="largest",
                underside=table, fill_holes_up_to_mm=EXAMPLE["fill_holes_up_to_mm"])
    rep["repair"] = rr.as_dict()
    true_v = G.signed_volume(Vm * 1000.0, Fm)
    rep["repair"]["compare_with_the_closed_source_mesh"] = {
        "source_volume_mm3": true_v, "repaired_volume_mm3": rr.health["volume_mm3"],
        "difference_mm3": rr.health["volume_mm3"] - true_v,
        "note": "the source mesh is the rock before the scan damage was made; the repaired solid adds the unseen "
                "underside as a vertical wall and a flat cap, and flat hole fills"}
    loops = [L for L in G.boundary_loops(scan.F)]
    render.picture_repair(out / "{}_1_repair.png".format(name), (scan.V, scan.F), (rr.V, rr.F), rr.added_faces,
                          "{}: scan before and after repair".format(name), loops,
                          "Before: {}.\n\nAfter: watertight {}, volume {:.4g} dm3. Underside closed on the table "
                          "plane z = {:.1f} mm (EXAMPLE, the caller's). Containment: {} scan points checked, largest "
                          "distance outside the repaired solid {:.2g} mm (tolerance {} mm). Unseen volume added by "
                          "the underside closing {:.1f} dm3. The source mesh before the damage: {:.1f} dm3.".format(
                              h0.summary(), rr.health["watertight"], rr.health["volume_mm3"] / 1e6,
                              zmin_m * 1000, rr.containment["points_checked"],
                              rr.containment["max_signed_distance_mm"], EXAMPLE["containment_tol_mm"],
                              rr.underside["unseen_volume_added_mm3"] / 1e6, true_v / 1e6))
    # S1d registration from six synthetic point pairs
    th = math.radians(EXAMPLE["true_turn_deg"])
    Ttrue = np.eye(4)
    Ttrue[:3, :3] = G.rotation_about((0, 0, 1), th)
    Ttrue[:3, 3] = [EXAMPLE["true_shift_xy_mm"][0], EXAMPLE["true_shift_xy_mm"][1],
                    EXAMPLE["table_top_z_mm"] - zmin_m * 1000.0]
    A = six_points(rr.V, rr.F)
    rng = np.random.default_rng(100 + idx)
    B = G.transform_points(Ttrue, A) + rng.normal(0, EXAMPLE["measurement_noise_sigma_mm"], A.shape)
    reg = fit_point_pairs(A, B, EXAMPLE["max_residual_mm"], EXAMPLE["max_scale_error"], rock_points=rr.V,
                          max_predicted_error_mm=EXAMPLE["max_predicted_error_mm"],
                          pick_error_mm=EXAMPLE["measurement_noise_sigma_mm"])
    rep["registration"] = reg.as_dict()
    rep["registration"]["true_transform_error"] = {
        "max_point_error_mm": float(np.abs(reg.apply(rr.V) - G.transform_points(Ttrue, rr.V)).max())}
    # S1e stock
    st = ScannedStock.from_repair(rr, reg, uncertainty_mm=EXAMPLE["uncertainty_mm"], cell_mm=EXAMPLE["grid_cell_mm"],
                                  recess_mm=EXAMPLE["recess_mm"],
                                  label=name + " (uncertainty and recess are EXAMPLE values)")
    rep["stock"] = st.as_dict()
    ext = float(np.max(st.V.max(0) - st.V.min(0)))
    ex = float(render.nice(0.06 * ext / max(reg.max_mm, 1e-6)))      # the longest arrow about 6 % of the rock
    render.picture_registration(out / "{}_2_registration.png".format(name), st.V, st.F, reg.apply(A), B,
                                "{}: registration from six point pairs".format(name), ex,
                                "Rigid least-squares fit, no scale. RMS {:.2f} mm, max {:.2f} mm; implied scale "
                                "{:.5f}. Leave-one-out residuals (mm): {}. Points are synthetic: the true placement "
                                "plus noise sigma {} mm (EXAMPLE).".format(
                                    reg.rms_mm, reg.max_mm, reg.implied_scale,
                                    ", ".join("{:.2f}".format(x) for x in reg.loo_mm),
                                    EXAMPLE["measurement_noise_sigma_mm"]))
    # S2 fit: part scaled to the rock
    pv, pf = part
    rock_h = float(st.V[:, 2].max() - st.V[:, 2].min())
    scale = PART_HEIGHT_SHARE * rock_h / float(pv[:, 2].max() - pv[:, 2].min())
    P = (pv - pv.mean(0)) * scale
    rep["part"] = {"file": "python/tests/data/stl/twisted_column.stl", "scale": scale,
                   "rule": "height = {} of the rock's vertical extent".format(PART_HEIGHT_SHARE),
                   "extent_mm": (P.max(0) - P.min(0)).tolist()}
    inner = st.mesh("inner")
    fits = {}
    for mode in ("axis", "free"):
        r = fit_part(P, pf, st, allowance_mm=EXAMPLE["allowance_mm"], rotation=mode, axis=(0, 0, 1))
        d = r.as_dict()
        fits[mode] = d
        Vp = G.transform_points(r.placement, P)
        where = dict(r.where, margin_mm=r.least_margin_mm)
        label = "turns about vertical z only" if mode == "axis" else "free rotation"
        status = "fits" if r.ok else "DOES NOT FIT ({})".format(r.refusal["code"])
        render.picture_fit_sections(
            out / "{}_3_fit_{}_sections.png".format(name, mode), (st.V, st.F), inner, (Vp, pf), where,
            "{}: part inside the rock, {}: {}".format(name, label, status),
            "Least margin {:.1f} mm (true value in [{:.1f}, {:.1f}] mm), allowance {} mm and uncertainty {} mm "
            "(EXAMPLE values) already taken. Part scale {:.3f}. Search: {} rotations, {:.0f} s; verified exactly "
            "on {} surface points.".format(r.least_margin_mm, r.margin_lower_bound_mm, r.least_margin_mm,
                                            EXAMPLE["allowance_mm"], EXAMPLE["uncertainty_mm"], scale,
                                            r.search["rotations"], r.search["time_s"],
                                            r.verification["samples"]))
        # display mesh: the part refined, its margin measured exactly at every display vertex
        Pd, Fd = G.refine(P, pf, 0.02 * float(np.max(P.max(0) - P.min(0))))
        md = -(st.exact_sd(G.transform_points(r.placement, Pd)) + st.u) - EXAMPLE["allowance_mm"]
        render.picture_margin_map(out / "{}_4_margin_{}.png".format(name, mode), (Pd, Fd), md,
                                  "{}: margin map on the part, {}".format(name, label),
                                  "Per vertex: exact clearance to INNER (the scan shrunk by {} mm) minus the "
                                  "allowance {} mm. Least {:.1f} mm.".format(EXAMPLE["uncertainty_mm"],
                                                                            EXAMPLE["allowance_mm"],
                                                                            r.least_margin_mm), where)
    # the existing fit (scanblank.fit, up kept) on a blank made from the INNER mesh at SCANBLANK_CELL_MM (its search
    # field samples every grid node, so the fine stock grid would be slow), then checked exactly here
    t1 = time.perf_counter()
    Vi, Fi = inner
    b0 = scanblank.blank_from_mesh(Vi, Fi, SCANBLANK_CELL_MM)
    blank = scanblank.Blank(b0.stock, b0.stock.mesh()[0], b0.info)     # surface samples at the blank's own grid
    sb = scanblank.fit(P, blank, up=(0, 0, 1))
    v = verify_placement(P, pf, st, sb.T, EXAMPLE["allowance_mm"])
    fits["scanblank_fit_up_checked"] = {"blank_cell_mm": SCANBLANK_CELL_MM, "scanblank_margin_mm": sb.margin_mm,
                                        "scanblank_margin_after_allowance_mm": sb.margin_mm - EXAMPLE["allowance_mm"],
                                        "exact_least_margin_mm": v.least_margin_mm, "time_s": time.perf_counter() - t1,
                                        "evaluations": sb.evaluations}
    rep["fit"] = fits
    rep["time_s"] = time.perf_counter() - t0
    (out / "{}_report.json".format(name)).write_text(json.dumps(rep, indent=1, default=float))
    return rep


def summary_line(rep):
    h = rep["health_before"]
    rp = rep["repair"]
    f = rep["fit"]
    return {"rock": rep["rock"], "faces_read": rep["read"]["faces"], "health": rep["health_before_summary"],
            "loops": [round(L["length_mm"]) for L in h["loops"]],
            "repair_faces_added": rp["added_faces"], "volume_repaired_mm3": rp["health"]["volume_mm3"],
            "containment_max_mm": rp["containment"]["max_signed_distance_mm"],
            "containment_passed": rp["containment"]["passed"],
            "registration_rms_mm": rep["registration"]["rms_mm"], "registration_max_mm": rep["registration"]["max_mm"],
            "registration_predicted_max_mm": rep["registration"]["predicted_error"].get("max_mm"),
            "unseen_grid_mm3": rep["stock"]["volume_unseen_grid_mm3"],
            "fit": {m: {"ok": f[m]["ok"], "least_margin_mm": f[m]["least_margin_mm"],
                        "lower_bound_mm": f[m]["margin_lower_bound_mm"], "unseen": f[m]["unseen"],
                        "where_cell_mm": f[m]["where"]["cell_point_mm"], "remove_mm3": f[m]["volumes"]["remove_mm3"],
                        "rotations": f[m]["search"]["rotations"], "time_s": f[m]["search"]["time_s"]}
                    for m in ("axis", "free")},
            "scanblank_fit_up_checked": f["scanblank_fit_up_checked"], "part_scale": rep["part"]["scale"],
            "time_s": rep["time_s"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rocks", default="", help="folder of closed stone meshes (OBJ, metres)")
    ap.add_argument("--ids", nargs="*", default=["0000", "0010", "0100"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--copy-to", default="")
    ap.add_argument("--first-index", type=int, default=0, help="index of the first rock (sets the copy's file format)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rocks = []
    if a.rocks:
        for i in a.ids:
            V, F = read_obj_m(Path(a.rocks) / "{}.obj".format(i))
            rocks.append(("rock_{}".format(i), V, F))
        source = "dataset meshes {} from {}".format(a.ids, a.rocks)
    else:
        rocks = synthetic_rocks()
        source = "SYNTHETIC rocks (no dataset folder given)"
    part_path = HERE.parent / "python" / "tests" / "data" / "stl" / "twisted_column.stl"
    ps = read_scan(part_path, unit="mm")
    part = (ps.V, ps.F)
    lines = []
    for k, (name, V, F) in enumerate(rocks):
        print("rock", name, flush=True)
        rep = run_rock(name, V, F, k + a.first_index, out, part)
        lines.append(summary_line(rep))
        print(json.dumps(lines[-1], default=float)[:400], flush=True)
    tag = "_".join(a.ids) if a.rocks else "synthetic"
    (out / "summary_{}.json".format(tag)).write_text(json.dumps({"source": source, "rocks": lines}, indent=1,
                                                             default=float))
    if a.copy_to:
        dst = Path(a.copy_to)
        dst.mkdir(parents=True, exist_ok=True)
        for f in out.iterdir():
            if f.suffix in (".json", ".png"):
                shutil.copy2(f, dst / f.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
