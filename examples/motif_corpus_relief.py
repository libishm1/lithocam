# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Relief panels from the author's motif corpus (Zenodo, doi 10.5281/zenodo.19846595, CC BY 4.0), fetched at run time.

    python examples/motif_corpus_relief.py --fetch [--panel KEY] [--out DIR] [--simulate] [--stock]
    python examples/motif_corpus_relief.py --list

Nothing of the corpus is in this repository. --fetch reads one STL relief out of the corpus's ZIP archives on Zenodo
by HTTP range requests (lithocam.motifs; 50-130 MB per panel instead of the 1.6-6.7 GB archives) into the user cache
(%LOCALAPPDATA%/lithocam/data/motif_corpus on Windows, $XDG_CACHE_HOME/lithocam/motif_corpus or
~/.cache/lithocam/motif_corpus elsewhere) and checks its size, CRC-32 and SHA-256. The panel set is
lithocam.motifs.CATALOG.

Credit: relief meshes from Libish Murugesan (2026), "3D Mesh Corpus: Tamil Temple Bas-Relief Motifs", Zenodo,
doi 10.5281/zenodo.19846595, CC BY 4.0. They are Depth Anything 3 reconstructions from photographs: the depth is
relative, so the relief depth below (12 mm) is a design choice, not a survey.

Steps:
  1. the mesh is levelled (robust plane under the relief, as examples/temple_relief.py), the largest centred square of
     its plan is rastered to a height field (highest z per cell, holes filled from the nearest cells), normalised to
     0..RELIEF mm (0.5 / 99.9 percentiles) and saved as a height-field .npz in the cache (credit and licence inside);
  2. a studio station (UR10e by default) is written to --out with program "Relief": face the sawn top with lead-in
     and lead-out arcs (docs/EDGE_RULES.md), rough in z-levels, steep / shallow semi-finish, 5-axis surfacing. Feeds
     and speeds are EXAMPLE values, set explicitly;
  3. scan compare: the corpus mesh, put in the panel's frame by the same levelling and scaling, against the height
     field slab (lithocam.scanreg.compare): how far the planned part departs from the reconstruction (raster and
     clipping), reported in mm;
  --simulate expands the program on a coarse grid (stride 8, wide stepovers); --stock also cuts the voxel stock and
  compares the milled result with the design.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python" / "src"))
sys.path.insert(0, str(HERE))

WIDTH_MM, RELIEF_MM, BASE_MM, PX = 300.0, 12.0, 30.0, 256
STOCK_TOP = 2.0
QUICK = {"stride": 8, "rough_plane": 30.0, "steep_shallow": 15.0, "surfacing5": 15.0}


def build(stl, key, px=PX, width=WIDTH_MM, relief=RELIEF_MM, base=BASE_MM, inset=0.03):
    """Height field .npz of the panel in the cache, and the map of the mesh into the panel frame (for the compare)."""
    import temple_relief as TR
    from lithocam import motifs
    from lithocam.viz import read_stl
    t0 = time.perf_counter()
    T = np.asarray(read_stl(str(stl)), float).reshape(-1, 3, 3)
    V = T.reshape(-1, 3)
    lo, hi = V[:, :2].min(0), V[:, :2].max(0)
    n0 = 400
    c0 = float((hi - lo).max()) / (n0 - 1)
    nx0, ny0 = [int(v) for v in np.ceil((hi - lo) / c0) + 1]
    C0 = TR.fill_nearest(TR.raster_max(T, lo[0], lo[1], c0, nx0, ny0))
    yy, xx = np.mgrid[0:ny0, 0:nx0]
    a, b, _ = TR._plane(xx.ravel() * c0, yy.ravel() * c0, C0.ravel())
    R = TR._rot_to_z([-a, -b, 1.0])
    T = (T.reshape(-1, 3) @ R.T).reshape(-1, 3, 3)
    V = T.reshape(-1, 3)
    lo, hi = V[:, :2].min(0), V[:, :2].max(0)
    side = float(min(hi - lo)) * (1 - 2 * inset)
    cx, cy = (lo + hi) / 2
    n = 2 * px
    cell = side / n
    x0, y0 = cx - side / 2, cy - side / 2
    keep = ((T[:, :, 0].max(1) >= x0 - cell) & (T[:, :, 0].min(1) <= x0 + side + cell) &
            (T[:, :, 1].max(1) >= y0 - cell) & (T[:, :, 1].min(1) <= y0 + side + cell))
    raw = TR.raster_max(T[keep], x0, y0, cell, n, n)
    holes = float(np.mean(~np.isfinite(raw)))
    F = TR.fill_nearest(raw)
    yy, xx = np.mgrid[0:n, 0:n]
    rim = np.minimum(np.minimum(xx, n - 1 - xx), np.minimum(yy, n - 1 - yy)) < 0.06 * n
    pa, pb, pc = TR._plane(xx[rim] * cell, yy[rim] * cell, F[rim])
    L = (F - (pa * xx * cell + pb * yy * cell + pc)).reshape(px, 2, px, 2).mean(axis=(1, 3))
    zlo, zhi = np.percentile(L, [0.5, 99.9])
    h = np.clip((L - zlo) / (zhi - zlo), 0.0, 1.0)
    q = np.round(h * 65535).astype(np.uint16)
    meta = dict(width_mm=width, height_mm=width, relief_mm=relief, z_scale_mm=relief / 65535.0, base_mm=base,
                source=("{} ({} triangles): levelled, centred square {:.4f} mesh units inset {:.0%}, raster {}^2 max-z, "
                        "{:.2%} holes filled, 2 x 2 mean to {}^2, relief normalised to 0..{:g} mm (0.5 / 99.9 "
                        "percentiles), relative depth").format(motifs.CATALOG[key]["member"], len(V) // 3, side, inset,
                                                              n, holes, px, relief),
                credit=motifs.CREDIT, license=motifs.LICENSE)
    out = motifs.cache_dir() / (key + "_relief.npz")
    np.savez_compressed(str(out), heights=q, **{k: np.asarray(v) for k, v in meta.items()})
    s = width / side

    def to_panel(P):
        """Mesh points (levelled frame) -> panel mm, the same levelling, plane and normalisation (no clipping)."""
        u, v = P[:, 0] - x0, P[:, 1] - y0
        zl = P[:, 2] - (pa * u + pb * v + pc)
        return np.column_stack([u * s, v * s, base + (zl - zlo) / (zhi - zlo) * relief])
    print("height field {0} x {0} from {1}: holes {2:.2%}, {3:.1f} s -> {4}".format(
        px, Path(stl).name, holes, time.perf_counter() - t0, out))
    return out, T[keep], to_panel


def station(key, robot="ur10e"):
    import temple_relief as TR
    c = TR.CELLS[robot]
    flat = c["flat"]
    panel = "0,0,{:g},{:g}".format(WIDTH_MM, WIDTH_MM)
    top = BASE_MM + RELIEF_MM + STOCK_TOP
    steps = [
        {"kind": "comment", "params": {"text": "Motif corpus panel {} (Libish Murugesan 2026, Zenodo "
                                               "10.5281/zenodo.19846595, CC BY 4.0), {:g} x {:g} mm, relief {:g} mm"
                                               .format(key, WIDTH_MM, WIDTH_MM, RELIEF_MM)}, "label": ""},
        {"kind": "comment", "params": {"text": "Feeds and spindle speeds are EXAMPLE values"}, "label": ""},
        {"kind": "set_tool", "params": {"tool": flat}, "label": ""},
        {"kind": "movej", "params": {"joints": c["home"], "speed": 50.0}, "label": "Home"},
        {"kind": "setup", "params": {"stock_margin": 0.0, "yaw": 0.0, "tilt": 0.0}, "label": "Setup top"},
        {"kind": "face", "params": {"tool": flat, "depth": STOCK_TOP, "stepover": 0.0, "feed": c["flat_feed"][0],
                                    "rpm": c["flat_feed"][1], "clearance": 10.0, "lead_arc": 4.0},
         "label": "Face the sawn top, tangent lead-in and lead-out arcs (example feed)"},
        {"kind": "rough_plane", "params": {"tool": flat, "stepdown": 4.0, "stepover": c["rough_stepover"],
                                           "allowance": 1.0, "feed": c["rough_feed"][0], "rpm": c["rough_feed"][1],
                                           "clearance": 10.0},
         "label": "Rough z-levels, 1 mm allowance (example feed)"},
        {"kind": "steep_shallow", "params": {"tool": "B8", "threshold_deg": 40.0, "overlap": 1.0, "stepover": 2.0,
                                             "allowance": 0.2, "feed": 1500.0, "rpm": 10000.0, "clearance": 10.0,
                                             "boundary": panel}, "label": "Semi-finish B8 (example feed)"},
        {"kind": "surfacing5", "params": {"tool": "B6", "stepover": 1.5, "lead": 15.0, "max_tilt": 30.0,
                                          "tolerance": 0.02, "feed": 1200.0, "rpm": 12000.0, "clearance": 10.0,
                                          "boundary": panel}, "label": "Finish B6 5-axis, lead 15 deg (example feed)"},
        {"kind": "movej", "params": {"joints": c["home"], "speed": 50.0}, "label": "Home"},
    ]
    return {"robot": robot, "work_xyz": c["work"], "work_rpy": [0.0, 0.0, 0.0],
            "part_path": "${LITHOCAM_DATA}/motif_corpus/" + key + "_relief.npz",
            "stock": {"xmin": 0.0, "xmax": WIDTH_MM, "ymin": 0.0, "ymax": WIDTH_MM, "zmin": 0.0, "zmax": top},
            "tool_library": "motif_relief_tools.csv", "tool_length": 0.0, "spindle": None, "material": "granite",
            "robot_factor": 1.0, "ruled_path": "", "turntable": None, "programs": [{"name": "Relief", "steps": steps}]}


def scan_compare(mesh_tris, to_panel, npz, n=60000):
    """Corpus mesh (in the panel frame) against the planned part: deviation statistics in mm."""
    from lithocam import scanreg
    from lithocam.studio import cam
    V = mesh_tris.reshape(-1, 3)
    rng = np.random.default_rng(0)
    P = to_panel(V[rng.choice(len(V), min(n, len(V)), replace=False)])
    inside = (P[:, 0] > 0) & (P[:, 0] < WIDTH_MM) & (P[:, 1] > 0) & (P[:, 1] < WIDTH_MM)
    scan = scanreg.cloud_surface(P[inside], name="corpus mesh", viewpoint=[WIDTH_MM / 2, WIDTH_MM / 2, 1e4])
    design = scanreg.mesh_surface(cam.load_part(npz, stride=2), name="height field part")
    r = scanreg.public(scanreg.compare(scan, design, tolerance=0.5, cover=3.0))
    return r


def main():
    from lithocam import motifs
    ap = argparse.ArgumentParser(description="Relief panels from the motif corpus (fetched at run time).")
    ap.add_argument("--list", action="store_true", help="list the panels of the catalogue")
    ap.add_argument("--fetch", action="store_true", help="download the panel into the user cache (once)")
    ap.add_argument("--panel", default="kalamangalam_121101", help="catalogue key")
    ap.add_argument("--out", default="", help="folder for the station and the report (default: the cache)")
    ap.add_argument("--robot", default="ur10e", help="ur10e or kr120")
    ap.add_argument("--simulate", action="store_true", help="expand the program on the coarse check grid")
    ap.add_argument("--stock", action="store_true", help="also cut the voxel stock and compare milled vs design")
    a = ap.parse_args()
    if a.list:
        for k, e in motifs.CATALOG.items():
            print(k, e["member"], "{:.0f} MB".format(e["size"] / 1e6), e["site"])
        return
    if not a.fetch:
        ap.error("give --fetch (the corpus is downloaded into the user cache, never into the repository)")
    t0 = time.perf_counter()
    stl = motifs.fetch(a.panel, progress=None)
    print("panel {} in the cache: {} (checked, {:.0f} s); {}".format(a.panel, stl, time.perf_counter() - t0,
                                                                     motifs.CREDIT))
    npz, mesh, to_panel = build(stl, a.panel)
    out = Path(a.out) if a.out else motifs.cache_dir()
    out.mkdir(parents=True, exist_ok=True)
    import temple_relief as TR
    (out / "motif_relief_tools.csv").write_text(TR.TOOLS_CSV, encoding="utf-8")
    st = station(a.panel, a.robot)
    path = out / "motif_{}_{}.lcs.json".format(a.panel, a.robot)
    path.write_text(TR.station_json(st), encoding="utf-8")
    print("wrote", path)
    rep = {"panel": a.panel, "credit": motifs.CREDIT, "scan_compare": scan_compare(mesh, to_panel, npz)}
    c = rep["scan_compare"]
    print("scan compare (corpus mesh vs planned part, mm): {}".format(json.dumps(c, default=float)[:600]))
    if a.simulate or a.stock:
        from lithocam.studio import api, process, stone_ops
        s = api.Session.open(path)
        s.load_part(s.station.part_path, keep_stock=True, stride=QUICK["stride"])
        p = s.program("Relief")
        for i, step in enumerate(p.list()):
            if step["kind"] in QUICK:
                p.set(i, stepover=QUICK[step["kind"]])
        t1 = time.perf_counter()
        res = s.simulate("Relief")
        print("{} Relief (coarse check grid): {} ({:.1f} s)".format(a.robot, res.summary(), time.perf_counter() - t1))
        print("lead arcs on the face step:", stone_ops.REPORTS.get("face"))
        est = s.estimate("Relief")
        print("time estimate (blended .. stop-and-go): {:.0f} .. {:.0f} s; untimed: {}".format(
            est["seconds"], est["seconds_stop_go"], "; ".join(est["untimed"]) or "-"))
        rep.update(simulate=res.summary(), lead_arcs=stone_ops.REPORTS.get("face"), estimate=est)
        if a.stock:
            run = process.simulate_stock(s.station, s.robot, res.expansion, s._tool_map(), cell_mm=3.0, snapshots=2)
            print("stock removed {:.2f} of {:.2f} dm3".format(run.total_removed / 1e6, run.initial_volume / 1e6))
            s.milled_from_stock("Relief", cell_mm=3.0)
            rep["milled_vs_design"] = s.compare("milled", "design", tolerance=1.0)
            print("milled vs design (mm):", json.dumps(rep["milled_vs_design"], default=float)[:600])
    (out / "motif_{}_report.json".format(a.panel)).write_text(json.dumps(rep, indent=1, default=float),
                                                               encoding="utf-8")
    print("wrote", out / "motif_{}_report.json".format(a.panel))


if __name__ == "__main__":
    main()
