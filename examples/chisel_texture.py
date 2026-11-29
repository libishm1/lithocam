# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Point-chisel texture on a stone slab with a pneumatic chisel on the robot (lithocam.chisel, studio step chisel).

    python examples/chisel_texture.py [--robots ur10e,kr120] [--cell 1.0] [--out DIR] [--no-post]

The slab is 400 x 300 x 60 mm (a flat top). The chisel step lays staggered rows of strokes over the top (rows 10 mm
apart, strokes 20 mm long with 6 mm gaps, along the work y axis), maps them on the surface through the conformal
map, and drives a point chisel at a 30 deg attack angle 2 mm below the surface. Chisel size, attack angle, depth,
stroke pattern and feed are EXAMPLE values (no sourced chiselling data exists in lithocam); forces are not computed.

For each robot the program is expanded (numpy IK), posted (URScript, KRL) with the joint read-back check, and the
voxel stock is cut stroke by stroke along the solved robot poses (lithocam.studio.process.simulate_stock with the
chisel model). Printed: strokes, removed volume (robot-pose simulation and the planned geometry), unreachable
samples, read-back. Renders of the stock at four moments go to --out.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python" / "src"))

OUT = HERE / "out" / "drawing_chisel"          # default for --out; examples/out*/ is gitignored
SIZE = (400.0, 300.0, 60.0)
CELLS = {"ur10e": dict(work=[0.50, -0.15, 0.0], home=[0.0, -90.0, 90.0, -90.0, -90.0, 0.0],
                       effector="ur10e_chisel_example"),
         "kr120": dict(work=[1.20, -0.15, 0.7], home=[0.0, -90.0, 90.0, 0.0, 28.6, 0.0],
                       effector="kr120_chisel_example")}
SUFFIX = {"urscript": ".script", "krl": ".src", "rapid": ".mod"}
STEP = dict(chisel_type="point", stroke_length=20.0, spacing=10.0, gap=6.0, direction_deg=90.0, stagger=True,
            attack_deg=30.0, depth=2.0, lift=5.0, step=1.0, region="40,30,360,270", feed=600.0)   # EXAMPLE values


def slab_stl(path: Path):
    from lithocam.studio import cam
    tris = cam.heightfield_tris(np.zeros((31, 41)), SIZE[0], SIZE[1], SIZE[2])
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["v"] = tris
    with open(path, "wb") as f:
        f.write(b"lithocam slab".ljust(80, b" "))
        f.write(np.uint32(len(tris)).tobytes())
        f.write(rec.tobytes())
    return path


def session(robot, part):
    from lithocam.studio import api, draw_ops
    from lithocam.studio.core import lc
    c = CELLS[robot]
    s = api.Session(robot=robot)
    s.load_part(part, stock_margin=0.0)
    s.set_work_frame(c["work"])
    s._tool_map()["CHP"] = draw_ops.chisel_tool(lc, "CHP", "point", stickout=120.0)
    s.station.spindle = c["effector"]
    p = s.program("Chisel")
    p.add("comment", text="Point-chisel texture; chisel, attack angle, depth, pattern and feed are EXAMPLE values")
    p.add("set_tool", tool="CHP")
    p.add("movej", joints=c["home"], speed=50.0)
    p.add("chisel", tool="CHP", **STEP)
    p.add("movej", joints=c["home"], speed=50.0)
    return s


def planned_removal(s):
    """The planned strokes cut on a box stock directly (no robot): the geometric reference."""
    from lithocam import chisel as CH
    from lithocam.sdfstock import SdfStock
    from lithocam.studio import draw_ops
    m = draw_ops.surface_map(s.part[0], STEP["region"], 30.0)
    lo, hi = m.uv.min(0), m.uv.max(0)
    strokes, _ = CH.strokes_on_map(m, (lo[0], lo[1], hi[0], hi[1]), STEP["stroke_length"], STEP["spacing"],
                                   STEP["gap"], STEP["direction_deg"], True, STEP["attack_deg"], STEP["depth"], 1.0)
    st = SdfStock.from_box([0, 0, 0], list(SIZE), 1.0)
    return CH.simulate(st, strokes, CH.example_spec("point")), len(strokes)


def render(robot, run, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(13, 10))
    picks = np.linspace(0, len(run.frames) - 1, 4).astype(int)
    for ax, k in zip(axs.ravel(), picks):
        idx, V, F = run.frames[k]
        top = V[:, 2] > SIZE[2] - 6.0
        sc = ax.scatter(V[top, 0], V[top, 1], c=V[top, 2], s=0.5, cmap="copper", vmin=SIZE[2] - 3.0, vmax=SIZE[2])
        ax.set_aspect("equal")
        ax.set_xlim(0, SIZE[0])
        ax.set_ylim(0, SIZE[1])
        ax.set_title("{}: stock after sample {} ({:.0f} mm3 removed)".format(
            robot, idx, run.initial_volume - run.frame_volumes[k]))
    fig.colorbar(sc, ax=axs, shrink=0.6, label="top z, mm")
    p = out / "chisel_texture_{}_frames.png".format(robot)
    fig.savefig(p, dpi=100)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description="Point-chisel texture on a slab.")
    ap.add_argument("--robots", default="ur10e,kr120")
    ap.add_argument("--cell", type=float, default=1.0, help="stock voxel, mm")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-post", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    part = slab_stl(out / "chisel_slab.stl")
    from lithocam.studio import draw_ops, process, program
    summary = {}
    t0 = time.perf_counter()
    for robot in [r.strip() for r in a.robots.split(",") if r.strip()]:
        t1 = time.perf_counter()
        s = session(robot, part)
        res = s.simulate("Chisel")
        print("{}: {} ({:.1f} s)".format(robot, res.summary(), time.perf_counter() - t1))
        for msg in res.messages:
            print("   ", msg)
        rep = dict(draw_ops.REPORTS["chisel"])
        print("   report chisel:", json.dumps(rep))
        t2 = time.perf_counter()
        run = process.simulate_stock(s.station, s.robot, res.expansion, s._tool_map(), cell_mm=a.cell, snapshots=8)
        print("   stock: removed {:.0f} mm3 in {} cuts ({:.1f} s)".format(run.total_removed, len(run.steps),
                                                                        time.perf_counter() - t2))
        for msg in run.messages:
            print("   ", msg)
        geo, n = planned_removal(s)
        print("   planned geometry: {} strokes remove {:.0f} mm3 ({:.1f} mm3 per stroke); robot-pose simulation "
              "{:.0f} mm3 ({:+.1f} %)".format(n, geo, geo / max(n, 1), run.total_removed,
                                             100 * (run.total_removed - geo) / max(geo, 1e-9)))
        posted = None
        if not a.no_post:
            dial = program.ROBOTS[robot][2]
            path = out / ("chisel_texture_{}{}".format(robot, SUFFIX.get(dial, ".txt")))
            try:
                txt = s.post("Chisel", path=path, collisions=False, allow_no_collisions=True)
                posted = {"file": str(path), "lines": len(txt.splitlines()), "readback": "ok"}
            except Exception as e:     # noqa: BLE001
                posted = {"error": str(e)}
            print("   post:", posted)
        f = render(robot, run, out)
        print("   render:", f)
        summary[robot] = {"result": res.summary(), "unreachable": res.unreachable, "report": rep,
                          "removed_mm3": run.total_removed, "planned_mm3": geo, "strokes": n, "post": posted}
    (out / "chisel_texture_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print("total {:.1f} s".format(time.perf_counter() - t0))


if __name__ == "__main__":
    main()
