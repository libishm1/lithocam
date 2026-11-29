# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Pen drawing on the padma relief (examples/data/padma_relief.npz) through lithocam's conformal map.

    python examples/draw_on_relief.py [--robots ur10e,kr120] [--stride 4] [--out DIR] [--no-post]

The relief's upward faces are mapped to the plane by LSCM (lithocam.conformal: the C++ core when the module has it,
else the numpy mirror). Three pen steps run on the surface, the pen axis along the surface normal:
  * draw_image: 1500 stipple dots (weighted Voronoi, Secord 2002) of the relief's own slope image, 360 mm wide;
  * draw_text:  "PADMA" in the Hershey Simplex font, 30 mm cap height, along the lower border;
  * dots_conformal: dots 15 mm apart in 3D over the whole panel, the map's area change divided out.
Pen numbers are EXAMPLE values: press 1 mm (spring-loaded pen), pen-up 5 mm, feed 3000 mm/min (no sourced drawing
feed exists). The program is expanded for each robot (numpy IK), posted (URScript, KRL) with the joint read-back
check, and the numbers are printed: dots placed against requested, the 3D spacing of the even dots with and without
the area correction, the map's distortion, strokes, unreachable samples. Renders go to --out.

The relief: Libish Murugesan's Depth Anything 3 reconstruction of a Thanjavur pillar panel (see temple_relief.py),
600 x 600 mm, 25 mm relief on a 35 mm base.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python" / "src"))

NPZ = HERE / "data" / "padma_relief.npz"
OUT = HERE / "out" / "drawing_chisel"          # default for --out; examples/out*/ is gitignored
CELLS = {"ur10e": dict(work=[0.40, -0.30, 0.0], home=[0.0, -90.0, 90.0, -90.0, -90.0, 0.0], pen="ur10e_pen_example"),
         "kr120": dict(work=[1.10, -0.30, 0.7], home=[0.0, -90.0, 90.0, 0.0, 28.6, 0.0], pen="kr120_pen_example")}
SUFFIX = {"urscript": ".script", "krl": ".src", "rapid": ".mod"}
FEED = 3000.0          # mm/min, EXAMPLE
PEN = dict(press=1.0, lift=5.0, step=1.5, feed=FEED)
PANEL = "20,20,580,580"   # mm: the relief inside its sawn border
DOT_SPACING = 15.0        # mm in 3D


def session(robot, stride):
    from lithocam.studio import api, draw_ops
    from lithocam.studio.core import lc
    c = CELLS[robot]
    s = api.Session(robot=robot)
    s.load_part(NPZ, stock_margin=0.0, stride=stride)
    s.set_work_frame(c["work"])
    s._tool_map()["PEN1"] = draw_ops.pen_tool(lc, "PEN1", line_width=0.5, stickout=60.0)
    s.station.spindle = c["pen"]
    p = s.program("Draw")
    p.add("comment", text="Pen drawing on the padma relief; press, lift and feed are EXAMPLE values")
    p.add("set_tool", tool="PEN1")
    p.add("movej", joints=c["home"], speed=50.0)
    p.add("draw_image", tool="PEN1", image=str(NPZ), mode="stipple", dots=1500, iterations=30, width=360.0,
          x="300", y="320", region="20,20,580,580", **PEN)
    p.add("draw_text", tool="PEN1", text="PADMA", height_mm=30.0, x="300", y="70", region="20,20,580,580", **PEN)
    p.add("dots_conformal", tool="PEN1", spacing=DOT_SPACING, region=PANEL, **PEN)
    p.add("movej", joints=c["home"], speed=50.0)
    return s


def even_dots_comparison(stride):
    """The dots_conformal pattern with and without the area correction (numbers only, no robot moves): 3D
    nearest-neighbour statistics away from the border, and on the faces the map stretches most (scale > 1.08)."""
    from lithocam.drawing import surface as DS
    from lithocam.studio import cam, draw_ops
    tris = cam.load_part(NPZ, stride=stride)
    m = draw_ops.surface_map(tris, PANEL, 80.0)
    out = {}
    for corr in (True, False):
        r = DS.dots_on_surface(m, DOT_SPACING, corrected=corr, iterations=40, seed=0)
        X = r["X"]
        inner = np.all((X[:, :2] > 40) & (X[:, :2] < 560), axis=1)
        f, _ = m.locate(r["uv"])
        stretched = m.scale[f] > 1.08
        out["corrected" if corr else "uncorrected"] = dict(
            DS.dot_spacing_stats(X, inner), requested=r["requested"], placed=r["placed"],
            stretched=DS.dot_spacing_stats(X, stretched))
    return out, m


def render(robot, s, res, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lithocam.studio import draw_ops
    tris = s.part[0]
    cm = draw_ops.surface_map(tris, "20,20,580,580", 80.0)
    feeds, dots = [], []
    for ex in [res.expansion]:
        for sg in ex.segments:
            if not len(sg.tcp):
                continue
            Wi = np.linalg.inv(s.station.work_frame())
            P = (Wi[:3, :3] @ np.asarray(sg.tcp).T).T + Wi[:3, 3]
            P *= 1000.0
            f = np.asarray(sg.feed, bool)
            feeds.append((P, f))
    fig, ax = plt.subplots(1, 2, figsize=(14, 7))
    V = cm.V
    ax[0].tricontourf(V[:, 0], V[:, 1], cm.F, V[:, 2], 30, cmap="Greys_r")
    for P, f in feeds:
        idx = np.nonzero(f)[0]
        if len(idx):
            run = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
            for r in run:
                if len(r) == 1:
                    ax[0].plot(P[r, 0], P[r, 1], ".", ms=1.5, color="#c92a2a")
                else:
                    ax[0].plot(P[r, 0], P[r, 1], "-", lw=0.6, color="#1c3d8f")
    ax[0].set_aspect("equal")
    ax[0].set_title("{}: pen-down samples (TCP from the joint solutions), plan".format(robot))
    sc = cm.scale
    tpc = ax[1].tripcolor(cm.uv[:, 0], cm.uv[:, 1], cm.F, facecolors=sc, cmap="viridis")
    fig.colorbar(tpc, ax=ax[1], shrink=0.8, label="3D length per uv length")
    ax[1].set_aspect("equal")
    ax[1].set_title("LSCM uv of the relief, local scale (angle distortion mean {:.4f})".format(
        cm.dist["angle_mean"]))
    fig.tight_layout()
    p1 = out / "draw_on_relief_{}_plan.png".format(robot)
    fig.savefig(p1, dpi=110)
    plt.close(fig)
    # robot frames: link origins at four samples of the drawing
    from lithocam.studio import program
    r = s.robot
    q = res.expansion.joints()
    k = np.linspace(0, len(q) - 1, 4).astype(int)
    fig = plt.figure(figsize=(12, 9))
    W = s.station.work_frame()
    for j, kk in enumerate(k):
        a3 = fig.add_subplot(2, 2, j + 1, projection="3d")
        Ts = r.link_transforms(q[kk])
        O = np.array([T[:3, 3] for T in Ts.values()])
        a3.plot(O[:, 0], O[:, 1], O[:, 2], "-o", color="#495057", ms=3)
        tcp = r.tcp(q[kk])[:3, 3]
        a3.plot([tcp[0]], [tcp[1]], [tcp[2]], "o", color="#c92a2a")
        sub = cm.V[::7] / 1000.0
        G = (W[:3, :3] @ sub.T).T + W[:3, 3]
        a3.scatter(G[:, 0], G[:, 1], G[:, 2], s=0.2, c=G[:, 2], cmap="Greys_r")
        a3.set_title("sample {} of {}".format(kk, len(q)))
        a3.set_box_aspect((1, 1, 0.6))
    fig.tight_layout()
    p2 = out / "draw_on_relief_{}_frames.png".format(robot)
    fig.savefig(p2, dpi=100)
    plt.close(fig)
    return [p1, p2]


def main():
    ap = argparse.ArgumentParser(description="Pen drawing on the padma relief through the conformal map.")
    ap.add_argument("--robots", default="ur10e,kr120")
    ap.add_argument("--stride", type=int, default=4, help="height-field stride of the part (4 = 128 x 128 grid)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-post", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from lithocam import conformal
    from lithocam.studio import draw_ops, program
    print("LSCM backend:", "C++ core" if conformal.core_lscm() is not None else "numpy (module not rebuilt yet)")
    summary = {}
    t0 = time.perf_counter()
    cmp_, m = even_dots_comparison(a.stride)
    print("map of the panel: {}".format(m.summary()))

    def rnd(d):
        return {k: (round(v, 3) if isinstance(v, float) else rnd(v) if isinstance(v, dict) else v)
                for k, v in d.items()}
    for k, v in cmp_.items():
        print("even dots {} ({:g} mm): {}".format(k, DOT_SPACING, rnd(v)))
    summary["even_dots"] = cmp_
    for robot in [r.strip() for r in a.robots.split(",") if r.strip()]:
        t1 = time.perf_counter()
        s = session(robot, a.stride)
        res = s.simulate("Draw")
        t_sim = time.perf_counter() - t1
        print("{}: {} ({:.1f} s)".format(robot, res.summary(), t_sim))
        for msg in res.messages:
            print("   ", msg)
        rep = {k: v for k, v in draw_ops.REPORTS.items() if k in ("draw_image", "draw_text", "dots_conformal")}
        for k, v in rep.items():
            print("   report {}: {}".format(k, json.dumps({kk: vv for kk, vv in v.items() if kk != "notes"})))
        posted = None
        if not a.no_post:
            dial = program.ROBOTS[robot][2]
            path = out / ("draw_on_relief_{}{}".format(robot, SUFFIX.get(dial, ".txt")))
            try:
                txt = s.post("Draw", path=path, collisions=False, allow_no_collisions=True)
                posted = {"file": str(path), "lines": len(txt.splitlines()), "readback": "ok"}
            except Exception as e:     # noqa: BLE001 - report and continue with the next robot
                posted = {"error": str(e)}
            print("   post:", posted)
        files = render(robot, s, res, out)
        print("   renders:", ", ".join(str(f) for f in files))
        summary[robot] = {"result": res.summary(), "unreachable": res.unreachable, "reports": rep,
                          "post": posted, "seconds": round(t_sim, 1)}
    (out / "draw_on_relief_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print("total {:.1f} s; summary in {}".format(time.perf_counter() - t0, out / "draw_on_relief_summary.json"))


if __name__ == "__main__":
    main()
