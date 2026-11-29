# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Small concrete printing on a UR10e: an EXAMPLE cylinder (an A-axis .ngc) on the robot, plus the
same wall from lithocam's own slicer (planar and spiral), with per-layer buildability from the mix's sourced prior,
and a trimming pass in the green state (a wire level cut and a ball-end skim of a 12-layer wall, print_trim).

    python examples/print_concrete_ur10e.py --out OUT [--ngc cylinder_example.ngc.txt] [--kit KIT_DIR] [--frames 24]

The .ngc is not shipped. Without --ngc the example prints the equivalent wall from a mesh (a 32-gon of R = 200 mm,
36 layers of 20 mm, an example size). Scale 1:1: the UR10e reaches the whole 720 mm wall from a
work frame 0.55 m in front of the base and 0.35 m below it (the robot on a pedestal).

EXAMPLE parameters, not from any paper: mix `default` on its prior (wolfs_mortar, not measured), bead 55 x 20 mm
(rectangle), 50 mm nozzle, 50 mm/s, linear build-up (Roussel 2006).
The nozzle head is an example size; the pump and hose stay off the robot (the hose drag is not modelled).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from lithocam.printing import geom, gcode, render  # noqa: E402
from lithocam.studio import api  # noqa: E402

HERE = Path(__file__).resolve().parent
COMMON = dict(material="concrete", mix="default", build_up="linear", nozzle=50.0, width=55.0, height=20.0,
              bead_shape="rectangle", hose_bore=50.0, check_samples=40)


def session():
    s = api.Session("ur10e")
    s.station.spindle = "ur10e_concrete_nozzle"
    s.station.cell_io = str(HERE / "data" / "print_ur10e_concrete_io.json")
    s.station.rapid_speed = 100.0
    s.set_work_frame([0.55, 0.0, -0.35])
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="print_out/concrete_ur10e")
    ap.add_argument("--ngc", default="")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--kit", default="", help="an external simulation kit folder (its FE check runs out of process)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    if a.ngc:
        tp = gcode.parse(a.ngc)
        report["ngc"] = tp.summary()
        s = session()
        s.program("Import").add("print_gcode", path=str(Path(a.ngc).resolve()), **COMMON)
        report["import"] = render.save_run(s, "Import", out, "cylinder_example_import", a.frames,
                                           "cylinder_example.ngc on UR10e (concrete default mix)")
    # the same wall from the own slicer: a 32-gon of R 200 mm (centre line), 720 mm high
    stl = out / "cylinder_example_wall.stl"
    geom.write_stl(stl, geom.cylinder_mesh(200.0 + 55.0 / 2, 720.0, 32))
    for kind in ("print_planar", "print_spiral"):
        s = session()
        s.load_part(str(stl))
        extra = dict(perimeters=1, infill="none") if kind == "print_planar" else {}
        s.program("Own").add(kind, speed=50.0, **COMMON, **extra)
        report[kind] = render.save_run(s, "Own", out, "cylinder_example_" + kind.split("_")[1], a.frames,
                                       "own slicer {} on UR10e (concrete default mix)".format(kind))
    # trimming pass in the green state (simulation only; docs/PRINTING.md, "Trimming after printing"): a 12-layer
    # wall that stands on the prior, then a wire level cut of the top layer 10 min after the print and a ball-end skim
    # of the outer face 20 min after it. The wire tension, tool length and force limit are example values; set the
    # strength law, setting time and viscosity from your mix data (docs/PRINTING.md).
    from lithocam.studio import trim_ops
    short = out / "wall_12_layers.stl"
    geom.write_stl(short, geom.cylinder_mesh(200.0 + 55.0 / 2, 12 * 20.0, 32))
    for name, trim in (("trim_wire", dict(tool="wire", cure_min=10.0, wire_tension=1500.0, wire_sag_tol=1.0, wire_d=1.0,
                                          tcp_z=250.0)),
                       ("trim_ball", dict(tool="ball", cure_min=20.0, ball_d=10.0, depth=3.0, rpm=0.0, F_max=20.0,
                                          tcp_z=200.0, z_from=96.0))):
        s = session()
        s.load_part(str(short))
        s.program("Trim").add("print_spiral", speed=50.0, **COMMON)
        s.program("Trim").add("print_trim", **trim)
        r = s.simulate("Trim")
        tr = [x.summary() for x in trim_ops.results(r.expansion)]
        report[name] = {"ok": r.ok, "errors": r.errors, "trim": tr,
                        "messages": [m for m in r.messages if "trim" in m or "window" in m]}
        for x in tr:
            print("{}: ok {}, {}, window {} min after the print, removed {:.0f} cm3".format(
                name, r.ok, x["status"], x["window_after_print_end_min"], x["removed_cm3"]))
    if a.kit:     # the kit's FE (scikit-fem) runs out of process when the kit and scikit-fem exist
        from lithocam.printing import buildability
        report["fe_kit"] = buildability.fe_out_of_process(a.kit, a.ngc, timeout_s=300)
        print("kit FE check:", report["fe_kit"])
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    for k, v in report.items():
        if k in ("fe_kit", "trim_wire", "trim_ball"):
            continue
        if k == "ngc":
            print("ngc:", {x: v[x] for x in ("layers", "layer_height_mm", "extrude_mm", "time_s", "issues")})
            continue
        st = v["steps"][0] if v["steps"] else {}
        print("{}: ok {}, unreachable {}, layers {}, print {:.0f} mm, {:.1f} min, post {}".format(
            k, v["ok"], v["unreachable"], st.get("layers"), st.get("print_mm", 0), st.get("total_s", 0) / 60,
            v.get("post")))
        for b in (v.get("buildability") or {}).values():
            print("   ", b["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
