# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Pellet extrusion on a UR10e by both routes:

  (a) slicer G-code to robot motion: the .gcode or .gcode.3mf of a desktop slicer (--gcode; arcs read exactly; the
      layers --layers), the bead from the file's E and filament, the barrel temperature from the file's profile;
  (b) lithocam's own slicer: a 120 mm tower in planar layers (2 perimeters, honeycomb infill) and a twisted vase in
      spiral mode.

    python examples/print_pellet_ur10e.py --out OUT [--gcode FILE] [--layers 0,4] [--temperature C] [--frames 20]

The pellet extruder is an example size (6 kg, 4 mm nozzle; studio/spindles.py) and its cell I/O an example
(examples/data/print_ur10e_pellet_io.json: analog flow). Route (b) needs the barrel temperature from you
(--temperature): lithocam has no sourced value for a thermoplastic. The print speed (30 mm/s) and the layer height
(2 mm) are example process settings.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from lithocam.printing import geom, gcode, render  # noqa: E402
from lithocam.studio import api  # noqa: E402

HERE = Path(__file__).resolve().parent


def session():
    s = api.Session("ur10e")
    s.station.spindle = "ur10e_pellet_extruder"
    s.station.cell_io = str(HERE / "data" / "print_ur10e_pellet_io.json")
    s.station.rapid_speed = 150.0
    s.set_work_frame([0.65, 0.0, -0.05])
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="print_out/pellet_ur10e")
    ap.add_argument("--gcode", default="")
    ap.add_argument("--layers", default="0,4")
    ap.add_argument("--temperature", type=float, default=0.0, help="barrel temperature, deg C (route b)")
    ap.add_argument("--source", default="", help="where the temperature comes from")
    ap.add_argument("--frames", type=int, default=20)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    if a.gcode:
        report["arc_check"] = gcode.arc_loss(a.gcode)
        s = session()
        s.program("Import").add("print_gcode", path=str(Path(a.gcode).resolve()), layers=a.layers, material="plastic",
                                nozzle=0.4, width=0.42, height=0.2, speed_factor=0.5, check_samples=30, z_hop=0.4)
        report["import"] = render.save_run(s, "Import", out, "gcode_import", a.frames, "slicer G-code on UR10e")
    temp = dict(temperature=a.temperature, material_source=a.source or "user input") if a.temperature else {}
    tower = out / "tower.stl"
    geom.write_stl(tower, geom.cylinder_mesh(60.0, 60.0, 64))
    s = session()
    s.load_part(str(tower))
    s.program("Tower").add("print_planar", material="plastic", height=2.0, speed=30.0, perimeters=2,
                           infill="honeycomb", infill_spacing=15.0, seam="back", **temp)
    report["planar"] = render.save_run(s, "Tower", out, "tower_planar", a.frames, "planar tower, pellet UR10e")
    vase = out / "vase.stl"
    geom.write_stl(vase, geom.cylinder_mesh(60.0, 120.0, 72, radius_top=45.0, twist_deg=60.0, rings=24))
    s = session()
    s.load_part(str(vase))
    s.program("Vase").add("print_spiral", material="plastic", height=2.0, speed=30.0, **temp)
    report["spiral"] = render.save_run(s, "Vase", out, "vase_spiral", a.frames, "spiral vase, pellet UR10e")
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    for k, v in report.items():
        if k == "arc_check":
            print("arc check (extruding mm): " + ", ".join("{} {:.4g}".format(x, y) for x, y in v.items()))
            continue
        st = v["steps"][0] if v["steps"] else {}
        print("{}: ok {}, errors {}, unreachable {}, layers {}, print {:.0f} mm, {:.1f} min, post {}".format(
            k, v["ok"], len(v["errors"]), v["unreachable"], st.get("layers"), st.get("print_mm", 0),
            st.get("total_s", 0) / 60, v.get("post")))
        if st.get("deposit"):
            print("   ", st["deposit"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
