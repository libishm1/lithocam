# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Large clay pieces on industrial robots:

  KUKA KR120 R2500 PRO: a 400 mm twisted vessel in spiral (vase) mode, earth/cob, on the turntable as the print bed;
      the clay screw is a coordinated external axis E2 (examples/data/print_kr120_clay_io.json). The wall check
      uses the sourced cob rows (Wu et al. 2024: fresh yield stress, density; the measured buildable height is
      printed beside the prediction).
  ABB IRB 6700-200/2.60: a 300 mm clay dome with curved top layers and a tilted nozzle (print_nonplanar); analog
      flow in volts (examples/data/print_irb6700_clay_io.json). Ceramic clay has no sourced yield stress here, so
      the wall check is reported as skipped.

    python examples/print_clay_kr120.py --out OUT [--frames 20] [--only kr120|irb6700]

The extruders are example sizes (35 kg, 10 mm nozzle; studio/spindles.py); the bead (10 x 5 mm) and the speeds are
example process settings except the cob speed, 50 mm/s, the speed Gomaa et al. 2021 used for their geometries.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from lithocam.printing import geom, render  # noqa: E402
from lithocam.studio import api  # noqa: E402

HERE = Path(__file__).resolve().parent


def kr120(out: Path, frames: int):
    s = api.Session("kr120")
    s.station.spindle = "kr120_clay_extruder"
    s.station.cell_io = str(HERE / "data" / "print_kr120_clay_io.json")
    s.station.axes = {"e2": "extruder"}         # the clay screw is the coordinated external axis E2 (declared, never guessed)
    s.station.turntable = {"diameter": 0.8, "height": 0.1, "driven": "operator"}   # the print bed on the table
    s.station.rapid_speed = 250.0
    s.set_work_frame([1.6, 0.0, 0.3])
    stl = out / "vessel.stl"
    geom.write_stl(stl, geom.cylinder_mesh(200.0, 500.0, 96, radius_top=150.0, twist_deg=45.0, rings=50))
    s.load_part(str(stl))
    s.program("Vessel").add("print_spiral", material="earth_cob", nozzle=10.0, height=5.0, speed=50.0, step=6.0,
                            check_samples=40)
    return render.save_run(s, "Vessel", out, "kr120_vessel_spiral", frames, "KR120 earth/cob vessel, spiral, E2")


def irb6700(out: Path, frames: int):
    s = api.Session("irb6700")
    s.station.spindle = "irb6700_clay_extruder"
    s.station.cell_io = str(HERE / "data" / "print_irb6700_clay_io.json")
    s.station.rapid_speed = 250.0
    s.set_work_frame([1.7, 0.0, 0.4])
    stl = out / "dome.stl"
    geom.write_stl(stl, geom.dome_mesh(150.0, 80.0, base=20.0, n=64, rings=20))
    s.load_part(str(stl))
    s.program("Dome").add("print_nonplanar", material="clay", nozzle=10.0, height=5.0, speed=40.0, curved_layers=4,
                          max_tilt_deg=30.0, perimeters=1, infill="lines", infill_spacing=30.0, step=6.0,
                          check_samples=40)
    return render.save_run(s, "Dome", out, "irb6700_dome_nonplanar", frames, "IRB 6700 clay dome, curved layers")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="print_out/clay")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    if a.only in ("", "kr120"):
        report["kr120"] = kr120(out, a.frames)
    if a.only in ("", "irb6700"):
        report["irb6700"] = irb6700(out, a.frames)
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    for k, v in report.items():
        st = v["steps"][0] if v["steps"] else {}
        print("{}: ok {}, errors {}, unreachable {}, layers {}, print {:.0f} mm, {:.1f} min, post {}".format(
            k, v["ok"], v["errors"], v["unreachable"], st.get("layers"), st.get("print_mm", 0),
            st.get("total_s", 0) / 60, v.get("post")))
        for x in ("deposit", "buildability"):
            if st.get(x):
                print("   ", st[x])
        for b in (v.get("buildability") or {}).values():
            for n in b["notes"]:
                print("    note:", n)
        for m in v["messages"]:
            if "nonplanar" in m or "SKIPPED" in m:
                print("   ", m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
