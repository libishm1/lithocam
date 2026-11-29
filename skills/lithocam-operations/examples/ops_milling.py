# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Milling chain on a relief slab: Z-level roughing with a flat end mill, then raster finishing with a ball end mill,
then waterline on the steep flanks. Simulated with collision checks and posted. Simulation only.

    python ops_milling.py
    python ops_milling.py --set ROUGH_STEPDOWN_MM=3 --set FINISH_STEPOVER_MM=4

Edit only PARAMS (or pass --set KEY=VALUE). Tools come from the repo's example library examples/data/temple_relief_tools.csv (sizes are examples).
Feeds and speeds here are EXAMPLE values; set them from the tool maker's data for real stone.
A PASS is not proof of clearance: the owner checks the simulation by eye in the studio.
"""
PARAMS = {
    "ROBOT": "ur10e",
    "MATERIAL": "granite",
    "WIDTH_MM": 120.0,
    "RELIEF_MM": 10.0,
    "BASE_MM": 20.0,
    "GRID": 40,
    "TOOL_LIBRARY": "examples/data/temple_relief_tools.csv",   # repo-relative or absolute; "" = built-in survey
    "ROUGH_TOOL": "R12",          # flat end mill, 12 mm (example size)
    "ROUGH_STEPDOWN_MM": 5.0,
    "ROUGH_STEPOVER_MM": 8.0,
    "ROUGH_ALLOWANCE_MM": 1.0,    # stock left for finishing
    "FINISH_TOOL": "B8",          # ball end mill, 8 mm (example size)
    "FINISH_STEPOVER_MM": 8.0,
    "WATERLINE_STEPDOWN_MM": 3.0,
    "FEED_MM_MIN": 600.0,         # example value
    "RPM": 12000.0,               # example value
    "KUKA_GENERATION": "KR C4",
    "OUT_DIR": "",
}


# The cell's cable allowance (owner's ruling of 2026-11-24: without cable data nothing is posted). EXAMPLE values so
# this example can post, NOT a measurement of any real cell: 270 deg is the joint restriction of Carlson et al. 2016
# (Procedia CIRP 44) for another robot and dress pack. Enter your own: a limit measured by jogging the robot, or the
# five dressing measurements (docs/STATUE_MILLING.md, studio.cell_limits).
EXAMPLE_CABLE = {"wrist": {"measured_deg": 270.0, "date": "EXAMPLE, not a measurement"},
                 "table": {"measured_deg": 360.0, "date": "EXAMPLE, not a measurement"}}


def _bootstrap():
    import sys
    from pathlib import Path
    try:
        import lithocam  # noqa: F401
        return
    except ImportError:
        pass
    for p in Path(__file__).resolve().parents:
        if (p / "python" / "src" / "lithocam").is_dir():
            sys.path.insert(0, str(p / "python" / "src"))
            return
    raise SystemExit("FIX: lithocam is not importable: set PYTHONPATH to <lithocam>/python/src")


def _params(defaults):
    import argparse
    import ast
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    out = dict(defaults)
    for kv in ap.parse_args().set:
        k, _, v = kv.partition("=")
        k = k.strip().upper()
        if k not in out:
            raise SystemExit("FIX: unknown parameter {}. Parameters: {}".format(k, ", ".join(out)))
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def make_relief(path, width_mm, relief_mm, base_mm, grid):
    import numpy as np
    x = np.linspace(-1.0, 1.0, int(grid))
    X, Y = np.meshgrid(x, x)
    H = np.clip(1.0 - (X ** 2 + Y ** 2), 0.0, None) * float(relief_mm)
    np.savez(path, heights=H, width_mm=np.float64(width_mm), relief_mm=np.float64(relief_mm),
             base_mm=np.float64(base_mm))
    return path


def main():
    P = _params(PARAMS)
    _bootstrap()
    import math
    import tempfile
    import time
    from pathlib import Path
    import lithocam
    from lithocam.studio import api

    t0 = time.perf_counter()
    out = Path(P["OUT_DIR"] or tempfile.mkdtemp(prefix="lithocam_milling_"))
    out.mkdir(parents=True, exist_ok=True)
    try:
        s = api.Session(P["ROBOT"], material=P["MATERIAL"])
        s.set_cable_allowance(EXAMPLE_CABLE)            # EXAMPLE values, see EXAMPLE_CABLE
        if P["TOOL_LIBRARY"]:
            lib = Path(P["TOOL_LIBRARY"])
            s.load_tools(str(lib if lib.is_absolute() else Path(lithocam.__file__).resolve().parents[3] / lib))
        if P["ROBOT"].startswith("kr"):
            s.set_generation(P["KUKA_GENERATION"], note="ops_milling PARAMS")
        s.load_part(make_relief(str(out / "relief.npz"), P["WIDTH_MM"], P["RELIEF_MM"], P["BASE_MM"], P["GRID"]))
        s.add_target("approach", joints=[math.degrees(v) for v in api.program.HOME[P["ROBOT"]]])
        p = s.program("Main")
        p.add("set_tool", tool=P["ROUGH_TOOL"])
        p.add("movej", target="approach")
        p.add("rough_plane", tool=P["ROUGH_TOOL"], stepdown=P["ROUGH_STEPDOWN_MM"], stepover=P["ROUGH_STEPOVER_MM"],
              allowance=P["ROUGH_ALLOWANCE_MM"], feed=P["FEED_MM_MIN"], rpm=P["RPM"])
        p.add("set_tool", tool=P["FINISH_TOOL"])
        p.add("raster", tool=P["FINISH_TOOL"], stepover=P["FINISH_STEPOVER_MM"], feed=P["FEED_MM_MIN"], rpm=P["RPM"])
        p.add("waterline", tool=P["FINISH_TOOL"], stepdown=P["WATERLINE_STEPDOWN_MM"], feed=P["FEED_MM_MIN"],
              rpm=P["RPM"])
        p.add("movej", target="approach")
        r = s.simulate("Main", collisions=True)
        print(r.summary())
        for i in r.issues[:5]:
            print("  issue:", i.code, i.severity, "step", i.step, i.message.splitlines()[0][:120])
        if not r.ok:
            raise SystemExit("FIX: plan not OK; run lc_check.py station on {}".format(s.save(str(out / "m.lcs.json"))))
        station = s.save(str(out / "milling.lcs.json"))
        text = s.post("Main")
    except api.ApiError as e:
        raise SystemExit("FIX: " + str(e).splitlines()[0])
    (out / "Main.txt").write_text(text, encoding="utf-8")
    print("PASS ops_milling: rough_plane + raster + waterline on {}, {} samples, {} posted lines, {:.1f} s. Station {}"
          .format(P["ROBOT"], r.samples, len(text.splitlines()), time.perf_counter() - t0, station))


if __name__ == "__main__":
    main()
