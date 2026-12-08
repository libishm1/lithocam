# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Quickstart: plan, check and post a small stone relief on one robot. Simulation only.

    python relief_quickstart.py                                  # runs as shipped (UR10e, granite)
    python relief_quickstart.py --set ROBOT=kr120 --set STEPOVER_MM=5

What it does, in order:
  1. writes a dome-shaped relief height field (.npz) into OUT_DIR (no input file needed);
  2. builds a station: robot, material, work frame, part, an approach target;
  3. adds a program: set_tool, movej to the approach target, raster finishing;
  4. simulates WITH collision checks (Tesseract);
  5. posts in the robot's own dialect through the post gate (read-back included);
  6. saves the station (.lcs.json), the posted program and prints one PASS line.

Change only the PARAMS below (or pass --set KEY=VALUE). Never add allow_* flags to make it post.
A PASS is not proof of clearance: open the station in the studio and watch the simulation before any real use.
"""
PARAMS = {
    "ROBOT": "ur10e",            # ur10e | kr120 | kr480_r3330_mt | kr500_r2830_mt | irb6700
    "MATERIAL": "granite",       # lithocam.materials.available()
    "WIDTH_MM": 120.0,           # relief panel width (square)
    "RELIEF_MM": 8.0,            # height of the dome above the base
    "BASE_MM": 20.0,             # slab thickness under the relief
    "GRID": 48,                  # height-field samples per side (more = slower)
    "TOOL_LIBRARY": "examples/data/temple_relief_tools.csv",   # repo-relative or absolute; "" = built-in survey
    "TOOL": "B6",                # a ball end mill id from Session.tools("raster") (B6: 6 mm ball, example size)
    "STEPOVER_MM": 4.0,          # raster stepover
    "FEED_MM_MIN": 600.0,        # cutting feed
    "RPM": 12000.0,              # spindle speed
    "WORK_XYZ_M": None,          # work frame origin in the robot base (m); None = the robot's default
    "KUKA_GENERATION": "KR C4",  # KUKA robots only: "KR C4" or "KR C2" (the controller you have)
    "OUT_DIR": "",               # "" = a new temporary folder
}


# The cell's cable allowance (owner's ruling of 2026-11-24: without cable data nothing is posted). EXAMPLE values so
# this example can post, NOT a measurement of any real cell: 270 deg is the joint restriction of Carlson et al. 2016
# (Procedia CIRP 44) for another robot and dress pack. Enter your own: a limit measured by jogging the robot, or the
# five dressing measurements (docs/STATUE_MILLING.md, studio.cell_limits).
EXAMPLE_CABLE = {"wrist": {"measured_deg": 270.0, "date": "EXAMPLE, not a measurement"},
                 "table": {"measured_deg": 360.0, "date": "EXAMPLE, not a measurement"}}
# The body clearance per rigid body class (owner's ruling of 2026-12-05: without it nothing is posted for the
# machine). EXAMPLE values: 0 mm = contact only, the gap the planner keeps when none is entered; enter the
# least gaps of your cell (mm per class: shank, holder, spindle, arm).
EXAMPLE_BODY_CLEARANCE = {"shank": 0.0, "holder": 0.0, "spindle": 0.0, "arm": 0.0}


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
    """A dome relief as a height-field .npz (heights in mm; the format of lithocam.studio.cam.load_heightfield)."""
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
    out = Path(P["OUT_DIR"] or tempfile.mkdtemp(prefix="lithocam_quickstart_"))
    out.mkdir(parents=True, exist_ok=True)
    try:
        part = make_relief(str(out / "relief.npz"), P["WIDTH_MM"], P["RELIEF_MM"], P["BASE_MM"], P["GRID"])
        s = api.Session(P["ROBOT"], material=P["MATERIAL"])
        s.set_cable_allowance(EXAMPLE_CABLE)            # EXAMPLE values, see EXAMPLE_CABLE
        s.set_body_clearance(EXAMPLE_BODY_CLEARANCE)     # EXAMPLE values, see EXAMPLE_BODY_CLEARANCE
        if P["TOOL_LIBRARY"]:
            lib = Path(P["TOOL_LIBRARY"])
            s.load_tools(str(lib if lib.is_absolute() else Path(lithocam.__file__).resolve().parents[3] / lib))
        if P["ROBOT"].startswith("kr"):
            s.set_generation(P["KUKA_GENERATION"], note="relief_quickstart PARAMS")
        if P["WORK_XYZ_M"] is not None:
            s.set_work_frame(P["WORK_XYZ_M"])
        s.load_part(part)
        home_deg = [math.degrees(v) for v in api.program.HOME[P["ROBOT"]]]   # HOME is in radians
        s.add_target("approach", joints=home_deg)
        p = s.program("Program1")
        p.add("set_tool", tool=P["TOOL"])
        p.add("movej", target="approach")
        # the finishing raster covers the relief face only (the panel, 0..WIDTH_MM in x and y). Without a boundary it
        # also ran in the stock margin, down the slab's sides to the stock bottom, with the cutter body 0.2 mm from the
        # side wall: a contact under the touch tolerance, and the plan was refused
        w = float(P["WIDTH_MM"])
        p.add("raster", tool=P["TOOL"], stepover=P["STEPOVER_MM"], feed=P["FEED_MM_MIN"], rpm=P["RPM"],
              boundary="0,0,{:g},{:g}".format(w, w))
        # EXAMPLE link limits, unwind data, safe height and approach (studio.link_limits; no default)
        from lithocam.studio.link_limits import set_example_link_data
        set_example_link_data(s.station)
        r = s.simulate("Program1", collisions=True)          # collisions stay ON
        print(r.summary())
        for i in r.issues:
            if i.severity == "warning":
                print("  warning (report it):", i.message.splitlines()[0][:150])
        if not r.ok:
            raise SystemExit("FIX: the plan is not OK: {} (run lc_check.py on the station for the fix)".format(
                "; ".join(r.errors[:3]) or "{} unreachable samples".format(r.unreachable)))
        station = s.save(str(out / "relief.lcs.json"))
        ext = {"urscript": ".script", "krl": ".src", "rapid": ".mod"}.get(api.program.ROBOTS[P["ROBOT"]][2], ".txt")
        prog_path = out / ("Program1" + ext)
        s.post("Program1", path=str(prog_path), sim_only=True)             # the cached, collision-checked plan
        rb = s.last_post.readback
    except api.ApiError as e:
        raise SystemExit("FIX: " + str(e).splitlines()[0])
    print("read-back: " + "; ".join(rb))
    print("PASS relief_quickstart: {} {} samples, collisions checked, read-back PASS, {:.1f} s. Station {} Program {}"
          .format(P["ROBOT"], r.samples, time.perf_counter() - t0, station, prog_path))


if __name__ == "__main__":
    main()
