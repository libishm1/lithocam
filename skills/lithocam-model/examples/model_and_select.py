# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Model a part as a stack and machine it from named selections: a block with a through hole, cut to height; the
top rim (a closed loop of detected edges) drives a chamfer and the top face drives a raster. Simulated with collision
checks and posted.

    python model_and_select.py
    python model_and_select.py --set BLOCK_MM="300,200,80" --set HOLE_RADIUS_MM=30

Edit only PARAMS (or --set KEY=VALUE). Sizes are EXAMPLE values. Simulation only; a PASS is not proof of clearance
until the owner checks the simulation by eye.
"""
PARAMS = {
    "ROBOT": "ur10e",
    "BLOCK_MM": "240,160,60",                 # box size x,y,z (mm)
    "HOLE_RADIUS_MM": 25.0,
    "CUT_HEIGHT_MM": 50.0,                    # the block is cut by a plane at this z
    "WORK_XYZ_M": [0.45, -0.12, 0.0],         # work frame origin in the robot base (m)
    "CHAMFER_TOOL": "W19",                    # chamfer mill of the built-in library
    "CHAMFER_WIDTH_MM": 2.0,
    "RASTER_TOOL": "S1",
    "RASTER_STEPOVER_MM": 12.0,
    "FEED_MM_MIN": 600.0,                     # EXAMPLE feed; use the owner's number
    "KUKA_GENERATION": "KR C4",
    "OUT_DIR": "",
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


def main():
    P = _params(PARAMS)
    _bootstrap()
    import math
    import tempfile
    import time
    from pathlib import Path
    from lithocam.studio import api

    t0 = time.perf_counter()
    out = Path(P["OUT_DIR"] or tempfile.mkdtemp(prefix="lithocam_model_"))
    out.mkdir(parents=True, exist_ok=True)
    try:
        s = api.Session(P["ROBOT"], material="granite")
        s.set_cable_allowance(EXAMPLE_CABLE)            # EXAMPLE values, see EXAMPLE_CABLE
        s.set_body_clearance(EXAMPLE_BODY_CLEARANCE)     # EXAMPLE values, see EXAMPLE_BODY_CLEARANCE
        if P["ROBOT"].startswith("kr"):
            s.set_generation(P["KUKA_GENERATION"], note="model_and_select PARAMS")
        s.set_work_frame(P["WORK_XYZ_M"])
        size = [float(v) for v in str(P["BLOCK_MM"]).split(",")]
        # 1. the part as a stack (mm): box, minus a through hole, cut to height
        m = s.model("box", size=P["BLOCK_MM"])
        m.add("boolean", op="difference", operand=api.model(
            "cylinder", radius=float(P["HOLE_RADIUS_MM"]), height=size[2] + 20.0,
            origin="{},{},-10".format(size[0] / 2, size[1] / 2)))
        m.add("cut_plane", normal="0,0,1", offset=float(P["CUT_HEIGHT_MM"]))
        rep = m.evaluate()
        print("model: {} triangles, closed {}, volume {:.4g} dm3, exact faces {}".format(
            rep["triangles"], rep["closed"], rep["volume_mm3"] / 1e6, rep["exact_faces"]))
        # 2. named selections on the detected edges and face groups
        es = s.detect()
        rim = s.select("top_rim", where={"kind": "convex", "top_edge": True, "closed": False}, grow="loop")
        top = s.select("top", where={"planar": True, "normal": [0, 0, 1]}, kind="face_group")
        print("detected {} chains, {} face groups; top_rim: {} chains; top: {} face".format(
            len(es.chains), len(es.groups), rim["count"], top["count"]))
        # 3. operations that refer to the selections by name
        home = [math.degrees(v) for v in api.program.HOME[P["ROBOT"]]]
        p = s.program("Program1")
        p.add("set_tool", tool=P["RASTER_TOOL"])
        p.add("movej", joints=home)
        p.add("raster", tool=P["RASTER_TOOL"], stepover=float(P["RASTER_STEPOVER_MM"]), feed=float(P["FEED_MM_MIN"]),
              selection="top")
        p.add("tool_change", tool=P["CHAMFER_TOOL"])
        p.add("chamfer", tool=P["CHAMFER_TOOL"], width=float(P["CHAMFER_WIDTH_MM"]), feed=float(P["FEED_MM_MIN"]),
              selection="top_rim")
        p.add("movej", joints=home)
        # EXAMPLE link limits, unwind data, safe height and approach (studio.link_limits; no default)
        from lithocam.studio.link_limits import set_example_link_data
        set_example_link_data(s.station)
        r = s.simulate("Program1", collisions=True)              # resolves the selections again, then plans
        print(r.summary())
        station = s.save(str(out / "model_and_select.lcs.json"))
        if not r.ok:
            for e in r.errors[:4]:
                print("  ", str(e).splitlines()[0][:160])
            raise SystemExit("FIX: plan not OK; run lc_check.py station {}".format(station))
        text = s.post("Program1", sim_only=True)
    except api.ApiError as e:
        raise SystemExit("FIX: " + str(e).splitlines()[0])
    # the one program writer: read back from disk before it is moved into place (round 7, decision 3)
    from lithocam.studio import program as _program, progwrite
    try:
        progwrite.write_files([(out / "Program1.txt", text)], (out / "Program1.txt").stem)
    except _program.PostRefused as e:
        raise SystemExit("FIX: " + str(e).splitlines()[0])
    print("PASS model_and_select: stack of {} steps, 2 named selections, {} samples, {} posted lines, {:.1f} s. "
          "Station {}".format(len(rep["steps"]), r.samples, len(text.splitlines()), time.perf_counter() - t0, station))


if __name__ == "__main__":
    main()
