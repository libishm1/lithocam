# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Disc saw on a granite slab: kerf-compensated through cuts around an outline (disc_cut), then comb roughing of a
pocket region (disc_comb). The blade is on a right-angle saw head. Simulated with collision checks and posted.

    python ops_disc_saw.py
    python ops_disc_saw.py --set OUTLINE="0,0; 250,0; 250,150; 0,150"

Edit only PARAMS (or --set KEY=VALUE). Blade data come from the repo's example saw library
(examples/data/saw_tools.csv: SAW125, SAW350; sizes are EXAMPLE values). Simulation only; a PASS is not proof of
clearance until the owner checks the simulation by eye.
"""
PARAMS = {
    "ROBOT": "ur10e",                         # ur10e uses ur10e_saw_head; kr120 uses kr120_saw_head
    "BLADE": "SAW125",                        # SAW125 (UR10e) or SAW350 (KR120)
    "SLAB_MM": [300.0, 200.0, 30.0],          # stock x, y, z (work frame, mm)
    "WORK_XYZ_M": [0.15, -0.5, 0.0],          # work frame origin in the robot base (m)
    "OUTLINE": "20,20; 180,20; 180,120; 20,120",   # CCW polygon, mm, work frame
    "CUT_DEPTH_MM": 12.0,                     # 0 = through
    "CUT_STEPDOWN_MM": 6.0,
    "FLANGE_DIAMETER_MM": 40.0,               # blade flange (limits the depth of cut)
    "COMB_REGION": "200,40; 280,40; 280,140; 200,140",
    "COMB_PITCH_MM": 20.0,
    "COMB_DEPTH_MM": 8.0,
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
    import lithocam
    from lithocam.studio import api

    repo = Path(lithocam.__file__).resolve().parents[3]
    t0 = time.perf_counter()
    out = Path(P["OUT_DIR"] or tempfile.mkdtemp(prefix="lithocam_disc_"))
    out.mkdir(parents=True, exist_ok=True)
    try:
        s = api.Session(P["ROBOT"], material="granite", tool_library=str(repo / "examples" / "data" / "saw_tools.csv"))
        s.set_cable_allowance(EXAMPLE_CABLE)            # EXAMPLE values, see EXAMPLE_CABLE
        # EXAMPLE link-move limits (studio.link_limits: no default; without them a machine post is refused)
        s.station.link_limits = {"joint_speed_pct": 25.0, "max_travel_deg": 90.0,
                                 "note": "EXAMPLE values, set for your cell"}
        s.set_body_clearance(EXAMPLE_BODY_CLEARANCE)     # EXAMPLE values, see EXAMPLE_BODY_CLEARANCE
        # EXAMPLE unwind pose and run-down, safe height, approach and the EXAMPLE statement of no enclosure body: the cell
        # setup checklist gates every machine post (studio.cell_setup, owner 2026-12-06); the post says EXAMPLE VALUES
        from lithocam.studio.link_limits import set_example_link_data
        set_example_link_data(s.station)
        if P["ROBOT"].startswith("kr"):
            s.set_generation(P["KUKA_GENERATION"], note="ops_disc_saw PARAMS")
        s.station.spindle = "{}_saw_head".format(P["ROBOT"])       # right-angle saw head preset (example sizes)
        s.set_work_frame(P["WORK_XYZ_M"])
        x, y, z = P["SLAB_MM"]
        s.set_stock(0.0, x, 0.0, y, 0.0, z)
        home = [math.degrees(v) for v in api.program.HOME[P["ROBOT"]]]
        p = s.program("Saw")
        p.add("set_tool", tool=P["BLADE"])
        p.add("movej", joints=home)
        p.add("disc_cut", tool=P["BLADE"], outline=P["OUTLINE"], depth=P["CUT_DEPTH_MM"],
              stepdown=P["CUT_STEPDOWN_MM"], flange_diameter=P["FLANGE_DIAMETER_MM"])
        p.add("disc_comb", tool=P["BLADE"], region=P["COMB_REGION"], pitch=P["COMB_PITCH_MM"],
              depth=P["COMB_DEPTH_MM"], flange_diameter=P["FLANGE_DIAMETER_MM"])
        p.add("movej", joints=home)
        r = s.simulate("Saw", collisions=True)
        print(r.summary())
        for m in r.messages[:6]:
            print("  ", str(m).splitlines()[0][:140])
        station = s.save(str(out / "disc_saw.lcs.json"))
        # Known planner gap (docs/STATUE_MILLING.md, 2026-11-28): the disc steps are not planned inside the wrist
        # window; a plan whose wrist turns past the cable allowance carries the typed issue CABLE_ALLOWANCE and the
        # Post gate refuses it. Then this example prints NOT POSTED with the reason; any other problem fails it.
        codes = sorted({getattr(i, "code", "") for i in r.issues if getattr(i, "severity", "") == "error"})
        if codes == ["CABLE_ALLOWANCE"]:
            try:
                s.post("Saw", sim_only=True)
            except api.ApiError as e:
                why = str(e).splitlines()
                if not any("cable allowance" in ln for ln in why):
                    raise SystemExit("FIX: refused for another reason: " + why[0])
                print("NOT POSTED ops_disc_saw (CABLE_ALLOWANCE): {} ({} samples, {:.1f} s; the disc steps are "
                      "not planned inside the wrist window, docs/STATUE_MILLING.md). Station {}".format(
                          next(ln for ln in why if "cable allowance" in ln).strip(), r.samples,
                          time.perf_counter() - t0, station))
                return
            raise SystemExit("FIX: the plan breaks the cable allowance but was posted")
        if not r.ok:
            raise SystemExit("FIX: plan not OK ({}); run lc_check.py station {}".format(", ".join(codes), station))
        text = s.post("Saw", sim_only=True)
    except api.ApiError as e:
        raise SystemExit("FIX: " + str(e).splitlines()[0])
    # the one program writer: read back from disk before it is moved into place (round 7, decision 3)
    from lithocam.studio import program as _program, progwrite
    try:
        progwrite.write_files([(out / "Saw.txt", text)], (out / "Saw.txt").stem)
    except _program.PostRefused as e:
        raise SystemExit("FIX: " + str(e).splitlines()[0])
    print("PASS ops_disc_saw: disc_cut + disc_comb on {}, {} samples, {} posted lines, {:.1f} s. Station {}".format(
        P["ROBOT"], r.samples, len(text.splitlines()), time.perf_counter() - t0, station))


if __name__ == "__main__":
    main()
