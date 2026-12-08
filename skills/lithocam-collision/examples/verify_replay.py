# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Verification chain: plan WITH collision checks, read the collision path and issues, post to a file (read-back
gate), replay the posted file on the robot, save the solved plan as a result file and open it again.

    python verify_replay.py
    python verify_replay.py --set ROBOT=irb6700 --set WORK_XYZ_M=[1.6,0,0.3]

Edit only PARAMS (or --set KEY=VALUE). Every step here is automatic; none of it replaces the owner's check by eye of
the simulation in the studio (Results > Open result, then Play). Simulation only.
"""
PARAMS = {
    "ROBOT": "ur10e",
    "WORK_XYZ_M": None,            # None = the robot's default work frame
    "TOOL": "B8",
    "STEPOVER_MM": 8.0,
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
    import numpy as np
    import lithocam
    from lithocam.studio import api

    LIBRARY = str(Path(lithocam.__file__).resolve().parents[3] / "examples" / "data" / "temple_relief_tools.csv")

    t0 = time.perf_counter()
    out = Path(P["OUT_DIR"] or tempfile.mkdtemp(prefix="lithocam_verify_"))
    out.mkdir(parents=True, exist_ok=True)
    try:
        s = api.Session(P["ROBOT"], material="granite", tool_library=LIBRARY)
        s.set_cable_allowance(EXAMPLE_CABLE)            # EXAMPLE values, see EXAMPLE_CABLE
        s.set_body_clearance(EXAMPLE_BODY_CLEARANCE)     # EXAMPLE values, see EXAMPLE_BODY_CLEARANCE
        if P["ROBOT"].startswith("kr"):
            s.set_generation(P["KUKA_GENERATION"], note="verify_replay PARAMS")
        if P["WORK_XYZ_M"] is not None:
            s.set_work_frame(P["WORK_XYZ_M"])
        x = np.linspace(-1.0, 1.0, 40)
        X, Y = np.meshgrid(x, x)
        np.savez(out / "relief.npz", heights=np.clip(1.0 - (X ** 2 + Y ** 2), 0.0, None) * 8.0,
                 width_mm=np.float64(120.0), relief_mm=np.float64(8.0), base_mm=np.float64(20.0))
        s.load_part(str(out / "relief.npz"))
        p = s.program("Program1")
        p.add("set_tool", tool=P["TOOL"])
        p.add("movej", joints=[math.degrees(v) for v in api.program.HOME[P["ROBOT"]]])
        # the relief face only (the 120 mm panel): not down the slab's sides in the stock margin (a contact there)
        p.add("raster", tool=P["TOOL"], stepover=P["STEPOVER_MM"], feed=600.0, rpm=12000.0, boundary="0,0,120,120")

        # 1. plan with collisions ON (the only plan that posts without an acknowledgement)
        # EXAMPLE link limits, unwind data, safe height and approach (studio.link_limits; no default)
        from lithocam.studio.link_limits import set_example_link_data
        set_example_link_data(s.station)
        r = s.simulate("Program1", collisions=True)
        print("1 plan:", r.summary())
        print("  collision path:", (r.collision or "none").split(";")[0][:120])
        for i in r.issues[:5]:
            print("  issue:", i.code, i.severity, "step", i.step, i.message.splitlines()[0][:110])
        if not r.ok:
            raise SystemExit("FIX: plan not OK; run lc_check.py station on the saved station")
        station = s.save(str(out / "verify.lcs.json"))

        # 2. post through the gate to a file; the read-back runs inside the gate
        ext = {"urscript": ".script", "krl": ".src", "rapid": ".mod"}[api.program.ROBOTS[P["ROBOT"]][2]]
        prog_file = out / ("Program1" + ext)
        s.post("Program1", path=str(prog_file), sim_only=True)
        rb = list(s.last_post.readback)
        print("2 post:", "; ".join(rb))
        if not rb or not all("PASS" in line for line in rb):
            raise SystemExit("FIX: read-back did not pass: a lithocam defect; report the station file")

        # 3. replay the posted file (what the controller would run) on the station's robot
        rr = s.replay(str(prog_file))
        print("3 replay:", rr.summary())
        if rr.unreachable:
            raise SystemExit("FIX: the posted program replays with unreachable samples; post again from a fresh plan")

        # 4. save the solved plan and open it again (the studio replays it without planning)
        res_path = s.save_result("Program1")
        loaded = s.open_result(res_path)
        print("4 result:", Path(res_path).name, "stale" if loaded.stale else "current")
        if loaded.stale:
            raise SystemExit("FIX: the result is stale: simulate again, then save_result")
    except api.ApiError as e:
        raise SystemExit("FIX: " + str(e).splitlines()[0])
    print("PASS verify_replay: plan, post, read-back, replay and result all agree on {}, {:.1f} s. Owner check by eye "
          "still required: open {} in the studio".format(P["ROBOT"], time.perf_counter() - t0, station))


if __name__ == "__main__":
    main()
