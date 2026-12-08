# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""One plan, several posts: the robot's native dialect, the neutral CL text and a parsed plug-in post of the same
controller family, each through the post gate with its read-back. Then the controller profile and a dry-run package.

    python post_dialects.py
    python post_dialects.py --set ROBOT=irb6700 --set PLUGIN=abb_rapid_irc5

Edit only PARAMS (or --set KEY=VALUE). The dry-run package is written, never sent: the owner loads it on the
controller's simulator and records the outcome. Simulation only.
"""
PARAMS = {
    "ROBOT": "kr120",              # kr120 (KRL), irb6700 (RAPID), ur10e (URScript)
    "KUKA_GENERATION": "KR C4",    # KUKA only: the controller generation of the cell (ask the owner)
    "PLUGIN": "",                  # "" = the first parsed plug-in post of the robot's family
    "MAX_LINES": 0,                # 0 = the controller profile's limit; >0 overrides it for this post only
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
    from lithocam import posts_compat
    import lithocam
    from lithocam.studio import api

    LIBRARY = str(Path(lithocam.__file__).resolve().parents[3] / "examples" / "data" / "temple_relief_tools.csv")

    t0 = time.perf_counter()
    out = Path(P["OUT_DIR"] or tempfile.mkdtemp(prefix="lithocam_posts_"))
    out.mkdir(parents=True, exist_ok=True)
    native = api.program.ROBOTS[P["ROBOT"]][2]
    try:
        s = api.Session(P["ROBOT"], material="granite", tool_library=LIBRARY)
        s.set_cable_allowance(EXAMPLE_CABLE)            # EXAMPLE values, see EXAMPLE_CABLE
        s.set_body_clearance(EXAMPLE_BODY_CLEARANCE)     # EXAMPLE values, see EXAMPLE_BODY_CLEARANCE
        if native == "krl":
            s.set_generation(P["KUKA_GENERATION"], note="post_dialects PARAMS")
        x = np.linspace(-1.0, 1.0, 32)
        X, Y = np.meshgrid(x, x)
        np.savez(out / "relief.npz", heights=np.clip(1.0 - (X ** 2 + Y ** 2), 0.0, None) * 6.0,
                 width_mm=np.float64(100.0), relief_mm=np.float64(6.0), base_mm=np.float64(20.0))
        s.load_part(str(out / "relief.npz"))
        p = s.program("Program1")
        p.add("set_tool", tool="B8")
        p.add("movej", joints=[math.degrees(v) for v in api.program.HOME[P["ROBOT"]]])
        # the relief face only (the 100 mm panel): not down the slab's sides in the stock margin (a contact there)
        p.add("raster", tool="B8", stepover=10.0, feed=600.0, rpm=12000.0, boundary="0,0,100,100")
        # EXAMPLE link limits, unwind data, safe height and approach (studio.link_limits; no default)
        from lithocam.studio.link_limits import set_example_link_data
        set_example_link_data(s.station)
        r = s.simulate("Program1", collisions=True)
        print("plan:", r.summary())
        if not r.ok:
            raise SystemExit("FIX: plan not OK; run lc_check.py station on the saved station")
        s.save(str(out / "posts.lcs.json"))
        opts = {"max_lines": int(P["MAX_LINES"])} if P["MAX_LINES"] else None

        ext = {"urscript": ".script", "krl": ".src", "rapid": ".mod"}[native]
        s.post("Program1", path=str(out / ("Program1" + ext)), options=opts, sim_only=True)          # native writer
        print("native {}: {}".format(native, "; ".join(s.last_post.readback)))
        cl = s.post("Program1", "cl", sim_only=True)                                              # neutral CL text
        print("cl: {} lines".format(len(cl.splitlines())))

        parsed = [d for d in posts_compat.for_native(native) if posts_compat.info(d).validation == "parsed"
                  and (native != "krl" or posts_compat.info(d).generation == P["KUKA_GENERATION"])]
        plugin = P["PLUGIN"] or (parsed[0] if parsed else "")
        if plugin:
            # a plug-in post is not yet verified for machine use: SIMULATION ONLY (round 9 post gate; refused if
            # generated only)
            text = s.post("Program1", plugin, sim_only=True, simulation_only=True)
            print("plug-in {}: {} lines (validation {})".format(plugin, len(text.splitlines()),
                                                               posts_compat.info(plugin).to_dict().get("validation")))
        prof = s.controller
        print("controller profile: state {}, max_lines {}".format(prof.get("state"), prof.get("max_lines")))
        if native in ("krl", "rapid"):
            (out / "dry").mkdir(exist_ok=True)                                  # dry_run writes into an existing folder
            d = s.dry_run(str(out / "dry" / ("DRY_RUN" + ext)))
            print("dry-run package written (load it on the controller simulator, then record_dry_run):",
                  getattr(d, "files", d) if not isinstance(d, dict) else list(d)[:4])
    except api.ApiError as e:
        raise SystemExit("FIX: " + str(e).splitlines()[0])
    print("PASS post_dialects: {} native + cl{} posted with read-back, {:.1f} s. Files in {}".format(
        native, " + " + plugin if plugin else "", time.perf_counter() - t0, out))


if __name__ == "__main__":
    main()
