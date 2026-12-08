# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Refusals and their fixes: triggers the common refusals of the headless API on purpose, prints each message and the
one-line fix lc_check gives for it, then applies the fix and shows the program posts.

    python refusals_demo.py

Nothing here is posted with an allow_* flag. The fixes change the input (collisions on, a valid name, the KUKA
generation chosen); they never switch a gate off. Simulation only.
"""
PARAMS = {
    "ROBOT": "kr120",          # a KUKA robot shows the controller-generation refusal too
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
    import importlib.util
    import math
    import tempfile
    import time
    from pathlib import Path
    import numpy as np
    import lithocam
    from lithocam.studio import api

    LIBRARY = str(Path(lithocam.__file__).resolve().parents[3] / "examples" / "data" / "temple_relief_tools.csv")

    chk = Path(__file__).resolve().parents[2] / "lithocam-check" / "scripts" / "lc_check.py"
    spec = importlib.util.spec_from_file_location("lc_check", chk)
    lc_check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lc_check)

    t0 = time.perf_counter()
    out = Path(P["OUT_DIR"] or tempfile.mkdtemp(prefix="lithocam_refusals_"))
    out.mkdir(parents=True, exist_ok=True)
    x = np.linspace(-1.0, 1.0, 32)
    X, Y = np.meshgrid(x, x)
    np.savez(out / "relief.npz", heights=np.clip(1.0 - (X ** 2 + Y ** 2), 0.0, None) * 6.0,
             width_mm=np.float64(100.0), relief_mm=np.float64(6.0), base_mm=np.float64(20.0))
    home = [math.degrees(v) for v in api.program.HOME[P["ROBOT"]]]

    def session(cable=True):
        s = api.Session(P["ROBOT"], material="granite", tool_library=LIBRARY)
        if cable:
            s.set_cable_allowance(EXAMPLE_CABLE)       # EXAMPLE values, see EXAMPLE_CABLE
            s.set_body_clearance(EXAMPLE_BODY_CLEARANCE)     # EXAMPLE values, see EXAMPLE_BODY_CLEARANCE
        s.load_part(str(out / "relief.npz"))
        p = s.program("Program1")
        p.add("set_tool", tool="B8")
        p.add("movej", joints=home)
        # the relief face only (the 100 mm panel): not down the slab's sides in the stock margin (a contact there)
        p.add("raster", tool="B8", stepover=10.0, feed=600.0, rpm=12000.0, boundary="0,0,100,100")
        # EXAMPLE link limits, unwind data, safe height and approach (studio.link_limits; no default)
        from lithocam.studio.link_limits import set_example_link_data
        set_example_link_data(s.station)
        return s

    def unknown_tool():
        s = session()
        s.program("Program1").set(0, tool="ZZ9")
        return s.simulate("Program1", collisions=True)

    cases = [
        ("misspelt step", lambda: api.Session(P["ROBOT"]).program("Program1").add("rastr")),
        ("misspelt parameter", lambda: api.Session(P["ROBOT"]).program("Program1").add("raster", stepovr=3)),
        ("unknown tool", unknown_tool),
        ("post with no recorded collision choice", lambda: session().post("Program1")),
        ("plan without collisions", lambda: (lambda s: (s.simulate("Program1", collisions=False), s.post("Program1")))(
            session())),
        ("wrong controller dialect", lambda: (lambda s: (s.simulate("Program1", collisions=True),
                                                          s.post("Program1", "urscript")))(session())),
        ("no cable allowance entered", lambda: (lambda s: (s.simulate("Program1", collisions=True),
                                                           s.post("Program1")))(session(cable=False))),
    ]
    if P["ROBOT"].startswith("kr"):
        cases.append(("KUKA generation not chosen", lambda: (lambda s: (s.simulate("Program1", collisions=True),
                                                                         s.post("Program1")))(session())))
    unmapped = []
    for name, fn in cases:
        try:
            fn()
            print("[{}] no refusal (unexpected)".format(name))
            unmapped.append(name)
            continue
        except api.ApiError as e:
            msg = str(e).splitlines()[0]
        fix = lc_check.fix_for(msg)
        print("[{}]\n   message: {}\n   FIX:     {}".format(name, msg[:160], fix))
        if fix.startswith("read the message"):
            unmapped.append(name)
        if "allow_" in fix and "do not pass allow_" not in fix:
            raise SystemExit("FIX: lc_check suggested a gate flag for '{}': a defect in lc_check".format(name))

    # the fixed program: collisions on, own dialect, generation chosen, cable allowance entered
    try:
        s = session()
        if P["ROBOT"].startswith("kr"):
            s.set_generation(P["KUKA_GENERATION"], note="refusals_demo PARAMS")
        r = s.simulate("Program1", collisions=True)
        s.post("Program1", sim_only=True)     # EXAMPLE cell values: SIMULATION ONLY (owner 2026-12-06)
    except api.ApiError as e:
        raise SystemExit("FIX: the fixed program still refuses: " + str(e).splitlines()[0])
    if unmapped:
        raise SystemExit("FIX: no specific fix for {}: add a rule to lc_check.FIXES".format(", ".join(unmapped)))
    print("PASS refusals_demo: {} refusals each mapped to a fix; the fixed program posts ({} samples), {:.1f} s".format(
        len(cases), r.samples, time.perf_counter() - t0))


if __name__ == "__main__":
    main()
