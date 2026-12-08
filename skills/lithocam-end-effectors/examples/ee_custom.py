# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Custom end effector: check a JSON end-effector file, self-test it against the robot over sampled wrist poses, then
mount it on a station and plan a relief raster with collision checks.

    python ee_custom.py
    python ee_custom.py --set EE_FILE=path/to/your_tool.json --set ROBOT=kr120

The file format is the schema lithocam.end_effector/1 (python/src/lithocam/endeffector/schema.json). Start from
my_spindle.json next to this script: copy it, change the numbers, keep the keys. Units: mm, deg, kg. A null mass is
allowed (it stays unknown and the KRL and RAPID posts then refuse; ask the owner for the mass).
Simulation only; a PASS is not proof of clearance until the owner checks the tool in the studio by eye.
"""
PARAMS = {
    "EE_FILE": "",                 # "" = my_spindle.json next to this script
    "ROBOT": "ur10e",
    "SELF_TEST_SAMPLES": 60,       # wrist poses for the self test (the studio editor uses 400)
    "TOOL": "B8",                  # cutter mounted in the collet for the planning test
    "STEPOVER_MM": 10.0,
    "KUKA_GENERATION": "KR C4",
    "OUT_DIR": "",
}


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
    import shutil
    import tempfile
    import time
    from pathlib import Path
    import numpy as np
    from lithocam import endeffector
    import lithocam
    from lithocam.studio import api

    LIBRARY = str(Path(lithocam.__file__).resolve().parents[3] / "examples" / "data" / "temple_relief_tools.csv")

    t0 = time.perf_counter()
    out = Path(P["OUT_DIR"] or tempfile.mkdtemp(prefix="lithocam_ee_"))
    out.mkdir(parents=True, exist_ok=True)
    src = Path(P["EE_FILE"] or Path(__file__).with_name("my_spindle.json"))
    try:
        ee = endeffector.load(src)                       # schema check; EndEffectorError lists every problem
    except (endeffector.EndEffectorError, OSError, ValueError) as e:
        raise SystemExit("FIX: end-effector file {}: {}".format(src.name, " | ".join(str(e).splitlines()[:3])))
    rep = endeffector.validate(ee, P["ROBOT"])
    for w in rep.warnings[:5]:
        print("  warning:", w)
    if not rep.ok:
        raise SystemExit("FIX: end-effector file {}: {}".format(src.name, rep.errors[0]))
    st = endeffector.self_test(ee, P["ROBOT"], samples=int(P["SELF_TEST_SAMPLES"]))
    print("self test: home free = {}, contact pairs over {} wrist poses: {}".format(
        st["home_free"], st["samples"], st["pairs"] or "none"))
    if not st["home_free"]:
        raise SystemExit("FIX: the tool touches the robot at home ({}): move or shrink the bodies named".format(
            st["home_pairs"]))
    ee_copy = out / src.name
    shutil.copyfile(src, ee_copy)
    try:
        s = api.Session(P["ROBOT"], material="granite", tool_library=LIBRARY)
        if P["ROBOT"].startswith("kr"):
            s.set_generation(P["KUKA_GENERATION"], note="ee_custom PARAMS")
        s.station.end_effector = str(ee_copy)             # the station mounts the file; collision cell uses its bodies
        x = np.linspace(-1.0, 1.0, 32)
        X, Y = np.meshgrid(x, x)
        np.savez(out / "relief.npz", heights=np.clip(1.0 - (X ** 2 + Y ** 2), 0.0, None) * 6.0,
                 width_mm=np.float64(100.0), relief_mm=np.float64(6.0), base_mm=np.float64(20.0))
        s.load_part(str(out / "relief.npz"))
        p = s.program("Program1")
        p.add("set_tool", tool=P["TOOL"])
        p.add("movej", joints=[math.degrees(v) for v in api.program.HOME[P["ROBOT"]]])
        # the relief face only (the 100 mm panel): not down the slab's sides in the stock margin (a contact there)
        p.add("raster", tool=P["TOOL"], stepover=P["STEPOVER_MM"], feed=600.0, rpm=12000.0, boundary="0,0,100,100")
        # EXAMPLE link limits, unwind data, safe height and approach (studio.link_limits; no default)
        from lithocam.studio.link_limits import set_example_link_data
        set_example_link_data(s.station)
        r = s.simulate("Program1", collisions=True)
        print(r.summary())
        station = s.save(str(out / "ee_station.lcs.json"))
        if not r.ok:
            raise SystemExit("FIX: plan with the end effector is not OK ({}); run lc_check.py station {}".format(
                "; ".join(r.errors[:2]) or "{} unreachable samples".format(r.unreachable), station))
    except api.ApiError as e:
        raise SystemExit("FIX: " + str(e).splitlines()[0])
    print("PASS ee_custom: {} ({}) valid, self test home free, planned {} samples with collisions, {:.1f} s. Station {}"
          .format(ee.id, ee.kind, r.samples, time.perf_counter() - t0, station))


if __name__ == "__main__":
    main()
