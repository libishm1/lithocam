# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cell setup: robot, work frame, stock box, work table, floor, turntable, cell I/O; then a reach probe of the stock
corners and a short collision-checked move program. Writes the station file the studio opens.

    python cell_setup.py
    python cell_setup.py --set ROBOT=irb6700 --set WORK_XYZ_M=[1.6,0,0.3] --set TURNTABLE=True

Edit only PARAMS (or --set KEY=VALUE). Every size here is an EXAMPLE: measure the real cell. The reach probe reports
which stock corners the robot reaches with the tool pointing down; it is not a collision check of the cut.
Simulation only; a PASS is not proof of clearance until the owner checks the cell by eye in the studio.
"""
PARAMS = {
    "ROBOT": "ur10e",                   # ur10e | kr120 | kr480_r3330_mt | kr500_r2830_mt | irb6700
    "WORK_XYZ_M": [0.7, 0.0, 0.0],      # work frame origin in the robot base (m)
    "WORK_RPY_DEG": [0.0, 0.0, 0.0],    # work frame roll, pitch, yaw (deg)
    "STOCK_MM": [200.0, 150.0, 40.0],   # stock box x, y, z from the work frame origin (mm)
    "WORK_TABLE": True,                 # a fixed table under the stock (collision body)
    "TABLE_SIZE_MM": [400.0, 300.0, 40.0],
    "FLOOR_Z_MM": None,                 # floor plane in the robot base (mm); None = no floor body
    "TURNTABLE": False,                 # a rotary table under the part
    "TURNTABLE_DIAMETER_M": 0.8,
    "TABLE_DRIVEN": "operator",         # operator | e1 (KUKA, ABB only) | io (a PLC)
    "CELL_IO": "default",               # "" none | "default" = cells/<robot>_io.json (placeholders) | a path
    "PROBE_HEIGHT_MM": 50.0,
    "TOOL": "B8",                       # cutter mounted for the moves (examples/data/temple_relief_tools.csv)            # TCP height above the stock top for the reach probe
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
    import tempfile
    import time
    from pathlib import Path
    import numpy as np
    import lithocam
    from lithocam.studio import api

    t0 = time.perf_counter()
    out = Path(P["OUT_DIR"] or tempfile.mkdtemp(prefix="lithocam_cell_"))
    out.mkdir(parents=True, exist_ok=True)
    try:
        s = api.Session(P["ROBOT"], material="granite", tool_library=str(
            Path(lithocam.__file__).resolve().parents[3] / "examples" / "data" / "temple_relief_tools.csv"))
        if P["ROBOT"].startswith("kr"):
            s.set_generation(P["KUKA_GENERATION"], note="cell_setup PARAMS")
        s.set_work_frame(P["WORK_XYZ_M"], P["WORK_RPY_DEG"])
        x, y, z = P["STOCK_MM"]
        s.set_stock(0.0, x, 0.0, y, 0.0, z)
        st = s.station
        if P["WORK_TABLE"] and not P["TURNTABLE"]:
            tx, ty, tz = P["TABLE_SIZE_MM"]
            st.table = {"size_mm": [tx, ty, tz], "origin": {"xyz": [x / 2.0, y / 2.0, -tz / 2.0], "rpy": [0, 0, 0]}}
        st.floor_z_mm = P["FLOOR_Z_MM"]
        if P["TURNTABLE"]:
            s.set_turntable(diameter=P["TURNTABLE_DIAMETER_M"])
            st.turntable["driven"] = P["TABLE_DRIVEN"]
        st.cell_io = P["CELL_IO"]

        # reach probe: tool pointing down (-z of the work frame) over each stock top corner and the centre
        w = np.eye(4)
        w[:3, 3] = st.work_xyz
        r_, p_, y_ = np.radians(st.work_rpy)
        Rz = np.array([[math.cos(y_), -math.sin(y_), 0], [math.sin(y_), math.cos(y_), 0], [0, 0, 1]])
        Ry = np.array([[math.cos(p_), 0, math.sin(p_)], [0, 1, 0], [-math.sin(p_), 0, math.cos(p_)]])
        Rx = np.array([[1, 0, 0], [0, math.cos(r_), -math.sin(r_)], [0, math.sin(r_), math.cos(r_)]])
        w[:3, :3] = Rz @ Ry @ Rx
        down = np.diag([1.0, -1.0, -1.0])
        h = z + P["PROBE_HEIGHT_MM"]
        reach = {}
        for name, (px, py) in {"c00": (0, 0), "c10": (x, 0), "c11": (x, y), "c01": (0, y), "mid": (x / 2, y / 2)}.items():
            T = np.eye(4)
            T[:3, :3] = w[:3, :3] @ down
            T[:3, 3] = w[:3, 3] + w[:3, :3] @ (np.array([px, py, h]) / 1000.0)    # mm in the work frame -> m
            try:
                s.add_target("probe_" + name, pose=T)
                reach[name] = "reached"
            except api.ApiError:
                reach[name] = "OUT OF REACH"
        print("reach probe (tool down, {:.0f} mm over the stock top): {}".format(P["PROBE_HEIGHT_MM"], reach))
        # straight moves between the probe points: a joint move to a Cartesian target may take another IK branch
        # and sweep the arm through the cell, so the probes are visited with movel from the home target
        s.add_target("home", joints=[math.degrees(v) for v in api.program.HOME[P["ROBOT"]]])
        p = s.program("Cell")
        p.add("set_tool", tool=P["TOOL"])
        p.add("movej", target="home")
        for name in ("mid", "c00", "c11", "mid"):
            if reach.get(name) == "reached":
                p.add("movel", target="probe_" + name)
        r = s.simulate("Cell", collisions=True)
        print(r.summary())
        station = s.save(str(out / "cell.lcs.json"))
        if not r.ok:
            raise SystemExit("FIX: the cell moves collide or are unreachable; run lc_check.py station {}".format(
                station))
        missed = [k for k, v in reach.items() if v != "reached"]
        if missed:
            raise SystemExit("FIX: stock corners {} are out of reach: move WORK_XYZ_M toward the robot or shrink "
                             "STOCK_MM (station saved at {})".format(", ".join(missed), station))
    except api.ApiError as e:
        raise SystemExit("FIX: " + str(e).splitlines()[0])
    print("PASS cell_setup: {} cell, all 5 probe points reached, moves collision-checked, {:.1f} s. Station {}"
          .format(P["ROBOT"], time.perf_counter() - t0, station))


if __name__ == "__main__":
    main()
