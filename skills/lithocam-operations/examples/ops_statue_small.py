# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Statue steps on a small generated figure (a 120 mm turned finial) on a turntable: an indexed statue_finish5 sector,
and optionally one statue_rough setup. Coarse on purpose so it runs in under a minute; a real statue is a long run
(examples/statue_turntable.py, docs/STATUE_MILLING.md). Simulated with collision checks.

    python ops_statue_small.py
    python ops_statue_small.py --set FINISH_SECTOR_DEG=90

With ROUGH off (the default) the plan is NOT posted, and that is the expected end. A finishing step is checked by the
engagement rule (stone_engagement, O69): stone more than the tool's engagement limit above the finished part must not
meet the cutter. The rule needs the stone present (the stock after a statue_rough chain before the step) and the
limit for the tool (Station.stone_engagement_mm, job data, no default). With no roughing step there is no stone model,
so the rule refuses every cut sample and the Post gate refuses the plan. The example then prints
"NOT POSTED ops_statue_small (stone_engagement)" with the reason; any other problem fails it. It does not invent a
stone model to make the finish pass.

ROUGH on gives the finishing step its stone model, but on 2026-11-30 (dev/planner10-stone 61ecc96) statue_rough on
this figure still refused 19 to 45 links ("the start configuration is in collision") on the IRB 6700 and the KR120;
the statue link planner is being reworked on another branch. Turn ROUGH on to see the refusals; do not post a plan
that has them.

Edit only PARAMS (or --set KEY=VALUE). Tool sizes and feeds are EXAMPLE values. Simulation only; a PASS is not proof
of clearance until the owner checks the simulation by eye.
"""
PARAMS = {
    "ROBOT": "irb6700",            # irb6700 (RAPID) or kr120 (KRL); both have the turntable cells
    "HEIGHT_MM": 120.0,            # figure height
    "RADIUS_MM": 35.0,             # largest radius of the profile
    "SEGMENTS": 24,                # mesh resolution around the axis
    "WORK_XYZ_M": [1.6, 0.0, 0.3],
    "TURNTABLE_DIAMETER_M": 0.6,
    "ROUGH": False,                # add one statue_rough setup (see the docstring: refuses links on this head)
    "SETUPS": "0,0",               # table,tilt; table,tilt; ... deg
    "SETUP_INDEX": 0,
    "ROUGH_TOOL": "W1",            # flat end mill
    "ROUGH_STEPDOWN_MM": 15.0,
    "ROUGH_STEPOVER_MM": 10.0,
    "FINISH_TOOL": "W7",           # ball end mill
    "FINISH_STEPOVER_MM": 12.0,
    "FINISH_SECTOR_DEG": 60.0,     # table sector cut by the finishing step (index mode)
    "FEED_MM_MIN": 800.0,          # example value
    "RPM": 10000.0,                # example value
    "DIALECT": "cl",               # neutral CL text. "" = the robot's own (RAPID, KRL): the example spindle states no
                                   # mass, so that post is refused until the owner gives the real mass (by design)
    "KUKA_GENERATION": "KR C4",
    "OUT_DIR": "",
}


# The cell's cable allowance (owner's ruling of 2026-11-24: without cable data nothing is posted). EXAMPLE values so
# this example can post, NOT a measurement of any real cell: 270 deg is the joint restriction of Carlson et al. 2016
# (Procedia CIRP 44) for another robot and dress pack. Enter your own: a limit measured by jogging the robot, or the
# five dressing measurements (docs/STATUE_MILLING.md, studio.cell_limits).
# The refusal this example expects with ROUGH off (studio.stock_guard.wrap): the finishing step has no stone model.
NO_STONE_MODEL = ("no stone model to measure the tool's engagement against (no roughing step before it): the "
                  "engagement rule refuses every cut sample")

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


def make_finial_stl(path, height, radius, segments):
    """A closed solid of revolution (mm, z up, base on z = 0) as a binary STL: plinth, waist, ball."""
    import numpy as np
    zs = np.linspace(0.0, height, 13)
    t = zs / height
    rs = radius * (0.9 - 0.45 * np.sin(np.pi * t) ** 2 + 0.35 * np.exp(-((t - 0.8) / 0.12) ** 2))
    rs[0] = rs[1] = radius
    a = np.linspace(0.0, 2 * np.pi, int(segments), endpoint=False)
    ring = [np.stack([r * np.cos(a), r * np.sin(a), np.full_like(a, z)], 1) for r, z in zip(rs, zs)]
    tris = []
    n = len(a)
    for k in range(len(ring) - 1):
        lo, hi = ring[k], ring[k + 1]
        for i in range(n):
            j = (i + 1) % n
            tris += [(lo[i], lo[j], hi[j]), (lo[i], hi[j], hi[i])]
    for z_ring, up in ((ring[0], False), (ring[-1], True)):
        c = z_ring.mean(0)
        for i in range(n):
            j = (i + 1) % n
            tris.append((c, z_ring[i], z_ring[j]) if up else (c, z_ring[j], z_ring[i]))
    T = np.asarray(tris, dtype=np.float32)
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = nrm, T
    with open(path, "wb") as f:
        f.write(b"lithocam skill example finial".ljust(80, b" "))
        f.write(np.uint32(len(T)).tobytes())
        f.write(rec.tobytes())
    return path


def main():
    P = _params(PARAMS)
    _bootstrap()
    import math
    import tempfile
    import time
    from pathlib import Path
    from lithocam.studio import api

    t0 = time.perf_counter()
    out = Path(P["OUT_DIR"] or tempfile.mkdtemp(prefix="lithocam_statue_"))
    out.mkdir(parents=True, exist_ok=True)
    try:
        s = api.Session(P["ROBOT"], material="granite")
        s.set_cable_allowance(EXAMPLE_CABLE)            # EXAMPLE values, see EXAMPLE_CABLE
        s.set_body_clearance(EXAMPLE_BODY_CLEARANCE)     # EXAMPLE values, see EXAMPLE_BODY_CLEARANCE
        if P["ROBOT"].startswith("kr"):
            s.set_generation(P["KUKA_GENERATION"], note="ops_statue_small PARAMS")
        s.set_work_frame(P["WORK_XYZ_M"])
        s.set_turntable(diameter=P["TURNTABLE_DIAMETER_M"])
        s.load_part(make_finial_stl(str(out / "finial.stl"), P["HEIGHT_MM"], P["RADIUS_MM"], P["SEGMENTS"]),
                    stock_margin=5.0)
        home = [math.degrees(v) for v in api.program.HOME[P["ROBOT"]]]
        p = s.program("Statue")
        p.add("set_tool", tool=P["ROUGH_TOOL"] if P["ROUGH"] else P["FINISH_TOOL"])
        p.add("movej", joints=home)
        if P["ROUGH"]:
            p.add("statue_rough", tool=P["ROUGH_TOOL"], setups=P["SETUPS"], index=int(P["SETUP_INDEX"]),
                  stepdown=P["ROUGH_STEPDOWN_MM"], stepover=P["ROUGH_STEPOVER_MM"], feed=P["FEED_MM_MIN"],
                  rpm=P["RPM"], table_radius=P["TURNTABLE_DIAMETER_M"] * 500.0)
            p.add("set_tool", tool=P["FINISH_TOOL"])
        p.add("statue_finish5", tool=P["FINISH_TOOL"], stepover=P["FINISH_STEPOVER_MM"], table="index",
              table_deg=0.0, sector_deg=P["FINISH_SECTOR_DEG"], feed=P["FEED_MM_MIN"], rpm=P["RPM"],
              table_radius=P["TURNTABLE_DIAMETER_M"] * 500.0)
        p.add("movej", joints=home)
        # EXAMPLE link limits, unwind data, safe height and approach (studio.link_limits; no default)
        from lithocam.studio.link_limits import set_example_link_data
        set_example_link_data(s.station)
        r = s.simulate("Statue", collisions=True)
        print(r.summary())
        for e in r.errors[:3]:
            print("  error:", e.splitlines()[0][:160])
        station = s.save(str(out / "statue_small.lcs.json"))
        # Expected with ROUGH off: the engagement rule refuses the finishing step (no stone model, see the docstring)
        # and nothing else is wrong. Then the Post gate must refuse the plan, and this example prints NOT POSTED.
        errs = [str(e).splitlines()[0] for e in r.errors]
        codes = sorted({getattr(i, "code", "") for i in r.issues if getattr(i, "severity", "") == "error"})
        if not P["ROUGH"] and errs and all(NO_STONE_MODEL in e for e in errs) and codes == ["ERROR"]:
            try:
                s.post("Statue", P["DIALECT"], sim_only=True)
            except api.ApiError as e:
                if NO_STONE_MODEL not in str(e):
                    raise SystemExit("FIX: refused for another reason: " + str(e).splitlines()[0])
                print("NOT POSTED ops_statue_small (stone_engagement): {} ({} samples, {:.1f} s). Station {}".format(
                    errs[0].split(": ", 1)[-1], r.samples, time.perf_counter() - t0, station))
                return
            raise SystemExit("FIX: the engagement rule refused every cut sample but the plan was posted")
        if not r.ok:
            raise SystemExit("FIX: statue plan not OK; run lc_check.py station {}".format(station))
        text = s.post("Statue", P["DIALECT"], sim_only=True)
    except api.ApiError as e:
        raise SystemExit("FIX: " + str(e).splitlines()[0])
    # the one program writer: read back from disk before it is moved into place (round 7, decision 3)
    from lithocam.studio import program as _program, progwrite
    try:
        progwrite.write_files([(out / "Statue.txt", text)], (out / "Statue.txt").stem)
    except _program.PostRefused as e:
        raise SystemExit("FIX: " + str(e).splitlines()[0])
    print("PASS ops_statue_small: " + ("statue_rough + " if P["ROUGH"] else "") + "statue_finish5 on {}, {} samples, {} posted lines, {:.1f} s. "
          "Station {}".format(P["ROBOT"], r.samples, len(text.splitlines()), time.perf_counter() - t0, station))


if __name__ == "__main__":
    main()
