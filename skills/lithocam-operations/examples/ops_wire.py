# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Diamond wire on a turntable: the ruled faces of a twisted column (a test part shipped in the repo) cut with a bow
saw on the robot. Reports the pieces each cut frees and the operator stops they get, then posts.

    python ops_wire.py
    python ops_wire.py --set FACES="1,3" --set PIECE_MASS_LIMIT_KG=25

It opens the shipped station examples/studio/wire_turntable_<ROBOT>.lcs.json (part and ruled faces under
python/tests/data). For your own part, the ruled faces come from `python -m lithocam.ruled part.step --json`
(needs the `ruled` extra). Simulation only; a PASS is not proof of clearance until the owner checks it by eye.
"""
PARAMS = {
    "ROBOT": "ur10e",              # ur10e (440 mm bow) or kr120 (800 mm bow): the shipped stations. On 2026-11-21
                                   # the kr120 station planned 6 unreachable samples and the ur10e one 5 errors with
                                   # FACES=all; ur10e with faces 1,2 plans clean
    "FACES": "1,2",                # all, or face indices 1,4,7
    "MAX_STEP_DEG": 30.0,          # largest joint step between wire samples
    "PIECE_MASS_LIMIT_KG": 0.0,    # 0 = no limit; a heavier freed piece refuses posting (ask the owner)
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
    import tempfile
    import time
    from pathlib import Path
    import lithocam
    from lithocam.studio import api

    repo = Path(lithocam.__file__).resolve().parents[3]
    t0 = time.perf_counter()
    out = Path(P["OUT_DIR"] or tempfile.mkdtemp(prefix="lithocam_wire_"))
    out.mkdir(parents=True, exist_ok=True)
    try:
        s = api.Session.open(str(repo / "examples" / "studio" / "wire_turntable_{}.lcs.json".format(P["ROBOT"])))
        s.set_cable_allowance(EXAMPLE_CABLE)            # EXAMPLE values, see EXAMPLE_CABLE
        s.set_body_clearance(EXAMPLE_BODY_CLEARANCE)     # EXAMPLE values, see EXAMPLE_BODY_CLEARANCE
        if P["ROBOT"].startswith("kr"):
            s.set_generation(P["KUKA_GENERATION"], note="ops_wire PARAMS")
        name = s.programs()[0]
        prog = s.program(name)
        for i, st in enumerate(prog.list()):
            if st["kind"] == "wire_ruled":
                prog.set(i, faces=str(P["FACES"]), max_step_deg=P["MAX_STEP_DEG"],
                         piece_mass_limit_kg=P["PIECE_MASS_LIMIT_KG"])
        # EXAMPLE link limits, unwind data, safe height and approach (studio.link_limits; no default)
        from lithocam.studio.link_limits import set_example_link_data
        set_example_link_data(s.station)
        r = s.simulate(name, collisions=True)
        print(r.summary())
        for pc in r.pieces[:6]:
            print("  freed piece {}: {:.2f} kg, state {}".format(pc.get("id"), float(pc.get("mass_kg") or 0.0),
                                                              pc.get("state")))
        for e in r.errors[:3]:
            print("  error:", e.splitlines()[0][:160])
        if not r.ok:
            raise SystemExit("FIX: wire plan not OK ({} errors); run lc_check.py station on the station".format(
                len(r.errors)))
        text = s.post(name, sim_only=True)
    except api.ApiError as e:
        raise SystemExit("FIX: " + str(e).splitlines()[0])
    # the one program writer: read back from disk before it is moved into place (round 7, decision 3)
    from lithocam.studio import program as _program, progwrite
    try:
        progwrite.write_files([(out / (name + ".txt"), text)], (out / (name + ".txt")).stem)
    except _program.PostRefused as e:
        raise SystemExit("FIX: " + str(e).splitlines()[0])
    print("PASS ops_wire: wire_ruled on {}, {} samples, {} freed piece(s), {} posted lines, {:.1f} s".format(
        P["ROBOT"], r.samples, len(r.pieces), len(text.splitlines()), time.perf_counter() - t0))


if __name__ == "__main__":
    main()
