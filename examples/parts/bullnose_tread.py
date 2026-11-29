# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Bullnose step tread: a stair tread with a rounded front edge (nosing) and stopped anti-slip grooves.

    python bullnose_tread.py [--set KEY=VALUE ...] [--out FILE.step] [--params]

Needs build123d (Apache-2.0) and its OpenCascade wheel, an optional install kept out of the lithocam environment
(docs/PART_MODELLING.md). Units mm. All sizes are example values, not from a standard. The default 1000 x 300 x 40
tread and the 5 x 3 grooves follow lithocam's own test part python/tests/data/make_parts.py (stair_tread).

The front edge is at y = 0 and runs along x. `nose_radius` rounds the top and the bottom front arrises; at half the
thickness (the default) the two arcs meet and the nosing is a full half round (a full bullnose). The grooves run along
x, stop `groove_end_margin` from each end, and sit `groove_offset`, `groove_offset + groove_pitch`, ... from the front.
The last line printed is `PASS <file> <LxWxH mm> <faces> <edges>`, or `FAIL <reason>` with exit status 1.
"""
# ---------------------------------------------------------------- PARAMS (mm; every value is an example value)
PARAMS = {
    "length": 1000.0,          # x, along the nosing
    "going": 300.0,            # y, front to back
    "thickness": 40.0,         # z
    "nose_radius": 20.0,       # at most thickness / 2; thickness / 2 = full bullnose
    "grooves": 2,              # anti-slip grooves, 0 = none
    "groove_width": 5.0,
    "groove_depth": 3.0,
    "groove_offset": 30.0,     # front (y = 0) to the first groove's near side
    "groove_pitch": 15.0,      # near side to near side
    "groove_end_margin": 50.0,  # from each end of the tread
    "origin": "corner",        # corner: min corner at 0,0,0; center: xy centre on 0,0, bottom on z = 0
}


def check(p):
    for k in ("length", "going", "thickness", "nose_radius"):
        if p[k] <= 0:
            raise ValueError("{} must be > 0".format(k))
    if p["nose_radius"] > p["thickness"] / 2 + 1e-9:
        raise ValueError("nose_radius {:g} must be at most thickness / 2 = {:g}".format(p["nose_radius"],
                                                                                       p["thickness"] / 2))
    if p["nose_radius"] >= p["going"]:
        raise ValueError("nose_radius must be below the going")
    if p["grooves"] < 0:
        raise ValueError("grooves must be >= 0")
    if p["grooves"]:
        if p["groove_width"] <= 0 or not 0 < p["groove_depth"] < p["thickness"]:
            raise ValueError("groove_width must be > 0 and groove_depth between 0 and the thickness")
        if p["groove_offset"] < p["nose_radius"]:
            raise ValueError("groove_offset must be at least nose_radius (the grooves sit on the flat top)")
        if p["grooves"] > 1 and p["groove_pitch"] <= p["groove_width"]:
            raise ValueError("groove_pitch must exceed groove_width")
        last = p["groove_offset"] + (p["grooves"] - 1) * p["groove_pitch"] + p["groove_width"]
        if last >= p["going"]:
            raise ValueError("the grooves run past the back edge ({:g} >= going {:g})".format(last, p["going"]))
        if p["groove_end_margin"] < 0 or 2 * p["groove_end_margin"] >= p["length"]:
            raise ValueError("groove_end_margin must be >= 0 and below length / 2")


def build(p):
    from build123d import Align, Box, BuildLine, BuildSketch, Line, Plane, Pos, ThreePointArc, extrude, make_face
    L, G, T, r = p["length"], p["going"], p["thickness"], p["nose_radius"]
    s = 0.5 ** 0.5
    full = abs(r - T / 2) < 1e-9
    with BuildSketch(Plane.YZ) as sk:                  # local (u, v) = global (y, z); normal +x
        with BuildLine():
            Line((r, 0), (G, 0))
            Line((G, 0), (G, T))
            Line((G, T), (r, T))
            if full:
                ThreePointArc((r, T), (0, T / 2), (r, 0))
            else:
                ThreePointArc((r, T), (r - r * s, T - r + r * s), (0, T - r))
                Line((0, T - r), (0, r))
                ThreePointArc((0, r), (r - r * s, r - r * s), (r, 0))
        make_face()
    part = extrude(sk.sketch, amount=L)
    m = p["groove_end_margin"]
    for i in range(p["grooves"]):
        y = p["groove_offset"] + i * p["groove_pitch"]
        part = part - Pos(m, y, T - p["groove_depth"]) * Box(L - 2 * m, p["groove_width"], p["groove_depth"] + 1.0,
                                                            align=(Align.MIN, Align.MIN, Align.MIN))
    return part


# ---------------------------------------------------------------- command line (the same block in every recipe)
def _main(argv=None):
    import argparse
    import json
    import sys
    from pathlib import Path
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a PARAMS entry")
    ap.add_argument("--out", default=None, help="STEP file to write (default: <recipe>.step here)")
    ap.add_argument("--params", action="store_true", help="print the parameters as JSON and exit")
    a = ap.parse_args(argv)
    p = dict(PARAMS)
    for kv in a.set:
        k, sep, v = kv.partition("=")
        if not sep or k not in p:
            print("FAIL unknown parameter '{}'. Parameters: {}".format(k, ", ".join(p)))
            return 1
        t = type(PARAMS[k])
        try:
            p[k] = (v.strip().lower() in ("1", "true", "yes", "on")) if t is bool else t(v)
        except ValueError:
            print("FAIL {} must be {} (got '{}')".format(k, t.__name__, v))
            return 1
    if a.params:
        print(json.dumps(p, indent=1))
        return 0
    if p.get("origin") not in ("corner", "center"):
        print("FAIL origin must be corner or center (got '{}')".format(p.get("origin")))
        return 1
    try:
        check(p)
    except ValueError as e:
        print("FAIL " + str(e))
        return 1
    try:
        from build123d import Pos, export_step
    except ImportError:
        print("FAIL build123d is not installed in this Python ({}); see docs/PART_MODELLING.md".format(sys.executable))
        return 1
    part = build(p)
    bb = part.bounding_box()
    if p["origin"] == "center":
        part = Pos(-(bb.min.X + bb.max.X) / 2, -(bb.min.Y + bb.max.Y) / 2, -bb.min.Z) * part
    else:
        part = Pos(-bb.min.X, -bb.min.Y, -bb.min.Z) * part
    solids = part.solids()
    if len(solids) != 1 or not part.is_valid or part.volume <= 0:
        print("FAIL not one valid solid ({} solids, valid {}, volume {:.3f})".format(
            len(solids), part.is_valid, part.volume))
        return 1
    out = Path(a.out) if a.out else Path(Path(__file__).stem + ".step")
    out.parent.mkdir(parents=True, exist_ok=True)
    export_step(part, str(out), timestamp="2026-01-01T00:00:00")     # fixed stamp: the same input, the same file
    bb = part.bounding_box()
    print("volume {:.0f} mm3".format(part.volume))
    print("PASS {} {:.1f}x{:.1f}x{:.1f} {} {}".format(out, bb.size.X, bb.size.Y, bb.size.Z, len(part.faces()),
                                                    len(part.edges())))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
