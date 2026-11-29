# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cornice moulding: a classical profile (top band, ogee, quirk step, fillet, cove, bottom band) swept along a line.

    python cornice_moulding.py [--set KEY=VALUE ...] [--out FILE.step] [--params]

Needs build123d (Apache-2.0) and its OpenCascade wheel, an optional install kept out of the lithocam environment
(docs/PART_MODELLING.md). Units mm. All sizes are example values, not from a standard.

The stone lies on its back (the wall face down, z = 0) with the profile facing up, the way a moulding is milled on a
3-axis or robot cell. The profile is a single-valued height z(y): every point is reachable from above. The sweep runs
along x, so raster passes along x follow the moulding. The profile, along y from the top band:
band (flat), ogee (a convex quarter arc then a concave quarter arc of `ogee_radius`), fillet (flat), quirk (a
vertical step), cove (a concave quarter arc of `cove_radius`), bottom band (flat to y = depth).
The last line printed is `PASS <file> <LxWxH mm> <faces> <edges>`, or `FAIL <reason>` with exit status 1.
"""
# ---------------------------------------------------------------- PARAMS (mm; every value is an example value)
PARAMS = {
    "length": 1000.0,          # x, along the sweep
    "depth": 200.0,            # y, across the profile
    "height": 150.0,           # z at the top band (the stone's thickness there)
    "band": 30.0,              # width of the top band
    "ogee_radius": 35.0,       # each of the two ogee arcs; the ogee drops 2 x this and runs 2 x this along y
    "fillet": 15.0,            # flat between the ogee and the quirk
    "quirk": 10.0,             # vertical step down before the cove
    "cove_radius": 25.0,       # concave quarter arc
    "origin": "corner",        # corner: min corner at 0,0,0; center: xy centre on 0,0, bottom on z = 0
}


def check(p):
    for k in ("length", "depth", "height", "band", "ogee_radius", "cove_radius"):
        if p[k] <= 0:
            raise ValueError("{} must be > 0".format(k))
    if p["fillet"] < 0 or p["quirk"] < 0:
        raise ValueError("fillet and quirk must be >= 0")
    run = p["band"] + 2 * p["ogee_radius"] + p["fillet"] + p["cove_radius"]
    if run >= p["depth"]:
        raise ValueError("band + 2 ogee_radius + fillet + cove_radius = {:g} must be below depth {:g}".format(
            run, p["depth"]))
    drop = 2 * p["ogee_radius"] + p["quirk"] + p["cove_radius"]
    if drop >= p["height"]:
        raise ValueError("2 ogee_radius + quirk + cove_radius = {:g} must be below height {:g}".format(
            drop, p["height"]))


def profile_points(p):
    """The closed profile in the (y, z) plane as segments: ('line', a, b) or ('arc', a, mid, b)."""
    import math
    H, D = p["height"], p["depth"]
    r1, r2 = p["ogee_radius"], p["cove_radius"]
    s = math.sqrt(0.5)
    y0 = p["band"]
    segs = [("line", (0.0, 0.0), (D, 0.0))]
    z_end = H - 2 * r1 - p["quirk"] - r2
    y_cove = y0 + 2 * r1 + p["fillet"]
    segs.append(("line", (D, 0.0), (D, z_end)))
    segs.append(("line", (D, z_end), (y_cove + r2, z_end)))
    # cove, from its bottom (y_cove + r2, z_end) back up to (y_cove, z_end + r2); centre (y_cove + r2, z_end + r2)
    cy, cz = y_cove + r2, z_end + r2
    segs.append(("arc", (cy, z_end), (cy - r2 * s, cz - r2 * s), (y_cove, cz)))
    z_fil = H - 2 * r1
    if p["quirk"] > 0:
        segs.append(("line", (y_cove, cz), (y_cove, z_fil)))
    if p["fillet"] > 0:
        segs.append(("line", (y_cove, z_fil), (y0 + 2 * r1, z_fil)))
    # ogee, concave half: from (y0 + 2 r1, H - 2 r1) to (y0 + r1, H - r1); centre (y0 + 2 r1, H - r1)
    cy, cz = y0 + 2 * r1, H - r1
    segs.append(("arc", (y0 + 2 * r1, z_fil), (cy - r1 * s, cz - r1 * s), (y0 + r1, cz)))
    # ogee, convex half: from (y0 + r1, H - r1) to (y0, H); centre (y0, H - r1)
    cy, cz = y0, H - r1
    segs.append(("arc", (y0 + r1, cz), (cy + r1 * s, cz + r1 * s), (y0, H)))
    segs.append(("line", (y0, H), (0.0, H)))
    segs.append(("line", (0.0, H), (0.0, 0.0)))
    return segs


def build(p):
    from build123d import BuildLine, BuildSketch, Line, Plane, ThreePointArc, extrude, make_face
    with BuildSketch(Plane.YZ) as sk:                  # local (u, v) = global (y, z); normal +x
        with BuildLine():
            for s in profile_points(p):
                if s[0] == "line":
                    Line(s[1], s[2])
                else:
                    ThreePointArc(s[1], s[2], s[3])
        make_face()
    return extrude(sk.sketch, amount=p["length"])      # a sweep along a straight line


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
