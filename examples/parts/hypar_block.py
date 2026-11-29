# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Hypar block: a block whose top is a hyperbolic paraboloid, a doubly ruled surface a diamond wire cuts along a line.

    python hypar_block.py [--set KEY=VALUE ...] [--out FILE.step] [--params]

Needs build123d (Apache-2.0) and its OpenCascade wheel, an optional install kept out of the lithocam environment
(docs/PART_MODELLING.md). Units mm. All sizes are example values, not from a standard.

The base is a `length` x `width` rectangle on z = 0. The top surface passes through the four corner heights
`h_00` (x = 0, y = 0), `h_10` (x = length, y = 0), `h_01` (x = 0, y = width) and `h_11` (x = length, y = width), and is
the ruled loft between the straight top edges at x = 0 and x = length. When h_00 + h_11 differs from h_10 + h_01 the
top is twisted: a hyperbolic paraboloid z = h_00 + (h_10 - h_00) u + (h_01 - h_00) v + (h_00 - h_10 - h_01 + h_11) u v
(u = x / length, v = y / width), straight along every line of constant u and of constant v. Equal sums give a plane.
The four sides are vertical. Every face is ruled, so a wire saw can cut the part from a block in straight sweeps.
The last line printed is `PASS <file> <LxWxH mm> <faces> <edges>`, or `FAIL <reason>` with exit status 1.
"""
# ---------------------------------------------------------------- PARAMS (mm; every value is an example value)
PARAMS = {
    "length": 400.0,           # x
    "width": 300.0,            # y
    "h_00": 150.0,             # top height at x = 0, y = 0
    "h_10": 250.0,             # top height at x = length, y = 0
    "h_01": 250.0,             # top height at x = 0, y = width
    "h_11": 150.0,             # top height at x = length, y = width
    "origin": "center",        # center: xy centre on 0,0 (the turntable axis), bottom on z = 0; corner: min at 0,0,0
}


def check(p):
    for k in ("length", "width", "h_00", "h_10", "h_01", "h_11"):
        if p[k] <= 0:
            raise ValueError("{} must be > 0".format(k))


def build(p):
    from build123d import BuildSketch, Plane, Polygon, loft
    L, W = p["length"], p["width"]

    def section(x, h0, h1):                            # the quadrilateral in the plane x = const
        with BuildSketch(Plane.YZ.offset(x)) as s:     # local (u, v) = global (y, z)
            Polygon((0, 0), (W, 0), (W, h1), (0, h0), align=None)
        return s.sketch
    return loft([section(0.0, p["h_00"], p["h_01"]), section(L, p["h_10"], p["h_11"])], ruled=True)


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
