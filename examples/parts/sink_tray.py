# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Sink tray: a slab with a round-cornered pocket, a drain groove along its floor and a drain hole through the slab.

    python sink_tray.py [--set KEY=VALUE ...] [--out FILE.step] [--params]

Needs build123d (Apache-2.0) and its OpenCascade wheel, an optional install kept out of the lithocam environment
(docs/PART_MODELLING.md). Units mm. All sizes are example values, not from a standard.

The pocket is centred on the slab. The drain groove is a round-bottomed channel (radius `groove_radius`, depth
`groove_depth` below the pocket floor) along x on the pocket's centre line, from `groove_start` in from the pocket's
-x wall to the drain hole. The drain hole (diameter `drain_diameter`, 0 = none) goes through the slab with its centre
`drain_offset` in from the pocket's +x wall. A floor slope is not modelled.
The last line printed is `PASS <file> <LxWxH mm> <faces> <edges>`, or `FAIL <reason>` with exit status 1.
"""
# ---------------------------------------------------------------- PARAMS (mm; every value is an example value)
PARAMS = {
    "length": 500.0,           # x
    "width": 350.0,            # y
    "thickness": 50.0,         # z
    "pocket_length": 400.0,    # x
    "pocket_width": 250.0,     # y
    "pocket_depth": 20.0,      # from the top face
    "corner_radius": 30.0,     # vertical pocket corners
    "groove_radius": 8.0,      # drain groove section radius
    "groove_depth": 6.0,       # below the pocket floor, at most groove_radius
    "groove_start": 40.0,      # from the pocket's -x wall to the groove's rounded start
    "drain_diameter": 40.0,    # through hole; 0 = no hole (the groove then stops drain_offset from the +x wall)
    "drain_offset": 50.0,      # from the pocket's +x wall to the drain centre
    "origin": "corner",        # corner: min corner at 0,0,0; center: xy centre on 0,0, bottom on z = 0
}


def check(p):
    for k in ("length", "width", "thickness", "pocket_length", "pocket_width", "pocket_depth", "groove_radius",
              "groove_depth", "drain_offset"):
        if p[k] <= 0:
            raise ValueError("{} must be > 0".format(k))
    if p["pocket_length"] >= p["length"] or p["pocket_width"] >= p["width"]:
        raise ValueError("the pocket must be smaller than the slab")
    if p["pocket_depth"] + p["groove_depth"] >= p["thickness"]:
        raise ValueError("pocket_depth + groove_depth must be below the thickness")
    if not 0 < p["corner_radius"] < min(p["pocket_length"], p["pocket_width"]) / 2:
        raise ValueError("corner_radius must be > 0 and below half the pocket's smaller side")
    if p["groove_depth"] > p["groove_radius"]:
        raise ValueError("groove_depth must not exceed groove_radius")
    if 2 * p["groove_radius"] >= p["pocket_width"] or p["drain_diameter"] >= p["pocket_width"]:
        raise ValueError("groove and drain must be narrower than the pocket")
    if p["drain_diameter"] < 0:
        raise ValueError("drain_diameter must be >= 0")
    if p["drain_diameter"] and p["drain_diameter"] / 2 > p["drain_offset"]:
        raise ValueError("the drain hole cuts the pocket wall: drain_diameter / 2 must be at most drain_offset")
    x_start = p["groove_start"] + p["groove_radius"]
    x_end = p["pocket_length"] - p["drain_offset"]
    if p["groove_start"] < 0 or x_start >= x_end:
        raise ValueError("the groove has no length: groove_start + groove_radius must be below "
                         "pocket_length - drain_offset")


def build(p):
    from build123d import Align, Box, BuildSketch, Cylinder, Plane, Pos, RectangleRounded, Rot, Sphere, extrude
    L, W, T = p["length"], p["width"], p["thickness"]
    PL, PW, PD = p["pocket_length"], p["pocket_width"], p["pocket_depth"]
    part = Box(L, W, T, align=(Align.MIN, Align.MIN, Align.MIN))
    with BuildSketch(Plane.XY.offset(T - PD)) as sk:
        RectangleRounded(PL, PW, p["corner_radius"])
    part = part - Pos(L / 2, W / 2, 0) * extrude(sk.sketch, amount=PD + 1.0)
    px0 = (L - PL) / 2                                  # the pocket's -x wall
    floor = T - PD
    r = p["groove_radius"]
    zc = floor + r - p["groove_depth"]
    xa = px0 + p["groove_start"] + r                    # centre of the groove's rounded start
    xb = px0 + PL - p["drain_offset"]                   # drain centre: the groove ends there
    groove = Pos((xa + xb) / 2, W / 2, zc) * Rot(0, 90, 0) * Cylinder(r, xb - xa, align=(Align.CENTER,) * 3)
    groove = groove + Pos(xa, W / 2, zc) * Sphere(r)
    if p["drain_diameter"] <= 0:
        groove = groove + Pos(xb, W / 2, zc) * Sphere(r)
    part = part - groove
    if p["drain_diameter"] > 0:
        part = part - Pos(xb, W / 2, -1.0) * Cylinder(p["drain_diameter"] / 2, T + 2.0,
                                                      align=(Align.CENTER, Align.CENTER, Align.MIN))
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
