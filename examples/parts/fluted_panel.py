# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Fluted panel: a slab with parallel stopped flutes (round-bottomed grooves with rounded ends), as on a pilaster face.

    python fluted_panel.py [--set KEY=VALUE ...] [--out FILE.step] [--params]

Needs build123d (Apache-2.0) and its OpenCascade wheel, an optional install kept out of the lithocam environment
(docs/PART_MODELLING.md). Units mm. All sizes are example values, not from a standard.

The flutes run along x. Each flute is the trace of a ball of `flute_radius` whose centre sits
`flute_radius - flute_depth` above the top face, so a flute is a circular segment in section and ends in a spherical
cap, the shape a ball-end mill of that radius leaves. `flute_depth` = `flute_radius` gives half-round flutes.
The last line printed is `PASS <file> <LxWxH mm> <faces> <edges>`, or `FAIL <reason>` with exit status 1.
"""
# ---------------------------------------------------------------- PARAMS (mm; every value is an example value)
PARAMS = {
    "length": 600.0,           # x, along the flutes
    "width": 400.0,            # y
    "thickness": 40.0,         # z
    "flutes": 7,               # number of flutes
    "flute_radius": 12.0,      # radius of the flute section and of its end caps
    "flute_depth": 10.0,       # depth below the top face, at most flute_radius
    "pitch": 50.0,             # centre-to-centre spacing; the flute group is centred across the width
    "end_margin": 60.0,        # from each panel end to the end of the flute (the cap's far point)
    "origin": "corner",        # corner: min corner at 0,0,0; center: xy centre on 0,0, bottom on z = 0
}


def check(p):
    for k in ("length", "width", "thickness", "flute_radius", "flute_depth", "pitch"):
        if p[k] <= 0:
            raise ValueError("{} must be > 0".format(k))
    if p["flutes"] < 1:
        raise ValueError("flutes must be >= 1")
    if p["flute_depth"] > p["flute_radius"]:
        raise ValueError("flute_depth {:g} must not exceed flute_radius {:g}".format(p["flute_depth"],
                                                                                   p["flute_radius"]))
    if p["flute_depth"] >= p["thickness"]:
        raise ValueError("flute_depth must be below the thickness")
    import math
    half_w = math.sqrt(p["flute_radius"] ** 2 - (p["flute_radius"] - p["flute_depth"]) ** 2)   # half width on top
    if 2 * half_w >= p["pitch"] and p["flutes"] > 1:
        raise ValueError("flutes overlap: width on the top face {:.2f} must be below pitch {:g}".format(
            2 * half_w, p["pitch"]))
    span = (p["flutes"] - 1) * p["pitch"] + 2 * half_w
    if span >= p["width"]:
        raise ValueError("the flute group ({:.1f} wide) does not fit the width {:g}".format(span, p["width"]))
    if p["end_margin"] < 0 or 2 * (p["end_margin"] + p["flute_radius"]) >= p["length"]:
        raise ValueError("end_margin must be >= 0 and leave a straight run: 2 (end_margin + flute_radius) < length")


def build(p):
    from build123d import Align, Axis, Box, Cylinder, Pos, Rot, Sphere
    L, W, T = p["length"], p["width"], p["thickness"]
    r, n = p["flute_radius"], p["flutes"]
    zc = T + r - p["flute_depth"]
    x0, x1 = p["end_margin"] + r, L - p["end_margin"] - r          # ball centres at the two ends
    part = Box(L, W, T, align=(Align.MIN, Align.MIN, Align.MIN))
    y_first = W / 2 - (n - 1) * p["pitch"] / 2
    for i in range(n):
        y = y_first + i * p["pitch"]
        cutter = Pos((x0 + x1) / 2, y, zc) * Rot(0, 90, 0) * Cylinder(r, x1 - x0, align=(Align.CENTER,) * 3)
        cutter = cutter + Pos(x0, y, zc) * Sphere(r) + Pos(x1, y, zc) * Sphere(r)
        part = part - cutter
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
