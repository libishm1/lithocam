# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Voussoir: one wedge stone of a segmental or semicircular arch, from the span, rise, ring thickness and stone count.

    python voussoir.py [--set KEY=VALUE ...] [--out FILE.step] [--params]

Needs build123d (Apache-2.0) and its OpenCascade wheel, an optional install kept out of the lithocam environment
(docs/PART_MODELLING.md). Units mm. All sizes are example values, not from a standard.

Geometry (plane geometry only, no physical constant): the intrados is the circle through the two springing points
and the crown, so its radius is R = (span^2 / 4 + rise^2) / (2 rise) (chord and sagitta), and the arch subtends
2 a with sin a = span / (2 R). `rise` = span / 2 gives a semicircular arch. The arch is cut into `count` equal angles by
radial joints. Stone `index` (0 at the left springing; -1 = the middle stone, the keystone when count is odd) spans
the radii R (intrados) to R + `ring` (extrados) and is `depth` thick through the wall.

`pose` sets how the stone sits on the table:
- `bed` (default): on its lower bed joint, the wall depth along y. The intrados and the extrados are cylinders with
  horizontal rulings, so a wire bow saw from above can cut them, the arch faces and the upper joint.
- `face`: on its arch face (the arch plane is the xy plane, the wall depth along z). Every other face is vertical,
  but each vertical ruling ends on the table, where a bow saw cannot pass under the stone.
The last line printed is `PASS <file> <LxWxH mm> <faces> <edges>`, or `FAIL <reason>` with exit status 1.
"""
# ---------------------------------------------------------------- PARAMS (mm; every value is an example value)
PARAMS = {
    "span": 1200.0,            # clear span between the springings (intrados chord)
    "rise": 300.0,             # intrados rise at the crown; at most span / 2
    "ring": 250.0,             # radial thickness of the arch ring (intrados to extrados)
    "depth": 300.0,            # through the wall
    "count": 9,                # number of voussoirs in the arch
    "index": -1,               # 0 = left springer ... count - 1; -1 = the middle stone
    "pose": "bed",             # bed: on the lower bed joint, depth along y; face: on the arch face, depth along z
    "origin": "center",        # center: xy centre on 0,0 (the turntable axis), bottom on z = 0; corner: min at 0,0,0
}


def arch(p):
    """(R, a): the intrados radius and the half angle (radians) of the arch."""
    import math
    s, h = p["span"], p["rise"]
    R = (s * s / 4 + h * h) / (2 * h)
    return R, math.asin(min(1.0, s / (2 * R)))


def check(p):
    for k in ("span", "rise", "ring", "depth"):
        if p[k] <= 0:
            raise ValueError("{} must be > 0".format(k))
    if p["rise"] > p["span"] / 2 + 1e-9:
        raise ValueError("rise {:g} must be at most span / 2 = {:g} (segmental or semicircular arch)".format(
            p["rise"], p["span"] / 2))
    if p["count"] < 3:
        raise ValueError("count must be >= 3")
    if not (p["index"] == -1 or 0 <= p["index"] < p["count"]):
        raise ValueError("index must be -1 or 0 .. count - 1")
    if p["pose"] not in ("bed", "face"):
        raise ValueError("pose must be bed or face (got '{}')".format(p["pose"]))


def build(p):
    import math
    from build123d import BuildLine, BuildSketch, Line, Plane, Rot, ThreePointArc, extrude, make_face
    R, a = arch(p)
    n = p["count"]
    k = n // 2 if p["index"] == -1 else p["index"]
    t0, t1 = -a + 2 * a * k / n, -a + 2 * a * (k + 1) / n          # angles from the vertical
    tm = (t0 + t1) / 2
    Ro = R + p["ring"]

    def pt(rho, t):
        return (rho * math.sin(t), rho * math.cos(t))
    with BuildSketch(Plane.XY) as sk:
        with BuildLine():
            ThreePointArc(pt(R, t0), pt(R, tm), pt(R, t1))           # intrados
            Line(pt(R, t1), pt(Ro, t1))                               # joint
            ThreePointArc(pt(Ro, t1), pt(Ro, tm), pt(Ro, t0))        # extrados
            Line(pt(Ro, t0), pt(R, t0))                               # joint
        make_face()
    part = extrude(sk.sketch, amount=p["depth"])
    if p["pose"] == "bed":
        # turn the lower joint (the radius at angle t0 from the vertical) onto +x, then stand the arch plane up: the
        # joint lies on z = 0 with the stone above it, and the wall depth runs along y
        part = Rot(-90, 0, 0) * (Rot(0, 0, math.degrees(t0) - 90.0) * part)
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
