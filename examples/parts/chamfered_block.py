# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Chamfered block (an ashlar or plinth block): a box with chamfered arrises.

    python chamfered_block.py [--set KEY=VALUE ...] [--out FILE.step] [--params]

Needs build123d (Apache-2.0) and its OpenCascade wheel, an optional install kept out of the lithocam environment
(docs/PART_MODELLING.md). Units mm. The part lies on z = 0. All sizes are example values, not from a standard.
The last line printed is `PASS <file> <LxWxH mm> <faces> <edges>`, or `FAIL <reason>` with exit status 1.
"""
# ---------------------------------------------------------------- PARAMS (mm; every value is an example value)
PARAMS = {
    "length": 400.0,           # x
    "width": 250.0,            # y
    "height": 150.0,           # z
    "chamfer": 10.0,           # 45 degree chamfer leg on the arrises
    "chamfer_vertical": True,  # chamfer the four vertical arrises too
    "chamfer_bottom": False,   # chamfer the bottom arrises (an undercut when the block lies on its bed)
    "origin": "corner",        # corner: min corner at 0,0,0; center: xy centre on 0,0, bottom on z = 0
}


def check(p):
    if min(p["length"], p["width"], p["height"]) <= 0:
        raise ValueError("length, width and height must be > 0")
    if not 0 < p["chamfer"] < min(p["length"], p["width"], p["height"]) / 2:
        raise ValueError("chamfer must be > 0 and below half the smallest side ({:g})".format(
            min(p["length"], p["width"], p["height"]) / 2))


def build(p):
    from build123d import Align, Axis, Box, chamfer
    L, W, H, c = p["length"], p["width"], p["height"], p["chamfer"]
    part = Box(L, W, H, align=(Align.MIN, Align.MIN, Align.MIN))
    edges = [e for e in part.edges() if abs(e.center().Z - H) < 1e-6]
    if p["chamfer_bottom"]:
        edges += [e for e in part.edges() if abs(e.center().Z) < 1e-6]
    if p["chamfer_vertical"]:
        edges += list(part.edges().filter_by(Axis.Z))
    return chamfer(edges, length=c)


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
