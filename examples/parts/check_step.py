# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Check an exported STEP part before it goes to lithocam: closed solid, face and edge counts, bounding box, smallest
edge, and whether lithocam's own STEP reader loads and tessellates it.

    python check_step.py PART.step [--json OUT.json] [--stl OUT.stl] [--ruled OUT.json] [--deflection MM]

Needs OpenCascade through OCP (the `ruled` extra, or build123d which brings it) and lithocam on the path (PYTHONPATH =
<repo>/python/src). Runs in the modelling environment, not the studio one (docs/PART_MODELLING.md).

--stl writes the triangles of lithocam.mesh (the tessellation the milling steps use; the studio's load_part reads
STL). --ruled writes the ruled-face analysis of lithocam.ruled (Station.ruled_path, read by the wire_ruled and
disc_ruled steps). The last line is `PASS <file> <LxWxH mm> <faces> <edges> min_edge=<mm>` or `FAIL <reasons>`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _static(cls, name):
    """OCP builds differ: static methods are exposed as `Name_s` or `Name`."""
    return getattr(cls, name + "_s", None) or getattr(cls, name)


def _read(path: str):
    try:
        from lithocam.ruled import read_step                 # lithocam's own reader, when lithocam is importable
        return read_step(path), "lithocam.ruled.read_step"
    except ImportError:
        pass
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    r = STEPControl_Reader()
    if r.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError("cannot read STEP file {}".format(path))
    r.TransferRoots()
    return r.OneShape(), "OCP STEPControl_Reader (lithocam not importable)"


def check(path: str, deflection: float = 0.05) -> dict:
    """Facts about the shape in `path`, plus `ok` and `problems` (empty when ok)."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.BRep import BRep_Tool

    problems = []
    shape, reader = _read(path)

    def unique(s, kind):
        """Distinct sub-shapes (IsSame: the same TShape and location, any orientation). Plain explorers and a dict,
        because some OCP builds bind no TopTools collections."""
        buckets, out = {}, []
        ex = TopExp_Explorer(s, kind)
        while ex.More():
            c = ex.Current()
            b = buckets.setdefault(hash(c), [])
            if not any(c.IsSame(o) for o in b):
                b.append(c)
                out.append(c)
            ex.Next()
        return out
    solids, shells = unique(shape, TopAbs_SOLID), unique(shape, TopAbs_SHELL)
    faces, edges = unique(shape, TopAbs_FACE), unique(shape, TopAbs_EDGE)
    n_solid = len(solids)
    if n_solid != 1:
        problems.append("{} solids (want 1)".format(n_solid))
    valid = bool(BRepCheck_Analyzer(shape).IsValid())
    if not valid:
        problems.append("BRepCheck reports an invalid shape")
    closed = True
    for sh in shells:
        if not _static(BRep_Tool, "IsClosed")(TopoDS.Shell(sh)):
            closed = False
    # every edge must bound two faces (a seam edge is used twice by one face); a free edge means an open shell
    uses = [0] * len(edges)
    for f in faces:
        ex = TopExp_Explorer(f, TopAbs_EDGE)
        while ex.More():
            c = ex.Current()
            for i, e in enumerate(edges):
                if c.IsSame(e):
                    uses[i] += 1
                    break
            ex.Next()
    free = sum(1 for e, n in zip(edges, uses) if n < 2 and not _static(BRep_Tool, "Degenerated")(TopoDS.Edge(e)))
    if free:
        closed = False
    if not closed or not shells:
        problems.append("not closed: {} free edge(s), {} shell(s)".format(free, len(shells)))
    props = GProp_GProps()
    _static(BRepGProp, "VolumeProperties")(shape, props)
    volume = float(props.Mass())
    if volume <= 0:
        problems.append("volume {:.3f} mm3 is not positive (inside out?)".format(volume))
    box = Bnd_Box()
    _static(BRepBndLib, "AddOptimal")(shape, box, False, False)
    lo, hi = box.CornerMin(), box.CornerMax()          # (Bnd_Box.Get is not bound in every OCP build)
    x0, y0, z0, x1, y1, z1 = lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z()
    lengths = []
    for e in edges:
        e = TopoDS.Edge(e)
        if _static(BRep_Tool, "Degenerated")(e):
            continue
        lengths.append(float(_static(GCPnts_AbscissaPoint, "Length")(BRepAdaptor_Curve(e))))
    min_edge = min(lengths) if lengths else 0.0
    out = {
        "file": str(path), "reader": reader, "solids": n_solid, "shells": len(shells),
        "faces": len(faces), "edges": len(lengths), "degenerate_edges": len(edges) - len(lengths),
        "valid": valid, "closed": closed, "free_edges": free,
        "volume_mm3": volume, "bbox_min": [x0, y0, z0], "bbox_max": [x1, y1, z1],
        "size": [x1 - x0, y1 - y0, z1 - z0], "min_edge_mm": min_edge,
    }
    # lithocam's tessellation (what the milling steps cut against)
    try:
        from lithocam.mesh import triangles_from_shape
        tris = triangles_from_shape(shape, deflection)
        out["lithocam_triangles"] = len(tris)
        out["lithocam_loads"] = len(tris) > 0
        out["_tris"] = tris
        if not tris:
            problems.append("lithocam.mesh made no triangles")
    except ImportError as e:
        out["lithocam_loads"] = None
        out["lithocam_note"] = "lithocam not importable ({}); set PYTHONPATH=<repo>/python/src".format(e)
    out["ok"] = not problems
    out["problems"] = problems
    return out


def write_stl(tris, path: str, name: str) -> None:
    from lithocam.mesh import write_stl_ascii
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_stl_ascii(tris, str(path), name)


def write_ruled(step: str, path: str) -> dict:
    """The JSON `python -m lithocam.ruled STEP --json PATH` writes (default Rules); returns it parsed."""
    from lithocam import ruled
    rep = ruled.analyse_step(step)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(rep.to_json(), encoding="utf-8")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step")
    ap.add_argument("--json", help="write the facts as JSON")
    ap.add_argument("--stl", help="write lithocam's tessellation as STL (for Session.load_part)")
    ap.add_argument("--ruled", help="write lithocam.ruled's face analysis as JSON (for Station.ruled_path)")
    ap.add_argument("--deflection", type=float, default=0.05, help="tessellation chord error, mm (default 0.05)")
    a = ap.parse_args(argv)
    if not Path(a.step).exists():
        print("FAIL file not found: {}".format(a.step))
        return 1
    try:
        r = check(a.step, a.deflection)
    except Exception as e:                                   # noqa: BLE001  (an unreadable file is a FAIL line)
        print("FAIL {}: {}".format(type(e).__name__, e))
        return 1
    tris = r.pop("_tris", None)
    if a.stl and tris:
        write_stl(tris, a.stl, Path(a.step).stem)
        r["stl"] = str(a.stl)
    if a.ruled:
        rep = write_ruled(a.step, a.ruled)
        faces = rep.get("faces", []) if isinstance(rep, dict) else rep
        r["ruled"] = str(a.ruled)
        r["ruled_faces"] = len(faces)
        r["ruled_labels"] = {}
        for f in faces:
            lab = f.get("label", "?") if isinstance(f, dict) else "?"
            r["ruled_labels"][lab] = r["ruled_labels"].get(lab, 0) + 1
    for k in ("reader", "solids", "shells", "faces", "edges", "valid", "closed", "free_edges", "volume_mm3",
              "min_edge_mm", "lithocam_triangles", "ruled_faces", "ruled_labels"):
        if k in r:
            v = r[k]
            print("{:<20} {}".format(k, "{:.3f}".format(v) if isinstance(v, float) else v))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(r, indent=1), encoding="utf-8")
    s = r["size"]
    if r["ok"]:
        print("PASS {} {:.1f}x{:.1f}x{:.1f} {} {} min_edge={:.3f}".format(a.step, s[0], s[1], s[2], r["faces"],
                                                                         r["edges"], r["min_edge_mm"]))
        return 0
    print("FAIL " + "; ".join(r["problems"]))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
