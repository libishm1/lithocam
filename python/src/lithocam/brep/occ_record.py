# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Backend 1 (OpenCASCADE): the plain-data body record, out (record) and back in (from_record).

The record (schema: lithocam/brep/record.schema.json, checked by lithocam.brep.record.check):

- vertices: {id, point, tolerance}
- edges: {id, curve (curve record, null when degenerated), t_range, vertices [first, last], degenerated, tolerance}
- faces: {id, surface (surface record), orientation, tolerance, loops: [{outer, edges: [{edge, orientation,
  pcurve (2D curve record), t_range}]}]}
- shells: {id, closed, faces: [{face, orientation}]}; solids: {id, shells}; free: {shells, faces} not in a solid
  or shell; bodies as Bodies lists them.

Surface records keep the exact kind: plane, cylinder, cone, sphere, torus ({origin, axis, x_dir, y_dir, ...}),
bspline and bezier (degrees, poles, weights, knots, multiplicities, periodic flags), extrusion and revolution
(their basis curve record), offset (its basis surface record). 2D curve records: line2d, circle2d, ellipse2d,
bspline2d, bezier2d. A kind outside these is converted to a B-spline by the kernel and marked "converted": the
record then says so and its exactness is "estimated".
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepLib import BRepLib
from OCP.Geom import (Geom_BezierCurve, Geom_BezierSurface, Geom_BSplineCurve, Geom_BSplineSurface,
                      Geom_ConicalSurface, Geom_CylindricalSurface, Geom_OffsetSurface, Geom_Plane,
                      Geom_RectangularTrimmedSurface, Geom_SphericalSurface, Geom_SurfaceOfLinearExtrusion,
                      Geom_SurfaceOfRevolution, Geom_ToroidalSurface, Geom_TrimmedCurve)
from OCP.Geom2d import (Geom2d_BezierCurve, Geom2d_BSplineCurve, Geom2d_Circle, Geom2d_Ellipse, Geom2d_Line)
from OCP.Geom2dAdaptor import Geom2dAdaptor_Curve
from OCP.Geom2dConvert import Geom2dConvert
from OCP.GeomAbs import GeomAbs_CurveType as CT
from OCP.GeomAbs import GeomAbs_SurfaceType as ST
from OCP.GeomAdaptor import GeomAdaptor_Surface
from OCP.GeomConvert import GeomConvert
from OCP.gp import (gp_Ax1, gp_Ax2d, gp_Ax22d, gp_Ax3, gp_Circ2d, gp_Cone, gp_Cylinder, gp_Dir, gp_Dir2d, gp_Elips2d,
                    gp_Lin2d, gp_Pnt, gp_Pnt2d, gp_Sphere, gp_Torus, gp_Vec)
from OCP.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_SHELL, TopAbs_SOLID, TopAbs_WIRE
from OCP.TopoDS import (TopoDS, TopoDS_Compound, TopoDS_Edge, TopoDS_Face, TopoDS_Iterator, TopoDS_Shell,
                        TopoDS_Solid, TopoDS_Vertex, TopoDS_Wire)

from .api import InputError, Refused
from .occ import Array1_double, Array1_int, Array2_double, Array2_gp_Pnt, SURFACE_KIND, _map, _p, _s
from .occ_curves import curve_from_record, curve_record
from .results import ESTIMATED, EXACT, Record

try:
    from OCP.collections import Array1_gp_Pnt, Array1_gp_Pnt2d
except ImportError:                                         # OCP 7
    from OCP.TColgp import TColgp_Array1OfPnt as Array1_gp_Pnt
    from OCP.TColgp import TColgp_Array1OfPnt2d as Array1_gp_Pnt2d

SCHEMA = "lithocam.brep.record"
VERSION = 1
ORIENT = {TopAbs_FORWARD: "forward", TopAbs_REVERSED: "reversed"}
ORIENT_IN = {"forward": TopAbs_FORWARD, "reversed": TopAbs_REVERSED}


# ---------------------------------------------------------------- out: surfaces and 2D curves


def _frame(pos) -> Dict[str, object]:
    return {"origin": _p(pos.Location()), "axis": _p(pos.Direction()), "x_dir": _p(pos.XDirection()),
            "y_dir": _p(pos.YDirection())}


def surface_record(s, notes: List[str]) -> Dict[str, object]:
    if isinstance(s, Geom_RectangularTrimmedSurface):
        s = s.BasisSurface()
    a = GeomAdaptor_Surface(s)
    t = a.GetType()
    k = SURFACE_KIND.get(t, "other")
    if t == ST.GeomAbs_Plane:
        return dict(kind=k, **_frame(a.Plane().Position()))
    if t == ST.GeomAbs_Cylinder:
        c = a.Cylinder()
        return dict(kind=k, radius=c.Radius(), **_frame(c.Position()))
    if t == ST.GeomAbs_Cone:
        c = a.Cone()
        return dict(kind=k, ref_radius=c.RefRadius(), half_angle=c.SemiAngle(), **_frame(c.Position()))
    if t == ST.GeomAbs_Sphere:
        c = a.Sphere()
        return dict(kind=k, radius=c.Radius(), **_frame(c.Position()))
    if t == ST.GeomAbs_Torus:
        c = a.Torus()
        return dict(kind=k, major_radius=c.MajorRadius(), minor_radius=c.MinorRadius(), **_frame(c.Position()))
    if t == ST.GeomAbs_SurfaceOfExtrusion:
        bc = s.BasisCurve()
        return {"kind": k, "direction": _p(s.Direction()),
                "basis": curve_record(bc, bc.FirstParameter(), bc.LastParameter())}
    if t == ST.GeomAbs_SurfaceOfRevolution:
        bc = s.BasisCurve()
        ax = s.Axis()
        return {"kind": k, "axis_origin": _p(ax.Location()), "axis": _p(ax.Direction()),
                "basis": curve_record(bc, bc.FirstParameter(), bc.LastParameter())}
    if t == ST.GeomAbs_OffsetSurface:
        return {"kind": k, "offset": s.Offset(), "basis": surface_record(s.BasisSurface(), notes)}
    if t not in (ST.GeomAbs_BSplineSurface, ST.GeomAbs_BezierSurface):
        notes.append("a surface of kind {} was converted to a B-spline".format(k))
        s = _s(GeomConvert, "SurfaceToBSplineSurface")(s)
        t, k = ST.GeomAbs_BSplineSurface, "bspline"
    nu, nv = s.NbUPoles(), s.NbVPoles()
    out = {"kind": k, "u_degree": s.UDegree(), "v_degree": s.VDegree(),
           "poles": [[_p(s.Pole(i, j)) for j in range(1, nv + 1)] for i in range(1, nu + 1)],
           "rational": bool(s.IsURational() or s.IsVRational())}
    if out["rational"]:
        out["weights"] = [[s.Weight(i, j) for j in range(1, nv + 1)] for i in range(1, nu + 1)]
    if k == "bspline":
        out.update(u_knots=[s.UKnot(i) for i in range(1, s.NbUKnots() + 1)],
                   u_mults=[s.UMultiplicity(i) for i in range(1, s.NbUKnots() + 1)],
                   v_knots=[s.VKnot(i) for i in range(1, s.NbVKnots() + 1)],
                   v_mults=[s.VMultiplicity(i) for i in range(1, s.NbVKnots() + 1)],
                   u_periodic=bool(s.IsUPeriodic()), v_periodic=bool(s.IsVPeriodic()))
    return out


def _p2(p) -> List[float]:
    return [p.X(), p.Y()]


def pcurve_record(c, notes: List[str]) -> Dict[str, object]:
    if isinstance(c, Geom2d_BSplineCurve) or isinstance(c, Geom2d_BezierCurve):
        pass
    a = Geom2dAdaptor_Curve(c)
    t = a.GetType()
    if t == CT.GeomAbs_Line:
        ln = a.Line()
        return {"kind": "line2d", "origin": _p2(ln.Location()), "direction": _p2(ln.Direction())}
    if t == CT.GeomAbs_Circle:
        ci = a.Circle()
        ax = ci.Position()
        return {"kind": "circle2d", "centre": _p2(ax.Location()), "x_dir": _p2(ax.XDirection()),
                "y_dir": _p2(ax.YDirection()), "radius": ci.Radius()}
    if t == CT.GeomAbs_Ellipse:
        e = a.Ellipse()
        ax = e.Axis()
        return {"kind": "ellipse2d", "centre": _p2(ax.Location()), "x_dir": _p2(ax.XDirection()),
                "y_dir": _p2(ax.YDirection()), "major_radius": e.MajorRadius(), "minor_radius": e.MinorRadius()}
    if t not in (CT.GeomAbs_BSplineCurve, CT.GeomAbs_BezierCurve):
        notes.append("a 2D curve was converted to a B-spline")
        c = _s(Geom2dConvert, "CurveToBSplineCurve")(c)
        a = Geom2dAdaptor_Curve(c)
        t = CT.GeomAbs_BSplineCurve
    s = a.BSpline() if t == CT.GeomAbs_BSplineCurve else a.Bezier()
    out = {"kind": "bspline2d" if t == CT.GeomAbs_BSplineCurve else "bezier2d", "degree": s.Degree(),
           "poles": [_p2(s.Pole(i)) for i in range(1, s.NbPoles() + 1)], "rational": bool(s.IsRational())}
    if out["rational"]:
        out["weights"] = [s.Weight(i) for i in range(1, s.NbPoles() + 1)]
    if out["kind"] == "bspline2d":
        out.update(knots=[s.Knot(i) for i in range(1, s.NbKnots() + 1)],
                   mults=[s.Multiplicity(i) for i in range(1, s.NbKnots() + 1)], periodic=bool(s.IsPeriodic()))
    return out


# ---------------------------------------------------------------- out: the record


def record(self, doc: str):
    from .occ_shapes import _bodies_of  # noqa: PLC0415
    d = self._doc(doc)
    notes: List[str] = []
    verts = [{"id": i, "point": _p(_s(BRep_Tool, "Pnt")(TopoDS.Vertex(v))),
              "tolerance": _s(BRep_Tool, "Tolerance")(TopoDS.Vertex(v))} for i, v in enumerate(d.vertices)]
    edges = []
    for i, x in enumerate(d.edges):
        e = TopoDS.Edge(x.Oriented(TopAbs_FORWARD))
        t0, t1 = _s(BRep_Tool, "Range")(e)
        degen = bool(_s(BRep_Tool, "Degenerated")(e))
        crv = None
        if not degen:
            c = _s(BRep_Tool, "Curve")(e, 0.0, 0.0)
            c = c[0] if isinstance(c, tuple) else c
            crv = curve_record(c, t0, t1)
            if crv["kind"] in ("other", "offset", "hyperbola", "parabola"):
                notes.append("edge {}: a curve of kind {} was converted to a B-spline".format(i, crv["kind"]))
                bs = _s(GeomConvert, "CurveToBSplineCurve")(Geom_TrimmedCurve(c, t0, t1))
                crv = curve_record(bs, bs.FirstParameter(), bs.LastParameter())
        order = []
        it = TopoDS_Iterator(e)
        first = last = None
        while it.More():
            v = it.Value()
            if v.Orientation() == TopAbs_FORWARD:
                first = d.find("vertices", v)
                order.append("forward")
            elif v.Orientation() == TopAbs_REVERSED:
                last = d.find("vertices", v)
                order.append("reversed")
            it.Next()
        edges.append({"id": i, "curve": crv, "t_range": [t0, t1], "vertices": [first, last], "vertex_order": order,
                      "degenerated": degen, "tolerance": _s(BRep_Tool, "Tolerance")(e)})
    faces = []
    for i, x in enumerate(d.faces):
        f = TopoDS.Face(x.Oriented(TopAbs_FORWARD))
        surf = _s(BRep_Tool, "Surface")(f)
        outer = _s(__import__("OCP.BRepTools", fromlist=["BRepTools"]).BRepTools, "OuterWire")(f)
        loops = []
        wit = TopoDS_Iterator(f)
        while wit.More():
            w = wit.Value()
            if w.ShapeType() == TopAbs_WIRE:
                uses = []
                eit = TopoDS_Iterator(w)
                while eit.More():
                    eo = TopoDS.Edge(eit.Value())
                    pc = _s(BRep_Tool, "CurveOnSurface")(eo, f, 0.0, 0.0)
                    pc = pc[0] if isinstance(pc, tuple) else pc
                    if pc is None:
                        raise Refused("record: edge {} has no parameter curve on face {}".format(
                            d.find("edges", eo), i))
                    uses.append({"edge": d.find("edges", eo), "orientation": ORIENT.get(eo.Orientation(), "forward"),
                                 "pcurve": pcurve_record(pc, notes), "t_range": list(_s(BRep_Tool, "Range")(eo))})
                    eit.Next()
                loops.append({"outer": bool(w.IsSame(outer)), "edges": uses})
            wit.Next()
        faces.append({"id": i, "surface": surface_record(surf, notes), "orientation":
                      ORIENT.get(x.Orientation(), "forward"), "tolerance": _s(BRep_Tool, "Tolerance")(f),
                      "natural_restriction": bool(_s(BRep_Tool, "NaturalRestriction")(f)), "loops": loops})
    shells = []
    for i, sh in enumerate(d.shells):
        fl = []
        it = TopoDS_Iterator(sh.Oriented(TopAbs_FORWARD))
        while it.More():
            fl.append({"face": d.find("faces", it.Value()), "orientation": ORIENT.get(it.Value().Orientation(),
                                                                                       "forward")})
            it.Next()
        shells.append({"id": i, "closed": bool(_s(BRep_Tool, "IsClosed")(sh)), "faces": fl})
    solids = []
    for i, so in enumerate(d.solids):
        sl = []
        it = TopoDS_Iterator(so.Oriented(TopAbs_FORWARD))
        while it.More():
            if it.Value().ShapeType() == TopAbs_SHELL:
                sl.append({"shell": d.find("shells", it.Value()), "orientation":
                           ORIENT.get(it.Value().Orientation(), "forward")})
            it.Next()
        solids.append({"id": i, "shells": sl})
    in_solid = {s["shell"] for so in solids for s in so["shells"]}
    in_shell = {f["face"] for sh in shells for f in sh["faces"]}
    rec = {"schema": SCHEMA, "version": VERSION, "units": "mm", "vertices": verts, "edges": edges, "faces": faces,
           "shells": shells, "solids": solids,
           "free": {"shells": [s["id"] for s in shells if s["id"] not in in_solid],
                    "faces": [f["id"] for f in faces if f["id"] not in in_shell]},
           "bodies": [{k: v for k, v in b.items() if k != "shape"} for b in _bodies_of(d)], "notes": notes}
    return Record(rec, exactness=ESTIMATED if notes else EXACT)


# ---------------------------------------------------------------- in: from_record


def _ax3(r) -> gp_Ax3:
    ax = gp_Ax3(gp_Pnt(*r["origin"]), gp_Dir(*r["axis"]), gp_Dir(*r["x_dir"]))
    y = np.array(r.get("y_dir") or _p(ax.YDirection()))
    if float(np.dot(y, _p(ax.YDirection()))) < 0:
        ax.YReverse()
    return ax


def _arr1(vals, cls):
    a = cls(1, len(vals))
    for i, v in enumerate(vals):
        a.SetValue(i + 1, v)
    return a


def surface_from_record(r):
    k = r["kind"]
    if k == "plane":
        return Geom_Plane(_ax3(r))
    if k == "cylinder":
        return Geom_CylindricalSurface(_ax3(r), float(r["radius"]))
    if k == "cone":
        return Geom_ConicalSurface(gp_Cone(_ax3(r), float(r["half_angle"]), float(r["ref_radius"])))
    if k == "sphere":
        return Geom_SphericalSurface(gp_Sphere(_ax3(r), float(r["radius"])))
    if k == "torus":
        return Geom_ToroidalSurface(gp_Torus(_ax3(r), float(r["major_radius"]), float(r["minor_radius"])))
    if k == "extrusion":
        c, _, _ = curve_from_record(None, r["basis"])
        return Geom_SurfaceOfLinearExtrusion(c, gp_Dir(*r["direction"]))
    if k == "revolution":
        c, _, _ = curve_from_record(None, r["basis"])
        return Geom_SurfaceOfRevolution(c, gp_Ax1(gp_Pnt(*r["axis_origin"]), gp_Dir(*r["axis"])))
    if k == "offset":
        return Geom_OffsetSurface(surface_from_record(r["basis"]), float(r["offset"]))
    if k in ("bspline", "bezier"):
        P = np.asarray(r["poles"], float)
        nu, nv = P.shape[:2]
        A = Array2_gp_Pnt(1, nu, 1, nv)
        for i in range(nu):
            for j in range(nv):
                A.SetValue(i + 1, j + 1, gp_Pnt(*P[i, j]))
        W = None
        if r.get("weights") is not None:
            w = np.asarray(r["weights"], float)
            W = Array2_double(1, nu, 1, nv)
            for i in range(nu):
                for j in range(nv):
                    W.SetValue(i + 1, j + 1, float(w[i, j]))
        if k == "bezier":
            return Geom_BezierSurface(A, W) if W is not None else Geom_BezierSurface(A)
        uk, um = _arr1([float(x) for x in r["u_knots"]], Array1_double), _arr1([int(x) for x in r["u_mults"]],
                                                                               Array1_int)
        vk, vm = _arr1([float(x) for x in r["v_knots"]], Array1_double), _arr1([int(x) for x in r["v_mults"]],
                                                                               Array1_int)
        up, vp = bool(r.get("u_periodic", False)), bool(r.get("v_periodic", False))
        if W is not None:
            return Geom_BSplineSurface(A, W, uk, vk, um, vm, int(r["u_degree"]), int(r["v_degree"]), up, vp)
        return Geom_BSplineSurface(A, uk, vk, um, vm, int(r["u_degree"]), int(r["v_degree"]), up, vp)
    raise InputError("unknown surface kind {!r} in the record".format(k))


def pcurve_from_record(r):
    k = r["kind"]
    if k == "line2d":
        return Geom2d_Line(gp_Lin2d(gp_Pnt2d(*r["origin"]), gp_Dir2d(*r["direction"])))
    if k in ("circle2d", "ellipse2d"):
        ax = gp_Ax22d(gp_Pnt2d(*r["centre"]), gp_Dir2d(*r["x_dir"]), gp_Dir2d(*r["y_dir"]))
        if k == "circle2d":
            return Geom2d_Circle(gp_Circ2d(ax, float(r["radius"])))
        return Geom2d_Ellipse(gp_Elips2d(ax, float(r["major_radius"]), float(r["minor_radius"])))
    if k in ("bspline2d", "bezier2d"):
        P = _arr1([gp_Pnt2d(*p) for p in r["poles"]], Array1_gp_Pnt2d)
        W = _arr1([float(x) for x in r["weights"]], Array1_double) if r.get("weights") is not None else None
        if k == "bezier2d":
            return Geom2d_BezierCurve(P, W) if W is not None else Geom2d_BezierCurve(P)
        K = _arr1([float(x) for x in r["knots"]], Array1_double)
        M = _arr1([int(x) for x in r["mults"]], Array1_int)
        per = bool(r.get("periodic", False))
        if W is not None:
            return Geom2d_BSplineCurve(P, W, K, M, int(r["degree"]), per)
        return Geom2d_BSplineCurve(P, K, M, int(r["degree"]), per)
    raise InputError("unknown 2D curve kind {!r} in the record".format(k))


def from_record(self, record):
    from .record import check  # noqa: PLC0415
    problems = check(record)
    if problems:
        raise InputError("the record does not match the schema: " + "; ".join(problems[:5]))
    B = BRep_Builder()
    V = []
    for v in record["vertices"]:
        x = TopoDS_Vertex()
        B.MakeVertex(x, gp_Pnt(*v["point"]), float(v["tolerance"]))
        V.append(x)
    E = []
    for e in record["edges"]:
        x = TopoDS_Edge()
        tol = float(e["tolerance"])
        if e["degenerated"]:
            B.MakeEdge(x)
            B.Degenerated(x, True)
        else:
            c, _, _ = curve_from_record(self, e["curve"])
            B.MakeEdge(x, c, tol)
        v0, v1 = e["vertices"]
        for o in e.get("vertex_order") or ["forward", "reversed"]:      # the order the kernel stored them in
            if o == "forward" and v0 is not None:
                B.Add(x, V[v0].Oriented(TopAbs_FORWARD))
            elif o == "reversed" and v1 is not None:
                B.Add(x, V[v1].Oriented(TopAbs_REVERSED))
        B.Range(x, float(e["t_range"][0]), float(e["t_range"][1]))
        E.append(x)
    F = []
    for f in record["faces"]:
        x = TopoDS_Face()
        s = surface_from_record(f["surface"])
        B.MakeFace(x, s, float(f["tolerance"]))
        pcs: Dict[int, Dict[str, object]] = {}
        for lp in f["loops"]:
            for u in lp["edges"]:
                pcs.setdefault(u["edge"], {})[u["orientation"]] = (pcurve_from_record(u["pcurve"]), u["t_range"])
        for ei, by in pcs.items():
            tol = float(record["edges"][ei]["tolerance"])
            if "forward" in by and "reversed" in by:              # a seam: one pcurve per side
                B.UpdateEdge(E[ei], by["forward"][0], by["reversed"][0], x, tol)
            else:
                pc, tr = next(iter(by.values()))
                B.UpdateEdge(E[ei], pc, x, tol)
            tr = next(iter(by.values()))[1]
            B.Range(E[ei], x, float(tr[0]), float(tr[1]))
        for lp in f["loops"]:
            w = TopoDS_Wire()
            B.MakeWire(w)
            for u in lp["edges"]:
                B.Add(w, E[u["edge"]].Oriented(ORIENT_IN[u["orientation"]]))
            w.Closed(True)
            B.Add(x, w)                 # edge orientations in the record are already relative to the face
        if f.get("natural_restriction"):
            B.NaturalRestriction(x, True)
        F.append(x)
    SH = []
    for sh in record["shells"]:
        x = TopoDS_Shell()
        B.MakeShell(x)
        for u in sh["faces"]:
            B.Add(x, F[u["face"]].Oriented(ORIENT_IN[u["orientation"]]))
        x.Closed(bool(sh["closed"]))
        SH.append(x)
    comp = TopoDS_Compound()
    B.MakeCompound(comp)
    for so in record["solids"]:
        x = TopoDS_Solid()
        B.MakeSolid(x)
        for u in so["shells"]:
            B.Add(x, SH[u["shell"]].Oriented(ORIENT_IN[u["orientation"]]))
        B.Add(comp, x)
    for i in record["free"]["shells"]:
        B.Add(comp, SH[i])
    for i in record["free"]["faces"]:
        B.Add(comp, F[i].Oriented(ORIENT_IN[record["faces"][i]["orientation"]]))
    shape = comp
    nsol = len(record["solids"])
    if nsol + len(record["free"]["shells"]) + len(record["free"]["faces"]) == 1:
        it = TopoDS_Iterator(comp)
        shape = it.Value()
    valid = bool(BRepCheck_Analyzer(shape).IsValid())
    if not valid:
        raise Refused("from_record: the rebuilt shape fails the kernel's validity check")
    info = self._add(shape, "from_record")
    info.report = {"valid": True, "notes": list(record.get("notes", []))}
    if record.get("notes"):
        info.exactness = ESTIMATED
    return info


METHODS = [record, from_record]
