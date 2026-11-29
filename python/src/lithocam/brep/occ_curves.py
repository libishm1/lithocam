# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Backend 1 (OpenCASCADE): curves, planar profiles, ruled and extruded sheets, sheet extension.

Curves cross the interface as plain data, a "curve record" (docs/BREP_WORKER.md):

    {"kind": "line", "points": [p0, p1]}                    in only: a segment
    {"kind": "arc", "points": [p0, p_mid, p1]}              in only: the circle arc through three points
    {"kind": "spline", "points": [...]}                     in only: interpolated through the points
    {"kind": "edge", "doc": handle, "edge": id}             in only: an edge of an open document
    {"kind": "line" | "circle" | "ellipse" | "bspline" | "bezier", <data>, "t_range": [t0, t1]}   in and out

The out form is what lithocam.brep.occ._curve_params writes for an edge, plus t_range and the end points. A
"profile" is a list of curve records joined end to end. Methods here are installed on occ.Backend.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeVertex,
                                BRepBuilderAPI_MakeWire)
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepFill import BRepFill
from OCP.BRepLib import BRepLib
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.BRepTools import BRepTools, BRepTools_ReShape, BRepTools_WireExplorer
from OCP.GC import GC_MakeArcOfCircle, GC_MakeSegment
from OCP.GCPnts import GCPnts_AbscissaPoint, GCPnts_UniformAbscissa
from OCP.Geom import (Geom_BezierCurve, Geom_BSplineCurve, Geom_Circle, Geom_Ellipse, Geom_Line, Geom_TrimmedCurve)
from OCP.Geom2dAPI import Geom2dAPI_InterCurveCurve, Geom2dAPI_ProjectPointOnCurve
from OCP.GeomAbs import GeomAbs_JoinType, GeomAbs_Shape
from OCP.GeomAdaptor import GeomAdaptor_Curve
from OCP.GeomAPI import (GeomAPI, GeomAPI_ExtremaCurveCurve, GeomAPI_Interpolate, GeomAPI_PointsToBSpline,
                         GeomAPI_ProjectPointOnCurve)
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Elips, gp_Lin, gp_Pln, gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_WIRE
from OCP.TopoDS import TopoDS, TopoDS_Face

from .api import DEFAULT_CHORD_MM, InputError, Refused, as_points, as_vec, positive
from .occ import (CURVE_KIND, Array1_double, Array1_int, _curve_params, _map, _p, _s, _sample_curve)
from .results import (EXACT, SAMPLED, CurveResult, Crossings, ProfileResult, Resampled)

try:
    from OCP.collections import Array1_gp_Pnt, HArray1_gp_Pnt
except ImportError:                                         # OCP 7
    from OCP.TColgp import TColgp_Array1OfPnt as Array1_gp_Pnt
    from OCP.TColgp import TColgp_HArray1OfPnt as HArray1_gp_Pnt


def _tuple(x):
    """OCP 8 returns out-parameters as a tuple; keep one shape for both builds."""
    return tuple(x) if isinstance(x, (tuple, list)) else (x,)


# ---------------------------------------------------------------- curve records


def curve_from_record(self, rec) -> tuple:
    """(Geom_Curve, t0, t1) of a curve record."""
    if not isinstance(rec, dict) or "kind" not in rec:
        raise InputError("a curve is a dict with a 'kind' (line, arc, spline, circle, ellipse, bspline, bezier, edge)")
    k = rec["kind"]
    if k == "edge":
        e = self._doc(rec.get("doc")).edge(int(rec.get("edge", -1)))
        a = BRepAdaptor_Curve(e)
        c = _s(BRep_Tool, "Curve")(e, 0.0, 0.0)
        c = c[0] if isinstance(c, tuple) else c
        if c is None:
            raise InputError("edge {} has no 3D curve".format(rec.get("edge")))
        return c, a.FirstParameter(), a.LastParameter()
    if "points" in rec and k in ("line", "arc", "spline"):
        P = as_points(rec["points"], 3, "{} points".format(k))
        if k == "line":
            if len(P) != 2:
                raise InputError("a line takes 2 points (got {})".format(len(P)))
            if np.linalg.norm(P[1] - P[0]) == 0:
                raise InputError("a line's two points are the same")
            c = GC_MakeSegment(gp_Pnt(*P[0]), gp_Pnt(*P[1])).Value()
        elif k == "arc":
            if len(P) != 3:
                raise InputError("an arc takes 3 points: start, a point on it, end (got {})".format(len(P)))
            mk = GC_MakeArcOfCircle(gp_Pnt(*P[0]), gp_Pnt(*P[1]), gp_Pnt(*P[2]))
            if not mk.IsDone():
                raise InputError("the arc's three points are collinear or coincident")
            c = mk.Value()
        else:
            c = _interpolate(P, False)
        return c, c.FirstParameter(), c.LastParameter()
    t = rec.get("t_range")
    if k == "line":
        c = Geom_Line(gp_Lin(gp_Pnt(*as_vec(rec["origin"], 3, "origin")), gp_Dir(*as_vec(rec["direction"], 3,
                                                                                          "direction"))))
        if t is None:
            raise InputError("a line record needs t_range (an infinite line is not a curve here)")
    elif k in ("circle", "ellipse"):
        ax = gp_Ax2(gp_Pnt(*as_vec(rec["centre"], 3, "centre")), gp_Dir(*as_vec(rec["axis"], 3, "axis")),
                    gp_Dir(*as_vec(rec.get("x_dir"), 3, "x_dir")))
        if k == "circle":
            c = Geom_Circle(gp_Circ(ax, positive(rec["radius"], "radius")))
        else:
            c = Geom_Ellipse(gp_Elips(ax, positive(rec["major_radius"], "major_radius"),
                                      positive(rec["minor_radius"], "minor_radius")))
    elif k in ("bspline", "bezier"):
        poles = as_points(rec["poles"], 3, "poles")
        P = Array1_gp_Pnt(1, len(poles))
        for i, q in enumerate(poles):
            P.SetValue(i + 1, gp_Pnt(*q))
        w = rec.get("weights")
        W = None
        if w is not None:
            w = np.asarray(w, float).reshape(-1)
            if len(w) != len(poles) or np.any(w <= 0):
                raise InputError("weights must be one positive number per pole")
            W = Array1_double(1, len(w))
            for i, x in enumerate(w):
                W.SetValue(i + 1, float(x))
        if k == "bezier":
            c = Geom_BezierCurve(P, W) if W is not None else Geom_BezierCurve(P)
        else:
            kn, mu = rec["knots"], rec["mults"]
            K, M = Array1_double(1, len(kn)), Array1_int(1, len(mu))
            for i, x in enumerate(kn):
                K.SetValue(i + 1, float(x))
            for i, x in enumerate(mu):
                M.SetValue(i + 1, int(x))
            per = bool(rec.get("periodic", False))
            deg = int(rec["degree"])
            c = Geom_BSplineCurve(P, W, K, M, deg, per) if W is not None else Geom_BSplineCurve(P, K, M, deg, per)
    else:
        raise InputError("unknown curve kind {!r}".format(k))
    t0, t1 = (float(t[0]), float(t[1])) if t is not None else (c.FirstParameter(), c.LastParameter())
    if not t1 > t0:
        raise InputError("t_range must increase (got {})".format(t))
    return c, t0, t1


def curve_record(c, t0: float, t1: float) -> Dict[str, object]:
    a = GeomAdaptor_Curve(c, t0, t1)
    rec = {"kind": CURVE_KIND.get(a.GetType(), "other")}
    rec.update(_curve_params(a))
    if rec["kind"] == "bspline":
        rec["periodic"] = bool(a.IsPeriodic())
    rec["t_range"] = [t0, t1]
    rec["first_point"], rec["last_point"] = _p(a.Value(t0)), _p(a.Value(t1))
    if rec["kind"] in ("other", "offset", "hyperbola", "parabola"):
        rec["note"] = "no exact data for this kind in the record; points are samples"
    return rec


def _interpolate(P: np.ndarray, periodic: bool, tol: float = 1e-7):
    h = HArray1_gp_Pnt(1, len(P))
    for i, q in enumerate(P):
        h.SetValue(i + 1, gp_Pnt(*q))
    ip = GeomAPI_Interpolate(h, bool(periodic), tol)
    ip.Perform()
    if not ip.IsDone():
        raise Refused("the kernel could not interpolate the points (repeated or too close points)")
    return ip.Curve()


def _edge(self, rec):
    c, t0, t1 = curve_from_record(self, rec)
    mk = BRepBuilderAPI_MakeEdge(c, t0, t1)
    if not mk.IsDone():
        raise InputError("cannot make an edge of the {} curve".format(rec.get("kind")))
    return mk.Edge()


def profile_wire(self, curves):
    """A wire of curve records joined end to end (the kernel joins ends within its vertex tolerance)."""
    if not isinstance(curves, (list, tuple)) or not curves:
        raise InputError("a profile is a non-empty list of curve records")
    mk = BRepBuilderAPI_MakeWire()
    for i, rec in enumerate(curves):
        mk.Add(_edge(self, rec))
        if not mk.IsDone():
            raise InputError("profile curve {} does not start where curve {} ends".format(i, i - 1))
    return mk.Wire()


def planar_face(self, curves):
    w = profile_wire(self, curves)
    if not _s(BRep_Tool, "IsClosed")(w):
        raise InputError("the profile is not closed")
    mk = BRepBuilderAPI_MakeFace(w, True)
    if not mk.IsDone():
        raise InputError("the profile is not planar")
    return mk.Face()


def _wire_records(w, defl: float):
    curves, pts = [], []
    we = BRepTools_WireExplorer(TopoDS.Wire(w))
    while we.More():
        e = we.Current()
        a = BRepAdaptor_Curve(e)
        rec = curve_record_edge(e)
        ts, P = _sample_curve(a, defl)
        if e.Orientation() == TopAbs_REVERSED:
            P = P[::-1]
            rec["reversed"] = True
        curves.append(rec)
        if pts and math.dist(pts[-1], P[0]) < 1e-9:
            pts.extend(P[1:])
        else:
            pts.extend(P)
        we.Next()
    return curves, pts


def curve_record_edge(e) -> Dict[str, object]:
    a = BRepAdaptor_Curve(e)
    rec = {"kind": CURVE_KIND.get(a.GetType(), "other")}
    rec.update(_curve_params(a))
    rec["t_range"] = [a.FirstParameter(), a.LastParameter()]
    rec["first_point"], rec["last_point"] = _p(a.Value(a.FirstParameter())), _p(a.Value(a.LastParameter()))
    return rec


# ---------------------------------------------------------------- curve tools


def _sampled(c, t0, t1, defl):
    ts, P = _sample_curve(GeomAdaptor_Curve(c, t0, t1), defl)
    return np.array(P, float)


def _length(c, t0, t1) -> float:
    return _s(GCPnts_AbscissaPoint, "Length")(GeomAdaptor_Curve(c, t0, t1))


def _deviation(c, P) -> Dict[str, float]:
    d = []
    for q in P:
        pr = GeomAPI_ProjectPointOnCurve(gp_Pnt(*q), c)
        d.append(pr.LowerDistance() if pr.NbPoints() else math.inf)
    d = np.array(d)
    return {"max": float(d.max()), "rms": float(np.sqrt(np.mean(d * d))), "points": int(len(d))}


def fit_curve(self, points, tol: float, degree_min: int = 3, degree_max: int = 8):
    P = as_points(points, 3, "points")
    if len(P) < 2:
        raise InputError("fit_curve needs at least 2 points")
    tol = positive(tol, "tol")
    if not 1 <= int(degree_min) <= int(degree_max) <= 25:
        raise InputError("need 1 <= degree_min <= degree_max <= 25")
    A = Array1_gp_Pnt(1, len(P))
    for i, q in enumerate(P):
        A.SetValue(i + 1, gp_Pnt(*q))
    f = GeomAPI_PointsToBSpline(A, int(degree_min), int(degree_max), GeomAbs_Shape.GeomAbs_C2, tol)
    if not f.IsDone():
        raise Refused("the kernel could not fit a B-spline to the points within {} mm".format(tol))
    c = f.Curve()
    dev = _deviation(c, P)
    t0, t1 = c.FirstParameter(), c.LastParameter()
    return CurveResult(curve_record(c, t0, t1), _sampled(c, t0, t1, min(tol, DEFAULT_CHORD_MM)), _length(c, t0, t1),
                       dev, dev["max"] <= tol * (1 + 1e-9), exactness=EXACT, tolerance=dev["max"])


def interpolate(self, points, periodic: bool = False):
    P = as_points(points, 3, "points")
    if len(P) < 2:
        raise InputError("interpolate needs at least 2 points")
    c = _interpolate(P, periodic)
    dev = _deviation(c, P)
    t0, t1 = c.FirstParameter(), c.LastParameter()
    return CurveResult(curve_record(c, t0, t1), _sampled(c, t0, t1, DEFAULT_CHORD_MM), _length(c, t0, t1), dev, True,
                       exactness=EXACT, tolerance=dev["max"])


def curve_length(self, curve):
    c, t0, t1 = curve_from_record(self, curve)
    return CurveResult(curve_record(c, t0, t1), _sampled(c, t0, t1, DEFAULT_CHORD_MM), _length(c, t0, t1),
                       exactness=EXACT)


def resample(self, curve, n: Optional[int] = None, spacing: Optional[float] = None):
    c, t0, t1 = curve_from_record(self, curve)
    L = _length(c, t0, t1)
    a = GeomAdaptor_Curve(c, t0, t1)
    if (n is None) == (spacing is None):
        raise InputError("resample takes n (points) or spacing (mm), one of them")
    if n is not None:
        n = int(n)
        if not 2 <= n <= 1000000:
            raise InputError("n must be 2 .. 1000000")
    else:
        n = int(math.floor(L / positive(spacing, "spacing") + 1e-9)) + 1
        n = max(n, 2)
    ua = GCPnts_UniformAbscissa(a, n, t0, t1)
    if not ua.IsDone():
        raise Refused("the kernel could not divide the curve by arc length")
    ts = np.array([ua.Parameter(i) for i in range(1, ua.NbPoints() + 1)])
    P = np.array([_p(a.Value(float(t))) for t in ts])
    return Resampled(P, ts, L, L / (len(ts) - 1), exactness=EXACT)


def curve_crossings(self, curve_a, curve_b, tol: float = 1e-6, plane=None):
    """3D: points where the curves come within tol (local minima of their distance). plane = {origin, normal}:
    both curves are projected onto the plane along its normal and crossed there; the points are on curve a."""
    ca, a0, a1 = curve_from_record(self, curve_a)
    cb, b0, b1 = curve_from_record(self, curve_b)
    tol = positive(tol, "tol")
    out = []
    if plane is None:
        x = GeomAPI_ExtremaCurveCurve(ca, cb, a0, a1, b0, b1)
        if x.NbExtrema() == 0 and getattr(x, "IsParallel", lambda: False)():
            raise Refused("the curves are parallel: infinitely many closest pairs")
        for i in range(1, x.NbExtrema() + 1):
            d = x.Distance(i)
            if d <= tol:
                ta, tb = _tuple(x.Parameters(i))[:2]
                pa, pb = ca.Value(ta), cb.Value(tb)
                out.append(([(pa.X() + pb.X()) / 2, (pa.Y() + pb.Y()) / 2, (pa.Z() + pb.Z()) / 2], ta, tb, d))
        # ends that touch are extrema the solver may leave out
        for ta in (a0, a1):
            for tb in (b0, b1):
                pa, pb = ca.Value(ta), cb.Value(tb)
                if pa.Distance(pb) <= tol and not any(abs(o[1] - ta) < 1e-9 and abs(o[2] - tb) < 1e-9 for o in out):
                    out.append((_p(pa), ta, tb, pa.Distance(pb)))
        mode = "3d"
    else:
        o, n = as_vec(plane.get("origin"), 3, "plane origin"), as_vec(plane.get("normal"), 3, "plane normal")
        pl = gp_Pln(gp_Pnt(*o), gp_Dir(*n))
        a2 = _s(GeomAPI, "To2d")(Geom_TrimmedCurve(ca, a0, a1), pl)
        b2 = _s(GeomAPI, "To2d")(Geom_TrimmedCurve(cb, b0, b1), pl)
        ic = Geom2dAPI_InterCurveCurve(a2, b2, tol)
        for i in range(1, ic.NbPoints() + 1):
            q = ic.Point(i)
            ta = Geom2dAPI_ProjectPointOnCurve(q, a2).LowerDistanceParameter()
            tb = Geom2dAPI_ProjectPointOnCurve(q, b2).LowerDistanceParameter()
            pa, pb = ca.Value(ta), cb.Value(tb)
            nn = np.asarray(n) / np.linalg.norm(n)
            gap = abs(float(np.dot(np.array(_p(pa)) - np.array(_p(pb)), nn)))
            out.append((_p(pa), ta, tb, gap))
        mode = "plane"
    out.sort(key=lambda r: r[1])
    return Crossings(np.array([r[0] for r in out], float).reshape(-1, 3), np.array([r[1] for r in out], float),
                     np.array([r[2] for r in out], float), np.array([r[3] for r in out], float), mode,
                     exactness=EXACT, tolerance=tol)


# ---------------------------------------------------------------- planar profile offset


def offset_profile(self, curves, distance: float, stations: int = 200, deflection: Optional[float] = None):
    """Offset of a closed planar profile in its plane: distance > 0 outward, < 0 inward; corners rounded by arcs;
    self-intersections trimmed by the kernel. The deviation is measured at stations (see ProfileResult)."""
    defl = positive(deflection, "deflection") if deflection is not None else DEFAULT_CHORD_MM
    d = float(distance)
    if d == 0:
        raise InputError("distance must not be 0")
    face = planar_face(self, curves)
    src = BRepTools.OuterWire_s(face)
    mo = BRepOffsetAPI_MakeOffset(face, GeomAbs_JoinType.GeomAbs_Arc)
    mo.Perform(d)
    if not mo.IsDone():
        raise Refused("the kernel's planar offset failed at {} mm".format(d))
    res = mo.Shape()
    wires = _map(res, TopAbs_WIRE)
    if not wires:
        raise Refused("nothing is left after an offset of {} mm (the profile is narrower than twice the "
                      "distance)".format(d))
    loops, dev_out = [], []
    for w in wires:
        cs, P = _wire_records(w, defl)
        kinds: Dict[str, int] = {}
        for c in cs:
            kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
        loops.append({"curves": cs, "points": np.array(P, float), "closed": bool(_s(BRep_Tool, "IsClosed")(w)),
                      "kinds": kinds})
        for q in _stations(w, stations):
            dev_out.append(_dist(src, q) - abs(d))
    dev_in = [_dist(res, q) for q in _stations(src, stations)]
    dev = np.array(dev_out)
    return ProfileResult(loops, d, {"offset_error_max": float(np.abs(dev).max()),
                                    "offset_error_rms": float(np.sqrt(np.mean(dev * dev))),
                                    "input_gap_min": float(min(dev_in)), "stations": len(dev_out)},
                         exactness=EXACT, tolerance=float(np.abs(dev).max()))


def _stations(w, n: int):
    out = []
    for e in _map(w, TopAbs_EDGE):
        a = BRepAdaptor_Curve(TopoDS.Edge(e))
        L = _s(GCPnts_AbscissaPoint, "Length")(a)
        k = max(3, int(round(n * min(1.0, L / max(_wire_len(w), 1e-12)))))
        ua = GCPnts_UniformAbscissa(a, k)
        if ua.IsDone():
            out.extend(_p(a.Value(ua.Parameter(i))) for i in range(1, ua.NbPoints() + 1))
    return out


def _wire_len(w) -> float:
    return sum(_s(GCPnts_AbscissaPoint, "Length")(BRepAdaptor_Curve(TopoDS.Edge(e))) for e in _map(w, TopAbs_EDGE))


def _dist(shape, q) -> float:
    ex = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*q)).Vertex(), shape)
    return ex.Value() if ex.IsDone() else math.inf


# ---------------------------------------------------------------- sheets


def ruled_surface(self, curve_a, curve_b):
    """The ruled sheet between two curves: straight rulings join points of equal relative parameter."""
    ea, eb = _edge(self, curve_a), _edge(self, curve_b)
    f = _s(BRepFill, "Face")(ea, eb)
    if f is None or f.IsNull():
        raise Refused("the kernel could not build a ruled surface between the two curves")
    return self._add(f, "ruled_surface")


def extrude_curve(self, curves, vector, solid: bool = False):
    """Extrusion of a planar profile (curve records joined end to end) along a vector: a sheet, or with solid=True
    and a closed profile, a solid."""
    v = as_vec(vector, 3, "vector")
    if float(np.linalg.norm(v)) == 0:
        raise InputError("vector has zero length")
    base = planar_face(self, curves) if solid else profile_wire(self, curves)
    mk = BRepPrimAPI_MakePrism(base, gp_Vec(*map(float, v)), True)
    if not mk.IsDone():
        raise Refused("the kernel's extrusion failed")
    return self._add(mk.Shape(), "extrude_curve")


def extend_sheet(self, doc: str, edge: int, distance: float):
    """The face of a sheet extended past one of its boundary edges by `distance` mm (BRepLib::ExtendFace): an
    analytic surface is extended as itself, a B-spline surface tangentially (C1). The edge must be a whole side
    of the face's parameter box."""
    d = self._doc(doc)
    e = d.edge(int(edge))
    dist = positive(distance, "distance")
    faces = [i for i, f in enumerate(d.faces) if any(x.IsSame(e) for x in _map(f, TopAbs_EDGE))]
    if len(faces) != 1:
        raise InputError("edge {} is on {} faces; extend_sheet takes a boundary edge of a sheet (one face)".format(
            edge, len(faces)))
    fi = faces[0]
    f = d.face(fi)
    umin, umax, vmin, vmax = _s(BRepTools, "UVBounds")(f)
    c2 = BRepAdaptor_Curve2d(e, f)
    t0, t1 = c2.FirstParameter(), c2.LastParameter()
    uv = [c2.Value(t0 + k * (t1 - t0) / 4) for k in range(5)]
    tu, tv = 1e-9 * max(1.0, umax - umin), 1e-9 * max(1.0, vmax - vmin)
    side = None
    for name, val, idx, tol in (("umin", umin, 0, tu), ("umax", umax, 0, tu), ("vmin", vmin, 1, tv),
                                ("vmax", vmax, 1, tv)):
        if all(abs((p.X(), p.Y())[idx] - val) <= max(tol, 1e-7) for p in uv):
            side = name
            break
    if side is None:
        raise Refused("edge {} is not a whole side of face {}'s parameter box (a trimmed boundary); the kernel "
                      "extends whole sides only".format(edge, fi))
    # the kernel rebuilds the face over its enlarged parameter box: holes and a trimmed outline would be lost
    if len(_map(f, TopAbs_WIRE)) > 1:
        raise Refused("face {} has {} holes; the kernel's extension rebuilds the face over its parameter box and "
                      "would drop them".format(fi, len(_map(f, TopAbs_WIRE)) - 1))
    from OCP.BRepGProp import BRepGProp  # noqa: PLC0415
    from OCP.GProp import GProp_GProps  # noqa: PLC0415
    from .occ_model import _untrimmed  # noqa: PLC0415
    ga, gb = GProp_GProps(), GProp_GProps()
    _s(BRepGProp, "SurfaceProperties")(f, ga)
    _s(BRepGProp, "SurfaceProperties")(_untrimmed(f), gb)
    if abs(ga.Mass() - gb.Mass()) > 1e-6 * max(gb.Mass(), 1e-12):
        raise Refused("face {} is trimmed inside its parameter box (area {:.6g} of {:.6g}); the kernel's extension "
                      "would drop the trim".format(fi, ga.Mass(), gb.Mass()))
    out = TopoDS_Face()
    _s(BRepLib, "ExtendFace")(f, dist, side == "umin", side == "umax", side == "vmin", side == "vmax", out)
    if out.IsNull():
        raise Refused("the kernel could not extend face {} past edge {}".format(fi, edge))
    out.Orientation(f.Orientation())
    # measured: how far the new boundary lies from the old edge (middle half of the edge, to keep corners out)
    from OCP.BRepTools import BRepTools as _BT  # noqa: PLC0415
    new_wire = _s(_BT, "OuterWire")(out)
    a3 = BRepAdaptor_Curve(e)
    s0, s1 = a3.FirstParameter(), a3.LastParameter()
    gaps = sorted(_dist(new_wire, _p(a3.Value(s0 + (0.25 + 0.5 * k / 8) * (s1 - s0)))) for k in range(9))
    reached = gaps[len(gaps) // 2]
    if reached < 1e-3 * dist:
        raise Refused("the kernel returned face {} unchanged past edge {} (its surface, kind {}, cannot be extended on that "
                      "side, for example along a bounded basis curve)".format(fi, edge, _kind_of(self, doc, fi)))
    if len(d.faces) == 1:
        shape = out
    else:
        rs = BRepTools_ReShape()
        rs.Replace(f, out)
        shape = rs.Apply(d.shape)
    info = self._add(shape, "extend_sheet({}, edge {})".format(doc, edge))
    kind = _kind_of(self, doc, fi)
    info.report = {"face": fi, "side": side, "distance": dist, "measured_extension": reached, "surface": kind,
                   "continuation": "the same surface" if kind in ("plane", "cylinder", "cone", "sphere", "torus")
                   else "tangent (C1) continuation built by the kernel"}
    return info


def _kind_of(self, doc, fi) -> str:
    return self.face(doc, fi).kind


METHODS = [fit_curve, interpolate, curve_length, resample, curve_crossings, offset_profile, ruled_surface,
           extrude_curve, extend_sheet]
