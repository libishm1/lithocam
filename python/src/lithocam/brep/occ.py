# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Backend 1 of lithocam.brep: the OpenCASCADE kernel through its OCP bindings (optional extra `ruled`).

Kernel types stay in this module. Every method takes and returns plain data (numbers, lists, numpy arrays) and the
result types of lithocam.brep.results. Exceptions are allowed here; lithocam.brep.api.DirectBRep turns them into Fail.
OCP builds differ in names: static methods are `Name_s` or `Name`; collections are `OCP.collections.*` (OCP 8) or
`TColStd_*`, `TColgp_*`, `TopTools_*` (OCP 7). Both are handled.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

import OCP
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Section
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeVertex, BRepBuilderAPI_Transform)
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset
from OCP.BRepPrimAPI import (BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder,
                             BRepPrimAPI_MakeHalfSpace, BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeTorus)
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.GCPnts import GCPnts_AbscissaPoint, GCPnts_QuasiUniformDeflection
from OCP.Geom import Geom_BSplineSurface
from OCP.GeomAbs import GeomAbs_CurveType as CT
from OCP.GeomAbs import GeomAbs_JoinType
from OCP.GeomAbs import GeomAbs_SurfaceType as ST
from OCP.GeomAdaptor import GeomAdaptor_Curve
from OCP.gp import gp_Ax2, gp_Dir, gp_Lin, gp_Pln, gp_Pnt, gp_Pnt2d, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IGESControl import IGESControl_Reader
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.ShapeAnalysis import ShapeAnalysis_Surface
from OCP.STEPControl import STEPControl_Reader, STEPControl_StepModelType, STEPControl_Writer
from OCP.TopAbs import (TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_ON, TopAbs_OUT, TopAbs_REVERSED, TopAbs_SHELL,
                        TopAbs_SOLID, TopAbs_VERTEX, TopAbs_WIRE)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Face

from .api import DEFAULT_ANGLE_RAD, DEFAULT_CHORD_MM, InputError, as_points, as_vec, positive
from .results import (BackendInfo, Classified, ClosestPoints, CurveEval, DocInfo, EdgeInfo, FaceInfo, IsoCurve,
                    LineHits, MassProps, Offset, Section, SurfaceEval, Tessellation, Topology, Written)

try:                                                        # OCP 8
    from OCP.collections import Array1_double, Array1_int, Array2_double, Array2_gp_Pnt
    from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as _IMap
except ImportError:                                         # OCP 7
    from OCP.TColgp import TColgp_Array2OfPnt as Array2_gp_Pnt
    from OCP.TColStd import TColStd_Array1OfInteger as Array1_int
    from OCP.TColStd import TColStd_Array1OfReal as Array1_double
    from OCP.TColStd import TColStd_Array2OfReal as Array2_double
    from OCP.TopTools import TopTools_IndexedMapOfShape as _IMap

# the relative tolerance lithocam.ruled uses for classification and intersection: 1e-7 x the shape's diagonal
REL_TOL = 1e-7

SURFACE_KIND = {ST.GeomAbs_Plane: "plane", ST.GeomAbs_Cylinder: "cylinder", ST.GeomAbs_Cone: "cone",
                ST.GeomAbs_Sphere: "sphere", ST.GeomAbs_Torus: "torus", ST.GeomAbs_BezierSurface: "bezier",
                ST.GeomAbs_BSplineSurface: "bspline", ST.GeomAbs_SurfaceOfRevolution: "revolution",
                ST.GeomAbs_SurfaceOfExtrusion: "extrusion", ST.GeomAbs_OffsetSurface: "offset",
                ST.GeomAbs_OtherSurface: "other"}
CURVE_KIND = {CT.GeomAbs_Line: "line", CT.GeomAbs_Circle: "circle", CT.GeomAbs_Ellipse: "ellipse",
              CT.GeomAbs_Hyperbola: "hyperbola", CT.GeomAbs_Parabola: "parabola", CT.GeomAbs_BezierCurve: "bezier",
              CT.GeomAbs_BSplineCurve: "bspline", CT.GeomAbs_OffsetCurve: "offset", CT.GeomAbs_OtherCurve: "other"}
STATE = {TopAbs_OUT: 0, TopAbs_IN: 1, TopAbs_ON: 2}


def _s(cls, name):
    """OCP builds differ: static methods are exposed as `Name_s` or `Name`."""
    return getattr(cls, name + "_s", None) or getattr(cls, name)


def _p(p) -> List[float]:
    return [p.X(), p.Y(), p.Z()]


def _bbox(shape):
    box = Bnd_Box()
    _s(BRepBndLib, "Add")(shape, box, False)        # geometry, never a stored triangulation: same before and after
    if box.IsVoid():
        return [0.0] * 3, [0.0] * 3, 0.0
    lo, hi = box.CornerMin(), box.CornerMax()
    return _p(lo), _p(hi), lo.Distance(hi)


def _tight_bbox(shape):
    """The box of the exact geometry (no shape tolerance, no triangulation)."""
    box = Bnd_Box()
    _s(BRepBndLib, "AddOptimal")(shape, box, False, False)
    if box.IsVoid():
        return [0.0] * 3, [0.0] * 3
    return _p(box.CornerMin()), _p(box.CornerMax())


def _map(shape, kind) -> list:
    m = _IMap()
    _s(TopExp, "MapShapes")(shape, kind, m)
    return [m.FindKey(i) for i in range(1, m.Extent() + 1)]


def _index(shapes) -> Dict[int, list]:
    """Lookup from a shape to its position: hash buckets of IsSame (orientation ignored)."""
    idx: Dict[int, list] = {}
    for i, s in enumerate(shapes):
        idx.setdefault(_hash(s), []).append(i)
    return idx


def _hash(shape) -> int:
    h = getattr(shape, "__hash__", None)
    return hash(shape) if h is not None else id(shape.TShape())


class _Doc:
    def __init__(self, shape, source: str):
        self.shape = shape
        self.source = source
        self.solids = _map(shape, TopAbs_SOLID)
        self.shells = _map(shape, TopAbs_SHELL)
        self.faces = _map(shape, TopAbs_FACE)
        self.edges = _map(shape, TopAbs_EDGE)
        self.vertices = _map(shape, TopAbs_VERTEX)
        self.lo, self.hi, self.diag = _bbox(shape)
        self.tlo, self.thi = _tight_bbox(shape)
        self._idx: Dict[str, Dict[int, list]] = {}
        self._inter: Dict[float, IntCurvesFace_ShapeIntersector] = {}
        self._adaptors: Dict[int, BRepAdaptor_Surface] = {}

    def find(self, kind: str, shape) -> int:
        lst = getattr(self, kind)
        if kind not in self._idx:
            self._idx[kind] = _index(lst)
        for i in self._idx[kind].get(_hash(shape), ()):
            if lst[i].IsSame(shape):
                return i
        for i, s in enumerate(lst):                  # hash of the binding may differ between builds: fall back
            if s.IsSame(shape):
                return i
        return -1

    def face(self, i: int):
        if not isinstance(i, int) or not 0 <= i < len(self.faces):
            raise InputError("face id {} is not in 0 .. {}".format(i, len(self.faces) - 1))
        return TopoDS.Face(self.faces[i])

    def edge(self, i: int):
        if not isinstance(i, int) or not 0 <= i < len(self.edges):
            raise InputError("edge id {} is not in 0 .. {}".format(i, len(self.edges) - 1))
        return TopoDS.Edge(self.edges[i])

    def adaptor(self, i: int) -> BRepAdaptor_Surface:
        a = self._adaptors.get(i)
        if a is None:
            a = self._adaptors[i] = BRepAdaptor_Surface(self.face(i), True)
        return a

    def tol(self, tol) -> float:
        if tol is None:
            return REL_TOL * max(self.diag, 1e-300)
        return positive(tol, "tol")

    def info(self, handle: str) -> DocInfo:
        return DocInfo(handle, len(self.solids), len(self.shells), len(self.faces), len(self.edges),
                       len(self.vertices), self.lo, self.hi, self.diag, self.source, "mm", self.tlo, self.thi)


# ---------------------------------------------------------------- geometry data


def _surface_params(a: BRepAdaptor_Surface) -> Dict[str, object]:
    t = a.GetType()
    if t == ST.GeomAbs_Plane:
        p = a.Plane().Position()
        return {"origin": _p(p.Location()), "axis": _p(p.Direction()), "x_dir": _p(p.XDirection())}
    if t == ST.GeomAbs_Cylinder:
        c = a.Cylinder()
        return {"origin": _p(c.Location()), "axis": _p(c.Axis().Direction()), "radius": c.Radius()}
    if t == ST.GeomAbs_Cone:
        c = a.Cone()
        return {"origin": _p(c.Location()), "axis": _p(c.Axis().Direction()), "apex": _p(c.Apex()),
                "half_angle": c.SemiAngle(), "ref_radius": c.RefRadius()}
    if t == ST.GeomAbs_Sphere:
        c = a.Sphere()
        return {"centre": _p(c.Location()), "radius": c.Radius()}
    if t == ST.GeomAbs_Torus:
        c = a.Torus()
        return {"centre": _p(c.Location()), "axis": _p(c.Axis().Direction()), "major_radius": c.MajorRadius(),
                "minor_radius": c.MinorRadius()}
    if t == ST.GeomAbs_SurfaceOfExtrusion:
        return {"direction": _p(a.Direction()), "basis_curve": CURVE_KIND.get(a.BasisCurve().GetType(), "other")}
    if t == ST.GeomAbs_SurfaceOfRevolution:
        ax = a.AxeOfRevolution()
        return {"axis_origin": _p(ax.Location()), "axis": _p(ax.Direction()),
                "basis_curve": CURVE_KIND.get(a.BasisCurve().GetType(), "other")}
    if t in (ST.GeomAbs_BSplineSurface, ST.GeomAbs_BezierSurface):
        s = a.BSpline() if t == ST.GeomAbs_BSplineSurface else a.Bezier()
        nu, nv = s.NbUPoles(), s.NbVPoles()
        poles = np.array([[_p(s.Pole(i, j)) for j in range(1, nv + 1)] for i in range(1, nu + 1)], float)
        out = {"u_degree": a.UDegree(), "v_degree": a.VDegree(), "nb_u_poles": nu, "nb_v_poles": nv,
               "rational": bool(a.IsURational() or a.IsVRational()), "poles": poles.tolist()}
        if out["rational"]:
            out["weights"] = [[s.Weight(i, j) for j in range(1, nv + 1)] for i in range(1, nu + 1)]
        if t == ST.GeomAbs_BSplineSurface:
            out["u_knots"] = [s.UKnot(i) for i in range(1, s.NbUKnots() + 1)]
            out["u_mults"] = [s.UMultiplicity(i) for i in range(1, s.NbUKnots() + 1)]
            out["v_knots"] = [s.VKnot(i) for i in range(1, s.NbVKnots() + 1)]
            out["v_mults"] = [s.VMultiplicity(i) for i in range(1, s.NbVKnots() + 1)]
        return out
    if t == ST.GeomAbs_OffsetSurface:
        return {"offset": a.OffsetValue(), "basis_surface": SURFACE_KIND.get(a.BasisSurface().GetType(), "other")}
    return {}


def _curve_params(c) -> Dict[str, object]:
    """Exact data of an adaptor curve (BRepAdaptor_Curve or GeomAdaptor_Curve), in global coordinates."""
    t = c.GetType()
    if t == CT.GeomAbs_Line:
        ln = c.Line()
        return {"origin": _p(ln.Location()), "direction": _p(ln.Direction())}
    if t == CT.GeomAbs_Circle:
        ci = c.Circle()
        return {"centre": _p(ci.Location()), "axis": _p(ci.Axis().Direction()), "x_dir": _p(ci.XAxis().Direction()),
                "radius": ci.Radius()}
    if t == CT.GeomAbs_Ellipse:
        e = c.Ellipse()
        return {"centre": _p(e.Location()), "axis": _p(e.Axis().Direction()), "x_dir": _p(e.XAxis().Direction()),
                "major_radius": e.MajorRadius(), "minor_radius": e.MinorRadius()}
    if t in (CT.GeomAbs_BSplineCurve, CT.GeomAbs_BezierCurve):
        s = c.BSpline() if t == CT.GeomAbs_BSplineCurve else c.Bezier()
        out = {"degree": s.Degree(), "nb_poles": s.NbPoles(), "rational": bool(s.IsRational()),
               "poles": [_p(s.Pole(i)) for i in range(1, s.NbPoles() + 1)]}
        if out["rational"]:
            out["weights"] = [s.Weight(i) for i in range(1, s.NbPoles() + 1)]
        if t == CT.GeomAbs_BSplineCurve:
            out["knots"] = [s.Knot(i) for i in range(1, s.NbKnots() + 1)]
            out["mults"] = [s.Multiplicity(i) for i in range(1, s.NbKnots() + 1)]
        return out
    return {}


def _sample_curve(c, deflection: float):
    """(params, points) of an adaptor curve within the chord deflection; a line gives its two ends."""
    t0, t1 = c.FirstParameter(), c.LastParameter()
    if c.GetType() == CT.GeomAbs_Line:
        ts = [t0, t1]
    else:
        q = GCPnts_QuasiUniformDeflection(c, deflection)
        if not q.IsDone() or q.NbPoints() < 2:
            ts = list(np.linspace(t0, t1, 17))
        else:
            ts = [q.Parameter(i) for i in range(1, q.NbPoints() + 1)]
    return ts, [_p(c.Value(t)) for t in ts]


def _curve_entry(edge, deflection: float, reversed_: bool):
    c = BRepAdaptor_Curve(edge)
    ts, pts = _sample_curve(c, deflection)
    if reversed_:
        ts, pts = ts[::-1], pts[::-1]
    return c, ts, pts, {"kind": CURVE_KIND.get(c.GetType(), "other"), "params": _curve_params(c),
                        "t_range": [c.FirstParameter(), c.LastParameter()], "reversed": bool(reversed_),
                        "first_point": pts[0], "last_point": pts[-1]}


def _join(loop_pts: List[List[float]], pts: List[List[float]], eps: float):
    if loop_pts and math.dist(loop_pts[-1], pts[0]) <= eps:
        loop_pts.extend(pts[1:])
    else:
        loop_pts.extend(pts)


# ---------------------------------------------------------------- the backend


class Backend:
    """OpenCASCADE backend. One instance holds the open documents (handles "d1", "d2", ...)."""

    name = "occ"

    def __init__(self):
        self.docs: Dict[str, _Doc] = {}
        self._n = 0

    # ---- documents
    def _doc(self, doc) -> _Doc:
        d = self.docs.get(str(doc))
        if d is None:
            raise InputError("unknown document {!r} (closed, or made by a worker that has since restarted)".format(doc))
        return d

    def _add(self, shape, source: str, **extra) -> DocInfo:
        """Register a shape as a new document. extra: DocInfo fields to set (parents, report, exactness, ...)."""
        if shape is None or shape.IsNull():
            raise InputError("the result is an empty shape")
        d = _Doc(shape, source)
        if not d.faces:
            raise InputError("the shape has no faces ({})".format(source))
        self._n += 1
        h = "d{}".format(self._n)
        self.docs[h] = d
        info = d.info(h)
        for k, v in extra.items():
            setattr(info, k, v)
        return info

    def info(self) -> BackendInfo:
        import os  # noqa: PLC0415
        from .api import CALLS  # noqa: PLC0415
        return BackendInfo("occ", "OpenCASCADE through OCP {}".format(getattr(OCP, "__version__", "?")),
                           ["step", "iges"], ["step"], list(CALLS), os.getpid())

    def open(self, path: str, fmt: Optional[str] = None) -> DocInfo:
        p = Path(path)
        if not p.is_file():
            raise InputError("file not found: {}".format(p))
        fmt = (fmt or p.suffix.lstrip(".")).lower()
        if fmt in ("step", "stp"):
            r = STEPControl_Reader()
        elif fmt in ("iges", "igs"):
            r = IGESControl_Reader()
        else:
            raise InputError("format {!r} is not read here; STEP (.step, .stp) or IGES (.iges, .igs)".format(fmt))
        st = r.ReadFile(str(p))
        if int(st) != 1:                                    # IFSelect_RetDone
            raise InputError("cannot read {} file {} (reader status {})".format(fmt.upper(), p.name, st))
        r.TransferRoots()
        return self._add(r.OneShape(), str(p))

    def document(self, doc: str) -> DocInfo:
        return self._doc(doc).info(str(doc))

    def close(self, doc: str) -> DocInfo:
        d = self._doc(doc)
        del self.docs[str(doc)]
        return d.info(str(doc))

    def make(self, kind: str, params: Dict[str, object]) -> DocInfo:
        p = dict(params or {})
        org = gp_Pnt(*as_vec(p.get("origin", (0, 0, 0)), 3, "origin"))
        ax = gp_Ax2(org, gp_Dir(*as_vec(p.get("axis", (0, 0, 1)), 3, "axis")))
        if kind == "box":
            sx, sy, sz = (positive(v, "size") for v in as_vec(p.get("size"), 3, "size"))
            shape = BRepPrimAPI_MakeBox(org, sx, sy, sz).Shape()
        elif kind == "cylinder":
            shape = BRepPrimAPI_MakeCylinder(ax, positive(p.get("radius"), "radius"),
                                             positive(p.get("height"), "height")).Shape()
        elif kind == "cone":
            r0, r1 = float(p.get("radius_low", -1)), float(p.get("radius_high", -1))
            if r0 < 0 or r1 < 0 or r0 == r1:
                raise InputError("a cone needs radius_low >= 0, radius_high >= 0 and different")
            shape = BRepPrimAPI_MakeCone(ax, r0, r1, positive(p.get("height"), "height")).Shape()
        elif kind == "sphere":
            shape = BRepPrimAPI_MakeSphere(org, positive(p.get("radius"), "radius")).Shape()
        elif kind == "torus":
            big, small = positive(p.get("major_radius"), "major_radius"), positive(p.get("minor_radius"),
                                                                                    "minor_radius")
            if small >= big:
                raise InputError("a torus needs minor_radius < major_radius")
            shape = BRepPrimAPI_MakeTorus(ax, big, small).Shape()
        elif kind == "bspline_face":
            shape = self._bspline_face(p)
        else:
            raise InputError("make: kind is box, cylinder, cone, sphere, torus or bspline_face (got {!r})".format(kind))
        return self._add(shape, "make:{}".format(kind))

    @staticmethod
    def _bspline_face(p):
        poles = np.asarray(p.get("poles"), float)
        if poles.ndim != 3 or poles.shape[2] != 3 or min(poles.shape[:2]) < 2:
            raise InputError("bspline_face: poles must be a (nu >= 2, nv >= 2, 3) grid")
        nu, nv = poles.shape[:2]
        du, dv = int(p.get("u_degree", min(3, nu - 1))), int(p.get("v_degree", min(3, nv - 1)))
        if not (1 <= du < nu and 1 <= dv < nv):
            raise InputError("bspline_face: need 1 <= degree < number of poles in each direction")
        P = Array2_gp_Pnt(1, nu, 1, nv)
        for i in range(nu):
            for j in range(nv):
                P.SetValue(i + 1, j + 1, gp_Pnt(*poles[i, j]))

        def knots(n, d):                               # clamped, uniform interior knots on [0, 1]
            inner = n - d - 1
            k = [i / (inner + 1) for i in range(inner + 2)]
            m = [d + 1] + [1] * inner + [d + 1]
            K, M = Array1_double(1, len(k)), Array1_int(1, len(m))
            for i, (a, b) in enumerate(zip(k, m)):
                K.SetValue(i + 1, a)
                M.SetValue(i + 1, b)
            return K, M

        uk, um = knots(nu, du)
        vk, vm = knots(nv, dv)
        w = p.get("weights")
        if w is not None:
            w = np.asarray(w, float)
            if w.shape != (nu, nv) or np.any(w <= 0):
                raise InputError("bspline_face: weights must be a positive (nu, nv) grid")
            W = Array2_double(1, nu, 1, nv)
            for i in range(nu):
                for j in range(nv):
                    W.SetValue(i + 1, j + 1, float(w[i, j]))
            s = Geom_BSplineSurface(P, W, uk, vk, um, vm, du, dv, False, False)
        else:
            s = Geom_BSplineSurface(P, uk, vk, um, vm, du, dv, False, False)
        return BRepBuilderAPI_MakeFace(s, 1e-7).Face()

    def transform(self, doc: str, matrix) -> DocInfo:
        d = self._doc(doc)
        M = np.asarray(matrix, float)
        if M.shape == (4, 4):
            if not np.allclose(M[3], [0, 0, 0, 1]):
                raise InputError("transform: the last row of a 4x4 matrix must be 0 0 0 1")
            M = M[:3]
        if M.shape != (3, 4) or not np.all(np.isfinite(M)):
            raise InputError("transform: matrix must be 4x4 or 3x4 finite numbers")
        L = M[:, :3]
        det = float(np.linalg.det(L))
        if det <= 0:
            raise InputError("transform: a mirror or a flat matrix is not supported (determinant {:.6g})".format(det))
        sc = det ** (1.0 / 3.0)
        R = L / sc
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-9):
            raise InputError("transform: rotation and uniform scale only (a non-uniform scale changes surface kinds)")
        t = gp_Trsf()
        t.SetValues(*[float(x) for x in M.reshape(-1)])
        return self._add(BRepBuilderAPI_Transform(d.shape, t, True).Shape(), "transform({})".format(doc))

    def cut_plane(self, doc: str, normal, offset: float) -> DocInfo:
        d = self._doc(doc)
        n = as_vec(normal, 3, "normal")
        ln = float(np.linalg.norm(n))
        if ln < 1e-12:
            raise InputError("cut_plane: normal has zero length")
        n = n / ln
        o = n * float(offset)
        face = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(*o), gp_Dir(*n))).Face()
        ref = o + n * max(d.diag, 1.0)                  # a point on the removed side
        half = BRepPrimAPI_MakeHalfSpace(face, gp_Pnt(*ref)).Solid()
        cut = BRepAlgoAPI_Cut(d.shape, half)
        if not cut.IsDone():
            raise InputError("cut_plane: the kernel's boolean failed")
        res = cut.Shape()
        if res.IsNull() or not _map(res, TopAbs_FACE):
            raise InputError("cut_plane: nothing is left on the kept side (against the normal)")
        return self._add(res, "cut_plane({})".format(doc))

    # ---- topology
    def topology(self, doc: str) -> Topology:
        d = self._doc(doc)
        solids = [{"id": i, "shells": sorted({d.find("shells", s) for s in _map(x, TopAbs_SHELL)})}
                  for i, x in enumerate(d.solids)]
        shells = []
        face_shell = [-1] * len(d.faces)
        for i, x in enumerate(d.shells):
            fs = sorted({d.find("faces", f) for f in _map(x, TopAbs_FACE)})
            for f in fs:
                if face_shell[f] < 0:
                    face_shell[f] = i
            shells.append({"id": i, "faces": fs, "closed": bool(_s(BRep_Tool, "IsClosed")(x))})
        edge_faces: List[List[int]] = [[] for _ in d.edges]
        faces = []
        for i, x in enumerate(d.faces):
            es = sorted({d.find("edges", e) for e in _map(x, TopAbs_EDGE)})
            for e in es:
                edge_faces[e].append(i)
            faces.append({"id": i, "edges": es, "orientation": "reversed" if x.Orientation() == TopAbs_REVERSED
                          else "forward", "shell": face_shell[i]})
        for f in faces:
            f["neighbours"] = sorted({g for e in f["edges"] for g in edge_faces[e] if g != f["id"]})
        edges = [{"id": i, "faces": edge_faces[i],
                  "vertices": [d.find("vertices", v) for v in _map(x, TopAbs_VERTEX)],
                  "degenerated": bool(_s(BRep_Tool, "Degenerated")(TopoDS.Edge(x)))} for i, x in enumerate(d.edges)]
        verts = [_p(_s(BRep_Tool, "Pnt")(TopoDS.Vertex(v))) for v in d.vertices]
        return Topology(solids, shells, faces, edges, verts)

    def face(self, doc: str, face: int) -> FaceInfo:
        d = self._doc(doc)
        f = d.face(face)
        a = d.adaptor(face)
        props = GProp_GProps()
        _s(BRepGProp, "SurfaceProperties")(f, props)
        lo, hi, diag = _bbox(f)
        return FaceInfo(face, SURFACE_KIND.get(a.GetType(), "other"), _surface_params(a), props.Mass(),
                        list(_s(BRepTools, "UVBounds")(f)),
                        "reversed" if f.Orientation() == TopAbs_REVERSED else "forward",
                        bool(a.IsUPeriodic()), bool(a.IsVPeriodic()), lo, hi, diag)

    # ---- evaluation
    def evaluate(self, doc: str, face: int, uv) -> SurfaceEval:
        d = self._doc(doc)
        f = d.face(face)
        a = d.adaptor(face)
        UV = as_points(uv, 2, "uv")
        n = len(UV)
        _, _, fdiag = _bbox(f)
        props = BRepLProp_SLProps(a, 2, REL_TOL * max(fdiag, 1e-300))   # lithocam.ruled's curvature tolerance
        gf = BRepGProp_Face(f)
        rev = f.Orientation() == TopAbs_REVERSED
        sgn = -1.0 if rev else 1.0
        out = {k: np.zeros((n, 3)) for k in ("points", "du", "dv", "duu", "duv", "dvv", "normal", "dir1", "dir2")}
        k1, k2, kg, km = (np.zeros(n) for _ in range(4))
        ok = np.zeros(n, bool)
        pp, vv = gp_Pnt(), gp_Vec()
        for i, (u, v) in enumerate(UV):
            u, v = float(u), float(v)
            props.SetParameters(u, v)
            out["points"][i] = _p(a.Value(u, v))
            out["du"][i], out["dv"][i] = _p(props.D1U()), _p(props.D1V())
            out["duu"][i], out["duv"][i], out["dvv"][i] = _p(props.D2U()), _p(props.DUV()), _p(props.D2V())
            gf.Normal(u, v, pp, vv)
            m = vv.Magnitude()
            if m > 0:
                out["normal"][i] = [vv.X() / m, vv.Y() / m, vv.Z() / m]
            if props.IsCurvatureDefined():
                ok[i] = True
                G, H = props.GaussianCurvature(), props.MeanCurvature() * sgn
                r = math.sqrt(max(H * H - G, 0.0))
                k1[i], k2[i], kg[i], km[i] = H + r, H - r, G, H
                if not props.IsUmbilic():
                    dmax, dmin = gp_Dir(), gp_Dir()
                    props.CurvatureDirections(dmax, dmin)
                    a1, a2 = (_p(dmax), _p(dmin)) if not rev else (_p(dmin), _p(dmax))
                    out["dir1"][i], out["dir2"][i] = a1, a2
        return SurfaceEval(out["points"], out["du"], out["dv"], out["duu"], out["duv"], out["dvv"], out["normal"],
                           k1, k2, out["dir1"], out["dir2"], kg, km, ok)

    def iso_curve(self, doc: str, face: int, direction: str, value: float, n: int = 33) -> IsoCurve:
        d = self._doc(doc)
        f = d.face(face)
        a = d.adaptor(face)
        if direction not in ("u", "v"):
            raise InputError("iso_curve: direction is 'u' (u varies, v fixed) or 'v' (v varies, u fixed)")
        if not 2 <= int(n) <= 100000:
            raise InputError("iso_curve: n must be 2 .. 100000")
        umin, umax, vmin, vmax = _s(BRepTools, "UVBounds")(f)
        surf = _s(BRep_Tool, "Surface")(f)
        if direction == "u":
            ts = np.linspace(umin, umax, int(n))
            uv = np.c_[ts, np.full(len(ts), value)]
            crv = surf.VIso(float(value))
        else:
            ts = np.linspace(vmin, vmax, int(n))
            uv = np.c_[np.full(len(ts), value), ts]
            crv = surf.UIso(float(value))
        pts = np.array([_p(a.Value(float(u), float(v))) for u, v in uv])
        tol = d.tol(None)
        inside = np.array([BRepClass_FaceClassifier(f, gp_Pnt2d(float(u), float(v)), tol).State() != TopAbs_OUT
                           for u, v in uv])
        return IsoCurve(face, direction, float(value), CURVE_KIND.get(GeomAdaptor_Curve(crv).GetType(), "other"),
                        ts, pts, inside)

    def closest_point(self, doc: str, face: int, points) -> ClosestPoints:
        d = self._doc(doc)
        f = d.face(face)
        P = as_points(points, 3, "points")
        surf = _s(BRep_Tool, "Surface")(f)
        sa = ShapeAnalysis_Surface(surf)
        umin, umax, vmin, vmax = _s(BRepTools, "UVBounds")(f)
        a = d.adaptor(face)
        tol = d.tol(None)
        out, uvs, dist = np.zeros((len(P), 3)), np.zeros((len(P), 2)), np.zeros(len(P))
        for i, q in enumerate(P):
            ex = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*q)).Vertex(), f)
            if not ex.IsDone() or ex.NbSolution() < 1:
                raise RuntimeError("closest_point: the kernel found no solution for point {}".format(i))
            p = ex.PointOnShape2(1)
            uv = sa.ValueOfUV(p, tol)
            u, v = uv.X(), uv.Y()
            if a.IsUPeriodic():
                u = _wrap(u, umin, umax, a.UPeriod())
            if a.IsVPeriodic():
                v = _wrap(v, vmin, vmax, a.VPeriod())
            out[i], uvs[i], dist[i] = _p(p), (u, v), ex.Value()
        return ClosestPoints(face, out, uvs, dist)

    def edge(self, doc: str, edge: int) -> EdgeInfo:
        d = self._doc(doc)
        e = d.edge(edge)
        degen = bool(_s(BRep_Tool, "Degenerated")(e))
        if degen:
            return EdgeInfo(edge, "degenerated", {}, [0.0, 0.0], 0.0, True, True)
        c = BRepAdaptor_Curve(e)
        length = _s(GCPnts_AbscissaPoint, "Length")(c)
        return EdgeInfo(edge, CURVE_KIND.get(c.GetType(), "other"), _curve_params(c),
                        [c.FirstParameter(), c.LastParameter()], length, bool(c.IsClosed()), False)

    def edge_eval(self, doc: str, edge: int, t) -> CurveEval:
        d = self._doc(doc)
        e = d.edge(edge)
        if _s(BRep_Tool, "Degenerated")(e):
            raise InputError("edge {} is degenerated (no curve)".format(edge))
        c = BRepAdaptor_Curve(e)
        T = np.asarray(t, float).reshape(-1)
        P, D1, D2 = (np.zeros((len(T), 3)) for _ in range(3))
        p, v1, v2 = gp_Pnt(), gp_Vec(), gp_Vec()
        for i, x in enumerate(T):
            c.D2(float(x), p, v1, v2)
            P[i], D1[i], D2[i] = _p(p), _p(v1), _p(v2)
        return CurveEval(P, D1, D2)

    # ---- queries
    def classify_uv(self, doc: str, face: int, uv, tol=None) -> Classified:
        d = self._doc(doc)
        f = d.face(face)
        t = d.tol(tol)
        UV = as_points(uv, 2, "uv")
        st = np.array([STATE.get(BRepClass_FaceClassifier(f, gp_Pnt2d(float(u), float(v)), t).State(), 3)
                       for u, v in UV], np.int8)
        return Classified(st, t)

    def classify_point(self, doc: str, points, tol=None) -> Classified:
        d = self._doc(doc)
        t = d.tol(tol)
        P = as_points(points, 3, "points")
        st = np.array([STATE.get(BRepClass3d_SolidClassifier(d.shape, gp_Pnt(*map(float, q)), t).State(), 3)
                       for q in P], np.int8)
        return Classified(st, t)

    def intersect_line(self, doc: str, origin, direction, t_min: float, t_max: float, tol=None) -> LineHits:
        d = self._doc(doc)
        t = d.tol(tol)
        o, dv = as_vec(origin, 3, "origin"), as_vec(direction, 3, "direction")
        if float(np.linalg.norm(dv)) == 0.0:
            raise InputError("intersect_line: direction has zero length")
        inter = d._inter.get(t)
        if inter is None:
            inter = d._inter[t] = IntCurvesFace_ShapeIntersector()
            inter.Load(d.shape, t)
        inter.Perform(gp_Lin(gp_Pnt(*map(float, o)), gp_Dir(*map(float, dv))), float(t_min), float(t_max))
        n = inter.NbPnt() if inter.IsDone() else 0
        ws = [inter.WParameter(i) for i in range(1, n + 1)]
        pts = [_p(inter.Pnt(i)) for i in range(1, n + 1)]
        fs = [d.find("faces", inter.Face(i)) for i in range(1, n + 1)]
        order = sorted(range(n), key=lambda i: ws[i])
        return LineHits(np.array([ws[i] for i in order], float), np.array([pts[i] for i in order], float).reshape(-1, 3),
                        np.array([fs[i] for i in order], np.int32), t)

    def section(self, doc: str, origin, normal, deflection=None) -> Section:
        d = self._doc(doc)
        defl = positive(deflection, "deflection") if deflection is not None else DEFAULT_CHORD_MM
        o, n = as_vec(origin, 3, "origin"), as_vec(normal, 3, "normal")
        if float(np.linalg.norm(n)) == 0.0:
            raise InputError("section: normal has zero length")
        sec = BRepAlgoAPI_Section(d.shape, gp_Pln(gp_Pnt(*map(float, o)), gp_Dir(*map(float, n))), False)
        sec.ComputePCurveOn1(True)
        sec.Approximation(True)
        sec.Build()
        if not sec.IsDone():
            raise RuntimeError("section: the kernel's section failed")
        res = sec.Shape()
        edges = [TopoDS.Edge(e) for e in _map(res, TopAbs_EDGE)]
        verts = _map(res, TopAbs_VERTEX)
        vidx = _index(verts)

        def vid(v):
            for i in vidx.get(_hash(v), ()):
                if verts[i].IsSame(v):
                    return i
            return next(i for i, x in enumerate(verts) if x.IsSame(v))

        ends, face_of = [], []
        for e in edges:
            fo = TopoDS_Face()
            face_of.append(d.find("faces", fo) if sec.HasAncestorFaceOn1(e, fo) else -1)
            ends.append((vid(_s(TopExp, "FirstVertex")(e)), vid(_s(TopExp, "LastVertex")(e))))
        at: Dict[int, List[int]] = {}
        for i, (a, b) in enumerate(ends):
            at.setdefault(a, []).append(i)
            at.setdefault(b, []).append(i)
        used = [False] * len(edges)
        polylines = []
        for start in range(len(edges)):
            if used[start]:
                continue
            used[start] = True
            chain = [(start, False)]
            tail = ends[start][1]
            while True:                                         # forward
                nxt = [i for i in at.get(tail, ()) if not used[i]]
                if not nxt:
                    break
                i = nxt[0]
                used[i] = True
                rev = ends[i][1] == tail and ends[i][0] != tail
                chain.append((i, rev))
                tail = ends[i][0] if rev else ends[i][1]
            head = ends[start][0]
            while True:                                         # backward
                nxt = [i for i in at.get(head, ()) if not used[i]]
                if not nxt:
                    break
                i = nxt[0]
                used[i] = True
                rev = ends[i][0] == head and ends[i][1] != head
                chain.insert(0, (i, rev))
                head = ends[i][1] if rev else ends[i][0]
            pts: List[List[float]] = []
            seg_face: List[int] = []
            curves = []
            for i, rev in chain:
                _, _, ep, info = _curve_entry(edges[i], defl, rev)
                info["face"] = face_of[i]
                curves.append(info)
                before = len(pts)
                _join(pts, ep, 1e-9 * max(d.diag, 1.0))
                seg_face.extend([face_of[i]] * (len(pts) - max(before, 1)))
            closed = len(pts) > 2 and math.dist(pts[0], pts[-1]) <= 1e-7 * max(d.diag, 1.0)
            polylines.append({"points": np.array(pts, float), "segment_face": np.array(seg_face, np.int32),
                              "closed": bool(closed), "curves": curves})
        return Section(polylines, defl, exactness="sampled", tolerance=defl)      # curves exact, points sampled

    def offset_boundary(self, doc: str, face: int, distance: float, mode: str = "normal", deflection=None) -> Offset:
        d = self._doc(doc)
        f = d.face(face)
        a = d.adaptor(face)
        dist = float(distance)
        defl = positive(deflection, "deflection") if deflection is not None else DEFAULT_CHORD_MM
        planar = a.GetType() == ST.GeomAbs_Plane
        eps = 1e-9 * max(d.diag, 1.0)
        loops = []
        if mode == "in_plane":
            if not planar:
                raise InputError("offset_boundary: an in-plane offset needs a planar face (face {} is {})".format(
                    face, SURFACE_KIND.get(a.GetType(), "other")))
            mo = BRepOffsetAPI_MakeOffset(f, GeomAbs_JoinType.GeomAbs_Arc)
            mo.Perform(dist)
            if not mo.IsDone():
                raise RuntimeError("offset_boundary: the kernel's planar offset failed at {} mm".format(dist))
            for w in _map(mo.Shape(), TopAbs_WIRE):
                pts, curves = [], []
                we = BRepTools_WireExplorer(TopoDS.Wire(w))
                while we.More():
                    e = we.Current()
                    _, _, ep, info = _curve_entry(e, defl, e.Orientation() == TopAbs_REVERSED)
                    curves.append(info)
                    _join(pts, ep, eps)
                    we.Next()
                loops.append({"points": np.array(pts, float), "closed": len(pts) > 2 and
                              math.dist(pts[0], pts[-1]) <= 1e-7 * max(d.diag, 1.0), "exact": True, "curves": curves})
            return Offset(face, mode, dist, loops, defl)
        if mode != "normal":
            raise InputError("offset_boundary: mode is 'normal' or 'in_plane' (got {!r})".format(mode))
        gf = BRepGProp_Face(f)
        pp, vv = gp_Pnt(), gp_Vec()
        for w in _map(f, TopAbs_WIRE):
            pts, curves = [], []
            we = BRepTools_WireExplorer(TopoDS.Wire(w), f)
            while we.More():
                e = we.Current()
                rev = e.Orientation() == TopAbs_REVERSED
                c, ts, ep, info = _curve_entry(e, defl, rev)
                c2 = BRepAdaptor_Curve2d(e, f)
                moved = []
                for t, p in zip(ts, ep):
                    uv = c2.Value(t)
                    gf.Normal(uv.X(), uv.Y(), pp, vv)
                    m = vv.Magnitude()
                    nn = [vv.X() / m, vv.Y() / m, vv.Z() / m] if m > 0 else [0.0, 0.0, 0.0]
                    moved.append([p[k] + dist * nn[k] for k in range(3)])
                if planar:
                    info["translation"] = [dist * x for x in nn]
                curves.append(info)
                _join(pts, moved, eps)
                we.Next()
            loops.append({"points": np.array(pts, float), "closed": len(pts) > 2 and
                          math.dist(pts[0], pts[-1]) <= 1e-7 * max(d.diag, 1.0), "exact": planar,
                          "curves": curves if planar else []})
        return Offset(face, mode, dist, loops, defl, exactness="exact" if planar else "sampled",
                      tolerance=None if planar else defl)

    # ---- output
    def tessellate(self, doc: str, chord_tol=DEFAULT_CHORD_MM, angle_tol=DEFAULT_ANGLE_RAD) -> Tessellation:
        d = self._doc(doc)
        ct, at = positive(chord_tol, "chord_tol"), positive(angle_tol, "angle_tol")
        _s(BRepTools, "Clean")(d.shape)                     # drop any older triangulation: same input, same mesh
        BRepMesh_IncrementalMesh(d.shape, ct, False, at, False)
        V, T, FID = [], [], []
        base = 0
        for fi, x in enumerate(d.faces):
            f = TopoDS.Face(x)
            loc = TopLoc_Location()
            tri = _s(BRep_Tool, "Triangulation")(f, loc)
            if tri is None:
                continue
            trsf = loc.Transformation()
            nn = tri.NbNodes()
            V.extend(_p(tri.Node(i).Transformed(trsf)) for i in range(1, nn + 1))
            rev = f.Orientation() == TopAbs_REVERSED
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                T.append((base + a - 1, base + c - 1, base + b - 1) if rev else (base + a - 1, base + b - 1,
                                                                               base + c - 1))
                FID.append(fi)
            base += nn
        return Tessellation(np.array(V, float).reshape(-1, 3), np.array(T, np.int32).reshape(-1, 3),
                            np.array(FID, np.int32), ct, at, exactness="sampled", tolerance=ct)

    def mass(self, doc: str, solid=None) -> MassProps:
        d = self._doc(doc)
        if solid is None:
            shape = d.shape
        else:
            if not isinstance(solid, int) or not 0 <= solid < len(d.solids):
                raise InputError("solid id {} is not in 0 .. {}".format(solid, len(d.solids) - 1))
            shape = d.solids[solid]
        vp, sp = GProp_GProps(), GProp_GProps()
        _s(BRepGProp, "VolumeProperties")(shape, vp)
        _s(BRepGProp, "SurfaceProperties")(shape, sp)
        I = vp.MatrixOfInertia()
        cm = vp.CentreOfMass() if vp.Mass() != 0 else sp.CentreOfMass()
        return MassProps(vp.Mass(), sp.Mass(), _p(cm), [[I.Value(i, j) for j in range(1, 4)] for i in range(1, 4)],
                         solid)

    def write_step(self, doc: str, path: str) -> Written:
        d = self._doc(doc)
        p = Path(path)
        if not p.parent.is_dir():
            raise InputError("folder not found: {}".format(p.parent))
        w = STEPControl_Writer()
        if int(w.Transfer(d.shape, STEPControl_StepModelType.STEPControl_AsIs)) != 1:
            raise RuntimeError("write_step: the kernel could not translate the shape")
        if int(w.Write(str(p))) != 1:
            raise RuntimeError("write_step: the kernel could not write {}".format(p))
        return Written(str(p), p.stat().st_size, "step")


def _wrap(x: float, lo: float, hi: float, period: float) -> float:
    eps = 1e-9 * max(period, 1.0)
    while x < lo - eps:
        x += period
    while x > hi + eps:
        x -= period
    return x


# ---------------------------------------------------------------- stage B3 methods (installed on Backend)
from . import occ_curves, occ_model, occ_record, occ_shapes  # noqa: E402

Backend._open_plain = Backend.open
Backend.open = occ_shapes.open_with_health
for _mod in (occ_curves, occ_shapes, occ_model, occ_record):
    for _f in _mod.METHODS:
        setattr(Backend, _f.__name__, _f)
