# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Backend 1 (OpenCASCADE): modelling operations for stone parts. Revolve, sweep along a path, loft through
sections, fillet, chamfer, draft, shell, thicken; geodesic offset of a curve on a face; face-face and
surface-surface intersection curves. Every body result passes the kernel's validity check or is refused with the
kernel's reason. Methods here are installed on occ.Backend.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepOffsetAPI import (BRepOffsetAPI_DraftAngle, BRepOffsetAPI_MakePipeShell, BRepOffsetAPI_MakeThickSolid,
                               BRepOffsetAPI_ThruSections)
from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
from OCP.BRepTools import BRepTools
from OCP.GCPnts import GCPnts_UniformAbscissa
from OCP.GeomAbs import GeomAbs_JoinType
from OCP.GeomAdaptor import GeomAdaptor_Curve
from OCP.gp import gp_Ax1, gp_Dir, gp_Pln, gp_Pnt, gp_Pnt2d
from OCP.ShapeAnalysis import ShapeAnalysis_Surface
from OCP.TopAbs import TopAbs_EDGE, TopAbs_OUT, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopoDS import TopoDS
from OCP.BRepLib import BRepLib

from .api import DEFAULT_CHORD_MM, InputError, Refused, as_vec, positive
from .occ import _map, _p, _s, _sample_curve
from .occ_curves import _interpolate, curve_from_record, curve_record, curve_record_edge, planar_face, profile_wire
from .occ_shapes import List_TopoDS_Shape, _check, _volume as _signed_volume, parent_map, resolve_edges, resolve_faces
from .results import SAMPLED, CurveSet


def _kernel(e: Exception) -> str:
    msg = str(e).strip()
    return "{}{}".format(type(e).__name__, ": " + msg if msg else "")


def _run(what: str, build):
    """Run a kernel build step; a kernel exception becomes Refused with the kernel's reason."""
    try:
        return build()
    except (InputError, Refused):
        raise
    except Exception as e:  # noqa: BLE001 - the kernel's own failure, passed on with its name
        raise Refused("{}: the kernel refused ({})".format(what, _kernel(e))) from None


def _done(mk, what: str, extra: str = ""):
    if not mk.IsDone():
        raise Refused("{}: the kernel did not finish{}".format(what, extra))
    return mk.Shape()


def _profile_parents(mk, out_doc, edges, label: str) -> List[Dict[str, object]]:
    """Faces swept, revolved or lofted from profile edges: which profile curve each came from."""
    out = [{"face": i, "from": [], "how": "new"} for i in range(len(out_doc.faces))]
    for k, e in enumerate(edges):
        for s in mk.Generated(e):
            j = out_doc.find("faces", s)
            if j >= 0:
                out[j]["from"].append([label, "curve", k])
                out[j]["how"] = "generated"
    return out


# ---------------------------------------------------------------- solids from profiles


def revolve(self, profile, axis_origin, axis_dir, angle: float = 360.0):
    """A closed planar profile turned about an axis (a solid), or an open profile (a sheet). angle in degrees."""
    ang = float(angle)
    if not 0 < abs(ang) <= 360:
        raise InputError("angle must be in (0, 360] degrees (or negative)")
    ax = gp_Ax1(gp_Pnt(*as_vec(axis_origin, 3, "axis_origin")), gp_Dir(*as_vec(axis_dir, 3, "axis_dir")))
    w = profile_wire(self, profile)
    base = planar_face(self, profile) if _s(BRep_Tool, "IsClosed")(w) else w
    mk = _run("revolve", lambda: BRepPrimAPI_MakeRevol(base, ax, math.radians(ang), True))
    res = _done(mk, "revolve")
    rep = _check(res, "revolve")
    info = self._add(res, "revolve")
    info.parents = _profile_parents(mk, self.docs[info.doc], [e for e in _map(base, TopAbs_EDGE)], "profile")
    info.report = rep
    return info


def sweep(self, profile, path, frenet: bool = True, solid: bool = True):
    """A profile swept along a path (curve records joined end to end). The profile is placed where the path
    starts, normally across it. frenet: the profile turns with the path's Frenet frame (else the corrected
    Frenet frame of the kernel)."""
    spine = profile_wire(self, path)
    prof = profile_wire(self, profile)

    def build():
        mk = BRepOffsetAPI_MakePipeShell(spine)
        mk.SetMode(bool(frenet))
        mk.Add(prof, False, False)
        mk.Build()
        if solid and _s(BRep_Tool, "IsClosed")(prof):
            mk.MakeSolid()
        return mk

    mk = _run("sweep", build)
    res = _done(mk, "sweep")
    rep = _check(res, "sweep")
    info = self._add(res, "sweep")
    info.parents = _profile_parents(mk, self.docs[info.doc], [e for e in _map(prof, TopAbs_EDGE)], "profile")
    info.report = rep
    return info


def loft(self, sections, solid: bool = True, ruled: bool = False):
    """A body through two or more section profiles in order (ruled: straight between sections)."""
    if not isinstance(sections, (list, tuple)) or len(sections) < 2:
        raise InputError("loft takes a list of at least two section profiles")
    wires = [profile_wire(self, s) for s in sections]

    def build():
        mk = BRepOffsetAPI_ThruSections(bool(solid), bool(ruled), 1e-6)
        for w in wires:
            mk.AddWire(w)
        mk.Build()
        return mk

    mk = _run("loft", build)
    res = _done(mk, "loft")
    rep = _check(res, "loft")
    info = self._add(res, "loft")
    edges = [e for w in wires for e in _map(w, TopAbs_EDGE)]
    info.parents = _profile_parents(mk, self.docs[info.doc], edges, "sections")
    info.report = rep
    return info


# ---------------------------------------------------------------- edge and face modifiers


def _fillet_reason(mk) -> str:
    try:
        n = mk.NbFaultyContours()
        if n:
            sts = [str(mk.StripeStatus(mk.FaultyContour(i))).split(".")[-1] for i in range(1, n + 1)]
            named = [x for x in sts if x != "ChFiDS_Ok"]
            return "; {} faulty contour(s): {}".format(n, ", ".join(named) if named else "the kernel gave no reason")
    except Exception:  # noqa: BLE001 - the reason is a courtesy
        pass
    return ""


def fillet(self, doc: str, radius: float, edges="convex"):
    """Constant-radius fillet on the selected edges (ids or a selector: all, convex, concave, face:F, ...)."""
    d = self._doc(doc)
    r = positive(radius, "radius")
    ids = resolve_edges(d, edges)
    if not ids:
        raise InputError("fillet: the selector {!r} chose no edge".format(edges))
    mk = BRepFilletAPI_MakeFillet(d.shape)
    for i in ids:
        mk.Add(r, d.edge(i))
    _run("fillet", mk.Build)
    if not mk.IsDone():
        raise Refused("fillet: the kernel could not fillet radius {} mm on {} edge(s){}".format(r, len(ids),
                                                                                             _fillet_reason(mk)))
    return _finish(self, mk, d, "fillet", {"edges": ids, "radius": r})


def chamfer(self, doc: str, distance: float, edges="convex"):
    """Symmetric chamfer of `distance` mm on the selected edges."""
    d = self._doc(doc)
    dist = positive(distance, "distance")
    ids = resolve_edges(d, edges)
    if not ids:
        raise InputError("chamfer: the selector {!r} chose no edge".format(edges))
    mk = BRepFilletAPI_MakeChamfer(d.shape)
    for i in ids:
        mk.Add(dist, d.edge(i))
    _run("chamfer", mk.Build)
    if not mk.IsDone():
        raise Refused("chamfer: the kernel could not chamfer {} mm on {} edge(s)".format(dist, len(ids)))
    return _finish(self, mk, d, "chamfer", {"edges": ids, "distance": dist})


def draft(self, doc: str, faces, angle: float, pull, neutral_origin):
    """Taper the selected faces by `angle` degrees about the neutral plane (through neutral_origin, normal to the
    pull direction). The faces turn so the body narrows along the pull direction for a positive angle."""
    d = self._doc(doc)
    ids = resolve_faces(self, d, faces)
    if not ids:
        raise InputError("draft: the selector {!r} chose no face".format(faces))
    a = math.radians(float(angle))
    if not 0 < abs(a) < math.pi / 2:
        raise InputError("draft angle must be between 0 and 90 degrees")
    pd = gp_Dir(*as_vec(pull, 3, "pull"))
    pln = gp_Pln(gp_Pnt(*as_vec(neutral_origin, 3, "neutral_origin")), pd)
    mk = BRepOffsetAPI_DraftAngle(d.shape)
    for i in ids:
        mk.Add(d.face(i), pd, a, pln, True)
        if not mk.AddDone():
            j = d.find("faces", mk.ProblematicShape())
            raise Refused("draft: the kernel refused face {} (status {})".format(j if j >= 0 else i,
                                                                                str(mk.Status()).split(".")[-1]))
    _run("draft", mk.Build)
    if not mk.IsDone():
        raise Refused("draft: the kernel could not rebuild the body (status {})".format(str(mk.Status()).split(".")[-1]))
    return _finish(self, mk, d, "draft", {"faces": ids, "angle_deg": float(angle)})


def shell(self, doc: str, thickness: float, open_faces=None, outward: bool = False):
    """Hollow a solid to a wall of `thickness` mm (inward unless outward), removing the open faces (a selector;
    none: a closed hollow)."""
    d = self._doc(doc)
    t = positive(thickness, "thickness")
    ids = resolve_faces(self, d, open_faces) if open_faces not in (None, "", []) else []
    lst = List_TopoDS_Shape()
    for i in ids:
        lst.Append(d.face(i))

    def build():
        mk = BRepOffsetAPI_MakeThickSolid()
        mk.MakeThickSolidByJoin(d.shape, lst, t if outward else -t, 1e-6, Join=GeomAbs_JoinType.GeomAbs_Arc)
        mk.Build()
        return mk

    mk = _run("shell", build)
    if not mk.IsDone():
        raise Refused("shell: the kernel could not offset the faces by {} mm".format(t))
    return _finish(self, mk, d, "shell", {"open_faces": ids, "thickness": t, "outward": bool(outward)})


def thicken(self, doc: str, thickness: float):
    """A sheet made into a solid of `thickness` mm (along the face normal; negative: the other way)."""
    d = self._doc(doc)
    t = float(thickness)
    if t == 0:
        raise InputError("thickness must not be 0")

    def build():
        mk = BRepOffsetAPI_MakeThickSolid()
        mk.MakeThickSolidBySimple(d.shape, t)
        mk.Build()
        return mk

    mk = _run("thicken", build)
    if not mk.IsDone():
        raise Refused("thicken: the kernel could not thicken by {} mm".format(t))
    return _finish(self, mk, d, "thicken", {"thickness": t})


def _finish(self, mk, d, what: str, rep: Dict[str, object]):
    res = mk.Shape()
    rep.update(_check(res, what))
    if _signed_volume(res) < 0:                     # an inside-out solid: turn it the right way and say so
        for s in _map(res, TopAbs_SOLID):
            _s(BRepLib, "OrientClosedSolid")(TopoDS.Solid(s))
        if _signed_volume(res) < 0:
            res = res.Reversed()
        rep["reoriented"] = "the kernel's solid was inside out; its orientation was turned"
    info = self._add(res, what)
    info.parents = parent_map(mk, [("a", d)], self.docs[info.doc])
    info.report = rep
    return info


# ---------------------------------------------------------------- curves on and between faces


def intersect(self, doc_a: str, face_a: int, doc_b: str, face_b: int, trimmed: bool = True,
              deflection: Optional[float] = None):
    """Intersection curves of two faces (trimmed=True) or of their surfaces over the faces' parameter boxes
    (trimmed=False). Curves are the kernel's exact section edges; points are samples within deflection."""
    defl = positive(deflection, "deflection") if deflection is not None else DEFAULT_CHORD_MM
    da, db = self._doc(doc_a), self._doc(doc_b)
    fa, fb = da.face(int(face_a)), db.face(int(face_b))
    if not trimmed:
        fa, fb = _untrimmed(fa), _untrimmed(fb)

    def build():
        s = BRepAlgoAPI_Section(fa, fb, False)
        s.ComputePCurveOn1(True)
        s.Approximation(True)
        s.Build()
        return s

    sec = _run("intersect", build)
    if not sec.IsDone():
        raise Refused("intersect: the kernel's section failed")
    out = []
    for e in _map(sec.Shape(), TopAbs_EDGE):
        rec = curve_record_edge(TopoDS.Edge(e))
        _, P = _sample_curve(BRepAdaptor_Curve(TopoDS.Edge(e)), defl)
        out.append({"curve": rec, "points": np.array(P, float), "faces": [int(face_a), int(face_b)]})
    return CurveSet(out, exactness=SAMPLED, tolerance=defl)


def _untrimmed(f):
    u0, u1, v0, v1 = _s(BRepTools, "UVBounds")(f)
    s = _s(BRep_Tool, "Surface")(f)
    mk = BRepBuilderAPI_MakeFace(s, u0, u1, v0, v1, 1e-7)
    if not mk.IsDone():
        raise Refused("intersect: cannot build the untrimmed patch of a face")
    return mk.Face()


def geodesic_offset(self, doc: str, face: int, curve, distance: float, n: int = 33, steps: int = 64):
    """The curve moved `distance` mm along the face, along geodesics that leave the curve at right angles
    (positive: to the left of the curve seen from outside, n x t). Integrated in the face's parameters with
    fourth-order Runge-Kutta from the surface's first and second derivatives; the error is estimated by halving
    the step and given as `tolerance`. Points that leave the face's trim are flagged."""
    d = self._doc(doc)
    f = d.face(int(face))
    dist = float(distance)
    if dist == 0:
        raise InputError("distance must not be 0")
    if not 2 <= int(n) <= 10000 or not 4 <= int(steps) <= 100000:
        raise InputError("n must be 2 .. 10000 and steps 4 .. 100000")
    c, t0, t1 = curve_from_record(self, curve)
    ga = GeomAdaptor_Curve(c, t0, t1)
    ua = GCPnts_UniformAbscissa(ga, int(n), t0, t1)
    if not ua.IsDone():
        raise Refused("geodesic_offset: cannot divide the curve by arc length")
    ts = [ua.Parameter(i) for i in range(1, ua.NbPoints() + 1)]
    a = d.adaptor(int(face))
    props = BRepLProp_SLProps(a, 2, 1e-9)
    surf = _s(BRep_Tool, "Surface")(f)
    sa = ShapeAnalysis_Surface(surf)
    sign = -1.0 if f.Orientation() == TopAbs_REVERSED else 1.0
    tol = d.tol(None)

    def derivs(u, v):
        props.SetParameters(u, v)
        return (np.array(_p(props.D1U())), np.array(_p(props.D1V())), np.array(_p(props.D2U())),
                np.array(_p(props.DUV())), np.array(_p(props.D2V())))

    def accel(u, v, du, dv):
        Su, Sv, Suu, Suv, Svv = derivs(u, v)
        g = np.array([[Su @ Su, Su @ Sv], [Su @ Sv, Sv @ Sv]])
        gi = np.linalg.inv(g)
        b_uu = np.array([Suu @ Su, Suu @ Sv])
        b_uv = np.array([Suv @ Su, Suv @ Sv])
        b_vv = np.array([Svv @ Su, Svv @ Sv])
        q = du * du * b_uu + 2 * du * dv * b_uv + dv * dv * b_vv     # S_ij x'^i x'^j projected on S_l
        return -gi @ q

    def shoot(u, v, du, dv, length, m):
        h = length / m
        y = np.array([u, v, du, dv], float)

        def fn(y):
            ac = accel(y[0], y[1], y[2], y[3])
            return np.array([y[2], y[3], ac[0], ac[1]])

        for _ in range(m):
            k1 = fn(y)
            k2 = fn(y + h / 2 * k1)
            k3 = fn(y + h / 2 * k2)
            k4 = fn(y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            Su, Sv = derivs(y[0], y[1])[:2]
            sp = np.linalg.norm(Su * y[2] + Sv * y[3])
            if sp > 0:
                y[2:] /= sp                                   # keep unit speed: the parameter is arc length
        return y

    pts, err, inside = [], 0.0, []
    for t in ts:
        p = c.Value(t)
        uv = sa.ValueOfUV(p, tol)
        u, v = uv.X(), uv.Y()
        tan = np.array(_p(GeomAdaptor_Curve(c).DN(t, 1)))
        Su, Sv = derivs(u, v)[:2]
        nrm = np.cross(Su, Sv)
        nrm = sign * nrm / np.linalg.norm(nrm)
        w = np.cross(nrm, tan)
        w = w / np.linalg.norm(w) * math.copysign(1.0, dist)
        J = np.c_[Su, Sv]
        duv = np.linalg.lstsq(J, w, rcond=None)[0]
        duv = duv / np.linalg.norm(J @ duv)
        y1 = shoot(u, v, duv[0], duv[1], abs(dist), int(steps))
        y2 = shoot(u, v, duv[0], duv[1], abs(dist), 2 * int(steps))
        q1, q2 = np.array(_p(a.Value(y1[0], y1[1]))), np.array(_p(a.Value(y2[0], y2[1])))
        err = max(err, float(np.linalg.norm(q1 - q2)))
        pts.append(q2)
        inside.append(BRepClass_FaceClassifier(f, gp_Pnt2d(float(y2[0]), float(y2[1])), tol).State() != TopAbs_OUT)
    P = np.array(pts)
    ci = _interpolate(P, False)
    rec = curve_record(ci, ci.FirstParameter(), ci.LastParameter())
    return CurveSet([{"curve": rec, "points": P, "faces": [int(face)], "inside": np.array(inside, bool)}],
                    exactness=SAMPLED, tolerance=err)


METHODS = [revolve, sweep, loft, fillet, chamfer, draft, shell, thicken, intersect, geodesic_offset]
