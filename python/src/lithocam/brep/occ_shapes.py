# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Backend 1 (OpenCASCADE): bodies, assemblies, import health and healing, split, booleans, edge and face
selectors, STEP units and IGES out. Methods here are installed on occ.Backend.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Check, BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Splitter
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.ChFi3d import ChFi3d
from OCP.ChFiDS import ChFiDS_TypeOfConcavity
from OCP.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Trsf
from OCP.GProp import GProp_GProps
from OCP.IGESControl import IGESControl_Controller, IGESControl_Writer
from OCP.Interface import Interface_Static
from OCP.ShapeAnalysis import ShapeAnalysis_ShapeTolerance
from OCP.ShapeExtend import ShapeExtend_Status
from OCP.ShapeFix import ShapeFix_Shape
from OCP.STEPCAFControl import STEPCAFControl_Reader, STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import (TopAbs_COMPOUND, TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX)
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Iterator
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

from .api import DEFAULT_CHORD_MM, InputError, Refused, as_vec, positive
from .occ import _Doc, _map, _p, _s
from .results import ESTIMATED, Bodies, EdgeSelection, Health, Written

try:
    from OCP.collections import List_TopoDS_Shape, Sequence_TDF_Label
except ImportError:                                         # OCP 7
    from OCP.TDF import TDF_LabelSequence as Sequence_TDF_Label
    from OCP.TopTools import TopTools_ListOfShape as List_TopoDS_Shape

UNITS = {"mm": "MM", "inch": "INCH", "in": "INCH", "m": "M"}
IGES_UNITS = {"mm": "MM", "inch": "IN", "in": "IN", "m": "M"}


# ---------------------------------------------------------------- history (parents of new faces)


def parent_map(maker, inputs, out_doc: _Doc, edges_too: bool = True) -> List[Dict[str, object]]:
    """For each face of the result: which input faces (or edges) it came from, through the kernel's history.
    inputs: [(label, _Doc)]. how: kept (the same face), modified, generated (from a face or an edge), new."""
    src: Dict[int, Dict[str, object]] = {i: {"face": i, "from": [], "how": "new"} for i in range(len(out_doc.faces))}

    def note(shape, label, kind, idx, how):
        j = out_doc.find("faces", shape)
        if j < 0:
            return
        rec = src[j]
        rec["from"].append([label, kind, idx])
        order = {"new": 0, "generated": 1, "modified": 2, "kept": 3}
        if order[how] > order[rec["how"]]:
            rec["how"] = how

    for label, d in inputs:
        for i, f in enumerate(d.faces):
            if out_doc.find("faces", f) >= 0:
                note(f, label, "face", i, "kept")
                continue
            for s in maker.Modified(f):
                note(s, label, "face", i, "modified")
            for s in maker.Generated(f):
                note(s, label, "face", i, "generated")
        if edges_too:
            for i, e in enumerate(d.edges):
                for s in maker.Generated(e):
                    note(s, label, "edge", i, "generated")
            for i, v in enumerate(d.vertices):
                for s in maker.Generated(v):
                    note(s, label, "vertex", i, "generated")
    return [src[i] for i in range(len(out_doc.faces))]


def _check(shape, what: str) -> Dict[str, object]:
    """The kernel's validity checker on a result; Refused when it fails."""
    if shape is None or shape.IsNull():
        raise Refused("{}: the kernel returned no shape".format(what))
    if not _map(shape, TopAbs_FACE):
        raise Refused("{}: the result is empty".format(what))
    ok = bool(BRepCheck_Analyzer(shape).IsValid())
    if not ok:
        raise Refused("{}: the kernel's result fails its own validity check (BRepCheck); it is not returned".format(
            what))
    return {"valid": True, "checker": "BRepCheck_Analyzer"}


def _volume(shape) -> float:
    p = GProp_GProps()
    _s(BRepGProp, "VolumeProperties")(shape, p)
    return p.Mass()


# ---------------------------------------------------------------- bodies and assemblies


def _bodies_of(d: _Doc) -> List[Dict[str, object]]:
    out = []
    in_solid = set()
    for i, s in enumerate(d.solids):
        fs = sorted({d.find("faces", f) for f in _map(s, TopAbs_FACE)})
        for sh in _map(s, TopAbs_SHELL):
            in_solid.add(d.find("shells", sh))
        out.append({"kind": "solid", "shape": s, "solid": i, "faces": fs})
    in_shell = set()
    for i, sh in enumerate(d.shells):
        fs = sorted({d.find("faces", f) for f in _map(sh, TopAbs_FACE)})
        in_shell.update(fs)
        if i in in_solid:
            continue
        closed = bool(_s(BRep_Tool, "IsClosed")(sh))
        out.append({"kind": "shell" if closed else "sheet", "shape": sh, "shell": i, "faces": fs})
    for i, f in enumerate(d.faces):
        if i not in in_shell:
            out.append({"kind": "sheet", "shape": f, "faces": [i]})
    for k, b in enumerate(out):
        b["id"] = k
    meta = getattr(d, "instances", None)
    if meta:
        for b in out:
            for m in meta:
                if b["faces"] and b["faces"][0] in m["face_set"]:
                    b.update(name=m["name"], path=m["path"], matrix=m["matrix"], mirrored=m["mirrored"])
                    break
    return out


def bodies(self, doc: str):
    d = self._doc(doc)
    return Bodies(doc, [{k: v for k, v in b.items() if k != "shape"} for b in _bodies_of(d)])


def _name(label) -> str:
    attr = TDataStd_Name()
    try:
        if label.FindAttribute(_s(TDataStd_Name, "GetID")(), attr):
            return TCollection_AsciiString(attr.Get()).ToCString()
    except Exception:  # noqa: BLE001 - a missing name is an empty name
        pass
    return ""


def _matrix(trsf: gp_Trsf) -> List[List[float]]:
    return [[trsf.Value(i, j) for j in range(1, 5)] for i in range(1, 4)] + [[0.0, 0.0, 0.0, 1.0]]


def open_assembly(self, path: str):
    """A STEP file with its product structure: one document holding every leaf part at its placement; Bodies
    lists the placed bodies with name, path and placement. A file without assembly structure gives one body."""
    p = Path(path)
    if not p.is_file():
        raise InputError("file not found: {}".format(p))
    xdoc = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
    app = _s(XCAFApp_Application, "GetApplication")()
    app.InitDocument(xdoc)
    r = STEPCAFControl_Reader()
    r.SetNameMode(True)
    if int(r.ReadFile(str(p))) != 1:
        raise InputError("cannot read STEP file {}".format(p.name))
    if not r.Transfer(xdoc):
        raise Refused("the kernel could not transfer the STEP product structure of {}".format(p.name))
    tool = _s(XCAFDoc_DocumentTool, "ShapeTool")(xdoc.Main())
    free = Sequence_TDF_Label()
    tool.GetFreeShapes(free)
    leaves = []

    def walk(label, trsf: gp_Trsf, names: List[str]):
        nm = _name(label)
        if _s(XCAFDoc_ShapeTool, "IsAssembly")(label):
            comps = Sequence_TDF_Label()
            _s(XCAFDoc_ShapeTool, "GetComponents")(label, comps, False)
            for i in range(1, comps.Length() + 1):
                c = comps.Value(i)
                loc = _s(XCAFDoc_ShapeTool, "GetLocation")(c)
                ref = TDF_Label()
                _s(XCAFDoc_ShapeTool, "GetReferredShape")(c, ref)
                cn = _name(c)
                walk(ref, trsf.Multiplied(loc.Transformation()), names + [cn if cn and not cn.startswith("=>") else
                                                                         _name(ref)])
        else:
            shape = _s(XCAFDoc_ShapeTool, "GetShape")(label)
            if trsf.IsNegative():
                # a mirrored instance: a placement would leave the solid inside out (negative volume); a copy
                # through the transformation turns its faces the right way
                from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform  # noqa: PLC0415
                placed = BRepBuilderAPI_Transform(shape, trsf, True).Shape()
            else:
                placed = shape.Moved(TopLoc_Location(trsf))
            leaves.append((placed, names if names else [nm], trsf))

    for i in range(1, free.Length() + 1):
        walk(free.Value(i), gp_Trsf(), [])
    if not leaves:
        raise InputError("{} holds no shapes".format(p.name))
    comp = TopoDS_Compound()
    bb = BRep_Builder()
    bb.MakeCompound(comp)
    for s, _, _ in leaves:
        bb.Add(comp, s)
    info = self._add(comp, str(p))
    d = self.docs[info.doc]
    d.instances = []
    for s, names, t in leaves:
        fs = {d.find("faces", f) for f in _map(s, TopAbs_FACE)}
        M = _matrix(t)
        det = float(np.linalg.det(np.array(M)[:3, :3]))
        d.instances.append({"name": names[-1] if names else "", "path": [n for n in names if n], "matrix": M,
                            "mirrored": det < 0, "face_set": fs})
    info.report = {"instances": len(leaves), "health": _quick_health(d)}
    return info


def write_assembly(self, path: str, parts, unit: str = "mm"):
    """A STEP assembly: parts = [{doc, name, matrix (4x4, optional)}]. Each part is one product placed once."""
    if not parts:
        raise InputError("write_assembly needs at least one part")
    xdoc = TDocStd_Document(TCollection_ExtendedString("XmlXCAF"))
    _s(XCAFApp_Application, "GetApplication")().InitDocument(xdoc)
    tool = _s(XCAFDoc_DocumentTool, "ShapeTool")(xdoc.Main())
    root = tool.NewShape()          # the assembly product; each part is a product placed by a named instance
    TDataStd_Name.Set_s(root, TCollection_ExtendedString("assembly"))
    mirrored = 0
    for k, part in enumerate(parts):
        d = self._doc(part.get("doc"))
        lab = tool.AddShape(d.shape, False)
        TDataStd_Name.Set_s(lab, TCollection_ExtendedString(str(part.get("name") or "part{}".format(k))))
        M = np.asarray(part.get("matrix", np.eye(4)), float)
        if M.shape == (4, 4):
            M = M[:3]
        if M.shape != (3, 4):
            raise InputError("part {}: matrix must be 4x4 or 3x4".format(k))
        t = gp_Trsf()
        t.SetValues(*[float(x) for x in M.reshape(-1)])
        mirrored += int(np.linalg.det(M[:, :3]) < 0)
        comp = tool.AddComponent(root, lab, TopLoc_Location(t))
        TDataStd_Name.Set_s(comp, TCollection_ExtendedString(str(part.get("name") or "part{}".format(k))))
    tool.UpdateAssemblies()
    w = STEPCAFControl_Writer()
    _unit(unit)
    try:
        if not w.Transfer(xdoc, STEPControl_AsIs):
            raise Refused("the kernel could not translate the assembly to STEP")
        if int(w.Write(str(path))) != 1:
            raise Refused("the kernel could not write {}".format(path))
    finally:
        _unit("mm")
    return Written(str(path), Path(path).stat().st_size, "step", tolerance=None)


def _unit(unit: str):
    u = UNITS.get(str(unit).lower())
    if u is None:
        raise InputError("unit is mm, inch or m (got {!r})".format(unit))
    # the unit setting exists only once the STEP translator is initialised; before that it is silently ignored
    from OCP.STEPControl import STEPControl_Controller  # noqa: PLC0415
    _s(STEPControl_Controller, "Init")()
    if not _s(Interface_Static, "SetCVal")("write.step.unit", u) or \
            _s(Interface_Static, "CVal")("write.step.unit") != u:
        raise Refused("the kernel did not accept the STEP length unit {}".format(u))


def write_step(self, doc: str, path: str, unit: str = "mm"):
    """The document as a STEP file (AP214), lengths written in mm, inch or m."""
    d = self._doc(doc)
    p = Path(path)
    if not p.parent.is_dir():
        raise InputError("folder not found: {}".format(p.parent))
    _unit(unit)
    try:
        w = STEPControl_Writer()
        if int(w.Transfer(d.shape, STEPControl_AsIs)) != 1:
            raise Refused("write_step: the kernel could not translate the shape")
        if int(w.Write(str(p))) != 1:
            raise Refused("write_step: the kernel could not write {}".format(p))
    finally:
        _unit("mm")
    return Written(str(p), p.stat().st_size, "step")


def write_iges(self, doc: str, path: str, unit: str = "mm"):
    """The document as an IGES file (B-rep mode, entity 186/514), lengths in mm, inch or m."""
    d = self._doc(doc)
    p = Path(path)
    if not p.parent.is_dir():
        raise InputError("folder not found: {}".format(p.parent))
    u = IGES_UNITS.get(str(unit).lower())
    if u is None:
        raise InputError("unit is mm, inch or m (got {!r})".format(unit))
    _s(IGESControl_Controller, "Init")()
    w = IGESControl_Writer(u, 1)
    if not w.AddShape(d.shape):
        raise Refused("write_iges: the kernel could not translate the shape")
    w.ComputeModel()
    if not w.Write(str(p)):
        raise Refused("write_iges: the kernel could not write {}".format(p))
    return Written(str(p), p.stat().st_size, "iges")


# ---------------------------------------------------------------- health and healing


def _quick_health(d: _Doc) -> Dict[str, object]:
    """The check that open() runs: validity, open edges, largest tolerance. Self-intersections: health()."""
    bs = _bodies_of(d)
    return {"valid": bool(BRepCheck_Analyzer(d.shape).IsValid()), "bodies": len(bs),
            "kinds": sorted({b["kind"] for b in bs}),
            "open_edges": sum(len(_open_edges(d, b)) for b in bs if b["kind"] in ("solid", "shell")),
            "max_tolerance": ShapeAnalysis_ShapeTolerance().Tolerance(d.shape, 1),
            "not_checked": ["self_intersections (call health)"]}


def _open_edges(d: _Doc, b) -> List[int]:
    count: Dict[int, int] = {}
    for f in _map(b["shape"], TopAbs_FACE):
        for e in _map(f, TopAbs_EDGE):
            if _s(BRep_Tool, "Degenerated")(TopoDS.Edge(e)):
                continue
            j = d.find("edges", e)
            count[j] = count.get(j, 0) + 1
    seams = set()
    for f in _map(b["shape"], TopAbs_FACE):
        for e in _map(f, TopAbs_EDGE):
            if _s(BRep_Tool, "IsClosed")(TopoDS.Edge(e), TopoDS.Face(f)):
                seams.add(d.find("edges", e))
    return sorted(j for j, n in count.items() if n == 1 and j not in seams)


def health(self, doc: str, tol_limit: Optional[float] = None, self_intersections: bool = True):
    """Health per body. tol_limit (mm): a vertex, edge or face whose tolerance passes it is an outlier; default
    the tessellation chord (DEFAULT_CHORD_MM): a looser entity is less precise than the mesh made from it."""
    d = self._doc(doc)
    lim = positive(tol_limit, "tol_limit") if tol_limit is not None else DEFAULT_CHORD_MM
    out, not_checked = [], []
    all_ok = True
    for b in _bodies_of(d):
        s = b["shape"]
        rec = {"id": b["id"], "kind": b["kind"], "faces": len(b["faces"])}
        for k in ("name", "path", "mirrored"):
            if k in b:
                rec[k] = b[k]
        rec["valid"] = bool(BRepCheck_Analyzer(s).IsValid())
        oe = _open_edges(d, b)
        rec["open_edges"] = oe
        edge_vs = set()
        for e in _map(s, TopAbs_EDGE):
            edge_vs.update(d.find("vertices", v) for v in _map(e, TopAbs_VERTEX))
        rec["free_vertices"] = sorted(set(d.find("vertices", v) for v in _map(s, TopAbs_VERTEX)) - edge_vs)
        tols, outl = [], []
        for kind, getter, top in (("vertex", "vertices", TopAbs_VERTEX), ("edge", "edges", TopAbs_EDGE),
                                  ("face", "faces", TopAbs_FACE)):
            for x in _map(s, top):
                t = _s(BRep_Tool, "Tolerance")(TopoDS.Vertex(x) if top == TopAbs_VERTEX else TopoDS.Edge(x)
                                               if top == TopAbs_EDGE else TopoDS.Face(x))
                tols.append(t)
                if t > lim:
                    outl.append({"kind": kind, "id": d.find(getter, x), "tolerance": t})
        rec["max_tolerance"] = max(tols) if tols else 0.0
        rec["tolerance_outliers"] = outl
        if self_intersections:
            try:
                # the kernel's argument check with small-edge and self-interference tests on
                rec["self_intersections"] = not bool(BRepAlgoAPI_Check(s, True, True).IsValid())
            except Exception as e:  # noqa: BLE001 - reported, never silent
                rec["self_intersections"] = None
                not_checked.append("body {}: self-intersection check raised {}".format(b["id"], type(e).__name__))
        else:
            rec["self_intersections"] = None
        probs = []
        if not rec["valid"]:
            probs.append("fails the kernel's validity check")
        if oe and b["kind"] in ("solid", "shell"):
            probs.append("{} open edges on a closed body".format(len(oe)))
        if rec["free_vertices"]:
            probs.append("{} free vertices".format(len(rec["free_vertices"])))
        if outl:
            probs.append("{} entities with tolerance above {} mm".format(len(outl), lim))
        if rec["self_intersections"]:
            probs.append("self-intersections")
        rec["problems"] = probs
        all_ok = all_ok and not probs
        out.append(rec)
    if not self_intersections:
        not_checked.append("self_intersections (switched off by the caller)")
    return Health(doc, all_ok, out, lim, not_checked)


def heal(self, doc: str, tol: Optional[float] = None, sew: bool = True):
    """A healed copy: the kernel's shape fixer (wires, edges, faces, orientation, tolerances), then sewing of open
    shells within tol (default the tessellation chord); shells that close become solids. The report lists what
    was done and what is still wrong. The input document is not changed."""
    d = self._doc(doc)
    lim = positive(tol, "tol") if tol is not None else DEFAULT_CHORD_MM
    before = health(self, doc, lim, self_intersections=False)
    sf = ShapeFix_Shape(d.shape)
    sf.SetPrecision(lim / 10)
    sf.SetMaxTolerance(lim)
    sf.Perform()
    res = sf.Shape()
    actions = []
    for k in range(1, 9):
        if sf.Status(getattr(ShapeExtend_Status, "ShapeExtend_DONE{}".format(k))):
            actions.append("shape fixer: done {}".format(k))
    failed = [k for k in range(1, 9) if sf.Status(getattr(ShapeExtend_Status, "ShapeExtend_FAIL{}".format(k)))]
    refused = ["shape fixer: fail {}".format(k) for k in failed]
    open_bodies = [b for b in before.bodies if b["kind"] in ("sheet",) or b["open_edges"]]
    if sew and open_bodies:
        sw = BRepBuilderAPI_Sewing(lim)
        sw.Add(res)
        sw.Perform()
        sewn = sw.SewedShape()
        if not sewn.IsNull():
            actions.append("sewing within {} mm: {} free edges left".format(lim, sw.NbFreeEdges()))
            res = sewn
            closed = [s for s in _map(res, TopAbs_SHELL) if _s(BRep_Tool, "IsClosed")(s)]
            if closed and not _map(res, TopAbs_SOLID):
                comp = TopoDS_Compound()
                bb = BRep_Builder()
                bb.MakeCompound(comp)
                for s in _map(res, TopAbs_SHELL):
                    if _s(BRep_Tool, "IsClosed")(s):
                        ms = BRepBuilderAPI_MakeSolid(TopoDS.Shell(s))
                        bb.Add(comp, ms.Solid())
                        actions.append("a closed shell became a solid")
                    else:
                        bb.Add(comp, s)
                res = comp
    info = self._add(res, "heal({})".format(doc))
    after = health(self, info.doc, lim, self_intersections=False)
    still = [{"id": b["id"], "kind": b["kind"], "problems": b["problems"]} for b in after.bodies if b["problems"]]
    info.report = {"before": _summary(before), "after": _summary(after), "actions": actions or ["nothing to fix"],
                   "refused": refused, "still_wrong": still, "tol": lim}
    return info


def _summary(h: Health) -> Dict[str, object]:
    return {"valid": h.valid, "bodies": len(h.bodies), "kinds": sorted({b["kind"] for b in h.bodies}),
            "open_edges": sum(len(b["open_edges"]) for b in h.bodies if b["kind"] != "sheet"),
            "free_vertices": sum(len(b["free_vertices"]) for b in h.bodies),
            "tolerance_outliers": sum(len(b["tolerance_outliers"]) for b in h.bodies),
            "max_tolerance": max((b["max_tolerance"] for b in h.bodies), default=0.0)}


# ---------------------------------------------------------------- split and booleans


def _plane_face(d: _Doc, n: np.ndarray, offset: float):
    o = n * offset
    c = (np.array(d.lo) + np.array(d.hi)) / 2
    R = float(np.linalg.norm(c - o)) + d.diag + 1.0
    return BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(*o), gp_Dir(*n)), -R, R, -R, R).Face()


def split_plane(self, doc: str, normal, offset: float):
    """Both halves of the body cut by the plane n.x = offset, in one document. report: which solids lie below
    (against the normal) and above; parents: the input face each new face came from."""
    d = self._doc(doc)
    n = as_vec(normal, 3, "normal")
    ln = float(np.linalg.norm(n))
    if ln < 1e-12:
        raise InputError("split_plane: normal has zero length")
    n = n / ln
    sp = BRepAlgoAPI_Splitter()
    args, tools = List_TopoDS_Shape(), List_TopoDS_Shape()
    args.Append(d.shape)
    tools.Append(_plane_face(d, n, float(offset)))
    sp.SetArguments(args)
    sp.SetTools(tools)
    sp.Build()
    if not sp.IsDone():
        raise Refused("split_plane: the kernel's splitter failed")
    res = sp.Shape()
    rep = _check(res, "split_plane")
    info = self._add(res, "split_plane({})".format(doc))
    out = self.docs[info.doc]
    below, above = [], []
    for i, s in enumerate(out.solids):
        p = GProp_GProps()
        _s(BRepGProp, "VolumeProperties")(s, p)
        c = np.array(_p(p.CentreOfMass()))
        (below if float(np.dot(c, n)) < float(offset) else above).append(i)
    if not below or not above:
        rep["note"] = "the plane does not cross the body: one side is empty"
    rep.update(below=below, above=above)
    info.parents = parent_map(sp, [("a", d)], out)
    info.report = rep
    return info


_OPS = {"union": BRepAlgoAPI_Fuse, "difference": BRepAlgoAPI_Cut, "intersection": BRepAlgoAPI_Common}


def boolean(self, operation: str, doc_a: str, doc_b: str):
    """a op b for op in union, difference (a minus b), intersection. The result passes the kernel validity check
    or the call is refused."""
    op = operation
    if op not in _OPS:
        raise InputError("op is union, difference or intersection (got {!r})".format(op))
    a, b = self._doc(doc_a), self._doc(doc_b)
    mk = _OPS[op](a.shape, b.shape)
    if not mk.IsDone():
        raise Refused("{}: the kernel's boolean did not finish".format(op))
    res = mk.Shape()
    rep = _check(res, op)
    info = self._add(res, "{}({}, {})".format(op, doc_a, doc_b))
    out = self.docs[info.doc]
    rep.update(volume_a=_volume(a.shape), volume_b=_volume(b.shape), volume=_volume(res))
    info.parents = parent_map(mk, [("a", a), ("b", b)], out)
    info.report = rep
    return info


def union_all(self, docs):
    if not isinstance(docs, (list, tuple)) or len(docs) < 2:
        raise InputError("union_all takes a list of at least two documents")
    ds = [self._doc(h) for h in docs]
    mk = BRepAlgoAPI_Fuse()
    args, tools = List_TopoDS_Shape(), List_TopoDS_Shape()
    args.Append(ds[0].shape)
    for d in ds[1:]:
        tools.Append(d.shape)
    mk.SetArguments(args)
    mk.SetTools(tools)
    mk.Build()
    if not mk.IsDone():
        raise Refused("union_all: the kernel's boolean did not finish")
    res = mk.Shape()
    rep = _check(res, "union_all")
    info = self._add(res, "union_all")
    out = self.docs[info.doc]
    rep.update(volumes=[_volume(d.shape) for d in ds], volume=_volume(res))
    info.parents = parent_map(mk, [(str(i), d) for i, d in enumerate(ds)], out)
    info.report = rep
    return info


# ---------------------------------------------------------------- selectors


CONCAVITY = {ChFiDS_TypeOfConcavity.ChFiDS_Convex: "convex", ChFiDS_TypeOfConcavity.ChFiDS_Concave: "concave",
             ChFiDS_TypeOfConcavity.ChFiDS_Tangential: "tangent", ChFiDS_TypeOfConcavity.ChFiDS_FreeBound: "free",
             ChFiDS_TypeOfConcavity.ChFiDS_Mixed: "mixed", ChFiDS_TypeOfConcavity.ChFiDS_Other: "other"}


def edge_kinds(d: _Doc) -> Dict[int, str]:
    """convex, concave, tangent, free (one face), mixed, other, seam, degenerated, per edge id (the kernel's
    concavity test at the edge, angle tolerance 1e-6 rad as sine)."""
    faces_of: Dict[int, List[int]] = {}
    for fi, f in enumerate(d.faces):
        for e in _map(f, TopAbs_EDGE):
            faces_of.setdefault(d.find("edges", e), []).append(fi)
    out = {}
    for ei, e in enumerate(d.edges):
        E = TopoDS.Edge(e)
        if _s(BRep_Tool, "Degenerated")(E):
            out[ei] = "degenerated"
            continue
        fs = sorted(set(faces_of.get(ei, [])))
        if len(fs) == 1:
            out[ei] = "seam" if _s(BRep_Tool, "IsClosed")(E, d.face(fs[0])) else "free"
        elif len(fs) == 2:
            t = _s(ChFi3d, "DefineConnectType")(E, d.face(fs[0]), d.face(fs[1]), 1e-6, True)
            out[ei] = CONCAVITY.get(t, "other")
        else:
            out[ei] = "other"
    return out


def resolve_edges(d: _Doc, selector) -> List[int]:
    """Edge ids from a selector: a list of ids; "all"; "convex"; "concave"; "ids:1,2,3"; "face:F" (the edges of
    face F); "face:F:convex" (its convex edges). Unknown selectors are an InputError."""
    n = len(d.edges)
    if isinstance(selector, (list, tuple)):
        ids = [int(i) for i in selector]
    else:
        s = str(selector).strip().lower()
        kinds = edge_kinds(d)
        if s == "all":
            ids = [i for i, k in kinds.items() if k in ("convex", "concave", "tangent", "mixed", "other")]
        elif s in ("convex", "concave"):
            ids = [i for i, k in kinds.items() if k == s]
        elif s.startswith("ids:"):
            ids = [int(t) for t in s[4:].split(",") if t.strip()]
        elif s.startswith("face:"):
            parts = s.split(":")
            fi = int(parts[1])
            f = d.face(fi)
            ids = sorted({d.find("edges", e) for e in _map(f, TopAbs_EDGE)})
            if len(parts) > 2:
                if parts[2] not in ("convex", "concave"):
                    raise InputError("face selector: face:F, face:F:convex or face:F:concave")
                ids = [i for i in ids if kinds.get(i) == parts[2]]
        else:
            raise InputError("edge selector is a list of ids, all, convex, concave, ids:1,2, face:F or "
                             "face:F:convex (got {!r})".format(selector))
    bad = [i for i in ids if not 0 <= i < n]
    if bad:
        raise InputError("edge ids {} are not in 0 .. {}".format(bad, n - 1))
    return sorted(set(ids))


def resolve_faces(self, d: _Doc, selector) -> List[int]:
    """Face ids from a selector: a list of ids; "all"; "ids:1,2"; "kind:plane"; "normal:x,y,z[:deg]" (planar faces
    whose outward normal is within deg, default 1, of the direction); "side:x,y,z[:deg]" (planar faces whose normal
    is within deg of perpendicular to the direction)."""
    n = len(d.faces)
    if isinstance(selector, (list, tuple)):
        ids = [int(i) for i in selector]
    else:
        s = str(selector).strip().lower()
        if s == "all":
            ids = list(range(n))
        elif s.startswith("ids:"):
            ids = [int(t) for t in s[4:].split(",") if t.strip()]
        elif s.startswith("kind:"):
            ids = [i for i in range(n) if _face_kind(d, i) == s[5:]]
        elif s.startswith(("normal:", "side:")):
            head, _, rest = s.partition(":")
            bits = rest.split(":")
            v = as_vec([float(t) for t in bits[0].split(",")], 3, "direction")
            v = v / np.linalg.norm(v)
            deg = float(bits[1]) if len(bits) > 1 else 1.0
            ids = []
            for i in range(n):
                if _face_kind(d, i) != "plane":
                    continue
                nn = _face_normal(self, d, i)
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(nn, v))))))
                if (head == "normal" and ang <= deg) or (head == "side" and abs(ang - 90.0) <= deg):
                    ids.append(i)
        else:
            raise InputError("face selector is a list of ids, all, ids:1,2, kind:K, normal:x,y,z[:deg] or "
                             "side:x,y,z[:deg] (got {!r})".format(selector))
    bad = [i for i in ids if not 0 <= i < n]
    if bad:
        raise InputError("face ids {} are not in 0 .. {}".format(bad, n - 1))
    return sorted(set(ids))


def _face_kind(d: _Doc, i: int) -> str:
    from .occ import SURFACE_KIND  # noqa: PLC0415
    return SURFACE_KIND.get(d.adaptor(i).GetType(), "other")


def _face_normal(self, d: _Doc, i: int) -> np.ndarray:
    from OCP.BRepTools import BRepTools  # noqa: PLC0415
    u0, u1, v0, v1 = _s(BRepTools, "UVBounds")(d.face(i))
    for h in self.docs:
        if self.docs[h] is d:
            ev = self.evaluate(h, i, [[(u0 + u1) / 2, (v0 + v1) / 2]])
            return np.asarray(ev.normal[0])
    raise InputError("document not registered")


def select_edges(self, doc: str, selector):
    d = self._doc(doc)
    ids = resolve_edges(d, selector)
    kinds = edge_kinds(d)
    return EdgeSelection(ids, str(selector), {str(i): kinds[i] for i in ids})


def select_faces(self, doc: str, selector):
    d = self._doc(doc)
    ids = resolve_faces(self, d, selector)
    return EdgeSelection(ids, str(selector), {str(i): _face_kind(d, i) for i in ids})


def extract_faces(self, doc: str, faces):
    """A new sheet document holding copies of the selected faces (a face selector), sewn into one shell where
    they share edges."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy  # noqa: PLC0415
    d = self._doc(doc)
    ids = resolve_faces(self, d, faces)
    if not ids:
        raise InputError("extract_faces: the selector {!r} chose no face".format(faces))
    comp = TopoDS_Compound()
    bb = BRep_Builder()
    bb.MakeCompound(comp)
    for i in ids:
        bb.Add(comp, d.face(i))
    cp = BRepBuilderAPI_Copy(comp)
    shape = cp.Shape()
    if len(ids) > 1:
        sw = BRepBuilderAPI_Sewing(1e-7 * max(d.diag, 1.0))
        sw.Add(shape)
        sw.Perform()
        shape = sw.SewedShape()
    info = self._add(shape, "extract_faces({})".format(doc))
    info.parents = [{"face": j, "from": [["a", "face", i]], "how": "kept"} for j, i in enumerate(ids)] \
        if len(ids) == 1 else None
    info.report = {"faces": ids}
    return info


def mass(self, doc: str, solid=None):
    """Volume, area, centroid and inertia: the kernel's Gauss integration; exactness "estimated" with the error the
    kernel's adaptive (Gauss-Kronrod) integration states for the volume."""
    from .results import MassProps  # noqa: PLC0415
    d = self._doc(doc)
    if solid is None:
        shape = d.shape
    else:
        if not isinstance(solid, int) or not 0 <= solid < len(d.solids):
            raise InputError("solid id {} is not in 0 .. {}".format(solid, len(d.solids) - 1))
        shape = d.solids[solid]
    vp, sp, gk = GProp_GProps(), GProp_GProps(), GProp_GProps()
    _s(BRepGProp, "VolumeProperties")(shape, vp)
    _s(BRepGProp, "SurfaceProperties")(shape, sp)
    err = _s(BRepGProp, "VolumePropertiesGK")(shape, gk, 1e-9)
    I = vp.MatrixOfInertia()
    cm = vp.CentreOfMass() if vp.Mass() != 0 else sp.CentreOfMass()
    vol = vp.Mass()
    return MassProps(vol, sp.Mass(), _p(cm), [[I.Value(i, j) for j in range(1, 4)] for i in range(1, 4)], solid,
                     exactness=ESTIMATED, tolerance=abs(float(err)) * abs(vol))     # err is relative


def open_with_health(self, path: str, fmt: Optional[str] = None):
    """open() plus the quick health summary in report (never silent about a broken import)."""
    info = self._open_plain(path, fmt)
    info.report = {"health": _quick_health(self.docs[info.doc])}
    return info


METHODS = [bodies, open_assembly, write_assembly, write_step, write_iges, health, heal, split_plane, boolean,
           union_all, select_edges, select_faces, extract_faces, mass]
