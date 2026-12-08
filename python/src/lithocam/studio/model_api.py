# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Headless model stack and named selections for studio.api.Session (docs/MODEL_STACK.md, docs/SELECTION.md).

    s = api.Session("ur10e")
    m = s.model("box", size="400,300,200")                 # the stack lives in Station.part_model
    m.add("boolean", op="difference", operand=api.model("cylinder", radius=60, height=220, origin="200,150,-10"))
    rep = m.evaluate()                                     # sets Session.part; units mm; a report per step
    es = s.detect()                                        # edges and face groups of the part (cached)
    s.select("top", where={"kind": "convex", "top_edge": True}, op="chamfer")
    p = s.program("Program1"); p.add("chamfer", tool="V90", width=2.0, selection="top")
    r = s.simulate("Program1")                                 # selections are resolved again first; one that does
                                                           # not resolve raises ApiError (never a silent skip)
    s.repair_selection("top", candidate="CO-...")          # the caller's explicit choice of a nearest candidate
    rep = s.scan_contours(normal=(0, 0, 1), origin=(0, 0, 0), spacing=20.0, cell=1.0, coverage="support",
                          scan="scan.ply")                 # sections of a scan as chains (lithocam.scancontour)
    s.set_ruled_path("part_ruled.json")                    # binds the ruled-face file to the current part; a stack
                                                           # that changes the part clears it (restore_ruled_path)
    m = s.model("step", path="part.step")                  # exact B-rep source (lithocam.brep worker)
    m.add("brep_transform", rotate="0,0,90", to_table=True)
    m.evaluate()                                           # triangles keep their B-rep face ids (m.face_ids())
    m.ruled("part_ruled.json")                             # lithocam.ruled's JSON through the B-rep interface; bound
                                                           # to the part; a later mesh or field step clears it
    m.write_step("part_out.step")                          # only while every enabled step is B-rep
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .. import edgeselect as SEL
from .. import modelstack as MS

DETECT_METHODS = ("edges", "crease", "vsa", "roughness", "contours")
CONTOUR_KEYS = ("normal", "origin", "spacing", "offsets", "cell", "stage", "coverage", "scan", "voxel", "iterations")
RULED_REASON = ("the model stack changed the part: the ruled-face file {} was made for another geometry and was "
                "cleared (kept in Station.ruled_cleared); make the ruled faces again for the modelled part")
RULED_BREP_REASON = ("the ruled-face file {} was made from the exact B-rep, and the stack {}: the exact faces are gone "
                     "(stack rule: B-rep, then mesh, then field). It was cleared (kept in Station.ruled_cleared); "
                     "switch the step off and call ruled() again, or use lithocam.ruledmesh on the mesh")
BREP_RULED_TIMEOUT_S = 600.0       # the ruled analysis of a part with many faces took up to 43 s on the development
                                   # machine (docs/BREP_WORKER.md); ten times that before the worker is stopped


class ModelHandle:
    """The model stack of a Session: edits Station.part_model in place; `evaluate` sets the session's part."""

    def __init__(self, session):
        self.session = session

    @property
    def _m(self) -> MS.Model:
        m = MS.Model.__new__(MS.Model)
        m.data = self.session.station.part_model
        return m

    def _wrap(self, f, *a, **kw):
        api = self.session._api
        try:
            return f(*a, **kw)
        except MS.ModelError as e:
            raise api.ApiError(str(e)) from None

    def add(self, kind: str, at: Optional[int] = None, label: str = "", enabled: bool = True, **params) -> int:
        """Append (or insert at `at`) a modifier; returns its index. See modelstack.tools("modifier")."""
        return self._wrap(self._m.add, kind, at, label, enabled, **params)

    def set(self, index: int, **params):
        self._wrap(self._m.set, index, **params)

    def set_source(self, **params):
        self._wrap(self._m.set_source, **params)

    def remove(self, index: int):
        self._wrap(self._m.remove, index)

    def move(self, index: int, to: int):
        self._wrap(self._m.move, index, to)

    def enable(self, index: int, on: bool = True):
        self._wrap(self._m.enable, index, on)

    def list(self) -> List[Dict[str, object]]:
        return self._m.list()

    def to_dict(self) -> Dict[str, object]:
        return copy.deepcopy(self.session.station.part_model)

    def evaluate(self, stock_margin: float = 5.0, keep_stock: bool = False, progress=None, cancel=None
                 ) -> Dict[str, object]:
        """Evaluate the stack and make the result the session's part (mm). Returns the report: units, bbox, volume,
        closed, and per step the kernel, the triangle count and, for lossy steps, the cell and the measured
        deviation. The stock box follows the part unless keep_stock and one is set."""
        return self.session._evaluate_model(stock_margin, keep_stock, progress, cancel)

    def report(self) -> Optional[Dict[str, object]]:
        r = getattr(self.session, "model_result", None)
        return None if r is None else r.report()

    # ---- the exact B-rep (lithocam.brep; kernel "brep" in modelstack)
    def _brep_result(self, what: str):
        api = self.session._api
        self.session._ensure_model_part()
        res = getattr(self.session, "model_result", None)
        if res is None or res.brep is None:
            raise api.ApiError("{} needs an exact B-rep: a 'step' source and only B-rep modifiers enabled (a mesh or "
                               "field step drops the exact faces)".format(what))
        return res

    def face_ids(self):
        """The B-rep face id of each triangle of the evaluated part (numpy int32), or None after a mesh or field
        step."""
        self.session._ensure_model_part()
        res = getattr(self.session, "model_result", None)
        return None if res is None else res.face_id

    def ruled(self, path=None, **rules) -> Dict[str, object]:
        """lithocam.ruled's ruled-face JSON of the exact B-rep, made in the B-rep worker (no command line), written
        to `path` (default: <station folder>/<STEP name>_ruled.json) and bound to the part (set_ruled_path). rules:
        the fields of lithocam.ruled.Rules (wire_diameter, tool_radius, ...)."""
        from ..brep import ruled as BR
        from ..brep import stack as BS
        api = self.session._api
        res = self._brep_result("ruled faces")
        if path is None:
            src = Path(str(self.session.station.part_model["source"]["params"].get("path", "part")))
            if not _base_dir(self.session):
                raise api.ApiError("ruled(): give a path for the JSON (the session has no station file)")
            path = Path(_base_dir(self.session)) / (src.stem + "_ruled.json")
        try:
            rep = BS.ruled_report(res.brep, rules, timeout=BREP_RULED_TIMEOUT_S)
        except BS.BRepError as e:
            raise api.ApiError(str(e)) from None
        p = Path(str(path))
        if not p.is_absolute() and _base_dir(self.session):
            p = Path(_base_dir(self.session)) / p
        BR.write_json(rep, str(p))
        bound = self.session.set_ruled_path(str(p))
        self.session._brep_ruled = {"path": bound["ruled_path"], "key": MS.model_key(self.session.station.part_model),
                                    "rules": dict(rules)}
        return dict(bound, counts=BR.counts(rep), source="lithocam.brep (B-rep worker)")

    def write_record(self, path) -> Dict[str, object]:
        """The evaluated exact B-rep as the plain-data body record (lithocam.brep.record, JSON)."""
        from ..brep import stack as BS
        api = self.session._api
        res = self._brep_result("the body record")
        p = Path(str(path))
        if not p.is_absolute() and _base_dir(self.session):
            p = Path(_base_dir(self.session)) / p
        try:
            return BS.write_record(res.brep, str(p))
        except BS.BRepError as e:
            raise api.ApiError(str(e)) from None

    def brep_doc(self) -> Dict[str, object]:
        """The B-rep interface and the document handle of the evaluated exact body, for any lithocam.brep call
        (intersect, geodesic_offset, section, health, ...), and the parent map of the last B-rep step."""
        from ..brep import stack as BS
        res = self._brep_result("brep_doc")
        return {"brep": BS.shared(), "doc": BS.doc_of(res.brep), "parents": res.brep.get("parents")}

    def write_step(self, path) -> Dict[str, object]:
        """The evaluated exact B-rep as a STEP file. Refused when a mesh or field step is enabled."""
        from ..brep import stack as BS
        api = self.session._api
        res = self._brep_result("STEP out")
        p = Path(str(path))
        if not p.is_absolute() and _base_dir(self.session):
            p = Path(_base_dir(self.session)) / p
        try:
            return BS.write_step(res.brep, str(p))
        except BS.BRepError as e:
            raise api.ApiError(str(e)) from None


def model(kind: str, **params) -> Dict[str, object]:
    """A model dict (source only) to use as the second body of a boolean or a smooth union."""
    return _api_error(lambda: MS.Model.primitive(kind, **params).to_dict())


def model_tools(role: Optional[str] = None) -> List[Dict[str, object]]:
    """The model tools: sources and modifiers with their kernel, parameters and what happens to face identity."""
    return MS.tools(role)


def _api_error(f):
    from . import api
    try:
        return f()
    except MS.ModelError as e:
        raise api.ApiError(str(e)) from None


# ---------------------------------------------------------------- Session methods (registered below)
def _base_dir(self) -> str:
    return str(Path(self.path).resolve().parent) if getattr(self, "path", "") else ""


def session_model(self, source: Optional[str] = None, **params) -> ModelHandle:
    """The part as a model stack. With `source` (box, cylinder, cone, sphere, wedge, extrude, revolve, file,
    scan_mesh, scan_cloud) a new stack replaces the old one; without, the existing stack is returned. Call
    .evaluate() to make its result the part."""
    api = self._api
    if source is not None:
        self.station.part_model = _api_error(lambda: MS.Model.primitive(source, **params).to_dict())
        self.model_result = None
    elif self.station.part_model is None:
        raise api.ApiError("the station has no model stack: start one with model(SOURCE, ...). Sources: {}".format(
            ", ".join(t["id"] for t in MS.tools("source"))))
    return ModelHandle(self)


def clear_model(self):
    """Drop the model stack (the part stays as it is until another is loaded)."""
    self.station.part_model = None
    self.model_result = None


def _evaluate_model(self, stock_margin=5.0, keep_stock=False, progress=None, cancel=None) -> Dict[str, object]:
    from . import cam
    api = self._api
    if self.station.part_model is None:
        raise api.ApiError("the station has no model stack (model(SOURCE, ...))")
    ev = getattr(self, "_model_eval", None)
    if ev is None or ev.base_dir != _base_dir(self):
        ev = self._model_eval = MS.Evaluator(_base_dir(self), getattr(self, "tolerance_profile", None))
    ev.profile = getattr(self, "tolerance_profile", None)
    try:
        res = ev.evaluate(self.station.part_model, progress, cancel)
    except MS.ModelError as e:
        raise api.ApiError("model: {}".format(e)) from None
    recomputed = refresh_brep_ruled(self, res)
    cleared = check_ruled(self.station, ev, res) or check_brep_ruled(self, res)
    if cleared is not None:
        res.warnings.append("ERROR for the wire and disc ruled steps: " + cleared["reason"])
    tris = res.tris
    self.part = (tris, cam.trimesh(tris))
    self.model_result = res
    self._model_key = MS.model_key(self.station.part_model)
    if not (keep_stock and self.station.stock):
        self.station.stock = {k: float(v) for k, v in cam.stock_box(tris, stock_margin).items()}
    rep = res.report()
    rep["ruled_path_cleared"] = copy.deepcopy(cleared)
    rep["ruled_recomputed"] = recomputed
    return rep


# ---------------------------------------------------------------- the ruled-face file and the modelled part
def check_ruled(station, evaluator, res) -> Optional[Dict[str, object]]:
    """After an evaluation: does Station.ruled_path still belong to the part? Decided by the hash of the
    evaluated triangles (modelstack.geometry_hash), compared with the geometry the file was made for:
    Station.ruled_for when a caller bound the file to a part (Session.set_ruled_path), else the stack's source
    alone (a file that came with the station belongs to the part before any modifier). Equal: nothing changes.
    Different: ruled_path is emptied, the old value goes to Station.ruled_cleared (path, ruled_for, part_hash,
    reference_hash, basis, reason) and that dict is returned; the wire and disc ruled steps are then errors."""
    if not station.ruled_path or station.part_model is None:
        return None
    h = MS.geometry_hash(res.V, res.F)
    if station.ruled_for:
        ref, basis = str(station.ruled_for), "the part the file was bound to (Station.ruled_for)"
    else:
        Vs, Fs = evaluator.source_mesh(station.part_model)
        ref, basis = MS.geometry_hash(Vs, Fs), "the stack's source without modifiers (no binding was recorded)"
    if h == ref:
        return None
    station.ruled_cleared = {"path": station.ruled_path, "ruled_for": station.ruled_for, "part_hash": h,
                             "reference_hash": ref, "basis": basis,
                             "reason": RULED_REASON.format(Path(station.ruled_path).name)}
    station.ruled_path = ""
    station.ruled_for = None
    return station.ruled_cleared


def refresh_brep_ruled(self, res) -> Optional[Dict[str, object]]:
    """A ruled-face file that ModelHandle.ruled made is recomputed, with the same rules and to the same path, when
    the stack changed its B-rep steps and is still pure B-rep (never stale). Returns what was done, or None. A
    failure of the recompute leaves the file to check_brep_ruled, which clears it."""
    rec = getattr(self, "_brep_ruled", None)
    st = self.station
    if not rec or res.brep is None or not st.ruled_path or str(st.ruled_path) != str(rec["path"]) or \
            st.part_model is None:
        return None
    key = MS.model_key(st.part_model)
    if key == rec["key"]:
        return None
    from ..brep import ruled as BR
    from ..brep import stack as BS
    try:
        rep = BS.ruled_report(res.brep, rec.get("rules") or {}, timeout=BREP_RULED_TIMEOUT_S)
    except BS.BRepError as e:
        return {"path": rec["path"], "recomputed": False, "reason": str(e)}
    BR.write_json(rep, str(rec["path"]))
    st.ruled_for = MS.geometry_hash(res.V, res.F)
    st.ruled_cleared = None
    rec["key"] = key
    return {"path": rec["path"], "recomputed": True, "faces": len(rep["faces"]), "counts": BR.counts(rep)}


def check_brep_ruled(self, res) -> Optional[Dict[str, object]]:
    """The stack rule for a ruled-face file made from the B-rep (ModelHandle.ruled): once the evaluated stack is no
    longer pure B-rep (a mesh or field step is enabled), or its B-rep steps changed, the file is cleared even when
    the triangles happen to hash the same. Files bound by set_ruled_path alone follow check_ruled only."""
    rec = getattr(self, "_brep_ruled", None)
    st = self.station
    if not rec or not st.ruled_path or str(st.ruled_path) != str(rec["path"]) or st.part_model is None:
        return None
    key = MS.model_key(st.part_model)
    if res.brep is not None and key == rec["key"]:
        return None
    why = "now has a mesh or field step" if res.brep is None else "changed its B-rep steps"
    st.ruled_cleared = {"path": st.ruled_path, "ruled_for": st.ruled_for, "part_hash": MS.geometry_hash(res.V, res.F),
                        "reference_hash": st.ruled_for, "basis": "made from the exact B-rep (ModelHandle.ruled)",
                        "reason": RULED_BREP_REASON.format(Path(st.ruled_path).name, why)}
    st.ruled_path = ""
    st.ruled_for = None
    self._brep_ruled = None
    return st.ruled_cleared


def _part_hash(self) -> str:
    res = getattr(self, "model_result", None)
    if res is not None and self.station.part_model is not None and \
            getattr(self, "_model_key", None) == MS.model_key(self.station.part_model):
        return MS.geometry_hash(res.V, res.F)
    V, F = _part_VF(self)
    return MS.geometry_hash(V, F)


def set_ruled_path(self, path) -> Dict[str, object]:
    """Give the station a ruled-face JSON (lithocam.ruled, lithocam.ruledmesh) and bind it to the current part: the
    part's geometry hash goes to Station.ruled_for. While the model stack gives that geometry the file is kept;
    when it gives another the file is cleared (Station.ruled_cleared) and the ruled steps are errors."""
    api = self._api
    from ..wirepath import load_ruled_json
    p = Path(str(path))
    if not p.is_absolute() and _base_dir(self):
        p = Path(_base_dir(self)) / p
    try:
        rep = load_ruled_json(str(p))
    except (OSError, ValueError, KeyError) as e:
        raise api.ApiError("ruled-face JSON {}: {}".format(p, e)) from None
    self._ensure_model_part()
    self.station.ruled_path = str(p)
    self.station.ruled_for = _part_hash(self) if self.part is not None else None
    self.station.ruled_cleared = None
    return {"ruled_path": self.station.ruled_path, "ruled_for": self.station.ruled_for, "faces": len(rep.faces)}


def restore_ruled_path(self) -> Dict[str, object]:
    """Put back a ruled-face file that a model evaluation cleared. Allowed only when the evaluated part's geometry
    hash equals the hash the file belongs to (a modifier was switched off again). Otherwise ApiError: the faces
    must be made again for the modelled part and given with set_ruled_path. There is no override."""
    api = self._api
    c = self.station.ruled_cleared
    if not c:
        raise api.ApiError("no ruled-face file was cleared on this station")
    self._ensure_model_part()
    if self.part is None:
        raise api.ApiError("no part: the cleared ruled-face file {} cannot be checked against one".format(c["path"]))
    h = _part_hash(self)
    if h == c["reference_hash"]:
        self.station.ruled_path, self.station.ruled_for = str(c["path"]), c.get("ruled_for")
        how = "the part is again the geometry the file was made for"
    else:
        raise api.ApiError("ruled faces must be recomputed for the modelled part: it still differs from the "
                           "geometry {} was made for (part hash {}, file's {}). Make the faces again and "
                           "set_ruled_path(NEW), or switch the modifiers off".format(
                               Path(str(c["path"])).name, h[:12], str(c["reference_hash"])[:12]))
    self.station.ruled_cleared = None
    return {"ruled_path": self.station.ruled_path, "ruled_for": self.station.ruled_for, "restored": how}


def _ensure_model_part(self):
    """Before a simulation: a station with a model stack plans on the stack's current result."""
    if self.station.part_model is None:
        return
    if getattr(self, "_model_key", None) != MS.model_key(self.station.part_model) or self.part is None:
        self._evaluate_model(keep_stock=bool(self.station.stock))


# ---------------------------------------------------------------- detection and selections
def _part_VF(self):
    api = self._api
    if self.part is None:
        raise api.ApiError("no part: load_part(PATH) or model(...).evaluate() first")
    tris = self.part[0]
    cache = getattr(self, "_part_weld", None)
    if cache is None or cache[0] is not tris:
        V, F = MS.weld(tris)
        self._part_weld = cache = (tris, V, F)
        self._es_cache = {}
    return cache[1], cache[2]


def _detect_params(method: str, params: Dict[str, object]) -> Dict[str, object]:
    return dict(params) if method == "edges" else dict(params, segment=method)


# ---------------------------------------------------------------- scan contours (lithocam.scancontour)
def contour_params(params: Dict[str, object], profile=None) -> Dict[str, object]:
    """The checked, stored form of a scan-contour request: scan ("part", "source" or a file), normal, origin,
    spacing, offsets, cell (mm; a `stage` becomes its T here, so a stored selection keeps its cell), coverage,
    voxel, iterations. Unknown keys and a missing plane raise ValueError. cell and coverage stay None when not
    given: the cloud route then refuses (no default), the mesh route does not use them."""
    from .. import scancontour as SC
    unknown = [k for k in params if k not in CONTOUR_KEYS + ("cell_from",)]
    if unknown:
        raise ValueError("contours take {} (got {})".format(", ".join(CONTOUR_KEYS), ", ".join(unknown)))
    if params.get("normal") is None:
        raise ValueError("contours need the plane normal (normal=(x, y, z))")
    if params.get("origin") is None:
        raise ValueError("contours need a point on the plane (origin=(x, y, z) mm)")
    o, n, _, _ = SC.plane_frame(_vec3(params["normal"], "normal"), _vec3(params["origin"], "origin"))
    cell, why = params.get("cell"), params.get("cell_from")
    if cell in (None, "", 0, 0.0) and params.get("stage"):
        cell, why = MS.resolve_cell({"stage": params["stage"]}, profile, "contours")
    elif cell not in (None, "", 0, 0.0):
        cell, why = float(cell), why or "cell given by the caller"
    else:
        cell, why = None, None
    cov = params.get("coverage")
    if isinstance(cov, str):
        cov = cov.strip().lower()
        if cov != "support":
            cov = float(cov) if cov else None
    elif cov is not None:
        cov = float(cov)
    sp = params.get("spacing")
    offs = params.get("offsets")
    return {"scan": str(params.get("scan") or "part"), "normal": [float(t) for t in n], "origin": [float(t) for t in o],
            "spacing": float(sp) if sp not in (None, "", 0, 0.0) else None,
            "offsets": None if offs is None else [float(t) for t in offs],
            "cell": cell, "cell_from": why, "coverage": cov, "voxel": float(params.get("voxel") or 0.0),
            "iterations": int(params.get("iterations") or 3)}


def _vec3(v, what: str):
    if isinstance(v, str):
        v = [t for t in v.replace(";", ",").split(",") if t.strip()]
    try:
        a = [float(t) for t in v]
    except (TypeError, ValueError):
        a = []
    if len(a) != 3:
        raise ValueError("contours: {} is three numbers x, y, z (got {!r})".format(what, v))
    return a


def _scan_file(self, c: Dict[str, object]):
    """(path, clean) of the scan a contour request names: its own file, or the model stack's scan source."""
    base = _base_dir(self)
    if c["scan"] == "source":
        m = self.station.part_model
        src = (m or {}).get("source") or {}
        if src.get("kind") not in ("scan_cloud", "scan_mesh"):
            raise ValueError("scan='source' needs a model stack whose source is a scan (scan_cloud or scan_mesh)")
        res, ev = getattr(self, "model_result", None), getattr(self, "_model_eval", None)
        if res is None or ev is None:
            raise ValueError("scan='source': evaluate the model stack first")
        Vs, Fs = ev.source_mesh(m)
        if MS.geometry_hash(res.V, res.F) != MS.geometry_hash(Vs, Fs):
            raise ValueError("scan='source': the stack's modifiers change the part, so the scan file is not the "
                             "part any more; use scan='part' (the modelled mesh) or switch the modifiers off")
        path, clean = str(src["params"].get("path") or ""), bool(src["params"].get("clean", False))
    else:
        path, clean = c["scan"], False
    p = Path(path)
    if not p.is_absolute() and base:
        p = Path(base) / p
    return p, clean


def contour_es(self, params: Dict[str, object], VF=None):
    """The EdgeSet of scan sections for a stored contour parameter set (`contour_params`). scan "part": the
    current part mesh (VF when given), sliced exactly. A file or the stack's source: a mesh is sliced, a cloud goes
    through its signed distance (lithocam.pointsdf.PointSdf; the field is kept for the next request)."""
    from .. import scancontour as SC
    c = dict(params)
    kw = dict(spacing=c.get("spacing"), offsets=c.get("offsets"))
    if c["scan"] == "part":
        V, F = VF if VF is not None else _part_VF(self)
        es = SC.contours_mesh(V, F, c["normal"], c["origin"], **kw)
    else:
        p, clean = _scan_file(self, c)
        if not p.is_file():
            raise ValueError("scan file not found: {}".format(p))
        from .statue_ops import file_sha256
        key = (str(p.resolve()), file_sha256(str(p)), float(c.get("voxel") or 0.0), clean)   # the bytes, not the time
        cache = self.__dict__.setdefault("_contour_scans", {})
        if key not in cache:
            sc = SC.load_scan(p, float(c.get("voxel") or 0.0))
            if sc["route"] == "cloud":
                from .. import pointsdf
                P, N = sc["points"], sc["normals"]
                if clean:
                    from .. import scanblank
                    keep_n = len(P)
                    P2, _info = scanblank.clean(P)
                    if len(P2) != keep_n:
                        N = None                       # the cleaned set lost points: normals are estimated again
                    P = P2
                sc = {"route": "cloud", "field": pointsdf.PointSdf(P, N), "file": str(p)}
            cache.clear()                              # one scan is kept
            cache[key] = sc
        sc = cache[key]
        if sc["route"] == "mesh":
            es = SC.contours_mesh(sc["V"], sc["F"], c["normal"], c["origin"], **kw)
        else:
            es = SC.contours_cloud(sc["field"], c["normal"], c["origin"], cell=c.get("cell"),
                                   coverage=c.get("coverage"), iterations=int(c.get("iterations") or 3), **kw)
        es.stats["file"] = str(p)
    es.stats["cell_from"] = c.get("cell_from")
    es.stats["scan"] = c["scan"]
    es.params = {"contour": json.loads(json.dumps(c))}       # what a saved selection stores and detects again
    return es


def scan_contours(self, **params) -> Dict[str, object]:
    """Sections of a scan on a plane or a family of parallel planes, as a report (lithocam.scancontour.report): the
    cell, the coverage radius, per plane the traced and the masked length, per contour its id, closed flag, length,
    deviation from the zero set, masked length and open-end gaps. Parameters as detect("contours", ...): normal,
    origin, spacing or offsets, cell or stage (no default), coverage (mm or "support"; no default), scan ("part",
    "source" or a file), voxel. The chains are detect("contours", same parameters).chains."""
    from .. import scancontour as SC
    es = detect(self, "contours", **params)
    rep = SC.report(es)
    rep["params"] = copy.deepcopy(es.params["contour"])
    return rep


def _es_for(self, params: Dict[str, object]):
    """The EdgeSet of the current part for stored detection parameters (edgedetect, or meshsegment when the
    parameters name a `segment` method). Cached per part and parameter set."""
    from .. import edgedetect as ED
    key = json.dumps(params, sort_keys=True, default=str)
    if "contour" in params and params["contour"].get("scan") != "part":
        # sections of a scan file do not need the part: kept per request, file state and stack
        c = params["contour"]
        p, _ = _scan_file(self, c)
        from .statue_ops import file_sha256
        stamp = (key, file_sha256(str(p)) if p.is_file() else None,
                 MS.model_key(self.station.part_model) if c["scan"] == "source" else "")
        kept = self.__dict__.setdefault("_contour_es", {})
        if stamp not in kept:
            es = contour_es(self, c)
            kept.clear()
            kept[stamp] = es
        return kept[stamp]
    V, F = _part_VF(self)
    cache = self._es_cache
    if key not in cache:
        p = dict(params)
        if "contour" in p:
            cache[key] = contour_es(self, p["contour"], (V, F))
        elif "segment" in p:
            from .. import meshsegment
            method = p.pop("segment")
            cache[key] = meshsegment.segment(V, F, method=method, **p).es
        else:
            if "axis" in p:
                p["axis"] = tuple(p["axis"])
            cache[key] = ED.detect(V, F, **p)
        es = cache[key]                # also under its full parameter set, as a saved selection records it
        cache.setdefault(json.dumps(json.loads(json.dumps(es.params)), sort_keys=True, default=str), es)
    return cache[key]


def detect(self, method: str = "edges", **params):
    """Edges and face groups of the part: an edgedetect.EdgeSet (chains, groups, V, F, face_group).
    method "edges": lithocam.edgedetect (creases, boundaries; face groups between them). "crease", "vsa",
    "roughness": lithocam.meshsegment groups (planar proxies; sawn against rough faces of a block). `params` go to
    the detector (e.g. smooth_lines=False, denoise=5, k=6). The result is cached for the part.
    method "contours": sections of a scan (lithocam.scancontour), chains of kind "section": normal, origin,
    spacing (a family of planes) or offsets, cell or stage and coverage for a point cloud (no defaults), scan
    ("part": the part mesh, "source": the model stack's scan file, or a file). See `scan_contours`."""
    api = self._api
    if method not in DETECT_METHODS:
        raise api.ApiError("detect method must be one of {} (got '{}')".format(", ".join(DETECT_METHODS), method))
    if method == "edges":
        params.setdefault("smooth_lines", False)
    try:
        if method == "contours":
            dp = {"contour": contour_params(params, getattr(self, "tolerance_profile", None))}
        else:
            dp = _detect_params(method, params)
        es = _es_for(self, dp)
    except MS.ModelError as e:
        raise api.ApiError("detect ({}): {}".format(method, e)) from None
    except (ValueError, TypeError) as e:
        raise api.ApiError("detect ({}): {}".format(method, e)) from None
    return es


def _match(item, where: Dict[str, object]) -> bool:
    for k, v in where.items():
        if k == "kind":
            ok = item.kind in ([v] if isinstance(v, str) else list(v))
        elif k == "min_length":
            ok = getattr(item, "length", 0.0) >= float(v)
        elif k == "min_area":
            ok = getattr(item, "area", 0.0) >= float(v)
        elif k == "closed":
            ok = bool(getattr(item, "closed", False)) == bool(v)
        elif k == "planar":
            ok = bool(getattr(item, "planar", False)) == bool(v)
        elif k == "primitive":
            ok = getattr(item, "primitive", "") == v
        elif k == "normal":            # face groups whose normal is within 5 deg of this direction
            n = np.asarray(v, float)
            ok = hasattr(item, "normal") and float(np.dot(item.normal, n / np.linalg.norm(n))) >= 0.9962
        else:
            ok = item.extra.get(k) == v if hasattr(item, "extra") else getattr(item, k, None) == v
        if not ok:
            return False
    return True


def select(self, name: str, ids: Optional[Sequence[str]] = None, kind: Optional[str] = None, op: str = "",
           where: Optional[Dict[str, object]] = None, grow: str = "", method: str = "edges", **detect_params
           ) -> Dict[str, object]:
    """Store a named selection in the station. `ids`: chain or face-group ids of detect(method, ...); or `where`:
    a filter, e.g. {"kind": "convex", "top_edge": True} for chains, {"planar": True, "normal": [0, 0, 1]} or
    {"kind": "rough"} for face groups (kind="face_group"). grow "tangent" or "loop" extends every picked chain.
    kind: edge_chain, closed_loop or face_group (default from the ids). With `op` every item must be one the
    operation takes. The record keeps the detection parameters and a fingerprint of the part."""
    api = self._api
    if not name or not str(name).replace("_", "").replace("-", "").isalnum():
        raise api.ApiError("selection names use letters, digits, _ and - (got '{}')".format(name))
    if grow not in ("", "tangent", "loop"):
        raise api.ApiError("grow is '', 'tangent' or 'loop' (got '{}')".format(grow))
    es = detect(self, method, **detect_params)
    try:
        if ids is None:
            if not where:
                raise api.ApiError("select needs ids or a where filter")
            pool = es.groups if kind == "face_group" else es.chains
            ids = [x.id for x in pool if _match(x, where)]
            if op:
                k = kind or "edge_chain"
                ids = [i for i in ids if SEL.accepts(op, k, es.group(i) if k == "face_group" else es.get(i))[0]]
            if not ids:
                raise api.ApiError("selection '{}': nothing on the part matches {} ({} {} detected)".format(
                    name, where, len(pool), "face groups" if kind == "face_group" else "chains"))
        ids = [ids] if isinstance(ids, str) else list(ids)
        if grow:
            out: List[str] = []
            for i in ids:
                for j in (SEL.grow_tangent(es, i) if grow == "tangent" else SEL.grow_loop(es, i)):
                    if j not in out:
                        out.append(j)
            ids = out
            if grow == "loop" and kind is None:
                kind = "closed_loop"
        sel = SEL.make_selection(es, ids, kind, op)
    except (ValueError, KeyError, StopIteration) as e:
        raise api.ApiError("selection '{}': {}".format(name, e)) from None
    if self.station.selections is None:
        self.station.selections = {}
    self.station.selections[str(name)] = json.loads(sel.to_json())
    return {"name": str(name), "kind": sel.kind, "ids": list(sel.ids), "op": sel.op, "count": len(sel.ids)}


def selections(self) -> Dict[str, Dict[str, object]]:
    """The saved selections by name: kind, ids, op."""
    return {k: {"kind": v["kind"], "ids": list(v["ids"]), "op": v.get("op", "")}
            for k, v in (self.station.selections or {}).items()}


def remove_selection(self, name: str):
    api = self._api
    users = [(p.name, i + 1) for p in self.station.programs for i, s in enumerate(p.steps)
             if s.params.get("selection") == name]
    if users:
        raise api.ApiError("selection '{}' is used by {}; change those steps first".format(
            name, ", ".join("{} step {}".format(*u) for u in users)))
    if name not in (self.station.selections or {}):
        raise api.ApiError("no selection '{}'. Selections: {}".format(name, ", ".join(self.station.selections or {})
                                                                      or "(none)"))
    del self.station.selections[name]
    if not self.station.selections:
        self.station.selections = None


def _selection(self, name: str) -> SEL.Selection:
    api = self._api
    rec = (self.station.selections or {}).get(name)
    if rec is None:
        raise api.ApiError("no selection '{}'. Selections: {}".format(
            name, ", ".join(self.station.selections or {}) or "(none; use select)"))
    try:
        return SEL.Selection.from_json(json.dumps(rec))
    except (ValueError, TypeError) as e:
        raise api.ApiError("selection '{}' is not a valid record: {}".format(name, e)) from None


def resolve_selection(self, name: str) -> Dict[str, object]:
    """Resolve a saved selection on the current part again: ok, ids, missing, part_changed, message, candidates
    (the nearest item for each lost id; never applied)."""
    api = self._api
    sel = _selection(self, name)
    try:
        res = SEL.resolve(sel, _es_for(self, dict(sel.params)))
    except (ValueError, TypeError) as e:
        raise api.ApiError("selection '{}': detection failed on this part: {}".format(name, e)) from None
    return {"name": name, "ok": res.ok, "ids": res.ids, "missing": res.missing, "part_changed": res.part_changed,
            "params_changed": res.params_changed, "message": res.message,
            "candidates": {k: list(v) for k, v in res.candidates.items()},
            "nearest": {k: [list(t) for t in v] for k, v in res.nearest.items()},
            "ambiguous": list(res.ambiguous)}


def repair_selection(self, name: str, candidate=None) -> Dict[str, object]:
    """Repair a saved selection that no longer resolves with the candidate the caller chose. Nothing is ever
    repaired without this call, and this call applies nothing without `candidate`: the id of a detected item (when
    one id is lost) or {lost id: new id} for every lost id. resolve_selection(name)["nearest"] lists the nearest
    items per lost id; when two are equally near ("ambiguous") the choice is still the caller's. The record keeps
    every repair (`repairs`: old ids, new ids, per replaced id the mismatch and the distance moved in mm). Returns
    that entry. ApiError when the selection resolves, when no or an incomplete choice is given, or when the chosen
    items do not fit the selection (kind, closed loops, its operation)."""
    api = self._api
    sel = _selection(self, name)
    try:
        es = _es_for(self, dict(sel.params))
    except (ValueError, TypeError) as e:
        raise api.ApiError("selection '{}': detection failed on this part: {}".format(name, e)) from None
    res = SEL.resolve(sel, es)
    if res.ok:
        raise api.ApiError("selection '{}' resolves on the current part: there is nothing to repair".format(name))
    listing = "; ".join("{} -> {}".format(m, ", ".join("{} (mismatch {:.3g}, moved {:.3g} mm)".format(*t)
                                                       for t in res.nearest.get(m, [])) or "no candidate")
                        for m in res.missing)
    if candidate is None:
        raise api.ApiError("selection '{}': nothing was applied. Choose a candidate yourself: repair_selection('{}', "
                           "candidate=ID{}). Nearest per lost id: {}{}".format(
                               name, name, "" if len(res.missing) == 1 else " or {LOST: ID, ...}", listing,
                               ". Equally near, a choice is needed: " + ", ".join(res.ambiguous)
                               if res.ambiguous else ""))
    if isinstance(candidate, str):
        if len(res.missing) != 1:
            raise api.ApiError("selection '{}': {} ids are lost ({}); give candidate={{LOST: ID, ...}} for each. "
                               "Nearest: {}".format(name, len(res.missing), ", ".join(res.missing), listing))
        choice = {res.missing[0]: candidate}
    elif isinstance(candidate, dict):
        choice = candidate
    else:
        raise api.ApiError("candidate is an id or {{lost id: new id}} (got {!r})".format(candidate))
    try:
        new, entry = SEL.repair(sel, es, choice)
    except (ValueError, KeyError) as e:
        raise api.ApiError("selection '{}': not repaired: {}".format(name, e)) from None
    self.station.selections[name] = json.loads(new.to_json())
    return dict(entry, name=name)


def fill_step(self, step, index: int = 0) -> Optional[Dict[str, object]]:
    """Refill a step from its named selection. Returns {param: value} written, None when the step names none.
    ApiError when the name is unknown, the selection no longer resolves or the operation does not take it."""
    api = self._api
    name = str(step.params.get("selection") or "").strip()
    if not name:
        return None
    where = "step {} ({})".format(index + 1, step.kind)
    if step.kind not in SEL.OP_TABLE or not SEL.OP_TABLE[step.kind].accepts:
        raise api.ApiError("{}: this operation takes no selection (got selection '{}')".format(where, name))
    sel = _selection(self, name)
    try:
        es = _es_for(self, dict(sel.params))
    except (ValueError, TypeError) as e:
        raise api.ApiError("{}: selection '{}': detection failed on this part: {}".format(where, name, e)) from None
    res = SEL.resolve(sel, es)
    if not res.ok:
        raise api.ApiError("{}: selection '{}' does not resolve on the current part: {}. Pick it again (select), "
                           "or accept a candidate yourself (repair_selection('{}', candidate=ID)); nothing was cut "
                           "from a guess".format(where, name, res.message, name))
    try:
        acc = SEL.OP_TABLE[step.kind].accepts
        if sel.kind == "edge_chain" and "edge_chain" not in acc and "closed_loop" in acc:
            # chains saved as edges may serve an operation that wants a loop when they join into closed loops
            # (edgeselect.fill checks that; else it raises)
            out = SEL.fill(step.kind, list(sel.ids), es, kind="closed_loop")
        else:
            out = SEL.fill(step.kind, sel, es)
    except ValueError as e:
        raise api.ApiError("{}: selection '{}' does not fit this operation: {}".format(where, name, e)) from None
    if not out["params"]:
        raise api.ApiError("{}: selection '{}' gives feature lines, which this step cannot take from a station yet "
                           "(use a face group for the region, or give the lines in a script)".format(where, name))
    step.params.update(out["params"])
    return dict(out["params"])


def apply_selections(self, program_name: Optional[str] = None) -> List[Dict[str, object]]:
    """Resolve every named selection the program's steps use and refill their parameters (all programs when no name
    is given). Returns what was written. Any failure raises ApiError; nothing is skipped."""
    out = []
    progs = [self._prog(program_name)] if program_name else list(self.station.programs)
    for p in progs:
        for i, st in enumerate(p.steps):
            w = fill_step(self, st, i)
            if w is not None:
                out.append({"program": p.name, "step": i, "kind": st.kind, "selection": st.params["selection"],
                            "filled": w})
    return out


def engrave_text(self, text: str, height: float, origin=(0.0, 0.0), font: str = "futural", align: str = "left",
                 rotation_deg: float = 0.0) -> str:
    """The `paths` text of an engrave step for `text` in a Hershey single-stroke font (futural, rowmans): cap
    height mm, baseline start at origin (x, y mm, work frame). p.add("engrave", paths=s.engrave_text(...), ...)."""
    return _api_error(lambda: MS.engrave_text_paths(text, height, origin, font, align, rotation_deg))


# ---------------------------------------------------------------- stock run and leftover map (lithocam.leftovermap)
def stock_run(self, program_name: str = "Program1", cell_mm: Optional[float] = None) -> Dict[str, object]:
    """Cut the station's stock along the simulated program (studio.process.simulate_stock) and keep the run for
    `leftover_map`. cell_mm is the stock grid cell and has no default here: the leftover map is only as fine as
    this cell. Uses the last simulation when the station and program are unchanged since, else simulates."""
    api = self._api
    from . import process, program
    if cell_mm is None or not float(cell_mm) > 0:
        raise api.ApiError("stock_run needs cell_mm, the stock grid cell in mm (the leftover map is as fine as this "
                           "cell; there is no default)")
    prog = self._prog(program_name)
    ex = getattr(self, "_last", None)
    if ex is None or ex.key != program.station_key(self.station, prog, bool(ex.collisions)):
        ex = self.simulate(program_name).expansion
    if self.station.stock is None:
        raise api.ApiError("the station has no stock box (set_stock, or load a part)")
    run = process.simulate_stock(self.station, self.robot, ex, self._tool_map(), cell_mm=float(cell_mm))
    self._stock = {"program": prog.name, "key": ex.key, "run": run}
    return {"program": prog.name, "cell_mm": float(run.cell), "removed_mm3": float(run.total_removed),
            "initial_volume_mm3": float(run.initial_volume), "seconds": float(run.seconds),
            "device": str(run.device), "messages": list(run.messages)}


def leftover_map(self, program_name: str = "Program1", stage: Optional[str] = None, sample_mm: Optional[float] = None
                 ) -> Dict[str, object]:
    """The stock left on the part after the program's stock run, per sample of the part surface (lithocam.
    leftovermap): signed mm, + stock remains, - a gouge. stage (rough, semi, finish, detail; required) names the
    tolerance the fixed bands are read against, from the session's tolerance profile (the suggested one when none
    is set). sample_mm splits the part's triangles to that edge length first (None: its own vertices). Returns the
    summary (max_leftover_mm, max_gouge_mm, bands with their area share, stock_cell_mm, the sample spacing, issues,
    legend) plus "values" (m, 3) and "triangles" (m, 3, 3). A gouge beyond the tolerance is an error in "issues".
    ApiError when no stock run exists for the program or it is stale: call stock_run(PROGRAM, cell_mm=...) first."""
    api = self._api
    from .. import leftovermap as LM
    from . import program
    prog = self._prog(program_name)
    st = getattr(self, "_stock", None)
    if st is None or st["program"] != prog.name:
        raise api.ApiError("no stock run for program '{}': simulate it and call stock_run('{}', cell_mm=...) first; "
                           "the leftover map is read from that run".format(prog.name, prog.name))
    ex = getattr(self, "_last", None)
    if ex is None or ex.key != st["key"] or ex.key != program.station_key(self.station, prog, bool(ex.collisions)):
        raise api.ApiError("the stock run of '{}' is stale (the station or the program changed since): call "
                           "stock_run again".format(prog.name))
    if self.part is None:
        raise api.ApiError("no part to map the leftover on")
    try:
        lm = LM.leftover_map(st["run"].stock, self.part[0], stage, getattr(self, "tolerance_profile", None),
                             sample_mm)
    except LM.LeftoverError as e:
        raise api.ApiError("leftover map: {}".format(e)) from None
    self.leftover = lm
    self._leftover = {"program": prog.name, "key": st["key"], "lm": lm}
    out = lm.summary()
    out["values"], out["triangles"] = lm.values, lm.tris
    out["post_gate"] = LM.post_gate(lm)
    return out


def leftover_check(self, program_name: str = "Program1", expansion=None) -> Dict[str, object]:
    """What the leftover map says about posting the program's plan (`expansion`, default the last simulation):
    lithocam.leftovermap.post_gate of the current map. The map counts only when it was made from a stock run of
    exactly this plan: no map, or a stale one (the station or program changed since, or another plan), is status
    "none" with the message "no leftover check was run". Never raises for a missing run."""
    from .. import leftovermap as LM
    from . import program
    prog = self._prog(program_name)
    ex = expansion if expansion is not None else getattr(self, "_last", None)
    rec = getattr(self, "_leftover", None)
    if rec is None or rec["program"] != prog.name:
        return LM.post_gate(None)
    current = ex is not None and bool(ex.key) and ex.key == rec["key"] and \
        ex.key == program.station_key(self.station, prog, bool(ex.collisions))
    if not current:
        out = LM.post_gate(None)
        out["message"] += " (the stock run of '{}' is stale: the station, the program or the plan changed " \
                          "since; it does not count)".format(prog.name)
        return out
    return LM.post_gate(rec["lm"])


def _leftover_gate(self, program_name: str, ex) -> Dict[str, object]:
    """The leftover gate of Session.post: refuse while the current leftover map of the plan shows a gouge beyond
    the stage tolerance; else record what was (not) checked in Session.last_leftover_check."""
    chk = leftover_check(self, program_name, ex)
    self.last_leftover_check = chk
    if chk["blocks"]:
        raise self._api.ApiError("{}. Fix the toolpath and simulate again; the tolerance is not widened to post"
                                 .format(chk["message"]))
    return chk


def register(Session, api_module):
    Session._api = api_module
    for name, f in (("model", session_model), ("clear_model", clear_model), ("_evaluate_model", _evaluate_model),
                    ("_ensure_model_part", _ensure_model_part), ("detect", detect), ("select", select),
                    ("selections", selections), ("remove_selection", remove_selection),
                    ("resolve_selection", resolve_selection), ("apply_selections", apply_selections),
                    ("engrave_text", engrave_text), ("repair_selection", repair_selection),
                    ("scan_contours", scan_contours), ("set_ruled_path", set_ruled_path),
                    ("restore_ruled_path", restore_ruled_path), ("stock_run", stock_run),
                    ("leftover_map", leftover_map), ("leftover_check", leftover_check),
                    ("_leftover_gate", _leftover_gate)):
        if not hasattr(Session, name):
            setattr(Session, name, f)
    for name, f in (("model", model), ("model_tools", model_tools)):
        if not hasattr(api_module, name):
            setattr(api_module, name, f)
