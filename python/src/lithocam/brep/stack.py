# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The B-rep kernel of the model stack (lithocam.modelstack, kernel "brep").

A stack may start with a B-rep source (a STEP file `step`, or a body built from profiles: `brep_revolve`,
`brep_sweep`, `brep_loft`, `brep_extrude`) and B-rep modifiers (`brep_transform`, `brep_cut_plane`, `brep_fillet`,
`brep_chamfer`, `brep_draft`, `brep_shell`, `brep_thicken`, `brep_boolean`). They run in the B-rep worker; the
stack gets a tessellation with a face id per triangle and, per step, the parent of each face where the kernel
keeps history. The stack rule holds: B-rep
modifiers first, then mesh, then field. A B-rep modifier after a mesh or field step is an error. Once a mesh or
field step runs, the face ids and the exact faces are gone; the Studio model API then clears a ruled-face file that
was made from the B-rep (studio/model_api.py).

The state of a B-rep step is plain data: {"recipe": [source, modifier, ...], "doc": handle, "faces": n}. When the
worker restarted (a crash or a timeout), the handle is stale and the recipe is replayed.
"""
from __future__ import annotations

import math
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

from .api import DEFAULT_ANGLE_RAD, DEFAULT_CHORD_MM
from .results import Fail

SOURCES = ("step", "brep_revolve", "brep_sweep", "brep_loft", "brep_extrude")
MODIFIERS = ("brep_transform", "brep_cut_plane", "brep_fillet", "brep_chamfer", "brep_draft", "brep_shell",
             "brep_thicken", "brep_boolean")
KINDS = SOURCES + MODIFIERS
_LOCK = threading.RLock()
_SHARED = {"b": None}
_DOCS: Dict[str, str] = {}                  # recipe key -> document handle
_META: Dict[str, dict] = {}                 # recipe key -> {"parents", "report"} of the step that made it


class BRepError(ValueError):
    """A B-rep step failed; modelstack turns it into ModelError with the step's name."""


def shared(new=None):
    """The process-wide B-rep interface of the model stack: a worker, started on first use. `new` replaces it
    (tests pass a DirectBRep)."""
    with _LOCK:
        if new is not None:
            old = _SHARED["b"]
            if old is not None and old is not new:
                old.shutdown()
            _SHARED["b"] = new
            _DOCS.clear()
        elif _SHARED["b"] is None:
            from .client import WorkerBRep  # noqa: PLC0415
            _SHARED["b"] = WorkerBRep()
        return _SHARED["b"]


def _ok(r, what):
    if isinstance(r, Fail):
        raise BRepError("{}: {}".format(what, r))
    return r


def _key(recipe) -> str:
    import json  # noqa: PLC0415
    return json.dumps(recipe, sort_keys=True, default=str)


def _rpy_matrix(rpy_deg) -> np.ndarray:
    r, p, y = (math.radians(float(a)) for a in rpy_deg)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx                                 # x, then y, then z (as modelstack.rpy_matrix)


def _vec(text, n, what) -> List[float]:
    try:
        v = [float(t) for t in str(text).replace(";", ",").split(",") if t.strip()] if isinstance(text, str) \
            else [float(t) for t in np.asarray(text, float).reshape(-1)]
    except (TypeError, ValueError):
        raise BRepError("{}: expected {} numbers (got {!r})".format(what, n, text)) from None
    if len(v) == 1 and n == 3 and what.endswith("scale"):
        v = v * 3
    if len(v) != n or not all(math.isfinite(x) for x in v):
        raise BRepError("{}: expected {} numbers (got {!r})".format(what, n, text))
    return v


# ---------------------------------------------------------------- profiles in stack parameters


def _json(v, what):
    import json  # noqa: PLC0415
    if isinstance(v, str):
        t = v.strip()
        if not t:
            raise BRepError("{}: empty".format(what))
        if t[0] in "[{":
            try:
                return json.loads(t)
            except ValueError as e:
                raise BRepError("{}: not valid JSON ({})".format(what, e)) from None
        return t
    return v


def profile2d(spec, what: str) -> List[dict]:
    """2D segments [{"line": [[x, y], [x, y]]}, {"arc": [[x, y], [xm, ym], [x, y]]}, {"spline": [[x, y], ...]}],
    or the outline text "x,y; x,y; ..." (a closed polygon). Returns [(kind, points (k, 2))]."""
    v = _json(spec, what)
    out = []
    if isinstance(v, str):
        pts = [[float(t) for t in q.split(",")] for q in v.split(";") if q.strip()]
        if len(pts) < 3 or any(len(q) != 2 for q in pts):
            raise BRepError("{}: an outline is at least three points x,y separated by ';'".format(what))
        if pts[0] != pts[-1]:
            pts = pts + [pts[0]]
        return [("line", np.array([pts[k], pts[k + 1]], float)) for k in range(len(pts) - 1)]
    if not isinstance(v, list) or not v:
        raise BRepError("{}: a profile is a list of segments {{line|arc|spline: points}}".format(what))
    for k, seg in enumerate(v):
        if not isinstance(seg, dict) or len(seg) != 1:
            raise BRepError("{}: segment {} must be one of {{line: ...}}, {{arc: ...}}, {{spline: ...}}".format(what, k))
        kind, pts = next(iter(seg.items()))
        P = np.asarray(pts, float)
        if kind not in ("line", "arc", "spline") or P.ndim != 2 or P.shape[1] != 2:
            raise BRepError("{}: segment {}: kind line, arc or spline with (x, y) points".format(what, k))
        out.append((kind, P))
    return out


def to_records(segs, frame) -> List[dict]:
    """2D segments placed by frame = (origin, x axis, y axis) as curve records."""
    o, ex, ey = (np.asarray(a, float) for a in frame)
    return [{"kind": k, "points": [list(o + x * ex + y * ey) for x, y in P]} for k, P in segs]


def path3d(spec, what: str) -> List[dict]:
    """A path: JSON curve records (lithocam.brep), or "x,y,z; x,y,z; ..." (a polyline)."""
    v = _json(spec, what)
    if isinstance(v, str):
        pts = [[float(t) for t in q.split(",")] for q in v.split(";") if q.strip()]
        if len(pts) < 2 or any(len(q) != 3 for q in pts):
            raise BRepError("{}: a path is at least two points x,y,z separated by ';'".format(what))
        return [{"kind": "line", "points": [pts[k], pts[k + 1]]} for k in range(len(pts) - 1)]
    if not isinstance(v, list) or not v:
        raise BRepError("{}: a path is a list of curve records".format(what))
    return v


PLANES = {"xy": ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "xz": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
          "yz": ((0, 1, 0), (0, 0, 1), (1, 0, 0))}


def _plane(name, what):
    if name not in PLANES:
        raise BRepError("{}: plane is xy, xz or yz (got {!r})".format(what, name))
    return PLANES[name]


def _sweep_frame(path_recs):
    """The profile frame at the start of the path: origin, x and y across the start tangent."""
    first = path_recs[0]
    if "points" in first:
        P = np.asarray(first["points"], float)
        o, t = P[0], P[1] - P[0]
        if first["kind"] == "arc":                   # the circle's tangent at the start, towards the middle point
            a, c = P[1] - P[0], P[2] - P[0]
            n = np.cross(a, c)
            centre = P[0] + (np.dot(c, c) * np.cross(n, a) + np.dot(a, a) * np.cross(c, n)) / (2 * np.dot(n, n))
            t = np.cross(n, P[0] - centre)
            if np.dot(t, P[1] - P[0]) < 0:
                t = -t
    else:
        o = np.asarray(first.get("first_point"), float)
        t = np.asarray(first.get("direction", [0, 0, 1]), float)
    t = t / np.linalg.norm(t)
    up = np.array([0.0, 0.0, 1.0]) if abs(t[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    ex = np.cross(up, t)
    ex /= np.linalg.norm(ex)
    ey = np.cross(t, ex)
    return o, ex, ey


def _apply(b, doc: Optional[str], item: dict, base_dir: str, what: str):
    """One recipe item on the worker: returns its DocInfo (doc, parents, report)."""
    from pathlib import Path  # noqa: PLC0415
    k, p = item["kind"], item["params"]
    if k == "step":
        path = Path(str(p.get("path") or ""))
        if not str(p.get("path") or "").strip():
            raise BRepError("{}: no file given".format(what))
        if not path.is_absolute() and base_dir:
            path = Path(base_dir) / path
        if not path.exists():
            raise BRepError("{}: file not found: {}".format(what, path))
        if path.suffix.lower() not in (".step", ".stp", ".iges", ".igs"):
            raise BRepError("{}: a B-rep source is .step, .stp, .iges or .igs (got '{}')".format(what, path.name))
        return _ok(b.open(str(path)), what)
    if k == "brep_revolve":
        prof = to_records(profile2d(p.get("profile"), what + " profile"), ((0, 0, 0), (1, 0, 0), (0, 0, 1)))
        return _ok(b.revolve(prof, [0, 0, 0], [0, 0, 1], float(p.get("angle", 360.0))), what)
    if k == "brep_extrude":
        ex, ey, nrm = (np.asarray(a, float) for a in _plane(str(p.get("plane", "xy")), what))
        assert np.allclose(np.cross(ex, ey), nrm)          # the table holds right-handed frames
        prof = to_records(profile2d(p.get("profile"), what + " profile"), (np.zeros(3), ex, ey))
        return _ok(b.extrude_curve(prof, list(nrm * float(p.get("depth", 0.0))), solid=True), what)
    if k == "brep_sweep":
        path = path3d(p.get("path"), what + " path")
        prof = to_records(profile2d(p.get("profile"), what + " profile"), _sweep_frame(path))
        return _ok(b.sweep(prof, path, frenet=bool(p.get("frenet", True))), what)
    if k == "brep_loft":
        secs = _json(p.get("sections"), what + " sections")
        if not isinstance(secs, list) or len(secs) < 2:
            raise BRepError("{}: sections is a list of at least two {{z, profile}}".format(what))
        profs = [to_records(profile2d(sc.get("profile"), what + " section"),
                            ((0, 0, float(sc.get("z", 0.0))), (1, 0, 0), (0, 1, 0))) for sc in secs]
        return _ok(b.loft(profs, solid=True, ruled=bool(p.get("ruled", False))), what)
    if doc is None:
        raise BRepError("{}: a B-rep modifier needs a B-rep before it".format(what))
    if k == "brep_transform":
        s = _vec(p.get("scale", "1"), 3, what + " scale")
        if not (s[0] == s[1] == s[2]) or s[0] <= 0:
            raise BRepError("{}: the B-rep transform takes one scale factor > 0 (a non-uniform scale changes surface "
                            "kinds; use the mesh transform after the B-rep steps)".format(what))
        M = np.eye(4)
        M[:3, :3] = _rpy_matrix(_vec(p.get("rotate", "0,0,0"), 3, what + " rotate")) * s[0]
        M[:3, 3] = _vec(p.get("translate", "0,0,0"), 3, what + " translate")
        d = _ok(b.transform(doc, M), what)
        if p.get("to_table"):
            nd = _ok(b.transform(d.doc, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -d.tight_min[2]]]), what)
            b.close(d.doc)
            d = nd
        return d
    if k == "brep_cut_plane":
        n = _vec(p.get("normal", "0,0,1"), 3, what + " normal")
        return _ok(b.cut_plane(doc, n, float(p.get("offset", 0.0))), what)
    if k == "brep_fillet":
        return _ok(b.fillet(doc, float(p.get("radius", 0.0)), _sel(p.get("edges", "convex"))), what)
    if k == "brep_chamfer":
        return _ok(b.chamfer(doc, float(p.get("distance", 0.0)), _sel(p.get("edges", "convex"))), what)
    if k == "brep_draft":
        return _ok(b.draft(doc, _sel(p.get("faces", "")), float(p.get("angle", 0.0)),
                           _vec(p.get("pull", "0,0,1"), 3, what + " pull"),
                           _vec(p.get("neutral", "0,0,0"), 3, what + " neutral")), what)
    if k == "brep_shell":
        of = p.get("open_faces", "")
        return _ok(b.shell(doc, float(p.get("thickness", 0.0)), _sel(of) if str(of).strip() else None,
                           bool(p.get("outward", False))), what)
    if k == "brep_thicken":
        return _ok(b.thicken(doc, float(p.get("thickness", 0.0))), what)
    if k == "brep_boolean":
        opd = p.get("operand")
        if not isinstance(opd, dict) or "source" not in opd:
            raise BRepError("{}: operand is a model {{source, modifiers}} with a B-rep source".format(what))
        rec = [opd["source"]] + [m for m in opd.get("modifiers", []) if m.get("enabled", True)]
        bad = [r["kind"] for r in rec if r["kind"] not in KINDS]
        if rec[0]["kind"] not in SOURCES or bad:
            raise BRepError("{}: the operand must be B-rep only (B-rep source, B-rep modifiers); got {}".format(
                what, ", ".join(bad) or rec[0]["kind"]))
        other = build(rec, base_dir, b)
        return _ok(b.boolean(str(p.get("op", "union")), doc, other), what)
    raise BRepError("{}: '{}' is not a B-rep step".format(what, k))


def _sel(v):
    """A selector from a stack parameter: "1,2,3" (ids) or a selector text (convex, face:3, side:0,0,1, ...)."""
    t = str(v).strip()
    if t and all(c.isdigit() or c in ", " for c in t):
        return [int(x) for x in t.split(",") if x.strip()]
    return t


def build(recipe: List[dict], base_dir: str = "", b=None) -> str:
    """The document handle for a recipe [source, modifier, ...], made on the worker or taken from the cache."""
    b = b or shared()
    with _LOCK:
        key = _key([base_dir, recipe])
        h = _DOCS.get(key)
        if h is not None and not isinstance(b.document(h), Fail):
            return h
        doc = None
        for i in range(len(recipe)):
            sub = _key([base_dir, recipe[:i + 1]])
            hh = _DOCS.get(sub)
            if hh is not None and not isinstance(b.document(hh), Fail):
                doc = hh
                continue
            what = "B-rep step {} ({})".format(i, recipe[i]["kind"]) if i else "source ({})".format(recipe[0]["kind"])
            info = _apply(b, doc, recipe[i], base_dir, what)
            doc = info.doc
            _DOCS[sub] = doc
            _META[sub] = {"parents": getattr(info, "parents", None), "report": getattr(info, "report", None)}
        return doc


def meta(recipe: List[dict], base_dir: str = "") -> dict:
    """{"parents", "report"} of the last step of a recipe that build() made (empty when it came from a cache that
    a worker restart emptied)."""
    return dict(_META.get(_key([base_dir, recipe])) or {})


def tessellate(doc: str, chord_tol: float, b=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """(V, F, face_id, info) of a document: vertices welded across faces (a closed solid gives a closed mesh),
    triangles that collapse in the weld dropped, the face id kept per triangle."""
    b = b or shared()
    t = _ok(b.tessellate(doc, chord_tol, DEFAULT_ANGLE_RAD), "tessellation")
    if not len(t.triangles):
        raise BRepError("tessellation: the kernel gave no triangles")
    P = t.vertices[t.triangles].reshape(-1, 3)
    lo = P.min(0)
    q = max(float(np.linalg.norm(np.ptp(P, axis=0))) * 1e-9, 1e-12)        # modelstack.weld's quantum
    K = np.round((P - lo) / q).astype(np.int64)
    _, first, inv = np.unique(K, axis=0, return_index=True, return_inverse=True)
    F = np.asarray(inv).reshape(-1, 3).astype(np.int64)
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
    d = _ok(b.document(doc), "document")
    return P[first], F[keep], t.face_id[keep].astype(np.int32), {
        "brep_faces": int(d.faces), "brep_solids": int(d.solids), "chord_tol_mm": float(chord_tol),
        "angle_tol_rad": DEFAULT_ANGLE_RAD, "kernel_detail": "B-rep worker ({})".format(_backend_name(b))}


def _backend_name(b) -> str:
    h = getattr(b, "hello", None)
    if h is not None and not isinstance(h, Fail):
        return h.kernel
    be = getattr(b, "backend", None)
    return getattr(be, "name", None) or str(be or "?")


def step(item: dict, state: Optional[dict], base_dir: str, chord_tol: float, what: str, b=None):
    """Evaluate one B-rep stack item. Returns (V, F, extra, face_id, state)."""
    if item["kind"] in SOURCES:
        recipe = [item]
    else:
        if state is None:
            raise BRepError("{}: B-rep modifiers come first (stack rule: B-rep, then mesh, then field); the input of "
                            "this step is a mesh".format(what))
        recipe = state["recipe"] + [item]
    b = b or shared()
    doc = build(recipe, base_dir, b)
    V, F, fid, info = tessellate(doc, chord_tol, b)
    m = meta(recipe, base_dir)
    par = m.get("parents")
    if par is not None:
        hows: Dict[str, int] = {}
        for x in par:
            hows[x["how"]] = hows.get(x["how"], 0) + 1
        info["face_parents"] = hows                  # counts by kind; the full map is in the state
    rep = m.get("report") or {}
    for k in ("valid", "reoriented", "health"):
        if k in rep:
            info["brep_" + k] = rep[k]
    return V, F, info, fid, {"recipe": recipe, "doc": doc, "chord_tol": chord_tol, "base_dir": base_dir,
                             "parents": par}


def doc_of(state: dict, b=None) -> str:
    """The current handle of a B-rep state (replays the recipe after a worker restart)."""
    return build(state["recipe"], state.get("base_dir", ""), b)


def ruled_report(state: dict, rules: Optional[dict] = None, timeout: Optional[float] = None, b=None) -> dict:
    """lithocam.ruled's RuledReport JSON (as a dict) of the B-rep, through the interface."""
    b = b or shared()
    doc = doc_of(state, b)
    if timeout is not None and hasattr(b, "deadline"):
        with b.deadline(timeout):
            r = b.ruled(doc, **(rules or {}))
    else:
        r = b.ruled(doc, **(rules or {}))
    return _ok(r, "ruled faces").report


def write_step(state: dict, path: str, b=None) -> dict:
    b = b or shared()
    doc = doc_of(state, b)
    w = _ok(b.write_step(doc, path), "STEP out")
    d = _ok(b.document(doc), "document")
    return {"path": w.path, "bytes": w.bytes, "faces": d.faces, "solids": d.solids}


def write_record(state: dict, path: str, b=None) -> dict:
    """The plain-data body record (lithocam.brep.record) of the B-rep, written as JSON."""
    from . import record as R  # noqa: PLC0415
    b = b or shared()
    r = _ok(b.record(doc_of(state, b)), "body record")
    R.write(r.record, path)
    return {"path": str(path), "faces": len(r.record["faces"]), "exactness": r.exactness}


CHORD_DEFAULT = DEFAULT_CHORD_MM
