# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Result types of the B-rep interface: plain data only (numbers, strings, lists, dicts, numpy arrays).

Every call returns one of these dataclasses or a `Fail`. No kernel type crosses the interface. The same classes
travel over the worker protocol: `encode` turns one into JSON-safe data, `decode` turns it back.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional

import numpy as np

# ---------------------------------------------------------------- failure


@dataclass(frozen=True)
class Fail:
    """A typed failure. `kind` is one of: input (a bad argument), kernel (the geometry kernel refused or raised),
    unavailable (no backend), timeout, crash (the worker process died), protocol (a malformed message),
    refused (the kernel finished but its result failed the validity check, or the kernel declined the operation;
    the reason names which)."""
    reason: str
    kind: str = "kernel"
    op: str = ""
    ok = False

    def __str__(self) -> str:
        return "FAIL " + self.reason

    def __bool__(self) -> bool:
        return False


EXACT, SAMPLED, ESTIMATED = "exact", "sampled", "estimated"


@dataclass
class _Ok:
    """Every result says how far to trust its geometry. exactness: "exact" (the kernel's own geometry, rounding
    only), "sampled" (points or curves sampled within `tolerance`, mm), "estimated" (a numerical estimate whose error
    bound is `tolerance` when the kernel gives one, else None)."""
    exactness: str = field(default=EXACT, kw_only=True)
    tolerance: Optional[float] = field(default=None, kw_only=True)
    ok = True

    def __bool__(self) -> bool:
        return True


# ---------------------------------------------------------------- results


@dataclass
class BackendInfo(_Ok):
    backend: str                       # "occ"
    kernel: str                        # the kernel project and version, e.g. "OpenCASCADE 7.9.1"
    formats_in: List[str] = field(default_factory=list)
    formats_out: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)
    pid: int = 0


@dataclass
class DocInfo(_Ok):
    doc: str                           # handle for later calls
    solids: int
    shells: int
    faces: int
    edges: int
    vertices: int
    bbox_min: List[float]
    bbox_max: List[float]
    diagonal: float
    source: str = ""                   # file path, or the recipe that made it
    units: str = "mm"                  # STEP lengths are read in mm (the reader converts)
    # bbox_min/max and diagonal are the kernel's quick box (lithocam.ruled's `scale`): it can exceed the shape by the
    # tolerances and by the control polygon of curved faces. tight_min/max is the box of the exact geometry.
    tight_min: List[float] = field(default_factory=list)
    tight_max: List[float] = field(default_factory=list)
    # set by operations that make a new body from others (booleans, split, fillet, ...): one entry per new face,
    # {"face": new id, "from": [[input, face id], ...], "how": "kept" | "modified" | "generated" | "new"}; input is
    # "a", "b", "0", "1", ... in the order the call took its documents. None when the kernel gives no history.
    parents: Optional[List[Dict[str, Any]]] = None
    report: Optional[Dict[str, Any]] = None     # the operation's own numbers (validity check, health, refusals)


@dataclass
class Topology(_Ok):
    """Ids are 0-based indices, stable for the same input: the order in which the kernel's indexed map first meets
    each entity walking the shape."""
    solids: List[Dict[str, Any]]       # {id, shells: [shell ids]}
    shells: List[Dict[str, Any]]       # {id, faces: [face ids], closed}
    faces: List[Dict[str, Any]]        # {id, edges: [edge ids], neighbours: [face ids], orientation, shell}
    edges: List[Dict[str, Any]]        # {id, faces: [face ids], vertices: [vertex ids], degenerated}
    vertices: List[List[float]]        # xyz per vertex id


@dataclass
class FaceInfo(_Ok):
    face: int
    kind: str                          # plane cylinder cone sphere torus extrusion revolution bspline bezier offset other
    params: Dict[str, Any]             # per kind: see docs/BREP_WORKER.md
    area: float
    uv_bounds: List[float]             # umin, umax, vmin, vmax of the trimmed face
    orientation: str                   # forward | reversed: reversed means the outward normal is -(Su x Sv)
    u_periodic: bool
    v_periodic: bool
    bbox_min: List[float]
    bbox_max: List[float]
    diagonal: float


@dataclass
class SurfaceEval(_Ok):
    """Arrays have one row per (u, v). Derivatives are of the surface as parameterised (orientation not applied).
    `normal` is the outward unit normal (face orientation applied). Curvatures k1 >= k2 and mean are signed against
    that outward normal; Gaussian = k1 k2. `curvature_defined` is False where the kernel cannot compute them."""
    points: np.ndarray                 # (n, 3)
    du: np.ndarray
    dv: np.ndarray
    duu: np.ndarray
    duv: np.ndarray
    dvv: np.ndarray
    normal: np.ndarray                 # (n, 3), zero rows where undefined
    k1: np.ndarray                     # (n,)
    k2: np.ndarray
    dir1: np.ndarray                   # (n, 3) principal direction of k1
    dir2: np.ndarray
    gaussian: np.ndarray
    mean: np.ndarray
    curvature_defined: np.ndarray      # (n,) bool


@dataclass
class IsoCurve(_Ok):
    face: int
    direction: str                     # "u": u varies at fixed v; "v": v varies at fixed u
    value: float                       # the fixed parameter
    kind: str                          # curve kind of the iso-curve
    params: np.ndarray                 # (n,) the varying parameter
    points: np.ndarray                 # (n, 3)
    inside: np.ndarray                 # (n,) bool: the sample lies on the trimmed face


@dataclass
class ClosestPoints(_Ok):
    face: int
    points: np.ndarray                 # (n, 3) the nearest point on the trimmed face
    uv: np.ndarray                     # (n, 2)
    distance: np.ndarray               # (n,)


@dataclass
class EdgeInfo(_Ok):
    edge: int
    kind: str                          # line circle ellipse hyperbola parabola bspline bezier offset other
    params: Dict[str, Any]
    t_range: List[float]
    length: float
    closed: bool
    degenerated: bool


@dataclass
class CurveEval(_Ok):
    points: np.ndarray                 # (n, 3)
    d1: np.ndarray
    d2: np.ndarray


@dataclass
class Classified(_Ok):
    """state per query: 0 outside, 1 inside, 2 on the boundary (within the tolerance)."""
    state: np.ndarray                  # (n,) int8
    tol: float


@dataclass
class LineHits(_Ok):
    params: np.ndarray                 # (k,) line parameters of the hits, ascending
    points: np.ndarray                 # (k, 3)
    faces: np.ndarray                  # (k,) face id of each hit
    tol: float


@dataclass
class Section(_Ok):
    """Polylines of a plane section. Each polyline: points (m, 3), segment_face (m - 1) face id per segment, closed,
    and curves: the exact section edges in order, each {face, kind, params, t_range, first_point, last_point}."""
    polylines: List[Dict[str, Any]]
    deflection: float


@dataclass
class Offset(_Ok):
    """Loops of an offset face boundary. Each loop: points (m, 3), closed, exact (True when the loop's curves are
    exact kernel curves, False when the loop is sampled point by point), curves (exact curve data when exact)."""
    face: int
    mode: str                          # normal | in_plane
    distance: float
    loops: List[Dict[str, Any]]
    deflection: float


@dataclass
class Tessellation(_Ok):
    """Triangles with a face id per triangle. Vertices are not shared between faces (each face meshed alone);
    weld them for a closed mesh. Triangles wind counter-clockwise seen from outside (face orientation applied)."""
    vertices: np.ndarray               # (n, 3) float64
    triangles: np.ndarray              # (m, 3) int32
    face_id: np.ndarray                # (m,) int32
    chord_tol: float
    angle_tol: float


@dataclass
class MassProps(_Ok):
    volume: float
    area: float
    centroid: List[float]
    inertia: List[List[float]]         # about the centroid, density 1
    solid: Optional[int] = None


@dataclass
class Written(_Ok):
    path: str
    bytes: int
    format: str


@dataclass
class RuledResult(_Ok):
    report: Dict[str, Any]             # the RuledReport JSON of lithocam.ruled (asdict form)


@dataclass
class Bodies(_Ok):
    """The bodies of a document: each solid, each shell that belongs to no solid, each face that belongs to no
    shell. kind: "solid", "shell" (closed, no solid), "sheet" (open shell or free face). With an assembly, each body
    also has name, path (product names from the root) and the 4x4 placement matrix; mirrored when its determinant
    is negative."""
    doc: str
    bodies: List[Dict[str, Any]]


@dataclass
class Health(_Ok):
    """Per body: valid (the kernel's checker), open_edges, free_vertices, max_tolerance and tolerance_outliers
    (entities whose tolerance passes `tol_limit`), self_intersections (None when not checked), problems (text).
    Never silent: anything the check could not run is listed in `not_checked`."""
    doc: str
    valid: bool
    bodies: List[Dict[str, Any]]
    tol_limit: float
    not_checked: List[str] = field(default_factory=list)


@dataclass
class CurveResult(_Ok):
    """One curve as plain data (a curve record, docs/BREP_WORKER.md) with samples and measured numbers."""
    curve: Dict[str, Any]
    points: np.ndarray                 # (n, 3) samples along the curve
    length: float
    deviation: Optional[Dict[str, float]] = None   # max, rms: distance of the given points from the curve
    within_tolerance: Optional[bool] = None


@dataclass
class Crossings(_Ok):
    """Where two curves come within `tolerance` of each other (3D), or cross on a common plane."""
    points: np.ndarray                 # (k, 3) midpoints of the closest pairs
    t_a: np.ndarray                    # (k,) parameter on curve a
    t_b: np.ndarray
    distance: np.ndarray               # (k,) the gap between the curves there (0 on a plane)
    mode: str                          # "3d" | "plane"


@dataclass
class Resampled(_Ok):
    points: np.ndarray                 # (n, 3) equally spaced by arc length
    params: np.ndarray                 # (n,)
    length: float
    spacing: float


@dataclass
class ProfileResult(_Ok):
    """Closed loops of curve records (an offset profile). deviation: at stations along each result loop, the
    distance to the input profile minus |distance| (0 for an exact offset), and from input stations the shortest
    distance to the result (never below |distance| where the result was trimmed)."""
    loops: List[Dict[str, Any]]        # {curves: [curve records], points: (m, 3), closed, kinds: {kind: count}}
    distance: float
    deviation: Dict[str, float]


@dataclass
class CurveSet(_Ok):
    """Curves from an intersection or an offset on a surface: each {curve: record or None, points: (m, 3),
    faces: [ids] where known}."""
    curves: List[Dict[str, Any]]


@dataclass
class EdgeSelection(_Ok):
    edges: List[int]
    selector: str
    kinds: Dict[str, str] = field(default_factory=dict)    # edge id -> convex | concave | tangent | free


@dataclass
class Record(_Ok):
    """The plain-data body record (schema: lithocam/brep/record.schema.json)."""
    record: Dict[str, Any]


RESULT_TYPES = {c.__name__: c for c in (BackendInfo, DocInfo, Topology, FaceInfo, SurfaceEval, IsoCurve, ClosestPoints,
                                        EdgeInfo, CurveEval, Classified, LineHits, Section, Offset, Tessellation,
                                        MassProps, Written, RuledResult, Bodies, Health, CurveResult, Crossings,
                                        Resampled, ProfileResult, CurveSet, EdgeSelection, Record)}


# ---------------------------------------------------------------- encoding


def _enc(v):
    if isinstance(v, np.ndarray):
        a = np.ascontiguousarray(v)
        return {"__nd__": a.dtype.str, "shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode("ascii")}
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if isinstance(v, dict):
        return {str(k): _enc(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_enc(x) for x in v]
    return v


def _dec(v):
    if isinstance(v, dict):
        if "__nd__" in v:
            a = np.frombuffer(base64.b64decode(v["b64"]), dtype=np.dtype(v["__nd__"]))
            return a.reshape(v["shape"]).copy()
        return {k: _dec(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_dec(x) for x in v]
    return v


def encode(obj) -> Dict[str, Any]:
    """A result or a Fail as JSON-safe data."""
    if isinstance(obj, Fail):
        return {"ok": False, "fail": obj.reason, "kind": obj.kind, "op": obj.op}
    name = type(obj).__name__
    if name not in RESULT_TYPES:
        raise TypeError("not a B-rep result: {}".format(name))
    return {"ok": True, "type": name, "data": {f.name: _enc(getattr(obj, f.name)) for f in fields(obj)}}


def decode(msg: Dict[str, Any]):
    if not msg.get("ok"):
        return Fail(str(msg.get("fail", "no reason given")), str(msg.get("kind", "kernel")), str(msg.get("op", "")))
    cls = RESULT_TYPES.get(msg.get("type", ""))
    if cls is None:
        return Fail("unknown result type {!r}".format(msg.get("type")), "protocol")
    return cls(**{k: _dec(v) for k, v in msg["data"].items()})
