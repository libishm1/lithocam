# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The B-rep interface: one class of calls, two ways to run them.

    from lithocam import brep
    b = brep.connect()                         # worker process (default), started on the first call
    d = b.open("part.step")                    # DocInfo or Fail
    if not d: print(d)                         # "FAIL <reason>"
    t = b.tessellate(d.doc, chord_tol=0.05)    # Tessellation: vertices, triangles, face_id per triangle
    b.close(d.doc); b.shutdown()

`DirectBRep` runs a backend in this process (tests, and inside the worker). `WorkerBRep` (lithocam.brep.client)
sends the same calls to a worker process. Both inherit `BRep`, so a caller cannot tell them apart except by speed
and by isolation: a kernel crash in the worker returns `Fail(kind="crash")` and the next call starts a new worker.

Every call returns a result from lithocam.brep.results or a `Fail`. No exception crosses the interface.
"""
from __future__ import annotations

import traceback
from typing import Any, Dict, Optional

import numpy as np

from .results import Fail

# chord deflection of tessellations and sampled curves when the caller gives none: the default of lithocam.mesh
# (STEP tessellation for the milling kernel) and modelstack.CHORD_TOL_MM
DEFAULT_CHORD_MM = 0.05
# angular deflection of tessellations (radians): the default of lithocam.mesh
DEFAULT_ANGLE_RAD = 0.2

CALLS = ("info", "open", "document", "close", "make", "topology", "face", "evaluate", "iso_curve", "closest_point", "edge",
         "edge_eval", "classify_uv", "classify_point", "intersect_line", "section", "offset_boundary", "tessellate",
         "mass", "write_step", "transform", "cut_plane", "ruled",
         # stage B3: curves, profiles, sheets
         "fit_curve", "interpolate", "curve_length", "resample", "curve_crossings", "offset_profile",
         "ruled_surface", "extrude_curve", "extend_sheet",
         # stage B3: bodies, import, healing, split, booleans, selectors, files
         "bodies", "open_assembly", "write_assembly", "write_iges", "health", "heal", "split_plane", "boolean",
         "union_all", "select_edges", "select_faces",
         # stage B3: modelling and the body record
         "revolve", "sweep", "loft", "fillet", "chamfer", "draft", "shell", "thicken", "intersect",
         "geodesic_offset", "record", "from_record", "extract_faces")


class InputError(ValueError):
    """A bad argument: becomes Fail(kind="input")."""


class Refused(RuntimeError):
    """The kernel declined, or its result failed the validity check: becomes Fail(kind="refused")."""


def as_points(x, cols: int, what: str) -> np.ndarray:
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        raise InputError("{} must be numbers".format(what)) from None
    if a.ndim == 1 and a.size == cols:
        a = a.reshape(1, cols)
    if a.ndim != 2 or a.shape[1] != cols:
        raise InputError("{} must have shape (n, {}) (got {})".format(what, cols, list(a.shape)))
    if not np.all(np.isfinite(a)):
        raise InputError("{} has non-finite values".format(what))
    return a


def as_vec(x, n: int, what: str) -> np.ndarray:
    try:
        a = np.asarray(x, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        raise InputError("{} must be {} numbers".format(what, n)) from None
    if a.size != n or not np.all(np.isfinite(a)):
        raise InputError("{} must be {} finite numbers".format(what, n))
    return a


def positive(x, what: str) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise InputError("{} must be a number".format(what)) from None
    if not v > 0 or v != v or v == float("inf"):
        raise InputError("{} must be > 0 (got {})".format(what, x))
    return v


class BRep:
    """The backend-neutral calls. Arguments and results are plain data; ids are integers (see Topology)."""

    # ---- transport (subclasses)
    def _call(self, op: str, **args):           # pragma: no cover - abstract
        raise NotImplementedError

    def shutdown(self):
        """Release the backend (stops a worker process). Safe to call twice."""

    # ---- documents
    def info(self):
        """BackendInfo: backend name, kernel version, formats, call list."""
        return self._call("info")

    def open(self, path: str, fmt: Optional[str] = None):
        """Read a STEP (.step, .stp) or IGES (.iges, .igs) file. DocInfo with a handle for later calls."""
        return self._call("open", path=str(path), fmt=fmt)

    def document(self, doc: str):
        """DocInfo of an open document: entity counts, bounding box and diagonal."""
        return self._call("document", doc=doc)

    def close(self, doc: str):
        """Drop a document. DocInfo of the closed document."""
        return self._call("close", doc=doc)

    def make(self, kind: str, **params):
        """A document from a recipe: box, cylinder, cone, sphere, torus, bspline_face (see docs/BREP_WORKER.md)."""
        return self._call("make", kind=kind, params=params)

    def transform(self, doc: str, matrix):
        """A new document: the shape moved by a 4x4 (or 3x4) matrix. Rotation and uniform scale only."""
        return self._call("transform", doc=doc, matrix=np.asarray(matrix, float).tolist())

    def cut_plane(self, doc: str, normal, offset: float):
        """A new document: the part of the shape on the side against `normal` of the plane n.x = offset."""
        return self._call("cut_plane", doc=doc, normal=list(map(float, normal)), offset=float(offset))

    # ---- topology and faces
    def topology(self, doc: str):
        """Topology: solids, shells, faces, edges, vertices with stable ids and adjacency."""
        return self._call("topology", doc=doc)

    def face(self, doc: str, face: int):
        """FaceInfo: surface kind and its data, area, uv bounds, orientation, bounding box."""
        return self._call("face", doc=doc, face=int(face))

    def evaluate(self, doc: str, face: int, uv):
        """SurfaceEval at (n, 2) parameter pairs: point, first and second derivatives, outward normal, principal
        curvatures and directions, Gaussian and mean curvature."""
        return self._call("evaluate", doc=doc, face=int(face), uv=_list(uv))

    def iso_curve(self, doc: str, face: int, direction: str, value: float, n: int = 33):
        """IsoCurve: n samples of the iso-curve across the face's uv box, with the curve kind and a trim flag."""
        return self._call("iso_curve", doc=doc, face=int(face), direction=direction, value=float(value), n=int(n))

    def closest_point(self, doc: str, face: int, points):
        """ClosestPoints: for (n, 3) points, the nearest point on the trimmed face, its uv and the distance."""
        return self._call("closest_point", doc=doc, face=int(face), points=_list(points))

    def edge(self, doc: str, edge: int):
        """EdgeInfo: curve kind and its data, parameter range, length, closed, degenerated."""
        return self._call("edge", doc=doc, edge=int(edge))

    def edge_eval(self, doc: str, edge: int, t):
        """CurveEval: point, first and second derivative at the curve parameters t."""
        return self._call("edge_eval", doc=doc, edge=int(edge), t=_list(t))

    # ---- queries
    def classify_uv(self, doc: str, face: int, uv, tol: Optional[float] = None):
        """Classified: is each (u, v) inside the face's trim? tol: 1e-7 x the document diagonal when None."""
        return self._call("classify_uv", doc=doc, face=int(face), uv=_list(uv), tol=tol)

    def classify_point(self, doc: str, points, tol: Optional[float] = None):
        """Classified: is each point inside the document's solid material? tol as classify_uv."""
        return self._call("classify_point", doc=doc, points=_list(points), tol=tol)

    def intersect_line(self, doc: str, origin, direction, t_min: float, t_max: float, tol: Optional[float] = None):
        """LineHits: where the line origin + t * direction (t_min <= t <= t_max) crosses any face."""
        return self._call("intersect_line", doc=doc, origin=list(map(float, origin)),
                          direction=list(map(float, direction)), t_min=float(t_min), t_max=float(t_max), tol=tol)

    def section(self, doc: str, origin, normal, deflection: Optional[float] = None):
        """Section: polylines of the plane through origin with normal; a face id per segment; exact curves."""
        return self._call("section", doc=doc, origin=list(map(float, origin)), normal=list(map(float, normal)),
                          deflection=deflection)

    def offset_boundary(self, doc: str, face: int, distance: float, mode: str = "normal",
                        deflection: Optional[float] = None):
        """Offset: the face boundary moved for a kerf. mode "normal": along the outward face normal (exact on a
        plane, sampled on other faces). mode "in_plane": a 2D offset inside a planar face's plane (exact)."""
        return self._call("offset_boundary", doc=doc, face=int(face), distance=float(distance), mode=mode,
                          deflection=deflection)

    # ---- output
    def tessellate(self, doc: str, chord_tol: float = DEFAULT_CHORD_MM, angle_tol: float = DEFAULT_ANGLE_RAD):
        """Tessellation with a face id per triangle; chord_tol is the largest distance to the exact surface."""
        return self._call("tessellate", doc=doc, chord_tol=chord_tol, angle_tol=angle_tol)

    def mass(self, doc: str, solid: Optional[int] = None):
        """MassProps: volume, area, centroid, inertia about the centroid (density 1), of one solid or all."""
        return self._call("mass", doc=doc, solid=solid)

    def write_step(self, doc: str, path: str, unit: str = "mm"):
        """Written: the document as a STEP file (AP214), lengths in mm, inch or m."""
        return self._call("write_step", doc=doc, path=str(path), unit=unit)

    def write_iges(self, doc: str, path: str, unit: str = "mm"):
        """Written: the document as an IGES file (B-rep entities), lengths in mm, inch or m."""
        return self._call("write_iges", doc=doc, path=str(path), unit=unit)

    # ---- bodies, assemblies, health
    def bodies(self, doc: str):
        """Bodies: every solid, closed shell and sheet (open shell or free face) with its face ids; placements and
        names for an assembly."""
        return self._call("bodies", doc=doc)

    def open_assembly(self, path: str):
        """DocInfo of a STEP file read with its product structure: every leaf part at its placement. bodies(doc)
        lists them with name, path, matrix and mirrored."""
        return self._call("open_assembly", path=str(path))

    def write_assembly(self, path: str, parts, unit: str = "mm"):
        """Written: a STEP assembly of parts = [{doc, name, matrix}]."""
        return self._call("write_assembly", path=str(path), parts=parts, unit=unit)

    def health(self, doc: str, tol_limit: Optional[float] = None, self_intersections: bool = True):
        """Health per body: validity, open edges, free vertices, tolerance outliers, self-intersections."""
        return self._call("health", doc=doc, tol_limit=tol_limit, self_intersections=bool(self_intersections))

    def heal(self, doc: str, tol: Optional[float] = None, sew: bool = True):
        """DocInfo of a healed copy; report: before, after, actions, refused, still_wrong."""
        return self._call("heal", doc=doc, tol=tol, sew=bool(sew))

    # ---- split and booleans
    def split_plane(self, doc: str, normal, offset: float):
        """DocInfo with both halves; report below/above solid ids; parents per new face."""
        return self._call("split_plane", doc=doc, normal=list(map(float, normal)), offset=float(offset))

    def boolean(self, op: str, doc_a: str, doc_b: str):
        """DocInfo of a op b (union, difference, intersection), checked valid, or Fail(kind="refused")."""
        return self._call("boolean", operation=op, doc_a=doc_a, doc_b=doc_b)

    def union_all(self, docs):
        """DocInfo of the union of several documents, checked valid."""
        return self._call("union_all", docs=list(docs))

    def select_edges(self, doc: str, selector):
        """EdgeSelection: edge ids for a selector (ids, all, convex, concave, face:F, face:F:convex)."""
        return self._call("select_edges", doc=doc, selector=selector)

    # ---- modelling (each body result is checked valid or refused with the kernel's reason; parents per face)
    def revolve(self, profile, axis_origin, axis_dir, angle: float = 360.0):
        """DocInfo: a closed planar profile turned about an axis (solid), or an open one (sheet); angle in deg."""
        return self._call("revolve", profile=profile, axis_origin=list(map(float, axis_origin)),
                          axis_dir=list(map(float, axis_dir)), angle=float(angle))

    def sweep(self, profile, path, frenet: bool = True, solid: bool = True):
        """DocInfo: a profile swept along a path; the profile sits where the path starts, across it."""
        return self._call("sweep", profile=profile, path=path, frenet=bool(frenet), solid=bool(solid))

    def loft(self, sections, solid: bool = True, ruled: bool = False):
        """DocInfo: a body through two or more section profiles."""
        return self._call("loft", sections=sections, solid=bool(solid), ruled=bool(ruled))

    def fillet(self, doc: str, radius: float, edges="convex"):
        """DocInfo: constant-radius fillet on selected edges (ids or a selector as select_edges)."""
        return self._call("fillet", doc=doc, radius=float(radius), edges=edges)

    def chamfer(self, doc: str, distance: float, edges="convex"):
        """DocInfo: symmetric chamfer on selected edges."""
        return self._call("chamfer", doc=doc, distance=float(distance), edges=edges)

    def draft(self, doc: str, faces, angle: float, pull, neutral_origin):
        """DocInfo: selected faces tapered by angle (deg) about the neutral plane normal to pull."""
        return self._call("draft", doc=doc, faces=faces, angle=float(angle), pull=list(map(float, pull)),
                          neutral_origin=list(map(float, neutral_origin)))

    def shell(self, doc: str, thickness: float, open_faces=None, outward: bool = False):
        """DocInfo: a solid hollowed to a wall thickness, open where the selected faces were."""
        return self._call("shell", doc=doc, thickness=float(thickness), open_faces=open_faces,
                          outward=bool(outward))

    def thicken(self, doc: str, thickness: float):
        """DocInfo: a sheet made into a solid of the given thickness."""
        return self._call("thicken", doc=doc, thickness=float(thickness))

    def intersect(self, doc_a: str, face_a: int, doc_b: str, face_b: int, trimmed: bool = True,
                  deflection: Optional[float] = None):
        """CurveSet: intersection curves of two faces (trimmed) or of their surfaces (trimmed=False)."""
        return self._call("intersect", doc_a=doc_a, face_a=int(face_a), doc_b=doc_b, face_b=int(face_b),
                          trimmed=bool(trimmed), deflection=deflection)

    def geodesic_offset(self, doc: str, face: int, curve, distance: float, n: int = 33, steps: int = 64):
        """CurveSet: a curve on a face moved along the face by distance mm (geodesics at right angles)."""
        return self._call("geodesic_offset", doc=doc, face=int(face), curve=curve, distance=float(distance),
                          n=int(n), steps=int(steps))

    # ---- the plain-data body record (lithocam/brep/record.schema.json)
    def record(self, doc: str):
        """Record: the document as plain data: bodies, faces, loops, edges, vertices, surface and curve data."""
        return self._call("record", doc=doc)

    def from_record(self, record):
        """DocInfo: a document rebuilt from a body record."""
        return self._call("from_record", record=record)

    def extract_faces(self, doc: str, faces):
        """DocInfo: a sheet holding copies of the selected faces (a face selector)."""
        return self._call("extract_faces", doc=doc, faces=faces)

    def select_faces(self, doc: str, selector):
        """EdgeSelection (ids are face ids) for a selector (ids, all, kind:K, normal:x,y,z[:deg], side:...)."""
        return self._call("select_faces", doc=doc, selector=selector)

    def ruled(self, doc: str, **rules):
        """RuledResult: lithocam.ruled's RuledReport JSON computed through this interface (lithocam.brep.ruled).
        rules: the fields of lithocam.ruled.Rules."""
        return self._call("ruled", doc=doc, rules=rules)

    # ---- curves and planar profiles (curve records: docs/BREP_WORKER.md)
    def fit_curve(self, points, tol: float, degree_min: int = 3, degree_max: int = 8):
        """CurveResult: a B-spline through (n, 3) points within tol mm; the achieved deviation is measured."""
        return self._call("fit_curve", points=_list(points), tol=float(tol), degree_min=int(degree_min),
                          degree_max=int(degree_max))

    def interpolate(self, points, periodic: bool = False):
        """CurveResult: the B-spline through every point."""
        return self._call("interpolate", points=_list(points), periodic=bool(periodic))

    def curve_length(self, curve):
        """CurveResult of one curve record: its exact record, samples and length."""
        return self._call("curve_length", curve=curve)

    def resample(self, curve, n: Optional[int] = None, spacing: Optional[float] = None):
        """Resampled: points equally spaced by arc length (n points, or about `spacing` mm apart)."""
        return self._call("resample", curve=curve, n=n, spacing=spacing)

    def curve_crossings(self, curve_a, curve_b, tol: float = 1e-6, plane=None):
        """Crossings: where two curves come within tol mm in 3D, or (plane = {origin, normal}) where their
        projections on that plane cross."""
        return self._call("curve_crossings", curve_a=curve_a, curve_b=curve_b, tol=float(tol), plane=plane)

    def offset_profile(self, curves, distance: float, stations: int = 200, deflection: Optional[float] = None):
        """ProfileResult: a closed planar profile offset in its plane (distance > 0 outward), self-intersections
        trimmed, corners as arcs; deviation measured at stations."""
        return self._call("offset_profile", curves=curves, distance=float(distance), stations=int(stations),
                          deflection=deflection)

    def ruled_surface(self, curve_a, curve_b):
        """DocInfo: the ruled sheet between two curves."""
        return self._call("ruled_surface", curve_a=curve_a, curve_b=curve_b)

    def extrude_curve(self, curves, vector, solid: bool = False):
        """DocInfo: a planar profile extruded along a vector: a sheet, or a solid (closed profile, solid=True)."""
        return self._call("extrude_curve", curves=curves, vector=list(map(float, vector)), solid=bool(solid))

    def extend_sheet(self, doc: str, edge: int, distance: float):
        """DocInfo: the sheet extended past a boundary edge by distance mm, tangent-continuous."""
        return self._call("extend_sheet", doc=doc, edge=int(edge), distance=float(distance))


def _list(x):
    return np.asarray(x, float).tolist() if not isinstance(x, list) else x


class DirectBRep(BRep):
    """Runs a backend in this process. Exceptions from the backend become Fail; nothing escapes."""

    def __init__(self, backend):
        self.backend = backend

    def _call(self, op: str, **args):
        if op not in CALLS:
            return Fail("unknown call {!r}".format(op), "input", op)
        try:
            if op == "ruled":
                from .ruled import analyse  # noqa: PLC0415
                return analyse(self, args["doc"], args.get("rules") or {})
            return getattr(self.backend, op)(**args)
        except InputError as e:
            return Fail(str(e), "input", op)
        except Refused as e:
            return Fail(str(e), "refused", op)
        except Exception as e:  # noqa: BLE001 - the boundary: every kernel error becomes a typed failure
            msg = "{}: {}".format(type(e).__name__, e) if str(e) else type(e).__name__
            return Fail(msg, "kernel", op)

    def dispatch(self, op: str, args: Dict[str, Any]):
        """The worker's entry: the same as calling the method."""
        return self._call(op, **(args or {}))


def connect(mode: str = "worker", backend: str = "occ", python: Optional[str] = None,
            timeout: float = 120.0, start_timeout: float = 120.0) -> BRep:
    """A B-rep interface. mode "worker": a separate process (lithocam.brep.client.WorkerBRep), started on the first
    call. mode "direct": this process (needs the backend's package here). Unknown names raise ValueError."""
    if mode == "direct":
        return DirectBRep(load_backend(backend))
    if mode == "worker":
        from .client import WorkerBRep  # noqa: PLC0415
        return WorkerBRep(backend=backend, python=python, timeout=timeout, start_timeout=start_timeout)
    raise ValueError("mode is 'worker' or 'direct' (got {!r})".format(mode))


BACKENDS = {"occ": "lithocam.brep.occ"}


def load_backend(name: str = "occ"):
    """The backend object by name. ImportError when its kernel package is not installed here."""
    import importlib  # noqa: PLC0415
    if name not in BACKENDS:
        raise ValueError("unknown B-rep backend {!r}; known: {}".format(name, ", ".join(sorted(BACKENDS))))
    return importlib.import_module(BACKENDS[name]).Backend()


def errors_text(exc: BaseException) -> str:
    return "".join(traceback.format_exception_only(type(exc), exc)).strip()


__all__ = ["BRep", "DirectBRep", "connect", "load_backend", "CALLS", "DEFAULT_CHORD_MM", "DEFAULT_ANGLE_RAD",
           "InputError"]
