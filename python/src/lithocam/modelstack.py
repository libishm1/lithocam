# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Non-destructive model stack: a source and an ordered list of modifiers, stored as plain data and evaluated to
the triangles the rest of lithocam takes. No GUI, no new dependency (numpy, manifold3d, lithocam's own fields).

    from lithocam import modelstack as MS
    m = MS.Model.primitive("box", size="400,300,200")
    m.add("boolean", op="difference", operand=MS.Model.primitive("cylinder", radius=60, height=220,
                                                                 origin="200,150,-10").to_dict())
    m.add("cut_plane", normal="0,0,1", offset=180.0)
    res = MS.evaluate(m.to_dict())           # ModelResult: V, F, tris (n, 3, 3) mm, rows (one per step), warnings
    res.report()                             # JSON-able: units, bbox, volume, closed, per-step kernel and deviation

The data ({"version", "units", "source", "modifiers"}) is JSON. `Station.part_model` holds it; the studio and
`studio.api.Session.model()` evaluate it and set the part. Units are mm everywhere; a result is scale-checked.

Kernels. "mesh": manifold3d (Apache-2.0) and numpy; planar faces stay planar and the detected edges stay edges.
"field": a signed distance grid of the closed part at a stated cell (statue.occupancy for the sign, exact
point-to-triangle distances near the level where the grid is small enough, else distances between voxel centres),
meshed by surface nets (SdfStock.mesh). A field modifier has no default cell: the caller gives `cell` (mm) or a
`stage` of the tolerance profile (docs/TOLERANCE.md). Every lossy modifier reports its measured two-sided
deviation from its input (meshsimplify.measure). `TOOLS[id].identity` says whether face and edge identity
survives each tool. See docs/MODEL_STACK.md.

Kernel "brep" (optional): a STEP or IGES source and exact B-rep modifiers run in the B-rep worker
(lithocam.brep, docs/BREP_WORKER.md). Stack rule: B-rep modifiers first, then mesh, then field. While every enabled
step is B-rep, ModelResult.face_id holds the B-rep face id of each triangle and ModelResult.brep the recipe (for
STEP out and the ruled faces); a mesh or field step drops both.

Not here: fillet, chamfer, loft, sweep, draft (they need a B-rep kernel).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = 1
UNITS = "mm"
# plausible part sizes, mm (a scale check, not a physical constant): a result outside this is refused
DIAG_MIN_MM = 1e-3
DIAG_MAX_MM = 1e5
SMALL_FILE_DIAG_MM = 5.0           # a file part smaller than this gets a "metres?" warning
# chord tolerance of faceted primitives: the chord deflection lithocam.mesh uses for STEP tessellation
CHORD_TOL_MM = 0.05
# above this many band voxels a field uses voxel-centre distances: with the compiled distance kernel
# (_lithocam_meshopt), and without it (numpy, a few thousand points per second)
EXACT_BAND_VOXELS = 3_000_000
EXACT_BAND_VOXELS_NUMPY = 400_000


def _exact_budget() -> int:
    from . import meshsimplify
    return EXACT_BAND_VOXELS if meshsimplify.available() else EXACT_BAND_VOXELS_NUMPY


class ModelError(ValueError):
    """A model stack that cannot be evaluated or checked. The message names the step and the bad value."""


class Cancelled(Exception):
    """Evaluation stopped by the caller between two steps."""


# ---------------------------------------------------------------- tool table
Param = Tuple[str, str, str, object, str]      # key, label, kind, default, unit (as studio.catalog)


@dataclass(frozen=True)
class ToolSpec:
    id: str
    label: str
    role: str                 # "source" or "modifier"
    kernel: str               # "mesh", "field", "scan", "file"
    params: Tuple[Param, ...] = ()
    identity: str = ""        # what happens to face and edge identity
    lossy: bool = False       # the result deviates from the input surface by more than rounding
    doc: str = ""
    glyph: str = ""


_CELL = (("cell", "Cell", "float", 0.0, "mm, required unless a stage is given (no default)"),
         ("stage", "Tolerance stage", "choice:|rough|semi|finish|detail", "",
          "cell = the stage's machining tolerance T of the tolerance profile"))
_CHORD = (("chord_tol", "Chord tolerance", "float", CHORD_TOL_MM, "mm, largest sag of a facet"),)
_ORIGIN = (("origin", "Origin", "text", "0,0,0", "x,y,z mm"),)
_OUTLINE = (("outline", "Outline", "text", "", "x,y; x,y; ... mm (loops separated by |), or an SVG / DXF file"),)
_KEEP = "yes: planar faces stay planar, arrises stay detectable"

TOOLS: Dict[str, ToolSpec] = {t.id: t for t in (
    # ---- sources
    ToolSpec("box", "Box", "source", "mesh", (("size", "Size", "text", "100,100,100", "x,y,z mm"),) + _ORIGIN,
             _KEEP + " (6 planes, 12 arrises)", glyph="Bx"),
    ToolSpec("cylinder", "Cylinder", "source", "mesh",
             (("radius", "Radius", "float", 50.0, "mm"), ("height", "Height", "float", 100.0, "mm along z")) +
             _CHORD + _ORIGIN, "rims are edges; the side is facets within the chord tolerance (one smooth group)",
             glyph="Cy"),
    ToolSpec("cone", "Cone", "source", "mesh",
             (("radius_low", "Base radius", "float", 50.0, "mm"), ("radius_high", "Top radius", "float", 0.0, "mm"),
              ("height", "Height", "float", 100.0, "mm along z")) + _CHORD + _ORIGIN,
             "rims are edges; the side is facets within the chord tolerance", glyph="Co"),
    ToolSpec("sphere", "Sphere", "source", "mesh", (("radius", "Radius", "float", 50.0, "mm"),) + _CHORD + _ORIGIN,
             "no edges; facets within the chord tolerance", glyph="Sp"),
    ToolSpec("wedge", "Wedge", "source", "mesh",
             (("size", "Size", "text", "100,100,100", "x,y,z mm"),
              ("x_top", "Top length", "float", 0.0, "mm of the top face along x (0 = a sharp ridge)")) + _ORIGIN,
             _KEEP, glyph="We"),
    ToolSpec("extrude", "Extrude outline", "source", "mesh",
             _OUTLINE + (("height", "Height", "float", 50.0, "mm along z"),) + _ORIGIN,
             _KEEP + "; a curved outline is its polyline", glyph="Ex"),
    ToolSpec("revolve", "Revolve outline", "source", "mesh",
             _OUTLINE + (("angle", "Angle", "float", 360.0, "deg about z; the outline is x (radius), y (height)"),) +
             _CHORD + _ORIGIN, "end rims are edges; the swept faces are facets within the chord tolerance",
             glyph="Rv"),
    ToolSpec("file", "Part file", "source", "file",
             (("path", "File", "text", "", "STL (mm, z up) or a height-field .npz"),
              ("stride", "Height-field stride", "int", 1, "")), "as the file", glyph="Fi"),
    ToolSpec("scan_mesh", "Scan: mesh", "source", "scan",
             (("path", "File", "text", "", "STL, OBJ, PLY with faces, GLB; mm"),), "as the scan (may be open)",
             glyph="Sm"),
    ToolSpec("scan_cloud", "Scan: point cloud", "source", "scan",
             (("path", "File", "text", "", "PLY points, E57, LAS, XYZ, PTS, CSV, TXT; mm (E57 metres become mm)"),
              ("method", "Solid from points", "choice:|pat|closing", "",
               "required. pat: signed distance of the points (lithocam.pointsdf); closing: voxel occupancy"),
              ("voxel", "Downsample voxel", "float", 0.0, "mm (0 = keep all points)"),
              ("floor_z", "Floor height", "text", "", "mm; closes a block scanned from above (empty = none)"),
              ("clean", "Remove outliers", "bool", True, "scanblank.clean defaults")) + _CELL,
             "no: a surface-nets mesh at the cell", True, glyph="Sc"),
    ToolSpec("step", "STEP file (exact B-rep)", "source", "brep",
             (("path", "File", "text", "", "STEP (.step, .stp) or IGES (.iges, .igs), mm"),) + _CHORD,
             "exact faces in the B-rep worker; each triangle keeps its B-rep face id (lithocam.brep)", glyph="St"),
    ToolSpec("brep_revolve", "Revolve profile (exact)", "source", "brep",
             (("profile", "Profile", "json", "", "2D segments in the xz plane (x = radius): [{line|arc|spline: "
               "[[x, z], ...]}] or 'x,z; x,z; ...'"),
              ("angle", "Angle", "float", 360.0, "deg about z")) + _CHORD,
             "exact B-rep faces of revolution; each face's parent is the profile segment", glyph="Rx"),
    ToolSpec("brep_extrude", "Extrude profile (exact)", "source", "brep",
             (("profile", "Profile", "json", "", "2D segments [{line|arc|spline: [[a, b], ...]}] or 'a,b; a,b; ...'"),
              ("plane", "Profile plane", "choice:xy|xz|yz", "xy", "xy: along +z; xz: along -y; yz: along +x"),
              ("depth", "Depth", "float", 0.0, "mm, required")) + _CHORD,
             "exact planes and swept faces", glyph="Xe"),
    ToolSpec("brep_sweep", "Sweep profile along a path (exact)", "source", "brep",
             (("profile", "Profile", "json", "", "2D segments, placed across the path where it starts"),
              ("path", "Path", "json", "", "curve records (lithocam.brep) or 'x,y,z; x,y,z; ...'"),
              ("frenet", "Frenet frame", "bool", True, "the profile turns with the path")) + _CHORD,
             "exact swept faces; each face's parent is the profile segment", glyph="Sw"),
    ToolSpec("brep_loft", "Loft through sections (exact)", "source", "brep",
             (("sections", "Sections", "json", "", "[{z: mm, profile: 2D segments in xy}, ...] (two or more)"),
              ("ruled", "Straight between sections", "bool", False, "")) + _CHORD,
             "exact lofted faces", glyph="Lf"),
    # ---- B-rep modifiers (lithocam.brep worker): only directly after a B-rep source or another B-rep modifier
    ToolSpec("brep_transform", "Transform (exact)", "modifier", "brep",
             (("translate", "Move", "text", "0,0,0", "x,y,z mm"),
              ("rotate", "Rotate", "text", "0,0,0", "roll,pitch,yaw deg about the origin (x, then y, then z)"),
              ("scale", "Scale", "text", "1", "one factor > 0 (uniform only)"),
              ("to_table", "Drop to the table", "bool", False, "after the above, lowest point to z = 0")),
             "yes, exact: the B-rep is moved; faces keep their ids", glyph="Tx"),
    ToolSpec("brep_cut_plane", "Cut by plane (exact)", "modifier", "brep",
             (("normal", "Plane normal", "text", "0,0,1", "the kept side is against the normal"),
              ("offset", "Plane offset", "float", 0.0, "mm along the normal")),
             "exact: the cut face is a new B-rep plane; face ids are numbered again", glyph="Cx"),
    ToolSpec("brep_fillet", "Fillet (exact)", "modifier", "brep",
             (("radius", "Radius", "float", 0.0, "mm, required"),
              ("edges", "Edges", "text", "convex", "ids 1,2,3 or all, convex, concave, face:F, face:F:convex")),
             "exact: fillet faces are new, generated from their edges; neighbours are modified", glyph="Fl"),
    ToolSpec("brep_chamfer", "Chamfer (exact)", "modifier", "brep",
             (("distance", "Distance", "float", 0.0, "mm, required"),
              ("edges", "Edges", "text", "convex", "ids 1,2,3 or all, convex, concave, face:F, face:F:convex")),
             "exact: chamfer faces are new planes or ruled faces", glyph="Ch"),
    ToolSpec("brep_draft", "Draft faces (exact)", "modifier", "brep",
             (("faces", "Faces", "text", "side:0,0,1", "ids 1,2 or kind:K, normal:x,y,z[:deg], side:x,y,z[:deg]"),
              ("angle", "Angle", "float", 0.0, "deg, required; positive narrows the body along the pull"),
              ("pull", "Pull direction", "text", "0,0,1", ""),
              ("neutral", "Neutral plane point", "text", "0,0,0", "x,y,z mm; the plane is normal to the pull")),
             "exact: drafted faces are modified (planes stay planes)", glyph="Dr"),
    ToolSpec("brep_shell", "Shell (exact)", "modifier", "brep",
             (("thickness", "Wall", "float", 0.0, "mm, required"),
              ("open_faces", "Open faces", "text", "", "face selector; empty: a closed hollow"),
              ("outward", "Outward", "bool", False, "the wall grows outward")),
             "exact offset faces", glyph="Sx"),
    ToolSpec("brep_thicken", "Thicken a sheet (exact)", "modifier", "brep",
             (("thickness", "Thickness", "float", 0.0, "mm, required; negative: the other side"),),
             "exact offset faces", glyph="Tk"),
    ToolSpec("brep_boolean", "Boolean (exact)", "modifier", "brep",
             (("op", "Operation", "choice:union|difference|intersection", "union", ""),
              ("operand", "Second body", "model", None, "a B-rep model: B-rep source and B-rep modifiers")),
             "exact; the result passes the kernel's validity check or the step is refused", glyph="Xb"),
    # ---- mesh modifiers
    ToolSpec("transform", "Transform", "modifier", "mesh",
             (("translate", "Move", "text", "0,0,0", "x,y,z mm"),
              ("rotate", "Rotate", "text", "0,0,0", "roll,pitch,yaw deg about the origin (x, then y, then z)"),
              ("scale", "Scale", "text", "1", "one factor or x,y,z (> 0)"),
              ("to_table", "Drop to the table", "bool", False, "after the above, lowest point to z = 0")),
             "yes, exact (a non-uniform scale changes angles)", glyph="Tr"),
    ToolSpec("mirror", "Mirror", "modifier", "mesh",
             (("normal", "Plane normal", "text", "1,0,0", ""), ("offset", "Plane offset", "float", 0.0, "mm along the normal"),
              ("keep", "Keep the original", "bool", False, "union of both halves (closed parts)")),
             "yes, exact", glyph="Mi"),
    ToolSpec("array_linear", "Array: linear", "modifier", "mesh",
             (("count", "Count", "int", 2, ""), ("step", "Step", "text", "100,0,0", "x,y,z mm between copies")),
             "yes; copies that overlap are merged", glyph="Al"),
    ToolSpec("array_polar", "Array: polar", "modifier", "mesh",
             (("count", "Count", "int", 4, ""), ("angle", "Total angle", "float", 360.0, "deg"),
              ("axis", "Axis", "text", "0,0,1", ""), ("centre", "Centre", "text", "0,0,0", "x,y,z mm")),
             "yes; copies that overlap are merged", glyph="Ap"),
    ToolSpec("boolean", "Boolean", "modifier", "mesh",
             (("op", "Operation", "choice:union|difference|intersection", "union", ""),
              ("operand", "Second body", "model", None, "a model: {source, modifiers}")),
             "untouched faces keep their planes; the intersection edges are new exact edges", glyph="Bo"),
    ToolSpec("cut_plane", "Cut by plane", "modifier", "mesh",
             (("normal", "Plane normal", "text", "0,0,1", "the kept side is against the normal"),
              ("offset", "Plane offset", "float", 0.0, "mm along the normal")),
             "yes; the cut face of a closed part is one exact plane (an open mesh is clipped, not capped)",
             glyph="Cp"),
    ToolSpec("crop_box", "Crop by box", "modifier", "mesh",
             (("lo", "Low corner", "text", "0,0,0", "x,y,z mm"), ("hi", "High corner", "text", "100,100,100", "x,y,z mm")),
             "yes; cut faces of a closed part are exact planes (an open mesh is clipped, not capped)", glyph="Cb"),
    ToolSpec("simplify", "Simplify", "modifier", "mesh",
             (("max_dev", "Largest deviation", "float", 0.0, "mm, required"),
              ("crease_deg", "Keep creases above", "float", 30.0, "deg; those edges are locked")),
             "creases above the angle stay; smooth areas are re-triangulated", True, glyph="Si"),
    ToolSpec("fill_holes", "Fill holes", "modifier", "mesh",
             (("planar_tol", "Planar loop tolerance", "float", 0.35, "relative; flatter loops are ear-clipped"),),
             "yes; each hole gets cap faces (a new face group)", glyph="Fh"),
    ToolSpec("subdivide", "Subdivide", "modifier", "mesh",
             (("n", "Splits per edge", "int", 2, ""), ("max_edge", "Or: longest edge", "float", 0.0, "mm (0 = use n)")),
             "yes: the same surface with more triangles", glyph="Sd"),
    ToolSpec("smooth", "Smooth", "modifier", "mesh",
             (("sharp_deg", "Keep creases above", "float", 60.0, "deg"), ("smoothness", "Crease smoothness", "float", 0.0, "0 = sharp .. 1"),
              ("n", "Splits per edge", "int", 3, "")),
             "no: faces between kept creases become curved; kept creases stay", True, glyph="Sh"),
    # ---- field modifiers
    ToolSpec("offset", "Offset", "modifier", "field",
             (("distance", "Distance", "float", 0.0, "mm, + outward, - inward"),) + _CELL,
             "no: creases are rounded by about a cell (outward offsets round convex edges by the distance)", True,
             glyph="Of"),
    ToolSpec("shell", "Shell", "modifier", "field",
             (("thickness", "Wall thickness", "float", 0.0, "mm, inward from the surface"),) + _CELL,
             "outer surface re-meshed at the cell; an inner cavity is added", True, glyph="Sl"),
    ToolSpec("closing", "Closing", "modifier", "field",
             (("radius", "Radius", "float", 0.0, "mm; fills gaps and concave corners a ball of this radius cannot enter"),) + _CELL,
             "no: re-meshed at the cell", True, glyph="Cl"),
    ToolSpec("opening", "Opening", "modifier", "field",
             (("radius", "Radius", "float", 0.0, "mm; removes spikes and convex corners sharper than this radius"),) + _CELL,
             "no: re-meshed at the cell", True, glyph="Op"),
    ToolSpec("smooth_union", "Smooth union", "modifier", "field",
             (("operand", "Second body", "model", None, "a model: {source, modifiers}"),
              ("radius", "Blend distance", "float", 0.0, "mm")) + _CELL,
             "no: re-meshed at the cell", True, glyph="Su"),
    ToolSpec("machinable", "Machinable closing", "modifier", "field",
             (("radius", "Tool radius", "float", 0.0, "mm"), ("smooth", "Smoothing passes", "int", 3, "")) + _CELL,
             "keeps the original triangles wherever nothing was added (statue.machinable)", True, glyph="Mc"),
    ToolSpec("relief", "Relief from a height image", "modifier", "mesh",
             (("image", "Height image", "text", "", "PNG / JPG (white = high) or .npy array"),
              ("depth", "Relief height", "float", 0.0, "mm at white, required"),
              ("region", "Region", "text", "", "xmin,ymin,xmax,ymax mm on the flat top (empty = the whole top)"),
              ("max_edge", "Mesh spacing", "float", 0.0, "mm, required: the top is refined to this edge length"),
              ("top_deg", "Flat top within", "float", 1.0, "deg of +z")),
             "no on the top face (displaced); the other faces keep theirs", True, glyph="Re"),
    # ---- scan cleanup that changes no geometry
    ToolSpec("segment", "Segment into face groups", "modifier", "scan",
             (("method", "Method", "choice:crease|vsa|roughness", "crease", "lithocam.meshsegment"),
              ("k", "Proxies (vsa)", "int", 0, "0 = by tolerance"),
              ("min_area_frac", "Smallest group (roughness)", "float", 0.005, "share of the area"),
              ("min_rough_frac", "Smallest rough part (roughness)", "float", 0.01, "share of the area")),
             "no geometry change; the report lists the groups (sawn / rough faces of a block)", glyph="Sg"),
)}


def tools(role: Optional[str] = None) -> List[Dict[str, object]]:
    """The tool table as plain data: id, label, role, kernel, identity, lossy, params."""
    return [{"id": t.id, "label": t.label, "role": t.role, "kernel": t.kernel, "identity": t.identity,
             "lossy": t.lossy, "doc": t.doc,
             "params": [{"key": k, "label": lab, "type": ty, "default": d, "unit": u} for k, lab, ty, d, u in t.params]}
            for t in TOOLS.values() if role is None or t.role == role]


def _spec(kind: str, role: str) -> ToolSpec:
    t = TOOLS.get(kind)
    if t is None or t.role != role:
        raise ModelError("unknown {} '{}'. Valid: {}".format(role, kind, ", ".join(
            k for k, v in TOOLS.items() if v.role == role)))
    return t


def check_params(kind: str, role: str, params: Dict[str, object], partial: bool = False) -> Dict[str, object]:
    """Typed parameters of a tool; unknown keys and wrong types raise ModelError. Missing keys get the default
    unless `partial`."""
    spec = _spec(kind, role)
    known = {k: (ty, d) for k, _, ty, d, _ in spec.params}
    out: Dict[str, object] = {} if partial else {k: copy.deepcopy(d) for k, (_, d) in known.items()}
    for k, v in (params or {}).items():
        if k not in known:
            raise ModelError("{} '{}' has no parameter '{}'. Parameters: {}".format(role, kind, k, ", ".join(known)))
        ty = known[k][0]
        if ty == "float":
            if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)) or \
                    not math.isfinite(float(v)):
                raise ModelError("{}.{} must be a finite number (got {!r})".format(kind, k, v))
            v = float(v)
        elif ty == "int":
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer)) or int(v) != v:
                raise ModelError("{}.{} must be an integer (got {!r})".format(kind, k, v))
            v = int(v)
        elif ty == "bool":
            if not isinstance(v, bool):
                raise ModelError("{}.{} must be true or false (got {!r})".format(kind, k, v))
        elif ty.startswith("choice:"):
            ch = ty[7:].split("|")
            if v not in ch:
                raise ModelError("{}.{} must be one of {} (got {!r})".format(kind, k, ", ".join(c or "''" for c in ch), v))
        elif ty == "json":                       # structured data (B-rep profiles, paths): a list, a dict or text
            if isinstance(v, str) and v.strip()[:1] in ("[", "{"):
                try:
                    v = json.loads(v)
                except ValueError as e:
                    raise ModelError("{}.{} is not valid JSON: {}".format(kind, k, e)) from None
            elif not isinstance(v, (str, list, dict)):
                raise ModelError("{}.{} must be text, a list or a dict (got {!r})".format(kind, k, v))
            v = copy.deepcopy(v)
        elif ty == "model":
            if isinstance(v, Model):
                v = v.to_dict()
            if isinstance(v, str) and v.strip():
                try:
                    v = json.loads(v)
                except ValueError as e:
                    raise ModelError("{}.{} is not valid JSON: {}".format(kind, k, e)) from None
            if v in ("", None):
                v = None
            elif not (isinstance(v, dict) and "source" in v):
                raise ModelError("{}.{} must be a model {{source, modifiers}}".format(kind, k))
            else:
                v = validate(v)
        else:
            if isinstance(v, (list, tuple, np.ndarray)):
                v = ",".join("{:g}".format(float(x)) for x in np.asarray(v, float).reshape(-1))
            v = str(v)
        out[k] = v
    return out


def validate(model: Dict[str, object]) -> Dict[str, object]:
    """A checked deep copy of a model dict (ModelError names what is wrong)."""
    if not isinstance(model, dict) or "source" not in model:
        raise ModelError("a model is {source: {kind, params}, modifiers: [...]}")
    if model.get("version", VERSION) != VERSION:
        raise ModelError("unknown model version {}".format(model.get("version")))
    if model.get("units", UNITS) != UNITS:
        raise ModelError("model units must be mm (got {!r})".format(model.get("units")))
    src = model["source"]
    if not isinstance(src, dict) or "kind" not in src:
        raise ModelError("model source needs a kind")
    out = {"version": VERSION, "units": UNITS,
           "source": {"kind": src["kind"], "params": check_params(src["kind"], "source", src.get("params") or {})},
           "modifiers": []}
    for i, m in enumerate(model.get("modifiers") or []):
        if not isinstance(m, dict) or "kind" not in m:
            raise ModelError("modifier {} needs a kind".format(i + 1))
        out["modifiers"].append({"kind": m["kind"],
                                 "params": check_params(m["kind"], "modifier", m.get("params") or {}),
                                 "enabled": bool(m.get("enabled", True)), "label": str(m.get("label", ""))})
    return out


class Model:
    """Builder of a model dict. `to_dict()` is what a station stores."""

    def __init__(self, data: Optional[Dict[str, object]] = None):
        self.data = validate(data) if data is not None else None

    @staticmethod
    def primitive(kind: str, **params) -> "Model":
        return Model({"source": {"kind": kind, "params": params}, "modifiers": []})

    source = primitive

    def add(self, kind: str, at: Optional[int] = None, label: str = "", enabled: bool = True, **params) -> int:
        m = {"kind": kind, "params": check_params(kind, "modifier", params), "enabled": bool(enabled),
             "label": str(label)}
        mods = self.data["modifiers"]
        if at is None:
            mods.append(m)
            return len(mods) - 1
        if not 0 <= at <= len(mods):
            raise ModelError("at={} is outside 0..{}".format(at, len(mods)))
        mods.insert(at, m)
        return at

    def set(self, index: int, **params):
        m = self.data["modifiers"][self._i(index)]
        m["params"].update(check_params(m["kind"], "modifier", params, partial=True))

    def set_source(self, **params):
        s = self.data["source"]
        s["params"].update(check_params(s["kind"], "source", params, partial=True))

    def remove(self, index: int):
        del self.data["modifiers"][self._i(index)]

    def move(self, index: int, to: int):
        mods = self.data["modifiers"]
        m = mods.pop(self._i(index))
        mods.insert(max(0, min(int(to), len(mods))), m)

    def enable(self, index: int, on: bool = True):
        self.data["modifiers"][self._i(index)]["enabled"] = bool(on)

    def list(self) -> List[Dict[str, object]]:
        return [dict(m, index=i, kernel=TOOLS[m["kind"]].kernel) for i, m in enumerate(self.data["modifiers"])]

    def to_dict(self) -> Dict[str, object]:
        return copy.deepcopy(self.data)

    def _i(self, index: int) -> int:
        n = len(self.data["modifiers"])
        if not -n <= index < n:
            raise ModelError("modifier index {} is outside 0..{}".format(index, n - 1))
        return index % n


# ---------------------------------------------------------------- small helpers
def _vec(text, n: int, what: str) -> np.ndarray:
    try:
        v = [float(s) for s in str(text).replace(";", ",").split(",") if s.strip()]
    except ValueError:
        raise ModelError("{} must be {} numbers (got {!r})".format(what, n, text)) from None
    if len(v) != n or not all(math.isfinite(x) for x in v):
        raise ModelError("{} must be {} finite numbers (got {!r})".format(what, n, text))
    return np.array(v, float)


def _unit(v, what: str) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not n > 0:
        raise ModelError("{} must be a non-zero vector".format(what))
    return np.asarray(v, float) / n


def _pos(v: float, what: str) -> float:
    if not (v > 0 and math.isfinite(v)):
        raise ModelError("{} must be > 0 (got {!r})".format(what, v))
    return float(v)


def weld(tris, tol_rel: float = 1e-9) -> Tuple[np.ndarray, np.ndarray]:
    """(V, F) of a triangle soup; corners closer than tol_rel x diagonal become one vertex; collapsed faces go."""
    P = np.asarray(tris, float).reshape(-1, 3)
    if not len(P):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    lo = P.min(0)
    q = max(float(np.linalg.norm(np.ptp(P, axis=0))) * tol_rel, 1e-12)
    K = np.round((P - lo) / q).astype(np.int64)
    _, first, inv = np.unique(K, axis=0, return_index=True, return_inverse=True)
    F = np.asarray(inv).reshape(-1, 3).astype(np.int64)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    return P[first], F


def _mf():
    try:
        import manifold3d as mf
    except ImportError:
        raise ModelError("the mesh kernel needs manifold3d (pip install manifold3d)") from None
    return mf


def _to_mf(V, F, what: str):
    """Manifold of a closed oriented mesh (float64 when the binding has Mesh64). ModelError when it is not one."""
    mf = _mf()
    V = np.ascontiguousarray(V, float)
    F = np.ascontiguousarray(F)
    if hasattr(mf, "Mesh64"):
        m = mf.Manifold(mf.Mesh64(vert_properties=V, tri_verts=F.astype(np.uint64)))
    else:
        m = mf.Manifold(mf.Mesh(vert_properties=V.astype(np.float32), tri_verts=F.astype(np.uint32)))
    if m.status().name != "NoError":
        raise ModelError("{}: the mesh is not a closed manifold ({}); close it first (fill_holes), or use a field "
                         "modifier on a scan".format(what, m.status().name))
    return m


def _from_mf(m, what: str) -> Tuple[np.ndarray, np.ndarray]:
    if m.is_empty():
        raise ModelError("{}: the result is empty".format(what))
    me = m.to_mesh64() if hasattr(m, "to_mesh64") else m.to_mesh()
    return np.asarray(me.vert_properties, float)[:, :3].copy(), np.asarray(me.tri_verts, np.int64).copy()


def is_closed(V, F) -> bool:
    """Every edge on exactly two faces, in opposite directions."""
    F = np.asarray(F, np.int64)
    if not len(F):
        return False
    h = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n = int(F.max()) + 1
    fwd = h[:, 0] * n + h[:, 1]
    bwd = h[:, 1] * n + h[:, 0]
    u, c = np.unique(fwd, return_counts=True)
    return bool(np.all(c == 1) and np.array_equal(u, np.unique(bwd)))


def edge_report(F) -> Dict[str, int]:
    """Why a mesh is not closed: edges on one face only (a hole) and edges on more than two faces (non-manifold)."""
    F = np.asarray(F, np.int64)
    if not len(F):
        return {"boundary_edges": 0, "nonmanifold_edges": 0}
    h = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n = int(F.max()) + 1
    _, cu = np.unique(np.minimum(h[:, 0], h[:, 1]) * n + np.maximum(h[:, 0], h[:, 1]), return_counts=True)
    return {"boundary_edges": int((cu == 1).sum()), "nonmanifold_edges": int((cu > 2).sum())}


def fill_checkerboards(g: np.ndarray, eps: float, rounds: int = 12) -> Tuple[np.ndarray, int]:
    """Surface nets put one vertex in a grid cell and one quad on every grid edge whose ends differ in sign. A grid
    face whose four corners alternate in sign (inside, outside, inside, outside) has four such edges, so four quads
    share the mesh edge that crosses it: a non-manifold edge. This sets the two outside corners of every such face
    to -eps (a fill of less than one cell, on the material side) until none is left. Returns (grid, corners
    changed)."""
    g = np.array(g, dtype=float, copy=True)
    changed = 0
    for _ in range(int(rounds)):
        hit = np.zeros(g.shape, bool)
        for ax in range(3):
            a, b = [k for k in range(3) if k != ax]

            def sl(da, db):
                idx = [slice(None)] * 3
                idx[a] = slice(da, g.shape[a] - 1 + da)
                idx[b] = slice(db, g.shape[b] - 1 + db)
                return tuple(idx)
            n00, n10, n01, n11 = (g[sl(0, 0)] < 0, g[sl(1, 0)] < 0, g[sl(0, 1)] < 0, g[sl(1, 1)] < 0)
            c1 = n00 & n11 & ~n10 & ~n01            # the diagonal 00-11 is inside: fill 10 and 01
            c2 = n10 & n01 & ~n00 & ~n11            # the diagonal 10-01 is inside: fill 00 and 11
            hit[sl(1, 0)] |= c1
            hit[sl(0, 1)] |= c1
            hit[sl(0, 0)] |= c2
            hit[sl(1, 1)] |= c2
        n = int(hit.sum())
        if not n:
            break
        g[hit] = -abs(float(eps))
        changed += n
    return g, changed


def _segments(radius: float, chord_tol: float) -> int:
    """Circle segments (a multiple of 4) so the sag of a facet is at most chord_tol."""
    _pos(radius, "radius")
    _pos(chord_tol, "chord_tol")
    if chord_tol >= radius:
        return 8
    n = math.pi / math.acos(1.0 - chord_tol / radius)
    return int(min(max(8, 4 * math.ceil(n / 4.0)), 4096))


def parse_outline(text: str, base_dir: str = "") -> List[np.ndarray]:
    """Loops (k, 2) mm from 'x,y; x,y; ... | x,y; ...' or from an SVG / DXF file (lithocam.drawing readers; closed
    paths only)."""
    t = str(text or "").strip()
    if not t:
        raise ModelError("the outline is empty: give x,y; x,y; ... or an SVG / DXF file")
    if t.lower().endswith((".svg", ".dxf")):
        p = Path(t)
        if not p.is_absolute() and base_dir:
            p = Path(base_dir) / p
        if not p.exists():
            raise ModelError("outline file not found: {}".format(p))
        from .drawing import dxf, svg
        d = svg.read_svg(p) if p.suffix.lower() == ".svg" else dxf.read_dxf(p)
        loops = []
        for q in d.paths:
            q = np.asarray(q, float).reshape(-1, 2)
            if len(q) >= 4 and np.linalg.norm(q[0] - q[-1]) <= 1e-6 * max(float(np.ptp(q, axis=0).max()), 1e-9):
                loops.append(q[:-1])
        if not loops:
            raise ModelError("outline file {} has no closed path".format(p.name))
        return loops
    loops = []
    for part in t.split("|"):
        pts = [s for s in part.split(";") if s.strip()]
        try:
            q = np.array([[float(v) for v in s.split(",")] for s in pts], float)
        except ValueError:
            raise ModelError("outline: cannot read numbers in {!r}".format(part.strip()[:60])) from None
        if q.ndim != 2 or q.shape[1] != 2 or len(q) < 3:
            raise ModelError("outline: each loop needs at least 3 points 'x,y' (got {!r})".format(part.strip()[:60]))
        loops.append(q)
    return loops


def _cross_section(loops: List[np.ndarray], what: str):
    mf = _mf()
    cs = mf.CrossSection([np.ascontiguousarray(q, float) for q in loops], mf.FillRule.EvenOdd)
    if cs.is_empty() or not cs.area() > 0:
        raise ModelError("{}: the outline encloses no area".format(what))
    return cs


def rpy_matrix(rpy_deg) -> np.ndarray:
    r, p, y = np.radians(np.asarray(rpy_deg, float))
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    a = _unit(axis, "axis")
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def clip_plane(V, F, normal, offset: float) -> Tuple[np.ndarray, np.ndarray]:
    """Triangles of an open or closed mesh on the side normal . x <= offset; crossing triangles are split on the
    plane. No cap is added."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    n = _unit(normal, "plane normal")
    s = V @ n - float(offset)
    eps = 1e-9 * max(float(np.linalg.norm(np.ptp(V, axis=0))), 1e-12)
    s = np.where(np.abs(s) <= eps, 0.0, s)
    inside = s <= 0
    k = inside[F].sum(1)
    out = [V[F[k == 3]]]
    for cnt in (1, 2):
        T = F[k == cnt]
        if not len(T):
            continue
        # rotate each triangle so the odd vertex is first (the one inside when cnt == 1, outside when cnt == 2)
        odd = inside[T] if cnt == 1 else ~inside[T]
        r = np.argmax(odd, axis=1)
        T = np.stack([T[np.arange(len(T)), (r + j) % 3] for j in range(3)], 1)
        a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        sa, sb, sc_ = s[T[:, 0]], s[T[:, 1]], s[T[:, 2]]
        ab = a + (b - a) * (sa / (sa - sb))[:, None]
        ac = a + (c - a) * (sa / (sa - sc_))[:, None]
        if cnt == 1:
            out.append(np.stack([a, ab, ac], 1))
        else:
            out.append(np.stack([ab, b, c], 1))
            out.append(np.stack([ab, c, ac], 1))
    return weld(np.concatenate(out))


# ---------------------------------------------------------------- fields
def resolve_cell(params: Dict[str, object], profile=None, what: str = "") -> Tuple[float, str]:
    """The cell (mm) of a field step: its `cell`, else the machining tolerance T of its `stage` in the tolerance
    profile (studio.tolerance; the suggested profile when none is given). Neither: ModelError (no default)."""
    c = float(params.get("cell") or 0.0)
    if c > 0:
        return c, "cell given by the caller"
    stage = str(params.get("stage") or "")
    if stage:
        from .studio.tolerance import ToleranceProfile
        prof = profile if profile is not None else ToleranceProfile.suggested()
        if isinstance(prof, dict):
            prof = ToleranceProfile.from_dict(prof)
        T = prof.derive(stage)["T_mm"]
        if not T or T <= 0:
            raise ModelError("{}: the tolerance profile '{}' states no machining tolerance for stage '{}'".format(
                what, prof.name, stage))
        return float(T), "stage {} of the tolerance profile '{}' (T = {:g} mm)".format(stage, prof.name, T)
    raise ModelError("{}: give cell (mm) or a tolerance stage (rough, semi, finish, detail); there is no default "
                     "cell".format(what))


class FieldGrid:
    """Signed distance of a closed mesh at the grid points origin + index * cell (negative inside)."""

    def __init__(self, V, F, cell: float, reach: float, levels: Sequence[float] = (0.0,), what: str = "field",
                 lo=None, hi=None):
        from . import finestock, meshsimplify
        from .statue import Field, occupancy
        V = np.asarray(V, float)
        F = np.asarray(F, np.int64)
        if not is_closed(V, F):
            raise ModelError("{}: a field modifier needs a closed mesh (fill_holes first)".format(what))
        self.cell = cell = _pos(cell, what + " cell")
        m = float(reach) + 4.0 * cell
        blo = (V.min(0) if lo is None else np.minimum(V.min(0), lo)) - m
        bhi = (V.max(0) if hi is None else np.maximum(V.max(0), hi)) + m
        shape = tuple(int(math.ceil((bhi[k] - blo[k]) / cell)) + 1 for k in range(3))
        n = int(np.prod(shape, dtype=np.int64))
        if n > finestock.max_voxels():
            raise ModelError("{}: a {:g} mm cell over this part needs {:.3g} voxels, above the cap of {:.3g} "
                             "(lithocam.finestock); use a larger cell or crop the part".format(
                                 what, cell, n, finestock.max_voxels()))
        self.origin, self.shape = blo, shape
        occ = occupancy(V, F, blo, cell, shape)
        if not occ.any():
            raise ModelError("{}: no voxel centre is inside the part at a {:g} mm cell; the cell is too coarse".format(
                what, cell))
        # distances are needed as far as the deepest level asked for (inward as well as outward), plus a margin
        md = max([abs(float(lv)) for lv in levels] + [float(reach), 0.0]) + 4.0 * cell
        d_out = Field(occ, blo, cell, md).d.astype(float)
        d_in = Field(~occ, blo, cell, md).d.astype(float)
        sd = np.where(occ, -(d_in - 0.5 * cell), d_out - 0.5 * cell)
        # exact distances where the wanted levels pass (the sign stays the parity sign)
        near = np.zeros(shape, bool)
        for lv in levels:
            near |= np.abs(sd - float(lv)) <= 2.5 * cell
        self.distance = "voxel centres (about half a cell)"
        if int(near.sum()) <= _exact_budget():
            idx = np.nonzero(near)
            Q = blo + cell * np.stack(idx, 1).astype(float)
            d, _, _ = meshsimplify.closest(V, F, Q)
            sd[idx] = np.where(occ[idx], -d, d)
            self.distance = "exact point-to-triangle within 2.5 cells of the level"
        self.sd, self.occ, self.reach = sd, occ, md

    def redistance(self, inside: np.ndarray) -> np.ndarray:
        """Signed distance (voxel centres, +-half a cell) of a voxel set on this grid."""
        from .statue import Field
        d_out = Field(inside, self.origin, self.cell, self.reach).d.astype(float)
        d_in = Field(~inside, self.origin, self.cell, self.reach).d.astype(float)
        return np.where(inside, -(d_in - 0.5 * self.cell), d_out - 0.5 * self.cell)

    def sample_mesh(self, V, F) -> np.ndarray:
        """Signed distance of another closed mesh on this grid (voxel centres; exact near its surface when small)."""
        from . import meshsimplify
        from .statue import Field, occupancy
        occ = occupancy(V, F, self.origin, self.cell, self.shape)
        sd = self.redistance(occ)
        near = np.abs(sd) <= 2.5 * self.cell
        if int(near.sum()) <= _exact_budget():
            idx = np.nonzero(near)
            Q = self.origin + self.cell * np.stack(idx, 1).astype(float)
            d, _, _ = meshsimplify.closest(np.asarray(V, float), np.asarray(F, np.int64), Q)
            sd[idx] = np.where(occ[idx], -d, d)
        return sd

    def mesh(self, g: np.ndarray, what: str) -> Tuple[np.ndarray, np.ndarray]:
        from .sdfstock import SdfStock
        b = 3.0 * self.cell
        if not (g < 0).any():
            raise ModelError("{}: nothing is left of the part at a {:g} mm cell".format(what, self.cell))
        edge = np.concatenate([g[0].ravel(), g[-1].ravel(), g[:, 0].ravel(), g[:, -1].ravel(), g[:, :, 0].ravel(),
                               g[:, :, -1].ravel()])
        if (edge < 0).any():
            raise ModelError("{}: the result reaches the edge of the field grid (internal: reach too small)".format(
                what))
        g, self.filled = fill_checkerboards(g, 1e-3 * self.cell)       # keeps the surface-nets mesh edge-manifold
        V, F = SdfStock(np.clip(g, -b, b), self.origin, self.cell).mesh()
        V, F = np.asarray(V, float), np.asarray(F, np.int64)
        if not len(F):
            raise ModelError("{}: the field gave no surface".format(what))
        from .meshfix import signed_volume
        if signed_volume(V, F) < 0:
            F = F[:, [0, 2, 1]]
        return V, F


def _deviation(V0, F0, V1, F1, cell: Optional[float] = None) -> Dict[str, object]:
    """Measured two-sided deviation of the result from the step's input (meshsimplify.measure), mm."""
    from . import meshsimplify
    diag = float(np.linalg.norm(np.ptp(V0, axis=0)))
    sp = max(diag / 200.0, (cell or 0.0) / 2.0)
    # sample points per direction: fewer without the compiled distance kernel (about 2,000 points per second)
    n = 20000 if meshsimplify.available() else 3000
    d = meshsimplify.measure(V0, F0, V1, F1, spacing=sp, samples=n)
    out = {"forward_max_mm": round(d.forward_max_mm, 6), "backward_max_mm": round(d.backward_max_mm, 6),
           "forward_rms_mm": round(d.forward_rms_mm, 6), "backward_rms_mm": round(d.backward_rms_mm, 6),
           "max_mm": round(d.max_mm, 6), "cover_mm": round(d.cover_mm, 6), "samples": list(d.samples)}
    for k in ("inside_mm", "outside_mm"):
        v = getattr(d, k)
        out[k] = None if v != v else round(float(v), 6)
    return out


def _level_error(V0, F0, V1, level: float) -> Dict[str, float]:
    """How far the result's vertices are from the exact offset surface: their distance to the input minus |level|."""
    from . import meshsimplify
    cap = 20000 if meshsimplify.available() else 4000
    P = V1 if len(V1) <= cap else V1[np.linspace(0, len(V1) - 1, cap).astype(np.int64)]
    d, _, _ = meshsimplify.closest(np.asarray(V0, float), np.asarray(F0, np.int64), P)
    e = d - abs(float(level))
    return {"offset_error_max_mm": round(float(np.abs(e).max()), 6), "offset_error_rms_mm":
            round(float(np.sqrt(np.mean(e * e))), 6), "offset_error_low_mm": round(float(e.min()), 6),
            "offset_error_high_mm": round(float(e.max()), 6)}


# ---------------------------------------------------------------- evaluation
@dataclass
class ModelResult:
    V: np.ndarray
    F: np.ndarray
    rows: List[Dict[str, object]]
    warnings: List[str] = field(default_factory=list)
    key: str = ""
    segments: Optional[object] = None      # meshsegment.Segmentation of the last `segment` step
    face_id: Optional[np.ndarray] = None   # B-rep face id per triangle while every step is B-rep (kernel "brep")
    brep: Optional[Dict[str, object]] = None   # lithocam.brep.stack state of the last step when it is B-rep

    @property
    def tris(self) -> np.ndarray:
        return np.ascontiguousarray(self.V[self.F], float)

    def report(self) -> Dict[str, object]:
        lo, hi = self.V.min(0), self.V.max(0)
        closed = is_closed(self.V, self.F)
        from .meshfix import signed_volume
        return {"units": UNITS, "triangles": int(len(self.F)), "vertices": int(len(self.V)),
                "bbox_min_mm": [round(float(v), 6) for v in lo], "bbox_max_mm": [round(float(v), 6) for v in hi],
                "diagonal_mm": round(float(np.linalg.norm(hi - lo)), 6), "closed": closed,
                "volume_mm3": round(signed_volume(self.V, self.F), 3) if closed else None,
                "exact_faces": not any(r.get("lossy") for r in self.rows),
                "brep_exact": self.brep is not None, "face_ids": self.face_id is not None,
                "steps": copy.deepcopy(self.rows), "warnings": list(self.warnings), "key": self.key}

    def features(self, **detect) -> Dict[str, object]:
        """What edgedetect finds on the result: chain counts by kind, face groups, planar groups."""
        from . import edgedetect as ED
        es = ED.detect(self.V, self.F, **dict({"smooth_lines": False}, **detect))
        return {"chains": es.counts(), "groups": len(es.groups), "planar_groups": sum(1 for g in es.groups if g.planar)}


def scale_check(V, F, what: str) -> float:
    """The bounding-box diagonal (mm) of a result; ModelError when it is empty, not finite or not a plausible size."""
    if not len(V) or not len(F):
        raise ModelError("{}: the result has no triangles".format(what))
    if not np.all(np.isfinite(V)):
        raise ModelError("{}: the result has non-finite coordinates".format(what))
    diag = float(np.linalg.norm(np.ptp(V, axis=0)))
    if not DIAG_MIN_MM <= diag <= DIAG_MAX_MM:
        raise ModelError("{}: the result's bounding-box diagonal is {:.6g} mm, outside {:g} .. {:g} mm; lithocam "
                         "works in mm (check the units)".format(what, diag, DIAG_MIN_MM, DIAG_MAX_MM))
    return diag


GEOMETRY_QUANTUM = 1e-6            # of the bounding-box diagonal: the vertex quantum of lithocam.edgeselect


def geometry_hash(V, F) -> str:
    """A hash of the triangles themselves, to decide whether two parts are the same geometry in the same place.
    Corner coordinates are quantised at GEOMETRY_QUANTUM of the bounding-box diagonal (absolute, so a moved part
    differs), each triangle starts at its smallest corner with its winding kept, and the triangles are sorted: the
    hash does not depend on the vertex or face order. The diagonal is part of the hash."""
    V = np.asarray(V, float).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return hashlib.sha1(b"no triangles").hexdigest()
    P = V[F]                                                    # (m, 3, 3)
    diag = float(np.linalg.norm(np.ptp(P.reshape(-1, 3), axis=0)))
    q = max(diag, 1e-300) * GEOMETRY_QUANTUM
    K = np.round(P / q).astype(np.int64)
    rots = [K[:, [r, (r + 1) % 3, (r + 2) % 3], :].reshape(-1, 9) for r in range(3)]

    def less(A, B):
        d = A != B
        first = np.argmax(d, axis=1)
        rows = np.arange(len(A))
        return d.any(1) & (A[rows, first] < B[rows, first])

    best = rots[0]
    for R in rots[1:]:
        m = less(R, best)
        best = np.where(m[:, None], R, best)
    best = best[np.lexsort(best.T[::-1])]
    h = hashlib.sha1()
    h.update("{:.9g}|{}|".format(diag, len(best)).encode())
    h.update(np.ascontiguousarray(best).tobytes())
    return h.hexdigest()


def model_key(model: Dict[str, object], upto: Optional[int] = None) -> str:
    """Hash of the source and the enabled modifiers (the first `upto` when given)."""
    mods = [m for m in (model.get("modifiers") or [])[:upto] if m.get("enabled", True)]
    blob = json.dumps([model["source"], [[m["kind"], m["params"]] for m in mods]], sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


class Evaluator:
    """Evaluates models and keeps the intermediate result of every prefix of the last one, so changing a late
    modifier does not redo the early ones."""

    def __init__(self, base_dir: str = "", profile=None):
        self.base_dir = str(base_dir or "")
        self.profile = profile
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray, List[Dict[str, object]], List[str], object]] = {}

    def evaluate(self, model: Dict[str, object], progress: Optional[Callable[[int, int, str], None]] = None,
                 cancel=None) -> ModelResult:
        model = validate(model)
        mods = [m for m in model["modifiers"] if m["enabled"]]
        n = len(mods) + 1
        keep: Dict[str, tuple] = {}

        def tick(i, text):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            if progress is not None:
                progress(i, n, text)

        chain = [model["source"]]
        key = hashlib.sha1(json.dumps(chain, sort_keys=True, default=str).encode()).hexdigest()
        tick(0, TOOLS[model["source"]["kind"]].label)
        if key in self._cache:
            V, F, rows, warns, seg, fid, bst = self._cache[key]
            rows, warns = copy.deepcopy(rows), list(warns)
        else:
            warns, seg = [], None
            t0 = time.perf_counter()
            V, F, extra = self._source(model["source"], warns)
            fid, bst = extra.pop("_face_id", None), extra.pop("_brep", None)
            rows = [self._row("source", model["source"], V, F, time.perf_counter() - t0, extra)]
        keep[key] = (V, F, copy.deepcopy(rows), list(warns), seg, fid, bst)
        lossy_seen = TOOLS[model["source"]["kind"]].lossy
        for i, m in enumerate(mods):
            chain.append([m["kind"], m["params"]])
            key = hashlib.sha1(json.dumps(chain, sort_keys=True, default=str).encode()).hexdigest()
            spec = TOOLS[m["kind"]]
            what = "modifier {} ({})".format(i + 1, spec.label)
            tick(i + 1, spec.label)
            if key in self._cache:
                V, F, rows, warns, seg, fid, bst = self._cache[key]
                rows, warns = copy.deepcopy(rows), list(warns)
            else:
                t0 = time.perf_counter()
                try:
                    self._brep_in = bst                     # the B-rep state a B-rep modifier continues from
                    V1, F1, extra = self._modifier(m, V, F, what, warns)
                except ModelError:
                    raise
                except Cancelled:
                    raise
                except Exception as e:   # noqa: BLE001 - a kernel failure is an error on its step, with its name
                    raise ModelError("{} failed: {}".format(what, e)) from e
                if "segmentation" in extra:
                    seg = extra.pop("segmentation")
                fid, bst = extra.pop("_face_id", None), extra.pop("_brep", None)
                if spec.lossy and "deviation" not in extra:
                    extra["deviation"] = _deviation(V, F, V1, F1, extra.get("cell_mm"))
                if spec.kernel == "field" and not is_closed(V1, F1):
                    warns.append("{}: the mesh of the field is not a closed manifold (an edge with more than two "
                                 "faces: features about a cell wide at a {:g} mm cell); booleans and further field "
                                 "steps will refuse it. Use a finer cell".format(what, extra.get("cell_mm", 0.0)))
                if spec.kernel == "mesh" and lossy_seen and not spec.lossy:
                    extra.setdefault("note", "runs after a lossy step: exact faces were already gone")
                V, F = V1, F1
                rows.append(self._row("modifier", m, V, F, time.perf_counter() - t0, extra))
            lossy_seen = lossy_seen or spec.lossy
            keep[key] = (V, F, copy.deepcopy(rows), list(warns), seg, fid, bst)
        self._cache = keep
        scale_check(V, F, "model")
        if not is_closed(V, F):
            er = edge_report(F)
            warns = warns + ["the result is not a closed manifold mesh ({} triangles: {} edges on one face, {} edges "
                             "on more than two faces): booleans and field modifiers will refuse it{}".format(
                                 len(F), er["boundary_edges"], er["nonmanifold_edges"],
                                 " (fill_holes closes holes)" if er["boundary_edges"] else "")]
        return ModelResult(V, F, rows, warns, key, seg, fid, bst)

    def source_mesh(self, model: Dict[str, object]) -> Tuple[np.ndarray, np.ndarray]:
        """(V, F) of the model's source alone, before any modifier: from the cache of the last evaluation when it
        holds it, else evaluated now."""
        model = validate(model)
        key = hashlib.sha1(json.dumps([model["source"]], sort_keys=True, default=str).encode()).hexdigest()
        if key in self._cache:
            return self._cache[key][0], self._cache[key][1]
        V, F, _ = self._source(model["source"], [])
        return V, F

    # ---- rows
    @staticmethod
    def _row(role, item, V, F, seconds, extra) -> Dict[str, object]:
        spec = TOOLS[item["kind"]]
        diag = scale_check(V, F, spec.label)
        lo, hi = V.min(0), V.max(0)
        closed = is_closed(V, F)
        from .meshfix import signed_volume
        row = {"role": role, "kind": spec.id, "label": item.get("label") or spec.label, "kernel": spec.kernel,
               "lossy": spec.lossy, "identity": spec.identity, "units": UNITS, "triangles": int(len(F)),
               "closed": closed, "volume_mm3": round(signed_volume(V, F), 3) if closed else None,
               "bbox_min_mm": [round(float(v), 6) for v in lo], "bbox_max_mm": [round(float(v), 6) for v in hi],
               "diagonal_mm": round(diag, 6), "seconds": round(float(seconds), 3)}
        if not closed:
            row.update(edge_report(F))
        row.update(extra)
        return row

    # ---- sources
    def _path(self, text: str, what: str) -> Path:
        if not str(text or "").strip():
            raise ModelError("{}: no file given".format(what))
        p = Path(str(text))
        if not p.is_absolute() and self.base_dir:
            p = Path(self.base_dir) / p
        if not p.exists():
            raise ModelError("{}: file not found: {}".format(what, p))
        return p

    def _source(self, src, warns):
        mf = _mf() if TOOLS[src["kind"]].kernel == "mesh" else None
        k, p = src["kind"], src["params"]
        what = "source ({})".format(TOOLS[k].label)
        extra: Dict[str, object] = {}
        org = _vec(p["origin"], 3, what + " origin") if "origin" in p else np.zeros(3)
        if k == "box":
            s = _vec(p["size"], 3, what + " size")
            if np.any(s <= 0):
                raise ModelError("{}: size must be > 0 on every axis (got {})".format(what, p["size"]))
            m = mf.Manifold.cube(tuple(s))
        elif k in ("cylinder", "cone"):
            r0 = _pos(p["radius"] if k == "cylinder" else p["radius_low"], what + " radius")
            r1 = r0 if k == "cylinder" else float(p["radius_high"])
            if r1 < 0:
                raise ModelError("{}: radius_high must be >= 0".format(what))
            n = _segments(max(r0, r1), p["chord_tol"])
            m = mf.Manifold.cylinder(_pos(p["height"], what + " height"), r0, r1, n)
            extra.update(segments=n, chord_tol_mm=float(p["chord_tol"]),
                         facet_sag_mm=round(max(r0, r1) * (1 - math.cos(math.pi / n)), 6))
        elif k == "sphere":
            r = _pos(p["radius"], what + " radius")
            n = _segments(r, p["chord_tol"])
            m = mf.Manifold.sphere(r, n)
            extra.update(segments=n, chord_tol_mm=float(p["chord_tol"]),
                         facet_sag_mm=round(r * (1 - math.cos(math.pi / n)), 6))
        elif k == "wedge":
            s = _vec(p["size"], 3, what + " size")
            xt = float(p["x_top"])
            if np.any(s <= 0) or not 0 <= xt <= s[0]:
                raise ModelError("{}: size must be > 0 and 0 <= x_top <= size x".format(what))
            prof = [[0, 0], [s[0], 0]] + ([[xt, s[2]]] if xt > 0 else []) + [[0, s[2]]]
            m = mf.Manifold.extrude(_cross_section([np.array(prof, float)], what), float(s[1]))
            # the profile was drawn in (x, z) and extruded along +z: turn it so the extrusion runs along +y
            V, F = _from_mf(m, what)
            V = np.c_[V[:, 0], s[1] - V[:, 2], V[:, 1]]
            m = _to_mf(V, F, what)
        elif k == "extrude":
            m = mf.Manifold.extrude(_cross_section(parse_outline(p["outline"], self.base_dir), what),
                                    _pos(p["height"], what + " height"))
        elif k == "revolve":
            loops = parse_outline(p["outline"], self.base_dir)
            rmax = max(float(q[:, 0].max()) for q in loops)
            if min(float(q[:, 0].min()) for q in loops) < -1e-9:
                raise ModelError("{}: the outline must lie at x >= 0 (x is the radius)".format(what))
            ang = float(p["angle"])
            if not 0 < ang <= 360:
                raise ModelError("{}: angle must be in (0, 360] deg".format(what))
            n = _segments(rmax, p["chord_tol"])
            m = mf.Manifold.revolve(_cross_section(loops, what), n, ang)
            extra.update(segments=n, chord_tol_mm=float(p["chord_tol"]),
                         facet_sag_mm=round(rmax * (1 - math.cos(math.pi / n)), 6))
        elif k == "file":
            from .studio import cam
            path = self._path(p["path"], what)
            if path.suffix.lower() not in (".stl", ".npz"):
                raise ModelError("{}: a part file is .stl or a height-field .npz (got '{}'); a scan goes in a scan "
                                 "source".format(what, path.name))
            V, F = weld(cam.load_part(path, stride=max(int(p["stride"]), 1)))
            diag = scale_check(V, F, what)
            if diag < SMALL_FILE_DIAG_MM:
                warns.append("{}: the part is {:.4g} mm across; lithocam reads files in mm (is this file in "
                             "metres?)".format(path.name, diag))
            return V, F, {"file": str(path)}
        elif k == "scan_mesh":
            from . import scanreg
            path = self._path(p["path"], what)
            try:
                s = scanreg.load_surface(path)
            except ValueError as e:
                raise ModelError("{}: {}".format(what, e)) from None
            if s.F is None or not len(s.F):
                raise ModelError("{}: {} has no triangles; use the point-cloud scan source".format(what, path.name))
            V, F = weld(np.asarray(s.V, float)[np.asarray(s.F, np.int64)])
            diag = scale_check(V, F, what)
            if diag < SMALL_FILE_DIAG_MM:
                warns.append("{}: the scan is {:.4g} mm across; lithocam reads files in mm".format(path.name, diag))
            return V, F, {"file": str(path), "open_edges": not is_closed(V, F)}
        elif k == "scan_cloud":
            from . import scanblank
            path = self._path(p["path"], what)
            if not p["method"]:
                raise ModelError("{}: choose how the points become a solid: method 'pat' (signed distance of the "
                                 "points) or 'closing' (voxel occupancy)".format(what))
            cell, why = resolve_cell(p, self.profile, what)
            fz = str(p["floor_z"]).strip()
            try:
                import warnings as _w
                with _w.catch_warnings(record=True) as caught:
                    _w.simplefilter("always")
                    b = scanblank.load_blank(path, cell=cell, voxel=float(p["voxel"]),
                                             clean_args=None if p["clean"] else {}, method=p["method"],
                                             floor_z=float(fz) if fz else None)
            except (ValueError, OSError) as e:
                raise ModelError("{}: {}".format(what, e)) from None
            if b.info.get("source") != "cloud":
                raise ModelError("{}: {} holds a mesh; use the mesh scan source".format(what, path.name))
            if b.info.get("method") != p["method"]:
                raise ModelError("{}: the '{}' route could not build the solid ({}); nothing was substituted".format(
                    what, p["method"], "; ".join(b.info.get("warnings") or [str(w.message) for w in caught])))
            from .sdfstock import SdfStock
            gfix, filled = fill_checkerboards(b.stock.sdf, 1e-3 * cell)   # keeps the mesh edge-manifold
            V, F = SdfStock(gfix, b.stock.origin, b.stock.cell, b.stock.band).mesh()
            V, F = np.asarray(V, float), np.asarray(F, np.int64)
            from .meshfix import signed_volume
            if len(F) and signed_volume(V, F) < 0:
                F = F[:, [0, 2, 1]]
            return V, F, {"file": str(path), "cell_mm": cell, "cell_from": why, "points": int(b.info["points"]),
                          "method": p["method"], "kernel_detail": "scanblank.load_blank -> SdfStock.mesh",
                          "ambiguous_corners_filled": filled}
        elif TOOLS[k].kernel == "brep":
            return self._brep(src, None, what)
        else:   # pragma: no cover - the table and this chain list the same ids
            raise ModelError("source '{}' has no kernel".format(k))
        V, F = _from_mf(m, what)
        return V + org, F, extra

    # ---- modifiers
    def _operand(self, p, what):
        if not p.get("operand"):
            raise ModelError("{}: no second body given (operand: a model {{source, modifiers}})".format(what))
        r = Evaluator(self.base_dir, self.profile).evaluate(p["operand"])
        return r.V, r.F

    def _brep(self, item, state, what):
        """A B-rep step in the lithocam.brep worker. extra carries _face_id and _brep (popped by evaluate)."""
        from .brep import stack as BS
        chord = float(item["params"].get("chord_tol", state["chord_tol"] if state else CHORD_TOL_MM))
        try:
            V, F, extra, fid, st = BS.step(item, state, self.base_dir, chord, what)
        except BS.BRepError as e:
            raise ModelError(str(e)) from None
        return V, F, dict(extra, _face_id=fid, _brep=st)

    def _modifier(self, m, V, F, what, warns):
        k, p = m["kind"], m["params"]
        if TOOLS[k].kernel == "brep":
            return self._brep(m, getattr(self, "_brep_in", None), what)
        extra: Dict[str, object] = {}
        closed = is_closed(V, F)
        if k == "transform":
            t = _vec(p["translate"], 3, what + " translate")
            R = rpy_matrix(_vec(p["rotate"], 3, what + " rotate"))
            sv = [float(x) for x in str(p["scale"]).split(",") if x.strip()]
            if len(sv) not in (1, 3) or any(not (x > 0 and math.isfinite(x)) for x in sv):
                raise ModelError("{}: scale is one factor or x,y,z, each > 0 (mirror has its own modifier)".format(what))
            S = np.array(sv * 3 if len(sv) == 1 else sv)
            V1 = (V * S) @ R.T + t
            if p["to_table"]:
                V1 = V1 - [0, 0, V1[:, 2].min()]
            return V1, F, {"scale": S.tolist()}
        if k == "mirror":
            n = _unit(_vec(p["normal"], 3, what + " normal"), what + " normal")
            V1 = V - 2.0 * np.outer(V @ n - float(p["offset"]), n)
            F1 = F[:, [0, 2, 1]]
            if p["keep"]:
                if not closed:
                    return weld(np.concatenate([V[F], V1[F1]])) + ({},)
                r = _to_mf(V, F, what) + _to_mf(V1, F1, what)
                return _from_mf(r, what) + ({},)
            return V1, F1, {}
        if k in ("array_linear", "array_polar"):
            cnt = int(p["count"])
            if cnt < 1 or cnt > 1000:
                raise ModelError("{}: count must be 1..1000".format(what))
            copies = []
            if k == "array_linear":
                st = _vec(p["step"], 3, what + " step")
                copies = [V + i * st for i in range(cnt)]
            else:
                ax = _vec(p["axis"], 3, what + " axis")
                c = _vec(p["centre"], 3, what + " centre")
                tot = math.radians(float(p["angle"]))
                full = abs(abs(float(p["angle"])) - 360.0) < 1e-9
                for i in range(cnt):
                    a = tot * i / (cnt if full or cnt == 1 else cnt - 1)
                    copies.append((V - c) @ _axis_rotation(ax, a).T + c)
            if closed:
                mf = _mf()
                r = mf.Manifold.batch_boolean([_to_mf(C, F, what) for C in copies], mf.OpType.Add)
                return _from_mf(r, what) + ({"copies": cnt},)
            return weld(np.concatenate([C[F] for C in copies])) + ({"copies": cnt, "note": "open mesh: copies are "
                                                                    "put side by side, not merged"},)
        if k == "boolean":
            Vb, Fb = self._operand(p, what)
            a, b = _to_mf(V, F, what), _to_mf(Vb, Fb, what + " second body")
            r = a + b if p["op"] == "union" else a - b if p["op"] == "difference" else a ^ b
            return _from_mf(r, what) + ({"op": p["op"]},)
        if k == "cut_plane":
            n = _unit(_vec(p["normal"], 3, what + " normal"), what + " normal")
            d = float(p["offset"])
            if closed:
                r = _to_mf(V, F, what).trim_by_plane(tuple(-n), -d)
                return _from_mf(r, what) + ({"capped": True},)
            V1, F1 = clip_plane(V, F, n, d)
            if not len(F1):
                raise ModelError("{}: nothing is left on the kept side".format(what))
            return V1, F1, {"capped": False}
        if k == "crop_box":
            lo, hi = _vec(p["lo"], 3, what + " lo"), _vec(p["hi"], 3, what + " hi")
            if np.any(hi <= lo):
                raise ModelError("{}: the box needs lo < hi on every axis".format(what))
            if closed:
                box = _mf().Manifold.cube(tuple(hi - lo)).translate(tuple(lo))
                return _from_mf(_to_mf(V, F, what) ^ box, what) + ({"capped": True},)
            V1, F1 = V, F
            for ax in range(3):
                e = np.eye(3)[ax]
                V1, F1 = clip_plane(V1, F1, e, hi[ax])
                if len(F1):
                    V1, F1 = clip_plane(V1, F1, -e, -lo[ax])
                if not len(F1):
                    raise ModelError("{}: nothing of the mesh is inside the box".format(what))
            return V1, F1, {"capped": False}
        if k == "simplify":
            from . import meshsimplify
            tol = _pos(p["max_dev"], what + " max_dev")
            import warnings as _w
            with _w.catch_warnings(record=True) as caught:
                _w.simplefilter("always")
                res = meshsimplify.simplify(V, F, max_dev_mm=tol, crease_deg=float(p["crease_deg"]) or None,
                                            samples=None if meshsimplify.available() else 6000)
            for w in caught:
                warns.append("{}: {}".format(what, w.message))
            if res.deviation is None or not res.ok:
                raise ModelError("{}: the measured deviation does not meet {:g} mm ({}); nothing was changed".format(
                    what, tol, res.message or "not measured"))
            dv = res.deviation.as_dict()
            return np.asarray(res.V, float), np.asarray(res.F, np.int64), {
                "backend": res.backend, "target_mm": tol, "triangles_in": int(len(F)),
                "deviation": {a: (None if isinstance(b, float) and b != b else b) for a, b in dv.items()}}
        if k == "fill_holes":
            from .meshfix import boundary_loops, fill_holes
            loops = boundary_loops(F)
            holes, bent = len(loops), []
            for L in loops:                      # how far each rim is from its best plane, mm
                P = V[np.asarray(L)]
                c = P.mean(0)
                _, sv, vt = np.linalg.svd(P - c, full_matrices=False)
                bent.append(round(float(np.abs((P - c) @ vt[2]).max()), 6))
            V1, F1 = fill_holes(V, F, float(p["planar_tol"]))
            if not is_closed(V1, F1):
                raise ModelError("{}: the mesh is still open after filling {} hole(s) (non-manifold edges)".format(
                    what, holes))
            diag = float(np.linalg.norm(np.ptp(V, axis=0)))
            bad = [b for b in bent if b > 1e-3 * diag]
            if bad:
                warns.append("{}: {} of {} hole rims are not planar (up to {:g} mm out of plane); their caps are "
                             "ear-clipped or fanned surfaces, not a flat face: check the result, or fill the holes "
                             "before cropping".format(what, len(bad), holes, max(bad)))
            return V1, F1, {"holes_filled": holes, "rim_out_of_plane_mm": bent}
        if k == "subdivide":
            a = _to_mf(V, F, what)
            if float(p["max_edge"]) > 0:
                r = a.refine_to_length(float(p["max_edge"]))
            else:
                if int(p["n"]) < 2:
                    raise ModelError("{}: n must be >= 2 (or give max_edge)".format(what))
                r = a.refine(int(p["n"]))
            return _from_mf(r, what) + ({},)
        if k == "smooth":
            a = _to_mf(V, F, what)
            if int(p["n"]) < 2:
                raise ModelError("{}: n must be >= 2".format(what))
            r = a.smooth_out(float(p["sharp_deg"]), float(p["smoothness"])).refine(int(p["n"]))
            return _from_mf(r, what) + ({},)
        if k == "relief":
            return _relief(V, F, p, what, self)
        if k == "segment":
            from . import meshsegment
            kw: Dict[str, object] = {}
            if p["method"] == "vsa" and int(p["k"]) > 0:
                kw["k"] = int(p["k"])
            if p["method"] == "roughness":
                kw.update(measure="tensor", min_area_frac=float(p["min_area_frac"]),
                          min_rough_frac=float(p["min_rough_frac"]))
            seg = meshsegment.segment(V, F, method=p["method"], **kw)
            groups = [{"id": g.id, "kind": g.kind, "primitive": getattr(g, "primitive", ""),
                       "area_mm2": round(float(g.area), 3), "planar": bool(g.planar),
                       "normal": [round(float(v), 4) for v in g.normal]} for g in seg.groups]
            return V, F, {"segmentation": seg, "groups": groups, "method": p["method"],
                          "stats": {a: b for a, b in (getattr(seg, "stats", {}) or {}).items()
                                    if isinstance(b, (int, float, str, bool))}}
        # ---- field modifiers
        cell, why = resolve_cell(p, self.profile, what)
        extra.update(cell_mm=cell, cell_from=why)
        if k == "machinable":
            from .statue import machinable
            V1, F1, rep = machinable(V, F, _pos(p["radius"], what + " radius"), cell, int(p["smooth"]))
            if "union failed" in str(rep.get("note", "")):
                raise ModelError("{}: {}".format(what, rep["note"]))
            extra["machinable"] = {a: b for a, b in rep.items()}
            return np.asarray(V1, float), np.asarray(F1, np.int64), extra
        if k == "offset":
            d = float(p["distance"])
            if d == 0:
                raise ModelError("{}: distance is 0".format(what))
            g = FieldGrid(V, F, cell, max(d, 0.0), levels=(d,), what=what)
            V1, F1 = g.mesh(g.sd - d, what)
            extra.update(ambiguous_corners_filled=g.filled, distance=g.distance, **_level_error(V, F, V1, d))
            return V1, F1, extra
        if k == "shell":
            t = _pos(p["thickness"], what + " thickness")
            if t < 2 * cell:
                raise ModelError("{}: a {:g} mm wall needs a cell of at most {:g} mm (got {:g})".format(
                    what, t, t / 2, cell))
            g = FieldGrid(V, F, cell, 0.0, levels=(0.0, -t), what=what)
            V1, F1 = g.mesh(np.maximum(g.sd, -(g.sd + t)), what)
            extra.update(ambiguous_corners_filled=g.filled, distance=g.distance, wall_mm=t)
            return V1, F1, extra
        if k in ("closing", "opening"):
            r = _pos(p["radius"], what + " radius")
            g = FieldGrid(V, F, cell, r if k == "closing" else 0.0, levels=(0.0, r if k == "closing" else -r),
                          what=what)
            if k == "closing":      # dilate by r, erode by r; the original surface stays where nothing was added
                h = g.redistance(g.sd <= r) + r
                out = np.minimum(g.sd, h + 0.5 * cell)
            else:                   # erode by r, dilate by r; the original surface stays where nothing was removed
                inner = g.sd <= -r
                if not inner.any():
                    raise ModelError("{}: nothing of the part is thicker than {:g} mm".format(what, 2 * r))
                h = g.redistance(inner) - r
                out = np.maximum(g.sd, h - 0.5 * cell)
            V1, F1 = g.mesh(out, what)
            extra.update(ambiguous_corners_filled=g.filled, distance=g.distance, radius_mm=r)
            return V1, F1, extra
        if k == "smooth_union":
            r = _pos(p["radius"], what + " radius")
            Vb, Fb = self._operand(p, what)
            g = FieldGrid(V, F, cell, r, what=what, lo=Vb.min(0), hi=Vb.max(0))
            a, b = g.sd, g.sample_mesh(Vb, Fb)
            h = np.clip(0.5 + 0.5 * (b - a) / r, 0.0, 1.0)
            out = b + (a - b) * h - r * h * (1.0 - h)          # polynomial smooth minimum of the two distances
            V1, F1 = g.mesh(out, what)
            extra.update(ambiguous_corners_filled=g.filled, distance=g.distance, blend_mm=r)
            return V1, F1, extra
        raise ModelError("modifier '{}' has no kernel".format(k))   # pragma: no cover


def _relief(V, F, p, what, ev) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Displace the flat top of a closed part along +z by a height image (white = `depth` mm)."""
    depth = float(p["depth"])
    if depth == 0:
        raise ModelError("{}: depth is 0".format(what))
    edge = _pos(p["max_edge"], what + " max_edge")
    path = ev._path(p["image"], what)
    if path.suffix.lower() == ".npy":
        img = np.load(path, allow_pickle=False).astype(float)
        if img.ndim != 2:
            raise ModelError("{}: the .npy height image must be 2D".format(what))
        img = (img - img.min()) / max(float(np.ptp(img)), 1e-12)
        img = img[::-1]                                # row 0 at the top, as an image file
    else:
        from .drawing.stipple import load_image
        img = 1.0 - np.asarray(load_image(path), float)   # load_image returns darkness (1 = black)
    r = _to_mf(V, F, what).refine_to_length(edge)
    V1, F1 = _from_mf(r, what)
    A = V1[F1]
    n = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    ztop = float(V1[:, 2].max())
    top = (n[:, 2] >= math.cos(math.radians(float(p["top_deg"])))) & \
          (np.abs(A[:, :, 2] - ztop).max(1) <= 1e-6 * max(ztop - float(V1[:, 2].min()), 1.0))
    if not top.any():
        raise ModelError("{}: the part has no flat top face at its highest z".format(what))
    vid = np.unique(F1[top])
    P = V1[vid]
    reg = str(p["region"]).strip()
    lo, hi = (P[:, :2].min(0), P[:, :2].max(0)) if not reg else (lambda b: (b[:2], b[2:]))(_vec(reg, 4, what + " region"))
    if np.any(hi <= lo):
        raise ModelError("{}: region needs xmin < xmax and ymin < ymax".format(what))
    u = (P[:, 0] - lo[0]) / (hi[0] - lo[0])
    v = (P[:, 1] - lo[1]) / (hi[1] - lo[1])
    ins = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    h, w = img.shape
    x = np.clip(u * (w - 1), 0, w - 1)
    y = np.clip((1 - v) * (h - 1), 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    val = (img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy) + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy
    # the border of the top face stays put so the walls stay planar
    onb = (np.abs(P[:, 0] - P[:, 0].min()) < 1e-9) | (np.abs(P[:, 0] - P[:, 0].max()) < 1e-9) | \
          (np.abs(P[:, 1] - P[:, 1].min()) < 1e-9) | (np.abs(P[:, 1] - P[:, 1].max()) < 1e-9)
    from .meshfix import boundary_loops
    rim = np.unique(np.concatenate([np.asarray(L) for L in boundary_loops(F1[top])])) if top.any() else np.array([], int)
    fixed = np.isin(vid, rim) | onb
    V1 = V1.copy()
    V1[vid, 2] += np.where(ins & ~fixed, val * depth, 0.0)
    px = max((hi[0] - lo[0]) / max(w - 1, 1), (hi[1] - lo[1]) / max(h - 1, 1))
    return V1, F1, {"image": str(path), "image_px": [int(w), int(h)], "pixel_mm": round(float(px), 6),
                    "mesh_edge_mm": edge, "relief_mm": depth,
                    "note": "the mesh edge samples the image; detail finer than the edge is lost"}


def evaluate(model: Dict[str, object], base_dir: str = "", profile=None, progress=None, cancel=None) -> ModelResult:
    """Evaluate a model dict once (see Evaluator for repeated edits)."""
    return Evaluator(base_dir, profile).evaluate(model, progress, cancel)


def engrave_text_paths(text: str, height: float, origin=(0.0, 0.0), font: str = "futural", align: str = "left",
                       rotation_deg: float = 0.0, decimals: int = 3) -> str:
    """The `paths` text of the engrave step for `text` in a Hershey single-stroke font (lithocam.drawing.text):
    cap height `height` mm, baseline start at `origin` (x, y mm), turned by rotation_deg. Engraving is a toolpath
    on the part, not a change of the model."""
    from .drawing.text import text_strokes
    try:
        strokes = text_strokes(str(text), _pos(float(height), "text height"), font=font, align=align)
    except (ValueError, KeyError, OSError) as e:
        raise ModelError("engraved text: {}".format(e)) from None
    if not strokes:
        raise ModelError("engraved text: no strokes (empty text)")
    a = math.radians(float(rotation_deg))
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    o = np.asarray(origin, float).reshape(2)
    return " | ".join("; ".join("{},{}".format(round(float(x), decimals), round(float(y), decimals))
                                for x, y in (np.asarray(s, float) @ R.T + o)) for s in strokes if len(s) >= 2)
