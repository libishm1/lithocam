# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The stone present before a statue step, and the rigid bodies checked against it (2026-11-24, planner round 9).

Until round 8 the collision cell held the finished part only. A spindle body could pass through rough stock that no
cut had removed yet, and the check said free (outputs/2026-11-24/gap_check/REPORT.md in the author's workspace).

Stock model (the real stock state the code base has). The stone present before a finishing-type statue step
(statue_finish5, statue_rest, statue_trace) is taken as the stock the station's earlier roughing leaves: the SdfStock
of the statue_rough chain (statue_ops._rough_chain), simulated from the roughing steps' own data (blank or stock box,
setups, tool, stepdown, stepover, allowance, stock cell). It holds the allowance, the terraces between the z levels
and the places the roughing does not reach. The stone only gets less, so this stock bounds the stone before every
later step from the safe side (the Finish and Detail cuts made since are counted as not made: where unsure, stone
is present). The step needs every setup of the roughing chain before it in the station's order (programs in order,
steps in order); otherwise, or with no roughing step before it, the stone is not modelled and the step says so
(cell_limits.WARNINGS["stock_not_modelled"]).

Stone model: StockModel (the roughing voxel stock split from the part grown by the allowance; docs/COLLISION.md
section 5).

What is checked against it (StockGuard).
- The rigid bodies of the tool: the shank above the flutes, the tool's holder, the extension holder, and the spindle
  stack (nose, body, plate), as coaxial cylinders along the tool axis, sampled at half a cell, each sample the ball
  of radius sqrt(r^2 + (h/2)^2) that covers its slice. Refused when the lower bound of the gap is under the body
  class clearance against "stock" (cell_limits). A ball at a body's end face reaches about r past the face (O72: the
  spindle body read 17 to 19 mm in the stone where Bullet read +4 to +5 mm), so a body the balls call under its
  clearance is read again as the exact finite cylinder against the voxel stone nodes' cubes (cylinder_gap: a lower
  bound of the cylinder-to-cube distance, never under the node distance less h, less the motion pad); its gap is the
  larger of the two bounds.
- The robot's links: short capsules that follow each convex collision mesh's radius profile along its principal
  axis (profile_capsules: the upper concave envelope of the vertices' distance from the axis holds the body).
  Sound; coarser than the mesh where the link is not round about that axis. Where a link's capsules are under the
  arm clearance, its real collision mesh (the URDF convex mesh the cell checks, arm_meshes) decides: balls that
  hold the mesh's triangles (MeshCover: a sub-triangle's ball about its centroid through its farthest corner, so
  never smaller than the mesh), coarse ones first and the fine ones (ARM_MESH_FINE_MM) under a coarse ball that is
  under the clearance. The link's gap is the larger of the two lower bounds. The mesh is the link's surface: the
  stone is one connected body that sits on the table outside the link, so stone in the link would cross that
  surface (O61, owner 2026-11-30).
- The cutting part (ball, flutes) is not checked for clearance against the stock: it is meant to cut it. Its
  engagement is (O69, owner decision 2026-11-30): a cut sample is refused when stone that may lie more than the
  tool's engagement limit above the finished part meets the cutting part, counted along the full flute length from
  the tool data (StockModel.excess_meets). The limit (allowance + tolerance, mm) is job data per tool
  (Station.stone_engagement_mm); there is no default: a tool without one has every cut sample refused.

Motion between samples (StockGuard.extra_swept): the tool bodies are sampled until no two neighbouring samples differ
by more than SWEPT_MM at the tip or SWEPT_DEG of the tool axis (part frame, the table's turn included); a body point
at distance t from the tip then moves at most SWEPT_MM + t SWEPT_DEG (rad) between two samples, and the body's radius
is grown by half of that, on every check (a pose that passes is then a valid end of a motion). The arm is sampled so that no link point moves more than ARM_MOVE_MM (joint reach bounds).

Body gaps per posted sample (measure): the least gap to the stone present (tool bodies and robot links: the bound
the planner keeps), to the finished part (tool bodies, signed mesh distance of the axis samples less the covering
radius) and to the table top (tool bodies), each with the body named. Written to the result file (studio.result); a
posted sample under the clearance in use from the stone is an error.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import cell_limits

FINISH_KINDS = ("statue_finish5", "statue_rest", "statue_trace")
ROUGH_KIND = "statue_rough"
CHAIN_KEYS = ("tool", "setups", "stepdown", "stepover", "allowance", "cell", "spindle", "table_radius",
              "table_height", "clearance", "stock_cell", "facing_deg", "blank")
REF_KEY = "_stock_before"         # the step parameter that carries the reference (program._expand, parallel.scan)
EDT_REACH_MM = 250.0             # the stock's distance beyond its band is known up to this (a software reach, not
#                                 a physical value: a body farther than it reads as this far)
PART_QUERY_MM = 12.0             # cell of the exact part query grid (statue.MeshQuery; speed only, the answer is exact)
GAP_BAND_MM = 50.0                # body gaps farther than this are reported as "at least this" (inf in the file)
CUBE_MM = 2.5                    # side of the free-cube lattice (FreeCubes; a software resolution, not physical)
CUBE_REACH_MM = 120.0            # the cube bound is exact up to this and capped there (software reach)
CUT_ROUND_MM = 1e-6              # the record's rounding of a posted tip (rough_posted rounds to 1e-6 per coordinate)
ENGAGE_LEAF_MM = 1.0 / 32.0      # finest cube of the engagement check (software resolution): stone within two leaf
#                                 half diagonals (0.054 mm) under the limit may still refuse a sample
ENGAGE_EXIT_MM = 2.0             # cubes this small or smaller may refuse a pose at once (excess_meets)
ENGAGE_MAX_OPEN = 200000         # a pose with more open cubes than this is refused (bounds the work; refuses only)
ENGAGE_REACH_MM = 30.0           # the distance to excess stone is known up to this (software reach, not physical)
BOUND_THREADS_FROM = 16384       # points from which the compiled grid bound runs on threads (speed only)


def _core_grid_bound():
    """The core's stone_grid_bound (partfield.cpp; the numpy _grid_bound's doubles bit for bit) or None: no core, an
    older core, or LITHOCAM_STONE_BOUND_CORE=0 (the numpy code)."""
    import os
    if os.environ.get("LITHOCAM_STONE_BOUND_CORE", "1").strip().lower() in ("0", "off", "false", "no"):
        return None
    try:
        from .core import lc
    except Exception:  # noqa: BLE001 - no core: the numpy code
        return None
    return getattr(lc, "stone_grid_bound", None)


def _bound_threads(n: int) -> int:
    """Threads of one compiled grid bound read (the answer does not depend on it): one under BOUND_THREADS_FROM
    points, else the guard's share (statue_ops._guard_threads)."""
    if n < BOUND_THREADS_FROM:
        return 1
    from .statue_ops import _guard_threads
    return _guard_threads()


# ------------------------------------------------------------------------------------------------ reference
def step_ref(station, program, i: int, kind: str, part=None) -> Optional[dict]:
    """The stock reference of step i of `program` (plain JSON data, carried in the step parameters to workers):
    {"rough": chain parameters, "setups": n, "steps": [labels]} or {"why": reason}; None for a step that is not a
    finishing-type statue step. part: the part the plan reads (its triangles must be the roughing record's)."""
    if kind not in FINISH_KINDS:
        return None
    from . import catalog
    progs = list(getattr(station, "programs", []) or [])
    idx = next((k for k, pr in enumerate(progs) if pr is program), None)
    if idx is None:
        idx = next((k for k, pr in enumerate(progs) if getattr(pr, "name", None) == getattr(program, "name", "")),
                   None)
    earlier = []
    if idx is not None:
        for pr in progs[:idx]:
            earlier += [(pr.name, j, st) for j, st in enumerate(pr.steps)]
    earlier += [(getattr(program, "name", ""), j, st) for j, st in enumerate(program.steps[:i])]
    rough = [(pn, j, st) for pn, j, st in earlier if st.kind == ROUGH_KIND]
    if not rough:
        return {"why": "no roughing step before it"}
    spec = catalog.BY_ID.get(ROUGH_KIND)
    ps = [dict(catalog.default_params(spec), **st.params) for _, _, st in rough]
    chain = {k: ps[0].get(k) for k in CHAIN_KEYS}
    if any({k: p.get(k) for k in CHAIN_KEYS} != chain for p in ps[1:]):
        return {"why": "the roughing steps before it are not one chain (their setups, tool or levels differ)"}
    from .statue_ops import parse_setups
    n = len(parse_setups(chain["setups"]))
    got = {int(p.get("index", 0)) for p in ps}
    if got != set(range(n)):
        return {"why": "the roughing setups {} are not all before it".format(sorted(set(range(n)) - got))}
    progs = sorted({pn for pn, _, _ in rough})
    shas = _rough_shas(chain, station, part)
    state = {pn: ROUGH_STATE.get(pn) for pn in progs if _rough_matches(ROUGH_STATE.get(pn), chain, shas)}
    return {"rough": chain, "setups": n, "steps": ["{} step {}".format(pn, j + 1) for pn, j, _ in rough],
            "programs": progs, "rough_state": state,
            "rough_tol": _credit_tol([st.params for _, _, st in rough], station)}


def _corner_tol(station) -> Optional[float]:
    """The corner-cutting tolerance (mm) the posted moves may cut off the programmed path
    (Station.path_tolerance_mm, which program's post.approximate uses), for the joined credit only when the station
    states it: Station.path_tolerance_stated is True. Otherwise only the code default exists and the result is None
    (owner decision 2026-11-30). A value that is not a finite number >= 0 (a bool, a text) is None too. 0 = exact stop
    at every point."""
    if getattr(station, "path_tolerance_stated", None) is not True:
        return None
    v = getattr(station, "path_tolerance_mm", None)
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        return None
    v = float(v)
    return v if math.isfinite(v) and v >= 0 else None


def _credit_tol(ps, station) -> Optional[float]:
    """What the joined credit shrinks the credited tool by (cut_solids), mm: the path accuracy (_path_tol: the step's
    `tolerance` or Station.path_accuracy_mm) PLUS the corner tolerance (_corner_tol). None (no credit) when either
    is not stated (owner decision 2026-11-30)."""
    a = _path_tol(ps, getattr(station, "path_accuracy_mm", None))
    c = _corner_tol(station)
    return None if a is None or c is None else a + c


def _stated_mm(v) -> Optional[float]:
    """A stated length (mm): a finite number > 0, not a bool or a text; None otherwise."""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        return None
    v = float(v)
    return v if math.isfinite(v) and v > 0 else None


def _path_tol(ps, station_mm=None) -> Optional[float]:
    """The bound (mm) on how far the tool's true path lies from a posted roughing move, which the joined credit
    erodes the tool by (cut_solids). Per roughing step the larger of what is stated: the step's own `tolerance`
    (its parameters as written, not the catalogue default) and the station's path accuracy
    (Station.path_accuracy_mm); the largest over the steps. Nothing is defaulted (review of 2026-11-30, item 2): a
    step with neither stated, or a value that is not a number > 0, gives None, and then nothing is credited."""
    st = _stated_mm(station_mm)
    if station_mm is not None and st is None:
        return None
    out = None
    for p in ps:
        v = (p or {}).get("tolerance")
        t = _stated_mm(v)
        if v is not None and t is None:
            return None
        got = max([x for x in (t, st) if x is not None], default=None)
        if got is None:
            return None
        out = got if out is None else max(out, got)
    return out


# The roughing as posted (review of 2026-11-28, item 2): the stock model carves the roughing as generated, so a
# roughing cut the planner left out (an unreachable or colliding sample, an error) leaves more stone than the model
# holds. studio.program._expand records here, per roughing program planned in this process, its unreachable samples
# and errors with the chain it planned; step_ref carries the record to the workers. A finishing step whose roughing
# program left samples out is refused (rough_refusal); one whose roughing program was not planned here is warned.
ROUGH_STATE: Dict[str, dict] = {}


def _station_part_sha(station) -> str:
    """SHA-256 of what the station names as its part: the part file's bytes; for a model stack (part_model, no file),
    the stack's text and the bytes of every file its source names; "" when it names none (an in-memory part)."""
    from .statue_ops import file_sha256
    path = getattr(station, "part_path", "") or ""
    if path:
        return file_sha256(path)
    pm = getattr(station, "part_model", None)
    if not pm:
        return ""
    h = hashlib.sha256(b"model:" + json.dumps(pm, sort_keys=True, default=str).encode("utf-8"))
    from pathlib import Path
    for k, v in sorted(((pm.get("source") or {}).get("params") or {}).items()):
        if isinstance(v, str) and v.strip() and Path(v).is_file():
            h.update(k.encode() + b"=" + file_sha256(v).encode())
    return h.hexdigest()


def _part_tris_sha(part) -> str:
    """SHA-256 of the part triangles a plan reads (the in-memory part); "" without one."""
    if part is None:
        return ""
    tris = part[0] if isinstance(part, (tuple, list)) else part
    return hashlib.sha256(np.ascontiguousarray(np.asarray(tris, float)).tobytes()).hexdigest()


def _rough_shas(chain: dict, station, part=None) -> dict:
    """The bytes a roughing record stands for besides its chain text (SHA-256): the chain's blank STL, the part the
    station names (_station_part_sha) and, when the plan has it, the part's triangles. A file rewritten under its
    name, or another part in memory, gives another value, so a record of the old one no longer matches
    (rough_refusal: not checked)."""
    from .statue_ops import blank_sha256
    out = {"blank_sha": blank_sha256((chain or {}).get("blank")), "part_sha": _station_part_sha(station)}
    if part is not None:
        out["part_tris"] = _part_tris_sha(part)
    return out


def _rough_matches(rec: Optional[dict], chain: dict, shas: dict) -> bool:
    """A record stands for the chain when its chain text is the chain's and its blank and part bytes are today's. A
    record without a blank or part hash (written before 2026-12-06, or by hand) stands only for a chain without a
    blank and a station without a part file or stack (fails closed). The part triangles are compared when both the
    record and the asking plan have them (program._expand passes the part to both)."""
    if not rec or rec.get("chain") != chain:
        return False
    if rec.get("blank_sha", "") != shas["blank_sha"] or rec.get("part_sha", "") != shas["part_sha"]:
        return False
    return "part_tris" not in rec or "part_tris" not in shas or rec["part_tris"] == shas["part_tris"]


def record_rough(program, station, unreachable: int, errors: int, left_out: int = 0,
                 left_out_unknown: bool = False, cuts: Optional[dict] = None,
                 trimmed: Optional[list] = None, part=None) -> Optional[dict]:
    """Record the roughing of `program` as planned (studio.program._expand): its samples not ok, its errors and its
    left-out cuts and moves (reach-dropped points, trimmed moves, steps that post no cut). Returns the record (it is
    saved with the result file, studio.result, and registered again when that file is loaded). The record holds the
    blank's and the part's bytes (_rough_shas; `part`: the part the plan read, its triangles too).

    `cuts` {setup index as text: statue_ops.rough_cut_report}: per roughing setup the cuts the plan posts, by
    position ("posted"), its left-out cut samples with their causes ("left") and the posted runs that hang on a
    move that is not posted ("drop"). The stone model credits the "posted" pieces and nothing else (swept_of): a
    setup without an entry, or a record without `cuts`, is credited nothing.

    `trimmed` (studio.program._trim_rows, with the step and setup of each row): the non-cutting moves the planner
    trimmed at the steps' ends. `left_out` holds them together with the cut samples, as it has since they were
    first counted. The record says the two apart for the reader: "trimmed_moves" (the samples, and the rows) and
    "left_out_cuts" (left_out less those samples: the cut samples generated and not posted, and one per roughing
    step that posts no cut). These two are a REPORT. The roughing-record rule (rough_refusal) reads left_out as
    before and refuses for either: a move's kind does not prove that the tool meets no stone on it."""
    from . import catalog
    rs = [st for st in program.steps if st.kind == ROUGH_KIND]
    if not rs:
        return None
    spec = catalog.BY_ID.get(ROUGH_KIND)
    p = dict(catalog.default_params(spec), **rs[0].params)
    rec = {"program": program.name, "chain": {k: p.get(k) for k in CHAIN_KEYS}, "unreachable": int(unreachable),
           "errors": int(errors), "left_out": int(left_out), "left_out_unknown": bool(left_out_unknown)}
    rec.update(_rough_shas(rec["chain"], station, part))
    if trimmed is not None:
        n_trim = int(sum(int(t.get("samples") or 0) for t in trimmed))
        rec["trimmed_moves"] = {"samples": n_trim, "counted_in_left_out": True, "rows": [dict(t) for t in trimmed]}
        rec["left_out_cuts"] = max(int(left_out) - n_trim, 0)
    if cuts is not None:
        import hashlib
        rec["cuts"] = {str(k): v for k, v in cuts.items()}
        rec["cuts_sha"] = hashlib.sha1(json.dumps(rec["cuts"], sort_keys=True, default=str).encode()).hexdigest()
    ROUGH_STATE[program.name] = rec
    return rec


def register_rough(rec: Optional[dict]) -> None:
    """A roughing record read back from a result file (studio.result.load): another session's roughing as planned.
    The record of an INSPECT plan goes to studio.inspect_mode.INSPECT_ROUGH_STATE: it never feeds a PROVE plan."""
    if rec and rec.get("mode") == "inspect":
        if rec.get("program"):
            from .inspect_mode import INSPECT_ROUGH_STATE
            INSPECT_ROUGH_STATE[str(rec["program"])] = dict(rec)
        return
    if rec and rec.get("program") and rec.get("chain") is not None:
        rec = dict(rec)
        if rec.get("cuts") is not None and not rec.get("cuts_sha"):
            # the stone model is kept per chain and per posted list (model_of): a list without its hash gets one
            import hashlib
            rec["cuts_sha"] = hashlib.sha1(json.dumps(rec["cuts"], sort_keys=True, default=str).encode()).hexdigest()
        ROUGH_STATE[str(rec["program"])] = rec


def rough_refusal(ref: Optional[dict], allow_unchecked: bool = False) -> Optional[Tuple[str, dict]]:
    """(flag, fields) of the roughing state of a reference: "rough_left_out" (refuse the step), "rough_not_checked"
    (no record: refuse), "rough_unchecked_allowed" (no record, the station allows it: warn), or None (every roughing
    program has a record with nothing left out)."""
    if not ref or "rough" not in ref:
        return None
    progs = list(ref.get("programs") or [])
    state = ref.get("rough_state") or {}
    bad = {pn: s for pn, s in state.items()
           if s and (s.get("unreachable") or s.get("errors") or s.get("left_out") or s.get("left_out_unknown"))}
    if bad:
        return "rough_left_out", {"programs": ", ".join(sorted(bad)),
                                  "samples": int(sum(int(s.get("unreachable") or 0) + int(s.get("left_out") or 0)
                                                     for s in bad.values()))}
    if not progs or any(pn not in state for pn in progs):
        return ("rough_unchecked_allowed" if allow_unchecked else "rough_not_checked"), {}
    return None


def _frozen(a) -> np.ndarray:
    """A read-only copy of `a` on an immutable bytes buffer: no other array shares its memory, and numpy refuses to
    set its write flag again (setflags(write=True) raises)."""
    a = np.asarray(a)
    return np.frombuffer(np.ascontiguousarray(a).tobytes(), dtype=a.dtype).reshape(a.shape)


def _frozen_grid(t: tuple) -> tuple:
    """A bound grid tuple (values, hot cells, outside bound, ...) with its arrays frozen."""
    return tuple(_frozen(a) if isinstance(a, np.ndarray) else a for a in t)


class StockModelError(ValueError):
    """A stock model that cannot stand for the stone (a value that is not a number)."""


# ------------------------------------------------------------------------------------------------ the model
# per-process LRU of the bound grids (EDT + hot cells), keyed by the padded mark bytes, cell, h, pad and the code stamp
# of the EDT: the same stock is built once (profile 2026-12-03: 13 builds, 140 s of 298 s in the EDT)
_BOUND_CACHE: "collections.OrderedDict" = collections.OrderedDict()
_BOUND_CACHE_MAX = 6
_BOUND_CODE_STAMP = "edt-fh-exact-v1"


# What the stone models were read at (studio.reuse, whole-setup reuse): None when nothing records, else a dict that
# StockModel queries fill per model (id) while a step is planned. "g": the blocks (READ_BLOCK nodes a side) of the
# bound grid whose node values or hot flags a query read (both corners of every read cell); "s": a block difference
# array of the stone nodes cylinder_gaps reads (its boxes, inclusion-exclusion, summed when the record is closed);
# "border": the outside bounds read; "other": a read the record cannot place (the part grid, the excess grid, the
# joined credit, the blank clip, the swept boxes): such a model is compared whole. Reads only: no answer changes.
READS: Optional[dict] = None
READ_BLOCK = 4


def _read_entry(model):
    e = READS.get(id(model))
    if e is None:
        b = READ_BLOCK
        e = READS[id(model)] = {"model": model, "other": False, "border": set(),
                                "g": np.zeros(tuple(-(-int(v) // b) for v in model.shape_g), bool),
                                "s": np.zeros(tuple(-(-int(v) // b) + 1 for v in model.shape), np.int32)}
    return e


def _read_cells(model, ii) -> None:
    """Note the bound grid cells ii (k, 3) read: the block of the cell's low corner. Its other corners lie in that
    block or the next one along each axis; read_blocks() adds those (one block more towards +x, +y, +z)."""
    lo = ii // READ_BLOCK
    _read_entry(model)["g"][lo[:, 0], lo[:, 1], lo[:, 2]] = True


def read_blocks(gb) -> np.ndarray:
    """The blocks a record's cells reach: each marked block and its neighbours towards +x, +y and +z."""
    out = np.array(gb, bool, copy=True)
    for ax in range(3):
        sl_to = [slice(None)] * 3
        sl_from = [slice(None)] * 3
        sl_to[ax], sl_from[ax] = slice(1, None), slice(None, -1)
        out[tuple(sl_to)] |= out[tuple(sl_from)]
    return out


def _read_boxes(model, i0, i1) -> None:
    """Note the stone node boxes [i0, i1) (k, 3) read (cylinder_gaps), as block boxes in the difference array."""
    if not len(i0):
        return
    e = _read_entry(model)
    b = READ_BLOCK
    lo = np.asarray(i0) // b
    hi = (np.asarray(i1) - 1) // b + 1
    s = e["s"]
    for cx, sx in ((lo[:, 0], 1), (hi[:, 0], -1)):
        for cy, sy in ((lo[:, 1], 1), (hi[:, 1], -1)):
            for cz, sz in ((lo[:, 2], 1), (hi[:, 2], -1)):
                np.add.at(s, (cx, cy, cz), sx * sy * sz)


def _read_other(model) -> None:
    _read_entry(model)["other"] = True


def _bound_key(mark, cell, h, pad):
    import hashlib
    m = np.ascontiguousarray(mark, dtype=bool)
    hh = hashlib.sha256(m.tobytes())
    hh.update(repr((m.shape, float(cell), float(h), int(pad), float(EDT_REACH_MM), _BOUND_CODE_STAMP)).encode())
    return hh.hexdigest()


class StockModel:
    """The stone present as the roughing simulation's voxel stock (mm, part frame), and a lower bound of the signed
    distance to it (negative in the stone).

    Voxel model: the stone is taken as the union of the balls of radius h (half a cell diagonal) about the grid nodes
    whose stock value is 0 or less. Each ball holds the cube of its node, so the union holds every cell the
    simulation counts as stone. Its resolution is the roughing step's stock cell: stone thinner than a cell between
    two nodes is not represented. The stock values themselves are not used as distances: carving keeps them lower
    bounds only (max(sdf, -tool) never rises above the depth of the deepest tool pass), so in cleared air they stay
    a few mm above 0, far below the distance to the stone. They decide which nodes are stone: a node the roughing
    cleared carries a lower bound of its distance to stone (statue.SweptBoxes; planner round 10), so a node deeper
    than h in a roughed pocket is not stone, and one within h of the wall of the pocket, or of a fin between two
    rows, is.

    Distance: at a node outside the stone, D = (distance to the nearest stone node) - h, exact for the voxel model
    (separable transform of the node set, exact up to EDT_REACH_MM and capped there, so a farther node reads as
    that far). At a point x of a cell whose 8 corners are all outside the stone: D(x) >= sum_c w_c D(g_c) - cell
    sqrt(sum_axes t (1 - t)) (D is 1-Lipschitz; docs/COLLISION.md section 8, statement 3). A point in a cell with a
    stone corner reads -h (in the stone: refused; its true distance is at most h). Outside the grid: the distance to
    the grid box plus the least border value less half a cell diagonal.

    Joined credit (`cuts`, FreeCubes; planner round 11): where a caller needs more than the bound above, the larger
    of it and the distance to the cubes the posted roughing cuts and the air around the blank do not free. That
    bound holds against all stone, the part included, so it stands beside the whole bound.

    Clip to the blank (`blank`, BlankClip; planner round 11, model skin): all stone lies in the blank the roughing
    starts from, so where a caller needs more, a point outside the blank takes the larger of the bound and its exact
    distance to the blank. Inside the blank nothing changes."""

    def __init__(self, sdf, origin, cell: float, band: float = 3.0, source: str = "", part=None,
                 allowance: float = 0.0, swept=None, cuts=None, blank=None):
        # swept: [(setup frame R, statue.SweptBoxes)] of the roughing cuts that were posted (swept_of), or none
        self.swept = list(swept or [])
        # cuts: FreeCubes of the posted roughing cuts and the air around the blank (cuts_of), or None
        self.cuts = cuts
        # blank: BlankClip of the blank the roughing starts from (no stone outside it), or None
        self.blank = blank if blank is not None and getattr(blank, "ok", False) else None
        f = np.asarray(sdf, dtype=np.float32)
        if np.isnan(f).any():
            raise StockModelError("the stock values hold {} NaN nodes: the stone there is not known".format(
                int(np.isnan(f).sum())))
        self.origin = np.asarray(origin, float)
        self.cell = float(cell)
        self.band = float(band)
        self.source = source
        self.h = self.cell * math.sqrt(3.0) / 2
        # a node value is a lower bound of the distance to the stone: under h, stone may lie inside the node's ball
        # (a fin thinner than a cell between nodes; review of 2026-11-28), so the node counts as stone
        self.stone = f < self.h
        self.allowance = float(allowance)
        self.shape = np.array(f.shape)
        self.hi = self.origin + (self.shape - 1) * self.cell
        self.part = None
        if part is not None:
            self._split_part(part)
        # the bound grids reach EDT_REACH_MM beyond the stock grid (air around it), so a body beside the stock gets
        # its distance, not the grid border's
        self.pad = int(math.ceil(EDT_REACH_MM / self.cell)) + 1
        self.origin_g = self.origin - self.pad * self.cell
        self.shape_g = self.shape + 2 * self.pad
        self.hi_g = self.origin_g + (self.shape_g - 1) * self.cell
        # the bound grids (g, hot, border_lb; part_g, part_hot, part_border_lb) are built on their first read
        # (properties below): a model only compared by its digest (studio.reuse, a re-plan that reuses its setups)
        # never builds them

    # What the model reads is frozen (_frozen: a private copy on immutable bytes, so no caller holds a view of it and
    # its write flag cannot be set again): the node sets, the bound grids (own, part, excess) and the swept boxes'
    # list and frames. studio.reuse digests a model once (_reuse_digest); the bound grids (_bound, _part_bound), the
    # node blocks (_cyl_blocks) and the excess grids (_excess) are built from them once. A new value is set whole:
    # setting one drops everything built from the old ones.
    _NODE_SETS = ("stone", "stone_all", "part_inside", "_part_mark")
    _BUILT_FROM = ("_reuse_digest", "_bound", "_part_bound", "_cyl_blocks", "_excess")

    def __setattr__(self, name, value):
        if name in StockModel._NODE_SETS or name in ("swept", "cuts", "blank", "part"):
            if name in StockModel._NODE_SETS and value is not None:
                value = _frozen(value)
            elif name == "swept":
                value = tuple((_frozen(np.asarray(R, float)), boxes) for R, boxes in (value or ()))
            for k in StockModel._BUILT_FROM:
                self.__dict__.pop(k, None)
        object.__setattr__(self, name, value)

    def __setstate__(self, d):
        # a model sent to a worker (pickle) comes back with writeable arrays: frozen again
        self.__dict__.update(d)
        for k in StockModel._NODE_SETS:
            if isinstance(self.__dict__.get(k), np.ndarray):
                self.__dict__[k] = _frozen(self.__dict__[k])
        if "swept" in self.__dict__:
            self.__dict__["swept"] = tuple((_frozen(np.asarray(R, float)), b) for R, b in (self.__dict__["swept"] or ()))
        for k in ("_bound", "_part_bound"):
            if self.__dict__.get(k) is not None:
                self.__dict__[k] = _frozen_grid(self.__dict__[k])
        for k in ("part_g", "part_hot", "part_border_lb"):        # a model pickled before the grids were lazy
            self.__dict__.pop(k, None)
        if isinstance(self.__dict__.get("_excess"), dict):
            self.__dict__["_excess"] = {key: _frozen_grid(v) for key, v in self.__dict__["_excess"].items()}

    def _bg(self):
        bg = self.__dict__.get("_bound")
        if bg is None:
            bg = self.__dict__["_bound"] = self._bound_grid(self.stone)
        return bg

    @property
    def g(self):
        return self._bg()[0]

    @property
    def hot(self):
        return self._bg()[1]

    @property
    def border_lb(self):
        return self._bg()[2]

    def _pbg(self):
        bg = self.__dict__.get("_part_bound")
        if bg is None:
            bg = self.__dict__["_part_bound"] = self._bound_grid(self._part_mark)
        return bg

    @property
    def part_g(self):
        return self._pbg()[0]

    @property
    def part_hot(self):
        return self._pbg()[1]

    @property
    def part_border_lb(self):
        return self._pbg()[2]

    def _bound_grid(self, mark):
        """Node values (distance to the marked nodes' balls), the cells with a marked corner, the outside bound. The
        arrays are frozen, so the cache and every model built from the same mark share them."""
        mark = np.pad(mark, self.pad)
        key = _bound_key(mark, self.cell, self.h, self.pad)
        hit = _BOUND_CACHE.get(key)
        if hit is not None:
            _BOUND_CACHE.move_to_end(key)
            return hit
        res = _frozen_grid(self._bound_grid_build(mark))
        _BOUND_CACHE[key] = res
        while len(_BOUND_CACHE) > _BOUND_CACHE_MAX:
            _BOUND_CACHE.popitem(last=False)
        return res

    def _bound_grid_build(self, mark):
        g = self._edt_g(mark)
        border = np.concatenate([g[0].ravel(), g[-1].ravel(), g[:, 0].ravel(), g[:, -1].ravel(), g[:, :, 0].ravel(),
                                 g[:, :, -1].ravel()])
        st = mark
        hot = (st[:-1, :-1, :-1] | st[1:, :-1, :-1] | st[:-1, 1:, :-1] | st[:-1, :-1, 1:] | st[1:, 1:, :-1] |
               st[1:, :-1, 1:] | st[:-1, 1:, 1:] | st[1:, 1:, 1:])
        # a point outside the grid: the path to any marked ball crosses the grid border
        return g, hot, max(float(border.min()) - self.h, 0.0)

    def _split_part(self, part):
        """The stone near the part as the part grown by the roughing allowance (exact mesh distance), the rest as
        voxels. A stone point x within allowance + h of the part lies in the grown part; any other stone point has
        its voxel node (within h) farther than the allowance from the part, so the voxel set keeps only the stone
        nodes farther than the allowance (and outside the part)."""
        from .. import statue as S
        from . import statue_ops as SO
        V, F = part
        self.part = S.MeshQuery(V, F, PART_QUERY_MM)      # a coarse grid: the queries reach tens of mm
        shape = tuple(int(v) for v in self.shape)
        inside = S.occupancy(V, F, self.origin, self.cell, shape)
        idx = np.argwhere(self.stone & ~inside)
        P = self.origin + idx * self.cell
        d, *_ = SO.guard_closest(self.part, P, self.allowance + 2.0 * self.cell)
        far = ~(np.isfinite(d) & (d <= self.allowance))
        keep = np.zeros(shape, bool)
        keep[tuple(idx[far].T)] = True
        self.stone_all = self.stone
        self.part_inside = inside
        self.stone = keep
        # the part's own coarse bound: nodes inside the part or within h of its surface stand for it (balls of h)
        allP = self.origin + np.argwhere(np.ones(shape, bool)) * self.cell
        dn, *_ = SO.guard_closest(self.part, allP, self.h * 1.01)
        self._part_mark = (np.isfinite(dn) & (dn <= self.h)).reshape(shape) | inside
        self.near_mm = self.allowance + self.h

    def _edt_g(self, mark, reach: Optional[float] = None) -> np.ndarray:
        from ..statue import _edt_sq
        K = int(math.ceil((EDT_REACH_MM if reach is None else reach) / self.cell))
        D = np.where(mark, np.float32(0), np.float32((K + 1) ** 2)).astype(np.float32)
        D = _edt_sq(D)
        g = (np.minimum(np.sqrt(D), np.float32(K)) * np.float32(self.cell) - np.float32(self.h)).astype(np.float32)
        g[mark] = -np.float32(self.h)
        return g

    def lower_bound(self, P, need=None) -> np.ndarray:
        """Lower bound (mm) of the signed distance from points P (..., 3) to the stone. With the part split off
        (_split_part): the smaller of the voxel bound of the far stone and the part distance less allowance + h
        (the part distance from its coarse grid, or exact where the coarse one is under `need` (..., mm): the
        exact query runs only where it can decide)."""
        P = np.asarray(P, float)
        if READS is not None and (self.part is not None or self.swept or self.cuts is not None or
                                  self.blank is not None):
            _read_other(self)
        out = self._lower_bound(P, need)
        if self.cuts is not None and need is not None:
            # the joined free cubes (FreeCubes): a lower bound of the distance to ALL stone, the part included, so
            # it stands beside the whole bound above; asked only where that is under what the caller needs. NaN
            # stays NaN (np.maximum keeps it)
            nd_ = np.broadcast_to(np.asarray(need, float), P.shape[:-1])
            ask = out < nd_
            if ask.any():
                out = np.array(out, float, copy=True)
                out[ask] = np.maximum(out[ask], self.cuts.bound(P[ask]))
        if self.blank is not None and need is not None:
            # the clip to the blank (BlankClip): outside it the exact distance to the blank, under the distance to
            # all stone; inside it -inf, so the bound there stays as it is
            nd_ = np.broadcast_to(np.asarray(need, float), P.shape[:-1])
            ask = out < nd_
            if ask.any():
                out = np.array(out, float, copy=True)
                out[ask] = np.maximum(out[ask], self.blank.bound(P[ask], nd_[ask]))
        return out

    def _lower_bound(self, P, need=None) -> np.ndarray:
        far = self._grid_bound(P, self.g, self.hot, self.border_lb)
        if self.swept and need is not None:
            # the depth of the point itself inside the boxes the posted roughing cuts sweep (exact, no node and no
            # cell involved): a second lower bound of its distance to stone, asked only where the grid bound is
            # under what the caller needs (planner round 10, DIGEST.md section B4)
            nd_ = np.broadcast_to(np.asarray(need, float), P.shape[:-1])
            ask = far < nd_
            if ask.any():
                far = far.copy()
                dep = self.swept_depth(P[ask], float(nd_[ask].max()) + 1.0)
                far[ask] = np.where(dep > 0, np.maximum(far[ask], dep), far[ask])   # outside the boxes: the grid
        if self.part is None:
            return far
        sh = P.shape[:-1]
        Pf = P.reshape(-1, 3)
        coarse = self._grid_bound(Pf, self.part_g, self.part_hot, self.part_border_lb) - self.near_mm
        if need is None:                    # the coarse bound only (no exact query)
            return np.minimum(far, coarse.reshape(sh))
        nd = np.broadcast_to(np.asarray(need, float), sh).reshape(-1)
        ask = np.nonzero(coarse < nd)[0]
        if len(ask):
            from . import statue_ops as SO
            # one query per reach (a query's cost grows with its reach): the reach decides, beyond it the coarse
            # bound stands; a point with no surface within its reach keeps the coarse bound (it may be inside)
            rq = np.ceil(nd[ask] + self.near_mm + 1.0)
            for rv in np.unique(rq):
                sel = ask[rq == rv]
                Q = Pf[sel]
                d, _, fid, W = SO.guard_closest(self.part, Q, float(rv))
                ok = np.isfinite(d) & (fid >= 0) & (d <= rv)
                if ok.any():
                    sd = SO.guard_side(self.part, Q[ok], d[ok], fid[ok], W[ok])
                    s_ = sel[ok]
                    coarse[s_] = np.maximum(coarse[s_], sd - self.near_mm)
                # no surface within the reach and outside the part by the coarse bound: at least the reach away
                far_ = sel[~ok][coarse[sel[~ok]] + self.near_mm > 0]
                coarse[far_] = np.maximum(coarse[far_], rv - self.near_mm)
        return np.minimum(far, coarse.reshape(sh))

    def swept_depth(self, P, cap: float) -> np.ndarray:
        """Distance (mm, at most cap) from points P (n, 3) to the outside of the boxes the posted roughing cuts
        sweep, the largest over the setups (each setup's union on its own: a lower bound of the depth in all of
        them together); 0 outside every one. No stone lies nearer: the boxes are inside the swept volume."""
        P = np.asarray(P, float).reshape(-1, 3)
        out = np.zeros(len(P))
        for R, boxes in self.swept:
            out = np.maximum(out, boxes.depth(P @ np.asarray(R, float).T, cap))
        return out

    # ---------------------------------------------------------------------------------------- engagement (O69)
    def _excess_grid(self, lim: float):
        """The bound grid of the nodes whose ball may hold stone more than `lim` above the part (signed part
        distance), built once per limit. Every stone point lies in the ball of radius h of a node of the whole stone
        set (stone_all: the split keeps the far nodes only); a node at unsigned part distance d holds points at
        signed distance at most d + h (the signed distance is at most the unsigned one), so the node may hold excess
        stone when d + h exceeds lim. The inside flag of the node (ray parity votes) is not used: on a part mesh that
        is not closed it can be wrong, and d + h is sound without it (review of 2026-11-30, item 3)."""
        if READS is not None:
            _read_other(self)
        key = round(float(lim), 9)
        got = self._excess.get(key) if hasattr(self, "_excess") else None
        if got is not None:
            return got
        from . import statue_ops as SO
        base = getattr(self, "stone_all", self.stone)
        idx = np.argwhere(base)
        P = self.origin + idx * self.cell
        rq = float(lim) + self.h + self.cell
        d, *_ = SO.guard_closest(self.part, P, rq)
        d = np.where(np.isfinite(d), d, np.inf)
        ex = ~(d + self.h <= lim)                       # a value that is not a number: may hold excess stone
        mark = np.zeros(base.shape, bool)
        mark[tuple(idx[ex].T)] = True
        pad = int(math.ceil(ENGAGE_REACH_MM / self.cell)) + 1
        mk = np.pad(mark, pad)
        g = self._edt_g(mk, ENGAGE_REACH_MM)
        hot = (mk[:-1, :-1, :-1] | mk[1:, :-1, :-1] | mk[:-1, 1:, :-1] | mk[:-1, :-1, 1:] | mk[1:, 1:, :-1] |
               mk[1:, :-1, 1:] | mk[:-1, 1:, 1:] | mk[1:, 1:, 1:])
        border = min(float(g[0].min()), float(g[-1].min()), float(g[:, 0].min()), float(g[:, -1].min()),
                     float(g[:, :, 0].min()), float(g[:, :, -1].min()))
        og = self.origin - pad * self.cell
        shape_g = np.array(mk.shape)
        got = (_frozen(g), _frozen(hot), max(border - self.h, 0.0),
               (og, shape_g, og + (shape_g - 1) * self.cell), int(ex.sum()))
        if not hasattr(self, "_excess"):
            self._excess = {}
        self._excess[key] = got
        return got

    def excess_meets(self, tips, axes, r: float, L: float, ball: bool, lim: float,
                     leaf: float = ENGAGE_LEAF_MM) -> np.ndarray:
        """bool per pose (tips, axes from the tip towards the spindle; part frame, mm): stone that may lie more than
        `lim` above the finished part (signed part distance) meets the cutting part. The cutting part: ball (a ball of
        radius r about t = r and the cylinder of radius r above it, flat top at t = L) or a cylinder of radius r, t in
        [0, L] (any other cutter lies inside it). Stone above t = L is not this rule's (the body clearance).

        Sound: False only when every cube of a cover of the cutting part is proven free of excess stone, the cube
        (centre x, half diagonal rho) by one of: it misses the cutter (lower bound of the distance to it over rho);
        no node that may hold excess stone lies within rho (_excess_grid, 1-Lipschitz bound); every point of it lies
        at most lim above the part (unsigned part distance at x + rho <= lim: the signed distance is at most the
        unsigned one); no stone lies within rho (the joined credit, the blank clip, the swept boxes). Other cubes are
        halved down to `leaf`; a leaf still open refuses the pose. Refused at once (each only ever refuses): a cube of
        side ENGAGE_EXIT_MM or less still open whose ball lies wholly in the cutting part and wholly more than lim
        above the part (any stone the bounds leave in it would be excess stone in the cutter); a pose with more than
        ENGAGE_MAX_OPEN open cubes. A value that is not a number refuses the pose."""
        from . import statue_ops as SO
        tips = np.asarray(tips, float).reshape(-1, 3)
        axes = np.asarray(axes, float).reshape(-1, 3)
        n = len(tips)
        flag = ~(np.isfinite(tips).all(1) & np.isfinite(axes).all(1))
        if not n:
            return flag
        if self.part is None or not (r > 0) or not (L > 0) or not math.isfinite(float(lim)):
            return np.ones(n, bool)
        g, hot, blb, frame, _ = self._excess_grid(lim)
        nrm = np.linalg.norm(axes, axis=1)
        u = axes / np.where(nrm > 0, nrm, 1.0)[:, None]
        flag |= ~(nrm > 0)
        a = np.where((np.abs(u[:, 0]) < 0.9)[:, None], np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        e1 = np.cross(u, a)
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        e2 = np.cross(u, e1)
        s0 = 2.0 * float(r)
        nz = max(int(math.ceil(float(L) / s0 - 1e-9)), 1)
        base = np.array([[0.0, 0.0, (j + 0.5) * s0] for j in range(nz)])
        off = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
        for c0 in range(0, n, 256):
            P_ = np.arange(c0, min(c0 + 256, n))
            pi = np.repeat(P_[~flag[P_]], nz)
            lc = np.tile(base, (len(pi) // nz if nz else 0, 1))
            s = s0
            while len(pi):
                rho = s * math.sqrt(3.0) / 2.0
                X = tips[pi] + e1[pi] * lc[:, :1] + e2[pi] * lc[:, 1:2] + u[pi] * lc[:, 2:3]
                # 1. the cube meets the cutting part (exact signed distance inside, a lower bound outside)
                rr = np.hypot(lc[:, 0], lc[:, 1])
                t = lc[:, 2]
                if ball:
                    tc = np.clip(t, r, max(L, r))
                    dc = np.maximum(np.hypot(rr, t - tc) - r, t - L)
                else:
                    aa, bb = rr - r, np.maximum(-t, t - L)
                    dc = np.where((aa <= 0) & (bb <= 0), np.maximum(aa, bb),
                                  np.hypot(np.maximum(aa, 0.0), np.maximum(bb, 0.0)))
                k = ~(dc > rho)
                # 2. a node that may hold excess stone within rho
                k[k] = ~(self._grid_bound(X[k], g, hot, blb, frame) > rho)
                # 3. the cube lies at most lim above the part (unsigned distance); the signed one for the early exit
                sd = np.full(len(X), np.inf)
                if k.any():
                    sd_, _ = SO.guard_signed(self.part, X[k], float(lim) + 2.0 * rho + 1.0)
                    sd[k] = sd_
                    k[k] = ~(np.isfinite(sd_) & (np.abs(sd_) + rho <= lim))
                # 4. no stone within rho at all (the credits)
                if k.any() and (self.cuts is not None or self.blank is not None or self.swept):
                    Xk = X[k]
                    cr = np.full(len(Xk), -np.inf)
                    if self.cuts is not None:
                        cr = np.maximum(cr, self.cuts.bound(Xk))
                    if self.blank is not None:
                        cr = np.maximum(cr, self.blank.bound(Xk, np.full(len(Xk), rho)))
                    if self.swept:
                        cr = np.maximum(cr, self.swept_depth(Xk, rho + 1.0))
                    k[k] = ~(cr > rho)
                if s <= ENGAGE_EXIT_MM + 1e-9 and k.any():
                    deep = k & (dc + rho <= 0) & ~(sd - rho <= lim)        # NaN or inf part distance: refused
                    flag[np.unique(pi[deep])] = True
                pi, lc = pi[k], lc[k]
                if s <= leaf + 1e-9:
                    flag[pi] = True
                    break
                if len(pi):
                    many = np.bincount(pi - c0, minlength=len(P_)) * 8 > ENGAGE_MAX_OPEN
                    flag[P_[many]] = True
                keep = ~flag[pi]                    # a refused pose needs no further look
                pi, lc = pi[keep], lc[keep]
                s /= 2.0
                pi = np.repeat(pi, 8)
                lc = (lc[:, None, :] + off[None] * (s / 2.0)).reshape(-1, 3)
        return flag

    def _note_grid_read(self, P, og, shape_g, g, frame, border_lb) -> None:
        """Record (READS) what a _grid_bound read of the points P (n, 3) reads: the cells of the model's own bound
        grid (the numpy path's cell index, which the compiled twin reads too) and the outside bound; any other grid
        (the part grid, the excess grid) is a read the record cannot place."""
        own = self.__dict__.get("_bound")                  # not built: g is another grid (no build here)
        pb = self.__dict__.get("_part_bound")              # grids are shared by mark: the part's may be the same object
        if frame is None and own is not None and g is own[0] and not (pb is not None and g is pb[0]):
            with np.errstate(invalid="ignore"):
                u = (P - og) / self.cell
                i0 = np.floor(np.where(np.isfinite(u), u, -1.0)).astype(np.int64)
            inside = np.all((i0 >= 0) & (i0 < shape_g - 1), axis=1)
            _read_cells(self, i0[inside])
            if (~inside).any():
                _read_entry(self)["border"].add(float(border_lb))
        else:
            _read_other(self)

    def _grid_bound(self, P, g, hot, border_lb, frame=None) -> np.ndarray:
        # frame: (origin, shape, far corner) of a grid padded otherwise than by self.pad (the excess grid)
        og, shape_g, hi_g = frame if frame is not None else (self.origin_g, self.shape_g, self.hi_g)
        P = np.asarray(P, float)
        sh = P.shape[:-1]
        P = P.reshape(-1, 3)
        if READS is not None:
            # recorded before either path runs (the compiled one below returns early): every read is in the record
            self._note_grid_read(P, og, shape_g, g, frame, border_lb)
        fn = _core_grid_bound()
        if fn is not None and len(P) and g.dtype == np.float32 and g.ndim == 3 and hot.dtype == np.bool_ and \
                tuple(g.shape) == tuple(int(s) for s in shape_g) and \
                tuple(hot.shape) == tuple(int(s) - 1 for s in shape_g):
            # the compiled twin of the numpy code below (partfield.cpp stone_grid_bound): the same operations in the
            # same order, so the same doubles; the points outside the grid's cells are read here as below
            og_ = np.asarray(og, float)
            out, inside = fn(np.ascontiguousarray(P), np.ascontiguousarray(g), np.ascontiguousarray(hot),
                             float(og_[0]), float(og_[1]), float(og_[2]), self.cell, self.h,
                             _bound_threads(len(P)))
            if not inside.all():
                q = P[~inside]
                d = np.linalg.norm(np.maximum(np.maximum(og - q, q - hi_g), 0.0), axis=1)
                out[~inside] = d + border_lb
            return out.reshape(sh)
        out = np.empty(len(P))
        f = g
        with np.errstate(invalid="ignore"):
            u = (P - og) / self.cell
            i0 = np.floor(np.where(np.isfinite(u), u, -1.0)).astype(np.int64)
        inside = np.all((i0 >= 0) & (i0 < shape_g - 1), axis=1)
        if (~inside).any():
            q = P[~inside]
            d = np.linalg.norm(np.maximum(np.maximum(og - q, q - hi_g), 0.0), axis=1)
            out[~inside] = d + border_lb
        if inside.any():
            every = bool(inside.all())
            ii = i0 if every else i0[inside]
            t = (u if every else u[inside]) - ii
            x, y, z = ii[:, 0], ii[:, 1], ii[:, 2]
            tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
            # the 8 corners read from the flat grid (one index, 8 offsets): the same float32 values as f[x, y, z]
            # and its neighbours, so every product and sum below is the one the 3-index read gave (2026-12-05)
            ff = f.reshape(-1)
            sy_, sz_ = f.shape[1] * f.shape[2], f.shape[2]
            b = (x * f.shape[1] + y) * sz_ + z
            mx, my, mz = 1 - tx, 1 - ty, 1 - tz
            c00 = ff.take(b) * mx + ff.take(b + sy_) * tx
            c01 = ff.take(b + 1) * mx + ff.take(b + sy_ + 1) * tx
            c10 = ff.take(b + sz_) * mx + ff.take(b + sy_ + sz_) * tx
            c11 = ff.take(b + sz_ + 1) * mx + ff.take(b + sy_ + sz_ + 1) * tx
            v = (c00 * my + c10 * ty) * mz + (c01 * my + c11 * ty) * tz
            err = self.cell * np.sqrt((t * (1 - t)).sum(axis=1))
            hb = hot.reshape(-1).take((x * hot.shape[1] + y) * hot.shape[2] + z)
            val = np.where(hb, -self.h, v - err)
            if every:
                out = val
            else:
                out[inside] = val
        return out.reshape(sh)


# ------------------------------------------------------------------------------------------------ joined credit
# The roughing's free space as one set (planner round 11; outputs/2026-11-28/planner10/PROGRESS_STONE.md). The depth
# of a point inside ONE swept solid is at most the tool radius, under any body radius plus its clearance, so the
# free space has to be joined: the sweeps with each other, across setups, and with the air around the blank.
#
# 1. A credited solid is convex and holds no stone: the cutting part of the tool (the full disc from the height
#    where the cutter holds it, statue.cutter_full_disc, up to the flute length the tool states), eroded by the
#    roughing's path tolerance plus the record's rounding, swept along one POSTED piece (rough_posted) in the
#    plane normal to its setup's axis: a stadium prism. If the true path stays within tol of the posted move, every
#    chord point has a true tool position within tol, and the tool eroded by tol at the chord point lies inside it.
#    Two prisms of one setup whose rows are closer than two radii add a pair box (in the frame of piece i, with
#    piece j on one side, its ends at v = va, vb, max <= 2 r: u in the common range, v in [-r, min(va, vb) + r],
#    w in the common range lies in the union of the two prisms; a point with v <= r is within r of piece i, one
#    with v > r within r of piece j at the same u). Rows 18 mm apart with a 20 mm tool overlap by 2 mm only.
# 2. A cube of the lattice is free when its 8 corners lie in ONE solid (then the cube does), or when its centre is
#    outside the blank (ray parity and the pseudo-normal sign agree) and farther than half its diagonal from the
#    blank's surface. All stone lies in the cubes that are not free (stone lies in the blank).
# 3. C = the union of the cubes that are not free. D(x)^2 - |x|^2 = min over c in C of (|c|^2 - 2 x.c) is concave,
#    and so is min(D^2, cap^2) - |x|^2; with the trilinear weights of a lattice cell of side s,
#    D(x)^2 >= sum_c w_c F_c - s^2 sum_axes t (1 - t), F_c = min(D^2, cap^2) at the cube centres, exact from a
#    separable transform with the per-axis gap max(|k| - 1/2, 0) s (the distance from a centre to a whole cube).
# Nothing is credited for: a piece not in the posted list, a piece under a dropped run, a piece off the setup's
# levels or not normal to its axis, a value that is not a number, a tool without a stated flute length, a roughing
# without a path tolerance.
class CutSolids:
    """Convex solids (part frame, mm) the posted roughing cuts swept: kind 0 a stadium prism (the segment u in
    [0, L] at v = 0, radius r, w in [w0, w1]: par [L, r, w0, w1, 0, 0]), kind 1 a box (par [u0, u1, v0, v1, w0,
    w1]), in the frame rows R (u, v, w) about the origin o: local = R (x - o)."""

    def __init__(self):
        self.kind: List[int] = []
        self.R: List[np.ndarray] = []
        self.o: List[np.ndarray] = []
        self.par: List[np.ndarray] = []

    def __len__(self) -> int:
        return len(self.kind)

    def add(self, kind: int, R, o, par) -> None:
        self.kind.append(int(kind))
        self.R.append(np.asarray(R, float))
        self.o.append(np.asarray(o, float))
        self.par.append(np.asarray(par, float))

    def inside(self, k: int, X) -> np.ndarray:
        """Points X (n, 3) in solid k (closed; the eroded radius keeps a margin far above rounding)."""
        Y = (np.asarray(X, float) - self.o[k]) @ self.R[k].T
        p = self.par[k]
        if self.kind[k] == 0:
            t = np.clip(Y[:, 0], 0.0, p[0])
            return ((Y[:, 0] - t) ** 2 + Y[:, 1] ** 2 <= p[1] * p[1]) & (Y[:, 2] >= p[2]) & (Y[:, 2] <= p[3])
        return ((Y[:, 0] >= p[0]) & (Y[:, 0] <= p[1]) & (Y[:, 1] >= p[2]) & (Y[:, 1] <= p[3]) &
                (Y[:, 2] >= p[4]) & (Y[:, 2] <= p[5]))

    def aabb(self, k: int) -> Tuple[np.ndarray, np.ndarray]:
        p = self.par[k]
        if self.kind[k] == 0:
            lo, hi = np.array([-p[1], -p[1], p[2]]), np.array([p[0] + p[1], p[1], p[3]])
        else:
            lo, hi = p[[0, 2, 4]], p[[1, 3, 5]]
        C = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
        W = C @ self.R[k] + self.o[k]
        return W.min(0), W.max(0)


def _not_dropped(posted, drop, tol: float = 1e-5) -> Optional[np.ndarray]:
    """Per posted piece: True unless a dropped piece (rough_cut_report "drop": a posted run that hangs on a move
    the plan does not post) lies on it. A dropped run is a sub-run of a posted piece; the whole piece is left out.
    None when a dropped run lies on no single posted piece: which stone it left is not known, so its setup earns no
    credit (review of 2026-11-30, item 8)."""
    keep = np.ones(len(posted), bool)
    if not len(drop):
        return keep
    if not len(posted):
        return None
    A, B = posted[:, :3], posted[:, 3:]
    d = B - A
    L2 = np.maximum((d * d).sum(1), 1e-300)
    for q in drop:
        on = np.ones(len(posted), bool)
        for X in (q[:3], q[3:]):
            t = np.clip(((X - A) * d).sum(1) / L2, 0.0, 1.0)
            on &= np.linalg.norm(A + t[:, None] * d - X, axis=1) <= tol
        if not on.any():
            return None
        keep &= ~on
    return keep


def cut_solids(setups, radius: float, flute: float, lift: float, tol: float) -> CutSolids:
    """The credited solids of the posted roughing cuts (module text, item 1). setups: [(R, levels, posted, drop)]
    per roughing setup: R the setup frame (rows x', y', the tool axis z' from the tip towards the spindle), levels
    the z' of its generated levels, posted and drop (m, 6) the record's pieces (tool tips, part frame). radius,
    flute and lift: the cutter's full disc from lift to flute above the tip (flute: the tool's stated flute length);
    tol: the path tolerance plus the record's rounding."""
    out = CutSolids()
    vals = [radius, flute, lift, tol]
    if not all(v is not None and math.isfinite(float(v)) for v in vals) or tol < 0:
        return out
    r = float(radius) - float(tol)
    w0, w1 = float(lift) + float(tol), float(flute) - float(tol)
    if not (r > 0 and w1 > w0):
        return out
    for R, levels, posted, drop in setups:
        R = np.asarray(R, float)
        zs = np.asarray(levels, float).reshape(-1)
        P = np.asarray(posted, float).reshape(-1, 6)
        Dp = np.asarray(drop, float).reshape(-1, 6) if drop is not None and len(drop) else np.zeros((0, 6))
        if not len(P) or not len(zs) or not np.isfinite(R).all():
            continue
        if not np.isfinite(Dp).all():              # a dropped piece that is not a number: nothing of the setup
            continue
        with np.errstate(invalid="ignore", over="ignore"):
            nd = _not_dropped(P, Dp)
        if nd is None:                             # a dropped run on no single posted piece: nothing of the setup
            continue
        ok = np.isfinite(P).all(1) & nd
        with np.errstate(invalid="ignore", over="ignore"):
            a, b = P[:, :3] @ R.T, P[:, 3:] @ R.T  # setup frame (a piece that is not a number is not selected)
        on_level = np.abs(a[:, 2:3] - zs[None, :]).min(1) <= 1e-4
        planar = np.abs(b[:, 2] - a[:, 2]) <= 1e-6
        sel = np.nonzero(ok & on_level & planar)[0]
        if not len(sel):
            continue
        a, b, A = a[sel], b[sel], P[sel, :3]
        d2 = b[:, :2] - a[:, :2]
        L = np.linalg.norm(d2, axis=1)
        u2 = np.where(L[:, None] > 1e-9, d2 / np.maximum(L, 1e-300)[:, None], [[1.0, 0.0]])
        L = np.where(L > 1e-9, L, 0.0)
        Rs = []
        for k in range(len(sel)):
            Ru = np.array([[u2[k, 0], u2[k, 1], 0.0], [-u2[k, 1], u2[k, 0], 0.0], [0.0, 0.0, 1.0]]) @ R
            Rs.append(Ru)
            out.add(0, Ru, A[k], [L[k], r, w0, w1, 0.0, 0.0])
        # pair boxes: piece j beside piece i (one side, both ends within 2 r of i's line), heights that meet
        z = a[:, 2]
        for i in range(len(sel)):
            if L[i] <= 0:
                continue
            j = np.arange(i + 1, len(sel))
            j = j[np.abs(z[j] - z[i]) < w1 - w0]
            if not len(j):
                continue
            ui = np.array([u2[i, 0], u2[i, 1]])
            vi = np.array([-u2[i, 1], u2[i, 0]])
            ea, eb = a[j, :2] - a[i, :2], b[j, :2] - a[i, :2]
            ua, ub, va, vb = ea @ ui, eb @ ui, ea @ vi, eb @ vi
            sgn = np.where((va >= 0) & (vb >= 0), 1.0, np.where((va <= 0) & (vb <= 0), -1.0, 0.0))
            va, vb = va * sgn, vb * sgn
            u0, u1 = np.maximum(np.minimum(ua, ub), 0.0), np.minimum(np.maximum(ua, ub), L[i])
            near = np.minimum(va, vb)
            dz = z[j] - z[i]
            lo_w, hi_w = np.maximum(w0, dz + w0), np.minimum(w1, dz + w1)
            good = (sgn != 0) & (np.maximum(va, vb) <= 2 * r) & (near > 0) & (u1 > u0) & (hi_w > lo_w)
            for jj in np.nonzero(good)[0]:
                Rb = Rs[i] if sgn[jj] > 0 else Rs[i] * np.array([[1.0], [-1.0], [1.0]])
                out.add(1, Rb, A[i], [u0[jj], u1[jj], -r, near[jj] + r, lo_w[jj], hi_w[jj]])
    return out


class FreeCubes:
    """The free cubes of the roughing (module text, item 2) and the lower bound of the distance to stone they give
    (item 3). Built when first asked (bound): solids (CutSolids), the blank as a closed mesh (V, F) (the stock the
    roughing starts from), the cube side and the reach (both software values)."""

    BLOCK = 4               # cubes per block side for the air test far from the blank's surface
    CHUNK = 2_000_000       # corner points per inside test at most

    def __init__(self, solids: CutSolids, blank, cube: float = CUBE_MM, reach: float = CUBE_REACH_MM):
        self.solids = solids
        self.blank = blank
        self.s = float(cube)
        self.reach = float(reach)
        self.built = False
        self.stats: Dict[str, float] = {}
        # the air test (_mark_air) reads the blank's inside by ray parity and pseudo-normals: sound for a closed,
        # consistently oriented mesh only. Any other blank: no free cube at all (bound is -inf; review of 2026-11-30,
        # item 4)
        V, F = np.asarray(blank[0], float), np.asarray(blank[1], np.int64)
        self.ok = bool(len(F)) and bool(np.isfinite(V).all()) and _closed_oriented(V, F)

    # -- item 2
    def _lattice(self):
        V = np.asarray(self.blank[0], float)
        lo, hi = V.min(0), V.max(0)
        n = np.maximum(np.ceil((hi - lo) / self.s).astype(int) + 1, 1)
        return lo, n                                  # cube centres lo + i s, i < n: they cover the blank's box

    def _mark_solids(self, free, oc) -> None:
        s = self.s
        c0 = oc - s / 2                               # corner (i, j, k) at c0 + (i, j, k) s, 0 <= i <= n
        n = np.array(free.shape)
        S = self.solids
        for k in range(len(S)):
            lo, hi = S.aabb(k)
            i0 = np.maximum(np.ceil((lo - c0) / s - 1e-9).astype(int), 0)
            i1 = np.minimum(np.floor((hi - c0) / s + 1e-9).astype(int), n)
            if np.any(i1 - i0 < 1):
                continue
            ext = i1 - i0 + 1
            ax = int(np.argmax(ext))
            per = max(int(self.CHUNK // max(int(np.prod(ext)) // int(ext[ax]), 1)), 2)
            for a in range(int(i0[ax]), int(i1[ax]), per - 1):
                j0, j1 = i0.copy(), i1.copy()
                j0[ax], j1[ax] = a, min(a + per - 1, int(i1[ax]))
                g = [np.arange(j0[t], j1[t] + 1) for t in range(3)]
                X = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3) * s + c0
                ins = S.inside(k, X).reshape(tuple(len(x) for x in g))
                cub = (ins[:-1, :-1, :-1] & ins[1:, :-1, :-1] & ins[:-1, 1:, :-1] & ins[:-1, :-1, 1:] &
                       ins[1:, 1:, :-1] & ins[1:, :-1, 1:] & ins[:-1, 1:, 1:] & ins[1:, 1:, 1:])
                if cub.any():
                    free[j0[0]:j1[0], j0[1]:j1[1], j0[2]:j1[2]] |= cub

    def _mark_air(self, free, oc) -> None:
        """Cubes whose centre is outside the blank (ray parity, and the pseudo-normal sign near the surface: both
        must say so) and farther than half a cube diagonal from its surface."""
        from .. import statue as S
        from . import statue_ops as SO
        V, F = np.asarray(self.blank[0], float), np.asarray(self.blank[1], np.int64)
        s, n = self.s, np.array(free.shape)
        shape = tuple(int(v) for v in n)
        hd = s * math.sqrt(3.0) / 2
        votes = np.zeros(shape, np.int8)
        for axis in range(3):                                            # ray parity along x, y and z
            votes += S._axis_parity(V, F, np.asarray(oc, float), s, shape, axis).view(np.int8)
        out = votes == 0                                                 # all three rays say outside
        del votes
        q = S.MeshQuery(V, F, max(2.0 * s, 4.0))
        B = self.BLOCK
        nb = tuple(int(v) for v in -(-n // B))
        bidx = np.argwhere(np.ones(nb, bool))
        bc = oc + (bidx * B + (B - 1) / 2.0) * s                        # block centres
        hb = (B - 1) * s * math.sqrt(3.0) / 2                            # block centre to its farthest cube centre
        rb = hb + hd + s
        far = np.ones(len(bc), bool)
        for a in range(0, len(bc), 500_000):
            d, *_ = SO.guard_closest(q, bc[a:a + 500_000], rb)
            far[a:a + 500_000] = ~(d <= hb + hd)                        # every cube ball of the block is clear
        far = far.reshape(nb)
        # the blocks whose cubes all lie outside by every ray (padded with "outside" past the lattice's end)
        pad_out = np.pad(out, [(0, nb[t] * B - shape[t]) for t in range(3)], constant_values=True)
        all_out = pad_out.reshape(nb[0], B, nb[1], B, nb[2], B).all(axis=(1, 3, 5))
        del pad_out

        def up(m):
            return np.repeat(np.repeat(np.repeat(m, B, 0), B, 1), B, 2)[:shape[0], :shape[1], :shape[2]]
        free |= up(far & all_out)
        idx = np.argwhere(up(~far) & out)
        if len(idx):
            P = oc + idx * s
            rq = 2 * hb + hd + 2 * s
            for a in range(0, len(P), 500_000):
                Pa = P[a:a + 500_000]
                d, _, fid, W = SO.guard_closest(q, Pa, rq)
                ok = np.isfinite(d) & (fid >= 0) & (d > hd)
                if ok.any():
                    sd = SO.guard_side(q, Pa[ok], d[ok], fid[ok], W[ok])
                    good = np.zeros(len(Pa), bool)
                    good[np.nonzero(ok)[0][sd > hd]] = True
                    ia = idx[a:a + 500_000][good]
                    free[tuple(ia.T)] = True
        self.stats["air_cubes"] = float(out.sum())

    # -- item 3
    @staticmethod
    def _gap_pass(D: np.ndarray, K: int, axis: int) -> np.ndarray:
        """min over |k| <= K of D shifted by k along `axis` plus (2|k| - 1)^2 (k != 0): the squared per-axis gap
        from a cube centre to a whole cube k cubes away, in (s/2)^2 units (uint16, no overflow for K <= 90)."""
        out = D.copy()
        n = D.shape[axis]
        for k in range(1, min(K, n - 1) + 1):
            g = np.uint16((2 * k - 1) ** 2)
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[axis], hi[axis] = slice(0, n - k), slice(k, n)
            lo, hi = tuple(lo), tuple(hi)
            np.minimum(out[lo], D[hi] + g, out=out[lo])
            np.minimum(out[hi], D[lo] + g, out=out[hi])
        return out

    def build(self) -> None:
        if not self.ok:
            raise ValueError("FreeCubes: the blank is not a closed, consistently oriented mesh: no free cubes")
        import time as _time
        t0 = _time.perf_counter()
        oc, n = self._lattice()
        free = np.zeros(tuple(int(v) for v in n), bool)
        self._mark_solids(free, oc)
        n_cut = int(free.sum())
        self._mark_air(free, oc)
        s = self.s
        K = min(int(math.ceil(self.reach / s)), 90)
        self.cap = (K + 0.5) * s
        big = np.uint16((2 * K + 1) ** 2)
        pad = K + 1
        stone = ~free
        if stone.any():
            ii = np.argwhere(stone)
            self.box_lo = oc + ii.min(0) * s - s / 2
            self.box_hi = oc + ii.max(0) * s + s / 2
        else:
            self.box_lo = self.box_hi = None
        D = np.pad(np.where(stone, np.uint16(0), big).astype(np.uint16), pad, constant_values=big)
        for axis in range(3):
            D = self._gap_pass(D, K, axis)
        self.F = np.minimum(D, big)
        self.og = oc - pad * s
        self.shape_g = np.array(self.F.shape)
        self.free = free
        self.oc = oc
        self.built = True
        self.stats.update({"cube_mm": s, "cubes": float(free.size), "free_cut": float(n_cut),
                           "free": float(free.sum()), "solids": float(len(self.solids)),
                           "build_s": round(_time.perf_counter() - t0, 1)})

    def bound(self, P) -> np.ndarray:
        """Lower bound (mm) of the distance from points P (..., 3) to the stone (module text, item 3); -inf for a
        point that is not a number (no credit), and everywhere for a blank that is not closed and oriented."""
        P = np.asarray(P, float)
        sh = P.shape[:-1]
        P = P.reshape(-1, 3)
        out = np.full(len(P), -np.inf)
        if not self.ok:
            return out.reshape(sh)
        if not self.built:
            self.build()
        fin = np.isfinite(P).all(1)
        if self.box_lo is None:
            out[fin] = self.cap
            return out.reshape(sh)
        s = self.s
        u = (P - self.og) / s
        i0 = np.floor(np.where(fin[:, None], u, 0.0)).astype(np.int64)
        inside = fin & np.all((i0 >= 0) & (i0 < self.shape_g - 1), axis=1)
        outer = fin & ~inside
        if outer.any():
            q = P[outer]
            out[outer] = np.linalg.norm(np.maximum(np.maximum(self.box_lo - q, q - self.box_hi), 0.0), axis=1)
        if inside.any():
            ii = i0[inside]
            t = u[inside] - ii
            x, y, z = ii[:, 0], ii[:, 1], ii[:, 2]
            tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
            f = self.F
            acc = np.zeros(len(ii))
            for dx, wx in ((0, 1 - tx), (1, tx)):
                for dy, wy in ((0, 1 - ty), (1, ty)):
                    for dz, wz in ((0, 1 - tz), (1, tz)):
                        acc += wx * wy * wz * f[x + dx, y + dy, z + dz]
            B = acc * (s * s / 4.0) - s * s * (t * (1 - t)).sum(1)
            out[inside] = np.sqrt(np.maximum(B, 0.0)) * (1.0 - 1e-12) - 1e-9
        return out.reshape(sh)


def cuts_of(ref: Optional[dict], results, tool, blank) -> Optional[FreeCubes]:
    """The FreeCubes of a roughing chain (module text): the record's posted pieces per setup (not its dropped
    runs), the setups' frames and levels (the chain's statue.RoughResult per setup), the tool's cutting part (the
    full disc from statue.cutter_full_disc, up to the flute length the tool states: none stated, no credit), the
    path tolerance of step_ref plus the record's rounding, and the blank (V, F). None when nothing is credited."""
    if not ref or "rough" not in ref or blank is None:
        return None
    tol = ref.get("rough_tol")
    if tol is None or not math.isfinite(float(tol)):
        return None
    from .. import statue as S
    fl = float(getattr(tool, "flute_length", 0.0) or 0.0)
    if not (fl > 0 and math.isfinite(fl)):
        return None
    try:
        cutter = S.cutter_from_tool(tool)
    except ValueError:
        return None
    lift = S.cutter_full_disc(cutter)
    if lift is None:
        return None
    fl = min(fl, float(cutter.stickout))
    state = [s for s in (ref.get("rough_state") or {}).values() if s and s.get("cuts")]
    setups = []
    for k, r in enumerate(results):
        rc = getattr(r, "row_cuts", None)
        if rc is None:
            continue
        posted, drop = [], []
        for s_ in state:
            e = s_["cuts"].get(str(k)) or {}
            posted += list(e.get("posted") or [])
            drop += list(e.get("drop") or [])
        if posted:
            setups.append((np.asarray(r.setup.frame, float), [float(z) for z, _ in rc[2]], posted, drop))
    if not setups:
        return None
    sol = cut_solids(setups, float(cutter.radius), fl, float(lift), float(tol) + CUT_ROUND_MM)
    if not len(sol):
        return None
    fc = FreeCubes(sol, blank)
    return fc if fc.ok else None                  # a blank that is not closed and oriented: no free cubes (item 4)


def _blank_mesh(blank: str, stock) -> Optional[tuple]:
    """The stock the roughing chain starts from as a closed mesh (V, F), as statue_ops._rough_chain reads it: the
    blank STL, else the station's stock box; None when neither is there."""
    from .. import statue as S
    if blank:
        from . import cam
        return S.weld(cam.load_stl(S.expand_data_path(str(blank))))
    try:
        lo = [float(stock[k]) for k in ("xmin", "ymin", "zmin")]
        hi = [float(stock[k]) for k in ("xmax", "ymax", "zmax")]
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in lo + hi):
        return None
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    F = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
                  [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    return V, F


class BlankClip:
    """All stone lies in the blank the roughing starts from (_blank_mesh: the blank STL as the job states it, else
    the stock box), so outside the blank the distance to the stone is at least the distance to the blank (planner
    round 11, model skin). bound(P, need) is that exact mesh distance where a point is outside the blank, and -inf
    (no credit) everywhere else: inside the blank, on its surface, within MIN_MM of it, farther than the reach from
    it, or not a number. Outside needs two independent tests to agree: the sign of the angle-weighted pseudo-normal
    at the closest point (statue_ops.guard_side, exact for a closed, consistently oriented mesh) and the crossing
    parity of a ray along +z (RAY_SHIFT off the point; the surface is farther than MIN_MM, so the shifted start lies
    on the same side). A mesh that is not closed and consistently oriented, or has a face of no area, gives no
    credit at all. The clip never lowers a bound, and inside the blank it changes nothing (the fin rule of the grid
    stays binding there)."""

    BUCKET_MM = 8.0                 # xy bucket of the ray test (speed only)
    RAY_SHIFT = (1.7e-4, 2.9e-4)    # mm, the ray's start off the point in x and y (no ray along an edge by design)
    MIN_MM = 1e-3                   # a point nearer the blank's surface than this gets no credit
    MISS_MM = 16.0                  # the second reach past ceil(need) + 1, for points the ray puts outside (speed)

    def __init__(self, V, F):
        V = np.asarray(V, float)
        F = np.asarray(F, np.int64)
        self.ok = bool(len(F)) and bool(np.isfinite(V).all()) and _closed_oriented(V, F)
        if not self.ok:
            return
        from .. import statue as S
        self.q = S.MeshQuery(V, F, PART_QUERY_MM)
        A = V[F]
        self.A = A
        self.lo = A[..., :2].reshape(-1, 2).min(0) - 1.0
        bs = self.BUCKET_MM
        mn = np.floor((A[..., :2].min(1) - self.lo) / bs).astype(np.int64)
        mx = np.floor((A[..., :2].max(1) - self.lo) / bs).astype(np.int64)
        self.nb = mx.max(0) + 1
        w = mx - mn + 1
        cnt = w[:, 0] * w[:, 1]
        tri = np.repeat(np.arange(len(A)), cnt)
        loc = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        bx = mn[tri, 0] + loc // w[tri, 1]
        by = mn[tri, 1] + loc % w[tri, 1]
        key = bx * self.nb[1] + by
        order = np.argsort(key, kind="stable")
        self.tri = tri[order]
        self.start = np.searchsorted(key[order], np.arange(int(self.nb[0] * self.nb[1]) + 1))

    def outside_parity(self, P) -> np.ndarray:
        """True where a ray along +z from P (shifted by RAY_SHIFT) crosses the blank's faces an even number of
        times; P finite (n, 3)."""
        P = np.asarray(P, float).reshape(-1, 3)
        out = np.ones(len(P), bool)
        qx = P[:, 0] + self.RAY_SHIFT[0]
        qy = P[:, 1] + self.RAY_SHIFT[1]
        b = np.floor((np.stack([qx, qy], 1) - self.lo) / self.BUCKET_MM).astype(np.int64)
        ing = np.all((b >= 0) & (b < self.nb), axis=1)              # off the buckets: no face above or below
        ids = np.nonzero(ing)[0]
        for a in range(0, len(ids), 100_000):
            ii = ids[a:a + 100_000]
            key = b[ii, 0] * self.nb[1] + b[ii, 1]
            s0, s1 = self.start[key], self.start[key + 1]
            cnt = s1 - s0
            pi = np.repeat(ii, cnt)
            tj = self.tri[np.repeat(s0, cnt) + np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)]
            T = self.A[tj]
            x, y = qx[pi], qy[pi]
            ax_, ay_, bx_, by_, cx_, cy_ = T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1], T[:, 2, 0], T[:, 2, 1]
            w0 = (bx_ - ax_) * (y - ay_) - (by_ - ay_) * (x - ax_)      # edge a b: the weight of c
            w1 = (cx_ - bx_) * (y - by_) - (cy_ - by_) * (x - bx_)      # edge b c: the weight of a
            w2 = (ax_ - cx_) * (y - cy_) - (ay_ - cy_) * (x - cx_)      # edge c a: the weight of b
            hit = ((w0 > 0) & (w1 > 0) & (w2 > 0)) | ((w0 < 0) & (w1 < 0) & (w2 < 0))
            ar = np.where(hit, w0 + w1 + w2, 1.0)
            zt = (w1 * T[:, 0, 2] + w2 * T[:, 1, 2] + w0 * T[:, 2, 2]) / ar
            cross = hit & (zt > P[pi, 2])
            par = np.bincount(np.searchsorted(ii, pi[cross]), minlength=len(ii)) % 2
            out[ii] = par == 0
        return out

    def bound(self, P, need) -> np.ndarray:
        """Lower bound (mm) of the distance from points P (..., 3) to the stone from the blank alone: the exact
        distance to the blank where both tests say outside and the surface is within the reach ceil(need) + 1, or
        within MISS_MM more where the ray says outside; -inf elsewhere."""
        P = np.asarray(P, float)
        sh = P.shape[:-1]
        P = P.reshape(-1, 3)
        out = np.full(len(P), -np.inf)
        if not self.ok or not len(P):
            return out.reshape(sh)
        nd =np.broadcast_to(np.asarray(need, float), sh).reshape(-1)
        fin = np.isfinite(P).all(1) & np.isfinite(nd)
        rq = np.where(fin, np.maximum(np.ceil(np.where(fin, nd, 0.0)) + 1.0, 1.0), 0.0)
        for rv in np.unique(rq[fin]):
            sel = np.nonzero(fin & (rq == rv))[0]
            self._credit(P, sel, float(rv), out)
            # no face within the reach and outside by the ray: once more at a longer reach (the voxel skin reaches
            # a few mm past the blank, beyond a small need); both tests still have to agree
            miss = sel[~(out[sel] > -np.inf)]
            if len(miss):
                miss = miss[self.outside_parity(P[miss])]
                if len(miss):
                    self._credit(P, miss, float(rv) + self.MISS_MM, out)
        return out.reshape(sh)

    def _credit(self, P, sel, rv: float, out) -> None:
        """out[sel] = the exact distance to the blank where a face lies within rv and both tests say outside."""
        from . import statue_ops as SO
        Q = P[sel]
        d, _, fid, W = SO.guard_closest(self.q, Q, rv)
        ok = np.isfinite(d) & (fid >= 0) & (d <= rv) & (d > self.MIN_MM)
        if not ok.any():
            return
        sd = SO.guard_side(self.q, Q[ok], d[ok], fid[ok], W[ok])
        k = np.nonzero(ok)[0][sd > self.MIN_MM]
        if not len(k):
            return
        k = k[self.outside_parity(Q[k])]
        out[sel[k]] = d[k] * (1.0 - 1e-12) - 1e-9


def _closed_oriented(V, F) -> bool:
    """Every directed edge once and its reverse once (a closed, consistently oriented mesh), every face of area."""
    if F.ndim != 2 or F.shape[1] != 3 or F.min() < 0 or F.max() >= len(V):
        return False
    T = V[F]
    if not (np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) > 0).all():
        return False
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n = np.int64(len(V))
    fw = E[:, 0] * n + E[:, 1]
    bw = E[:, 1] * n + E[:, 0]
    if len(np.unique(fw)) != len(fw):
        return False
    return bool(np.array_equal(np.sort(fw), np.sort(bw)))


_MODELS: Dict[str, Optional[StockModel]] = {}


def _tools_of(station) -> dict:
    from .core import lc
    if station.tool_library:
        return {t.id: t for t in lc.read_tool_library(station.tool_library).tools}
    return {t.id: t for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)}


def swept_of(ref: Optional[dict], results) -> list:
    """The swept boxes of a roughing chain for the stone model, per cut (planner round 10 stage 2): for each setup
    the boxes inside the volume the tool's flutes sweep along the cuts the roughing record lists as posted
    (record_rough `cuts`, "posted"; statue_ops.rough_credit) and nothing else. A cut that was left out, dropped,
    refused or not reached is in no list and frees no stone; a setup with no entry, a record without `cuts` and a
    chain with no record are credited nothing (review of 2026-11-28, item 2). The credit does not wait for a clean
    record: whether a finishing step may post at all is the roughing-record rule's question (rough_refusal), asked
    as before. `results`: the chain's statue.RoughResult per setup, regenerated from the chain's own data, so a
    posted piece counts only where it lies on a cut row this chain generates."""
    if not ref or "rough" not in ref:
        return []
    from . import statue_ops as SO
    state = [s for s in (ref.get("rough_state") or {}).values() if s and s.get("cuts")]
    out = []
    for k, r in enumerate(results):
        pieces, drop = [], []
        for s in state:
            e = s["cuts"].get(str(k)) or {}
            pieces += list(e.get("posted") or [])
            drop += list(e.get("drop") or [])
        if drop and pieces:
            # a posted piece a dropped run lies on is not credited (as in cut_solids); a dropped run that is not a
            # number: nothing of the setup
            Dp = np.asarray(drop, float).reshape(-1, 6)
            if not np.isfinite(Dp).all():
                continue
            P = np.asarray(pieces, float).reshape(-1, 6)
            with np.errstate(invalid="ignore"):
                keep = _not_dropped(P, Dp)
            if keep is None:                     # a dropped run on no single posted piece: nothing of the setup
                continue
            pieces = [pieces[i] for i in np.nonzero(keep)[0]]
        sw = SO.rough_credit(r, pieces) if pieces else None
        if sw is not None:
            out.append(sw)
    return out


def model_of(ref: Optional[dict], station, part) -> Optional[StockModel]:
    """The StockModel of a reference (step_ref), built once per process and chain; None without one."""
    if not ref or "rough" not in ref or part is None:
        return None
    tris = part[0] if isinstance(part, (tuple, list)) else part
    tris = np.asarray(tris, float).reshape(-1, 3, 3)
    # the posted roughing cuts the model credits (swept_of): a hash of each record's list
    posted = sorted((str(pn), str((s or {}).get("cuts_sha") or "")) for pn, s in
                    (ref.get("rough_state") or {}).items())
    from . import statue_ops as SO
    # the part and the blank by their bytes (a part or blank file rewritten under its name is another model)
    key = json.dumps([ref["rough"], station.stock, hashlib.sha256(np.ascontiguousarray(tris).tobytes()).hexdigest(),
                      SO.blank_sha256(ref["rough"].get("blank")), posted, ref.get("rough_tol")],
                     sort_keys=True, default=str)
    if key in _MODELS:
        return _MODELS[key]
    c = ref["rough"]
    tool = _tools_of(station)[str(c["tool"])]
    ch = SO._rough_chain(tris, tool, station.stock, SO.parse_setups(c["setups"]), c["stepdown"], c["stepover"],
                         c["allowance"], c.get("cell") or 0.0, c["spindle"], c["table_radius"], c["table_height"],
                         c["clearance"], c.get("stock_cell") or 0.0, c["facing_deg"], c.get("blank") or "")
    st = ch["stock"]
    bm = _blank_mesh(c.get("blank") or "", station.stock)
    m = StockModel(st.sdf, st.origin, st.cell, st.band, "the stock after roughing ({} setups: {})".format(
        ref["setups"], ", ".join(ref.get("steps", [])[:3]) + (" ..." if len(ref.get("steps", [])) > 3 else "")),
        part=SO._mesh(tris)[1], allowance=float(c["allowance"]), swept=swept_of(ref, ch["results"]),
        cuts=cuts_of(ref, ch["results"], tool, bm), blank=BlankClip(*bm) if bm is not None else None)
    _MODELS[key] = m
    return m


# ------------------------------------------------------------------------------------------------ tool bodies
def tool_stack(spindle, body, tcp_offset_m) -> Optional[List[tuple]]:
    """[(name, body class, radius mm, t0 mm, t1 mm)] of the rigid tool bodies along the tool axis, t from the tip
    towards the flange: the cutter's rigid bodies (spindles.CutterBodies.rigid, from the collet frame) and the
    spindle's cylinders (Spindle.solids, flange frame). None when a body is not coaxial with the TCP axis."""
    T = np.asarray(tcp_offset_m, float).copy()
    T[:3, 3] *= 1000.0
    c, a = T[:3, 3], -T[:3, 2]                       # tip, and the axis from the tip towards the flange
    out = []

    def add(name, cls, d, p0, u, ln):
        u = np.asarray(u, float) / np.linalg.norm(u)
        if np.linalg.norm(np.cross(u, a)) > 1e-6:
            return False
        v = np.asarray(p0, float) - c
        t0 = float(v @ a)
        if np.linalg.norm(v - t0 * a) > 1e-3:
            return False
        t1 = t0 + float(ln) * float(u @ a)
        out.append((name, cls, float(d) / 2.0, min(t0, t1), max(t0, t1)))
        return True
    if spindle is not None:
        B = np.asarray(spindle.collet_frame(), float)
        for nm, d, z0, ln in (body.rigid if body is not None else []):
            cls = "holder" if nm in ("holder", "extension") else "shank"
            p0 = B[:3, 3] + B[:3, 2] * float(z0)
            if not add(nm, cls, d, p0, B[:3, 2], ln):
                return None
        for nm, d, ln, Fm in spindle.solids():
            Fm = np.asarray(Fm, float)
            if not add(nm, "spindle", d, Fm[:3, 3], Fm[:3, 2], ln):
                return None
    return out


class ArmFK:
    """Frames of the robot links that carry capsule covers (collfield.element_capsules of the cell's collision
    elements), for many joint rows at once, in the robot base frame (mm)."""

    def __init__(self, robot, caps):
        by_child = {j.child: j for j in robot.joints}
        act = [j.name for j in robot.active]
        self.links = sorted({c[0] for c in caps})
        self.chains = {}
        for ln in self.links:
            ch, x = [], ln
            while x in by_child:
                j = by_child[x]
                ch.append(j)
                x = j.parent
            self.chains[ln] = [(np.asarray(j.origin, float), np.asarray(j.axis, float) / max(np.linalg.norm(j.axis),
                               1e-300), act.index(j.name) if j.name in act and j.kind in ("revolute", "continuous")
                               else -1) for j in ch[::-1]]
        self.caps = caps
        # a bound of how far any capsule point lies from each joint axis (any pose): the chain lengths after it
        ext = max([max(np.linalg.norm(a), np.linalg.norm(b)) + r for _, a, b, r in caps] or [0.0])
        ext_ln: Dict[str, float] = {}
        for ln, a, b, r in caps:
            ext_ln[ln] = max(ext_ln.get(ln, 0.0), float(max(np.linalg.norm(a), np.linalg.norm(b)) + r))
        self.reach = np.zeros(len(act))
        for ln in self.links:
            ch = self.chains[ln]
            for k, (O, _, qi) in enumerate(ch):
                if qi >= 0:
                    tail = sum(np.linalg.norm(o[:3, 3]) * 1000.0 for o, _, _ in ch[k + 1:])
                    self.reach[qi] = max(self.reach[qi], tail + ext)
        chain_reach = max((sum(np.linalg.norm(o[:3, 3]) * 1000.0 for o, _, _ in self.chains[ln]) + ext_ln.get(ln, 0.0)
                           for ln in self.links), default=0.0)
        self.base_reach = max(float(self.reach.max(initial=0.0)), float(chain_reach))

    def frames(self, Q) -> Dict[str, np.ndarray]:
        """Link frames (n, 4, 4), mm, base frame; a joint shared by several chains is turned once."""
        Q = np.asarray(Q, float)
        n = len(Q)
        memo = {}
        out = {}
        for ln in self.links:
            T = None
            key = ()
            for O, ax, qi in self.chains[ln]:
                key = key + ((id(O), qi),)
                if key in memo:
                    T = memo[key]
                    continue
                O = O.copy()
                O[:3, 3] *= 1000.0
                T = np.repeat(O[None], n, axis=0) if T is None else T @ O[None]
                if qi >= 0:
                    a = Q[:, qi]
                    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                    R = np.eye(3)[None] + np.sin(a)[:, None, None] * K[None] + \
                        (1 - np.cos(a))[:, None, None] * (K @ K)[None]
                    T = T.copy()
                    T[:, :3, :3] = T[:, :3, :3] @ R
                memo[key] = T
            out[ln] = T if T is not None else np.repeat(np.eye(4)[None], n, axis=0)
        return out


def arm_capsules(cell, robot) -> Optional[List[tuple]]:
    """[(link, a mm, b mm, r mm)] covering the collision elements of the robot's own links (body class "arm") that
    the studio kinematics can place (links on its chain), in their link frames; None when an element has no cover."""
    from .. import collfield
    names = {j.child for j in robot.joints}
    out = []
    env = cell.env
    for n in [str(x) for x in env.getActiveLinkNames()]:
        if cell_limits.body_class(n) != "arm" or n not in names or not bool(env.getLinkCollisionEnabled(n)):
            continue
        lk = env.getLink(n)
        for k in range(len(lk.collision)):
            c = lk.collision[k]
            O = collfield._mat(c.origin)
            if int(c.geometry.getType()) in collfield._GEO_MESHES:
                V = collfield._vertices(c.geometry)
                if len(V):
                    out += [(n, a, b, r) for a, b, r in profile_capsules((V @ O[:3, :3].T + O[:3, 3]) * 1000.0)]
                    continue
            cov = collfield.element_capsules(c.geometry, O)
            if cov is None:
                return None
            for a, b, r in cov:
                out.append((n, np.asarray(a, float) * 1000.0, np.asarray(b, float) * 1000.0, float(r) * 1000.0))
    return out


ARM_MESH_COARSE_MM = 40.0  # side of the cubes that group the fine balls into coarse ones (speed only)
ARM_MESH_FINE_MM = 3.0     # largest radius of a fine ball: the mesh cover reads at most this much under the mesh


def _ball_of(T) -> Tuple[np.ndarray, np.ndarray]:
    """Centroid and radius (farthest corner) per triangle: the ball holds the triangle (a convex set holding its
    corners holds their hull)."""
    c = T.mean(axis=1)
    return c, np.sqrt(((T - c[:, None, :]) ** 2).sum(-1)).max(axis=1) * (1 + 1e-9) + 1e-9


def subdivide(T, rho: float) -> Tuple[np.ndarray, np.ndarray]:
    """Split triangles T (m, 3, 3) at the midpoint of their longest edge until each ball (_ball_of) has a radius of
    at most rho (a long thin triangle splits across its length, so it ends in about length / rho pieces). Returns
    the pieces (k, 3, 3) and the index of the triangle each comes from; the pieces cover T exactly."""
    T = np.asarray(T, float).reshape(-1, 3, 3)
    src = np.arange(len(T))
    done_T, done_s = [], []
    while len(T):
        _, r = _ball_of(T)
        ok = r <= rho
        done_T.append(T[ok])
        done_s.append(src[ok])
        T, src = T[~ok], src[~ok]
        if not len(T):
            break
        L = np.stack([np.linalg.norm(T[:, 1] - T[:, 2], axis=1), np.linalg.norm(T[:, 2] - T[:, 0], axis=1),
                      np.linalg.norm(T[:, 0] - T[:, 1], axis=1)], 1)
        k = np.argmax(L, axis=1)                       # the corner opposite the longest edge
        i = np.arange(len(T))
        a, b, c = T[i, k], T[i, (k + 1) % 3], T[i, (k + 2) % 3]
        m = (b + c) / 2
        T = np.concatenate([np.stack([a, b, m], 1), np.stack([a, m, c], 1)])
        src = np.tile(src, 2)
    return np.concatenate(done_T), np.concatenate(done_s)


class MeshCover:
    """Balls that hold a link's collision mesh (triangles, link frame, mm): fine balls (radius at most
    ARM_MESH_FINE_MM) that hold the pieces of the triangles (subdivide), grouped by the cube of side
    ARM_MESH_COARSE_MM their centre lies in; each group's coarse ball (about the mean of its centres) holds its fine
    balls. Every point of every triangle lies in a fine ball and in that ball's coarse ball. Fine balls of coarse
    ball j: fc[start[j]:start[j + 1]]."""

    def __init__(self, tris, coarse: float = ARM_MESH_COARSE_MM, fine: float = ARM_MESH_FINE_MM):
        Tf, _ = subdivide(tris, fine)
        fc, fr = _ball_of(Tf)
        key = np.floor(fc / coarse).astype(np.int64)
        _, grp = np.unique(key, axis=0, return_inverse=True)
        grp = grp.ravel()
        order = np.argsort(grp, kind="stable")
        self.fc, self.fr, grp = fc[order], fr[order], grp[order]
        ng = int(grp.max()) + 1 if len(grp) else 0
        self.start = np.searchsorted(grp, np.arange(ng + 1))
        cnt = np.diff(self.start)
        self.c = np.add.reduceat(self.fc, self.start[:-1], axis=0) / cnt[:, None] if ng else np.zeros((0, 3))
        reach = np.linalg.norm(self.fc - np.repeat(self.c, cnt, axis=0), axis=1) + self.fr
        self.r = np.maximum.reduceat(reach, self.start[:-1]) * (1 + 1e-9) + 1e-9 if ng else np.zeros(0)


_COVERS: Dict[str, MeshCover] = {}


def mesh_cover(tris) -> MeshCover:
    """MeshCover of a triangle array, kept per content (the cell's meshes are the same on every step)."""
    import hashlib
    T = np.ascontiguousarray(np.asarray(tris, float))
    key = hashlib.sha1(T.tobytes()).hexdigest()
    if key not in _COVERS:
        from . import reuse as _reuse      # a pure function of the triangles: kept in the reuse store when it is on
        _COVERS[key] = _reuse.stage("mesh_cover", lambda: _reuse.stage_key(
            "mesh_cover", None, [], [T, float(ARM_MESH_COARSE_MM), float(ARM_MESH_FINE_MM)]), lambda: MeshCover(T))
    return _COVERS[key]


def read_stl(path) -> np.ndarray:
    """(m, 3, 3) triangles of an STL file (binary or ASCII), mm (a file in metres, every coordinate under 20, is
    scaled by 1000)."""
    import struct
    with open(path, "rb") as fh:
        b = fh.read()
    if b[:5].lower() == b"solid" and b"facet" in b[:400]:
        V = [list(map(float, ln.split()[1:4])) for ln in b.decode().splitlines() if ln.strip().startswith("vertex")]
        T = np.asarray(V, float).reshape(-1, 3, 3)
    else:
        n = struct.unpack("<I", b[80:84])[0]
        a = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("x", "<u2")]))
        T = a["v"].reshape(-1, 3, 3).astype(float)
    return T * (1000.0 if len(T) and np.abs(T).max() < 20 else 1.0)


def holds_points(T, P, tol: float = 0.01) -> bool:
    """Whether the closed triangle mesh T (convex, outward or inward faces) holds every point P (mm, within tol):
    every point on the inner side of every face plane."""
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    a = np.linalg.norm(nrm, axis=1)
    keep = a > 1e-9
    nrm, T = nrm[keep] / a[keep, None], T[keep]
    c = T.reshape(-1, 3).mean(0)
    s = np.sign(np.einsum("fd,fd->f", nrm, T[:, 0] - c))              # outward: positive
    nrm = nrm * s[:, None]
    for i in range(0, len(P), 2000):
        if (np.einsum("fd,fvd->fv", nrm, np.asarray(P[i:i + 2000])[None] - T[:, None, 0]) > tol).any():
            return False
    return True


def arm_meshes(cell, robot) -> Dict[str, np.ndarray]:
    """{link: (m, 3, 3) triangles, link frame, mm} of the robot's own links (body class "arm", on the studio
    kinematics' chain): the URDF collision mesh files of the link's elements (the cell checks their convex hulls).
    A link is left out (its capsules alone decide) when an element is not a mesh file, or when a vertex of the
    cell's convex element lies outside the file's mesh (the file is then not the body the cell checks)."""
    names = {j.child for j in robot.joints}
    out = {}
    env = cell.env
    from .. import collfield
    for n in [str(x) for x in env.getActiveLinkNames()]:
        if cell_limits.body_class(n) != "arm" or n not in names or not bool(env.getLinkCollisionEnabled(n)):
            continue
        lk = env.getLink(n)
        parts = []
        for k in range(len(lk.collision)):
            c = lk.collision[k]
            g = c.geometry
            try:
                path = g.getResource().getFilePath()
                T = read_stl(path) * np.asarray(g.getScale(), float).ravel()[None, None, :3]
            except Exception:  # noqa: BLE001 - no mesh file: the link keeps its capsules alone
                parts = None
                break
            O = collfield._mat(c.origin)
            T = T @ O[:3, :3].T + O[:3, 3] * 1000.0
            V = (collfield._vertices(g) @ O[:3, :3].T + O[:3, 3]) * 1000.0
            if not len(T) or not holds_points(T, V, 0.05):
                parts = None
                break
            parts.append(T)
        if parts:
            out[n] = np.concatenate(parts)
    return out


PROFILE_STEP_MM = 30.0     # length of the short capsules that follow a link's radius profile


def profile_capsules(V, step: float = PROFILE_STEP_MM) -> List[tuple]:
    """Short capsules (a, b, r) along the principal axis of a convex body conv(V) (mm) that together hold it. The
    distance from the axis is a convex function, so at a point x = sum l_i v_i of the body it is at most sum l_i rho_i
    <= f(t(x)), f the upper concave envelope of the vertices' (t_i, rho_i) (Jensen). Each slice of the axis gets the
    largest f over it as its radius; a capsule on the slice's axis segment holds the body's points in the slice."""
    from .. import collfield
    V = np.asarray(V, float)
    a0, b0, _ = collfield.bounding_capsule(V)
    d = np.asarray(b0, float) - np.asarray(a0, float)
    L = float(np.linalg.norm(d))
    if L <= 1e-9:
        c = V.mean(0)
        return [(c, c, float(np.linalg.norm(V - c, axis=1).max()) + 1e-6)]
    d /= L
    t = (V - a0) @ d
    rho = np.linalg.norm((V - a0) - t[:, None] * d, axis=1)
    order = np.lexsort((-rho, t))
    pts = np.c_[t[order], rho[order]]
    hull = []                                              # upper concave envelope, left to right
    for p in pts:
        while len(hull) >= 2 and ((hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) -
                                  (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0])) >= 0:
            hull.pop()
        hull.append(p)
    H = np.asarray(hull)
    t0, t1 = float(t.min()), float(t.max())
    n = max(int(np.ceil((t1 - t0) / step)), 1)
    edges = np.linspace(t0, t1, n + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inner = H[(H[:, 0] > lo) & (H[:, 0] < hi), 1]
        f = np.interp([lo, hi], H[:, 0], H[:, 1])
        r = float(max(f.max(), inner.max() if len(inner) else 0.0)) * (1 + 1e-9) + 1e-6
        out.append((np.asarray(a0) + d * lo, np.asarray(a0) + d * hi, r))
    return out


def cylinder_distance(P, tip, axis, r: float, t0: float, t1: float) -> np.ndarray:
    """Exact signed distance (mm) from points P (n, 3) to the solid finite cylinder of radius r about the segment
    tip + axis t, t in [t0, t1] (axis a unit vector): outside, the Euclidean combination of the radial excess and the
    axial excess (the rim region); inside, minus the distance to the nearest face."""
    P = np.asarray(P, float).reshape(-1, 3)
    a = np.asarray(axis, float)
    v = P - np.asarray(tip, float)
    t = v @ a
    rho = np.linalg.norm(v - t[:, None] * a[None, :], axis=1)
    dr = rho - r
    dt = np.maximum(t0 - t, t - t1)
    out = np.hypot(np.maximum(dr, 0.0), np.maximum(dt, 0.0))
    ins = (dr <= 0) & (dt <= 0)
    out[ins] = np.maximum(dr[ins], dt[ins])
    return out


CUBE_STEPS = 6            # alternating projections in cylinder_cube_distance (each step a valid bound; more: tighter)
CUBE_SCREEN = True        # cylinder_gaps reads on only the rows that can be the least (same values; speed only)


def _cyl_value_grad(X, tip, a, r: float, t0: float, t1: float):
    """A convex minorant phi of the signed distance to the cylinder, exact at X, and a subgradient g of phi at X
    (|g| = 1, or 0 on the axis). Outside: phi is the distance itself (C1 outside a convex set), g = (X - p) / |X - p|,
    p the nearest cylinder point. On or inside: phi = max(rho - r, t0 - t, t - t1) (equal to the signed distance there
    and never above it anywhere), g the gradient of the active term (0 on the axis, where rho - r is least)."""
    v = X - tip
    t = v @ a
    w = v - t[:, None] * a[None, :]
    rho = np.linalg.norm(w, axis=1)
    u = np.where(rho[:, None] > 1e-12, w / np.maximum(rho, 1e-12)[:, None], 0.0)
    p = tip + np.clip(t, t0, t1)[:, None] * a[None, :] + np.minimum(rho, r)[:, None] * u
    e = X - p
    f = np.linalg.norm(e, axis=1)
    out = f > 1e-9
    g = np.where(out[:, None], e / np.maximum(f, 1e-12)[:, None], 0.0)
    ins = ~out
    if ins.any():
        terms = np.stack([rho[ins] - r, t0 - t[ins], t[ins] - t1], axis=1)
        k = np.argmax(terms, axis=1)
        f[ins] = terms[np.arange(len(k)), k]
        gi = np.where((k == 0)[:, None], u[ins], np.where((k == 1)[:, None], -a[None, :], a[None, :]))
        g[ins] = gi
    return f, g, p


def cylinder_cube_distance(C, half: float, tip, axis, r: float, t0: float, t1: float,
                           steps: int = CUBE_STEPS) -> np.ndarray:
    """Lower bound (mm) of the signed distance from the solid finite cylinder (cylinder_distance) to each axis-aligned
    cube of centre C (n, 3) and half side `half`: the least over the cube of the cylinder's signed distance.

    The signed distance f to a convex set is convex, so at any point x with a subgradient g (of a convex minorant
    exact at x, _cyl_value_grad) f(q) >= f(x) + g.(q - x) for every q, and over the cube the linear term is least at a
    corner: f(x) + g.(C - x) - half |g|_1. Each such value is a bound. The first is taken at x = C: f(C) - half |g|_1
    >= f(C) - half sqrt(3) |g| >= f(C) - h, so never under the ball bound of the node (StockModel's h). Then x steps
    by alternating projections (nearest cylinder point, clipped to the cube), which approach the nearest pair, where
    the bound is exact (the directional derivative of a C1 convex f at its minimiser over the cube is >= 0 into the
    cube). The result is the largest of the bounds."""
    C = np.asarray(C, float).reshape(-1, 3)
    tip = np.asarray(tip, float)
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    f, g, p = _cyl_value_grad(C, tip, a, r, t0, t1)
    lb = f - half * np.abs(g).sum(axis=1)
    x = C
    for _ in range(int(steps)):
        x = np.clip(p, C - half, C + half)
        f, g, p = _cyl_value_grad(x, tip, a, r, t0, t1)
        lb = np.maximum(lb, f + np.einsum("ij,ij->i", g, C - x) - half * np.abs(g).sum(axis=1))
    return lb


def cylinder_gap(model: "StockModel", tip, axis, r: float, t0: float, t1: float, reach: float) -> float:
    """Lower bound (mm) of the distance from the finite cylinder (cylinder_distance) to the voxel stone of the model
    read as the union of the stone nodes' cubes (side one cell about each node, the cells the simulation counts as
    stone; each inside the node's ball of h, so this is the tighter read): the least over the stone nodes of
    cylinder_cube_distance. Only the nodes whose ball bound (distance to the cylinder less h) is under the least node
    distance are read on their cube; any other cube's bound cannot be the least. The node set is the model's whole
    voxel stone (stone_all with the part split off: the voxel model before the part refinement, itself a cover of the
    stone). Nodes farther than reach from the cylinder's box are not read: the result is at most reach - h (a bound,
    not the gap, when no node is that near)."""
    stone = getattr(model, "stone_all", model.stone)
    tip, a = np.asarray(tip, float), np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    A, B = tip + a * t0, tip + a * t1
    lo = np.minimum(A, B) - r - reach
    hi = np.maximum(A, B) + r + reach
    i0 = np.maximum(np.floor((lo - model.origin) / model.cell).astype(int), 0)
    i1 = np.minimum(np.ceil((hi - model.origin) / model.cell).astype(int) + 1, model.shape)
    best = reach - model.h
    if np.any(i1 <= i0):
        return float(best)
    if READS is not None:
        _read_boxes(model, i0[None], i1[None])
    sub = stone[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]]
    idx = np.argwhere(sub)
    if not len(idx):
        return float(best)
    N = model.origin + (idx + i0) * model.cell
    d = cylinder_distance(N, tip, a, r, t0, t1)
    ask = d - model.h < d.min()          # the others' cube bounds are >= d - h >= min d >= the least cube distance
    c = cylinder_cube_distance(N[ask], model.cell / 2.0, tip, a, r, t0, t1)
    return float(min(best, float(c.min())))


CYL_LEVELS = (4, 2)       # cells per side of the node blocks cylinder_gaps leaves out whole, coarse to fine (halving)
CYL_CULL_EPS = 1e-6       # mm: far above the rounding of the distances (1e-12 mm), so a block left out is surely out
CYL_PAIRS = 256           # cylinders per pass of cylinder_gaps (memory only)
CYL_FLUSH_ROWS = 262144   # candidate nodes per exact read pass of the compiled path (memory only)


def _core_cyl_candidates():
    """The core's cylinder_candidates (partfield.cpp) or None: no core, an older core, or LITHOCAM_CYL_CORE=0 (the
    numpy block culling; the values read are the same either way)."""
    import os
    if os.environ.get("LITHOCAM_CYL_CORE", "1").strip().lower() in ("0", "off", "false", "no"):
        return None
    try:
        from .core import lc
    except Exception:  # noqa: BLE001 - no core: the numpy culling
        return None
    return getattr(lc, "cylinder_candidates", None)


def _cyl_threads(n: int) -> int:
    """Threads of the compiled culling (the answer does not depend on it): one under CYL_PAIRS cylinders."""
    if n < CYL_PAIRS:
        return 1
    from .statue_ops import _guard_threads
    return _guard_threads()


def _stone_blocks(model, stone):
    """The stone nodes by blocks (cached on the model per stone array): ([per level of CYL_LEVELS: the blocks holding
    a stone node], the nodes (int32 grid index) ordered by finest block, the start of each finest block's nodes)."""
    c = model.__dict__.get("_cyl_blocks")
    if c is not None and c[0] is stone:
        return c[1]
    b0 = CYL_LEVELS[0]
    nb = [-(-int(s) // b0) * b0 for s in stone.shape]
    pad = np.zeros(nb, bool)
    pad[:stone.shape[0], :stone.shape[1], :stone.shape[2]] = stone
    has = []
    for b in CYL_LEVELS:
        m = [k // b for k in nb]
        has.append(pad.reshape(m[0], b, m[1], b, m[2], b).any(axis=(1, 3, 5)))
    b = CYL_LEVELS[-1]
    m = has[-1].shape
    nodes = np.argwhere(stone).astype(np.int32)
    bl = nodes // b
    lin = (bl[:, 0].astype(np.int64) * m[1] + bl[:, 1]) * m[2] + bl[:, 2]
    order = np.argsort(lin, kind="stable")
    start = np.concatenate([[0], np.cumsum(np.bincount(lin, minlength=m[0] * m[1] * m[2]))])
    res = (has, nodes[order], start)
    model.__dict__["_cyl_blocks"] = (stone, res)
    return res


def _unique_rows(X):
    """(the rows of X that differ bit for bit, the index of each row of X among them)."""
    X = np.ascontiguousarray(X, float)
    v = X.view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel()
    _, first, inv = np.unique(v, return_index=True, return_inverse=True)
    return X[first], np.asarray(inv).reshape(-1)


def _cyl_dist_rows(P, tip, a, r, t0, t1) -> np.ndarray:
    """cylinder_distance with a cylinder per row (a bound for culling only: its rounding differs by ~1e-13 mm)."""
    v = P - tip
    t = np.einsum("ij,ij->i", v, a)
    rho = np.linalg.norm(v - t[:, None] * a, axis=1)
    dr = rho - r
    dt = np.maximum(t0 - t, t - t1)
    out = np.hypot(np.maximum(dr, 0.0), np.maximum(dt, 0.0))
    ins = (dr <= 0) & (dt <= 0)
    out[ins] = np.maximum(dr[ins], dt[ins])
    return out


def _seg_dot(v, A, st, multi=None):
    """Per segment s (rows st[s]:st[s+1]): v[rows] @ A[s], the same call as the one-cylinder code (the matrix-vector
    product rounds otherwise than an elementwise sum, so it is kept). numpy takes a one-row product on another path
    (a dot product) that rounds otherwise than the matrix-vector one (measured 2026-12-05); multi[s] True: the
    segment's rows are read as part of a longer matrix (cylinder_gaps' screen reads a subset of a segment), so a lone
    row is read as a two-row product (the matrix-vector path, whose rows do not depend on their neighbours)."""
    t = np.empty(len(v))
    for s in range(len(st) - 1):
        a_, b_ = st[s], st[s + 1]
        if b_ - a_ == 1 and multi is not None and multi[s]:
            t[a_] = (v[[a_, a_]] @ A[s])[0]
        elif b_ > a_:
            t[a_:b_] = v[a_:b_] @ A[s]
    return t


def _cyl_value_grad_rows(X, tip, a, r, t0, t1, st, A, multi=None):
    """_cyl_value_grad with a cylinder per row (tip, a (n, 3); r, t0, t1 (n,)): the same operations row by row."""
    v = X - tip
    t = _seg_dot(v, A, st, multi)
    w = v - t[:, None] * a
    rho = np.linalg.norm(w, axis=1)
    u = np.where(rho[:, None] > 1e-12, w / np.maximum(rho, 1e-12)[:, None], 0.0)
    p = tip + np.clip(t, t0, t1)[:, None] * a + np.minimum(rho, r)[:, None] * u
    e = X - p
    f = np.linalg.norm(e, axis=1)
    out = f > 1e-9
    g = np.where(out[:, None], e / np.maximum(f, 1e-12)[:, None], 0.0)
    ins = ~out
    if ins.any():
        terms = np.stack([rho[ins] - r[ins], t0[ins] - t[ins], t[ins] - t1[ins]], axis=1)
        k = np.argmax(terms, axis=1)
        f[ins] = terms[np.arange(len(k)), k]
        gi = np.where((k == 0)[:, None], u[ins], np.where((k == 1)[:, None], -a[ins], a[ins]))
        g[ins] = gi
    return f, g, p


def cylinder_gaps(model: "StockModel", tips, axes, r, t0, t1, reach) -> np.ndarray:
    """cylinder_gap of many cylinders at once (tips, axes (n, 3); r, t0, t1, reach (n,)): the same values, bit for bit
    (the same operations per node row; only the Python loop around them is gone). A cylinder whose rows hold no
    number to compare (NaN) is read by cylinder_gap itself.

    Nodes left out, and why the value stays: cylinder_gap reads the least cube bound over the asked nodes, those
    with d - h < dmin (d: a node's distance to the cylinder, dmin the least d in the box). The distance to a convex
    set is 1-Lipschitz, so every node of a block of nodes (CYL_LEVELS: coarse blocks, then the halves of those kept)
    has d >= d(centre) - hd (hd: half the block's diagonal), and a block that lies wholly in the box and holds a stone
    node gives dmin <= d(centre) + hd = U. A block with d(centre) - hd > min U + h + CYL_CULL_EPS holds only nodes
    with d - h > dmin: none is asked and none is the least, so leaving it out changes neither dmin, nor the asked
    set, nor any value read (the order of the nodes does not matter either: a least is exact)."""
    tips = np.asarray(tips, float).reshape(-1, 3)
    axes = np.asarray(axes, float).reshape(-1, 3)
    n = len(tips)
    r, t0, t1, reach = (np.asarray(x, float).reshape(n) for x in (r, t0, t1, reach))
    out = np.empty(n)
    if not n:
        return out
    stone = getattr(model, "stone_all", model.stone)
    # the axis as cylinder_gap takes it (a / |a|) and as cylinder_cube_distance takes it again (a / |a| once more)
    ua, inv = _unique_rows(axes)
    A1u, A2u = np.empty_like(ua), np.empty_like(ua)
    for j, a in enumerate(ua):
        a = a / np.linalg.norm(a)
        A1u[j] = a
        A2u[j] = a / np.linalg.norm(a)
    A1, A2 = A1u[inv], A2u[inv]
    A = tips + A1 * t0[:, None]
    B = tips + A1 * t1[:, None]
    lo = np.minimum(A, B) - r[:, None] - reach[:, None]
    hi = np.maximum(A, B) + r[:, None] + reach[:, None]
    i0 = np.maximum(np.floor((lo - model.origin) / model.cell).astype(int), 0)
    i1 = np.minimum(np.ceil((hi - model.origin) / model.cell).astype(int) + 1, model.shape)
    best = reach - model.h
    out[:] = best
    h, half = model.h, model.cell / 2.0

    def flush(js, cnt, N):
        if not len(js):
            return
        st = np.concatenate([[0], np.cumsum(cnt)])
        seg = np.repeat(np.arange(len(js)), cnt)
        jr = js[seg]
        tip, a, rr, a0, a1 = tips[jr], A1[jr], r[jr], t0[jr], t1[jr]
        # cylinder_distance, row by row
        v = N - tip
        t = _seg_dot(v, A1[js], st)
        rho = np.linalg.norm(v - t[:, None] * a, axis=1)
        dr = rho - rr
        dt = np.maximum(a0 - t, t - a1)
        d = np.hypot(np.maximum(dr, 0.0), np.maximum(dt, 0.0))
        ins = (dr <= 0) & (dt <= 0)
        d[ins] = np.maximum(dr[ins], dt[ins])
        dmin = np.minimum.reduceat(d, st[:-1])
        ask = d - h < dmin[seg]
        cnt2 = np.bincount(seg[ask], minlength=len(js))
        ok = cnt2 > 0
        for j in js[~ok]:                       # nothing comparable (NaN): the one-cylinder code decides
            out[j] = cylinder_gap(model, tips[j], axes[j], r[j], t0[j], t1[j], reach[j])
        st2 = np.concatenate([[0], np.cumsum(cnt2)])
        C = N[ask]
        seg2 = seg[ask]
        j2 = js[seg2]
        tip2, a2, r2, b0, b1 = tips[j2], A2[j2], r[j2], t0[j2], t1[j2]
        A2s = A2[js]

        multi = cnt2 >= 2         # a segment read whole is a matrix-vector product unless it holds one row

        def cube_bounds(rows):
            # cylinder_cube_distance, row by row, on the rows `rows` (ascending) of C
            s_ = seg2[rows]
            stx = np.concatenate([[0], np.cumsum(np.bincount(s_, minlength=len(js)))])
            Cx, tx_, ax_, rx_, ux_, vx_ = C[rows], tip2[rows], a2[rows], r2[rows], b0[rows], b1[rows]
            f, g, p = _cyl_value_grad_rows(Cx, tx_, ax_, rx_, ux_, vx_, stx, A2s, multi)
            lb_ = f - half * np.abs(g).sum(axis=1)
            x = Cx
            for _ in range(int(CUBE_STEPS)):
                x = np.clip(p, Cx - half, Cx + half)
                f, g, p = _cyl_value_grad_rows(x, tx_, ax_, rx_, ux_, vx_, stx, A2s, multi)
                lb_ = np.maximum(lb_, f + np.einsum("ij,ij->i", g, Cx - x) - half * np.abs(g).sum(axis=1))
            return lb_

        if not CUBE_SCREEN:
            lb = cube_bounds(np.arange(len(C)))
        else:
            # Screen (2026-12-05): a row's bound only rises over the steps (np.maximum), so its first bound lb0 is
            # never above its final one. Per cylinder the row with the least lb0 is read in full first (M); a row
            # with lb0 > M then has its final bound > M >= the least final bound, so it is not the least and is not
            # read on (its lb0 stays in place: still > M, so the least is the same value). With finite inputs every
            # value is a number; a cylinder with any input that is not keeps all its rows.
            f, g, _ = _cyl_value_grad_rows(C, tip2, a2, r2, b0, b1, st2, A2s)
            lb = f - half * np.abs(g).sum(axis=1)
            fin = (np.isfinite(tips[js]).all(axis=1) & np.isfinite(A2s).all(axis=1) & np.isfinite(r[js]) &
                   np.isfinite(t0[js]) & np.isfinite(t1[js]))[seg2] & np.isfinite(lb)
            nz = np.nonzero(cnt2)[0]
            mm = np.full(len(js), np.nan)
            mm[nz] = np.minimum.reduceat(lb, st2[:-1][nz])
            cand = np.nonzero(fin & (lb == mm[seg2]))[0]
            _, first = np.unique(seg2[cand], return_index=True)
            K = cand[first]                                    # per cylinder with finite rows: its least lb0 row
            M = np.full(len(js), np.inf)
            lbK = cube_bounds(K) if len(K) else np.empty(0)
            M[seg2[K]] = lbK
            keep = ~(fin & (lb > M[seg2]))
            keep[K] = False
            rest = np.nonzero(keep)[0]
            lb[K] = lbK
            if len(rest):
                lb[rest] = cube_bounds(rest)
        if ok.any():
            cmin = np.minimum.reduceat(lb, st2[:-1][ok])
            jo = js[ok]
            out[jo] = np.where(cmin < best[jo], cmin, best[jo])      # min(best, c.min()) as Python's min

    live = np.nonzero(np.all(i1 > i0, axis=1))[0]
    if READS is not None:
        # recorded before either path runs (the compiled culling below returns early): the stone node box of every
        # cylinder that reads any, the boxes both paths read within
        _read_boxes(model, i0[live], i1[live])
    has, nodes, start = _stone_blocks(model, stone)
    fn = _core_cyl_candidates()
    if fn is not None and len(CYL_LEVELS) == 2:
        # the block culling compiled (partfield.cpp cylinder_candidates: the culling above, and the nodes with
        # d - h > dmin + CYL_CULL_EPS left out, which are neither asked nor the least): every node the read below
        # asks, and its least one, is among the candidates, so dmin, the asked set and every value read are the same
        o = np.asarray(model.origin, float)
        box = np.ascontiguousarray(np.hstack([i0, i1]), dtype=np.int64)
        cnt, G = fn(np.ascontiguousarray(has[0]), np.ascontiguousarray(has[-1]), np.ascontiguousarray(nodes),
                    np.ascontiguousarray(start, dtype=np.int64), int(CYL_LEVELS[0]), int(CYL_LEVELS[-1]),
                    float(o[0]), float(o[1]), float(o[2]), float(model.cell), int(stone.shape[0]),
                    int(stone.shape[1]), int(stone.shape[2]), np.ascontiguousarray(tips), np.ascontiguousarray(A1),
                    np.ascontiguousarray(r), np.ascontiguousarray(t0), np.ascontiguousarray(t1), box, float(h),
                    float(CYL_CULL_EPS), _cyl_threads(n))
        cnt = np.asarray(cnt, np.int64)
        js_all = np.nonzero(cnt)[0]
        ends = np.cumsum(cnt[js_all])
        a = 0
        while a < len(js_all):
            b = max(int(np.searchsorted(ends, (ends[a - 1] if a else 0) + CYL_FLUSH_ROWS, side="right")), a + 1)
            js = js_all[a:b]
            r0, r1 = (int(ends[a - 1]) if a else 0), int(ends[b - 1])
            flush(js, cnt[js], model.origin + np.asarray(G[r0:r1], np.int64) * model.cell)
            a = b
        return out
    shp = np.asarray(stone.shape)
    kids = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    for c0 in range(0, len(live), CYL_PAIRS):
        jl = live[c0:c0 + CYL_PAIRS]
        # the coarsest blocks with stone in each cylinder's box
        b = CYL_LEVELS[0]
        bj0, bj1 = i0[jl] // b, (i1[jl] - 1) // b + 1
        Bs = [np.argwhere(has[0][p[0]:q[0], p[1]:q[1], p[2]:q[2]]) + p for p, q in zip(bj0, bj1)]
        cb = np.array([len(x) for x in Bs])
        if not cb.sum():
            continue
        Bc = np.concatenate(Bs)
        pj = np.repeat(jl, cb)
        Uj = np.full(n, np.inf)
        for lv, b in enumerate(CYL_LEVELS):
            if lv:
                # the children (half the side) of the blocks kept, those holding stone
                Bc = (Bc[:, None, :] * 2 + kids[None]).reshape(-1, 3)
                pj = np.repeat(pj, 8)
                s_ = has[lv][Bc[:, 0], Bc[:, 1], Bc[:, 2]]
                Bc, pj = Bc[s_], pj[s_]
            # the blocks that can hold neither the nearest node nor an asked one are left out (docstring)
            hd = (b - 1) / 2.0 * model.cell * math.sqrt(3.0)          # a block's nodes lie within hd of its centre
            db = _cyl_dist_rows(model.origin + (Bc * b + (b - 1) / 2.0) * model.cell, tips[pj], A1[pj], r[pj],
                                t0[pj], t1[pj])
            lo_n = Bc * b
            full = np.all(lo_n >= i0[pj], axis=1) & np.all(np.minimum(lo_n + b, shp) <= i1[pj], axis=1)
            np.minimum.at(Uj, pj[full], db[full] + hd)
            Uj[pj[~np.isfinite(db)]] = -np.inf                    # a NaN distance: every block of it stays
            keep = ~(db - hd > np.where(Uj[pj] == -np.inf, np.inf, Uj[pj]) + h + CYL_CULL_EPS)
            Bc, pj = Bc[keep], pj[keep]
        # the stone nodes of the finest blocks kept, those in the cylinder's box
        m = has[-1].shape
        lin = (Bc[:, 0] * m[1] + Bc[:, 1]) * m[2] + Bc[:, 2]
        kc = start[lin + 1] - start[lin]
        pos = np.repeat(start[lin] - np.concatenate([[0], np.cumsum(kc)[:-1]]), kc) + np.arange(int(kc.sum()))
        G = nodes[pos]
        pn = np.repeat(pj, kc)
        inb = np.all(G >= i0[pn], axis=1) & np.all(G < i1[pn], axis=1)
        G, pn = G[inb], pn[inb]
        if not len(pn):
            continue
        o = np.argsort(pn, kind="stable")                  # children reorder the blocks: one run per cylinder
        G, pn = G[o], pn[o]
        js, cnt = np.unique(pn, return_counts=True)
        flush(js, cnt, model.origin + G.astype(np.int64) * model.cell)
    return out


class StockGuard:
    """A planner backend around another: its checks plus the rigid tool bodies against the stone present before the
    step (module text). Everything else is the inner backend's (ik, cell, table, the cutter state)."""

    SWEPT_MM = 1.0
    SWEPT_DEG = 0.25
    SWEPT_MAX = 20000

    ARM_STEP_MM = 30.0        # spacing of the samples along an arm capsule (each a ball covering its slice)
    ARM_MOVE_MM = 4.0         # motion checks: largest arm point motion between two checked joint samples

    def __init__(self, inner, robot, work, F, yaw0: float, model: StockModel, stack: List[tuple],
                 clearance: Dict[str, float], arm_caps=None, arm_mesh=None):
        from .statue_ops import CutterGuard
        self._cg = CutterGuard
        self.inner, self.robot = inner, robot
        self.work, self.F, self.yaw0 = np.asarray(work, float), np.asarray(F, float), float(yaw0)
        self.Fr = self.F[:3, :3]
        self.model, self.stack = model, list(stack)
        self.clearance = {k: float(v) for k, v in clearance.items()}
        self.checks = 0
        self.hit_count = 0
        self._placed_yaw = None
        # the engagement rule of the cut samples (set_engagement); None = no limit stated: every cut sample refused
        self.engage: Optional[dict] = None
        self.engage_why = "no stone engagement limit is set for the step's tool"
        # the growth of the bodies by half the motion between two checked samples applies to every check, the
        # discrete ones too: a pose that passes is then also a valid end of a motion check (consistent ends)
        self._pad = 1.0
        h = model.cell / 2.0
        ts, rs, need, body = [], [], [], []
        for k, (nm, cls, r, t0, t1) in enumerate(self.stack):
            n = max(int(math.ceil((t1 - t0) / max(h, r / 4.0) - 1e-9)), 1)   # a wide body: fewer, larger balls
            t = np.linspace(t0, t1, n + 1)
            ts.append(t)
            rs.append(np.full(n + 1, math.sqrt(r * r + ((t1 - t0) / n / 2.0) ** 2)))
            need.append(np.full(n + 1, self.clearance.get(cls, 0.0)))
            body.append(np.full(n + 1, k))
        self._t = np.concatenate(ts) if ts else np.zeros(0)
        self._r = np.concatenate(rs) if rs else np.zeros(0)
        self._need = np.concatenate(need) if need else np.zeros(0)
        self._body = np.concatenate(body) if body else np.zeros(0, int)
        # the robot's links (capsule covers) against the stone
        self.arm = None
        self.arm_pad = 0.5 * self.ARM_MOVE_MM
        if arm_caps:
            self.arm = ArmFK(robot, arm_caps)
            loc, rad, lk = [], [], []
            for ln, a, b, r in arm_caps:
                L = float(np.linalg.norm(b - a))
                n = max(int(math.ceil(L / self.ARM_STEP_MM)), 1)
                for x in np.linspace(0.0, 1.0, n + 1):
                    loc.append(a + (b - a) * x)
                    rad.append(math.sqrt(r * r + (L / n / 2.0) ** 2))
                    lk.append(ln)
            self._arm_p, self._arm_r, self._arm_l = np.asarray(loc), np.asarray(rad), np.asarray(lk)
            self._arm_sel = {ln: np.nonzero(self._arm_l == ln)[0] for ln in self.arm.links}
            order = np.concatenate([self._arm_sel[ln] for ln in self.arm.links])
            self._arm_r_cat = self._arm_r[order]
            self._arm_link_idx = np.concatenate([np.full(len(self._arm_sel[ln]), i)
                                                 for i, ln in enumerate(self.arm.links)])
            self._arm_off = np.concatenate([[0], np.cumsum([len(self._arm_sel[ln]) for ln in self.arm.links])[:-1]])
        # the links' real collision meshes (arm_meshes): they decide where the capsules are under the clearance
        self._mesh = {ln: mesh_cover(T) for ln, T in (arm_mesh or {}).items()
                      if self.arm is not None and ln in self.arm.links and len(T)}

    def __getattr__(self, name):
        if name.startswith("in_collision"):       # a batch check the guard lacks would skip its own checks (O96)
            raise AttributeError(name)
        return getattr(self.inner, name)
    @property
    def checks_collision(self):
        return True

    # the pose maths of the cutter guard (part frame, table angle undone)
    def place_part(self, work, yaw: float):
        f = getattr(self.inner, "place_part", None)
        if f is not None:
            f(work, yaw)                     # positioner fix 12: remembered only once the inner backend placed it
        self._placed_yaw = float(yaw)

    def _angle_now(self) -> float:
        return self._CG()._angle_now(self)  # positioner fix 12: not self._cg (a guard made without __init__ has none)

    def _held_angle(self):
        return self._CG()._held_angle(self)

    def _held_pair(self):
        return self._CG()._held_pair(self)

    # positioner fix 11: axis values as the cutter guard reads them (statue_ops.CutterGuard._axis_rows: one angle, or an
    # (E1, E2) pair on a two-axis positioner whose E2 is the guard's angle at the tilt its frames hold)
    tilt = None

    @staticmethod
    def _CG():
        from .statue_ops import CutterGuard         # not self._cg: a guard made without __init__ has none
        return CutterGuard

    def _tilt_ref(self):
        return self._CG()._tilt_ref(self)

    def _axis_rows(self, E, n: int):
        return self._CG()._axis_rows(self, E, n)

    def _guard_angle(self, e):
        return self._CG()._guard_angle(self, e)

    def _swept_angles(self, ea, eb):
        return self._CG()._swept_angles(self, ea, eb)

    def _swept_rows(self, EA, EB, n):
        return self._CG()._swept_rows(self, EA, EB, n)

    def _refuse(self, why: str, n: Optional[int] = None):
        return self._CG()._refuse(self, why, n)

    def _base(self):
        return self._cg._base(self)

    def _part_poses_T(self, T, E):
        return self._cg._part_poses_T(self, T, E)

    def _part_poses(self, Q, E):
        return self._cg._part_poses(self, Q, E)

    def _part_poses_many(self, T, E):
        return self._cg._part_poses_many(self, T, E)

    def _moves_hit(self, poses_at, m, hits_fn=None):
        return self._cg._moves_hit(self, poses_at, m, hits_fn=hits_fn)

    # the check
    def gaps_at(self, tips, axes) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per pose: the least (gap - clearance) over the bodies, the least gap (mm, a lower bound) and the body
        index of that gap."""
        tips, axes = np.atleast_2d(tips), np.atleast_2d(axes)
        n = len(tips)
        if not len(self._t) or not n:
            return np.full(n, np.inf), np.full(n, np.inf), np.full(n, -1)
        G = self.body_gaps(tips, axes)
        need = self._body_need()[None, :]
        k = np.argmin(G, axis=1)
        return (G - need).min(axis=1), G[np.arange(n), k], k

    def body_margins(self, tips, axes) -> Tuple[np.ndarray, np.ndarray]:
        """Per pose: the least (gap - clearance) over the bodies and the index (into the stack) of the body it is
        at (gaps_at names the body of the least gap; with a clearance per class the two can differ)."""
        tips, axes = np.atleast_2d(tips), np.atleast_2d(axes)
        n = len(tips)
        if not len(self._t) or not n:
            return np.full(n, np.inf), np.full(n, -1)
        m = self.body_gaps(tips, axes) - self._body_need()[None, :]
        k = np.argmin(np.where(np.isnan(m), -np.inf, m), axis=1)        # a NaN margin is the least
        return m[np.arange(n), k], k

    def _body_need(self) -> np.ndarray:
        return np.array([self.clearance.get(cls, 0.0) for _, cls, _, _, _ in self.stack])

    def body_gaps(self, tips, axes, refine: bool = True) -> np.ndarray:
        """(n, bodies) lower bounds (mm) of the gap of each tool body (stack order) to the stone, pad included: the
        least over the body's balls; where that is under the body's clearance (refine), the larger of it and the
        exact finite cylinder against the stone nodes' cubes (cylinder_gap, less the body's largest motion pad)."""
        tips, axes = np.atleast_2d(tips), np.atleast_2d(axes)
        n, K = len(tips), len(self.stack)
        G = np.empty((n, K))
        pad = self._pad_of()
        for a in range(0, n, 20000):
            P = tips[a:a + 20000, None, :] + axes[a:a + 20000, None, :] * self._t[None, :, None]
            nd = (self._r + pad + self._need)[None, :]
            g = self.model.lower_bound(P, np.broadcast_to(nd, P.shape[:2])) - self._r[None, :] - pad[None, :]
            for k in range(K):
                G[a:a + 20000, k] = g[:, self._body == k].min(axis=1)
        if not refine:
            return G
        need = self._body_need()
        rows, ks, rr, tt0, tt1, rch, pks = [], [], [], [], [], [], []
        for k, (nm, cls, r, t0, t1) in enumerate(self.stack):
            pk = float(pad[self._body == k].max())
            ask = np.nonzero(G[:, k] - need[k] < 0)[0]                 # NaN stays (not known to be clear)
            if not len(ask):
                continue
            reach = need[k] + pk + self.model.h + 1.0
            rows.append(ask)
            ks.append(np.full(len(ask), k))
            for lst, v in ((rr, r), (tt0, t0), (tt1, t1), (rch, reach), (pks, pk)):
                lst.append(np.full(len(ask), float(v)))
        if rows:
            # every (pose, body) pair at once (cylinder_gaps: the values of cylinder_gap, bit for bit)
            i_, k_ = np.concatenate(rows), np.concatenate(ks)
            c = cylinder_gaps(self.model, tips[i_], axes[i_], np.concatenate(rr), np.concatenate(tt0),
                              np.concatenate(tt1), np.concatenate(rch)) - np.concatenate(pks)
            g0 = G[i_, k_]
            G[i_, k_] = np.where(c > g0, c, g0)                          # max(G, c) as Python's max: NaN G stays
        return G

    def set_engagement(self, r: float, L: float, ball: bool, lim: float, tool: str = "") -> None:
        self.engage = {"r": float(r), "L": float(L), "ball": bool(ball), "lim": float(lim), "tool": str(tool)}

    def engaged(self, tips, axes) -> np.ndarray:
        """bool per cut sample (tips, axes; part frame): refused by the engagement rule (module text). Every sample
        is refused when no limit is set (engage_why says why)."""
        tips = np.asarray(tips, float).reshape(-1, 3)
        if self.engage is None:
            return np.ones(len(tips), bool)
        e = self.engage
        return self.model.excess_meets(tips, axes, e["r"], e["L"], e["ball"], e["lim"])

    def _pad_of(self) -> np.ndarray:
        if not self._pad:
            return np.zeros(len(self._t))
        return 0.5 * (self.SWEPT_MM + self._t * math.radians(self.SWEPT_DEG)) * self._pad

    def _hits_at(self, tips, axes) -> np.ndarray:
        m, _, _ = self.gaps_at(tips, axes)
        bad = ~(m > 0)                       # at the clearance is a hit (touch is a hit); NaN is a hit
        self.checks += len(bad)
        self.hit_count += int(bad.sum())
        return bad

    def hits(self, Q, E) -> np.ndarray:
        Q = np.asarray(Q, float).reshape(-1, self.robot.dof)
        E = np.broadcast_to(np.asarray(self.yaw0 if E is None else E, float), (len(Q),))
        if not len(Q):
            return np.zeros(0, bool)
        tips, axes = self._part_poses_many(self.robot.tcp_many(Q), E)
        out = self._hits_at(tips, axes)
        rest = np.nonzero(~out)[0]
        E = np.asarray(E)
        for c0 in range(0, len(rest), 4096):          # in chunks: the arm's sample arrays are large
            r_ = rest[c0:c0 + 4096]
            if self.arm is not None:
                out[r_] = ~(self.arm_gaps(Q[r_], E[r_])[0] > 0)
        return out

    def _to_part(self, E):
        """(n, 4, 4) robot base -> part frame (mm) at table angles E."""
        E = np.asarray(E, float)
        Binv = np.linalg.inv(self._base())
        c, s_ = np.cos(E - self.yaw0), np.sin(E - self.yaw0)
        Rz = np.zeros((len(E), 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s_, s_, c, 1.0
        Mr = np.einsum("ji,njk,kl->nil", self.Fr, Rz, self.Fr)
        X = np.zeros((len(E), 4, 4))
        X[:, :3, :3] = np.einsum("nji,jk->nik", Mr, Binv[:3, :3])
        X[:, :3, 3] = np.einsum("nji,j->ni", Mr, Binv[:3, 3]) * 1000.0
        X[:, 3, 3] = 1.0
        return X

    def arm_gaps(self, Q, E, refine_below=None):
        """Per joint row: the least (gap - clearance) of the robot's links to the stone, the least gap (a lower
        bound, mm) and the link of that gap. A link whose capsules read under refine_below (default: the arm
        clearance; one value, or one per row) is read on its mesh cover where it has one (module text)."""
        Q = np.asarray(Q, float).reshape(-1, self.robot.dof)
        n = len(Q)
        if self.arm is None or not n:
            return np.full(n, np.inf), np.full(n, np.inf), [""] * n
        need = self.clearance.get("arm", 0.0)
        fr = self.arm.frames(Q)
        X = self._to_part(np.broadcast_to(np.asarray(E, float), (n,)))
        g = np.full(n, np.inf)
        which = np.full(n, -1)
        lks = self.arm.links
        Ps = []
        for ln in lks:
            sel = self._arm_sel[ln]
            T = np.einsum("nij,njk->nik", X, fr[ln])
            Ps.append(np.einsum("nij,mj->nmi", T[:, :3, :3], self._arm_p[sel]) + T[:, None, :3, 3])
        P = np.concatenate(Ps, axis=1)                      # (n, all arm samples, 3): one lookup
        # the capsules on the coarse bounds only (no exact part query: their radii reach hundreds of mm)
        d = self.model.lower_bound(P) - self._arm_r_cat[None, :] - self.arm_pad
        d = np.where(np.isnan(d), -np.inf, d)
        G = np.minimum.reduceat(d, self._arm_off, axis=1)    # (n, links): the least capsule gap per link
        thr = np.broadcast_to(np.asarray(need if refine_below is None else refine_below, float), (n,))   # per row
        for i, ln in enumerate(lks):
            cov = self._mesh.get(ln)
            if cov is None:
                continue
            rows = np.nonzero(~(G[:, i] >= thr))[0]
            if len(rows):
                T = np.einsum("nij,njk->nik", X[rows], fr[ln][rows])
                G[rows, i] = np.maximum(G[rows, i], self._mesh_gaps(cov, T, thr[rows]))
        k = np.argmin(G, axis=1)
        g = G[np.arange(n), k]
        return g - need, g, [lks[j] for j in k]

    FINE_CHUNK = 2_000_000    # points per lower-bound lookup (memory only)

    def _mesh_gaps(self, cov: "MeshCover", T, thr: float) -> np.ndarray:
        """Per link pose T (r, 4, 4, link -> part frame, mm): a lower bound of the gap of the link's mesh to the
        stone, less arm_pad: the least over the coarse balls, a coarse ball under thr read by its fine balls (the
        larger of the two bounds; a NaN reads as in the stone)."""
        R, t = T[:, :3, :3], T[:, :3, 3]
        out = np.empty(len(T))
        thr = np.broadcast_to(np.asarray(thr, float), (len(T),))       # one threshold per pose, or one for all
        step = max(1, self.FINE_CHUNK // max(len(cov.c), 1))
        for s in range(0, len(T), step):
            Rs, ts = R[s:s + step], t[s:s + step]
            P = np.einsum("nij,mj->nmi", Rs, cov.c) + ts[:, None, :]
            dc = self.model.lower_bound(P) - cov.r[None, :] - self.arm_pad
            dc = np.where(np.isnan(dc), -np.inf, dc)
            rr, jj = np.nonzero(dc < thr[s:s + step, None])
            cnt = cov.start[jj + 1] - cov.start[jj]
            a = 0
            while a < len(rr):                               # the fine balls of the coarse balls under thr
                b = a + max(int(np.searchsorted(np.cumsum(cnt[a:]), self.FINE_CHUNK, side="right")), 1)
                r_, j_, c_ = rr[a:b], jj[a:b], cnt[a:b]
                own = np.repeat(np.arange(len(r_)), c_)
                fi = np.repeat(cov.start[j_] - np.concatenate([[0], np.cumsum(c_)[:-1]]), c_) + np.arange(c_.sum())
                Pf = np.einsum("kij,kj->ki", Rs[r_[own]], cov.fc[fi]) + ts[r_[own]]
                df = self.model.lower_bound(Pf) - cov.fr[fi] - self.arm_pad
                best = np.full(len(r_), np.inf)
                np.minimum.at(best, own, np.where(np.isnan(df), -np.inf, df))
                dc[r_, j_] = np.maximum(dc[r_, j_], best)
                a = b
            out[s:s + step] = dc.min(axis=1)
        return out

    def _table_reach(self) -> float:
        """Upper bound (mm) of how far any arm capsule or mesh-cover point can sit from the turntable rotation axis,
        including the root-to-joint-1 chain offsets (O98) and any setup frame translation in _base()."""
        if self.arm is None:
            return 0.0
        b_mm = max(float(np.linalg.norm(self.work[:3, 3])), float(np.linalg.norm(self._base()[:3, 3]))) * 1000.0
        return b_mm + float(getattr(self.arm, "base_reach", self.arm.reach.max(initial=0.0)))

    def _arm_swept(self, qa, qb, ea, eb) -> bool:
        """The robot's links on the joint motion qa -> qb (table ea -> eb), sampled so that no link point moves more
        than ARM_MOVE_MM between samples (joint reach bounds), each sample's balls grown by half of that."""
        if self.arm is None:
            return False
        dq = np.abs(np.asarray(qb, float) - np.asarray(qa, float))
        rt = self._table_reach()
        move = float(dq @ self.arm.reach) + abs(float(eb) - float(ea)) * rt
        n = max(int(math.ceil(move / self.ARM_MOVE_MM)), 1)
        if n > self.SWEPT_MAX:
            return True
        t = np.linspace(0.0, 1.0, n + 1)
        Q = np.asarray(qa, float)[None] + (np.asarray(qb, float) - np.asarray(qa, float))[None] * t[:, None]
        E = float(ea) + (float(eb) - float(ea)) * t
        keep, self.arm_pad = self.arm_pad, min(0.5 * move / n, 0.5 * self.ARM_MOVE_MM)
        try:
            return bool((~(self.arm_gaps(Q, E)[0] > 0)).any())
        finally:
            self.arm_pad = keep

    def arm_moves_hit(self, QA, QB, EA, EB, endpoints_checked: bool = False) -> np.ndarray:
        """Batched swept check of the robot's links on QA[j] -> QB[j] (table EA[j] -> EB[j] rad). Uses an upper bound
        on each link's arc length (chord bound plus curvature bound, capped by the joint-reach bound) to size the
        samples at <= ARM_MOVE_MM, screens in chunks with arm_pad = 0.5 * ARM_MOVE_MM, and refines any hit with
        _arm_swept."""
        QA = np.asarray(QA, float).reshape(-1, self.robot.dof)
        QB = np.asarray(QB, float).reshape(-1, self.robot.dof)
        m = len(QA)
        out = np.zeros(m, bool)
        if self.arm is None or not m:
            return out
        EA = np.asarray(EA, float).reshape(m)
        EB = np.asarray(EB, float).reshape(m)
        dq = np.abs(QB - QA)
        de = np.abs(EB - EA)
        rt = self._table_reach()
        mv = dq @ self.arm.reach + de * rt
        omega = dq.sum(axis=1) + de
        if not hasattr(self, "_arm_local_max"):
            self._arm_local_max = np.array([
                max(float(np.linalg.norm(self._arm_p[self._arm_sel[ln]], axis=1).max()),
                    float(np.linalg.norm(self._mesh[ln].fc, axis=1).max()) if ln in self._mesh else 0.0)
                for ln in self.arm.links
            ])
        fa, fb = self.arm.frames(QA), self.arm.frames(QB)
        Xa, Xb = self._to_part(EA), self._to_part(EB)
        chord = np.zeros(m)
        for li, ln in enumerate(self.arm.links):
            Ta = np.einsum("nij,njk->nik", Xa, fa[ln])
            Tb = np.einsum("nij,njk->nik", Xb, fb[ln])
            dt = np.linalg.norm(Tb[:, :3, 3] - Ta[:, :3, 3], axis=1)
            dR = np.linalg.norm((Tb[:, :3, :3] - Ta[:, :3, :3]).reshape(m, 9), axis=1)
            chord = np.maximum(chord, dt + self._arm_local_max[li] * dR)
        arc = np.minimum(mv, chord + (2.0 / 3.0) * omega * mv)
        n = np.maximum(1, np.ceil(arc / self.ARM_MOVE_MM)).astype(np.int64)
        too = n > self.SWEPT_MAX
        out[too] = True
        need_sample = (~too) & (n > 1 if endpoints_checked else np.ones(m, bool))
        cand0 = np.nonzero(need_sample)[0]
        if not len(cand0):
            return out
        keep, self.arm_pad = self.arm_pad, 0.5 * self.ARM_MOVE_MM
        try:
            need = self.clearance.get("arm", 0.0)
            req = 0.5 * arc[cand0] + 2.0 * self.model.cell
            ma = np.empty(len(cand0))
            mb = np.empty(len(cand0))
            for c0 in range(0, len(cand0), 4096):
                sl = cand0[c0:c0 + 4096]
                # the links read on their meshes under need + req of the row's own move (b4add89: the largest req
                # of the chunk). The screen asks only ma, mb >= 0 and > req: a link or coarse ball at or above
                # need + req + 1e-6 passes both with and without its finer read, every other one is read alike, so
                # safe and end_bad are the same (the cap at 80 mm is the same value either way)
                rbj = need + np.minimum(req[c0:c0 + 4096] + 1e-6, 80.0)
                # a joint row read once (the end of one move is the start of the next) under the larger of its
                # thresholds; its value depends on that row and threshold only
                QE = np.vstack([np.column_stack([QA[sl], EA[sl]]), np.column_stack([QB[sl], EB[sl]])])
                u_, inv_ = _unique_rows(QE)
                rb = None
                if self._mesh:
                    rb = np.full(len(u_), -np.inf)
                    np.maximum.at(rb, inv_, np.concatenate([rbj, rbj]))
                gu = self.arm_gaps(u_[:, :-1], u_[:, -1], refine_below=rb)[0][inv_]
                ma[c0:c0 + 4096] = gu[:len(sl)]
                mb[c0:c0 + 4096] = gu[len(sl):]
            end_bad = (~(ma > 0)) | (~(mb > 0))
            safe = (~end_bad) & (np.minimum(ma, mb) > req)
            idx = cand0[~safe]
            if len(idx):
                cnt = (n[idx] - 1) if endpoints_checked else (n[idx] + 1)
                pos = np.repeat(np.arange(len(idx)), cnt)
                jj = idx[pos]
                off = np.repeat(np.cumsum(cnt) - cnt, cnt)
                num = (np.arange(int(cnt.sum())) - off) + (1 if endpoints_checked else 0)
                ts = num / np.repeat(n[idx], cnt)
                Qs = QA[jj] + (QB[jj] - QA[jj]) * ts[:, None]
                Es = EA[jj] + (EB[jj] - EA[jj]) * ts
                bad = np.zeros(len(jj), bool)
                for c0 in range(0, len(jj), 4096):
                    bad[c0:c0 + 4096] = ~(self.arm_gaps(Qs[c0:c0 + 4096], Es[c0:c0 + 4096])[0] > 0)
                cand = np.zeros(m, bool)
                np.logical_or.at(cand, jj, bad)
            else:
                cand = np.zeros(m, bool)
            cand[cand0[end_bad]] = True
        finally:
            self.arm_pad = keep
        for r in np.nonzero(cand)[0]:
            out[r] = self._arm_swept(QA[r], QB[r], float(EA[r]), float(EB[r]))
        return out

    def cut_moves_hit(self, QA, QB, EA, EB, TA=None, TB=None, endpoints_checked: bool = False) -> np.ndarray:
        """True per cutting move j where a rigid tool body (shank, holder, spindle; never the cutting flutes) or a
        robot link meets the stone present on the posted straight TCP motion or on the joint motion (O99)."""
        QA = np.asarray(QA, float).reshape(-1, self.robot.dof)
        QB = np.asarray(QB, float).reshape(-1, self.robot.dof)
        m = len(QA)
        if not m:
            return np.zeros(0, bool)
        EA = np.asarray(EA, float).reshape(m)
        EB = np.asarray(EB, float).reshape(m)
        TA_ = self.robot.tcp_many(QA) if TA is None else np.asarray(TA, float).reshape(m, 4, 4)
        TB_ = self.robot.tcp_many(QB) if TB is None else np.asarray(TB, float).reshape(m, 4, 4)

        def body_hits(tips, axes):
            return StockGuard._hits_at(self, tips, axes)

        out = np.zeros(m, bool)
        if len(self._t):
            from .statue_ops import _rotmat, _rotvec
            rel = np.einsum("nji,njk->nik", TA_[:, :3, :3], TB_[:, :3, :3])
            rv = _rotvec(rel)

            def pose_at(j, t):
                R = np.einsum("nij,njk->nik", TA_[j, :3, :3], _rotmat(rv[j] * t[:, None]))
                T = np.zeros((len(j), 4, 4))
                T[:, :3, :3] = R
                T[:, :3, 3] = TA_[j, :3, 3] + (TB_[j, :3, 3] - TA_[j, :3, 3]) * t[:, None]
                T[:, 3, 3] = 1.0
                return self._part_poses_many(T, EA[j] + (EB[j] - EA[j]) * t)

            out |= np.asarray(self._moves_hit(pose_at, m, hits_fn=body_hits), bool)
            rest_j = np.nonzero(~out)[0]
            if len(rest_j):
                QAr, QBr, EAr, EBr = QA[rest_j], QB[rest_j], EA[rest_j], EB[rest_j]

                def joint_at(j, t):
                    Q = QAr[j] + (QBr[j] - QAr[j]) * t[:, None]
                    return self._part_poses_many(self.robot.tcp_many(Q), EAr[j] + (EBr[j] - EAr[j]) * t)

                out[rest_j] |= np.asarray(self._moves_hit(joint_at, len(rest_j), hits_fn=body_hits), bool)
        rest_a = np.nonzero(~out)[0]
        if len(rest_a) and self.arm is not None:
            out[rest_a] |= self.arm_moves_hit(QA[rest_a], QB[rest_a], EA[rest_a], EB[rest_a],
                                              endpoints_checked=endpoints_checked)
        return out

    def in_collision(self, q, e1=None) -> bool:
        ang, why = self._held_angle() if e1 is None else self._guard_angle(e1)
        if why:
            return self._refuse(why)
        if self.hits([q], [ang])[0]:
            return True
        from .planner import collides
        return collides(self.inner, q, e1)

    def in_collision_many(self, Q, e1=None, certify: bool = True) -> np.ndarray:
        from .planner import collides_many
        Q = np.asarray(Q, float).reshape(-1, self.robot.dof)
        if e1 is None:
            a0, why = self._held_angle()
            if why:
                return self._refuse(why, len(Q))
            rows, E = None, np.full(len(Q), a0)
        else:
            rows, E, why = self._axis_rows(e1, len(Q))
            if why:
                return self._refuse(why, len(Q))
        out = self.hits(Q, E)
        rest = np.nonzero(~out)[0]
        if len(rest):
            out[rest] = collides_many(self.inner, Q[rest], None if rows is None else np.asarray(rows)[rest])
        return out

    def joint_moves_hit(self, QA, QB, EA, EB) -> np.ndarray:
        return self._cg.joint_moves_hit(self, QA, QB, EA, EB)

    def pose_moves_hit(self, TA, TB, EA, EB) -> np.ndarray:
        return self._cg.pose_moves_hit(self, TA, TB, EA, EB)

    def extra_swept(self, qa, qb, ea=None, eb=None) -> bool:
        ab, why = self._swept_angles(ea, eb)
        if why:
            return self._refuse(why)
        a, b = ab
        if bool(self.joint_moves_hit([qa], [qb], [a], [b])[0]) or self._arm_swept(qa, qb, a, b):
            return True
        f = getattr(self.inner, "extra_swept", None)       # positioner fix 12: the axis values as given (pairs stay pairs)
        return bool(f(qa, qb, ea, eb)) if f is not None else False

    def in_collision_swept(self, qa, qb, ea=None, eb=None) -> bool:
        ab, why = self._swept_angles(ea, eb)
        if why:
            return self._refuse(why)
        ea_, eb_ = ab
        if bool(self.joint_moves_hit([qa], [qb], [ea_], [eb_])[0]) or self._arm_swept(qa, qb, ea_, eb_):
            return True
        from .planner import collides_swept
        return collides_swept(self.inner, qa, qb, ea, eb)

    def in_collision_swept_many(self, A, B, EA=None, EB=None) -> np.ndarray:
        """in_collision_swept of every segment A[k] -> B[k]: the guard's own checks on all, the inner batch check
        only on the segments the guard passed (same verdicts as row by row). EA / EB: angles, or (E1, E2) pairs on a
        two-axis positioner (CutterGuard._axis_rows); the inner backend gets them as given."""
        A = np.asarray(A, float).reshape(-1, self.robot.dof)
        B = np.asarray(B, float).reshape(-1, self.robot.dof)
        n = len(A)
        out = np.zeros(n, bool)
        if not n:
            return out
        ra, rb, ea, eb, why = self._swept_rows(EA, EB, n)
        if why:
            return self._refuse(why, n)
        out[:] = np.asarray(self.joint_moves_hit(A, B, ea, eb), bool)
        for k in np.nonzero(~out)[0]:
            out[k] = self._arm_swept(A[k], B[k], ea[k], eb[k])
        rest = np.nonzero(~out)[0]
        if len(rest):
            many = getattr(self.inner, "in_collision_swept_many", None)
            if many is not None and EA is None and EB is None:
                out[rest] = np.asarray(many(A[rest], B[rest]), bool)
            else:
                from .planner import collides_swept
                out[rest] = [collides_swept(
                    self.inner, A[k], B[k], None if ra is None else ra[k], None if rb is None else rb[k]) for k in rest]
        return out

# ------------------------------------------------------------------------------------------------ the step
def _cell_of(backend):
    c = getattr(backend, "cell", None)
    return c if c is not None and hasattr(c, "set_body_clearance") else None


def apply_clearance(backend, station, arm_extra_mm: float = 0.0) -> Tuple[dict, List[str]]:
    """Put the station's body clearances (and the arm's stock extra) on the backend's cell. Returns the clearance
    table and the body classes without a value."""
    table, unset = cell_limits.clearance_settings(getattr(station, "body_clearance", None))
    cell = _cell_of(backend)
    if cell is not None:
        cell.set_body_clearance({k: v for k, v in table.items()},
                                {"arm": float(arm_extra_mm)} if arm_extra_mm > 0 else {})
    return table, unset


def wrap(backend, robot, work, F, yaw0: float, p: dict, station, part, tool=None):
    """The backend of a statue step with the stone present checked (StockGuard), and the step's notes. Sets the body
    clearances on the cell in any case. Returns (backend, notes, model or None, refuse).

    refuse: "" for a step that is not a finishing-type statue step (no REF_KEY in p); for a finishing step, why
    every cut sample of the step is refused by the engagement rule (O69), or "" when the StockGuard measures it. The
    rule is never skipped: engagement_of is asked for every finishing step, and a finishing step without a
    StockGuard (no collision check, no roughing chain before it, no part, a tool body off the axis) has no stone
    model to measure the engagement against, so every cut sample is refused with that reason (review of 2026-11-30,
    item 1)."""
    ref = (p or {}).get(REF_KEY)
    table, unset = apply_clearance(backend, station, 0.0)
    notes = []
    if ref is None:
        return backend, notes, None, ""
    from . import spindles
    st = backend.cutter_state() if backend is not None and hasattr(backend, "cutter_state") else None
    body = None
    if st is not None and tool is not None and not st[3]:
        body = spindles.collision_cutter(tool, spindles.stickout(tool), st[1], list(st[2]))
    # the rigid bodies the guard checks: none built, so no shank checks the stone above the flutes (item 5)
    got, why = engagement_of(station, tool, body.rigid if body is not None else [])

    def plain(reason):
        w = engagement_of(station, tool)[1]           # no guard: the limit and the tool data still say their part
        return backend, notes, None, ("no stone model to measure the tool's engagement against ({}): the engagement "
                                      "rule refuses every cut sample".format(reason) + ("; " + w if w else ""))
    if backend is None or not getattr(backend, "checks_collision", False):
        return plain("the step is planned without a collision check")
    if "rough" not in ref:
        notes.append(ref.get("why", "no stock model"))
        return plain(ref.get("why", "no stock model"))
    model = model_of(ref, station, part)
    if model is None:
        notes.append("no part")
        return plain("no part")
    sp = getattr(backend, "spindle", None)
    stack = tool_stack(sp, body, robot.tcp_offset)
    if stack is None:
        notes.append("a tool body is not coaxial with the tool axis")
        return plain("a tool body is not coaxial with the tool axis")
    need = {c: table[(c, "stock")] for c in cell_limits.BODY_CLASSES}
    cell = _cell_of(backend)
    caps = arm_capsules(cell, robot) if cell is not None else None
    if not caps:
        notes.append(("arm_not_covered", {}))
    mesh = arm_meshes(cell, robot) if caps else None
    sg = StockGuard(backend, robot, work, F, yaw0, model, stack, need, caps or None, mesh)
    if got is not None:
        sg.set_engagement(*got)
    else:
        sg.engage_why = why
    return sg, notes, model, why


def engagement_of(station, tool, rigid=None) -> Tuple[Optional[tuple], str]:
    """((r, L, ball, limit, tool id), "") of the step's tool for the engagement rule, or (None, why). The limit is
    the job's value for the tool (Station.stone_engagement_mm: {tool id: mm or {"mm": mm, ...}}, a number: not a
    bool, not a text); the cutting part is the tool data's: diameter, flute length (the full flute, at most the
    stickout) and kind. Nothing is defaulted: a missing or unusable value is (None, why).

    rigid: the rigid bodies (spindles.CutterBodies.rigid) the stone guard checks; None = those the tool data gives
    (spindles.collision_cutter). The engagement rule counts the stone along the flutes only, so the stone between the
    flute top and the tool's collet face is the shank body's: where the flutes stop short of the collet face and no
    shank body spans the rest, neither rule checks that stone, and the result is (None, why) (review of 2026-11-30,
    item 5)."""
    tid = str(getattr(tool, "id", "") or "")
    if tool is None:
        return None, "the step's tool is not known"
    tab = getattr(station, "stone_engagement_mm", None) or {}
    v = tab.get(tid) if isinstance(tab, dict) else None
    if isinstance(v, dict):
        v = v.get("mm")
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        lim = float("nan")                  # a bool or a text is not a limit (item 6)
    else:
        lim = float(v)
    if not (math.isfinite(lim) and lim >= 0):
        return None, ("no stone engagement limit for tool {} in the job data (Station.stone_engagement_mm, mm: the "
                      "finishing allowance plus tolerance the tool may take, a number; no default)".format(tid or "?"))
    D = float(getattr(tool, "diameter", 0.0) or 0.0)
    fl = float(getattr(tool, "flute_length", 0.0) or 0.0)
    if not (D > 0 and fl > 0):
        return None, "tool {} states no diameter or no flute length (the engagement is counted along the flute)" \
            .format(tid or "?")
    from .. import statue as S
    from . import spindles
    try:
        c = S.cutter_from_tool(tool)
    except ValueError as e:
        return None, "tool {}: {}".format(tid or "?", e)
    if rigid is None:
        rigid = spindles.collision_cutter(tool, spindles.stickout(tool)).rigid
    gap = float(c.stickout) - float(c.flute)
    if gap > 1e-6:
        shank = sum(float(ln) for nm, d, z0, ln in rigid if nm == "shank" and float(d) > 0)
        if not (shank >= gap - 1e-6):
            return None, ("tool {}: no shank body spans the {:g} mm from the flute top to the collet face (the tool "
                          "data lacks its stickout or shank diameter, or the body is not built): the stone there is "
                          "checked by neither the engagement rule nor the body clearance".format(tid or "?", gap))
    # a ball cutter as the ball and the cylinder above it; any other kind as the cylinder of its largest radius
    # (which holds it)
    return (float(c.radius), float(c.flute), c.kind == "ball", lim, tid), ""


def stock_text(model: StockModel, stack) -> str:
    return ("stone present: {}, grid {:g} mm; tool bodies {} and the robot's links (capsule covers) checked against "
            "it".format(model.source, model.cell, ", ".join(sorted({s[0] for s in stack})) or "none"))


# ------------------------------------------------------------------------------------------------ body gaps
def cell_gaps(cell, Q, E=None, band_mm: float = GAP_BAND_MM) -> Tuple[np.ndarray, List[str], List[str]]:
    """Per joint row: the least distance (mm) of a rigid link (a body class, cell_limits.body_class) to a fixed
    obstacle (the part, the table, the other obstacles) within band_mm (inf beyond), the link and the obstacle.
    Tesseract distance query (contact distance band_mm) on its own discrete manager; each distance is Bullet's less
    robot.TOUCH_TOL_MM (a lower bound, the cell's touch rule)."""
    from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                        ContactTestType_ALL)
    from tesseract_robotics.tesseract_common import CollisionMarginData
    Q = np.asarray(Q, float).reshape(-1, len(cell.joint_names))
    if hasattr(cell, "_refuse_bad_scene"):
        cell._refuse_bad_scene()        # its own manager: no gap (inf reads as clear) on a cell with set-up errors
    n = len(Q)
    d = np.full(n, np.inf)
    bl, ob = [""] * n, [""] * n
    if not n:
        return d, bl, ob
    # positioner fix 10: E is one row of external-axis values per joint row, (n, ne), or (n,) with one external joint
    # (robot._ext_rows, never reshaped or copied to every axis); E None = the values the cell holds. On a cell with no
    # external joint E is not used (no axis in the scene). Anything else raises ValueError with the reason.
    ne = len(cell.ext_joints)
    Er = None
    if ne:
        from ..positioner import real_check
        from ..robot import _ext_rows
        if E is None:
            why = cell._stored_ext_problem()
        else:
            Ea, why = real_check(E, "E (the external-axis rows)")
            if why is None:
                Er, why = _ext_rows(Ea, n, ne, "E (the external-axis rows)")
        if why:
            raise ValueError("cell_gaps refused: " + why)
    if cell._mgr is None:                       # the first check makes the state solver and the contact managers
        cell.in_collision(Q[0], 0.0, None if Er is None else Er[0])
        if cell._mgr is None:
            raise ValueError("cell_gaps refused: the first check of the cell was refused ({})".format(cell.last_refusal))
    env = cell.env
    active = [str(x) for x in env.getActiveLinkNames()]
    mov = [a for a in active if cell_limits.body_class(a) is not None and not a.startswith("turntable")
           and a != "part" and a not in cell.obstacles]           # a fixture an E1 table carries is an obstacle
    m = env.getDiscreteContactManager()
    m.setActiveCollisionObjects(mov)
    # Bullet's distance overestimates by up to the touch tolerance (robot.TOUCH_TOL_MM): the band is widened by it and
    # every distance read less it (a lower bound), as the cell's contact margins (Cell.margin_data); a touch at the
    # clearance never reads as a gap over it (touch-is-hit audit, S2: +0.0123 mm read on a touching relief)
    from ..robot import TOUCH_TOL_MM
    m.setCollisionMarginData(CollisionMarginData((band_mm + TOUCH_TOL_MM) / 1000.0))
    names = cell.joint_names + list(cell.ext_joints)
    acm = env.getAllowedCollisionMatrix()
    for i in range(n):
        if ne:
            e = np.asarray(cell.ext_values if Er is None else Er[i], np.float64).reshape(ne)
            cell._solver.setState(names, np.concatenate([Q[i], e]))
        else:
            cell._solver.setState(cell.joint_names, Q[i])
        s = cell._solver.getState()
        m.setCollisionObjectsTransform(s.link_transforms)
        res = ContactResultMap()
        m.contactTest(res, ContactRequest(ContactTestType_ALL))
        vec = ContactResultVector()
        res.flattenMoveResults(vec)
        for k in range(len(vec)):
            a, b = str(vec[k].link_names[0]), str(vec[k].link_names[1])
            if a not in mov:
                a, b = b, a
            if a not in mov or b in mov or acm.isCollisionAllowed(a, b):
                continue
            dist = float(vec[k].distance) * 1000.0 - TOUCH_TOL_MM
            if dist < d[i]:
                d[i], bl[i], ob[i] = dist, a, b
    return d, bl, ob


# ------------------------------------------------------------------------------------------------ per-sample gaps
def in_band(v) -> np.ndarray:
    """A gap kept when within GAP_BAND_MM, inf beyond; a NaN stays NaN (not known), never inf (clear)."""
    v = np.asarray(v, np.float32)
    return np.where(v >= GAP_BAND_MM, np.float32(np.inf), v)


def _tilted(program) -> bool:
    return any(st.kind == "setup" and abs(float(st.params.get("tilt", 0.0) or 0.0)) > 1e-9 for st in program.steps)


def measure(station, robot, program, tools, part, backend, segs) -> Optional[dict]:
    """The least rigid-body gaps of every posted sample of the statue steps with a stock model (and their links),
    module text: to the stone present ("stock": tool bodies and the robot's links, the lower bound the planner
    keeps), to the finished part ("part": tool bodies, signed mesh distance of the axis samples less the covering
    radius) and to the table top ("table": tool bodies). Returns arrays (inf = farther than GAP_BAND_MM, NaN = not
    measured), the body names, a summary, and errors for posted samples under the clearance in use (stone)."""
    if backend is None or not getattr(backend, "checks_collision", False) or not segs:
        return None
    if _tilted(program):
        return {"notes": [], "errors": [],
                "warnings": [cell_limits.warning_text(
                    "gaps_not_measured", why="a setup tilts the part (the measure takes the table angle only)")]}
    table, unset = cell_limits.clearance_settings(getattr(station, "body_clearance", None))
    sp = station.spindle_model()
    cell = _cell_of(backend)
    work = station.work_frame()
    n_all = int(sum(len(sg.q) for sg in segs))
    # NaN: a sample not measured (no stock model, no tool, a body off the tool axis); inf: farther than the band
    out = {k: np.full(n_all, np.nan, np.float32) for k in ("stock", "part", "table")}
    body = {k: np.full(n_all, -1, np.int16) for k in ("stock", "part", "table")}
    need = np.zeros(n_all, np.float32)
    measured_m = np.zeros(n_all, bool)
    names: List[str] = []

    def code(nm):
        if nm not in names:
            names.append(nm)
        return names.index(nm)
    tt = getattr(station, "turntable", None) or {}
    R_tab = float(tt.get("diameter", 0.0) or 0.0) * 500.0
    refs, caps = {}, None
    mesh = None
    if cell is not None:
        caps = arm_capsules(cell, robot) or None
        mesh = arm_meshes(cell, robot) if caps else None
    from . import catalog, spindles
    from .. import statue as S
    from . import statue_ops as SO
    tcp0 = np.asarray(robot.tcp_offset, float).copy()
    measured = 0
    a = 0
    try:
        for sg in segs:
            b = a + len(sg.q)
            k = int(sg.step)
            if b == a or not (0 <= k < len(program.steps)) or sg.tool not in tools:
                a = b
                continue
            st = program.steps[k]
            if k not in refs:
                refs[k] = step_ref(station, program, k, st.kind, part)
            ref = refs[k]
            model = model_of(ref, station, part) if ref and "rough" in ref else None
            if model is None:
                a = b
                continue
            p = dict(catalog.default_params(catalog.BY_ID[st.kind]), **st.params)
            tool = tools[sg.tool]
            ext = str(p.get("extension", "") or "")
            segs_ext = S.parse_extension(ext) if ext.strip() else []
            ext_mm = float((station.tool_extensions or {}).get(sg.tool, 0.0)) if segs_ext else 0.0
            bd = spindles.collision_cutter(tool, spindles.stickout(tool), ext_mm, segs_ext)
            stack = tool_stack(sp, bd, sg.tcp_offset)
            if stack is None:
                a = b
                continue
            robot.tcp_offset = np.asarray(sg.tcp_offset, float)
            g = StockGuard(None, robot, work, np.eye(4), 0.0, model, stack,
                           {c: table[(c, "stock")] for c in cell_limits.BODY_CLASSES}, caps, mesh)
            g._pad, g.arm_pad = 0.0, 0.0              # the gaps as they are (the planner kept the growth on top)
            Q = np.asarray(sg.q, float)
            E = np.asarray(sg.e1, float) if sg.e1 is not None else np.full(len(Q), float(sg.yaw))
            for c0 in range(0, len(Q), 20000):
                c1 = min(len(Q), c0 + 20000)
                tips, axes = g._part_poses_many(robot.tcp_many(Q[c0:c1]), E[c0:c1])
                m_, gs, bs = g.gaps_at(tips, axes)
                ma, ga, la = g.arm_gaps(Q[c0:c1], E[c0:c1])
                idx = np.arange(a + c0, a + c1)
                measured_m[idx] = True
                use_arm = ga < gs
                out["stock"][idx] = np.where(use_arm, ga, gs)
                need[idx] = np.where(use_arm, table[("arm", "stock")],
                                     [table[(stack[x][1], "stock")] if x >= 0 else 0.0 for x in bs])
                body["stock"][idx] = [code(la[j]) if use_arm[j] else
                                      (code("{} {}".format(sg.tool, stack[bs[j]][0])) if bs[j] >= 0 else -1)
                                      for j in range(c1 - c0)]
                # the finished part and the table top: the tool bodies' axis samples
                P = tips[:, None, :] + axes[:, None, :] * g._t[None, :, None]
                Pf = P.reshape(-1, 3)
                rr = np.broadcast_to(g._r[None, :], P.shape[:2]).reshape(-1)
                coarse = model._grid_bound(Pf, model.part_g, model.part_hot, model.part_border_lb)
                dp = coarse.copy()
                ask = np.nonzero(coarse - rr < GAP_BAND_MM)[0]
                if len(ask):
                    reach = GAP_BAND_MM + float(rr.max()) + model.h + 1.0
                    d, _, fid, W = SO.guard_closest(model.part, Pf[ask], reach)
                    ok = np.isfinite(d) & (fid >= 0)
                    v = np.where(ok, d, reach)
                    if ok.any():
                        v[ok] = SO.guard_side(model.part, Pf[ask][ok], d[ok], fid[ok], W[ok])
                    dp[ask] = np.maximum(coarse[ask], v)
                gp = (dp - rr).reshape(P.shape[:2])
                kp = np.argmin(gp, axis=1)
                vp = gp[np.arange(len(kp)), kp]
                out["part"][idx] = in_band(vp)
                body["part"][idx] = [code("{} {}".format(sg.tool, stack[g._body[x]][0])) for x in kp]
                if R_tab > 0:
                    over = np.hypot(P[..., 0], P[..., 1]) <= R_tab + g._r[None, :]
                    gt = np.where(over, P[..., 2] - g._r[None, :], np.inf)
                    kt = np.argmin(gt, axis=1)
                    vt = gt[np.arange(len(kt)), kt]
                    out["table"][idx] = in_band(vt)
                    body["table"][idx] = np.where(np.isfinite(vt), [code("{} {}".format(sg.tool, stack[g._body[x]][0]))
                                                                    for x in kt], -1)
            measured += len(Q)
            a = b
    finally:
        robot.tcp_offset = tcp0
    ok_all = np.concatenate([np.asarray(sg.ok, bool) for sg in segs]) if segs else np.zeros(0, bool)
    # a measured sample whose gap is not a number is under its clearance (not known to be clear)
    under = ok_all & measured_m & ~(out["stock"] > need)     # at the clearance is under it (touch is a hit)
    errors = []
    if under.any():
        i0 = int(np.nonzero(under)[0][np.argmin(np.nan_to_num(out["stock"][under], nan=-np.inf))])
        errors.append("{} posted samples have a rigid body under its clearance from the stone present (least {:.2f} "
                      "mm, {}, sample {}): not posted".format(int(under.sum()), float(out["stock"][i0]),
                                                              names[body["stock"][i0]] if body["stock"][i0] >= 0
                                                              else "?", i0))
    summary = {"measured_samples": measured, "band_mm": GAP_BAND_MM, "under_clearance": int(under.sum())}
    for kname in ("stock", "part", "table"):
        v = np.where(ok_all & ~np.isnan(out[kname]), out[kname], np.inf)
        if np.isfinite(v).any():
            j = int(np.argmin(v))
            summary["least_" + kname] = {"mm": round(float(v[j]), 3), "sample": j,
                                         "body": names[body[kname][j]] if body[kname][j] >= 0 else ""}
    notes = ["body gaps: {} posted samples measured (statue steps with the stone present); least to the stone {}, "
             "to the finished part {}, to the table top {}".format(
                 measured, *["{:.2f} mm ({}, sample {})".format(summary[k]["mm"], summary[k]["body"], summary[k]["sample"])
                             if k in summary else "none within {:g} mm".format(GAP_BAND_MM)
                             for k in ("least_stock", "least_part", "least_table")])]
    return {"stock": out["stock"], "part": out["part"], "table": out["table"], "stock_body": body["stock"],
            "part_body": body["part"], "table_body": body["table"], "need": need, "names": names,
            "summary": summary, "errors": errors, "notes": notes}
