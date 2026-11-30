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
  class clearance against "stock" (cell_limits).
- The robot's links: short capsules that follow each convex collision mesh's radius profile along its principal
  axis (profile_capsules: the upper concave envelope of the vertices' distance from the axis holds the body).
  Sound; coarser than the mesh where the link is not round about that axis.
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


# ------------------------------------------------------------------------------------------------ reference
def step_ref(station, program, i: int, kind: str) -> Optional[dict]:
    """The stock reference of step i of `program` (plain JSON data, carried in the step parameters to workers):
    {"rough": chain parameters, "setups": n, "steps": [labels]} or {"why": reason}; None for a step that is not a
    finishing-type statue step."""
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
    state = {pn: ROUGH_STATE.get(pn) for pn in progs if (ROUGH_STATE.get(pn) or {}).get("chain") == chain}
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


def record_rough(program, station, unreachable: int, errors: int, left_out: int = 0,
                 left_out_unknown: bool = False, cuts: Optional[dict] = None,
                 trimmed: Optional[list] = None) -> Optional[dict]:
    """Record the roughing of `program` as planned (studio.program._expand): its samples not ok, its errors and its
    left-out cuts and moves (reach-dropped points, trimmed moves, steps that post no cut). Returns the record (it is
    saved with the result file, studio.result, and registered again when that file is loaded).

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
    """A roughing record read back from a result file (studio.result.load): another session's roughing as planned."""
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


class StockModelError(ValueError):
    """A stock model that cannot stand for the stone (a value that is not a number)."""


# ------------------------------------------------------------------------------------------------ the model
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
        self.g, self.hot, self.border_lb = self._bound_grid(self.stone)
        if self.part is not None:
            self.part_g, self.part_hot, self.part_border_lb = self._bound_grid(self._part_mark)

    def _bound_grid(self, mark):
        """Node values (distance to the marked nodes' balls), the cells with a marked corner, the outside bound."""
        mark = np.pad(mark, self.pad)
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
        from ..statue import _edt_pass
        K = int(math.ceil((EDT_REACH_MM if reach is None else reach) / self.cell))
        D = np.where(mark, np.float32(0), np.float32((K + 1) ** 2)).astype(np.float32)
        for axis in range(3):
            D = _edt_pass(D, K, axis)
        g = (np.minimum(np.sqrt(D), np.float32(K)) * np.float32(self.cell) - np.float32(self.h)).astype(np.float32)
        g[mark] = -np.float32(self.h)
        return g

    def lower_bound(self, P, need=None) -> np.ndarray:
        """Lower bound (mm) of the signed distance from points P (..., 3) to the stone. With the part split off
        (_split_part): the smaller of the voxel bound of the far stone and the part distance less allowance + h
        (the part distance from its coarse grid, or exact where the coarse one is under `need` (..., mm): the
        exact query runs only where it can decide)."""
        P = np.asarray(P, float)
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
        got = (g, hot, max(border - self.h, 0.0), (og, shape_g, og + (shape_g - 1) * self.cell), int(ex.sum()))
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

    def _grid_bound(self, P, g, hot, border_lb, frame=None) -> np.ndarray:
        # frame: (origin, shape, far corner) of a grid padded otherwise than by self.pad (the excess grid)
        og, shape_g, hi_g = frame if frame is not None else (self.origin_g, self.shape_g, self.hi_g)
        P = np.asarray(P, float)
        sh = P.shape[:-1]
        P = P.reshape(-1, 3)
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
            ii = i0[inside]
            t = u[inside] - ii
            x, y, z = ii[:, 0], ii[:, 1], ii[:, 2]
            tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
            c00 = f[x, y, z] * (1 - tx) + f[x + 1, y, z] * tx
            c01 = f[x, y, z + 1] * (1 - tx) + f[x + 1, y, z + 1] * tx
            c10 = f[x, y + 1, z] * (1 - tx) + f[x + 1, y + 1, z] * tx
            c11 = f[x, y + 1, z + 1] * (1 - tx) + f[x + 1, y + 1, z + 1] * tx
            v = (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz
            err = self.cell * np.sqrt((t * (1 - t)).sum(axis=1))
            out[inside] = np.where(hot[x, y, z], -self.h, v - err)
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
    key = json.dumps([ref["rough"], station.stock, len(tris), float(tris.sum()), posted, ref.get("rough_tol")],
                     sort_keys=True, default=str)
    if key in _MODELS:
        return _MODELS[key]
    from . import statue_ops as SO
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
        self.reach = np.zeros(len(act))
        for ln in self.links:
            ch = self.chains[ln]
            for k, (O, _, qi) in enumerate(ch):
                if qi >= 0:
                    tail = sum(np.linalg.norm(o[:3, 3]) * 1000.0 for o, _, _ in ch[k + 1:])
                    self.reach[qi] = max(self.reach[qi], tail + ext)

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


class StockGuard:
    """A planner backend around another: its checks plus the rigid tool bodies against the stone present before the
    step (module text). Everything else is the inner backend's (ik, cell, table, the cutter state)."""

    SWEPT_MM = 1.0
    SWEPT_DEG = 0.25
    SWEPT_MAX = 20000

    ARM_STEP_MM = 30.0        # spacing of the samples along an arm capsule (each a ball covering its slice)
    ARM_MOVE_MM = 4.0         # motion checks: largest arm point motion between two checked joint samples

    def __init__(self, inner, robot, work, F, yaw0: float, model: StockModel, stack: List[tuple],
                 clearance: Dict[str, float], arm_caps=None):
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

    def __getattr__(self, name):
        return getattr(self.inner, name)

    @property
    def checks_collision(self):
        return True

    # the pose maths of the cutter guard (part frame, table angle undone)
    def place_part(self, work, yaw: float):
        self._placed_yaw = float(yaw)
        f = getattr(self.inner, "place_part", None)
        if f is not None:
            f(work, yaw)

    def _angle_now(self) -> float:
        return self._cg._angle_now(self)

    def _base(self):
        return self._cg._base(self)

    def _part_poses_T(self, T, E):
        return self._cg._part_poses_T(self, T, E)

    def _part_poses(self, Q, E):
        return self._cg._part_poses(self, Q, E)

    def _part_poses_many(self, T, E):
        return self._cg._part_poses_many(self, T, E)

    def _moves_hit(self, poses_at, m):
        return self._cg._moves_hit(self, poses_at, m)

    # the check
    def gaps_at(self, tips, axes) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per pose: the least (gap - clearance) over the bodies, the least gap (mm, a lower bound) and the body
        index of that gap."""
        tips, axes = np.atleast_2d(tips), np.atleast_2d(axes)
        n = len(tips)
        if not len(self._t) or not n:
            return np.full(n, np.inf), np.full(n, np.inf), np.full(n, -1)
        out_m, out_g, out_b = np.empty(n), np.empty(n), np.empty(n, int)
        for a in range(0, n, 20000):
            P = tips[a:a + 20000, None, :] + axes[a:a + 20000, None, :] * self._t[None, :, None]
            nd = (self._r + self._pad_of() + self._need)[None, :]
            g = self.model.lower_bound(P, np.broadcast_to(nd, P.shape[:2])) - self._r[None, :] - \
                self._pad_of()[None, :]
            m = g - self._need[None, :]
            out_m[a:a + 20000] = m.min(axis=1)
            k = np.argmin(g, axis=1)
            out_g[a:a + 20000] = g[np.arange(len(k)), k]
            out_b[a:a + 20000] = self._body[k]
        return out_m, out_g, out_b

    def body_margins(self, tips, axes) -> Tuple[np.ndarray, np.ndarray]:
        """Per pose: the least (gap - clearance) over the bodies and the index (into the stack) of the body it is
        at (gaps_at names the body of the least gap; with a clearance per class the two can differ)."""
        tips, axes = np.atleast_2d(tips), np.atleast_2d(axes)
        n = len(tips)
        if not len(self._t) or not n:
            return np.full(n, np.inf), np.full(n, -1)
        out_m, out_b = np.empty(n), np.empty(n, int)
        for a in range(0, n, 20000):
            P = tips[a:a + 20000, None, :] + axes[a:a + 20000, None, :] * self._t[None, :, None]
            nd = (self._r + self._pad_of() + self._need)[None, :]
            m = self.model.lower_bound(P, np.broadcast_to(nd, P.shape[:2])) - self._r[None, :] - \
                self._pad_of()[None, :] - self._need[None, :]
            k = np.argmin(np.where(np.isnan(m), -np.inf, m), axis=1)        # a NaN margin is the least
            out_m[a:a + 20000] = m[np.arange(len(k)), k]
            out_b[a:a + 20000] = self._body[k]
        return out_m, out_b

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
        bad = ~(m >= 0)                      # a NaN margin is a hit (not known to be clear)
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
                out[r_] = ~(self.arm_gaps(Q[r_], E[r_])[0] >= 0)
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

    def arm_gaps(self, Q, E):
        """Per joint row: the least (gap - clearance) of the robot's links to the stone, the least gap (a lower
        bound, mm) and the link of that gap."""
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
        k = np.argmin(d, axis=1)
        g = d[np.arange(n), k]
        which = self._arm_link_idx[k]
        return g - need, g, [lks[k] if k >= 0 else "" for k in which]

    def _arm_swept(self, qa, qb, ea, eb) -> bool:
        """The robot's links on the joint motion qa -> qb (table ea -> eb), sampled so that no link point moves more
        than ARM_MOVE_MM between samples (joint reach bounds), each sample's balls grown by half of that."""
        if self.arm is None:
            return False
        dq = np.abs(np.asarray(qb, float) - np.asarray(qa, float))
        rt = float(np.linalg.norm(self.work[:3, 3]) * 1000.0 + self.arm.reach.max(initial=0.0))
        move = float(dq @ self.arm.reach) + abs(float(eb) - float(ea)) * rt
        n = max(int(math.ceil(move / self.ARM_MOVE_MM)), 1)
        if n > self.SWEPT_MAX:
            return True
        t = np.linspace(0.0, 1.0, n + 1)
        Q = np.asarray(qa, float)[None] + (np.asarray(qb, float) - np.asarray(qa, float))[None] * t[:, None]
        E = float(ea) + (float(eb) - float(ea)) * t
        keep, self.arm_pad = self.arm_pad, min(0.5 * move / n, 0.5 * self.ARM_MOVE_MM)
        try:
            return bool((~(self.arm_gaps(Q, E)[0] >= 0)).any())
        finally:
            self.arm_pad = keep

    def in_collision(self, q, e1=None) -> bool:
        if self.hits([q], [self._angle_now() if e1 is None else e1])[0]:
            return True
        from .planner import collides
        return collides(self.inner, q, e1)

    def in_collision_many(self, Q, e1=None, certify: bool = True) -> np.ndarray:
        from .planner import collides_many
        Q = np.asarray(Q, float).reshape(-1, self.robot.dof)
        E = np.broadcast_to(np.asarray(self._angle_now() if e1 is None else e1, float), (len(Q),))
        out = self.hits(Q, E)
        rest = np.nonzero(~out)[0]
        if len(rest):
            out[rest] = collides_many(self.inner, Q[rest], None if e1 is None else np.asarray(E)[rest])
        return out

    def joint_moves_hit(self, QA, QB, EA, EB) -> np.ndarray:
        return self._cg.joint_moves_hit(self, QA, QB, EA, EB)

    def pose_moves_hit(self, TA, TB, EA, EB) -> np.ndarray:
        return self._cg.pose_moves_hit(self, TA, TB, EA, EB)

    def extra_swept(self, qa, qb, ea=None, eb=None) -> bool:
        ea = self._angle_now() if ea is None else float(ea)
        eb = ea if eb is None else float(eb)
        if bool(self.joint_moves_hit([qa], [qb], [ea], [eb])[0]) or self._arm_swept(qa, qb, ea, eb):
            return True
        f = getattr(self.inner, "extra_swept", None)
        return bool(f(qa, qb, ea, eb)) if f is not None else False

    def in_collision_swept(self, qa, qb, ea=None, eb=None) -> bool:
        ea_ = self._angle_now() if ea is None else float(ea)
        eb_ = ea_ if eb is None else float(eb)
        if bool(self.joint_moves_hit([qa], [qb], [ea_], [eb_])[0]) or self._arm_swept(qa, qb, ea_, eb_):
            return True
        return bool(self.inner.in_collision_swept(qa, qb, ea, eb))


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
    sg = StockGuard(backend, robot, work, F, yaw0, model, stack, need, caps or None)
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
    Tesseract distance query (contact distance band_mm) on its own discrete manager."""
    from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                        ContactTestType_ALL)
    from tesseract_robotics.tesseract_common import CollisionMarginData
    Q = np.asarray(Q, float).reshape(-1, len(cell.joint_names))
    n = len(Q)
    d = np.full(n, np.inf)
    bl, ob = [""] * n, [""] * n
    if not n:
        return d, bl, ob
    if cell._mgr is None:
        cell.in_collision(Q[0], 0.0, None if E is None else [float(E[0])])
    env = cell.env
    active = [str(x) for x in env.getActiveLinkNames()]
    mov = [a for a in active if cell_limits.body_class(a) is not None and not a.startswith("turntable")
           and a != "part"]
    m = env.getDiscreteContactManager()
    m.setActiveCollisionObjects(mov)
    m.setCollisionMarginData(CollisionMarginData(band_mm / 1000.0))
    names = cell.joint_names + list(cell.ext_joints)
    acm = env.getAllowedCollisionMatrix()
    for i in range(n):
        if cell.ext_joints:
            e = [float(E[i])] * len(cell.ext_joints) if E is not None else list(cell.ext_values)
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
            dist = float(vec[k].distance) * 1000.0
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
    if cell is not None:
        caps = arm_capsules(cell, robot) or None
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
                refs[k] = step_ref(station, program, k, st.kind)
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
                           {c: table[(c, "stock")] for c in cell_limits.BODY_CLASSES}, caps)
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
    under = ok_all & measured_m & ~(out["stock"] >= need)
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
