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
- The cutting part (ball, flutes) is not checked against the stock: it is meant to cut it.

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
            "programs": progs, "rough_state": state}


# The roughing as posted (review of 2026-11-28, item 2): the stock model carves the roughing as generated, so a
# roughing cut the planner left out (an unreachable or colliding sample, an error) leaves more stone than the model
# holds. studio.program._expand records here, per roughing program planned in this process, its unreachable samples
# and errors with the chain it planned; step_ref carries the record to the workers. A finishing step whose roughing
# program left samples out is refused (rough_refusal); one whose roughing program was not planned here is warned.
ROUGH_STATE: Dict[str, dict] = {}


def record_rough(program, station, unreachable: int, errors: int, left_out: int = 0,
                 left_out_unknown: bool = False) -> Optional[dict]:
    """Record the roughing of `program` as planned (studio.program._expand): its samples not ok, its errors and its
    left-out cuts and moves (reach-dropped points, trimmed moves, steps that post no cut). Returns the record (it is
    saved with the result file, studio.result, and registered again when that file is loaded)."""
    from . import catalog
    rs = [st for st in program.steps if st.kind == ROUGH_KIND]
    if not rs:
        return None
    spec = catalog.BY_ID.get(ROUGH_KIND)
    p = dict(catalog.default_params(spec), **rs[0].params)
    rec = {"program": program.name, "chain": {k: p.get(k) for k in CHAIN_KEYS}, "unreachable": int(unreachable),
           "errors": int(errors), "left_out": int(left_out), "left_out_unknown": bool(left_out_unknown)}
    ROUGH_STATE[program.name] = rec
    return rec


def register_rough(rec: Optional[dict]) -> None:
    """A roughing record read back from a result file (studio.result.load): another session's roughing as planned."""
    if rec and rec.get("program") and rec.get("chain") is not None:
        ROUGH_STATE[str(rec["program"])] = dict(rec)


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
    a few mm above 0, far below the distance to the stone.

    Distance: at a node outside the stone, D = (distance to the nearest stone node) - h, exact for the voxel model
    (separable transform of the node set, exact up to EDT_REACH_MM and capped there, so a farther node reads as
    that far). At a point x of a cell whose 8 corners are all outside the stone: D(x) >= sum_c w_c D(g_c) - cell
    sqrt(sum_axes t (1 - t)) (D is 1-Lipschitz; docs/COLLISION.md section 8, statement 3). A point in a cell with a
    stone corner reads -h (in the stone: refused; its true distance is at most h). Outside the grid: the distance to
    the grid box plus the least border value less half a cell diagonal."""

    def __init__(self, sdf, origin, cell: float, band: float = 3.0, source: str = "", part=None,
                 allowance: float = 0.0):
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
        self.stone = keep
        # the part's own coarse bound: nodes inside the part or within h of its surface stand for it (balls of h)
        allP = self.origin + np.argwhere(np.ones(shape, bool)) * self.cell
        dn, *_ = SO.guard_closest(self.part, allP, self.h * 1.01)
        self._part_mark = (np.isfinite(dn) & (dn <= self.h)).reshape(shape) | inside
        self.near_mm = self.allowance + self.h

    def _edt_g(self, mark) -> np.ndarray:
        from ..statue import _edt_pass
        K = int(math.ceil(EDT_REACH_MM / self.cell))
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
        far = self._grid_bound(P, self.g, self.hot, self.border_lb)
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

    def _grid_bound(self, P, g, hot, border_lb) -> np.ndarray:
        P = np.asarray(P, float)
        sh = P.shape[:-1]
        P = P.reshape(-1, 3)
        out = np.empty(len(P))
        f = g
        u = (P - self.origin_g) / self.cell
        i0 = np.floor(u).astype(np.int64)
        inside = np.all((i0 >= 0) & (i0 < self.shape_g - 1), axis=1)
        if (~inside).any():
            q = P[~inside]
            d = np.linalg.norm(np.maximum(np.maximum(self.origin_g - q, q - self.hi_g), 0.0), axis=1)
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


_MODELS: Dict[str, Optional[StockModel]] = {}


def _tools_of(station) -> dict:
    from .core import lc
    if station.tool_library:
        return {t.id: t for t in lc.read_tool_library(station.tool_library).tools}
    return {t.id: t for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)}


def model_of(ref: Optional[dict], station, part) -> Optional[StockModel]:
    """The StockModel of a reference (step_ref), built once per process and chain; None without one."""
    if not ref or "rough" not in ref or part is None:
        return None
    tris = part[0] if isinstance(part, (tuple, list)) else part
    tris = np.asarray(tris, float).reshape(-1, 3, 3)
    key = json.dumps([ref["rough"], station.stock, len(tris), float(tris.sum())], sort_keys=True, default=str)
    if key in _MODELS:
        return _MODELS[key]
    from . import statue_ops as SO
    c = ref["rough"]
    tool = _tools_of(station)[str(c["tool"])]
    ch = SO._rough_chain(tris, tool, station.stock, SO.parse_setups(c["setups"]), c["stepdown"], c["stepover"],
                         c["allowance"], c.get("cell") or 0.0, c["spindle"], c["table_radius"], c["table_height"],
                         c["clearance"], c.get("stock_cell") or 0.0, c["facing_deg"], c.get("blank") or "")
    st = ch["stock"]
    m = StockModel(st.sdf, st.origin, st.cell, st.band, "the stock after roughing ({} setups: {})".format(
        ref["setups"], ", ".join(ref.get("steps", [])[:3]) + (" ..." if len(ref.get("steps", [])) > 3 else "")),
        part=SO._mesh(tris)[1], allowance=float(c["allowance"]))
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
    clearances on the cell in any case. Returns (backend, notes, model or None)."""
    ref = (p or {}).get(REF_KEY)
    table, unset = apply_clearance(backend, station, 0.0)
    notes = []
    if ref is None:
        return backend, notes, None
    if backend is None or not getattr(backend, "checks_collision", False):
        return backend, notes, None
    if "rough" not in ref:
        notes.append(ref.get("why", "no stock model"))
        return backend, notes, None
    model = model_of(ref, station, part)
    if model is None:
        notes.append("no part")
        return backend, notes, None
    from . import spindles
    st = backend.cutter_state() if hasattr(backend, "cutter_state") else None
    sp = getattr(backend, "spindle", None)
    body = None
    if st is not None and tool is not None and not st[3]:
        body = spindles.collision_cutter(tool, spindles.stickout(tool), st[1], list(st[2]))
    stack = tool_stack(sp, body, robot.tcp_offset)
    if stack is None:
        notes.append("a tool body is not coaxial with the tool axis")
        return backend, notes, None
    need = {c: table[(c, "stock")] for c in cell_limits.BODY_CLASSES}
    cell = _cell_of(backend)
    caps = arm_capsules(cell, robot) if cell is not None else None
    if not caps:
        notes.append(("arm_not_covered", {}))
    return StockGuard(backend, robot, work, F, yaw0, model, stack, need, caps or None), notes, model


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
