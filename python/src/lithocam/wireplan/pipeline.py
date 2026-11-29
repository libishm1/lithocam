# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The wire pipeline on one part: grouping, cut order, leads, table angle, roll and slide, swept frame volume.

    plan = run(report, adjacency, stock_box, support, cell, params, part_mesh=None)
    plan.to_dict()      JSON-serialisable: groups, order, table angle per group, roll and slide per ruling, leads,
                        swept-volume verdicts, rough-cut verdicts, refusals with reasons
    plan.summary()      text for the user

Steps (each a module of lithocam.wireplan; see docs/WIRE_PIPELINE.md):
  1 groups.group_faces       chains of wire faces one sweep cuts
  2 order.plan_order         profiles, features, release; checked with lithocam.offcut (stock before each cut kept)
  3 leads.leads              lead-in and lead-out per group, clear of stock and part
  4 table.choose_table_angle one table angle per group (with a turntable and comfort poses), by reach
    reach.group_reach        roll and slide per ruling (leads included), with and without slide
  5 sweep.sweep_check        the bow frame swept along each cut against the stone present (a lower bound of the
                             distance to the order's stock model before that cut), the table and the pedestal;
                             sweep.rough_cut_needed; sweep.chord_sag (the wire between ruling samples)
  6 table.check_table_constant on the plan's per-ruling table angles (plan_table_check)

Refused, besides the steps' own refusals: `joint_jump` (the roll and slide choice breaks inside a cut although every
ruling has a choice: the cut must be split with the wire withdrawn, which this step does not plan, or done at another
table angle), `wire_sags_into_part`, `fixture_not_checked` (no table or pedestal given and allow_no_fixture not set),
`sag_not_checked` (no part mesh: the wire between rulings cannot be checked), `wire_hits_fixture` (the usable wire
between the pulleys, over the whole cut with its leads, meets the table or the pedestal).

Inputs are plain data: the ruled-face report (JSON or object), an adjacency (lithocam.wireplan.groups), the stock box
(dict in mm, as lithocam.offcut), a lithocam.offcut.Support, and CellData with the robot's ik and in_collision
functions (from lithocam.robot.Cell). Every tolerance and process value is in `Params`, set by the caller.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ._common import Refusal, apply, box_sdf, grid_sdf, jsonable, load_report, mesh_sdf, rot_axis, unit
from .groups import Adjacency, GroupRules, GroupResult, group_faces
from .leads import LeadRules, leads
from .order import OrderResult, OrderRules, plan_order
from .reach import Bow, GroupReach, ReachRules, cut_extent, group_reach
from .sweep import (SweepRules, chord_sag, rotational_volume, rough_cut_needed, sample_sweep, surface_points,
                    sweep_check, wire_band)
from .table import ComfortPose, TableAxis, check_table_constant, choose_table_angle, table_work


@dataclass
class CellData:
    """The caller's cell. ik(T, seed) -> joint solutions of a tool0 pose (base frame, metres); in_collision(q) ->
    bool (None: not checked); work: part frame -> robot base (4x4, metres) at table angle 0; units: model units to
    metres; bow: lithocam.wireplan.reach.Bow; bodies: frame body points in the tool0 frame (metres); table_axis None
    for a cell without a turntable; comfort_poses, table_candidates_deg, table_window_deg: the table choice; wrist:
    joint indices of the wrist; table_top: height of the table top along the table axis from its point (model units;
    no default). fixture_sdf: table and pedestal as one signed distance (model units) in the part frame at table
    angle 0, and fixture_frame says how it moves: "table" (it turns with the table, so it is fixed in the part frame)
    or "world" (fixed in the cell: the pipeline turns it against each group's table angle). Without a fixture the plan
    carries the flag "fixture not checked" and is refused unless allow_no_fixture is set."""
    ik: Callable
    in_collision: Optional[Callable]
    work: np.ndarray
    units: float
    bow: Bow
    bodies: Dict[str, np.ndarray]
    wrist: Sequence[int]
    table_top: float
    table_axis: Optional[TableAxis] = None
    comfort_poses: Sequence[ComfortPose] = ()
    table_candidates_deg: Sequence[float] = ()
    table_window_deg: float = 0.0
    fixture_sdf: Optional[Callable] = None
    fixture_frame: Optional[str] = None
    allow_no_fixture: bool = False
    allow_no_frame: bool = False
    name: str = ""

    def __post_init__(self):
        if self.fixture_sdf is not None and self.fixture_frame not in ("table", "world"):
            raise ValueError("CellData: give fixture_frame 'table' (turns with the table) or 'world' (fixed in the "
                             "cell) with fixture_sdf")


@dataclass
class ChordRules:
    """The wire between ruling samples (lithocam.wireplan.sweep.chord_sag): sag_tol below the wire radius, step with
    step sqrt(2) / 2 < sag_tol. Model units; set by the caller."""
    sag_tol: float
    step: float


def fixture_at(fixture_sdf: Optional[Callable], frame: Optional[str], axis: Optional[TableAxis], angle_deg) \
        -> Optional[Callable]:
    """The fixture's signed distance in the part frame at a table angle: unchanged for a fixture on the table; for one
    fixed in the cell, evaluated at the point turned by +angle about the table axis (where it sits at angle 0)."""
    if fixture_sdf is None or frame == "table" or axis is None or not angle_deg:
        return fixture_sdf
    R = rot_axis(axis.direction, math.radians(float(angle_deg)))
    c = np.asarray(axis.point, float)

    def f(P):
        P = np.atleast_2d(np.asarray(P, float))
        return fixture_sdf((P - c) @ R.T + c)
    return f


@dataclass
class Params:
    group: GroupRules
    order: OrderRules
    reach: ReachRules
    leads: LeadRules
    sweep: SweepRules
    chord: ChordRules


@dataclass
class GroupPlan:
    group: int
    faces: List[int]
    closed: bool
    kind: str
    table_deg: Optional[float]
    comfort_pose: Optional[str]
    leads: Dict[str, object]
    reach: Optional[GroupReach]
    rulings: List[Dict[str, object]]
    sweep: Optional[Dict[str, object]]
    rough_cut: Optional[Dict[str, object]]
    table_eval: List[Dict[str, object]] = field(default_factory=list)
    refusals: List[Refusal] = field(default_factory=list)
    poses_part: List[Optional[np.ndarray]] = field(default_factory=list, repr=False)
    sweep_hulls: Dict[str, object] = field(default_factory=dict, repr=False)
    chord: Optional[Dict[str, object]] = None
    wire_fixture: Optional[Dict[str, object]] = None

    def verdict(self) -> str:
        """The plan's own verdict on this cut, in words (what the figures show)."""
        if not self.refusals:
            return "frame clear (hull proof), no refusal" if self.sweep is not None else \
                "no refusal; the frame was not checked (no frame bodies, allowed by the cell)"
        return "REFUSED: " + "; ".join("{} ({})".format(r.code, r.reason[:90]) for r in self.refusals)


@dataclass
class Plan:
    groups: GroupResult
    order: OrderResult
    plans: Dict[int, GroupPlan]
    refusals: List[Refusal]
    table_check: Optional[Refusal]
    cell: str = ""
    flags: Dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        gp = {}
        for gid, p in self.plans.items():
            gp[str(gid)] = {"group": p.group, "faces": p.faces, "closed": p.closed, "kind": p.kind,
                            "table_deg": p.table_deg, "comfort_pose": p.comfort_pose, "leads": p.leads,
                            "reach": p.reach.to_dict() if p.reach is not None else None,
                            "rulings": p.rulings, "sweep": p.sweep, "rough_cut": p.rough_cut,
                            "table_eval": p.table_eval, "chord": p.chord, "verdict": p.verdict(),
                            "refusals": [r.to_dict() for r in p.refusals]}
        return jsonable({"cell": self.cell, "grouping": self.groups.to_dict(), "order": self.order.to_dict(),
                         "groups": gp, "refusals": [r.to_dict() for r in self.refusals],
                         "table_check": self.table_check.to_dict() if self.table_check else None,
                         "flags": self.flags, "reach_totals": self.reach_totals()})

    def reach_totals(self) -> Dict[str, int]:
        tot = {"rulings": 0, "with_slide": 0, "without_slide": 0, "chosen": 0, "chosen_without_slide": 0}
        for p in self.plans.values():
            if p.reach is None:
                continue
            c = p.reach.counts()
            for k in ("rulings", "with_slide", "without_slide", "chosen"):
                tot[k] += c[k]
            if p.reach.without is not None:
                tot["chosen_without_slide"] += p.reach.without.counts()["chosen"]
        return tot

    def summary(self) -> str:
        L = []
        g = self.groups
        nfaces = sum(len(x.faces) for x in g.groups)
        L.append("wire pipeline{}: {} wire faces in {} sweeps ({} faces not cut by the wire)".format(
            " (" + self.cell + ")" if self.cell else "", nfaces, len(g.groups), len(g.not_wire)))
        for x in g.groups:
            L.append("  G{}: faces {}{}, {} rulings".format(x.id, x.faces, " closed" if x.closed else "",
                                                          len(x.rulings)))
        for f, why in sorted(g.alone.items()):
            L.append("  face {} alone: {}".format(f, why[:160]))
        o = self.order
        if o.refusal is not None:
            L.append("cut order REFUSED: {} ({})".format(o.refusal.reason, o.refusal.code))
        else:
            L.append("cut order: {}; kinds {}; part released by {}".format(
                " -> ".join("G{}".format(i) for i in o.order),
                ", ".join("G{} {}".format(k, v) for k, v in sorted(o.kinds.items())),
                "G{}".format(o.release) if o.release is not None else "no cut (the part stays held)"))
        for gid in o.order:
            p = self.plans.get(gid)
            if p is None:
                continue
            s = "  G{} {}: table {}".format(gid, p.kind, "-" if p.table_deg is None else "{:g} deg ({})".format(
                p.table_deg, p.comfort_pose))
            if p.reach is not None:
                c = p.reach.counts()
                c0 = p.reach.without.counts() if p.reach.without is not None else {"chosen": "-"}
                s += "; reach {}/{} with slide ({} continuous), {}/{} without ({} continuous), {} breaks".format(
                    c["with_slide"], c["rulings"], c["chosen"], c["without_slide"], c["rulings"], c0["chosen"],
                    c["breaks"])
            if p.sweep is not None:
                s += "; frame {}".format("clear" if p.sweep.get("clear") else "HITS")
            if p.rough_cut is not None and p.rough_cut.get("needed"):
                s += "; ROUGH CUT NEEDED"
            if p.rough_cut is not None and p.rough_cut.get("hits_part"):
                s += "; FRAME REACHES THE PART"
            L.append(s)
            for r in p.refusals:
                L.append("    refused: {} ({})".format(r.reason, r.code))
        t = self.reach_totals()
        L.append("reach total: {} rulings; reachable {} with slide, {} without; continuous choice {} with slide, {} "
                 "without".format(t["rulings"], t["with_slide"], t["without_slide"], t["chosen"],
                                  t["chosen_without_slide"]))
        L.append("table constant in every cut: {}".format("yes" if self.table_check is None else
                                                          "NO: " + self.table_check.reason))
        return "\n".join(L)


def _part_surface_points(report, step: float) -> np.ndarray:
    faces, _ = load_report(report)
    pts = []
    for f in faces:
        for r in f.rulings:
            L = float(np.linalg.norm(r[1] - r[0]))
            k = max(2, int(math.ceil(L / step)) + 1)
            t = np.linspace(0, 1, k)[:, None]
            pts.append(r[0] + t * (r[1] - r[0]))
    return np.vstack(pts) if pts else np.zeros((0, 3))


def run(report, adjacency: Optional[Adjacency], stock_box: Dict[str, float], support, cell: CellData,
        params: Params, part_mesh=None, density=None, friction=None) -> Plan:
    """See the module text. part_mesh: (V, F) of the part in the part frame (model units) for the lead, rough-cut and
    chord-sag checks; without it those are not proven (flags) and the rough-cut test cannot tell part from waste."""
    gr = group_faces(report, adjacency, params.group)
    refusals: List[Refusal] = []
    flags = {"fixture_not_checked": cell.fixture_sdf is None, "sag_not_checked": part_mesh is None}
    if cell.fixture_sdf is None and not cell.allow_no_fixture:
        refusals.append(Refusal("fixture_not_checked", "no table or pedestal given (CellData.fixture_sdf): the frame "
                                "and the leads are not checked against them; set allow_no_fixture to accept"))
    if part_mesh is None:
        refusals.append(Refusal("sag_not_checked", "no part mesh: the wire between ruling samples and the leads "
                                "cannot be checked against the part"))
    groups = gr.groups
    order = plan_order(groups, stock_box, support, params.order, density=density, friction=friction, keep_stock=True)
    if order.refusal is not None:
        refusals.append(order.refusal)
    lo = np.array([stock_box["xmin"], stock_box["ymin"], stock_box["zmin"]], float)
    hi = np.array([stock_box["xmax"], stock_box["ymax"], stock_box["zmax"]], float)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    part_pts = _part_surface_points(report, params.leads.step)
    part_sdf = None
    if part_mesh is not None:
        part_sdf = mesh_sdf(part_mesh[0], part_mesh[1])
    vol = None
    if cell.table_axis is not None:
        vol = rotational_volume(corners, cell.table_axis.point, cell.table_axis.direction, cell.table_top)
    bodies = {k: np.asarray(v, float) / cell.units for k, v in cell.bodies.items()}
    dense = np.vstack([surface_points(P, params.sweep.grid_step) for P in bodies.values()]) if bodies else None
    wr = cell.bow.wire_radius / cell.units
    # the freed-piece model cuts wider than the wire; the stone bound gives that back (see _common.grid_sdf)
    excess = max(0.0, float(order.kerf_r) - wr) if order.kerf_r is not None else 0.0
    if not bodies:
        flags["frame_not_checked"] = True
        if not cell.allow_no_frame:
            refusals.append(Refusal("frame_not_checked", "the cell gives no frame bodies (CellData.bodies): the bow "
                                    "frame is not checked against stone, part or fixture; set allow_no_frame to "
                                    "accept"))
    bow_mm = ((cell.bow.span[0] + cell.bow.end_margins[0]) / cell.units,
              (cell.bow.span[1] - cell.bow.end_margins[1]) / cell.units, cell.bow.depth / cell.units)
    plans: Dict[int, GroupPlan] = {}
    by = {g.id: g for g in groups}
    seq = order.order if order.refusal is None else [g.id for g in groups]
    for gid in seq:
        g = by[gid]
        gp = GroupPlan(gid, g.faces, g.closed, order.kinds.get(gid, ""), None, None, {}, None, [], None, None)
        plans[gid] = gp
        R, N = g.R, g.N
        fix0 = fixture_at(cell.fixture_sdf, cell.fixture_frame, cell.table_axis, 0.0) \
            if cell.fixture_frame == "table" else None              # a world fixture waits for the table angle
        ld = leads(R, N, corners, part_pts, wr, params.leads, g.closed, part_sdf, fix0)
        gp.leads = ld.to_dict()
        if ld.refusal is not None:
            gp.refusals.append(ld.refusal)
        RR, NN, kinds = list(R), list(N), ["cut"] * len(R)
        if ld.refusal is None:
            RR = [ld.lead_in.ruling] + RR + [ld.lead_out.ruling]
            NN = [ld.lead_in.normal] + NN + [ld.lead_out.normal]
            kinds = ["lead_in"] + kinds + ["lead_out"]
        RR, NN = np.array(RR), np.array(NN)
        box = (lo, hi)
        ext = [cut_extent(r[0], r[1], box) for r in RR]
        if kinds[0] == "lead_in":      # the wire of a lead passes through the stone of the ruling it leads to
            for a, b in ((0, 1), (len(ext) - 1, len(ext) - 2)):
                ext[a] = (min(ext[a][0], ext[b][0]), max(ext[a][1], ext[b][1]))

        st0 = order.stock_before.get(gid)
        stone_now = grid_sdf(st0, kerf_excess=excess) if st0 is not None else box_sdf(lo, hi)

        def reach_at(W, RR=RR, NN=NN, ext=ext):
            flt = None
            ang = _angle_of(W, cell)
            fix = fixture_at(cell.fixture_sdf, cell.fixture_frame, cell.table_axis, ang)
            if dense is not None:
                Wi = np.linalg.inv(W)
                c = params.sweep.clearance

                def flt(T):
                    Tp = Wi @ T
                    Tp[:3, 3] /= cell.units
                    P = apply(Tp, dense)
                    near = np.all((P >= lo - c) & (P <= hi + c), axis=1)     # only points near the stock box
                    if near.any() and float(np.min(stone_now(P[near]))) <= c:
                        return False
                    return fix is None or float(np.min(fix(P))) > c
            return group_reach(RR, NN, cell.ik, cell.in_collision, W, cell.units, cell.bow, params.reach,
                               stock_box=box, extents=ext, pose_filter=flt)
        W = np.asarray(cell.work, float)
        if cell.table_axis is not None and cell.comfort_poses:
            ch = choose_table_angle(g, cell.comfort_poses, cell.table_axis, cell.work, cell.units,
                                    cell.table_candidates_deg, cell.table_window_deg, reach_at, cell.wrist)
            gp.table_eval = ch.evaluated
            if ch.refusal is not None:
                gp.refusals.append(ch.refusal)
            if ch.angle_deg is not None:
                gp.table_deg, gp.comfort_pose = ch.angle_deg, ch.pose
                W = table_work(cell.work, cell.table_axis, cell.units, ch.angle_deg)
                res = ch.reach
            else:
                res = reach_at(W)
        else:
            res = reach_at(W)
        gp.reach = res
        fix = fixture_at(cell.fixture_sdf, cell.fixture_frame, cell.table_axis, gp.table_deg)
        if ld.refusal is None and cell.fixture_frame == "world" and fix is not None:
            lf = leads(R, N, corners, part_pts, wr, params.leads, g.closed, part_sdf, fix)
            gp.leads = lf.to_dict()
            if lf.refusal is not None:
                gp.refusals.append(lf.refusal)
        if not bodies and not cell.allow_no_frame:
            gp.refusals.append(Refusal("frame_not_checked", "no frame bodies: the bow frame is not checked"))
        Wi = np.linalg.inv(W)
        for k, (r, kd) in enumerate(zip(res.rulings, kinds)):
            row = {"index": k, "kind": kd, "p0": RR[k][0].tolist(), "p1": RR[k][1].tolist(),
                   "normal": NN[k].tolist(), "slide_interval": r.slide_interval, "reachable_with_slide": r.with_slide,
                   "reachable_without_slide": r.without_slide, "roll_deg": None, "slide": None, "q": None,
                   "table_deg": gp.table_deg, "reason": r.reason}
            if r.choice is not None:
                row.update(roll_deg=r.choice["roll_deg"], slide=r.choice["slide"],
                           q=np.asarray(r.choice["q"]).tolist())
                T = Wi @ r.choice["pose"]
                T[:3, 3] /= cell.units
                gp.poses_part.append(T)
            else:
                gp.poses_part.append(None)
            gp.rulings.append(row)
        if res.counts()["chosen"] < len(res.rulings):
            gp.refusals.append(Refusal("unreachable", "{} of {} rulings (leads included) have no continuous roll and "
                                       "slide choice".format(len(res.rulings) - res.counts()["chosen"],
                                                             len(res.rulings)),
                                       {"missing": res.missing, "breaks": res.breaks}))
        jumps = [b for b in res.breaks if b - 1 not in res.missing]
        if jumps:
            gp.refusals.append(Refusal("joint_jump", "the roll and slide choice breaks inside the cut before ruling{} "
                                       "{} (a joint, roll or slide step above its limit): the cut must be split "
                                       "with the wire withdrawn, or cut at another table angle".format(
                                           "s" if len(jumps) > 1 else "", ", ".join(str(b) for b in jumps)),
                                       {"breaks": jumps}))
        # the wire itself: against the table and pedestal, and between rulings against the part
        if any(p is not None for p in gp.poses_part):
            if fix is not None:                 # leads included
                wb = wire_band(gp.poses_part, bow_mm, fix, wr + params.chord.step * math.sqrt(2) / 2,
                               params.chord.step, res.breaks)
                gp.wire_fixture = wb
                if not wb["ok"]:
                    gp.refusals.append(Refusal("wire_hits_fixture", "the wire between the pulleys comes within {:.3g} "
                                               "of the table or pedestal (near given pose {:.1f})".format(
                                                   wb["least_distance"], wb["at_pose"]), wb))
            if part_sdf is not None:
                cs = chord_sag(gp.poses_part, bow_mm, part_sdf, wr, params.chord.sag_tol, params.chord.step,
                               res.breaks)
                gp.chord = cs
                if not cs["ok"]:
                    gp.refusals.append(Refusal("wire_sags_into_part", "between rulings the wire comes {:.3g} closer to "
                                               "the part than wire radius - sag_tol (near given pose {:.1f}); more "
                                               "rulings are needed there".format(cs["depth"], cs["at_pose"]), cs))
        # 5. swept frame volume against the stone present before this cut; runs split at missing rulings and breaks
        if any(p is not None for p in gp.poses_part) and bodies:
            sw = sample_sweep(gp.poses_part, bodies, params.sweep.max_step, res.breaks)
            stone = stone_now
            v = sweep_check(sw, vol, stone, fix, params.sweep)
            gp.sweep = v.to_dict()
            gp.sweep_hulls = v.hulls
            if v.clear:
                gp.rough_cut = {"needed": False, "hits_part": False, "region_lo": None, "region_hi": None,
                                "points": 0, "reason": "the frame stays clear of the stone present"}
            elif v.missing and all(not b.segments_hit for b in v.bodies):
                gp.rough_cut = {"needed": False, "hits_part": False, "region_lo": None, "region_hi": None,
                                "points": 0, "reason": "not established: rulings without a pose"}
            else:
                rc = rough_cut_needed(sw, stone, part_sdf, params.sweep)
                gp.rough_cut = rc.to_dict()
                if rc.hits_part:
                    gp.refusals.append(Refusal("frame_hits_part", rc.reason))
                elif rc.needed:
                    gp.refusals.append(Refusal("frame_hits_stone", rc.reason))
                elif fix is not None and not sweep_check(sw, None, None, fix, params.sweep).clear:
                    gp.refusals.append(Refusal("frame_hits_fixture", "the frame meets the table or the pedestal"))
                else:
                    gp.refusals.append(Refusal(
                        "frame_near_stone", "the frame passes within the clearance plus the proof margin of the "
                        "stone; the finest grid ({:g}) cannot prove it clear: give a smaller min_grid_step".format(
                            params.sweep.min_grid_step)))
        refusals += [Refusal(r.code, "G{}: {}".format(gid, r.reason), r.detail) for r in gp.refusals]
    plan = Plan(gr, order, plans, refusals, None, cell.name, flags)
    plan.table_check = plan_table_check(plan)
    if plan.table_check is not None:
        plan.refusals.append(plan.table_check)
    return plan


def _angle_of(W, cell: CellData) -> Optional[float]:
    """The table angle (degrees) that turned cell.work into W, about the table axis (None without a table)."""
    if cell.table_axis is None:
        return None
    M = np.linalg.inv(np.asarray(cell.work, float)) @ np.asarray(W, float)
    a = unit(cell.table_axis.direction)
    e = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    e = e - (e @ a) * a
    e /= np.linalg.norm(e)
    f = M[:3, :3] @ e
    return math.degrees(math.atan2(float(np.cross(e, f) @ a), float(e @ f)))


def plan_table_check(plan: Plan, tol_deg: float = 1e-9) -> Optional[Refusal]:
    """lithocam.wireplan.table.check_table_constant on the plan's own per-ruling table angles, in cut order (one
    sample between two cuts, where the table may turn). tol_deg: numeric noise only; the plan states its angles."""
    samples = []
    for gid in plan.order.order:
        p = plan.plans.get(gid)
        if p is None:
            continue
        samples.append((None, p.table_deg if p.table_deg is not None else 0.0))
        samples += [(gid, r.get("table_deg") if r.get("table_deg") is not None else 0.0) for r in p.rulings]
    return check_table_constant(samples, tol_deg)
