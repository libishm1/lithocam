# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Why a cut sample of a statue step is left out: one first cause per sample (2026-11-28, planner round 10).

Until then a step reported one number beside its left-out cuts: the cut samples with a joint solution inside the
robot's limits and none inside the wrist turn limit (studio.posture, "wrist_out_of_reach_samples"). It did not ask
whether the stone guard stops those cuts too, so most of a step's left-out cuts read as cable (PLAN.md of planner10:
16,598 of 21,532 such cuts of round 8 were stone-blocked).

The ledger gives every left-out cut sample (statue_ops.split_unfollowed, "reach_dropped_points") exactly one cause
from a fixed list. The causes are asked in a fixed order, and the first that holds is the sample's cause:

  rough_record        the step is refused by the roughing record (its roughing left cuts out or was not planned
                      here): nothing of the step is posted, whatever else holds.
  stone_engagement    the cutting part meets stone more than the tool's engagement limit above the part (the stone
                      guard's engagement rule, studio.stock_guard; O69), or no limit is set for the tool. The tip
                      and axis decide: no spin, posture or table angle changes it.
  table_allowance     the sample's table angle is outside the table's allowance.
  tool_body_stone_*   a rigid tool body (shank, holder, spindle: the body with the least margin) is within its
                      clearance of the stone present. The gap depends on the tool pose in the part frame alone: no
                      spin, posture, IK branch or table angle changes it.
  joint_limit         no joint solution inside the robot's own limits (reach included), over the step's spin
                      candidates at the sample's table angle, in the arm configurations the step uses.
  axis5_cap           solutions exist there, none inside the wrist turn limit, and every one of them is refused by
                      the axis 5 term (the bend toward the pack beyond the cap, or outside an axis 5 window).
  wrist_twist         as before, and at least one solution passes the axis 5 term: the turn of axis 4, axis 6 or
                      their sum is over the allowance at its bend.
  arm_stone           solutions inside the limit exist; at every one a robot link is within its clearance of the
                      stone present.
  cell_contact        some of them clear the stone; every one of those is in contact in the cell (the table, the
                      part, a fixture, the robot itself).
  link                a node with no contact exists at the sample; the cut was not reached along the path (a joint
                      step over the limit from the cut before, no entry solved, the ladder's path).
  trimmed_near_miss   not asked in the order above: set by studio.program where a roughing step's end posture keeps
                      under the link clearance at every spin, posture and tilt (statue_ops.trim_step_ends, owner
                      2026-12-02): the fewest end samples are dropped so the new end clears; the cut samples
                      dropped carry this cause, for stage 2 and the rest machining.
  beyond_tool_reach, joint_jump, rest_descent_in_stone   not asked in the order either: written as "left" rows of the
                      roughing record by studio.statue_ops (rough_cut_report; the rest generator for the last: a
                      statue_rest_rough run whose rapid from the safe plane down the tool axis to its first sample
                      meets the stone before the setup with the cutting part, at every height under the plane).

The ledger sums to the step's left-out cut samples. It reads the same backends the planner used (the stone guard,
the wrist-limited view, the cell); it adds no check and changes no plan."""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

CAUSES = ("rough_record", "table_allowance", "tool_body_stone_shank", "tool_body_stone_holder",
          "tool_body_stone_spindle", "joint_limit", "axis5_cap", "wrist_twist", "arm_stone", "cell_contact", "link",
          "stone_engagement", "trimmed_near_miss", "beyond_tool_reach", "joint_jump",
          "rest_descent_in_stone")
TEXT = {"rough_record": "roughing record", "table_allowance": "table allowance",
        "tool_body_stone_shank": "tool body against stone (shank)",
        "tool_body_stone_holder": "tool body against stone (holder)",
        "tool_body_stone_spindle": "tool body against stone (spindle)", "joint_limit": "joint limit",
        "axis5_cap": "axis 5 cap", "wrist_twist": "wrist twist allowance", "arm_stone": "arm against stone",
        "cell_contact": "cell or table contact", "link": "link refused or not followed",
        "stone_engagement": "cutter meets stone over the engagement limit",
        "trimmed_near_miss": "trimmed at a step end (near miss)",
        "beyond_tool_reach": "beyond the tool's reach (not planned, stone kept)",
        "joint_jump": "joint step over the cut limit from the sample before (not posted)",
        "rest_descent_in_stone": "rest run: the rapid down the tool axis meets stone (run dropped)"}
CABLE = ("axis5_cap", "wrist_twist", "table_allowance")       # the causes that are the cable allowance's


def stone_guard(backend):
    """The stone guard (studio.stock_guard.StockGuard) among a backend and the backends it wraps, or None."""
    from . import stock_guard as SG
    b, seen = backend, 0
    while b is not None and seen < 8:
        if isinstance(b, SG.StockGuard):
            return b
        b = b.__dict__.get("inner") if hasattr(b, "__dict__") else None
        seen += 1
    return None


def stone_stops(backend, robot, rungs, e_deg) -> Optional[np.ndarray]:
    """Per rung: a rigid tool body is within its clearance of the stone present (the pose alone decides); None
    without a stone guard. `rungs`: per sample the tool0 poses of its spin candidates (posture._Solver.rungs)."""
    sg = stone_guard(backend)
    if sg is None:
        return None
    if not len(rungs):
        return np.zeros(0, bool)
    T = np.array([np.asarray(r[0], float) for r in rungs]) @ np.asarray(robot.tcp_offset, float)
    tips, axes = sg._part_poses_many(T, np.radians(np.asarray(e_deg, float)))
    return ~(sg.gaps_at(tips, axes)[0] >= 0)


def first_causes(robot, backend, work, F, yaw0: float, spins, moves, e_deg, idx, branches=None,
                 table_window=None, max_step_deg: float = 10.0) -> Optional[np.ndarray]:
    """The cause (an index into CAUSES) of each cut sample `idx` of `moves` (part frame, table angle e_deg each),
    planned on `backend` (the step's own: the stone guard over the wrist-limited view over the cell). `branches`:
    the closed-form branch codes the step uses (None = all). `table_window`: (low, high) deg or None. Returns None
    when the backend has no closed-form IK (then the causes are not known)."""
    from . import posture as PO, stock_guard as SG
    from .planner import collides_many
    idx = [int(k) for k in idx]
    n = len(idx)
    out = np.full(n, CAUSES.index("link"), int)
    if not n:
        return out
    sg = stone_guard(backend)
    lim = sg.inner if sg is not None else backend            # the wrist-limited view (or the cell backend itself)
    orig = getattr(lim, "_wb_orig", None) or lim              # the same backend inside the robot's own limits
    if getattr(lim, "ik_branch_mask", None) is None or getattr(lim, "ik_layer_fn", None) is None:
        return None
    sol = PO._Solver(robot, lim, work, F, yaw0, spins, max_step_deg)
    sub = [PO._with_e1(moves[k], e_deg[k]) for k in idx]
    e = np.array([float(e_deg[k]) for k in idx])
    R = sol.rungs(sub, e)
    open_ = np.ones(n, bool)                                   # no cause found yet

    def put(mask, name):
        m = open_ & mask
        out[m] = CAUSES.index(name)
        open_[m] = False

    if sg is not None:
        # the engagement rule (studio.stock_guard): the move's tip and axis, part frame
        T_ = np.array([np.asarray(moves[k][1], float) for k in idx])
        A_ = np.array([np.asarray(moves[k][2] if len(moves[k]) > 2 else [0.0, 0.0, 1.0], float) for k in idx])
        put(sg.engaged(T_, A_), "stone_engagement")
    if table_window is not None:
        put(~((e >= float(table_window[0]) - 1e-9) & (e <= float(table_window[1]) + 1e-9)), "table_allowance")
    if sg is not None and len(sg._t):
        T = np.array([np.asarray(r[0], float) for r in R]) @ np.asarray(robot.tcp_offset, float)
        tips, axes = sg._part_poses_many(T, np.radians(e))
        marg, body = sg.body_margins(tips, axes)
        hit = ~(marg >= 0)                                     # a NaN margin is a hit
        for cls in ("shank", "holder", "spindle"):
            put(hit & np.array([sg.stack[b][1] == cls for b in body]), "tool_body_stone_" + cls)
        put(hit, "tool_body_stone_spindle")                    # a body of another class: named with the spindle stack
    cols = np.arange(8) if branches is None else np.array(sorted({int(b) for b in branches}), int)
    Mf = orig.ik_branch_mask(R)
    M = lim.ik_branch_mask(R)
    if Mf is None or M is None:
        return None
    put(~Mf[:, cols].any(axis=1), "joint_limit")
    cab = np.nonzero(open_ & ~M[:, cols].any(axis=1))[0]
    if len(cab):
        wl = getattr(robot, "wrist_cfg", None) or {}
        ws = PO.wrist_sum(wl)
        rule = getattr(ws, "rule", None)
        ik0 = getattr(getattr(orig, "cell", None), "analytic", None)
        if ik0 is None:
            return None
        ns = len(spins)
        Q, ok = ik0.solve(np.ascontiguousarray(np.concatenate([R[k] for k in cab]), dtype=float))
        W, ins = ik0.wrap_near(Q, np.zeros(6))
        valid = (ok & ins)[:, cols]                            # (samples x spins, branches)
        W = W[:, cols, :]
        capped = np.zeros(valid.shape, bool)
        if wl.get("axis5_deg") is not None:
            lo5, hi5 = (math.radians(float(v)) for v in wl["axis5_deg"])
            capped |= ~((W[..., 4] >= lo5 - 1e-9) & (W[..., 4] <= hi5 + 1e-9))
        if rule is not None:
            capped |= np.isnan(rule.allowance_deg(W[..., 4]))
        passes_cap = (valid & ~capped).reshape(len(cab), ns * len(cols)).any(axis=1)
        m = np.zeros(n, bool)
        m[cab[~passes_cap]] = True
        put(m, "axis5_cap")
        m = np.zeros(n, bool)
        m[cab[passes_cap]] = True
        put(m, "wrist_twist")
    rest = np.nonzero(open_)[0]
    if len(rest):
        layer = lim.ik_layer_fn([R[k] for k in rest], branches=None if branches is None else list(cols))
        Qs, Es, own = [], [], []
        if layer is not None:
            for j, k in enumerate(rest):
                Qn, _ = layer(j, None)
                if len(Qn):
                    Qs.append(np.asarray(Qn, float))
                    Es.append(np.full(len(Qn), math.radians(e[k])))
                    own.append(np.full(len(Qn), j))
        if Qs:
            Qn, En, own = np.concatenate(Qs), np.concatenate(Es), np.concatenate(own)
            arm_ok = np.ones(len(Qn), bool)
            if sg is not None and sg.arm is not None:
                for a in range(0, len(Qn), 4096):
                    arm_ok[a:a + 4096] = sg.arm_gaps(Qn[a:a + 4096], En[a:a + 4096])[0] >= 0
            has_arm = np.zeros(len(rest), bool)
            has_arm[own[arm_ok]] = True
            free = np.zeros(len(rest), bool)
            if arm_ok.any():
                hit = np.asarray(collides_many(lim, Qn[arm_ok], En[arm_ok]), bool)
                free[own[arm_ok][~hit]] = True
            m = np.zeros(n, bool)
            m[rest[~has_arm]] = True
            put(m, "arm_stone")
            m = np.zeros(n, bool)
            m[rest[has_arm & ~free]] = True
            put(m, "cell_contact")
    return out                                                 # what is still open keeps "link"


def ledger(codes, refused_by_rough: bool = False) -> Dict[str, object]:
    """{"total": n, "causes": {cause: count}} of the samples' cause indexes (first_causes); with the step refused by
    the roughing record every sample's cause is that."""
    codes = np.asarray(codes, int).reshape(-1)
    if refused_by_rough:
        codes = np.full(len(codes), CAUSES.index("rough_record"), int)
    cnt = np.bincount(codes, minlength=len(CAUSES)) if len(codes) else np.zeros(len(CAUSES), int)
    return {"total": int(len(codes)), "causes": {c: int(cnt[k]) for k, c in enumerate(CAUSES) if cnt[k]}}


def as_rough_record(led: Optional[dict]) -> Optional[dict]:
    """The ledger of a step the roughing record refuses: every left-out sample has that as its first cause."""
    if led is None:
        return None
    n = int(led.get("total", 0))
    return {"total": n, "causes": {"rough_record": n} if n else {}}


def add(total: Optional[dict], one: Optional[dict]) -> Optional[dict]:
    """The sum of two ledgers (None = no ledger yet). A step whose causes are not known adds its samples to
    "not_classified", so the total still counts them."""
    if one is None:
        return total
    out = {"total": 0, "causes": {}} if total is None else {"total": int(total["total"]),
                                                            "causes": dict(total["causes"])}
    out["total"] += int(one.get("total", 0))
    for c, v in (one.get("causes") or {}).items():
        out["causes"][c] = out["causes"].get(c, 0) + int(v)
    if one.get("not_classified"):
        out["not_classified"] = int(out.get("not_classified", 0)) + int(one["not_classified"])
    elif total is not None and total.get("not_classified"):
        out["not_classified"] = int(total["not_classified"])
    return out


def unreachable_ledger(rows_by_setup: Dict[str, list], unreachable: int) -> Dict[str, object]:
    """The cause ledger of a roughing program's unreachable samples (2026-12-02): the cut samples the O71 check
    (statue_ops.rough_end_check) marks not reached, per setup, with one cause each (tool_body_stone_<class> or
    arm_stone). `rows_by_setup` {setup index as text: [[x, y, z, cause, body, gap mm, clearance mm], ...]}
    (ClPlan.unreachable_at). Samples not ok for any other reason (IK, the cell, a joint step) carry no cause here and
    are counted as "not_classified" (unreachable less the rows). Returns {"total", "causes", "not_classified",
    "setups": {setup: {"causes", "gap_mm": {cause: [min, median, max]}, "clearance_mm": {cause: value},
    "bodies": {cause: {body: n}}, "rows"}}}."""
    out: Dict[str, object] = {"total": 0, "causes": {}, "not_classified": 0, "setups": {}}
    for su, rows in sorted(rows_by_setup.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0):
        if not rows:
            continue
        cs: Dict[str, int] = {}
        gaps: Dict[str, list] = {}
        need: Dict[str, float] = {}
        bodies: Dict[str, Dict[str, int]] = {}
        for r in rows:
            c = str(r[3])
            cs[c] = cs.get(c, 0) + 1
            if len(r) > 5 and r[5] is not None:
                gaps.setdefault(c, []).append(float(r[5]))
            if len(r) > 6 and r[6] is not None:
                need[c] = float(r[6])
            if len(r) > 4:
                b = bodies.setdefault(c, {})
                b[str(r[4])] = b.get(str(r[4]), 0) + 1
        out["setups"][str(su)] = {
            "causes": cs, "clearance_mm": need, "bodies": bodies,
            "gap_mm": {c: [round(float(np.min(g)), 3), round(float(np.median(g)), 3), round(float(np.max(g)), 3)]
                       for c, g in gaps.items() if g},
            "rows": [list(r) for r in rows]}
        out["total"] += len(rows)
        for c, v in cs.items():
            out["causes"][c] = out["causes"].get(c, 0) + v
    out["not_classified"] = max(int(unreachable) - int(out["total"]), 0)
    return out


def cable_count(led: Optional[dict]) -> int:
    """The left-out cut samples whose first cause is the cable allowance (axis 5 cap, twist, table)."""
    return int(sum(int((led or {}).get("causes", {}).get(c, 0)) for c in CABLE))


def lines(led: Optional[dict]) -> list:
    """Report lines of a ledger: the total, then one line per cause with samples."""
    if not led:
        return []
    out = ["left-out cut samples: {} (one first cause each)".format(led["total"])]
    for c in CAUSES:
        v = led["causes"].get(c)
        if v:
            out.append("  {}: {}".format(TEXT[c], v))
    if led.get("not_classified"):
        out.append("  cause not known (no closed-form IK in the backend): {}".format(led["not_classified"]))
    return out
