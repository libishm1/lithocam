# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Link-move limits per cell and the controlled unwind (owner 2026-12-05; plans/PLAN_TOOL_UPRIGHT_LINKS_2026-12-05.md,
sections B and C). No Qt.

Why: a long joint move lashes the robot and can snap the dress-pack cables; a free wrist unwind swings a turning tool.

Station.link_limits (job data, no default; empty = a machine post is refused, SIMULATION ONLY for simulation):
  {"joint_speed_pct": percent of each axis's top speed, or "joint_speed_deg_s": deg/s (one value or one per axis;
   needs the robot's axis speeds from its URDF), "max_travel_deg": one value or one per axis, "note": text}
  - every non-cutting joint move posts at the link speed (its "vj", the posted fraction of the axis top speeds);
  - a non-cutting move that turns an axis further than max_travel_deg is split into equal pieces on the same path
    (a joint move on its joint line, a linear move on its straight line), each within the limit; a linear move
    whose pieces have no continuous solution is refused.
Station.unwind (job data, no default): {"pose_deg": the cell's taught unwind pose (6 joints; a compact, tucked pose,
  tool down), "spindle_rundown_s": the spindle run-down time, "note"}.
  A joint move that unwinds the wrist (studio.cell_limits.named_move: over UNWIND_DEG) at a setup or program change
  is replaced by the controlled unwind: spindle stop and run-down wait, linear retract along the tool axis to the
  safe height, linear move to the unwind pose, axis 6 then axis 4 turned one at a time (axis 5 first aligns the tool
  with axis 4 when the axis 4 turn would tip the tool above horizontal), then the approach. Every move of it keeps
  the tool-upright rule (studio.upright) and the link limits.
  The arm configuration (studio.arm_config) changes in the same procedure, at the unwind pose and nowhere else: a
  linear move that reaches the unwind pose in another arm configuration is followed by an arm move into the taught
  pose's arm, and a goal in another configuration is reached by an arm move out of it after the wrist turns. An arm
  move holds the tool to the arm: axes 1 to 3 go to their goal, axis 4 takes the change of axes 2 + 3, axes 5 and 6
  stay (arm_move; an arm with axes 2, 3 and 4 parallel and axis 1 vertical, the UR type), so the tool's angle from
  straight down never changes; the tool-upright bound proves it on every move.
Post gate (gate_check): every non-cutting joint move within the travel and at or below the link speed; a wrist
  turn larger than UNWIND_DEG only as single-axis turns at the unwind pose with the spindle stopped and the run-down
  waited, or as an arm move that holds the tool to the arm into or out of the unwind pose's arm with the spindle
  stopped and the run-down waited; a run of free joint moves never unwinds the wrist (splitting a free swing does
  not hide it). Every arm move (a configuration change) is refused with the spindle running or before the run-down,
  outside the axis limits, or where the tool-upright bound does not prove it; a run of arm moves is one arm move (its
  pieces on one joint line) and a spindle record ends it.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from . import upright as _up
from .cell_limits import UNWIND_DEG, named_move

LIMIT_FIELDS = {"speed": "link_joint_speed", "travel": "link_max_travel_deg"}
UNWIND_FIELDS = {"pose": "unwind_pose_deg", "rundown": "spindle_rundown_s"}
SINGLE_TOL = 1e-6          # rad: an axis that moves less than this does not move (a single-axis turn)
POSE_TOL = 1e-4            # rad: the unwind pose is reached when axes 1, 2, 3 and 5 are this close
JOINT_STEP = math.radians(2.0)


def _vec(v, n: int) -> Optional[np.ndarray]:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, dict):
        v = v.get("value", v.get("deg"))
    try:
        a = np.asarray(v, float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if len(a) == 1:
        a = np.full(n, float(a[0]))
    if len(a) != n or not np.all(np.isfinite(a)) or np.any(a <= 0):
        return None
    return a


def limits(station, dof: int = 6) -> dict:
    """{"vj": posted fraction of the axis top speeds or None, "speed_how", "travel": rad per axis or None, "missing":
    [field names], "note"} from Station.link_limits. No default."""
    ll = getattr(station, "link_limits", None) or {}
    out = {"vj": None, "speed_how": "", "travel": None, "missing": [], "note": str(ll.get("note", "") or "")}
    pct = _vec(ll.get("joint_speed_pct"), 1)
    fr = []
    if pct is not None and pct[0] <= 100.0:
        fr.append(float(pct[0]) / 100.0)
        out["speed_how"] = "{:g} % of each axis's top speed".format(float(pct[0]))
    dps = _vec(ll.get("joint_speed_deg_s"), dof)
    if dps is not None:
        from .. import ratecheck
        try:
            lim = ratecheck.robot_limits(station.robot)
            vmax = np.degrees(np.asarray(lim.velocity, float).reshape(-1))
        except (ValueError, OSError, KeyError):
            vmax = None
        if vmax is not None and len(vmax) == dof and np.all(vmax > 0):
            fr.append(float(min(1.0, np.min(dps / vmax))))
            out["speed_how"] = (out["speed_how"] + "; " if out["speed_how"] else "") + \
                "{} deg/s (the slowest axis ratio of {}: {:.1f} %)".format(
                    np.round(dps, 1).tolist(), lim.velocity_source, 100.0 * fr[-1])
    if fr:
        out["vj"] = min(fr)
    else:
        out["missing"].append(LIMIT_FIELDS["speed"])
    tr = _vec(ll.get("max_travel_deg"), dof)
    if tr is not None:
        out["travel"] = np.radians(tr)
    else:
        out["missing"].append(LIMIT_FIELDS["travel"])
    return out


def unwind_settings(station, dof: int = 6) -> dict:
    """{"pose": rad (dof,) or None, "rundown_s": s or None, "missing": [field names]} from Station.unwind."""
    uw = getattr(station, "unwind", None) or {}
    out = {"pose": None, "rundown_s": None, "missing": [], "note": str(uw.get("note", "") or "")}
    p = uw.get("pose_deg")
    try:
        a = np.radians(np.asarray(p, float).reshape(-1)) if p is not None else None
    except (TypeError, ValueError):
        a = None
    if a is not None and len(a) == dof and np.all(np.isfinite(a)):
        out["pose"] = a
    else:
        out["missing"].append(UNWIND_FIELDS["pose"])
    r = uw.get("spindle_rundown_s")
    # a run-down time over 0 s (round 7: 0 s was taken, and the unwind ran with no wait)
    if isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(float(r)) and float(r) > 0:
        out["rundown_s"] = float(r)
    else:
        out["missing"].append(UNWIND_FIELDS["rundown"])
    return out


# EXAMPLE cell data for the examples and skill scripts only (owner 2026-12-05: no default; a station never takes
# these by itself): 25 % axis speed and 90 deg travel per link, an unwind pose with the W-series cutters straight
# down (checked by forward kinematics), a 10 s spindle run-down, a safe plane 100 mm over the stock and a 20 mm
# approach. Not the values of any cell.
EXAMPLE_UNWIND_POSE_DEG = {"ur10e": [0.0, -90.0, 90.0, -90.0, -90.0, 0.0], "kr120": [0.0, -90.0, 90.0, 0.0, 90.0, 0.0],
                           "kr480_r3330_mt": [0.0, -90.0, 90.0, 0.0, 90.0, 0.0],
                           "kr500_r2830_mt": [0.0, -90.0, 90.0, 0.0, 90.0, 0.0],
                           "irb6700": [0.0, 0.0, 0.0, 0.0, 90.0, 0.0],
                           "ur20": [0.0, -90.0, 90.0, -90.0, -90.0, 0.0], "ur30": [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]}


def set_example_link_data(station) -> None:
    """Enter the EXAMPLE values above on a station that has none (labelled EXAMPLE in their notes). For examples and
    skill scripts; a real cell enters its own."""
    note = "EXAMPLE, not set for a cell"
    if getattr(station, "link_limits", None) is None:
        station.link_limits = {"joint_speed_pct": 25.0, "max_travel_deg": 90.0, "note": note}
    if getattr(station, "unwind", None) is None and station.robot in EXAMPLE_UNWIND_POSE_DEG:
        station.unwind = {"pose_deg": list(EXAMPLE_UNWIND_POSE_DEG[station.robot]), "spindle_rundown_s": 10.0,
                          "note": note}
    s = getattr(station, "stock", None)
    if getattr(station, "safe_height_mm", None) is None and isinstance(s, dict) and "zmax" in s:
        station.safe_height_mm = {"mm": float(s["zmax"]) + 100.0, "note": note + " (stock top + 100 mm)"}
    if getattr(station, "approach_mm", None) is None:
        station.approach_mm = {"mm": 20.0, "note": note}
    # the cell setup checklist gates every machine post (owner 2026-12-06): the EXAMPLE statement that the example has
    # no enclosure body (studio.cell_setup; amber and bannered EXAMPLE VALUES, never the statement of a cell)
    from . import cell_setup
    if getattr(station, "enclosure", None) is None and \
            not (getattr(station, "cell_setup", None) or {}).get("no_enclosure"):
        cell_setup.state_no_enclosure(station, cell_setup.EXAMPLE_NO_ENCLOSURE)


CONFIG_SPLIT = ("{}: a program runs in one arm configuration (owner 2026-12-06; no configuration change in a "
                "transit, none at the unwind pose). When the cuts need two configurations, split the job into two "
                "programs, one per configuration, each from and to a home in its own configuration")
EXAMPLE_HOME_CLEAR_MM = 400.0     # EXAMPLE: the flange this far over the stock top, tool straight down (a tool's length
#                                   and a margin above the part); not the value of any cell


def set_example_home(station, robot, code: int, unwind: bool = True, per_config: bool = False) -> Optional[np.ndarray]:
    """Enter an EXAMPLE home (Station.home) on a station that has none, for examples and skill scripts (owner
    2026-12-06: home in the work configuration): the flange EXAMPLE_HOME_CLEAR_MM over the middle of the stock top,
    tool straight down, in the closed-form arm configuration `code` the example cuts in. per_config: into
    Station.homes[code] instead (a split job, studio.config_split; no unwind pose then). Returns the joints (rad), or
    None (a home already entered, no stock, no closed form or no solution in that configuration)."""
    from . import analytic_ik
    if (str(int(code)) in (getattr(station, "homes", None) or {})) if per_config else \
            getattr(station, "home", None) is not None:
        return None
    s = getattr(station, "stock", None)
    ik = analytic_ik.for_robot(robot) if robot.dof == 6 else None
    if ik is None or not (isinstance(s, dict) and all(k in s for k in ("xmin", "xmax", "ymin", "ymax", "zmax"))):
        return None
    W = np.asarray(station.work_frame(), float)
    p = np.array([(s["xmin"] + s["xmax"]) / 2.0, (s["ymin"] + s["ymax"]) / 2.0, s["zmax"] + EXAMPLE_HOME_CLEAR_MM])
    T = np.eye(4)
    T[:3, :3] = W[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = W[:3, :3] @ (p / 1000.0) + W[:3, 3]
    from .program import HOME
    ref = np.asarray(HOME.get(station.robot, np.zeros(6)), float)
    keep = np.asarray(robot.tcp_offset, float).copy()
    try:
        robot.tcp_offset = np.eye(4)                   # the flange pose (the closed form solves tool0)
        S, V = ik.solve(T[None], ref[None])
    finally:
        robot.tcp_offset = keep
    if not V[0, int(code)]:
        return None
    Wq, inside = ik.wrap_near(S[0, int(code)][None], ref[None])
    if not inside[0]:
        return None
    q = np.asarray(Wq[0], float)
    h = {"joints_deg":[round(float(math.degrees(v)), 6) for v in q],
         "note": "EXAMPLE, not set for a cell (flange {:g} mm over the stock top, tool down, arm configuration "
                 "{})".format(EXAMPLE_HOME_CLEAR_MM, int(code))}
    if per_config:
        station.homes = dict(getattr(station, "homes", None) or {}, **{str(int(code)): h})
        return np.radians(h["joints_deg"])
    station.home = h
    if unwind and getattr(station, "unwind", None) is None:
        # the unwind pose in the same configuration (an unwind never changes it): the EXAMPLE home, 10 s run-down
        station.unwind = {"pose_deg": list(station.home["joints_deg"]), "spindle_rundown_s": 10.0,
                          "note": "EXAMPLE, not set for a cell (the EXAMPLE home)"}
    return np.radians(station.home["joints_deg"])


def is_unwind(qa, qb) -> bool:
    return named_move(qa, qb)[0] == "unwind"


# ------------------------------------------------------------------ records: speed and travel (the expansion's pass)
def _cut(r) -> bool:
    return r.kind == "movel" and bool(r.data.get("cut"))


def travel_over(qa, qb, tr) -> Optional[int]:
    """The one travel rule of apply and gate_check: the axis (index) whose turn from qa to qb is over the link travel
    tr (rad per axis), or None. apply splits a move until every piece passes it, or refuses the move."""
    if tr is None:
        return None
    r = np.abs(np.asarray(qb, float) - np.asarray(qa, float)) - np.asarray(tr, float)
    return int(np.argmax(r)) if float(np.max(r)) > 1e-9 else None


def apply(records, robot, lim: dict, rapid_mm_s: float) -> dict:
    """The link limits on the records (in place): every non-cutting joint move at the link speed, every non-cutting
    move over the travel split on its own path. Returns {"records": new list, "checked", "over", "split", "refused":
    [(record index, text)], "named": [{"index", "kind", "turn_deg", "j1_deg", "vj"}]}."""
    from .analytic_ik import solve_path
    from .program import interp_pose
    vj, tr = lim.get("vj"), lim.get("travel")
    out = {"checked": 0, "over": 0, "split": 0, "refused": [], "named": [], "map": []}
    new = []
    prev_q, tcp = None, np.eye(4)
    keep = np.asarray(robot.tcp_offset, float).copy()
    try:
        for k, r in enumerate(records):
            out["map"].append(len(new))
            if r.kind == "tool":
                tcp = np.asarray(r.data.get("tcp", np.eye(4)), float)
            if r.kind not in ("movej", "movel"):
                new.append(r)
                continue
            q = np.asarray(r.data["q"], float)
            if _cut(r):
                new.append(r)
                prev_q = q
                continue
            d = r.data
            if r.kind == "movej" and vj is not None:
                # every non-cutting joint move at the link speed, the first one too (from wherever the robot stands;
                # until 2026-12-05 it kept the controller's default speed)
                d["vj"] = float(vj) if d.get("vj") in (None, 0) else min(float(d["vj"]), float(vj))
            if prev_q is None:
                out["checked"] += 1
                new.append(r)
                prev_q = q
                continue
            out["checked"] += 1
            kind, turn, d1 = named_move(prev_q, q) if robot.dof == 6 else (None, 0.0, 0.0)
            if kind is not None and not d.get("unwind"):
                out["named"].append({"index": k, "kind": kind, "turn_deg": round(turn, 1), "j1_deg": round(d1, 1),
                                     "vj": d.get("vj"), "v": d.get("v")})
            if travel_over(prev_q, q, tr) is None:          # the gate's rule (travel_over): within the travel
                new.append(r)
                prev_q = q
                continue
            n = max(2, int(math.ceil(float(np.max(np.abs(q - prev_q) / tr)) - 1e-9)))
            out["over"] += 1
            # the external axes (E1 table, E2 extruder) turn with the pieces: each piece at its share of the move
            # (until 2026-12-05 E2 jumped to its end value on the first piece)
            e0 = {}
            for ax in ("e1", "e2"):
                if d.get(ax) is not None:
                    pe = next((x.data.get(ax) for x in reversed(new) if x.kind in ("movej", "movel")), None)
                    e0[ax] = float(pe) if pe is not None else float(d[ax])
            pieces = []                                       # (share of the move, record data) per piece
            why_ = ""
            if r.kind == "movej" or d.get("pose") is None:
                for t in np.linspace(0, 1, n + 1)[1:-1]:
                    pieces.append((float(t), dict(d, q=(prev_q + (q - prev_q) * t).tolist())))
            else:
                robot.tcp_offset = tcp
                A, B = np.asarray(robot.tcp(prev_q), float), np.asarray(d["pose"], float)
                m = max(2, int(math.ceil(float(np.max(np.abs(q - prev_q))) / JOINT_STEP)) * 2)
                tt = np.linspace(0, 1, m * n + 1)[1:]
                Q, ok = solve_path(robot, [interp_pose(A, B, t) for t in tt], prev_q)
                Q = np.asarray(Q, float).reshape(-1, robot.dof)
                cont = len(Q) and all(ok) and float(np.max(np.abs(np.diff(np.vstack([prev_q[None], Q]), axis=0)))) \
                    <= math.radians(10.0) and float(np.max(np.abs(Q[-1] - q))) < 1e-4
                if not cont:
                    why_ = "its pieces have no continuous solution"
                else:
                    # the pieces by joint travel along the solved path (until 2026-12-06 at equal shares of the
                    # Cartesian path: a piece could turn an axis over the travel, passed here and refused by the
                    # gate): each piece ends at the last sample whose joints stay within the travel of its start
                    Q[-1] = q
                    a_, start_q, i = -1, prev_q, 0
                    while i < len(Q):
                        if travel_over(start_q, Q[i], tr) is None:
                            i += 1
                            continue
                        if i - 1 <= a_:
                            why_ = "one step of its solved path turns an axis over the travel"
                            break
                        pieces.append((float(tt[i - 1]), dict(d, q=Q[i - 1].tolist(),
                                                              pose=interp_pose(A, B, tt[i - 1]).tolist())))
                        a_, start_q = i - 1, Q[i - 1]         # sample i is checked again from the new start
            # every piece passes the gate's travel rule, or the move is refused (the gate would refuse it)
            chain = [prev_q] + [np.asarray(pc["q"], float) for _, pc in pieces] + [q]
            if not why_ and any(travel_over(a, b, tr) is not None for a, b in zip(chain, chain[1:])):
                why_ = "a piece turns an axis over the travel"
            if why_:
                out["refused"].append((k, "the {} move turns an axis {:.1f} deg (over the {:.1f} deg link travel) and "
                                          "{}".format("linear" if r.kind == "movel" else "joint",
                                                      math.degrees(float(np.max(np.abs(q - prev_q)))),
                                                      math.degrees(float(np.min(tr))), why_)))
                new.append(r)
                prev_q = q
                continue
            for t, pc in pieces:
                pc["split"] = True
                for ax, v0 in e0.items():
                    pc[ax] = v0 + (float(d[ax]) - v0) * t
                new.append(type(r)(r.kind, pc))
            d["split"] = True
            new.append(r)
            out["split"] += 1
            prev_q = q
    finally:
        robot.tcp_offset = keep
    out["records"] = new
    return out


def gate_check(station, records, robot=None) -> Optional[tuple]:
    """The post gate's link-limit and unwind check on the records alone (defence in depth): (refusal text, soft) or
    None. soft: a free unwind while the cell's unwind fields are not entered (a SIMULATION ONLY post may carry it,
    with a header line). Limits not entered are refused by the caller (limits()["missing"]). The tool-direction
    limits of the station hold for every tool-upright check here (upright.limits_of: the rule, a cell cone, a
    mirrored controller cone; until 2026-12-07 the rule alone, so an upward cone's unwind was refused against
    straight down)."""
    with _up.limits_of(station):
        return _gate_check(station, records, robot)


def _gate_check(station, records, robot=None) -> Optional[tuple]:
    if robot is None:
        from .program import load_robot
        robot = load_robot(station.robot)
    dof = robot.dof
    lim = limits(station, dof)
    uw = unwind_settings(station, dof)
    vj, tr = lim["vj"], lim["travel"]
    prev_q = None
    spindle_on, waited = False, float("inf")     # a spindle that never ran needs no run-down
    run_start = None                             # joints at the start of a run of free joint moves
    covered = False                              # the unwind rule: a tool the tool-upright rule covers is mounted
    arm_run = None                               # (record index, joints, unit direction) at the start of a run of
    #                                              arm moves: one arm move, split into pieces on its joint line

    def at_arm(qq) -> bool:
        return uw["pose"] is not None and bool(np.all(np.abs(np.asarray(qq)[[0, 1, 2]] - uw["pose"][[0, 1, 2]])
                                                      <= POSE_TOL))

    arm_marked = [False]                         # a piece of the arm run is marked "arm_move"

    def arm_run_end(k_end, q_end):
        """An arm move run (held_arm_move) away from the unwind pose's arm is refused; into or out of it, it is
        refused too when it changes the configuration or is marked an arm move (round 6: the arm move at the unwind
        pose is dropped, owner 2026-12-06; this gate took a configuration change there while the validator refused
        it)."""
        if arm_run is not None and not (at_arm(arm_run[1]) or at_arm(q_end)):
            return ("not posted: record {}: an arm move (configuration change) away from the cell's unwind pose; the "
                    "arm configuration changes only there, in the controlled unwind".format(arm_run[0]), False)
        if arm_run is not None and q_end is not None:
            from .post_validator import CONFIG_TEXT, config_change as _cc
            if arm_marked[0] or _cc(robot, arm_run[1], q_end):
                return "not posted: record {}: an arm move: {}".format(arm_run[0], CONFIG_TEXT), False
        return None

    def arm_piece(qa, qb) -> bool:
        """qa -> qb holds the tool to the arm (held_arm_move) and moves axis 2 or 3. A turn of axis 1 alone holds the
        tool too, but changes no configuration: it stays a link (the free-run rule)."""
        return dof == 6 and covered and held_arm_move(robot, qa, qb) and \
            bool(np.any(np.abs((np.asarray(qb) - np.asarray(qa))[[1, 2]]) > SINGLE_TOL))
    def run_down() -> bool:
        """The spindle run-down time has passed since the stop (not entered, or a NaN wait: not passed; until
        2026-12-06 the test read `waited < rundown_s`, which a NaN passed)."""
        return uw["rundown_s"] is not None and bool(waited + 1e-9 >= uw["rundown_s"])

    tcp_now = None

    def upright_bad(qa, qb) -> bool:
        """The joint move qa -> qb is not proven to keep the mounted tool at or below horizontal (its TCP)."""
        keep_ = np.asarray(robot.tcp_offset, float).copy()
        try:
            if tcp_now is not None:
                robot.tcp_offset = tcp_now
            return bool(_up.joint_moves(robot, np.asarray(qa)[None], np.asarray(qb)[None])[0][0])
        finally:
            robot.tcp_offset = keep_

    run_acc = np.zeros(3)                        # twist (deg) of axes 4, 6 and 4 + 6 over the free run
    lo_q, hi_q = np.asarray(robot.lower, float), np.asarray(robot.upper, float)
    for k, r in enumerate(records):
        d = r.data
        if r.kind == "tool":
            covered = d.get("upright", True) is not False
            tcp_now = np.asarray(d["tcp"], float) if d.get("tcp") is not None else None
            continue
        if r.kind == "spindle":
            # a spindle record ends a run of arm moves (until 2026-12-06 a run away from the unwind pose stayed open
            # across a spindle start and was closed at the pose by an arm move with the spindle on)
            bad_ = arm_run_end(k, prev_q)
            if bad_ is not None:
                return bad_
            arm_run = None
            spindle_on = bool(d.get("on"))
            if not spindle_on:
                waited = 0.0
            continue
        if r.kind == "dwell":
            try:
                s_ = float(d.get("seconds", 0.0) or 0.0)
            except (TypeError, ValueError):
                s_ = float("nan")
            if not math.isfinite(s_) or s_ < 0:
                return "not posted: record {}: a dwell of {} s (not a finite time)".format(k, d.get("seconds")), False
            waited += s_
            continue
        if r.kind not in ("movej", "movel"):
            continue
        q = np.asarray(d["q"], float)
        if not _cut(r) and (not np.all(np.isfinite(q)) or np.any(q < lo_q - 1e-9) or np.any(q > hi_q + 1e-9)):
            # every non-cutting motion inside the axis limits (until 2026-12-06 only an arm move was held to them: a
            # spindle-on move taking axis 4 from +350 to +380 deg passed)
            j = int(np.argmax(np.where(np.isfinite(q), np.maximum(lo_q - q, q - hi_q), np.inf)))
            return ("not posted: record {} ({}) takes axis {} to {:.1f} deg, outside its limits".format(
                k, r.kind, j + 1, math.degrees(float(q[j]))), False)
        if prev_q is None and not _cut(r) and r.kind == "movej" and vj is not None and \
                (d.get("vj") in (None, 0) or float(d["vj"]) > vj + 1e-9):
            # the first joint move too: it starts wherever the robot stands (until 2026-12-05 it was not checked)
            return ("not posted: record {} (movej, the first motion) posts at {} of the axis top speed, over the "
                    "cell's link speed {:.1f} %".format(k, "the controller's default" if d.get("vj") in (None, 0) else
                                                       "{:.1f} %".format(100.0 * float(d["vj"])), 100.0 * vj), False)
        if prev_q is None or _cut(r):
            bad_ = arm_run_end(k, prev_q)
            if bad_ is not None:
                return bad_
            arm_run = None
            prev_q, run_start = q, None
            continue
        dq = np.abs(q - prev_q)
        j = travel_over(prev_q, q, tr)                   # apply's rule (one rule: apply splits until it passes)
        if j is not None:
            return ("not posted: record {} ({}) turns axis {} by {:.1f} deg, over the cell's link travel {:.1f} deg "
                    "(link_limits.max_travel_deg)".format(k, r.kind, j + 1, math.degrees(float(dq[j])),
                                                          math.degrees(float(tr[j]))), False)
        if r.kind == "movej" and vj is not None and (d.get("vj") in (None, 0) or float(d["vj"]) > vj + 1e-9):
            return ("not posted: record {} (movej) posts at {} of the axis top speed, over the cell's link speed "
                    "{:.1f} %".format(k, "the controller's default" if d.get("vj") in (None, 0) else
                                      "{:.1f} %".format(100.0 * float(d["vj"])), 100.0 * vj), False)
        held = r.kind == "movej" and arm_piece(prev_q, q)
        step_dir = (q - prev_q) / float(np.linalg.norm(q - prev_q)) if held else None
        cont = arm_run is not None and held and np.max(np.abs(step_dir - arm_run[2])) <= 1e-6
        if arm_run is not None and not cont:
            # the run ends: a record that is not an arm move, or an arm move off the run's joint line (another
            # target: until 2026-12-06 any chain of arm moves passed when its first one started at the pose)
            bad_ = arm_run_end(k, prev_q)
            if bad_ is not None:
                return bad_
            arm_run = None
        # a held move is an arm move (the rules below) whatever the spindle does when it is marked as one, changes the
        # arm configuration or turns axis 1 (a swing); with the spindle stopped and run down every held move is (as
        # before). A held move with axis 1 still and the configuration kept (a straight approach or retract of a tool
        # pointing down, the planner's own) stays a link.
        arm_mv = held and (bool(d.get("arm_move")) or float(dq[0]) > SINGLE_TOL or
                           arm_change(robot, prev_q, q) or
                           (not spindle_on and run_down()))
        if arm_mv:
            # an arm move (a configuration change) runs only as the controlled unwind: the spindle stopped and run
            # down, the tool held to the arm and proven upright, every axis inside its limits, the run into or out of
            # the unwind pose's arm (arm_run_end). Until 2026-12-06 an arm move with the spindle on was taken as a
            # free move: a swing away from the pose passed when it unwound no wrist.
            if spindle_on:
                return ("not posted: record {}: an arm move (configuration change) with the spindle running; the arm "
                        "configuration changes only in the controlled unwind (spindle stopped, at the unwind "
                        "pose)".format(k), False)
            if not run_down():
                return ("not posted: record {}: an arm move (configuration change) before the spindle run-down time "
                        "({}) has passed since the spindle stop".format(
                            k, "not entered" if uw["rundown_s"] is None else "{:g} s".format(uw["rundown_s"])), False)
            if np.any(q < lo_q - 1e-9) or np.any(q > hi_q + 1e-9):
                j = int(np.argmax(np.maximum(lo_q - q, q - hi_q)))
                return ("not posted: record {}: the arm move takes axis {} to {:.1f} deg, outside its limits".format(
                    k, j + 1, math.degrees(float(q[j]))), False)
            if upright_bad(prev_q, q):               # under the mounted tool's TCP (until 2026-12-06 the robot's own)
                return ("not posted: record {}: the arm move is not proven to keep the tool at or below "
                        "horizontal".format(k), False)
            if arm_run is None:
                arm_run = (k, prev_q, step_dir)
                arm_marked[0] = False
            arm_marked[0] = arm_marked[0] or bool(d.get("arm_move"))
            if at_arm(q):
                bad_ = arm_run_end(k, q)         # at the unwind pose's arm: refused when it changes the configuration
                if bad_ is not None:
                    return bad_
                arm_run = None
            prev_q, run_start = q, None
            continue
        if r.kind == "movej" and dof == 6 and covered:
            moving = np.nonzero(dq > SINGLE_TOL)[0]
            wrist_turn = len(moving) == 1 and int(moving[0]) in (3, 4, 5)
            at_pose = uw["pose"] is not None and bool(np.all(np.abs(prev_q[[0, 1, 2]] - uw["pose"][[0, 1, 2]])
                                                             <= POSE_TOL))
            if wrist_turn and at_pose:
                # a turn of the unwind (axis 4, 5 or 6 alone at the unwind pose): the spindle stopped, run-down waited
                if spindle_on:
                    return "not posted: record {}: an unwind turn with the spindle running".format(k), False
                if not run_down():
                    return ("not posted: record {}: an unwind turn before the spindle run-down time ({}) has passed "
                            "since the spindle stop".format(k, "not entered" if uw["rundown_s"] is None else
                                                            "{:g} s".format(uw["rundown_s"])), False)
                prev_q, run_start = q, None
                continue
        if dof == 6 and covered and r.kind in ("movej", "movel"):
            # the run of free (non-cutting) moves: joint moves and linear moves alike, of any length (a 0 mm linear
            # move between two joint moves never ends the run; until 2026-12-05 any linear move reset it). Only a
            # cut, the unwind's own turns and arm moves end it.
            # The wrist's travel is the joints' own travel summed over the run (axes 4, 5, 6 and 4 + 6): a branch
            # flip never zeroes it (until 2026-12-06 the net turn from the run's start, zeroed by an axis 5 sign flip:
            # a 540 deg axis 6 spin after a 0.001 deg flip passed with the spindle on).
            if run_start is None:
                run_start, run_acc = prev_q, np.zeros(3)
            dd = np.degrees(q - prev_q)
            # the one rule of the planner and the post validator (post_validator.wrist_step: the twist, axis 5 not
            # in it, owner 2026-12-06)
            from .post_validator import wrist_step
            run_acc = run_acc + wrist_step(prev_q, q)
            turn = float(np.max(run_acc))
            if turn > UNWIND_DEG:
                return ("not posted: record {}: a free {} move unwinds the wrist {:.1f} deg (over {:g} deg) away "
                        "from the cell's unwind pose; an unwind runs only as the controlled unwind (spindle stopped, "
                        "at the unwind pose, one axis at a time)".format(
                            k, "joint" if r.kind == "movej" else "linear", turn, UNWIND_DEG),
                        bool(uw["missing"]) and not spindle_on)
            if spindle_on:
                # the spindle running (owner 2026-12-06, replacing the held-move judgement of round 3): a non-cutting
                # move is refused when it changes the arm or wrist configuration, when the wrist's summed travel over
                # the run reaches UNWIND_DEG, or when it is not proven upright here (joint moves; axis limits above)
                # the closed-form code where the robot has one, else the arm's geometry, else not proven (refused):
                # until 2026-12-06 a robot without a closed form changed its arm configuration unseen here
                from .post_validator import config_change
                if config_change(robot, prev_q, q):
                    return ("not posted: record {}: a {} move changes the arm or wrist configuration with the spindle "
                            "running".format(k, "joint" if r.kind == "movej" else "linear"), False)
                # each move's wrist travel is held to the link travel by travel_over (every record, above); over the
                # run the summed travel may not reach UNWIND_DEG (a 180 deg spin in pieces: refused, hard; until
                # 2026-12-06 exactly 180 deg passed, and as soft without unwind data)
                if turn >= UNWIND_DEG - 1e-9:
                    return ("not posted: record {}: with the spindle running a free {} move turns the wrist {:.1f} deg "
                            "since the last cut (at or over {:g} deg)".format(
                                k, "joint" if r.kind == "movej" else "linear", turn, UNWIND_DEG), False)
                if r.kind == "movej" and upright_bad(prev_q, q):
                    return ("not posted: record {}: a joint move with the spindle running is not proven to keep the "
                            "tool at or below horizontal".format(k), False)
        else:
            run_start = None
        prev_q = q
    return arm_run_end(len(records), prev_q)


def readback_branch(records, text: str, dialect: str, robot=None, rapid_conf=None) -> Optional[str]:
    """Every posted motion pins the arm configuration the planner chose (owner 2026-12-05; the forum practice: the
    controller must not re-solve a Cartesian link target onto another branch). URScript: every motion except a cut
    (movep, or movel with `robot`: each such target's planned joints on the configuration of the motion before it)
    is a joint target (movej/movel([q])), never a pose p[..]; KRL: every PTP is an axis target (AXIS / E6AXIS
    / A1..), a LIN keeps the configuration of its start (with `robot`: each LIN's planned joints are on that
    configuration); RAPID: every MoveL robtarget carries the quadrants cf1, cf4, cf6 of its planned joints
    (floor(deg / 90)) and the cfx the post writes; with `rapid_conf` (studio.program.rapid_confdata) all four equal
    the robot's confdata of the planned joints and ConfL \\On is in force, without it cfx is 0 and ConfL \\Off is in
    force; (with `robot`) each MoveL keeps the configuration of the motion before it. Returns the mismatch text, or
    None (other dialects: not read back here)."""
    import re
    moves = [r for r in records if r.kind in ("movej", "movel")]
    if dialect == "urscript":
        # in order: a pose target p[..] only on a cut planned as a linear move with its pose (2026-12-05: a non-cutting
        # link posted as movep passed). A cut posts as movep, or as movel (ursim: a target under 100 um from the one
        # before; the wire saw). Orchestrator decision 2026-12-07 (merge of tool-upright and ursim-check): with the
        # robot, each Cartesian target is checked on the plan's joints, never refused for being Cartesian: the
        # controller keeps the configuration of the motion before it on a linear move, so the target's planned joints
        # must be on that configuration (a real configuration change refuses); its pose against the plan's FK is
        # program.cartesian_readback's. Without the robot, a cut's movep only (the rule before).
        got = re.findall(r"^\s*(movej|movel|movep)\((p?)\[", text, re.M)
        if len(got) != len(moves):
            return "{} motions read back, {} planned".format(len(got), len(moves))
        seq = []
        for n, ((kind, p), r) in enumerate(zip(got, moves)):
            q = np.asarray(r.data.get("q", []), float)
            if not p:
                seq.append(("joint", q))
                continue
            if not (r.kind == "movel" and r.data.get("cut") and r.data.get("pose") is not None) or \
                    (kind != "movep" and robot is None) or kind == "movej":
                return "motion {}: {} posts a Cartesian pose target the controller re-solves ({})".format(
                    n + 1, kind, "a cut" if r.data.get("cut") else "not a cut")
            seq.append(("Cartesian", q))
        if robot is not None:
            return _linear_keeps_configuration(robot, seq, "Cartesian")
        return None
    if dialect == "krl":
        bad = re.findall(r"^\s*PTP \{(?!(?:E6)?AXIS: ?A1 |A1 )", text, re.M)
        if bad:
            return "{} PTP motion(s) without an axis target".format(len(bad))
        if robot is not None:
            # a LIN keeps the configuration of its start (KRL reads Status and Turn on PTP only; the post writes
            # none on LIN): every LIN's planned joints must be on the configuration of the motion before it
            seq = []
            for m in re.finditer(r"^\s*(PTP|LIN) \{([^}]*)\}[^\n]*?(?:; q \[([^\]]*)\])?$", text, re.M):
                if m.group(1) == "PTP":
                    a = re.findall(r"A[1-6] (-?[0-9.]+)", m.group(2))
                    seq.append(("PTP", np.radians([float(x) for x in a[:6]])))
                else:
                    if m.group(3) is None:
                        return "a LIN without its planned joints (; q [..]) cannot be read back"
                    seq.append(("LIN", np.asarray([float(x) for x in m.group(3).split(",")], float)))
            return _linear_keeps_configuration(robot, seq, "LIN")
        return None
    if dialect == "rapid":
        cfs = re.findall(r"^\s*MoveL \[\[[^\]]*\], \[[^\]]*\], \[([^\]]*)\]", text, re.M)
        lin = [r for r in records if r.kind == "movel" and r.data.get("pose") is not None]
        if rapid_conf is not None:   # the robot's confdata rule (studio.program.rapid_confdata)
            want = [[int(v) for v in rapid_conf(np.asarray(r.data["q"], float))] for r in lin]
        else:
            want = [[int(math.floor(math.degrees(float(r.data["q"][j])) / 90.0)) for j in (0, 3, 5)] + [RAPID_CFX]
                    for r in lin]
        if len(cfs) != len(want):
            return "{} MoveL read back, {} planned".format(len(cfs), len(want))
        for n, (got, w) in enumerate(zip(cfs, want)):
            g = [int(float(x)) for x in got.split(",")]
            if g != w:               # cf1, cf4, cf6 and cfx (2026-12-05: cfx was not read)
                return "MoveL {}: configuration {} posted, {} planned".format(n + 1, g, w)
        if cfs and rapid_conf is not None:
            # the confdata of the planned joints is posted: monitoring on before the first MoveL, never off
            first = re.search(r"^\s*MoveL ", text, re.M).start()
            if not re.search(r"^\s*ConfL \\On;", text[:first], re.M):
                return "no ConfL \\On before the first MoveL (the controller must follow the posted confdata)"
            if re.search(r"^\s*ConfL \\Off", text, re.M):
                return "ConfL \\Off is posted: the controller would not follow the posted confdata"
        if cfs and rapid_conf is None:
            # cfx is not derived (RAPID_CFX, the plain writer): configuration monitoring must be off before the first
            # MoveL and never switched on
            first = re.search(r"^\s*MoveL ", text, re.M).start()
            if not re.search(r"^\s*ConfL \\Off;", text[:first], re.M):
                return "no ConfL \\Off before the first MoveL (cfx is not derived: monitoring must be off)"
            if re.search(r"^\s*ConfL \\On", text, re.M):
                return "ConfL \\On is posted while cfx is not derived"
        if cfs:
            # every MoveL keeps the configuration of the motion before it (the planner never changes it on a line)
            if robot is not None:
                seq = []
                for m in re.finditer(r"^\s*(MoveAbsJ|MoveL) \[\[([^\]]*)\][^\n]*?(?:! q \[([^\]]*)\])?$", text, re.M):
                    if m.group(1) == "MoveAbsJ":
                        seq.append(("MoveAbsJ", np.radians([float(x) for x in m.group(2).split(",")[:6]])))
                    else:
                        if m.group(3) is None:
                            return "a MoveL without its planned joints (! q [..]) cannot be read back"
                        seq.append(("MoveL", np.asarray([float(x) for x in m.group(3).split(",")], float)))
                return _linear_keeps_configuration(robot, seq, "MoveL")
        return None
    return None


RAPID_CFX = 0          # the cfx the RAPID post writes on MoveL (not derived; ConfL \Off makes the controller ignore it)


def _linear_keeps_configuration(robot, seq, lin_kind: str) -> Optional[str]:
    """Every linear motion of seq [(kind, joints rad)] in the arm and wrist configuration of the motion before it (the
    controller keeps its start's on a linear move). The text of the first mismatch, or None."""
    prev = None
    for n, (kind, q) in enumerate(seq):
        if kind == lin_kind and prev is not None:
            if len(q) != robot.dof or len(prev) != robot.dof:
                return "{} {}: {} planned joints read back, {} axes".format(lin_kind, n + 1, len(q), robot.dof)
            if robot.dof == 6:
                c0, c1 = config_code(robot, prev), config_code(robot, q)
                if c0 < 0 or c1 < 0:
                    return "{} {}: the configuration is not known (no closed form): not proven".format(lin_kind, n + 1)
                if c0 != c1 or wrist_flip(prev, q):
                    return "motion {} ({}) is planned on configuration {} but starts on {}: the controller keeps the " \
                           "start's on a linear move".format(n + 1, lin_kind, c1, c0)
        prev = np.asarray(q, float)
    return None


def readback_link_speed(records, text: str, dialect: str, axis_speed_rad_s=None,
                        joint_speed_max: Optional[float] = None) -> Optional[str]:
    """Every joint move with a link speed ("vj") posts at or below it (2026-12-05: read back for RAPID only).
    KRL: the $VEL_AXIS[1..6] in force at its PTP, each at most vj x 100 (whole percent, rounded down by the post);
    URScript: its movej v (rad/s, the leading axis) at most vj x the slowest axis top speed (axis_speed_rad_s), so
    every axis stays at or below vj of its own top speed. RAPID: readback_rapid_speed. Returns the mismatch text, or
    None (other dialects: not read back here)."""
    import re
    joint = [r for r in records if r.kind in ("movej", "movel")]
    if dialect == "krl":
        vel = None
        n_mov = 0
        for line in text.splitlines():
            m = re.match(r"^\s*\$VEL_AXIS\[([1-6])\] = ([0-9.]+)", line)
            if m:
                vel = dict(vel or {}, **{m.group(1): float(m.group(2))})
                continue
            if re.match(r"^\s*(PTP|LIN) \{", line):
                if n_mov >= len(joint):
                    return "more motions read back than planned"
                r = joint[n_mov]
                n_mov += 1
                vj = r.data.get("vj")
                if r.kind == "movej" and vj:
                    if not vel or len(vel) < 6:
                        return "motion {}: no $VEL_AXIS for every axis before a link at {:.1f} %".format(
                            n_mov, 100.0 * float(vj))
                    if max(vel.values()) > 100.0 * float(vj) + 1e-9:
                        return "motion {}: $VEL_AXIS {:g} % posted for a link at {:.2f} %".format(
                            n_mov, max(vel.values()), 100.0 * float(vj))
        return None if n_mov == len(joint) else "{} motions read back, {} planned".format(n_mov, len(joint))
    if dialect == "urscript":
        vs = [(m.group(1), m.group(2)) for m in re.finditer(r"^\s*(movej|movel|movep)\(.*?, v=([0-9.]+)", text, re.M)]
        if len(vs) != len(joint):
            return "{} motions read back, {} planned".format(len(vs), len(joint))
        if axis_speed_rad_s is None:
            return None if not any(r.kind == "movej" and r.data.get("vj") for r in joint) else \
                "the axis top speeds are not given: the link speed cannot be read back"
        cap = float(np.min(np.asarray(axis_speed_rad_s, float)))
        for n, ((kind, v), r) in enumerate(zip(vs, joint)):
            vj = r.data.get("vj")
            if r.kind == "movej" and vj and float(v) > float(vj) * cap + 1e-4:
                return "movej {}: v={} rad/s posted for a link at {:.1f} % ({:.4f} rad/s on the slowest axis)".format(
                    n + 1, v, 100.0 * float(vj), float(vj) * cap)
        return None
    return None


def readback_rapid_speed(records, text: str, axis_speed_rad_s, axis_range_rad=None) -> Optional[str]:
    r"""RAPID: every joint move with a link speed ("vj") posts a time \T no shorter than its slowest axis needs at
    that fraction of the axis top speeds (post._rapid_files). With `axis_range_rad` ((lower, upper) per axis) the
    first joint move too, from the farthest start inside the ranges. Returns the mismatch text, or None."""
    import re
    got = re.findall(r"^\s*MoveAbsJ \[\[[^\]]*\], \[[^\]]*\]\], \w+(?: \\T:=([0-9.]+))?, ", text, re.M)
    vmax = np.asarray(axis_speed_rad_s, float)
    joint, prev = [], None
    for r in records:
        if r.kind not in ("movej", "movel"):
            continue
        q = np.asarray(r.data["q"], float)
        if r.kind == "movej" or r.data.get("pose") is None:
            joint.append((r, prev, q))
        prev = q
    if len(got) != len(joint):
        return "{} MoveAbsJ read back, {} joint moves planned".format(len(got), len(joint))
    for n, (t, (r, qa, qb)) in enumerate(zip(got, joint)):
        vj = r.data.get("vj")
        if r.kind != "movej" or not vj or (qa is None and axis_range_rad is None):
            continue
        if qa is None:
            lo, hi = np.asarray(axis_range_rad, float).reshape(-1, 2).T
            dq = np.maximum(np.abs(qb - lo), np.abs(hi - qb))
        else:
            dq = np.abs(qb - qa)
        need = float(np.max(dq / (float(vj) * vmax)))
        if need > 0 and (not t or float(t) + 1e-9 < need):
            return "MoveAbsJ {}: posted {} for a link that needs at least {:.3f} s at {:.0f} % axis speed".format(
                n + 1, "no time" if not t else "{} s".format(t), need, 100.0 * float(vj))
    return None


def fields_missing(stats: Optional[dict]) -> List[str]:
    """The link-limit fields a program ran without (Expansion.stats["link_limits"]), and the unwind fields when an
    unwind was needed."""
    s = (stats or {}).get("link_limits") or {}
    return list(s.get("fields_missing") or [])


# ------------------------------------------------------------------ the controlled unwind
def _align_j5(robot, q) -> Optional[float]:
    """Axis 5 value that puts the tool axis along axis 4 (pointing as far down as possible), or None."""
    from .kinematics import axis_angle
    j4, j5 = robot.active[3], robot.active[4]
    tf = robot.link_transforms(q)
    n4 = (tf[j4.parent] @ j4.origin)[:3, :3] @ (np.asarray(j4.axis, float) / np.linalg.norm(j4.axis))
    n5 = (tf[j5.parent] @ j5.origin)[:3, :3] @ (np.asarray(j5.axis, float) / np.linalg.norm(j5.axis))
    z0 = np.asarray(robot.tcp(q), float)[:3, 2]
    best = None
    for target in (n4, -n4):
        # the turn about n5 taking z0 to the target: both perpendicular to n5 (else no such turn)
        if abs(float(z0 @ n5)) > 1e-6 or abs(float(target @ n5)) > 1e-6:
            return None
        ang = math.atan2(float(np.cross(z0, target) @ n5), float(z0 @ target))
        q5 = float(q[4] + ang)
        for w in (q5, q5 - 2 * math.pi, q5 + 2 * math.pi):
            if robot.lower[4] - 1e-9 <= w <= robot.upper[4] + 1e-9:
                z = axis_angle(n5, w - q[4]) @ z0
                key = (round(float(z[2]), 9), abs(w - float(q[4])))      # most downward, then the shortest turn
                if np.linalg.norm(np.cross(z, n4)) < 1e-6 and (best is None or key < best[1]):
                    best = (w, key)
    return None if best is None else best[0]


def wrist_flip(qa, qb) -> bool:
    """The wrist configuration differs (the sign of sin(axis 5); a wound axis 5 keeps its configuration)."""
    return (math.sin(float(qa[4])) < 0) != (math.sin(float(qb[4])) < 0)


def config_code(robot, q) -> int:
    """The closed-form branch code (0..7) of the joints q, -1 without a closed form or a match."""
    from .posture import classify_code
    return int(classify_code(robot, np.asarray(q, float)[None])[0])


def arm_change(robot, qa, qb) -> bool:
    """The arm configuration (closed-form branch code) of qa and qb differs (both known)."""
    from .posture import classify_code
    c = classify_code(robot, np.vstack([np.asarray(qa, float), np.asarray(qb, float)]))
    return bool(c[0] >= 0 and c[1] >= 0 and c[0] != c[1])


def needs_unwind(robot, qa, qb) -> bool:
    """A joint move qa -> qb that runs as the controlled unwind: it unwinds the wrist (cell_limits.named_move), or it
    changes the wrist or arm configuration and the tool-upright rule is not proven on it."""
    if robot.dof != 6:
        return False
    if named_move(qa, qb)[0] == "unwind":
        return True
    return (wrist_flip(qa, qb) or arm_change(robot, qa, qb)) and \
        bool(_up.joint_moves(robot, np.asarray(qa)[None], np.asarray(qb)[None])[0][0])


ARM_TOL = 1e-6      # rad: an arm move holds axes 2 + 3 + 4, axis 5 and axis 6 this close


def arm_move_type(robot) -> bool:
    """The arm can change its configuration holding the tool (arm_move): a closed form of the UR type (axes 2, 3, 4
    parallel) on a vertical axis 1 (the tool-upright bound does not count it)."""
    from . import analytic_ik
    ik = analytic_ik.for_robot(robot) if robot.dof == 6 else None
    return ik is not None and getattr(ik, "kind", "") == "ur" and float(_up.axis_weights(robot)[0]) == 0.0


def held_arm_move(robot, qa, qb) -> bool:
    """qa -> qb is an arm move (arm_move): axes 1 to 3 move, axes 2 + 3 + 4, axis 5 and axis 6 are held."""
    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    if len(qa) != 6 or not arm_move_type(robot):
        return False
    d = qb - qa
    return bool(np.any(np.abs(d[:3]) > SINGLE_TOL) and abs(float(d[1] + d[2] + d[3])) <= ARM_TOL and
                abs(float(d[4])) <= ARM_TOL and abs(float(d[5])) <= ARM_TOL)


def _goal_twin(robot, pose_q, goal_q):
    """The joints of the TCP pose of pose_q in the arm configuration of goal_q (closed form), each joint at the turn
    nearest goal_q; None when that configuration has no solution inside the limits."""
    from . import analytic_ik
    ik = analytic_ik.for_robot(robot)
    c = config_code(robot, goal_q)
    if ik is None or c < 0:
        return None
    T = ik.fk(np.asarray(pose_q, float)[None])
    S, V = ik.solve(T, np.asarray(pose_q, float)[None])
    if not V[0, c]:
        return None
    W, inside = ik.wrap_near(S[0, c][None], np.asarray(goal_q, float)[None])
    return W[0] if inside[0] else None


def _down_j5(robot, q, prefer: Optional[float], all_values: bool = False):
    """Axis 5 value (within limits) that turns the tool as far down as it goes from q (prefer: that value when it is
    as far down, within 1e-6). "Down" is upright.home_direction(): straight down under the rule, a cell cone's axis
    when that lies in every cone in force (an upward-milling cell: the unwind follows the cone's axis)."""
    j5 = robot.active[4]
    tf = robot.link_transforms(q)
    n5 = (tf[j5.parent] @ j5.origin)[:3, :3] @ (np.asarray(j5.axis, float) / np.linalg.norm(j5.axis))
    z0 = np.asarray(robot.tcp(q), float)[:3, 2]
    try:
        h = _up.home_direction()
    except _up.NoCommonDirection:
        # cones with nothing in common: enclosure.orientation_limits makes it an error (the plan is refused there)
        h = np.array([0.0, 0.0, -1.0])
    if np.array_equal(h, np.array([0.0, 0.0, -1.0])):
        A = float(n5 @ z0) * float(n5[2])
        B = float(z0[2]) - A
        C = float(np.cross(n5, z0)[2])
        s = math.atan2(C, B) + math.pi                 # the minimum of A + B cos s + C sin s (z of the tool axis)
    else:
        # a cell cone's axis is the home direction (an upward-milling cell: the rule off, owner 2026-12-05): the tool
        # turns as near that axis as axis 5 takes it. -(h . z(s)) = A + B cos s + C sin s, the same form
        A = -float(n5 @ z0) * float(n5 @ h)
        B = -float(z0 @ h) - A
        C = -float(np.cross(n5, z0) @ h)
        s = math.atan2(C, B) + math.pi
    cands = [float(q[4] + s + 2 * math.pi * k) for k in range(-2, 3)]
    cands = [v for v in cands if robot.lower[4] - 1e-9 <= v <= robot.upper[4] + 1e-9]
    if all_values:
        return cands
    if prefer is not None:
        zp = A + B * math.cos(prefer - q[4]) + C * math.sin(prefer - q[4])
        if zp <= A - math.hypot(B, C) + 1e-6:
            return float(prefer)
    return min(cands, key=lambda v: abs(v - q[4])) if cands else None


def _align_plan(robot, q, t4: float, want5: float, pick: int = 0):
    """(axis 5 aligned, axis 5 down) for the axis 4 turn to t4 at q: axis 5 a quarter turn at most to put the tool
    along axis 4, then a quarter turn at most to bring it as far down as it goes, the end nearest want5. None when
    no such pair exists within the joint limits. pick: the pick-th best (the other side of axis 4 for 1)."""
    from .kinematics import axis_angle
    lo5, hi5 = float(robot.lower[4]) - 1e-9, float(robot.upper[4]) + 1e-9
    j4, j5 = robot.active[3], robot.active[4]
    cands = []
    tf = robot.link_transforms(q)
    n4 = (tf[j4.parent] @ j4.origin)[:3, :3] @ (np.asarray(j4.axis, float) / np.linalg.norm(j4.axis))
    n5 = (tf[j5.parent] @ j5.origin)[:3, :3] @ (np.asarray(j5.axis, float) / np.linalg.norm(j5.axis))
    z0 = np.asarray(robot.tcp(q), float)[:3, 2]
    if abs(float(z0 @ n5)) > 1e-6 or abs(float(n4 @ n5)) > 1e-6:
        return None
    quarter = math.pi / 2 + 1e-4      # a quarter turn (taught poses carry rounded angles, e.g. HOME -1.5708 rad); each turn
    #                                   is still checked exactly by the tool-upright rule
    for tgt in (n4, -n4):
        a5 = float(q[4]) + math.atan2(float(np.cross(z0, tgt) @ n5), float(z0 @ tgt))
        if not (lo5 <= a5 <= hi5) or abs(a5 - q[4]) > quarter:
            continue
        if np.linalg.norm(np.cross(axis_angle(n5, a5 - q[4]) @ z0, n4)) > 1e-6:
            continue
        q2 = np.asarray(q, float).copy()
        q2[4], q2[3] = a5, t4
        d = _down_j5(robot, q2, None, all_values=True)
        for d5 in d:
            if abs(d5 - a5) <= quarter:
                cands.append((abs(d5 - want5), a5, d5))
    cands.sort()
    seen, out = set(), []
    for _, a5, d5 in cands:                    # one pair per side of axis 4
        if round(a5, 9) not in seen:
            seen.add(round(a5, 9))
            out.append((a5, d5))
    return out[pick] if pick < len(out) else None


def _nearest(u: float, want: float, lo: float, hi: float) -> float:
    """u + 2 pi k nearest want, inside [lo, hi] (u when none is)."""
    c = [u + 2 * math.pi * k for k in range(-3, 4)]
    c = [v for v in c if lo - 1e-9 <= v <= hi + 1e-9] or [u]
    return min(c, key=lambda v: (round(abs(v - want), 9), abs(v - u)))       # a tie: the shorter turn from u


def _least_spin(robot, u, Ra) -> float:
    """The turn of axis 6 (rad, in (-pi, pi]) from u that brings the tool orientation at u nearest Ra (the largest
    trace of Ra^T R(u)). trace is c + A cos t + B sin t in the turn t of the last axis: exact from three values."""
    def f(t):
        v = np.asarray(u, float).copy()
        v[5] += t
        return float(np.trace(np.asarray(Ra, float).T @ np.asarray(robot.tcp(v), float)[:3, :3]))
    f0, f1, f2 = f(0.0), f(math.pi / 2), f(math.pi)
    c = (f0 + f2) / 2.0
    return float(math.atan2(f1 - c, f0 - c))


def _exact_or_nearest(u: float, want: float, lo: float, hi: float) -> float:
    """The wrist turn's target at the unwind pose: the goal's own value when it lies inside the limits (the wrist is
    then fully unwound at the pose and the approach after it turns the wrist no further; until 2026-12-05 only whole
    turns were taken there and up to half a turn was left to the free approach), else _nearest."""
    return float(want) if lo - 1e-9 <= want <= hi + 1e-9 else _nearest(u, want, lo, hi)


def plan_unwind(robot, qa, qb, work, up_fields: dict, uw: dict, lim: dict, rapid_mm_s: float, robot_key: str = "",
                variant: int = 0):
    """The controlled unwind from qa to qb (module text). Returns (plan, why): plan = {"recs": [(kind, q, pose or
    None)], "Q": joint samples qa .. qb, "turns": {"J6": deg, "J4": deg, "J5": deg}, "seconds": estimate of the
    motion (without the run-down), "approach": "joint" or "linear"}, or (None, why). variant 1: the tool aligned with
    axis 4 on its other side (a caller tries it when variant 0 collides)."""
    from .analytic_ik import solve_path
    if uw.get("pose") is None or uw.get("rundown_s") is None:
        return None, "no unwind pose or spindle run-down time entered (Station.unwind pose_deg, spindle_rundown_s)"
    if up_fields.get("safe_height_mm") is None or up_fields.get("approach_mm") is None:
        return None, "no safe height or approach distance entered (safe_height_mm, approach_mm)"
    qa, qb, u = np.asarray(qa, float), np.asarray(qb, float), np.asarray(uw["pose"], float)
    jump = math.radians(_up.ROUTE_JUMP_DEG)
    A, _ = _up.route_poses(robot, qa, qa, work, up_fields["safe_height_mm"], up_fields["approach_mm"], False)
    # the unwind pose's arm (axes 1 to 3) with the wrist on the start's configuration: the taught wrist, or its
    # flipped twin (axis 4 + half a turn, axis 5 negated, axis 6 + half a turn) when the start's wrist is the other one
    # (a linear move never changes the wrist configuration)
    if wrist_flip(qa, u):
        u = u.copy()
        u[3], u[4], u[5] = u[3] + math.pi, -u[4], u[5] + math.pi
        if _up.breaks(np.asarray(robot.tcp(u), float)[:3, :3]):
            return None, "the unwind pose on the start's wrist configuration points the tool above horizontal"
    # the linear move into the pose does not unwind the wrist: the wrist unwinds only by the single-axis turns at the
    # pose (until 2026-12-05 the linear move to the taught axis 6 turned the tool up to half a turn on its way, with the
    # post gate blind to it; until 2026-12-06 it kept the tool's world orientation alone, see below)
    lo, hi = np.asarray(robot.lower, float), np.asarray(robot.upper, float)
    # A large axis 1 swing into the pose turns axis 6 by about as much when the tool keeps its world orientation (a
    # 150 deg swing: axis 6 -150 deg in the free linear move, then 420 deg of single-axis turns for a 270 deg unwind).
    # Two ends are tried: the tool's world orientation kept, and axis 6 kept (the tool turns with axis 1 about the
    # vertical); the one whose axis 6 strays least from its start over the linear move is taken (the world
    # orientation on a tie): the wrist unwinds in the single-axis turns at the pose. Axis 6 at the pose is wrapped
    # into its limits. Until 2026-12-06 the world orientation alone: axis 6 turned up to 160 deg in the linear move.
    u = u.copy()
    hold = _nearest(float(u[5] + _least_spin(robot, u, np.asarray(robot.tcp(qa), float)[:3, :3])), float(qa[5]),
                    float(lo[5]), float(hi[5]))
    best = None
    for u5 in (hold, _nearest(float(qa[5]), float(qa[5]), float(lo[5]), float(hi[5]))):
        uu = u.copy()
        uu[5] = u5
        Pu = np.asarray(robot.tcp(uu), float)
        poses = list(A) + [Pu]
        samples, ends = [], []
        for P0, P1 in zip(poses, poses[1:]):
            if np.linalg.norm(P1 - P0) < 1e-12:
                continue
            samples.extend(_up._leg(P0, P1))
            ends.append((len(samples) - 1, P1))
        Q, ok = solve_path(robot, samples, qa) if samples else ([], [])
        Q = np.asarray(Q, float).reshape(-1, robot.dof)
        if len(Q) and (not all(ok) or float(np.max(np.abs(np.diff(np.vstack([qa[None], Q]), axis=0)))) > jump):
            continue
        if any(named_move(qa, Q[e])[0] == "unwind" for e, _ in ends):
            continue                    # the free linear move would unwind the wrist itself (the gate's free-run rule)
        cost = float(np.max(np.abs(Q[:, 5] - qa[5]))) if len(Q) else 0.0      # axis 6 off its start in the move
        if best is None or cost < best[0] - 1e-6:
            best = (cost, uu, samples, ends, Q)
    if best is None:
        return None, "the retract and the linear move to the unwind pose have no continuous solution"
    _, u, samples, ends, Q = best
    qu = Q[-1] if len(Q) else qa
    two = 2.0 * math.pi
    turns = {"J6": 0.0, "J4": 0.0, "J5": 0.0, "J1-3": 0.0, "arm": 0.0}
    lo, hi = np.asarray(robot.lower, float), np.asarray(robot.upper, float)
    if any(abs(((qu[j] - u[j]) + math.pi) % two - math.pi) > 1e-3 for j in (0, 1, 2)):
        # reached in another arm configuration: no arm move any more (owner 2026-12-06: a program runs in one arm
        # configuration; the post gate refuses any configuration change in a transit)
        return None, CONFIG_SPLIT.format("the linear move reaches the unwind pose in another arm configuration")
    qu = qu.copy()
    wound = [j for j in (0, 1, 2) if abs(qu[j] - u[j]) > 1e-3]    # a whole turn away: turned back one at a time
    qu[[j for j in (0, 1, 2) if j not in wound]] = u[[j for j in (0, 1, 2) if j not in wound]]
    for j in wound:
        qu[j] = u[j] + two * round((qu[j] - u[j]) / two)
    recs = [("movel", Q[e] if e < len(Q) - 1 else qu, P) for e, P in ends]
    Qs = [qa[None], Q[:-1] if len(Q) else Q.reshape(0, robot.dof), qu[None]]
    cur = qu.copy()
    # the goal of the wrist turns: qb. A goal in another arm or wrist configuration is refused (owner 2026-12-06: no
    # arm move out of the pose, no wrist flip at it; until then the UR type changed its arm there)
    goal = qb
    if wrist_flip(qa, qb) or arm_change(robot, qa, qb):
        return None, CONFIG_SPLIT.format("the goal is in another arm or wrist configuration than the start")

    def turn(j, target, label):
        nonlocal cur
        nxt = cur.copy()
        nxt[j] = target
        if abs(nxt[j] - cur[j]) < SINGLE_TOL:
            return True
        if _up.single_joint_breaks(robot, cur, j, float(nxt[j] - cur[j])):
            return False
        n = max(1, int(math.ceil(abs(nxt[j] - cur[j]) / JOINT_STEP)))
        Qs.append(np.array([cur + (nxt - cur) * t for t in np.linspace(0, 1, n + 1)[1:]]))
        recs.append(("movej", nxt, None))
        turns[label] += math.degrees(float(nxt[j] - cur[j]))
        cur = nxt
        return True

    for j in wound:                               # an arm axis wound a whole turn: back to the taught value
        if not turn(j, float(u[j]), "J1-3"):
            return None, "turning axis {} back a whole turn at the unwind pose tips the tool above horizontal".format(j + 1)
    # axis 6 first (the tool turns about itself), then axis 4: directly when the turn keeps the tool upright, else
    # with axis 5 aligning the tool along axis 4 first (the tool turns about itself, at most horizontal); a goal on the
    # other wrist configuration (the sign of sin(axis 5)) turns axis 4 by half a turn there and axis 5 brings the tool
    # down on the other side. Axis 6 last again to the goal's nearest turn.
    if not turn(5, _exact_or_nearest(cur[5], goal[5], lo[5], hi[5]), "J6"):
        return None, "the axis 6 turn at the unwind pose turns the tool above horizontal"
    flip = wrist_flip(cur, goal)
    t4 = _exact_or_nearest(cur[3] + (math.pi if flip else 0.0), goal[3], lo[3], hi[3])
    if abs(t4 - cur[3]) > SINGLE_TOL:
        direct = not flip and not _up.single_joint_breaks(robot, cur, 3, float(t4 - cur[3]))
        if direct:
            turn(3, t4, "J4")
        else:
            ad = _align_plan(robot, cur, t4, float(goal[4]) if flip else float(cur[4]), pick=int(variant))
            if ad is None:
                return None, "the axis 4 turn at the unwind pose tips the tool above horizontal and axis 5 cannot " \
                             "align the tool with axis 4"
            if not (turn(4, ad[0], "J5") and turn(3, t4, "J4")):
                return None, "the axis 4 turn at the unwind pose tips the tool above horizontal even aligned"
            if not turn(4, ad[1], "J5"):
                return None, "axis 5 cannot bring the tool down again at the unwind pose"
    if not turn(5, _exact_or_nearest(cur[5], goal[5], lo[5], hi[5]), "J6"):
        return None, "the axis 6 turn at the unwind pose turns the tool above horizontal"
    if wrist_flip(cur, goal):
        return None, "the goal stays on the other wrist configuration after the unwind turns"
    # the approach from the unwound pose to qb: a joint move when it keeps the rule and does not unwind, else linear
    approach = "joint"
    bad, _, _ = _up.joint_moves(robot, cur[None], qb[None])
    if not bad[0] and not is_unwind(cur, qb):
        n = max(1, int(math.ceil(float(np.max(np.abs(qb - cur))) / JOINT_STEP)))
        Qs.append(np.array([cur + (qb - cur) * t for t in np.linspace(0, 1, n + 1)[1:]]))
        recs.append(("movej", qb, None))
    else:
        route, why = _up.linear_route(robot, cur, qb, work, up_fields["safe_height_mm"], up_fields["approach_mm"])
        if route is None:
            return None, "no upright approach from the unwind pose: " + why
        Qs.append(route["Q"][1:])
        recs.extend(route["recs"])
        approach = "linear"
    Qall = np.vstack([np.asarray(x, float).reshape(-1, robot.dof) for x in Qs])
    # the time: linear legs at the rapid speed, joint moves at the link speed (the robot's axis speeds from its URDF)
    secs = 0.0
    prev = qa
    vmax = None
    try:
        from .. import ratecheck
        vmax = np.asarray(ratecheck.robot_limits(robot_key).velocity, float)
    except Exception:  # noqa: BLE001 - not timed without the axis speeds
        vmax = None
    for kind, q, P in recs:
        q = np.asarray(q, float)
        if kind == "movel" and P is not None:
            Pp = np.asarray(robot.tcp(prev), float)
            secs += float(np.linalg.norm(P[:3, 3] - Pp[:3, 3])) * 1000.0 / max(rapid_mm_s, 1e-9)
        elif vmax is not None and lim.get("vj"):
            secs += float(np.max(np.abs(q - prev) / (vmax * float(lim["vj"]))))
        prev = q
    return {"recs": recs, "Q": Qall, "turns": turns, "seconds": secs, "approach": approach}, ""
