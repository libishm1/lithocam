# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The independent checker's rules on a posted record stream (lithocam.verify.checker). No Qt.

Written from the rules' statements (studio.upright, studio.link_limits, studio.cell_limits, studio.enclosure module
texts), not from the post gate's validator: the gate's code is not imported. Inputs read with the station's own
readers (link_limits.limits / unwind_settings, cell_limits.cable_settings, enclosure.orientation_limits / settings,
program.table_settings): those parse the job data, they decide nothing.

Every motion is walked once (walk): its posted joints, table angle, tool and TCP in force, the spindle state and the
time waited since the spindle stopped, and whether it cuts. A cut is a movel flagged "cut" with a feed over 0, the
spindle on (or a tool the upright rule does not cover), a tip travel over CUT_MIN_MM and a tip path that meets the
stock box (work frame, turned by the table, grown by the tool radius). Every other motion is a transit.

Rules (each violation is a finding):
  limits     every configuration along every motion inside the axis limits; E1 inside the table's limits;
  cable      the wrist (axis 4, axis 6, axis 4 + 6 from their neutral; the wrist rule of the cable allowance against
             axis 5) and the table angle inside the cable allowance, at every configuration;
  upright    on a transit of a covered tool the tool axis (TCP z) stays inside every cone in force (the tool-upright
             rule: at most 90 deg from straight down), along the whole path (the TCP axis turns at most sum |dq| on a
             joint line; pieces halved like the collision check); an approach or retract that keeps its cut's
             orientation and runs along the tool axis, the chain at most the approach distance, and a turn in place at
             its end are the stated exceptions;
  zones      the controller's tool model (spheres, capsules) clear of every keep-out zone and inside every keep-in
             zone at every configuration (pieces proven with the displacement bound, halved);
  travel     a transit turns no axis more than its link travel;
  twist      over a run of transits (from the last cut) the wrist twist |axis 4|, |axis 6|, |axis 4 + 6| summed stays
             under UNWIND_DEG with the spindle on and at most UNWIND_DEG with it off, axis 1 summed with the spindle on
             at most its link travel; no transit of a covered tool changes the arm configuration (shoulder, elbow,
             wrist sides read from the link frames);
  unwind     a single-axis wrist turn at the unwind pose (axes 1 to 3) resets the twist only with the spindle stopped
             and the run-down time waited.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from . import motion as M

CUT_MIN_MM = 1e-3
UNWIND_DEG = 180.0             # studio.cell_limits.UNWIND_DEG (the stated limit; checked equal at import below)
SINGLE_TOL = 1e-6
POSE_TOL = 1e-4
TOL_DEG = 1e-3
INHERIT_ROT = 1e-3             # rad: an approach keeps its cut's orientation within this
INHERIT_SIN = 1e-3             # ... and runs along the tool axis within this sine
INHERIT_LEN_MM = 1e-3


def _stated_unwind() -> float:
    from lithocam.studio import cell_limits
    return float(cell_limits.UNWIND_DEG)


def tool_map(station) -> Dict[str, object]:
    """The tool library of the station (its CSV, else the stone and wood libraries), as the session reads it."""
    try:
        from lithocam.studio.core import lc
    except ImportError:
        return {}
    try:
        if station.tool_library:
            return {t.id: t for t in lc.read_tool_library(station.tool_library).tools}
        return {t.id: t for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)}
    except Exception:  # noqa: BLE001
        return {}


def _spindle_on(d) -> bool:
    try:
        rpm = float(d.get("rpm") or 0.0)
    except (TypeError, ValueError):
        rpm = 0.0
    return bool(d.get("on", rpm > 0))


def _rz3(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _seg_meets_box(a, b, lo, hi) -> bool:
    """The segment a-b meets the axis box [lo, hi] (slab clipping)."""
    t0, t1 = 0.0, 1.0
    d = b - a
    for k in range(3):
        if abs(d[k]) < 1e-15:
            if a[k] < lo[k] or a[k] > hi[k]:
                return False
            continue
        u, v = (lo[k] - a[k]) / d[k], (hi[k] - a[k]) / d[k]
        if u > v:
            u, v = v, u
        t0, t1 = max(t0, u), min(t1, v)
        if t0 > t1:
            return False
    return True


def walk(station, robot, records, posted_q=None, tools=None) -> List[dict]:
    """One row per motion record. posted_q: the joints read from the posted files (else the records')."""
    from lithocam.studio import upright
    rows: List[dict] = []
    tool, tcp, cov = None, np.eye(4), True
    spin, waited, table_deg = False, math.inf, 0.0
    W = np.asarray(station.work_frame(), float)
    s = getattr(station, "stock", None)
    box = None
    if isinstance(s, dict) and all(k in s for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")):
        box = (np.array([s["xmin"], s["ymin"], s["zmin"]], float) / 1000.0,
               np.array([s["xmax"], s["ymax"], s["zmax"]], float) / 1000.0)
    tools = tools or {}
    keep = np.asarray(robot.tcp_offset, float).copy()
    mi = 0
    try:
        for k, r in enumerate(records):
            d = r.data
            if r.kind == "tool":
                tool = str(d.get("id", ""))
                tcp = np.asarray(d["tcp"], float).reshape(4, 4) if d.get("tcp") is not None else np.eye(4)
                t = tools.get(tool)
                cov = bool(upright.applies(t)) if t is not None else d.get("upright", True) is not False
                continue
            if r.kind == "spindle":
                on = _spindle_on(d)
                if spin and not on:
                    waited = 0.0
                spin = on
                continue
            if r.kind == "dwell":
                try:
                    sec = float(d.get("seconds", 0.0) or 0.0)
                except (TypeError, ValueError):
                    sec = math.nan
                waited = waited + sec if math.isfinite(sec) and sec >= 0 else math.nan
                continue
            if r.kind == "table":
                try:
                    table_deg = float(d.get("deg", 0.0))
                except (TypeError, ValueError):
                    table_deg = math.nan
                continue
            if r.kind not in ("movej", "movel"):
                continue
            q = np.asarray(posted_q[mi] if posted_q is not None else d["q"], float)
            mi += 1
            e1 = None if d.get("e1") is None else float(d["e1"])
            ang = e1 if e1 is not None else table_deg
            yaw = math.radians(ang) if math.isfinite(ang) else math.nan
            robot.tcp_offset = tcp
            T = robot.tcp(q) if len(q) == robot.dof and np.all(np.isfinite(q)) else None
            prev = len(rows) - 1 if rows else None
            cut = False
            if r.kind == "movel" and d.get("cut") and prev is not None and T is not None and rows[prev]["T"] is not None:
                Tp = robot.tcp(rows[prev]["q"])
                L = float(np.linalg.norm(T[:3, 3] - Tp[:3, 3])) * 1000.0
                try:
                    v = float(d.get("v") or 0.0)
                except (TypeError, ValueError):
                    v = 0.0
                rad = 0.0
                tt = tools.get(tool)
                if tt is not None:
                    try:
                        rad = max(0.0, float(getattr(tt, "diameter", 0.0) or 0.0)) / 2000.0
                    except (TypeError, ValueError):
                        rad = 0.0
                inside = False
                if box is not None and math.isfinite(yaw):
                    S = W.copy()
                    S[:3, :3] = W[:3, :3] @ _rz3(yaw)
                    Si = np.linalg.inv(S)
                    a = Si[:3, :3] @ Tp[:3, 3] + Si[:3, 3]
                    b = Si[:3, :3] @ T[:3, 3] + Si[:3, 3]
                    inside = _seg_meets_box(a, b, box[0] - rad, box[1] + rad)
                cut = math.isfinite(v) and v > 0 and L > CUT_MIN_MM and (spin or not cov) and inside
            rows.append({"k": k, "kind": r.kind, "q": q, "e1": e1, "yaw": yaw, "tool": tool, "tcp": tcp,
                         "covered": cov, "spindle": spin, "waited": waited, "cut": bool(cut), "prev": prev, "T": T,
                         "data": d})
    finally:
        robot.tcp_offset = keep
    return rows


# ------------------------------------------------------------------------------------------------ configuration
def config_signs(robot, q) -> Optional[tuple]:
    """(shoulder, elbow, wrist) sides of a 6-axis arm from its link frames: the wrist point in front of or behind
    axis 1 (across axis 2), the elbow bent one way or the other (the arm's plane), axis 5 positive or negative. 0 =
    on the boundary (a singularity: counts as a change). None for other arms."""
    if robot.dof != 6:
        return None
    tf = robot.link_transforms(q)
    fr = []
    for j in robot.active:
        F = tf[j.parent] @ j.origin
        fr.append((F[:3, 3], F[:3, :3] @ (np.asarray(j.axis, float) / np.linalg.norm(j.axis))))
    o1, z1 = fr[0]
    o2, z2 = fr[1]
    o3, _ = fr[2]
    w = fr[3][0]                  # the axis 4 origin: on the forearm, it does not move with the wrist axes
    sh = float(np.cross(w - o1, z2) @ z1)
    el = float(np.cross(o3 - o2, w - o3) @ z2)
    wr = math.sin(float(q[4]))
    return tuple(int(np.sign(x)) if abs(x) > 1e-9 else 0 for x in (sh, el, wr))


def config_change(robot, Q) -> bool:
    """A configuration change along the joint rows Q (sides compared at every row)."""
    s = [config_signs(robot, q) for q in Q]
    if s[0] is None:
        return False
    return any(0 in x for x in s) or len(set(s)) > 1


# ------------------------------------------------------------------------------------------------ the rules
class Findings:
    def __init__(self):
        self.items: List[dict] = []

    def add(self, rule: str, row: dict, text: str, **extra):
        self.items.append(dict(rule=rule, record=int(row["k"]), kind=row["kind"], text=text, **extra))


def check_limits(robot, station, rows, paths, out: Findings) -> None:
    from lithocam.studio import program
    lo, hi = np.asarray(robot.lower, float), np.asarray(robot.upper, float)
    e1l = None
    tt = getattr(station, "turntable", None)
    if tt:
        try:
            e1l = tuple(float(v) for v in program.table_settings(tt)["e1_limits_deg"])
        except (KeyError, TypeError, ValueError):
            e1l = None
    for n, row in enumerate(rows):
        Q = paths[n]
        if Q is None:
            Q = row["q"][None]
        if Q.shape[1] != robot.dof or not np.all(np.isfinite(Q)):
            out.add("limits", row, "joints not finite or not {} axes".format(robot.dof))
            continue
        over = np.maximum(lo - Q, Q - hi)
        if np.any(over > 1e-9):
            i, j = np.unravel_index(int(np.argmax(over)), over.shape)
            out.add("limits", row, "axis {} at {:.4f} deg on the motion, outside [{:.3f}, {:.3f}] deg".format(
                j + 1, math.degrees(float(Q[i, j])), math.degrees(float(lo[j])), math.degrees(float(hi[j]))))
        if row["e1"] is not None and (not math.isfinite(row["e1"]) or (e1l is not None and not (
                e1l[0] - 1e-9 <= row["e1"] <= e1l[1] + 1e-9))):
            out.add("limits", row, "E1 at {} deg, outside the table's limits {}".format(row["e1"], e1l))


def check_cable(robot, station, rows, paths, out: Findings) -> None:
    from lithocam.studio import cell_limits
    try:
        cab = cell_limits.cable_settings(getattr(station, "cable_allowance", None),
                                         has_table=bool(getattr(station, "turntable", None)))
    except (TypeError, ValueError) as e:
        out.items.append(dict(rule="cable", record=-1, kind="", text="cable allowance not read: {}".format(e)))
        return
    if robot.dof != 6 or not cab.get("postable", False):
        return
    n4, n6, nt = cab["neutral4_deg"], cab["neutral6_deg"], cab["table_neutral_deg"]
    rule = cab.get("wrist_rule")
    for n, row in enumerate(rows):
        Q = paths[n] if paths[n] is not None else row["q"][None]
        D = np.degrees(Q)
        for key, val, neu in (("axis4", D[:, 3], n4), ("axis6", D[:, 5], n6), ("axis46_sum", D[:, 3] + D[:, 5],
                                                                               n4 + n6)):
            lim = cab[key]["deg"]
            if lim is not None and np.any(np.abs(val - neu) > lim + 1e-6):
                out.add("cable", row, "{} at {:.2f} deg from neutral, over its allowance {:g} deg".format(
                    key, float(np.max(np.abs(val - neu))), lim))
        if rule is not None:
            A = np.asarray(rule.allowance_deg(Q[:, 4]), float)
            turn = np.asarray(rule.turn_deg(Q), float)
            if np.any(~(turn <= A + 1e-7)):
                j = int(np.argmax(turn - np.nan_to_num(A, nan=-1e9)))
                out.add("cable", row, "wrist turn {:.2f} deg over the cable allowance {:.2f} deg ({})".format(
                    float(turn[j]), float(A[j]), cab["wrist"]["source"]))
        tl = cab["table"]["deg"]
        if tl is not None and math.isfinite(row["yaw"]):
            ang = math.degrees(row["yaw"])
            if abs(ang - nt) > tl + 1e-6:
                out.add("cable", row, "table at {:.2f} deg, over its cable allowance {:g} deg".format(ang, tl))


def _axis_angle_deg(z, axis) -> float:
    c = float(np.clip(np.dot(z, axis) / (np.linalg.norm(z) * np.linalg.norm(axis)), -1.0, 1.0))
    return math.degrees(math.acos(c))


def _exempt(robot, rows, approaches) -> List[bool]:
    """Approach and retract chains along the tool axis next to a cut, keeping its orientation, at most the
    approach distance long; and a turn in place at the end of such a chain."""
    n = len(rows)
    ex = [False] * n
    lim = max(approaches) if approaches else 0.0

    def along(i, R_cut):
        r = rows[i]
        if r["kind"] != "movel" or r["prev"] is None or r["cut"] or r["T"] is None:
            return None
        p = rows[r["prev"]]
        keep = robot.tcp_offset
        robot.tcp_offset = r["tcp"]
        try:
            A = robot.tcp(p["q"])
        finally:
            robot.tcp_offset = keep
        B = r["T"]
        if np.linalg.norm(A[:3, :3] - R_cut) / (2 * math.sqrt(2)) > math.sin(INHERIT_ROT / 2) or \
                np.linalg.norm(B[:3, :3] - R_cut) / (2 * math.sqrt(2)) > math.sin(INHERIT_ROT / 2):
            return None
        d = B[:3, 3] - A[:3, 3]
        L = float(np.linalg.norm(d))
        if L < 1e-12:
            return 0.0
        s = float(np.linalg.norm(np.cross(d / L, R_cut[:, 2])))
        return L * 1000.0 if s <= INHERIT_SIN else None
    for c in range(n):
        if not rows[c]["cut"] or rows[c]["T"] is None:
            continue
        R = rows[c]["T"][:3, :3]
        for step in (1, -1):                 # the retract after, the approach before
            i = c + step if step == 1 else c - 1
            if step == -1:
                # the approach ends where the cut run starts: the row before the first cut of the run
                if c - 1 >= 0 and rows[c - 1]["cut"]:
                    continue
                i = c - 1
            elif c + 1 < n and rows[c + 1]["cut"]:
                continue
            tot = 0.0
            last = None
            while 0 <= i < n and not rows[i]["cut"]:
                L = along(i, R)
                if L is None:
                    break
                tot += L
                if tot > lim + INHERIT_LEN_MM:
                    break
                ex[i] = True
                last = i
                i += step
            if last is not None and 0 <= i < n and not rows[i]["cut"] and lim > 0 and abs(tot - lim) <= INHERIT_LEN_MM:
                r = rows[i]
                p = rows[r["prev"]] if r["prev"] is not None else None
                if p is not None and r["T"] is not None:
                    keep = robot.tcp_offset
                    robot.tcp_offset = r["tcp"]
                    try:
                        A = robot.tcp(p["q"])
                    finally:
                        robot.tcp_offset = keep
                    if float(np.linalg.norm(r["T"][:3, 3] - A[:3, 3])) * 1000.0 <= INHERIT_LEN_MM:
                        ex[i] = True              # the turn in place at the approach distance
    return ex


def check_upright(robot, station, rows, paths, out: Findings) -> None:
    from lithocam.studio import enclosure, upright
    try:
        lim = enclosure.orientation_limits(station)
    except Exception as e:  # noqa: BLE001
        out.items.append(dict(rule="upright", record=-1, kind="", text="tool-direction limits not read: {}".format(e)))
        return
    cones = [(np.asarray(c.axis, float), float(c.limit_deg), c.name) for c in lim["cones"]]
    if not cones:
        return
    ap = {upright._num(getattr(station, "approach_mm", None))}
    for p in list(getattr(station, "programs", None) or []):
        for stp in getattr(p, "steps", []) or []:
            ap.add(upright._num((getattr(stp, "params", None) or {}).get("approach_mm")))
    ex = _exempt(robot, rows, {a for a in ap if a is not None and a >= 0})
    keep = robot.tcp_offset
    try:
        for n, row in enumerate(rows):
            if row["cut"] or not row["covered"] or ex[n] or row["prev"] is None:
                continue
            Q = paths[n]
            if Q is None:
                out.add("upright", row, "the motion's path is not known (a linear move that does not solve): the "
                                        "tool axis is not proven inside the cones")
                continue
            robot.tcp_offset = row["tcp"]
            for ax, deg, name in cones:
                bad = _cone_path(robot, Q, ax, deg)
                if bad is not None:
                    out.add("upright", row, "{}: the tool axis reaches {} on this transit (limit {:g} deg)".format(
                        name, bad, deg))
                    break
    finally:
        robot.tcp_offset = keep


def _cone_path(robot, Q, ax, deg) -> Optional[str]:
    """None when the tool axis stays within deg of ax along the joint rows Q (joint lines between them; the TCP axis
    turns at most sum |dq| on a joint line); else the text of the worst angle or 'not proven'."""
    def ang(q):
        return _axis_angle_deg(robot.tcp(q)[:3, 2], ax)
    lim = deg + TOL_DEG
    vals = [ang(q) for q in Q]
    if max(vals) > lim:
        return "{:.3f} deg".format(max(vals))
    stack = [(Q[i], Q[i + 1], vals[i], vals[i + 1], 0) for i in range(len(Q) - 1)]
    while stack:
        a, b, fa, fb, d = stack.pop()
        s = math.degrees(float(np.sum(np.abs(b - a))))
        if (fa + fb + s) / 2.0 <= lim:
            continue
        if d >= M.HALVINGS:
            return "an angle not proven at or under the limit near {:.3f} deg".format(max(fa, fb))
        m = (a + b) / 2.0
        fm = ang(m)
        if fm > lim:
            return "{:.3f} deg".format(fm)
        stack += [(a, m, fa, fm, d + 1), (m, b, fm, fb, d + 1)]
    return None


def check_zones(robot, station, rows, paths, out: Findings) -> None:
    from lithocam.studio import enclosure
    est = enclosure.settings(station) if getattr(station, "enclosure", None) else None
    if not est or not est["zones"]:
        return
    prims = est["prims"]
    if not prims:
        out.items.append(dict(rule="zones", record=-1, kind="", text="zones without a tool model: not proven"))
        return
    keep = robot.tcp_offset

    def points(q, tcp):
        robot.tcp_offset = tcp
        tf = robot.link_transforms(q)
        res = []
        for p in prims:
            F = tf[robot.tcp_link] if p["frame"] == "flange" else (tf[robot.tcp_link] @ tcp if p["frame"] == "tcp"
                                                                   else tf.get(p["frame"]))
            if F is None:
                return None
            res.append((F[:3, :3] @ p["a"] + F[:3, 3], F[:3, :3] @ p["b"] + F[:3, 3], p["r"]))
        return res

    def slack(zone, a, b, r) -> float:
        """Lower bound (m) of how far the capsule a-b, r is inside the allowed side of the zone (>= 0: clear)."""
        if zone["shape"] == "plane":
            n, p0 = zone["n"], zone["p"]
            return min(float(n @ (a - p0)), float(n @ (b - p0))) - r
        Ti = np.linalg.inv(zone["T"])
        la, lb_ = Ti[:3, :3] @ a + Ti[:3, 3], Ti[:3, :3] @ b + Ti[:3, 3]
        h = zone["half"]
        if zone["kind"] == "keep_in":
            return float(min(np.min(h - np.abs(la)), np.min(h - np.abs(lb_)))) - r
        from . import exactdist as X
        seg = np.array([la, lb_])
        box = np.array([[x, y, z] for x in (-h[0], h[0]) for y in (-h[1], h[1]) for z in (-h[2], h[2])])
        prop = X.gjk(seg, box)
        return (0.0 if prop.overlap else X.clear_lower_bound(seg, box, -prop.v)) - r

    try:
        reach = max([float(max(np.linalg.norm(p["a"]), np.linalg.norm(p["b"]))) for p in prims] + [0.0])
        for n, row in enumerate(rows):
            Q = paths[n] if paths[n] is not None else row["q"][None]
            tcp_r = float(np.linalg.norm(row["tcp"][:3, 3]))
            R = np.max([_reach_all(robot, reach + tcp_r)], axis=0)
            for zone in est["zones"]:
                def worst(q):
                    pts = points(q, row["tcp"])
                    if pts is None:
                        return -math.inf
                    return min(slack(zone, a, b, r) for a, b, r in pts)
                vals = [worst(q) for q in Q]
                bad = min(vals) < 0
                if not bad:
                    stack = [(Q[i], Q[i + 1], vals[i], vals[i + 1], 0) for i in range(len(Q) - 1)]
                    while stack:
                        a, b, fa, fb, d = stack.pop()
                        D = float(R @ np.abs(b - a))
                        if (fa + fb - D) / 2.0 >= 0:
                            continue
                        if d >= M.HALVINGS:
                            bad = True
                            break
                        m = (a + b) / 2.0
                        fm = worst(m)
                        if fm < 0:
                            bad = True
                            break
                        stack += [(a, m, fa, fm, d + 1), (m, b, fm, fb, d + 1)]
                if bad:
                    out.add("zones", row, "the tool model enters {} zone '{}' or is not proven clear of it".format(
                        zone["kind"], zone["name"]))
    finally:
        robot.tcp_offset = keep


def _reach_all(robot, reach: float) -> np.ndarray:
    from .scene import reach_factors
    return reach_factors(robot, robot.tcp_link, reach)


def check_runs(robot, station, rows, paths, out: Findings) -> None:
    """travel, twist, configuration and unwind (module text)."""
    from lithocam.studio import link_limits
    lim = link_limits.limits(station, robot.dof)
    uw = link_limits.unwind_settings(station, robot.dof)
    tr = lim["travel"]
    unwind_deg = _stated_unwind()
    acc = np.zeros(3)
    j1 = 0.0
    for n, row in enumerate(rows):
        if row["cut"] or row["prev"] is None:
            acc, j1 = np.zeros(3), 0.0
            continue
        p = rows[row["prev"]]
        qa, qb = p["q"], row["q"]
        Q = paths[n] if paths[n] is not None else np.vstack([qa, qb])
        if tr is not None:
            over = np.abs(qb - qa) > np.asarray(tr, float) + 1e-9
            if np.any(over):
                j = int(np.argmax(over))
                out.add("travel", row, "axis {} turns {:.2f} deg, over its link travel {:.2f} deg".format(
                    j + 1, math.degrees(abs(float(qb[j] - qa[j]))), math.degrees(float(tr[j]))))
        if robot.dof != 6 or not row["covered"]:
            continue
        if not row["spindle"] and uw["rundown_s"] is not None and row["waited"] + 1e-9 >= uw["rundown_s"]:
            j1 = 0.0
        moving = np.nonzero(np.abs(qb - qa) > SINGLE_TOL)[0]
        at_pose = uw["pose"] is not None and bool(np.all(np.abs(qa[:3] - uw["pose"][:3]) <= POSE_TOL))
        if config_change(robot, Q):
            out.add("twist", row, "a transit changes the arm configuration (shoulder, elbow or wrist side) or passes "
                                  "a singular configuration")
        if row["kind"] == "movej" and len(moving) == 1 and int(moving[0]) in (3, 4, 5) and at_pose:
            if row["spindle"]:
                out.add("unwind", row, "an unwind turn with the spindle running")
            elif uw["rundown_s"] is None or not (row["waited"] + 1e-9 >= uw["rundown_s"]):
                out.add("unwind", row, "an unwind turn before the spindle run-down time ({}) has passed".format(
                    "not entered" if uw["rundown_s"] is None else "{:g} s".format(uw["rundown_s"])))
            acc = np.zeros(3)
            continue
        dd = np.degrees(np.diff(Q, axis=0))
        acc = acc + np.array([np.abs(dd[:, 3]).sum(), np.abs(dd[:, 5]).sum(), np.abs(dd[:, 3] + dd[:, 5]).sum()])
        turn = float(np.max(acc))
        if row["spindle"]:
            j1 += float(np.abs(dd[:, 0]).sum())
            if tr is not None and j1 > math.degrees(float(tr[0])) + 1e-9:
                out.add("twist", row, "with the spindle on the transits since the last cut turn axis 1 by {:.1f} deg, "
                                      "over its link travel {:.1f} deg".format(j1, math.degrees(float(tr[0]))))
            if turn >= unwind_deg - 1e-9:
                out.add("twist", row, "with the spindle on the transits since the last cut twist the wrist {:.1f} deg "
                                      "(at or over {:g} deg)".format(turn, unwind_deg))
        elif turn > unwind_deg + 1e-6 and not uw["missing"]:
            out.add("twist", row, "the transits since the last cut twist the wrist {:.1f} deg (over {:g} deg) away "
                                  "from the unwind pose".format(turn, unwind_deg))
