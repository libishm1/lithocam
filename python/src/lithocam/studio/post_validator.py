# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The post gate's one producer-independent validator (owner 2026-12-06, after five audit rounds of the tool-upright,
link-limit and unwind checks). No Qt.

It walks the final record stream that is posted and derives everything from the posted joints and records, never
from what a producer labelled a move:
  - the tool axis by forward kinematics of the posted joints under the TCP of the tool record in force (robot base =
    world; joints that carry the robot are part of the joints; the turntable E1 carries the part, not the tool);
  - the wrist travel per axis as the joints' own |dq| summed (a sign flip of axis 5 zeroes nothing), the axis 1 turn
    likewise, the axis limits of every motion record, cutting or not;
  - the spindle state from the spindle records as the cell I/O reads them (on = "on", else rpm > 0);
  - cutting or not: a movel with "cut" AND a feed ("v" > 0) AND the spindle on (a milling tool) AND tool tip travel
    (CUT_MIN_MM) AND a tip path that meets the stock box (work frame, turned by the table angle, grown by the tool
    radius from the tool library). Any other record is non-cutting: a cut of zero length or outside the stock
    resets nothing and exempts nothing.
Rules (each a refusal; `soft` only where the old gate had it: a free unwind with the spindle stopped while the unwind
fields are not entered):
  (a) a covered tool (the tool-upright rule, studio.upright) never points above horizontal on a non-cutting motion;
      the approach into a cut and the retract out of it keep the cut's own orientation along the tool axis in the
      right sense up to the approach distance, at one table angle (upright._classify on the derived cut flags);
  (b) spindle on, non-cutting: no arm or wrist configuration change (closed form, else the arm's geometry, else not
      proven: refused), the axis 1 turn summed over the run at most the link travel of axis 1, the wrist travel summed
      over the run (every non-cutting record; a fake cut resets nothing) under UNWIND_DEG;
  (c) a wrist travel over UNWIND_DEG only as single-axis wrist turns at the unwind pose, spindle stopped and run down;
  (d) every non-cutting motion after the first carries the swept collision result of its own path (swept_pass, keyed
      by its posted joints, table angle, tool and pose): a missing or stale result refuses (fail closed), a contact
      refuses unless the post allows colliding samples.
  (e) the cell's tool-direction cones (studio.enclosure, upright.limits_of) hold for every tool-axis check of (a): a
      cell cone or a mirrored controller cone narrows, an upward cone (the rule off by name) replaces the rule; a turn
      in place after a retract ends inside every limit (only the one before an approach ends at the cut's
      orientation); the cell's zones are checked on the controller's tool model on the posted records
      (enclosure.check_zones);
  (f) with enclosure bodies, every motion, cutting or not, carries its enclosure-body result (swept_pass with
      enclosure.BodyCheck: each body's gap, pieces of at most 2 deg with the displacement bound), keyed like (d): a
      missing or stale result or a contact refuses, always.
The per-producer checks stay (defence in depth); this validator is the authority at the gate (program.gate_records).
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import upright as _up
from .cell_limits import UNWIND_DEG

CONFIG_TEXT = ("a non-cutting move changes the arm or wrist configuration (or the configuration is not proven kept): a "
               "program runs in one arm configuration; when the cuts need two, split the job into two programs, one "
               "per configuration, each from and to a home in its own configuration")
CUT_MIN_MM = 1e-3         # a cut moves the tool tip at least this far (the posts round to 0.001 mm)
SINGLE_TOL = 1e-6          # rad: an axis that moves less than this does not move
POSE_TOL = 1e-4            # rad: the unwind pose is reached when axes 1, 2 and 3 are this close


# ------------------------------------------------------------------ helpers derived from the records alone
def strict_num(v) -> float:
    """A record's number: an int or float (numpy too), never a bool, text, None or a list; anything else is NaN (the
    caller refuses it)."""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        return float("nan")
    try:
        return float(v)
    except OverflowError:                 # round 10: an int too large for a float (10**400) refuses, never crashes
        return float("nan")


def spindle_on(d) -> bool:
    """The spindle state a spindle record sets, as the cell I/O reads it (cell_io.Process.ops): "on" when it is a
    bool, else rpm > 0. Fail closed (2026-12-06, round 6): an "on" that is not a bool (None, a number, text) or an rpm
    that is not a number reads as running."""
    if "on" in d:
        on = d["on"]
        return bool(on) if isinstance(on, (bool, np.bool_)) else True
    try:
        rpm = float(d.get("rpm") or 0.0)
    except (TypeError, ValueError):
        return True
    return not (rpm <= 0.0)


def seg_key(kind: str, qa, qb, ea, eb, pose, tool_id, table_deg, tcp=None, cutter=None) -> str:
    """The key of a non-cutting motion's swept result: its posted joints, table angles, pose, tool, table angle, the
    tool record's TCP and its cutter bodies (round 6: a TCP changed after the swept pass left the key as it was)."""
    h = hashlib.sha1()

    def put(x):
        if x is None:
            h.update(b"N")
            return
        a = np.round(np.asarray(x, float).reshape(-1), 9) + 0.0
        h.update(a.tobytes())
    h.update(str(kind).encode())
    for x in (qa, qb, ea, eb, pose, table_deg, tcp):
        put(x)
    h.update(str(tool_id).encode())
    h.update(repr(cutter).encode())
    return h.hexdigest()


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _seg_box(p0, p1, lo, hi) -> bool:
    """The segment p0 -> p1 meets the box [lo, hi] (slab test)."""
    t0, t1 = 0.0, 1.0
    d = p1 - p0
    for i in range(3):
        if abs(d[i]) < 1e-15:
            if p0[i] < lo[i] or p0[i] > hi[i]:
                return False
            continue
        a, b = (lo[i] - p0[i]) / d[i], (hi[i] - p0[i]) / d[i]
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
        if t0 > t1:
            return False
    return True


_GEO: Dict[int, object] = {}


def _geo_ref(robot):
    """(h0, s0) of the arm geometry at all axes 0, or None: axis 1 not vertical or no spherical wrist."""
    key = id(robot)
    if key in _GEO:
        return _GEO[key]
    out = None
    try:
        f = _frames(robot, np.zeros(robot.dof))
        if abs(abs(float(f[0][1][2])) - 1.0) <= 1e-9 and _spherical(robot):
            w = f[4][0]
            h0 = w - f[0][0]
            h0 = h0 - (h0 @ f[0][1]) * f[0][1]
            s0 = float(np.cross(f[2][0] - f[1][0], w - f[1][0]) @ f[1][1])
            if float(np.linalg.norm(h0)) > 1e-6 and abs(s0) > 1e-9:
                out = (h0 / np.linalg.norm(h0), s0, f[0][1])
    except (IndexError, ValueError, AttributeError):
        out = None
    _GEO[key] = out
    return out


def _frames(robot, q):
    tf = robot.link_transforms(np.asarray(q, float))
    out = []
    for j in robot.active[:6]:
        F = tf[j.parent] @ j.origin
        out.append((F[:3, 3].copy(), F[:3, :3] @ (np.asarray(j.axis, float) / np.linalg.norm(j.axis))))
    return out


def _spherical(robot) -> bool:
    def line_dist(p, a, n):
        d = p - a
        return float(np.linalg.norm(d - (d @ n) * n))
    for qt in (np.zeros(robot.dof), np.radians([20.0, -30.0, 40.0, 50.0, 60.0, 70.0] + [0.0] * (robot.dof - 6))):
        f = _frames(robot, qt)
        w = f[4][0]
        if line_dist(w, f[3][0], f[3][1]) > 1e-6 or line_dist(w, f[5][0], f[5][1]) > 1e-6:
            return False
    return True


def geo_config(robot, q) -> Optional[Tuple[bool, bool, bool]]:
    """The arm configuration from the arm's geometry (no closed form needed): wrist centre behind axis 1, behind the
    lower arm, axis 5 negative (sin). None when the geometry is not of that type (not proven)."""
    ref = _geo_ref(robot)
    if ref is None:
        return None
    from .kinematics import axis_angle
    h0, s0, a1 = ref
    f = _frames(robot, q)
    w = f[4][0]
    fwd = axis_angle(a1, float(q[0])) @ h0
    return (float((w - f[0][0]) @ fwd) < 0.0,
            float(np.cross(f[2][0] - f[1][0], w - f[1][0]) @ f[1][1]) * s0 < 0.0,
            math.sin(float(q[4])) < 0.0)


def config_change(robot, qa, qb) -> bool:
    """qa -> qb changes the arm or wrist configuration, or the change is not proven absent (fail closed): the
    closed-form branch code when both are known, else the arm's geometry (geo_config), else True."""
    from .link_limits import wrist_flip
    from .posture import classify_code
    if wrist_flip(qa, qb):
        return True
    c = classify_code(robot, np.vstack([np.asarray(qa, float), np.asarray(qb, float)]))
    if c[0] >= 0 and c[1] >= 0:
        return bool(c[0] != c[1])
    ga, gb = geo_config(robot, qa), geo_config(robot, qb)
    if ga is None or gb is None:
        return True
    return ga != gb


# ------------------------------------------------------------------ the walk
_LIB: Dict[str, dict] = {}


def _station_tools(station) -> dict:
    """The station's tool library (its file, else the built-in libraries), read once per file: the validator's tool
    data when the caller gives none (a cut's radius, the tool-upright cover)."""
    key = str(getattr(station, "tool_library", "") or "")
    if key not in _LIB:
        try:
            from .stock_guard import _tools_of
            _LIB[key] = _tools_of(station)
        except Exception:  # noqa: BLE001 - no library: no tool data (cuts end no run, fail closed)
            _LIB[key] = {}
    return _LIB[key]


class _Ctx:
    def __init__(self, station, robot, tools):
        from .link_limits import limits, unwind_settings
        self.station, self.robot, self.tools = station, robot, (tools or _station_tools(station))
        self.W = np.asarray(station.work_frame(), float)
        s = getattr(station, "stock", None)
        self.box = None
        if isinstance(s, dict) and all(k in s for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")):
            self.box = (np.array([s["xmin"], s["ymin"], s["zmin"]], float) / 1000.0,
                        np.array([s["xmax"], s["ymax"], s["zmax"]], float) / 1000.0)
        self.lim = limits(station, robot.dof)
        self.uw = unwind_settings(station, robot.dof)
        tt = getattr(station, "turntable", None) or {}
        e1l = tt.get("e1_limits_deg") if isinstance(tt, dict) else None
        self.e1_lim = None
        try:
            if e1l is not None:
                self.e1_lim = (float(e1l[0]), float(e1l[1]))
        except (TypeError, ValueError, IndexError):
            self.e1_lim = None
        # the approach distances the job holds (the station's and every step's); a record's own value counts only when
        # it is one of them (a record cannot widen its own exemption)
        ap = {_up._num(getattr(station, "approach_mm", None))}
        for p in list(getattr(station, "programs", None) or []):
            for stp in getattr(p, "steps", []) or []:
                ap.add(_up._num((getattr(stp, "params", None) or {}).get("approach_mm")))
        self.approaches = {a for a in ap if a is not None and a >= 0}
        self.station_ap = _up.fields(station)["approach_mm"]
        self._inv_cache: Dict[float, np.ndarray] = {}
        # Non-rotating printing nozzle mounted on the station (spindles extruders / custom nozzle dict):
        # print_ops and trim_ops (tool="wire") emit tool ids outside the milling tool library with upright=False.
        self._nozzle_station = False
        self._nozzle_id = ""
        try:
            sp = station.spindle_model()
            if sp is not None and float(getattr(sp, "max_collet_mm", 0.0) or 0.0) == 0.0 and \
                    float(getattr(sp, "max_rpm", 0.0) or 0.0) == 0.0 and \
                    str(getattr(sp, "collet", "") or "").lower().startswith("nozzle"):
                self._nozzle_station = True
                self._nozzle_id = str(getattr(sp, "id", "") or "")
        except Exception:  # noqa: BLE001 - invalid spindle config fails closed (covered=True)
            pass

    def tool_radius_m(self, tid) -> float:
        t = self.tools.get(tid) if tid else None
        try:
            return max(0.0, float(getattr(t, "diameter", 0.0) or 0.0)) / 2000.0 if t is not None else 0.0
        except (TypeError, ValueError):
            return 0.0

    def covered(self, d) -> bool:
        """The tool-upright rule covers the tool: from the tool library when it has the id; a tool the library does not
        know is covered whatever its record says (round 7: an unknown id with "upright": False skipped every rule),
        except the station's own non-rotating printing nozzle and its wire trimmer (print_ops, trim_ops tool="wire")
        on a nozzle station (walk also forces covered when a milling spindle runs)."""
        t = self.tools.get(str(d.get("id", ""))) if d.get("id") is not None else None
        if t is not None:
            return bool(_up.applies(t))
        if self._nozzle_station and d.get("upright") is False:
            tid = str(d.get("id", ""))
            if tid and tid in (self._nozzle_id, "extruder", "trim_wire"):
                return False
        return True

    def in_stock(self, pa, pb, yaw_rad: float, r_m: float) -> bool:
        if self.box is None:
            return False
        Si = self._inv_cache.get(yaw_rad)
        if Si is None:
            S = self.W.copy()
            S[:3, :3] = self.W[:3, :3] @ _rz(yaw_rad)
            Si = np.linalg.inv(S)
            if len(self._inv_cache) < 1024:
                self._inv_cache[yaw_rad] = Si
        a = Si[:3, :3] @ pa + Si[:3, 3]
        b = Si[:3, :3] @ pb + Si[:3, 3]
        return _seg_box(a, b, self.box[0] - r_m, self.box[1] + r_m)


def walk(station, records, robot, tools=None, need_tcp: bool = True) -> Tuple[List[dict], "_Ctx"]:
    """One row per motion record of the stream, in order: {"k", "kind", "q", "e1" (deg or None), "table_deg", "tool",
    "tcp", "covered", "spindle", "waited", "cut" (derived), "prev" (row index or None), "T" (FK pose under the TCP)}.
    Process records between motions are folded into the state of the next motion. `need_tcp=False` skips FK and cut
    derivation for callers that only read joint/spindle/tool state (cut_run_twists)."""
    ctx = _Ctx(station, robot, tools)
    rows: List[dict] = []
    tool, tcp, cov, cutter, has_tool = None, None, True, None, False
    spin, waited = False, float("inf")
    table_deg = 0.0
    keep = np.asarray(robot.tcp_offset, float).copy()
    events: List[tuple] = []          # (row index the event precedes, kind, data)
    for k, r in enumerate(records):
        d = r.data
        if r.kind == "tool":
            tool = str(d.get("id", ""))
            has_tool = True
            try:
                tcp = np.asarray(d["tcp"], float).reshape(4, 4) if d.get("tcp") is not None else None
            except (TypeError, ValueError):
                tcp = None
            if tcp is not None and not np.all(np.isfinite(tcp)):
                tcp = None
            cov = ctx.covered(d)
            cutter = d.get("cutter")
            continue
        if r.kind == "spindle":
            on = spindle_on(d)
            if not on:
                # every stop record starts the run-down wait (round 7: a stop with no start before it left the
                # wait at "never ran"; the validator cannot know the spindle stood before the program)
                waited = 0.0
            spin = on
            events.append((len(rows), "spindle", on))
            continue
        if r.kind == "dwell":
            # a time is a number (round 8: a bool counted as 1 s; round 9: None, "" and [] counted as 0 s)
            s_ = strict_num(d.get("seconds"))
            events.append((len(rows), "dwell", s_))
            if math.isfinite(s_) and s_ >= 0:
                waited += s_
            else:
                waited = float("nan")
            continue
        if r.kind == "table":
            try:
                table_deg = float(d.get("deg", 0.0))
            except (TypeError, ValueError, OverflowError):     # round 10: 10**400 crashed the walk
                table_deg = float("nan")
            continue
        if r.kind not in ("movej", "movel"):
            continue
        try:
            q = np.asarray(d["q"], float).reshape(-1)
        except (KeyError, TypeError, ValueError):
            q = np.full(robot.dof, np.nan)
        e1 = d.get("e1")
        try:
            e1 = None if e1 is None else float(e1)
        except (TypeError, ValueError):
            e1 = float("nan")
        prev = len(rows) - 1 if rows else None
        yaw = math.radians(e1 if e1 is not None else table_deg) if math.isfinite(
            e1 if e1 is not None else table_deg) else 0.0
        rows.append({"k": k, "kind": r.kind, "q": q, "e1": e1, "table_deg": table_deg, "yaw": yaw, "tool": tool,
                     "tcp": tcp, "tcp_key": None if tcp is None else tcp.tobytes(),
                     "covered": (cov or (ctx._nozzle_station and spin)) and tcp is not None, "cov": cov,
                     "spindle": spin, "waited": waited, "cut": False, "prev": prev, "T": None, "L": 0.0,
                     "has_tool": has_tool, "cutter": cutter,
                     "pose": d.get("pose") if r.kind == "movel" else None, "data": d})
    if need_tcp and rows:
        # batch flange FK along the exact URDF chain root -> tcp_link (identical matrix products to Robot.tcp,
        # avoiding tens of thousands of per-row link_transforms calls while preserving exact floating-point order)
        from . import kinematics
        valid = [n for n, row in enumerate(rows) if len(row["q"]) == robot.dof and np.all(np.isfinite(row["q"]))]
        flange: Optional[Dict[int, np.ndarray]] = None
        if valid and isinstance(robot, kinematics.Robot) and type(robot).tcp is kinematics.Robot.tcp:
            by_child = {j.child: j for j in robot.joints}
            chain, lk = [], robot.tcp_link
            while lk in by_child:
                j_ = by_child[lk]
                chain.append(j_)
                lk = j_.parent
            if lk == robot.root:
                chain.reverse()
                amap = {j_.name: i for i, j_ in enumerate(robot.active)}
                Qv = np.asarray([rows[n]["q"] for n in valid], float)
                F = np.broadcast_to(np.eye(4), (len(valid), 4, 4)).copy()
                for j_ in chain:
                    ang = Qv[:, amap[j_.name]] if j_.name in amap else np.zeros(len(valid))
                    if j_.kind in ("revolute", "continuous"):
                        a = np.asarray(j_.axis, dtype=float)
                        a = a / np.linalg.norm(a)
                        K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
                        K2 = K @ K
                        M = np.broadcast_to(np.eye(4), (len(valid), 4, 4)).copy()
                        M[:, :3, :3] = np.eye(3) + np.sin(ang)[:, None, None] * K + (1.0 - np.cos(ang))[:, None, None] * K2
                        F = F @ (j_.origin @ M)
                    elif j_.kind == "prismatic":
                        a = np.asarray(j_.axis, dtype=float)
                        a = a / np.linalg.norm(a)
                        M = np.broadcast_to(np.eye(4), (len(valid), 4, 4)).copy()
                        M[:, :3, 3] = ang[:, None] * a
                        F = F @ (j_.origin @ M)
                    else:
                        F = F @ j_.origin
                flange = {n: F[i] for i, n in enumerate(valid)}
                for i, n in enumerate(valid):
                    off = rows[n]["tcp"] if rows[n]["tcp"] is not None else keep
                    rows[n]["T"] = F[i] @ off
        if flange is None:
            try:
                for n in valid:
                    row = rows[n]
                    robot.tcp_offset = row["tcp"] if row["tcp"] is not None else keep
                    row["T"] = np.asarray(robot.tcp(row["q"]), float)
            finally:
                robot.tcp_offset = keep
        try:
            for row in rows:
                d = row["data"]
                prev = row["prev"]
                T = row["T"]
                if row["kind"] == "movel" and d.get("cut") and prev is not None and T is not None and \
                        rows[prev]["T"] is not None:
                    try:
                        v = float(d.get("v") or 0.0)
                    except (TypeError, ValueError):
                        v = 0.0
                    if rows[prev]["tcp_key"] == row["tcp_key"]:
                        Tp = rows[prev]["T"]
                    elif flange is not None and prev in flange:
                        Tp = flange[prev] @ (row["tcp"] if row["tcp"] is not None else keep)
                    else:
                        robot.tcp_offset = row["tcp"] if row["tcp"] is not None else keep
                        Tp = np.asarray(robot.tcp(rows[prev]["q"]), float)
                    L = float(np.linalg.norm(T[:3, 3] - Tp[:3, 3])) * 1000.0
                    cut = (math.isfinite(v) and v > 0 and L > CUT_MIN_MM and (row["spindle"] or not row["cov"]) and
                           ctx.in_stock(Tp[:3, 3], T[:3, 3], row["yaw"], ctx.tool_radius_m(row["tool"])))
                    row["cut"] = bool(cut)
                    row["L"] = L if cut else 0.0
        finally:
            robot.tcp_offset = keep
    ev_by_row: Dict[int, list] = {}
    for at, kind, x in events:
        ev_by_row.setdefault(at, []).append((kind, x))
    for n, row in enumerate(rows):
        row["events"] = ev_by_row.get(n, [])
    # round 6: a derived cut ends the run of non-cutting motions only when it is a real cut: the cut run it belongs to
    # (consecutive derived cuts) moves the tool tip at least one tool radius (the tool library); a tool whose diameter
    # is not known never ends a run (fail closed). A 0.002 mm cut in the stock between 89 deg spins reset the run.
    n = 0
    while n < len(rows):
        if not rows[n]["cut"]:
            rows[n]["reset"] = False
            n += 1
            continue
        m = n
        # one tool per cut run (round 7: a 0.05 mm cut of a 1 mm radius tool and a 1 mm cut of a 25 mm one, across
        # a tool change, made one run that ended the twist run): the run ends where the tool or its TCP changes
        while m < len(rows) and rows[m]["cut"] and rows[m]["tool"] == rows[n]["tool"] and \
                rows[m]["tcp_key"] == rows[n]["tcp_key"]:
            m += 1
        r_mm = ctx.tool_radius_m(rows[n]["tool"]) * 1000.0
        real = r_mm > 0.0 and sum(rows[j]["L"] for j in range(n, m)) + 1e-9 >= r_mm
        for j in range(n, m):
            rows[j]["reset"] = bool(real)
        n = m
    return rows, ctx


def wrist_step(qa, qb) -> np.ndarray:
    """The wrist TWIST of one motion (deg): |axis 4|, |axis 6|, |axis 4 + axis 6| (the joints' own turn). Axis 5 is not
    in it (owner 2026-12-06): it bends the dress pack, it does not twist it; it is held per move by the link travel
    and its axis limits, and the cable report shows it."""
    dd = np.degrees(np.asarray(qb, float) - np.asarray(qa, float))
    return np.abs([dd[3], dd[5], dd[3] + dd[5]])


def wrist_run_step(rows, n, acc, uw):
    """The one rule of the wrist travel over a run of non-cutting motions, for the validator and the planner alike:
    (travel after row n, kind). "reset": a derived cut or the first motion (the run starts again); "skip": not a
    six-axis arm with a covered tool (no wrist rule); "unwind_turn": a single-axis wrist turn at the unwind pose (the
    controlled unwind: the run starts again after it; the validator checks its spindle and run-down); "move": the
    travel summed. A derived cut that is not a real cut (walk: "reset", round 6) sums like any other motion."""
    row = rows[n]
    if row["prev"] is None or (row["cut"] and row.get("reset", False)):
        return np.zeros(3), "reset"
    if len(row["q"]) != 6 or not row["covered"]:
        return acc, "skip"
    qa, qb = rows[row["prev"]]["q"], row["q"]
    moving = np.nonzero(np.abs(qb - qa) > SINGLE_TOL)[0]
    at_pose = uw["pose"] is not None and bool(np.all(np.abs(qa[[0, 1, 2]] - uw["pose"][[0, 1, 2]]) <= POSE_TOL))
    if row["kind"] == "movej" and len(moving) == 1 and int(moving[0]) in (3, 4, 5) and at_pose:
        return np.zeros(3), "unwind_turn"
    return acc + wrist_step(qa, qb), "move"


def run_travel(station, records, robot, tools=None) -> np.ndarray:
    """The wrist travel (deg, wrist_step order) of the run of non-cutting motions at the end of `records`, by the
    validator's rule (wrist_run_step). Round 6: the run starts after the last DERIVED cut that ends a run (walk), not
    after the last record flagged "cut" (a fake cut reset the planner's run while the validator summed on). Walked
    back block by block of flagged cuts; with none that ends a run, from the first motion."""
    from .link_limits import unwind_settings
    if robot.dof != 6:
        return np.zeros(3)
    uw = unwind_settings(station, robot.dof)
    mv = [k for k, r in enumerate(records) if r.kind in ("movej", "movel")]
    flagged = [p for p, k in enumerate(mv) if records[k].kind == "movel" and records[k].data.get("cut")]
    fs = set(flagged)
    firsts = [p for p in flagged if p - 1 not in fs]               # the first motion of each block of flagged cuts

    def run_from(start: int, whole: bool):
        ctx = []
        for kind in ("tool", "spindle", "table"):
            last = next((r for r in reversed(records[:start]) if r.kind == kind), None)
            if last is not None:
                ctx.append(last)
        rows, _ = walk(station, ctx + list(records[start:]), robot, tools)
        acc, ended = np.zeros(3), whole
        for n in range(len(rows)):
            acc, kind = wrist_run_step(rows, n, acc, uw)
            if kind == "reset" and n > 0:
                ended = True
        return acc, ended
    for p in reversed(firsts):
        acc, ended = run_from(mv[p - 1] if p > 0 else mv[p], False)
        if ended:
            return acc
    return run_from(0, True)[0]


def transit_config_changes(station, records, robot, tools=None) -> List[int]:
    """Record indices of the non-cutting motions of a covered tool that change the arm or wrist configuration (or do
    not prove it kept): the validator refuses each (CONFIG_TEXT)."""
    if robot.dof != 6:
        return []
    rows, _ = walk(station, records, robot, tools)
    return [r["k"] for r in rows if r["prev"] is not None and not r["cut"] and r["covered"] and
            config_change(robot, rows[r["prev"]]["q"], r["q"])]


def key_of(rows, n) -> str:
    row = rows[n]
    p = rows[row["prev"]]
    return seg_key(row["kind"], p["q"], row["q"], p["e1"], row["e1"], row["pose"], row["tool"], row["table_deg"],
                   row["tcp"], row.get("cutter"))


def encl_key(rows, n, scene: str) -> str:
    """The key of a motion's enclosure-body result (every motion, cutting or not, the first one by its end alone)
    under `scene`, enclosure.verdict_digest of the station: a body, zone or clearance changed after the swept pass
    makes the result stale (until 2026-12-07 the key held the motion alone and a wall moved onto the robot passed)."""
    row = rows[n]
    p = rows[row["prev"]] if row["prev"] is not None else None
    # what else the swept pass casts this motion on: the table turn from the previous row (its table angle and yaw:
    # the part sweeps p["yaw"] -> row["yaw"]) and the TCP a linear move is solved under (until 2026-12-07 the previous
    # table angle was not in the key)
    sweep = seg_key("sweep", row.get("tcp"), None, None if p is None else p.get("yaw"), row.get("yaw"), None, "",
                    None if p is None else p.get("table_deg"))
    return seg_key("encl:" + row["kind"] + ":" + str(scene) + ":" + sweep, None if p is None else p["q"], row["q"],
                   None if p is None else p["e1"],
                   row["e1"], row["pose"], row["tool"], row["table_deg"])


def _motion_q(robot, rows, n, keep) -> Optional[np.ndarray]:
    """The joints the controller runs a motion on: its joint line, or a linear move's straight line (upright._leg
    samples, closed-form IK from its start, under the motion's TCP, else `keep`). None: no continuous solution (not
    proven)."""
    from .analytic_ik import solve_path
    row = rows[n]
    if row["prev"] is None:
        return row["q"][None]
    p = rows[row["prev"]]
    if row["kind"] == "movel" and row["pose"] is not None:
        robot.tcp_offset = row["tcp"] if row["tcp"] is not None else keep
        A = np.asarray(robot.tcp(p["q"]), float)
        B = np.asarray(row["pose"], float).reshape(4, 4)
        legs = _up._leg(A, B) if (np.linalg.norm(B - A) > 1e-12) else [B]
        Q, ok = solve_path(robot, legs, p["q"])
        Q = np.asarray(Q, float).reshape(-1, robot.dof)
        good = len(Q) and all(ok) and float(np.max(np.abs(Q[-1] - row["q"]))) < 1e-4 and float(np.max(
            np.abs(np.diff(np.vstack([p["q"][None], Q]), axis=0)))) <= math.radians(_up.ROUTE_JUMP_DEG)
        if not good:
            return None
        return np.vstack([p["q"][None], Q[:-1], row["q"][None]])
    return np.vstack([p["q"][None], row["q"][None]])


# ------------------------------------------------------------------ (d) the swept pass (the expansion's last step)
def swept_pass(station, records, robot, backend, tools=None, final_yaw: Optional[float] = None) -> dict:
    """Cast the backend's continuous check along every non-cutting motion of the final records (walk), replaying the
    scene as the records set it (the tool's collision bodies, the table angle), and write each result on its record
    ("swept": [key, contact]). A joint move is cast on its joint line, a linear move on the joints of its straight
    line (upright._leg samples, closed-form IK from its start). No continuous check or no continuous solution: no
    result (the gate refuses). Returns {"checked", "hits": [record index], "unproven": [record index]}."""
    from .analytic_ik import solve_path
    from .program import _swept_any
    out = {"checked": 0, "hits": [], "unproven": [], "encl_checked": 0, "encl_hits": [], "encl_unproven": []}
    rows, ctx = walk(station, records, robot, tools)
    has = backend is not None and hasattr(backend, "in_collision_swept")
    keep = np.asarray(robot.tcp_offset, float).copy()
    W = ctx.W
    mode = None
    placed = None
    # the enclosure bodies (studio.enclosure.BodyCheck): every motion, cutting or not, against each body's gap; the
    # checker is built again when the scene changes (tool mode, part placement)
    from . import enclosure as _encl
    est = _encl.settings(station) if _encl.present(station) else {"obstacles": []}
    scene = _encl.verdict_digest(station) if est["obstacles"] else ""
    bc, bc_for = None, None
    # the cutter each row's tool was planned with (planner.tool_scene; until 2026-12-07 every row was cast with the
    # last tool's cutter, so a short tool's scene passed a long tool's motions); the cell's scene put back after
    from .program import is_wire_tool
    scene_keep = backend.scene_now() if has and hasattr(backend, "tool_scene") else None

    def mount_row(row) -> bool:
        """Set the cutter of the row's tool (enclosure.mount_scene: no tool or a nozzle, no cutter; a wire tool, the
        bow saw's mode set below); False when it is not known exactly (the row gets no result)."""
        if scene_keep is None:
            return True
        t0 = ctx.tools.get(row["tool"]) if row["tool"] else None
        if t0 is not None and is_wire_tool(t0):
            return True
        return _encl.mount_scene(backend, row["tool"], spindle_tool=t0 is not None)
    # round 6: the cutter bodies of the tool each motion runs with (set_cutter as the expansion's mount() set them,
    # from the tool record's "cutter"); until now every motion was cast with the last tool's cutter
    can_cut = has and hasattr(backend, "set_cutter")
    cut0 = backend.cutter_state() if can_cut and hasattr(backend, "cutter_state") else None
    cut_now = ["unset"]

    def cutter_for(row):
        from .program import is_wire_tool
        t_ = ctx.tools.get(row["tool"]) if row["tool"] else None
        if t_ is not None and is_wire_tool(t_):
            return cut_now[0]                      # a wire runs on the bow saw: the spindle's cutter is switched off
        if t_ is None:
            return None
        c = row.get("cutter")
        try:
            if c is not None and not isinstance(c, dict):
                raise TypeError("cutter")
            ext = float(c["extension_mm"]) if c else float((station.tool_extensions or {}).get(str(row["tool"]), 0.0)
                                                           or 0.0)
            segs = tuple((float(a), float(b)) for a, b in (c["extension"] if c else ()))
            ovr = bool(c["length_override"]) if c else float(getattr(station, "tool_length", 0.0) or 0.0) > 0
        except (TypeError, ValueError, IndexError, KeyError):
            ext, segs, ovr = float("nan"), (), False
        return (str(row["tool"]), ext, segs, ovr)

    def cutters_agree(row) -> bool:
        """Orchestrator decision 2026-12-07 (audit item S2 of the merge): the cutter mounted from the planned scene
        (mount_row) is the one the tool record states (cutter_for); when they differ the row gets no result (the
        gate refuses), never a cast with either. A wire tool, or no recorded scene or cutter API: nothing to compare."""
        if scene_keep is None or not can_cut or not hasattr(backend, "cutter_state"):
            return True
        t_ = ctx.tools.get(row["tool"]) if row["tool"] else None
        if t_ is not None and is_wire_tool(t_):
            return True
        return backend.cutter_state() == cutter_for(row)
    try:
        for n, row in enumerate(rows):
            d = row["data"]
            d.pop("swept", None)
            d.pop("encl", None)
            if est["obstacles"] and has:
                t_ = ctx.tools.get(row["tool"]) if row["tool"] else None
                if t_ is not None and hasattr(backend, "set_tool_mode"):
                    from .program import is_wire_tool
                    m_ = "wire" if is_wire_tool(t_) else "spindle"
                    if m_ != mode:
                        backend.set_tool_mode(m_)
                        mode = m_
                if row["e1"] is None and getattr(station, "turntable", None) and hasattr(backend, "place_part"):
                    if placed != row["yaw"]:
                        backend.place_part(W, row["yaw"])
                        placed = row["yaw"]
                mounted = mount_row(row) and cutters_agree(row)
                # one checker per scene: mode, part placement, cutter, tool and TCP (BodyCheck.refresh also builds it
                # again on any change of the cell)
                key_ = (mode, placed, backend.cutter_state() if hasattr(backend, "cutter_state") else None,
                        row["tool"], None if row["tcp"] is None else np.asarray(row["tcp"], float).tobytes())
                if bc is None or bc_for != key_:
                    bc, bc_for = _encl.BodyCheck(backend, est), key_
                Qm = _motion_q(robot, rows, n, keep)
                robot.tcp_offset = keep
                if mounted and bc.refresh() and Qm is not None:
                    p_ = rows[row["prev"]] if row["prev"] is not None else row
                    E = np.linspace(p_["yaw"], row["yaw"], len(Qm))
                    hit = bc.contact(Qm, E)
                    out["encl_checked"] += 1
                    if hit:
                        out["encl_hits"].append(row["k"])
                    d["encl"] = [encl_key(rows, n, scene), bool(hit)]
                else:
                    out["encl_unproven"].append(row["k"])          # no result: the gate refuses (fail closed)
            if row["prev"] is None or row["cut"]:
                continue
            if not has:
                out["unproven"].append(row["k"])
                continue
            t_ = ctx.tools.get(row["tool"]) if row["tool"] else None
            if t_ is not None and hasattr(backend, "set_tool_mode"):
                from .program import is_wire_tool
                m_ = "wire" if is_wire_tool(t_) else "spindle"
                if m_ != mode:
                    backend.set_tool_mode(m_)
                    mode = m_
            if can_cut:
                want = cutter_for(row)
                # a wire tool keeps the cutter in force (cutter_for), which is the "unset" mark before any spindle
                # tool: nothing to read (until 2026-12-07 want[1] of "unset" raised TypeError and no wire plan posted)
                wire_row = t_ is not None and is_wire_tool(t_)
                if not wire_row and want is not None and not math.isfinite(want[1]):
                    out["unproven"].append(row["k"])          # a cutter record that does not read: no result
                    continue
                # with recorded scenes, mount_row below mounts the planned cutter: a set_cutter here would record
                # the record's cutter as planned for the tool (planner.set_cutter records every call), so a spindle
                # tool the plan recorded nothing for would read as known and be cast (finding 2026-12-07, rc)
                if scene_keep is None and want != cut_now[0]:
                    backend.set_cutter(*((t_,) + tuple(want[1:]) if want is not None else (None,)))
                    cut_now[0] = want
            if row["e1"] is None and getattr(station, "turntable", None) and hasattr(backend, "place_part"):
                if placed != row["yaw"]:
                    backend.place_part(W, row["yaw"])
                    placed = row["yaw"]
            if not mount_row(row) or not cutters_agree(row):
                out["unproven"].append(row["k"])
                continue
            p = rows[row["prev"]]
            ea = None if p["e1"] is None or row["e1"] is None else math.radians(p["e1"])
            eb = None if ea is None else math.radians(row["e1"])
            if row["kind"] == "movel" and row["pose"] is not None:
                robot.tcp_offset = row["tcp"] if row["tcp"] is not None else keep
                A = p["T"] if p["tcp_key"] == row["tcp_key"] and p["T"] is not None else np.asarray(robot.tcp(p["q"]), float)
                B = np.asarray(row["pose"], float).reshape(4, 4)
                legs = _up._leg(A, B) if (np.linalg.norm(B - A) > 1e-12) else [B]
                Q, ok = solve_path(robot, legs, p["q"])
                Q = np.asarray(Q, float).reshape(-1, robot.dof)
                good = len(Q) and all(ok) and float(np.max(np.abs(Q[-1] - row["q"]))) < 1e-4 and float(np.max(
                    np.abs(np.diff(np.vstack([p["q"][None], Q]), axis=0)))) <= math.radians(_up.ROUTE_JUMP_DEG)
                if not good:
                    out["unproven"].append(row["k"])
                    continue
                Q = np.vstack([p["q"][None], Q[:-1], row["q"][None]])
            else:
                Q = np.vstack([p["q"][None], row["q"][None]])
            E = None if ea is None else np.linspace(ea, eb, len(Q))
            hit = _swept_any(backend, Q, E, True)
            out["checked"] += 1
            if hit:
                out["hits"].append(row["k"])
            d["swept"] = [key_of(rows, n), hit]
    finally:
        robot.tcp_offset = keep
        if final_yaw is not None and placed is not None and placed != final_yaw:
            backend.place_part(W, final_yaw)        # the scene as the expansion left it
        if can_cut and cut_now[0] != "unset" and cut_now[0] != cut0:
            backend.set_cutter(*((ctx.tools.get(cut0[0]),) + tuple(cut0[1:]) if cut0 is not None else (None,)))
        if scene_keep is not None:
            backend.set_scene(scene_keep)
    return out


def wrist_window(station, robot):
    """The station's wrist turn window as the planner holds a step to it (program._plan_cl_wrist without a step's own
    value): link_planning "wrist_turn_limit", else the cell's WRIST_TURN_LIMITS entry, narrowed by the cable
    allowance (studio.cell_limits). (lo, hi, wrist_sum, text), or None when nothing narrows the robot's limits."""
    from . import cell_limits as _cl, posture as _po
    from .program import WRIST_TURN_LIMITS
    lp = getattr(station, "link_planning", None) or {}
    wcfg = _po.wrist_settings(lp.get("wrist_turn_limit", WRIST_TURN_LIMITS.get(str(getattr(station, "robot", ""))))
                              if isinstance(lp, dict) else None)
    return _window_of(station, robot, wcfg)


def _window_of(station, robot, wcfg):
    from . import cell_limits as _cl, posture as _po
    if robot.dof == 6:
        cab = _cl.cable_settings(getattr(station, "cable_allowance", None),
                                 has_table=bool(getattr(station, "turntable", None)))
        wcfg = _po.wrist_settings(_cl.wrist_limit_from_cables(cab, wcfg))
    if wcfg is None:
        return None
    lo, hi = _po.wrist_window(robot, wcfg)
    return lo, hi, _po.wrist_sum(wcfg), _po.wrist_text(wcfg)


def wrist_windows(station, robot, records=None) -> list:
    """Every wrist window that applies: the station's (wrist_window) and the window of each step that sets its own
    wrist_turn_limit (narrowed by the cable allowance as the planner does). The records do not say which step made
    them, so a motion must lie inside all of them (the narrowest applies). Round 8: per program, the one the stream's
    start record names (a narrow step of another program no longer refuses this one); a stream whose program is not
    named or not found is held to the steps of every program (fail closed)."""
    from . import posture as _po
    out = [w for w in [wrist_window(station, robot)] if w is not None]
    progs = list(getattr(station, "programs", None) or [])
    # round 9: exactly one start record names the program; none or several (a concatenated stream): every program
    starts = [r for r in (records or []) if r.kind == "start"]
    name = starts[0].data.get("name") if len(starts) == 1 else None
    mine = [p for p in progs if name is not None and getattr(p, "name", None) == name]
    for p in (mine if len(mine) == 1 else progs):
        for stp in getattr(p, "steps", []) or []:
            v = (getattr(stp, "params", None) or {}).get("wrist_turn_limit")
            if v is not None:
                w = _window_of(station, robot, _po.wrist_settings(v))
                if w is not None:
                    out.append(w)
    return out


CUT_RUN_WARN_DEG = 360.0    # owner 2026-12-06 ("window + warning"): a cutting run turning the wrist more warns


def cut_run_twists(station, records, robot=None, tools=None, over_deg: float = CUT_RUN_WARN_DEG) -> List[dict]:
    """The continuous spindle-on periods whose wrist turn, summed as the twist run rule sums it (wrist_step: axes 4,
    6 and 4 + 6), is over `over_deg`: [{"first", "last" (record indices), "deg"}]. A period is every motion with the
    spindle on (the spindle records), cutting or not (round 9: air moves between cuts, a 0 deg joint move, broke the
    run, so 178 + 356 + 178 deg warned nothing); it ends at a spindle stop and at a tool or TCP change. Owner
    2026-12-06: such a period posts with a warning (typed issue, setup sheet line, program header); it never refuses
    on its own; the wrist window stays the hard limit on every record."""
    if robot is None:
        from .program import load_robot
        robot = load_robot(station.robot)
    if robot.dof != 6:
        return []
    rows, ctx = walk(station, records, robot, tools, need_tcp=False)
    rd = ctx.uw["rundown_s"]

    def on(row) -> bool:
        # round 10: running until stopped and run down, as the validator reads it (a stop, a 0 s dwell and a 0 deg
        # move between two 200 deg runs broke the period and silenced the warning)
        return bool(row["spindle"]) or not (rd is not None and row["waited"] + 1e-9 >= rd)
    out, n = [], 0
    while n < len(rows):
        if not on(rows[n]) or rows[n]["prev"] is None:
            n += 1
            continue
        m, acc = n, np.zeros(3)
        while m < len(rows) and on(rows[m]) and rows[m]["prev"] is not None and \
                rows[m]["tool"] == rows[n]["tool"] and rows[m]["tcp_key"] == rows[n]["tcp_key"]:
            acc = acc + wrist_step(rows[rows[m]["prev"]]["q"], rows[m]["q"])
            m += 1
        if float(np.max(acc)) > over_deg:
            out.append({"first": rows[n]["k"], "last": rows[m - 1]["k"], "deg": float(np.max(acc))})
        n = max(m, n + 1)
    return out


def cut_run_text(w: dict) -> str:
    return ("WARNING: the cutting run of records {} to {} turns the wrist {:.1f} deg in total (over {:g} deg; the "
            "wrist window holds every record): check the dress pack on this run".format(
                w["first"], w["last"], w["deg"], CUT_RUN_WARN_DEG))


EXEMPT_KINDS = ("movej", "movel", "comment", "start", "end", "speed")


def tooled_stream(records, robot, station=None, robot_given: bool = True, io_in_post: bool = False) -> bool:
    """The calibration exemption stated (round 8, an allowlist): a stream is exempt from the tool rules (read with the
    flange; the upright rule and the wrist run not applied) only when it is made solely of EXEMPT_KINDS records, the
    station has no tool length override (tool_length 0) and no end effector, the robot carries no TCP
    (robot.tcp_offset the identity) and the caller gave the robot model (a robot loaded here never exempts). Any
    other record kind (tool, tool_change, spindle or wire in any state, io_set, io_map, call, gripper, table, water,
    air, extruder, a template) makes it tooled, and every motion then needs a tool record with a TCP before it (round 7
    listed the kinds that make it tooled; every kind it did not list passed). Round 8 (orchestrator): a pause or a
    dwell with a valid time (a finite number, not a bool; a dwell at 0 s or more, a pause also negative: the
    operator's stop) is allowed too: it adds no tool and turns nothing on; any other pause or dwell makes it tooled.
    Round 9: also tooled when the post is written with cell I/O (`io_in_post`: the writer's io option) or the station
    has cell I/O, a spindle preset, tool extensions or a wire load, and when any motion is flagged as a cut."""
    if not robot_given or io_in_post:
        return True
    if station is not None and (getattr(station, "cell_io", "") or getattr(station, "spindle", None) not in (None, "") or
                                getattr(station, "tool_extensions", None) or getattr(station, "wire_load", None)):
        return True
    if not np.allclose(np.asarray(getattr(robot, "tcp_offset", np.eye(4)), float), np.eye(4), atol=1e-12):
        return True
    if station is not None:
        try:
            if float(getattr(station, "tool_length", 0.0) or 0.0) != 0.0:
                return True
        except (TypeError, ValueError):
            return True
        if getattr(station, "end_effector", None):
            return True
    def timed_ok(r) -> bool:
        s = strict_num(r.data.get("seconds"))          # round 10: 10**400 crashed here (OverflowError)
        return math.isfinite(s) and (s >= 0.0 or r.kind == "pause")
    return any((r.kind not in EXEMPT_KINDS and not (r.kind in ("pause", "dwell") and timed_ok(r))) or
               (r.kind in ("movej", "movel") and r.data.get("cut")) for r in records)


# ------------------------------------------------------------------ the validator
def validate(station, records, robot=None, tools=None, require_swept: bool = True,
             allow_contact: bool = False, io_in_post: bool = False) -> Optional[Tuple[str, bool]]:
    """The gate's authority (module text): (refusal text, soft) for the first record that breaks a rule, else None.
    The station's tool-direction limits hold for every tool-axis check (upright.limits_of).
    `io_in_post`: the post is written with cell I/O of its own (the writer's io option): never an exempt stream."""
    robot_given = robot is not None
    if robot is None:
        from .program import load_robot
        robot = load_robot(station.robot)
    with _up.limits_of(station):
        return _validate(station, records, robot, tools, require_swept, allow_contact, robot_given, io_in_post)


def _validate(station, records, robot, tools, require_swept: bool, allow_contact: bool, robot_given: bool = True,
              io_in_post: bool = False) -> Optional[Tuple[str, bool]]:
    from .link_limits import travel_over
    rows, ctx = walk(station, records, robot, tools)
    dof = robot.dof
    lo_q, hi_q = np.asarray(robot.lower, float), np.asarray(robot.upper, float)
    tr = ctx.lim["travel"]
    uw = ctx.uw

    def no(n, text, soft=False):
        return ("not posted: record {} ({}): {}".format(rows[n]["k"], rows[n]["kind"], text), soft)

    def run_down(row) -> bool:
        return uw["rundown_s"] is not None and bool(row["waited"] + 1e-9 >= uw["rundown_s"])

    def running(row) -> bool:
        """Round 6: the spindle counts as running until it is stopped AND its run-down has been waited (a stop with
        a 0 s dwell, or with the run-down not entered, still turns)."""
        return bool(row["spindle"]) or not run_down(row)

    # round 6, the records themselves (fail closed): a motion kind the walk does not read, a table angle or a dwell
    # that is not a finite number anywhere in the stream (one after the last motion too)
    tooled = tooled_stream(records, robot, station, robot_given, io_in_post)
    # round 7: the run-down time, when entered, is a finite time over 0 s (0 s let a 255 deg axis 1 swing and an unwind
    # run with no wait; a negative or NaN value read as not entered)
    uwd = getattr(station, "unwind", None)
    if isinstance(uwd, dict) and "spindle_rundown_s" in uwd:
        r_ = uwd.get("spindle_rundown_s")
        if isinstance(r_, (bool, np.bool_)) or not isinstance(r_, (int, float, np.integer, np.floating)) or \
                not math.isfinite(float(r_)) or float(r_) <= 0.0:
            return ("not posted: Station.unwind spindle_rundown_s = {!r} is not a run-down time (a finite time over "
                    "0 s, entered for the cell)".format(r_), False)
    for k, r in enumerate(records):
        if str(r.kind).startswith("move") and r.kind not in ("movej", "movel"):
            return ("not posted: record {} ({}): a motion the post validator does not read (fail closed)".format(
                k, r.kind), False)
        if r.kind == "pause" and not math.isfinite(strict_num(r.data.get("seconds"))):
            # a pause's time is a finite number (a negative one is the operator's stop); round 8 refused a bool only
            return ("not posted: record {} (pause): a pause of {!r} s is not a time".format(k, r.data.get("seconds")),
                    False)
        if r.kind in ("table", "dwell"):
            # a number, never a bool, text, None or a list (round 8: True counted as 1 s; round 9: None, "" and []
            # counted as 0 s); a table record without an angle keeps 0 deg as before
            x = strict_num(r.data.get("deg", 0.0) if r.kind == "table" else r.data.get("seconds"))
            if not math.isfinite(x) or (r.kind == "dwell" and x < 0):
                return ("not posted: record {} ({}): {} {} is not a finite {}".format(
                    k, r.kind, "a table angle of" if r.kind == "table" else "a dwell of",
                    r.data.get("deg" if r.kind == "table" else "seconds"),
                    "angle" if r.kind == "table" else "time"), False)
    e1_given = [row["e1"] is not None for row in rows]
    wins = wrist_windows(station, robot, records)

    # every motion: finite, inside the axis limits (cutting or not), E1 inside its limits when given
    for n, row in enumerate(rows):
        q = row["q"]
        if tooled and row["tcp"] is None:
            # round 6: without a tool record and its TCP no rule can be proven (the upright rule, the wrist run and
            # the configuration were all skipped: a J5 flip and 255 deg spins passed with the spindle on)
            return no(n, "no tool record with a TCP before this motion (fail closed)")
        if e1_given[n] != e1_given[0]:
            return no(n, "E1 given on some motions and not on others (fail closed)")
        if len(q) != dof or not np.all(np.isfinite(q)):
            return no(n, "joints not finite or not {} axes".format(dof))
        if np.any(q < lo_q - 1e-9) or np.any(q > hi_q + 1e-9):
            j = int(np.argmax(np.maximum(lo_q - q, q - hi_q)))
            return no(n, "axis {} at {:.1f} deg, outside its limits".format(j + 1, math.degrees(float(q[j]))))
        for win in wins:
            # every motion record inside every wrist window that applies, reached or not, cutting or not, whatever
            # the post allows (round 6: cutting records only; round 7: every motion, the narrowest window; this also
            # bounds the twist a chain of short real cuts can wind)
            from .posture import outside_window
            if bool(outside_window(q[None], win[0], win[1], win[2])[0]):
                return no(n, "a {} record outside the {} (q4 + q6 = {:.1f} deg)".format(
                    "cutting" if row["data"].get("cut") else "motion", win[3],
                    math.degrees(float(q[3] + q[5])) if len(q) == 6 else float("nan")))
        if row["e1"] is not None and (not math.isfinite(row["e1"]) or (ctx.e1_lim is not None and not (
                ctx.e1_lim[0] - 1e-9 <= row["e1"] <= ctx.e1_lim[1] + 1e-9))):
            return no(n, "E1 at {} deg, outside its limits".format(row["e1"]))
        for kind, x in row["events"]:
            if kind == "dwell" and (not math.isfinite(x) or x < 0):
                return no(n, "a dwell of {} s before it (not a finite time)".format(x))

    # the external axes the records declare or drive: the cones, zones and bodies hold with E1 alone carrying the part
    from . import enclosure as _encl
    if _encl.present(station):
        why = _encl.records_axes_problem(records)
        if why:
            return ("not posted: the cell's enclosure and tool-direction limits: " + why, False)
        # the cones in force must share a direction (upright.common_direction); until 2026-12-07 a program with no
        # covered tool motion passed here under disjoint cones
        d_, why = _up.common_direction(_up.active())
        if d_ is None:
            return ("not posted: " + why, False)

    # (a) the tool-upright rule and the cell's cones on every non-cutting motion of a covered tool
    bad = _upright_bad(robot, rows, ctx)
    if bad is not None:
        return bad

    # (e) the cell's zones on the controller's tool model and (f) its enclosure bodies, on the records as posted
    if _encl.present(station):
        est = _encl.settings(station)
        scene = _encl.verdict_digest(station) if est["obstacles"] else ""
        if est["zones"]:
            zv = [r for r in _encl.check_zones(robot, records, est) if r["state"] == "violation"]
            if zv:
                return ("not posted: {} posted motion(s) enter a zone or are not proven clear of it, first: {}".format(
                    len(zv), _encl.record_text(zv[0])), False)
        if est["obstacles"]:
            for n, row in enumerate(rows):
                en = row["data"].get("encl")
                if not (isinstance(en, (list, tuple)) and len(en) == 2 and en[0] == encl_key(rows, n, scene)):
                    return no(n, "no enclosure-body check of this motion as posted (the swept pass with the cell's "
                                 "collision checks; fail closed)")
                if en[1]:
                    return no(n, "this motion comes nearer an enclosure body than its clearance (or is not proven "
                                 "clear of it)")

    # (b), (c): the runs of non-cutting motions
    acc = np.zeros(3)          # deg: axes 4, 6 and 4 + 6 (the twist), summed over the run
    j1 = 0.0                   # deg: axis 1 summed over the run with the spindle on
    for n, row in enumerate(rows):
        # the wrist travel of the run: wrist_run_step, the one rule the planner uses too (program.unwind_route)
        acc, kind = wrist_run_step(rows, n, acc, uw)
        if row["prev"] is None:
            j1 = 0.0
            continue
        p = rows[row["prev"]]
        qa, qb = p["q"], row["q"]
        if tr is not None:
            # every motion after the first, cutting or not (round 6: a 260 deg spin hid inside a cut record)
            j = travel_over(qa, qb, tr)
            if j is not None:
                return no(n, "turns axis {} by {:.1f} deg, over the link travel {:.1f} deg".format(
                    j + 1, math.degrees(abs(float(qb[j] - qa[j]))), math.degrees(float(tr[j]))))
        if row["cut"] and len(qb) == 6 and row["covered"]:
            # round 6: a cutting move is held to the configuration and to the twist limit per move too (a J5 flip
            # and a 260 deg axis 6 spin inside a 13 mm cut record passed every rule)
            if config_change(robot, qa, qb):
                return no(n, "a cutting move changes the arm or wrist configuration (or the configuration is not "
                             "proven kept): " + CONFIG_TEXT)
            tw = float(np.max(wrist_step(qa, qb)))
            if tw >= UNWIND_DEG - 1e-9:
                return no(n, "a cutting move turns the wrist {:.1f} deg (at or over {:g} deg)".format(tw, UNWIND_DEG))
        if kind == "reset":
            j1 = 0.0
            continue
        if not running(row):
            j1 = 0.0                       # the spindle stopped and run down: a new spindle-on stretch starts at 0
        if kind == "skip":
            continue
        if config_change(robot, qa, qb):
            # owner 2026-12-06 (home in the work configuration): a program runs in one arm configuration; no
            # configuration change in any non-cutting transit, spindle on or off, at the unwind pose or not
            return no(n, CONFIG_TEXT)
        if kind == "unwind_turn":
            # a single-axis wrist turn at the unwind pose: the controlled unwind, spindle stopped and run down
            if row["spindle"]:
                return no(n, "an unwind turn with the spindle running")
            if not run_down(row):
                return no(n, "an unwind turn before the spindle run-down time ({}) has passed".format(
                    "not entered" if uw["rundown_s"] is None else "{:g} s".format(uw["rundown_s"])))
            continue
        dd = np.degrees(qb - qa)
        turn = float(np.max(acc))
        if running(row):
            j1 += abs(float(dd[0]))
            if tr is not None and j1 > math.degrees(float(tr[0])) + 1e-9:
                return no(n, "with the spindle running the non-cutting moves since the last cut turn axis 1 by "
                             "{:.1f} deg, over its link travel {:.1f} deg".format(j1, math.degrees(float(tr[0]))))
            if turn >= UNWIND_DEG - 1e-9:
                # soft only where the spindle is stopped and the run-down cannot be proven because the unwind
                # fields are not entered (a machine post is refused then; simulation only as before)
                return no(n, "with the spindle running the non-cutting moves since the last cut turn the wrist "
                             "{:.1f} deg (at or over {:g} deg)".format(turn, UNWIND_DEG),
                          bool(uw["missing"]) and not row["spindle"] and uw["rundown_s"] is None)
        elif turn >= UNWIND_DEG - 1e-9:
            # round 6: 180 deg reached is refused here too, as the planner reads it (program.unwind_route: an unwind
            # at UNWIND_DEG); until now exactly 180.0 deg passed with the spindle stopped
            return no(n, "the non-cutting moves since the last cut unwind the wrist {:.1f} deg (at or over {:g} deg) "
                         "away from the unwind pose; an unwind runs only as single-axis turns at the unwind pose with "
                         "the spindle stopped and run down".format(turn, UNWIND_DEG), bool(uw["missing"]))

    # (d) the swept result of every non-cutting motion
    if require_swept:
        for n, row in enumerate(rows):
            if row["cut"] or row["prev"] is None:
                continue
            sw = row["data"].get("swept")
            if not (isinstance(sw, (list, tuple)) and len(sw) == 2 and sw[0] == key_of(rows, n)):
                return no(n, "no swept collision check of this non-cutting motion as posted (fail closed)")
            if sw[1] and not allow_contact:
                return no(n, "the swept collision check of this non-cutting motion found a contact")
    return None


def _upright_bad(robot, rows, ctx) -> Optional[Tuple[str, bool]]:
    """(a): the first non-cutting motion of a covered tool not proven at or below horizontal (approach and retract of
    a derived cut exempt as upright._classify reads them, at one table angle)."""
    if not rows:
        return None
    keep = np.asarray(robot.tcp_offset, float).copy()
    try:
        T = np.array([r["T"] if r["pose"] is None else np.asarray(r["pose"], float).reshape(4, 4) for r in rows])
        cr = []
        for n, r in enumerate(rows):
            # a linear move off the previous motion's table angle is not a straight approach or retract (its kind is
            # read as a joint move by _classify): its exemption ends there
            p = rows[r["prev"]] if r["prev"] is not None else None
            same = p is None or (p["e1"] == r["e1"] and p["table_deg"] == r["table_deg"])
            kind = r["kind"] if same else "movej"
            Rp = None if r["pose"] is None else T[n][:3, :3]
            cr.append((r["k"], kind, r["cut"], r["q"], Rp, r["tcp"], r["covered"], T[n]))
        aps = []
        for r in rows:
            a = _up._num(r["data"].get("approach_mm"))
            aps.append(a if a is not None and a in ctx.approaches else ctx.station_ap)
        inh, reo = _up._classify(cr, T, aps)
        cones = _up.active()

        def into_cut(n) -> bool:
            """Row n is the turn in place before an approach chain: it ends at the cut's orientation (exempt)."""
            return n + 1 < len(rows) and bool(inh[n + 1]) and _up._rot_close(T[n][:3, :3], T[n + 1][:3, :3])

        def what(c, a):
            if c.is_rule:
                return "{:.1f} deg from straight down".format(a)
            return "{:.1f} deg from the axis of {} (limit {:g} deg)".format(a, c.name, c.limit_deg)
        for n, r in enumerate(rows):
            if not r["covered"] or r["cut"] or inh[n]:
                continue
            robot.tcp_offset = r["tcp"]
            Re = np.asarray(robot.tcp(r["q"]), float)[:3, :3]
            Ra = None if r["prev"] is None else np.asarray(robot.tcp(rows[r["prev"]]["q"]), float)[:3, :3]
            for c in cones:
                ax = _up._ax(c)
                a_end = float(_up.angles_deg(Re, ax))
                if r["pose"] is not None:
                    a_end = max(a_end, float(_up.angles_deg(T[n][:3, :3], ax)))
                if r["prev"] is None:
                    if _up.over(a_end, c.limit_deg):
                        return ("not posted: record {} ({}): the tool axis points {}".format(
                            r["k"], r["kind"], what(c, a_end)), False)
                    continue
                if reo[n]:
                    a = _up.linear_move_max(Ra, T[n][:3, :3], ax)
                    if a > max(float(_up.angles_deg(Ra, ax)), float(_up.angles_deg(T[n][:3, :3], ax))) + _up.TOL_DEG:
                        return ("not posted: record {} ({}): a turn in place at the approach distance turns the tool "
                                "{}, further than its ends".format(r["k"], r["kind"], what(c, a)), False)
                    # its end: the cut's orientation only when an approach into a cut follows; else (the turn after
                    # a retract) it ends inside every limit (until 2026-12-07 a last turn to 110 deg passed)
                    if not into_cut(n) and _up.over(a_end, c.limit_deg):
                        return ("not posted: record {} ({}): a turn in place after a retract ends with the tool axis "
                                "{}".format(r["k"], r["kind"], what(c, a_end)), False)
                    free = _up.reo_free_end(reo[n], float(_up.angles_deg(Ra, ax)),
                                            float(_up.angles_deg(T[n][:3, :3], ax)))
                    if free is not None and _up.over(free, c.limit_deg):
                        # round 6 (tool-upright, owner rule): the transit end of the turn at or below horizontal (inside
                        # every cone); only the cut's end may keep the cut's orientation
                        return ("not posted: record {} ({}): a turn in place at the approach distance leaves the tool "
                                "{} at its transit end".format(r["k"], r["kind"],
                                                               what(c, free) + (" (above horizontal)" if c.is_rule
                                                                                else "")), False)
                    continue
                if r["kind"] == "movel" and r["pose"] is not None:
                    a = max(a_end, _up.linear_move_max(Ra, T[n][:3, :3], ax))
                    if _up.over(a, c.limit_deg):
                        return ("not posted: record {} (movel): the tool axis would point {} on a non-cutting "
                                "move".format(r["k"], what(c, a) + (" (above horizontal)" if c.is_rule else "")),
                                False)
            if r["prev"] is None or reo[n] or (r["kind"] == "movel" and r["pose"] is not None):
                continue
            bad, worst, _ = _up.joint_moves(robot, rows[r["prev"]]["q"][None], r["q"][None])
            if bad[0]:
                return ("not posted: record {} ({}): a non-cutting joint move is not proven to keep the tool at or "
                        "below horizontal (largest {:.1f} deg seen)".format(r["k"], r["kind"], float(worst[0])), False)
    finally:
        robot.tcp_offset = keep
    return None
