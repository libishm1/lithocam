# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Tool changes of a station (owner plan 2026-12-02, outputs/2026-12-02/TOOL_CHANGE_PLAN.md items 1 to 5).

The station field `tool_change` holds job data, never defaults:

    {"mode": "manual",                       # the only mode accepted now; "automatic" is refused (no changer yet)
     "change_pose": {"joints": [deg x 6]} or {"target": "<station target name>"} or "home" (the robot's HOME),
     "measure": "manual",                    # the operator measures the stickout (gauge or touch-off)
     "length_tolerance_mm": 0.5,             # the measured stickout may differ this much from the tool file's
     "time_s": 120,                          # seconds per change, for the time report (optional; EXAMPLE until timed)
     "note": "EXAMPLE ..."}                  # free text, e.g. what is an example value

At each set_tool step that changes the mounted tool (studio.program): the drives go off, a link from the last pose
to the change pose (link planner, the stone left at that moment guarded), an operator stop, the tool data (TCP, load),
then the length prompt (post record `tool_length`): the posted program asks for the measured stickout, stops while it
is outside the tolerance and updates the controller's TCP along the tool axis from it. The move into the next step
is the next step's own transition (planned by the link planner when the straight joint move is not clear).

Codes (docs/ERRORS.md section 4): TOOLCHANGE_SETTINGS_INVALID, TOOLCHANGE_MODE_NOT_SUPPORTED,
TOOLCHANGE_MISSING_TOOL_DATA, TOOLCHANGE_POSE_UNREACHABLE, TOOLCHANGE_LINK_REFUSED, TOOLCHANGE_LENGTH_OUT_OF_TOLERANCE
(posted program, at run time), TOOLCHANGE_COUNT (info).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MODES_SUPPORTED = ("manual",)
MODES_KNOWN = ("manual", "automatic")
MEASURES_SUPPORTED = ("manual",)
KEYS = ("mode", "change_pose", "measure", "length_tolerance_mm", "time_s", "note")
LENGTH_CODE = "TOOLCHANGE_LENGTH_OUT_OF_TOLERANCE"     # the text the posted programs print when they stop


def settings(tc) -> Tuple[Optional[Dict[str, object]], List[Tuple[str, str]]]:
    """(the checked settings or None, [(code, text)]) of a station's `tool_change` field. None field: (None, [])."""
    if tc is None:
        return None, []
    if not isinstance(tc, dict):
        return None, [("TOOLCHANGE_SETTINGS_INVALID", "tool_change must be an object, got {!r}".format(tc))]
    errs: List[Tuple[str, str]] = []
    extra = sorted(set(tc) - set(KEYS))
    if extra:
        errs.append(("TOOLCHANGE_SETTINGS_INVALID", "tool_change: unknown key(s) {}".format(extra)))
    mode = tc.get("mode")
    if mode not in MODES_KNOWN:
        errs.append(("TOOLCHANGE_SETTINGS_INVALID", "tool_change.mode must be one of {} (got {!r})".format(
            MODES_KNOWN, mode)))
    elif mode not in MODES_SUPPORTED:
        errs.append(("TOOLCHANGE_MODE_NOT_SUPPORTED", "tool_change.mode {!r} is not supported yet: the cell has no "
                     "tool changer model (rack, dock and undock motions, presence checks); use \"manual\"".format(mode)))
    meas = tc.get("measure")
    if meas not in MEASURES_SUPPORTED:
        errs.append(("TOOLCHANGE_SETTINGS_INVALID", "tool_change.measure must be one of {} (got {!r}); a tool setter "
                     "is not supported yet".format(MEASURES_SUPPORTED, meas)))
    cp = tc.get("change_pose")
    if not (cp == "home" or (isinstance(cp, dict) and (("joints" in cp) != ("target" in cp)))):
        errs.append(("TOOLCHANGE_SETTINGS_INVALID", "tool_change.change_pose must be \"home\", {{\"joints\": [deg, "
                     "...]}} or {{\"target\": name}} (got {!r})".format(cp)))
    tol = tc.get("length_tolerance_mm")
    if meas == "manual" and not (isinstance(tol, (int, float)) and math.isfinite(tol) and tol > 0):
        errs.append(("TOOLCHANGE_SETTINGS_INVALID", "tool_change.length_tolerance_mm must be a number over 0 (job "
                     "data: how far the measured stickout may differ from the tool file), got {!r}".format(tol)))
    ts = tc.get("time_s")
    if ts is not None and not (isinstance(ts, (int, float)) and math.isfinite(ts) and ts >= 0):
        errs.append(("TOOLCHANGE_SETTINGS_INVALID", "tool_change.time_s must be a number of seconds >= 0 or absent "
                     "(got {!r})".format(ts)))
    if errs:
        return None, errs
    return dict(tc), []


def change_joints(cfg: Dict[str, object], station, robot, home: Dict[str, Sequence[float]]
                  ) -> Tuple[Optional[np.ndarray], str]:
    """(joints in radians of the change pose, "") or (None, why): a named target that does not exist, a joint count
    that does not match the robot, joints outside the robot's limits."""
    cp = cfg["change_pose"]
    if cp == "home":
        h = home.get(str(getattr(station, "robot", "")))
        if h is None:
            return None, "the robot {} has no home pose".format(getattr(station, "robot", ""))
        q = np.asarray(h, dtype=float)
        src = "home"
    elif "target" in cp:
        t = station.target(str(cp["target"]))
        if t is None:
            return None, "change pose target '{}' does not exist in the station".format(cp["target"])
        q = np.radians(np.asarray(t["joints"], dtype=float))
        src = "target '{}'".format(cp["target"])
    else:
        q = np.radians(np.asarray(cp["joints"], dtype=float))
        src = "joints"
    if q.shape != (robot.dof,):
        return None, "change pose ({}) has {} joints, the robot {}".format(src, q.size, robot.dof)
    lo, hi = np.asarray(robot.lower, float), np.asarray(robot.upper, float)
    out = np.nonzero((q < lo - 1e-9) | (q > hi + 1e-9))[0]
    if len(out):
        return None, "change pose ({}) is outside the joint limits at axis {}".format(
            src, ", ".join(str(int(j) + 1) for j in out))
    return q, ""


def missing_tool_data(tool, payload: Dict[str, object], is_wire: bool) -> List[str]:
    """What a manual change needs from the tool file and the load data and does not have: the stickout (the nominal
    length the measured one is checked against; the planner's fallback from the flute length is a guess, not tool
    data), the mass and the centre of gravity of the load."""
    miss = []
    if not is_wire and not float(getattr(tool, "stickout", 0.0) or 0.0) > 0:
        miss.append("stickout (tool file column 'stickout')")
    m = payload.get("mass")
    if m is None or not float(m) > 0:
        miss.append("mass (spindle preset mass_kg, tool library mass_kg / holder_mass_kg)" if not is_wire else
                    "mass of the bow saw carrying the wire (Station.wire_load)")
    elif payload.get("cog") is None:
        miss.append("centre of gravity")
    return miss


def tool_axis(tcp_of, nominal_mm: float) -> np.ndarray:
    """Unit vector in the flange frame along which the TCP moves when the stickout grows (from the spindle model's
    TCP at the nominal stickout and 1 mm more): `tcp_of(stickout_mm)` -> 4x4 in metres."""
    a = np.asarray(tcp_of(nominal_mm + 1.0), float)[:3, 3] - np.asarray(tcp_of(nominal_mm), float)[:3, 3]
    n = float(np.linalg.norm(a))
    return a / n if n > 0 else np.array([0.0, 0.0, 1.0])


def job_summary(per_program: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Tool changes over a job from the programs' Expansion.stats["tool_changes"] in run order: a program's first
    mount is a change when the tool before it (the last of the program before) differs. Seconds only when every
    change has a stated time."""
    changes, last, tools, secs = 0, None, [], 0.0
    per = None
    for s in per_program:
        if not s:
            continue
        seq = list(s.get("sequence") or [])
        for t in seq:
            if last is not None and t != last:
                changes += 1
            last = t
            if t not in tools:
                tools.append(t)
        per = s.get("time_per_change_s", per)
    if per is not None:
        secs = changes * float(per)
    return {"changes": changes, "tools": tools, "distinct_tools": len(tools),
            "time_s": secs if per is not None else None}


# ------------------------------------------------------------------ the measured length on joint motions (gap of b9788ea)
# The posted program moves the controller TCP to the measured length, but the joint moves (PTP / MoveAbsJ: links,
# approaches, retracts, the move to the change pose) are planned at the nominal length: there the real tip can stand
# up to length_tolerance_mm further along the tool axis. With a tool change set, every guard check of a joint motion
# (the cutter and stone guards: statue_ops.CutterGuard, stock_guard.StockGuard, statue_ops.RoughStoneGuard) is made
# at the nominal TCP and again with the TCP moved by the tolerance along the tool axis (+z of the TCP frame, the
# direction the tip moves when the stickout grows); a contact in either pose is a contact. Cutting moves are not
# touched (the measured TCP runs them). The Tesseract cell's cutter bodies stay at the nominal length.


def joint_check_extension_mm(station) -> float:
    """The extension (mm) the joint-motion checks add at the tool tip: the station's tool_change.length_tolerance_mm
    when the settings are valid, else 0.0 (no tool change: nothing changes; invalid settings: already an error)."""
    cfg, errs = settings(getattr(station, "tool_change", None))
    if cfg is None or errs:
        return 0.0
    return float(cfg["length_tolerance_mm"])


def _is_guard(g) -> bool:
    return g is not None and callable(getattr(type(g), "hits", None)) and \
        callable(getattr(type(g), "joint_moves_hit", None))


def guard_chain(g) -> list:
    """The guards in a backend stack (each one's .inner), outermost first."""
    out, seen = [], set()
    while _is_guard(g) and id(g) not in seen:
        seen.add(id(g))
        if not isinstance(g, LengthToleranceGuard):
            out.append(g)
        g = g.__dict__.get("inner")
    return out


class _ShiftedTcp:
    """Context: robot.tcp_offset moved by `mm` along its own +z (the tool axis, away from the spindle)."""

    def __init__(self, robot, mm: float):
        self.robot, self.mm = robot, float(mm)

    def __enter__(self):
        self.keep = self.robot.tcp_offset
        T = np.eye(4)
        T[2, 3] = self.mm / 1000.0
        self.robot.tcp_offset = np.asarray(self.keep, float) @ T
        return self

    def __exit__(self, *a):
        self.robot.tcp_offset = self.keep
        return False


def moves_hit_extended(g, robot, mm: float, QA, QB, EA, EB) -> np.ndarray:
    """bool per joint motion QA[k] -> QB[k]: a guard in the stack `g` meets the part or the stone with the TCP moved
    `mm` along the tool axis (the nominal check is the caller's)."""
    out = np.zeros(len(QA), bool)
    if mm <= 0 or not len(QA):
        return out
    with _ShiftedTcp(robot, mm):
        for g_ in guard_chain(g):
            out |= np.asarray(g_.joint_moves_hit(QA, QB, EA, EB), bool)
    return out


class LengthToleranceGuard:
    """A link-planner backend around a guard stack: every check the nominal stack makes, plus the guards' cutter and
    stone checks with the TCP moved `mm` along the tool axis (joint_check_extension_mm). Everything else (ik,
    place_part, the cell, the arm checks) is the inner stack's."""

    def __init__(self, inner, robot, mm: float):
        self.__dict__["inner"] = inner
        self.__dict__["robot"] = robot
        self.__dict__["mm"] = float(mm)

    def __getattr__(self, name):
        if name.startswith("in_collision"):       # a batch check this wrapper lacks would skip its extension (O96)
            raise AttributeError(name)
        return getattr(self.__dict__["inner"], name)

    def __setattr__(self, name, value):
        setattr(self.__dict__["inner"], name, value)

    @staticmethod
    def _angle(g, e1):
        f = getattr(g, "_angle_now", None)
        return (f() if f is not None else 0.0) if e1 is None else float(e1)

    def _hits_ext(self, Q, E=None) -> np.ndarray:
        Q = np.asarray(Q, float).reshape(-1, self.robot.dof)
        out = np.zeros(len(Q), bool)
        if not len(Q):
            return out
        with _ShiftedTcp(self.robot, self.mm):
            for g in guard_chain(self.inner):
                E_ = np.broadcast_to(np.asarray(self._angle(g, None) if E is None else E, float), (len(Q),))
                out |= np.asarray(g.hits(Q, E_), bool)
        return out

    def _swept_ext(self, qa, qb, ea, eb) -> bool:
        g0 = guard_chain(self.inner)
        if not g0:
            return False
        ea_ = self._angle(g0[0], ea)
        eb_ = ea_ if eb is None else float(eb)
        return bool(moves_hit_extended(self.inner, self.robot, self.mm, [qa], [qb], [ea_], [eb_])[0])

    def in_collision(self, q, e1=None) -> bool:
        return bool(self.inner.in_collision(q, e1)) or bool(self._hits_ext([q], e1)[0])

    def in_collision_many(self, Q, e1=None, *a, **k) -> np.ndarray:
        Q = np.asarray(Q, float).reshape(-1, self.robot.dof)
        E = None if e1 is None else np.broadcast_to(np.asarray(e1, float), (len(Q),))
        f = getattr(self.inner, "in_collision_many", None)
        if f is not None:
            base = np.array(f(Q, e1, *a, **k), bool)
        else:
            base = np.array([self.inner.in_collision(q, None if E is None else E[j]) for j, q in enumerate(Q)], bool)
        rest = np.nonzero(~base)[0]
        if len(rest):
            base[rest] = self._hits_ext(Q[rest], None if E is None else E[rest])
        return base

    def in_collision_swept(self, qa, qb, ea=None, eb=None) -> bool:
        return bool(self.inner.in_collision_swept(qa, qb, ea, eb)) or self._swept_ext(qa, qb, ea, eb)

    def in_collision_swept_many(self, A, B) -> np.ndarray:
        return np.array([self.in_collision_swept(a, b) for a, b in zip(A, B)], bool)

    def extra_swept(self, qa, qb, ea=None, eb=None) -> bool:
        f = getattr(self.inner, "extra_swept", None)
        return (bool(f(qa, qb, ea, eb)) if f is not None else False) or self._swept_ext(qa, qb, ea, eb)

    def joint_moves_hit(self, QA, QB, EA, EB) -> np.ndarray:
        return np.asarray(self.inner.joint_moves_hit(QA, QB, EA, EB), bool) | moves_hit_extended(
            self.inner, self.robot, self.mm, QA, QB, EA, EB)

    def hits(self, Q, E) -> np.ndarray:
        return np.asarray(self.inner.hits(Q, E), bool) | self._hits_ext(Q, E)


def extended_backend(backend, robot, mm: float):
    """`backend` for a joint-motion check: wrapped in LengthToleranceGuard when it holds a guard and mm > 0."""
    if mm > 0 and not isinstance(backend, LengthToleranceGuard) and guard_chain(backend):
        return LengthToleranceGuard(backend, robot, mm)
    return backend
