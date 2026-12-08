# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Link planning between cutting paths: three tiers, every result verified before it is accepted.

A link joins the end of one cut (after its retract) to the start of the next (before its approach). lithocam's
expansion links cuts with fixed patterns: retract to a clearance, across, down; Cartesian links for disc steps; a
joint move for the approach from home. A fixed pattern does not look at the cell. It can pass under the table, sweep
the arm through the part, or need a pose out of reach. `plan_link` tries, in order:

  Tier 1  the direct link: one joint move (or one straight TCP line where the dialect posts linear links);
  Tier 2  the retract-across-approach pattern, with the safe height raised from the stock and part bounds of the
          current setup (top + clearance in the work frame), the retract and approach along the tool axis;
  Tier 3  a sampling-based joint-space plan: RRT-Connect (Kuffner and LaValle 2000) with collision checks through
          the Tesseract cell, then shortcut smoothing. Two engines:
            "rrtc"  RRT-Connect in numpy, seeded (deterministic), Tesseract discrete checks on the edges;
            "ompl"  the OMPL RRTConnect planner of the tesseract-robotics wheel (tesseract_motion_planners_ompl),
                    optionally smoothed by TrajOpt (Schulman et al. 2014; tesseract_motion_planners_trajopt),
                    then the same shortcut pass. The wheel does not expose OMPL's solver settings or its random
                    seed to Python (OMPLRealVectorMoveProfile.solver_config is an unwrapped SwigPyObject), so this
                    engine is neither seeded nor time-budgeted from here.

Every candidate, whatever its tier, goes through the same verification before it is accepted: the motion is
sampled at no more than `step_deg` per joint (and of the table), each pair of samples is checked with Tesseract's
continuous contact manager (robot.Cell.in_collision_swept), every sample is checked against the joint limits, the
table limits and the below-stock guard (the TCP no lower than BELOW_STOCK_MM under the stock bottom in the work
frame, as studio.program._links_below_stock). A link that fails every tier is returned with ok=False and the
reasons; nothing is posted silently.

Turntable. With the table driven as E1 (station turntable "driven": "e1") the table angle is part of the plan: it
is interpolated with the joints (tiers 1 and 2) or planned as a seventh coordinate (tier 3, rrtc engine). Otherwise
the table angle is fixed during the link. When the start and goal angles differ on such a table (an operator or PLC
index), the robot holds a configuration while the table turns: tier 1 holds at the start, tiers 2 and 3 first lift
to the safe height; the hold configuration is checked against the part at table angles every `index_step_deg`, and
`LinkResult.index_at` says after which posted waypoint the table record goes.

Timing. The posted waypoints are timed with lithocam.timelaw (trapezoid or quintic, rest to rest at each waypoint)
within the joint velocity limits of the cell's URDF; the URDF holds no acceleration limits, so the acceleration is a
placeholder (velocity limit / ACC_TIME_S) unless options.acc is set. Straight TCP moves take the longer of that and
their length at the linear speed.

References
  J. J. Kuffner and S. M. LaValle, "RRT-connect: An efficient approach to single-query path planning," Proc. IEEE
    ICRA 2000, pp. 995-1001, doi:10.1109/ROBOT.2000.844730.
  J. Schulman, Y. Duan, J. Ho, A. Lee, I. Awwal, H. Bradlow, J. Pan, S. Patil, K. Goldberg and P. Abbeel, "Motion
    planning with sequential convex optimization and convex collision checking," Int. J. Robotics Research 33(9),
    2014, pp. 1251-1270, doi:10.1177/0278364914528132.
  Shortcut smoothing: R. Geraerts and M. H. Overmars, "Creating high-quality paths for motion planning," Int. J.
    Robotics Research 26(8), 2007, pp. 845-863, doi:10.1177/0278364907079280.
Credits: OMPL (BSD-3-Clause, ompl.kavrakilab.org) and Tesseract / tesseract_planning (Apache-2.0,
github.com/tesseract-robotics), used through the tesseract-robotics Python wheel when engine="ompl"; Tesseract's
collision managers are used by every tier when the backend checks collisions.
"""
from __future__ import annotations

import contextlib
import dataclasses
import enum
import math
import os
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import decisions as _dec

ACC_TIME_S = 0.5         # placeholder: each joint reaches its URDF velocity limit in this time (no URDF accel data)
DEFAULT_E1_SPEED_DEG_S = 30.0


# ---------------------------------------------------------------------------------------------------- options
@dataclass
class LinkOptions:
    tiers: Tuple[int, ...] = (1, 2, 3)  # tiers to try, in order
    linear: bool = False                # tier 1: a straight TCP line (posted as a linear move) before the joint move
    engine: str = "rrtc"                # tier 3: "rrtc" (seeded numpy RRT-Connect), "ompl" (wheel OMPL), "auto"
    seed: int = 0                       # tier 3 random seed (rrtc engine and the shortcut pass)
    # tier 3 (rrtc) stops: "extends" = after rrt_max_extends tree extension attempts per tree (deterministic,
    # independent of machine load); "deadline" = at budget_s of wall time (the rule before 2026-11-17)
    # Defaults (2026-11-17, statue_links item 2): the statue fast loop under 73 % CPU load (4 workers) reached at
    # most 1,244 edge checks of the first tree and 504 of the continuously checked tree in 15 s; found paths needed
    # at most 973 and 525. The counts below are about 1.6 times those, for an idle machine's rate (not measured).
    tier3_budget: str = "extends"
    rrt_max_extends: int = 2000         # tier3_budget "extends": edge checks of the first tree (pad and full box)
    rrt_max_extends_swept: int = 800    # ... of the tree with continuously checked edges (each check costs more)
    budget_s: float = 5.0               # tier 3 planning time budget (rrtc, tier3_budget "deadline"; OMPL: its own)
    step_deg: float = 2.0               # largest joint / table step between verified samples
    # order of the samples of an edge check (tree, shortcuts, continuous joins): "spread" (ends and middle first,
    # then bisect; 2026-11-21) or "start" (from the start). The answer is the same; only the checks spent differ
    edge_order: str = "spread"
    clearance_mm: float = 50.0          # tier 2: safe height above the highest point of stock and part
    retract_mm: float = 20.0            # tier 2: retract / approach along the tool axis
    floor_margin_mm: Optional[float] = None   # guard margin under the stock bottom; None = BELOW_STOCK_MM
    rrt_step_deg: float = 10.0          # tier 3: largest joint step of one tree extension
    rrt_pad_deg: float = 90.0           # tier 3: first attempt samples within this pad around start and goal
    rrt_max_nodes: int = 4000
    shortcut_iters: int = 40
    trajopt: bool = True                # engine "ompl": smooth the OMPL path with TrajOpt (accepted if verified)
    law: str = "trapezoid"              # timelaw: "trapezoid" or "quintic"
    speed_fraction: float = 1.0         # of the URDF joint velocity limits
    acc: Optional[Sequence[float]] = None   # rad/s^2 per joint; None = placeholder (vmax / ACC_TIME_S)
    linear_speed_mm_s: float = 250.0    # straight TCP moves (the station's rapid_speed when built from a station)
    index_step_deg: float = 5.0         # table index check: hold configuration checked every this many degrees
    quiet: bool = True                  # silence the native planners' console output (stderr) during engine "ompl"
    # points (m) in the tool0 frame that the below-stock guard checks instead of the TCP: on a wire step the wire's
    # ends and the bow (studio.program.wire_guard_points); None = the TCP alone
    guard_points: Optional[Sequence[Sequence[float]]] = None
    # clearance links (tier TIER_CLEARANCE, needs scene.shell): the shell is clearance_mm outside the envelope over
    # the link's heights widened by clearance_band_mm (None = the TCP's length from the flange); a retract or
    # approach longer than max_retract_mm gives up (the next tier runs)
    # (2026-11-17: a band of the tool's length, about 500 mm, reached the turntable rim from the fold and put the
    # shell 660 to 740 mm out along the tool axis; 100 mm keeps it at the region's own width, the checks decide)
    clearance_band_mm: Optional[float] = 100.0
    max_retract_mm: float = 1000.0
    # the shortest verified retract first (2026-11-21): a shell over the angular sector the travel sweeps (one bin of
    # margin each side) before the shell over the whole turn; each is verified, the first that passes is posted
    clearance_sector: bool = True
    # posted waypoints (2026-11-21): the constructed samples thinned where the joint path bends by less than this
    # (joint and table radians as degrees, Douglas-Peucker); every thinned joint move is verified on its own, and a
    # refused one keeps the constructed samples. 0 = post every constructed sample
    clearance_thin_deg: float = 2.0
    clearance_thin_checks: int = 64     # verifications the thinning may spend per link (then it keeps the samples)
    clearance_diagnose: bool = False    # a refused construction: verify its retract, travel and approach one by one
    # retreat links (tier TIER_RETREAT, 2026-11-22): both ends back away along their own tool axis by the first of
    # these lengths (mm; an end whose retreat is refused keeps the longest one that passed) whose middle part the
    # tiers `retreat_tiers` plan; the whole link is then verified like every other tier. The lengths are a search
    # ladder, not clearances: the checks decide
    retreat_mm: Tuple[float, ...] = (10.0, 20.0, 40.0, 80.0, 160.0)
    retreat_tiers: Tuple[int, ...] = (1, 3)
    # reuse (tier TIER_REUSE, 2026-11-22): `memory` is a list the caller keeps between the links of one step;
    # plan_link adds every accepted link with waypoints between its ends, and the reuse tier proposes the waypoints
    # of the nearest remembered links (ends within reuse_max_deg per joint and table, either direction) between the
    # new ends. A proposal is accepted only by the verification. None = no memory, the tier does nothing
    memory: Optional[list] = field(default=None, compare=False, repr=False)
    reuse_tries: int = 3
    reuse_max_deg: float = 30.0
    # the fast arm cast (2026-11-22, off by default, an owner decision): a cast contact between two links the arm
    # moves is examined again on the halves of the motion, this many halvings deep (_Checker._arm_cast_split). 0 =
    # any cast contact refuses the segment, as before
    arm_cast_split: int = 0


# ---------------------------------------------------------------------------------------------------- scene
@dataclass
class LinkScene:
    """What a link needs from the station and the setup. Angles in radians, lengths of the work frame in mm."""
    work: np.ndarray                    # work frame at table angle 0 (robot base frame, metres)
    floor_mm: Optional[float]           # lowest allowed TCP z (work frame) for non-cutting motion; None = no guard
    top_mm: float                       # highest point of the stock and the part (work frame z)
    e_start: float = 0.0                # table angle at the start of the link
    e_goal: float = 0.0                 # table angle at the goal
    e1_driven: bool = False             # the table is a coordinated external axis (it may turn during the link)
    e1_limits: Tuple[float, float] = (-2 * math.pi, 2 * math.pi)
    e1_speed: float = math.radians(DEFAULT_E1_SPEED_DEG_S)
    vmax: Optional[np.ndarray] = None   # joint velocity limits (rad/s); None = 1 rad/s each (timing only)
    # a turntable disc (radius mm, top z mm, work frame, its axis the work z axis): a spindle TCP inside the disc
    # never goes under its top (no through-cut margin there; studio.program.under_table). None = no table
    table_disc: Optional[Tuple[float, float]] = None
    # the obstacle envelope for clearance links (tier 4, shell_envelope): None = no clearance links
    shell: Optional["Shell"] = None
    # positioner fix 14: the E1 (tilt, radians) a two-axis positioner holds and the link posts (the station's
    # positioner fixed_tilt_deg); a link on two axes is checked only when the held E1 is exactly this one. None = not
    # stated: refused on two axes
    e1_hold: Optional[float] = None


# ---------------------------------------------------------------------------------------------------- shell
TIER_CLEARANCE = 4          # tier id of the clearance link (retract to a shell about the table axis, travel, approach)
TIER_RETREAT = 5            # tier id of the retreat link (both ends back away along the tool axis, then tiers 1 and 3)
TIER_REUSE = 6              # tier id of the reuse link (the waypoints of a remembered link between the new ends)


@dataclass
class Shell:
    """What turns with the table, as the largest radius about the table axis (the work z axis) per height slab,
    in the table frame (the work frame at table angle 0), mm: rmax[k] covers z0 + k dz .. z0 + (k + 1) dz. top: the
    highest point. rbin (optional): the same per slab and angular bin of 2 pi / rbin.shape[1] about the axis (table
    frame, from +x). The clearance link's shell for one link is the cylinder of radius max rmax over its height band
    (or rbin over the band and the sector it travels) plus the clearance, closed at top plus the clearance (DESIGN.md
    of statue_links)."""
    z0: float
    dz: float
    rmax: np.ndarray
    top: float
    rbin: Optional[np.ndarray] = None

    def radius(self, z_lo: float, z_hi: float, arc: Optional[Tuple[float, float]] = None) -> float:
        """Largest envelope radius between the heights z_lo and z_hi (0 outside the envelope's heights); with arc
        (start angle, signed sweep; radians, table frame) only over the bins the arc covers and one more each side."""
        a = int(math.floor((min(z_lo, z_hi) - self.z0) / self.dz))
        b = int(math.floor((max(z_lo, z_hi) - self.z0) / self.dz))
        a, b = max(a, 0), min(b, len(self.rmax) - 1)
        if b < a:
            return 0.0
        if arc is None or self.rbin is None:
            return float(self.rmax[a:b + 1].max())
        nb = self.rbin.shape[1]
        w = 2.0 * math.pi / nb
        lo, hi = (arc[0], arc[0] + arc[1]) if arc[1] >= 0 else (arc[0] + arc[1], arc[0])
        i0, i1 = int(math.floor(lo / w)) - 1, int(math.floor(hi / w)) + 1
        if i1 - i0 + 1 >= nb:
            return float(self.rmax[a:b + 1].max())
        return float(self.rbin[a:b + 1][:, np.arange(i0, i1 + 1) % nb].max())


def shell_envelope(groups_mm, dz: float = 5.0, nbins: int = 36, everywhere=None) -> Shell:
    """The Shell of convex pieces in the table frame, mm: groups (n, k, 3), each the corners of a triangle (k = 3),
    a segment (k = 2) or a point (k = 1). A piece covers every slab from its lowest to its highest corner with its
    largest corner radius (the distance from an axis is convex: its largest value on a convex piece is at a
    corner), so the envelope holds the whole piece, not only its corners. Per angular bin (nbins about the axis; 0 =
    none) a piece covers the bins from its smallest to its largest corner angle (the angles of a convex piece that
    does not hold the axis lie between them), every bin when it spans more than half a turn or comes within 1 mm of
    the axis. `everywhere`: pieces that count in every bin (a turntable rim, a fixture held by a sphere)."""
    G = np.asarray(groups_mm, dtype=float)
    if G.ndim == 2:
        G = G[:, None, :]
    n_bin = len(G)
    if everywhere is not None and len(everywhere):
        X = np.asarray(everywhere, dtype=float)
        X = X[:, None, :] if X.ndim == 2 else X
        k = max(G.shape[1], X.shape[1])

        def pad(A):
            return np.concatenate([A, np.repeat(A[:, -1:], k - A.shape[1], axis=1)], axis=1)
        G = np.concatenate([pad(G), pad(X)])
    z_lo, z_hi = G[:, :, 2].min(axis=1), G[:, :, 2].max(axis=1)
    rc = np.hypot(G[:, :, 0], G[:, :, 1])
    r = rc.max(axis=1)
    z0 = float(z_lo.min()) - dz
    a = np.floor((z_lo - z0) / dz).astype(np.int64)
    b = np.floor((z_hi - z0) / dz).astype(np.int64)
    n = int(b.max()) + 2
    rmax = np.zeros(n)
    span = b - a + 1
    rep = np.repeat(np.arange(len(G)), span)
    k = np.repeat(a, span) + (np.arange(int(span.sum())) - np.repeat(np.cumsum(span) - span, span))
    np.maximum.at(rmax, k, r[rep])
    rbin = None
    if nbins and nbins > 0:
        w = 2.0 * math.pi / nbins
        th = np.arctan2(G[:, :, 1], G[:, :, 0])
        d = np.remainder(th - th[:, :1] + math.pi, 2.0 * math.pi) - math.pi
        lo, hi = th[:, 0] + d.min(axis=1), th[:, 0] + d.max(axis=1)
        b0 = np.floor(lo / w).astype(np.int64)
        nspan = np.floor(hi / w).astype(np.int64) - b0 + 1
        whole = (hi - lo > math.pi) | (rc.min(axis=1) < 1.0) | (np.arange(len(G)) >= n_bin)
        b0[whole], nspan[whole] = 0, nbins
        nspan = np.minimum(nspan, nbins)
        cnt = span * nspan                                  # every (slab, bin) pair of every piece
        pid = np.repeat(np.arange(len(G)), cnt)
        j = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        sl = a[pid] + j // nspan[pid]
        bn = (b0[pid] + j % nspan[pid]) % nbins
        rbin = np.zeros((n, nbins))
        np.maximum.at(rbin, (sl, bn), r[pid])
    return Shell(z0, float(dz), rmax, float(z_hi.max()), rbin)


def urdf_velocity_limits(robot_name: str) -> Optional[np.ndarray]:
    """The velocity limits of the cell URDF's revolute joints, in chain order (rad/s), or None."""
    from .studio import program
    if robot_name not in program.ROBOTS:
        return None
    path = Path(program.CELLS) / program.ROBOTS[robot_name][1]
    try:
        root = ET.parse(str(path)).getroot()
    except (OSError, ET.ParseError):
        return None
    v = []
    for j in root.iter("joint"):
        if j.get("type") in ("revolute", "continuous", "prismatic"):
            lim = j.find("limit")
            if lim is not None and lim.get("velocity"):
                v.append(float(lim.get("velocity")))
    return np.asarray(v, dtype=float) if v else None


def scene_from_station(station, setup: Optional[dict] = None, part=None) -> LinkScene:
    """A LinkScene from a studio Station. `setup`: {"yaw_start", "yaw_goal"} or {"yaw"} in degrees (table angles),
    default 0. `part`: (tris mm (n, 3, 3) in the work frame, ...) as studio.api.Session.part, for the safe height.
    Tilt (3+2 setups) turns the tool, not the stone, so it does not change the bounds."""
    from .studio import program
    setup = dict(setup or {})
    W = station.work_frame()
    s = station.stock if isinstance(station.stock, dict) else None
    floor = None
    top = 0.0
    if s and "zmin" in s:
        floor = float(s["zmin"]) - program.BELOW_STOCK_MM
        top = float(s.get("zmax", s["zmin"]))
    if part is not None:
        tris = np.asarray(part[0] if isinstance(part, (tuple, list)) else part, dtype=float).reshape(-1, 3)
        if len(tris):
            top = max(top, float(tris[:, 2].max()))
            if floor is None:
                floor = float(tris[:, 2].min()) - program.BELOW_STOCK_MM
    yaw = float(setup.get("yaw", 0.0))
    ys, yg = float(setup.get("yaw_start", yaw)), float(setup.get("yaw_goal", yaw))
    ts = program.table_settings(station.turntable) if station.turntable else None
    driven = bool(ts and ts["driven"] == "e1")
    lim = tuple(math.radians(v) for v in ts["e1_limits_deg"]) if ts else (-2 * math.pi, 2 * math.pi)
    spd = math.radians(ts["e1_speed_deg_s"]) if ts else math.radians(DEFAULT_E1_SPEED_DEG_S)
    sc = LinkScene(W, floor, top, math.radians(ys), math.radians(yg), driven, lim, spd,
                   urdf_velocity_limits(station.robot), program.table_disc(station))
    pos = getattr(station, "positioner", None)
    if isinstance(pos, dict) and pos.get("fixed_tilt_deg") is not None:
        from .positioner import real_check     # positioner fix 14: the E1 the link posts (a bad tilt: NaN, refused)
        a, why = real_check(pos["fixed_tilt_deg"], "positioner fixed_tilt_deg", ())
        sc.e1_hold = float("nan") if why else math.radians(float(a))
    return sc


# ---------------------------------------------------------------------------------------------------- result
@dataclass
class LinkResult:
    ok: bool
    tier: int                           # tier that produced the accepted link (0: none)
    engine: str = ""                    # "joint", "linear", "pattern", "rrtc", "ompl", "ompl+trajopt"
    waypoints: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))   # posted joints, start first
    kinds: List[str] = field(default_factory=list)     # per waypoint: "start", "movej" or "movel"
    e1: Optional[np.ndarray] = None     # table angle per waypoint (radians); None = no table
    index_at: Optional[int] = None      # a fixed table turns after this waypoint (operator / PLC index)
    samples: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))     # verified motion samples
    samples_e: Optional[np.ndarray] = None
    checks: Dict[str, object] = field(default_factory=dict)
    attempts: List[Dict[str, object]] = field(default_factory=list)
    plan_s: float = 0.0                 # planning wall time, all tiers tried
    motion_s: float = 0.0               # timed duration of the posted waypoints (timelaw)
    times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    reason: str = ""
    # a refused link's typed cause (2026-12-02, PLANNER_MATH.md section 5): FAIL_START, FAIL_GOAL, FAIL_TIMEOUT,
    # FAIL_ITERATIONS or FAIL_OTHER ("" when ok); `contact` the body pair and depth when an end is in collision
    failure: str = ""
    contact: Optional[Dict[str, object]] = None
    # the other end postures tried before an end was refused (plan_link `alternates`): one row per candidate,
    # {"end", "label", "ok", "why"}; `used` {"start" | "goal": (label, joints)}: the alternate the link starts or
    # ends at (the caller posts its end sample there)
    tried: List[Dict[str, object]] = field(default_factory=list)
    used: Dict[str, object] = field(default_factory=dict)

    @property
    def status(self) -> "LinkStatus":
        """The outcome as a LinkStatus (2026-12-02, PLANNER_INTERFACE_PLAN item 2): EXACT_SOLUTION when ok, else the
        typed failure one to one (FAIL_START -> INVALID_START, FAIL_GOAL -> INVALID_GOAL, FAIL_TIMEOUT -> TIMEOUT,
        FAIL_ITERATIONS -> ITERS_LIMIT, FAIL_OTHER -> OTHER). Read from ok and failure; not a stored field."""
        return LinkStatus.of(self.ok, self.failure)

    def typed(self) -> Dict[str, object]:
        """The refusal as a record row: failure type, end pair and depth, the postures tried."""
        out = {"failure": self.failure, "reason": self.reason}
        if self.contact:
            out["contact"] = dict(self.contact)
        if self.tried:
            out["tried"] = [dict(t) for t in self.tried]
        return out

    def records(self, robot, linear_speed_mm_s: float = 100.0, e1_deg: bool = True):
        """post.Rec list for the link (the start is not posted: the robot is there). Joint moves post as movej,
        straight moves as movel with the TCP pose; with a driven table each record carries e1 (degrees)."""
        from . import post
        if not self.ok:
            raise ValueError("a link that failed verification is never posted: " + self.reason)
        out = []
        for k in range(1, len(self.waypoints)):
            q = np.asarray(self.waypoints[k], dtype=float)
            if self.kinds[k] == "movel":
                r = post.Rec("movel", {"q": q.tolist(), "pose": np.asarray(robot.tcp(q)).tolist(),
                                       "v": float(linear_speed_mm_s)})
            else:
                r = post.Rec("movej", {"q": q.tolist()})
            if self.e1 is not None and e1_deg:
                r.data["e1"] = math.degrees(float(self.e1[k]))
            out.append(r)
        return out


FAIL_START = "start invalid"          # the start configuration is not valid (collision, limits, under the floor)
FAIL_GOAL = "goal invalid"            # the goal configuration is not valid (or the goal pose is out of reach)
FAIL_TIMEOUT = "timeout"              # the search stopped at its time budget
FAIL_ITERATIONS = "iteration limit"   # the search stopped at its extend or node limit
FAIL_OTHER = "other"                  # every tier failed for another reason (contact on the motion, limits, ...)


class LinkStatus(enum.Enum):
    """The typed outcome of a link (PLANNER_INTERFACE_PLAN item 2). The five refusals carry the FAIL_* strings as
    their values (one to one); CANCELED is reserved for the cancel token of phase 2 (no tier produces it yet)."""
    EXACT_SOLUTION = "exact solution"
    INVALID_START = FAIL_START
    INVALID_GOAL = FAIL_GOAL
    TIMEOUT = FAIL_TIMEOUT
    ITERS_LIMIT = FAIL_ITERATIONS
    CANCELED = "canceled"
    OTHER = FAIL_OTHER

    @classmethod
    def of(cls, ok: bool, failure: str) -> "LinkStatus":
        if ok:
            return cls.EXACT_SOLUTION
        try:
            return cls(failure)
        except ValueError:
            return cls.OTHER


def contact_detail(backend, q, e: Optional[float] = None) -> Optional[Dict[str, object]]:
    """The body pair and depth (mm) that put configuration q (table angle e, radians; None = where the backend
    holds the part) in collision, from the first layer of the backend chain (a guard's .inner) that names one: a
    stone guard (studio.stock_guard.StockGuard: a robot link or a rigid tool body against the stone; a roughing
    guard also the cutting part), a cutter guard (the mounted cutter against the part), the Tesseract cell (every
    contact pair, the deepest under its clearance). {"a", "b", "depth_mm" (how far inside the clearance), "gap_mm"
    (the distance; under 0 = penetration), "clearance_mm", "source"}; None when no layer names one. A diagnostic:
    it never decides a link."""
    q = np.asarray(q, float)
    b, seen = _unview(backend), 0
    while b is not None and seen < 8:
        seen += 1
        try:
            out = _detail_of(b, q, e)
        except Exception as ex:  # noqa: BLE001 - a layer that cannot read its pair: say so, go on
            out = {"a": "?", "b": "?", "source": type(b).__name__, "error": str(ex)[:200]}
        if out is not None:
            return out
        b = _unview(vars(b).get("inner") if hasattr(b, "__dict__") else None)
    return None


def _unview(b):
    """The backend a view stands for: a wrist turn view (studio.posture.limited_backend: same scene, only the IK
    window differs) or a pooled backend (studio.parallel.PooledBackend: the parent's backend when workers share the
    checks) holds its backend in `_wb_orig` or `_inner`, not in `cell` or `inner`, so the pair is read from the
    backend itself; with workers the steps plan under these views, and the detail must not depend on the worker
    count."""
    for _ in range(8):
        d = getattr(b, "__dict__", None) if b is not None else None
        if not d:
            return b
        if "_wb_orig" in d:
            b = d["_wb_orig"]
        elif "_inner" in d and "_run" in d:
            b = d["_inner"]
        else:
            return b
    return b


def _detail_of(b, q, e):
    vc = getattr(type(b), "verdict_contact", None)      # a planning.checkers.CheckerBackend: its checker's verdict
    if vc is not None:
        return vc(b, q, e)
    from .studio.planner import ext_axes
    ne, why = ext_axes(b)                               # positioner fix 11: the cell decides, never a cached flag
    if why:
        raise ValueError(why)
    ang = None
    if hasattr(b, "_angle_now"):
        if e is None or not ne:
            ang = b._angle_now()
        elif hasattr(b, "_guard_angle"):                # a guard: its own angle of e (an E1/E2 pair: E2 at its tilt)
            ang, why = b._guard_angle(e)
            if why:
                raise ValueError(why)
        else:
            ang = float(e)
    if hasattr(b, "arm_gaps") and hasattr(b, "gaps_at") and hasattr(b, "_part_poses_many"):
        Q, E = q[None], np.array([ang], float)
        tips, axes = b._part_poses_many(b.robot.tcp_many(Q), E)
        rows = []
        m, g, k = b.gaps_at(tips, axes)
        if not (m[0] >= 0):
            st = list(getattr(b, "stack", []) or [])
            nm = str(st[int(k[0])][0]) if 0 <= int(k[0]) < len(st) else "tool body"
            rows.append({"a": nm, "b": "stone", "depth_mm": -float(m[0]), "gap_mm": float(g[0]),
                         "clearance_mm": float(g[0] - m[0])})
        if hasattr(b, "cutter_margins"):
            cm = b.cutter_margins(tips, axes)
            if not (cm[0] >= 0):
                cc = float(getattr(b, "cut_clearance", 0.0))
                rows.append({"a": "cutting part", "b": "stone", "depth_mm": -float(cm[0]),
                             "gap_mm": float(cm[0]) + cc, "clearance_mm": cc})
        if getattr(b, "arm", None) is not None:
            am, ag, al = b.arm_gaps(Q, E)
            if not (am[0] >= 0):
                rows.append({"a": str(al[0]), "b": "stone", "depth_mm": -float(am[0]), "gap_mm": float(ag[0]),
                             "clearance_mm": float(ag[0] - am[0])})
        if rows:
            r = max(rows, key=lambda x: x["depth_mm"] if math.isfinite(x["depth_mm"]) else math.inf)
            return dict(r, source=type(b).__name__)
        return None
    if hasattr(b, "hits") and hasattr(b, "cutter"):
        if bool(b.hits([q], [ang])[0]):
            return {"a": "cutter", "b": "part", "depth_mm": float("nan"), "gap_mm": float("nan"),
                    "clearance_mm": float("nan"), "source": type(b).__name__}
        return None
    cell = vars(b).get("cell") if hasattr(b, "__dict__") else None
    if cell is not None and hasattr(cell, "env") and hasattr(cell, "joint_names"):
        return _cell_detail(cell, q, e if ne else None)
    return None


def cell_ext(cell, e):
    """(the values of the cell's external joints, None) or (None, the reason they are refused). Positioner fix 11: e
    None = the values the cell holds (None); one angle on a cell with one external joint; one value per joint, in the
    order of cell.ext_joints, otherwise (an (E1, E2) pair on a two-axis positioner). Never one angle copied to every
    joint, never cast (positioner.real_check). On a cell with no external joint an angle is not part of the scene
    (None), as planner.collides."""
    joints = list(getattr(cell, "ext_joints", None) or [])
    if e is None or not joints:
        return None, None
    from .positioner import real_check
    a, why = real_check(e, "the external-axis values")
    if why:
        return None, why
    ne = len(joints)
    if a.shape == (ne,) or (ne == 1 and a.shape == ()):
        return [float(v) for v in a.reshape(ne)], None
    return None, "the external-axis values have shape {}, not one value per external joint {}".format(a.shape, joints)


def held_ext(backend):
    """Positioner fix 13: (the external-axis values a check with no value given holds, as a flat array, None) or (None,
    reason). The backend's held pair (e12: CellBackend, and a guard or PooledBackend that forwards it), else its
    cell's ext_values (TesseractBackend), else those of the checker a CheckerBackend wraps (its cell, or its
    backend's). Checked with positioner.real_check, never cast."""
    from .positioner import real_check
    src = [backend]
    point = getattr(backend, "point", None)
    if point is not None:
        src += [point, getattr(point, "backend", None)]
    for b in src:
        if b is None:
            continue
        v = getattr(b, "e12", None)
        if v is None:
            v = getattr(getattr(b, "cell", None), "ext_values", None)
        if v is not None:
            a, why = real_check(v, "the held axis values")
            return (None, why) if why else (np.asarray(a, float).reshape(-1), None)
    return None, "the backend holds no axis values"


def _cell_detail(cell, q, e):
    """The deepest contact pair of the Tesseract cell at q (every pair, each at its own clearance). External-axis values
    as cell_ext (a refused value raises ValueError with the reason)."""
    if hasattr(cell, "_refuse_bad_scene"):
        cell._refuse_bad_scene()            # its own manager: no "no contact" (None, inf gap) on a refused cell
    from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                        ContactTestType_ALL)
    ext, why = cell_ext(cell, e)
    if why:
        raise ValueError("contact detail refused: " + why)
    if cell._mgr is None:
        cell.in_collision(q, 0.0, ext)
    env = cell.env
    m = env.getDiscreteContactManager()
    m.setActiveCollisionObjects(env.getActiveLinkNames())
    m.setCollisionMarginData(cell.margin_data(0.0))
    if getattr(cell, "ext_joints", None):
        ev = list(cell.ext_values) if ext is None else ext
        cell._solver.setState(cell.joint_names + list(cell.ext_joints), np.concatenate([q, ev]))
    else:
        cell._solver.setState(cell.joint_names, q)
    st = cell._solver.getState()
    m.setCollisionObjectsTransform(st.link_transforms)
    res = ContactResultMap()
    m.contactTest(res, ContactRequest(ContactTestType_ALL))
    vec = ContactResultVector()
    res.flattenMoveResults(vec)
    gaps = cell.pair_margins() if hasattr(cell, "pair_margins") else {}
    best = None
    for i in range(len(vec)):
        a, b_ = str(vec[i].link_names[0]), str(vec[i].link_names[1])
        d = 1000.0 * float(vec[i].distance)
        c = float(gaps.get((a, b_), gaps.get((b_, a), 0.0)))
        if best is None or c - d > best["depth_mm"]:
            best = {"a": a, "b": b_, "depth_mm": c - d, "gap_mm": d, "clearance_mm": c, "source": "cell"}
    return best


def contact_text(c: Optional[Dict[str, object]]) -> str:
    """" (a against b: d mm inside the c mm clearance, gap g mm)" for a contact_detail row ("" for None)."""
    if not c:
        return ""
    if c.get("error"):
        return " (pair not read: {})".format(c["error"])
    d = c.get("depth_mm")
    if d is None or not math.isfinite(float(d)):
        return " ({} against {})".format(c.get("a", "?"), c.get("b", "?"))
    if float(d) <= 0.0:
        # not inside the clearance: a hit by the touch tolerance (robot.TOUCH_TOL_MM, touch-is-hit). Until 2026-12-07
        # it read "-0.2 mm inside the 0.0 mm clearance, gap 0.2 mm" (S4)
        from .robot import TOUCH_TOL_MM
        return (" ({} against {}: gap {:.2f} mm, not more than the {:.1f} mm clearance plus the {:g} mm touch "
                "tolerance: a contact)").format(c["a"], c["b"], float(c.get("gap_mm", 0.0)),
                                                 float(c.get("clearance_mm", 0.0)), TOUCH_TOL_MM)
    return " ({} against {}: {:.1f} mm inside the {:.1f} mm clearance, gap {:.1f} mm)".format(
        c["a"], c["b"], float(d), float(c.get("clearance_mm", 0.0)), float(c.get("gap_mm", 0.0)))


def failure_of(attempts) -> str:
    """FAIL_TIMEOUT, FAIL_ITERATIONS or FAIL_OTHER for a link no tier found, from the search tier's stop rule (its
    time budget, its extend or node limit)."""
    stops = []
    for a in attempts:
        t3 = a.get("t3") or {}
        stops += [str(t3.get("stop", "")), str(t3.get("stop_swept", ""))]
    if "deadline" in stops:
        return FAIL_TIMEOUT
    if "extends" in stops or "nodes" in stops:
        return FAIL_ITERATIONS
    return FAIL_OTHER


# ---------------------------------------------------------------------------------------------------- checks
class _Checker:
    """Collision, guard and limit checks of one link, counting what it does."""

    def __init__(self, robot, backend, scene: LinkScene, opt: LinkOptions):
        self.robot, self.backend, self.scene, self.opt = robot, backend, scene, opt
        self.coll = backend is not None and bool(getattr(backend, "checks_collision", False))
        self.swept_ok = self.coll and hasattr(backend, "in_collision_swept")
        self.lo, self.hi = np.asarray(robot.lower, float) - 1e-9, np.asarray(robot.upper, float) + 1e-9
        self.Wi = np.linalg.inv(np.asarray(scene.work, dtype=float))
        self.step = math.radians(opt.step_deg)
        self.placed = None
        self.n_discrete = 0
        self.n_swept = 0
        self.t3 = None             # tier 3 (rrtc): its stop rule and counts (edge checks, why it stopped)

    def axes(self) -> Optional[int]:
        """Positioner fix 11: the external axes of the scene the backend checks, asked at every check from the cell that
        runs it (studio.planner.ext_axes), never cached; None when the backend's flags disagree with its cell (every
        check then fails, the reason in the cell's last_refusal). 1: a table joint, e is its angle. 0: a fixed
        table, the part is placed at e. 2: a two-axis positioner holding its (E1, E2) pair through the link (e, a table
        angle, is not its pose; the part rides on the turn link and is never placed)."""
        if self.backend is None:
            return 0
        from .studio.planner import _axes_refused, ext_axes
        ne, why = ext_axes(self.backend)
        if why:
            _axes_refused(self.backend, why)
            return None
        return ne

    @property
    def table_axis(self) -> bool:
        return self.axes() == 1

    def positioner_moves(self, E) -> Optional[str]:
        """Positioner fix 12: the reason a motion whose axis values E change is refused on a scene with two or more
        external axes (a two-axis positioner), else None. Its checks hold the positioner's (E1, E2) pair; a link that
        moves the positioner is not checked at every swept pair yet, so it is never planned or accepted.
        Positioner fix 13: a value that is not finite is refused on any scene; on a two-axis positioner a link's
        angle is its turn E2 (the table angle the one-axis machinery posts as E2, records_for_post) and every one
        must equal the held E2 exactly (held_ext), else the link would post another pose than the one checked.
        Positioner fix 14: E is checked with positioner.real_check on every scene, with or without collision checks
        (a bool, a string, NaN or inf refused, never cast); on two axes the held E1 must equal the scene's e1_hold
        exactly too (the E1 the link posts)."""
        from .positioner import real_check
        a, why = real_check(E, "the link's axis values")
        if why:
            return "{}: refused (not all finite real numbers)".format(why)
        if not self.coll:
            return None
        E = a.reshape(-1)
        ne = self.axes()
        if ne is None or ne < 2:
            return None
        if len(E) > 1 and np.any(E != E[0]):
            return "the link moves a {}-axis positioner ({:g} to {:g}): a moving positioner link is not checked at " \
                   "every swept (E1, E2) pair, refused".format(ne, float(E[0]), float(E[-1]))
        held, why = held_ext(self.backend)
        if why is None and held.shape != (2,):
            why = "the held values {} are not an (E1, E2) pair".format(held.tolist())
        if why:
            return "a link on a {}-axis positioner is checked at the held pair, but {}: refused".format(ne, why)
        off = E[E != held[1]]
        if off.size:
            return "the link's angle {!r} is not the held E2 {!r} of the 2-axis positioner (its checks hold the pair " \
                   "{}): refused".format(float(off[0]), float(held[1]), held.tolist())
        e1 = getattr(self.scene, "e1_hold", None)
        e1a, why = (None, "not stated") if e1 is None else real_check(e1, "the scene's e1_hold", ())
        if why or not float(held[0]) == float(e1a):
            return "the link posts E1 {!r} but its checks hold E1 {!r} of the 2-axis positioner (pair {}): " \
                   "refused".format(e1, float(held[0]), held.tolist())
        return None

    def place(self, e: float):
        """A part that is a fixed obstacle (no table joint, no positioner) is moved to table angle e."""
        if self.coll and self.axes() == 0 and hasattr(self.backend, "place_part"):
            if self.placed is None or abs(self.placed - e) > 1e-12:
                self.backend.place_part(self.scene.work, float(e))
                self.placed = float(e)

    def restore(self):
        """Leave the backend at the goal angle (where the program continues)."""
        self.place(self.scene.e_goal)

    def free(self, q, e: float) -> bool:
        if not self.coll:
            return True
        self.n_discrete += 1
        ne = self.axes()
        if ne is None:
            return False
        if ne == 1:
            return not bool(self.backend.in_collision(q, e))
        if ne == 0:
            self.place(e)
        return not bool(self.backend.in_collision(q))

    def swept_free(self, qa, qb, ea: float, eb: float) -> bool:
        if not self.coll:
            return True
        if not self.swept_ok:
            # a collision backend without a continuous check cannot prove the motion between samples: not free (fail
            # closed; until 2026-12-06 the later sample's discrete check stood in for it and the link passed)
            return False
        self.n_swept += 1
        ne = self.axes()
        if ne is None:
            return False
        if ne == 1:
            if not self.scene.e1_driven:          # a fixed table: the arm moves after an index, at the later angle
                ea = eb
            if abs(ea - eb) < 1e-12:
                fast = self._arm_swept(qa, qb, eb)
                if fast is not None:
                    if fast:
                        return False
                    extra = getattr(self.backend, "extra_swept", None)   # e.g. statue_ops.CutterGuard: the cutter
                    return not (extra is not None and extra(qa, qb, ea, eb))
            return not bool(self.backend.in_collision_swept(qa, qb, ea, eb))
        if ne == 0:
            self.place(eb)
        return not bool(self.backend.in_collision_swept(qa, qb))

    def _arm_swept(self, qa, qb, e) -> Optional[bool]:
        """Continuous check of an arm motion while the table stands still, casting only the links the arm moves.
        robot.Cell.in_collision_swept casts every active link, the table and the part on it included (they hang on
        the table joint); a part mesh cast as a moving object costs about 50 times more (statue cell: 160 ms
        against 3 ms per check) and changes nothing when the table does not turn. None = not available (the
        caller falls back to the backend's check)."""
        cell = getattr(self.backend, "cell", None)
        if cell is None or not getattr(cell, "ext_joints", None):
            return None
        if hasattr(cell, "_refuse_bad_scene"):
            cell._refuse_bad_scene()            # its own managers: no verdict on a cell with set-up errors
        ext, why = cell_ext(cell, e)                   # positioner fix 12: one value per joint, never one angle copied
        if why or ext is None:
            return None                                 # not available: the caller asks the backend's own check
        try:
            from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap,
                                                                ContactResultVector, ContactTestType_FIRST)
            from tesseract_robotics.tesseract_common import CollisionMarginData, TransformMap
            if cell._mgr is None:
                cell.in_collision(qa, 0.0, ext)                # builds the state solver for the present scene
            if getattr(self, "_fast_for", None) is not cell._mgr:
                names = cell.joint_names + list(cell.ext_joints)
                n_ext = len(cell.ext_joints)
                solver = cell._solver
                solver.setState(names, np.concatenate([np.asarray(qa, float), np.zeros(n_ext)]))
                s0 = solver.getState()
                t0 = {str(n): np.asarray(s0.link_transforms[n].matrix()) for n in cell.env.getActiveLinkNames()}
                solver.setState(names, np.concatenate([np.asarray(qa, float), np.ones(n_ext)]))
                s1 = solver.getState()
                carried = {n for n in t0 if not np.allclose(t0[n], np.asarray(s1.link_transforms[n].matrix()))}
                self._moving = [n for n in t0 if n not in carried]            # links the table does not carry
                m = cell.env.getContinuousContactManager()
                m.setActiveCollisionObjects(self._moving)
                m.setCollisionMarginData(cell.margin_data(0.0))
                self._fast, self._fast_for = m, cell._mgr
                self._fast_np = None              # the same without the part (lithocam.collfield prefilter)
                self._fast_api = (ContactRequest, ContactResultMap, ContactResultVector, ContactTestType_FIRST,
                                  TransformMap)
            ContactRequest, ContactResultMap, ContactResultVector, FIRST, TransformMap = self._fast_api
            names = cell.joint_names + list(cell.ext_joints)
            cell._solver.setState(names, np.concatenate([np.asarray(qa, float), ext]))
            A = cell._solver.getState()
            cell._solver.setState(names, np.concatenate([np.asarray(qb, float), ext]))
            B = cell._solver.getState()
            m = self._fast
            pf = cell._field(0.0) if hasattr(cell, "_field") else None
            if pf is not None:                  # every link's cast hull proven clear of the part: cast without it
                from . import collfield
                if pf.proven_swept(A, B):
                    collfield.COUNTS["swept_proven"] += 1
                    if self._fast_np is None:
                        m2 = cell.env.getContinuousContactManager()
                        m2.setActiveCollisionObjects(self._moving)
                        m2.setCollisionMarginData(cell.margin_data(0.0))
                        m2.disableCollisionObject(pf.part)
                        self._fast_np = m2
                    m = self._fast_np
                else:
                    collfield.COUNTS["swept_fallback"] += 1
            m.setCollisionObjectsTransform(A.link_transforms)          # static links (table, part) and starts
            t1, t2 = TransformMap(), TransformMap()
            for n in self._moving:
                t1[n] = A.link_transforms[n]
                t2[n] = B.link_transforms[n]
            m.setCollisionObjectsTransform(t1, t2)
            res = ContactResultMap()
            m.contactTest(res, ContactRequest(FIRST))
            vec = ContactResultVector()
            res.flattenMoveResults(vec)
            if not len(vec):
                return False
            depth = int(getattr(self.opt, "arm_cast_split", 0) or 0)
            if depth <= 0:
                return True
            return self._arm_cast_split(m, names, ext, np.asarray(qa, float), np.asarray(qb, float), depth, True)
        except Exception:  # noqa: BLE001 - any binding difference: use the backend's own check
            self._fast_for = None
            return None

    def _arm_cast_split(self, m, names, ext, qa, qb, depth: int, cast_set: bool) -> bool:
        """options.arm_cast_split (off by default; 2026-11-22). The cast qa -> qb on manager m has a contact. True
        (contact) when a contact involves anything the arm does not move (the part, the table, a fixture), at once.
        When every contact is between two links the arm moves, the motion is cast again in two halves (the middle
        of the joint move), down to `depth` halvings: two arm links that travel together each sweep a hull as long
        as their travel, and the two hulls overlap where the links never meet. Each half is a continuous cast of
        every link, so nothing is checked less; a contact left at the last halving is a contact."""
        from tesseract_robotics.tesseract_collision import ContactTestType_ALL
        ContactRequest, ContactResultMap, ContactResultVector, FIRST, TransformMap = self._fast_api
        cell = self.backend.cell
        if not cast_set:
            cell._solver.setState(names, np.concatenate([qa, ext]))
            A = cell._solver.getState()
            cell._solver.setState(names, np.concatenate([qb, ext]))
            B = cell._solver.getState()
            m.setCollisionObjectsTransform(A.link_transforms)
            t1, t2 = TransformMap(), TransformMap()
            for n in self._moving:
                t1[n] = A.link_transforms[n]
                t2[n] = B.link_transforms[n]
            m.setCollisionObjectsTransform(t1, t2)
        res = ContactResultMap()
        m.contactTest(res, ContactRequest(ContactTestType_ALL))
        vec = ContactResultVector()
        res.flattenMoveResults(vec)
        if not len(vec):
            return False
        mv = set(self._moving)
        for i in range(len(vec)):
            if str(vec[i].link_names[0]) not in mv or str(vec[i].link_names[1]) not in mv:
                return True
        if depth <= 0:
            return True
        qm = 0.5 * (qa + qb)
        return (self._arm_cast_split(m, names, ext, qa, qm, depth - 1, False)
                or self._arm_cast_split(m, names, ext, qm, qb, depth - 1, False))

    def z_mm(self, Q) -> np.ndarray:
        """Work-frame height (mm) per sample of the TCP, or of the lowest guard point (options.guard_points)."""
        T = self.robot.tcp_many(np.asarray(Q, dtype=float).reshape(-1, self.robot.dof))
        if self.opt.guard_points is not None and len(self.opt.guard_points):
            G = np.asarray(self.opt.guard_points, dtype=float).reshape(-1, 3)
            T0 = T @ np.linalg.inv(np.asarray(self.robot.tcp_offset, dtype=float))        # tool0 per sample
            P = np.einsum("nij,kj->nki", T0[:, :3, :3], G) + T0[:, None, :3, 3]            # (n, k, 3)
            return ((P @ self.Wi[2, :3] + self.Wi[2, 3]) * 1000.0).min(axis=1)
        P = T[:, :3, 3]
        return (P @ self.Wi[2, :3] + self.Wi[2, 3]) * 1000.0

    def below(self, Q) -> np.ndarray:
        if self.scene.floor_mm is None:
            return np.zeros(len(Q), bool)
        bad = self.z_mm(Q) < self.scene.floor_mm - 1e-9
        disc = getattr(self.scene, "table_disc", None)
        if disc is not None and not (self.opt.guard_points is not None and len(self.opt.guard_points)):
            T = self.robot.tcp_many(np.asarray(Q, dtype=float).reshape(-1, self.robot.dof))
            P = (T[:, :3, 3] @ self.Wi[:3, :3].T + self.Wi[:3, 3]) * 1000.0
            bad |= (P[:, 2] < disc[1] - 1e-9) & (np.hypot(P[:, 0], P[:, 1]) < disc[0])
        return bad

    def out_of_limits(self, Q, E=None) -> np.ndarray:
        Q = np.asarray(Q, dtype=float).reshape(-1, self.robot.dof)
        bad = np.any((Q < self.lo) | (Q > self.hi), axis=1)
        ws = getattr(self.robot, "wrist_sum", None)       # a combined wrist turn limit (studio.posture.limited_robot)
        if ws is not None and Q.shape[1] == 6:
            from .studio.analytic_ik import wrist_sum_bad
            bad |= wrist_sum_bad(Q, ws)
        if E is not None and self.scene.e1_driven:
            lo, hi = self.scene.e1_limits
            E = np.asarray(E, dtype=float)
            bad |= (E < lo - 1e-9) | (E > hi + 1e-9)
        return bad

    def densify(self, W, E) -> Tuple[np.ndarray, np.ndarray]:
        """Joint interpolation through the waypoints W (and table angles E) at <= step per joint and table."""
        W = np.asarray(W, dtype=float)
        E = np.asarray(E, dtype=float)
        Q, Es = [W[0]], [E[0]]
        for k in range(1, len(W)):
            d = max(float(np.max(np.abs(W[k] - W[k - 1]))), abs(float(E[k] - E[k - 1])))
            n = max(1, int(math.ceil(d / self.step - 1e-9)))
            for t in np.linspace(0, 1, n + 1)[1:]:
                Q.append(W[k - 1] + (W[k] - W[k - 1]) * t)
                Es.append(E[k - 1] + (E[k] - E[k - 1]) * t)
        return np.asarray(Q), np.asarray(Es)

    def densify_at(self, W, E) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """densify, and the index of every waypoint of W among the samples (the `must` of verify)."""
        W = np.asarray(W, dtype=float)
        E = np.asarray(E, dtype=float)
        Q, Es = self.densify(W, E)
        return Q, Es, self.at_of(W, E)

    def at_of(self, W, E) -> List[int]:
        """The index of every waypoint of W among the samples densify(W, E) gives."""
        W = np.asarray(W, dtype=float)
        E = np.asarray(E, dtype=float)
        at = [0]
        for k in range(1, len(W)):
            d = max(float(np.max(np.abs(W[k] - W[k - 1]))), abs(float(E[k] - E[k - 1])))
            at.append(at[-1] + max(1, int(math.ceil(d / self.step - 1e-9))))
        return at

    def verify(self, Q, E, must=None) -> Dict[str, object]:
        """The acceptance check of a sampled motion: steps, limits, guard, discrete and continuous collision.
        `must`: sample indices the continuous check keeps (the posted waypoints): the segments it checks then never
        cut across a waypoint's corner (decimate)."""
        Q = np.asarray(Q, dtype=float).reshape(-1, self.robot.dof)
        E = np.asarray(E, dtype=float).reshape(len(Q))
        why = self.positioner_moves(E)
        if why:                                         # positioner fix 12: never accepted as a held-pair check
            return {"samples": int(len(Q)), "ok": False, "refused": why, "discrete_hits": 0, "swept_hits": 0,
                    "limits": 0, "below_floor": 0, "coarse_steps": 0, "collision_checked": self.coll,
                    "continuous": self.swept_ok}
        steps = np.max(np.abs(np.diff(Q, axis=0)), axis=1) if len(Q) > 1 else np.zeros(0)
        # a fixed table's angle jumps at an index while the arm holds (checked by the hold check, not here)
        esteps = np.abs(np.diff(E)) if len(E) > 1 and self.scene.e1_driven else np.zeros(len(steps))
        out = {"samples": int(len(Q)), "max_step_deg": float(np.degrees(max(steps.max(initial=0.0),
                                                                            esteps.max(initial=0.0)))),
               "limits": int(self.out_of_limits(Q, E).sum()), "below_floor": int(self.below(Q).sum()),
               "collision_checked": self.coll, "continuous": self.swept_ok}
        coarse = int(np.sum(np.maximum(steps, esteps) > self.step + 1e-6))
        out["coarse_steps"] = coarse
        disc = 0
        sw = 0
        if out["limits"] == 0 and out["below_floor"] == 0 and coarse == 0:
            # every sample discretely first (cheap: a contact usually shows here and refuses the link at once), then
            # the continuous check between samples kept at <= step apart (straight TCP moves are sampled far
            # finer than the joint step; their kept samples stay within it)
            for k in range(len(Q)):
                if not self.free(Q[k], E[k]):
                    disc += 1
                    break
            if disc == 0:
                keep = self.decimate(Q, E, must)
                out["swept_segments"] = len(keep) - 1
                for a, b in zip(keep[:-1], keep[1:]):
                    if not self.swept_free(Q[a], Q[b], E[a], E[b]):
                        sw += 1
                        break                                                # one contact refuses the link
        out["discrete_hits"] = disc
        out["swept_hits"] = sw
        out["ok"] = (coarse == 0 and out["limits"] == 0 and out["below_floor"] == 0 and disc == 0 and sw == 0)
        return out

    def decimate(self, Q, E, must=None) -> List[int]:
        """Indices of samples kept so that no joint (or a driven table) moves more than `step` between kept
        neighbours; the first and the last are kept, and every index in `must`."""
        n = len(Q)
        if n < 3:
            return list(range(n))
        must = set() if must is None else {int(v) for v in must}
        drv = self.scene.e1_driven
        keep = [0]
        for k in range(1, n):
            a = keep[-1]
            if k in must:
                d = float(np.max(np.abs(Q[k] - Q[a])))
                if drv:
                    d = max(d, abs(float(E[k] - E[a])))
                if d > self.step + 1e-9 and k - 1 > a:
                    keep.append(k - 1)
                keep.append(k)
                continue
            d = float(np.max(np.abs(Q[k] - Q[a])))
            if drv:
                d = max(d, abs(float(E[k] - E[a])))
            if not drv and abs(float(E[k] - E[k - 1])) > 1e-12:     # a fixed table's index: keep both sides
                if k - 1 > a:
                    keep.append(k - 1)
                keep.append(k)
                continue
            if d > self.step + 1e-9 and k - 1 > a:
                keep.append(k - 1)
        if keep[-1] != n - 1:
            keep.append(n - 1)
        return keep

    def edge_ok(self, a, b, ea, eb, swept: bool = False) -> bool:
        """A straight joint-space edge: limits, guard and collision at <= step (discrete, or continuous). The samples
        (or the segments between them) are checked in options.edge_order: "spread" (the far end, the middle, then
        the midpoints of the halves; a blocked edge usually fails on its first or second check) or "start" (from the
        start, the order before 2026-11-21). Every check is the same and the first failure ends the edge, so the
        answer does not depend on the order."""
        Q, E = self.densify([a, b], [ea, eb])
        if self.out_of_limits(Q, E).any() or self.below(Q).any():
            return False
        order = _spread_order(len(Q)) if self.opt.edge_order == "spread" else range(1, len(Q))
        if swept:
            return all(self.swept_free(Q[k - 1], Q[k], E[k - 1], E[k]) for k in order)
        return all(self.free(Q[k], E[k]) for k in order)


_SPREAD: Dict[int, Tuple[int, ...]] = {}


def _spread_order(n: int) -> Tuple[int, ...]:
    """Indices 1 .. n-1 of an edge's n samples (sample 0 is its start, already checked) in a spread order: n-1, then
    the middle of 0 .. n-1, then the middles of the two halves, breadth first (van der Corput style, as VAMP's rake
    spreads its first samples over the whole edge). Each index once."""
    got = _SPREAD.get(n)
    if got is not None:
        return got
    if n < 2:
        out: Tuple[int, ...] = ()
    else:
        seq = [n - 1]
        queue = [(0, n - 1)]
        while queue:
            nxt = []
            for lo, hi in queue:
                if hi - lo > 1:
                    m = (lo + hi) // 2
                    seq.append(m)
                    nxt += [(lo, m), (m, hi)]
            queue = nxt
        out = tuple(seq)
    if len(_SPREAD) < 4096:
        _SPREAD[n] = out
    return out


# ---------------------------------------------------------------------------------------------------- helpers
def _timing(W, E, kinds, robot, scene: LinkScene, opt: LinkOptions, driven: bool) -> Tuple[float, np.ndarray]:
    """Arrival time at each posted waypoint (lithocam.timelaw, rest to rest)."""
    from . import timelaw
    W = np.asarray(W, dtype=float)
    if len(W) < 2:
        return 0.0, np.zeros(len(W))
    v = np.asarray(scene.vmax if scene.vmax is not None and len(scene.vmax) == W.shape[1] else
                   np.ones(W.shape[1]), dtype=float) * float(opt.speed_fraction)
    a = np.asarray(opt.acc, dtype=float) if opt.acc is not None else v / ACC_TIME_S
    P = W
    if driven and E is not None:
        P = np.hstack([W, np.asarray(E, dtype=float)[:, None]])
        v = np.append(v, scene.e1_speed)
        a = np.append(a, scene.e1_speed / ACC_TIME_S)
    t = [0.0]
    for k in range(1, len(P)):
        seg = float(timelaw.path_times(P[k - 1:k + 1], v, np.broadcast_to(a, v.shape), opt.law)[-1])
        if kinds[k] == "movel":
            L = float(np.linalg.norm(robot.tcp(W[k])[:3, 3] - robot.tcp(W[k - 1])[:3, 3])) * 1000.0
            seg = max(seg, L / max(opt.linear_speed_mm_s, 1e-9))
        t.append(t[-1] + seg)
    return t[-1], np.asarray(t)


def _line_samples(robot, A, B, q0, step_mm: float = 5.0, step_rad: float = math.radians(2)):
    """TCP poses on the straight line A -> B (rotation about a fixed axis), solved from q0 one after the other.
    Returns (Q, ok) with Q[0] = q0."""
    from .studio.analytic_ik import solve_path
    from .studio.kinematics import rotation_error
    from .studio.program import interp_pose
    d = float(np.linalg.norm(B[:3, 3] - A[:3, 3])) * 1000.0
    ang = float(np.linalg.norm(rotation_error(A[:3, :3], B[:3, :3])))
    # the same 1e-9 guard as the joint sampling (lines 750, 770): a length that is a whole number of steps gives the
    # same count on every platform (a 1-ulp libm sin difference flipped ceil(4.0) between Windows and Linux)
    n = max(1, int(math.ceil(max(d / step_mm, ang / step_rad) - 1e-9)))
    poses = [interp_pose(A, B, t) for t in np.linspace(0, 1, n + 1)[1:]]
    qs, oks = solve_path(robot, poses, q0)
    return np.vstack([np.asarray(q0, float)[None], np.asarray(qs)]), bool(all(oks))


def _refine_line(robot, A, B, q0, chk: _Checker, max_jump: float = math.radians(20)):
    """A straight TCP line sampled until no joint step exceeds the check step; None when it flips (a joint jump
    above max_jump between neighbouring samples: a branch change or a singularity) or a pose is out of reach."""
    step_mm, step_rad = 5.0, math.radians(2)
    for _ in range(4):
        Q, ok = _line_samples(robot, A, B, q0, step_mm, step_rad)
        if not ok:
            return None
        st = np.max(np.abs(np.diff(Q, axis=0)), axis=1) if len(Q) > 1 else np.zeros(0)
        if st.size and st.max() > max_jump:
            return None
        if not st.size or st.max() <= chk.step + 1e-9:
            return Q
        f = float(st.max() / chk.step)
        step_mm, step_rad = step_mm / f, step_rad / f
    return None


@contextlib.contextmanager
def _quiet(enabled: bool):
    """Redirect the process's stderr (fd 2) to the null device: the native planners log there."""
    if not enabled:
        yield
        return
    try:
        fd = os.dup(2)
    except OSError:
        yield
        return
    try:
        with open(os.devnull, "w") as nul:
            os.dup2(nul.fileno(), 2)
            try:
                yield
            finally:
                os.dup2(fd, 2)
    finally:
        os.close(fd)


def ompl_available() -> bool:
    try:
        import tesseract_robotics.tesseract_motion_planners_ompl  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------------------------------- tiers
def _tier1(robot, chk, qs, qg, es, eg, opt, scene, hold_check):
    """Direct link. Returns (W, E, kinds, Q, Es, engine, checks, reason, index_at)."""
    out = []
    A, B = robot.tcp(qs), robot.tcp(qg)
    idx = 0 if hold_check is not None else None     # a fixed table turns before the move (after waypoint 0)
    if hold_check is not None:                      # fixed table index: hold at the start while it turns
        bad = hold_check(qs)
        if bad:
            return None, "table index: the start configuration touches the part at table {:.0f} deg".format(bad)
    if opt.linear and (not scene.e1_driven or abs(es - eg) < 1e-12):
        Q = _refine_line(robot, A, B, qs, chk)
        if Q is not None and np.max(np.abs(Q[-1] - qg)) < 1e-4:
            E = np.full(len(Q), eg)
            c = chk.verify(Q, E)
            if c["ok"]:
                return ((np.vstack([qs, qg]), np.array([es, eg]), ["start", "movel"], Q, E, "linear", c, idx), "")
            out.append("straight line: " + _why(c))
        else:
            out.append("straight line: out of reach, a joint flip or another IK branch at the end")
    e0 = es if scene.e1_driven else eg
    Q, E = chk.densify([qs, qg], [e0, eg])
    c = chk.verify(Q, E)
    if c["ok"]:
        return (np.vstack([qs, qg]), np.array([es, eg]), ["start", "movej"], Q, E, "joint", c, idx), ""
    out.append("joint move: " + _why(c))
    return None, "; ".join(out)


def _why(c) -> str:
    parts = []
    if c.get("limits"):
        parts.append("{} samples outside the joint or table limits".format(c["limits"]))
    if c.get("below_floor"):
        parts.append("{} samples under the stock bottom (table)".format(c["below_floor"]))
    if c.get("discrete_hits"):
        parts.append("contact at a sample (discrete check)")
    if c.get("swept_hits"):
        parts.append("contact between samples (continuous check)" if c.get("continuous", True) else
                     "the motion between samples is not proven (the collision backend has no continuous check)")
    if c.get("coarse_steps"):
        parts.append("{} steps above the check step".format(c["coarse_steps"]))
    return ", ".join(parts) or "refused"


def _lift(robot, chk, q, scene, opt):
    """Retract along the tool axis by retract_mm, then rise along the work z axis to the safe height (top of stock
    and part + clearance). Returns (Q samples from q to the lifted configuration, indices of the waypoint ends in Q
    starting with 0) or None when a pose is out of reach or the line flips."""
    W = np.asarray(scene.work, dtype=float)
    up = W[:3, 2]
    safe = (scene.top_mm + opt.clearance_mm) / 1000.0
    T0 = robot.tcp(q)
    R = T0.copy()
    R[:3, 3] = T0[:3, 3] - T0[:3, 2] * opt.retract_mm / 1000.0
    zR = float((np.linalg.inv(W) @ R)[2, 3])
    U = R.copy()
    U[:3, 3] = R[:3, 3] + up * max(0.0, safe - zR)
    Qs = [np.asarray(q, float)[None]]
    ends = [0]
    cur = np.asarray(q, float)
    for A, B in ((T0, R), (R, U)):
        if np.linalg.norm(B[:3, 3] - A[:3, 3]) < 1e-9:
            continue
        Q = _refine_line(robot, A, B, cur, chk)
        if Q is None:
            return None
        Qs.append(Q[1:])
        ends.append(ends[-1] + len(Q) - 1)
        cur = Q[-1]
    return np.vstack(Qs), ends


def _tier2(robot, chk, qs, qg, es, eg, opt, scene, hold_check):
    """Retract, rise to the safe height, across, down, approach. Posted: straight moves, the across a straight
    move when it lands on the goal side's configuration, else a joint move."""
    up_s = _lift(robot, chk, qs, scene, opt)
    if up_s is None:
        return None, "lift from the start: out of reach or a joint flip on the retract or the rise"
    up_g = _lift(robot, chk, qg, scene, opt)
    if up_g is None:
        return None, "lift above the goal: out of reach or a joint flip on the retract or the rise"
    Qa, ia = up_s
    Qb, ib = up_g
    qa, qb = Qa[-1], Qb[-1]
    if hold_check is not None:
        bad = hold_check(qa)
        if bad:
            return None, "table index: the lifted configuration touches the part at table {:.0f} deg".format(bad)
    driven = scene.e1_driven
    across = "movej"
    Qx = Ex = None
    if not driven or abs(es - eg) < 1e-12:
        L = _refine_line(robot, robot.tcp(qa), robot.tcp(qb), qa, chk)
        if L is not None and np.max(np.abs(L[-1] - qb)) < 1e-4:
            Qx, Ex, across = L, np.full(len(L), eg), "movel"
    if Qx is None:
        Qx, Ex = chk.densify([qa, qb], [es if driven else eg, eg])
    Qd = Qb[::-1]                                   # the goal's lift reversed: down and approach
    Q = np.vstack([Qa, Qx[1:], Qd[1:]])
    E = np.concatenate([np.full(len(Qa), es), Ex[1:], np.full(len(Qd) - 1, eg)])
    # the corners of the pattern are kept by the continuous check (2026-11-22): a chord between kept samples never
    # cuts across a posted waypoint
    n_a, n_x = len(Qa) - 1, len(Qx) - 1
    must = list(ia) + [n_a + n_x] + [n_a + n_x + (len(Qb) - 1 - i) for i in ib]
    c = chk.verify(Q, E, must=must)
    if not c["ok"]:
        return None, "pattern at {:.0f} mm: {}".format(scene.top_mm + opt.clearance_mm, _why(c))
    W = [qs] + [Qa[i] for i in ia[1:]]
    kinds = ["start"] + ["movel"] * (len(W) - 1)
    Ew = [es] * len(W)
    index_at = len(W) - 1 if hold_check is not None else None
    W.append(qb)
    kinds.append(across)
    Ew.append(eg)
    for i in reversed(ib[:-1]):                     # the goal side's waypoints from the top down to the goal
        W.append(Qb[i])
        kinds.append("movel")
        Ew.append(eg)
    W, kinds, Ew = _dedupe(W, kinds, Ew)
    return (np.asarray(W), np.asarray(Ew), kinds, Q, E, "pattern", c, index_at), ""


def _dedupe(W, kinds, E):
    oW, oK, oE = [W[0]], [kinds[0]], [E[0]]
    for q, k, e in zip(W[1:], kinds[1:], E[1:]):
        if np.max(np.abs(np.asarray(q) - oW[-1])) < 1e-9 and abs(e - oE[-1]) < 1e-12:
            continue
        oW.append(q)
        oK.append(k)
        oE.append(e)
    return oW, oK, oE


def _rrt_connect(chk, a, b, lo, hi, rng, step, deadline, max_nodes, edge, max_extends=None, stats=None):
    """RRT-Connect (Kuffner and LaValle 2000) between a and b in the box lo..hi. edge(x, y) -> bool. Returns the
    path as a list of configurations or None. Stops at `deadline` (perf_counter time; None = none), at max_nodes tree
    nodes, or after max_extends edge checks counted in stats["extends"] (None = no limit; the count goes on from the
    value stats holds). stats["stop"] says why it stopped."""
    stats = {} if stats is None else stats
    stats.setdefault("extends", 0)
    edge_raw = edge

    def edge(x, y):                                      # noqa: F811 - every edge check is counted
        stats["extends"] += 1
        return edge_raw(x, y)
    dim = len(a)
    trees = [([np.asarray(a, float)], [-1]), ([np.asarray(b, float)], [-1])]
    arrays = [np.asarray(a, float)[None].copy(), np.asarray(b, float)[None].copy()]

    def nearest(t, x):
        A = arrays[t]
        return int(np.argmin(np.sum((A - x) ** 2, axis=1)))

    def add(t, x, parent):
        trees[t][0].append(x)
        trees[t][1].append(parent)
        arrays[t] = np.vstack([arrays[t], x[None]])
        return len(trees[t][0]) - 1

    def extend(t, x):
        """One step of tree t towards x: (status, index) with status 'reached', 'advanced' or 'trapped'."""
        i = nearest(t, x)
        y = trees[t][0][i]
        d = x - y
        m = float(np.max(np.abs(d)))
        if m < 1e-12:
            return "reached", i
        new = x if m <= step else y + d * (step / m)
        if not edge(y, new):
            return "trapped", i
        j = add(t, new, i)
        return ("reached" if m <= step else "advanced"), j

    def path_to_root(t, i):
        out = []
        while i >= 0:
            out.append(trees[t][0][i])
            i = trees[t][1][i]
        return out

    if edge(a, b):
        stats["stop"] = "found"
        return [np.asarray(a, float), np.asarray(b, float)]
    t = 0
    while True:
        if deadline is not None and time.perf_counter() >= deadline:
            stats["stop"] = "deadline"
            break
        if len(arrays[0]) + len(arrays[1]) >= max_nodes:
            stats["stop"] = "nodes"
            break
        if max_extends is not None and stats["extends"] >= max_extends:
            stats["stop"] = "extends"
            break
        x = lo + rng.random(dim) * (hi - lo)
        st, i = extend(t, x)
        if st != "trapped":
            xn = trees[t][0][i]
            o = 1 - t
            while True:                                  # connect: the other tree steps towards xn until stopped
                so, j = extend(o, xn)
                if so != "advanced":
                    break
            if so == "reached":
                pa = path_to_root(t, i)[::-1]
                pb = path_to_root(o, j)
                path = pa + pb[1:] if np.max(np.abs(pb[0] - pa[-1])) < 1e-12 else pa + pb
                stats["stop"] = "found"
                return path if t == 0 else path[::-1]
        t = 1 - t
    return None


def _shortcut(path, chk, E_of, rng, iters, swept=False):
    """Shortcut smoothing: random pairs of path points joined directly when the edge is clear, then a greedy pass
    from the start. E_of(q) gives the table angle coordinate when the path carries one. Edges are checked
    discretely at <= step (swept=False, the final verification sweeps the result) or continuously."""
    P = [np.asarray(p, float) for p in path]

    def ok(x, y):
        ex, ey = E_of(x), E_of(y)
        return chk.edge_ok(x[:chk.robot.dof], y[:chk.robot.dof], ex, ey, swept=swept)

    for _ in range(int(iters)):
        if len(P) < 3:
            break
        i, j = sorted(rng.choice(len(P), 2, replace=False))
        if j - i < 2:
            continue
        if ok(P[i], P[j]):
            P = P[:i + 1] + P[j:]
    out, i = [P[0]], 0
    while i < len(P) - 1:
        j = len(P) - 1
        while j > i + 1 and not ok(P[i], P[j]):
            j -= 1
        out.append(P[j])
        i = j
    return out


def _program_points(prog, _between=None):
    """Joint positions of every move in a Tesseract program (state or joint waypoints)."""
    from tesseract_robotics.tesseract_command_language import (InstructionPoly_as_MoveInstructionPoly,
                                                               WaypointPoly_as_JointWaypointPoly,
                                                               WaypointPoly_as_StateWaypointPoly)
    pts = []
    for ins in prog.flatten():
        # The SWIG cast returns an owning copy and getWaypoint() a reference into it: keep the copy alive while wp is
        # used (chained, the copy is freed at the end of the statement and wp dangles).
        mv = InstructionPoly_as_MoveInstructionPoly(ins)
        wp = mv.getWaypoint()
        if _between is not None:
            _between()                      # test hook: churn the heap between the cast and the use
        if wp.isStateWaypoint():
            pts.append(np.asarray(WaypointPoly_as_StateWaypointPoly(wp).getPosition(), float).flatten())
        elif wp.isJointWaypoint():
            pts.append(np.asarray(WaypointPoly_as_JointWaypointPoly(wp).getPosition(), float).flatten())
    return pts


def _ompl(chk, robot, backend, qa, qb, e, opt):
    """OMPL RRTConnect through the tesseract-robotics wheel on the backend's cell; returns joint waypoints or None."""
    from tesseract_robotics.tesseract_command_language import (CompositeInstruction, InstructionPoly_as_MoveInstructionPoly,
                                                               InstructionPoly_wrap_MoveInstruction, JointWaypoint,
                                                               MoveInstruction, MoveInstructionType_FREESPACE,
                                                               WaypointPoly_as_JointWaypointPoly,
                                                               WaypointPoly_as_StateWaypointPoly,
                                                               WaypointPoly_wrap_JointWaypoint)
    from tesseract_robotics.tesseract_common import ManipulatorInfo, ProfileDictionary
    from tesseract_robotics.tesseract_motion_planners import PlannerRequest
    from tesseract_robotics.tesseract_motion_planners_ompl import OMPLMotionPlanner, OMPLRealVectorMoveProfile
    cell = getattr(backend, "cell", None)
    if cell is None:
        return None, "the backend has no Tesseract cell"
    chk.place(e)
    names = list(cell.joint_names)
    if cell.ext_joints:
        cell.env.setState(names + list(cell.ext_joints), np.concatenate([np.asarray(qa, float), [float(e)]]))
    else:
        cell.env.setState(names, np.asarray(qa, float))
    mi = ManipulatorInfo()
    mi.tcp_frame, mi.manipulator, mi.working_frame = "tool0", "manipulator", "base_link"

    def program(points):
        p = CompositeInstruction("DEFAULT")
        p.setManipulatorInfo(mi)
        for q in points:
            w = WaypointPoly_wrap_JointWaypoint(JointWaypoint(names, np.asarray(q, dtype=np.float64)))
            p.append(InstructionPoly_wrap_MoveInstruction(MoveInstruction(w, MoveInstructionType_FREESPACE,
                                                                          "DEFAULT")))
        return p

    ns = "OMPLMotionPlannerTask"
    prof = ProfileDictionary()
    prof.addProfile(ns, "DEFAULT", OMPLRealVectorMoveProfile())
    req = PlannerRequest()
    req.instructions = program([qa, qb])
    req.env = cell.tesseract_env() if hasattr(cell, "tesseract_env") else cell.env   # refuses on set-up errors
    req.profiles = prof
    with _quiet(opt.quiet):
        res = OMPLMotionPlanner(ns).solve(req)
    if not res.successful:
        return None, "OMPL RRTConnect: " + str(getattr(res, "message", "no solution"))
    pts = _program_points(res.results)
    smooth = None
    if opt.trajopt:
        try:
            from tesseract_robotics.tesseract_motion_planners_simple import generateInterpolatedProgram
            from tesseract_robotics.tesseract_motion_planners_trajopt import (TrajOptDefaultCompositeProfile,
                                                                              TrajOptDefaultMoveProfile,
                                                                              TrajOptMotionPlanner)
            tns = "TrajOptMotionPlannerTask"
            tp = ProfileDictionary()
            tp.addProfile(tns, "DEFAULT", TrajOptDefaultMoveProfile())
            tp.addProfile(tns, "DEFAULT", TrajOptDefaultCompositeProfile())
            treq = PlannerRequest()
            with _quiet(opt.quiet):
                treq.instructions = generateInterpolatedProgram(res.results, cell.env, 3.14, 1.0, 3.14, 10)
                treq.env = cell.tesseract_env() if hasattr(cell, "tesseract_env") else cell.env
                treq.profiles = tp
                tres = TrajOptMotionPlanner(tns).solve(treq)
            if tres.successful:
                smooth = _program_points(tres.results)
        except Exception:  # noqa: BLE001 - TrajOpt is an optional smoothing step; OMPL's path stands without it
            smooth = None
    return (pts, smooth), ""


def _tier3(robot, backend, chk, qs, qg, es, eg, opt, scene, hold_check, lifted):
    """Sampling-based plan. With a fixed-table index the robot first lifts (if it can) and holds there."""
    rng = np.random.default_rng(int(opt.seed))
    driven = scene.e1_driven and abs(es - eg) > 1e-12
    pre_Q, pre_W, pre_K, pre_at = None, [qs], ["start"], [0]
    q0 = np.asarray(qs, float)
    index_at = None
    if hold_check is not None:
        cand = []
        if lifted is not None:
            cand.append(lifted)
        cand.append((np.asarray(qs, float)[None], [0]))
        for Qa, ia in cand:
            c = chk.verify(Qa, np.full(len(Qa), es)) if len(Qa) > 1 else {"ok": True}
            if c["ok"] and not hold_check(Qa[-1]):
                pre_Q = Qa
                pre_at = [int(i) for i in ia]
                pre_W = [Qa[i] for i in ia]
                pre_K = ["start"] + ["movel"] * (len(pre_W) - 1)
                q0 = Qa[-1]
                break
        else:
            return None, "table index: no hold configuration clear of the part while the table turns"
        index_at = len(pre_W) - 1
    engine = opt.engine
    if engine == "auto":
        engine = "ompl" if (ompl_available() and getattr(backend, "cell", None) is not None and not driven) \
            else "rrtc"
    if engine == "ompl" and driven:
        engine = "rrtc"                                  # the wheel plans the manipulator group, not the table
    e_fix = eg
    path = None
    used = engine
    if engine == "ompl":
        r, why = _ompl(chk, robot, backend, q0, qg, e_fix, opt)
        if r is None:
            return None, why
        raw, smooth = r
        cands = []
        if smooth:
            cands.append(("ompl+trajopt", smooth))
        cands.append(("ompl", raw))
        whys = []
        for name, pts in cands:
            pts = [np.asarray(p, float) for p in pts]
            pts[0], pts[-1] = np.asarray(q0, float), np.asarray(qg, float)
            P = _shortcut(pts, chk, lambda x: e_fix, rng, opt.shortcut_iters)
            Q, E, at_ = chk.densify_at(P, np.full(len(P), e_fix))
            c = chk.verify(Q, E, must=at_)
            if c["ok"]:
                path, used, c_ompl = P, name, c
                break
            whys.append("{}: {}".format(name, _why(c)))
        if path is None:
            return None, "OMPL path refused by the verification ({})".format("; ".join(whys))
    else:
        lo_l, hi_l = np.asarray(robot.lower, float), np.asarray(robot.upper, float)
        a = np.asarray(q0, float)
        b = np.asarray(qg, float)
        if driven:
            a = np.append(a, es)
            b = np.append(b, eg)
            lo_l = np.append(lo_l, scene.e1_limits[0])
            hi_l = np.append(hi_l, scene.e1_limits[1])
        dof = robot.dof

        def E_of(x):
            return float(x[dof]) if driven else e_fix

        def edge(x, y):
            return chk.edge_ok(x[:dof], y[:dof], E_of(x), E_of(y), swept=False)

        # the node caps end the search (so a seed gives one plan). On top: a count of edge checks (tier3_budget
        # "extends": deterministic) or a wall-clock deadline (tier3_budget "deadline", the rule before 2026-11-17;
        # its refusals depend on machine load)
        by_extends = str(opt.tier3_budget) == "extends"
        t3 = chk.t3 = {"mode": "extends" if by_extends else "deadline", "extends": 0, "stop": "",
                       "extends_swept": 0, "stop_swept": ""}
        t_start = time.perf_counter()
        deadline = None if by_extends else time.perf_counter() + float(opt.budget_s)
        max_ext = int(opt.rrt_max_extends) if by_extends else None
        pad = math.radians(opt.rrt_pad_deg)
        st1 = {"extends": 0}
        for box, cap in (("pad", opt.rrt_max_nodes // 2), ("full", opt.rrt_max_nodes)):
            if box == "pad":
                lo = np.maximum(lo_l, np.minimum(a, b) - pad)
                hi = np.minimum(hi_l, np.maximum(a, b) + pad)
            else:
                lo, hi = lo_l, hi_l
            raw = _rrt_connect(chk, a, b, lo, hi, rng, math.radians(opt.rrt_step_deg), deadline, cap, edge, max_ext,
                               st1)
            if raw is not None or st1.get("stop") in ("deadline", "extends"):
                break
        t3.update(extends=st1["extends"], stop=st1.get("stop", ""), seconds=time.perf_counter() - t_start)
        if raw is None:
            return None, "RRT-Connect: no path within {} nodes or {}".format(
                opt.rrt_max_nodes, "{} edge checks".format(max_ext) if by_extends else "{:g} s".format(opt.budget_s))
        path = _shortcut(raw, chk, E_of, rng, opt.shortcut_iters)
    dof = robot.dof

    def assemble(path):
        """(waypoints, their table angles, samples, sample angles, the samples that are posted waypoints)."""
        W = [np.asarray(p[:dof], float) for p in path]
        Ep = [float(p[dof]) if (engine == "rrtc" and driven) else e_fix for p in path]
        Qm, Em, at = chk.densify_at(W, Ep)
        if pre_Q is not None and len(pre_Q) > 1:
            n0 = len(pre_Q) - 1
            return (W, Ep, np.vstack([pre_Q, Qm[1:]]), np.concatenate([np.full(len(pre_Q), es), Em[1:]]),
                    list(pre_at) + [n0 + i for i in at])
        return W, Ep, Qm, Em, at

    # the continuous check keeps every posted waypoint (2026-11-22, planner6): until then it checked the chord
    # between samples one check step apart, and such a chord could cut across a waypoint. The path the tree had
    # checked edge by edge was then refused for a motion it does not make (head and fold, one-sided mesh; counts in
    # docs/STATUE_MILLING.md), and a chord could pass where a leg does not.
    W, Ep, Qall, Eall, at = assemble(path)
    if engine == "ompl" and (pre_Q is None or len(pre_Q) <= 1):
        c = c_ompl                                   # these samples were verified when the candidate was chosen
    else:
        c = chk.verify(Qall, Eall, must=at)
    if not c["ok"] and engine == "rrtc":
        # the tree and the shortcuts check edges discretely at <= step; when the continuous check finds a contact
        # between samples, join the raw tree path again with continuously checked edges and verify once more
        path = _shortcut(raw, chk, (lambda x: float(x[dof]) if driven else e_fix), rng, 0, swept=True)
        W, Ep, Qall, Eall, at = assemble(path)
        c = chk.verify(Qall, Eall, must=at)
        if not c["ok"] and chk.swept_ok:
            # a raw tree edge itself grazes the part between its samples (the joins above cannot remove it): grow a
            # new tree whose every edge is checked continuously, within a budget of its own (2026-11-16: all 70
            # refused links of the statue region loop ended here)
            def edge_sw(x, y):
                return chk.edge_ok(x[:dof], y[:dof], E_of(x), E_of(y), swept=True)
            st2 = {"extends": 0}
            raw2 = _rrt_connect(chk, a, b, lo_l, hi_l, rng, math.radians(opt.rrt_step_deg),
                                None if by_extends else time.perf_counter() + float(opt.budget_s), opt.rrt_max_nodes,
                                edge_sw, int(opt.rrt_max_extends_swept) if by_extends else None, st2)
            t3.update(extends_swept=st2["extends"], stop_swept=st2.get("stop", ""),
                      seconds=time.perf_counter() - t_start)
            if raw2 is not None:
                path = _shortcut(raw2, chk, E_of, rng, opt.shortcut_iters, swept=True)
                W, Ep, Qall, Eall, at = assemble(path)
                c = chk.verify(Qall, Eall, must=at)
                used = "rrtc swept"
    if not c["ok"]:
        return None, "tier 3 path refused: " + _why(c)
    Wp = list(pre_W) + W[1:]
    Kp = list(pre_K) + ["movej"] * (len(W) - 1)
    Ew = [es if hold_check is not None else Ep[0]] * len(pre_W) + Ep[1:]
    return (np.asarray(Wp), np.asarray(Ew), Kp, Qall, Eall, used, c, index_at), ""


def _rz(phi: float) -> np.ndarray:
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _solve_chain(robot, pose_at, n0: int, q0, step: float, max_jump: float = math.radians(20)):
    """Joints of the poses pose_at(t), t in (0, 1], solved in order from q0 (closed form, each from the one before),
    sampled finer until no joint moves more than `step` between samples. None when a pose is out of reach or the
    joints jump by more than max_jump (a flip). Returns (Q with q0 first, t with 0 first)."""
    from .studio.analytic_ik import solve_path
    n = max(1, int(n0))
    for _ in range(6):
        t = np.linspace(0.0, 1.0, n + 1)
        qs, oks = solve_path(robot, [pose_at(x) for x in t[1:]], np.asarray(q0, float))
        if not all(oks):
            return None
        Q = np.vstack([np.asarray(q0, float)[None], np.asarray(qs, float)])
        st = np.max(np.abs(np.diff(Q, axis=0)), axis=1)
        if st.max(initial=0.0) > max_jump:
            return None
        if st.max(initial=0.0) <= step + 1e-9:
            return Q, t
        n = int(math.ceil(n * st.max() / step)) + 1
        if n > 20000:
            return None
    return None


def _dp_keep(X, tol: float) -> List[int]:
    """Douglas-Peucker indices of the rows of X (joint and table vectors): a row is dropped when it lies within tol
    (Euclidean) of the straight joint move between the kept rows around it. The first and the last are kept."""
    n = len(X)
    if n < 3:
        return list(range(n))
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        d = X[j] - X[i]
        L2 = float(d @ d)
        Y = X[i + 1:j] - X[i]
        t = np.clip(Y @ d / L2, 0.0, 1.0) if L2 > 0 else np.zeros(len(Y))
        dev = np.linalg.norm(Y - t[:, None] * d[None, :], axis=1)
        m = int(np.argmax(dev))
        if dev[m] > tol:
            keep[i + 1 + m] = True
            stack += [(i, i + 1 + m), (i + 1 + m, j)]
    return [int(k) for k in np.nonzero(keep)[0]]


def _thin_verified(chk, Q, E, tol: float, max_checks: int) -> Tuple[List[int], int]:
    """Indices of the constructed samples posted as waypoints. Q, E: a constructed link that passed the verification
    with every sample a waypoint. The Douglas-Peucker waypoints (_dp_keep, tol rad) are tried; each thinned joint move
    (one that skips constructed samples) must pass the verification on its own, else it is split at its farthest
    constructed sample and the halves are tried again; a move of two neighbouring samples is a piece of the verified
    link. After max_checks verifications the remaining moves keep every constructed sample. Never posts an
    unverified move. Returns (indices, verifications spent)."""
    drv = chk.scene.e1_driven
    X = np.c_[Q, E[:, None]] if drv else np.asarray(Q)
    keep = _dp_keep(X, tol)
    out = [0]
    spent = 0

    def seg(i, j):
        nonlocal spent
        if j <= i + 1:
            out.append(j)
            return
        if spent >= max_checks:
            out.extend(range(i + 1, j + 1))
            return
        spent += 1
        Qd, Ed = chk.densify(Q[[i, j]], E[[i, j]])
        if chk.verify(Qd, Ed)["ok"]:
            out.append(j)
            return
        d = X[j] - X[i]
        Y = X[i + 1:j] - X[i]
        L2 = float(d @ d)
        t = np.clip(Y @ d / L2, 0.0, 1.0) if L2 > 0 else np.zeros(len(Y))
        m = i + 1 + int(np.argmax(np.linalg.norm(Y - t[:, None] * d[None, :], axis=1)))
        seg(i, m)
        seg(m, j)
    for a, b in zip(keep[:-1], keep[1:]):
        seg(a, b)
    return out, spent


def _tier_clearance(robot, chk, qs, qg, es, eg, opt, scene, hold_check):
    """Clearance link (statue_links DESIGN.md): retract along the tool axis to a cylinder about the table axis
    outside everything on the table, travel on it (the table turning from the start's angle to the goal's), approach
    along the tool axis. Built, then accepted only through _Checker.verify like every other tier. The shell over the
    sector the travel sweeps is tried before the shell over the whole turn (the shorter retract first; 2026-11-21).
    Returns the tier tuple or (None, why)."""
    sh = scene.shell
    if sh is None:
        return None, "no shell"
    if hold_check is not None or (not scene.e1_driven and abs(es - eg) > 1e-12):
        return None, "a fixed-table index (the arm waits while the table turns): not built"
    whys = []
    for sector in ((True, False) if opt.clearance_sector and sh.rbin is not None else (False,)):
        r, why = _clearance_build(robot, chk, qs, qg, es, eg, opt, scene, sector)
        if r is not None:
            if whys:
                r[6]["clearance"]["tried"] = whys
            return r, ""
        if why != "same shell":                         # a sector as wide as the whole turn: not tried twice
            whys.append(("sector: " if sector else "full turn: ") + why)
        if why.startswith("the tool axis does not point out"):
            break                                       # the larger shell cannot change the axis
    return None, "; ".join(whys)


def _clearance_build(robot, chk, qs, qg, es, eg, opt, scene, sector: bool):
    """One clearance link on the full-turn shell (sector False) or on the shell over the sector the travel sweeps
    (sector True). Returns the tier tuple or (None, why)."""
    sh = scene.shell
    W = np.asarray(scene.work, dtype=float)
    Wr, Wt = W[:3, :3], W[:3, 3]
    clear = float(opt.clearance_mm)
    band = float(opt.clearance_band_mm) if opt.clearance_band_mm is not None else \
        float(np.linalg.norm(np.asarray(robot.tcp_offset, float)[:3, 3])) * 1000.0
    Ts, Tg = robot.tcp(qs), robot.tcp(qg)
    ps, Rs = Wr.T @ (Ts[:3, 3] - Wt) * 1000.0, Wr.T @ Ts[:3, :3]      # work frame, mm
    pg, Rg = Wr.T @ (Tg[:3, 3] - Wt) * 1000.0, Wr.T @ Tg[:3, :3]
    a_s, a_g = -Rs[:, 2], -Rg[:, 2]                                   # tool axis, tip to holder
    e_turn = (eg - es) if scene.e1_driven else 0.0

    def leave(p, a, R, top):
        """Distance along a from p to the outside of the shell (cylinder R, top plane), inf when it never leaves."""
        pxy, axy = p[:2], a[:2]
        A, B, C = float(axy @ axy), 2.0 * float(pxy @ axy), float(pxy @ pxy) - R * R
        d_cyl = 0.0 if C >= 0 else ((-B + math.sqrt(max(B * B - 4 * A * C, 0.0))) / (2 * A) if A > 1e-12 else
                                    math.inf)
        d_top = 0.0 if p[2] >= top else ((top - p[2]) / a[2] if a[2] > 1e-9 else math.inf)
        return min(d_cyl, d_top)

    def arc_of(S, G):
        """The table-frame sector the travel sweeps from S to G (work frame points): start angle, signed sweep."""
        phs_, phg_ = math.atan2(S[1], S[0]), math.atan2(G[1], G[0])
        return phs_ - es, math.remainder(phg_ - phs_, 2 * math.pi) - e_turn

    zs = [ps[2], pg[2]]
    arc = arc_of(ps, pg) if sector else None
    R = top = 0.0
    ds = dg = math.inf
    done = False
    for _ in range(6):                       # the band (and the sector) include the shell points, which depend on R
        R = sh.radius(min(zs) - band, max(zs) + band, arc) + clear
        top = sh.top + clear
        ds, dg = leave(ps, a_s, R, top), leave(pg, a_g, R, top)
        if not (math.isfinite(ds) and math.isfinite(dg)):
            return None, "the tool axis does not point out of the shell (retract {}, approach {})".format(
                "ok" if math.isfinite(ds) else "inward", "ok" if math.isfinite(dg) else "inward")
        S1_, G1_ = ps + ds * a_s, pg + dg * a_g
        z_new = [ps[2], pg[2], S1_[2], G1_[2]]
        arc_new = arc_of(S1_, G1_) if sector else None
        settled = min(z_new) >= min(zs) - 1e-9 and max(z_new) <= max(zs) + 1e-9
        if sector:
            settled = (settled and abs(math.remainder(arc_new[0] - arc[0], 2 * math.pi)) < 1e-3
                       and abs(arc_new[1] - arc[1]) < 1e-3
                       and sh.radius(min(zs) - band, max(zs) + band, arc_new) + clear <= R + 1e-9)
        if settled:
            done = True
            break
        zs = [min(zs + z_new), max(zs + z_new)]
        arc = arc_new
    if not done:
        return None, "the shell's band did not settle"
    if sector:
        full = sh.radius(min(zs) - band, max(zs) + band) + clear
        if R >= full - 1e-6:
            return None, "same shell"
    if max(ds, dg) > float(opt.max_retract_mm):
        return None, "the shell is {:.0f} mm away along the tool axis (max_retract_mm {:g})".format(
            max(ds, dg), opt.max_retract_mm)
    S1, G1 = ps + ds * a_s, pg + dg * a_g

    def meridian(p):
        r = float(math.hypot(p[0], p[1]))
        if p[2] >= top - 1e-6 and r <= R + 1e-6:
            return r, max(p[2] - top, 0.0), 0.0          # on the top plane: (m, height over it, beyond R)
        return R + max(top - p[2], 0.0), 0.0, max(r - R, 0.0)

    phs, phg = math.atan2(S1[1], S1[0]), math.atan2(G1[1], G1[0])
    dphi = math.remainder(phg - phs, 2 * math.pi)
    ms, hs, os_ = meridian(S1)
    mg, hg, og = meridian(G1)
    Ls_, Lg_ = _rz(phs).T @ Rs, _rz(phg).T @ Rg          # the orientations in the shell's local frame
    from .studio.statue_ops import _rotmat, _rotvec
    rv = _rotvec((Ls_.T @ Lg_)[None])[0]

    def to_base(p_mm, Rw):
        T = np.eye(4)
        T[:3, :3] = Wr @ Rw
        T[:3, 3] = Wr @ (np.asarray(p_mm) / 1000.0) + Wt
        return T

    def retract_at(t):
        return to_base(ps + t * ds * a_s, Rs)

    def travel_at(t):
        ph = phs + t * dphi
        m = ms + t * (mg - ms)
        h = hs + t * (hg - hs)
        o = os_ + t * (og - os_)
        if m <= R:
            r, z = m, top + h
        else:
            r, z = R + o, top - (m - R)
        p = np.array([r * math.cos(ph), r * math.sin(ph), z])
        return to_base(p, _rz(ph) @ Ls_ @ _rotmat((rv * t)[None])[0])

    def approach_at(t):
        return to_base(pg + (1.0 - t) * dg * a_g, Rg)

    step = chk.step
    r1 = _solve_chain(robot, retract_at, math.ceil(ds / 5.0), qs, step)
    if r1 is None:
        return None, "retract to the shell: out of reach or a joint flip"
    L = abs(dphi) * R + abs(mg - ms) + abs(og - os_) + abs(hg - hs)
    n_tr = max(math.ceil(L / 5.0), math.ceil(float(np.linalg.norm(rv)) / math.radians(2)),
               math.ceil(abs(e_turn) / math.radians(2)), 1)
    r2 = _solve_chain(robot, travel_at, n_tr, r1[0][-1], step)
    if r2 is None:
        return None, "travel on the shell: out of reach or a joint flip"
    # the approach solved backward from the goal's joints (it must end on the goal's branch); where the travel
    # reaches the shell point on another branch, a joint move at the shell joins them (checked like the rest)
    rb = _solve_chain(robot, lambda t: approach_at(1.0 - t), math.ceil(dg / 5.0), qg, step)
    if rb is None:
        return None, "approach from the shell: out of reach or a joint flip"
    Q3 = rb[0][::-1]
    join = float(np.max(np.abs(Q3[0] - r2[0][-1])))
    back = False
    if join > step + 1e-9:
        # the travel reached the goal's shell point on another branch: solve it backward from the approach's shell
        # configuration too (2026-11-21); the smaller join is kept (zero when only the travel drifted off the branch)
        r2b = _solve_chain(robot, lambda t: travel_at(1.0 - t), n_tr, Q3[0], step)
        if r2b is not None:
            jb = float(np.max(np.abs(r2b[0][-1] - r1[0][-1])))
            if jb < join:
                r2 = (r2b[0][::-1], 1.0 - r2b[1][::-1])
                join, back = jb, True
    if back:                                 # the join (if any) at the retract's shell point
        Q = np.vstack([r1[0] if join > 1e-9 else r1[0][:-1], r2[0], Q3[1:]])
        E = np.concatenate([np.full(len(r1[0]) if join > 1e-9 else len(r1[0]) - 1, es), es + e_turn * r2[1],
                            np.full(len(Q3) - 1, eg)])
    else:
        Q = np.vstack([r1[0], r2[0][1:], Q3 if join > 1e-9 else Q3[1:]])
        E = np.concatenate([np.full(len(r1[0]), es), es + e_turn * r2[1][1:],
                            np.full(len(Q3) if join > 1e-9 else len(Q3) - 1, eg)])
    Q[-1] = np.asarray(qg, float)
    jtxt = ", branch join {:.1f} deg".format(math.degrees(join)) if join > step + 1e-9 else ""
    # every constructed sample a waypoint first: the posted joint moves between them are what is verified
    Qd, Ed = chk.densify(Q, E)
    wi = [0]
    for j in range(1, len(Q)):
        dj = max(float(np.max(np.abs(Q[j] - Q[j - 1]))), abs(float(E[j] - E[j - 1])))
        wi.append(wi[-1] + max(1, int(math.ceil(dj / chk.step - 1e-9))))
    c = chk.verify(Qd, Ed, must=wi)
    if not c["ok"]:
        whys = ["{} waypoints: {}{}".format(len(Q), _why(c), jtxt)]
        if opt.clearance_diagnose:
            n1, n2 = len(r1[0]), len(r1[0]) + len(r2[0]) - 1
            cut = getattr(chk.backend, "extra_swept", None)
            for name, a_, b_ in (("retract", 0, n1), ("travel", n1 - 1, n2), ("approach", n2 - 1, len(Q))):
                cc = chk.verify(Q[a_:b_], E[a_:b_], must=range(b_ - a_))
                part = ""
                if not cc["ok"] and cut is not None:
                    part = ", cutter guard {}".format(any(cut(Q[k - 1], Q[k], E[k - 1], E[k])
                                                          for k in range(a_ + 1, b_)))
                whys.append("{} {}{}".format(name, "free" if cc["ok"] else _why(cc), part))
        return None, "clearance link refused by the verification ({})".format("; ".join(whys))
    keep, spent = list(range(len(Q))), 0
    if opt.clearance_thin_deg > 0:
        keep, spent = _thin_verified(chk, Q, E, math.radians(opt.clearance_thin_deg), int(opt.clearance_thin_checks))
    Wp, Ep = Q[keep], E[keep]
    if len(keep) < len(Q):
        Qd, Ed = chk.densify(Wp, Ep)            # the posted motion: verified joint moves and constructed pieces
    kinds = ["start"] + ["movej"] * (len(Wp) - 1)
    c = dict(c, clearance={"radius_mm": round(R, 1), "top_mm": round(top, 1), "retract_mm": round(ds, 1),
                           "approach_mm": round(dg, 1), "waypoints": len(Wp), "constructed": len(Q),
                           "thin_checks": spent, "sector": bool(sector), "join_deg": round(math.degrees(join), 2),
                           "travel_backward": back})
    return (Wp, Ep, kinds, Qd, Ed, "clearance", c, None), ""


def _back_away(robot, chk, q, e, d_mm: float):
    """Samples of a straight TCP move from q by d_mm along the tool axis, away from the tip (the orientation
    kept, the table still at e), verified with every sample kept. Returns (Q with q first, '') or (None, why)."""
    A = robot.tcp(q)
    B = A.copy()
    B[:3, 3] = A[:3, 3] - A[:3, 2] * (float(d_mm) / 1000.0)          # tool z points from the flange to the tip
    Q = _refine_line(robot, A, B, np.asarray(q, float), chk)
    if Q is None:
        return None, "out of reach or a joint flip"
    c = chk.verify(Q, np.full(len(Q), e), must=range(len(Q)))
    if not c["ok"]:
        return None, _why(c)
    return Q, ""


def _tier_retreat(robot, backend, chk, qs, qg, es, eg, opt, scene, hold_check):
    """Retreat link. A link end sits a few millimetres off the surface, often inside a fold or under an overhang.
    The search tiers leave it by a joint step in a random direction (tier 3) or by a rise to the top of the part
    (tier 2), and both meet the part there. Here each end first backs away along its own tool axis, the direction
    the cut itself left open (a straight move, the table still), by the first length of options.retreat_mm whose
    middle part tier 1 or tier 3 can plan; an end whose retreat is refused at a length keeps the longest one that
    passed (none: it starts at the end itself). The assembled motion is accepted only by _Checker.verify with every
    posted waypoint kept. Returns the tier tuple or (None, why)."""
    if hold_check is not None or (not scene.e1_driven and abs(es - eg) > 1e-12):
        return None, "a fixed-table index (the arm waits while the table turns): not built"
    qs, qg = np.asarray(qs, float), np.asarray(qg, float)
    best = {"s": (0.0, qs[None]), "g": (0.0, qg[None])}        # per end: the longest verified retreat so far
    stuck = {"s": False, "g": False}
    whys = []
    done = set()
    tr_ = _dec.Trial("link.retreat")
    for d in opt.retreat_mm:
        for nm, q, e in (("s", qs, es), ("g", qg, eg)):
            if stuck[nm] or best[nm][0] >= d:
                continue
            Q, why = _back_away(robot, chk, q, e, d)
            if Q is None:
                stuck[nm] = True
                whys.append("{} retreat {:g} mm: {}".format("start" if nm == "s" else "goal", d, why))
            else:
                best[nm] = (float(d), Q)
        key = (best["s"][0], best["g"][0])
        if key in done or key == (0.0, 0.0):
            continue
        done.add(key)
        tr_.next("{:g}/{:g}".format(*key))
        Qa, Qb = best["s"][1], best["g"][1]
        qa, qb = Qa[-1], Qb[-1]
        mid = None
        for tier in opt.retreat_tiers:
            if tier == 1:
                o1 = opt if not opt.linear else LinkOptions(**{**opt.__dict__, "linear": False})
                mid, why = _tier1(robot, chk, qa, qb, es, eg, o1, scene, None)
            elif tier == 3:
                mid, why = _tier3(robot, backend, chk, qa, qb, es, eg, opt, scene, None, None)
            else:
                raise ValueError("retreat_tiers are 1 and 3 (got {})".format(tier))
            if mid is not None:
                break
            whys.append("{:g}/{:g} mm, tier {}: {}".format(key[0], key[1], tier, why))
        if mid is None:
            continue
        Wm, Em, Km, engine = mid[0], mid[1], mid[2], mid[5]
        Qm, Esm = np.asarray(mid[3], float), np.asarray(mid[4], float)
        W, Ew, kinds = [qs], [es], ["start"]
        if len(Qa) > 1:
            W.append(qa)
            Ew.append(es)
            kinds.append("movel")
        for k in range(1, len(Wm)):
            W.append(np.asarray(Wm[k], float))
            Ew.append(float(Em[k]))
            kinds.append(Km[k])
        if len(Qb) > 1:
            W.append(qg)
            Ew.append(eg)
            kinds.append("movel")
        Q = np.vstack([Qa, Qm[1:], Qb[::-1][1:]])
        E = np.concatenate([np.full(len(Qa), es), Esm[1:], np.full(len(Qb) - 1, eg)])
        # the middle part's waypoints among its samples (as densify places them); every sample when they do not
        # add up (a middle part sampled another way)
        am = chk.at_of(Wm, Em)
        n0 = len(Qa) - 1
        # every sample of the two straight retreats is kept too: they are posted as straight TCP moves, and a
        # joint chord across their samples leaves the line (final run of 2026-11-22: 8 links whose parts each
        # verified were refused as a whole on such a chord)
        at = list(range(len(Q)))
        if am[-1] == len(Qm) - 1:
            at = list(range(n0 + 1)) + [n0 + i for i in am] + list(range(n0 + len(Qm) - 1, len(Q)))
        c = chk.verify(Q, E, must=sorted(set(at)))
        if c["ok"]:
            c = dict(c, retreat={"start_mm": key[0], "goal_mm": key[1], "middle": engine})
            tr_.finish(True)
            return (np.asarray(W), np.asarray(Ew), kinds, Q, E, "retreat+" + engine, c, None), ""
        whys.append("{:g}/{:g} mm: the assembled link: {}".format(key[0], key[1], _why(c)))
    tr_.finish(False)
    return None, "; ".join(whys) or "no retreat passed at either end"


def _remember(opt, res_tuple, qs, qg, es, eg) -> None:
    """Keep an accepted link with waypoints between its ends in options.memory (the reuse tier's proposals)."""
    if opt.memory is None:
        return
    W, E = np.asarray(res_tuple[0], float), np.asarray(res_tuple[1], float)
    if len(W) > 2 and res_tuple[7] is None:                 # not a fixed-table index
        opt.memory.append({"qs": np.asarray(qs, float).copy(), "qg": np.asarray(qg, float).copy(),
                           "es": float(es), "eg": float(eg), "W": W.copy(), "E": E.copy()})


def _tier_reuse(robot, chk, qs, qg, es, eg, opt, scene, hold_check):
    """Reuse link: the waypoints of a remembered link (options.memory: accepted links of the same step) between the
    new ends, in the remembered direction or reversed, joined by joint moves. The nearest options.reuse_tries
    remembered links whose ends are within options.reuse_max_deg of the new ends (largest joint or table
    difference) are tried. A remembered motion is a proposal: it is accepted only when _Checker.verify passes the
    new motion, every waypoint kept. Returns the tier tuple or (None, why)."""
    mem = opt.memory
    if not mem:
        return None, "no remembered link"
    if hold_check is not None or (not scene.e1_driven and abs(es - eg) > 1e-12):
        return None, "a fixed-table index (the arm waits while the table turns): not built"
    qs, qg = np.asarray(qs, float), np.asarray(qg, float)
    cands = []
    for i, m in enumerate(mem):
        for rev in (False, True):
            a, b, ea, eb = (m["qg"], m["qs"], m["eg"], m["es"]) if rev else (m["qs"], m["qg"], m["es"], m["eg"])
            d = max(float(np.max(np.abs(qs - a))), float(np.max(np.abs(qg - b))), abs(es - ea), abs(eg - eb))
            cands.append((d, i, rev))
    cands.sort(key=lambda t: (t[0], t[1], t[2]))
    lim = math.radians(float(opt.reuse_max_deg))
    whys = []
    tried = 0
    tr_ = _dec.Trial("link.reuse")
    for d, i, rev in cands:
        if d > lim or tried >= int(opt.reuse_tries):
            break
        tried += 1
        tr_.next("near{}{}".format(tried, "r" if rev else ""))
        m = mem[i]
        Wi, Ei = (m["W"][::-1], m["E"][::-1]) if rev else (m["W"], m["E"])
        W = np.vstack([qs[None], Wi[1:-1], qg[None]])
        Ew = np.concatenate([[es], Ei[1:-1], [eg]]) if scene.e1_driven else np.full(len(W), eg)
        Q, E, at = chk.densify_at(W, Ew)
        c = chk.verify(Q, E, must=at)
        if c["ok"]:
            c = dict(c, reuse={"ends_deg": round(math.degrees(d), 2), "reversed": bool(rev), "tried": tried})
            tr_.finish(True)
            return (W, Ew, ["start"] + ["movej"] * (len(W) - 1), Q, E, "reuse", c, None), ""
        whys.append("ends {:.1f} deg away: {}".format(math.degrees(d), _why(c)))
    tr_.finish(False)
    return None, "; ".join(whys) or "no remembered link within {:g} deg".format(opt.reuse_max_deg)


# ---------------------------------------------------------------------------------------------------- API
def plan_link(robot, backend, q_start, goal, station, setup: Optional[dict] = None,
              options: Optional[LinkOptions] = None, part=None, alternates=None) -> LinkResult:
    """Plan and verify the non-cutting motion from q_start to `goal` (joints (dof,) or a TCP pose 4x4 in the robot
    base frame, metres). `station`: a studio Station (with `setup` {"yaw_start", "yaw_goal"} or {"yaw"} in degrees
    and `part` for the safe height) or a ready LinkScene. `backend`: a studio planner backend (collision checks
    when backend.checks_collision; None checks the guard and limits only). The robot's tcp_offset must be the
    active tool's. Returns a LinkResult; ok=False when no tier gives a verified link, with its typed failure
    (LinkResult.status: the LinkStatus). The arguments become a LinkRequest; new callers may build one and call
    solve(request, checker) with a lithocam.planning.checkers checker instead.
    `alternates`: callable (end "start" | "goal", joints, table angle) -> [(joints, label)]: other postures of that
    end (other OPW branches, other spins of the end sample) that the CALLER has checked to keep the cut valid. When
    an end is not valid they are tried in order before the link is refused (LinkResult.tried); the first valid one
    is used (LinkResult.used; the caller posts its end sample at those joints)."""
    t0 = time.perf_counter()
    opt = options or LinkOptions()
    scene = station if isinstance(station, LinkScene) else scene_from_station(station, setup, part)
    if opt.floor_margin_mm is not None and scene.floor_mm is not None and not isinstance(station, LinkScene):
        from .studio import program
        scene.floor_mm = scene.floor_mm + program.BELOW_STOCK_MM - float(opt.floor_margin_mm)
    if not isinstance(station, LinkScene) and getattr(station, "rapid_speed", None):
        opt = LinkOptions(**{**opt.__dict__, "linear_speed_mm_s": float(station.rapid_speed)})
    req = LinkRequest.of_call(q_start, goal, opt, alternates)
    return _plan(robot, backend, req, scene, opt, t0)


def _plan(robot, backend, req: "LinkRequest", scene: LinkScene, opt: LinkOptions, t0: float) -> LinkResult:
    """The tiers of plan_link on one request (start, goal, alternates; the other request fields are applied by
    solve before this)."""
    alternates = req.alternates
    chk = _Checker(robot, backend, scene, opt)
    qs = np.asarray(req.start, dtype=float)
    res = LinkResult(False, 0)
    # positioner fix 12: driven or an index, both refused; fix 14: the scene's angles checked before any cast
    moving = chk.positioner_moves([scene.e_start, scene.e_goal])
    if moving:
        res.reason, res.failure = moving, FAIL_OTHER
        res.plan_s = time.perf_counter() - t0
        res.checks = {"positioner_moves": True}
        return res
    es, eg = float(scene.e_start), float(scene.e_goal)
    g = np.asarray(req.goal, dtype=float)
    if g.shape == (4, 4):
        from .studio.program import solve_start
        qg, ok = solve_start(robot, g, qs)
        if not ok:
            res.reason = "the goal pose is out of reach"
            res.failure = FAIL_GOAL
            res.plan_s = time.perf_counter() - t0
            return res
    else:
        qg = g.reshape(robot.dof)

    def end_why(q, nm, e):
        if chk.out_of_limits(q[None], [e]).any():
            return "the {} is outside the joint or table limits".format(nm), None
        if chk.below(q[None]).any():
            return "the {} puts the TCP under the stock bottom".format(nm), None
        if not chk.free(q, e):
            c = contact_detail(backend, q, e) if chk.coll else None
            return "the {} configuration is in collision{}".format(nm, contact_text(c)), (c or {"a": "?", "b": "?"})
        return "", None

    ends = {"start": qs, "goal": qg}
    for nm, e in (("start", es), ("goal", eg)):
        why, c = end_why(ends[nm], nm, e)
        if why and alternates is not None:
            # the other postures of this end, in the caller's order, before the end is refused (2026-12-02)
            tr_ = _dec.Trial("link.end_alt")
            for qa_, lab in (alternates(nm, ends[nm].copy(), e) or []):
                tr_.next(lab)
                qa_ = np.asarray(qa_, float).reshape(robot.dof)
                w2, c2 = end_why(qa_, nm, e)
                res.tried.append({"end": nm, "label": str(lab), "ok": not w2, "why": w2,
                                  **({"contact": c2} if c2 else {})})
                if not w2:
                    ends[nm] = qa_
                    res.used[nm] = (str(lab), qa_.tolist())
                    why, c = "", None
                    break
            tr_.finish(not why)
        if why:
            n_t = sum(t["end"] == nm for t in res.tried)
            if n_t:
                why += " ({} other postures tried, none valid)".format(n_t)
            res.reason, res.contact = why, c
            res.failure = FAIL_START if nm == "start" else FAIL_GOAL
            chk.restore()
            res.plan_s = time.perf_counter() - t0
            res.checks = {"endpoint": nm}
            return res
    qs, qg = ends["start"], ends["goal"]

    hold_check = None
    if not scene.e1_driven and abs(es - eg) > 1e-12:
        stp = math.radians(max(opt.index_step_deg, 0.1))
        n = max(1, int(math.ceil(abs(eg - es) / stp)))
        angles = np.linspace(es, eg, n + 1)

        def hold_check(q):
            """The table angle (deg) at which the held configuration q touches the part, or 0 when clear. Positioner fix
            12: only a table (one axis) or a fixed part (none) turns by a table angle; any other scene counts as a
            touch at the first angle (a moving positioner is refused before the tiers, positioner_moves)."""
            if chk.coll and chk.axes() not in (0, 1):
                return math.degrees(float(angles[0])) or 1e-9
            for e in angles:
                if not chk.free(q, float(e)):
                    return math.degrees(float(e)) or 1e-9
            return 0
    lifted = None
    for tier in opt.tiers:
        ta = time.perf_counter()
        if tier == 1:
            r, why = _tier1(robot, chk, qs, qg, es, eg, opt, scene, hold_check)
        elif tier == 2:
            r, why = _tier2(robot, chk, qs, qg, es, eg, opt, scene, hold_check)
        elif tier == 3:
            if hold_check is not None:
                chk.place(es)
                lifted = _lift(robot, chk, qs, scene, opt)
            r, why = _tier3(robot, backend, chk, qs, qg, es, eg, opt, scene, hold_check, lifted)
        elif tier == TIER_CLEARANCE:
            r, why = _tier_clearance(robot, chk, qs, qg, es, eg, opt, scene, hold_check)
        elif tier == TIER_RETREAT:
            r, why = _tier_retreat(robot, backend, chk, qs, qg, es, eg, opt, scene, hold_check)
        elif tier == TIER_REUSE:
            r, why = _tier_reuse(robot, chk, qs, qg, es, eg, opt, scene, hold_check)
        else:
            raise ValueError("tiers are 1, 2, 3, {}, {} and {} (got {})".format(TIER_CLEARANCE, TIER_RETREAT,
                                                                             TIER_REUSE, tier))
        res.attempts.append({"tier": tier, "ok": r is not None, "reason": why,
                             "seconds": round(time.perf_counter() - ta, 4)})
        if tier == 3 and chk.t3 is not None:
            res.attempts[-1]["t3"] = dict(chk.t3)
        if r is not None:
            W, E, kinds, Q, Es, engine, c, index_at = r
            if tier != TIER_REUSE:
                _remember(opt, r, qs, qg, es, eg)
            drv = scene.e1_driven
            res.ok, res.tier, res.engine = True, tier, engine
            res.waypoints, res.kinds = np.asarray(W, float), list(kinds)
            res.e1 = np.asarray(E, float) if drv else None     # only a driven table posts an angle per move
            res.index_at = index_at
            res.samples, res.samples_e, res.checks = np.asarray(Q), np.asarray(Es), dict(c)
            res.checks.update({"discrete_checks": chk.n_discrete, "swept_checks": chk.n_swept})
            res.motion_s, res.times = _timing(W, E, kinds, robot, scene, opt, drv)
            break
    _dec.record("link.tier", [("t{}".format(a["tier"]), a["seconds"]) for a in res.attempts],
                len(res.attempts) - 1 if res.ok else None)
    if not res.ok:
        res.failure = failure_of(res.attempts)
        res.reason = "{}: ".format(res.failure) + " | ".join("tier {}: {}".format(a["tier"], a["reason"])
                                                             for a in res.attempts)
        res.checks = {"discrete_checks": chk.n_discrete, "swept_checks": chk.n_swept}
    chk.restore()
    res.plan_s = time.perf_counter() - t0
    return res


# ---------------------------------------------------------------------------------------------------- request
@dataclass
class LinkRequest:
    """One link to plan (PLANNER_INTERFACE_PLAN item 3). plan_link builds one from its arguments (start, goal,
    alternates; the rest at their neutral values, so its calls do what they did); solve(request, checker) applies
    every field. Angles in radians.
      start, goal    joints (dof,); the goal may be a TCP pose 4x4 (robot base frame, metres) when a robot is given
      mid            optional joints the link passes through: planned as start -> mid and mid -> goal, joined
      lower, upper   per-axis joint limits (None = the robot's); with no robot, both are needed
      scales         per-axis distance weights; None or all ones (the tiers measure the largest joint step; other
                     weights are refused until the tiers read them)
      active         per-axis flags: an inactive axis keeps its start value (its limits close on it)
      safe_distance_mm  a configuration whose checker passes with a distance under this fails (None = the
                     checkers' own clearances decide)
      timeout_s      the search tier's wall-time budget (tier 3 stops at it: LinkStatus.TIMEOUT); None = the options'
      reverse        search from the goal to the start; the result is turned back (start first)
      alternates     callable (end "start" | "goal", joints, table angle) -> [(joints, label)], as plan_link's"""
    start: np.ndarray
    goal: np.ndarray
    mid: Optional[np.ndarray] = None
    lower: Optional[np.ndarray] = None
    upper: Optional[np.ndarray] = None
    scales: Optional[np.ndarray] = None
    active: Optional[Sequence[bool]] = None
    safe_distance_mm: Optional[float] = None
    timeout_s: Optional[float] = None
    reverse: bool = False
    alternates: Optional[Callable] = field(default=None, compare=False, repr=False)

    @classmethod
    def of_call(cls, q_start, goal, opt: LinkOptions, alternates=None) -> "LinkRequest":
        """The request plan_link's arguments describe (the timeout is the options' deadline budget, if any)."""
        return cls(start=q_start, goal=goal, alternates=alternates,
                   timeout_s=float(opt.budget_s) if str(opt.tier3_budget) == "deadline" else None)


class _JointRobot:
    """A robot of joints alone, for solve without a kinematic model: limits and a fixed TCP (the joint-space tiers 1
    and 3 do not read it; a straight TCP tier needs a real robot)."""

    def __init__(self, lower, upper):
        self.lower, self.upper = np.asarray(lower, float), np.asarray(upper, float)
        self.dof = len(self.lower)
        self.tcp_offset = np.eye(4)

    def tcp(self, q):
        return np.eye(4)

    def tcp_many(self, Q):
        return np.tile(np.eye(4), (len(np.asarray(Q).reshape(-1, self.dof)), 1, 1))


class _LimitedRobot:
    """A robot with the request's limits (everything else is the robot's)."""

    def __init__(self, robot, lower, upper):
        self.__dict__["_robot"] = robot
        self.__dict__["lower"], self.__dict__["upper"] = np.asarray(lower, float), np.asarray(upper, float)

    def __getattr__(self, name):
        return getattr(self.__dict__["_robot"], name)

    def __setattr__(self, name, value):
        setattr(self.__dict__["_robot"], name, value)


def _request_robot(req: LinkRequest, robot):
    start = np.asarray(req.start, float).reshape(-1)
    if robot is None:
        if req.lower is None or req.upper is None:
            raise ValueError("solve without a robot needs the request's lower and upper limits")
        lo, hi = np.asarray(req.lower, float).copy(), np.asarray(req.upper, float).copy()
    else:
        lo = np.asarray(robot.lower if req.lower is None else req.lower, float).copy()
        hi = np.asarray(robot.upper if req.upper is None else req.upper, float).copy()
    if len(lo) != len(start) or len(hi) != len(start):
        raise ValueError("the limits have {} and {} axes, the start {}".format(len(lo), len(hi), len(start)))
    if req.active is not None:
        act = np.asarray(req.active, bool).reshape(-1)
        if len(act) != len(start):
            raise ValueError("active has {} axes, the start {}".format(len(act), len(start)))
        lo[~act] = start[~act]
        hi[~act] = start[~act]
    if robot is None:
        return _JointRobot(lo, hi)
    if req.lower is None and req.upper is None and req.active is None:
        return robot
    return _LimitedRobot(robot, lo, hi)


def solve(request: LinkRequest, checker, robot=None, scene: Optional[LinkScene] = None,
          options: Optional[LinkOptions] = None, segment=None) -> LinkResult:
    """The tiers of plan_link through the checker interface (lithocam.planning.checkers): `checker` a PointChecker
    (a Composite of them for several), `segment` a SegmentChecker (None = the point checker sampled at the options'
    step). `robot`: None = joints alone (the request's limits; tiers (1, 3) by default: the direct joint move and
    RRT-Connect); a lithocam robot for the TCP tiers. `scene`: None = a fixed table at angle 0, no floor guard.
    Returns a LinkResult whose .status is the typed outcome."""
    from .planning.checkers import CheckerBackend
    req = request
    if req.scales is not None and not np.allclose(np.asarray(req.scales, float), 1.0):
        raise ValueError("per-axis scales other than 1 are not read by the tiers yet (PLANNER_INTERFACE_PLAN "
                         "phase 2)")
    opt = options or (LinkOptions(tiers=(1, 3)) if robot is None else LinkOptions())
    if req.timeout_s is not None:
        opt = dataclasses.replace(opt, tier3_budget="deadline", budget_s=float(req.timeout_s))
    rb = _request_robot(req, robot)
    sc = scene if scene is not None else LinkScene(work=np.eye(4), floor_mm=None, top_mm=0.0)
    be = CheckerBackend(checker, segment, step=math.radians(opt.step_deg), safe_mm=req.safe_distance_mm)
    return _solve_legs(rb, be, req, sc, opt)


def _only_end(alternates, end: str):
    if alternates is None:
        return None
    return lambda nm, q, e: alternates(nm, q, e) if nm == end else []


def _solve_legs(robot, backend, req: LinkRequest, scene: LinkScene, opt: LinkOptions) -> LinkResult:
    t0 = time.perf_counter()
    fixed_turn = not scene.e1_driven and abs(float(scene.e_start) - float(scene.e_goal)) > 1e-12
    if req.mid is not None:
        if fixed_turn or scene.e1_driven and abs(float(scene.e_start) - float(scene.e_goal)) > 1e-12:
            raise ValueError("a mid point is planned with the table at one angle")
        mid = np.asarray(req.mid, float)
        r1 = _solve_legs(robot, backend, dataclasses.replace(req, goal=mid, mid=None,
                                                             alternates=_only_end(req.alternates, "start")),
                         scene, opt)
        if not r1.ok:
            r1.reason = "start -> mid: " + r1.reason
            return r1
        r2 = _solve_legs(robot, backend, dataclasses.replace(req, start=r1.waypoints[-1], mid=None,
                                                             alternates=_only_end(req.alternates, "goal")),
                         scene, opt)
        if not r2.ok:
            r2.reason = "mid -> goal: " + r2.reason
            r2.attempts = r1.attempts + r2.attempts
            r2.tried = r1.tried + r2.tried
            return r2
        return _joined(r1, r2)
    if req.reverse:
        g = np.asarray(req.goal, float)
        if g.shape == (4, 4):
            raise ValueError("a reverse search needs the goal as joints")
        if fixed_turn:
            raise ValueError("a reverse search with a fixed-table index is not built")
        swap = {"start": "goal", "goal": "start"}
        alt = None if req.alternates is None else \
            (lambda nm, q, e: req.alternates(swap[nm], q, e))
        rs = dataclasses.replace(scene, e_start=scene.e_goal, e_goal=scene.e_start)
        r = _plan(robot, backend, dataclasses.replace(req, start=g, goal=req.start, reverse=False, alternates=alt),
                  rs, opt, t0)
        return _reversed(r)
    return _plan(robot, backend, req, scene, opt, t0)


def _reversed(r: LinkResult) -> LinkResult:
    """A result planned from the goal to the start, turned back (start first); the ends' names swap back."""
    swap = {"start": "goal", "goal": "start"}
    r.failure = {FAIL_START: FAIL_GOAL, FAIL_GOAL: FAIL_START}.get(r.failure, r.failure)
    r.tried = [dict(t, end=swap.get(t["end"], t["end"])) for t in r.tried]
    r.used = {swap.get(k, k): v for k, v in r.used.items()}
    if "endpoint" in r.checks:
        r.checks["endpoint"] = swap.get(r.checks["endpoint"], r.checks["endpoint"])
    r.checks["reversed"] = True
    if not r.ok:
        return r
    n = len(r.waypoints)
    r.waypoints = np.asarray(r.waypoints)[::-1].copy()
    r.kinds = ["start"] + [r.kinds[n - j] for j in range(1, n)]
    if r.e1 is not None:
        r.e1 = np.asarray(r.e1)[::-1].copy()
    r.samples = np.asarray(r.samples)[::-1].copy()
    if r.samples_e is not None:
        r.samples_e = np.asarray(r.samples_e)[::-1].copy()
    if len(r.times):
        r.times = (r.times[-1] - np.asarray(r.times)[::-1]).copy()
    return r


def _joined(r1: LinkResult, r2: LinkResult) -> LinkResult:
    """Two accepted legs (start -> mid, mid -> goal) as one link."""
    out = LinkResult(True, max(r1.tier, r2.tier), engine="{}+{}".format(r1.engine, r2.engine))
    out.waypoints = np.vstack([r1.waypoints, r2.waypoints[1:]])
    out.kinds = list(r1.kinds) + list(r2.kinds[1:])
    if r1.e1 is not None and r2.e1 is not None:
        out.e1 = np.concatenate([r1.e1, r2.e1[1:]])
    out.samples = np.vstack([r1.samples, r2.samples[1:]])
    if r1.samples_e is not None and r2.samples_e is not None:
        out.samples_e = np.concatenate([r1.samples_e, r2.samples_e[1:]])
    out.checks = {"legs": [dict(r1.checks), dict(r2.checks)], "mid_at": int(len(r1.waypoints) - 1)}
    out.attempts = list(r1.attempts) + list(r2.attempts)
    out.plan_s = r1.plan_s + r2.plan_s
    out.motion_s = r1.motion_s + r2.motion_s
    out.times = np.concatenate([r1.times, r1.times[-1] + np.asarray(r2.times)[1:]]) if len(r1.times) else r2.times
    out.tried = list(r1.tried) + list(r2.tried)
    out.used = {**r1.used, **r2.used}
    return out


def verify_link(robot, backend, samples, samples_e, station, setup: Optional[dict] = None, part=None,
                options: Optional[LinkOptions] = None) -> Dict[str, object]:
    """The acceptance check alone, on given motion samples (for links planned elsewhere)."""
    opt = options or LinkOptions()
    scene = station if isinstance(station, LinkScene) else scene_from_station(station, setup, part)
    chk = _Checker(robot, backend, scene, opt)
    Q = np.asarray(samples, float)
    if samples_e is not None:                  # positioner fix 14: real numbers, checked before any cast
        why = chk.positioner_moves(samples_e)
        if why:
            return {"samples": int(len(Q)), "ok": False, "refused": why, "discrete_hits": 0, "swept_hits": 0,
                    "limits": 0, "below_floor": 0, "coarse_steps": 0, "collision_checked": chk.coll,
                    "continuous": chk.swept_ok}
    E = np.zeros(len(Q)) if samples_e is None else np.asarray(samples_e, float)
    out = chk.verify(*chk.densify(Q, E)) if len(Q) > 1 else chk.verify(Q, E)
    chk.restore()
    return out
