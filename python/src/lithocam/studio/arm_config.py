# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""One arm configuration for a whole program (owner 2026-12-05, plan PLAN_TOOL_UPRIGHT_LINKS C.1).

Each cutting step was solved on its own: its ladder (studio.planner.ladder) or its seeded chain took the IK branch
nearest the joints before it, or the least-cost one. Two steps of one program could so run in different arm
configurations. The studio's dome demo roughed and rastered with the shoulder in front of joint 1 and surfaced 5-axis
behind it: the link between them turned joint 1 by 160 deg, and the program could not get back to HOME by the
controlled unwind (its linear move reached the unwind pose in the other configuration).

An arm configuration here is a closed-form IK branch code (studio.analytic_ik, 0..7): which side of joint 1 the
wrist is on, the elbow branch and the wrist branch (the sign of joint 5). Machinists keep one through a job and
change it in the air between jobs; lithocam now does the same.

Station link_planning "program_configuration":

  "auto"  (default) the program is planned once as before. When its cut samples (milling steps) use more than one
          configuration, the configurations that every cut sample can reach by IK alone (robot joint limits, every
          spin about the tool axis: a bound, collisions not counted) are candidates, at most MAX_CANDIDATES of them,
          those the first plan used first. The program is planned again with every step's IK kept to each candidate
          (studio.posture.pin_branches). A candidate is kept when its plan has no error, no sample of any segment
          refused or failed (feed or not), every unwind planned (no UNWIND_NOT_PLANNED or UNWIND_REFUSED) and at
          least as many cut samples as the first plan; of those, the one whose wrist turns least (the largest
          of |axis 4|, |axis 6| and |axis 4 + axis 6| over its cut samples, the cable allowance's measure), then
          the one with fewer unwinds. When none is kept the first plan stands and a warning (PROGRAM_CONFIGURATION)
          says which configuration fails where.
  "free"  each step as before (kept for comparison).
  0..7    this configuration for every milling step (set by the user, or by "auto" on its re-plans).

The configuration changes only between programs: the moves from the program's start into its first cut and from
its last cut back to its end run as the controlled unwind (studio.link_limits.plan_unwind), which changes the arm
configuration at the cell's unwind pose with the spindle stopped. Every check runs as before on every plan; nothing
is loosened. The candidates and their limit are planning preferences, not physical values."""
from __future__ import annotations

import copy
import math
from typing import Callable, Dict, List, Optional

import numpy as np

KEY = "program_configuration"
MAX_CANDIDATES = 3          # preference: re-plans tried at most (each costs one planning of the program)
BOUND_SAMPLES = 3000        # cut samples per step the IK bound reads at most (evenly)
SKIP_KINDS = ("wire_ruled", "disc_cut", "disc_comb", "disc_ruled")    # steps with their own link guards
POSTURE_KINDS = ("statue_rough", "statue_finish5", "statue_rest", "statue_trace")   # studio.posture plans these


def mode(value) -> object:
    """"auto", "free" or a branch code 0..7 from the link_planning value (None = "auto")."""
    if value is None:
        return "auto"
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("auto", "free"):
            return v
        try:
            value = int(v)
        except ValueError:
            raise ValueError("program_configuration is 'auto', 'free' or a branch code 0..7 (got {!r})".format(value))
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= int(value) <= 7:
        raise ValueError("program_configuration is 'auto', 'free' or a branch code 0..7 (got {!r})".format(value))
    return int(value)


def pinned(value, robot) -> Optional[List[int]]:
    """[code] when the value pins one configuration and the robot has a closed form, else None."""
    m = mode(value)
    if not isinstance(m, int) or getattr(robot, "dof", 0) != 6:
        return None
    from . import analytic_ik
    return [m] if analytic_ik.for_robot(robot) is not None else None


def name(robot, code: int) -> str:
    """Words for a branch code: shoulder side, elbow, wrist (the closed form's bit order)."""
    from . import analytic_ik
    ik = analytic_ik.for_robot(robot)
    c = int(code)
    if ik is not None and getattr(ik, "kind", "") == "ur":       # bits: 4 shoulder, 2 wrist (axis 5), 1 elbow
        s, w, e = c & 4, c & 2, c & 1
    else:                                                        # OPW: 4 shoulder, 2 elbow, 1 wrist
        s, e, w = c & 4, c & 2, c & 1
    return "code {} (shoulder {}, elbow {}, wrist {})".format(c, "B" if s else "A", "B" if e else "A",
                                                             "B" if w else "A")


def _codes(robot, Q) -> np.ndarray:
    from .posture import classify_code
    return classify_code(robot, np.asarray(Q, float).reshape(-1, robot.dof))


def cut_samples(program, ex) -> Dict[int, np.ndarray]:
    """Per milling step: its posted cut samples (feed and reached), joints (n, 6)."""
    out: Dict[int, list] = {}
    for s in ex.segments:
        if not len(s.q) or s.label.startswith("transition"):
            continue
        kind = program.steps[s.step].kind if 0 <= s.step < len(program.steps) else ""
        if kind in SKIP_KINDS:
            continue
        m = np.asarray(s.feed, bool) & np.asarray(s.ok, bool)
        if m.any():
            out.setdefault(int(s.step), []).append(np.asarray(s.q, float)[m])
    return {k: np.vstack(v) for k, v in out.items()}


def windup_deg(cuts: Dict[int, np.ndarray]) -> float:
    """The largest of |axis 4|, |axis 6| and |axis 4 + axis 6| over the cut samples (deg): the wrist the
    configuration needs to cut (the unwinds between programs are counted apart)."""
    Q = np.vstack(list(cuts.values())) if cuts else np.zeros((0, 6))
    if not len(Q) or Q.shape[1] != 6:
        return 0.0
    return float(np.degrees(np.max(np.maximum(np.maximum(np.abs(Q[:, 3]), np.abs(Q[:, 5])), np.abs(Q[:, 3] + Q[:, 5])))))


def _cut_counts(program, ex) -> tuple:
    """(cut samples reached, cut samples marked not reached) of the milling steps."""
    got = lost = 0
    for s in ex.segments:
        if not len(s.q) or s.label.startswith("transition"):
            continue
        kind = program.steps[s.step].kind if 0 <= s.step < len(program.steps) else ""
        if kind in SKIP_KINDS:
            continue
        f, ok = np.asarray(s.feed, bool), np.asarray(s.ok, bool)
        got += int((f & ok).sum())
        lost += int((f & ~ok).sum())
    return got, lost


UNPLANNED_CODES = ("UNWIND_NOT_PLANNED", "UNWIND_REFUSED")    # a candidate with one of these is never kept


def _failed_samples(ex) -> int:
    """Samples marked not ok in any segment of the expansion (every step and transition, feed or not)."""
    return sum(int((~np.asarray(s.ok, bool)).sum()) for s in ex.segments if len(s.q))


def bound_codes(robot, ex, cuts: Dict[int, np.ndarray], spins: int = 12) -> Dict[int, int]:
    """Per branch code: how many milling steps it reaches at every cut sample by IK alone (robot joint limits, every
    spin about the tool axis), on at most BOUND_SAMPLES samples per step. A necessary condition only."""
    from . import analytic_ik
    from .kinematics import axis_angle
    ik = analytic_ik.for_robot(robot)
    if ik is None:
        return {}
    off = {int(s.step): np.asarray(s.tcp_offset, float) for s in ex.segments}
    Rz = [np.eye(4) for _ in range(spins)]
    for k in range(spins):
        Rz[k][:3, :3] = axis_angle(np.array([0.0, 0.0, 1.0]), 2 * math.pi * k / spins)
    keep = robot.tcp_offset
    reach = np.zeros(8, int)
    try:
        for step, Q in cuts.items():
            Q = Q[::max(1, int(math.ceil(len(Q) / float(BOUND_SAMPLES))))]
            robot.tcp_offset = off.get(step, keep)
            T = robot.tcp_many(Q)
            inv = np.linalg.inv(robot.tcp_offset)
            F = np.concatenate([T @ R @ inv for R in Rz])                    # (spins * n, 4, 4) tool0 poses
            ok_any = np.zeros((len(Q), 8), bool)
            for a in range(0, len(F), 4096):
                S, ok = ik.solve(F[a:a + 4096])
                _, inside = ik.wrap_near(S, np.zeros(6))
                g = ok & inside
                idx = (np.arange(a, a + len(g)) % len(Q))
                np.logical_or.at(ok_any, idx, g)
            reach += ok_any.all(axis=0).astype(int)
    finally:
        robot.tcp_offset = keep
    return {c: int(reach[c]) for c in range(8)}


ABSORB_KEY = "table_absorb_deg"          # setup step parameter, or station link_planning: the largest table turn
ABSORB_STEP_DEG = 10.0                   # preference: the table turns tried, every this many degrees
ABSORB_SAMPLES = 2000                    # cut samples per setup the IK bound reads at most (evenly)
ABSORB_SPINS = 12


def absorb_limit(station, p: dict) -> Optional[float]:
    """The largest table turn (deg) a setup may take to absorb the tool's yaw: the setup step's table_absorb_deg over
    the station's link_planning value of the same name; None = off (no default: the part may not be turned freely on
    every cell)."""
    from .program import link_settings
    v = p.get(ABSORB_KEY, link_settings(station).get(ABSORB_KEY))
    if isinstance(v, (bool, np.bool_)) and bool(v):    # until 2026-12-06 True read as a 1 deg turn; False: off
        raise ValueError("table_absorb_deg is a turn in degrees >= 0, not True")
    if v in (None, "", False):
        return None
    v = float(v)
    if not math.isfinite(v) or v < 0:
        raise ValueError("table_absorb_deg is a turn in degrees >= 0 (got {!r})".format(v))
    return v if v > 0 else None


def _wrist_turn_bound(robot, work, yaw_deg: float, cuts, branches, ref) -> tuple:
    """(cut samples with an IK solution inside the robot's limits in `branches`, their mean least wrist turn in deg)
    with the table at yaw_deg: every spin for a tilted move, the posted spin for a tool-down move, each solution at
    the wind nearest the joints `ref` (the plan walks on from them); the turn is max(|axis 4|, |axis 6|,
    |axis 4 + axis 6|) (posture._setup_bound's measure)."""
    from . import analytic_ik
    from .program import _wk_turn, tool_pose
    ik = analytic_ik.for_robot(robot)
    wk = _wk_turn(work, math.radians(yaw_deg), np.eye(4))
    T, own = [], []
    for k, (m, tcp) in enumerate(cuts):
        ax = m[2] if len(m) > 2 else None
        spins = [2 * math.pi * s / ABSORB_SPINS for s in range(ABSORB_SPINS)] if ax is not None else [0.0]
        inv = np.linalg.inv(tcp)
        for s in spins:
            T.append(tool_pose(wk, m[1], ax, s) @ inv)
            own.append(k)
    T, own = np.asarray(T, float), np.asarray(own, int)
    best = np.full(len(cuts), np.inf)
    for a in range(0, len(T), 4096):
        Q, ok = ik.solve(T[a:a + 4096])
        W, inside = ik.wrap_near(Q, np.asarray(ref, float))
        g = ok & inside
        if branches is not None:
            g = g & np.isin(np.arange(8), branches)[None, :]
        t = np.maximum(np.maximum(np.abs(W[..., 3]), np.abs(W[..., 5])), np.abs(W[..., 3] + W[..., 5]))
        # per solution: the cable measure (to 1e-3 deg), then axis 6 (the axis the table's turn moves) on a tie
        key = np.where(g, np.round(np.degrees(t) * 1e3) * 1e4 + np.degrees(np.abs(W[..., 5])), np.inf).min(axis=1)
        np.minimum.at(best, own[a:a + 4096], key)
    got = np.isfinite(best)
    if not got.any():
        return 0, math.inf, math.inf
    milli = np.floor(best[got] / 1e4)
    j6_deg = best[got] - milli * 1e4
    return int(got.sum()), float((milli / 1e3).mean()), float(j6_deg.mean())


def table_absorb(station, robot, program, i: int, p: dict, yaw_deg: float, lo: float, hi: float, tools, part,
                 moves_of: Callable, q=None) -> Optional[dict]:
    """Turntable yaw absorption (plan C.1) at the setup step i: the table angle of the setup within table_absorb_deg
    of the given yaw (and inside [lo, hi]) at which the setup's milling steps (until the next setup) reach the most
    cut samples by IK, then turn the wrist least on average; of equal ones, the smaller turn. The IK keeps to the
    program's configuration when one is pinned, else to that of the joints `q` the setup starts from, at the winds
    nearest them (where the plan walks on from). The table turns only
    here, at the setup, never inside a step, so the wrist is not unwound between the setup's steps. Returns None when
    absorption is off or nothing can be measured, else {"given_deg", "shift_deg", "deg", "turn_before_deg",
    "turn_after_deg", "reach_before", "reach_after", "samples", "tried"}. `moves_of(k)`: the cutter-location moves of
    step k (or None). A 3+2 tilt, a statue step or a robot without a closed form: not measured (None)."""
    lim = absorb_limit(station, p)
    if lim is None or robot.dof != 6 or float(p.get("tilt", 0.0) or 0.0):
        return None
    from . import analytic_ik
    from .program import FEED_KINDS
    if analytic_ik.for_robot(robot) is None:
        return None
    cuts = []
    for k in range(i + 1, len(program.steps)):
        s = program.steps[k]
        if s.kind == "setup":
            break
        if s.kind.startswith("statue_") or s.kind in SKIP_KINDS:
            return None
        tid = str((s.params or {}).get("tool") or "")
        if tid not in tools:
            continue
        mv = moves_of(k)
        if not mv:
            continue
        tcp = np.asarray(station.tool_tcp(tools[tid]), float)
        cuts += [(m, tcp) for m in mv if m[0] in FEED_KINDS]
    if not cuts:
        return None
    cuts = cuts[::max(1, int(math.ceil(len(cuts) / float(ABSORB_SAMPLES))))]
    branches = pinned(link_settings_value(station), robot)
    ref = np.zeros(6) if q is None else np.asarray(q, float)
    if branches is None and q is not None:
        c = int(_codes(robot, ref)[0])
        branches = [c] if c >= 0 else None
    work = station.work_frame()
    base = _wrist_turn_bound(robot, work, yaw_deg, cuts, branches, ref)
    # an angle at which no cut sample is reached is never taken (its wrist turn is not measured: until 2026-12-06 its
    # infinite mean crashed the comparison with an OverflowError)
    # the given angle only inside the window too (until 2026-12-06 it was kept as it was: 200 deg in a -180 to 180 deg
    # window, refused only at the end by the cable check)
    best = (base, 0.0) if base[0] > 0 and lo - 1e-9 <= yaw_deg <= hi + 1e-9 else None
    tried = 0
    n = int(math.floor(lim / ABSORB_STEP_DEG + 1e-9))
    for k in range(1, n + 1):
        for sgn in (1.0, -1.0):
            d = sgn * k * ABSORB_STEP_DEG
            if not (lo - 1e-9 <= yaw_deg + d <= hi + 1e-9):
                continue
            got = _wrist_turn_bound(robot, work, yaw_deg + d, cuts, branches, ref)
            tried += 1
            if got[0] <= 0:
                continue
            # the most samples reached, then the least wrist turn (whole degrees), then the least axis 6 turn; an
            # equal one keeps the smaller table turn (tried first)
            if best is None or \
                    (-got[0], round(got[1]), got[2] - 1e-9) < (-best[0][0], round(best[0][1]), best[0][2]):
                best = (got, d)
    if best is None:
        raise ValueError("no table angle within {:g} deg of {:g} deg (inside {:g} to {:g} deg, {} tried) reaches a "
                         "cut sample of the setup's milling steps by IK".format(lim, yaw_deg, lo, hi, tried + 1))
    return {"given_deg": float(yaw_deg), "shift_deg": float(best[1]), "deg": float(yaw_deg + best[1]),
            "turn_before_deg": round(base[1], 1), "turn_after_deg": round(best[0][1], 1),
            "axis6_before_deg": round(base[2], 1), "axis6_after_deg": round(best[0][2], 1), "reach_before": base[0],
            "reach_after": best[0][0], "samples": len(cuts), "tried": tried}


def link_settings_value(station):
    from .program import link_settings
    return link_settings(station).get(KEY)


def choose(station, robot, program, ex, replan: Callable) -> object:
    """The expansion of the program in one arm configuration (module text). `replan(station)` expands the program
    for another station (a copy with the configuration pinned). Returns the expansion to keep; its stats carry
    "program_configuration"."""
    from .program import Issue, link_settings
    try:
        m = mode(link_settings(station).get(KEY))
    except ValueError as e:
        ex.errors.append(str(e))
        ex.typed_issues.append(Issue("PROGRAM_CONFIGURATION", "error", None, str(e)))
        return ex
    info: Dict[str, object] = {"mode": m}
    ex.stats["program_configuration"] = info
    if m != "auto" or robot.dof != 6 or any(s.kind in POSTURE_KINDS for s in program.steps):
        return ex
    from . import analytic_ik
    if analytic_ik.for_robot(robot) is None:
        return ex
    cuts = cut_samples(program, ex)
    if not cuts:
        return ex
    used: Dict[int, int] = {}
    per_step = {}
    for step, Q in cuts.items():
        c, n = np.unique(_codes(robot, Q), return_counts=True)
        per_step[step] = {int(a): int(b) for a, b in zip(c, n)}
        for a, b in zip(c, n):
            used[int(a)] = used.get(int(a), 0) + int(b)
    info["free_codes"] = {str(k + 1): v for k, v in per_step.items()}
    info["free_windup_deg"] = round(windup_deg(cuts), 1)
    if len([c for c in used if c >= 0]) <= 1:
        info["single"] = True
        info["chosen"] = next(iter(used)) if used else None
        return ex
    bound = bound_codes(robot, ex, cuts)
    full = [c for c in range(8) if bound.get(c, 0) == len(cuts)]
    q_start = next((np.asarray(s.q[0], float) for s in ex.segments if len(s.q)), None)
    start = int(_codes(robot, q_start)[0]) if q_start is not None else -1
    # the configurations the first plan cut in (most samples first), then the one the program starts in
    order = sorted(full, key=lambda c: (-used.get(c, 0), c != start, c))
    info["bound"] = {str(c): bound.get(c, 0) for c in range(8)}
    info["candidates"] = order[:MAX_CANDIDATES]
    info["candidates_left"] = order[MAX_CANDIDATES:]
    got0, _ = _cut_counts(program, ex)
    tried = []
    best = None
    use_ff = bool(getattr(replan, "_supports_fail_fast", False))
    for c in order[:MAX_CANDIDATES]:
        st2 = copy.deepcopy(station)
        st2.link_planning = dict(getattr(station, "link_planning", None) or {}, **{KEY: c})
        ex2 = replan(st2, fail_fast=True) if use_ff else replan(st2)
        got, lost = _cut_counts(program, ex2)
        lim = (ex2.stats or {}).get("link_limits") or {}
        failed = _failed_samples(ex2)
        unplanned = [i.code for i in ex2.typed_issues if i.code in UNPLANNED_CODES or i.severity == "error"]
        if int(lim.get("unwinds_planned", 0) or 0) < int(lim.get("unwinds_needed", 0) or 0):
            unplanned.append("UNWIND_NOT_PLANNED")
        row = {"code": c, "name": name(robot, c), "errors": len(ex2.errors), "cut_samples": got, "cut_lost": lost,
               "failed_samples": failed, "unplanned": sorted(set(unplanned)),
               "windup_deg": round(windup_deg(cut_samples(program, ex2)), 1),
               "unwinds": int(lim.get("unwinds_needed", 0) or 0),
               "first_error": ex2.errors[0][:300] if ex2.errors else ""}
        tried.append(row)
        # kept only when clean: no error, no sample of any segment refused or failed (feed or not: until 2026-12-06
        # a failed rapid or link sample passed) and every unwind planned (an unplanned one is a free swing)
        if ex2.errors or lost or failed or unplanned or got < got0:
            continue
        key = (row["windup_deg"], row["unwinds"], c)
        if best is None or key < best[0]:
            best = (key, c, ex2)
    info["tried"] = tried
    if best is None:
        where = "; ".join("{}: {}".format(r["name"], r["first_error"] or (
            "{} cut samples not reached, {} of {} reached".format(r["cut_lost"], r["cut_samples"], got0)
            if r["cut_lost"] or r["cut_samples"] < got0 else "{} samples failed{}".format(
                r["failed_samples"], ", " + ", ".join(r["unplanned"]) if r["unplanned"] else ""))) for r in tried)
        text = ("WARNING: no single arm configuration covers the program (the steps use {}): {}{}; the program "
                "stays planned step by step".format(
                    ", ".join(name(robot, c) for c in sorted(used) if c >= 0),
                    where or "no configuration reaches every cut sample by IK",
                    "" if not order[MAX_CANDIDATES:] else "; not tried: " + ", ".join(
                        name(robot, c) for c in order[MAX_CANDIDATES:])))
        ex.messages.append(text)
        ex.typed_issues.append(Issue("PROGRAM_CONFIGURATION", "warning", None, text))
        info["chosen"] = None
        return ex
    _, c, ex2 = best
    ex2.key = ex.key                     # the choice is made from the station itself: the same station's plan
    info["chosen"] = c
    ex2.stats["program_configuration"] = info
    ex2.messages.append("program configuration: every milling step in {} (the first plan used {}); the "
                        "configuration changes only at the program's start and end, at the unwind pose".format(
                            name(robot, c), ", ".join(name(robot, k) for k in sorted(used) if k >= 0)))
    return ex2
