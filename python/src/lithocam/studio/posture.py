# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""One arm configuration per statue step, the turntable doing the turning (2026-11-23).

The ladder (studio.planner.ladder) solves the cut samples of a step one after the other and takes, at every place
where its path breaks, the node nearest the joints before. Two neighbouring passes could so be solved in different
arm configurations (the wrist centre in front of joint 1 or behind it, with the other elbow branch). The link
between them then turns joint 1 by about 180 degrees while the tool tips are millimetres apart. Such plans pass every
collision check, but they are not how a machinist works: one configuration is kept through an operation, and the
posture is changed rarely, in the air, between regions (docs/STATUE_MILLING.md cites the papers this follows).

Station link_planning "arm_configuration" (or the step parameter of the same name):

  "one"    (default) one arm configuration per step, chosen with the whole step in view:
           configuration  the class of a closed-form IK branch (studio.analytic_ik branch code >> 1): which side of
                          joint 1 the wrist centre is on and which elbow branch. The wrist branch (the sign of joint
                          5) is free.
           main           the configuration that reaches the most cut samples of the step by IK and joint limits
                          alone (ties: the configuration of the joints the step starts from).
           pass 1         the ladder on the whole step in the main configuration only.
           table          a pass the main configuration does not cut completely is solved again in it with the
                          table turned by a constant offset over the pass (the existing E1 axis inside its limits;
                          the spin about the tool axis stays a free candidate of the ladder). Each offset first gets
                          an upper bound from the IK alone; the ladder runs in the order of that bound and stops when
                          no offset left can do better. The offset that cuts the most, then the smallest, is kept.
           other          for a pass still not cut completely, the other configurations whose IK bound could cut at
                          least min_gain_samples more of it are solved too (the ladder in that configuration, at the
                          generated table angles), in the order of the bound.
           decision       when no other configuration cuts min_gain_samples more of any pass, the step is cut in the
                          main configuration alone.
           regions        otherwise the passes another configuration cuts more of form a second region. The regions
                          are cut one after the other, each in its passes' order; the links between passes whose
                          order changed are made again by the step's own link generator (statue.link,
                          statue.link_turning). Between two regions the arm makes one repositioning move: the link
                          from the last retract of one region to the first approach of the next, planned by
                          lithocam.linkplan like every failing link, reported by name.
  "single" one configuration and no regions, whatever it leaves out (for measurement: what one configuration costs).
  "free"   the ladder's own choice per sample (the behaviour until 2026-11-23, kept for comparison and tests).

Setup steps under a wrist turn limit (2026-11-28, planner round 10). A step whose moves all carry one table angle (a
roughing setup: studio.statue_ops.statue_rough) and that is planned inside a wrist turn limit (the cable allowance of
the cell) gets "setup_table" from studio.program, with one arm configuration and one wrist branch ("single",
"fixed"). For it the plan first asks the IK alone how many cut samples have a solution inside the limit in one
branch code at the generated table angle, and how far their solutions turn the wrist; the same is asked with the table
turned by a constant (every setup_table_step_deg, inside the table's range). The turn that reaches the most is
kept; of those that reach as many, the one whose solutions turn the wrist least on average (the table turns, not
the wrist); of those, the smaller table turn. The branch code is then the one that reaches the most (the wrist
branch by the rule). The spin about the tool axis is axis 6 alone on a spindle coaxial with it,
so the ladder is asked for the least wrist turn: a small cost on max(|axis 4|, |axis 6|, |axis 4 + axis 6|) at
every node, and the wrist of the joints the step starts from is not counted (the link into the step is the link
planner's). Every check runs as before; a cut that stays out is left out with its cause (studio.causes).

Nothing is loosened: the ladder, its 10 degree joint step, the collision checks, split_unfollowed, the link-end
repair, the cutter guard and the link planner's verification all run as before on the sequence this module returns.
The table offsets (`table_deg`) and the smallest gain that justifies a region (`min_gain_samples`) are planning
preferences, not physical constants."""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from .. import decisions as _dec

DEFAULTS: Dict[str, object] = {
    "mode": "one",              # "one" (one configuration, regions when needed), "single" (never regions), "free"
    "table_deg": [10.0, 20.0, 30.0, 45.0],    # preference: table offsets (both signs) tried on a pass, smallest first
    "min_gain_samples": 1,      # preference: a pass joins another region only when that cuts this many more samples
    "region_j1_gap_deg": 90.0,
    "wrist": "free",            # "free": the wrist branch (sign of joint 5) may differ between passes; "fixed": one branch  # preference: a region of another configuration is split where joint 1 jumps more
    "setup_table": False,       # set by studio.program for a setup step under a wrist turn limit (module text)
    "setup_table_step_deg": 10.0,   # preference: the table turns tried for such a step, every this many degrees
}
SETUP_BOUND_SAMPLES = 3000      # the IK count of a table turn is taken on at most this many cut samples (evenly)
TURN_COST_WEIGHT = 1e-3         # preference: the ladder's cost of a node's wrist turn (rad^2) in a setup step; a
#                                 joint step of 45 degrees between two cuts costs 0.6, so the path stays smooth
MODES = ("one", "single", "free")
CUT_KINDS = ("feed", "plunge")
NAMES = {3: "front", 2: "front, other elbow", 1: "back, other elbow", 0: "back"}


def settings(cfg) -> Optional[dict]:
    """The settings from the station's link_planning "arm_configuration" value (or the step's): None = DEFAULTS
    ("one"); "one", "single" or "free"; a dict over the defaults. "free" returns None (the ladder's own choice)."""
    out = dict(DEFAULTS)
    if isinstance(cfg, str):
        out["mode"] = cfg
    elif isinstance(cfg, dict):
        out.update({k: v for k, v in cfg.items() if v is not None})
    elif cfg is not None:
        raise ValueError("arm_configuration is 'one', 'single', 'free' or a dict (got {!r})".format(cfg))
    out["mode"] = str(out["mode"]).strip().lower()
    if out["mode"] not in MODES:
        raise ValueError("arm_configuration is 'one', 'single' or 'free' (got '{}')".format(out["mode"]))
    return None if out["mode"] == "free" else out


def branches_of(posture: int) -> List[int]:
    """The two closed-form branch codes of a posture (the wrist branch free)."""
    return [2 * int(posture), 2 * int(posture) + 1]


def name(posture: int) -> str:
    return NAMES.get(int(posture), str(posture))


def classify(robot, Q) -> np.ndarray:
    """Posture (0..3) of each joint row: the closed-form branch whose solution of the row's own pose equals the
    row (every joint modulo a turn), shifted right by one. -1 where no branch matches (no closed form)."""
    from . import analytic_ik
    Q = np.asarray(Q, float).reshape(-1, robot.dof)
    ik = analytic_ik.for_robot(robot)
    if ik is None or not len(Q):
        return np.full(len(Q), -1, int)
    T = ik.fk(Q)
    S, V = ik.solve(T, Q)
    d = S - Q[:, None, :]
    d = np.abs(d - 2 * math.pi * np.round(d / (2 * math.pi))).max(axis=2)
    d = np.where(V, d, np.inf)
    code = np.argmin(d, axis=1)
    ok = np.isfinite(d[np.arange(len(Q)), code]) & (d[np.arange(len(Q)), code] < 1e-6)
    return np.where(ok, code >> 1, -1)


def classify_code(robot, Q) -> np.ndarray:
    """The closed-form branch code (0..7: configuration and wrist branch) of each joint row, -1 where none matches."""
    from . import analytic_ik
    Q = np.asarray(Q, float).reshape(-1, robot.dof)
    ik = analytic_ik.for_robot(robot)
    if ik is None or not len(Q):
        return np.full(len(Q), -1, int)
    S, V = ik.solve(ik.fk(Q), Q)
    d = S - Q[:, None, :]
    d = np.abs(d - 2 * math.pi * np.round(d / (2 * math.pi))).max(axis=2)
    d = np.where(V, d, np.inf)
    code = np.argmin(d, axis=1)
    ok = np.isfinite(d[np.arange(len(Q)), code]) & (d[np.arange(len(Q)), code] < 1e-6)
    return np.where(ok, code, -1)


def _fixed(cfg) -> bool:
    return bool(cfg) and str(cfg.get("wrist", "free")) == "fixed"


def _classes(cfg):
    """The classes a step's configuration is chosen from: 4 (shoulder and elbow; the wrist branch free) or, with the
    wrist branch fixed too (cfg "wrist": "fixed"), the 8 closed-form branch codes."""
    return range(8) if _fixed(cfg) else range(4)


def _br(cfg, c) -> List[int]:
    return [int(c)] if _fixed(cfg) else branches_of(c)


def _cname(cfg, c) -> str:
    return "{}, wrist branch {}".format(name(int(c) >> 1), int(c) & 1) if _fixed(cfg) else name(c)


def _cls(cfg, robot, Q) -> np.ndarray:
    return classify_code(robot, Q) if _fixed(cfg) else classify(robot, Q)


def units(moves) -> List[tuple]:
    """(a, b) index ranges of the passes of a step's moves: the link moves into a pass, its approach and entry,
    its cuts and its retract (the first non-cut move after its last cut). The last unit runs to the end: the moves
    after the step's last cut (its retract, all of it) stay with their pass, so they are solved at the table angle
    of the cut they leave. Until 2026-11-29 they were a unit of their own, without a cut, and kept the step's table
    angle when their pass had been given a table offset: the retract's first sample stood at one table angle and
    the rest at another (statue roughing setup 9: 25 deg and 70 deg), and all but that first sample were trimmed."""
    out, a, n = [], 0, len(moves)
    last = max((k for k in range(n) if moves[k][0] in CUT_KINDS), default=-1)
    for k in range(1, n):
        if moves[k][0] not in CUT_KINDS and moves[k - 1][0] in CUT_KINDS and k < last:
            out.append((a, k + 1))
            a = k + 1
    if a < n:
        out.append((a, n))
    return [u for u in out if u[1] > u[0]]


def _first_cut(moves, a, b) -> Optional[int]:
    return next((k for k in range(a, b) if moves[k][0] in CUT_KINDS), None)


UNWIND_DEG = 180.0   # an unwind of the wrist: a net turn over half a turn of axis 4, axis 6 or their sum between two
#                     cuts with the wrist branch kept (the spin about an axisymmetric tool never needs more; a reporting
#                     definition, not a physical constant)


def wrist_turn_deg(qa, qb) -> float:
    """The net wrist turn (deg) from joints qa to qb: the largest of |dq4|, |dq6| and |dq4 + dq6|; 0 when the wrist
    branch (the sign of joint 5) changes (a wrist flip, counted on its own)."""
    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    if len(qa) != 6 or (qa[4] < 0) != (qb[4] < 0):
        return 0.0
    d = np.degrees(qb - qa)
    return float(max(abs(d[3]), abs(d[5]), abs(d[3] + d[5])))


def unwinds(kinds, qs, oks=None) -> List[dict]:
    """The unwind moves of a solved step: per link between two cut runs (the last cut sample before, the first after)
    whose net wrist turn is over UNWIND_DEG: {name, s, g, axis4_deg, axis6_deg, sum_deg}."""
    cut = [k in CUT_KINDS and (oks is None or bool(oks[i])) for i, k in enumerate(kinds)]
    out, last = [], None
    for i, c in enumerate(cut):
        if not c:
            continue
        if last is not None and last != i - 1:
            t = wrist_turn_deg(qs[last], qs[i])
            if t > UNWIND_DEG:
                d = np.degrees(np.asarray(qs[i], float) - np.asarray(qs[last], float))
                out.append({"name": "unwind wrist {}".format(len(out) + 1), "s": int(last), "g": int(i),
                            "axis4_deg": round(float(d[3]), 1), "axis6_deg": round(float(d[5]), 1),
                            "sum_deg": round(float(d[3] + d[5]), 1)})
        last = i
    return out


def _first_cut_q(moves, qs, fol, a, b):
    k = next((k for k in range(a, b) if fol[k]), None)
    return None if k is None else np.asarray(qs[k], float)


def _with_e1(m, e):
    attrs = dict(m[3]) if len(m) > 3 and isinstance(m[3], dict) else {}
    attrs["e1"] = float(e)
    return (m[0], np.asarray(m[1], float), np.asarray(m[2], float) if len(m) > 2 else np.array([0.0, 0.0, 1.0]),
            attrs) + tuple(m[4:])


class _Solver:
    """The ladder of statue_ops.solve_e1_moves (moves in the part frame, a table angle each, in pieces of whole
    chains), with the nodes limited to one posture."""

    def __init__(self, robot, backend, work, F, yaw0, spins, max_step_deg):
        from . import statue_ops as SO
        self.robot, self.backend, self.yaw0, self.spins = robot, backend, float(yaw0), list(spins)
        self.Fr, self.wk = SO._frames(work, F, yaw0)
        self.inv_tcp = np.linalg.inv(robot.tcp_offset)
        self.max_step = math.radians(max_step_deg)
        self.ladder_calls = 0
        self.bound_checks = 0
        self.node_cost = None        # an extra cost per ladder node (a setup step: the wrist turn), or None

    def rungs(self, moves, e_deg):
        """Per move the (spins, 4, 4) tool0 poses of statue_ops._pose_of (the move turned into the frame of the table
        at yaw0 by its own table angle), all at once (program.tool_poses: the same construction to rounding)."""
        from . import program
        n, ns = len(moves), len(self.spins)
        if not n:
            return []
        P = np.array([np.asarray(m[1], float) for m in moves])
        A = np.array([np.asarray(m[2] if len(m) > 2 else [0.0, 0.0, 1.0], float) for m in moves])
        ang = np.radians(np.asarray(e_deg, float)) - self.yaw0
        c, s = np.cos(ang), np.sin(ang)
        Rz = np.zeros((n, 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
        M = np.einsum("ji,njk,kl->nil", self.Fr, Rz, self.Fr)          # Fr^T Rz Fr
        P2, A2 = np.einsum("nij,nj->ni", M, P), np.einsum("nij,nj->ni", M, A)
        T = program.tool_poses(self.wk, np.repeat(P2, ns, axis=0), np.repeat(A2, ns, axis=0),
                               np.tile(np.asarray(self.spins, float), n)) @ self.inv_tcp
        return list(T.reshape(n, ns, 4, 4))

    def mask(self, rungs) -> Optional[np.ndarray]:
        fn = getattr(self.backend, "ik_branch_mask", None)
        return None if fn is None else fn(rungs)

    def blocked(self, rungs, e_deg, branches, idx, hint) -> int:
        """How many of the rungs `idx` have no collision-free node in `posture` at their table angles (e_deg): such
        a sample cannot be cut there, so the count bounds what a ladder run could cut, before it runs. The nodes are
        those the ladder gets (every branch of the posture, the winds nearest the hint and zero); another wind of a
        joint is the same pose, so the collision answer is the ladder's own (planner.collides_many)."""
        idx = list(idx)
        if not idx:
            return 0
        fn = getattr(self.backend, "ik_layer_fn", None)
        layer = fn([rungs[k] for k in idx], branches=branches) if fn is not None else None
        if layer is None:
            return 0
        Qs, Es, own = [], [], []
        for j, k in enumerate(idx):
            Q, _ = layer(j, None if hint is None else np.asarray(hint, float))
            if len(Q):
                Qs.append(np.asarray(Q, float))
                Es.append(np.full(len(Q), math.radians(float(e_deg[k]))))
                own.append(np.full(len(Q), j))
        if not Qs:
            return len(idx)
        from .planner import collides_many
        own = np.concatenate(own)
        hit = np.asarray(collides_many(self.backend, np.concatenate(Qs), np.concatenate(Es)), bool)
        self.bound_checks += len(own)
        free = np.zeros(len(idx), bool)
        free[own[~hit]] = True
        return int((~free).sum())

    def solve(self, moves, e_deg, q, branches, e_seed=None, rungs=None):
        """(qs, oks, chosen) of the moves solved with the nodes of `posture` only (None = every branch), from q.
        `rungs`: the moves' poses (rungs()) when known."""
        from . import statue_ops as SO
        from .planner import ladder
        n = len(moves)
        rungs = self.rungs(moves, e_deg) if rungs is None else rungs
        e_rad = np.radians(np.asarray(e_deg, float))
        ext = [[float(e)] * len(self.spins) for e in e_rad]
        br = None if branches is None else list(branches)
        by = {}
        seed = np.asarray(q, float)
        eseed = float(e_rad[0]) if e_seed is None else math.radians(float(e_seed))
        bounds = SO._chain_starts(moves) + [n]
        a = 0
        while a < n:
            b = next((x for x in bounds if x >= a + SO.LADDER_PIECE), n)
            res = ladder(rungs[a:b], self.backend, seed=seed, max_step=self.max_step, ext=ext[a:b], ext_seed=eseed,
                         branches=br, node_cost=self.node_cost)
            self.ladder_calls += 1
            for r, qq, ch in zip(res.rungs, res.joints, res.choice):
                by[a + r] = (qq, ch)
            if res.joints:
                seed = np.asarray(res.joints[-1], float)
                eseed = float(e_rad[a + res.rungs[-1]])
            a = b
        qs, oks, chosen = [], [], []
        last = np.asarray(q, float)
        for k in range(n):
            if k in by:
                last = np.asarray(by[k][0], float)
                qs.append(last)
                oks.append(True)
                chosen.append(self.spins[by[k][1]])
            else:
                qs.append(last)
                oks.append(False)
                chosen.append(chosen[-1] if chosen else 0.0)
        return qs, oks, chosen


def _turn_cost(wl, weight: float = TURN_COST_WEIGHT):
    """Node cost of the ladder in a setup step: weight x max(|axis 4|, |axis 6|, |axis 4 + axis 6|)^2 (rad, from the
    neutral angles of the wrist turn limit `wl`)."""
    n4, n6 = math.radians(float(wl.get("neutral4_deg", 0.0))), math.radians(float(wl.get("neutral6_deg", 0.0)))

    def cost(Q):
        Q = np.asarray(Q, float)
        d4, d6 = Q[..., 3] - n4, Q[..., 5] - n6
        t = np.maximum(np.maximum(np.abs(d4), np.abs(d6)), np.abs(d4 + d6))
        return weight * t * t
    cost.reuse_key = ("turn_cost", float(weight), n4, n6)      # the whole of what it depends on (studio.reuse)
    return cost


def _setup_bound(sol, cfg, wl, moves, e_deg) -> tuple:
    """(cut samples with a joint solution inside the limits of the solver's backend in one class, their mean least
    wrist turn in whole degrees) of the class that reaches the most, then turns the wrist least: IK alone, every
    spin candidate, each solution at the wind nearest the neutral wrist. Without a closed form: (0, inf)."""
    ik = getattr(getattr(sol.backend, "cell", None), "analytic", None)
    if ik is None or not len(moves):
        return 0, math.inf
    R = sol.rungs(moves, e_deg)
    F = np.ascontiguousarray(np.concatenate(R), dtype=float)
    n4, n6 = math.radians(float(wl.get("neutral4_deg", 0.0))), math.radians(float(wl.get("neutral6_deg", 0.0)))
    ref = np.array([0.0, 0.0, 0.0, n4, 0.0, n6])
    Ts = []
    for a in range(0, len(F), 4096):
        Q, ok = ik.solve(F[a:a + 4096])
        W, ins = ik.wrap_near(Q, ref)
        d4, d6 = W[..., 3] - n4, W[..., 5] - n6
        t = np.maximum(np.maximum(np.abs(d4), np.abs(d6)), np.abs(d4 + d6))
        Ts.append(np.where(ok & ins, t, np.inf))
    T = np.concatenate(Ts).reshape(len(moves), -1, 8)
    best = (0, math.inf)
    for p in _classes(cfg):
        t = T[:, :, _br(cfg, p)].reshape(len(moves), -1).min(axis=1)
        got = np.isfinite(t)
        key = (int(got.sum()), float(round(math.degrees(float(t[got].mean())))) if got.any() else math.inf)
        if key[0] > best[0] or (key[0] == best[0] and key[1] < best[1]):
            best = key
    return best


def _setup_table(sol, cfg, wl, moves, e_deg, iscut) -> dict:
    """The constant table turn of a setup step (module text): {"cut_samples", "bound_samples", "in_limit_before",
    "turn_deg_before", "shift_deg", "in_limit_after", "turn_deg_after", "tried"}. Counts and turns are those of
    _setup_bound on at most SETUP_BOUND_SAMPLES cut samples. The turn that reaches the most cut samples is kept;
    of those that reach as many, the one with the least mean wrist turn (the table turns, not the wrist); of
    those, the smaller table turn."""
    cut = np.nonzero(iscut)[0]
    cut = cut[::max(int(math.ceil(len(cut) / float(SETUP_BOUND_SAMPLES))), 1)]
    sub = [moves[k] for k in cut]
    c0 = _setup_bound(sol, cfg, wl, sub, e_deg[cut])
    best = (c0, 0.0)
    out = {"cut_samples": int(iscut.sum()), "bound_samples": int(len(cut)), "in_limit_before": c0[0],
           "turn_deg_before": None if not math.isfinite(c0[1]) else c0[1], "tried": 0}
    step = float(cfg.get("setup_table_step_deg", 10.0))
    e_lo, e_hi = float(cfg.get("e1_min", -360.0)), float(cfg.get("e1_max", 360.0))
    k = 1
    while step > 0 and k * step <= 180.0 + 1e-9:
        for s_ in ((1.0, -1.0) if k * step < 180.0 - 1e-9 else (1.0,)):
            ev = e_deg[cut] + s_ * k * step
            if ev.min() < e_lo - 1e-9 or ev.max() > e_hi + 1e-9:
                continue
            got = _setup_bound(sol, cfg, wl, [_with_e1(m, e) for m, e in zip(sub, ev)], ev)
            out["tried"] += 1
            if got[0] > best[0][0] or (got[0] == best[0][0] and got[1] < best[0][1]):
                best = (got, s_ * k * step)          # an equal count and turn keeps the smaller table turn
        k += 1
    out.update(shift_deg=float(best[1]), in_limit_after=int(best[0][0]),
               turn_deg_after=None if not math.isfinite(best[0][1]) else best[0][1])
    return out


def followed(moves, qs, oks, lim) -> np.ndarray:
    """Per move: a cut sample that is reached and follows from the cut before within the joint step limit (what
    statue_ops.split_unfollowed posts)."""
    n = len(moves)
    out = np.zeros(n, bool)
    prev = None
    for k in range(n):
        if moves[k][0] not in CUT_KINDS:
            prev = None
            continue
        if not oks[k]:
            prev = None
            continue
        if prev is None or float(np.max(np.abs(np.asarray(qs[k]) - np.asarray(prev)))) <= lim:
            out[k] = True
        prev = qs[k]
    return out


def _cut_mm(moves, mask, a, b) -> float:
    L = 0.0
    for k in range(max(a, 1), b):
        if mask[k] and moves[k][0] in CUT_KINDS:
            L += float(np.linalg.norm(np.asarray(moves[k][1], float) - np.asarray(moves[k - 1][1], float)))
    return L


def relink(model, cutter, ret, app, clearance: float, margin: float):
    """The link moves from a retract move to an approach move (both part-frame moves with a table angle), made as
    statue.passes_to_moves makes them: a table turn over 60 degrees or a blocked straight link turns the table on
    the safe cylinder (statue.link_turning), else statue.link with the table angle interpolated. The last move is the
    approach. Returns (moves, clear)."""
    from .. import statue as S
    lp, la, le = np.asarray(ret[1], float), np.asarray(ret[2], float), float(ret[3]["e1"])
    ap, aa, ae = np.asarray(app[1], float), np.asarray(app[2], float), float(app[3]["e1"])
    out = []
    if abs(ae - le) > 60.0 or (not S._segment_clear(model, cutter, lp, la, ap, aa, margin) and
                               S._lifted(model, cutter, lp, la, ap, aa, clearance, margin) is None):
        pts, clear = S.link_turning(model, cutter, lp, la, le, ap, aa, ae, clearance, margin)
        for p, a, e in pts:
            out.append(("rapid", _floor(p), np.asarray(a, float), {"e1": float(e)}))
    else:
        pts, clear = S.link(model, cutter, lp, la, ap, aa, clearance, margin)
        for j, (p, a) in enumerate(pts):
            f = (j + 1) / len(pts)
            out.append(("rapid", _floor(p), np.asarray(a, float), {"e1": le + (ae - le) * f}))
    if out:     # the approach itself, exactly as generated
        out[-1] = ("rapid", np.asarray(app[1], float), aa, dict(app[3]))
    return out, clear


def _floor(p, floor_z: float = 1.0):
    p = np.asarray(p, float)
    return np.array([p[0], p[1], floor_z]) if p[2] < floor_z else p


# ---------------------------------------------------------------- wrist turn limit (cables and hose along the arm)
def wrist_settings(cfg) -> Optional[dict]:
    """The wrist turn limit from a station or cell value: None (default) = the robot's own joint limits, nothing
    narrowed. A dict: "axis4_deg" and "axis6_deg" (degrees each way from the neutral angle; either may be left out),
    "neutral4_deg" and "neutral6_deg" (default 0), "axis5_deg" ([low, high], optional), "axis46_sum_deg" (optional: a
    combined limit |(q4 - neutral4) + (q6 - neutral6)| <= this, the joint restriction of Carlson et al. 2016,
    10.1016/j.procir.2016.01.022, whose value is cell-specific). No value is assumed: the limit belongs to
    the cell (its hose and cable pack and how it is fitted to the arm). Every entry is a finite number inside its
    input range, as the cable allowance's entries are (studio.cell_limits): a limit over 0 and at most
    INPUT_MAX_TURN_DEG, a neutral angle or an axis 5 bound within 360 deg. A bool, a string, NaN or inf is refused
    with CableInputError (a ValueError), never converted: a NaN neutral or an inf limit would switch the limit off."""
    if cfg is None or cfg is False or cfg == {}:
        return None
    if not isinstance(cfg, dict):
        raise ValueError("wrist_turn_limit is a dict (axis4_deg, axis6_deg, neutral4_deg, neutral6_deg, axis5_deg)")
    from .cell_limits import INPUT_MAX_TURN_DEG, CableInputError

    def num(key, v, lo, hi, lo_open=False) -> float:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise CableInputError("wrist_turn_limit {}: {!r} is not a number".format(key, v))
        f = float(v)
        if not math.isfinite(f) or not (f > lo if lo_open else f >= lo) or not f <= hi:
            raise CableInputError("wrist_turn_limit {}: {!r} is outside {}{:g} .. {:g}]".format(
                key, v, "(" if lo_open else "[", lo, hi))
        return f

    out = {}
    for k in ("axis4_deg", "axis6_deg"):
        if cfg.get(k) is not None:
            out[k] = num(k, cfg[k], 0.0, INPUT_MAX_TURN_DEG, lo_open=True)
    for k in ("neutral4_deg", "neutral6_deg"):
        out[k] = 0.0 if cfg.get(k) is None else num(k, cfg[k], -360.0, 360.0)
    if cfg.get("axis5_deg") is not None:
        try:
            lo, hi = cfg["axis5_deg"]
        except (TypeError, ValueError):
            raise CableInputError("wrist_turn_limit axis5_deg is [low, high]") from None
        lo, hi = num("axis5_deg low", lo, -360.0, 360.0), num("axis5_deg high", hi, -360.0, 360.0)
        if not lo < hi:
            raise ValueError("wrist_turn_limit axis5_deg is [low, high] with low < high")
        out["axis5_deg"] = [lo, hi]
    if cfg.get("axis46_sum_deg") is not None:
        out["axis46_sum_deg"] = num("axis46_sum_deg", cfg["axis46_sum_deg"], 0.0, INPUT_MAX_TURN_DEG, lo_open=True)
    if cfg.get("cable_rule") is not None:
        out["cable_rule"] = cfg["cable_rule"]
    return out if any(k in out for k in ("axis4_deg", "axis6_deg", "axis5_deg", "axis46_sum_deg", "cable_rule")) \
        else None


class WristRule:
    """A combined limit on q4 + q6 (centre, half width, rad, or None) and the cell's cable rule
    (studio.cell_limits.CableRule, or None): bad(W) per joint row."""

    def __init__(self, ws, rule):
        self.ws, self.rule = ws, rule

    def bad(self, W):
        W = np.asarray(W, float)
        out = np.zeros(W.shape[:-1], bool)
        if self.ws is not None:
            out |= ~(np.abs(W[..., 3] + W[..., 5] - self.ws[0]) <= self.ws[1] + 1e-9)     # NaN: outside
        if self.rule is not None:
            out |= self.rule.bad(W)
        return out


def wrist_sum(cfg):
    """(centre, half width) rad of the combined limit on q4 + q6, a WristRule when the cable rule of the cell is in
    force too ("cable_rule"), or None."""
    if not cfg:
        return None
    ws = None
    if cfg.get("axis46_sum_deg") is not None:
        ws = (math.radians(cfg.get("neutral4_deg", 0.0) + cfg.get("neutral6_deg", 0.0)),
              math.radians(cfg["axis46_sum_deg"]))
    if cfg.get("cable_rule") is not None:
        return WristRule(ws, cfg["cable_rule"])
    return ws


def wrist_window(robot, cfg) -> tuple:
    """(lower, upper) joint limits (rad) of a 6-axis arm with the wrist turn limit applied (the intersection with
    the robot's own limits). cfg None: the robot's limits unchanged."""
    lo, hi = np.asarray(robot.lower, float).copy(), np.asarray(robot.upper, float).copy()
    if cfg is None or len(lo) != 6:
        return lo, hi
    for j, key, nk in ((3, "axis4_deg", "neutral4_deg"), (5, "axis6_deg", "neutral6_deg")):
        if key in cfg:
            c, w = math.radians(cfg[nk]), math.radians(cfg[key])
            lo[j], hi[j] = max(lo[j], c - w), min(hi[j], c + w)
    if "axis5_deg" in cfg:
        lo[4], hi[4] = max(lo[4], math.radians(cfg["axis5_deg"][0])), min(hi[4], math.radians(cfg["axis5_deg"][1]))
    if np.any(lo > hi):
        raise ValueError("wrist_turn_limit leaves no joint range inside the robot's limits")
    return lo, hi


def wrist_text(cfg) -> str:
    if not cfg:
        return "the robot's joint limits"
    parts = []
    for a, key, nk in (("axis 4", "axis4_deg", "neutral4_deg"), ("axis 6", "axis6_deg", "neutral6_deg")):
        if key in cfg:
            parts.append("{} {:g} deg each way from {:g} deg".format(a, cfg[key], cfg[nk]))
    if "axis5_deg" in cfg:
        parts.append("axis 5 from {:g} to {:g} deg".format(*cfg["axis5_deg"]))
    if "axis46_sum_deg" in cfg:
        parts.append("|axis 4 + axis 6| at most {:g} deg about {:g} deg".format(
            cfg["axis46_sum_deg"], cfg.get("neutral4_deg", 0.0) + cfg.get("neutral6_deg", 0.0)))
    if cfg.get("cable_rule") is not None:
        parts.append("cable rule: " + cfg["cable_rule"].text())
    return "wrist turn limit: " + ", ".join(parts)


def pin_branches(ik, branches) -> None:
    """Keep the closed-form IK copy `ik` on the branch codes `branches` (studio.analytic_ik, 0..7): its solve()
    reports every other branch as not solved, so every caller of the copy (nearest, chain, branches, the ladder's
    layers and masks) sees only them. One arm configuration for a whole program (studio.arm_config). The copy only:
    never the robot's own IK."""
    if branches is None or ik is None:
        return
    keep = np.zeros(8, bool)
    keep[[int(b) for b in branches]] = True
    base = ik.solve

    def solve(T, hint=None):
        Q, V = base(T, hint)
        return Q, np.asarray(V, bool) & keep[None, :]
    ik.solve = solve
    ik.pinned = tuple(sorted(int(b) for b in branches))


def limited_robot(robot, cfg, branches=None):
    """A copy of the robot whose moving joints carry the wrist turn window as their limits, with its own closed-form
    IK (a copy of the robot's, the window and the combined limit set on it) and `wrist_sum` (read by
    lithocam.linkplan). The robot itself, its joints and its IK are not changed. cfg None: the robot's own limits.
    `branches`: the IK copy keeps to these branch codes (pin_branches). cfg and branches None: the robot itself."""
    if cfg is None and branches is None:
        return robot
    import copy
    from . import analytic_ik
    if cfg is None:
        lo, hi = np.asarray(robot.lower, float).copy(), np.asarray(robot.upper, float).copy()
        ws = None
    else:
        lo, hi = wrist_window(robot, cfg)
        ws = wrist_sum(cfg)
    ik0 = analytic_ik.for_robot(robot)
    jm = {id(j): copy.copy(j) for j in robot.joints}
    rw = copy.copy(robot)
    rw.__dict__.pop("_analytic_ik", None)
    rw.__dict__.pop("_analytic_sig", None)
    rw.joints = [jm[id(j)] for j in robot.joints]
    rw.active = [jm.get(id(j)) or copy.copy(j) for j in robot.active]
    for j, jt in enumerate(rw.active):
        jt.lower, jt.upper = float(lo[j]), float(hi[j])
    rw.wrist_sum = ws
    if cfg is not None:
        rw.wrist_cfg = dict(cfg)
    if ik0 is not None:
        ikw = copy.copy(ik0)
        ikw.robot = rw
        ikw.lower, ikw.upper, ikw.wrist_sum = lo.copy(), hi.copy(), ws
        pin_branches(ikw, branches)
        rw._analytic_ik = ikw
        rw._analytic_sig = analytic_ik._signature(rw)
    elif branches is not None:
        raise ValueError("one arm configuration needs the robot's closed-form IK")
    if ws is not None and not isinstance(ws, tuple):
        # the cable rule depends on axis 5 and is no joint window: the numeric solver (the re-solves after a split,
        # the repair ladder, the link ends) reports a solution beyond it as not found
        base_solve = rw.solve_pose

        def solve_pose(target, seed, *a, **kw):
            q_, ok_ = base_solve(target, seed, *a, **kw)
            if ok_ and len(np.asarray(q_)) == 6 and bool(analytic_ik.wrist_sum_bad(np.asarray(q_, float)[None], ws)[0]):
                return q_, False
            return q_, ok_
        rw.solve_pose = solve_pose
    return rw


class _WristCell:
    """A view of a collision cell (lithocam.robot.Cell) with the wrist turn window as its joint limits: its own
    closed-form IK copy, limits, ik, within_limits and wrap variants (the cell's, those outside the window left out).
    Everything else is the cell's own (reads and writes go to it)."""

    def __init__(self, cell, analytic, lo, hi, ws):
        d = self.__dict__
        d["_cell"], d["analytic"], d["limits"], d["_ws"] = cell, analytic, np.c_[lo, hi], ws

    def __getattr__(self, k):
        return getattr(self.__dict__["_cell"], k)

    def __setattr__(self, k, v):
        setattr(self.__dict__["_cell"], k, v)

    def _inside(self, Q) -> np.ndarray:
        Q = np.asarray(Q, float)
        Q = Q.reshape(-1, len(self.limits))
        return ~outside_window(Q, self.limits[:, 0], self.limits[:, 1], self._ws)

    def within_limits(self, q) -> bool:
        return bool(self._inside(q)[0])

    def ik(self, T, seed=None, *a, **kw):
        if self.analytic is not None:
            return self.analytic.branches(np.asarray(T, dtype=np.float64), seed)
        return [q for q in self._cell.ik(T, seed, *a, **kw) if self.within_limits(q)]

    def wrap_variants(self, q):
        return [w for w in self._cell.wrap_variants(q) if self.within_limits(w)]

    def wrap_variants_array(self, sols):
        C = np.asarray(self._cell.wrap_variants_array(sols))
        return C[self._inside(C)] if len(C) else C


def limited_backend(backend, robot_w, cfg, branches=None):
    """A view of the backend whose cell is _WristCell (the window of `cfg`): the backend's own methods run on the
    view, every attribute is read from and written to the backend itself (its collision scene, cutter and table
    state stay one), only `cell` differs. The backend is not changed. `branches`: the view's IK keeps to these branch
    codes (pin_branches). cfg and branches None, or no cell: the backend itself."""
    inner = getattr(backend, "__dict__", {}).get("_inner") if backend is not None else None
    on = cfg is not None or branches is not None
    if on and inner is not None and "_run" in backend.__dict__:
        # a backend that passes everything on to the one inside it (studio.parallel.PooledBackend: the parent's
        # backend when workers share the collision checks): the view is made of the backend inside, and the pool
        # wraps the view. A view of the wrapper itself found its IK methods through the wrapper's __getattr__,
        # bound to the backend inside: the ladder then solved outside the wrist turn limit (planner round 10: a
        # roughing setup posted 25,550 of 25,611 samples beyond the cable rule with two workers, none with one)
        return type(backend)(limited_backend(inner, robot_w, cfg, branches), backend._run)
    cell = getattr(backend, "cell", None) if backend is not None else None
    if not on or cell is None:
        return backend
    import copy
    lo, hi = np.asarray(robot_w.lower, float), np.asarray(robot_w.upper, float)   # robot_w carries the window
    ws = None if cfg is None else wrist_sum(cfg)
    an = getattr(cell, "analytic", None)
    if an is not None:
        an = copy.copy(an)
        an.lower, an.upper, an.wrist_sum = lo.copy(), hi.copy(), ws
        pin_branches(an, branches)
    elif branches is not None:
        raise ValueError("one arm configuration needs the cell's closed-form IK")
    wcell = _WristCell(cell, an, lo, hi, ws)
    base = type(backend)

    def _ga(self, k):
        if k in ("_wb_orig", "_wb_cell", "__class__", "__dict__"):
            return object.__getattribute__(self, k)
        if k == "cell":
            return object.__getattribute__(self, "_wb_cell")
        d = object.__getattribute__(self, "_wb_orig").__dict__
        if k in d:
            return d[k]
        return object.__getattribute__(self, k)

    def _sa(self, k, v):
        setattr(object.__getattribute__(self, "_wb_orig"), k, v)

    view = type("Wrist" + base.__name__, (base,), {"__getattribute__": _ga, "__setattr__": _sa})
    obj = object.__new__(view)
    object.__setattr__(obj, "_wb_orig", backend)
    object.__setattr__(obj, "_wb_cell", wcell)
    return obj


class wrist_scope:
    """Context manager over a step's planning: yields (robot, backend) views that keep axes 4, 5 and 6 inside the
    wrist turn window (limited_robot, limited_backend), so the ladder, the re-entries, the link-end repair, the repair
    ladder and the link planner all keep them inside it. `links` (a studio.program._Links) holds the views for the
    scope and gets its own robot and backend back on exit, also on an error. No robot, joint, IK or cell is changed.
    cfg None: the robot and the backend themselves. `branches`: the views also keep the IK on these branch codes (one
    arm configuration for the program, studio.arm_config)."""

    def __init__(self, robot, backend, cfg, links=None, branches=None):
        self.robot, self.backend, self.cfg, self.links = robot, backend, cfg, links
        self.branches = branches
        self._saved = None

    def __enter__(self):
        if self.cfg is None and self.branches is None:
            return self.robot, self.backend
        rw = limited_robot(self.robot, self.cfg, self.branches)
        bw = limited_backend(self.backend, rw, self.cfg, self.branches)
        if self.links is not None:
            self._saved = (self.links.robot, self.links.backend)
            self.links.robot, self.links.backend = rw, bw
        return rw, bw

    def __exit__(self, *exc):
        if self._saved is not None:
            self.links.robot, self.links.backend = self._saved
            self._saved = None
        return False


def outside_window(Q, lo, hi, ws=None) -> np.ndarray:
    """Per joint row: outside the limits (lo, hi) by more than 1e-9 rad, or beyond the combined limit ws on q4 + q6."""
    Q = np.asarray(Q, float).reshape(-1, len(lo))
    bad = np.any(~((Q >= lo - 1e-9) & (Q <= hi + 1e-9)), axis=1)      # a NaN joint is outside
    if ws is not None and Q.shape[1] == 6:
        from .analytic_ik import wrist_sum_bad
        bad |= wrist_sum_bad(Q, ws)
    return bad


def plan(robot, backend, work, F, rmoves, q, spins, e1_deg, yaw0: float, max_step_deg: float, cfg: dict,
         clearance: float = 15.0, margin: float = 1.0):
    """The posture plan of one statue step (see the module text). Returns (moves, e1_deg, qs, oks, chosen, report)
    with the moves in their new order (part frame, table angle each), their joints from the posture-limited ladder,
    or None when the backend has no closed form (then the caller keeps the ladder's own choice)."""
    import time
    t0 = time.perf_counter()
    sol = _Solver(robot, backend, work, F, yaw0, spins, max_step_deg)
    moves = [_with_e1(m, e) for m, e in zip(rmoves, e1_deg)]
    e_deg = np.asarray(e1_deg, float).copy()
    n = len(moves)
    iscut = np.array([m[0] in CUT_KINDS for m in moves])
    R_all = sol.rungs(moves, e_deg)
    M = sol.mask(R_all)
    if M is None or not n:
        return None
    lim = math.radians(max_step_deg)
    q_seed = q                   # the joints pass 1 is solved from
    if cfg.get("setup_table") and getattr(robot, "wrist_cfg", None) and iscut.any():
        # a setup step under a wrist turn limit (module text): the table turned by a constant where the IK alone
        # says more cut samples lie inside the limit; then the least wrist turn asked of the ladder
        wl_ = robot.wrist_cfg
        st_ = _setup_table(sol, cfg, wl_, moves, e_deg, iscut)
        if st_["shift_deg"]:
            e_deg = e_deg + st_["shift_deg"]
            moves = [_with_e1(m, e) for m, e in zip(moves, e_deg)]
            R_all = sol.rungs(moves, e_deg)
            M = sol.mask(R_all)
        sol.node_cost = _turn_cost(wl_)
        q_seed = np.asarray(q, float).copy()
        if len(q_seed) == 6:     # the wrist the step starts from is not counted: the link into the step is planned
            q_seed[3] = math.radians(float(wl_.get("neutral4_deg", 0.0)))
            q_seed[5] = math.radians(float(wl_.get("neutral6_deg", 0.0)))
    else:
        st_ = None
    # the main posture: reaches the most cut samples (IK and limits); ties: the start joints' posture
    C_ = list(_classes(cfg))
    reach = np.array([int((M[iscut][:, _br(cfg, p)].any(axis=1)).sum()) for p in C_])
    p_start = int(_cls(cfg, robot, np.asarray(q, float)[None])[0])
    order = sorted(C_, key=lambda p: (-reach[p], p != p_start, -p))
    main = order[0]
    rep = {"posture_mode": cfg["mode"], "posture_wrist": "fixed" if _fixed(cfg) else "free", "posture_main": _cname(cfg, main),
           "posture_reach_ik": {_cname(cfg, p): int(reach[p]) for p in C_},
           "posture_units": 0, "posture_table_tried": 0, "posture_table_units": 0, "posture_table_gain": 0,
           "posture_choice": "one configuration", "posture_regions": [_cname(cfg, main)], "posture_repositioning_moves": [],
           "posture_region_units": 0, "posture_region_gain": 0, "posture_region_mm": 0.0}
    rep["posture_main_branches"] = [int(b) for b in _br(cfg, main)]
    if st_ is not None:
        rep["posture_setup_table"] = st_
    U = units(moves)
    rep["posture_units"] = len(U)
    # pass 1: the main configuration over the whole step
    rep["posture_prep_s"] = round(time.perf_counter() - t0, 1)
    qs, oks, chosen = sol.solve(moves, e_deg, q_seed, _br(cfg, main), rungs=R_all)
    fol = followed(moves, qs, oks, lim)
    rep["posture_pass1_s"] = round(time.perf_counter() - t0 - rep["posture_prep_s"], 1)
    offset = {}                  # unit index -> table offset (deg)
    seg = {}                     # unit index -> (qs, oks, chosen) of a unit solved again
    alt = {}                     # unit index -> (cut samples followed, configuration, solution) of the best other one
    table = [float(v) for v in cfg.get("table_deg", ())]
    e_lo, e_hi = float(cfg.get("e1_min", -360.0)), float(cfg.get("e1_max", 360.0))
    min_gain = max(int(cfg.get("min_gain_samples", 1)), 1)
    n_cut = n_pass1 = n_one = n_free = 0
    mm_all = _cut_mm(moves, iscut, 0, n)
    mm_one = 0.0
    wl = getattr(robot, "wrist_cfg", None)      # a wrist turn limit in force (limited_robot), else None
    last_cut = None              # the joints of the last cut sample before the pass (main configuration)
    if wl:
        # cut samples with an IK solution inside the robot's limits but none inside the wrist turn limit
        orig = getattr(backend, "_wb_orig", None)
        Mf = orig.ik_branch_mask(R_all) if orig is not None else None
        if Mf is not None:
            lost = Mf.any(axis=1) & ~M.any(axis=1) & iscut
            # a cut the stone guard stops is not the cable's: its tool bodies are within their clearance of the
            # stone present at any wrist angle (studio.causes; planner round 10: the count held 16,598 such cuts
            # of 21,532 on the round 8 poses)
            from . import causes as _causes
            li = np.nonzero(lost)[0]
            st_ = _causes.stone_stops(backend, robot, [R_all[k] for k in li], e_deg[li]) if len(li) else None
            if st_ is not None:
                rep["wrist_out_of_reach_stone_stopped"] = int(st_.sum())
                lost[li[st_]] = False
            rep["wrist_out_of_reach_samples"] = int(lost.sum())
            rep["wrist_limit"] = wrist_text(wl)
            # where they fall in axis 5: the bends of their solutions inside the robot's own limits
            ik0 = getattr(getattr(orig, "cell", None), "analytic", None)
            if lost.any() and ik0 is not None:
                F_ = np.concatenate([R_all[k] for k in np.nonzero(lost)[0]])
                Q_, ok_ = ik0.solve(np.ascontiguousarray(F_, dtype=float))
                W_, in_ = ik0.wrap_near(Q_, np.zeros(6))
                b5 = np.degrees(W_[..., 4][ok_ & in_])
                if len(b5):
                    rep["wrist_out_of_reach_axis5_deg"] = [round(float(b5.min()), 1), round(float(b5.max()), 1)]
    for ui, (a, b) in enumerate(U):
        ncut = int(iscut[a:b].sum())
        have0 = have = int(fol[a:b].sum())
        n_cut += ncut
        n_pass1 += have0
        q_in = qs[a - 1] if a > 0 else q
        e_in = e_deg[a - 1] if a > 0 else e_deg[a]
        # with a wrist turn limit: the pass entered with an unwind of the wrist (the table is tried first)
        unw0 = bool(wl) and last_cut is not None and _first_cut_q(moves, qs, fol, a, b) is not None and \
            wrist_turn_deg(last_cut, _first_cut_q(moves, qs, fol, a, b)) > UNWIND_DEG
        if have < ncut or unw0:
            # the table turned by a constant offset over the pass, the main configuration kept. Every offset gets an
            # upper bound first, from the IK alone (the cut samples the main configuration reaches at all); the
            # ladder runs on the offsets in the order of that bound and stops when no offset left can do better.
            # The result is the one of trying them all: the most cut samples, then (with a wrist turn limit) no
            # unwind of the wrist into the pass, then the smallest offset.
            best_key, best = (have, -int(unw0), 0.0), None
            cands = []
            for v in table:
                for s_ in (1.0, -1.0):
                    de = s_ * v
                    ev = e_deg[a:b] + de
                    if ev.min() < e_lo - 1e-9 or ev.max() > e_hi + 1e-9:
                        continue
                    mv = [_with_e1(m, e) for m, e in zip(moves[a:b], ev)]
                    Rv = sol.rungs(mv, ev)
                    ub = int(sol.mask(Rv)[iscut[a:b]][:, _br(cfg, main)].any(axis=1).sum())
                    if (ub, 0, -abs(de)) <= best_key:
                        rep["posture_table_skipped"] = rep.get("posture_table_skipped", 0) + 1
                        continue
                    cands.append((ub, de, ev, mv, Rv))
            cands.sort(key=lambda c: (-c[0], abs(c[1]), -c[1]))
            left = [k for k in range(b - a) if iscut[a + k] and not fol[a + k]]
            dt_, bi_ = [], None          # decision counters (lithocam.decisions): [arm, s, bound key] per try
            for ci, (ub, de, ev, mv, Rv) in enumerate(cands):
                if (ub, 0, -abs(de)) <= best_key:
                    rep["posture_table_skipped"] = rep.get("posture_table_skipped", 0) + 1
                    continue
                tc_ = time.perf_counter()
                dt_.append(["de{:+g}".format(de), 0.0, (ub, 0, -abs(de))])
                # the samples the main configuration leaves out now, checked for a collision-free node first
                ub = min(ub, ncut - sol.blocked(Rv, ev, _br(cfg, main), left, q_in))
                if (ub, 0, -abs(de)) <= best_key:
                    rep["posture_table_bound_skipped"] = rep.get("posture_table_bound_skipped", 0) + 1
                    dt_[-1][1] = time.perf_counter() - tc_
                    continue
                r = sol.solve(mv, ev, q_in, _br(cfg, main), e_seed=e_in, rungs=Rv)
                rep["posture_table_tried"] += 1
                fv = followed(mv, *r[:2], lim)
                unw = 0
                if wl and last_cut is not None:
                    fq = _first_cut_q(mv, r[0], fv, 0, b - a)
                    unw = int(fq is not None and wrist_turn_deg(last_cut, fq) > UNWIND_DEG)
                key = (int(fv.sum()), -unw, -abs(de))
                if key > best_key:
                    best_key, best = key, (de, r)
                    bi_ = len(dt_) - 1
                dt_[-1][1] = time.perf_counter() - tc_
            if dt_:
                _dec.record("posture.table", [t[:2] for t in dt_], bi_, kind="best",
                            prunable=[i != bi_ and t[2] <= best_key for i, t in enumerate(dt_)])
            if best is not None:
                offset[ui] = best[0]
                seg[ui] = best[1]
                rep["posture_table_units"] += 1
                rep["posture_table_gain"] += best_key[0] - have
                if unw0 and best_key[1] == 0:
                    rep["posture_table_unwinds_avoided"] = rep.get("posture_table_unwinds_avoided", 0) + 1
                k_ = "{:g}".format(abs(best[0]))
                rep.setdefault("posture_table_offsets", {})
                rep["posture_table_offsets"][k_] = rep["posture_table_offsets"].get(k_, 0) + 1
                have = best_key[0]
        n_one += have
        sub = moves[a:b]
        main_q = seg[ui][:2] if ui in seg else (qs[a:b], oks[a:b])
        fm_ = followed(sub, *main_q, lim)
        mm_one += _cut_mm(sub, fm_, 0, b - a)
        if fm_.any():
            last_cut = np.asarray(main_q[0][int(np.nonzero(fm_)[0][-1])], float)
        free_u = have
        if have < ncut and cfg["mode"] == "one":
            # the other configurations of this pass (the ladder in each, at the generated table angles), only those
            # whose IK upper bound could gain min_gain samples over the main configuration with its table offset,
            # in the order of that bound, until no configuration left can do better
            ubs = sorted(((int(M[a:b][iscut[a:b]][:, _br(cfg, p)].any(axis=1).sum()), p) for p in order[1:]),
                         key=lambda t: -t[0])
            fm0 = followed(sub, *main_q, lim)
            left = [k for k in range(b - a) if iscut[a + k] and not fm0[k]]
            da_, ai_ = [], None          # decision counters (lithocam.decisions): [arm, s, bound] per try
            for ub, p in ubs:
                if ub < have + min_gain or (ui in alt and alt[ui][0] >= ub):
                    rep["posture_alt_skipped"] = rep.get("posture_alt_skipped", 0) + 1
                    continue
                tc_ = time.perf_counter()
                da_.append([_cname(cfg, p), 0.0, ub])
                ub = min(ub, ncut - sol.blocked(R_all[a:b], e_deg[a:b], _br(cfg, p), left, q_in))
                if ub < have + min_gain or (ui in alt and alt[ui][0] >= ub):
                    rep["posture_alt_bound_skipped"] = rep.get("posture_alt_bound_skipped", 0) + 1
                    da_[-1][1] = time.perf_counter() - tc_
                    continue
                r = sol.solve(sub, e_deg[a:b], q_in, _br(cfg, p), e_seed=e_in, rungs=R_all[a:b])
                rep["posture_alt_tried"] = rep.get("posture_alt_tried", 0) + 1
                got = int(followed(sub, *r[:2], lim).sum())
                if ui not in alt or got > alt[ui][0]:
                    alt[ui] = (got, p, r)
                    ai_ = len(da_) - 1
                da_[-1][1] = time.perf_counter() - tc_
            if da_:
                g_ = alt[ui][0] if ui in alt else have + min_gain
                _dec.record("posture.alt", [t[:2] for t in da_], ai_, kind="best",
                            prunable=[i != ai_ and t[2] <= g_ for i, t in enumerate(da_)])
            if ui in alt:
                free_u = max(free_u, alt[ui][0])
        n_free += free_u
    rep["posture_units_s"] = round(time.perf_counter() - t0 - rep["posture_prep_s"] - rep["posture_pass1_s"], 1)
    rep.update(posture_cut_samples=n_cut, posture_left_main=n_cut - n_pass1, posture_left_one=n_cut - n_one,
               posture_left_regions_est=n_cut - n_free, posture_left_one_mm=round(mm_all - mm_one, 1))
    # the decision: one configuration unless another one cuts min_gain samples more of a pass; then regions
    group = {}
    if cfg["mode"] == "one" and n_cut - n_one > n_cut - n_free:
        for ui, (got, p, r) in alt.items():
            a, b = U[ui]
            sub = moves[a:b]
            fm = followed(sub, *(seg[ui][:2] if ui in seg else (qs[a:b], oks[a:b])), lim)
            have = int(fm.sum())
            if got >= have + min_gain:
                mm_main = _cut_mm(sub, fm, 0, b - a)
                mm_alt = _cut_mm(sub, followed(sub, *r[:2], lim), 0, b - a)
                group[ui] = p
                seg[ui] = r
                offset.pop(ui, None)
                rep["posture_region_units"] += 1
                rep["posture_region_gain"] += got - have
                rep["posture_region_mm"] = round(rep["posture_region_mm"] + mm_alt - mm_main, 1)
    # apply the table offsets of the main configuration
    for ui, de in offset.items():
        a, b = U[ui]
        e_deg[a:b] += de
        for k in range(a, b):
            moves[k] = _with_e1(moves[k], e_deg[k])
    for ui, (a, b) in enumerate(U):
        if ui in seg:
            qs[a:b], oks[a:b], chosen[a:b] = [list(x) for x in seg[ui]]
    if not group:
        rep["posture_s"] = round(time.perf_counter() - t0, 1)
        rep["posture_ladder_calls"] = sol.ladder_calls
        rep["posture_bound_checks"] = sol.bound_checks
        return moves, e_deg, qs, oks, chosen, rep
    rep["posture_choice"] = "regions"
    # the regions in turn (the region of the first pass first), each in its passes' order; links made again
    # where the order changed
    from . import statue_ops as SO
    g_of = [group.get(ui, main) for ui in range(len(U))]
    first = g_of[0]
    seq_groups = [first] + [p for p in dict.fromkeys(g_of) if p != first]
    # inside a region the passes of another configuration are cut in the order of their joint 1 angle, and a region
    # whose passes lie on both sides of a joint 1 gap over region_j1_gap_deg (a planning preference) is split there,
    # so joint 1 never turns round between two passes of one region: the turn is a named repositioning move
    j1_gap = float(cfg.get("region_j1_gap_deg", 90.0))

    def _j1(ui):
        a_, b_ = U[ui]
        v = [float(qs[k][0]) for k in range(a_, b_) if iscut[k] and oks[k]]
        return math.degrees(float(np.mean(v))) if v else 0.0
    order_u, rid, rname = [], {}, []
    for p in seq_groups:
        us = [ui for ui in range(len(U)) if g_of[ui] == p]
        if p != first:
            us.sort(key=_j1)
        prev_j = None
        for ui in us:
            j = _j1(ui)
            if not rname or rname[-1][0] != p or (p != first and prev_j is not None and abs(j - prev_j) > j1_gap):
                rname.append((p, j))
            rid[ui] = len(rname) - 1
            prev_j = j
            order_u.append(ui)
    model = cutter = None
    g = SO._LAST_STEP.get("guard")
    if g:
        try:
            model, cutter = SO._resolve_model(g), SO._cutter_back(g["cutter"])
        except Exception:      # noqa: BLE001 - the part is not known here: links as straight moves, planned later
            model = cutter = None
    new_m, new_e, new_q, new_ok, new_c = [], [], [], [], []
    prev_ui = None
    for pos, ui in enumerate(order_u):
        a, b = U[ui]
        fc = _first_cut(moves, a, b)
        start = len(new_m)
        if (pos == 0 and ui == 0) or prev_ui == ui - 1 or fc is None:
            # the generated lead is still right (the same pass before it, or the step's first pass)
            new_m += list(moves[a:b])
            new_e += list(e_deg[a:b])
            new_q += list(qs[a:b])
            new_ok += list(oks[a:b])
            new_c += list(chosen[a:b])
        else:
            app_i = max(fc - 2, a)                  # the approach (the entry is fc - 1)
            lead = []
            if app_i < fc - 1:
                if new_m and model is not None:
                    lead, _ = relink(model, cutter, new_m[-1], moves[app_i], clearance, margin)
                else:
                    lead = [moves[app_i]]
            t0_ = fc - 1 if fc - 1 >= a else fc     # the entry on: kept with its joints
            new_m += lead + list(moves[t0_:b])
            new_e += [float(m[3]["e1"]) for m in lead] + list(e_deg[t0_:b])
            new_q += [np.asarray(qs[t0_], float)] * len(lead) + list(qs[t0_:b])
            new_ok += [False] * len(lead) + list(oks[t0_:b])     # the lead is solved again below
            new_c += [chosen[t0_]] * len(lead) + list(chosen[t0_:b])
        if pos > 0 and rid[ui] != rid[order_u[pos - 1]]:
            nr = len(rep["posture_repositioning_moves"])
            r0, r1 = rname[rid[order_u[pos - 1]]], rname[rid[ui]]
            rep["posture_repositioning_moves"].append({
                "name": "repositioning move {}: region {} ({}, joint 1 near {:.0f} deg) to region {} ({}, joint 1 near "
                        "{:.0f} deg)".format(nr + 1, rid[order_u[pos - 1]] + 1, _cname(cfg, r0[0]), r0[1], rid[ui] + 1,
                                             _cname(cfg, r1[0]), r1[1]),
                "at_move": int(start), "unit_before": int(order_u[pos - 1]), "unit_after": int(ui)})
        prev_ui = ui
    # the new leads in each group solved by the posture's ladder from the joints before them
    new_e = np.asarray(new_e, float)
    k = 0
    N = len(new_m)
    while k < N:
        if new_ok[k] or new_m[k][0] in CUT_KINDS:
            k += 1
            continue
        j = k
        while j < N and not new_ok[j] and new_m[j][0] not in CUT_KINDS:
            j += 1
        if k > 0 and j < N:
            p = int(_cls(cfg, robot, np.asarray(new_q[j], float)[None])[0])
            r = sol.solve(new_m[k:j], new_e[k:j], new_q[k - 1], None if p < 0 else _br(cfg, p), e_seed=new_e[k - 1])
            new_q[k:j], new_ok[k:j], new_c[k:j] = list(r[0]), list(r[1]), list(r[2])
        k = j
    rep["posture_regions"] = ["{} (joint 1 near {:.0f} deg)".format(_cname(cfg, p_), j_) for p_, j_ in rname]
    rep["posture_s"] = round(time.perf_counter() - t0, 1)
    rep["posture_ladder_calls"] = sol.ladder_calls
    rep["posture_bound_checks"] = sol.bound_checks
    return new_m, new_e, new_q, new_ok, new_c, rep
