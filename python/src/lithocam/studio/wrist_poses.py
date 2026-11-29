# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Joints for a set of discrete TCP poses inside the cell's cable allowance (2026-11-28).

The calibration steps (studio.calib_ops: pin poses, probe points, scan views) post joint moves to a few poses. Until
2026-11-28 each pose took the first IK solution a seeded solver returned, whatever it did to the wrist: four pin
poses on the UR10e turned axis 6 by 421.6 deg and |axis 4 + axis 6| to 399 deg, and the Post gate refused the
program (CABLE_ALLOWANCE). This module chooses the joints with the allowance in view:

  limits      the wrist window and rule the statue steps plan in (studio.posture.wrist_settings from
              studio.cell_limits.wrist_limit_from_cables, with the station's wrist_turn_limit when it has one): axis 4,
              axis 6 and their sum about the neutral angles, the cable rule at the axis 5 of every row. Nothing is
              loosened and no value is assumed: without cable data it is the simulation placeholder of
              studio.cell_limits, and the Post gate refuses the program as before.
  candidates  per pose: every closed-form IK branch (studio.analytic_ik; a seeded numeric solver and its wrist flip
              for an arm without a closed form), each with every whole turn of axis 4 and of axis 6 inside the
              robot's joint limits, for every spin about the tool axis the step allows. Axis 5 takes the turn
              nearest zero (its angle is the bend the cable rule reads), axes 1 to 3 the turn nearest the joints
              before the step.
  moves       the joint move between two poses is linear in the joints, as the controller makes it. A move is checked
              against the same limits at its ends, on the 2 deg grid of the posted samples and at every axis 5
              angle between its ends where the cable rule has a corner (studio.cell_limits CableRule.breaks_rad: the
              rows of a measured table). Between two such angles the rule is linear or concave in axis 5 and the
              turn is convex along the move, so the check is exact: a dip of the rule narrower than any grid is not
              missed, and the choice is never looser than the check of the posted samples. Only the corners a move
              passes are evaluated (a search in the sorted corners), all moves of a batch in one array call, so the
              cost grows with the corners passed, not with the size of the table. A rule that does not state its
              corners is sampled on a 0.1 deg grid. A move that leaves the limits is not used.
  choice      one candidate per pose so that the travel of the moves is least (cost, below), by dynamic programming
              over the candidates. Every move of a choice is checked before the choice is taken. When one fails,
              all moves between the candidates of its two poses (or from the joints before the step into its pose)
              are checked at once, the failing ones are taken out and the choice is made again. No pass is capped:
              each one chooses, refuses a pose or takes at least one move out, and a pose with candidates that ends
              without joints is "cable".
  collisions  with a collision check from the caller a candidate that collides at the pose is never used. The
              candidates are tried in the order of their travel until KEEP free ones are found.
  order       a step whose poses may be visited in any order (the pin poses) gets the order with the least travel
              (exact up to ORDER_EXACT poses, nearest neighbour above).
  refusal     a pose is never left out quietly. Its status says why it has no joints: "unreachable" (no IK solution
              inside the robot's joint limits), "cable" (solutions, none inside the allowance, or none that a joint
              move reaches inside it: `why` gives the solution nearest the allowance, its axis 4, axis 6 and axis 5
              angles and the limit it passes) or "collision" (every solution inside the limits collides at the pose).
              The caller reports each as an error that names the pose (CABLE_ALLOWANCE for "cable").
  the limit   a joint angle on the limit is inside; one beyond it is outside, by however little. The only tolerance
              is that of the checks themselves (1e-9 rad on a joint window, 1e-7 deg on the cable rule: floating
              point, the Post gate's own), not a margin on the limit. The UR10e home pose is typed as -1.5708 rad,
              which is -90.0002 deg: a 90 deg limit on axis 4 refuses it, and `why` says by how much.

The table is not turned here. The pin and the probed points must stay where they are in the robot base (the fits of
lithocam.calib assume it), and the calibration steps do not carry a table angle; a scan with the table turning under
a still sensor is another step.

The weights of the cost are planning preferences, not physical values."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

W_WRIST = 1.0        # preference: weight of the wrist travel of a move, |axis 4| + |axis 6| (rad)
W_ARM = 1.0          # preference: weight of the largest joint travel of a move (what sets its time)
W_NEUTRAL = 0.1      # preference: weight of the turn from the neutral angles at the pose reached (rad)
KEEP = 64            # candidates kept per pose (the nearest to the joints before the step and to neutral)
ORDER_EXACT = 8      # poses up to which the visiting order is searched exactly
MOVE_STEP = math.radians(2.0)     # grid of a joint move's check (the expansion samples it alike), with the corners
MOVE_STEP_BLIND = math.radians(0.1)   # grid for a cable rule that does not state its corners (no breaks_rad)
TAU = 2 * math.pi


def _deg(x: float) -> str:
    """An excess in degrees for a message: one decimal, four when it is under 0.05 deg (so it does not read 0.0)."""
    return "{:.1f}".format(x) if abs(x) >= 0.05 else "{:.4f}".format(x)


class WristChoice:
    """The limits a pose's joints must keep (the robot's joint limits and the wrist window, combined limit and cable
    rule of `cfg`, a studio.posture.wrist_settings dict or None) and the candidates inside them."""

    def __init__(self, robot, cfg=None, seeds: Sequence[Sequence[float]] = (), source: str = "",
                 turn_limit: bool = False):
        from . import posture
        self.turn_limit = turn_limit          # the station's wrist turn limit is part of the limits
        self.cfg = cfg if robot.dof == 6 else None
        self.rlo, self.rhi = np.asarray(robot.lower, float), np.asarray(robot.upper, float)
        self.lo, self.hi = posture.wrist_window(robot, self.cfg)
        self.ws = posture.wrist_sum(self.cfg)
        self.seeds = [np.asarray(s, float) for s in seeds]
        self.source = source
        self.n4 = math.radians(self.cfg.get("neutral4_deg", 0.0)) if self.cfg else 0.0
        self.n6 = math.radians(self.cfg.get("neutral6_deg", 0.0)) if self.cfg else 0.0
        # the axis 5 angles where the cable rule has a corner (its own statement); None = a rule that states none
        rule = self.cfg.get("cable_rule") if self.cfg else None
        br = getattr(rule, "breaks_rad", None)
        self.breaks = np.zeros(0) if rule is None else None if br is None else \
            np.unique(np.asarray(br(), float).reshape(-1))            # sorted: the corners a move passes are a range

    @classmethod
    def of_station(cls, station, robot, seeds: Sequence[Sequence[float]] = ()):
        """The choice for a station: its cable allowance (studio.cell_limits) and its wrist turn limit, as the statue
        steps combine them (studio.program._plan_cl)."""
        from . import cell_limits, posture
        from .program import WRIST_TURN_LIMITS
        if robot.dof != 6:
            return cls(robot, None, seeds)
        lp = getattr(station, "link_planning", None) or {}
        w0 = posture.wrist_settings(lp.get("wrist_turn_limit", WRIST_TURN_LIMITS.get(str(station.robot))))
        cab = cell_limits.cable_settings(getattr(station, "cable_allowance", None),
                                         has_table=bool(getattr(station, "turntable", None)))
        cfg = posture.wrist_settings(cell_limits.wrist_limit_from_cables(cab, w0))
        src = str(cab["wrist"]["source"])
        if cab.get("wrist_rule") is None:                 # no wrist rule: the source of the axis limits in use
            src = next((str(cab[k]["source"]) for k in ("axis46_sum", "axis4", "axis6") if cab[k]["deg"] is not None),
                       "")
        return cls(robot, cfg, seeds, source=src, turn_limit=w0 is not None)

    def label(self) -> str:
        """What the limits in force are, for a message: the cable allowance and its source, the simulation
        placeholder (no cable data: not an allowance), or the station's wrist turn limit."""
        also = " and the station's wrist turn limit" if self.turn_limit else ""
        if self.source == "simulation placeholder":
            return "the simulation placeholder of the cable allowance (no cable data entered: never posted)" + also
        return "the cable allowance ({})".format(self.source) + also if self.source else "the wrist turn limit"

    # ------------------------------------------------------------ limits
    def outside(self, Q) -> np.ndarray:
        """Per joint row: outside the joint limits or the wrist limits in force."""
        from . import posture
        return posture.outside_window(np.asarray(Q, float).reshape(-1, len(self.lo)), self.lo, self.hi, self.ws)

    def moves_inside(self, A, B, grid: bool = True) -> np.ndarray:
        """(a, b) bool: the joint move from row a of A to row b of B (linear in the joints) stays inside the limits.
        Checked at the ends and at every axis 5 angle of the cable rule's corners between the ends of the move (the
        module text: exact for a rule that states them), and with `grid` on a grid of MOVE_STEP too. A rule that
        states no corners is always checked on a grid of MOVE_STEP_BLIND. The corners a move passes are a range of
        the sorted corners; the samples of all moves from one row of A are evaluated in one call."""
        d = len(self.lo)
        A, B = np.asarray(A, float).reshape(-1, d), np.asarray(B, float).reshape(-1, d)
        if not len(A) or not len(B):
            return np.ones((len(A), len(B)), bool)
        bad = self.outside(A)[:, None] | self.outside(B)[None, :]            # the ends
        blind = self.breaks is None
        step = MOVE_STEP_BLIND if blind else MOVE_STEP
        br = self.breaks if not blind and d == 6 else np.zeros(0)
        nb = len(B)
        for i, qa in enumerate(A):
            D = B - qa
            if grid or blind:
                n = max(2, int(math.ceil(float(np.max(np.abs(D))) / step)) + 1)
                if n > 2:
                    P = qa + D[:, None, :] * np.linspace(0, 1, n)[None, 1:-1, None]
                    bad[i] |= self.outside(P.reshape(-1, d)).reshape(nb, n - 2).any(axis=1)
            if len(br):
                # the corners strictly between the ends of each move: indices k0 .. k1 - 1 of the sorted corners
                k0 = np.searchsorted(br, np.minimum(qa[4], B[:, 4]), side="right")
                k1 = np.searchsorted(br, np.maximum(qa[4], B[:, 4]), side="left")
                cnt = np.maximum(k1 - k0, 0)
                total = int(cnt.sum())
                if total:
                    mv = np.repeat(np.arange(nb), cnt)                       # the move of each sample
                    kk = k0[mv] + np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                    t = (br[kk] - qa[4]) / D[mv, 4]                          # axis 5 moves (a corner lies between)
                    out = self.outside(qa + D[mv] * t[:, None])
                    bad[i] |= np.bincount(mv[out], minlength=nb) > 0
        return ~bad

    def move_inside(self, qa, qb) -> bool:
        """The joint move from qa to qb stays inside the limits (moves_inside for one move)."""
        return bool(self.moves_inside(np.asarray(qa, float)[None], np.asarray(qb, float)[None])[0, 0])

    def turn(self, Q) -> np.ndarray:
        """max(|axis 4|, |axis 6|, |axis 4 + axis 6|) from neutral, rad, per joint row (0 for another arm)."""
        Q = np.asarray(Q, float)
        if Q.shape[-1] != 6:
            return np.zeros(Q.shape[:-1])
        d4, d6 = Q[..., 3] - self.n4, Q[..., 5] - self.n6
        return np.maximum(np.maximum(np.abs(d4), np.abs(d6)), np.abs(d4 + d6))

    def cost(self, A, B) -> np.ndarray:
        """(a, b) cost of the moves from the rows of A to the rows of B (the module text)."""
        A, B = np.asarray(A, float).reshape(-1, len(self.lo)), np.asarray(B, float).reshape(-1, len(self.lo))
        D = np.abs(B[None, :, :] - A[:, None, :])
        c = W_ARM * D.max(axis=2)
        if D.shape[2] == 6:
            c = c + W_WRIST * (D[..., 3] + D[..., 5])
            if self.cfg is not None:
                c = c + W_NEUTRAL * self.turn(B)[None, :]
        return c

    # ------------------------------------------------------------ candidates
    def _solutions(self, robot, T, ref) -> np.ndarray:
        """Every IK solution of the TCP pose T found: (m, dof), the joints as the solver returns them."""
        from . import analytic_ik
        ik = analytic_ik.for_robot(robot) if robot.dof == 6 else None
        if ik is not None:
            Q, ok = ik.solve(analytic_ik.tool0_targets(robot, np.asarray(T, float))[None], np.asarray(ref, float)[None])
            return Q[0][ok[0]]
        seeds = [np.asarray(ref, float)] + list(self.seeds)
        out: List[np.ndarray] = []
        k = 0
        while k < len(seeds) and k < 12:
            q, ok = robot.solve_pose(np.asarray(T, float), seeds[k], tol_pos=1e-5, tol_rot=1e-4, iterations=300)
            q = np.asarray(q, float)
            if ok and not any(np.max(np.abs(np.angle(np.exp(1j * (q - o))))) < 1e-6 for o in out):
                out.append(q)
                if robot.dof == 6:                    # the other wrist branch: a seed with the wrist flipped
                    f = q.copy()
                    f[3], f[4], f[5] = q[3] + math.pi, -q[4], q[5] + math.pi
                    seeds.append(f)
            k += 1
        return np.asarray(out, float).reshape(-1, robot.dof)

    def _winds(self, S, ref) -> np.ndarray:
        """The rows of S with every whole turn of axis 4 and of axis 6 (a 6-axis arm) inside the robot's joint
        limits; axis 5 at the turn nearest zero and the other joints at the turn nearest `ref` inside them. Rows
        outside the joint limits drop."""
        S = np.asarray(S, float).reshape(-1, len(self.rlo))
        if not len(S):
            return S
        lo, hi = self.rlo - 1e-9, self.rhi + 1e-9
        near = np.asarray(ref, float).copy()
        if S.shape[1] == 6:
            near[4] = 0.0
        W = S + TAU * np.round((near - S) / TAU)
        for _ in range(2):
            W = np.where(W > hi, W - TAU, W)
            W = np.where(W < lo, W + TAU, W)
        if S.shape[1] == 6:
            k = np.arange(-2, 3) * TAU
            g = np.stack(np.meshgrid(k, k, indexing="ij"), axis=-1).reshape(-1, 2)
            W = np.repeat(W, len(g), axis=0)
            W[:, [3, 5]] += np.tile(g, (len(S), 1))
        return W[np.all((W >= lo) & (W <= hi), axis=1)]

    def candidates(self, robot, T, ref) -> Tuple[np.ndarray, np.ndarray]:
        """(inside, reachable) joint rows of the TCP pose T: reachable = every solution and wrist turn inside the
        robot's joint limits; inside = those of them inside the wrist limits in force too."""
        R = self._winds(self._solutions(robot, T, ref), ref)
        return (R[~self.outside(R)] if len(R) else R), R

    # ------------------------------------------------------------ refusal text
    def why(self, R, what: str = "the solution nearest the allowance") -> Tuple[str, Optional[float], Optional[float]]:
        """(text, value, limit) for a pose whose reachable rows R are all outside the wrist limits: the row nearest
        the limits (named `what`), its angles from neutral and the limit it passes by the least (degrees)."""
        R = np.asarray(R, float).reshape(-1, 6)
        cfg = self.cfg or {}
        d4, d6, b5 = np.degrees(R[:, 3] - self.n4), np.degrees(R[:, 5] - self.n6), np.degrees(R[:, 4])
        rows: List[Tuple[str, np.ndarray, np.ndarray]] = []           # (limit name, value, limit) per row
        for name, key, v in (("axis 4", "axis4_deg", np.abs(d4)), ("axis 6", "axis6_deg", np.abs(d6)),
                             ("|axis 4 + axis 6|", "axis46_sum_deg", np.abs(d4 + d6))):
            if cfg.get(key) is not None:
                rows.append((name, v, np.full(len(R), float(cfg[key]))))
        rule = cfg.get("cable_rule")
        if rule is not None:
            rows.append(("the wrist rule at that axis 5", np.asarray(rule.turn_deg(R), float),
                         np.asarray(rule.allowance_deg(R[:, 4]), float)))
        ex = np.full(len(R), -np.inf)
        who = np.zeros(len(R), int)
        for n_, (_, v, lim) in enumerate(rows):
            e = np.where(np.isnan(lim), np.inf, v - lim)
            who = np.where(e > ex, n_, who)
            ex = np.maximum(ex, e)
        if cfg.get("axis5_deg") is not None:
            lo5, hi5 = cfg["axis5_deg"]
            e = np.maximum(lo5 - b5, b5 - hi5)
            who = np.where(e > ex, -1, who)
            ex = np.maximum(ex, e)
        j = int(np.lexsort((np.abs(b5), np.round(ex, 6)))[0])       # the least excess; of equals the least bend
        at = "axis 4 {:+.1f}, axis 6 {:+.1f}, their sum {:+.1f} deg from neutral at axis 5 {:+.1f} deg".format(
            d4[j], d6[j], d4[j] + d6[j], b5[j])
        if ex[j] == -np.inf:                              # no wrist limit in force: the joint limits alone
            return "{} ({}) is outside the joint limits".format(what, at), None, None
        if not np.isfinite(ex[j]):
            return ("every solution bends axis 5 ({:+.1f} to {:+.1f} deg) where the wrist rule allows no turn".format(
                float(b5.min()), float(b5.max())), None, None)
        if who[j] < 0:
            return ("{} ({}) is {} deg outside the axis 5 range {:g} to {:g} deg".format(
                what, at, _deg(ex[j]), *cfg["axis5_deg"]), float(b5[j]), None)
        name, v, lim = rows[int(who[j])]
        return ("{} ({}) passes {} ({:.1f} deg allowed) by {} deg".format(what, at, name, lim[j], _deg(ex[j])),
                float(v[j]), float(lim[j]))


NO_MOVE = "no joint move into it stays inside the allowance"


@dataclass
class PosePlan:
    """The joints chosen for a list of targets. status per target: "ok", "unreachable" (no IK solution inside the
    robot's joint limits), "cable" (solutions, none inside the wrist limits, or no joint move into one stays inside
    them: `why`, `value`, `limit`) or "collision" (every solution inside the limits collides at the pose). Only an
    "ok" target has joints."""
    joints: List[Optional[np.ndarray]]
    alt: List[Optional[int]]                 # which alternative (spin) of the target was taken
    status: List[str]
    why: List[str]
    value: List[Optional[float]]
    limit: List[Optional[float]]
    order: List[int] = field(default_factory=list)       # the targets with joints, in visiting order
    start_outside: bool = False              # the joints before the step are outside the limits themselves

    @property
    def reached(self) -> int:
        return len(self.order)

    def wrist_range_deg(self) -> Optional[dict]:
        """Lowest and highest axis 4 and axis 6 of the chosen joints, degrees (None without any)."""
        Q = [self.joints[k] for k in self.order]
        if not Q or len(Q[0]) != 6:
            return None
        Q = np.degrees(np.asarray(Q, float))
        return {"axis4": (float(Q[:, 3].min()), float(Q[:, 3].max())),
                "axis6": (float(Q[:, 5].min()), float(Q[:, 5].max()))}


def _viterbi(order: List[int], S, M):
    """The cheapest candidate per target along `order`: (total, picks) or (inf, index in `order` of the first target
    no candidate of which can be entered)."""
    v = S[order[0]]
    back = []
    for a, b in zip(order[:-1], order[1:]):
        if not np.isfinite(v).any():
            return math.inf, len(back)
        tot = v[:, None] + M(a, b)
        arg = np.argmin(tot, axis=0)
        back.append(arg)
        v = tot[arg, np.arange(tot.shape[1])]
    if not np.isfinite(v).any():
        return math.inf, len(back)
    j = int(np.argmin(v))
    total, picks = float(v[j]), [j]
    for arg in reversed(back):
        j = int(arg[j])
        picks.append(j)
    return total, picks[::-1]


def _greedy_order(idx: List[int], S, M) -> List[int]:
    """Nearest neighbour: from the cheapest first target, always the target the cheapest move leads to."""
    left = list(idx)
    cur = min(left, key=lambda t: float(np.min(S[t])))
    order, v = [cur], S[cur]
    left.remove(cur)
    while left:
        best = min(left, key=lambda t: float(np.min(v[:, None] + M(cur, t))))
        v = np.min(v[:, None] + M(cur, best), axis=0)
        order.append(best)
        left.remove(best)
        cur = best
    return order


def _exact_order(idx: List[int], S, M):
    """The order of the targets with the least total cost (dynamic programming over the sets of targets visited and
    the candidates of the last one): (total, order, picks), total inf when no order works."""
    n = len(idx)
    V = {(1 << a, a): (S[idx[a]], None, None) for a in range(n)}      # (set, last) -> (cost, last before, its pick)
    for mask in range(1, 1 << n):
        for a in range(n):
            ent = V.get((mask, a))
            if ent is None or not np.isfinite(ent[0]).any():
                continue
            for b in range(n):
                if mask >> b & 1:
                    continue
                tot = ent[0][:, None] + M(idx[a], idx[b])
                arg = np.argmin(tot, axis=0)
                c = tot[arg, np.arange(tot.shape[1])]
                key = (mask | 1 << b, b)
                old = V.get(key)
                if old is None:
                    V[key] = (c, np.full(len(c), a), arg)
                else:
                    better = c < old[0]
                    V[key] = (np.where(better, c, old[0]), np.where(better, a, old[1]), np.where(better, arg, old[2]))
    full = (1 << n) - 1
    ends = [(float(np.min(V[(full, a)][0])), a) for a in range(n) if (full, a) in V]
    if not ends or not math.isfinite(min(ends)[0]):
        return math.inf, [], []
    total, a = min(ends)
    j = int(np.argmin(V[(full, a)][0]))
    mask, order, picks = full, [], []
    while True:
        order.append(idx[a])
        picks.append(j)
        _, pa, pj = V[(mask, a)]
        if pa is None:
            break
        mask, a, j = mask & ~(1 << a), int(pa[j]), int(pj[j])
    return total, order[::-1], picks[::-1]


def plan(choice: WristChoice, robot, targets: Sequence[Sequence[np.ndarray]], q0, order_free: bool = False,
         collides: Optional[Callable[[np.ndarray], bool]] = None) -> PosePlan:
    """Joints for the targets (the module text). targets: per target the TCP poses that serve it alike (one per spin
    the step allows, 4x4 in the robot base). q0: the joints before the first move. order_free: the targets may be
    visited in any order. collides(q): the caller's collision check of a candidate (the module text)."""
    q0 = np.asarray(q0, float)
    n = len(targets)
    out = PosePlan([None] * n, [None] * n, ["unreachable"] * n, [""] * n, [None] * n, [None] * n)
    out.start_outside = bool(choice.outside(q0)[0])
    C: List[Optional[np.ndarray]] = [None] * n
    A: List[Optional[np.ndarray]] = [None] * n
    for t, alts in enumerate(targets):
        ins, alt, reach = [], [], []
        for a, T in enumerate(alts):
            c, r = choice.candidates(robot, T, q0)
            ins.append(c)
            alt.append(np.full(len(c), a))
            reach.append(r)
        c, alt, r = np.vstack(ins), np.concatenate(alt), np.vstack(reach)
        if not len(r):
            continue                                                 # unreachable
        if not len(c):
            out.status[t] = "cable"
            out.why[t], out.value[t], out.limit[t] = choice.why(r) if robot.dof == 6 else ("", None, None)
            continue
        near = np.argsort(choice.cost(q0, c)[0], kind="stable")
        if collides is None:
            keep = near[:KEEP]
        else:                                 # a candidate that collides at the pose is never used
            keep = []
            for j in near:
                if not collides(c[j]):
                    keep.append(j)
                    if len(keep) == KEEP:
                        break
            if not keep:
                out.status[t] = "collision"
                continue
        C[t], A[t] = c[keep], alt[keep]
    idx = [t for t in range(n) if C[t] is not None]
    for t in idx:
        out.status[t] = "cable"               # until it is chosen: a pose with candidates is never "unreachable"
        out.why[t] = NO_MOVE
    # The cost of every move the choice may use; inf = a move that leaves the limits. The moves are checked when a
    # choice wants them (below), a whole block at a time: `checked` holds the blocks done (a target = the moves from
    # the joints before the step into it, a pair = the moves between the candidates of two targets).
    S = {t: choice.cost(q0, C[t])[0] for t in idx}
    moves, checked = {}, set()

    def M(a, b):
        if (a, b) not in moves:
            moves[(a, b)] = choice.cost(C[a], C[b])
        return moves[(a, b)]

    # Every pass chooses, refuses one target, or takes at least one move out: it ends, and a target without joints
    # keeps the status "cable" it got above. Every move of a choice is checked (the grid of the posted samples and
    # the corners of the rule: exact) before the choice is taken. With the joints before the step outside the limits
    # no first move can be inside: it is not checked, and the caller refuses the step for its start.
    while idx:
        if order_free and len(idx) <= ORDER_EXACT:
            total, order, picks = _exact_order(idx, S, M)
            if not math.isfinite(total):
                order = _greedy_order(idx, S, M)
                total, picks = _viterbi(order, S, M)
        else:
            order = _greedy_order(idx, S, M) if order_free else list(idx)
            total, picks = _viterbi(order, S, M)
        if not math.isfinite(total):
            idx.remove(order[picks])          # no candidate of this target is entered by a move inside the limits
            continue
        prev, redo = (None if out.start_outside else q0), False
        for k, (t, j) in enumerate(zip(order, picks)):
            key = t if k == 0 else (order[k - 1], t)
            if prev is not None and key not in checked and not choice.move_inside(prev, C[t][j]):
                # this move leaves the limits: check its whole block and take every such move out
                if k == 0:
                    S[t] = np.where(choice.moves_inside(q0[None], C[t])[0], S[t], math.inf)
                    S[t][j] = math.inf
                else:
                    moves[key] = np.where(choice.moves_inside(C[key[0]], C[t]), M(*key), math.inf)
                    moves[key][picks[k - 1], j] = math.inf
                checked.add(key)
                redo = True
                break
            prev = C[t][j]
        if redo:
            continue
        for t, j in zip(order, picks):
            out.joints[t], out.alt[t], out.status[t], out.why[t] = C[t][j].copy(), int(A[t][j]), "ok", ""
        out.order = list(order)
        break
    return out
