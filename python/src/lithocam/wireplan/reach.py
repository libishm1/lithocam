# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The free settings of a wire for reach: roll about the wire and slide along it.

    bow = Bow(span=(x_a, x_b), depth=..., end_margins=(m0, m1), wire_radius=...)          # tool0 frame, metres
    rr = ReachRules(rolls_deg=[...], slide_step=..., max_roll_step_deg=..., max_slide_step=..., max_joint_step=...)
    res = group_reach(rulings, normals, ik, in_collision, work, units, bow, rr, stock_box=...)
    res.counts()  ->  rulings, reachable with slide, reachable without slide, covered by the continuous choice

A wire cut fixes only the line of the wire. The bow may turn about the wire (roll; lithocam.studio.program already
tries roll candidates) and SLIDE along it: any section of the usable wire between the pulleys may do the cutting. The
slide s is the position of the ruling's midpoint along the wire, in tool x. The stone the wire passes through at that
ruling (the cut width: the ruling, extended by the stock box when one is given) must lie on the usable wire inside the
end margins: with the usable wire from x_a to x_b in tool x and the cut from c0 to c1 about the midpoint,
    x_a + m0 <= s + c0   and   s + c1 <= x_b - m1,   so   s in [x_a + m0 - c0, x_b - m1 - c1].
The slide is sampled every `slide_step` on a grid through 0 (so s = 0, the present practice of a wire centred on the
ruling, is always one of the samples when it fits). For each (roll, slide) the tool0 pose comes from
lithocam.wirepath.wire_target (the wire on the kerf-offset ruling) moved by -s along the wire; the caller's `ik`
gives joint solutions and `in_collision` drops colliding ones (both from the robot Cell: Cell.ik, Cell.in_collision).

Choice along a group: one state (roll, slide, joint vector) per ruling, by dynamic programming over the rulings: the
sum of the joint steps (largest absolute joint change) is minimal, and between neighbouring rulings the roll changes by
at most max_roll_step_deg, the slide by at most max_slide_step and every joint by at most max_joint_step. Where no
state or no allowed step exists the choice breaks and starts again; the result lists the breaks.

Units: rulings in the part frame in model units; `units` turns them into metres; `work` (4x4, metres) places the part
frame in the robot base frame (with the table angle in it). Exact: the slide interval for a box stock. Sampled: rolls
and slides (the caller's grid). Not checked here: the bow against the stone (lithocam.wireplan.sweep).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..wirepath import wire_target
from ._common import clip_line_box


@dataclass
class Bow:
    """span: usable wire (x_a, x_b) along tool x between the pulleys; depth: the wire along tool z; end_margins:
    wire kept free at each end; wire_radius: kerf offset. Metres, tool0 frame. All set by the caller."""
    span: Tuple[float, float]
    depth: float
    end_margins: Tuple[float, float]
    wire_radius: float

    def __post_init__(self):
        if not self.span[1] > self.span[0] or self.wire_radius <= 0 or min(self.end_margins) < 0:
            raise ValueError("Bow: span (x_a < x_b), wire_radius > 0 and end_margins >= 0 must be stated")


@dataclass
class ReachRules:
    rolls_deg: Sequence[float]
    slide_step: float
    max_roll_step_deg: float
    max_slide_step: float
    max_joint_step: float
    lazy_collision: bool = False      # True: IK-feasible set; collisions checked on the chosen states only

    def __post_init__(self):
        if not len(self.rolls_deg) or not self.slide_step > 0 or not self.max_joint_step > 0:
            raise ValueError("ReachRules: rolls_deg, slide_step > 0 and max_joint_step > 0 must be stated")


@dataclass
class RulingReach:
    slide_interval: Optional[Tuple[float, float]]   # metres; None: the cut does not fit on the usable wire
    cut: Tuple[float, float]                        # (c0, c1) about the ruling midpoint, metres
    states: int                                     # feasible (roll, slide, IK branch) samples
    feasible: List[Tuple[float, float]]             # (roll deg, slide m) pairs with at least one free solution
    with_slide: bool
    without_slide: bool
    choice: Optional[Dict[str, object]] = None      # roll_deg, slide, q, pose (4x4 base frame)
    reason: str = ""


@dataclass
class GroupReach:
    rulings: List[RulingReach]
    breaks: List[int]                               # ruling indices where the continuous choice starts again
    missing: List[int]                              # rulings with no state
    travel: np.ndarray = field(default_factory=lambda: np.zeros(0))   # sum |dq| per joint along the choice
    without: Optional["GroupReach"] = None          # the same choice with the slide held at 0

    def counts(self) -> Dict[str, int]:
        n = len(self.rulings)
        return {"rulings": n, "with_slide": sum(r.with_slide for r in self.rulings),
                "without_slide": sum(r.without_slide for r in self.rulings),
                "chosen": sum(r.choice is not None for r in self.rulings), "breaks": len(self.breaks)}

    def to_dict(self) -> Dict[str, object]:
        from ._common import jsonable
        out = {"counts": self.counts(), "breaks": self.breaks, "missing": self.missing,
               "travel": self.travel.tolist() if len(self.travel) else [],
               "rulings": [{"slide_interval": r.slide_interval, "cut": r.cut, "states": r.states,
                            "with_slide": r.with_slide, "without_slide": r.without_slide, "reason": r.reason,
                            "choice": None if r.choice is None else {
                                "roll_deg": r.choice["roll_deg"], "slide": r.choice["slide"],
                                "q": np.asarray(r.choice["q"]).tolist()}} for r in self.rulings]}
        if self.without is not None:
            out["without_counts"] = self.without.counts()
        return jsonable(out)


def cut_extent(p0, p1, stock_box=None) -> Tuple[float, float]:
    """(c0, c1): the wire's contact with stone along the ruling direction about the ruling midpoint (model units): the
    ruling, extended to the stock box when one is given ((lo, hi) in the part frame)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    d = (p1 - p0) / L
    m = (p0 + p1) / 2
    c0, c1 = -L / 2, L / 2
    if stock_box is not None:
        t = clip_line_box(m, d, stock_box[0], stock_box[1])
        if t is not None:
            c0, c1 = min(c0, t[0]), max(c1, t[1])
    return c0, c1


def slide_interval(bow: Bow, c0: float, c1: float) -> Optional[Tuple[float, float]]:
    lo = bow.span[0] + bow.end_margins[0] - c0
    hi = bow.span[1] - bow.end_margins[1] - c1
    return (lo, hi) if hi >= lo else None


def slide_samples(iv: Tuple[float, float], step: float) -> np.ndarray:
    """Slides on the grid k * step that lie in the interval (0 included when it fits)."""
    k0, k1 = math.ceil(iv[0] / step - 1e-9), math.floor(iv[1] / step + 1e-9)
    return np.arange(k0, k1 + 1) * step if k1 >= k0 else np.zeros(0)


def pose(p0, p1, n, roll_deg: float, slide: float, bow: Bow) -> np.ndarray:
    """tool0 pose (base frame, metres) of a ruling (metres, base frame) at a roll and a slide."""
    T = wire_target(p0, p1, n, bow.wire_radius, math.radians(roll_deg), bow.depth)
    T[:3, 3] -= T[:3, 0] * slide
    return T


def _states(p0, p1, n, rr: ReachRules, bow: Bow, slides, ik, in_collision, seed, pose_filter=None):
    rolls, sls, Q, Ts = [], [], [], []
    filtered = 0
    for a in rr.rolls_deg:
        for s in slides:
            T = pose(p0, p1, n, a, float(s), bow)
            if pose_filter is not None and not pose_filter(T):
                filtered += 1
                continue
            sols = ik(T, seed) or []
            for q in sols:
                q = np.asarray(q, float)
                if in_collision is not None and not rr.lazy_collision and in_collision(q):
                    continue
                rolls.append(float(a))
                sls.append(float(s))
                Q.append(q)
                Ts.append(T)
    return np.array(rolls), np.array(sls), (np.array(Q) if Q else np.zeros((0, 0))), Ts, filtered


def _dp(S, rr: ReachRules):
    """Per ruling the chosen state index (or None) and the break list."""
    n = len(S)
    choice: List[Optional[int]] = [None] * n
    breaks: List[int] = []
    seg: List[Tuple[int, np.ndarray, List[np.ndarray]]] = []      # (start, best cost, back pointers)

    def flush():
        if not seg:
            return
        start, best, back = seg[0]
        j = int(np.argmin(best))
        for i in range(start + len(back), start - 1, -1):
            choice[i] = j
            if i > start:
                j = int(back[i - start - 1][j])
        seg.clear()

    def tie(sls):                       # equal joint steps: the slide nearer 0 wins (the bow stays centred)
        return 1e-6 * np.abs(sls) / rr.slide_step

    had = False
    for i in range(n):
        rolls, sls, Q, _ = S[i]
        if len(rolls) == 0:
            flush()
            continue
        if not seg:
            if had:
                breaks.append(i)
            seg.append((i, tie(sls), []))
            had = True
            continue
        start, best, back = seg[0]
        pr, ps, pQ, _ = S[i - 1]
        new = np.full(len(rolls), np.inf)
        arg = np.full(len(rolls), -1, np.int64)
        chunk = max(1, int(2_000_000 // max(len(rolls), 1)))
        for a in range(0, len(pr), chunk):
            b = min(len(pr), a + chunk)
            C = np.max(np.abs(pQ[a:b, None, :] - Q[None, :, :]), axis=2)
            ok = (C <= rr.max_joint_step) & (np.abs(pr[a:b, None] - rolls[None]) <= rr.max_roll_step_deg + 1e-9) & \
                 (np.abs(ps[a:b, None] - sls[None]) <= rr.max_slide_step + 1e-12)
            cost = np.where(ok, best[a:b, None] + C + tie(sls)[None, :], np.inf)
            k = np.argmin(cost, axis=0)
            v = cost[k, np.arange(len(rolls))]
            upd = v < new
            new[upd], arg[upd] = v[upd], (k + a)[upd]
        if not np.isfinite(new).any():
            flush()
            breaks.append(i)
            seg.append((i, tie(sls), []))
            continue
        back.append(arg)
        seg[0] = (start, new, back)
    flush()
    return choice, breaks


def group_reach(rulings, normals, ik: Callable, in_collision: Optional[Callable], work, units: float, bow: Bow,
                rr: ReachRules, stock_box=None, seed=None, compare_without: bool = True,
                extents: Optional[Sequence[Tuple[float, float]]] = None,
                pose_filter: Optional[Callable[[np.ndarray], bool]] = None) -> GroupReach:
    """Feasible (roll, slide) per ruling and a continuous choice along the group. rulings (n, 2, 3) and normals (n, 3)
    in the part frame (model units), in sweep order; stock_box (lo, hi) in the same frame or None; extents: the cut
    (c0, c1) per ruling in model units when the caller knows it better (a lead passes through the stone of the ruling
    it leads to), else from cut_extent; pose_filter(T) -> bool: a quick test of a tool0 pose (base frame) before its
    IK, such as the bow frame against the stone (lithocam.wireplan.pipeline uses one); a pose it rejects is no state."""
    R = np.asarray(rulings, float).reshape(-1, 2, 3)
    N = np.asarray(normals, float).reshape(-1, 3)
    W = np.asarray(work, float)
    out: List[RulingReach] = []
    S = []
    prev = seed
    for k, (r, nn) in enumerate(zip(R, N)):
        c0, c1 = extents[k] if extents is not None else cut_extent(r[0], r[1], stock_box)
        c0, c1 = c0 * units, c1 * units
        iv = slide_interval(bow, c0, c1)
        p0 = W[:3, :3] @ (r[0] * units) + W[:3, 3]
        p1 = W[:3, :3] @ (r[1] * units) + W[:3, 3]
        n = W[:3, :3] @ nn
        if iv is None:
            out.append(RulingReach(None, (c0, c1), 0, [], False, False,
                                   reason="the cut ({:.4g} m of stone along the wire) does not fit on the usable wire "
                                          "inside the end margins".format(c1 - c0)))
            S.append((np.zeros(0), np.zeros(0), np.zeros((0, 0)), []))
            continue
        sl = slide_samples(iv, rr.slide_step)
        *st, filtered = _states(p0, p1, n, rr, bow, sl, ik, in_collision, prev, pose_filter)
        st = tuple(st)
        if len(st[2]):
            prev = st[2][0]
        pairs = sorted({(a, s) for a, s in zip(st[0].tolist(), st[1].tolist())})
        out.append(RulingReach(iv, (c0, c1), len(st[0]), pairs, bool(len(st[0])),
                               bool(len(st[0]) and np.any(np.abs(st[1]) < 1e-12)),
                               reason="" if len(st[0]) else (
                                   "the frame meets the stone or the fixture at every sampled roll and slide"
                                   if filtered == len(rr.rolls_deg) * len(sl) else
                                   "no free IK solution at any sampled roll and slide")))
        S.append(st)
    choice, breaks = _dp(S, rr)
    if rr.lazy_collision and in_collision is not None:
        for _ in range(sum(len(s[0]) for s in S) + 1):   # drop colliding chosen states and choose again
            bad = False
            for i, c in enumerate(choice):
                if c is not None and in_collision(S[i][2][c]):
                    keep = np.ones(len(S[i][0]), bool)
                    keep[c] = False
                    S[i] = (S[i][0][keep], S[i][1][keep], S[i][2][keep], [t for t, k in zip(S[i][3], keep) if k])
                    bad = True
            if not bad:
                break
            choice, breaks = _dp(S, rr)
    travel = np.zeros(0)
    last = None
    for i, c in enumerate(choice):
        if c is None:
            out[i].choice = None
            continue
        rolls, sls, Q, Ts = S[i]
        out[i].choice = {"roll_deg": float(rolls[c]), "slide": float(sls[c]), "q": Q[c], "pose": Ts[c]}
        if last is not None and i not in breaks:
            d = np.abs(Q[c] - last)
            travel = d if not len(travel) else travel + d
        last = Q[c]
    res = GroupReach(out, breaks, [i for i, s in enumerate(S) if len(s[0]) == 0], travel)
    if compare_without:
        S0 = []
        for s in S:
            z = np.abs(s[1]) < 1e-12
            S0.append((s[0][z], s[1][z], s[2][z] if len(z) else s[2], [t for t, k in zip(s[3], z) if k]))
        ch0, br0 = _dp(S0, rr)
        r0 = [RulingReach(o.slide_interval, o.cut, int(len(s0[0])), [], bool(len(s0[0])), bool(len(s0[0])),
                          None if c is None else {"roll_deg": float(s0[0][c]), "slide": 0.0, "q": s0[2][c],
                                                  "pose": s0[3][c]}) for o, s0, c in zip(out, S0, ch0)]
        res.without = GroupReach(r0, br0, [i for i, s in enumerate(S0) if len(s[0]) == 0])
    return res


def poses_in_part(res: GroupReach, work) -> List[Optional[np.ndarray]]:
    """The chosen tool0 poses moved into the part frame (metres): inv(work) @ pose."""
    Wi = np.linalg.inv(np.asarray(work, float))
    return [None if r.choice is None else Wi @ r.choice["pose"] for r in res.rulings]
