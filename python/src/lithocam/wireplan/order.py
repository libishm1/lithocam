# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cut order between wire groups, checked with the freed-piece model of lithocam.offcut (read-only use).

    rules = OrderRules(cell=..., wire_radius=..., remove_freed=True, require_stable=True, max_trials=...,
                       parallel_tol_deg=...)
    res = plan_order(groups, stock_box, support, rules)      # or check_order(groups, [ids], ...)
    res.order, res.kinds, res.release, res.steps, res.refusal

Template (the method source in docs/WIRE_PIPELINE.md, adapted to stone): profile cuts first, then feature
surfaces, then the cut that releases the part; top down where the choice is free (the higher mean height of a
group's rulings first). Kinds:
  release  a group whose cut, made alone on the whole stock, frees the part (the piece holding most part points);
  profile  every ruling of the group parallel within parallel_tol_deg (a profile swept by a wire of one direction);
  feature  the rest (twisted, conical, doubly ruled surfaces).
The caller may set the kinds.

Check. The cuts are applied one by one to a voxel model of the stock (lithocam.offcut.CutSequence: each group is one
ordered face; the wire runs through the whole stock along every ruling and comes in from outside along the sweep). A
sequence is refused at the first cut where:
  loose_piece_cut   the cut passes through a piece an earlier cut freed and that is still in place (it is no longer
                    held: every piece stays held by the stock until its own releasing cut);
  part_released_early  the cut frees the part while other cuts remain;
  piece_unsupported a freed piece falls, tips or slides (lithocam.offcut stability; sliding only with a friction
                    coefficient), when `require_stable` is set.
Freed waste leaves the model after its cut when `remove_freed` is set (the remove stop of lithocam.offcut.WireGuard);
the part never leaves. The search is depth first over the template order and stops after `max_trials` simulated cuts;
then, or when every order breaks a rule, the result carries a typed refusal (`no_safe_order`) with the rule each tried
order broke first.

Sampled: the stock is a voxel grid of the caller's cell size; the part points are the group rulings' midpoints moved
into the part by the kerf width plus two cells (or the caller's points). Not modelled: forces of the wire on a piece,
adhesion and ligaments, the remaining body tipping (it is held by definition).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .. import offcut
from ._common import Refusal, axial_angle_deg
from .groups import Group

KIND_RANK = {"profile": 0, "feature": 1, "release": 2}


@dataclass
class OrderRules:
    """cell: voxel size of the stock model; wire_radius: kerf half width (model units); remove_freed: freed waste
    leaves after each cut; require_stable: a freed piece must stand; max_trials: simulated cuts the search may spend;
    parallel_tol_deg: rulings parallel within this are a profile. All set by the caller."""
    cell: float
    wire_radius: float
    remove_freed: bool
    require_stable: bool
    max_trials: int
    parallel_tol_deg: float

    def __post_init__(self):
        if not self.cell > 0 or not self.wire_radius > 0 or self.max_trials < 1 or not self.parallel_tol_deg > 0:
            raise ValueError("OrderRules: cell > 0, wire_radius > 0, max_trials >= 1, parallel_tol_deg > 0")


@dataclass
class StepRecord:
    group: int
    freed: List[Dict[str, object]]
    note: str = ""


@dataclass
class OrderResult:
    order: List[int]
    kinds: Dict[int, str]
    release: Optional[int]                    # the group that releases the part (None: the part stays held)
    releasing: Dict[int, int]                 # freed piece id -> the group whose cut freed it
    steps: List[StepRecord]
    refusal: Optional[Refusal]
    trials: int
    tried: List[Dict[str, object]] = field(default_factory=list)
    stock_before: Dict[int, object] = field(default_factory=dict, repr=False)   # group -> SdfStock before its cut
    kerf_r: Optional[float] = None            # the kerf radius the freed-piece model cut with (lithocam.offcut)

    def to_dict(self) -> Dict[str, object]:
        from ._common import jsonable
        return jsonable({"order": self.order, "kinds": self.kinds, "release": self.release,
                         "releasing": self.releasing, "steps": [vars(s) for s in self.steps],
                         "refusal": self.refusal.to_dict() if self.refusal else None, "trials": self.trials,
                         "tried": self.tried})


def part_points_of(groups: Sequence[Group], depth: float) -> np.ndarray:
    """Points inside the part: each ruling's midpoint moved `depth` against its outward normal."""
    P = [((r.p0 + r.p1) / 2) - r.normal * depth for g in groups for r in g.rulings]
    return np.asarray(P, float).reshape(-1, 3)


def _template_key(g: Group, kinds: Dict[int, str]):
    z = float(g.R.mean(axis=1)[:, 2].mean()) if len(g.rulings) else 0.0
    return (KIND_RANK.get(kinds.get(g.id, "feature"), 1), -round(z, 9), g.id)


class _Sim:
    def __init__(self, groups, stock, support, rules, part_points, gravity, density, friction):
        self.by = {g.id: g for g in groups}
        self.rules = rules
        self.seq0 = offcut.CutSequence(stock, support, gravity=gravity, density=density, friction=friction,
                                       wire_radius=rules.wire_radius, cell=rules.cell)
        occ = self.seq0.occ
        self.pidx = np.round((np.asarray(part_points, float).reshape(-1, 3) - occ.origin) / occ.cell).astype(np.int64)
        shp = np.array(occ.shape)
        self.pidx = self.pidx[np.all((self.pidx >= 0) & (self.pidx < shp), axis=1)]
        self.trials = 0

    def _count(self, seq, mask_owner) -> int:
        if not len(self.pidx):
            return 0
        o = seq.owner[self.pidx[:, 0], self.pidx[:, 1], self.pidx[:, 2]]
        return int(np.sum(o == mask_owner))

    def step(self, seq, gid: int, last: bool, part_id: Optional[int]):
        """(new seq, record, violation or None, part piece id)."""
        self.trials += 1
        c = seq.copy()
        before = {pid: int(np.sum(c.owner == pid)) for pid in c.present}
        rep = c.cut(offcut.rulings_of(self.by[gid].as_face_dict()), ordered=True, analyse_fall=False)
        freed, viol = [], None
        touched = [pid for pid, n in before.items() if int(np.sum(c.owner == pid)) < n]
        if touched:
            viol = ("loose_piece_cut", "cut G{} passes through piece{} {} freed by an earlier cut".format(
                gid, "s" if len(touched) > 1 else "", ", ".join(str(t) for t in touched)), {"pieces": touched})
        counts = {p.id: self._count(c, p.id) for p in rep.pieces}
        body = self._count(c, 0)
        new_part = None
        if part_id is None and counts:
            best = max(counts, key=lambda k: counts[k])
            if counts[best] > body and counts[best] > 0:
                new_part = best
        for p in rep.pieces:
            st = p.state()
            is_part = p.id == new_part
            freed.append({"id": p.id, "part": is_part, "state": st, "volume": p.volume_mm3,
                          "com": p.com.tolist(), "support": list(p.support), "margin": p.margin_mm})
            if viol is None and self.rules.require_stable and st != "stable":
                viol = ("piece_unsupported", "cut G{} frees {} that {}".format(
                    gid, "the part" if is_part else "piece {}".format(p.id), st),
                        {"piece": p.id, "state": st, "com": p.com.tolist(), "margin": p.margin_mm})
        if viol is None and new_part is not None and not last:
            viol = ("part_released_early", "cut G{} frees the part while other cuts remain".format(gid),
                    {"piece": new_part})
        if self.rules.remove_freed:
            waste = [p.id for p in rep.pieces if p.id != new_part]
            if waste:
                c.remove(waste)
        return c, StepRecord(gid, freed), viol, new_part


def classify(groups: Sequence[Group], sim: _Sim, rules: OrderRules) -> Dict[int, str]:
    kinds = {}
    for g in groups:
        _, rec, _, part = sim.step(sim.seq0, g.id, True, None)
        if part is not None:
            kinds[g.id] = "release"
            continue
        R = g.R
        d = R[:, 1] - R[:, 0]
        par = all(axial_angle_deg(d[0], x) <= rules.parallel_tol_deg for x in d[1:])
        kinds[g.id] = "profile" if par else "feature"
    return kinds


def _run(sim: _Sim, order: Sequence[int], keep_stock: bool):
    seq, part = sim.seq0, None
    steps, releasing, stock = [], {}, {}
    for k, gid in enumerate(order):
        if keep_stock:
            stock[gid] = seq.occ.stock
        seq, rec, viol, newp = sim.step(seq, gid, k == len(order) - 1, part)
        steps.append(rec)
        for f in rec.freed:
            releasing[f["id"]] = gid
        if newp is not None:
            part = newp
        if viol is not None:
            return steps, releasing, part, viol, k, stock
    return steps, releasing, part, None, len(order), stock


def _new_sim(groups, stock, support, rules, part_points, gravity, density, friction):
    if part_points is None:
        part_points = part_points_of(groups, rules.wire_radius * 2 + 2 * rules.cell)
    return _Sim(groups, stock, support, rules, part_points, gravity, density, friction)


def check_order(groups: Sequence[Group], order: Sequence[int], stock, support, rules: OrderRules,
                part_points=None, gravity=(0.0, 0.0, -1.0), density=None, friction=None,
                kinds: Optional[Dict[int, str]] = None, keep_stock: bool = False) -> OrderResult:
    """Run one given order through the freed-piece model; the refusal names the first broken rule."""
    sim = _new_sim(groups, stock, support, rules, part_points, gravity, density, friction)
    kinds = dict(kinds) if kinds else classify(groups, sim, rules)
    steps, releasing, part, viol, k, st = _run(sim, list(order), keep_stock)
    ref = None
    if viol is not None:
        ref = Refusal(viol[0], viol[1], dict(viol[2], position=k, order=list(order)))
    release = releasing.get(part) if part is not None else None
    return OrderResult(list(order), kinds, release, releasing, steps, ref, sim.trials, stock_before=st,
                       kerf_r=sim.seq0.kerf_r)


def plan_order(groups: Sequence[Group], stock, support, rules: OrderRules, part_points=None,
               gravity=(0.0, 0.0, -1.0), density=None, friction=None, kinds: Optional[Dict[int, str]] = None,
               keep_stock: bool = False) -> OrderResult:
    """The first order in template sequence that breaks no rule (depth first search). See the module text.
    stock: a stock box dict (mm) or anything lithocam.offcut.Occupancy.of takes; support: lithocam.offcut.Support,
    a table top z or None."""
    sim = _new_sim(groups, stock, support, rules, part_points, gravity, density, friction)
    kinds = dict(kinds) if kinds else classify(groups, sim, rules)
    base = sim.trials
    pref = [g.id for g in sorted(groups, key=lambda g: _template_key(g, kinds))]
    tried: List[Dict[str, object]] = []
    best: List[Optional[List[int]]] = [None]

    def dfs(seq, done: List[int], part):
        if len(done) == len(pref):
            best[0] = list(done)
            return True
        rest = [g for g in pref if g not in done]
        for gid in rest:
            if sim.trials - base >= rules.max_trials:
                return False
            nseq, rec, viol, newp = sim.step(seq, gid, len(rest) == 1, part)
            if viol is not None:
                tried.append({"order": done + [gid], "code": viol[0], "reason": viol[1]})
                continue
            if dfs(nseq, done + [gid], part if newp is None else newp):
                return True
        return False

    dfs(sim.seq0, [], None)
    used = sim.trials
    if best[0] is None:
        why = "no order of the {} groups keeps every freed piece supported{}".format(
            len(pref), "" if sim.trials - base < rules.max_trials else
            " within {} simulated cuts (max_trials)".format(rules.max_trials))
        firsts = {}
        for t in tried:
            firsts.setdefault(t["code"], t["reason"])
        ref = Refusal("no_safe_order", why, {"first_reasons": firsts, "template": pref})
        return OrderResult(pref, kinds, None, {}, [], ref, used, tried, kerf_r=sim.seq0.kerf_r)
    # replay the accepted order for its records (and the stock before each cut)
    sim2 = _new_sim(groups, stock, support, rules, part_points, gravity, density, friction)
    steps, releasing, part, viol, _, st = _run(sim2, best[0], keep_stock)
    release = releasing.get(part) if part is not None else None
    return OrderResult(best[0], kinds, release, releasing, steps, None, used + sim2.trials, tried, st,
                       kerf_r=sim2.seq0.kerf_r)
