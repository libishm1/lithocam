# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Turntable angle per wire group, from the robot's comfort poses, and the rule that the table stands still while the
wire is in the cut.

    pose = ComfortPose("wire horizontal, from above", wire_dir=(...), normal_dir=(...))     # cell data, the caller's
    ch = choose_table_angle(group, comfort_poses, TableAxis(point, direction), work, units, candidates_deg,
                            window_deg, reach_fn, wrist=(3, 4, 5))
    ref = check_table_constant(samples, tol_deg)        # None, or Refusal("table_move_in_cut", ...)

Method (rotary angle selection of the method source, docs/WIRE_PIPELINE.md, adapted): the group's mean ruling
direction and mean outward normal, turned by a table angle about the table axis and placed in the robot base frame by
`work`, are compared with the target directions of each comfort pose (the wire direction, taken without sign, and the
direction the cut face should face). For each comfort pose the best aligned candidate angle is a seed; the candidates
within `window_deg` of a seed are evaluated with the caller's reach function (normally
lithocam.wireplan.reach.group_reach at that table angle). The angle with the most rulings covered by the continuous
choice wins; then the most rulings reachable at all; ties go to the least wrist travel (the sum of |dq| over the
`wrist` joints along the choice), then to the better alignment. lithocam provides no comfort pose: they are data of
the caller's cell.

Rule (method source: table moves apart from cutting moves; a turn during the cut bent the wire): the table angle is
constant while the wire is in a cut, from the start of its lead-in to the end of its lead-out. `check_table_constant`
refuses a sequence where it changes inside one cut.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._common import Refusal, axial_angle_deg, rot_axis, unit
from .groups import Group


@dataclass
class ComfortPose:
    """A target for the cut: wire_dir (unit, robot base frame; the sign does not count) and normal_dir (unit, robot
    base frame: where the cut face should face). Cell data set by the caller."""
    name: str
    wire_dir: Sequence[float]
    normal_dir: Sequence[float]


@dataclass
class TableAxis:
    """The table axis in the part frame: a point (model units) and a unit direction."""
    point: Sequence[float]
    direction: Sequence[float]


def table_work(work, axis: TableAxis, units: float, angle_deg: float) -> np.ndarray:
    """work (part -> robot base, metres) with the part turned by angle_deg about the table axis."""
    R = rot_axis(axis.direction, math.radians(angle_deg))
    p = np.asarray(axis.point, float) * units
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p - R @ p
    return np.asarray(work, float) @ T


def misalignment_deg(group: Group, pose: ComfortPose, work, axis: TableAxis, units: float, angle_deg: float) -> float:
    """Axial angle between the turned mean ruling direction and pose.wire_dir plus the angle between the turned mean
    normal and pose.normal_dir (degrees). A closed loop around the part has no mean normal (the normals cancel); its
    normal term is then 0 and the wire direction alone decides. The same for a mean direction that cancels."""
    W = table_work(work, axis, units, angle_deg)
    md, mn = group.mean_direction(), group.mean_normal()
    a = axial_angle_deg(W[:3, :3] @ md, pose.wire_dir) if np.linalg.norm(md) > 1e-6 else 0.0
    b = 0.0
    if np.linalg.norm(mn) > 1e-6:
        n = W[:3, :3] @ mn
        b = math.degrees(math.acos(float(np.clip(unit(n) @ unit(pose.normal_dir), -1.0, 1.0))))
    return a + b


@dataclass
class TableChoice:
    angle_deg: Optional[float]
    pose: Optional[str]
    misalignment_deg: Optional[float]
    reach: object = None                              # the reach result at the chosen angle
    evaluated: List[Dict[str, object]] = field(default_factory=list)
    refusal: Optional[Refusal] = None

    def to_dict(self) -> Dict[str, object]:
        from ._common import jsonable
        return jsonable({"angle_deg": self.angle_deg, "pose": self.pose, "misalignment_deg": self.misalignment_deg,
                         "evaluated": self.evaluated,
                         "refusal": self.refusal.to_dict() if self.refusal else None})


def choose_table_angle(group: Group, poses: Sequence[ComfortPose], axis: TableAxis, work, units: float,
                       candidates_deg: Sequence[float], window_deg: float, reach_fn: Callable[[np.ndarray], object],
                       wrist: Sequence[int]) -> TableChoice:
    """See the module text. reach_fn(work_at_angle) returns an object with .counts() (keys chosen, with_slide) and
    .travel (sum |dq| per joint), as lithocam.wireplan.reach.GroupReach."""
    if not poses:
        return TableChoice(None, None, None, refusal=Refusal(
            "no_comfort_pose", "the cell states no comfort pose: lithocam has none of its own"))
    if not len(candidates_deg):
        return TableChoice(None, None, None, refusal=Refusal("no_table_angle", "no candidate table angle given"))
    cands = sorted({float(a) for a in candidates_deg})
    mis = {(p.name, a): misalignment_deg(group, p, work, axis, units, a) for p in poses for a in cands}
    seeds = []
    for p in poses:
        best = min(cands, key=lambda a: (mis[(p.name, a)], abs(a)))
        seeds.append((p, best))
    todo: Dict[float, Tuple[str, float]] = {}
    for p, s in seeds:
        for a in cands:
            if abs(((a - s) + 180.0) % 360.0 - 180.0) <= window_deg + 1e-9:
                m = mis[(p.name, a)]
                if a not in todo or m < todo[a][1]:
                    todo[a] = (p.name, m)
    evaluated, results = [], {}
    for a in sorted(todo):
        res = reach_fn(table_work(work, axis, units, a))
        c = res.counts()
        tr = np.asarray(getattr(res, "travel", np.zeros(0)), float)
        wt = float(np.sum(tr[list(wrist)])) if len(tr) else 0.0
        evaluated.append({"angle_deg": a, "pose": todo[a][0], "misalignment_deg": todo[a][1], "chosen": c["chosen"],
                          "with_slide": c["with_slide"], "without_slide": c.get("without_slide"),
                          "wrist_travel": wt})
        results[a] = res
    best = max(evaluated, key=lambda e: (e["chosen"], e["with_slide"], -e["wrist_travel"], -e["misalignment_deg"],
                                         -abs(e["angle_deg"])))
    ref = None
    if best["chosen"] == 0:
        ref = Refusal("unreachable", "no ruling of group {} is reachable at any evaluated table angle".format(group.id),
                      {"evaluated": [e["angle_deg"] for e in evaluated]})
    return TableChoice(best["angle_deg"], best["pose"], best["misalignment_deg"], results[best["angle_deg"]],
                       evaluated, ref)


def check_table_constant(samples, tol_deg: float) -> Optional[Refusal]:
    """samples: sequence of (cut id or None, table angle in degrees) or dicts {"cut", "table_deg"}, in program order;
    a sample with a cut id is inside that cut (lead-in to lead-out). Refuses a change of the table angle by more than
    tol_deg between two consecutive samples of the same cut."""
    prev = None
    for k, s in enumerate(samples):
        cut, ang = (s.get("cut"), s.get("table_deg")) if isinstance(s, dict) else (s[0], s[1])
        if prev is not None and cut is not None and prev[0] == cut and abs(float(ang) - float(prev[1])) > tol_deg:
            return Refusal("table_move_in_cut", "the table turns from {:.3f} to {:.3f} deg inside cut {} (sample {}); "
                           "turn it before the lead-in or after the lead-out".format(prev[1], ang, cut, k),
                           {"cut": cut, "sample": k, "from_deg": float(prev[1]), "to_deg": float(ang)})
        prev = (cut, ang)
    return None


def program_samples(order: Sequence[int], angles: Dict[int, Optional[float]], counts: Dict[int, int]):
    """The (cut, table angle) samples of a plan: per group in cut order its ruling count (leads included) at its
    table angle, with one sample out of the cut between groups (where the table may turn)."""
    out = []
    for g in order:
        a = angles.get(g)
        a = 0.0 if a is None else a
        out.append((None, a))
        out += [(g, a)] * max(int(counts.get(g, 0)), 1)
    return out
