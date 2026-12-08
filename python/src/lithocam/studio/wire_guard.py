# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Wire-and-bow to stock guard of a wire_saw end effector (studio.program, O85; task 3b, 2026-12-05).

Only a station that mounts a wire_saw end-effector file (Station.end_effector) gets this guard; every other station
plans as before (review R1).

What is checked, against the station's stock box (Station.stock, part frame, mm):
  the wire      the segment between the two guides, widened by the wire radius (non-cutting moves only)
  the bow       every rigid body of the file AS A BODY (review R3): a box by the separating-axis gap of the box and
                the stock box (a lower bound of their distance, exact 0 when they overlap); a cylinder by its axis
                segment widened by its radius (the cylinder lies inside that capsule); a sphere exactly; a mesh by its
                local bounding box. Bodies are checked on cutting moves too (only the wire may be in the stone).
Required gap: the station's wire clearance (cell_limits.wire_clearance_mm, body_clearance "wire"; no built-in
value). Without it the floor applies: a gap of 0 or less is refused, and the result carries the red warning.

Between two samples (review R4) a move is refused unless it is PROVEN clear: every point of the tool moves at most D
between the samples (displacement bound below), so the gap along the move is at least
max((g_a + g_b - D) / 2, max(g_a, g_b) - D); an interval whose bound is under the required gap is halved (the gap at
the middle computed) up to BISECT_MAX times, then refused as not proven clear.
  joint-linear move   D = sum_j |dq_j| (L_j + R_tool) + |dE| r_table, L_j the sum of the joint-origin offsets of the
                      URDF chain after joint j up to tool0 (the distance from joint j's axis to the flange is at most
                      that), R_tool the largest distance of a tool point from tool0, r_table the largest distance of a
                      tool point from the table axis during the move
  linear (Cartesian)  D = |dt| + theta R_tool, part frame (the wire's cuts and approach/retract moves)
  linear with E1      D = |dt| + theta R_tool + |dE| (max |t_xy| + R_tool): tool0 straight in the robot root frame
                      while the table turns linearly, as the post writes LIN with E1 (cross-check finding 3)
A fixed table that turns while the arm holds (review R2): place_part records the angle; a repeated check of the same
joints at a new table angle is a held turn, checked swept over the angle change. The angle of each joints' last check
is remembered (HELD_MEMORY joints), so checks of other joints in between do not hide a turn. "The same joints" is an
explicit comparison: every joint within HELD_TOL_RAD of a remembered one. No hash or bin decides it, and no result is
reused: every held turn found is checked swept every time (wiresaw fixes 6, finding 1).
"""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

BISECT_MAX = 12          # halvings of a move between two samples before it is refused as not proven clear (no units)
INIT_STEP_DEG = 1.0      # first subdivision of a joint move; speed only (the proof is the displacement bound)
HELD_MEMORY = 4096       # joints remembered for held table turns (bookkeeping only; older ones are forgotten)
# The arm holds still (wiresaw fixes 6, finding 1): two joint vectors are the same joints when every joint differs by
# HELD_TOL_RAD or less, by an explicit comparison with each remembered vector (numeric bookkeeping, not a machine
# value). It replaced a binned key whose lookup across a bin edge missed joints 2e-12 rad apart (a false clear).
HELD_TOL_RAD = 1e-9


class TableAngle(list):
    """The program's table angle [radians] as a one-item list that counts its writes (`version`): a guard that placed
    the part under one angle sees any change of it, also a change and back (cross-check finding 3)."""

    def __init__(self, *a):
        super().__init__(*a)
        self.version = 0

    def __setitem__(self, k, v):
        super().__setitem__(k, v)
        self.version += 1


# ------------------------------------------------------------------------------------------------ distances
def seg_aabb_dist_mm(pa: np.ndarray, pb: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance (mm) from each 3D segment [pa[k], pb[k]] (n, 3) to the box [bmin, bmax] (0 when the
    segment touches or enters the box). The squared distance is convex and piecewise quadratic along the segment with
    breaks where a coordinate crosses a slab plane; each piece's minimum is found in closed form."""
    pa = np.asarray(pa, dtype=float).reshape(-1, 3)
    pb = np.asarray(pb, dtype=float).reshape(-1, 3)
    bmin = np.asarray(bmin, dtype=float)
    bmax = np.asarray(bmax, dtype=float)
    d = pb - pa
    n = len(pa)
    if not n:
        return np.zeros(0)
    ts = [np.zeros(n), np.ones(n)]
    with np.errstate(divide="ignore", invalid="ignore"):
        for j in range(3):
            dj = np.where(np.abs(d[:, j]) > 1e-12, d[:, j], np.nan)
            ts.append(np.clip((bmin[j] - pa[:, j]) / dj, 0.0, 1.0))
            ts.append(np.clip((bmax[j] - pa[:, j]) / dj, 0.0, 1.0))
    T = np.sort(np.nan_to_num(np.column_stack(ts), nan=0.0), axis=1)
    tm = 0.5 * (T[:, :-1] + T[:, 1:])
    pm = pa[:, None, :] + d[:, None, :] * tm[:, :, None]
    lo_m = pm < bmin[None, None, :]
    hi_m = pm > bmax[None, None, :]
    act = lo_m | hi_m
    bnd = np.where(lo_m, bmin[None, None, :], np.where(hi_m, bmax[None, None, :], pm))
    da = np.where(act, d[:, None, :], 0.0)
    ra = np.where(act, pa[:, None, :] - bnd, 0.0)
    den = np.sum(da * da, axis=2)
    t_star = np.clip(np.where(den > 1e-24, -np.sum(da * ra, axis=2) / np.maximum(den, 1e-24), tm), T[:, :-1], T[:, 1:])
    all_t = np.concatenate([T, t_star], axis=1)
    pts = pa[:, None, :] + d[:, None, :] * all_t[:, :, None]
    gap = np.maximum(0.0, np.maximum(bmin[None, None, :] - pts, pts - bmax[None, None, :]))
    return np.sqrt(np.sum(gap * gap, axis=2).min(axis=1))


def point_aabb_dist_mm(P: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=float).reshape(-1, 3)
    g = np.maximum(0.0, np.maximum(np.asarray(bmin, float)[None] - P, P - np.asarray(bmax, float)[None]))
    return np.sqrt(np.sum(g * g, axis=1))


def obb_aabb_gap_lb_mm(C: np.ndarray, A: np.ndarray, h: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> np.ndarray:
    """A lower bound (mm) of the distance between oriented boxes (centres C (n, 3), axes A (n, 3, 3) as columns, half
    sizes h (3,)) and the box [bmin, bmax]: the largest gap of the two projections over the 15 separating axes (the
    three box axes, the three body axes, their nine cross products). A projection onto a unit axis never lengthens a
    distance, so each gap is a lower bound; it is 0 exactly when the boxes overlap (separating axis theorem)."""
    C = np.asarray(C, dtype=float).reshape(-1, 3)
    A = np.asarray(A, dtype=float).reshape(-1, 3, 3)
    h = np.broadcast_to(np.asarray(h, dtype=float), (len(C), 3))     # (3,) or one row per box
    c0 = 0.5 * (np.asarray(bmin, float) + np.asarray(bmax, float))
    H = 0.5 * (np.asarray(bmax, float) - np.asarray(bmin, float))
    n = len(C)
    if not n:
        return np.zeros(0)
    e = np.eye(3)
    axes = [np.broadcast_to(e[i], (n, 3)) for i in range(3)] + [A[:, :, k] for k in range(3)]
    axes += [np.cross(np.broadcast_to(e[i], (n, 3)), A[:, :, k]) for i in range(3) for k in range(3)]
    best = np.full(n, -np.inf)
    dc = C - c0[None]
    for L in axes:
        nl = np.linalg.norm(L, axis=1)
        ok = nl > 1e-9
        Lu = np.where(ok[:, None], L / np.maximum(nl, 1e-300)[:, None], 0.0)
        rb = np.sum(h * np.abs(np.einsum("ni,nik->nk", Lu, A)), axis=1)
        ra = np.sum(H[None, :] * np.abs(Lu), axis=1)
        sep = np.abs(np.sum(Lu * dc, axis=1)) - rb - ra
        best = np.where(ok, np.maximum(best, sep), best)
    return np.maximum(best, 0.0)


# ------------------------------------------------------------------------------------------------ the bow's bodies
def body_primitives(ee) -> Dict[str, list]:
    """The rigid bodies of a wire_saw file in tool0 (mm): {"box": [(T 4x4, half sizes)], "capsule": [(a, b, r)],
    "sphere": [(c, r)], "box_names", "capsule_names", "sphere_names": the name of each, in the same order, and
    "names": all of them in check order (boxes, capsules, spheres)} (cutting bodies left out: the wire is checked as
    the wire). The names are kept per shape list: the file lists its bodies in any order (cross-check finding 4)."""
    from .. import endeffector as _ee
    out: Dict[str, list] = {"box": [], "capsule": [], "sphere": [], "box_names": [], "capsule_names": [],
                            "sphere_names": []}
    for bd in ee.data["bodies"]:
        if bd.get("role") == "cutting":
            continue
        T = np.asarray(ee.body_frame(bd), dtype=float)
        s = bd["shape"]
        if s == "box":
            out["box"].append((T, 0.5 * np.asarray(bd["size"], dtype=float)))
            out["box_names"].append(bd["name"])
        elif s == "cylinder":
            hl = 0.5 * float(bd["length"])
            a = (T @ np.array([0.0, 0.0, -hl, 1.0]))[:3]
            b = (T @ np.array([0.0, 0.0, hl, 1.0]))[:3]
            out["capsule"].append((a, b, 0.5 * float(bd["diameter"])))
            out["capsule_names"].append(bd["name"])
        elif s == "sphere":
            out["sphere"].append((T[:3, 3].copy(), 0.5 * float(bd["diameter"])))
            out["sphere_names"].append(bd["name"])
        else:                                   # a mesh: its local bounding box holds it
            V, _ = _ee.read_mesh(ee.mesh_path(bd["file"]), bd.get("scale", 1.0))
            lo, hi = V.min(0), V.max(0)
            Tc = T.copy()
            Tc[:3, 3] = (T @ np.r_[0.5 * (lo + hi), 1.0])[:3]
            out["box"].append((Tc, 0.5 * (hi - lo)))
            out["box_names"].append(bd["name"])
    out["names"] = out["box_names"] + out["capsule_names"] + out["sphere_names"]
    return out


def joint_reach_mm(robot) -> np.ndarray:
    """L_j per active joint (mm): the sum of the joint-origin offsets on the chain after joint j up to the TCP link.
    The distance from joint j's axis (through its origin) to tool0 is at most L_j in every configuration."""
    joints = list(getattr(robot, "joints", []) or [])
    by_child = {j.child: j for j in joints}
    chain = []
    link = getattr(robot, "tcp_link", None)
    while link in by_child:
        j = by_child[link]
        chain.append(j)
        link = j.parent
    chain.reverse()
    names = [j.name for j in robot.active]
    off = [float(np.linalg.norm(np.asarray(j.origin, float)[:3, 3])) * 1000.0 for j in chain]
    tot = float(sum(off))
    out = np.full(robot.dof, tot)               # a joint not found on the chain: the whole chain (conservative)
    for k, nm in enumerate(names):
        idx = next((i for i, j in enumerate(chain) if j.name == nm), None)
        if idx is not None:
            out[k] = float(sum(off[idx + 1:]))
    return out


def _rot_angle(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    M = np.einsum("nji,njk->nik", Ra, Rb)
    c = np.clip((np.trace(M, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)
    return np.arccos(c)


def _slerp_R(Ra: np.ndarray, Rb: np.ndarray, s: float) -> np.ndarray:
    """Rotations Ra (Ra^T Rb)^s (n, 3, 3)."""
    M = np.einsum("nji,njk->nik", Ra, Rb)
    th = _rot_angle(np.broadcast_to(np.eye(3), M.shape), M)
    w = np.stack([M[:, 2, 1] - M[:, 1, 2], M[:, 0, 2] - M[:, 2, 0], M[:, 1, 0] - M[:, 0, 1]], axis=1)
    sn = np.sin(th)
    out = np.empty_like(M)
    for k in range(len(M)):
        if th[k] < 1e-12:
            out[k] = Ra[k]
            continue
        if abs(sn[k]) > 1e-9:
            if float(np.linalg.norm(w[k])) < 1e-15:          # arccos noise on a rotation that is the identity
                out[k] = Ra[k]
                continue
            ax = w[k] / (2.0 * sn[k])
        else:                                  # a half turn: the axis from the symmetric part
            B = (M[k] + np.eye(3)) * 0.5
            ax = B[:, int(np.argmax(np.diag(B)))]
        ax = ax / np.linalg.norm(ax)
        a = s * th[k]
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        out[k] = Ra[k] @ (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K)
    return out


# ------------------------------------------------------------------------------------------------ the guard
class WireStockGuard:
    """Wraps a collision backend: the wire and the bow's bodies against Station.stock (see the module text)."""

    def __init__(self, inner, robot, work: np.ndarray, stock: dict, ga_mm, gb_mm, wire_r_mm: float, prims: dict,
                 yaw_ref, clearance_mm: Optional[float], check_wire: bool = True):
        self.inner = inner
        self.robot = robot
        self.work = np.asarray(work, dtype=float)
        self.Winv = np.linalg.inv(self.work)
        self.bmin = np.array([float(stock["xmin"]), float(stock["ymin"]), float(stock["zmin"])], dtype=float)
        self.bmax = np.array([float(stock["xmax"]), float(stock["ymax"]), float(stock["zmax"])], dtype=float)
        self.ga_mm = np.asarray(ga_mm, dtype=float)
        self.gb_mm = np.asarray(gb_mm, dtype=float)
        if not (wire_r_mm is not None and float(wire_r_mm) > 0):
            raise ValueError("the wire guard needs the wire's radius (no default)")
        self.wire_r_mm = float(wire_r_mm)
        self.prims = prims
        self.yaw_ref = yaw_ref
        self.check_wire = bool(check_wire)
        self.clearance_mm = None if clearance_mm is None else float(clearance_mm)
        self.L = joint_reach_mm(robot)
        pts = [self.ga_mm, self.gb_mm]
        ext = [self.wire_r_mm, self.wire_r_mm]
        for T, h in prims["box"]:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        pts.append((T @ np.r_[sx * h[0], sy * h[1], sz * h[2], 1.0])[:3])
                        ext.append(0.0)
        for a, b, r in prims["capsule"]:
            pts += [a, b]
            ext += [r, r]
        for c, r in prims["sphere"]:
            pts.append(c)
            ext.append(r)
        self.R_tool = float(max(np.linalg.norm(p) + x for p, x in zip(pts, ext)))
        self._placed = None            # (angle placed with place_part, yaw_ref[0] then, yaw_ref version then)
        self._held = OrderedDict()     # joints (exact bytes) -> table angle of their last check (held table turns, R2)
        self._held_Q = None            # remembered joints, one row each (rows of _held_keys; a free row is off)
        self._held_on = None
        self._held_keys: List[Optional[bytes]] = []
        self._held_row: Dict[bytes, int] = {}
        if prims["box"]:
            self._boxT = np.stack([T for T, _ in prims["box"]])
            self._boxH = [h for _, h in prims["box"]]
            self._boxHs = np.stack(self._boxH)
        if prims["capsule"]:
            self._capA = np.stack([np.asarray(a, float) for a, _, _ in prims["capsule"]])
            self._capB = np.stack([np.asarray(b, float) for _, b, _ in prims["capsule"]])
            self._capR = np.asarray([r for _, _, r in prims["capsule"]], float)
        if prims["sphere"]:
            self._sphC = np.stack([np.asarray(c, float) for c, _ in prims["sphere"]])
            self._sphR = np.asarray([r for _, r in prims["sphere"]], float)

    def __getattr__(self, name):
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    # ---------------------------------------------------------------- the table angle
    def place_part(self, work, yaw: float):
        """A fixed table turned to `yaw` (linkplan and the hold checks place the part, then check without an angle)."""
        self._placed = (float(yaw), float(self.yaw_ref[0]) if self.yaw_ref else 0.0,
                        getattr(self.yaw_ref, "version", None))
        f = getattr(self.inner, "place_part", None)
        if f is not None:
            f(work, yaw)

    def _angle_now(self) -> float:
        """The angle placed with place_part while the program's table angle (yaw_ref) is the one it was placed under;
        once that angle changes the placement is dropped for good (a placement is never used again after the table
        angle went away and back: cross-check finding 3). A TableAngle yaw_ref counts every write, so a change and
        back between two checks drops it too."""
        ref = float(self.yaw_ref[0]) if self.yaw_ref else 0.0
        if self._placed is not None:
            ver = getattr(self.yaw_ref, "version", None)
            if abs(self._placed[1] - ref) < 1e-15 and ver == self._placed[2]:
                return self._placed[0]
            self._placed = None
        return ref

    def reset_held(self):
        """Forget the joints checked so far (the next check of any joints starts a new hold)."""
        self._held.clear()
        self._held_row.clear()
        if self._held_on is not None:
            self._held_on[:] = False
            self._held_keys = [None] * len(self._held_keys)

    # ---------------------------------------------------------------- gaps
    def required_mm(self) -> float:
        return 0.0 if self.clearance_mm is None else self.clearance_mm

    def is_bad(self, g) -> np.ndarray:
        """A gap under the station's wire clearance, or (no clearance set: the floor) 0 or less."""
        g = np.asarray(g, dtype=float)
        return ~(g >= self.required_mm()) | ~(g > 0.0)            # NaN is bad too

    def part_poses(self, Q, E) -> Tuple[np.ndarray, np.ndarray]:
        """tool0 in the part frame at joints Q and table angles E: (R (n, 3, 3), t (n, 3) mm)."""
        Q = np.asarray(Q, dtype=float).reshape(-1, self.robot.dof)
        n = len(Q)
        E = np.broadcast_to(np.asarray(E, dtype=float), (n,))
        T0 = self.robot.tcp_many(Q) @ np.linalg.inv(np.asarray(self.robot.tcp_offset, dtype=float))
        Tw0 = np.einsum("ij,njk->nik", self.Winv, T0)
        c, s = np.cos(-E), np.sin(-E)
        Rz = np.zeros((n, 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
        return np.einsum("nij,njk->nik", Rz, Tw0[:, :3, :3]), np.einsum("nij,nj->ni", Rz, Tw0[:, :3, 3]) * 1000.0

    def gaps_parts(self, Rw, tw) -> Dict[str, np.ndarray]:
        """Lower bounds of the gaps (mm) to the stock box per checked part: "wire" and "bow" (smallest over the
        bodies), each (n,); the wire only when this guard checks it."""
        Rw = np.asarray(Rw, dtype=float).reshape(-1, 3, 3)
        tw = np.asarray(tw, dtype=float).reshape(-1, 3)
        n = len(Rw)
        out = {}
        if self.check_wire:
            pa = np.einsum("nij,j->ni", Rw, self.ga_mm) + tw
            pb = np.einsum("nij,j->ni", Rw, self.gb_mm) + tw
            out["wire"] = seg_aabb_dist_mm(pa, pb, self.bmin, self.bmax) - self.wire_r_mm
        # every tool point lies within R_tool of tool0: a lower bound for all parts at once. Far from the stock (more
        # than R_tool beyond the required gap) that bound stands as the gap (smaller than the exact: conservative)
        far_lb = point_aabb_dist_mm(tw, self.bmin, self.bmax) - self.R_tool
        near = np.nonzero(far_lb < self.required_mm() + self.R_tool)[0]
        bow = far_lb.copy()
        if len(near):
            Rn, tn = Rw[near], tw[near]
            m = len(near)
            bn = np.full(m, np.inf)
            if self.prims["box"]:
                nb = len(self._boxT)
                C = (np.einsum("nij,bj->nbi", Rn, self._boxT[:, :3, 3]) + tn[:, None, :]).reshape(-1, 3)
                A = np.einsum("nij,bjk->nbik", Rn, self._boxT[:, :3, :3]).reshape(-1, 3, 3)
                H = np.broadcast_to(self._boxHs[None], (m, nb, 3)).reshape(-1, 3)
                bn = np.minimum(bn, obb_aabb_gap_lb_mm(C, A, H, self.bmin, self.bmax).reshape(m, nb).min(axis=1))
            if self.prims["capsule"]:
                nc = len(self._capA)
                pa = (np.einsum("nij,bj->nbi", Rn, self._capA) + tn[:, None, :]).reshape(-1, 3)
                pb = (np.einsum("nij,bj->nbi", Rn, self._capB) + tn[:, None, :]).reshape(-1, 3)
                d = seg_aabb_dist_mm(pa, pb, self.bmin, self.bmax).reshape(m, nc) - self._capR[None, :]
                bn = np.minimum(bn, d.min(axis=1))
            if self.prims["sphere"]:
                ns = len(self._sphC)
                P = (np.einsum("nij,bj->nbi", Rn, self._sphC) + tn[:, None, :]).reshape(-1, 3)
                d = point_aabb_dist_mm(P, self.bmin, self.bmax).reshape(m, ns) - self._sphR[None, :]
                bn = np.minimum(bn, d.min(axis=1))
            bow[near] = np.maximum(bn, far_lb[near])          # both are lower bounds: the larger holds
        out["bow"] = bow
        if "wire" in out:
            out["wire"] = np.maximum(out["wire"], far_lb)
        return out

    def gaps(self, Rw, tw) -> np.ndarray:
        parts = self.gaps_parts(Rw, tw)
        g = parts["bow"]
        if "wire" in parts:
            g = np.minimum(g, parts["wire"])
        return g

    def gaps_q(self, Q, E=None) -> np.ndarray:
        Q = np.asarray(Q, dtype=float).reshape(-1, self.robot.dof)
        E = self._angle_now() if E is None else E
        return self.gaps(*self.part_poses(Q, E))

    def _hits_only(self, Q, E) -> np.ndarray:
        return self.is_bad(self.gaps_q(Q, E))

    # ---------------------------------------------------------------- swept checks (proven between samples)
    def _bound(self, ga, gb, D) -> np.ndarray:
        return np.maximum(0.5 * (ga + gb - D), np.maximum(ga, gb) - D)

    def joint_moves_hit(self, QA, QB, EA, EB) -> np.ndarray:
        """Per joint-linear move qa -> qb (table ea -> eb): True unless the gap is proven at or above the required
        gap all along it (module text)."""
        QA = np.asarray(QA, dtype=float).reshape(-1, self.robot.dof)
        QB = np.asarray(QB, dtype=float).reshape(-1, self.robot.dof)
        m = len(QA)
        if not m:
            return np.zeros(0, bool)
        EA = np.broadcast_to(np.asarray(self._angle_now() if EA is None else EA, dtype=float), (m,)).copy()
        EB = np.broadcast_to(np.asarray(EA if EB is None else EB, dtype=float), (m,)).copy()
        step = math.radians(INIT_STEP_DEG)
        cnt = np.maximum(1, np.ceil(np.maximum(np.max(np.abs(QB - QA), axis=1), np.abs(EB - EA)) / step).astype(int))
        own, qa_, qb_, ea_, eb_ = [], [], [], [], []
        for k in range(m):
            t = np.linspace(0.0, 1.0, int(cnt[k]) + 1)
            qs = QA[k][None, :] + (QB[k] - QA[k])[None, :] * t[:, None]
            es = EA[k] + (EB[k] - EA[k]) * t
            qa_.append(qs[:-1])
            qb_.append(qs[1:])
            ea_.append(es[:-1])
            eb_.append(es[1:])
            own.append(np.full(len(t) - 1, k, dtype=int))
        own = np.concatenate(own)
        qa_, qb_ = np.vstack(qa_), np.vstack(qb_)
        ea_, eb_ = np.concatenate(ea_), np.concatenate(eb_)
        Ra, ta = self.part_poses(qa_, ea_)
        Rb, tb = self.part_poses(qb_, eb_)
        Ga, Gb = self.gaps(Ra, ta), self.gaps(Rb, tb)
        out = np.zeros(m, bool)
        np.logical_or.at(out, own, self.is_bad(Ga) | self.is_bad(Gb))
        depth = 0
        while True:
            live = ~out[own]
            if not live.any():
                break
            own, qa_, qb_, ea_, eb_ = own[live], qa_[live], qb_[live], ea_[live], eb_[live]
            Ga, Gb, ta, tb = Ga[live], Gb[live], ta[live], tb[live]
            Drob = np.sum(np.abs(qb_ - qa_) * (self.L[None, :] + self.R_tool), axis=1)
            rt = np.maximum(np.hypot(ta[:, 0], ta[:, 1]), np.hypot(tb[:, 0], tb[:, 1])) + self.R_tool + Drob
            D = Drob + np.abs(eb_ - ea_) * rt
            open_ = self.is_bad(self._bound(Ga, Gb, D))
            if not open_.any():
                break
            if depth >= BISECT_MAX:
                np.logical_or.at(out, own[open_], True)
                break
            depth += 1
            own, qa_, qb_, ea_, eb_ = own[open_], qa_[open_], qb_[open_], ea_[open_], eb_[open_]
            Ga, Gb, ta, tb = Ga[open_], Gb[open_], ta[open_], tb[open_]
            qm, em = 0.5 * (qa_ + qb_), 0.5 * (ea_ + eb_)
            Rm, tm = self.part_poses(qm, em)
            Gm = self.gaps(Rm, tm)
            np.logical_or.at(out, own, self.is_bad(Gm))
            own = np.concatenate([own, own])
            qa_, qb_ = np.vstack([qa_, qm]), np.vstack([qm, qb_])
            ea_, eb_ = np.concatenate([ea_, em]), np.concatenate([em, eb_])
            Ga, Gb = np.concatenate([Ga, Gm]), np.concatenate([Gm, Gb])
            ta, tb = np.vstack([ta, tm]), np.vstack([tm, tb])
        return out

    def linear_moves_hit(self, RA, tA, RB, tB) -> np.ndarray:
        """Per straight move of tool0 in the part frame (R (n, 3, 3), t (n, 3) mm at both ends; the translation
        linear, the rotation about one axis): True unless proven clear (D = |dt| + theta R_tool)."""
        return self._lin_moves_hit(RA, tA, RB, tB, None, None)

    def work_poses(self, Q) -> Tuple[np.ndarray, np.ndarray]:
        """tool0 in the work frame, not turned by the table, at joints Q: (R (n, 3, 3), t (n, 3) mm). A straight
        line in the robot root frame is a straight line here."""
        Q = np.asarray(Q, dtype=float).reshape(-1, self.robot.dof)
        T0 = self.robot.tcp_many(Q) @ np.linalg.inv(np.asarray(self.robot.tcp_offset, dtype=float))
        Tw0 = np.einsum("ij,njk->nik", self.Winv, T0)
        return Tw0[:, :3, :3], Tw0[:, :3, 3] * 1000.0

    def _turned(self, R, t, E):
        """Work-frame poses (R, t mm) turned into the part frame at table angles E (rad)."""
        n = len(R)
        E = np.broadcast_to(np.asarray(E, dtype=float), (n,))
        c, s = np.cos(-E), np.sin(-E)
        Rz = np.zeros((n, 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
        return np.einsum("nij,njk->nik", Rz, R), np.einsum("nij,nj->ni", Rz, t)

    def table_linear_moves_hit(self, RA, tA, RB, tB, EA, EB) -> np.ndarray:
        """Per move as the post writes it with the table as E1 (post.py: LIN targets in the robot root frame, $BASE
        not coupled to the table, E1 linear in the same move): tool0 straight in the work frame (R, t mm at both
        ends, work_poses) while the table turns EA -> EB (rad). True unless proven clear in the part frame:
        D = |dt| + theta R_tool + |dE| (max(|tA_xy|, |tB_xy|) + R_tool). With EA = EB it is linear_moves_hit at that
        angle (cross-check finding 3: the part-frame straight line between two E1 samples is not what is posted)."""
        m = len(np.asarray(RA, float).reshape(-1, 3, 3))
        EA = np.broadcast_to(np.asarray(EA, dtype=float), (m,)).copy()
        EB = np.broadcast_to(np.asarray(EB, dtype=float), (m,)).copy()
        return self._lin_moves_hit(RA, tA, RB, tB, EA, EB)

    def _lin_moves_hit(self, RA, tA, RB, tB, EA, EB) -> np.ndarray:
        RA = np.asarray(RA, float).reshape(-1, 3, 3)
        RB = np.asarray(RB, float).reshape(-1, 3, 3)
        tA = np.asarray(tA, float).reshape(-1, 3)
        tB = np.asarray(tB, float).reshape(-1, 3)
        m = len(RA)
        out = np.zeros(m, bool)
        if not m:
            return out
        turn = EA is not None
        if not turn:
            EA = EB = np.zeros(m)
        gp = (lambda R, t, E: self.gaps(*self._turned(R, t, E))) if turn else (lambda R, t, E: self.gaps(R, t))
        own = np.arange(m)
        Ga, Gb = gp(RA, tA, EA), gp(RB, tB, EB)
        out |= self.is_bad(Ga) | self.is_bad(Gb)
        depth = 0
        while True:
            live = ~out[own]
            own, RA, RB, tA, tB, Ga, Gb = own[live], RA[live], RB[live], tA[live], tB[live], Ga[live], Gb[live]
            EA, EB = EA[live], EB[live]
            if not len(own):
                break
            D = np.linalg.norm(tB - tA, axis=1) + _rot_angle(RA, RB) * self.R_tool
            if turn:                    # a tool point is never further than |t_xy| + R_tool from the table axis
                rt = np.maximum(np.hypot(tA[:, 0], tA[:, 1]), np.hypot(tB[:, 0], tB[:, 1])) + self.R_tool
                D = D + np.abs(EB - EA) * rt
            open_ = self.is_bad(self._bound(Ga, Gb, D))
            if not open_.any():
                break
            if depth >= BISECT_MAX:
                np.logical_or.at(out, own[open_], True)
                break
            depth += 1
            own, RA, RB, tA, tB, Ga, Gb = (own[open_], RA[open_], RB[open_], tA[open_], tB[open_], Ga[open_],
                                           Gb[open_])
            EA, EB = EA[open_], EB[open_]
            Rm, tm, Em = _slerp_R(RA, RB, 0.5), 0.5 * (tA + tB), 0.5 * (EA + EB)
            Gm = gp(Rm, tm, Em)
            np.logical_or.at(out, own, self.is_bad(Gm))
            own = np.concatenate([own, own])
            RA, RB = np.concatenate([RA, Rm]), np.concatenate([Rm, RB])
            tA, tB = np.vstack([tA, tm]), np.vstack([tm, tB])
            EA, EB = np.concatenate([EA, Em]), np.concatenate([Em, EB])
            Ga, Gb = np.concatenate([Ga, Gm]), np.concatenate([Gm, Gb])
        return out

    def body_gaps(self, Rw, tw) -> List[Tuple[str, float]]:
        """(part name, gap lower bound mm) of one part-frame pose (R (3, 3), t (3,) mm): the wire (when checked) and
        every body by name."""
        Rw = np.asarray(Rw, float).reshape(1, 3, 3)
        tw = np.asarray(tw, float).reshape(1, 3)
        rows = []
        if self.check_wire:
            rows.append(("wire", float(self.gaps_parts(Rw, tw)["wire"][0])))
        for (T, h), nm in zip(self.prims["box"], self.prims["box_names"]):
            C = np.einsum("nij,j->ni", Rw, T[:3, 3]) + tw
            A = np.einsum("nij,jk->nik", Rw, T[:3, :3])
            rows.append(("bow body " + nm, float(obb_aabb_gap_lb_mm(C, A, h, self.bmin, self.bmax)[0])))
        for (a, b, r), nm in zip(self.prims["capsule"], self.prims["capsule_names"]):
            pa, pb = Rw[0] @ a + tw[0], Rw[0] @ b + tw[0]
            rows.append(("bow body " + nm, float(seg_aabb_dist_mm(pa, pb, self.bmin, self.bmax)[0] - r)))
        for (c, r), nm in zip(self.prims["sphere"], self.prims["sphere_names"]):
            rows.append(("bow body " + nm, float(point_aabb_dist_mm(Rw[0] @ c + tw[0], self.bmin, self.bmax)[0] - r)))
        return rows

    def verdict_contact(self, q, e=None) -> Optional[Dict[str, object]]:
        """The part that puts q under the wire clearance (linkplan.contact_detail reads it, so a refused link names
        the wire guard), or None when q keeps it."""
        ang = self._angle_now() if e is None or not getattr(self, "table_axis", False) else float(e)
        Rw, tw = self.part_poses(np.asarray(q, float)[None], np.array([ang]))
        rows = self.body_gaps(Rw[0], tw[0])
        nm, g = min(rows, key=lambda x: x[1])
        if not bool(self.is_bad(g)):
            return None
        req = self.required_mm()
        return {"a": nm, "b": "stock box", "depth_mm": req - g, "gap_mm": g, "clearance_mm": req,
                "source": "WireStockGuard (wire clearance {})".format(
                    "{:g} mm".format(req) if self.clearance_mm is not None else "not set: floor 0 mm")}

    # ---------------------------------------------------------------- the backend interface
    def _held_turns(self, Q, E) -> np.ndarray:
        """Per row: the same joints were checked before at another table angle, so the table turned while the arm
        held them (R2): that turn, swept. Remembered per joints over every single and batched check, so a check of
        other joints in between does not hide it (cross-check finding 3). A turn that collides does not move the
        remembered angle: the next check at the same angle is that turn again, and it collides again (cross-check 3,
        finding 3). The arm holds still when every joint is within HELD_TOL_RAD of remembered joints, by an explicit
        comparison with each remembered vector (_held_near; -0.0 and +0.0 are equal), never by a hash or bin (wiresaw
        fixes 6, finding 1: a binned key missed joints 2e-12 rad apart across a bin edge). Every remembered joints
        within tolerance at another angle give one turn, checked swept from those joints at that angle to these joints
        at this angle, every time (no result is reused). A non-finite table angle or joint is refused (True) and never
        stored, so it cannot hide a later turn (wiresaw fixes 4, finding 2)."""
        Q = np.asarray(Q, dtype=float).reshape(-1, self.robot.dof)
        E = np.asarray(E, dtype=float).reshape(len(Q))
        out = np.zeros(len(Q), bool)
        for k in range(len(Q)):            # in order: a row may hold the joints of an earlier row of the same batch
            e = float(E[k])
            key = self._held_key(Q[k]) if math.isfinite(e) else None
            if key is None:                # no angle or no joints to compare: refused, nothing remembered
                out[k] = True
                continue
            q = Q[k] + 0.0                 # -0.0 as +0.0
            rows = self._held_near(q)
            if rows is None:               # a remembered row that is not finite compares with nothing: refused,
                out[k] = True              # nothing remembered (wiresaw fixes 7, finding 4)
                continue
            keys = [self._held_keys[r] for r in rows]
            turn = [r for r, kr in zip(rows, keys) if abs(self._held[kr] - e) >= 1e-15]
            if turn:
                n = len(turn)
                out[k] = bool(np.any(self.joint_moves_hit(self._held_Q[turn], np.repeat(q[None], n, axis=0),
                                                          [self._held[self._held_keys[r]] for r in turn], [e] * n)))
            for kr in keys:                # a turn that collides keeps the last angles they were clear at
                if not out[k]:
                    self._held[kr] = e
                self._held.move_to_end(kr)
            if not out[k]:
                self._held_store(key, q, e)
        return out

    def _held_near(self, q) -> Optional[np.ndarray]:
        """Rows of the remembered joints within HELD_TOL_RAD of q in every joint (an explicit comparison). None when a
        remembered row is not finite: NaN <= tol is False, so that row was skipped and its turn missed; it fails
        closed instead (wiresaw fixes 7, finding 4; _held_key never stores one, this guards the bookkeeping)."""
        if self._held_on is None or not self._held:
            return np.zeros(0, dtype=np.int64)
        if not np.all(np.isfinite(self._held_Q[self._held_on])):
            return None
        d = np.max(np.abs(self._held_Q - q[None]), axis=1)
        return np.nonzero(self._held_on & (d <= HELD_TOL_RAD))[0]

    def _held_store(self, key: bytes, q, e: float) -> None:
        """Remember joints q (exact key) at table angle e; the oldest are forgotten past HELD_MEMORY joints."""
        if self._held_Q is None:
            self._held_Q = np.zeros((HELD_MEMORY, len(q)), dtype=float)
            self._held_on = np.zeros(HELD_MEMORY, dtype=bool)
            self._held_keys = [None] * HELD_MEMORY
        if key in self._held:
            self._held[key] = e
            self._held.move_to_end(key)
            return
        if len(self._held) >= HELD_MEMORY:
            old, _ = self._held.popitem(last=False)
            r = self._held_row.pop(old)
            self._held_on[r], self._held_keys[r] = False, None
        r = int(np.argmin(self._held_on))  # a free row
        self._held_Q[r], self._held_on[r], self._held_keys[r] = q, True, key
        self._held_row[key] = r
        self._held[key] = e

    def _held_key(self, q) -> Optional[bytes]:
        """The exact key of joints q (their bytes, -0.0 as +0.0): it names one remembered row and never decides
        whether two joints are the same (_held_near does, by tolerance). None when a joint is not finite or too large
        to be a joint value (|q| / HELD_TOL_RAD >= 2**62)."""
        q = np.asarray(q, dtype=float).reshape(-1)
        if not np.all(np.isfinite(q)):
            return None
        if float(np.max(np.abs(q / HELD_TOL_RAD), initial=0.0)) >= 2.0 ** 62:
            return None
        return (q + 0.0).tobytes()

    def in_collision(self, q, e1=None) -> bool:
        e = self._angle_now() if e1 is None else float(e1)
        # short-circuit: a pose that collides where it stands is refused and never remembered as held joints, so it
        # cannot refuse a later clear check of the same joints as a turn from it (wiresaw fixes 5, finding 3)
        if bool(self._hits_only([q], [e])[0]) or bool(self._held_turns([q], [e])[0]):
            return True
        if self.inner is None or not getattr(self.inner, "checks_collision", False):
            return False
        from .planner import collides
        return collides(self.inner, q, e1)

    def in_collision_many(self, Q, e1=None, certify: bool = True) -> np.ndarray:
        from .planner import collides_many
        Q = np.asarray(Q, dtype=float).reshape(-1, self.robot.dof)
        E = np.broadcast_to(np.asarray(self._angle_now() if e1 is None else e1, dtype=float), (len(Q),))
        out = np.asarray(self._hits_only(Q, E), bool).copy()
        held = np.nonzero(~out)[0]          # only the poses clear where they stand go to the held-turn memory
        if len(held):
            out[held] = self._held_turns(Q[held], E[held])
        if self.inner is not None and getattr(self.inner, "checks_collision", False):
            rest = np.nonzero(~out)[0]
            if len(rest):
                out[rest] = collides_many(self.inner, Q[rest], None if e1 is None else E[rest])
        return out

    def extra_swept(self, qa, qb, ea=None, eb=None) -> bool:
        ea_ = self._angle_now() if ea is None else float(ea)
        eb_ = ea_ if eb is None else float(eb)
        if bool(self.joint_moves_hit([qa], [qb], [ea_], [eb_])[0]):
            return True
        f = getattr(self.inner, "extra_swept", None)
        return bool(f(qa, qb, ea_, eb_)) if f is not None else False

    def in_collision_swept(self, qa, qb, ea=None, eb=None) -> bool:
        ea_ = self._angle_now() if ea is None else float(ea)
        eb_ = ea_ if eb is None else float(eb)
        if bool(self.joint_moves_hit([qa], [qb], [ea_], [eb_])[0]):
            return True
        if self.inner is None or not getattr(self.inner, "checks_collision", False) or \
                not hasattr(self.inner, "in_collision_swept"):
            return False
        return bool(self.inner.in_collision_swept(qa, qb, ea, eb))

    def in_collision_swept_many(self, A, B, EA=None, EB=None) -> np.ndarray:
        A = np.asarray(A, dtype=float).reshape(-1, self.robot.dof)
        B = np.asarray(B, dtype=float).reshape(-1, self.robot.dof)
        n = len(A)
        if not n:
            return np.zeros(0, bool)
        ea = np.broadcast_to(np.asarray(self._angle_now() if EA is None else EA, dtype=float), (n,))
        eb = ea if EB is None else np.broadcast_to(np.asarray(EB, dtype=float), (n,))
        out = self.joint_moves_hit(A, B, ea, eb)
        if self.inner is not None and getattr(self.inner, "checks_collision", False) and \
                hasattr(self.inner, "in_collision_swept"):
            rest = np.nonzero(~out)[0]
            if len(rest):
                many = getattr(self.inner, "in_collision_swept_many", None)
                if many is not None and EA is None and EB is None:
                    out[rest] = np.asarray(many(A[rest], B[rest]), bool)
                else:
                    out[rest] = [bool(self.inner.in_collision_swept(
                        A[k], B[k], None if EA is None else ea[k], None if EB is None else eb[k])) for k in rest]
        return out


def clearance_report(station, robot, expansion, wire_r_mm: float) -> Dict[str, object]:
    """The least gaps (mm) to the stock box over a planned program's samples: the wire and the bow on the non-cutting
    samples, the bow alone on the cutting samples (feed). The swept checks of the plan proved the gaps between the
    samples at or above the wire clearance; these are the values at the samples. {} without a wire_saw file or stock."""
    from .program import _wire_ee
    ee = _wire_ee(station)
    if ee is None or not isinstance(station.stock, dict):
        return {}
    ga, gb = ee.wire_line()

    class _Free:
        checks_collision = False
    g = WireStockGuard(_Free(), robot, station.work_frame(), station.stock, ga, gb, wire_r_mm, body_primitives(ee),
                       [0.0], None, check_wire=True)
    tcp = np.array(robot.tcp_offset, dtype=float)
    robot.tcp_offset = np.eye(4)
    try:
        wire_n, bow_n, bow_c = [], [], []
        for s in expansion.segments:
            Q = np.asarray(s.q, float).reshape(-1, robot.dof)
            if not len(Q):
                continue
            E = (np.asarray(s.e1, float) if s.e1 is not None and len(s.e1) == len(Q) else np.full(len(Q), float(s.yaw)))
            cut = np.asarray(s.feed, bool) if s.feed is not None and len(s.feed) == len(Q) else np.zeros(len(Q), bool)
            ok = np.asarray(s.ok, bool) if s.ok is not None and len(s.ok) == len(Q) else np.ones(len(Q), bool)
            parts = g.gaps_parts(*g.part_poses(Q, E))
            wire_n += parts["wire"][~cut & ok].tolist()           # samples left out (not ok) are not posted
            bow_n += parts["bow"][~cut & ok].tolist()
            bow_c += parts["bow"][cut & ok].tolist()
    finally:
        robot.tcp_offset = tcp
    mn = lambda v: round(float(min(v)), 2) if v else None   # noqa: E731
    vals = [x for x in (mn(wire_n), mn(bow_n), mn(bow_c)) if x is not None]
    return {"wire_noncut_mm": mn(wire_n), "bow_noncut_mm": mn(bow_n), "bow_cut_mm": mn(bow_c),
            "least_mm": min(vals) if vals else None}