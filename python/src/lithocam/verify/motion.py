# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Proofs along a posted motion for the independent checker (lithocam.verify.checker). No Qt.

Path. A joint move runs on the straight joint line (and the table angle linear); a linear move runs on the straight
Cartesian line of the TCP with uniform turn: it is re-sampled at most STEP_MM and STEP_DEG apart and each point is
solved by the robot's kinematic model (Robot.solve_pose from the previous point), and between two such points the joint
line is used. A linear move whose points do not solve, or jump more than JUMP_DEG on an axis, is not proven.

Collision. Between two configurations a and b on a joint line every point of a body on link L moves at most
D = sum_i R_i |dq_i| (scene.reach_factors), a table-carried obstacle at most |d yaw| times its radius about the table
axis. Any configuration of the piece is then within D/2 of a or b, so the pair is proven clear on the whole piece when
its certified distance lower bound (exactdist: a GJK direction checked in rationals) exceeds clearance + D/2 at both
ends. Else the piece is halved, at most HALVINGS times.

The resolution rule (owner's orchestrator decision 2026-12-06). RES = program.READBACK_FK_MM (0.01 mm), the
resolution the posted positions are held to by the post gate's Cartesian read-back:
  - a gap below the pair's required clearance c by more than RES refuses the post: CONTACT when exactdist proves the
    distance under max(c - RES, 0) at an end or the middle of a piece (for c <= RES: the bodies touch or overlap);
  - a gap within RES of c is a NEAR pass: the piece is proven no nearer than c - RES (and, for c - RES <= 0, both ends
    proven apart, so any overlap between them is shallower than RES). It is a WARNING in the checker's report and in
    the posted header, never a silent pass (e.g. a 0.1 um graze of a pair with clearance 0);
  - a piece neither proven clear, NEAR nor CONTACT after HALVINGS is UNDECIDED: refused (fail closed).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import exactdist as X
from .scene import Body, Scene

STEP_MM = 5.0
STEP_DEG = 2.0
JOINT_STEP_DEG = 2.0         # a joint move is first cut into pieces of at most this on every axis
JUMP_DEG = 10.0
HALVINGS = 10
NEAR_DEPTH = 6               # from this depth on a piece proven within the read-back tolerance is a near pass
LIN_DEV_M = 1e-4             # a linear move's joint-line midpoint may leave the straight line by at most this (m)


class Config:
    """One configuration: joints q (rad), table angle yaw (rad), and its cached body poses and bounds."""
    __slots__ = ("q", "yaw", "tf", "lb")

    def __init__(self, q, yaw: float):
        self.q = np.asarray(q, float)
        self.yaw = float(yaw)
        self.tf = None
        self.lb: Dict[tuple, float] = {}


def interp(a: Config, b: Config, t: float = 0.5) -> Config:
    return Config(a.q + (b.q - a.q) * t, a.yaw + (b.yaw - a.yaw) * t)


def _rot_angle(R) -> float:
    c = (float(np.trace(R)) - 1.0) / 2.0
    s = 0.5 * float(np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]))
    return math.atan2(s, c)


def _slerp_pose(A, B, t: float) -> np.ndarray:
    """The pose at fraction t of the straight line from A to B with uniform turn (own Rodrigues form)."""
    R = A[:3, :3].T @ B[:3, :3]
    ang = _rot_angle(R)
    T = np.eye(4)
    T[:3, 3] = A[:3, 3] + (B[:3, 3] - A[:3, 3]) * t
    if ang < 1e-12:
        T[:3, :3] = A[:3, :3]
        return T
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = float(np.linalg.norm(w))
    if n < 1e-12:                                    # a half turn: the axis from the symmetric part
        S = (R + np.eye(3)) / 2.0
        k = S[:, int(np.argmax(np.diag(S)))]
        k = k / np.linalg.norm(k)
    else:
        k = w / n
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = ang * t
    T[:3, :3] = A[:3, :3] @ (np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K))
    return T


def linear_path(robot, qa, qb, tcp) -> Optional[np.ndarray]:
    """Joints along the straight TCP line from FK(qa) to FK(qb) under `tcp` (rows, first qa, last qb), or None when
    it does not solve, jumps, or does not end at qb."""
    keep = robot.tcp_offset
    robot.tcp_offset = np.asarray(tcp, float)
    try:
        A, B = robot.tcp(qa), robot.tcp(qb)
        d = float(np.linalg.norm(B[:3, 3] - A[:3, 3])) * 1000.0
        phi = math.degrees(_rot_angle(A[:3, :3].T @ B[:3, :3]))
        n = max(1, int(math.ceil(max(d / STEP_MM, phi / STEP_DEG))))
        Q = [np.asarray(qa, float)]
        for k in range(1, n):
            q, ok = robot.solve_pose(_slerp_pose(A, B, k / n), Q[-1])
            q = np.asarray(q, float)
            if not ok or float(np.max(np.abs(q - Q[-1]))) > math.radians(JUMP_DEG):
                return None
            Q.append(q)
        if float(np.max(np.abs(np.asarray(qb, float) - Q[-1]))) > math.radians(JUMP_DEG):
            return None
        Q.append(np.asarray(qb, float))
        return np.array(Q)
    finally:
        robot.tcp_offset = keep


def line_deviation(robot, qa, qb, tcp) -> float:
    """How far (m) the joint-line midpoint of qa, qb puts the TCP from the straight line's midpoint."""
    keep = robot.tcp_offset
    robot.tcp_offset = np.asarray(tcp, float)
    try:
        A, B = robot.tcp(qa), robot.tcp(qb)
        M = robot.tcp((np.asarray(qa, float) + np.asarray(qb, float)) / 2.0)
        return float(np.linalg.norm(M[:3, 3] - (A[:3, 3] + B[:3, 3]) / 2.0))
    finally:
        robot.tcp_offset = keep


# ------------------------------------------------------------------------------------------------ collision engine
class Collider:
    """Pair verdicts of a Scene with one tool in force (bodies), with the bound between configurations."""

    def __init__(self, scene: Scene, bodies: List[Body]):
        self.scene = scene
        self.bodies = bodies
        self.robot = scene.robot
        self.pairs_env = []                          # (body index, obstacle index, gap)
        for bi, b in enumerate(bodies):
            for oi, ob in enumerate(scene.obstacles):
                g = scene.gap(b, ob)
                if g is not None:
                    self.pairs_env.append((bi, oi, g))
        self.pairs_self = []                         # (tool body index, arm body index): gap 0
        for bi, b in enumerate(bodies):
            if b.kind not in ("tool", "cutting"):
                continue
            for ai, a in enumerate(bodies):
                if a.kind == "arm" and a.link not in ("tool0", "flange", "wrist_3_link", "link_6"):
                    self.pairs_self.append((bi, ai))
        self.R = np.array([scene.factor(b) for b in bodies]) if bodies else np.zeros((0, robot_dof(scene)))
        self.n_exact = 0
        self.n_configs = 0
        self.near: List[dict] = []
        # a piece still open after HALVINGS is a near pass when it is proven no nearer than gap - near_m: the post
        # gate's Cartesian read-back tolerance (program.READBACK_FK_MM), the resolution the posted positions are held to
        from lithocam.studio import program
        self.near_m = float(program.READBACK_FK_MM) / 1000.0

    # ---------------------------------------------------------------- poses
    def _world(self, c: Config):
        if c.tf is None:
            tf = self.robot.link_transforms(c.q)
            Vb = []
            for b in self.bodies:
                T = tf[b.link]
                Vo = b.outer @ T[:3, :3].T + T[:3, 3]
                Vi = Vo if b.inner is b.outer else b.inner @ T[:3, :3].T + T[:3, 3]
                Vb.append((Vo, Vi, Vo.min(0), Vo.max(0)))
            Tt = self.scene.table_T(c.yaw)
            obs = []
            for ob in self.scene.obstacles:
                if ob.on_table and abs(c.yaw) > 0.0:
                    pcs = [(o @ Tt[:3, :3].T + Tt[:3, 3], (i @ Tt[:3, :3].T + Tt[:3, 3]) if i is not o else None)
                           for o, i in ob.pieces]
                    pcs = [(o, o if i is None else i) for o, i in pcs]
                    lo = np.array([p[0].min(0) for p in pcs])
                    hi = np.array([p[0].max(0) for p in pcs])
                    obs.append((pcs, lo, hi))
                else:
                    obs.append((ob.pieces, ob.lo, ob.hi))
            c.tf = (Vb, obs)
            self.n_configs += 1
        return c.tf

    # ---------------------------------------------------------------- lower bounds
    def _lb(self, c: Config, key, A, B) -> float:
        v = c.lb.get(key)
        if v is None:
            prop = X.gjk(A, B)
            v = 0.0 if prop.overlap else X.clear_lower_bound(A, B, -prop.v)
            c.lb[key] = v
            self.n_exact += 1
        return v

    def clear_at(self, c: Config, db: np.ndarray, dt: float, slack: float = 0.0) -> Optional[tuple]:
        """None when every pair is proven farther than its gap plus the margins (body margins db, table margin dt)
        minus `slack` (with a slack the bound must still exceed 0: the ends are proven apart); else the first pair that
        is not: (kind, body, other, piece, gap, lower bound)."""
        Vb, obs = self._world(c)
        for bi, oi, g in self.pairs_env:
            ob = self.scene.obstacles[oi]
            m = g - slack + float(db[bi]) + (dt if ob.on_table else 0.0)
            if slack:
                m = max(m, 0.0)
            Vo, _, lo, hi = Vb[bi]
            pcs, plo, phi = obs[oi]
            if not len(pcs):
                continue
            near = ~X.axis_clear_boxes(lo, hi, plo, phi, m)
            if not near.any():
                continue
            blb = X.box_lower_bound(lo, hi, plo[near], phi[near])
            for k, bl in sorted(zip(np.nonzero(near)[0].tolist(), blb.tolist()), key=lambda r: r[1]):
                if bl > m:
                    continue
                lb = self._lb(c, ("e", bi, oi, k), Vo, pcs[k][0])
                if not lb > m:
                    return ("env", bi, oi, k, g, lb)
        for bi, ai in self.pairs_self:
            m = float(db[bi]) + float(db[ai]) - slack
            if slack:
                m = max(m, 0.0)
            Vo, _, lo, hi = Vb[bi]
            Ao, _, alo, ahi = Vb[ai]
            if X.axis_clear_boxes(lo, hi, alo, ahi, m):
                continue
            lb = self._lb(c, ("s", bi, ai), Vo, Ao)
            if not lb > m:
                return ("self", bi, ai, -1, 0.0, lb)
        return None

    def contact_at(self, c: Config, hint) -> Optional[dict]:
        """A pair proven nearer than its gap less RES (exactdist UNDER at max(gap - near_m, 0); module text) at c, the
        hinted pair first; None when none is proven."""
        Vb, obs = self._world(c)
        cand = []
        if hint is not None:
            cand.append(hint)
        for bi, oi, g in self.pairs_env:
            Vo, _, lo, hi = Vb[bi]
            pcs, plo, phi = obs[oi]
            if not len(pcs):
                continue
            near = np.nonzero(~X.axis_clear_boxes(lo, hi, plo, phi, g))[0]
            cand += [("env", bi, oi, int(k), g, None) for k in near]
        for bi, ai in self.pairs_self:
            cand.append(("self", bi, ai, -1, 0.0, None))
        for kind, bi, oi, k, g, _ in cand:
            Vo, Vi, _, _ = Vb[bi]
            if kind == "env":
                Po, Pi = obs[oi][0][k]
            else:
                Po, Pi = Vb[oi][0], Vb[oi][1]
            s, pb = X.decide_pair(Vo, Vi, Po, Pi, max(g - self.near_m, 0.0))
            self.n_exact += 1
            if s == X.UNDER:
                return {"kind": kind, "body": self.bodies[bi].name,
                        "other": self.scene.obstacles[oi].name if kind == "env" else self.bodies[oi].name,
                        "piece": k, "gap_mm": g * 1000.0, "dist_ub_mm": pb.ub * 1000.0}
        return None

    # ---------------------------------------------------------------- a piece of joint line
    def margins(self, a: Config, b: Config) -> Tuple[np.ndarray, float]:
        dq = np.abs(b.q - a.q)
        db = (self.R @ dq) / 2.0 if len(self.R) else np.zeros(0)
        dt = abs(b.yaw - a.yaw) * self.scene.table_reach / 2.0
        return db, dt

    def segment(self, a: Config, b: Config, halvings: int = HALVINGS, dev=None) -> Optional[dict]:
        """None when the joint line a -> b is proven clear; else {"state": "contact" | "undecided", ...}. `dev`:
        for a linear move, dev(qa, qb) = how far (m) the joint line of a piece leaves the straight TCP line; twice it
        is added to every body's margin of that piece (it shrinks with the piece)."""
        stack = [(a, b, 0)]
        first_open = None
        while stack:
            x, y, depth = stack.pop()
            db, dt = self.margins(x, y)
            if dev is not None:
                db = db + 2.0 * float(dev(x.q, y.q))
            bad = self.clear_at(x, db, dt)
            if bad is None:
                bad = self.clear_at(y, db, dt)
            if bad is None:
                continue
            if depth >= NEAR_DEPTH and self.near_m > 0 and self.clear_at(x, db, dt, self.near_m) is None and \
                    self.clear_at(y, db, dt, self.near_m) is None:
                # proven no nearer than the gap less the read-back tolerance: a near pass, reported, not a finding
                kind, bi, oi, k, g, lb = bad
                self.near.append({"body": self.bodies[bi].name,
                                  "other": self.scene.obstacles[oi].name if kind == "env" else self.bodies[oi].name,
                                  "gap_mm": g * 1000.0, "lb_mm": lb * 1000.0})
                continue
            if depth < halvings and (np.any(np.abs(y.q - x.q) > 1e-12) or abs(y.yaw - x.yaw) > 1e-12):
                m = interp(x, y)
                stack.append((m, y, depth + 1))
                stack.append((x, m, depth + 1))
                continue
            for z in (x, y, interp(x, y)):
                hit = self.contact_at(z, bad)
                if hit is not None:
                    hit.update(state="contact", q=z.q.tolist(), yaw=z.yaw)
                    return hit
            if first_open is None:          # not proven either way: go on, a later piece may prove a contact
                kind, bi, oi, k, g, lb = bad
                first_open = {"state": "undecided", "kind": kind, "body": self.bodies[bi].name,
                              "other": self.scene.obstacles[oi].name if kind == "env" else self.bodies[oi].name,
                              "piece": k, "gap_mm": g * 1000.0, "lb_mm": lb * 1000.0, "q": x.q.tolist(),
                              "yaw": x.yaw}
        return first_open


def robot_dof(scene: Scene) -> int:
    return len(scene.robot.active)


def joint_pieces(qa, qb) -> int:
    """Pieces of a joint move so that no axis turns more than JOINT_STEP_DEG in one (the first partition)."""
    d = float(np.max(np.abs(np.asarray(qb, float) - np.asarray(qa, float)))) if len(qa) else 0.0
    return max(1, int(math.ceil(math.degrees(d) / JOINT_STEP_DEG)))
