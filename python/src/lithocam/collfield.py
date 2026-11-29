# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Distance-field prefilter for the part obstacle of a Tesseract cell (docs/COLLISION.md).

Why. The part of a relief or a statue is one Tesseract link made of thousands of convex pieces
(studio.planner.relief_collision_tiles, mesh_collision_pieces). Bullet keeps the local bounding box of every convex
hull with its default 40 mm collision margin (btConvexHullShape caches the box when the points are added; Tesseract
sets the margin to 0 afterwards and the cache is not refreshed), so every piece within about 40 mm of a robot link's
box becomes a narrow-phase candidate and costs a GJK distance query. The cost of a contact test grows with the number
of pieces near the links, which on a dense relief means with the tile count (docs/COLLISION.md, measurements).

What. A conservative distance field of the union of the pieces (C++ lithocam.PartField, exact squared EDT on a
conservative voxelisation; error at most cell * sqrt(3)) and one capsule per collision element of every link that
Tesseract pairs with the part (a cylinder's own capsule, a bounding capsule for meshes and boxes). A discrete check
first asks the field: when every capsule is proven clear of the part (sphere tracing, margin MARGIN_MM), the part
cannot be in contact, and Tesseract runs on a contact manager with the part disabled (self-collision and the other
obstacles, about 0.1 ms). Otherwise the full Tesseract check runs as before. A swept check does the same with the
convex hull of each capsule at the two poses (Tesseract's cast model). The answer is therefore always Tesseract's
answer; the field only decides when the part pair can be skipped, and only when it proves clearance.

Switch: LITHOCAM_COLLISION_FIELD=0 turns the prefilter off (every check on the full Tesseract scene, as before
2026-11-16), for equivalence runs. Counters: COUNTS (bench_speed.py prints them).
"""
from __future__ import annotations

import math
import os
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence

import numpy as np

CELL_MM = 2.0          # node spacing of the field (mm); the bound loses at most CELL_MM * sqrt(3)
PAD_MM = 40.0          # grid margin around the part's bounding box (mm); farther out the box distance is used
MARGIN_MM = 1.0        # clearance a capsule must keep beyond its radius to be proven free (mm)
MAX_NODES = 48_000_000  # grid budget (192 MB of float32); the spacing grows until the grid fits
CERT_DISTANCE_MM = 20.0  # safe-ball certificates: contact distance of the no-part check that issues them (mm)
CERT_TOL_MM = 1.0        # allowance for the accuracy of Tesseract's reported distances (mm)
POSE_CACHE_MAX = 200_000  # answers kept per scene (pose_key)
CERT_BACKOFF_FAILS = 16  # after this many certificate attempts in a row that find a near pair ...
CERT_BACKOFF_POSES = 512  # ... the next poses are checked without trying (the attempt costs one more check)

# Work counters: field_builds, field_build_s (milliseconds summed), discrete_proven, discrete_fallback,
# swept_proven, swept_fallback, unprovable_links (links whose geometry has no bounding capsule).
COUNTS: Counter = Counter()

_GEO_SPHERE, _GEO_CYLINDER, _GEO_CAPSULE, _GEO_CONE, _GEO_BOX = 1, 2, 3, 4, 5
_GEO_MESHES = (7, 8, 9, 11)        # MESH, CONVEX_MESH, SDF_MESH, POLYGON_MESH: vertices bound them


def threads(n: int) -> int:
    """Worker threads of a batch of n poses: 1 below 256, else LITHOCAM_THREADS when set, else 8."""
    if n < 256:
        return 1
    try:
        return max(1, int(os.environ.get("LITHOCAM_THREADS", "8")))
    except ValueError:
        return 8


def enabled() -> bool:
    """False when LITHOCAM_COLLISION_FIELD is 0 / off / false (the old path: Tesseract on the full scene)."""
    return os.environ.get("LITHOCAM_COLLISION_FIELD", "1").strip().lower() not in ("0", "off", "false", "no")


def _core():
    from .studio.core import lc
    return lc if hasattr(lc, "build_part_field") else None


def _mat(iso) -> np.ndarray:
    return np.asarray(iso.matrix(), dtype=np.float64)


def _vertices(geom) -> np.ndarray:
    v = geom.getVertices()
    return np.asarray([np.asarray(v[i], dtype=np.float64).ravel() for i in range(len(v))]).reshape(-1, 3)


def bounding_capsule(V: np.ndarray):
    """A capsule (a, b, r) containing every point of V (so their convex hull): the segment along the principal axis
    through the centroid between the extreme projections, r the largest distance of a point to that segment."""
    V = np.asarray(V, dtype=np.float64).reshape(-1, 3)
    c = V.mean(0)
    if len(V) < 2:
        return c, c, 0.0
    w, U = np.linalg.eigh(np.cov((V - c).T) if len(V) > 2 else np.eye(3))
    d = U[:, int(np.argmax(w))]
    t = (V - c) @ d
    a, b = c + d * t.min(), c + d * t.max()
    ab = b - a
    L2 = float(ab @ ab)
    s = np.clip(((V - a) @ ab) / L2, 0.0, 1.0) if L2 > 0 else np.zeros(len(V))
    r = float(np.sqrt((((a + s[:, None] * ab) - V) ** 2).sum(1)).max())
    return a, b, r * (1 + 1e-9) + 1e-12


def cylinder_cover(z0: float, z1: float, R: float):
    """Capsules (z_a, z_b, r) along the axis covering the cylinder of radius R between z0 and z1 (z_a == z_b is a
    ball). One capsule of radius R overshoots each flat end by R (its hemispherical cap): a spindle nut 17.5 mm in
    radius then reaches 17.5 mm below its face. Here each end slab of length 2h is covered by a ball at its middle,
    radius sqrt(R^2 + h^2) (every point of the slab is within h axially and R radially of the centre), which
    overshoots the end by sqrt(R^2 + h^2) - h and the side by sqrt(R^2 + h^2) - R; h = R gives 0.41 R both. The part
    between the end slabs is the capsule of radius R (its caps stay inside the cylinder: they end R short of the
    slabs' outer faces)."""
    L = z1 - z0
    if L <= 2 * R:                                     # short: one ball over the whole length
        h = L / 2
        return [(z0 + h, z0 + h, math.hypot(R, h))]
    if L <= 4 * R:                                     # two balls over the two halves
        h = L / 4
        return [(z0 + h, z0 + h, math.hypot(R, h)), (z1 - h, z1 - h, math.hypot(R, h))]
    out = [(z0 + R, z0 + R, math.sqrt(2.0) * R), (z1 - R, z1 - R, math.sqrt(2.0) * R)]
    out.append((z0 + 2 * R, z1 - 2 * R, R))
    return out


BALL_STEP_MM = 6.0      # ball cover of a cylinder: layer half-thickness and ring half-width (mm); overshoot 0.6x
BALL_MAX = 400          # balls per cylinder at most (the step grows until the cover fits)


def cylinder_ball_cover(R: float, h: float, t: float):
    """Balls (x, y, z, rho) covering the cylinder of radius R, |z| <= h, overshooting it by about 0.6 t only.

    Layers: centres at z_i, each covering |z - z_i| <= a (a <= t). Each layer's disc is cut into annuli of half-width
    w <= t around radii r_k (the outermost ends at R, the innermost may be a disc around 0) and each annulus into n_k
    equal sectors of half-angle phi_k. A ball at (r_k, sector middle, z_i) of radius rho = sqrt(b^2 + a^2) covers its
    sector slab when b bounds the in-plane distance from the centre to the sector: that distance is convex in the
    radius and grows with the angle, so its maximum is at a corner of the sector (checked). b = 1.25 w here."""
    out = []
    nl = max(1, int(math.ceil(h / t)))
    a = h / nl
    zs = [-h + a * (2 * i + 1) for i in range(nl)]
    nr = max(1, int(math.ceil(R / (2 * t))))
    w = R / (2 * nr)
    rings = [(R - w * (2 * k + 1)) for k in range(nr)]           # mid radii, outermost first
    disc = []
    for rk in rings:
        lo, hi = max(rk - w, 0.0), rk + w
        if rk - w <= 1e-12:                                       # innermost: a disc around the axis
            disc.append((0.0, 0.0, hi))
            continue
        b = 1.25 * w
        # largest half-angle phi with both outer and inner sector corners within b of (rk, 0)
        def ok(phi):
            return all(rr * rr + rk * rk - 2 * rr * rk * math.cos(phi) <= b * b + 1e-12 for rr in (lo, hi))
        p0, p1 = 0.0, math.pi
        for _ in range(60):
            pm = 0.5 * (p0 + p1)
            p0, p1 = (pm, p1) if ok(pm) else (p0, pm)
        n = max(1, int(math.ceil(math.pi / p0)))
        phi = math.pi / n
        assert ok(phi)
        disc += [(rk * math.cos(2 * phi * i), rk * math.sin(2 * phi * i), b) for i in range(n)]
    for z in zs:
        out += [(x, y, z, math.hypot(bb, a)) for x, y, bb in disc]
    return out


def element_capsules(geom, origin: np.ndarray):
    """Capsules [(a, b, r)] in the link frame (metres) whose union contains a collision element, or None for an
    unsupported type."""
    t = int(geom.getType())
    O = np.asarray(origin, dtype=np.float64)

    def pt(z):
        return (O @ np.array([0.0, 0.0, z, 1.0]))[:3]
    if t == _GEO_SPHERE:
        return [(O[:3, 3].copy(), O[:3, 3].copy(), float(geom.getRadius()))]
    if t == _GEO_CAPSULE:
        h = float(geom.getLength()) / 2
        return [(pt(-h), pt(h), float(geom.getRadius()))]
    if t in (_GEO_CYLINDER, _GEO_CONE):                # a cone lies inside the cylinder of its base radius
        h, R = float(geom.getLength()) / 2, float(geom.getRadius())
        step = max(BALL_STEP_MM / 1000.0, R / 5)       # a wide body gets coarser balls (fewer lookups)
        for _ in range(40):                            # balls hugging the cylinder (overshoot about 0.6 step)
            balls = cylinder_ball_cover(R, h, step)
            if len(balls) <= BALL_MAX:
                return [((O @ np.array([x, y, z, 1.0]))[:3],) * 2 + (rho,) for x, y, z, rho in balls]
            step *= 1.25
        return [(pt(za), pt(zb), r) for za, zb, r in cylinder_cover(-h, h, R)]
    if t == _GEO_BOX:
        h = np.array([geom.getX(), geom.getY(), geom.getZ()], dtype=np.float64) / 2
        k = int(np.argmax(h))
        e = np.zeros(3)
        e[k] = h[k]
        others = [h[i] for i in range(3) if i != k]
        a, b = (O @ np.r_[-e, 1.0])[:3], (O @ np.r_[e, 1.0])[:3]
        return [(a, b, float(math.hypot(*others)))]
    if t in _GEO_MESHES:
        V = _vertices(geom)
        if not len(V):
            return None
        V = V @ O[:3, :3].T + O[:3, 3]
        return [bounding_capsule(V)]
    return None


class PartFieldPrefilter:
    """The prefilter of one robot.Cell and its part link (see the module docstring). Built lazily; prepare() is
    called again whenever the cell's contact managers were rebuilt (scene change)."""

    def __init__(self, cell, part_link: str = "part", cell_mm: float = CELL_MM, pad_mm: float = PAD_MM,
                 margin_mm: float = MARGIN_MM):
        self.cell = cell
        self.part = part_link
        self.cell_mm, self.pad_mm, self.margin_mm = float(cell_mm), float(pad_mm), float(margin_mm)
        self.field = None
        self.info: Dict = {}
        self._for = None              # the cell manager the link set and no-part managers belong to
        self.links: List[str] = []
        self.caps = np.zeros((0, 8))
        self.ok = False               # every relevant link has a bounding capsule
        self.mgr = None               # discrete manager with the part disabled
        self.cmgr = None              # continuous manager with the part disabled
        self.cmgr_cert = None         # discrete manager without the part, contact distance CERT_DISTANCE_MM
        self.cache: Dict[bytes, bool] = {}   # answers per pose modulo 2 pi (see pose_key)
        self.reach = None             # per arm joint: bound of the distance of any moving body point from its axis
        self.tree = None              # joint tree for batched link frames (lc.tree_fk), or None

    # ------------------------------------------------------------------ build
    def build(self):
        lc = _core()
        if lc is None:
            raise RuntimeError("the C++ core has no build_part_field (rebuild bindings/)")
        t0 = time.perf_counter()
        lk = self.cell.env.getLink(self.part)
        Vs, Fs = [], []
        for k in range(len(lk.collision)):
            c = lk.collision[k]
            g = c.geometry
            if int(g.getType()) not in (8,):          # convex pieces only (a triangle mesh part is not covered)
                raise ValueError("part link {} has a non-convex collision element (type {})".format(
                    self.part, int(g.getType())))
            O = _mat(c.origin)
            V = _vertices(g) @ O[:3, :3].T + O[:3, 3]
            Vs.append(V * 1000.0)
            Fs.append(np.asarray(g.getFaces(), dtype=np.int32).ravel())
        vo = np.concatenate([[0], np.cumsum([len(v) for v in Vs])]).astype(np.int64)
        fo = np.concatenate([[0], np.cumsum([len(f) for f in Fs])]).astype(np.int64)
        V = np.ascontiguousarray(np.vstack(Vs) if Vs else np.zeros((0, 3)))
        F = np.ascontiguousarray(np.concatenate(Fs) if Fs else np.zeros(0, np.int32), dtype=np.int32)
        self.field = lc.build_part_field(V, vo, F, fo, self.cell_mm, self.pad_mm, 1e-3, MAX_NODES, threads(10 ** 6))
        dt = time.perf_counter() - t0
        COUNTS["field_builds"] += 1
        COUNTS["field_build_ms"] += int(round(dt * 1000))
        self.info = {"pieces": int(self.field.pieces), "cell_mm": float(self.field.cell),
                     "shape": tuple(self.field.shape), "marked": int(self.field.marked),
                     "error_bound_mm": float(self.field.error_bound()), "margin_mm": self.margin_mm,
                     "mbytes": round(self.field.nbytes / 2 ** 20, 1), "build_s": round(dt, 3)}

    # ---------------------------------------------------------------- prepare
    def prepare(self, margin: float = 0.0):
        """Links that Tesseract pairs with the part, their capsules, and the managers without the part."""
        from tesseract_robotics.tesseract_common import CollisionMarginData
        if self.field is None:
            self.build()
        env = self.cell.env
        active = [str(n) for n in env.getActiveLinkNames()]
        part_active = self.part in active
        acm = env.getAllowedCollisionMatrix()
        links, caps, ok = [], [], True
        for name in [str(n) for n in env.getLinkNames()]:
            if name == self.part or not bool(env.getLinkCollisionEnabled(name)):
                continue
            lk = env.getLink(name)
            if not len(lk.collision):
                continue
            if not (part_active or name in active) or acm.isCollisionAllowed(name, self.part):
                continue
            li = len(links)
            links.append(name)
            # a body clearance against the part (robot.Cell.part_extra_mm): the capsules grow by it, so a proof
            # keeps that gap (the pair margin Tesseract uses when the proof fails is the same gap)
            pe = getattr(self.cell, "part_extra_mm", None)
            extra = float(pe(name)) if callable(pe) else 0.0
            for k in range(len(lk.collision)):
                c = lk.collision[k]
                cover = element_capsules(c.geometry, _mat(c.origin))
                if cover is None:
                    ok = False
                    COUNTS["unprovable_links"] += 1
                    continue
                for a, b, r in cover:
                    caps.append([li, *(np.asarray(a) * 1000.0), *(np.asarray(b) * 1000.0), r * 1000.0 + extra])
        self.links = links
        self.caps = np.ascontiguousarray(np.asarray(caps, dtype=np.float64).reshape(-1, 8))
        self.ok = ok
        self.margin = float(margin)
        names = env.getActiveLinkNames()
        m = env.getDiscreteContactManager()
        m.setActiveCollisionObjects(names)
        m.setCollisionMarginData(self.cell.margin_data(margin))
        m.disableCollisionObject(self.part)
        self.mgr = m
        self.cmgr = None
        self.cmgr_cert = None
        self.cache = {}
        self.reach = self._reach_bounds(active)
        self.tree = self._build_tree()
        self._for = self.cell._mgr

    # ------------------------------------------------- batched link frames (SP2)
    def _build_tree(self) -> Optional[dict]:
        """The joint tree from the world to the capsule links and the part (Tesseract scene graph), for lc.tree_fk:
        link frames of many poses in one C++ call, in the part frame, mm, in the (n, links, 3, 4) layout
        field_check_poses takes. Used only when the part does not move with a joint (its frame is then fixed) and the
        tree reproduces Tesseract's own link transforms at test poses within 1e-9 m; None otherwise (the per-pose
        Tesseract states are used, as before). LITHOCAM_TREE_FK=0 turns it off."""
        if os.environ.get("LITHOCAM_TREE_FK", "1").strip().lower() in ("0", "off", "false", "no"):
            return None
        lc = _core()
        if lc is None or not hasattr(lc, "tree_fk") or not self.links:
            return None
        from tesseract_robotics.tesseract_scene_graph import (JointType_CONTINUOUS, JointType_FIXED,
                                                              JointType_PRISMATIC, JointType_REVOLUTE)
        env, cell = self.cell.env, self.cell
        try:
            sg = env.getSceneGraph()
            jn = list(cell.joint_names) + list(cell.ext_joints or [])
            index, parent, typ, qi, org, axs, moves = {}, [], [], [], [], [], {}

            def add(name):
                if name in index:
                    return index[name]
                inb = sg.getInboundJoints(name)
                if not len(inb):
                    p, t, q, O, a, mv = -1, 0, -1, np.eye(4), np.array([0.0, 0.0, 1.0]), False
                else:
                    j = inb[0]
                    if getattr(j, "mimic", None) is not None:
                        raise ValueError("mimic joint")
                    p = add(str(j.parent_link_name))
                    O = _mat(j.parent_to_joint_origin_transform)
                    a = np.asarray([float(np.asarray(v).ravel()[0]) for v in j.axis] if len(j.axis) == 3
                                   else np.asarray(j.axis, float).ravel(), dtype=np.float64)
                    jt = int(j.type)
                    mv = moves[parent_name(p)]
                    if jt == int(JointType_FIXED):
                        t, q = 0, -1
                    elif jt in (int(JointType_REVOLUTE), int(JointType_CONTINUOUS), int(JointType_PRISMATIC)):
                        nm = str(j.getName())
                        if nm not in jn:
                            raise ValueError("joint {} is not driven by the cell".format(nm))
                        t, q, mv = (2 if jt == int(JointType_PRISMATIC) else 1), jn.index(nm), True
                        a = a / np.linalg.norm(a)
                    else:
                        raise ValueError("joint type {}".format(jt))
                k = len(parent)
                parent.append(p)
                typ.append(t)
                qi.append(q)
                org.append(np.asarray(O, dtype=np.float64)[:3, :4])
                axs.append(a)
                index[name] = k
                names.append(name)
                moves[name] = mv
                return k
            names: List[str] = []

            def parent_name(p):
                return names[p]
            out = [add(n) for n in self.links]
            pk = add(self.part)
            if moves[self.part]:
                return None                                  # the part turns with a joint (E1): per-pose frames
            T = dict(parent=np.asarray(parent, np.int32), type=np.asarray(typ, np.int32),
                     qi=np.asarray(qi, np.int32), origin=np.ascontiguousarray(np.asarray(org, np.float64)),
                     axis=np.ascontiguousarray(np.asarray(axs, np.float64)), out=np.asarray(out, np.int32),
                     dof=len(jn), n_arm=len(cell.joint_names))
            P = np.asarray(lc.tree_fk(T["parent"], T["type"], T["qi"], T["origin"], T["axis"],
                                      np.zeros((1, len(jn))), np.asarray([pk], np.int32), None, 1.0, 1))[0, 0]
            T["frame"] = np.ascontiguousarray(P)
            # self-check against Tesseract's states at a few poses (restores nothing: states are per call)
            rng = np.random.default_rng(3)
            lim = np.asarray(cell.limits, float)
            ext0 = np.asarray(cell.ext_values, float) if cell.ext_joints else np.zeros(0)
            for _ in range(3):
                q = lim[:, 0] + rng.random(len(lim)) * (lim[:, 1] - lim[:, 0])
                qq = np.concatenate([q, ext0])
                X = np.asarray(lc.tree_fk(T["parent"], T["type"], T["qi"], T["origin"], T["axis"], qq[None],
                                          T["out"], T["frame"], 1000.0, 1))
                if cell.ext_joints:
                    cell._solver.setState(cell.joint_names + cell.ext_joints, qq)
                else:
                    cell._solver.setState(cell.joint_names, q)
                ref = self._transforms(cell._solver.getState())
                if not np.all(np.isfinite(X)) or float(np.max(np.abs(X - ref))) > 1e-6:      # mm: 1e-9 m
                    COUNTS["tree_fk_mismatch"] += 1
                    return None
            return T
        except Exception:  # noqa: BLE001 - no tree, the per-pose states are used
            COUNTS["tree_fk_unavailable"] += 1
            return None

    def transforms_q(self, Q: np.ndarray, E: Optional[np.ndarray] = None) -> np.ndarray:
        """(n, links, 3, 4) link frames in the part frame, mm, of joint rows Q (n, arm dof) and external-axis rows E
        (n, ext) or None (the cell's present values), in one C++ call (self.tree must be set)."""
        T = self.tree
        Q = np.asarray(Q, dtype=np.float64).reshape(-1, T["n_arm"])
        if T["dof"] > T["n_arm"]:
            e = np.asarray(self.cell.ext_values, float) if E is None else np.asarray(E, float)
            Q = np.hstack([Q, np.broadcast_to(e.reshape(-1, T["dof"] - T["n_arm"]), (len(Q), T["dof"] - T["n_arm"]))])
        from .studio.core import lc
        return np.asarray(lc.tree_fk(T["parent"], T["type"], T["qi"], T["origin"], T["axis"],
                                     np.ascontiguousarray(Q), T["out"], T["frame"], 1000.0, threads(len(Q))))

    def proofs_q(self, Q: np.ndarray, E: Optional[np.ndarray] = None, clearance: bool = False):
        """Field proofs of joint rows (field_check_poses on transforms_q): mask (n,) bool, and with `clearance`
        also the certified clearance (n,) (mm). Same contract as proven_many / proven_clear."""
        n = len(Q)
        if not self.ok:
            return (np.zeros(n, bool), np.full(n, -math.inf)) if clearance else np.zeros(n, bool)
        if not len(self.caps):
            return (np.ones(n, bool), np.full(n, math.inf)) if clearance else np.ones(n, bool)
        from .studio.core import lc
        X = self.transforms_q(Q, E)
        r = lc.field_check_poses(self.field, self.caps, X, self.margin_mm + 1000.0 * self.margin, threads(n),
                                 bool(clearance))
        if clearance:
            return np.asarray(r[0]).astype(bool), np.asarray(r[1])
        return np.asarray(r).astype(bool)

    def _reach_bounds(self, active) -> Optional[np.ndarray]:
        """R_j (mm) per arm joint j: no point of any moving collision body is farther than R_j from joint j's axis,
        in every configuration. The axis passes through the origin of the joint's child frame; a body on link L
        below that joint lies within (sum of the joint-origin offsets on the path down to L) + (its capsule cover's
        reach from L's origin). A joint move dq_j then moves every body point by at most |dq_j| R_j, and a joint
        step dq by at most sum_j |dq_j| R_j (the joint-space displacement bound used by Schwarzer, Saha and
        Latombe 2005 for revolute chains). None when a joint is not revolute or a body has no cover."""
        env = self.cell.env
        try:
            sg = env.getSceneGraph()
            arm_child = []
            for jn in self.cell.joint_names:
                j = env.getJoint(jn)
                if int(j.type) not in (1, 2):                  # REVOLUTE, CONTINUOUS
                    return None
                arm_child.append(str(j.child_link_name))
            ext = {}
            for name in active:
                if name == self.part or not bool(env.getLinkCollisionEnabled(name)):
                    continue
                lk = env.getLink(name)
                if not len(lk.collision):
                    continue
                e = 0.0
                for k in range(len(lk.collision)):
                    cov = element_capsules(lk.collision[k].geometry, _mat(lk.collision[k].origin))
                    if cov is None:
                        return None
                    for a, b, r in cov:
                        e = max(e, float(np.linalg.norm(a)) + r, float(np.linalg.norm(b)) + r)
                ext[name] = e * 1000.0
            R = np.zeros(len(arm_child))
            for name, e in ext.items():
                # walk up from the body's link, summing joint-origin offsets, until each arm joint's child
                path, cur, guard = 0.0, name, 0
                while guard < 200:
                    guard += 1
                    for ji, c in enumerate(arm_child):
                        if c == cur:
                            R[ji] = max(R[ji], path + e)
                    inb = sg.getInboundJoints(cur)
                    if not len(inb):
                        break
                    jj = inb[0]
                    path += 1000.0 * float(np.linalg.norm(_mat(jj.parent_to_joint_origin_transform)[:3, 3]))
                    cur = str(jj.parent_link_name)
            return R
        except Exception:  # noqa: BLE001 - no bound, no certificates
            return None

    # ----------------------------------------------------------- pose cache
    @staticmethod
    def pose_key(q, ext=None) -> bytes:
        """Revolute joints repeat every 2 pi: q and its wrap variants (the ladder keeps up to two per IK branch) put
        every link at the same place, so they share one answer. The key is q wrapped to [-pi, pi) and rounded to
        1e-12 rad (3 pm at 3 m reach)."""
        w = np.round(np.remainder(np.asarray(q, dtype=np.float64) + math.pi, 2 * math.pi) - math.pi, 12)
        if ext is not None:
            e = np.round(np.remainder(np.asarray(ext, dtype=np.float64) + math.pi, 2 * math.pi) - math.pi, 12)
            return w.tobytes() + b"|" + e.tobytes()
        return w.tobytes()

    def remember(self, key: bytes, hit: bool):
        if len(self.cache) >= POSE_CACHE_MAX:
            self.cache.clear()
        self.cache[key] = bool(hit)

    # --------------------------------------------------- safe-ball sequence
    def cert_manager(self):
        if self.cmgr_cert is None:
            from tesseract_robotics.tesseract_common import CollisionMarginData
            env = self.cell.env
            m = env.getDiscreteContactManager()
            m.setActiveCollisionObjects(env.getActiveLinkNames())
            m.setCollisionMarginData(self.cell.margin_data(CERT_DISTANCE_MM / 1000.0))
            m.disableCollisionObject(self.part)
            self.cmgr_cert = m
        return self.cmgr_cert

    def _nearest_mm(self, state) -> float:
        """The smallest distance (mm) Tesseract reports between any pair except the part pairs, when it is below
        CERT_DISTANCE_MM; CERT_DISTANCE_MM when no pair is that close (pairs farther are not reported)."""
        from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                            ContactTestType_ALL)
        m = self.cert_manager()
        m.setCollisionObjectsTransform(state.link_transforms)
        res = ContactResultMap()
        m.contactTest(res, ContactRequest(ContactTestType_ALL))
        vec = ContactResultVector()
        res.flattenMoveResults(vec)
        d = CERT_DISTANCE_MM
        for k in range(len(vec)):
            d = min(d, 1000.0 * float(vec[k].distance))
        return d

    def proven_clear(self, state):
        """(proven, certified part clearance in mm: min over the link capsules of distance - radius)."""
        if not self.ok:
            return False, -math.inf
        if not len(self.caps):
            return True, math.inf
        from .studio.core import lc
        m, c = lc.field_check_poses(self.field, self.caps, self._transforms(state),
                                    self.margin_mm + 1000.0 * self.margin, 1, True)
        return bool(m[0]), float(c[0])

    def check_sequence(self, Q: np.ndarray, margin: float, out: np.ndarray) -> np.ndarray:
        """Cell.in_collision of the rows of Q in order, with safe-ball certificates (Zaragoza Chichell et al. 2024,
        Prop. 1, applied to whole bodies; docs/COLLISION.md). A free pose q_c whose part clearance c_p is certified
        by the field and whose nearest other pair is d apart (Tesseract with contact distance CERT_DISTANCE_MM; d is
        that distance when no pair is closer) certifies every later pose q with
        sum_j |q_j - q_c,j| R_j < min(c_p - m, (d - tol - m) / 2): every body point moved less than that, so no
        distance fell below the contact margin m. Those poses are free without a check. The certificate is dropped
        at the first pose outside it."""
        from .robot import COUNTS as RC
        cell = self.cell
        cq, cr = None, -1.0
        m_mm = 1000.0 * margin
        fails, cool = 0, 0          # back-off: certificates that keep failing (a pair always near) are not tried
        # SP2: the field proofs of all rows in one C++ call (batched link frames, no per-pose Python transforms);
        # the Tesseract checks below still need each pose's state
        pre = self.proofs_q(Q, None, True) if self.tree is not None else None
        for i in range(len(Q)):
            q = Q[i]
            if cq is not None and float(np.abs(q - cq) @ self.reach) < cr:
                COUNTS["certified_skips"] += 1
                out[i] = False
                continue
            key = self.pose_key(q)
            hit = self.cache.get(key)
            if hit is not None:
                COUNTS["pose_cache_hits"] += 1
                out[i] = hit
                continue
            cell._solver.setState(cell.joint_names, q)
            st = cell._solver.getState()
            RC["collision_queries"] += 1
            if cool > 0:
                cool -= 1
            if pre is not None:
                COUNTS["tree_proofs"] += 1
                ok, clear = bool(pre[0][i]), float(pre[1][i])
            else:
                ok, clear = self.proven_clear(st)
            cq = None
            if ok:
                COUNTS["discrete_proven"] += 1
                d_min = self._nearest_mm(st) if cool == 0 else -math.inf
                if d_min > CERT_TOL_MM + m_mm:    # every other pair is at least d_min apart: free, and certified
                    hit = False
                    COUNTS["certificates"] += 1
                    fails = 0
                    cq, cr = q.copy(), min(clear - m_mm, (d_min - CERT_TOL_MM - m_mm) / 2) - 1e-3
                else:
                    if cool == 0:
                        COUNTS["cert_near_pairs"] += 1
                        fails += 1
                        if fails >= CERT_BACKOFF_FAILS:
                            cool, fails = CERT_BACKOFF_POSES, 0
                    hit = cell._contact(self.mgr, st)
            else:
                COUNTS["discrete_fallback"] += 1
                hit = cell._contact(cell._mgr, st)
            out[i] = hit
            self.remember(key, hit)
        return out

    def continuous(self):
        """The continuous manager without the part (built on first use)."""
        if self.cmgr is None:
            from tesseract_robotics.tesseract_common import CollisionMarginData
            env = self.cell.env
            m = env.getContinuousContactManager()
            m.setActiveCollisionObjects(env.getActiveLinkNames())
            m.setCollisionMarginData(self.cell.margin_data(self.margin))
            m.disableCollisionObject(self.part)
            self.cmgr = m
        return self.cmgr

    def current(self, margin: float = 0.0) -> bool:
        """Ready for the cell's present scene (prepares again after a scene change)."""
        if self._for is not self.cell._mgr or self.cell._mgr is None or getattr(self, "margin", None) != margin:
            self.prepare(margin)
        return self.ok

    # ----------------------------------------------------------------- checks
    def _transforms(self, state) -> np.ndarray:
        """(1, links, 3, 4) link frames in the part frame, mm."""
        lt = state.link_transforms                 # the binding copies the whole map on each attribute access
        P = _mat(lt[self.part])
        Rt = P[:3, :3].T                             # rigid inverse of the part frame
        T = np.stack([_mat(lt[n]) for n in self.links]) if self.links else np.zeros((0, 4, 4))
        X = np.empty((1, len(self.links), 3, 4))
        X[0, :, :, :3] = Rt @ T[:, :3, :3]
        X[0, :, :, 3] = ((T[:, :3, 3] - P[:3, 3]) @ Rt.T) * 1000.0
        return X

    def proven(self, state) -> bool:
        """True when every capsule is clear of the part at this state (then the part cannot be in contact)."""
        if not self.ok:
            return False
        if not len(self.caps):
            return True
        from .studio.core import lc
        out = lc.field_check_poses(self.field, self.caps, self._transforms(state),
                                   self.margin_mm + 1000.0 * self.margin, 1)
        return bool(out[0])

    def proven_swept(self, sa, sb) -> bool:
        """True when the convex hull of every capsule at the two states (Tesseract's cast model) is clear."""
        if not self.ok:
            return False
        if not len(self.caps):
            return True
        from .studio.core import lc
        out = lc.field_check_swept(self.field, self.caps, self._transforms(sa), self._transforms(sb),
                                   self.margin_mm + 1000.0 * self.margin, 1)
        return bool(out[0])

    def proven_many(self, states: Sequence) -> np.ndarray:
        """Batch form of proven() (one C++ call, threads)."""
        if not self.ok:
            return np.zeros(len(states), bool)
        from .studio.core import lc
        X = np.ascontiguousarray(np.concatenate([self._transforms(s) for s in states])) if len(states) else \
            np.zeros((0, len(self.links), 3, 4))
        return lc.field_check_poses(self.field, self.caps, X, self.margin_mm + 1000.0 * self.margin,
                                    threads(len(X))).astype(bool)


def attach(cell, part_link: str = "part") -> Optional[PartFieldPrefilter]:
    """Give a robot.Cell a prefilter for its convex-piece part link (cell.part_field), when enabled and the core
    has the field. Returns it (None when off or unavailable)."""
    if not enabled() or _core() is None:
        cell.part_field = None
        return None
    cell.part_field = PartFieldPrefilter(cell, part_link)
    return cell.part_field
