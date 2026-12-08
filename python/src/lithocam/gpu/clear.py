# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""GPU clear pre-filter for the batched contact checks of a Tesseract cell (robot.Cell.in_collision_many).

The rule (owner, 2026-12-03). By default the GPU may only CLEAR a sample and Bullet decides every contact: a sample is
cleared when, for every checked robot-or-tool body against every world link, the GJK lower bound of the distance
minus that pair's clearance is over PREFILTER_MARGIN_MM. Every other sample (any pair not clearly clear, a stalled
GJK, a non-finite value, a full candidate buffer, a scene the mirror cannot reproduce) goes to Bullet unchanged.

What a cleared sample still gets from Bullet. The GPU covers the pairs (robot or tool body, world link). Self
collision and every other pair stay Bullet's: a cleared sample runs through a second contact manager of the same
cell with the world links disabled (self_manager), the way collfield's manager runs without the part. The stone
guard is not part of the cell and is untouched.

Bullet-free steps (owner, 2026-12-03; each verified against Bullet, docs/GPU.md).
Step 1, LITHOCAM_GPU_SELF=1: the checked robot-robot pairs (the cell's allowed-collision matrix, the pair margins)
are mirrored too (SceneMirror.self_problem) and cleared by the same rule, so a sample cleared on the world and the
self pairs needs no Bullet check at all. A sample not cleared on its self pairs goes to Bullet as before.
Step 2, LITHOCAM_GPU_CONTACT=1: a sample is a GPU contact when some checked pair is certainly under its clearance by
more than the margin m (UB - clearance < -m): UB is the GJK upper bound of a separated pair, and -depth_LB of an
overlapping pair, where depth_LB is the EPA lower bound of the penetration depth (convexdist). Everything inside the
band |d - clearance| <= m, every stall, every non-finite value and every EPA that built no bracket goes to Bullet.
Both switches need LITHOCAM_GPU_CLEAR=1.

The scene mirror (SceneMirror) is built from the cell's own environment, not from a copy of its inputs: the same
convex pieces (hulls, cylinders, boxes), the same link transforms (a numpy tree of the scene graph, checked against
Tesseract's own transforms at random poses before use), the same cutter bodies (set_cutter changes the environment,
and the mirror is rebuilt when the cell's contact manager is), the same allowed-collision matrix, the same pair
clearances (cell.margin_data), the same table angle (E1 joint). It refuses, and every sample goes to Bullet, when it
meets anything it cannot reproduce: a geometry that is not a convex hull, cylinder or box; a joint it cannot
drive; a world pair Bullet would check between two world links; a transform that differs from Tesseract's.

Spot check. A deterministic share of the samples with a GPU verdict (SPOT_SHARE, labelled, from a hash of the pose) is
also checked by Bullet on the full scene. One disagreement (Bullet finds a contact the GPU cleared, or none on a
sample the GPU called a contact) switches every GPU verdict off for the rest of the run and records the typed
diagnostic GPU_CLEAR_DISAGREE (docs/ERRORS.md).

Switches: LITHOCAM_GPU_CLEAR=1 turns it on (default off); LITHOCAM_FORCE_CPU=1 forces it off. Tuning:
LITHOCAM_GPU_CLEAR_SPOT (share, default 0.01), LITHOCAM_GPU_CLEAR_MIN_BATCH (default 16: below it a launch costs more
than Bullet), LITHOCAM_GPU_CLEAR_PROCS (processes that may use the GPU, default 4), LITHOCAM_GPU_CLEAR_RESERVE_MB
(GPU memory kept free, default 1500).

Worker processes (LITHOCAM_WORKERS > 1). Each process is one CUDA context (about 0.4 GB with Warp) plus this
module's tables and candidate buffer (device_bytes). On an 8 GB card a process takes a slot (a locked file in the
temp folder, released when the process dies) while fewer than LITHOCAM_GPU_CLEAR_PROCS hold one and the free GPU
memory stays over LITHOCAM_GPU_CLEAR_RESERVE_MB after its tables. A process that gets no slot, or any CUDA error,
runs Bullet alone: no crash, same answers. See docs/GPU.md.

GPU service (LITHOCAM_GPU_SERVICE=1, lithocam.gpu.service). The kernels run in one service process for every worker:
the worker keeps the mirror, the poses, the verdict codes, the spot check and Bullet, and never opens a CUDA context
(no slot, no memory check here; the service checks memory per scene). Any service failure sends the batch to Bullet
and switches this filter off for the run, as a GPU error does; a scene the service refuses goes to Bullet.
"""
from __future__ import annotations

import math
import os
import tempfile
import time
import zlib
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import available, forced_cpu, warp
from . import convexdist as CD
from .convexdist import PREFILTER_MARGIN_MM

ENV_SWITCH = "LITHOCAM_GPU_CLEAR"
ENV_SELF = "LITHOCAM_GPU_SELF"
ENV_CONTACT = "LITHOCAM_GPU_CONTACT"
V_BULLET, V_WORLD, V_CLEAR, V_CONTACT = 0, 1, 2, 3      # verdicts: Bullet decides / world pairs clear (Bullet checks
#                                                          the self pairs) / every pair clear / a certain contact
DISAGREE = {"code": "GPU_CLEAR_DISAGREE", "severity": "error"}     # the typed diagnostic (docs/ERRORS.md section 4)
DISAGREE_CODE = DISAGREE["code"]
INCONSISTENT = {"code": "GPU_VERDICT_INCONSISTENT", "severity": "error"}
SPOT_SHARE = 0.01          # share of the cleared samples that Bullet also checks (labelled; LITHOCAM_GPU_CLEAR_SPOT)
MIN_BATCH = 16             # fewer samples than this go to Bullet (LITHOCAM_GPU_CLEAR_MIN_BATCH)
MAX_PROCS = 4              # processes that may use the GPU at once (LITHOCAM_GPU_CLEAR_PROCS)
RESERVE_MB = 1500.0        # GPU memory left free for the desktop and other jobs (LITHOCAM_GPU_CLEAR_RESERVE_MB)
FK_CHECK_M = 1e-8          # the mirror's link transforms must match Tesseract's within this (m, and rotation entries)
SPOT_SALT = b"lithocam-gpu-clear-spot-1"

# Work counters: cleared, to_bullet (rows Bullet decides without a GPU clear), spot_checked, disagree, gpu_calls,
# gpu_rows, gpu_ms, self_checks, refused (a call served by Bullet because the mirror refused), small_batches,
# no_slot, errors, mirror_builds, mirror_build_ms.
COUNTS: Counter = Counter()
ISSUES: List[dict] = []
_GEO_CYLINDER, _GEO_BOX, _GEO_CONVEX = 2, 5, 8


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


def _on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def enabled() -> bool:
    """LITHOCAM_GPU_CLEAR is on (1, true, yes, on) and the CPU is not forced."""
    if forced_cpu():
        return False
    return _on(ENV_SWITCH)


def self_enabled() -> bool:
    """LITHOCAM_GPU_SELF is on as well (it needs the clear pre-filter): the GPU clears the robot-robot pairs too."""
    return enabled() and _on(ENV_SELF)


def contact_enabled() -> bool:
    """LITHOCAM_GPU_CONTACT is on as well (it needs the clear pre-filter): the GPU reports certain contacts."""
    return enabled() and _on(ENV_CONTACT)


class CannotMirror(Exception):
    """The cell has something the mirror cannot reproduce: Bullet keeps every sample."""


def _mat(iso) -> np.ndarray:
    return np.asarray(iso.matrix(), dtype=np.float64)


def _vertices(geom) -> np.ndarray:
    v = geom.getVertices()
    return np.asarray([np.asarray(v[i], dtype=np.float64).ravel() for i in range(len(v))]).reshape(-1, 3)


def _box_corners(g) -> np.ndarray:
    h = 0.5 * np.array([float(g.getX()), float(g.getY()), float(g.getZ())])
    return np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def _element(geom, O: np.ndarray):
    """('mesh', V in the link frame) or ('cyl', radius, length, T in the link frame) of one collision element."""
    t = int(geom.getType())
    if t == _GEO_CONVEX:
        V = _vertices(geom)
        if len(V) < 1:
            raise CannotMirror("a convex mesh without vertices")
        return "mesh", V @ O[:3, :3].T + O[:3, 3]
    if t == _GEO_BOX:
        return "mesh", _box_corners(geom) @ O[:3, :3].T + O[:3, 3]
    if t == _GEO_CYLINDER:
        return "cyl", float(geom.getRadius()), float(geom.getLength()), O
    raise CannotMirror("collision geometry type {} is not a convex hull, box or cylinder".format(t))


def _body(el):
    """(Shape, L) of one collision element: a vertex set boxed on its centre (L: that centre in the link frame) or a
    cylinder (L: its frame in the link frame)."""
    if el[0] == "mesh":
        S, c = CD.mesh_shape(el[1])
        L = np.eye(4)
        L[:3, 3] = c
        return S, L
    return CD.cylinder_shape(el[1], el[2]), np.asarray(el[3], float)


# ------------------------------------------------------------------------------------------------ the mirror
def refuse_scene(cell) -> None:
    """cellscene.SceneError while `cell` has set-up errors or a set-up in progress (robot.Cell._refuse_bad_scene): the
    GPU mirror is built and queried only for a sound scene, on every call (owner decision 2026-12-06, round 8)."""
    r = getattr(cell, "_refuse_bad_scene", None)
    if r is not None:
        r()


class SceneMirror:
    """The cell's robot bodies and world links as a CD.ClearProblem, and the float64 link transforms that pose them."""

    def __init__(self, cell, margin: float):
        from tesseract_robotics.tesseract_scene_graph import (JointType_CONTINUOUS, JointType_FIXED,
                                                              JointType_PRISMATIC, JointType_REVOLUTE)
        self.cell, self.margin = cell, float(margin)
        refuse_scene(cell)
        env = cell.env
        self.revision = env.getRevision() if hasattr(env, "getRevision") else None
        sg = env.getSceneGraph()
        jn = list(cell.joint_names) + list(cell.ext_joints or [])
        self.nq, self.ne = len(cell.joint_names), len(cell.ext_joints or [])
        names = [str(n) for n in env.getLinkNames()]
        self.parent: Dict[str, Optional[tuple]] = {}
        for nm in names:
            inb = sg.getInboundJoints(nm)
            if not len(inb):
                self.parent[nm] = None
                continue
            j = inb[0]
            if getattr(j, "mimic", None) is not None:
                raise CannotMirror("mimic joint " + str(j.getName()))
            jt = int(j.type)
            ax = np.asarray([float(np.asarray(v).ravel()[0]) for v in j.axis] if len(j.axis) == 3
                            else np.asarray(j.axis, float).ravel(), dtype=np.float64)
            O = _mat(j.parent_to_joint_origin_transform)
            if jt == int(JointType_FIXED):
                typ, qi = 0, -1
            elif jt in (int(JointType_REVOLUTE), int(JointType_CONTINUOUS), int(JointType_PRISMATIC)):
                jname = str(j.getName())
                if jname not in jn:
                    raise CannotMirror("joint {} is not driven by the cell".format(jname))
                typ, qi = (2 if jt == int(JointType_PRISMATIC) else 1), jn.index(jname)
                ax = ax / np.linalg.norm(ax)
            else:
                raise CannotMirror("joint type {}".format(jt))
            self.parent[nm] = (str(j.parent_link_name), O, ax, typ, qi)
        if not cell.joint_names:
            raise CannotMirror("no arm joints")
        root = str(env.getJoint(cell.joint_names[0]).parent_link_name)

        def in_robot(nm):
            for _ in range(len(names) + 2):
                if nm == root:
                    return True
                p = self.parent.get(nm)
                if p is None:
                    return False
                nm = p[0]
            return False
        active = {str(n) for n in env.getActiveLinkNames()}
        acm = env.getAllowedCollisionMatrix()
        has_geo, geo = {}, {}
        for nm in names:
            lk = env.getLink(nm)
            has_geo[nm] = bool(env.getLinkCollisionEnabled(nm)) and len(lk.collision) > 0
            geo[nm] = lk
        robot = [n for n in names if has_geo[n] and in_robot(n)]
        world = [n for n in names if has_geo[n] and not in_robot(n)]
        self.robot_links, self.world_links = robot, world
        md = cell.margin_data(self.margin)
        m_safe = PREFILTER_MARGIN_MM / 1000.0

        def checked(a, b):
            return (a in active or b in active) and not acm.isCollisionAllowed(a, b)
        for i, a in enumerate(world):                       # a world pair Bullet checks is not the GPU's
            for b in world[i + 1:]:
                if checked(a, b):
                    raise CannotMirror("world links {} and {} are a checked pair".format(a, b))
        thr = np.full((len(world), len(robot)), -1.0)
        for wi, w in enumerate(world):
            for ri, r in enumerate(robot):
                if checked(r, w):
                    thr[wi, ri] = float(md.getCollisionMargin(r, w)) + m_safe
        keep_r = [ri for ri in range(len(robot)) if (thr[:, ri] >= 0).any()]
        keep_w = [wi for wi in range(len(world)) if (thr[wi, :] >= 0).any()]
        self.robot_links = [robot[i] for i in keep_r]
        self.world_links = [world[i] for i in keep_w]
        thr = thr[np.ix_(keep_w, keep_r)]
        # bodies: one per collision element of a kept robot link, posed by T_link @ L
        shapes, self.body_link, self.body_L = [], [], []
        for r in self.robot_links:
            lk = geo[r]
            for k in range(len(lk.collision)):
                S, L = _body(_element(lk.collision[k].geometry, _mat(lk.collision[k].origin)))
                shapes.append(S)
                self.body_link.append(r)
                self.body_L.append(L)
        nb = len(shapes)
        # per-body threshold columns: every element of a link has the link's thresholds
        col = [self.robot_links.index(r) for r in self.body_link]
        thr_b = thr[:, col] if nb else np.zeros((len(self.world_links), 0))
        pieces: List[List[CD.Piece]] = []
        for w in self.world_links:
            lk = geo[w]
            ps = []
            for k in range(len(lk.collision)):
                el = _element(lk.collision[k].geometry, _mat(lk.collision[k].origin))
                ps.append(CD.vertex_piece(el[1]) if el[0] == "mesh" else CD.cylinder_piece(el[1], el[2], el[3]))
            pieces.append(ps)
        self.body_L = np.asarray(self.body_L).reshape(-1, 4, 4)
        clr_b = np.where(thr_b >= 0, thr_b - m_safe, -1.0)
        self.problem = CD.ClearProblem(shapes, pieces, thr_b, clr_b)
        self.nb, self.nw = nb, len(self.world_links)
        self.active_robot = [n for n in robot if n in active]
        self.world_all = world
        self.self_problem, self.self_why = None, ""
        self.sbody_link, self.sbody_L, self.self_links = [], np.zeros((0, 4, 4)), []
        try:
            self._build_self(robot, geo, md, m_safe, checked)
        except CannotMirror as e:                        # the world side still works: Bullet keeps the self pairs
            self.self_problem, self.self_why = None, str(e)
        self._verify()

    def _build_self(self, robot, geo, md, m_safe: float, checked):
        """The checked robot-robot pairs (the cell's allowed-collision matrix, the pair margins): one SelfProblem
        with a pair per two collision elements. What Bullet checks in self_manager, nothing more."""
        links = [(a, b) for i, a in enumerate(robot) for b in robot[i + 1:] if checked(a, b)]
        used = sorted({x for p in links for x in p}, key=robot.index)
        shapes, self.sbody_link, L, idx = [], [], [], {}
        for r in used:
            lk = geo[r]
            idx[r] = []
            for k in range(len(lk.collision)):
                S, Lk = _body(_element(lk.collision[k].geometry, _mat(lk.collision[k].origin)))
                idx[r].append(len(shapes))
                shapes.append(S)
                self.sbody_link.append(r)
                L.append(Lk)
        pairs, thr, clr = [], [], []
        for a, b in links:
            c = float(md.getCollisionMargin(a, b))
            for i in idx[a]:
                for j in idx[b]:
                    pairs.append((i, j))
                    clr.append(c)
                    thr.append(c + m_safe)
        self.sbody_L = np.asarray(L, float).reshape(-1, 4, 4)
        self.self_links = links
        if pairs:
            self.self_problem = CD.SelfProblem(shapes, np.array(pairs, dtype=np.int64), thr, clr)

    # -------------------------------------------------------------------------------------------- transforms
    def frames(self, Qfull: np.ndarray, names: Sequence[str]) -> Dict[str, np.ndarray]:
        """float64 (n, 4, 4) transform of each named link (scene graph tree: parent @ origin @ joint motion)."""
        refuse_scene(self.cell)
        n = len(Qfull)
        cache: Dict[str, np.ndarray] = {}

        def T(nm):
            if nm in cache:
                return cache[nm]
            p = self.parent[nm]
            if p is None:
                M = np.broadcast_to(np.eye(4), (n, 4, 4))
            else:
                pl, O, ax, typ, qi = p
                base = T(pl) @ O
                if typ == 0:
                    M = base
                else:
                    q = Qfull[:, qi]
                    M = np.array(base)
                    if typ == 1:
                        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                        Rt = np.eye(3) + np.sin(q)[:, None, None] * K + (1 - np.cos(q))[:, None, None] * (K @ K)
                        M[:, :3, :3] = base[:, :3, :3] @ Rt
                    else:
                        M[:, :3, 3] = base[:, :3, 3] + base[:, :3, :3] @ ax * q[:, None]
            cache[nm] = M
            return M
        return {nm: T(nm) for nm in names}

    def full_q(self, Q: np.ndarray, E: Optional[np.ndarray]) -> np.ndarray:
        Q = np.asarray(Q, dtype=np.float64).reshape(-1, self.nq)
        if self.ne:
            e = np.asarray(self.cell.ext_values if E is None else E, dtype=np.float64).reshape(-1, self.ne)
            Q = np.hstack([Q, np.broadcast_to(e, (len(Q), self.ne))])
        return Q

    def link_frames(self, Q: np.ndarray, E: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """float64 (n, 4, 4) transform of every link the mirror poses (bodies, world links, self bodies)."""
        return self.frames(self.full_q(Q, E), sorted(set(self.body_link) | set(self.world_links) |
                                                     set(self.sbody_link)))

    def self_poses(self, Q: np.ndarray, E: Optional[np.ndarray] = None, F: Optional[Dict[str, np.ndarray]] = None
                   ) -> Tuple[np.ndarray, np.ndarray]:
        """(R (n, np, 3, 3), t (n, np, 3)): the box centre of the second body of each self pair in the frame of the
        first body's box centre, float64."""
        if F is None:
            F = self.link_frames(Q, E)
        Tb = np.stack([F[l] @ L for l, L in zip(self.sbody_link, self.sbody_L)], axis=1)        # (n, nsb, 4, 4)
        pr = self.self_problem.pairs
        Ta, Tc = Tb[:, pr[:, 0]], Tb[:, pr[:, 1]]
        rel_R = np.einsum("npji,npjk->npik", Ta[..., :3, :3], Tc[..., :3, :3])                   # Ra^T Rb
        rel_t = np.einsum("npji,npj->npi", Ta[..., :3, :3], Tc[..., :3, 3] - Ta[..., :3, 3])
        return rel_R, rel_t

    def poses(self, Q: np.ndarray, E: Optional[np.ndarray] = None, F: Optional[Dict[str, np.ndarray]] = None
              ) -> Tuple[np.ndarray, np.ndarray]:
        """(R (n, nw, nb, 3, 3), t (n, nw, nb, 3)): each body's box centre in each world link's frame, float64."""
        if F is None:
            F = self.link_frames(Q, E)
        Tb = np.stack([F[l] @ L for l, L in zip(self.body_link, self.body_L)], axis=1)          # (n, nb, 4, 4)
        Tw = np.stack([F[w] for w in self.world_links], axis=1)                                  # (n, nw, 4, 4)
        Rw = Tw[:, :, :3, :3]
        rel_R = np.einsum("nwji,nbjk->nwbik", Rw, Tb[:, :, :3, :3])                              # Rw^T Rb
        rel_t = np.einsum("nwji,nwbj->nwbi", Rw, Tb[:, None, :, :3, 3] - Tw[:, :, None, :3, 3])
        return rel_R, rel_t

    def _verify(self):
        """The numpy tree must give Tesseract's own link transforms at random poses, or the mirror refuses."""
        cell = self.cell
        rng = np.random.default_rng(5)
        lim = np.asarray(cell.limits, float)
        names = sorted(set(self.robot_links) | set(self.world_links) | set(self.sbody_link))
        for _ in range(4):
            q = lim[:, 0] + rng.random(len(lim)) * (lim[:, 1] - lim[:, 0])
            e = rng.uniform(-math.pi, math.pi, self.ne)
            cell._solver.setState(cell.joint_names + list(cell.ext_joints or []), np.concatenate([q, e]))
            st = cell._solver.getState()            # keep the state alive while its transforms are read
            lt = st.link_transforms
            F = self.frames(np.concatenate([q, e])[None], names)
            for nm in names:
                if float(np.max(np.abs(F[nm][0] - _mat(lt[nm])))) > FK_CHECK_M:
                    raise CannotMirror("link transform of {} differs from Tesseract's".format(nm))

    # -------------------------------------------------------------------------------------------------- Bullet
    def self_manager(self, margin: float):
        """A discrete contact manager of the cell with every world link disabled: it checks what the GPU does not
        (robot against robot, tool against robot) and nothing else, with the cell's contact margins."""
        refuse_scene(self.cell)
        env = self.cell.env
        m = env.getDiscreteContactManager()
        m.setActiveCollisionObjects([n for n in (str(x) for x in env.getActiveLinkNames())
                                     if n in set(self.active_robot)])
        m.setCollisionMarginData(self.cell.margin_data(margin))
        for w in self.world_all:
            m.disableCollisionObject(w)
        return m


def cell_token(cell, margin: float):
    """What a mirror is valid for: the cell's contact manager object (the cell sets it to None on every scene change),
    the environment revision, the margin, the clearance table, the obstacles' own clearances (the enclosure bodies;
    until 2026-12-07 left out, so a direct change of them kept a stale mirror) and the external joints."""
    env = cell.env
    return (cell._mgr, env.getRevision() if hasattr(env, "getRevision") else None, float(margin),
            tuple(sorted(cell.body_clearance.items())), tuple(sorted(cell.stock_extra_mm.items())),
            tuple(sorted((getattr(cell, "obstacle_clearance_mm", None) or {}).items())),
            tuple(cell.ext_joints or []))


# ------------------------------------------------------------------------------------- processes, memory, slots
_SLOT = {"fd": None, "tried": False, "ok": False, "why": ""}


def _lock_file(f) -> bool:
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def claim_slot() -> Tuple[bool, str]:
    """This process may use the GPU for clearing: a slot file in the temp folder, locked for the process's life
    (the OS frees it at exit or crash), while fewer than LITHOCAM_GPU_CLEAR_PROCS processes hold one."""
    if _SLOT["tried"]:
        return _SLOT["ok"], _SLOT["why"]
    _SLOT["tried"] = True
    n = max(1, int(_env_float("LITHOCAM_GPU_CLEAR_PROCS", MAX_PROCS)))
    d = os.path.join(tempfile.gettempdir(), "lithocam_gpu_clear")
    try:
        os.makedirs(d, exist_ok=True)
        for i in range(n):
            f = open(os.path.join(d, "slot{}".format(i)), "a+b")
            if _lock_file(f):
                _SLOT.update(fd=f, ok=True, why="")
                return True, ""
            f.close()
        _SLOT["why"] = "all {} GPU slots are held by other processes".format(n)
    except OSError as e:
        _SLOT["why"] = "no slot file: {}".format(e)
    return False, _SLOT["why"]


def release_slot():
    """Give the slot back (tests, a process that stops using the GPU)."""
    f = _SLOT["fd"]
    if f is not None:
        try:
            f.close()
        except OSError:
            pass
    _SLOT.update(fd=None, tried=False, ok=False, why="")


def free_mb() -> Optional[float]:
    """Free GPU memory in MB, None when the device does not say."""
    try:
        wp = warp()
        from . import device
        return float(wp.get_device(device()).free_memory) / 2 ** 20
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------------ the filter
class GpuClear:
    """The pre-filter of one robot.Cell. `clear_many` returns the cleared mask of a batch (None: Bullet for all)."""

    def __init__(self, cell):
        self.cell = cell
        self.mirror: Optional[SceneMirror] = None
        self._token = None
        self._refused: Optional[Tuple[object, str]] = None     # (token, reason) of the last refused build
        self._self_mgr = None
        self.off_reason = ""                                   # set: the pre-filter is off for this run
        self.info: Dict = {}
        self.spot_share = max(0.0, min(1.0, _env_float("LITHOCAM_GPU_CLEAR_SPOT", SPOT_SHARE)))
        self.spot_corrupt = None                               # tests: a function(cleared) -> cleared
        self.contact_corrupt = None                            # tests: a function(contact) -> contact
        self.override: Optional[dict] = None                   # harness: {"self": bool, "contact": bool} without env

    # ------------------------------------------------------------------------------------------ state
    @property
    def off(self) -> bool:
        return bool(self.off_reason)

    def disable(self, reason: str):
        self.off_reason = reason
        self.info["off_reason"] = reason

    def usable(self) -> bool:
        """On and not switched off. With the GPU service the worker does not touch CUDA: the service says whether
        it has a GPU path on the first batch."""
        local = self.service() or available()
        if self.override is not None:
            return not forced_cpu() and not self.off and local
        return enabled() and not self.off and local

    @staticmethod
    def service() -> bool:
        """LITHOCAM_GPU_SERVICE=1: the kernels run in the GPU service process (lithocam.gpu.service)."""
        return not forced_cpu() and _on("LITHOCAM_GPU_SERVICE")

    def want_self(self) -> bool:
        return bool(self.override["self"]) if self.override is not None else self_enabled()

    def want_contact(self) -> bool:
        return bool(self.override["contact"]) if self.override is not None else contact_enabled()

    def _mirror(self, margin: float) -> Optional[SceneMirror]:
        """The mirror of the cell's present scene: reused while the cell is unchanged, rebuilt when it changed, None
        (Bullet for everything) when it cannot be built."""
        c = self.cell
        tok = cell_token(c, margin)
        if self.mirror is not None and tok == self._token:
            return self.mirror
        self.mirror, self._self_mgr = None, None
        if self._refused is not None and self._refused[0] == tok:
            return None
        svc = self.service()
        if not svc:
            ok, why = claim_slot()
            if not ok:
                COUNTS["no_slot"] += 1
                return self._refuse(tok, why)
        t0 = time.perf_counter()
        try:
            m = SceneMirror(c, margin)
            if svc:                                     # the service checks GPU memory when it builds the scene
                from . import service
                m.svc_key, m.svc_scene = service.scene_of(m)
            else:
                want_c = self.want_contact()
                need = m.problem.device_bytes(want_c) / 2 ** 20
                if m.self_problem is not None and self.want_self():
                    need += m.self_problem.device_bytes() / 2 ** 20
                fm, reserve = free_mb(), _env_float("LITHOCAM_GPU_CLEAR_RESERVE_MB", RESERVE_MB)
                if fm is not None and fm - need < reserve:
                    raise CannotMirror("GPU memory: {:.0f} MB free, {:.0f} MB needed, {:.0f} MB reserve".format(
                        fm, need, reserve))
        except CannotMirror as e:
            return self._refuse(tok, str(e))
        except Exception as e:  # noqa: BLE001 - a binding surprise: Bullet keeps everything
            return self._refuse(tok, "{}: {}".format(type(e).__name__, e))
        COUNTS["mirror_builds"] += 1
        COUNTS["mirror_build_ms"] += int(round(1000 * (time.perf_counter() - t0)))
        self.mirror, self._token, self._refused = m, tok, None
        self.info.update(bodies=m.nb, world_links=list(m.world_links), robot_links=list(m.robot_links),
                         pieces=[len(w) for w in m.problem.world], refused=None)
        return m

    def _refuse(self, tok, why: str):
        self._refused = (tok, why)
        self.info["refused"] = why
        COUNTS["mirror_refused"] += 1
        return None

    # ----------------------------------------------------------------------------------------------- clear
    def clear_many(self, Q: np.ndarray, E: Optional[np.ndarray], margin: float) -> Optional[np.ndarray]:
        """(n,) bool, True = proven clear of every world link (Bullet still checks self collision), or None when
        the batch goes to Bullet as it is (off, small, refused, or an error)."""
        refuse_scene(self.cell)
        if not self.usable():
            return None
        n = len(Q)
        if n < max(1, int(_env_float("LITHOCAM_GPU_CLEAR_MIN_BATCH", MIN_BATCH))):
            COUNTS["small_batches"] += 1
            return None
        try:
            m = self._mirror(margin)
            if m is None:
                COUNTS["refused"] += 1
                return None
            t0 = time.perf_counter()
            R, t = m.poses(Q, E)
            if self.service():
                got = self._service_run(m, R, t, None, None, False, margin)
                if got is None:
                    return None
                nc = got[0]
            else:
                nc = m.problem.notclear(R, t)
            COUNTS["gpu_calls"] += 1
            COUNTS["gpu_rows"] += n
            COUNTS["gpu_ms"] += int(round(1000 * (time.perf_counter() - t0)))
        except Exception as e:  # noqa: BLE001 - CUDA error, out of memory, compile failure: Bullet keeps everything
            COUNTS["errors"] += 1
            self.disable("GPU error: {}: {}".format(type(e).__name__, str(e)[:200]))
            return None
        cleared = ~nc
        if self.spot_corrupt is not None:
            cleared = self.spot_corrupt(cleared)
        return cleared

    def verdicts(self, Q: np.ndarray, E: Optional[np.ndarray], margin: float) -> Optional[np.ndarray]:
        """(n,) int8 verdict codes of a batch, or None when the batch goes to Bullet as it is (off, small, refused, an
        error). V_BULLET: Bullet decides. V_WORLD: every world pair is proven clear (Bullet checks the self pairs).
        V_CLEAR (LITHOCAM_GPU_SELF=1): every world and self pair is proven clear. V_CONTACT
        (LITHOCAM_GPU_CONTACT=1): some checked pair is certainly under its clearance by more than the margin."""
        refuse_scene(self.cell)
        if not self.usable():
            return None
        n = len(Q)
        if self.override is None and n < max(1, int(_env_float("LITHOCAM_GPU_CLEAR_MIN_BATCH", MIN_BATCH))):
            COUNTS["small_batches"] += 1
            return None
        want_c, want_s = self.want_contact(), self.want_self()
        try:
            m = self._mirror(margin)
            if m is None:
                COUNTS["refused"] += 1
                return None
            t0 = time.perf_counter()
            F = m.link_frames(Q, E)
            R, t = m.poses(Q, E, F)
            if self.service():                 # the same two kernel calls, in the GPU service process
                Rs = ts = None
                if want_s and m.self_problem is not None:
                    Rs, ts = m.self_poses(Q, E, F)
                got = self._service_run(m, R, t, Rs, ts, want_c, margin)
                if got is None:
                    return None
                nc, ct, snc, sct = got
            else:
                nc, ct = m.problem.verdicts(R, t, contact=want_c)
                snc = sct = None
                if want_s and m.self_problem is not None:
                    Rs, ts = m.self_poses(Q, E, F)
                    snc, sct = m.self_problem.verdicts(Rs, ts, contact=want_c)
            if snc is None and want_s:         # no checked self pair: clear; a refused self mirror: Bullet's
                snc, sct = np.full(n, bool(m.self_why)), np.zeros(n, bool)
            elif snc is None:
                snc, sct = np.ones(n, bool), np.zeros(n, bool)
            COUNTS["gpu_calls"] += 1
            COUNTS["gpu_rows"] += n
            COUNTS["gpu_ms"] += int(round(1000 * (time.perf_counter() - t0)))
        except Exception as e:  # noqa: BLE001 - CUDA error, out of memory, compile failure: Bullet keeps everything
            COUNTS["errors"] += 1
            self.disable("GPU error: {}: {}".format(type(e).__name__, str(e)[:200]))
            return None
        if np.any(ct & ~nc) or np.any(sct & ~snc):         # a contact proof beside a clear proof: the kernels disagree
            COUNTS["inconsistent"] += 1
            self.disable("inconsistent GPU verdicts (a pair both proven clear and proven in contact)")
            from ..diagnostics import records
            ISSUES.append(records.record(
                INCONSISTENT["code"], "the GPU proved a sample clear and in contact at once: every GPU verdict is off for "
                "the rest of this run (every sample goes to Bullet)", INCONSISTENT["severity"],
                what="{} of {} rows".format(int(np.count_nonzero((ct & ~nc) | (sct & ~snc))), n), source="gpu.clear"))
            return None
        if self.spot_corrupt is not None:                  # tests: a broken kernel
            nc = ~self.spot_corrupt(~nc)
        if self.contact_corrupt is not None:
            ct = self.contact_corrupt(ct)
        codes = np.zeros(n, np.int8)
        codes[~nc] = V_WORLD
        codes[~nc & ~snc] = V_CLEAR
        codes[ct | sct] = V_CONTACT
        return codes

    def _service_run(self, m: SceneMirror, R, t, Rs, ts, contact: bool, margin: float):
        """(nc, ct, snc, sct) from the GPU service, or None: the batch goes to Bullet. A refused scene stays Bullet's
        while the scene is unchanged; any other failure switches this filter off for the run (never a clear)."""
        from . import service
        n = len(R)
        try:
            nc, ct, snc, sct = service.client().verdicts(m.svc_key, m.svc_scene, R, t, Rs, ts, contact)
        except service.ServiceRefused as e:
            self.mirror, self._self_mgr = None, None
            self._refuse(self._token, "GPU service: {}".format(e))
            COUNTS["refused"] += 1
            return None
        except service.ServiceError as e:
            COUNTS["svc_fallbacks"] += 1
            COUNTS["svc_fallback_rows"] += n
            self.disable("GPU service: {}".format(str(e)[:200]))
            return None
        nc, ct = np.asarray(nc, bool).reshape(-1), np.asarray(ct, bool).reshape(-1)
        if len(nc) != n or len(ct) != n:
            raise RuntimeError("the GPU service answered {} rows for {}".format(len(nc), n))
        if Rs is not None:
            if snc is None or sct is None:
                raise RuntimeError("the GPU service returned no self verdicts")
            snc, sct = np.asarray(snc, bool).reshape(-1), np.asarray(sct, bool).reshape(-1)
            if len(snc) != n or len(sct) != n:
                raise RuntimeError("the GPU service answered {} self rows for {}".format(len(snc), n))
        else:
            snc = sct = None
        return nc, ct, snc, sct

    # -------------------------------------------------------------------------------------------- Bullet side
    def self_check(self, state, margin: float) -> bool:
        """Bullet on everything the GPU does not cover (a contact manager with the world links disabled)."""
        refuse_scene(self.cell)
        if self._self_mgr is None:
            self._self_mgr = self.mirror.self_manager(margin)
        COUNTS["self_checks"] += 1
        return self.cell._contact(self._self_mgr, state)

    def spot(self, key: bytes) -> bool:
        """True for the deterministic share of cleared samples that Bullet also checks in full."""
        if self.spot_share <= 0.0:
            return False
        return zlib.crc32(SPOT_SALT + key) < self.spot_share * 4294967296.0

    def disagree(self, q, ext, state, margin: float, kind: str = "clear"):
        """Bullet found a contact on a sample the GPU cleared (kind "clear"), or none on a sample the GPU reported as a
        contact (kind "contact"): off for the rest of the run (every GPU verdict), and the typed record."""
        pair = None
        try:
            from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                                ContactTestType_FIRST)
            mgr = self.cell._mgr
            mgr.setCollisionObjectsTransform(state.link_transforms)
            res = ContactResultMap()
            mgr.contactTest(res, ContactRequest(ContactTestType_FIRST))
            vec = ContactResultVector()
            res.flattenMoveResults(vec)
            if len(vec):
                pair = [str(x) for x in vec[0].link_names]
                depth = -1000.0 * float(vec[0].distance)
            else:
                depth = None
        except Exception:  # noqa: BLE001 - the record is useful without the pair
            depth = None
        if kind == "contact":
            msg = ("the GPU reported a contact that Bullet does not find: every GPU verdict is off for the rest of "
                   "this run (every sample goes to Bullet)")
        else:
            msg = ("the GPU cleared a sample that Bullet finds in contact{}: the GPU clear pre-filter is off for the "
                   "rest of this run (every sample goes to Bullet)").format(
                       "" if not pair else " ({} / {})".format(*pair[:2]))
        from ..diagnostics import records
        what = "q = {}{}".format([round(float(v), 9) for v in np.asarray(q).ravel()],
                                 "" if ext is None else ", ext = {}".format(
                                     [round(float(v), 9) for v in np.asarray(ext).ravel()]))
        rec = records.record(DISAGREE_CODE, msg, "error", pair=pair, depth_mm=depth, what=what, source="gpu.clear")
        ISSUES.append(rec)
        COUNTS["disagree"] += 1
        if kind == "contact":
            COUNTS["disagree_contact"] += 1
        self.disable("spot check disagreement")

    def diagnostics(self) -> List[dict]:
        return list(ISSUES)

    def stats(self) -> dict:
        d = dict(COUNTS)
        d.update(self.info)
        d["spot_share"] = self.spot_share
        return d
