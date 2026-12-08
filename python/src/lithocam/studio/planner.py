# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Process planner: a ladder graph over the free choices of a CAM path (Descartes-style).

A process path fixes where the tool must be; it leaves some freedom: the roll of a diamond wire about itself, the
spin of a spindle about its axis, the IK branch, and joint wrap-around. Each path point is a rung; each rung holds
the joint configurations of every candidate pose and every IK solution that is inside the limits and collision
free. Dynamic programming picks one node per rung minimising the summed squared joint steps, with no step larger
than `max_step` (a jump would sweep the tool through the part). Where no edge passes, the path breaks there and a
new run starts, and the break is reported.

External axis. A turntable driven as a coordinated axis (E1) adds one more free choice per rung: each candidate pose
carries the table angle it was built for (`ext`), the graph nodes are (6 arm joints, table angle), and an edge also
needs the table step within `ext_max_step`. `TableChain` is the 7-axis chain (arm + table rotary) the candidates
come from: the part frame turns with the table angle about the work frame's z axis.

Backends:
  TesseractBackend  analytic/numeric IK branches and collision checks on the cell meshes (lithocam.robot.Cell);
  NumpyBackend      the studio's damped least-squares IK from several seeds; no collision checks.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

# Work counters of the ladder (python/tools/bench_speed.py prints them; reset with COUNTS.clear()):
#   ladder_calls, rungs, candidate_poses (spins x tracks over all rungs), ik_batched_poses (poses solved by the
#   closed form in batches), ik_calls (per-pose backend.ik calls), nodes (IK branches x wraps kept as graph nodes),
#   solves (graph searches, 1 + lazy re-solves), collision_queries (distinct nodes checked), collision_hits.
COUNTS: Counter = Counter()


def pruned_wraps(q, limits=None, hint=None) -> List[np.ndarray]:
    """At most two of the configurations equal to q modulo 2 pi per joint: the one nearest the hint (the previous
    path point) and the one nearest zero. Joints with +-360 degree ranges give up to 2^6 wrap variants per IK
    branch; the ladder only ever uses the ones near its neighbours, so enumerating all of them is wasted work
    (that enumeration made a two-view bunny wire plan run for hours)."""
    q = np.asarray(q, dtype=float)
    if limits is None:
        return [q]
    lo, hi = np.asarray(limits, dtype=float)[:, 0], np.asarray(limits, dtype=float)[:, 1]

    def nearest(target):
        w = q + 2 * math.pi * np.round((target - q) / (2 * math.pi))
        for _ in range(2):                                   # pull back inside the limits
            w = np.where(w > hi + 1e-9, w - 2 * math.pi, w)
            w = np.where(w < lo - 1e-9, w + 2 * math.pi, w)
        w = np.where((w < lo - 1e-9) | (w > hi + 1e-9), q, w)
        return w

    out = [nearest(np.zeros_like(q))]
    if hint is not None:
        h = nearest(np.asarray(hint, dtype=float))
        if not np.allclose(h, out[0], atol=1e-9):
            out.insert(0, h)
    return out


def rot_z4(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


class TableChain:
    """Arm plus turntable: a 7-axis chain q7 = (q1..q6, e1) for planning, e1 in radians.

    The turntable turns about the z axis of the work frame W (robot base frame, metres) through its origin; the part
    frame at table angle e1 is P(e1) = W Rz(e1). The arm is `robot` (studio kinematics, tcp_offset used as set).
    Forward kinematics give the TCP in the robot base (independent of e1) and in the part frame (dependent on it)."""

    def __init__(self, robot, work: np.ndarray):
        self.robot = robot
        self.work = np.asarray(work, dtype=float)

    @property
    def dof(self) -> int:
        return self.robot.dof + 1

    def part_frame(self, e1: float) -> np.ndarray:
        return self.work @ rot_z4(float(e1))

    def fk(self, q7) -> np.ndarray:
        """TCP in the robot base frame."""
        return self.robot.tcp(np.asarray(q7, dtype=float)[:-1])

    def fk_part(self, q7) -> np.ndarray:
        """TCP in the part frame at the table angle q7[-1]."""
        q7 = np.asarray(q7, dtype=float)
        return np.linalg.inv(self.part_frame(q7[-1])) @ self.robot.tcp(q7[:-1])

    def to_base(self, T_part: np.ndarray, e1: float) -> np.ndarray:
        """A pose given in the part frame, in the robot base frame at table angle e1."""
        return self.part_frame(e1) @ np.asarray(T_part, dtype=float)

    def to_part(self, T_base: np.ndarray, e1: float) -> np.ndarray:
        return np.linalg.inv(self.part_frame(e1)) @ np.asarray(T_base, dtype=float)


def ext_axes(backend):
    """(the number of external axes of the scene `backend` checks, None), or (None, the reason its checks are refused).
    Positioner fix 10: the cell that runs the check decides (backend.cell.ext_joints, a list): a TesseractBackend around
    a cell with a table, or a cell given an axis after its backend was made, has axes whatever cached wrapper flags say.
    The flags (table_axis, positioner_axes) count only when there is no such cell. They are refused when they are not a
    flag and a count, when they disagree with each other (a table axis and positioner axes), or when they disagree with
    the cell: the backend's own dispatch would then check another scene than the cell holds.
    Positioner fix 12: a backend with no cell that states its scene itself (scene_axes(), e.g.
    planning.checkers.CheckerBackend from the checker it wraps) answers for itself."""
    sa = getattr(backend, "scene_axes", None)
    if callable(sa):
        n, why = sa()
        if why:
            return None, why
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 0:
            return None, "the backend states {!r} axes, not a count: refused".format(n)
        return int(n), None
    flags = None
    if hasattr(backend, "table_axis") or hasattr(backend, "positioner_axes"):
        t, p = getattr(backend, "table_axis", False), getattr(backend, "positioner_axes", 0)
        if (not isinstance(t, (bool, np.bool_)) or isinstance(p, (bool, np.bool_))
                or not isinstance(p, (int, np.integer)) or p < 0):
            return None, "the backend's axis flags (table_axis {!r}, positioner_axes {!r}) are not a flag and a " \
                         "count: refused".format(t, p)
        if t and p:
            return None, "the backend's flags state a table axis and {} positioner axes: refused".format(int(p))
        flags = int(p) if p else int(bool(t))
    cell = getattr(backend, "cell", None)
    joints = getattr(cell, "ext_joints", None) if cell is not None else None
    if isinstance(joints, (list, tuple)):
        if flags is not None and flags != len(joints):
            return None, "the cell has {} external joints {} but the backend's flags (table_axis, positioner_axes) " \
                         "state {}: its checks would answer for another scene, refused".format(len(joints), list(joints),
                                                                                              flags)
        return len(joints), None
    return (0 if flags is None else flags), None


def _axes_refused(backend, why: str, n: Optional[int] = None):
    """A check refused by ext_axes: the reason in the cell's last_refusal (else the backend's), every answer True."""
    f = getattr(getattr(backend, "cell", None), "_refuse", None)
    if callable(f):
        f(why, 1 if n is None else n)
    else:
        try:
            backend.last_refusal = why
        except (AttributeError, TypeError):
            pass
    return True if n is None else np.ones(n, bool)


def collides(backend, q, e1=None) -> bool:
    """backend.in_collision with the axis values when the cell that runs the check has external axes (ext_axes); a
    backend with none is asked without them (the present scene counts)."""
    n, why = ext_axes(backend)
    if why:
        return _axes_refused(backend, why)
    if e1 is not None and n:
        return bool(backend.in_collision(q, e1))
    return bool(backend.in_collision(q))


def collides_swept(backend, qa, qb, ea=None, eb=None) -> bool:
    """backend.in_collision_swept with the axis values when the cell that runs the check has external axes (a table
    joint or a positioner's E1/E2; ext_axes), as collides(). A backend with no external axis refuses any axis value
    (positioner fix 9), so it is asked without them: its part stays where place_part put it."""
    n, why = ext_axes(backend)
    if why:
        return _axes_refused(backend, why)
    if n:
        return bool(backend.in_collision_swept(qa, qb, ea, eb))
    return bool(backend.in_collision_swept(qa, qb))


def collides_many(backend, Q, E=None) -> np.ndarray:
    """collides() of every row, as one plain array call: Q (n, dof) float64, E (n,) table angles or None; returns a
    bool array (n,). Uses backend.in_collision_many (CellBackend; studio.parallel.PooledBackend cuts it into worker
    chunks; a GPU backend can implement it, SP4) with the same answers per row, else collides() row by row. The
    angles are passed exactly where collides() passes them (a backend with the table as a joint)."""
    Q = np.ascontiguousarray(Q, dtype=float)
    ne, why = ext_axes(backend)                         # the cell that runs the check decides (positioner fix 10)
    if why:
        return _axes_refused(backend, why, len(Q) if Q.ndim else 1)
    if E is not None and not ne:
        E = None                                        # collides() ignores the angle there: the present one counts
    many = getattr(backend, "in_collision_many", None)
    if many is None or not len(Q):                      # one angle per row, or one (E1, E2) pair per row
        return np.array([collides(backend, q, None if E is None else (float(E[k]) if ne == 1 else E[k]))
                         for k, q in enumerate(Q)], bool)
    # no safe-ball certificates (certify=False): each row is in_collision's own logic (pose cache, field proof,
    # Tesseract), with the field proofs of all rows in one call. Measured on the relief ladder (DESIGN.md of
    # speed3b): certificates cost a nearest-distance query per proven pose and saved less than that on ladder paths
    kw = {"certify": False} if _takes_certify(many) else {}
    if E is None:
        return np.asarray(many(Q, **kw), bool).reshape(len(Q))
    return np.asarray(many(Q, np.asarray(E, dtype=float), **kw), bool).reshape(len(Q))


def _takes_certify(f) -> bool:
    import inspect
    try:
        return "certify" in inspect.signature(f).parameters
    except (TypeError, ValueError):
        return False


def _ladder_batch() -> bool:
    """M3.2 switch: LITHOCAM_LADDER_BATCH=0 checks the path nodes of a solve round one by one (the old loop)."""
    import os
    return os.environ.get("LITHOCAM_LADDER_BATCH", "1").strip().lower() not in ("0", "off", "no", "false")


class NumpyBackend:
    name = "numpy (no collision checks)"
    checks_collision = False

    def __init__(self, robot, seeds: Sequence[Sequence[float]] = ()):
        self.robot = robot                      # studio kinematics; tcp_offset must be identity (tool0 targets)
        self.seeds = [np.asarray(s, dtype=float) for s in seeds]

    def ik(self, T: np.ndarray, seed: Optional[np.ndarray] = None) -> List[np.ndarray]:
        out = []
        for s in ([seed] if seed is not None else []) + self.seeds:
            q, ok = self.robot.solve_pose(T, s)
            if ok and not any(np.allclose(q, o, atol=1e-6) for o in out):
                out.append(q)
        return out

    def in_collision(self, q) -> bool:
        return False


class TesseractBackend:
    name = "Tesseract (IK branches, collision on cell meshes)"
    checks_collision = True

    def __init__(self, cell, wraps: bool = True):
        self.cell = cell
        self.wraps = wraps

    def ik(self, T: np.ndarray, seed: Optional[np.ndarray] = None) -> List[np.ndarray]:
        sols = self.cell.ik(T, seed)
        if self.wraps:
            lim = getattr(self.cell, "limits", None)
            out = []
            for s in sols:
                for w in pruned_wraps(s, lim, seed):
                    if not any(np.allclose(w, o, atol=1e-9) for o in out):
                        out.append(w)
            sols = out
        return sols

    def ik_branch_mask(self, rungs) -> Optional[np.ndarray]:
        """(rungs, 8) bool: the closed-form IK branches (analytic_ik branch codes) that solve at least one candidate
        pose of each rung inside the joint limits (no collision check). None without a closed form."""
        ik = getattr(self.cell, "analytic", None)
        if ik is None or type(self).ik is not TesseractBackend.ik:
            return None
        out = np.zeros((len(rungs), 8), bool)
        sizes = [len(r) for r in rungs]
        if not sum(sizes):
            return out
        if all(isinstance(r, np.ndarray) and r.ndim == 3 for r in rungs):     # rungs given as (C, 4, 4) arrays
            F = np.ascontiguousarray(np.concatenate(rungs), dtype=float)
        else:
            F = np.asarray([np.asarray(T, dtype=float) for r in rungs for T in r])
        start = np.concatenate([[0], np.cumsum(sizes)])
        oks = []
        for a in range(0, len(F), 4096):
            Q, ok = ik.solve(F[a:a + 4096])
            _, inside = ik.wrap_near(Q, np.zeros(6))
            oks.append(ok & inside)
        OK = np.concatenate(oks)
        nz = np.diff(start) > 0
        out[nz] = np.logical_or.reduceat(OK, start[:-1][nz], axis=0)
        return out

    def ik_layer_fn(self, rungs, branches=None):
        """With the cell's closed form: every pose of every rung solved in batches up front, and a function
        (k, hint) -> (Q (m, 6), candidate index (m,)) giving rung k's nodes as ik() would (each branch at the wind
        nearest the hint, then the one nearest zero, when they differ). None without a closed form.
        `branches`: the closed-form branch codes (0..7, studio.analytic_ik) the nodes may come from; None = all
        (studio.posture: one arm configuration through a group of passes)."""
        ik = getattr(self.cell, "analytic", None)
        if ik is None or type(self).ik is not TesseractBackend.ik:     # a subclass with its own ik() keeps it
            return None
        sizes = [len(r) for r in rungs]
        if not sum(sizes):
            return None
        if all(isinstance(r, np.ndarray) and r.ndim == 3 for r in rungs):     # rungs given as (C, 4, 4) arrays
            F = np.ascontiguousarray(np.concatenate(rungs), dtype=float)
        else:
            F = np.asarray([np.asarray(T, dtype=float) for r in rungs for T in r])
        Qs, oks = [], []
        for a in range(0, len(F), 4096):
            Q, ok = ik.solve(F[a:a + 4096])
            W, inside = ik.wrap_near(Q, np.zeros(6))
            Qs.append(W)
            oks.append(ok & inside)
        W, OK = np.concatenate(Qs), np.concatenate(oks)
        if branches is not None:
            OK = OK & np.isin(np.arange(OK.shape[1]), [int(b) for b in branches])[None, :]
        start = np.concatenate([[0], np.cumsum(sizes)])
        wraps = self.wraps

        def layer(k, hint):
            a, b = start[k], start[k + 1]
            good = OK[a:b]
            cand = np.nonzero(good)[0]                       # candidate pose of each valid branch, in order
            S = W[a:b][good]
            if not len(S):
                return np.zeros((0, 6)), np.zeros(0, int)
            if not wraps or hint is None:
                return S, cand
            H, inside = ik.wrap_near(S, np.asarray(hint, dtype=float))
            H = np.where(inside[:, None], H, S)
            same = np.all(np.abs(H - S) <= 1e-9 + 1e-5 * np.abs(S), axis=1)     # np.allclose(atol=1e-9) per row
            Q = np.empty((2 * len(S), 6))
            Q[0::2], Q[1::2] = H, S
            keep = np.ones(2 * len(S), bool)
            keep[0::2] = ~same
            I = np.repeat(cand, 2)
            return Q[keep], I[keep]
        return layer

    def _ext_of(self, e):
        """Positioner fix 12: (the cell's axis values for e, None) or (None, reason): one value per external joint
        (linkplan.cell_ext: an (E1, E2) pair on a two-axis positioner, never wrapped as [pair]); on a cell with no
        external joint a value is passed as [e] and the cell refuses it (positioner fix 9)."""
        if e is None:
            return None, None
        if not list(getattr(self.cell, "ext_joints", None) or []):
            return [e], None
        from ..linkplan import cell_ext
        return cell_ext(self.cell, e)

    def in_collision(self, q, e1=None) -> bool:
        ext, why = self._ext_of(e1)
        if why:
            self.cell._refuse(why)
            return True
        return self.cell.in_collision(q) if e1 is None else self.cell.in_collision(q, ext=ext)

    def in_collision_swept(self, qa, qb, ea=None, eb=None) -> bool:
        """Contact anywhere on the motion qa -> qb (continuous collision check of the cell, robot.Cell)."""
        (ext_a, why), (ext_b, why_b) = self._ext_of(ea), self._ext_of(eb)
        if why or why_b:
            self.cell._refuse(why or why_b)
            return True
        return self.cell.in_collision_swept(qa, qb, ext_a=ext_a, ext_b=ext_b)


CUTTER_LINKS = ("cutter_body", "cutter_tip")   # CellBackend.set_cutter: rigid bodies, cutting part
# The tool's holder and an extension holder (2026-11-24): their own link, so a body clearance can be set for them
# apart from the shank (studio.cell_limits body class "holder"). Rigid like cutter_body.
CUTTER_HOLDER_LINK = "cutter_holder"
TOOL_LINKS = CUTTER_LINKS + (CUTTER_HOLDER_LINK,)


def cutter_state_of(tool, extension_mm: float = 0.0, extension=(), tool_length_override: bool = False):
    """set_cutter's arguments as plain, comparable data: (tool id, extension mm, ((d, l), ...), override), or None
    without a tool."""
    if tool is None:
        return None
    return (str(getattr(tool, "id", "")), float(extension_mm or 0.0),
            tuple((float(d), float(ln)) for d, ln in (extension or ())), bool(tool_length_override))


def _attach_solids(cell, link: str, B_mm: np.ndarray, solids) -> None:
    """A link on the robot tip (tool0) holding solids [(shape, diameter mm, length mm, z0 mm)] along the z axis of
    frame B (mm, in the tool0 frame): "cylinder" from z0 over its length, "sphere" centred at z0."""
    from tesseract_robotics.tesseract_environment import AddLinkCommand
    from tesseract_robotics.tesseract_geometry import Cylinder, Sphere
    from tesseract_robotics.tesseract_scene_graph import Collision, Joint, JointType_FIXED, Link, Visual
    from lithocam.robot import TIP, Isometry3d, _iso
    lk = Link(link)
    for shape, d, ln, z0 in solids:
        M = np.asarray(B_mm, dtype=float).copy()
        zc = float(z0) + (float(ln) / 2 if shape == "cylinder" else 0.0)
        M[:3, 3] = (M[:3, 3] + M[:3, 2] * zc) / 1000.0
        g = Cylinder(float(d) / 2000.0, float(ln) / 1000.0) if shape == "cylinder" else Sphere(float(d) / 2000.0)
        c, v = Collision(), Visual()
        c.geometry, v.geometry = g, g
        c.origin = _iso(M)
        v.origin = c.origin
        lk.collision.push_back(c)
        lk.visual.push_back(v)
    j = Joint(link + "_joint")
    j.parent_link_name = TIP
    j.child_link_name = link
    j.type = JointType_FIXED
    j.parent_to_joint_origin_transform = Isometry3d.Identity()
    if not cell.env.applyCommand(AddLinkCommand(lk, j)):
        raise RuntimeError("could not attach " + link)
    cell._mgr = None


class PartFileMissing(FileNotFoundError, RuntimeError):     # RuntimeError: the certs side's type (merge)
    """The station's part cannot be loaded as collision geometry (file missing, empty, or a format the backend does not
    read). Tesseract would build the cell without the part and every check would pass it by, so no plan is made.
    code PART_FILE_MISSING; place = the station field to fix (a problems_ui.Fix place)."""
    code = "PART_FILE_MISSING"
    place = ("station", {"name": "part_path"})

    def __init__(self, path, why: str = "is missing"):
        super().__init__("not planned: the part file {} {} (no collision geometry); the collision check needs the part".format(
            path, why))
        self.path = str(path)


class PartFormatRefused(PartFileMissing, ValueError):
    """PartFileMissing for a part file in a format the collision backend does not read (not an STL or a relief .npz):
    the cell would hold no part and answer clear through the stone (certs audit of 2026-12-06 round 8). Also a
    ValueError, as the certs side raised it."""


class CellBackend(TesseractBackend):
    """A Tesseract cell set up for one station: the spindle stack on tool0 (collision geometry; the cutter itself is
    not, it is meant to touch the stone), the part from its STL, and the turntable. Needs tesseract-robotics.

    With the turntable driven as E1 (turntable["driven"] == "e1") the table is a revolute joint in the Tesseract
    scene graph (lithocam.robot.Cell.add_rotary_table) carrying the table top and the part, so every collision
    check turns the part to the sample's table angle (`table_axis` is True, in_collision takes the angle).
    Otherwise the part is a fixed obstacle that place_part moves to each setup's angle."""

    table_axis = False

    def __init__(self, robot_name: str, cells_dir, spindle=None, part_stl: str = "", work=None,
                 turntable=None, part_convex: bool = False, prefilter: bool = True, positioner=None):
        """positioner: the station's two-axis positioner {"model", "pose", "driven": "e1e2"} (lithocam.positioner): E1
        tilt and E2 turn are two revolute joints (robot.Cell.add_positioner) and the part hangs on the turn link, its
        frame origin at the faceplate centre, z along the plate normal (`positioner_axes` is 2, in_collision takes
        (e1, e2) in radians). None = the one-axis paths below, unchanged. part_convex: part_stl is a file of convex pieces (one hull per mesh in it, e.g. relief_collision_tiles
        written as OBJ objects), not one triangle mesh. prefilter: use the distance-field prefilter for such a part
        (lithocam.collfield; station setting collision_part.prefilter, default on; LITHOCAM_COLLISION_FIELD=0 turns
        it off everywhere)."""
        import os
        from lithocam.robot import Cell
        if part_stl and not os.path.isfile(str(part_stl)):
            raise PartFileMissing(part_stl)
        cell = Cell(robot_name, cells_dir=cells_dir)
        add_part = cell.add_convex_obstacle if part_convex else cell.add_mesh_obstacle
        super().__init__(cell)
        self.work = np.eye(4) if work is None else np.asarray(work, dtype=float)
        self.spindle = spindle
        self.part_convex = bool(part_convex)
        self.prefilter = bool(prefilter)
        self._cutter_key = None          # geometry of the attached cutter bodies (set_cutter)
        self._cutter_state = None        # set_cutter's arguments as plain data (cutter_state; worker exactness)
        self._cutter_rigid = False       # the cell holds the cutter's rigid bodies (holds_cutter_body)
        if spindle is not None:
            cyl = []
            for _, d, ln, F in spindle.solids():     # the cutter is not collision geometry: it touches the stone
                M = np.asarray(F, dtype=float).copy()
                M[:3, 3] /= 1000
                cyl.append((d / 1000, ln / 1000, M))
            if cyl:
                cell.attach_tool("spindle", cyl)
        self.has_part = bool(part_stl)
        self.e1 = 0.0
        if part_stl and part_convex and self.prefilter:
            # convex pieces: a distance-field prefilter skips the part pair where it proves clearance
            # (lithocam.collfield, docs/COLLISION.md; LITHOCAM_COLLISION_FIELD=0 turns it off)
            from .. import collfield
            collfield.attach(cell, "part")
        self.positioner_axes = 0
        self.e12 = (0.0, 0.0)
        if positioner:
            from lithocam import positioner as pz
            desc = pz.load(positioner["model"])
            fixed = positioner.get("fixed_tilt_deg")      # set by positioner_plan.effective_station: E1 fixed, E2 is the table axis
            # positioner fix 7: energy_supply true or false only (0 never picks the wider range), never bool()-cast
            info = cell.add_positioner(desc, positioner.get("pose"),
                                       energy_supply=pz.energy_supply_flag(positioner.get("energy_supply", True)),
                                       fixed_tilt_deg=fixed)
            if part_stl:
                add_part("part", part_stl, 1e-3, tuple(info["faceplate_m"][:3, 3]), 0.0, parent=info["turn_link"])
                cell.allow_collision("part", info["turn_link"], "stands on the faceplate")
            self.positioner_info = info
            if fixed is not None:                   # a turntable-like E2: the one-axis paths below drive it
                self.table_axis = True
                return
            self.positioner_axes = 2
            return
        if turntable and str(turntable.get("driven", "operator")) == "e1":
            from .program import table_settings
            ts = table_settings(turntable)
            d, h = float(turntable.get("diameter", 0.8)), float(turntable.get("height", 0.04))
            lo, hi = (math.radians(v) for v in ts["e1_limits_deg"])
            link = cell.add_rotary_table("turntable_e1", tuple(self.work[:3, 3]), lo, hi,
                                         math.radians(ts["e1_speed_deg_s"]), disc=(d, h))
            if part_stl:
                add_part("part", part_stl, 1e-3, (0.0, 0.0, 0.0), 0.0, parent=link)
                cell.allow_collision("part", link, "stands on the table")
            self.table_axis = True
            return
        if part_stl:
            add_part("part", part_stl, 1e-3, tuple(self.work[:3, 3]), 0.0)
            self._placed = np.eye(4)
            self._placed[:3, 3] = self.work[:3, 3]
        if turntable:
            d, h = float(turntable.get("diameter", 0.8)), float(turntable.get("height", 0.04))
            o = self.work[:3, 3]
            cell.add_box_obstacle("turntable", (d, d, h), (o[0], o[1], o[2] - h / 2 - 0.002))

    def _ext(self, e):
        """(values, None) of a check's external axes: the positioner's (E1, E2) pair (e None = the pair held, e12), or the
        table angle; (None, reason) when the pair is not two finite real numbers (positioner.real_check, never cast)."""
        if self.positioner_axes:
            from .. import positioner as pz
            a, why = pz.real_check(self.e12 if e is None else e,
                                   "the held E1/E2 pair (e12)" if e is None else "the E1/E2 pair", (2,))
            return (None, why) if why else (list(a), None)
        return [self.e1 if e is None else e], None

    @staticmethod
    def _no_axes(*named, batch: bool = False) -> Optional[str]:
        """Positioner fix 9: on a backend with no external axis (no table joint, no positioner) every axis value must be
        None or an empty array of real numbers; the reason a value is refused, else None. A value given anyway is
        refused, never dropped: a missing table or positioner joint would otherwise answer for a stationary scene.
        Positioner fix 10: the empty array has at most one axis for a single check and two for a batch (rows), as the
        cell takes (robot.Cell._single_problem, robot._ext_rows)."""
        from .. import positioner as pz
        most = 2 if batch else 1
        for e, name in named:
            if e is None:
                continue
            a, why = pz.real_check(e, name, finite=False)
            if why:
                return why
            if a.size:
                return "{} {} is given, but the cell has no external axis: refused, never dropped".format(name, a.tolist())
            if a.ndim > most:
                return "{} has shape {}, more than {} axis for {}: refused".format(
                    name, a.shape, most, "a batch" if batch else "one check")
        return None

    def _refused(self, why: str, n: Optional[int] = None):
        """A check refused before the cell sees it: the reason in cell.last_refusal, every answer True (never clear)."""
        self.cell._refuse(why, 1 if n is None else n)
        return True if n is None else np.ones(n, bool)

    def _scene_problem(self) -> Optional[str]:
        """Positioner fix 11: this backend dispatches on its own flags (table_axis, positioner_axes); when they no
        longer match the cell's external joints (an axis added to the cell later, a flag set by hand) every check is
        refused with the reason (ext_axes), never answered for another scene."""
        return ext_axes(self)[1]

    def in_collision(self, q, e1=None) -> bool:
        why = self._scene_problem()
        if why:
            return self._refused(why)
        if self.positioner_axes:
            ext, why = self._ext(e1)
            return self._refused(why) if why else self.cell.in_collision(q, ext=ext)
        if self.table_axis:
            return self.cell.in_collision(q, ext=[self.e1 if e1 is None else e1])
        why = self._no_axes((e1, "e1"))
        return self._refused(why) if why else self.cell.in_collision(q)

    def in_collision_swept(self, qa, qb, ea=None, eb=None) -> bool:
        why = self._scene_problem()
        if why:
            return self._refused(why)
        if self.positioner_axes:
            ext_a, why = self._ext(ea)
            ext_b, why_b = self._ext(eb)
            if why or why_b:
                return self._refused(why or why_b)
            return self.cell.in_collision_swept(qa, qb, ext_a=ext_a, ext_b=ext_b)
        if self.table_axis:
            return self.cell.in_collision_swept(qa, qb, ext_a=[self.e1 if ea is None else ea],
                                                ext_b=[self.e1 if eb is None else eb])
        why = self._no_axes((ea, "ea"), (eb, "eb"))
        return self._refused(why) if why else self.cell.in_collision_swept(qa, qb)

    @property
    def in_collision_swept_many(self):
        """Batched swept check, only with LITHOCAM_GPU_SWEPT=1 (lithocam.gpu.swept): without it the attribute does not
        exist, so callers keep their serial path unchanged."""
        from ..gpu import swept
        if not swept.enabled():
            raise AttributeError("in_collision_swept_many")
        return self._swept_many

    def _rows2(self, e, n):
        """((n, 2) E1/E2 rows, None): None = the pair held (e12), one (E1, E2) pair = that pair on every row, else one pair
        per row, shape (n, 2) exactly. (None, reason) for values that are not finite real numbers (positioner.real_check,
        never cast) or another shape (never reshaped)."""
        from .. import positioner as pz
        if e is None:
            a, why = pz.real_check(self.e12, "the held E1/E2 pair (e12)", (2,))
            return (None, why) if why else (np.tile(a, (n, 1)), None)
        E, why = pz.real_check(e, "the E1/E2 rows", finite=False)
        if why:
            return None, why
        if E.shape == (2,):
            return np.tile(E, (n, 1)), None
        if E.shape != (n, 2):
            return None, "the E1/E2 rows have shape {}, not one (E1, E2) pair or ({}, 2)".format(E.shape, n)
        return E, None

    def _rows1(self, e, n):
        """((n, 1) table-angle rows, None): None = the angle held (e1), one angle = that angle on every row, else one per
        row ((n,) or (n, 1)). (None, reason) as _rows2."""
        from .. import positioner as pz
        if e is None:
            a, why = pz.real_check(self.e1, "the held table angle (e1)", ())
            return (None, why) if why else (np.full((n, 1), float(a)), None)
        E, why = pz.real_check(e, "the table-angle rows", finite=False)
        if why:
            return None, why
        if E.shape in ((), (1,)):
            return np.full((n, 1), float(E.reshape(-1)[0])), None
        if E.shape not in ((n,), (n, 1)):
            return None, "the table-angle rows have shape {}, not one angle or {} angles".format(E.shape, n)
        return E.reshape(n, 1), None

    def _batch(self, Q, name):
        """(checked joint array, row count, None) or (None, None, reason): positioner.real_check before any cast, then the
        shape (robot._joint_rows: rows of one value per arm joint, never reshaped), both before any axis value is looked
        at (positioner fix 9: a scalar Q has no rows whatever the axis values; the caller's _refused_rows raises)."""
        from .. import positioner as pz
        from ..robot import _joint_rows
        Qa, why = pz.real_check(Q, name, finite=False)
        if why:
            return None, None, why
        rows, why = _joint_rows(Qa, len(self.cell.joint_names), name)
        if why:
            return None, None, why
        return Qa, len(rows), None

    def _refused_rows(self, Q, why):
        from ..robot import _refused_batch
        self.cell.last_refusal = why
        return _refused_batch(Q, why)

    def _swept_many(self, A, B, ea=None, eb=None):
        A_, n, why = self._batch(A, "the joint rows A")
        if why:
            return self._refused_rows(A, why)
        why = self._scene_problem()
        if why:
            return self._refused(why, n)
        if self.positioner_axes:                        # two external axes: E1, E2 per row (n, 2), default = the pair held
            EA, why = self._rows2(ea, n)
            EB, why_b = self._rows2(eb, n)
        elif not self.table_axis:
            why = self._no_axes((ea, "ea"), (eb, "eb"), batch=True)
            return self._refused(why, n) if why else self.cell.in_collision_swept_many(A_, B)
        else:
            EA, why = self._rows1(ea, n)
            EB, why_b = self._rows1(eb, n)
        if why or why_b:
            return self._refused(why or why_b, n)
        return self.cell.in_collision_swept_many(A_, B, ext_a=EA, ext_b=EB)

    def in_collision_many(self, Q, e1=None, certify: bool = True):
        """in_collision of every row of Q (bool array, same answers), batched (robot.Cell.in_collision_many). Joint and
        axis values that are not finite real numbers (positioner.real_check, never cast) or not one per row refuse every
        row (True), the reason in cell.last_refusal."""
        Q_, n, why = self._batch(Q, "the joint rows")
        if why:
            return self._refused_rows(Q, why)
        why = self._scene_problem()
        if why:
            return self._refused(why, n)
        if self.positioner_axes or self.table_axis:
            E, why = self._rows2(e1, n) if self.positioner_axes else self._rows1(e1, n)
            if why:
                return self._refused(why, n)
            return self.cell.in_collision_many(Q_, ext=E, certify=certify)
        why = self._no_axes((e1, "e1"), batch=True)
        return self._refused(why, n) if why else self.cell.in_collision_many(Q_, certify=certify)

    def set_tool_mode(self, mode: str):
        """'wire': the bow collides, the spindle does not; 'spindle': the other way round. Setting the mode it
        already has changes nothing (a scene change rebuilds the contact managers, and the tesseract-robotics wheel
        does not free the old ones: "no destructor found" for their unique_ptr at exit)."""
        from tesseract_robotics.tesseract_environment import ChangeLinkCollisionEnabledCommand
        if getattr(self, "_tool_mode", None) == mode:
            return
        self._tool_mode = mode
        self.cell.set_wire_tool(mode == "wire")
        names = [str(n) for n in self.cell.env.getLinkNames()]
        for link in ("spindle",) + TOOL_LINKS:        # the cutter rides in the spindle: off with it
            if link in names:
                self.cell.env.applyCommand(ChangeLinkCollisionEnabledCommand(link, mode != "wire"))
        self.cell._mgr = None

    def set_cutter(self, tool=None, extension_mm: float = 0.0, extension=(), tool_length_override: bool = False):
        """Put the collision bodies of `tool` in the spindle (studio.spindles.collision_cutter): link CUTTER_LINKS[0]
        holds the rigid bodies (shank above the flutes, holder, extension), checked against everything; link
        CUTTER_LINKS[1] holds the cutting part, allowed against the part (the CAM kernel and the stock simulation own
        that contact) and checked against the table, fixtures and the robot. None removes them. The same geometry
        again changes nothing (a scene change rebuilds the contact managers). Returns the notes of bodies the tool
        data cannot give (missing lengths are never invented)."""
        from . import spindles
        self._cutter_state = cutter_state_of(tool, extension_mm, extension, tool_length_override)
        self._cutter_args = (tool, float(extension_mm or 0.0), list(extension or ()), bool(tool_length_override))
        if tool is not None:
            self._mounted_cutters().setdefault(str(getattr(tool, "id", "")), {})[self._cutter_state] = \
                self._cutter_args
        if tool is None or self.spindle is None:
            body = spindles.CutterBodies()
        elif tool_length_override:
            body = spindles.CutterBodies(notes=["tool {}: the station's tool length override does not say where the "
                                                "collet face is: the cutter is not collision geometry".format(
                                                    getattr(tool, "id", "?"))])
        else:
            body = spindles.collision_cutter(tool, spindles.stickout(tool), extension_mm, extension)
        self._cutter_rigid = bool(body.rigid)
        key = body.key()
        if key == self._cutter_key:
            return list(body.notes)
        from tesseract_robotics.tesseract_common import AllowedCollisionMatrix
        from tesseract_robotics.tesseract_environment import (ChangeLinkCollisionEnabledCommand,
                                                              ModifyAllowedCollisionsCommand,
                                                              ModifyAllowedCollisionsType_ADD, RemoveLinkCommand)
        env = self.cell.env
        names = {str(n) for n in env.getLinkNames()}
        for link in TOOL_LINKS:
            if link in names:
                env.applyCommand(RemoveLinkCommand(link))
        self._cutter_key = key
        self.cell._mgr = None
        B = np.asarray(self.spindle.collet_frame(), dtype=float)
        # the shank in cutter_body; the tool's holder and the extension holder in cutter_holder (body classes)
        rigid = [("cylinder", d, ln, z0) for nm, d, z0, ln in body.rigid if nm not in ("holder", "extension")]
        holder = [("cylinder", d, ln, z0) for nm, d, z0, ln in body.rigid if nm in ("holder", "extension")]
        cutting = [(s, d, ln, z0) for _, s, d, z0, ln in body.cutting]
        for link, solids in zip(TOOL_LINKS, (rigid, cutting, holder)):
            if not solids:
                continue
            _attach_solids(self.cell, link, B, solids)
            names = {str(n) for n in env.getLinkNames()}
            acm = AllowedCollisionMatrix()
            for other in ("tool0", "flange", "wrist_3_link", "link_6", "spindle") + TOOL_LINKS:
                if other in names and other != link:
                    acm.addAllowedCollision(link, other, "mounted")
            if link == CUTTER_LINKS[1] and "part" in names:
                acm.addAllowedCollision(link, "part", "cutting part: the CAM kernel and the stock simulation own it")
            env.applyCommand(ModifyAllowedCollisionsCommand(acm, ModifyAllowedCollisionsType_ADD))
            if getattr(self, "_tool_mode", None) == "wire":
                env.applyCommand(ChangeLinkCollisionEnabledCommand(link, False))
        self.cell._mgr = None
        return list(body.notes)

    # ------------------------------------------------ the scene each tool was planned with (studio.enclosure checks)
    def _mounted_cutters(self) -> dict:
        if getattr(self, "_cutters_by_tool", None) is None:
            self._cutters_by_tool = {}
        return self._cutters_by_tool

    def note_tool_mode(self, tool_id, mode: str):
        """Record the collision mode ("wire" or "spindle") the expansion set for tool `tool_id` (program.mount)."""
        if getattr(self, "_modes_by_tool", None) is None:
            self._modes_by_tool = {}
        self._modes_by_tool.setdefault(str(tool_id), set()).add(str(mode))

    def tool_scene(self, tool_id):
        """(mode or None, set_cutter arguments or None) the expansion planned tool `tool_id` with (the mode from
        note_tool_mode, the cutter from set_cutter, each recorded on its own); None when it recorded neither for it;
        False when it recorded more than one mode or cutter for the same id (the later checks cannot tell which;
        they refuse, never guess). Until 2026-12-07 a cutter without a noted mode gave None."""
        modes = (getattr(self, "_modes_by_tool", None) or {}).get(str(tool_id)) or set()
        cut = self._mounted_cutters().get(str(tool_id)) or {}
        if not modes and not cut:
            return None
        if len(modes) > 1 or len(cut) > 1:
            return False
        return (next(iter(modes)) if modes else None), (next(iter(cut.values())) if cut else None)

    def reset_tool_scenes(self):
        """Forget the recorded scenes (program._expand at its start: a backend reused by a later expansion records
        that expansion's tools only)."""
        self._modes_by_tool = {}
        self._cutters_by_tool = {}

    def scene_now(self):
        """(mode, set_cutter arguments or None) of the cell now (to restore it after a check)."""
        return getattr(self, "_tool_mode", None), getattr(self, "_cutter_args", None)

    def set_scene(self, scene):
        """Put a scene_now back: the collision mode (None: as it is), then the cutter (None: no cutter)."""
        mode, args = scene
        if mode is not None:
            self.set_tool_mode(mode)
        if args is not None:
            self.set_cutter(*args)
        else:
            self.set_cutter(None)

    def holds_cutter_body(self) -> bool:
        """True when the cell holds the mounted cutter's rigid bodies (shank above the flutes, holder, extension):
        they are then checked here against everything, the part included (statue_ops.CutterGuard leaves them to
        the cell)."""
        return bool(self._cutter_rigid)

    def cutter_state(self):
        """The arguments of the last set_cutter as plain data (cutter_state_of), None = no cutter. A worker cell
        given the same state holds the same cutter bodies (studio.parallel compares it before taking a worker's
        plan or check)."""
        return self._cutter_state

    def collision_path(self) -> str:
        """Which collision path checks the plan (written to the program header and the result record)."""
        from .. import collfield
        if not self.has_part:
            part = "no part obstacle"
        elif not self.part_convex:
            part = "part as a triangle mesh, full Tesseract check (the prefilter needs convex pieces)"
        elif not collfield.enabled():
            part = "prefilter OFF (LITHOCAM_COLLISION_FIELD=0): full Tesseract check of the part on every pose"
        elif not self.prefilter:
            part = "prefilter OFF (station setting collision_part.prefilter = false): full Tesseract check"
        elif self.cell.part_field is None:
            part = "prefilter unavailable (the C++ core has no build_part_field): full Tesseract check"
        else:
            part = ("distance-field prefilter ON (lithocam.collfield): the part pair is skipped only where the field "
                    "proves clearance; every answer is Tesseract's")
        return ("Tesseract (Bullet) on the cell; {}; cutter: shank above the flutes, holder and extension from the "
                "tool table checked against everything, the cutting part against the table, fixtures and robot "
                "only".format(part))

    def place_part(self, work, yaw: float):
        """Turn the part obstacle with the turntable (with the table as a joint: set its angle). Positioner fix 11: on a
        two-axis positioner the part rides on the turn link and its pose is the (E1, E2) pair, never a table yaw: refused
        (ValueError), as on a backend whose flags no longer match its cell (_scene_problem); moving part_joint there
        would put the part off the faceplate."""
        why = self._scene_problem()
        if why is None and self.positioner_axes:
            why = "place_part on a two-axis positioner: the part rides on the turn link, its pose is the (E1, E2) pair"
        if why:
            raise ValueError("place_part refused: " + why)
        if self.table_axis:
            self.e1 = float(yaw)
            return
        if not self.has_part:
            return
        from lithocam.robot import _iso
        from tesseract_robotics.tesseract_environment import ChangeJointOriginCommand
        c, s = math.cos(yaw), math.sin(yaw)
        T = np.eye(4)
        T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        T[:3, 3] = np.asarray(work, dtype=float)[:3, 3]
        last = getattr(self, "_placed", None)
        if last is not None and np.array_equal(last, T):
            return                                   # already there: no scene change, no new contact managers
        self._placed = T
        self.cell.env.applyCommand(ChangeJointOriginCommand("part_joint", _iso(T)))
        self.cell._mgr = None
        # a fixture riding on the part turned with it: the base is checked against it at this angle (fail closed)
        from .. import cellscene
        cellscene.recheck(self)


RELIEF_TILE_MM = 10.0     # a height-field part is cut into convex tiles about this wide (collision geometry)


def relief_collision_tiles(path, tile_mm: float = RELIEF_TILE_MM) -> List[np.ndarray]:
    """Convex pieces of a height-field .npz part (studio.cam format), mm, part frame: the slab of cam.load_part (the
    relief on its base, bottom at z = 0) cut into square tiles of about `tile_mm` along the grid; each piece is the
    tile's grid vertices on the relief (all of them, at full resolution) and its four corners at z = 0, and the
    collision shape is their convex hull. Neighbouring tiles share their border vertices, so the pieces cover the
    slab without gaps. A hull fills the hollows inside its tile up to the tile's own vertices (at most a tile wide):
    it is the slab or larger, never smaller. Measured on the padma relief (512 x 512, 600 mm, 8-cell tiles of
    9.4 mm, 4096 pieces) with the KR120 spindle 3 mm over the stone: 0.9 ms per discrete check and 7.7 ms per
    continuous check, against 0.6 and 66 ms for the same slab as a 131 k triangle mesh."""
    from . import cam
    H, meta = cam.load_heightfield(path)
    ny, nx = H.shape
    width = float(meta["width_mm"])
    depth = float(meta.get("height_mm", 0.0) or 0.0) or width * (ny - 1) / (nx - 1)
    dx, dy = width / (nx - 1), depth / (ny - 1)
    k = max(1, int(round(float(tile_mm) / min(dx, dy))))
    Z = float(meta.get("base_mm", 35.0)) + H
    out = []
    for j0 in range(0, ny - 1, k):
        j1 = min(j0 + k, ny - 1)
        for i0 in range(0, nx - 1, k):
            i1 = min(i0 + k, nx - 1)
            jj, ii = np.mgrid[j0:j1 + 1, i0:i1 + 1]
            top = np.column_stack([ii.ravel() * dx, jj.ravel() * dy, Z[jj, ii].ravel()])
            bot = np.array([[i0 * dx, j0 * dy, 0.0], [i1 * dx, j0 * dy, 0.0], [i1 * dx, j1 * dy, 0.0],
                            [i0 * dx, j1 * dy, 0.0]])
            out.append(np.vstack([top, bot]))
    return out


MESH_PIECE_MM = 25.0          # a closed-mesh part (a statue) is cut into voxel cells this wide (collision geometry)
MESH_PIECES_MAX = 8000        # count budget of the convex pieces; the cell grows until the pieces fit
MESH_PIECE_POINTS_MAX = 3_000_000    # memory budget: hull input points over all pieces (about 72 MB as float64)


def _clip_polys(P, cnt, axis: int, bound, keep_below: bool):
    """Sutherland-Hodgman clip of convex polygons P (m, K, 3) with cnt (m,) vertices against the half space
    x[axis] <= bound[i] (keep_below) or >= bound[i], vectorised over the polygons; K grows by one per clip."""
    m, K = P.shape[0], P.shape[1]
    out = np.zeros((m, K + 1, 3))
    oc = np.zeros(m, np.int64)
    rows = np.arange(m)

    def inside(X):
        return X[:, axis] <= bound if keep_below else X[:, axis] >= bound
    for j in range(K):
        act = j < cnt
        if not act.any():
            break
        cur = P[:, j]
        nxt = P[rows, np.where(cnt > 0, (j + 1) % np.maximum(cnt, 1), 0)]
        ci, ni = inside(cur), inside(nxt)
        e = act & ci
        out[rows[e], oc[e]] = cur[e]
        oc[e] += 1
        x = act & (ci != ni)
        if x.any():
            den = nxt[x, axis] - cur[x, axis]
            t = (bound[x] - cur[x, axis]) / np.where(np.abs(den) > 1e-300, den, 1.0)
            out[rows[x], oc[x]] = cur[x] + (nxt[x] - cur[x]) * np.clip(t, 0.0, 1.0)[:, None]
            oc[x] += 1
    return out, oc


def _pieces_at(V, F, cell: float):
    """Convex pieces of a closed mesh on voxel cells of edge `cell` (see mesh_collision_pieces). Returns (pieces,
    info)."""
    from .. import statue as S
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    lo = V.min(0) - 0.5 * cell
    dims = np.floor((V.max(0) + 0.5 * cell - lo) / cell).astype(np.int64) + 1
    A = V[F]
    tlo = np.clip(np.floor((A.min(1) - lo) / cell).astype(np.int64), 0, dims - 1)
    thi = np.clip(np.floor((A.max(1) - lo) / cell).astype(np.int64), 0, dims - 1)
    n = thi - tlo + 1
    cnt = n[:, 0] * n[:, 1] * n[:, 2]
    rep = np.repeat(np.arange(len(F)), cnt)                       # every (triangle, cell its box touches) pair
    loc = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    nyz = (n[:, 1] * n[:, 2])[rep]
    ijk = np.c_[tlo[rep, 0] + loc // nyz, tlo[rep, 1] + (loc % nyz) // n[rep, 2], tlo[rep, 2] + loc % n[rep, 2]]
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    # clip each triangle to its cell: the piece's surface part, exactly (a convex polygon of at most 9 vertices)
    P = np.zeros((len(rep), 3, 3))
    P[:] = A[rep]
    pc = np.full(len(rep), 3, np.int64)
    c0 = lo + ijk * cell
    for ax in range(3):
        P, pc = _clip_polys(P, pc, ax, c0[:, ax], False)
        P, pc = _clip_polys(P, pc, ax, c0[:, ax] + cell, True)
    # cell corners inside the solid (the piece's part on the cell faces)
    ins = S.occupancy(V, F, lo, cell, tuple(dims + 1))
    corner = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    order = np.argsort(key, kind="stable")
    ukeys, start = np.unique(key[order], return_index=True)
    end = np.r_[start[1:], len(order)]
    pieces, points = [], 0
    surf = np.zeros(tuple(dims), bool)
    for kk, a, b in zip(ukeys, start, end):
        sel = order[a:b]
        m = np.arange(P.shape[1])[None, :] < pc[sel][:, None]
        pts = P[sel][m]
        if not len(pts):
            continue                                              # the triangle's box touched the cell, it did not
        i, j, k = int(kk // (dims[1] * dims[2])), int((kk // dims[2]) % dims[1]), int(kk % dims[2])
        surf[i, j, k] = True
        cc = np.array([i, j, k]) + corner
        inner = ins[cc[:, 0], cc[:, 1], cc[:, 2]]
        if inner.any():
            pts = np.vstack([pts, lo + cc[inner] * cell])
        pts = np.unique(np.round(pts, 4), axis=0)
        pieces.append(pts)
        points += len(pts)
    # cells with no surface and a corner inside lie inside the solid: boxes, merged along x into one box per run
    full = ~surf & ins[:-1, :-1, :-1] & ins[1:, 1:, 1:]
    nbox = 0
    for j in range(dims[1]):
        for k in range(dims[2]):
            row = full[:, j, k]
            if not row.any():
                continue
            d = np.diff(np.r_[0, row.astype(np.int8), 0])
            for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
                b0 = lo + np.array([s, j, k]) * cell
                b1 = lo + np.array([e, j + 1, k + 1]) * cell
                pieces.append(np.array([[x, y, z] for x in (b0[0], b1[0]) for y in (b0[1], b1[1])
                                        for z in (b0[2], b1[2])]))
                points += 8
                nbox += 1
    return pieces, {"cell_mm": float(cell), "pieces": len(pieces), "surface_pieces": len(pieces) - nbox,
                    "interior_boxes": nbox, "points": int(points)}


def mesh_collision_pieces(V, F, cell_mm: float = MESH_PIECE_MM, max_pieces: int = MESH_PIECES_MAX,
                          max_points: int = MESH_PIECE_POINTS_MAX, grow: float = 1.25, tries: int = 10):
    """Conservative convex pieces of a closed triangle mesh (a statue) for collision checks, mm, part frame, as
    relief_collision_tiles does for a height field. The bounding box is cut into cubic voxel cells of edge
    `cell_mm`; a piece is the solid inside one cell. Its collision shape is the convex hull of (a) every triangle
    clipped to the cell (exact polygons) and (b) the cell corners inside the solid (statue.occupancy). The extreme
    points of (solid within the cell) lie among these points, so each hull contains its piece: the hulls cover the
    whole surface and the solid, never less. A hull fills the hollows of its cell (at most one cell diagonal,
    sqrt(3) cell_mm, beyond the surface). Cells with no surface and a corner inside are inside the solid: one box
    per run of them along x. Budgets: when the pieces exceed `max_pieces` or their points `max_points`, the cell
    grows by `grow` and the cut is made again (at most `tries` times). Returns (pieces [(n, 3) arrays], info)."""
    cell = float(cell_mm)
    if cell <= 0:
        raise ValueError("cell_mm must be > 0")
    tried = []
    for _ in range(int(tries)):
        pieces, info = _pieces_at(V, F, cell)
        tried.append({"cell_mm": round(cell, 3), "pieces": info["pieces"], "points": info["points"]})
        if info["pieces"] <= max_pieces and info["points"] <= max_points:
            info["tried"] = tried
            info["max_bulge_mm"] = round(math.sqrt(3.0) * cell, 2)
            return pieces, info
        cell *= float(grow)
    raise ValueError("no cell size up to {:.1f} mm keeps the pieces within {} pieces and {} points: {}".format(
        cell / grow, max_pieces, max_points, tried))


_PIECES_MEMO: dict = {}


def part_collision_pieces(stl_path, cell_mm: float = MESH_PIECE_MM, max_pieces: int = MESH_PIECES_MAX,
                          max_points: int = MESH_PIECE_POINTS_MAX):
    """mesh_collision_pieces of an STL part (welded), memoised per file (path and bytes, SHA-256) and budget."""
    import os
    from pathlib import Path
    from .statue_ops import file_sha256
    p = Path(stl_path)
    os.stat(p)                                                  # a missing file raises here, as before
    k = (str(p.resolve()), file_sha256(str(p)), float(cell_mm), int(max_pieces), int(max_points))
    if k not in _PIECES_MEMO:
        from .. import statue as S
        from . import cam
        V, F = S.weld(cam.load_stl(str(p)))
        _PIECES_MEMO.clear()                                   # one part at a time
        _PIECES_MEMO[k] = mesh_collision_pieces(V, F, cell_mm, max_pieces, max_points)
    return _PIECES_MEMO[k]


def _write_pieces_obj(path, pieces) -> None:
    """An OBJ with one object per convex piece (a triangle fan over its vertices: the loader keeps the vertices,
    the hull is made from them)."""
    lines, vi = [], 1
    for n_, V in enumerate(pieces):
        lines.append("o piece{}".format(n_))
        lines += ["v {:.5f} {:.5f} {:.5f}".format(*p) for p in V]
        lines += ["f {} {} {}".format(vi, vi + a, vi + a + 1) for a in range(1, len(V) - 1)]
        vi += len(V)
    with open(path, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")


class DeferredBackend:
    """A collision backend built when expand first needs it (SP3c): make_backend(station, cells_dir) runs at get(),
    once. program.expand with workers submits the CAM jobs before it builds the cell, so the workers generate while
    the parent loads the Tesseract cell; without workers it is built at once. The backend is the same object
    make_backend gives, used the same way, so the expansion is the same. LITHOCAM_DEFER_CELL=0: deferred_backend()
    builds at once (the old order)."""
    checks_collision = True
    kind = CellBackend               # the type get() returns

    def __init__(self, station, cells_dir):
        self._args = (station, cells_dir)
        self._be = None
        self._built = False
        self.build_s = None

    def get(self):
        if not self._built:
            import time
            t = time.perf_counter()
            self._be = make_backend(*self._args)
            self.build_s = time.perf_counter() - t
            self._built = True
        return self._be


def deferred_backend(station, cells_dir):
    """A DeferredBackend when tesseract-robotics imports (make_backend would return a CellBackend), else None, as
    make_backend. With LITHOCAM_DEFER_CELL=0 the backend is built here (make_backend)."""
    from .core import _flag
    try:
        import tesseract_robotics  # noqa: F401
    except ImportError:
        return None
    if not _flag("LITHOCAM_DEFER_CELL"):
        return make_backend(station, cells_dir)
    return DeferredBackend(station, cells_dir)


def resolve_backend(backend):
    """The backend itself, or a DeferredBackend's built one."""
    return backend.get() if isinstance(backend, DeferredBackend) else backend


def make_backend(station, cells_dir, two_axis: bool = False):
    """CellBackend when tesseract-robotics imports, else None (the caller falls back to NumpyBackend). two_axis: on a
    positioner station, both E1 and E2 are joints of the cell and the part hangs on the turn link (the reorientation
    moves between setups, positioner_plan.expand_per_setup); otherwise E1 is held at the station's tilt. The part is
    a collision obstacle: an STL as it is, a height-field .npz (a relief) as the convex tiles of
    relief_collision_tiles, an STL with station.collision_part {"mode": "pieces"} (keys cell_mm, max_pieces,
    max_points) as the conservative voxel-cell hulls of mesh_collision_pieces (backend.part_pieces reports them).
    collision_part {"prefilter": false} checks a convex-piece part without the distance-field prefilter.
    station.end_effector names a user-defined end-effector file (lithocam.endeffector): its bodies are attached to the
    cell built here (endeffector.apply_to_backend)."""
    try:
        import tesseract_robotics  # noqa: F401
    except ImportError:
        return None
    be = _make_cell_backend(station, cells_dir, two_axis)
    if getattr(station, "end_effector", ""):
        from lithocam import endeffector
        endeffector.apply_to_backend(be, endeffector.load(station.end_effector))
    return be


def _make_cell_backend(station, cells_dir, two_axis: bool = False):
    """make_backend's CellBackend for the station's part (see there)."""
    if getattr(station, "positioner", None):
        if two_axis:                     # E1 and E2 free: no fixed tilt, no turntable derived from it
            import dataclasses
            station = dataclasses.replace(station, positioner={
                k: v for k, v in station.positioner.items() if k not in ("fixed_tilt_deg", "setup_tilts")})
        else:
            from .positioner_plan import effective_station
            station = effective_station(station)
    import os
    path = str(station.part_path or "")
    if path and not os.path.isfile(path):              # Tesseract would load an empty part: refused, never planned bare
        raise PartFileMissing(path)
    if path and not path.lower().endswith((".stl", ".npz")):
        # any other file was dropped here: a cell with no part, which answers clear through the stone (audit of
        # 2026-12-06 round 8)
        raise PartFormatRefused(path, "is not an STL or a relief .npz height field, so the collision backend cannot "
                                      "load it")
    cp = dict(getattr(station, "collision_part", None) or {})
    pre = prefilter_setting(station)
    if path.lower().endswith(".npz"):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            obj = str(Path(d) / "relief_tiles.obj")
            _write_pieces_obj(obj, relief_collision_tiles(path))
            return CellBackend(station.robot, cells_dir, station.spindle_model(), obj, station.work_frame(),
                               station.turntable, part_convex=True, prefilter=pre,
                               positioner=getattr(station, "positioner", None))
    stl = path if path.lower().endswith(".stl") else ""
    if stl and str(cp.get("mode", "mesh")) == "pieces":
        import tempfile
        from pathlib import Path
        pieces, info = part_collision_pieces(stl, float(cp.get("cell_mm", MESH_PIECE_MM)),
                                             int(cp.get("max_pieces", MESH_PIECES_MAX)),
                                             int(cp.get("max_points", MESH_PIECE_POINTS_MAX)))
        with tempfile.TemporaryDirectory() as d:
            obj = str(Path(d) / "part_pieces.obj")
            _write_pieces_obj(obj, pieces)
            be = CellBackend(station.robot, cells_dir, station.spindle_model(), obj, station.work_frame(),
                             station.turntable, part_convex=True, prefilter=pre,
                               positioner=getattr(station, "positioner", None))
        be.part_pieces = info
        return be
    return CellBackend(station.robot, cells_dir, station.spindle_model(), stl, station.work_frame(),
                       station.turntable, prefilter=pre, positioner=getattr(station, "positioner", None))


def prefilter_setting(station) -> bool:
    """The station's choice of the distance-field prefilter: collision_part {"prefilter": false} turns it off for
    this station (default on). LITHOCAM_COLLISION_FIELD=0 turns it off for every station."""
    cp = getattr(station, "collision_part", None) or {}
    v = cp.get("prefilter", True) if isinstance(cp, dict) else True
    if isinstance(v, str):
        return v.strip().lower() not in ("0", "off", "false", "no")
    return bool(v)


EDGE_CACHE_BYTES = 512 * 2 ** 20     # ladder: edge weights kept between lazy re-solves (bytes); the rest recomputed


@dataclass
class LadderResult:
    joints: List[np.ndarray]                 # one configuration per solved rung, in rung order
    rungs: List[int]                         # rung index of each configuration
    choice: List[int]                        # chosen candidate pose per solved rung
    missing: List[int] = field(default_factory=list)   # rungs with no collision-free solution
    breaks: List[int] = field(default_factory=list)    # rungs where the path had to restart (a jump)
    max_step: float = 0.0
    nodes: int = 0
    collisions_rejected: int = 0
    ext: List[float] = field(default_factory=list)     # external-axis value (table angle, rad) per solved rung
    max_ext_step: float = 0.0
    node: List[int] = field(default_factory=list)      # node row per solved rung in its layer (internal)


def ladder(rungs: Sequence[Sequence[np.ndarray]], backend, seed: Optional[Sequence[float]] = None,
           max_step: float = math.radians(25), check_collision: bool = True, ext=None, ext_seed=None,
           ext_max_step: float = math.inf, ext_weight: float = 1.0, node_cost=None, _resume: bool = True,
           branches=None) -> LadderResult:
    """_ladder_solve through the piece store (studio.reuse, W4) when reuse is on and the piece has a complete key."""
    from . import reuse
    return reuse.ladder_call(lambda: _ladder_solve(rungs, backend, seed, max_step, check_collision, ext, ext_seed,
                                                   ext_max_step, ext_weight, node_cost, _resume, branches),
                             rungs, backend, seed, max_step, check_collision, ext, ext_seed, ext_max_step,
                             ext_weight, node_cost, branches)


def _ladder_solve(rungs, backend, seed=None, max_step=math.radians(25), check_collision=True, ext=None,
                  ext_seed=None, ext_max_step=math.inf, ext_weight=1.0, node_cost=None, _resume=True,
                  branches=None) -> LadderResult:
    """rungs[k] = candidate tool0 poses (4x4) of path point k. Returns the least-motion joint path.

    `branches`: only nodes of these closed-form IK branch codes (studio.analytic_ik, 0..7); None = every branch.
    It needs the backend's closed form (ik_layer_fn); without one it raises ValueError (never silently ignored).

    `ext[k][c]`: the external-axis value (turntable angle, radians) candidate c of rung k was built for; None = no
    external axis. With it a node is (arm joints, table angle): an edge needs the arm step <= max_step and the table
    step <= ext_max_step, and costs the summed squared arm steps plus ext_weight times the squared table step.
    `ext_seed` is the table angle before the first rung. `node_cost(Q) -> (n,)`: an extra cost per node (e.g. a
    penalty near a wrist singularity), added once for every rung on the path.

    Collision checks are lazy: the graph is built from IK alone, the least-motion path is found, only the nodes on
    it are checked, colliding nodes are removed and the search repeats until the path is clear. A collision check
    costs far more than a graph edge, and most nodes are never on the best path."""
    seed = None if seed is None else np.asarray(seed, dtype=float)
    layers = []                                          # per rung: (Q (n, dof), cand idx (n,), table (n,)|None)
    prev_hint = seed
    if branches is None:
        layer_fn = backend.ik_layer_fn(rungs) if hasattr(backend, "ik_layer_fn") else None   # closed form, batched
    else:
        layer_fn = backend.ik_layer_fn(rungs, branches=branches) if hasattr(backend, "ik_layer_fn") else None
        if layer_fn is None and any(len(r) for r in rungs):
            raise ValueError("ladder: branches need the closed-form IK of the backend")
    COUNTS["ladder_calls"] += 1
    COUNTS["rungs"] += len(rungs)
    npose = sum(len(r) for r in rungs)
    COUNTS["candidate_poses"] += npose
    if layer_fn is not None:
        COUNTS["ik_batched_poses"] += npose
    for k, poses in enumerate(rungs):
        if layer_fn is not None:
            Q, I = layer_fn(k, prev_hint)
            qs = Q if len(Q) else []
        else:
            qs, idx = [], []
            for c, T in enumerate(poses):
                COUNTS["ik_calls"] += 1
                for q in backend.ik(T, prev_hint):
                    qs.append(q)
                    idx.append(c)
            Q, I = (np.asarray(qs), np.asarray(idx)) if qs else (None, None)
        if len(qs):
            layers.append((Q, I, None if ext is None else np.asarray(ext[k], dtype=float)[I],
                           None if node_cost is None else np.asarray(node_cost(Q), dtype=float)))
            prev_hint = Q[0] if prev_hint is None else Q[np.argmin(np.abs(Q - prev_hint).max(1))]
        else:
            layers.append((None, None, None, None))
    nodes = sum(len(L[0]) for L in layers if L[0] is not None)
    COUNTS["nodes"] += nodes
    lazy = check_collision and backend.checks_collision
    checked = {}                                         # (rung, joint bytes, table) -> collides
    rejected = 0
    eseed = None if ext is None or ext_seed is None else float(ext_seed)
    # Edge weights between rungs j-1 and j. The lazy collision loop re-solves the graph after removing colliding
    # nodes, and the weights of the nodes still alive do not change, so they are cached; but a cache of every rung
    # pair grows as rungs x nodes^2 (a full relief: 0.3 M rungs x 70^2 nodes x 8 bytes = 12 GB, the 5.4 and 20.8 GB
    # expansions of 2026-11-14), so it holds EDGE_CACHE_BYTES at most and the rest is recomputed when needed. A
    # re-solve also restarts at the first rung that lost a node (`memo`): the runs before it are unchanged.
    full = list(layers)
    alive = [None if L[0] is None else np.arange(len(L[0])) for L in layers]
    wcache = {}
    budget = [int(EDGE_CACHE_BYTES) if lazy else 0]       # one solve without collision checks: nothing to keep

    def edge(j):
        W = wcache.get(j)
        if W is None:
            if alive[j - 1] is not None and alive[j] is not None and (
                    len(alive[j - 1]) < len(full[j - 1][0]) or len(alive[j]) < len(full[j][0])):
                # nodes were removed: the weights of the alive ones only (the same values as the full matrix's)
                return _edge_w(full[j - 1][0][alive[j - 1]], full[j][0][alive[j]],
                               None if full[j - 1][2] is None else full[j - 1][2][alive[j - 1]],
                               None if full[j][2] is None else full[j][2][alive[j]], max_step, ext_max_step,
                               ext_weight)
            W = _edge_w(full[j - 1][0], full[j][0], full[j - 1][2], full[j][2], max_step, ext_max_step, ext_weight)
            if W.nbytes <= budget[0]:
                wcache[j] = W
                budget[0] -= W.nbytes
            else:
                return W
        return W[np.ix_(alive[j - 1], alive[j])]

    memo = {} if _resume and lazy else None
    first = 0
    batch = lazy and _ladder_batch()
    for _ in range(500):
        res = _solve_layers(layers, seed, max_step, eseed, ext_max_step, ext_weight, edge, memo, first)
        COUNTS["solves"] += 1
        if not lazy:
            break
        bad = {}
        if batch:
            # M3.2: the round's path nodes not checked before, in path order, in one array call (a rung is on the
            # path once, so no node twice); the same answers as the loop below, so `checked` and the counters too
            todo = []
            for r, q, n in zip(res.rungs, res.joints, res.node):
                e = None if ext is None else float(layers[r][2][n])
                key = (r, np.asarray(q, dtype=float).tobytes(), e)
                if key not in checked:
                    todo.append((key, q, e))
            if todo:
                mask = collides_many(backend, np.asarray([t[1] for t in todo], dtype=float),
                                     None if ext is None else np.asarray([t[2] for t in todo], dtype=float))
                for (key, _, _), h in zip(todo, mask):
                    checked[key] = bool(h)
                COUNTS["collision_queries"] += len(todo)
                COUNTS["collision_hits"] += int(np.count_nonzero(mask))
        for r, q, n in zip(res.rungs, res.joints, res.node):
            e = None if ext is None else float(layers[r][2][n])
            key = (r, np.asarray(q, dtype=float).tobytes(), e)
            if key not in checked:
                checked[key] = collides(backend, q, e)
                COUNTS["collision_queries"] += 1
                COUNTS["collision_hits"] += bool(checked[key])
            if checked[key]:
                bad.setdefault(r, []).append(n)
        if not bad:
            break
        first = min(bad)
        for r, rows in bad.items():
            Q, idx, E, C = layers[r]
            keep = np.setdiff1d(np.arange(len(Q)), rows)
            rejected += len(rows)
            layers[r] = (Q[keep], idx[keep], None if E is None else E[keep], None if C is None else C[keep]) \
                if len(keep) else (None, None, None, None)
            alive[r] = alive[r][keep] if len(keep) else None
    res.nodes = nodes
    res.collisions_rejected = rejected
    return res


def _edge_w(Qa, Qb, Ea, Eb, max_step, ext_max_step=math.inf, ext_weight=1.0) -> np.ndarray:
    """(na, nb) cost of every edge between two rungs; inf where a step is above its limit.

    SP2: one C++ call (lc.ladder_edge_weights, the same arithmetic, bit for bit) when the core has it and
    LITHOCAM_SP2_VECTOR is not 0; the numpy code below otherwise."""
    from .core import _flag, lc, threads
    if hasattr(lc, "ladder_edge_weights") and _flag("LITHOCAM_SP2_VECTOR"):
        ext = Ea is not None and Eb is not None
        Qa_ = np.ascontiguousarray(Qa, dtype=float)
        return np.asarray(lc.ladder_edge_weights(
            Qa_, np.ascontiguousarray(Qb, dtype=float),
            np.ascontiguousarray(Ea, dtype=float) if ext else None, np.ascontiguousarray(Eb, dtype=float) if ext else None,
            float(max_step), float(ext_max_step), float(ext_weight), threads(len(Qa_) * len(Qb) // 8)))
    d = Qb[None, :, :] - Qa[:, None, :]
    step = np.abs(d).max(axis=2)
    if Ea is not None and Eb is not None:
        de = Eb[None, :] - Ea[:, None]
        return np.where((step <= max_step) & (np.abs(de) <= ext_max_step + 1e-12),
                        np.sum(d * d, axis=2) + ext_weight * de * de, np.inf)
    return np.where(step <= max_step, np.sum(d * d, axis=2), np.inf)


def _relax_kernel():
    """(lc.ladder_relax, threads function) when the core has it and LITHOCAM_LADDER_FUSED is not 0 (and the SP2 C++
    edge weights are on: the fused step computes those weights), else (None, None)."""
    from .core import _flag, lc, threads
    if hasattr(lc, "ladder_relax") and _flag("LITHOCAM_LADDER_FUSED") and _flag("LITHOCAM_SP2_VECTOR") and \
            hasattr(lc, "ladder_edge_weights"):
        return lc.ladder_relax, threads
    return None, None


def _solve_layers(layers, seed, max_step, ext_seed=None, ext_max_step=math.inf, ext_weight=1.0,
                  edge=None, memo=None, resume: int = 0) -> LadderResult:
    """Least-cost runs over the layers. `edge(j)`: the weight matrix between layers j-1 and j (cached by the
    caller); None = computed here.

    `memo` (a dict the caller keeps between calls, or None) holds the forward pass of the last call: per rung its
    run start, its cost and back pointers, the picks. With `resume` = the first rung whose nodes changed since that
    call, the runs before it and the part of its run before it are taken from the memo (they are unchanged) and
    the pass restarts there; the result is the one of a pass from rung 0.

    SP3c: each forward step runs in one C++ call (lc.ladder_relax: the edge weights, the sums and numpy's argmin rule
    in one pass, no (na, nb) weight matrix), bit for bit the numpy step; `edge` is then not used. LITHOCAM_LADDER_FUSED=0
    or a core without the call keeps the step below."""
    n = len(layers)
    relax, rthreads = _relax_kernel()
    if memo is None:
        memo = {}
    use = resume > 0 and memo.get("n") == n and memo.get("run_of") is not None and memo["run_of"][resume] >= 0
    if not use:
        memo.clear()
        memo.update(n=n, run_of=np.full(n, -1, dtype=np.int64), cost=[None] * n, back=[None] * n,
                    start={}, picks={})
    picks_by = {}
    k = 0
    start = seed
    estart = ext_seed
    resume_run = None
    if use:
        k0 = int(memo["run_of"][resume])
        picks_by = {r: p for r, p in memo["picks"].items() if r < k0}
        start, estart = memo["start"][k0]
        k = k0
        if resume > k0:
            resume_run = resume
    while k < n:
        if layers[k][0] is None:
            memo["run_of"][k] = -1
            k += 1
            continue
        memo["start"][k] = (start, estart)
        if resume_run is not None:
            # the run's rungs before `resume` are unchanged: their costs and back pointers from the memo
            run = list(range(k, resume_run))
            back = [memo["back"][r] for r in run[1:]]
            cost = memo["cost"][resume_run - 1]
            j = resume_run
            resume_run = None
        else:
            # one run of consecutive rungs connected by steps <= max_step
            Q0 = layers[k][0]
            cost = np.zeros(len(Q0)) if start is None else np.sum((Q0 - start) ** 2, axis=1)
            if layers[k][3] is not None:
                cost = cost + layers[k][3]
            if layers[k][2] is not None and estart is not None:
                cost = cost + ext_weight * (layers[k][2] - estart) ** 2
            memo["run_of"][k], memo["cost"][k], memo["back"][k] = k, cost, None
            back = []
            run = [k]
            j = k + 1
        while j < n and layers[j][0] is not None:
            Qb = layers[j][0]
            if relax is not None:
                # SP3c: the step below in one C++ pass, no weight matrix (lc.ladder_relax; bit for bit)
                La = layers[run[-1]]
                Qa_ = np.ascontiguousarray(La[0], dtype=float)
                Qb_ = np.ascontiguousarray(Qb, dtype=float)
                ext_ = La[2] is not None and layers[j][2] is not None
                new, arg = relax(np.ascontiguousarray(cost, dtype=float), Qa_, Qb_,
                                 np.ascontiguousarray(La[2], dtype=float) if ext_ else None,
                                 np.ascontiguousarray(layers[j][2], dtype=float) if ext_ else None,
                                 None if layers[j][3] is None else np.ascontiguousarray(layers[j][3], dtype=float),
                                 float(max_step), float(ext_max_step), float(ext_weight),
                                 rthreads(len(Qa_) * len(Qb_) // 32))
                new, arg = np.asarray(new), np.asarray(arg, dtype=np.intp)
            else:
                w = edge(j) if edge is not None else _edge_w(layers[run[-1]][0], Qb, layers[run[-1]][2],
                                                             layers[j][2], max_step, ext_max_step, ext_weight)
                tot = cost[:, None] + w
                if layers[j][3] is not None:
                    tot = tot + layers[j][3][None, :]
                arg = np.argmin(tot, axis=0)
                new = tot[arg, np.arange(len(Qb))]
            if not np.isfinite(new).any():
                break                                    # no continuation: break here
            back.append(arg)
            cost = new
            run.append(j)
            memo["run_of"][j], memo["cost"][j], memo["back"][j] = k, cost, arg.astype(np.int32)
            j += 1
        # backtrack
        node = int(np.argmin(cost))
        picks = [node]
        for arg in reversed(back):
            node = int(arg[node])
            picks.append(node)
        picks.reverse()
        for r, nd in zip(run, picks):
            picks_by[r] = nd
        last = run[-1]
        start = layers[last][0][picks[-1]]
        if layers[last][2] is not None:
            estart = float(layers[last][2][picks[-1]])
        k = j
    memo["picks"] = dict(picks_by)
    # the result, in rung order; a break is a run that starts right after a solved rung, a missing rung has no node
    res = LadderResult([], [], [])
    prev_solved = False
    for r in range(n):
        if layers[r][0] is None:
            res.missing.append(r)
            prev_solved = False
            continue
        nd = picks_by[r]
        if prev_solved and memo["run_of"][r] == r:
            res.breaks.append(r)
        res.joints.append(layers[r][0][nd])
        res.rungs.append(r)
        res.choice.append(int(layers[r][1][nd]))
        res.node.append(int(nd))
        if layers[r][2] is not None:
            res.ext.append(float(layers[r][2][nd]))
        prev_solved = True
    steps = [float(np.max(np.abs(res.joints[i] - res.joints[i - 1]))) for i in range(1, len(res.joints))]
    res.max_step = max(steps) if steps else 0.0
    if len(res.ext) > 1:
        res.max_ext_step = float(np.max(np.abs(np.diff(res.ext))))
    return res
