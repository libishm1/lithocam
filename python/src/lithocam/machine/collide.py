# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The Tesseract collision cell of a machine chain.

`MachineCell` writes the chain's cell files (lithocam.machine.urdf.write_cell) and loads them into a
lithocam.robot.Cell: the same collision path as the robot cells, no second one. Joint values are the chain's (mm and
degrees, a sequence in `Chain.moving()` order or a mapping). The moving joints on the path from the world to `tool0`
are the cell's kinematic group. Every other moving joint (a trolley, a turntable, the second column of a wire saw)
is set by name through the cell's external-axis list, per sample, so each of them may move inside a cut.

Rules:
- Bodies of one rigid group and of adjacent groups are never checked (the SRDF, urdf.disabled_pairs).
- A body marked `cutting` (a blade rim, a wire) may touch the classes `stock` and `bed` only while the cut mode is
  on. With the cut mode off that contact is a collision.
- An obstacle is not checked against the bodies and obstacles of the rigid group it is fixed to (it stands on it).
- A chain without bodies, or cell files that Tesseract does not load, are not checked. The queries then refuse with
  `collision_not_checked`. They never answer "free".
- A joint value that is not a finite number (NaN, infinity, a bool) is refused with `value_not_finite` before
  Tesseract sees it. Tesseract reports no contact for a NaN pose; that never reads as "free" here.

Risk 1 of the design, tested 2026-11-28 with tesseract_robotics 0.35.0: a kinematic group of five joints is
accepted, and so is a group that is one branch of a tree. The fallback (the state solver without a kinematic group)
was not needed and is not written.

Needs tesseract-robotics.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .. import robot
from .chain import Chain
from .refusal import MachineError, MachineRefused, Refusal, refuse
from .urdf import body_link, disabled_pairs, frame_link, q_si, rigid_groups, write_cell

CUT_CLASSES = ("stock", "bed")


class MachineCell:
    """Collision checks of one machine. `cells_dir`: where the generated cell files go (default: the user cache)."""

    def __init__(self, chain: Chain, cells_dir=None):
        self.chain = chain
        self.cut_mode = False
        self.cell: Optional[robot.Cell] = None
        self.not_checked: Optional[str] = None           # why nothing is checked, or None
        self._class: Dict[str, Tuple[str, bool]] = {body_link(b.link, b.name): (b.cls, b.cutting)
                                                    for b in chain.bodies}
        self._group: Dict[str, str] = {body_link(b.link, b.name): rigid_groups(chain)[b.link] for b in chain.bodies}
        self._never = {frozenset(p) for p in disabled_pairs(chain)}
        self._obstacles: Dict[str, str] = {}             # obstacle link -> class
        names = [j.name for j in chain.moving()]
        self._gi: List[int] = []
        self._ei: List[int] = []
        if not chain.bodies:
            self.not_checked = "the machine file lists no bodies"
            return
        path = write_cell(chain, cells_dir)
        try:
            self.cell = robot.Cell(chain.id, cells_dir=path.parent)
        except RuntimeError as e:
            self.not_checked = "Tesseract did not load the cell files in {}: {}".format(path.parent, e)
            return
        group = list(self.cell.joint_names)
        if any(n not in names for n in group):
            raise MachineError("the cell's joints {} are not the chain's {}".format(group, names))
        self._gi = [names.index(n) for n in group]
        ext = [n for n in names if n not in group]
        self._ei = [names.index(n) for n in ext]
        self.cell.ext_joints = ext                       # set by name with the group joints, per sample
        self.cell.ext_values = np.zeros(len(ext))

    # ------------------------------------------------------------ state
    @property
    def checked(self) -> bool:
        return self.not_checked is None

    def _refusal(self) -> Refusal:
        return refuse("collision_not_checked", "collision of machine {} is not checked: {}".format(
            self.chain.id, self.not_checked), machine=self.chain.id, why=self.not_checked)

    def _require(self) -> robot.Cell:
        if self.cell is None:
            raise MachineRefused(self._refusal())
        return self.cell

    def _split(self, q):
        a = q_si(self.chain, q)
        return a[self._gi], (a[self._ei] if self._ei else None)

    def class_of(self, link: str) -> str:
        """The class of a body link or an obstacle, "" for any other link."""
        if link in self._class:
            return self._class[link][0]
        return self._obstacles.get(link, "")

    # ------------------------------------------------------------ scene
    def _parent_link(self, parent: str) -> str:
        if parent == "world" or parent in self.chain.joints:
            return parent
        if parent in self.chain.frames:
            return frame_link(parent)
        raise MachineError("parent {!r} is not \"world\", a link or a frame of this machine".format(parent))

    def add_obstacle(self, name: str, cls: str, box=None, mesh=None, frame=None, parent: str = "world") -> None:
        """A fixed obstacle of class `cls` (stock, part, fixture, ...). `box`: sizes (x, y, z) in mm, centred on the
        obstacle frame. `mesh`: an STL file in mm. `frame`: the obstacle frame in the parent, 4x4 with the
        translation in mm (None: the parent frame). `parent`: "world", a chain link or a frame name ("work"); an
        obstacle on a moving link moves with it."""
        from tesseract_robotics.tesseract_environment import AddLinkCommand
        from tesseract_robotics.tesseract_scene_graph import Collision, Joint, JointType_FIXED, Link, Visual
        cell = self._require()
        if not isinstance(cls, str) or not cls:
            raise MachineError("an obstacle needs a class (stock, part, fixture, ...)")
        if (box is None) == (mesh is None):
            raise MachineError("an obstacle is a box or a mesh: give one of them")
        if name in {str(n) for n in cell.env.getLinkNames()}:
            raise MachineError("the cell already has a link named {!r}".format(name))
        plink = self._parent_link(parent)
        if box is not None:
            from tesseract_robotics.tesseract_geometry import Box
            size = np.asarray(box, dtype=float).reshape(-1)
            if len(size) != 3 or not np.all(size > 0):
                raise MachineError("a box obstacle needs three positive sizes in mm")
            geoms = [Box(*(size * 1e-3).tolist())]
        else:
            from tesseract_robotics.tesseract_geometry import createMeshFromPath
            ms = createMeshFromPath(str(mesh), np.array([1e-3, 1e-3, 1e-3], dtype=np.float64))
            geoms = [ms[i] for i in range(len(ms))]
            if not geoms:
                raise MachineError("no mesh in {}".format(mesh))
        M = np.eye(4) if frame is None else np.asarray(frame, dtype=float).reshape(4, 4).copy()
        if not np.all(np.isfinite(M)):
            raise MachineError("the obstacle frame holds a value that is not a finite number")
        M[:3, 3] *= 1e-3
        link = Link(name)
        for g in geoms:
            c, v = Collision(), Visual()
            c.geometry, v.geometry = g, g
            link.collision.push_back(c)
            link.visual.push_back(v)
        j = Joint(name + "_joint")
        j.parent_link_name = plink
        j.child_link_name = name
        j.type = JointType_FIXED
        j.parent_to_joint_origin_transform = robot._iso(M)
        if not cell.env.applyCommand(AddLinkCommand(link, j)):
            raise RuntimeError("could not add obstacle " + name)
        cell.obstacles.append(name)
        # the rigid group the obstacle is fixed to: it stands on those bodies and beside those obstacles
        base = self.chain.frames[parent].link if parent in self.chain.frames else parent
        gid = rigid_groups(self.chain)[base]
        for other, g in self._group.items():
            if g == gid:
                cell.allow_collision(name, other, "fixed to it")
        self._group[name] = gid
        self._obstacles[name] = cls
        if self.cut_mode and cls in CUT_CLASSES:
            self._cut_pairs(True, only=name)
        cell._mgr = None

    def _cut_pairs(self, on: bool, only: Optional[str] = None) -> None:
        from tesseract_robotics.tesseract_common import AllowedCollisionMatrix
        from tesseract_robotics.tesseract_environment import (ModifyAllowedCollisionsCommand,
                                                              ModifyAllowedCollisionsType_ADD,
                                                              ModifyAllowedCollisionsType_REMOVE)
        cell = self._require()
        cutting = [n for n, (_, cut) in self._class.items() if cut]
        targets = [n for n, (c, cut) in self._class.items() if c in CUT_CLASSES and not cut]
        targets += [n for n, c in self._obstacles.items() if c in CUT_CLASSES]
        if only is not None:
            targets = [only]
        acm = AllowedCollisionMatrix()
        n = 0
        for a in cutting:
            for b in targets:
                if frozenset((a, b)) in self._never or self._group.get(a) == self._group.get(b):
                    continue                    # never checked anyway: not this rule's pair to add or remove
                acm.addAllowedCollision(a, b, "the cut")
                n += 1
        if n:
            cell.env.applyCommand(ModifyAllowedCollisionsCommand(
                acm, ModifyAllowedCollisionsType_ADD if on else ModifyAllowedCollisionsType_REMOVE))
        cell._mgr = None

    def set_cut_mode(self, on: bool) -> None:
        """Cut mode on: bodies marked `cutting` may touch the classes stock and bed. Off: that contact is a
        collision again."""
        self._require()
        on = bool(on)
        if on != self.cut_mode:
            self._cut_pairs(on)
            self.cut_mode = on

    # ------------------------------------------------------------ queries
    def in_collision_many(self, Q) -> np.ndarray:
        """True per sample when a body touches another body or an obstacle that it may not touch. `Q`: rows of
        joint values (mm, deg) in `Chain.moving()` order, or a list of mappings. Refuses (`collision_not_checked`)
        when nothing can be checked, and (`value_not_finite`) when a value is not a finite number."""
        cell = self._require()
        A = np.array([q_si(self.chain, q) for q in Q], dtype=float).reshape(-1, len(self.chain.moving()))
        if not len(A):
            return np.zeros(0, bool)
        return np.asarray(cell.in_collision_many(A[:, self._gi], ext=A[:, self._ei] if self._ei else None), bool)

    def in_collision_swept(self, qa, qb) -> bool:
        """True when a body touches something on the way from qa to qb (lithocam.robot.Cell.in_collision_swept:
        each moving shape cast between its two poses; meant for short steps)."""
        cell = self._require()
        ga, ea = self._split(qa)
        gb, eb = self._split(qb)
        return bool(cell.in_collision_swept(ga, gb, ext_a=ea, ext_b=eb))

    def first_contact(self, q) -> Optional[Refusal]:
        """None when the sample is free, else a `collision` refusal naming the two links and their classes. A
        machine that cannot be checked gives `collision_not_checked`, and a sample with a value that is not a
        finite number gives `value_not_finite`: never None."""
        from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                            ContactTestType_FIRST)
        if self.cell is None:
            return self._refusal()
        cell = self.cell
        try:
            g, e = self._split(q)
        except MachineRefused as ex:
            if ex.refusal.code != "value_not_finite":
                raise
            return ex.refusal                   # NaN is never "free"
        if not cell.in_collision(g, ext=e):
            return None
        names = cell.joint_names + cell.ext_joints
        cell._solver.setState(names, np.concatenate([g, e]) if e is not None else g)
        state = cell._solver.getState()
        cell._mgr.setCollisionObjectsTransform(state.link_transforms)
        res = ContactResultMap()
        cell._mgr.contactTest(res, ContactRequest(ContactTestType_FIRST))
        vec = ContactResultVector()
        res.flattenMoveResults(vec)
        a, b = (str(vec[0].link_names[0]), str(vec[0].link_names[1])) if len(vec) else ("", "")
        return refuse("collision", "{} ({}) touches {} ({}){}".format(
            a, self.class_of(a) or "no class", b, self.class_of(b) or "no class",
            " with the cut mode on" if self.cut_mode else ""),
            a=a, b=b, class_a=self.class_of(a), class_b=self.class_of(b), cut_mode=self.cut_mode,
            q=self.chain.q_dict(q))
