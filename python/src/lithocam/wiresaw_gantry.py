# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""5-axis gantry diamond wire saw, layout `xyuvc` with an indexed turntable (simulation only).

The machine: two columns, a wire-wheel carriage on each with its own height, the straight wire between them, and the
block on a rail trolley with a turntable. The axes are `trolley` (X, the block on the rail), `height` (Y, the carriage
on column 0), `trolley2` (U, column 1 offset along the rail: wire yaw; optional), `height2` (V, the carriage on
column 1) and `table` (C, the turntable). The geometry is the chain of the machine file (lithocam.machine,
docs/MACHINES.md), with the frames `wire0`, `wire1` and `work` and the span `wire`. Lengths mm, angles degrees.

    machine, chain = load("examples/wiresaw_machines/example_gantry_xyuvc.json")
    rules = GantryRules(table_candidates_deg=(0.0, 90.0), x_tol=..., end_margins=None, park=None,
                        sweep=SweepRules(...), chord=ChordRules(...))
    gp = plan(groups, order, leads, machine, chain, part_on_table, rules, stock, part_mesh, fixture_sdf, feed)
    gp.refusals                      # typed refusals; empty when every check passed
    texts, rb = write_checked(gp)    # G-code (lithocam.wiresaw_cnc) and its read-back through the chain

What the words mean (checked on the chain at load, never assumed): X, Y are the wire end at column 0 and U, V the
wire end at column 1, along the rail and in height, relative to the table axis and the work origin; C is the table
angle. With C = 0 and the same placement the rows equal those of `wiresaw_cnc.ruled_face_setup`.

Mapping a sweep (`sweep_axes`). Each ruling of a lithocam.wireplan group, and each lead ruling of
lithocam.wireplan.leads, is moved by the wire radius along its kerf normal, placed on the table by `part_on_table`,
turned by the row's table angle and cut by the two carriage planes: the joint values follow exactly (the chain is
affine in its prismatic joints once the table angle is fixed). The wire ends, the tilt and the yaw are then read back
from the chain's forward kinematics. Every row carries its own table angle. This layout indexes the table, so a sweep
whose rows differ is refused (`table_move_in_cut`): the rule is a check on the data, not an assumption of the maths
of the mapping. The collision tests of `check_sweep` do rely on a constant table and run only after that check.

Refusals (lithocam.machine.refusal codes; each carries the value and the limit): `wire_tilt_limit`, `wire_yaw_limit`,
`wire_out_of_plane` (a machine without trolley2), `not_monotone`, `travel_limit`, `table_move_in_cut`,
`wire_span_short`, `wire_sags_into_part`, `wire_hits_fixture`, `frame_hits_stone`, `frame_hits_part`,
`frame_hits_fixture`, `frame_near_stone`, `fixture_not_checked`, `collision_not_checked`, `table_turn_blocked`,
`collision` (a rapid between the cuts with no path that is proven clear; it names the move), `no_table_angle`,
`closed_interior`, `value_unset`, `value_not_finite`; and `sag_not_checked` of lithocam.wireplan (no part mesh).

Every posted move is checked (`plan_transit`). Between the cuts the wire is stopped and moves by rapid blocks: from
the park position to a lead-in, from a lead-out to the next lead-in at the same table angle, from a lead-out to the
park position before a table turn, and to the park position at the end. Each rapid block changes either X and U
(travel) or Y and V (heights), so each wire end and each frame body depends on one changing word, and the block is
proven for any interpolation of the control: the wire inside the hull of its four end points, a body inside the hull
of its two positions, the tilt, the yaw and every travel at every mix of the end values. The obstacles are the stone
present at that moment (the stone before the next cut), the part, the fixtures, the trolley and the table. Three
paths are tried: travel then heights, heights then travel, and a retract to the park heights. With none proven the
plan is refused (`collision`) and nothing is posted: there is no unchecked state. The one move that is not checked
is the first block of the program, to the park position. It has zero length when the operator's precondition is
met, which every file header states.

Reported, not compensated: the sag of the wire between rulings (the chord check's least distance), the wire length
and the 4-axis plane error. Wire bow, lag behind the feed and catenary sag are not modelled and nothing is added to
the path for them.

Not checked: the wheels, carriages and columns against each other; wheel swivel and the shift of the wire's tangent
point on a wheel with tilt (the wire ends are the fixed frames `wire0` and `wire1`). Distances from lithocam.wireplan
are lower bounds: a refusal can be a cut or a rapid that would have been clear, never the reverse. The stone bound of
a voxel stock cannot prove more than about its band of cells, so a lead must start well outside the stone for the
rapid to it to be proven. The example machine file matches no real machine.

Hulls. Every hull is built by `_hull`, which verifies that the hull holds its own points. A body moved along one of
its own edges gives collinear points, and lithocam.wireplan.hull then sometimes returns a plane that cuts the body.
For that reason the frame bodies are tested here with lithocam.wireplan.hull.hull_vs_sdf on verified hulls, row by
row, and not through lithocam.wireplan.sweep.sweep_check.

Needs numpy, and manifold3d for the hull tests of lithocam.wireplan.hull.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import wiresaw_cnc as wc
from .machine.chain import Chain, finite
from .machine.refusal import MachineError, MachineRefused, Refusal, refuse
from .wireplan._common import apply, box_sdf, cylinder_sdf, grid_sdf, jsonable, mesh_sdf, union_sdf
from .wireplan.hull import convex_hull, hull_vs_sdf
from .wireplan.pipeline import ChordRules
from .wireplan.sweep import SweepRules, chord_sag, rotational_volume, wire_band
from .wireplan.table import check_table_constant

__all__ = ["GantryRules", "SweepAxes", "GantryPlan", "WireReadBack", "load", "wire_ends", "wire_from_words",
           "sweep_axes", "choose_table", "check_sweep", "table_turn_check", "Transit", "plan_transit", "plan",
           "readback", "write_checked"]

ROLES = ("trolley", "table", "height", "trolley2", "height2")
TABLE_TOL_DEG = wc.TABLE_TOL_DEG
_EXACT = 1e-9                     # tolerance of the structure checks and the exact mapping, times the scale


# ---------------------------------------------------------------- rules
@dataclass
class GantryRules:
    """The caller's values for one job; none has a physical default.

    table_candidates_deg: table angles to try for every sweep (the two angles that put a group's mean ruling on the
    wire axis are added). x_tol: on a machine without trolley2, how far the two wire ends may differ along the rail
    (mm). end_margins: (mm at carriage 0, mm at carriage 1) of wire kept free of stone, or None for the machine
    file's; a job may ask for more, never for less. park: {joint: value} where the table turns, or None for the
    chain's park. sweep: lithocam.wireplan.sweep.SweepRules (frame clearance and hull grid). chord:
    lithocam.wireplan.pipeline.ChordRules (the wire between rulings). cylinder_segments: sides of the polygon that
    stands for a wheel or a disc; the polygon is drawn around the circle, so it contains it (a count, not a
    process value)."""
    table_candidates_deg: Sequence[float]
    x_tol: float
    end_margins: Optional[Tuple[float, float]]
    park: Optional[Dict[str, float]]
    sweep: SweepRules
    chord: ChordRules
    cylinder_segments: int = 24

    def __post_init__(self):
        self.table_candidates_deg = tuple(finite(v, "a table candidate angle") for v in self.table_candidates_deg)
        self.x_tol = finite(self.x_tol, "GantryRules.x_tol")
        if self.x_tol < 0:
            raise MachineError("GantryRules.x_tol must be >= 0")
        if self.end_margins is not None:
            em = tuple(finite(v, "GantryRules.end_margins") for v in self.end_margins)
            if len(em) != 2 or min(em) < 0:
                raise MachineError("GantryRules.end_margins is two numbers >= 0 (mm), one per wire end")
            self.end_margins = em
        if self.park is not None:
            self.park = {str(k): finite(v, "GantryRules.park[{}]".format(k)) for k, v in dict(self.park).items()}
        if not isinstance(self.sweep, SweepRules) or not isinstance(self.chord, ChordRules):
            raise MachineError("GantryRules needs sweep (wireplan.sweep.SweepRules) and chord "
                               "(wireplan.pipeline.ChordRules)")
        for k in ("sag_tol", "step"):
            v = finite(getattr(self.chord, k), "ChordRules." + k)
            if not v > 0:
                raise MachineError("ChordRules.{} must be positive".format(k))
        for k in ("max_step", "clearance", "grid_step", "min_grid_step"):
            finite(getattr(self.sweep, k), "SweepRules." + k)
        if isinstance(self.cylinder_segments, bool) or not isinstance(self.cylinder_segments, int) or \
                self.cylinder_segments < 8:
            raise MachineError("GantryRules.cylinder_segments is a whole number of at least 8")


def _unset(what: str, why: str) -> MachineRefused:
    return MachineRefused(refuse("value_unset", "{} is missing: {}".format(what, why), where=what, value=what))


# ---------------------------------------------------------------- the structure of a gantry chain
class _Geo:
    """The xyuvc structure of a chain, checked once: the joints by role, the directions of the rail, the wire depth
    and the table axis in the world, the wire ends at the zero pose, the program letters, and the bodies by side.
    A chain that does not have this structure is refused here (MachineError); nothing below assumes it unchecked."""

    def __init__(self, chain: Chain):
        self.chain = chain
        by_role = {j.role: j for j in chain.moving() if j.role is not None}
        for r in ("trolley", "table", "height", "height2"):
            if r not in by_role:
                raise MachineError("an xyuvc chain needs a joint with the role {!r} (roles: {})".format(r, ROLES))
        self.j = {r: by_role[r] for r in ROLES if r in by_role}
        extra = [j.name for j in chain.moving() if j.role not in ROLES]
        if extra:
            raise MachineError("the joints {} have no role of the xyuvc layout {}: a wheel swivel or a table tilt "
                               "axis is not modelled".format(extra, ROLES))
        for r, typ in (("trolley", "prismatic"), ("table", "revolute"), ("height", "prismatic"),
                       ("height2", "prismatic"), ("trolley2", "prismatic")):
            if r in self.j and self.j[r].type != typ:
                raise MachineError("the joint with the role {} must be {}".format(r, typ))
        self.has_u = "trolley2" in self.j
        for f in ("wire0", "wire1"):
            if f not in chain.frames:
                raise MachineError("an xyuvc chain needs the frame {!r} (the wire end at a carriage)".format(f))
        span = next((s for s in chain.spans if s.name == "wire"), None)
        if span is None or (span.frm, span.to) != ("wire0", "wire1"):
            raise MachineError("an xyuvc chain needs the span \"wire\" from wire0 to wire1")
        self.span_radius = float(span.radius)

        def moving(frame):
            return [j.role for j in chain._path(chain.frames[frame].link) if j.moving]
        if moving("work") != ["trolley", "table"]:
            raise MachineError("the work frame must sit on the turntable, and the turntable on the trolley "
                               "(moving joints to the work frame: {})".format(moving("work")))
        if moving("wire0") != ["height"]:
            raise MachineError("the frame wire0 must move with the height joint only (it moves with {})".format(
                moving("wire0")))
        if moving("wire1") != (["trolley2", "height2"] if self.has_u else ["height2"]):
            raise MachineError("the frame wire1 must move with trolley2 (when the machine has it) and then height2 "
                               "(it moves with {})".format(moving("wire1")))
        self.n = len(chain.moving())
        self.idx = {r: chain._index[j.name] for r, j in self.j.items()}
        T0 = chain.fk(np.zeros(self.n))
        self.scale = max(1.0, float(max(np.linalg.norm(T[:3, 3]) for T in T0.values())))

        def world_axis(j):
            return (T0[j.parent] @ j.T0)[:3, :3] @ np.asarray(j.axis)
        self.ex = world_axis(self.j["trolley"])                 # the rail
        self.ez = world_axis(self.j["table"])                   # the table axis
        if abs(float(self.ex @ self.ez)) > _EXACT:
            raise MachineError("the trolley must run square to the table axis")
        self.ey = np.cross(self.ez, self.ex)                    # the wire depth: (rail, depth, axis) is right-handed
        self.sign = {}
        for r, ref in (("height", self.ez), ("height2", self.ez), ("trolley2", self.ex)):
            if r in self.j:
                a = world_axis(self.j[r])
                if float(np.linalg.norm(np.cross(a, ref))) > _EXACT:
                    raise MachineError("the joint {} must run {}".format(
                        self.j[r].name, "along the table axis" if ref is self.ez else "along the rail"))
                self.sign[r] = float(a @ ref)
        Tw = chain._named(T0, "work")
        self.o0 = Tw[:3, 3].copy()                              # the work origin at the zero pose
        self.w0 = chain._named(T0, "wire0")[:3, 3].copy()
        self.w1 = chain._named(T0, "wire1")[:3, 3].copy()
        pa = (T0[self.j["table"].parent] @ self.j["table"].T0)[:3, 3]
        off = (self.o0 - pa) - self.ez * float((self.o0 - pa) @ self.ez)
        if float(np.linalg.norm(off)) > _EXACT * self.scale:
            raise MachineError("the work frame's origin must lie on the table axis (it is {:.6g} mm off)".format(
                float(np.linalg.norm(off))))
        self.up_work = Tw[:3, :3].T @ self.ez                   # the table axis in the work frame (constant)
        self.depth = (float((self.w0 - self.o0) @ self.ey), float((self.w1 - self.o0) @ self.ey))
        if not abs(self.depth[1] - self.depth[0]) > _EXACT * self.scale:
            raise MachineError("the two wire ends stand at the same depth: the wire has no length")
        self.spacing = abs(self.depth[1] - self.depth[0])
        self._letters()
        self._word_meaning()
        on_trolley = {j.name for j in chain.joints.values()
                      if any(p.name == self.j["trolley"].name for p in chain._path(j.name))}
        on_table = {j.name for j in chain.joints.values()
                    if any(p.name == self.j["table"].name for p in chain._path(j.name))}
        self.frame_links = [n for n in chain.joints if n not in on_trolley]      # columns, carriages, wheels
        self.part_bodies = [b for b in chain.bodies if b.link in on_trolley]       # trolley deck, turntable
        self.table_bodies = [b for b in chain.bodies if b.link in on_table]
        self.frame_bodies = [b for b in chain.bodies if b.link not in on_trolley]

    def _letters(self) -> None:
        def single(role):
            j = self.j[role]
            ls = [j.word] if j.word is not None else [k for k in (j.word_map or {}) if k != "offset"]
            if len(ls) != 1:
                raise MachineError("the joint {} (role {}) must follow one program word".format(j.name, role))
            return ls[0]
        self.letter = {"trolley": single("trolley"), "height": single("height"), "height2": single("height2"),
                       "table": single("table")}
        if self.has_u:
            j = self.j["trolley2"]
            ls = [j.word] if j.word is not None else [k for k in (j.word_map or {}) if k != "offset"]
            rest = [k for k in ls if k != self.letter["trolley"]]
            if len(rest) != 1:
                raise MachineError("the joint {} (role trolley2) must follow one word of its own, with or without "
                                   "the trolley's word".format(j.name))
            self.letter["trolley2"] = rest[0]
        if len(set(self.letter.values())) != len(self.letter):
            raise MachineError("two axes of the xyuvc chain share a program word")

    def _word_meaning(self) -> None:
        """The words must mean what the layout says: the wire ends relative to the table axis and the work origin,
        and the table angle. Proven on the chain at three poses (the word map is affine, so three poses that differ
        in every joint decide it)."""
        for seed in (0.0, 1.0, -2.5):
            q = np.array([seed * (37.0 + 11.0 * k) for k in range(self.n)])
            w = self.chain.words(q)
            T = self.chain.fk(q)
            o = self.chain._named(T, "work")[:3, 3]
            e0 = self.chain._named(T, "wire0")[:3, 3] - o
            e1 = self.chain._named(T, "wire1")[:3, 3] - o
            want = {"trolley": float(e0 @ self.ex), "height": float(e0 @ self.ez), "height2": float(e1 @ self.ez),
                    "table": float(q[self.idx["table"]])}
            if self.has_u:
                want["trolley2"] = float(e1 @ self.ex)
            for r, v in want.items():
                if abs(w[self.letter[r]] - v) > _EXACT * self.scale:
                    raise MachineError(
                        "the word {} of the chain does not have its xyuvc meaning (X, Y the wire end at column 0 "
                        "and U, V the wire end at column 1, along the rail and in height, relative to the table axis "
                        "and the work origin; C the table angle): at a test pose it reads {:.9g} where the geometry "
                        "gives {:.9g}".format(self.letter[r], w[self.letter[r]], v))

    # ---- joint values
    def q(self, trolley: float, table: float, height: float, height2: float, trolley2: float = 0.0) -> np.ndarray:
        q = np.zeros(self.n)
        q[self.idx["trolley"]], q[self.idx["table"]] = trolley, table
        q[self.idx["height"]], q[self.idx["height2"]] = height, height2
        if self.has_u:
            q[self.idx["trolley2"]] = trolley2
        return q

    def solve(self, a_work, b_work, table_deg: float) -> Optional[Dict[str, float]]:
        """The joint values that put both wire ends on the line through two points of the work frame, at a table
        angle: t0 and t1 are the trolley values that put the line on wire end 0 and on wire end 1 (with trolley2 at
        zero), h0 and h1 the heights. Exact: the chain is affine in these joints. None when the line runs square to
        the wire depth (it never meets the carriage planes)."""
        T = self.chain.fk(self.q(0.0, table_deg, 0.0, 0.0))
        Tw = self.chain._named(T, "work")
        a, b = apply(Tw, np.asarray(a_work, float)), apply(Tw, np.asarray(b_work, float))
        d = b - a
        de = float(d @ self.ey)
        if not abs(de) > 1e-12 * max(float(np.linalg.norm(d)), 1e-300):
            return None
        p0 = a + d * ((float(self.w0 @ self.ey) - float(a @ self.ey)) / de)
        p1 = a + d * ((float(self.w1 @ self.ey) - float(a @ self.ey)) / de)
        return {"t0": float((self.w0 - p0) @ self.ex), "t1": float((self.w1 - p1) @ self.ex),
                "h0": float((p0 - self.w0) @ self.ez) / self.sign["height"],
                "h1": float((p1 - self.w1) @ self.ez) / self.sign["height2"]}

    def row(self, sol: Dict[str, float], table_deg: float) -> Tuple[np.ndarray, float]:
        """(joint values, plane difference) of a solved line. With trolley2 the wire lies on the line and the
        difference is 0. Without it both ends share the trolley plane: the trolley takes the mean of the two values
        and the difference t0 - t1 (mm along the rail between the two ends of the line) is returned."""
        if self.has_u:
            u = (sol["t0"] - sol["t1"]) / self.sign["trolley2"]
            return self.q(sol["t0"], table_deg, sol["h0"], sol["h1"], u), 0.0
        return self.q(0.5 * (sol["t0"] + sol["t1"]), table_deg, sol["h0"], sol["h1"]), sol["t0"] - sol["t1"]

    def words5(self, q) -> Tuple[float, float, float, float, float]:
        """(x0, h0, x1, h1, c): the program words of joint values; x1 is x0 on a machine without trolley2."""
        w = self.chain.words(q)
        x0 = w[self.letter["trolley"]]
        return (x0, w[self.letter["height"]], w[self.letter["trolley2"]] if self.has_u else x0,
                w[self.letter["height2"]], w[self.letter["table"]])

    def ends_work(self, q) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(wire end 0, wire end 1) in the work frame and in the world, by forward kinematics."""
        T = self.chain.fk(q)
        e0, e1 = self.chain._named(T, "wire0")[:3, 3], self.chain._named(T, "wire1")[:3, 3]
        Twi = np.linalg.inv(self.chain._named(T, "work"))
        return apply(Twi, e0), apply(Twi, e1), e0, e1

    def park_q(self, park: Optional[Dict[str, float]]) -> np.ndarray:
        """The joint values of the park position (the table at 0: it is the joint that turns there)."""
        park = self.chain.park if park is None else park
        q = np.zeros(self.n)
        for r, j in self.j.items():
            if r == "table":
                continue
            if j.name not in park:
                raise _unset("park." + j.name, "the table turns only with the carriages and the trolley parked; the "
                             "machine file's chain park (or GantryRules.park) names every joint but the table")
            q[self.idx[r]] = finite(park[j.name], "the park value of joint " + j.name)
        bad = set(park) - {j.name for j in self.j.values()}
        if bad:
            raise MachineError("park names {} which are not joints of this chain".format(sorted(bad)))
        return q


def _geo(chain: Chain) -> _Geo:
    g = getattr(chain, "_gantry_geo", None)
    if g is None:
        if not isinstance(chain, Chain):
            raise MachineError("chain must be a lithocam.machine Chain")
        g = _Geo(chain)
        chain._gantry_geo = g
    return g


def _check_machine(machine: wc.MachineDef, geo: _Geo) -> None:
    """The machine definition and the chain must describe one machine."""
    if not isinstance(machine, wc.MachineDef) or machine.layout != "xyuvc":
        raise MachineError("the gantry planner needs a wiresaw_cnc.MachineDef of layout xyuvc")
    machine._validate_xyuvc()
    if set(machine.axes) != set(geo.letter):
        raise MachineError("the machine definition has the axes {} and the chain the roles {}".format(
            sorted(machine.axes), sorted(geo.letter)))
    for r, L in geo.letter.items():
        if machine.axes[r] != L:
            raise MachineError("the axis {} is the word {} in the machine definition and {} in the chain".format(
                r, machine.axes[r], L))
    if abs(machine.carriage_spacing - geo.spacing) > 1e-6:
        raise MachineError("carriage_spacing {:g} differs from the chain's distance between the wire ends "
                           "{:g}".format(machine.carriage_spacing, geo.spacing))
    if abs(machine.wire_radius - geo.span_radius) > 1e-9:
        raise MachineError("wire_diameter {:g} differs from twice the radius {:g} of the chain's span wire".format(
            machine.wire_diameter, geo.span_radius))


def load(path) -> Tuple[wc.MachineDef, Chain]:
    """(machine definition, chain) of an xyuvc machine file. The file must hold its chain."""
    machine = wc.MachineDef.load(path)
    if machine.chain is None:
        raise _unset("chain", "an xyuvc machine file holds the chain of the machine (docs/MACHINES.md)")
    chain = Chain.from_dict(machine.chain)
    _check_machine(machine, _geo(chain))
    return machine, chain


def _rigid(part_on_table) -> np.ndarray:
    if part_on_table is None:
        raise _unset("part_on_table", "the placement of the part frame on the table (4x4, mm) is required")
    _no_bool(part_on_table, "part_on_table")
    try:
        P = np.asarray(part_on_table, dtype=float)
    except (TypeError, ValueError):
        raise MachineError("part_on_table must be a 4x4 matrix")
    if P.shape != (4, 4):
        raise MachineError("part_on_table must be a 4x4 matrix")
    for v in P.reshape(-1):
        finite(float(v), "part_on_table")
    R = P[:3, :3]
    if float(np.abs(R.T @ R - np.eye(3)).max()) > 1e-9 or np.linalg.det(R) < 0 or \
            float(np.abs(P[3] - np.array([0.0, 0.0, 0.0, 1.0])).max()) > 1e-12:
        raise MachineError("part_on_table must be a rigid placement (a rotation and a translation); a mirrored or "
                           "scaled part would be cut")
    return P


def _no_bool(v, what: str) -> None:
    """A bool is not a number here: numpy would read True as 1.0 without a word."""
    if isinstance(v, (bool, np.bool_)) or (isinstance(v, np.ndarray) and v.dtype.kind in "bO" and any(
            isinstance(x, (bool, np.bool_)) for x in v.reshape(-1).tolist())):
        finite(True, what)
    elif isinstance(v, (list, tuple)):
        for x in v:
            _no_bool(x, what)


def _points(v, what: str, shape) -> np.ndarray:
    _no_bool(v, what)
    try:
        a = np.asarray(v, dtype=float).reshape(shape)
    except (TypeError, ValueError):
        raise MachineError("{} must be numbers of shape {}".format(what, shape))
    if not np.all(np.isfinite(a)):
        finite(float(a.reshape(-1)[int(np.argmin(np.isfinite(a.reshape(-1))))]), what)
    return a


def _letters_of(machine: wc.MachineDef, words: Dict[str, float]) -> Dict[str, float]:
    """Program words by letter from a mapping keyed by letter or by logical axis (wiresaw_cnc ReadBack.pos)."""
    out = {}
    for k, v in words.items():
        out[machine.axes[k] if k in machine.axes else k] = v
    return out


# ---------------------------------------------------------------- one ruling
def wire_ends(p0, p1, normal, wire_radius: float, table_deg: float, part_on_table, chain: Chain) \
        -> Tuple[float, float, float, float]:
    """(x0, h0, x1, h1): where the wire centre line of one ruling meets the two carriage planes, as program words.
    The ruling (part frame) is moved by the wire radius along its normal, placed by `part_on_table` and turned by the
    table angle. On a machine without trolley2, x1 is the X word that would put the trolley on the line at column 1:
    it differs from x0 when the line leaves the trolley plane. A line that runs square to the wire depth meets no
    carriage plane and is refused (`wire_yaw_limit`, or `wire_tilt_limit` when it stands nearer the vertical)."""
    geo = _geo(chain)
    P = _rigid(part_on_table)
    r = finite(wire_radius, "the wire radius")
    c = finite(table_deg, "the table angle")
    n = _points(normal, "the ruling normal", (3,))
    a = apply(P, _points(p0, "the ruling end p0", (3,)) + r * n)
    b = apply(P, _points(p1, "the ruling end p1", (3,)) + r * n)
    sol = geo.solve(a, b, c)
    if sol is None:
        raise MachineRefused(_square(geo, a, b, c, "the ruling"))
    x0, h0, _, h1, _ = geo.words5(geo.q(sol["t0"], c, sol["h0"], sol["h1"]))
    if geo.has_u:
        x1 = geo.words5(geo.row(sol, c)[0])[2]
    else:
        x1 = geo.words5(geo.q(sol["t1"], c, sol["h0"], sol["h1"]))[0]
    return float(x0), float(h0), float(x1), float(h1)


def _square(geo: _Geo, a, b, c: float, what: str) -> Refusal:
    T = geo.chain.fk(geo.q(0.0, c, 0.0, 0.0))
    d = geo.chain._named(T, "work")[:3, :3] @ (np.asarray(b, float) - np.asarray(a, float))
    code = "wire_tilt_limit" if abs(float(d @ geo.ez)) >= abs(float(d @ geo.ex)) else "wire_yaw_limit"
    return refuse(code, "{} runs square to the wire depth at table angle {:g}: the wire cannot span it".format(
        what, c), value=90.0, limit=None, table_deg=float(c))


def wire_from_words(words: Dict[str, float], machine: wc.MachineDef, chain: Chain, part_on_table=None) \
        -> Tuple[np.ndarray, np.ndarray]:
    """The two wire end points of one block's modal words, by the chain's forward kinematics: in the work (table)
    frame, or in the part frame when `part_on_table` is given. `words`: {letter: value} or {logical axis: value}
    (wiresaw_cnc ReadBack.pos); every word of the machine must be there. Inverts `wire_ends`."""
    geo = _geo(chain)
    _check_machine(machine, geo)
    if not isinstance(words, dict):
        raise MachineError("words is a mapping {letter or logical axis: value}")
    q = chain.joints_from_words(_letters_of(machine, words))
    e0, e1, _, _ = geo.ends_work(q)
    if part_on_table is not None:
        Pi = np.linalg.inv(_rigid(part_on_table))
        e0, e1 = apply(Pi, e0), apply(Pi, e1)
    return e0, e1


# ---------------------------------------------------------------- one sweep
@dataclass
class SweepAxes:
    """One sweep of the wire mapped to the machine. Rows are in cut order, leads included.

    rows: (n, 5) the program words x0, h0, x1, h1 and the table angle of each row. joints: (n, m) the chain's joint
    values (Chain.moving() order). lines: (n, 2, 3) the planned wire centre line (the ruling ends moved by the wire
    radius), part frame. ends: (n, 2, 3) the wire ends at the two carriages by forward kinematics, part frame.
    plane_diff: (n,) mm between the two ends of the planned line along the rail that a machine without trolley2
    cannot follow (0 with trolley2). refusals: what the mapping refused. report: values that are reported and not
    compensated. mapped is False when a ruling met no carriage plane: the arrays are then empty."""
    group: int
    table_deg: float
    kinds: List[str]
    rows: np.ndarray
    joints: np.ndarray
    lines: np.ndarray
    ends: np.ndarray
    tilt_deg: np.ndarray
    yaw_deg: np.ndarray
    plane_diff: np.ndarray
    wire_radius: float
    end_margins: Tuple[float, float]
    part_on_table: np.ndarray
    refusals: List[Refusal] = field(default_factory=list)
    report: Dict[str, object] = field(default_factory=dict)
    mapped: bool = True

    @property
    def max_tilt_deg(self) -> float:
        return float(self.tilt_deg.max()) if len(self.tilt_deg) else math.inf

    @property
    def max_yaw_deg(self) -> float:
        return float(self.yaw_deg.max()) if len(self.yaw_deg) else math.inf

    def to_dict(self) -> Dict[str, object]:
        return jsonable({"group": self.group, "table_deg": self.table_deg, "kinds": self.kinds, "rows": self.rows,
                         "joints": self.joints, "max_tilt_deg": self.max_tilt_deg, "max_yaw_deg": self.max_yaw_deg,
                         "tilt_deg": self.tilt_deg, "yaw_deg": self.yaw_deg, "plane_diff": self.plane_diff,
                         "refusals": [r.to_dict() for r in self.refusals], "report": self.report})


def _group_rows(group, leads) -> Tuple[np.ndarray, np.ndarray, List[str], Optional[Refusal]]:
    R = _points(group.R, "the rulings of group {}".format(getattr(group, "id", "")), (-1, 2, 3))
    N = _points(group.N, "the ruling normals of group {}".format(getattr(group, "id", "")), (-1, 3))
    if len(R) < 2 or len(N) != len(R):
        raise MachineError("a sweep needs at least two rulings, each with its normal")
    kinds = ["cut"] * len(R)
    if leads is None:
        return R, N, kinds, None
    if getattr(leads, "refusal", None) is not None:
        return R, N, kinds, leads.refusal
    if leads.lead_in is None or leads.lead_out is None:
        raise _unset("leads", "a lead-in and a lead-out of lithocam.wireplan.leads")
    li, lo = leads.lead_in, leads.lead_out
    R = np.concatenate([_points(li.ruling, "the lead-in ruling", (1, 2, 3)), R,
                        _points(lo.ruling, "the lead-out ruling", (1, 2, 3))])
    N = np.concatenate([_points(li.normal, "the lead-in normal", (1, 3)), N,
                        _points(lo.normal, "the lead-out normal", (1, 3))])
    return R, N, ["lead_in"] + kinds + ["lead_out"], None


def sweep_axes(group, leads, machine: wc.MachineDef, chain: Chain, table_deg, part_on_table,
               x_tol: Optional[float] = None) -> SweepAxes:
    """The axis rows of one sweep at a table angle: the group's rulings in their sweep order, with the lead-in and
    lead-out of `leads` (a lithocam.wireplan.leads LeadResult, or None for the rulings alone).

    table_deg: one angle, or one per row (the data carries an angle per row; rows that differ are refused here with
    `table_move_in_cut`, this layout indexes the table). x_tol: needed for a machine without trolley2.
    The refusals of the mapping are collected in the result, not raised: `table_move_in_cut`, `wire_out_of_plane`,
    `wire_tilt_limit`, `wire_yaw_limit`, `travel_limit` (a joint of the chain, or a word of the machine definition)
    and `not_monotone`. An input that is missing or not a finite number raises MachineRefused."""
    geo = _geo(chain)
    _check_machine(machine, geo)
    P = _rigid(part_on_table)
    Pi = np.linalg.inv(P)
    gid = int(getattr(group, "id", 0))
    R, N, kinds, lead_ref = _group_rows(group, leads)
    n = len(R)
    if table_deg is None:
        raise _unset("table_deg", "the table angle of the sweep")
    Tb = _points(table_deg, "the table angle", (-1,))
    if len(Tb) == 1:
        Tb = np.repeat(Tb, n)
    if len(Tb) != n:
        raise MachineError("table_deg holds {} angles for {} rows: give one angle or one per row".format(len(Tb), n))
    for v in Tb:
        finite(float(v), "the table angle")
    r = float(machine.wire_radius)
    refs: List[Refusal] = [] if lead_ref is None else [lead_ref]
    lines = np.stack([R[:, 0] + r * N, R[:, 1] + r * N], axis=1)
    empty = np.zeros((0,))
    base = dict(group=gid, table_deg=float(Tb[0]), kinds=kinds, wire_radius=r,
                end_margins=tuple(float(v) for v in machine.end_margins), part_on_table=P)
    rows, joints, ends, tilt, yaw, pdiff = [], [], [], [], [], []
    for k in range(n):
        a, b = apply(P, lines[k, 0]), apply(P, lines[k, 1])
        sol = geo.solve(a, b, float(Tb[k]))
        if sol is None:
            refs.append(_square(geo, a, b, float(Tb[k]), "row {} of group {}".format(k, gid)))
            return SweepAxes(rows=np.zeros((0, 5)), joints=np.zeros((0, geo.n)), lines=lines, ends=np.zeros((0, 2, 3)),
                             tilt_deg=empty, yaw_deg=empty, plane_diff=empty, refusals=refs, mapped=False, **base)
        q, diff = geo.row(sol, float(Tb[k]))
        e0, e1, g0, g1 = geo.ends_work(q)
        e = g1 - g0
        tilt.append(math.degrees(math.atan2(abs(float(e @ geo.ez)), math.hypot(float(e @ geo.ey), float(e @ geo.ex)))))
        yaw.append(math.degrees(math.atan2(abs(float(e @ geo.ex)), abs(float(e @ geo.ey)))))
        rows.append(geo.words5(q))
        joints.append(q)
        ends.append([apply(Pi, e0), apply(Pi, e1)])
        pdiff.append(abs(diff))
    rows, joints, ends = np.array(rows), np.array(joints), np.array(ends)
    tilt, yaw, pdiff = np.array(tilt), np.array(yaw), np.array(pdiff)
    ax = SweepAxes(rows=rows, joints=joints, lines=lines, ends=ends, tilt_deg=tilt, yaw_deg=yaw, plane_diff=pdiff,
                   refusals=refs, **base)
    where = "group {} at table angle {:g}".format(gid, float(Tb[0]))
    tc = check_table_constant([(gid, float(v)) for v in rows[:, 4]], TABLE_TOL_DEG)
    if tc is not None:
        refs.append(tc)
    if not geo.has_u:
        if x_tol is None:
            raise _unset("x_tol", "a machine without trolley2 needs the tolerance of the trolley plane "
                         "(GantryRules.x_tol)")
        tol = finite(x_tol, "x_tol")
        k = int(np.argmax(pdiff))
        if float(pdiff[k]) > tol:
            refs.append(refuse("wire_out_of_plane", "{}: the wire leaves its trolley plane by {:.3f} mm at row {} "
                               "(limit {:g}) and the machine has no second trolley axis".format(
                                   where, float(pdiff[k]), k, tol), group=gid, row=k, value=float(pdiff[k]),
                               limit=tol))
    k = int(np.argmax(tilt))
    if float(tilt[k]) > machine.max_wire_tilt_deg + 1e-9:
        refs.append(refuse("wire_tilt_limit", "{}: wire tilt {:.2f} degrees at row {} exceeds the machine limit "
                           "{:g}".format(where, float(tilt[k]), k, machine.max_wire_tilt_deg), group=gid, row=k,
                           value=float(tilt[k]), limit=float(machine.max_wire_tilt_deg)))
    if geo.has_u:
        k = int(np.argmax(yaw))
        if float(yaw[k]) > machine.max_wire_yaw_deg + 1e-9:
            refs.append(refuse("wire_yaw_limit", "{}: wire yaw {:.2f} degrees at row {} exceeds the machine limit "
                               "{:g}".format(where, float(yaw[k]), k, machine.max_wire_yaw_deg), group=gid, row=k,
                               value=float(yaw[k]), limit=float(machine.max_wire_yaw_deg)))
    for k in range(n):
        lim = chain.check_limits(joints[k], "{}, row {}".format(where, k))
        if lim is not None:
            lim.detail.update(group=gid, row=k)
            refs.append(lim)
            break
    names = ("trolley", "height", "trolley2", "height2", "table")
    hit = None
    for k in range(n):
        for c, ax_name in enumerate(names):
            lim = machine.limits.get(ax_name)
            if lim is not None and not (lim[0] - 1e-9 <= rows[k, c] <= lim[1] + 1e-9) and \
                    not (ax_name == "table" and machine.table_unwind == "wrap360"):
                hit = refuse("travel_limit", "{}: the word {} at {:.3f} is outside the travel {:g} to {:g} of the "
                             "machine definition (row {})".format(where, machine.axes[ax_name], rows[k, c], lim[0],
                                                                  lim[1], k), group=gid, row=k, axis=ax_name,
                             value=float(rows[k, c]), lo=float(lim[0]), hi=float(lim[1]))
                break
        if hit is not None:
            refs.append(hit)
            break
    d0, d1 = np.diff(rows[:, 0]), np.diff(rows[:, 2])
    sgn = np.sign(np.sum(d0) + np.sum(d1))
    back = (d0 * sgn < -1e-9) | (d1 * sgn < -1e-9) | ((np.abs(d0) <= 1e-9) & (np.abs(d1) <= 1e-9))
    if sgn == 0 or bool(back.any()):
        k = int(np.argmax(back)) if sgn != 0 else 0
        refs.append(refuse("not_monotone", "{}: the rows do not advance one way along the trolley (between rows {} "
                           "and {}); a wire cannot go back along the rail".format(where, k, k + 1), group=gid,
                           row=k))
    L = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    ax.report.update({"wire_length_mm": [float(L.min()), float(L.max())], "plane_diff_max_mm": float(pdiff.max()),
                      "bow": "not modelled, not compensated", "lag": "not modelled, not compensated",
                      "catenary_sag": "not modelled, not compensated"})
    return ax


# ---------------------------------------------------------------- collision checks of one sweep
def _body_points(body, segments: int) -> np.ndarray:
    """Points whose hull contains the body, in its link frame: a box by its corners; a cylinder by two polygons
    drawn around its end circles (radius r / cos(pi / k)), so the hull holds the round body."""
    if body.shape == "box":
        sx, sy, sz = body.size
        P = np.array([[a * sx / 2, b * sy / 2, c * sz / 2] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    else:
        rad, ln = body.size
        rr = rad / math.cos(math.pi / segments)
        th = 2 * math.pi * np.arange(segments) / segments
        ring = np.c_[rr * np.cos(th), rr * np.sin(th), np.zeros(segments)]
        P = np.vstack([ring + [0, 0, -ln / 2], ring + [0, 0, ln / 2]])
    return apply(body.T, P)


def _hull(points, along=None):
    """The convex hull of points (lithocam.wireplan.hull.convex_hull), checked: every input point must lie inside
    its planes, else ValueError. A body moved along one of its own edges gives collinear points, and the hull
    routine then sometimes returns a plane that cuts the body (measured: 1 of 400 prisms moved along their axis left
    an input point 595 mm outside). A test on such a hull could pass where the body is not clear. So points that lie
    between two others on a line along `along` (the move) are left out first, and the result is verified."""
    P = np.unique(np.round(np.asarray(points, float).reshape(-1, 3), 9), axis=0)
    scale = max(float(np.max(np.ptp(P, axis=0))), 1.0)
    if along is not None and float(np.linalg.norm(along)) > 1e-12 * scale:
        t = np.asarray(along, float) / float(np.linalg.norm(along))
        sv = P @ t
        key = np.round((P - sv[:, None] * t) / (1e-7 * scale)).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        keep = np.zeros(len(P), bool)
        for g in range(int(inv.max()) + 1):
            idx = np.nonzero(inv == g)[0]
            keep[idx[np.argmin(sv[idx])]] = keep[idx[np.argmax(sv[idx])]] = True
        P = P[keep]
    h = convex_hull(P)
    out = float(h.outside_by(np.asarray(points, float).reshape(-1, 3)).max())
    if not out <= 1e-6 * scale + 1e-6:
        raise ValueError("the hull of the swept points is not reliable: a point lies {:.3g} outside it".format(out))
    return h


def _body_sdf(body, M: np.ndarray) -> Callable:
    """Exact signed distance of a box or cylinder body whose own frame sits at M (4x4) in the query frame."""
    Mi = np.linalg.inv(M)
    if body.shape == "box":
        h = np.asarray(body.size, float) / 2
        f = box_sdf(-h, h)
    else:
        rad, ln = body.size
        f = cylinder_sdf([0.0, 0.0, -ln / 2], [0.0, 0.0, 1.0], rad, ln)
    return lambda Q: f(apply(Mi, np.atleast_2d(np.asarray(Q, float))))


def _in_part(sdf: Optional[Callable], P: np.ndarray) -> Optional[Callable]:
    """A signed distance given in the table frame, as a function of points of the part frame."""
    if sdf is None:
        return None
    return lambda Q: sdf(apply(P, np.atleast_2d(np.asarray(Q, float))))


def _wire_pose(a, b, up) -> np.ndarray:
    """A frame with its origin at a and its x axis towards b; y is level (square to `up`), so neighbouring poses
    differ by the turn of the wire alone."""
    x = (b - a) / float(np.linalg.norm(b - a))
    y = np.cross(up, x)
    y /= float(np.linalg.norm(y))
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, np.cross(x, y), a
    return T


def _dense(geo: _Geo, axes: SweepAxes, step: float) -> Tuple[np.ndarray, np.ndarray]:
    """(wire ends (m, 2, 3) in the part frame, row parameter (m,)): the rows with samples between them, taken in
    joint space as the machine interpolates a block, so that no wire end moves more than `step` from one sample to
    the next. Each sample is the chain's forward kinematics."""
    Pi = np.linalg.inv(axes.part_on_table)
    E, par = [axes.ends[0]], [0.0]
    for k in range(len(axes.rows) - 1):
        mv = float(max(np.linalg.norm(axes.ends[k + 1, 0] - axes.ends[k, 0]),
                       np.linalg.norm(axes.ends[k + 1, 1] - axes.ends[k, 1])))
        m = max(1, int(math.ceil(mv / step)))
        for j in range(1, m + 1):
            t = j / m
            if j == m:
                E.append(axes.ends[k + 1])
            else:
                e0, e1, _, _ = geo.ends_work(axes.joints[k] + t * (axes.joints[k + 1] - axes.joints[k]))
                E.append(np.array([apply(Pi, e0), apply(Pi, e1)]))
            par.append(k + t)
    return np.array(E), np.array(par)


def check_sweep(axes: SweepAxes, chain: Chain, stone_sdf: Optional[Callable], part_sdf: Optional[Callable],
                fixture_sdf: Optional[Callable], rules: GantryRules) -> List[Refusal]:
    """The collision checks of one mapped sweep. Returns the refusals; an empty list is a pass.

    stone_sdf and part_sdf: signed distances in the part frame (the stone present before this cut, a lower bound;
    the finished part, exact). fixture_sdf: clamps, pedestals and anything else on the table, in the table frame.
    A missing one is itself a refusal (`collision_not_checked`, `sag_not_checked`, `fixture_not_checked`); the
    checks that do not need it still run.
      wire against part     lithocam.wireplan.sweep.chord_sag on the wire between rows  wire_sags_into_part
      wire against fixtures, trolley and table   wire_band, wire radius + step sqrt(2)/2  wire_hits_fixture
      stone within the end margins of the wire   wire_band on the two end zones           wire_span_short
      wheels, carriages, columns against stone, part, fixtures, trolley and table
                            hull_vs_sdf on the verified hull of each body between two rows frame_hits_stone,
                            frame_hits_part, frame_hits_fixture, frame_near_stone
    The wire is sampled in joint space, as the machine moves, so the two halves of every sampled wire, each anchored
    at its own wheel, are covered by the test line whatever the wire's length. The body tests take the table as
    constant over the sweep: a sweep whose rows differ in table angle is refused first (`table_move_in_cut`) and
    nothing else is tested."""
    geo = _geo(chain)
    out: List[Refusal] = []
    if not axes.mapped or len(axes.rows) < 2:
        return [refuse("collision_not_checked", "group {}: the sweep has no axis rows, so nothing is checked".format(
            axes.group), group=axes.group)]
    tc = check_table_constant([(axes.group, float(v)) for v in axes.rows[:, 4]], TABLE_TOL_DEG)
    if tc is not None:
        return [tc]
    if not np.all(np.isfinite(axes.joints)) or not np.all(np.isfinite(axes.ends)):
        return [refuse("value_not_finite", "group {}: a row holds a value that is not a finite number".format(
            axes.group), where="group {}".format(axes.group), value="rows")]
    gid, r = axes.group, axes.wire_radius
    P = axes.part_on_table
    Pi = np.linalg.inv(P)
    step, sag_tol = float(rules.chord.step), float(rules.chord.sag_tol)
    margin = step * math.sqrt(2) / 2
    if not (0 <= sag_tol < r and margin < sag_tol):
        raise MachineError("ChordRules: need 0 <= sag_tol < wire radius {:g} and step sqrt(2)/2 < sag_tol".format(r))
    if fixture_sdf is None:
        out.append(refuse("fixture_not_checked", "group {}: no fixture given (the clamps and pedestals on the table, "
                          "as a signed distance in the table frame): wire and frame are not checked against "
                          "them".format(gid), group=gid))
    if part_sdf is None:
        out.append(Refusal("sag_not_checked", "group {}: no part mesh: the wire between rulings cannot be checked "
                           "against the part".format(gid), {"group": gid}))
    if stone_sdf is None:
        out.append(refuse("collision_not_checked", "group {}: no stone model: the frame and the wire's end margins "
                          "are not checked against the stone".format(gid), group=gid))
    # the trolley deck and the turntable in the part frame (the table is constant over the sweep: checked above)
    T = chain.fk(axes.joints[0])
    Twi = np.linalg.inv(chain._named(T, "work"))
    machine_sdf = union_sdf(*[_body_sdf(b, Pi @ Twi @ T[b.link] @ b.T) for b in geo.part_bodies]) \
        if geo.part_bodies else None
    fix = union_sdf(_in_part(fixture_sdf, P), machine_sdf) if (fixture_sdf is not None or machine_sdf is not None) \
        else None

    # ---- the wire
    E, par = _dense(geo, axes, step)
    up = Pi[:3, :3] @ geo.up_work
    half0 = [_wire_pose(e[0], e[1], up) for e in E]
    half1 = [_wire_pose(e[1], e[0], up) for e in E]
    Lmax = float(np.max(np.linalg.norm(E[:, 1] - E[:, 0], axis=1)))
    bow = (0.0, 0.5 * Lmax + step, 0.0)

    def band(test, span=None):
        """The worse of the two wire halves under `test(poses, span)`, with the row it lies at."""
        res = [test(h, span[k] if span is not None else bow) for k, h in enumerate((half0, half1))
               if span is None or span[k][1] > 0]
        if not res:
            return None
        w = min(res, key=lambda d: d["least_distance"])
        return dict(w, row=float(par[min(int(round(w["at_pose"])), len(par) - 1)]))
    if part_sdf is not None:
        # The distance is exact below `cap` and reads `cap` above it (lithocam.wireplan mesh_sdf.capped_signed), so
        # the verdict is that of the exact distance for any cap above the needed distance. The cap only sets the
        # cell of the triangle grid: a cell of many wire steps keeps the query fast along a long wire.
        cap = max(r - sag_tol + margin + step, 25.0 * step)
        capped = getattr(part_sdf, "capped_signed", None)

        def part_near(Q):
            return part_sdf(Q) if capped is None else capped(Q, cap)
        if getattr(part_sdf, "box", None) is not None:
            part_near.box = part_sdf.box
        cs = band(lambda h, sp: chord_sag(h, sp, part_near, r, sag_tol, step))
        axes.report["chord"] = {"least_distance_mm": cs["least_distance"], "needed_mm": cs["needed"],
                                "wire_radius_mm": r, "sag_tol_mm": sag_tol, "near_row": cs["row"],
                                "note": "the wire between rulings keeps at least wire radius - sag_tol from the part "
                                        "when least_distance >= needed; reported, the path is not corrected"}
        if not cs["ok"]:
            out.append(refuse("wire_sags_into_part", "group {}: between rulings the wire comes {:.3g} mm closer to "
                              "the part than wire radius - sag_tol allows (near row {:.1f}); more rulings are needed "
                              "there".format(gid, cs["depth"], cs["row"]), group=gid, value=cs["least_distance"],
                              limit=cs["needed"], row=cs["row"]))
    if fix is not None:
        wb = band(lambda h, sp: wire_band(h, sp, fix, r + margin, step))
        axes.report["wire_fixture"] = {"least_distance_mm": wb["least_distance"], "needed_mm": wb["needed"]}
        if not wb["ok"]:
            out.append(refuse("wire_hits_fixture", "group {}: the wire comes within {:.3g} mm of a fixture, the "
                              "trolley or the table (near row {:.1f}; needed {:.3g})".format(
                                  gid, wb["least_distance"], wb["row"], wb["needed"]), group=gid,
                              value=wb["least_distance"], limit=wb["needed"], row=wb["row"]))
    em = axes.end_margins if rules.end_margins is None else rules.end_margins
    if any(a < b - 1e-12 for a, b in zip(em, axes.end_margins)):
        raise MachineError("GantryRules.end_margins {} asks for less than the machine file's {}: a job may ask for "
                           "more, never for less".format(list(em), list(axes.end_margins)))
    if stone_sdf is not None:
        ez = band(lambda h, sp: wire_band(h, sp, stone_sdf, r + margin, step),
                  span=[(0.0, float(em[0]), 0.0), (0.0, float(em[1]), 0.0)])
        if ez is not None:
            axes.report["end_zones"] = {"least_distance_mm": ez["least_distance"], "needed_mm": ez["needed"],
                                        "end_margins_mm": [float(em[0]), float(em[1])]}
            if not ez["ok"]:
                out.append(refuse("wire_span_short", "group {}: stone stands within the end margins {} mm of the "
                                  "wire (the wire there is {:.3g} mm from the stone, needed {:.3g}; near row "
                                  "{:.1f}): the stone inside the wire does not fit between the wheels".format(
                                      gid, [float(em[0]), float(em[1])], ez["least_distance"], ez["needed"],
                                      ez["row"]), group=gid, value=ez["least_distance"], limit=ez["needed"],
                                  end_margins=[float(em[0]), float(em[1])], row=ez["row"]))

    # ---- wheels, carriages and columns: each body between two rows moves along a straight line against the part
    # (the table is still and a cutting block is a linear move), so it stays inside the hull of its two positions.
    scene = _Scene(geo, float(axes.rows[0, 4]), P, stone_sdf, part_sdf, fixture_sdf, rules, r)
    cl = float(rules.sweep.clearance)
    frame = {}
    words = ("frame_hits_part", "frame_hits_stone", "frame_hits_fixture", "frame_near_stone")
    what = {"frame_hits_part": "would reach into the part", "frame_hits_stone": "would run into waste stone",
            "frame_hits_fixture": "would meet a fixture, the trolley or the table, or cannot be proven clear of it",
            "frame_near_stone": "would pass within the clearance plus the proof margin of the stone; the finest grid "
                                "({:g}) cannot prove it clear".format(rules.sweep.min_grid_step)}
    poses = [scene.at(row[:4])[1] for row in axes.rows] if scene.sdf is not None else []
    for link in (geo.frame_links if scene.sdf is not None else ()):
        found: Dict[str, List[str]] = {}
        worst, tests, failed = math.inf, 0, None
        for bd in (x for x in geo.frame_bodies if x.link == link):
            name = "{}.{}".format(link, bd.name)
            pts = [apply(T[link], _body_points(bd, rules.cylinder_segments)) for T in poses]

            def test(k0, k1):
                h = _hull(np.vstack(pts[k0:k1 + 1]), pts[k1][0] - pts[k0][0])
                return hull_vs_sdf(h, scene.sdf, cl, rules.sweep.grid_step, rules.sweep.min_grid_step)
            try:
                try:                    # the whole sweep in one hull first; row by row only where that is not clear
                    v = test(0, len(pts) - 1)
                except ValueError:
                    v = None
                tests += 1
                steps = [] if v is not None and v.verdict == "clear" else list(range(len(pts) - 1))
                if v is not None and not steps:
                    worst = min(worst, float(v.min_sdf))
                for k in steps:
                    v = test(k, k + 1)
                    tests += 1
                    worst = min(worst, float(v.min_sdf))
                    if v.verdict == "clear":
                        continue
                    C = v.contact_points if len(v.contact_points) else np.atleast_2d(v.closest)
                    near = {n: float(np.min(f(C))) for n, f in scene.named}
                    if v.verdict == "contact" and near.get("the part", math.inf) <= cl:
                        code = "frame_hits_part"
                    elif v.verdict == "contact" and near.get("the stone", math.inf) <= cl:
                        code = "frame_hits_stone"
                    elif min(near, key=near.get) in ("a fixture", "the trolley or the table"):
                        code = "frame_hits_fixture"
                    else:
                        code = "frame_near_stone"
                    found.setdefault(code, [])
                    if name not in found[code]:
                        found[code].append(name)
            except ValueError as e:
                failed = "{}: {}".format(name, e)
                break
        if failed is not None:
            out.append(refuse("collision_not_checked", "group {}: the swept bodies of link {} could not be tested: "
                              "{}".format(gid, link, failed), group=gid, link=link))
            continue
        if tests:
            frame[link] = {"clear": not found, "min_sdf_mm": None if not math.isfinite(worst) else float(worst),
                           "tests": tests}
        for code in words:
            if code in found:
                out.append(refuse(code, "group {}: {} {}".format(gid, ", ".join(found[code]), what[code]), group=gid,
                                  bodies=found[code], value=None if not math.isfinite(worst) else float(worst),
                                  limit=cl))
    axes.report["frame"] = frame
    return out


# ---------------------------------------------------------------- the table turn between sweeps
def table_turn_check(chain: Chain, part_on_table, stock_points, rules: GantryRules, wire_radius: float,
                     fixture_box=None) -> Tuple[Optional[Refusal], Dict[str, object]]:
    """The table turn at the park position: the rotational volume of everything that turns (the block by
    `stock_points` in the part frame, the bodies on the table, and the fixtures by the corners of `fixture_box`
    (lo, hi) in the table frame when it is known) against every wheel, carriage and column and against the stopped
    wire, with the clearance of rules.sweep. Returns (the refusal `table_turn_blocked` or `travel_limit`, or None;
    a report). The volume is lithocam.wireplan.sweep.rotational_volume: a cylinder about the table axis with a half
    dome on top, so the test holds for every table angle."""
    geo = _geo(chain)
    P = _rigid(part_on_table)
    r = finite(wire_radius, "the wire radius")
    qp = geo.park_q(rules.park)
    lim = chain.check_limits(qp, "park")
    if lim is not None:
        return lim, {"ok": False}
    T = chain.fk(qp)
    Twi = np.linalg.inv(chain._named(T, "work"))
    pts = [apply(P, _points(stock_points, "the stock points", (-1, 3)))]
    for b in geo.table_bodies:
        pts.append(apply(Twi @ T[b.link], _body_points(b, rules.cylinder_segments)))
    if fixture_box is not None:
        lo, hi = (_points(v, "the fixture box", (3,)) for v in fixture_box)
        pts.append(np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]))
    pts = np.vstack(pts)
    a = geo.up_work
    vol = rotational_volume(pts, np.zeros(3), a, float((pts @ a).min()))
    cl = float(rules.sweep.clearance)
    hits, least = [], math.inf
    for b in geo.frame_bodies:
        h = _hull(apply(Twi @ T[b.link], _body_points(b, rules.cylinder_segments)))
        v = hull_vs_sdf(h, vol.sdf, cl, rules.sweep.grid_step, rules.sweep.min_grid_step)
        least = min(least, float(v.min_sdf))
        if v.verdict != "clear":
            hits.append({"body": "{}.{}".format(b.link, b.name), "distance": float(v.min_sdf), "verdict": v.verdict})
    e0, e1, _, _ = geo.ends_work(qp)
    s = float(rules.chord.step)
    u = np.linspace(0.0, 1.0, max(2, int(math.ceil(float(np.linalg.norm(e1 - e0)) / s)) + 1))[:, None]
    dw = float(np.min(vol.sdf(e0 + u * (e1 - e0))))
    if dw < r + cl + s / 2:
        hits.append({"body": "wire", "distance": dw, "verdict": "contact"})
    rep = {"ok": not hits, "radius_mm": float(vol.radius), "height_mm": float(vol.height), "clearance_mm": cl,
           "least_frame_distance_mm": None if not math.isfinite(least) else least, "wire_distance_mm": dw,
           "fixtures_in_volume": fixture_box is not None, "park": {j.name: float(qp[geo.idx[role]])
                                                                   for role, j in geo.j.items() if role != "table"}}
    if not hits:
        return None, rep
    return refuse("table_turn_blocked", "the table cannot turn at the park position: {} within {:g} mm of the "
                  "turning volume (radius {:.1f} mm about the table axis)".format(
                      ", ".join("{} at {:.1f} mm".format(h["body"], h["distance"]) for h in hits), cl, vol.radius),
                  bodies=hits, value=min(h["distance"] for h in hits), limit=cl, radius=float(vol.radius)), rep


# ---------------------------------------------------------------- the moves between the cuts (wire stopped)
PATHS = ("travel, then heights", "heights, then travel", "retract to the park heights, travel, descend")
MAX_BLOCKS = 64                   # a move that needs more posted blocks than this to keep its limits is refused


@dataclass
class Transit:
    """A checked move of the stopped wire between two rows of words at one table angle. waypoints: (m, 4) the words
    after each posted rapid block, the last one the goal. path: which of PATHS was taken. blocks: per posted block
    its kind ("travel": X and U change; "heights": Y and V change) and the least proven distance. tried: the paths
    that were blocked before this one, each with the block, the body and the obstacle."""
    name: str
    table_deg: float
    path: str
    waypoints: np.ndarray
    blocks: List[dict] = field(default_factory=list)
    tried: List[dict] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return jsonable({"name": self.name, "table_deg": self.table_deg, "path": self.path,
                         "waypoints": self.waypoints, "blocks": self.blocks, "tried": self.tried})


class _Scene:
    """The obstacles of a moment, in the part frame, at one table angle: the stone present, the part, the fixtures
    and the part-side bodies of the chain (trolley deck, turntable)."""

    def __init__(self, geo: _Geo, table_deg: float, part_on_table, stone_sdf, part_sdf, fixture_sdf,
                 rules: GantryRules, wire_radius: float):
        self.geo, self.c, self.P, self.r, self.rules = geo, float(table_deg), part_on_table, wire_radius, rules
        self.Pi = np.linalg.inv(part_on_table)
        chain = geo.chain
        T = chain.fk(geo.q(0.0, self.c, 0.0, 0.0))
        Twi = np.linalg.inv(chain._named(T, "work"))
        self.named = []
        if stone_sdf is not None:
            self.named.append(("the stone", stone_sdf))
        if part_sdf is not None:
            # exact below the cap, the cap above it: a lower bound of the distance, and still 1-Lipschitz
            capped = getattr(part_sdf, "capped_signed", None)
            cap = rules.sweep.clearance + wire_radius + rules.sweep.grid_step * math.sqrt(3) / 2 + 1.0
            self.named.append(("the part", part_sdf if capped is None else (lambda Q: capped(Q, cap))))
        if fixture_sdf is not None:
            self.named.append(("a fixture", _in_part(fixture_sdf, part_on_table)))
        if geo.part_bodies:
            self.named.append(("the trolley or the table", union_sdf(
                *[_body_sdf(b, self.Pi @ Twi @ T[b.link] @ b.T) for b in geo.part_bodies])))
        self.sdf = union_sdf(*[f for _, f in self.named]) if self.named else None

    def nearest(self, point) -> str:
        d = [(float(f(np.atleast_2d(point))[0]), n) for n, f in self.named]
        return min(d)[1] if d else "nothing"

    def at(self, words) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """(wire ends (2, 3), {link: its pose}) in the part frame at a row of words."""
        geo = self.geo
        w = {geo.letter["trolley"]: words[0], geo.letter["height"]: words[1], geo.letter["height2"]: words[3],
             geo.letter["table"]: self.c}
        if geo.has_u:
            w[geo.letter["trolley2"]] = words[2]
        T = geo.chain.fk(geo.chain._q(geo.chain.joints_from_words(w)))
        M = self.Pi @ np.linalg.inv(geo.chain._named(T, "work"))
        ends = np.array([apply(M, geo.chain._named(T, "wire0")[:3, 3]), apply(M, geo.chain._named(T, "wire1")[:3, 3])])
        return ends, {link: M @ T[link] for link in geo.frame_links}


def _block_limits(geo: _Geo, machine: wc.MachineDef, table_deg: float, kind: str, a, b) -> Optional[str]:
    """Why a rapid block from words a to words b breaks a limit, or None. A control may run the axes of a rapid
    block out of step, so the limits must hold for every mix of the two end values of the words that change: the
    wire tilt and yaw, every joint of the chain and every word of the machine definition."""
    ia, ib = ((0, 2) if kind == "travel" else (1, 3))
    names = ("trolley", "height", "trolley2", "height2")
    for va in (a[ia], b[ia]):
        for vb in (a[ib], b[ib]):
            w = list(a)
            w[ia], w[ib] = va, vb
            if not geo.has_u:
                w[2] = w[0]
            dx, dh = w[2] - w[0], w[3] - w[1]
            tilt = math.degrees(math.atan2(abs(dh), math.hypot(geo.spacing, dx)))
            if tilt > machine.max_wire_tilt_deg + 1e-9:
                return "wire tilt {:.2f} degrees above the limit {:g}".format(tilt, machine.max_wire_tilt_deg)
            if geo.has_u:
                yaw = math.degrees(math.atan2(abs(dx), geo.spacing))
                if yaw > machine.max_wire_yaw_deg + 1e-9:
                    return "wire yaw {:.2f} degrees above the limit {:g}".format(yaw, machine.max_wire_yaw_deg)
            for k, ax in enumerate(names):
                lim = machine.limits.get(ax)
                if lim is not None and ax in machine.axes and not (lim[0] - 1e-9 <= w[k] <= lim[1] + 1e-9):
                    return "the word {} at {:.3f} outside its travel {:g} to {:g}".format(machine.axes[ax], w[k], *lim)
            words = {geo.letter["trolley"]: w[0], geo.letter["height"]: w[1], geo.letter["height2"]: w[3],
                     geo.letter["table"]: table_deg}
            if geo.has_u:
                words[geo.letter["trolley2"]] = w[2]
            ref = geo.chain.check_limits(geo.chain._q(geo.chain.joints_from_words(words)))
            if ref is not None:
                return ref.reason
    return None


def _split(geo: _Geo, machine: wc.MachineDef, table_deg: float, kind: str, a, b):
    """The fewest equal rapid blocks from a to b that each keep every limit (`_block_limits`): (the words after
    each block, None), or (None, why not even MAX_BLOCKS blocks do)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    why = None
    for n in range(1, MAX_BLOCKS + 1):
        pts = [a + (b - a) * (k / n) for k in range(n + 1)]
        why = next((w for w in (_block_limits(geo, machine, table_deg, kind, pts[k], pts[k + 1]) for k in range(n))
                    if w is not None), None)
        if why is None:
            return pts[1:], None
    return None, why


def _block_hit(scene: _Scene, a, b) -> Tuple[Optional[dict], float]:
    """(what a rapid block from words a to words b would meet or None, the least proven distance). The stopped wire
    and every wheel, carriage and column are tested against the scene with the clearance of rules.sweep.

    One block changes either X and U (travel) or Y and V (heights). Each wire end and each frame body then depends
    on one changing word only, so whatever the control's interpolation of the block, a body stays inside the hull of
    its two end positions and the wire inside the hull of its four end points. The wire's hull is cut into pieces
    along the wire and grown by the wire radius across its plane; lithocam.wireplan.hull.hull_vs_sdf proves each
    piece clear or not."""
    rules, r = scene.rules, scene.r
    cl = float(rules.sweep.clearance)
    Ea, La = scene.at(a)
    Eb, Lb = scene.at(b)
    least = math.inf

    def test(pts, clearance, body, along):
        nonlocal least
        try:
            v = hull_vs_sdf(_hull(pts, along), scene.sdf, clearance, rules.sweep.grid_step,
                            rules.sweep.min_grid_step)
        except ValueError as e:
            return {"body": body, "obstacle": "not proven: {}".format(e), "distance": None, "needed": clearance}
        least = min(least, float(v.min_sdf) - (clearance - cl))
        if v.verdict == "clear":
            return None
        return {"body": body, "obstacle": scene.nearest(v.closest), "distance": float(v.min_sdf) - (clearance - cl),
                "needed": cl, "verdict": v.verdict}
    if scene.sdf is None:
        return None, least
    move = Eb - Ea
    if float(np.abs(move).max()) > 1e-12:
        d = Ea[1] - Ea[0]
        m = move[0] if np.linalg.norm(move[0]) >= np.linalg.norm(move[1]) else move[1]
        n = np.cross(d, m)
        n = n / np.linalg.norm(n) if np.linalg.norm(n) > 1e-9 * np.linalg.norm(d) * np.linalg.norm(m) else None
        if n is None:                   # the ends run along the wire: any direction square to the wire will do
            n = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 * np.linalg.norm(d) else [1.0, 0.0, 0.0])
            n /= np.linalg.norm(n)
        pieces = max(1, int(math.ceil(float(np.linalg.norm(d)) / (8.0 * rules.sweep.grid_step))))
        for k in range(pieces):
            Q = np.array([p + u * (q - p) for u in (k / pieces, (k + 1) / pieces)
                          for p in (Ea[0], Eb[0]) for q in (Ea[1], Eb[1])])
            hit = test(np.vstack([Q + r * n, Q - r * n]), cl + r, "the wire", m)
            if hit is not None:
                return hit, least
    for bd in scene.geo.frame_bodies:
        P = _body_points(bd, rules.cylinder_segments)
        A, B = apply(La[bd.link], P), apply(Lb[bd.link], P)
        hit = test(np.vstack([A, B]), cl, "{}.{}".format(bd.link, bd.name), B[0] - A[0])
        if hit is not None:
            return hit, least
    return None, least


def plan_transit(chain: Chain, machine: wc.MachineDef, start, goal, table_deg: float, part_on_table, stone_sdf,
                 part_sdf, fixture_sdf, rules: GantryRules, name: str, park_heights) \
        -> Tuple[Optional[Transit], Optional[Refusal]]:
    """A checked path of rapid blocks for the stopped wire from the words `start` to the words `goal` (x0, h0, x1,
    h1) at one table angle: (Transit, None), or (None, the refusal `collision` that names the move).

    Three paths are tried in the order of PATHS: travel along the rail at the present heights and then change the
    heights; change the heights first and then travel; lift both carriages to `park_heights` (the Y and V words of
    the park position), travel there and descend. Each leg is cut into the fewest blocks that keep the tilt, the
    yaw and every travel for any interpolation of the block, and every block is tested by `_block_hit` against the
    stone present, the part, the fixtures, the trolley and the table. The first path with every block proven clear
    is taken. With none, the move is refused: no rapid is posted that was not proven."""
    geo = _geo(chain)
    _check_machine(machine, geo)
    a = _points(start, "the start words of the move " + name, (4,))
    b = _points(goal, "the goal words of the move " + name, (4,))
    ph = _points(park_heights, "the park heights", (2,))
    c = finite(table_deg, "the table angle of the move " + name)
    scene = _Scene(geo, c, _rigid(part_on_table), stone_sdf, part_sdf, fixture_sdf, rules, float(machine.wire_radius))
    up_a, up_b = (a[0], ph[0], a[2], ph[1]), (b[0], ph[0], b[2], ph[1])
    legs = [[("travel", a, (b[0], a[1], b[2], a[3])), ("heights", (b[0], a[1], b[2], a[3]), b)],
            [("heights", a, (a[0], b[1], a[2], b[3])), ("travel", (a[0], b[1], a[2], b[3]), b)],
            [("heights", a, up_a), ("travel", up_a, up_b), ("heights", up_b, b)]]
    tried, seen = [], []
    for label, path in zip(PATHS, legs):
        path = [(k, np.asarray(u, float), np.asarray(v, float)) for k, u, v in path
                if float(np.abs(np.asarray(v, float) - np.asarray(u, float)).max()) > 1e-9]
        key = [(k, tuple(u), tuple(v)) for k, u, v in path]
        if key in seen:
            continue
        seen.append(key)
        blocks, way, why = [], [], None
        for kind, u, v in path:
            pts, bad = _split(geo, machine, c, kind, u, v)
            if pts is None:
                why = {"path": label, "block": len(blocks), "kind": kind, "body": "the machine", "obstacle": bad}
                break
            prev = u
            for w in pts:
                hit, least = _block_hit(scene, prev, w)
                if hit is not None:
                    why = dict(hit, path=label, block=len(blocks), kind=kind,
                               **{"from": [float(x) for x in prev], "to": [float(x) for x in w]})
                    break
                blocks.append({"kind": kind, "to": [float(x) for x in w],
                               "least_distance_mm": None if not math.isfinite(least) else least})
                way.append(w)
                prev = w
            if why is not None:
                break
        if why is None:
            return Transit(name, c, label, np.array(way).reshape(-1, 4), blocks, tried), None
        tried.append(why)

    def say(t):
        if t.get("distance") is None:
            return "{}: {} ({})".format(t["path"], t["body"], t["obstacle"])
        return "{}: {} would come within {:.1f} mm of {} in block {} (needed {:g})".format(
            t["path"], t["body"], t["distance"], t["obstacle"], t["block"] + 1, t["needed"])
    return None, refuse("collision", "the rapid {} has no path that is proven clear. {}".format(
        name, "; ".join(say(t) for t in tried)), move=name, table_deg=c, tried=tried,
        start=[float(x) for x in a], goal=[float(x) for x in b])


# ---------------------------------------------------------------- the table angle of a sweep
def _turn(c: float, prev: Optional[float]) -> float:
    return 0.0 if prev is None else abs((c - prev + 180.0) % 360.0 - 180.0)


def table_candidates(group, machine: wc.MachineDef, chain: Chain, rules: GantryRules, part_on_table,
                     prev_deg: Optional[float] = None) -> List[float]:
    """The table angles tried for a group: the caller's, then the two that put the group's mean ruling direction on
    the wire axis. Each is rounded to the machine's decimals, as the program will hold it, so the planned rows are
    those of the written angle. An endless table takes the angle in 0 to 360; a table with limits takes the
    equivalent angle inside them nearest the previous angle (or nearest 0), and keeps an angle that has none: its
    rows are then refused with `travel_limit`."""
    geo = _geo(chain)
    P = _rigid(part_on_table)
    cands = list(rules.table_candidates_deg)
    R = _points(group.R, "the rulings", (-1, 2, 3))
    d = R[:, 1] - R[:, 0]
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)
    d = np.where((d @ d[0])[:, None] < 0, -d, d).sum(axis=0)
    T0 = chain.fk(np.zeros(geo.n))
    v = chain._named(T0, "work")[:3, :3] @ P[:3, :3] @ d
    if math.hypot(float(v @ geo.ex), float(v @ geo.ey)) > 1e-9 * max(float(np.linalg.norm(v)), 1e-300):
        al = math.degrees(math.atan2(float(v @ geo.ey), float(v @ geo.ex)))
        cands += [90.0 - al, 270.0 - al]
    out: List[float] = []
    tj = geo.j["table"]
    for c in cands:
        c = round(c % 360.0, machine.decimals) % 360.0
        if tj.limits is not None:
            fit = chain.fit(tj.name, c, 0.0 if prev_deg is None else float(prev_deg))
            c = c if fit is None else round(fit, machine.decimals)
        if not any(abs(c - o) <= TABLE_TOL_DEG for o in out):
            out.append(c)
    return out


def choose_table(group, leads, machine: wc.MachineDef, chain: Chain, rules: GantryRules, prev_deg: Optional[float],
                 checks: Optional[Callable[[SweepAxes], List[Refusal]]], *, part_on_table) \
        -> Tuple[SweepAxes, List[dict]]:
    """The table angle of one sweep. Every candidate (`table_candidates`) is evaluated in full: the mapping (limits,
    monotone trolley, tilt, yaw, trolley plane) and then `checks(axes)`, the caller's collision checks (normally
    `check_sweep`: span and collisions; None for the mapping alone). The feasible candidate with the least maximum
    tilt wins, then the least maximum yaw, then the least turn from `prev_deg`, then the first tried. Returns (the
    chosen SweepAxes, one record per candidate). None feasible raises MachineRefused `no_table_angle`, with the
    per-candidate reasons in its detail."""
    if prev_deg is not None:
        prev_deg = finite(prev_deg, "the previous table angle")
    gid = int(getattr(group, "id", 0))
    evaluated, best = [], None
    limited = _geo(chain).j["table"].limits is not None       # a table with limits turns the long way back
    for k, c in enumerate(table_candidates(group, machine, chain, rules, part_on_table, prev_deg)):
        ax = sweep_axes(group, leads, machine, chain, c, part_on_table, x_tol=rules.x_tol)
        refs = list(ax.refusals)
        if checks is not None and ax.mapped:
            refs += [x for x in checks(ax) if x not in refs]
        ax.refusals = refs
        turn = _turn(c, prev_deg) if not limited or prev_deg is None else abs(c - prev_deg)
        rec = {"table_deg": c, "feasible": not refs, "max_tilt_deg": ax.max_tilt_deg if ax.mapped else None,
               "max_yaw_deg": ax.max_yaw_deg if ax.mapped else None, "turn_deg": turn,
               "refusals": [{"code": x.code, "reason": x.reason} for x in refs]}
        evaluated.append(rec)
        if not refs:
            key = (round(ax.max_tilt_deg, 9), round(ax.max_yaw_deg, 9), round(turn, 9), k)
            if best is None or key < best[0]:
                best = (key, ax)
    if best is None:
        raise MachineRefused(refuse(
            "no_table_angle", "group {}: none of the {} table angles is feasible: {}".format(
                gid, len(evaluated), "; ".join("{:g} deg: {}".format(
                    e["table_deg"], ", ".join(x["code"] for x in e["refusals"])) for e in evaluated)),
            group=gid, candidates=evaluated))
    return best[1], evaluated


# ---------------------------------------------------------------- the plan
@dataclass
class GantryPlan:
    """The sweeps of a job in cut order, each at its table angle, the checked rapid moves between them (`transits`)
    and every refusal. `cnc` is the lithocam.wiresaw_cnc plan that posts; it exists only when nothing was refused,
    so no move is posted that was not checked. The one move that is not checked is the first move of the program to
    the park position: it has zero length when the operator's precondition (flag `start`) is met."""
    name: str
    machine: wc.MachineDef
    chain: Chain
    part_on_table: np.ndarray
    feed: float
    sweeps: List[SweepAxes] = field(default_factory=list)
    evaluated: Dict[int, List[dict]] = field(default_factory=dict)
    refusals: List[Refusal] = field(default_factory=list)
    turn: Dict[str, object] = field(default_factory=dict)
    transits: List["Transit"] = field(default_factory=list)
    park_words: Optional[Tuple[float, float, float, float]] = None
    flags: Dict[str, object] = field(default_factory=dict)
    job: Optional[wc.WireJob] = None
    cnc: Optional[wc.Plan] = None

    @property
    def ok(self) -> bool:
        return not self.refusals and self.cnc is not None

    def to_dict(self) -> Dict[str, object]:
        return jsonable({"name": self.name, "machine": self.machine.name, "feed": self.feed, "ok": self.ok,
                         "sweeps": [s.to_dict() for s in self.sweeps], "evaluated": self.evaluated,
                         "refusals": [r.to_dict() for r in self.refusals], "turn": self.turn,
                         "transits": [t.to_dict() for t in self.transits], "park_words": self.park_words,
                         "flags": self.flags})

    def summary(self) -> str:
        out = ["gantry wire plan {} on {} ({}): {}".format(
            self.name, self.machine.name, "PLACEHOLDER machine" if self.machine.placeholder else "machine file",
            "every check passed" if self.ok else "REFUSED")]
        for s in self.sweeps:
            out.append("  group {}: table {:g} deg, {} rows, max tilt {:.2f} deg, max yaw {:.2f} deg, wire {:.0f} to "
                       "{:.0f} mm".format(s.group, s.table_deg, len(s.rows), s.max_tilt_deg, s.max_yaw_deg,
                                          *s.report.get("wire_length_mm", [float("nan")] * 2)))
        for t in self.transits:
            least = [b["least_distance_mm"] for b in t.blocks if b["least_distance_mm"] is not None]
            out.append("  rapid {}: {}, {} blocks, proven clear{}".format(
                t.name, t.path, len(t.blocks), " (least distance {:.0f} mm)".format(min(least)) if least else ""))
        for r in self.refusals:
            out.append("  refused {}: {}".format(r.code, r.reason))
        for k, v in self.flags.items():
            out.append("  flag {}: {}".format(k, v))
        return "\n".join(out)


def _stock_box(stock) -> Tuple[np.ndarray, np.ndarray]:
    if stock is None:
        raise _unset("stock", "the stock box of the block in the part frame {xmin, xmax, ymin, ymax, zmin, zmax} (mm)")
    if not isinstance(stock, dict):
        raise MachineError("stock is the stock box {xmin, xmax, ymin, ymax, zmin, zmax} in the part frame (mm)")
    for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
        if k not in stock:
            raise _unset("stock." + k, "the stock box names every side")
    lo = np.array([finite(stock[k], "stock." + k) for k in ("xmin", "ymin", "zmin")])
    hi = np.array([finite(stock[k], "stock." + k) for k in ("xmax", "ymax", "zmax")])
    if not np.all(lo < hi):
        raise MachineError("the stock box must have xmin < xmax, ymin < ymax, zmin < zmax")
    return lo, hi


def plan(groups, order, leads, machine: wc.MachineDef, chain: Chain, part_on_table, rules: GantryRules, stock,
         part_mesh, fixture_sdf, feed, name: str = "gantry") -> GantryPlan:
    """Plan the sweeps of a job on an xyuvc gantry saw.

    groups: lithocam.wireplan groups (id, R, N, closed). order: a lithocam.wireplan.order OrderResult (its order,
    its stock before each cut and its refusal are used) or the group ids in cut order. leads: {group id: LeadResult
    of lithocam.wireplan.leads}. part_on_table: 4x4, the part frame in the work (table) frame. stock: the stock box
    in the part frame. part_mesh: (V, F) of the finished part in the part frame, or None (refused:
    `sag_not_checked`). fixture_sdf: the clamps and pedestals on the table as a signed distance in the table frame,
    or None (refused: `fixture_not_checked`); with an attribute `box` = (lo, hi) its corners join the turning volume
    of the table turn check. feed: mm/min across the stone; there is no default.

    Per group in cut order: the table angle by `choose_table` with `check_sweep` against the stone present before
    that cut (the order's voxel stock through lithocam.wireplan grid_sdf, a lower bound; the stock box when the
    order kept none). Then the table turn at the park position (`table_turn_check`), the rule that the table stands
    still inside a cut over the whole plan, every rapid between the cuts (`plan_transit`: planned, proven clear and
    posted as the approach and retract of each sweep, or refused with `collision`), and the lithocam.wiresaw_cnc
    plan of the rows, which repeats the tilt, yaw, monotone and travel rules on the words. Refusals are collected in
    the result; with any, nothing is posted. A missing or non-finite input raises MachineRefused."""
    if not isinstance(rules, GantryRules):
        raise MachineError("rules must be a GantryRules")
    geo = _geo(chain)
    machine.validate()
    _check_machine(machine, geo)
    if machine.chain is not None and Chain.from_dict(machine.chain).digest() != chain.digest():
        raise MachineError("the chain given differs from the chain of the machine definition")
    P = _rigid(part_on_table)
    if feed is None:
        raise _unset("feed", "the feed in mm/min across the stone; there is no default")
    f = finite(feed, "the feed")
    if not f > 0:
        raise MachineError("the feed must be positive, not {!r}".format(feed))
    lo, hi = _stock_box(stock)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    if not isinstance(leads, dict):
        raise _unset("leads", "{group id: LeadResult} of lithocam.wireplan.leads")
    gp = GantryPlan(str(name), machine, chain, P, f)
    gp.flags = {"bow_lag_sag": "wire bow, lag and catenary sag are not modelled and not compensated; the sag between "
                               "rulings is reported per sweep",
                "start": "the program starts at the park position: the operator's precondition, stated in every file "
                         "header; a first move from any other position is not checked"}
    part_sdf = None
    if part_mesh is not None:
        part_sdf = mesh_sdf(_points(part_mesh[0], "the part mesh vertices", (-1, 3)), part_mesh[1])
    else:
        gp.refusals.append(Refusal("sag_not_checked", "no part mesh: the wire between rulings cannot be checked "
                                   "against the part, and the frame cannot tell part from waste", {}))
    if fixture_sdf is None:
        gp.refusals.append(refuse("fixture_not_checked", "no fixture given (the clamps and pedestals on the table, as "
                                  "a signed distance in the table frame): wire and frame are not checked against "
                                  "them"))
    stated = {r.code for r in gp.refusals}        # said once for the plan; the other checks of every sweep still run
    ids = list(order.order) if hasattr(order, "order") else list(order)
    if getattr(order, "refusal", None) is not None:
        gp.refusals.append(order.refusal)
    by = {int(g.id): g for g in groups}
    if len(set(ids)) != len(ids) or any(i not in by for i in ids):
        raise MachineError("the order {} must name groups of the job {} once each".format(ids, sorted(by)))
    left = sorted(set(by) - set(ids))
    if left:
        gp.flags["groups_not_in_order"] = left
    stock_before = getattr(order, "stock_before", None) or {}
    kerf_r = getattr(order, "kerf_r", None)
    excess = max(0.0, float(kerf_r) - machine.wire_radius) if kerf_r is not None else 0.0
    prev = None
    stones: Dict[int, Callable] = {}
    for gid in ids:
        g = by[gid]
        ld = leads.get(gid)
        if ld is None:
            gp.refusals.append(refuse("value_unset", "group {}: no leads given (lithocam.wireplan.leads)".format(gid),
                                      where="leads[{}]".format(gid), value="leads", group=gid))
            continue
        if ld.refusal is not None:
            if getattr(g, "closed", False) and ld.refusal.code == "lead_not_found":
                gp.refusals.append(refuse("closed_interior", "group {}: the closed profile has no way in from "
                                          "outside the stone ({}); the wire would have to be threaded, which is not "
                                          "planned".format(gid, ld.refusal.reason), group=gid))
            else:
                gp.refusals.append(Refusal(ld.refusal.code, "group {}: {}".format(gid, ld.refusal.reason),
                                           dict(ld.refusal.detail, group=gid)))
            continue
        st = stock_before.get(gid)
        stone = stones[gid] = grid_sdf(st, kerf_excess=excess) if st is not None else box_sdf(lo, hi)

        def checks(ax, stone=stone):
            return [x for x in check_sweep(ax, chain, stone, part_sdf, fixture_sdf, rules) if x.code not in stated]
        try:
            ax, ev = choose_table(g, ld, machine, chain, rules, prev, checks, part_on_table=P)
        except MachineRefused as e:
            if e.refusal.code != "no_table_angle":
                raise
            gp.refusals.append(e.refusal)
            gp.evaluated[gid] = e.refusal.detail.get("candidates", [])
            continue
        gp.sweeps.append(ax)
        gp.evaluated[gid] = ev
        prev = ax.table_deg
    if gp.sweeps:
        ref, gp.turn = table_turn_check(chain, P, corners, rules, machine.wire_radius,
                                        getattr(fixture_sdf, "box", None))
        if fixture_sdf is not None and getattr(fixture_sdf, "box", None) is None:
            gp.refusals.append(refuse("fixture_not_checked", "the fixture gives no box (an attribute box = (lo, hi) "
                                      "in the table frame): the table turn cannot be checked against it"))
        if ref is not None:
            gp.refusals.append(ref)
        qp = geo.park_q(rules.park)
        gp.park_words = tuple(float(v) for v in geo.words5(qp)[:4])
        samples = []
        for s in gp.sweeps:
            samples.append((None, float(s.rows[0, 4])))
            samples += [(s.group, float(v)) for v in s.rows[:, 4]]
        tc = check_table_constant(samples, TABLE_TOL_DEG)
        if tc is not None:
            gp.refusals.append(tc)
    # Every move between the cuts, wire stopped, is planned and proven clear against the stone present at that
    # moment (the stone before the next cut; after the last cut, the stone before it, which holds what is left), the
    # part and the fixtures. A move that cannot be proven is a refusal: nothing is posted unchecked.
    approach: Dict[int, np.ndarray] = {}
    retract: Dict[int, np.ndarray] = {}
    if gp.sweeps and len(gp.sweeps) == len(ids):
        park = np.array(gp.park_words)

        def move(a, b, c, gid, name):
            tr, ref = plan_transit(chain, machine, a, b, c, P, stones[gid], part_sdf, fixture_sdf, rules, name,
                                   (park[1], park[3]))
            if ref is not None:
                gp.refusals.append(ref)
                return None
            gp.transits.append(tr)
            return tr.waypoints
        cur, cur_c, last = park, None, None
        for i, sw in enumerate(gp.sweeps):
            row0, c = sw.rows[0, :4], float(sw.table_deg)
            if cur_c is None or abs(c - cur_c) > TABLE_TOL_DEG:
                if cur_c is not None:           # leave the last cut for the park position, where the table turns
                    w = move(cur, park, cur_c, sw.group, "from the lead-out of group {} to the park position".format(
                        last))
                    retract[i - 1] = np.zeros((0, 4)) if w is None else w
                w = move(park, row0, c, sw.group, "from the park position to the lead-in of group {}".format(
                    sw.group))
            else:
                w = move(cur, row0, c, sw.group, "from the lead-out of group {} to the lead-in of group {}".format(
                    last, sw.group))
            approach[i] = np.zeros((0, 4)) if w is None else w[:-1]
            cur, cur_c, last = sw.rows[-1, :4], c, sw.group
        w = move(cur, park, cur_c, last, "from the lead-out of group {} to the park position".format(last))
        retract[len(gp.sweeps) - 1] = np.zeros((0, 4)) if w is None else w
    if not gp.refusals and gp.sweeps:
        setups = [wc.RuledSetup(s.rows[:, :4], name="G{}".format(s.group), feed=f, lead_in=0.0, lead_out=0.0,
                                table_deg=s.rows[:, 4], park=gp.park_words, approach=approach.get(i),
                                retract=retract.get(i)) for i, s in enumerate(gp.sweeps)]
        gp.job = wc.WireJob(gp.name, setups, feed=f)
        try:
            gp.cnc = wc.plan_job(gp.job, machine)
        except wc.WireSawError as e:
            if e.refusal is not None:
                gp.refusals.append(e.refusal)
            elif isinstance(e, wc.TravelLimitError):       # a word of a row or of the park position out of travel
                gp.refusals.append(refuse("travel_limit", "the lithocam.wiresaw_cnc planner refused the rows: "
                                          "{}".format(e)))
            else:
                raise
    return gp


# ---------------------------------------------------------------- posting and read-back
@dataclass
class WireReadBack:
    """The read-back of a posted program against its plan (`readback`). ok: every check passed. lines: what was
    compared and what failed. rows: the rows whose wire was compared. max_error: the largest distance of a wire
    end from its planned end (mm). refusal: the typed refusal when there is one (`gcode_not_modelled`,
    `table_move_in_cut`)."""
    ok: bool
    lines: List[str]
    rows: int = 0
    max_error: float = 0.0
    tolerance: float = 0.0
    refusal: Optional[Refusal] = None


def _same_blocks(mc: wc.MachineDef, fi: int, got, want, tol: float) -> Optional[str]:
    """Why the blocks read from a file differ from the blocks the plan posts, or None. Every word counts, not only
    the axis words: the G and M numbers of each block, its word letters, and each value (an axis word within `tol`,
    the feed within two units of its last written decimal, every other word exactly)."""
    axis = set(mc.axes.values())
    ftol = 2e-3 if mc.feed_mode == "G94" else 2e-5
    for k in range(max(len(got), len(want))):
        if k >= len(got):
            return "file {}: the block '{}' of the plan is missing at the end".format(fi + 1, want[k].text)
        g = got[k]
        where = "file {} line {} ({})".format(fi + 1, g.index + 1, g.text)
        if k >= len(want):
            return "{}: a block the plan does not post".format(where)
        w = want[k]

        def names(b):
            return sorted(["G{:g}".format(x) for x in b.g] + ["M{:g}".format(x) for x in b.m] + list(b.words))
        if names(g) != names(w):
            return "{}: the plan posts '{}' here; its words are {}, the block's are {}".format(
                where, w.text, " ".join(names(w)), " ".join(names(g)))
        for L, v in g.words.items():
            t = tol if L in axis else (ftol if L == "F" else 1e-9)
            if abs(v - w.words[L]) > t:
                return "{}: the word {}{:g} differs from the plan's {}{:g}".format(where, L, v, L, w.words[L])
    return None


def readback(gp: GantryPlan, texts: Sequence[str]) -> WireReadBack:
    """Read program texts back against a plan. Each file passes `wiresaw_cnc.check_program` and is read by
    `wiresaw_cnc.gcode_positions` (both refuse a word they do not model). Then:
      - every block of every file is the block the plan posts: the same G and M numbers and word letters, the axis
        words within the tolerance, the feed within its rounding, every other word exactly. So a changed feed, a wire
        speed word, a coolant change, a dwell or an operator stop that the plan does not hold fails;
      - the motion blocks are the plan's moves, one for one and in order, rapids included; the feed word of every
        cutting block is the plan's feed;
      - the modal words of the start row and of every cutting block give the wire by `wire_from_words` (the chain's
        forward kinematics, part frame). Both wire ends are compared with the plan's row, and, independently of the
        mapping, with the planned ruling moved by the wire radius along its kerf normal (the two points must lie on
        that line);
      - every block is inside the chain's joint limits; the wire runs in every cutting block and is stopped in every
        rapid; the table stands still inside every cut and turns only at the park words.
    The tolerance is two units of the last written decimal (plus, on a machine without trolley2, half the reported
    plane difference of the row, which that machine cannot follow)."""
    mc, chain = gp.machine, gp.chain
    tol = 2.0 * 10.0 ** (-mc.decimals)
    lines: List[str] = []
    if isinstance(texts, str):
        texts = [texts]
    if gp.cnc is None:
        return WireReadBack(False, ["FAIL the plan holds no program to compare with"], tolerance=tol)
    need = list(mc.axis_order())
    blocks: List[Tuple[int, wc.ReadBack]] = []
    state: Dict[Tuple[int, int], Tuple[bool, bool, Dict[str, float]]] = {}   # (file, line): wire before, after; words
    ok = True

    def fail(msg):
        nonlocal ok
        ok = False
        lines.append("FAIL " + msg)
    try:
        posted = wc.gcode_files(gp.cnc)
        if len(posted) != len(texts):
            fail("the program has {} files and the plan posts {}".format(len(texts), len(posted)))
        for fi, text in enumerate(texts):
            label = "file {}".format(fi + 1)
            wc.check_program(text, mc, label)
            got = [blk for blk, _ in wc._rb_blocks(text, mc, label)]
            if fi < len(posted):
                diff = _same_blocks(mc, fi, got, [blk for blk, _ in wc._rb_blocks(posted[fi], mc, label)], tol)
                if diff is not None:
                    fail(diff)
            on = False
            for blk in got:
                was = on
                on = True if float(mc.m_wire_start) in blk.m else on
                on = False if float(mc.m_wire_stop) in blk.m else on
                state[(fi, blk.index)] = (was, on, blk.words)
            rb = wc.gcode_positions(text, mc)
            if fi > 0:              # a continuation file restarts where the last file stopped, and nowhere else
                last = blocks[-1][1].pos if blocks else {}
                if not rb or rb[0].kind != "rapid" or set(rb[0].pos) != set(last) or \
                        max(abs(rb[0].pos[a] - last[a]) for a in last) > tol:
                    fail("file {}: it does not restart with a rapid to the last position of file {}".format(
                        fi + 1, fi))
                rb = rb[1:]
            blocks += [(fi, b) for b in rb]
    except wc.WireSawError as e:
        return WireReadBack(False, ["FAIL the program cannot be read: {}".format(e)], tolerance=tol,
                            refusal=e.refusal)
    moves, modal = gp.cnc.moves(), gp.cnc.modal_positions()
    if len(blocks) != len(moves):
        fail("the program holds {} motion blocks and the plan {} moves".format(len(blocks), len(moves)))
    park = gp.park_words
    pw = None if park is None else [park[0], park[1]] + ([park[2]] if "trolley2" in mc.axes else []) + [park[3]]
    next_row = [0] * len(gp.sweeps)
    worst, off_line, rows, prev, cut_samples = 0.0, 0.0, 0, None, []
    for (fi, b), m, want in zip(blocks, moves, modal):
        where = "file {} line {}".format(fi + 1, b.block + 1)
        if b.kind != m.kind:
            fail("{}: a {} block where the plan has a {} move".format(where, b.kind, m.kind))
            break
        if set(b.pos) != set(want) or max(abs(b.pos[a] - want[a]) for a in want) > tol:
            fail("{}: the words {} differ from the plan's {}".format(
                where, {mc.axes[a]: b.pos[a] for a in need if a in b.pos},
                {mc.axes[a]: round(want[a], mc.decimals) for a in need if a in want}))
        full = all(a in b.pos for a in need)
        if full:
            lim = chain.check_limits(chain.joints_from_words(_letters_of(mc, b.pos)), where)
            if lim is not None:
                fail(lim.reason)
        was, now, words = state.get((fi, b.block), (False, False, {}))
        cut = b.kind == "line"
        if cut and not (was and now):
            fail("{}: a cutting block with the wire stopped".format(where))
        if not cut and (was or now):
            fail("{}: a rapid with the wire running".format(where))
        if cut and mc.feed_mode == "G94" and abs(words.get("F", math.nan) - gp.feed) > 2e-3:
            fail("{}: the feed F{:g} is not the plan's {:g} mm/min".format(where, words.get("F", math.nan), gp.feed))
        tb, tprev = b.pos.get("table"), (prev.pos.get("table") if prev is not None else None)
        if tb is not None and (tprev is None or abs(tb - tprev) > TABLE_TOL_DEG):
            wires = [prev.pos.get(a) if prev is not None else None for a in need if a != "table"]
            if cut or pw is None or any(v is None for v in wires) or \
                    max(abs(v - w) for v, w in zip(wires, pw)) > tol:
                fail("{}: the table turns to {:g} away from the park position or inside a cut".format(where, tb))
            if was or now:
                fail("{}: the table turns with the wire running".format(where))
        if (cut or m.role == "position") and m.setup < len(gp.sweeps):
            s = gp.sweeps[m.setup]
            k = next_row[m.setup] if cut else 0
            if not full or k >= len(s.rows) or (cut and k == 0):
                fail("{}: a row of group {} that the plan does not hold, or before every axis has a "
                     "position".format(where, s.group))
                break
            e0, e1 = wire_from_words(b.pos, mc, chain, gp.part_on_table)
            e = float(max(np.linalg.norm(e0 - s.ends[k, 0]), np.linalg.norm(e1 - s.ends[k, 1])))
            worst, rows = max(worst, e), rows + 1
            if e > tol:
                fail("{}: group {} row {}: the wire ends are {:.6g} mm from the planned row (tolerance {:g})".format(
                    where, s.group, k, e, tol))
            # independent of the mapping: the wire on the planned ruling moved by the wire radius along its normal
            a0, u = s.lines[k, 0], s.lines[k, 1] - s.lines[k, 0]
            u = u / np.linalg.norm(u)
            d = float(max(np.linalg.norm(np.cross(e0 - a0, u)), np.linalg.norm(np.cross(e1 - a0, u))))
            off_line = max(off_line, d)
            if d > tol + 0.5 * float(s.plane_diff[k]):
                fail("{}: group {} row {}: the wire lies {:.6g} mm off the planned ruling moved by the wire radius "
                     "(tolerance {:g})".format(where, s.group, k, d, tol + 0.5 * float(s.plane_diff[k])))
            next_row[m.setup] = k + 1
            cut_samples.append((s.group, b.pos["table"]))
        else:
            cut_samples.append((None, 0.0 if tb is None else tb))
        prev = b
    if ok and any(n != len(s.rows) for n, s in zip(next_row, gp.sweeps)):
        fail("{} of {} planned rows were found in the program".format(sum(next_row), sum(len(s.rows) for s in
                                                                                         gp.sweeps)))
    tc = check_table_constant(cut_samples, TABLE_TOL_DEG)
    if tc is not None:
        fail(tc.reason)
    if ok:
        lines.append("PASS every block is the plan's; {} motion blocks; {} rows of {} sweeps read back through the "
                     "chain: wire ends within {:.3g} mm of the plan and {:.3g} mm of the planned rulings (tolerance "
                     "{:g} mm)".format(len(blocks), rows, len(gp.sweeps), worst, off_line, tol))
    return WireReadBack(ok, lines, rows, worst, tol, tc)


def write_checked(gp: GantryPlan) -> Tuple[List[str], WireReadBack]:
    """The program texts of a plan and their read-back. A plan with a refusal is not posted (MachineRefused with
    its first refusal). A program whose read-back fails is not handed out (wiresaw_cnc.ProgramError)."""
    if gp.refusals:
        raise MachineRefused(gp.refusals[0])
    if gp.cnc is None:
        raise MachineError("the plan holds no sweep to post")
    texts = wc.gcode_files(gp.cnc)
    rb = readback(gp, texts)
    if not rb.ok:
        raise wc.ProgramError("the posted program failed its read-back: " + "; ".join(rb.lines))
    return texts, rb
