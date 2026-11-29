# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Bridge saw cuts on a machine chain: the blade, straight and mitre cuts, the head angles, the posted records and
the second read-back (docs/BRIDGE_SAW.md). numpy only. Simulation only: no program from this module ran on a control
or a machine, and nothing here claims to match a real machine.

Frames and units. Lengths are mm, angles degrees, feeds mm/min. Cuts are planned in the work frame of the machine
chain (lithocam.machine): the slab plane is xy, z is up, the slab top is at z = slab_top. A cut is a
`lithocam.discsaw.Cut`: its start and end are the BLADE CENTRE at the kerf mid-plane, `normal` is the spindle axis.

No value has a default. `Blade` and `CutRules` take every field from the caller, and a value that is missing, not a
finite number or a bool is refused with a typed refusal (`value_unset`, `value_not_finite`). A finite value outside
its range (a kerf of zero, a kerf wider than the blade, a negative clearance) is refused with `value_out_of_range`.
That code is this module's own (`OWN_CODES`): the code list of the machine layer has none for it yet. The code holds
no physical number of a machine, a blade or a stone.

Named heuristics. The reading of 2026-11-28 found no public rule for the cut order, the plunge, the overcut at a
free end, the stand-off from a blocked end or the turn height of a bridge saw (READING A5). The rules below are
therefore named heuristics, not trade practice. A fabricator's review is pending:
  - "plunge in the blade plane": entry and exit are straight moves in the blade plane between the pass depth and
    `lead_clearance` above the slab top, at `plunge_feed`.
  - "equal step passes": n = ceil(depth / stepdown) passes of equal depth; with `both_directions` they alternate.
  - "overcut by run-out": a free end is overcut by e(d) + `corner_clearance` (the rule of discsaw.profile_cuts).
  - "stand-off from a body": a blocked end stops where the top chord of the kerf is `corner_clearance` short of the
    body, and the uncut rest is reported as a `Remainder`.
  - "turn at the safe height": the head turns only with the blade's lowest point `safe_height` or more above the
    slab top, in the order rise, set A, set C, traverse, plunge.
  - "least head turn": one head direction per cut, by a shortest-path pass over the whole list (cost: total |dC|,
    tie: nearer the middle of the C travel). The order of the cuts is the caller's.

Every open bridge saw model the reading found is GPL (READING part C). No code was copied from any of them.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import discsaw as ds
from . import post
from .machine.chain import EXACT, Chain, finite
from .machine.refusal import MachineError, MachineRefused, Refusal, refuse
from .machine.urdf import q_si

SIDES = ("left", "right", "centre")
OWN_CODES = ("value_out_of_range",)      # refusal codes of this module that lithocam.machine.refusal.CODES lacks
INTRUSION_TOL = 1e-6          # mm: the largest blade intrusion into a keep-out body that counts as none (discsaw)
_PLANE_TOL = 1e-6             # mm: a point of a cut this far off the blade plane is not on it
_AXIS_TOL = 1e-8              # sine of the largest angle between the solved and the wanted blade normal
_SWEEP_A_DEG = 0.5            # sample step of the height proof along a tilt turn
_SWEEP_C_DEG = 5.0            # sample step of the height proof along a head turn (the height does not change with C)
_EZ = np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------- values
def _refused(code: str, reason: str, **detail) -> MachineRefused:
    return MachineRefused(refuse(code, reason, **detail))


def _number(v, what: str) -> float:
    """`v` as a finite float. None is `value_unset`; NaN, infinity, a bool or a string is `value_not_finite`."""
    if v is None:
        raise _refused("value_unset", "{} is not set. No value is assumed".format(what), where=what, value=what)
    return finite(v, what)


def _range(what: str, value, rule: str, **detail) -> MachineRefused:
    """The typed refusal of a value that is finite but outside its range: `value_out_of_range` (OWN_CODES)."""
    shown = "{:g}".format(value) if isinstance(value, float) else repr(value)
    return MachineRefused(Refusal("value_out_of_range", "{} must {}, not {}".format(what, rule, shown),
                                  dict(detail, where=what, value=value, rule=rule)))


def _positive(v, what: str) -> float:
    f = _number(v, what)
    if not f > 0.0:
        raise _range(what, f, "be positive", lo=0.0)
    return f


def _not_negative(v, what: str) -> float:
    f = _number(v, what)
    if f < 0.0:
        raise _range(what, f, "not be negative", lo=0.0)
    return f


def _from_dict(cls, d, what: str):
    if not isinstance(d, Mapping):
        raise MachineError("{} is read from an object with the fields {}".format(what, [f.name for f in fields(cls)]))
    names = [f.name for f in fields(cls)]
    bad = sorted(set(d) - set(names))
    if bad:
        raise MachineError("unknown {} field(s): {}".format(what, bad))
    for n in names:
        if n not in d:
            raise _refused("value_unset", "{} {} is not set. No value is assumed".format(what, n),
                           where="{} {}".format(what, n), value=n)
    return cls(**{n: d[n] for n in names})


@dataclass(frozen=True)
class Blade:
    """A saw blade. Every field is required; none has a default. mm and degrees.

    diameter: the cutting diameter. kerf: the width of the groove (the segment width). core_thickness: the steel
    core, not wider than the kerf. flange_diameter: the clamping flange, which must stay above the slab.
    guard_radius, guard_half_angle_deg: the guard covers the arc of that half angle either side of the blade's top,
    at that radius. The model holds no width of the flange or the guard along the spindle."""
    tool_id: str
    diameter: float
    kerf: float
    core_thickness: float
    flange_diameter: float
    guard_radius: float
    guard_half_angle_deg: float

    def __post_init__(self):
        if self.tool_id is None or (isinstance(self.tool_id, str) and not self.tool_id.strip()):
            raise _refused("value_unset", "blade tool_id is not set. No name is assumed", where="blade tool_id",
                           value="tool_id")
        if not isinstance(self.tool_id, str):
            raise _range("blade tool_id", self.tool_id, "be a text")
        for n in ("diameter", "kerf", "core_thickness", "flange_diameter", "guard_radius", "guard_half_angle_deg"):
            object.__setattr__(self, n, _positive(getattr(self, n), "blade " + n))
        if not self.kerf < self.diameter:
            raise _range("blade kerf", self.kerf, "be below the diameter {:g}".format(self.diameter),
                         hi=self.diameter)
        if self.core_thickness > self.kerf:
            raise _range("blade core_thickness", self.core_thickness, "not be wider than the kerf {:g}".format(
                self.kerf), hi=self.kerf)
        if not self.flange_diameter < self.diameter:
            raise _range("blade flange_diameter", self.flange_diameter, "be below the diameter {:g}".format(
                self.diameter), hi=self.diameter)
        if not self.guard_radius > 0.5 * self.diameter:
            raise _range("blade guard_radius", self.guard_radius, "be above the blade radius {:g}".format(
                0.5 * self.diameter), lo=0.5 * self.diameter)
        if self.guard_half_angle_deg > 180.0:
            raise _range("blade guard_half_angle_deg", self.guard_half_angle_deg, "be at most 180", hi=180.0)

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def flange_radius(self) -> float:
        return 0.5 * self.flange_diameter

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d) -> "Blade":
        """A blade from an object that names every field. A missing field is `value_unset`."""
        return _from_dict(Blade, d, "blade")


@dataclass(frozen=True)
class CutRules:
    """The rules of the cuts. Every field is required; none has a default. mm, mm/min, rev/min.

    stepdown: the largest depth of one pass, along the blade. clearance: the least height of the flange and the
    guard above the slab top in a cut, and of the blade's lowest point above it in a turn. corner_clearance: the
    overcut beyond the run-out at a free end and the stand-off of the kerf's top chord from a body at a blocked end.
    lead_clearance: the height of the blade's lowest point above the slab top where a plunge starts and a rise ends.
    through_extra: how far a through cut goes past the slab underside, along the blade. bed_depth: how deep the
    blade may cut into the sacrificial bed under the slab. safe_height: the height of the blade's lowest point above
    the slab top in every turn and traverse. both_directions: step passes alternate. feed, plunge_feed, rpm."""
    stepdown: float
    clearance: float
    corner_clearance: float
    lead_clearance: float
    through_extra: float
    bed_depth: float
    safe_height: float
    both_directions: bool
    feed: float
    plunge_feed: float
    rpm: float

    def __post_init__(self):
        for n in ("stepdown", "clearance", "lead_clearance", "safe_height", "feed", "plunge_feed", "rpm"):
            object.__setattr__(self, n, _positive(getattr(self, n), "rule " + n))
        for n in ("corner_clearance", "through_extra", "bed_depth"):
            object.__setattr__(self, n, _not_negative(getattr(self, n), "rule " + n))
        if self.both_directions is None:
            raise _refused("value_unset", "rule both_directions is not set. No value is assumed",
                           where="rule both_directions", value="both_directions")
        if not isinstance(self.both_directions, bool):
            raise _range("rule both_directions", self.both_directions, "be true or false")
        if self.safe_height < self.clearance or self.safe_height < self.lead_clearance:
            raise _range("rule safe_height", self.safe_height, "not be below clearance {:g} or lead_clearance {:g}"
                         .format(self.clearance, self.lead_clearance), lo=max(self.clearance, self.lead_clearance))

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d) -> "CutRules":
        """The rules from an object that names every field. A missing field is `value_unset`."""
        return _from_dict(CutRules, d, "rule")


@dataclass
class Remainder:
    """Stone that a cut leaves for a follow-up tool. `vertex` is the end point of the cut line the remainder is at.
    `length_mm` is the uncut length at the bottom of the groove (at the slab underside, or at the depth of a blind
    cut), `top_mm` the uncut length at the slab top, `depth_mm` the depth of the deepest pass along the blade.
    `cut_id` and `part_id` are the caller's to fill."""
    cut_id: object
    part_id: object
    vertex: Tuple[float, float]
    kind: str
    length_mm: float
    depth_mm: float
    end: str = ""               # "a" or "b": which end of the cut line
    top_mm: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _is(v, cls, what: str):
    if v is None:
        raise _refused("value_unset", "{} is not given. None is assumed".format(what), where=what, value=what)
    if not isinstance(v, cls):
        raise MachineError("{} must be a {}, not {!r}".format(what, cls.__name__, type(v).__name__))
    return v


def _vec(v, n: int, what: str) -> np.ndarray:
    if v is None:
        raise _refused("value_unset", "{} is not set. No value is assumed".format(what), where=what, value=what)
    try:
        items = list(v)
    except TypeError:
        raise MachineError("{} must be {} numbers".format(what, n))
    if len(items) != n:
        raise MachineError("{} must be {} numbers".format(what, n))
    return np.array([_number(x, "{} [{}]".format(what, i)) for i, x in enumerate(items)])


# ---------------------------------------------------------------- keep-out bodies
@dataclass
class _Body:
    """A body the blade must stay out of: the prism under `P` (CCW), its bevelled solid (`bevels`, the discsaw
    convention per edge), or everything outside `P` (`outside`: the stone around a cutout)."""
    P: np.ndarray
    bevels: Optional[np.ndarray]
    outside: bool

    def section(self, zeta: float) -> np.ndarray:
        """The outline at the vertical depth `zeta` below the slab top."""
        if self.bevels is None:
            return self.P
        _, _, nrm = ds._edge_frames(self.P)
        return ds._section_vertices(self.P, nrm, np.tan(np.radians(self.bevels)), zeta)[0]

    def reach(self, V, a, t, n, L, s0, s1) -> Tuple[float, float]:
        return (_reach_outside if self.outside else ds._free_reach)(V, a, t, n, L, s0, s1)


def _body(x, i: int) -> _Body:
    what = "keep_out body {}".format(i)
    bevels, outside, outline = None, False, x
    if isinstance(x, Mapping):
        bad = sorted(set(x) - {"outline", "bevels", "solid"})
        if bad or "outline" not in x:
            raise MachineError("{} holds outline, bevels and solid, not {}".format(what, bad or sorted(x)))
        outline, bevels = x["outline"], x.get("bevels")
        solid = x.get("solid", "inside")
        if solid not in ("inside", "outside"):
            raise MachineError("{}: solid must be \"inside\" or \"outside\", not {!r}".format(what, solid))
        outside = solid == "outside"
    try:
        A = np.array([[_number(v, what + " coordinate") for v in row] for row in outline], dtype=float)
        P = ds._check_outline(A)
    except MachineError:
        raise
    except (TypeError, ValueError) as e:
        raise MachineError("{}: {}".format(what, e))
    if bevels is not None:
        try:
            b = np.array([_number(v, what + " bevel") for v in np.atleast_1d(np.asarray(bevels, dtype=object))])
            b = np.broadcast_to(b, (len(P),)).copy()
        except ValueError:
            raise MachineError("{}: bevels is one angle or one per edge ({} edges)".format(what, len(P)))
        if np.any(np.abs(b) > ds.MAX_BEVEL_DEG):
            raise _range(what + " bevel", float(b[np.argmax(np.abs(b))]), "be within {:g} deg of the vertical".format(
                ds.MAX_BEVEL_DEG), lo=-ds.MAX_BEVEL_DEG, hi=ds.MAX_BEVEL_DEG)
        bevels = b if np.any(b != 0.0) else None
    if outside and bevels is not None:
        raise MachineError("{}: a bevelled body with solid \"outside\" is not covered".format(what))
    return _Body(P, bevels, outside)


def _reach_outside(V, a, t, n, L, s0, s1) -> Tuple[float, float]:
    """As discsaw._free_reach for a body that is everything outside the polygon V: the nearest u (along the line,
    from a) at which the polygon's boundary lies in the strip s0 < w < s1, beyond the line's midpoint (forward) and
    before it (back). A strip whose midpoint section is not inside the polygon is blocked at the midpoint."""
    d = V - a
    U, W = d @ t, d @ n
    lo, hi, mid = s0 + ds._EPS, s1 - ds._EPS, 0.5 * L
    uf, ub = math.inf, -math.inf
    m = len(V)
    for i in range(m):
        u0, w0, u1, w1 = U[i], W[i], U[(i + 1) % m], W[(i + 1) % m]
        if abs(w1 - w0) < 1e-300:
            if not lo <= w0 <= hi:
                continue
            ta, tb = 0.0, 1.0
        else:
            ta, tb = sorted(((lo - w0) / (w1 - w0), (hi - w0) / (w1 - w0)))
            ta, tb = max(ta, 0.0), min(tb, 1.0)
            if ta > tb:
                continue
        ua, ue = u0 + ta * (u1 - u0), u0 + tb * (u1 - u0)
        umin, umax = min(ua, ue), max(ua, ue)
        if umax >= mid:
            uf = min(uf, max(umin, mid))
        if umin <= mid:
            ub = max(ub, min(umax, mid))
    c = a + mid * t + 0.5 * (s0 + s1) * n
    if float(ds._sd_polygon(V, c[None, :])[0]) >= 0.0:
        return mid, mid
    return uf, ub


# ---------------------------------------------------------------- cut primitives
def _line_cut(kind, a, b, bevel_deg, slab_top, thickness, blade, rules, side, keep_out, depth, complete):
    blade, rules = _is(blade, Blade, "blade"), _is(rules, CutRules, "rules")
    a2, b2 = _vec(a, 2, "cut point a"), _vec(b, 2, "cut point b")
    top = _number(slab_top, "slab_top")
    thick = _positive(thickness, "thickness")
    beta = _number(bevel_deg, "bevel_deg")
    if abs(beta) > ds.MAX_BEVEL_DEG:
        raise _refused("tilt_limit", "a bevel of {:g} deg is above the {:g} deg that the saw cuts accept (the cap of "
                       "lithocam.discsaw)".format(beta, ds.MAX_BEVEL_DEG), bevel_deg=beta, cap_deg=ds.MAX_BEVEL_DEG,
                       rule="discsaw.MAX_BEVEL_DEG")
    if not isinstance(side, str) or side not in SIDES:
        raise _range("side", side, "be one of {}".format(", ".join(SIDES)))
    if not isinstance(complete, bool):
        raise _range("complete", complete, "be true or false")
    L = float(np.hypot(*(b2 - a2)))
    if not L > 1e-9:
        raise _range("the length of the cut line from a to b", L, "be above zero", lo=0.0)
    t2 = (b2 - a2) / L
    n2 = np.array([t2[1], -t2[0]]) * (-1.0 if side == "left" else 1.0)       # towards the kerf (the waste side)
    R, rf, k, cc = blade.radius, blade.flange_radius, blade.kerf, rules.corner_clearance
    br = math.radians(beta)
    cb, sb, tb = math.cos(br), math.sin(br), math.tan(br)
    w_lo, w_hi = (-0.5 * k, 0.5 * k) if side == "centre" else (0.0, k)       # the blade faces, along N from the line
    low_w = min(w_lo * sb, w_hi * sb)             # the lower kerf face sits this much deeper (negative or zero)
    t3 = np.array([t2[0], t2[1], 0.0])
    n3 = np.array([n2[0], n2[1], 0.0])
    N3 = cb * n3 + sb * _EZ
    up = cb * _EZ - sb * n3
    t_in = thick / cb
    through = depth is None
    d_final = t_in + rules.through_extra if through else _positive(depth, "depth")
    where = "{} cut ({:g}, {:g}) to ({:g}, {:g})".format(kind, a2[0], a2[1], b2[0], b2[1])

    # the bed under the slab
    if through and rules.through_extra > rules.bed_depth + 1e-9:
        raise _refused("bed_too_thin", "{}: through_extra {:g} mm is above the bed depth {:g} mm".format(
            where, rules.through_extra, rules.bed_depth), through_extra=rules.through_extra,
            bed_depth=rules.bed_depth)
    into_bed = d_final * cb - low_w - thick       # vertical depth of the blade's lowest point under the slab
    if into_bed > rules.bed_depth + 1e-9:
        raise _refused("bed_too_thin", "{}: the blade's lowest point goes {:.3f} mm under the slab, the bed is "
                       "{:g} mm deep".format(where, into_bed, rules.bed_depth), into_bed=into_bed,
                       bed_depth=rules.bed_depth)
    # the flange and the guard stay above the slab top
    limit, binds = ds.max_cut_depth(R, rf, rules.clearance, beta), "flange"
    if blade.guard_half_angle_deg > 90.0:
        g = R + blade.guard_radius * math.cos(math.radians(blade.guard_half_angle_deg)) - rules.clearance / cb
        if g < limit:
            limit, binds = g, "guard"
    if d_final > limit + 1e-9:
        raise _refused("blade_depth_limit", "{}: the cut needs a depth of {:.3f} mm along the blade, but blade {} "
                       "({:g} mm) reaches {:.3f} mm with its {} {:g} mm above the slab top".format(
                           where, d_final, blade.tool_id, blade.diameter, limit, binds, rules.clearance),
                       depth=d_final, limit=limit, binds=binds, blade=blade.tool_id)

    if keep_out is None or isinstance(keep_out, (Mapping, np.ndarray, str)):
        raise MachineError("keep_out is a list of bodies (an outline or an object each), not one body")
    bodies = [_body(x, i) for i, x in enumerate(keep_out)]
    base = np.array([a2[0], a2[1], top])
    n_pass = max(1, int(math.ceil(d_final / rules.stepdown - 1e-9)))
    cuts: List[ds.Cut] = []
    u_b = u_f = 0.0
    for j in range(n_pass):
        d = d_final * (j + 1) / n_pass
        h_b = min(d, t_in)
        e0 = ds.runout(R, d)
        cap_f, cap_b = math.inf, -math.inf
        for B in bodies:
            zs = [0.0] if (beta == 0.0 and B.bevels is None) else np.linspace(0.0, h_b * cb, 7).tolist()
            for z in zs:
                uf, ub = B.reach(B.section(z), a2, t2, n2, L, z * tb + w_lo / cb, z * tb + w_hi / cb)
                ej = ds.runout(R, d - (z + low_w) / cb)
                cap_f, cap_b = min(cap_f, uf - ej), max(cap_b, ub + ej)
        u_f = min(L + e0 + cc, cap_f - cc)
        u_b = max(-(e0 + cc), cap_b + cc)
        if u_f < u_b - 1e-9:
            raise _refused(
                "blade_runout_exceeds_edge", "{}: pass {} at depth {:.3f} mm has a run-out of {:.3f} mm at each end; "
                "the blade does not fit between the ends of the line, which leave {:.3f} mm for its lowest point"
                .format(where, j, d, e0, u_f - u_b), pass_index=j, depth=d, runout=e0, edge_length=L,
                free_length=u_f - u_b)
        e_bot = ds.runout(R, d - h_b)
        oc = (max(0.0, -u_b), max(0.0, u_f - L))
        un = (max(0.0, u_b - e_bot), max(0.0, (L - u_f) - e_bot))

        def centre(u, dd=d):
            return base + u * t3 + (R - dd) * up + 0.5 * (w_lo + w_hi) * N3

        # the lead points: the lowest point of the blade body (its lower kerf face) lead_clearance above the top
        lift = (d + (rules.lead_clearance - low_w) / cb) * up
        back = rules.both_directions and j % 2 == 1
        us, ue = (u_f, u_b) if back else (u_b, u_f)
        si, ei = (1, 0) if back else (0, 1)
        cuts.append(ds.Cut(
            edge=0, pass_index=j, start=tuple(centre(us).tolist()), end=tuple(centre(ue).tolist()),
            normal=tuple(N3.tolist()), direction=tuple((-t3 if back else t3).tolist()), depth=float(d),
            bevel=float(beta), kind=kind, overcut_mm=oc[0] + oc[1], uncut_mm=un[0] + un[1], radius=R, kerf=float(k),
            top=float(top), lead_in=tuple((centre(us) + lift).tolist()), lead_out=tuple((centre(ue) + lift).tolist()),
            overcut_start=oc[si], overcut_end=oc[ei], uncut_start=un[si], uncut_end=un[ei], through=through))

    # what the deepest pass leaves at each end of the line
    e0, e_bot = ds.runout(R, d_final), ds.runout(R, d_final - min(d_final, t_in))
    rem: List[Remainder] = []
    for end, vertex, gap in (("a", a2, u_b), ("b", b2, L - u_f)):
        if gap - e_bot > 1e-9:
            rem.append(Remainder(None, None, (float(vertex[0]), float(vertex[1])), "stop_short",
                                 float(gap - e_bot), float(d_final), end, float(max(0.0, gap - e0))))
    if complete and rem:
        raise _refused("blade_overcut", "{}: a complete cut was asked for, but the blade must stop short of a body "
                       "at {}: {:.3f} mm would stay uncut at the bottom. Cutting it would saw into the body".format(
                           where, " and ".join("end " + r.end for r in rem), max(r.length_mm for r in rem)),
                       remainders=[r.to_dict() for r in rem])
    for i, B in enumerate(bodies):
        rep = ds.blade_intrudes(cuts, B.P, thick, solid="outside" if B.outside else "inside", bevels=B.bevels)
        if rep.max_intrusion > INTRUSION_TOL:
            raise _refused("blade_overcut", "{}: the blade would enter keep_out body {} by {:.6f} mm".format(
                where, i, rep.max_intrusion), body=i, intrusion=float(rep.max_intrusion), limit=INTRUSION_TOL)
    return cuts, rem


def straight_cut(a, b, *, slab_top, thickness, blade, rules, side, keep_out=(), depth=None, complete=False
                 ) -> Tuple[List[ds.Cut], List[Remainder]]:
    """Step passes of a vertical saw cut along the line a -> b (2D points in the work frame, mm) and what it leaves.

    `side`: where the kerf lies, seen along a -> b: "right" or "left" put the kerf face on the line and the blade
    mid-plane kerf/2 to that side (the waste side); "centre" puts the mid-plane on the line. An edge of a
    counter-clockwise part outline has its waste on the right.
    `keep_out`: the bodies the blade must stay out of. Each is a counter-clockwise outline (the prism under it), an
    object {"outline", "bevels"} (a part with bevelled edges, the discsaw convention), or an object
    {"outline", "solid": "outside"} (the stone around a cutout). A part whose edge is cut belongs here too.
    `depth`: None for a through cut (thickness plus `through_extra`), else the depth of a blind cut along the blade.
    `complete`: True refuses (`blade_overcut`) a cut that must stop short of a body instead of returning the rest.

    Returns (one discsaw.Cut per pass, the remainders). Refusals: `bed_too_thin`, `blade_depth_limit`,
    `blade_runout_exceeds_edge`, `blade_overcut`. The result is checked with discsaw.blade_intrudes against every
    body."""
    return _line_cut("straight", a, b, 0.0, slab_top, thickness, blade, rules, side, keep_out, depth, complete)


def mitre_cut(a, b, *, bevel_deg, slab_top, thickness, blade, rules, side, keep_out=(), depth=None, complete=False
              ) -> Tuple[List[ds.Cut], List[Remainder]]:
    """As `straight_cut` with the blade tilted about the line a -> b at the slab top (the discsaw convention):
    `bevel_deg` positive leans the cut face towards the kerf side going down, negative undercuts the other side.
    Depths are along the blade. A bevel above 75 deg is refused (`tilt_limit`, the cap of lithocam.discsaw)."""
    return _line_cut("mitre", a, b, bevel_deg, slab_top, thickness, blade, rules, side, keep_out, depth, complete)


# ---------------------------------------------------------------- the machine
@dataclass(frozen=True)
class _Saw:
    c: str                     # the head joint: turns about the vertical
    a: str                     # the tilt joint, carried by the head
    lin: Tuple[str, ...]       # the prismatic joints
    c_axis: Tuple[float, ...]  # the head axis in the work frame


def _saw(chain) -> _Saw:
    """The joints of a bridge saw chain: three prismatic joints and two revolute joints that turn the blade, the
    first about the work frame's z axis. Any other chain is refused."""
    if not isinstance(chain, Chain):
        raise MachineError("a bridge saw needs a lithocam.machine.Chain, not {!r}".format(type(chain).__name__))
    rev, link = [], chain.frames["tool"].link
    while link != "world":
        j = chain.joints[link]
        if j.type == "revolute" and chain.side(j.name) == "tool":
            rev.append(j)
        link = j.parent
    rev = rev[::-1]
    moving = chain.moving()
    lin = [j for j in moving if j.type == "prismatic" and chain.side(j.name) != "none"]
    other = [j.name for j in moving if j not in rev and j not in lin]
    if len(rev) != 2 or len(lin) != 3 or other:
        raise MachineError("chain {} is not a bridge saw: it needs three prismatic joints and two revolute joints "
                           "that turn the blade (head, then tilt), and no other moving joint. It has {} prismatic, "
                           "{} on the blade side revolute, and also moves {}".format(chain.id, len(lin), len(rev),
                                                                                     other))
    if any(j.endless for j in rev):
        raise MachineError("chain {}: an endless head or tilt joint is not covered by the saw sequence (every "
                           "machine the reading found has a limited C)".format(chain.id))
    q0 = np.zeros(len(moving))
    T0 = chain.fk(q0)
    w = (T0[rev[0].parent] @ rev[0].T0)[:3, :3] @ np.asarray(rev[0].axis)
    w = chain.frame("work", q0)[:3, :3].T @ w
    if abs(abs(float(w[2])) - 1.0) > 1e-9:
        raise MachineError("chain {}: the head joint {} does not turn about the z axis of the work frame (its axis "
                           "there is {})".format(chain.id, rev[0].name, np.round(w, 9).tolist()))
    return _Saw(rev[0].name, rev[1].name, tuple(j.name for j in lin), tuple(float(v) for v in w))


def _unit(v, what: str) -> np.ndarray:
    a = _vec(v, 3, what)
    n = float(np.linalg.norm(a))
    if not n > 1e-12:
        raise MachineError("{} must not be a zero vector".format(what))
    return a / n


def _guard_frame(chain: Chain) -> Tuple[np.ndarray, np.ndarray]:
    """(up, rotation): the direction that points up (work +z) in the blade plane at the chain's zero pose, in the
    tool frame, and the guard box axes there (x along the chord, y up, z along the spindle)."""
    Rw = chain.tool_in_work(np.zeros(len(chain.moving())))[:3, :3]
    u = Rw.T @ _EZ
    u[2] = 0.0
    if not np.linalg.norm(u) > 1e-9:
        raise MachineError("chain {}: the blade is horizontal at the zero pose, so its top is not defined".format(
            chain.id))
    u = u / np.linalg.norm(u)
    return u, np.column_stack([[u[1], -u[0], 0.0], u, [0.0, 0.0, 1.0]])


def _rpy_deg(R: np.ndarray) -> List[float]:
    """roll, pitch, yaw (deg) with R = Rz(yaw) Ry(pitch) Rx(roll), the convention of the machine file."""
    sp = -float(R[2, 0])
    if abs(sp) < 1.0 - 1e-12:
        r, p, y = math.atan2(R[2, 1], R[2, 2]), math.asin(sp), math.atan2(R[1, 0], R[0, 0])
    else:                                         # pitch +-90: only roll -+ yaw is defined; yaw is set to zero
        p, y = math.copysign(0.5 * math.pi, sp), 0.0
        r = math.atan2(math.copysign(1.0, sp) * R[0, 1], R[1, 1])
    return [math.degrees(v) + 0.0 for v in (r, p, y)]


def attach_blade(chain: Chain, blade: Blade) -> Chain:
    """A new chain with the blade's three bodies on the link that carries the tool frame: `blade` (a cylinder of
    the blade radius and the kerf width on the spindle axis, `cutting`), `flange` (a cylinder, never cutting) and
    `guard` (a box around the hull of the covered arc at `guard_radius`, never cutting). The chain given is not
    changed. The Blade model holds no width of the flange or the guard along the spindle, so both get the kerf
    width: contact of their sides is not checked."""
    _saw(chain)
    blade = _is(blade, Blade, "blade")
    f = chain.frames["tool"]
    if any(b.link == f.link and b.name in ("blade", "flange", "guard") for b in chain.bodies):
        raise MachineError("chain {} already carries a blade on link {}".format(chain.id, f.link))
    up, Rg = _guard_frame(chain)
    h = math.radians(blade.guard_half_angle_deg)
    gr = blade.guard_radius
    lo = gr * math.cos(h)                                        # the lowest point of the arc, along `up`
    half = gr * math.sin(h) if blade.guard_half_angle_deg <= 90.0 else gr
    Tg = f.T.copy()
    Tg[:3, 3] = (f.T @ np.append(up * 0.5 * (gr + lo), 1.0))[:3]
    Tg[:3, :3] = f.T[:3, :3] @ Rg
    src = "blade {}: {{}} given by the caller of lithocam.bridgesaw.attach_blade".format(blade.tool_id)
    at_tool = {"xyz": [float(v) for v in f.xyz], "rpy": [float(v) for v in f.rpy]}
    new = [{"name": "blade", "shape": "cylinder", "size": [blade.radius, blade.kerf], "origin": at_tool,
            "class": "blade", "cutting": True, "source": src.format("diameter and kerf")},
           {"name": "flange", "shape": "cylinder", "size": [blade.flange_radius, blade.kerf], "origin": at_tool,
            "class": "flange", "cutting": False,
            "source": src.format("flange_diameter") + "; its width along the spindle is not in the Blade model, "
            "the kerf is used"},
           {"name": "guard", "shape": "box", "size": [2.0 * half, gr - lo, blade.kerf],
            "origin": {"xyz": [float(v) for v in Tg[:3, 3]], "rpy": _rpy_deg(Tg[:3, :3])},
            "class": "guard", "cutting": False,
            "source": src.format("guard_radius and guard_half_angle_deg") + "; a box around the hull of the covered "
            "arc; its width along the spindle is not in the Blade model, the kerf is used"}]
    d = chain.to_dict()
    for L in d["links"]:
        if L["name"] == f.link:
            L["bodies"] = list(L.get("bodies", [])) + new
    out = Chain.from_dict(d)
    g = next(b for b in out.bodies if b.link == f.link and b.name == "guard")
    if np.abs(g.T - Tg).max() > 1e-9:
        raise MachineError("the guard frame did not survive the machine file's angles")
    return out


def lowest_point(chain: Chain, q, radius: float, kerf: float) -> float:
    """The work-frame z of the lowest point of a blade (a disc of `radius` and width `kerf` on the tool frame) at
    the joint values `q`, by forward kinematics."""
    T = chain.tool_in_work(q)
    nz = max(-1.0, min(1.0, float(T[2, 2])))
    return float(T[2, 3]) - radius * math.sqrt(1.0 - nz * nz) - 0.5 * kerf * abs(nz)


@dataclass
class AxisCut:
    """One cut pass on the machine: the cut, the head angles (constant inside the cut) and the joint values at the
    four points of the cutting blocks. `sequence` also fills the rapid way to the lead-in (`approach`), the final
    rise (`retract`, on the last cut) and the rules it was planned with. Joint values are {joint: mm or deg}."""
    cut: ds.Cut
    c_deg: float
    a_deg: float
    joints: Tuple[str, str]                     # the head joint and the tilt joint
    lead_in: Dict[str, float]
    start: Dict[str, float]
    end: Dict[str, float]
    lead_out: Dict[str, float]
    index: int = -1                             # the position in the sequence; -1: not sequenced
    approach: List[Tuple[str, Dict[str, float]]] = field(default_factory=list)
    retract: List[Tuple[str, Dict[str, float]]] = field(default_factory=list)
    rules: Optional[CutRules] = None

    def to_dict(self) -> dict:
        return {"index": self.index, "cut": asdict(self.cut), "c_deg": self.c_deg, "a_deg": self.a_deg,
                "joints": list(self.joints), "lead_in": dict(self.lead_in), "start": dict(self.start),
                "end": dict(self.end), "lead_out": dict(self.lead_out),
                "approach": [[k, dict(q)] for k, q in self.approach],
                "retract": [[k, dict(q)] for k, q in self.retract],
                "rules": None if self.rules is None else self.rules.to_dict()}


@dataclass
class _Geo:
    N: np.ndarray
    t: np.ndarray
    R: float
    kerf: float
    top: float
    pts: Dict[str, np.ndarray]                  # lead_in, start, end, lead_out: blade centres


def _geo(cut) -> _Geo:
    """The checked geometry of a cut. A cut whose points are not on its own blade plane is refused."""
    _is(cut, ds.Cut, "cut")
    what = "cut edge {} pass {}".format(cut.edge, cut.pass_index)
    for k in ("lead_in", "lead_out"):
        if getattr(cut, k) is None or len(tuple(getattr(cut, k))) == 0:
            raise _refused("value_unset", "{} has no {}. None is assumed".format(what, k), where=what, value=k)
    N, t = _unit(cut.normal, what + " normal"), _unit(cut.direction, what + " direction")
    pts = {k: _vec(getattr(cut, k), 3, "{} {}".format(what, k)) for k in ("lead_in", "start", "end", "lead_out")}
    for k, p in pts.items():
        off = abs(float((p - pts["start"]) @ N))
        if off > _PLANE_TOL:
            raise MachineError("{}: its {} lies {:.6f} mm off the blade plane; the blade would move across its own "
                               "plane".format(what, k, off))
    return _Geo(N, t, _positive(cut.radius, what + " radius"), _positive(cut.kerf, what + " kerf"),
                _number(cut.top, what + " top"), pts)


def _snap(deg: float) -> float:
    return round(float(deg), 9) + 0.0


def _equivalents(chain: Chain, joint: str, deg: float) -> List[float]:
    lo, hi = chain.joints[joint].limits
    k0, k1 = math.ceil((lo - EXACT - deg) / 360.0), math.floor((hi + EXACT - deg) / 360.0)
    return [_snap(deg + 360.0 * k) for k in range(k0, k1 + 1)]


def _pole_angles(chain: Chain, s: _Saw, v: np.ndarray, t: np.ndarray) -> List[Tuple[float, float]]:
    """Head and tilt angles for a blade normal on the head axis, where the normal cannot show C: C comes from the
    cut direction (the two head directions that put the tool x axis along it)."""
    held = chain.rotary_held(v, s.c, 0.0)
    if held is None:
        return []
    q = {j.name: 0.0 for j in chain.moving()}
    q.update(held)
    x0 = chain.tool_in_work(q)[:3, 0]
    w = np.asarray(s.c_axis)
    u, d = x0 - w * float(w @ x0), t - w * float(w @ t)
    if np.linalg.norm(u) < 1e-9 or np.linalg.norm(d) < 1e-9:
        return []
    c0 = math.degrees(math.atan2(float(w @ np.cross(u, d)), float(u @ d)))
    out = []
    for c in (c0, c0 + 180.0):
        h = chain.rotary_held(v, s.c, c)
        if h is not None:
            out.append((h[s.c], h[s.a]))
    return out


def candidates(chain: Chain, cut: ds.Cut) -> List[Tuple[float, float]]:
    """Every (C, A) in degrees inside the limits that puts the blade on the cut's plane, sorted. A vertical cut has
    two head directions (the spindle on either side), each repeated by 360 deg inside the C limits. A mitre has one.
    Refusals: `ik_residual` (the head cannot reach the plane at all), `tilt_limit` (A outside its limits),
    `c_windup_limit` (no C inside its limits), each with the needed angles and the limits."""
    s, g = _saw(chain), _geo(cut)
    what = "cut edge {} pass {}".format(cut.edge, cut.pass_index)
    raw: List[Tuple[float, float]] = []
    for sign in (1.0, -1.0):
        v = sign * g.N
        if chain.pole(v) == s.c:
            raw += _pole_angles(chain, s, v, g.t)
        else:
            raw += [(sol[s.c], sol[s.a]) for sol in chain.rotary_for_axis(v)]
    if not raw:
        raise _refused("ik_residual", "{}: the head and the tilt cannot put the blade on the plane with the normal "
                       "{}".format(what, np.round(g.N, 6).tolist()), normal=g.N.tolist(), where=what)
    tilted = [(c, a2) for c, a in raw for a2 in _equivalents(chain, s.a, a)]
    if not tilted:
        raise _refused("tilt_limit", "{}: the blade plane needs the tilt {} at {} deg, outside its limits {} to {} "
                       "deg".format(what, s.a, sorted({round(a, 6) for _, a in raw}), *chain.joints[s.a].limits),
                       joint=s.a, needed=sorted({_snap(a) for _, a in raw}), lo=chain.joints[s.a].limits[0],
                       hi=chain.joints[s.a].limits[1], where=what)
    out = sorted({(c2, a) for c, a in tilted for c2 in _equivalents(chain, s.c, c)})
    if not out:
        need = sorted({_snap(c - 360.0 * math.floor((c + 180.0) / 360.0)) for c, _ in tilted})
        raise _refused("c_windup_limit", "{}: the cut needs the head {} at {} deg (or a full turn from there), "
                       "outside its limits {} to {} deg. No angle is clamped".format(
                           what, s.c, need, *chain.joints[s.c].limits),
                       joint=s.c, needed=need, lo=chain.joints[s.c].limits[0], hi=chain.joints[s.c].limits[1],
                       where=what)
    return out


def _full(chain: Chain, lin: Dict[str, float], rot: Dict[str, float]) -> Dict[str, float]:
    q = {j.name: 0.0 for j in chain.moving()}
    q.update(lin)
    q.update(rot)
    return q


def _checked(chain: Chain, q: Dict[str, float], where: str) -> Dict[str, float]:
    r = chain.check_limits(q, where=where)
    if r is not None:
        raise MachineRefused(r)
    return q


def solve_cut(chain: Chain, cut: ds.Cut, c_deg, a_deg) -> AxisCut:
    """The joint values of one cut with the head at `c_deg` and the tilt at `a_deg`, both constant in the cut. The
    angles must put the blade on the cut's plane exactly (`ik_residual` otherwise; nothing is fitted). Refusals:
    `c_windup_limit` and `tilt_limit` (an angle outside its limits) and `travel_limit` (X, Y or Z outside its
    travel at the lead-in, the start, the end or the lead-out), each with the joint, the value and the limits."""
    s, g = _saw(chain), _geo(cut)
    c, a = _number(c_deg, "the head angle c_deg"), _number(a_deg, "the tilt angle a_deg")
    what = "cut edge {} pass {}".format(cut.edge, cut.pass_index)
    for name, v, code in ((s.c, c, "c_windup_limit"), (s.a, a, "tilt_limit")):
        lo, hi = chain.joints[name].limits
        if not lo - EXACT <= v <= hi + EXACT:
            raise _refused(code, "{}: joint {} at {:g} deg is outside its limits {:g} to {:g} deg. No angle is "
                           "clamped".format(what, name, v, lo, hi), joint=name, needed=[v], value=v, lo=lo, hi=hi,
                           where=what)
    rot = {s.c: c, s.a: a}
    n = chain.tool_in_work(_full(chain, {}, rot))[:3, 2]
    off = float(np.linalg.norm(np.cross(n, g.N)))
    if off > _AXIS_TOL:
        raise _refused("ik_residual", "{}: {} {:g} and {} {:g} deg put the blade {:.6f} deg off the cut's plane. No "
                       "nearest fit is used".format(what, s.c, c, s.a, a, math.degrees(math.asin(min(1.0, off)))),
                       residual_deg=math.degrees(math.asin(min(1.0, off))), rotary=dict(rot), where=what)
    q = {k: _checked(chain, _full(chain, chain.solve_linear(p, rot), rot), "{} {}".format(what, k))
         for k, p in g.pts.items()}
    return AxisCut(cut, c, a, (s.c, s.a), q["lead_in"], q["start"], q["end"], q["lead_out"])


def _lift(chain: Chain, s: _Saw, q: Dict[str, float], dz: float) -> Dict[str, float]:
    """`q` with the blade centre moved by dz along the work frame's z axis, the head angles unchanged."""
    rot = {s.c: q[s.c], s.a: q[s.a]}
    p = chain.tool_in_work(q)[:3, 3] + dz * _EZ
    return _full(chain, chain.solve_linear(p, rot), rot)


def _sweep_low(chain: Chain, q: Dict[str, float], joint: str, a1: float, step: float, R: float, kerf: float) -> float:
    """The lowest blade point (work z) while one joint turns from its value in `q` to `a1`, sampled."""
    a0 = q[joint]
    n = max(1, int(math.ceil(abs(a1 - a0) / step)))
    return min(lowest_point(chain, dict(q, **{joint: a0 + (a1 - a0) * i / n}), R, kerf) for i in range(n + 1))


def _transition(chain: Chain, s: _Saw, prev: Optional[AxisCut], nxt: AxisCut, rules: CutRules, i: int
                ) -> List[Tuple[str, Dict[str, float]]]:
    """The rapid way from the lead-out of `prev` to the point above the lead-in of `nxt`: rise, set A, set C,
    traverse. Each turn moves one joint, with the blade's lowest point `safe_height` or more above the slab top,
    proved by forward kinematics on samples of the turn. A lead point that is already higher is not lowered. The
    next pass of the same cut line needs no way: its lead-in is reached in the blade plane at the lead height."""
    R, kerf = nxt.cut.radius, nxt.cut.kerf
    top = nxt.cut.top if prev is None else max(prev.cut.top, nxt.cut.top)
    safe, where = top + rules.safe_height, "cut {} approach".format(i)
    if prev is None:
        q = _lift(chain, s, nxt.lead_in, max(0.0, safe - lowest_point(chain, nxt.lead_in, R, kerf)))
        return [("traverse", _checked(chain, q, where + " traverse"))]
    dc, da = nxt.c_deg - prev.c_deg, nxt.a_deg - prev.a_deg
    turn = abs(dc) > 1e-9 or abs(da) > 1e-9
    p0, p1 = chain.tool_in_work(prev.lead_out)[:3, 3], chain.tool_in_work(nxt.lead_in)[:3, 3]
    if not turn and nxt.cut.edge == prev.cut.edge and nxt.cut.pass_index == prev.cut.pass_index + 1 and \
            abs(float((p1 - p0) @ _unit(nxt.cut.normal, "normal"))) <= _PLANE_TOL and abs(p1[2] - p0[2]) <= _PLANE_TOL:
        return []
    q = _lift(chain, s, prev.lead_out, max(0.0, safe - lowest_point(chain, prev.lead_out, R, kerf)))
    if turn:
        for _ in range(3):
            qa = dict(q, **{s.a: nxt.a_deg})
            low = min(_sweep_low(chain, q, s.a, nxt.a_deg, _SWEEP_A_DEG, R, kerf),
                      _sweep_low(chain, qa, s.c, nxt.c_deg, _SWEEP_C_DEG, R, kerf))
            if low >= safe - 1e-9:
                break
            q = _lift(chain, s, q, safe - low)
        else:
            raise MachineError("cut {}: no rise keeps the blade {:g} mm above the slab top through the turn of {} "
                               "and {}".format(i, rules.safe_height, s.a, s.c))
    way = [("rise", _checked(chain, q, where + " rise"))]
    if abs(da) > 1e-9:
        q = dict(q, **{s.a: nxt.a_deg})
        way.append(("set_a", _checked(chain, q, where + " set A")))
    if abs(dc) > 1e-9:
        q = dict(q, **{s.c: nxt.c_deg})
        way.append(("set_c", _checked(chain, q, where + " set C")))
    rot = {s.c: nxt.c_deg, s.a: nxt.a_deg}
    target = np.array([p1[0], p1[1], chain.tool_in_work(q)[2, 3]])
    q4 = _full(chain, chain.solve_linear(target, rot), rot)
    # the traverse: the blade height is affine in the prismatic values, so its minimum is at a corner of their box
    for mask in range(1 << len(s.lin)):
        corner = dict(q, **{n: (q4 if mask >> b & 1 else q)[n] for b, n in enumerate(s.lin)})
        if lowest_point(chain, corner, R, kerf) < top + rules.clearance - 1e-9:
            raise MachineError("cut {}: the traverse to its lead-in is not level; the blade would come within {:g} "
                               "mm of the slab top".format(i, rules.clearance))
    way.append(("traverse", _checked(chain, q4, where + " traverse")))
    return way


def sequence(chain: Chain, cuts: Sequence[ds.Cut], rules: CutRules, start=None) -> List[AxisCut]:
    """The cuts on the machine, in the order given: one head direction per cut, chosen by a shortest-path pass over
    the whole list (cost: the total head turn |dC|; tie: nearer the middle of the C travel), then the rapid way
    between the cuts. C and A are constant inside every cut and change only at the safe height. No candidate is
    ever clamped: a cut without a head angle inside the limits is refused (`c_windup_limit`, `tilt_limit`), and so
    is a cut or a way point outside the linear travel (`travel_limit`).
    `start`: {joint: deg} with the head angle before the first cut, which then counts in the cost; None leaves the
    first cut free. The cut order is the caller's: this function does not reorder."""
    s, rules = _saw(chain), _is(rules, CutRules, "rules")
    cuts = list(cuts)
    if not cuts:
        return []
    start_c = None
    if start is not None:
        if not isinstance(start, Mapping) or s.c not in start:
            raise MachineError("start is {{joint: deg}} and names the head joint {}".format(s.c))
        start_c = _number(start[s.c], "start " + s.c)
    lo, hi = chain.joints[s.c].limits
    mid = 0.5 * (lo + hi)
    options: List[List[AxisCut]] = []
    for i, cut in enumerate(cuts):
        g = _geo(cut)
        if abs(g.R - cuts[0].radius) > 1e-9 or abs(g.kerf - cuts[0].kerf) > 1e-9:
            raise MachineError("cut {} was made for another blade (radius {:g}, kerf {:g}) than cut 0 (radius {:g}, "
                               "kerf {:g}): one blade per sequence".format(i, g.R, g.kerf, cuts[0].radius,
                                                                           cuts[0].kerf))
        for k in ("lead_in", "lead_out"):                 # a rapid ends at the lead-in and starts at the lead-out
            nz = float(g.N[2])
            low = float(g.pts[k][2]) - g.R * math.sqrt(max(0.0, 1.0 - nz * nz)) - 0.5 * g.kerf * abs(nz) - g.top
            if low < -1e-9:
                raise _refused("collision", "cut {}: at its {} the blade's lowest point is {:.3f} mm under the slab "
                               "top; the rapid there would run the blade into the stone".format(i, k, -low),
                               cut=i, point=k, height=low, a="blade", b="slab", class_a="blade", class_b="stock")
            if low < rules.lead_clearance - 1e-6:
                raise _range("the height of the blade's lowest point above the slab top at the {} of cut {}".format(
                    k, i), low, "be at least the lead_clearance of {:g} mm".format(rules.lead_clearance),
                    lo=rules.lead_clearance, cut=i, point=k)
        feasible, refusal = [], None
        for c, a in candidates(chain, cut):
            try:
                feasible.append(solve_cut(chain, cut, c, a))
            except MachineRefused as e:
                if e.refusal.code != "travel_limit":
                    raise
                refusal = refusal or e
        if not feasible:
            refusal.refusal.detail["cut"] = i
            raise refusal
        options.append(feasible)
    # shortest path over the candidates: (total |dC|, total distance from the middle of the C travel)
    cost = [(abs(o.c_deg - start_c) if start_c is not None else 0.0, abs(o.c_deg - mid)) for o in options[0]]
    back: List[List[int]] = []
    for i in range(1, len(options)):
        new, arg = [], []
        for o in options[i]:
            best = min(range(len(cost)), key=lambda j: (round(cost[j][0] + abs(o.c_deg - options[i - 1][j].c_deg), 6),
                                                        cost[j][1]))
            new.append((cost[best][0] + abs(o.c_deg - options[i - 1][best].c_deg), cost[best][1] + abs(o.c_deg - mid)))
            arg.append(best)
        cost = new
        back.append(arg)
    k = min(range(len(cost)), key=lambda j: (round(cost[j][0], 6), cost[j][1]))
    pick = [k]
    for arg in reversed(back):
        pick.append(arg[pick[-1]])
    pick.reverse()
    out: List[AxisCut] = []
    for i, (opts, k) in enumerate(zip(options, pick)):
        ac = opts[k]
        ac.index, ac.rules = i, rules
        ac.approach = _transition(chain, s, out[-1] if out else None, ac, rules, i)
        out.append(ac)
    last = out[-1]
    rise = max(0.0, cuts[-1].top + rules.safe_height - lowest_point(chain, last.lead_out, last.cut.radius,
                                                                     last.cut.kerf))
    last.retract = [("rise", _checked(chain, _lift(chain, s, last.lead_out, rise), "the rise after the last cut"))]
    return out


# ---------------------------------------------------------------- posting
def _frame(work_frame) -> np.ndarray:
    if work_frame is None:
        return np.eye(4)
    try:
        W = np.array([[_number(v, "work_frame") for v in row] for row in work_frame], dtype=float)
    except TypeError:
        raise MachineError("work_frame is a 4x4 matrix (the work frame in the base frame, metres) or None")
    if W.shape != (4, 4) or np.abs(W[:3, :3] @ W[:3, :3].T - np.eye(3)).max() > 1e-9 or \
            np.abs(W[3] - [0.0, 0.0, 0.0, 1.0]).max() > 1e-12:
        raise MachineError("work_frame is a 4x4 rigid transform (the work frame in the base frame, metres) or None")
    return W


def records(chain: Chain, axis_cuts: Sequence[AxisCut], blade: Blade, rules: CutRules, work_frame) -> List[post.Rec]:
    """The record stream of sequenced cuts for lithocam.post (dialect gcode, a machine file with kinematics chain).

    Every motion record carries the blade-centre pose and the `rotary` hint [C, A] that the post verifies. The pose
    z axis is minus the spindle axis (the post reads the tool axis as minus the pose z). Rapid records lead to the
    lead-in; three cutting records follow per cut: the plunge to the start and the rise to the lead-out at
    `plunge_feed`, the cut at `feed`. The spindle and the water go through the machine's io.
    `work_frame`: the work frame in the base frame the poses are written in (4x4, metres), or None for the work
    frame itself; pass the same to the post. A cut whose blocks would change C or A is refused (`rotary_in_cut`)."""
    s = _saw(chain)
    blade, rules = _is(blade, Blade, "blade"), _is(rules, CutRules, "rules")
    W = _frame(work_frame)
    acs = list(axis_cuts)
    out = [post.Rec("start", {"name": "bridge_saw"}),
           post.Rec("comment", {"text": "bridge saw cuts: blade {} diameter {:g} kerf {:g} mm, {} cut passes. "
                                        "Simulation only".format(blade.tool_id, blade.diameter, blade.kerf, len(acs))}),
           post.Rec("tool_change", {"id": blade.tool_id, "mode": "manual"}),
           post.Rec("spindle", {"rpm": rules.rpm, "on": True}), post.Rec("water", {"on": True})]

    def move(q, cut=False, feed=None):
        T = chain.tool_in_work(q)
        P = np.eye(4)
        z, x = -T[:3, 2], T[:3, 0]
        P[:3, :3] = np.column_stack([x, np.cross(z, x), z])
        P[:3, 3] = T[:3, 3] / 1000.0
        d = {"q": q_si(chain, q).tolist(), "pose": (W @ P).tolist(), "cut": bool(cut), "rotary": [q[s.c], q[s.a]]}
        if feed is not None:
            d["v"] = feed / 60.0
        return post.Rec("movel", d)

    for i, ac in enumerate(acs):
        _is(ac, AxisCut, "axis cut {}".format(i))
        if ac.index != i or ac.rules is None:
            raise MachineError("axis cut {} was not sequenced in this order: post the list that "
                               "lithocam.bridgesaw.sequence returns".format(i))
        if ac.rules != rules:
            raise MachineError("axis cut {} was sequenced with other rules than the ones given".format(i))
        if abs(ac.cut.radius - blade.radius) > 1e-9 or abs(ac.cut.kerf - blade.kerf) > 1e-9:
            raise MachineError("axis cut {} was made for another blade than {} (radius {:g}, kerf {:g})".format(
                i, blade.tool_id, ac.cut.radius, ac.cut.kerf))
        for k in ("lead_in", "start", "end", "lead_out"):
            q = getattr(ac, k)
            if abs(q[s.c] - ac.c_deg) > 1e-9 or abs(q[s.a] - ac.a_deg) > 1e-9:
                raise _refused("rotary_in_cut", "cut {}: its {} is at {} {:g} and {} {:g} deg, the cut at {:g} and "
                               "{:g}. C and A are constant inside a cutting block".format(
                                   i, k, s.c, q[s.c], s.a, q[s.a], ac.c_deg, ac.a_deg),
                               cut=i, point=k, c_deg=ac.c_deg, a_deg=ac.a_deg, c_at=q[s.c], a_at=q[s.a])
        c = ac.cut
        out.append(post.Rec("comment", {"text": "cut {}: {} edge {} pass {} depth {:.3f} bevel {:g} C {:.4f} A {:.4f}"
                                        .format(i, c.kind, c.edge, c.pass_index, c.depth, c.bevel, ac.c_deg,
                                                ac.a_deg)}))
        out += [move(q) for _, q in ac.approach]
        out += [move(ac.lead_in), move(ac.start, True, rules.plunge_feed), move(ac.end, True, rules.feed),
                move(ac.lead_out, True, rules.plunge_feed)]
        out += [move(q) for _, q in ac.retract]
    return out + [post.Rec("spindle", {"rpm": 0.0, "on": False}), post.Rec("water", {"on": False}), post.Rec("end")]


# ---------------------------------------------------------------- read-back 2
@dataclass
class SawReadBack:
    """The verdict of `readback`: `ok`, the report `lines`, and per planned cut the values recomputed from the
    program (`cuts`)."""
    ok: bool
    lines: List[str]
    cuts: List[dict] = field(default_factory=list)
    blocks: int = 0                             # motion blocks read


def _machine(machine) -> post.MillMachine:
    if machine is None:
        raise _refused("value_unset", "the machine file is not given. None is assumed", where="machine",
                       value="machine")
    if isinstance(machine, post.MillMachine):
        machine.validate()
        mc = machine
    elif isinstance(machine, dict):
        mc = post.MillMachine.from_dict(machine)
    else:
        mc = post.MillMachine.load(machine)
    if mc.kinematics != "chain" or not isinstance(mc.chain, dict):
        raise MachineError("the saw read-back needs a machine file with kinematics chain, not {!r}".format(
            mc.kinematics))
    return mc


def readback(texts, machine, axis_cuts: Sequence[AxisCut], work_frame=None) -> SawReadBack:
    """Read-back 2 of a posted saw program against the plan. From lithocam.post.gcode_points (forward kinematics of
    the posted words) it recomputes, for each planned cut, the line of the blade mid-plane at the slab top, the
    bevel, the depth, C and A, and compares them with the plan. It checks every motion block against the limits of
    the chain, that C and A are constant in every cutting block, that a block that turns C or A is a rapid with the
    blade's lowest point `clearance` or more above the slab top, that no rapid ends lower than `lead_clearance`
    above the slab top, and that each planned cut appears once and in order. `work_frame` is checked and otherwise
    not used: the program holds axis words, which do not depend on it. Read-back 1 is lithocam.post.compare_gcode."""
    mc = _machine(machine)
    chain = Chain.from_dict(mc.chain)
    s = _saw(chain)
    _frame(work_frame)
    acs = list(axis_cuts)
    fails: List[str] = []
    lines: List[str] = []
    for i, ac in enumerate(acs):
        _is(ac, AxisCut, "axis cut {}".format(i))
        if ac.rules is None:
            raise MachineError("axis cut {} was not sequenced: read back the list that lithocam.bridgesaw.sequence "
                               "returns".format(i))
    try:
        got = post.gcode_points(texts, mc)
    except (ValueError, KeyError) as e:
        return SawReadBack(False, ["FAIL the program cannot be read: {}".format(e), "read-back 2: FAIL"])
    tol_mm = 2.0 * 10.0 ** (-mc.decimals)
    tol_rot = 0.5 * 10.0 ** (-mc.rotary_decimals) + 1e-9

    def at(g):
        return "file {} line {}".format(g.file + 1, g.block + 1)

    # every motion block: its joint values by the chain, inside the limits
    Q: List[Optional[Dict[str, float]]] = []
    for g in got:
        if g.kind == "arc":
            fails.append("{}: an arc block; a saw program holds rapids and lines only".format(at(g)))
        rot = {s.c: float(g.angles[0]), s.a: float(g.angles[1])}
        try:
            q = _full(chain, chain.solve_linear(g.tip, rot), rot)
        except MachineRefused as e:
            fails.append("{}: {}".format(at(g), e.refusal.reason))
            Q.append(None)
            continue
        r = chain.check_limits(q, where=at(g))
        if r is not None:
            fails.append("limits: " + r.reason)
        Q.append(q)

    # the cutting groups: each run of line blocks, with the rapid before it
    groups: List[Tuple[int, List[int]]] = []
    i = 0
    while i < len(got):
        if got[i].kind == "line":
            j = i
            while j < len(got) and got[j].kind == "line":
                j += 1
            groups.append((i - 1, list(range(i, j))))
            i = j
        else:
            i += 1
    if len(groups) != len(acs):
        fails.append("the program holds {} runs of cutting blocks, the plan {} cuts: each planned cut must appear "
                     "once".format(len(groups), len(acs)))
    report: List[dict] = []
    for k, (ac, (pre, run)) in enumerate(zip(acs, groups)):
        g = _geo(ac.cut)
        bad: List[str] = []
        if pre < 0 or len(run) != 3:
            fails.append("cut {}: {} cutting blocks after {}, planned are a rapid to the lead-in and 3 (plunge, cut, "
                         "rise)".format(k, len(run), "a rapid" if pre >= 0 else "no rapid"))
            continue
        P = [got[pre]] + [got[r] for r in run]
        if len({p.angles for p in P}) != 1:
            bad.append("rotary_in_cut: C or A changes inside its cutting blocks ({})".format(
                sorted({p.angles for p in P})))
        c_w, a_w = P[1].angles
        for name, w, plan in (("C", [p.angles[0] for p in P], ac.c_deg), ("A", [p.angles[1] for p in P], ac.a_deg)):
            dev = max(abs(v - plan) for v in w)
            if dev > tol_rot:
                bad.append("{} is {:.4f}, planned {:.4f} deg".format(name, w[1], plan))
        n = P[1].axis / np.linalg.norm(P[1].axis)
        plane = math.degrees(math.atan2(float(np.linalg.norm(np.cross(n, g.N))), abs(float(n @ g.N))))
        if plane > 4.0 * tol_rot:
            bad.append("the blade plane is {:.4f} deg off the planned plane".format(plane))
        bevel = math.degrees(math.asin(min(1.0, abs(float(n[2])))))
        bevel_plan = math.degrees(math.asin(min(1.0, abs(float(g.N[2])))))
        if abs(bevel - bevel_plan) > 4.0 * tol_rot:
            bad.append("the bevel is {:.4f}, planned {:.4f} deg".format(bevel, bevel_plan))
        want = [g.pts[key] for key in ("lead_in", "start", "end", "lead_out")]
        err = max(float(np.linalg.norm(p.tip - w)) for p, w in zip(P, want))
        if err > tol_mm:
            bad.append("a blade centre is {:.4f} mm off the plan (tolerance {:g})".format(err, tol_mm))
        row = {"cut": k, "c_deg": c_w, "a_deg": a_w, "bevel_deg": bevel, "centre_error_mm": err,
               "blocks": [p.block + 1 for p in P]}
        upz, upz_plan = math.sqrt(max(0.0, 1.0 - n[2] ** 2)), math.sqrt(max(0.0, 1.0 - g.N[2] ** 2))
        if upz > 1e-6 and upz_plan > 1e-6:
            up, up_plan = (_EZ - n[2] * n) / upz, (_EZ - g.N[2] * g.N) / upz_plan
            tol_line = (tol_mm + 2.0 * g.R * math.radians(tol_rot)) * (1.0 + 1.0 / upz_plan)
            line = [p.tip + (g.top - p.tip[2]) / upz * up for p in P[1:3]]
            line_plan = [w + (g.top - w[2]) / upz_plan * up_plan for w in want[1:3]]
            depth = [float(g.R - (p.tip[2] - g.top) / upz) for p in P[1:3]]
            depth_plan = float(g.R - (want[1][2] - g.top) / upz_plan)
            e_line = max(float(np.linalg.norm(a - b)) for a, b in zip(line, line_plan))
            e_depth = max(abs(d - depth_plan) for d in depth)
            if e_line > tol_line:
                bad.append("the cut line at the slab top is {:.4f} mm off the plan (tolerance {:.4f})".format(
                    e_line, tol_line))
            if e_depth > tol_line:
                bad.append("the depth at the kerf mid-plane is {:.4f}, planned {:.4f} mm".format(
                    max(depth, key=lambda v: abs(v - depth_plan)), depth_plan))
            row.update(line_top=[v.tolist() for v in line], depth_mm=depth[0], line_error_mm=e_line,
                       depth_error_mm=e_depth)
            text = "line at the top ({:.3f}, {:.3f}) to ({:.3f}, {:.3f}), bevel {:.4f} deg, mid-plane depth {:.3f} mm" \
                .format(line[0][0], line[0][1], line[1][0], line[1][1], bevel, depth[0])
        else:
            text = "horizontal blade (no line at the slab top, no depth): centres within {:.4f} mm".format(err)
        row["ok"] = not bad
        report.append(row)
        lines.append("cut {}: {} {}, C {:.4f} A {:.4f}".format(k, "PASS" if not bad else "FAIL", text, c_w, a_w))
        fails += ["cut {}: {}".format(k, b) for b in bad]

    # turns: a block that changes C or A is a rapid, with the blade clear of the slab from its start to its end
    turns = 0
    if acs and got:
        R, kerf = acs[0].cut.radius, acs[0].cut.kerf
        floor = max(ac.cut.top for ac in acs) + min(ac.rules.clearance for ac in acs) - tol_mm - \
            R * math.radians(tol_rot)
        if Q[0] is not None and lowest_point(chain, Q[0], R, kerf) < floor:
            fails.append("{}: the first position has the blade's lowest point at z {:.3f}, below the clearance "
                         "height {:.3f}".format(at(got[0]), lowest_point(chain, Q[0], R, kerf), floor))
        # no rapid ends lower than the lead height: the lead-in is the lowest point a rapid goes to
        lead = max(ac.cut.top for ac in acs) + min(ac.rules.lead_clearance for ac in acs) - tol_mm - \
            R * math.radians(tol_rot)
        for g, q in zip(got, Q):
            if g.kind == "rapid" and q is not None and lowest_point(chain, q, R, kerf) < lead:
                fails.append("{}: a rapid ends with the blade's lowest point at z {:.3f}, below the lead height "
                             "{:.3f}".format(at(g), lowest_point(chain, q, R, kerf), lead))
        for i in range(1, len(got)):
            if got[i].angles == got[i - 1].angles:
                continue
            turns += 1
            if got[i].kind != "rapid":
                fails.append("{}: rotary_in_cut: a cutting block turns C or A".format(at(got[i])))
            if Q[i] is None or Q[i - 1] is None:
                continue
            m = max(1, int(math.ceil(max(abs(Q[i][n] - Q[i - 1][n]) for n in (s.c, s.a)))))
            low = min(lowest_point(chain, {n: Q[i - 1][n] + (Q[i][n] - Q[i - 1][n]) * j / m for n in Q[i]}, R, kerf)
                      for j in range(m + 1))
            if low < floor:
                fails.append("{}: the turn has the blade's lowest point at z {:.3f}, below the clearance height "
                             "{:.3f}".format(at(got[i]), low, floor))
    ok = not fails
    lines += ["FAIL " + f for f in fails]
    lines.append("read-back 2: {}: {} of {} planned cuts found once and in order, {} motion blocks checked against "
                 "the limits, {} turns".format("PASS" if ok else "FAIL", sum(1 for r in report if r["ok"]), len(acs),
                                               len(got), turns))
    return SawReadBack(ok, lines, report, len(got))
