# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Checkers: what the link planner asks of the cell, the stone and any other check, as three small protocols.

  PointChecker.check(q, e=None) -> Verdict            one configuration (joints, table angle in radians)
  SegmentChecker.check(qa, qb, ea=None, eb=None)      the joint move qa -> qb (continuous or sampled)
  DistanceQuery.distance(q, e=None) -> float          the least gap (mm) the check reads at q

A Verdict carries the answer and, when the answer is no, its type and the body pair: kind, pair (a, b), depth (mm
inside the pair's clearance), distance (the gap, mm; under 0 = penetration) and clearance (mm the pair needs).

The adapters wrap what exists and change none of it:
  BackendChecker    a studio planner backend as linkplan calls it (the Tesseract cell, a stone guard chain);
  CellChecker       a lithocam.robot.Cell (the Tesseract cell) directly, every pair at its own clearance;
  StoneGuardChecker the stone guard layer alone (studio.stock_guard.StockGuard: tool bodies, cutting part and robot
                    links against the stone), as linkplan's contact_detail and statue_ops read it;
  RefereeChecker    the O72 referee (python/tools/o72_referee.py: the stone as Tesseract boxes), optional;
  SampledSegment    a SegmentChecker from a PointChecker, samples at most `step` (radians) apart;
  Composite         checkers in order; the first failure is returned, typed.
CheckerBackend turns a PointChecker (and a SegmentChecker) into the backend protocol linkplan's tiers call, so
linkplan.solve(request, checker) runs the same tiers on any checker. No clearance lives here: every number a
check uses comes from the wrapped object or the caller.
"""
from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, Union

try:                                     # Protocol and runtime_checkable: Python 3.8+
    from typing import Protocol, runtime_checkable
except ImportError:  # pragma: no cover
    from typing_extensions import Protocol, runtime_checkable  # type: ignore

import numpy as np

# verdict kinds
KIND_COLLISION = "collision"        # a body pair of the cell (or a backend chain) inside its clearance
KIND_STONE = "stone"                # a tool body, the cutting part or a robot link inside its clearance to the stone
KIND_REFEREE = "referee"            # the O72 referee: a tool body inside its clearance to the stone boxes
KIND_SAFE_DISTANCE = "safe distance"    # a checker passed but its gap is under the request's safe distance


@dataclass(frozen=True)
class Verdict:
    ok: bool
    kind: str = ""                           # "" when ok
    pair: Optional[Tuple[str, str]] = None   # the body pair (a, b) that failed
    depth: Optional[float] = None            # mm inside the pair's clearance (> 0 on a failure)
    distance: Optional[float] = None         # the gap, mm (under 0 = penetration); None = not read
    clearance: Optional[float] = None        # mm the pair needs
    source: str = ""                         # the checker (or the backend layer) that answered

    def __bool__(self) -> bool:
        return bool(self.ok)

    def contact(self) -> Optional[Dict[str, object]]:
        """The verdict as a linkplan.contact_detail row ({"a", "b", "depth_mm", "gap_mm", "clearance_mm",
        "source"}); None when ok."""
        if self.ok:
            return None
        a, b = self.pair if self.pair else ("?", "?")
        nan = float("nan")
        return {"a": str(a), "b": str(b), "depth_mm": nan if self.depth is None else float(self.depth),
                "gap_mm": nan if self.distance is None else float(self.distance),
                "clearance_mm": nan if self.clearance is None else float(self.clearance),
                "source": self.source or self.kind}


OK = Verdict(True)


def verdict_of_contact(c: Optional[Dict[str, object]], kind: str, source: str = "") -> Verdict:
    """A failed Verdict from a contact_detail row (None: the pair was not named)."""
    if not c:
        return Verdict(False, kind, None, None, None, None, source)

    def num(k):
        v = c.get(k)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None
    return Verdict(False, kind, (str(c.get("a", "?")), str(c.get("b", "?"))), num("depth_mm"), num("gap_mm"),
                   num("clearance_mm"), str(c.get("source", source)))


@runtime_checkable
class PointChecker(Protocol):
    def check(self, q, e: Optional[float] = None) -> Verdict: ...


@runtime_checkable
class SegmentChecker(Protocol):
    def check(self, qa, qb, ea: Optional[float] = None, eb: Optional[float] = None) -> Verdict: ...


@runtime_checkable
class DistanceQuery(Protocol):
    def distance(self, q, e: Optional[float] = None) -> float: ...


# ------------------------------------------------------------------------------------------------ adapters
class BackendChecker:
    """A studio planner backend as linkplan's _Checker calls it: in_collision(q, e) with a table joint
    (backend.table_axis), else in_collision(q) with the part placed at table angle e (backend.place_part, when
    `work` is given). The pair of a failure is linkplan.contact_detail (the first layer of the chain that names
    one: stone guard, cutter guard, the Tesseract cell). check(q, e) is a PointChecker; check(qa, qb, ea, eb) a
    SegmentChecker (backend.in_collision_swept)."""

    def __init__(self, backend, work=None, kind: str = KIND_COLLISION):
        self.backend, self.kind = backend, kind
        self.work = None if work is None else np.asarray(work, float)
        self._placed = None

    def axes(self):
        """Positioner fix 11: (the external axes of the scene the backend checks, None) or (None, reason), asked at every
        check from the cell that runs it (studio.planner.ext_axes), never cached at construction. 1: e is the table
        joint's angle; 0: the part is placed at e; 2: a positioner holding its (E1, E2) pair (e, a table angle, is not
        its pose; the part is never placed)."""
        from ..studio.planner import ext_axes
        return ext_axes(self.backend)

    @property
    def table_axis(self) -> bool:
        return self.axes()[0] == 1

    def _refused(self, why: str) -> Verdict:
        from ..studio.planner import _axes_refused
        _axes_refused(self.backend, why)
        return Verdict(False, self.kind, None, None, None, None, "{} (refused: {})".format(type(self.backend).__name__, why))

    @staticmethod
    def _moving_why(ne, e) -> Optional[str]:
        """Positioner fix 12: on two or more axes the check holds the (E1, E2) pair; an axis value given anyway is
        refused, never ignored."""
        if e is not None and ne is not None and ne >= 2:
            return "an axis value {!r} for a {}-axis positioner: its checks hold the (E1, E2) pair, refused".format(e, ne)
        return None

    def _place(self, e):
        if e is None or self.axes()[0] != 0 or self.work is None or not hasattr(self.backend, "place_part"):
            return
        if self._placed is None or abs(self._placed - float(e)) > 1e-12:
            self.backend.place_part(self.work, float(e))
            self._placed = float(e)

    def _named(self, q, e) -> Verdict:
        from ..linkplan import contact_detail
        return verdict_of_contact(contact_detail(self.backend, np.asarray(q, float), e), self.kind,
                                  type(self.backend).__name__)

    def check(self, qa, qb=None, ea: Optional[float] = None, eb: Optional[float] = None) -> Verdict:
        if qb is None:
            return self.check_point(qa, ea)
        return self.check_segment(qa, qb, ea, eb)

    def check_point(self, q, e: Optional[float] = None) -> Verdict:
        q = np.asarray(q, float)
        ne, why = self.axes()
        if why is None:
            why = self._moving_why(ne, e)
        if why:
            return self._refused(why)
        self._place(e)
        hit = self.backend.in_collision(q, e) if (ne == 1 and e is not None) else self.backend.in_collision(q)
        return self._named(q, e if ne == 1 else None) if bool(hit) else OK      # 2 axes: the held pair

    def check_segment(self, qa, qb, ea: Optional[float] = None, eb: Optional[float] = None) -> Verdict:
        qa, qb = np.asarray(qa, float), np.asarray(qb, float)
        ne, why = self.axes()
        if why is None:
            why = self._moving_why(ne, ea) or self._moving_why(ne, eb)
        if why:
            return self._refused(why)
        if ne == 1:
            hit = self.backend.in_collision_swept(qa, qb, ea, eb)
        else:
            self._place(eb)
            hit = self.backend.in_collision_swept(qa, qb)
        if not bool(hit):
            return OK
        v = self._named(qb, eb if ne == 1 else None)
        if v.pair is None:
            v = self._named(qa, ea if ne == 1 else None)
        return v if v.pair is not None else Verdict(False, self.kind, None, None, None, None,
                                                     type(self.backend).__name__)


class CellChecker:
    """A lithocam.robot.Cell (the Tesseract cell) directly: in_collision(q, 0, ext) with every pair at its own
    clearance (the cell's pair margins); the pair and depth are the deepest contact (linkplan._cell_detail). With
    external joints (a table) e is their value. distance(q, e): the gap of that pair, +inf when no pair is inside
    the cell's margins."""

    def __init__(self, cell):
        self.cell = cell

    def axes(self):
        """Positioner fix 12: (the cell's external joints, None): e is one value per joint (CheckerBackend reads it)."""
        return len(list(getattr(self.cell, "ext_joints", None) or [])), None

    def _ext(self, e):
        """Positioner fix 11 (linkplan.cell_ext): (values, None) with one value per external joint in the cell's order
        (an (E1, E2) pair on a two-axis positioner, one angle on a table), or (None, reason) for another width or a
        value that is not a real number. One angle is never copied to every joint."""
        from ..linkplan import cell_ext
        return cell_ext(self.cell, e)

    def _refused(self, why: str) -> Verdict:
        if hasattr(self.cell, "_refuse"):
            self.cell._refuse(why)
        return Verdict(False, KIND_COLLISION, None, None, None, None, "cell (refused: {})".format(why))

    def check(self, qa, qb=None, ea: Optional[float] = None, eb: Optional[float] = None) -> Verdict:
        from ..linkplan import _cell_detail
        if qb is None:
            q = np.asarray(qa, float)
            ext, why = self._ext(ea)
            if why:
                return self._refused(why)
            if not bool(self.cell.in_collision(q, 0.0, ext)):
                return OK
            return verdict_of_contact(_cell_detail(self.cell, q, ea), KIND_COLLISION, "cell")
        qa, qb = np.asarray(qa, float), np.asarray(qb, float)
        (ext_a, why), (ext_b, why_b) = self._ext(ea), self._ext(eb)
        if why or why_b:
            return self._refused(why or why_b)
        if not bool(self.cell.in_collision_swept(qa, qb, 0.0, ext_a, ext_b)):
            return OK
        c = _cell_detail(self.cell, qb, eb) or _cell_detail(self.cell, qa, ea)
        return verdict_of_contact(c, KIND_COLLISION, "cell")

    def distance(self, q, e: Optional[float] = None) -> float:
        """The gap (mm) of the deepest pair; -inf (never clear) when the axis values are refused."""
        from ..linkplan import _cell_detail
        if self._ext(e)[1]:
            return -math.inf
        c = _cell_detail(self.cell, np.asarray(q, float), e)
        return math.inf if c is None else float(c["gap_mm"])


class StoneGuardChecker:
    """The stone guard layer alone (studio.stock_guard.StockGuard, or a duck-typed guard): its hits(Q, E) at q (the
    rigid tool bodies, the cutting part and, with arm capsules, the robot links against the stone), the inner
    backend not asked. The pair is the guard layer's deepest (linkplan._detail_of). A segment: the guard's own
    motion checks (joint_moves_hit, and _arm_swept when the guard has arm capsules), as StockGuard.extra_swept runs
    them, without the inner backend. The guard is wrapped, never changed."""

    def __init__(self, guard):
        self.guard = guard

    def axes(self):
        """Positioner fix 12: the guard's inner scene (studio.planner.ext_axes)."""
        from ..studio.planner import ext_axes
        return ext_axes(self.guard)

    def _angle(self, e):
        """Positioner fix 12: (the guard's own angle of e, None) or (None, reason): an (E1, E2) pair through the guard's
        _guard_angle (E2 at its tilt), never float() of a pair."""
        if e is None:              # positioner fix 13: the guard's held angle (its tilt checked on two axes)
            if hasattr(self.guard, "_held_angle"):
                return self.guard._held_angle()
            return self.guard._angle_now(), None
        if hasattr(self.guard, "_guard_angle"):
            return self.guard._guard_angle(e)
        from ..positioner import real_check
        a, why = real_check(e, "the table angle", ())
        return (None, why) if why else (float(a), None)

    def _refused(self, why: str) -> Verdict:
        return Verdict(False, KIND_STONE, None, None, None, None, "{} (refused: {})".format(type(self.guard).__name__, why))

    def _named(self, q, e) -> Verdict:
        from ..linkplan import _detail_of
        c = _detail_of(self.guard, np.asarray(q, float), e)
        return verdict_of_contact(c, KIND_STONE, type(self.guard).__name__)

    def check(self, qa, qb=None, ea: Optional[float] = None, eb: Optional[float] = None) -> Verdict:
        if qb is None:
            q = np.asarray(qa, float)
            a, why = self._angle(ea)
            if why:
                return self._refused(why)
            if not bool(self.guard.hits([q], [a])[0]):
                return OK
            return self._named(q, ea)
        (a, why), (b, why_b) = self._angle(ea), self._angle(eb if eb is not None else ea)
        if why or why_b:
            return self._refused(why or why_b)
        hit = bool(self.guard.joint_moves_hit([qa], [qb], [a], [b])[0])
        if not hit and getattr(self.guard, "arm", None) is not None and hasattr(self.guard, "_arm_swept"):
            hit = bool(self.guard._arm_swept(qa, qb, a, b))
        if not hit:
            return OK
        v = self._named(qb, eb)
        return v if v.pair is not None else self._named(qa, ea)

    def distance(self, q, e: Optional[float] = None) -> float:
        """The least gap (mm) of the tool bodies and, with arm capsules, the robot links to the stone."""
        g = self.guard
        Q = np.asarray(q, float)[None]
        a, why = self._angle(e)
        if why:
            return -math.inf                            # a refused value is never clear
        E = np.array([a], float)
        tips, axes = g._part_poses_many(g.robot.tcp_many(Q), E)
        out = [float(g.gaps_at(tips, axes)[1][0])]
        if getattr(g, "arm", None) is not None:
            out.append(float(g.arm_gaps(Q, E)[1][0]))
        return min(out)


def load_referee():
    """The O72 referee module (python/tools/o72_referee.py; a tool script, not part of the package). None when
    the file is not there (an installed wheel)."""
    p = Path(__file__).resolve().parents[3] / "tools" / "o72_referee.py"
    if not p.is_file():
        return None
    spec = importlib.util.spec_from_file_location("lithocam_tools_o72_referee", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RefereeChecker:
    """The O72 referee as an optional checker: the stone as Tesseract boxes (o72_referee.octree_boxes), the tool
    bodies as Tesseract shapes, the least signed distance of each body by o72_referee.min_distance. `bodies_of(q,
    e)` -> [(name, tesseract geometry in metres, world pose 4x4 in metres)] (the caller poses its tool stack, as
    o72_referee.stack_cylinders does); `clearance_mm` a number or {body name: mm} (no default: the caller's
    clearances). A body fails when its distance is under its clearance. `min_distance`/`manager` may be given
    (a test, another referee); else they come from the referee script."""

    def __init__(self, bodies_of: Callable, boxes, stone_pose_mm, clearance_mm: Union[float, Dict[str, float]],
                 band_mm: Optional[float] = None, manager=None, min_distance: Optional[Callable] = None):
        self.bodies_of, self.boxes = bodies_of, boxes
        self.stone_pose_mm = np.asarray(stone_pose_mm, float)
        self.clearance_mm = clearance_mm
        self.band_mm = band_mm
        self._min_distance, self.manager = min_distance, manager
        if self._min_distance is None or self.manager is None:
            mod = load_referee()
            if mod is None:
                raise RuntimeError("the O72 referee (python/tools/o72_referee.py) is not available")
            if self._min_distance is None:
                self._min_distance = mod.min_distance
            if self.manager is None:
                self.manager = mod.empty_manager()[0]

    def _need(self, name: str) -> float:
        c = self.clearance_mm
        if isinstance(c, dict):
            if name not in c:
                raise KeyError("no referee clearance for body {!r}".format(name))
            return float(c[name])
        return float(c)

    def gaps(self, q, e: Optional[float] = None) -> Dict[str, float]:
        kw = {} if self.band_mm is None else {"band_mm": float(self.band_mm)}
        return self._min_distance(self.manager, self.bodies_of(np.asarray(q, float), e), self.boxes,
                                  self.stone_pose_mm, **kw)

    def check(self, q, e: Optional[float] = None) -> Verdict:
        worst = None
        for nm, d in self.gaps(q, e).items():
            need = self._need(nm)
            if d < need and (worst is None or need - d > worst[1]):
                worst = (nm, need - d, d, need)
        if worst is None:
            return OK
        nm, depth, d, need = worst
        return Verdict(False, KIND_REFEREE, (nm, "stone"), depth, d, need, "o72_referee")

    def distance(self, q, e: Optional[float] = None) -> float:
        g = self.gaps(q, e)
        return min(g.values()) if g else math.inf


class SampledSegment:
    """A SegmentChecker from a PointChecker: the joint move qa -> qb (and the table ea -> eb) checked at samples no
    more than `step` (radians) apart, qb first, then from qa on. The first failure is returned."""

    def __init__(self, point, step: float):
        if not step > 0:
            raise ValueError("the sample step must be positive")
        self.point, self.step = point, float(step)

    def check(self, qa, qb, ea: Optional[float] = None, eb: Optional[float] = None) -> Verdict:
        """Positioner fix 12: ea / eb an angle or one value per axis (an (E1, E2) pair), interpolated per axis, checked
        with positioner.real_check (never float() of a pair, never cast)."""
        from ..positioner import real_check
        qa, qb = np.asarray(qa, float), np.asarray(qb, float)
        d = float(np.max(np.abs(qb - qa))) if qa.size else 0.0
        A = B = None
        for nm, v in (("ea", ea), ("eb", eb)):
            if v is not None:
                a, why = real_check(v, nm)
                if why:
                    return Verdict(False, KIND_COLLISION, None, None, None, None, "segment (refused: {})".format(why))
                A, B = (a, B) if nm == "ea" else (A, a)
        if (A is None) != (B is None):                  # positioner fix 13: one end None (the held value, unknown
            return Verdict(False, KIND_COLLISION, None, None, None, None,       # here) is never dropped or guessed
                           "segment (refused: {} has an axis value and {} none)".format(
                               *(("ea", "eb") if B is None else ("eb", "ea"))))
        if A is not None and B is not None:
            if A.shape != B.shape:
                return Verdict(False, KIND_COLLISION, None, None, None, None,
                               "segment (refused: ea {} and eb {} differ in shape)".format(A.shape, B.shape))
            d = max(d, float(np.max(np.abs(B - A))) if A.size else 0.0)
        n = max(1, int(math.ceil(d / self.step - 1e-9)))
        ts = [1.0] + [k / n for k in range(1, n)]
        for t in ts:
            e = None if A is None else A + (B - A) * t
            e = None if e is None else (float(e) if e.ndim == 0 else tuple(float(x) for x in e))
            v = point_check(self.point, qa + (qb - qa) * t, e)
            if not v.ok:
                return v
        return OK


def point_check(checker, q, e) -> Verdict:
    """Positioner fix 12: a point check of any checker with e passed by keyword, never positionally (CellChecker,
    BackendChecker and StoneGuardChecker take check(qa, qb=None, ea, eb): a positional e would be read as qb)."""
    f = getattr(checker, "check_point", None)
    if f is not None:
        return f(q, e)
    import inspect
    try:
        params = inspect.signature(checker.check).parameters
    except (TypeError, ValueError):
        params = {}
    if "ea" in params:
        return checker.check(q, ea=e)
    if "e" in params:
        return checker.check(q, e=e)
    return checker.check(q, e)


class Composite:
    """Checkers run in order: the first failure is returned (typed by the checker that found it); OK when all pass.
    check(...) passes its arguments through, so a Composite of point checkers is a PointChecker and one of segment
    checkers a SegmentChecker. distance(q, e): the least distance of the members that answer one."""

    def __init__(self, *checkers):
        if len(checkers) == 1 and isinstance(checkers[0], (list, tuple)):
            checkers = tuple(checkers[0])
        self.checkers = tuple(checkers)

    def check(self, *args, **kw) -> Verdict:
        for c in self.checkers:
            v = c.check(*args, **kw)
            if not v.ok:
                return v
        return OK

    def check_point(self, q, e=None) -> Verdict:
        """The point check of every member with e by keyword (point_check), whatever its signature."""
        for c in self.checkers:
            v = point_check(c, q, e)
            if not v.ok:
                return v
        return OK

    def axes(self):
        """Positioner fix 12: the axis count the members state (axes()); (None, reason) when they disagree. Members
        that state none take e as given (a table angle by the PointChecker protocol) and are not counted."""
        got = {}
        for c in self.checkers:
            f = getattr(c, "axes", None)
            if f is not None:
                n, why = f()
                if why:
                    return None, why
                got.setdefault(n, type(c).__name__)
        if len(got) > 1:
            return None, "the checkers state different axis counts {}: refused".format(
                {v: k for k, v in got.items()})
        return (next(iter(got)) if got else None), None

    def distance(self, q, e: Optional[float] = None) -> float:
        ds = [float(c.distance(q, e)) for c in self.checkers if hasattr(c, "distance")]
        return min(ds) if ds else math.inf


# ------------------------------------------------------------------------------------------------ planner side
class CheckerBackend:
    """The backend protocol linkplan's tiers call (checks_collision, table_axis, in_collision(q, e),
    in_collision_swept(qa, qb, ea, eb)) from a PointChecker and a SegmentChecker (None = SampledSegment of the
    point checker at `step`). `safe_mm`: a configuration whose checker passes but reads a distance under it fails
    (KIND_SAFE_DISTANCE); None = the checkers' own clearances decide. Every failure is kept (`last`, `failures`)
    and linkplan.contact_detail reads its pair through verdict_contact."""

    checks_collision = True

    def scene_axes(self):
        """Positioner fix 12 (studio.planner.ext_axes reads it): the axis count the wrapped point checker states
        (axes(): a CellChecker's cell, a BackendChecker's backend, a Composite's members), never a fixed table_axis
        flag; a checker that states none takes e as a table angle (1, the PointChecker protocol)."""
        f = getattr(self.point, "axes", None)
        if f is None:
            return 1, None
        n, why = f()
        return (None, why) if why else ((1 if n is None else int(n)), None)

    @property
    def table_axis(self) -> bool:
        """True when the wrapped checker's scene has one table axis (scene_axes), never a fixed flag."""
        return self.scene_axes()[0] == 1

    def __init__(self, point, segment=None, step: float = math.radians(2.0), safe_mm: Optional[float] = None):
        self.point = point
        # the sampled default goes through verdict(): the safe distance and the cache hold on every sample
        self.segment = segment if segment is not None else SampledSegment(_Verdicts(self), step)
        self.safe_mm = None if safe_mm is None else float(safe_mm)
        self.last: Optional[Verdict] = None
        self.failures = 0
        self._cache: Dict[Tuple, Verdict] = {}

    def _safe(self, v: Verdict, q, e) -> Verdict:
        if not v.ok or self.safe_mm is None:
            return v
        d = v.distance
        if d is None and hasattr(self.point, "distance"):
            d = float(self.point.distance(q, e))
        if d is not None and d < self.safe_mm:
            return Verdict(False, KIND_SAFE_DISTANCE, v.pair, self.safe_mm - d, d, self.safe_mm, v.source)
        return v

    def verdict(self, q, e: Optional[float] = None) -> Verdict:
        """Positioner fix 12: e an angle or one value per axis, passed to the checker by keyword (point_check). Only a
        value of real numbers is cached (positioner.real_check): True and 1.0 never share an entry."""
        from ..positioner import real_check
        q = np.asarray(q, float)
        ek = None
        if e is not None:
            a, why = real_check(e, "the axis value", finite=False)
            ek = "?" if why else (a.shape, tuple(np.round(a.reshape(-1), 12)))
        if ek == "?":           # positioner fix 14 (R11): never checked, never cached; refused on every checker
            return Verdict(False, KIND_COLLISION, None, None, None, None, "checker (refused: {})".format(why))
        key = (tuple(np.round(q, 12)), ek)
        v = self._cache.get(key)
        if v is None:
            v = self._safe(point_check(self.point, q, e), q, e)
            if len(self._cache) < 100000:
                self._cache[key] = v
        return v

    def _note(self, v: Verdict) -> bool:
        if not v.ok:
            self.last = v
            self.failures += 1
        return not v.ok

    def in_collision(self, q, e1=None) -> bool:
        return self._note(self.verdict(q, e1))

    def in_collision_swept(self, qa, qb, ea=None, eb=None) -> bool:
        return self._note(self.segment.check(np.asarray(qa, float), np.asarray(qb, float), ea, eb))

    def verdict_contact(self, q, e=None) -> Optional[Dict[str, object]]:
        """The contact_detail row of the point verdict at q (None when it passes)."""
        return self.verdict(q, e).contact()


class _Verdicts:
    """CheckerBackend.verdict as a PointChecker (the sampled segment of a CheckerBackend)."""

    def __init__(self, be: CheckerBackend):
        self.be = be

    def check(self, q, e: Optional[float] = None) -> Verdict:
        return self.be.verdict(q, e)


__all__ = ["Verdict", "OK", "PointChecker", "SegmentChecker", "DistanceQuery", "BackendChecker", "CellChecker",
           "StoneGuardChecker", "RefereeChecker", "SampledSegment", "Composite", "CheckerBackend",
           "verdict_of_contact", "load_referee", "KIND_COLLISION", "KIND_STONE", "KIND_REFEREE",
           "KIND_SAFE_DISTANCE"]
