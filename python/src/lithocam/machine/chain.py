# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A CNC machine as a tree of links: forward kinematics, exact inverse kinematics, limits and program words.

The `chain` object of a machine file (schema lithocam.machine/1) is the only source of a machine's geometry
(docs/MACHINES.md). Lengths are mm and angles degrees, in the file and in every function here. Each link has one
joint to its parent: `prismatic`, `revolute` or `fixed`. The joint is named after the link it moves. Two named frames
are required: `tool` and `work`. Moving joints on the path from the world to `tool` only are tool side; those on the
path to `work` only are part side.

Joint values `q` are a sequence in `Chain.moving()` order or a mapping {joint: value} that names every moving joint.
Nothing is cached between calls: forward kinematics, limit checks and the word mapping take one sample at a time
with every joint free to move, part-side revolute joints included (a turntable that turns inside a cut).

Inverse kinematics is exact, for chains with any prismatic joints and at most two revolute joints between `tool` and
`work`. The orientation depends on the revolute joints only (`rotary_for_axis`, Paden-Kahan subproblem 2); the
position is affine in the prismatic values once the revolute values are fixed (`solve_linear`). A residual above
1e-9 times the scale is refused (`ik_residual`); no nearest fit is ever returned.

Every physical value needs a `source` string. The loader refuses a value without one (`value_unset`). No function
here has a physical default.

Every function that takes joint values, a point, an axis or program words refuses a value that is not a finite
number (`value_not_finite`): NaN, infinity, a bool, a string. Such a value never reads as inside a limit.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .refusal import MachineError, MachineRefused, Refusal, refuse

SCHEMA = "lithocam.machine/1"
EXACT = 1e-9                       # residual tolerance of the exact solvers, times the scale
# One pattern for every name (links, bodies, frames, spans, roles, classes): a letter first, then letters and digits
# in groups joined by single underscores. No leading, trailing or double underscore, so the generated URDF names
# (<link>__<body>, <frame>__frame) can never equal a name of the file. Matched whole (fullmatch): no newline passes.
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*")
_ID = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
_RESERVED_NAMES = ("world", "tool0")
NAME_RULE = "a letter, then letters and digits in groups joined by single underscores"


def _is_name(s) -> bool:
    return isinstance(s, str) and _NAME.fullmatch(s) is not None


def finite(v, what: str) -> float:
    """`v` as a float when it is a finite number; else the typed refusal `value_not_finite` (NaN, infinity, a
    bool, a string, None). A joint value that is not a finite number never reads as inside a limit or as free."""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise MachineRefused(refuse("value_not_finite", "{} is not a number: {!r}".format(what, v), where=what,
                                    value=repr(v)))
    f = float(v)
    if not math.isfinite(f):
        raise MachineRefused(refuse("value_not_finite", "{} is {!r}, not a finite number".format(what, f),
                                    where=what, value=repr(f)))
    return f


def _finite3(v, what: str) -> np.ndarray:
    try:
        items = list(v)
    except TypeError:
        raise _bad("{} must be 3 numbers".format(what))
    if len(items) != 3:
        raise _bad("{} must be 3 numbers".format(what))
    return np.array([finite(x, "{} [{}]".format(what, i)) for i, x in enumerate(items)])
_JOINT_KEYS = {"type", "axis", "origin", "limits", "endless", "role", "word", "word_map", "rapid", "source"}
_BODY_KEYS = {"name", "shape", "size", "origin", "class", "cutting", "source"}
_SHAPES = {"box": 3, "cylinder": 2}      # size: box [x, y, z]; cylinder [radius, length] along the body z, centred


# ---------------------------------------------------------------- small matrices
def _rot(axis, deg: float) -> np.ndarray:
    w = np.asarray(axis, dtype=float)
    a = math.radians(deg)
    K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


def _rpy(rpy_deg) -> np.ndarray:
    """URDF convention: R = Rz(yaw) Ry(pitch) Rx(roll), angles in degrees here."""
    r, p, y = (math.radians(v) for v in rpy_deg)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _tf(xyz, rpy_deg) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _rpy(rpy_deg)
    T[:3, 3] = xyz
    return T


def _sp1(w, p, c) -> Optional[float]:
    """Angle (deg) that turns p about the unit axis w onto c (projections); None when either lies along w."""
    u = p - w * float(w @ p)
    v = c - w * float(w @ c)
    if np.linalg.norm(u) < 1e-12 or np.linalg.norm(v) < 1e-12:
        return None
    return math.degrees(math.atan2(float(w @ np.cross(u, v)), float(u @ v)))


def _sp2(w1, w2, p, q) -> List[Tuple[float, float]]:
    """(a1, a2) deg with R(w1, a1) R(w2, a2) p = q: Paden-Kahan subproblem 2, the maths of lithocam.post._sp2."""
    d = float(w1 @ w2)
    den = d * d - 1.0
    al = (d * float(w2 @ p) - float(w1 @ q)) / den
    be = (d * float(w1 @ q) - float(w2 @ p)) / den
    n = np.cross(w1, w2)
    g2 = (float(p @ p) - al * al - be * be - 2 * al * be * d) / float(n @ n)
    if g2 < -1e-9:
        return []
    g = math.sqrt(max(g2, 0.0))
    out = []
    for s in ((1.0, -1.0) if g > 1e-12 else (1.0,)):
        c = al * w1 + be * w2 + s * g * n
        t2, t1 = _sp1(w2, p, c), _sp1(w1, c, q)
        if t1 is not None and t2 is not None:
            out.append((t1, t2))
    return out


def _par_deg(a, b) -> float:
    c = abs(float(a @ b)) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-300)
    return math.degrees(math.acos(min(1.0, c)))


# ---------------------------------------------------------------- reading values
def _bad(msg: str) -> MachineError:
    return MachineError(msg)


def _vec(v, n: int, what: str) -> Tuple[float, ...]:
    if not isinstance(v, (list, tuple)) or len(v) != n or any(isinstance(x, bool) or not isinstance(x, (int, float))
                                                              for x in v):
        raise _bad("{} must be {} numbers".format(what, n))
    out = tuple(float(x) for x in v)
    if not all(math.isfinite(x) for x in out):
        raise _bad("{} must be finite".format(what))
    return out


def _origin(o, what: str) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    if not isinstance(o, dict) or set(o) != {"xyz", "rpy"}:
        raise _bad("{} needs an origin {{\"xyz\": [mm], \"rpy\": [deg]}}; none is assumed".format(what))
    return _vec(o["xyz"], 3, what + " origin xyz"), _vec(o["rpy"], 3, what + " origin rpy")


def _sources(src, needed: Sequence[str], what: str) -> Dict[str, str]:
    """{value name: source} for the values present. A string covers them all; an object names each one."""
    def unset(v):
        return MachineRefused(refuse("value_unset", "{}: the value '{}' has no source. Every physical value says "
                                     "where it comes from (docs/MACHINES.md)".format(what, v), where=what, value=v))
    if isinstance(src, str):
        if not src.strip():
            raise unset(needed[0] if needed else "source")
        return {k: src for k in needed}
    if isinstance(src, dict):
        bad = set(src) - set(needed)
        if bad:
            raise _bad("{}: source names {} which this entry does not hold".format(what, sorted(bad)))
        for k in needed:
            if not isinstance(src.get(k), str) or not src[k].strip():
                raise unset(k)
        return {k: src[k] for k in needed}
    raise unset(needed[0] if needed else "source")


def _source_out(src: Dict[str, str]):
    vals = list(src.values())
    return vals[0] if vals and all(v == vals[0] for v in vals) else dict(src)


# ---------------------------------------------------------------- data
@dataclass
class Joint:
    """The joint of one link to its parent. `name` is the link it moves."""
    name: str
    parent: str
    type: str                                   # "prismatic" | "revolute" | "fixed"
    xyz: Tuple[float, ...]                      # origin in the parent link, mm
    rpy: Tuple[float, ...]                      # deg
    axis: Optional[Tuple[float, ...]] = None    # unit, in the joint frame
    limits: Optional[Tuple[float, float]] = None
    endless: bool = False
    role: Optional[str] = None
    word: Optional[str] = None
    word_map: Optional[Dict[str, float]] = None  # {letter: coefficient, "offset": value}
    rapid: Optional[float] = None               # mm/min (prismatic) or deg/min (revolute); None = not known
    source: Dict[str, str] = field(default_factory=dict)

    @property
    def moving(self) -> bool:
        return self.type != "fixed"

    @property
    def T0(self) -> np.ndarray:
        return _tf(self.xyz, self.rpy)


@dataclass
class Body:
    link: str
    name: str
    shape: str
    size: Tuple[float, ...]
    xyz: Tuple[float, ...]
    rpy: Tuple[float, ...]
    cls: str
    cutting: bool
    source: str

    @property
    def T(self) -> np.ndarray:
        return _tf(self.xyz, self.rpy)


@dataclass
class Frame:
    name: str
    link: str
    xyz: Tuple[float, ...]
    rpy: Tuple[float, ...]
    source: str

    @property
    def T(self) -> np.ndarray:
        return _tf(self.xyz, self.rpy)


@dataclass
class Span:
    """A straight body between two frames or links (the wire). Not a URDF link: checked in numpy."""
    name: str
    frm: str
    to: str
    radius: float
    cls: str
    source: str


class Chain:
    """A machine: links, joints, frames, bodies, spans and park values. Build with `load`, `from_dict` or
    `from_mill`."""

    # ------------------------------------------------------------ construction
    def __init__(self, d: dict, _unlimited_ok: bool = False):
        if not isinstance(d, dict):
            raise _bad("a chain is a JSON object")
        bad = set(d) - {"schema", "id", "links", "frames", "spans", "park"}
        if bad:
            raise _bad("unknown chain field(s): {}".format(sorted(bad)))
        if d.get("schema") != SCHEMA:
            raise _bad("chain schema must be {!r}, not {!r}".format(SCHEMA, d.get("schema")))
        self.id = d.get("id")
        if not isinstance(self.id, str) or _ID.fullmatch(self.id) is None:
            raise _bad("chain id must be a lower-case letter, then lower-case letters and digits in groups joined "
                       "by single underscores, not {!r}".format(self.id))
        links = d.get("links")
        if not isinstance(links, list) or not links:
            raise _bad("a chain needs a list of links")
        self.joints: Dict[str, Joint] = {}
        self.bodies: List[Body] = []
        self._unlimited_ok = bool(_unlimited_ok)
        for L in links:
            self._read_link(L, self._unlimited_ok)
        self._order = self._topology()
        self._moving = [j for j in self.joints.values() if j.moving]
        self._index = {j.name: i for i, j in enumerate(self._moving)}
        roles = [j.role for j in self._moving if j.role is not None]
        if len(set(roles)) != len(roles):
            raise _bad("two joints share a role")
        self.frames: Dict[str, Frame] = {}
        self._read_frames(d.get("frames"))
        self.spans: List[Span] = []
        self._read_spans(d.get("spans", []))
        self.park: Dict[str, float] = {}
        self.park_source: Optional[str] = None
        self._read_park(d.get("park", {}))
        self._words_setup()
        # structure, fixed for the life of the chain (joint values are never stored)
        t = {j.name for j in self._path(self.frames["tool"].link)}
        w = {j.name for j in self._path(self.frames["work"].link)}
        self._side = {n: "tool" if n in t - w else "part" if n in w - t else "none" for n in self.joints}
        self._rs = None

    def _read_link(self, L, unlimited_ok: bool) -> None:
        if not isinstance(L, dict):
            raise _bad("a link is a JSON object")
        bad = set(L) - {"name", "parent", "joint", "bodies"}
        if bad:
            raise _bad("unknown link field(s): {}".format(sorted(bad)))
        name, parent = L.get("name"), L.get("parent")
        if not _is_name(name) or name in _RESERVED_NAMES:
            raise _bad("link name {!r} must be {}, and not one of {}".format(name, NAME_RULE, _RESERVED_NAMES))
        if name in self.joints:
            raise _bad("two links are named {!r}".format(name))
        if not isinstance(parent, str):
            raise _bad("link {} needs a parent (a link name or \"world\")".format(name))
        what = "link " + name
        j = L.get("joint")
        if not isinstance(j, dict):
            raise _bad(what + " needs a joint to its parent")
        bad = set(j) - _JOINT_KEYS
        if bad:
            raise _bad("{}: unknown joint field(s): {}".format(what, sorted(bad)))
        typ = j.get("type")
        if typ not in ("prismatic", "revolute", "fixed"):
            raise _bad("{}: joint type must be prismatic, revolute or fixed, not {!r}".format(what, typ))
        xyz, rpy = _origin(j.get("origin"), what)
        needed = ["origin"]
        axis = limits = role = word = wmap = rapid = None
        endless = False
        if typ == "fixed":
            extra = set(j) - {"type", "origin", "source"}
            if extra:
                raise _bad("{}: a fixed joint holds only type, origin and source, not {}".format(what, sorted(extra)))
        else:
            a = np.asarray(_vec(j.get("axis"), 3, what + " axis"))
            if np.linalg.norm(a) < 1e-12:
                raise _bad(what + ": the joint axis is zero")
            axis = tuple((a / np.linalg.norm(a)).tolist())
            endless = j.get("endless", False)
            if not isinstance(endless, bool):
                raise _bad(what + ": endless must be true or false")
            if endless and typ != "revolute":
                raise _bad(what + ": only a revolute joint may be endless")
            lim = j.get("limits")
            if endless:
                if lim is not None:
                    raise _bad(what + ": an endless joint has no limits; give one or the other")
            elif lim is None:
                if not unlimited_ok:
                    raise MachineRefused(refuse(
                        "value_unset", "{}: a {} joint needs travel limits [lo, hi]{}. None is assumed".format(
                            what, typ, " or \"endless\": true" if typ == "revolute" else ""),
                        where=what, value="limits"))
            else:
                lo, hi = _vec(lim, 2, what + " limits")
                if not lo < hi:
                    raise _bad(what + ": limits must be [lo, hi] with lo < hi")
                limits = (lo, hi)
                needed.append("limits")
            role = j.get("role")
            if role is not None and not _is_name(role):
                raise _bad("{}: role {!r} must be {}".format(what, role, NAME_RULE))
            word, wmap = j.get("word"), j.get("word_map")
            if word is not None and wmap is not None:
                raise _bad(what + ": give word or word_map, not both")
            if word is not None and not _letter(word):
                raise _bad("{}: word {!r} must be one capital letter".format(what, word))
            if wmap is not None:
                if not isinstance(wmap, dict) or not any(k != "offset" for k in wmap):
                    raise _bad(what + ": word_map must be {letter: coefficient, \"offset\": value}")
                for k, v in wmap.items():
                    if k != "offset" and not _letter(k):
                        raise _bad("{}: word_map key {!r} must be one capital letter or \"offset\"".format(what, k))
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                        raise _bad("{}: word_map value for {} must be a number".format(what, k))
                wmap = {k: float(v) for k, v in wmap.items()}
                if wmap.get("offset"):
                    needed.append("offset")
            rapid = j.get("rapid")
            if rapid is not None:
                if isinstance(rapid, bool) or not isinstance(rapid, (int, float)) or not rapid > 0:
                    raise _bad(what + ": rapid must be a positive number (mm/min or deg/min)")
                rapid = float(rapid)
                needed.append("rapid")
        src = _sources(j.get("source"), needed, what + " joint")
        self.joints[name] = Joint(name, parent, typ, xyz, rpy, axis, limits, endless, role, word, wmap, rapid, src)
        seen = set()
        for b in L.get("bodies", []) or []:
            if not isinstance(b, dict):
                raise _bad(what + ": a body is a JSON object")
            bad = set(b) - _BODY_KEYS
            if bad:
                raise _bad("{}: unknown body field(s): {}".format(what, sorted(bad)))
            bn = b.get("name")
            if not _is_name(bn) or bn in seen:
                raise _bad("{}: body name {!r} must be {}, once per link".format(what, bn, NAME_RULE))
            seen.add(bn)
            bw = "{} body {}".format(what, bn)
            shape = b.get("shape")
            if shape == "mesh":
                raise _bad(bw + ": mesh bodies are not read yet (stage 0 reads box and cylinder)")
            if shape not in _SHAPES:
                raise _bad("{}: shape must be one of {}, not {!r}".format(bw, sorted(_SHAPES), shape))
            size = _vec(b.get("size"), _SHAPES[shape], bw + " size")
            if not all(s > 0 for s in size):
                raise _bad(bw + ": sizes must be positive")
            bxyz, brpy = _origin(b.get("origin"), bw)
            cls = b.get("class")
            if not _is_name(cls):
                raise _bad("{} needs a class (for example head, bridge, table, bed): {}".format(bw, NAME_RULE))
            cutting = b.get("cutting", False)
            if not isinstance(cutting, bool):
                raise _bad(bw + ": cutting must be true or false")
            bsrc = _sources(b.get("source"), ["size"], bw)["size"]
            self.bodies.append(Body(name, bn, shape, size, bxyz, brpy, cls, cutting, bsrc))

    def _topology(self) -> List[Joint]:
        for j in self.joints.values():
            if j.parent != "world" and j.parent not in self.joints:
                raise _bad("link {}: parent {!r} is not a link of this chain".format(j.name, j.parent))
        order, done = [], {"world"}
        pending = list(self.joints.values())
        while pending:
            rest = [j for j in pending if j.parent not in done]
            for j in pending:
                if j.parent in done:
                    order.append(j)
            done |= {j.name for j in order}
            if len(rest) == len(pending):
                raise _bad("the links form a cycle through {}".format(sorted(j.name for j in rest)))
            pending = rest
        return order

    def _read_frames(self, frames) -> None:
        if not isinstance(frames, dict):
            raise _bad("a chain needs frames, with at least \"tool\" and \"work\"")
        for name, f in frames.items():
            what = "frame " + str(name)
            if not _is_name(name) or name in self.joints or name in _RESERVED_NAMES:
                raise _bad("frame name {!r} must be {}, not a link name and not one of {}".format(
                    name, NAME_RULE, _RESERVED_NAMES))
            if not isinstance(f, dict) or set(f) - {"link", "origin", "source"}:
                raise _bad(what + " holds link, origin and source")
            if f.get("link") != "world" and f.get("link") not in self.joints:
                raise _bad("{}: link {!r} is not a link of this chain".format(what, f.get("link")))
            xyz, rpy = _origin(f.get("origin"), what)
            self.frames[name] = Frame(name, f["link"], xyz, rpy, _sources(f.get("source"), ["origin"], what)["origin"])
        for need in ("tool", "work"):
            if need not in self.frames:
                raise _bad("a chain needs the frame {!r}".format(need))

    def _read_spans(self, spans) -> None:
        if not isinstance(spans, list):
            raise _bad("spans is a list")
        for s in spans:
            if not isinstance(s, dict) or set(s) - {"name", "from", "to", "radius", "class", "source"}:
                raise _bad("a span holds name, from, to, radius, class and source")
            name = s.get("name")
            what = "span " + str(name)
            if not _is_name(name) or any(x.name == name for x in self.spans) or name in self.joints or \
                    name in self.frames or name in _RESERVED_NAMES:
                raise _bad("span name {!r} must be {}, used once, not a link or frame name and not one of "
                           "{}".format(name, NAME_RULE, _RESERVED_NAMES))
            for end in ("from", "to"):
                if s.get(end) not in self.frames and s.get(end) not in self.joints:
                    raise _bad("{}: {!r} is not a frame or a link".format(what, s.get(end)))
            r = s.get("radius")
            if isinstance(r, bool) or not isinstance(r, (int, float)) or not r > 0:
                raise _bad(what + ": radius must be a positive number (mm)")
            if not _is_name(s.get("class")):
                raise _bad("{} needs a class: {}".format(what, NAME_RULE))
            self.spans.append(Span(name, s["from"], s["to"], float(r), s["class"],
                                   _sources(s.get("source"), ["radius"], what)["radius"]))

    def _read_park(self, park) -> None:
        if not isinstance(park, dict):
            raise _bad("park is {joint: value, \"source\": text}")
        vals = {k: v for k, v in park.items() if k != "source"}
        if not vals:
            if park:
                raise _bad("park holds a source and no value")
            return
        for k, v in vals.items():
            if k not in self._index:
                raise _bad("park names {!r}, which is not a moving joint".format(k))
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise _bad("park value of {} must be a number".format(k))
        self.park_source = _sources(park.get("source"), ["park"], "park")["park"]
        self.park = {k: float(v) for k, v in vals.items()}
        for k, v in self.park.items():
            lim = self.joints[k].limits
            if lim is not None and not lim[0] - EXACT <= v <= lim[1] + EXACT:
                raise _bad("park value {:g} of {} is outside its limits {}".format(v, k, list(lim)))

    def _words_setup(self) -> None:
        self._worded = [j for j in self._moving if j.word is not None or j.word_map is not None]
        letters: List[str] = []
        for j in self._worded:
            for L in ([j.word] if j.word is not None else [k for k in j.word_map if k != "offset"]):
                if L not in letters:
                    letters.append(L)
        self.letters = letters
        M = np.zeros((len(self._worded), len(letters)))
        off = np.zeros(len(self._worded))
        for i, j in enumerate(self._worded):
            if j.word is not None:
                M[i, letters.index(j.word)] = 1.0
            else:
                for k, v in j.word_map.items():
                    if k == "offset":
                        off[i] = v
                    else:
                        M[i, letters.index(k)] = v
        if letters and np.linalg.matrix_rank(M) < len(letters):
            raise _bad("the program words {} cannot be told apart from the joint values (the word map is "
                       "singular)".format(letters))
        self._wM, self._woff = M, off

    @staticmethod
    def from_dict(d: dict) -> "Chain":
        return Chain(copy.deepcopy(d))

    @staticmethod
    def load(path) -> "Chain":
        """The chain of a machine file: its `chain` object, or the file itself when it is a bare chain."""
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(d, dict) and isinstance(d.get("chain"), dict):
            return Chain.from_dict(d["chain"])
        if isinstance(d, dict) and d.get("schema") == SCHEMA:
            return Chain.from_dict(d)
        raise _bad("{} holds no chain object (schema {})".format(path, SCHEMA))

    def _raw(self) -> dict:
        """The chain as a dict with every source spelled per value (the form set_values edits)."""
        by_link: Dict[str, List[Body]] = {}
        for b in self.bodies:
            by_link.setdefault(b.link, []).append(b)
        links = []
        for j in self.joints.values():
            jd: Dict[str, object] = {"type": j.type}
            if j.moving:
                jd["axis"] = list(j.axis)
            jd["origin"] = {"xyz": list(j.xyz), "rpy": list(j.rpy)}
            if j.moving:
                if j.endless:
                    jd["endless"] = True
                else:
                    jd["limits"] = None if j.limits is None else list(j.limits)
                for k in ("role", "word", "rapid"):
                    if getattr(j, k) is not None:
                        jd[k] = getattr(j, k)
                if j.word_map is not None:
                    jd["word_map"] = dict(j.word_map)
            jd["source"] = dict(j.source)
            L: Dict[str, object] = {"name": j.name, "parent": j.parent, "joint": jd}
            if j.name in by_link:
                L["bodies"] = [{"name": b.name, "shape": b.shape, "size": list(b.size),
                                "origin": {"xyz": list(b.xyz), "rpy": list(b.rpy)}, "class": b.cls,
                                "cutting": b.cutting, "source": b.source} for b in by_link[j.name]]
            links.append(L)
        d: Dict[str, object] = {"schema": SCHEMA, "id": self.id, "links": links,
                                "frames": {f.name: {"link": f.link, "origin": {"xyz": list(f.xyz), "rpy": list(f.rpy)},
                                                    "source": f.source} for f in self.frames.values()}}
        if self.spans:
            d["spans"] = [{"name": s.name, "from": s.frm, "to": s.to, "radius": s.radius, "class": s.cls,
                           "source": s.source} for s in self.spans]
        if self.park:
            d["park"] = dict(self.park, source=self.park_source)
        return d

    def to_dict(self) -> dict:
        d = self._raw()
        for L in d["links"]:
            L["joint"]["source"] = _source_out(L["joint"]["source"])
        return d

    def digest(self) -> str:
        """sha256 of the chain's content: the stamp of the files generated from it."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")).hexdigest()

    # ------------------------------------------------------------ values from a control
    def set_values(self, values: Dict[str, dict]) -> "Chain":
        """A new chain with named values replaced. `values`: {name: {"value": v, "source": text}}. Names:
        "<joint>.limits" ([lo, hi]), "<joint>.origin" ({"xyz": [mm]} and or {"rpy": [deg]}), "<joint>.rapid"
        (mm/min or deg/min) and "frame.<name>.origin". Every value needs its own source (the control, the parameter
        name or number, the date read): a value without one is refused (`value_unset`). An unknown name is refused.
        The result is validated like a file. This is the entry an importer for one control writes to."""
        if not isinstance(values, Mapping):
            raise _bad("set_values takes {name: {\"value\": v, \"source\": text}}")
        d = self._raw()
        links = {L["name"]: L["joint"] for L in d["links"]}
        for key, item in values.items():
            what = "value " + str(key)
            if not isinstance(item, Mapping) or set(item) - {"value", "source"} or "value" not in item:
                raise _bad(what + " must be {\"value\": v, \"source\": text}")
            src = item.get("source")
            if not isinstance(src, str) or not src.strip():
                raise MachineRefused(refuse("value_unset", what + " has no source: say the control, the parameter and "
                                            "the date read", where=str(key), value=str(key)))
            parts = str(key).split(".")
            if len(parts) == 2 and parts[0] in links and parts[1] in ("limits", "origin", "rapid"):
                j, name = links[parts[0]], parts[1]
                if name != "origin" and j["type"] == "fixed":
                    raise _bad("{}: link {} is fixed and has no {}".format(what, parts[0], name))
                if name == "origin":
                    _set_origin(j["origin"], item["value"], what)
                elif name == "limits":
                    j["limits"] = item["value"]
                    j.pop("endless", None)
                else:
                    j["rapid"] = item["value"]
                j["source"][name] = src
            elif len(parts) == 3 and parts[0] == "frame" and parts[1] in d["frames"] and parts[2] == "origin":
                f = d["frames"][parts[1]]
                _set_origin(f["origin"], item["value"], what)
                f["source"] = src
            else:
                raise _bad("unknown value name {!r}: use <joint>.limits, <joint>.origin, <joint>.rapid or "
                           "frame.<name>.origin with the joints {} and the frames {}".format(
                               key, sorted(links), sorted(d["frames"])))
        return Chain(d, _unlimited_ok=self._unlimited_ok)

    # ------------------------------------------------------------ structure
    def moving(self) -> List[Joint]:
        """The moving joints in file order: the order of every q vector."""
        return list(self._moving)

    def _path(self, link: str) -> List[Joint]:
        out = []
        while link != "world":
            j = self.joints[link]
            out.append(j)
            link = j.parent
        return out[::-1]

    def side(self, joint: str) -> str:
        """"tool" (on the path to the tool frame only), "part" (on the path to the work frame only) or "none"."""
        if joint not in self.joints:
            raise _bad("{!r} is not a joint of this chain".format(joint))
        return self._side[joint]

    def _between(self, typ: str) -> Tuple[List[Joint], List[Joint]]:
        """(tool-side, part-side) joints of one type, each from the world outwards."""
        t = [j for j in self._path(self.frames["tool"].link) if j.type == typ and self._side[j.name] == "tool"]
        w = [j for j in self._path(self.frames["work"].link) if j.type == typ and self._side[j.name] == "part"]
        return t, w

    def _q(self, q) -> np.ndarray:
        n = len(self._moving)
        if isinstance(q, Mapping):
            bad = set(q) - set(self._index)
            if bad:
                raise _bad("{} is not a moving joint of this chain".format(sorted(bad)))
            miss = [j.name for j in self._moving if j.name not in q]
            if miss:
                raise _bad("no value for the joint(s) {}".format(miss))
            return np.array([finite(q[j.name], "the value of joint " + j.name) for j in self._moving])
        if isinstance(q, np.ndarray) and q.dtype.kind in "fiu":
            a = q.astype(float).reshape(-1)
        else:
            try:
                items = list(q)
            except TypeError:
                raise _bad("q is a sequence of joint values or a mapping {joint: value}")
            if len(items) != n:
                raise _bad("q has {} values, the chain has {} moving joints".format(len(items), n))
            return np.array([finite(v, "the value of joint " + j.name) for j, v in zip(self._moving, items)])
        if len(a) != n:
            raise _bad("q has {} values, the chain has {} moving joints".format(len(a), n))
        if not np.all(np.isfinite(a)):
            i = int(np.argmin(np.isfinite(a)))
            finite(float(a[i]), "the value of joint " + self._moving[i].name)
        return a

    def q_dict(self, q) -> Dict[str, float]:
        return {j.name: float(v) for j, v in zip(self._moving, self._q(q))}

    # ------------------------------------------------------------ forward kinematics
    def fk(self, q) -> Dict[str, np.ndarray]:
        """Every link frame in the world, 4x4, translation in mm ("world" included)."""
        a = self._q(q)
        T = {"world": np.eye(4)}
        for j in self._order:
            M = j.T0
            if j.type == "prismatic":
                S = np.eye(4)
                S[:3, 3] = np.asarray(j.axis) * a[self._index[j.name]]
                M = M @ S
            elif j.type == "revolute":
                S = np.eye(4)
                S[:3, :3] = _rot(j.axis, a[self._index[j.name]])
                M = M @ S
            T[j.name] = T[j.parent] @ M
        return T

    def _named(self, T: Dict[str, np.ndarray], name: str) -> np.ndarray:
        if name in self.frames:
            f = self.frames[name]
            return T[f.link] @ f.T
        if name in T:
            return T[name]
        raise _bad("{!r} is not a frame or a link of this chain".format(name))

    def frame(self, name: str, q) -> np.ndarray:
        """A named frame (tool, work, ...) or a link frame in the world."""
        return self._named(self.fk(q), name)

    def tool_in_work(self, q) -> np.ndarray:
        """The tool frame in the work frame."""
        T = self.fk(q)
        return np.linalg.inv(self._named(T, "work")) @ self._named(T, "tool")

    def span(self, name: str, q) -> Tuple[np.ndarray, np.ndarray, float]:
        """(start point, end point, radius) of a span in the world, mm."""
        s = next((x for x in self.spans if x.name == name), None)
        if s is None:
            raise _bad("{!r} is not a span of this chain".format(name))
        T = self.fk(q)
        return self._named(T, s.frm)[:3, 3].copy(), self._named(T, s.to)[:3, 3].copy(), s.radius

    # ------------------------------------------------------------ inverse kinematics, exact
    def _rotary_setup(self):
        """(names, w1, w2, p, Cw, swap): the two-axis problem R(w1, a1) R(w2, a2) x = y of this chain. The tool z
        axis in the work frame is Cw^T [part rotations]^-1 [tool rotations] p (product of exponentials about the
        world axes at the zero pose). Structure only: computed once."""
        if self._rs is not None:
            return self._rs
        rt, rp = self._between("revolute")
        if len(rt) + len(rp) > 2:
            raise _bad("{} revolute joints lie between the tool and the work frame: the exact inverse kinematics "
                       "covers at most two".format(len(rt) + len(rp)))
        T0 = self.fk(np.zeros(len(self._moving)))

        def w(j):
            return (T0[j.parent] @ j.T0)[:3, :3] @ np.asarray(j.axis)
        p = self._named(T0, "tool")[:3, 2].copy()
        Cw = self._named(T0, "work")[:3, :3].copy()
        self._rs = (rt, rp, [w(j) for j in rt], [w(j) for j in rp], p, Cw)
        return self._rs

    def _axis(self, rot: Dict[str, float]) -> np.ndarray:
        q = np.zeros(len(self._moving))
        for k, v in rot.items():
            q[self._index[k]] = v
        return self.tool_in_work(q)[:3, 2]

    def _unit_axis(self, axis_work) -> np.ndarray:
        v = _finite3(axis_work, "the tool axis")
        if not np.linalg.norm(v) > 1e-12:
            raise _bad("the tool axis must be a non-zero vector of 3 numbers")
        return v / np.linalg.norm(v)

    def _two_axis(self, axis_work):
        """The problem as (names, w1, w2, x, y) with R(w1, a1) R(w2, a2) x = y, or the one-axis and zero-axis
        forms (names of length 1 or 0)."""
        v = self._unit_axis(axis_work)
        rt, rp, wt, wp, p, Cw = self._rotary_setup()
        y = Cw @ v
        if len(rt) == 2:
            names, w1, w2, x, yy = [rt[0].name, rt[1].name], wt[0], wt[1], p, y
        elif len(rp) == 2:                       # R(w1) R(w2) y = p
            names, w1, w2, x, yy = [rp[0].name, rp[1].name], wp[0], wp[1], y, p
        elif len(rt) == 1 and len(rp) == 1:      # R(-wp, ap) R(wt, at) p = y
            names, w1, w2, x, yy = [rp[0].name, rt[0].name], -wp[0], wt[0], p, y
        elif len(rt) == 1:                       # R(w, a) p = y
            return v, [rt[0].name], wt[0], None, p, y
        elif len(rp) == 1:                       # R(w, a) y = p
            return v, [rp[0].name], wp[0], None, y, p
        else:
            return v, [], None, None, p, y
        if np.linalg.norm(np.cross(w1, w2)) < 1e-9:
            raise _bad("the revolute joints {} and {} are parallel: no exact two-axis solution".format(*names))
        return v, names, w1, w2, x, yy

    def rotary_for_axis(self, axis_work) -> List[Dict[str, float]]:
        """Every setting of the revolute joints (deg) that puts the tool frame's z axis on `axis_work` (a vector in
        the work frame): 0, 1 or 2 solutions, each within 1e-9 by forward kinematics. Limits are not applied here
        (`fit`). At a pole, where one angle is undefined, the list is empty: see `pole` and `rotary_held`."""
        v, names, w1, w2, x, y = self._two_axis(axis_work)
        if not names:
            cands: List[Dict[str, float]] = [{}]
        elif len(names) == 1:
            t = _sp1(w1, x, y)
            cands = [] if t is None else [{names[0]: t}]
        else:
            cands = [{names[0]: a1, names[1]: a2} for a1, a2 in _sp2(w1, w2, x, y)]
        out: List[Dict[str, float]] = []
        for c in cands:
            if np.linalg.norm(self._axis(c) - v) <= EXACT and not any(
                    all(abs(c[k] - o[k]) < 1e-9 for k in c) for o in out):
                out.append(c)
        return out

    def pole(self, axis_work, tol_deg: float = 1e-7) -> Optional[str]:
        """The revolute joint whose angle is undefined for this tool axis (within tol_deg of the pole), or None."""
        v, names, w1, w2, x, y = self._two_axis(axis_work)
        lim = max(float(tol_deg), 1e-7)
        if len(names) == 2:
            if _par_deg(x, w2) < lim:
                return names[1]
            if _par_deg(y, w1) < lim:
                return names[0]
        elif len(names) == 1 and _par_deg(x, w1) < lim:
            return names[0]
        return None

    def rotary_held(self, axis_work, joint: str, deg: float) -> Optional[Dict[str, float]]:
        """The revolute joints with `joint` held at `deg` and the other solved, when that puts the tool axis on
        `axis_work` within 1e-9; else None. For a pole, where `rotary_for_axis` has no answer."""
        v, names, w1, w2, x, y = self._two_axis(axis_work)
        if joint not in names:
            raise _bad("{!r} is not a revolute joint between the tool and the work frame".format(joint))
        deg = finite(deg, "the held angle of joint " + joint)
        if len(names) == 1:
            c = {joint: float(deg)}
        elif joint == names[1]:
            t = _sp1(w1, _rot(w2, deg) @ x, y)
            c = None if t is None else {names[0]: t, names[1]: float(deg)}
        else:
            t = _sp1(w2, x, _rot(w1, -deg) @ y)
            c = None if t is None else {names[0]: float(deg), names[1]: t}
        if c is None or np.linalg.norm(self._axis(c) - v) > EXACT:
            return None
        return c

    def solve_linear(self, point_work, rotary: Dict[str, float], tool_point=(0, 0, 0)) -> Dict[str, float]:
        """The prismatic joint values (mm) that put `tool_point` (in the tool frame) on `point_work` (in the work
        frame) with the revolute joints at `rotary` (deg). Exact: a residual above 1e-9 times the scale raises
        MachineRefused (`ik_residual`). Limits are not applied here (`check_limits`)."""
        target = _finite3(point_work, "the target point")
        tp = np.append(_finite3(tool_point, "the tool point"), 1.0)
        lt, lp = self._between("prismatic")
        lin = lt + lp
        need = [j.name for side in self._between("revolute") for j in side]
        miss = [k for k in need if k not in rotary]
        if miss:
            raise _bad("solve_linear needs the revolute value(s) {}".format(miss))
        bad = [k for k in rotary if k not in self._index or self.joints[k].type != "revolute"]
        if bad:
            raise _bad("{} is not a revolute joint of this chain".format(bad))
        if len(lin) > 3:
            raise _bad("{} prismatic joints lie between the tool and the work frame: no unique solution".format(
                len(lin)))
        q0 = np.zeros(len(self._moving))
        for k, v in rotary.items():
            q0[self._index[k]] = finite(v, "the value of joint " + k)
        p0 = (self.tool_in_work(q0) @ tp)[:3]
        J = np.zeros((3, len(lin)))
        for c, j in enumerate(lin):                       # affine in the prismatic values: one unit step each
            q1 = q0.copy()
            q1[self._index[j.name]] = 1.0
            J[:, c] = (self.tool_in_work(q1) @ tp)[:3] - p0
        b = target - p0
        scale = max(1.0, float(np.linalg.norm(target)), float(np.linalg.norm(p0)))
        if len(lin):
            if np.linalg.matrix_rank(J, tol=1e-9) < len(lin):
                raise _bad("the prismatic joints {} are not independent: no unique solution".format(
                    [j.name for j in lin]))
            d = np.linalg.solve(J, b) if len(lin) == 3 else np.linalg.lstsq(J, b, rcond=None)[0]
        else:
            d = np.zeros(0)
        res = float(np.linalg.norm(J @ d - b))
        if not res <= EXACT * scale:
            raise MachineRefused(refuse(
                "ik_residual", "the prismatic joints {} cannot put the tool point on the target: residual {:.3g} mm "
                "above {:.3g} mm. No nearest fit is returned".format([j.name for j in lin], res, EXACT * scale),
                residual_mm=res, limit_mm=EXACT * scale, point_work=target.tolist(), rotary=dict(rotary)))
        return {j.name: float(v) for j, v in zip(lin, d)}

    # ------------------------------------------------------------ limits
    def fit(self, joint: str, deg: float, ref: float) -> Optional[float]:
        """The angle equivalent to `deg` (plus a multiple of 360) inside the joint's limits and nearest `ref`; None
        when no equivalent lies inside. An endless joint takes the equivalent nearest `ref`. A prismatic joint has
        no equivalents: its value when inside the limits, else None."""
        if joint not in self._index:
            raise _bad("{!r} is not a moving joint of this chain".format(joint))
        deg, ref = finite(deg, "the value of joint " + joint), finite(ref, "the reference of joint " + joint)
        j = self.joints[joint]
        lim = j.limits
        if j.type == "prismatic":
            return float(deg) if lim is None or lim[0] - EXACT <= deg <= lim[1] + EXACT else None
        b = deg + 360.0 * round((ref - deg) / 360.0)
        if lim is None:
            return b
        lo, hi = lim
        if lo - EXACT <= b <= hi + EXACT:
            return b
        k0, k1 = math.ceil((lo - EXACT - deg) / 360.0), math.floor((hi + EXACT - deg) / 360.0)
        ks = [deg + 360.0 * k for k in range(k0, k1 + 1)]
        return min(ks, key=lambda x: abs(x - ref)) if ks else None

    def check_limits(self, q, where: str = "") -> Optional[Refusal]:
        """None when every joint of this sample is inside its limits, else the `travel_limit` refusal of the first
        joint outside, with joint, value, lo and hi. An endless joint has no limit. A joint built by `from_mill`
        from a file that lists no limit for it is not checked (`unlimited`). A value that is not a finite number
        (NaN, infinity, a bool, a string) is never inside: the refusal is `value_not_finite`, also on an endless
        joint."""
        try:
            a = self._q(q)
        except MachineRefused as e:
            if e.refusal.code != "value_not_finite":
                raise
            e.refusal.detail["where"] = "{} ({})".format(e.refusal.detail.get("where", ""), where) if where \
                else e.refusal.detail.get("where", "")
            return e.refusal
        for j, v in zip(self._moving, a):
            if j.limits is None:
                continue
            lo, hi = j.limits
            if not lo - EXACT <= v <= hi + EXACT:
                unit = "mm" if j.type == "prismatic" else "deg"
                return refuse("travel_limit", "joint {} at {:.6g} {} is outside its travel {:g} to {:g} {}{}".format(
                    j.name, v, unit, lo, hi, unit, " ({})".format(where) if where else ""),
                    joint=j.name, value=float(v), lo=lo, hi=hi, where=where)
        return None

    @property
    def unlimited(self) -> List[str]:
        """Moving joints without limits that are not endless: only a chain from `from_mill` can hold one."""
        return [j.name for j in self._moving if j.limits is None and not j.endless]

    # ------------------------------------------------------------ program words
    def joints_from_words(self, words: Dict[str, float]) -> Dict[str, float]:
        """Joint values from the program words of one block (letter: value): each joint with a `word` or a
        `word_map`. Other letters in `words` are ignored. One sample at a time; every joint may differ from the
        last sample."""
        miss = [L for L in self.letters if L not in words]
        if miss:
            raise _bad("no value for the program word(s) {}".format(miss))
        w = np.array([finite(words[L], "the program word " + L) for L in self.letters])
        v = self._wM @ w + self._woff
        return {j.name: float(x) for j, x in zip(self._worded, v)}

    def words(self, q) -> Dict[str, float]:
        """The program words (letter: value) of the joint values `q`: the inverse of `joints_from_words`."""
        a = self._q(q)
        if not self.letters:
            return {}
        b = np.array([a[self._index[j.name]] for j in self._worded]) - self._woff
        w = np.linalg.lstsq(self._wM, b, rcond=None)[0]
        if float(np.linalg.norm(self._wM @ w - b)) > EXACT * max(1.0, float(np.linalg.norm(b))):
            raise _bad("the joint values {} match no program words (joints that share a word disagree)".format(
                {j.name: float(a[self._index[j.name]]) for j in self._worded}))
        return {L: float(x) for L, x in zip(self.letters, w)}


def _letter(s) -> bool:
    return isinstance(s, str) and len(s) == 1 and "A" <= s <= "Z"


def _set_origin(origin: dict, value, what: str) -> None:
    if not isinstance(value, Mapping) or not value or set(value) - {"xyz", "rpy"}:
        raise _bad(what + ": an origin value is {\"xyz\": [mm]} and or {\"rpy\": [deg]}")
    for k, v in value.items():
        origin[k] = list(_vec(list(v) if isinstance(v, (list, tuple)) else v, 3, what + " " + k))


# ---------------------------------------------------------------- existing head and table machine files
def from_mill(mc, tool_length: float = 0.0) -> Chain:
    """The chain equivalent to a lithocam.post.MillMachine of kinematics 3axis, table or head: the same forward
    kinematics as `MillMachine.from_machine` and `axis_of` without TCP (a test proves it). The work frame is the
    program zero. `tool_length` (mm) enters a head machine as in the post. A limit the file does not list stays
    unset: a rotary axis becomes endless (the post's rule), a linear axis is listed in `Chain.unlimited`, is not
    checked, and stops the URDF writer. The chain has no bodies, so collision is not checked for it."""
    kin = getattr(mc, "kinematics", None)
    if kin not in ("3axis", "table", "head"):
        raise _bad("from_mill reads kinematics 3axis, table or head, not {!r}".format(kin))
    src = "machine file {}".format(mc.name)
    zero = {"xyz": [0.0, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0]}

    def lin(name, parent, axis, origin=None):
        L = mc.axes[name]
        j = {"type": "prismatic", "axis": axis, "origin": origin or zero, "limits": None, "role": name, "word": L,
             "source": src}
        if L in mc.limits:
            j["limits"] = [float(v) for v in mc.limits[L]]
        return {"name": name, "parent": parent, "joint": j}

    def rot(name, parent, axis, xyz):
        L = mc.axes[name]
        j = {"type": "revolute", "axis": [float(v) for v in axis], "origin": {"xyz": [float(v) for v in xyz],
                                                                              "rpy": [0.0, 0.0, 0.0]},
             "word": L, "source": src}
        if L in mc.limits:
            j["limits"] = [float(v) for v in mc.limits[L]]
        else:
            j["endless"] = True
        return {"name": name, "parent": parent, "joint": j}
    links = [lin("x", "world", [1.0, 0.0, 0.0]), lin("y", "x", [0.0, 1.0, 0.0]), lin("z", "y", [0.0, 0.0, 1.0])]
    tool = {"link": "z", "origin": zero, "source": src}
    work = {"link": "world", "origin": zero, "source": src}
    if kin == "head":       # tip = X + p1 + R1 [(p2 - p1) - R2 p2], p = pivot from the gauge point + tool length
        add = np.array([0.0, 0.0, float(tool_length)])
        p1 = np.asarray(mc.head_pivots["primary"], dtype=float) + add
        p2 = np.asarray(mc.head_pivots["secondary"], dtype=float) + add
        links += [rot("primary", "z", mc.primary_axis, p1), rot("secondary", "primary", mc.secondary_axis, p2 - p1)]
        tool = {"link": "secondary", "origin": {"xyz": (-p2).tolist(), "rpy": [0.0, 0.0, 0.0]}, "source": src}
    elif kin == "table":    # machine point of a part point P = o1 + R1 [(o2 - o1) + R2 (P - o2)]
        o1 = np.asarray(mc.table_pivots["primary"], dtype=float)
        o2 = np.asarray(mc.table_pivots["secondary"], dtype=float)
        links += [rot("primary", "world", mc.primary_axis, o1), rot("secondary", "primary", mc.secondary_axis, o2 - o1)]
        work = {"link": "secondary", "origin": {"xyz": (-o2).tolist(), "rpy": [0.0, 0.0, 0.0]}, "source": src}
    name = re.sub(r"[^a-z0-9]+", "_", str(mc.name).lower()).strip("_")
    name = name if name and name[0].isalpha() else ("machine_" + name).rstrip("_")
    return Chain({"schema": SCHEMA, "id": name, "links": links, "frames": {"tool": tool, "work": work}},
                 _unlimited_ok=True)
