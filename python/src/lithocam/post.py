# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Post-processing: a neutral record stream and one writer per controller dialect.

Layer 1 (records) holds what to do, never how a controller spells it. Layer 4 (writers) only formats; it does no
geometry. Joint values come from lithocam's own kinematics (verified IK), so every writer can post joint targets and
the controller runs the configuration lithocam checked. Design notes: docs/POSTPROCESSORS.md.

Record kinds (`Rec.kind`, data keys):
  start(name) end() comment(text) tool(id, tcp: 4x4 in metres, mass kg) speed(linear mm/s, joint 0..1)
  tool_length(id, nominal_mm, tol_mm, axis: unit vector in the flange frame, tcp: the nominal 4x4 in metres): a
  manual length entry after a tool change (studio.toolchange): the program asks for the measured stickout (URScript
  request_float_from_operator, KRL HALT with LC_LEN set in the variable display, RAPID TPReadNum), stops while it
  is outside nominal +/- tol (TOOLCHANGE_LENGTH_OUT_OF_TOLERANCE) and moves the TCP by (measured - nominal) along
  the axis. Joint targets are not changed by it; Cartesian targets (movep, LIN, MoveL) use the measured TCP
  movej(q rad) movel(q rad, pose 4x4 m in the robot base frame) pause(seconds; -1 = wait for the operator;
  text: the operator's instruction, posted as a popup, a comment and HALT, TPWrite and Stop, or a comment and M0)
  io_set(port, value) io_wait(port, value) gripper(width mm, force N) call(name)
  process records, mapped through the cell I/O definition (lithocam.cell_io):
  spindle(rpm, on) water(on) air(on) wire(on, rpm) tool_change(id, mode: none|manual|changer) dwell(seconds)
  io_map(path, io): the cell I/O definition the expansion loaded (writers use it unless the `io` option is given)
  table(deg; driven: absent = the operator turns it, "e1" = coordinated external axis, "io" = a PLC with `ops`)

Turntable as external axis E1: with the table driven "e1" every movej/movel record carries "e1" (degrees). KRL writes
it in the target aggregates (PTP {E6AXIS: A1 .., A6 .., E1 ..}, LIN {X .., C .., E1 ..}); RAPID in the external-axis
part of jointtargets and robtargets ([e1, 9E9, 9E9, 9E9, 9E9, 9E9], eax_a). The table moves with the arm in the same
motion; no stop. URScript has no external axis and refuses such records. The controller's external-axis setup (KUKA
$EX_AX_NUM and $ETx machine data, ABB mechanical unit and its activation) is cell configuration that lithocam does not
write: the programs say so in a PLACEHOLDER comment. `external_axes` reads E1 back.

Dialects: "urscript" (Universal Robots), "krl" (KUKA KRC), "rapid" (ABB IRC5), "fanuc" (FANUC TP .LS, joint
positions only: lithocam.post_fanuc), "cl" (neutral text, one record per
line; also the round-trip format for tests), "gcode" (ISO milling G-code for a 3-axis or 5-axis machine described
by a MillMachine JSON; see `write_gcode`).

Without a cell I/O definition the robot writers post process records as comments (a tool change also as an
operator pause); the studio expansion adds a warning. Robot programs from these writers are for simulation
(URSim, KUKA.OfficeLite, RobotStudio) until a hardware gate is passed. Joint-direction conventions of each cell URDF
must match its controller; check every new cell in its simulator first.
"""
from __future__ import annotations

import json
import bisect
import math
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import cell_io
from .realnum import real_array, real_scalar

PROCESS_KINDS = ("spindle", "water", "air", "wire", "tool_change", "extruder")   # extruder: lithocam.printing


@dataclass
class Rec:
    kind: str
    data: Dict[str, object] = field(default_factory=dict)


def rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation vector (axis x angle, angle in [0, pi]) of a rotation matrix, accurate to rounding level at every
    angle (audit round 3: acos of the trace loses half the digits near pi). Angle: atan2(|skew part| / 2,
    (trace - 1) / 2). Axis: below 90 deg the skew part; from 90 deg the column of the symmetric part
    (R + R^T) / 2 - cos(a) I = (1 - cos(a)) k k^T with the largest diagonal, its sign from the skew part."""
    R = np.asarray(R, dtype=float)[:3, :3]
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])      # 2 sin(a) k
    s, c = float(np.linalg.norm(w)) / 2.0, (float(np.trace(R)) - 1.0) / 2.0
    a = math.atan2(s, c)
    if c > 0.0:
        return np.zeros(3) if s == 0.0 else w * (a / (2.0 * s))
    S = (R + R.T) / 2.0 - c * np.eye(3)
    i = int(np.argmax(np.diag(S)))
    k = S[:, i] / math.sqrt(max(float(S[i, i]), 1e-300))
    k = k / np.linalg.norm(k)
    if float(k @ w) < 0.0:
        k = -k
    return k * a


# URScript rotation vectors, finding F3 (lithocam_office record URSIM_UR10E_2026-12-06.md, audit round 2): URSim 5.26.3
# ends a pose whose posted rotation vector is longer than pi (the tool-down 3.141593) at the rotation of angle
# 2 pi - |v| about the same axis, 2 (|v| - pi) off the posted rotation. The writer therefore posts every rotation
# vector with length <= pi after the 6-decimal rounding (ur_rotvec6); the read-back refuses a longer one
# (ur_long_rotvecs).
UR_ROTVEC_DIGIT = 1e-6                 # the last posted digit


def ur_rotvec6(R: np.ndarray) -> List[float]:
    """The rotation vector of R as URScript posts it, length <= pi after rounding. Rule: v = rotvec(R); if |v| > pi,
    v = -(2 pi - |v|) v / |v| (the same rotation); round each component to 6 decimals; while |v| > pi, step the
    largest component's last digit toward zero. Error of the posted rotation against R: rounding <= sqrt(3) x 0.5e-6
    rad, each step 1e-6 rad, at most 2 steps (the rounding excess <= 0.87e-6 shrinks by >= 1e-6 / sqrt(3) per step),
    so <= 2.9e-6 rad (the exp map's differential has singular values <= 1); tool down (angle pi, posted 3.141592):
    6.5e-7 rad."""
    return ur_canonical_rotvec(rotvec(np.asarray(R, dtype=float)[:3, :3]))


def ur_canonical_rotvec(v) -> List[float]:
    """The rule of ur_rotvec6 on a rotation vector v (any length)."""
    v = np.asarray(v, dtype=float)
    a = float(np.linalg.norm(v))
    if a > math.pi:
        v = -(2.0 * math.pi - a) * v / a
    r = [_r6(x) for x in v]
    for _ in range(3):
        if math.sqrt(sum(x * x for x in r)) <= math.pi:
            break
        i = max(range(3), key=lambda j: abs(r[j]))
        r[i] = _r6(r[i] - math.copysign(UR_ROTVEC_DIGIT, r[i]))
    return r


def _r6(x) -> float:
    """x rounded to the 6 posted decimals, -0.0 as 0.0 (a posted number never reads -0.000000)."""
    return float("{:.6f}".format(float(x))) + 0.0


def ur_num6(x) -> str:
    """One posted URScript number: 6 decimals, never -0.000000."""
    return "{:.6f}".format(_r6(x))


def ur_p(T: np.ndarray) -> str:
    """A URScript pose literal p[x, y, z, rx, ry, rz] (metres, 6 decimals, rotation vector by ur_rotvec6)."""
    T = np.asarray(T, dtype=float)
    return "p[{}]".format(", ".join(ur_num6(x) for x in list(T[:3, 3]) + ur_rotvec6(T[:3, :3])))


_UR_STRING = r'"(?:[^"\\]|\\.)*"'


def _ur_code(line: str) -> Optional[str]:
    """The code of one URScript line: string literals emptied (escaped quotes inside them understood), the comment
    removed. None when a quote is left unmatched (the line cannot be read; the read-backs refuse it)."""
    import re
    code = re.sub(_UR_STRING, '""', line)
    code = code.split("#", 1)[0]
    return None if code.replace('""', "").count('"') else code


def _ur_split(line: str) -> Tuple[str, str]:
    """(code, comment) of one URScript line: the comment starts at the first '#' outside a string literal (escaped
    quotes understood). An unmatched quote leaves the rest of the line code. Audit round 4 (ursim_round4_audit.md):
    the read-backs read motions and set_tcp in the code only (a commented-out movep or a `# set_tcp(...)` comment was
    read as a statement); the `# q [...]` joint note of a pose move is read from the comment of its own line."""
    q, esc = False, False
    for i, ch in enumerate(line):
        if q:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                q = False
        elif ch == '"':
            q = True
        elif ch == "#":
            return line[:i], line[i + 1:]
    return line, ""


def ur_long_rotvecs(text: str) -> List[str]:
    """Read-back of F3: one line per pose literal p[...] of a URScript text whose rotation vector (its last three
    numeric components) is longer than pi, and per line it cannot read. Comments and strings are ignored."""
    import re
    out = []
    for ln, line in enumerate(text.splitlines(), 1):
        code = _ur_code(line)
        if code is None:
            out.append("line {}: unmatched quote: the line cannot be read".format(ln))
            continue
        for m in re.finditer(r"\bp\s*\[([^\]]*)\]", code):
            parts = m.group(1).split(",")
            try:
                v = [float(x) for x in parts[-3:]]
            except ValueError:
                continue
            if not all(math.isfinite(x) for x in v):
                out.append("line {}: a pose literal with a number that is not finite".format(ln))
                continue
            if len(parts) == 6 and math.sqrt(sum(x * x for x in v)) > math.pi:
                out.append("line {}: rotation vector length {:.7f} > pi (URSim ends such a pose 2(|v| - pi) off)"
                           .format(ln, math.sqrt(sum(x * x for x in v))))
    return out


def zyx_deg(R: np.ndarray):
    """KUKA A, B, C (rotations about Z, then Y, then X), degrees."""
    b = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(b)) > 1e-9:
        a, c = math.atan2(R[1, 0], R[0, 0]), math.atan2(R[2, 1], R[2, 2])
    else:
        a, c = math.atan2(-R[0, 1], R[1, 1]), 0.0
    return math.degrees(a), math.degrees(b), math.degrees(c)


def quat(R: np.ndarray):
    """(w, x, y, z), w >= 0."""
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2
        q = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = s / 4
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q if q[0] >= 0 else -q


def _pose_fast() -> bool:
    """SP3c: read a pose's translation without building its 4x4 array (LITHOCAM_POSE_FAST=0: the old reads)."""
    import os
    return os.environ.get("LITHOCAM_POSE_FAST", "1").strip().lower() not in ("0", "off", "no", "false")


def _xyz(T, fast: bool = True) -> np.ndarray:
    """np.asarray(T, dtype=float)[:3, 3]: the same three float64 values; with `fast` and T as nested lists (4 rows of
    4, as records hold poses) without converting the other 13 entries."""
    if fast and type(T) is list and len(T) == 4:
        r0, r1, r2 = T[0], T[1], T[2]
        if type(r0) is list and type(r1) is list and type(r2) is list and len(r0) == 4 and len(r1) == 4 and                 len(r2) == 4 and len(T[3]) == 4:
            return np.array((r0[3], r1[3], r2[3]), dtype=float)
    return np.asarray(T, dtype=float)[:3, 3]


def blend_radii(recs: List[Rec], blend: float) -> List[float]:
    """Blend radius (m) per record. Only between two moves with known TCP positions (data "pose"), and at most
    40% of the shorter neighbouring segment, so neighbouring blends never overlap (UR's rule for blended moves).
    0 at the first and last move, next to non-motion records and where a move has no pose."""
    out = [0.0] * len(recs)
    if blend <= 0:
        return out
    moves = [k for k, r in enumerate(recs) if r.kind in ("movej", "movel")]
    fast = _pose_fast()
    pos: Dict[int, np.ndarray] = {}            # SP3c: each pose's translation read once (the same values)

    def at(i):
        if not fast:
            return np.asarray(recs[i].data["pose"], dtype=float)[:3, 3]
        v = pos.get(i)
        if v is None:
            v = pos[i] = _xyz(recs[i].data["pose"])
        return v
    for a, k, b in zip(moves, moves[1:], moves[2:]):
        if b - a != 2 or not all(recs[i].data.get("pose") is not None for i in (a, k, b)):
            continue   # something happens between the moves (I/O, tool change): stop exactly
        p = [at(i) for i in (a, k, b)]
        seg = min(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[1]))
        out[k] = float(min(blend, 0.4 * seg))
    return out


TRANSPARENT_KINDS = ("comment", "speed")    # records that do not stop the motion (no statement, or a speed change)


def approximate(recs: List[Rec], tol_mm: float) -> List[Rec]:
    """Records with approximate positioning from a path tolerance: a blend radius "r" (m) on each linear move with a
    pose that joins two moves with poses, r = min(tol_mm, 40 % of the shorter neighbouring move) (the rule of
    blend_radii, so neighbouring blends never overlap). The controller then rounds the corner by at most r: the UR
    blend radius, KUKA C_DIS with $APO.CDIS = r, an ABB zone of r (the writers post it).

    Exact stops (r = 0) where the process needs them: a plunge or a tap move (data "plunge": true) and the move
    into it; next to any record that is not a move, a comment or a speed (I/O, spindle, water, tool change, dwell,
    table, pause); the first and the last move; joint moves (no "r" set: they keep the writer's default). Records
    that already carry "r" keep it. tol_mm <= 0 returns the records unchanged. The input is not changed."""
    out = [Rec(r.kind, dict(r.data)) for r in recs]
    if tol_mm <= 0:
        return out
    tol = float(tol_mm) / 1000.0
    moves = []                     # (index, previous move index or None when something stops the motion between)
    prev = None
    for k, r in enumerate(out):
        if r.kind in ("movej", "movel"):
            moves.append((k, prev))
            prev = k
        elif r.kind not in TRANSPARENT_KINDS:
            prev = None
    nxt = {}
    for (k, pk) in moves:
        if pk is not None:
            nxt[pk] = k
    fast = _pose_fast()
    pos: Dict[int, np.ndarray] = {}            # SP3c: each pose's translation read once (the same values)

    def at(i):
        if not fast:
            return np.asarray(out[i].data["pose"], dtype=float)[:3, 3]
        v = pos.get(i)
        if v is None:
            v = pos[i] = _xyz(out[i].data["pose"])
        return v
    for k, pk in moves:
        d = out[k].data
        if out[k].kind != "movel" or d.get("r") is not None or d.get("pose") is None:
            continue
        b = nxt.get(k)
        if pk is None or b is None:
            d["r"] = 0.0
            continue
        da, db = out[pk].data, out[b].data
        if d.get("plunge") or db.get("plunge") or da.get("pose") is None or db.get("pose") is None:
            d["r"] = 0.0
            continue
        p = [at(i) for i in (pk, k, b)]
        seg = min(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[1]))
        d["r"] = float(min(tol, 0.4 * seg))
    return out


def blend_mm(opt: Dict, dialect: str) -> float:
    """The program-wide blend (mm) of the writer options: `blend_mm` in every dialect (ruling D9, 2026-11-15).
    The old option `blend` (metres for URScript, millimetres for KRL and RAPID) is read for one release, with a
    DeprecationWarning and a line in the `warnings` list. Both given: blend_mm wins."""
    if opt.get("blend") is not None:
        import warnings as _w
        old = float(opt["blend"])
        conv = old * 1000.0 if dialect == "urscript" else old
        msg = ("the post option 'blend' is deprecated: use blend_mm (millimetres in every dialect){}".format(
            "" if opt.get("blend_mm") is not None else "; read as blend_mm = {:g}".format(conv)))
        _w.warn(msg, DeprecationWarning, stacklevel=3)
        if isinstance(opt.get("warnings"), list):
            opt["warnings"].append("WARNING: " + msg)
        if opt.get("blend_mm") is None:
            opt["blend_mm"] = conv
        opt.pop("blend")
    v = float(opt.get("blend_mm") or 0.0)
    if v < 0 or not math.isfinite(v):
        raise ValueError("blend_mm must be a finite number >= 0 (got {!r})".format(opt.get("blend_mm")))
    return v


def krl_cptp(opt: Dict) -> Optional[Tuple[int, str]]:
    """KRL PTP approximation: (percent, source) from the options `cptp_pct` and `cptp_source`, else None. $APO.CPTP
    is a percentage, not a distance (ruling D9: it is no longer fed the millimetre blend). KR C4: KUKA training
    documentation Robot Programming 2 (KUKA System Software 8.5), section 11.4.1, gives $APO.CPTP in percent for
    C_PTP. KR C2: KUKA System Software 5.5 Operating and Programming Instructions for System Integrators, section 9.2.8,
    gives the PTP approximation distance in percent (1 to 100) by default and in mm when the controller is so
    configured (section 6.14.2); it does not name the variable. No document gives a value to use, so a value needs its
    source (the controller document or the cell setting it comes from) and is written with it; without one,
    $APO.CPTP is not written and PTP moves stop exactly (no C_PTP)."""
    if opt.get("cptp_pct") is None:
        return None
    pct = float(opt["cptp_pct"])
    src = str(opt.get("cptp_source") or "").strip()
    if not src:
        raise ValueError("cptp_pct needs cptp_source: the KUKA document or the cell setting the value comes from")
    if not 0 < pct <= 100:
        raise ValueError("cptp_pct is a percentage in (0, 100] (got {:g})".format(pct))
    return int(round(pct)), src


# KUKA controller generations of the KRL writer (H5 and H6, 2026-11-16). Sources: the open robodk posts for each
# generation (posts_compat/vendor/KUKA_KRC2.py and KUKA_KRC4.py) and, from H6, the KUKA documents the owner holds (cited by
# title and section only; table in docs/POSTPROCESSORS.md, "KUKA KR C2 and KR C4"). From the open posts: the axis
# target aggregate (KR C4 post: PTP {AXIS: A1 ..}; KR C2 post: PTP {A1 ..}; both forms are valid KRL, KUKA System
# Software 5.5 Operating and Programming Instructions for System Integrators, sections 10.4.4 and 10.5.1), the EXT BAS
# declaration and the EXT declaration of every called routine (KR C2 post only). From the KUKA documents (H6): KRL
# names of at most 24 characters (both generations), and for KR C2 a complete PTP as the first motion, C_DIS with a
# C_PTP that a LIN follows, and $ANOUT values from -1.0 to +1.0. Everything else stays as lithocam wrote it before; a
# KR C2 program lists in its header what no source settles for KR C2.
KRL_GENERATIONS = ("KR C2", "KR C4")
KRL_NAME_MAX = 24      # KSS 5.5 System Integrators manual, section 10.3.3; Robot Programming 2 (KSS 8.5), section 8.2.1
KRL_C2_UNVERIFIED = (
    "$LOAD component names M, CM, J (the KSS 5.5 manual, sections 5.8.3 and 10.6.1, gives the variable and the "
    "fields, not the names)",
    "$VEL_AXIS[n] joint speed in percent (not in the KSS 5.5 manual; the open post writes $VEL.ORI1 and $VEL.ORI2)",
    "the external axis set-up for the turntable E1 ($ACT_EX_AX, EX_AX_DATA, $BASE coupling; the KSS 5.5 manual, "
    "section 5.7.4, refers to the External axes documentation)",
    "a first E6AXIS move lists only the external axes lithocam drives (the KSS 5.5 manual, section 7.3, asks for a "
    "complete first PTP)",
    "the STARTPOS and default speed folds of the open post",
    "$APO.CPTP as a percentage (the KSS 5.5 manual, section 9.2.8: percent by default, mm if so configured; the "
    "variable is not named)",
    "EXT declarations of BAS and of the called routines (written after the open post; the KSS 5.5 manual lists EXT "
    "only as a keyword)",
    "&ACCESS RVP (the KSS 5.5 manual, section 7.1.2, documents RV and R)",
)
KRL_C2_EXT_BAS = "EXT BAS (BAS_COMMAND :IN,REAL :IN )"
KRL_C2_ANOUT = 1.0     # |$ANOUT| at most 1.0 (= 10 V): KSS 5.5 System Integrators manual, section 10.8.2


def krl_check_name(name: str, what: str, gen: Optional[str]) -> None:
    """A KRL name of a generation with a sourced rule (KR C2, KR C4) is at most KRL_NAME_MAX characters, letters,
    digits, _ and $, not starting with a digit. Raises ValueError with the source."""
    if gen is None:              # no generation stated: as before (owner rule, test_krl_generation)
        return
    import re as _re             # KR C5 and any other generation without a sourced rule: the KR C2/C4 rule (round 9)
    n = str(name)
    if len(n) > KRL_NAME_MAX or not _re.fullmatch(r"[A-Za-z_$][A-Za-z0-9_$]*", n):
        raise ValueError("the {} name '{}' is not a valid KRL name for {}: at most {} characters (it has {}), letters, "
                         "digits, _ and $, not starting with a digit (KUKA System Software 5.5 Operating and "
                         "Programming Instructions for System Integrators, section 10.3.3; Robot Programming 2, KUKA "
                         "System Software 8.5, section 8.2.1)".format(what, n, gen, KRL_NAME_MAX, len(n)))


def krl_generation(opt: Dict) -> Optional[str]:
    """The KUKA controller generation of the writer options (`krl_generation`): "KR C2", "KR C4" or another named
    generation ("KR C5"), None when not stated. A generation without sourced rules posts as lithocam wrote KRL before
    this option and the program header says so."""
    v = opt.get("krl_generation")
    if v is None or str(v).strip() == "":
        return None
    import re as _re
    t = _re.sub(r"[ _-]+", "", str(v)).upper()
    m = _re.fullmatch(r"KRC(\d)", t)
    if not m:
        raise ValueError("krl_generation must name a KUKA controller generation such as 'KR C2' or 'KR C4' (got {!r})"
                         .format(v))
    return "KR C{}".format(m.group(1))


def _krl_generation_lines(gen: Optional[str]) -> List[str]:
    """The program header lines that state the generation the KRL was posted for."""
    if gen is None:
        return ["  ; KUKA controller generation: not stated. Syntax as lithocam wrote KRL before the generation "
                "option; it matches the open KR C4 post",
                "  ; at the points listed in docs/POSTPROCESSORS.md. Name the generation (krl_generation) to post for "
                "KR C2 or KR C4"]
    if gen == "KR C4":
        return ["  ; KUKA controller generation: KR C4 (posted for KR C4: syntax at the points where the open KR C2 "
                "and KR C4 posts differ is the KR C4 one; not verified on a controller)"]
    if gen == "KR C2":
        return (["  ; KUKA controller generation: KR C2 (posted for KR C2: syntax at the points where the open KR C2 "
                 "and KR C4 posts differ is the KR C2 one; not verified on a controller)",
                 "  ; unverified for KR C2 (no source settles these for KR C2; see docs/POSTPROCESSORS.md):"] +
                ["  ;   - " + t for t in KRL_C2_UNVERIFIED])
    return ["  ; KUKA controller generation: {} (no rule for {} is sourced: KRL as lithocam wrote it before the "
            "generation option, unverified for {})".format(gen, gen, gen)]


def payload(d: Dict) -> Tuple[Optional[float], Optional[List[float]], Optional[List[float]]]:
    """(mass kg, centre of gravity mm in the flange frame, inertia [Ix, Iy, Iz] kg m2 about the centre of gravity)
    of a tool record; None where not known. A mass of None or <= 0 is unknown (no tool weighs nothing): ruling
    D10, 2026-11-15. Record keys: mass, cog (mm), inertia (kg m2). A bool, a non-finite number or anything not a
    number is not filled either (wiresaw fixes 4: an infinite mass was posted as a value). A number is a real number
    only: an int, a float or a numpy real scalar (a bytearray, a 0-d array, a 1-element list or a complex is not one:
    wiresaw fixes 6, finding 3), and one too large for a float (10**400) is not known either, never a raw
    OverflowError (wiresaw fixes 7, finding 5). One check for every load number: realnum."""
    m, _ = real_scalar(d.get("mass"))
    m = m if m is not None and m > 0 else None
    # the centre of gravity and the inertia: three finite numbers each (no bool, no text), the inertia's principal
    # moments not below 0; else not known (a NaN centre of gravity and an infinite inertia were posted as values:
    # wiresaw fixes 5, finding 2)
    cog = _three_numbers(d.get("cog"))
    J = _three_numbers(d.get("inertia"))
    J = J if J is not None and min(J) >= 0.0 else None
    return m, cog, J


def _three_numbers(v) -> Optional[List[float]]:
    """[x, y, z] floats when `v` is a flat list or tuple, or a 1-d real array, of exactly three finite real numbers
    (realnum.real_array), else None."""
    a, _ = real_array(v, (3,))
    return None if a is None else [float(x) for x in a]


def _payload_gate(d: Dict, opt: Dict, dialect: str) -> Tuple[Optional[float], List[str]]:
    """Payload of a tool record for the KRL and RAPID writers: (mass or None, PLACEHOLDER notes). Unknown mass
    refuses the post (ValueError) unless the option allow_unknown_payload; then the program gets a PLACEHOLDER line
    and the `warnings` list a line. A known mass with an unknown centre of gravity or inertia posts the mass and a
    PLACEHOLDER for the rest, also warned. Nothing is posted silently."""
    m, cog, J = payload(d)
    tid = str(d.get("id", ""))
    notes = []
    if m is None:
        # why it is not known, when the load data said (studio.cog: a stated value that is not a value)
        why = " ({})".format(d["mass_text"]) if d.get("mass_text") else ""
        if not opt.get("allow_unknown_payload"):
            raise ValueError("tool {}: the payload (spindle, holder and cutter mass) is not known{}, and the {} program "
                             "would carry it as load data. Enter the mass (the spindle preset or Station.spindle "
                             "mass_kg), or pass allow_unknown_payload=True to post a PLACEHOLDER to set on the "
                             "controller".format(tid or "(unnamed)", why, dialect.upper()))
        notes.append("PLACEHOLDER: payload of tool {} unknown{}: set the load data on the controller before "
                     "running".format(tid, why))
    else:
        case = d.get("cog_case")
        if case == "placeholder":
            if not opt.get("allow_placeholder_cog"):
                raise ValueError("tool {}: the centre of gravity is a PLACEHOLDER estimate ({}). Check it, then post "
                                 "with allow_placeholder_cog=True (the studio asks), or give the spindle preset a cog "
                                 "or per-body masses".format(tid or "(unnamed)", d.get("cog_text", "")))
            notes.append("PLACEHOLDER: centre of gravity of tool {}: {}; check it before running".format(
                tid, d.get("cog_text", "")))
        elif case:
            notes.append("centre of gravity of tool {}: {}".format(tid, d.get("cog_text", case)))
        elif cog is None:
            notes.append("PLACEHOLDER: centre of gravity of tool {} unknown: set it on the controller".format(tid))
        if J is None:
            notes.append("PLACEHOLDER: inertia of tool {} unknown, posted as a point mass (controller-neutral "
                         "default)".format(tid))
        elif d.get("inertia_text"):
            notes.append("inertia of tool {}: {}".format(tid, d["inertia_text"]))
    for n in notes:
        if n.startswith("PLACEHOLDER") and isinstance(opt.get("warnings"), list) and \
                ("WARNING: " + n) not in opt["warnings"]:
            opt["warnings"].append("WARNING: " + n)
    return m, notes


_RAPID_ZONES = (1.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 150.0, 200.0)   # predefined zN


def _approx_mm(r) -> float:
    """A blend radius (m) as the approximation distance (mm) the KUKA and ABB writers post: rounded down to 0.01 mm
    (never more than the radius), 0 = exact stop."""
    return math.floor(float(r) * 1e5 + 1e-6) / 100.0


# ---------------------------------------------------------------- process records through the cell I/O
def _process(recs: List[Rec], opt: Dict, dialect: str):
    """(Process state, note): the cell I/O from the `io` option, else from the io_map record; a definition for
    another controller is ignored with a note."""
    io = opt.get("io")
    if io is None:
        m = next((r for r in recs if r.kind == "io_map"), None)
        if m is not None and m.data.get("io") is not None:
            io = cell_io.from_dict(m.data["io"], str(m.data.get("path", "")))
    io = cell_io.coerce(io)
    note = None
    if io is not None and io.controller != dialect:
        note = "cell I/O '{}' is for {} programs, not {}: process records post as comments".format(
            io.name, io.controller, dialect)
        io = None
    if note and isinstance(opt.get("warnings"), list):
        opt["warnings"].append(note)
    return cell_io.Process(io), note


def _start_ops(proc, note) -> list:
    ops = [("comment", note)] if note else []
    if proc.io is not None:
        ops += proc.io.start_ops()
    return ops


def _end_ops(proc, opt) -> list:
    """Safety net: drives and switches still on at the end are turned off, with a warning."""
    ops = []
    for k in proc.still_on():
        w = "WARNING: {} still on at the program end; turned off here".format(k)
        if isinstance(opt.get("warnings"), list):
            opt["warnings"].append(w)
        ops.append(("comment", w))
        ops += proc.ops(k, {"on": False, "rpm": 0})
    return ops


def _text(s) -> str:
    return str(s).replace("\n", " ").replace('"', "'")


# ---------------------------------------------------------------- encoding (round 7, decision 1)
# Program names and identifiers are ASCII in every dialect, else the post is refused. Comment and message text is
# written in ASCII: these letters by name, accented letters as their base letter (NFKD), anything else as "?". This
# changes no motion; the read-back compares motion, and each changed comment is logged in the warnings.
_TRANSLIT = {"°": "deg", "º": "deg", "µ": "u", "μ": "u", "×": "x", "÷": "/",
             "±": "+/-", "–": "-", "—": "-", "−": "-", "‘": "'", "’": "'",
             "“": "'", "”": "'", "…": "...", " ": " ", "ß": "ss", "æ": "ae",
             "Æ": "AE", "œ": "oe", "Œ": "OE", "ø": "o", "Ø": "O", "ł": "l",
             "Ł": "L", "đ": "d", "Đ": "D", "þ": "th", "Þ": "TH", "ð": "d", "Ð": "D"}
DIALECT_NAMES = {"urscript": "URScript", "krl": "KRL", "rapid": "RAPID", "gcode": "G-code", "fanuc": "FANUC TP"}
# where a comment starts (outside a string) in each dialect; G-code "(" comments end at ")"
_COMMENT_START = {"urscript": "#", "krl": ";", "rapid": "!", "gcode": "(;", "fanuc": "!"}


def ascii_text(s) -> str:
    """Comment or message text in ASCII (see _TRANSLIT): '90° café' -> '90deg cafe'."""
    import unicodedata
    out = []
    for ch in str(s):
        if ch.isascii():
            out.append(ch)
        elif ch in _TRANSLIT:
            out.append(_TRANSLIT[ch])
        else:
            base = unicodedata.normalize("NFKD", ch).encode("ascii", "ignore").decode("ascii")
            out.append(base or "?")
    return "".join(out)


def check_text_bytes(name: str, data: bytes, dialect: str, eols, xml_bom: bool = False) -> str:
    """"" when the bytes of a program file suit a controller that needs ASCII and one of the line ends `eols`
    (studio.progwrite.BYTE_RULES; plug-in posts' files, posts_compat.adapter), else the reason naming the file.
    xml_bom (plug-in posts): an XML file may start with the UTF-8 byte order mark before its declaration (the
    Staubli SRS files of staubli_s6 do); every other byte must still be ASCII."""
    name = Path(str(name)).name
    if xml_bom and data.startswith(b"\xef\xbb\xbf<?xml"):
        data = data[3:]
    if not data.isascii():
        k = next(i for i, b in enumerate(data) if b > 127)
        line = data.count(b"\n", 0, k) + 1
        return "{}: byte {} (line {}) is not ASCII; {} needs ASCII".format(name, k, line, dialect)
    bad = next((i for i, b in enumerate(data) if (b < 32 and b not in (9, 10, 13)) or b == 127), None)
    if bad is not None:      # round 8 (paged posts): VT, FF and other control bytes split lines for some readers
        return "{}: byte {} (line {}) is the control character 0x{:02x}; {} needs printable text, tabs and line " \
               "ends".format(name, bad, data.count(b"\n", 0, bad) + 1, data[bad], dialect)
    crlf = data.count(b"\r\n")
    lf, cr = data.count(b"\n") - crlf, data.count(b"\r") - crlf
    if cr:
        return "{}: a carriage return that does not end a line (CR alone or CR CR LF); {} needs {}".format(
            name, dialect, " or ".join(repr(e) for e in eols))
    if crlf and lf:
        return "{}: mixed line ends ({} LF, {} CR LF); {} needs one kind".format(name, lf, crlf, dialect)
    if crlf and "\r\n" not in eols:
        return "{}: CR LF line ends; {} needs LF".format(name, dialect)
    return ""


def check_program_name(name, dialect: str) -> None:
    """A program or module name must be ASCII (KRL DEF, RAPID MODULE, URScript def, the G-code program comment)."""
    if dialect in DIALECT_NAMES and not str(name).isascii():
        raise (GcodeError if dialect == "gcode" else ValueError)("not posted: program name '{}' must be ASCII for {}".format(name, DIALECT_NAMES[dialect]))


def ascii_program(text: str, dialect: str, warnings: Optional[List[str]] = None) -> str:
    """The posted text with comment and string text in ASCII (ascii_text). Non-ASCII outside a comment or a string is
    an identifier: ValueError naming it and its line. Each changed comment or string goes to `warnings`."""
    if dialect not in DIALECT_NAMES or text.isascii():
        return text
    starts, out, changed = _COMMENT_START[dialect], [], []
    for n, line in enumerate(text.split("\n"), start=1):
        if line.isascii():
            out.append(line)
            continue
        buf, state, seg = [], "code", []        # state: code, string, comment, paren (G-code "( ... )")

        def flush():
            if seg:
                s = "".join(seg)
                t = ascii_text(s)
                if t != s:
                    changed.append("'{}' as '{}'".format(s.strip(), t.strip()))
                buf.append(t)
                seg.clear()
        for ch in line:
            if state == "code":
                if ch in starts:
                    state = "paren" if ch == "(" else "comment"
                    buf.append(ch)
                elif ch == '"' and dialect != "gcode":
                    state = "string"
                    buf.append(ch)
                elif not ch.isascii():
                    raise ValueError("not posted: line {} of the {} program '{}' has '{}' outside a comment or a "
                                     "string; identifiers (names, tools, ports) must be ASCII".format(
                                         n, DIALECT_NAMES[dialect], line.strip()[:60], ch))
                else:
                    buf.append(ch)
            elif (state == "string" and ch == '"') or (state == "paren" and ch == ")"):
                flush()
                buf.append(ch)
                state = "code"
            else:
                seg.append(ch)
        flush()
        out.append("".join(buf))
    if warnings is not None:
        for c in dict.fromkeys(changed):
            warnings.append("comment written in ASCII for {}: {}".format(DIALECT_NAMES[dialect], c))
    return "\n".join(out)


def _uses_e1(recs: List[Rec]) -> bool:
    return "e1" in axes_used(recs)


def _e1(d) -> Optional[float]:
    v = d.get("e1")
    return None if v is None else float(v)


MOTION_KINDS = ("movej", "movel", "movec")

# The role of each external axis is declared, never inferred from the values (orchestrator ruling, positioner fix 5):
# the station (studio.program.station_axes: Station.axes, the positioner model, a turntable driven "e1") writes it on
# the start record as "axes": {"e1": role, "e2": role}; a caller posting records directly may pass the post option
# axes={...} (it must agree with the start record). E1: "turntable" or "positioner_tilt"; E2: "positioner_turn" or
# "extruder" (the printing extruder as a coordinated axis). A planned role (all but "extruder") is carried by every motion
# once the records use it; the extruder's E2 is written where the print moves carry it.
AXIS_ROLES = {"e1": ("turntable", "positioner_tilt"), "e2": ("positioner_turn", "extruder")}
PLANNED_ROLES = ("turntable", "positioner_tilt", "positioner_turn")


def axis_role_problems(axes, where: str = "axes") -> List[str]:
    """Reasons a declaration of external axis roles is not valid ([] = valid). `where` names the field in the reasons."""
    if axes is None:
        return []
    if not isinstance(axes, dict):
        return ["{} must be a mapping {{\"e1\": role, \"e2\": role}}, not {!r}".format(where, axes)]
    out = []
    for k, v in axes.items():
        if k not in AXIS_ROLES:
            out.append("{}.{}: unknown external axis (known: e1, e2)".format(where, k))
        elif v not in AXIS_ROLES[k]:
            out.append("{}.{} = {!r}: the role is one of {}".format(where, k, v, ", ".join(AXIS_ROLES[k])))
    if not out and (axes.get("e1") == "positioner_tilt") != (axes.get("e2") == "positioner_turn"):
        out.append("{}: a positioner declares both e1 \"positioner_tilt\" and e2 \"positioner_turn\" (got {})".format(
            where, axes))
    return out


def declared_axes(recs: List[Rec], options: Optional[Dict] = None) -> Dict[str, str]:
    """The external axis roles the records declare (their start record's "axes") and the post option axes={...}; {}
    when nothing is declared. Two declarations that differ, or an invalid one, raise ValueError naming the field."""
    decl = [("the start record's axes", r.data["axes"]) for r in recs
            if r.kind == "start" and r.data.get("axes") is not None]
    if options and options.get("axes") is not None:
        decl.append(("the post option axes", options["axes"]))
    for where, d in decl:
        bad = axis_role_problems(d, where)
        if bad:
            raise ValueError("not posted: " + "; ".join(bad))
    found = [dict(d) for _, d in decl]
    if any(d != found[0] for d in found[1:]):
        raise ValueError("not posted: the external axis roles differ: " + "; ".join(
            "{} {}".format(w, d) for w, d in decl))
    return found[0] if found else {}


def axes_used(recs: List[Rec]) -> tuple:
    """The external axes the records write a value for: a motion's end or via point (e1, e1_via, e2, e2_via), and E1
    for a table record driven "e1". Their meaning comes from declared_axes, never from this."""
    mot = [r for r in recs if r.kind in MOTION_KINDS]
    e1 = (any(r.data.get(k) is not None for r in mot for k in ("e1", "e1_via")) or
          any(r.kind == "table" and r.data.get("driven") == "e1" for r in recs))
    e2 = any(r.data.get(k) is not None for r in mot for k in ("e2", "e2_via"))
    return tuple(k for k, on in (("e1", e1), ("e2", e2)) if on)


def external_axis_problems(recs: List[Rec], axes: Optional[Dict[str, str]] = None) -> List[str]:
    """Reasons the records cannot be posted with their external axes. `axes`: the declared roles (None: declared_axes
    of the records). An axis the records write a value for with no declared role is refused, naming the field to fill
    (Station.axes.e1 / .e2), never guessed. Once the records use an axis with a planned role (turntable, positioner),
    every motion carries every declared planned axis, a movec also at its via point (e1_via, e2_via). A missing or
    non-numeric value is a reason, never filled with a default (no 0, no 9E9, no hold the planner did not plan)."""
    axes = declared_axes(recs) if axes is None else dict(axes)
    used = axes_used(recs)
    out = ["{} values are written, but no role is declared for {}: set Station.axes.{} (\"{}\"), or the start record's "
           "axes".format(a.upper(), a.upper(), a, "\" or \"".join(AXIS_ROLES[a])) for a in used if a not in axes]
    if out:
        return out
    planned = [a for a in ("e1", "e2") if axes.get(a) in PLANNED_ROLES]
    keys = planned if any(a in planned for a in used) else []
    mot = [(i, r) for i, r in enumerate(recs) if r.kind in MOTION_KINDS]
    for i, r in mot:
        for where, suf in [("", "")] + ([(" via point", "_via")] if r.kind == "movec" else []):
            for k in keys + [a for a in ("e1", "e2") if a not in keys and r.data.get(a + suf) is not None]:
                v = r.data.get(k + suf)
                if v is None:
                    out.append("record {}{} ({}): no {} written; the planned external axis value is needed, never a "
                               "default".format(i, where, r.kind, k.upper()))
                elif (not isinstance(v, (int, float, np.integer, np.floating)) or isinstance(v, (bool, np.bool_))
                      or not math.isfinite(float(v))):
                    out.append("record {}{} ({}): {} = {!r} is not a finite number of degrees".format(
                        i, where, r.kind, k.upper(), v))
    return out


def require_external_axes(recs: List[Rec], options: Optional[Dict] = None) -> None:
    """Raise ValueError with the reasons of external_axis_problems (none: nothing); the roles are declared_axes of the
    records and the post option axes."""
    bad = external_axis_problems(recs, declared_axes(recs, options))
    if bad:
        raise ValueError("not posted: the external axis values cannot be posted as planned:\n  " + "\n  ".join(bad[:8]) +
                         ("\n  ... {} more".format(len(bad) - 8) if len(bad) > 8 else ""))


def _ur_ops(ops, routines=()) -> List[str]:
    out = []
    for op in ops:
        k = op[0]
        if k == "do":
            out.append("  set_standard_digital_out({}, {})".format(int(op[1]), bool(op[2])))
        elif k == "ao":
            out.append("  set_standard_analog_out({}, {:.4f})".format(int(op[1]), float(op[2])))
        elif k == "wait_di":
            neg = "not " if op[2] else ""
            out += ["  while {}get_standard_digital_in({}):".format(neg, int(op[1])), "    sync()", "  end"]
        elif k == "register":
            fn = "write_output_float_register" if op[3] == "float" else "write_output_integer_register"
            out.append("  {}({}, {})".format(fn, op[1], op[2]))
        elif k == "call":               # round 8: declared routines only (_template_lines)
            out += ["  " + ln for ln in _template_lines(op[1], "urscript", routines)]
        elif k == "dwell":
            out.append("  sleep({:.3f})".format(_op_seconds(op[1])))
        elif k == "message":
            out.append('  popup("lithocam: {}", blocking=True)'.format(_text(op[1])))
        elif k == "comment":
            out.append("  # " + _text(op[1]))
        else:   # mcode, which validation keeps out of URScript definitions: refused, never a comment (claim C3)
            raise _op_not_posted(op, "URScript")
    return out


def _op_not_posted(op, writer: str) -> ValueError:
    return ValueError("not posted: the I/O action {} has no {} statement. The program is refused: no action is "
                      "written as a comment".format(" ".join(map(str, op)), writer))


TABLE_OPS = ("do", "ao", "wait_di", "register", "call", "dwell", "message", "comment")   # robot writers


def _table_ops(r: Rec, writer: str, index: int, allowed=TABLE_OPS, err=None) -> list:
    """The I/O actions of a table record driven by I/O, each one the writer can express, else the post is refused."""
    ops = r.data.get("ops") or []
    bad = [" ".join(map(str, op)) for op in ops if not op or op[0] not in allowed]
    if bad or not ops:
        raise (err or RecordNotPosted)(writer, index, r.kind, "turns the table by I/O, and {}".format(
            "the actions {} have no {} statement".format("; ".join(bad), writer) if bad else "it has no actions"))
    return ops


def _call_name(text) -> Optional[str]:
    """The routine a KRL call text names ("name()" or "name(1)"), None for anything else."""
    import re as _re
    m = _re.match(r"\s*([A-Za-z_]\w*)\s*\(", str(text))
    return m.group(1) if m else None


# ---------------------------------------------------------------- statement templates (gripper_call, cell I/O call)
# Round 7 (audit paged_round6_audit.md, finding 3: the denylist of round 6 kept leaking): every template line must
# match an ALLOWLIST: lithocam's own I/O form, a plain procedure call whose arguments are literals (numbers, TRUE,
# FALSE, a string without '"'), or a whole-line comment. Anything else refuses the post: control flow and compound
# statements, labels, statements joined with ';', late-bound calls (CallByVar, %"..."%), interrupts, waits, stops.
# Put such logic in a routine of the cell and call that.
_TPL_NUM = r"\d+(?:\.\d+)?"                                   # unsigned: lithocam never writes a signed wait
_TPL_LIT = r'(?:[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|TRUE|FALSE|"[^"]*")'
_TPL_ARGS = _TPL_LIT + r"(?:\s*,\s*" + _TPL_LIT + r")*"
_KRL_TEMPLATE = (re.compile(r"\$OUT\[\d+\]\s*=\s*(?:TRUE|FALSE)", re.I),
                 re.compile(r"\$ANOUT\[\d+\]\s*=\s*[-+]?" + _TPL_NUM, re.I),
                 re.compile(r"WAIT\s+FOR\s+\$IN\[\d+\]\s*==\s*(?:TRUE|FALSE)", re.I),
                 re.compile(r"WAIT\s+SEC\s+(?P<wait>" + _TPL_NUM + r")", re.I),
                 re.compile(r"(?P<call>[A-Za-z_]\w*)\s*\(\s*(?P<args>" + _TPL_ARGS + r")?\s*\)", re.I),
                 re.compile(r";.*"))
_RAPID_TEMPLATE = (re.compile(r"SetDO\s+[A-Za-z]\w*\s*,\s*[01]\s*;?", re.I),
                   re.compile(r"SetAO\s+[A-Za-z]\w*\s*,\s*[-+]?" + _TPL_NUM + r"\s*;?", re.I),
                   re.compile(r"WaitDI\s+[A-Za-z]\w*\s*,\s*[01]\s*;?", re.I),
                   re.compile(r"WaitTime\s+(?P<wait>" + _TPL_NUM + r")\s*;?", re.I),
                   re.compile(r"(?P<call>[A-Za-z]\w*)(?:\s+(?P<args>" + _TPL_ARGS + r"))?\s*;?", re.I),
                   re.compile(r"!.*"))
# control keywords and instructions a template call never names (case-insensitive; both languages ignore case)
_KRL_TEMPLATE_BANNED = re.compile(
    r"IF|THEN|ELSE|ENDIF|WHILE|ENDWHILE|FOR|TO|ENDFOR|LOOP|ENDLOOP|REPEAT|UNTIL|SWITCH|CASE|DEFAULT|ENDSWITCH|GOTO|"
    r"RETURN|HALT|EXIT|INTERRUPT|TRIGGER|BRAKE|RESUME|CONTINUE|WAIT|PULSE|ANOUT|ANIN|SIGNAL|DEF|DEFFCT|END|ENDFCT|"
    r"GLOBAL|DECL|PTP|LIN|CIRC|SPTP|SLIN|SCIRC|SPLINE|ENDSPLINE|PTP_REL|LIN_REL|CIRC_REL|"
    # round 9 (audit paged_round8_audit.md): system functions and the second-layer words of the read-back
    r"BAS|CWRITE|CREAD|COPEN|CCLOSE|SWRITE|SREAD|CAST_TO|CAST_FROM|MSG\w*|SET_\w+|GET_\w+", re.I)
_RAPID_TEMPLATE_BANNED = re.compile(
    r"IF|ELSEIF|ELSE|ENDIF|WHILE|ENDWHILE|FOR|ENDFOR|TEST|CASE|DEFAULT|ENDTEST|GOTO|RETURN|RAISE|RETRY|TRYNEXT|EXIT|"
    r"ExitCycle|Break|Stop|StopMove|StopMoveReset|StartMove|StartMoveRetry|CallByVar|CONNECT|"
    r"I(?:Delete|Disable|Enable|Signal\w*|Sleep|Timer|Watch|VarValue|Pers|Error|RMQMessage)|Wait\w*|Set|Reset|SetDO|"
    r"SetAO|SetGO|PulseDO|InvertDO|Search\w*|Move\w*|Trigg\w*|Load|StartLoad|UnLoad|EraseModule|PROC|ENDPROC|"
    r"MODULE|ENDMODULE|"
    # round 9 (audit paged_round8_audit.md): motion settings, pendant I/O, files, data and error built-ins
    r"ConfL|ConfJ|SpeedRefresh|WorldAccLim|PathAccLim|SingArea|CirPathMode|VelSet|AccSet|GripLoad|MechUnitLoad|"
    r"ActUnit|DeactUnit|SoftAct|SoftDeact|TuneServo|TuneReset|TPWrite|TPReadNum|TPReadFK|TPReadDnum|TPErase|TPShow|ErrWrite|ErrLog|WarmStart|ClearPath|PDisp\w*|"
    r"EOffs\w*|RemoveFile|RemoveDir|MakeDir|RenameFile|CopyFile|Open|Close|Rewind|Write|WriteBin|WriteAnyBin|WriteStrBin|WriteRawBytes|ReadNum|ReadStr|ReadBin|ReadAnyBin|"
    r"ReadRawBytes|ReadStrBin|ReadVar|WriteVar|SetDataVal|"
    r"GetDataVal|SetAllDataVal|SetSysData|GetSysData|SetStructDataVal|BookErrNo|SkipWarn|SystemStopAction|"
    r"SpyStart|SpyStop|ProcCall|UIMsgBox|UIShow|UINumEntry|UIAlphaEntry|UIListView|UINumTune", re.I)


# URScript (round 8, audit paged_round7_audit.md: the KRL list let powerdown and set_digital_out through): its
# keywords and the built-in families a template or call record never names (case-sensitive, as URScript is). The
# declared routine list is the first rule; this list is the second layer.
_UR_TEMPLATE = (re.compile(r"(?P<call>[A-Za-z_]\w*)\(\s*(?P<args>" + _TPL_ARGS.replace("TRUE|FALSE", "True|False") +
                           r")?\s*\)"),
                re.compile(r"#.*"))
_UR_BANNED = re.compile(
    r"def|end|if|elif|else|while|for|break|continue|return|thread|run|kill|join|global|local|halt|not|and|or|True|"
    r"False|sec|(?:set|get|end|enable|disable|socket|rpc|request|read|write|is|conveyor|encoder|path_offset|"
    r"tool_contact|interpreter)_\w*|force_mode\w*|freedrive_mode|teach_mode|powerdown|power_off|sleep|sync|popup|"
    r"textmsg|move[jlpc]?|servo[jc]\w*|speed[jl]|stop[jl]|protective_stop|position_deviation_warning|"
    r"zero_ftsensor|clear_interpreter|screw_driving\w*|rg_\w*_internal|"
    # round 9 (audit paged_round8_audit.md): fieldbus, RTDE, critical sections, counters
    r"modbus_\w+|rtde_\w+|enter_critical|exit_critical|reset_revolution_counter|to_num|to_str|str_\w+")


# ---------------------------------------------------------------- one line splitter (round 8)
# Program texts and templates are split one way everywhere: at LF, a CR right before it being part of the line end.
# Any other control character (all but tab) refuses: str.splitlines also splits at VT, FF, FS, GS, RS, NEL, LS and
# PS, so a line hidden behind one passed the template check and was read as a line by the read-back (audit round 7).
_CONTROL = re.compile("[\x00-\x08\x0b-\x1f\x7f\x85\u2028\u2029]")


def program_lines(text, what: str = "program") -> List[str]:
    """The lines of a program text or a template (see above); ValueError naming a control character."""
    out = []
    for k, ln in enumerate(str(text).split("\n"), start=1):
        if ln.endswith("\r"):
            ln = ln[:-1]
        m = _CONTROL.search(ln)
        if m:
            raise ValueError("line {} of the {} holds the control character {!r}: a program line holds no control "
                             "character but tab".format(k, what, m.group()))
        out.append(ln)
    return out


# ---------------------------------------------------------------- declared routines (round 8)
# A procedure call (a template line, a cell I/O call, a call record) may only name a routine of the cell's routine
# list: option `routines` or the cell I/O file's "routines", {name: [argument types]}, types "num", "bool",
# "string". There are no default names. KRL and RAPID names are not case sensitive, URScript names are.
ROUTINE_ARG_TYPES = ("num", "bool", "string")


def declared_routines(opt: Dict, io=None, dialect: str = "krl") -> Dict[str, Tuple[str, Tuple[str, ...]]]:
    """{key: (name, argument types)} of the routines the post may call (key: lower-case name for KRL and RAPID)."""
    # round 9 (audit paged_round8_audit.md): the option, when given, is the list (an empty mapping declares none and
    # does not fall back to the cell's); anything but a mapping refuses; every name follows the dialect's call rule
    # (identifier, length, no keyword or built-in); two names that fold to one (GRIP, grip in KRL or RAPID) refuse
    src = (getattr(io, "routines", None) or {}) if io is not None else {}
    if "routines" in opt and opt["routines"] is not None:
        src = opt["routines"]
    if not isinstance(src, dict):
        raise ValueError("routines must be a mapping {{name: [argument types]}} (types: num, bool, string), got "
                         "{!r}".format(src))
    out: Dict[str, Tuple[str, Tuple[str, ...]]] = {}
    for name, types in src.items():
        if not isinstance(name, str) or not name.isascii() or not name.isprintable():
            raise ValueError("routines: {!r} is not a routine name".format(name))
        why = _call_refusal(name, "", dialect, None)
        if why:
            raise ValueError("routines: " + why)
        if not isinstance(types, (list, tuple)) or any(t not in ROUTINE_ARG_TYPES for t in types):
            raise ValueError("routines: the argument types of {} must be a list of {} (got {!r})".format(
                name, ", ".join(ROUTINE_ARG_TYPES), types))
        key = _routine_key(name, dialect)
        if key in out:
            raise ValueError("routines: {} and {} are one name in {} (names are not case sensitive)".format(
                out[key][0], name, DIALECT_NAMES.get(dialect, dialect)))
        out[key] = (name, tuple(types))
    return out


def _routine_key(name: str, dialect: str) -> str:
    return name if dialect == "urscript" else name.lower()


def _split_args(text: str) -> List[str]:
    """The arguments of a call, split at commas outside "..." strings."""
    out, cur, q = [], [], False
    for ch in text:
        if ch == '"':
            q = not q
        if ch == "," and not q:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip() or out:
        out.append("".join(cur).strip())
    return out


def _arg_type(a: str) -> str:
    if a.startswith('"'):
        return "string"
    if a.upper() in ("TRUE", "FALSE"):
        return "bool"
    return "num"


def _call_refusal(name: str, args: str, dialect: str, routines) -> str:
    """"" when a call of `name` with the literal arguments `args` is allowed, else why not."""
    pat, cap, src = CALL_NAME_RULES.get(dialect, CALL_NAME_RULES["krl"])
    banned = {"rapid": _RAPID_TEMPLATE_BANNED, "urscript": _UR_BANNED}.get(dialect, _KRL_TEMPLATE_BANNED)
    if not re.fullmatch(pat, name):
        return "'{}' is not a routine name".format(name)
    if len(name) > cap:
        return "'{}': a called routine name has at most {} characters, this one {} ({})".format(name, cap, len(name),
                                                                                              src)
    if banned.fullmatch(name):
        return "'{}' is a control keyword, a compound statement or a built-in I/O, wait, interrupt, stop, motion " \
               "or power instruction".format(name)
    if routines is None:                 # the read-back's own rebuild of an already checked template
        return ""
    got = routines.get(_routine_key(name, dialect))
    if got is None:
        return "'{}' is not a routine of the cell's routine list (option routines or the cell I/O file's " \
               "\"routines\"; declared: {})".format(name, ", ".join(sorted(v[0] for v in routines.values())) or
                                               "none")
    types = tuple(_arg_type(a) for a in _split_args(args or ""))
    if types != got[1]:
        return "'{}' is declared with arguments ({}) and called with ({})".format(name, ", ".join(got[1]),
                                                                                ", ".join(types))
    return ""


def _template_lines(text, dialect: str, routines=()) -> List[str]:
    """The lines of a statement template (gripper_call, a cell I/O call), each checked against the allowlist above;
    ValueError naming the first line that is not lithocam's form. `routines` (declared_routines): a call names one
    of them with literal arguments of its declared types; None only for the read-back's rebuild of a template the
    writer checked. Lines are split by program_lines (no control character but tab)."""
    pats, banned = {"krl": (_KRL_TEMPLATE, _KRL_TEMPLATE_BANNED), "rapid": (_RAPID_TEMPLATE, _RAPID_TEMPLATE_BANNED),
                    "urscript": (_UR_TEMPLATE, _UR_BANNED)}[dialect]
    routines = {} if routines == () else routines
    out = []
    for ln in (x.strip() for x in program_lines(text, "template") if x.strip()):
        m = next((p.fullmatch(ln) for p in pats if p.fullmatch(ln)), None)
        why = "" if m else "not one of the allowed forms"
        if m and m.groupdict().get("call"):
            why = _call_refusal(m.group("call"), m.group("args") or "", dialect, routines)
        if m and m.groupdict().get("wait") and float(m.group("wait")) > WAIT_MAX_S:
            why = "a wait of more than {:g} s ({})".format(WAIT_MAX_S, WAIT_MAX_RULE)
        if why:
            raise ValueError(
                "the {} statement template line '{}' is a statement lithocam does not write in a template ({}): a "
                "template line is lithocam's own I/O form ({}), a call of a declared routine with literal arguments, or a "
                "comment; control flow and compound statements, labels and ';'-joined statements are refused: put "
                "them in a routine of the cell and call that".format(
                    DIALECT_NAMES.get(dialect, dialect), ln, why,
                    {"krl": "$OUT, $ANOUT, WAIT FOR $IN, WAIT SEC", "rapid": "SetDO, SetAO, WaitDI, WaitTime"}.get(dialect, "none in URScript")))
        out.append(ln)
    return out


def _krl_ops(ops, calls=None, c2: bool = False, routines=()) -> List[str]:
    out = []
    for op in ops:
        k = op[0]
        if k == "do":
            out.append("  $OUT[{}] = {}".format(int(op[1]), "TRUE" if op[2] else "FALSE"))
        elif k == "ao":
            if c2 and abs(float(op[2])) > KRL_C2_ANOUT + 1e-12:
                raise ValueError("$ANOUT[{}] = {:g} is outside -1.0 .. +1.0: on KR C2 an analog output value is a "
                                 "fraction of 10 V (KUKA System Software 5.5 Operating and Programming Instructions "
                                 "for System Integrators, section 10.8.2); give the cell I/O output as a fraction "
                                 "with full_scale_volts 10".format(int(op[1]), float(op[2])))
            out.append("  $ANOUT[{}] = {:.4f}".format(int(op[1]), float(op[2])))
        elif k == "wait_di":
            out.append("  WAIT FOR $IN[{}] == {}".format(int(op[1]), "TRUE" if op[2] else "FALSE"))
        elif k == "register":
            out.append("  {} = {}".format(op[1], op[2]))
        elif k == "call":
            # one program line per statement: a multi-line template (gripper_call) is split, so the page line count
            # of the split (and its limit) counts every line (a bundle page went over max_lines, 2026-12-06); every
            # line must be in the template allowlist (round 7, _template_lines)
            out += ["  " + ln for ln in _template_lines(op[1], "krl", routines)]
            if calls is not None and _call_name(op[1]):
                calls.add(_call_name(op[1]))
        elif k == "dwell":                      # + 0.0: -0.0 is written 0.000, never with a sign
            out.append("  WAIT SEC {:.3f}".format(_op_seconds(op[1])))
        elif k == "message":
            out += ["  ; " + _text(op[1]), "  HALT"]
        elif k == "comment":
            out.append("  ; " + _text(op[1]))
        else:   # claim C3: refused, never a comment
            raise _op_not_posted(op, "KRL")
    return out


def _rapid_sig(prefix: str, port) -> str:
    return str(port) if isinstance(port, str) else "{}_{}".format(prefix, int(port))


def _rapid_ops(ops, routines=()) -> List[str]:
    out = []
    for op in ops:
        k = op[0]
        if k == "do":
            out.append("    SetDO {}, {};".format(_rapid_sig("DO", op[1]), 1 if op[2] else 0))
        elif k == "ao":
            out.append("    SetAO {}, {:.4f};".format(_rapid_sig("AO", op[1]), float(op[2])))
        elif k == "wait_di":
            out.append("    WaitDI {}, {};".format(_rapid_sig("DI", op[1]), 1 if op[2] else 0))
        elif k == "register":
            out.append("    SetGO {}, {};".format(op[1], op[2]))
        elif k == "call":                       # one program line per statement (see _krl_ops)
            # every line is one simple statement ending in ';' (audit 2026-12-06: a multi-line template got ';' only
            # on its last line, a syntax error on the controller); every line must be in the template allowlist
            # (round 7, _template_lines: no compound statement, label, ';'-joined line or control keyword)
            for ln in _template_lines(op[1], "rapid", routines):
                out.append("    " + (ln if ln.endswith(";") or ln.startswith("!") else ln + ";"))
        elif k == "dwell":                      # + 0.0: -0.0 is written 0.000, never with a sign
            out.append("    WaitTime {:.3f};".format(_op_seconds(op[1])))
        elif k == "message":
            out += ['    TPWrite "{}";'.format(_text(op[1])[:80]), "    Stop;"]
        elif k == "comment":
            out.append("    ! " + _text(op[1]))
        else:   # claim C3: refused, never a comment
            raise _op_not_posted(op, "RAPID")
    return out


# ---------------------------------------------------------------- manual tool length (studio.toolchange)
TOOL_LENGTH_CODE = "TOOLCHANGE_LENGTH_OUT_OF_TOLERANCE"


def _tool_length(d: Dict):
    """(tool id, nominal stickout mm, tolerance mm, unit tool axis in the flange frame, nominal TCP xyz mm) of a
    tool_length record: the posted program asks for the measured stickout, stops while it differs from the nominal by
    more than the tolerance, and moves the TCP by (measured - nominal) along the axis."""
    T = np.asarray(d["tcp"], dtype=float)
    a = np.asarray(d.get("axis", (0.0, 0.0, 1.0)), dtype=float)
    a = a / np.linalg.norm(a)
    return str(d.get("id", "")), float(d["nominal_mm"]), float(d["tol_mm"]), a, T[:3, 3] * 1000


def _tool_length_text(tid: str, nom: float, tol: float) -> Tuple[str, str]:
    """(the prompt, the out-of-tolerance message), each at most 80 characters (RAPID TPReadNum, TPWrite)."""
    ask = "Tool {} stickout measured (mm)? nominal {:.2f}".format(tid, nom)[:80]
    bad = "{}: tool {} not {:.2f} +/- {:.2f} mm".format(TOOL_LENGTH_CODE, tid, nom, tol)[:80]
    return ask, bad


def _ur_tool_length(d: Dict) -> List[str]:
    tid, nom, tol, a, p = _tool_length(d)
    ask, bad = _tool_length_text(tid, nom, tol)
    T = np.asarray(d["tcp"], dtype=float)
    rv = ur_rotvec6(T[:3, :3])                       # F3: length <= pi after rounding
    xyz = ", ".join("{} + {} * lc_dl".format(ur_num6(p[k] / 1000), ur_num6(a[k])) for k in range(3))
    return ["  # tool {}: manual length entry; the measured stickout moves the TCP along the tool axis".format(tid),
            '  lc_len = request_float_from_operator("lithocam: {}")'.format(ask),
            "  while norm(lc_len - {:.3f}) > {:.3f}:".format(nom, tol),
            '    popup("lithocam: {}, measure again", blocking=True)'.format(bad),
            '    lc_len = request_float_from_operator("lithocam: {}")'.format(ask),
            "  end",
            "  lc_dl = (lc_len - {:.3f}) / 1000".format(nom),
            "  lc_tcp = p[{}, {}, {}, {}]".format(xyz, *map(ur_num6, rv)),
            "  set_tcp(lc_tcp)  # tool {} at its measured length".format(tid)]


def _krl_tool_length(d: Dict) -> List[str]:
    tid, nom, tol, a, p = _tool_length(d)
    _, bad = _tool_length_text(tid, nom, tol)
    return ["  ; tool {}: manual length entry. Measure the stickout, enter it in LC_LEN (mm) in the variable display "
            "(nominal {:.3f}), then Start".format(tid, nom),
            "  LC_LEN = 0.0",
            "  HALT",
            "  WHILE ABS(LC_LEN - {:.3f}) > {:.3f}".format(nom, tol),
            "    ; {}: measure again, enter LC_LEN, then Start".format(bad),
            "    HALT",
            "  ENDWHILE",
            "  LC_TCP = $TOOL",
            "  LC_TCP.X = {:.3f} + {:.6f} * (LC_LEN - {:.3f})".format(p[0], a[0], nom),
            "  LC_TCP.Y = {:.3f} + {:.6f} * (LC_LEN - {:.3f})".format(p[1], a[1], nom),
            "  LC_TCP.Z = {:.3f} + {:.6f} * (LC_LEN - {:.3f})".format(p[2], a[2], nom),
            "  $TOOL = LC_TCP  ; tool {} at its measured length".format(tid)]


KRL_TOOL_LENGTH_DECL = ["  DECL REAL LC_LEN", "  DECL FRAME LC_TCP"]


def _rapid_tool_length(d: Dict, tool: str) -> List[str]:
    tid, nom, tol, a, p = _tool_length(d)
    ask, bad = _tool_length_text(tid, nom, tol)
    xyz = ", ".join("{:.3f} + {:.6f} * lc_dl".format(p[k], a[k]) for k in range(3))
    return ["    ! tool {}: manual length entry; the measured stickout moves the TCP along the tool axis".format(tid),
            '    TPReadNum lc_len, "{}";'.format(ask),
            "    WHILE Abs(lc_len - {:.3f}) > {:.3f} DO".format(nom, tol),
            '      TPWrite "{}";'.format(bad),
            "      Stop;",
            '      TPReadNum lc_len, "{}";'.format(ask),
            "    ENDWHILE",
            "    lc_dl := lc_len - {:.3f};".format(nom),
            "    {}.tframe.trans := [{}];  ! tool {} at its measured length".format(tool, xyz, tid)]


RAPID_TOOL_LENGTH_DECL = ["  VAR num lc_len := 0;", "  VAR num lc_dl := 0;"]


# ---------------------------------------------------------------- record kinds a writer cannot express
class RecordNotPosted(ValueError):
    """Claim C3 (the posted program is the plan): a writer never drops a record, comments it out or downgrades it.
    A record it cannot write as motion or I/O refuses the post, naming the record kind and its place (`index` in
    the posted record stream, start record included)."""

    def __init__(self, writer: str, index: int, kind: str, why: str = ""):
        super().__init__("not posted: record {} ({}) {}. The {} program is refused: no record is dropped or written "
                         "as a comment".format(index, kind, why or "is not a record kind this writer posts", writer))
        self.writer, self.index, self.kind = writer, index, kind


def _gripper_call(r: Rec, opt: Dict, writer: str, index: int) -> str:
    """The cell's gripper statement for a gripper record (option gripper_call, with {width} and {force})."""
    if not opt.get("gripper_call"):
        raise RecordNotPosted(writer, index, r.kind, "needs the cell's gripper statement (option gripper_call, with "
                                                     "{width} and {force})")
    program_lines(opt["gripper_call"], "gripper_call")     # round 8: no control character but tab, before any strip
    return str(opt["gripper_call"]).format(width=r.data.get("width", 0), force=r.data.get("force", 0))


# ---------------------------------------------------------------- URScript: short movep steps
# URControl skips, without any message, a movep target that lies very close to the previous target (finding F1).
# Source: URSim e-Series 5.26.3 (UR10e) measurements of 2026-12-06, lithocam_office record
# qms/records/URSIM_UR10E_2026-12-06.md (runs 2 and 3): r = 0 movep targets 20 to 80 um from the previous target were
# skipped at 5, 10, 20 mm/s (60 um also at 20 mm/s; 10 and 40 um were reached in one sweep each, not reliably);
# every r = 0 movep target 90 um or more away was reached, at 5 to 50 mm/s. The e-Series Script Manual (SW 5.14,
# sections 13.1.22 to 13.1.24) states no minimum distance for movep or movel; it only says a blended move whose blend
# overlaps a neighbour's is skipped with an "Overlapping Blends" warning. Conservative side of the measurement: a
# movep target under 100 um from the previous target is at risk. movel to the same pose was reached at every step
# measured (2 um to 100 um), so the writer posts such a cut target as movel(p[...]) with r = 0.
UR_MOVEP_MIN_STEP_M = 100e-6
UR_MOVEP_MIN_STEP_SOURCE = ("URSim 5.26.3 UR10e measurement 2026-12-06 (record URSIM_UR10E_2026-12-06.md): movep "
                            "targets 20-80 um from the previous target skipped, 90 um and more reached; no minimum "
                            "documented in the e-Series Script Manual")
# The minimum per robot model (metres, source), each measured on URSim 5.26.3 with the UR10e's probe method (r = 0
# movep pairs on a straight line, a long leg then a short one; lithocam_office record qms/records/
# URSIM_UR20_UR30_2026-12-07.md, probe private/ursim_scratch/ur2030/probe_step.py). The cell's post options carry it
# (studio.program.POST_OPTIONS "movep_min_step_m"); ur_movep_min_step reads it; a model not listed uses
# UR_MOVEP_MIN_STEP_M (the UR10e's).
UR_MOVEP_MIN_STEP_BY_MODEL = {
    "ur10e": (UR_MOVEP_MIN_STEP_M, UR_MOVEP_MIN_STEP_SOURCE),
    "ur20": (120e-6, "URSim 5.26.3 UR20 measurement 2026-12-07 (record URSIM_UR20_UR30_2026-12-07.md): r = 0 movep "
                     "targets 60 to 90 um from the previous target skipped at 5 to 20 mm/s, 100 um skipped at 20 mm/s, "
                     "105 um and more reached at 5 to 20 mm/s; 120 um is the safe side"),
    "ur30": (120e-6, "URSim 5.26.3 UR30 measurement 2026-12-07 (record URSIM_UR20_UR30_2026-12-07.md): r = 0 movep "
                     "targets 60 to 100 um from the previous target skipped at 5 to 20 mm/s, 105 um and more reached; "
                     "120 um is the safe side"),
}
# The writer measures the step on the text it posts: a pose target's position exactly as written (pose_p, controller
# base, 6 decimals), so pose after pose needs no margin. Only after a joint target (movej, or a movel to joints) the
# controller's position is forward kinematics of the 6-decimal joints, which the writer cannot compute; there it adds
# UR_MOVEP_WRITE_MARGIN_M = the read-back's limit for FK of the planned joints against the planned pose
# (studio.program.READBACK_FK_MM, 10 um) + the 6-decimal joint rounding (6 joints x 0.5 urad x 1.3 m UR10e reach =
# 3.9 um), rounded up to 20 um for a TCP beyond the reach. A shortfall cannot let a short movep through: the
# read-back (ur_short_movep with forward kinematics) then refuses the post.
UR_MOVEP_WRITE_MARGIN_M = 20e-6


def _ur_posted_xyz(T, B_inv: np.ndarray) -> np.ndarray:
    """The position the URScript writer posts for the TCP pose T (pose_p: controller base, 6 decimals)."""
    p = (B_inv @ np.asarray(T, dtype=float))[:3, 3]
    return np.array([float("{:.6f}".format(v)) for v in p])


def ur_movep_min_step(opt: Optional[Dict] = None) -> float:
    """The movep minimum step of a post (metres): the post option movep_min_step_m (the cell's model value,
    UR_MOVEP_MIN_STEP_BY_MODEL), else UR_MOVEP_MIN_STEP_M."""
    v = (opt or {}).get("movep_min_step_m")
    return UR_MOVEP_MIN_STEP_M if v is None else float(v)


def _ur_stop_movel(recs: List[Rec], cut_motion: str, radii, short: set, stop: set, opt: Dict) -> set:
    """Post option stop_motion "movel" (finding F4, UR20): the cut records the writer would post as an r = 0 movep (a
    stop: blend radius 0, or a stop before a short step) are posted as movel to the pose instead. URSim 5.26.3 UR20,
    2026-12-07: an r = 0 movep stop after a blended movep and a turn of about 160 deg ended 3.9 to 10.2 um short of
    its target in 13 of 13 replays of the dome lines (with any next step, a movel next step, or none); posted as
    movel it was reached (0.0 um, 2 of 2)."""
    if cut_motion != "movep" or opt.get("stop_motion") != "movel":
        return set()
    out = set()
    for k, r in enumerate(recs):
        d = r.data
        if r.kind == "movel" and d.get("cut") and d.get("pose") is not None and k not in short:
            rr = float(d["r"]) if d.get("r") is not None else radii[k]
            if k in stop or rr == 0.0:
                out.add(k)
    return out


def _ur_short_cuts(recs: List[Rec], cut_motion: str, B_inv: Optional[np.ndarray] = None,
                   min_step: float = UR_MOVEP_MIN_STEP_M) -> Tuple[set, set]:
    """(cut records the URScript writer posts as movel to the pose, motion records before them that must stop
    exactly): every cut that would be a movep closer than `min_step` (ur_movep_min_step) to the previous motion's
    target, measured
    on the posted 6-decimal positions (after a joint target: on the planned pose + UR_MOVEP_WRITE_MARGIN_M), and every
    cut whose previous target is unknown: the first motion, after a target without a pose, after a tool or tool length
    record (a new TCP moves the previous target's TCP position)."""
    short, stop = set(), set()
    if cut_motion != "movep":
        return short, stop
    B_inv = np.eye(4) if B_inv is None else np.asarray(B_inv, dtype=float)
    prev_xyz, prev_exact, last = None, False, None
    runtime_tcp = False            # after a tool length entry the TCP is set at run time: joint targets' TCP unknown
    for k, r in enumerate(recs):
        if r.kind in ("tool", "tool_length"):
            prev_xyz, runtime_tcp = None, r.kind == "tool_length"
            continue
        if r.kind not in ("movej", "movel"):
            # a record that may move the robot or run cell code (call, gripper, table, process actions with cell
            # templates, anything not listed): the previous target is unknown; only these do not move it
            if r.kind not in _UR_STILL_KINDS:
                prev_xyz = None
            continue
        d = r.data
        if r.kind == "movel" and d.get("cut") and d.get("pose") is not None:      # posted as a pose target
            cur = _ur_posted_xyz(d["pose"], B_inv)
            margin = 0.0 if prev_exact else UR_MOVEP_WRITE_MARGIN_M
            if prev_xyz is None or float(np.linalg.norm(cur - prev_xyz)) < min_step + margin:
                short.add(k)
                if last is not None:
                    stop.add(last)
            prev_xyz, prev_exact = cur, True
        else:                                                                       # posted as joints
            prev_xyz = None if d.get("pose") is None or runtime_tcp else (
                B_inv @ np.asarray(d["pose"], dtype=float))[:3, 3]
            prev_exact = False
        last = k
    return short, stop


# records that never move the robot; the writer forgets the previous target after any other (io_wait is a while
# block: the read-back forgets the previous target at any control statement, so the writer does too)
_UR_STILL_KINDS = ("start", "end", "comment", "speed", "dwell", "io_set", "pause", "io_map")
_UR_MOTION_NAME = r"set_tcp|move\w*|servo\w*|speed[jl]|stop[jl]"
_UR_POSE_ARG = r"\s*(p?)\s*\[([^\]]*)\]"
_UR_CALL = r"\b([A-Za-z_]\w*)\s*\("
_UR_CONTROL = r"\b(if|elif|else|while|for|end|def|thread|return|break|continue)\b"
# URScript functions the lithocam writer emits that do not move the robot; any other call (a subroutine, a gripper
# or cell template) may, so the read-back forgets the previous target after it
UR_STILL_CALLS = frozenset(("set_standard_digital_out", "set_standard_analog_out", "get_standard_digital_in",
                            "write_output_float_register", "write_output_integer_register", "sync", "sleep",
                            "popup", "textmsg", "set_payload", "request_float_from_operator", "norm", "p"))


def _ur_args_end(rest: str) -> int:
    """Index in `rest` (the text after a call's opening parenthesis) of its closing parenthesis (len(rest) if none)."""
    depth = 0
    for i, ch in enumerate(rest):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            if depth == 0:
                return i
            depth -= 1
    return len(rest)


def _ur_nums(s: str) -> Optional[List[float]]:
    """The numbers of a literal list, None when an element is an expression or not finite (nan, inf)."""
    try:
        v = [float(x) for x in s.split(",")]
    except ValueError:
        return None
    return v if all(math.isfinite(x) for x in v) else None


def ur_short_movep(text: str, joint_xyz: Optional[Callable] = None, min_step: float = UR_MOVEP_MIN_STEP_M,
                   source: str = UR_MOVEP_MIN_STEP_SOURCE) -> List[str]:
    """Read-back of F1 on a URScript text: one line per movep statement whose target is closer than
    `min_step` (the robot model's, UR_MOVEP_MIN_STEP_BY_MODEL; `source` names its measurement; default the UR10e's
    UR_MOVEP_MIN_STEP_M) to the previous motion's target (URControl may skip it without a message), or whose distance
    cannot be read. Every statement of a line is read (string literals and comments removed); a movep is refused when
    its target is not a literal, its position cannot be computed (joints and no `joint_xyz`), or the previous target
    is unknown (first motion; after a non-literal target, an unknown motion statement or a non-literal set_tcp).
    The previous target: the p[...] of a pose move (the end pose of movec), or joint_xyz(q, tcp) for a joint move
    (the TCP position in the controller base for joints q under the TCP in force, 4x4 or None). A set_tcp moves the
    previous target's TCP position with the flange fixed: the distance is between TCP positions under the active TCP."""
    import re

    class _Unknown:                # one per non-literal set_tcp: two of them are two different, unknown TCPs
        pass

    out: List[str] = []
    tcp = None                     # None: no set_tcp yet (tool0); an _Unknown: a non-literal set_tcp
    prev = None                    # ("pose", T, tcp it was posted under) | ("joint", q) | None (unknown)

    def pose_of(v):
        return _frame(_rotvec_matrix(v[3:6]), v[:3])

    def xyz(target):
        if target is None:
            return None
        if target[0] == "pose":
            T, t0 = target[1], target[2]
            if t0 is tcp:          # posted under the TCP in force (also an unknown one: same TCP, same distances)
                return T[:3, 3]
            if isinstance(t0, _Unknown) or isinstance(tcp, _Unknown):
                return None
            # set_tcp since: the flange stays where the pose put it, the TCP point moves
            return (T @ np.linalg.inv(t0 if t0 is not None else np.eye(4)) @ (tcp if tcp is not None else np.eye(4))
                    )[:3, 3]
        if joint_xyz is None or isinstance(tcp, _Unknown):
            return None
        return np.asarray(joint_xyz(target[1], tcp), dtype=float)[:3]

    for ln, line in enumerate(text.splitlines(), 1):
        code = _ur_code(line)
        if code is None:
            out.append("line {}: unmatched quote: the line cannot be read".format(ln))
            prev = None
            continue
        code = re.sub(r"^\s*def\s+\w+\s*\([^)]*\)\s*:", "def ", code)   # statements after a def header still count
        ctl = [c.start() for c in re.finditer(_UR_CONTROL, code)]   # a branch, loop or block statement: from it on,
        calls = list(re.finditer(_UR_CALL, code))                   # what ran before is not known
        for ci, m in enumerate(calls):
            if any(p0 < m.start() for p0 in ctl):
                prev = None
                ctl = [p0 for p0 in ctl if p0 > m.start()]
            name, rest = m.group(1), code[m.end():]
            if not re.fullmatch(_UR_MOTION_NAME, name):
                if name not in UR_STILL_CALLS:      # a subroutine or cell template may move the robot
                    prev = None
                continue
            # a call inside the motion's own arguments runs before the motion
            inner = [c for c in calls[ci + 1:] if c.start() < m.end() + _ur_args_end(rest)]
            if inner:
                prev = None
                if name == "movep":
                    out.append("line {}: movep with a call in its arguments: the previous target is not known"
                               .format(ln))
                    continue
            if name == "set_tcp":
                a = re.match(r"\s*p\s*\[([^\]]*)\]", rest)
                v = _ur_nums(a.group(1)) if a else None
                tcp = pose_of(v) if v is not None and len(v) == 6 else _Unknown()
                continue
            if name == "movec":
                a = re.match(_UR_POSE_ARG + r"\s*," + _UR_POSE_ARG, rest)
                v = _ur_nums(a.group(4)) if a and a.group(3) else None
                prev = ("pose", pose_of(v), tcp) if v is not None and len(v) == 6 else None
                continue
            a = re.match(_UR_POSE_ARG, rest) if name in ("movej", "movel", "movep") else None
            cur = None
            v = _ur_nums(a.group(2)) if a else None
            if v is not None and len(v) == 6:
                cur = ("pose", pose_of(v), tcp) if a.group(1) else ("joint", v)
            if name == "movep":
                c, p = xyz(cur), xyz(prev)
                if cur is None:
                    out.append("line {}: movep target is not a literal: its distance cannot be read".format(ln))
                elif c is None:
                    out.append("line {}: movep target position cannot be computed (joints without forward "
                               "kinematics, or an unknown TCP)".format(ln))
                elif p is None:
                    out.append("line {}: movep with no readable previous target".format(ln))
                else:
                    dist = float(np.linalg.norm(c - p))
                    if dist < min_step:
                        out.append("line {}: movep target {:.1f} um from the previous target (minimum {:.0f} um: "
                                   "{})".format(ln, dist * 1e6, min_step * 1e6, source))
            prev = cur             # None for any other or non-literal motion: the next movep is refused
        if ctl:                    # a control statement after the last call (an `end` closing a branch)
            prev = None
    return out


# ---------------------------------------------------------------- URScript read-back grammar (audit round 4)
# A native URScript machine post is read back against lithocam's own line forms, every line, before the short-step
# and rotation-vector scans: the def wrapper, the statements _urscript and _ur_ops write with literal, finite numbers
# in lithocam's format, its two while blocks (an input wait, a tool length entry), comments and blank lines, and a
# cell call statement with literal arguments (a gripper template or a call record; the short-step read-back forgets
# the previous target after it). Anything else (if, elif, a while or def of other form, calls in arguments,
# variables, expressions, nan or inf) refuses the post.
_G_N = r"-?\d+(?:\.\d+)?"                                   # a finite decimal: no exponent, nan or inf
_G_U = r"\d+(?:\.\d+)?"                                     # unsigned (round 5: a, v, r, sleep, mass are never < 0)
_G_N6 = r"-?\d+\.\d{6}"
_G_V6 = r"\[" + _G_N6 + r"(?:, " + _G_N6 + r"){5}\]"
_G_P6 = r"p" + _G_V6
_G_S = r'"[^"\\\n]*"'                                       # a string without quotes or backslashes
_G_C = r"(?:\s+#.*)?"                                       # a trailing comment
_G_AVR = r", a=" + _G_U + r", v=" + _G_U + r", r=" + _G_U + r"\)"
_G_QNOTE = r"  # q " + _G_V6 + r".*"
_G_LIT = r"(?:" + _G_N + r"|True|False|" + _G_S + r")"
# round 5 (audit ursim_round4_audit.md): no movec (lithocam never writes one; an injected movec moved the previous
# target of the short-step scan and hid a 28 um movep); unsigned a, v, r, sleep and payload mass
UR_LINE_FORMS = [
    r"  movej\(" + _G_V6 + _G_AVR + _G_C,
    r"  movel\(" + _G_V6 + _G_AVR + _G_C,
    r"  movel\(" + _G_P6 + _G_AVR + _G_QNOTE,
    r"  movep\(" + _G_P6 + _G_AVR + _G_QNOTE,
    r"  set_tcp\(" + _G_P6 + r"\)" + _G_C,
    r"  set_payload\(" + _G_U + r"\)" + _G_C,
    r"  set_payload\(" + _G_U + r", \[" + _G_N6 + r", " + _G_N6 + r", " + _G_N6 + r"\]\)" + _G_C,
    r"  sleep\(" + _G_U + r"\)" + _G_C,
    r"  popup\(" + _G_S + r", blocking=True\)" + _G_C,
    r"  set_standard_digital_out\(\d+, (?:True|False)\)" + _G_C,
    r"  set_standard_analog_out\(\d+, " + _G_N + r"\)" + _G_C,
    r"  write_output_(?:float|integer)_register\(\d+, " + _G_N + r"\)" + _G_C,
    r"\s*#.*", r"\s*",
]
_UR_BLOCKS = {   # a first line and the exact lines that must follow it
    "io_wait": ([r"  while (?:not )?get_standard_digital_in\(\d+\):" + _G_C], [r"    sync\(\)", r"  end"]),
    "tool_length": ([r"  lc_len = request_float_from_operator\(" + _G_S + r"\)"],
                    [r"  while norm\(lc_len - " + _G_N + r"\) > " + _G_N + r":",
                     r"    popup\(" + _G_S + r", blocking=True\)",
                     r"    lc_len = request_float_from_operator\(" + _G_S + r"\)", r"  end",
                     r"  lc_dl = \(lc_len - " + _G_N + r"\) / 1000",
                     r"  lc_tcp = p\[" + ", ".join([_G_N6 + r" \+ " + _G_N6 + r" \* lc_dl"] * 3 + [_G_N6] * 3) + r"\]",
                     r"  set_tcp\(lc_tcp\)" + _G_C]),
}
# a cell call statement: a plain call with literal arguments (gripper template, cell I/O call, call record); its name
# must not be a motion, control keyword or URScript built-in (round 5: freedrive_mode(), powerdown(), halt(),
# set_standard_digital_out at column 0 passed): _ur_builtin. The read-back compares every call with the plan's calls.
_G_CALL = r"  (?P<name>[A-Za-z_]\w*)\((?:" + _G_LIT + r"(?:, ?" + _G_LIT + r")*)?\)" + _G_C


def _ur_builtin(name: str) -> bool:
    """True for a URScript motion, control keyword or built-in family a cell call statement never names."""
    return re.fullmatch(_UR_MOTION_NAME + r"|if|elif|else|while|for|def|thread|end|return", name) is not None or \
        _UR_BANNED.fullmatch(name) is not None


def ur_grammar(text: str) -> List[str]:
    """Lines of a URScript text that are not one of lithocam's own URScript line forms (UR_LINE_FORMS, the two while
    blocks, a cell call with literal arguments) inside one `def NAME():` ... `end` wrapper followed by `NAME()`; one
    line per problem, empty when every line is lithocam's. Numbers must be finite decimals, ASCII only (round 5: a
    Unicode digit matched \\d); a control character but tab refuses (program_lines)."""
    import re
    try:
        lines = program_lines(text)
    except ValueError as e:
        return [str(e)]
    if lines and lines[-1] == "":
        lines = lines[:-1]
    out: List[str] = []
    k = 0

    def full(p, s):
        return re.fullmatch(p, s, re.ASCII)

    def blank(s):
        return full(r"\s*(?:#.*)?", s) is not None
    while k < len(lines) and blank(lines[k]):
        k += 1
    m = full(r"def ([A-Za-z_]\w*)\(\):", lines[k]) if k < len(lines) else None
    if m is None:
        return ["line {}: not lithocam's program start `def NAME():`".format(k + 1)]
    name, k = m.group(1), k + 1
    while k < len(lines) and lines[k] != "end":
        s = lines[k]
        blk = next((b for b in _UR_BLOCKS.values() if full(b[0][0], s)), None)
        if blk is not None:
            for j, form in enumerate(blk[1], 1):
                if k + j >= len(lines) or full(form, lines[k + j]) is None:
                    out.append("line {}: not lithocam's block form (expected {})".format(k + j + 1, form))
                    break
            k += len(blk[1]) + 1
            continue
        c = None if any(full(f, s) for f in UR_LINE_FORMS) else full(_G_CALL, s)
        if c is not None and _ur_builtin(c.group("name")):
            out.append("line {}: a call of the URScript built-in or keyword {}: not a cell call".format(
                k + 1, c.group("name")))
        elif c is None and not any(full(f, s) for f in UR_LINE_FORMS):
            out.append("line {}: not one of lithocam's URScript line forms: {}".format(k + 1, s.strip()[:80]))
        k += 1
    if k >= len(lines):
        return out + ["no `end` closing `def {}():`".format(name)]
    rest = [s for s in lines[k + 1:] if not blank(s)]
    if rest != ["{}()".format(name)]:
        out.append("after `end`: expected only `{}()`".format(name))
    return out


# lithocam's plausibility bound of a URScript a= (rad/s2 or m/s2): a typing error guard, not a robot figure (the cell's
# own value comes from its data sheet, program.ur_accel); audit 2026-12-07 (merge audit S2): a= 0, 1e9 posted
UR_ACCEL_MAX = 100.0


def ur_accel_value(v, what: str) -> float:
    """A URScript a= value: a real number over 0 and at most UR_ACCEL_MAX; ValueError otherwise (never posted)."""
    import numbers
    ok = isinstance(v, numbers.Real) and not isinstance(v, bool)
    try:
        f = float(v) if ok else float("nan")
    except (OverflowError, ValueError):
        f = float("nan")
    if not (math.isfinite(f) and 0.0 < f <= UR_ACCEL_MAX):
        raise ValueError("{} = {!r} is not a URScript acceleration (a real number over 0 and at most {:g}; lithocam's "
                         "plausibility bound)".format(what, v, UR_ACCEL_MAX))
    return f


# ---------------------------------------------------------------- writers
def _urscript(recs: List[Rec], opt: Dict) -> str:
    name = "lithocam"
    out: List[str] = []
    acc_j, acc_l = opt.get("joint_accel", 1.0), opt.get("linear_accel", 0.5)
    ur_accel_value(acc_j, "joint_accel")
    ur_accel_value(acc_l, "linear_accel")
    vj = opt.get("joint_speed_max", 1.0) * 0.5      # rad/s
    vl = 0.1                                        # m/s
    blend = blend_mm(opt, "urscript") / 1000.0       # URScript blend radii are metres
    fmt = lambda q: "[" + ", ".join(ur_num6(v) for v in q) + "]"   # noqa: E731  (never -0.000000)
    B_inv = np.linalg.inv(np.asarray(opt.get("base_frame", np.eye(4)), dtype=float))
    cut_motion = opt.get("cut_motion", "movel")
    radii = blend_radii(recs, blend)
    min_step = ur_movep_min_step(opt)
    short, stop = _ur_short_cuts(recs, cut_motion, B_inv, min_step)     # F1: cut targets movep would skip
    stop_ml = _ur_stop_movel(recs, cut_motion, radii, short, stop, opt)  # F4: r = 0 cut stops posted as movel
    proc, note = _process(recs, opt, "urscript")
    routines = declared_routines(opt, proc.io, "urscript")
    if _uses_e1(recs):
        raise ValueError("URScript has no external axis: these records drive the turntable as E1. A UR cell turns "
                         "the table by the operator (table driven 'operator') or by a PLC through I/O ('io').")
    if "e2" in axes_used(recs):
        raise ValueError("URScript has no external axis: these records carry E2 values, which URScript cannot write "
                         "(never dropped). Use a controller with external axes (krl, rapid)")

    def pose_p(T):     # F3: rotation vector of length <= pi after rounding (ur_rotvec6)
        return ur_p(B_inv @ np.asarray(T, dtype=float))

    for k, r in enumerate(recs):
        d = r.data
        if r.kind == "start":
            name = str(d.get("name", name))
            out.append("def {}():".format(name))
            out += _ur_ops(_start_ops(proc, note), routines)
        elif r.kind == "end":
            out += _ur_ops(_end_ops(proc, opt), routines)
            out += ["end", "{}()".format(name)]
        elif r.kind in PROCESS_KINDS:
            out += _ur_ops(proc.ops(r.kind, d), routines)
        elif r.kind == "dwell":
            out.append("  sleep({:.3f})".format(float(d.get("seconds", 0.0))))
        elif r.kind == "comment":
            out.append("  # " + str(d.get("text", "")).replace("\n", " "))
        elif r.kind == "tool":
            T = np.asarray(d["tcp"], dtype=float)
            out.append("  set_tcp({})  # tool {}".format(ur_p(T), d.get("id", "")))
            m, cog, _ = payload(d)
            if m is not None and cog is not None:
                out.append("  set_payload({:.3f}, [{}, {}, {}])".format(m, *[ur_num6(c / 1000) for c in cog]))
            elif m is not None:
                out.append("  set_payload({:.3f})  # centre of gravity unknown: set it in the installation".format(m))
            else:
                out.append("  # payload not set: enter the spindle and cutter mass before running")
        elif r.kind == "tool_length":
            out += _ur_tool_length(d)
        elif r.kind == "speed":
            if d.get("linear"):
                vl = float(d["linear"]) / 1000
            if d.get("joint"):
                vj = opt.get("joint_speed_max", 1.0) * float(d["joint"])
        elif r.kind == "movej":
            v = opt.get("joint_speed_max", 1.0) * float(d["vj"]) if d.get("vj") else vj
            rr = 0.0 if k in stop else float(d["r"]) if d.get("r") is not None else radii[k]
            out.append("  movej({}, a={}, v={:.4f}, r={:.4f})".format(fmt(d["q"]), acc_j, v, rr))
        elif r.kind == "movel":
            v = float(d["v"]) / 1000 if d.get("v") else vl          # record speed in mm/s
            rr = 0.0 if k in stop or k in short else float(d["r"]) if d.get("r") is not None else radii[k]
            if k in short:   # a short cut step: movel to the pose, stop exactly (movep would skip it, F1)
                out.append("  movel({}, a={}, v={:.4f}, r={:.4f})  # q {}  short step: movel (movep minimum "
                           "{:.0f} um)".format(pose_p(d["pose"]), acc_l, v, rr, fmt(d["q"]), min_step * 1e6))
            elif k in stop_ml:   # an r = 0 cut stop: movel to the pose (movep may end short of it, F4)
                out.append("  movel({}, a={}, v={:.4f}, r=0.0000)  # q {}  stop: movel".format(
                    pose_p(d["pose"]), acc_l, v, fmt(d["q"])))
            elif cut_motion == "movep" and d.get("cut") and d.get("pose") is not None:
                # constant tool speed through the cut; target pose in the controller base frame
                out.append("  movep({}, a={}, v={:.4f}, r={:.4f})  # q {}".format(pose_p(d["pose"]), acc_l, v,
                                                                               rr, fmt(d["q"])))
            else:   # joint target: linear in tool space, ends in the verified configuration
                out.append("  movel({}, a={}, v={:.4f}, r={:.4f})".format(fmt(d["q"]), acc_l, v, rr))
        elif r.kind == "pause":
            s = float(d.get("seconds", -1))
            if s < 0 and d.get("text"):                      # an operator stop with its instruction
                out += _ur_ops([("message", d["text"])])
            else:
                out.append("  sleep({:.3f})".format(s) if s >= 0 else '  popup("lithocam: paused, press Continue", '
                                                                           'blocking=True)')
        elif r.kind == "io_set":
            out.append("  set_standard_digital_out({}, {})".format(int(d["port"]), bool(d.get("value", True))))
        elif r.kind == "io_wait":
            neg = "not " if d.get("value", True) else ""   # wait while the input differs from the wanted value
            out += ["  while {}get_standard_digital_in({}):".format(neg, int(d["port"])), "    sync()", "  end"]
        elif r.kind == "table" and d.get("driven") == "io":   # a PLC turns it: request, wait for in position
            out += _ur_ops(_table_ops(r, "URScript", k), routines)
        elif r.kind == "table":   # the UR has no table axis: the operator (or a PLC) turns it
            out.append('  popup("lithocam: turn the table to {:.1f} deg, then Continue", blocking=True)'.format(
                float(d.get("deg", 0.0))))
        elif r.kind == "gripper":
            out += ["  " + ln for ln in _template_lines(_gripper_call(r, opt, "URScript", k), "urscript", routines)]
        elif r.kind == "call":
            out.append("  {}()".format(d.get("name", "")))
        elif r.kind == "io_map":           # the cell I/O definition, read by _process
            pass
        else:
            raise RecordNotPosted("URScript", k, r.kind)
    # a tool without a known payload: URScript posts it for the machine (ruling D10, pending the owner), and the header
    # and the warnings say so in plain words (wiresaw fixes 8, finding 5)
    note_ = payload_unverified(recs)
    if note_:
        at = next((i + 1 for i, ln in enumerate(out) if ln.startswith("def ")), 0)
        out.insert(at, "  # WARNING: " + note_)
        if isinstance(opt.get("warnings"), list) and ("WARNING: " + note_) not in opt["warnings"]:
            opt["warnings"].append("WARNING: " + note_)
    return "\n".join(_UR_NEG_ZERO.sub("", ln) for ln in out) + "\n"   # no -0.0 in any posted field


_UR_NEG_ZERO = __import__("re").compile(r"(?<![\w.])-(?=0(?:\.0+)?(?![\d.]))")


def _krl_vel_pct(frac: float, what: str) -> int:
    """$VEL_AXIS (whole percent of each axis's top speed) for a fraction: rounded down, so the posted speed never
    exceeds the fraction (until 2026-12-05 it was rounded to nearest and raised to 1: 25.6 % posted 26, 0.4 % posted 1).
    A fraction under 1 % has no $VEL_AXIS value at or below it: refused (ValueError)."""
    pct = int(math.floor(float(frac) * 100.0 + 1e-9))
    if pct < 1:
        raise ValueError("{} {:.2f} % is below 1 %, the least $VEL_AXIS value (whole percent): KRL cannot post it at or "
                         "below the limit".format(what, 100.0 * float(frac)))
    return min(100, pct)


PAYLOAD_UNVERIFIED = ("payload not entered: the controller's payload setting is unverified (tool(s) {}): the program "
                      "sets no payload for them and the robot runs with the payload the controller holds. Enter the "
                      "mass (Station.wire_load, the spindle mass) or set and check the payload in the installation "
                      "before running (ruling D10)")


def payload_unverified(recs: Sequence[Rec]) -> str:
    """PAYLOAD_UNVERIFIED for the tool records whose payload mass is not known (payload()), each with the reason
    the load data gave (mass_text: a corrupt tool library mass was hidden, wiresaw fixes 9, finding 6); "" when
    every tool's mass is known. The URScript writer, the plug-in posts and Session.export_simulation use it."""
    unknown: List[str] = []
    for r in recs:
        if r.kind == "tool" and payload(r.data)[0] is None:
            tid = str(r.data.get("id", ""))
            why = str(r.data.get("mass_text") or "").replace("\n", " ")
            item = "{} ({})".format(tid, why) if why else tid
            if item not in unknown:
                unknown.append(item)
        elif r.kind == "comment" and r.data.get(PAYLOAD_UNKNOWN) and str(r.data[PAYLOAD_UNKNOWN]) not in unknown:
            unknown.append(str(r.data[PAYLOAD_UNKNOWN]))
    return PAYLOAD_UNVERIFIED.format(", ".join(unknown)) if unknown else ""


# the key of a comment record that is a payload or load diagram header line (studio.program.gate_records): a split
# KRL or RAPID program carries those lines on its main program and on every part (wiresaw fixes 10, finding 4)
LOAD_HEADER = "load_header"

# the key of a comment record that states a mounted load not known for the motions before the first tool record
# (studio.program.load_check; wiresaw fixes 11): the KRL and RAPID writers refuse it unless allow_unknown_payload, as
# a tool record of unknown mass (ruling D10); the value names the load and the reason
PAYLOAD_UNKNOWN = "payload_unknown"
MOUNTED_UNKNOWN = ("PLACEHOLDER: payload of {} not known: the program sets no load data for these motions; set the "
                   "load data on the controller before running (ruling D10)")


def _mounted_unknown_gate(d: Dict, opt: Dict, dialect: str) -> None:
    """A PAYLOAD_UNKNOWN comment record: refused (ValueError) unless allow_unknown_payload; then the warning."""
    if not d.get(PAYLOAD_UNKNOWN):
        return
    if not opt.get("allow_unknown_payload"):
        raise ValueError("the mounted payload {} is not known, and the {} program runs with it. Enter the mass (the "
                         "spindle preset, the end-effector file, Station.wire_load), or pass "
                         "allow_unknown_payload=True to post a PLACEHOLDER to set on the controller".format(
                             d[PAYLOAD_UNKNOWN], dialect.upper()))
    w = "WARNING: " + str(d.get("text", ""))
    if isinstance(opt.get("warnings"), list) and w not in opt["warnings"]:
        opt["warnings"].append(w)


def _placeholder_payload_lines(lines: Sequence[str], prefix: str) -> List[str]:
    """The writer's PLACEHOLDER payload notes among `lines`, with the part's comment prefix, for every file of a
    split program (a paged post kept them on one file: wiresaw fixes 11)."""
    out: List[str] = []
    for ln in lines:
        t = ln.strip()
        for c in (";", "!"):
            if t.startswith((c + " PLACEHOLDER: payload of tool", c + " PLACEHOLDER: centre of gravity of tool")):
                s = prefix + t[2:]
                if s not in out:
                    out.append(s)
    return out


def load_header_lines(recs: Sequence[Rec]) -> List[str]:
    """The texts of the comment records marked LOAD_HEADER, or starting "load diagram", in record order, once each."""
    out: List[str] = []
    for r in recs:
        if r.kind == "comment":
            t = str(r.data.get("text", "")).replace("\n", " ")
            if (r.data.get(LOAD_HEADER) or t.startswith("load diagram")) and t not in out:
                out.append(t)
    return out


def _krl(recs: List[Rec], opt: Dict) -> str:
    return _one_file(_krl_files(recs, opt), "krl", opt)


def _krl_files(recs: List[Rec], opt: Dict) -> List[str]:
    out: List[str] = []
    body0 = [None]                                   # first line after the start block (where a split may begin)
    deg = lambda q: ", ".join("A{} {:.4f}".format(i + 1, math.degrees(float(v))) for i, v in enumerate(q))  # noqa
    blend = blend_mm(opt, "krl")                     # $APO.CDIS (mm) of LIN moves without their own radius
    cptp = krl_cptp(opt)                             # (percent, source) or None: PTP moves stop exactly
    approx = " C_PTP" if cptp is not None else ""
    cur_cp = [None]
    cur_apo = [blend if blend > 0 else None]         # $APO.CDIS in force (mm)
    proc, note = _process(recs, opt, "krl")
    routines = declared_routines(opt, proc.io, "krl")
    gen = krl_generation(opt)
    c2 = gen == "KR C2"
    axis_tag = "" if c2 else "AXIS: "      # the open KR C2 post writes PTP {A1 ..}, the KR C4 post PTP {AXIS: A1 ..}
    calls: set = set()                     # routines the program calls (EXT declarations for KR C2)
    decl_at = [None]                       # index in `out` where the EXT lines of called routines go (KR C2)
    first_motion = [None]                  # KR C2: the first motion must be a complete PTP (KSS 5.5 manual, 7.3)
    e1 = _uses_e1(recs)
    ext = lambda d: (", E1 {:.4f}".format(_e1(d)) if _e1(d) is not None else "") + (   # noqa: E731
        ", E2 {:.4f}".format(float(d["e2"])) if d.get("e2") is not None else "")   # E2: printing extruder axis
    for ri, r in enumerate(recs):
        d = r.data
        if r.kind == "start":
            krl_check_name(d.get("name", "lithocam"), "program", gen)
            if not re.fullmatch(r"[A-Za-z_$][\w$]*", str(d.get("name", "lithocam")), re.A):   # round 8, any generation
                raise ValueError("the KRL program name {!r} is not an identifier (letters, digits, _ and $, not "
                                 "starting with a digit; no space or line end): rename the program".format(
                                     d.get("name", "lithocam")))
            out += ["&ACCESS RVP", "DEF {}()".format(d.get("name", "lithocam"))]
            if any(x.kind == "tool_length" for x in recs):   # the manual length entry's variables
                out += KRL_TOOL_LENGTH_DECL
            out += _krl_generation_lines(gen)
            if c2:                         # the open KR C2 post declares BAS (and every called routine) with EXT
                decl_at[0] = len(out)
                out.append("  " + KRL_C2_EXT_BAS)
            out += ["  ;FOLD INI", "  BAS(#INITMOV, 0)", "  ;ENDFOLD",
                    "  $BASE = {X 0, Y 0, Z 0, A 0, B 0, C 0}  ; LIN targets are in the robot root frame"]
            if e1:
                out += ["  ; E1 = turntable angle (deg) about +z of the work frame, 0 = the part as loaded; it moves in",
                        "  ; the same PTP/LIN as the arm. PLACEHOLDER: the external axis ($EX_AX_NUM, $ETx machine",
                        "  ; data, E1 zero and direction) is cell configuration, set for your cell; LIN targets stay",
                        "  ; in the robot root frame ($BASE not coupled to the table), sampled densely by lithocam"]
            if cptp is not None:
                out.append("  $APO.CPTP = {}  ; percent, source: {}".format(cptp[0], _text(cptp[1])))
            if blend > 0:
                out.append("  $APO.CDIS = {:.2f}".format(blend))
            out += _krl_ops(_start_ops(proc, note), calls, c2, routines)
            body0[0] = len(out)
        elif r.kind == "end":
            out += _krl_ops(_end_ops(proc, opt), calls, c2, routines)
            out.append("END")
        elif r.kind in PROCESS_KINDS:
            out += _krl_ops(proc.ops(r.kind, d), calls, c2, routines)
        elif r.kind == "dwell":
            out.append("  WAIT SEC {:.3f}".format(float(d.get("seconds", 0.0))))
        elif r.kind == "comment":
            _mounted_unknown_gate(d, opt, "krl")
            out.append("  ; " + str(d.get("text", "")).replace("\n", " "))
        elif r.kind == "tool":
            T = np.asarray(d["tcp"], dtype=float)
            a, b, c = zyx_deg(T[:3, :3])
            x, y, z = T[:3, 3] * 1000
            out.append("  $TOOL = {{X {:.3f}, Y {:.3f}, Z {:.3f}, A {:.4f}, B {:.4f}, C {:.4f}}}  ; tool {}".format(
                x, y, z, a, b, c, d.get("id", "")))
            m, notes = _payload_gate(d, opt, "krl")
            if m is not None:                          # load data: mass, centre of gravity (mm), inertia (kg m2)
                _, cog, J = payload(d)
                cx, cy, cz = cog or (0.0, 0.0, 0.0)
                jx, jy, jz = J or (0.0, 0.0, 0.0)
                out.append("  $LOAD = {{M {:.3f}, CM {{X {:.3f}, Y {:.3f}, Z {:.3f}, A 0, B 0, C 0}}, J {{X {:.4f}, "
                           "Y {:.4f}, Z {:.4f}}}}}".format(m, cx, cy, cz, jx, jy, jz))
            out += ["  ; " + n for n in notes]
        elif r.kind == "tool_length":
            out += _krl_tool_length(d)
        elif r.kind == "speed":
            if d.get("joint"):
                pct = _krl_vel_pct(float(d["joint"]), "the speed record's joint speed")
                out += ["  $VEL_AXIS[{}] = {}".format(i, pct) for i in range(1, 7)]
            if d.get("linear"):
                out.append("  $VEL.CP = {:.4f}".format(float(d["linear"]) / 1000))
                cur_cp[0] = float(d["linear"]) / 1000
        elif r.kind == "movel" and d.get("pose") is not None:
            # straight line in Cartesian space. KRL evaluates Status and Turn only for PTP; a LIN keeps the
            # configuration of its start point, which a PTP to verified joints set. Pose: TCP in the robot root.
            T = np.asarray(d["pose"], dtype=float)
            a, b, c = zyx_deg(T[:3, :3])
            x, y, z = T[:3, 3] * 1000
            if d.get("v"):
                v = float(d["v"]) / 1000
                if v != cur_cp[0]:
                    out.append("  $VEL.CP = {:.4f}".format(v))
                    cur_cp[0] = v
            # approximate positioning: a record's own radius ("r", m) gives C_DIS with $APO.CDIS = r (mm); r = 0 is
            # an exact stop; without "r" the program-wide blend option as before
            if d.get("r") is not None:
                dist = _approx_mm(d["r"])
            else:
                dist = blend
            cdis = ""
            if dist > 0:
                if cur_apo[0] is None or abs(dist - cur_apo[0]) > 1e-9:
                    out.append("  $APO.CDIS = {:.2f}".format(dist))
                    cur_apo[0] = dist
                cdis = " C_DIS"
            if c2 and first_motion[0] is None:
                raise ValueError("the first motion of a KR C2 program is a LIN: KR C2 needs a complete PTP (AXIS, "
                                 "E6AXIS, POS or E6POS) as the first motion instruction (KUKA System Software 5.5 "
                                 "Operating and Programming Instructions for System Integrators, section 7.3); start "
                                 "the program with a joint move")
            first_motion[0] = "LIN"
            out.append("  LIN {{X {:.3f}, Y {:.3f}, Z {:.3f}, A {:.4f}, B {:.4f}, C {:.4f}{}}}{}  ; q [{}]".format(
                x, y, z, a, b, c, ext(d), cdis, ", ".join("{:.6f}".format(float(v)) for v in d["q"])))
        elif r.kind == "movel":     # claim C3: never downgraded to a joint move (PTP takes another path)
            raise RecordNotPosted("KRL", ri, r.kind, "is a linear move without a TCP pose; a joint move would take another path. Give the record its pose")
        elif r.kind == "movej":   # joint targets: the verified configuration
            if d.get("vj"):
                pct = _krl_vel_pct(float(d["vj"]), "the link speed")
                out += ["  $VEL_AXIS[{}] = {}".format(i, pct) for i in range(1, 7)]
            first_motion[0] = first_motion[0] or "PTP"
            # round 5 (ur-semantic): the plan's exact stop (r = 0) is never approximated (C_PTP passed it by)
            apx = "" if d.get("r") is not None and float(d["r"]) <= 0 else approx
            if _e1(d) is not None or d.get("e2") is not None:   # E2 alone (the extruder) is written too, never dropped
                out.append("  PTP {{E6AXIS: {}{}}}{}".format(deg(d["q"]), ext(d), apx))
            else:
                out.append("  PTP {{{}{}}}{}".format(axis_tag, deg(d["q"]), apx))
        elif r.kind == "pause":
            s = float(d.get("seconds", -1))
            if s < 0 and d.get("text"):
                out += _krl_ops([("message", d["text"])])
            else:
                out.append("  WAIT SEC {:.3f}".format(s) if s >= 0 else "  HALT")
        elif r.kind == "io_set":
            out.append("  $OUT[{}] = {}".format(int(d["port"]), "TRUE" if d.get("value", True) else "FALSE"))
        elif r.kind == "io_wait":
            out.append("  WAIT FOR $IN[{}] == {}".format(int(d["port"]), "TRUE" if d.get("value", True) else "FALSE"))
        elif r.kind == "table" and d.get("driven") == "e1":
            out.append("  ; turntable E1 to {:.3f} deg with the next motion (coordinated, no stop)".format(
                float(d.get("deg", 0.0))))
        elif r.kind == "table" and d.get("driven") == "io":
            out += _krl_ops(_table_ops(r, "KRL", ri), calls, c2, routines)
        elif r.kind == "table":
            out.append("  ; turntable to {:.3f} deg (external axis E1 once the cell defines it)".format(
                float(d.get("deg", 0.0))))
            out.append("  HALT")
        elif r.kind == "gripper":
            out += _krl_ops([("call", _gripper_call(r, opt, "KRL", ri).strip())], calls, c2, routines)
        elif r.kind == "call":
            out.append("  {}()".format(d.get("name", "")))
            if _call_name(str(d.get("name", "")) + "("):
                calls.add(str(d.get("name", "")))
        elif r.kind == "io_map":           # the cell I/O definition, read by _process
            pass
        else:
            raise RecordNotPosted("KRL", ri, r.kind)
    for n in sorted(calls):
        krl_check_name(n, "called routine", gen)
    if c2 and cptp is not None:
        _krl_c2_ptp_cp(out)
    limit, nbytes = max_lines(opt, "krl"), max_bytes(opt)

    def called_in(lines):                  # the called routines a block of lines calls
        return {n for n in calls if any(ln.startswith("  " + n + "(") for ln in lines)}

    def ext_block(names):                  # KR C2: the open post declares every called routine with EXT
        if not c2 or not names:
            return []
        return ["  ; External program calls:"] + ["  EXT {}()".format(n) for n in sorted(names)]

    def declared(lines, names):            # `lines` with the EXT block of `names` after the EXT BAS declaration
        blk = ext_block(names)
        return lines if not blk or decl_at[0] is None else lines[:decl_at[0]] + blk + lines[decl_at[0]:]

    whole = declared(out, called_in(out))
    if (limit is None and nbytes is None) or not _too_big(whole, limit, nbytes) or body0[0] is None or not out \
            or out[-1] != "END":
        return ["\n".join(whole) + "\n"]
    limit = limit if limit is not None else max(len(whole), 20)
    name = _krl_name(out)
    head, body = out[:body0[0]], out[body0[0]:-1]
    part_gen = "  ; part of program {}, posted for KUKA controller generation {}{}".format(
        name, gen, "; the header of {} lists what is unverified for KR C2".format(name) if c2 else "") if gen else None
    hdr = header_block(out, "krl")         # round 9: the plan's header comment block goes on the wrapper and every page
    loadh = ["  ; " + t for t in load_header_lines(recs)]          # on the main program and every part (finding 4)
    loadh += [ln for ln in _placeholder_payload_lines(out, "  ; ") if ln not in loadh]
    extra = ([part_gen] if part_gen else []) + ext_block(calls) + loadh   # lines a part adds to its wrapper (bound)
    extra += ["  " + h for h in hdr]
    if any(x.kind == "tool_length" for x in recs):                   # a part with a length entry declares its variables
        extra += KRL_TOOL_LENGTH_DECL
    rl, rb = _bundle_reserve(opt)
    nb = None if nbytes is None else nbytes - sum(len(ln.encode("utf-8")) + 1 for ln in extra) - rb
    chunks = _split_body(body, _krl_stop, limit - 3 - len(extra) - rl, "krl", limit, nb)
    parts = part_names(opt, name, len(chunks))
    for p in parts:
        krl_check_name(p, "part", gen)
    # the main program's header and load lines, each once (merge fix 2026-12-07: a load line the head or the header
    # block already holds was written twice on the main program)
    hmiss = _header_missing(hdr, head, "  ", "krl")
    have = {ln.strip() for ln in head} | {ln.strip() for ln in hmiss}
    main = head + [ln for ln in loadh if ln.strip() not in have] + [
        "  ; program split into {} parts of at most {} lines ({}); copy every file to the same folder on "
        "the controller".format(len(parts), limit, _limit_note(opt, "krl"))] + \
        hmiss + ["  {}()".format(p) for p in parts] + ["END"]
    main = declared(main, set(parts) | called_in(head))
    hm = _bundle_main_lines(opt, len(parts))
    if len(main) + hm > limit:
        raise ValueError("the KRL main program needs {} lines to call {} parts{}, more than max_lines {}".format(
            len(main) + hm, len(parts), " (with {} bundle header lines)".format(hm) if hm else "", limit))
    files = ["\n".join(main) + "\n"]
    for p, c in zip(parts, chunks):
        blk = ext_block(called_in(c))
        if any("LC_LEN" in ln for ln in c):
            blk = KRL_TOOL_LENGTH_DECL + blk
        files.append("\n".join(["&ACCESS RVP", "DEF {}()".format(p)] + ([part_gen] if part_gen else []) +
                               _part_header(hdr, loadh, c, "  ", "krl") + blk + c + ["END"]) + "\n")
    _check_bytes(files, nbytes, "krl")
    return files


def _krl_c2_ptp_cp(out: List[str]) -> None:
    """KR C2: C_PTP alone approximates a PTP that a PTP follows; a PTP that a LIN follows (PTP-CP) also needs the
    approximation parameter, C_DIS ($APO.CDIS in force). KUKA System Software 5.5 Operating and Programming
    Instructions for System Integrators, section 10.5.1. Edits `out` in place."""
    motions = [i for i, ln in enumerate(out) if ln.startswith("  PTP ") or ln.startswith("  LIN ")]
    for a, b in zip(motions, motions[1:]):
        if out[a].endswith(" C_PTP") and out[b].startswith("  LIN "):
            out[a] += " C_DIS"


# Owner decision 2026-12-07: 0.1.0a3 ships as a simulation and dry-run alpha. Every posted program (every dialect,
# every file of a paged, split or folder post, native and plug-in) carries this line in its header block, and every
# read-back of a posted file requires it (carries_alpha). SECURITY.md: programs are for simulators until a hardware gate.
ALPHA_BANNER = ("lithocam 0.1.0a3.post1 ALPHA: not verified on hardware. Check this program in the robot maker's simulator "
                "and dry-run it with the spindle off before any cut.")
_ALPHA_KEY = re.sub(r"[^0-9a-z]+", "", ALPHA_BANNER.lower())
# a whole-line comment of any dialect lithocam writes or reads (KRL ;, RAPID and FANUC !, URScript #, G-code ( ) and ;,
# // and ' of plug-in posts), after an optional block number (N10) or FANUC line number (1:)
_ALPHA_COMMENT = re.compile(r"^\s*(?:N\d+\s*|\d+\s*:\s*)?(?:;|!|#|//|'|\()\s?(.*?)\s*[;)]?\s*$")
# the first motion statement ends the header block (KRL, RAPID, URScript, FANUC TP, G-code)
_ALPHA_MOTION = re.compile(r"^\s*(?:N\d+\s*|\d+\s*:\s*)?(?:(?:PTP|LIN|CIRC|SPTP|SLIN|SCIRC|SPLINE|Move\w*)\b|"
                           r"move[jlpc]\s*\(|[JLC]\s+P\[|G0*[0-3](?!\d))", re.I)
# the cutter location file (_cl: one record per line, its kind then its data as JSON): a comment record is a whole-line
# comment, a motion record ends the header block (rc suite 2026-12-07: no CL file could carry the banner, so every CL
# post was refused)
_ALPHA_CL_COMMENT = re.compile(r"^comment (\{.*\})\s*$")
_ALPHA_CL_MOTION = re.compile(r"^move[jlpc] \{")


def with_alpha(recs: Sequence[Rec]) -> List[Rec]:
    """`recs` with the ALPHA_BANNER comment after the start record and the header comments that follow it (the
    SIMULATION ONLY and other banners stay first), unless a comment holds it already."""
    recs = list(recs)
    if any(r.kind == "comment" and str(r.data.get("text", "")) == ALPHA_BANNER for r in recs):
        return recs
    at = 1 if recs and recs[0].kind == "start" else 0
    while at < len(recs) and recs[at].kind == "comment":
        at += 1
    return recs[:at] + [Rec("comment", {"text": ALPHA_BANNER})] + recs[at:]


def carries_alpha(text: str, header_only: bool = True) -> bool:
    """Whether a program text carries ALPHA_BANNER in its whole-line comments: those before its first motion
    (header_only), or anywhere. The comment texts are joined and compared by letters and digits alone, so a writer that
    splits a long comment into pieces (FANUC TP) or escapes a character (an XML .urp: &#x27;) still carries it; a code
    line never counts. header_only=False also reads the whole text that way (a plug-in post's own file format)."""
    import html
    text = html.unescape(str(text))
    parts = []
    for ln in text.splitlines():
        if header_only and (_ALPHA_MOTION.match(ln) or _ALPHA_CL_MOTION.match(ln)):
            break
        m = _ALPHA_COMMENT.match(ln)
        if m:
            parts.append(m.group(1))
            continue
        c = _ALPHA_CL_COMMENT.match(ln)
        if c:
            try:
                d = json.loads(c.group(1))
            except ValueError:
                continue
            if isinstance(d, dict) and isinstance(d.get("text"), str):
                parts.append(d["text"])
    if _ALPHA_KEY in re.sub(r"[^0-9a-z]+", "", "".join(parts).lower()):
        return True
    return not header_only and _ALPHA_KEY in re.sub(r"[^0-9a-z]+", "", text.lower())


def alpha_refusal(files: Sequence[str], what: str = "file") -> str:
    """"" when every program text carries ALPHA_BANNER in its header block, else the refusal naming the first that
    does not."""
    for k, t in enumerate(files, start=1):
        if not carries_alpha(t):
            return ("{} {} lacks the alpha banner in its header block ({!r}; owner decision 2026-12-07: every posted "
                    "program carries it)".format(what, k, ALPHA_BANNER))
    return ""


# The plan's header comment block (round 9, owner rule: three audits found warnings on page 1 only): every whole-line
# comment before the first motion (controller header, SIMULATION ONLY, STARTER and EXAMPLE VALUES banners, payload
# and load notes, PLACEHOLDER and WARNING lines, the cut-twist warning), FOLD markers, LITHOCAM bundle lines and the
# writer's own split notes excepted. A paged or split program carries it on the wrapper and on every page.
_HDR_MOTION = {"krl": re.compile(r"(?:PTP|LIN|CIRC|SPTP|SLIN|SCIRC|SPLINE)\b", re.I),
               "rapid": re.compile(r"Move\w*\b", re.I)}
# (the bundle lines only: "LITHOCAM BUNDLE/LIMIT/PAGE"; the alpha banner "lithocam 0.1.0a3 ALPHA ..." is a header line)
_HDR_SKIP = re.compile(r"[;!]\s*(?:END)?FOLD\b|[;!] LITHOCAM (?:BUNDLE|LIMIT|PAGE) |[;!] program split into |"
                       r"; part of program ", re.I)


def header_block(lines, dialect: str) -> List[str]:
    """The header comment lines (stripped) of a KRL or RAPID text or line list, see above."""
    lines = lines.split("\n") if isinstance(lines, str) else lines
    mark = ";" if dialect == "krl" else "!"
    out: List[str] = []
    for ln in lines:
        s = ln.strip()
        if _HDR_MOTION[dialect].match(s):
            break
        if s.startswith(mark) and not _HDR_SKIP.match(s) and s not in out:
            out.append(s)
    return out


def _header_missing(hdr: List[str], lines: List[str], indent: str, dialect: str) -> List[str]:
    have = set(header_block(lines, dialect))
    return [indent + h for h in hdr if h not in have]


def _part_header(hdr: List[str], loadh: List[str], lines: List[str], indent: str, dialect: str) -> List[str]:
    """The lines a part file adds on top of its chunk: the plan's header block lines it lacks (round 9, paged posts)
    and the payload and load diagram lines it lacks (wiresaw fixes 10, finding 4), each once."""
    out = _header_missing(hdr, lines, indent, dialect)
    have = {ln.strip() for ln in out} | {ln.strip() for ln in lines}
    return out + [ln for ln in loadh if ln.strip() not in have]


def _too_big(lines: List[str], limit: Optional[int], nbytes: Optional[int]) -> bool:
    """Whether a program of these lines is over the line or the byte limit of its file."""
    if limit is not None and len(lines) > limit:
        return True
    return nbytes is not None and sum(len(ln.encode("utf-8")) + 1 for ln in lines) > nbytes


def _check_bytes(files: List[str], nbytes: Optional[int], dialect: str) -> None:
    if nbytes is None:
        return
    for k, f in enumerate(files):
        n = len(f.encode("utf-8"))
        if n > nbytes:
            raise ValueError("the {} file {} has {} bytes, more than max_bytes {}: raise max_bytes or lower "
                             "max_lines".format(dialect.upper(), "main" if k == 0 else "part {}".format(k), n,
                                                nbytes))


def _krl_name(lines) -> str:
    for ln in lines:
        if ln.startswith("DEF "):
            return ln[4:].split("(")[0].strip()
    return "lithocam"


# ---------------------------------------------------------------- program size (split into a main and parts)
# Example defaults: the per-program line limits of the Apache-2.0 robodk_postprocessors posts lithocam vendors
# (posts_compat/vendor/KUKA_KRC4.py MAX_LINES_X_PROG = 1400, ABB_RAPID_IRC5.py MAX_LINES_X_PROG = 5000). They are
# those posts' defaults, not controller specifications; no controller manual with a limit is in docs/. Set
# max_lines for your controller (0 = never split).
MAX_LINES_DEFAULT = {"krl": 1400, "rapid": 5000}


def max_lines(opt: Dict, dialect: str) -> Optional[int]:
    """The line limit per program file of the options: `max_lines` (0 or None in the options with the key present
    = no limit), else MAX_LINES_DEFAULT (an example, set for your controller)."""
    if "max_lines" in opt:
        v = opt["max_lines"]
        if v is None or int(v) == 0:
            return None
        if int(v) < 20:
            raise ValueError("max_lines must be 0 (no split) or at least 20 (got {})".format(v))
        return int(v)
    return MAX_LINES_DEFAULT.get(dialect)


def max_bytes(opt: Dict) -> Optional[int]:
    """The size limit per program file in bytes (UTF-8, line ends counted as one byte), or None. Option `max_bytes`."""
    v = opt.get("max_bytes")
    if v is None or int(v) == 0:
        return None
    if int(v) < 400:
        raise ValueError("max_bytes must be 0 (no limit) or at least 400 (got {})".format(v))
    return int(v)


def part_names(opt: Dict, name: str, n: int) -> List[str]:
    """Routine (KRL) or module (RAPID) names of the n parts of program `name`: the option `part_name` is a
    template with {name} and {k} (k from 1), default {name}_p{k}. Each must be an identifier."""
    tpl = str(opt.get("part_name") or "{name}_p{k}")
    if "{k}" not in tpl:
        raise ValueError("part_name '{}' must contain {{k}}, the part number".format(tpl))
    out = [tpl.format(name=name, k=k) for k in range(1, n + 1)]
    import re as _re
    for o in out:
        if not _re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", o):
            raise ValueError("part name '{}' (part_name '{}') is not a valid routine or module name: letters, "
                             "digits and _, not starting with a digit".format(o, tpl))
    if len(set(out)) != len(out):
        raise ValueError("part_name '{}' gives duplicate names".format(tpl))
    return out


def _limit_note(opt: Dict, dialect: str) -> str:
    if opt.get("limit_note"):
        return str(opt["limit_note"])
    return "max_lines set" if "max_lines" in opt else "max_lines {} is an example default, set for your " \
                                                       "controller".format(MAX_LINES_DEFAULT[dialect])


def _krl_stop(line: str) -> bool:
    """A KRL line after which the robot stands still: an exact-stop PTP or LIN (no C_PTP, C_DIS) or a HALT."""
    s = line.split(";")[0].strip()
    return (s.startswith("PTP ") and "C_PTP" not in s) or (s.startswith("LIN ") and "C_DIS" not in s) or s == "HALT"


def _rapid_stop(line: str) -> bool:
    """A RAPID line after which the robot stands still: a MoveL or MoveAbsJ to a fine point, or Stop."""
    s = line.split("!")[0].strip()
    return (s.startswith(("MoveL ", "MoveAbsJ ")) and ", fine, " in s) or s == "Stop;"


PART_OVERHEAD_BYTES = 120      # the lines a part adds around its body (DEF or MODULE, PROC, END), upper bound

# Program bundle (studio.pagebundle, plan 2026-12-05): with the option bundle_header the writer leaves room for the
# header lines the bundle adds to a split program: BUNDLE_PAGE_LINES per page (the bundle line and the page line), and
# in the main program 2 + one line per page (the bundle line, the limit line and every page line). Bytes: an upper
# bound of each line (the plan key, the 64-hex digests, a page name of at most 32 characters, a source of at most 200
# characters). studio.pagebundle checks every file against the limits again after the header is in.
BUNDLE_PAGE_LINES = 2
BUNDLE_PAGE_BYTES = 400


def _extra_lines(opt: Dict) -> int:
    """Lines a caller adds at the top of every file after the writer (option extra_lines_per_file, e.g. the
    SIMULATION ONLY banner of export_simulation): the split keeps room for them."""
    n = int(opt.get("extra_lines_per_file") or 0)
    if n < 0:
        raise ValueError("extra_lines_per_file must be 0 or more (got {})".format(n))
    return n


def _bundle_reserve(opt: Dict) -> Tuple[int, int]:
    """(lines, bytes) a page keeps free for the bundle header and the caller's extra lines (an upper bound of
    BUNDLE_PAGE_BYTES per extra line), (0, 0) without the option bundle_header."""
    if not opt.get("bundle_header"):
        return 0, 0
    x = _extra_lines(opt)
    return BUNDLE_PAGE_LINES + x, BUNDLE_PAGE_BYTES * (1 + x)


def _bundle_main_lines(opt: Dict, n_parts: int) -> int:
    """Header lines the bundle (and the caller's extra lines) add to the main program (wrapper) of n_parts pages,
    0 without bundle_header."""
    return 2 + n_parts + _extra_lines(opt) if opt.get("bundle_header") else 0


def _split_body(body: List[str], stop, cap: int, dialect: str, limit: int, nbytes: Optional[int] = None
                ) -> List[List[str]]:
    """Body lines cut into chunks of at most `cap` lines and, with `nbytes`, of at most that many bytes with the
    part's wrapper lines, each cut right after a line where the robot stands still (`stop`), so a split adds no
    stop inside a cut or a blended path (02 F4)."""
    # a manual tool length entry (prompt, check loop, TCP update) is never cut: its stops are not split points
    inside, blk = [], False
    for ln in body:
        if "manual length entry" in ln:
            blk = True
        inside.append(blk)
        if "at its measured length" in ln:
            blk = False
    safe = [k + 1 for k, ln in enumerate(body) if stop(ln) and not inside[k]] + [len(body)]
    acc = [0]
    for ln in body:
        acc.append(acc[-1] + len(ln.encode("utf-8")) + 1)
    chunks, start, j = [], 0, 0
    while start < len(body):
        best = None
        j = bisect.bisect_right(safe, start)
        while j < len(safe) and safe[j] - start <= cap:
            if safe[j] > start and (nbytes is None or acc[safe[j]] - acc[start] + PART_OVERHEAD_BYTES <= nbytes):
                best = safe[j]
            j += 1
        if best is None:
            raise ValueError("no point where the robot stands still within {} lines after line {} of the {} program "
                             "body (blended moves only, or a limit too small for max_bytes {}): raise the limit (max_lines "
                             "now {}) or post with fewer blends".format(cap, start + 1, dialect.upper(), nbytes, limit))
        chunks.append(body[start:best])
        start = best
    return chunks


def _one_file(files: List[str], dialect: str, opt: Dict) -> str:
    """post.write's single text: refused when the program was split (write_files gives the files to save)."""
    if len(files) > 1:
        raise ValueError("the {} program is longer than max_lines {} ({}) and was split into a main program and {} "
                         "parts: use post.write_files to get every file, or pass max_lines=0 for one file".format(
                             dialect.upper(), max_lines(opt, dialect), _limit_note(opt, dialect), len(files) - 1))
    return files[0]


def _rapid(recs: List[Rec], opt: Dict) -> str:
    return _one_file(_rapid_files(recs, opt), "rapid", opt)


def _rapid_files(recs: List[Rec], opt: Dict) -> List[str]:
    head: List[str] = []
    body: List[str] = []
    name = "lithocam"
    tool = "tool0"
    speed = "v100"
    blend = blend_mm(opt, "rapid")                   # zone (mm) of moves without their own radius
    deg = lambda q: ", ".join("{:.4f}".format(math.degrees(float(v))) for v in q)  # noqa: E731
    n_speed = 0
    speeds: Dict[float, str] = {}
    tooldata: Dict[str, str] = {}                    # declared tooldata name -> its data
    lin_conf = [False]
    proc, note = _process(recs, opt, "rapid")
    routines = declared_routines(opt, proc.io, "rapid")
    e1 = _uses_e1(recs)
    if isinstance(opt.get("warnings"), list) and any((x.kind == "speed" and x.data.get("joint")) or (
            x.kind in ("movej", "movel") and x.data.get("vj")) for x in recs):
        # round 5 (open, owner call): lithocam's RAPID has no statement for a joint speed fraction; MoveAbsJ runs at
        # the speeddata in force (its TCP speed, v_ori 500 deg/s)
        opt["warnings"].append("WARNING: RAPID: the plan's joint speed (a fraction of the joint speed limit) is not "
                               "posted; every MoveAbsJ runs at the speeddata in force (TCP speed, v_ori 500 deg/s)")

    zones: Dict[float, str] = {}

    def zone_of(mm: float) -> str:
        """Zone data of a path zone of `mm`: fine at 0, a predefined zone (z1, z5, ...) when one has that size,
        else a zonedata declared in the module (the proportions of the predefined z1)."""
        if mm <= 0:
            return "fine"
        if mm in _RAPID_ZONES:
            return "z{:g}".format(mm)
        if mm not in zones:
            zones[mm] = "zlc_{}".format("{:.2f}".format(mm).replace(".", "p"))
            head.append("  VAR zonedata {} := [FALSE, {:.2f}, {:.2f}, {:.2f}, {:.3f}, {:.2f}, {:.3f}];".format(
                zones[mm], mm, mm, mm, mm / 10, mm, mm / 10))
        return zones[mm]

    zone = zone_of(_approx_mm(blend / 1000.0))      # the same rounding as a record's own radius
    if any(x.kind == "tool_length" for x in recs):   # the manual length entry's variables (module data)
        head += RAPID_TOOL_LENGTH_DECL

    def extax(d) -> str:
        v = _e1(d)
        e2 = d.get("e2")                      # eax_b: the printing extruder as a coordinated axis
        return "[{}, {}, 9E9, 9E9, 9E9, 9E9]".format("9E9" if v is None else "{:.4f}".format(v),
                                                     "9E9" if e2 is None else "{:.4f}".format(float(e2)))

    prev_q = [None]                                  # the joints of the motion before (a joint move's link time)
    last_q = None
    for ri, r in enumerate(recs):
        d = r.data
        if r.kind in ("movej", "movel"):
            prev_q[0], last_q = last_q, np.asarray(d["q"], float)
        if r.kind == "start":
            name = str(d.get("name", name))
            if e1:
                body += ["    ! eax_a = turntable angle (deg) about +z of the work frame, 0 = the part as loaded; it",
                         "    ! moves in the same MoveAbsJ/MoveL as the arm. PLACEHOLDER: the table's mechanical unit,",
                         "    ! its activation (ActUnit) and calibration are cell configuration, set for your cell"]
            body += _rapid_ops(_start_ops(proc, note), routines)
        elif r.kind == "end":
            body += _rapid_ops(_end_ops(proc, opt), routines)
        elif r.kind in PROCESS_KINDS:
            body += _rapid_ops(proc.ops(r.kind, d), routines)
        elif r.kind == "dwell":
            body.append("    WaitTime {:.3f};".format(float(d.get("seconds", 0.0))))
        elif r.kind == "comment":
            _mounted_unknown_gate(d, opt, "rapid")
            body.append("    ! " + str(d.get("text", "")).replace("\n", " "))
        elif r.kind == "tool":
            T = np.asarray(d["tcp"], dtype=float)
            q = quat(T[:3, :3])
            # a non-ASCII character stays and the post is refused (ascii_program): identifiers are never renamed
            # silently (round 8: an emoji or a zero-width space was '_', isalnum() is False for them)
            tool = "t_" + "".join(ch if ch.isalnum() or not ch.isascii() else "_" for ch in str(d.get("id", "tool")))
            m, notes = _payload_gate(d, opt, "rapid")
            _, cog, J = payload(d)
            # tool load [mass, cog mm, axes of moment, Ix, Iy, Iz]; RAPID needs a mass > 0, so an unknown one (only
            # with allow_unknown_payload) posts 0.001 kg next to its PLACEHOLDER line
            cx, cy, cz = cog or (0.0, 0.0, 1.0)
            jx, jy, jz = J or (0.0, 0.0, 0.0)
            data = "[TRUE, [[{:.3f}, {:.3f}, {:.3f}], [{:.6f}, {:.6f}, {:.6f}, {:.6f}]], [{:.3f}, [{:.3f}, {:.3f}, " \
                   "{:.3f}], [1, 0, 0, 0], {:.4f}, {:.4f}, {:.4f}]]".format(
                       *(T[:3, 3] * 1000), *q, m if m is not None else 0.001, cx, cy, cz, jx, jy, jz)
            base, k = tool, 1
            while tool in tooldata and tooldata[tool] != data:   # the same id with other data: a new name
                k += 1
                tool = "{}_{}".format(base, k)
            if tool not in tooldata:                             # each tooldata is declared once
                tooldata[tool] = data
                head += ["  ! " + n for n in notes]
                head.append("  PERS tooldata {} := {};".format(tool, data))
        elif r.kind == "tool_length":
            body += _rapid_tool_length(d, tool)
        elif r.kind == "speed":
            n_speed += 1
            speed = "v_lc{}".format(n_speed)
            lin = float(d.get("linear") or 100.0)
            head.append("  VAR speeddata {} := [{:.1f}, 500, 5000, 1000];".format(speed, lin))
        elif r.kind == "movel" and d.get("pose") is not None:
            # straight line to a robtarget (TCP in the robot base, wobj0). With opt["rapid_conf"] (q -> [cf1, cf4,
            # cf6, cfx], studio.program.rapid_confdata: ABB's confdata rule for the robot) every robtarget carries the
            # confdata of its planned joints and configuration monitoring is on (ConfL \On: the controller follows the
            # planned configuration or stops). Without it (the plain writer) cf1, cf4, cf6 are the quadrants, cfx is
            # 0 and monitoring is off; studio.program.write_checked never posts such a program (2026-12-05).
            conf_fn = opt.get("rapid_conf")
            if not lin_conf[0]:
                body.append("    ConfL \\On;" if conf_fn is not None else "    ConfL \\Off;")
                lin_conf[0] = True
            T = np.asarray(d["pose"], dtype=float)
            qq = quat(T[:3, :3])
            qd = [math.degrees(float(v)) for v in d["q"]]
            if conf_fn is not None:
                cf4 = [int(v) for v in conf_fn(np.asarray(d["q"], float))]
            else:
                cf4 = [int(math.floor(qd[j] / 90.0)) for j in (0, 3, 5)] + [0]
            sp = speed
            if d.get("v"):
                key = round(float(d["v"]), 3)
                if key not in speeds:
                    speeds[key] = "v_lcf{}".format(len(speeds) + 1)
                    head.append("  VAR speeddata {} := [{:.3f}, 500, 5000, 1000];".format(speeds[key], key))
                sp = speeds[key]
            zn = zone if d.get("r") is None else zone_of(_approx_mm(d["r"]))
            body.append("    MoveL [[{:.3f}, {:.3f}, {:.3f}], [{:.6f}, {:.6f}, {:.6f}, {:.6f}], [{}, {}, {}, {}], "
                        "{}], {}, {}, {};  ! q [{}]".format(
                            *(T[:3, 3] * 1000), *qq, *cf4, extax(d), sp, zn, tool,
                            ", ".join("{:.6f}".format(float(v)) for v in d["q"])))
        elif r.kind == "movel":     # claim C3: never downgraded to a joint move (MoveAbsJ takes another path)
            raise RecordNotPosted("RAPID", ri, r.kind, "is a linear move without a TCP pose; a joint move would take another path. Give the record its pose")
        elif r.kind == "movej":
            # a joint move with a link speed ("vj", the fraction of each axis's top speed; studio.link_limits): the
            # time argument \T makes the move last as long as its slowest axis at that fraction needs (the axis top
            # speeds from opt["axis_speed_rad_s"]; without them the speed is not posted and a comment says so)
            sp_j = speed
            # the first joint move starts wherever the robot stands: timed for the farthest start inside the axis
            # limits (opt["axis_range_rad"], (lower, upper) per axis); until 2026-12-05 it posted no time at all
            rng = opt.get("axis_range_rad")
            if r.kind == "movej" and d.get("vj") and (prev_q[0] is not None or rng is not None):
                vmax = opt.get("axis_speed_rad_s")
                if vmax is not None:
                    q_ = np.asarray(d["q"], float)
                    if prev_q[0] is not None:
                        dq = np.abs(q_ - prev_q[0])
                    else:
                        lo_, hi_ = np.asarray(rng, float).reshape(-1, 2).T
                        dq = np.maximum(np.abs(q_ - lo_), np.abs(hi_ - q_))
                    t_link = float(np.max(dq / (float(d["vj"]) * np.asarray(vmax, float))))
                    if t_link > 0:
                        sp_j = "{} \\T:={:.3f}".format(speed, math.ceil(t_link * 1000.0) / 1000.0)
                else:
                    body.append("    ! link speed {:.0f} % not posted: the axis top speeds are not given".format(
                        100.0 * float(d["vj"])))
            elif r.kind == "movej" and d.get("vj"):
                body.append("    ! link speed {:.0f} % not posted: the first move's start is not known and the axis "
                            "ranges are not given".format(100.0 * float(d["vj"])))
            zj = zone if d.get("r") is None else zone_of(_approx_mm(d["r"]))   # round 5: the record's own radius
            body.append("    MoveAbsJ [[{}], {}], {}, {}, {};".format(deg(d["q"]), extax(d), sp_j, zj, tool))
        elif r.kind == "pause":
            s = float(d.get("seconds", -1))
            if s < 0 and d.get("text"):
                body += ["    ! " + _text(d["text"])] + _rapid_ops([("message", d["text"])])
            else:
                body.append("    WaitTime {:.3f};".format(s) if s >= 0 else "    Stop;")
        elif r.kind == "io_set":
            body.append("    SetDO DO_{}, {};".format(int(d["port"]), 1 if d.get("value", True) else 0))
        elif r.kind == "io_wait":
            body.append("    WaitDI DI_{}, {};".format(int(d["port"]), 1 if d.get("value", True) else 0))
        elif r.kind == "table" and d.get("driven") == "e1":
            body.append("    ! turntable eax_a to {:.3f} deg with the next motion (coordinated, no stop)".format(
                float(d.get("deg", 0.0))))
        elif r.kind == "table" and d.get("driven") == "io":
            body += _rapid_ops(_table_ops(r, "RAPID", ri), routines)
        elif r.kind == "table":
            body.append("    ! turntable to {:.3f} deg (external axis once the cell defines it)".format(
                float(d.get("deg", 0.0))))
            body.append("    Stop;")
        elif r.kind == "gripper":
            body += _rapid_ops([("call", _gripper_call(r, opt, "RAPID", ri).strip())], routines)
        elif r.kind == "call":
            body.append("    {};".format(d.get("name", "")))
        elif r.kind == "io_map":           # the cell I/O definition, read by _process
            pass
        else:
            raise RecordNotPosted("RAPID", ri, r.kind)
    whole = ["MODULE {}".format(name)] + head + ["  PROC main()"] + body + ["  ENDPROC", "ENDMODULE"]
    limit, nbytes = max_lines(opt, "rapid"), max_bytes(opt)
    if (limit is None and nbytes is None) or not _too_big(whole, limit, nbytes):
        _rapid_names(name, [], [], list(tooldata))   # a single file too: identifiers, 32 characters, the main clash
        return ["\n".join(whole) + "\n"]
    limit = limit if limit is not None else max(len(whole), 20)
    _rapid_names(name, [], [], list(tooldata))     # the program and tool names first: the part names derive from them
    # a main module (the data declarations, global to the task, and main calling the parts in order) and one module
    # per part with one procedure each
    rl, rb = _bundle_reserve(opt)
    hdr = header_block(whole, "rapid")     # round 9: the plan's header comment block on the wrapper and every page
    hb = sum(len(h.encode("utf-8")) + 5 for h in hdr)
    loadh = ["    ! " + t for t in load_header_lines(recs)]        # on the main module and every part (finding 4)
    loadh += [ln for ln in _placeholder_payload_lines(head, "    ! ") if ln not in loadh]
    lb = sum(len(ln.encode("utf-8")) + 1 for ln in loadh)
    chunks = _split_body(body, _rapid_stop, limit - 4 - rl - len(hdr) - len(loadh), "rapid", limit,
                         None if nbytes is None else nbytes - rb - hb - lb)
    parts = part_names(opt, name, len(chunks))
    hmiss = _header_missing(hdr, head, "    ", "rapid")       # header and load lines once each (as KRL)
    have = {ln.strip() for ln in head} | {ln.strip() for ln in hmiss}
    main = ["MODULE {}".format(name)] + head + ["  PROC main()"] + [ln for ln in loadh if ln.strip() not in have] + [
            "    ! program split into {} modules of at most {} lines ({}); load every module into the task".format(
                len(parts), limit, _limit_note(opt, "rapid"))] + hmiss + \
        ["    {};".format(p) for p in parts] + \
        ["  ENDPROC", "ENDMODULE"]
    hm = _bundle_main_lines(opt, len(parts))
    if len(main) + hm > limit:
        raise ValueError("the RAPID main module needs {} lines (data and {} calls{}), more than max_lines {}".format(
            len(main) + hm, len(parts), ", with {} bundle header lines".format(hm) if hm else "", limit))
    # each part module holds one procedure; the module and its procedure never share a name (audit 2026-12-06:
    # a task-global name clash on the controller; the module is <part>_m, the procedure <part>)
    mods = [p + RAPID_PART_MODULE_SUFFIX for p in parts]
    _rapid_names(name, parts, mods, list(tooldata))
    files =["\n".join(main) + "\n"] + ["\n".join(["MODULE {}".format(m), "  PROC {}()".format(p)] +
                                                 _part_header(hdr, loadh, c, "    ", "rapid") + c +
                                                 ["  ENDPROC", "ENDMODULE"]) + "\n"
                                       for p, m, c in zip(parts, mods, chunks)]
    _check_bytes(files, nbytes, "rapid")
    return files


# RAPID names of every post, one file or split. The 32-character cap is a conservative refusal from forum sources,
# not a value read in an ABB manual: forums.robotstudio.com/discussion/2061 (identifiers "can be 32 chars now", from
# RobotWare 5.09 by the poster's memory) and tech-community.robotics.abb.com/t/number-of-characters-in-irc5-0/5485
# (2013 reply: "RobotWare 5.08 and later supports RAPID identifiers with 32 characters", pointing to the RAPID
# Overview manual without a page; older manuals said 16 for a robtarget name). The ABB RAPID Overview/Kernel PDFs
# (3HAC050947-001, 3HAC050946-001) were not readable here (search 2026-12-06), so no manual is cited. A longer name
# is refused, never cut. RAPID names are not case sensitive: a module named main clashes with PROC main() of the
# task (audit 2026-12-06), so the program name main (the Studio default Main) is refused for RAPID.
RAPID_NAME_MAX = 32
RAPID_NAME_SOURCE = ("forum sources only: forums.robotstudio.com/discussion/2061, "
                     "tech-community.robotics.abb.com/t/number-of-characters-in-irc5-0/5485; no ABB manual value read")
RAPID_PART_MODULE_SUFFIX = "_m"


# Round 7 (audit paged_round6_audit.md, finding 1: "Main ", "Main!", a name holding a line end and a 37-character
# tooldata posted): every RAPID name lithocam writes (program module, part procedure, part module, tooldata; lithocam
# declares no wobjdata, its moves use wobj0) must be an identifier, ^[A-Za-z][A-Za-z0-9_]*$, of at most
# RAPID_NAME_MAX characters (the forum sources above), else the post is refused; nothing is renamed or cut.
RAPID_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def _rapid_names(name: str, parts: List[str], mods: List[str], tools: Sequence[str] = ()) -> None:
    """Refuse a RAPID program whose module, part procedure, part module or tooldata name is not an identifier
    (RAPID_NAME) or is longer than RAPID_NAME_MAX, or whose program name is main or a part's procedure or module
    name (names are not case sensitive)."""
    for n in [name] + list(parts) + list(mods) + list(tools):
        if not str(n).isascii():        # refused after the writer by ascii_program, which names the letter and line
            continue
        if not RAPID_NAME.fullmatch(str(n)):
            raise ValueError("the RAPID name {!r} is not an identifier (a letter, then letters, digits or _; no space, "
                             "sign or line end): rename the program, part_name or tool".format(n))
        if len(n) > RAPID_NAME_MAX:
            raise ValueError("the RAPID name '{}' has {} characters, more than {} ({}): shorten the program name, "
                             "part_name or tool id".format(n, len(n), RAPID_NAME_MAX, RAPID_NAME_SOURCE))
    if name.lower() == "main" or name.lower() in {x.lower() for x in parts + mods}:
        raise ValueError("the RAPID program name '{}' is also the name of the procedure main or of a part procedure "
                         "or module (RAPID names are not case sensitive; MODULE {} would clash with PROC main() in "
                         "the task): rename the program".format(name, name))


def _cl(recs: List[Rec], opt: Dict) -> str:
    def enc(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        return v
    return "\n".join(r.kind + " " + json.dumps({k: enc(v) for k, v in r.data.items()}) for r in recs) + "\n"


def parse_cl(text: str) -> List[Rec]:
    out = []
    for line in text.splitlines():
        if line.strip():
            k, _, rest = line.partition(" ")
            out.append(Rec(k, json.loads(rest)))
    return out


# ================================================================ G-code milling post
# Positions are the cutter tip in the part (work) frame, mm; the tool axis points from the tip to the holder. Both
# come from the pose of each motion record: tip = W^-1 pose, axis = minus the pose z axis (W = `work_frame`, the work
# frame in the robot base, metres). Records without a pose (robot joint moves) become a safe approach: retract to
# safe_z, turn the rotary axes, move over the next point.
#
# 5-axis kinematics. Two rotary axes, primary (on the machine frame) and secondary (carried by the primary), each
# with a unit direction (positive turn by the right-hand rule). The tool points along machine +Z at zero rotation.
#   table: the axes turn the part. R1(a1) R2(a2) v = Z for a part-frame tool axis v. Machine position of a part
#          point P: o1 + R1 [(o2 - o1) + R2 (P - o2)], o1, o2 = pivot points at zero rotation (machine coordinates
#          relative to the program zero).
#   head:  the axes turn the spindle. R1(a1) R2(a2) Z = v. Programmed point at zero rotation = the tip:
#          X = tip - p1 - R1 [(p2 - p1) - R2 p2], p1, p2 = pivots from the tip (pivot from the gauge point + tool length).
# Both reduce to R1 R2 p = q, solved in closed form (Paden-Kahan subproblem 2: rotation about two axes): zero, one or
# two solutions. Choice: each solution is unwound to the angles nearest the previous point (rotary limits respected),
# and the one with the smallest largest rotary change wins. Pole: when the tool axis lies within `pole_deg` of the
# axis whose angle becomes undefined (table AC: the C axis), that angle is held and the other one is solved for the
# nearest reachable tool axis (deviation at most pole_deg). Across a run of such points the held angle turns
# linearly, by tip path length, from its value before the run to the value the first point after the run needs, so
# the rotary axis never jumps at the exit of the pole cone. A cutting move that still needs a rotary turn above
# `rewind_deg` (a limited axis out of travel) gets a retract, turn and re-entry. With `tcp` the program carries the
# tip position and the angles (G43.4-style tool centre point control); without it the machine coordinates.
#
# Chain kinematics (`kinematics: "chain"`, docs/MACHINES.md and docs/CELL_IO.md). The machine file holds a `chain`
# object (lithocam.machine): joints with the roles x, y, z and zero or two revolute joints, both on the tool side or
# both on the part side. axis_of, solutions, to_machine, from_machine, pole and held delegate to the chain, whose
# inverse kinematics is exact: a pole point without an exact answer is refused, never fitted. Without TCP the linear
# words are the chain's joint values; `tool_length` moves the programmed point from the tool frame's origin along
# its -z axis. The axis letters and the limits come from the chain.
class GcodeError(ValueError):
    pass


class GcodeRecordNotPosted(GcodeError, RecordNotPosted):
    """A record the G-code writer cannot express (claim C3): a GcodeError that names the record kind and place."""


def _gc_refused(refusal) -> GcodeError:
    """A GcodeError that carries a typed refusal (lithocam.machine.refusal) as `.refusal`."""
    e = GcodeError("{}: {}".format(refusal.code, refusal.reason))
    e.refusal = refusal
    return e


_KINEMATICS = ("3axis", "table", "head", "chain")
_GC_RESERVED = set("GMFNPDIJKOHSTLQRE")
_CHAIN_REQUIRED = ("safe_z", "rewind_deg", "max_rotary_step_deg")   # a chain machine file states these itself
_HINT_TOL_DEG = 1e-6                                # a `rotary` hint must reproduce the pose axis within this


@dataclass
class MillMachine:
    """A milling machine, or a robot controller that reads G-code. Lengths mm, angles degrees. The example files in
    examples/gcode_machines hold placeholders."""
    name: str = "generic_3axis"
    kinematics: str = "3axis"                       # "3axis" | "table" | "head" | "chain"
    axes: Dict[str, str] = field(default_factory=lambda: {"x": "X", "y": "Y", "z": "Z"})   # + "primary", "secondary"
    primary_axis: List[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])
    secondary_axis: List[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    table_pivots: Dict[str, List[float]] = field(default_factory=lambda: {"primary": [0.0, 0.0, 0.0],
                                                                          "secondary": [0.0, 0.0, 0.0]})
    head_pivots: Dict[str, List[float]] = field(default_factory=lambda: {"primary": [0.0, 0.0, 0.0],
                                                                         "secondary": [0.0, 0.0, 0.0]})
    limits: Dict[str, List[float]] = field(default_factory=dict)    # axis letter -> [lo, hi]; absent = no limit
    prefer_primary_sign: int = 1                    # tie-break between the two solutions at the first point
    tcp: bool = False                               # tool centre point control on the controller
    tcp_on: Optional[str] = "G43.4 H{pocket}"
    length_comp: Optional[str] = "G43 H{pocket}"    # without TCP
    comp_cancel: Optional[str] = "G49"
    feed_mode: str = "G94"                          # "G94" mm/min, "G93" inverse time
    rotary_feed_deg_min: Optional[float] = None     # for G93 blocks that only turn
    arcs: bool = False                              # fit G2/G3 to the CL points (3-axis only)
    arc_tol: float = 0.005
    arc_min_radius: float = 0.5
    arc_max_radius: float = 5000.0
    pole_deg: float = 0.5
    vertical_tol_deg: float = 0.01                  # 3-axis: largest tool-axis tilt accepted as vertical
    max_rotary_step_deg: Optional[float] = None     # linearise cutting moves (no TCP) above this rotary step
    rewind_deg: float = 90.0
    safe_z: float = 50.0
    decimals: int = 3
    rotary_decimals: int = 4
    dwell_in_ms: bool = False
    line_numbers: int = 0
    max_lines: Optional[int] = None
    split: str = "subprograms"                      # "subprograms" (main calls M98 P) | "files"
    program_number: Optional[int] = None
    sub_number: int = 1000
    header: List[str] = field(default_factory=lambda: ["G17 G21 G90 G40 G80", "G54"])
    footer: List[str] = field(default_factory=lambda: ["M30"])
    io: Optional[Dict] = None                       # cell I/O definition (controller "gcode") for M-codes
    placeholder: bool = True
    notes: str = ""
    chain: Optional[Dict] = None                    # kinematics "chain": the machine chain (lithocam.machine)

    # ---- JSON
    def to_dict(self) -> dict:
        d = asdict(self)
        if self.kinematics == "chain":
            d.pop("limits")                         # they live in the chain and are not written twice
        return d

    @staticmethod
    def from_dict(d: dict) -> "MillMachine":
        known = {f.name for f in fields(MillMachine)}
        bad = set(d) - known
        if bad:
            raise GcodeError("unknown machine definition field(s): {}".format(sorted(bad)))
        m = MillMachine(**d)
        m._given = frozenset(d)                     # the fields the file states itself
        m.validate()
        return m

    @staticmethod
    def load(path) -> "MillMachine":
        return MillMachine.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    # ---- checks
    @property
    def five(self) -> bool:
        return self.kinematics in ("table", "head") or (self.kinematics == "chain" and "primary" in self.axes)

    def _validate_chain(self) -> None:
        """Kinematics "chain": read the chain, check the constraint of the G-code post (roles x, y, z and zero or
        two revolute joints, all on one side, each with a plain word) and take the axis letters and the limits
        from it."""
        from .machine.chain import Chain
        from .machine.refusal import MachineError, MachineRefused
        given = getattr(self, "_given", None)
        if given is None:
            raise GcodeError("a chain machine is read from a file or a dict (MillMachine.load, from_dict): it has "
                             "no default for {}".format(", ".join(_CHAIN_REQUIRED)))
        for k in _CHAIN_REQUIRED:
            if k not in given:
                raise GcodeError("a chain machine file must give {} itself (null is a statement for "
                                 "max_rotary_step_deg); no default is used".format(k))
        if not isinstance(self.chain, dict):
            raise GcodeError("kinematics chain needs the chain object (docs/MACHINES.md)")
        try:
            ch = Chain.from_dict(self.chain)
        except MachineRefused as e:
            raise _gc_refused(e.refusal) from e
        except MachineError as e:
            raise GcodeError("chain: {}".format(e)) from e
        moving = ch.moving()
        role = {j.role: j for j in moving if j.role in ("x", "y", "z")}
        axes, lin = {}, []
        for r in ("x", "y", "z"):
            j = role.get(r)
            if j is None or j.type != "prismatic" or j.word is None or ch.side(j.name) == "none":
                raise GcodeError("the chain needs a prismatic joint with role {!r} and a plain word, between the "
                                 "tool and the work frame".format(r))
            axes[r] = j.word
            lin.append(j)
        rev = [j for j in moving if j.type == "revolute"]
        extra = [j.name for j in moving if j.type == "prismatic" and j not in lin]
        if extra:
            raise GcodeError("the G-code post reads the roles x, y, z only: the chain also moves {}".format(extra))
        if len(rev) not in (0, 2):
            raise GcodeError("the G-code post reads zero or two revolute joints, the chain has {}".format(len(rev)))
        rot = ()
        if rev:
            sides = {ch.side(j.name) for j in rev}
            if sides not in ({"tool"}, {"part"}):
                raise GcodeError("the two revolute joints must both turn the tool or both turn the part; one on "
                                 "each side has no kinematics in the G-code post")
            first, second = [j for j in ch._path(ch.frames["tool" if sides == {"tool"} else "work"].link)
                             if j.type == "revolute"]
            if first.word is None or second.word is None:
                raise GcodeError("each revolute joint of the chain needs a plain word")
            try:
                ch.pole([0.0, 0.0, 1.0])            # refuses parallel revolute axes
            except MachineError as e:
                raise GcodeError("chain: {}".format(e)) from e
            axes["primary"], axes["secondary"] = first.word, second.word
            rot = (first.name, second.name)
        if "axes" in given and dict(self.axes) != axes:
            raise GcodeError("the axis letters come from the chain ({}); the file gives other ones ({})".format(
                axes, dict(self.axes)))
        if "limits" in given and self.limits:
            raise GcodeError("with kinematics chain the limits come from the chain and may not be given twice")
        self.axes = axes
        self.limits = {j.word: [float(j.limits[0]), float(j.limits[1])] for j in lin + rev if j.limits is not None}
        self._ch, self._lin, self._rot = ch, tuple(j.name for j in lin), rot

    def _chain(self):
        if getattr(self, "_ch", None) is None:
            self.validate()
        return self._ch

    def _chain_q(self, X, a1: float, a2: float) -> Dict[str, float]:
        q = {n: float(v) for n, v in zip(self._lin, X)}
        if self._rot:
            q[self._rot[0]], q[self._rot[1]] = float(a1), float(a2)
        return q

    def _chain_rot(self, a1: float, a2: float) -> Dict[str, float]:
        return {self._rot[0]: float(a1), self._rot[1]: float(a2)} if self._rot else {}

    def validate(self) -> None:
        if self.kinematics not in _KINEMATICS:
            raise GcodeError("kinematics must be one of {}".format(_KINEMATICS))
        if self.kinematics == "chain":
            self._validate_chain()
        elif self.chain is not None:
            raise GcodeError("a chain is read only with kinematics \"chain\"; this file says {!r}".format(
                self.kinematics))
        need = ["x", "y", "z"] + (["primary", "secondary"] if self.five else [])
        for a in need:
            if a not in self.axes:
                raise GcodeError("axes needs a letter for '{}'".format(a))
        for a, L in self.axes.items():
            if a not in ("x", "y", "z", "primary", "secondary"):
                raise GcodeError("unknown axis '{}' (use x, y, z, primary, secondary)".format(a))
            if not (isinstance(L, str) and len(L) == 1 and L.isascii() and L.isalpha() and L.isupper()) or L in _GC_RESERVED:
                raise GcodeError("axis letter {!r} for {} must be one capital letter, not one of {}".format(
                    L, a, "".join(sorted(_GC_RESERVED))))
        if len(set(self.axes.values())) != len(self.axes):
            raise GcodeError("two axes share a letter")
        if self.kinematics == "chain":
            if self.tcp and not self.five:
                raise GcodeError("tcp needs two rotary joints in the chain")
        elif self.five:
            w1, w2 = (np.asarray(v, dtype=float) for v in (self.primary_axis, self.secondary_axis))
            if np.linalg.norm(w1) < 1e-9 or np.linalg.norm(w2) < 1e-9:
                raise GcodeError("rotary axis directions must be non-zero")
            if abs(abs(w1 @ w2) / np.linalg.norm(w1) / np.linalg.norm(w2) - 1) < 1e-9:
                raise GcodeError("the two rotary axes are parallel")
            for key in ("primary", "secondary"):
                for piv in (self.table_pivots, self.head_pivots):
                    if len(piv.get(key, [])) != 3:
                        raise GcodeError("pivots need 3 coordinates for {}".format(key))
        elif self.tcp:
            raise GcodeError("tcp needs a 5-axis kinematics (table or head)")
        for L, lim in self.limits.items():
            if L not in self.axes.values():
                raise GcodeError("limit for {}, which is not an axis letter of this machine".format(L))
            if len(lim) != 2 or not lim[0] < lim[1]:
                raise GcodeError("limit of {} must be [lo, hi] with lo < hi".format(L))
        if self.feed_mode not in ("G94", "G93"):
            raise GcodeError("feed_mode must be G94 or G93")
        if self.split not in ("subprograms", "files"):
            raise GcodeError("split must be subprograms or files")
        if self.arcs and (self.five or self.kinematics == "chain"):
            raise GcodeError("arcs are fitted for 3-axis posts only; set arcs false")
        if self.max_lines is not None and self.max_lines < 30:
            raise GcodeError("max_lines must be at least 30")
        if not 0 <= self.decimals <= 6 or not 0 <= self.rotary_decimals <= 6:
            raise GcodeError("decimals must be 0..6")
        if self.pole_deg < 0 or self.vertical_tol_deg < 0 or self.rewind_deg <= 0:
            raise GcodeError("pole_deg and vertical_tol_deg must be >= 0, rewind_deg > 0")
        if self.io is not None:
            io = cell_io.from_dict(self.io)
            if io.controller != "gcode":
                raise GcodeError("the machine's io must be a cell I/O definition with controller gcode")

    # ---- kinematics
    def _w(self):
        w1 = np.asarray(self.primary_axis, dtype=float)
        w2 = np.asarray(self.secondary_axis, dtype=float)
        return w1 / np.linalg.norm(w1), w2 / np.linalg.norm(w2)

    def _pq(self, v):
        z = np.array([0.0, 0.0, 1.0])
        return (np.asarray(v, dtype=float), z) if self.kinematics == "table" else (z, np.asarray(v, dtype=float))

    def axis_of(self, a1: float = 0.0, a2: float = 0.0) -> np.ndarray:
        """Tool axis (tip to holder) in the part frame at rotary angles a1, a2 (deg): forward kinematics."""
        z = np.array([0.0, 0.0, 1.0])
        if self.kinematics == "chain":
            return self._chain().tool_in_work(self._chain_q((0.0, 0.0, 0.0), a1, a2))[:3, 2].copy()
        if not self.five:
            return z
        w1, w2 = self._w()
        R1, R2 = _rotm(w1, a1), _rotm(w2, a2)
        return R2.T @ R1.T @ z if self.kinematics == "table" else R1 @ R2 @ z

    def _head_p(self, L: float):
        add = np.array([0.0, 0.0, float(L)])
        return (np.asarray(self.head_pivots["primary"], dtype=float) + add,
                np.asarray(self.head_pivots["secondary"], dtype=float) + add)

    def axis_values(self, tip, a1: float = 0.0, a2: float = 0.0, tool_length: float = 0.0) -> np.ndarray:
        """The machine's linear axis values for a tip (part frame, mm) at angles a1, a2: the linear words of a
        program without TCP, whatever `tcp` says. The travel check of the post reads these."""
        tip = np.asarray(tip, dtype=float)
        if self.kinematics == "chain":
            from .machine.refusal import MachineRefused
            ch = self._chain()
            try:
                L = ch.solve_linear(tip, self._chain_rot(a1, a2), tool_point=(0.0, 0.0, -float(tool_length)))
            except MachineRefused as e:
                raise _gc_refused(e.refusal) from e
            return np.array([L[n] for n in self._lin])
        if not self.five:
            return tip.copy()
        w1, w2 = self._w()
        R1, R2 = _rotm(w1, a1), _rotm(w2, a2)
        if self.kinematics == "table":
            o1, o2 = (np.asarray(self.table_pivots[k], dtype=float) for k in ("primary", "secondary"))
            return o1 + R1 @ ((o2 - o1) + R2 @ (tip - o2))
        p1, p2 = self._head_p(tool_length)
        return tip - p1 - R1 @ ((p2 - p1) - R2 @ p2)

    def to_machine(self, tip, a1: float = 0.0, a2: float = 0.0, tool_length: float = 0.0) -> np.ndarray:
        """Programmed linear axes for a tip (part frame, mm) at angles a1, a2."""
        tip = np.asarray(tip, dtype=float)
        if self.tcp or (not self.five and self.kinematics != "chain"):
            return tip.copy()
        return self.axis_values(tip, a1, a2, tool_length)

    def from_machine(self, X, a1: float = 0.0, a2: float = 0.0, tool_length: float = 0.0) -> np.ndarray:
        """Tip in the part frame from programmed linear axes and angles: the read-back forward kinematics."""
        X = np.asarray(X, dtype=float)
        if self.kinematics == "chain":
            if self.tcp:
                return X.copy()
            T = self._chain().tool_in_work(self._chain_q(X, a1, a2))
            return T[:3, 3] - T[:3, 2] * float(tool_length)
        if not self.five or self.tcp:
            return X.copy()
        w1, w2 = self._w()
        R1, R2 = _rotm(w1, a1), _rotm(w2, a2)
        if self.kinematics == "table":
            o1, o2 = (np.asarray(self.table_pivots[k], dtype=float) for k in ("primary", "secondary"))
            return o2 + R2.T @ (R1.T @ (X - o1) - (o2 - o1))
        p1, p2 = self._head_p(tool_length)
        return X + p1 + R1 @ ((p2 - p1) - R2 @ p2)

    def solutions(self, v) -> List[Tuple[float, float]]:
        """All (a1, a2) in degrees that point the tool along v (part frame); empty if unreachable."""
        if self.kinematics == "chain":
            ch = self._chain()
            return [(s[self._rot[0]], s[self._rot[1]]) for s in ch.rotary_for_axis(v)] if self._rot else []
        w1, w2 = self._w()
        p, q = self._pq(v)
        return _sp2(w1, w2, p, q)

    def pole(self, v) -> Optional[int]:
        """0 or 1 when the primary or secondary angle is undefined (within pole_deg) for tool axis v."""
        if self.kinematics == "chain":
            ch = self._chain()
            name = ch.pole(v, self.pole_deg) if self._rot else None
            return None if name is None else self._rot.index(name)
        w1, w2 = self._w()
        p, q = self._pq(v)
        lim = max(self.pole_deg, 1e-7)
        if _par_deg(p, w2) < lim:
            return 1
        if _par_deg(q, w1) < lim:
            return 0
        return None

    def held(self, v, h: int, H: float) -> Optional[Tuple[float, float]]:
        """Angles with axis h held at H (deg), the other solved for the nearest reachable tool axis. Chain
        kinematics: only when the tool axis is then exact, else None (no nearest fit)."""
        if self.kinematics == "chain":
            ch = self._chain()
            c = ch.rotary_held(v, self._rot[h], H)
            return None if c is None else (c[self._rot[0]], c[self._rot[1]])
        w1, w2 = self._w()
        p, q = self._pq(v)
        if h == 1:
            t1 = _sp1(w1, _rotm(w2, H) @ p, q)
            return None if t1 is None else (t1, H)
        t2 = _sp1(w2, p, _rotm(w1, -H) @ q)
        return None if t2 is None else (H, t2)

    def _fit(self, letter: str, a: float, ref: float) -> Optional[float]:
        lim = self.limits.get(letter)
        b = a + 360.0 * round((ref - a) / 360.0)
        if lim is None:
            return b
        lo, hi = lim
        if lo - 1e-9 <= b <= hi + 1e-9:
            return b
        ks = [a + 360.0 * k for k in range(-4, 5) if lo - 1e-9 <= a + 360.0 * k <= hi + 1e-9]
        return min(ks, key=lambda x: abs(x - ref)) if ks else None

    def choose(self, sols, prev) -> Optional[Tuple[float, float]]:
        L1, L2 = self.axes["primary"], self.axes["secondary"]
        best = None
        for t1, t2 in sols:
            u1, u2 = self._fit(L1, t1, prev[0]), self._fit(L2, t2, prev[1])
            if u1 is None or u2 is None:
                continue
            cost = max(abs(u1 - prev[0]), abs(u2 - prev[1])) - 1e-6 * self.prefer_primary_sign * np.sign(u1)
            if best is None or cost < best[0]:
                best = (cost, (u1, u2))
        return best[1] if best else None


def _rotm(w, deg: float) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    a = math.radians(deg)
    K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


def _sp1(w, p, c) -> Optional[float]:
    """Angle (deg) that turns p about the unit axis w onto c (projections); None when either is along w."""
    u = p - w * (w @ p)
    v = c - w * (w @ c)
    if np.linalg.norm(u) < 1e-12 or np.linalg.norm(v) < 1e-12:
        return None
    return math.degrees(math.atan2(float(w @ np.cross(u, v)), float(u @ v)))


def _sp2(w1, w2, p, q) -> List[Tuple[float, float]]:
    """(a1, a2) deg with R(w1, a1) R(w2, a2) p = q (Paden-Kahan subproblem 2)."""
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
    """Angle between two lines (deg, 0..90)."""
    c = abs(float(a @ b)) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-300)
    return math.degrees(math.acos(min(1.0, c)))


def _ang_deg(a, b) -> float:
    c = float(a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-300)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _rotary_hint(mc: MillMachine, i: int, ax, hint) -> Tuple[float, float]:
    """A record's `rotary` hint [a1, a2] (deg), verified: it must reproduce the pose axis by forward kinematics and
    lie inside the rotary limits. It is never trusted: a hint that fails either check is a GcodeError."""
    try:
        a1, a2 = (float(v) for v in hint)
        if any(isinstance(v, bool) for v in hint) or not (math.isfinite(a1) and math.isfinite(a2)):
            raise ValueError
    except (TypeError, ValueError):
        raise GcodeError("point {}: the rotary hint must be two angles in degrees, not {!r}".format(i, hint))
    dev = _ang_deg(mc.axis_of(a1, a2), ax)
    if not dev <= _HINT_TOL_DEG:
        raise GcodeError("point {}: the rotary hint ({:g}, {:g}) gives a tool axis {:.6f} deg from the pose axis; "
                         "a hint must match it".format(i, a1, a2, dev))
    for key, a in (("primary", a1), ("secondary", a2)):
        lim = mc.limits.get(mc.axes[key])
        if lim is not None and not lim[0] - 1e-9 <= a <= lim[1] + 1e-9:
            raise GcodeError("point {}: the rotary hint {}{:g} is outside the limits {} to {}".format(
                i, mc.axes[key], a, lim[0], lim[1]))
    return a1, a2


def solve_rotary(mc: MillMachine, pts, hints=None) -> Tuple[List[Tuple[float, float]], List[float], List[bool]]:
    """Rotary angles per point. `pts`: (tip mm, axis, cutting) in the part frame. Returns (angles, tool-axis
    deviation in deg, rewind flags). Method in the comment block above MillMachine. `hints`: per point None or the
    record's `rotary` angles [a1, a2] (deg); a hint is used only after it reproduces the pose axis and lies inside
    the limits (it picks among equal answers: a pole, the two head directions, a turn of 360)."""
    n = len(pts)
    out: List[Tuple[float, float]] = [(0.0, 0.0)] * n
    dev = [0.0] * n
    rew = [False] * n
    prev = (0.0, 0.0)
    hint = [None] * n if hints is None else [None if h is None else _rotary_hint(mc, i, pts[i][1], h)
                                             for i, h in enumerate(hints)]
    poles = [None if hint[i] is not None else mc.pole(p[1]) for i, p in enumerate(pts)]
    i = 0
    while i < n:
        if poles[i] is None:
            s = hint[i] if hint[i] is not None else mc.choose(mc.solutions(pts[i][1]), prev)
            if s is None:
                raise GcodeError("point {}: tool axis {} is out of the rotary travel".format(
                    i, np.round(pts[i][1], 4).tolist()))
            if i > 0 and pts[i][2] and max(abs(s[0] - prev[0]), abs(s[1] - prev[1])) > mc.rewind_deg:
                rew[i] = True
            out[i], prev = s, s
            dev[i] = _ang_deg(mc.axis_of(*s), pts[i][1])
            i += 1
            continue
        h = poles[i]
        j = i
        while j < n and poles[j] == h:
            j += 1
        start = end = prev[h]
        if j < n and poles[j] is None:
            s_after = hint[j] if hint[j] is not None else mc.choose(mc.solutions(pts[j][1]), prev)
            if s_after is not None:
                end = s_after[h]
        k0 = i - 1 if i > 0 else i                    # anchor: the point before the run
        k1 = j if j < n else n - 1                    # the first point after the run (or the last point)
        cum = {k0: 0.0}
        for k in range(k0 + 1, k1 + 1):
            cum[k] = cum[k - 1] + float(np.linalg.norm(np.asarray(pts[k][0]) - np.asarray(pts[k - 1][0])))
        total = cum[k1]
        for k in range(i, j):
            t = cum[k] / total if total > 1e-12 else (k - k0) / max(k1 - k0, 1)
            H = start + (end - start) * min(1.0, t)
            s = mc.held(pts[k][1], h, H)
            if s is None:
                s = prev
            other = 1 - h
            L = mc.axes["primary" if other == 0 else "secondary"]
            f = mc._fit(L, s[other], prev[other])
            if f is None:
                raise GcodeError("point {}: no rotary position in travel near the pole".format(k))
            s = (f, H) if other == 0 else (H, f)
            out[k], prev = s, s
            dev[k] = _ang_deg(mc.axis_of(*s), pts[k][1])
        i = j
    return out, dev, rew


def cl_points(recs: List[Rec], work_frame=None) -> List[Tuple[np.ndarray, np.ndarray, bool]]:
    """(tip mm, tool axis, cutting) of every motion record with a pose, in the work frame."""
    Wi = np.linalg.inv(np.asarray(work_frame if work_frame is not None else np.eye(4), dtype=float))
    out = []
    for r in recs:
        if r.kind in ("movel", "movej") and r.data.get("pose") is not None:
            T = Wi @ np.asarray(r.data["pose"], dtype=float)
            out.append((T[:3, 3] * 1000.0, -T[:3, 2] / np.linalg.norm(T[:3, 2]), bool(r.data.get("cut"))))
        elif _arc_rec(r):                 # the via point (on the arc block) and the end point
            for key in ("pose_via", "pose"):
                T = Wi @ np.asarray(r.data[key], dtype=float)
                out.append((T[:3, 3] * 1000.0, -T[:3, 2] / np.linalg.norm(T[:3, 2]), True))
    return out


def _arc_rec(r: Rec) -> bool:
    """A movec record with its via and end poses (the G-code writer posts it as one G2/G3 block)."""
    return r.kind == "movec" and r.data.get("pose") is not None and r.data.get("pose_via") is not None


def _gc_comment(text) -> str:
    return "(" + str(text).replace("(", "[").replace(")", "]").replace("\n", " ") + ")"


def _gc_ops(ops, mc: MillMachine, warn: List[str]) -> List[str]:
    from .wiresaw_cnc import _fnum
    out = []
    for op in ops:
        k = op[0]
        if k in ("mcode", "call"):
            out.append(str(op[1]))
        elif k == "dwell":                  # checked like every dwell (merge audit S2: G4 P-5, Pnan, P99999 posted)
            try:
                s_ = _op_seconds(op[1])
            except ValueError as e:
                raise GcodeError(str(e)) from None
            out.append("G4 P" + _fnum(s_ * (1000.0 if mc.dwell_in_ms else 1.0), 3))
        elif k == "message":
            out += [_gc_comment(op[1]), "M0"]
        elif k == "comment":
            out.append(_gc_comment(op[1]))
        else:                  # claim C3: an I/O action is posted or the program is refused, never a comment
            raise GcodeError("not posted: the I/O action {} {} has no G-code statement (G-code cell I/O gives "
                             "M-code actions). The program is refused".format(k, " ".join(map(str, op[1:]))))
    return out


def _arc_fit(P: np.ndarray, tol: float, rmin: float, rmax: float):
    """Circle through P[0], the middle and the last point in a principal plane, if every point lies on it within
    tol, the sweep is monotone and below 359 deg, and each chord stays within tol of the arc. Returns
    (plane, centre, ccw, sweep rad, radius) or None. Planes: G17 (x, y) normal +z, G18 (z, x) normal +y,
    G19 (y, z) normal +x; ccw = counter-clockwise seen from the positive end of the normal (G3)."""
    for plane, (a, b, k) in (("G17", (0, 1, 2)), ("G18", (2, 0, 1)), ("G19", (1, 2, 0))):
        if np.max(np.abs(P[:, k] - P[0, k])) > 1e-6:
            continue
        U = P[:, [a, b]]
        p0, pm, pe = U[0], U[len(U) // 2], U[-1]
        dd = 2 * (p0[0] * (pm[1] - pe[1]) + pm[0] * (pe[1] - p0[1]) + pe[0] * (p0[1] - pm[1]))
        if abs(dd) < 1e-12:
            return None
        s0, sm, se = p0 @ p0, pm @ pm, pe @ pe
        c = np.array([(s0 * (pm[1] - pe[1]) + sm * (pe[1] - p0[1]) + se * (p0[1] - pm[1])) / dd,
                      (s0 * (pe[0] - pm[0]) + sm * (p0[0] - pe[0]) + se * (pm[0] - p0[0])) / dd])
        r = float(np.linalg.norm(p0 - c))
        if not rmin <= r <= rmax:
            return None
        if np.max(np.abs(np.linalg.norm(U - c, axis=1) - r)) > tol:
            return None
        th = np.arctan2(U[:, 1] - c[1], U[:, 0] - c[0])
        d = np.diff(th)
        e0 = (U[0] - c)
        e1 = (U[1] - c)
        ccw = (e0[0] * e1[1] - e0[1] * e1[0]) > 0
        d = np.mod(d, 2 * math.pi) if ccw else -np.mod(-d, 2 * math.pi)
        if np.any(np.abs(d) < 1e-9) or np.any(np.abs(d) >= math.pi):
            return None
        sweep = float(np.sum(d))
        if abs(sweep) > math.radians(359.0):
            return None
        if np.max(r * (1 - np.cos(np.abs(d) / 2))) > tol:
            return None
        c3 = P[0].astype(float).copy()
        c3[a], c3[b] = c[0], c[1]
        return plane, c3, bool(ccw), sweep, r
    return None


@dataclass
class _GItem:
    lines: List[str]
    state: Dict


def _gc_machine(opt: Dict) -> MillMachine:
    m = opt.get("machine")
    if m is None:
        return MillMachine()
    if isinstance(m, MillMachine):
        m.validate()
        return m
    if isinstance(m, dict):
        return MillMachine.from_dict(m)
    return MillMachine.load(m)


def _gc_io(recs: List[Rec], opt: Dict, mc: MillMachine, warn: List[str]):
    """The I/O for G-code: the `io` option, else the machine's own io, else an io_map record for gcode."""
    io = cell_io.coerce(opt.get("io"))
    if io is None and mc.io is not None:
        io = cell_io.from_dict(mc.io, "machine " + mc.name)
    if io is None:
        m = next((r for r in recs if r.kind == "io_map"), None)
        if m is not None and (m.data.get("io") or {}).get("controller") == "gcode":
            io = cell_io.from_dict(m.data["io"], str(m.data.get("path", "")))
    if io is not None and io.controller != "gcode":
        warn.append("cell I/O '{}' is for {} programs, not gcode: process records post as comments".format(
            io.name, io.controller))
        io = None
    if io is None:
        warn.append("no cell I/O for G-code: spindle, water and tool change post as comments")
    return io


def _gc_build(recs: List[Rec], mc: MillMachine, W, io, tool_length: Optional[float], warn: List[str]):
    """Body items of a G-code program (no header or footer)."""
    from .wiresaw_cnc import _fnum, _num
    dec, rdec = mc.decimals, mc.rotary_decimals
    Lx, Ly, Lz = mc.axes["x"], mc.axes["y"], mc.axes["z"]
    L1, L2 = mc.axes.get("primary"), mc.axes.get("secondary")
    if mc.kinematics == "head" and not mc.tcp and tool_length is None:
        raise GcodeError("a head machine without TCP needs the tool length (option tool_length, mm)")
    tl = float(tool_length or 0.0)
    Wi = np.linalg.inv(np.asarray(W, dtype=float))
    # tips and axes of every pose record, then the rotary solution over all of them
    pidx, pts, hints, note = {}, [], [], ""
    fixed_axis = None if mc.five else mc.axis_of()      # +Z, or the fixed tool axis of a chain without rotary joints
    for k, r in enumerate(recs):
        if r.kind == "comment":
            note = str(r.data.get("text", ""))
        if r.kind in ("movel", "movej") and r.data.get("pose") is not None:
            T = Wi @ np.asarray(r.data["pose"], dtype=float)
            tip, ax = T[:3, 3] * 1000.0, -T[:3, 2] / np.linalg.norm(T[:3, 2])
            if not mc.five:
                tilt = _ang_deg(ax, fixed_axis)
                if tilt > mc.vertical_tol_deg and mc.kinematics == "chain":
                    raise GcodeError("record {} (after '{}'): the tool axis is {:.3f} deg from the fixed tool axis "
                                     "of machine {}, which has no rotary joints.".format(k, note[:60], tilt, mc.name))
                if tilt > mc.vertical_tol_deg:
                    raise GcodeError("record {} (after '{}'): the tool axis is {:.3f} deg from vertical; a 3-axis "
                                     "machine posts only steps with a vertical tool. Post this step on a 5-axis "
                                     "machine definition.".format(k, note[:60], tilt))
                if r.data.get("rotary") is not None:
                    raise GcodeError("record {}: a rotary hint on a machine without rotary axes".format(k))
            pidx[k] = len(pts)
            pts.append((tip, ax, bool(r.data.get("cut"))))
            hints.append(r.data.get("rotary"))
    if mc.five:
        ang, dev, rew = solve_rotary(mc, pts, hints if any(h is not None for h in hints) else None)
        if mc.kinematics == "chain" and dev and max(dev) > 1e-6:
            i = int(np.argmax(dev))
            raise GcodeError("point {}: no exact rotary answer within pole_deg {:g} of a pole of machine {} (the "
                             "tool axis would be {:.6f} deg off). Chain kinematics posts no nearest fit: give the "
                             "record a rotary hint, or lower pole_deg.".format(i, mc.pole_deg, mc.name, dev[i]))
        if dev and max(dev) > 1e-6:
            warn.append("tool axis held near the pole: largest deviation {:.4f} deg (pole_deg {:g})".format(
                max(dev), mc.pole_deg))
    else:
        ang, dev, rew = [(0.0, 0.0)] * len(pts), [0.0] * len(pts), [False] * len(pts)

    proc = cell_io.Process(io)
    items: List[_GItem] = []
    st = {"last": {}, "tip": None, "ang": (0.0, 0.0), "cut": False, "feed": None, "rpm": 0.0, "pocket": None,
          "tool": "", "comp": None, "on": dict(proc.on)}
    feed_default = [None]
    need_approach = [True]

    def snap():
        s = dict(st)
        s["last"] = dict(st["last"])
        s["on"] = dict(proc.on)
        return s

    def add(lines):
        if lines:
            items.append(_GItem(list(lines), snap()))

    def ra(a):
        return round(float(a), rdec)

    # linear travel: every posted block is checked against the limits the machine lists for its linear letters
    lin_limits = [mc.limits.get(L) for L in (Lx, Ly, Lz)]
    tcp_blind = mc.tcp and mc.kinematics == "head" and tool_length is None
    if any(lin_limits) and tcp_blind:
        warn.append("linear travel is not checked: TCP is on and no tool length was given for this head machine")
    lin_joints = getattr(mc, "_lin", None) if mc.kinematics == "chain" else None

    def travel(tip, a, k, safe=False):
        """Refuse (`travel_limit`) when the machine's linear axis values for this block leave the listed limits.
        `safe`: also the safe_z word of an approach (machine coordinates, so not with TCP)."""
        if not any(lin_limits) or tcp_blind:
            return
        V = [float(_num(v, dec)) for v in mc.axis_values(tip, a[0], a[1], tl)]
        vals = [(L, v, lim, ix, "") for L, v, lim, ix in zip((Lx, Ly, Lz), V, lin_limits, (0, 1, 2))]
        if safe and not mc.tcp:
            vals.append((Lz, float(_num(mc.safe_z, dec)), lin_limits[2], 2, " (the safe_z word)"))
        for L, v, lim, ix, what in vals:
            if lim is not None and not lim[0] - 1e-9 <= v <= lim[1] + 1e-9:
                from .machine.refusal import refuse
                raise _gc_refused(refuse(
                    "travel_limit", "record {}: {}{}{} is outside the travel {:g} to {:g} of machine {}".format(
                        k, L, _num(v, dec), what, lim[0], lim[1], mc.name),
                    joint=lin_joints[ix] if lin_joints else L, word=L, value=v, lo=float(lim[0]), hi=float(lim[1]),
                    record=k))

    def words(X, a, force_all=False):
        vals = [(Lx, _num(X[0], dec)), (Ly, _num(X[1], dec)), (Lz, _num(X[2], dec))]
        if mc.five:
            vals += [(L1, _num(a[0], rdec)), (L2, _num(a[1], rdec))]
        w = [L + s for L, s in vals if st["last"].get(L) != s]
        if not w or force_all:
            w = [L + s for L, s in vals]
        for L, s in vals:
            st["last"][L] = s
        return w

    def fword(feed, dist, drot):
        if mc.feed_mode == "G94":
            if st["feed"] != feed:
                st["feed"] = feed
                return ["F" + _fnum(feed, 3)]
            return []
        st["feed"] = feed
        if dist > 1e-9:
            t = dist / feed
        elif drot > 1e-9:
            if not mc.rotary_feed_deg_min:
                raise GcodeError("G93 with a rotary-only move needs rotary_feed_deg_min in the machine definition")
            t = drot / float(mc.rotary_feed_deg_min)
        else:
            t = 1e-6
        return ["F" + _fnum(1.0 / t, 5)]

    def approach(tip, a, why, k):
        a = (ra(a[0]), ra(a[1]))
        travel(tip, a, k, safe=True)
        X = mc.to_machine(tip, a[0], a[1], tl)
        lines = [_gc_comment(why), "G0 {}{}".format(Lz, _num(mc.safe_z, dec))]
        st["last"][Lz] = _num(mc.safe_z, dec)
        if mc.five:
            lines.append("G0 {}{} {}{}".format(L1, _num(a[0], rdec), L2, _num(a[1], rdec)))
            st["last"][L1], st["last"][L2] = _num(a[0], rdec), _num(a[1], rdec)
        lines.append("G0 {}{} {}{}".format(Lx, _num(X[0], dec), Ly, _num(X[1], dec)))
        st["last"][Lx], st["last"][Ly] = _num(X[0], dec), _num(X[1], dec)
        st["cut"] = False
        return lines

    def move(rec, k):
        i = pidx[k]
        tip, ax, cut = pts[i]
        a = (ra(ang[i][0]), ra(ang[i][1]))
        lines = []
        approached = need_approach[0] or rew[i]
        if need_approach[0]:
            lines += approach(tip, a, "approach", k)
            need_approach[0] = False
        elif rew[i]:
            warn.append("rotary rewind at record {}: retract, turn, re-enter".format(k))
            lines += approach(tip, a, "rewind: rotary axis out of travel, retract and turn", k)
        if not cut:
            travel(tip, a, k)
            X = mc.to_machine(tip, a[0], a[1], tl)
            lines.append(" ".join(["G0"] + words(X, a)))
            st["cut"] = False
        else:
            v = rec.data.get("v")
            feed = float(v) * 60.0 if v else feed_default[0]
            if not feed or feed <= 0:
                raise GcodeError("record {}: a cutting move without a feed".format(k))
            prev_tip, prev_a = st["tip"], st["ang"]
            subs = [(tip, a)]
            # after an approach the machine stands over this point at safe_z with the rotary axes already turned: the
            # move is the plunge from there, not a path from the last tip. Until 2026-11-28 the block was split from
            # the last tip and angles, and its G93 inverse time came from the distance to the last tip (or, with no
            # last tip, from no distance at all) instead of the length of the block that is posted.
            if approached:
                Xs = mc.to_machine(tip, a[0], a[1], tl)
                prev_tip = mc.from_machine(np.array([Xs[0], Xs[1], float(mc.safe_z)]), a[0], a[1], tl)
                prev_a = a
            if mc.five and not mc.tcp and mc.max_rotary_step_deg and prev_tip is not None and not approached:
                step = max(abs(a[0] - prev_a[0]), abs(a[1] - prev_a[1]))
                nsub = int(math.ceil(step / mc.max_rotary_step_deg)) if step > mc.max_rotary_step_deg else 1
                if nsub > 1:   # tip on the straight line, angles interpolated: the machine follows the line
                    subs = [(prev_tip + (tip - prev_tip) * (s / nsub),
                             (ra(prev_a[0] + (a[0] - prev_a[0]) * s / nsub),
                              ra(prev_a[1] + (a[1] - prev_a[1]) * s / nsub))) for s in range(1, nsub + 1)]
            p_tip, p_a = prev_tip, prev_a
            for s_tip, s_a in subs:
                travel(s_tip, s_a, k)
                X = mc.to_machine(s_tip, s_a[0], s_a[1], tl)
                dist = float(np.linalg.norm(s_tip - p_tip)) if p_tip is not None else 0.0
                drot = max(abs(s_a[0] - p_a[0]), abs(s_a[1] - p_a[1]))
                w = words(X, s_a)
                lines.append(" ".join(["G1"] + w + fword(feed, dist, drot)))
                p_tip, p_a = s_tip, s_a
            st["cut"] = True
        st["tip"], st["ang"] = tip, a
        return lines

    def arc_run(k):
        """Fit an arc from the current tip through the following cutting records (same feed, nothing between)."""
        if not mc.arcs or st["tip"] is None or need_approach[0] or not st["cut"]:
            return None
        v = recs[k].data.get("v")
        run = []
        j = k
        while j < len(recs) and len(run) < 500:
            r = recs[j]
            if r.kind != "movel" or not r.data.get("cut") or j not in pidx or r.data.get("v") != v:
                break
            run.append(j)
            j += 1
        if len(run) < 2:
            return None
        P = np.array([st["tip"]] + [pts[pidx[j]][0] for j in run])
        best = None
        e = 2
        while e < len(P):
            f = _arc_fit(P[:e + 1], mc.arc_tol, mc.arc_min_radius, mc.arc_max_radius)
            if f is None:
                break
            best = (e, f)
            e += 1
        if best is None:
            return None
        e, (plane, c, ccw, sweep, rad) = best
        feed = float(v) * 60.0 if v else feed_default[0]
        if not feed or feed <= 0:
            raise GcodeError("record {}: a cutting move without a feed".format(k))
        return run[e - 1], [arc_block(P[0], P[1:e + 1], plane, c, ccw, sweep, rad, feed, k)]

    def arc_block(p0, ends, plane, c, ccw, sweep, rad, feed, k) -> str:
        """The G2/G3 block of an arc from the current position about centre c to ends[-1], after the travel check of
        the points it passes (`ends`) and its extremes along the plane's two axes."""
        start = np.array([float(st["last"][Lx]), float(st["last"][Ly]), float(st["last"][Lz])])
        end = ends[-1]
        if any(lin_limits):     # the points the arc replaces and its extremes along the plane's two axes
            ia, ib = {"G17": (0, 1), "G18": (2, 0), "G19": (1, 2)}[plane]
            t0 = math.atan2(p0[ib] - c[ib], p0[ia] - c[ia])
            lo_t, hi_t = min(t0, t0 + sweep), max(t0, t0 + sweep)
            for m in range(int(math.ceil(lo_t / (math.pi / 2))), int(math.floor(hi_t / (math.pi / 2))) + 1):
                Q = c.copy()
                Q[ia] += rad * math.cos(m * math.pi / 2)
                Q[ib] += rad * math.sin(m * math.pi / 2)
                travel(Q, (0.0, 0.0), k)
            for Pk in ends:
                travel(Pk, (0.0, 0.0), k)
        off = c - start
        ow = {"G17": [("I", 0), ("J", 1)], "G18": [("I", 0), ("K", 2)], "G19": [("J", 1), ("K", 2)]}[plane]
        w = words(end, (0.0, 0.0))
        line = " ".join([plane, "G3" if ccw else "G2"] + w + [L + _num(off[ix], dec) for L, ix in ow] +
                        fword(feed, abs(sweep) * rad, 0.0))
        st["tip"] = end
        st["cut"] = True
        return line

    def circle(k) -> List[str]:
        """A movec record (pose_via, pose) as one G2/G3 block: from the current tip through the via point to the end
        point, in the XY, ZX or YZ plane of a machine that fits arcs. Anything else refuses the post (claim C3)."""
        r, d = recs[k], recs[k].data

        def no(why):
            return GcodeRecordNotPosted("G-code", k, r.kind, why)
        if not mc.arcs:
            raise no("is a circular move, and machine {} posts no G2/G3 (arcs false)".format(mc.name))
        if d.get("pose") is None or d.get("pose_via") is None:
            raise no("is a circular move without pose and pose_via")
        if st["tip"] is None or need_approach[0]:
            raise no("is a circular move with no start point: a linear move with a pose must come before it")
        pts3 = [np.asarray(st["tip"], dtype=float)]
        for key in ("pose_via", "pose"):
            T = Wi @ np.asarray(d[key], dtype=float)
            tilt = _ang_deg(-T[:3, 2] / np.linalg.norm(T[:3, 2]), fixed_axis)
            if tilt > mc.vertical_tol_deg:
                raise no("has its {} tool axis {:.3f} deg from vertical; a 3-axis arc keeps the tool vertical".format(
                    key, tilt))
            pts3.append(T[:3, 3] * 1000.0)
        for plane, (a, b, n) in (("G17", (0, 1, 2)), ("G18", (2, 0, 1)), ("G19", (1, 2, 0))):
            if max(abs(p[n] - pts3[0][n]) for p in pts3) <= 1e-6:
                break
        else:
            raise no("is not in the XY, ZX or YZ plane of the machine (G17, G18, G19)")
        (x0, y0), (x1, y1), (x2, y2) = [(p[a], p[b]) for p in pts3]
        dd = 2 * (x0 * (y1 - y2) + x1 * (y2 - y0) + x2 * (y0 - y1))
        if abs(dd) < 1e-9:
            raise no("has its start, via and end points on one line")
        s0, s1, s2 = x0 * x0 + y0 * y0, x1 * x1 + y1 * y1, x2 * x2 + y2 * y2
        cx = (s0 * (y1 - y2) + s1 * (y2 - y0) + s2 * (y0 - y1)) / dd
        cy = (s0 * (x2 - x1) + s1 * (x0 - x2) + s2 * (x1 - x0)) / dd
        rad = math.hypot(x0 - cx, y0 - cy)
        if not mc.arc_min_radius <= rad <= mc.arc_max_radius:
            raise no("has radius {:.4f} mm, outside the machine's arc radius {:g} to {:g} mm".format(
                rad, mc.arc_min_radius, mc.arc_max_radius))
        th = [math.atan2(y - cy, x - cx) for x, y in ((x0, y0), (x1, y1), (x2, y2))]
        tv, te = (th[1] - th[0]) % (2 * math.pi), (th[2] - th[0]) % (2 * math.pi)
        if te < 1e-9:
            raise no("ends where it starts")
        ccw = tv < te
        sweep = te if ccw else -(2 * math.pi - te)
        v = d.get("v")
        feed = float(v) * 60.0 if v else feed_default[0]
        if not feed or feed <= 0:
            raise GcodeError("record {}: a cutting move without a feed".format(k))
        c3 = pts3[0].copy()
        c3[a], c3[b] = cx, cy
        return [arc_block(pts3[0], pts3[1:], plane, c3, ccw, sweep, rad, feed, k)]

    k = 0
    while k < len(recs):
        r = recs[k]
        d = r.data
        if r.kind == "start":
            add([_gc_comment("program {}".format(d.get("name", "lithocam")))])
        elif r.kind == "end":
            lines = _gc_ops(_end_ops(proc, {"warnings": warn}), mc, warn)
            lines.append("G0 {}{}".format(Lz, _num(mc.safe_z, dec)))
            if st["comp"] and mc.comp_cancel:
                lines.append(mc.comp_cancel)
            add(lines)
        elif r.kind in ("comment", "tool"):
            add([_gc_comment(d.get("text", "tool {}".format(d.get("id", ""))))])
        elif r.kind in PROCESS_KINDS:
            if r.kind == "spindle":
                st["rpm"] = float(d.get("rpm") or 0.0)
            if r.kind == "spindle" and d.get("reverse") and d.get("on", True):
                # tapping: M4 runs the spindle counter-clockwise (reverse); M3 again for the next forward run
                lines = ["M4 S{:g}".format(st["rpm"])]
                proc.on["spindle"] = True
                st["rev"] = True
            elif r.kind == "spindle" and st.get("rev") and d.get("on", True) and (d.get("rpm") or 0) > 0:
                lines = ["M3 S{:g}".format(st["rpm"])]
                proc.on["spindle"] = True
                st["rev"] = False
            else:
                if r.kind == "spindle":
                    st["rev"] = False
                ops = proc.ops(r.kind, d)
                lines = _gc_ops(ops, mc, warn)
            if r.kind == "tool_change":
                tid = str(d.get("id", ""))
                st["tool"] = tid
                pk = io.pocket(tid) if io is not None else None
                st["pocket"] = pk
                tmpl = mc.tcp_on if mc.tcp else mc.length_comp
                if tmpl:
                    if "{pocket}" in tmpl and pk is None:
                        # a wrong active tool length drives the tool into the stone: no machine post without the
                        # compensation (claim C3); a simulation-only program (name ..._SIMONLY) keeps the warning
                        field = "tool_change.pockets.{} in the cell I/O (the machine file's io or the io option)".format(
                            tid)
                        if not str(recs[0].data.get("name", "")).endswith("_SIMONLY"):
                            raise GcodeRecordNotPosted("G-code", k, r.kind, "has no tool length compensation: the "
                                                       "{} template needs the pocket number of tool {}. Enter {}, "
                                                       "or post SIMULATION ONLY".format(
                                                           "TCP" if mc.tcp else "length_comp", tid, field))
                        w = "SIMULATION ONLY: no tool length compensation for {}: enter {}".format(tid, field)
                        warn.append(w)
                        lines.append(_gc_comment(w))
                    else:
                        lines.append(tmpl.format(pocket=pk, tool=tid))
                        st["comp"] = lines[-1]
                need_approach[0] = True
            add(lines)
        elif r.kind == "dwell":
            add(_gc_ops([("dwell", float(d.get("seconds", 0.0)))], mc, warn))
        elif r.kind == "pause":
            s = float(d.get("seconds", -1))
            add(_gc_ops([("dwell", s)] if s >= 0 else [("message", d.get("text") or "paused: continue when ready")],
                        mc, warn))
        elif r.kind == "speed":
            if d.get("linear"):
                feed_default[0] = float(d["linear"]) * 60.0
        elif r.kind in ("movel", "movej") and k in pidx:
            fit = arc_run(k) if r.kind == "movel" and d.get("cut") else None
            if fit is not None:
                k_last, lines = fit
                add(lines)
                k = k_last + 1
                continue
            add(move(r, k))
        elif r.kind in ("movel", "movej"):
            need_approach[0] = True       # a robot joint move: the machine retracts and approaches the next point
        elif r.kind == "io_map":
            pass
        elif r.kind == "movec":
            add(circle(k))
        elif r.kind == "table" and d.get("driven") == "io":
            add(_gc_ops(_table_ops(r, "G-code", k, ("mcode", "call", "dwell", "message", "comment"),
                                   GcodeRecordNotPosted), mc, warn))
        elif r.kind == "table" and d.get("driven") in (None, "operator"):   # the operator turns it: a program stop
            add(_gc_ops([("message", "turn the table to {:.1f} deg, then cycle start".format(
                float(d.get("deg", 0.0))))], mc, warn))
        else:   # claim C3: never a comment in place of a motion, an I/O action or a safety check
            why = {"table": "drives the table as an external axis ({}); this G-code writer posts no table axis".format(
                       d.get("driven")),
                   "tool_length": "is a manual tool length check; G-code here has no operator entry to compare the "
                                  "measured length: post it with the KRL, RAPID or URScript writer",
                   "io_set": "sets a digital output; G-code cell I/O has no ports, only M-code actions",
                   "io_wait": "waits for a digital input; the G-code read-back models no input wait",
                   "call": "calls a routine; the G-code read-back models no subprogram call in the body",
                   "gripper": "drives a gripper; G-code has no gripper statement"}.get(r.kind, "")
            raise GcodeRecordNotPosted("G-code", k, r.kind, why)
        k += 1
    return items


_GC_MOTION = re.compile(r"(?:N\d+\s*)?(?:G0?[0-3]\b|[XYZABC][-+\d.])", re.I)
_GC_VARYING = re.compile(r"\((?:lithocam .* file \d+/\d+|.* part \d+/\d+|continue from file \d+)\)$")


def gcode_header_block(lines) -> List[str]:
    """The header comment lines of a G-code text or line list (round 9): every "( ... )" comment line before the
    first motion block, the per-file "file k/n", "part k/n" and "continue" lines excepted."""
    lines = lines.split("\n") if isinstance(lines, str) else lines
    out: List[str] = []
    for ln in lines:
        s = re.sub(r"^N\d+\s*", "", ln.strip())
        if _GC_MOTION.match(s):
            break
        if s.startswith("(") and s.endswith(")") and not _GC_VARYING.match(s) and s not in out:
            out.append(s)
    return out


def _gc_header(mc: MillMachine, io, name: str, k: int, n: int, number: Optional[int]) -> List[str]:
    h = []
    if number is not None:
        h.append("O{:04d}".format(number))
    h.append(_gc_comment("lithocam {} file {}/{}".format(name, k, n)))
    h.append(_gc_comment("machine {} kinematics {} tcp {}".format(mc.name, mc.kinematics, "on" if mc.tcp else "off")))
    h.append(_gc_comment(ALPHA_BANNER))          # every file (owner decision 2026-12-07; _gcode_unaccounted requires it)
    if mc.placeholder:
        h.append(_gc_comment("WARNING: PLACEHOLDER machine definition, set every value for your machine"))
    if io is not None and io.placeholder:
        h.append(_gc_comment("WARNING: PLACEHOLDER I/O values, set for your machine"))
    h += list(mc.header)
    h.append("G21 G90 " + mc.feed_mode)
    return h


def _gc_resume(mc: MillMachine, io, s: Dict, warn: List[str]) -> List[str]:
    """Start of a continuation file: tool length, drives and water back on, approach to the last position."""
    from .wiresaw_cnc import _fnum, _num
    out = []
    if s.get("comp"):
        out.append(s["comp"])
    if io is not None:
        for drive in ("spindle", "wire"):
            if s["on"].get(drive):
                out += _gc_ops(io.drive_on(drive, s["rpm"] if drive == "spindle" else 0.0, False, s["tool"]), mc,
                               warn)
        for sw in ("water", "air"):
            if s["on"].get(sw):
                out += _gc_ops(io.switch(sw, True), mc, warn)
    elif any(s["on"].values()):
        out.append(_gc_comment("drives were on: no cell I/O to restart them"))
    last = s["last"]
    Lx, Ly, Lz = mc.axes["x"], mc.axes["y"], mc.axes["z"]
    if all(L in last for L in (Lx, Ly, Lz)):
        out.append("G0 {}{}".format(Lz, _num(mc.safe_z, mc.decimals)))
        if mc.five:
            L1, L2 = mc.axes["primary"], mc.axes["secondary"]
            out.append("G0 {}{} {}{}".format(L1, last.get(L1, "0"), L2, last.get(L2, "0")))
        out.append("G0 {}{} {}{}".format(Lx, last[Lx], Ly, last[Ly]))
        if s["cut"] and s["feed"]:
            pre = ["G94"] if mc.feed_mode == "G93" else []
            out += pre + ["G1 {}{} F{}".format(Lz, last[Lz], _fnum(s["feed"], 3))]
            if mc.feed_mode == "G93":
                out.append("G93")
        else:
            out.append("G0 {}{}".format(Lz, last[Lz]))
    return out


def _gc_stop(mc: MillMachine, io, s: Dict, warn: List[str]) -> List[str]:
    out = []
    for k in ("spindle", "wire"):
        if s["on"].get(k):
            out += _gc_ops(io.drive_off(k) if io is not None else cell_io.no_io_ops(k, {"on": False}), mc, warn)
    for k in ("water", "air"):
        if s["on"].get(k):
            out += _gc_ops(io.switch(k, False) if io is not None else cell_io.no_io_ops(k, {"on": False}), mc, warn)
    out.append("G0 {}{}".format(mc.axes["z"], "{:.{}f}".format(mc.safe_z, mc.decimals)))
    if s.get("comp") and mc.comp_cancel:
        out.append(mc.comp_cancel)
    return out


def write_gcode(recs: List[Rec], machine=None, work_frame=None, io=None, tool_length: Optional[float] = None,
                warnings: Optional[List[str]] = None, name: Optional[str] = None) -> List[str]:
    """ISO G-code of a record stream for a milling machine, one text per file (see `_write_gcode` for the options).
    Before the texts are returned they are scanned with the read-back's own word rules (`readback_words`): a word
    the read-back does not model, from a header, a footer, a compensation template or a cell I/O action, is refused
    here (GcodeError with the typed refusal `gcode_not_modelled`). Nothing is posted that the gate cannot read."""
    recs = checked_waits(recs, "gcode", GcodeRecordNotPosted)   # round 7 audit: G4 P-1, G4 Pnan, G4 Pinf posted
    try:       # round 7: an ASCII program name
        check_program_name(name or (recs[0].data.get("name", "lithocam") if recs and recs[0].kind == "start"
                                    else "lithocam"), "gcode")
    except ValueError as e:
        raise GcodeError(str(e)) from None
    texts = _write_gcode(recs, machine, work_frame, io, tool_length, warnings, name)
    try:       # comments in ASCII, nothing else non-ASCII
        texts = [ascii_program(t, "gcode", warnings) for t in texts]
    except ValueError as e:
        raise GcodeError(str(e)) from None
    mc = _gc_machine({"machine": machine})
    for _ in _rb_blocks(texts, mc, _gc_io(list(recs), {"io": io}, mc, [])):
        pass
    return texts


def _write_gcode(recs: List[Rec], machine=None, work_frame=None, io=None, tool_length: Optional[float] = None,
                 warnings: Optional[List[str]] = None, name: Optional[str] = None) -> List[str]:
    """ISO G-code of a record stream for a milling machine, one text per file. With `max_lines` the program is split:
    "subprograms" gives a main program (M98 P calls) followed by the subprograms; "files" gives standalone files,
    each continuation restarting the drives and approaching the last position from safe_z.
    `machine`: MillMachine, dict or JSON path (default: generic 3-axis). `work_frame`: 4x4 work frame in the robot
    base (m) that the record poses are expressed against. `io`: cell I/O for the M-codes (default: the machine's io).
    `tool_length`: mm, for a head machine without TCP."""
    from .wiresaw_cnc import _numbered
    warn = warnings if warnings is not None else []
    mc = _gc_machine({"machine": machine})
    recs = list(recs)
    if not recs or recs[0].kind != "start":
        recs.insert(0, Rec("start", {"name": "lithocam"}))
    if recs[-1].kind != "end":
        recs.append(Rec("end"))
    name = name or str(recs[0].data.get("name", "lithocam"))
    io_ = _gc_io(recs, {"io": io}, mc, warn)
    W = np.asarray(work_frame if work_frame is not None else np.eye(4), dtype=float)
    items = _gc_build(recs, mc, W, io_, tool_length, warn)
    if mc.max_lines is None:
        lines = _gc_header(mc, io_, name, 1, 1, mc.program_number)
        for it in items:
            lines += it.lines
        lines += mc.footer
        return ["\n".join(_numbered(lines, mc.line_numbers)) + "\n"]
    # split. Round 9 (owner rule): the header comment block (the header's machine and WARNING lines, the plan's
    # comments before the first motion) goes on the main program and on every file or subprogram
    hdr = gcode_header_block(_gc_header(mc, io_, name, 1, 1, None) + [ln for it in items for ln in it.lines])
    parts: List[List[_GItem]] = []
    if mc.split == "subprograms":
        cap = mc.max_lines - 3 - len(hdr)
    else:
        worst = len(_gc_header(mc, io_, name, 99, 99, mc.program_number)) + len(mc.footer) + len(hdr)
        cap = mc.max_lines - worst - 24       # room for the resume and stop blocks
    if cap < 4:
        raise GcodeError("max_lines {} is too small for this machine's header and footer".format(mc.max_lines))
    cur: List[_GItem] = []
    used = 0
    for it in items:
        if len(it.lines) > cap:
            raise GcodeError("one block group has {} lines, more than the split allows".format(len(it.lines)))
        if cur and used + len(it.lines) > cap:
            cut = len(cur) - 1
            if mc.split == "files":   # prefer a split where the tool is out of the cut
                for jj in range(len(cur) - 1, max(-1, len(cur) - 1 - 200), -1):
                    if not cur[jj].state["cut"]:
                        cut = jj
                        break
            parts.append(cur[:cut + 1])
            cur = cur[cut + 1:]
            used = sum(len(x.lines) for x in cur)
        cur.append(it)
        used += len(it.lines)
    if cur:
        parts.append(cur)
    texts = []
    if mc.split == "subprograms":
        main = _gc_header(mc, io_, name, 1, len(parts) + 1, mc.program_number)
        main += [h for h in hdr if h not in main]
        main += ["M98 P{}".format(mc.sub_number + k) for k in range(1, len(parts) + 1)] + list(mc.footer)
        if len(main) > mc.max_lines:
            raise GcodeError("the main program needs {} lines for {} subprograms, more than max_lines".format(
                len(main), len(parts)))
        texts.append("\n".join(_numbered(main, mc.line_numbers)) + "\n")
        for k, part in enumerate(parts, start=1):
            lines = ["O{}".format(mc.sub_number + k), _gc_comment("{} part {}/{}".format(name, k, len(parts)))]
            body = [ln for it in part for ln in it.lines]
            lines += [h for h in hdr if h not in gcode_header_block(body)] + body
            lines.append("M99")
            texts.append("\n".join(_numbered(lines, mc.line_numbers)) + "\n")
        return texts
    for k, part in enumerate(parts, start=1):
        num = None if mc.program_number is None else mc.program_number + k - 1
        lines = _gc_header(mc, io_, name, k, len(parts), num)
        body = [ln for it in part for ln in it.lines]
        lines += [h for h in hdr if h not in lines and h not in gcode_header_block(body)]
        if k > 1:
            lines += [_gc_comment("continue from file {}".format(k - 1))] + _gc_resume(mc, io_, parts[k - 2][-1].state,
                                                                                      warn)
        for it in part:
            lines += it.lines
        if k < len(parts):
            lines += _gc_stop(mc, io_, part[-1].state, warn)
        lines += list(mc.footer)
        if len(lines) > mc.max_lines:
            raise GcodeError("file {} has {} lines, more than max_lines {}".format(k, len(lines), mc.max_lines))
        texts.append("\n".join(_numbered(lines, mc.line_numbers)) + "\n")
    return texts


def _gcode(recs: List[Rec], opt: Dict) -> str:
    texts = write_gcode(recs, opt.get("machine"), opt.get("work_frame"), opt.get("io"), opt.get("tool_length"),
                        opt.get("warnings"))
    return "".join(texts)


# ---------------------------------------------------------------- G-code read-back
@dataclass
class GPoint:
    kind: str                     # "rapid" | "line" | "arc"
    tip: np.ndarray               # part frame, mm
    axis: np.ndarray              # tool axis, tip to holder
    angles: Tuple[float, float]
    file: int
    block: int
    arc: Optional[Tuple] = None   # (centre, normal, start, ccw) for G2/G3


# The words the read-back models. Every other G or M number, and every other word letter, is refused: the gate does
# not pass a program it cannot follow (docs/CELL_IO.md, "Read-back gate"). Until 2026-11-28 the reader acted on G0 to
# G3 and G17 to G19 and ignored the rest, so a G91 line (incremental moves) passed the gate.
_RB_G = frozenset((0.0, 1.0, 2.0, 3.0, 4.0, 17.0, 18.0, 19.0, 21.0, 40.0, 80.0, 90.0, 93.0, 94.0))
_RB_M = frozenset((0.0, 2.0, 3.0, 4.0, 5.0, 30.0, 98.0, 99.0))
_RB_OFFSETS = frozenset((54.0, 55.0, 56.0, 57.0, 58.0, 59.0))
_RB_LETTERS = frozenset("FSTHDPOIJK")


def _rb_parse(template):
    """Blocks of a template line of a machine file or a cell I/O action, placeholders replaced by 0."""
    import re
    from .wiresaw_cnc import parse_gcode
    return parse_gcode(re.sub(r"\{[^{}]*\}", "0", str(template)))


def _rb_codes(templates, letter: str) -> set:
    out = set()
    for t in templates:
        if t:
            for b in _rb_parse(t):
                out.update(round(v, 3) for v in (b.g if letter == "G" else b.m))
    return out


# G numbers with a meaning of their own that a compensation template cannot give another one: units, reference
# return, local and machine coordinates, incremental mode, origin shift, data setting, cutter compensation, scaling,
# rotation, polar mode, macro calls, canned cycles.
_RB_NEVER_COMP = frozenset([10.0, 15.0, 16.0, 20.0, 28.0, 30.0, 41.0, 42.0, 51.0, 52.0, 53.0, 65.0, 66.0, 68.0, 91.0,
                            92.0] + [float(k) for k in range(73, 90)])


def _rb_comp(template) -> List[float]:
    """The compensation code of a template line (tcp_on, length_comp, comp_cancel): its first G number that is not
    a general word, a work offset or a word of _RB_NEVER_COMP. Every further G number of the line is checked like
    any other word. A line that switches compensation with an M word is not modelled."""
    for b in (_rb_parse(template) if template else []):
        for g in b.g:
            g = round(g, 3)
            if g not in _RB_G and g not in _RB_OFFSETS and g not in _RB_NEVER_COMP:
                return [g]
    return []


def _rb_io_m(io) -> set:
    """M numbers that stand in an action of a G-code cell I/O definition (mcode, call and template texts)."""
    found: List[str] = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("mcode", "call", "template") and isinstance(v, str):
                    found.append(v)
                else:
                    walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    if io is not None and io.controller == "gcode":
        walk(io.data)
    return _rb_codes(found, "M")


def _rb_io(io, mc: "MillMachine"):
    io = cell_io.coerce(io)
    if io is None and mc.io is not None:
        io = cell_io.from_dict(mc.io, "machine " + mc.name)
    return io


def readback_words(machine=None, io=None) -> Dict[str, List]:
    """The words the G-code read-back accepts for a machine file: every other G or M number and every other word
    letter is refused with `gcode_not_modelled`.
      g             modelled or neutral for every machine: G0 G1 (and G2 G3 when the file fits arcs), G4, G17 G18
                    G19, G21 (mm), G40 (cutter compensation off), G80 (cycle off), G90 (absolute), G93 G94
      work_offsets  the work offsets G54 to G59 that stand in the file's header (the program zero is that offset)
      comp_on       the compensation code of the file's line (tcp_on with TCP, else length_comp), see _rb_comp
      comp_off      the code of comp_cancel; motion after it, when compensation was on, is refused
      m             M0, M2, M30, M3, M4, M5, M98, M99 and the M numbers in the actions of the cell I/O
      letters       the machine's axis letters and F S T H D P O I J K (I J K on arc blocks only)"""
    mc = _gc_machine({"machine": machine})
    io = _rb_io(io, mc)
    return {"g": sorted(g for g in _RB_G if mc.arcs or g not in (2.0, 3.0)),
            "work_offsets": sorted(_rb_codes(mc.header, "G") & _RB_OFFSETS),
            "comp_on": _rb_comp(mc.tcp_on if mc.tcp else mc.length_comp),
            "comp_off": _rb_comp(mc.comp_cancel),
            "m": sorted(_RB_M | _rb_io_m(io)),
            "letters": sorted(set(mc.axes.values()) | _RB_LETTERS)}


def _rb_blocks(texts, mc: "MillMachine", io=None):
    """The blocks of the program files in run order as (file, block, motion mode, plane), each checked against the
    words the read-back models. A block it cannot follow raises GcodeError (`gcode_not_modelled`)."""
    from .machine.refusal import refuse
    from .wiresaw_cnc import parse_gcode
    if isinstance(texts, str):
        texts = [texts]
    W = readback_words(mc, io)
    ok_g = set(W["g"]) | set(W["work_offsets"])
    on, off, ok_m = set(W["comp_on"]), set(W["comp_off"]), set(W["m"])
    axis = set(mc.axes.values())
    mode, plane = None, 17
    comp = cancelled = False
    calls: List[int] = []

    def no(fi, b, what, word):
        text = b.text if b is not None else ""
        return _gc_refused(refuse(
            "gcode_not_modelled", "file {} line {}{}: {}. The read-back does not model it and refuses the "
            "program".format(fi + 1, (b.index + 1) if b is not None else 0, " ({})".format(text[:60]) if text else "",
                             what), file=fi, line=(b.index + 1) if b is not None else 0, word=word, block=text))

    def num(v):
        return "{:g}".format(v)
    for fi, text in enumerate(texts):
        blocks = parse_gcode(text)
        ended = None
        if fi >= 1 and calls:
            want = calls[fi - 1] if fi - 1 < len(calls) else None
            if want is None or not blocks or blocks[0].words.get("O") != want:
                raise no(fi, blocks[0] if blocks else None, "this file is not the subprogram that call {} of the "
                         "main program names ({})".format(fi, "O{}".format(want) if want is not None else "none"),
                         "O")
        for b in blocks:
            gs, ms = [round(g, 3) for g in b.g], [round(m, 3) for m in b.m]
            for g in gs:
                if g in (0.0, 1.0, 2.0, 3.0) and g in ok_g:
                    mode = int(g)
                elif g in (17.0, 18.0, 19.0):
                    plane = int(g)
                elif g in ok_g:
                    pass
                elif g in on:
                    comp = True
                elif g in off:
                    cancelled, comp = cancelled or comp, False
                elif g in (2.0, 3.0):
                    raise no(fi, b, "G{} is an arc, and machine {} fits no arcs".format(num(g), mc.name), "G" + num(g))
                else:
                    raise no(fi, b, "G{} is not a word this machine file and the writer use".format(num(g)),
                             "G" + num(g))
            for m in ms:
                if m not in ok_m:
                    raise no(fi, b, "M{} is not a word of the writer or of the cell I/O".format(num(m)), "M" + num(m))
            for k in b.words:
                if k not in axis and k not in _RB_LETTERS:
                    raise no(fi, b, "the word {} is not an axis of machine {} or a word of the writer".format(
                        k, mc.name), k)
            moves = any(k in axis for k in b.words)
            if any(k in b.words for k in "IJK") and (mode not in (2, 3) or not moves):
                raise no(fi, b, "an arc centre word outside an arc block", "IJK")
            if 98.0 in ms:
                if fi != 0 or len(texts) < 2 or "P" not in b.words or moves:
                    raise no(fi, b, "a subprogram call is modelled only in the main program, as M98 P<number> "
                             "alone, with the subprograms given as the following files", "M98")
                calls.append(int(b.words["P"]))
            if 99.0 in ms and (fi == 0 or not calls):
                raise no(fi, b, "M99 outside a subprogram file", "M99")
            if moves:
                if 4.0 in gs:
                    raise no(fi, b, "an axis word in a dwell block", "G4")
                if ended is not None:
                    raise no(fi, b, "motion after the program end M{}".format(num(ended)), "M" + num(ended))
                if mode is None:
                    raise no(fi, b, "axis words before any G0 or G1", "axis")
                if cancelled and not comp:
                    raise no(fi, b, "motion after the tool compensation of the program was cancelled", "comp")
                if fi == 0 and calls:
                    raise no(fi, b, "motion in the main program after a subprogram call", "M98")
            for m in ms:
                if m in (2.0, 30.0, 99.0):
                    ended = m
            yield fi, b, mode, plane
    if calls and len(texts) - 1 != len(calls):
        raise no(0, None, "the main program calls {} subprograms and {} files follow it".format(
            len(calls), len(texts) - 1), "M98")


def gcode_points(texts, machine=None, tool_length: Optional[float] = None, io=None) -> List[GPoint]:
    """Tip and tool axis after every motion block, by forward kinematics of the programmed axes. `texts`: one
    program or a list of files in run order (a subprogram split: main first, then the subprograms).
    The reader models the words of `readback_words` and refuses every other one (GcodeError with the typed
    refusal `gcode_not_modelled`): G91, G20, G92, G52, a work offset the file does not state, G41, G43 without a
    compensation template, a canned cycle, an unknown G or M number, an axis letter the machine does not have.
    `io`: the cell I/O whose M-codes the program may hold (default: the machine's own io)."""
    mc = _gc_machine({"machine": machine})
    if isinstance(texts, str):
        texts = [texts]
    L = mc.axes
    pos: Dict[str, float] = {}
    out: List[GPoint] = []
    tl = float(tool_length or 0.0)
    normals = {17: np.array([0.0, 0.0, 1.0]), 18: np.array([0.0, 1.0, 0.0]), 19: np.array([1.0, 0.0, 0.0])}
    letters = set(L.values())
    for fi, b, mode, plane in _rb_blocks(texts, mc, io):
        if not any(k in letters for k in b.words):
            continue
        start = dict(pos)
        for k, v in b.words.items():
            if k in letters:
                pos[k] = v
        if not all(L[a] in pos for a in ("x", "y", "z")):
            continue
        a1 = pos.get(L.get("primary", ""), 0.0) if mc.five else 0.0
        a2 = pos.get(L.get("secondary", ""), 0.0) if mc.five else 0.0
        X = np.array([pos[L["x"]], pos[L["y"]], pos[L["z"]]])
        tip = mc.from_machine(X, a1, a2, tl)
        arc = None
        if mode in (2, 3):
            s = np.array([start.get(L["x"], 0.0), start.get(L["y"], 0.0), start.get(L["z"], 0.0)])
            c = s + np.array([b.words.get("I", 0.0), b.words.get("J", 0.0), b.words.get("K", 0.0)])
            n = normals[plane]
            c = c - n * (n @ (c - s))      # the offset normal to the plane is zero
            arc = (c, n, s, mode == 3)
        out.append(GPoint({0: "rapid", 1: "line"}.get(mode, "arc"), tip, mc.axis_of(a1, a2), (a1, a2), fi,
                          b.index, arc))
    return out


def _on_arc(g: GPoint, p, tol: float) -> Optional[float]:
    c, n, s, ccw = g.arc
    p = np.asarray(p, dtype=float)
    if abs(n @ (p - s)) > tol:
        return None
    r = np.linalg.norm(s - c)
    v = (p - c) - n * (n @ (p - c))
    err = abs(np.linalg.norm(v) - r)
    if err > tol:
        return None

    def ang(x):   # angle from the start, along the arc direction, 0..2pi
        a, b = s - c, x - c
        t = math.atan2(float(n @ np.cross(a, b)), float(a @ b))
        t = t if ccw else -t
        return t % (2 * math.pi)
    return err if ang(p) <= ang(g.tip) + 1e-9 else None


@dataclass
class GcodeCheck:
    n: int
    matched: int
    max_tip_err: float            # mm
    max_axis_err: float           # deg
    skipped_blocks: int           # motion blocks between matches (approach, rewind, linearisation)
    tip_errors: List[float] = field(default_factory=list)
    axis_errors: List[float] = field(default_factory=list)
    rotary_mismatch: int = 0      # chain machines: blocks at the pose whose rotary words are not the record's hint
    unaccounted: str = ""         # round 9: "" when every file is the writer's, line for line, with the header block

    @property
    def ok(self) -> bool:
        return self.matched == self.n and not self.unaccounted


def _hint_words_ok(g: "GPoint", hint, tol: float) -> bool:
    """True when the block's rotary words are the record's `rotary` hint (None: nothing to compare)."""
    if hint is None:
        return True
    try:
        h1, h2 = (float(v) for v in hint)
    except (TypeError, ValueError):
        return False
    return abs(g.angles[0] - h1) <= tol and abs(g.angles[1] - h2) <= tol


def compare_gcode(recs: List[Rec], texts, machine=None, work_frame=None, tool_length: Optional[float] = None,
                  tol_mm: Optional[float] = None, tol_deg: Optional[float] = None, max_skip: int = 64,
                  io=None, account: bool = False) -> GcodeCheck:
    """Static verification gate for G-code: every pose record must reappear, in order, as a motion block end (or a
    point on an arc block) within tol_mm and tol_deg. Extra blocks between (approach, rewind, linearisation) are
    allowed. Defaults: tol_mm = 2 units of the last decimal; tol_deg = pole_deg + 1e-3 (5-axis) or
    vertical_tol_deg + 1e-6 (3-axis).
    Chain machines: a record with a `rotary` hint must also reappear with those rotary words (within half a unit of
    the last rotary decimal). At a pole, and with TCP on, the tip and the tool axis do not change with the undefined
    angle, so the pose alone cannot show a wrong word; the plan's angle can. A block at the pose with other words
    does not match (`rotary_mismatch` counts them). Machines of the other kinematics are compared as before.
    A program with a word the reader does not model raises GcodeError (`gcode_not_modelled`, see `gcode_points`).
    `io`: the cell I/O the program was written with (default: the machine's io, else the io_map record)."""
    mc = _gc_machine({"machine": machine})
    tol_mm = tol_mm if tol_mm is not None else 2.0 * 10.0 ** (-mc.decimals)
    tol_deg = tol_deg if tol_deg is not None else ((mc.pole_deg + 1e-3) if mc.five else mc.vertical_tol_deg + 1e-6)
    exp = cl_points(recs, work_frame)
    got = gcode_points(texts, mc, tool_length, io=_gc_io(list(recs), {"io": io}, mc, []))
    hints = [None] * len(exp)
    if mc.kinematics == "chain" and mc.five:
        hints = [h for r in recs for h in ([r.data.get("rotary")] if r.kind in ("movel", "movej") and
                                           r.data.get("pose") is not None else [None, None] if _arc_rec(r) else [])]
    tol_rot = 0.5 * 10.0 ** (-mc.rotary_decimals) + 1e-9
    j = 0
    chk = GcodeCheck(len(exp), 0, 0.0, 0.0, 0)
    for (tip, ax, _), hint in zip(exp, hints):
        jj = j
        while jj < len(got) and jj - j <= max_skip:
            g = got[jj]
            e, a = float(np.linalg.norm(g.tip - tip)), _ang_deg(g.axis, ax)
            if e <= tol_mm and a <= tol_deg and not _hint_words_ok(g, hint, tol_rot):
                chk.rotary_mismatch += 1
                jj += 1
                continue
            if e <= tol_mm and a <= tol_deg:
                chk.matched += 1
                chk.skipped_blocks += jj - j
                chk.tip_errors.append(e)
                chk.axis_errors.append(a)
                j = jj + 1
                break
            if g.arc is not None:
                ea = _on_arc(g, tip, tol_mm + mc.arc_tol)
                if ea is not None:
                    chk.matched += 1
                    chk.skipped_blocks += jj - j
                    chk.tip_errors.append(ea)
                    chk.axis_errors.append(a)
                    j = jj
                    break
            jj += 1
    chk.max_tip_err = max(chk.tip_errors, default=0.0)
    chk.max_axis_err = max(chk.axis_errors, default=0.0)
    if account:     # the post gates: the texts were written with these same arguments (round 9)
        chk.unaccounted = _gcode_unaccounted(recs, texts, machine, work_frame, io, tool_length)
    return chk


def _fanuc(recs: List[Rec], opt: Dict) -> str:
    """FANUC TP (.LS): lithocam.post_fanuc (sources, design and refusals in its docstring)."""
    from . import post_fanuc
    return post_fanuc.write(recs, opt)
def _gcode_unaccounted(recs, texts, machine, work_frame, io, tool_length) -> str:
    """Round 9 (audit paged_round8_audit.md: an extra M3 S99999 or G4 P99999, a dropped M3 or G4, a form feed and the
    text EVIL read back PASS): every file is the writer's for these records, line for line (the writer run again on
    its own), and every file carries the header comment block of the first. "" or the first difference."""
    texts = [texts] if isinstance(texts, str) else list(texts)
    try:
        want = write_gcode(list(recs), machine, work_frame, io, tool_length)
    except ValueError as e:
        return "the writer refuses the records: {}".format(e)
    hdr = gcode_header_block(texts[0]) if texts else []
    for k, t in enumerate(texts, start=1):
        try:
            program_lines(t, "G-code file")
        except ValueError as e:
            return "file {}: {}".format(k, e)
        if not carries_alpha(t):                # owner decision 2026-12-07: the alpha banner in every file's header
            return alpha_refusal([t], "file").replace("file 1", "file {}".format(k), 1)
        miss = [h for h in hdr if h not in gcode_header_block(t)]
        if miss:
            return "file {} lacks the header line {} (every file carries the whole header comment block)".format(
                k, miss[0])
    if len(texts) != len(want):
        return "{} files, the writer writes {}".format(len(texts), len(want))
    for k, (g, w) in enumerate(zip(texts, want), start=1):
        gl, wl = g.rstrip("\n").split("\n"), w.rstrip("\n").split("\n")
        for j, (a, b) in enumerate(zip(gl, wl), start=1):
            if a.rstrip("\r") != b:
                return "file {} line {}: {!r} is not the writer's {!r}".format(k, j, a.strip(), b)
        if len(gl) != len(wl):
            return "file {} has {} lines, the writer's {}".format(k, len(gl), len(wl))
    return ""


WRITERS: Dict[str, Callable[[List[Rec], Dict], str]] = {"urscript": _urscript, "krl": _krl, "rapid": _rapid,
                                                         "cl": _cl, "gcode": _gcode, "fanuc": _fanuc}
FILE_WRITERS: Dict[str, Callable[[List[Rec], Dict], List[str]]] = {"krl": _krl_files, "rapid": _rapid_files}
class _Extensions(dict):
    def __missing__(self, dialect):          # plug-in posts (lithocam.posts_compat) name their own extension
        from . import posts_compat
        if posts_compat.is_post(dialect):
            return posts_compat.extension(dialect)
        raise KeyError(dialect)


EXTENSIONS = _Extensions({"urscript": ".script", "krl": ".src", "rapid": ".mod", "cl": ".cl", "gcode": ".nc",
                          "fanuc": ".ls"})


def _plugin(dialect: str):
    """lithocam.posts_compat when `dialect` names a plug-in post (docs/POSTPROCESSORS.md, "Plug-in posts")."""
    if dialect in WRITERS:
        return None
    from . import posts_compat
    return posts_compat if posts_compat.is_post(dialect) else None


def _plugin_sim_only(recs, dialect: str) -> None:
    """A plug-in post writes SIMULATION ONLY records only (owner decision 2026-12-06: no plug-in post is verified for
    machine use): the start record's name ends with _SIMONLY (posts_compat.simulation_only)."""
    pc = _plugin(dialect)
    if not pc.is_simulation_only(list(recs)):
        raise ValueError(pc.machine_refusal(dialect))


def write(recs: List[Rec], dialect: str, **options) -> str:
    """Program text for one controller dialect. Options: blend_mm (mm in every dialect: the UR blend radius, KUKA
    $APO.CDIS for LIN, the ABB zone, on moves without their own radius; the old `blend` is deprecated, see
    blend_mm()), cptp_pct and cptp_source (KRL $APO.CPTP and C_PTP on PTP moves, see krl_cptp), joint_speed_max
    (rad/s), joint_accel, linear_accel, gripper_call (format string with {width} and {force}), io (cell I/O:
    lithocam.cell_io.CellIO, dict or path; default: the io_map record of the expansion), warnings (a list the writer
    appends to). KRL and RAPID: allow_unknown_payload (post a PLACEHOLDER for a tool of unknown mass instead of
    refusing, ruling D10); allow_placeholder_cog (post a tool whose centre of gravity is a PLACEHOLDER estimate, H2);
    max_lines (lines per program file, default MAX_LINES_DEFAULT, an example to set for your
    controller; 0 = no limit); max_bytes (bytes per file); part_name (template for the part names, default
    {name}_p{k}); limit_note (text for the "split" comment, from the controller profile): a longer program is split at exact stops into a main program calling its parts, and
    write() then refuses (write_files returns the files). G-code: machine, work_frame, tool_length (see
    write_gcode); a split program comes back as the files joined; use write_files for one text per file. URScript:
    calibration (a UR controller calibration.conf path or lithocam.urcal.Calibration) corrects every joint target
    of records planned on the nominal UR10e so the calibrated arm reaches the planned poses
    (lithocam.urcal.calibrated_records). A plug-in post name (lithocam.posts_compat.names(), e.g. "fanuc_r30ia")
    gives its main program file; it posts SIMULATION ONLY records only (posts_compat.simulation_only), else it refuses
    with posts_compat.machine_refusal (round 10: post.write was a way around the owner's SIMULATION ONLY rule)."""
    if _plugin(dialect) is not None:
        _plugin_sim_only(recs, dialect)
        return _plugin(dialect).write(recs, dialect, **options)
    recs = _prepared(recs, dialect, options)
    if dialect == "gcode":                       # write_gcode checks its own encoding
        return WRITERS[dialect](recs, options)
    return ascii_program(WRITERS[dialect](recs, options), dialect, options.get("warnings"))


def _prepared(recs: List[Rec], dialect: str, options: Dict) -> List[Rec]:
    """The records a writer gets: a known dialect, the UR calibration applied, start and end records present."""
    if dialect not in WRITERS:
        raise ValueError("unknown dialect '{}'; known: {}; plug-in posts: lithocam.posts_compat.names()".format(
            dialect, ", ".join(WRITERS)))
    recs = list(recs)
    if options.get("calibration") is not None:
        if dialect != "urscript":
            raise ValueError("calibration: a UR controller calibration applies to URScript only")
        from .urcal import calibrated_records
        recs = calibrated_records(recs, options["calibration"])
    if not recs or recs[0].kind != "start":
        recs.insert(0, Rec("start", {"name": "lithocam"}))
    if recs[-1].kind != "end":
        recs.append(Rec("end"))
    circ = [i for i, r in enumerate(recs) if r.kind == "movec"]
    if circ:                                 # no native writer writes a circular move: refused, never dropped
        raise ValueError("not posted: record {} is a circular move (movec), which the {} writer does not write; use a "
                         "plug-in post with circular moves (lithocam.posts_compat)".format(circ[0], dialect))
    require_external_axes(recs, options)     # declared roles; E1 (and E2) on every motion that drives them, no default
    check_program_name(recs[0].data.get("name", "lithocam"), dialect)
    io = _process(recs, {k: v for k, v in options.items() if k != "warnings"}, dialect)[0].io
    check_call_names(recs, dialect, declared_routines(options, io, dialect))
    return checked_waits(recs, dialect)


# The routine a call record names is written as code ("  name()" KRL and URScript, "name;" RAPID), so it must be
# a plain identifier (round 7, flag 2: a name holding "; SetDO DO_9, 1" or "$OUT[9]=TRUE" was written unchecked).
# KRL: KRL_NAME_MAX (24, sourced above). RAPID: RAPID_NAME and RAPID_NAME_MAX (32, the forum sources below).
# URScript: no UR document read for a name length, so a conservative 32 is refused above. A plug-in post (another
# dialect) gets the strictest rule, KRL's 24. A control keyword or an I/O, wait, stop or motion instruction is no
# routine name (the template lists).
CALL_NAME_RULES = {"krl": (r"[A-Za-z_][A-Za-z0-9_]*", 24, "KRL_NAME_MAX, KSS 5.5 section 10.3.3"),
                   "rapid": (r"[A-Za-z][A-Za-z0-9_]*", 32, "RAPID_NAME_MAX, forum sources"),
                   "urscript": (r"[A-Za-z_][A-Za-z0-9_]*", 32, "no UR source read: a conservative bound")}


def check_call_names(recs: Sequence[Rec], dialect: str, routines=()) -> None:
    """Refuse (RecordNotPosted naming the record) a call record whose name is not an identifier of the dialect's
    rule (CALL_NAME_RULES; another dialect: KRL's), is a control keyword or built-in instruction (the dialect's own
    list: KRL, RAPID, URScript), or is not a declared routine without arguments (`routines`, declared_routines;
    round 8: no default names)."""
    routines = {} if routines == () else routines
    for k, r in enumerate(recs):
        if r.kind != "call":
            continue
        n = r.data.get("name", "")
        if not isinstance(n, str) or not n.isascii() or not n.isprintable():
            why = "'{!r}' is not a routine name".format(n)
        else:
            why = _call_refusal(n, "", dialect, routines)
        if why:
            raise RecordNotPosted(DIALECT_NAMES.get(dialect, dialect), k, r.kind, "names " + why + ": a called "
                                  "routine is a declared identifier (ASCII letters, digits, _; no space, ';', quote "
                                  "or line end)")

# Dwell and pause times (round 7, audit paged_round6_audit.md finding 4). Every writer posts a time with 3 decimals
# (1 ms). No controller document read for lithocam states a largest WAIT SEC, WaitTime, sleep, G4 or FANUC WAIT time,
# so the bound is the stated rule: a time must survive an IEEE 754 binary32 float at the posted precision. Binary32
# has a 24-bit significand; below 2^14 s its spacing is at most 2^-10 s (0.98 ms), so every 1 ms value in
# [0, 16384] s rounds back to itself (checked for all 16,384,001 values, 2026-12-06); above 16384 s the spacing is
# 2^-9 s and 1 ms steps are lost. A larger time refuses.
WAIT_MAX_S = 16384.0
WAIT_MAX_RULE = ("no controller limit read; the largest time an IEEE 754 32-bit float holds to the posted 1 ms is "
                 "2^14 = 16384 s")


def wait_refusal(v, kind: str = "dwell") -> str:
    """"" when `v` is a time a dwell or pause may wait (the rule above), else why not. A negative pause is a stop."""
    import numbers
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        return "waits {!r}: a {} time is a number of seconds".format(v, kind)
    try:
        float(v)
    except OverflowError:
        return "waits {}: a {} time this large is not a number of seconds".format(str(v)[:20] + "...", kind)
    if not math.isfinite(float(v)) or (kind == "dwell" and float(v) < 0):
        return "waits {} s: a {} needs a finite time{}".format(float(v), kind, " of 0 s or more" if kind == "dwell"
                                                               else " (a negative time is a stop)")
    if float(v) > WAIT_MAX_S:
        return "waits {:g} s: a {} of more than {:g} s is refused ({})".format(float(v), kind, WAIT_MAX_S,
                                                                            WAIT_MAX_RULE)
    return ""


def _op_seconds(v) -> float:
    """The seconds of a cell I/O or table dwell action, checked like a dwell record (round 8: cell I/O dwells of
    99999 s, True or nan were posted); -0.0 as 0.0. ValueError when refused."""
    why = wait_refusal(v, "dwell")
    if why:
        raise ValueError("not posted: a cell I/O dwell action " + why)
    return float(v) + 0.0


def checked_waits(recs: Sequence[Rec], dialect: str, err=None) -> List[Rec]:
    """The records with every dwell and pause time checked, -0.0 written as 0.0 (a new record, the input is not
    changed). Refused (`err`, default RecordNotPosted, naming the record and its place): a time that is not a number
    (bool, None, text), not finite, a negative dwell (a negative pause is a stop), or more than WAIT_MAX_S. The native
    writers (_prepared), write_gcode and the plug-in posts (posts_compat.post_program) all run it."""
    out = list(recs)
    for k, r in enumerate(out):     # audit 2026-12-06: WAIT SEC -1.000 posted, a pause of nan posted as a stop
        if r.kind not in ("dwell", "pause"):
            continue
        v = r.data.get("seconds", 0.0 if r.kind == "dwell" else -1)
        why = wait_refusal(v, r.kind)
        if why:
            raise (err or RecordNotPosted)(DIALECT_NAMES.get(dialect, dialect), k, r.kind, why)
        if float(v) == 0.0:
            out[k] = Rec(r.kind, dict(r.data, seconds=0.0))          # -0.0 (and 0) as 0.0: never "-0.000"
    return out


def write_files(recs: List[Rec], dialect: str, **options) -> List[str]:
    """One text per program file: the G-code split, or a single text for the robot dialects (a plug-in post: every
    file it saves, main program first)."""
    if _plugin(dialect) is not None:
        _plugin_sim_only(recs, dialect)
        return _plugin(dialect).write_files(recs, dialect, **options)
    if dialect == "gcode":
        return write_gcode(recs, options.get("machine"), options.get("work_frame"), options.get("io"),
                           options.get("tool_length"), options.get("warnings"))
    if dialect in FILE_WRITERS:          # KRL and RAPID: a main program and its parts when longer than max_lines
        return [ascii_program(t, dialect, options.get("warnings"))
                for t in FILE_WRITERS[dialect](_prepared(recs, dialect, options), options)]
    return [write(recs, dialect, **options)]


def program_name(text: str, dialect: str) -> str:
    """The routine or module a program file defines (KRL DEF name, RAPID MODULE name, URScript def), "" if none."""
    import re
    pat = {"krl": r"^\s*(?:GLOBAL\s+)?DEF\s+(\w+)\s*\(", "rapid": r"^\s*MODULE\s+(\w+)",
           "urscript": r"^\s*def\s+(\w+)\s*\(", "fanuc": r"^/PROG\s+(\w+)"}.get(dialect)
    m = re.search(pat, text, re.M) if pat else None
    return m.group(1) if m else ""


def joint_targets(text: str, dialect: str) -> List[List[float]]:
    """Joint targets (radians) read back from a posted program, for the static verification gate. A plug-in post:
    the joint targets its parser reads (none for a generated-only post; lithocam.posts_compat.post_program checks
    joints and poses of every motion)."""
    import re
    if _plugin(dialect) is not None:
        return _plugin(dialect).joint_targets(text, dialect)
    out = []
    if dialect == "urscript":   # movej/movel joint targets, and the verified joints noted on each pose movep/movel
        for line in text.split("\n"):           # code only: a commented-out motion is no motion (audit round 4)
            code, note = _ur_split(line)
            for m in re.finditer(r"move[jl]\(\[([^\]]*)\]|move[lp]\(p\[[^\]]*\]", code):
                if m.group(1) is not None:
                    out.append([float(v) for v in m.group(1).split(",")])
                    continue
                n = re.match(r" q \[([^\]]*)\]", note)
                if n:
                    out.append([float(v) for v in n.group(1).split(",")])
    elif dialect == "krl":   # PTP axis targets (E1 left out), and the verified joints noted on each LIN
        for m in re.finditer(r"PTP \{(?:(?:E6)?AXIS: ?)?(A1 [^}]*)\}|LIN \{[^}]*\}[^;\n]*; q \[([^\]]*)\]", text):
            if m.group(1):
                out.append([math.radians(float(p.split()[1])) for p in m.group(1).split(",")
                            if p.split()[0].startswith("A")])
            else:
                out.append([float(v) for v in m.group(2).split(",")])
    elif dialect == "rapid":
        for m in re.finditer(r"MoveAbsJ \[\[([^\]]*)\]|MoveL .*! q \[([^\]]*)\]", text):
            if m.group(1):
                out.append([math.radians(float(v)) for v in m.group(1).split(",")])
            else:
                out.append([float(v) for v in m.group(2).split(",")])
    elif dialect == "fanuc":   # joint positions, J3 back through the J2/J3 linkage the program states
        from . import post_fanuc
        out = post_fanuc.joint_targets(text)
    elif dialect == "cl":
        out = [list(r.data["q"]) for r in parse_cl(text) if r.kind in ("movej", "movel")]
    return out


# ---------------------------------------------------------------- I/O read-back (claim C3: posted = plan, I/O too)
# Native KRL and RAPID. expected_io lists, from the records alone, every I/O and wait event the program must hold and
# the number of motions before it: io_set, io_wait, dwell, pause (a wait or a stop), a table turned by an operator
# (stop) or by I/O (its actions), a manual tool length entry (KRL two HALTs, RAPID one Stop), and the cell I/O
# actions of the process records with the cell I/O definition (cell_io.Process, the start actions and the safety-net
# actions at the end). read_io reads every I/O and wait statement of a program text: KRL $OUT/$OUT_C/$ANOUT
# assignments, WAIT FOR, WAIT SEC, HALT, PULSE, ANOUT, TRIGGER; RAPID Set, Reset, SetDO, SetAO, SetGO, PulseDO,
# InvertDO, WaitDI, WaitDO, WaitAI, WaitAO, WaitGI, WaitGO, WaitUntil, WaitTime, Stop, EXIT, Break. compare_io refuses
# any wrong signal, value or order, an event at another place in the motion stream, and any extra or missing one.
IO_MOTION = {"krl": ("PTP", "LIN", "CIRC", "SPTP", "SLIN", "SCIRC", "SPLINE"),
             "rapid": ("MoveAbsJ", "MoveL", "MoveJ", "MoveC", "MoveExtJ")}
_RAPID_IO = ("Set", "Reset", "SetDO", "SetAO", "SetGO", "PulseDO", "InvertDO", "WaitDI", "WaitDO", "WaitAI",
             "WaitAO", "WaitGI", "WaitGO", "WaitUntil", "WaitTime", "Stop", "EXIT", "Break")
# I/O-like statements lithocam never writes, read as unplanned events wherever they stand (audit 2026-12-06): KRL
# system I/O variables and I/O or wait keywords anywhere on a line (IF $IN[3] == TRUE THEN, $FLAG[1] = TRUE);
# RAPID I/O on a motion (MoveLDO, MoveJAO, ...Sync), trigger and interrupt instructions (TriggIO, TriggL, ISignalDI),
# I/O read functions (DInput, TestDI) and lithocam signal names (DO_5) anywhere on a line.
# Round 7 (audit paged_round6_audit.md finding 2): comments are cut only outside string literals, RAPID lines are
# split into statements at ';' outside strings, and EVERY statement (motions too) is scanned, strings blanked, for
# any I/O, interrupt, wait or search construct; one that is not exactly lithocam's own form is an 'other' event and
# refuses. KRL adds interrupts, BRAKE, RESUME, $BIN_OUT/$BIN_IN, $TIMER*, $IN_*/$OUT_* and a TRUE/FALSE assignment
# to any name (a signal alias such as oSpindle = TRUE; lithocam assigns TRUE/FALSE only to $OUT).
_KRL_IO_ANY = re.compile(r"\$(OUT|OUT_C|ANOUT|IN|ANIN|FLAG|CYCFLAG|BIN_OUT|BIN_IN|TIMER\w*|OUT_\w+|IN_\w+)\b|"
                         r"\b(WAIT|PULSE|ANOUT|ANIN|TRIGGER|HALT|SIGNAL|INTERRUPT|BRAKE|RESUME)\b|"
                         r"^[$A-Za-z_][\w$.\[\]]*\s*=\s*(TRUE|FALSE|NOT)\b", re.I)
_RAPID_IO_ANY = re.compile(
    r"\b(Set|Reset|SetDO|SetAO|SetGO|PulseDO|InvertDO|SetAllDataVal|Wait\w*|Stop|StopMove|EXIT|ExitCycle|Break|"
    r"CONNECT|IDelete|IDisable|IEnable|ISignal\w*|ISleep|ITimer|IWatch|IVarValue|IPers|IError|IRMQMessage|"
    r"Search\w*|Trigg\w*|Move\w*(DO|AO|GO|Sync)|IODisable|IOEnable|AliasIO|DInput|DOutput|AInput|AOutput|GInput|"
    r"GOutput|TestDI|TestAndSet|ValidIO|IOUnitState)\b|\b(DO|DI|AO|AI|GO|GI)_\w+|\\(DOp|DIp|AOp|GOp)\b", re.I)
_RAPID_MOTION = {x.lower() for x in IO_MOTION["rapid"]}
_STRING = re.compile(r'"[^"]*"')
_KRL_LITERAL = re.compile(r'"[^"]*"|\'[^\']*\'')       # KRL "..." strings and '...' literals, left to right
# Second layer (round 8, audit paged_round7_audit.md): advance-run, file, late-bound and error-handling words.
_KRL_MORE = re.compile(r"\b(CONTINUE|CWRITE|CREAD|COPEN|CCLOSE|SWRITE|SREAD|CAST_TO|CAST_FROM)\b", re.I)
_RAPID_MORE = re.compile(r"%|\b(CallByVar|RAISE|RETRY|TRYNEXT|StartMove\w*|StopMove\w*|SetDataVal|GetDataVal|"
                         r"SetSysData|WarmStart|ClearPath|VelSet|AccSet|PDisp\w*|EOffs\w*|RemoveFile|Open|Close|"
                         r"Write\w*|ReadNum|ReadStr|Load|StartLoad|UnLoad|EraseModule)\b", re.I)


def _code_part(line: str, mark: str, quotes: str = '"') -> str:
    """`line` before its comment: the first `mark` (KRL ';', RAPID '!') outside a literal opened by one of `quotes`
    (KRL: " and ', round 8: a '"' char literal no longer opens a string)."""
    q = None
    for i, ch in enumerate(line):
        if q is not None:
            if ch == q:
                q = None
        elif ch in quotes:
            q = ch
        elif ch == mark:
            return line[:i]
    return line


def _rapid_statements(line: str) -> List[str]:
    """The statements of a RAPID line: its code part split after every ';' outside a string (each keeps its ';';
    a last part without one is a statement too: PROC main(), WHILE ... DO, or a statement missing its ';'). A ';'
    inside "..." never splits."""
    out, cur, q = [], [], False
    for ch in _code_part(line, "!"):
        cur.append(ch)
        if ch == '"':
            q = not q
        elif ch == ";" and not q:
            out.append("".join(cur).strip())
            cur = []
    out.append("".join(cur).strip())
    return [s for s in out if s]


# ---------------------------------------------------------------- the line grammar of lithocam's own KRL and RAPID
# Round 8 (audit paged_round7_audit.md: keyword lists kept leaking): the read-back's FIRST rule is a whole-program
# allowlist. Every KRL line and RAPID statement (comments cut outside literals) must match one of the forms
# lithocam's writers emit: structure (DEF/END, MODULE/PROC), header data, motions, its own I/O and wait forms, the
# manual tool length block, and calls (a call names a routine the text itself defines, the page calls of a bundle,
# or is an event compared with the plan: a declared routine of a call record, a template or a cell I/O action).
# Anything else is an 'other' event and refuses, before any I/O scan. The keyword scans stay as a second layer.
_N = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
_K_ID = r"[A-Za-z_$][\w$]*"
_R_ID = r"[A-Za-z]\w*"


_KRL_FORMS = [re.compile(f.replace(" N", " " + _N).replace("{ID}", _K_ID), re.I) for f in (
    r"&ACCESS RVP", r"(?:GLOBAL\s+)?DEF\s+{ID}\s*\(\s*\)", r"END", r"DECL REAL LC_LEN", r"DECL FRAME LC_TCP",
    r"EXT BAS \(BAS_COMMAND :IN,REAL :IN \)", r"EXT {ID}\(\)", r"BAS\(#INITMOV, 0\)",
    r"\$BASE = \{X 0, Y 0, Z 0, A 0, B 0, C 0\}", r"\$APO\.(?:CPTP|CDIS) = N",
    r"\$TOOL = \{X N, Y N, Z N, A N, B N, C N\}", r"\$TOOL = LC_TCP",
    r"\$LOAD = \{M N, CM \{X N, Y N, Z N, A 0, B 0, C 0\}, J \{X N, Y N, Z N\}\}", r"\$VEL_AXIS\[[1-6]\] = \d+",
    r"\$VEL\.CP = N", r"LC_LEN = 0\.0", r"WHILE ABS\(LC_LEN - N\) > N", r"ENDWHILE", r"LC_TCP = \$TOOL",
    r"LC_TCP\.[XYZ] = N \+ N \* \(LC_LEN - N\)")]
_KRL_MOTION_FORMS = [re.compile(f.replace(" N", " " + _N), re.I) for f in (
    r"PTP \{(?:AXIS: |E6AXIS: )?A1 N, A2 N, A3 N, A4 N, A5 N, A6 N(?:, E[12] N)*\}(?: C_PTP)?(?: C_DIS)?",
    r"LIN \{X N, Y N, Z N, A N, B N, C N(?:, E[12] N)*\}(?: C_DIS)?")]
_KRL_CALL = re.compile(r"(" + _K_ID + r")\s*\(\s*(" + _TPL_ARGS + r")?\s*\)", re.I)
_RAPID_FORMS = [re.compile(f.replace(" N", " " + _N).replace("[N", "[" + _N).replace("{ID}", _R_ID), re.I) for f in (
    r"MODULE {ID}", r"ENDMODULE", r"PROC {ID}\s*\(\s*\)", r"ENDPROC",
    r"VAR zonedata {ID} := \[FALSE, N, N, N, N, N, N\];", r"VAR speeddata {ID} := \[N, 500, 5000, 1000\];",
    r"PERS tooldata {ID} := \[TRUE, \[\[N, N, N\], \[N, N, N, N\]\], \[N, \[N, N, N\], \[1, 0, 0, 0\], N, N, N\]\];",
    r"VAR num lc_(?:len|dl) := 0;", r"ConfL \\(?:Off|On);", r'TPWrite "[^"]*";', r'TPReadNum lc_len, "[^"]*";',
    r"WHILE Abs\(lc_len - N\) > N DO", r"ENDWHILE", r"lc_dl := lc_len - N;",
    r"{ID}\.tframe\.trans := \[N \+ N \* lc_dl, N \+ N \* lc_dl, N \+ N \* lc_dl\];")]
_RAPID_MOTION_FORMS = [re.compile(f.replace(" N", " " + _N).replace("[N", "[" + _N).replace("{ID}", _R_ID), re.I)
                       for f in (r"MoveL \[\[N, N, N\], \[N, N, N, N\], \[N, N, N, N\], \[N, N, N, N, N, N\]\], {ID}, "
                                 r"{ID}, {ID};",
                                 r"MoveAbsJ \[\[N, N, N, N, N, N\], \[N, N, N, N, N, N\]\], {ID}(?: \\T:=[0-9]+\.[0-9]{3})?, {ID}, "
                                 r"{ID};")]
_RAPID_CALL = re.compile(r"(" + _R_ID + r")(?:\s+(" + _TPL_ARGS + r"))?\s*;", re.I)


def _call_args(args: Optional[str]) -> str:
    return ", ".join(a.upper() if a.upper() in ("TRUE", "FALSE") else a for a in _split_args(args or ""))


def _defined(text: str, dialect: str) -> set:
    """The routines a program text defines itself (KRL DEF, RAPID PROC), lower case: calls of them are structure."""
    pat = r"^\s*(?:GLOBAL\s+)?DEF\s+([\w$]+)\s*\(" if dialect == "krl" else r"^\s*PROC\s+(\w+)\s*\("
    return {m.group(1).lower() for m in re.finditer(pat, text, re.M | re.I)}


def _io_event(op, dialect: str):
    """The event of one cell I/O or table action (None for a comment or a call: not I/O)."""
    k = op[0]
    if k == "do":
        return ("do", _rapid_sig("DO", op[1]) if dialect == "rapid" else str(int(op[1])), bool(op[2]))
    if k == "ao":
        return ("ao", _rapid_sig("AO", op[1]) if dialect == "rapid" else str(int(op[1])), round(float(op[2]), 4))
    if k == "wait_di":
        return ("wait_di", _rapid_sig("DI", op[1]) if dialect == "rapid" else str(int(op[1])), bool(op[2]))
    if k == "register":
        return ("register", str(op[1]), str(op[2]))
    if k == "dwell":
        return ("dwell", round(float(op[1]), 3))
    if k == "message":
        return ("stop",)
    return None


def expected_io(recs: Sequence[Rec], dialect: str, io=None, gripper_call=None) -> List[Tuple[int, tuple]]:
    """(motions before it, event) of every I/O and wait event the records ask for (see the note above). A gripper
    record's events are those of the cell's gripper statement (option gripper_call) filled with the record's width
    and force: the I/O of the template belongs to that record, at its place."""
    proc, _ = _process(list(recs), {"io": io} if io is not None else {}, dialect)
    out: List[Tuple[int, tuple]] = []
    n = 0
    ops_of = {"krl": lambda o: _krl_ops(o, routines=None), "rapid": lambda o: _rapid_ops(o, None),
              "urscript": lambda o: _ur_ops(o, None)}[dialect]

    def add(ops):
        for op in ops:
            if op and op[0] == "call":         # a template's I/O and calls, as the writer writes them (round 8)
                out.extend((n, ev) for _, ev in read_io("\n".join(ops_of([op])), dialect))
                continue
            ev = _io_event(op, dialect)
            if ev is not None:
                out.append((n, ev))
    for ri, r in enumerate(recs):
        d = r.data
        if r.kind in ("movej", "movel", "movec"):
            n += 1
        elif r.kind == "start":
            add(proc.io.start_ops() if proc.io is not None else [])
        elif r.kind == "end":
            for k in proc.still_on():
                add(proc.ops(k, {"on": False, "rpm": 0}))
        elif r.kind in PROCESS_KINDS:
            add(proc.ops(r.kind, d))
        elif r.kind == "io_set":
            add([("do", d["port"], d.get("value", True))])
        elif r.kind == "io_wait":
            add([("wait_di", d["port"], d.get("value", True))])
        elif r.kind == "dwell":
            add([("dwell", float(d.get("seconds", 0.0)))])
        elif r.kind == "pause":
            s = float(d.get("seconds", -1))
            out.append((n, ("dwell", round(s, 3)) if s >= 0 else ("stop",)))
        elif r.kind == "table" and d.get("driven") == "io":
            add(_table_ops(r, DIALECT_NAMES[dialect], ri))
        elif r.kind == "table" and d.get("driven") != "e1":
            out.append((n, ("stop",)))
        elif r.kind == "tool_length":          # URScript: the operator entry block (a popup while out of tolerance)
            out += [(n, ("tool_length",))] if dialect == "urscript" else [(n, ("stop",))] * (2 if dialect == "krl"
                                                                                           else 1)
        elif r.kind == "call":                 # a call record: an event at its place (round 8)
            nm = str(d.get("name", ""))
            out.append((n, ("call", nm if dialect == "urscript" else nm.lower(), "")))
        elif r.kind == "gripper" and gripper_call:
            t = _gripper_call(r, {"gripper_call": gripper_call}, DIALECT_NAMES[dialect], ri).strip()
            out += [(n, ev) for _, ev in read_io("\n".join(ops_of([("call", t)])), dialect)]
    return out


def _ur_read_io(text: str) -> List[Tuple[int, tuple]]:
    """(motions before it, event) of every I/O, wait, stop and call statement of a URScript text (round 5, audit
    ursim_round4_audit.md: no I/O read-back for URScript; an added set_standard_digital_out, freedrive_mode() or
    powerdown() read back PASS). Comments are cut outside strings; a line that is none of these and not one of the
    statements lithocam writes around them (def, end, the program call, set_tcp, set_payload, sync in an input wait,
    the tool length block) is an 'other' event."""
    out: List[Tuple[int, tuple]] = []
    n, name, in_len = 0, None, False
    num = r"-?\d+(?:\.\d+)?"
    lit = r'(?:-?\d+(?:\.\d+)?|True|False|"[^"\\]*")'
    for line in program_lines(text):
        s = _ur_split(line)[0].strip()
        if not s:
            continue
        if in_len:                             # the tool length block: its popup and second request are one event
            in_len = s != "set_tcp(lc_tcp)"
            continue
        m = re.fullmatch(r"def ([A-Za-z_]\w*)\(\):", s, re.A)
        if m and name is None:
            name = m.group(1)
            continue
        if re.fullmatch(r"(?:movej|movel|movep)\(.*\)", s, re.A):
            n += 1
            continue
        m = re.fullmatch(r"set_standard_digital_out\((\d+), (True|False)\)", s, re.A)
        if m:
            out.append((n, ("do", m.group(1), m.group(2) == "True")))
            continue
        m = re.fullmatch(r"set_standard_analog_out\((\d+), (" + num + r")\)", s, re.A)
        if m:
            out.append((n, ("ao", m.group(1), round(float(m.group(2)), 4))))
            continue
        m = re.fullmatch(r"write_output_(?:float|integer)_register\((\d+), (" + num + r")\)", s, re.A)
        if m:
            out.append((n, ("register", m.group(1), m.group(2))))
            continue
        m = re.fullmatch(r"while (not )?get_standard_digital_in\((\d+)\):", s, re.A)
        if m:
            out.append((n, ("wait_di", m.group(2), m.group(1) is not None)))
            continue
        m = re.fullmatch(r"sleep\((\d+(?:\.\d+)?)\)", s, re.A)       # unsigned: a negative sleep is not lithocam's
        if m:
            out.append((n, ("dwell", round(float(m.group(1)), 3))))
            continue
        if re.fullmatch(r'popup\("[^"\\]*", blocking=True\)', s, re.A):
            out.append((n, ("stop",)))
            continue
        if re.fullmatch(r'lc_len = request_float_from_operator\("[^"\\]*"\)', s, re.A):
            out.append((n, ("tool_length",)))
            in_len = True
            continue
        if s in ("end", "sync()") or (name is not None and s == name + "()") or \
                re.fullmatch(r"set_tcp\(p\[[^\]]*\]\)|set_payload\(.*\)", s, re.A):
            continue                           # structure; the TCP and payload are read per motion
        m = re.fullmatch(r"([A-Za-z_]\w*)\(((?:" + lit + r"(?:, ?" + lit + r")*)?)\)", s, re.A)
        if m and not _ur_builtin(m.group(1)):
            out.append((n, ("call", m.group(1), ", ".join(_split_args(m.group(2))))))
            continue
        out.append((n, ("other", s)))
    return out


def read_io(text: str, dialect: str, registers: Sequence[str] = (), defined=None) -> List[Tuple[int, tuple]]:
    """(motions before it, event) of every I/O, wait and call statement of a KRL or RAPID text (see the notes
    above): lines split by program_lines (ValueError on a control character), every line first checked against
    lithocam's line grammar ('other' when it matches none), then read. `registers`: the names a cell I/O register
    action assigns (KRL `name = value`, RAPID SetGO). URScript: _ur_read_io."""
    if dialect == "urscript":
        return _ur_read_io(text)
    out: List[Tuple[int, tuple]] = []
    n = 0
    regs = {r.lower() for r in registers}
    num = r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?"
    # round 9 (audit paged_round8_audit.md: an added DEF EvilSub() made EvilSub() a "page call"): `defined`, the
    # routines the text may define (the program and its pages); a DEF or PROC of any other name is not lithocam's
    defined = _defined(text, dialect) if defined is None else {d.lower() for d in defined}
    dpat = re.compile(r"(?:GLOBAL\s+)?DEF\s+([\w$]+)\s*\(" if dialect == "krl" else r"PROC\s+(\w+)\s*\(", re.I)
    for line in program_lines(text):
        if dialect == "krl":
            s = _code_part(line, ";", "\"'").strip()     # ';' inside "..." or '...' is not a comment (rounds 7, 8)
            dm = dpat.match(s)
            if dm and dm.group(1).lower() not in defined:
                out.append((n, ("other", s)))
                continue
            if s:
                n, ev = _krl_io_line(s, n, regs, num, defined)
                if ev is not None:
                    out.append((n, ev))
        else:
            for s in _rapid_statements(line):
                dm = dpat.match(s)
                if dm and dm.group(1).lower() not in defined:
                    out.append((n, ("other", s)))
                    continue
                n, ev = _rapid_io_statement(s, n, regs, num, defined)
                if ev is not None:
                    out.append((n, ev))
    return out


def _krl_io_line(s: str, n: int, regs, num: str, defined) -> Tuple[int, Optional[tuple]]:
    """(motions so far, the event of one KRL line or None): the grammar first, then the events, then the scan."""
    bare = _KRL_LITERAL.sub('""', s)
    second = _KRL_IO_ANY.search(bare) or _KRL_MORE.search(bare)
    if any(p.fullmatch(s) for p in _KRL_MOTION_FORMS):
        return n + 1, (("other", s) if second else None)
    m = re.fullmatch(r"\$OUT\[(\d+)\]\s*=\s*(TRUE|FALSE)", s, re.I)
    if m:
        return n, ("do", m.group(1), m.group(2).upper() == "TRUE")
    m = re.fullmatch(r"\$ANOUT\[(\d+)\]\s*=\s*(" + num + ")", s, re.I)
    if m:
        return n, ("ao", m.group(1), round(float(m.group(2)), 4))
    m = re.fullmatch(r"WAIT\s+FOR\s*\(?\s*\$IN\[(\d+)\]\s*==\s*(TRUE|FALSE)\s*\)?", s, re.I)
    if m:
        return n, ("wait_di", m.group(1), m.group(2).upper() == "TRUE")
    m = re.fullmatch(r"WAIT\s+SEC\s+(\d+(?:\.\d+)?)", s, re.I)
    if m:                                      # unsigned: a signed wait (-0.000 too) is not lithocam's: 'other'
        return n, ("dwell", round(float(m.group(1)), 3))
    if s.upper() == "HALT":
        return n, ("stop",)
    m = re.fullmatch(r"([A-Za-z_$][\w$.\[\]]*)\s*=\s*(" + _N + ")", s)
    if m and m.group(1).lower() in regs:
        return n, ("register", m.group(1), m.group(2).strip())
    if any(p.fullmatch(s) for p in _KRL_FORMS):
        return n, (("other", s) if second else None)
    m = _KRL_CALL.fullmatch(s)
    if m and not second:
        if m.group(1).lower() in defined:      # a call of a routine of this text (a bundle's page): structure
            return n, None
        return n, ("call", m.group(1).lower(), _call_args(m.group(2)))
    return n, ("other", s)                     # not a line lithocam writes (round 8), or the second layer


def _rapid_io_statement(s: str, n: int, regs, num: str, defined=()) -> Tuple[int, Optional[tuple]]:
    """(motions so far, the event of one RAPID statement or None): the grammar first (lithocam's own forms read as
    events), any other statement is 'other'; the scan for I/O, interrupt, wait, stop, search and late-bound
    constructs (strings blanked) is the second layer."""
    bare = _STRING.sub('""', s)
    second = _RAPID_IO_ANY.search(bare) or _RAPID_MORE.search(bare)
    if any(p.fullmatch(s) for p in _RAPID_MOTION_FORMS):    # RAPID is not case sensitive (MOVEABSJ is MoveAbsJ)
        # a motion that also names a signal or any I/O construct is not lithocam's (round 7: M14 tested)
        return n + 1, (("other", s) if second else None)
    # digital values are 0 or 1 only (audit 2026-12-06: SetDO DO_5, 2; read as TRUE before)
    m = re.fullmatch(r"(SetDO|WaitDI)\s+(\w+)\s*,\s*([01])\s*;", s, re.I)
    if m:
        return n, ({"setdo": "do", "waitdi": "wait_di"}[m.group(1).lower()], m.group(2), m.group(3) == "1")
    m = re.fullmatch(r"SetAO\s+(\w+)\s*,\s*(" + num + r")\s*;", s, re.I)
    if m:
        return n, ("ao", m.group(1), round(float(m.group(2)), 4))
    m = re.fullmatch(r"SetGO\s+(\w+)\s*,\s*(" + _N + r")\s*;", s, re.I)
    if m and m.group(1).lower() in regs:
        return n, ("register", m.group(1), m.group(2))
    m = re.fullmatch(r"WaitTime\s+(\d+(?:\.\d+)?)\s*;", s, re.I)   # unsigned: -0.000 is not lithocam's
    if m:
        return n, ("dwell", round(float(m.group(1)), 3))
    if re.fullmatch(r"Stop\s*;", s, re.I):
        return n, ("stop",)
    if any(p.fullmatch(s) for p in _RAPID_FORMS):
        return n, (("other", s) if second else None)
    m = _RAPID_CALL.fullmatch(s)
    if m and not second:
        if m.group(1).lower() in defined:      # a call of a procedure of this text (a bundle's page): structure
            return n, None
        return n, ("call", m.group(1).lower(), _call_args(m.group(2)))
    return n, ("other", s)


def _program_routines(recs: Sequence[Rec], text: str, dialect: str, pages=None) -> set:
    """The routines a posted text may define (round 9): the program (KRL DEF <name>, RAPID PROC main) and its pages,
    `pages` when the caller knows them, else the default part names <name>_p<k>."""
    name = str(recs[0].data.get("name", "lithocam")) if recs and recs[0].kind == "start" else "lithocam"
    out = {name.lower(), "main"} if dialect == "rapid" else {name.lower()}
    if pages is not None:
        return out | {str(p).lower() for p in pages}
    return out | {d for d in _defined(text, dialect) if re.fullmatch(re.escape(name.lower()) + r"_p\d+", d)}


def compare_io(recs: Sequence[Rec], text: str, dialect: str, io=None, gripper_call=None, pages=None
               ) -> Tuple[int, str]:
    """(I/O and wait events read back, "" on PASS or the first difference) of a KRL or RAPID text against the
    records: signal, value, order and place in the motion stream, nothing extra, nothing missing. `io`,
    `gripper_call`: the cell I/O and gripper statement options the post used."""
    want = expected_io(recs, dialect, io, gripper_call)
    regs = [ev[1] for _, ev in want if ev[0] == "register"]
    try:
        got = read_io(text, dialect, regs, _program_routines(recs, text, dialect, pages))
    except ValueError as e:                    # a control character (program_lines)
        return 0, "the program text is not lithocam's: {}".format(e)
    for k, (at, ev) in enumerate(got):
        # an I/O or wait statement not in the form lithocam writes (malformed, a non-binary digital value, a negative
        # wait, I/O on a motion, a trigger, an I/O test) refuses even when the plan's template holds the same text
        # (audit 2026-12-06: such lines were 'other' on both sides and passed)
        if ev[0] == "other":
            return len(got), "I/O event {}: {!r} after motion {} is a line or statement lithocam does not write " \
                             "(not in its line grammar, or an I/O, wait, interrupt, search or late-bound construct)" \
                             "".format(k + 1, ev[1], at)
    for k, (g, w) in enumerate(zip(got, want)):
        if g != w:
            return len(got), "I/O event {}: posted {} after motion {}, planned {} after motion {}".format(
                k + 1, g[1], g[0], w[1], w[0])
    if len(got) > len(want):
        return len(got), "I/O event {} posted, not planned: {} after motion {}".format(
            len(want) + 1, got[len(want)][1], got[len(want)][0])
    if len(got) < len(want):
        return len(got), "planned I/O event {} not posted: {} after motion {}".format(
            len(got) + 1, want[len(got)][1], want[len(got)][0])
    return len(got), ""


# ---------------------------------------------------------------- motion settings read-back (round 5, SECURITY.md S1)
# A posted speed, blend (zone), acceleration or load that differs from the plan must not pass. write_checked's
# statement accounting runs the same writer again, so a writer that is itself wrong passed it (audit
# ursim_round4_audit.md; paged_posts round 9, "speeds, zones and loads have no independent semantic read-back").
# plan_motion_settings states, from the records and the writer options alone (no writer run), what every motion must
# run with; read_motion_settings reads from the posted text what the controller runs each motion with (the value in
# force, code only, comments cut); compare_motion_settings refuses any difference, and a motion count that differs.
# Plan rules the writers also use: blend_radii (the plan's blend radius of a move without its own "r"),
# _ur_short_cuts (the exact stops F1 needs), _approx_mm (a radius as the posted approximation distance).
# URScript: kind, v, r, a, the payload and the TCP in force. KRL: LIN $VEL.CP and C_DIS with $APO.CDIS; PTP
# $VEL_AXIS[1..6] and C_PTP with $APO.CPTP (C_DIS on a KR C2 PTP-CP); $LOAD in force. RAPID: the TCP speed of the
# speeddata, the zone (fine, a predefined zN or lithocam's zonedata form) and the load of the tooldata of each move.
@dataclass
class MotionSetting:
    kind: str
    speed: object = None
    blend: object = None
    accel: object = None
    load: object = None
    tcp: object = None            # URScript only: 4x4 TCP in force, None (tool0) or "runtime" (a tool length entry)
    line: int = 0


_SETTING_TOL = {"urscript": {"speed": 0.51e-4, "blend": 0.51e-4, "accel": 1e-9, "load": 0.51e-3},
                "krl": {"speed": 0.51e-4, "blend": 0.0051, "accel": 0.0, "load": 0.51e-3},
                "rapid": {"speed": 0.51e-3, "blend": 0.0051, "accel": 0.0, "load": 0.51e-3}}


def plan_motion_settings(recs: Sequence[Rec], dialect: str, opt: Optional[Dict] = None) -> List[MotionSetting]:
    """What each motion record must be posted with (see the note above), from the records and options alone."""
    opt = {k: v for k, v in dict(opt or {}).items() if k != "warnings"}
    recs = list(recs)
    out: List[MotionSetting] = []
    blend = blend_mm(opt, dialect)
    if dialect == "urscript":
        if opt.get("calibration") is not None:
            from .urcal import calibrated_records
            recs = calibrated_records(recs, opt["calibration"])
        acc_j, acc_l = float(opt.get("joint_accel", 1.0)), float(opt.get("linear_accel", 0.5))
        jsm = float(opt.get("joint_speed_max", 1.0))
        vj, vl = jsm * 0.5, 0.1
        B_inv = np.linalg.inv(np.asarray(opt.get("base_frame", np.eye(4)), dtype=float))
        cut = opt.get("cut_motion", "movel")
        radii = blend_radii(recs, blend / 1000.0)
        short, stop = _ur_short_cuts(recs, cut, B_inv, ur_movep_min_step(opt))
        short = short | _ur_stop_movel(recs, cut, radii, short, stop, opt)     # F4 stops: movel to the pose too
        load, tcp = None, None
        for k, r in enumerate(recs):
            d = r.data
            if r.kind == "speed":
                vl = float(d["linear"]) / 1000 if d.get("linear") else vl
                vj = jsm * float(d["joint"]) if d.get("joint") else vj
            elif r.kind == "tool":
                tcp = np.asarray(d["tcp"], dtype=float)
                m, cog, _ = payload(d)
                if m is not None:
                    load = (m, None if cog is None else tuple(c / 1000 for c in cog))
            elif r.kind == "tool_length":
                tcp = "runtime"
            elif r.kind in ("movej", "movel"):
                rr = float(d["r"]) if d.get("r") is not None else radii[k]
                if r.kind == "movej":
                    out.append(MotionSetting("movej", jsm * float(d["vj"]) if d.get("vj") else vj,
                                             0.0 if k in stop else rr, acc_j, load, tcp))
                    continue
                kind = "movel_p" if k in short else "movep" if (cut == "movep" and d.get("cut") and
                                                                d.get("pose") is not None) else "movel"
                out.append(MotionSetting(kind, float(d["v"]) / 1000 if d.get("v") else vl,
                                         0.0 if k in stop or k in short else rr, acc_l, load, tcp))
        return out
    if dialect == "krl":
        cptp = krl_cptp(opt)
        c2 = krl_generation(opt) == "KR C2"
        cp, axis, load = None, None, None
        apo = blend if blend > 0 else None
        motions = [k for k, r in enumerate(recs) if r.kind in ("movej", "movel")]
        nxt = dict(zip(motions, motions[1:]))
        lin = lambda r: r.kind == "movel" and r.data.get("pose") is not None   # noqa: E731
        for k, r in enumerate(recs):
            d = r.data
            if r.kind == "speed":
                axis = max(1, min(100, round(float(d["joint"]) * 100))) if d.get("joint") else axis
                cp = float(d["linear"]) / 1000 if d.get("linear") else cp
            elif r.kind == "tool":
                m, cog, J = payload(d)
                if m is not None:
                    load = (m,) + tuple(cog or (0.0, 0.0, 0.0)) + tuple(J or (0.0, 0.0, 0.0))
            elif lin(r):
                cp = float(d["v"]) / 1000 if d.get("v") else cp
                dist = _approx_mm(d["r"]) if d.get("r") is not None else blend
                apo = dist if dist > 0 else apo
                out.append(MotionSetting("LIN", cp, dist if dist > 0 else 0.0, None, load))
            elif r.kind in ("movej", "movel"):
                axis = max(1, min(100, round(float(d["vj"]) * 100))) if d.get("vj") else axis
                # the plan's exact stop (r = 0) is no C_PTP (round 5); C_DIS on a KR C2 PTP-CP (writer note)
                ptp = cptp is not None and not (d.get("r") is not None and float(d["r"]) <= 0)
                cd = ptp and c2 and k in nxt and lin(recs[nxt[k]])
                out.append(MotionSetting("PTP", None if axis is None else (axis,) * 6,
                                         (cptp[0] if ptp else 0, cd, apo if cd else 0.0), None, load))
        return out
    if dialect == "rapid":
        zone = _approx_mm(blend / 1000.0)
        speed, load = 100.0, None
        for r in recs:
            d = r.data
            if r.kind == "speed":
                speed = round(float(d.get("linear") or 100.0), 1)       # posted with one decimal (speeddata)
            elif r.kind == "tool":
                m, cog, J = payload(d)
                load = (m if m is not None else 0.001,) + tuple(cog or (0.0, 0.0, 1.0)) + tuple(J or (0.0, 0.0, 0.0))
            elif r.kind in ("movej", "movel"):
                zn = _approx_mm(d["r"]) if d.get("r") is not None else zone
                if r.kind == "movel" and d.get("pose") is not None:
                    out.append(MotionSetting("MoveL", round(float(d["v"]), 3) if d.get("v") else speed, zn, None,
                                             load))
                else:
                    out.append(MotionSetting("MoveAbsJ", speed, zn, None, load))
        return out
    raise ValueError("motion settings are read for urscript, krl and rapid (got '{}')".format(dialect))


_SN = r"-?\d+(?:\.\d+)?"          # a posted number (the line grammars allow nothing else where a setting stands)


def read_motion_settings(text: str, dialect: str) -> List[MotionSetting]:
    """What the controller runs each motion of a posted text with (the value in force; see the note above). A motion
    statement that is not in lithocam's form reads as kind 'unreadable: ...' (a difference)."""
    out: List[MotionSetting] = []
    lines = program_lines(text)
    if dialect == "urscript":
        load, tcp = None, None
        for ln, line in enumerate(lines, 1):
            s = _ur_split(line)[0].strip()
            m = re.fullmatch(r"set_tcp\(p\[(" + _SN + r"(?:, " + _SN + r"){5})\]\)", s, re.A)
            if m:
                v = [float(x) for x in m.group(1).split(",")]
                tcp = _frame(_rotvec_matrix(v[3:]), v[:3])
                continue
            if s.startswith("set_tcp"):
                tcp = "runtime"
                continue
            m = re.fullmatch(r"set_payload\((" + _SN + r")(?:, \[(" + _SN + r"), (" + _SN + r"), (" + _SN + r")\])?\)",
                             s, re.A)
            if m:
                load = (float(m.group(1)), None if m.group(2) is None else tuple(float(m.group(i)) for i in (2, 3, 4)))
                continue
            if s.startswith("set_payload"):
                load = "unreadable"
                continue
            if re.match(r"(?:move\w*|servo\w*|speed[jl])\s*\(", s, re.A):
                m = re.fullmatch(r"(move[jlp])\((p?)\[[^\]]*\], a=(" + _SN + r"), v=(" + _SN + r"), r=(" + _SN +
                                 r")\)", s, re.A)
                if m is None:
                    out.append(MotionSetting("unreadable: " + s[:60], line=ln))
                    continue
                kind = m.group(1) + ("_p" if m.group(1) == "movel" and m.group(2) else "")
                if m.group(1) == "movep" and not m.group(2):
                    kind = "movep joints"
                out.append(MotionSetting(kind, float(m.group(4)), float(m.group(5)), float(m.group(3)), load, tcp, ln))
        return out
    if dialect == "krl":
        cp, cdis, cptp, load = None, None, None, None
        axis: List[Optional[int]] = [None] * 6
        for ln, line in enumerate(lines, 1):
            s = _code_part(line, ";", "\"'").strip()
            m = re.fullmatch(r"\$VEL\.CP\s*=\s*(" + _SN + ")", s, re.I | re.A)
            if m:
                cp = float(m.group(1))
                continue
            m = re.fullmatch(r"\$VEL_AXIS\[([1-6])\]\s*=\s*(\d+)", s, re.I | re.A)
            if m:
                axis[int(m.group(1)) - 1] = int(m.group(2))
                continue
            m = re.fullmatch(r"\$APO\.(CDIS|CPTP)\s*=\s*(" + _SN + ")", s, re.I | re.A)
            if m:
                if m.group(1).upper() == "CDIS":
                    cdis = float(m.group(2))
                else:
                    cptp = float(m.group(2))
                continue
            m = re.fullmatch(r"\$LOAD\s*=\s*\{M (" + _SN + r"), CM \{X (" + _SN + r"), Y (" + _SN + r"), Z (" + _SN +
                             r"), A 0, B 0, C 0\}, J \{X (" + _SN + r"), Y (" + _SN + r"), Z (" + _SN + r")\}\}", s, re.A)
            if m:
                load = tuple(float(m.group(i)) for i in range(1, 8))
                continue
            if s.upper().startswith("$LOAD"):
                load = "unreadable"
                continue
            if not re.match(r"(?:PTP|LIN|CIRC|SPTP|SLIN|SCIRC|SPLINE|PTP_REL|LIN_REL|CIRC_REL)\b", s, re.I):
                continue
            m = re.fullmatch(r"(PTP|LIN) \{[^}]*\}( C_PTP)?( C_DIS)?", s, re.A)
            if m is None or (m.group(1) == "LIN" and m.group(2)):
                out.append(MotionSetting("unreadable: " + s[:60], line=ln))
            elif m.group(1) == "LIN":
                out.append(MotionSetting("LIN", cp, cdis if m.group(3) else 0.0, None, load, None, ln))
            else:
                ax = None if all(a is None for a in axis) else tuple(axis)
                out.append(MotionSetting("PTP", ax, (cptp if m.group(2) else 0, bool(m.group(3)),
                                                     cdis if m.group(3) else 0.0), None, load, None, ln))
        return out
    if dialect == "rapid":
        speeds, zones, tools = {}, {}, {}
        stmts = [(ln, st) for ln, line in enumerate(lines, 1) for st in _rapid_statements(line)]
        for _, st in stmts:
            m = re.fullmatch(r"VAR speeddata (\w+) := \[(" + _SN + r"), 500, 5000, 1000\];", st, re.A)
            if m:
                speeds[m.group(1).lower()] = float(m.group(2))
            m = re.fullmatch(r"VAR zonedata (\w+) := \[FALSE, (" + ", ".join(["(" + _SN + ")"] * 6) + r")\];",
                             st, re.A)
            if m:
                z = [float(x) for x in m.group(2).split(",")]
                form = "[FALSE, {:.2f}, {:.2f}, {:.2f}, {:.3f}, {:.2f}, {:.3f}]".format(
                    z[0], z[0], z[0], z[0] / 10, z[0], z[0] / 10)
                zones[m.group(1).lower()] = z[0] if form == "[FALSE, " + m.group(2) + "]" else "not lithocam's form"
            m = re.fullmatch(r"PERS tooldata (\w+) := \[TRUE, \[\[[^\]]*\], \[[^\]]*\]\], \[(" + _SN + r"), \[(" +
                             _SN + r"), (" + _SN + r"), (" + _SN + r")\], \[1, 0, 0, 0\], (" + _SN + r"), (" + _SN +
                             r"), (" + _SN + r")\]\];", st, re.A)
            if m:
                tools[m.group(1).lower()] = tuple(float(m.group(i)) for i in range(2, 9))

        def speed_of(n):
            n = n.lower()
            if n in speeds:
                return speeds[n]
            m = re.fullmatch(r"v(\d+)", n, re.A)
            return float(m.group(1)) if m else "unknown speeddata " + n

        def zone_of(n):
            n = n.lower()
            if n == "fine":
                return 0.0
            if n in zones:
                return zones[n]
            m = re.fullmatch(r"z(\d+)", n, re.A)
            return float(m.group(1)) if m and float(m.group(1)) in _RAPID_ZONES else "unknown zonedata " + n

        def load_of(n):
            n = n.lower()
            return None if n == "tool0" else tools.get(n, "unknown tooldata " + n)
        for ln, st in stmts:
            if not re.match(r"Move\w*\b", st, re.I):
                continue
            # a joint move at the link speed carries its time (\T:=s, the writer's form; the time itself is read back
            # by studio.link_limits.readback_rapid_speed): merge of ur-semantic with tool-upright, 2026-12-07
            m = re.fullmatch(r"(MoveL|MoveAbsJ) \[.*\], (\w+)(?: \\T:=[0-9]+\.[0-9]{3})?, (\w+), (\w+);", st, re.A)
            if m is None:
                out.append(MotionSetting("unreadable: " + st[:60], line=ln))
                continue
            out.append(MotionSetting(m.group(1), speed_of(m.group(2)), zone_of(m.group(3)), None,
                                     load_of(m.group(4)), None, ln))
        return out
    raise ValueError("motion settings are read for urscript, krl and rapid (got '{}')".format(dialect))


def _same(a, b, tol: float) -> bool:
    if a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return (a is None and b is None) or (isinstance(a, str) and a == b)
    if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        return isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)) and len(a) == len(b) and \
            all(_same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    return math.isfinite(float(a)) and abs(float(a) - float(b)) <= tol


def compare_motion_settings(recs: Sequence[Rec], text: str, dialect: str, opt: Optional[Dict] = None
                            ) -> Tuple[int, str]:
    """(motions read back, "" on PASS or the first difference) of the motion settings of a posted URScript, KRL or
    RAPID text against the plan (plan_motion_settings with the writer options `opt`)."""
    try:
        want = plan_motion_settings(recs, dialect, opt)
        got = read_motion_settings(text, dialect)
    except (ValueError, KeyError, TypeError, IndexError) as e:
        return 0, "the motion settings cannot be read: {}".format(e)
    if len(got) != len(want):
        return len(got), "{} motions read back, {} planned".format(len(got), len(want))
    tol = _SETTING_TOL[dialect]
    for k, (g, w) in enumerate(zip(got, want), start=1):
        where = "motion {} (line {})".format(k, g.line)
        if g.kind != w.kind:
            return len(got), "{}: posted as {}, planned {}".format(where, g.kind, w.kind)
        for f in ("speed", "blend", "accel", "load"):
            if not _same(getattr(g, f), getattr(w, f), tol[f]):
                return len(got), "{}: {} posted {}, planned {}".format(where, f, getattr(g, f), getattr(w, f))
        if dialect == "urscript":
            a, b = g.tcp, w.tcp
            if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
                dm, dg = pose_error(a, b)
                ok = dm <= 0.002 and dg <= 0.001
            else:
                ok = (a is None and b is None) or (isinstance(a, str) and a == b)
            if not ok:
                return len(got), "{}: the TCP in force is not the plan's tool".format(where)
    return len(got), ""


@dataclass
class Motion:
    """One motion statement read back from a posted program (read_motions)."""
    cartesian: bool                      # a Cartesian target (URScript movep or pose movel, KRL LIN, RAPID MoveL)
    pose: Optional[np.ndarray] = None    # 4x4 TCP target, metres: URScript in the controller base, KRL and RAPID in
    #                                      the robot root frame (lithocam posts $BASE zero and wobj0)
    tcp: Optional[np.ndarray] = None     # 4x4 TCP in the flange frame in force for this motion (metres); None = none
    #                                      set (tool0)
    line: int = 0                        # line number in the text (1-based)


def _rotvec_matrix(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    a = float(np.linalg.norm(v))
    if a < 1e-15:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _zyx_matrix(a_deg, b_deg, c_deg) -> np.ndarray:
    """KUKA A, B, C: R = Rz(A) Ry(B) Rx(C), the inverse of zyx_deg."""
    a, b, c = (math.radians(float(x)) for x in (a_deg, b_deg, c_deg))
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(c), -math.sin(c)], [0, math.sin(c), math.cos(c)]])
    return Rz @ Ry @ Rx


def _quat_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(np.asarray(q, dtype=float))
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _frame(R, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def _krl_fields(body: str) -> Dict[str, float]:
    out = {}
    for part in body.split(","):
        bits = part.split()
        if len(bits) == 2:
            try:
                out[bits[0]] = float(bits[1])
            except ValueError:
                pass
    return out


def read_motions(text: str, dialect: str) -> List[Motion]:
    """Every motion of a posted URScript, KRL or RAPID program in order (the order joint_targets reads), with the
    Cartesian target the controller runs and the TCP in force: the independent half of the read-back (ACTION_PLAN
    M2.0c, finding 02 F1). The poses come from the target text (URScript p[...] rotation vector, KUKA X Y Z A B C,
    ABB position and quaternion), not from the joint comments."""
    import re
    out: List[Motion] = []
    line_of = lambda pos: text.count("\n", 0, pos) + 1   # noqa: E731
    if dialect == "urscript":
        tcp = None
        for ln, line in enumerate(text.split("\n"), start=1):   # code only (audit round 4: `# set_tcp(...)`)
            code, note = _ur_split(line)
            for m in re.finditer(r"set_tcp\(p\[([^\]]*)\]\)|move[lp]\(p\[([^\]]*)\]|move[jl]\(\[", code):
                if m.group(1) is not None:
                    v = [float(x) for x in m.group(1).split(",")]
                    tcp = _frame(_rotvec_matrix(v[3:]), v[:3])
                elif m.group(2) is not None:
                    if not re.match(r" q \[", note):  # a pose move without its joint note is not read (as before)
                        continue
                    v = [float(x) for x in m.group(2).split(",")]
                    out.append(Motion(True, _frame(_rotvec_matrix(v[3:]), v[:3]), tcp, ln))
                else:
                    out.append(Motion(False, None, tcp, ln))
    elif dialect == "krl":
        tcp = None
        for m in re.finditer(r"\$TOOL = \{([^}]*)\}|LIN \{([^}]*)\}[^;\n]*; q \[|PTP \{(?:(?:E6)?AXIS: ?)?A1 ", text):
            if m.group(1) is not None:
                f = _krl_fields(m.group(1))
                tcp = _frame(_zyx_matrix(f["A"], f["B"], f["C"]), np.array([f["X"], f["Y"], f["Z"]]) / 1000)
            elif m.group(2) is not None:
                f = _krl_fields(m.group(2))
                out.append(Motion(True, _frame(_zyx_matrix(f["A"], f["B"], f["C"]),
                                               np.array([f["X"], f["Y"], f["Z"]]) / 1000), tcp, line_of(m.start())))
            else:
                out.append(Motion(False, None, tcp, line_of(m.start())))
    elif dialect == "rapid":
        tools = {}
        for m in re.finditer(r"PERS tooldata (\w+) := \[TRUE, \[\[([^\]]*)\], \[([^\]]*)\]\]", text):
            p = np.array([float(x) for x in m.group(2).split(",")]) / 1000
            tools[m.group(1)] = _frame(_quat_matrix([float(x) for x in m.group(3).split(",")]), p)
        pat = (r"MoveL \[\[([^\]]*)\], \[([^\]]*)\], \[[^\]]*\], \[[^\]]*\]\], \w+, \w+, (\w+);[^\n]*! q \[|"
               r"MoveAbsJ \[\[[^\]]*\], \[[^\]]*\]\], \w+(?: \\T:=[0-9.]+)?, \w+, (\w+);")
        for m in re.finditer(pat, text):
            name = m.group(3) if m.group(3) is not None else m.group(4)
            tcp = None if name == "tool0" else tools.get(name)
            if name != "tool0" and tcp is None:
                raise ValueError("RAPID read-back: tool {} is used but not declared".format(name))
            if m.group(1) is not None:
                p = np.array([float(x) for x in m.group(1).split(",")]) / 1000
                out.append(Motion(True, _frame(_quat_matrix([float(x) for x in m.group(2).split(",")]), p), tcp,
                                  line_of(m.start())))
            else:
                out.append(Motion(False, None, tcp, line_of(m.start())))
    else:
        raise ValueError("read_motions reads urscript, krl and rapid programs (got '{}')".format(dialect))
    return out


def pose_error(A: np.ndarray, B: np.ndarray) -> Tuple[float, float]:
    """(position difference mm, rotation difference deg) between two 4x4 poses in metres: the angle of A^T B, not
    Euler angle differences (KUKA B = +-90 deg has no unique A and C)."""
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    d = float(np.linalg.norm(A[:3, 3] - B[:3, 3])) * 1000.0
    s = float(np.linalg.norm(A[:3, :3] - B[:3, :3])) / (2.0 * math.sqrt(2.0))    # = sin(angle / 2), exact near 0
    return d, math.degrees(2.0 * math.asin(min(1.0, s)))


def external_axes(text: str, dialect: str, axis: str = "E1") -> List[Optional[float]]:
    """E1 (degrees) of every motion read back from a posted program, in the order joint_targets reads the motions;
    None where a motion has no E1 (KRL without E1, RAPID 9E9). URScript has no external axis: all None.
    axis="E2" reads the printing extruder axis instead (KRL E2, RAPID eax_b)."""
    import re
    out: List[Optional[float]] = []
    slot = 1 if axis == "E2" else 0
    if dialect == "urscript":
        return [None] * len(joint_targets(text, dialect))
    if dialect == "krl":
        for m in re.finditer(r"PTP \{(?:(?:E6)?AXIS: ?)?(A1 [^}]*)\}|LIN \{([^}]*)\}[^;\n]*; q \[[^\]]*\]", text):
            body = m.group(1) if m.group(1) is not None else m.group(2)
            e = [float(p.split()[1]) for p in body.split(",") if p.split() and p.split()[0] == axis]
            out.append(e[0] if e else None)
    elif dialect == "rapid":
        pat = (r"MoveAbsJ \[\[[^\]]*\], \[([^\]]*)\]\]|"
               r"MoveL \[\[[^\]]*\], \[[^\]]*\], \[[^\]]*\], \[([^\]]*)\]\].*! q \[[^\]]*\]")
        for m in re.finditer(pat, text):
            v = (m.group(1) if m.group(1) is not None else m.group(2)).split(",")[slot].strip()
            out.append(None if v.upper() == "9E9" else float(v))
    elif dialect == "cl":
        key = axis.lower()
        out = [None if r.data.get(key) is None else float(r.data[key]) for r in parse_cl(text)
               if r.kind in ("movej", "movel")]
    return out
