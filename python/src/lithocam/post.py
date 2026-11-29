# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Post-processing: a neutral record stream and one writer per controller dialect.

Layer 1 (records) holds what to do, never how a controller spells it. Layer 4 (writers) only formats; it does no
geometry. Joint values come from lithocam's own kinematics (verified IK), so every writer can post joint targets and
the controller runs the configuration lithocam checked. Design notes: docs/POSTPROCESSORS.md.

Record kinds (`Rec.kind`, data keys):
  start(name) end() comment(text) tool(id, tcp: 4x4 in metres, mass kg) speed(linear mm/s, joint 0..1)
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

Dialects: "urscript" (Universal Robots), "krl" (KUKA KRC), "rapid" (ABB IRC5), "cl" (neutral text, one record per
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
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import cell_io

PROCESS_KINDS = ("spindle", "water", "air", "wire", "tool_change", "extruder")   # extruder: lithocam.printing


@dataclass
class Rec:
    kind: str
    data: Dict[str, object] = field(default_factory=dict)


def rotvec(R: np.ndarray) -> np.ndarray:
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    a = math.acos(c)
    if a < 1e-12:
        return np.zeros(3)
    if math.pi - a < 1e-6:
        B = (R + np.eye(3)) / 2
        k = int(np.argmax(np.diag(B)))
        v = B[:, k] / math.sqrt(max(B[k, k], 1e-300))
        return v / np.linalg.norm(v) * a
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(a)) * a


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
    if gen not in KRL_GENERATIONS:
        return
    import re as _re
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
    D10, 2026-11-15. Record keys: mass, cog (mm), inertia (kg m2)."""
    m = d.get("mass")
    m = float(m) if m is not None and float(m) > 0 else None
    cog = d.get("cog")
    cog = [float(v) for v in cog] if cog is not None and len(cog) == 3 else None
    J = d.get("inertia")
    J = [float(v) for v in J] if J is not None and len(J) == 3 else None
    return m, cog, J


def _payload_gate(d: Dict, opt: Dict, dialect: str) -> Tuple[Optional[float], List[str]]:
    """Payload of a tool record for the KRL and RAPID writers: (mass or None, PLACEHOLDER notes). Unknown mass
    refuses the post (ValueError) unless the option allow_unknown_payload; then the program gets a PLACEHOLDER line
    and the `warnings` list a line. A known mass with an unknown centre of gravity or inertia posts the mass and a
    PLACEHOLDER for the rest, also warned. Nothing is posted silently."""
    m, cog, J = payload(d)
    tid = str(d.get("id", ""))
    notes = []
    if m is None:
        if not opt.get("allow_unknown_payload"):
            raise ValueError("tool {}: the payload (spindle, holder and cutter mass) is not known, and the {} program "
                             "would carry it as load data. Enter the mass (the spindle preset or Station.spindle "
                             "mass_kg), or pass allow_unknown_payload=True to post a PLACEHOLDER to set on the "
                             "controller".format(tid or "(unnamed)", dialect.upper()))
        notes.append("PLACEHOLDER: payload of tool {} unknown: set the load data on the controller before "
                     "running".format(tid))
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


def _uses_e1(recs: List[Rec]) -> bool:
    return any((r.kind in ("movej", "movel") and r.data.get("e1") is not None) or
               (r.kind == "table" and r.data.get("driven") == "e1") for r in recs)


def _e1(d) -> Optional[float]:
    v = d.get("e1")
    return None if v is None else float(v)


def _ur_ops(ops) -> List[str]:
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
        elif k == "call":
            out.append("  " + str(op[1]))
        elif k == "dwell":
            out.append("  sleep({:.3f})".format(float(op[1])))
        elif k == "message":
            out.append('  popup("lithocam: {}", blocking=True)'.format(_text(op[1])))
        else:   # comment (and mcode, which validation keeps out of URScript definitions)
            out.append("  # " + _text(op[1]))
    return out


def _call_name(text) -> Optional[str]:
    """The routine a KRL call text names ("name()" or "name(1)"), None for anything else."""
    import re as _re
    m = _re.match(r"\s*([A-Za-z_]\w*)\s*\(", str(text))
    return m.group(1) if m else None


def _krl_ops(ops, calls=None, c2: bool = False) -> List[str]:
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
            out.append("  " + str(op[1]))
            if calls is not None and _call_name(op[1]):
                calls.add(_call_name(op[1]))
        elif k == "dwell":
            out.append("  WAIT SEC {:.3f}".format(float(op[1])))
        elif k == "message":
            out += ["  ; " + _text(op[1]), "  HALT"]
        else:
            out.append("  ; " + _text(op[1]))
    return out


def _rapid_sig(prefix: str, port) -> str:
    return str(port) if isinstance(port, str) else "{}_{}".format(prefix, int(port))


def _rapid_ops(ops) -> List[str]:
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
        elif k == "call":
            t = str(op[1]).strip()
            out.append("    " + (t if t.endswith(";") else t + ";"))
        elif k == "dwell":
            out.append("    WaitTime {:.3f};".format(float(op[1])))
        elif k == "message":
            out += ['    TPWrite "{}";'.format(_text(op[1])[:80]), "    Stop;"]
        else:
            out.append("    ! " + _text(op[1]))
    return out


# ---------------------------------------------------------------- writers
def _urscript(recs: List[Rec], opt: Dict) -> str:
    name = "lithocam"
    out: List[str] = []
    acc_j, acc_l = opt.get("joint_accel", 1.0), opt.get("linear_accel", 0.5)
    vj = opt.get("joint_speed_max", 1.0) * 0.5      # rad/s
    vl = 0.1                                        # m/s
    blend = blend_mm(opt, "urscript") / 1000.0       # URScript blend radii are metres
    fmt = lambda q: "[" + ", ".join("{:.6f}".format(float(v)) for v in q) + "]"   # noqa: E731
    B_inv = np.linalg.inv(np.asarray(opt.get("base_frame", np.eye(4)), dtype=float))
    cut_motion = opt.get("cut_motion", "movel")
    radii = blend_radii(recs, blend)
    proc, note = _process(recs, opt, "urscript")
    if _uses_e1(recs):
        raise ValueError("URScript has no external axis: these records drive the turntable as E1. A UR cell turns "
                         "the table by the operator (table driven 'operator') or by a PLC through I/O ('io').")

    def pose_p(T):
        T = B_inv @ np.asarray(T, dtype=float)
        return "p[{:.6f}, {:.6f}, {:.6f}, {:.6f}, {:.6f}, {:.6f}]".format(*T[:3, 3], *rotvec(T[:3, :3]))

    for k, r in enumerate(recs):
        d = r.data
        if r.kind == "start":
            name = str(d.get("name", name))
            out.append("def {}():".format(name))
            out += _ur_ops(_start_ops(proc, note))
        elif r.kind == "end":
            out += _ur_ops(_end_ops(proc, opt))
            out += ["end", "{}()".format(name)]
        elif r.kind in PROCESS_KINDS:
            out += _ur_ops(proc.ops(r.kind, d))
        elif r.kind == "dwell":
            out.append("  sleep({:.3f})".format(float(d.get("seconds", 0.0))))
        elif r.kind == "comment":
            out.append("  # " + str(d.get("text", "")).replace("\n", " "))
        elif r.kind == "tool":
            T = np.asarray(d["tcp"], dtype=float)
            p = "p[{:.6f}, {:.6f}, {:.6f}, {:.6f}, {:.6f}, {:.6f}]".format(*T[:3, 3], *rotvec(T[:3, :3]))
            out.append("  set_tcp({})  # tool {}".format(p, d.get("id", "")))
            m, cog, _ = payload(d)
            if m is not None and cog is not None:
                out.append("  set_payload({:.3f}, [{:.6f}, {:.6f}, {:.6f}])".format(m, *[c / 1000 for c in cog]))
            elif m is not None:
                out.append("  set_payload({:.3f})  # centre of gravity unknown: set it in the installation".format(m))
            else:
                out.append("  # payload not set: enter the spindle and cutter mass before running")
        elif r.kind == "speed":
            if d.get("linear"):
                vl = float(d["linear"]) / 1000
            if d.get("joint"):
                vj = opt.get("joint_speed_max", 1.0) * float(d["joint"])
        elif r.kind == "movej":
            v = opt.get("joint_speed_max", 1.0) * float(d["vj"]) if d.get("vj") else vj
            rr = float(d["r"]) if d.get("r") is not None else radii[k]
            out.append("  movej({}, a={}, v={:.4f}, r={:.4f})".format(fmt(d["q"]), acc_j, v, rr))
        elif r.kind == "movel":
            v = float(d["v"]) / 1000 if d.get("v") else vl          # record speed in mm/s
            rr = float(d["r"]) if d.get("r") is not None else radii[k]
            if cut_motion == "movep" and d.get("cut") and d.get("pose") is not None:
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
            out += _ur_ops(d.get("ops") or [])
        elif r.kind == "table":   # the UR has no table axis: the operator (or a PLC) turns it
            out.append('  popup("lithocam: turn the table to {:.1f} deg, then Continue", blocking=True)'.format(
                float(d.get("deg", 0.0))))
        elif r.kind == "gripper":
            out.append(opt.get("gripper_call", "  # gripper width {width} mm force {force} N: set the cell's gripper "
                                               "call").format(**{"width": d.get("width", 0), "force": d.get("force", 0)}))
        elif r.kind == "call":
            out.append("  {}()".format(d.get("name", "")))
    return "\n".join(out) + "\n"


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
    gen = krl_generation(opt)
    c2 = gen == "KR C2"
    axis_tag = "" if c2 else "AXIS: "      # the open KR C2 post writes PTP {A1 ..}, the KR C4 post PTP {AXIS: A1 ..}
    calls: set = set()                     # routines the program calls (EXT declarations for KR C2)
    decl_at = [None]                       # index in `out` where the EXT lines of called routines go (KR C2)
    first_motion = [None]                  # KR C2: the first motion must be a complete PTP (KSS 5.5 manual, 7.3)
    e1 = _uses_e1(recs)
    ext = lambda d: (", E1 {:.4f}".format(_e1(d)) if _e1(d) is not None else "") + (   # noqa: E731
        ", E2 {:.4f}".format(float(d["e2"])) if d.get("e2") is not None else "")   # E2: printing extruder axis
    for r in recs:
        d = r.data
        if r.kind == "start":
            krl_check_name(d.get("name", "lithocam"), "program", gen)
            out += ["&ACCESS RVP", "DEF {}()".format(d.get("name", "lithocam"))]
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
            out += _krl_ops(_start_ops(proc, note), calls, c2)
            body0[0] = len(out)
        elif r.kind == "end":
            out += _krl_ops(_end_ops(proc, opt), calls, c2)
            out.append("END")
        elif r.kind in PROCESS_KINDS:
            out += _krl_ops(proc.ops(r.kind, d), calls, c2)
        elif r.kind == "dwell":
            out.append("  WAIT SEC {:.3f}".format(float(d.get("seconds", 0.0))))
        elif r.kind == "comment":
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
        elif r.kind == "speed":
            if d.get("joint"):
                pct = max(1, min(100, round(float(d["joint"]) * 100)))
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
        elif r.kind in ("movej", "movel"):   # joint targets: the verified configuration
            if d.get("vj"):
                pct = max(1, min(100, round(float(d["vj"]) * 100)))
                out += ["  $VEL_AXIS[{}] = {}".format(i, pct) for i in range(1, 7)]
            first_motion[0] = first_motion[0] or "PTP"
            if _e1(d) is not None:
                out.append("  PTP {{E6AXIS: {}{}}}{}".format(deg(d["q"]), ext(d), approx))
            else:
                out.append("  PTP {{{}{}}}{}".format(axis_tag, deg(d["q"]), approx))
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
            out += _krl_ops(d.get("ops") or [], calls, c2)
        elif r.kind == "table":
            out.append("  ; turntable to {:.3f} deg (external axis E1 once the cell defines it)".format(
                float(d.get("deg", 0.0))))
            out.append("  HALT")
        elif r.kind == "gripper":
            out.append("  ; gripper width {} mm force {} N".format(d.get("width", 0), d.get("force", 0)))
        elif r.kind == "call":
            out.append("  {}()".format(d.get("name", "")))
            if _call_name(str(d.get("name", "")) + "("):
                calls.add(str(d.get("name", "")))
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
    extra = ([part_gen] if part_gen else []) + ext_block(calls)      # lines a part adds to its wrapper (upper bound)
    nb = None if nbytes is None else nbytes - sum(len(ln.encode("utf-8")) + 1 for ln in extra)
    chunks = _split_body(body, _krl_stop, limit - 3 - len(extra), "krl", limit, nb)
    parts = part_names(opt, name, len(chunks))
    for p in parts:
        krl_check_name(p, "part", gen)
    main = head +["  ; program split into {} parts of at most {} lines ({}); copy every file to the same folder on "
                   "the controller".format(len(parts), limit, _limit_note(opt, "krl"))] + \
        ["  {}()".format(p) for p in parts] + ["END"]
    main = declared(main, set(parts) | called_in(head))
    if len(main) > limit:
        raise ValueError("the KRL main program needs {} lines to call {} parts, more than max_lines {}".format(
            len(main), len(parts), limit))
    files = ["\n".join(main) + "\n"]
    for p, c in zip(parts, chunks):
        blk = ext_block(called_in(c))
        files.append("\n".join(["&ACCESS RVP", "DEF {}()".format(p)] + ([part_gen] if part_gen else []) + blk + c +
                               ["END"]) + "\n")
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


def _split_body(body: List[str], stop, cap: int, dialect: str, limit: int, nbytes: Optional[int] = None
                ) -> List[List[str]]:
    """Body lines cut into chunks of at most `cap` lines and, with `nbytes`, of at most that many bytes with the
    part's wrapper lines, each cut right after a line where the robot stands still (`stop`), so a split adds no
    stop inside a cut or a blended path (02 F4)."""
    safe = [k + 1 for k, ln in enumerate(body) if stop(ln)] + [len(body)]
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
    e1 = _uses_e1(recs)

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

    def extax(d) -> str:
        v = _e1(d)
        e2 = d.get("e2")                      # eax_b: the printing extruder as a coordinated axis
        return "[{}, {}, 9E9, 9E9, 9E9, 9E9]".format("9E9" if v is None else "{:.4f}".format(v),
                                                     "9E9" if e2 is None else "{:.4f}".format(float(e2)))

    for r in recs:
        d = r.data
        if r.kind == "start":
            name = str(d.get("name", name))
            if e1:
                body += ["    ! eax_a = turntable angle (deg) about +z of the work frame, 0 = the part as loaded; it",
                         "    ! moves in the same MoveAbsJ/MoveL as the arm. PLACEHOLDER: the table's mechanical unit,",
                         "    ! its activation (ActUnit) and calibration are cell configuration, set for your cell"]
            body += _rapid_ops(_start_ops(proc, note))
        elif r.kind == "end":
            body += _rapid_ops(_end_ops(proc, opt))
        elif r.kind in PROCESS_KINDS:
            body += _rapid_ops(proc.ops(r.kind, d))
        elif r.kind == "dwell":
            body.append("    WaitTime {:.3f};".format(float(d.get("seconds", 0.0))))
        elif r.kind == "comment":
            body.append("    ! " + str(d.get("text", "")).replace("\n", " "))
        elif r.kind == "tool":
            T = np.asarray(d["tcp"], dtype=float)
            q = quat(T[:3, :3])
            tool = "t_" + "".join(ch if ch.isalnum() else "_" for ch in str(d.get("id", "tool")))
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
        elif r.kind == "speed":
            n_speed += 1
            speed = "v_lc{}".format(n_speed)
            lin = float(d.get("linear") or 100.0)
            head.append("  VAR speeddata {} := [{:.1f}, 500, 5000, 1000];".format(speed, lin))
        elif r.kind == "movel" and d.get("pose") is not None:
            # straight line to a robtarget (TCP in the robot base, wobj0). Quadrants cf1, cf4, cf6 come from the
            # verified joints; cfx is not derived, so configuration monitoring is off for linear moves and the
            # move keeps the configuration that the joint move before it set.
            if not lin_conf[0]:
                body.append("    ConfL \\Off;")
                lin_conf[0] = True
            T = np.asarray(d["pose"], dtype=float)
            qq = quat(T[:3, :3])
            qd = [math.degrees(float(v)) for v in d["q"]]
            cf = [int(math.floor(qd[j] / 90.0)) for j in (0, 3, 5)]
            sp = speed
            if d.get("v"):
                key = round(float(d["v"]), 3)
                if key not in speeds:
                    speeds[key] = "v_lcf{}".format(len(speeds) + 1)
                    head.append("  VAR speeddata {} := [{:.3f}, 500, 5000, 1000];".format(speeds[key], key))
                sp = speeds[key]
            zn = zone if d.get("r") is None else zone_of(_approx_mm(d["r"]))
            body.append("    MoveL [[{:.3f}, {:.3f}, {:.3f}], [{:.6f}, {:.6f}, {:.6f}, {:.6f}], [{}, {}, {}, 0], "
                        "{}], {}, {}, {};  ! q [{}]".format(
                            *(T[:3, 3] * 1000), *qq, *cf, extax(d), sp, zn, tool,
                            ", ".join("{:.6f}".format(float(v)) for v in d["q"])))
        elif r.kind in ("movej", "movel"):
            body.append("    MoveAbsJ [[{}], {}], {}, {}, {};".format(deg(d["q"]), extax(d), speed, zone, tool))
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
            body += _rapid_ops(d.get("ops") or [])
        elif r.kind == "table":
            body.append("    ! turntable to {:.3f} deg (external axis once the cell defines it)".format(
                float(d.get("deg", 0.0))))
            body.append("    Stop;")
        elif r.kind == "gripper":
            body.append("    ! gripper width {} mm force {} N".format(d.get("width", 0), d.get("force", 0)))
        elif r.kind == "call":
            body.append("    {};".format(d.get("name", "")))
    whole = ["MODULE {}".format(name)] + head + ["  PROC main()"] + body + ["  ENDPROC", "ENDMODULE"]
    limit, nbytes = max_lines(opt, "rapid"), max_bytes(opt)
    if (limit is None and nbytes is None) or not _too_big(whole, limit, nbytes):
        return ["\n".join(whole) + "\n"]
    limit = limit if limit is not None else max(len(whole), 20)
    # a main module (the data declarations, global to the task, and main calling the parts in order) and one module
    # per part with one procedure each
    chunks = _split_body(body, _rapid_stop, limit - 4, "rapid", limit, nbytes)
    parts = part_names(opt, name, len(chunks))
    main = ["MODULE {}".format(name)] + head + ["  PROC main()",
            "    ! program split into {} modules of at most {} lines ({}); load every module into the task".format(
                len(parts), limit, _limit_note(opt, "rapid"))] + ["    {};".format(p) for p in parts] + \
        ["  ENDPROC", "ENDMODULE"]
    if len(main) > limit:
        raise ValueError("the RAPID main module needs {} lines (data and {} calls), more than max_lines {}".format(
            len(main), len(parts), limit))
    files = ["\n".join(main) + "\n"] + ["\n".join(["MODULE {}".format(p), "  PROC {}()".format(p)] + c +
                                                 ["  ENDPROC", "ENDMODULE"]) + "\n" for p, c in zip(parts, chunks)]
    _check_bytes(files, nbytes, "rapid")
    return files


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
            if not (isinstance(L, str) and len(L) == 1 and L.isalpha() and L.isupper()) or L in _GC_RESERVED:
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
    return out


def _gc_comment(text) -> str:
    return "(" + str(text).replace("(", "[").replace(")", "]").replace("\n", " ") + ")"


def _gc_ops(ops, mc: MillMachine, warn: List[str]) -> List[str]:
    from .wiresaw_cnc import _fnum
    out = []
    for op in ops:
        k = op[0]
        if k in ("mcode", "call"):
            out.append(str(op[1]))
        elif k == "dwell":
            out.append("G4 P" + _fnum(float(op[1]) * (1000.0 if mc.dwell_in_ms else 1.0), 3))
        elif k == "message":
            out += [_gc_comment(op[1]), "M0"]
        elif k == "comment":
            out.append(_gc_comment(op[1]))
        else:
            w = "{} {} is not posted in G-code".format(k, op[1])
            warn.append(w)
            out.append(_gc_comment(w))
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
        start = np.array([float(st["last"][Lx]), float(st["last"][Ly]), float(st["last"][Lz])])
        end = P[e]
        if any(lin_limits):     # the points the arc replaces and its extremes along the plane's two axes
            ia, ib = {"G17": (0, 1), "G18": (2, 0), "G19": (1, 2)}[plane]
            t0 = math.atan2(P[0][ib] - c[ib], P[0][ia] - c[ia])
            lo_t, hi_t = min(t0, t0 + sweep), max(t0, t0 + sweep)
            for m in range(int(math.ceil(lo_t / (math.pi / 2))), int(math.floor(hi_t / (math.pi / 2))) + 1):
                Q = c.copy()
                Q[ia] += rad * math.cos(m * math.pi / 2)
                Q[ib] += rad * math.sin(m * math.pi / 2)
                travel(Q, (0.0, 0.0), k)
            for Pk in P[1:e + 1]:
                travel(Pk, (0.0, 0.0), k)
        off = c - start
        ow = {"G17": [("I", 0), ("J", 1)], "G18": [("I", 0), ("K", 2)], "G19": [("J", 1), ("K", 2)]}[plane]
        w = words(end, (0.0, 0.0))
        line = " ".join([plane, "G3" if ccw else "G2"] + w + [L + _num(off[ix], dec) for L, ix in ow] +
                        fword(feed, abs(sweep) * rad, 0.0))
        st["tip"] = end
        st["cut"] = True
        return run[e - 1], [line]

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
                        w = "no tool length compensation for {}: no pocket number in the cell I/O".format(tid)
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
        else:
            w = "{} record not posted in G-code".format(r.kind)
            warn.append(w)
            add([_gc_comment(w)])
        k += 1
    return items


def _gc_header(mc: MillMachine, io, name: str, k: int, n: int, number: Optional[int]) -> List[str]:
    h = []
    if number is not None:
        h.append("O{:04d}".format(number))
    h.append(_gc_comment("lithocam {} file {}/{}".format(name, k, n)))
    h.append(_gc_comment("machine {} kinematics {} tcp {}".format(mc.name, mc.kinematics, "on" if mc.tcp else "off")))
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
    texts = _write_gcode(recs, machine, work_frame, io, tool_length, warnings, name)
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
    # split
    parts: List[List[_GItem]] = []
    if mc.split == "subprograms":
        cap = mc.max_lines - 3
    else:
        worst = len(_gc_header(mc, io_, name, 99, 99, mc.program_number)) + len(mc.footer)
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
        main += ["M98 P{}".format(mc.sub_number + k) for k in range(1, len(parts) + 1)] + list(mc.footer)
        if len(main) > mc.max_lines:
            raise GcodeError("the main program needs {} lines for {} subprograms, more than max_lines".format(
                len(main), len(parts)))
        texts.append("\n".join(_numbered(main, mc.line_numbers)) + "\n")
        for k, part in enumerate(parts, start=1):
            lines = ["O{}".format(mc.sub_number + k), _gc_comment("{} part {}/{}".format(name, k, len(parts)))]
            for it in part:
                lines += it.lines
            lines.append("M99")
            texts.append("\n".join(_numbered(lines, mc.line_numbers)) + "\n")
        return texts
    for k, part in enumerate(parts, start=1):
        num = None if mc.program_number is None else mc.program_number + k - 1
        lines = _gc_header(mc, io_, name, k, len(parts), num)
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

    @property
    def ok(self) -> bool:
        return self.matched == self.n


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
                  io=None) -> GcodeCheck:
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
        hints = [r.data.get("rotary") for r in recs if r.kind in ("movel", "movej") and r.data.get("pose") is not None]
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
    return chk


WRITERS: Dict[str, Callable[[List[Rec], Dict], str]] = {"urscript": _urscript, "krl": _krl, "rapid": _rapid,
                                                         "cl": _cl, "gcode": _gcode}
FILE_WRITERS: Dict[str, Callable[[List[Rec], Dict], List[str]]] = {"krl": _krl_files, "rapid": _rapid_files}
class _Extensions(dict):
    def __missing__(self, dialect):          # plug-in posts (lithocam.posts_compat) name their own extension
        from . import posts_compat
        if posts_compat.is_post(dialect):
            return posts_compat.extension(dialect)
        raise KeyError(dialect)


EXTENSIONS = _Extensions({"urscript": ".script", "krl": ".src", "rapid": ".mod", "cl": ".cl", "gcode": ".nc"})


def _plugin(dialect: str):
    """lithocam.posts_compat when `dialect` names a plug-in post (docs/POSTPROCESSORS.md, "Plug-in posts")."""
    if dialect in WRITERS:
        return None
    from . import posts_compat
    return posts_compat if posts_compat.is_post(dialect) else None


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
    gives its main program file."""
    if _plugin(dialect) is not None:
        return _plugin(dialect).write(recs, dialect, **options)
    recs = _prepared(recs, dialect, options)
    return WRITERS[dialect](recs, options)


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
    return recs


def write_files(recs: List[Rec], dialect: str, **options) -> List[str]:
    """One text per program file: the G-code split, or a single text for the robot dialects (a plug-in post: every
    file it saves, main program first)."""
    if _plugin(dialect) is not None:
        return _plugin(dialect).write_files(recs, dialect, **options)
    if dialect == "gcode":
        return write_gcode(recs, options.get("machine"), options.get("work_frame"), options.get("io"),
                           options.get("tool_length"), options.get("warnings"))
    if dialect in FILE_WRITERS:          # KRL and RAPID: a main program and its parts when longer than max_lines
        return FILE_WRITERS[dialect](_prepared(recs, dialect, options), options)
    return [write(recs, dialect, **options)]


def program_name(text: str, dialect: str) -> str:
    """The routine or module a program file defines (KRL DEF name, RAPID MODULE name, URScript def), "" if none."""
    import re
    pat = {"krl": r"^\s*(?:GLOBAL\s+)?DEF\s+(\w+)\s*\(", "rapid": r"^\s*MODULE\s+(\w+)",
           "urscript": r"^\s*def\s+(\w+)\s*\("}.get(dialect)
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
    if dialect == "urscript":   # movej/movel joint targets, and the verified joints noted on each movep
        for m in re.finditer(r"move[jl]\(\[([^\]]*)\]|movep\(p\[[^\]]*\][^#\n]*# q \[([^\]]*)\]", text):
            out.append([float(v) for v in (m.group(1) or m.group(2)).split(",")])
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
    elif dialect == "cl":
        out = [list(r.data["q"]) for r in parse_cl(text) if r.kind in ("movej", "movel")]
    return out


@dataclass
class Motion:
    """One motion statement read back from a posted program (read_motions)."""
    cartesian: bool                      # a Cartesian target (URScript movep, KRL LIN, RAPID MoveL); else joints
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
        for m in re.finditer(r"set_tcp\(p\[([^\]]*)\]\)|movep\(p\[([^\]]*)\][^#\n]*# q \[|move[jl]\(\[", text):
            if m.group(1) is not None:
                v = [float(x) for x in m.group(1).split(",")]
                tcp = _frame(_rotvec_matrix(v[3:]), v[:3])
            elif m.group(2) is not None:
                v = [float(x) for x in m.group(2).split(",")]
                out.append(Motion(True, _frame(_rotvec_matrix(v[3:]), v[:3]), tcp, line_of(m.start())))
            else:
                out.append(Motion(False, None, tcp, line_of(m.start())))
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
               r"MoveAbsJ \[\[[^\]]*\], \[[^\]]*\]\], \w+, \w+, (\w+);")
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
