# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""FANUC TP program (.LS, ASCII) writer and its read-back (claim C3: the posted program is the plan).

No FANUC manual is public. Every syntax element below is taken from these public sources; what none of them settles is
refused with the reason, never guessed (search 2026-12-06):
  [S1] ros-industrial/fanuc, fanuc_driver/tpe/ros_movesm.ls (BSD-3-Clause, branch noetic-devel): the file layout
       /PROG, /ATTR (OWNER ... CONTROL_CODE, DEFAULT_GROUP = 1,*,*,*,*), /MN, /POS, /END; numbered /MN lines
       "   2:  !init: not rdy, no ack ;" and a motion line "  22:J PR[2:...] ...% CNT ... ;".
  [S2] kobbled/tp_plus (MIT), test/tp_plus/test_interpreter.rb: "J P[1:foo] 100% CNT0 ;", "J PR[1:foo] 100% FINE
       MROT ;", "L PR[1:foo] 2000mm/sec CNT0 ;", "WAIT 5.00(sec) ;", "DO[1:foo]=ON ;", "DO[1:foo]=OFF ;",
       "UFRAME_NUM=5 ;", "UTOOL_NUM=5 ;", "CALL FOO ;", "PAUSE ;", "! this is a comment ;", "MESSAGE[...] ;".
  [S3] RoboDK Fanuc_R30iA.py, vendored in lithocam/posts_compat/vendor (Apache-2.0, read as reference, not copied):
       the /POS joint position block (P[n]{ / GP1: / UF : u, UT : t, / J1= .. deg, .. J6= .. deg / };), "WAIT DI[n]=ON
       ;", a linear move "L P[n] ...mm/sec" to a joint position, comment and MESSAGE text cut into pieces of at most 20
       characters, program names of letters, digits and _ starting with a letter and at most 10 characters
       (get_safe_name), PROG_SIZE 0 and MEMORY_SIZE 0, and its page size MAX_LINES_X_PROG = 9999.
  [S4] ros-industrial/fanuc fanuc_driver/src/fanuc_joint_streamer_node.cpp with fanuc_utils.cpp (BSD-3-Clause): the
       joints a ROS-Industrial FANUC driver sends to the controller are the URDF joints with J3 + (-J23_factor) * J2
       (the J2/J3 linkage), all other joints unchanged; fanuc_r2000ic_support/launch/
       robot_interface_streaming_r2000ic165f.launch: J23_factor = 1 for the R-2000iC/165F ("-1, 0 or 1").
  [S5] robodk.py (vendored, Apache-2.0) Pose_2_Fanuc = pose_2_xyzrpw: W, P, R are the rotations about X, Y and Z
       (R = Rz(R) Ry(P) Rx(W)); used only in the comment that names the TCP the UTOOL must hold.

Design. Every target is a joint position: the planned joints, J3 written with the J2/J3 linkage of [S4]. The
configuration the controller runs is then the verified one, and no CONFIG string is needed. Each motion ends FINE.
The program sets UFRAME_NUM and UTOOL_NUM from the options (no physical defaults: fanuc_uframe, fanuc_utool, the
numbers taught on the controller); each position carries the same UF and UT.

Refused (RecordNotPosted or ValueError, with the reason):
- Cartesian positions (X Y Z W P R with CONFIG 'F/N U/D T/B, t1, t4, t6'): no public FANUC document states how the
  configuration letters and the turn numbers follow from the joints (the open sources found disagree). The read-back
  refuses any CONFIG or X/Y/Z position. Linear moves go to joint positions [S3].
- Blending (CNT 0..100): no public source relates CNT to a distance; a planned blend (blend_mm, a record radius r)
  refuses unless the caller passes fanuc_blend_as_fine=True, which posts every move FINE [S2] (an exact stop at each
  planned point; stated in a program comment and a WARNING). CNT is never written.
- Paging: no FANUC line limit is published. A program is one file; more than 9999 /MN lines (the open post's page
  size [S3] and the 4-digit line numbers of [S1]) refuses; max_lines, max_bytes and part_name refuse.
- External axes (E1 turntable, E2 extruder: a second motion group is cell configuration), movec, the manual tool
  length entry, analog outputs and register actions, a joint speed that rounds outside 1..100 %, a linear speed under
  1 mm/s, a robot without a sourced J2/J3 linkage factor (option fanuc_j23 with fanuc_j23_source; program.post_options
  fills it for the robots in J23).
- The payload is not posted as an instruction (no source for PAYLOAD[]): a known mass is a comment and a WARNING to set
  the controller's payload schedule; an unknown mass refuses as in KRL and RAPID (post._payload_gate).
- Numbers that are not finite or out of range (audit 2026-12-06): a speed of 0.0, NaN, inf or a bool, a wait or a
  dwell that is negative or not finite, an I/O port < 1, a blend radius NaN, joints not finite; a table driven other
  than by the operator or I/O; a program name that is not text; records without a start record first and an end last;
  a gripper statement with ';' inside.
- TIMER instructions are never written; one in a program refuses at the read-back as an unexplained line. The read-back
  takes printable ASCII only, and no position comment (P[n:...]).
Not verified on a controller or in ROBOGUIDE: SIMULATION and review before any machine use.
"""
from __future__ import annotations

import datetime
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

WRITER = "FANUC TP"
NAME_MAX = 10                   # [S3] get_safe_name(max_chars=10); [S1] ROS_MOVESM has 10
TEXT_MAX = 20                   # [S3] comment and MESSAGE pieces of at most 20 characters
MN_MAX = 9999                   # [S3] MAX_LINES_X_PROG; [S1] 4-digit line numbers
JOINT_TOL_DEG = 0.0005          # the posted resolution (3 decimals, [S3]) of each J value
LIN_MAX = 9999                  # lithocam's bound (a rule, no source): no public FANUC source states the largest L
#                                 speed; a speed of more than 4 digits (10 m/s, beyond any arm's TCP speed) refuses
# More bounds of the same kind (rules, no source; audit round 4): a value beyond them refuses, it is never clamped
# a WAIT or dwell: the shared rule of every writer (post.WAIT_MAX_S, 2^14 s: the largest time a 32-bit float holds to
# the posted 1 ms). Until 2026-12-07 one day (86400 s) here, reachable through table I/O dwells and a direct write
# (merge audit S2); test_post_fanuc checks the two constants are equal
WAIT_MAX_S = 16384.0
PORT_MAX = 9999                 # a DO[] / DI[] number of more than 4 digits
FRAME_MAX = 99                  # a UFRAME_NUM / UTOOL_NUM of more than 2 digits
JOINT_MAX_DEG = 1000.0          # a J value beyond any six-axis arm's joint range (the gate's joint limits come first)
TABLE_MAX_DEG = 3600.0          # an operator table angle of more than ten turns
TCP_MAX_M = 10.0                # a TCP more than 10 m from the flange
J23: Dict[str, Tuple[int, str]] = {
    "fanuc_r2000ic_165f": (1, "ros-industrial/fanuc fanuc_r2000ic_support/launch/robot_interface_streaming_"
                              "r2000ic165f.launch, J23_factor default 1 (BSD-3-Clause)")}
LINKAGE_TAG = "!J2/J3 LINKAGE "  # the program states the linkage factor it was posted with (joint_targets reads it)


def check_stamp(stamp) -> Tuple[str, str]:
    """(YY-MM-DD, HH:MM:SS) of a real date and time, else ValueError."""
    try:
        d, t = stamp
        ok = re.fullmatch(r"\d\d-\d\d-\d\d", d) and re.fullmatch(r"\d\d:\d\d:\d\d", t)
        if ok:
            datetime.datetime.strptime(d + " " + t, "%y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError("the /ATTR stamp {!r} is not a date YY-MM-DD and a time HH:MM:SS".format(stamp))
    return d, t


def attr_lines(n_lines: int, stamp: Tuple[str, str]) -> List[str]:
    """The /ATTR block ([S1]; PROG_SIZE and MEMORY_SIZE 0 as [S3]); stamp = (YY-MM-DD, HH:MM:SS)."""
    return ["/ATTR", "OWNER\t\t= MNEDITOR;", 'COMMENT\t\t= "lithocam";', "PROG_SIZE\t= 0;",
            "CREATE\t\t= DATE {}  TIME {};".format(*stamp), "MODIFIED\t= DATE {}  TIME {};".format(*stamp),
            "FILE_NAME\t= ;", "VERSION\t\t= 0;", "LINE_COUNT\t= {};".format(n_lines), "MEMORY_SIZE\t= 0;",
            "PROTECT\t\t= READ_WRITE;", "TCD:  STACK_SIZE\t= 0,", "      TASK_PRIORITY\t= 50,",
            "      TIME_SLICE\t= 0,", "      BUSY_LAMP_OFF\t= 0,", "      ABORT_REQUEST\t= 0,",
            "      PAUSE_REQUEST\t= 0;", "DEFAULT_GROUP\t= 1,*,*,*,*;", "CONTROL_CODE\t= 00000000 00000000;"]


# ---------------------------------------------------------------- names, joints, settings
def program_name(name, warnings: Optional[List[str]] = None) -> str:
    """The TP program name of `name`: ASCII, letters, digits and _, starting with a letter, at most NAME_MAX
    characters [S3], written in upper case ([S1], [S2]); the change of case is logged. Else ValueError (a name that
    is not text, such as None, too: never posted as 'NONE')."""
    if not isinstance(name, str):
        raise ValueError("not posted: the program name is {!r}, not a text; the FANUC writer needs the name the "
                         "program has on the controller".format(name))
    n = name
    if not n.isascii():
        raise ValueError("not posted: program name '{}' must be ASCII for {}".format(n, WRITER))
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", n) or len(n) > NAME_MAX:
        raise ValueError("not posted: '{}' is not a FANUC TP program name lithocam can post: letters, digits and _, "
                         "starting with a letter, at most {} characters (it has {}). Source: the open RoboDK FANUC "
                         "post (get_safe_name, 10 characters); no FANUC document with the rule is public. Shorten the "
                         "name".format(n, NAME_MAX, len(n)))
    if n.upper() != n and warnings is not None:
        warnings.append("program name '{}' written as '{}' (TP program names are upper case)".format(n, n.upper()))
    return n.upper()


def fanuc_deg(q, j23: int) -> List[float]:
    """Controller joint values (deg) of URDF joints q (rad): J3 = q3 - J23 * q2 [S4], the others q in degrees."""
    q = [float(v) for v in q]
    d = [math.degrees(v) for v in q]
    d[2] = math.degrees(q[2] - j23 * q[1])
    return d


def urdf_rad(J, j23: int) -> List[float]:
    """URDF joints (rad) of controller joint values J (deg): the inverse of fanuc_deg."""
    q = [math.radians(float(v)) for v in J]
    q[2] = q[2] + j23 * q[1]
    return q


def settings(opt: Dict) -> Dict[str, object]:
    """The FANUC options, checked: user frame, tool frame(s), J2/J3 linkage factor and its source."""
    uf, ut = opt.get("fanuc_uframe"), opt.get("fanuc_utool")
    if uf is None or isinstance(uf, bool) or not isinstance(uf, int) or not 0 <= uf <= FRAME_MAX:
        raise ValueError("not posted: the FANUC program needs the user frame number its positions are taught in "
                         "(option fanuc_uframe, an integer 0..{}, as set on the controller); none is assumed".format(
                             FRAME_MAX))
    if isinstance(ut, dict):
        if not ut or any(isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= FRAME_MAX
                         for v in ut.values()):
            raise ValueError("fanuc_utool as a map gives each tool id a tool frame number 1..{}".format(FRAME_MAX))
    elif ut is None or isinstance(ut, bool) or not isinstance(ut, int) or not 1 <= ut <= FRAME_MAX:
        raise ValueError("not posted: the FANUC program needs the tool frame number that holds the planned TCP "
                         "(option fanuc_utool, an integer 1..{}, or a map tool id -> number); none is assumed".format(
                             FRAME_MAX))
    j23, src = opt.get("fanuc_j23"), str(opt.get("fanuc_j23_source") or "").strip()
    if j23 is None or isinstance(j23, bool) or not isinstance(j23, int) or j23 not in (-1, 0, 1) or not src:
        raise ValueError("not posted: the J2/J3 linkage factor of this FANUC robot is not known (option fanuc_j23 "
                         "-1, 0 or 1 with fanuc_j23_source). It decides the J3 value the controller reads; the "
                         "ROS-Industrial FANUC driver states it per robot (robot_interface_streaming_<model>.launch). "
                         "None is assumed")
    for k in ("max_lines", "max_bytes", "part_name"):
        if opt.get(k) not in (None, 0, ""):
            raise ValueError("not posted: {} pages a program, and paging is refused for FANUC TP: no FANUC line "
                             "limit is published (one file, at most {} lines)".format(k, MN_MAX))
    return {"uframe": uf, "utool": ut, "j23": j23, "j23_source": src}


def _finite(v) -> Optional[float]:
    """float(v) when v is a finite real number and not a bool, else None (no truthiness: 0.0 is a number)."""
    if isinstance(v, (bool, np.bool_)):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):        # OverflowError: an int such as 10**400
        return None
    return f + 0.0 if math.isfinite(f) else None          # + 0.0: -0.0 is 0.0


def _deg(v: float) -> str:
    """A posted joint value: 3 decimals [S3], never '-0.000'."""
    return "{:10.3f}".format(round(v, 3) + 0.0)


def _pieces(text, warnings: Optional[List[str]] = None) -> List[str]:
    """Comment or MESSAGE text as posted: printable ASCII (post.ascii_text, line ends and tabs as spaces, any other
    control character as '?'; a change is logged in `warnings`), ';' as ',' and '[' ']' as '(' ')' (they end a
    statement or a MESSAGE), wrapped at word ends into pieces of at most TEXT_MAX characters [S3]."""
    import textwrap
    from . import post
    raw = str(text).replace("\n", " ")
    a = "".join(c if " " <= c <= "~" else "?" for c in post.ascii_text(re.sub(r"[\r\t]", " ", raw)))
    if a != raw and warnings is not None:
        w = "comment written in ASCII for {}: '{}' as '{}'".format(WRITER, raw.strip(), a.strip())
        if w not in warnings:
            warnings.append(w)
    t = a.replace(";", ",").replace("[", "(").replace("]", ")").strip()
    return textwrap.wrap(t, TEXT_MAX, break_long_words=True, break_on_hyphens=False) or [""]


# ---------------------------------------------------------------- the program as a list of statements
@dataclass
class Move:
    kind: str           # "J" or "L"
    speed: int          # percent (J) or mm/sec (L)
    q: List[float]      # planned URDF joints, rad
    uf: int
    ut: int
    rec: int            # record index
    pos: int = 0        # its P number (set by write)


def statements(recs: Sequence, opt: Dict) -> Tuple[str, List[object]]:
    """(program name, the /MN statements in order): Move for a motion, text for any other statement. Records it
    cannot write refuse (RecordNotPosted, ValueError). The writer renders this list and the read-back compares the
    program text with it."""
    from . import post
    s = settings(opt)
    warn = opt.get("warnings") if isinstance(opt.get("warnings"), list) else None
    recs = list(recs)
    # post.write adds the start and end records (post._prepared); a caller of this writer or its read-back gives them
    # too: the start record writes UFRAME_NUM, UTOOL_NUM and the J2/J3 linkage line, the end record the safety net
    if not recs or recs[0].kind != "start" or recs[-1].kind != "end" or \
            any(r.kind in ("start", "end") for r in recs[1:-1]):
        raise ValueError("not posted: the FANUC writer needs the records of one program, a start record first and an "
                         "end record last (they write UFRAME_NUM, UTOOL_NUM, the J2/J3 linkage line and turn drives "
                         "off); post.write adds them")
    fine = bool(opt.get("fanuc_blend_as_fine"))

    def radius(i, r) -> float:
        v = r.data.get("r") if r.kind in ("movej", "movel") else None
        if v is None:
            return 0.0
        f = _finite(v)
        if f is None or f < 0:
            raise ValueError("not posted: record {} ({}) has the blend radius {!r}, not a finite number >= 0".format(
                i, r.kind, v))
        return f
    radii = [radius(i, r) for i, r in enumerate(recs)]
    blended = post.blend_mm(opt, "fanuc") > 0 or any(x > 0 for x in radii)
    if blended and not fine:
        k = next((i for i, x in enumerate(radii) if x > 0), None)
        raise ValueError("not posted: the plan blends moves ({}); FANUC CNT is not related to a distance in any public "
                         "source, so lithocam posts FANUC moves FINE only. Pass fanuc_blend_as_fine=True to post every "
                         "move FINE (an exact stop at each planned point: the path goes through every point, slower, "
                         "with a stop at each; recorded in the program)".format(
                             "blend_mm {:g}".format(post.blend_mm(opt, "fanuc")) if k is None else
                             "record {} has radius {:g} m".format(k, radii[k])))
    name = program_name(recs[0].data.get("name", "lithocam"), warn)
    uf, j23 = s["uframe"], s["j23"]
    utmap = s["utool"] if isinstance(s["utool"], dict) else None
    out: List[object] = []

    def text(prefix: str, t) -> None:
        for p in _pieces(t, warn):
            out.append(prefix.format(p))

    def notposted(ri, r, why):
        return post.RecordNotPosted(WRITER, ri, r.kind, why)

    def port(v, ri, r) -> int:
        f = _finite(v)
        if f is None or f != int(f) or not 1 <= f <= PORT_MAX:
            raise notposted(ri, r, "has the I/O port {!r}; a FANUC DO[] or DI[] number is a whole number 1..{} "
                                   "(lithocam's bound)".format(v, PORT_MAX))
        return int(f)

    def secs(v, ri, r) -> float:
        f = _finite(v)
        if f is None or not 0 <= f <= WAIT_MAX_S:
            raise notposted(ri, r, "waits {!r} s; a FANUC WAIT needs a finite number of seconds 0..{:g} (lithocam's "
                                   "bound)".format(v, WAIT_MAX_S))
        return f

    def ops(ops_, ri, r) -> None:
        for op in ops_:
            k = op[0]
            if k == "do":
                out.append("DO[{}]={}".format(port(op[1], ri, r), "ON" if op[2] else "OFF"))
            elif k == "wait_di":
                out.append("WAIT DI[{}]={}".format(port(op[1], ri, r), "ON" if op[2] else "OFF"))
            elif k == "dwell":
                out.append("WAIT {:.2f}(sec)".format(secs(op[1], ri, r)))
            elif k == "message":
                text("MESSAGE[{}]", op[1])
                out.append("PAUSE")
            elif k == "comment":
                text("!{}", op[1])
            elif k == "call":
                sts = []
                for ln in str(op[1]).split("\n"):
                    t = ln.strip().rstrip(";").strip()
                    if t:
                        if not t.isascii():
                            raise notposted(ri, r, "has the statement '{}', which is not ASCII".format(t))
                        if ";" in t or any(not " " <= c <= "~" for c in t):
                            raise notposted(ri, r, "has the statement {!r}: one TP statement per line, no ';' inside "
                                                   "and printable characters only".format(t))
                        if not re.match(r"[A-Za-z!]", t):
                            raise notposted(ri, r, "has the statement {!r}, which is not a TP statement (an "
                                                   "instruction starts with a letter, a comment with '!')".format(t))
                        sts.append(t)
                if not any(re.match(r"[A-Za-z]", t) for t in sts):     # never a silently dropped action
                    raise notposted(ri, r, "has no TP instruction in its statement {!r} (empty, comments or "
                                           "punctuation only): the action would be dropped".format(str(op[1])))
                out.extend(sts)
            else:   # ao, register, mcode: no public FANUC statement; refused, never a comment (claim C3)
                raise post._op_not_posted(op, WRITER)

    proc, note = post._process(recs, opt, "fanuc")
    # one tool frame number: in force from the start; a map: from the first tool record on (a move before it refuses;
    # no look-ahead, the frame of a later tool is never applied to an earlier move)
    ut_cur = s["utool"] if utmap is None else None
    tcp_of: Dict[int, object] = {}
    jpct: Optional[int] = None
    lin: Optional[float] = None

    def pct(v, ri, r) -> int:
        f = _finite(v)
        p = int(round(f * 100)) if f is not None and 0 < f <= 2 else None
        if p is None or not 1 <= p <= 100:
            raise notposted(ri, r, "has a joint speed of {!r} of the maximum, which is not 1..100 %".format(v))
        return p

    def mm_s(v, ri, r) -> float:
        f = _finite(v)
        if f is None or f <= 0:
            raise notposted(ri, r, "has the linear speed {!r}; a FANUC L move needs a finite speed > 0 mm/sec".format(
                v))
        if round(f) < 1:
            raise notposted(ri, r, "has a linear speed of {:g} mm/s, under 1 mm/sec".format(f))
        if round(f) > LIN_MAX:
            raise notposted(ri, r, "has a linear speed of {:g} mm/s, over {} mm/sec (lithocam's bound for FANUC L "
                                   "speeds: no public FANUC source states one)".format(f, LIN_MAX))
        return f

    for ri, r in enumerate(recs):
        d = r.data
        if r.kind == "start":
            out.append("UFRAME_NUM={}".format(uf))
            if ut_cur is not None:
                out.append("UTOOL_NUM={}".format(ut_cur))
            out.append(LINKAGE_TAG + str(j23))
            if blended:
                w = "blended moves of the plan posted FINE (fanuc_blend_as_fine): an exact stop at each point"
                text("!{}", w)
                if warn is not None and "WARNING: " + w not in warn:
                    warn.append("WARNING: " + w)
            ops(post._start_ops(proc, note), ri, r)
        elif r.kind == "end":
            ops(post._end_ops(proc, opt), ri, r)
        elif r.kind in post.PROCESS_KINDS:
            ops(proc.ops(r.kind, d), ri, r)
        elif r.kind == "dwell":
            out.append("WAIT {:.2f}(sec)".format(secs(d.get("seconds", 0.0), ri, r)))
        elif r.kind == "comment":
            text("!{}", d.get("text", ""))
        elif r.kind == "tool":
            tid = str(d.get("id", ""))
            n = ut_cur if utmap is None else utmap.get(tid)
            if n is None:
                raise notposted(ri, r, "names tool '{}', which has no tool frame number in fanuc_utool".format(tid))
            try:
                T = np.asarray(d["tcp"], dtype=float)
            except (TypeError, ValueError, OverflowError):
                T = np.full(1, np.nan)
            if T.shape != (4, 4) or not np.isfinite(T).all():
                raise notposted(ri, r, "has the TCP {!r}, not a 4x4 matrix of finite numbers".format(d["tcp"]))
            if math.hypot(*T[:3, 3]) > TCP_MAX_M:          # the distance (hypot: no overflow at 1e306)
                raise notposted(ri, r, "has a TCP {:g} m from the flange, more than {:g} m (lithocam's bound)".format(
                    math.hypot(*T[:3, 3]), TCP_MAX_M))
            if n in tcp_of and not np.allclose(tcp_of[n], T, atol=1e-9):
                raise notposted(ri, r, "has another TCP than an earlier tool on tool frame {}: give each tool its own "
                                       "number (fanuc_utool as a map tool id -> number)".format(n))
            tcp_of[n] = T
            ut_cur = n
            m, notes = post._payload_gate(d, opt, "fanuc")
            out.append("UTOOL_NUM={}".format(n))
            a, b, c = post.zyx_deg(T[:3, :3])
            x, y, z = T[:3, 3] * 1000
            text("!{}", "UTOOL {} = tool {}: X {} Y {} Z {} W {} P {} R {} (mm, deg)".format(
                n, tid, *(_deg(v).strip() for v in (x, y, z, c, b, a))))
            if m is not None:
                w = "payload of tool {} ({:.3f} kg) is not posted as an instruction: set the controller's payload " \
                    "schedule".format(tid, m)
                text("!{}", w)
                if warn is not None and "WARNING: " + w not in warn:
                    warn.append("WARNING: " + w)
            for nt in notes:
                text("!{}", nt)
        elif r.kind == "speed":         # a speed given is checked (0.0 is a speed, not "unset")
            if d.get("joint") is not None:
                jpct = pct(d["joint"], ri, r)
            if d.get("linear") is not None:
                lin = mm_s(d["linear"], ri, r)
        elif r.kind in ("movej", "movel"):
            if d.get("e1") is not None or d.get("e2") is not None:
                raise notposted(ri, r, "drives an external axis (E1 or E2); the FANUC writer posts motion group 1 "
                                       "only (a second group is cell configuration)")
            q = [_finite(v) for v in d["q"]]
            if len(q) != 6:
                raise notposted(ri, r, "has {} joints; the FANUC writer posts six-axis arms".format(len(q)))
            if any(v is None for v in q):
                raise notposted(ri, r, "has the joints {!r}, not six finite numbers".format(list(d["q"])))
            Jd = np.degrees(np.asarray(q, dtype=float))
            Jd[2] = np.degrees(q[2] - j23 * q[1])
            if not (np.abs(Jd) <= JOINT_MAX_DEG).all():
                raise notposted(ri, r, "has a controller joint value beyond {:g} deg ({}; lithocam's bound: beyond any "
                                       "six-axis arm's joint range)".format(JOINT_MAX_DEG, list(Jd)))
            if ut_cur is None:
                raise notposted(ri, r, "comes before any tool record, and fanuc_utool is a map: its tool frame is "
                                       "not known")
            if r.kind == "movel":
                if d.get("pose") is None:
                    raise notposted(ri, r, "is a linear move without a pose")
                if d.get("v") is not None:      # a move's own speed stays in force, as KRL $VEL.CP does
                    lin = mm_s(d["v"], ri, r)
                v = lin
                if v is None:
                    raise notposted(ri, r, "has no planned linear speed (a speed record or v): FANUC L moves state "
                                           "their speed; none is assumed")
                out.append(Move("L", int(round(v)), q, uf, ut_cur, ri))
            else:
                if d.get("vj") is not None:     # a move's own joint speed stays in force, as KRL $VEL_AXIS does
                    jpct = pct(d["vj"], ri, r)
                p = jpct
                if p is None:
                    raise notposted(ri, r, "has no planned joint speed (a speed record or vj): FANUC J moves state "
                                           "their speed; none is assumed")
                out.append(Move("J", p, q, uf, ut_cur, ri))
        elif r.kind == "pause":         # seconds < 0: an operator stop (every lithocam writer; seconds -1)
            sec = _finite(d.get("seconds", -1))
            if sec is None:
                raise notposted(ri, r, "has the seconds {!r}, not a finite number (>= 0 a wait, < 0 an operator "
                                       "stop)".format(d.get("seconds")))
            if sec >= 0:
                out.append("WAIT {:.2f}(sec)".format(secs(sec, ri, r)))
            else:
                if d.get("text"):
                    text("MESSAGE[{}]", d["text"])
                out.append("PAUSE")
        elif r.kind == "io_set":
            out.append("DO[{}]={}".format(port(d.get("port"), ri, r), "ON" if d.get("value", True) else "OFF"))
        elif r.kind == "io_wait":
            out.append("WAIT DI[{}]={}".format(port(d.get("port"), ri, r), "ON" if d.get("value", True) else "OFF"))
        elif r.kind == "table" and d.get("driven") == "e1":
            raise notposted(ri, r, "turns the table as external axis E1; the FANUC writer posts motion group 1 only")
        elif r.kind == "table" and d.get("driven") == "io":
            ops(post._table_ops(r, WRITER, ri), ri, r)
        elif r.kind == "table" and d.get("driven") in (None, "operator"):     # the operator turns it: a stop
            deg = _finite(d.get("deg", 0.0))
            if deg is None or abs(deg) > TABLE_MAX_DEG:
                raise notposted(ri, r, "turns the table to {!r} deg, not a finite angle within +-{:g} deg (lithocam's "
                                       "bound)".format(d.get("deg"), TABLE_MAX_DEG))
            text("!{}", "turn the table to {:.3f} deg, then resume".format(round(deg, 3) + 0.0))
            out.append("PAUSE")
        elif r.kind == "table":
            raise notposted(ri, r, "drives the table as {!r}; the FANUC writer posts a table the operator turns (a "
                                   "PAUSE) or a PLC turns by I/O only: an external axis or positioner is a second "
                                   "motion group (cell configuration)".format(d.get("driven")))
        elif r.kind == "gripper":
            ops([("call", post._gripper_call(r, opt, WRITER, ri))], ri, r)
        elif r.kind == "call":
            nm = d.get("name")
            if not isinstance(nm, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", nm) or len(nm) > NAME_MAX:
                raise notposted(ri, r, "calls {!r}, which is not a FANUC TP program name (a text of letters, digits "
                                       "and _, starting with a letter, at most {} characters)".format(nm, NAME_MAX))
            out.append("CALL {}".format(nm.upper()))
        elif r.kind == "io_map":
            pass
        elif r.kind == "tool_length":
            raise notposted(ri, r, "asks the operator for a measured tool length; the FANUC writer has no sourced "
                                   "operator entry and register statements for it")
        else:       # movec and every kind this writer does not post
            raise post.RecordNotPosted(WRITER, ri, r.kind)
    if len(out) > MN_MAX:
        raise ValueError("not posted: the FANUC program has {} lines, more than {} (the open post's page size; no "
                         "FANUC limit is published and paging is refused for FANUC TP)".format(len(out), MN_MAX))
    return name, out


def _mn_line(k: int, st) -> str:
    if isinstance(st, Move):
        return "{:4d}:{} P[{}] {} FINE ;".format(k, st.kind, st.pos, "{}%".format(st.speed) if st.kind == "J" else
                                               "{}mm/sec".format(st.speed))
    return "{:4d}:  {} ;".format(k, st)


def write(recs: Sequence, opt: Dict) -> str:
    """The .LS text of the records (post.write dialect "fanuc")."""
    name, sts = statements(recs, opt)
    j23 = settings(opt)["j23"]
    stamp = opt.get("fanuc_stamp")
    if stamp is None:
        now = datetime.datetime.now()
        stamp = (now.strftime("%y-%m-%d"), now.strftime("%H:%M:%S"))
    stamp = check_stamp(stamp)
    mn, pos, k = [], [], 0
    for i, st in enumerate(sts, start=1):
        if isinstance(st, Move):
            k += 1
            st.pos = k
            J = fanuc_deg(st.q, j23)
            pos += ["P[{}]{{".format(k), "   GP1:", "\tUF : {}, UT : {},".format(st.uf, st.ut),
                    "\tJ1={} deg,\tJ2={} deg,\tJ3={} deg,".format(*map(_deg, J[:3])),
                    "\tJ4={} deg,\tJ5={} deg,\tJ6={} deg".format(*map(_deg, J[3:])), "};"]
        mn.append(_mn_line(i, st))
    lines = ["/PROG  " + name] + attr_lines(len(mn), tuple(stamp)) + ["/MN"] + mn + ["/POS"] + pos + ["/END"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- read-back
# numbers as lithocam writes them: no leading zeros (0001:, P[01], UF : 01 refuse)
_INT = r"(?:0|[1-9]\d*)"
_NUM = r"(?!-0\.000)-?{}\.\d{{3}}".format(_INT)        # never '-0.000' (the writer writes 0.000)
_POS_J1 = re.compile(r"\tJ1= *({n}) deg,\tJ2= *({n}) deg,\tJ3= *({n}) deg,".format(n=_NUM))
_POS_J4 = re.compile(r"\tJ4= *({n}) deg,\tJ5= *({n}) deg,\tJ6= *({n}) deg".format(n=_NUM))
_MN = re.compile(r"( {0,3}\d{1,4}):([JL ]) ([^;]*) ;")     # one statement: no ';' inside
_MOTION = re.compile(r"P\[([1-9]\d*)\] (?:([1-9]\d*)%|([1-9]\d*)mm/sec) (FINE|CNT\d+)(.*)")


@dataclass
class Parsed:
    name: str
    stamp: Tuple[str, str]
    mn: List[Tuple[int, str, str]]                        # (line number in the file, kind J/L/space, statement)
    pos: Dict[int, Tuple[int, int, List[float], int]]     # P number -> (uf, ut, J1..J6 deg, line in the file)


def parse(text: str) -> Parsed:
    """Every line of a .LS program as lithocam writes it; any other line, a CONFIG or Cartesian position, a missing
    or misplaced section raises ValueError naming the line."""
    if "\r" in text:
        raise ValueError("the program has a carriage return; lithocam's FANUC files end lines with LF only")
    bad = next((i for i, c in enumerate(text) if not (" " <= c <= "~" or c in "\t\n")), None)
    if bad is not None:
        raise ValueError("line {} has the character {!r}: lithocam's FANUC files are printable ASCII, tabs and line "
                         "ends only".format(text.count("\n", 0, bad) + 1, text[bad]))
    if not text.endswith("\n"):
        raise ValueError("the program does not end with a line end (no /END line closes it)")
    L = text[:-1].split("\n")
    m = re.fullmatch(r"/PROG  ([A-Z][A-Z0-9_]*)", L[0]) if L else None
    if not m:
        raise ValueError("line 1 is not '/PROG  <NAME>': {!r}".format(L[0][:60] if L else ""))
    name = m.group(1)
    if len(L) < 21 or not L[1] == "/ATTR":
        raise ValueError("line 2 is not /ATTR")
    st = re.fullmatch(r"CREATE\t\t= DATE (\d\d-\d\d-\d\d)  TIME (\d\d:\d\d:\d\d);", L[5])
    if not st:
        raise ValueError("line 6 is not the CREATE date line")
    stamp = check_stamp((st.group(1), st.group(2)))     # a real date and time (MODIFIED must equal it: /ATTR)
    try:
        i_mn = L.index("/MN")
    except ValueError:
        raise ValueError("no /MN line") from None
    if "/POS" not in L[i_mn:]:
        raise ValueError("no /POS line after /MN")
    i_pos = i_mn + L[i_mn:].index("/POS")
    if L[-1] != "/END":
        raise ValueError("the last line is not /END: {!r}".format(L[-1][:60]))
    if L.count("/END") != 1:
        raise ValueError("/END is not the last line only")
    attr = attr_lines(i_pos - i_mn - 1, stamp)
    if L[1:i_mn] != attr:
        bad = next((k for k in range(len(attr)) if k + 1 >= i_mn or L[k + 1] != attr[k]), len(attr))
        raise ValueError("the /ATTR block differs at line {} ({!r}; LINE_COUNT must be the {} /MN lines)".format(
            bad + 2, L[bad + 1][:60] if bad + 1 < i_mn else "missing", i_pos - i_mn - 1))
    mn = []
    for k in range(i_mn + 1, i_pos):
        g = _MN.fullmatch(L[k])
        if not g or g.group(1) != "{:4d}".format(len(mn) + 1):
            raise ValueError("line {} is not /MN line {}: {!r}".format(k + 1, len(mn) + 1, L[k][:60]))
        mn.append((k + 1, g.group(2), g.group(3)))
    pos: Dict[int, Tuple[int, int, List[float], int]] = {}
    k = i_pos + 1
    while k < len(L) - 1:
        blk = L[k:k + 6]
        h = re.fullmatch(r"P\[([1-9]\d*)\]\{", blk[0])      # lithocam plans no position comment (P[n:tag])
        if not h:
            raise ValueError("line {} in /POS is not a position: {!r}".format(k + 1, blk[0][:60]))
        if any("CONFIG" in x for x in blk) or any(re.match(r"\s*X\s*=", x) for x in blk):
            raise ValueError("P[{}] (line {}) is a Cartesian position with CONFIG: refused, lithocam posts joint "
                             "positions only (no public FANUC document defines CONFIG from the joints)".format(
                                 h.group(1), k + 1))
        u = re.fullmatch(r"\tUF : ({}), UT : ([1-9]\d*),".format(_INT), blk[2]) if len(blk) > 2 else None
        a = _POS_J1.fullmatch(blk[3]) if len(blk) > 3 else None
        b = _POS_J4.fullmatch(blk[4]) if len(blk) > 4 else None
        if len(blk) < 6 or blk[1] != "   GP1:" or not u or not a or not b or blk[5] != "};":
            raise ValueError("P[{}] (line {}) is not a joint position of group 1 as lithocam writes it".format(
                h.group(1), k + 1))
        n = int(h.group(1))
        if n != len(pos) + 1:
            raise ValueError("P[{}] (line {}) is out of order: P[{}] expected".format(n, k + 1, len(pos) + 1))
        pos[n] = (int(u.group(1)), int(u.group(2)), [float(x) for x in a.groups() + b.groups()], k + 1)
        k += 6
    return Parsed(name, stamp, mn, pos)


def linkage(p: Parsed) -> int:
    """The J2/J3 linkage factor the program header states: the /MN line after UFRAME_NUM (and UTOOL_NUM) that the
    start record writes. A comment elsewhere with the same text is not read."""
    st = [s if kind == " " else "" for _, kind, s in p.mn[:3]]
    k = 1 if st and re.fullmatch(r"UFRAME_NUM=" + _INT, st[0]) else None
    if k is not None and k < len(st) and re.fullmatch(r"UTOOL_NUM=[1-9]\d*", st[k]):
        k += 1
    if k is None or k >= len(st) or st[k] not in [LINKAGE_TAG + x for x in ("-1", "0", "1")]:
        raise ValueError("the FANUC program header does not state its J2/J3 linkage factor ('{}n' after UFRAME_NUM "
                         "and UTOOL_NUM)".format(LINKAGE_TAG))
    return int(st[k][len(LINKAGE_TAG):])


def joint_targets(text: str) -> List[List[float]]:
    """URDF joints (rad) of every motion, in /MN order, with the linkage factor the program states (LINKAGE_TAG)."""
    p = parse(text)
    j23 = linkage(p)
    out = []
    for _, kind, s in p.mn:
        g = _MOTION.fullmatch(s) if kind in "JL" else None
        if g and int(g.group(1)) in p.pos:
            out.append(urdf_rad(p.pos[int(g.group(1))][2], j23))
    return out


def readback(recs: Sequence, text: str, opt: Dict) -> List[str]:
    """Every line of the program against the plan: /PROG name, /ATTR, each /MN statement in order (motion kind,
    speed, termination, position number; UFRAME_NUM, UTOOL_NUM, DO, WAIT DI, WAIT, PAUSE, MESSAGE, comments, CALL and
    the cell's gripper statements), each /POS joint position (UF, UT and J1..J6 against the planned joints with the
    J2/J3 linkage), every position used once, /END. Returns the PASS lines; raises ValueError on the first
    difference."""
    o = dict(opt)
    o["warnings"] = []
    name, want = statements(list(recs), o)
    j23 = settings(o)["j23"]
    p = parse(text)
    if p.name != name:
        raise ValueError("/PROG {} posted, {} planned".format(p.name, name))
    if o.get("fanuc_stamp") is not None and p.stamp != check_stamp(o["fanuc_stamp"]):
        raise ValueError("/ATTR stamp {} {} posted, {} {} planned (fanuc_stamp)".format(
            *p.stamp, *check_stamp(o["fanuc_stamp"])))
    if len(p.mn) != len(want):
        k = min(len(p.mn), len(want))
        what = "line {} posted, not planned: {!r}".format(p.mn[k][0], p.mn[k][2]) if len(p.mn) > len(want) else \
            "planned statement {} not posted: {}".format(k + 1, _mn_line(k + 1, want[k]).strip() if not isinstance(
                want[k], Move) else "{} move of record {}".format(want[k].kind, want[k].rec))
        # the first statement that differs is the better message when there is one before the end
        for i in range(k):
            if not _same(p, p.mn[i], want[i], j23)[0]:
                what = _same(p, p.mn[i], want[i], j23)[1]
                break
        raise ValueError("{} /MN lines posted, {} planned: {}".format(len(p.mn), len(want), what))
    used, worst, n_io, n_mv = [], 0.0, 0, 0
    for got, w in zip(p.mn, want):
        ok, why = _same(p, got, w, j23)
        if not ok:
            raise ValueError(why)
        if isinstance(w, Move):
            n_mv += 1
            used.append(int(_MOTION.fullmatch(got[2]).group(1)))
            J = p.pos[used[-1]][2]
            worst = max(worst, max(abs(a - b) for a, b in zip(J, fanuc_deg(w.q, j23))))
        elif re.match(r"(DO\[|WAIT |PAUSE$)", w):
            n_io += 1
    if used != list(range(1, len(p.pos) + 1)):
        raise ValueError("the /POS positions are not each used once in order (P numbers {}; {} positions)".format(
            used[:10], len(p.pos)))
    return ["FANUC TP read-back: PASS (/PROG {}, /ATTR, {} /MN lines, {} /POS positions, /END: every line as "
            "planned)".format(name, len(p.mn), len(p.pos)),
            "joint targets: PASS ({} motions, J1..J6 within {:.4f} deg of the plan (largest {:.4f}), J2/J3 linkage "
            "factor {})".format(n_mv, JOINT_TOL_DEG, worst, j23),
            "speeds: PASS ({} motions, J in %, L in mm/sec, FINE)".format(n_mv),
            "I/O: PASS ({} I/O, wait and stop statements, signal, value, order and place)".format(n_io),
            "configuration: joint positions only, no CONFIG posted (the planned joints set the configuration)"]


def _same(p: Parsed, got: Tuple[int, str, str], w, j23: int) -> Tuple[bool, str]:
    line, kind, s = got
    if not isinstance(w, Move):
        if kind != " " or s != w:
            return False, "line {}: posted {!r}, planned {!r}".format(line, ("{} ".format(kind) if kind != " " else "")
                                                                      + s, w)
        return True, ""
    g = _MOTION.fullmatch(s) if kind in "JL" else None
    if not g:
        return False, "line {}: posted {!r}, planned a {} move (record {})".format(line, s, w.kind, w.rec)
    if kind != w.kind:
        return False, "line {}: a {} move posted, {} planned (record {})".format(line, kind, w.kind, w.rec)
    if g.group(4) != "FINE" or g.group(5):
        return False, "line {}: '{}{}' posted, FINE planned".format(line, g.group(4), g.group(5))
    posted = g.group(2) + "%" if g.group(2) is not None else g.group(3) + "mm/sec"
    planned = "{}{}".format(w.speed, "%" if w.kind == "J" else "mm/sec")
    if posted != planned:
        return False, "line {}: speed {} posted, {} planned (record {})".format(line, posted, planned, w.rec)
    n = int(g.group(1))
    if n not in p.pos:
        return False, "line {}: P[{}] is not in /POS".format(line, n)
    uf, ut, J, pl = p.pos[n]
    if (uf, ut) != (w.uf, w.ut):
        return False, "P[{}] (line {}): UF {} UT {} posted, UF {} UT {} planned".format(n, pl, uf, ut, w.uf, w.ut)
    want = fanuc_deg(w.q, j23)
    d = max(abs(a - b) for a, b in zip(J, want))
    if d > JOINT_TOL_DEG + 1e-9:
        return False, "P[{}] (line {}): joints {} deg posted, {} planned (record {}, J2/J3 linkage {})".format(
            n, pl, ", ".join("{:.3f}".format(v) for v in J), ", ".join("{:.3f}".format(v) for v in want), w.rec, j23)
    return True, ""
