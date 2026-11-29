# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Replay a posted robot program: RAPID, KRL or URScript text back into a joint (and E1) trajectory.

The motions are read with the read-back parsers of the posts (lithocam.posts_compat.parsers), line by line so each
motion keeps its line number and active tool:

  joints     a joint target (MoveAbsJ, PTP {AXIS ..}, movej([..])) is used as written; a linear move posted by
             lithocam carries the verified joints in its comment ("! q [..]", "; q [..]", "# q [..]") and those are
             used; any other Cartesian target is solved with the station robot's IK (studio.program.solve_start),
             nearest to the previous joints, with the TCP of the active tool (RAPID tooldata, KRL $TOOL, URScript
             set_tcp). URScript poses are in the controller base frame (studio.program.CONTROLLER_BASE).
  table      E1 from each motion (RAPID eax_a, KRL E1); without one, the last operator table instruction lithocam
             posts ("turntable to X deg", the URScript popup); else 0.
  samples    between two targets the replay interpolates joints and table angle at <= max_step_deg, the sampling
             the studio's simulation uses for joint moves. A linear move is drawn through its posted targets (lithocam
             posts cuts densely); between two far-apart linear targets the drawn path is the joint interpolation, not
             the controller's straight line.
  feed       a linear move is a cut (feed True) when its programmed TCP speed (RAPID speeddata or vN, KRL $VEL.CP,
             URScript v=) is below the station's link speed (Station.rapid_speed): lithocam posts links and retracts
             near the stone at that speed. Joint moves are never cuts.
  segments   a new segment at every tool change and at every change of feed; `step` counts tool blocks.

The result is a studio.program.Expansion with key "" (a replayed program is never posted again) and origin
"posted FILE". `Player` steps through any expansion headless: the slider and Play of the studio without a window.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .. import post
from ..posts_compat import parsers
from . import program

SUFFIX_DIALECT = {".mod": "rapid", ".modx": "rapid", ".prg": "rapid", ".src": "krl", ".script": "urscript",
                  ".urscript": "urscript", ".txt": "urscript"}
_NUM = parsers.NUM
_QC = re.compile(r"[!;#]\s*q\s*\[([^\]]*)\]")
_TABLE = re.compile(r"turn(?:table| the table) to\s+(" + _NUM + r")\s*deg", re.I)


@dataclass
class Motion:
    line: int                       # 1-based line in the program text
    kind: str                       # movej | movel
    q: Optional[List[float]]        # radians, as written or from the lithocam comment; None = solve from pose
    pose: Optional[np.ndarray]      # 4x4 TCP pose, metres, the frame the program was posted in
    e1: Optional[float]             # table angle, degrees (None = not written)
    tool: str = ""                  # active tool name ("" = flange)
    q_from: str = ""                # "target" (joints as written), "comment" (lithocam's verified joints), "ik"
    speed: Optional[float] = None   # programmed TCP speed of a linear move, mm/s (None = not read)


@dataclass
class Program:
    dialect: str
    motions: List[Motion]
    tools: Dict[str, np.ndarray] = field(default_factory=dict)   # tool name -> TCP in the flange frame (m)
    table: Dict[int, float] = field(default_factory=dict)        # line -> operator table angle (deg) from there on
    name: str = ""


def dialect_of(path) -> str:
    d = SUFFIX_DIALECT.get(Path(path).suffix.lower())
    if d is None:
        raise ValueError("{}: unknown program type; give the dialect (rapid, krl or urscript)".format(path))
    return d


def _tool_rapid(line: str):
    m = re.search(r"tooldata\s+(\w+)\s*:=\s*\[\s*\w+\s*,\s*\[\[([^\]]*)\]\s*,\s*\[([^\]]*)\]\]", line)
    if not m:
        return None
    p, q = parsers._nums(m.group(2)), parsers._nums(m.group(3))
    return m.group(1), parsers.quat_pose(*p[:3], *q[:4])


def _tool_krl(line: str):
    m = re.search(r"\$TOOL\s*=\s*\{([^}]*)\}(?:\s*;\s*tool\s+(\S+))?", line)
    if not m:
        return None
    v = {k: float(x) for k, x in re.findall(r"\b([XYZABC])\s+(" + _NUM + r")", m.group(1))}
    T = parsers.zyx_pose(*(v.get(k, 0.0) for k in "XYZABC"))
    return (m.group(2) or "TOOL"), T


_RAPID_SPEED = re.compile(r"\]\]\s*,\s*(\w+)\s*,\s*\w+\s*,\s*\w+\s*;")


def _speed_rapid(code: str, speeds: Dict[str, float]) -> Optional[float]:
    """TCP speed (mm/s) of a RAPID move: a declared speeddata, or a predefined vN (N mm/s)."""
    m = _RAPID_SPEED.search(code)
    if not m:
        return None
    name = m.group(1)
    if name in speeds:
        return speeds[name]
    v = re.fullmatch(r"v(\d+)", name)
    return float(v.group(1)) if v else None


def _tool_ur(line: str):
    m = re.search(r"set_tcp\(\s*p\[([^\]]*)\]\s*\)(?:\s*#\s*tool\s+(\S+))?", line)
    if not m:
        return None
    return (m.group(2) or "TCP"), parsers.rotvec_pose(*parsers._nums(m.group(1))[:6])


def read_text(text: str, dialect: str, dat: str = "", name: str = "") -> Program:
    """Motions, tools and operator table angles of a posted program."""
    if dialect not in ("rapid", "krl", "urscript"):
        raise ValueError("replay reads rapid, krl and urscript programs, not '{}'".format(dialect))
    prog = Program(dialect, [], name=name)
    tool = ""
    speeds: Dict[str, float] = {}        # RAPID speeddata declarations, mm/s
    lin_speed = None                     # KRL $VEL.CP, mm/s
    for n, raw in enumerate(text.splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        t = (_tool_rapid if dialect == "rapid" else _tool_krl if dialect == "krl" else _tool_ur)(s)
        if t is not None:
            prog.tools[t[0]] = t[1]
            if dialect != "rapid":           # KRL and URScript: the tool is active from here on
                tool = t[0]
            continue
        if dialect == "rapid":
            sd = re.search(r"speeddata\s+(\w+)\s*:=\s*\[\s*(" + _NUM + r")", s)
            if sd:
                speeds[sd.group(1)] = float(sd.group(2))
                continue
        elif dialect == "krl":
            vc = re.match(r"\$VEL\.CP\s*=\s*(" + _NUM + r")", s)
            if vc:
                lin_speed = float(vc.group(1)) * 1000.0
                continue
        m = _TABLE.search(s)
        if m and not re.search(r"eax_a|E1 to", s):      # an operator turn, not a coordinated E1 note
            prog.table[n] = float(m.group(1))
            continue
        if dialect == "urscript" and s.startswith("movep("):
            mp = re.match(r"movep\(\s*p\[([^\]]*)\]", s)
            if mp:
                prog.motions.append(Motion(n, "movel", None, parsers.rotvec_pose(*parsers._nums(mp.group(1))[:6]),
                                           None, tool, speed=_ur_speed(s)))
            else:
                continue
        else:
            if dialect == "krl" and not re.match(r"(PTP|LIN)\b", s):
                continue
            evs = parsers.parse_krl(s, dat) if dialect == "krl" else parsers.parse(s, dialect)
            evs = [e for e in evs if e["kind"] in ("movej", "movel")]
            if not evs:
                continue
            e = evs[0]
            if dialect == "rapid":
                mt = re.search(r",\s*(\w+)\s*;", s.split("!", 1)[0])
                tool = mt.group(1) if mt else tool
            sp = None
            if e["kind"] == "movel":
                sp = _speed_rapid(s.split("!", 1)[0], speeds) if dialect == "rapid" else \
                    lin_speed if dialect == "krl" else _ur_speed(s)
            prog.motions.append(Motion(n, e["kind"], e["q"], None if e["pose"] is None else np.asarray(e["pose"]),
                                       e.get("e1"), tool, speed=sp))
        mo = prog.motions[-1]
        if mo.q is not None:
            mo.q_from = "target"
        else:
            c = _QC.search(s)
            if c:
                mo.q = [float(v) for v in c.group(1).split(",")]
                mo.q_from = "comment"
    return prog


def _ur_speed(line: str) -> Optional[float]:
    """TCP speed (mm/s) of a URScript linear move: its v= argument (m/s)."""
    m = re.search(r"(?<![A-Za-z_])v\s*=\s*(" + _NUM + r")", line)
    return float(m.group(1)) * 1000.0 if m else None


def read_program(path, dialect: str = "") -> Program:
    """A posted program file; a KRL .src reads the .dat beside it for named targets."""
    path = Path(path)
    dialect = dialect or dialect_of(path)
    dat = ""
    if dialect == "krl":
        d = path.with_suffix(".dat")
        if d.exists():
            dat = d.read_text(encoding="utf-8", errors="replace")
    return read_text(path.read_text(encoding="utf-8", errors="replace"), dialect, dat, path.name)


def _tool_id(name: str) -> str:
    """lithocam posts name RAPID tools t_<id>; the library id is the rest."""
    return name[2:] if name.startswith("t_") else name


def to_expansion(prog: Program, robot, robot_name: str = "", q0: Optional[Sequence[float]] = None,
                 max_step_deg: float = 2.0, base_frame: Optional[np.ndarray] = None, origin: str = "",
                 ignore_comments: bool = False, rapid_speed: Optional[float] = None) -> "program.Expansion":
    """The joint trajectory of a read program as an Expansion. `robot`: the station's robot (studio.kinematics);
    `base_frame`: controller base in the robot base_link (None = CONTROLLER_BASE of robot_name for URScript);
    `ignore_comments`: solve every Cartesian target by IK even where lithocam's joints are noted (a check of the
    IK path); `rapid_speed`: the station's link speed (mm/s, Station.rapid_speed): a linear move programmed at it
    or faster is a link, not a cut (feed False). None = every linear move is a cut."""
    if base_frame is None:
        base_frame = program.CONTROLLER_BASE.get(robot_name, np.eye(4)) if prog.dialect == "urscript" else np.eye(4)
    B = np.asarray(base_frame, dtype=float)
    step = math.radians(max_step_deg)
    q_prev = np.asarray(q0 if q0 is not None else program.HOME.get(robot_name, [0.0] * robot.dof), dtype=float)
    keep_tcp = robot.tcp_offset.copy()
    table_lines = sorted(prog.table)
    segs: List[program.Segment] = []
    recs: List[post.Rec] = [post.Rec("start", {"name": Path(prog.name).stem if prog.name else "replay"})]
    msgs: List[str] = []
    counts = {"target": 0, "comment": 0, "ik": 0}
    failed = 0
    cur = None              # (tool, feed): the open segment's key
    Q, E, F, OK = [], [], [], []
    e_prev = None
    block = -1
    seg_label = ""

    def close():
        if not Q:
            return
        tcp_off = prog.tools.get(cur[0], np.eye(4))
        robot.tcp_offset = tcp_off
        qs = np.asarray(Q, dtype=float)
        tcp = robot.tcp_many(qs)[:, :3, 3]
        es = np.asarray(E, dtype=float)
        segs.append(program.Segment(block, seg_label, qs, np.asarray(F, bool), np.asarray(OK, bool), tcp,
                                    tcp_off.copy(), _tool_id(cur[0]), float(es[0]), es))
        Q.clear()
        E.clear()
        F.clear()
        OK.clear()

    try:
        last_tool = None
        for mo in prog.motions:
            # table angle: the motion's E1, else the operator table angle posted before this line, else the last
            if mo.e1 is not None:
                e_deg = float(mo.e1)
            else:
                k = int(np.searchsorted(table_lines, mo.line)) - 1
                e_deg = prog.table[table_lines[k]] if k >= 0 else (math.degrees(e_prev) if e_prev is not None
                                                                  else 0.0)
            e = math.radians(e_deg)
            q, ok, how = mo.q, True, mo.q_from
            if q is not None and (how == "target" or not ignore_comments):
                q = np.asarray(q, dtype=float)
            else:
                if mo.pose is None:
                    failed += 1
                    continue
                robot.tcp_offset = prog.tools.get(mo.tool, np.eye(4))
                q, ok = program.solve_start(robot, B @ mo.pose, q_prev)
                q = np.asarray(q, dtype=float)
                how = "ik"
                if not ok:
                    failed += 1
            counts[how] += 1
            feed = mo.kind == "movel" and (rapid_speed is None or mo.speed is None or
                                           mo.speed < float(rapid_speed) - 1e-6)
            key = (mo.tool, feed)
            if mo.tool != last_tool:
                block += 1
                last_tool = mo.tool
                recs.append(post.Rec("tool", {"id": _tool_id(mo.tool), "tcp": prog.tools.get(mo.tool, np.eye(4))
                                              .tolist()}))
            if key != cur:
                close()
                cur = key
                seg_label = "line {}: {} {}".format(mo.line, "cuts" if feed else "links" if mo.kind == "movel"
                                                    else "joint moves",
                                                    "with " + _tool_id(mo.tool) if mo.tool else "").strip()
            # densify from the previous sample
            if Q or segs:
                qa = np.asarray(Q[-1] if Q else segs[-1].q[-1], dtype=float)
                ea = E[-1] if E else float(segs[-1].e1[-1])
                jump = max(float(np.max(np.abs(q - qa))), abs(e - ea))
                if jump > step + 1e-12:
                    n = int(math.ceil(jump / step))
                    for t in np.linspace(0.0, 1.0, n + 1)[1:-1]:
                        Q.append(qa + (q - qa) * t)
                        E.append(ea + (e - ea) * t)
                        F.append(feed)
                        OK.append(True)
            Q.append(q)
            E.append(e)
            F.append(feed)
            OK.append(bool(ok))
            extra = {"e1": e_deg} if mo.e1 is not None else {}
            if mo.speed is not None:
                extra["v"] = mo.speed
            recs.append(post.Rec(mo.kind, dict({"q": q.tolist(), "line": mo.line, "cut": feed}, **extra)))
            q_prev, e_prev = q, e
        close()
    finally:
        robot.tcp_offset = keep_tcp
    recs.append(post.Rec("end"))
    msgs.append("replayed {} motions of {} ({}): {} joint targets, {} from lithocam's noted joints, {} by IK{}".format(
        sum(counts.values()), prog.name or "the program", prog.dialect, counts["target"], counts["comment"],
        counts["ik"], ", {} not solved".format(failed) if failed else ""))
    if prog.table:
        msgs.append("operator table angles read from the program: {}".format(
            ", ".join("{:g}".format(v) for v in sorted(set(prog.table.values())))))
    return program.Expansion(segs, recs, msgs, [], "", [], [], origin=origin or "posted {}".format(prog.name))


def load_program(path, station: "program.Station", robot=None, dialect: str = "", q0=None,
                 max_step_deg: float = 2.0) -> "program.Expansion":
    """Read a posted program file and replay it on the station's robot."""
    prog = read_program(path, dialect)
    robot = robot if robot is not None else program.load_robot(station.robot)
    return to_expansion(prog, robot, station.robot, q0=q0, max_step_deg=max_step_deg,
                        origin="posted {}".format(path), rapid_speed=getattr(station, "rapid_speed", None))


def targets(ex: "program.Expansion") -> List[List[float]]:
    """The joint target of every motion record of a replayed (or planned) expansion, radians."""
    return [list(r.data["q"]) for r in ex.records if r.kind in ("movej", "movel")]


# ---------------------------------------------------------------- headless player
class Player:
    """The studio's simulation bar without a window: sample i of an expansion as joints, table angle, active tool,
    segment and the link poses. len(player) samples; `frames(n)` gives n evenly spaced sample indices."""

    def __init__(self, ex: "program.Expansion", robot):
        self.ex, self.robot = ex, robot
        self.ends = np.cumsum([len(s.q) for s in ex.segments]).astype(np.int64)
        self.q = ex.joints()

    def __len__(self) -> int:
        return int(self.ends[-1]) if len(self.ends) else 0

    def segment_of(self, i: int) -> int:
        return int(np.searchsorted(self.ends, i, side="right"))

    def state(self, i: int) -> Dict[str, object]:
        i = int(min(max(i, 0), len(self) - 1))
        k = self.segment_of(i)
        seg = self.ex.segments[k]
        j = i - (int(self.ends[k - 1]) if k > 0 else 0)
        e = float(seg.e1[j]) if seg.e1 is not None and j < len(seg.e1) else float(seg.yaw)
        q = np.asarray(seg.q[j], dtype=float)
        tf = self.robot.link_transforms(q)
        return {"i": i, "segment": k, "step": seg.step, "label": seg.label, "tool": seg.tool, "q": q, "e1": e,
                "feed": bool(seg.feed[j]), "ok": bool(seg.ok[j]), "tcp_offset": seg.tcp_offset, "links": tf,
                "tcp": tf[self.robot.tcp_link] @ seg.tcp_offset}

    def frames(self, n: int) -> List[int]:
        return [int(round(v)) for v in np.linspace(0, max(len(self) - 1, 0), max(int(n), 1))]
