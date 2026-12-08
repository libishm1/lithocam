# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The independent checker's own reader of posted programs (lithocam.verify.checker). No Qt.

It reads the posted files themselves, with its own patterns (not lithocam.post's readers), every motion statement in
order: its kind (joint or linear), the joint values it carries (URScript movej/movel lists and the "# q [...]" note on
a movep or a movel(p[...]); KRL PTP axis values and the "; q [...]" note on a LIN; RAPID MoveAbsJ and the "! q [...]"
note on a MoveL), the table axis E1 where the dialect has one, and the Cartesian target (URScript p[x, y, z, rx, ry,
rz] m and rotation vector; KRL X Y Z mm, A B C deg as Rz Ry Rx; RAPID [x, y, z] mm and the quaternion [q1, q2, q3, q4] = w x y z) and, for
URScript, the TCP set by set_tcp before it. Dialects without a reader here: None (the checker says so).
"""
from __future__ import annotations

import math
import re
from typing import List, Optional

import numpy as np

DIALECTS = ("urscript", "krl", "rapid")
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


class Motion:
    __slots__ = ("kind", "q", "e1", "pose", "tcp", "line")

    def __init__(self, kind, q, e1=None, pose=None, tcp=None, line=0):
        self.kind, self.q, self.e1, self.pose, self.tcp, self.line = kind, q, e1, pose, tcp, line


def _floats(s: str) -> List[float]:
    return [float(x) for x in re.findall(_NUM, s)]


def _rotvec(v) -> np.ndarray:
    v = np.asarray(v, float)
    a = float(np.linalg.norm(v))
    if a < 1e-15:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


def _abc(a, b, c) -> np.ndarray:
    a, b, c = (math.radians(x) for x in (a, b, c))
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1.0, 0], [-math.sin(b), 0, math.cos(b)]])
    Rx = np.array([[1.0, 0, 0], [0, math.cos(c), -math.sin(c)], [0, math.sin(c), math.cos(c)]])
    return Rz @ Ry @ Rx


def _quat(w, x, y, z) -> np.ndarray:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _pose(R, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def read(text: str, dialect: str) -> Optional[List[Motion]]:
    """Every motion statement of the posted text in order, or None for a dialect without a reader here."""
    if dialect not in DIALECTS:
        return None
    out: List[Motion] = []
    tcp = None
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if dialect == "urscript":
            m = re.match(r"set_tcp\(p\[([^\]]*)\]", line)
            if m:
                v = _floats(m.group(1))
                tcp = _pose(_rotvec(v[3:6]), v[:3])
                continue
            m = re.match(r"(movej|movel)\(\[([^\]]*)\]", line)
            if m:
                out.append(Motion("movej" if m.group(1) == "movej" else "movel", _floats(m.group(2)), tcp=tcp, line=n))
                continue
            # a pose move with its joint note: movep, and movel(p[...]) (a short cut step or a Cartesian cut posted
            # as movel to the pose; the writer puts the same "# q [...]" note on its line)
            m = re.match(r"(?:movep|movel)\(p\[([^\]]*)\].*#\s*q\s*\[([^\]]*)\]", line)
            if m:
                v = _floats(m.group(1))
                out.append(Motion("movel", _floats(m.group(2)), pose=_pose(_rotvec(v[3:6]), v[:3]), tcp=tcp, line=n))
            elif line.startswith(("movej(", "movel(", "movep(")):
                out.append(Motion("unread", [], line=n))
        elif dialect == "krl":
            m = re.match(r"PTP\s*\{(?:E6AXIS:|AXIS:)?\s*([^}]*)\}", line)
            if m:
                kv = dict((p.split()[0], float(p.split()[1])) for p in m.group(1).split(",") if len(p.split()) == 2)
                q = [math.radians(kv[k]) for k in sorted((k for k in kv if re.fullmatch(r"A\d", k)),
                                                         key=lambda s: int(s[1:]))]
                out.append(Motion("movej", q, e1=kv.get("E1"), line=n))
                continue
            m = re.match(r"LIN\s*\{([^}]*)\}.*;\s*q\s*\[([^\]]*)\]", line)
            if m:
                kv = dict((p.split()[0], float(p.split()[1])) for p in m.group(1).split(",") if len(p.split()) == 2)
                pose = None
                if all(k in kv for k in "XYZABC"):
                    pose = _pose(_abc(kv["A"], kv["B"], kv["C"]), np.array([kv["X"], kv["Y"], kv["Z"]]) / 1000.0)
                out.append(Motion("movel", _floats(m.group(2)), e1=kv.get("E1"), pose=pose, line=n))
            elif re.match(r"(PTP|LIN)\s*\{", line):
                out.append(Motion("unread", [], line=n))
        else:
            m = re.match(r"MoveAbsJ\s*\[\[([^\]]*)\]\s*,\s*\[([^\]]*)\]\]", line)
            if m:
                e = m.group(2).split(",")[0].strip()
                out.append(Motion("movej", [math.radians(v) for v in _floats(m.group(1))],
                                  e1=None if e.upper() == "9E9" else float(e), line=n))
                continue
            m = re.match(r"MoveL\s*\[\[([^\]]*)\]\s*,\s*\[([^\]]*)\]\s*,\s*\[[^\]]*\]\s*,\s*\[([^\]]*)\]\].*!\s*q\s*\[([^\]]*)\]",
                         line)
            if m:
                p, qt = _floats(m.group(1)), _floats(m.group(2))
                e = m.group(3).split(",")[0].strip()
                out.append(Motion("movel", _floats(m.group(4)), e1=None if e.upper() == "9E9" else float(e),
                                  pose=_pose(_quat(*qt[:4]), np.array(p[:3]) / 1000.0), line=n))
            elif re.match(r"(MoveAbsJ|MoveL|MoveJ)\s", line):
                out.append(Motion("unread", [], line=n))
    return out
