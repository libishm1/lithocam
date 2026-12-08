# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Read-back parsers for the output of plug-in posts, and the round-trip check against the records.

A parser returns the program's events in order:
  {"kind": "movej" | "movel", "q": [rad] or None, "pose": 4x4 (metres) or None, "e1": deg or None}
  {"kind": "do", "port": int or name, "value": bool}      {"kind": "wait_di", "port": .., "value": bool}
Poses are the TCP in the frame the program was posted in (lithocam posts set an identity frame), metres.

Formats (Euler conventions from vendor/robodk.py, the toolbox the vendored posts use):
  urscript  movej([q rad]) / movel([q rad]) / movel(p[x y z m, rotation vector rad]); set_standard_digital_out(n, b);
            while (get_standard_digital_in(n) != b)
  krl       PTP {AXIS: A1 .. A6 deg, E1 ..} (also PTP {A1 ..}); LIN {X Y Z mm, A B C deg = rotations about z, y, x,
            E1 ..}; with a .dat file PTP XPn / LIN XPn resolve DECL E6AXIS / E6POS XPn; $OUT[n]=TRUE;
            WAIT FOR ($IN[n]==TRUE)
  rapid     MoveAbsJ [[j deg], [eax]]; MoveL [[x y z mm], [q1 q2 q3 q4 = w x y z], [cf], [eax]];
            MoveL CalcRobT([[j deg], [eax]], ..); SetDO name_n, 0|1; WaitDI name_n, 0|1
  fanuc_ls  /MN  "n:J P[i] .." / "n:L P[i] .."; /POS P[i]{ J1=.. deg | X= Y= Z= mm, W= P= R= deg (H = Rz(R) Ry(P)
            Rx(W)), GP2 J1 = E1 }; DO[n]=ON|OFF ; WAIT DI[n]=ON|OFF
  inform    //POS C0000n= under ///POSTYPE PULSE (pulses; pulses_per_deg) or BASE/USER ///RECTAN (x y z mm,
            rx ry rz deg, H = Rz(rz) Ry(ry) Rx(rx)); //INST MOVJ/MOVL C0000n; DOUT OT#(n) ON|OFF; WAIT IN#(n)=ON|OFF
  val3      start.pgx with nTraj=movej(jJoint[k], ..) / movel(pPoint[k], ..), values from the .dtx beside it:
            jointRx j1..j6 deg, pointRx x y z mm, rx ry rz deg (H = Rx(rx) Ry(ry) Rz(rz)) in its fatherId frame;
            OUT[n]=TRUE; WAIT FOR IN[n]==TRUE
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import PurePosixPath
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

Event = Dict[str, object]
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


# ---------------------------------------------------------------- rotations
def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _T(R, p_mm) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(p_mm, dtype=float) / 1000.0
    return T


def zyx_pose(x, y, z, a, b, c) -> np.ndarray:
    """KUKA X Y Z A B C (mm, deg): Rz(A) Ry(B) Rx(C)."""
    return _T(_rz(math.radians(a)) @ _ry(math.radians(b)) @ _rx(math.radians(c)), [x, y, z])


def wpr_pose(x, y, z, w, p, r) -> np.ndarray:
    """Fanuc / Motoman X Y Z W P R (mm, deg): Rz(R) Ry(P) Rx(W)."""
    return _T(_rz(math.radians(r)) @ _ry(math.radians(p)) @ _rx(math.radians(w)), [x, y, z])


def xyz_pose(x, y, z, rx, ry, rz) -> np.ndarray:
    """Staubli X Y Z RX RY RZ (mm, deg): Rx(rx) Ry(ry) Rz(rz)."""
    return _T(_rx(math.radians(rx)) @ _ry(math.radians(ry)) @ _rz(math.radians(rz)), [x, y, z])


def quat_pose(x, y, z, w, qx, qy, qz) -> np.ndarray:
    n = math.sqrt(w * w + qx * qx + qy * qy + qz * qz)
    w, qx, qy, qz = w / n, qx / n, qy / n, qz / n
    R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * w), 2 * (qx * qz + qy * w)],
                  [2 * (qx * qy + qz * w), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * w)],
                  [2 * (qx * qz - qy * w), 2 * (qy * qz + qx * w), 1 - 2 * (qx * qx + qy * qy)]])
    return _T(R, [x, y, z])


def rotvec_pose(x, y, z, rx, ry, rz) -> np.ndarray:
    """URScript p[x, y, z, rx, ry, rz] (m, rotation vector rad)."""
    v = np.array([rx, ry, rz], dtype=float)
    a = float(np.linalg.norm(v))
    R = np.eye(3)
    if a > 1e-12:
        k = v / a
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]
    return T


def _nums(s: str) -> List[float]:
    return [float(v) for v in re.findall(NUM, s)]


def _port(name: str):
    m = re.search(r"(\d+)$", name.strip())
    return int(m.group(1)) if m else name.strip()


def _onoff(s: str) -> bool:
    return s.strip().upper() in ("ON", "TRUE", "1")


def _move(kind, q_deg=None, pose=None, e1=None, q_rad=None) -> Event:
    q = list(q_rad) if q_rad is not None else (None if q_deg is None else [math.radians(v) for v in q_deg])
    return {"kind": kind, "q": q, "pose": pose, "e1": e1}


# ---------------------------------------------------------------- URScript
def parse_urscript(text: str) -> List[Event]:
    out: List[Event] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"move([jl])\(\s*(p?)\[([^\]]*)\]", s)
        if m:
            v = _nums(m.group(3))
            kind = "move" + m.group(1)
            if m.group(2):
                out.append(_move(kind, pose=rotvec_pose(*v[:6])))
            else:
                out.append(_move(kind, q_rad=v[:6]))
            continue
        m = re.match(r"set_standard_digital_out\(\s*(\d+)\s*,\s*(\w+)\s*\)", s)
        if m:
            out.append({"kind": "do", "port": int(m.group(1)), "value": _onoff(m.group(2))})
            continue
        m = re.match(r"while\s*\(?\s*get_standard_digital_in\(\s*(\d+)\s*\)\s*!=\s*(\w+)", s)
        if m:
            out.append({"kind": "wait_di", "port": int(m.group(1)), "value": _onoff(m.group(2))})
    return out


# ---------------------------------------------------------------- KRL
def _krl_target(body: str):
    """(q deg or None, pose or None, e1) from the inside of a KRL aggregate."""
    vals = {}
    for k, v in re.findall(r"\b([A-Z][A-Z0-9]?)\s+(" + NUM + r")", body):
        vals.setdefault(k, float(v))
    e1 = vals.get("E1")
    if "A1" in vals:
        return [vals["A{}".format(i)] for i in range(1, 7)], None, e1
    if all(k in vals for k in ("X", "Y", "Z", "A", "B", "C")):
        return None, zyx_pose(vals["X"], vals["Y"], vals["Z"], vals["A"], vals["B"], vals["C"]), e1
    return None, None, e1


def parse_krl(text: str, dat: str = "") -> List[Event]:
    decl = {}
    for m in re.finditer(r"DECL\s+E6(?:AXIS|POS)\s+(\w+)\s*=\s*\{([^}]*)\}", dat):
        decl[m.group(1)] = m.group(2)
    out: List[Event] = []
    for line in text.splitlines():
        s = line.split(";", 1)[0].strip()
        if not s:
            continue
        m = re.match(r"(PTP|LIN)\s+(?:\{([^}]*)\}|(\w+))", s)
        if m and m.group(3) != "$AXIS_ACT":
            body = m.group(2) if m.group(2) is not None else decl.get(m.group(3))
            if body is None:
                continue
            q, pose, e1 = _krl_target(body)
            out.append(_move("movej" if m.group(1) == "PTP" else "movel", q_deg=q, pose=pose, e1=e1))
            continue
        m = re.match(r"\$OUT\[(\d+)\]\s*=\s*(TRUE|FALSE)", s)
        if m:
            out.append({"kind": "do", "port": int(m.group(1)), "value": m.group(2) == "TRUE"})
            continue
        m = re.match(r"WAIT FOR\s*\(?\s*\$IN\[(\d+)\]\s*==\s*(TRUE|FALSE)", s)
        if m:
            out.append({"kind": "wait_di", "port": int(m.group(1)), "value": m.group(2) == "TRUE"})
    return out


# ---------------------------------------------------------------- RAPID
def _eax(s: str) -> Optional[float]:
    v = s.split(",")[0].strip()
    return None if v.upper().startswith("9E") else float(v)


def parse_rapid(text: str) -> List[Event]:
    out: List[Event] = []
    for line in text.splitlines():
        s = line.split("!", 1)[0].strip()
        if not s:
            continue
        m = re.match(r"MoveAbsJ\s+\[\[([^\]]*)\]\s*,\s*\[([^\]]*)\]\]", s)
        if m:
            out.append(_move("movej", q_deg=_nums(m.group(1))[:6], e1=_eax(m.group(2))))
            continue
        m = re.match(r"MoveL\s+CalcRobT\(\s*\[\[([^\]]*)\]\s*,\s*\[([^\]]*)\]\]", s)
        if m:
            out.append(_move("movel", q_deg=_nums(m.group(1))[:6], e1=_eax(m.group(2))))
            continue
        m = re.match(r"MoveL\s+\[\[([^\]]*)\]\s*,\s*\[([^\]]*)\]\s*,\s*\[[^\]]*\]\s*,\s*\[([^\]]*)\]\]", s)
        if m:
            p, q = _nums(m.group(1)), _nums(m.group(2))
            out.append(_move("movel", pose=quat_pose(*p[:3], *q[:4]), e1=_eax(m.group(3))))
            continue
        m = re.match(r"SetDO\s+(\w+)\s*,\s*(\d)", s)
        if m:
            out.append({"kind": "do", "port": _port(m.group(1)), "name": m.group(1), "value": m.group(2) == "1"})
            continue
        m = re.match(r"WaitDI\s+(\w+)\s*,\s*(\d)", s)
        if m:
            out.append({"kind": "wait_di", "port": _port(m.group(1)), "name": m.group(1),
                        "value": m.group(2) == "1"})
    return out


# ---------------------------------------------------------------- Fanuc LS
def parse_fanuc_ls(text: str) -> List[Event]:
    if "/POS" not in text:
        return []
    mn, pos = text.split("/POS", 1)
    targets: Dict[int, Event] = {}
    for m in re.finditer(r"P\[(\d+)(?::[^\]]*)?\]\s*\{(.*?)\};", pos, re.S):
        body = m.group(2)
        g2 = None
        if "GP2:" in body:
            body, g2 = body.split("GP2:", 1)
        v = dict((k, float(x)) for k, x in re.findall(r"\b([A-Z]\d?)\s*=\s*(" + NUM + r")", body))
        e1 = None
        if g2 is not None:
            j = re.search(r"J1\s*=\s*(" + NUM + r")", g2)
            e1 = float(j.group(1)) if j else None
        elif "E1" in v:
            e1 = v["E1"]
        if "J1" in v:
            targets[int(m.group(1))] = _move("", q_deg=[v["J{}".format(i)] for i in range(1, 7)], e1=e1)
        else:
            targets[int(m.group(1))] = _move("", pose=wpr_pose(v["X"], v["Y"], v["Z"], v["W"], v["P"], v["R"]), e1=e1)
    out: List[Event] = []
    for line in mn.splitlines():
        m = re.match(r"\s*\d+:\s*([JL])\s+P\[(\d+)", line)
        if m:
            t = dict(targets.get(int(m.group(2)), _move("")))
            t["kind"] = "movej" if m.group(1) == "J" else "movel"
            out.append(t)
            continue
        m = re.match(r"\s*\d+:\s*DO\[(\d+)\]\s*=\s*(ON|OFF)", line)
        if m:
            out.append({"kind": "do", "port": int(m.group(1)), "value": m.group(2) == "ON"})
            continue
        m = re.match(r"\s*\d+:\s*WAIT\s+DI\[(\d+)\]\s*=\s*(ON|OFF)", line)
        if m:
            out.append({"kind": "wait_di", "port": int(m.group(1)), "value": m.group(2) == "ON"})
    return out


# ---------------------------------------------------------------- Yaskawa INFORM (JBI)
def parse_inform(text: str, pulses_per_deg: Optional[Sequence[float]] = None) -> List[Event]:
    ppd = list(pulses_per_deg) if pulses_per_deg else [1.0] * 6
    targets: Dict[str, Event] = {}
    postype = "PULSE"
    inst = text.split("//INST", 1)
    for line in inst[0].splitlines():
        s = line.strip()
        m = re.match(r"///POSTYPE\s+(\w+)", s)
        if m:
            postype = m.group(1)
            continue
        m = re.match(r"(C\d+)\s*=\s*(.*)", s)
        if m:
            v = _nums(m.group(2))
            if postype == "PULSE":
                targets[m.group(1)] = _move("", q_deg=[v[i] / ppd[i] for i in range(6)])
            else:
                targets[m.group(1)] = _move("", pose=wpr_pose(*v[:6]))
    out: List[Event] = []
    for line in (inst[1] if len(inst) > 1 else "").splitlines():
        s = line.strip()
        m = re.match(r"MOV([JL])\s+(C\d+)", s)
        if m:
            t = dict(targets.get(m.group(2), _move("")))
            t["kind"] = "movej" if m.group(1) == "J" else "movel"
            out.append(t)
            continue
        m = re.match(r"DOUT\s+OT#\((\d+)\)\s+(ON|OFF)", s)
        if m:
            out.append({"kind": "do", "port": int(m.group(1)), "value": m.group(2) == "ON"})
            continue
        m = re.match(r"WAIT\s+IN#\((\d+)\)\s*=\s*(ON|OFF)", s)
        if m:
            out.append({"kind": "wait_di", "port": int(m.group(1)), "value": m.group(2) == "ON"})
    return out


# ---------------------------------------------------------------- Staubli VAL3
def _dtx(text: str) -> Dict[str, Dict[int, Dict[str, str]]]:
    root = ET.fromstring(text.encode("utf-8"))
    out: Dict[str, Dict[int, Dict[str, str]]] = {}
    for d in root.iter():
        if d.tag.endswith("Data") and d.get("name"):
            vals = {}
            for v in d:
                if v.tag.endswith("Value"):
                    vals[int(v.get("key", "0"))] = dict(v.attrib)
            out[d.get("name")] = vals
    return out


def _frame(db, ref: str) -> np.ndarray:
    m = re.match(r"(\w+)\[(\d+)\]", ref or "")
    if not m or m.group(1) not in db or int(m.group(2)) not in db[m.group(1)]:
        return np.eye(4)
    a = db[m.group(1)][int(m.group(2))]
    T = xyz_pose(*(float(a.get(k, 0.0)) for k in ("x", "y", "z", "rx", "ry", "rz")))
    return _frame(db, a.get("fatherId", "")) @ T


def parse_val3(files: Dict[str, str]) -> List[Event]:
    """The program library: the start.pgx with motion calls and the .dtx in the same folder."""
    out: List[Event] = []
    for path in sorted(files):
        if not path.endswith("start.pgx") or "movej(" not in files[path] and "movel(" not in files[path]:
            continue
        folder = str(PurePosixPath(path).parent)
        dtx = [p for p in files if p.endswith(".dtx") and str(PurePosixPath(p).parent) == folder]
        if not dtx:
            continue
        db = _dtx(files[dtx[0]])
        code = files[path].split("<![CDATA[", 1)[-1]
        for line in code.splitlines():
            s = line.split("//", 1)[0].strip()
            m = re.search(r"move([jl])\(\s*(\w+)\[(\d+)\]", s)
            if m:
                a = db.get(m.group(2), {}).get(int(m.group(3)))
                if a is None or ("j1" in a and "j6" not in a):
                    out.append(_move("move" + m.group(1)))
                elif "j1" in a:
                    out.append(_move("move" + m.group(1), q_deg=[float(a["j{}".format(i)]) for i in range(1, 7)],
                                     e1=float(a["j7"]) if "j7" in a else None))
                elif all(k in a for k in ("x", "y", "z", "rx", "ry", "rz")):
                    T = _frame(db, a.get("fatherId", "")) @ xyz_pose(*(float(a[k]) for k in
                                                                         ("x", "y", "z", "rx", "ry", "rz")))
                    out.append(_move("move" + m.group(1), pose=T))
                else:
                    out.append(_move("move" + m.group(1)))
                continue
            m = re.match(r"\w*OUT\w*\[(\d+)\]\s*=\s*(TRUE|FALSE|true|false)", s)
            if m:
                out.append({"kind": "do", "port": int(m.group(1)), "value": m.group(2).upper() == "TRUE"})
                continue
            m = re.match(r"(?:WAIT FOR|wait\()\s*\w*IN\w*\[(\d+)\]\s*==\s*(TRUE|FALSE|true|false)", s)
            if m:
                out.append({"kind": "wait_di", "port": int(m.group(1)), "value": m.group(2).upper() == "TRUE"})
        break
    return out


# ---------------------------------------------------------------- dispatch
def parse_files(files: Dict[str, str], kind: str, main: Optional[str] = None, **opt) -> List[Event]:
    """Events of a posted program from all its files (relative path -> text)."""
    main = main or next(iter(files))
    if kind == "val3":
        return parse_val3(files)
    text = files[main]
    if kind == "urscript":
        return parse_urscript(text)
    if kind == "krl":
        stem = str(PurePosixPath(main).with_suffix(""))
        dat = next((t for p, t in files.items() if p.lower() == (stem + ".dat").lower()), "")
        return parse_krl(text, dat)
    if kind == "rapid":
        return parse_rapid(text)
    if kind == "fanuc_ls":
        return parse_fanuc_ls(text)
    if kind == "inform":
        return parse_inform(text, opt.get("pulses_per_deg"))
    raise ValueError("no parser '{}'".format(kind))


def read_by(files: Dict[str, str], kind: str, main: Optional[str] = None) -> set:
    """The files parse_files reads for `kind` (round 11: folder mode refuses a program file no parser reads). VAL3:
    the start.pgx parse_val3 takes and its .dtx; KRL: the main file and its .dat; the others: the main file."""
    main = main or next(iter(files))
    if kind == "val3":
        for path in sorted(files):
            if not path.endswith("start.pgx") or "movej(" not in files[path] and "movel(" not in files[path]:
                continue
            folder = str(PurePosixPath(path).parent)
            dtx = [p for p in files if p.endswith(".dtx") and str(PurePosixPath(p).parent) == folder]
            if dtx:
                return {path, dtx[0]}
        return set()
    if kind == "krl":
        stem = str(PurePosixPath(main).with_suffix(""))
        return {main} | {p for p in files if p.lower() == (stem + ".dat").lower()}
    return {main}


def parse(text: Union[str, Dict[str, str]], kind: str, **opt) -> List[Event]:
    if isinstance(text, dict):
        return parse_files(text, kind, **opt)
    return parse_files({"main": text}, kind, "main", **opt)


# ---------------------------------------------------------------- round trip
# read-back tolerances per format: joints (deg), positions (mm), orientation (deg), external axis (deg or mm)
TOL = {"urscript": (1e-4, 0.002, 1e-3, 1e-3), "krl": (1e-4, 0.002, 2e-3, 1e-4), "rapid": (1e-5, 0.002, 1e-3, 1e-5),
       "fanuc_ls": (1e-3, 0.002, 2e-3, 1e-3), "inform": (None, 0.002, 0.01, 1e-3), "val3": (1e-4, 0.002, 2e-3, 1e-4)}


def _rot_err_deg(A, B) -> float:
    R = np.asarray(A)[:3, :3].T @ np.asarray(B)[:3, :3]
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def expected(recs, base_frame=None, fk=None, io_calls=None) -> List[Event]:
    """Events the records ask for, in the order a post writes them: the motions, and the digital I/O (the calls the
    adapter made, which include cell I/O operations; without them the io_set and io_wait records)."""
    B_inv = np.linalg.inv(np.asarray(base_frame if base_frame is not None else np.eye(4), dtype=float))
    out: List[Event] = []
    for r in recs:
        d = r.data
        if r.kind in ("movej", "movel"):
            pose = d.get("pose")
            if pose is None and callable(fk):
                pose = fk(d["q"])
            kind = "movel" if r.kind == "movel" and pose is not None else "movej"
            out.append({"kind": kind, "q": [float(v) for v in d["q"]],
                        "pose": None if pose is None else B_inv @ np.asarray(pose, dtype=float),
                        "e1": None if d.get("e1") is None else float(d["e1"])})
        elif r.kind == "io_set" and io_calls is None:
            out.append({"kind": "do", "port": d["port"], "value": bool(d.get("value", True))})
        elif r.kind == "io_wait" and io_calls is None:
            out.append({"kind": "wait_di", "port": d["port"], "value": bool(d.get("value", True))})
    for method, port, value in io_calls or []:
        out.append({"kind": "do" if method == "setDO" else "wait_di", "port": port, "value": bool(value)})
    return out


def compare(want: List[Event], got: List[Event], kind: str, pulses_per_deg=None) -> Tuple[bool, str]:
    tq, tp, tr, te = TOL[kind]
    if tq is None:   # INFORM pulses: half a pulse of the coarsest joint
        tq = 0.5 / min(pulses_per_deg or [1.0]) * (1 + 1e-6)
    io_w = [e for e in want if e["kind"] in ("do", "wait_di")]
    io_g = [e for e in got if e["kind"] in ("do", "wait_di")]
    mv_w = [e for e in want if e["kind"] in ("movej", "movel")]
    mv_g = [e for e in got if e["kind"] in ("movej", "movel")]
    if len(mv_w) != len(mv_g):
        return False, "{} motions read back, {} posted".format(len(mv_g), len(mv_w))
    for k, (w, g) in enumerate(zip(mv_w, mv_g)):
        if w["kind"] != g["kind"]:
            return False, "motion {}: {} read back as {}".format(k + 1, w["kind"], g["kind"])
        if g["q"] is None and g["pose"] is None:
            return False, "motion {}: no target read back".format(k + 1)
        if g["q"] is not None:
            err = max(abs(math.degrees(a - b)) for a, b in zip(w["q"][:6], g["q"][:6]))
            if err > tq:
                return False, "motion {}: joints differ by {:.6f} deg".format(k + 1, err)
        if g["pose"] is not None:
            if w["pose"] is None:
                return False, "motion {}: a pose read back for a joint target".format(k + 1)
            dp = float(np.linalg.norm(np.asarray(w["pose"])[:3, 3] - np.asarray(g["pose"])[:3, 3])) * 1000.0
            dr = _rot_err_deg(w["pose"], g["pose"])
            if dp > tp or dr > tr:
                return False, "motion {}: pose differs by {:.4f} mm, {:.4f} deg".format(k + 1, dp, dr)
        if w["e1"] is not None and (g["e1"] is None or abs(g["e1"] - w["e1"]) > te):
            return False, "motion {}: E1 {} read back as {}".format(k + 1, w["e1"], g["e1"])
    sw = [(e["kind"], e["port"], e["value"]) for e in io_w]
    sg = [(g["kind"], g.get("name", g["port"]) if isinstance(w["port"], str) else g["port"], g["value"])
          for w, g in zip(io_w, io_g)]
    if len(io_w) != len(io_g) or sw != sg:
        return False, "I/O differs: posted {}, read back {}".format(sw, [(e["kind"], e["port"], e["value"])
                                                                       for e in io_g])
    return True, "{} motions and {} I/O statements read back equal".format(len(mv_g), len(io_g))


def roundtrip(recs, result, kind: str, base_frame=None, fk=None, pulses_per_deg=None) -> Tuple[bool, str]:
    """Parse a PostResult and compare it with the records."""
    files = {p: b.decode("utf-8", errors="replace") for p, b in result.files.items()}
    got = parse_files(files, kind, result.main, pulses_per_deg=pulses_per_deg)
    want = expected(recs, base_frame, fk, getattr(result, "io_calls", None))
    return compare(want, got, kind, pulses_per_deg)
