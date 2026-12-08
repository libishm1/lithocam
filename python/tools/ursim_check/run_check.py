# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Run lithocam's posted URScript programs in URSim (UR10e, UR20 or UR30, localhost) and compare the executed joint
path with the planned one.

  python tools/ursim_check/run_check.py --out <dir> [--robot ur10e|ur20|ur30] [dome joints linear io_waits]

--robot must match the simulator's ROBOT_MODEL (UR10 for the UR10e in the e-Series image, UR20, UR30): the run
refuses when the controller's DH (primary interface) differs from lithocam's (urcal.UR_DH).

Per program: post through the studio API (programs.py), send the text on the primary interface, record RTDE at
500 Hz until the program stops, write <out>/<name>.script, <name>.csv and <name>.json, and judge:

- started and ran to its end, no runtime exception, error code or safety message from the controller;
- RTDE safety_status NORMAL and robot_mode RUNNING on every sample; dashboard safetystatus NORMAL after the run;
- every planned waypoint reached, in order (the movej / movel joint targets; the movep poses with their planned
  joints, the `# q` comment);
- no joint outside the limits the controller reports (configuration data);
- the final pose against the last planned waypoint;
- I/O: each set_standard_digital_out seen in actual_digital_output_bits, in order, while the robot stands at the
  waypoint before it, and each sleep() measured.

Tolerances are taken from the controller and the posted text, none is a chosen physical value:
- tracking: |target - actual| URSim reports at the matched sample and the next (TCP position, orientation, joints);
- the posted precision: 6 decimals (0.5e-6 rad or m), carried through the Jacobian of the kinematics URSim reports
  as the exact box bound (the largest change over the corners of the rounding box);
- the sampling step: half the larger of the steps into and out of the matched sample (RTDE, 500 Hz);
- a pose target's `# q` note must be the joints of that pose (FK within both roundings), else the waypoint fails;
- r: the blend radius posted on the waypoint (a blended waypoint is passed within r, judged in TCP position only).
Stop points: movej and movep by the joints; movel by the TCP pose (position and orientation, the same terms with
rot_track and the orientation step), its joint residual recorded as information (ruling on F2, 2026-12-06).
"""
import argparse
import csv
import itertools
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ur_links import Dashboard, Primary, RTDE  # noqa: E402

FIELDS = ["timestamp", "actual_q", "target_q", "actual_qd", "actual_TCP_pose", "target_TCP_pose", "robot_mode",
          "safety_status", "runtime_state", "actual_digital_output_bits", "speed_scaling", "target_speed_fraction"]
FREQ = 500.0
ROUND = 0.5e-6                      # the writer's 6 decimals
SAFETY = {1: "NORMAL", 2: "REDUCED", 3: "PROTECTIVE_STOP", 4: "RECOVERY", 5: "SAFEGUARD_STOP",
          6: "SYSTEM_EMERGENCY_STOP", 7: "ROBOT_EMERGENCY_STOP", 8: "VIOLATION", 9: "FAULT"}


# ------------------------------------------------------------------------------------------------ kinematics
def rotvec_to_R(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    if th < 1e-15:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def pose_T(p):
    T = np.eye(4)
    T[:3, :3] = rotvec_to_R(p[3:6])
    T[:3, 3] = p[:3]
    return T


def R_to_rotvec(R):
    """Rotation vector of R, accurate to rounding level at every angle (the algorithm of lithocam.post.rotvec): angle
    atan2(|skew| / 2, (trace - 1) / 2); axis from the skew part below 90 deg, else from the symmetric part
    (R + R^T) / 2 - cos(a) I = (1 - cos(a)) k k^T (largest diagonal), its sign from the skew part."""
    R = np.asarray(R, float)[:3, :3]
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s, c = float(np.linalg.norm(w)) / 2.0, (float(np.trace(R)) - 1.0) / 2.0
    th = math.atan2(s, c)
    if c > 0.0:
        return np.zeros(3) if s == 0.0 else w * (th / (2.0 * s))
    S = (R + R.T) / 2.0 - c * np.eye(3)
    i = int(np.argmax(np.diag(S)))
    k = S[:, i] / math.sqrt(max(float(S[i, i]), 1e-300))
    k = k / np.linalg.norm(k)
    if float(k @ w) < 0.0:
        k = -k
    return k * th


def rot_angle(R1, R2):
    """Angle (rad) between two rotations: 2 asin(|R1 - R2|_F / (2 sqrt 2)), exact near 0 (acos of the trace is not)."""
    return 2.0 * math.asin(min(1.0, float(np.linalg.norm(np.asarray(R1) - np.asarray(R2))) / (2.0 * math.sqrt(2.0))))


def fk(q, dh, tcp=None):
    """Flange (or TCP) pose of joints q with the controller's DH parameters (T = Rz(theta) Tz(d) Tx(a) Rx(alpha))."""
    T = np.eye(4)
    for i in range(6):
        th = q[i] + dh["dh_theta"][i]
        ct, st = math.cos(th), math.sin(th)
        ca, sa = math.cos(dh["dh_alpha"][i]), math.sin(dh["dh_alpha"][i])
        a, d = dh["dh_a"][i], dh["dh_d"][i]
        T = T @ np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d],
                          [0, 0, 0, 1.0]])
    return T @ tcp if tcp is not None else T


def _vee_small(dR):
    """Rotation vector of a small rotation (|angle| << 1): the skew part of dR, exact to second order."""
    return 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])


def jac(q, dh, tcp):
    """6 x 6 Jacobian of the TCP: rows position (m/rad) and base-frame rotation (rad/rad), central differences."""
    J = np.zeros((6, 6))
    h = 1e-6
    for i in range(6):
        qa, qb = np.array(q, float), np.array(q, float)
        qa[i] -= h
        qb[i] += h
        Ta, Tb = fk(qa, dh, tcp), fk(qb, dh, tcp)
        J[:3, i] = (Tb[:3, 3] - Ta[:3, 3]) / (2 * h)
        J[3:, i] = _vee_small(Tb[:3, :3] @ Ta[:3, :3].T) / (2 * h)
    return J


_SIGNS6 = [np.array(s, float) for s in itertools.product((-1.0, 1.0), repeat=6)]
_SIGNS3 = [np.array(s, float) for s in itertools.product((-1.0, 1.0), repeat=3)]


def box_bound(Jrows):
    """Largest |Jrows ds| over the rounding box |ds_j| <= ROUND of the 6 posted joints: max over the 64 corners
    (|J s| is convex in s, so its maximum over the box is at a corner)."""
    return max(float(np.linalg.norm(Jrows @ s)) for s in _SIGNS6) * ROUND


def pose_box(v):
    """For a posted rotation vector v: (largest rotation angle between exp(v) and exp(v + s ROUND) over the 8 corners
    of the rounding box, [(s, base-frame rotation vector of that change)] for the 64 corners of the pose box with
    the position signs s[:3])."""
    R0 = rotvec_to_R(v)
    rots = []
    for s in _SIGNS3:
        dR = rotvec_to_R(np.asarray(v, float) + s * ROUND) @ R0.T
        rots.append(_vee_small(dR))
    worst = max(float(np.linalg.norm(w)) for w in rots)
    return worst, [(sp, w) for sp in _SIGNS3 for w in rots]


# ------------------------------------------------------------------------------------------------ program text
_NUM = r"[-+0-9.eE]+"
_LIST = r"\[([^\]]*)\]"


def _vals(s):
    return [float(x) for x in s.split(",")]


def parse_program(text):
    """Planned events in program order: waypoints (kind, q, pose, r, v, tcp) and I/O and sleep statements."""
    tcp = np.eye(4)
    ev = []
    for ln, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if s.startswith("#"):
            continue
        m = re.match(r"set_tcp\(p" + _LIST, s)
        if m:
            tcp = pose_T(_vals(m.group(1)))
            continue
        m = re.match(r"(movej|movel)\(" + _LIST + r", a=(" + _NUM + r"), v=(" + _NUM + r"), r=(" + _NUM + r")\)", s)
        if m:
            ev.append({"ev": "wp", "line": ln, "kind": m.group(1), "q": _vals(m.group(2)), "pose": None,
                       "a": float(m.group(3)), "v": float(m.group(4)), "r": float(m.group(5)), "tcp": tcp})
            continue
        m = re.match(r"(movep|movel)\(p" + _LIST + r", a=(" + _NUM + r"), v=(" + _NUM + r"), r=(" + _NUM +
                     r")\)\s*# q " + _LIST, s)          # a pose target with its planned joints (movep, short movel)
        if m:
            ev.append({"ev": "wp", "line": ln, "kind": m.group(1), "q": _vals(m.group(6)), "pose": _vals(m.group(2)),
                       "a": float(m.group(3)), "v": float(m.group(4)), "r": float(m.group(5)), "tcp": tcp})
            continue
        if re.match(r"move[a-z]*\(", s):
            ev.append({"ev": "unparsed_motion", "line": ln, "text": s})
            continue
        m = re.match(r"set_standard_digital_out\((\d+), (True|False)\)", s)
        if m:
            ev.append({"ev": "do", "line": ln, "port": int(m.group(1)), "value": m.group(2) == "True"})
            continue
        m = re.match(r"sleep\((" + _NUM + r")\)", s)
        if m:
            ev.append({"ev": "sleep", "line": ln, "seconds": float(m.group(1))})
            continue
        if s.startswith("popup("):
            ev.append({"ev": "popup", "line": ln, "text": s})
    return ev


# ------------------------------------------------------------------------------------------------ controller
def bring_up(dash, rt, log):
    """Power on and release the brakes (dashboard), wait for robot_mode RUNNING (7) on RTDE."""
    if rt.latest()["robot_mode"] == 7:
        return
    log.append(("dashboard", "power on", dash.cmd("power on")))
    _wait(lambda: rt.latest()["robot_mode"] in (5, 7), 60)
    log.append(("dashboard", "brake release", dash.cmd("brake release")))
    if not _wait(lambda: rt.latest()["robot_mode"] == 7, 60):
        raise RuntimeError("robot not RUNNING after brake release: robot_mode {}".format(rt.latest()["robot_mode"]))


def _wait(fn, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if fn():
            return True
        time.sleep(0.05)
    return False


def run_program(text, dash, pr, rt, timeout):
    """Send `text`, answer operator popups, return (rows, messages, actions, outcome)."""
    actions = []
    i0, m0 = len(rt.rows), len(pr.messages)
    t_send = time.time()
    pr.send_program(text)
    outcome = None
    started = _wait(lambda: any(r["runtime_state"] == 2 for r in rt.rows[i0:]) or
                    any(m["type"] in ("runtime_exception", "error_code") for m in pr.messages[m0:]), 10)
    if not started or not any(r["runtime_state"] == 2 for r in rt.rows[i0:]):
        outcome = "not started"
    answered = set()
    answered_at = None
    while outcome is None:
        time.sleep(0.05)
        last = rt.latest()
        for k, m in enumerate(pr.messages[m0:], m0):
            if k in answered:
                continue
            if m["type"] == "request_value" and m["text"].startswith("Popup"):
                answered.add(k)
                time.sleep(0.5)                             # the popup is shown, then the operator answers
                actions.append({"t_host": time.time(), "popup": m["text"][5:], "answer": "dashboard close popup",
                                "reply": dash.cmd("close popup")})
                answered_at = (time.time(), len(rt.rows))
        # a close sent before PolyScope shows the popup is lost and the program waits for ever (run 3, attempts 1
        # and 2): while the robot has not moved for 5 s since the answer, the operator answers again (logged)
        if answered_at is not None and time.time() - answered_at[0] > 5.0:
            moved = max([max(abs(v) for v in r["actual_qd"]) for r in rt.rows[answered_at[1]:]] or [0.0]) > 0.0
            if moved:
                answered_at = None
            elif len(actions) < 20:
                actions.append({"t_host": time.time(), "popup": "(no motion 5 s after the answer)",
                                "answer": "dashboard close popup again", "reply": dash.cmd("close popup")})
                answered_at = (time.time(), len(rt.rows))
        if any(m["type"] in ("runtime_exception", "error_code") for m in pr.messages[m0:]):
            time.sleep(0.5)
            outcome = "controller error"
        elif last["safety_status"] != 1 or last["robot_mode"] != 7:
            time.sleep(0.5)
            outcome = "safety {} / robot_mode {}".format(SAFETY.get(last["safety_status"], last["safety_status"]),
                                                         last["robot_mode"])
        elif last["runtime_state"] == 1 and any(m["text"].startswith("PROGRAM_XXX_STOPPED")
                                                for m in pr.messages[m0:]):
            outcome = "ran to its end"
        elif time.time() - t_send > timeout:
            outcome = "timeout {:g} s".format(timeout)
            actions.append({"t_host": time.time(), "dashboard stop": dash.cmd("stop")})
    time.sleep(0.3)
    return rt.rows[i0:], pr.messages[m0:], actions, outcome


# ------------------------------------------------------------------------------------------------ comparison
def compare(ev, rows, cfg):
    Q = np.array([r["actual_q"] for r in rows])
    TQ = np.array([r["target_q"] for r in rows])
    P = np.array([r["actual_TCP_pose"] for r in rows])
    TP = np.array([r["target_TCP_pose"] for r in rows])
    t = np.array([r["timestamp"] for r in rows])
    n = len(P)
    # per sample: tracking error (URSim's target - actual) and the step from the previous sample, for joints, TCP
    # position and TCP orientation. A tolerance at sample i uses them locally: tracking at i and i + 1 (not the run
    # maximum) and half the larger of the steps into i and out of i (the robot passes the target between samples).
    qtr = np.max(np.abs(TQ - Q), axis=1) if n else np.zeros(0)
    ptr = np.linalg.norm(TP[:, :3] - P[:, :3], axis=1) if n else np.zeros(0)
    Rs = np.array([rotvec_to_R(p[3:6]) for p in P]) if n else np.zeros((0, 3, 3))
    rtr = np.array([rot_angle(rotvec_to_R(TP[i, 3:6]), Rs[i]) for i in range(n)])
    dq_step = np.r_[0.0, np.max(np.abs(np.diff(Q, axis=0)), axis=1)] if n > 1 else np.zeros(n)
    dp_step = np.r_[0.0, np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1)] if n > 1 else np.zeros(n)
    # movel stops are judged by the TCP pose (orchestrator ruling on F2, 2026-12-06: movel is a Cartesian move, its
    # target is the pose; Script Manual 13.1.23: joint positions given to movel are turned into the pose by forward
    # kinematics); the orientation terms mirror the position ones.
    dr_step = np.r_[0.0, [rot_angle(Rs[i], Rs[i - 1]) for i in range(1, n)]] if n > 1 else np.zeros(n)
    q_track = float(np.max(qtr)) if n else float("nan")          # run maxima: reported, not used in tolerances
    pos_track = float(np.max(ptr)) if n else float("nan")
    rot_track = float(np.max(rtr)) if n else float("nan")

    def local(track, step, i):
        i1 = min(i + 1, n - 1)
        return max(track[i], track[i1]) + 0.5 * max(step[i], step[i1])
    dh = cfg
    # my FK against URSim's own TCP pose: the frame check of this comparison
    tcps = [e["tcp"] for e in ev if e["ev"] == "wp"]
    fk_res = None
    wps = [e for e in ev if e["ev"] == "wp"]
    out_wp = []
    j = 0
    for k, w in enumerate(wps):
        qp = np.array(w["q"])
        target = fk(qp, dh, w["tcp"])[:3, 3] if w["pose"] is None else np.array(w["pose"][:3])
        dpos = np.linalg.norm(P[:, :3] - target, axis=1)
        dqv = np.max(np.abs(Q - qp), axis=1)
        Jq = jac(qp, dh, w["tcp"])
        joint_box_p, joint_box_r = box_bound(Jq[:3]), box_bound(Jq[3:])    # 6-decimal joints at the TCP
        note_ok = None
        if w["pose"] is not None:
            # the posted pose: 6 decimals in x, y, z (box corner sqrt(3) x ROUND) and in the rotation vector (the
            # largest rotation over the 8 corners of its rounding box); the joints by the pseudo-inverse over the 64
            # corners of the pose box (infinity norm)
            p_round = ROUND * math.sqrt(3)
            r_round, corners = pose_box(w["pose"][3:6])
            Ji = np.linalg.pinv(Jq)
            q_round = max(float(np.max(np.abs(Ji @ np.r_[np.array(s[:3]) * ROUND, c]))) for s, c in corners)
            R_target = rotvec_to_R(w["pose"][3:6])
            # the `# q` note must be the joints of that pose: FK within both roundings (pose and joints)
            Tq = fk(qp, dh, w["tcp"])
            note_ok = bool(np.linalg.norm(Tq[:3, 3] - np.array(w["pose"][:3])) <= p_round + joint_box_p and
                           rot_angle(Tq[:3, :3], R_target) <= r_round + joint_box_r)
        else:   # a joint target: the posted 6 decimals (ROUND); at the TCP the box bound through J
            q_round = ROUND
            p_round, r_round = joint_box_p, joint_box_r
            R_target = fk(qp, dh, w["tcp"])[:3, :3]
        by_pose = w["kind"] == "movel" and w["r"] == 0      # a movel stop: judged by the TCP pose

        def tol_p(i):
            return w["r"] + p_round + local(ptr, dp_step, i)
        idx = None
        jj = j
        while jj < len(P):
            if dpos[jj] <= tol_p(jj):
                idx = jj
                break
            jj += 1
        if idx is not None:                                  # the closest sample of this pass
            e = idx
            while e + 1 < len(P) and dpos[e + 1] <= tol_p(e + 1):
                e += 1
            seg = np.arange(idx, e + 1)
            if by_pose:
                # the sample of the window nearest the target orientation (every sample of the window is within the
                # position tolerance). Nearest in position alone picked a sample of the next move when that move
                # turns only axis 6 about a TCP on the flange axis (position constant): URSim UR20 run 2026-12-07,
                # joints program, the movel before the unwind spin, 0.9 rad off.
                m = seg[np.argmin([rot_angle(R_target, Rs[i]) for i in seg])]
            elif w["r"] == 0:
                m = seg[np.argmin(dqv[seg])]
            else:
                m = seg[np.argmin(dpos[seg])]
            j = int(m)
        else:
            rest = np.arange(j, len(P))
            m = int(rest[np.argmin(dpos[rest])]) if len(rest) else None
        rec = {"n": k + 1, "line": w["line"], "kind": w["kind"], "r": w["r"], "reached": idx is not None,
               "sample": None if m is None else int(m), "t": None if m is None else float(t[m] - t[0]),
               "pos_dev_m": None if m is None else float(dpos[m]), "q_dev_rad": None if m is None else float(dqv[m]),
               "tol_pos_m": None if m is None else float(tol_p(m))}
        if note_ok is not None:
            rec["q_note_ok"] = note_ok
            rec["reached"] = rec["reached"] and note_ok
        if w["r"] == 0 and m is not None:
            rec["tol_q_rad"] = float(q_round + local(qtr, dq_step, m))
            rec["q_ok"] = rec["q_dev_rad"] <= rec["tol_q_rad"]
            if by_pose:   # position and orientation, each within its derived tolerance; the joints: information
                rec["rot_dev_rad"] = rot_angle(R_target, Rs[m])
                rec["tol_rot_rad"] = float(r_round + local(rtr, dr_step, m))
                # holds by construction (m is in the window built with the same tolerance); kept as the stated rule
                rec["pos_ok"] = rec["pos_dev_m"] <= rec["tol_pos_m"]
                rec["rot_ok"] = rec["rot_dev_rad"] <= rec["tol_rot_rad"]
                rec["judged_by"] = "pose"
                rec["reached"] = rec["reached"] and rec["pos_ok"] and rec["rot_ok"]
            else:
                rec["reached"] = rec["reached"] and rec["q_ok"]
        out_wp.append(rec)
    # information: how straight the TCP ran on a movel / movep between two stop points (r = 0 at both ends)
    for k in range(1, len(wps)):
        a_, b_ = out_wp[k - 1], out_wp[k]
        if wps[k]["kind"] in ("movel", "movep") and a_["r"] == 0 and b_["r"] == 0 and a_["sample"] is not None \
                and b_["sample"] is not None and b_["sample"] > a_["sample"]:
            A, B = P[a_["sample"], :3], P[b_["sample"], :3]
            L = np.linalg.norm(B - A)
            if L > 1e-9:
                u = (B - A) / L
                S = P[a_["sample"]:b_["sample"] + 1, :3] - A
                b_["line_dev_m"] = float(np.max(np.linalg.norm(S - np.outer(S @ u, u), axis=1)))
    if len(P) and tcps and out_wp[0]["sample"] is not None:
        # from the first waypoint on: before it the program may still run with the controller's own TCP
        sub = rows[out_wp[0]["sample"]:]
        res = [np.linalg.norm(fk(np.array(r["actual_q"]), dh, tcps[0])[:3, 3] - np.array(r["actual_TCP_pose"][:3]))
               for r in sub[::max(1, len(sub) // 50)]]
        fk_res = float(max(res))
    lo = np.array([a for a, b in cfg["joint_min_max_rad"]])
    hi = np.array([b for a, b in cfg["joint_min_max_rad"]])
    lim_bad = int(np.sum(np.any((Q < lo) | (Q > hi), axis=1))) if len(Q) else 0
    margin = float(np.min(np.minimum(Q - lo, hi - Q))) if len(Q) else None
    final = None
    if wps and len(Q):
        final = {"q_final": Q[-1].tolist(), "q_planned_last": wps[-1]["q"],
                 "q_dev_rad": float(np.max(np.abs(Q[-1] - np.array(wps[-1]["q"]))))}
    return {"waypoints": out_wp, "q_track_rad": q_track, "pos_track_m": pos_track, "rot_track_rad": rot_track,
            "fk_check_m": fk_res,
            "joint_limit_violations": lim_bad, "min_limit_margin_rad": margin, "final": final}


def io_check(ev, rows, wp_res):
    """Digital output transitions (RTDE bits) against the posted set_standard_digital_out and sleep statements."""
    bits = np.array([r["actual_digital_output_bits"] for r in rows], dtype=np.int64)
    t = np.array([r["timestamp"] for r in rows])
    qd = np.array([np.max(np.abs(r["actual_qd"])) for r in rows])
    trans = []
    for i in range(1, len(bits)):
        ch = bits[i] ^ bits[i - 1]
        for p in range(8):
            if ch >> p & 1:
                trans.append({"sample": i, "t": float(t[i] - t[0]), "port": p, "value": bool(bits[i] >> p & 1),
                              "max_abs_qd": float(qd[i])})
    planned = [e for e in ev if e["ev"] == "do"]
    res = {"transitions": trans, "planned": [(e["port"], e["value"]) for e in planned], "sleeps": []}
    # a set to the value the output already has makes no transition; the posted programs here always toggle
    res["order_ok"] = [(x["port"], x["value"]) for x in trans] == res["planned"]
    # the waypoint before each set: the output changes after the robot reached it and while it stands
    wps = [e for e in ev if e["ev"] == "wp"]
    after, standing = [], []
    Q = np.array([r["actual_q"] for r in rows])
    for e, x in zip(planned, trans):
        prev = [k for k, w in enumerate(wps) if w["line"] < e["line"]]
        if prev:
            r = wp_res[prev[-1]]
            after.append(r["sample"] is not None and x["sample"] >= r["sample"])
            # still at that waypoint when the output changes (within the waypoint's own stop tolerance); the next
            # move may start in the same controller cycle, the output is not a blocking statement
            dev = float(np.max(np.abs(Q[x["sample"]] - np.array(wps[prev[-1]]["q"]))))
            x["q_dev_from_waypoint_rad"] = dev
            standing.append(r.get("tol_q_rad") is not None and dev <= r["tol_q_rad"])
    res["after_waypoint_ok"] = all(after) if after else None
    res["standing_ok"] = all(standing) if standing else None
    # sleep between two output changes: measured as the time between the transitions around it
    period = 1.0 / FREQ
    for k, e in enumerate(ev):
        if e["ev"] != "sleep":
            continue
        before = [i for i, p in enumerate(planned) if p["line"] < e["line"]]
        aft = [i for i, p in enumerate(planned) if p["line"] > e["line"]]
        if before and aft and before[-1] < len(trans) and aft[0] < len(trans):
            dt = trans[aft[0]]["t"] - trans[before[-1]]["t"]
            res["sleeps"].append({"line": e["line"], "seconds": e["seconds"], "measured_s": dt,
                                  "ok": abs(dt - e["seconds"]) <= 2 * period})
    return res


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        head = ["t", "runtime_state", "robot_mode", "safety_status", "do_bits", "speed_scaling"]
        head += ["q%d" % i for i in range(6)] + ["tq%d" % i for i in range(6)] + ["qd%d" % i for i in range(6)]
        head += ["tcp_" + c for c in ("x", "y", "z", "rx", "ry", "rz")]
        head += ["ttcp_" + c for c in ("x", "y", "z", "rx", "ry", "rz")]
        w.writerow(head)
        for r in rows:
            w.writerow([r["timestamp"], r["runtime_state"], r["robot_mode"], r["safety_status"],
                        r["actual_digital_output_bits"], r["speed_scaling"]] + list(r["actual_q"]) +
                       list(r["target_q"]) + list(r["actual_qd"]) + list(r["actual_TCP_pose"]) +
                       list(r["target_TCP_pose"]))


def main(argv=None):
    import programs
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--robot", default="ur10e", choices=["ur10e", "ur20", "ur30"])
    ap.add_argument("names", nargs="*", default=list(programs.PROGRAMS))
    a = ap.parse_args(argv)
    programs.ROBOT = a.robot
    os.makedirs(a.out, exist_ok=True)
    dash = Dashboard()
    pr = Primary()
    rt = RTDE(FIELDS, FREQ)
    rt.start()
    _wait(lambda: pr.config is not None and rt.latest() is not None, 10)
    from lithocam import urcal
    want = urcal.UR_DH[a.robot]
    for k in ("a", "d"):            # configuration data dh_a / dh_d (ur_links._config_data)
        got = np.asarray(pr.config["dh_" + k], float)
        if not np.allclose(got, np.asarray(want[k], float), atol=1e-9, rtol=0):
            raise RuntimeError("controller DH {} {} is not lithocam's {} ({}): wrong ROBOT_MODEL?".format(
                k, got.tolist(), a.robot, want[k]))
    log = []
    bring_up(dash, rt, log)
    summary = {}
    for name in a.names:
        text, _ = programs.post(name)
        with open(os.path.join(a.out, name + ".script"), "w") as f:
            f.write(text)
        ev = parse_program(text)
        rows, msgs, actions, outcome = run_program(text, dash, pr, rt, a.timeout)
        write_csv(os.path.join(a.out, name + ".csv"), rows)
        after = dash.state()
        cmp_ = compare(ev, rows, pr.config) if rows else {}
        io_ = io_check(ev, rows, cmp_.get("waypoints", [])) if rows and any(e["ev"] == "do" for e in ev) else None
        bad_msgs = [m for m in msgs if m["type"] in ("runtime_exception", "error_code", "safety_mode")]
        ss = sorted({r["safety_status"] for r in rows})
        rm = sorted({r["robot_mode"] for r in rows})
        wp = cmp_.get("waypoints", [])
        checks = {
            "ran_to_end": outcome == "ran to its end",
            "no_controller_error": not bad_msgs,
            "safety_normal_all_samples": ss == [1],
            "robot_running_all_samples": rm == [7],
            "dashboard_safety_after": after["safetystatus"] == "Safetystatus: NORMAL",
            "all_waypoints_in_order": bool(wp) and all(w["reached"] for w in wp),
            "no_unparsed_motion": not any(e["ev"] == "unparsed_motion" for e in ev),
            "joint_limits": cmp_.get("joint_limit_violations", 1) == 0,
        }
        if io_ is not None:
            checks["io_order"] = io_["order_ok"]
            checks["io_after_waypoint"] = bool(io_["after_waypoint_ok"])
            checks["io_while_standing"] = bool(io_["standing_ok"])
            checks["sleeps"] = all(s["ok"] for s in io_["sleeps"])
        res = {"program": name, "outcome": outcome, "pass": all(checks.values()), "checks": checks,
               "samples": len(rows), "duration_s": rows[-1]["timestamp"] - rows[0]["timestamp"] if rows else 0,
               "safety_status_seen": ss, "robot_mode_seen": rm, "speed_fraction_seen":
                   sorted({r["target_speed_fraction"] for r in rows}),
               "dashboard_after": after, "messages": [{k: v for k, v in m.items() if k != "t_host"} for m in msgs],
               "operator_actions": actions, "io": io_,
               "n_waypoints": len(wp), "n_reached": sum(1 for w in wp if w["reached"]),
               "max_q_dev_stop_points_rad": max([w["q_dev_rad"] for w in wp if w["r"] == 0 and w["q_dev_rad"]
                                                  is not None] or [None], key=lambda x: -1 if x is None else x),
               "max_pos_dev_m": max([w["pos_dev_m"] for w in wp if w["pos_dev_m"] is not None] or [0.0]),
               "max_q_dev_all_rad": max([w["q_dev_rad"] for w in wp if w["q_dev_rad"] is not None] or [0.0]),
               **{k: v for k, v in cmp_.items() if k != "waypoints"}, "waypoints": wp}
        with open(os.path.join(a.out, name + ".json"), "w") as f:
            json.dump(res, f, indent=1, default=float)
        summary[name] = {k: res[k] for k in ("outcome", "pass", "checks", "n_waypoints", "n_reached",
                                             "max_q_dev_stop_points_rad", "max_q_dev_all_rad", "max_pos_dev_m",
                                             "q_track_rad", "pos_track_m", "fk_check_m", "min_limit_margin_rad",
                                             "final", "duration_s", "operator_actions")}
        print(name, res["outcome"], "PASS" if res["pass"] else "FAIL", json.dumps(checks))
        if not checks["safety_normal_all_samples"] or not checks["robot_running_all_samples"]:
            log.append(("dashboard", "after fault", after))
            break
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump({"controller": {"version": pr.version, "config": pr.config, "kinematics": pr.kinematics,
                                  "rtde_version": rt.controller_version, "banner": dash.banner},
                   "bring_up": log, "programs": summary}, f, indent=1, default=float)
    rt.close()
    pr.close()
    dash.close()


if __name__ == "__main__":
    main()
