# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Offline comparison of a posted RAPID program with what the ABB virtual controller ran (recorded by run_check).

Inputs: the posted module text; the joint trace [(t s, [rax_1..rax_6] deg)] and the TCP trace [(t s, [x, y, z mm,
q1..q4])] polled over Robot Web Services (ROB_1 jointtarget, robtarget of the posted tool in wobj0); the event list.

Rules (no chosen physical value; every term is posted precision or measured on the trace):
- order: the waypoints are matched to their closest approaches in program order (align: one order-preserving
  assignment minimising the summed distance; a joint degree weighs as ALIGN_MM_PER_DEG mm for the ordering only).
- MoveAbsJ stop point (fine): joints within posted precision (4 decimals: 0.5e-4 deg) + the larger joint step between
  the matched sample and its neighbours (the polling interval at the local speed).
- MoveL stop point (fine): a Cartesian move, judged by the TCP pose (ruling of the URSim check, 2026-12-06):
  position within posted precision (3 decimals: sqrt(3) x 0.5e-3 mm) + the larger TCP step to a neighbour sample;
  orientation within the posted quaternion precision (6 decimals: 2 x sqrt(4) x 0.5e-6 rad) + the larger orientation
  step to a neighbour. The joint residual against the `! q [...]` note is recorded, not judged.
- blended waypoint (zone z<r>): the TCP passes within the zone's TCP radius r + the larger TCP step at the closest
  sample (the joints are recorded, not judged: a zone point is left by design).
- speed: a MoveAbsJ with \\T is timed from departure (the last sample still on the previous waypoint) to arrival; a MoveL
  reports the TCP speed over the middle half of its segment (path length / time) against the posted v_tcp.
"""
import math
import re

import numpy as np

# predefined zonedata TCP radii (RAPID reference, zonedata: pzone_tcp in mm) and speeddata v_tcp (mm/s)
ZONES = {"z0": 0.3, "z1": 1, "z5": 5, "z10": 10, "z15": 15, "z20": 20, "z30": 30, "z40": 40, "z50": 50, "z60": 60,
         "z80": 80, "z100": 100, "z150": 150, "z200": 200}
SPEEDS = {"v5": 5, "v10": 10, "v20": 20, "v30": 30, "v40": 40, "v50": 50, "v60": 60, "v80": 80, "v100": 100,
          "v150": 150, "v200": 200, "v300": 300, "v400": 400, "v500": 500, "v600": 600, "v800": 800, "v1000": 1000,
          "v1500": 1500, "v2000": 2000, "v2500": 2500, "v3000": 3000, "v4000": 4000, "v5000": 5000, "v6000": 6000,
          "v7000": 7000}
Q_PREC_DEG = 0.5e-4
POS_PREC_MM = math.sqrt(3) * 0.5e-3
ROT_PREC_RAD = 2 * math.sqrt(4) * 0.5e-6

_NUM = r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?"


def _nums(s):
    return [float(x) for x in re.findall(_NUM, s)]


def parse(text):
    """Statements of the posted module, in order: dicts with kind movej / movel / wait / setdo / waitdi / stop /
    tpwrite, line number, and the motion data; plus the declared speeddata and zonedata."""
    speeds, zones, out = dict(SPEEDS), dict(ZONES), []
    for i, raw in enumerate(text.splitlines(), 1):
        s = raw.split("!")[0].strip() if not raw.strip().startswith("TPWrite") else raw.strip()
        m = re.match(r"VAR speeddata (\w+) := \[(.*)\];", s)
        if m:
            speeds[m.group(1)] = _nums(m.group(2))[0]
            continue
        m = re.match(r"VAR zonedata (\w+) := \[\w+, (.*)\];", s)
        if m:
            zones[m.group(1)] = _nums(m.group(2))[0]
            continue
        if s.startswith("MoveAbsJ "):
            m = re.match(r"MoveAbsJ \[\[(.*?)\], \[.*?\]\], (\w+)(?: \\T:=(" + _NUM + r"))?, (\w+), (\w+);", s)
            out.append({"kind": "movej", "line": i, "q": _nums(m.group(1)), "speed": m.group(2),
                        "T": float(m.group(3)) if m.group(3) else None, "zone": m.group(4), "tool": m.group(5)})
        elif s.startswith("MoveL "):
            m = re.match(r"MoveL \[\[(.*?)\], \[(.*?)\], \[(.*?)\], \[.*?\]\], (\w+), (\w+), (\w+);", s)
            note = re.search(r"! q \[(.*?)\]", raw)
            out.append({"kind": "movel", "line": i, "pos": _nums(m.group(1)), "quat": _nums(m.group(2)),
                        "conf": [int(v) for v in _nums(m.group(3))], "speed": m.group(4), "zone": m.group(5),
                        "tool": m.group(6), "q": [math.degrees(v) for v in _nums(note.group(1))] if note else None})
        elif s.startswith("WaitTime "):
            out.append({"kind": "wait", "line": i, "s": _nums(s)[0]})
        elif s.startswith("SetDO "):
            m = re.match(r"SetDO (\w+), ([01]);", s)
            out.append({"kind": "setdo", "line": i, "signal": m.group(1), "value": int(m.group(2))})
        elif s.startswith("WaitDI "):
            m = re.match(r"WaitDI (\w+), ([01]);", s)
            out.append({"kind": "waitdi", "line": i, "signal": m.group(1), "value": int(m.group(2))})
        elif s == "Stop;":
            out.append({"kind": "stop", "line": i})
        elif s.startswith("TPWrite"):
            out.append({"kind": "tpwrite", "line": i, "text": s})
    for st in out:
        if st["kind"] in ("movej", "movel"):
            st["v_tcp"] = speeds.get(st["speed"])
            st["r_mm"] = 0.0 if st["zone"] == "fine" else zones.get(st["zone"])
    return out


def quat_angle(a, b):
    """Angle (rad) between the rotations of unit quaternions a and b (q and -q the same rotation)."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    d = min(1.0, abs(float(np.dot(a, b))))
    return 2.0 * math.acos(d)


def dedupe(trace):
    """The trace with repeated values dropped (RWS is polled faster than the controller updates the data): each
    sample is the first poll that saw a new value."""
    out = []
    for t, v in trace:
        if not out or list(v) != list(out[-1][1]):
            out.append((t, v))
    return out


def _from(trace, t_from):
    """The deduplicated samples from t_from on, with the last sample before t_from (the state at t_from) first."""
    before = [s for s in trace if s[0] < t_from]
    return before[-1:] + [s for s in trace if s[0] >= t_from]


def _speed_minima(t, X, dist):
    """Indices of the samples at a local minimum of the speed (forward difference; the last sample counts): where
    the robot stops (a fine point) rather than passes."""
    n = len(t)
    v = [dist(X[k], X[k + 1]) / max(t[k + 1] - t[k], 1e-9) for k in range(n - 1)] + [0.0]
    return {k for k in range(n) if (k == 0 or v[k] <= v[k - 1]) and (k == n - 1 or v[k] <= v[k + 1])}


def _steps(X, j, dist):
    n = len(X)
    return max([dist(X[j], X[k]) for k in (j - 1, j + 1) if 0 <= k < n] or [0.0])


ALIGN_MM_PER_DEG = 20.0   # alignment weight only (a joint degree counted as 20 mm when ordering the matches); it is
#                          never a tolerance: every verdict below uses the posted precision and the measured steps
ALIGN_MM_PER_RAD = 1000.0  # alignment weight only, for the TCP orientation of a MoveL target


def align(costs):
    """Order-preserving assignment of waypoints to samples: indices i_1 <= i_2 <= ... minimising the summed cost
    (costs: one array per waypoint over the common sample timeline). Dynamic programming, O(n m)."""
    n = len(costs)
    m = len(costs[0])
    back = np.zeros((n, m), dtype=np.int64)
    best = np.asarray(costs[0], float).copy()
    arg = np.arange(m)
    for k in range(1, n):
        # prefix minimum of the previous row: the best earlier (or same) sample for waypoint k-1
        pm = np.minimum.accumulate(best)
        back[k] = np.maximum.accumulate(np.where(best <= pm, arg, 0))   # the latest index holding the prefix min
        best = pm + np.asarray(costs[k], float)
    idx = [int(np.argmin(best))]
    for k in range(n - 1, 0, -1):
        idx.append(int(back[k][idx[-1]]))
    return idx[::-1]


def compare(text, joints, tcp, t_from=0.0):
    """Per-waypoint result dicts and a summary dict. `t_from`: the program start (the state at t_from included).

    Every waypoint is matched to its closest approach in program order (align). Verdicts per waypoint:
    - MoveAbsJ fine: `stop_ok` when the joints at the match are within posted precision + the larger joint step to
      a neighbour sample (the URSim rule); the closest approach `dev` (deg) is always reported.
    - MoveL fine: `stop_ok` by the TCP pose (position and orientation, same rule); `dev_pos` (mm), `dev_rot` (rad).
    - zone point: `zone_ok` when the TCP passes within the zone radius + the larger TCP step at the match.
    `stopped` (information only: RWS poll times jitter): the match is a local minimum of the polled speed."""
    prog = parse(text)
    rt = np.array([t for t, _ in joints], float)
    RQ = np.array([q for _, q in joints], float)
    joints = _from(dedupe(joints), t_from)
    tcp = _from(dedupe(tcp), t_from) if tcp else []
    tq = np.array([t for t, _ in joints], float)
    Q = np.array([q for _, q in joints], float)
    tp = np.array([t for t, _ in tcp], float) if tcp else np.zeros(0)
    P = np.array([p for _, p in tcp], float) if tcp else np.zeros((0, 7))
    jdist = lambda a, b: float(np.max(np.abs(a - b)))                       # noqa: E731
    pdist = lambda a, b: float(np.linalg.norm(a[:3] - b[:3]))              # noqa: E731
    rdist = lambda a, b: quat_angle(a[3:], b[3:])                          # noqa: E731
    moves = [s for s in prog if s["kind"] in ("movej", "movel")]
    # the common timeline: the joint samples; the TCP sample nearest in time to each
    kp = np.clip(np.searchsorted(tp, tq), 0, max(len(tp) - 1, 0)) if len(tp) else np.zeros(len(tq), int)
    if len(tp):
        prev = np.clip(kp - 1, 0, len(tp) - 1)
        kp = np.where(np.abs(tp[prev] - tq) < np.abs(tp[kp] - tq), prev, kp)
    costs = []
    for st in moves:
        if st["kind"] == "movel" and len(P):
            qs = np.array(st["quat"], float) / np.linalg.norm(st["quat"])
            qa = P[kp, 3:] / np.linalg.norm(P[kp, 3:], axis=1)[:, None]
            ang = 2.0 * np.arccos(np.clip(np.abs(qa @ qs), 0.0, 1.0))
            costs.append(np.linalg.norm(P[kp, :3] - np.array(st["pos"]), axis=1) + ALIGN_MM_PER_RAD * ang)
        else:
            costs.append(ALIGN_MM_PER_DEG * np.max(np.abs(Q - np.array(st["q"])), axis=1))
    idx = align(costs) if moves and len(tq) else []
    vq = _speed_minima(tq, Q, jdist)
    vp = _speed_minima(tp, P, pdist) if len(P) else set()
    res, t_prev, prev_q = [], None, None
    for st, i in zip(moves, idx):
        r = {"line": st["line"], "kind": st["kind"], "zone": st["zone"], "speed": st["speed"], "T": st.get("T"),
             "v_tcp": st.get("v_tcp"), "t": float(tq[i])}
        if st["kind"] == "movej":
            target = np.array(st["q"], float)
            r["dev"] = float(np.max(np.abs(Q[i] - target)))
            r["tol"] = Q_PREC_DEG + _steps(Q, i, jdist)
            r["stopped"] = i in vq
            if st["r_mm"] == 0:
                r["judged"] = "joints"
                r["stop_ok"] = r["dev"] <= r["tol"]
                r["reached"] = r["stop_ok"]
            else:
                r["judged"] = "info (zone)"
                r["reached"] = True
        else:
            j = int(kp[i])
            pos, quat = np.array(st["pos"], float), np.array(st["quat"], float)
            r["dev_pos"] = float(np.linalg.norm(P[j, :3] - pos))
            r["dev_rot"] = quat_angle(P[j, 3:], quat)
            r["stopped"] = j in vp
            if st.get("q") is not None:
                r["q_residual"] = float(np.max(np.abs(Q[i] - np.array(st["q"]))))
            if st["r_mm"] == 0:
                r["judged"] = "TCP pose"
                r["tol_pos"] = POS_PREC_MM + _steps(P, j, pdist)
                r["tol_rot"] = ROT_PREC_RAD + _steps(P, j, rdist)
                r["stop_ok"] = r["dev_pos"] <= r["tol_pos"] and r["dev_rot"] <= r["tol_rot"]
                r["reached"] = r["stop_ok"]
            else:
                r["judged"] = "TCP within zone"
                r["tol_pos"] = st["r_mm"] + _steps(P, j, pdist)
                r["closest"] = r["dev_pos"]
                r["zone_ok"] = r["dev_pos"] <= r["tol_pos"]
                r["reached"] = r["zone_ok"]
        iq = i        # timing of a joint move, on the raw polls: departure = the last poll that still read the joints of the
        # previous waypoint, arrival = the first poll that read the arrival value (uncertainty: the two poll gaps)
        if prev_q is not None and t_prev is not None:
            k0 = int(np.searchsorted(rt, t_prev))
            k1 = int(np.searchsorted(rt, r["t"]))
            moved = [x for x in range(k0, min(k1 + 1, len(rt))) if np.max(np.abs(RQ[x] - prev_q)) > Q_PREC_DEG]
            if moved and moved[0] > 0:
                r["departure"] = float(rt[moved[0] - 1])
        if st["kind"] == "movej" and r.get("departure") is not None:
            if True:
                dep = r["departure"]
                moved = [int(np.searchsorted(rt, dep)) + 1]
                r["duration"] = float(r["t"] - dep)
                r["duration_unc"] = float((rt[moved[0]] - dep) + (r["t"] - rt[max(k1 - 1, 0)]))
                seg = (tq >= dep) & (tq <= r["t"])
                if seg.sum() > 1:
                    r["max_joint_speed_deg_s"] = float(np.max(np.abs(np.diff(Q[seg], axis=0))
                                                              / np.diff(tq[seg])[:, None]))
                    r["joint_travel_deg"] = float(np.max(np.abs(Q[seg][-1] - Q[seg][0])))
        if st["kind"] == "movel" and t_prev is not None and len(P):
            seg = np.nonzero((tp >= t_prev) & (tp <= r["t"]))[0]
            if len(seg) > 4:
                a, b = seg[len(seg) // 4], seg[3 * len(seg) // 4]
                # path length over time across the middle half of the segment (robust to poll-time jitter)
                L = float(np.sum(np.linalg.norm(np.diff(P[a:b + 1, :3], axis=0), axis=1)))
                r["tcp_speed_mm_s"] = L / float(tp[b] - tp[a]) if tp[b] > tp[a] else None
        t_prev = r["t"]
        prev_q = Q[min(iq, len(Q) - 1)] if len(Q) else None
        res.append(r)
    # waits: a WaitTime between two moves, measured as the standstill from the arrival before to the departure after
    waits, last_move, pend = [], None, []
    by_line = {r["line"]: r for r in res}
    for st in prog:
        if st["kind"] in ("movej", "movel"):
            r = by_line.get(st["line"], {})
            if last_move is not None and pend and r.get("departure") is not None and last_move.get("t") is not None:
                waits.append({"lines": [p["line"] for p in pend], "posted_s": sum(p["s"] for p in pend),
                              "measured_s": r["departure"] - last_move["t"]})
            last_move, pend = r, []
        elif st["kind"] == "wait":
            pend.append(st)
        elif st["kind"] in ("stop", "waitdi", "setdo", "tpwrite"):
            pend, last_move = [], None      # only a pure wait between two moves is measured by the standstill
    sj = [r for r in res if r["judged"] == "joints"]
    sl = [r for r in res if r["judged"] == "TCP pose"]
    zl = [r for r in res if r["judged"] == "TCP within zone"]
    summary = {
        "waypoints": len(res), "reached": sum(1 for r in res if r.get("reached")),
        "movej_stops": len(sj), "movej_stops_ok": sum(r["stop_ok"] for r in sj),
        "max_joint_dev_stop_deg": max([r["dev"] for r in sj] or [0.0]),
        "movel_stops": len(sl), "movel_stops_ok": sum(r["stop_ok"] for r in sl),
        "max_tcp_dev_stop_mm": max([r["dev_pos"] for r in sl] or [0.0]),
        "max_rot_dev_stop_rad": max([r["dev_rot"] for r in sl] or [0.0]),
        "zone_points": len(zl), "zone_ok": sum(r["zone_ok"] for r in zl),
        "max_zone_closest_mm": max([r["closest"] for r in zl] or [0.0]),
        "stops_not_at_rest": sum(1 for r in sj + sl if not r["stopped"]),
        "pass": all(r.get("reached") for r in res) and len(res) == len(moves), "waits": waits}
    return res, summary