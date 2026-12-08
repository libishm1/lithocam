# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""tools/abb_vc_check/compare.py offline, on synthetic traces (no controller): the RAPID parse, waypoint order, the
stop-point rules (joints for MoveAbsJ, TCP pose for MoveL), the zone rule, the timing of a MoveAbsJ \\T and of a
pure WaitTime, and planted faults that must fail."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "abb_vc_check"))
import compare  # noqa: E402

MOD = """MODULE lc_vccheck
  PERS tooldata t_W7 := [TRUE, [[0.000, 0.000, 440.000], [1.000000, 0.000000, 0.000000, 0.000000]], [0.001, [0.000, 0.000, 1.000], [1, 0, 0, 0], 0.0000, 0.0000, 0.0000]];
  VAR speeddata v_lcf1 := [100.000, 500, 5000, 1000];
  PROC main()
    TPWrite "Put tool W7 in the spindle, then continue";
    Stop;
    MoveAbsJ [[0.0000, 0.0000, 0.0000, 0.0000, 30.0000, 0.0000], [9E9, 9E9, 9E9, 9E9, 9E9, 9E9]], v100 \\T:=2.000, fine, t_W7;
    MoveAbsJ [[10.0000, 0.0000, 0.0000, 0.0000, 30.0000, 0.0000], [9E9, 9E9, 9E9, 9E9, 9E9, 9E9]], v100 \\T:=1.000, fine, t_W7;
    WaitTime 0.500;
    MoveL [[1000.000, 0.000, 1000.000], [0.000000, 0.000000, 1.000000, 0.000000], [0, 0, 0, 0], [9E9, 9E9, 9E9, 9E9, 9E9, 9E9]], v_lcf1, z20, t_W7;  ! q [0.200000, 0.0, 0.0, 0.0, 0.5, 0.0]
    MoveL [[1100.000, 0.000, 1000.000], [0.000000, 0.000000, 1.000000, 0.000000], [0, 0, 0, 0], [9E9, 9E9, 9E9, 9E9, 9E9, 9E9]], v_lcf1, fine, t_W7;  ! q [0.250000, 0.0, 0.0, 0.0, 0.5, 0.0]
    SetDO DO_0, 1;
  ENDPROC
ENDMODULE
"""
DT = 0.004          # the controller's update interval measured on the VC (about 4.5 ms)
QL1 = list(np.degrees([0.2, 0.0, 0.0, 0.0, 0.5, 0.0]))
QL2 = list(np.degrees([0.25, 0.0, 0.0, 0.0, 0.5, 0.0]))


def _trace(corner_off_mm=5.0, end_shift_mm=0.0, j2_shift_deg=0.0, rot_off=0.0):
    """Joint and TCP traces of MOD: each move a straight interpolation sampled every DT, a dwell at each stop. The
    blended MoveL corner turns `corner_off_mm` beside its target (inside the 20 mm zone when below 20)."""
    joints, tcp, t = [], [], 0.0
    q = np.array([0, 0, 0, 0, 30.0, 0])
    p = np.array([900.0, 0, 1000, 0, 0, 1, 0])

    def seg(q1, p1, dur, n_dwell=5):
        nonlocal q, p, t
        n = max(2, int(round(dur / DT)))
        for k in range(1, n + 1):
            s = (1.0 - np.cos(np.pi * k / n)) / 2.0 if n_dwell else k / n     # stops decelerate; a blend does not
            t += DT
            joints.append((t, list(q + (q1 - q) * s)))
            tcp.append((t, list(p + (p1 - p) * s)))
        q, p = np.array(q1, float), np.array(p1, float)
        for _ in range(n_dwell):
            t += DT
            joints.append((t, list(q)))
            tcp.append((t, list(p)))

    seg(np.array([0, 0, 0, 0, 30.0, 0]), p, 2.0)
    seg(np.array([10.0 + j2_shift_deg, 0, 0, 0, 30.0, 0]), p, 1.0, n_dwell=int(0.5 / DT))
    seg(np.array(QL1), np.array([1000.0, corner_off_mm, 1000, 0, 0, 1, 0]), 1.0, n_dwell=0)
    c, s = np.cos(rot_off / 2), np.sin(rot_off / 2)
    seg(np.array(QL2), np.array([1100.0 + end_shift_mm, 0, 1000, 0, s, c, 0]), 1.0)
    return joints, tcp


def test_parse_reads_the_statements_speed_and_zone():
    st = compare.parse(MOD)
    kinds = [s["kind"] for s in st]
    assert kinds == ["tpwrite", "stop", "movej", "movej", "wait", "movel", "movel", "setdo"]
    mj, ml = st[2], st[5]
    assert mj["T"] == 2.0 and mj["zone"] == "fine" and mj["r_mm"] == 0.0 and mj["v_tcp"] == 100
    assert ml["v_tcp"] == 100.0 and ml["r_mm"] == 20 and ml["q"] == pytest.approx(QL1)


def test_an_exact_run_passes_with_its_timing():
    j, p = _trace()
    res, summ = compare.compare(MOD, j, p)
    assert summ["pass"] and summ["reached"] == 4
    assert summ["max_joint_dev_stop_deg"] < 1e-9 and summ["max_tcp_dev_stop_mm"] < 1e-9
    second = res[1]
    assert second["duration"] == pytest.approx(1.0, abs=2 * DT)
    assert summ["waits"][0]["posted_s"] == 0.5 and summ["waits"][0]["measured_s"] == pytest.approx(0.5, abs=2 * DT)
    assert res[2]["judged"] == "TCP within zone" and res[2]["closest"] == pytest.approx(5.0, abs=0.01)


def test_planted_joint_fault_fails_the_movej():
    j, p = _trace(j2_shift_deg=-0.05)         # the robot stops 0.05 deg short of the posted joint target
    res, summ = compare.compare(MOD, j, p)
    assert not res[1]["reached"] and not summ["pass"]


def test_planted_pose_faults_fail_the_movel_stop():
    for kw in ({"end_shift_mm": -0.05}, {"rot_off": 1e-3}):     # stops 0.05 mm short; or turned 1 mrad
        res, summ = compare.compare(MOD, *_trace(**kw))
        assert not res[3]["reached"] and not summ["pass"], kw


def test_a_corner_outside_its_zone_fails():
    res, summ = compare.compare(MOD, *_trace(corner_off_mm=25.0))    # the path keeps >= 24.2 mm from the target
    assert not res[2]["reached"] and not summ["pass"]


def test_repeated_polls_are_dropped_before_judging():
    j, p = _trace()
    jj = [x for s in j for x in (s, (s[0] + 0.001, s[1]))]       # every value polled twice
    pp = [x for s in p for x in (s, (s[0] + 0.001, s[1]))]
    assert len(compare.dedupe(jj)) == len(compare.dedupe(j))
    _, summ = compare.compare(MOD, jj, pp)
    assert summ["pass"]
