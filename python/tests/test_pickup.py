# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Freed-piece removal with the RG6 (lithocam.pickup): grasp width and payload checks against the datasheet limits,
the finger-path clearance, the pick and place poses with the UR10e's IK, the URScript with placeholder gripper
commands and the MoveIt 2 YAML export. Simulation text only; nothing is sent."""
from types import SimpleNamespace

import numpy as np
import pytest

from lithocam import pickup as PU
from lithocam import post


def box_piece(lx, ly, lz, cell=2.0, density=2700.0, at=(0, 0, 0), pid=1):
    xs = np.arange(cell / 2, lx, cell)
    ys = np.arange(cell / 2, ly, cell)
    zs = np.arange(cell / 2, lz, cell)
    P = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3) + np.asarray(at, float)
    vol = lx * ly * lz
    return SimpleNamespace(id=pid, points=P, cell=cell, com=P.mean(0), mass_kg=density * vol * 1e-9,
                           gravity=np.array([0.0, 0, -1]))


def test_rg6_limits_are_the_datasheet_values():
    assert (PU.RG6.stroke_mm, PU.RG6.force_min_n, PU.RG6.force_max_n) == (150.0, 25.0, 120.0)
    assert (PU.RG6.payload_force_fit_kg, PU.RG6.payload_form_fit_kg) == (6.0, 10.0)
    assert PU.UR10E_PAYLOAD_KG == 12.5


def test_grasp_width_follows_the_closing_direction():
    p = box_piece(60, 40, 30)
    gs = PU.grasp_candidates(p, yaw_step_deg=90.0)
    w = {round(g.yaw_deg): g.width_mm for g in gs}
    assert w[0] == pytest.approx(60.0) and w[90] == pytest.approx(40.0)
    assert gs[0].ok and gs[0].checks["payload_ok"]
    assert "not checked" in gs[0].checks["friction"]


def test_too_wide_and_too_heavy_are_refused():
    wide = PU.grasp_candidates(box_piece(160, 160, 30), yaw_step_deg=45.0)
    assert all(not g.checks["width_ok"] for g in wide)             # 160 mm > 150 mm stroke
    heavy = box_piece(140, 100, 200)                                # 7.6 kg of granite
    g = PU.grasp_candidates(heavy, yaw_step_deg=90.0)
    assert heavy.mass_kg > 6.0 and not any(x.checks["payload_ok"] for x in g)
    g2 = PU.grasp_candidates(heavy, yaw_step_deg=90.0, form_fit=True)
    assert any(x.checks["payload_ok"] for x in g2)                  # form fit allows 10 kg
    g3 = PU.grasp_candidates(box_piece(60, 40, 30), force_n=150.0, yaw_step_deg=90.0)
    assert not g3[0].checks["force_ok"]
    g4 = PU.grasp_candidates(box_piece(60, 40, 30), friction=0.01, force_n=25.0, yaw_step_deg=90.0)
    assert g4[0].checks["friction_ok"] is False


def test_fingers_must_fit_beside_the_piece():
    p = box_piece(60, 40, 30)
    wall = box_piece(10, 40, 30, at=(63, 0, 0)).points               # 3 mm kerf on the +x side
    gs = PU.grasp_candidates(p, obstacles=wall, yaw_step_deg=90.0)
    by = {round(g.yaw_deg): g for g in gs}
    assert not by[0].checks["clear_ok"]                               # closing along x: a finger in the kerf
    assert by[90].checks["clear_ok"] and gs[0].yaw_deg == 90.0         # closing along y is free and ranks first


def test_on_an_offcut_piece():
    from lithocam import offcut
    from lithocam.sdfstock import SdfStock
    st = SdfStock.from_box([0, 0, 0], [200, 120, 60], 4.0)
    st.cut_wire([120, -20, -20], [120, -20, 90], [120, 140, -20], [120, 140, 90], 2.5)
    pieces = offcut.analyse(st, support=0.0, density=2700.0, gap_mm=12.0)
    free = [p for p in pieces]
    assert free, "the cut frees the x > 120 part"
    gs = PU.grasp_candidates(free[0], yaw_step_deg=45.0)
    best = gs[0]
    assert best.checks["width_ok"] and best.width_mm < 125.0


def test_removal_program_and_moveit_export():
    from lithocam.studio import program
    robot = program.load_robot("ur10e")
    tcp = PU.tcp_transform(241.0)
    robot.tcp_offset = tcp
    work = np.eye(4)
    work[:3, 3] = [0.6, 0.0, 0.0]
    p = box_piece(60, 40, 30, at=(0, 0, 0))
    g = PU.grasp_candidates(p, yaw_step_deg=90.0)[0]
    plan = PU.plan_removal(g, [0.0, -300.0, 0.0], work, robot, q0=program.HOME["ur10e"])
    assert not plan.messages, plan.messages
    for w in plan.waypoints:                                           # FK of the solved joints is the pose
        assert np.allclose(robot.tcp(w.q), w.T, atol=1e-5)
    assert plan.waypoints[1].T[2, 3] == pytest.approx(0.018)           # band centre: 30 mm top - 24 / 2
    z = plan.waypoints[1].T[:3, 2]
    assert np.allclose(z, [0, 0, -1], atol=1e-9)                      # tool down
    recs = PU.records([plan], tcp, gripper_mass_kg=None)
    text = PU.urscript(recs, program.CONTROLLER_BASE["ur10e"])
    assert "rg_grip(" in text and "PLACEHOLDER" in text and "SIMULATION ONLY" in text
    assert all(line.strip().startswith("#") for line in text.splitlines() if "rg_grip" in line)
    back = post.joint_targets(text, "urscript")
    want = [r.data["q"] for r in recs if r.kind in ("movej", "movel")]
    assert np.allclose(back, want, atol=1e-6)
    y = PU.moveit_yaml([plan], tcp)
    assert "frame_id: base_link" in y and "planner: LIN" in y and y.count("- name:") == 6
    T = plan.waypoints[1].T
    t0 = (T @ np.linalg.inv(tcp))[:3, 3]
    assert "{:.6f}, {:.6f}, {:.6f}".format(*t0) in y
    assert np.allclose(t0, T[:3, 3] + 0.241 * np.array([0, 0, 1]), atol=1e-9)   # tool0 is 241 mm above the TCP
