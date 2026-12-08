# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Regression and audit tests for O98 (ArmFK turntable reach bound) and O99 (cutting-move inter-sample sweep).

Uses a realistic ABB IRB 6700 + coordinated E1 turntable station with the irb6700_example spindle and Tesseract
collision cell (matching examples/studio/statue_irb6700.lcs.json and test_rest_rough_e2e.py):
- O98: ArmFK.base_reach and StockGuard._table_reach include the root-to-joint-1 chain offsets (including fixed
  riser/pedestal joints) and the setup frame F translation without shrinking reach on upright full-arm cells, and
  _arm_swept catches narrow stone fins across turntable turns.
- O99: cutting moves ("feed" and "plunge") check rigid tool bodies (shank, holder, spindle) and robot arm links
  along the motion between consecutive cut samples in StockGuard (solve_e1_cl / split_unfollowed and program.expand)
  and RoughStoneGuard (rough_end_check, without flagging stone met only by the cutting flutes).
"""
import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("lithocam.studio.core")
pytest.importorskip("tesseract_robotics")

from lithocam.robot import Cell  # noqa: E402
from lithocam.sdfstock import SdfStock  # noqa: E402
from lithocam.studio import (  # noqa: E402
    cam,
    cell_limits,
    kinematics,
    planner,
    program,
    spindles,
    statue_ops as SO,
    stock_guard as SG,
)

# EXAMPLE station, tool and stock geometry values for the IRB 6700 + E1 test cell (never defaults).
STATUE_WORK_XYZ_M = [2.0, 0.0, 0.3]              # EXAMPLE: statue_irb6700.lcs.json work-frame origin (m)
SETUP_OFFSET_XYZ_M = [2.6, 0.0, 0.3]             # EXAMPLE: setup frame offset exceeding legacy arm reach (m)
CLEAN_WORK_XYZ_M = [1.8, 0.0, 0.8]               # EXAMPLE: clean test work-frame origin (m)
WORK_UPRIGHT_RPY_DEG = [0.0, 0.0, 0.0]           # EXAMPLE: upright turntable orientation (deg)
PEDESTAL_HEIGHT_M = 2.0                          # EXAMPLE: stone-cell robot riser height (m)
TURNTABLE_CFG = {                                # EXAMPLE: coordinated E1 turntable configuration
    "diameter": 0.24, "height": 0.04, "driven": "e1",
    "e1_limits_deg": [-360.0, 360.0], "e1_speed_deg_s": 30.0, "e1_max_step_deg": 10.0,
}
CLEARANCE_ZERO_MM = {                            # EXAMPLE: zero extra margin so exact contact decides (mm)
    "shank": 0.0, "holder": 0.0, "spindle": 0.0, "arm": 0.0,
}
B16_DIAMETER_MM = 16.0                           # EXAMPLE: ball-nose finishing cutter diameter (mm)
B16_FLUTE_MM = 40.0                              # EXAMPLE: ball-nose flute length (mm)
B16_STICKOUT_MM = 80.0                           # EXAMPLE: ball-nose stickout from collet (mm)
R20_DIAMETER_MM = 20.0                           # EXAMPLE: flat roughing cutter diameter (mm)
R20_FLUTE_MM = 40.0                              # EXAMPLE: flat roughing flute length (mm)
R20_STICKOUT_MM = 80.0                           # EXAMPLE: flat roughing stickout from collet (mm)
FEED_MM_MIN = 2000.0                             # EXAMPLE: cutting feed rate (mm/min)
RPM = 8000.0                                     # EXAMPLE: spindle speed (rev/min)
HOME_DEG = [0.0, 0.0, 0.0, 0.0, 30.0, 0.0]       # EXAMPLE: clear home posture (deg)


@pytest.fixture(scope="module")
def irb6700_station():
    station = program.Station(
        robot="irb6700",
        work_xyz=list(CLEAN_WORK_XYZ_M),
        work_rpy=list(WORK_UPRIGHT_RPY_DEG),
        turntable=dict(TURNTABLE_CFG),
        spindle="irb6700_example",
        body_clearance=dict(CLEARANCE_ZERO_MM),
    )
    robot = program.load_robot("irb6700")
    cell = Cell("irb6700")
    caps = SG.arm_capsules(cell, robot)
    be = planner.make_backend(station, program.CELLS)
    be.set_tool_mode("spindle")
    SG.apply_clearance(be, station, 0.0)
    return {
        "station": station,
        "robot": robot,
        "cell": cell,
        "caps": caps,
        "backend": be,
    }


def _arm_points_part(g: SG.StockGuard, Q: np.ndarray, E: np.ndarray) -> np.ndarray:
    """All arm capsule sample centres (n, M, 3) in the part frame (mm) at joint rows Q and table angles E (rad)."""
    Q = np.asarray(Q, float).reshape(-1, g.robot.dof)
    E = np.broadcast_to(np.asarray(E, float), (len(Q),))
    fr = g.arm.frames(Q)
    X = g._to_part(E)
    Ps = []
    for ln in g.arm.links:
        sel = g._arm_sel[ln]
        T = np.einsum("nij,njk->nik", X, fr[ln])
        Ps.append(np.einsum("nij,mj->nmi", T[:, :3, :3], g._arm_p[sel]) + T[:, None, :3, 3])
    return np.concatenate(Ps, axis=1)


def _dense_arm_arc_mm(g: SG.StockGuard, qa, qb, ea: float, eb: float, steps: int = 400) -> float:
    t = np.linspace(0.0, 1.0, steps + 1)
    Q = np.asarray(qa, float)[None] + (np.asarray(qb, float) - np.asarray(qa, float))[None] * t[:, None]
    E = float(ea) + (float(eb) - float(ea)) * t
    P = _arm_points_part(g, Q, E)
    return float(np.linalg.norm(np.diff(P, axis=0), axis=2).sum(axis=0).max())


def _box_sdf(origin, shape, cell_mm: float, lo, hi) -> np.ndarray:
    """Exact signed distance grid (float32, mm; negative inside) to the axis-aligned box [lo, hi]."""
    axes = [origin[d] + np.arange(shape[d]) * cell_mm for d in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    P = np.stack([X, Y, Z], axis=-1)
    lo_a, hi_a = np.asarray(lo, float), np.asarray(hi, float)
    out_d = np.linalg.norm(np.maximum(np.maximum(lo_a - P, P - hi_a), 0.0), axis=-1)
    in_d = np.minimum(np.max(np.maximum(lo_a - P, P - hi_a), axis=-1), 0.0)
    return (out_d + in_d).astype(np.float32)


def _b16_tool():
    return SimpleNamespace(
        id="B16", kind="BallEndMill", diameter=B16_DIAMETER_MM, flute_length=B16_FLUTE_MM,
        shank_diameter=B16_DIAMETER_MM, stickout=B16_STICKOUT_MM, holder_diameter=0.0, holder_length=0.0,
        corner_radius=0.5 * B16_DIAMETER_MM, taper_angle=0.0, tip_angle=0.0, tip_diameter=0.0,
        feed=FEED_MM_MIN, spindle_rpm=RPM,
    )


def _r20_tool():
    return SimpleNamespace(
        id="R20", kind="FlatEndMill", diameter=R20_DIAMETER_MM, flute_length=R20_FLUTE_MM,
        shank_diameter=R20_DIAMETER_MM, stickout=R20_STICKOUT_MM, holder_diameter=0.0, holder_length=0.0,
        corner_radius=0.0, taper_angle=0.0, tip_angle=0.0, tip_diameter=0.0,
        feed=FEED_MM_MIN, spindle_rpm=RPM,
    )


# ------------------------------------------------------------------------------------------------ O98
def test_o98_upright_full_arm_statue_cell_bound(irb6700_station):
    """On the upright statue_irb6700 work frame with all 6 links' capsules, the turntable sweep bound covers dense
    motion and never shrinks below the legacy reach bound."""
    robot = copy.deepcopy(irb6700_station["robot"])
    caps = irb6700_station["caps"]
    st = SdfStock.from_box([-20.0, -20.0, 0.0], [20.0, 20.0, 40.0], 6.0)
    model = SG.StockModel(st.sdf, st.origin, st.cell, st.band)
    work = program.transform(STATUE_WORK_XYZ_M, [0.0, 0.0, 0.0])
    g = SG.StockGuard(None, robot, work, np.eye(4), 0.0, model, [], {}, arm_caps=caps)

    ea, eb = 0.0, math.radians(60.0)
    q_away = np.radians([180.0, 65.0, 15.0, 0.0, 0.0, 0.0])
    dense_mm = _dense_arm_arc_mm(g, q_away, q_away, ea, eb)
    legacy_rt = float(np.linalg.norm(g.work[:3, 3]) * 1000.0 + g.arm.reach.max(initial=0.0))
    rt = g._table_reach()
    assert rt >= legacy_rt
    assert abs(eb - ea) * rt >= dense_mm


def test_o98_tilted_table_pedestal_and_setup_frame_bounds(irb6700_station):
    """O98: _arm_swept's turntable radius bounds arm displacement when (a) link_1 capsules turn against a tilted
    turntable axis, (b) the full 6-link IRB 6700 sits on a riser/pedestal fixed joint, (c) the setup frame F carries
    a translation, and (d) _arm_swept catches a narrow stone fin across the swept arc."""
    base_robot = irb6700_station["robot"]
    caps_all = irb6700_station["caps"]
    caps_l1 = [c for c in caps_all if c[0] == "link_1"]
    st = SdfStock.from_box([-20.0, -20.0, 0.0], [20.0, 20.0, 40.0], 6.0)
    model = SG.StockModel(st.sdf, st.origin, st.cell, st.band)

    # (a) Real IRB 6700 link_1 capsules on a 90-deg tilted rotary frame (table Z along base -Y; J1 X-Z plane is radial).
    work_l1 = program.transform([0.0, 0.0, 0.0], [math.radians(90.0), 0.0, 0.0])
    g_l1 = SG.StockGuard(None, copy.deepcopy(base_robot), work_l1, np.eye(4), 0.0, model, [], {}, arm_caps=caps_l1)
    q0 = np.zeros(6)
    ea, eb = 0.0, math.radians(1.0)
    true_l1_mm = _dense_arm_arc_mm(g_l1, q0, q0, ea, eb, steps=50)
    legacy_l1 = float(np.linalg.norm(g_l1.work[:3, 3]) * 1000.0 + g_l1.arm.reach.max(initial=0.0))
    rt_l1 = g_l1._table_reach()
    assert abs(eb - ea) * legacy_l1 < true_l1_mm <= abs(eb - ea) * rt_l1

    # (b) Full 6-link IRB 6700 (all 185 cell capsules) on a 2.0 m riser fixed joint upstream of base_link.
    work_tilt = np.eye(4)
    work_tilt[:3, :3] = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    rob_ped = copy.deepcopy(base_robot)
    root_parent = rob_ped.joints[0].parent
    O_ped = np.eye(4)
    O_ped[2, 3] = PEDESTAL_HEIGHT_M
    ped_joint = kinematics.Joint(
        name="pedestal_riser", kind="fixed", parent="pedestal_root", child=root_parent,
        origin=O_ped, axis=np.array([0.0, 0.0, 1.0]), lower=0.0, upper=0.0,
    )
    rob_ped.joints = [ped_joint] + list(rob_ped.joints)
    work_ped = work_l1.copy()
    g_ped = SG.StockGuard(None, rob_ped, work_ped, np.eye(4), 0.0, model, [], {}, arm_caps=caps_all)
    q_stretch = np.radians([0.0, 0.0, -65.0, 0.0, 0.0, 0.0])
    true_ped_mm = _dense_arm_arc_mm(g_ped, q_stretch, q_stretch, 0.0, math.radians(20.0), steps=200)
    legacy_ped = float(np.linalg.norm(g_ped.work[:3, 3]) * 1000.0 + g_ped.arm.reach.max(initial=0.0))
    rt_ped = g_ped._table_reach()
    assert math.radians(20.0) * legacy_ped < true_ped_mm <= math.radians(20.0) * rt_ped

    # (c) Upright full-arm IRB 6700 with setup frame F carrying a 2.6 m translation instead of work.
    F_off = program.transform(SETUP_OFFSET_XYZ_M, [0.0, 0.0, 0.0])
    g_f = SG.StockGuard(None, copy.deepcopy(base_robot), np.eye(4), F_off, 0.0, model, [], {}, arm_caps=caps_all)
    q_away = np.radians([180.0, 65.0, 15.0, 0.0, 0.0, 0.0])
    true_f_mm = _dense_arm_arc_mm(g_f, q_away, q_away, 0.0, math.radians(20.0), steps=200)
    legacy_f = float(np.linalg.norm(g_f.work[:3, 3]) * 1000.0 + g_f.arm.reach.max(initial=0.0))
    rt_f = g_f._table_reach()
    assert math.radians(20.0) * legacy_f < true_f_mm <= math.radians(20.0) * rt_f

    # (d) Missed collision on d6db831: small sensor bracket capsule on link_1 (at link_1 origin, z=780 mm from base)
    # sweeping across a 1 mm stone fin when work is tilted (old reach.max() = 2.0 mm -> n = 1 over a 1.5 deg turn,
    # while true travel at R = 780 mm is 20.4 mm, stepping right over the fin at t = 0.5).
    bracket_caps = [("link_1", np.zeros(3), np.zeros(3), 2.0)]
    # At q = 0 and work_tilt: base [0, 0, 780] maps to part [780*cos(e), 780*sin(e), 0].
    # From ea = -0.75 deg to eb = +0.75 deg, the ball moves from y = -10.21 mm to y = +10.21 mm through [780, 0, 0].
    sdf_fin = _box_sdf(np.array([768.0, -20.0, -12.0]), (25, 41, 25), 1.0,
                       [779.0, -0.5, -2.0], [781.0, 0.5, 2.0])
    m_fin = SG.StockModel(sdf_fin, np.array([768.0, -20.0, -12.0]), 1.0, 50.0, "fin")
    g_miss = SG.StockGuard(None, copy.deepcopy(base_robot), work_tilt, np.eye(4), 0.0, m_fin, [],
                           {"arm": 0.0}, arm_caps=bracket_caps)
    ea_f, eb_f = math.radians(-0.75), math.radians(0.75)
    assert not (g_miss.arm_gaps(q0[None], [ea_f])[0][0] < 0)
    assert not (g_miss.arm_gaps(q0[None], [eb_f])[0][0] < 0)
    assert g_miss.arm_gaps(q0[None], [0.0])[0][0] < 0
    assert g_miss._arm_swept(q0, q0, ea_f, eb_f)


# ------------------------------------------------------------------------------------------------ O99
def test_o99_cut_move_pad_underbounds_intersample_motion(irb6700_station):
    """On IRB 6700 with irb6700_example + B16, a 6 mm cut step with tool tilt and E1 turn moves the spindle stack by
    more than 20x _pad_of(), so cutting moves require swept checks (cut_moves_hit) rather than _pad_of() alone."""
    station = irb6700_station["station"]
    robot = copy.deepcopy(irb6700_station["robot"])
    tool = _b16_tool()
    sp = station.spindle_model()
    bd = spindles.collision_cutter(tool, spindles.stickout(tool), 0.0, [])
    tcp = sp.tcp(B16_STICKOUT_MM)
    robot.tcp_offset = tcp
    stack = SG.tool_stack(sp, bd, tcp)
    st = SdfStock.from_box([-20.0, -20.0, 0.0], [20.0, 20.0, 40.0], 6.0)
    model = SG.StockModel(st.sdf, st.origin, st.cell, st.band)
    g = SG.StockGuard(None, robot, station.work_frame(), np.eye(4), 0.0, model, stack,
                      dict(CLEARANCE_ZERO_MM), arm_caps=irb6700_station["caps"])

    Fr, wk = SO._frames(station.work_frame(), np.eye(4), 0.0)
    tilt = math.radians(6.0)
    T0 = SO._pose_of(("feed", np.array([-50.0, -3.0, 120.0]), np.array([0.0, -math.sin(tilt), math.cos(tilt)])),
                     -2.0, 0.0, Fr, wk, 0.0)
    T1 = SO._pose_of(("feed", np.array([-50.0,  3.0, 120.0]), np.array([0.0,  math.sin(tilt), math.cos(tilt)])),
                      2.0, 0.0, Fr, wk, 0.0)
    q0, ok0 = robot.solve_pose(T0, np.radians(HOME_DEG))
    q1, ok1 = robot.solve_pose(T1, q0)
    assert ok0 and ok1
    e0, e1 = math.radians(-2.0), math.radians(2.0)
    ta, aa = g._part_poses_many(np.array([T0]), np.array([e0]))
    tb, ab = g._part_poses_many(np.array([T1]), np.array([e1]))
    tm, am = g._part_poses_many(robot.tcp_many(np.array([0.5 * (q0 + q1)])), np.array([0.5 * (e0 + e1)]))
    P0 = ta[0, None, :] + aa[0, None, :] * g._t[:, None]
    Pm = tm[0, None, :] + am[0, None, :] * g._t[:, None]
    P1 = tb[0, None, :] + ab[0, None, :] * g._t[:, None]
    half_disp = np.maximum(np.linalg.norm(Pm - P0, axis=1), np.linalg.norm(P1 - Pm, axis=1))
    assert float((half_disp / np.maximum(g._pad_of(), 1e-9)).max()) > 20.0


def test_o99_finishing_cut_move_sweeping_body_through_uncut_stone_is_split(irb6700_station):
    """O99: a 5-axis E1 cutting move whose two endpoints pass StockGuard and whose joint step is under 10 deg, but
    whose rigid shank sweeps through an uncut stone fin at t = 0.5, is split in solve_e1_cl (never posted across the
    fin) and refused by StockGuard.cut_moves_hit."""
    station = irb6700_station["station"]
    robot = copy.deepcopy(irb6700_station["robot"])
    be = irb6700_station["backend"]
    tool = _b16_tool()
    sp = station.spindle_model()
    bd = spindles.collision_cutter(tool, spindles.stickout(tool), 0.0, [])
    tcp = sp.tcp(B16_STICKOUT_MM)
    robot.tcp_offset = tcp
    be.set_cutter(tool)
    stack = SG.tool_stack(sp, bd, tcp)
    work = station.work_frame()

    # Uncut stone fin at z = 163..167 mm (t = 43..47 mm above tip z = 120 mm: met by the 8 mm shank, clear of the
    # 40 mm flutes below and the 25 mm spindle nose at z >= 200 mm).
    cell_mm = 1.5
    origin = np.array([-90.0, -40.0, 0.0])
    sdf = _box_sdf(origin, (55, 55, 140), cell_mm, [-54.0, -0.5, 163.0], [-46.0, 0.5, 167.0])
    V_box = np.array([[x, y, z] for x in (-70, -30) for y in (-30, 30) for z in (0, 120)], float)
    F_box = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
                      [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    m_fin = SG.StockModel(sdf, origin, cell_mm, 200.0, "fin", part=(V_box, F_box), allowance=0.5)
    g = SG.StockGuard(be, robot, work, np.eye(4), 0.0, m_fin, stack,
                      dict(CLEARANCE_ZERO_MM), arm_caps=irb6700_station["caps"])
    g.set_engagement(0.5 * B16_DIAMETER_MM, B16_FLUTE_MM, True, 10.0, "B16")

    t_ang = math.radians(3.5)
    ax0 = np.array([0.0, -math.sin(t_ang), math.cos(t_ang)])
    ax1 = np.array([0.0,  math.sin(t_ang), math.cos(t_ang)])
    rmoves = [
        ("rapid",  np.array([-50.0, -9.0, 120.0]) + ax0 * 55.0, ax0, {"e1": -1.5}),
        ("plunge", np.array([-50.0, -9.0, 120.0]), ax0, {"e1": -1.5}),
        ("feed",   np.array([-50.0,  9.0, 120.0]), ax1, {"e1":  1.5}),
        ("rapid",  np.array([-50.0,  9.0, 120.0]) + ax1 * 55.0, ax1, {"e1":  1.5}),
    ]
    spins = [0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi]
    q_seed = np.radians(HOME_DEG)

    # Confirm the raw solved endpoints are both clear and within 10 deg, while the midpoint hits the stone fin.
    qs_raw, oks_raw, _, poses_raw, e_raw = SO.solve_e1_moves(
        robot, g, work, np.eye(4), rmoves, q_seed, spins, np.array([-1.5, -1.5, 1.5, 1.5]), 0.0)
    assert oks_raw[1] and oks_raw[2]
    assert math.degrees(float(np.max(np.abs(qs_raw[2] - qs_raw[1])))) < 10.0
    assert not g.in_collision(qs_raw[1], e_raw[1])
    assert not g.in_collision(qs_raw[2], e_raw[2])
    assert g.in_collision(0.5 * (qs_raw[1] + qs_raw[2]), 0.5 * (e_raw[1] + e_raw[2]))
    assert bool(g.cut_moves_hit([qs_raw[1]], [qs_raw[2]], [e_raw[1]], [e_raw[2]],
                                [poses_raw[1]], [poses_raw[2]], endpoints_checked=True)[0])

    # solve_e1_cl must split around the colliding cut segment rather than posting a feed across y = 0.
    rep = {}
    mv_out, qs_out, oks_out, _, poses_out, e_out = SO.solve_e1_cl(
        robot, g, work, np.eye(4), rmoves, q_seed, spins, np.array([-1.5, -1.5, 1.5, 1.5]), 0.0,
        clearance=55.0, report_out=rep)
    e_rad_out = np.radians(np.asarray(e_out, float))
    for k in range(1, len(mv_out)):
        if mv_out[k][0] in SO.CUT_KINDS and oks_out[k - 1] and oks_out[k]:
            assert not bool(g.pose_moves_hit([poses_out[k - 1]], [poses_out[k]],
                                             [e_rad_out[k - 1]], [e_rad_out[k]])[0])
            assert not bool(g.joint_moves_hit([qs_out[k - 1]], [qs_out[k]],
                                              [e_rad_out[k - 1]], [e_rad_out[k]])[0])
            assert not g._arm_swept(qs_out[k - 1], qs_out[k], float(e_rad_out[k - 1]), float(e_rad_out[k]))
    assert rep["reach_splits"] >= 1


def test_o99_roughing_cut_move_sweeping_body_through_after_stone_is_refused(irb6700_station):
    """O99 on RoughStoneGuard (rough_end_check, O71): a roughing feed move whose endpoints clear ga, and whose cutting
    flutes cut through stone without false refusal, is marked not ok when a rigid tool body sweeps into ga between the
    cut samples."""
    station = irb6700_station["station"]
    robot = copy.deepcopy(irb6700_station["robot"])
    be = irb6700_station["backend"]
    tool = _r20_tool()
    sp = station.spindle_model()
    bd = spindles.collision_cutter(tool, spindles.stickout(tool), 0.0, [])
    tcp = sp.tcp(R20_STICKOUT_MM)
    robot.tcp_offset = tcp
    be.set_cutter(tool)
    stack = SG.tool_stack(sp, bd, tcp)
    work = station.work_frame()
    Fr, wk = SO._frames(work, np.eye(4), 0.0)

    # First check: stone only at flute height (z = 122..135 mm, t = 2..15 mm on a tip at z = 120 mm) must NOT be
    # refused on a cutting feed move (only rigid bodies and arm links count for O71).
    cell_mm = 1.5
    origin = np.array([-90.0, -40.0, 0.0])
    sdf_flute = _box_sdf(origin, (55, 55, 140), cell_mm, [-54.0, -3.0, 122.0], [-46.0, 3.0, 135.0])
    m_flute = SG.StockModel(sdf_flute, origin, cell_mm, 200.0, "flute_only")
    ga_flute = SO.RoughStoneGuard(
        be, robot, work, np.eye(4), 0.0, m_flute, stack, dict(CLEARANCE_ZERO_MM),
        irb6700_station["caps"], 0.5 * R20_DIAMETER_MM, R20_FLUTE_MM, 1.0)

    T0 = SO._pose_of(("feed", np.array([-50.0, -18.0, 120.0]), np.array([0.0, 0.0, 1.0])), 0.0, 0.0, Fr, wk, 0.0)
    T1 = SO._pose_of(("feed", np.array([-50.0,  18.0, 120.0]), np.array([0.0, 0.0, 1.0])), 0.0, 0.0, Fr, wk, 0.0)
    q0, ok0 = robot.solve_pose(T0, np.radians(HOME_DEG))
    q1, ok1 = robot.solve_pose(T1, q0)
    assert ok0 and ok1
    oks_clean = [True, True]
    rep_clean = SO.rough_end_check(ga_flute, ga_flute, ["plunge", "feed"], [q0, q1], oks_clean, [0.0, 0.0])
    assert oks_clean == [True, True]
    assert rep_clean.get("cut_swept", 0) == 0

    # Second check: stone remaining after the setup at shank height (z = 163..167 mm, t = 43..47 mm) at y = 0, clear
    # at y = -18 and y = +18 mm, swept through by the 10 mm shank on the 36 mm simplified feed move.
    sdf_shank = _box_sdf(origin, (55, 55, 140), cell_mm, [-54.0, -0.5, 163.0], [-46.0, 0.5, 167.0])
    m_shank = SG.StockModel(sdf_shank, origin, cell_mm, 200.0, "shank_pillar")
    ga_shank = SO.RoughStoneGuard(
        be, robot, work, np.eye(4), 0.0, m_shank, stack, dict(CLEARANCE_ZERO_MM),
        irb6700_station["caps"], 0.5 * R20_DIAMETER_MM, R20_FLUTE_MM, 1.0)

    moves_rough = [
        ("plunge", np.array([-50.0, -18.0, 120.0]), np.array([0.0, 0.0, 1.0])),
        ("feed",   np.array([-50.0,  18.0, 120.0]), np.array([0.0, 0.0, 1.0])),
    ]
    oks_hit = [True, True]
    rep_hit = SO.rough_end_check(ga_shank, ga_shank, ["plunge", "feed"], [q0, q1], oks_hit, [0.0, 0.0])
    assert rep_hit["cut_body"] == 0 and rep_hit["cut_arm"] == 0
    assert not oks_hit[1]
    assert rep_hit["cut_swept"] == 1
    # the cause ledger row of the swept refusal (_swept_cut_row): sample 1, the shank, a negative gap, clearance 0
    assert len(rep_hit["cut_rows"]) == 1
    idx, cause, body, gap, clr = rep_hit["cut_rows"][0]
    assert (idx, cause, clr) == (1, "tool_body_stone_shank", 0.0)
    assert body == stack[int(np.flatnonzero([s[1] == "shank" for s in stack])[0])][0]
    assert gap is not None and gap < 0.0
    pieces = SO.rough_posted(moves_rough, [q0, q1], oks_hit)
    assert not any(p[1] < 0.0 < p[4] for p in pieces)


def test_o99_cut_move_met_only_by_an_arm_link_is_refused_with_its_row(irb6700_station):
    """O99, the arm half: a cutting move whose tool bodies stay clear while a robot link sweeps through stone between
    its endpoints (a 2 mm bracket capsule on link_1 crossing a 1 mm fin as the E1 table turns 3 deg, ~95 mm of travel)
    is refused by StockGuard.cut_moves_hit (its arm_moves_hit) and by rough_end_check, whose row names the link."""
    station = irb6700_station["station"]
    robot = copy.deepcopy(irb6700_station["robot"])
    be = irb6700_station["backend"]
    tool = _r20_tool()
    sp = station.spindle_model()
    bd = spindles.collision_cutter(tool, spindles.stickout(tool), 0.0, [])
    tcp = sp.tcp(R20_STICKOUT_MM)
    robot.tcp_offset = tcp
    be.set_cutter(tool)
    stack = SG.tool_stack(sp, bd, tcp)
    work = station.work_frame()
    Fr, wk = SO._frames(work, np.eye(4), 0.0)
    T0 = SO._pose_of(("feed", np.array([-50.0, -18.0, 120.0]), np.array([0.0, 0.0, 1.0])), 0.0, 0.0, Fr, wk, 0.0)
    T1 = SO._pose_of(("feed", np.array([-50.0,  18.0, 120.0]), np.array([0.0, 0.0, 1.0])), 0.0, 0.0, Fr, wk, 0.0)
    q0, ok0 = robot.solve_pose(T0, np.radians(HOME_DEG))
    q1, ok1 = robot.solve_pose(T1, q0)
    assert ok0 and ok1
    ea, eb = math.radians(-1.5), math.radians(1.5)
    bracket = [("link_1", np.zeros(3), np.zeros(3), 2.0)]
    st = SdfStock.from_box([-20.0, -20.0, 0.0], [20.0, 20.0, 40.0], 6.0)
    probe = SG.StockGuard(None, robot, work, np.eye(4), 0.0, SG.StockModel(st.sdf, st.origin, st.cell, st.band), [],
                          {"arm": 0.0}, arm_caps=bracket)
    p_mid = _arm_points_part(probe, 0.5 * (q0 + q1), 0.5 * (ea + eb))[0, 0]
    p_a, p_b = _arm_points_part(probe, q0, ea)[0, 0], _arm_points_part(probe, q1, eb)[0, 0]
    assert min(np.linalg.norm(p_a - p_mid), np.linalg.norm(p_b - p_mid)) > 30.0    # the link travels past the fin
    origin = np.floor(p_mid) - 20.0
    m_arm = SG.StockModel(_box_sdf(origin, (41, 41, 41), 1.0, p_mid - 0.5, p_mid + 0.5), origin, 1.0, 50.0, "arm_fin")
    g = SG.StockGuard(be, robot, work, np.eye(4), 0.0, m_arm, stack, dict(CLEARANCE_ZERO_MM), arm_caps=bracket)
    assert g.arm_gaps(q0[None], [ea])[0][0] >= 0 and g.arm_gaps(q1[None], [eb])[0][0] >= 0
    assert g.arm_gaps((0.5 * (q0 + q1))[None], [0.5 * (ea + eb)])[0][0] < 0
    ts = np.linspace(0.0, 1.0, 101)
    tips, axes = g._part_poses_many(robot.tcp_many(q0[None] + (q1 - q0)[None] * ts[:, None]), ea + (eb - ea) * ts)
    assert (g.gaps_at(tips, axes)[0] >= 0).all()                         # the tool bodies never meet the fin
    assert bool(g.cut_moves_hit([q0], [q1], [ea], [eb], endpoints_checked=True)[0])
    ga = SO.RoughStoneGuard(be, robot, work, np.eye(4), 0.0, m_arm, stack, dict(CLEARANCE_ZERO_MM), bracket,
                            0.5 * R20_DIAMETER_MM, R20_FLUTE_MM, 1.0)
    oks = [True, True]
    rep = SO.rough_end_check(ga, ga, ["plunge", "feed"], [q0, q1], oks, [ea, eb])
    assert oks == [True, False]
    assert rep["cut_body"] == 0 and rep["cut_arm"] == 0 and rep["cut_swept"] == 1
    assert len(rep["cut_rows"]) == 1
    idx, cause, link, gap, clr = rep["cut_rows"][0]
    assert (idx, cause, link, clr) == (1, "arm_stone", "link_1", 0.0)
    assert gap is not None and gap < 0.0


def test_o99_expand_post_check_marks_colliding_feed_move_not_ok(irb6700_station, monkeypatch):
    """O99 post-planning check in program.expand (add()): if a guarded step's ClPlan reaches expansion with an unsplit
    cutting move whose shank sweeps through uncut stone between its endpoints, add() marks the move not ok."""
    station = irb6700_station["station"]
    robot = copy.deepcopy(irb6700_station["robot"])
    be = irb6700_station["backend"]
    tool = _b16_tool()
    sp = station.spindle_model()
    bd = spindles.collision_cutter(tool, spindles.stickout(tool), 0.0, [])
    tcp = sp.tcp(B16_STICKOUT_MM)
    robot.tcp_offset = tcp
    be.set_cutter(tool)
    stack = SG.tool_stack(sp, bd, tcp)
    work = station.work_frame()

    cell_mm = 1.5
    origin = np.array([-90.0, -40.0, 0.0])
    sdf = _box_sdf(origin, (55, 55, 140), cell_mm, [-54.0, -0.5, 163.0], [-46.0, 0.5, 167.0])
    V_box = np.array([[x, y, z] for x in (-70, -30) for y in (-30, 30) for z in (0, 120)], float)
    F_box = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
                      [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    m_fin = SG.StockModel(sdf, origin, cell_mm, 200.0, "fin", part=(V_box, F_box), allowance=0.5)
    g = SG.StockGuard(be, robot, work, np.eye(4), 0.0, m_fin, stack,
                      dict(CLEARANCE_ZERO_MM), arm_caps=irb6700_station["caps"])

    t_ang = math.radians(3.5)
    ax0 = np.array([0.0, -math.sin(t_ang), math.cos(t_ang)])
    ax1 = np.array([0.0,  math.sin(t_ang), math.cos(t_ang)])
    rmoves = [
        ("plunge", np.array([-50.0, -9.0, 120.0]), ax0, {"e1": -1.5}),
        ("feed",   np.array([-50.0,  9.0, 120.0]), ax1, {"e1":  1.5}),
    ]
    qs_raw, oks_raw, _, poses_raw, e_raw = SO.solve_e1_moves(
        robot, g, work, np.eye(4), rmoves, np.radians(HOME_DEG), [0.0], np.array([-1.5, 1.5]), 0.0)
    assert all(oks_raw)

    rough_params = {
        "tool": "B16", "setups": "0,50", "index": 0, "stepdown": 25.0, "stepover": 16.0, "allowance": 0.5,
        "stock_cell": 6.0, "spindle": "irb6700_example", "table_radius": 120.0, "table_height": 40.0,
        "clearance": 20.0, "facing_deg": -180.0,
    }
    rough_prog = program.Program("Rough", [program.Step("statue_rough", rough_params)])
    fin_prog = program.Program("Finish", [
        program.Step("movej", {"joints": list(HOME_DEG)}),
        program.Step("set_tool", {"tool": "B16"}),
        program.Step("setup", {"yaw": 0.0}),
        program.Step("statue_finish5", {"tool": "B16", "table": "e1", "feed": FEED_MM_MIN, "rpm": RPM}),
    ])
    st_exp = copy.deepcopy(station)
    st_exp.stock = {"xmin": -90.0, "xmax": -10.0, "ymin": -40.0, "ymax": 40.0, "zmin": 0.0, "zmax": 180.0}
    st_exp.programs = [rough_prog, fin_prog]
    st_exp.stone_engagement_mm = {"B16": 10.0}

    monkeypatch.setattr(SG, "ROUGH_STATE", {})
    SG.record_rough(rough_prog, st_exp, unreachable=0, errors=0)
    monkeypatch.setattr(SG, "model_of", lambda ref, st_, pt_: m_fin)
    monkeypatch.setattr(SG, "arm_meshes", lambda *a, **kw: None)
    monkeypatch.setattr(SO, "link_guard", lambda *a, **kw: None)
    monkeypatch.setitem(cam.GENERATORS, "statue_finish5", lambda *a, **kw: list(rmoves))
    monkeypatch.setattr(
        program, "_plan_cl",
        lambda *a, **kw: program.ClPlan(
            qs_raw[-1], False, list(rmoves), {}, None, list(qs_raw), [True, True],
            list(poses_raw), np.degrees(e_raw), [], guarded=True,
        ),
    )
    tris = V_box[F_box]
    ex = program.expand(st_exp, robot, fin_prog, {"B16": tool}, (tris, None), backend=be)
    assert ex.unreachable >= 1
    assert any("cutting moves of" in m and "meet the stone present" in m for m in ex.messages)
