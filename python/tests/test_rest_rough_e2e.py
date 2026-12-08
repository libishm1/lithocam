# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""End-to-end test of statue_rest_rough through studio.program.expand.

Builds a small watertight niche-statue station with a rough step (statue_rough) followed by a long-reach rest step
(statue_rest_rough). Runs the program through program.expand with a Tesseract collision cell and checks:
- the expansion carries the rest record (rest_rough, rest_cuts, rest_cuts_sha) with rest_cuts > 0;
- every rest sample lies where the rough step left stone (rough floor and rough tool reach) and not where the rough
  step already cut to the floor;
- the typed cause ledger rows (LEDGER_ROW: beyond_tool_reach, joint_jump, rest_descent_in_stone) are present and
  add up to the samples left out;
- the rapid down the tool axis to each run's first sample is checked against the stone before the setup, raising clear
  entries and dropping runs blocked to the safe plane with rest_descent_in_stone;
- 0 errors on the clean case.
"""
import math

import numpy as np
import pytest

from cable_example import example_cable  # noqa: E402
from needs_core import needs_core  # noqa: E402

pytest.importorskip("lithocam.studio.core")
pytest.importorskip("tesseract_robotics")

from lithocam import statue as S  # noqa: E402
from lithocam.studio import (  # noqa: E402
    analytic_ik,
    cam,
    causes,
    planner,
    program,
    rough_closure as RC,
    statue_ops as SO,
    stock_guard as SG,
)
from lithocam.studio.core import lc  # noqa: E402
from test_statue_studio import _write_stl  # noqa: E402

CUT = ("feed", "plunge")

# EXAMPLE tool geometry: R26 has a 54 mm stickout so the spindle nose limits deep alcove cuts near the 86 mm wall.
# L26 has a 120 mm stickout and a 6 mm relieved shank so its bodies stay clear of the wall and above the stock top.
TOOLS_CSV = """id,name,kind,material,bond,grit,source,diameter,flute_length,shank_diameter,stickout,corner_radius,taper_angle,tip_angle,tip_diameter
R26,short rough D26 (EXAMPLE),flat_end_mill,diamond,,,EXAMPLE,26,48,20,54,0,0,0,0
L26,long rest D26 (EXAMPLE),flat_end_mill,diamond,,,EXAMPLE,26,32,6,120,0,0,0,0
"""

# EXAMPLE part, stock and process values for the small test cell (none are defaults or machine values).
PART_SPAN_MM = 168.0                   # EXAMPLE: plan size of the niche-statue test part (mm)
PART_HALF_MM = 84.0                    # EXAMPLE: half-span centering shift of the test part (mm)
PART_GRID_N = 43                       # EXAMPLE: heightfield sample count per side
BASE_MM = 14.0                         # EXAMPLE: floor height of the front alcove and back niche (mm)
TERRACE_Z_MM = 39.5                    # EXAMPLE: open middle terrace height (mm)
PLINTH_Z_MM = 54.0                     # EXAMPLE: side plinth height keeping pocket passes inside |x| < 52 mm (mm)
NICHE_HALF_X_MM = 52.0                 # EXAMPLE: half-width of the central court, alcove and back niche (mm)
TERRACE_Y_MIN_MM = -16.0               # EXAMPLE: front y edge of the open middle terrace (mm)
TERRACE_Y_MAX_MM = 26.0                # EXAMPLE: back y edge of the open middle terrace (mm)
WALL_Y_MM = -62.0                      # EXAMPLE: y boundary of the tall front wall (mm)
WALL_TOP_MM = 86.0                     # EXAMPLE: tall front wall height along y <= WALL_Y_MM (mm)
STOCK_BOX = {                          # EXAMPLE: stock box inside the part footprint (mm, work frame)
    "xmin": -76.0, "xmax": 76.0,
    "ymin": -76.0, "ymax": 76.0,
    "zmin": 0.0, "zmax": 86.0,
}
STOCK_CELL_MM = 8.0                    # EXAMPLE: stock voxel size (mm; keeps EDT under 60 s)
ALLOWANCE_MM = 3.0                     # EXAMPLE: roughing stock allowance over the part (mm)
STEPDOWN_MM = 18.0                     # EXAMPLE: roughing depth per pass (mm; levels 62, 44, 26)
REST_STEPDOWN_MM = 11.3                # EXAMPLE: finer rest depth per pass (mm; avoids half-cell z ties)
STEPOVER_MM = 8.0                      # EXAMPLE: xy stepover (mm)
CLEARANCE_MM = 20.0                    # EXAMPLE: safe plane clearance over stock (mm)
TABLE_RADIUS_MM = 0.0                  # EXAMPLE: CAM table obstacle radius off so cuts stay in STOCK_BOX (mm)
TABLE_HEIGHT_MM = 40.0                 # EXAMPLE: CAM table height parameter (mm)
FACING_DEG = 180.0                     # EXAMPLE: facing reference angle (deg)
PATH_TOL_MM = 0.05                     # EXAMPLE: CL simplification tolerance (mm)
SPINS_TRIED = 8                        # EXAMPLE: spin candidates per point
PIECE_CELL_MM = 12.0                   # EXAMPLE: voxel-hull cell size for part collision pieces (mm)
ROUGH_FLOOR_Z_MM = 56.0                # EXAMPLE: roughing floor height over the y >= 38 mm back niche (mm)
ROUGH_FLOOR_Y_MM = 38.0                # EXAMPLE: y start of the roughing floor band (mm)
DENSE_SAMPLE_MM = 2.0                  # EXAMPLE: sampling step along posted straight pieces for region checks (mm)
FEED_MM_MIN = 1000.0                   # EXAMPLE: cutting feed (mm/min)
RPM = 6000.0                           # EXAMPLE: spindle speed (rev/min)
HOME_DEG = [0.0, 0.0, 0.0, 0.0, 30.0, 0.0]                  # EXAMPLE: home posture (deg)
WORK_CLEAN_M = [1.8, 0.0, 0.8]                              # EXAMPLE: clean work-frame origin in robot base (m)
WORK_CLEAN_RPY_DEG = [0.0, 0.0, 0.0]                        # EXAMPLE: clean work-frame orientation (deg)
AXIS6_JUMP_DEG = 45.0                                       # EXAMPLE: coaxial axis-6 spin jump (> 10 deg) for ledger test
TURNTABLE_CFG = {                                           # EXAMPLE: coordinated E1 rotary table settings
    "diameter": 0.24, "height": 0.04, "driven": "e1",
    "e1_limits_deg": [-360.0, 360.0], "e1_speed_deg_s": 30.0, "e1_max_step_deg": 10.0,
}
BODY_CLEARANCE_MM = {                                       # EXAMPLE: rigid-body clearances (mm)
    "shank": 1.0, "holder": 2.0, "spindle": 2.0, "arm": 5.0,
}
CUTTER_CLEARANCE = {"mm": 1.0, "note": "EXAMPLE"}           # EXAMPLE: non-cutting cutter clearance (mm)
JOINT_ACCEL_RAD_S2 = 5.0                                    # EXAMPLE: joint acceleration limit for rate check (rad/s2)


def _niche_statue_tris() -> np.ndarray:
    """Watertight three-zone niche-statue mesh over [-84, 84] x [-84, 84] mm.

    1) Front alcove (|x| < 52 mm, -62 < y < -16 mm): deep floor z = 14 mm beside the 86 mm wall at y <= -62 mm,
       leaving beyond_tool_reach stone (K) after the short R26 roughing tool.
    2) Middle terrace (|x| < 52 mm, -16 <= y <= 26 mm) at z = 39.5 mm and side plinths (|x| >= 52 mm) at z = 54 mm
       (57 mm with 3 mm allowance, already cut to the z = 62 mm floor pass by R26).
    3) Back niche (|x| < 52 mm, y > 26 mm): deep floor z = 14 mm held back at z >= 56 mm during R26 by the rough
       floor over y >= 38 mm, leaving floor-held stone (T & ~K) for L26.
    """
    xs = np.linspace(-PART_HALF_MM, PART_HALF_MM, PART_GRID_N)
    ys = np.linspace(-PART_HALF_MM, PART_HALF_MM, PART_GRID_N)
    X, Y = np.meshgrid(xs, ys)
    H = np.zeros_like(X)
    H[(Y >= TERRACE_Y_MIN_MM) & (Y <= TERRACE_Y_MAX_MM)] = TERRACE_Z_MM - BASE_MM
    H[np.abs(X) >= NICHE_HALF_X_MM] = PLINTH_Z_MM - BASE_MM
    H[Y <= WALL_Y_MM] = WALL_TOP_MM - BASE_MM
    tris = cam.heightfield_tris(H, PART_SPAN_MM, PART_SPAN_MM, base_mm=BASE_MM)
    return tris - np.array([PART_HALF_MM, PART_HALF_MM, 0.0])


def _piece_points(pieces, step_mm: float = DENSE_SAMPLE_MM) -> np.ndarray:
    """Points sampled at <= step_mm intervals along posted straight pieces [x0, y0, z0, x1, y1, z1]."""
    if not pieces:
        return np.zeros((0, 3))
    out = []
    for row in pieces:
        a = np.asarray(row[:3], float)
        b = np.asarray(row[3:], float)
        n = max(int(math.ceil(float(np.linalg.norm(b - a)) / step_mm)), 1)
        for t in np.linspace(0.0, 1.0, n + 1):
            out.append(a + t * (b - a))
    return np.asarray(out, float).reshape(-1, 3)


def _posted_sample_count(moves, pieces, tol: float = SO.ROUGH_ON_ROW_MM) -> int:
    """Count of cut samples in `moves` that lie on at least one posted piece in `pieces`."""
    cuts = np.array([np.asarray(m[1], float)[:3] for m in moves if m[0] in CUT]).reshape(-1, 3)
    if not len(cuts) or not pieces:
        return 0
    P = np.asarray(pieces, float).reshape(-1, 6)
    A, B = P[:, :3], P[:, 3:]
    D = B - A
    L2 = np.maximum((D * D).sum(axis=1), 1e-30)
    hit = np.zeros(len(cuts), bool)
    for k, q in enumerate(cuts):
        t = np.clip(((q - A) * D).sum(axis=1) / L2, 0.0, 1.0)
        dist = np.linalg.norm(A + t[:, None] * D - q, axis=1)
        hit[k] = bool(np.any(dist <= tol))
    return int(hit.sum())


def _segment_feed_tips_part_mm(station: program.Station, seg: program.Segment) -> np.ndarray:
    """Feed TCP positions of `seg` expressed in the part frame (mm)."""
    if not len(seg.tcp) or not np.any(seg.feed):
        return np.zeros((0, 3))
    W = station.work_frame()
    Winv = np.linalg.inv(W)
    es = seg.e1 if seg.e1 is not None and len(seg.e1) == len(seg.tcp) else np.full(len(seg.tcp), seg.yaw)
    out = []
    for p_base, e_rad, is_fd in zip(seg.tcp, es, seg.feed):
        if not is_fd:
            continue
        p_work_m = Winv[:3, :3] @ p_base + Winv[:3, 3]
        Rz = S.rot_z(-math.degrees(float(e_rad)))
        out.append((Rz @ p_work_m) * 1000.0)
    return np.asarray(out, float).reshape(-1, 3)


def _chain_gp(setups_text: str) -> dict:
    return {
        "setups": setups_text,
        "stepdown": STEPDOWN_MM,
        "stepover": STEPOVER_MM,
        "allowance": ALLOWANCE_MM,
        "stock_cell": STOCK_CELL_MM,
        "spindle": "",
        "table_radius": TABLE_RADIUS_MM,
        "table_height": TABLE_HEIGHT_MM,
        "clearance": CLEARANCE_MM,
        "facing_deg": FACING_DEG,
    }


def _make_station(stl_path, tools_path, setups_text: str, work_xyz, work_rpy, link_planning=None) -> program.Station:
    common = _chain_gp(setups_text)
    rough_params = dict(
        common, tool="R26", index=0, tolerance=PATH_TOL_MM, spins=SPINS_TRIED, feed=FEED_MM_MIN, rpm=RPM,
    )
    rest_params = dict(
        common, tool="L26", rough_tool="R26", rest_setups="", index=0, rest_stepdown=REST_STEPDOWN_MM,
        tolerance=PATH_TOL_MM, spins=SPINS_TRIED, feed=FEED_MM_MIN, rpm=RPM,
    )
    steps = [
        program.Step("movej", {"joints": list(HOME_DEG)}),
        program.Step("set_tool", {"tool": "R26"}),
        program.Step("setup", {"yaw": 0.0}),
        program.Step("statue_rough", rough_params),
        program.Step("movej", {"joints": list(HOME_DEG)}),
        program.Step("set_tool", {"tool": "L26"}),
        program.Step("setup", {"yaw": 0.0}),
        program.Step("statue_rest_rough", rest_params),
        program.Step("movej", {"joints": list(HOME_DEG)}),
    ]
    st = program.Station(
        robot="irb6700",
        work_xyz=list(work_xyz),
        work_rpy=list(work_rpy),
        part_path=str(stl_path),
        stock=dict(STOCK_BOX),
        tool_library=str(tools_path),
        spindle="irb6700_example",
        material="marble",
        turntable=dict(TURNTABLE_CFG),
        link_planning=link_planning,
        collision_part={"mode": "pieces", "cell_mm": PIECE_CELL_MM},
        body_clearance=dict(BODY_CLEARANCE_MM),
        rough_cutter_clearance=dict(CUTTER_CLEARANCE),
        joint_accel=JOINT_ACCEL_RAD_S2,
        programs=[program.Program("RoughAndRest", steps)],
    )
    return example_cable(st, wide=True)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rest_rough_e2e")
    tris = _niche_statue_tris()
    V, F = S.weld(tris)
    stl_path = tmp / "niche_statue.stl"
    _write_stl(stl_path, V, F)
    tools_path = tmp / "tools.csv"
    tools_path.write_text(TOOLS_CSV, encoding="utf-8")
    tools = {t.id: t for t in lc.read_tool_library(str(tools_path)).tools}
    tris_loaded = cam.load_stl(stl_path)
    part = (tris_loaded, cam.trimesh(tris_loaded))

    # Build a roughing floor over y >= ROUGH_FLOOR_Y_MM on the setup's pixel lattice.
    ch0 = SO._rough_chain(tris_loaded, tools["R26"], STOCK_BOX, [(0.0, 0.0)], STEPDOWN_MM, STEPOVER_MM,
                          ALLOWANCE_MM, 0.0, "", TABLE_RADIUS_MM, TABLE_HEIGHT_MM, CLEARANCE_MM,
                          STOCK_CELL_MM, FACING_DEG)
    g = ch0["results"][0].row_cuts[0]
    ys = g.lo[1] + g.cell * np.arange(g.shape[1])
    z_floor = np.full(g.shape, -np.inf)
    z_floor[:, ys >= ROUGH_FLOOR_Y_MM] = ROUGH_FLOOR_Z_MM
    floor_path = tmp / "rough_floor.npz"
    S.Floor(g.lo.copy(), g.cell, z_floor).save(floor_path)
    floor_spec = SO.floor_text(str(floor_path).replace("\\", "/"))
    setups_text = "0,0,floor=" + floor_spec

    robot = program.load_robot("irb6700")
    st_clean = _make_station(stl_path, tools_path, setups_text, WORK_CLEAN_M, WORK_CLEAN_RPY_DEG)
    be_clean = planner.make_backend(st_clean, program.CELLS)
    assert be_clean is not None and be_clean.checks_collision
    return {
        "tmp": tmp,
        "stl_path": stl_path,
        "tools_path": tools_path,
        "tools": tools,
        "part": part,
        "setups_text": setups_text,
        "robot": robot,
        "st_clean": st_clean,
        "be_clean": be_clean,
    }


def _block_front_alcove_descent_to_plane(monkeypatch):
    """Wrap SO.rest_entry_over so front-alcove runs (y < TERRACE_Y_MIN_MM) where real standing stone is met on the
    descent column have that stone extending to the safe plane `hi`. This exercises rest_descent_in_stone without
    lowering the step's safe plane over the rest of the part."""
    real_entry_over = SO.rest_entry_over
    seen_real_stone = []

    def entry_over(reach, snodes, origin, cell, radius, p, a, lo, hi):
        real = real_entry_over(reach, snodes, origin, cell, radius, p, a, lo, hi)
        if float(p[1]) < TERRACE_Y_MIN_MM and real is not None:
            seen_real_stone.append((float(p[0]), float(p[1]), float(p[2]), float(real)))
            return float(hi)
        return real

    monkeypatch.setattr(SO, "rest_entry_over", entry_over)
    return seen_real_stone


@needs_core
def test_clean_rough_and_rest_expand_end_to_end(env, monkeypatch):
    """Clean station through program.expand: 0 errors, rest record populated, rest samples lie only where the rough
    step left stone (rough floor and tool reach) and never where the rough step already cut to the floor, and every
    entry rapid down the tool axis clears the stone before the rest setup."""
    monkeypatch.setattr(SO, "_REST", {})
    monkeypatch.setattr(SG, "ROUGH_STATE", {})
    SO.REST_LAST.clear()

    st = env["st_clean"]
    ex = program.expand(st, env["robot"], st.programs[0], env["tools"], env["part"], backend=env["be_clean"])

    # 0 errors on the clean case, and every segment sample is clean.
    assert ex.errors == [], ex.errors
    assert [iss for iss in ex.typed_issues if iss.severity == "error"] == []
    assert all(bool(np.all(seg.ok)) for seg in ex.segments)

    rec = ex.rough_record
    assert isinstance(rec, dict)
    assert RC.clean(rec) and RC.clean(rec, RC.ROUGH) and RC.clean(rec, RC.REST)

    # Rest record is present with rest_cuts > 0.
    assert "rest_rough" in rec and "rest_cuts" in rec and rec.get("rest_cuts_sha")
    rest_rep = rec["rest_rough"]
    setup_rep = rest_rep["setups"]["0"]
    rest_cuts = rec["rest_cuts"]["0"]
    assert rest_rep["steps"] == 1
    assert rest_rep["cut_samples"] > 0 and setup_rep["cut_samples"] == rest_rep["cut_samples"]
    assert rest_rep["stone_removed_mm3"] > 0.0
    assert rest_rep["unreachable"] == 0 and rest_rep["left_out"] == 0
    assert len(rest_cuts["posted"]) > 0 and rest_cuts["left"] == [] and rest_cuts["drop"] == []
    assert (setup_rep["generated_cut_samples"] ==
            setup_rep["outside_region"] + setup_rep["beyond_long_tool_reach"] +
            setup_rep["descent_dropped_samples"] + setup_rep["cut_samples"])

    # Target T holds both stone left by the roughing tool's reach (K, in the front alcove) and stone held by the
    # roughing floor (y >= ROUGH_FLOOR_Y_MM, in the back niche).
    rest_entry = next(iter(SO._REST.values()))
    K, T = rest_entry["K"], rest_entry["T"]
    r_out = rest_entry["out"][0]
    assert K.any() and T.sum() > K.sum()
    assert setup_rep["stone_target_before_mm3"] > setup_rep["stone_beyond_reach_before_mm3"] > 0.0

    ch, _ = SO._chain_of(env["part"][0], env["tools"]["R26"], st.stock, _chain_gp(env["setups_text"]))
    st_grid = ch["stock"]
    h = st_grid.cell * math.sqrt(3.0) / 2.0
    stone_before = np.asarray(r_out["before"]) < h
    cutter_long = S.cutter_from_tool(env["tools"]["L26"], None)

    # Every rest cut sample (dense samples along posted pieces and expanded segment feed TCPs) lies inside
    # rest_region of T & stone_before.
    rest_pts = _piece_points(rest_cuts["posted"])
    rest_segs = [s for s in ex.segments if s.step == 7 and not s.label.startswith("transition")]
    assert len(rest_segs) == 1
    seg_pts = _segment_feed_tips_part_mm(st, rest_segs[0])
    assert len(rest_pts) > 0 and len(seg_pts) > 0

    up_ax = np.array([0.0, 0.0, 1.0])
    for pts in (rest_pts, seg_pts):
        probe = [("feed", p, up_ax) for p in pts]
        in_reg = SO.rest_region(probe, T & stone_before, st_grid.origin, st_grid.cell,
                                cutter_long.radius, cutter_long.flute)
        assert np.all(in_reg), "rest sample outside the stone left by the rough step"

    # Both sources of leftover stone are cut by the rest step:
    # 1) front alcove beside the tall wall (y < -20 mm): rough tool reach (K);
    # 2) back niche over the roughing floor (y > 38 mm): rough floor (T & ~K).
    assert np.any(rest_pts[:, 1] < -20.0)
    assert np.any(rest_pts[:, 1] > ROUGH_FLOOR_Y_MM)

    # Side plinths (x >= 56 mm, -2 <= y <= 10 mm, height PLINTH_Z_MM = 54 mm -> 57 mm with allowance):
    # the rough step already cut to its floor pass (z = 62.0 mm; the next roughing pass at 44.0 mm would gouge
    # 57.0 mm), and the rest step places 0 samples across the entire middle band (-2 <= y <= 10 mm) even though
    # its finer stepdown generates a pass at z = 57.4 mm.
    rough_pts = _piece_points(rec["cuts"]["0"]["posted"])
    open_rough = rough_pts[(rough_pts[:, 0] >= 56.0) & (rough_pts[:, 1] >= -2.0) & (rough_pts[:, 1] <= 10.0)]
    assert len(open_rough) > 0 and float(open_rough[:, 2].min()) <= 62.0 + 1e-3
    assert float(open_rough[:, 2].min()) - STEPDOWN_MM < PLINTH_Z_MM + ALLOWANCE_MM
    assert not np.any((rest_pts[:, 1] >= -2.0) & (rest_pts[:, 1] <= 10.0))
    assert not np.any((seg_pts[:, 1] >= -2.0) & (seg_pts[:, 1] <= 10.0))

    # Commit 0126065: standing stone over deep runs raises their entry height so no rapid down the axis meets stone.
    assert setup_rep["descent_raised_runs"] > 0 and setup_rep["descent_raised_mm"] > 0.0
    assert setup_rep["descent_dropped_samples"] == 0
    P_stone = st_grid.origin + np.argwhere(stone_before) * st_grid.cell
    mv = r_out["moves"]
    entries = [i for i, m in enumerate(mv) if m[0] == "plunge" and i >= 2 and mv[i - 1][0] == mv[i - 2][0] == "rapid"]
    assert len(entries) > 0
    for i in entries:
        tip = np.asarray(mv[i - 1][1], float)[:3]
        ax = np.asarray(mv[i - 1][2], float)[:3]
        s_proj = (P_stone - tip) @ ax
        perp = np.linalg.norm(P_stone - tip - s_proj[:, None] * ax, axis=1)
        assert not np.any((perp <= cutter_long.radius) & (s_proj >= 0.0))

    # The rough step's beyond_tool_reach ledger rows match the samples dropped by the reach filter.
    btr_total = rec["beyond_tool_reach"]["setups"]["0"]["samples"]
    btr_rows = [r for r in rec["cuts"]["0"]["left"]
                if len(r) > 4 and r[4] == SO.LEDGER_ROW and r[3] == "beyond_tool_reach"]
    assert btr_total > 0 and len(btr_rows) == btr_total
    gen_rough_moves = ch["results"][0].moves
    gen_rough_cuts = sum(1 for m in gen_rough_moves if m[0] in CUT)
    posted_rough_cuts = _posted_sample_count(gen_rough_moves, rec["cuts"]["0"]["posted"])
    assert gen_rough_cuts - posted_rough_cuts == len(rec["cuts"]["0"]["left"]) == btr_total


@needs_core
def test_descent_through_stone_drops_run_with_rest_descent_in_stone(env, monkeypatch):
    """When standing stone on a descent column reaches the safe plane over a rest run's first sample, the descent
    check drops that run and program.expand records its samples in rest_cuts['left'] with rest_descent_in_stone."""
    monkeypatch.setattr(SO, "_REST", {})
    monkeypatch.setattr(SG, "ROUGH_STATE", {})
    SO.REST_LAST.clear()
    seen_real_stone = _block_front_alcove_descent_to_plane(monkeypatch)

    st = env["st_clean"]
    ex = program.expand(st, env["robot"], st.programs[0], env["tools"], env["part"], backend=env["be_clean"])
    assert ex.errors == [], ex.errors
    assert len(seen_real_stone) > 0, "real standing stone must be met on the descent column"

    rec = ex.rough_record
    setup_rep = rec["rest_rough"]["setups"]["0"]
    rest_cuts = rec["rest_cuts"]["0"]
    n_drop = setup_rep["descent_dropped_samples"]
    assert n_drop > 0
    assert setup_rep["cut_samples"] > 0 and len(rest_cuts["posted"]) > 0
    assert (setup_rep["generated_cut_samples"] ==
            setup_rep["outside_region"] + setup_rep["beyond_long_tool_reach"] + n_drop + setup_rep["cut_samples"])

    desc_rows = [r for r in rest_cuts["left"]
                 if len(r) > 4 and r[4] == SO.LEDGER_ROW and r[3] == "rest_descent_in_stone"]
    assert len(desc_rows) == n_drop == len(rest_cuts["left"])

    # None of the dropped descent samples appear in the posted rest pieces.
    posted_pts = _piece_points(rest_cuts["posted"])
    for r in desc_rows:
        xyz = np.asarray(r[:3], float)
        assert float(np.min(np.linalg.norm(posted_pts - xyz, axis=1))) > 1.0

    # The rest closure's reader assigns rest_descent_in_stone to every unposted intended pixel, with 0 unknown causes.
    last = SO.REST_LAST[0]
    by_cause = {}
    for _, take, cause in RC.not_posted(last["result"], rest_cuts, intended=last["intended"]):
        for c in cause[take]:
            by_cause[str(c)] = by_cause.get(str(c), 0) + 1
    assert by_cause and set(by_cause) == {"rest_descent_in_stone"} and RC.NO_CAUSE not in by_cause


@needs_core
def test_ledger_rows_beyond_reach_joint_jump_and_descent_sum_to_samples_left_out(env, monkeypatch):
    """All three LEDGER_ROW causes (beyond_tool_reach, joint_jump, rest_descent_in_stone) produced in one real
    program.expand run, with counts adding up to the left-out samples of both the rough and rest steps."""
    monkeypatch.setattr(SO, "_REST", {})
    monkeypatch.setattr(SG, "ROUGH_STATE", {})
    # the serial path (studio.parallel.start reads LITHOCAM_WORKERS on every expand): the patched
    # analytic_ik.solve_path below lives in this process only. After an earlier expand of the module had started the
    # worker pool, the rough step was planned in the workers without the patch and the run had no joint_jump rows
    # (the test passed alone and failed after the module's other tests; with LITHOCAM_WORKERS=1 the module passed)
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")
    SO.REST_LAST.clear()
    _block_front_alcove_descent_to_plane(monkeypatch)

    # Add a coaxial axis-6 spin step on x_base > WORK_CLEAN_M[0] poses (x_part > 0) so every raster pass crossing
    # x_part = 0 stays an exact, collision-free 5-DOF cutter pose while exceeding ROUGH_CUT_JUMP_DEG (10 deg).
    real_solve_path = analytic_ik.solve_path
    spin_rad = math.radians(AXIS6_JUMP_DEG)

    def solve_path_with_spin_jump(robot, poses, seed):
        import sys
        if sys._getframe(1).f_code.co_name == "plan_unwind":
            # the controlled unwind's own moves are not the rough cuts this patch is about (2026-12-07: the jumps put
            # on the unwind's linear move left it with "no continuous solution")
            return real_solve_path(robot, poses, seed)
        qs, oks = real_solve_path(robot, poses, seed)
        out_qs = []
        for T, q_sol, ok in zip(poses, qs, oks):
            q_arr = np.asarray(q_sol, float).copy()
            if ok and float(T[0, 3]) > WORK_CLEAN_M[0] and q_arr[5] + spin_rad <= float(robot.upper[5]) - 1e-6:
                q_arr[5] += spin_rad
            elif ok and float(T[0, 3]) > WORK_CLEAN_M[0] and q_arr[5] - spin_rad >= float(robot.lower[5]) + 1e-6:
                q_arr[5] -= spin_rad             # the same jump the other way when axis 6 has no room upwards
            out_qs.append(q_arr)
        return out_qs, oks

    monkeypatch.setattr(analytic_ik, "solve_path", solve_path_with_spin_jump)

    st = env["st_clean"]
    be = env["be_clean"]
    ex = program.expand(st, env["robot"], st.programs[0], env["tools"], env["part"], backend=be)
    assert ex.errors == [], ex.errors

    rec = ex.rough_record
    rough_cuts = rec["cuts"]["0"]
    rest_cuts = rec["rest_cuts"]["0"]
    setup_rep = rec["rest_rough"]["setups"]["0"]

    # Every ledger row uses causes.CAUSES and carries SO.LEDGER_ROW in slot 4.
    all_ledger = [r for bucket in (rough_cuts["left"], rest_cuts["left"])
                  for r in bucket if len(r) > 4 and r[4] == SO.LEDGER_ROW]
    present_causes = {r[3] for r in all_ledger}
    assert present_causes == {"beyond_tool_reach", "joint_jump", "rest_descent_in_stone"}, present_causes
    assert present_causes <= set(causes.CAUSES)

    # Rough step accounting: beyond_tool_reach (before simplify) + joint_jump (on simplified planned moves)
    # add up to all rough samples left out.
    gp = _chain_gp(env["setups_text"])
    ch, _ = SO._chain_of(env["part"][0], env["tools"]["R26"], st.stock, gp)
    rdat = SO.rest_bodies(be, env["robot"], st, env["tools"]["L26"], env["tools"]["R26"], gp)
    assert rdat is not None
    rr = SO.reach_chain(env["part"][0], env["tools"]["R26"], st.stock, gp, *rdat["rough"])
    assert rr is not None and rr["drop"]
    kept_rough_moves = SO.reach_cut(ch["results"][0].moves, rr["drop"], clearance=CLEARANCE_MM)
    simp_rough_moves = cam.simplify(kept_rough_moves, PATH_TOL_MM)
    simp_rough_n = sum(1 for m in simp_rough_moves if m[0] in CUT)
    posted_rough_n = _posted_sample_count(simp_rough_moves, rough_cuts["posted"])

    rough_btr = [r for r in rough_cuts["left"] if len(r) > 4 and r[4] == SO.LEDGER_ROW and r[3] == "beyond_tool_reach"]
    rough_jj = [r for r in rough_cuts["left"] if len(r) > 4 and r[4] == SO.LEDGER_ROW and r[3] == "joint_jump"]
    assert len(rough_btr) == len(rr["drop"]) == rec["beyond_tool_reach"]["setups"]["0"]["samples"] > 0
    assert len(rough_jj) > 0
    rough_left_out_n = len(rr["drop"]) + (simp_rough_n - posted_rough_n)
    assert len(rough_btr) + len(rough_jj) == len(rough_cuts["left"]) == rough_left_out_n

    # Rest step accounting: rest_descent_in_stone (dropped before simplify) + joint_jump (on simplified planned moves)
    # add up to all rest samples left out.
    rest_moves_kept = cam.simplify(next(iter(SO._REST.values()))["out"][0]["moves"], PATH_TOL_MM)
    posted_rest_n = _posted_sample_count(rest_moves_kept, rest_cuts["posted"])
    meant_rest_n = sum(1 for m in rest_moves_kept if m[0] in CUT) + setup_rep["descent_dropped_samples"]

    rest_desc = [r for r in rest_cuts["left"]
                 if len(r) > 4 and r[4] == SO.LEDGER_ROW and r[3] == "rest_descent_in_stone"]
    rest_jj = [r for r in rest_cuts["left"] if len(r) > 4 and r[4] == SO.LEDGER_ROW and r[3] == "joint_jump"]
    assert len(rest_desc) == setup_rep["descent_dropped_samples"] > 0
    assert len(rest_jj) > 0
    assert len(rest_desc) + len(rest_jj) == len(rest_cuts["left"]) == meant_rest_n - posted_rest_n

    # Closure cause matching on both rough and rest leaves zero NO_CAUSE pixels.
    for res_obj, cuts_rec, meant in (
        (ch["results"][0], rough_cuts, None),
        (SO.REST_LAST[0]["result"], rest_cuts, SO.REST_LAST[0]["intended"]),
    ):
        seen = {}
        for _, take, cause in RC.not_posted(res_obj, cuts_rec, intended=meant):
            for c in cause[take]:
                seen[str(c)] = seen.get(str(c), 0) + 1
        assert seen and RC.NO_CAUSE not in seen
