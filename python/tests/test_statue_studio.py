# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Statue steps in the studio (studio/statue_ops.py): the steps are in the catalogue and the generators; a finishing
step with the table as E1 gives every move its own table angle, which the simulation turns and RAPID posts and reads
back; the same step on the UR10e with an indexed table posts a PLC request and wait per index; roughing per setup
expands; station files may name the user data cache; tapered balls and V tools cut the voxel stock."""
import math

import numpy as np
import pytest

from cable_example import EXAMPLE_CABLE, example_cable  # noqa: E402,F401

pytest.importorskip("lithocam.studio.core")

from lithocam import post, statue as S  # noqa: E402
from lithocam.sdfstock import SdfStock  # noqa: E402
from lithocam.studio import cam, catalog, process, program, statue_ops  # noqa: E402
from lithocam.studio.core import lc  # noqa: E402

from test_statue import mushroom  # noqa: E402

TOOLS_CSV = """id,name,kind,material,bond,grit,source,diameter,flute_length,shank_diameter,stickout,corner_radius,taper_angle,tip_angle,tip_diameter
R8,flat D8 (test),flat_end_mill,diamond,,,test,8,25,8,40,0,0,0,0
B6,ball D6 (test),ball_end_mill,diamond,,,test,6,18,6,40,0,0,0,0
TB1,tapered ball (test),tapered_ball_mill,diamond,,,test,4,20,4,40,0.5,5,0,0
V30,V tool (test),engraver,diamond,,,test,6,12,6,40,0,0,30,0.2
"""


def _write_stl(path, V, F):
    T = np.asarray(V, np.float32)[F]
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["v"] = T
    with open(path, "wb") as f:
        f.write(b"test".ljust(80, b" "))
        f.write(np.uint32(len(F)).tobytes())
        f.write(rec.tobytes())


@pytest.fixture()
def cell(tmp_path):
    V, F = mushroom()
    _write_stl(tmp_path / "part.stl", V, F)
    (tmp_path / "tools.csv").write_text(TOOLS_CSV)
    tools = {t.id: t for t in lc.read_tool_library(str(tmp_path / "tools.csv")).tools}
    tris = cam.load_stl(tmp_path / "part.stl")
    return tmp_path, tools, (tris, cam.trimesh(tris))


def _station(robot, work, turntable, tmp):
    return example_cable(program.Station(robot=robot, work_xyz=work, part_path=str(tmp / "part.stl"),
                           stock={"xmin": -56, "xmax": 56, "ymin": -56, "ymax": 56, "zmin": 0, "zmax": 70},
                           tool_library=str(tmp / "tools.csv"), turntable=turntable, material="marble"))


FIN = {"tool": "B6", "stepover": 8.0, "step": 4.0, "families": "contour", "facing_deg": 180.0,
       "table_radius": 60.0, "table_height": 20.0, "field_cell": 2.0, "field_max": 40.0, "feed": 1000.0,
       "rpm": 8000.0, "spins": 4, "tolerance": 0.05, "clearance": 10.0, "region": "42,54"}


def engage_measured_clean(monkeypatch):
    """For the tests that post a finishing step and are not about the engagement rule (O69): stock_guard.wrap
    reports the rule as measured and passed, so the step posts its cuts with no stone model (planned without a
    collision check). Since the review of 2026-11-30 (item 1) such a step refuses every cut; the rule has its own
    tests (test_stone_engagement). TEST SCAFFOLDING: the program code keeps the refusal. The serial path
    (LITHOCAM_WORKERS=1, the same plan bit for bit) so worker processes do not plan without the patch."""
    from lithocam.studio import stock_guard as SG
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")
    real = SG.wrap
    monkeypatch.setattr(SG, "wrap", lambda *a, **k: tuple(real(*a, **k)[:3]) + ("",))


def test_steps_are_registered():
    for k in ("statue_rough", "statue_finish5", "statue_rest", "statue_trace"):
        assert k in cam.GENERATORS and k in catalog.BY_ID and catalog.BY_ID[k].status == "done"


@pytest.mark.xfail(strict=True, reason="KNOWN GAP (H, plans/KNOWN_GAPS_0.1.0a3.md): statue_finish5 without a "
                   "collision backend uses the DLS solver (_solve_bounded), which enters the first rim cut in "
                   "wrist configuration code 7 (q5 = -2.3 deg) from HOME (code 6, q5 = +30 deg), so the entry "
                   "move is refused by the one-configuration and spindle-on rules. Even seeded in code 6, "
                   "_solve_bounded loses continuity and leaves the wrist window. Expansion refuses (fail closed); "
                   "the rules are unchanged.")
def test_e1_finishing_turns_the_table_per_move_and_posts_rapid(cell, monkeypatch):
    engage_measured_clean(monkeypatch)
    tmp, tools, part = cell
    st = _station("irb6700", [2.0, 0.0, 0.9], {"diameter": 0.12, "height": 0.02, "driven": "e1",
                                                "e1_limits_deg": [-400, 400], "e1_speed_deg_s": 30,
                                                "e1_max_step_deg": 10}, tmp)
    prog = program.Program("F", [program.Step("movej", {"joints": [0, 0, 0, 0, 30, 0]}),
                                 program.Step("setup", {"yaw": 0.0}),
                                 program.Step("statue_finish5", dict(FIN, table="e1"))])
    robot = program.load_robot("irb6700")
    ex = program.expand(st, robot, prog, tools, part)
    assert not ex.errors, ex.errors
    cut = [r for r in ex.records if r.kind == "movel" and r.data.get("cut")]
    assert len(cut) > 20
    es = np.array([r.data["e1"] for r in cut])
    assert np.ptp(es) > 200                                # the table turns with the contour
    seg = [s for s in ex.segments if s.step == 2 and s.feed.any()][0]
    assert seg.e1 is not None and np.ptp(seg.e1) > math.radians(200)
    # every cut pose, seen from the part turned to its E1, is the planned tip on the mushroom's cap rim
    W = st.work_frame()
    for r in cut:
        T = np.linalg.inv(W @ np.block([[S.rot_z(r.data["e1"]), np.zeros((3, 1))], [np.zeros((1, 3)), 1.0]])) \
            @ np.asarray(r.data["pose"])
        p = T[:3, 3] * 1000
        assert 50.0 - 0.2 < math.hypot(p[0], p[1]) < 50.0 + 0.8 and 40 < p[2] < 56   # on the rim of the cap
    text = post.write(ex.records, "rapid", allow_unknown_payload=True)
    back = post.external_axes(text, "rapid")
    want = [r.data.get("e1") for r in ex.records if r.kind in ("movej", "movel")]
    assert np.allclose(back, want, atol=1e-3)
    assert np.allclose(post.joint_targets(text, "rapid"),
                       [r.data["q"] for r in ex.records if r.kind in ("movej", "movel")], atol=1e-5)
    assert statue_ops.REPORTS["statue_finish5[e1 z 42,54]"]["passes"] > 0


IO = {"angle": {"register": 0, "type": "float"}, "request": [{"do": 4, "value": True}],
      "done": {"di": 4, "value": True}, "release": [{"do": 4, "value": False}]}


@pytest.mark.xfail(strict=True, reason="KNOWN GAP (I, plans/KNOWN_GAPS_0.1.0a3.md): indexed statue_finish5 on the "
                   "mushroom cap undercut band (region 42,54) without a collision backend hits two planner gaps: "
                   "_solve_bounded switches wrist/arm configurations (codes 5 and 7 vs HOME code 7) and winds the "
                   "wrist 306 deg with no continuous unwind path, and statue_finish5 emits non-cutting rapids "
                   "tilted up to 110.2 deg (above horizontal), refused by the tool-upright rule. Expansion "
                   "refuses (fail closed); the rules are unchanged.")
def test_indexed_table_on_the_ur10e_requests_and_waits(cell, monkeypatch):
    engage_measured_clean(monkeypatch)
    tmp, tools, part = cell
    st = _station("ur10e", [0.75, 0.0, 0.1], {"diameter": 0.12, "height": 0.02, "driven": "io", "io": IO}, tmp)
    p = {k: v for k, v in FIN.items() if k != "tool"}
    secs = statue_ops.sectors_used(part[0], tools["B6"], "statue_finish5", 90.0, **p)
    assert secs and set(secs) <= {0.0, 90.0, 180.0, 270.0}
    steps = [program.Step("movej", {"joints": [0, -90, 90, -90, -90, 0]})]
    for a in secs:
        steps += [program.Step("setup", {"yaw": a}),
                  program.Step("statue_finish5", dict(FIN, table="index", table_deg=a, sector_deg=90.0)),
                  program.Step("movej", {"joints": [0, -90, 90, -90, -90, 0]})]       # home while the table turns
    ex = program.expand(st, program.load_robot("ur10e"), program.Program("F", steps), tools, part)
    assert not ex.errors, ex.errors
    assert not any("e1" in r.data for r in ex.records if r.kind in ("movej", "movel"))
    text = post.write(ex.records, "urscript", **program.post_options("ur10e", "urscript"))
    assert text.count("set_standard_digital_out(4, True)") == len(secs)
    assert text.count("get_standard_digital_in(4)") == len(secs)
    # each index cuts only its sector: the cut tips, seen from the part, face the robot after the table turns
    for s in ex.segments:
        if s.feed.any():
            assert abs(math.degrees(s.yaw)) % 90 < 1e-6


@pytest.mark.xfail(strict=True, reason="KNOWN GAP (C, plans/KNOWN_GAPS_0.1.0a3.md, owner 2026-12-07): the IRB 6700 "
                   "tilt-90 setup (tool level) is reachable only in the other wrist configuration (code 7) than "
                   "setup 1 and HOME (code 6); code 6 needs axis 4 at 180 deg, which neither a free move (tool "
                   "above horizontal) nor the controlled unwind at the EXAMPLE unwind pose reaches. A program "
                   "runs in one arm configuration: split the job into two programs, one per configuration. The "
                   "unwind rules are unchanged.")
def test_roughing_per_setup_expands_with_the_setup_axis(cell):
    tmp, tools, part = cell
    st = _station("irb6700", [2.0, 0.0, 0.9], {"diameter": 0.12, "height": 0.02, "driven": "e1"}, tmp)
    setups = "0,0; 0,90"
    steps = [program.Step("movej", {"joints": [0, 0, 0, 0, 30, 0]})]
    for k, (tb, tl) in enumerate(statue_ops.parse_setups(setups)):
        steps += [program.Step("setup", {"yaw": tb}),
                  program.Step("statue_rough", {"tool": "R8", "setups": setups, "index": k, "stepdown": 10.0,
                                                "stepover": 6.0, "allowance": 1.0, "stock_cell": 3.0,
                                                "facing_deg": 180.0, "feed": 1000.0, "rpm": 6000.0, "spins": 4,
                                                "tolerance": 0.05,
                                                # the table disc (2026-11-16: inside it no TCP goes under its top)
                                                "table_radius": 60.0, "table_height": 20.0}),
                  program.Step("movej", {"joints": [0, 0, 0, 0, 30, 0]})]          # home between setups
    ex = program.expand(st, program.load_robot("irb6700"), program.Program("R", steps), tools, part)
    assert not ex.errors, ex.errors
    rep0, rep1 = statue_ops.REPORTS["statue_rough[0]"], statue_ops.REPORTS["statue_rough[1]"]
    assert rep0["moves"] > 0 and rep1["moves"] > 0 and rep0["gouge_mm"] == 0.0 and rep1["gouge_mm"] == 0.0
    assert rep1["leftover_after_all_setups_dm3"] < rep1["stock_dm3"]


def test_cuts_the_arm_cannot_follow_are_left_out_and_the_pass_split():
    """A cut out of reach (joints held) is never posted as a cut: the pass retracts after the last cut that follows,
    leaves the unreached cuts out and re-enters at the next one with an approach, an entry and a plunge."""
    robot = program.load_robot("irb6700")
    st = program.Station(robot="irb6700", work_xyz=[2.0, 0.0, 0.9])
    W = st.work_frame()
    ang = np.radians(np.linspace(150, 210, 12))
    tips = [np.array([50 * math.cos(a), 50 * math.sin(a), 50.0]) for a in ang]
    ax = np.array([0.0, 0.0, 1.0])
    moves = [("rapid", tips[0] + 15 * ax, ax, {"e1": 0.0}), ("rapid", tips[0] + 2 * ax, ax, {"e1": 0.0}),
             ("plunge", tips[0], ax, {"e1": 0.0})] + [("feed", t, ax, {"e1": 0.0}) for t in tips[1:]] + \
        [("rapid", tips[-1] + 15 * ax, ax, {"e1": 0.0})]
    spins = [k * math.pi / 2 for k in range(4)]
    q0 = np.radians([0, 0, 0, 0, 30, 0])
    qs, oks, ch, _, e = statue_ops.solve_e1_moves(robot, None, W, np.eye(4), moves, q0, spins,
                                                  np.zeros(len(moves)), 0.0)
    assert all(oks)
    qs = [np.asarray(v, float) for v in qs]
    for k in (6, 7):                                       # two cuts out of reach: the solver held the joints
        qs[k], oks[k] = qs[5].copy(), False
    mv, q2, ok2, ch2, e2, rep = statue_ops.split_unfollowed(robot, None, W, np.eye(4), 0.0, moves, qs, list(oks),
                                                            list(ch), np.zeros(len(moves)), math.radians(10.0))
    kinds = [m[0] for m in mv]
    assert rep["reach_dropped_points"] == 2 and rep["reach_splits"] == 1 and rep["reach_reentries"] == 1
    assert all(o for m, o in zip(mv, ok2) if m[0] in statue_ops.CUT_KINDS)      # every posted cut is reached
    k = kinds.index("rapid", 3)                            # the retract after the last cut that follows
    assert kinds[k:k + 4] == ["rapid", "rapid", "rapid", "plunge"]
    assert not ok2[k + 1]                                  # the approach is left to the link planner
    assert np.linalg.norm(mv[k][1] - tips[3]) == pytest.approx(15.0)
    assert np.allclose(mv[k + 3][1], tips[6])              # re-entry at the next cut reached
    assert len(mv) == len(moves) - 2 + 3
    # a joint step over the limit between two reached cuts: the cut between them is sampled finer, not split
    qs2, oks2, ch3, _, _ = statue_ops.solve_e1_moves(robot, None, W, np.eye(4), moves, q0, spins,
                                                     np.zeros(len(moves)), 0.0)
    steps = [float(np.max(np.abs(np.asarray(b) - np.asarray(a)))) for a, b in zip(qs2[3:-2], qs2[4:-1])]
    lim = 0.6 * max(steps)                                 # the largest step between cuts is over the limit
    mv, q2, ok2, ch2, e2, rep = statue_ops.split_unfollowed(robot, None, W, np.eye(4), 0.0, moves,
                                                            [np.asarray(v, float) for v in qs2], list(oks2),
                                                            list(ch3), np.zeros(len(moves)), lim)
    assert rep["reach_subdivided"] > 0 and rep["reach_splits"] == 0
    cut = [np.asarray(q) for m, q in zip(mv, q2) if m[0] in statue_ops.CUT_KINDS]
    assert max(float(np.max(np.abs(b - a))) for a, b in zip(cut[:-1], cut[1:])) < lim


def test_station_paths_may_name_the_data_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("LITHOCAM_DATA", str(tmp_path))
    st = program.Station(robot="ur10e", part_path="${LITHOCAM_DATA}/si/part.stl")
    f = tmp_path / "s.lcs.json"
    f.write_text(st.to_json())
    from pathlib import Path
    assert Path(program.Station.load(f).part_path) == tmp_path / "si" / "part.stl"


def test_tapered_ball_and_v_tool_cut_the_voxel_stock(cell):
    _, tools, _ = cell
    for tid, width_max in (("TB1", 4.0), ("V30", 6.0)):
        m = process.tool_model(tools[tid])
        assert m["kind"] == "cone"
        st = SdfStock.from_box([0, 0, 0], [40, 20, 20], 0.5)
        v0 = st.volume()
        P0, P1 = np.eye(4), np.eye(4)
        P0[:3, :3] = P1[:3, :3] = np.diag([1.0, -1.0, -1.0])          # tool z down: the axis points up
        P0[:3, 3], P1[:3, 3] = [5, 10, 18], [35, 10, 18]               # 2 mm deep along x
        removed = process.cut_step(st, m, P0, P1)
        assert removed > 0 and abs((v0 - st.volume()) - removed) < 1e-6 * v0 + 1.0
        # the groove's width at the top follows the tool: a narrower groove for the 5 degree taper than the V
        sec = st.section(0, 20.0)                                      # (y, z) image at x = 20
        ys = st.origin[1] + st.cell * np.arange(sec.shape[0])
        top_row = sec[:, int(round((19.4 - st.origin[2]) / st.cell))][(ys > 0.5) & (ys < 19.5)]
        width = (~top_row).sum() * st.cell
        assert 0.5 <= width <= width_max + 1.0
