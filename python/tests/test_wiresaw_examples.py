# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Regression tests for the hypar_block and twisted_column wire-saw examples (robot Studio stations and 5-axis gantry).

Checks:
  1. Every Studio wire-saw example in examples/studio/ opens with cable_allowance empty, plans with 0 errors and 0
     unreachable/colliding samples under Tesseract, matches its stored cut and wireplan group counts, refuses a
     machine post while cable_allowance is empty, and posts SIMULATION ONLY with full joint and Cartesian read-back
     passing, with no link of the plan stopped at a planning deadline (no wall clock in the tests: cross-check 3).
     Skips cleanly when tesseract_robotics is not installed.
  2. Both 5-axis gantry examples (examples/wiresaw_hypar_column_gantry.py on example_gantry_xyuvc.json) plan with 0
     errors on their feasible sweeps, match their stored group and cut counts, read back G-code within the 0.002 mm
     chain tolerance (approach and retract planned as checked rapid moves; no wall clock), and record the expected
     machine-limit refusals on out-of-envelope faces without loosening the machine file.
  3. Generated documentation folders under docs/examples/ hold README.md, overview.png, and multi-frame cut.gif.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples"
STUDIO_EXAMPLES = EXAMPLES / "studio"
DATA = EXAMPLES / "data" / "wire_pipeline"
DOCS_EXAMPLES = REPO / "docs" / "examples"

if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))

from lithocam import endeffector as E, load_diagram as LD  # noqa: E402
from lithocam.studio import api, program  # noqa: E402
from lithocam.wirepath import load_ruled_json, rot_z  # noqa: E402
from lithocam.wireplan.groups import GroupRules, adjacency_from_json, group_faces  # noqa: E402
import wiresaw_hypar_column_gantry as gmod  # noqa: E402

ROBOT_STORED = {
    "wire_hypar_kr120.lcs.json": {
        "part": "hypar_block",
        "robot": "kr120",
        "ee_id": "bow_saw_truss_kr120",
        "mass_str": "81.96",
        "groups": 2,
        "cuts": 1,
        "dialect": "krl",
    },
    "wire_hypar_kr120_v3.lcs.json": {
        "part": "hypar_block",
        "robot": "kr120",
        "ee_id": "bow_saw_truss_v3",
        "mass_str": "98.11",
        "groups": 2,
        "cuts": 1,
        "dialect": "krl",
    },
    "wire_hypar_irb6700.lcs.json": {
        "part": "hypar_block",
        "robot": "irb6700",
        "ee_id": "bow_saw_truss_v3",
        "mass_str": "98.11",
        "groups": 2,
        "cuts": 1,
        "dialect": "rapid",
    },
    "wire_twisted_column_kr120.lcs.json": {
        "part": "twisted_column",
        "robot": "kr120",
        "ee_id": "bow_saw_truss_kr120",
        "mass_str": "81.96",
        "groups": 3,
        "cuts": 5,
        "dialect": "krl",
    },
    "wire_twisted_column_kr120_v3.lcs.json": {
        "part": "twisted_column",
        "robot": "kr120",
        "ee_id": "bow_saw_truss_v3",
        "mass_str": "98.11",
        "groups": 3,
        "cuts": 5,
        "dialect": "krl",
    },
    "wire_twisted_column_irb6700.lcs.json": {
        "part": "twisted_column",
        "robot": "irb6700",
        "ee_id": "bow_saw_truss_v3",
        "mass_str": "98.11",
        "groups": 3,
        "cuts": 5,
        "dialect": "rapid",
    },
}

GANTRY_STORED = {
    "hypar_block": {"groups": 2, "cuts": 1, "rows": 11, "table_deg": 0.0, "tol_mm": 0.002},
    "twisted_column": {"groups": 3, "cuts": 1, "rows": 7, "table_deg": 150.0, "tol_mm": 0.002},
}


# the gantry machines of the twisted column: the EXAMPLE 20 deg machine refuses the twisted faces, the EXAMPLE 35 deg
# machine (example_gantry_xyuvc_wide.json, an example machine, not a product) cuts them
WIDE_FACES = (0, 1, 2, 3, 5)


def _assert_gantry_park_and_retract(nc_text: str, min_safe_height_mm: float):
    """Verify gantry G-code starts/ends at a level untwisted park (X == U, Y == V) and retracts straight up after M5."""
    import re

    def words(line: str):
        return {m.group(1): float(m.group(2)) for m in re.finditer(r"([A-Z])(-?\d+(?:\.\d+)?)", line)}

    g0_blocks = [words(ln) for ln in nc_text.splitlines()
                 if re.search(r"\bG0\b", ln) and all(k in ln for k in ("X", "Y", "U", "V"))]
    assert len(g0_blocks) >= 3, nc_text
    for end_blk in (g0_blocks[0], g0_blocks[-1]):
        assert abs(end_blk["X"] - end_blk["U"]) < 1e-3, end_blk
        assert abs(end_blk["Y"] - end_blk["V"]) < 1e-3, end_blk
        assert end_blk["Y"] >= min_safe_height_mm, end_blk
    lines = nc_text.splitlines()
    m5_idx = max(i for i, ln in enumerate(lines) if re.search(r"\bM5\b", ln))
    post_m5_g0 = [words(ln) for ln in lines[m5_idx + 1:]
                  if re.search(r"\bG0\b", ln) and "Y" in ln and "V" in ln]
    assert len(post_m5_g0) >= 2
    assert post_m5_g0[0]["Y"] >= min_safe_height_mm and post_m5_g0[0]["V"] >= min_safe_height_mm


@pytest.mark.parametrize("station_name", list(ROBOT_STORED))
def test_robot_wiresaw_studio_example_plans_and_reads_back(station_name: str):
    pytest.importorskip("tesseract_robotics")
    spec = ROBOT_STORED[station_name]
    st_path = STUDIO_EXAMPLES / station_name
    assert st_path.is_file(), f"missing studio example {st_path}"

    # Group count from B-rep adjacency matches stored summary:
    rep = load_ruled_json(str(DATA / "{}_ruled.json".format(spec["part"])))
    adj = adjacency_from_json(DATA / "{}_adjacency.json".format(spec["part"]))
    gr = group_faces(rep, adj, GroupRules(angle_tol_deg=1.0, dist_tol=0.05, extend=0.0))
    assert len(gr.groups) == spec["groups"]

    # Station opens with empty cable allowance and mounted truss bow passing the 10% robot load check:
    sess = api.Session.open(st_path)
    assert sess.station.robot == spec["robot"]
    assert sess.station.cable_allowance is None
    ee = E.load(sess.station.end_effector)
    assert ee.id == spec["ee_id"]
    verdict = LD.check_end_effector(ee, spec["robot"], margin=0.0)
    assert verdict.ok, verdict.refusals
    if spec["robot"] == "kr120" and spec["ee_id"] == "bow_saw_truss_v3":
        # the v3 bow on the KR120: passes with the lighter-curve rule, a thin margin, inertia not checked
        assert verdict.diagram_allowed_kg == 100.0 and 0.015 < verdict.min_margin < 0.025
        assert any("KUKA Load" in w for w in verdict.warnings)
    # the station states the wire clearance (EXAMPLE) and the lead/retract distances: no hidden values
    assert sess.station.body_clearance == {"wire": 25.0}
    wsteps = [st for st in sess.station.programs[0].steps if st.kind == "wire_ruled"]
    assert wsteps and all(st.params.get("lead_clearance_mm") and st.params.get("retract_mm") for st in wsteps)

    res = sess.simulate("WireCut", collisions=True)
    # no wall clock (it can flake under load, cross-check 3, finding 5): no link of the plan depends on the clock,
    # so no sampled-planner tree stopped at its deadline (a plan that did would change with the machine's speed)
    t3 = res.expansion.stats["tier3"]
    assert t3["extends_at_deadline"] == [] and t3["extends_swept_at_deadline"] == [], (station_name, t3)
    assert res.ok and not res.errors, (station_name, res.errors)
    assert res.expansion.unreachable == 0, (station_name, res.messages)
    assert res.expansion.collisions is True

    cut_segs = [sg for sg in res.expansion.segments if sg.feed.any()]
    assert len(cut_segs) == spec["cuts"]

    # Park pose is untwisted (J1 = 0, J4 = 0, J6 = 0, gentle forward J5), every cut begins and ends with non-cutting
    # linear approach/retract moves (wire motor off), and the diamond wire clears Station.stock on all non-cutting legs:
    park_deg = sess.station.targets[0]["joints"]
    assert park_deg[0] == 0.0 and park_deg[3] == 0.0 and park_deg[5] == 0.0
    assert 20.0 <= park_deg[4] <= 60.0
    for home_sg in (res.expansion.segments[0], res.expansion.segments[-1]):
        q_end_deg = np.degrees(home_sg.q[-1])
        assert abs(q_end_deg[3]) < 1e-4 and abs(q_end_deg[5]) < 1e-4
    for sg in cut_segs:
        assert not bool(sg.feed[0]) and not bool(sg.feed[-1]), sg.label
    noncut_movels = [rc for rc in res.expansion.records if rc.kind == "movel" and not rc.data.get("cut")]
    assert len(noncut_movels) >= 2 * spec["cuts"]
    recs = res.expansion.records
    last_cut_i = max(i for i, rc in enumerate(recs) if rc.kind == "movel" and rc.data.get("cut"))
    after_cut = recs[last_cut_i + 1:]
    wire_off_i = next(i for i, rc in enumerate(after_cut) if rc.kind == "wire" and rc.data.get("on") is False)
    retract_i = next(i for i, rc in enumerate(after_cut) if rc.kind == "movel" and not rc.data.get("cut"))
    assert wire_off_i < retract_i
    # the wire (non-cutting moves) and every bow body (all moves) keep the station's wire clearance at every posted
    # sample, in the part frame at each sample's own table angle (studio.wire_guard; the plan proved the moves between)
    from lithocam.studio.wire_guard import clearance_report
    wtool = sess._tool_map()[wsteps[0].params["tool"]]
    assert float(wtool.diameter) > 0.0
    rep = clearance_report(sess.station, sess.robot, res.expansion, float(wtool.diameter) / 2.0)
    assert rep["bow_cut_mm"] is not None and rep["wire_noncut_mm"] is not None, (station_name, rep)
    assert rep["least_mm"] >= 25.0, (station_name, rep)
    # every fixed-table turn of the plan, sampled every 0.5 deg with the arm at the joints it waits at: the wire and
    # every bow body keep the 25 mm clearance (exact reference gaps) and Tesseract finds no contact (wiresaw fixes 4:
    # the independent proof that the face guards may forget held joints at a deferred turn)
    turns = table_turn_gaps(sess, res.expansion)
    if "twisted_column" in station_name:
        assert len(turns) >= 3, (station_name, turns)
    for t in turns:
        assert t["min_gap_mm"] >= 25.0 and t["tesseract_hits"] == 0, (station_name, t)

    # Machine post must be refused while cable_allowance is empty; simulation-only post must pass read-back:
    with pytest.raises(api.ApiError, match="cable allowance"):
        sess.post("WireCut", spec["dialect"], result=res)
    code = sess.post("WireCut", spec["dialect"], result=res, cable_sim_only=True)
    assert "SIMULATION ONLY - NOT FOR MACHINING" in code
    assert spec["mass_str"] in code
    assert sess.last_post.readback and all("PASS" in ln for ln in sess.last_post.readback)
    _assert_readme_readback_pass(sess.last_post.readback)


def table_turn_gaps(sess, ex, step_deg: float = 0.5, min_turn_deg: float = 1.0):
    """Every table turn of a planned program (consecutive samples whose table angle differs by min_turn_deg or more:
    the table record sits between them, the arm waits at the first) sampled every step_deg with the arm at those
    joints: per turn the least wire and bow gap to the stock box (studio.wire_guard exact reference: exact segment and
    point distances, a lower bound for boxes) and the Tesseract contacts of the cell (the wire tool mode, the part
    placed at each angle). Independent of the planner's held-turn memory.
    Wiresaw fixes 5, finding 4: the cell is the station's full scene (cellscene.prepare: turntable, floor, fixtures;
    no static error), and the turns are the posted program's: every Rec("table") that turns the table, from the angle
    before it, with the arm at the joints of the motion record before it. Those turns must be the segments' turns
    (same angles, same held joints), and they are the ones sampled."""
    import math
    from lithocam import cellscene
    from lithocam.studio.planner import make_backend
    from lithocam.studio.wire_guard import WireStockGuard, body_primitives
    st, robot = sess.station, sess.robot
    ee = program._wire_ee(st)
    ga, gb = ee.wire_line()
    wtid = next(s.params.get("tool") for p in st.programs for s in p.steps if s.kind == "wire_ruled")
    wr = float(sess._tool_map()[wtid].diameter) / 2.0

    class _Free:
        checks_collision = False
    g = WireStockGuard(_Free(), robot, st.work_frame(), st.stock, ga, gb, wr, body_primitives(ee), [0.0], None,
                       check_wire=True)
    be = make_backend(st, program.CELLS)
    if getattr(be, "cell", None) is not None:
        serr, _ = cellscene.prepare(be, st)             # the turntable, the floor and the fixtures of the station
        assert serr == [], serr
    if hasattr(be, "set_tool_mode"):
        be.set_tool_mode("wire")
    if hasattr(getattr(be, "cell", None), "set_wire_diameter"):
        be.cell.set_wire_diameter(2.0 * wr / 1000.0)
    Q, E, L = [], [], []
    for sg in ex.segments:
        q = np.asarray(sg.q, float).reshape(-1, robot.dof)
        if len(q):
            Q.append(q)
            E.append(np.asarray(sg.e1, float) if sg.e1 is not None and len(sg.e1) == len(q) else
                     np.full(len(q), float(sg.yaw)))
            L += [sg.label] * len(q)
    Q, E = np.vstack(Q), np.concatenate(E)
    seg_turns = [k for k in range(len(Q) - 1) if abs(float(E[k + 1]) - float(E[k])) >= math.radians(min_turn_deg)]
    # the posted turns: each table record that turns the table, the arm at the motion record before it
    rec_turns, deg_now, q_now = [], 0.0, None
    for rc in ex.records:
        if rc.kind in ("movej", "movel"):
            q_now = np.asarray(rc.data["q"], float)
        elif rc.kind == "table":
            deg = float(rc.data["deg"])
            if abs(deg - deg_now) >= min_turn_deg:
                assert q_now is not None, "a table turn before any motion record"
                rec_turns.append((math.radians(deg_now), math.radians(deg), q_now))
            deg_now = deg
    assert len(rec_turns) == len(seg_turns), (len(rec_turns), len(seg_turns))
    for (ra, rb, rq), k in zip(rec_turns, seg_turns):
        assert abs(ra - float(E[k])) < 1e-9 and abs(rb - float(E[k + 1])) < 1e-9, (k, ra, rb, E[k], E[k + 1])
        assert float(np.max(np.abs(rq - Q[k]))) < 1e-9, (k, rq, Q[k])
    work = st.work_frame()
    tcp = np.array(robot.tcp_offset, float)
    robot.tcp_offset = np.eye(4)
    rows = []
    try:
        for (ea, eb, qh), k in zip(rec_turns, seg_turns):
            es = np.linspace(ea, eb, int(math.ceil(abs(eb - ea) / math.radians(step_deg))) + 1)
            held = np.repeat(qh[None], len(es), axis=0)
            parts = g.gaps_parts(*g.part_poses(held, es))
            hits = 0
            for e in es:
                if getattr(be, "table_axis", False):
                    hits += bool(be.in_collision(qh, float(e)))
                else:
                    be.place_part(work, float(e))
                    hits += bool(be.in_collision(qh))
            rows.append({"sample": k, "into": L[k + 1], "from_deg": round(math.degrees(ea), 2),
                         "to_deg": round(math.degrees(eb), 2), "angles": len(es),
                         "wire_mm": round(float(parts["wire"].min()), 2), "bow_mm": round(float(parts["bow"].min()), 2),
                         "min_gap_mm": round(float(min(parts["wire"].min(), parts["bow"].min())), 2),
                         "tesseract_hits": int(hits)})
    finally:
        robot.tcp_offset = tcp
    return rows


def _assert_readme_readback_pass(lines):
    """The README's read-back verdict (render_wiresaw_examples.readback_text) of a real passing read-back is PASS
    (wiresaw fixes 4: the round-3 parser read the gantry's PASS line as FAILED). Needs PySide6 to import."""
    try:
        import PySide6.QtGui  # noqa: F401
    except ImportError:
        return
    import render_wiresaw_examples as R
    assert R.readback_text(list(lines)) == "PASS", lines


def test_gantry_hypar_block_plans_and_reads_back_within_tolerance(tmp_path):
    pytest.importorskip("manifold3d")
    spec = GANTRY_STORED["hypar_block"]
    out = gmod.run_hypar_gantry(tmp_path)
    gp = out["plan"]
    # no wall clock here (it flaked at 401 s with one worker, cross-check finding 7): the approach and the retract
    # are planned as checked rapid moves, each with its posted blocks
    assert len(gp.transits) >= 2 and all(len(t.blocks) > 0 for t in gp.transits), gp.transits
    rb = out["readback"]
    doc = out["summary"]
    assert gp.ok and not gp.refusals
    assert doc["wireplan_group_count"] == spec["groups"]
    assert doc["planned_cut_count"] == spec["cuts"]
    assert len(gp.sweeps[0].rows) == spec["rows"]
    assert gp.sweeps[0].table_deg == spec["table_deg"]
    assert rb.ok and "PASS" in rb.lines[-1]
    _assert_readme_readback_pass(rb.lines)
    assert rb.max_error <= rb.tolerance and rb.tolerance == spec["tol_mm"]
    assert (tmp_path / "hypar_block_gantry_1.nc").is_file()
    _assert_gantry_park_and_retract(out["gcode"][0], min_safe_height_mm=560.0 + 250.0 + 200.0)
    assert len(doc["refused_other_faces"]) == 4
    assert all(r["code"] == "wire_tilt_limit" for r in doc["refused_other_faces"])


def test_gantry_twisted_column_plans_top_and_records_twisted_side_refusals(tmp_path):
    pytest.importorskip("manifold3d")
    spec = GANTRY_STORED["twisted_column"]
    out = gmod.run_twisted_column_gantry(tmp_path)
    gp = out["plan"]
    # no wall clock (cross-check 3, finding 5): the approach and the retract are planned as checked rapid moves, each
    # with its posted blocks
    assert len(gp.transits) >= 2 and all(len(t.blocks) > 0 for t in gp.transits), gp.transits
    rb = out["readback"]
    doc = out["summary"]
    assert gp.ok and not gp.refusals
    assert doc["wireplan_group_count"] == spec["groups"]
    assert doc["planned_cut_count"] == spec["cuts"]
    assert len(gp.sweeps[0].rows) == spec["rows"]
    assert gp.sweeps[0].table_deg == spec["table_deg"]
    assert rb.ok and "PASS" in rb.lines[-1]
    _assert_readme_readback_pass(rb.lines)
    assert rb.max_error <= rb.tolerance and rb.tolerance == spec["tol_mm"]
    assert (tmp_path / "twisted_column_top_gantry_1.nc").is_file()
    _assert_gantry_park_and_retract(out["gcode"][0], min_safe_height_mm=940.0 + 200.0)

    # Every 30 deg twisted side face (0..3) is refused upright (wire_yaw_limit) and horizontal (wire_tilt_limit):
    by_pose = {(r["face"], r["placement"]): r["code"] for r in doc["refused_twisted_faces"]}
    for fi in (0, 1, 2, 3):
        assert by_pose[(fi, "upright_on_table")] == "wire_yaw_limit"
        assert by_pose[(fi, "horizontal_along_rail")] == "wire_tilt_limit"


def test_gantry_twisted_column_cuts_on_the_wide_example_machine(tmp_path):
    """Owner fix 2: the 20 deg machine file is unchanged (and keeps refusing the twisted faces, test above); the second
    EXAMPLE machine (35 deg, not a product) cuts them. Faces 0 (a lying setup) and 5 (upright) here; the renderer
    plans all five setups (docs/examples/wire_twisted_column_gantry)."""
    pytest.importorskip("manifold3d")
    import json
    narrow = json.loads((EXAMPLES / "wiresaw_machines" / "example_gantry_xyuvc.json").read_text(encoding="utf-8"))
    wide = json.loads((EXAMPLES / "wiresaw_machines" / "example_gantry_xyuvc_wide.json").read_text(encoding="utf-8"))
    assert narrow["max_wire_tilt_deg"] == 20.0 and narrow["carriage_spacing"] == 4000.0
    assert wide["max_wire_tilt_deg"] == 35.0 and "not a product" in wide["notes"].lower()
    assert all(str(v).startswith("EXAMPLE") for v in wide["sources"].values())
    out = gmod.run_twisted_column_gantry_wide(tmp_path, faces=(0, 5))
    doc = out["summary"]
    assert doc["planned_faces"] == [0, 5]
    assert len(out["plans"]) == len(out["readbacks"]) == 2
    for gp, rb in zip(out["plans"], out["readbacks"]):
        assert gp.ok and not gp.refusals
        # no wall clock (cross-check 3, finding 5): each setup's approach and retract are checked rapid moves
        assert len(gp.transits) >= 2 and all(len(t.blocks) > 0 for t in gp.transits), gp.transits
        assert rb.ok and "PASS" in rb.lines[-1] and rb.max_error <= rb.tolerance == 0.002
        _assert_readme_readback_pass(rb.lines)
    side = doc["setups"][0]["metrics"]
    assert 20.0 < side["max_tilt_deg"] <= 35.0                 # beyond the 20 deg machine, inside the wide one


def test_readme_verdicts_are_computed_from_a_failing_result():
    """Cross-check finding 7: the README text of a failing result says so (REFUSED, UNDER THE SETTING, FAILED), the
    park line reads J4 and J6 from the pose, the bow's source is not cut short, the gantry sweep's refusals are
    counted."""
    pytest.importorskip("PySide6.QtGui")
    import types
    import render_wiresaw_examples as R
    bad = types.SimpleNamespace(ok=False, refusals=["KUKA KR 120 R2500 pro: payload 115.00 kg exceeds"])
    assert R.verdict_text(bad).startswith("REFUSED (KUKA KR 120") and R.verdict_text(
        types.SimpleNamespace(ok=True, refusals=[])) == "PASS"
    clr = {"least_mm": 24.92, "wire_noncut_mm": 24.92, "bow_noncut_mm": 80.0, "bow_cut_mm": 60.0}
    line = R.clearance_line(25.0, clr, True)
    assert ": UNDER THE SETTING: least `24.92 mm`" in line and "PASS" not in line
    # cross-check 3, finding 5: the swept proof is claimed only on a PASS
    for setting, c_, ok_ in ((25.0, clr, True), (25.0, dict(clr, least_mm=30.0), False), (None, clr, True),
                             (25.0, dict(clr, least_mm=None), True)):
        bad_line = R.clearance_line(setting, c_, ok_)
        assert "is proven" not in bad_line and "not proven at the setting" in bad_line, bad_line
    good = R.clearance_line(25.0, dict(clr, least_mm=30.0), True)
    assert ": PASS: least `30.0 mm`" in good and "is proven at or above the setting" in good
    assert "FAILED" in R.collision_line(True, 0, 2) and "PASS" not in R.collision_line(True, 0, 2)
    assert R.readback_text(["FAIL: BYPASS"]) == "FAILED" and R.readback_text(["joint targets: PASSED"]) == "FAILED"
    assert R.readback_text(["joint targets: PASS (12 motions)", "E1: PASS (4 values)",
                            "Cartesian targets: PASS (9 checked against the plan and forward kinematics)"]) == "PASS"
    # the README's load lines from failing verdicts (render_robot_example builds them with these functions)
    over = LD.check_load("kr120", 130.0, [0.0, 0.0, 100.0])
    nan_ = LD.check_load("kr120", 115.0, [0.0, 0.0, float("nan")])
    fine = LD.check_load("kr120", 60.0, [0.0, 0.0, 100.0])
    assert not over.ok and not nan_.ok and fine.ok
    for v_bad in (over, nan_):
        lt = R.load_text(v_bad, fine, "kr120")
        assert "direct REFUSED (" in lt and "direct PASS" not in lt and "changer PASS" in lt, lt
        lt2 = R.load_text(fine, v_bad, "irb6700")
        assert "direct PASS" in lt2 and "changer REFUSED (" in lt2, lt2
        ob = R.other_bow_load_text("bow_saw_truss_v3", v_bad)
        assert "direct REFUSED (" in ob and "PASS" not in ob, ob
    assert "`none`" in R.load_text(nan_, fine, "kr120")                 # no number is filled in for a refusal
    assert "+/-5 % reading uncertainty" in R.load_text(fine, fine, "kr120")
    assert R.clearance_verdict(25.0, 30.0, False).startswith("NOT PROVEN")
    assert R.clearance_verdict(None, 30.0, True).startswith("NO SETTING")
    assert R.clearance_verdict(25.0, None, True) == "NOT MEASURED"
    assert R.clearance_verdict(25.0, 25.0, True) == "PASS"
    assert "FAILED (`3` samples" in R.collision_line(False, 3, 1) and "PASS" in R.collision_line(True, 0, 0)
    assert R.collision_line(True, 2, 0).startswith("- Collision checks") and "FAILED" in R.collision_line(True, 2, 0)
    tw = R.park_line([0.0, -130.0, 80.0, 10.0, 50.0, -5.0])
    assert "TWISTED dress pack" in tw and "`J4 = 10 deg, J6 = -5 deg`" in tw and "untwisted" not in tw
    assert "untwisted dress pack (`J4 = 0 deg, J6 = 0 deg`)" in R.park_line([0.0, -130.0, 80.0, 0.0, 50.0, 0.0])
    assert R.readback_text(["motion 1 PASS", "motion 2 FAILED"]) == "FAILED" and R.readback_text([]) == "FAILED"
    v3 = E.load(E.LIBRARY / "bow_saw_truss_v3.json")
    src = str(v3.data.get("source", ""))
    assert len(src) > 120 and R.ee_source_text(v3) == src
    ref = types.SimpleNamespace(code="wire_tilt_limit", reason="tilt 28.4 deg > 20 deg")
    g_bad = R.gantry_sweep_text("The top cut (face 5)", [ref])
    assert "is REFUSED (`1` refusals: wire_tilt_limit (tilt 28.4 deg > 20 deg))" in g_bad and "passes" not in g_bad
    assert R.gantry_sweep_text("The top cut (face 5)", []) == "The top cut (face 5) passes every check (`0` refusals)."


def test_readback_is_parsed_strictly_and_the_robot_readme_writes_only_computed_verdicts():
    """Wiresaw fixes 4, finding 5 (audit of round 3): readback_text(["joint targets: PASS (FAIL)"]) was PASS, and a
    hard-coded "PASS" in render_robot_example survived (only the helpers were tested). Now any FAIL anywhere, and any
    line that is not a whole pass line, is FAILED; render_robot_example holds no verdict word and takes every verdict
    line from robot_readme_verdicts, which says REFUSED, UNDER THE SETTING and FAILED for a failing result."""
    pytest.importorskip("PySide6.QtGui")
    import ast
    import inspect
    import re
    import textwrap
    import render_wiresaw_examples as R
    robot_ok = ["joint targets: PASS (12 motions)", "E1: PASS (4 values)",
                "Cartesian targets: PASS (9 checked against the plan and forward kinematics)"]
    gantry_ok = ["PASS every block is the plan's; 31 motion blocks; 9 rows of 1 sweeps read back through the chain: "
                 "wire ends within 0.000412 mm of the plan and 0.000391 mm of the planned rulings (tolerance 0.002 mm)"]
    assert R.readback_text(robot_ok) == "PASS" and R.readback_text(robot_ok[:1]) == "PASS"
    assert R.readback_text(gantry_ok) == "PASS"
    for lines in (["joint targets: PASS (FAIL)"], robot_ok + ["E1: FAILED (2 values)"], robot_ok + ["fail"],
                  ["joint targets: PASS (12 motions, 1 failure)"], ["joint targets: PASS"],
                  ["joint targets: PASS (12 motions) and more"], ["other check: PASS (3)"], ["PASS"], [""], [],
                  None, ["joint targets: pass (12 motions)"], ["FAIL " + gantry_ok[0][5:]], gantry_ok + ["FAIL x"],
                  [gantry_ok[0].replace(" (tolerance 0.002 mm)", "")], ["joint targets: PASS (12 motions)\nFAIL"]):
        assert R.readback_text(lines) == "FAILED", lines
    # render_robot_example writes no verdict word of its own and builds its verdict lines with robot_readme_verdicts
    tree = ast.parse(textwrap.dedent(inspect.getsource(R.render_robot_example)))
    words = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
             and re.search(r"\b(PASS|PASSED|FAIL|FAILED|REFUSED)\b", n.value)]
    assert words == [], words
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "robot_readme_verdicts" in called
    template = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                    and n.value.startswith("# {title}"))
    over = LD.check_load("kr120", 130.0, [0.0, 0.0, 100.0])
    fine = LD.check_load("kr120", 60.0, [0.0, 0.0, 100.0])
    clr = {"least_mm": 24.92, "wire_noncut_mm": 24.92, "bow_noncut_mm": 80.0, "bow_cut_mm": 60.0}
    bad = R.robot_readme_verdicts(over, over, "kr120", ("bow_saw_truss_v3", over), clr, 25.0, False, 3, 1,
                                  ["joint targets: PASS (FAIL)"])
    assert set(bad) == {"load_line", "extra_load_note", "clear_line", "coll_line", "readback"}
    assert set(bad) <= set(re.findall(r"{(\w+)", template))           # every verdict line has its place in the README
    assert "direct REFUSED (" in bad["load_line"] and "PASS" not in bad["load_line"], bad["load_line"]
    for k in ("extra_load_note", "clear_line", "coll_line"):
        assert "PASS" not in bad[k], (k, bad[k])
    assert bad["readback"].startswith("FAILED: ") and "UNDER THE SETTING" in bad["clear_line"]
    good = R.robot_readme_verdicts(fine, fine, "kr120", ("bow_saw_truss_v3", fine), dict(clr, least_mm=30.0), 25.0,
                                   True, 0, 0, robot_ok)
    assert "direct PASS" in good["load_line"] and "direct PASS" in good["extra_load_note"]
    assert good["readback"] == "PASS: " + "; ".join(robot_ok) and ": PASS: least `30.0 mm`" in good["clear_line"]
    assert R.robot_readme_verdicts(fine, fine, "irb6700", None, clr, 25.0, True, 0, 0, robot_ok)[
        "extra_load_note"] == ""


def test_a_readback_pass_line_needs_a_positive_count_of_checked_items():
    """Wiresaw fixes 5, finding 5 (audit of round 4): READBACK_PASS took "joint targets: PASS ()" and "0 motions" as a
    pass. A pass line checked something: its count is 1 or more (robot checks and the gantry's blocks, rows, sweeps)."""
    pytest.importorskip("PySide6.QtGui")
    import render_wiresaw_examples as R
    gantry = ("PASS every block is the plan's; {} motion blocks; {} rows of {} sweeps read back through the chain: "
              "wire ends within 0.000412 mm of the plan and 0.000391 mm of the planned rulings (tolerance 0.002 mm)")
    good = ["joint targets: PASS (1 motions)", "E1: PASS (4 values)", "Cartesian targets: PASS (10 checked against "
            "the plan and forward kinematics)", gantry.format(31, 9, 1), gantry.format(1, 1, 1)]
    for ln in good:                                                                     # controls
        assert R.readback_text([ln]) == "PASS", ln
    for lines in (["joint targets: PASS ()"], ["joint targets: PASS (0 motions)"], ["joint targets: PASS (00 motions)"],
                  ["joint targets: PASS (012 motions)"], ["E1: PASS (0 values)"], ["E1: PASS ( values)"],
                  ["Cartesian targets: PASS (0 checked against the plan and forward kinematics)"],
                  ["joint targets: PASS (motions)"], ["joint targets: PASS (-3 motions)"],
                  [gantry.format(0, 9, 1)], [gantry.format(31, 0, 1)], [gantry.format(31, 9, 0)],
                  [gantry.format(0, 0, 0)], good[:3] + ["E1: PASS (0 values)"]):
        assert R.readback_text(lines) == "FAILED", lines


def test_a_readback_pass_line_is_the_writers_whole_grammar():
    """Wiresaw fixes 6, finding 5 (audit of round 5): "joint targets: PASS (1 bogus)" and "tolerance nan mm" were PASS.
    Each line must be the writer's whole grammar: its own noun after a positive count, plain numbers for distances, a
    tolerance above 0, nothing after. Controls: the lines program.write_checked and wiresaw_gantry.read_back write."""
    pytest.importorskip("PySide6.QtGui")
    import render_wiresaw_examples as R
    gantry = ("PASS every block is the plan's; 31 motion blocks; 9 rows of 1 sweeps read back through the chain: "
              "wire ends within {} mm of the plan and {} mm of the planned rulings (tolerance {} mm)")
    good = ["joint targets: PASS (12 motions)", "E1: PASS (4 values)",
            "Cartesian targets: PASS (10 checked against the plan and forward kinematics)",
            "Cartesian targets: PASS (10 checked against the plan and forward kinematics; 2 unreachable samples off "
            "their joints, posted with allow_unreachable)",
            "URScript grammar: PASS (every line one of lithocam's line forms)",
            "I/O: PASS (21 I/O and wait events, signal, value, order and place)",
            "motion types: PASS (linear moves posted as linear moves)",
            "link speed: PASS (joint moves timed at the link speed)",
            "link speed: PASS (joint moves at or below the link speed)",
            "arm configuration: PASS (joint targets, axis targets or quadrants of the planned joints)",
            "movep steps: PASS (every movep target 25 um or more from the previous target); rotation vectors: PASS "
            "(every pose literal <= pi)",
            "motion settings: PASS (40 motions: speed, blend or zone, acceleration and load as planned)",
            "statements: PASS (every line the writer's for the records)",
            gantry.format("0.000412", "0.000391", "0.002"), gantry.format("0", "4.12e-05", "1e-05"),
            gantry.format("1", "0.5", "2")]
    for ln in good:                                                                     # controls
        assert R.readback_text([ln]) == "PASS", ln
    bad = ["joint targets: PASS (1 bogus)", "joint targets: PASS (1 values)", "E1: PASS (4 motions)",
           "I/O: PASS (0 I/O and wait events, signal, value, order and place)",
           "motion settings: PASS (0 motions: speed, blend or zone, acceleration and load as planned)",
           "motion types: PASS (linear moves posted as linear moves) extra",
           "statements: PASS (most lines the writer's for the records)",
           "joint targets: PASS (12 motions) ", " joint targets: PASS (12 motions)", "joint targets: PASS (12 motions)x",
           "joint targets: PASS (12 motions, nan)", "joint targets: PASS (12 motions; nan)",
           "Cartesian targets: PASS (10 checked)", "Cartesian targets: PASS (10 checked against the plan and forward "
           "kinematics; 0 unreachable samples off their joints, posted with allow_unreachable)",
           "Cartesian targets: PASS (10 checked against the plan and forward kinematics; junk)",
           "E1: PASS (4 values) and more", "E1: PASS (4 values)\n",
           gantry.format("nan", "0.000391", "0.002"), gantry.format("0.000412", "inf", "0.002"),
           gantry.format("0.000412", "0.000391", "nan"), gantry.format("0.000412", "0.000391", "0"),
           gantry.format("0.000412", "0.000391", "0.000"), gantry.format("-0.1", "0.000391", "0.002"),
           gantry.format("0.000412", "0.000391", "-0.002"), gantry.format("0.000412", "0.000391", "0.002 bogus"),
           gantry.format("0.000412", "0.000391", "0.002") + " trailing",
           gantry.format("0.000412", "0.000391", "0.002").replace("wire ends", "the wire ends"),
           gantry.format("0.000412", "0.000391", "0.002").replace("rows of", "rows or")]
    for ln in bad:
        assert R.readback_text([ln]) == "FAILED", ln
        assert R.readback_text(good[:3] + [ln]) == "FAILED", ln


def test_a_readback_number_is_one_the_writer_can_print():
    """Wiresaw fixes 7, finding 5 (audit of round 6): "tolerance 1e-1000 mm" (reads as 0) and "1e+999 mm" (reads as
    inf) were PASS. Every number in a pass line reads as a finite double, and a non-zero text not as 0: the double's
    range, the writer's ("{:g}" of a float). Controls: the extremes of that range and the writer's own lines pass."""
    pytest.importorskip("PySide6.QtGui")
    import render_wiresaw_examples as R
    gantry = ("PASS every block is the plan's; {} motion blocks; 9 rows of 1 sweeps read back through the chain: "
              "wire ends within {} mm of the plan and {} mm of the planned rulings (tolerance {} mm)")
    for n, a, b, t in (("31", "0.000412", "0.000391", "0.002"), ("31", "0", "0", "1e-05"),
                       ("31", "1.79769e+308", "0", "1.79769e+308"), ("31", "4.94066e-324", "0", "4.94066e-324"),
                       ("31", "2.22507e-308", "0", "1e-300")):                    # controls
        assert R.readback_text([gantry.format(n, a, b, t)]) == "PASS", (n, a, b, t)
    for n, a, b, t in (("31", "0.000412", "0.000391", "1e-1000"), ("31", "0.000412", "0.000391", "1e+999"),
                       ("31", "1e+999", "0.000391", "0.002"), ("31", "0.000412", "1e+400", "0.002"),
                       ("31", "1e-400", "0.000391", "0.002"), ("31", "0.000412", "0.000391", "2e-324"),
                       ("31", "0.000412", "0.000391", "1.8e+308"), ("1" + "0" * 400, "0.000412", "0.000391", "0.002")):
        assert R.readback_text([gantry.format(n, a, b, t)]) == "FAILED", (n[:8], a, b, t)
    assert R.readback_text(["joint targets: PASS ({} motions)".format("9" * 400)]) == "FAILED"
    assert R.readback_text(["joint targets: PASS (12 motions)"]) == "PASS"                        # control


def test_docs_examples_media_and_readmes_are_valid():
    folders = (
        "wire_hypar_kr120",
        "wire_hypar_kr120_v3",
        "wire_twisted_column_kr120_v3",
        "wire_hypar_irb6700",
        "wire_hypar_gantry",
        "wire_twisted_column_kr120",
        "wire_twisted_column_irb6700",
        "wire_twisted_column_gantry",
    )
    for name in folders:
        d = DOCS_EXAMPLES / name
        readme = d / "README.md"
        png = d / "overview.png"
        gif = d / "cut.gif"
        assert readme.is_file() and png.is_file() and gif.is_file(), name
        txt = readme.read_text(encoding="utf-8")
        assert "EXAMPLE" in txt and "\u2014" not in txt and "\u2013" not in txt
        assert png.stat().st_size > 5_000 and gif.stat().st_size > 5_000
        assert "UNDER THE SETTING" not in txt and "FAILED" not in txt, name      # verdicts computed (nit)
    wide_dir = DOCS_EXAMPLES / "wire_twisted_column_gantry"
    assert (wide_dir / "overview_wide.png").is_file() and (wide_dir / "cut_wide.gif").is_file()
    assert "example_gantry_xyuvc_wide.json" in (wide_dir / "README.md").read_text(encoding="utf-8")

    QtGui = pytest.importorskip("PySide6.QtGui")
    for name in folders:
        d = DOCS_EXAMPLES / name
        img = QtGui.QImage(str(d / "overview.png"))
        assert not img.isNull() and img.width() >= 800 and img.height() >= 400
        rdr = QtGui.QImageReader(str(d / "cut.gif"), b"gif")
        assert rdr.canRead() and rdr.imageCount() >= 8
        first = rdr.read()
        assert not first.isNull()


def test_studio_examples_menu_and_view3d_wire_end_effector():
    import json
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("PySide6.Qt3DCore")
    from lithocam.studio import app as studio_app, view3d

    studio_app.offscreen_guard()
    _qapp = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    ex_files = {p.name: p for p in studio_app._examples_dir().glob("*.lcs.json")}
    for station_name in ROBOT_STORED:
        assert station_name in ex_files
        title = json.loads(ex_files[station_name].read_text(encoding="utf-8")).get("title", "")
        assert title and "wire saw" in title

    cv = view3d.CellView()
    for ee_id in ("bow_saw_truss_kr120", "bow_saw_truss_v3"):
        ee = E.load(E.LIBRARY / f"{ee_id}.json")
        cv.set_end_effector(ee, wire_diameter_mm=7.0)
        assert "tool" in cv._ents and len(cv._ents["tool"]) == 1
        assert cv._tool_tf is not None
    cv.set_end_effector(None)
    assert cv._ents.get("tool") == [] and cv._tool_tf is None
