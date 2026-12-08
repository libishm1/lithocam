# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Regression and soundness tests for task 130/134: arm_config.choose fail-fast re-plans
must skip doomed single-configuration candidates (avoiding redundant 5-axis pose-ladder runs)
while preserving bit-for-bit identical verdicts and never rejecting a clean winning candidate.

Task 132 audit notes (S4, known assumptions for future editors of program.py:5129-5231):
1. Pre-loop fixed-movej scan (program.py:5136-5158) checks every movej step regardless of whether
   a tool record precedes it and collects tools only from step.params["tool"] (ignoring print_* /
   trim_* nozzle records). Post-validation already refuses any motion before a tool record, and
   stone milling stations do not mix milling spindles with printing nozzles; keep this invariant
   in mind if a future station combines uncovered nozzle steps with fixed movej steps.
2. When a candidate aborts early under fail_fast=True, stats["program_configuration"]["tried"]
   (cut_samples, errors, first_error) and the fallback PROGRAM_CONFIGURATION warning text report
   the early refusal rather than a full-run error summary (verdicts and posted code are unchanged).
"""
from pathlib import Path
import copy

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post  # noqa: E402
from lithocam.studio import (  # noqa: E402
    analytic_ik,
    api,
    arm_config,
    link_limits as LL,
    planner,
    post_validator as PV,
    program,
    upright,
)
from lithocam.studio.posture import classify_code  # noqa: E402

STUDIO_EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "studio"


def _fast_kr120_relief():
    """Compact KR120 relief (set_tool, Home in code 2, setup, face, surfacing5, Home):
    pass 1 uses codes 2 and 3 in face, so arm_config.choose tries candidates [2, 3].
    Both candidates fail at face (code 2: LINK_TRAVEL_REFUSED; code 3: Home config mismatch + wrist limit)."""
    st = program.Station.load(STUDIO_EXAMPLES / "temple_relief_kr120.lcs.json")
    s = api.Session(station=st)
    s.load_part(st.part_path, keep_stock=True, stride=24)
    orig = st.programs[0].steps
    steps = [
        orig[2],
        orig[3],
        orig[4],
        program.Step("face", dict(orig[5].params, stepover=120.0)),
        program.Step("surfacing5", dict(orig[8].params, stepover=180.0)),
        orig[11],
    ]
    return s, program.Program("FastRelief", steps)


def _expand_no_fail_fast(monkeypatch, st, robot, prog, tools, part, q0=None, backend=None):
    """Run program.expand with arm_config.choose stripped of fail_fast=True for exact parity checks."""
    orig_choose = arm_config.choose

    def _choose_full(station_, robot_, prog_, ex_, replan_):
        return orig_choose(station_, robot_, prog_, ex_, lambda st2: replan_(st2))

    monkeypatch.setattr(arm_config, "choose", _choose_full)
    try:
        return program.expand(st, robot, prog, tools, part, q0=q0, backend=backend)
    finally:
        monkeypatch.setattr(arm_config, "choose", orig_choose)


def _assert_plans_equal(ex_a, ex_b):
    """Bit-for-bit equality of joints, ok flags, unreachable counts, errors, and record streams."""
    assert ex_a.unreachable == ex_b.unreachable
    assert ex_a.errors == ex_b.errors
    assert np.array_equal(ex_a.joints(), ex_b.joints())
    ok_a = np.concatenate([seg.ok for seg in ex_a.segments])
    ok_b = np.concatenate([seg.ok for seg in ex_b.segments])
    assert np.array_equal(ok_a, ok_b)
    assert len(ex_a.records) == len(ex_b.records)
    for ra, rb in zip(ex_a.records, ex_b.records):
        assert ra.kind == rb.kind
        if ra.kind in ("movej", "movel"):
            assert np.allclose(ra.data["q"], rb.data["q"], atol=1e-12)


@pytest.fixture(scope="module")
def ur_multiconfig_base():
    """UR10e 2-setup turntable (yaw=0/180) fixture where Pass 1 flips arm configuration across steps
    and code 0 is the sole clean single-configuration winner (0 errors, post_validator.validate=None)."""
    from test_link_limits import FIELDS, demo_five_axis

    tools = {t.id: t for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)}
    st0, _, part = demo_five_axis(tools, **FIELDS)
    robot = program.load_robot("ur10e")
    ik = analytic_ik.for_robot(robot)
    st = copy.deepcopy(st0)
    st.work_xyz = [0.55, 0.0, 0.1]
    st.turntable = {"driven": "operator"}
    st.home = None
    LL.set_example_home(st, robot, 0, unwind=False)
    st.unwind = dict(st.unwind, pose_deg=list(st.home["joints_deg"]))
    hq0 = st.home_joints(6)
    S0, _ = ik.solve(ik.fk(hq0[None]), hq0[None])
    q2 = ik.wrap_near(S0[0, 2][None], np.zeros(6))[0][0]
    q4 = ik.wrap_near(S0[0, 4][None], np.zeros(6))[0][0]
    q4_in_win = q4.copy()
    q4_in_win[3], q4_in_win[5] = 0.0, 0.0
    assert classify_code(robot, np.vstack([hq0, q2, q4, q4_in_win])).tolist() == [0, 2, 4, 4]
    ball = next(t.id for t in tools.values() if t.kind == lc.ToolKind.BallEndMill and 4 <= t.diameter <= 12)
    return {
        "st": st,
        "robot": robot,
        "tools": tools,
        "part": part,
        "hq0": hq0,
        "q2": q2,
        "q4": q4,
        "q4_in_win": q4_in_win,
        "ball": ball,
    }


def test_doomed_arm_config_replan_runs_ladder_once_with_identical_verdicts():
    """Before the fix arm_config.choose runs the full 5-axis ladder 3 times (pass 1 + code 2 + code 3)
    and discards both re-plans. After the fix the ladder runs once with bit-for-bit identical verdicts."""
    pytest.importorskip("tesseract_robotics", reason="ladder collision backend needs Tesseract")
    s, pr = _fast_kr120_relief()
    be = planner.make_backend(s.station, program.CELLS)
    tools = s._tool_map()

    planner.COUNTS.clear()
    ex_auto = program.expand(s.station, s.robot, pr, tools, s.part, None, backend=be)
    calls_auto = int(planner.COUNTS.get("ladder_calls", 0))
    rungs_auto = int(planner.COUNTS.get("rungs", 0))

    st_free = copy.deepcopy(s.station)
    st_free.link_planning = dict(getattr(s.station, "link_planning", None) or {}, program_configuration="free")
    planner.COUNTS.clear()
    ex_free = program.expand(st_free, s.robot, pr, tools, s.part, None, backend=be)
    calls_free = int(planner.COUNTS.get("ladder_calls", 0))
    rungs_free = int(planner.COUNTS.get("rungs", 0))

    pc = ex_auto.stats.get("program_configuration") or {}
    assert pc.get("chosen") is None
    assert pc.get("candidates") == [2, 3]
    assert calls_free == 1
    assert calls_auto == 1, f"expected 1 ladder call (got {calls_auto}, rungs {rungs_auto} vs {rungs_free})"
    assert rungs_auto == rungs_free

    _assert_plans_equal(ex_auto, ex_free)
    opts = dict(program.post_options("kr120", "krl"), max_lines=0)
    txt_a = post.write(ex_auto.records, "krl", allow_unknown_payload=True, **opts)
    txt_f = post.write(ex_free.records, "krl", allow_unknown_payload=True, **opts)
    assert txt_a == txt_f


def test_arm_config_choose_still_keeps_clean_single_config_replan(ur_multiconfig_base, monkeypatch):
    """Non-vacuous 5-axis soundness + speed test (replaces the vacuous demo_five_axis check):
    Pass 1 flips configuration (raster in code 2, surfacing5 in code 5); fail-fast aborts losing
    candidates 5 and 2 before their 5-axis ladders while winning candidate 0 still wins cleanly
    with bit-for-bit equality against a no-fail-fast run."""
    pytest.importorskip("tesseract_robotics", reason="ladder collision backend needs Tesseract")
    b = ur_multiconfig_base
    st, robot, tools, part = copy.deepcopy(b["st"]), b["robot"], b["tools"], b["part"]
    pr = program.Program("A1_5ax_win", [
        program.Step("set_tool", {"tool": "W7"}),
        program.Step("setup", {"yaw": 0.0}),
        program.Step("raster", {"tool": "W7", "stepover": 25.0, "feed": 600.0}),
        program.Step("setup", {"yaw": 180.0}),
        program.Step("surfacing5", {"tool": b["ball"], "stepover": 30.0, "feed": 600.0}),
        program.Step("movej", {"joints": np.degrees(b["hq0"]).tolist()}),
    ])
    be = planner.make_backend(st, program.CELLS)

    planner.COUNTS.clear()
    ex_ff = program.expand(st, robot, pr, tools, part, q0=b["q2"], backend=be)
    calls_ff = int(planner.COUNTS.get("ladder_calls", 0))

    planner.COUNTS.clear()
    ex_noff = _expand_no_fail_fast(monkeypatch, st, robot, pr, tools, part, q0=b["q2"], backend=be)
    calls_noff = int(planner.COUNTS.get("ladder_calls", 0))

    pc = ex_ff.stats.get("program_configuration") or {}
    assert not pc.get("single"), f"Pass 1 must be multi-config: {pc}"
    assert pc.get("candidates") == [5, 2, 0]
    assert pc.get("chosen") == 0, pc
    assert not ex_ff.errors, ex_ff.errors[:3]
    assert PV.validate(st, ex_ff.records, robot, tools=tools, require_swept=False) is None
    cuts = arm_config.cut_samples(pr, ex_ff)
    assert {int(c) for Q in cuts.values() for c in classify_code(robot, Q) if c >= 0} == {0}
    assert calls_ff == 2 and calls_noff == 4, (calls_ff, calls_noff)
    _assert_plans_equal(ex_ff, ex_noff)


def test_failfast_keeps_winner_with_matching_home_movej(ur_multiconfig_base, monkeypatch):
    """Case A1 (fast, no Tesseract): Pass 1 uses codes {2, 4}; candidates=[2, 4, 0]; trailing
    Home movej is in code 0. Pre-loop must abort 2 and 4 without aborting matching code 0.
    Kills planted faults B1 (always abort), B2a (abort on match), and B2b (abort on any movej)."""
    b = ur_multiconfig_base
    st, robot, tools, part = copy.deepcopy(b["st"]), b["robot"], b["tools"], b["part"]
    r_step = program.Step("raster", {"tool": "W7", "stepover": 15.0, "feed": 600.0})
    pr = program.Program("A1_home_c0", [
        program.Step("set_tool", {"tool": "W7"}),
        program.Step("setup", {"yaw": 0.0}),
        r_step,
        program.Step("setup", {"yaw": 180.0}),
        r_step,
        program.Step("movej", {"joints": np.degrees(b["hq0"]).tolist()}),
    ])
    ex_ff = program.expand(st, robot, pr, tools, part, q0=b["q4"])
    ex_noff = _expand_no_fail_fast(monkeypatch, st, robot, pr, tools, part, q0=b["q4"])

    pc = ex_ff.stats.get("program_configuration") or {}
    assert not pc.get("single")
    assert pc.get("candidates") == [2, 4, 0]
    assert pc.get("chosen") == 0, pc
    tried = {t["code"]: t for t in pc.get("tried") or []}
    assert tried[2]["cut_samples"] == 0 and "CONFIG_CHANGE_REFUSED" in tried[2]["unplanned"]
    assert tried[4]["cut_samples"] == 0 and "CONFIG_CHANGE_REFUSED" in tried[4]["unplanned"]
    assert tried[0]["cut_samples"] > 0 and tried[0]["errors"] == 0
    assert not ex_ff.errors, ex_ff.errors[:3]
    assert PV.validate(st, ex_ff.records, robot, tools=tools, require_swept=False) is None
    _assert_plans_equal(ex_ff, ex_noff)


def test_failfast_keeps_winner_without_movej_midloop_abort(ur_multiconfig_base, monkeypatch):
    """Case A2 (no movej steps): pre-loop does not apply; losing candidates 2 and 4 abort mid-loop
    via _ff_step_check while sole clean winner code 0 completes identically to no-fail-fast.
    Kills planted fault B1 (unconditional abort)."""
    b = ur_multiconfig_base
    st, robot, tools, part = copy.deepcopy(b["st"]), b["robot"], b["tools"], b["part"]
    r_step = program.Step("raster", {"tool": "W7", "stepover": 15.0, "feed": 600.0})
    pr = program.Program("A2_no_movej", [
        program.Step("set_tool", {"tool": "W7"}),
        program.Step("setup", {"yaw": 0.0}),
        r_step,
        program.Step("setup", {"yaw": 180.0}),
        r_step,
    ])
    ex_ff = program.expand(st, robot, pr, tools, part, q0=b["q4"])
    ex_noff = _expand_no_fail_fast(monkeypatch, st, robot, pr, tools, part, q0=b["q4"])

    pc = ex_ff.stats.get("program_configuration") or {}
    assert not pc.get("single")
    assert pc.get("candidates") == [2, 4, 0]
    assert pc.get("chosen") == 0, pc
    tried = {t["code"]: t for t in pc.get("tried") or []}
    assert 0 < tried[2]["cut_samples"] < tried[0]["cut_samples"]
    assert 0 < tried[4]["cut_samples"] < tried[0]["cut_samples"]
    assert not ex_ff.errors, ex_ff.errors[:3]
    assert PV.validate(st, ex_ff.records, robot, tools=tools, require_swept=False) is None
    _assert_plans_equal(ex_ff, ex_noff)


def test_failfast_keeps_winner_on_statue_turntable_geometry(ur_multiconfig_base, monkeypatch):
    """Case A3 (statue_ur10e turntable dimensions d=0.5251 m, h=0.04 m): verifies multi-config
    winner preservation and exact bit-for-bit parity with no-fail-fast across turntable geometry."""
    b = ur_multiconfig_base
    st, robot, tools, part = copy.deepcopy(b["st"]), b["robot"], b["tools"], b["part"]
    st.turntable = {"diameter": 0.5251, "height": 0.04, "driven": "operator"}
    r_step = program.Step("raster", {"tool": "W7", "stepover": 15.0, "feed": 600.0})
    pr = program.Program("A3_statue_tt", [
        program.Step("set_tool", {"tool": "W7"}),
        program.Step("setup", {"yaw": 0.0}),
        r_step,
        program.Step("setup", {"yaw": 180.0}),
        r_step,
        program.Step("movej", {"joints": np.degrees(b["hq0"]).tolist()}),
    ])
    ex_ff = program.expand(st, robot, pr, tools, part, q0=b["q4"])
    ex_noff = _expand_no_fail_fast(monkeypatch, st, robot, pr, tools, part, q0=b["q4"])

    pc = ex_ff.stats.get("program_configuration") or {}
    assert not pc.get("single")
    assert pc.get("candidates") == [2, 4, 0]
    assert pc.get("chosen") == 0, pc
    assert not ex_ff.errors, ex_ff.errors[:3]
    assert PV.validate(st, ex_ff.records, robot, tools=tools, require_swept=False) is None
    _assert_plans_equal(ex_ff, ex_noff)


def test_failfast_respects_uncovered_tool_guard_on_trailing_movej(ur_multiconfig_base, monkeypatch):
    """Case A4 (trailing uncovered S15 DiscSaw + movej in code 4): because upright.applies(S15) is
    False, the pre-loop fixed-movej guard must stay off so winning candidate 0 is not falsely
    aborted by the trailing movej in code 4. Kills planted fault B3 (dropped uncovered-tool guard)."""
    b = ur_multiconfig_base
    st, robot, tools, part = copy.deepcopy(b["st"]), b["robot"], b["tools"], b["part"]
    assert not upright.applies(tools["S15"])
    r_step = program.Step("raster", {"tool": "W7", "stepover": 15.0, "feed": 600.0})
    pr = program.Program("A4_uncov_S15", [
        program.Step("set_tool", {"tool": "W7"}),
        program.Step("setup", {"yaw": 0.0}),
        r_step,
        program.Step("setup", {"yaw": 180.0}),
        r_step,
        program.Step("set_tool", {"tool": "S15"}),
        program.Step("movej", {"joints": np.degrees(b["q4_in_win"]).tolist()}),
    ])
    ex_ff = program.expand(st, robot, pr, tools, part, q0=b["q4"])
    ex_noff = _expand_no_fail_fast(monkeypatch, st, robot, pr, tools, part, q0=b["q4"])

    pc = ex_ff.stats.get("program_configuration") or {}
    assert not pc.get("single")
    assert pc.get("candidates") == [2, 4, 0]
    assert pc.get("chosen") == 0, pc
    tried = {t["code"]: t for t in pc.get("tried") or []}
    assert 0 < tried[2]["cut_samples"] < tried[0]["cut_samples"]
    assert not ex_ff.errors, ex_ff.errors[:3]
    assert PV.validate(st, ex_ff.records, robot, tools=tools, require_swept=False) is None
    _assert_plans_equal(ex_ff, ex_noff)
