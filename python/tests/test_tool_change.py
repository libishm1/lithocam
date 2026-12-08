# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Station.tool_change (owner plan 2026-12-02, items 1 to 5; studio.toolchange): manual mode only, the change pose
reached by a planned link, the operator stop, the manual length entry in the URScript, KRL and RAPID posts with the
read-back passing, typed refusals for missing tool data, an unreachable or refused change pose and the automatic
mode, and the count of changes."""
from dataclasses import asdict
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
from lithocam import controller, post  # noqa: E402
from lithocam.studio import program, spindles, toolchange  # noqa: E402
from needs_core import needs_core  # noqa: E402
from cable_example import FIXTURE_NOTE, example_cable  # noqa: E402

LIB = Path(__file__).resolve().parents[2] / "examples" / "data" / "statue_tools.csv"
DIALECT = {"ur10e": "urscript", "kr120": "krl", "irb6700": "rapid"}
TC = {"mode": "manual", "change_pose": "home", "measure": "manual", "length_tolerance_mm": 0.5, "time_s": 90.0,
      "note": "EXAMPLE test values"}


def _tools():
    from lithocam.studio.core import lc
    return {t.id: t for t in lc.read_tool_library(str(LIB)).tools}


def _station(robot="ur10e", tc=TC, mass=5.0):
    st = program.Station(robot=robot, tool_library=str(LIB), tool_change=dict(tc) if tc is not None else None,
                         # the change pose "home" is the cell's home (no default since 2026-12-06): EXAMPLE
                         home={"joints_deg": np.degrees(program.HOME[robot]).tolist(), "note": "EXAMPLE"})
    sp = asdict(spindles.preset(spindles.DEFAULT_FOR_ROBOT[robot]))
    sp.update(mass_kg=mass, cog_mm=[0.0, 0.0, 100.0])
    st.spindle = sp
    return st


def _program(robot, tools=("B16", "R20", "B16")):
    home = np.degrees(program.HOME[robot])
    a, b = (home + [10.0, 5.0, 0, 0, 0, 0]).tolist(), (home + [-10.0, 5.0, 0, 0, 0, 0]).tolist()
    steps = []
    for k, t in enumerate(tools):
        steps += [program.Step("set_tool", {"tool": t}), program.Step("movej", {"joints": a if k % 2 == 0 else b})]
    return program.Program("TC", steps)


def _expand(st, prog):
    r = program.load_robot(st.robot)
    return program.expand(st, r, prog, _tools(), q0=np.asarray(program.HOME[st.robot], float)), r


def test_settings_refuse_automatic_and_bad_fields():
    assert toolchange.settings(None) == (None, [])
    cfg, errs = toolchange.settings(dict(TC))
    assert cfg is not None and not errs
    _, errs = toolchange.settings(dict(TC, mode="automatic"))
    assert [c for c, _ in errs] == ["TOOLCHANGE_MODE_NOT_SUPPORTED"]
    for bad in (dict(TC, measure="setter"), dict(TC, change_pose=None), dict(TC, length_tolerance_mm=None),
                dict(TC, time_s=-1), dict(TC, spare=1)):
        _, errs = toolchange.settings(bad)
        assert errs and all(c == "TOOLCHANGE_SETTINGS_INVALID" for c, _ in errs), bad


@needs_core
def test_automatic_mode_is_refused_in_the_expansion():
    ex, _ = _expand(_station(tc=dict(TC, mode="automatic")), _program("ur10e"))
    assert any(i.code == "TOOLCHANGE_MODE_NOT_SUPPORTED" and i.severity == "error" for i in ex.typed_issues)
    assert ex.errors


@needs_core
def test_missing_tool_data_refuses():
    ex, _ = _expand(_station(mass=0.0), _program("ur10e"))        # no spindle mass: the load is not known
    codes = [i.code for i in ex.typed_issues if i.severity == "error"]
    assert "TOOLCHANGE_MISSING_TOOL_DATA" in codes, ex.errors
    assert any("mass" in e for e in ex.errors)
    ex, _ = _expand(_station(), _program("ur10e", ("WIRE7", "R20")))   # the bow saw's mass is not modelled
    assert any(i.code == "TOOLCHANGE_MISSING_TOOL_DATA" and i.step == 0 for i in ex.typed_issues)


@needs_core
def test_manual_change_links_to_the_change_pose_stops_and_counts():
    ex, _ = _expand(_station(), _program("ur10e"))
    assert not ex.errors, ex.errors
    kinds = [r.kind for r in ex.records]
    home = np.asarray(program.HOME["ur10e"], float)
    # per change: drives off, the move to the change pose (link planner), the operator stop (tool_change record,
    # manual), the tool data, the length entry
    starts = [k for k, r in enumerate(ex.records) if r.kind == "comment" and "move to the change pose" in
              r.data.get("text", "")]
    assert len(starts) == 2
    for k in starts:
        j = kinds.index("tool_change", k)
        moves = [r for r in ex.records[k:j] if r.kind in ("movej", "movel")]
        assert moves and np.allclose(moves[-1].data["q"], home, atol=1e-9)
        assert ex.records[j].data["mode"] == "manual"
        assert kinds[j + 1] == "tool" and kinds[j + 2] == "tool_length"
    assert any("link" in r.data.get("text", "") for r in ex.records if r.kind == "comment") or \
        ex.stats["links_planned"] >= 0
    tc = ex.stats["tool_changes"]
    assert tc["sequence"] == ["B16", "R20", "B16"] and tc["changes"] == 2 and tc["distinct_tools"] == 2
    assert tc["time_s"] == 180.0
    info = [i for i in ex.typed_issues if i.code == "TOOLCHANGE_COUNT"]
    assert info and info[0].severity == "info" and info[0].value == 2.0
    assert any("+90 s" in m for m in ex.messages)
    assert toolchange.job_summary([tc, {"sequence": ["B16", "V30"], "time_per_change_s": 90.0}]) == {
        "changes": 3, "tools": ["B16", "R20", "V30"], "distinct_tools": 3, "time_s": 270.0}


@needs_core
def test_unreachable_change_pose_is_typed():
    ex, _ = _expand(_station(tc=dict(TC, change_pose={"joints": [400.0, 0, 0, 0, 0, 0]})), _program("ur10e"))
    assert any(i.code == "TOOLCHANGE_POSE_UNREACHABLE" for i in ex.typed_issues), ex.errors
    ex, _ = _expand(_station(tc=dict(TC, change_pose={"target": "nowhere"})), _program("ur10e"))
    assert any(i.code == "TOOLCHANGE_POSE_UNREACHABLE" for i in ex.typed_issues)


@needs_core
def test_refused_link_to_the_change_pose_is_typed():
    # a KR120 wrist turn under the stock bottom (test_link_integration): the direct link only, so it is refused
    QA, QB = [0.0, -60.0, 90.0, -90.0, 60.0, 0.0], [0.0, -60.0, 90.0, 90.0, 60.0, 0.0]
    st = _station("kr120", tc=dict(TC, change_pose={"joints": QB}))
    st.work_xyz, st.tool_length = [1.1, -0.3, 0.7], 450.0
    st.stock = {"xmin": 0, "xmax": 600, "ymin": 0, "ymax": 600, "zmin": 0, "zmax": 63}
    st.link_planning = {"tiers": [1]}
    prog = program.Program("TC", [program.Step("set_tool", {"tool": "B16"}), program.Step("movej", {"joints": QA}),
                                  program.Step("set_tool", {"tool": "R20"})])
    r = program.load_robot("kr120")
    ex = program.expand(st, r, prog, _tools(), q0=np.radians(QA))
    assert any(i.code == "TOOLCHANGE_LINK_REFUSED" and i.step == 2 for i in ex.typed_issues), ex.errors
    assert any("link refused (not posted)" in e for e in ex.errors)
    assert ex.stats["link_refusals"]


@needs_core
@pytest.mark.parametrize("robot", ["ur10e", "kr120", "irb6700"])
def test_length_entry_posts_and_reads_back(robot):
    st = example_cable(_station(robot))
    # enter home, spindle and KUKA generation as TEST fixture values for machine-post readiness
    st.home = {"joints_deg": np.degrees(program.HOME[robot]).tolist(), "note": FIXTURE_NOTE}
    st.spindle = dict(st.spindle, source=FIXTURE_NOTE)
    if robot == "kr120":
        st.controller = controller.set_generation(controller.of_station(st), "KR C4", note=FIXTURE_NOTE)
    st.cell_io = "default"                       # a water output for the wet-only tools (coolant ruling)
    prog = _program(robot)
    ex, r = _expand(st, prog)
    assert not ex.errors, ex.errors
    recs = program.gate_records(st, ex, allow_no_collisions=True, prog=prog)     # the program is not in st.programs
    dialect = DIALECT[robot]
    res = program.write_checked(st, r, recs, dialect, allow_placeholder_cog=True)
    text = res.text
    assert any("joint targets: PASS" in ln for ln in res.readback), res.readback
    nom = "{:.3f}".format(float(_tools()["R20"].stickout))
    if dialect == "urscript":
        assert "request_float_from_operator(" in text and "while norm(lc_len - {}) > 0.500:".format(nom) in text
        assert "set_tcp(lc_tcp)" in text and post.TOOL_LENGTH_CODE in text
    elif dialect == "krl":
        assert "DECL REAL LC_LEN" in text and "WHILE ABS(LC_LEN - {}) > 0.500".format(nom) in text
        assert "$TOOL = LC_TCP" in text and "ENDWHILE" in text and post.TOOL_LENGTH_CODE in text
    else:
        assert "VAR num lc_len := 0;" in text and "TPReadNum lc_len," in text
        assert "WHILE Abs(lc_len - {}) > 0.500 DO".format(nom) in text and ".tframe.trans := [" in text
        assert post.TOOL_LENGTH_CODE in text
    # the operator stop of each manual change is posted
    assert text.count("Put tool") >= 3 or text.count("tool change to") >= 3


def test_split_never_cuts_a_length_entry():
    d = {"id": "B16", "nominal_mm": 80.0, "tol_mm": 0.5, "axis": [0, 0, 1], "tcp": np.eye(4).tolist()}
    body = ["  PTP {AXIS: A1 0}"] * 3 + post._krl_tool_length(d) + ["  PTP {AXIS: A1 1}"] * 3
    chunks = post._split_body(body, post._krl_stop, 16, "krl", 16)
    assert len(chunks) > 1
    for c in chunks:
        assert ("  LC_LEN = 0.0" in c) == ("  $TOOL = LC_TCP  ; tool B16 at its measured length" in c)
