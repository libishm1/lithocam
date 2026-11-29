# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The before-push gate (outputs/2026-11-15/multi_agent_review/ACTION_PLAN.md rulings D9, D10, D11; coolant ruling
2026-11-16): a failed step blocks posting (typed issues), collisions are a recorded choice, blend units, payload,
Cartesian read-back, the wire-blank tool, program splitting and water for wet-only tools."""
import pytest

from cable_example import EXAMPLE_CABLE, example_cable  # noqa: E402,F401

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam.studio import api, cam, program  # noqa: E402

from test_studio_api import write_dome_stl  # noqa: E402


def _dome_session(tmp_path, robot="ur10e"):
    stl = tmp_path / "dome.stl"
    write_dome_stl(stl)
    s = api.Session(robot, material="granite")
    s.load_part(stl, stock_margin=3.0)
    s.set_work_frame([0.55, 0.15, 0.05] if robot == "ur10e" else [1.6, 0.0, 0.3])
    home = np.degrees(program.HOME[robot]).tolist()
    s.add_target("approach", joints=home)
    p = s.program("Main")
    p.add("set_tool", tool="W7")
    p.add("movej", target="approach", speed=20.0)
    p.add("raster", tool="W7", stepover=8.0, feed=600.0)
    p.add("movej", target="approach")
    return example_cable(s)


# ---------------------------------------------------------------- G1: a failed step blocks posting
def test_generator_failure_is_an_error_issue_on_its_step(tmp_path, monkeypatch):
    s = _dome_session(tmp_path)

    def boom(*a, **k):
        raise RuntimeError("synthetic generator failure")
    monkeypatch.setitem(cam.GENERATORS, "raster", boom)
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")     # the patched generator exists in this process only
    r = s.simulate("Main")
    gen = [i for i in r.issues if i.code == "GEN_FAILED"]
    assert len(gen) == 1 and gen[0].severity == "error" and gen[0].step == 2
    assert "synthetic generator failure" in gen[0].message
    assert gen[0].message in r.errors and not r.ok
    with pytest.raises(api.ApiError, match="failed: synthetic generator failure"):
        s.post("Main", "urscript")


def test_a_skipped_step_is_an_error_not_a_log_line(tmp_path):
    s = _dome_session(tmp_path)
    s.station.programs[0].steps[0].params["tool"] = "NO_SUCH_TOOL"     # bypass the API check, as an edited file can
    r = s.simulate("Main")
    bad = [i for i in r.issues if i.code == "STEP_NOT_READY"]
    assert bad and bad[0].step == 0 and "NO_SUCH_TOOL" in bad[0].message
    with pytest.raises(api.ApiError, match="not posted"):
        s.post("Main", "urscript")


def test_issue_record_fields_and_untyped_errors():
    ex = program.Expansion([], [], ["WARNING: step 3: something to look at"], ["step 2: a plain error"])
    iss = ex.issues
    assert [(i.code, i.severity, i.step) for i in iss] == [("ERROR", "error", 1), ("WARNING", "warning", 2)]
    d = iss[0].to_dict()
    assert set(d) == {"code", "severity", "step", "message", "value", "limit"}
    assert ex.has_errors


# ---------------------------------------------------------------- G3 (D11): collisions are a recorded choice
def test_post_needs_a_collision_choice_and_refuses_unchecked_plans(tmp_path):
    s = _dome_session(tmp_path)
    with pytest.raises(api.ApiError, match="collisions is a required choice"):
        s.post("Main", "urscript")                                  # nothing simulated, no choice given
    r = s.simulate("Main")                                          # collisions=False (the default)
    assert r.expansion.collisions is False
    with pytest.raises(api.ApiError, match="without collision checks"):
        s.post("Main", "urscript")                                  # the cached plan is unchecked
    text = s.post("Main", "urscript", allow_no_collisions=True)
    assert "collision check: NOT done; posted with allow_no_collisions" in text
    assert "station key {}".format(r.expansion.key[:12]) in text


def test_post_uses_the_given_or_cached_result_without_planning_again(tmp_path, monkeypatch):
    s = _dome_session(tmp_path)
    r = s.simulate("Main")
    calls = []
    real = program.expand
    monkeypatch.setattr(program, "expand", lambda *a, **k: calls.append(1) or real(*a, **k))
    s.post("Main", "urscript", allow_no_collisions=True)            # the cached plan
    s.post("Main", "urscript", result=r, allow_no_collisions=True)  # the given plan
    assert calls == []
    with pytest.raises(api.ApiError, match="planned with collisions=False"):
        s.post("Main", "urscript", result=r, collisions=True)
    s.program("Main").set(2, stepover=7.0)                           # the program changed: the result is stale
    with pytest.raises(api.ApiError, match="stale"):
        s.post("Main", "urscript", result=r, allow_no_collisions=True)


def test_stale_key_includes_the_collision_flag(tmp_path):
    s = _dome_session(tmp_path)
    prog = s.station.programs[0]
    assert program.station_key(s.station, prog, True) != program.station_key(s.station, prog, False)
    r = s.simulate("Main")
    assert r.expansion.key == program.station_key(s.station, prog, False)


def test_saved_result_keeps_the_collision_flag(tmp_path):
    from lithocam.studio import result
    s = _dome_session(tmp_path)
    s.save(tmp_path / "st.lcs.json")
    r = s.simulate("Main")
    f = s.save_result("Main")
    got = result.load(f)
    assert got.expansion.collisions is False and got.expansion.key == r.expansion.key


# ---------------------------------------------------------------- G4 (D9): blend_mm in every dialect
def _corner_records(r=None):
    """A joint move, then three linear moves around two 100 mm corners (no "r" unless given)."""
    from lithocam import post
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    poses = []
    for x, y in ((0.6, 0.0), (0.7, 0.0), (0.7, 0.1), (0.6, 0.1)):
        P = T.copy()
        P[:3, 3] = [x, y, 0.3]
        poses.append(P)
    q = [0.0, -1.2, 1.4, -1.8, -1.57, 0.0]
    recs = [post.Rec("start", {"name": "corner"}), post.Rec("movej", {"q": q})]
    for P in poses:
        d = {"q": q, "pose": P.tolist()}
        if r is not None:
            d["r"] = r
        recs.append(post.Rec("movel", d))
    return recs + [post.Rec("end")]


CONFORMANCE = [   # (blend_mm, dialect, text that must appear, text that must not)
    (2.0, "urscript", "r=0.0020", None),
    (2.0, "krl", "$APO.CDIS = 2.00", "$APO.CPTP"),
    (2.0, "krl", "C_DIS", "C_PTP"),
    (5.0, "rapid", ", z5, tool0;", None),
    (2.0, "rapid", "VAR zonedata zlc_2p00 := [FALSE, 2.00", None),
    (0.0, "urscript", "r=0.0000", "r=0.002"),
    (0.0, "krl", "LIN {", "C_DIS"),
    (0.0, "rapid", ", fine, tool0;", "zlc_"),
]


@pytest.mark.parametrize("bmm,dialect,must,mustnot", CONFORMANCE)
def test_blend_mm_conformance_table(bmm, dialect, must, mustnot):
    from lithocam import post
    text = post.write(_corner_records(), dialect, blend_mm=bmm)
    assert must in text
    assert mustnot is None or mustnot not in text


@pytest.mark.parametrize("dialect,old,new", [("urscript", 0.002, 2.0), ("krl", 2.0, 2.0), ("rapid", 5.0, 5.0)])
def test_blend_is_a_deprecated_alias_with_its_old_units(dialect, old, new):
    from lithocam import post
    warn = []
    with pytest.warns(DeprecationWarning, match="blend_mm"):
        a = post.write(_corner_records(), dialect, blend=old, warnings=warn)
    assert a == post.write(_corner_records(), dialect, blend_mm=new)
    assert any("deprecated" in w for w in warn)


def test_krl_cptp_needs_its_own_percent_option_with_a_source():
    from lithocam import post
    with pytest.raises(ValueError, match="cptp_source"):
        post.write(_corner_records(), "krl", cptp_pct=50)
    text = post.write(_corner_records(), "krl", blend_mm=2.0, cptp_pct=50, cptp_source="cell setting KR120 cell A")
    assert "$APO.CPTP = 50  ; percent, source: cell setting KR120 cell A" in text
    assert "C_PTP" in text and "$APO.CDIS = 2.00" in text


def test_plugin_post_reads_blend_mm():
    from lithocam import posts_compat
    if "kuka_krc4" not in posts_compat.names():
        pytest.skip("no kuka_krc4 plug-in post")
    a = posts_compat.post_program(_corner_records(), "kuka_krc4", blend_mm=2.0, check=False).text()
    with pytest.warns(DeprecationWarning):
        b = posts_compat.post_program(_corner_records(), "kuka_krc4", blend=2.0, check=False).text()
    c = posts_compat.post_program(_corner_records(), "kuka_krc4", check=False).text()
    assert a == b and a != c


# ---------------------------------------------------------------- G5 (D10): unknown payload blocks KRL and RAPID
def _tool_records(mass=None, cog=None, inertia=None):
    from lithocam import post
    recs = _corner_records()
    T = np.eye(4)
    T[2, 3] = 0.25
    d = {"id": "S1", "tcp": T.tolist(), "mass": mass}
    if cog is not None:
        d["cog"] = cog
    if inertia is not None:
        d["inertia"] = inertia
    return recs[:1] + [post.Rec("tool", d)] + recs[1:]


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
@pytest.mark.parametrize("mass", [None, 0.0])
def test_unknown_payload_blocks_krl_and_rapid(dialect, mass):
    from lithocam import post
    with pytest.raises(ValueError, match="allow_unknown_payload"):
        post.write(_tool_records(mass), dialect)
    warn = []
    text = post.write(_tool_records(mass), dialect, allow_unknown_payload=True, warnings=warn)
    assert "PLACEHOLDER: payload of tool S1 unknown" in text            # never silent: in the program ...
    assert any("PLACEHOLDER: payload of tool S1" in w for w in warn)     # ... and in the warnings
    assert "$LOAD" not in text


def test_urscript_is_not_blocked_by_an_unknown_payload():
    from lithocam import post
    assert "# payload not set" in post.write(_tool_records(None), "urscript")


def test_known_payload_is_written_as_load_data():
    from lithocam import post
    krl = post.write(_tool_records(25.0, [0.0, 0.0, 180.0], [0.2, 0.2, 0.05]), "krl")
    assert "$LOAD = {M 25.000, CM {X 0.000, Y 0.000, Z 180.000, A 0, B 0, C 0}, J {X 0.2000, Y 0.2000, Z 0.0500}}" \
        in krl and "PLACEHOLDER" not in krl
    rapid = post.write(_tool_records(25.0, [0.0, 0.0, 180.0], [0.2, 0.2, 0.05]), "rapid")
    assert "[25.000, [0.000, 0.000, 180.000], [1, 0, 0, 0], 0.2000, 0.2000, 0.0500]]" in rapid
    assert "PLACEHOLDER" not in rapid
    warn = []
    part = post.write(_tool_records(25.0), "krl", warnings=warn)          # mass known, centre of gravity not
    assert "$LOAD = {M 25.000" in part and "PLACEHOLDER: centre of gravity of tool S1 unknown" in part
    assert any("centre of gravity" in w for w in warn)
    ur = post.write(_tool_records(25.0, [0.0, 0.0, 180.0]), "urscript")
    assert "set_payload(25.000, [0.000000, 0.000000, 0.180000])" in ur


def test_session_post_rapid_refuses_unknown_payload(tmp_path):
    s = _dome_session(tmp_path, "kr120")
    s.station.spindle = "kr120_example"                      # an example preset without a stated mass
    s.simulate("Main")
    assert program.unknown_payload_tools(s._last.records) == ["W7"]
    with pytest.raises(api.ApiError, match="payload"):
        s.post("Main", "krl", allow_no_collisions=True)
    text = s.post("Main", "krl", allow_no_collisions=True, allow_unknown_payload=True)
    assert "PLACEHOLDER: payload of tool W7 unknown" in text


def test_rapid_declares_each_tooldata_once():
    from lithocam import post
    recs = _tool_records(5.0, [0, 0, 50], [0, 0, 0])
    recs = recs[:2] + [recs[1]] + recs[2:]                               # the same tool mounted twice
    text = post.write(recs, "rapid")
    assert text.count("PERS tooldata t_S1 ") == 1


# ---------------------------------------------------------------- G6: Cartesian read-back against the plan
def _cut_records(robot, tcp_posted, tcp_planned, n=6, mass=5.0):
    """A tool record with `tcp_posted`, then cutting linear moves planned with `tcp_planned` (poses = FK of the
    joints with that TCP). Equal TCPs = a correct program; tool0 planned under a 440 mm TCP = the old wire blank."""
    from lithocam import post
    q0 = np.array(program.HOME[robot.name] if robot.name in program.HOME else [0, -1.2, 1.4, -1.8, -1.57, 0.0])
    recs = [post.Rec("start", {"name": "t"}),
            post.Rec("tool", {"id": "WIRE7", "tcp": np.asarray(tcp_posted).tolist(), "mass": mass,
                              "cog": [0, 0, 100], "inertia": [0, 0, 0]}),
            post.Rec("movej", {"q": q0.tolist()})]
    robot.tcp_offset = np.asarray(tcp_planned, dtype=float)
    for k in range(n):
        q = q0 + np.array([0.02, 0.01, -0.015, 0.01, 0.02, 0.03]) * (k + 1)
        recs.append(post.Rec("movel", {"q": q.tolist(), "pose": robot.tcp(q).tolist(), "cut": True, "v": 5.0}))
    return recs + [post.Rec("end")]


ROBOT_OF = {"urscript": "ur10e", "krl": "kr120", "rapid": "irb6700"}


@pytest.mark.parametrize("dialect", ["urscript", "krl", "rapid"])
def test_cartesian_readback_passes_a_correct_program(dialect):
    robot = program.load_robot(ROBOT_OF[dialect])
    T = np.eye(4)
    T[:3, 3] = [0.01, -0.02, 0.44]
    recs = _cut_records(robot, T, T)
    opts = program.post_options(robot.name, dialect)
    text = program.post.write(recs, dialect, **opts)
    n, bad_text, bad_fk = program.cartesian_readback(robot, recs, text, dialect, opts.get("base_frame"))
    assert n == 6 and not bad_text and not bad_fk


@pytest.mark.parametrize("dialect", ["urscript", "krl", "rapid"])
def test_cartesian_readback_catches_tool0_targets_under_a_440_mm_tool(dialect):
    """The wire-blank defect (HANDOFF_replay_2026-11-15 item 2): targets planned as tool0 poses posted under a tool
    whose TCP is 440 mm out. The joint comments read back equal; the Cartesian check must refuse."""
    robot = program.load_robot(ROBOT_OF[dialect])
    T = np.eye(4)
    T[2, 3] = 0.44
    recs = _cut_records(robot, tcp_posted=T, tcp_planned=np.eye(4))
    st = program.Station(robot=robot.name)
    with pytest.raises(program.PostRefused, match=r"wrong tool or frame.*440\.000 mm"):
        program.write_checked(st, robot, recs, dialect)


def test_cartesian_readback_catches_a_wrong_target_text():
    from lithocam import post
    robot = program.load_robot("kr120")
    T = np.eye(4)
    T[2, 3] = 0.3
    recs = _cut_records(robot, T, T)
    text = post.write(recs, "krl")
    k = text.index("LIN {X ") + len("LIN {X ")
    bad = text[:k] + "1" + text[k:]                         # one X coordinate changed in the text
    _, bad_text, _ = program.cartesian_readback(robot, recs, bad, "krl")
    assert len(bad_text) == 1


def test_kuka_abc_at_the_gimbal_reads_back_by_rotation_matrix():
    from lithocam import post
    for b in (90.0, -90.0):
        R = post._zyx_matrix(30.0, b, 10.0)
        a2, b2, c2 = post.zyx_deg(R)
        assert post.pose_error(post._frame(R, [0, 0, 0]), post._frame(post._zyx_matrix(a2, b2, c2), [0, 0, 0]))[1] \
            < 1e-6


# ---------------------------------------------------------------- G7: the wire-blank tool
@pytest.mark.parametrize("example,dialect", [("wire_turntable_kr120", "krl"), ("wire_turntable_ur10e", "urscript")])
def test_wire_program_posts_tool0_targets_under_a_tool0_tcp(example, dialect):
    """set_tool with a wire tool, then a wire step without a tool parameter (as the statue WireBlank program): the
    tool in force at every wire target is tool0, and the Cartesian read-back (G6) passes. Before the fix the KR120
    example posted its LIN targets 490 mm off (the hx3c spindle TCP), the IRB 6700 statue 440 mm."""
    from pathlib import Path
    from lithocam import post
    from lithocam.studio.core import lc
    root = Path(__file__).resolve().parents[2]
    st = program.Station.load(root / "examples" / "studio" / (example + ".lcs.json"))
    example_cable(st)        # EXAMPLE cable data (tests/cable_example.py)
    for s in st.programs[0].steps:
        if s.kind == "wire_ruled":
            assert not s.params.get("tool")                    # the pattern of the bug: no tool on the wire step
            s.params.update(faces="0", secure_pieces="never", remove_pieces=False)
    robot = program.load_robot(st.robot)
    tools = {t.id: t for t in lc.stone_tool_library().tools}
    ex = program.expand(st, robot, st.programs[0], tools, None)
    assert not ex.errors
    cut = [k for k, r in enumerate(ex.records) if r.kind == "movel" and r.data.get("cut")]
    assert cut
    tool_before = [r for r in ex.records[:cut[0]] if r.kind == "tool"][-1]
    assert np.allclose(tool_before.data["tcp"], np.eye(4)) and tool_before.data["mass"] is None
    recs = program.gate_records(st, ex, allow_unreachable=True, allow_no_collisions=True)
    done = program.write_checked(st, robot, recs, dialect, unreachable_ok=ex.unreachable,
                                 allow_unknown_payload=True)
    assert any(line.startswith("Cartesian targets: PASS") for line in done.readback)
    with pytest.raises(ValueError, match="payload"):          # the bow saw's load is not known: D10 applies
        if dialect != "urscript":
            post.write(recs, dialect)
        else:
            raise ValueError("payload (URScript is not blocked)")


# ---------------------------------------------------------------- G8: program splitting for KRL and RAPID
@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_long_program_splits_into_main_and_parts_at_exact_stops(dialect):
    from lithocam import post
    robot = program.load_robot(ROBOT_OF[dialect])
    T = np.eye(4)
    T[2, 3] = 0.3
    recs = _cut_records(robot, T, T, n=300)
    for k, r in enumerate(recs):                 # every third move blended: a split must not land after those
        if r.kind == "movel" and k % 3:
            r.data["r"] = 0.0005
    with pytest.raises(ValueError, match="write_files"):
        post.write(recs, dialect, max_lines=100)
    files = post.write_files(recs, dialect, max_lines=100)
    assert len(files) >= 4 and all(f.count("\n") <= 100 for f in files)
    names = [post.program_name(f, dialect) for f in files]
    assert names[0] == "t" and names[1:] == ["t_p{}".format(k) for k in range(1, len(files))]
    for k, nm in enumerate(names[1:], start=1):          # main calls every part, in order
        assert ("  {}()".format(nm) if dialect == "krl" else "    {};".format(nm)) in files[0]
    stop = post._krl_stop if dialect == "krl" else post._rapid_stop
    for f in files[1:-1]:                                 # each part ends where the robot stands still
        body = [ln for ln in f.splitlines() if ln.strip() and not ln.strip().startswith(
            ("END", "ENDPROC", "ENDMODULE", "&ACCESS", "DEF ", "MODULE ", "PROC "))]
        assert stop(body[-1])
    text = "".join(files)                                 # read back across the parts
    want = [r.data["q"] for r in recs if r.kind in ("movej", "movel")]
    assert np.allclose(post.joint_targets(text, dialect), want, atol=1e-5)
    n, bad_text, bad_fk = program.cartesian_readback(robot, recs, text, dialect)
    assert n == 300 and not bad_text and not bad_fk


def test_short_program_stays_one_file_under_the_default_limit():
    from lithocam import post
    robot = program.load_robot("irb6700")
    recs = _cut_records(robot, np.eye(4), np.eye(4), n=10)
    assert len(post.write_files(recs, "rapid")) == 1
    assert post.MAX_LINES_DEFAULT == {"krl": 1400, "rapid": 5000}


def test_split_refuses_when_no_exact_stop_fits():
    from lithocam import post
    robot = program.load_robot("kr120")
    recs = _cut_records(robot, np.eye(4), np.eye(4), n=200)
    for r in recs:
        if r.kind == "movel":
            r.data["r"] = 0.0005                            # blended throughout
    with pytest.raises(ValueError, match="stands still"):
        post.write_files(recs, "krl", max_lines=60)


def test_session_post_writes_the_parts_beside_the_main_file(tmp_path):
    s = _dome_session(tmp_path, "kr120")
    s.simulate("Main")
    out = tmp_path / "prog" / "Main.src"
    out.parent.mkdir()
    text = s.post("Main", "krl", path=out, allow_no_collisions=True, options={"max_lines": 200})
    parts = sorted(p.name for p in out.parent.iterdir())
    assert "Main.src" in parts and len(parts) >= 3 and "Main_p1.src" in parts
    assert "Cartesian targets: PASS" in " ".join(s.last_post.readback)
    assert text.count("DEF ") == len(parts)


# ---------------------------------------------------------------- G9: water for wet-only tools (plain water)
WET_CSV = """# test tools; wet_only as in examples/data/statue_tools.csv (coolant ruling 2026-11-16)
id,name,kind,material,bond,grit,source,diameter,flute_length,shank_diameter,stickout,corner_radius,taper_angle,tip_angle,tip_diameter,wet_only,coolant_route
EB10,electroplated ball D10 (test),ball_end_mill,diamond,electroplated,,test,10,30,10,60,0,0,0,0,yes,external
DRY10,ball D10 run dry (test),ball_end_mill,carbide,,,test,10,30,10,60,0,0,0,0,no,
"""


def _wet_session(tmp_path, tool="EB10", cell_io="", material="granite"):
    lib = tmp_path / "tools.csv"
    lib.write_text(WET_CSV, encoding="utf-8")
    stl = tmp_path / "dome.stl"
    write_dome_stl(stl)
    s = api.Session("ur10e", material=material, tool_library=str(lib))
    s.load_part(stl, stock_margin=3.0)
    s.set_work_frame([0.55, 0.15, 0.05])
    s.station.cell_io = cell_io
    p = s.program("Main")
    p.add("set_tool", tool=tool)
    p.add("raster", tool=tool, stepover=8.0, feed=600.0)
    return example_cable(s)


def test_wet_only_column_is_read_from_the_tool_library(tmp_path):
    s = _wet_session(tmp_path)
    assert program.tool_wet_only(s.station) == {"EB10": True, "DRY10": False}


def test_wet_only_tool_without_a_water_output_is_refused(tmp_path):
    s = _wet_session(tmp_path)                                 # no cell I/O: no water output
    s.simulate("Main")
    with pytest.raises(api.ApiError, match="EB10 run wet only.*no cell I/O"):
        s.post("Main", "urscript", allow_no_collisions=True)


def test_wet_only_tool_posts_with_a_water_output(tmp_path):
    s = _wet_session(tmp_path, cell_io="default")             # cells/ur10e_io.json: water on DO 1 (placeholder)
    s.simulate("Main")
    text = s.post("Main", "urscript", allow_no_collisions=True)
    assert "coolant: plain water; wet-only tools EB10" in text
    assert "set_standard_digital_out(1, True)" in text


@pytest.mark.parametrize("tool,material", [("DRY10", "granite"), ("EB10", "hardwood")])
def test_dry_tools_and_non_stone_stations_are_unaffected(tmp_path, tool, material):
    s = _wet_session(tmp_path, tool=tool, material=material)
    s.simulate("Main")
    text = s.post("Main", "urscript", allow_no_collisions=True)
    assert "coolant: plain water" not in text


def test_water_section_without_an_output_action_is_refused(tmp_path):
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    io = json.loads((root / "cells" / "ur10e_io.json").read_text(encoding="utf-8"))
    io["water"] = {"on": [], "off": []}
    f = tmp_path / "io.json"
    f.write_text(json.dumps(io), encoding="utf-8")
    s = _wet_session(tmp_path, cell_io=str(f))
    s.simulate("Main")
    with pytest.raises(api.ApiError, match="no output action"):
        s.post("Main", "urscript", allow_no_collisions=True)


# ---------------------------------------------------------------- G10: D26 schema id, D27 export.py wrapper
def test_robot_schema_id_names_the_repository():
    import json
    from pathlib import Path
    import lithocam.robotlib as rl
    d = json.loads((Path(rl.__file__).parent / "schema.json").read_text(encoding="utf-8"))
    assert d["$id"].startswith("https://github.com/libishm1/lithocam/")


def test_export_is_a_deprecated_wrapper_over_post_write():
    from lithocam import export, post
    qs = [[0.1 * i, -1.0, 1.2, -0.3, 1.5, 0.0] for i in range(4)]
    with pytest.warns(DeprecationWarning, match="post.write"):
        ur = export.urscript(qs, blend=0.002)
    assert np.allclose(post.joint_targets(ur, "urscript"), qs, atol=1e-6)
    assert "r=0.0020" in ur and ur.count("r=0.0000") == 2           # inner points blend, the ends stop
    with pytest.warns(DeprecationWarning):
        k = export.krl(qs, output=12)
    assert np.allclose(post.joint_targets(k, "krl"), qs, atol=1e-6) and "C_PTP" not in k


def test_estimate_uses_timelaw_only():
    import inspect
    from lithocam import estimate, timelaw
    assert estimate._trap is timelaw.trapezoid_time and "except ImportError" not in inspect.getsource(estimate)


def test_studio_issues_list_shows_a_failed_generator_in_red():
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from lithocam.studio import app as A
    ex = program.Expansion([], [], [], ["step 3: Raster failed: boom"],
                           typed_issues=[program.Issue("GEN_FAILED", "error", 2, "step 3: Raster failed: boom")])
    rows = A.issue_rows(ex)
    assert rows[0][0] == "error" and "[GEN_FAILED]" in rows[0][1] and rows[0][2] == 2
    assert len(rows) == 1                     # the untyped copy in `errors` is not listed twice
