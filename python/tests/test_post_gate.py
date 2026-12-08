# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The before-push gate (outputs/2026-11-15/multi_agent_review/ACTION_PLAN.md rulings D9, D10, D11; coolant ruling
2026-11-16): a failed step blocks posting (typed issues), collisions are a recorded choice, blend units, payload,
Cartesian read-back, the wire-blank tool, program splitting and water for wet-only tools."""
import pytest

from cable_example import EXAMPLE_CABLE, FIXTURE_CABLE, example_cable, example_cell  # noqa: E402,F401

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


def test_urscript_with_an_unknown_payload_says_the_payload_setting_is_unverified():
    """Wiresaw fixes 8, finding 5 (audit of round 7): URScript posts a tool without a known payload for the machine
    (ruling D10, pending the owner; not changed here). The header and the warnings now say so in plain words:
    "payload not entered: the controller's payload setting is unverified". Control: a known payload says nothing."""
    from lithocam import post
    want = "payload not entered: the controller's payload setting is unverified (tool(s) S1)"
    for mass in (None, 0.0, float("nan"), True):
        warn = []
        text = post.write(_tool_records(mass), "urscript", warnings=warn)
        lines = text.splitlines()
        assert "# payload not set" in text and "set_payload" not in text, mass          # D10: posted, as before
        assert lines[0].startswith("def ") and lines[1] == "  # WARNING: " + post.PAYLOAD_UNVERIFIED.format("S1"), mass
        assert want in lines[1] and warn == ["WARNING: " + post.PAYLOAD_UNVERIFIED.format("S1")], (mass, warn)
    warn = []
    ok = post.write(_tool_records(25.0, [0.0, 0.0, 180.0]), "urscript", warnings=warn)       # control
    assert "unverified" not in ok and warn == []


def test_session_urscript_post_with_an_unknown_payload_warns_in_the_header_and_the_studio(tmp_path, monkeypatch):
    """The same through Session.post (gate_records, write_checked): the posted header carries the line and
    last_post.warnings (what the studio says after a post) the warning; the post itself is not refused (D10)."""
    import dataclasses
    from lithocam.studio import spindles
    s = _dome_session(tmp_path)
    sp = s.station.spindle_model()                                   # the robot's default preset, mass not entered
    monkeypatch.setitem(spindles.PRESETS, sp.id, dataclasses.replace(sp, mass_kg=0.0, body_masses_kg=None,
                                                                     cog_mm=None))
    s.station.spindle = sp.id
    s.simulate("Main")
    assert program.unknown_payload_tools(s._last.records) == ["W7"]
    text = s.post("Main", "urscript", allow_no_collisions=True)
    line = "# WARNING: " + post_mod().PAYLOAD_UNVERIFIED.format("W7")
    assert line in text and "_SIMONLY" not in text
    assert any("payload not entered: the controller's payload setting is unverified" in w
               for w in s.last_post.warnings), s.last_post.warnings


@pytest.mark.parametrize("name", ["universal_robots", "universal_robots_3d_printing"])
def test_ur_plugin_posts_say_the_payload_is_unverified_with_the_reason(name):
    """Wiresaw fixes 9, finding 6 (audit of round 8): the UR plug-in posts emitted neither the "payload not entered"
    header nor the warning, and a corrupt mass hid its mass_text. Both plug-ins and the native writer now carry the
    line and the warning, with the reason the load data gave. Control: a known payload says nothing."""
    from lithocam import post, posts_compat
    if name not in posts_compat.names():
        pytest.skip("no {} plug-in post".format(name))
    why = "the stated tool load data are not used: the cutter mass_kg is not a finite number above 0 kg ('abc')"
    for mass, item in ((None, "S1"), (0.0, "S1"), ("abc", "S1 ({})".format(why))):
        recs = _tool_records(mass)
        if mass == "abc":
            recs[1].data["mass_text"] = why
        for dialect in (name, "urscript"):
            warn = []
            # a plug-in post is SIMULATION ONLY (owner 2026-12-06: no plug-in is verified for machine use)
            text = post.write(posts_compat.simulation_only(recs, name) if dialect == name else recs, dialect,
                              warnings=warn)
            line = "WARNING: " + post.PAYLOAD_UNVERIFIED.format(item)
            assert line in text and warn.count(line) == 1, (dialect, mass, warn)
    warn = []
    ok = post.write(posts_compat.simulation_only(_tool_records(25.0, [0.0, 0.0, 180.0]), name), name,
                    warnings=warn)                                                             # control
    assert "unverified" not in ok and not any("unverified" in w for w in warn)


def test_export_simulation_keeps_the_payload_warning_and_the_bad_mass(tmp_path, monkeypatch):
    """Wiresaw fixes 9, finding 6: Session.export_simulation dropped the writer's warnings (done.warnings); a
    corrupt spindle mass ("abc") posted "payload not entered" without its reason. The export issues now carry each
    warning (PROGRAM_EXPORT_WARNING) and the header and warning name the bad value."""
    import dataclasses
    from pathlib import Path
    from lithocam.studio import spindles
    s = _dome_session(tmp_path)
    sp = s.station.spindle_model()
    monkeypatch.setitem(spindles.PRESETS, sp.id, dataclasses.replace(sp, mass_kg="abc", body_masses_kg=None,
                                                                     cog_mm=None))
    s.station.spindle = sp.id
    p = s.program("Later")
    p.add("set_tool", tool="W7")
    p.add("movej", target="approach", speed=20.0)
    s.station.machine_until = "Main"
    files = s.export_simulation(tmp_path / "out", collisions=False, allow_no_collisions=True)
    text = Path(files[0]).read_text(encoding="utf-8")
    assert "payload not entered" in text and "('abc')" in text, text[:800]
    w = [i for i in s.simulation_export_issues if i.code == "PROGRAM_EXPORT_WARNING"]
    assert any("payload not entered" in i.message and "('abc')" in i.message for i in w), w
    assert all(i.severity == "warning" for i in w)


def post_mod():
    from lithocam import post
    return post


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
    # the sizes of the kr120_example preset (mass 0: none stated), entered by the test with a TEST fixture source:
    # example sizes refuse a machine post at the gate (owner 2026-12-06), before the writer's payload refusal this
    # test is about
    import json
    from lithocam.studio import spindles
    from cable_example import FIXTURE_NOTE
    s.station.spindle = dict(json.loads(json.dumps(spindles.to_dict(spindles.PRESETS["kr120_example"]))),
                             source=FIXTURE_NOTE)
    assert s.station.spindle_model().mass_kg == spindles.PRESETS["kr120_example"].mass_kg
    s.simulate("Main")
    assert program.unknown_payload_tools(s._last.records) == ["W7"]
    with pytest.raises(api.ApiError, match="payload"):
        s.post("Main", "krl", allow_no_collisions=True)
    text = s.post("Main", "krl", allow_no_collisions=True, allow_unknown_payload=True)
    assert "PLACEHOLDER: payload of tool W7 unknown" in text


def test_session_post_refuses_a_load_outside_the_kr120_load_diagram(tmp_path):
    """Wiresaw fixes 9, finding 1 (audit of round 8): a valid 105 kg spindle at Lz 500 mm posted on a KR120 as a
    machine KRL program; load_diagram was never called at post time. The post gate (gate_records) now checks every
    tool record against the robot's load diagram: refused with the reason and the diagram numbers; a SIMULATION
    ONLY post carries the banner. Control: the default 25 kg spindle posts, with the numbers in the header."""
    from lithocam.studio import spindles
    s = _dome_session(tmp_path, "kr120")
    s.set_generation("KR C4")
    d = spindles.to_dict(spindles.preset("hx3c"))
    d.update(id="big105", mass_kg=105.0, cog_mm=[200.0, 0.0, 500.0], body_masses_kg=None)
    s.station.spindle = d
    s.simulate("Main")
    with pytest.raises(api.ApiError, match="load diagram") as e:
        s.post("Main", "krl", allow_no_collisions=True)
    msg = str(e.value)
    assert "exceeds diagram limit 90.00 kg" in msg and "Lz 500.0 mm, Lxy 200.0 mm" in msg and "Fig. 4-16" in msg
    assert "margin -16.67 %" in msg
    sim = s.post("Main", "krl", allow_no_collisions=True, cable_sim_only=True)
    assert program.LOAD_SIM_BANNER.format("W7") in sim and "_SIMONLY" in sim
    # control: the hx3c sizes are estimated (EXAMPLE, 00d2da1: they block a machine post); entered here by the test
    # with a TEST fixture source, as a user enters the spindle's data-sheet sizes
    from cable_example import FIXTURE_NOTE
    s.station.spindle = dict(spindles.to_dict(spindles.preset("hx3c")), source=FIXTURE_NOTE)
    s.simulate("Main")
    ok = s.post("Main", "krl", allow_no_collisions=True)
    assert "load diagram: tool W7: mass 25.00 kg" in ok and ": ok" in ok and "_SIMONLY" not in ok


def test_load_gate_numbers_and_unknown_loads():
    """load_gate: the KR120 bow as built (81.96 kg, Lz 355.9, Lxy 109.0) passes; the same bow at 105 kg and Lz 500
    mm is refused; a known mass without a CoG cannot be checked and is refused; a mass not known is ruling D10's
    (said, not refused here); a robot without a diagram gets one header line."""
    from lithocam import post
    st = program.Station(robot="kr120")
    T = np.eye(4).tolist()

    def rec(**kw):
        return [post.Rec("tool", dict({"id": "BOW", "tcp": T}, **kw))]
    lines, bad, ref = program.load_gate(st, rec(mass=81.96, cog=[102.2, -38.0, 355.9], inertia=[6.021, 12.618, 8.783]))
    assert not bad and not ref and "Lz 355.9 mm, Lxy 109.0 mm, diagram allows 110.0 kg" in lines[0], lines
    lines, bad, ref = program.load_gate(st, rec(mass=105.0, cog=[200.0, 0.0, 500.0]))
    assert bad == ["BOW"] and "diagram limit 90.00 kg" in ref[0]
    lines, bad, ref = program.load_gate(st, rec(mass=25.0))
    assert bad == ["BOW"] and "centre of gravity are required" in ref[0] and "Lz not known" in ref[0]
    lines, bad, ref = program.load_gate(st, rec(mass=None))
    assert not bad and "not checked (ruling D10)" in lines[0]
    lines, bad, ref = program.load_gate(program.Station(robot="ur10e"), rec(mass=105.0, cog=[0.0, 0.0, 500.0]))
    assert not bad and "none on file for the UR10e" in lines[0]
    lines, bad, ref = program.load_gate(program.Station(robot="irb6700"), rec(mass=250.0, cog=[0.0, 0.0, 100.0]))
    assert bad == ["BOW"] and "IRB 6700" in ref[0]


def _tool(**kw):
    from lithocam import post
    return post.Rec("tool", dict({"id": "BOW", "tcp": np.eye(4).tolist()}, **kw))


def test_a_cog_behind_the_flange_is_refused_never_read_as_lz_0():
    """Wiresaw fixes 10, finding 1 (audit of round 9): _load_numbers clamped a negative Lz to 0 mm, so 115 kg at Lz
    -500 or -1500 mm on the KR120 and 195 kg at Lz -500 mm on the IRB 6700 passed at the full rated mass. No maker
    figure here covers a CoG behind the flange: refused with the reason. Control: the same masses at Lz 0 pass."""
    from lithocam import load_diagram as LD
    for robot, m, z in (("kr120", 115.0, -500.0), ("kr120", 115.0, -1500.0), ("irb6700", 195.0, -500.0),
                        ("kr120", 5.0, -0.5)):
        lines, bad, ref = program.load_gate(program.Station(robot=robot), [_tool(mass=m, cog=[0.0, 0.0, z])])
        assert bad == ["BOW"] and "behind the flange" in ref[0] and "Lz {:.1f} mm".format(z) in ref[0], (robot, ref)
        v = LD.check_load(robot, m, [0.0, 0.0, z])
        assert not v.ok and v.lz_mm == z and v.min_margin is None, v
        assert LD.check_load(robot, m, [0.0, 0.0, 0.0]).ok, robot                           # control


def test_a_corrupt_inertia_refuses_never_dropped_to_not_stated():
    """Wiresaw fixes 10, finding 2 (and planted fault W9_05): post.payload dropped a negative or NaN inertia to None
    and load_gate checked no inertia: 50 kg with inertia [-1, 999, 999] or [nan, 999, 999] passed on the IRB 6700,
    and a gate that ignored even a valid inertia [999, 999, 999] passed every test. The stated inertia now goes to
    check_load as stated. Control: a small valid inertia passes."""
    st = program.Station(robot="irb6700")
    lines, bad, ref = program.load_gate(st, [_tool(mass=50.0, cog=[0.0, 0.0, 100.0], inertia=[999.0, 999.0, 999.0])])
    assert bad == ["BOW"] and "axis-5/tilt inertia" in ref[0], ref
    for J, why in (([-1.0, 999.0, 999.0], "negative moment"), ([float("nan"), 999.0, 999.0], "not finite"),
                   (["a", 1.0, 1.0], "not a number"), ([1.0, 1.0], "inertia_kgm2 is not a number"),
                   (np.eye(3).tolist(), "not three principal moments")):
        lines, bad, ref = program.load_gate(st, [_tool(mass=50.0, cog=[0.0, 0.0, 100.0], inertia=J)])
        assert bad == ["BOW"] and why in ref[0], (J, ref)
    lines, bad, ref = program.load_gate(st, [_tool(mass=50.0, cog=[0.0, 0.0, 100.0], inertia=[1.0, 1.0, 1.0])])
    assert not bad and not ref and ": ok" in lines[0]                                         # control


def test_a_second_record_of_the_same_tool_with_another_load_is_checked():
    """Planted fault W9_07 (audit of round 9): load_gate deduplicated by tool id alone and passed every test, so a
    second tool record of the same id with an overloaded mass went unchecked. Each distinct load is checked."""
    recs = [_tool(mass=25.0, cog=[0.0, 0.0, 100.0]), _tool(mass=105.0, cog=[200.0, 0.0, 500.0]),
            _tool(mass=25.0, cog=[0.0, 0.0, 100.0])]
    lines, bad, ref = program.load_gate(program.Station(robot="kr120"), recs)
    assert bad == ["BOW"] and len(ref) == 1 and "diagram limit 90.00 kg" in ref[0] and len(lines) == 1, (lines, ref)


def test_a_program_without_set_tool_is_checked_with_the_mounted_load(tmp_path):
    """Wiresaw fixes 10, finding 3: load_gate returned nothing for a program with no tool record (no set_tool step),
    so a KR120 movej program with a 105 kg spindle at [200, 0, 500] posted, and a UR10e post lost its "load diagram:
    none on file" line. The mounted spindle (no cutter) or bow saw is checked; a robot without a diagram always gets
    the line. Control: the default 25 kg spindle passes with its numbers."""
    from lithocam import post
    from lithocam.studio import spindles
    move = [post.Rec("movej", {"q": [0.0] * 6})]
    big = spindles.to_dict(spindles.preset("hx3c"))
    big.update(id="big105", mass_kg=105.0, cog_mm=[200.0, 0.0, 500.0], body_masses_kg=None)
    st = program.Station(robot="kr120", spindle=big)
    lines, bad, ref = program.load_gate(st, move)
    assert bad and "big105 (the mounted spindle" in ref[0] and "diagram limit 90.00 kg" in ref[0], ref
    lines, bad, ref = program.load_gate(program.Station(robot="kr120", spindle="hx3c"), move)        # control
    assert not ref and "mass 25.00 kg" in lines[0] and ": ok" in lines[0], lines
    lines, bad, ref = program.load_gate(program.Station(robot="ur10e"), move)
    assert lines[0] == "load diagram: none on file for the UR10e; the payload is not checked against a load diagram"
    assert not bad and not ref and all("not checked (ruling D10)" in ln for ln in lines[1:]), lines   # D10 still
    # a wire_saw station with no set_tool step: the bow's stated load (Station.wire_load) is the mounted load
    wst = program.Station(robot="kr120", wire_load={"tool": "W", "mass_kg": 105.0, "cog_mm": [200.0, 0.0, 500.0]})
    wst.end_effector = str(_bow_file(tmp_path))
    lines, bad, ref = program.load_gate(wst, move)
    assert bad and "W (the mounted bow saw" in ref[0] and "diagram limit 90.00 kg" in ref[0], ref
    # through Session.post: a KR120 program of joint moves only, with the 105 kg spindle
    s = _dome_session(tmp_path, "kr120")
    s.set_generation("KR C4")
    p = s.program("Bare")
    p.add("movej", target="approach", speed=20.0)
    s.station.spindle = big
    s.simulate("Bare")
    assert not [r for r in s._last.records if r.kind == "tool"]
    # since the tool-upright round 9 a motion before the first tool record refuses first (fail closed); the load
    # check of the same records still refuses the mounted 105 kg spindle with the diagram numbers
    with pytest.raises(api.ApiError, match="no tool record with a TCP before this motion"):
        s.post("Bare", "krl", allow_no_collisions=True)
    lines, bad, ref = program.load_gate(s.station, s._last.records)
    assert bad and "big105 (the mounted spindle" in ref[0] and "diagram limit 90.00 kg" in ref[0], ref


def _bow_file(tmp_path):
    from lithocam import endeffector as E
    d = E.from_bow("kr120")
    d["wire"]["diameter_mm"] = 7.0
    E.write(d, tmp_path / "bow.json")
    return tmp_path / "bow.json"


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_a_paged_program_carries_the_load_lines_on_every_file(dialect):
    """Wiresaw fixes 10, finding 4: a split KRL program (max_lines 40) had "load diagram: none on file" on part 1
    only, not on the main program nor parts 2 to N. Every load diagram and payload header line (post.LOAD_HEADER)
    is now on the main program and on every part, once each (the main program had it twice until 2026-12-07). The
    station key line is in the plan's header block, on every file since the paged posts' round 9."""
    from lithocam import post
    recs = [post.Rec("start", {"name": "pg"}),
            post.Rec("comment", {"text": "load diagram: none on file for the X", post.LOAD_HEADER: True}),
            post.Rec("comment", {"text": program.PAYLOAD_SIM_BANNER.format("S1"), post.LOAD_HEADER: True}),
            post.Rec("comment", {"text": "lithocam post gate: station key abc"}),
            post.Rec("tool", {"id": "S1", "tcp": np.eye(4).tolist(), "mass": 5.0, "cog": [0.0, 0.0, 50.0]})]
    recs += [post.Rec("movej", {"q": [0.01 * k] * 6}) for k in range(120)] + [post.Rec("end", {})]
    files = post.write_files(recs, dialect, max_lines=40)
    assert len(files) >= 4 and all(f.count("\n") <= 40 for f in files)
    for f in files:
        assert f.count("load diagram: none on file for the X") == 1 and "payload mass of tool(s) S1" in f, f[:300]
    # paged posts (round 9): the plan's header block, the station key line with it, is on the wrapper and every page
    assert sum("station key abc" in f for f in files) == len(files)


def test_a_post_that_writes_no_comments_is_refused_with_a_payload():
    """Wiresaw fixes 10, finding 5: allen_bradley_logix5000 writes no comment (its RunMessage only logs), so the
    "payload not entered" warning and every payload line were absent from Main.txt. A program with a tool record, a
    payload or load line or a SIMULATION ONLY banner is refused with the reason. Control: a motion-only program
    posts; another plug-in post carries the warning."""
    from lithocam import post, posts_compat
    name = "allen_bradley_logix5000"
    if name not in posts_compat.names():
        pytest.skip("no {} plug-in post".format(name))
    motion = _corner_records()
    assert all(r.kind != "tool" for r in motion)
    # the comment rule is the post's own (adapter.run_post): read through the inspection post_program, since post.write
    # refuses every plug-in machine post first (owner 2026-12-06: no plug-in is verified for machine use)
    assert "payload" not in posts_compat.post_program(motion, name).text()                    # control
    for recs in (_tool_records(None), _tool_records(25.0, [0.0, 0.0, 180.0]),
                 motion[:1] + [post.Rec("comment", {"text": "load diagram: none on file"})] + motion[1:]):
        with pytest.raises(ValueError, match="writes no comments"):
            posts_compat.post_program(recs, name)
    assert "payload not entered" in post.write(posts_compat.simulation_only(_tool_records(None), "universal_robots"),
                                               "universal_robots")
    # wiresaw fixes 11 (survivor adapter 617): a SIMULATION ONLY banner or a plain payload warning, no tool record
    for text in ("SIMULATION ONLY - NOT FOR MACHINING - test", "WARNING: payload not entered (test)",
                 "PLACEHOLDER: payload of the spindle not known"):
        with pytest.raises(ValueError, match="writes no comments"):
            posts_compat.post_program(motion[:1] + [post.Rec("comment", {"text": text})] + motion[1:], name)


# ---------------------------------------------------------------- wiresaw fixes 11: one mounted-payload rule
def _big_spindle():
    from lithocam.studio import spindles
    d = spindles.to_dict(spindles.preset("hx3c"))
    d.update(id="big105", mass_kg=105.0, cog_mm=[200.0, 0.0, 500.0], body_masses_kg=None)
    return d


def _bow_ee(tmp_path, name="bow.json", per_body=None, stated=None):
    from lithocam import endeffector as E
    d = E.from_bow("kr120")
    d["wire"]["diameter_mm"] = 7.0
    if per_body is not None or stated is not None:
        for b in d["bodies"]:
            b.pop("density_kg_m3", None)
            b.pop("mass_kg", None)
            if per_body is not None:
                b["mass_kg"] = per_body
        d["mass"] = dict(stated or {}, source="test")
    E.write(d, tmp_path / name)
    return str(tmp_path / name)


def test_every_mounted_load_is_carried_at_every_motion(tmp_path):
    """Wiresaw fixes 11 (audit of round 10, six live KR120 machine-post bypasses). load_check: the motions before
    the first tool record carry every mounted load (spindle, end effector of any kind with every valid mass case,
    Station.wire_load); a tool record carries its load plus what stays mounted, and posts the combined load.
    1 spindle 105 kg and a passing bow: both carried. 2 a per-body 140 kg bow. 3 a 105 kg spindle-kind end effector
    with the default preset. 4 Station.wire_load without an end effector. 5 a mounted mass not known: listed for the
    D10 refusal. 6 joint moves before a later set_tool. Controls: the 81.96 kg bow alone and a 5 kg tool."""
    from pathlib import Path
    from lithocam import endeffector as E, post
    move = [post.Rec("movej", {"q": [0.0] * 6})]
    lib = Path(E.__file__).parent / "library"
    bow = str(lib / "bow_saw_truss_kr120.json")
    wl = {"tool": "W", "mass_kg": 105.0, "cog_mm": [200.0, 0.0, 500.0]}
    light = post.Rec("tool", {"id": "LIGHT", "tcp": np.eye(4).tolist(), "mass": 5.0, "cog": [0.0, 0.0, 50.0],
                              "mounts": "spindle"})
    lines, bad, ref = program.load_gate(program.Station(robot="kr120", end_effector=bow), move)       # control
    assert not ref and "mass 81.96 kg" in lines[0], lines
    sp = E.from_spindle(__import__("lithocam.studio.spindles", fromlist=["x"]).preset("hx3c"))
    sp["mass"] = {"total_kg": 105.0, "cog_mm": [200.0, 0.0, 500.0], "source": "test"}
    for b in sp["bodies"]:
        b.pop("mass_kg", None)
        b.pop("density_kg_m3", None)
    E.write(sp, tmp_path / "sp.json")
    cases = [("1", program.Station(robot="kr120", spindle=_big_spindle(), end_effector=bow), move, "186.96 kg"),
             ("2", program.Station(robot="kr120", end_effector=_bow_ee(tmp_path, per_body=20.0)), move, "140.00 kg"),
             ("3", program.Station(robot="kr120", end_effector=str(tmp_path / "sp.json")), move, "105.00 kg"),
             ("4", program.Station(robot="kr120", wire_load=wl), move, "105.00 kg"),
             ("6", program.Station(robot="kr120", wire_load=wl, end_effector=_bow_ee(tmp_path, "b6.json")),
              move + [light] + move, "105.00 kg")]
    for tag, st, recs, mass in cases:
        lc = program.load_check(st, recs)
        assert lc.refusals and any(mass in r for r in lc.refusals), (tag, lc.refusals, lc.lines)
    assert E.load(_bow_ee(tmp_path, per_body=20.0)).wire_load("W")["mass_kg"] == 140.0     # every valid case
    # 5: a mounted mass not known (and one that is not a value): listed for ruling D10, never passed silently
    for m in (None, -5.0, float("nan"), "bad"):
        lc = program.load_check(program.Station(robot="kr120", spindle=dict(_big_spindle(), mass_kg=m,
                                                                            cog_mm=None)), move)
        assert lc.mounted_unknown and "big105" in lc.mounted_unknown[0], (m, lc.mounted_unknown)
        assert not lc.refusals and "ruling D10" in lc.lines[0]
    # a tool record that shares the flange with an end effector of kind "other": the combined load is what the
    # record posts. The spindle and the bow are alternative tool holders: a tool record stands for both
    cw = E.from_bow("kr120")
    cw["kind"], cw["id"] = "other", "counterweight"
    del cw["wire"]
    for b in cw["bodies"]:
        b.pop("mass_kg", None)
        b.pop("density_kg_m3", None)
    cw["mass"] = {"total_kg": 20.0, "cog_mm": [0.0, 0.0, 100.0], "source": "test"}
    E.write(cw, tmp_path / "cw.json")
    lc = program.load_check(program.Station(robot="kr120", end_effector=str(tmp_path / "cw.json")),
                            move + [light] + move)
    assert lc.rewrites and abs(lc.rewrites[1]["mass"] - 25.0) < 1e-9, lc.rewrites
    assert "combined with counterweight" in lc.rewrites[1]["cog_text"]
    for st in (program.Station(robot="kr120", spindle="hx3c"), program.Station(robot="kr120", end_effector=bow)):
        assert not program.load_check(st, [light] + move).rewrites                      # the holder it mounts


def test_a_mounted_load_not_known_refuses_the_machine_post_under_d10(tmp_path):
    """Wiresaw fixes 11, bypass 5: a KR120 joint-move program on a spindle whose mass is not entered posted KRL with
    no PLACEHOLDER. The motions before the first tool record get a PAYLOAD_UNKNOWN record: refused unless
    allow_unknown_payload, then a PLACEHOLDER line and a warning, on every file of a split KRL or RAPID post. A tool
    record of unknown mass posted with allow_unknown_payload also has its PLACEHOLDER on every file."""
    from lithocam import post
    s = _dome_session(tmp_path, "kr120")
    s.set_generation("KR C4")
    p = s.program("Bare")
    p.add("movej", target="approach", speed=20.0)
    s.station.spindle = dict(_big_spindle(), mass_kg=None, cog_mm=None)
    s.simulate("Bare")
    # since the tool-upright round 9 a motion before the first tool record is refused (fail closed), with or without
    # allow_unknown_payload: such a program never posts
    for kw in ({}, {"allow_unknown_payload": True}):
        with pytest.raises(api.ApiError, match="no tool record with a TCP before this motion"):
            s.post("Bare", "krl", allow_no_collisions=True, **kw)
    unk = "big105 (the mounted spindle, no cutter): mass not entered"
    # the load check still marks the mounted load before the first tool record (the writer's refusal and PLACEHOLDER)
    lc = program.load_check(s.station, s._last.records)
    assert len(lc.mounted_unknown) == 1 and unk in lc.mounted_unknown[0], lc.mounted_unknown
    for dialect in ("krl", "rapid"):
        head = [post.Rec("start", {"name": "pg"}),
                post.Rec("comment", {"text": post.MOUNTED_UNKNOWN.format(unk), post.LOAD_HEADER: True,
                                     post.PAYLOAD_UNKNOWN: unk})]
        moves = [post.Rec("movej", {"q": [0.01 * k] * 6}) for k in range(120)] + [post.Rec("end", {})]
        with pytest.raises(ValueError, match="allow_unknown_payload"):
            post.write_files(head + moves, dialect, max_lines=40)
        files = post.write_files(head + moves, dialect, max_lines=40, allow_unknown_payload=True)
        assert len(files) >= 4 and all("PLACEHOLDER: payload of big105" in f for f in files), dialect
        tool = [post.Rec("tool", {"id": "S1", "tcp": np.eye(4).tolist(), "mass": None})]
        files = post.write_files(head[:1] + tool + moves, dialect, max_lines=40, allow_unknown_payload=True)
        assert len(files) >= 4 and all("PLACEHOLDER: payload of tool S1" in f for f in files), dialect


def test_round12_release_gate_fixes(tmp_path):
    """Wiresaw fixes 12 (audit of round 11, S2 findings and test gaps). (a) Station.spindle and a 105 kg
    spindle-kind end effector both name the spindle: refused (a set_tool posted the 25 kg preset). (b) a movec
    before the first tool record carries the mounted load. (c) KRL and RAPID plug-in posts refuse a payload not
    known (a tool record or the mounted load) unless allow_unknown_payload (ruling D10). (d) the commentless
    allen_bradley_logix5000 refuses an operator stop or table turn, and each must-carry word alone. (e) URScript
    warns for a mounted load not known. (f) a split post carries the PLACEHOLDER centre of gravity on every file."""
    from lithocam import endeffector as E, post, posts_compat
    from lithocam.studio import spindles
    sp = E.from_spindle(spindles.preset("hx3c"))
    sp["mass"] = {"total_kg": 105.0, "cog_mm": [200.0, 0.0, 500.0], "source": "test"}
    for b in sp["bodies"]:
        b.pop("mass_kg", None)
        b.pop("density_kg_m3", None)
    E.write(sp, tmp_path / "sp.json")
    light = post.Rec("tool", {"id": "LIGHT", "tcp": np.eye(4).tolist(), "mass": 1.0, "cog": [0.0, 0.0, 50.0],
                              "mounts": "spindle"})
    move = [post.Rec("movej", {"q": [0.0] * 6})]
    lc = program.load_check(program.Station(robot="kr120", spindle="hx3c", end_effector=str(tmp_path / "sp.json")),
                            [light] + move)
    assert lc.refusals and "both name the spindle" in lc.refusals[0], lc.refusals                   # (a)
    lc = program.load_check(program.Station(robot="ur10e", spindle="hx3c", end_effector=str(tmp_path / "sp.json")),
                            [light] + move)
    assert lc.refusals and "both name the spindle" in lc.refusals[0]                                # no diagram too
    wl = {"tool": "W", "mass_kg": 105.0, "cog_mm": [200.0, 0.0, 500.0]}
    movec = post.Rec("movec", {"q": [0.0] * 6, "q_via": [0.0] * 6})
    assert program.load_check(program.Station(robot="kr120", wire_load=wl), [movec, light]).refusals   # (b)
    # (a) through the studio: set_tool with the 105 kg spindle-kind file (payload_spindle in mount())
    s = _dome_session(tmp_path, "kr120")
    s.set_generation("KR C4")
    s.station.end_effector = str(tmp_path / "sp.json")
    s.station.spindle = None       # the file is the spindle (fixture_robot entered the default preset: both named it)
    s.simulate("Main")
    w7 =[r for r in s._last.records if r.kind == "tool"]
    assert w7 and post.payload(w7[0].data)[0] >= 105.0, [r.data for r in w7]
    with pytest.raises(api.ApiError, match="load diagram"):
        s.post("Main", "krl", allow_no_collisions=True)
    # (c) the KRL and RAPID plug-ins: ruling D10
    unk = "the mounted spindle: mass not entered"
    mounted = [post.Rec("comment", {"text": post.MOUNTED_UNKNOWN.format(unk), post.PAYLOAD_UNKNOWN: unk})]
    for name in ("kuka_krc4", "abb_rapid_irc5", "abb_rapid_custom_prg"):
        if name not in posts_compat.names():
            continue
        # posted SIMULATION ONLY (no plug-in is verified for machine use, owner 2026-12-06): D10 holds there too
        for recs in (_tool_records(None), _tool_records(-5.0),
                     _corner_records()[:1] + mounted + _corner_records()[1:]):
            recs = posts_compat.simulation_only(recs, name)
            with pytest.raises(ValueError, match="allow_unknown_payload"):
                post.write(recs, name)
            warn = []
            assert "payload not entered" in post.write(recs, name, allow_unknown_payload=True, warnings=warn)
            assert any("payload not entered" in w for w in warn), (name, warn)
        assert post.write(posts_compat.simulation_only(_tool_records(25.0, [0.0, 0.0, 180.0]), name), name)  # control
    s.station.end_effector = ""
    s.station.spindle = dict(spindles.to_dict(spindles.preset("hx3c")), mass_kg=None, cog_mm=None,
                             body_masses_kg=None)
    s.program("Bare").add("movej", target="approach", speed=20.0)
    s.simulate("Bare")
    # a program of motions before any tool record is refused (tool-upright round 9, fail closed), SIMULATION ONLY
    # included, with or without allow_unknown_payload; the D10 rule of the plug-in is checked on records above
    for kw in ({}, {"allow_unknown_payload": True}):
        with pytest.raises(api.ApiError, match="no tool record with a TCP before this motion"):
            s.post("Bare", "kuka_krc4", allow_no_collisions=True, simulation_only=True, sim_only=True, **kw)
    # (d) the commentless post: an operator stop or table turn, and each must-carry word alone
    name = "allen_bradley_logix5000"
    if name in posts_compat.names():
        motion = _corner_records()
        # the post's own comment rule, through the inspection post_program (post.write refuses a plug-in machine post)
        assert posts_compat.post_program(motion, name).text()                                       # control
        for extra in (post.Rec("pause", {"seconds": -1, "text": "check the clamp"}), post.Rec("pause", {"seconds": -1}),
                      post.Rec("table", {"deg": 90.0, "driven": "operator"}), post.Rec("table", {"deg": 90.0})):
            with pytest.raises(ValueError, match="writes no comments"):
                posts_compat.post_program(motion[:2] + [extra] + motion[2:], name)
        for word in ("SIMULATION ONLY", "PAYLOAD", "PLACEHOLDER", "WARNING", "LOAD DIAGRAM", "NOT FOR MACHINING"):
            with pytest.raises(ValueError, match="writes no comments"):
                posts_compat.post_program(motion[:1] + [post.Rec("comment", {"text": "x " + word.lower() + " x"})] +
                                          motion[1:], name)
    # (e) URScript: the mounted load not known is warned (payload_unverified reads PAYLOAD_UNKNOWN)
    warn = []
    text = post.write(_corner_records()[:1] + mounted + _corner_records()[1:], "urscript", warnings=warn)
    assert "payload not entered" in text and any(unk in w for w in warn), warn
    # (f) a split post with allow_placeholder_cog: the PLACEHOLDER centre of gravity on every file
    for dialect in ("krl", "rapid"):
        tool = post.Rec("tool", {"id": "S1", "tcp": np.eye(4).tolist(), "mass": 5.0, "cog": [0.0, 0.0, 50.0],
                                 "cog_case": "placeholder", "cog_text": "estimate"})
        recs = [post.Rec("start", {"name": "pg"}), tool] + [post.Rec("movej", {"q": [0.01 * k] * 6})
                                                            for k in range(120)] + [post.Rec("end", {})]
        files = post.write_files(recs, dialect, max_lines=40, allow_placeholder_cog=True)
        assert len(files) >= 4 and all("PLACEHOLDER: centre of gravity of tool S1" in f for f in files), dialect


def test_load_gate_edges_named_and_checked_once_each():
    """Wiresaw fixes 11 (audit of round 10, edges and survivors load_diagram 487, 499, 588, program 5538, post 1254):
    a corrupt tool mass is named, not "not entered"; Lz -0.01 mm refuses; a CoG behind the flange gives one reason,
    not also "outside the diagram"; on a nominal-CoG diagram it refuses with no margin; the same tool id first
    without and then with a corrupt inertia is checked twice; a RAPID split by max_bytes budgets the load lines."""
    from lithocam import load_diagram as LD, post
    st = program.Station(robot="kr120")
    for m in (-5.0, float("nan"), float("inf"), 10 ** 400, "bad", True):
        lines, bad, ref = program.load_gate(st, [_tool(mass=m, cog=[0.0, 0.0, 100.0])])
        assert "is not a finite number above 0 kg" in lines[0] and "ruling D10" in lines[0], (m, lines)
    lines, bad, ref = program.load_gate(st, [_tool(mass=5.0, cog=[0.0, 0.0, -0.01])])
    assert bad and "behind the flange" in ref[0], ref
    v = LD.check_load("kr120", 50.0, [0.0, 0.0, -10.0])
    assert len(v.refusals) == 1 and "behind the flange" in v.refusals[0] and "outside" not in v.refusals[0]
    nom = LD.LoadDiagram(id="nom", name="nominal test", kind="robot", source="test", figure="test", rated_kg=100.0,
                         nominal_cog_mm=(200.0, 300.0))
    v = LD.check_load(nom, 50.0, [0.0, 0.0, -10.0])
    assert not v.ok and v.min_margin is None and v.worst_utilisation is None, v
    assert LD.check_load(nom, 50.0, [0.0, 0.0, 10.0]).ok                                          # control
    recs = [_tool(mass=50.0, cog=[0.0, 0.0, 100.0]), _tool(mass=50.0, cog=[0.0, 0.0, 100.0], inertia=[-1.0, 9, 9])]
    lines, bad, ref = program.load_gate(program.Station(robot="irb6700"), recs)
    assert bad == ["BOW"] and "negative moment" in ref[0], (lines, ref)
    big = "load diagram: " + "x" * 300
    recs = [post.Rec("start", {"name": "pg"}), post.Rec("comment", {"text": big, post.LOAD_HEADER: True})]
    recs += [post.Rec("movej", {"q": [0.01 * k] * 6}) for k in range(200)] + [post.Rec("end", {})]
    files = post.write_files(recs, "rapid", max_lines=0, max_bytes=3000)
    assert len(files) >= 3 and all(len(f.encode("utf-8")) <= 3000 and big in f for f in files)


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
    # the robot-side data a machine post needs (joint and UR tool acceleration, 2b75b27), entered as a user would
    from cable_example import fixture_robot
    st = fixture_robot(program.Station(robot=robot.name))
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
    example_cable(st)        # TEST fixture data where the example has none (tests/cable_example.py)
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
    # the shipped example holds EXAMPLE link limits and unwind data: refused for the machine, posted SIMULATION ONLY
    # with EXAMPLE VALUES (owner decision 2026-12-06); the targets are this test's subject
    with pytest.raises(program.PostRefused, match="EXAMPLE value, counts as not entered"):
        program.gate_records(st, ex, allow_unreachable=True, allow_no_collisions=True)
    recs = program.gate_records(st, ex, allow_unreachable=True, allow_no_collisions=True, cable_sim_only=True)
    head = [r.data.get("text", "") for r in recs if r.kind == "comment"]
    assert any(t.startswith("EXAMPLE VALUES") for t in head) and any(t.startswith("SIMULATION ONLY") for t in head)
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
    # RAPID (audit 2026-12-06): a part module is <part>_m holding PROC <part>(): a module and its routine never
    # share a name; the main calls the routine
    suffix = post.RAPID_PART_MODULE_SUFFIX if dialect == "rapid" else ""
    assert names[0] == "t" and names[1:] == ["t_p{}{}".format(k, suffix) for k in range(1, len(files))]
    names = [names[0]] + ["t_p{}".format(k) for k in range(1, len(files))]
    if dialect == "rapid":
        assert all("  PROC {}()".format(nm) in f for nm, f in zip(names[1:], files[1:]))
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


def test_session_post_writes_a_paged_program_as_one_folder(tmp_path):
    # owner decision 2026-12-06 (one program folder): the parts are no longer loose beside the main file
    s = _dome_session(tmp_path, "kr120")
    s.simulate("Main")
    out = tmp_path / "prog" / "Main.src"
    out.parent.mkdir()
    text = s.post("Main", "krl", path=out, allow_no_collisions=True, options={"max_lines": 200})
    assert sorted(p.name for p in out.parent.iterdir()) == ["Main"]
    parts = sorted(p.name for p in (out.parent / "Main").iterdir())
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


# ---------------------------------------------------------------- C2 (BQS B4): no posted record outside a limit
def _limit_session(robot):
    s = api.Session(robot)
    return example_cable(s)


@pytest.mark.parametrize("robot", ["ur10e", "kr120", "irb6700"])
@pytest.mark.parametrize("side", [0, 1])
def test_write_checked_refuses_a_joint_beyond_its_limit_and_posts_one_at_it(robot, side):
    from lithocam import post
    s = _limit_session(robot)
    dialect = program.ROBOTS[robot][2]
    lo, hi = s.robot.lower, s.robot.upper
    q0 = np.asarray(program.HOME[robot], float)
    for j in range(len(lo)):
        q = q0.copy()
        q[j] = (hi[j] + 1e-6) if side else (lo[j] - 1e-6)
        recs = [post.Rec("start", {"name": "lim"}), post.Rec("movej", {"q": q0.tolist()}),
                post.Rec("movej", {"q": q.tolist()}), post.Rec("end")]
        with pytest.raises(program.PostRefused, match="axis {} at .* outside its limits".format(j + 1)):
            program.write_checked(s.station, s.robot, recs, dialect, **program.post_options(robot, dialect))
        q[j] = hi[j] if side else lo[j]                   # exactly at the limit: posted unchanged
        recs[2] = post.Rec("movej", {"q": q.tolist()})
        done = program.write_checked(s.station, s.robot, recs, dialect, **program.post_options(robot, dialect))
        back = post.joint_targets(done.text, dialect)
        assert abs(back[1][j] - q[j]) < 1e-5


def test_write_checked_refuses_e1_outside_the_travel_or_without_a_table():
    from lithocam import post
    s = _limit_session("kr120")
    s.station.turntable = {"diameter": 0.8, "height": 0.04, "driven": "e1", "e1_limits_deg": [-90.0, 90.0],
                           "e1_speed_deg_s": 20.0, "e1_max_step_deg": 5.0}      # EXAMPLE E1 data
    q0 = list(program.HOME["kr120"])

    def recs(e1):
        return [post.Rec("start", {"name": "lim", "axes": {"e1": "turntable"}}), post.Rec("movej", {"q": q0, "e1": 0.0}),
                post.Rec("movej", {"q": q0, "e1": e1}), post.Rec("end")]
    with pytest.raises(program.PostRefused, match="E1 at 90.0010 deg, outside the E1 travel"):
        program.write_checked(s.station, s.robot, recs(90.001), "krl")
    program.write_checked(s.station, s.robot, recs(90.0), "krl")                 # at the end of the travel
    s.station.turntable = None
    with pytest.raises(program.PostRefused, match="no turntable in the station"):
        program.write_checked(s.station, s.robot, recs(10.0), "krl")


E1_FULL = {"diameter": 0.8, "height": 0.04, "driven": "e1", "e1_limits_deg": [-90.0, 90.0], "e1_speed_deg_s": 20.0,
           "e1_max_step_deg": 5.0}                                    # EXAMPLE E1 data


def _c2_gate(records, turntable=None, axes=None):
    """gate_records on a kr120 station with every cell datum entered (EXAMPLE values) and a plan holding `records`."""
    from lithocam import post
    st = example_cell(program.Station(robot="kr120", cable_allowance=dict(FIXTURE_CABLE), turntable=turntable, axes=axes,
                                      body_clearance={"shank": 2.0, "holder": 2.0, "spindle": 5.0, "arm": 10.0}))
    # the tool in force before the motions, as a plan writes it (tool-upright round 9: the gate refuses a motion with
    # no tool record with a TCP before it, fail closed)
    tool = post.Rec("tool", {"id": "T1", "tcp": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.2], [0, 0, 0, 1]], "mass": 2.5,
                             "cog": [0.0, 0.0, 50.0]})
    ex = program.Expansion([], [post.Rec("start", {"name": "c2"}), tool] + list(records) + [post.Rec("end")], [],
                           key=program.station_key(st, st.programs[0], True), collisions=True)
    return program.gate_records(st, ex)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("key", ["q", "q_via"])
def test_non_finite_joints_are_refused_on_every_motion_kind(bad, key):
    """Audit 2026-12-05: NaN, +inf and -inf in q or q_via of movej, movel and movec are refused by the post gate and
    by write_checked (never compared away)."""
    from lithocam import post
    q0 = list(program.HOME["kr120"])
    kinds = ("movej", "movel", "movec") if key == "q" else ("movec",)
    for kind in kinds:
        q = list(q0)
        q[2] = bad
        rec = post.Rec(kind, {"q": q0, "q_via": q} if key == "q_via" else {"q": q})
        with pytest.raises(program.PostRefused, match="axis 3 at"):
            _c2_gate([rec])
        assert program.limit_violations(*program._joint_limits("kr120"), [rec])
    s = _limit_session("kr120")
    s.set_generation("KR C4")
    q = list(q0)
    q[2] = bad
    with pytest.raises(program.PostRefused, match="axis 3 at"):
        program.write_checked(s.station, s.robot, [post.Rec("start", {"name": "c2"}), post.Rec("movej", {"q": q}),
                                                   post.Rec("end")], "krl")


def test_movel_and_movec_out_of_limit_joints_and_e1_are_refused():
    """Audit 2026-12-05: the limits hold for movel and movec (q, q_via, e1, e1_via), not only movej."""
    from lithocam import post
    lo, hi = program._joint_limits("kr120")
    q0 = list(program.HOME["kr120"])
    over = list(q0)
    over[0] = float(hi[0]) + 1e-6
    for rec in (post.Rec("movel", {"q": over}), post.Rec("movec", {"q": over, "q_via": q0}),
                post.Rec("movec", {"q": q0, "q_via": over})):
        with pytest.raises(program.PostRefused, match="axis 1 at .* outside its limits"):
            _c2_gate([rec])
    for rec in (post.Rec("movel", {"q": q0, "e1": 90.001}), post.Rec("movec", {"q": q0, "q_via": q0, "e1": -90.001}),
                post.Rec("movec", {"q": q0, "q_via": q0, "e1": 0.0, "e1_via": 90.001})):
        with pytest.raises(program.PostRefused, match="outside the E1 travel"):
            _c2_gate([rec], dict(E1_FULL))
    # at the ends of the travel: no limit violation; the gate then refuses the movec for another reason only (the post
    # validator reads no circular move, fail closed: tool-upright round 9; it passed the gate before that rule)
    at_ends = post.Rec("movec", {"q": q0, "q_via": q0, "e1": -90.0, "e1_via": 90.0})
    assert program.limit_violations(lo, hi, [at_ends], program.Station(robot="kr120", turntable=dict(E1_FULL))) == []
    with pytest.raises(program.PostRefused, match="a motion the post validator does not read"):
        _c2_gate([at_ends], dict(E1_FULL))


@pytest.mark.parametrize("e1", [-90.001, float("nan"), float("inf"), float("-inf")])
def test_e1_below_the_travel_or_not_finite_is_refused(e1):
    from lithocam import post
    q0 = list(program.HOME["kr120"])
    with pytest.raises(program.PostRefused, match="outside the E1 travel"):
        _c2_gate([post.Rec("movej", {"q": q0, "e1": e1})], dict(E1_FULL))
    s = _limit_session("kr120")
    s.set_generation("KR C4")
    s.station.turntable = dict(E1_FULL)
    with pytest.raises(program.PostRefused, match="outside the E1 travel"):
        program.write_checked(s.station, s.robot, [post.Rec("start", {"name": "c2"}),
                                                   post.Rec("movej", {"q": q0, "e1": e1}), post.Rec("end")], "krl")


@pytest.mark.parametrize("driven", ["operator", "io"])
def test_e1_on_a_table_not_driven_as_e1_is_refused(driven):
    """Audit 2026-12-05: a table the operator or a PLC turns has no E1 axis; an E1 value in the records is refused
    (the planner's placeholder travel never stands in for it)."""
    from lithocam import post
    q0 = list(program.HOME["kr120"])
    tt = dict(E1_FULL, driven=driven)
    with pytest.raises(program.PostRefused, match="driven '{}', not as E1".format(driven)):
        _c2_gate([post.Rec("movej", {"q": q0, "e1": 45.0})], tt)
    _c2_gate([post.Rec("movej", {"q": q0, "vj": 0.25})], dict(E1_FULL, driven="operator"))      # no E1 in the records: posted


@pytest.mark.parametrize("e2", [float("nan"), float("inf"), float("-inf"), True])
def test_a_non_finite_e2_is_refused(e2):
    """Audit 2026-12-05: E2 (the printing extruder) is never written as nan or inf (KRL E2, RAPID eax_b)."""
    from lithocam import post
    q0 = list(program.HOME["kr120"])
    with pytest.raises(program.PostRefused, match="E2 .* is not a finite number"):
        _c2_gate([post.Rec("movej", {"q": q0, "e2": e2})], axes={"e2": "extruder"})   # E2 declared (positioner fix 5)
    _c2_gate([post.Rec("movej", {"q": q0, "e2": 12.5, "vj": 0.25})], axes={"e2": "extruder"})
    s = _limit_session("kr120")
    s.set_generation("KR C4")
    with pytest.raises(program.PostRefused, match="E2 .* is not a finite number"):
        program.write_checked(s.station, s.robot, [post.Rec("start", {"name": "c2"}),
                                                   post.Rec("movej", {"q": q0, "e2": e2}), post.Rec("end")], "krl")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_simulate_refuses_non_finite_movej_joints_with_an_api_error(bad):
    s = _limit_session("kr120")
    q = list(np.degrees(program.HOME["kr120"]))
    q[0] = bad
    s.program("Main").add("movej", joints=q)
    with pytest.raises(api.ApiError, match="movej joints .* are not finite numbers"):
        s.simulate("Main", collisions=False)
    ex = program.expand(s.station, s.robot, s.station.programs[0], s._tool_map(), None)   # the planner: step error
    assert any(i.code == "STEP_NOT_READY" and "not finite" in i.message for i in ex.typed_issues)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_targets_and_linear_moves_that_are_not_finite_are_refused_with_an_api_error(bad):
    """Audit 2026-12-05: add_target refuses NaN and inf joints and poses (NaN compares False with every limit);
    Session.simulate refuses a movej to a saved target with non-finite joints and a movel to a non-finite pose (its
    own or its target's) with ApiError, never a raw error or a quiet failed plan; the planner marks such a movel step
    not ready."""
    s = _limit_session("kr120")
    q = list(np.degrees(program.HOME["kr120"]))
    q[0] = bad
    with pytest.raises(api.ApiError, match="joints .* of target 'bad' are not finite numbers"):
        s.add_target("bad", joints=q)
    with pytest.raises(api.ApiError, match="not finite numbers"):
        s.add_target("flag", joints=[True] + list(np.degrees(program.HOME["kr120"]))[1:])
    T = s.robot.tcp(np.asarray(program.HOME["kr120"], float))
    T[0, 3] = bad
    with pytest.raises(api.ApiError, match="pose of target 'bad' is not finite numbers"):
        s.add_target("bad", pose=T)
    assert s.station.target("bad") is None and s.station.target("flag") is None
    s.station.add_target(np.radians(q), T, "", "bad")          # a station file that holds such a target
    s.program("Main").add("movej", target="bad")
    with pytest.raises(api.ApiError, match=r"movej joints \(target 'bad'\) .* are not finite numbers"):
        s.simulate("Main", collisions=False)
    for kw, via in (({"target": "bad"}, r" \(target 'bad'\)"), ({"pose": T.tolist()}, "")):
        s2 = _limit_session("kr120")
        s2.station.add_target(np.radians(q), T, "", "bad")
        s2.program("Main").add("movel", **kw)
        with pytest.raises(api.ApiError, match=r"movel pose{} .* are not finite numbers".format(via)):
            s2.simulate("Main", collisions=False)
        ex = program.expand(s2.station, s2.robot, s2.station.programs[0], s2._tool_map(), None)
        assert any(i.code == "STEP_NOT_READY" and "not a 4x4 matrix of finite" in i.message for i in ex.typed_issues)


@pytest.mark.parametrize("flag", [True, False, np.bool_(True)])
def test_a_bool_joint_or_e1_value_is_refused_never_converted(flag):
    """Audit 2026-12-05: True is not 1 rad or 1 deg. A bool in q, q_via, e1 or e1_via is a limit violation, refused by
    the post gate and by write_checked."""
    from lithocam import post
    q0 = list(program.HOME["kr120"])
    qb = [flag] + q0[1:]
    for rec, tt in ((post.Rec("movej", {"q": qb}), None), (post.Rec("movel", {"q": qb}), None),
                    (post.Rec("movec", {"q": q0, "q_via": qb}), None),
                    (post.Rec("movej", {"q": q0, "e1": flag}), dict(E1_FULL)),
                    (post.Rec("movec", {"q": q0, "q_via": q0, "e1": 0.0, "e1_via": flag}), dict(E1_FULL))):
        bad = program.limit_violations(*program._joint_limits("kr120"), [rec],
                                       program.Station(robot="kr120", turntable=tt))
        assert bad and "not a number" in bad[0], rec
        with pytest.raises(program.PostRefused, match="not a number"):
            _c2_gate([rec], tt)
    s = _limit_session("kr120")
    s.set_generation("KR C4")
    with pytest.raises(program.PostRefused, match="not a number"):
        program.write_checked(s.station, s.robot, [post.Rec("start", {"name": "c2"}), post.Rec("movej", {"q": qb}),
                                                   post.Rec("end")], "krl")
    _c2_gate([post.Rec("movej", {"q": q0, "e1": 0, "vj": 0.25})], dict(E1_FULL))  # an int is a number


def test_a_bool_or_text_joint_or_pose_is_refused_by_the_session_the_planner_and_the_gate():
    """Audit 2026-12-05 round 3: Session.simulate planned inline movej joints [True, ...] and a movel pose of bools
    (ok=True); add_target(pose="bad") and movel(pose="bad") raised a raw ValueError; limit_violations raised a raw
    ValueError on q=["bad", ...]. A bool, a text or a ragged entry is never converted: ApiError in the Session (add,
    add_target, simulate of a station file that holds one), STEP_NOT_READY in the planner, a violation in the gate."""
    from lithocam import post
    s = _limit_session("kr120")
    H = list(np.degrees(program.HOME["kr120"]))
    T = s.robot.tcp(np.asarray(program.HOME["kr120"], float))
    Tb = T != 0
    for bad in ("bad", Tb, Tb.tolist(), [[True] * 4] * 4, [["1"] * 4] * 4, [[1.0] * 4] * 3 + [[1.0] * 3]):
        with pytest.raises(api.ApiError, match="pose must be a 4x4 matrix"):
            s.add_target("b3", pose=bad)
        with pytest.raises(api.ApiError, match="pose must be a 4x4 matrix"):
            s.program("Main").add("movel", pose=bad)
    for bad in ([True] + H[1:], [np.bool_(True)] + H[1:], ["45"] + H[1:], ["bad"] + H[1:], np.array([True] * 6)):
        with pytest.raises(api.ApiError, match="not bools or text"):
            s.program("Main").add("movej", joints=bad)
        with pytest.raises(api.ApiError, match=r"joints .*(not finite numbers|must be a list of)"):
            s.add_target("b5", joints=bad)
    assert s.station.target("b3") is None and s.station.target("b5") is None
    # a station file that holds them (inline step values, past add): simulate refuses, the planner marks the step
    for kind, key, good, bad, planner in (("movej", "joints", H, [True] + H[1:], "not numbers"),
                                          ("movej", "joints", H, "bad", "not numbers"),
                                          ("movel", "pose", T.tolist(), Tb.tolist(), "not a 4x4 matrix of finite"),
                                          ("movel", "pose", T.tolist(), "bad", "not a 4x4 matrix of finite")):
        s2 = _limit_session("kr120")
        s2.program("Main").add(kind, **{key: good})
        s2.station.programs[0].steps[-1].params[key] = bad
        with pytest.raises(api.ApiError, match=r"{} {} .* are not finite numbers".format(kind, key)):
            s2.simulate("Main", collisions=False)
        ex = program.expand(s2.station, s2.robot, s2.station.programs[0], s2._tool_map(), None)
        assert any(i.code == "STEP_NOT_READY" and planner in i.message for i in ex.typed_issues), (kind, bad)
    # the gate: a text, None or a list in q or q_via is a violation, never a raw ValueError
    q0 = list(program.HOME["kr120"])
    for q in (["bad"] + q0[1:], ["0.1"] + q0[1:], [None] + q0[1:], [[0.1, 0.2]] + q0[1:]):
        for rec in (post.Rec("movej", {"q": q}), post.Rec("movec", {"q": q0, "q_via": q})):
            bad = program.limit_violations(*program._joint_limits("kr120"), [rec], program.Station(robot="kr120"))
            assert bad and "not a number" in bad[0], (rec, bad)
            with pytest.raises(program.PostRefused, match="not a number"):
                _c2_gate([rec])


@pytest.mark.parametrize("dialect", ["", "kuka_krc4"])
def test_session_post_refuses_a_joint_move_step_beyond_a_limit(dialect):
    s = _limit_session("kr120")
    q = list(np.degrees(program.HOME["kr120"]))
    q[0] = float(np.degrees(s.robot.upper[0])) + 5.0     # a movej step takes joints as given (no limit check)
    s.program("Main").add("movej", joints=q)
    r = s.simulate("Main", collisions=False)
    # the planner refuses it already (merged dev/enclosure-cone check: "takes axis 1 to 190.0 deg"); the post refuses it
    assert any("axis 1 to 190.0 deg, outside its limits" in e for e in r.errors), r.errors
    with pytest.raises(api.ApiError, match="axis 1 (at 190.0000|to 190.0) deg, outside its limits"):
        s.post("Main", dialect, allow_no_collisions=True)


def test_older_program_note_names_the_file_and_its_numbered_parts(tmp_path):
    """Owner 2026-12-05: a refused post deletes nothing; it names an older program at the target path and its
    numbered parts (<stem>_p<k>, <program>_p<k>) with their file times."""
    import datetime
    import os
    assert program.older_program_note(tmp_path / "Main.src", "Main") == ""
    assert program.older_program_note(None) == "" and program.older_program_note(tmp_path / "no" / "x.src") == ""
    for n in ("Main.src", "Main_p1.src", "Rough_p2.src", "Main_p1.dat", "Main_px.src", "Other.src", "Main_p12.src"):
        (tmp_path / n).write_text("old\n", encoding="utf-8")
    t = datetime.datetime(2026, 12, 1, 8, 30, 5).timestamp()
    os.utime(tmp_path / "Main.src", (t, t))
    note = program.older_program_note(tmp_path / "Main.src", "Rough")
    assert note.startswith("Nothing was written. An older program from 2026-12-01 08:30:05 is still at {}; it does "
                           "not match this plan.".format(tmp_path / "Main.src"))
    named = [n for n in ("Main_p1.src", "Main_p12.src", "Rough_p2.src") if str(tmp_path / n) in note]
    assert len(named) == 3 and note.count("An older program from") == 4
    assert all(str(tmp_path / n) + ";" not in note for n in ("Main_p1.dat", "Main_px.src", "Other.src"))
    (tmp_path / "Main.src").unlink()
    assert program.older_program_note(tmp_path / "Main.src", "").count("An older program") == 2   # parts only


@pytest.mark.parametrize("dialect", ["", "kuka_krc4"])
def test_session_post_refusal_names_an_older_program_at_the_path_and_keeps_it(tmp_path, dialect):
    """Owner 2026-12-05: Session.post refused (a joint beyond its limit) with `path` at an older program and its
    part: nothing is written or deleted, and the ApiError says so with the file time."""
    s = _limit_session("kr120")
    q = list(np.degrees(program.HOME["kr120"]))
    q[0] = float(np.degrees(s.robot.upper[0])) + 5.0
    s.program("Main").add("movej", joints=q)
    assert any("outside its limits" in e for e in s.simulate("Main", collisions=False).errors)   # the planner refuses
    old, part = tmp_path / "Main.src", tmp_path / "Main_p1.src"
    old.write_text("DEF Main()\nEND\n", encoding="utf-8")
    part.write_text("DEF Main_p1()\nEND\n", encoding="utf-8")
    with pytest.raises(api.ApiError) as e:
        s.post("Main", dialect, path=old, allow_no_collisions=True)
    msg = str(e.value)
    assert "outside its limits" in msg and "Nothing was written. An older program from " in msg
    assert "is still at {}; it does not match this plan.".format(old) in msg and str(part) in msg
    assert old.read_text(encoding="utf-8") == "DEF Main()\nEND\n" and part.exists()
    with pytest.raises(api.ApiError) as e:                 # no older file: no note
        s.post("Main", dialect, path=tmp_path / "new" / "Main.src", allow_no_collisions=True)
    assert "Nothing was written" not in str(e.value)


# ---------------------------------------------------------------- C5 (BQS B7): E1 data and body clearance required
def _gate_station(**kw):
    st = example_cell(program.Station(robot="kr120", cable_allowance=dict(FIXTURE_CABLE), **kw))   # EXAMPLE cell setup
    ex = program.Expansion([], [], [], key=program.station_key(st, st.programs[0], True), collisions=True)
    from lithocam import post
    ex.records = [post.Rec("start", {"name": "P1"})]
    return st, ex


E1_TABLE = {"diameter": 0.8, "height": 0.04, "driven": "e1"}
CLEAR = {"shank": 2.0, "holder": 2.0, "spindle": 5.0, "arm": 10.0}            # EXAMPLE body clearance, mm


def test_empty_turntable_e1_data_refuses_the_machine_post_and_names_the_field():
    for keys, label in ((("e1_limits_deg", "e1_speed_deg_s", "e1_max_step_deg"), "E1 travel, low"),
                        (("e1_speed_deg_s", "e1_max_step_deg"), "E1 speed"), (("e1_max_step_deg",), "E1 largest step")):
        tt = dict(E1_TABLE, e1_limits_deg=[-200.0, 200.0], e1_speed_deg_s=20.0, e1_max_step_deg=5.0)
        for k in keys:
            tt.pop(k)
        st, ex = _gate_station(turntable=tt, body_clearance=CLEAR)
        with pytest.raises(program.PostRefused) as e:
            program.gate_records(st, ex)
        assert e.value.place == ("station", {"label": label}) and e.value.sim_only
        assert all(k in str(e.value) for k in keys) and "PLACEHOLDER" in str(e.value)
        recs = program.gate_records(st, ex, cable_sim_only=True)          # simulation only: posted with the banner
        assert recs[1].data["text"] == program.E1_SIM_BANNER and recs[0].data["name"] == "P1_SIMONLY"
        assert any(r.data.get("text", "").startswith("WARNING: the turntable E1 ") for r in recs[2:])
    tt = dict(E1_TABLE, e1_limits_deg=[-200.0, 200.0], e1_speed_deg_s=20.0, e1_max_step_deg=5.0)
    st, ex = _gate_station(turntable=tt, body_clearance=CLEAR)
    recs = program.gate_records(st, ex)                                   # all entered: posted for the machine
    assert recs[0].data["name"] == "P1" and not any("SIMULATION ONLY" in r.data.get("text", "") for r in recs[1:])
    st, ex = _gate_station(turntable=dict(E1_TABLE, driven="operator"), body_clearance=CLEAR)
    program.gate_records(st, ex)                                          # an operator table needs no E1 data


@pytest.mark.parametrize("key,value", [("e1_speed_deg_s", float("nan")), ("e1_speed_deg_s", float("inf")),
                                       ("e1_speed_deg_s", True), ("e1_max_step_deg", float("nan")),
                                       ("e1_max_step_deg", float("inf")), ("e1_max_step_deg", True),
                                       ("e1_limits_deg", [float("-inf"), float("inf")]),
                                       ("e1_limits_deg", [-90.0, float("nan")]), ("e1_limits_deg", [False, 90.0]),
                                       ("e1_limits_deg", [-90.0, 0.0, 90.0]), ("e1_speed_deg_s", "fast"),
                                       ("e1_max_step_deg", [5.0]), ("e1_limits_deg", 90),
                                       ("e1_limits_deg", "-90, 90"), ("e1_limits_deg", ["-90", 90.0])])
def test_e1_settings_that_are_not_finite_numbers_are_refused(key, value):
    """Audit 2026-12-05: check_table refuses NaN, inf and bool E1 values and an infinite travel (planning errors
    and the post gate), never converts them."""
    tt = dict(E1_TABLE, e1_limits_deg=[-200.0, 200.0], e1_speed_deg_s=20.0, e1_max_step_deg=5.0)
    st, ex = _gate_station(turntable=tt, body_clearance=CLEAR)
    assert program.check_table(st)[1] == [] and program.check_table(st)[0] == "e1"
    program.gate_records(st, ex)                                          # the valid table posts
    tt[key] = value
    st, ex = _gate_station(turntable=tt, body_clearance=CLEAR)
    mode, errs, _ = program.check_table(st)
    assert errs and key in errs[0] and "finite number" in errs[0]
    with pytest.raises(program.PostRefused, match="turntable E1: {}".format(key)):
        program.gate_records(st, ex)
    with pytest.raises(program.PostRefused, match="turntable E1"):
        program.gate_records(st, ex, cable_sim_only=True)                 # not "not entered": no simulation post


@pytest.mark.parametrize("driven", ["operator", "io"])
def test_table_values_of_the_wrong_type_are_refused_with_a_reason_in_every_mode(driven):
    """Audit 2026-12-05: check_table checks the entered table values by type before reading any, in every mode: a
    text, a non-iterable travel or a table that is not a dict is a "turntable E1:" error (no raw ValueError or
    TypeError), refused by the post gate and named by limit_violations."""
    from lithocam import post
    q0 = list(program.HOME["kr120"])
    for tt in (dict(E1_TABLE, driven=driven, e1_speed_deg_s="fast"), dict(E1_TABLE, driven=driven, e1_limits_deg=90),
               "e1 table"):
        st, ex = _gate_station(turntable=tt, body_clearance=CLEAR)
        mode, errs, _ = program.check_table(st)
        assert mode == "operator" and errs and errs[0].startswith("turntable E1:"), tt
        with pytest.raises(program.PostRefused, match="turntable E1:"):
            program.gate_records(st, ex)
        bad = program.limit_violations(*program._joint_limits("kr120"), [post.Rec("movej", {"q": q0})], st)
        assert bad and bad[0].startswith("turntable E1:")
        assert program.cell_data_missing(st) == []                       # a refused value, not data not entered


@pytest.mark.cable_stub          # TEST SHORTCUT under test: it must not hide E1 data that is partly entered
def test_the_cable_stub_runs_the_real_e1_rule_when_any_e1_value_is_entered():
    st = program.Station(robot="kr120", turntable=dict(E1_TABLE, e1_speed_deg_s=20.0), body_clearance=CLEAR)
    assert program.table_e1_missing(st) == ["e1_limits_deg", "e1_max_step_deg"]
    assert [m[0] for m in program.cell_data_missing(st)] == ["e1"]
    st.turntable = dict(E1_TABLE)                                        # nothing entered: the shortcut
    assert program.table_e1_missing(st) == []


def test_a_simulation_only_export_carries_the_simulation_only_banner():
    """Audit 2026-12-05: gate_records(simulation_only=True) puts a SIMULATION ONLY banner first in the header and
    SIMONLY once on the program name, with and without missing cell data."""
    st, ex = _gate_station(body_clearance=CLEAR)
    ex.simulated_only = "simulated only, not posted (machine_until = Rough): left for hand finishing"
    recs = program.gate_records(st, ex, simulation_only=True)
    assert recs[1].data["text"] == program.SIMULATION_ONLY_BANNER and recs[0].data["name"] == "P1_SIMONLY"
    st, ex2 = _gate_station(body_clearance=None)
    ex2.simulated_only = ex.simulated_only
    recs = program.gate_records(st, ex2, simulation_only=True)
    assert [r.data["text"] for r in recs[1:3]] == [program.SIMULATION_ONLY_BANNER, program.CLEARANCE_SIM_BANNER]
    assert recs[0].data["name"] == "P1_SIMONLY"
    with pytest.raises(program.PostRefused, match="no body clearance"):
        program.gate_records(st, ex2.__class__([], ex2.records, [], key=ex2.key, collisions=True))


def test_empty_body_clearance_refuses_the_machine_post_and_names_the_field():
    for value, unset in ((None, "shank, holder, spindle, arm"), ({"arm": 10.0}, "shank, holder, spindle")):
        st, ex = _gate_station(body_clearance=value)
        with pytest.raises(program.PostRefused, match="no body clearance is entered for " + unset) as e:
            program.gate_records(st, ex)
        assert e.value.place == ("station", {"name": "body_clearance"}) and e.value.sim_only
        recs = program.gate_records(st, ex, cable_sim_only=True)
        assert recs[1].data["text"] == program.CLEARANCE_SIM_BANNER and recs[0].data["name"] == "P1_SIMONLY"
    st, ex = _gate_station(body_clearance={"shank": 0.0, "holder": 0.0, "spindle": 0.0, "arm": 0.0})
    program.gate_records(st, ex)                                          # 0 mm entered is a value


def test_cable_e1_and_body_clearance_missing_together_list_every_one():
    st = program.Station(robot="kr120", turntable=dict(E1_TABLE))
    ex = program.Expansion([], [], [], key=program.station_key(st, st.programs[0], True), collisions=True)
    from lithocam import post
    ex.records = [post.Rec("start", {"name": "P1"})]
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st, ex)
    assert e.value.place[1]["name"].startswith("cable_")
    assert "turntable E1" in str(e.value) and "no body clearance" in str(e.value)
    recs = program.gate_records(st, ex, cable_sim_only=True)
    texts = [r.data["text"] for r in recs[1:4]]
    assert texts == [program.CABLE_SIM_BANNER, program.E1_SIM_BANNER, program.CLEARANCE_SIM_BANNER]


def test_session_post_without_body_clearance_plans_and_is_refused(tmp_path):
    s = _dome_session(tmp_path)
    s.station.body_clearance = None
    r = s.simulate("Main")
    assert r.expansion.key                                                  # planned (at 0 mm, for simulation)
    with pytest.raises(api.ApiError, match="no body clearance is entered"):
        s.post("Main", "urscript", allow_no_collisions=True)


# ---------------------------------------------------------------- C9 (BQS B5): plan key, inputs digest, version
def test_posted_header_names_the_plan_key_the_inputs_digest_and_the_version(tmp_path):
    import lithocam
    s = _dome_session(tmp_path)
    r = s.simulate("Main")
    dig = program.inputs_digest(s.station)
    assert r.expansion.inputs_digest == dig and len(dig) == 64
    text = s.post("Main", "urscript", allow_no_collisions=True)
    head = "\n".join(text.splitlines()[:60])
    assert "station key {}".format(r.expansion.key) in head
    assert "inputs digest sha256 {}".format(dig) in head and "taken at the post" not in head
    assert "lithocam version {}".format(lithocam.__version__) in head


def _key_as_now(s, ex):
    """The plan's station key made the station's key now: the station key holds the input files' bytes since the
    enclosure merge (2026-12-06), so it refuses first; this reaches the inputs digest behind it (a second layer)."""
    ex.key = program.station_key(s.station, s.station.programs[0], bool(ex.collisions))


def test_an_input_file_changed_since_the_plan_is_refused(tmp_path):
    s = _dome_session(tmp_path)
    r = s.simulate("Main")
    before = program.inputs_digest(s.station)
    with open(s.station.part_path, "ab") as f:
        f.write(b"\n")                                                     # the part file changed, not its path
    assert program.inputs_digest(s.station) != before
    # the plan is stale for the session (its station key holds the part file's bytes since the enclosure merge) ...
    with pytest.raises(api.ApiError, match="the given result is stale"):
        s.post("Main", "urscript", result=r, allow_no_collisions=True)
    with pytest.raises(program.PostRefused, match="the station or the program changed since the plan"):
        program.gate_records(s.station, r.expansion, allow_no_collisions=True)
    # ... and by its inputs digest at the gate when the key alone would not see it
    _key_as_now(s, r.expansion)
    with pytest.raises(program.PostRefused, match="an input file of the plan changed"):
        program.gate_records(s.station, r.expansion, allow_no_collisions=True)


def test_a_saved_result_keeps_its_inputs_digest_and_is_refused_after_an_input_changed(tmp_path):
    """Audit 2026-12-05: a result file saves the plan's inputs digest and loads it back; Session.post refuses the
    loaded result once the part file's bytes changed. Since the enclosure merge (2026-12-06) open_result sees the
    change too (the station key holds the files' bytes): stale, replayed only with allow_stale and never posted."""
    s = _dome_session(tmp_path)
    ex = s.simulate("Main").expansion
    p = s.save_result("Main", path=tmp_path / "r.lcr.npz")
    loaded = s.open_result(p)
    assert loaded.expansion.inputs_digest == ex.inputs_digest and len(ex.inputs_digest) == 64
    text = s.post("Main", "urscript", result=loaded.expansion, allow_no_collisions=True)
    assert "inputs digest sha256 {}".format(ex.inputs_digest) in text and "taken at the post" not in text
    with open(s.station.part_path, "ab") as f:
        f.write(b"\n")
    with pytest.raises(api.ApiError, match="stale result"):
        s.open_result(p)
    loaded = s.open_result(p, allow_stale=True)
    assert loaded.stale and loaded.expansion.inputs_digest == ex.inputs_digest
    with pytest.raises(api.ApiError, match="the given result is stale"):
        s.post("Main", "urscript", result=loaded.expansion, allow_no_collisions=True)
    _key_as_now(s, loaded.expansion)                       # the inputs digest behind the key (second layer)
    with pytest.raises(program.PostRefused, match="an input file of the plan changed"):
        program.gate_records(s.station, loaded.expansion, allow_no_collisions=True)


def test_gate_records_refuses_a_plan_whose_station_changed_since(tmp_path):
    """Audit 2026-12-05: gate_records compares the plan's station key with the station's now, not only that it has
    one. The work frame moved by 0.5 m after the plan: refused; the plan of the station as it is: posted."""
    s = _dome_session(tmp_path)
    ex = s.simulate("Main").expansion
    prog = s.station.programs[0]
    program.gate_records(s.station, ex, allow_no_collisions=True)
    program.gate_records(s.station, ex, allow_no_collisions=True, prog=prog)
    s.station.work_xyz = [v + (0.5 if k == 0 else 0.0) for k, v in enumerate(s.station.work_xyz)]
    for kw in ({}, {"prog": prog}):
        with pytest.raises(program.PostRefused, match="the station or the program changed since the plan"):
            program.gate_records(s.station, ex, allow_no_collisions=True, **kw)


def test_every_input_file_of_the_plan_is_in_the_inputs_digest(tmp_path, monkeypatch):
    """Audit 2026-12-05: the inputs digest covers every file a plan reads; a change of the bytes of any one changes
    it. Robot model (URDF), tool library, cell I/O, end effector and its mesh body, ruled faces, part model source
    and a fixture mesh."""
    import json
    import shutil
    cells = tmp_path / "cells"
    cells.mkdir()
    shutil.copy(program.CELLS / program.ROBOTS["kr120"][1], cells / program.ROBOTS["kr120"][1])
    monkeypatch.setattr(program, "CELLS", cells)
    files = {}
    for name in ("tools.csv", "io.json", "ruled.json", "ee_body.stl", "source.stl", "fixture.stl"):
        files[name] = tmp_path / name
        files[name].write_text(name, encoding="utf-8")
    files["ee.json"] = tmp_path / "ee.json"
    files["ee.json"].write_text(json.dumps({"bodies": [{"name": "b", "shape": "mesh", "file": "ee_body.stl"}]}),
                                encoding="utf-8")
    st = program.Station(robot="kr120", tool_library=str(files["tools.csv"]), cell_io=str(files["io.json"]),
                         ruled_path=str(files["ruled.json"]), end_effector=str(files["ee.json"]),
                         part_model={"version": 1, "units": "mm", "modifiers": [],
                                     "source": {"kind": "file", "params": {"path": str(files["source.stl"])}}},
                         fixtures=[{"name": "f", "mesh": str(files["fixture.stl"]), "origin": {"xyz": [0, 0, 0]}}])
    roles = [w for w, _ in program._input_files(st)]
    assert {"tool_library", "cell_io", "ruled_path", "end_effector", "end_effector body 0", "part_model 0 path",
            "fixture 0 mesh", "robot_model"} <= set(roles)
    for f in [cells / program.ROBOTS["kr120"][1]] + list(files.values()):
        before = program.inputs_digest(st)
        with open(f, "ab") as h:
            h.write(b"\n")                                               # the bytes changed, not the path
        assert program.inputs_digest(st) != before, f.name


def test_the_inputs_digest_walks_the_whole_model_stack(tmp_path):
    """Audit 2026-12-05: every file of the model stack is in the inputs digest at any depth: an extrude outline from an
    SVG or DXF file, a boolean's operand sub-model (its source file, its own modifiers' files and their operands), and
    the gate refuses the plan after any one of them changed."""
    from lithocam import post
    files = {n: tmp_path / n for n in ("outline.svg", "operand.stl", "inner.dxf", "relief.png", "deep.stl")}
    for n, f in files.items():
        f.write_text(n, encoding="utf-8")
    deep = {"source": {"kind": "file", "params": {"path": str(files["deep.stl"])}}, "modifiers": []}
    operand = {"source": {"kind": "file", "params": {"path": str(files["operand.stl"])}}, "modifiers": [
        {"kind": "relief", "params": {"image": str(files["relief.png"]), "depth": 1.0}},
        {"kind": "boolean", "params": {"op": "union", "operand": {
            "source": {"kind": "extrude", "params": {"outline": str(files["inner.dxf"]), "height": 5.0}},
            "modifiers": [{"kind": "boolean", "params": {"op": "difference", "operand": deep}}]}}}]}
    st = program.Station(robot="kr120", cable_allowance=dict(FIXTURE_CABLE), body_clearance=CLEAR, part_model={
        "version": 1, "units": "mm", "source": {"kind": "extrude", "params": {"outline": str(files["outline.svg"]),
                                                                                "height": 10.0}},
        "modifiers": [{"kind": "boolean", "params": {"op": "difference", "operand": operand}}]})
    example_cell(st)                                   # the EXAMPLE cell setup data a machine post needs (2026-12-06)
    got = {p for _, p in program._input_files(st)}
    assert {str(f) for f in files.values()} <= got
    assert "10.0" not in got and "difference" not in got                 # numbers and words are not files
    for f in files.values():
        ex = program.Expansion([], [post.Rec("start", {"name": "P1"})], [],
                               key=program.station_key(st, st.programs[0], True), collisions=True)
        ex.inputs_digest = program.inputs_digest(st)
        program.gate_records(st, ex)                                     # unchanged: posted
        with open(f, "ab") as h:
            h.write(b"\n")
        # refused: by the station key where it holds the file's bytes (enclosure merge 2026-12-06), else by the digest
        with pytest.raises(program.PostRefused, match="an input file of the plan changed|the station or the program "
                                                      "changed since the plan"):
            program.gate_records(st, ex)
        # and the inputs digest covers every file on its own (the key made the station's now)
        ex.key = program.station_key(st, st.programs[0], True)
        with pytest.raises(program.PostRefused, match="an input file of the plan changed"):
            program.gate_records(st, ex)
