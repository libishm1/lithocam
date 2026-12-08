# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The cell setup (studio.cell_setup): the readiness checklist drives the post gate (one source of truth), every
starter value is on the safe side of what it replaces, starters are never taken for measured and are bannered on posts,
and the .lcc.json cell file round-trips. Planted faults: a checklist and a gate that disagree, a starter posted without
its banner, a starter treated as measured, a missing enter-or-teach item that does not block the post."""
import types

import pytest

from lithocam import post
from lithocam.studio import cell_limits, cell_setup as cs, enclosure, link_limits, program, sheet, upright
from cable_example import fixture_robot  # noqa: E402

UNWIND = {"pose_deg": [0.0, -90.0, 90.0, -90.0, -90.0, 0.0], "spindle_rundown_s": 8.0, "note": "taught"}


def fake_ex(st=None):
    """An expansion the gate can read without planning: a start and one link move at 10 % speed; the plan of st`n    as it is now (its station key), checked without collisions."""
    return types.SimpleNamespace(
        mode="prove", simulated_only="", key=program.station_key(st, st.programs[0], False) if st else "k" * 40, origin="", cable=None, has_errors=False, errors=[], segments=[],
        typed_issues=[], unreachable=0, collisions=False, stats={}, cell_warnings=[],
        records=[post.Rec("start", {"name": "p"}),
                 # the tool in force, as a plan writes it (the gate refuses a motion without a tool record with a TCP,
                 # tool-upright round 9; the load diagram needs the mass and centre of gravity)
                 post.Rec("tool", {"id": "T1", "tcp": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.2], [0, 0, 0, 1]],
                                   "mass": 2.5, "cog": [0.0, 0.0, 50.0]}),
                 # a pose with the tool straight down and the wrist inside the starter cable window (UR10e: |axis 4 +
                 # axis 6| 60 deg; KR120: axis 5 90 deg): the cell's tool-direction cone and wrist limits hold on it
                 post.Rec("movej", {"q": [0.0, -1.5708, 1.5708, 0.0, 1.5708, 0.0] if getattr(st, "robot", "") == "kr120"
                                    else [0.0, -1.5708, 1.0472, -1.0472, -1.5708, 0.0], "vj": 0.1})])


def station(robot="ur10e", setup=True, **kw):
    st = program.Station(robot=robot, **kw)
    if setup:
        cs.ensure_record(st)
    return st


def ready_station(robot="ur10e"):
    """Every required item entered (starters for those that have one)."""
    st = station(robot)
    cs.accept_starters(st)
    st.unwind = dict(UNWIND)
    # the joint acceleration and the spindle entered as a user would (TEST fixture values, cable_example.fixture_robot)
    fixture_robot(st)
    # stated: no enclosure body (bodies need the swept pass of a planned cell, which a gate-only test has not)
    cs.state_no_enclosure(st, "area scanners, no fence")
    if robot == "kr120":
        from lithocam import controller
        st.controller = controller.set_generation(controller.of_station(st), "KR C4")
    return st


def post_gate(st, sim=False):
    return program.gate_records(st, fake_ex(st), allow_no_collisions=True, cable_sim_only=sim)


def comments(recs):
    return [r.data.get("text", "") for r in recs if r.kind == "comment"]


# ------------------------------------------------------------------ the checklist
def test_items_and_sections():
    items = cs.checklist(station())
    keys = [i.key for i in items]
    assert keys == ["robot", "joint_accel", "controller_generation", "cable_allowance", "body_clearance", "axes", "e1_data",
                    "positioner_pose", "link_limits", "unwind_pose", "spindle_rundown", "home", "enclosure", "cone",
                    "spindle"]
    assert {i.section for i in items} == {k for k, _ in cs.SECTIONS}
    assert all(i.how for i in items)


def test_summary_counts_and_names_missing():
    st = station()
    s = cs.summary(cs.checklist(st))
    assert s.startswith("1 of 10 ready for machine posts; missing: ")      # joint accel, spindle: EXAMPLE
    for word in ("cable allowance", "unwind pose", "enclosure"):
        assert word in s


def test_robot_data_sheet_source_named():
    it = cs.checklist(station())[0]
    assert it.state == cs.READY and it.kind == "data sheet" and it.source.startswith("from urdf ur10e.urdf")


@pytest.mark.generation_unset
def test_generation_needed_for_kuka_only():
    by = {i.key: i for i in cs.checklist(station("kr120"))}
    assert by["controller_generation"].state == cs.MISSING and by["controller_generation"].blocks
    by = {i.key: i for i in cs.checklist(station("ur10e"))}
    assert by["controller_generation"].state == cs.NOT_USED and not by["controller_generation"].blocks


def test_axes_role_item():
    st = station(turntable={"diameter": 0.8, "driven": "e1"})
    by = {i.key: i for i in cs.checklist(st)}
    assert by["axes"].state == cs.READY and "E1 turntable" in by["axes"].text
    st.axes = {"e1": "positioner_tilt"}           # differs from what the turntable declares
    by = {i.key: i for i in cs.checklist(st)}
    assert by["axes"].state == cs.MISSING and by["axes"].blocks


def test_e1_data_item_is_the_gates():
    st = station("kr120", turntable={"diameter": 0.8, "driven": "e1"})
    by = {i.key: i for i in cs.checklist(st)}
    assert by["e1_data"].blocks and [m[0] for m in program.cell_data_missing(st)].count("e1") == 1
    st.turntable.update(e1_limits_deg=[-170.0, 170.0], e1_speed_deg_s=20.0, e1_max_step_deg=5.0)
    by = {i.key: i for i in cs.checklist(st)}
    assert by["e1_data"].state == cs.READY and "e1" not in [m[0] for m in program.cell_data_missing(st)]
    assert {i.key: i for i in cs.checklist(station())}["e1_data"].state == cs.NOT_USED


EXAMPLE_KEYS = ("joint_accel", "cable_allowance", "link_limits", "unwind_pose", "spindle_rundown", "home", "enclosure",
                "spindle")


def example_station():
    """Every required item holds an EXAMPLE value (link_limits.set_example_link_data, an EXAMPLE home, a cable limit
    dated EXAMPLE, ratecheck's EXAMPLE joint acceleration, the robot's example-size spindle); the clearances entered
    (0 mm, not labelled)."""
    st = station()
    link_limits.set_example_link_data(st)
    st.home = {"joints_deg": [0.0, -90.0, 90.0, -90.0, -90.0, 0.0], "note": "EXAMPLE, not set for a cell"}
    st.cable_allowance = {"axis46_sum": {"measured_deg": 200.0, "date": "EXAMPLE, not a measurement"}}
    st.body_clearance = {"shank": 0.0, "holder": 0.0, "spindle": 0.0, "arm": 0.0}
    return st


def test_example_values_refuse_machine_posts_and_banner_simulation_posts():
    """Owner decision 2026-12-06: an EXAMPLE value counts as not entered for a machine post. Each EXAMPLE item is red
    and blocks; the machine post is refused naming every EXAMPLE item; a SIMULATION ONLY post goes through with the
    EXAMPLE VALUES and SIMULATION ONLY banners. Never counted as the cell's (READY)."""
    st = example_station()
    by = {i.key: i for i in cs.checklist(st)}
    for k in EXAMPLE_KEYS:
        assert by[k].state == cs.EXAMPLE and by[k].colour == "state_error" and "EXAMPLE" in by[k].text, k
        assert by[k].blocks, k
    assert {i.key for i in cs.checklist(st) if i.blocks} == set(EXAMPLE_KEYS)
    with pytest.raises(program.PostRefused) as e:
        post_gate(st)
    assert e.value.sim_only and e.value.place[0] == "cell"
    for k in EXAMPLE_KEYS:
        assert cs.example_refusal(by[k]) in str(e.value), k
    assert str(e.value).count("EXAMPLE value, counts as not entered for a machine post") == len(EXAMPLE_KEYS)
    head = comments(post_gate(st, sim=True))
    assert any(t.startswith(cs.EXAMPLE_BANNER) and "unwind pose" in t and "enclosure" in t for t in head)
    assert any(t.startswith("SIMULATION ONLY") and "link-move limits other than EXAMPLE" in t for t in head)
    s = cs.summary(cs.checklist(st))
    assert cs.EXAMPLE_BANNER in s and s.startswith("2 of ")     # the robot and the clearances; EXAMPLE is not ready


@pytest.mark.parametrize("key", EXAMPLE_KEYS)
def test_one_example_value_refuses_the_machine_post(key):
    """A cell entered for machine posts (ready_station) with ONE item put back to its EXAMPLE value: refused, naming
    it; SIMULATION ONLY with both banners."""
    st = ready_station()
    assert not [i for i in cs.checklist(st) if i.blocks]
    ex = example_station()
    if key == "spindle_rundown":
        st.unwind = dict(st.unwind, note="EXAMPLE, not set for a cell")        # one record: pose and run-down
    elif key == "enclosure":
        st.cell_setup["no_enclosure"] = cs.EXAMPLE_NO_ENCLOSURE
    elif key == "cable_allowance":
        st.cable_allowance = ex.cable_allowance
        st.cell_setup["starters"].pop("cable_allowance")        # the starter no longer accepted: an EXAMPLE limit
    else:
        setattr(st, {"unwind_pose": "unwind"}.get(key, key), getattr(ex, {"unwind_pose": "unwind"}.get(key, key)))
    blk = [i for i in cs.checklist(st) if i.blocks]
    assert key in [i.key for i in blk] and all(i.state == cs.EXAMPLE for i in blk)
    with pytest.raises(program.PostRefused, match="EXAMPLE value, counts as not entered") as e:
        post_gate(st)
    assert "{}: EXAMPLE value".format({i.key: i for i in blk}[key].label) in str(e.value)
    head = comments(post_gate(st, sim=True))
    assert any(t.startswith(cs.EXAMPLE_BANNER) for t in head) and any(t.startswith("SIMULATION ONLY") for t in head)


def test_planted_fault_example_value_reaching_a_machine_post(monkeypatch):
    """Planted fault: the rule of the previous round (an EXAMPLE item does not block). The machine post on EXAMPLE
    data then goes through; the real rule refuses it."""
    st = example_station()
    monkeypatch.setattr(cs.Item, "blocks", property(lambda i: i.gating and i.required and i.state == cs.MISSING))
    assert comments(post_gate(st))                          # the planted rule posts for the machine: the fault shown
    monkeypatch.undo()
    with pytest.raises(program.PostRefused, match="EXAMPLE value"):
        post_gate(st)


def test_planted_fault_simulation_post_without_the_example_banner(monkeypatch):
    """Planted fault: banner_lines without the EXAMPLE line. The SIMULATION ONLY post then lacks EXAMPLE VALUES; the
    real one carries both banners."""
    st = example_station()
    real = cs.banner_lines
    monkeypatch.setattr(cs, "banner_lines", lambda s: [t for t in real(s) if not t.startswith(cs.EXAMPLE_BANNER)])
    assert not any(t.startswith(cs.EXAMPLE_BANNER) for t in comments(post_gate(st, sim=True)))
    monkeypatch.undo()
    head = comments(post_gate(st, sim=True))
    assert any(t.startswith(cs.EXAMPLE_BANNER) for t in head) and any(t.startswith("SIMULATION ONLY") for t in head)


def test_spindle_sizes_from_a_data_sheet_or_entered(monkeypatch):
    """Owner decision 2026-12-06 ("block what is safety-relevant"): the spindle's sizes feed the collision checks. The
    robot's default preset not chosen, an example-size preset, or an entry with no source or an example source is an
    EXAMPLE item (red, refuses the machine post, SIMULATION ONLY with EXAMPLE VALUES); a preset with its data sheet
    named, or the user's entry with its source, is ready. Planted fault: the previous rule (example sizes optional)."""
    from lithocam.studio import spindles
    st = ready_station()
    # no shipped preset states its body sizes from a data sheet any more: cm_pds and hx3c sizes are estimated and count
    # as EXAMPLE (00d2da1, owner rule); the ready paths are the user's entry with its source and a preset confirmed
    # with a source
    estimated = [k for k, s in spindles.PRESETS.items() if "estimated" in str(s.source).lower()]
    assert estimated and all(str(s.source).lower().startswith("example") or k in estimated
                             for k, s in spindles.PRESETS.items())
    example = [k for k, s in spindles.PRESETS.items() if str(s.source).lower().startswith("example")]
    entered = dict(spindles.to_dict(spindles.PRESETS[example[0]]), source="measured on the cell 2026-12-06")
    confirmed = dict(spindles.to_dict(spindles.PRESETS[estimated[0]]), source="sizes measured on the spindle 2026-12-07")
    for v, want in ((None, cs.EXAMPLE), (example[0], cs.EXAMPLE), (estimated[0], cs.EXAMPLE),
                    (dict(entered, source=""), cs.EXAMPLE), (dict(entered, source="example size"), cs.EXAMPLE),
                    (confirmed, cs.READY), (entered, cs.READY)):
        st.spindle = v
        it = {i.key: i for i in cs.checklist(st)}["spindle"]
        assert it.state == want and it.blocks == (want == cs.EXAMPLE), (v, it.state, it.text)
        if want == cs.EXAMPLE:
            assert it.colour == "state_error" and "EXAMPLE sizes" in it.text
            with pytest.raises(program.PostRefused, match="Spindle and end effector: EXAMPLE value"):
                post_gate(st)
            head = comments(post_gate(st, sim=True))
            assert any(t.startswith(cs.EXAMPLE_BANNER) and "spindle" in t for t in head)
            assert any(t.startswith("SIMULATION ONLY") for t in head)
        else:
            assert comments(post_gate(st))
    st.spindle = example[0]
    real = cs._spindle_item

    def old_rule(station):          # the planted fault: example sizes an optional, non-blocking item
        it = real(station)
        if it.state == cs.EXAMPLE:
            it.state, it.required = cs.MISSING, False
        return it
    monkeypatch.setattr(cs, "_spindle_item", old_rule)
    assert comments(post_gate(st))                       # the planted rule posts the example spindle for the machine
    monkeypatch.undo()
    with pytest.raises(program.PostRefused):
        post_gate(st)


def test_joint_acceleration_entered_or_from_the_data_file():
    """The rate check's joint acceleration lowers the posted feed where it binds (program._rate_check): ratecheck's
    EXAMPLE value never satisfies a machine post; an entered value (one or one per axis, finite, over 0) is ready, a
    bad one blocks as not valid. Planted fault: the EXAMPLE source not read as EXAMPLE."""
    from lithocam import ratecheck
    st = ready_station()
    st.joint_accel = None
    it = {i.key: i for i in cs.checklist(st)}["joint_accel"]
    assert it.state == cs.EXAMPLE and it.blocks and it.source == ratecheck.EXAMPLE_NOTE
    with pytest.raises(program.PostRefused, match="Joint acceleration limits: EXAMPLE value"):
        post_gate(st)
    assert any(t.startswith(cs.EXAMPLE_BANNER) and "joint acceleration" in t for t in comments(post_gate(st, sim=True)))
    for v in (2.5, [2.0, 2.0, 3.0, 4.0, 4.0, 5.0]):
        st.joint_accel = v
        it = {i.key: i for i in cs.checklist(st)}["joint_accel"]
        assert it.state == cs.READY and not it.blocks and it.source == "entered", v
        assert comments(post_gate(st))
    for v in (0.0, -1.0, float("nan"), float("inf"), True, [1.0] * 5):
        st.joint_accel = v
        it = {i.key: i for i in cs.checklist(st)}["joint_accel"]
        assert it.state == cs.MISSING and it.blocks and it.text.startswith("not valid"), v
    st.joint_accel = None
    real = ratecheck.JointLimits.example
    try:                                                     # planted fault: the EXAMPLE source taken as given
        ratecheck.JointLimits.example = property(lambda self: False)
        assert {i.key: i for i in cs.checklist(st)}["joint_accel"].state == cs.READY
    finally:
        ratecheck.JointLimits.example = real
    assert {i.key: i for i in cs.checklist(st)}["joint_accel"].state == cs.EXAMPLE


def test_example_safe_height_refuses_the_machine_post():
    """An EXAMPLE safe height or approach ({"mm", "note": "EXAMPLE ..."}) that a milling program used counts as not
    entered for a machine post; SIMULATION ONLY with EXAMPLE VALUES. Entered values (no EXAMPLE label) post."""
    st = ready_station()
    st.safe_height_mm = {"mm": 150.0, "note": "EXAMPLE, not set for a cell"}
    st.approach_mm = {"mm": 20.0, "note": "entered 2026-12-06"}
    assert upright.fields_example_of(st) == ["safe_height_mm"]
    assert upright.fields_example_of(st, {"safe_height_mm": 120.0}) == []    # the step's own value is in force
    ex = fake_ex(st)
    ex.stats = {"upright": {"fields_missing": [], "fields_example": ["safe_height_mm"]}}
    with pytest.raises(program.PostRefused, match="safe_height_mm of this milling program is an EXAMPLE value") as e:
        program.gate_records(st, ex, allow_no_collisions=True)
    assert e.value.sim_only and e.value.place == ("station", {"name": "safe_height_mm"})
    head = comments(program.gate_records(st, ex, allow_no_collisions=True, cable_sim_only=True))
    assert any(t.startswith(cs.EXAMPLE_BANNER) and "safe_height_mm" in t for t in head)
    assert any(t.startswith("SIMULATION ONLY") and "safe_height_mm other than EXAMPLE" in t for t in head)
    ex.stats = {"upright": {"fields_missing": []}}                 # a plan without the list: the station is read
    with pytest.raises(program.PostRefused, match="EXAMPLE value"):
        program.gate_records(st, ex, allow_no_collisions=True)
    st.safe_height_mm = {"mm": 150.0, "note": "entered 2026-12-06"}
    ex = fake_ex(st)                                               # the plan of the station as it is now
    ex.stats = {"upright": {"fields_missing": []}}
    assert comments(program.gate_records(st, ex, allow_no_collisions=True))


def test_positioner_example_pose_blocks_and_an_entered_pose_is_ready():
    from lithocam import positioner as pz
    assert {i.key: i for i in cs.checklist(station())}["positioner_pose"].state == cs.NOT_USED
    for pose in (None, {}, dict(pz.EXAMPLE_POSE)):
        st = station("kr120", positioner={"model": "KP2-HV2600 HW", "pose": pose})
        it = {i.key: i for i in cs.checklist(st)}["positioner_pose"]
        assert it.state == cs.EXAMPLE and it.blocks and it.colour == "state_error", pose
    st.positioner["pose"] = {"xyz_mm": [1500.0, 0.0, 0.0], "yaw_deg": 180.0, "note": "measured 2026-12-06"}
    it = {i.key: i for i in cs.checklist(st)}["positioner_pose"]
    assert it.state == cs.READY and not it.blocks and "1500, 0 mm" in it.text
    st.positioner["pose"] = {"xyz_mm": [1500.0, float("nan"), 0.0], "yaw_deg": 180.0}
    assert {i.key: i for i in cs.checklist(st)}["positioner_pose"].state == cs.MISSING


def test_test_fixture_values_are_entered_values():
    """The tests' fixture cell (cable_example.example_cable: TEST fixture values, as a user enters them) carries no
    EXAMPLE label: nothing blocks for that reason; cable_example.example_labelled holds the EXAMPLE values."""
    import cable_example
    st = cable_example.example_cable(station("kr120", positioner={"model": "KP2-HV2600 HW"}))
    by = {i.key: i for i in cs.checklist(st)}
    assert not [k for k, i in by.items() if i.state == cs.EXAMPLE]
    assert all("EXAMPLE" not in str(getattr(st, f)) for f in ("link_limits", "unwind", "cable_allowance",
                                                              "safe_height_mm", "approach_mm", "positioner"))
    ex = cable_example.example_labelled(station("kr120"))
    assert {i.key for i in cs.checklist(ex) if i.state == cs.EXAMPLE} >= {"link_limits", "unwind_pose", "enclosure",
                                                                       "cable_allowance"}


def test_no_enclosure_is_stated_not_assumed():
    st = station()
    st.enclosure = {}
    assert {i.key: i for i in cs.checklist(st)}["enclosure"].state == cs.MISSING
    st.enclosure = {"note": "area scanners, no fence"}        # a note in the enclosure is not the statement
    assert {i.key: i for i in cs.checklist(st)}["enclosure"].state == cs.MISSING
    with pytest.raises(ValueError):
        cs.state_no_enclosure(st, " ")                        # the statement needs its reason
    cs.state_no_enclosure(st, "area scanners, no fence")
    it = {i.key: i for i in cs.checklist(st)}["enclosure"]
    assert it.state == cs.READY and "area scanners" in it.text


# ------------------------------------------------------------------ starters
def test_every_starter_on_the_safe_side():
    """Slower, smaller or more clearance than what each starter replaces."""
    st = station(turntable={"diameter": 0.8, "driven": "operator"}, positioner=None)
    v = cs.starter_value("link_limits", st)
    ex = {"joint_speed_pct": 25.0, "max_travel_deg": 90.0}         # link_limits.set_example_link_data
    assert 0 < v["joint_speed_pct"] < ex["joint_speed_pct"] and 0 < v["max_travel_deg"] < ex["max_travel_deg"]
    v = cs.starter_value("cable_allowance", st)
    assert 0 < v["wrist_deg"] < cell_limits.SIMULATION_PLACEHOLDER_DEG
    assert 0 < v["table_deg"] < cell_limits.SIMULATION_PLACEHOLDER_DEG
    v = cs.starter_value("body_clearance", st)
    table, unset = cell_limits.clearance_settings(None)
    assert set(unset) == set(cell_limits.BODY_CLASSES)
    assert all(v[c] > table[(c, o)] for c in cell_limits.BODY_CLASSES for o in cell_limits.OBSTACLE_CLASSES)
    v = cs.starter_value("cone", st)
    assert 0 < v["half_angle_deg"] < upright.RULE.limit_deg and v["preset"] == "tool_down"
    for s in cs.STARTERS.values():
        assert s["reason"] and s["replaces"] and s["source"]


def test_starter_cable_limits_are_in_force():
    st = station(turntable={"diameter": 0.8})
    cs.accept_starters(st, ["cable_allowance"])
    cab = cell_limits.cable_settings(st.cable_allowance, has_table=True)
    assert cab["postable"] and "cable_starter" in cab["flags"]
    assert cab["axis46_sum"]["deg"] == 90.0 and cab["axis46_sum"]["source"] == "starter value"
    assert cab["table"]["deg"] == 90.0
    rep = {"axes": {"axis46_sum": {"over": 3, "peak_deg": 120.0}}}
    assert cell_limits.axis_over_errors(cab, rep)          # a posted sample beyond a starter is refused
    st.cable_allowance["axis46_sum"] = {"measured_deg": 60.0, "date": "2026-12-06"}
    cab = cell_limits.cable_settings(st.cable_allowance, has_table=True)
    assert cab["axis46_sum"]["deg"] == 60.0 and cab["axis46_sum"]["source"] == "measured limit"


def test_starter_never_replaces_an_entered_value():
    st = station()
    st.link_limits = {"joint_speed_pct": 40.0, "max_travel_deg": 120.0, "note": "measured"}
    st.body_clearance = {"shank": 1.0, "holder": 2.0, "spindle": 3.0, "arm": 4.0}
    done = cs.accept_starters(st)
    assert "link_limits" not in done and "body_clearance" not in done
    assert st.link_limits["joint_speed_pct"] == 40.0 and st.body_clearance["arm"] == 4.0


def test_starter_is_amber_and_measured_is_green():
    st = station()
    cs.accept_starters(st)
    by = {i.key: i for i in cs.checklist(st)}
    for k in ("link_limits", "cable_allowance", "body_clearance", "cone"):
        assert by[k].state == cs.STARTER and by[k].colour == "state_check", k
    st.link_limits = {"joint_speed_pct": 20.0, "max_travel_deg": 45.0, "note": "measured 2026-12-06"}
    # an edit alone never turns a starter into the cell's value (audit 2026-12-06 round 2); the user marks it measured
    assert {i.key: i for i in cs.checklist(st)}["link_limits"].state == cs.STARTER
    cs.mark_measured(st, "link_limits", "measured on the cell 2026-12-06")
    assert {i.key: i for i in cs.checklist(st)}["link_limits"].state == cs.READY


def test_planted_starter_treated_as_measured():
    """The record wiped: a value equal to its starter is never the cell's, and with no acceptance it blocks (audit
    2026-12-06 round 3); accepted again it is a starter (amber, bannered)."""
    st = station()
    cs.accept_starters(st)
    st.cell_setup = {}
    st.link_limits["note"] = "measured on the cell"
    by = {i.key: i for i in cs.checklist(st)}
    assert by["link_limits"].blocks and by["body_clearance"].blocks
    assert by["link_limits"].state != cs.READY and by["body_clearance"].state != cs.READY
    cs.accept_starters(st)
    by = {i.key: i for i in cs.checklist(st)}
    assert by["link_limits"].state == cs.STARTER and by["body_clearance"].state == cs.STARTER
    assert cs.banner_lines(st)


# ------------------------------------------------------------------ the gate is the checklist
def _gate_items(st):
    """The items the gate refuses on: refuse each blocking item alone, in turn."""
    try:
        post_gate(st)
        return None
    except program.PostRefused as e:
        return e


@pytest.mark.parametrize("robot", ["ur10e", "kr120"])
def test_checklist_drives_gate(robot):
    st = ready_station(robot)
    assert not [i for i in cs.checklist(st) if i.blocks]
    recs = post_gate(st)                                     # every item ready or starter: posted
    assert any(t.startswith(cs.STARTER_BANNER) for t in comments(recs))
    for key, undo in (("unwind_pose", lambda s: s.unwind.pop("pose_deg")),
                      ("spindle_rundown", lambda s: s.unwind.pop("spindle_rundown_s")),
                      ("enclosure", lambda s: s.cell_setup.pop("no_enclosure")),
                      ("body_clearance", lambda s: setattr(s, "body_clearance", None)),
                      ("link_limits", lambda s: setattr(s, "link_limits", None)),
                      ("cable_allowance", lambda s: setattr(s, "cable_allowance", None))):
        s = ready_station(robot)
        undo(s)
        block = [i.key for i in cs.checklist(s) if i.blocks]
        assert block == [key], (key, block)
        e = _gate_items(s)
        assert e is not None, key                          # the checklist blocks: the gate refuses
        if e.place and e.place[0] == "cell":
            assert e.place[1]["item"] == key
        recs = post_gate(s, sim=True)                       # simulation: allowed, SIMULATION ONLY
        assert any(t.startswith("SIMULATION ONLY") for t in comments(recs)) or recs[0].data["name"].endswith(
            "_SIMONLY")


def test_planted_fault_checklist_and_gate_disagree(monkeypatch):
    """A gate that skips one blocking item of the list is caught: the post goes through while the list blocks."""
    st = ready_station()
    st.unwind.pop("pose_deg")
    assert [i.key for i in cs.checklist(st) if i.blocks] == ["unwind_pose"]
    real = cs.gate

    def skip_unwind(station, sim_ok):
        items = [i for i in cs.checklist(station) if i.key != "unwind_pose"]
        if any(i.blocks for i in items) and not sim_ok:
            return real(station, sim_ok)
        return None, None, cs.banner_lines(station), []
    monkeypatch.setattr(cs, "gate", skip_unwind)
    assert _gate_items(st) is None                          # the planted gate posts: disagreement shown
    monkeypatch.setattr(cs, "gate", real)
    assert _gate_items(st) is not None


@pytest.mark.generation_unset
def test_planted_missing_teach_item_blocks():
    for key in ("unwind_pose", "enclosure", "controller_generation"):
        st = ready_station("kr120")
        if key == "unwind_pose":
            st.unwind = None
        elif key == "enclosure":
            st.cell_setup.pop("no_enclosure")
        else:
            st.controller = None
        assert key in [i.key for i in cs.checklist(st) if i.blocks]
        assert _gate_items(st) is not None, key


def test_every_station_is_gated_without_a_setup_record():
    """Owner decision 2026-12-06: the checklist gates the machine post of every station. A station with the older
    gate's data entered (cable, clearances, link limits) and no cell setup record, no unwind pose and no enclosure
    statement is refused for the machine; a simulation post goes through, SIMULATION ONLY. (Planted fault: gating by the
    record again lets this post through.)"""
    st = station(setup=False)
    st.cable_allowance = {"axis46_sum": {"measured_deg": 150.0, "date": "2026-12-06"}}
    st.body_clearance = {"shank": 5.0, "holder": 8.0, "spindle": 12.0, "arm": 25.0}
    st.link_limits = {"joint_speed_pct": 20.0, "max_travel_deg": 45.0, "note": "measured"}
    fixture_robot(st)                    # the joint acceleration and the spindle entered (2026-12-06), no record made
    st.cell_setup = None
    assert st.cell_setup is None and cs.gating(st)
    assert {i.key for i in cs.checklist(st) if i.blocks} == {"unwind_pose", "spindle_rundown", "enclosure"}
    with pytest.raises(program.PostRefused) as e:
        post_gate(st)
    assert e.value.place == ("cell", {"item": "unwind_pose"}) and e.value.sim_only
    sim = post_gate(st, sim=True)
    assert sim[0].data["name"].endswith("_SIMONLY")
    assert any(t.startswith("SIMULATION ONLY") and "unwind pose" in t for t in comments(sim))


def test_station_key_holds_the_cell_setup_record():
    """Orchestrator decision 2026-12-07 (merge question a): the station key covers the whole station (enclosure round
    4), Station.cell_setup included, so any Cell setup edit makes a plan stale and it is generated again (safe). The
    cell-setup branch kept the record out of the key; the expectation is reversed, not loosened: the key must
    change."""
    st = ready_station()
    k1 = program.station_key(st, st.programs[0])
    st.cell_setup = {"name": "other", "starters": {}}
    assert program.station_key(st, st.programs[0]) != k1


# ------------------------------------------------------------------ the starter banner on posts and the sheet
def test_starter_banner_on_post_header_and_sheet():
    st = ready_station()
    recs = post_gate(st)
    head = comments(recs)
    assert head[0].startswith(cs.STARTER_BANNER)
    for k in ("cable allowance", "body clearances", "link-move limits", "tool-direction cone"):
        assert k in head[0]
    ex = fake_ex(st)
    text = sheet.setup_sheet(st, ex)
    assert cs.STARTER_BANNER in text.splitlines()[2]
    assert "First-run checklist: " + cs.STARTER_BANNER in text
    assert text.count("- [ ] ") == 4


def test_planted_starter_without_banner(monkeypatch):
    """A post with a starter value in use and no banner line is caught."""
    st = ready_station()
    monkeypatch.setattr(cs, "banner_lines", lambda s: [])
    assert not any(t.startswith(cs.STARTER_BANNER) for t in comments(post_gate(st)))
    monkeypatch.undo()
    assert any(t.startswith(cs.STARTER_BANNER) for t in comments(post_gate(st)))


def test_measured_cell_has_no_banner():
    st = ready_station()
    st.link_limits = {"joint_speed_pct": 20.0, "max_travel_deg": 45.0, "note": "measured"}
    st.body_clearance = {"shank": 5.0, "holder": 8.0, "spindle": 12.0, "arm": 25.0}
    st.cable_allowance = {"axis46_sum": {"measured_deg": 150.0, "date": "2026-12-06"}}
    st.tool_direction = None
    assert cs.banner_lines(st)                    # edited but not marked measured: still starters
    for k in ("link_limits", "body_clearance", "cable_allowance", "cone"):
        cs.mark_measured(st, k, "measured on the cell 2026-12-06")
    assert not cs.banner_lines(st)
    assert not any(cs.STARTER_BANNER in t for t in comments(post_gate(st)))


# ------------------------------------------------------------------ the cell file
def test_lcc_round_trip(tmp_path):
    st = ready_station("kr120")
    st.home = {"joints_deg": [0, -90, 90, 0, 90, 0], "note": "taught"}
    p = cs.save_cell(st, tmp_path / "shop_cell", name="Shop cell")
    assert p.name == "shop_cell.lcc.json"
    cell = cs.load_cell(p)
    st2 = program.Station(robot="kr120")          # a cell goes on a station of its robot (another is refused)
    cs.apply_cell(st2, cell, str(p))
    for f in cs.CELL_FIELDS:
        assert getattr(st2, f) == getattr(st, f), f
    assert st2.cell_setup["name"] == "Shop cell" and st2.cell_setup["starters"] == st.cell_setup["starters"]
    a = [(i.key, i.state, i.text) for i in cs.checklist(st)]
    b = [(i.key, i.state, i.text) for i in cs.checklist(st2)]
    assert a == b


def test_lcc_refuses_unknown_fields(tmp_path):
    p = tmp_path / "bad.lcc.json"
    p.write_text('{"schema": "lithocam.cell/1", "fields": {"robot": "ur10e", "speed": 3}}', encoding="utf-8")
    with pytest.raises(cs.CellFileError, match="unknown field"):
        cs.load_cell(p)
    p.write_text('{"schema": "other", "fields": {}}', encoding="utf-8")
    with pytest.raises(cs.CellFileError, match="schema"):
        cs.load_cell(p)


# ------------------------------------------------------------------ templates and the 3D display
def test_templates_are_valid_bodies_and_display():
    st = station()
    st.enclosure = {"bodies": [cs.fence_box("fence", (-1500, 1500), (-1500, 1500), 2000, 50, "measured"),
                               cs.roof_plane("roof", 2500, 50, "drawing")],
                    "zones": [{"name": "door", "kind": "keep_out", "shape": "box", "size_mm": [400, 400, 400],
                               "origin": {"xyz": [1200, 0, 500]}, "source": "measured"}],
                    "tool_model": {"spheres": [{"frame": "tcp", "xyz_mm": [0, 0, 0], "radius_mm": 30}],
                                   "source": "measured"}}
    assert not enclosure.settings(st)["errors"]
    d = cs.display(st)
    assert len(d["bodies"]) == 5 and len(d["zones"]) == 1 and d["zones"][0][2].shape == (12, 2, 3)
    assert d["cones"] and abs(d["cones"][0][1] - upright.RULE.limit_deg) < 1e-9
    segs = cs.cone_segments([0, 0, -1], 30.0)
    assert segs.shape[1:] == (2, 3)
