# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cell setup audit round 2 (handoffs/cell_setup_gate_audit.md, 2026-12-06): the banners on every file of a paged
program, the positioner clearance, starter caps and starters never taken for measured, the must-enter items, hostile
cell files, one source of truth in the studio, teaching only from a jogged pose, and the surviving mutations M02, M03,
M06, M12, M16, M17, M24."""
import json
import math
import os
import types

import numpy as np
import pytest

from lithocam import post
from lithocam.studio import cell_limits, cell_setup as cs, enclosure, pagebundle, program

from test_cell_setup import comments, fake_ex, post_gate, ready_station, station
from cable_example import fixture_robot  # noqa: E402

DOWN_POSE = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]          # ur10e, tool straight down (cable_example's EXAMPLE pose)


def items(st):
    return {i.key: i for i in cs.checklist(st)}


# ------------------------------------------------------------------ 1. banners on every file of a paged program
KRL = ["DEF Main()\n  Main_p1()\n  Main_p2()\nEND\n", "DEF Main_p1()\n  PTP {A1 0}\nEND\n",
       "DEF Main_p2()\n  PTP {A1 1}\nEND\n"]


def test_every_bundle_file_carries_the_starter_banner():
    st = ready_station()
    files = pagebundle.with_file_banners(list(KRL), "krl", st)
    assert all(f.startswith("; " + cs.STARTER_BANNER) for f in files), files
    sim = ["; SIMULATION ONLY - NOT FOR MACHINING - x\n" + f for f in KRL]
    files = pagebundle.with_file_banners(sim, "krl", st)
    assert all(f.startswith("; SIMULATION ONLY") and f.splitlines()[1].startswith("; " + cs.STARTER_BANNER)
               for f in files)
    ex_st = station()
    from lithocam.studio import link_limits
    link_limits.set_example_link_data(ex_st)
    assert all(cs.EXAMPLE_BANNER in f for f in pagebundle.with_file_banners(list(KRL), "rapid", ex_st))
    plain = fixture_robot(station())          # joint acceleration and spindle entered (no EXAMPLE, 2026-12-06)
    assert pagebundle.with_file_banners(list(KRL), "krl", plain) == KRL      # no starter, no EXAMPLE: unchanged


def test_post_bundle_writes_the_banners_on_the_wrapper_and_every_page(monkeypatch):
    """Planted fault: post_bundle without with_file_banners leaves the wrapper and pages 2..N without it."""
    st = ready_station("kr120")
    seen = {}
    monkeypatch.setattr(pagebundle, "write", lambda folder, files, *a, **k: seen.setdefault("files", files))
    monkeypatch.setattr(pagebundle, "limit_source", lambda *a: (100, None, "TEST"))
    pagebundle.post_bundle(st, None, [], types.SimpleNamespace(files=list(KRL)), "krl", "x", "k")
    assert len(seen["files"]) == 3 and all(cs.STARTER_BANNER in f.splitlines()[0] for f in seen["files"])


def test_the_split_keeps_room_for_the_banner_lines(monkeypatch):
    st = ready_station("kr120")
    got = {}

    def write_files(recs, dialect, **opts):
        got.update(opts)
        raise ValueError("TEST stop")
    monkeypatch.setattr(post, "write_files", write_files)
    robot = program.load_robot("kr120")
    with pytest.raises(program.PostRefused, match="TEST stop"):
        program.write_checked(st, robot, fake_ex(st).records, "krl", bundle_header=True)
    assert got["extra_lines_per_file"] == len(cs.file_banners(st)) >= 1


# ------------------------------------------------------------------ 2. positioner clearance (kills M06)
POS = {"model": "DKP750-2 HW"}


def test_positioner_needs_its_gap_for_every_link():
    st = station(positioner=dict(POS))
    st.body_clearance = {"shank": {"stock": 1, "table": 1, "pedestal": 1, "positioner": 10},
                         "holder": {"stock": 1, "table": 1, "pedestal": 1}, "spindle": {"stock": 1, "table": 1,
                         "pedestal": 1}, "arm": {"stock": 1, "table": 1, "pedestal": 1}}            # case A
    assert cell_limits.positioner_clearance_unset(st.body_clearance)
    it = items(st)["body_clearance"]
    assert it.state == cs.MISSING and it.blocks and "positioner" in it.text                       # M06
    st.body_clearance["positioner"] = 15.0
    assert not cell_limits.positioner_clearance_unset(st.body_clearance)
    assert items(st)["body_clearance"].state != cs.MISSING
    with pytest.raises(ValueError, match="finite"):
        cell_limits.clearance_settings({"positioner": float("inf")})                              # case C


# ------------------------------------------------------------------ 3. starters
def test_starter_inputs_are_capped():
    with pytest.raises(ValueError):
        cell_limits.cable_settings({"starter": {"wrist_deg": 720.0, "accepted": "2026-12-06"}})
    with pytest.raises(ValueError, match="accepted"):                                              # M17
        cell_limits.cable_settings({"starter": {"wrist_deg": 90.0}})
    st = station()
    st.tool_direction = {"cone": {"preset": "tool_down", "half_angle_deg": 89.0, "source": "starter"}}
    assert enclosure.orientation_limits(st)["errors"]
    assert items(st)["cone"].blocks


def test_banner_prints_the_values_in_force():
    st = ready_station()
    st.link_limits["joint_speed_pct"] = 100.0                      # an accepted starter edited: still a starter
    line = cs.banner_lines(st)[0]
    assert "100 %" in line and "10 %" not in line


def test_a_starter_stays_a_starter_until_marked_measured():
    st = ready_station()
    st.link_limits = {"joint_speed_pct": 20.0, "max_travel_deg": 45.0, "note": "edited"}          # M02: edited
    assert items(st)["link_limits"].state == cs.STARTER
    with pytest.raises(ValueError, match="source"):
        cs.mark_measured(st, "link_limits", " ")
    cs.mark_measured(st, "link_limits", "measured on the cell 2026-12-06")
    assert items(st)["link_limits"].state == cs.READY


def test_values_equal_to_a_starter_are_starters_in_any_form():
    st = station()
    st.link_limits = {"joint_speed_pct": [10.0], "max_travel_deg": [30.0] * 6, "note": "x"}
    st.body_clearance = {b: {"stock": mm, "table": mm, "pedestal": mm} for b, mm in
                         (("shank", 10.0), ("holder", 20.0), ("spindle", 30.0), ("arm", 50.0))}
    st.cable_allowance = {"axis46_sum": {"measured_deg": 90.0, "date": "2026-12-06"}}
    st.tool_direction = {"cone": {"preset": "tool_down", "half_angle_deg": 30.0, "source": "measured"}}   # M03
    by = items(st)
    # never taken for the cell's; not accepted by anyone either (audit round 3): each blocks until accepted
    for k in ("link_limits", "body_clearance", "cable_allowance", "cone"):
        assert by[k].state == cs.MISSING and by[k].blocks and "starter value not accepted" in by[k].text, k
    assert sorted(cs.accept_starters(st)) == ["body_clearance", "cable_allowance", "cone", "link_limits"]
    by = items(st)
    for k in ("link_limits", "body_clearance", "cable_allowance", "cone"):
        assert by[k].state == cs.STARTER and not by[k].blocks, k
    assert cs.banner_lines(st)


# ------------------------------------------------------------------ 4. must-enter items
def test_example_note_in_the_enclosure_is_not_the_statement():
    st = ready_station()
    st.cell_setup.pop("no_enclosure")
    st.enclosure = {"note": "EXAMPLE no fence"}
    assert items(st)["enclosure"].blocks
    with pytest.raises(program.PostRefused):
        post_gate(st)


@pytest.mark.parametrize("pose,why", [([999.0] * 6, "joint limits"), ([0.0, -90.0, 90.0, 90.0, -90.0, 0.0],
                                                                       "from straight down")])
def test_unwind_pose_inside_the_limits_and_tool_down(pose, why):
    st = ready_station()
    assert items(st)["unwind_pose"].state == cs.READY
    st.unwind = {"pose_deg": pose, "spindle_rundown_s": 8.0, "note": "x"}
    it = items(st)["unwind_pose"]
    assert it.blocks and why in it.text


@pytest.mark.parametrize("r", [0.0, -1.0])
def test_spindle_rundown_over_zero(r):
    st = ready_station()
    st.unwind["spindle_rundown_s"] = r
    assert items(st)["spindle_rundown"].blocks


def test_invalid_spindle_is_a_hard_refusal():
    st = ready_station()
    st.spindle = "nonexistent"
    for sim in (False, True):
        with pytest.raises(program.PostRefused) as e:
            post_gate(st, sim=sim)
        assert not e.value.sim_only and e.value.place[1].get("hard")


def test_missing_item_refusal_allows_simulation():                                               # M24
    st = ready_station()
    st.unwind = None
    with pytest.raises(program.PostRefused) as e:
        post_gate(st)
    assert e.value.sim_only is True


def test_cone_required_blocks():                                                                 # M12
    st = ready_station()
    st.tool_direction = {"default_rule": {"off": True, "reason": "upward milling"}}
    it = items(st)["cone"]
    assert it.blocks and "no cone" in it.text


# ------------------------------------------------------------------ 5. hostile cell files
def _cell(tmp_path, d, name="c.lcc.json"):
    p = tmp_path / name
    p.write_text(d if isinstance(d, str) else json.dumps(d), encoding="utf-8")
    return p


def _good():
    st = ready_station()
    return cs.cell_dict(st, "shop")


@pytest.mark.parametrize("change,match", [
    (lambda d: d.update(extra=1), "unknown key"),
    (lambda d: d["fields"].update(robot="bogus_bot"), "robot"),
    (lambda d: d["fields"].update(robot=None), "robot"),
    (lambda d: d["fields"].update(floor_z_mm=True), "finite number"),
    (lambda d: d["fields"].update(link_limits={"joint_speed_pct": "10"}), "finite number"),
    (lambda d: d["fields"].update(unwind=[1, 2]), "not a dict"),
    (lambda d: d["fields"].update(turntable="big"), "not a dict"),
    (lambda d: d["fields"].update(controller=3), "not a dict"),
    (lambda d: d.update(starters=123), "starters"),
    (lambda d: d["fields"].update(body_clearance={"arm": False}), "finite number"),
])
def test_hostile_cell_files_are_refused(tmp_path, change, match):
    d = _good()
    change(d)
    with pytest.raises(cs.CellFileError, match=match):
        cs.load_cell(_cell(tmp_path, d))


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_nan_and_infinity_are_refused_at_parse(tmp_path, token):
    # in an entry no type check reads (the name): only the parser can refuse it
    text = json.dumps(_good()).replace('"name": "shop"', '"name": ' + token)
    assert token in text
    with pytest.raises(cs.CellFileError):
        cs.load_cell(_cell(tmp_path, text))


def test_a_cell_for_another_robot_is_refused_and_no_robot_keeps_the_stations(tmp_path):
    cell = cs.load_cell(_cell(tmp_path, _good()))
    st = station("kr120")
    with pytest.raises(cs.CellFileError, match="choose that robot"):
        cs.apply_cell(st, cell)
    cell["fields"]["robot"] = None                                                                 # M16
    cs.apply_cell(st, cell)
    assert st.robot == "kr120"


def test_checklist_never_crashes_on_a_malformed_field():
    st = station()
    st.link_limits, st.unwind, st.turntable = "x", 5, "y"
    by = items(st)
    assert by["link_limits"].blocks and by["unwind_pose"].blocks


# ------------------------------------------------------------------ 7. simulated sources refuse the machine post
def test_a_simulated_enclosure_body_is_not_the_cells():
    st = ready_station()
    st.cell_setup.pop("no_enclosure")
    st.enclosure = {"bodies": [cs.roof_plane("roof", 2500, 50, "simulated")]}
    st2 = enclosure.settings(st)
    assert st2["example"] and not st2["errors"]
    assert items(st)["enclosure"].blocks


# ------------------------------------------------------------------ audit round 3 (cell_setup_round3_audit.md): S2 fixes
def _refused(st):
    with pytest.raises(program.PostRefused):
        post_gate(st)


def test_an_empty_spindle_entry_is_not_a_spindle(tmp_path):
    """station.spindle = {} fell back to the default preset and marked READY (audit 2.1): EXAMPLE, refused; a cell
    file with spindle {} or an empty or bad joint_accel is refused (C14)."""
    st = ready_station()
    st.spindle = {}
    it = items(st)["spindle"]
    assert it.state == cs.EXAMPLE and it.blocks
    _refused(st)
    d = _good()
    for k, v in (("spindle", {}), ("joint_accel", []), ("joint_accel", "bad"), ("joint_accel", True)):
        bad = json.loads(json.dumps(d))
        bad["fields"][k] = v
        with pytest.raises(cs.CellFileError):
            cs.load_cell(_cell(tmp_path, bad, "{}_{}.lcc.json".format(k, type(v).__name__)))


@pytest.mark.parametrize("key", ["link_limits", "body_clearance", "cone"])
def test_an_unaccepted_starter_never_reaches_a_machine_post(key, monkeypatch):
    """A starter value typed into the station with no acceptance record (audit 2.2) blocks; accepting it records the
    acceptance (no value changed) and the post carries STARTER VALUES. Planted fault: acceptance not required."""
    st = ready_station()
    st.cell_setup["starters"].pop(key)
    assert items(st)[key].blocks and "starter value not accepted" in items(st)[key].text
    _refused(st)
    monkeypatch.setattr(cs, "_unaccepted_starter", lambda *a: False)
    assert comments(post_gate(st))                               # the planted rule posts an unaccepted starter
    monkeypatch.undo()
    before = json.dumps([st.link_limits, st.body_clearance, st.tool_direction], sort_keys=True, default=str)
    assert cs.accept_starters(st, [key]) == [key]
    assert json.dumps([st.link_limits, st.body_clearance, st.tool_direction], sort_keys=True, default=str) == before
    assert items(st)[key].state == cs.STARTER
    assert any(t.startswith(cs.STARTER_BANNER) for t in comments(post_gate(st)))


def test_a_starter_cone_narrower_than_the_starter_stays_a_starter():
    """M03: a cone with source "starter" is a starter whatever its angle (20 deg, not the 30 deg starter value)."""
    st = ready_station()
    st.tool_direction = {"cone": {"preset": "tool_down", "half_angle_deg": 20.0, "source": cs.STARTER_SOURCE}}
    assert items(st)["cone"].state == cs.STARTER


@pytest.mark.parametrize("variant", [" EXAMPLE", "example: not set", "Example"])
def test_example_in_any_case_or_spacing_refuses(variant):
    """Audit 2.3: lowercase or leading-space EXAMPLE notes, dates and sources passed as the cell's."""
    from lithocam.studio import upright
    for setup in ("link_limits", "unwind", "no_enclosure", "cable", "pose", "spindle", "safe_height"):
        st = ready_station("kr120") if setup == "pose" else ready_station()
        if setup == "link_limits":
            st.link_limits = dict(st.link_limits, note=variant)
            st.cell_setup["starters"].pop("link_limits")
            key = "link_limits"
        elif setup == "unwind":
            st.unwind = dict(st.unwind, note=variant)
            key = "unwind_pose"
        elif setup == "no_enclosure":
            st.cell_setup["no_enclosure"] = variant + " no fence"
            key = "enclosure"
        elif setup == "cable":
            st.cable_allowance = {"axis46_sum": {"measured_deg": 150.0, "date": variant}}
            st.cell_setup["starters"].pop("cable_allowance")
            key = "cable_allowance"
        elif setup == "pose":
            st.positioner = {"model": "DKP750-2 HW", "pose": {"xyz_mm": [1500.0, 0.0, 0.0], "yaw_deg": 180.0,
                                                              "source": variant}}
            st.body_clearance = dict(st.body_clearance, positioner=50.0)
            key = "positioner_pose"
        elif setup == "spindle":
            st.spindle = dict(st.spindle, source="my note:" + variant + " sizes")
            key = "spindle"
        else:
            st.safe_height_mm = {"mm": 150.0, "note": variant}
            assert upright.fields_example_of(st) == ["safe_height_mm"], variant
            assert any(b.startswith(cs.EXAMPLE_BANNER) for b in cs.file_banners(st))
            continue
        assert items(st)[key].state == cs.EXAMPLE and items(st)[key].blocks, (setup, variant)
        _refused(st)


def test_class_gaps_alone_leave_the_cutting_part_at_zero_from_the_positioner():
    """Task-049 F6 case B: scalar class gaps without "positioner" left the cutter tip and the wire bow at 0 mm."""
    st = ready_station()
    st.positioner = dict(POS)
    st.body_clearance = {"shank": 10.0, "holder": 20.0, "spindle": 30.0, "arm": 50.0}
    table, _ = cell_limits.clearance_settings(st.body_clearance)
    assert table[("*", "positioner")] == 0.0
    it = items(st)["body_clearance"]
    assert it.state == cs.MISSING and it.blocks and "positioner" in it.text
    st.body_clearance["positioner"] = 40.0
    assert not items(st)["body_clearance"].blocks


def test_example_enclosure_and_cone_are_example_items():
    """Audit 3.3: an EXAMPLE enclosure body or cone was MISSING, so a SIMULATION ONLY post had no EXAMPLE VALUES."""
    st = ready_station()
    st.enclosure = {"bodies": [cs.fence_box("fence", (-1500, 1500), (-1500, 1500), 2000, 50, "EXAMPLE")]}
    assert items(st)["enclosure"].state == cs.EXAMPLE and items(st)["enclosure"].blocks
    assert any(b.startswith(cs.EXAMPLE_BANNER) for b in cs.banner_lines(st))
    st = ready_station()
    st.tool_direction = {"cone": {"preset": "tool_down", "half_angle_deg": 25.0, "source": "EXAMPLE"}}
    assert items(st)["cone"].state == cs.EXAMPLE and items(st)["cone"].blocks
    assert any(b.startswith(cs.EXAMPLE_BANNER) for b in cs.banner_lines(st))


def test_every_file_of_a_paged_simulation_post_carries_both_banners(monkeypatch):
    """Audit 3.1, 3.2: a paged sim_only post had SIMULATION ONLY on page 1 alone, and a station whose only EXAMPLE
    value is its safe height had no EXAMPLE VALUES on the wrapper or pages 2..N. Planted fault: the records not read."""
    st = ready_station()
    st.safe_height_mm = {"mm": 150.0, "note": "EXAMPLE, not set for a cell"}
    sim = [post.Rec("start", {"name": "Main"}),
           post.Rec("comment", {"text": "SIMULATION ONLY - NOT FOR MACHINING - no safe_height_mm other than EXAMPLE "
                                        "entered"})]
    files = pagebundle.with_file_banners(list(KRL), "krl", st, sim)
    for f in files:
        top = f.splitlines()[:4]
        assert any(t.startswith("; SIMULATION ONLY") for t in top) and any(cs.EXAMPLE_BANNER in t for t in top), f
    assert not any(cs.SIM_FILE_BANNER in f for f in pagebundle.with_file_banners(list(KRL), "krl", st, sim[:1]))
    own = ["; SIMULATION ONLY - NOT FOR MACHINING - x\n" + f for f in KRL]           # export_simulation's own line
    assert all(f.count("SIMULATION ONLY") == 1 for f in pagebundle.with_file_banners(own, "krl", st, sim))
    seen = {}
    monkeypatch.setattr(pagebundle, "write", lambda folder, files, *a, **k: seen.setdefault("files", files))
    monkeypatch.setattr(pagebundle, "limit_source", lambda *a: (100, None, "TEST"))
    pagebundle.post_bundle(st, None, sim, types.SimpleNamespace(files=list(KRL)), "krl", "x", "k")
    assert all(f.startswith("; " + cs.SIM_FILE_BANNER) for f in seen["files"])
    real = cs.file_banners
    monkeypatch.setattr(cs, "file_banners", lambda station, records=None: real(station))
    assert not any(cs.SIM_FILE_BANNER in f for f in pagebundle.with_file_banners(list(KRL), "krl", st, sim))


def test_a_positioner_plan_is_posted_by_its_source_key(monkeypatch):
    """Audit 4.1 (S3): Session._plan_to_post compared the plan key alone, refusing a fresh positioner plan whose
    key is its effective station's; the key of the station as entered (Expansion.source_key) is accepted."""
    from lithocam.studio import api
    s = api.Session("ur10e")
    s.program("Main").add("movej", joints=[0.0, -90.0, 90.0, -90.0, -90.0, 0.0])
    prog = s._prog("Main")
    ex = program.Expansion([], [], [], key="0" * 64, collisions=True)
    with pytest.raises(api.ApiError, match="stale"):
        s._plan_to_post("Main", ex, None)
    ex.source_key = program.station_key(s.station, prog, True)
    assert s._plan_to_post("Main", ex, None) is ex
