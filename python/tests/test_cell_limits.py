# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cell data the user sets (studio.cell_limits, 2026-11-24): body clearances and their warnings (planner round 9,
block 1b)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from cable_example import EXAMPLE_BODY_CLEARANCE, EXAMPLE_E1, FIXTURE_LINK_LIMITS, example_cell  # noqa: E402
from lithocam.studio import cell_limits as CL
from lithocam.studio import posture

# the other required cell data (owner 2026-12-05) for the post gate tests about the cable allowance: EXAMPLE values
CLEAR = dict(EXAMPLE_BODY_CLEARANCE)


# ------------------------------------------------------------------------------------------------ body clearance
def test_clearance_unset_is_zero_with_every_class_named():
    table, unset = CL.clearance_settings(None)
    assert set(unset) == set(CL.BODY_CLASSES)
    assert all(v == 0.0 for v in table.values())
    w = CL.warning_text("no_body_clearance", classes=", ".join(unset))
    assert "No body clearance" in w and "shank" in w and "arm" in w


def test_clearance_per_class_and_per_obstacle():
    table, unset = CL.clearance_settings({"spindle": 10.0, "shank": {"stock": 2.0, "table": 5.0}})
    assert table[("spindle", "stock")] == table[("spindle", "table")] == table[("spindle", "pedestal")] == 10.0
    assert table[("shank", "stock")] == 2.0 and table[("shank", "table")] == 5.0
    assert table[("shank", "pedestal")] == 0.0
    # shank has no pedestal value: it is not entered (audit 2026-12-05; was counted as entered before)
    assert sorted(unset) == ["arm", "holder", "shank"]


def test_a_body_class_is_entered_only_with_every_obstacle():
    """Audit 2026-12-05: one obstacle given leaves the class unset (its other obstacles would plan at 0 mm); all
    three entered, it is set; three classes set and one missing names that one."""
    full = {"stock": 5.0, "table": 3.0, "pedestal": 2.0}
    for part in ({"stock": 5.0}, {"stock": 5.0, "table": 3.0}, {"stock": 5.0, "table": 3.0, "pedestal": None}):
        assert "shank" in CL.clearance_missing({"shank": part, "holder": 1.0, "spindle": 1.0, "arm": 1.0})
    assert CL.clearance_missing({"shank": full, "holder": 1.0, "spindle": 1.0, "arm": 1.0}) == []
    assert CL.clearance_missing({"shank": 1.0, "holder": 1.0, "spindle": 1.0}) == ["arm"]
    assert CL.clearance_missing({"shank": 0.0, "holder": 0.0, "spindle": 0.0, "arm": 0.0}) == []   # 0 mm is a value


@pytest.mark.parametrize("bad", [{"arm": math.inf}, {"arm": -math.inf}, {"arm": math.nan},
                                 {"shank": {"stock": 1.0, "table": math.inf, "pedestal": 1.0}}])
def test_clearance_refuses_non_finite_mm(bad):
    with pytest.raises(ValueError):
        CL.clearance_settings(bad)


@pytest.mark.parametrize("bad", [{"nozzle": 1.0}, {"shank": {"floor": 1.0}}, {"arm": -1.0}, [1.0]])
def test_clearance_rejects_unknown_or_negative(bad):
    with pytest.raises(ValueError):
        CL.clearance_settings(bad)


def test_link_and_obstacle_classes():
    assert CL.body_class("cutter_body") == "shank"
    assert CL.body_class("cutter_holder") == "holder"
    assert CL.body_class("spindle") == "spindle"
    assert CL.body_class("link_4") == "arm"
    assert CL.body_class("cutter_tip") is None          # the cutting part has no class
    assert CL.body_class("wiresaw_beam") is None
    assert CL.obstacle_class("part") == "stock"
    assert CL.obstacle_class("turntable_e1_link") == CL.obstacle_class("table") == "table"
    assert CL.obstacle_class("fixture_vice") == CL.obstacle_class("floor") == "pedestal"


@pytest.mark.parametrize("bad", [{"shank": True}, {"shank": "5"}, {"arm": {"stock": False}}])
def test_clearance_refuses_bools_and_strings_with_a_typed_error(bad):
    """Review item 6: True is not 1 mm and "5" is not 5 mm."""
    with pytest.raises(CL.ClearanceTypeError):
        CL.clearance_settings(bad)


def test_stone_notes_are_cell_warnings():
    """Review item 4: the stone and arm notes are WARNINGS texts, so they reach cell_warnings and the headers."""
    from lithocam.studio import program
    msgs = ["step 3: x", "WARNING: " + CL.warning_text("stock_not_modelled", step=3, why="no roughing step before it"),
            "WARNING: " + CL.warning_text("arm_not_covered", step=3), "WARNING: E1 placeholder"]
    got = program._cell_warnings_from(msgs)
    assert len(got) == 2 and got[0].startswith("The stone present before step 3") and "capsule" in got[1]
    assert program._cell_warnings_from(msgs, got) == []


# ------------------------------------------------------------------------------------------------ cable allowance
GEOM = {"free_length_m": 1.4, "clamp_distance_m": 0.9, "forearm_radius_m": 0.10, "pack_radius_m": 0.043,
        "bend_height_m": 0.153, "outside_bend_sign": 1}
NO_CABLE_TABLE = {"no_cable": True, "turned_by": "continuous axis"}


def test_no_cable_data_plans_with_the_placeholder_and_is_not_postable():
    cab = CL.cable_settings(None)
    for k in ("axis4", "axis6", "axis46_sum"):
        assert cab[k]["deg"] == CL.SIMULATION_PLACEHOLDER_DEG and cab[k]["source"] == "simulation placeholder"
    assert cab["table"]["deg"] is None
    assert not cab["postable"]
    assert "cable_not_entered" in cab["flags"] and "table_turn_not_checked" in cab["flags"]
    why = CL.post_refusal(cab)
    assert why.startswith("not posted") and "geometry" in why and "measured_deg" in why
    assert any("Posting is refused" in t for t in CL.cable_warnings(cab))
    # a station without a turntable needs no table entry, but the wrist still needs data
    assert "table_turn_not_checked" not in CL.cable_settings(None, has_table=False)["flags"]


def test_measured_limit_permits_posting():
    with pytest.raises(ValueError):
        CL.cable_settings({"axis46_sum": {"measured_deg": 200.0}})          # a measured limit needs its date
    cab = CL.cable_settings({"axis46_sum": {"measured_deg": 220.0, "date": "2026-11-30"},
                             "table": {"measured_deg": 400.0, "date": "2026-11-30"}})
    assert cab["postable"] and CL.post_refusal(cab) is None
    assert cab["axis46_sum"]["deg"] == 220.0 and cab["axis46_sum"]["source"] == "measured limit"
    assert cab["axis4"]["deg"] is None                    # no placeholder once the sum is entered
    assert CL.table_window_deg(cab) == (-400.0, 400.0)


def test_geometry_rule_permits_posting_and_reports_the_value():
    cab = CL.cable_settings({"geometry": dict(GEOM, torsion_deg_per_m=150.0), "table": NO_CABLE_TABLE})
    wrap = math.degrees((1.4 - 0.9) / (0.10 + 0.043))
    straight = CL.AXIS5_SAFETY_FACTOR * min(150.0 * 1.4, wrap)
    assert cab["wrist"]["source"] == "derived from geometry"
    assert float(CL.axis5_term(cab, 0.0)) == pytest.approx(straight)
    assert "(180/pi)" in cab["wrist"]["how"] and "0.75" in cab["wrist"]["how"]
    assert cab["postable"] and "torsion_not_entered" not in cab["flags"]
    # review item 5: no torsion rating, no default and no post (00dd49d: a vendor 180 deg/m, postable)
    cab = CL.cable_settings({"geometry": dict(GEOM), "table": NO_CABLE_TABLE})
    assert "torsion_not_entered" in cab["flags"] and not cab["postable"]
    assert "torsion rating" in CL.post_refusal(cab) and not hasattr(CL, "VENDOR_TORSION_DEG_PER_M")
    for bad in ({"free_length_m": 0.5, "clamp_distance_m": 0.6, "forearm_radius_m": 0.1, "pack_radius_m": 0.04,
                 "bend_height_m": 0.1}, {"free_length_m": 1.0}, dict(GEOM, slack_m=0.1), dict(GEOM, outside_bend_sign=2)):
        with pytest.raises(ValueError):
            CL.cable_settings({"geometry": bad})
    with pytest.raises(ValueError):
        CL.cable_settings({"table": {"no_cable": True}})                     # who turns it must be stated


# the labelled examples of the cable study (FINDINGS.md, "Axis 5 follow-up"; results_axis5/examples.csv): slack 20
# percent (D0 = L / 1.2), forearm radius 100 mm, clamp offset 10 mm (h = R + r + 0.01 m), rating 180 deg/m
@pytest.mark.parametrize("pack_r,L,b,allowed", [
    (0.02, 1.0, 0, 59.6831), (0.02, 1.0, 45, 23.1206), (0.02, 1.0, 90, 0.0),
    (0.02, 1.5, 0, 89.5247), (0.02, 1.5, 45, 52.9622), (0.02, 1.5, 90, 16.3997),
    (0.043, 1.0, 0, 50.0837), (0.043, 1.0, 45, 13.9736), (0.043, 1.0, 90, 0.0),
    (0.043, 1.5, 0, 75.1256), (0.043, 1.5, 45, 39.0154), (0.043, 1.5, 90, 2.90531)])
def test_axis5_rule_reproduces_the_study_examples(pack_r, L, b, allowed):
    g = {"free_length_m": L, "clamp_distance_m": L / 1.2, "forearm_radius_m": 0.1, "pack_radius_m": pack_r,
         "bend_height_m": 0.1 + pack_r + 0.01, "torsion_deg_per_m": 180.0, "outside_bend_sign": 1}
    cab = CL.cable_settings({"geometry": g, "table": NO_CABLE_TABLE})
    assert float(CL.axis5_term(cab, b)) == pytest.approx(allowed, abs=0.01)

def test_axis5_toward_the_pack_gets_no_credit_and_is_capped():
    cab = CL.cable_settings({"geometry": GEOM, "table": NO_CABLE_TABLE})          # outside when axis 5 > 0
    straight = float(CL.axis5_term(cab, 0.0))
    assert float(CL.axis5_term(cab, -50.0)) == pytest.approx(straight)             # no slack credit
    assert np.isnan(CL.axis5_term(cab, -60.0))                                     # beyond the 55 deg cap: refused
    rule = cab["wrist_rule"]
    Q = np.radians([[0, 0, 0, 10, -60, 0], [0, 0, 0, 10, -50, 0], [0, 0, 0, 10, 20, 0]])
    assert rule.bad(Q).tolist() == [True, False, False]
    # no sign stated: both senses count as toward the pack
    g = {k: v for k, v in GEOM.items() if k != "outside_bend_sign"}
    cab = CL.cable_settings({"geometry": g, "table": NO_CABLE_TABLE})
    assert np.isnan(CL.axis5_term(cab, 60.0)) and float(CL.axis5_term(cab, 45.0)) == pytest.approx(straight)


def test_measured_table_and_the_rule_the_smaller_applies():
    cab = CL.cable_settings({"geometry": GEOM, "table": NO_CABLE_TABLE,
                             "wrist": {"by_axis5": [[-90, 50], [0, 100], [90, 40]], "date": "2026-11-30"}})
    assert cab["wrist"]["source"].startswith("measured limit and derived from geometry")
    assert float(CL.axis5_term(cab, 45.0)) == pytest.approx(70.0)
    assert np.isnan(CL.axis5_term(cab, 100.0))                                     # outside the table: refused
    rule = cab["wrist"] and cab["wrist_rule"]
    # the limit is on the largest of |j4|, |j6| and |j4 + j6|
    Q = np.radians([[0, 0, 0, 60, 0, 30], [0, 0, 0, 101, 0, -50], [0, 0, 0, 40, 0, -100]])
    assert rule.bad(Q).tolist() == [False, True, False]
    flat = CL.cable_settings({"wrist": {"measured_deg": 120.0, "date": "2026-11-30"}, "table": NO_CABLE_TABLE})
    assert flat["postable"] and float(CL.axis5_term(flat, 80.0)) == 120.0 and "axis5_not_counted" in flat["flags"]

def test_cable_feeds_the_wrist_limit_machinery():
    """Over the allowance in use = refused: the rule reaches the round 8 wrist limit machinery (posture, the
    closed-form IK filter and the link planner read the same wrist_sum_bad)."""
    from lithocam.studio.analytic_ik import wrist_sum_bad
    cab = CL.cable_settings({"geometry": GEOM, "table": NO_CABLE_TABLE})
    cfg = posture.wrist_settings(CL.wrist_limit_from_cables(cab))
    assert cfg["cable_rule"] is cab["wrist_rule"] and "cable rule" in posture.wrist_text(cfg)
    ws = posture.wrist_sum(cfg)
    A = float(CL.axis5_term(cab, 0.0))
    lo = np.radians([-170, -65, -180, -300, -130, -360])
    Q = np.radians([[0, 0, 0, A - 1.0, 0, 0], [0, 0, 0, A + 1.0, 0, 0], [0, 0, 0, 0, 0, -(A + 1.0)]])
    assert posture.outside_window(Q, lo, -lo, ws).tolist() == [False, True, True]
    assert wrist_sum_bad(Q.reshape(3, 1, 6), ws)[:, 0].tolist() == [False, True, True]
    w = CL.wrist_limit_from_cables(cab, {"axis6_deg": 120.0, "neutral4_deg": 0.0, "neutral6_deg": 0.0})
    assert w["axis6_deg"] == 120.0 and w["cable_rule"] is cab["wrist_rule"]



def _seg(q_deg, feed, e1_deg=None, yaw=0.0):
    q = np.radians(np.asarray(q_deg, float))
    return SimpleNamespace(q=q, feed=np.asarray(feed, bool), ok=np.ones(len(q), bool),
                           e1=None if e1_deg is None else np.radians(np.asarray(e1_deg, float)), yaw=yaw)


def test_cable_report_peaks_ranges_named_moves_and_axis5():
    cab = CL.cable_settings({"axis46_sum": {"measured_deg": 200.0, "date": "2026-11-30"}, "table": NO_CABLE_TABLE})
    # cut, cut, link (unwind of axis 6 by 300 deg), cut, cut, link with joint 1 turned 120 deg, cut
    q = [[0, 0, 0, 10, 30, 150], [0, 0, 0, 12, 70, 160], [0, 0, 0, 10, 30, 0], [0, 0, 0, 10, 30, -140],
         [0, 0, 0, 10, 30, -130], [60, 0, 0, 10, 30, -130], [120, 0, 0, 10, 30, -130]]
    feed = [1, 1, 0, 1, 1, 0, 1]
    e1 = [0, 5, 5, 10, 10, 200, 200]
    rep = CL.cable_report([_seg(q, feed, e1)], cab)
    a6 = rep["axes"]["axis6"]
    assert a6["peak_deg"] == pytest.approx(160.0) and a6["peak_sample"] == 1
    assert a6["min_deg"] == pytest.approx(-140.0) and a6["range_deg"] == pytest.approx(300.0)
    assert rep["axes"]["axis5"]["max_deg"] == pytest.approx(70.0)
    assert rep["axes"]["table"]["max_deg"] == pytest.approx(200.0)
    assert rep["axes"]["table"]["over"] is None                  # no cable on the table: not limited
    assert rep["allowance_source"]["axis46_sum"]["source"] == "measured limit"
    # |4 + 6| over 100 (half the allowance) at samples 0, 1, 3, 4, 5, 6: the largest axis 5 there is 70 (sample 1)
    h5 = rep["axis5_at_half_sum"]
    assert h5["abs_deg"] == pytest.approx(70.0) and h5["sample"] == 1
    kinds = [m["kind"] for m in rep["named_moves"]]
    assert kinds == ["unwind", "repositioning"]
    u = rep["named_moves"][0]
    assert u["before_sample"] == 1 and u["after_sample"] == 3
    assert u["before"]["axis6"] == pytest.approx(160.0) and u["after"]["axis6"] == pytest.approx(-140.0)
    assert u["before"]["axis5"] == pytest.approx(70.0)
    assert u["end_from_neutral"]["axis6"] == pytest.approx(-140.0)
    r = rep["named_moves"][1]
    assert r["before"]["table"] == pytest.approx(10.0) and r["after"]["table"] == pytest.approx(200.0)
    lines = CL.cable_report_lines(rep)
    assert any(t.startswith("unwind move") for t in lines) and any(t.startswith("axis 5: largest") for t in lines)
    cab2 = CL.cable_settings({"axis46_sum": {"measured_deg": 200.0, "date": "2026-11-30"},
                              "table": {"measured_deg": 90.0, "date": "2026-11-30"}})
    assert CL.cable_report([_seg(q, feed, e1)], cab2)["axes"]["table"]["over"] == 2


# link-move limits entered by the test (studio.link_limits; without them a machine post is refused): TEST fixture values
# for the gate tests here, no EXAMPLE label (owner 2026-12-06: an EXAMPLE value never satisfies a machine post)
LINK_LIMITS = dict(FIXTURE_LINK_LIMITS)


def _ex(st, cable=None):
    """A plan of the station `st` as it is now (its station key), checked for collisions."""
    from lithocam.studio import program
    return program.Expansion([], [], [], key=program.station_key(st, st.programs[0], True), collisions=True,
                             cable=cable)


def test_post_gate_refuses_without_cable_data():
    from lithocam.studio import program
    st = program.Station(turntable={"diameter": 0.8, "height": 0.04, "driven": "e1"})
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st, _ex(st))
    assert "no cable allowance" in str(e.value) and "clamp_distance_m" in str(e.value)
    # the wrist entered, the table not: still refused
    st.cable_allowance = {"geometry": GEOM}
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st, _ex(st))
    assert "turntable" in str(e.value)


def test_cable_refusal_names_the_field_and_simulation_only_posts_with_a_warning():
    from lithocam import post
    from lithocam.studio import program
    st = program.Station(body_clearance=CLEAR)
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st, _ex(st))
    assert e.value.place == ("station", {"name": "cable_wrist_deg"})
    ex = _ex(st)
    ex.records = [post.Rec("start", {"name": "P1"})]
    recs = program.gate_records(st, ex, cable_sim_only=True)
    head = [r.data["text"] for r in recs if r.kind == "comment"]
    assert head[0] == program.CABLE_SIM_BANNER and recs[0].data["name"] == "P1_SIMONLY"
    assert any(CL.WARNINGS["cable_not_entered"] in t for t in head)
    # a plan made with the placeholder: refused for the machine (place: Generate), a warning for simulation only
    st.cable_allowance = {"axis46_sum": {"measured_deg": 220.0, "date": "2026-11-30"}}
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st, _ex(st, cable={"postable": False}))
    assert e.value.place == ("process",)
    head = [r.data["text"] for r in program.gate_records(st, _ex(st, cable={"postable": False}),
                                                          cable_sim_only=True) if r.kind == "comment"]
    assert head[0] == program.CABLE_SIM_BANNER and any("simulation placeholder" in t for t in head)
    # with the allowance entered and a plan made with it, no banner and no SIMONLY name (the link-move limits entered
    # too: without them the post is SIMULATION ONLY, studio.link_limits)
    st.link_limits = LINK_LIMITS
    example_cell(st)          # and the TEST fixture cell setup data (unwind, enclosure statement; owner 2026-12-06)
    # with the allowance entered and a plan made with it, no banner and no SIMONLY name
    ex.key = program.station_key(st, st.programs[0], True)
    recs = program.gate_records(st, ex, cable_sim_only=True)
    assert recs[0].data["name"] == "P1" and program.CABLE_SIM_BANNER not in [r.data.get("text") for r in recs]


def test_simulation_only_export_warns_without_the_banner_and_errors_still_refuse():
    """The explicit export path (simulation_only=True, Session.export_simulation) of a program marked simulated only:
    a missing cable allowance is a header warning; the SIMULATION ONLY banner, the cable banner and the _SIMONLY name
    mark it (until the audit of 2026-12-05 the export path carried neither banner nor name). Under cable_sim_only an
    expansion with errors is still refused."""
    from lithocam import post
    from lithocam.studio import program
    st = program.Station()
    ex = _ex(st)
    ex.records = [post.Rec("start", {"name": "P1"})]
    ex.simulated_only = "P1 runs after machine_until: simulated only"
    recs = program.gate_records(st, ex, simulation_only=True)
    head = [r.data["text"] for r in recs if r.kind == "comment"]
    # every simulation-only post carries the SIMULATION ONLY banner and the _SIMONLY name (audit 2026-12-05; merge audit
    # 2026-12-07: the name and the banner together mark it), the export path too, and the cell data banners on either
    # path (program.gate_records: the cable allowance is not entered here)
    assert recs[0].data["name"] == "P1_SIMONLY" and program.SIMULATION_ONLY_BANNER in head
    assert program.CABLE_SIM_BANNER in head
    assert any(CL.WARNINGS["cable_not_entered"] in t for t in head)
    bad = _ex(st)
    bad.records = [post.Rec("start", {"name": "P1"})]
    bad.errors.append("step 2: the tool T9 is not in the library")
    assert bad.has_errors
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st, bad, cable_sim_only=True)
    assert "fix first" in str(e.value) and "T9" in str(e.value)


def test_refusal_field_per_flag():
    assert CL.refusal_field({"flags": ["cable_not_entered", "table_turn_not_checked"]}) == "cable_wrist_deg"
    assert CL.refusal_field({"flags": ["table_turn_not_checked"]}) == "cable_table_deg"
    assert CL.refusal_field({"flags": ["torsion_not_entered"]}) == "cable_torsion_deg_per_m"
    assert CL.refusal_field({"flags": []}) == "cable_wrist_deg"                  # nothing flagged: the first field
    assert CL.refusal_field({"flags": ["axis5_not_counted"]}) == "cable_wrist_deg"   # a flag with no field of its own


def test_post_gate_measured_limit_posts_with_the_source_in_the_header():
    from lithocam.studio import program
    st = program.Station(cable_allowance={"axis46_sum": {"measured_deg": 220.0, "date": "2026-11-30"}},
                         body_clearance=CLEAR, link_limits=LINK_LIMITS)
    example_cell(st)          # the TEST fixture cell setup data a machine post needs (owner 2026-12-06)
    head = [r.data["text"] for r in program.gate_records(st, _ex(st)) if r.kind == "comment"]
    assert any(t.startswith("cable allowance:") and "measured limit" in t for t in head)
    assert not any("Posting is refused" in t for t in head)
    assert any(CL.WARNINGS["axis5_not_counted"] in t for t in head)        # a flat measured limit


def test_post_gate_geometry_rule_posts_and_names_the_derived_value():
    from lithocam.studio import program
    st = program.Station(turntable=dict({"diameter": 0.8, "height": 0.04, "driven": "e1"}, **EXAMPLE_E1),
                         cable_allowance={"geometry": TORS, "table": NO_CABLE_TABLE}, body_clearance=CLEAR,
                         link_limits=LINK_LIMITS)
    example_cell(st)          # the TEST fixture cell setup data a machine post needs (owner 2026-12-06)
    head = [r.data["text"] for r in program.gate_records(st, _ex(st)) if r.kind == "comment"]
    A = float(CL.axis5_term(CL.cable_settings(st.cable_allowance), 0.0))
    assert any("derived from geometry" in t and "{:.1f}".format(A) in t for t in head)
    assert not any("torsion" in t and t.startswith("WARNING") for t in head)        # a rating entered: no warning


def test_the_placeholder_never_posts():
    """A plan made with the simulation placeholder is refused even after cable data were entered later."""
    from lithocam.studio import program
    st = program.Station(cable_allowance={"axis46_sum": {"measured_deg": 220.0, "date": "2026-11-30"}},
                         body_clearance=CLEAR)
    # the plan's key is the station's now, so the placeholder (not the station key) is what refuses it
    placeholder_plan = _ex(st, cable={"postable": False, "allowance": {"axis46_sum": CL.SIMULATION_PLACEHOLDER_DEG}})
    with pytest.raises(program.PostRefused) as e:
        program.gate_records(st, placeholder_plan)
    assert "placeholder" in str(e.value) and e.value.sim_only        # Post offers SIMULATION ONLY for it


def test_limited_robot_solver_refuses_beyond_the_rule(monkeypatch):
    """The numeric solver of the step's robot copy (re-solves, repair ladder, link ends) does not return a solution
    beyond the cable rule as found."""
    from lithocam.studio import program
    from lithocam.studio.analytic_ik import wrist_sum_bad
    cab = CL.cable_settings({"geometry": GEOM, "table": NO_CABLE_TABLE})
    cfg = posture.wrist_settings(CL.wrist_limit_from_cables(cab))
    r = program.load_robot("irb6700")
    q_bent = np.radians([10.0, 10.0, -10.0, 0.0, -80.0, 0.0])       # 80 deg toward the pack: beyond the 55 deg cap
    q_ok = np.radians([10.0, 10.0, -10.0, 20.0, 30.0, 10.0])
    answers = iter([(q_bent, True), (q_ok, True)])
    monkeypatch.setattr(r, "solve_pose", lambda T, seed, *a, **k: next(answers), raising=False)
    rw = posture.limited_robot(r, cfg)
    assert rw.solve_pose(np.eye(4), q_bent)[1] is False
    assert rw.solve_pose(np.eye(4), q_ok)[1] is True
    assert bool(wrist_sum_bad(q_bent[None], rw.wrist_sum)[0]) and not bool(wrist_sum_bad(q_ok[None], rw.wrist_sum)[0])


# ------------------------------------------------------------------------------------------------ review 2026-11-28
TORS = dict(GEOM, torsion_deg_per_m=180.0)           # an EXAMPLE rating for these tests


def test_a_measured_axis_limit_and_the_rule_the_smaller_applies():
    """Review item 6: a measured axis 4 limit alone kept the geometry rule out (00dd49d took the weaker)."""
    cab = CL.cable_settings({"geometry": TORS, "axis4": {"measured_deg": 300.0, "date": "2026-11-30"},
                             "table": NO_CABLE_TABLE})
    assert cab["wrist_rule"] is not None and cab["wrist"]["source"] == "derived from geometry"
    flat = CL.cable_settings({"geometry": TORS, "wrist": {"measured_deg": 400.0, "date": "2026-11-30"},
                              "table": NO_CABLE_TABLE})
    assert float(CL.axis5_term(flat, 0.0)) == pytest.approx(float(CL.axis5_term(cab, 0.0)))   # 150.3 < 400


@pytest.mark.parametrize("bad", [
    {"wrist": {"measured_deg": float("inf"), "date": "d"}}, {"wrist": {"measured_deg": 1e9, "date": "d"}},
    {"wrist": {"measured_deg": True, "date": "d"}}, {"wrist": {"measured_deg": "270", "date": "d"}},
    {"axis46_sum": {"measured_deg": float("nan"), "date": "d"}},
    {"geometry": dict(TORS, free_length_m=float("inf"))}, {"geometry": dict(TORS, torsion_deg_per_m=float("nan"))},
    {"geometry": dict(TORS, torsion_deg_per_m=-5.0)}, {"geometry": dict(TORS, torsion_deg_per_m=0.0)},
    {"wrist": {"by_axis5": [[0, 100], [float("nan"), 50]], "date": "d"}},
    {"wrist": {"by_axis5": [[0, 100], [45, float("nan")]], "date": "d"}},
    {"wrist": {"measured_deg": 270.0, "date": "d"}, "table_neutral_deg": float("nan")},
    {"wrist": {"measured_deg": 270.0, "date": "d"}, "neutral4_deg": float("nan")},
    {"wrist": {"measured_deg": 270.0, "date": "d"}, "neutral6_deg": float("inf")}])
def test_bad_cable_inputs_are_refused_with_a_typed_error(bad):
    """Review items 3 and 4: inf, absurd, bool, string, NaN values and NaN neutral angles are refused."""
    with pytest.raises(CL.CableInputError):
        CL.cable_settings(dict(bad, table=NO_CABLE_TABLE))


def test_nan_never_reads_as_within_the_limit():
    """Review item 3: a NaN angle in the report counts as over the limit, not within it."""
    cab = CL.cable_settings({"axis46_sum": {"measured_deg": 270.0, "date": "d"}, "table": NO_CABLE_TABLE})
    seg = SimpleNamespace(q=np.radians([[0, 0, 0, 10, 0, 10], [0, 0, 0, np.nan, 0, 0]]), e1=None, yaw=0.0,
                          feed=np.array([True, True]), ok=np.array([True, True]))
    rep = CL.cable_report([seg], cab)
    assert rep["axes"]["axis46_sum"]["over"] == 1


def test_the_report_names_the_factor_and_the_cap_only_for_the_geometry_rule():
    """Review item 9: a flat measured limit has no factor and no toward-pack cap."""
    seg = SimpleNamespace(q=np.radians([[0, 0, 0, 10, 20, 10]]), e1=None, yaw=0.0, feed=np.array([True]),
                          ok=np.array([True]))
    flat = CL.cable_settings({"wrist": {"measured_deg": 270.0, "date": "d"}, "table": NO_CABLE_TABLE})
    lines = CL.cable_report_lines(CL.cable_report([seg], flat))
    assert not any("factor" in ln or "toward-pack cap" in ln for ln in lines)
    geo = CL.cable_settings({"geometry": TORS, "table": NO_CABLE_TABLE})
    assert any("factor 0.75" in ln for ln in CL.cable_report_lines(CL.cable_report([seg], geo)))


def test_measured_axis_limits_are_checked_at_post(tmp_path):
    """Review item 2 (the reviewer's disc2 case): measured axis 4, axis 6 and axis 4 + axis 6 limits of 270 deg on
    the disc saw example; 00dd49d posted |axis 4 + axis 6| = 534.8 deg. Now CABLE_ALLOWANCE and no post."""
    pytest.importorskip("tesseract_robotics", reason="the disc saw example plans on Tesseract; without it nothing is simulated")
    import runpy
    import sys
    from pathlib import Path
    from lithocam.studio import api
    root = Path(__file__).resolve().parents[2]
    ex = root / "skills" / "lithocam-operations" / "examples" / "ops_disc_saw.py"
    got = {}
    orig_set, orig_sim, orig_post = api.Session.set_cable_allowance, api.Session.simulate, api.Session.post

    def setc(self, v):
        return orig_set(self, {k: {"measured_deg": 270.0, "date": "x"} for k in ("axis4", "axis6", "axis46_sum")}
                        | {"table": v["table"]})

    def sim(self, *a, **k):
        r = orig_sim(self, *a, **k)
        got["codes"] = sorted({i.code for i in r.issues if i.severity == "error"})
        axes = (getattr(r.expansion, "cable", None) or {}).get("axes") or {}
        got["peaks"] = {k: (axes.get(k) or {}).get("peak_deg", 1e9) for k in ("axis4", "axis6", "axis46_sum")}
        return r

    def post(self, *a, **k):
        try:
            return orig_post(self, *a, **k)
        except api.ApiError as e:
            got["refused"] = str(e)
            raise
    mp = pytest.MonkeyPatch()
    mp.setattr(api.Session, "set_cable_allowance", setc)
    mp.setattr(api.Session, "simulate", sim)
    mp.setattr(api.Session, "post", post)
    mp.setattr(sys, "argv", [str(ex), "--set", "OUT_DIR=" + str(tmp_path)])
    try:
        runpy.run_path(str(ex), run_name="__main__")
    except SystemExit:
        pass
    finally:
        mp.undo()
    # refused with CABLE_ALLOWANCE, or posted with every measured axis inside 270 deg (00dd49d posted 534.8)
    if got.get("codes") == ["CABLE_ALLOWANCE"]:
        assert "cable allowance" in got.get("refused", "")
    else:
        assert got.get("codes") == [] and "refused" not in got
        assert all(abs(got["peaks"][k]) <= 270.0 + 1e-6 for k in ("axis4", "axis6", "axis46_sum")), got["peaks"]


def test_measured_axis_limits_refuse_at_post():
    """Review item 2: a measured axis limit that posted samples pass is a CABLE_ALLOWANCE error (none on 00dd49d)."""
    cab = CL.cable_settings({k: {"measured_deg": 270.0, "date": "d"} for k in ("axis4", "axis6", "axis46_sum")}
                            | {"table": NO_CABLE_TABLE})
    seg = SimpleNamespace(q=np.radians([[0, 0, 0, 250, 0, 284.8], [0, 0, 0, 10, 0, 10]]), e1=None, yaw=0.0,
                          feed=np.array([True, True]), ok=np.array([True, True]))
    errs = CL.axis_over_errors(cab, CL.cable_report([seg], cab))
    assert [n for _, n in errs] == [1, 1] and "axis 4 + axis 6" in errs[1][0] and "534.8" in errs[1][0]


def test_unknown_cable_keys_and_nan_rows():
    """Re-review of ede5787: an unknown key is a CableInputError; a NaN joint row is outside the sum window and the
    joint window at plan time (wrist_sum_bad on the tuple path, posture.outside_window)."""
    from lithocam.studio.analytic_ik import wrist_sum_bad
    for bad in ({"wristt": {}}, {"geometry": dict(TORS, slack_m=0.1)}, {"wrist": {"measured_deg": 270.0, "date": "d",
                                                                               "x": 1}}):
        with pytest.raises(CL.CableInputError):
            CL.cable_settings(dict(bad, table=NO_CABLE_TABLE))
    W = np.array([[0, 0, 0, 0.1, 0, 0.1], [0, 0, 0, np.nan, 0, 0.0]])
    assert wrist_sum_bad(W, (0.0, 1.0)).tolist() == [False, True]
    lo, hi = np.full(6, -3.0), np.full(6, 3.0)
    assert posture.outside_window(W, lo, hi).tolist() == [False, True]
    assert posture.outside_window(W, lo, hi, (0.0, 1.0)).tolist() == [False, True]

