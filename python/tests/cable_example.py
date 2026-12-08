# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cell data for the tests that plan and post a station and are not about the cable allowance, the body clearance,
the turntable's E1 axis data or the cell setup checklist (owner's rulings 2026-11-24, 2026-12-05 and 2026-12-06:
without them nothing is posted for the machine).

Two kinds, never mixed up (owner decision 2026-12-06: an EXAMPLE value never satisfies a machine post):
  TEST FIXTURE values (example_cable, example_cell; aliases fixture_cable, fixture_cell): the numbers a user would
      enter on the Cell setup page, entered here by the test and labelled "TEST fixture" in their notes and dates.
      They are test code values, NOT a measurement of any cell, and carry no EXAMPLE label, so a test may machine-post
      on them. The function names are older than the decision; the values they enter are fixture values.
  EXAMPLE values (EXAMPLE_* constants, example_labelled): the same numbers labelled EXAMPLE, for the tests about
      EXAMPLE data: their machine post is refused, their SIMULATION ONLY post carries EXAMPLE VALUES.

The numbers: 270 deg is the joint restriction of Carlson et al. 2016 (Procedia CIRP 44) for another robot and dress
pack; 360 deg on the table is a stated limit of these tests."""
import copy

EXAMPLE_CABLE = {"wrist": {"measured_deg": 270.0, "date": "EXAMPLE, not a measurement"},
                 "table": {"measured_deg": 360.0, "date": "EXAMPLE, not a measurement"}}
# EXAMPLE of a dressing that does not limit the wrist within the joint ranges (720 deg: two full turns, the input
# bound of studio.cell_limits): for the tests whose plans turn the wrist past 270 deg and are not about the allowance.
EXAMPLE_CABLE_WIDE = {"wrist": {"measured_deg": 720.0, "date": "EXAMPLE, not a measurement"},
                      "table": {"measured_deg": 360.0, "date": "EXAMPLE, not a measurement"}}
# EXAMPLE safe height and approach distance of the tool-upright links (studio.upright, owner 2026-12-05: no default,
# a machine post of a milling program without them is refused)
EXAMPLE_SAFE_HEIGHT = {"mm": 150.0, "note": "EXAMPLE, not set for a cell"}
EXAMPLE_APPROACH = {"mm": 20.0, "note": "EXAMPLE, not set for a cell"}
# EXAMPLE link-move limits and controlled-unwind data (studio.link_limits, owner 2026-12-05: no default, a machine post
# without the limits is refused): 25 % axis speed, 90 deg travel per link, an unwind pose with the tool straight down
# (checked by forward kinematics with the W7 cutter) and a 10 s spindle run-down
EXAMPLE_LINK_LIMITS = {"joint_speed_pct": 25.0, "max_travel_deg": 90.0, "note": "EXAMPLE, not set for a cell"}
EXAMPLE_UNWIND_POSE = {"ur10e": [0.0, -90.0, 90.0, -90.0, -90.0, 0.0], "kr120": [0.0, -90.0, 90.0, 0.0, 90.0, 0.0],
                       "kr480_r3330_mt": [0.0, -90.0, 90.0, 0.0, 90.0, 0.0],
                       "kr500_r2830_mt": [0.0, -90.0, 90.0, 0.0, 90.0, 0.0], "irb6700": [0.0, 0.0, 0.0, 0.0, 90.0, 0.0],
                       "ur20": [0.0, -90.0, 90.0, -90.0, -90.0, 0.0], "ur30": [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]}
EXAMPLE_RUNDOWN_S = 10.0
# body clearance: 0 mm for every body class, contact only, so the plans of these tests stay the plans they were
# written for (the planner's value when nothing is entered). Not a value of any cell.
EXAMPLE_BODY_CLEARANCE = {"shank": 0.0, "holder": 0.0, "spindle": 0.0, "arm": 0.0}
# E1 axis data of a turntable driven as E1: the values the planner uses when none is entered
# (studio.program.TABLE_E1_DEFAULTS), so the plans stay the same. Not the data of any table.
EXAMPLE_E1 = {"e1_limits_deg": [-360.0, 360.0], "e1_speed_deg_s": 30.0, "e1_max_step_deg": 10.0}

# ------------------------------------------------------------------ TEST FIXTURE values (entered by the test)
FIXTURE_DATE = "2026-12-06 (TEST fixture entered by the test, not a measurement of any cell)"
FIXTURE_NOTE = "TEST fixture entered by the test, not the value of any cell"
FIXTURE_NO_ENCLOSURE = "TEST fixture: the test cell has no enclosure body (stated by the test, not of any cell)"


def _fixture(d):
    """A copy of an EXAMPLE entry with its EXAMPLE label replaced by the TEST fixture label (same numbers)."""
    out = copy.deepcopy(d)
    for e in (out.values() if all(isinstance(v, dict) for v in out.values()) else [out]):
        if "date" in e:
            e["date"] = FIXTURE_DATE
        if "note" in e:
            e["note"] = FIXTURE_NOTE
    return out


FIXTURE_CABLE = _fixture(EXAMPLE_CABLE)
FIXTURE_CABLE_WIDE = _fixture(EXAMPLE_CABLE_WIDE)
FIXTURE_SAFE_HEIGHT = _fixture(EXAMPLE_SAFE_HEIGHT)
FIXTURE_APPROACH = _fixture(EXAMPLE_APPROACH)
FIXTURE_LINK_LIMITS = _fixture(EXAMPLE_LINK_LIMITS)


def _unwind(robot, note):
    return {"pose_deg": list(EXAMPLE_UNWIND_POSE[robot]), "spindle_rundown_s": EXAMPLE_RUNDOWN_S, "note": note}


def example_cable(obj, wide: bool = False):
    """obj (an api.Session or a program.Station) with TEST FIXTURE cell data entered where it has none: the cable
    allowance (FIXTURE_CABLE, FIXTURE_CABLE_WIDE when `wide`), the body clearance (0 mm), the E1 data of a turntable
    driven as E1, and example_cell's items; obj back. Call it before planning: the entries are part of the station
    key."""
    st = getattr(obj, "station", obj)
    if getattr(st, "cable_allowance", None) in (None, {}):
        st.cable_allowance = copy.deepcopy(FIXTURE_CABLE_WIDE if wide else FIXTURE_CABLE)
    if getattr(st, "body_clearance", None) in (None, {}):
        st.body_clearance = copy.deepcopy(EXAMPLE_BODY_CLEARANCE)
    example_e1(st)
    example_cell(st)
    return obj


def example_cell(obj):
    """obj with the TEST FIXTURE cell setup data the checklist asks of every machine post (owner 2026-12-06), where
    it has none: the link-move limits, safe height and approach, the unwind pose and run-down, the statement of no
    enclosure body, the positioner gap (0 mm) and the positioner pose (the numbers of positioner.EXAMPLE_POSE, so the
    plans stay the same, entered by the test). Never the cable, the clearances or the E1 data, which the gate tests
    are about. No EXAMPLE label: a machine post may run on them; obj back."""
    from lithocam.studio import cell_setup
    st = getattr(obj, "station", obj)
    if getattr(st, "link_limits", None) is None:
        st.link_limits = copy.deepcopy(FIXTURE_LINK_LIMITS)
    if getattr(st, "safe_height_mm", None) is None:
        st.safe_height_mm = copy.deepcopy(FIXTURE_SAFE_HEIGHT)
    if getattr(st, "approach_mm", None) is None:
        st.approach_mm = copy.deepcopy(FIXTURE_APPROACH)
    if getattr(st, "unwind", None) is None and st.robot in EXAMPLE_UNWIND_POSE:
        st.unwind = _unwind(st.robot, FIXTURE_NOTE)
    if getattr(st, "enclosure", None) is None and not (getattr(st, "cell_setup", None) or {}).get("no_enclosure"):
        cell_setup.state_no_enclosure(st, FIXTURE_NO_ENCLOSURE)
    bc = getattr(st, "body_clearance", None)
    if getattr(st, "positioner", None) and isinstance(bc, dict) and bc.get("positioner") is None:
        st.body_clearance = dict(bc, positioner=0.0)
    pos = getattr(st, "positioner", None)
    # only a pose not entered (absent or None) or the EXAMPLE pose is filled in; a value the test entered (False, a pose
    # with a bad number) is kept, so the gate refuses it at its field (positioner fix 8)
    pose = pos.get("pose") if isinstance(pos, dict) else None
    if isinstance(pos, dict) and (pose is None or (isinstance(pose, dict) and pose.get("example"))):
        from lithocam import positioner as pz
        st.positioner = dict(pos, pose={"xyz_mm": list(pz.EXAMPLE_POSE["xyz_mm"]),
                                        "yaw_deg": pz.EXAMPLE_POSE["yaw_deg"], "note": FIXTURE_NOTE})
    fixture_robot(st)
    return obj


def fixture_robot(obj):
    """obj with the robot-side data a machine post needs (owner decision 2026-12-06, "block what is safety-relevant"),
    entered by the test where it has none: the joint acceleration (the number of ratecheck.EXAMPLE_JOINT_ACCEL, so the
    rate check is the same) and the spindle (the robot's default preset, its sizes copied, its source the TEST fixture
    label, so the plans are the same). A spindle the test chose itself is kept as it is; obj back."""
    from lithocam import ratecheck
    from lithocam.studio import spindles
    st = getattr(obj, "station", obj)
    if getattr(st, "joint_accel", None) is None and st.robot in ratecheck.EXAMPLE_JOINT_ACCEL:
        st.joint_accel = float(ratecheck.EXAMPLE_JOINT_ACCEL[st.robot])
    if getattr(st, "spindle", None) is None:
        import json
        d = json.loads(json.dumps(spindles.to_dict(st.spindle_model())))      # as a station file holds it
        d["source"] = FIXTURE_NOTE
        st.spindle = d
    if (getattr(st, "cell_post", None) or {}).get("ur_linear_accel") is None:
        # the URScript movel / movep a= (program.ur_accel): the writer's former 0.5 m/s2, entered as a TEST fixture
        st.cell_post = dict(getattr(st, "cell_post", None) or {}, ur_linear_accel={"m_s2": 0.5, "source": FIXTURE_NOTE})
    return obj


fixture_cable, fixture_cell = example_cable, example_cell


def example_labelled(obj, wide: bool = False):
    """obj with the EXAMPLE-labelled cell data (the EXAMPLE_* values, the EXAMPLE unwind, the EXAMPLE no-enclosure
    statement, the positioner's EXAMPLE pose left as it is) where it has none: for the tests about EXAMPLE values. A
    machine post on it is refused naming each EXAMPLE item; a SIMULATION ONLY post carries EXAMPLE VALUES; obj back."""
    from lithocam.studio import cell_setup
    st = getattr(obj, "station", obj)
    if getattr(st, "cable_allowance", None) in (None, {}):
        st.cable_allowance = copy.deepcopy(EXAMPLE_CABLE_WIDE if wide else EXAMPLE_CABLE)
    if getattr(st, "body_clearance", None) in (None, {}):
        st.body_clearance = copy.deepcopy(EXAMPLE_BODY_CLEARANCE)
    example_e1(st)
    for k, v in (("link_limits", EXAMPLE_LINK_LIMITS), ("safe_height_mm", EXAMPLE_SAFE_HEIGHT),
                 ("approach_mm", EXAMPLE_APPROACH)):
        if getattr(st, k, None) is None:
            setattr(st, k, copy.deepcopy(v))
    if getattr(st, "unwind", None) is None and st.robot in EXAMPLE_UNWIND_POSE:
        st.unwind = _unwind(st.robot, "EXAMPLE, not taught on a cell")
    if getattr(st, "enclosure", None) is None and not (getattr(st, "cell_setup", None) or {}).get("no_enclosure"):
        cell_setup.state_no_enclosure(st, cell_setup.EXAMPLE_NO_ENCLOSURE)
    bc = getattr(st, "body_clearance", None)
    if getattr(st, "positioner", None) and isinstance(bc, dict) and bc.get("positioner") is None:
        st.body_clearance = dict(bc, positioner=0.0)
    return obj


def example_e1(obj):
    """obj (an api.Session or a program.Station) with EXAMPLE_E1 entered for each E1 value its turntable driven as E1
    does not set (no label: the planner's own numbers, entered by the test); obj back."""
    st = getattr(obj, "station", obj)
    tt = getattr(st, "turntable", None)
    if isinstance(tt, dict) and tt.get("driven") == "e1":
        for k, v in EXAMPLE_E1.items():
            if tt.get(k) is None:
                tt[k] = copy.deepcopy(v)
    return obj
