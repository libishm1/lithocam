# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The cell setup (owner plan 2026-12-05, plans/PLAN_CELL_SETUP_PAGE_2026-12-05.md): one readiness checklist per cell,
the safe starter values, and the cell file (.lcc.json). No Qt (the page is studio.cell_setup_ui).

One source of truth. `checklist(station)` is the only list of what a cell needs before a machine post. The Cell setup
page shows it, the Problems panel lists its rows (problems_ui), and the post gate (program.gate_records -> `gate`)
refuses a machine post on every item the list marks as blocking. Each item reads the same functions the planner and
the older gate checks read (cell_limits, link_limits, enclosure, controller, program.station_axes): nothing here
holds a second copy of a rule.

Three kinds of value, never a silent default:
  data sheet   public specs of the chosen robot (joint speeds from its URDF, named as the source);
  starter      a safe starter value (STARTERS), shown with its reason and source and accepted explicitly with
               accept_starters. Each one makes the robot slower or more restricted when it is wrong, never less safe:
               a lower link speed, a shorter link travel, a smaller cable allowance, larger clearances, a narrower
               tool-down cone. A machine post with accepted starters is allowed (owner decision 2026-12-05); the
               program header, the setup sheet and the first-run checklist carry STARTER_BANNER, and the item stays
               amber until the user enters a value of the cell. A value equal to its starter is a starter, whatever
               record says otherwise (a starter is never taken for measured).
  enter/teach  no starter is possible: the unwind pose and the spindle run-down, the enclosure, the controller
               generation, the external axis roles. Machine posts stay refused until they are entered (simulation
               posts carry SIMULATION ONLY).

The gate holds for EVERY station (owner decision 2026-12-06): a machine post needs the list done, whether or not the
station was set up on the page; a simulation post lists what is missing in its SIMULATION ONLY line.

EXAMPLE values (link_limits.set_example_link_data, the tests' EXAMPLE helpers): link limits, unwind and home data
whose note starts with EXAMPLE, cable limits dated EXAMPLE, the statement EXAMPLE_NO_ENCLOSURE and the positioner's
EXAMPLE pose. They are for examples and simulation only (owner decision 2026-12-06): an EXAMPLE value counts as NOT
ENTERED for a machine post, its item is red and blocks (the refusal names each EXAMPLE item); a SIMULATION ONLY post
with one carries EXAMPLE_BANNER in its header. The enclosure's own EXAMPLE bodies, zones and cones stay refused for
the machine (studio.enclosure).

The cell file (lithocam.cell/1): {"schema", "name", "saved", "fields": {CELL_FIELDS}, "starters"}; save_cell writes
it, load_cell reads and checks it, apply_cell puts it on a station (any number of stations).
"""
from __future__ import annotations

import copy
import datetime
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

SCHEMA = "lithocam.cell/1"
SUFFIX = ".lcc.json"
STARTER_BANNER = "STARTER VALUES, verify on the cell"
STARTER_SOURCE = "starter"       # the source word of a starter cone (studio.enclosure.CONE_SOURCES)
EXAMPLE_BANNER = "EXAMPLE VALUES, not the values of any cell (examples and tests only)"
# the statement that a cell has no enclosure body lives in the cell setup record (Station.cell_setup["no_enclosure"]),
# outside Station.enclosure (whose entries are collision bodies and zones); the EXAMPLE statement for examples and tests
EXAMPLE_NO_ENCLOSURE = "EXAMPLE: no enclosure body stated for this example station; not the statement of any cell"

# the Station fields a cell file holds (cell data, not job data); the order is the page's
CELL_FIELDS = ("robot", "joint_accel", "controller", "cell_io", "cable_allowance", "body_clearance", "turntable", "positioner", "axes",
               "link_limits", "unwind", "home", "homes", "enclosure", "tool_direction", "spindle", "end_effector",
               "floor_z_mm", "cell_post")

SECTIONS = (("robot", "Robot and controller"), ("cables", "Cables"), ("clearances", "Clearances"),
            ("axes", "Axes and roles"), ("links", "Link limits, unwind pose and spindle run-down"),
            ("homes", "Home per configuration"), ("enclosure", "Enclosure and cone"),
            ("spindle", "Spindle and end effector"))

READY, STARTER, MISSING, NOT_USED, EXAMPLE = "ready", "starter", "missing", "not used", "example"


@dataclass
class Item:
    key: str                 # stable id (the page's field cs_<key>, the gate's place)
    section: str             # SECTIONS key
    label: str               # what it is, in plain words
    kind: str                # "data sheet", "starter" (a starter exists) or "enter" (enter or teach)
    state: str               # READY, STARTER, MISSING or NOT_USED
    required: bool           # MISSING refuses a machine post (when the gate is active)
    text: str = ""           # the value or what is missing, in words
    source: str = ""         # where the value comes from
    how: str = ""            # the guided step to enter, teach or measure it
    gating: bool = True      # every station (owner decision 2026-12-06)
    hard: bool = False       # MISSING is a hard refusal: no SIMULATION ONLY post either (an invalid spindle preset)

    @property
    def blocks(self) -> bool:
        """Refuses a machine post: a required item not entered, or ANY item holding an EXAMPLE value (an EXAMPLE value
        counts as not entered for a machine post, owner decision 2026-12-06; an EXAMPLE home is used by the program,
        so it blocks although a home is optional)."""
        return self.gating and ((self.required and self.state == MISSING) or self.state == EXAMPLE)

    @property
    def field(self) -> str:
        return "cs_" + self.key

    @property
    def colour(self) -> str:
        """The theme colour name of the item's mark: green ready, amber starter or not entered, red blocking (an
        EXAMPLE value is red: it never satisfies a machine post)."""
        if self.state == READY or self.state == NOT_USED:
            return "state_ready"
        if (self.state == MISSING and self.required) or self.state == EXAMPLE:
            return "state_error"
        return "state_check"


def today() -> str:
    return datetime.date.today().isoformat()


def gating(station) -> bool:
    """The checklist gates the machine posts of every station (owner decision 2026-12-06)."""
    return True


def ensure_record(station) -> dict:
    """The station's cell setup record (created empty: the checklist gates its posts from now on)."""
    if getattr(station, "cell_setup", None) is None:
        station.cell_setup = {}
    return station.cell_setup


# ------------------------------------------------------------------ starter values
STARTER_NOTE = STARTER_BANNER + " (starter value accepted {date})"


def _starter_link(station) -> dict:
    return {"joint_speed_pct": 10.0, "max_travel_deg": 30.0}


def _starter_cable(station) -> dict:
    from .cell_limits import STARTER_MAX_DEG            # the cap cable_settings holds a starter to
    out = {"wrist_deg": STARTER_MAX_DEG}
    if getattr(station, "turntable", None):
        out["table_deg"] = STARTER_MAX_DEG
    return out


def _starter_clearance(station) -> dict:
    out = {"shank": 10.0, "holder": 20.0, "spindle": 30.0, "arm": 50.0}
    if getattr(station, "positioner", None):
        out["positioner"] = 50.0
    return out


def _starter_cone(station) -> dict:
    from .enclosure import STARTER_CONE_MAX_DEG         # the cap the enclosure holds a starter cone to
    return {"name": "starter tool-down cone", "preset": "tool_down", "half_angle_deg": STARTER_CONE_MAX_DEG,
            "source": STARTER_SOURCE}


# each starter: the value for the station, what it replaces, why it is on the safe side, where it comes from. The
# numbers are the starter rule's (owner plan 2026-12-05: slower, smaller, more clearance); none is a paper value or
# the value of any cell (paper values are cell specific)
STARTERS = {
    "link_limits": dict(
        value=_starter_link, label="Link-move limits",
        reason="a wrong value only makes the links slower and cuts them into shorter pieces: 10 % is below the 25 % "
               "and 30 deg below the 90 deg of the EXAMPLE link data, and no link moves at all without an entry",
        replaces="no entry (machine post refused) or the EXAMPLE values (25 %, 90 deg)",
        source="the starter rule of the owner's plan (PLAN_CELL_SETUP_PAGE_2026-12-05): a low share of the data-sheet "
               "axis speed and a small joint travel per link"),
    "cable_allowance": dict(
        value=_starter_cable, label="Cable allowance",
        reason="a wrong value only restricts the wrist and the table more: half the 180 deg simulation placeholder; "
               "a measured limit or the dressing measurements replace it",
        replaces="no entry (the 180 deg simulation placeholder, machine post refused)",
        source="the starter rule of the owner's plan (PLAN_CELL_SETUP_PAGE_2026-12-05): the smallest plausible cable "
               "allowance"),
    "body_clearance": dict(
        value=_starter_clearance, label="Body clearances",
        reason="a wrong value only keeps the bodies farther away (more refused moves, never a closer one): the "
               "value it replaces is 0 mm, contact only",
        replaces="no entry (0 mm, contact only)",
        source="the starter rule of the owner's plan (PLAN_CELL_SETUP_PAGE_2026-12-05): larger clearances"),
    "cone": dict(
        value=_starter_cone, label="Tool-direction cone",
        reason="a wrong value only narrows the tool directions: the tool-upright rule allows 90 deg; every cone in "
               "force is checked, so the starter can only narrow",
        replaces="the tool-upright rule alone (90 deg about down)",
        source="the starter rule of the owner's plan (PLAN_CELL_SETUP_PAGE_2026-12-05): a narrow tool-down cone"),
}


def starter_value(key: str, station):
    return STARTERS[key]["value"](station)


def starter_text(key: str, station) -> str:
    """The starter value of an item for this station, in words (from the value itself)."""
    v = starter_value(key, station)
    if key == "cable_allowance":
        return "the wrist turns at most {:g} deg each way from neutral (axis 4, axis 6 and |axis 4 + axis 6|){}".format(
            v["wrist_deg"], "; the turntable at most {:g} deg each way".format(v["table_deg"]) if "table_deg" in v
            else "")
    if key == "body_clearance":
        return ", ".join("{} {:g} mm".format(k, mm) for k, mm in v.items() if k != "positioner") + \
            " from the stone, the table and the pedestal" + \
            ("; {:g} mm from the positioner".format(v["positioner"]) if "positioner" in v else "")
    if key == "link_limits":
        return "link moves at {:g} % of each axis's data-sheet top speed, at most {:g} deg per axis per move".format(
            v["joint_speed_pct"], v["max_travel_deg"])
    return "the tool within {:g} deg of straight down on every move".format(v["half_angle_deg"])


def marked_measured(station, key: str) -> Optional[dict]:
    """The user's mark that an item's value is the cell's own (mark_measured), or None."""
    m = ((getattr(station, "cell_setup", None) or {}).get("measured") or {}).get(key)
    return m if isinstance(m, dict) and str(m.get("source") or "").strip() else None


def mark_measured(station, key: str, source: str, date: Optional[str] = None) -> None:
    """The user states that the value of a starter item is now the cell's own, with its source (how it was measured or
    where it comes from). Only then does an accepted starter, or a value equal to a starter, stop being a starter
    (audit 2026-12-06 round 2: an edit, even to the same value, never turns a starter into a measured value)."""
    if key not in STARTERS:
        raise ValueError("{} has no starter value".format(key))
    source = str(source or "").strip()
    if not source:
        raise ValueError("marking {} measured needs its source".format(key))
    ensure_record(station).setdefault("measured", {})[key] = {"source": source, "date": date or today()}


def _looks_like_starter(key: str, station) -> bool:
    """The value in force equals the starter, in whatever form it is written (a scalar or per obstacle, one value or
    one per axis, any source)."""
    want = starter_value(key, station)
    try:
        if key == "link_limits":
            from . import link_limits as _ll
            ll = _ll.limits(station)
            return ll["vj"] is not None and math.isclose(ll["vj"], want["joint_speed_pct"] / 100.0) and \
                ll["travel"] is not None and np.allclose(np.degrees(ll["travel"]), want["max_travel_deg"])
        if key == "body_clearance":
            from . import cell_limits
            table, _ = cell_limits.clearance_settings(getattr(station, "body_clearance", None))
            return any(all(math.isclose(table[(b, o)], mm) for o in ("stock", "table", "pedestal"))
                       for b, mm in want.items() if b in cell_limits.BODY_CLASSES)
        if key == "cable_allowance":
            from . import cell_limits
            if (getattr(station, "cable_allowance", None) or {}).get("starter"):
                return True
            cab = cell_limits.cable_settings(getattr(station, "cable_allowance", None),
                                             has_table=bool(getattr(station, "turntable", None)))
            return any(cab[k]["deg"] is not None and math.isclose(cab[k]["deg"], want["wrist_deg"])
                       for k in ("axis4", "axis6", "axis46_sum"))
        if key == "cone":
            from . import enclosure
            c = ((getattr(station, "tool_direction", None) or {}).get("cone") or {})
            if not isinstance(c, dict) or not c:
                return False
            if c.get("source") == STARTER_SOURCE:
                return True
            ax, _ = enclosure.preset_axis(c)
            half = c.get("half_angle_deg")
            return ax is not None and np.allclose(ax, [0.0, 0.0, -1.0]) and \
                isinstance(half, (int, float)) and not isinstance(half, bool) and \
                math.isclose(float(half), want["half_angle_deg"])
    except (ValueError, TypeError, KeyError):
        return False
    return False


def _is_starter(key: str, station) -> bool:
    """A starter until the user marks the item measured with its source (mark_measured): an accepted starter (any later
    edit included), or a value in force equal to the starter, whatever record says otherwise."""
    if marked_measured(station, key):
        return False
    return _accepted(key, station) or _looks_like_starter(key, station)


def _accepted(key: str, station) -> bool:
    """The user accepted the starter of `key` (accept_starters records it; a cable starter carries its accepted date,
    which cell_limits.cable_settings requires)."""
    if key in ((getattr(station, "cell_setup", None) or {}).get("starters") or {}):
        return True
    if key == "cable_allowance":
        st = (getattr(station, "cable_allowance", None) or {}).get("starter")
        return isinstance(st, dict) and bool(str(st.get("accepted") or "").strip())
    return False


def _unaccepted_starter(key: str, station) -> bool:
    """A starter value in force that nobody accepted (audit 2026-12-06 round 3: starter values typed into a station or
    a cell file machine-posted with no acceptance): it refuses a machine post until accepted or marked measured."""
    return not marked_measured(station, key) and not _accepted(key, station) and _looks_like_starter(key, station)


def _starter_state(it: "Item", key: str, station) -> None:
    """STARTER (accepted, amber, bannered), MISSING (a starter value not accepted: blocks), or READY."""
    if not _is_starter(key, station):
        it.state = READY
    elif _unaccepted_starter(key, station):
        it.state, it.required = MISSING, True
        it.text = ("a starter value not accepted ({}): accept it with the 'Use starter values' button, or mark it measured with "
                   "its source".format(it.text))
    else:
        it.state = STARTER


def _same(a, b) -> bool:
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        return isinstance(a, (int, float)) and not isinstance(a, bool) and math.isclose(float(a), float(b))
    return a == b


def accept_starters(station, keys: Optional[List[str]] = None, date: Optional[str] = None) -> List[str]:
    """Put the starter values on the station for the items that have NO value of the cell (missing, or EXAMPLE): an
    entered or measured value is never replaced. Records the acceptance in Station.cell_setup["starters"]. Returns the
    keys put on."""
    date = date or today()
    items = {i.key: i for i in checklist(station)}
    rec = ensure_record(station)
    done = []
    for key in (keys if keys is not None else list(STARTERS)):
        it = items.get(key)
        if it is None or it.state not in (MISSING, EXAMPLE) and not (key == "cone" and it.state == NOT_USED):
            continue
        v = starter_value(key, station)
        if _unaccepted_starter(key, station):        # the starter is in force already: the acceptance is recorded
            if key == "cable_allowance" and (station.cable_allowance or {}).get("starter") is not None:
                station.cable_allowance = dict(station.cable_allowance,
                                               starter=dict(station.cable_allowance["starter"], accepted=date))
            rec.setdefault("starters", {})[key] = {"accepted": date, "value": copy.deepcopy(v)}
            done.append(key)
            continue
        if key == "link_limits":
            station.link_limits = dict(v, note=STARTER_NOTE.format(date=date))
        elif key == "cable_allowance":
            cab = dict(getattr(station, "cable_allowance", None) or {})
            cab["starter"] = dict(v, accepted=date)
            station.cable_allowance = cab
        elif key == "body_clearance":
            bc = dict(getattr(station, "body_clearance", None) or {})
            for k, mm in v.items():
                if bc.get(k) is None:
                    bc[k] = mm
            station.body_clearance = bc
        elif key == "cone":
            td = dict(getattr(station, "tool_direction", None) or {})
            if td.get("cone") is not None:
                continue
            td["cone"] = v
            station.tool_direction = td
        rec.setdefault("starters", {})[key] = {"accepted": date, "value": copy.deepcopy(v)}
        done.append(key)
    return done


# ------------------------------------------------------------------ the checklist
def _robot_item(station) -> Item:
    from .. import ratecheck
    it = Item("robot", "robot", "Robot model and its data sheet", "data sheet", MISSING, True,
              how="Pick the robot model: its joint speeds and limits fill in from its data file.")
    try:
        # the joint acceleration entered for the cell, when there is one (rc 2026-12-07: a robot whose URDF has no
        # acceleration and that has no EXAMPLE value read as "no data file" even with its acceleration entered; the
        # acceleration is its own item, joint_accel)
        acc = getattr(station, "joint_accel", None)
        lim = ratecheck.robot_limits(station.robot, acceleration=acc) if acc is not None else \
            ratecheck.robot_limits(station.robot)
        it.state = READY
        it.text = "{}: joint speeds {} deg/s".format(station.robot, ", ".join(
            "{:.0f}".format(math.degrees(v)) for v in np.asarray(lim.velocity, float)))
        it.source = "from " + lim.velocity_source
    except (ValueError, OSError, KeyError) as e:
        it.text = "no data file for robot {}: {}".format(station.robot, e)
    return it


def _generation_item(station) -> Item:
    from .. import controller
    it = Item("controller_generation", "robot", "Controller generation", "enter", NOT_USED, True,
              how="Choose the generation shown on the controller (KUKA: KR C2 or KR C4).")
    native = controller.native_dialect(station.robot)
    if not controller.needs_generation(native) or not controller.generations(station.robot, native):
        it.text = "not used by the {} controller".format(native or "robot's")
        return it
    p = controller.of_station(station)
    if controller.generation_missing(p):
        it.state, it.text = MISSING, "not chosen: " + controller.generation_message(p)   # the controller's own words
    else:
        it.state, it.text, it.source = READY, str(p.get("generation")), str(p.get("generation_source") or "")
    return it


def _cable_item(station) -> Item:
    from . import cell_limits
    it = Item("cable_allowance", "cables", "Cable allowance", "starter", MISSING, True,
              how="Jog axis 4 and axis 6 slowly and watch the clamp nearest the spindle; enter the turn where the "
                  "dressing pulls tight and the date. With a turntable, do the same for the table.")
    try:
        cab = cell_limits.cable_settings(getattr(station, "cable_allowance", None),
                                         has_table=bool(getattr(station, "turntable", None)))
    except ValueError as e:
        it.text = "not valid: {}".format(e)
        return it
    why = cell_limits.post_refusal(cab)
    if why:
        it.text = why.split(". Enter")[0].replace("not posted: ", "")
        return it
    it.text = cell_limits.cable_text(cab).replace("cable allowance: ", "")
    _starter_state(it, "cable_allowance", station)
    if it.state == READY and "(example" in it.text.lower():     # a limit dated EXAMPLE (any case; examples, tests)
        it.state = EXAMPLE
    it.source = {STARTER: "starter value", EXAMPLE: "EXAMPLE, not a measurement"}.get(it.state, "entered for the cell")
    return it


def _clearance_item(station) -> Item:
    from . import cell_limits
    it = Item("body_clearance", "clearances", "Body clearances", "starter", MISSING, True,
              how="Enter the least gap each body class keeps from the stone, the table and the pedestal (mm).")
    try:
        table, _ = cell_limits.clearance_settings(getattr(station, "body_clearance", None))
        # the classes not entered as the post gate reads them (program.cell_data_missing: clearance_missing)
        unset = cell_limits.clearance_missing(getattr(station, "body_clearance", None))
    except ValueError as e:
        it.text = "not valid: {}".format(e)
        return it
    bc = getattr(station, "body_clearance", None) or {}
    # the positioner is covered by the gap of every robot-side link ({"positioner": mm}; 0 mm entered is a value)
    # only the all-links gap covers the tool's cutting part and the wire bow (clearance_settings ("*", "positioner");
    # audit 2026-12-06 round 3: class gaps alone left them at 0 mm from the positioner)
    pos_given = isinstance(bc, dict) and bc.get("positioner") is not None
    pos_unset = bool(getattr(station, "positioner", None)) and not pos_given
    if unset or pos_unset:
        it.text = "not set: {}".format(", ".join(unset + (["positioner"] if pos_unset else [])))
        return it
    it.text = cell_limits.clearance_text(table, unset).replace("body clearance: ", "")
    _starter_state(it, "body_clearance", station)
    it.source = "starter value" if it.state == STARTER else "entered for the cell"
    return it


def _axes_item(station) -> Item:
    from . import program
    it = Item("axes", "axes", "External axis roles", "enter", NOT_USED, True,
              how="State the role of each external axis (E1 turntable or positioner tilt, E2 positioner turn or "
                  "extruder); a positioner model states its own.")
    has_ext = bool(getattr(station, "positioner", None)) or bool(getattr(station, "axes", None)) or (
        getattr(station, "turntable", None) is not None and
        program.table_settings(station.turntable)["driven"] == "e1")
    if not has_ext:
        it.text = "no external axis"
        return it
    try:
        roles = program.station_axes(station)
    except (ValueError, KeyError, OSError) as e:
        it.state, it.text = MISSING, "not valid: {}".format(e)
        return it
    if not roles:
        it.state, it.text = MISSING, "no role declared for the external axes"
        return it
    it.state, it.text = READY, ", ".join("{} {}".format(k.upper(), v) for k, v in sorted(roles.items()))
    it.source = "positioner model" if getattr(station, "positioner", None) else "entered for the cell"
    return it


def _e1_item(station) -> Item:
    """The turntable's E1 travel, speed and step (program.table_e1_missing, the gate's cell_data_missing)."""
    from . import program
    it = Item("e1_data", "axes", "Turntable E1 travel, speed and step", "enter", NOT_USED, True,
              how="Enter the table's E1 travel (low, high), speed and largest step per ruling from its data sheet or "
                  "the controller's machine data.")
    tt = getattr(station, "turntable", None)
    if tt is None or program.check_table(station)[0] != "e1":       # the mode the gate checks (table_e1_missing)
        it.text = "no turntable driven as E1"
        return it
    miss = program.table_e1_missing(station)
    if miss:
        it.state, it.text = MISSING, "not entered: " + ", ".join(miss)
        return it
    ts = program.table_settings(tt)
    it.state, it.source = READY, "entered for the cell"
    it.text = "travel {} deg, speed {:g} deg/s, step {:g} deg".format(ts["e1_limits_deg"], ts["e1_speed_deg_s"],
                                                                      ts["e1_max_step_deg"])
    return it


def _example_word(v) -> bool:
    """A note, date or source that says EXAMPLE, in any case and spacing (audit 2026-12-06 round 3: " EXAMPLE" and
    "example: ..." passed as the cell's).""" 
    return str(v or "").strip().lower().startswith("example")


def _example(d) -> bool:
    return isinstance(d, dict) and (_example_word(d.get("note")) or _example_word(d.get("source")))


def _positioner_pose_item(station) -> Item:
    """Where the positioner stands (Station.positioner["pose"]): None or {} is the positioner model's EXAMPLE pose
    (positioner.EXAMPLE_POSE, not measured), which never satisfies a machine post."""
    it = Item("positioner_pose", "axes", "Positioner pose in the cell", "enter", NOT_USED, True,
              how="Measure where the positioner stands: its base origin (floor under the turn axis) x, y in mm and its "
                  "yaw in deg in the robot base frame; enter them as the station's positioner pose.")
    pos = getattr(station, "positioner", None)
    if not pos:
        it.text = "no positioner"
        return it
    from .. import positioner as pz
    pose = pos.get("pose") if isinstance(pos, dict) else None
    try:
        pz.pose_matrix(pose)
    except pz.PositionerRangeError as e:
        it.state, it.text = MISSING, "not valid: {}".format(e)
        return it
    if pose is None or (isinstance(pose, dict) and not pose) or (isinstance(pose, dict) and (
            pose.get("example") or _example(pose))):
        p = pose if isinstance(pose, dict) and pose else pz.EXAMPLE_POSE
        it.state, it.source = EXAMPLE, "EXAMPLE, not measured"
        it.text = "EXAMPLE pose, not measured on this cell: x, y {} mm, yaw {:g} deg".format(
            ", ".join("{:g}".format(float(v)) for v in p["xyz_mm"][:2]), float(p.get("yaw_deg", 0.0)))
        return it
    it.state, it.source = READY, "entered for the cell"
    it.text = "x, y {} mm, yaw {:g} deg".format(", ".join("{:g}".format(float(v)) for v in pose["xyz_mm"][:2]),
                                               float(pose.get("yaw_deg", 0.0)))
    return it


def _link_item(station) -> Item:
    from . import link_limits as _ll
    it = Item("link_limits", "links", "Link-move limits", "starter", MISSING, True,
              how="Enter the joint speed of link moves (% of the axis top speed) and the largest turn per axis.")
    ll = _ll.limits(station)
    if ll["missing"]:
        it.text = "not entered: " + ", ".join(ll["missing"])
        return it
    it.text = "{}; at most {} deg per axis".format(ll["speed_how"], ", ".join(
        "{:g}".format(round(math.degrees(v), 3)) for v in sorted(set(np.asarray(ll["travel"]).tolist()))))
    _starter_state(it, "link_limits", station)
    if _example(getattr(station, "link_limits", None)):
        it.state, it.text = EXAMPLE, "EXAMPLE values, not set for this cell: " + it.text
    it.source = {STARTER: "starter value", EXAMPLE: "EXAMPLE"}.get(it.state, "entered for the cell")
    return it


def _unwind_items(station) -> List[Item]:
    from . import link_limits as _ll
    uw = _ll.unwind_settings(station)
    ex = _example(getattr(station, "unwind", None))
    pose = Item("unwind_pose", "links", "Unwind pose", "enter", MISSING, True,
                how="Jog the robot to a compact pose, tool straight down, clear of the cell; press Set from current "
                    "pose (or record it on the pendant and enter the joints).")
    why = _unwind_pose_problem(station, uw["pose"]) if uw["pose"] is not None else ""
    if why:
        pose.text = "not valid: " + why
    elif uw["pose"] is not None:
        pose.state, pose.source = (EXAMPLE, "EXAMPLE") if ex else (READY, "taught or entered")
        pose.text = ("EXAMPLE pose, not taught on this cell: " if ex else "") + \
            ", ".join("{:.1f}".format(math.degrees(v)) for v in uw["pose"]) + " deg"
    else:
        pose.text = "not taught"
    run = Item("spindle_rundown", "links", "Spindle run-down time", "enter", MISSING, True,
               how="Stop the spindle at full speed and time it to standstill; enter the seconds (the spindle's data "
                   "sheet states it too).")
    if uw["rundown_s"] is not None and not uw["rundown_s"] > 0.0:
        run.text = "not valid: {:g} s; the spindle takes time to stop: over 0 s".format(uw["rundown_s"])
    elif uw["rundown_s"] is not None:
        run.state, run.source = (EXAMPLE, "EXAMPLE") if ex else (READY, "entered")
        run.text = ("EXAMPLE value, not set for this cell: " if ex else "") + "{:g} s".format(uw["rundown_s"])
    else:
        run.text = "not entered"
    return [pose, run]


def _unwind_pose_problem(station, q) -> str:
    """Why the unwind pose cannot be the cell's, or "": inside the robot's joint limits, and the tool pointing down
    within the tool-upright rule (the controlled unwind turns the wrist there)."""
    from . import program, upright
    try:
        robot = program.load_robot(station.robot)
    except Exception as e:       # noqa: BLE001 - a robot without its model: said, never passed
        return "the robot model {} cannot be loaded ({})".format(station.robot, e)
    q = np.asarray(q, float)
    lo, hi = np.asarray(robot.lower, float), np.asarray(robot.upper, float)
    if len(q) != len(lo):
        return "{} joints for a {}-axis robot".format(len(q), len(lo))
    out = [k + 1 for k in range(len(q)) if not lo[k] - 1e-9 <= q[k] <= hi[k] + 1e-9]
    if out:
        return "axis {} outside the robot's joint limits".format(", ".join(str(k) for k in out))
    keep = np.asarray(robot.tcp_offset, float).copy()
    try:
        robot.tcp_offset = np.asarray(station.spindle_model().tcp(0.0), float)
        z = np.asarray(robot.tcp(q), float)[:3, 2]
    except Exception as e:       # noqa: BLE001
        return "the tool direction at the pose cannot be found ({})".format(e)
    finally:
        robot.tcp_offset = keep
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(-z[2] / max(np.linalg.norm(z), 1e-12))))))
    if ang > upright.RULE.limit_deg + 1e-6:
        return "the tool points {:.0f} deg from straight down (the tool-upright rule allows {:g})".format(
            ang, upright.RULE.limit_deg)
    return ""


def _home_item(station) -> Item:
    it = Item("home", "homes", "Home per arm configuration", "enter", MISSING, False,
              how="Jog to the home of the configuration the program cuts in; press Set from current pose. A split "
                  "job needs one per configuration.")
    homes = getattr(station, "homes", None) or {}
    h = getattr(station, "home", None)
    if homes or (isinstance(h, dict) and h.get("joints_deg") is not None):
        names = (["home"] if h else []) + ["configuration {}".format(k) for k in sorted(homes)]
        ex = _example(h) or any(_example(v) for v in homes.values())
        it.state = EXAMPLE if ex else READY
        it.text = ("EXAMPLE home, not taught on this cell: " if ex else "") + ", ".join(names)
        it.source = "" if ex else "taught or entered"
    else:
        it.text = "not entered: a program starts where its steps say; a tool change to home is refused"
    return it


def _enclosure_item(station) -> Item:
    from . import enclosure
    it = Item("enclosure", "enclosure", "Enclosure bodies and zones", "enter", MISSING, True,
              how="Add the fence, walls and roof from a template (fence box, roof plane) and size them (enter, or "
                  "drag the tool tip in 3D and set a corner from it); or state that the cell has no enclosure body.")
    st = enclosure.settings(station)
    if st["errors"]:
        it.text = "not complete: " + "; ".join(t for _, t in st["errors"][:2])
        return it
    if st["example"]:           # EXAMPLE (red, blocks; bannered on a SIMULATION ONLY post), never MISSING
        it.state, it.text = EXAMPLE, "EXAMPLE values: " + ", ".join(st["example"])
        return it
    if st["obstacles"] or st["zones"]:
        it.state = READY
        it.text = "{} bodies, {} zones".format(len(st["obstacles"]), len(st["zones"]))
        it.source = ", ".join(sorted({str(o["source"]) for o in st["obstacles"]} |
                                     {str(z["source"]) for z in st["zones"]}))
        return it
    # the statement that the cell has no enclosure body (the cell setup record; EXAMPLE_NO_ENCLOSURE in examples)
    note = str((getattr(station, "cell_setup", None) or {}).get("no_enclosure") or "").strip()
    if note:
        ex = _example_word(note)
        it.state = EXAMPLE if ex else READY
        it.text = "no enclosure body (stated: {})".format(note)
        it.source = "EXAMPLE" if ex else "stated by the user"
    else:
        it.text = "not entered"
    return it


def _cone_item(station) -> Item:
    from . import enclosure
    it = Item("cone", "enclosure", "Tool-direction cone", "starter", NOT_USED, False,
              how="Optional: a narrower cone for this cell, or the controller's cone typed in from the controller "
                  "screen ('copied from the controller; the controller enforces').")
    ol = enclosure.orientation_limits(station)
    if ol["errors"]:
        it.state, it.required = MISSING, True
        it.text = "not complete: " + "; ".join(t for _, t in ol["errors"][:2])
        return it
    if ol["cone_required"]:
        it.state, it.required, it.text = MISSING, True, "the tool-upright rule is off and no cone is entered"
        return it
    if ol["example"]:            # EXAMPLE (red, blocks; bannered on a SIMULATION ONLY post), never MISSING
        it.state, it.required, it.text = EXAMPLE, True, "EXAMPLE values: " + ", ".join(ol["example"])
        return it
    cones = [c for c in ol["cones"] if c != enclosure._up.RULE]
    if not cones:
        it.text = "the tool-upright rule alone (90 deg about down)"
        return it
    it.text = "; ".join(ol["lines"]) or ", ".join(c.name for c in cones)
    _starter_state(it, "cone", station)
    it.source = "starter value" if it.state == STARTER else "entered or copied from the controller"
    return it


def _spindle_item(station) -> Item:
    it = Item("spindle", "spindle", "Spindle and end effector", "data sheet", MISSING, False,
              how="Choose your spindle, or enter its sizes from its data sheet; add the end-effector file.")
    try:
        sp = station.spindle_model()
    except (KeyError, ValueError, TypeError) as e:
        it.required, it.hard, it.text = True, True, "not valid: {}".format(e)
        return it
    src = str(getattr(sp, "source", "") or "")
    it.text = "{}{}".format(getattr(sp, "name", sp), " (the robot's default preset, not chosen)" if station.spindle is None
                            else "")
    it.text += "; end effector " + (str(station.end_effector) if station.end_effector else "none (the spindle alone)")
    # a preset whose body sizes are estimated (cm_pds, hx3c: the sources give no dimensions) counts as example sizes until
    # the user enters or confirms the sizes with a source (owner rule: spindle example sizes block machine posts)
    if "example" in src.lower() or "estimated" in src.lower() or not src.strip() or not station.spindle:   # {} too
        # owner decision 2026-12-06 ("block what is safety-relevant"): the spindle's sizes feed the collision checks;
        # example sizes (or a preset not chosen) never satisfy a machine post. SIMULATION ONLY posts carry EXAMPLE VALUES
        it.state, it.required = EXAMPLE, True
        it.text += ": EXAMPLE sizes; pick a spindle with a data sheet or enter your spindle's sizes"
        it.source = src or "no source stated"
    else:
        it.state, it.source = READY, src
    return it


def _joint_accel_item(station) -> Item:
    """The joint accelerations the rate check holds every linear run to (program._rate_check): it lowers the posted
    feed "v" where an acceleration limit binds, so its value is written into the posted program. Not entered, the
    check uses ratecheck.EXAMPLE_JOINT_ACCEL (an EXAMPLE, not a manufacturer value): it never satisfies a machine post
    (owner decision 2026-12-06)."""
    from .. import ratecheck
    it = Item("joint_accel", "robot", "Joint acceleration limits", "data sheet", MISSING, True,
              how="Enter the axis accelerations (rad/s2, one value or one per axis) from the robot's data sheet or the "
                  "controller's machine data; the rate check slows a linear run where one binds.")
    v = getattr(station, "joint_accel", None)
    try:
        lim = ratecheck.robot_limits(station.robot, acceleration=v)
    except (ValueError, OSError, KeyError, TypeError) as e:
        it.text = "not valid: {}".format(e)
        return it
    a = np.asarray(lim.acceleration, float)
    if v is not None and (isinstance(v, bool) or any(isinstance(x, bool) for x in np.atleast_1d(v).tolist())
                          or not np.all(np.isfinite(a)) or np.any(a <= 0)):
        it.text = "not valid: {!r} (finite accelerations over 0 rad/s2)".format(v)
        return it
    it.text = "{} rad/s2".format(", ".join("{:g}".format(x) for x in a))
    if lim.example:
        it.state, it.source = EXAMPLE, lim.acceleration_source
        it.text = "EXAMPLE value, not entered for this robot: " + it.text
    else:
        it.state = READY
        it.source = "entered" if lim.acceleration_source == "given" else "data sheet ({})".format(lim.velocity_source)
    return it


def checklist(station) -> List[Item]:
    """Every item a cell needs, in page order. The one list the page, the Problems panel and the post gate read."""
    items: List[Item] = []
    for fn, keys in ((_robot_item, ("robot",)), (_joint_accel_item, ("joint_accel",)),
                     (_generation_item, ("controller_generation",)),
                     (_cable_item, ("cable_allowance",)), (_clearance_item, ("body_clearance",)), (_axes_item, ("axes",)),
                     (_e1_item, ("e1_data",)), (_positioner_pose_item, ("positioner_pose",)),
                     (_link_item, ("link_limits",)),
                     (_unwind_items, ("unwind_pose", "spindle_rundown")), (_home_item, ("home",)),
                     (_enclosure_item, ("enclosure",)), (_cone_item, ("cone",)), (_spindle_item, ("spindle",))):
        try:
            got = fn(station)
            items += got if isinstance(got, list) else [got]
        except Exception as e:   # noqa: BLE001 - a malformed entry (a cell file, a station file): the item blocks
            for k in keys:
                items.append(Item(k, _SECTION_OF[k], k.replace("_", " ").capitalize(), "enter", MISSING, True,
                                  text="not valid: {}: {}".format(type(e).__name__, e),
                                  how="Enter the value again on the Cell setup page."))
    g = gating(station)
    for i in items:
        i.gating = g
    return items


_SECTION_OF = {"robot": "robot", "joint_accel": "robot", "controller_generation": "robot", "cable_allowance": "cables",
               "body_clearance": "clearances", "axes": "axes", "e1_data": "axes", "positioner_pose": "axes",
               "link_limits": "links",
               "unwind_pose": "links", "spindle_rundown": "links", "home": "homes", "enclosure": "enclosure",
               "cone": "enclosure", "spindle": "spindle"}


def counted(items: List[Item]) -> List[Item]:
    return [i for i in items if i.state != NOT_USED]


def summary(items: List[Item]) -> str:
    """'7 of 10 ready for machine posts; missing: unwind pose, link travel, enclosure'."""
    c = counted(items)
    ready = [i for i in c if i.state in (READY, STARTER)]          # an EXAMPLE value is not entered for the machine
    miss = [i.label for i in c if i.state == MISSING and i.required]
    opt = [i.label for i in c if i.state == MISSING and not i.required]
    s = "{} of {} ready for machine posts".format(len(ready), len(c))
    if miss:
        s += "; missing: " + ", ".join(m[:1].lower() + m[1:] for m in miss)
    if opt:
        s += "; not entered (optional): " + ", ".join(m[:1].lower() + m[1:] for m in opt)
    st = [i.label for i in c if i.state == STARTER]
    if st:
        s += "; " + STARTER_BANNER + ": " + ", ".join(m[:1].lower() + m[1:] for m in st)
    ex = [i.label for i in c if i.state == EXAMPLE]
    if ex:
        s += "; " + EXAMPLE_BANNER + ", not entered for machine posts (SIMULATION ONLY): " + \
            ", ".join(m[:1].lower() + m[1:] for m in ex)
    return s


def example_refusal(i: Item) -> str:
    """How the machine gate names an EXAMPLE item."""
    return "{}: EXAMPLE value, counts as not entered for a machine post ({})".format(i.label, i.text)


def starters_in_use(station) -> List[Item]:
    return [i for i in checklist(station) if i.state == STARTER]


def banner_lines(station) -> List[str]:
    """The header lines of a post: the starter banner with each starter in use (none without one)."""
    items = checklist(station)
    st = [i for i in items if i.state == STARTER]
    ex = [i for i in items if i.state == EXAMPLE]
    out = []
    if st:            # the values in force (audit 2026-12-06 round 2: never the starter rule's words)
        out.append(STARTER_BANNER + ": " + "; ".join("{}: {}".format(i.label.lower(), i.text) for i in st) +
                   ". The studio keeps them amber until they are marked measured.")
    if ex:
        out.append(EXAMPLE_BANNER + ": " + "; ".join("{}: {}".format(i.label.lower(), i.text) for i in ex))
    return out


SIM_FILE_BANNER = "SIMULATION ONLY - NOT FOR MACHINING (see the program header)"


def simulation_only(records) -> bool:
    """The gate's header of `records` says SIMULATION ONLY (program.gate_records on a simulation-only post)."""
    return any(r.kind == "comment" and str(r.data.get("text", "")).startswith("SIMULATION ONLY")
               for r in (records or []))


def file_banners(station, records=None) -> List[str]:
    """A short banner line for EVERY file of a paged program (the wrapper the operator starts and each page): the
    header of the first page holds the full lines (banner_lines). With the posted `records`: SIMULATION ONLY first
    when their header says so (audit 2026-12-06 round 3: a paged sim_only post had it on page 1 alone). An EXAMPLE
    safe height or approach of the station counts as EXAMPLE (upright.fields_example_of; the program header names the
    ones the program used)."""
    from . import upright
    items = checklist(station)
    out = [SIM_FILE_BANNER] if simulation_only(records) else []
    if any(i.state == STARTER for i in items):
        out.append(STARTER_BANNER + " (starter values in force: see the program header)")
    if any(i.state == EXAMPLE for i in items) or upright.fields_example_of(station):
        out.append(EXAMPLE_BANNER + " (see the program header)")
    return out


def gate(station, sim_ok: bool) -> Tuple[Optional[str], Optional[tuple], List[str], List[str]]:
    """The post gate's readiness check (program.gate_records): (refusal or None, the place of the first item, header
    lines, what makes a simulation post SIMULATION ONLY). A machine post is refused on every item the checklist
    marks as blocking; a simulation post lists them in its SIMULATION ONLY line."""
    items = checklist(station)
    block = [i for i in items if i.blocks]
    head = banner_lines(station)
    hard = [i for i in block if i.hard]
    if hard:              # nothing can be planned or posted on it, not even SIMULATION ONLY
        return ("not posted: {} is not valid ({}). Correct it on the Cell setup page".format(
            hard[0].label.lower(), hard[0].text), ("cell", {"item": hard[0].key, "hard": True}), [], [])
    if block and not sim_ok:
        # every EXAMPLE item named as such (owner decision 2026-12-06: EXAMPLE values never satisfy a machine post)
        return ("not posted: the cell is not ready for machine posts ({}). {}. Enter them on the Cell setup page, or "
                "post SIMULATION ONLY".format(summary(items), "; ".join(
                    example_refusal(i) if i.state == EXAMPLE else "{}: {}".format(i.label, i.text) for i in block)),
                ("cell", {"item": block[0].key}), [], [])
    return None, None, head, [i.label.lower() + (" other than EXAMPLE" if i.state == EXAMPLE else "") for i in block]


def first_run_lines(station) -> List[str]:
    """The first-run checklist of the setup sheet: each starter to verify on the cell, with how."""
    st = starters_in_use(station)
    if not st:
        return []
    out = ["", "## First-run checklist: " + STARTER_BANNER, ""]
    for i in st:
        out.append("- [ ] {}: {} (starter value: {}). {} Then mark it measured on the Cell setup page.".format(
            i.label, i.text, STARTERS[i.key]["reason"], i.how))
    return out


# ------------------------------------------------------------------ the cell file
class CellFileError(ValueError):
    pass


def cell_dict(station, name: str = "") -> dict:
    rec = getattr(station, "cell_setup", None) or {}
    return {"schema": SCHEMA, "name": name or str(rec.get("name") or station.robot), "saved": today(),
            "fields": {f: copy.deepcopy(getattr(station, f, None)) for f in CELL_FIELDS},
            "starters": copy.deepcopy(rec.get("starters") or {}), "no_enclosure": rec.get("no_enclosure"),
            "measured": copy.deepcopy(rec.get("measured") or {})}


def state_no_enclosure(station, why: str) -> None:
    """The cell has no enclosure body, with the reason (the cell setup record; never Station.enclosure)."""
    why = str(why or "").strip()
    if not why:
        raise ValueError("the statement that the cell has no enclosure body needs its reason")
    ensure_record(station)["no_enclosure"] = why


def clear_no_enclosure(station) -> None:
    """Withdraw the statement that the cell has no enclosure body (the Cell setup page's open-cell switch turned off)."""
    rec = getattr(station, "cell_setup", None)
    if isinstance(rec, dict):
        rec.pop("no_enclosure", None)


def save_cell(station, path, name: str = "") -> Path:
    """Write the station's cell as a .lcc.json file; the station's record names the file."""
    path = Path(path)
    if not path.name.endswith(SUFFIX):
        path = path.with_name(path.name + SUFFIX)
    d = cell_dict(station, name)
    path.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
    rec = ensure_record(station)
    rec.update(name=d["name"], file=str(path))
    return path


TOP_KEYS = ("schema", "name", "saved", "fields", "starters", "no_enclosure", "measured")
DICT_FIELDS = ("controller", "cable_allowance", "body_clearance", "turntable", "positioner", "axes", "link_limits",
               "unwind", "home", "homes", "enclosure", "tool_direction", "cell_post")


def _no_constant(name):
    raise ValueError("{} is not a number a cell file may hold".format(name))


def _number(v, what: str, list_ok: bool = False) -> None:
    """A finite int or float (never a bool or a text); with list_ok also a list of them. Else CellFileError."""
    vals = v if (list_ok and isinstance(v, list)) else [v]
    for x in vals:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
            raise CellFileError("{}: {!r} is not a finite number".format(what, x))


def _check_numbers(d, what: str, keys, list_ok: bool = False) -> None:
    for k in keys:
        if isinstance(d, dict) and d.get(k) is not None:
            _number(d[k], "{}.{}".format(what, k), list_ok)


def check_cell(d: dict, where: str = "cell file") -> None:
    """Every entry of a cell dict has its type (audit 2026-12-06 round 2): known top-level keys, a known robot, dict
    fields that are dicts, the numbers numbers (never a bool, a text, NaN or infinity), the record parts dicts; the
    parsers of the gate then read each one (cable, clearances, enclosure, cone) and their refusals are said here."""
    if not isinstance(d, dict) or d.get("schema") != SCHEMA:
        raise CellFileError("{}: schema is not {}".format(where, SCHEMA))
    extra = [k for k in d if k not in TOP_KEYS]
    if extra:
        raise CellFileError("{}: unknown key(s) {}".format(where, ", ".join(sorted(map(str, extra)))))
    f = d.get("fields")
    if not isinstance(f, dict):
        raise CellFileError("{}: no fields".format(where))
    bad = [k for k in f if k not in CELL_FIELDS]
    if bad:
        raise CellFileError("{}: unknown field(s) {}".format(where, ", ".join(sorted(map(str, bad)))))
    from . import program
    robot = f.get("robot")
    if not isinstance(robot, str) or robot not in program.ROBOTS:
        raise CellFileError("{}: robot {!r} is not a robot lithocam knows ({})".format(
            where, robot, ", ".join(program.ROBOTS)))
    for k in DICT_FIELDS:
        if f.get(k) is not None and not isinstance(f[k], dict):
            raise CellFileError("{}: {} is a {}, not a dict".format(where, k, type(f[k]).__name__))
    for k in ("cell_io", "end_effector"):
        if f.get(k) is not None and not isinstance(f[k], str):
            raise CellFileError("{}: {} is not a file name".format(where, k))
    if f.get("spindle") is not None and (not isinstance(f["spindle"], (str, dict)) or not f["spindle"]):
        raise CellFileError("{}: spindle is a preset name or a spindle entry".format(where))
    if f.get("floor_z_mm") is not None:
        _number(f["floor_z_mm"], "floor_z_mm")
    if f.get("joint_accel") is not None:
        if isinstance(f["joint_accel"], list) and not f["joint_accel"]:
            raise CellFileError("{}: joint_accel is an empty list".format(where))
        _number(f["joint_accel"], "joint_accel", list_ok=True)
    _check_numbers(f.get("link_limits"), "link_limits", ("joint_speed_pct", "joint_speed_deg_s", "max_travel_deg"),
                   list_ok=True)
    _check_numbers(f.get("unwind"), "unwind", ("pose_deg", "spindle_rundown_s"), list_ok=True)
    _check_numbers(f.get("home"), "home", ("joints_deg",), list_ok=True)
    for c, h in (f.get("homes") or {}).items():
        if not isinstance(h, dict):
            raise CellFileError("{}: homes.{} is not a dict".format(where, c))
        _check_numbers(h, "homes." + str(c), ("joints_deg",), list_ok=True)
    _check_numbers(f.get("turntable"), "turntable", ("diameter", "height", "e1_speed_deg_s", "e1_max_step_deg",
                                                      "e1_limits_deg"), list_ok=True)
    bc = f.get("body_clearance") or {}
    for b, v in bc.items():
        if isinstance(v, dict):
            _check_numbers(v, "body_clearance." + str(b), list(v))
        elif v is not None:
            _number(v, "body_clearance." + str(b))
    bad_cp = program.cell_post_problems(f.get("cell_post"), robot)   # routines, FANUC frames (Station.cell_post)
    if bad_cp:
        raise CellFileError("{}: {}".format(where, "; ".join(bad_cp)))
    from . import cell_limits, enclosure
    try:
        cell_limits.clearance_settings(f.get("body_clearance"))
        cell_limits.cable_settings(f.get("cable_allowance"), has_table=bool(f.get("turntable")))
    except (TypeError, ValueError) as e:
        raise CellFileError("{}: {}".format(where, e)) from None
    for k in ("starters", "measured"):
        v = d.get(k)
        if v is not None and (not isinstance(v, dict) or not all(isinstance(x, dict) for x in v.values())):
            raise CellFileError("{}: {} is not a dict of entries".format(where, k))
        if isinstance(v, dict) and [x for x in v if x not in STARTERS]:
            raise CellFileError("{}: {} names an item without a starter value".format(where, k))
    if d.get("no_enclosure") is not None and not str(d["no_enclosure"]).strip():
        raise CellFileError("{}: the no-enclosure statement has no reason".format(where))
    probe = program.Station(robot=robot)
    for k in DICT_FIELDS:
        if f.get(k) is not None:
            setattr(probe, k, copy.deepcopy(f[k]))
    errs = enclosure.settings(probe)["errors"] + enclosure.orientation_limits(probe)["errors"]
    if errs:
        raise CellFileError("{}: {}".format(where, "; ".join(t for _, t in errs[:3])))


def load_cell(path) -> dict:
    """Read and check a cell file (check_cell): NaN and Infinity are refused at parse, an unknown key or field and a
    value of the wrong type are refused, never dropped or cast."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_no_constant)
    except (OSError, ValueError) as e:
        raise CellFileError("cell file {}: {}".format(path, e)) from None
    check_cell(d, "cell file {}".format(path))
    return d


def parse_routines(text: str) -> Dict[str, List[str]]:
    """The Cell routines field as typed: "NAME(num, bool); OTHER()" -> {"NAME": ["num", "bool"], "OTHER": []}. Empty
    text -> {} (no routine declared). A part that is not NAME(types) raises ValueError naming it; the names and types
    are checked by post.declared_routines when the cell is set (cell_post_problems)."""
    import re
    out: Dict[str, List[str]] = {}
    for part in [p.strip() for p in str(text or "").split(";") if p.strip()]:
        m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*([^()]*)\)", part)
        if m is None:
            raise ValueError("cell routines: {!r} is not NAME(argument types), e.g. GRIP(num, bool)".format(part))
        args = [a.strip() for a in m.group(2).split(",") if a.strip()]
        if m.group(1) in out:
            raise ValueError("cell routines: {} is declared twice".format(m.group(1)))
        out[m.group(1)] = args
    return out


def routines_text(routines) -> str:
    """The Cell routines field text of a routine list (parse_routines inverted)."""
    return "; ".join("{}({})".format(n, ", ".join(a)) for n, a in (routines or {}).items())


def set_cell_routines(station, text: str) -> None:
    """Station.cell_post["routines"] from the field text; refused (ValueError, nothing stored) when the list is not
    one the robot's native dialect accepts."""
    from . import program
    r = parse_routines(text)
    cp = dict(getattr(station, "cell_post", None) or {})
    if r:
        cp["routines"] = r
    else:
        cp.pop("routines", None)
    bad = program.cell_post_problems(cp, station.robot)
    if bad:
        raise ValueError("; ".join(bad))
    station.cell_post = cp or None


def set_ur_linear_accel(station, m_s2, source: str) -> None:
    """Station.cell_post ur_linear_accel {"m_s2", "source"} (None removes it); refused (ValueError, nothing stored)
    without a finite value over 0 or without its source (data sheet, or how it was measured)."""
    from . import program
    cp = dict(getattr(station, "cell_post", None) or {})
    if m_s2 is None:
        cp.pop("ur_linear_accel", None)
    else:
        cp["ur_linear_accel"] = {"m_s2": m_s2, "source": str(source or "").strip()}
    bad = program.cell_post_problems(cp, station.robot)
    if bad:
        raise ValueError("; ".join(bad))
    station.cell_post = cp or None


def set_fanuc_frame(station, key: str, value) -> None:
    """Station.cell_post fanuc_uframe / fanuc_utool (None removes it); refused (ValueError, nothing stored) outside the
    FANUC writer's ranges."""
    from . import program
    if key not in ("fanuc_uframe", "fanuc_utool"):
        raise ValueError("not a FANUC frame field: {}".format(key))
    cp = dict(getattr(station, "cell_post", None) or {})
    if value is None:
        cp.pop(key, None)
    else:
        cp[key] = value
    bad = program.cell_post_problems(cp, station.robot)
    if bad:
        raise ValueError("; ".join(bad))
    station.cell_post = cp or None


def cell_starters(cell: dict) -> List[str]:
    """The starter items a cell file carries (its record, or values equal to the starters): the page asks the user to
    accept them before the cell is put on a station (never applied silently)."""
    from . import program
    probe = program.Station(robot=cell["fields"].get("robot") or "ur10e")
    for k in CELL_FIELDS:
        if k in cell["fields"] and k != "robot":
            setattr(probe, k, copy.deepcopy(cell["fields"][k]))
    probe.cell_setup = {"starters": copy.deepcopy(cell.get("starters") or {}),
                        "measured": copy.deepcopy(cell.get("measured") or {})}
    return [k for k in STARTERS if _is_starter(k, probe) and _present(k, probe)]


def _present(key: str, station) -> bool:
    if key == "cone":
        return bool(((getattr(station, "tool_direction", None) or {}).get("cone")))
    return getattr(station, key, None) not in (None, {})


def apply_cell(station, cell: dict, path: str = "") -> None:
    """Put a cell (load_cell) on a station: every cell field, and the record (name, file, accepted starters, measured
    marks, the no-enclosure statement). The cell's robot must be the station's (refused otherwise: choose the robot
    first); a cell without a robot keeps the station's."""
    robot = cell["fields"].get("robot")
    if robot and robot != station.robot:
        raise CellFileError("the cell is for the {} and the station's robot is the {}: choose that robot first, then "
                            "open the cell".format(robot, station.robot))
    for k in CELL_FIELDS:
        if k in cell["fields"]:
            v = copy.deepcopy(cell["fields"][k])
            if k == "robot" and not v:
                continue
            setattr(station, k, v)
    station.cell_setup = {"name": cell.get("name", ""), "file": str(path),
                          "starters": copy.deepcopy(cell.get("starters") or {}),
                          "measured": copy.deepcopy(cell.get("measured") or {})}
    if cell.get("no_enclosure"):
        station.cell_setup["no_enclosure"] = str(cell["no_enclosure"])


# ------------------------------------------------------------------ the 3D display (no Qt): bodies, zones, cone
def display(station) -> dict:
    """What the 3D view draws for the cell (metres, robot base frame): {"bodies": [(label, kind, size or None, T,
    capsule or None)], "zones": [(name, kind, 12 edge segments)], "cones": [(axis, half_deg, name)]}."""
    from . import enclosure
    st = enclosure.settings(station)
    out = {"bodies": [], "zones": [], "cones": []}
    for o in st["obstacles"]:
        out["bodies"].append((o.get("label", o["name"]), o.get("type", ""), o.get("box"),
                              np.asarray(o["T"], float), o.get("capsule")))
    for z in st["zones"]:
        if z.get("half") is not None:
            out["zones"].append((z["name"], z["kind"], box_edges(np.asarray(z["half"]) * 2.0, z["T"])))
        elif z.get("p") is not None:
            out["zones"].append((z["name"], z["kind"], plane_square(z["p"], z["n"], 0.5)))
    ol = enclosure.orientation_limits(station)
    for c in ol["cones"]:
        out["cones"].append((np.asarray(c.axis, float), float(c.limit_deg), c.name))
    return out


def box_edges(size, T) -> np.ndarray:
    h = np.asarray(size, float) / 2.0
    c = np.array([[x, y, z] for x in (-h[0], h[0]) for y in (-h[1], h[1]) for z in (-h[2], h[2])])
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    T = np.asarray(T, float)
    w = c @ T[:3, :3].T + T[:3, 3]
    return np.array([[w[a], w[b]] for a, b in edges])


def plane_square(p, n, half: float) -> np.ndarray:
    from .enclosure import _basis_z
    R = _basis_z(n)
    c = [np.asarray(p, float) + R @ np.array([sx * half, sy * half, 0.0]) for sx, sy in
         ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return np.array([[c[i], c[(i + 1) % 4]] for i in range(4)] + [[c[0], c[2]], [c[1], c[3]]])


def cone_segments(axis, half_deg: float, length: float = 0.15, n: int = 16) -> np.ndarray:
    """Line segments of a cone with its apex at the origin (the tool tip), around `axis`."""
    from .enclosure import _basis_z
    R = _basis_z(axis)
    a = math.radians(min(float(half_deg), 89.0))
    ring = [R @ np.array([math.sin(a) * math.cos(t), math.sin(a) * math.sin(t), math.cos(a)]) * length
            for t in np.linspace(0.0, 2 * math.pi, n, endpoint=False)]
    segs = [[np.zeros(3), r] for r in ring[::max(1, n // 8)]] + [[ring[i], ring[(i + 1) % n]] for i in range(n)]
    return np.array(segs)


# ------------------------------------------------------------------ templates
def fence_box(name: str, x_mm: Tuple[float, float], y_mm: Tuple[float, float], height_mm: float,
              clearance_mm: float, source: str, base_z_mm: float = 0.0, panel_mm: float = 50.0) -> dict:
    """A closed fence around a rectangle (robot base frame, mm): an enclosure body entry. Every number is the user's."""
    (x0, x1), (y0, y1) = sorted(x_mm), sorted(y_mm)
    return {"name": name, "type": "fence", "shape": "fence", "footprint_mm": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            "closed": True, "height_mm": float(height_mm), "base_z_mm": float(base_z_mm),
            "panel_thickness_mm": float(panel_mm), "clearance_mm": float(clearance_mm), "source": source}


def roof_plane(name: str, height_mm: float, clearance_mm: float, source: str) -> dict:
    """A roof: the plane z = height (robot base frame, mm), the robot works below it."""
    return {"name": name, "type": "roof", "shape": "plane", "point_mm": [0.0, 0.0, float(height_mm)],
            "normal": [0.0, 0.0, -1.0], "clearance_mm": float(clearance_mm), "source": source}
