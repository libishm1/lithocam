# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cell data the user sets for what the planner must keep (2026-11-24): body clearances and cable allowance.

Body clearance (Station.body_clearance). The least gap each rigid body class keeps from each obstacle class, in mm:

  body classes      shank    the cutter shank above the flutes (link cutter_body)
                    holder   the tool's holder and an extension holder (link cutter_holder)
                    spindle  the spindle stack: nose, body, plate (link spindle)
                    arm      the robot's own links
  obstacle classes  stock    the stone: the finished part (link part) and the stone present before the step
                             (studio.stock_guard)
                    table    the turntable top and a fixed work table
                    pedestal every other fixed obstacle: a pedestal, fixtures, the floor

The cutting part (flutes, ball: link cutter_tip) has no class: it is meant to touch the stone. Value: a dict
{class: mm} (the same gap from every obstacle class) or {class: {obstacle: mm}}. There is NO built-in value: a class
with no value keeps 0 mm (contact only, as before 2026-11-24) and every result says so (WARNINGS["no_body_clearance"]).

Cable allowance (Station.cable_allowance; owner's ruling of 2026-11-24). How far the cable and hose dressing lets
the wrist and the turntable turn from neutral, in degrees each way. Posting needs one of:

  (a) a limit the user MEASURED on the cell (jog slowly, watch the clamp nearest the spindle):
        "axis46_sum": {"measured_deg": v, "date": "YYYY-MM-DD"}        (and optionally "axis4", "axis6" alike)
  (b) the four tape measurements of the dressing, through the rule of the cable study (2026-11-24, straight wrist):
        "geometry": {"free_length_m": L, "clamp_distance_m": D, "forearm_radius_m": R, "pack_radius_m": r,
                     "torsion_deg_per_m": rating, "date": "YYYY-MM-DD"}
        A = min(rating x L, (180 / pi) x (L - D) / (R + r)) on |axis 4 + axis 6|
      L the free length between the clamps, D the straight distance between them, R the forearm radius, r the pack
      radius, rating the torsion rating of the cable (deg per m, from its data sheet). Without a rating there is
      no default: the plan uses the geometry term alone, for simulation only, and the Post gate refuses it.
  A measured limit and the rule together: the smaller applies, at every axis 5 bend. A measured axis 4, axis 6 or
  |axis 4 + axis 6| limit is checked at every posted sample as well (CABLE_ALLOWANCE).

The turntable needs its own entry: a measured limit ("table": {"measured_deg": v, "date": ...}) or the statement that
no cable turns with it ("table": {"no_cable": true, "turned_by": "operator" | "continuous axis"}). A station without
a turntable needs none.

With no cable data the program is planned and simulated with SIMULATION_PLACEHOLDER_DEG on axis 4, axis 6 and their
sum, flagged "cable_not_entered" (a red warning everywhere), and the Post gate REFUSES it with the list of what to
enter (post_refusal). The placeholder is for simulation only and never reaches a posted program. A posted sample
beyond the allowance in use is refused, like the wrist turn limit (studio.posture.wrist_settings, which this
allowance feeds). "neutral4_deg", "neutral6_deg" and "table_neutral_deg" (default 0) are the angles where the
dressing hangs without twist.

Axis 5: the cable study found that a bent wrist uses up slack the rule above does not count; the limit on the sum
alone is not enough there. No axis 5 term is invented here: axis5_term is the hook for the fitted term (None until
it exists), and the cable report records axis 5 at every posted sample and the largest |axis 5| while |axis 4 +
axis 6| is over half the allowance.

All texts the interface shows for these settings are in WARNINGS, here and nowhere else.
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..cellscene import OBSTACLE_PREFIXES

BODY_CLASSES = ("shank", "holder", "spindle", "arm")
OBSTACLE_CLASSES = ("stock", "table", "pedestal", "positioner")
CUTTER_HOLDER_LINK = "cutter_holder"
LINK_CLASS = {"cutter_body": "shank", CUTTER_HOLDER_LINK: "holder", "spindle": "spindle"}
NO_CLASS_LINKS = ("cutter_tip",)              # the cutting part: meant to touch the stone

# The placeholder the planner uses on axis 4, axis 6 and |axis 4 + axis 6| when the user entered NO cable data, so a
# program can still be planned and simulated. It is not an allowance: a program planned with it is never posted
# (post_refusal). The cable study of 2026-11-24 found a flat 180 deg too much in 118 of 244 straight-wrist cases.
SIMULATION_PLACEHOLDER_DEG = 180.0
# Input bounds (not properties of any cable): a turn beyond two full turns is no joint range of the arms in the
# catalogue, a length beyond 10 m no dressing of them, an axis 5 bend beyond 180 deg no wrist.
INPUT_MAX_TURN_DEG = 720.0
INPUT_MAX_LENGTH_M = 10.0
INPUT_MAX_TORSION_DEG_PER_M = 3600.0
CABLE_AXES = ("axis4", "axis6", "axis46_sum", "table")
CABLE_KEYS = CABLE_AXES + ("wrist", "geometry", "neutral4_deg", "neutral6_deg", "table_neutral_deg", "starter")
SOURCES = ("measured limit", "derived from geometry", "simulation placeholder", "no cable on the table", "not limited",
           "starter value")
# a safe starter value (studio.cell_setup, owner 2026-12-05): "starter": {"wrist_deg", "table_deg", "accepted": date}.
# It applies only where nothing of the cell is entered (a measured limit or the geometry rule wins), it is posted with
# the cable_starter warning and STARTER VALUES in the header, and its limits are checked at every posted sample like a
# measured one (axis_over_errors)
STARTER_KEYS = ("wrist_deg", "table_deg", "accepted", "note")
# the starter cap (studio.cell_setup's starter rule: the smallest plausible allowance; audit 2026-12-06 round 2): a
# starter above it is not a starter (refused); a larger limit is entered as measured, with its date
STARTER_MAX_DEG = 90.0

WARNINGS = {
    "cable_not_entered": "No cable allowance is entered for this cell: the wrist was planned with a placeholder for "
                         "simulation only. Posting is refused until a measured limit or the four dressing "
                         "measurements (L, D, R, r) are entered.",
    "table_turn_not_checked": "No cable allowance is entered for the turntable: posting is refused until a measured "
                              "limit is entered or the table is stated to carry no cable.",
    "torsion_not_entered": "No torsion rating is entered for the dressing's cable (cable_allowance.geometry."
                           "torsion_deg_per_m): the wrist was planned with the geometry term alone, for simulation "
                           "only. Posting is refused until the rating from the cable's data sheet is entered.",
    "axis5_not_counted": "Axis 5 is not counted in the cable allowance in use (a flat limit): a bent wrist uses "
                         "slack. Check the dressing at the largest axis 5 bend of the program.",
    "no_body_clearance": "No body clearance is set for {classes}: the planner keeps 0 mm from the stone, the table "
                         "and the pedestal for these bodies (contact only). Set the clearance per body class in the "
                         "cell data.",
    "no_positioner_clearance": "No positioner clearance is set (body_clearance.positioner, mm): the planner keeps 0 mm "
                               "between the robot, its tool and the wire bow and the positioner (contact only: a pose "
                               "0.05 mm over the plate counts as clear). Enter the gap to keep.",
    "stock_not_modelled": "The stone present before step {step} is not modelled ({why}): its rigid bodies are checked "
                          "against the finished part only.",
    "arm_not_covered": "Step {step}: the robot's links have no capsule cover here; they are checked against the "
                       "finished part only, not against the stone present.",
    "rough_not_checked": "Step {step}: no record of the roughing as planned is available (plan the roughing program "
                         "in this session or load its result file), so the stone present is not known: the step is "
                         "not posted. The station's rough_unchecked_ok posts it against the roughing as generated.",
    "rough_unchecked_allowed": "Step {step}: posted against the roughing as generated without a record of the roughing "
                               "as planned (the station's rough_unchecked_ok is set).",
    "rough_left_out": "Step {step}: the roughing program {programs} left {samples} samples or moves out (unreachable, "
                      "colliding, dropped, or a step that posts no cut) or had errors: more stone remains than the "
                      "model holds. The step is not posted.",
    "gaps_not_measured": "Body gaps are not measured: {why}.",
    "cable_starter": "STARTER VALUES, verify on the cell: the cable allowance in use is a starter value accepted by "
                     "the user, not measured. Measure the dressing's limit on the cell and enter it.",
    "no_wire_clearance": "No wire clearance is set (body_clearance.wire): the wire and the bow of the wire saw keep "
                         "only a gap above 0 mm from the stock box. Set the wire-and-bow to stock clearance in mm in "
                         "the cell data.",
    "wire_diameter_not_set": "Step {step}: the wire tool {tool} states no diameter: the wire step is refused (no "
                             "default wire size). Enter the wire diameter in mm in the tool library.",
    "wire_guard_off": "The wire-and-bow to stock guard is off: collision checks are off, so the wire and the bow are "
                      "not checked against the stock box on any move.",
}

# The wire saw's own clearance class (task 3b, 2026-12-05): body_clearance {"wire": mm} or {"wire": {"stock": mm}}, the
# least gap the wire (beyond its radius) and every rigid body of a wire_saw end effector keep from the stock box. No
# built-in value: without it the guard refuses only a gap of 0 or less and the result carries "no_wire_clearance".
WIRE_CLASS = "wire"


def is_cell_warning(text: str) -> bool:
    """True when `text` is a WARNINGS text with its fields filled in (the whole text matches one template), so it goes
    to Expansion.cell_warnings and the posted header. A text that only starts alike does not."""
    import re
    if "_RX" not in _CACHE:
        _CACHE["_RX"] = [re.compile(".+?".join(re.escape(x) for x in re.split(r"\{[^}]*\}", t)) + r"\Z", re.S)
                         for t in WARNINGS.values()]
    return any(rx.match(text) for rx in _CACHE["_RX"])


_CACHE: Dict[str, object] = {}


class ClearanceTypeError(TypeError, ValueError):
    """A body clearance value that is not a number of mm (a bool, a string): refused, not converted."""

# what the user enters to be allowed to post (post_refusal)
TO_ENTER = ("a limit measured on the cell (cable_allowance.wrist: measured_deg and date, or by_axis5 rows "
            "[axis 5 deg, limit deg] and date), or",
            "the five dressing measurements (cable_allowance.geometry: free_length_m L, clamp_distance_m D0, "
            "forearm_radius_m R, pack_radius_m r, bend_height_m h, torsion_deg_per_m from the cable's data "
            "sheet; optionally outside_bend_sign), and",
            "for a turntable: a measured limit (cable_allowance.table: measured_deg and date) or "
            "cable_allowance.table.no_cable = true with turned_by (operator or continuous axis)")


def warning_text(flag: str, **kw) -> str:
    """The text of a warning flag (WARNINGS), formatted."""
    return WARNINGS[flag].format(**kw)


# ------------------------------------------------------------------------------------------------ body clearance
def body_class(link: str) -> Optional[str]:
    """Body class of a collision link: shank, holder, spindle, arm (a robot link), or None (the cutting part, the wire
    bow, obstacles: the part, a turntable, the station's table, floor and fixtures, also when an E1 table carries
    them)."""
    link = str(link)
    if link.startswith("positioner"):          # an obstacle (lithocam.positioner links), never a moving body class
        return None
    if link in LINK_CLASS:
        return LINK_CLASS[link]
    if link in NO_CLASS_LINKS or link.startswith("wiresaw"):
        return None
    if link == "part" or link.startswith(("turntable",) + OBSTACLE_PREFIXES):
        return None
    return "arm"


def obstacle_class(link: str) -> str:
    """Obstacle class of a fixed (or table-carried) link: stock (the part), table, pedestal."""
    link = str(link)
    if link.startswith("positioner"):
        return "positioner"
    if link == "part":
        return "stock"
    if link.startswith("turntable") or link == "table":
        return "table"
    return "pedestal"


def clearance_settings(value) -> Tuple[Dict[Tuple[str, str], float], List[str]]:
    """({(body class, obstacle class): mm}, [body classes not fully entered]) from Station.body_clearance. Missing
    pairs are 0. A body class counts as entered only when every obstacle class (stock, table, pedestal) has a value:
    one obstacle given leaves the class unset (audit 2026-12-05). Raises ValueError on an unknown class or a negative
    or non-finite value."""
    out = {(b, o): 0.0 for b in BODY_CLASSES for o in OBSTACLE_CLASSES}
    out[("*", "positioner")] = 0.0     # the gap EVERY robot-side link (arm, tool, wire bow) keeps from the positioner
    unset = list(BODY_CLASSES)
    if value in (None, {}, False):
        return out, unset
    if not isinstance(value, dict):
        raise ValueError("body_clearance is a dict {class: mm} or {class: {obstacle: mm}}")
    for b, v in value.items():
        if b == "positioner":              # {"positioner": mm}: the gap of every robot-side link from every positioner link
            if v is None:
                continue
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise ClearanceTypeError("body_clearance positioner: {!r} is not a number of mm".format(v))
            if not (float(v) >= 0 and math.isfinite(float(v))):
                raise ValueError("body_clearance positioner: {} mm (must be a finite 0 or more)".format(v))
            out[("*", "positioner")] = float(v)
            continue
        if b == WIRE_CLASS:
            continue                                   # the wire saw's own class: wire_clearance_mm
        if b not in BODY_CLASSES:
            raise ValueError("body_clearance: unknown body class '{}' (one of {})".format(b, ", ".join(BODY_CLASSES)))
        if v is None:
            continue
        per = {o: v for o in OBSTACLE_CLASSES} if not isinstance(v, dict) else dict(v)
        given = set()
        for o, mm in per.items():
            if o not in OBSTACLE_CLASSES:
                raise ValueError("body_clearance {}: unknown obstacle class '{}' (one of {})".format(
                    b, o, ", ".join(OBSTACLE_CLASSES)))
            if mm is None:
                continue
            if isinstance(mm, (bool, np.bool_)) or not isinstance(mm, (int, float, np.integer, np.floating)):
                raise ClearanceTypeError("body_clearance {} {}: {!r} is not a number of mm".format(b, o, mm))
            mm = float(mm)
            if not (mm >= 0 and math.isfinite(mm)):
                raise ValueError("body_clearance {} {}: {} mm (must be a finite 0 or more)".format(b, o, mm))
            out[(b, o)] = mm
            given.add(o)
        # every obstacle class of the one-axis cell entered (merge of dev/paged-posts and dev/positioner, 2026-12-06): the
        # positioner gap is its own entry ({"positioner": mm}, positioner_clearance_unset), as in clearance_text
        if b in unset and given >= set(OBSTACLE_CLASSES) - {"positioner"}:
            unset.remove(b)
    return out, unset


def clearance_missing(value) -> List[str]:
    """The body classes with no clearance entered (Station.body_clearance): planned at 0 mm for simulation, and the
    Post gate refuses a machine post (owner 2026-12-05, claim C5; studio.program.cell_data_missing)."""
    return clearance_settings(value)[1]
def wire_clearance_mm(value) -> Optional[float]:
    """The wire-and-bow to stock clearance (mm) from Station.body_clearance["wire"], or None when not set. Raises like
    clearance_settings on a value that is not a number of mm 0 or more, or an obstacle class other than stock."""
    if not isinstance(value, dict) or value.get(WIRE_CLASS) is None:
        return None
    v = value[WIRE_CLASS]
    if isinstance(v, dict):
        extra = [k for k in v if k != "stock"]
        if extra:
            raise ValueError("body_clearance wire: only the stock is an obstacle of the wire guard, not {}".format(
                ", ".join(sorted(extra))))
        v = v.get("stock")
        if v is None:
            return None
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ClearanceTypeError("body_clearance wire: {!r} is not a number of mm".format(v))
    f = float(v)
    if not (math.isfinite(f) and f >= 0):
        raise ValueError("body_clearance wire: {} mm (must be 0 or more)".format(f))
    return f


def clearance_text(table: Dict[Tuple[str, str], float], unset: List[str]) -> str:
    parts = []
    for b in BODY_CLASSES:
        if b in unset:
            parts.append("{} not set (0 mm)".format(b))
        else:
            parts.append("{} {}".format(b, ", ".join("{} {:g} mm".format(o, table[(b, o)]) for o in OBSTACLE_CLASSES
                                                       if o != "positioner")))
    pc = float(table.get(("*", "positioner"), 0.0))        # shown only when entered (1-axis text unchanged)
    if pc > 0:
        parts.append("positioner {:g} mm (all robot-side links)".format(pc))
    return "body clearance: " + "; ".join(parts)


def positioner_gap_mm(table) -> float:
    """The largest gap of the table that applies to the positioner links (any body class, or all robot-side links)."""
    return max([0.0] + [float(v) for (b, o), v in table.items() if o == "positioner"])


def positioner_clearance_unset(value) -> bool:
    """True when Station.body_clearance does not keep every robot-side link off the positioner: neither the gap of all
    robot-side links (("*", "positioner"), which also holds the tool's cutting part and the wire bow) nor a positioner
    gap for every body class is over 0 (audit 2026-12-06 round 2: one class's gap left the others at 0 mm). The station
    with a positioner shows the red warning."""
    table, _ = clearance_settings(value)
    if float(table.get(("*", "positioner"), 0.0)) > 0.0:
        return False
    return not all(float(table.get((b, "positioner"), 0.0)) > 0.0 for b in BODY_CLASSES)


# ------------------------------------------------------------------------------------------------ cable allowance
class CableInputError(TypeError, ValueError):
    """A cable allowance entry that is not a usable number (a bool, a string, NaN, inf, out of its range): refused,
    not converted."""


def _num(what: str, v, lo: float, hi: float, lo_open: bool = False) -> float:
    """v as a finite float within [lo, hi] (lo excluded when lo_open), else CableInputError."""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise CableInputError("cable_allowance {}: {!r} is not a number".format(what, v))
    f = float(v)
    if not math.isfinite(f) or not (f > lo if lo_open else f >= lo) or not f <= hi:
        raise CableInputError("cable_allowance {}: {!r} is outside {} {:g} .. {:g}".format(
            what, v, "(" if lo_open else "[", lo, hi))
    return f


def _measured(key: str, e) -> Optional[Tuple[float, str]]:
    if e in (None, {}, False):
        return None
    if not isinstance(e, dict):
        raise CableInputError("cable_allowance {}: a dict with measured_deg and date".format(key))
    extra = [k for k in e if k not in ("measured_deg", "date", "note", "no_cable", "turned_by")]
    if extra:
        raise CableInputError("cable_allowance {}: unknown key(s) {}".format(key, ", ".join(sorted(extra))))
    if e.get("measured_deg") is None:
        return None
    v = _num(key + ".measured_deg", e["measured_deg"], 0.0, INPUT_MAX_TURN_DEG, lo_open=True)
    if not str(e.get("date") or "").strip():
        raise ValueError("cable_allowance {}: a measured limit needs its date".format(key))
    return v, "measured limit ({})".format(str(e["date"]).strip())


# The axis 5 rule of the cable study (outputs/2026-11-24/cable_study/FINDINGS.md, "Axis 5 follow-up", 3,352 runs of
# a static rod model): the two factors come from that sweep, not from geometry or a source, and belong to that model.
AXIS5_SAFETY_FACTOR = 0.75          # the derived allowance is scaled by this (safe in every run of the sweep)
AXIS5_INSIDE_CAP_DEG = 55.0         # a bend toward the pack (inside) beyond this is refused (the pack is pinched)
GEOMETRY_KEYS = ("free_length_m", "clamp_distance_m", "forearm_radius_m", "pack_radius_m", "bend_height_m")


class CableRule:
    """The cable allowance of a wrist as a function of axis 5: allowed max(|j4|, |j6|, |j4 + j6|) (each from neutral)
    at the axis 5 bend b of every joint row. kind "geometry": A(b) = AXIS5_SAFETY_FACTOR x min(rating x L,
    (180/pi) x (L - D0 - h x b+) / (R + r)), b+ the bend with the pack on the outside (radians, 0 when the bend is
    toward the pack or the outside sign is not stated), and a bend toward the pack beyond AXIS5_INSIDE_CAP_DEG refused
    (with no sign stated both senses count as toward the pack). kind "table": a limit measured on the cell against
    axis 5, linear between the rows, refused outside them. kind "flat": one measured limit at every bend."""

    def __init__(self, kind, n4=0.0, n6=0.0, geometry=None, table=None, flat=None, sign=None):
        self.kind, self.n4, self.n6 = kind, math.radians(n4), math.radians(n6)
        self.g, self.sign = geometry, sign
        self.table = None if table is None else np.asarray(sorted(table), float)
        self.flat = flat

    def allowance_deg(self, b_rad) -> "np.ndarray":
        """Allowed turn (deg) at axis 5 bends b (rad); NaN = refused at that bend."""
        b = np.asarray(b_rad, float)
        if self.kind == "flat":
            return np.full(b.shape, float(self.flat))
        if self.kind == "table":
            bd = np.degrees(b)
            out = np.interp(bd, self.table[:, 0], self.table[:, 1])
            return np.where((bd < self.table[0, 0] - 1e-9) | (bd > self.table[-1, 0] + 1e-9), np.nan, out)
        L, D0, R, r, h, rating = (self.g[k] for k in ("L", "D0", "R", "r", "h", "rating"))
        if self.sign in (1, -1):
            bo = b * self.sign                        # positive: the pack on the outside of the bend
            capped = bo < -math.radians(AXIS5_INSIDE_CAP_DEG)
            credit = np.maximum(bo, 0.0)
        else:                                         # not stated: both senses toward the pack (cautious)
            capped = np.abs(b) > math.radians(AXIS5_INSIDE_CAP_DEG)
            credit = np.zeros(b.shape)
        wrap = np.degrees((L - D0 - h * credit) / (R + r))
        A = AXIS5_SAFETY_FACTOR * np.minimum(rating * L, wrap)
        A = np.maximum(A, 0.0)
        return np.where(capped, np.nan, A)

    def breaks_rad(self) -> "np.ndarray":
        """The axis 5 angles (rad) where the allowance has a corner that is not concave or starts to refuse a bend:
        the rows of a measured table; for the geometry rule the straight wrist, the toward-pack cap and the bend
        where the slack is used up. Between two neighbours the allowance is linear or concave in axis 5, and the turn
        of a joint-linear move is convex along the move, so a move that is inside at its ends and at every one of
        these angles it passes is inside everywhere (studio.wrist_poses checks its moves there). An addition for the
        planner: bad() and allowance_deg(), which the Post gate reads, do not use it."""
        if self.kind == "table":
            return np.radians(self.table[:, 0])
        if self.kind != "geometry":
            return np.zeros(0)
        cap = math.radians(AXIS5_INSIDE_CAP_DEG)
        if self.sign not in (1, -1):
            return np.array([-cap, 0.0, cap])
        out = [-self.sign * cap, 0.0]
        if self.g["h"] > 0:
            out.append(self.sign * (self.g["L"] - self.g["D0"]) / self.g["h"])      # the allowance reaches 0 here
        return np.array(sorted(out))

    def turn_deg(self, W) -> "np.ndarray":
        W = np.asarray(W, float)
        d4, d6 = W[..., 3] - self.n4, W[..., 5] - self.n6
        return np.degrees(np.maximum(np.maximum(np.abs(d4), np.abs(d6)), np.abs(d4 + d6)))

    def bad(self, W) -> "np.ndarray":
        """Per joint row (..., 6): beyond the allowance at its own axis 5 (or refused at that bend)."""
        W = np.asarray(W, float)
        A = self.allowance_deg(W[..., 4])
        return ~(self.turn_deg(W) <= A + 1e-7)          # NaN (refused) is bad too

    def text(self) -> str:
        if self.kind == "flat":
            return "max(|axis 4|, |axis 6|, |axis 4 + axis 6|) at most {:.1f} deg (measured)".format(self.flat)
        if self.kind == "table":
            return ("max(|axis 4|, |axis 6|, |axis 4 + axis 6|) measured against axis 5: {} (refused outside "
                    "the table)".format(", ".join("{:g} deg: {:g}".format(b, v) for b, v in self.table)))
        g = self.g
        return ("max(|axis 4|, |axis 6|, |axis 4 + axis 6|) at most {:g} x min(rating {:g} deg/m x L {:g} m, "
                "(180/pi) x (L {:g} - D0 {:g} - h {:g} x b) / (R {:g} + r {:g})); b the axis 5 bend (rad) with the "
                "pack outside ({}), none credited toward the pack, beyond {:g} deg toward the pack refused; "
                "{:.1f} deg at a straight wrist".format(
                    AXIS5_SAFETY_FACTOR, g["rating"], g["L"], g["L"], g["D0"], g["h"], g["R"], g["r"],
                    "outside when axis 5 is {}".format("positive" if self.sign == 1 else "negative")
                    if self.sign in (1, -1) else "sign not stated: both senses count as toward the pack",
                    AXIS5_INSIDE_CAP_DEG, float(self.allowance_deg(0.0))))


class MinRule:
    """Two wrist rules together (a limit measured on the cell and the geometry rule): the smaller allowance at every
    axis 5 bend applies; a bend either refuses is refused."""

    def __init__(self, a, b):
        self.a, self.b = a, b
        self.kind = "combined"
        self.n4, self.n6 = a.n4, a.n6

    def uses_geometry(self) -> bool:
        return True

    def allowance_deg(self, b_rad):
        A, B = self.a.allowance_deg(b_rad), self.b.allowance_deg(b_rad)
        return np.where(np.isnan(A) | np.isnan(B), np.nan, np.minimum(A, B))

    def breaks_rad(self):
        """The corners of both rules (CableRule.breaks_rad). Between two neighbours each allowance is linear or
        concave, so the smaller of the two is concave and the statement there holds for it too."""
        return np.unique(np.concatenate([self.a.breaks_rad(), self.b.breaks_rad()]))

    def turn_deg(self, W):
        return self.a.turn_deg(W)

    def bad(self, W):
        W = np.asarray(W, float)
        return ~(self.turn_deg(W) <= self.allowance_deg(W[..., 4]) + 1e-7)

    def text(self) -> str:
        return "the smaller of: {}; and {}".format(self.a.text(), self.b.text())


def uses_geometry(rule) -> bool:
    """True when a wrist rule carries the geometry term (its factor and its toward-pack cap apply)."""
    return rule is not None and (getattr(rule, "kind", "") == "geometry" or getattr(rule, "kind", "") == "combined")


def geometry_rule(g: dict, n4=0.0, n6=0.0) -> Tuple["CableRule", str, bool]:
    """(the rule, how it was found, vendor rating used) of the five dressing measurements."""
    miss = [k for k in GEOMETRY_KEYS if g.get(k) is None]
    if miss:
        raise ValueError("cable_allowance geometry: missing {}".format(", ".join(miss)))
    extra = [k for k in g if k not in GEOMETRY_KEYS + ("torsion_deg_per_m", "outside_bend_sign", "date", "note")]
    if extra:
        raise CableInputError("cable_allowance geometry: unknown key(s) {}".format(", ".join(sorted(extra))))
    L, D0, R, r, h = (_num("geometry." + k, g[k], 0.0, INPUT_MAX_LENGTH_M) for k in GEOMETRY_KEYS)
    if not (L > 0 and D0 >= 0 and R > 0 and r >= 0 and h >= 0):
        raise ValueError("cable_allowance geometry: L, R over 0; D0, r, h 0 or more")
    if not L > D0:
        raise ValueError("cable_allowance geometry: the free length L must exceed the clamp distance D0 (no slack)")
    sign = g.get("outside_bend_sign")
    if sign not in (None, 1, -1):
        raise ValueError("cable_allowance geometry: outside_bend_sign is 1, -1 or not given")
    missing = g.get("torsion_deg_per_m") is None
    rating = float("inf") if missing else _num("geometry.torsion_deg_per_m", g["torsion_deg_per_m"], 0.0,
                                                 INPUT_MAX_TORSION_DEG_PER_M, lo_open=True)
    rule = CableRule("geometry", n4, n6, geometry=dict(L=L, D0=D0, R=R, r=r, h=h, rating=rating), sign=sign)
    return rule, rule.text() + (" (no torsion rating entered: not postable)" if missing else ""), missing


def measured_rule(e: dict, n4=0.0, n6=0.0) -> Optional[Tuple["CableRule", str]]:
    """A limit measured on the cell for the wrist (max of |axis 4|, |axis 6|, |axis 4 + axis 6|): flat
    {"measured_deg", "date"} or a table {"by_axis5": [[axis 5 deg, limit deg], ...], "date"}."""
    if e in (None, {}, False):
        return None
    extra = [k for k in e if k not in ("measured_deg", "by_axis5", "date", "note")]
    if extra:
        raise CableInputError("cable_allowance wrist: unknown key(s) {}".format(", ".join(sorted(extra))))
    if not str(e.get("date") or "").strip():
        raise ValueError("cable_allowance wrist: a measured limit needs its date")
    if e.get("by_axis5") is not None:
        rows = [(_num("wrist.by_axis5 axis 5", b, -180.0, 180.0), _num("wrist.by_axis5 limit", v, 0.0,
                                                                        INPUT_MAX_TURN_DEG)) for b, v in e["by_axis5"]]
        if len(rows) < 2 or any(v < 0 for _, v in rows) or len({b for b, _ in rows}) != len(rows):
            raise ValueError("cable_allowance wrist.by_axis5: two or more rows [axis 5 deg, limit deg], distinct "
                             "axis 5 values, limits 0 or more")
        rule = CableRule("table", n4, n6, table=rows)
    elif e.get("measured_deg") is not None:
        v = _num("wrist.measured_deg", e["measured_deg"], 0.0, INPUT_MAX_TURN_DEG, lo_open=True)
        rule = CableRule("flat", n4, n6, flat=v)
    else:
        return None
    return rule, "measured limit ({}): {}".format(str(e["date"]).strip(), rule.text())


def axis5_term(cab: dict, axis5_deg) -> Optional["np.ndarray"]:
    """The allowance (deg) of the wrist rule in use at axis 5 angles (deg), NaN where a bend is refused; None without a
    rule (flat limits or the placeholder). The axis 5 term of the cable study is in CableRule."""
    rule = cab.get("wrist_rule")
    return None if rule is None else rule.allowance_deg(np.radians(np.asarray(axis5_deg, float)))


def cable_settings(value, has_table: bool = True) -> dict:
    """The cable allowance in use from Station.cable_allowance: per CABLE_AXES key {"deg": half width or None,
    "source", "how"}, "wrist_rule" (CableRule or None) with "wrist" {"source", "how"}, the neutral angles, "flags"
    (WARNINGS keys) and "postable" (False when the Post gate refuses: no entry, or a turntable without one).
    A limit measured on the cell comes first; the geometry rule applies only without one."""
    value = dict(value or {}) if value not in (None, False) else {}
    unknown = [k for k in value if k not in CABLE_KEYS]
    if unknown:
        raise CableInputError("cable_allowance: unknown key(s) {}".format(", ".join(sorted(unknown))))
    out = {"flags": [], "postable": True, "wrist_rule": None,
           "wrist": {"source": "not limited", "how": "no wrist rule"}}
    n4 = _num("neutral4_deg", value.get("neutral4_deg", 0.0), -360.0, 360.0)
    n6 = _num("neutral6_deg", value.get("neutral6_deg", 0.0), -360.0, 360.0)
    tn = _num("table_neutral_deg", value.get("table_neutral_deg", 0.0), -360.0, 360.0)
    measured = False
    for k in ("axis4", "axis6", "axis46_sum"):
        m = _measured(k, value.get(k))
        if m is not None:
            out[k] = {"deg": float(m[0]), "source": "measured limit", "how": m[1]}
            measured = True
        else:
            out[k] = {"deg": None, "source": "not limited", "how": "the robot's joint limits"}
    mw = measured_rule(value.get("wrist"), n4, n6)
    if mw is not None:
        out["wrist_rule"], out["wrist"] = mw[0], {"source": "measured limit", "how": mw[1]}
        measured = True
    if value.get("geometry") not in (None, {}, False):
        rule, how, no_rating = geometry_rule(dict(value["geometry"]), n4, n6)
        out["geometry"] = {"how": how, "torsion_entered": not no_rating,
                           "deg_straight": float(rule.allowance_deg(0.0))}
        if out["wrist_rule"] is None:
            out["wrist_rule"], out["wrist"] = rule, {"source": "derived from geometry", "how": how}
        else:                                         # a measured wrist limit and the rule: the smaller applies
            out["wrist_rule"] = MinRule(out["wrist_rule"], rule)
            out["wrist"] = {"source": "measured limit and derived from geometry (the smaller)",
                            "how": out["wrist_rule"].text()}
        measured = True
        if no_rating:
            out["flags"].append("torsion_not_entered")
            out["postable"] = False
    st = value.get("starter")
    if st not in (None, {}, False):
        if not isinstance(st, dict):
            raise CableInputError("cable_allowance starter: a dict with wrist_deg, table_deg and accepted")
        extra = [k for k in st if k not in STARTER_KEYS]
        if extra:
            raise CableInputError("cable_allowance starter: unknown key(s) {}".format(", ".join(sorted(extra))))
        if not str(st.get("accepted") or "").strip():
            raise ValueError("cable_allowance starter: a starter value needs the date it was accepted")
    else:
        st = {}
    if out["wrist_rule"] is None and not measured and st.get("wrist_deg") is not None:
        w = _num("starter.wrist_deg", st["wrist_deg"], 0.0, STARTER_MAX_DEG, lo_open=True)
        how = "{} (accepted {})".format(WARNINGS["cable_starter"].split(":")[0], str(st["accepted"]).strip())
        for k in ("axis4", "axis6", "axis46_sum"):
            out[k] = {"deg": w, "source": "starter value", "how": how}
        out["wrist"] = {"source": "starter value", "how": how}
        out["flags"].append("cable_starter")
        measured = True
    if out["wrist_rule"] is None and not measured:
        # no cable data for the wrist: the placeholder, for simulation only (LITHOCAM_CABLE_PLACEHOLDER=0 plans
        # without it; the program is not postable either way)
        use = os.environ.get("LITHOCAM_CABLE_PLACEHOLDER", "1").strip().lower() not in ("0", "off", "no", "false")
        for k in ("axis4", "axis6", "axis46_sum"):
            if use:
                out[k] = {"deg": SIMULATION_PLACEHOLDER_DEG, "source": "simulation placeholder",
                          "how": "no cable data entered: placeholder for simulation, never posted"}
        out["wrist"] = {"source": "simulation placeholder", "how": "no cable data entered"}
        out["flags"].append("cable_not_entered")
        out["postable"] = False
    t = value.get("table")
    m = _measured("table", t)
    if m is not None:
        out["table"] = {"deg": m[0], "source": "measured limit", "how": m[1]}
    elif isinstance(t, dict) and t.get("no_cable"):
        tb = str(t.get("turned_by") or "").strip()
        if tb not in ("operator", "continuous axis"):
            raise ValueError("cable_allowance table: no_cable needs turned_by 'operator' or 'continuous axis'")
        out["table"] = {"deg": None, "source": "no cable on the table", "how": "stated by the user: turned by " + tb}
    elif has_table and st.get("table_deg") is not None:
        d = _num("starter.table_deg", st["table_deg"], 0.0, STARTER_MAX_DEG, lo_open=True)
        out["table"] = {"deg": d, "source": "starter value", "how": "{} (accepted {})".format(
            WARNINGS["cable_starter"].split(":")[0], str(st["accepted"]).strip())}
        if "cable_starter" not in out["flags"]:
            out["flags"].append("cable_starter")
    else:
        out["table"] = {"deg": None, "source": "not limited", "how": "no entry (the table's own joint limits)"}
        if has_table:
            out["flags"].append("table_turn_not_checked")
            out["postable"] = False
    if out["wrist_rule"] is None or out["wrist_rule"].kind == "flat":
        out["flags"].append("axis5_not_counted")
    out["neutral4_deg"], out["neutral6_deg"] = n4, n6
    out["table_neutral_deg"] = tn
    return out


def post_refusal(cab: dict) -> Optional[str]:
    """The Post gate's reason (with the list of what to enter) when the cable allowance does not permit posting,
    else None."""
    if cab.get("postable", False):
        return None
    why = []
    if "cable_not_entered" in cab["flags"]:
        why.append("no cable allowance is entered for the wrist (the plan used a simulation placeholder)")
    if "table_turn_not_checked" in cab["flags"]:
        why.append("no cable allowance is entered for the turntable")
    if "torsion_not_entered" in cab["flags"]:
        why.append("no torsion rating is entered for the dressing's cable (no default is assumed)")
    return ("not posted: {}. Enter in the cell data:\n  ".format("; ".join(why)) + "\n  ".join(TO_ENTER))


def cable_text(cab: dict) -> str:
    parts = []
    for k, name in (("axis4", "axis 4"), ("axis6", "axis 6"), ("axis46_sum", "|axis 4 + axis 6|"),
                    ("table", "table")):
        e = cab[k]
        parts.append("{} {}".format(name, "+/-{:.1f} deg ({}; {})".format(e["deg"], e["source"], e["how"])
                                    if e["deg"] is not None else "{} ({})".format(e["source"], e["how"])))
    w = cab.get("wrist") or {}
    if cab.get("wrist_rule") is not None:
        parts.insert(0, "wrist {} ({})".format(w.get("how", ""), w.get("source", "")))
    return "cable allowance: " + "; ".join(parts)


def wrist_limit_from_cables(cab: dict, wrist_cfg: Optional[dict] = None) -> dict:
    """The wrist turn limit (studio.posture.wrist_settings form) the cable allowance gives, combined with a wrist
    turn limit set otherwise (the smaller half width per key wins; the neutral angles must agree)."""
    out = {k + "_deg": cab[k]["deg"] for k in ("axis4", "axis6", "axis46_sum") if cab[k]["deg"] is not None}
    out.update(neutral4_deg=cab["neutral4_deg"], neutral6_deg=cab["neutral6_deg"])
    if cab.get("wrist_rule") is not None:
        out["cable_rule"] = cab["wrist_rule"]
    if wrist_cfg:
        for k in ("neutral4_deg", "neutral6_deg"):
            if abs(float(wrist_cfg.get(k, 0.0) or 0.0) - out[k]) > 1e-9:
                raise ValueError("wrist_turn_limit {} differs from the cable allowance's".format(k))
        for k in ("axis4_deg", "axis6_deg", "axis46_sum_deg"):
            if wrist_cfg.get(k) is not None:
                out[k] = min(out.get(k, float("inf")), float(wrist_cfg[k]))
        if wrist_cfg.get("axis5_deg") is not None:
            out["axis5_deg"] = list(wrist_cfg["axis5_deg"])
    return out


def table_window_deg(cab: dict) -> Optional[Tuple[float, float]]:
    """(low, high) table angles (deg) the table's cable allowance allows, or None (not set)."""
    d = cab["table"]["deg"]
    if d is None:
        return None
    c = cab["table_neutral_deg"]
    return c - d, c + d


def refusal_field(cab: dict) -> str:
    """The object name of the Station page field to fill first (studio.cable_ui) for the Post gate's refusal."""
    f = cab.get("flags", [])
    if "cable_not_entered" in f:
        return "cable_wrist_deg"
    if "table_turn_not_checked" in f:
        return "cable_table_deg"
    if "torsion_not_entered" in f:
        return "cable_torsion_deg_per_m"
    return "cable_wrist_deg"


def cable_warnings(cab: dict) -> List[str]:
    out = []
    for f in cab["flags"]:
        out.append(WARNINGS[f])
    return out


# ------------------------------------------------------------------------------------------------ cable report
UNWIND_DEG = 180.0       # studio.posture.UNWIND_DEG: a net wrist turn over half a turn between two cuts
SWING_DEG = 90.0         # a link that turns joint 1 over this between two cuts (a repositioning move)


def named_move(qa, qb) -> Tuple[Optional[str], float, float]:
    """(kind, wrist turn deg, joint 1 turn deg) of the move from joints qa to qb (rad, 6 axes): "unwind" when the
    wrist turns over UNWIND_DEG (the larger of axis 4, axis 6 and their sum, the joints' own travel: a wrist flip, axis
    5 changing sign, counts too; until 2026-12-06 a flip zeroed the turn, and a 540 deg spin after a 0.001 deg axis 5
    flip passed every gate), "repositioning" when joint 1 turns over SWING_DEG, else None. The cable report and the
    link limits (studio.link_limits) name moves by this rule."""
    import numpy as np
    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    d4, d6 = np.degrees(qb[3] - qa[3]), np.degrees(qb[5] - qa[5])
    turn = float(max(abs(d4), abs(d6), abs(d4 + d6)))
    d1 = float(abs(np.degrees(qb[0] - qa[0])))
    return ("unwind" if turn > UNWIND_DEG else "repositioning" if d1 > SWING_DEG else None), turn, d1


def cable_report(segs, cab: dict, cut_flags=None) -> dict:
    """Per program (the posted segments): peak (largest turn from neutral) and range (lowest, highest) of axis 4,
    axis 6, axis 4 + axis 6 and the table, each with its sample; the allowance in use; and every named move (a link
    between two cut runs that unwinds the wrist over half a turn, or turns joint 1 over SWING_DEG) with the absolute
    angles of axis 4, axis 6 and the table before (the last cut sample) and after (the first cut sample), and how
    far its end lies from neutral. Angles in degrees, sample indices into the result file."""
    import numpy as np
    Q = np.vstack([np.asarray(s.q, float).reshape(-1, 6) for s in segs if len(s.q)]) if segs else np.zeros((0, 6))
    E = np.concatenate([np.asarray(s.e1, float) if s.e1 is not None and len(s.e1) == len(s.q)
                        else np.full(len(s.q), float(s.yaw)) for s in segs if len(s.q)]) if segs else np.zeros(0)
    feed = np.concatenate([np.asarray(s.feed, bool) & np.asarray(s.ok, bool) for s in segs if len(s.q)]) \
        if segs else np.zeros(0, bool)
    out = {"allowance": {k: cab[k]["deg"] for k in CABLE_AXES},
           "allowance_source": {k: {"source": cab[k]["source"], "how": cab[k]["how"]} for k in CABLE_AXES},
           "postable": bool(cab.get("postable", False)), "flags": list(cab["flags"]), "axes": {}, "named_moves": []}
    if not len(Q):
        return out
    n4, n6, nt = cab["neutral4_deg"], cab["neutral6_deg"], cab["table_neutral_deg"]
    D = {"axis4": np.degrees(Q[:, 3]), "axis5": np.degrees(Q[:, 4]), "axis6": np.degrees(Q[:, 5]),
         "axis46_sum": np.degrees(Q[:, 3] + Q[:, 5]), "table": np.degrees(E)}
    neutral = {"axis4": n4, "axis5": 0.0, "axis6": n6, "axis46_sum": n4 + n6, "table": nt}
    for k, v in D.items():
        dv = v - neutral[k]
        j = int(np.argmax(np.abs(dv)))
        lo, hi = int(np.argmin(v)), int(np.argmax(v))
        out["axes"][k] = {"peak_deg": round(float(dv[j]), 2), "peak_sample": j,
                          "min_deg": round(float(v[lo]), 2), "min_sample": lo, "max_deg": round(float(v[hi]), 2),
                          "max_sample": hi, "range_deg": round(float(v[hi] - v[lo]), 2),
                          "allowance_deg": cab[k]["deg"] if k in cab else None,
                          "over": None if k not in cab or cab[k]["deg"] is None else
                          int((~(np.abs(dv) <= cab[k]["deg"] + 1e-6)).sum())}
    # axis 5 is not in the allowance (axis5_term is the hook): the largest bend while the sum uses over half of it
    sa = cab["axis46_sum"]["deg"]
    if sa is not None:
        hot = np.abs(D["axis46_sum"] - (n4 + n6)) > 0.5 * sa
        if hot.any():
            j = int(np.nonzero(hot)[0][np.argmax(np.abs(D["axis5"][hot]))])
            out["axis5_at_half_sum"] = {"abs_deg": round(float(abs(D["axis5"][j])), 2), "sample": j,
                                        "axis46_sum_deg": round(float(D["axis46_sum"][j]), 2),
                                        "samples_over_half": int(hot.sum())}
        else:
            out["axis5_at_half_sum"] = {"abs_deg": None, "sample": None, "samples_over_half": 0}
    # the wrist rule (measured against axis 5, or derived from the dressing): its allowance at every posted sample
    rule = cab.get("wrist_rule")
    if rule is not None:
        A = rule.allowance_deg(Q[:, 4])
        turn = rule.turn_deg(Q)
        over = ~(turn <= A + 1e-7)
        marg = np.where(np.isfinite(A), A - turn, -np.inf)
        j = int(np.argmin(marg))
        out["wrist"] = {"source": cab["wrist"]["source"], "how": cab["wrist"]["how"],
                        "allowance_min_deg": None if not np.isfinite(A).any() else round(float(np.nanmin(A)), 2),
                        "allowance_max_deg": None if not np.isfinite(A).any() else round(float(np.nanmax(A)), 2),
                        "over": int(over.sum()), "least_margin_deg": round(float(marg[j]), 2), "least_margin_sample": j,
                        "turn_at_least_margin_deg": round(float(turn[j]), 2),
                        "axis5_at_least_margin_deg": round(float(D["axis5"][j]), 2)}
        if uses_geometry(rule):
            out["wrist"].update(safety_factor=AXIS5_SAFETY_FACTOR, inside_cap_deg=AXIS5_INSIDE_CAP_DEG)
        hot = turn > 0.5 * np.nan_to_num(A, nan=0.0)
        if hot.any():
            k = int(np.nonzero(hot)[0][np.argmax(np.abs(D["axis5"][hot]))])
            out["axis5_at_half_wrist"] = {"abs_deg": round(float(abs(D["axis5"][k])), 2), "sample": k,
                                          "samples_over_half": int(hot.sum())}
    # every run of non-cutting samples, the one before the first cut and the one after the last too, by the post gate's
    # rule (studio.post_validator): the wrist travel summed over the run on axes 4, 5, 6 and 4 + 6 (an out-and-back
    # spin and an axis 5 turn count), named at UNWIND_DEG (the spindle-on limit), axis 1 summed likewise. Until
    # 2026-12-06 the net turn between two cuts: four unwinds the gate refuses were not named here
    # (handoffs/tool_upright_fix4_audit.md, focus 6)
    cuts = np.nonzero(feed)[0]
    ends = ([0] if not len(cuts) or cuts[0] > 0 else []) + list(cuts) + \
        ([len(Q) - 1] if not len(cuts) or cuts[-1] < len(Q) - 1 else [])
    for x, y in zip(ends[:-1], ends[1:]):
        if y == x + 1 and feed[x] and feed[y]:
            continue
        dd = np.abs(np.diff(np.degrees(Q[x:y + 1]), axis=0))
        sd = np.abs(np.diff(np.degrees(Q[x:y + 1, 3] + Q[x:y + 1, 5])))
        turn = float(max(dd[:, 3].sum(), dd[:, 4].sum(), dd[:, 5].sum(), sd.sum())) if len(dd) else 0.0
        d1 = float(dd[:, 0].sum()) if len(dd) else 0.0
        kind = "unwind" if turn >= UNWIND_DEG - 1e-9 else "repositioning" if d1 > SWING_DEG else None
        if kind is None:
            continue
        out["named_moves"].append({
            "kind": kind, "before_sample": int(x), "after_sample": int(y),
            "before": {"axis4": round(float(D["axis4"][x]), 2), "axis5": round(float(D["axis5"][x]), 2),
                       "axis6": round(float(D["axis6"][x]), 2), "table": round(float(D["table"][x]), 2)},
            "after": {"axis4": round(float(D["axis4"][y]), 2), "axis5": round(float(D["axis5"][y]), 2),
                      "axis6": round(float(D["axis6"][y]), 2), "table": round(float(D["table"][y]), 2)},
            "end_from_neutral": {"axis4": round(float(D["axis4"][y] - n4), 2),
                                 "axis6": round(float(D["axis6"][y] - n6), 2),
                                 "axis46_sum": round(float(D["axis46_sum"][y] - n4 - n6), 2)},
            "joint1_turn_deg": round(float(d1), 2)})
    return out


def axis_over_errors(cab: dict, rep: dict) -> List[Tuple[str, int]]:
    """(error text, samples over) for each axis 4, axis 6 and |axis 4 + axis 6| limit MEASURED on the cell that posted
    samples pass (the cable report `rep`); the Post gate refuses them (CABLE_ALLOWANCE)."""
    out = []
    for k, name in (("axis4", "axis 4"), ("axis6", "axis 6"), ("axis46_sum", "|axis 4 + axis 6|")):
        a = (rep.get("axes") or {}).get(k) or {}
        if cab[k]["source"] in ("measured limit", "starter value") and a.get("over"):
            out.append(("{} posted samples turn {} beyond its {} cable allowance (+/-{:g} deg; peak {:+.1f} "
                        "deg): not posted".format(a["over"], name, "measured" if cab[k]["source"] == "measured limit"
                                                  else "starter", cab[k]["deg"], a["peak_deg"]), int(a["over"])))
    return out


def cable_report_lines(rep: dict) -> list:
    lines = []
    src = rep.get("allowance_source", {})
    for k, name in (("axis4", "axis 4"), ("axis5", "axis 5"), ("axis6", "axis 6"), ("axis46_sum", "axis 4 + axis 6"),
                    ("table", "table")):
        a = rep["axes"].get(k)
        if not a:
            continue
        lines.append("{}: peak {:+.1f} deg from neutral at sample {}; range {:.1f} to {:.1f} deg ({:.1f}); "
                     "allowance {}".format(name, a["peak_deg"], a["peak_sample"], a["min_deg"], a["max_deg"],
                                           a["range_deg"], "none" if a["allowance_deg"] is None
                                           else "+/-{:.1f} deg ({})".format(a["allowance_deg"],
                                                                            src.get(k, {}).get("source", ""))))
    w = rep.get("wrist")
    if w:
        fc = (" (factor {:g}, toward-pack cap {:g} deg)".format(w["safety_factor"], w["inside_cap_deg"])
              if "safety_factor" in w else "")
        lines.append("wrist rule ({}): allowance {} to {} deg over the posted samples{}; {} samples over it; least "
                     "margin {:+.1f} deg at sample {} (turn {:.1f} deg, axis 5 {:+.1f} deg)".format(
                         w["source"], w["allowance_min_deg"], w["allowance_max_deg"], fc, w["over"],
                         w["least_margin_deg"], w["least_margin_sample"], w["turn_at_least_margin_deg"],
                         w["axis5_at_least_margin_deg"]))
    lo = rep.get("left_out")
    if lo:
        lines.append("cut samples the cable check left out: {} (axis 5 of their solutions {} deg)".format(
            lo.get("cut_samples"), lo.get("axis5_deg")))
    h5 = rep.get("axis5_at_half_sum")
    if h5 and h5.get("abs_deg") is not None:
        lines.append("axis 5: largest |bend| {:.1f} deg (sample {}) while |axis 4 + axis 6| is over half its allowance "
                     "({} samples); axis 5 is not counted in the allowance".format(h5["abs_deg"], h5["sample"],
                                                                                    h5["samples_over_half"]))
    for m in rep["named_moves"]:
        lines.append("{} move, samples {} to {}: axis 4 {:+.1f} -> {:+.1f}, axis 6 {:+.1f} -> {:+.1f}, table {:+.1f} "
                     "-> {:+.1f} deg; end from neutral: axis 4 {:+.1f}, axis 6 {:+.1f}, sum {:+.1f} deg".format(
                         m["kind"], m["before_sample"], m["after_sample"], m["before"]["axis4"], m["after"]["axis4"],
                         m["before"]["axis6"], m["after"]["axis6"], m["before"]["table"], m["after"]["table"],
                         m["end_from_neutral"]["axis4"], m["end_from_neutral"]["axis6"],
                         m["end_from_neutral"]["axis46_sum"]))
    return lines
