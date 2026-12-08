"""Two-axis positioner (E1 tilt, E2 turn) in planning, the cable allowance per axis and the post gate. No Qt.

Planning (step 4): a setup is a pair (E1, E2) in degrees. Its part frame is the faceplate at that pair
(positioner.setup_frame, robot base frame, metres). `solve_target` / `solve_setup` / `coordinated_path` turn part-frame
tool poses into joint vectors of the arm with E1 and E2 beside them; a pair outside the spec range, or outside the
cable allowance, is REFUSED with the reason, never clamped. The collision checks (CellBackend, positioner=...) include both
axes. The one-axis turntable path is not touched by anything here.

Cable allowance per axis (step 5): station.positioner["cable"] = {"tilt": A, "turn": A} with A one of
  {"measured_deg": v, "date": "...", "neutral_deg": 0}   the cable lets the axis turn v deg each way from neutral
  {"no_cable": True, "turned_by": "..."}                  no cable turns with that axis
A missing entry is "not filled": the studio shows red and the post gate refuses it, as for the turntable.

Post gate (step 6): every E1 / E2 value in the records must lie inside the spec range (with or without the energy supply
system, station.positioner["energy_supply"], default True) and inside the cable window. The controller side (external
axis data, base coupling, E1/E2 zero and direction) is PLACEHOLDER until checked on the controller.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import positioner as pz

AXES = (("tilt", "a1", "E1 tilt"), ("turn", "a2", "E2 turn"))
PLACEHOLDER_NOTES = [
    "E1 = positioner tilt (deg, right-hand about the tilt axis, 0 = plate level), E2 = positioner turn (deg about the plate normal)",
    "PLACEHOLDER until checked on the controller: external axis data ($ACT_EX_AX, EX_AX_DATA, $ETx machine data) or "
    "RAPID mechanical unit (eax_a = E1, eax_b = E2, ActUnit, calibration), axis zero and direction, base coupling",
]


def settings(station) -> dict:
    """{"desc", "pose", "energy_supply", "model"} of the station's positioner (KeyError when it has none)."""
    pos = station.positioner
    desc = pz.load(pos["model"])
    return {"desc": desc, "pose": pos.get("pose"), "energy_supply": energy_supply(pos), "model": desc["id"]}


def energy_supply(pos: Optional[dict]) -> bool:
    """positioner["energy_supply"] (default True): True or False only (positioner.energy_supply_flag). Anything else (0,
    "false", None, a NumPy bool) raises PositionerRangeError with the reason; it never picks a range silently."""
    return pz.energy_supply_flag((pos or {}).get("energy_supply", True))


def _real(v) -> bool:
    """One finite real number (positioner.real_check, shape ()): not a bool, not inf or NaN, not a string, not a list."""
    return pz.real_check(v, "value", ())[1] is None


def cable_settings(pos: Optional[dict]) -> dict:
    """{"axes": {tilt: (lo, hi) deg or None, turn: ...}, "missing": [axis], "errors": [...], "text": str}. A missing axis is not
    filled; an entry must be measured_deg (> 0) with a date, or no_cable True."""
    raw = (pos or {}).get("cable")
    axes, missing, errors, parts = {}, [], [], []
    if raw is not None and not isinstance(raw, dict):
        errors.append("positioner cable: a dict {\"tilt\": entry, \"turn\": entry}, not " + type(raw).__name__)
        raw = None
    cab = dict(raw or {})
    spec = None
    if (pos or {}).get("model"):                 # the spec range: a window wholly outside it is refused, not inverted
        try:                                     # positioner fix 8: an energy_supply that is not true or false is an error
            es = energy_supply(pos)              # here (never swallowed: the window would go unchecked)
        except pz.PositionerRangeError as e:
            es = None
            errors.append(str(e))
        desc = None
        if es is not None:
            try:
                desc = pz.load(pos["model"])
            except Exception:  # noqa: BLE001 - an unknown model is reported by settings(); the window is then not cut here
                desc = None
        if desc is not None:
            spec = pz.ranges_deg(desc, es)
    for key, ak, lab in AXES:
        e = cab.get(key)
        if e is None:
            missing.append(key)
            axes[key] = None
            parts.append("{}: not filled".format(lab))
        elif not isinstance(e, dict):
            missing.append(key)
            axes[key] = None
            errors.append("positioner cable {}: an entry is a dict (measured_deg with a date, or no_cable true), not {}".format(
                key, type(e).__name__))
        elif e.get("no_cable") is True and "neutral_deg" in e and not _real(e["neutral_deg"]):
            missing.append(key)                  # a neutral that is given must be a number, also with no cable
            axes[key] = None
            errors.append("positioner cable {}: neutral_deg {!r} is not a finite number".format(key, e["neutral_deg"]))
        elif e.get("no_cable") is True:
            axes[key] = None
            parts.append("{}: no cable ({})".format(lab, e.get("turned_by", "unstated")))
        elif (_real(e.get("measured_deg")) and e["measured_deg"] > 0 and isinstance(e.get("date"), str) and e["date"].strip()
              and _real(e.get("neutral_deg", 0.0))):
            n = float(e.get("neutral_deg", 0.0))
            w = (n - float(e["measured_deg"]), n + float(e["measured_deg"]))
            if spec is not None and (w[0] > spec[ak][1] + 1e-9 or w[1] < spec[ak][0] - 1e-9):
                missing.append(key)
                axes[key] = None
                errors.append("positioner cable {}: the window [{:g}, {:g}] deg about neutral_deg {:g} lies outside the spec "
                              "range [{:g}, {:g}] deg".format(key, w[0], w[1], n, spec[ak][0], spec[ak][1]))
                continue
            axes[key] = w
            parts.append("{}: measured +/-{:g} deg from {:g} ({})".format(lab, e["measured_deg"], n, e["date"].strip()))
        else:
            missing.append(key)
            axes[key] = None
            errors.append("positioner cable {}: needs measured_deg > 0 with a date, or no_cable true".format(key))
    bad = sorted(set(cab) - {"tilt", "turn"})
    if bad:
        errors.append("positioner cable: unknown axis {}".format(bad))
    return {"axes": axes, "missing": missing, "errors": errors, "text": "positioner cable allowance: " + "; ".join(parts)}


def effective_ranges(station) -> Dict[str, Tuple[float, float]]:
    """Spec range of each axis cut by its measured cable window (no_cable or not filled: the spec range)."""
    s = settings(station)
    rg = pz.ranges_deg(s["desc"], s["energy_supply"])
    cab = cable_settings(station.positioner)["axes"]
    out = {}
    for key, ak, _ in AXES:
        lo, hi = rg[ak]
        w = cab.get(key)
        out[ak] = (max(lo, w[0]), min(hi, w[1])) if w else (lo, hi)
    return out


def range_problems(station, a1_deg: float, a2_deg: float) -> List[str]:
    """Reasons an (E1, E2) pair is refused: a value that is not a finite real number (positioner.real_check, never
    cast), then the spec range, then the cable window."""
    s = settings(station)
    out = pz.check_range(s["desc"], a1_deg, a2_deg, s["energy_supply"])
    if out:
        return out
    eff = effective_ranges(station)
    for (key, ak, lab), v in zip(AXES, (pz.real_deg(a1_deg, "E1 tilt"), pz.real_deg(a2_deg, "E2 turn"))):
        lo, hi = eff[ak]
        if not (lo - 1e-9 <= float(v) <= hi + 1e-9):
            out.append("{} = {:.1f} deg is outside the cable allowance window [{:g}, {:g}] deg".format(lab, float(v), lo, hi))
    return out


def tilt_problems(station, a1_deg: float) -> List[str]:
    """Reasons an E1 tilt alone is refused: a value that is not a finite real number (positioner.real_check, never cast),
    then its spec range, then the tilt cable window (E2 not looked at)."""
    s = settings(station)
    a, why = pz.real_check(a1_deg, "positioner E1 tilt", ())
    if why:
        return [why]
    a1_deg = float(a)
    lo, hi = pz.ranges_deg(s["desc"], s["energy_supply"])["a1"]
    if not (lo - 1e-9 <= float(a1_deg) <= hi + 1e-9):
        return ["positioner E1 tilt = {:.1f} deg is outside its range [{:g}, {:g}] deg ({} the energy supply system)".format(
            float(a1_deg), lo, hi, "with" if s["energy_supply"] else "without")]
    lo, hi = effective_ranges(station)["a1"]
    if not (lo - 1e-9 <= float(a1_deg) <= hi + 1e-9):
        return ["E1 tilt = {:.1f} deg is outside the cable allowance window [{:g}, {:g}] deg".format(float(a1_deg), lo, hi)]
    return []


def setup_world_frame(station, a1_deg: float, a2_deg: float) -> np.ndarray:
    """Part frame of the setup (4x4, m, robot base frame); refuses a pair outside the spec range or the cable window."""
    why = range_problems(station, a1_deg, a2_deg)
    if why:
        raise pz.PositionerRangeError("; ".join(why))
    s = settings(station)
    return pz.setup_frame(s["desc"], s["pose"], a1_deg, a2_deg, s["energy_supply"])


# ---------------------------------------------------------------- the positioner as a turntable at a fixed tilt
def effective_station(station):
    """The station the one-axis statue machinery plans with: E1 is held at positioner["tilt_deg"] (default 0, range-checked)
    and E2 is the table axis. The part frame is the faceplate at that tilt (setup_world_frame), the turntable is
    {"driven": "e1", "positioner_derived": True} with the E2 range (spec range cut by the cable window) and speed, the
    "table" cable entry comes from positioner.cable.turn, and positioner["fixed_tilt_deg"] makes the collision backend
    build the real positioner bodies with E1 fixed (CellBackend). A station without a positioner, or already derived, is
    returned as it is. Raises PositionerRangeError when the tilt is outside the range."""
    import dataclasses
    from .kinematics import matrix_rpy
    pos = getattr(station, "positioner", None)
    if not pos or pos.get("fixed_tilt_deg") is not None:
        return station
    s = settings(station)
    tilt = pos.get("tilt_deg", 0.0)
    if not _real(tilt):                         # True would be 1 deg, "45" or None no angle at all: refused, never cast
        raise pz.PositionerRangeError("positioner tilt_deg {!r} is not a finite number of degrees".format(tilt))
    tilt = float(tilt)
    why = tilt_problems(station, tilt)          # E1 only: E2 = 0 is the frame's reference, not a commanded angle (each
    if why:                                     # posted E2 is checked against its range and window by the gate)
        raise pz.PositionerRangeError("; ".join(why))
    W = pz.setup_frame(s["desc"], s["pose"], tilt, 0.0, s["energy_supply"])
    lo, hi = effective_ranges(station)["a2"]
    sp = float((s["desc"].get("speeds_deg_s") or {}).get("a2", 30.0))
    tt = {"driven": "e1", "diameter": float(s["desc"]["faceplate"]["diameter_mm"]) / 1000.0, "height": 0.04,
          "e1_limits_deg": [lo, hi], "e1_speed_deg_s": sp, "positioner_derived": True}
    cab = dict(getattr(station, "cable_allowance", None) or {})
    pc = cable_settings(pos)
    e = (pos.get("cable") or {}).get("turn") if isinstance(pos.get("cable"), dict) else None
    if isinstance(e, dict) and "table" not in cab and "turn" not in pc["missing"]:
        # the turn entry in the turntable's form: its neutral_deg is the table's table_neutral_deg (cell_limits).
        # cable_settings has refused (missing) an entry whose neutral_deg is given and is not a finite number
        n = float(e.get("neutral_deg", 0.0))
        tn = cab.get("table_neutral_deg", n)
        if _real(tn) and abs(float(tn) - n) < 1e-9:             # differing neutrals: no table entry, the gate refuses
            cab["table"] = {k: v for k, v in e.items() if k in ("measured_deg", "date", "note", "no_cable", "turned_by")}
            if n != 0.0:
                cab["table_neutral_deg"] = n
    npos = dict(pos, fixed_tilt_deg=tilt)
    rpy = [math.degrees(v) for v in matrix_rpy(W[:3, :3])]
    return dataclasses.replace(station, turntable=tt, work_xyz=[float(v) for v in W[:3, 3]], work_rpy=rpy,
                               positioner=npos, cable_allowance=cab or None)


def records_for_post(station, recs):
    """The records of a derived (fixed tilt) plan as a positioner program: the table angle the one-axis machinery wrote
    as "e1" becomes E2, and E1 is the fixed tilt on every motion. Records that already carry "e2" are left as they are.
    A fixed tilt that is not a finite real number (True, "30") raises PositionerRangeError with the reason, never cast."""
    from .. import post
    pos = getattr(station, "positioner", None) or {}
    if pos.get("fixed_tilt_deg") is None:
        return list(recs)
    tilt = pz.real_deg(pos["fixed_tilt_deg"], "positioner fixed_tilt_deg")
    out = []
    for r in recs:
        if r.kind in MOTIONS and r.data.get("e1") is not None and r.data.get("e2") is None:
            d = dict(r.data)
            d["e2"] = d["e1"]
            d["e1"] = tilt
            if r.kind == "movec" and d.get("e1_via") is not None and d.get("e2_via") is None:   # the via point too
                d["e2_via"] = d["e1_via"]
                d["e1_via"] = tilt
            out.append(post.Rec(r.kind, d))
        else:
            out.append(r)
    return out


MOTIONS = ("movej", "movel", "movec")          # the motion records that carry E1 / E2 (movec also e1_via / e2_via)


def _axis_points(r):
    """[(where, e1, e2)] of a motion record: its end point, and for movec its via point."""
    d = r.data
    pts = [("", d.get("e1"), d.get("e2"))]
    if r.kind == "movec":
        pts.append((" via point", d.get("e1_via"), d.get("e2_via")))
    return pts


def _bare(r) -> bool:
    """A motion with neither E1 nor E2 written (end and via point)."""
    return all(e1 is None and e2 is None for _, e1, e2 in _axis_points(r))


def _holds(r) -> bool:
    """The step of this bare motion declares that the positioner holds its axes ("axes": "hold" on the record)."""
    return r.data.get("axes") == "hold"


def hold_axes(recs):
    """The records with every bare "axes": "hold" motion given the planned E1 / E2 of the motion before it (its via point
    too). A held motion with no planned motion before it stays bare: record_problems refuses it."""
    from .. import post
    out, held = [], None
    for r in recs:
        if r.kind in MOTIONS and _bare(r) and _holds(r) and held is not None:
            d = dict(r.data, e1=held[0], e2=held[1])
            if r.kind == "movec":
                d.update(e1_via=held[0], e2_via=held[1])
            r = post.Rec(r.kind, d)
        if r.kind in MOTIONS and _real(r.data.get("e1")) and _real(r.data.get("e2")):
            held = (float(r.data["e1"]), float(r.data["e2"]))
        out.append(r)
    return out


def apply_clearance(be, station) -> None:
    """Hand Station.body_clearance (positioner gap included) to the backend's cell, as stock_guard does for the guards."""
    from . import cell_limits
    cell = getattr(be, "cell", None)
    if cell is not None and hasattr(cell, "set_body_clearance"):
        table, _ = cell_limits.clearance_settings(getattr(station, "body_clearance", None))
        cell.set_body_clearance(table, None)


# ---------------------------------------------------------------- IK and coordinated paths
def solve_target(be, station, T_part: np.ndarray, a1_deg: float, a2_deg: float, seed: Optional[np.ndarray] = None) -> dict:
    """Joint vector for the tool pose `T_part` (4x4, m, in the part frame of the setup (E1, E2)). {"ok", "q" (rad), "e1", "e2"
    (deg), "reason"}. The branch is the collision-free one nearest `seed`. A pair outside the ranges is refused, not clamped."""
    apply_clearance(be, station)
    T, why = pz.real_check(T_part, "the tool pose T_part", (4, 4))     # positioner fix 8: checked, never cast
    if why:
        return {"ok": False, "q": None, "e1": a1_deg, "e2": a2_deg, "reason": why}
    try:
        W = setup_world_frame(station, a1_deg, a2_deg) @ T
    except pz.PositionerRangeError as e:
        return {"ok": False, "q": None, "e1": a1_deg, "e2": a2_deg, "reason": str(e)}
    ref = None
    if seed is not None:        # positioner fix 9: the seed checked (real_check), never cast; a bool, a string or NaN refuses
        ref, why = pz.real_check(seed, "the seed", (len(be.cell.joint_names),))
        if why:
            return {"ok": False, "q": None, "e1": a1_deg, "e2": a2_deg, "reason": why}
    sols = be.cell.ik(W, seed)
    if not sols:
        return {"ok": False, "q": None, "e1": a1_deg, "e2": a2_deg,
                "reason": "no arm solution inside the joint limits at E1 {:.1f}, E2 {:.1f} deg".format(a1_deg, a2_deg)}
    ext = (math.radians(a1_deg), math.radians(a2_deg))
    if ref is None:
        ref = np.zeros(len(sols[0]))
    elif ref.shape != (len(sols[0]),):
        return {"ok": False, "q": None, "e1": a1_deg, "e2": a2_deg,
                "reason": "the seed has shape {}, not one value per arm joint ({},)".format(ref.shape, len(sols[0]))}
    free = [q for q in sols if not be.in_collision(q, ext)]
    if not free:
        from . import cell_limits
        g = cell_limits.positioner_gap_mm(cell_limits.clearance_settings(getattr(station, "body_clearance", None))[0])
        return {"ok": False, "q": None, "e1": a1_deg, "e2": a2_deg,
                "reason": "all {} arm solutions collide at E1 {:.1f}, E2 {:.1f} deg{}".format(
                    len(sols), a1_deg, a2_deg, " (or come within the positioner clearance of {:g} mm)".format(g) if g > 0 else "")}
    q = min(free, key=lambda v: float(np.linalg.norm(v - ref)))
    return {"ok": True, "q": np.asarray(q), "e1": float(a1_deg), "e2": float(a2_deg), "reason": ""}


def solve_setup(be, station, targets: Sequence[np.ndarray], a1_deg: float, a2_deg: float,
                seed: Optional[np.ndarray] = None) -> List[dict]:
    """solve_target for each tool pose of one setup, each seeded with the previous solution."""
    out, cur = [], seed
    for T in targets:
        r = solve_target(be, station, T, a1_deg, a2_deg, cur)
        out.append(r)
        if r["ok"]:
            cur = r["q"]
    return out


def coordinated_path(be, station, targets: Sequence[np.ndarray], e1_deg: Sequence[float], e2_deg: Sequence[float],
                     seed: Optional[np.ndarray] = None) -> dict:
    """A coordinated move: sample k has the tool pose targets[k] in the part frame while E1 = e1_deg[k], E2 = e2_deg[k]. Every
    sample is range-checked and solved (branch continuity from the previous sample), every step between samples is swept
    through the cell with both axes moving (in_collision_swept). Returns {"ok", "recs" (movej records with q in rad, e1 and
    e2 in deg), "reason", "index"}; the first refusal ends the path with its reason."""
    from .. import post
    recs, prev, cur = [], None, seed
    # positioner fix 10: the tool poses a list or tuple, or one (k, 4, 4) array, never a raw TypeError from len()
    if not (isinstance(targets, (list, tuple)) or (isinstance(targets, np.ndarray) and targets.ndim == 3)):
        return {"ok": False, "recs": recs, "index": 0, "reason": "the tool poses (targets) are {!r} (type {}), not a list "
                "of one 4x4 pose per sample".format(targets, type(targets).__name__)}
    for name, v in (("E1", e1_deg), ("E2", e2_deg)):     # positioner fix 9: a sequence, never a raw TypeError from len()
        if not (isinstance(v, (list, tuple)) or (isinstance(v, np.ndarray) and v.ndim == 1)):
            return {"ok": False, "recs": recs, "index": 0, "reason": "the {} values are {!r} (type {}), not a list of one "
                    "angle per sample".format(name, v, type(v).__name__)}
    if len(e1_deg) != len(targets) or len(e2_deg) != len(targets):
        return {"ok": False, "recs": recs, "index": 0, "reason": "{} tool poses with {} E1 and {} E2 values: one pair per "
                "sample".format(len(targets), len(e1_deg), len(e2_deg))}
    for k, T in enumerate(targets):
        try:                    # positioner fix 8: each angle a finite real number (real_check), never cast with float()
            a1 = pz.real_deg(e1_deg[k], "E1 of sample {}".format(k))
            a2 = pz.real_deg(e2_deg[k], "E2 of sample {}".format(k))
        except pz.PositionerRangeError as e:
            return {"ok": False, "recs": recs, "reason": "sample {}: {}".format(k, e), "index": k}
        r = solve_target(be, station, T, a1, a2, cur)
        if not r["ok"]:
            return {"ok": False, "recs": recs, "reason": "sample {}: {}".format(k, r["reason"]), "index": k}
        if prev is not None and be.in_collision_swept(prev["q"], r["q"], (math.radians(prev["e1"]), math.radians(prev["e2"])),
                                                       (math.radians(r["e1"]), math.radians(r["e2"]))):
            return {"ok": False, "recs": recs, "index": k,
                    "reason": "sample {}: the step from sample {} collides (swept, both axes moving)".format(k, k - 1)}
        recs.append(post.Rec("movej", {"q": [float(v) for v in r["q"]], "e1": r["e1"], "e2": r["e2"]}))
        prev, cur = r, r["q"]
    return {"ok": True, "recs": recs, "reason": "", "index": len(recs)}


# ---------------------------------------------------------------- post gate
def record_problems(station, recs) -> List[str]:
    """Every E1 / E2 value of the motion records outside the spec range or the cable window (empty = none)."""
    eff = effective_ranges(station)
    s = settings(station)
    rg = pz.ranges_deg(s["desc"], s["energy_supply"])
    out, held = [], False
    for i, r in enumerate(recs):
        if r.kind not in MOTIONS:
            continue
        if _bare(r):          # no E1 / E2 at all: refused, unless its step declares that the axes hold their planned values
            if not _holds(r):
                out.append("record {}: {} with no E1 / E2: a motion on a positioner station carries both planned values, "
                           "or its step declares axes hold".format(i, r.kind))
            elif not held:
                out.append("record {}: axes hold, but no motion before it carries planned E1 and E2 to hold".format(i))
            continue
        held = held or (_real(r.data.get("e1")) and _real(r.data.get("e2")))
        for where, e1, e2 in _axis_points(r):
            for (key, ak, lab), v in zip(AXES, (e1, e2)):
                if v is None:
                    out.append("record {}{}: {} is missing{}".format(
                        i, where, lab, " while the other positioner axis is written" if (e1 is None) != (e2 is None) else ""))
                    continue
                if not _real(v):
                    out.append("record {}{}: {} = {!r} is not a finite number of degrees".format(i, where, lab, v))
                    continue
                lo, hi = eff[ak]
                if not (lo - 1e-9 <= float(v) <= hi + 1e-9):
                    slo, shi = rg[ak]
                    why = "the spec range [{:g}, {:g}]".format(slo, shi) if not (slo - 1e-9 <= float(v) <= shi + 1e-9) else \
                        "the cable window [{:g}, {:g}]".format(lo, hi)
                    out.append("record {}{}: {} = {:.2f} deg is outside {}".format(i, where, lab, float(v), why))
    return out


def gate(station, recs, simulation_ok: bool = False) -> List[str]:
    """Header lines of the post gate for a station with a positioner; raises program.PostRefused for a missing cable
    allowance (unless simulation_ok) or any E1 / E2 value outside its range."""
    from .program import PostRefused
    try:                                         # positioner fix 7: an energy_supply that is not true or false is refused
        energy_supply(station.positioner)
    except pz.PositionerRangeError as e:
        raise PostRefused("not posted: " + str(e), place=("station", {"name": "positioner.energy_supply"})) from None
    cab = cable_settings(station.positioner)
    if (cab["missing"] or cab["errors"]) and not simulation_ok:
        raise PostRefused("not posted: the positioner cable allowance is not filled for {} (a measured limit with date or "
                          "no_cable true per axis)".format(", ".join(cab["missing"]) or "an axis"),
                          place=("station", {"name": "positioner.cable"}))
    bad = record_problems(station, recs)
    if bad:
        raise PostRefused("not posted: positioner value outside its range:\n  " + "\n  ".join(bad[:8]))
    s = settings(station)
    return [cab["text"], "positioner {} ({}): {} the energy supply system".format(
        s["desc"]["name"].split(",")[0], "EXAMPLE pose" if (s["pose"] or {"example": True}).get("example", False) else "pose set",
        "with" if s["energy_supply"] else "without")] + ["PLACEHOLDER: " + t for t in PLACEHOLDER_NOTES]


# ---------------------------------------------------------------- per-setup tilt (step 4)
# Counters of the setup chooser (the bandit of plans/PLAN_BANDIT_AUDIT_2026-12-05.md will read them): per call
# {"setup j": {"candidates": [(tilt deg, targets that fail)], "winner": tilt deg}} in LAST, totals in COUNTS.
COUNTS = {"candidates_tried": 0, "setups_chosen": 0}
LAST: dict = {}
TILT_STEP_DEG = 15.0


def tilt_candidates(station, step_deg: float = TILT_STEP_DEG) -> List[float]:
    """Candidate E1 tilts: 0 (when in range) and multiples of `step_deg` inside the spec range cut by the cable window."""
    lo, hi = effective_ranges(station)["a1"]
    k0, k1 = int(math.ceil(lo / step_deg - 1e-9)), int(math.floor(hi / step_deg + 1e-9))
    return [float(k * step_deg) for k in range(k0, k1 + 1)]


def _setup_targets(stock: dict, axis: np.ndarray, tcp: Optional[np.ndarray] = None, n: int = 4,
                   stand_off_mm: float = 30.0) -> List[np.ndarray]:
    """Flange (tool0) poses (4x4, m, part frame) over a grid of the stock box: the tool tip (`tcp`, the cutter tip in the
    flange frame, identity = the flange itself) points into the stone along the setup axis (z = -axis), at the top face and
    the middle height, `stand_off_mm` over the stone."""
    ax = np.asarray(axis, dtype=float)
    ax = ax / np.linalg.norm(ax)
    z = -ax
    x = np.cross([0.0, 1.0, 0.0] if abs(z[1]) < 0.9 else [1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    R = np.column_stack([x, np.cross(z, x), z])
    out = []
    xs = np.linspace(stock["xmin"], stock["xmax"], n)
    ys = np.linspace(stock["ymin"], stock["ymax"], n)
    for zz in (stock["zmax"], 0.5 * (stock["zmin"] + stock["zmax"])):
        for a in xs:
            for b in ys:
                T = np.eye(4)
                T[:3, :3] = R
                T[:3, 3] = (np.array([a, b, zz]) + ax * stand_off_mm) / 1000.0
                out.append(T if tcp is None else T @ np.linalg.inv(tcp))
    return out


def setup_reach_fails(be, station, targets, tilt: float, e2: float) -> int:
    """How many of the part-frame tool poses `targets` have no collision-free arm solution (or a refused pair) at E1 = tilt,
    E2 = e2 on the positioner: the reach score of a candidate tilt (fewer is better)."""
    return sum(0 if solve_target(be, station, T, tilt, e2)["ok"] else 1 for T in targets)


def choose_setup_tilts(station, setups, stock: dict, facing_deg: float = 180.0, be=None, step_deg: float = TILT_STEP_DEG) -> List[float]:
    """E1 tilt per setup (`setups` = [(table deg, tool tilt deg), ...]): the candidate of tilt_candidates with the fewest
    unreachable tool poses over the stock (ties: the smaller |tilt|). Candidates and winner are recorded in LAST / COUNTS.
    E2 of a setup is its table angle wrapped into the A2 range."""
    from .. import statue as S
    from . import planner, program
    from .program import table_angle_in_range
    if be is None:
        pos = {k: v for k, v in station.positioner.items() if k not in ("fixed_tilt_deg", "setup_tilts")}
        be = planner.CellBackend(station.robot, program.CELLS, station.spindle_model(), "", np.eye(4), None, positioner=pos)
        be.set_tool_mode("spindle")                       # the cutter, not the wire bow, is what reaches the stone
        if getattr(station, "end_effector", ""):          # the station's end-effector bodies, as make_backend attaches them
            from lithocam import endeffector
            endeffector.apply_to_backend(be, endeffector.load(station.end_effector))
        # positioner fix 6: the station's body clearances on the scoring cell, as program.expand sets them on the
        # planner's backend before cellscene.prepare (MERGE NOTE: dev/certs moves this into cellscene.prepare)
        from . import stock_guard
        stock_guard.apply_clearance(be, station, 0.0)
        from .. import cellscene
        serr, _ = cellscene.prepare(be, station)          # table, floor, fixtures (on the turn link): they block reach too
        if serr:                                          # a scene error makes every reach score meaningless: refused
            raise ValueError("setup tilts cannot be chosen: the cell scene has errors: " + "; ".join(serr))
    tcp = station.spindle_model().tcp(40.0)            # EXAMPLE 40 mm cutter stickout: the tip in the flange frame
    cands = tilt_candidates(station, step_deg)
    a2lo, a2hi = effective_ranges(station)["a2"]
    out = []
    LAST.clear()
    for j, (tb, tl) in enumerate(setups):
        e2 = table_angle_in_range(float(tb), a2lo, a2hi)
        e2 = float(tb) if e2 is None else e2
        targets = _setup_targets(stock, S.facing_axis(float(tb), float(tl), float(facing_deg)), tcp)
        rows = [(t, setup_reach_fails(be, station, targets, t, e2)) for t in cands]
        best = min(rows, key=lambda r: (r[1], abs(r[0])))
        LAST["setup {}".format(j)] = {"candidates": rows, "winner": best[0], "targets": len(targets), "e2": e2}
        COUNTS["candidates_tried"] += len(rows)
        COUNTS["setups_chosen"] += 1
        out.append(best[0])
    return out


def _ramp(be, station, q, a, b, max_step: float = 5.0):
    """movej records at the safe pose `q` taking (E1, E2) from a to b (deg) in steps of at most max_step deg, each step
    swept through the cell with both axes moving (the robot stays at q). Returns (records, reason or "")."""
    from .. import post
    if abs(b[0] - a[0]) < 1e-9 and abs(b[1] - a[1]) < 1e-9:
        return [], ""
    n = int(max(1, math.ceil(max(abs(b[0] - a[0]), abs(b[1] - a[1])) / max_step)))
    pts = [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1)]
    recs = []
    for k in range(1, len(pts)):
        why = range_problems(station, pts[k][0], pts[k][1])
        if why:
            return recs, "; ".join(why)
        ea = (math.radians(pts[k - 1][0]), math.radians(pts[k - 1][1]))
        eb = (math.radians(pts[k][0]), math.radians(pts[k][1]))
        if be is None:                       # fail closed: a reorientation that cannot be swept is refused, not skipped
            return recs, "no collision backend: the reorientation step E1 {:.1f}->{:.1f}, E2 {:.1f}->{:.1f} deg cannot be checked".format(
                pts[k - 1][0], pts[k][0], pts[k - 1][1], pts[k][1])
        if be.in_collision_swept(q, q, ea, eb):
            return recs, "the reorientation step E1 {:.1f}->{:.1f}, E2 {:.1f}->{:.1f} deg collides (swept, robot at its safe pose)".format(
                pts[k - 1][0], pts[k][0], pts[k - 1][1], pts[k][1])
        recs.append(post.Rec("movej", {"q": [float(v) for v in q], "e1": pts[k][0], "e2": pts[k][1]}))
    return recs, ""


def _join_tcp(station, be_part, tools, recs, robot):
    """Positioner fix 14: (the TCP in the flange frame, metres, of the tool the part before left mounted, reason ""), or
    (None, reason). A wire tool: tool0; the cutter its backend `be_part` holds (cutter_state): Station.tool_tcp of that
    tool; else the TCP of the last posted "tool" record in `recs`; else no tool was mounted: the robot's own."""
    if getattr(be_part, "_tool_mode", None) == "wire":
        return np.eye(4), ""
    st = be_part.cutter_state() if be_part is not None and hasattr(be_part, "cutter_state") else None
    if st is not None:
        tool = tools.get(st[0]) if hasattr(tools, "get") else None
        if tool is None:
            return None, "the cutter {} of the setup before is not in the tool library: its TCP is not known".format(st[0])
        return np.asarray(station.tool_tcp(tool), float), ""
    tr = [r for r in recs if r.kind == "tool" and r.data.get("tcp") is not None]
    if tr:
        return np.asarray(tr[-1].data["tcp"], float), ""
    return np.asarray(robot.tcp_offset, float), ""


def _join_link(be, robot, station, part, qa, qb, pair, tcp=None):
    """Positioner fix 13: the arm move from the last posted pose qa of the part before to the first motion qb of the next
    part, planned and verified by linkplan.plan_link (the checks of every link) on the two-axis backend `be` holding
    the positioner at `pair` (E1, E2 deg, where the reorientation left it). Returns (movej / movel records of the
    link's waypoints after qa, each carrying the pair, reason or ""). Positioner fix 14: `tcp` (flange frame, metres)
    is the TCP of the tool the part before left mounted (_join_tcp): the link is planned on a copy of `robot` holding
    it, so the floor and table guards and the movel poses follow the mounted tool."""
    import copy
    from .. import linkplan, post
    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    if qa.shape == qb.shape and np.array_equal(qa, qb):
        return [], ""
    if be is None or robot is None:
        return [], "no collision backend or robot: the arm move from the part before cannot be checked"
    if tcp is not None:
        robot = copy.copy(robot)
        robot.tcp_offset = np.asarray(tcp, float).copy()
    be.e12 = (math.radians(pair[0]), math.radians(pair[1]))
    scene = linkplan.scene_from_station(station, {"yaw": pair[1]}, part)
    scene.e1_driven = False                              # the positioner holds its pair through the link
    res = linkplan.plan_link(robot, be, qa, qb, scene)
    if not res.ok:
        return [], "the arm move from the part before is refused: {}".format(res.reason or res.failure)
    out = []
    for r in res.records(robot, float(getattr(station, "rapid_speed", 0.0) or 100.0), e1_deg=False):
        out.append(post.Rec(r.kind, dict(r.data, e1=float(pair[0]), e2=float(pair[1]))))
    return out, ""


def _with_cutter(be2, be_part, tools):
    """The reorientation backend holding the cutter (and tool mode) the part's backend `be_part` held when its part ended
    (CellBackend.cutter_state). Returns (backend or None, reason): None with the reason when that cutter cannot be built."""
    if be2 is None:
        return None, ""
    mode = getattr(be_part, "_tool_mode", None)
    if mode in ("wire", "spindle"):
        be2.set_tool_mode(mode)
    st = be_part.cutter_state() if be_part is not None and hasattr(be_part, "cutter_state") else None
    if not hasattr(be2, "set_cutter"):
        return be2, ""
    if st is None:
        be2.set_cutter(None)
        return be2, ""
    tool = tools.get(st[0]) if hasattr(tools, "get") else None
    if tool is None:
        return None, "the cutter {} of the setup before is not in the tool library".format(st[0])
    be2.set_cutter(tool, st[1], st[2], st[3])
    return be2, ""


def expand_per_setup(station, robot, prog, tools, part, expand_fn, q0=None, max_feed_points=4000, progress=None,
                     leftover=None, cancel=None, mode="prove"):
    """Expand a program on a positioner station where each setup chooses its own E1 tilt (positioner["setup_tilts"]: "auto" =
    choose_setup_tilts, or a list of tilts, one per setup). The program is cut at its "setup" steps; each part is expanded
    with the one-axis machinery at ITS tilt (effective_station: statue code unchanged inside a setup), then the parts are joined:
    between two parts the arm is at its safe pose (the last pose of the part before) and E1/E2 move to the next part's tilt
    and table angle as coordinated recorded moves, each step swept through the cell with both axes moving. A reorientation
    that collides is an error. Returns an Expansion (the first part's, with the records, errors, messages and segments of all)."""
    import copy
    import dataclasses
    import hashlib
    from . import planner, program, statue_ops
    pos = dict(station.positioner)
    steps = list(prog.steps)
    ix = [i for i, s in enumerate(steps) if s.kind == "setup"]
    if not ix:
        ix = [0]
    prefix = steps[:ix[0]]
    parts = [steps[a:b] for a, b in zip(ix, ix[1:] + [len(steps)])]
    parts = [(prefix + p) if k else p for k, p in enumerate(parts)]
    rough = next((s for s in steps if s.kind == "statue_rough"), None)
    su = statue_ops.parse_setups(rough.params["setups"]) if rough is not None and rough.params.get("setups") else []
    spec = pos.get("setup_tilts", "auto")
    if spec == "auto":
        if su and station.stock:
            tilts = choose_setup_tilts(station, [(s[0], s[1]) for s in su], station.stock,
                                       float(rough.params.get("facing_deg", 180.0)))
        else:
            t0 = pos.get("tilt_deg", 0.0)
            if not _real(t0):
                raise pz.PositionerRangeError("positioner tilt_deg {!r} is not a finite number of degrees".format(t0))
            tilts = [float(t0)] * len(parts)
    else:
        if not isinstance(spec, (list, tuple)) or not spec or not all(_real(v) for v in spec):
            raise ValueError("positioner setup_tilts {!r}: \"auto\" or a list of finite tilts in degrees, one per "
                             "setup".format(spec))
        tilts = [float(v) for v in spec]
    tilts = (tilts + [tilts[-1]] * len(parts))[:len(parts)]
    from .. import cellscene
    exps, effs, bes, errors = [], [], [], []
    q_prev = None             # positioner fix 13: each part starts where the part before left the arm (its last posted q)
    for k, (p, t) in enumerate(zip(parts, tilts)):
        pk = {a: b for a, b in pos.items() if a != "setup_tilts"}
        pk["tilt_deg"] = t
        st_k = dataclasses.replace(station, positioner=pk)
        try:
            eff = effective_station(st_k)
        except pz.PositionerRangeError as e:
            errors.append("setup part {}: tilt {:g} deg refused: {}".format(k + 1, t, e))
            continue
        be = planner.make_backend(st_k, program.CELLS)
        # the station's table, floor and fixtures (a missing fixture mesh: FixtureMeshMissing), as program.expand does
        # for its backend; idempotent, so the expansion's own call changes nothing
        serr, _ = cellscene.prepare(be, eff)
        errors += [e for e in serr if e not in errors]
        ex = expand_fn(st_k, robot, program.Program(prog.name, p), tools, part, q0 if q_prev is None else q_prev,
                       max_feed_points, progress, be, leftover, cancel, mode)
        exps.append((ex, st_k))
        effs.append(eff)
        bes.append(be)
        mv = [x for x in ex.records if x.kind in MOTIONS and x.data.get("q") is not None]
        if mv:
            q_prev = [float(v) for v in mv[-1].data["q"]]
    if not exps:
        raise ValueError("; ".join(errors))
    from .. import post
    recs, segs, msgs, errs, issues = [], [], [], list(errors), []
    be2, be2_why = None, ""
    try:          # both axes free, the part on the turn link (it swings with the tilt), the station's end-effector and clearance
        be2 = planner.make_backend(station, program.CELLS, two_axis=True)     # a missing part file: PartFileMissing
        if be2 is None:
            be2_why = "tesseract-robotics is not available"
        else:
            be2.set_tool_mode("spindle")
            apply_clearance(be2, station)
            # the full cell scene: table, floor and fixtures, a fixture on the turntable riding on the turn link
            serr, _ = cellscene.prepare(be2, station)
            errs += [e for e in serr if e not in errs]
    except Exception as e:   # noqa: BLE001 - the reason is kept: a reorientation is then refused (_ramp), not skipped
        be2, be2_why = None, "{}: {}".format(type(e).__name__, e)
    last_q, last_a = None, None
    for k, ((ex, st_k), eff) in enumerate(zip(exps, effs)):
        r = records_for_post(eff, ex.records)
        body = [x for x in r if x.kind not in ("start", "end")]
        # every motion kind (movej, movel, movec): a part of circular moves is reoriented and checked like any other
        first = next((x for x in body if x.kind in MOTIONS and x.data.get("e2") is not None), None)
        q1 = next((x for x in body if x.kind in MOTIONS and x.data.get("q") is not None), None)
        if k and last_q is not None and (first is not None or q1 is not None):
            # positioner fix 13: a part of bare "axes": "hold" motions (no E2) is reoriented to its tilt too, E2 held
            if last_a is None:
                errs.append("before setup part {}: the positioner pose the part before left is not known, the "
                            "reorientation and the arm move cannot be checked".format(k + 1))
            else:
                be_r, why_c = _with_cutter(be2, bes[k - 1], tools)      # the tool left in the spindle by the part before
                # the first E2 the part reaches: a movec passes its via point first
                if first is None:
                    e2_0 = last_a[1]
                else:
                    e2_0 = first.data["e2_via"] if first.kind == "movec" and first.data.get("e2_via") is not None \
                        else first.data["e2"]
                to = (float(eff.positioner["fixed_tilt_deg"]), float(e2_0))
                ramp, why = _ramp(be_r, station, last_q, last_a, to)
                recs += ramp
                last_a = to             # positioner fix 14: a part of held motions leaves the positioner where the ramp put it
                note = be2_why or why_c
                if why:
                    errs.append("reorientation before setup part {}: {}{}".format(k + 1, why, " ({})".format(note) if note else ""))
                elif q1 is not None:
                    if q1.kind == "movec":      # positioner fix 14: refused always, also at the arm's last pose
                        join, why = [], "the part's first motion is a circular move (movec) from the arm's last pose: " \
                                        "not planned, refused"
                    else:
                        tcp, why = _join_tcp(station, bes[k - 1], tools, recs, robot)
                        join = []
                        if not why:
                            join, why = _join_link(be_r, robot, eff, part, last_q, q1.data["q"], to, tcp)
                    recs += join
                    if why:
                        errs.append("arm move before setup part {}: {}{}".format(k + 1, why, " ({})".format(note) if note else ""))
        if k == 0 and r and r[0].kind == "start":
            recs.append(r[0])
        recs += body
        mv = [x for x in body if x.kind in MOTIONS and x.data.get("q") is not None]
        if mv:
            last_q = [float(v) for v in mv[-1].data["q"]]          # where the arm stands when the part ends (its safe pose)
        me = [x for x in mv if x.data.get("e2") is not None]
        if me:
            last_a = (float(me[-1].data["e1"]), float(me[-1].data["e2"]))
        segs += list(ex.segments)
        msgs += list(ex.messages)
        errs += [e for e in ex.errors if e not in errs]
        issues += list(ex.typed_issues)
    if r and r[-1].kind == "end":
        recs.append(r[-1])
    msgs.append("positioner setup tilts (E1, deg): {} ({}); candidates tried {}".format(
        ", ".join("{:g}".format(v) for v in tilts), "chosen by reach score" if spec == "auto" else "as stated", COUNTS["candidates_tried"]))
    merged = copy.copy(exps[0][0])
    merged.records, merged.segments, merged.messages, merged.errors, merged.typed_issues = recs, segs, msgs, errs, issues
    merged.key = hashlib.sha256("|".join(e.key for e, _ in exps).encode()).hexdigest()
    merged.stats = dict(merged.stats, setup_tilts=tilts)
    merged.collisions = all(bool(e.collisions) for e, _ in exps)              # a part planned without collision checks counts
    merged.cell_warnings = [w for e, _ in exps for w in (e.cell_warnings or [])]
    return merged
