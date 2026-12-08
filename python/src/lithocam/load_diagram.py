# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Payload diagram, wrist/axis inertia and static torque checks for robots and positioners.

One check path for robot flanges (end effectors, optional tool changers) and positioner faceplates (stone + fixture at
a setup tilt). Every curve and limit carries its maker document and figure reference. Nothing physical is invented:
missing mass or centre of gravity is refused, and when a maker specification states no wrist inertia table (for example
KUKA Spez KR QUANTEC pro V13 p. 46: "The mass inertia must be verified using KUKA Load"), the verdict records that
external check as a warning instead of inventing a limit.

Conventions in the mounting frame (flange tool0 or positioner faceplate):
  z       outward along the flange/faceplate normal (mm); Lz = cog_mm[2]
  x, y    in the flange/faceplate plane (mm); Lxy = hypot(cog_mm[0], cog_mm[1])
  J       3x3 inertia tensor (kg m^2) about the payload's own centre of gravity, in the mounting frame axes
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .realnum import NOT_A_NUMBER, is_real, real_array, real_scalar

GRAVITY = 9.81


@dataclass(frozen=True)
class LoadDiagram:
    id: str
    name: str
    kind: str                                               # "robot" or "positioner"
    source: str
    figure: str
    rated_kg: float
    curves_mm: Mapping[float, Sequence[Tuple[float, float]]] = field(default_factory=dict)
    nominal_cog_mm: Optional[Tuple[float, float]] = None    # (max_lxy_mm, max_lz_mm) when no multi-curve diagram exists
    wrist_offset_mm: float = 0.0                            # flange/faceplate back to wrist centre or tilt axis
    ja5_limit_kgm2: Optional[float] = None                  # wrist axis 5 (or positioner tilt axis) inertia limit
    ja5_down_limit_kgm2: Optional[float] = None
    ja6_limit_kgm2: Optional[float] = None                  # wrist axis 6 (or positioner turn axis) inertia limit
    ja6_down_limit_kgm2: Optional[float] = None
    torque_tilt_nm: Optional[float] = None                  # wrist axis 4/5 or tilt axis static torque limit
    torque_turn_nm: Optional[float] = None                  # wrist axis 6 or turn axis static torque limit
    flange_loads_operation: Optional[Mapping[str, float]] = None   # {"fa_n", "fr_n", "mk_nm", "mg_nm"}
    supplementary_arm_rated_kg: Optional[float] = None
    diagram_nominal_inertia_kgm2: Optional[float] = None
    inertia_note: str = ""
    reading_note: str = ""                                  # how the curves were read off the figure (uncertainty)


@dataclass
class LoadVerdict:
    diagram_id: str
    diagram_name: str
    source: str
    figure: str
    mass_kg: Optional[float]
    lz_mm: Optional[float]
    lxy_mm: Optional[float]
    rated_kg: float
    diagram_allowed_kg: Optional[float]
    bound_kg: Optional[float]
    ja5_kgm2: Optional[float]
    ja6_kgm2: Optional[float]
    static_tilt_torque_nm: Optional[float]
    static_turn_torque_nm: Optional[float]
    required_margin: float
    utilisation: Dict[str, Optional[float]] = field(default_factory=dict)
    worst_utilisation: Optional[float] = None
    min_margin: Optional[float] = None
    refusals: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.refusals

    def to_dict(self) -> Dict[str, object]:
        return {
            "ok": self.ok,
            "diagram_id": self.diagram_id,
            "diagram_name": self.diagram_name,
            "source": self.source,
            "figure": self.figure,
            "mass_kg": None if self.mass_kg is None else round(self.mass_kg, 3),
            "lz_mm": None if self.lz_mm is None else round(self.lz_mm, 2),
            "lxy_mm": None if self.lxy_mm is None else round(self.lxy_mm, 2),
            "rated_kg": self.rated_kg,
            "diagram_allowed_kg": None if self.diagram_allowed_kg is None else round(self.diagram_allowed_kg, 2),
            "bound_kg": None if self.bound_kg is None else round(self.bound_kg, 2),
            "ja5_kgm2": None if self.ja5_kgm2 is None else round(self.ja5_kgm2, 3),
            "ja6_kgm2": None if self.ja6_kgm2 is None else round(self.ja6_kgm2, 3),
            "static_tilt_torque_nm": None if self.static_tilt_torque_nm is None else round(self.static_tilt_torque_nm, 1),
            "static_turn_torque_nm": None if self.static_turn_torque_nm is None else round(self.static_turn_torque_nm, 1),
            "required_margin": self.required_margin,
            "utilisation": {k: (None if v is None else round(v, 4)) for k, v in self.utilisation.items()},
            "worst_utilisation": None if self.worst_utilisation is None else round(self.worst_utilisation, 4),
            "min_margin": None if self.min_margin is None else round(self.min_margin, 4),
            "refusals": list(self.refusals),
            "warnings": list(self.warnings),
        }


# ----------------------------------------------------------------------------- maker diagrams
READING_UNCERTAINTY = 0.05     # the curves are read off the maker's figure by eye: +/-5 % (stated, not subtracted)

# A second, independent reading of KUKA Spez KR QUANTEC pro V13 Fig. 4-16 (2026-12-04, the positioner work): the Lxy
# cap per mass and the Lz edge at Lxy 113 mm. Where the two readings differ the smaller one is used (review R8).
KR120_SECOND_READING = {
    "lxy_cap_mm": {120.0: 335.0, 110.0: 372.0, 100.0: 411.0, 90.0: 455.0, 80.0: 495.0, 70.0: 585.0, 60.0: 680.0},
    "lz_at_lxy": (113.0, {120.0: 348.0, 110.0: 404.0, 100.0: 468.0, 90.0: 550.0}),
}


def smaller_reading(curves_mm, second) -> Dict[float, List[Tuple[float, float]]]:
    """The curves of one reading (each [(0, Lz0), (Lxy_knee, Lz_knee), (Lxy_knee, 0)]) lowered to a second reading
    where it is smaller: the Lxy cap to the smaller cap (the sloped edge cut there), and the sloped edge lowered by
    the difference at the second reading's Lxy where its Lz is smaller there."""
    caps = second.get("lxy_cap_mm", {})
    at, lzs = second.get("lz_at_lxy", (None, {}))
    out = {}
    for m, pts in curves_mm.items():
        (x0, z0), (xk, zk) = (float(pts[0][0]), float(pts[0][1])), (float(pts[1][0]), float(pts[1][1]))
        d = 0.0
        if at is not None and m in lzs:
            mine = float(np.interp(at, [x0, xk], [z0, zk]))
            d = max(0.0, mine - float(lzs[m]))
        cap = min(xk, float(caps.get(m, xk)))
        zc = float(np.interp(cap, [x0, xk], [z0, zk]))
        out[float(m)] = [(x0, z0 - d), (cap, zc - d), (cap, 0.0)]
    return out


DIAGRAMS: Dict[str, LoadDiagram] = {
    "kr120": LoadDiagram(
        id="kr120",
        name="KUKA KR 120 R2500 pro",
        kind="robot",
        source="KUKA Spez KR QUANTEC pro V13 (31.03.2026), pp. 41-48; datasheet 0000-182-735 V12.1 (23.09.2022)",
        figure="Fig. 4-13: Working envelope, wrist-to-flange 215 mm (p. 44); Fig. 4-16: Payload diagram, "
               "KR 120 R2500 pro (p. 46); Fig. 4-18: Flange loads (p. 48)",
        rated_kg=120.0,
        # Constant-mass curves [(Lxy_mm, Lz_mm), ...] digitised from native diagram image on PDF p. 46 (Fig. 4-16);
        # each curve is a horizontal Lxy cap from Lz = 0 to Lz_knee, then a linear slope to Lz(Lxy = 0).
        # The smaller of this reading and KR120_SECOND_READING is used (smaller_reading).
        curves_mm=smaller_reading({
            60.0: [(0.0, 985.1), (680.0, 775.4), (680.0, 0.0)],
            70.0: [(0.0, 814.3), (584.5, 633.6), (584.5, 0.0)],
            80.0: [(0.0, 653.5), (509.9, 494.6), (509.9, 0.0)],
            90.0: [(0.0, 585.7), (454.4, 445.6), (454.4, 0.0)],
            100.0: [(0.0, 505.6), (407.6, 378.9), (407.6, 0.0)],
            110.0: [(0.0, 440.1), (372.2, 324.8), (372.2, 0.0)],
            120.0: [(0.0, 386.6), (340.1, 280.1), (340.1, 0.0)],
        }, KR120_SECOND_READING),
        reading_note="Fig. 4-16 read twice by eye; the smaller reading is used; +/-{:.0f} % reading uncertainty"
                     .format(100 * READING_UNCERTAINTY),
        wrist_offset_mm=215.0,
        flange_loads_operation={"fa_n": 4500.0, "fr_n": 5100.0, "mk_nm": 1800.0, "mg_nm": 1250.0},
        supplementary_arm_rated_kg=50.0,
        inertia_note="Verify mass moment of inertia with KUKA Load; Spez KR QUANTEC pro V13 p. 46 states no wrist "
                     "inertia limit table.",
    ),
    "irb6700": LoadDiagram(
        id="irb6700",
        name="ABB IRB 6700-200/2.60",
        kind="robot",
        source="ABB 3HAC044265-001 Rev Z (Product specification IRB 6700, IRC5), pp. 14, 48, 55, 73, 75, 78, 81",
        figure="Fig. xx1300000333: Load diagram IRB 6700-200/2.60 (p. 55); Fig. xx1400002028: Wrist inertia (p. 73); "
               "Wrist torque table (p. 78)",
        rated_kg=200.0,
        curves_mm={
            90.0: [(0.0, 704.0), (77.0, 699.0), (146.0, 690.0), (215.0, 679.0), (298.0, 652.0), (369.0, 623.0),
                   (412.0, 0.0)],
            110.0: [(0.0, 587.0), (62.0, 586.0), (128.0, 579.0), (187.0, 567.0), (274.0, 539.0), (316.0, 522.0),
                    (353.0, 0.0)],
            130.0: [(0.0, 501.0), (99.0, 493.0), (131.0, 485.0), (197.0, 469.0), (279.0, 443.0), (313.0, 0.0)],
            155.0: [(0.0, 420.0), (96.0, 414.0), (180.0, 394.0), (239.0, 371.0), (274.0, 0.0)],
            180.0: [(0.0, 352.0), (42.0, 352.0), (101.0, 343.0), (170.0, 322.0), (212.0, 310.0), (243.0, 0.0)],
            200.0: [(0.0, 296.0), (42.0, 296.0), (104.0, 285.0), (170.0, 265.0), (188.0, 259.0), (218.0, 0.0)],
            205.0: [(0.0, 242.0), (36.0, 242.0), (106.0, 228.0), (185.0, 203.0), (213.0, 0.0)],
            210.0: [(0.0, 191.0), (30.0, 190.0), (101.0, 176.0), (180.0, 145.0), (209.0, 0.0)],
        },
        wrist_offset_mm=200.0,
        ja5_limit_kgm2=195.0,
        ja5_down_limit_kgm2=215.0,
        ja6_limit_kgm2=145.0,
        ja6_down_limit_kgm2=195.0,
        torque_tilt_nm=981.0,
        torque_turn_nm=429.0,
        supplementary_arm_rated_kg=50.0,
        diagram_nominal_inertia_kgm2=15.0,
    ),
    "irb6700_300_270": LoadDiagram(
        id="irb6700_300_270",
        name="ABB IRB 6700-300/2.70",
        kind="robot",
        source="ABB 3HAC044265-001 Rev Z (Product specification IRB 6700, IRC5), pp. 67, 73, 75, 78",
        figure="Fig. xx1400002044: Load diagram IRB 6700-300/2.70 (p. 67); Wrist inertia and torque (pp. 73, 78)",
        rated_kg=300.0,
        curves_mm={
            150.0: [(0.0, 811.0), (100.0, 808.0), (180.0, 796.0), (350.0, 748.0), (450.0, 706.0), (505.0, 0.0)],
            175.0: [(0.0, 710.0), (70.0, 705.0), (150.0, 693.0), (300.0, 651.0), (400.0, 616.0), (450.0, 0.0)],
            200.0: [(0.0, 624.0), (70.0, 624.0), (160.0, 611.0), (270.0, 574.0), (360.0, 545.0), (405.0, 0.0)],
            230.0: [(0.0, 547.0), (110.0, 540.0), (250.0, 505.0), (320.0, 475.0), (365.0, 0.0)],
            270.0: [(0.0, 459.0), (50.0, 460.0), (120.0, 452.0), (220.0, 425.0), (280.0, 401.0), (320.0, 0.0)],
            290.0: [(0.0, 379.0), (50.0, 376.0), (130.0, 363.0), (260.0, 320.0), (300.0, 0.0)],
            300.0: [(0.0, 299.0), (50.0, 298.0), (100.0, 290.0), (200.0, 253.0), (250.0, 232.0), (290.0, 0.0)],
            310.0: [(0.0, 219.0), (50.0, 216.0), (150.0, 195.0), (240.0, 140.0), (285.0, 0.0)],
        },
        wrist_offset_mm=220.0,
        ja5_limit_kgm2=325.0,
        ja5_down_limit_kgm2=360.0,
        ja6_limit_kgm2=225.0,
        ja6_down_limit_kgm2=320.0,
        torque_tilt_nm=1825.0,
        torque_turn_nm=865.0,
        supplementary_arm_rated_kg=50.0,
        diagram_nominal_inertia_kgm2=15.0,
    ),
}


def get_diagram(robot_or_diagram: Union[str, LoadDiagram]) -> LoadDiagram:
    if isinstance(robot_or_diagram, LoadDiagram):
        return robot_or_diagram
    key = str(robot_or_diagram)
    if key not in DIAGRAMS:
        raise KeyError("no load diagram for '{}'. Known: {}".format(key, ", ".join(sorted(DIAGRAMS))))
    return DIAGRAMS[key]


# ----------------------------------------------------------------------------- curve evaluation and load combination
class LoadOverflow(ValueError):
    """Finite load inputs whose moments or sums overflow a float: refused, never an inf or NaN load."""


def _non_finite(name: str, value, size: Optional[int] = None) -> List[str]:
    """[reason] when `value` (a number, or `size` numbers) is missing, not a number or not finite; else []. The load
    inputs are never filled: a NaN CoG z became Lz 0 and the rated mass (cross-check 3, finding 2). A bool is not a
    number here (True read as 1.0 passed as a 1 kg payload: wiresaw fixes 4, finding 4), and neither is a text ("40.0"
    passed as a 40 kg payload: wiresaw fixes 5, finding 2). Only a real number counts (int, float, a numpy real
    scalar); a bytearray, a 0-d array, a complex or anything else is not a number, and `size` numbers are a flat list,
    tuple or 1-d real array of exactly that length (a 1-element list is not one number: wiresaw fixes 6, finding 3)."""
    if value is None:
        return ["{} needs {} number{} (got None)".format(name, size or 1, "s" if (size or 1) > 1 else "")]
    if size is None:
        _, why = real_scalar(value)
    else:
        _, why = real_array(value, (size,))
        if why == NOT_A_NUMBER:
            if isinstance(value, (list, tuple)) and all(is_real(x) for x in value):
                return ["{} needs {} numbers (got {})".format(name, size, _show(value))]
            return ["{} is not a number: {} numbers in a flat list needed ({})".format(name, size, _show(value))]
    if why == NOT_A_NUMBER:
        return ["{} is not a number ({})".format(name, _show(value))]
    if why:                            # too large for a float (10**400: wiresaw fixes 7, finding 5) or not finite
        return ["{} {} ({})".format(name, why, _show(value))]
    return []


def _show(v, n: int = 60) -> str:
    """repr(v) cut to n characters (10**400 has 401 digits)."""
    r = repr(v)
    return r if len(r) <= n else r[:n] + "..."


def _bad_inertia(name: str, value) -> List[str]:
    """[reason] unless `value` is an inertia tensor (kg m2): 3 rows of 3 real numbers (nested lists or tuples, or a
    (3, 3) int or float array; realnum.real_array), finite, no diagonal moment below 0, symmetric and positive
    semi-definite (the tolerance 1e-9 of the largest entry is rounding, as Station.wire_load). A negative tensor
    subtracted from the wrist inertia and passed (wiresaw fixes 6, finding 2); a flat list of 9 is refused, not
    reshaped (finding 3); 10**400 is too large for a float, never a raw OverflowError (wiresaw fixes 7, finding 5)."""
    rows, why = real_array(value, (3, 3))
    if why == NOT_A_NUMBER:
        return ["{} is not a number: 3 rows of 3 numbers needed ({})".format(name, _show(value))]
    if why:
        return ["{} {}".format(name, why)]
    d = np.diag(rows)
    if np.any(d < 0.0):
        return ["{} has a negative moment on the diagonal ({})".format(name, ", ".join("{:g}".format(v) for v in d))]
    sc = max(1e-12, float(np.max(np.abs(rows))))
    if not np.allclose(rows, rows.T, rtol=0.0, atol=1e-9 * sc):
        return ["{} is not symmetric".format(name)]
    lo = float(np.min(np.linalg.eigvalsh(rows)))
    if not math.isfinite(lo) or lo < -1e-9 * sc:     # a non-finite eigenvalue (entries near 1e308) is no PSD proof
        return ["{} is not positive semi-definite (least eigenvalue {:g} kg m2)".format(name, lo)]
    return []


def _bad_mass(name: str, value) -> List[str]:
    """_non_finite, then [reason] for a negative mass: a mass is never below 0 kg (a changer of -50 kg took 50 kg off
    the payload: wiresaw fixes 4, finding 4), and 0 kg is a mass not filled in, never a value (no body weighs
    nothing; ruling D10)."""
    bad = _non_finite(name, value)
    if not bad:
        m = float(np.asarray(value, dtype=float).reshape(-1)[0])
        if m < 0.0:
            bad = ["{} is negative ({:g} kg)".format(name, m)]
        elif m == 0.0:
            bad = ["{} is not filled (0 kg is no mass)".format(name)]
    return bad


def allowed_lz_mm(pts: Sequence[Tuple[float, float]], lxy_mm: float) -> float:
    """Largest permissible Lz (mm) on one constant-mass curve at radial offset Lxy (mm); 0.0 beyond Lxy_max."""
    ordered = sorted(((float(x), float(z)) for x, z in pts), key=lambda p: (p[0], -p[1]))
    lxy_mm, _ = real_scalar(lxy_mm)    # a bool, a text or 10**400 is no Lxy (wiresaw fixes 8, finding 3)
    if not ordered or lxy_mm is None or lxy_mm < 0.0 or lxy_mm > ordered[-1][0]:
        return 0.0                     # a non-finite Lxy is on no curve (cross-check 3, finding 2)
    # A vertical drop at Lxy_max is represented by two points at the same Lxy: keep the knee height up to Lxy_max.
    if len(ordered) >= 2 and abs(ordered[-1][0] - ordered[-2][0]) < 1e-9:
        if lxy_mm <= ordered[-2][0]:
            xs = [p[0] for p in ordered[:-1]]
            zs = [p[1] for p in ordered[:-1]]
            return float(np.interp(lxy_mm, xs, zs))
        return 0.0
    if abs(lxy_mm - ordered[-1][0]) < 1e-12:
        return float(ordered[-1][1])
    xs = [p[0] for p in ordered]
    zs = [p[1] for p in ordered]
    return float(np.interp(lxy_mm, xs, zs))


def allowed_mass_kg(curves_mm: Mapping[float, Sequence[Tuple[float, float]]], lz_mm: float,
                    lxy_mm: float) -> Optional[float]:
    """Payload capacity (kg) at (Lz, Lxy) in mm: the mass of the heaviest drawn curve whose envelope holds the point
    (between two curves the lighter curve's mass, never interpolated upward: review R8); None outside the lightest,
    and None for a non-finite Lz or Lxy (cross-check 3, finding 2: Lz NaN gave the rated mass) or one that is not a
    real number (realnum: Lz True read as 1 mm, 10**400 raised a raw OverflowError: wiresaw fixes 8, finding 3)."""
    lz_mm, _ = real_scalar(lz_mm)
    lxy_mm, _ = real_scalar(lxy_mm)
    if not curves_mm or lz_mm is None or lxy_mm is None or lz_mm < 0.0 or lxy_mm < 0.0:
        return None
    ms = sorted(float(m) for m in curves_mm)
    zc = [allowed_lz_mm(curves_mm[m], lxy_mm) for m in ms]
    if zc[0] <= 0.0 or lz_mm > zc[0]:
        return None
    # Walk up from the lightest curve and stop at the first curve that does not hold the point. A curve holds it only
    # where it is drawn (Lz edge > 0 at this Lxy) and the point is on or under its edge: past a curve's Lxy cap the
    # edge is 0, so Lz = 0 there is outside it too (cross-check finding 1: Lz = 0 past the cap gave the rated mass).
    held = float(ms[0])
    for m, z in zip(ms[1:], zc[1:]):
        if z <= 0.0 or lz_mm > z:
            break
        held = float(m)
    return held


def cylinder_load(mass_kg: float, diameter_mm: float, height_mm: float,
                  cog_mm: Sequence[float] = (0.0, 0.0, 0.0)) -> Dict[str, object]:
    """Uniform solid cylinder (for an adapter or EXAMPLE tool changer) along the z axis. Its diameter and height are
    finite numbers above 0 mm (a negative size gave the inertia of a positive one: wiresaw fixes 5, finding 2)."""
    bad = _bad_mass("mass_kg", mass_kg) + _non_finite("cog_mm", cog_mm, 3)
    for name, size in (("diameter_mm", diameter_mm), ("height_mm", height_mm)):
        nf = _non_finite(name, size)
        if not nf and float(np.asarray(size, dtype=float).reshape(-1)[0]) <= 0.0:
            nf = ["{} is not above 0 mm ({:g})".format(name, float(np.asarray(size, dtype=float).reshape(-1)[0]))]
        bad += nf
    if bad:
        raise ValueError("cylinder_load: " + "; ".join(bad))
    m = float(mass_kg)
    r_m, h_m = float(diameter_mm) / 2000.0, float(height_mm) / 1000.0
    jxx = m * (3.0 * r_m * r_m + h_m * h_m) / 12.0
    jzz = 0.5 * m * r_m * r_m
    # finite inputs can overflow the moments (1e300 kg, mm, mm gave an inf inertia): refused, never an inf passed on
    # (wiresaw fixes 8, finding 3)
    if not (math.isfinite(jxx) and math.isfinite(jzz)):
        raise LoadOverflow("cylinder_load: the inertia overflows a float (mass {:g} kg, diameter {:g} mm, height {:g} "
                           "mm): not a load".format(m, float(diameter_mm), float(height_mm)))
    return {"mass_kg": m, "cog_mm": [float(v) for v in cog_mm],
            "inertia_kgm2": np.diag([jxx, jxx, jzz]).tolist()}


def combine_loads(parts: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    """Combine rigid sub-loads [{"mass_kg", "cog_mm", "inertia_kgm2" (optional)}] by the parallel-axis theorem."""
    if not parts:
        raise ValueError("combine_loads needs at least one load part")
    bad = []
    for k, p in enumerate(parts):
        bad += _bad_mass("part {} mass_kg".format(k), p.get("mass_kg")) + \
            _non_finite("part {} cog_mm".format(k), p.get("cog_mm"), 3) + \
            (_bad_inertia("part {} inertia_kgm2".format(k), p.get("inertia_kgm2"))
             if p.get("inertia_kgm2") is not None else [])
    if bad:
        raise ValueError("combine_loads: " + "; ".join(bad))
    ms =[float(p["mass_kg"]) for p in parts]
    cs = [np.asarray(p["cog_mm"], dtype=float) for p in parts]
    total = float(sum(ms))
    if total <= 0.0:
        raise ValueError("combined mass must be > 0 kg (got {:g})".format(total))
    all_j = all(p.get("inertia_kgm2") is not None for p in parts)
    J = np.zeros((3, 3), dtype=float)
    try:
        with np.errstate(over="ignore", invalid="ignore"):       # an inf or NaN is refused just below
            cog = sum(m * c for m, c in zip(ms, cs)) / total
            for m, c, p in zip(ms, cs, parts):
                d_m = (c - cog) * 1e-3
                j_own = np.zeros((3, 3), dtype=float) if p.get("inertia_kgm2") is None else \
                    np.asarray(p["inertia_kgm2"], float)
                J += j_own + m * (float(d_m @ d_m) * np.eye(3) - np.outer(d_m, d_m))
        finite = math.isfinite(total) and bool(np.all(np.isfinite(cog))) and bool(np.all(np.isfinite(J)))
    except OverflowError:
        finite = False
    # finite parts can overflow the sum or the moments (two 1e308 kg parts gave inf and NaN): refused, never an inf
    # or NaN load passed on (wiresaw fixes 8, finding 3)
    if not finite:
        raise LoadOverflow("combine_loads: the combined load overflows a float (a mass, CoG or inertia far beyond any "
                           "payload): not a load")
    return {"mass_kg": total, "cog_mm": cog.tolist(),
            "inertia_kgm2": J.tolist() if all_j else None,
            "point_mass_inertia_kgm2": J.tolist(),
            "inertia_complete": all_j}


# ----------------------------------------------------------------------------- verdict
def check_load(robot_or_diagram: Union[str, LoadDiagram], mass_kg: Optional[float],
               cog_mm: Optional[Sequence[float]], inertia_kgm2=None, *, margin: float = 0.0,
               tilt_deg: Optional[float] = None, changer: Optional[Mapping[str, object]] = None,
               changer_shift_mm: float = 0.0) -> LoadVerdict:
    """Check a payload (plus optional changer stack) against a robot or positioner LoadDiagram.

    `margin`: required fractional headroom in [0, 1); margin=0.10 requires every checked ratio <= 0.90.
    `tilt_deg`: for a positioner setup, faceplate tilt from horizontal (0 = faceplate horizontal, 90 = vertical);
                when None (default, and always for 6-axis robot wrists), worst-case gravity orientation is used.
    """
    diag = get_diagram(robot_or_diagram)
    # a bool or a text is no margin (margin=False passed as 0: wiresaw fixes 5, finding 2)
    if _non_finite("margin", margin) or not (0.0 <= float(margin) < 1.0):
        raise ValueError("margin must be a number in [0, 1), got {}".format(_show(margin)))
    cap = 1.0 - float(margin)

    if mass_kg is None or cog_mm is None:
        return LoadVerdict(
            diagram_id=diag.id, diagram_name=diag.name, source=diag.source, figure=diag.figure,
            mass_kg=None, lz_mm=None, lxy_mm=None, rated_kg=diag.rated_kg, diagram_allowed_kg=None, bound_kg=None,
            ja5_kgm2=None, ja6_kgm2=None, static_tilt_torque_nm=None, static_turn_torque_nm=None,
            required_margin=float(margin),
            refusals=["{}: payload mass and centre of gravity are required for the load check".format(diag.name)],
        )
    # every input a finite number, never filled (cross-check 3, finding 2: CoG z NaN passed as Lz 0 at rated mass)
    bad = _bad_mass("payload mass_kg", mass_kg) + _non_finite("payload cog_mm", cog_mm, 3)
    if inertia_kgm2 is not None:
        bad += _bad_inertia("payload inertia_kgm2", inertia_kgm2)
    if tilt_deg is not None:
        bad += _non_finite("tilt_deg", tilt_deg)
    # a tool changer only adds stack height: a negative shift lowered Lz toward more allowed mass, the unsafe side
    # (wiresaw fixes 6, coordinator); checked with or without a changer
    shift_bad = _non_finite("changer_shift_mm", changer_shift_mm)
    if not shift_bad and float(changer_shift_mm) < 0.0:
        shift_bad = ["changer_shift_mm is negative ({:g} mm): a tool changer only adds stack height".format(
            float(changer_shift_mm))]
    bad += shift_bad
    if changer is not None:
        bad += _bad_mass("changer mass_kg", changer.get("mass_kg")) + \
            _non_finite("changer cog_mm", changer.get("cog_mm"), 3)
        if changer.get("inertia_kgm2") is not None:
            bad += _bad_inertia("changer inertia_kgm2", changer.get("inertia_kgm2"))
    if bad:
        return _refused(diag, margin, "the load check needs finite numbers: {}".format("; ".join(bad)))
    # finite inputs can still overflow a float in the moments ((1e300 mm) ** 2 raises OverflowError) or give inf:
    # refused with the reason, never a raw OverflowError and never an inf utilisation passed on (wiresaw fixes 7,
    # finding 5)
    try:
        with np.errstate(over="ignore", invalid="ignore"):          # an inf or NaN is refused just below
            m, lz_mm, lxy_mm, z_m, l_m, ja5, ja6, t_tilt, t_turn, J, inertia_complete = _load_numbers(
                diag, mass_kg, cog_mm, inertia_kgm2, tilt_deg, changer, changer_shift_mm)
    except (OverflowError, LoadOverflow):
        m = None
    if m is None or not (all(math.isfinite(v) for v in (m, lz_mm, lxy_mm, z_m, l_m, ja5, ja6, t_tilt, t_turn)) and
                         np.all(np.isfinite(J))):
        return _refused(diag, margin, "the load numbers overflow a float (a mass, CoG or inertia far beyond any "
                                      "payload): not checked")

    refusals: List[str] = []
    warnings: List[str] = []
    use: Dict[str, Optional[float]] = {"rated": m / diag.rated_kg}

    if m > diag.rated_kg * cap + 1e-9:
        refusals.append("{}: payload {:.2f} kg exceeds {} {:.2f} kg (rated {:.1f} kg{})".format(
            diag.name, m, "margin limit" if margin > 0 else "rated payload", diag.rated_kg * cap, diag.rated_kg,
            ", {:.0f}% margin".format(100 * margin) if margin > 0 else ""))

    # a CoG behind the flange or faceplate: every maker figure here draws Lz from 0 outward (KUKA Fig. 4-16, ABB load
    # diagrams p. 55 and p. 67) and none covers a load behind the mounting face; refused, never read as Lz 0 (wiresaw
    # fixes 10, finding 1)
    behind = lz_mm < 0.0
    if behind:
        refusals.append("{}: CoG Lz {:.1f} mm is behind the {} (Lz below 0 mm): the maker diagram covers Lz from 0 mm "
                        "outward only ({}); the load is not checked".format(
                            diag.name, lz_mm, "flange" if diag.kind == "robot" else "faceplate", diag.figure))
    diag_allow: Optional[float] = None
    bound_kg: Optional[float] = None
    if diag.curves_mm:
        diag_allow = allowed_mass_kg(diag.curves_mm, lz_mm, lxy_mm)
        if diag_allow is None:
            use["diagram"] = None
            if not behind:
                refusals.append("{}: CoG (Lz {:.1f} mm, Lxy {:.1f} mm) lies outside the published payload diagram ({})"
                                .format(diag.name, lz_mm, lxy_mm, diag.figure))
        else:
            bound_kg = min(diag_allow, diag.rated_kg)
            use["diagram"] = m / bound_kg
            if m > bound_kg * cap + 1e-9:
                refusals.append(
                    "{}: payload {:.2f} kg at Lz {:.1f} mm, Lxy {:.1f} mm exceeds {} {:.2f} kg "
                    "(diagram allows {:.1f} kg, rated {:.1f} kg; {})".format(
                        diag.name, m, lz_mm, lxy_mm, "margin limit" if margin > 0 else "diagram limit",
                        bound_kg * cap, diag_allow, diag.rated_kg, diag.figure))
    elif diag.nominal_cog_mm is not None:
        max_lxy, max_lz = (float(v) for v in diag.nominal_cog_mm)
        use["cog_lxy"] = lxy_mm / max_lxy if max_lxy > 0 else None
        use["cog_lz"] = lz_mm / max_lz if max_lz > 0 else None
        if max_lxy > 0 and lxy_mm > max_lxy * cap + 1e-9:
            refusals.append("{}: CoG offset Lxy {:.1f} mm exceeds {} {:.1f} mm (nominal {:.1f} mm)".format(
                diag.name, lxy_mm, "margin limit" if margin > 0 else "limit", max_lxy * cap, max_lxy))
        if max_lz > 0 and lz_mm > max_lz * cap + 1e-9:
            refusals.append("{}: CoG height Lz {:.1f} mm exceeds {} {:.1f} mm (nominal {:.1f} mm)".format(
                diag.name, lz_mm, "margin limit" if margin > 0 else "limit", max_lz * cap, max_lz))

    if diag.ja5_limit_kgm2 is not None:
        use["ja5"] = ja5 / diag.ja5_limit_kgm2
        if ja5 > diag.ja5_limit_kgm2 * cap + 1e-9:
            refusals.append("{}: axis-5/tilt inertia {:.2f} kg m2 exceeds {} {:.2f} kg m2 (limit {:.1f} kg m2)".format(
                diag.name, ja5, "margin limit" if margin > 0 else "limit",
                diag.ja5_limit_kgm2 * cap, diag.ja5_limit_kgm2))
    if diag.ja6_limit_kgm2 is not None:
        use["ja6"] = ja6 / diag.ja6_limit_kgm2
        if ja6 > diag.ja6_limit_kgm2 * cap + 1e-9:
            refusals.append("{}: axis-6/turn inertia {:.2f} kg m2 exceeds {} {:.2f} kg m2 (limit {:.1f} kg m2)".format(
                diag.name, ja6, "margin limit" if margin > 0 else "limit",
                diag.ja6_limit_kgm2 * cap, diag.ja6_limit_kgm2))

    if diag.torque_tilt_nm is not None:
        use["torque_tilt"] = t_tilt / diag.torque_tilt_nm
        if t_tilt > diag.torque_tilt_nm * cap + 1e-9:
            refusals.append("{}: static tilt/wrist torque {:.1f} Nm exceeds {} {:.1f} Nm (limit {:.1f} Nm)".format(
                diag.name, t_tilt, "margin limit" if margin > 0 else "limit",
                diag.torque_tilt_nm * cap, diag.torque_tilt_nm))
    if diag.torque_turn_nm is not None:
        use["torque_turn"] = t_turn / diag.torque_turn_nm
        if t_turn > diag.torque_turn_nm * cap + 1e-9:
            refusals.append("{}: static turn/axis-6 torque {:.1f} Nm exceeds {} {:.1f} Nm (limit {:.1f} Nm)".format(
                diag.name, t_turn, "margin limit" if margin > 0 else "limit",
                diag.torque_turn_nm * cap, diag.torque_turn_nm))

    if diag.flange_loads_operation:
        fl = diag.flange_loads_operation
        w_n = m * GRAVITY
        mk_static = w_n * float(math.hypot(z_m, l_m))
        mg_static = w_n * l_m
        if fl.get("fa_n"):
            use["flange_fa_static"] = w_n / float(fl["fa_n"])
        if fl.get("fr_n"):
            use["flange_fr_static"] = w_n / float(fl["fr_n"])
        if fl.get("mk_nm"):
            use["flange_mk_static"] = mk_static / float(fl["mk_nm"])
            if mk_static > float(fl["mk_nm"]) * cap + 1e-9:
                refusals.append("{}: static flange tilting moment {:.1f} Nm exceeds operational M(k) {} {:.1f} Nm"
                                .format(diag.name, mk_static, "margin limit" if margin > 0 else "limit",
                                        float(fl["mk_nm"]) * cap))
        if fl.get("mg_nm"):
            use["flange_mg_static"] = mg_static / float(fl["mg_nm"])
            if mg_static > float(fl["mg_nm"]) * cap + 1e-9:
                refusals.append("{}: static flange torque {:.1f} Nm exceeds operational M(g) {} {:.1f} Nm"
                                .format(diag.name, mg_static, "margin limit" if margin > 0 else "limit",
                                        float(fl["mg_nm"]) * cap))

    if not inertia_complete:
        warnings.append("Payload self-inertia about its CoG is not stated: Ja5/Ja6 reflect point-mass transfer terms "
                        "only.")
    elif diag.diagram_nominal_inertia_kgm2 is not None:
        j_max = float(max(J[0, 0], J[1, 1], J[2, 2]))
        if j_max > diag.diagram_nominal_inertia_kgm2:
            warnings.append(
                "Self-inertia max(Jx, Jy, Jz) = {:.2f} kg m2 exceeds the load diagram's nominal {:.1f} kg m2 "
                "(checked separately against Ja5/Ja6 limits where published).".format(
                    j_max, diag.diagram_nominal_inertia_kgm2))
    if diag.inertia_note:
        warnings.append(diag.inertia_note)
    if diag.curves_mm:
        warnings.append("Load diagram curves are read off the maker's figure by eye: +/-{:.0f} % reading uncertainty "
                        "(not subtracted; a margin under {:.0f} % lies within it){}.".format(
                            100 * READING_UNCERTAINTY, 100 * READING_UNCERTAINTY,
                            " (" + diag.reading_note + ")" if diag.reading_note else ""))

    finite = [v for v in use.values() if v is not None]
    worst = None if behind or (diag.curves_mm and diag_allow is None) or not finite else float(max(finite))
    min_margin = None if worst is None else 1.0 - worst
    return LoadVerdict(
        diagram_id=diag.id, diagram_name=diag.name, source=diag.source, figure=diag.figure,
        mass_kg=m, lz_mm=lz_mm, lxy_mm=lxy_mm, rated_kg=diag.rated_kg, diagram_allowed_kg=diag_allow,
        bound_kg=bound_kg, ja5_kgm2=ja5, ja6_kgm2=ja6, static_tilt_torque_nm=t_tilt, static_turn_torque_nm=t_turn,
        required_margin=float(margin), utilisation=use, worst_utilisation=worst, min_margin=min_margin,
        refusals=refusals, warnings=warnings,
    )


def _refused(diag: LoadDiagram, margin, reason: str) -> LoadVerdict:
    """A verdict that checked nothing: one refusal, every number None."""
    return LoadVerdict(
        diagram_id=diag.id, diagram_name=diag.name, source=diag.source, figure=diag.figure,
        mass_kg=None, lz_mm=None, lxy_mm=None, rated_kg=diag.rated_kg, diagram_allowed_kg=None, bound_kg=None,
        ja5_kgm2=None, ja6_kgm2=None, static_tilt_torque_nm=None, static_turn_torque_nm=None,
        required_margin=float(margin), refusals=["{}: {}".format(diag.name, reason)])


def _load_numbers(diag, mass_kg, cog_mm, inertia_kgm2, tilt_deg, changer, changer_shift_mm):
    """(mass, Lz, Lxy, CoG z m, Lxy m, Ja5, Ja6, tilt torque, turn torque, J, inertia complete) of checked inputs;
    OverflowError when
    a moment is too large for a float."""
    c_vec = [float(v) for v in cog_mm]
    inertia_complete = inertia_kgm2 is not None
    if changer is not None:
        shifted = {"mass_kg": float(mass_kg),
                   "cog_mm": [c_vec[0], c_vec[1], c_vec[2] + float(changer_shift_mm)],
                   "inertia_kgm2": inertia_kgm2}
        comb = combine_loads([shifted, changer])
        m = float(comb["mass_kg"])
        c_vec = [float(v) for v in comb["cog_mm"]]
        J = np.asarray(comb["inertia_kgm2"] if comb["inertia_complete"] else comb["point_mass_inertia_kgm2"], float)
        inertia_complete = bool(comb["inertia_complete"])
    else:
        m = float(mass_kg)
        J = np.zeros((3, 3), dtype=float) if inertia_kgm2 is None else np.asarray(inertia_kgm2, dtype=float)

    # never clamped: a CoG behind the mounting face (Lz < 0) is outside every diagram and check_load refuses it (a
    # clamp to 0 gave the full rated mass at Lz -1500 mm: wiresaw fixes 10, finding 1)
    lz_mm = float(c_vec[2])
    lxy_mm = float(math.hypot(c_vec[0], c_vec[1]))
    z_m, l_m, w_m = float(c_vec[2]) * 1e-3, lxy_mm * 1e-3, float(diag.wrist_offset_mm) * 1e-3

    ja5 = m * ((z_m + w_m) ** 2 + l_m ** 2) + float(max(J[0, 0], J[1, 1]))
    ja6 = m * (l_m ** 2) + float(J[2, 2])

    if diag.kind == "positioner" and tilt_deg is not None:
        s_t = abs(math.sin(math.radians(float(tilt_deg))))
        c_t = abs(math.cos(math.radians(float(tilt_deg))))
        # Worst rotation about the faceplate turn axis at the given tilt angle:
        t_tilt = m * GRAVITY * ((z_m + w_m) * s_t + l_m * c_t)
        t_turn = m * GRAVITY * l_m * s_t
    else:
        t_tilt = m * GRAVITY * float(math.hypot(z_m + w_m, l_m))
        t_turn = m * GRAVITY * l_m

    return m, lz_mm, lxy_mm, z_m, l_m, ja5, ja6, t_tilt, t_turn, J, inertia_complete


def check_end_effector(ee, robot_or_diagram: Union[str, LoadDiagram], *, margin: float = 0.0,
                       changer: Optional[Mapping[str, object]] = None,
                       changer_shift_mm: float = 0.0) -> LoadVerdict:
    """Check an EndEffector's stated/derived mass, CoG and optional 3x3 inertia against a robot LoadDiagram."""
    mp = ee.mass_properties()
    return check_load(robot_or_diagram, mp.get("mass"), mp.get("cog"), mp.get("inertia_kgm2"),
                      margin=margin, changer=changer, changer_shift_mm=changer_shift_mm)
