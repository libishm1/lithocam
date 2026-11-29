# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
# Sources: Frahan.StonePack.Core/Discontinuity/OrientationMath.cs and KinematicAnalysis.cs, with the dip-direction fix.
"""Geological orientation of a plane: dip, dip direction, strike, pole; Markland / Hoek-Bray / Goodman-Bray screen.

Frame: x = east, y = north, z = up. Azimuths are clockwise from north in [0, 360). Angles in degrees.

Convention (ISRM; Priest 1993, Discontinuity Analysis for Rock Engineering, ch. 2):
  dip            angle between the plane and the horizontal, 0..90.
  dip direction  azimuth of the steepest DOWNWARD line in the plane (the direction the plane dips toward).
  pole           the normal that points DOWN (lower hemisphere). Its trend is dip direction + 180, its plunge 90 - dip.
  strike         dip direction - 90 (right-hand rule).

The 180 degree fix. Frahan v0.1.0-0.1.2 folded the normal to the lower hemisphere and returned atan2(nx, ny) of that
downward normal as the dip direction. That is the POLE TREND, 180 deg off the dip direction: a plane dipping 30 deg
toward east (z = -tan30 x) has the upward normal (0.5, 0, 0.866), the lower-hemisphere pole (-0.5, 0, -0.866), and
atan2(-0.5, 0) = 270, while its dip direction is 090. The steepest-descent vector of a plane with upward normal u is
-(grad z) = (ux, uy) / uz in plan, so the dip direction is atan2(ux, uy) of the UPWARD normal, equivalently
atan2(-nx, -ny) of the downward pole. normal_from_dip_dipdir is the exact inverse; intersection() builds its normals
from it, so the wedge trend is right for dip directions measured in the field.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

_EPS = 1e-12


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float).reshape(3)
    n = float(np.linalg.norm(v))
    if n < 1e-300:
        raise ValueError("zero vector has no orientation")
    return v / n


def lower_hemisphere(n) -> np.ndarray:
    """Fold a normal to the lower hemisphere (nz <= 0). Vertical planes (nz = 0): tie broken by x, then y, so n and -n
    map to the same pole (port of OrientationMath.LowerHemisphere)."""
    n = _unit(n)
    if n[2] > _EPS:
        return -n
    if abs(n[2]) <= _EPS and (n[0] < -_EPS or (abs(n[0]) <= _EPS and n[1] < 0)):
        return -n
    return n


def dip_dipdir(normal) -> Tuple[float, float]:
    """(dip in [0, 90], dip direction in [0, 360)) of the plane with this normal (either sign). Horizontal: (0, 0).

    Fixed convention: dip direction = azimuth of the horizontal part of the UPWARD normal = pole trend + 180."""
    p = lower_hemisphere(normal)
    dip = math.degrees(math.acos(min(1.0, abs(p[2]))))
    if abs(p[0]) < _EPS and abs(p[1]) < _EPS:
        return dip, 0.0
    dd = (math.degrees(math.atan2(-p[0], -p[1])) + 360.0) % 360.0
    if dd >= 360.0 - 1e-9:
        dd = 0.0
    return dip, dd


def strike(dipdir_deg: float) -> float:
    """Right-hand-rule strike = dip direction - 90."""
    return (dipdir_deg - 90.0 + 360.0) % 360.0


def pole_trend_plunge(normal) -> Tuple[float, float]:
    """(trend, plunge) of the downward pole: trend = dip direction + 180, plunge = 90 - dip."""
    dip, dd = dip_dipdir(normal)
    return (dd + 180.0) % 360.0, 90.0 - dip


def normal_from_dip_dipdir(dip_deg: float, dipdir_deg: float) -> np.ndarray:
    """Unit lower-hemisphere pole of the plane with this dip and dip direction (exact inverse of dip_dipdir).

    The upward normal is (sin d sin a, sin d cos a, cos d): its horizontal part points down the dip. The pole is its
    negative."""
    d, a = math.radians(dip_deg), math.radians(dipdir_deg)
    s = math.sin(d)
    return lower_hemisphere((-s * math.sin(a), -s * math.cos(a), -math.cos(d)))


def dip_vector(dip_deg: float, dipdir_deg: float) -> np.ndarray:
    """Unit vector down the dip line (horizontal part toward the dip direction, z <= 0)."""
    d, a = math.radians(dip_deg), math.radians(dipdir_deg)
    return np.array([math.cos(d) * math.sin(a), math.cos(d) * math.cos(a), -math.sin(d)])


def axial_angle_deg(a, b) -> float:
    """Acute angle between two orientations treated as axes (n and -n are the same plane)."""
    a, b = _unit(a), _unit(b)
    return math.degrees(math.acos(min(1.0, abs(float(a @ b)))))


# ------------------------------------------------------------------ kinematic screen (port of KinematicAnalysis.cs)
def az_diff(a: float, b: float) -> float:
    """Signed azimuth difference a - b folded to (-180, 180]."""
    return ((a - b) % 360.0 + 540.0) % 360.0 - 180.0


def apparent_dip(face_dip: float, face_dipdir: float, azimuth: float) -> float:
    """Apparent dip of a face along an azimuth; 0 when the face does not daylight that way (|d| >= 90)."""
    d = az_diff(azimuth, face_dipdir)
    if abs(d) >= 90.0:
        return 0.0
    return math.degrees(math.atan(math.tan(math.radians(face_dip)) * math.cos(math.radians(d))))


def intersection(dip_a: float, dd_a: float, dip_b: float, dd_b: float) -> Tuple[float, float]:
    """(plunge, trend) of the line of intersection of two planes, pointed down. Parallel planes: (0, 0). A horizontal
    line has two trends; it is reported in [0, 180)."""
    na = normal_from_dip_dipdir(dip_a, dd_a)
    nb = normal_from_dip_dipdir(dip_b, dd_b)
    L = np.cross(na, nb)
    s = float(L @ L)
    if s < 1e-18:
        return 0.0, 0.0
    L /= math.sqrt(s)
    if L[2] > 0:
        L = -L
    horiz = math.hypot(L[0], L[1])
    plunge = math.degrees(math.atan2(-L[2], horiz))
    trend = (math.degrees(math.atan2(L[0], L[1])) + 360.0) % 360.0
    if plunge < 1e-9 and trend >= 180.0:
        trend -= 180.0
    return plunge, trend


def kinematic_screen(set_dip: Sequence[float], set_dipdir: Sequence[float], face_dip: float, face_dipdir: float,
                     friction_deg: float, lateral_limit_deg: float = 20.0) -> Dict[str, object]:
    """Markland (1972) planar sliding, Hoek and Bray (1981) wedge sliding, Goodman and Bray (1976) flexural toppling
    for every set (and set pair) against one cut face. friction_deg is the joint friction angle and has no default:
    it is a property of the joints in hand. Returns {"planar", "wedge", "toppling": [hit dicts], "feasible": count}."""
    if friction_deg is None:
        raise ValueError("friction_deg is required (joint friction angle of the stone in hand)")
    n = min(len(set_dip), len(set_dipdir))
    out: Dict[str, object] = {"planar": [], "wedge": [], "toppling": [], "face": (face_dip, face_dipdir),
                              "friction_deg": friction_deg, "lateral_limit_deg": lateral_limit_deg}
    for i in range(n):
        dp, dd = float(set_dip[i]), float(set_dipdir[i])
        app = apparent_dip(face_dip, face_dipdir, dd)
        dir_ok = abs(az_diff(dd, face_dipdir)) <= lateral_limit_deg
        day = dir_ok and app > 0 and dp < app
        fr = dp > friction_deg
        out["planar"].append({"set": i, "dip": dp, "dipdir": dd, "daylights": day, "exceeds_friction": fr,
                              "direction_ok": dir_ok, "feasible": day and fr})
        top_dir = abs(abs(az_diff(dd, face_dipdir)) - 180.0) <= lateral_limit_deg
        slip = (90.0 - dp) <= (face_dip - friction_deg)
        out["toppling"].append({"set": i, "dip": dp, "dipdir": dd, "into_face": top_dir, "slip": slip,
                                "feasible": top_dir and slip})
    for i in range(n):
        for j in range(i + 1, n):
            pl, tr = intersection(set_dip[i], set_dipdir[i], set_dip[j], set_dipdir[j])
            app = apparent_dip(face_dip, face_dipdir, tr)
            day = app > 0 and pl < app
            fr = pl > friction_deg
            out["wedge"].append({"sets": (i, j), "plunge": pl, "trend": tr, "daylights": day,
                                 "exceeds_friction": fr, "feasible": day and fr})
    out["feasible"] = sum(1 for k in ("planar", "wedge", "toppling") for h in out[k] if h["feasible"])
    return out


__all__: List[str] = ["lower_hemisphere", "dip_dipdir", "strike", "pole_trend_plunge", "normal_from_dip_dipdir",
                      "dip_vector", "axial_angle_deg", "az_diff", "apparent_dip", "intersection", "kinematic_screen"]
