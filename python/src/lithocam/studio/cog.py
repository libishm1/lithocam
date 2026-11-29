# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Centre of gravity and inertia of the tool the robot carries (H2, ruling 2026-11-16).

The mounted bodies are cylinders in the flange frame: the spindle's plate, body and nose (Spindle.solids), an
extension holder and the cutter's shank and flutes. The centre of gravity is the mass-weighted centroid of the bodies.
Which mass each body has comes from the data, never invented:

  per-body masses    every body has its own mass (Spindle.body_masses_kg, the tool library columns holder_mass_kg and
                     mass_kg for the cutter): the centroid of those masses, and an inertia estimate (solid cylinders,
                     parallel axis theorem).
  volume share       a body has no mass of its own: the spindle's stated total (Spindle.mass_kg) less the masses given
                     is spread over the bodies without one by cylinder volume (uniform density). The text says so.
  stated             the spindle preset states its own centre of gravity (Spindle.cog_mm).
  placeholder        the geometry is not enough (a side-mounted spindle without body sizes, or masses that do not add
                     up): a point on the tool axis at half the stack length from the flange, marked PLACEHOLDER. The
                     post needs an acknowledgement for it.

Inertia is posted only for per-body masses. Else it stays the controller-neutral default (a point mass, which the
post marks). The cutter and holder enter the mass only when they have a mass of their own; the text lists what was
left out.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import spindles

SPINDLE_BODIES = ("plate", "column", "body", "nose")
CASES = ("per-body masses", "volume share", "stated", "placeholder")


def tool_mass_columns(path: str) -> Dict[str, Dict[str, float]]:
    """{tool id: {"mass_kg": cutter mass, "holder_mass_kg": holder mass}} from the optional columns of the station's
    tool library CSV (the core reader ignores them). Empty cells and missing columns give nothing."""
    out: Dict[str, Dict[str, float]] = {}
    if not path or not Path(path).is_file():
        return out
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.lstrip().startswith("#")]
    for r in csv.DictReader(lines):
        tid = str(r.get("id") or "").strip()
        if not tid:
            continue
        for k in ("mass_kg", "holder_mass_kg"):
            try:
                v = float(str(r.get(k) or "").strip())
            except ValueError:
                continue
            if v > 0:
                out.setdefault(tid, {})[k] = v
    return out


def _volume(d: float, ln: float) -> float:
    return math.pi / 4.0 * d * d * ln


def _centroid(F: np.ndarray, ln: float) -> np.ndarray:
    return F[:3, 3] + F[:3, 2] * ln / 2.0


def cylinder_inertia(m: float, d_mm: float, ln_mm: float, axis: np.ndarray) -> np.ndarray:
    """Inertia tensor (kg m2) of a solid cylinder about its centre, in the frame where `axis` is its unit axis."""
    r, L = d_mm / 2000.0, ln_mm / 1000.0
    ia, it = m * r * r / 2.0, m * (3 * r * r + L * L) / 12.0
    a = np.asarray(axis, float).reshape(3, 1)
    return it * (np.eye(3) - a @ a.T) + ia * (a @ a.T)


def combine(bodies: Sequence[Tuple[str, float, float, np.ndarray, float]]) -> Tuple[float, np.ndarray, np.ndarray]:
    """(mass kg, centre of gravity mm, inertia tensor kg m2 about it, in the frame of the bodies) of cylinders
    (name, diameter mm, length mm, base frame in mm, mass kg). The cylinder runs from its base along its z."""
    M = sum(b[4] for b in bodies)
    cs = [_centroid(b[3], b[2]) for b in bodies]
    cog = sum(b[4] * c for b, c in zip(bodies, cs)) / M
    J = np.zeros((3, 3))
    for b, c in zip(bodies, cs):
        d = (c - cog) / 1000.0
        J += cylinder_inertia(b[4], b[1], b[2], b[3][:3, 2]) + b[4] * (float(d @ d) * np.eye(3) - np.outer(d, d))
    return M, cog, J


def _fmt(c) -> str:
    return "({:.1f}, {:.1f}, {:.1f}) mm".format(*[float(v) for v in c])


def placeholder_cog(tcp: np.ndarray) -> np.ndarray:
    """On the tool axis, half the stack length from the flange: the stack runs from the flange origin to the TCP
    (4x4, metres), its length is that distance, and the point lies on the tool axis (the TCP z axis) that far back
    from the TCP. For a coaxial stack that is the point (0, 0, TCP z / 2) on the flange axis."""
    T = np.asarray(tcp, float)
    p = T[:3, 3] * 1000.0
    return p - T[:3, 2] * float(np.linalg.norm(p)) / 2.0


def tool_payload(sp: "spindles.Spindle", tool, stickout_mm: float, ext_mm: float = 0.0, tcp=None,
                 cutter_mass: Optional[float] = None, holder_mass: Optional[float] = None) -> Dict[str, object]:
    """The load of one tool for its tool record: {"mass": None} when the mass is not known, else mass (kg), cog (mm
    in the flange frame), inertia (kg m2 or None), cog_case (one of CASES), cog_text, inertia_text. `tcp`: the tool's
    TCP in the flange frame (4x4, metres), for the placeholder; default the spindle's own. Odd geometry falls back to
    the placeholder, never to an error."""
    total = float(sp.mass_kg) if sp.mass_kg and sp.mass_kg > 0 else None
    given = {k: float(v) for k, v in (getattr(sp, "body_masses_kg", None) or {}).items() if v and float(v) > 0}
    extra_m = sum(float(m) for m in (holder_mass, cutter_mass) if m)
    if tcp is None:
        tcp = sp.tcp(stickout_mm + ext_mm)
    cut = []                     # from the collet face: the holder, then the cutter (shank, flutes) after it
    if ext_mm > 0:
        cut.append(("holder", float(sp.nose_diameter or sp.body_diameter), 0.0, float(ext_mm)))
    cut += [(n, d, z0 + float(ext_mm), ln) for n, d, z0, ln in spindles.cutter_parts(tool, stickout_mm)]
    try:
        solids = sp.solids(cut)
    except Exception:   # noqa: BLE001
        solids = []
    spb = [s for s in solids if s[0] in SPINDLE_BODIES]
    stated = getattr(sp, "cog_mm", None)
    covered = bool(spb) and all(s[0] in given for s in spb)
    if total is None and not covered and not (stated is not None and given):
        return {"mass": None}

    def placeholder(why: str) -> Dict[str, object]:
        m = (total or sum(given.values()) or 0.0) + extra_m
        if m <= 0:
            return {"mass": None}
        c = placeholder_cog(tcp)
        return {"mass": float(m), "cog": [float(v) for v in c], "inertia": None, "cog_case": "placeholder",
                "cog_text": "{}: estimate on the tool axis at half the stack length from the flange, {}".format(
                    why, _fmt(c)), "inertia_text": ""}

    notes: List[str] = []
    vol_notes: List[str] = []
    used_volume = False
    if stated is not None:
        F = np.eye(4)
        F[:3, 3] = [float(v) for v in stated]
        pts = [("spindle", 0.0, 0.0, F, total if total is not None else sum(given.values()))]
    else:
        if not spb:
            return placeholder("the spindle's body sizes are not known")
        pts = []
        short = [s for s in spb if s[0] not in given]
        if short:
            if total is None:
                return placeholder("the mass of {} is not stated".format(", ".join(s[0] for s in short)))
            rem = total - sum(given.get(s[0], 0.0) for s in spb)
            if rem <= 0:
                return placeholder("the per-body masses leave nothing of the stated total {:g} kg".format(total))
            vols = {s[0]: _volume(s[1], s[2]) for s in short}
            vt = sum(vols.values())
            used_volume = True
            vol_notes.append("the stated mass {:g} kg {}shared over {} by cylinder volume".format(
                total, "less the given body masses " if given else "", ", ".join(vols)))
            for s in spb:
                pts.append((s[0], s[1], s[2], s[3], given[s[0]] if s[0] in given else rem * vols[s[0]] / vt))
        else:
            for s in spb:
                pts.append((s[0], s[1], s[2], s[3], given[s[0]]))
            have = sum(given[s[0]] for s in spb)
            if total is not None and abs(have - total) > 0.01 * total:
                notes.append("the per-body masses add to {:.3f} kg, not the stated {:g} kg: the per-body masses are "
                             "used".format(have, total))
    left_out = []
    h = next((x for x in solids if x[0] == "holder"), None)
    if h is not None and holder_mass:
        pts.append(("holder", h[1], h[2], h[3], float(holder_mass)))
    elif h is not None:
        left_out.append("holder")
    cs = [x for x in solids if x[0] in ("shank", "flutes")]
    if cs and cutter_mass:
        vols = [_volume(x[1], x[2]) for x in cs]
        if len(cs) > 1:
            used_volume = True
            vol_notes.append("the cutter mass split between shank and flutes by cylinder volume")
        for x, v in zip(cs, vols):
            pts.append((x[0], x[1], x[2], x[3], float(cutter_mass) * v / sum(vols)))
    elif cs:
        left_out.append("cutter")
    M, cog, J = combine(pts)
    if stated is not None:
        case = "stated"
        text = "the spindle preset states its centre of gravity {}".format(_fmt(stated))
        if len(pts) > 1:
            text += "; combined with {}: {}".format(", ".join(p[0] for p in pts[1:]), _fmt(cog))
    elif used_volume:
        case = "volume share"
        text = "computed by volume share, uniform density: {}: {}".format("; ".join(vol_notes), _fmt(cog))
        own = ["{} {:.3g} kg".format(p[0], p[4]) for p in pts if p[0] in given or p[0] == "holder"]
        if own:
            text += "; given masses: " + ", ".join(own)
    else:
        case = "per-body masses"
        text = "computed from per-body masses ({}): {}".format(
            ", ".join("{} {:.3g} kg".format(p[0], p[4]) for p in pts), _fmt(cog))
    if left_out:
        text += "; {} not in the load (no mass stated)".format(" and ".join(left_out))
    text += "".join("; " + n for n in notes)
    inertia, itext = None, ""
    if case == "per-body masses":
        d = np.diag(J)
        off = float(np.max(np.abs(J - np.diag(d))))
        inertia = [float(v) for v in d]
        itext = "cylinder estimate about the centre of gravity in the flange axes, Ix {:.4g} Iy {:.4g} Iz {:.4g} " \
                "kg m2{}".format(*inertia, "; products of inertia up to {:.2g} kg m2 not posted".format(off)
                                 if off > 1e-9 else "")
    return {"mass": float(M), "cog": [float(v) for v in cog], "inertia": inertia, "cog_case": case,
            "cog_text": text, "inertia_text": itext}
