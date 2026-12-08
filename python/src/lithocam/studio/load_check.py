"""Studio load checks: the positioner's stone or part against its load diagram, and the robot's end effector against the
robot's payload diagram (lithocam.loaddiagram). No Qt.

Station.positioner = {"model": "KP2-HV2600 HW", "pose": {"xyz_mm", "yaw_deg", "example"} | None, "driven": "e1e2",
                      "load": {"density_kg_m3", "fixture_mass_kg", "fixture_thickness_mm", "tilt_deg"}}
The part's mesh frame has its origin at the faceplate centre and z along the plate normal; the stone's lowest point rests
on a fixture of `fixture_thickness_mm` (so its CoG height above the faceplate is fixture + (cog z - lowest z)). Density,
fixture mass and fixture thickness have no default: a missing one is reported (status "not filled", the studio shows red).
The tilt is the setup's E1 (None = worst case for the torque checks and the range is "not checked").
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .. import loaddiagram as ld
from .. import positioner as pz

LOAD_KEYS = ("density_kg_m3", "fixture_mass_kg", "fixture_thickness_mm", "tilt_deg")


def positioner_problems(station) -> Tuple[List[str], List[str]]:
    """(errors, warnings) of the station's positioner entry: known model, driven mode, the EXAMPLE pose."""
    pos = getattr(station, "positioner", None)
    if not pos:
        return [], []
    errs, warns = [], []
    try:
        pz.load(pos.get("model", ""))
    except KeyError as e:
        errs.append("positioner: " + str(e.args[0]))
        return errs, warns
    if str(pos.get("driven", "e1e2")) != "e1e2":
        errs.append("positioner driven '{}' is not 'e1e2'".format(pos.get("driven")))
    if getattr(station, "turntable", None) and not station.turntable.get("positioner_derived"):
        errs.append("the station has both a turntable and a positioner: use one")
    pose = pos.get("pose")
    if pose is None or pose.get("example", False):
        warns.append("WARNING: the positioner pose is an EXAMPLE, not measured: set the cell's pose before any real use")
    if not isinstance(pos.get("energy_supply", True), bool):
        errs.append("positioner.energy_supply must be true or false")
    from . import positioner_plan as _pp
    cab = _pp.cable_settings(pos)
    errs += cab["errors"]
    if cab["missing"]:
        warns.append("WARNING: the positioner cable allowance is not filled for {} (measured limit with date, or no_cable): "
                     "posting is refused".format(", ".join(cab["missing"])))
    bad = sorted(set(pos.get("load") or {}) - set(LOAD_KEYS))
    if bad:
        errs.append("positioner.load: unknown key(s) {}".format(bad))
    return errs, warns


def _part_mesh(station):
    path = str(getattr(station, "part_path", "") or "")
    if not path.lower().endswith((".stl", ".obj")):
        return None
    from ..endeffector import read_mesh
    return read_mesh(path)


def positioner_load(station, mesh=None) -> Optional[ld.LoadResult]:
    """The load check of the station's positioner (None without one). `mesh` = (V mm, F) overrides the part file."""
    pos = getattr(station, "positioner", None)
    if not pos:
        return None
    desc = pz.load(pos["model"])
    spec = ld.spec_for(desc["load"]["model"])
    L = dict(pos.get("load") or {})
    missing = [k for k, lab in (("density_kg_m3", "stone density"), ("fixture_mass_kg", "fixture mass"),
                                ("fixture_thickness_mm", "fixture thickness")) if L.get(k) is None]
    for k, lab, unit, above in (("density_kg_m3", "stone density", "kg/m3", True), ("fixture_mass_kg", "fixture mass", "kg", False),
                                ("fixture_thickness_mm", "fixture thickness", "mm", False)):
        v = L.get(k)            # given, but not a finite number >= 0 (density > 0): refused as not filled, never checked
        if v is None:
            continue
        ok = (isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
              and math.isfinite(float(v)) and (float(v) > 0 if above else float(v) >= 0))
        if not ok:
            missing.append("{} {!r} {} is not valid (a number {} 0)".format(lab, v, unit, "above" if above else "of at least"))
    v = L.get("tilt_deg")       # optional; given, it must be a finite number (True is not 1 deg, "45" not 45 deg)
    if v is not None and not (isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
                              and math.isfinite(float(v))):
        missing.append("load tilt {!r} deg is not valid (a finite number)".format(v))
    mesh = mesh if mesh is not None else _part_mesh(station)
    if mesh is None:
        missing.append("part mesh (STL or OBJ)")
    if missing:
        r = ld.check(spec, None, None)
        r.missing = [m for m in missing]
        return r
    V, F = mesh
    mp = ld.mesh_mass_properties(V, F, float(L["density_kg_m3"]))
    zmin = float(np.min(np.asarray(V, dtype=float)[:, 2]))
    t = float(L["fixture_thickness_mm"])
    c = np.asarray(mp["cog_mm"], dtype=float)
    stone_cog = (c[0], c[1], t + (c[2] - zmin))
    fx = float(L["fixture_mass_kg"])
    M, cog = ld.combine([(mp["mass_kg"], stone_cog), (fx, (0.0, 0.0, t / 2))])    # fixture on the turn axis, mid height
    Ic = np.asarray(mp["inertia_cog_kgm2"], dtype=float)
    ax = np.array([0.0, 0.0, 1.0])
    # the tilt axis crosses the turn axis `offset` below the faceplate (in the tilt direction: x or y of the base frame)
    td = np.asarray(desc["tilt_axis"]["dir"], dtype=float)
    off = float(desc["faceplate"]["offset_mm"])
    # the fixture is a point mass on the turn axis at mid thickness (EXAMPLE assumption): it adds nothing about the turn
    # axis and fx * d^2 about the tilt axis; the stone's own axes = the faceplate axes
    fx_cog = (0.0, 0.0, t / 2)
    I_turn = (ld.inertia_about_axis(Ic, mp["mass_kg"], stone_cog, ax) +
              ld.inertia_about_axis(np.zeros((3, 3)), fx, fx_cog, ax))
    I_tilt = (ld.inertia_about_axis(Ic, mp["mass_kg"], stone_cog, td, (0.0, 0.0, -off)) +
              ld.inertia_about_axis(np.zeros((3, 3)), fx, fx_cog, td, (0.0, 0.0, -off)))
    inertia = {"turn": I_turn, "tilt": I_tilt}
    res = ld.check(spec, M, cog, inertia, L.get("tilt_deg"))
    res.spec = "{} (stone {:.1f} kg + fixture {:.1f} kg)".format(spec.name, mp["mass_kg"], fx)
    return res


def robot_payload(station) -> Optional[ld.LoadResult]:
    """The robot payload check of the station's end effector (None when it has none, or the robot has no diagram here)."""
    path = str(getattr(station, "end_effector", "") or "")
    spec = ld.spec_for(getattr(station, "robot", ""))
    if not path or spec is None:
        return None
    from .. import endeffector
    mp = endeffector.load(path).mass_properties()
    if mp["mass"] is None or mp["cog"] is None:
        r = ld.check(spec, None, None)
        r.missing = ["end effector mass and centre of gravity"]
        return r
    return ld.check(spec, mp["mass"], mp["cog"])


def station_load_checks(station) -> Tuple[List[str], List[str]]:
    """(errors, warnings) of both load checks for the studio and the post gate. A positioner setup that is refused or
    not filled is an error (red); a robot payload is an error only when refused (the end effector's own mass notice
    already covers a missing mass)."""
    errs, warns = positioner_problems(station)
    if errs:
        return errs, warns
    r = positioner_load(station)
    if r is not None:
        if r.status in ("refuse", "not filled"):
            errs.append("positioner load check: " + " | ".join(r.lines()))
        else:
            warns += ["positioner load check: " + r.lines()[0]] + ["  " + i.text for i in r.not_checked]
    p = robot_payload(station)
    if p is not None and p.refused:
        errs.append("robot payload check: " + " | ".join(p.lines()))
    return errs, warns
