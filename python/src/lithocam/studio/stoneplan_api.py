# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Session methods for stone planning (lithocam.stoneplan, docs/STONE_PLANNING.md), attached by register():

  s.plan("slab_plan", thickness=30, kerf=5, fractures="500,500,500,60,90")  -> {"moves", "report"}
  s.joint_sets(points_or_path, **JointOptions)                            -> sets with dip / dip direction
  s.kinematic_screen(set_dip, set_dipdir, face_dip, face_dipdir, friction_deg)
  s.piece_equilibrium(piece_tris_mm, support_polygons_mm, mu=None)        -> RBE + CRA verdict

Stock box and units are the session's (mm). Errors raise the api's ApiError with what is wrong.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

_API = None


def plan(self, step: str, **params) -> Dict[str, object]:
    """Run a stone planning step on the session's stock box; returns the drawing moves and the numbers."""
    from . import stoneplan_ops as SO
    from .stoneplan_steps import STONEPLAN_IDS
    if step not in STONEPLAN_IDS:
        raise _API.ApiError("unknown planning step '{}'. Valid: {}".format(step, ", ".join(STONEPLAN_IDS)))
    if not self.station.stock:
        raise _API.ApiError("no stock box: load_part or set_stock first")
    spec = _API.catalog.BY_ID[step]
    known = {k for k, *_ in spec.params}
    bad = sorted(set(params) - known)
    if bad:
        raise _API.ApiError("unknown parameter(s) {} for {}. Valid: {}".format(", ".join(bad), step,
                                                                              ", ".join(sorted(known))))
    p = dict(_API.catalog.default_params(spec))
    p.update(params)
    tris, mesh = self.part if self.part is not None else (None, None)
    try:
        moves = SO.GENERATORS[step](tris, mesh, None, dict(self.station.stock), **p)
    except (ValueError, ImportError) as e:
        raise _API.ApiError("{}: {}".format(step, e)) from None
    return {"moves": moves, "report": dict(SO.REPORTS.get(step, {}))}


def joint_sets(self, points, **options) -> Dict[str, object]:
    """Joint / vein sets of a point cloud (N x 3 mm array, or a .npy / .xyz / .txt / .csv file of x y z)."""
    from ..stoneplan import joints as J
    if isinstance(points, (str, Path)):
        pth = Path(points)
        if not pth.exists():
            raise _API.ApiError("point file not found: {}".format(pth))
        P = np.load(pth) if pth.suffix == ".npy" else np.loadtxt(pth, delimiter="," if pth.suffix == ".csv" else None)
    else:
        P = np.asarray(points, dtype=float)
    P = np.asarray(P, dtype=float)[:, :3]
    try:
        r = J.joint_sets(P, J.JointOptions(**options))
    except (TypeError, ValueError) as e:
        raise _API.ApiError(str(e)) from None
    return {"point_spacing": r.spacing, "facets": len(r.facets),
            "sets": [{"dip": s.dip, "dipdir": s.dipdir, "pole": s.pole.tolist(), "facets": len(s.facets),
                      "point_share": s.point_share, "spacing": s.spacing,
                      "alpha_deg": s.fisher.get("alpha_deg"), "K": s.fisher.get("K")} for s in r.sets],
            "summary": r.summary()}


def kinematic_screen(self, set_dip, set_dipdir, face_dip, face_dipdir, friction_deg, lateral_limit_deg=20.0):
    from ..stoneplan import orientation as O
    try:
        return O.kinematic_screen(set_dip, set_dipdir, face_dip, face_dipdir, friction_deg, lateral_limit_deg)
    except ValueError as e:
        raise _API.ApiError(str(e)) from None


def piece_equilibrium(self, piece_tris, support_polygons, mu: Optional[float] = None, density: Optional[float] = None,
                      support_normal=(0.0, 0.0, 1.0)) -> Dict[str, object]:
    """Does a freed piece stay on its supports (RBE with friction, then the CRA certificate)? mu: static friction
    coefficient; None looks for a sourced row of the station material (stoneplan.equilibrium.sourced_friction) and
    refuses when there is none. Geometry in mm; density kg/m^3 (default: the material's sourced density row)."""
    from ..stoneplan import equilibrium as E
    src = "given"
    if mu is None:
        s = E.sourced_friction(self.station.material)
        if s is None:
            raise _API.ApiError("no friction coefficient: pass mu (no sourced friction row for '{}' in "
                                "lithocam.materials_mechanics)".format(self.station.material))
        mu, src = s["mu"], "{} ({})".format(s["row"].get("source"), s["quantity"])
    if density is None:
        from .. import offcut
        density, _ = offcut.density_for(self.station.material)
        if density is None:
            raise _API.ApiError("no density for '{}': pass density (kg/m^3)".format(self.station.material))
    T = np.asarray(piece_tris, dtype=float) / 1000.0
    sup = [np.asarray(p, dtype=float) / 1000.0 for p in support_polygons]
    r = E.resting_piece(T, sup, support_normal, float(density), float(mu))
    return {"stable": r.stable, "certified": r.certified, "message": r.message, "mu": mu, "mu_source": src,
            "friction_utilization": r.rbe.max_utilization}


def register(Session, api_module):
    global _API
    _API = api_module
    for f in (plan, joint_sets, kinematic_screen, piece_equilibrium):
        if not hasattr(Session, f.__name__):
            setattr(Session, f.__name__, f)
