# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Studio generators for the pointing step and the edge rules (docs/POINTING.md, docs/EDGE_RULES.md):

  pointing        pointing-machine holes or plunge roughing (lithocam.pointing)
  chamfer         the ops.chamfer generator, first checked against measured edge chipping (lithocam.edge_rules)
  face, rough_plane, raster, waterline, steep_shallow
                  the cam.py generators with tangent lead-in and lead-out arcs when lead_arc > 0

Every generator follows the cam.py contract f(tris, mesh, tool, stock, **params) -> moves and registers itself in
cam.GENERATORS (cam.py imports this module after ops, statue_ops and draw_ops, so the wrapped generators are theirs).
REPORTS holds the numbers of the last call per step: the drill-depth table of the pointing holes, the chamfer check,
the arcs added and the passes that kept their plunge.
"""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from .. import edge_rules as ER
from .. import pointing as PT
from . import cam
from .core import lc
from .stone_steps import LEAD_STEPS

REPORTS: Dict[str, dict] = {}


def height_fn(tool, mesh, allowance: float = 0.0):
    """zfun(x, y): the lowest tip height that does not cut the part (drop-cutter height + allowance, -inf off the
    part). A tool without a drop-cutter model (drills) uses the highest part point under its footprint: the centre,
    and 8 points on each of two rings (radius / 2, radius), a sampled approximation of a flat-bottomed tool."""
    if lc.has_cutter(tool):
        cutter = lc.cutter_of(tool)

        def f(x, y):
            return float(lc.drop_cutter(cutter, mesh, float(x), float(y))) + allowance
        return f
    from .ops import surface_z
    R = float(tool.diameter) / 2
    offs = [(0.0, 0.0)] + [(r * math.cos(a), r * math.sin(a)) for r in (R / 2, R)
                           for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]

    def g(x, y):
        return max(surface_z(mesh, x + dx, y + dy) for dx, dy in offs) + allowance
    return g


def pointing(tris, mesh, tool, stock, mode="points", pitch=25.0, stagger=False, stepdown=10.0, allowance=2.0,
             boundary=None, peck=0.0, retract_height=2.0, dwell=0.0, clearance=20.0, **_) -> List[tuple]:
    """Pointing holes or plunge roughing over the stock (or the boundary): see lithocam.pointing."""
    poly = cam.parse_boundary(boundary)
    rect = (stock["xmin"], stock["xmax"], stock["ymin"], stock["ymax"])
    rect = cam.boundary_rect(rect, poly) if poly is not None else rect
    xy = PT.grid(rect, float(pitch), bool(stagger))
    lo2, hi2 = (poly.min(0), poly.max(0)) if poly is not None else (None, None)
    box = poly is not None and len(poly) == 4 and all(
        (abs(x - lo2[0]) < 1e-9 or abs(x - hi2[0]) < 1e-9) and (abs(y - lo2[1]) < 1e-9 or abs(y - hi2[1]) < 1e-9)
        for x, y in poly)
    if poly is not None and not box:                    # a polygon: keep the grid points inside it
        xy = np.array([p for p in xy if cam._in_poly(np.asarray(poly, float), p[0], p[1])]).reshape(-1, 2)
    lo = np.asarray(tris, float).reshape(-1, 3).min(0)
    floor = max(float(lo[2]), float(stock["zmin"]))
    zf = height_fn(tool, mesh, 0.0)
    plan = PT.plan(xy, zf, float(stock["zmax"]), floor, float(allowance), str(mode), float(stepdown), float(pitch),
                   float(tool.diameter) / 2)
    rep = plan.report()
    rep["cutter_model"] = bool(lc.has_cutter(tool))
    REPORTS["pointing"] = rep
    return PT.moves(plan, float(stock["zmax"]) + float(clearance), float(retract_height), float(peck), float(dwell))


def _chamfer_checked(orig):
    def chamfer(tris, mesh, tool, stock, width=0.0, chip_depth=0.0, chip_row="none", chip_rule="mmax", **p):
        from .ops import _cone
        half = math.degrees(_cone(tool, "chamfer")[0])
        rep = ER.check_chamfer(float(width), mmax=float(chip_depth or 0.0),
                               row="" if str(chip_row or "none") == "none" else str(chip_row),
                               rule=str(chip_rule or "mmax"), half_angle_deg=half)
        REPORTS["chamfer"] = rep
        if str(p.get("paths") or "").strip().lower() == "auto":
            from .. import edgedetect as ED      # the detected top edges (convex creases with a face up)
            es = ED.detect(np.asarray(tris, float).reshape(-1, 3, 3), smooth_lines=False)
            top = es.select(op="chamfer")
            if not top:
                raise ValueError("chamfer paths 'auto': no top edge detected (lithocam.edgedetect)")
            p["paths"] = ED.to_operation(top, "chamfer")["params"]["paths"]
            rep["edges"] = [c.id for c in top]
        return orig(tris, mesh, tool, stock, width=width, **p)
    chamfer.__wrapped__ = orig
    chamfer.__doc__ = (orig.__doc__ or "") + "\n    Edge rule: refused below the width the measured chipping needs " \
                                             "(chip_depth, chip_row; lithocam.edge_rules.check_chamfer)."
    return chamfer


def _with_leads(kind, orig):
    def gen(tris, mesh, tool, stock, lead_arc=0.0, **p):
        moves = orig(tris, mesh, tool, stock, **p)
        r = float(lead_arc or 0.0)
        if r <= 0:
            return moves
        zf = height_fn(tool, mesh, float(p.get("allowance", 0.0) or 0.0))
        zmin = float(stock["zmin"])
        out, rep = ER.lead_arcs(moves, r, zf, lambda x, y: zmin, tol=max(float(p.get("tolerance", 0.01)), 0.005))
        REPORTS[kind] = rep.to_dict()
        return out
    gen.__wrapped__ = orig
    gen.__doc__ = (orig.__doc__ or "") + "\n    lead_arc (mm): tangent lead-in and lead-out arcs " \
                                         "(lithocam.edge_rules.lead_arcs), 0 = off."
    return gen


def _register():
    g = {"pointing": pointing}
    ch = cam.GENERATORS.get("chamfer")
    if ch is not None and not hasattr(ch, "__wrapped__"):
        g["chamfer"] = _chamfer_checked(ch)
    for k in LEAD_STEPS:
        f = cam.GENERATORS.get(k)
        if f is not None and not hasattr(f, "__wrapped__"):
            g[k] = _with_leads(k, f)
    cam.GENERATORS.update(g)
    return g


GENERATORS = _register()
