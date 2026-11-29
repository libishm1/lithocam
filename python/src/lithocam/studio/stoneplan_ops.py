# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Studio generators of the stone planning steps (catalogue in studio/stoneplan_steps.py, docs/STONE_PLANNING.md).

Each has the cam.py signature f(tris, mesh, tool, stock, **params) -> moves (kind, point mm in the part frame) and
draws the plan in the stock box: the moves are a drawing of cut faces, saw passes or outlines, NOT a robot path.
They are deliberately not in cam.GENERATORS: the program runner would simulate a drawing as material removal and post
it as robot moves. The steps are "partial" in the catalogue (the program posts a comment); the Session API
(Session.plan, studio/api.py) runs them and returns the drawing and REPORTS[step], the numbers of the last call (slab
count and yield, blocks and recovery, parts placed).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from ..stoneplan import blockcut as BC
from ..stoneplan import guillotine as GU
from ..stoneplan import slabs as SL
from ..stoneplan.orientation import normal_from_dip_dipdir

REPORTS: Dict[str, dict] = {}


def parse_fractures(text) -> List[SL.FracturePlane]:
    """"x,y,z,dip,dipdir" (geological) or "x,y,z,nx,ny,nz", separated by ";"."""
    out = []
    for part in str(text or "").split(";"):
        if not part.strip():
            continue
        v = [float(t) for t in part.replace(" ", "").split(",")]
        if len(v) == 5:
            out.append(SL.FracturePlane.of(v[:3], normal_from_dip_dipdir(v[3], v[4])))
        elif len(v) == 6:
            out.append(SL.FracturePlane.of(v[:3], v[3:]))
        else:
            raise ValueError("a fracture is x,y,z,dip,dipdir or x,y,z,nx,ny,nz (got {!r})".format(part))
    return out


def _triple(text) -> Tuple[float, float, float]:
    v = [float(t) for t in str(text).replace("x", ",").split(",") if t.strip()]
    if len(v) != 3 or min(v) <= 0:
        raise ValueError("block size is three positive numbers x,y,z mm (got {!r})".format(text))
    return v[0], v[1], v[2]


def _box(stock):
    return (stock["xmin"], stock["ymin"], stock["zmin"], stock["xmax"], stock["ymax"], stock["zmax"])


def _loop(P, clear_z) -> list:
    P = np.asarray(P, dtype=float)
    mv = [("rapid", np.array([P[0, 0], P[0, 1], clear_z])), ("plunge", P[0].copy())]
    mv += [("feed", p.copy()) for p in P[1:]] + [("feed", P[0].copy()),
                                                ("rapid", np.array([P[0, 0], P[0, 1], clear_z]))]
    return mv


def slab_plan(tris, mesh, tool, stock, thickness=30.0, kerf=5.0, axis="auto", conflict_penalty=0.05,
              fractures="", clearance=20.0, **_):
    block = SL.Slab.box(*_box(stock))
    fr = parse_fractures(fractures)
    cands = SL.three_axis_plans(thickness, kerf) if axis == "auto" else [SL.SlabPlan(axis, thickness, kerf)]
    r = SL.pick_slab_plan(block, fr, cands, conflict_penalty)
    cz = stock["zmax"] + clearance
    mv = []
    for pl in SL.slab_planes(r.plan, block):
        xs = SL.cross_section(block, pl)
        if len(xs):
            mv += _loop(xs, cz)
    REPORTS["slab_plan"] = {"axis": r.plan.axis, "slabs": r.slab_count, "yield": r.yield_fraction,
                            "conflicts": r.conflicts, "score": r.score}
    return mv


def guillotine_plan(tris, mesh, tool, stock, block="1200,900,600", kerf=8.0, clearance_block=0.0, beds="",
                    grid=26, clearance=20.0, **_):
    bench = _box(stock)
    surf = []
    cx, cy = (bench[0] + bench[3]) / 2, (bench[1] + bench[4]) / 2
    for part in str(beds or "").split(";"):
        if part.strip():
            z0, dip, dd = (float(t) for t in part.split(","))
            surf.append(GU.plane_surface(bench, z0, dip, dd))
    Lx, Ly, Lz = _triple(block)
    r = GU.pack_guillotine(bench, surf, Lx, Ly, Lz, kerf, clearance_block, slab_grid_res=int(grid))
    cz = stock["zmax"] + clearance
    mv = []
    for bx, (xc, yc) in zip(r.slab_blocks, r.saw_passes()):
        if not bx:
            continue
        z = max(b[5] for b in bx)
        for c, lo, hi in xc:
            mv += [("rapid", np.array([c, lo, cz])), ("plunge", np.array([c, lo, z])), ("feed", np.array([c, hi, z])),
                   ("rapid", np.array([c, hi, cz]))]
        for c, lo, hi in yc:
            mv += [("rapid", np.array([lo, c, cz])), ("plunge", np.array([lo, c, z])), ("feed", np.array([hi, c, z])),
                   ("rapid", np.array([hi, c, cz]))]
    REPORTS["guillotine_plan"] = {"blocks": r.block_count, "recovery": r.recovery_fraction,
                                  "separable": r.min_separable_fraction, "cut_area_mm2": r.cut_area,
                                  "slabs": len(r.slabs), "orientation": r.slab_desc}
    return mv


def block_cut_plan(tris, mesh, tool, stock, block="1200,900,600", kerf=8.0, psi_max=90.0, psi_step=5.0, shift=0.0,
                   shift_step=100.0, fractures="", clearance=20.0, **_):
    area = _box(stock)
    tri = []
    for f in parse_fractures(fractures):
        tri.append(BC.plane_fracture(area, f.point, f.normal))
    F = np.concatenate(tri) if tri else np.zeros((0, 3, 3))
    bx, by, bz = _triple(block)
    o = BC.BlockCutOptions(bx, by, bz, kerf, 0.0, math.radians(psi_max), math.radians(max(psi_step, 1e-3)),
                           shift, max(shift_step, 1e-3), shift, max(shift_step, 1e-3))
    r = BC.solve(area, F, o)
    c = BC.run_cascade(area, F, [BC.ScaleSpec(o, 0.0)])
    cz = stock["zmax"] + clearance
    mv = []
    for C, u, v, w, hs in c.tiers[0].blocks:
        top = C + hs[2] * w
        P = [top + sx * hs[0] * u + sy * hs[1] * v for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        mv += _loop(P, cz)
    REPORTS["block_cut_plan"] = {"intact": r.intact, "recovery_percent": r.recovery_percent,
                                 "psi_deg": r.psi_deg, "dx": r.dx, "dy": r.dy, "evaluations": r.evaluations}
    return mv


def nest_slab(tris, mesh, tool, stock, parts="300x200, 250x250", spacing=5.0, defects="", contact_rotations=4,
              clearance=20.0, **_):
    from ..stoneplan import nest as NE
    x0, y0, x1, y1, z = stock["xmin"], stock["ymin"], stock["xmax"], stock["ymax"], stock["zmax"]
    sheet = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    holes = []
    for d in str(defects or "").split(";"):
        if d.strip():
            a, b, c, e = (float(t) for t in d.split(","))
            holes.append([(a, b), (c, b), (c, e), (a, e)])
    ps = []
    for p in str(parts or "").split(","):
        if p.strip():
            w, h = (float(t) for t in p.lower().split("x"))
            ps.append(NE.Part([(0, 0), (w, 0), (w, h), (0, h)]))
    r = NE.pack(sheet, ps, holes, spacing, contact_rotations=int(contact_rotations))
    mv = []
    for pl in r.placements:
        mv += _loop([(x, y, z) for x, y in pl.outer], z + clearance)
    REPORTS["nest_slab"] = {"placed": r.placed, "parts": len(ps), "valid": r.valid, "density": r.density}
    return mv


GENERATORS = {"slab_plan": slab_plan, "guillotine_plan": guillotine_plan, "block_cut_plan": block_cut_plan,
              "nest_slab": nest_slab}

