# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Catalogue entries of the stone planning steps (generators in studio/stoneplan_ops.py, kernels in
lithocam.stoneplan, docs/STONE_PLANNING.md). Kept apart from the generators so the catalogue loads without numpy.

The planning steps draw the plan in the stock box (cut faces, saw passes, block or part outlines) as feed moves so it
shows in the 3D view and the setup sheet; status "partial": the robot motion of each cut comes from the wire, disc or
profile steps. Fractures are typed as "x,y,z,dip,dipdir" (a plane through a point, geological dip and dip direction,
x east, y north) or "x,y,z,nx,ny,nz", separated by ";". Friction and block sizes have no defaults from data: the
numbers below are EXAMPLE values to set for the stone in hand.
"""
from __future__ import annotations

STONEPLAN_IDS = ("slab_plan", "guillotine_plan", "block_cut_plan", "nest_slab")

_FRACT = ("fractures", "Fractures", "text", "", "x,y,z,dip,dipdir or x,y,z,nx,ny,nz; separated by ; (mm, deg)")
_DRAW = (("clearance", "Clearance height", "float", 20.0, "mm above stock"),)


def stoneplan_steps(StepSpec):
    return [
        StepSpec("slab_plan", "Plan: slabs from a block", "Stone", "PS", "partial", "",
                 (("thickness", "Slab thickness", "float", 30.0, "mm (example)"),
                  ("kerf", "Kerf", "float", 5.0, "mm (the saw's)"),
                  ("axis", "Slab axis", "choice:auto|x|y|z", "auto", "auto: the best yield minus fracture conflicts"),
                  ("conflict_penalty", "Penalty per parallel fracture", "float", 0.05, "yield fraction"),
                  _FRACT) + _DRAW,
                 doc="Kerf-aware slab count per axis minus a penalty per fracture parallel to the slab faces inside "
                     "the block (lithocam.stoneplan.slabs); draws every cut face."),
        StepSpec("guillotine_plan", "Plan: staged guillotine wire cuts", "Stone", "PG", "partial", "",
                 (("block", "Block size", "text", "1200,900,600", "mm x,y,z (example)"),
                  ("kerf", "Kerf", "float", 8.0, "mm (the wire's)"),
                  ("clearance_block", "Block clearance", "float", 0.0, "mm grown on every side (position margin)"),
                  ("beds", "Beds", "text", "", "z0,dip,dipdir per bed through the stock centre; separated by ;"),
                  ("grid", "Bed sampling", "int", 26, "per side")) + _DRAW,
                 doc="Fracture-following staged guillotine (lithocam.stoneplan.guillotine): slabs bounded by the "
                     "beds, then bed / strip / cross cuts; draws the plan-view saw passes of every slab."),
        StepSpec("block_cut_plan", "Plan: fracture-avoiding blocks", "Stone", "PB", "partial", "",
                 (("block", "Block size", "text", "1200,900,600", "mm x,y,z (example)"),
                  ("kerf", "Kerf", "float", 8.0, "mm"),
                  ("psi_max", "Yaw sweep", "float", 90.0, "deg"), ("psi_step", "Yaw step", "float", 5.0, "deg"),
                  ("shift", "Shift sweep", "float", 0.0, "mm either way in x and y"),
                  ("shift_step", "Shift step", "float", 100.0, "mm"),
                  _FRACT) + _DRAW,
                 doc="BlockCutOpt (lithocam.stoneplan.blockcut): the yaw and shift of a block grid with the most "
                     "blocks no fracture crosses; draws the intact block outlines."),
        StepSpec("nest_slab", "Plan: nest parts on the slab", "Stone", "PN", "partial", "",
                 (("parts", "Parts", "text", "300x200, 250x250", "rectangles w x h mm, separated by ,"),
                  ("spacing", "Spacing (kerf)", "float", 5.0, "mm between parts and to the edge"),
                  ("defects", "Defects", "text", "", "xmin,ymin,xmax,ymax per defect, separated by ;"),
                  ("contact_rotations", "Contact rotations", "int", 4, "edge alignments tried")) + _DRAW,
                 doc="Exact no-fit-polygon bottom-left fill of the parts on the stock top, defects as holes "
                     "(lithocam.stoneplan.nest, needs pyclipper); draws each placed outline."),
    ]
