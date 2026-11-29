# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Catalogue entries of the pointing step (generator in studio/stone_ops.py, docs/POINTING.md) and the edge-rule
parameters added to the chamfer and milling steps (docs/EDGE_RULES.md). Kept apart from stone_ops so the catalogue
loads without the compiled core.

Defaults that are numbers (pitch, stage depth, stock to leave) are EXAMPLE values to set for the stone, the tool and
the part; feeds and spindle speeds are 0 (= the tool or the sourced cutting data)."""
from __future__ import annotations

from dataclasses import replace

POINTING_IDS = ("pointing",)
LEAD_STEPS = ("face", "rough_plane", "raster", "waterline", "steep_shallow")

_LEAD = (("lead_arc", "Lead-in / lead-out arc", "float", 0.0,
          "mm radius, 0 = off: tangent entry and exit of every pass, checked against the part (docs/EDGE_RULES.md)"),)
_CHIP = (("chip_depth", "Measured chip depth Mmax", "float", 0.0,
          "mm, deepest edge chip of the milling pass (0 = not checked); the width is refused below it"),
         ("chip_row", "Chipping row", "choice:none|galos2014_G1", "none",
          "a measured row instead (Galos and Gyurika 2014, Table 1: Gallio Farfalla granite, 188 m/min)"),
         ("chip_rule", "Width rule", "choice:mmax|shell", "mmax",
          "mmax: each leg >= Mmax (the paper); shell: the chip's quarter-ellipse section inside the chamfer"))


def pointing_step(StepSpec):
    return StepSpec(
        "pointing", "Pointing / plunge roughing", "Stone", "Pt", "done", "any",
        (("mode", "Mode", "choice:points|plunge", "points",
          "points: depth-gauge holes to the part (pointing machine); plunge: plunge roughing in stages"),
         ("pitch", "Hole pitch", "float", 25.0, "mm between holes (example; plunge: <= tool diameter / 1.414 to "
                                                "leave no pillars)"),
         ("stagger", "Staggered rows", "bool", False, "shift every second row by half a pitch"),
         ("stepdown", "Stage depth", "float", 10.0, "mm per stage below the stock top (plunge; example)"),
         ("allowance", "Stock to leave", "float", 2.0, "mm above the part at every hole (example)"),
         ("boundary", "Region", "text", "", "xmin,ymin,xmax,ymax mm or a polygon x,y; x,y; ... (empty = the stock)"),
         ("peck", "Peck", "float", 0.0, "mm, 0 = one plunge per hole and stage"),
         ("retract_height", "R plane above the stock", "float", 2.0, "mm"),
         ("dwell", "Dwell at the bottom", "float", 0.0, "s"),
         ("feed", "Feed", "float", 0.0, "mm/min (0 = tool / cutting data)"),
         ("rpm", "Spindle", "float", 0.0, "rev/min (0 = tool / cutting data)"),
         ("clearance", "Clearance height", "float", 20.0, "mm above stock")),
        doc="The pointing-machine method (Digital_pointing_machine): holes on a grid, each drilled along the tool axis "
            "to the part's surface plus the stock to leave (the drop-cutter height of the tool), the drill depth "
            "reported per hole; plunge mode removes the stone between them stage by stage.")


def stone_steps(StepSpec, steps):
    """The catalogue with the pointing step added after the stone steps and the edge-rule parameters added to the
    chamfer step (chipping) and the milling steps (lead arcs). Idempotent."""
    out = []
    for s in steps:
        if s.id == "chamfer" and not any(p[0] == "chip_depth" for p in s.params):
            s = replace(s, params=tuple(s.params) + _CHIP)
        elif s.id in LEAD_STEPS and not any(p[0] == "lead_arc" for p in s.params):
            s = replace(s, params=tuple(s.params) + _LEAD)
        out.append(s)
    if not any(s.id == "pointing" for s in out):
        last_stone = max((k for k, s in enumerate(out) if s.category == "Stone"), default=len(out) - 1)
        out.insert(last_stone + 1, pointing_step(StepSpec))
    return out
