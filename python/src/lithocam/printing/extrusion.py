# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Bead geometry and extruder flow.

A bead of width w and height h has the cross-section area
  "stadium"   (w - h) h + pi h^2 / 4   (a rectangle with round sides; the usual model of slicers for w >= h)
  "rectangle" w h                       (the rectangular-equivalent bead of the concrete printing literature)
The volumetric flow at a TCP speed v is Q = A v (mm3/s). Holding Q proportional to the TCP speed keeps the bead
size; that is why print moves are posted at a constant TCP speed per segment with blending (studio/print_ops.py).

Width and height default to the nozzle diameter times a ratio. The ratios are geometric choices of the user, not
material data: lithocam ships no flow, temperature or rheology numbers for a material without a sourced row
(lithocam.printing.materials).

Extruder commands (the cell I/O "extruder" section, lithocam.cell_io):
  analog    a value per flow: offset + Q * per_mm3_s (volts or a fraction of full scale), set when Q changes
  register  Q * per_mm3_s in a fieldbus register
  call      a controller routine with {flow} (mm3/s) in the template
  axis      the extruder is a coordinated external axis: each print move carries its cumulative axis value
            (cumulative volume * per_mm3, e.g. screw degrees per mm3) as E2 (KRL E6POS E2, RAPID eax_b);
            URScript has no external axis and refuses this mode
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

SHAPES = ("stadium", "rectangle")


def bead_area(width: float, height: float, shape: str = "stadium") -> float:
    """Cross-section area (mm2) of a bead."""
    w, h = float(width), float(height)
    if w <= 0 or h <= 0:
        raise ValueError("bead width and height must be > 0 (got {:g}, {:g})".format(w, h))
    if shape == "rectangle":
        return w * h
    if shape != "stadium":
        raise ValueError("bead shape must be one of {}".format(SHAPES))
    if w < h:
        return math.pi * w * h / 4            # narrower than tall: an ellipse
    return (w - h) * h + math.pi * h * h / 4


def height_from_area(area: float, width: float, shape: str = "stadium") -> float:
    """Bead height (mm) that gives `area` at `width` (the inverse of bead_area)."""
    A, w = float(area), float(width)
    if A <= 0 or w <= 0:
        return 0.0
    if shape == "rectangle":
        return A / w
    a = math.pi / 4 - 1.0                       # (w - h) h + pi h^2 / 4 = A  ->  a h^2 + w h - A = 0
    disc = w * w + 4 * a * A
    if disc < 0:                                # taller than wide: the ellipse branch
        return 4 * A / (math.pi * w)
    h = (-w + math.sqrt(disc)) / (2 * a)
    return h if h <= w else 4 * A / (math.pi * w)


def flow(width: float, height, speed_mm_s: float, shape: str = "stadium") -> float:
    """Volumetric flow (mm3/s) of a bead at a TCP speed (mm/s)."""
    return bead_area(width, float(np.mean(height)), shape) * float(speed_mm_s)


def filament_area(diameter_mm: float) -> float:
    return math.pi * float(diameter_mm) ** 2 / 4


def area_from_e(e_per_mm: float, filament_diameter_mm: float) -> float:
    """Bead area (mm2) a slicer asked for: E per mm of path times the filament area (volumetric E: pass 0 as
    the filament diameter and E is already mm3 per mm)."""
    if filament_diameter_mm <= 0:
        return float(e_per_mm)
    return float(e_per_mm) * filament_area(filament_diameter_mm)


@dataclass
class Bead:
    nozzle: float                 # mm
    width: float                  # mm
    height: float                 # mm
    shape: str = "stadium"

    @property
    def area(self) -> float:
        return bead_area(self.width, self.height, self.shape)

    def flow(self, speed_mm_s: float) -> float:
        return self.area * float(speed_mm_s)

    def checks(self):
        """Geometric warnings (not material limits): a layer taller than the nozzle, a bead narrower than it."""
        w = []
        if self.height > self.nozzle + 1e-9:
            w.append("layer height {:g} mm is above the nozzle diameter {:g} mm".format(self.height, self.nozzle))
        if self.width < self.nozzle - 1e-9:
            w.append("bead width {:g} mm is below the nozzle diameter {:g} mm".format(self.width, self.nozzle))
        return w


def bead(nozzle: float, width: float = 0.0, height: float = 0.0, width_ratio: float = 1.0,
         height_ratio: float = 0.5, shape: str = "stadium") -> Bead:
    """A bead from the nozzle diameter: width = width_ratio x nozzle and height = height_ratio x nozzle unless given."""
    if nozzle <= 0:
        raise ValueError("nozzle diameter must be > 0")
    return Bead(float(nozzle), float(width) or float(nozzle) * width_ratio,
                float(height) or float(nozzle) * height_ratio, shape)


def max_speed(area_mm2: float, max_flow_mm3_s: float) -> Optional[float]:
    """TCP speed (mm/s) at which a bead of this area reaches the extruder's largest flow; None when the flow
    limit is not stated."""
    if not max_flow_mm3_s or max_flow_mm3_s <= 0:
        return None
    return float(max_flow_mm3_s) / float(area_mm2)
