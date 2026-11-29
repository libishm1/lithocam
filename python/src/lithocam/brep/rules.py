# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.ruled.Rules, copied field for field so the backend-neutral ruled analysis needs no kernel import.

tests/test_brep_ruled.py checks that the fields and defaults equal lithocam.ruled.Rules wherever OCP is present.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class Rules:
    wire_diameter: float = 7.0        # diamond wire (beaded) diameter; the wire centre runs at half of it
    tool_radius: float = 5.0          # flank-milling tool radius
    wire_length_max: Optional[float] = None   # longest ruling a wire bow spans; None = no limit
    ruled_tol: float = 0.01           # max deviation of an iso-curve from its chord to count as ruled (model units)
    n_rulings: int = 9                # rulings sampled across a face for the access test
    n_samples: int = 48               # trim-classification samples along one ruling before refinement
    plane_angles: int = 8             # in-plane ruling directions tried on a planar face (0 to 180 degrees)
    trim_step: float = 1.0            # on planes, sample the trim at least this often (model units)
    vibration: float = 0.0            # wire vibration and positioning allowance in the kerf offset (model units)
    developable_tol: float = 1e-2     # |K| x diagonal^2 at most this: developable (Frahan WireSawFeasibility)
    curvature_samples: int = 9        # n x n parameter grid for the curvature check
