# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
"""Stone planning before the cut: what to cut out of a block or bench, and in which order (docs/STONE_PLANNING.md).

  orientation   dip / dip direction / pole (with the 180 deg fix of Frahan v0.1.0-0.1.2), kinematic screen
  joints        joint and vein sets from a scanned point cloud (facets, Watson mean shift, Fisher, ISRM spacing)
  guillotine    fracture-following staged guillotine wire-saw sequencing of a bench
  blockcut      BlockCutOpt fracture-avoiding block pattern and the multi-scale RecoveryCascade
  polyhedron    convex polyhedron half-space clip (the BlockCutOpt in-block cut model)
  slabs         slab and billet plans, splitting convex blocks along fracture planes and finite fractures
  nest          slab nesting into holes (exact NFP bottom-left fill; needs pyclipper)
  equilibrium   rigid-block equilibrium with Coulomb friction (RBE) and the coupled CRA certificate

Every module is numpy (scipy optional for kNN, pyclipper for nest). Lengths in mm unless a function says otherwise.
"""
from . import blockcut, equilibrium, guillotine, joints, nest, orientation, polyhedron, slabs  # noqa: F401  (nest needs pyclipper only when called)

__all__ = ["orientation", "joints", "guillotine", "blockcut", "polyhedron", "slabs", "nest", "equilibrium"]
