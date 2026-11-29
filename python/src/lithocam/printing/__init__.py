# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Robot extrusion printing (pellet plastic, clay, earth, concrete): docs/PRINTING.md.

  gcode         slicer G-code and A-axis .ngc reader (arcs, modes, layers, process records)
  geom          meshes, sections, offsets, infill patterns, height fields (numpy; Manifold offsets when installed)
  slicer        planar, spiral and curved-layer print jobs
  extrusion     bead area, flow, bead height from area
  deposit       voxel print stock, layer times, overhangs, nozzle and arm against the printed part
  buildability  per-layer collapse and buckling utilisation, build-up laws, hose pressure (from the author's earlier kit)
  materials     sourced print-material rows; required inputs where none exist
  trimming      green-state trimming after printing (wire level cut, ball-end skim) and its window check
  render        frames, GIFs and layer plots for documentation (matplotlib, Pillow)
The studio steps are in lithocam.studio.print_ops.
"""
