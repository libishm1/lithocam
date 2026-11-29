# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Scanned stock (stages S1 and S2, docs/STOCK_SCAN.md): a scanned rock as the stock, and where a part fits in it.

Built on lithocam.scanblank and lithocam.scanreg (their readers, Blank, marker_transform, fit); this package adds
what they do not have:

- io        read STL, PLY, OBJ with the unit STATED by the caller; point clouds refused for this route
- health    what is wrong with a scan as the boundary of a solid (measured, nothing changed)
- repair    optional steps with a report; closes the open underside on a plane; never removes rock the scan shows
- register  rigid fit from point pairs with bounds, scale check, leave-one-out; hand placement checked rigid
- stock     ScannedStock: OUTER (grown by the uncertainty) and INNER (shrunk) on a stated grid; SdfStock / Blank
- fit       the part inside INNER with an allowance and rotation limits, verified exactly; refusals with places
- render    PNG pictures (PySide6 offscreen; optional)

Not wired into the planner or the studio (stage S3). Units: mm.
"""
