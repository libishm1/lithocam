# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Wire-cutting pipeline core for a robot-held diamond wire saw (simulation only), numpy only.

    groups    chains of ruled faces one sweep of the wire cuts (lithocam.wireplan.groups)
    order     cut order checked with the freed-piece model of lithocam.offcut (lithocam.wireplan.order)
    reach     the free settings of the wire: roll about it and slide along it (lithocam.wireplan.reach)
    table     one turntable angle per group from comfort poses; no table move inside a cut (lithocam.wireplan.table)
    sweep     swept volume of the bow frame along a whole cut; rough-cut test (lithocam.wireplan.sweep)
    leads     lead-in and lead-out of a robot wire cut (lithocam.wireplan.leads)
    pipeline  1 to 6 on a ruled-face report and cell data; plan JSON and a text summary (lithocam.wireplan.pipeline)

What it is: planning functions on plain data (the ruled-face JSON, numpy arrays, and the caller's cell functions).
What it is not: wired into the Studio or the program planner (stage W1b), a post-processor, or a machine controller.
Every tolerance and process value is the caller's; the package takes none from a source. Method source for the
steps: see docs/WIRE_PIPELINE.md.
"""
