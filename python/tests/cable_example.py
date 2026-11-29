# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Labelled EXAMPLE cable data for the tests that plan and post a station and are not about the cable allowance
(owner's ruling 2026-11-24: without cable data nothing is posted). EXAMPLE values, NOT a measurement of any cell:
270 deg is the joint restriction of Carlson et al. 2016 (Procedia CIRP 44) for another robot and dress pack; 360 deg
on the table is a stated EXAMPLE limit."""
import copy

EXAMPLE_CABLE = {"wrist": {"measured_deg": 270.0, "date": "EXAMPLE, not a measurement"},
                 "table": {"measured_deg": 360.0, "date": "EXAMPLE, not a measurement"}}
# EXAMPLE of a dressing that does not limit the wrist within the joint ranges (720 deg: two full turns, the input
# bound of studio.cell_limits): for the tests whose plans turn the wrist past 270 deg and are not about the allowance.
EXAMPLE_CABLE_WIDE = {"wrist": {"measured_deg": 720.0, "date": "EXAMPLE, not a measurement"},
                      "table": {"measured_deg": 360.0, "date": "EXAMPLE, not a measurement"}}


def example_cable(obj, wide: bool = False):
    """obj (an api.Session or a program.Station) with EXAMPLE_CABLE (EXAMPLE_CABLE_WIDE when `wide`) entered when it
    has no cable data; obj back."""
    st = getattr(obj, "station", obj)
    if getattr(st, "cable_allowance", None) in (None, {}):
        st.cable_allowance = copy.deepcopy(EXAMPLE_CABLE_WIDE if wide else EXAMPLE_CABLE)
    return obj
