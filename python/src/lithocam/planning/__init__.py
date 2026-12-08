# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Planning interface (PLANNER_INTERFACE_PLAN phase 1, 2026-12-02): the checker protocols and their adapters
(lithocam.planning.checkers), and the typed link request, status and solve of lithocam.linkplan. The public link
calls (linkplan.plan_link, LinkResult) keep their signatures; this layer sits underneath them."""
from .checkers import (OK, BackendChecker, CellChecker, CheckerBackend, Composite, DistanceQuery,  # noqa: F401
                       PointChecker, RefereeChecker, SampledSegment, SegmentChecker, StoneGuardChecker, Verdict)
from ..linkplan import LinkRequest, LinkStatus, solve  # noqa: F401,E402
