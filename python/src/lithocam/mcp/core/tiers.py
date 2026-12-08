# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Capability tiers, fixed when a server starts. A tool outside the enabled tiers is not registered, so it is not
even listed. No tool call can raise a tier."""
from __future__ import annotations

import enum
from typing import FrozenSet


class Tier(str, enum.Enum):
    READ = "READ"            # station summary, programs, results, diagnostics
    PLAN = "PLAN"            # planning and previews: compute only, nothing on disk but the workspace out folder
    WRITE = "WRITE"          # change the station (numbered files, never overwritten)         [M3]
    POST = "POST"            # write robot programs to disk                                     [M3]
    UI = "UI"                # drive the studio window                                          [lithocam-studio]
    CELL_READ = "CELL_READ"  # read the real cell's state, no motion                            [lithocam-cell]


def tiers_from_flags(read_only: bool = False, allow_write: bool = False, allow_post: bool = False,
                     allow_ui: bool = False, allow_cell_read: bool = False) -> FrozenSet[Tier]:
    """READ and PLAN by default; read_only keeps READ alone and cannot be combined with a raising flag."""
    if read_only and (allow_write or allow_post or allow_ui):
        raise ValueError("--read-only cannot be combined with --allow-write, --allow-post or --allow-ui")
    out = {Tier.READ}
    if not read_only:
        out.add(Tier.PLAN)
    if allow_write:
        out.add(Tier.WRITE)
    if allow_post:
        out.add(Tier.POST)
    if allow_ui:
        out.add(Tier.UI)
    if allow_cell_read:
        out.add(Tier.CELL_READ)
    return frozenset(out)
