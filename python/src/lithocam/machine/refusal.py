# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Typed refusals of the machine layer.

`Refusal` is the wire planner's type (lithocam.wireplan._common.Refusal): `code` names the rule, `reason` says it in
words, `detail` holds the value and the limit. `MachineRefused` carries one. `MachineError` is a machine file that
cannot be read as written (an unknown field, a link without a parent): a fault in the file, not a rule about a
motion. Both are ValueError.
"""
from __future__ import annotations

from typing import Tuple

from ..wireplan._common import Refusal

__all__ = ["Refusal", "MachineError", "MachineRefused", "CODES", "REUSED_CODES", "refuse"]

# Codes of the machine layer and of the planners built on it (bridge saw, slab plan, gantry wire saw, studio).
# Added by stage 0: `ik_residual` (the exact inverse kinematics found no solution within 1e-9 of the scale) and
# `value_not_finite` (a joint value, point, axis or program word that is not a finite number). `gcode_not_modelled`
# is the G-code read-back's (lithocam.post): a G, M or other word that the read-back does not model.
CODES: Tuple[str, ...] = (
    "value_unset", "travel_limit", "c_windup_limit", "tilt_limit", "rotary_in_cut", "blade_depth_limit",
    "bed_too_thin", "blade_overcut", "blade_runout_exceeds_edge", "kerf_wider_than_gap", "part_outside_slab",
    "parts_overlap", "part_on_defect", "freed_not_checked", "wire_tilt_limit", "wire_yaw_limit", "wire_out_of_plane",
    "wire_span_short", "not_monotone", "no_table_angle", "table_turn_blocked", "closed_interior", "collision",
    "collision_not_checked", "ik_residual", "value_not_finite", "gcode_not_modelled")

# Codes of lithocam.wireplan used here with the same meaning.
REUSED_CODES: Tuple[str, ...] = (
    "loose_piece_cut", "table_move_in_cut", "wire_sags_into_part", "wire_hits_fixture", "frame_hits_stone",
    "frame_hits_part", "frame_hits_fixture", "frame_near_stone", "fixture_not_checked")


class MachineError(ValueError):
    """A machine file that cannot be read as written."""


class MachineRefused(MachineError):
    """A typed refusal, raised. `refusal` is the lithocam.wireplan Refusal."""

    def __init__(self, refusal: Refusal):
        super().__init__("{}: {}".format(refusal.code, refusal.reason))
        self.refusal = refusal


def refuse(code: str, reason: str, **detail) -> Refusal:
    """A Refusal with a code of this layer (CODES or REUSED_CODES); any other code is a programming error."""
    if code not in CODES and code not in REUSED_CODES:
        raise KeyError("unknown refusal code {!r}".format(code))
    return Refusal(code, reason, dict(detail))
