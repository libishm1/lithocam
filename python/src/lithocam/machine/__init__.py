# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The shared CNC machine layer: one JSON machine file is the only source (docs/MACHINES.md).

- `chain`: the tree of links, forward and exact inverse kinematics, limits, program words (numpy only).
- `refusal`: the typed refusals.
- `urdf`: the URDF, SRDF and plugin files generated from a chain, and the studio registration.
- `collide`: the Tesseract collision cell of a chain (needs tesseract-robotics; imported on demand).
"""
from .chain import SCHEMA, Body, Chain, Frame, Joint, Span, from_mill
from .refusal import CODES, REUSED_CODES, MachineError, MachineRefused, Refusal, refuse

__all__ = ["SCHEMA", "Body", "Chain", "Frame", "Joint", "Span", "from_mill", "CODES", "REUSED_CODES", "MachineError",
           "MachineRefused", "Refusal", "refuse"]
