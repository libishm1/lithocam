# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Digests the parent and a worker compare before a worker's result is used: tools, robot. Light: numpy only."""
from __future__ import annotations

import copy
import hashlib

import numpy as np


def tool_fingerprint(t) -> str:
    """Digest of a tool's plain attributes (numbers, text, enum names): equal tools have equal digests."""
    out = []
    for a in sorted(dir(t)):
        if a.startswith("_"):
            continue
        try:
            v = getattr(t, a)
        except Exception:   # noqa: BLE001
            continue
        if callable(v):
            continue
        if isinstance(v, (bool, int, float, str)):
            out.append((a, repr(v)))
        elif isinstance(v, (list, tuple)) and all(isinstance(x, (bool, int, float, str)) for x in v):
            out.append((a, repr(list(v))))
        elif isinstance(getattr(v, "name", None), str):
            out.append((a, type(v).__name__ + "." + v.name))
    return hashlib.sha1(repr(out).encode("utf-8")).hexdigest()


def robot_fingerprint(robot) -> str:
    """Digest of a robot's joint count, limits and flange poses at three fixed configurations."""
    r = copy.copy(robot)
    r.tcp_offset = np.eye(4)
    dof = int(robot.dof)
    Q = np.array([np.zeros(dof), np.full(dof, 0.3), np.linspace(-0.7, 0.9, dof)])
    T = np.asarray(r.tcp_many(Q), dtype=float)
    blob = np.asarray(robot.lower, float).tobytes() + np.asarray(robot.upper, float).tobytes() + T.tobytes()
    return hashlib.sha1(str(dof).encode() + blob).hexdigest()
