# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Robot program export from joint paths: URScript (Universal Robots) and KRL (KUKA). DEPRECATED.

A thin wrapper over lithocam.post.write (ruling D27, 2026-11-15): the joint path becomes post records (movej, io_set,
speed) and the post writers format them, so there is one writer per dialect. New code builds records and calls
post.write (docs/POSTPROCESSORS.md). Every call warns (DeprecationWarning).

Joint-space moves only, so the controller executes the configuration lithocam verified. Units: radians in, the
controller's units out. These programs are for simulation (URSim, KUKA.OfficeLite) until a hardware gate is passed.
"""
from __future__ import annotations

import warnings
from typing import Iterable, Optional, Sequence

from . import post


def _deprecated(name: str) -> None:
    warnings.warn("lithocam.export.{} is deprecated: build post records and call lithocam.post.write".format(name),
                  DeprecationWarning, stacklevel=3)


def urscript(joint_path: Iterable[Sequence[float]], name: str = "lithocam", speed: float = 0.5, accel: float = 0.8,
             blend: float = 0.0, home: Optional[Sequence[float]] = None, digital_out: Optional[int] = None) -> str:
    """URScript program: optional home move, then movej through every configuration.

    speed rad/s, accel rad/s^2, blend radius metres on the inner path points (0 = stop at each point; this
    function's own unit, kept; post.write takes blend_mm). digital_out: switch this standard output on during the
    path (for example the wire drive), off at the end."""
    _deprecated("urscript")
    qs = [list(map(float, q)) for q in joint_path]
    recs = [post.Rec("start", {"name": name})]
    if home is not None:
        recs.append(post.Rec("movej", {"q": list(map(float, home)), "vj": 1.0, "r": 0.0}))
    if digital_out is not None:
        recs.append(post.Rec("io_set", {"port": int(digital_out), "value": True}))
    for i, q in enumerate(qs):
        recs.append(post.Rec("movej", {"q": q, "vj": 1.0, "r": float(blend) if 0 < i < len(qs) - 1 else 0.0}))
    if digital_out is not None:
        recs.append(post.Rec("io_set", {"port": int(digital_out), "value": False}))
    if home is not None:
        recs.append(post.Rec("movej", {"q": list(map(float, home)), "vj": 1.0, "r": 0.0}))
    recs.append(post.Rec("end"))
    return post.write(recs, "urscript", joint_speed_max=float(speed), joint_accel=float(accel))


def krl(joint_path: Iterable[Sequence[float]], name: str = "lithocam", vel_percent: int = 20,
        home: Optional[Sequence[float]] = None, output: Optional[int] = None) -> str:
    """KRL .src program with PTP {AXIS: A1 .. A6} moves in degrees. Pair with a .dat if your controller needs one.
    The path points stop exactly: post.write adds C_PTP only with a sourced $APO.CPTP (cptp_pct, cptp_source)."""
    _deprecated("krl")
    recs = [post.Rec("start", {"name": name}), post.Rec("speed", {"joint": float(vel_percent) / 100.0})]
    if home is not None:
        recs.append(post.Rec("movej", {"q": list(map(float, home))}))
    if output is not None:
        recs.append(post.Rec("io_set", {"port": int(output), "value": True}))
    for q in joint_path:
        recs.append(post.Rec("movej", {"q": list(map(float, q))}))
    if output is not None:
        recs.append(post.Rec("io_set", {"port": int(output), "value": False}))
    if home is not None:
        recs.append(post.Rec("movej", {"q": list(map(float, home))}))
    recs.append(post.Rec("end"))
    return post.write(recs, "krl", max_lines=0)
