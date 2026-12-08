# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Dry run package for a controller profile (H1, 2026-11-16).

A small, safe program that tests the profile's limits on the controller or its simulator: long enough to be split into
at least three parts at the current limits, with a main program that calls the parts. It holds only joint and linear
moves of a few degrees around the cell's home pose, no tool, no spindle or water output, at reduced speed. Its
header and its file names say DRY RUN. It is written through the same post and read back like any program (joint
targets and every Cartesian target across the parts).

The user loads it, runs it in T1 (manual reduced velocity) at reduced override with the cell clear, and records the
outcome (controller.record_dry_run). KUKA: the documents require new or modified programs to be tested first in T1,
where the programmed velocity is limited to 250 mm/s (KUKA System Software 5.5 Operating and Programming Instructions
for System Integrators, sections 3.5.3 and 3.8.1; Controller KR C2 edition2005 Operating Instructions, sections 5.5.3
and 5.8.1; Robot Programming 1, KUKA System Software 8, section 3.3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .. import controller, post
from . import program

DRY_JOINT_SPEED = 0.1          # fraction of the joint speed
DRY_LINEAR_MM_S = 50.0         # linear speed
WAYPOINT_DEG = 8.0             # largest joint offset from home
MIN_PARTS = 3

# joint offsets (degrees, joints 1 to 6) the waypoints cycle through, scaled by WAYPOINT_DEG
_PATTERN = [(1, 0, 0, 0, 0, 0), (1, 1, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0), (-1, 1, 0, 0, 0, 0), (-1, 0, 0, 0, 0, 0),
            (-1, -1, 0, 0, 0, 0), (0, -1, 0, 0, 0, 0), (1, -1, 0, 0, 0, 0)]


@dataclass
class DryRun:
    name: str
    files: List[str]
    text: str
    parts: int                  # program parts (the main program not counted)
    lines: int
    readback: List[str]
    signature: str
    dialect: str
    moves: int
    generation: Optional[str] = None      # KUKA controller generation the package was generated for

    def info(self) -> dict:
        return {"program": self.name, "parts": self.parts, "lines": self.lines, "moves": self.moves,
                "dialect": self.dialect, "generation": self.generation}


def dry_name(station) -> str:
    """DRY_RUN_<robot>, and for a KRL station _KRC2 or _KRC4: the package is generated per controller generation, so
    the files of two generations never share a name. A KRL name too long for the 24-character KRL rule (with its
    part suffix) becomes DRY_<robot>_KRC2, then DRY_<robot>_C2, then DRY_<robot cut>_C2."""
    r = "".join(c if c.isalnum() else "_" for c in station.robot)
    name = "DRY_RUN_" + r
    if controller.needs_generation(controller.native_dialect(station.robot)):
        prof = controller.of_station(station)
        g = prof.get("generation")
        if g:
            name += "_" + "".join(c for c in str(g) if c.isalnum())
        # a KRL name has at most post.KRL_NAME_MAX (24) characters, the part names too (KUKA System Software 5.5
        # Operating and Programming Instructions for System Integrators, section 10.3.3; Robot Programming 2, KUKA
        # System Software 8.5, section 8.2.1): shorten the name until a part name of up to 9 parts fits
        tpl = str(prof.get("module_naming") or "{name}_p{k}")
        room = post.KRL_NAME_MAX - len(tpl.format(name="", k=9))
        gs = "".join(c for c in str(g or "") if c.isalnum())
        for cand in (name, "DRY_" + r + ("_" + gs if gs else ""),
                     "DRY_" + r + ("_" + gs.replace("KR", "") if gs else "")):
            if len(cand) <= room:
                return cand
        tail = "_" + gs.replace("KR", "") if gs else ""
        return "DRY_" + r[:max(1, room - 4 - len(tail))] + tail
    return name


def records(station, robot, n_moves: int) -> List[post.Rec]:
    """The test program: header comments, reduced speed, n_moves alternating joint and linear moves around home. A
    linear move goes to the neighbouring waypoint of the pattern, a few degrees of joint travel."""
    home = np.asarray(program.HOME.get(station.robot, [0.0] * robot.dof), dtype=float)
    lo, hi = np.asarray(robot.lower, float), np.asarray(robot.upper, float)
    pat = [np.clip(home + np.radians(WAYPOINT_DEG) * np.array(list(v) + [0] * (robot.dof - 6))[:robot.dof], lo, hi)
           for v in _PATTERN]
    keep = robot.tcp_offset
    robot.tcp_offset = np.eye(4)                 # no tool: the program is posted for tool0
    try:
        poses = [np.asarray(robot.tcp(q), float) for q in pat]
    finally:
        robot.tcp_offset = keep
    prof = controller.of_station(station)
    recs = [post.Rec("start", {"name": dry_name(station)})]
    for t in ["DRY RUN: controller limit test package, not a production program",
              "no tool, no spindle, no water: joint and linear moves of at most {:g} deg around the home pose, "
              "{:g} percent joint speed, {:g} mm/s".format(WAYPOINT_DEG, DRY_JOINT_SPEED * 100, DRY_LINEAR_MM_S),
              "limits under test: max_lines {}, max_bytes {}, part names {}{}".format(
                  prof.get("max_lines"), prof.get("max_bytes"), prof.get("module_naming"),
                  ", controller generation {}".format(prof["generation"]) if prof.get("generation") else ""),
              "run in T1 (manual reduced velocity, at most 250 mm/s) at reduced override with the cell clear; "
              "expected: the main program calls every part in order"]:
        recs.append(post.Rec("comment", {"text": t}))
    recs.append(post.Rec("speed", {"joint": DRY_JOINT_SPEED, "linear": DRY_LINEAR_MM_S}))
    recs.append(post.Rec("movej", {"q": home.tolist()}))
    for k in range(n_moves):
        j = k % len(pat)
        if k % 2:
            recs.append(post.Rec("movel", {"q": pat[j].tolist(), "pose": poses[j].tolist(), "v": DRY_LINEAR_MM_S}))
        else:
            recs.append(post.Rec("movej", {"q": pat[j].tolist()}))
    recs.append(post.Rec("movej", {"q": home.tolist()}))
    recs.append(post.Rec("end"))
    return recs


def build(station, robot, dialect: Optional[str] = None) -> DryRun:
    """Build and read back the dry run package for the station's controller profile. Raises ControllerError when the
    dialect is not split by a profile or the profile has no limit to test."""
    dialect = dialect or controller.native_dialect(station.robot)
    if not controller.uses_limits(dialect):
        raise controller.ControllerError("lithocam posts {} programs as one file: there is no limit to dry-run".format(
            dialect))
    prof = controller.of_station(station)
    if controller.generation_missing(prof):
        raise controller.ControllerError(controller.generation_message(prof))
    if not prof.get("max_lines") and not prof.get("max_bytes"):
        raise controller.ControllerError("the profile has no limit to test: set max_lines or max_bytes first")
    from . import pagebundle               # round 9: the dry run pages too, with or without a path: a cited source
    why = pagebundle.source_refusal(dialect, *pagebundle.limit_source(station, dialect, {}))
    if why:
        raise controller.ControllerError(why.replace("not posted: ", "", 1))
    lim = int(prof.get("max_lines") or 0)
    n = max(int(MIN_PARTS * (lim or 400) * 1.1), 60)
    for _ in range(8):
        recs = records(station, robot, n)
        try:
            # bundle_header: the package is saved as a program folder (studio.pagebundle) and keeps room for its header
            done = program.write_checked(station, robot, recs, dialect, production=False, bundle_header=True)
        except program.PostRefused as e:
            raise controller.ControllerError("the dry run could not be posted: {}".format(e)) from None
        if len(done.files) - 1 >= MIN_PARTS:
            return DryRun(dry_name(station), done.files, done.text, len(done.files) - 1, done.text.count("\n"),
                          done.readback, controller.signature(prof), dialect, n, prof.get("generation"))
        n = int(n * 1.5) + 10
    raise controller.ControllerError("the dry run did not split into {} parts at these limits".format(MIN_PARTS))
