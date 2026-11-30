# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Regression: linkplan._program_points held a dangling Tesseract waypoint (use after free; segfault on Linux,
access violation on Windows). Runs in a subprocess so a crash fails the test instead of killing pytest."""
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("tesseract_robotics", reason="tesseract-robotics not installed")

CELLS = Path(__file__).resolve().parents[2] / "cells"

SCRIPT = r'''
import gc, os, sys
from pathlib import Path
import numpy as np
cells = Path(sys.argv[1])
os.environ.setdefault("TESSERACT_RESOURCE_PATH", str(cells.parent))
from tesseract_robotics.tesseract_command_language import (CompositeInstruction, InstructionPoly_wrap_MoveInstruction,
    JointWaypoint, MoveInstruction, MoveInstructionType_FREESPACE, WaypointPoly_wrap_JointWaypoint)
from tesseract_robotics.tesseract_common import FilesystemPath, GeneralResourceLocator, ManipulatorInfo
from tesseract_robotics.tesseract_environment import Environment
from lithocam.linkplan import _program_points
env = Environment()
assert env.init(FilesystemPath(str(cells / "ur10e.urdf")), FilesystemPath(str(cells / "ur10e.srdf")),
                GeneralResourceLocator())
names = list(env.getKinematicGroup("manipulator").getJointNames())
mi = ManipulatorInfo()
mi.tcp_frame, mi.manipulator, mi.working_frame = "tool0", "manipulator", "base_link"
p = CompositeInstruction("DEFAULT")
p.setManipulatorInfo(mi)
qs = [np.array([0.1 * k, -1.57, 1.57, -1.57, -1.57, 0.0]) for k in range(8)]
for q in qs:
    w = WaypointPoly_wrap_JointWaypoint(JointWaypoint(names, q))
    p.append(InstructionPoly_wrap_MoveInstruction(MoveInstruction(w, MoveInstructionType_FREESPACE, "DEFAULT")))

def churn():
    gc.collect()
    junk = [[np.full(64, 7.0) for _ in range(200)] for _ in range(20)]
    return junk

pts = _program_points(p, _between=churn)
assert len(pts) == len(qs)
for a, b in zip(pts, qs):
    assert np.allclose(a, b), (a, b)
print("OK")
'''


def test_program_points_survives_heap_churn(tmp_path):
    script = tmp_path / "uaf.py"
    script.write_text(SCRIPT, encoding="utf-8")
    src = str(Path(__file__).resolve().parents[1] / "src")
    import os
    env = dict(os.environ)
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, str(script), str(CELLS)], capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, (r.returncode, r.stdout[-500:], r.stderr[-1500:])
    assert "OK" in r.stdout
