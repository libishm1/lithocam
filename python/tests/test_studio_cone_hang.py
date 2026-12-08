# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Task 102 (2026-12-07): on Linux (PySide6 6.12.1, offscreen) Studio() hung at 100 % CPU while it drew the tool cone
of the cell: the cone lines were built under a holder entity that already carried a QTransform, and mat.effect() in
view3d.unlit_material never returned. The TCP handle and the wire-saw line were built the same way.

Each check runs in a child process with a 60 s limit, so a hang fails the test instead of stopping the suite."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

LIMIT_S = 60

CHILD = r'''
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.Qt3DCore import Qt3DCore
from lithocam.studio import app as A
A.offscreen_guard()
app = QApplication.instance() or QApplication([])
from lithocam.studio import cell_setup as CS
w = A.Studio()                                  # the default cell shows the tool-direction rule's cone
v = w.view
shown = CS.display(w.station)
assert shown["cones"], "the default cell shows no cone: the test no longer covers the cone"
assert v._cone_tf is not None
# one line entity for all the cones, placed by its own transform, under a plain holder (no component) on the root
holders = [e for e in v._ents["cell"] if any(v._cone_tf in c.components() for c in e.findChildren(Qt3DCore.QEntity))]
assert len(holders) == 1 and holders[0].parent() is v.root and not list(holders[0].components())
cone = [c for c in holders[0].findChildren(Qt3DCore.QEntity) if v._cone_tf in c.components()]
assert len(cone) == 1
n = sum(len(np.asarray(CS.cone_segments(a, h)).reshape(-1, 2, 3)) for a, h, _ in shown["cones"])
assert len(cone[0].colours) == n, (len(cone[0].colours), n)
T = np.eye(4)
T[:3, 3] = [0.5, 0.2, 0.4]
v.update_robot({}, T)                           # the cones stand at the tool tip
assert abs(v._cone_tf.matrix().row(0).w() - 0.5) < 1e-6 and abs(v._cone_tf.matrix().row(2).w() - 0.4) < 1e-6
print("CONE_OK", flush=True)
v.show_gizmo(True)                              # the TCP handle: lines under a holder, drawn on top
v.highlight_gizmo(("axis", 0))
g = v._ents["gizmo"][0]
assert v._gizmo_tf in g.components()
print("GIZMO_OK", flush=True)
from lithocam import endeffector as E
v.set_end_effector(E.load(E.LIBRARY / "bow_saw_truss_kr120.json"), wire_diameter_mm=7.0)   # the wire line
assert v._tool_tf in v._ents["tool"][0].components()
print("WIRE_OK", flush=True)
w.close()
print("STUDIO_OK", flush=True)
'''


def test_the_studio_with_a_cone_a_handle_and_a_wire_saw_finishes_within_60_s():
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([p for p in (env.get("PYTHONPATH", ""), src) if p])
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        r = subprocess.run([sys.executable, "-X", "faulthandler", "-c", CHILD], env=env, capture_output=True,
                           text=True, timeout=LIMIT_S)
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        pytest.fail("Studio() did not finish within {} s (hang); last output: {}".format(LIMIT_S, out[-600:]))
    tail = (r.stdout + r.stderr)[-1500:]
    assert r.returncode == 0, tail
    for mark in ("CONE_OK", "GIZMO_OK", "WIRE_OK", "STUDIO_OK"):
        assert mark in r.stdout, (mark, tail)
