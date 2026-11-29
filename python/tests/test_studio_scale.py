# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The studio window's layout at the display scales of Windows: 100, 125 and 150 percent. The scale is fixed per
process (QT_SCALE_FACTOR), so each runs studio_layout_check.py in a process of its own and reads its faults: the
window fits the logical sizes 1366 x 768 and 1536 x 864, nothing in the toolbar or on a Properties page overlaps or
is cut, the progress strip's title keeps its first words (at 125 percent a description lay over "Name" and the
title read "Generat...")."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
if not os.environ.get("LITHOCAM_CORE"):
    try:
        from lithocam.studio.core import lc  # noqa: F401
    except ImportError:
        pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

HERE = Path(__file__).parent


@pytest.mark.parametrize("scale", ["1", "1.25", "1.5"])
def test_nothing_overlaps_or_is_cut_at_the_display_scales(scale):
    env = dict(os.environ)
    env.update({"QT_SCALE_FACTOR": scale, "QT_ENABLE_HIGHDPI_SCALING": "0", "QT_QPA_PLATFORM": "offscreen",
                "QT_FONT_DPI": "96"})
    src = str(HERE.parent / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "") if env.get("PYTHONPATH") else src
    run = subprocess.run([sys.executable, str(HERE / "studio_layout_check.py")], env=env, capture_output=True,
                         text=True, timeout=900)
    lines = [ln for ln in run.stdout.splitlines() if ln.startswith("{")]
    assert run.returncode == 0 and lines, (run.returncode, run.stdout[-2000:], run.stderr[-2000:])
    out = json.loads(lines[-1])
    assert abs(out["dpr"] - float(scale)) < 1e-6                 # the scale took effect
    assert out["checked"] > 100, out
    assert not out["faults"], out["faults"][:20]
