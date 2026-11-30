# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Entry point of the frozen lithocam studio (PyInstaller). It adds nothing to the studio.

  lithocam-studio [studio options]   runs lithocam.launcher.main (what the wheel's console script runs)
  lithocam-studio --selfcheck        imports the optional parts inside the frozen app and prints one line each;
                                     exit 0 only when every part this build ships imports
  lithocam-studio -m MODULE [args]   runs MODULE like `python -m`. The studio starts its worker processes with
                                     [sys.executable, "-m", "lithocam.worker"]; in a frozen app sys.executable is
                                     this program, so the -m form has to work.
"""
import multiprocessing
import os
import runpy
import sys


def selfcheck() -> int:
    bad = 0
    parts = [("lithocam core", "lithocam._lithocam"), ("cutter-guard query", "lithocam._lithocam_meshquery"),
             ("Qt3D", "PySide6.Qt3DExtras"), ("numpy", "numpy"), ("OpenCascade (OCP)", "OCP.TopoDS")]
    if sys.platform == "win32":      # the Linux build ships without Tesseract (docs/PLATFORMS.md, Known limit)
        parts.append(("tesseract", "tesseract_robotics.tesseract_environment"))
    for label, mod in parts:
        try:
            __import__(mod)
            print("selfcheck ok    {}".format(label), flush=True)
        except Exception as e:     # noqa: BLE001
            bad += 1
            print("selfcheck FAIL  {}: {!r}".format(label, e), flush=True)
    if sys.platform != "win32":
        print("selfcheck note  tesseract is not part of the Linux build", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if not os.environ.get("LITHOCAM_CELLS"):
        # the studio looks for cells/ at the bundle root when frozen; the wheel's copy is inside the package
        _cells = os.path.join(getattr(sys, "_MEIPASS", os.path.dirname(sys.executable)), "lithocam", "cells")
        if os.path.isdir(_cells):
            os.environ["LITHOCAM_CELLS"] = _cells
    if len(sys.argv) >= 3 and sys.argv[1] == "-m":
        mod = sys.argv[2]
        sys.argv = [mod] + sys.argv[3:]
        runpy.run_module(mod, run_name="__main__", alter_sys=True)
        sys.exit(0)
    if "--selfcheck" in sys.argv[1:]:
        sys.exit(selfcheck())
    from lithocam.launcher import main
    sys.exit(main())
