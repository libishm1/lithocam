# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.brep: exact B-rep geometry behind a backend-neutral interface (docs/BREP_WORKER.md).

    from lithocam import brep
    b = brep.connect()                 # a worker process; the kernel never loads into the caller
    d = b.open("part.step")            # DocInfo, or Fail ("FAIL <reason>")
    t = b.tessellate(d.doc, 0.05)      # vertices, triangles, face_id per triangle
    r = b.ruled(d.doc)                 # lithocam.ruled's RuledReport JSON through the interface
    b.shutdown()

Importing this package loads no geometry kernel. Backend 1 is OpenCASCADE through OCP (lithocam.brep.occ).
"""
from .api import (BRep, CALLS, DEFAULT_ANGLE_RAD, DEFAULT_CHORD_MM, DirectBRep, InputError, connect,
                  load_backend)
from .results import Fail

__all__ = ["BRep", "CALLS", "DEFAULT_ANGLE_RAD", "DEFAULT_CHORD_MM", "DirectBRep", "Fail", "InputError", "connect",
           "load_backend", "available"]


def available(python: str = "") -> bool:
    """True when the OCP backend can load in this process (python empty) or in the given interpreter."""
    import importlib.util  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    if not python:
        return importlib.util.find_spec("OCP") is not None
    try:
        return subprocess.run([python, "-c", "import OCP"], capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
