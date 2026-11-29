# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam worker processes (SP3, decisions D14 and D15).

`python -m lithocam.worker` runs one worker: CAM generation, band planning and collision batches for a station it
keeps loaded, behind a versioned protocol (protocol.py: JSON frames over stdio, binary attachments with a digest).
pool.Pool starts and supervises the workers (crash restart, one retry, cancel, a memory cap, at most 8);
studio.parallel feeds them from program.expand. LITHOCAM_WORKERS=1 keeps everything in the calling process.

This package imports nothing heavy at import time: the worker process moves its protocol stream away from fd 1
before numpy, the core or Tesseract load."""
from .protocol import PROTOCOL  # noqa: F401
