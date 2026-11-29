# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""python -m lithocam.worker: one worker process (lithocam.worker.server)."""
import sys

from .server import main

if __name__ == "__main__":
    sys.exit(main())
