# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
import sys

from .progress_ui import start_splash

_splash = start_splash(sys.argv)       # a status line on screen before the heavy imports of the studio
from .app import main  # noqa: E402

sys.exit(main(splash=_splash))
