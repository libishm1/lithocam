# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Marker for a test that needs the compiled core (_lithocam) inside the test, not at import.

    from needs_core import needs_core

    @needs_core
    def test_...():

The test is skipped, with the reason, when the core does not load and LITHOCAM_CORE is unset, as conftest.py skips a
module whose import needs the core. A core that LITHOCAM_CORE names but that does not load stays an error."""
import os

import pytest

try:
    from lithocam.studio.core import lc  # noqa: F401
    HAVE_CORE = True
except ImportError:
    HAVE_CORE = False

needs_core = pytest.mark.skipif(not HAVE_CORE and not os.environ.get("LITHOCAM_CORE"),
                                reason="_lithocam core not built and LITHOCAM_CORE not set (bindings/README.md)")
