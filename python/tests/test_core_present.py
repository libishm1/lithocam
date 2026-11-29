# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Without the core the core tests skip; with LITHOCAM_CORE set the core must load, so a broken or missing build there
fails here instead of hiding behind those skips."""
import os

import pytest


@pytest.mark.skipif(not os.environ.get("LITHOCAM_CORE"), reason="LITHOCAM_CORE not set")
def test_core_loads_when_lithocam_core_is_set():
    from lithocam.studio.core import lc
    assert hasattr(lc, "make_stock") and hasattr(lc, "drop_cutter")
