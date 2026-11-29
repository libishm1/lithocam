# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Executable mirrors of lean/Lithocam/ScallopApprox.lean: lithocam's stepover (studio local_stepover at zero
curvature; C++ max_stepover when the extension is built) is the exact bound, the shortcut 2 sqrt(2 R h) overstates it
by 1 / sqrt(1 - h / (2R)), and a stepover at the shortcut leaves a scallop above h."""
import math

import pytest
from needs_core import needs_core  # noqa: E402

np = pytest.importorskip("numpy")


def _scallop(R, s):
    return R - math.sqrt(R * R - s * s / 4)


def _cases():
    rng = np.random.default_rng(3)
    for R in (0.5, 1.5, 3.0, 6.0, 10.0):
        for h in rng.uniform(1e-4, 0.45, 6) * R:
            yield R, float(h)


@needs_core
def test_maxStepover_eq_radicand_and_le_approx():
    from lithocam.studio.ops import local_stepover
    for R, h in _cases():
        s = local_stepover(R, h, 0.0)
        assert s == pytest.approx(2 * math.sqrt(R ** 2 - (R - h) ** 2), rel=1e-12)
        assert s <= 2 * math.sqrt(2 * R * h)


@needs_core
def test_stepover_exact_over_approx_and_the_shortcut_overcuts():
    from lithocam.studio.ops import local_stepover
    for R, h in _cases():
        s, sa = local_stepover(R, h, 0.0), 2 * math.sqrt(2 * R * h)
        assert s / sa == pytest.approx(math.sqrt(1 - h / (2 * R)), rel=1e-12)
        assert _scallop(R, s) == pytest.approx(h, rel=1e-9)
        assert _scallop(R, sa) > h


def test_cpp_max_stepover_matches_when_built():
    lc = pytest.importorskip("_lithocam")
    if not hasattr(lc, "max_stepover"):
        pytest.skip("extension without max_stepover")
    for R, h in _cases():
        assert lc.max_stepover(R, h) == pytest.approx(2 * math.sqrt(R ** 2 - (R - h) ** 2), rel=1e-12)
        assert lc.max_stepover(R, h) <= 2 * math.sqrt(2 * R * h)
