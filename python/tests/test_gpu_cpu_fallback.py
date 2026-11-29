# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The GPU module's CPU fallback for the Z-map is the threaded C++ kernel (docs/GPU.md, the 3x rule's reference).
Never touches a GPU: force_cpu=True."""
import pytest

np = pytest.importorskip("numpy")

from lithocam.gpu import zmap as Z  # noqa: E402
from lithocam.studio import core  # noqa: E402

lc = core.lc


def _passes(n=40, m=400):
    rng = np.random.default_rng(5)
    out = []
    for k in range(n):
        xs = np.linspace(-20, 20, m)
        z = -2.0 + np.sin(xs / 3.0 + k) + rng.uniform(-0.01, 0.01, m)
        ps = []
        for x, zz in zip(xs, z):
            p = lc.CLPoint()
            p.x, p.y, p.z, p.contact = float(x), -20.0 + k, float(zz), True
            ps.append(p)
        out.append(ps)
    return out


@pytest.mark.skipif(not hasattr(lc, "cut_passes_threaded"), reason="core without cut_passes_threaded")
@pytest.mark.parametrize("kind", ["Ball", "Flat"])
def test_fallback_is_threaded_kernel_and_equals_serial(kind, monkeypatch):
    monkeypatch.setenv("LITHOCAM_THREADS", "4")
    c = lc.Cutter()
    c.kind, c.radius = getattr(lc.CutterKind, kind), 3.0
    passes = _passes()
    calls = []
    real = lc.cut_passes_threaded
    monkeypatch.setattr(lc, "cut_passes_threaded", lambda *a: (calls.append(a[-1]), real(*a))[1], raising=False)
    za = lc.make_stock(-25, 25, -25, 65, 0.25, 0.0)
    zb = lc.make_stock(-25, 25, -25, 65, 0.25, 0.0)
    info = {}
    Z.cut_passes(za, c, passes, force_cpu=True, info=info)
    lc.cut_passes(zb, c, passes)
    assert info["device"] == "cpu"
    assert calls == [4]
    assert np.array_equal(np.asarray(za.z), np.asarray(zb.z))
