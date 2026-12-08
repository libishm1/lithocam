import math, numpy as np
from lithocam import statue as S

def old(D, K):
    for a in range(3):
        D = S._edt_pass(D, K, a)
    return D

def _numpy_only(D):
    for axis in range(3):
        D = S._edt_axis_exact(D, axis)
    return D


def _core_fn():
    return S._core_edt()


def _case(shape, p, K, seed):
    r = np.random.default_rng(seed)
    mark = r.random(shape) < p
    big = np.float32((K + 1) ** 2)
    D = np.where(mark, np.float32(0), big).astype(np.float32)
    o = old(D, K)
    assert np.array_equal(o, S._edt_sq(D))
    assert np.array_equal(o, _numpy_only(D))
    fn = _core_fn()
    if fn is not None:
        assert np.array_equal(o, fn(D)) and fn(D).dtype == np.float32

def test_edt_exact_matches_windowed_random():
    for i, (shape, p, K) in enumerate([((9, 11, 7), 0.05, 3), ((13, 6, 10), 0.3, 20), ((20, 20, 20), 0.002, 5),
                                       ((5, 4, 3), 0.0, 2), ((1, 8, 8), 0.1, 4), ((17, 9, 12), 0.5, 1)]):
        _case(shape, p, K, i)

def test_edt_exact_matches_windowed_statue_sized_sample():
    r = np.random.default_rng(7)
    g = np.zeros((90, 80, 70), bool)
    c = np.stack(np.meshgrid(*[np.arange(s) for s in g.shape], indexing="ij"), -1)
    g |= np.linalg.norm(c - np.array([45, 40, 35]), axis=-1) < 20
    g |= r.random(g.shape) < 0.001
    K = 12
    big = np.float32((K + 1) ** 2)
    D = np.where(g, np.float32(0), big).astype(np.float32)
    o = old(D, K)
    assert np.array_equal(o, S._edt_sq(D))
    assert np.array_equal(o, _numpy_only(D))
    fn = _core_fn()
    if fn is not None:
        assert np.array_equal(o, fn(D)) and fn(D).dtype == np.float32


def test_edt_core_equals_numpy_fallback(monkeypatch):
    r = np.random.default_rng(11)
    D = np.where(r.random((23, 19, 17)) < 0.03, np.float32(0), np.float32(169)).astype(np.float32)
    a = S._edt_sq(D)
    monkeypatch.setattr(S, '_core_edt', lambda: None)
    assert np.array_equal(a, S._edt_sq(D))


def test_bound_grid_cache_hits_equal_a_fresh_build_and_are_independent_copies():
    """StockModel._bound_grid keeps the last grids in an LRU cache (stock_guard._BOUND_CACHE): a hit must give the
    values a fresh build gives, as frozen arrays (a caller cannot write into one, so it cannot change the next hit)."""
    import pytest
    pytest.importorskip("lithocam.studio.core")
    from lithocam.sdfstock import SdfStock
    from lithocam.studio import stock_guard as SG
    SG._BOUND_CACHE.clear()
    st = SdfStock.from_box([-20.0, -20.0, 0.0], [20.0, 20.0, 30.0], 4.0)
    m1 = SG.StockModel(st.sdf, st.origin, st.cell, st.band)
    # the bound grid is built on its first read, not by the constructor (239a577: a digest does not build it)
    m1._bound_grid(m1.stone)
    assert len(SG._BOUND_CACHE) >= 1
    fresh = m1._bound_grid_build(np.pad(m1.stone, m1.pad))
    first = m1._bound_grid(m1.stone)                               # a hit
    second = m1._bound_grid(m1.stone)                              # another hit
    # since 239a577 the cached arrays are frozen and shared (stock_guard._frozen_grid), not copied per hit: a caller
    # cannot write into them, so no caller can change the next hit
    for a, b, c in zip(fresh, first, second):
        if isinstance(a, np.ndarray):
            assert np.array_equal(a, b) and np.array_equal(a, c) and not b.flags.writeable and not c.flags.writeable
        else:
            assert a == b == c
    with pytest.raises(ValueError):
        first[0][...] = -1.0                                       # a caller cannot write into a hit
    with pytest.raises(ValueError):
        first[1][...] = ~first[1]
    third = m1._bound_grid(m1.stone)
    assert np.array_equal(third[0], fresh[0]) and np.array_equal(third[1], fresh[1])
    m2 = SG.StockModel(st.sdf, st.origin, st.cell, st.band)       # a second model of the same stone: the cache
    assert np.array_equal(m2.g, fresh[0]) and np.array_equal(m2.hot, fresh[1]) and m2.border_lb == fresh[2]
    assert not m2.g.flags.writeable and not m2.hot.flags.writeable


def _need_core_edt():
    import pytest
    pytest.importorskip("lithocam.studio.core")
    from lithocam.studio.core import lc
    if not hasattr(lc, "edt_sq_3d"):
        pytest.skip("this core has no edt_sq_3d")
    return lc.edt_sq_3d


def test_the_core_edt_is_found_and_used(monkeypatch):
    """With a core that has edt_sq_3d, _core_edt returns it and _edt_sq calls it (the tests above compare it with the
    numpy code only when it is there: without this one they could all be numpy against numpy)."""
    fn = _need_core_edt()
    monkeypatch.delenv("LITHOCAM_EDT_CORE", raising=False)
    assert S._core_edt() is fn
    used = []
    monkeypatch.setattr(S, "_core_edt", lambda: (lambda D: used.append(D.shape) or fn(D)))
    D = np.where(np.random.default_rng(3).random((9, 8, 7)) < 0.1, np.float32(0), np.float32(49)).astype(np.float32)
    assert np.array_equal(S._edt_sq(D), _numpy_only(D)) and used == [(9, 8, 7)]
    monkeypatch.undo()
    monkeypatch.setenv("LITHOCAM_EDT_CORE", "0")
    assert S._core_edt() is None                                   # the switch turns it off


def test_costs_at_or_above_the_core_infinity_take_the_numpy_path(monkeypatch):
    """Costs of 5e29 or more (the core's infinity) go to the numpy lower envelope, and give its values."""
    fn = _need_core_edt()
    monkeypatch.delenv("LITHOCAM_EDT_CORE", raising=False)
    used = []
    monkeypatch.setattr(S, "_core_edt", lambda: (lambda D: used.append(1) or fn(D)))
    r = np.random.default_rng(5)
    D = np.where(r.random((11, 9, 8)) < 0.05, np.float32(0), np.float32(1e30)).astype(np.float32)
    D[0, 0, 0] = 0.0
    got = S._edt_sq(D)
    assert not used and np.array_equal(got, _numpy_only(D))
    D2 = D.copy()
    D2[D2 > 1] = np.float32(4e29)                                  # just under the limit: the core
    assert np.array_equal(S._edt_sq(D2), _numpy_only(D2)) and used == [1]
