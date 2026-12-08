# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The floor of a roughing setup (statue.Floor, statue.rough_setup, planner round 10 stage 2 row 2): a height map in
the setup frame that the tool tip never goes under. A cut the floor takes out leaves its stone in the chain's stock
and out of the swept boxes; without a floor the moves and the stock are what they were; the floor is part of the
setups text (file and sha256), so the chain's key and the roughing record's chain identity carry it, and a missing or
changed file refuses."""
import hashlib
import math

import numpy as np
import pytest

from lithocam import statue as S
from lithocam.sdfstock import SdfStock
from lithocam.studio import statue_ops as SO

BLANK = ([-100.0, -100.0, 0.0], [100.0, 100.0, 120.0])
RHO, FLUTE, CELL, STEPDOWN, STEPOVER = 10.0, 45.0, 6.0, 25.0, 16.0


def _box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    F = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
                  [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    return V, F


def _pocket_part():
    return S.merge_meshes(_box([-100, -100, 0], [100, 100, 20]), _box([-100, -100, 0], [-70, 100, 120]),
                          _box([70, -100, 0], [100, 100, 120]))


def _rough(table=30.0, tilt=0.0, stepdown=STEPDOWN, **kw):
    V, F = _pocket_part()
    st = SdfStock.from_box(BLANK[0], BLANK[1], CELL)
    cutter = S.Cutter("flat", RHO, RHO, FLUTE, RHO, 80.0)
    ax = S.facing_axis(table, tilt, 180.0)
    r = S.rough_setup(V, F, S.Setup(table, tilt, ax, S.frame_z(ax)), st, cutter, stepdown, STEPOVER, 3.0, 20.0, CELL,
                      **kw)
    return st, r


def _digest(moves, st):
    h = hashlib.sha256()
    for m in moves:
        h.update(m[0].encode())
        h.update((np.round(np.asarray(m[1], float), 9) + 0.0).tobytes())
        h.update((np.round(np.asarray(m[2], float), 9) + 0.0).tobytes())
    h.update(np.ascontiguousarray(st.sdf).tobytes())
    return h.hexdigest()


def _same(a, b):
    return len(a) == len(b) and all(x[0] == y[0] and np.array_equal(x[1], y[1]) and np.array_equal(x[2], y[2])
                                    for x, y in zip(a, b))


def _band_floor(r, x0, x1, level):
    """A floor on the lattice of r's grid: `level` on the pixels whose x' lies in [x0, x1], none elsewhere."""
    g = r.row_cuts[0]
    z = np.full(g.shape, -np.inf)
    xs = g.lo[0] + g.cell * np.arange(g.shape[0])
    z[(xs >= x0) & (xs <= x1), :] = level
    return S.Floor(g.lo.copy(), g.cell, z)


def test_no_floor_gives_the_moves_and_the_stock_of_before():
    """floor None: the cutting moves and the stock values of d2d9947 (the commit before the argument), bit for bit
    on a setup from above; a floor that holds no height anywhere changes nothing either, also on a tilted setup.
    The digest of all moves was a8ace560... at d2d9947 and up to 29c7fc6. Since 2026-11-29 a rapid towards a cut
    ends over the standing stock, not 2 mm over the level (tests/test_rough_ends.py), so the ends of those rapids
    differ: the cutting moves and the stock are held to their digests of 29c7fc6, all moves to the digest of the
    commit that made the change. Since round 11, rind, the gouge margin is exact, a link at the level tests every
    square it passes and boundary passes visit what the carve claims: all three digests are those of that commit
    (the rule of before still gives the old ones: tests/test_rough_margin.py)."""
    st, r = _rough(floor=None)
    assert len(r.moves) == 141
    h = hashlib.sha256()
    for m in r.moves:
        if m[0] in ("feed", "plunge"):
            h.update(m[0].encode())
            h.update((np.round(np.asarray(m[1], float), 9) + 0.0).tobytes())
    assert h.hexdigest() == "497ea046b1961530bd69208f76d01ff9d78e8a120d68714cd409a069ea27d177"
    assert hashlib.sha256(np.ascontiguousarray(st.sdf).tobytes()).hexdigest() == \
        "e49dcecd04c4e15cd324e9c2a5cb77ecb808f493a20397bc401d7d2291e0ac1f"
    assert _digest(r.moves, st) == "50c00d3107ddc4cd8e78de3fe76326cae679e42bc899496144f1563ec560b472"
    assert r.floor_skipped_mm2 is None and "floor_skipped_cm2" not in r.report()
    for tilt in (0.0, 60.0):
        st0, r0 = _rough(tilt=tilt)
        g = r0.row_cuts[0]
        st1, r1 = _rough(tilt=tilt, floor=S.Floor(g.lo, g.cell, np.full(g.shape, -np.inf)))
        assert len(r0.moves) > 50 and _same(r0.moves, r1.moves)
        assert st0.sdf.tobytes() == st1.sdf.tobytes()
        assert r1.floor_skipped_mm2 == 0.0


def test_the_tip_never_goes_under_the_floor_and_the_stone_stays():
    """A floor one level under the stock top over a 60 mm band: no move of the setup has its tip under it there,
    the cuts beside the band are the cuts of before, the band's stone under the floor stays stone in the stock and
    reads as stone in the swept boxes, and the area the floor keeps the tip from is counted."""
    st0, r0 = _rough()
    zs = sorted({round(float(m[1][2]), 6) for m in r0.moves if m[0] == "feed"}, reverse=True)
    assert len(zs) >= 3
    keep = zs[0]                                       # the top level is still cut, the levels under it are not
    fl = _band_floor(r0, -30.0, 30.0, keep)
    st1, r1 = _rough(floor=fl)
    g = r1.row_cuts[0]
    R = r1.setup.frame
    Fz = fl.at(g)
    # every move end, and every point of a feed or plunge move, is at or over the floor of its pixel
    for a, b in zip(r1.moves, r1.moves[1:]):
        pa, pb = np.asarray(a[1], float) @ R.T, np.asarray(b[1], float) @ R.T
        n = max(int(math.ceil(float(np.linalg.norm(pb - pa)) / (0.25 * g.cell))), 1)
        P = pa[None] + (pb - pa)[None] * np.linspace(0.0, 1.0, n + 1)[:, None]
        i, j, ok = g.ij(P[:, :2])
        assert np.all(P[ok, 2] >= Fz[i[ok], j[ok]] - 1e-9), (a, b)
    low1 = [m for m in r1.moves if m[0] == "feed" and float(m[1][2]) < keep - 1e-6]
    assert low1 and all(abs(float((np.asarray(m[1]) @ R.T)[0])) > 30.0 for m in low1)
    assert r1.floor_skipped_mm2 > 0 and r1.report()["floor_skipped_cm2"] > 0
    assert r1.cut_area_mm2 < r0.cut_area_mm2
    # the stone: a point in the band's middle, under the floor and over the part, is carved without the floor and
    # stays stone with it; farther from the band than the tool's footprint reaches the stock is carved as before
    mid = np.array([0.0, 0.0, 0.5 * (zs[1] + keep)]) @ R

    def stone(st, p):
        return bool(st.sdf[tuple(np.rint((p - st.origin) / st.cell).astype(int))] < 0)
    assert not stone(st0, mid) and stone(st1, mid)
    idx = np.argwhere(np.ones(st0.sdf.shape, bool))
    far = np.abs(((st0.origin + idx * st0.cell) @ R.T)[:, 0]) > 30.0 + 1.08 * RHO + 2 * CELL
    s0, s1 = (st0.sdf < 0)[tuple(idx[far].T)], (st1.sdf < 0)[tuple(idx[far].T)]
    assert np.array_equal(s0, s1) and int((~s0).sum()) > 1000
    assert int((st1.sdf < 0).sum()) > int((st0.sdf < 0).sum()) + 500        # the band's stone is kept
    # the swept boxes (the stone model's credit) hold nothing of the floored cuts
    b0, b1 = r0.swept[1], r1.swept[1]
    q = (mid @ R.T)[None]
    assert b0.depth(q, 18.0)[0] > 5.0 and b1.depth(q, 18.0)[0] == 0.0
    # the row pixels of the generated cuts say the same: no cut pixel under the floor
    for z, m in r1.row_cuts[2]:
        assert not (m & (Fz[:, ::r1.row_cuts[1]] > z + 1e-9)).any()


def test_a_floor_on_another_lattice_never_reads_lower():
    """The floor keeps its own pixel lattice. Read on a grid shifted by a part of a pixel it is, at every pixel
    whose centre lies inside the floored band, at least the band's height (the pixels around the centre count)."""
    g = S.Grid2(np.array([0.0, 0.0]), 6.0, (30, 20))
    z = np.full(g.shape, -np.inf)
    z[10:15, :] = 40.0
    fl = S.Floor(g.lo, g.cell, z)
    assert np.array_equal(fl.at(g), z)
    g2 = S.Grid2(np.array([-2.5, 1.7]), 6.0, (32, 22))
    A = fl.at(g2)
    xs = g2.lo[0] + 6.0 * np.arange(32)
    inside = (xs >= 60.0) & (xs <= 84.0)
    assert inside.sum() >= 4 and np.all(A[inside, 1:19] == 40.0)
    assert np.all(A[xs < 54.0 - 1e-9] == -np.inf) and np.all(A[xs > 90.0 + 1e-9] == -np.inf)


def test_a_floor_value_that_is_not_a_height_refuses():
    for bad in (np.nan, np.inf):
        z = np.full((4, 4), -np.inf)
        z[1, 1] = bad
        with pytest.raises(ValueError, match="not a height"):
            S.Floor([0.0, 0.0], 6.0, z)


# ------------------------------------------------------------------------------------------------ the setups text
def test_setups_text_carries_floor_and_stepdown(tmp_path):
    f = tmp_path / "floor9.npz"
    S.Floor([0.0, 0.0], 6.0, np.full((3, 3), -np.inf)).save(f)
    spec = SO.floor_text(str(f).replace("\\", "/"))
    assert spec.endswith("#" + hashlib.sha256(f.read_bytes()).hexdigest())
    text = "0,0; 30,90,floor={},stepdown=5; 60,70,stepdown=12.5".format(spec)
    su = SO.parse_setups(text)
    assert su[0] == (0.0, 0.0) and len(su) == 3                      # a plain setup is the pair it was
    assert su[1] == (30.0, 90.0, (("floor", spec), ("stepdown", 5.0)))
    assert su[2] == (60.0, 70.0, (("stepdown", 12.5),))
    hash(tuple(su))                                                   # plain data for the cache key
    again = SO.setups_text(su)
    assert SO.parse_setups(again) == su and SO.setups_text(SO.parse_setups(again)) == again
    assert SO.parse_setups("0,0; 30,90") == [(0.0, 0.0), (30.0, 90.0)]
    for bad in ("30,90,5", "30,floor=a#" + "0" * 64, "30,90,floor=nohash", "30,90,floor=a#abc",
                "30,90,stepdown=0", "30,90,stepdown=nan", "30,90,depth=3", "30,90,stepdown=5,stepdown=6", "30"):
        with pytest.raises(ValueError):
            SO.parse_setups(bad)
    with pytest.raises(ValueError):
        SO.floor_text("a,b.npz", "0" * 64)


class _Tool:
    id, diameter, flute_length, shank_diameter, stickout = "R20", 20.0, 45.0, 20.0, 80.0


def _chain(setups_text, monkeypatch, stepdown=STEPDOWN):
    monkeypatch.setattr(S, "cutter_from_tool", lambda tool, spindle=None, extension=(): S.Cutter(
        "flat", RHO, RHO, FLUTE, RHO, 80.0))
    V, F = _pocket_part()
    stock = dict(zip(("xmin", "ymin", "zmin"), BLANK[0]), **dict(zip(("xmax", "ymax", "zmax"), BLANK[1])))
    return SO._rough_chain(V[F], _Tool(), stock, SO.parse_setups(setups_text), stepdown, STEPOVER, 3.0, CELL, "",
                           0.0, 40.0, 20.0, CELL, 180.0)


def test_the_chain_reads_the_floor_from_its_text_and_refuses_a_missing_or_changed_file(tmp_path, monkeypatch):
    """The floor of a setup is named in the setups text by file and sha256. The chain planned from the text leaves
    the floored stone for the setup after it; the same text gives the same stock again (a new process: the cache
    cleared); another floor is another chain; a file that is gone or whose bytes changed is an error, also when the
    chain is in the cache."""
    monkeypatch.setattr(SO, "_CACHE", {})
    base = _chain("30,0; 120,60", monkeypatch)
    r0 = base["results"][0]
    zs = sorted({round(float(m[1][2]), 6) for m in r0.moves if m[0] == "feed"}, reverse=True)
    f = tmp_path / "floor0.npz"
    _band_floor(r0, -30.0, 30.0, zs[0]).save(f, note=np.array("test"))
    text = "30,0,floor={}; 120,60".format(SO.floor_text(str(f).replace("\\", "/")))
    ch = _chain(text, monkeypatch)
    assert ch is not base and ch["results"][0].floor_skipped_mm2 > 0
    assert ch["results"][0].cut_area_mm2 < r0.cut_area_mm2
    # the stone the floor kept is there for the next setup: it cuts more than it did after the unfloored setup
    assert ch["results"][1].cut_area_mm2 > base["results"][1].cut_area_mm2
    sdf = ch["stock"].sdf.copy()
    moves = [list(r.moves) for r in ch["results"]]
    assert _chain(text, monkeypatch) is ch                                      # the cache key holds the text
    SO._CACHE.clear()
    ch2 = _chain(text, monkeypatch)                                             # rebuilt from the text alone
    assert ch2 is not ch and ch2["stock"].sdf.tobytes() == sdf.tobytes()
    assert all(_same(a, b.moves) for a, b in zip(moves, ch2["results"]))
    # the per-setup stepdown is that setup's alone
    sd = _chain("30,0,stepdown=10; 120,60", monkeypatch)
    assert sd["results"][0].levels > base["results"][0].levels
    # a changed file: the stated hash no longer holds; the cached chain does not hide it
    _band_floor(r0, -30.0, 36.0, zs[0]).save(f)
    with pytest.raises(ValueError, match="has changed"):
        _chain(text, monkeypatch)
    f.unlink()
    with pytest.raises(ValueError, match="is missing"):
        _chain(text, monkeypatch)
    SO._CACHE.clear()
    with pytest.raises(ValueError, match="is missing"):
        _chain(text, monkeypatch)
