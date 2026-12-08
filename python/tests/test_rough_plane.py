# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The local retract plane of a roughing setup (statue.rough_setup `plane` and `lift`, O67(a), planner round 11): the
last retract and the lead-in end where the tool stands a stated distance outside everything standing, sideways and
above; a link between runs longer than a stated length goes up to that plane, a shorter one stays low; neither moves
a cut or a stock value; the retract's clear height counts the holder parts."""
import math

import numpy as np
import pytest

from lithocam import statue as S
from lithocam.sdfstock import SdfStock
from lithocam.studio import statue_ops as SO, stock_guard as SG

from test_rough_ends import AT_RIND, CUT, STICKOUT, _cut_digest_nm, _rough, _setup, _stock_digest
from test_rough_floor import BLANK, CELL, FLUTE, RHO, STEPDOWN, STEPOVER, _pocket_part, _same

D_EXAMPLE = 20.0      # mm, an EXAMPLE plane distance (a test value, not a cell's)


def _cutter_margin(stock_values, st, tip, axis):
    """The stone guard's margin of the cutting part (studio.statue_ops.RoughStoneGuard.cutter_margins) at one pose,
    on the stock values given (the stone present)."""
    m = SG.StockModel(np.asarray(stock_values, np.float32), st.origin, st.cell, st.band, "test")
    g = SO.RoughStoneGuard(None, None, np.eye(4), np.eye(4), 0.0, m, [], {"shank": 0.0}, None, RHO, FLUTE, 0.0)
    return float(g.cutter_margins(np.asarray(tip, float)[None], np.asarray(axis, float)[None])[0])


@pytest.mark.parametrize("tilt", [0.0, 60.0])
def test_the_plane_moves_no_cut_and_no_stock(tilt):
    b0, st0, r0 = _rough(tilt=tilt)
    b1, st1, r1 = _rough(tilt=tilt, plane=D_EXAMPLE, lift=0.0)
    # the claim is relative: the plane changes no cut and no stock of the same setup, on the same machine in the same
    # run. A pinned hash of the cuts (AT_RIND, still checked in test_rough_ends.py) differed on one GitHub Windows runner
    # at tilt 60 while the stock was equal (a CPU dependent branch), so it is not asserted here
    assert _cut_digest_nm(r1.moves) == _cut_digest_nm(r0.moves)
    assert _stock_digest(st1) == _stock_digest(st0) == AT_RIND[tilt][1]
    assert st1.sdf.tobytes() == st0.sdf.tobytes()
    assert all(z0 == z1 and np.array_equal(m0, m1) for (z0, m0), (z1, m1) in zip(r0.row_cuts[2], r1.row_cuts[2]))
    assert [m[0] for m in r1.moves] == [m[0] for m in r0.moves] and r1.lifted_links > 0
    assert r1.plane_mm == D_EXAMPLE and r0.plane_mm is None and r0.lifted_links == 0


@pytest.mark.parametrize("tilt", [0.0, 60.0])
def test_the_ends_stand_outside_the_stone_by_the_plane(tilt):
    """The retract ends, and the lead-in starts, on the plane: over the link rule's height, within the safe height,
    and at a pose the stone guard's cutting part passes (stone after the setup at the retract's end, before it at the
    lead-in's start). At a plane of 0 the guard refuses both: the link rule alone is not enough."""
    b0, st0, r0 = _rough(tilt=tilt)
    ax = np.asarray(r0.setup.axis, float)
    for D, ok in ((0.0, False), (D_EXAMPLE, True)):
        b1, st1, r1 = _rough(tilt=tilt, plane=D)
        assert r1.moves[-1][0] == "rapid" and r1.moves[0][0] == "rapid"
        assert r1.retract_clear_mm - 1e-9 <= r1.retract_mm <= r0.retract_mm + 1e-9
        assert r1.leadin_min_mm - 1e-9 <= r1.leadin_mm <= r0.leadin_mm + 1e-9
        lc = [m for m in r1.moves if m[0] in CUT][-1]
        assert np.allclose(np.asarray(r1.moves[-1][1]), np.asarray(lc[1]) + r1.retract_mm * ax, atol=1e-9)
        end = _cutter_margin(st1.sdf, st1, r1.moves[-1][1], ax)
        start = _cutter_margin(b1, st1, r1.moves[0][1], ax)
        assert (end >= 0 and start >= 0) if ok else end < 0
    # the link rule's clear height plus the same distance is not the plane: the guard reads the pocket's walls
    # beside the tool, and refuses that retract's end (why tools/rough_close.py writes plane=, not retract=)
    b3, st3, r3 = _rough(tilt=tilt, retract=r0.retract_clear_mm + D_EXAMPLE)
    assert _cutter_margin(st3.sdf, st3, r3.moves[-1][1], ax) < 0
    # a stated retract or lead-in is used in place of the plane for its own end
    _, _, r2 = _rough(tilt=tilt, plane=D_EXAMPLE, retract=0.0, leadin=r0.leadin_min_mm)
    assert r2.moves[-1][0] in CUT and r2.retract_mm == 0.0 and math.isclose(r2.leadin_mm, r0.leadin_min_mm)


def test_a_long_link_lifts_to_the_plane_a_short_one_stays_low():
    """lift=L: a link between two runs whose move across is longer than L goes up to the plane over its path, never
    lower than it stays without the rule; a shorter one is the link without the rule. A huge L lifts none."""
    _, _, r0 = _rough(plane=D_EXAMPLE)
    _, _, rall = _rough(plane=D_EXAMPLE, lift=0.0)
    _, _, rnone = _rough(plane=D_EXAMPLE, lift=1e6)
    assert rnone.lifted_links == 0 and _same(rnone.moves, r0.moves)
    R = r0.setup.frame
    z0 = [float((np.asarray(m[1]) @ R.T)[2]) for m in r0.moves]
    za = [float((np.asarray(m[1]) @ R.T)[2]) for m in rall.moves]
    up = [k for k in range(len(z0)) if za[k] > z0[k] + 1e-9]
    assert up and rall.lifted_links > 0
    assert all(rall.moves[k][0] == "rapid" for k in up) and all(za[k] >= z0[k] - 1e-9 for k in range(len(z0)))
    lens = []
    for k in range(1, len(r0.moves)):         # the moves across of the links (two rapids at one height)
        a, b = np.asarray(r0.moves[k - 1][1]) @ R.T, np.asarray(r0.moves[k][1]) @ R.T
        if r0.moves[k][0] == "rapid" and r0.moves[k - 1][0] == "rapid" and abs(a[2] - b[2]) < 1e-9 and \
                float(np.hypot(*(b[:2] - a[:2]))) > 1e-9:
            lens.append(float(np.hypot(*(b[:2] - a[:2]))))
    L = 0.5 * (min(lens) + max(lens))
    assert min(lens) < L < max(lens)
    _, _, rmid = _rough(plane=D_EXAMPLE, lift=L)
    assert 0 < rmid.lifted_links < rall.lifted_links
    with pytest.raises(ValueError, match="needs the plane"):
        _rough(lift=5.0)


def test_the_retract_clear_height_counts_the_holder():
    """The holder parts stand over the stock left within their radius at the retract's clear height (the terms of
    the generator's link rule; independent check on the stock nodes). The terms were missing before 2026-11-30; at
    the last cut's own pixel they add nothing (the holder check that let the cut be made reads the same stock or
    more), so this test holds on the code before too: it pins the claim, it does not show a change."""
    V, F = _pocket_part()
    st = SdfStock.from_box(BLANK[0], BLANK[1], CELL)
    hold = ((40.0, 30.0), (60.0, 100.0))
    cutter = S.Cutter("flat", RHO, RHO, FLUTE, RHO, 50.0, holder=hold)
    r = S.rough_setup(V, F, _setup(), st, cutter, STEPDOWN, STEPOVER, 3.0, 20.0, CELL)
    R = r.setup.frame
    last = np.asarray([m for m in r.moves if m[0] in CUT][-1][1], float) @ R.T
    Q = (st.origin + np.argwhere(st.sdf < 0) * st.cell) @ R.T
    off = 0.0
    for rh, ln in hold:
        near = np.linalg.norm(Q[:, :2] - last[:2], axis=1) <= rh
        bottom = last[2] + r.retract_clear_mm + 50.0 + off
        assert not near.any() or bottom >= float(Q[near, 2].max()) + 0.5 * CELL - 1e-6
        off += ln


def test_setups_text_carries_plane_and_lift():
    su = SO.parse_setups("0,50,plane=20,lift=150; 30,90,retract=4,plane=0")
    assert su[0] == (0.0, 50.0, (("plane", 20.0), ("lift", 150.0)))
    assert su[1] == (30.0, 90.0, (("retract", 4.0), ("plane", 0.0)))
    text = SO.setups_text(su)
    assert SO.parse_setups(text) == su and "plane=20.0" in text and "lift=150.0" in text
    for bad in ("0,50,plane=-1", "0,50,lift=nan", "0,50,plane=5,plane=6"):
        with pytest.raises(ValueError):
            SO.parse_setups(bad)


def test_the_chain_reads_plane_and_lift_from_its_text(monkeypatch):
    monkeypatch.setattr(SO, "_CACHE", {})
    monkeypatch.setattr(S, "cutter_from_tool", lambda tool, spindle=None, extension=(): S.Cutter(
        "flat", RHO, RHO, FLUTE, RHO, STICKOUT))
    from test_rough_floor import _Tool
    V, F = _pocket_part()
    stock = dict(zip(("xmin", "ymin", "zmin"), BLANK[0]), **dict(zip(("xmax", "ymax", "zmax"), BLANK[1])))

    def chain(text):
        return SO._rough_chain(V[F], _Tool(), stock, SO.parse_setups(text), STEPDOWN, STEPOVER, 3.0, CELL, "", 0.0,
                               40.0, 20.0, CELL, 180.0)
    base = chain("30,0; 120,60")
    ch = chain("30,0,plane=20; 120,60,plane=20,lift=0")
    assert ch is not base and ch["stock"].sdf.tobytes() == base["stock"].sdf.tobytes()
    assert [r.plane_mm for r in ch["results"]] == [20.0, 20.0] and ch["results"][1].lifted_links > 0
    assert all(a.retract_mm >= b.retract_mm - 1e-9 for a, b in zip(base["results"], ch["results"]))
