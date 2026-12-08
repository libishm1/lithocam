# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The non-cutting moves at the two ends of a roughing setup and before its plunges (statue.rough_setup, planner
round 10, 2026-11-29): a rapid towards a cut never passes through stock that is still standing; a setup may state
the length of its lead-in and of its last retract (the setups text: leadin=<mm>, retract=<mm>), which moves no
cutting sample and no stock value; a lead-in that would start inside the stock is refused."""
import hashlib
import math

import numpy as np
import pytest

from lithocam import statue as S
from lithocam.sdfstock import SdfStock
from lithocam.studio import statue_ops as SO

from test_rough_floor import (BLANK, CELL, FLUTE, RHO, STEPDOWN, STEPOVER, _Tool, _pocket_part, _same)

CUT = ("feed", "plunge")
STICKOUT = 80.0
# the cutting moves (kind, tip) and the stock values of the two setups below since round 11, rind (exact gouge
# margin, link test over every square, boundary passes; at 29c7fc6 they were AT_29C7FC6_BEFORE in
# test_rough_margin.py, which the rule of before still gives): sha256 as _cut_digest and _stock_digest make them
AT_RIND = {0.0: ("497ea046b1961530bd69208f76d01ff9d78e8a120d68714cd409a069ea27d177",
                 "e49dcecd04c4e15cd324e9c2a5cb77ecb808f493a20397bc401d7d2291e0ac1f"),
           # tilt 60: the cut digest is of the moves rounded to 6 decimals (a nanometre, _cut_digest_nm). It was 9 decimals
           # (830930d5...): on one GitHub Windows runner a coordinate of the trig of 60 degrees fell on the other side of a
           # 1e-9 rounding edge (CPU maths) and the whole hash flipped, while the stock digest, exact bytes, was equal.
           # Windows and Linux give the same value (checked 2026-12-08).
           60.0: ("11539aa02e59a7f371f8debd0c545e9dff6724601a7b5d02785e2c1bb5252898",
                  "3090338e57e2cf2a7cf04d210a935cfa13673ab84c1fcd340c6ac9f8a5f186e8")}


def _setup(table=30.0, tilt=0.0):
    ax = S.facing_axis(table, tilt, 180.0)
    return S.Setup(table, tilt, ax, S.frame_z(ax))


def _rough(tilt=0.0, **kw):
    """(stock before as an array copy, stock after, result) of one roughing setup of the pocket part."""
    V, F = _pocket_part()
    st = SdfStock.from_box(BLANK[0], BLANK[1], CELL)
    before = st.sdf.copy()
    cutter = S.Cutter("flat", RHO, RHO, FLUTE, RHO, STICKOUT)
    r = S.rough_setup(V, F, _setup(tilt=tilt), st, cutter, STEPDOWN, STEPOVER, 3.0, 20.0, CELL, **kw)
    return before, st, r


def _cut_digest(moves):
    h = hashlib.sha256()
    for m in moves:
        if m[0] in CUT:
            h.update(m[0].encode())
            h.update((np.round(np.asarray(m[1], float), 9) + 0.0).tobytes())
    return h.hexdigest()


def _cut_digest_nm(moves):
    """_cut_digest with the tips rounded to 6 decimals (a nanometre): stable across CPUs, far finer than any cut."""
    h = hashlib.sha256()
    for m in moves:
        if m[0] in CUT:
            h.update(m[0].encode())
            h.update((np.round(np.asarray(m[1], float), 6) + 0.0).tobytes())
    return h.hexdigest()


def _stock_digest(st):
    return hashlib.sha256(np.ascontiguousarray(st.sdf).tobytes()).hexdigest()


def _stone_in_the_tool(before, st, r, kinds=("rapid",), step=1.0):
    """The moves of `kinds` on which the tool holds a stock node that no cut before the move has swept, as
    (move index, tip in the setup frame). An independent replay, with none of the generator's height maps: the
    stone is the blank's stock nodes (value under 0 before the setup), in the setup frame; a feed or a plunge takes
    the nodes its flutes sweep (within the tool radius of the straight move, from the tip to the flute length above
    it); on a move of `kinds` the tool is the cylinder of the tool radius from the tip up to the stickout (the
    shank is as wide as the flutes here), sampled every `step` mm, and a node strictly inside it is stone in the
    tool."""
    R = np.asarray(r.setup.frame, float)
    idx = np.argwhere(before < 0)
    Q = (st.origin + idx * st.cell) @ R.T
    alive = np.ones(len(Q), bool)
    out = []
    tips = [np.asarray(m[1], float) @ R.T for m in r.moves]
    for k in range(1, len(r.moves)):
        a, b = tips[k - 1], tips[k]
        kind = r.moves[k][0]
        d = b - a
        L = float(np.linalg.norm(d))
        if kind in CUT:
            # nodes within the tool radius of the segment in xy and within the flutes in z, at the nearest point
            t = np.clip(((Q[:, :2] - a[:2]) @ d[:2]) / max(float(d[:2] @ d[:2]), 1e-12), 0.0, 1.0) \
                if float(np.linalg.norm(d[:2])) > 1e-9 else np.zeros(len(Q))
            near = a[None, :2] + t[:, None] * d[None, :2]
            zt = min(a[2], b[2]) if float(np.linalg.norm(d[:2])) <= 1e-9 else a[2] + t * d[2]
            hit = (np.linalg.norm(Q[:, :2] - near, axis=1) <= RHO + 1e-9) & (Q[:, 2] >= zt - 1e-9) & \
                (Q[:, 2] <= zt + FLUTE + 1e-9)
            alive &= ~hit
        elif kind in kinds:
            n = max(int(math.ceil(L / step)), 1)
            for p in a[None] + d[None] * np.linspace(0.0, 1.0, n + 1)[:, None]:
                inside = alive & (np.linalg.norm(Q[:, :2] - p[:2], axis=1) < RHO - 1e-6) & \
                    (Q[:, 2] > p[2] + 1e-6) & (Q[:, 2] < p[2] + STICKOUT)
                if inside.any():
                    out.append((k, np.round(p, 3).tolist()))
                    break
    return out


# ------------------------------------------------------------------------------------------------ the approach
@pytest.mark.parametrize("tilt", [0.0, 60.0])
def test_a_rapid_never_passes_through_standing_stock(tilt):
    """Fails on 29c7fc6: the rapid before a plunge went down to 2 mm over the level at a run's first pixel, which is
    only within the tool radius of stock, so the tool passed through the slab at the rapid speed (the first rapid
    of the setup from above: 26 mm deep)."""
    before, st, r = _rough(tilt=tilt)
    assert sum(1 for m in r.moves if m[0] == "plunge") >= 2
    assert _stone_in_the_tool(before, st, r) == []
    # the cuts and the stock are those of before: only where a rapid ends and its plunge begins has changed
    assert (_cut_digest_nm(r.moves), _stock_digest(st)) == AT_RIND[tilt]


def test_the_plunge_starts_over_the_stock_and_ends_at_the_cut():
    before, st, r = _rough()
    R = r.setup.frame
    g, rows = r.row_cuts[0], r.row_cuts[1]
    for k, m in enumerate(r.moves):
        if m[0] != "plunge":
            continue
        a, b = np.asarray(r.moves[k - 1][1]) @ R.T, np.asarray(m[1]) @ R.T
        assert r.moves[k - 1][0] == "rapid" and np.allclose(a[:2], b[:2]) and a[2] > b[2]
    first = next(k for k, m in enumerate(r.moves) if m[0] == "plunge")
    a, b = np.asarray(r.moves[first - 1][1]) @ R.T, np.asarray(r.moves[first][1]) @ R.T
    top = float(((st.origin + np.argwhere(before < 0) * st.cell) @ R.T)[:, 2].max())
    assert a[2] >= top + 0.5 * CELL and a[2] - b[2] > STEPDOWN       # over the top of the blank, not 2 mm over the cut


# ------------------------------------------------------------------------------------------------ lead-in, retract
@pytest.mark.parametrize("tilt", [0.0, 60.0])
def test_leadin_and_retract_move_no_cut_and_no_stock(tilt):
    """A stated lead-in and retract change the setup's first move and its last, nothing else: every cutting move,
    every other move, the stock and the generated cut rows are those of the setup without them; and no rapid of
    the shortened ends holds stone."""
    b0, st0, r0 = _rough(tilt=tilt)
    assert r0.leadin_min_mm is not None and r0.leadin_mm > r0.leadin_min_mm + 3.0 > 3.0
    assert r0.retract_mm > 7.5 and r0.moves[-1][0] == "rapid"
    lead = r0.leadin_min_mm + 3.0
    b1, st1, r1 = _rough(tilt=tilt, leadin=lead, retract=7.5)
    R = r1.setup.frame
    ax = np.asarray(r1.setup.axis, float)
    assert [(m[0], np.asarray(m[1]).tobytes()) for m in r1.moves if m[0] in CUT] == \
        [(m[0], np.asarray(m[1]).tobytes()) for m in r0.moves if m[0] in CUT]
    assert (_cut_digest_nm(r1.moves), _stock_digest(st1)) == AT_RIND[tilt]
    assert st1.sdf.tobytes() == st0.sdf.tobytes()
    assert all(z0 == z1 and np.array_equal(m0, m1) for (z0, m0), (z1, m1) in zip(r0.row_cuts[2], r1.row_cuts[2]))
    assert len(r1.moves) == len(r0.moves) and _same(r0.moves[1:-1], r1.moves[1:-1])
    fc = next(m for m in r1.moves if m[0] in CUT)
    lc = [m for m in r1.moves if m[0] in CUT][-1]
    assert np.allclose(np.asarray(r1.moves[0][1]), np.asarray(fc[1]) + lead * ax, atol=1e-9)
    assert np.allclose(np.asarray(r1.moves[-1][1]), np.asarray(lc[1]) + 7.5 * ax, atol=1e-9)
    assert math.isclose(r1.leadin_mm, lead) and math.isclose(r1.retract_mm, 7.5)
    assert r1.leadin_min_mm == r0.leadin_min_mm and r1.retract_clear_mm == r0.retract_clear_mm
    assert _stone_in_the_tool(b1, st1, r1) == []
    # a retract of 0: the setup ends at its last cut (what moves the tool on is a planned link, not a generated move)
    _, st2, r2 = _rough(tilt=tilt, retract=0.0)
    assert r2.moves[-1][0] in CUT and r2.retract_mm == 0.0 and _same(r2.moves, r0.moves[:-1])
    assert st2.sdf.tobytes() == st0.sdf.tobytes()
    # never beyond the safe height: a longer value is the safe height
    _, _, r3 = _rough(tilt=tilt, leadin=1e4, retract=1e4)
    assert _same(r3.moves, r0.moves) and r3.retract_mm == r0.retract_mm and r3.leadin_mm == r0.leadin_mm


@pytest.mark.parametrize("tilt", [0.0, 60.0])
def test_a_leadin_that_starts_inside_the_stock_is_refused(tilt):
    """The least lead-in is the height at which the tool is over the stock standing within its radius of the first
    cut (the generator's link rule). At that height the tool holds no stock node; under it the setup is refused."""
    b0, st0, r0 = _rough(tilt=tilt)
    b1, st1, r1 = _rough(tilt=tilt, leadin=r0.leadin_min_mm)
    assert r1.moves[0][0] == "rapid" and r1.moves[1][0] == "plunge"       # the plunge starts where the lead-in does
    assert _stone_in_the_tool(b1, st1, r1) == [] and st1.sdf.tobytes() == st0.sdf.tobytes()
    R = r1.setup.frame
    start = np.asarray(r1.moves[0][1], float) @ R.T
    Q = (st1.origin + np.argwhere(b1 < 0) * st1.cell) @ R.T
    under = (np.linalg.norm(Q[:, :2] - start[:2], axis=1) < RHO) & (Q[:, 2] > start[2])
    assert not under.any()                                                # no stock node in the tool at the start
    for bad in (r0.leadin_min_mm - 0.5, 2.0, 0.0):
        with pytest.raises(ValueError, match="inside the stock"):
            _rough(tilt=tilt, leadin=bad)


# ------------------------------------------------------------------------------------------------ the setups text
def test_setups_text_carries_leadin_and_retract():
    su = SO.parse_setups("0,50,leadin=31.5,retract=0; 30,90,stepdown=5,retract=12.25; 60,70")
    assert su[0] == (0.0, 50.0, (("leadin", 31.5), ("retract", 0.0)))
    assert su[1] == (30.0, 90.0, (("stepdown", 5.0), ("retract", 12.25)))
    assert su[2] == (60.0, 70.0)
    hash(tuple(su))
    text = SO.setups_text(su)
    assert SO.parse_setups(text) == su and SO.setups_text(SO.parse_setups(text)) == text
    assert "leadin=31.5" in text and "retract=0.0" in text
    for bad in ("0,50,retract=-1", "0,50,leadin=nan", "0,50,retract=inf", "0,50,retract=5,retract=6",
                "0,50,lead=5", "0,50,stepdown=0"):
        with pytest.raises(ValueError):
            SO.parse_setups(bad)


def test_the_chain_reads_leadin_and_retract_from_its_text(monkeypatch):
    """The two lengths are part of the setups text, so of the chain's cache key and of the roughing record's chain
    identity (studio.stock_guard.CHAIN_KEYS holds the text): another length is another chain, with the stock of
    the chain without them, and a lead-in inside the stock refuses the chain."""
    monkeypatch.setattr(SO, "_CACHE", {})
    monkeypatch.setattr(S, "cutter_from_tool", lambda tool, spindle=None, extension=(): S.Cutter(
        "flat", RHO, RHO, FLUTE, RHO, STICKOUT))
    V, F = _pocket_part()
    stock = dict(zip(("xmin", "ymin", "zmin"), BLANK[0]), **dict(zip(("xmax", "ymax", "zmax"), BLANK[1])))

    def chain(text):
        return SO._rough_chain(V[F], _Tool(), stock, SO.parse_setups(text), STEPDOWN, STEPOVER, 3.0, CELL, "", 0.0,
                               40.0, 20.0, CELL, 180.0)
    base = chain("30,0; 120,60")
    need = base["results"][1].leadin_min_mm
    ch = chain("30,0,retract=9; 120,60,leadin={!r},retract=4".format(need + 1.0))
    assert ch is not base and chain("30,0,retract=9; 120,60,leadin={!r},retract=4".format(need + 1.0)) is ch
    assert ch["stock"].sdf.tobytes() == base["stock"].sdf.tobytes()
    assert [r.retract_mm for r in ch["results"]] == [9.0, 4.0]
    assert math.isclose(ch["results"][1].leadin_mm, need + 1.0)
    for a, b in zip(base["results"], ch["results"]):
        assert [(m[0], np.asarray(m[1]).tobytes()) for m in a.moves if m[0] in CUT] == \
            [(m[0], np.asarray(m[1]).tobytes()) for m in b.moves if m[0] in CUT]
    with pytest.raises(ValueError, match="inside the stock"):
        chain("30,0; 120,60,leadin={!r}".format(need - 1.0))


# ------------------------------------------------------------------------------------------------ the last retract
def test_the_moves_after_the_last_cut_stay_in_the_unit_of_their_pass():
    """Fails on 29c7fc6: the moves after the last cut of a step were a unit of their own (studio.posture.units), so
    the posture plan gave them no table offset when their pass had one, and the first sample of the retract stood
    at one table angle and the rest at another (statue roughing setup 9: 25 deg and 70 deg; all but the first
    sample were trimmed)."""
    from lithocam.studio import posture as PO
    kinds = ["rapid", "rapid", "plunge", "feed", "rapid", "rapid", "rapid", "plunge", "feed", "feed", "rapid",
             "rapid", "rapid"]
    moves = [(k, np.zeros(3), np.array([0.0, 0.0, 1.0])) for k in kinds]
    assert PO.units(moves) == [(0, 5), (5, 13)]
    assert PO.units(moves[:10]) == [(0, 5), (5, 10)] and PO.units(moves[:4]) == [(0, 4)]
    assert PO.units([moves[0], moves[1]]) == [(0, 2)]
