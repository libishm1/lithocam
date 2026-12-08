# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Reach-aware roughing depth (owner 2026-12-02, studio.statue_ops.reach_chain): in a deep pocket whose walls a wide
shank would enter, the cut samples whose tool bodies are under their clearance from the stone after the setup are
not planned; the stone they would remove stays in the stone model (fixed point: every kept sample clears the stone
with that stone kept); the record carries the cause beyond_tool_reach with the volume; the roughing-record rule
stays clean when nothing else fails; nothing is posted inside the clearance."""
import numpy as np

from lithocam import statue as S
from lithocam.diagnostics import records
from lithocam.studio import causes, statue_ops as SO, stock_guard as SG

from test_rough_floor import BLANK, CELL, FLUTE, RHO, STEPDOWN, STEPOVER, _Tool, _pocket_part
from test_rough_ends import STICKOUT

CUT = ("feed", "plunge")
STOCK = dict(zip(("xmin", "ymin", "zmin"), BLANK[0]), **dict(zip(("xmax", "ymax", "zmax"), BLANK[1])))
GP = dict(setups="0,0", index=0, stepdown=STEPDOWN, stepover=STEPOVER, allowance=3.0, cell=CELL, table_radius=0.0,
          table_height=40.0, clearance=20.0, stock_cell=CELL, facing_deg=180.0)
WIDE = [("shank", "shank", 40.0, FLUTE, 80.0)]      # a shank 80 mm wide over the flutes: it meets the pocket walls
NEED = {"shank": 2.0, "holder": 2.0, "spindle": 2.0, "arm": 10.0}


def _setup(monkeypatch):
    monkeypatch.setattr(S, "cutter_from_tool", lambda tool, spindle=None, extension=(): S.Cutter(
        "flat", RHO, RHO, FLUTE, RHO, STICKOUT))
    monkeypatch.setattr(SO, "_REACH", {})
    V, F = _pocket_part()
    return V[F]


def _cuts(moves):
    k = [i for i, m in enumerate(moves) if m[0] in CUT]
    return k, np.array([np.asarray(moves[i][1], float)[:3] for i in k]), \
        np.array([np.asarray(moves[i][2], float)[:3] for i in k])


def test_cuts_beyond_the_shank_reach_are_not_planned_and_their_stone_is_kept(monkeypatch):
    tris = _setup(monkeypatch)
    rr = SO.reach_chain(tris, _Tool(), STOCK, GP, WIDE, NEED, RHO, FLUTE)
    assert rr is not None and rr["drop"], "the wide shank meets the walls: some cuts are beyond its reach"
    ch, _ = SO._chain_of(tris, _Tool(), STOCK, GP)
    moves = ch["results"][0].moves
    k, tips, axes = _cuts(moves)
    drop = set(rr["drop"])
    assert drop <= set(k)
    assert all(r[2] == "shank" for r in rr["rows"])
    # the fixed point: every kept cut sample keeps every body clearance from the stone after the setup with the
    # kept stone (never a sample inside the clearance)
    g = SG.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, rr["after"], WIDE, NEED)
    keep = np.array([i not in drop for i in k])
    assert keep.any()
    assert np.all(g.gaps_at(tips[keep], axes[keep])[0] >= 0)
    # the stone is kept: more stone after the setup than the chain's own model, the volume recorded
    base = SO.rough_stone(tris, _Tool(), STOCK, "after", **GP)
    assert rr["after"].stone.sum() > base.stone.sum()
    assert rr["stone_left_mm3"] > 0
    # the dropped samples are the deep ones next to a wall: the depth reached is less than the depth wanted
    rep = SO.reach_report(moves, rr, WIDE)
    assert rep["samples"] == len(drop) and rep["classes"] == {"shank": len(drop)}
    assert rep["depth_reached_mm"] < rep["depth_wanted_mm"]
    assert rep["margin_mm"] is not None and rep["margin_mm"] < SO.REACH_EPS_MM
    assert "shank" in SO.reach_text(rep) and "depth reached" in SO.reach_text(rep)
    # the moves as planned: no dropped sample is a cut, every kept one is
    new = SO.reach_cut(moves, rr["drop"])
    _, ntips, _ = _cuts(new)
    want = {tuple(np.round(t, 6)) for t in tips[keep]}
    got = {tuple(np.round(t, 6)) for t in ntips}
    assert got == want
    gone = {tuple(np.round(t, 6)) for t in tips[~keep]} - want
    assert not (got & gone)
    # no cut move is fed from a dropped sample: every cut follows a cut or a move over its own tip
    for a, b in zip(new[:-1], new[1:]):
        if b[0] == "feed":
            assert a[0] in CUT


def test_the_record_with_only_cuts_beyond_reach_is_clean(monkeypatch):
    tris = _setup(monkeypatch)
    rr = SO.reach_chain(tris, _Tool(), STOCK, GP, WIDE, NEED, RHO, FLUTE)
    ch, _ = SO._chain_of(tris, _Tool(), STOCK, GP)
    rep = SO.reach_report(ch["results"][0].moves, rr, WIDE)
    rec = {"program": "R", "chain": {}, "unreachable": 0, "errors": 0, "left_out": 0, "left_out_unknown": False,
           "beyond_tool_reach": {"samples": rep["samples"], "stone_left_mm3": rep["stone_left_mm3"],
                                 "setups": {"0": rep}}}
    assert SG.rough_refusal({"rough": True, "programs": ["R"], "rough_state": {"R": rec}}) is None
    out = [r for r in records.from_header({"rough_record": rec}) if r["code"] == "CAUSE_BEYOND_TOOL_REACH"]
    assert len(out) == 1 and out[0]["count"] == rep["samples"] and out[0]["setup"] == 1
    assert "shank" in out[0]["message"] and "stone left" in out[0]["message"]
    # appended: the index of every older cause is unchanged (ledgers store indexes)
    assert causes.CAUSES.index("beyond_tool_reach") == 13
    assert causes.CAUSES.index("joint_jump") == 14 and causes.CAUSES.index("rest_descent_in_stone") == 15 == len(causes.CAUSES) - 1
    # stone_engagement (released in 0.1.0a2) holds index 11; the planner10 causes follow it
    assert causes.CAUSES.index("stone_engagement") == 11
    assert causes.CAUSES.index("trimmed_near_miss") == 12


def test_a_tool_that_reaches_every_cut_changes_nothing(monkeypatch):
    tris = _setup(monkeypatch)
    thin = [("shank", "shank", RHO, 150.0, 160.0)]        # over the stock top from every tip
    assert SO.reach_chain(tris, _Tool(), STOCK, GP, thin, {"shank": 0.0}, RHO, FLUTE) is None
