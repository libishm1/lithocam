# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Slab workflow of the bridge saw (lithocam.slabplan, stage B): the layout and its checks, the cuts, the order
policies, the freed pieces, the plan, the posted program and both read-backs.

Every value here is an EXAMPLE or a TEST value. The machine file is the EXAMPLE placeholder of stage 0: no real
machine, blade, job or shop practice is matched, and no program here ran on a control. The cut order, the plunge and
the overcut are named heuristics (READING A5 of 2026-11-28 found no public rule); a fabricator's review is pending.
numpy only, except where a test says so: the freed pieces need manifold3d, the nest needs pyclipper, the picture
needs PySide6. A test that needs one of them is skipped with the reason when it is not installed; the tests of the
refusals without them run in every environment."""
import json
import math
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from lithocam import bridgesaw as bs, discsaw as ds, post, slabplan as sp  # noqa: E402
from lithocam.machine import CODES, REUSED_CODES, Chain, MachineError, MachineRefused  # noqa: E402
from test_bridgesaw import BLADE, RULES, SAW  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
JOB = ROOT / "examples" / "data" / "slab_job_example.json"
NO_MANIFOLD = "manifold3d is not installed (optional): the freed pieces cannot be checked, so no plan can hold"
NO_PYCLIPPER = "pyclipper is not installed (optional): lithocam.stoneplan.nest cannot nest"
NO_PYSIDE = "PySide6 is not installed (optional): the picture cannot be drawn"
K, CC = BLADE["kerf"], RULES["corner_clearance"]          # the EXAMPLE kerf 4 mm and stand-off 2 mm
T = TOP = 30.0                                            # TEST: a 30 mm slab on the bed top (the work frame)
E0, E_BOT = ds.runout(312.5, T + 1.0), ds.runout(312.5, 1.0)       # run-out of the last pass at the top and bottom
STOP = E0 - E_BOT + CC                                    # the remainder of an end that stops at a body (stage A)
# TEST slab: 3000 x 1600 mm, 200 mm from the table corner of the EXAMPLE machine file (table 3500 x 2000)
SLAB = [(200.0, 200.0), (3200.0, 200.0), (3200.0, 1800.0), (200.0, 1800.0)]
ELL = [(0.0, 0.0), (600.0, 0.0), (600.0, 300.0), (300.0, 300.0), (300.0, 600.0), (0.0, 600.0)]   # reflex vertex 3


def rect(w, h):
    return [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]


def slab(**kw):
    return sp.Slab(**dict(dict(outline=SLAB, thickness=T, top_z=TOP, material="TEST stone", defects=[],
                               bed_depth=30.0), **kw))


def part(pid, outline, bevels=None, cutouts=(), quantity=1):
    return sp.PartSpec(pid, outline, [0.0] * len(outline) if bevels is None else bevels, cutouts, quantity)


def sink(x0, y0, w, h, radius=0.0):
    return sp.Cutout([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)], "sink", radius)


def lay(*placed, **kw):
    """A layout from (part, x, y) or (part, x, y, rot_deg) entries; a part with a quantity is named once per copy."""
    parts = list(dict.fromkeys(p[0] for p in placed))
    return sp.layout(slab(**kw), parts, [sp.Placement(p[0].id, p[1], p[2], p[3] if len(p) > 3 else 0.0)
                                         for p in placed])


def blade(**kw):
    return bs.Blade(**dict(BLADE, **kw))


def rules(**kw):
    return bs.CutRules(**dict(RULES, **kw))


def chain():
    return Chain.load(SAW)


def plan(layout, policy="guillotine_first", **kw):
    return sp.plan(layout, blade(), rules(), chain(), policy, **kw)


def code(e):
    assert e.value.refusal.code in CODES + REUSED_CODES + bs.OWN_CODES + sp.OWN_CODES
    return e.value.refusal.code


def codes(refusals):
    assert all(r.code in CODES + REUSED_CODES + bs.OWN_CODES + sp.OWN_CODES for r in refusals)
    return [r.code for r in refusals]


def refused(fn, *a, **kw):
    with pytest.raises(MachineRefused) as e:
        fn(*a, **kw)
    return code(e), e.value.refusal


def no_blade_in_a_part(layout, cuts):
    """discsaw.blade_intrudes: no pass of an outline cut enters a part (the prism under its outline, with its
    bevels), and no pass of a cutout cut enters the stone around its cutout."""
    passes = [p for c in cuts if c.kind != "cutout" for p in c.passes]
    for inst in layout.instances():
        rep = ds.blade_intrudes(passes, inst.P, T, bevels=inst.bevels)
        assert rep.max_intrusion <= 1e-6, inst.id
    for c in cuts:
        if c.kind == "cutout":
            inst = next(i for i in layout.instances() if i.id == c.serves[0]["part"])
            hole = inst.cutouts[c.serves[0]["cutout"]]["rounded"]
            assert ds.blade_intrudes(c.passes, hole, T, solid="outside").max_intrusion <= 1e-6


# ---------------------------------------------------------------- values
BAD = [float("nan"), float("inf"), -float("inf")]


@pytest.mark.parametrize("field, value, want", [
    ("thickness", None, "value_unset"), ("thickness", 0.0, "value_out_of_range"),
    ("thickness", -30.0, "value_out_of_range"), ("thickness", True, "value_not_finite"),
    ("thickness", "30", "value_not_finite"), ("top_z", None, "value_unset"), ("bed_depth", None, "value_unset"),
    ("bed_depth", -1.0, "value_out_of_range"), ("material", None, "value_unset"), ("material", " ", "value_unset"),
    ("material", 7, "value_out_of_range"), ("defects", None, "value_unset"), ("outline", None, "value_unset"),
    ("outline", SLAB[:2], "value_out_of_range"), ("outline", SLAB[::-1], "value_out_of_range"),
    ("outline", [(0, 0), (100, 100), (100, 0), (0, 100)], "value_out_of_range"),
    ("outline", [(0, 0), (50, 0), (100, 0), (100, 100)], "value_out_of_range"),
    ("defects", [[(0, 0), (1, 0), (float("nan"), 1)]], "value_not_finite"),
] + [(f, v, "value_not_finite") for f in ("thickness", "top_z", "bed_depth") for v in BAD]
  + [("outline", [(0, 0), (v, 0), (100, 100)], "value_not_finite") for v in BAD])
def test_slab_values_missing_not_finite_and_out_of_range_are_typed_refusals(field, value, want):
    c, r = refused(slab, **{field: value})
    assert c == want and r.detail.get("where")
    d = slab().to_dict()
    del d[field]
    assert refused(sp.Slab.from_dict, d)[0] == "value_unset"           # a missing field is never assumed
    with pytest.raises(MachineError, match="unknown slab field"):
        sp.Slab.from_dict(dict(slab().to_dict(), colour="grey"))


def test_part_cutout_and_placement_values_are_typed_refusals():
    ok = dict(id="p", outline=rect(800, 600), edge_bevels=[0.0] * 4, cutouts=(), quantity=1)
    assert sp.PartSpec(**ok).quantity == 1
    for change, want in [
            (dict(id=None), "value_unset"), (dict(id=""), "value_unset"), (dict(id="a#1"), "value_out_of_range"),
            (dict(outline=None), "value_unset"), (dict(outline=rect(800, 600)[::-1]), "value_out_of_range"),
            (dict(outline=[(0, 0), (float("inf"), 0), (0, 5)]), "value_not_finite"),
            (dict(edge_bevels=None), "value_unset"), (dict(edge_bevels=[0.0] * 3), "value_out_of_range"),
            (dict(edge_bevels=[0.0, float("nan"), 0.0, 0.0]), "value_not_finite"),
            (dict(edge_bevels=[0.0, 80.0, 0.0, 0.0]), "tilt_limit"),
            (dict(edge_bevels=[0.0, -75.5, 0.0, 0.0]), "tilt_limit"),
            (dict(cutouts=None), "value_unset"), (dict(quantity=None), "value_unset"),
            (dict(quantity=0), "value_out_of_range"), (dict(quantity=-2), "value_out_of_range"),
            (dict(quantity=1.5), "value_out_of_range"), (dict(quantity=True), "value_out_of_range"),
            (dict(quantity=float("nan")), "value_not_finite"), (dict(quantity=float("inf")), "value_not_finite"),
            # a cutout must lie inside the part, clear of its edges and of the other cutouts
            (dict(cutouts=(sink(700, 100, 300, 300),)), "value_out_of_range"),
            (dict(cutouts=(sink(0, 100, 300, 300),)), "value_out_of_range"),
            (dict(cutouts=(sink(100, 100, 300, 300), sink(300, 200, 300, 300))), "value_out_of_range"),
            (dict(cutouts=(sink(100, 100, 300, 300), sink(400, 100, 300, 300))), "value_out_of_range")]:
        assert refused(sp.PartSpec, **dict(ok, **change))[0] == want, change
    hole = rect(400, 300)
    for args, want in [((None, "sink", 0.0), "value_unset"), ((hole, None, 0.0), "value_unset"),
                       ((hole, "pocket", 0.0), "value_out_of_range"), ((hole, "sink", None), "value_unset"),
                       ((hole, "sink", -1.0), "value_out_of_range"), ((hole, "sink", float("nan")), "value_not_finite"),
                       ((hole, "sink", float("inf")), "value_not_finite"),
                       ((hole, "sink", 150.0), "value_out_of_range"),          # no straight stretch is left
                       ((hole[::-1], "sink", 0.0), "value_out_of_range")]:
        assert refused(sp.Cutout, *args)[0] == want, args
    for args, want in [((None, 0.0, 0.0, 0.0), "value_unset"), (("p", None, 0.0, 0.0), "value_unset"),
                       (("p", float("nan"), 0.0, 0.0), "value_not_finite"),
                       (("p", 0.0, float("inf"), 0.0), "value_not_finite"),
                       (("p", 0.0, 0.0, float("nan")), "value_not_finite"),
                       (("p", 0.0, 0.0, "90"), "value_not_finite")]:
        assert refused(sp.Placement, *args)[0] == want, args
    for name in ("id", "outline", "edge_bevels", "cutouts", "quantity"):
        d = sp.PartSpec(**ok).to_dict()
        del d[name]
        assert refused(sp.PartSpec.from_dict, d)[0] == "value_unset"


def test_layout_inputs_are_typed_refusals():
    a = part("a", rect(600, 400), quantity=2)
    here = [sp.Placement("a", 300, 300, 0.0), sp.Placement("a", 1000, 300, 0.0)]
    assert len(sp.layout(slab(), [a], here).instances()) == 2
    assert refused(sp.layout, slab(), [a], None)[0] == "value_unset"                    # no placements, no nest
    assert refused(sp.layout, slab(), None, here)[0] == "value_unset"
    assert refused(sp.layout, None, [a], here)[0] == "value_unset"
    assert refused(sp.layout, slab(), [a], here[:1])[0] == "value_out_of_range"         # one copy is not placed
    assert refused(sp.layout, slab(), [a], here + here[:1])[0] == "value_out_of_range"
    assert refused(sp.layout, slab(), [a], here + [sp.Placement("b", 0, 0, 0.0)])[0] == "value_out_of_range"
    assert refused(sp.layout, slab(), [a, part("a", rect(5, 5))], here)[0] == "value_out_of_range"
    assert refused(sp.layout, slab(), [], [])[0] == "value_unset"
    assert refused(sp.layout, slab(), [a], here, gap=-1.0)[0] == "value_out_of_range"
    assert refused(sp.layout, slab(), [a], here, gap=float("nan"))[0] == "value_not_finite"
    assert refused(sp.layout, slab(), [a], here, nest="yes")[0] == "value_out_of_range"
    L = sp.layout(slab(), [a], here)
    for kerf, want in [(None, "value_unset"), (0.0, "value_out_of_range"), (-4.0, "value_out_of_range"),
                       (float("nan"), "value_not_finite"), (float("inf"), "value_not_finite")]:
        assert refused(sp.validate_layout, L, kerf)[0] == want
    assert refused(sp.plan, L, blade(), rules(), chain(), None)[0] == "value_unset"
    assert refused(sp.plan, L, blade(), rules(), chain(), "fastest")[0] == "value_out_of_range"
    assert refused(sp.plan, L, None, rules(), chain(), "given")[0] == "value_unset"
    assert refused(sp.plan, L, blade(), None, chain(), "given")[0] == "value_unset"
    assert refused(sp.plan, L, blade(), rules(), None, "given")[0] == "value_unset"
    with pytest.raises(MachineError, match="given_order belongs to the policy given"):
        plan(L, "guillotine_first", given_order=[1])


# ---------------------------------------------------------------- layout checks
def test_layout_checks_slab_overlap_defect_and_gap():
    a, b = part("a", rect(600, 400)), part("b", rect(600, 400))
    assert sp.validate_layout(lay((a, 300, 300), (b, 300 + 600 + K, 300)), K) == []
    # a part that leaves the slab
    r = sp.validate_layout(lay((a, 150, 300)), K)
    assert codes(r) == ["part_outside_slab"] and r[0].detail["part"] == "a"
    assert math.isclose(r[0].detail["outside_mm"], 50.0)
    assert codes(sp.validate_layout(lay((a, 2700, 300)), K)) == ["part_outside_slab"]
    assert sp.validate_layout(lay((a, 200, 200)), K) == []                    # on the slab edge is inside
    # a rotated part: R(90) puts it left of its origin
    assert sp.validate_layout(lay((a, 700, 300, 90.0)), K) == []
    assert codes(sp.validate_layout(lay((a, 500, 300, 90.0)), K)) == ["part_outside_slab"]
    # two parts that overlap, also when no vertex of one lies in the other
    r = sp.validate_layout(lay((a, 300, 300), (b, 800, 500)), K)
    assert codes(r) == ["parts_overlap"] and r[0].detail["parts"] == ["a", "b"]
    cross = lay((part("h", rect(900, 100)), 300, 600), (part("v", rect(100, 900)), 700, 300))
    assert codes(sp.validate_layout(cross, K)) == ["parts_overlap"]
    assert codes(sp.validate_layout(lay((a, 300, 300), (b, 300, 300)), K)) == ["parts_overlap"]       # the same place


def test_gap_below_the_kerf_is_kerf_wider_than_gap():
    a, b = part("a", rect(600, 400)), part("b", rect(600, 400))
    for gap in (3.0, 0.5, 0.0):                                # 0: the parts touch
        L = lay((a, 300, 300), (b, 900 + gap, 300))
        r = sp.validate_layout(L, K)
        assert codes(r) == ["kerf_wider_than_gap"]
        d = r[0].detail
        assert d["parts"] == ["a", "b"] and math.isclose(d["gap"], gap, abs_tol=1e-9)
        assert d["kerf"] == K and math.isclose(d["needed"], K) and d["edges"] == [1, 3]
        p = plan(L)
        assert not p.ok and codes(p.refusals) == ["kerf_wider_than_gap"] and p.cuts == []
        assert refused(sp.to_records, p, chain(), None)[0] == "kerf_wider_than_gap"
    # the gap is the kerf of the blade at hand: a wider blade refuses what a thinner one cuts
    L = lay((a, 300, 300), (b, 900 + K, 300))
    assert sp.validate_layout(L, K) == [] and codes(sp.validate_layout(L, K + 0.5)) == ["kerf_wider_than_gap"]
    # a corner that touches an edge
    r = sp.validate_layout(lay((a, 300, 300), (part("d", [(0, 0), (200, 200), (0, 400), (-200, 200)]), 1100, 300)), K)
    assert codes(r) == ["kerf_wider_than_gap"] and r[0].detail["gap"] <= 1e-9
    # a bevelled edge needs its wider kerf at the top and its lean at the underside
    m = part("m", rect(600, 400), bevels=[0.0, 45.0, 0.0, 0.0])
    need = K / math.cos(math.radians(45.0)) + T * math.tan(math.radians(45.0))
    r = sp.validate_layout(lay((m, 300, 300), (b, 900 + 20.0, 300)), K)
    assert codes(r) == ["kerf_wider_than_gap"] and math.isclose(r[0].detail["needed"], need)
    assert sp.validate_layout(lay((m, 300, 300), (b, 900 + need + 1e-3, 300)), K) == []
    u = part("u", rect(600, 400), bevels=[0.0, -45.0, 0.0, 0.0])              # an undercut takes no room below
    assert sp.validate_layout(lay((u, 300, 300), (b, 900 + K / math.cos(math.radians(45.0)), 300)), K) == []
    assert codes(sp.validate_layout(lay((u, 300, 300), (b, 900 + K, 300)), K)) == ["kerf_wider_than_gap"]


def test_a_part_on_or_touching_a_slab_defect_is_refused():
    a = part("a", rect(600, 400))
    flaw = [(1000.0, 300.0), (1200.0, 300.0), (1200.0, 500.0), (1000.0, 500.0)]
    r = sp.validate_layout(lay((a, 700, 350), defects=[flaw]), K)
    assert codes(r) == ["part_on_defect"] and r[0].detail["touching"] is False and r[0].detail["defect"] == 0
    # the part touches the defect along an edge, and at one corner: touching counts
    for x, y in ((400, 300), (400, 500)):
        r = sp.validate_layout(lay((a, x, y), defects=[flaw]), K)
        assert codes(r) == ["part_on_defect"] and r[0].detail["touching"] is True
        assert r[0].detail["distance_mm"] <= 1e-9
        p = plan(lay((a, x, y), defects=[flaw]))
        assert not p.ok and codes(p.refusals) == ["part_on_defect"]
    assert sp.validate_layout(lay((a, 399, 300), defects=[flaw]), K) == []    # 1 mm clear
    # a defect inside a part
    assert codes(sp.validate_layout(lay((a, 900, 250), defects=[[(1050.0, 350.0), (1100.0, 350.0),
                                                                 (1100.0, 400.0)]]), K)) == ["part_on_defect"]
    # a defect clear of the part, in the way of the overcut of one cut: a warning, not a refusal
    p = plan(lay((a, 300, 300), defects=[[(895.0, 800.0), (920.0, 800.0), (920.0, 850.0), (895.0, 850.0)]]))
    right = next(c for c in p.cuts if c.serves == [{"part": "a", "edge": 1}])
    assert [(w["cut"], w["defect"]) for w in p.warnings if w["code"] == "cut_through_defect"] == [(right.id, 0)]
    assert not any(r.code == "part_on_defect" for r in p.refusals)


# ---------------------------------------------------------------- cuts
def test_two_rectangles_a_kerf_apart_share_one_cut():
    a, b = part("a", rect(600, 400)), part("b", rect(600, 400))
    L = lay((a, 300, 300), (b, 900 + K, 300))
    cuts, rems = sp.cuts(L, blade(), rules())
    assert [c.id for c in cuts] == list(range(1, 8)) and rems == []
    shared = [c for c in cuts if c.kind == "shared"]
    assert len(shared) == 1 and [c.kind for c in cuts].count("edge") == 6
    c = shared[0]
    # one cut on the middle line of the kerf, serving both edges
    assert c.side == "centre" and c.bevel == 0.0 and c.a == (902.0, 300.0) and c.b == (902.0, 700.0)
    assert c.serves == [{"part": "a", "edge": 1}, {"part": "b", "edge": 3}]
    assert len(c.passes) == 4 and all(p.edge == c.id and p.kerf == K for p in c.passes)
    assert all(math.isclose(p.start[0], 902.0) and math.isclose(p.end[0], 902.0) for p in c.passes)
    xs = sorted({round(p[0], 9) for p in c.footprint["bottom"]})
    assert xs == [900.0, 904.0]                                # the kerf strip lies between the two edges
    assert c.ends["a"]["state"] == c.ends["b"]["state"] == "overcut"
    assert math.isclose(c.ends["a"]["overcut_mm"], E0 + CC)
    no_blade_in_a_part(L, cuts)
    # a taller neighbour: the shared cut runs over the longer edge, and the cut along the top of the shorter part
    # stops short of the neighbour (a T-junction leaves a remainder)
    tall = part("b", rect(600, 500))
    L = lay((a, 300, 300), (tall, 900 + K, 300))
    cuts, rems = sp.cuts(L, blade(), rules())
    c = next(c for c in cuts if c.kind == "shared")
    assert (c.a, c.b) == ((902.0, 300.0), (902.0, 800.0)) and len(cuts) == 7
    top = next(c for c in cuts if c.serves == [{"part": "a", "edge": 2}])
    assert [(r.cut_id, r.end, r.vertex) for r in rems] == [(top.id, "a", (900.0, 700.0))]
    assert math.isclose(rems[0].length_mm, STOP - K) and rems[0].top_mm == 0.0
    no_blade_in_a_part(L, cuts)
    # one micron more than the kerf: no shared cut, each edge gets its own
    cuts, _ = sp.cuts(lay((a, 300, 300), (b, 900 + K + 0.001, 300)), blade(), rules())
    assert len(cuts) == 8 and all(c.kind == "edge" and c.side == "right" for c in cuts)
    # a bevelled edge never shares
    m = part("m", rect(600, 400), bevels=[0.0, 30.0, 0.0, 0.0])
    cuts, _ = sp.cuts(lay((m, 300, 300), (b, 1000, 300)), blade(), rules())
    assert [c.kind for c in cuts].count("mitre") == 1 and not any(c.kind == "shared" for c in cuts)
    mitre = next(c for c in cuts if c.kind == "mitre")
    assert mitre.bevel == 30.0 and len(mitre.passes) == 4 and all(p.bevel == 30.0 for p in mitre.passes)


def test_an_l_part_next_to_a_neighbour_stops_short_with_the_right_remainder():
    """The reflex corner of the L stops both of its cuts (stage A: e(d) - e(d - h_b) + corner_clearance). A
    neighbour one kerf beyond the end of a cut stops it a kerf earlier, with nothing left at the slab top."""
    ell, n = part("ell", ELL), part("n", rect(600, 200))
    L = lay((ell, 500, 500), (n, 500, 1100 + K))
    assert sp.validate_layout(L, K) == []
    cuts, rems = sp.cuts(L, blade(), rules())
    assert len(cuts) == 9 and [c.kind for c in cuts].count("shared") == 1
    by = {(c.serves[0]["part"], c.serves[0]["edge"]): c for c in cuts}
    got = {(r.cut_id, r.end): r for r in rems}
    e2, e3 = by[("ell", 2)].id, by[("ell", 3)].id
    assert set(got) == {(e2, "b"), (e3, "a"), (e3, "b")}
    for key in ((e2, "b"), (e3, "a")):                         # at the reflex vertex (800, 800)
        r = got[key]
        assert r.vertex == (800.0, 800.0) and r.kind == "stop_short" and r.part_id == "ell"
        assert math.isclose(r.length_mm, STOP) and math.isclose(r.top_mm, CC) and math.isclose(r.depth_mm, T + 1.0)
    r = got[(e3, "b")]                                         # the neighbour is one kerf beyond (800, 1100)
    assert r.vertex == (800.0, 1100.0) and math.isclose(r.length_mm, STOP - K) and r.top_mm == 0.0
    assert by[("ell", 3)].ends["b"] == {"state": "stop_short", "overcut_mm": 0.0,
                                        "uncut_bottom_mm": r.length_mm, "uncut_top_mm": 0.0}
    assert by[("ell", 3)].ends["a"]["state"] == "stop_short" and by[("ell", 2)].ends["a"]["state"] == "overcut"
    # the top chord of the last pass ends corner_clearance before the neighbour
    last = by[("ell", 3)].passes[-1]
    assert math.isclose(max(last.start[1], last.end[1]) + E0, 1100.0 + K - CC)
    no_blade_in_a_part(L, cuts)
    # the shared cut serves the top of the L and the bottom of the neighbour, over the longer edge
    s = next(c for c in cuts if c.kind == "shared")
    assert s.serves == [{"part": "ell", "edge": 4}, {"part": "n", "edge": 0}]
    assert s.a == (1100.0, 1102.0) and s.b == (500.0, 1102.0) and not s.edge_to_edge


def test_a_reflex_corner_with_a_neighbour_in_its_notch_shares_two_cuts_that_stop_short():
    ell, n = part("ell", ELL), part("n", rect(300 - K, 300 - K))
    L = lay((ell, 500, 500), (n, 800 + K, 800 + K))
    assert sp.validate_layout(L, K) == []
    cuts, rems = sp.cuts(L, blade(), rules())
    shared = [c for c in cuts if c.kind == "shared"]
    assert len(cuts) == 8 and len(shared) == 2
    assert [c.serves for c in shared] == [[{"part": "ell", "edge": 2}, {"part": "n", "edge": 0}],
                                          [{"part": "ell", "edge": 3}, {"part": "n", "edge": 3}]]
    assert (shared[0].a, shared[0].b) == ((1100.0, 802.0), (800.0, 802.0))
    assert (shared[1].a, shared[1].b) == ((802.0, 800.0), (802.0, 1100.0))
    # both stop short of the L at the reflex corner: the neighbour stays held at that corner
    assert sorted((r.cut_id, r.end, r.vertex) for r in rems) == [(shared[0].id, "b", (800.0, 802.0)),
                                                                 (shared[1].id, "a", (802.0, 800.0))]
    assert all(math.isclose(r.length_mm, STOP) and r.part_id == "ell + n" for r in rems)
    no_blade_in_a_part(L, cuts)
    # half a millimetre closer: the gap is below the kerf
    r = sp.validate_layout(lay((ell, 500, 500), (n, 800 + K - 0.5, 800 + K)), K)
    assert codes(r) == ["kerf_wider_than_gap"] and math.isclose(r[0].detail["gap"], K - 0.5)


def test_a_sink_cutout_gives_four_cuts_and_corner_remainders():
    p = part("top", rect(1200, 700), cutouts=(sink(300, 150, 500, 400),))
    L = lay((p, 600, 500))
    cuts, rems = sp.cuts(L, blade(), rules())
    sinks = [c for c in cuts if c.kind == "cutout"]
    assert len(sinks) == 4 and [c.id for c in sinks] == [1, 2, 3, 4]              # before the outline
    assert all(c.side == "left" and c.serves == [{"part": "top", "cutout": 0, "edge": i}] and len(c.passes) == 4
               for i, c in enumerate(sinks))
    hole = np.array([(900.0, 650.0), (1400.0, 650.0), (1400.0, 1050.0), (900.0, 1050.0)])
    assert [(c.a, c.b) for c in sinks] == [(tuple(hole[i]), tuple(hole[(i + 1) % 4])) for i in range(4)]
    # every corner stops short: a remainder at each end of each cut, two at each corner
    assert len(rems) == 8 and all(c.ends[e]["state"] == "stop_short" for c in sinks for e in "ab")
    assert all(r.kind == "stop_short" and r.part_id == "top" and math.isclose(r.length_mm, STOP)
               and math.isclose(r.top_mm, CC) for r in rems)
    assert sorted(r.vertex for r in rems) == sorted(tuple(v) for v in hole for _ in range(2))
    assert sorted((r.cut_id, r.end) for r in rems) == [(i, e) for i in (1, 2, 3, 4) for e in "ab"]
    no_blade_in_a_part(L, cuts)
    # the kerf lies inside the cutout
    for c in sinks:
        assert all(sp._sd(hole, [q])[0] <= 1e-9 for q in c.footprint["top"])
    # a corner radius cannot be sawn: the cuts run between the tangent points, each rounded corner is listed
    p = part("top", rect(1200, 700), cutouts=(sink(300, 150, 500, 400, radius=20.0),))
    L = lay((p, 600, 500))
    cuts, rems = sp.cuts(L, blade(), rules())
    sinks = [c for c in cuts if c.kind == "cutout"]
    assert (sinks[0].a, sinks[0].b) == ((920.0, 650.0), (1380.0, 650.0))
    arcs = [r for r in rems if r.kind == "corner_radius"]
    assert len(rems) == 12 and len(arcs) == 4 and sorted(r.vertex for r in arcs) == sorted(tuple(v) for v in hole)
    assert all(r.cut_id is None and r.part_id == "top" and math.isclose(r.length_mm, 20.0 * math.pi / 2)
               and r.depth_mm == T for r in arcs)
    assert all(math.isclose(r.length_mm, STOP) for r in rems if r.kind == "stop_short")
    no_blade_in_a_part(L, cuts)
    # a cutout too short for the blade between its corners is a typed refusal with the cut it belongs to
    small = part("top", rect(1200, 700), cutouts=(sink(300, 150, 500, 250),))
    c, r = refused(sp.cuts, lay((small, 600, 500)), blade(), rules())
    assert c == "blade_runout_exceeds_edge" and r.detail["serves"] == [{"part": "top", "cutout": 0, "edge": 1}]
    p = plan(lay((small, 600, 500)))
    assert not p.ok and codes(p.refusals) == ["blade_runout_exceeds_edge"] * 2 and p.axis_cuts() == []


def test_a_vertical_edge_on_the_slab_outline_gets_no_cut_and_a_bed_too_thin_is_refused():
    a = part("a", rect(600, 400))
    L = lay((a, 200, 200))                                     # two edges on the slab outline
    p = plan(L)
    assert [c.serves[0]["edge"] for c in p.cuts] == [1, 2] or [c.serves[0]["edge"] for c in p.cuts] == [2, 1]
    assert [(w["code"], w["part"], w["edge"]) for w in p.warnings if w["code"] == "slab_edge_is_part_edge"] == \
        [("slab_edge_is_part_edge", "a", 0), ("slab_edge_is_part_edge", "a", 3)]
    # a bevelled edge on the slab outline is still cut
    m = part("m", rect(600, 400), bevels=[0.0, 0.0, 0.0, 30.0])
    cuts, _ = sp.cuts(lay((m, 200, 200)), blade(), rules())
    assert sorted(c.serves[0]["edge"] for c in cuts) == [1, 2, 3]
    # the rules may not let the blade deeper into the bed than this slab's bed allows
    c, r = refused(sp.cuts, lay((a, 300, 300), bed_depth=10.0), blade(), rules())
    assert c == "bed_too_thin" and r.detail == {"bed_depth": 10.0, "rule_bed_depth": 30.0}
    assert codes(plan(lay((a, 300, 300), bed_depth=10.0)).refusals) == ["bed_too_thin"]


def test_quantity_over_one_places_and_cuts_every_copy():
    a = part("a", rect(600, 400), cutouts=(sink(150, 50, 300, 300),), quantity=3)
    L = lay((a, 300, 300), (a, 900 + K, 300), (a, 1700, 1200, 90.0))
    inst = L.instances()
    assert [i.id for i in inst] == ["a#1", "a#2", "a#3"]
    assert np.allclose(inst[2].P, [(1700, 1200), (1700, 1800), (1300, 1800), (1300, 1200)])         # exact at 90 deg
    assert np.allclose(inst[2].cutouts[0]["outline"][0], (1650, 1350))
    assert sp.validate_layout(L, K) == []
    cuts, rems = sp.cuts(L, blade(), rules())
    # 12 cutout cuts, one shared cut between copy 1 and 2, three more edges each, three edges of copy 3 (one edge
    # lies on the slab outline)
    kinds = [c.kind for c in cuts]
    assert (kinds.count("cutout"), kinds.count("shared"), kinds.count("edge")) == (12, 1, 9)
    assert next(c for c in cuts if c.kind == "shared").serves == [{"part": "a#1", "edge": 1},
                                                                  {"part": "a#2", "edge": 3}]
    assert len(rems) == 24 and {r.part_id for r in rems} == {"a#1", "a#2", "a#3"}
    no_blade_in_a_part(L, cuts)


# ---------------------------------------------------------------- order
def job():
    return sp.load_job(JOB)


def test_guillotine_first_puts_edge_to_edge_cuts_first_and_cutouts_before_their_outline():
    j = job()
    cuts, _ = sp.cuts(j["layout"], j["blade"], j["rules"])
    assert [c.id for c in cuts] == list(range(1, 19))
    assert sp.order(cuts, j["layout"], "given") == cuts
    out = sp.order(cuts, j["layout"], "guillotine_first")
    assert sorted(c.id for c in out) == list(range(1, 19))
    # the two cuts that run from slab edge to slab edge come first, the longest first (a tie: the lower number)
    through = [c for c in cuts if c.edge_to_edge]
    assert len(through) == 2 and out[:2] == sorted(through, key=lambda c: (-c.length, c.id))
    assert all(c.ends["a"]["state"] == c.ends["b"]["state"] == "overcut" for c in through)
    assert through[0].kind == "shared" and [v["part"] for v in through[0].serves] == ["counter", "splash", "side",
                                                                                      "tread"]
    # then part by part: the cuts of one part stay together, the cutouts of a part before its outline
    owner = [c.serves[0]["part"] for c in out[2:]]
    assert [o for i, o in enumerate(owner) if i == 0 or owner[i - 1] != o] == ["splash", "counter", "side", "tread"]
    place = {c.id: i for i, c in enumerate(out)}
    sink_cuts = [c for c in cuts if c.kind == "cutout"]
    outline = [c for c in cuts if c.kind != "cutout" and sp._serves(c, "counter") and not c.edge_to_edge]
    assert len(sink_cuts) == 4 and len(outline) == 3
    assert max(place[c.id] for c in sink_cuts) < min(place[c.id] for c in outline)
    # the as-built order has them first as well
    assert max(c.id for c in sink_cuts) < min(c.id for c in cuts if c.kind != "cutout" and sp._serves(c, "counter"))
    assert refused(sp.order, cuts, j["layout"], "shortest")[0] == "value_out_of_range"
    assert refused(sp.order, cuts, j["layout"], None)[0] == "value_unset"


# ---------------------------------------------------------------- freed pieces
def sink_part_layout():
    return lay((part("top", rect(1200, 700), cutouts=(sink(300, 150, 500, 400),)), 600, 500))


def test_a_cut_through_a_freed_part_is_loose_piece_cut():
    pytest.importorskip("manifold3d", reason=NO_MANIFOLD)
    L = sink_part_layout()
    good = plan(L, "given")                                    # as built: the cutout first
    assert good.ok and [c.kind for c in good.cuts] == ["cutout"] * 4 + ["edge"] * 4
    assert [(f["after_cut"], f["kind"], f["parts"]) for f in good.freed if f["kind"] == "part"] == [(8, "part",
                                                                                                     ["top"])]
    # the freed piece is the part, less the kerfs sawn inside its cutout
    assert 0.99 * 1200.0 * 700.0 < next(f for f in good.freed if f["kind"] == "part")["area_mm2"] < 1200.0 * 700.0
    # the caller's order: the outline first. The part is free after its fourth cut; the sink would be sawn in a
    # loose piece
    bad = plan(L, "given", given_order=[5, 6, 7, 8, 1, 2, 3, 4])
    assert not bad.ok and codes(bad.refusals) == ["loose_piece_cut"] * 4
    assert [(r.detail["cut"], r.detail["parts"], r.detail["freed_after_cut"]) for r in bad.refusals] == \
        [(i, ["top"], 4) for i in (5, 6, 7, 8)]
    assert [c.kind for c in bad.cuts] == ["edge"] * 4 + ["cutout"] * 4 and bad.axis_cuts() == []
    assert refused(sp.to_records, bad, chain(), None)[0] == "loose_piece_cut"
    assert "REFUSED" in bad.summary() and "loose_piece_cut" in bad.summary()
    # the pieces themselves, without a plan
    cuts, _ = sp.cuts(L, blade(), rules())
    freed = sp.freed_pieces(L, cuts[4:] + cuts[:4])
    assert [(f["after_cut"], f["kind"]) for f in freed if f["kind"] == "part"] == [(8, "part")]
    for wrong in ([1, 2, 3], [1, 2, 3, 4, 5, 6, 7, 7], [1, 2, 3, 4, 5, 6, 7, 9], [1.0, 2, 3, 4, 5, 6, 7, 8]):
        assert refused(plan, L, "given", given_order=wrong)[0] == "value_out_of_range"
    # a known limit of guillotine_first: on a slab only 20 mm larger than the part, all four outline cuts run from
    # slab edge to slab edge and come first, so the sink would be sawn in the freed part. Refused, not passed
    tight = lay((part("top", rect(1200, 700), cutouts=(sink(300, 150, 500, 400),)), 600, 500),
                outline=[(580.0, 480.0), (1820.0, 480.0), (1820.0, 1220.0), (580.0, 1220.0)])
    g = plan(tight, "guillotine_first")
    assert [c.edge_to_edge for c in g.cuts] == [True] * 4 + [False] * 4
    assert not g.ok and codes(g.refusals) == ["loose_piece_cut"] * 4
    assert plan(tight, "given").ok


def test_freed_pieces_of_the_example_job_and_the_waste_warnings():
    pytest.importorskip("manifold3d", reason=NO_MANIFOLD)
    j = job()
    p = sp.plan(j["layout"], j["blade"], j["rules"], Chain.load(j["machine"]), j["policy"])
    assert p.ok and [c.id for c in p.cuts] == list(range(1, 19))
    parts = [(f["after_cut"], f["parts"]) for f in p.freed if f["kind"] == "part"]
    # the strip is free after its two end cuts; the other three parts hang together on their remainders and count
    # as one freed piece once the last outline cut is made
    assert parts == [(4, ["splash"]), (18, ["counter", "side", "tread"])]
    waste = [f for f in p.freed if f["kind"] == "waste"]
    assert len(waste) == 8 and waste[0]["after_cut"] == 2 and all(f["parts"] == [] for f in waste)
    assert math.isclose(waste[0]["area_mm2"], 3000.0 * (1800.0 - 978.0))       # the slab above the strip's kerf
    w = [x for x in p.warnings if x["code"] == "freed_waste_cut"]
    assert [(x["cut"], x["freed_after_cut"]) for x in w] == [(3, 2), (4, 2), (10, 9), (16, 14), (18, 14)]
    assert all("operator stop" in x["text"] for x in w)
    area = sum(f["area_mm2"] for f in p.freed)
    assert area < 3000.0 * 1600.0


def test_without_manifold3d_the_plan_is_refused_not_passed(monkeypatch):
    """The freed pieces cannot be checked without the boolean engine. The plan is then refused, in every
    environment: the package is hidden here, whether it is installed or not."""
    monkeypatch.setitem(sys.modules, "manifold3d", None)
    L = sink_part_layout()
    assert sp.validate_layout(L, K) == []                      # the numpy checks of the layout still run
    assert codes(sp.validate_layout(lay((part("a", rect(600, 400)), 150, 300)), K)) == ["part_outside_slab"]
    p = plan(L)
    assert not p.ok and codes(p.refusals) == ["freed_not_checked"] and p.freed == []
    assert p.refusals[0].detail == {"package": "manifold3d"} and "REFUSED" in p.summary()
    assert len(p.cuts) == 8 and p.axis_cuts() == []            # the cuts are shown, none is put on the machine
    assert refused(sp.to_records, p, chain(), None)[0] == "freed_not_checked"
    assert refused(sp.post_checked, p, SAW)[0] == "freed_not_checked"
    cuts, _ = sp.cuts(L, blade(), rules())
    assert refused(sp.freed_pieces, L, cuts)[0] == "freed_not_checked"
    d = p.to_dict()
    assert d["ok"] is False and sp.SlabPlan.from_dict(json.loads(json.dumps(d))).to_dict() == d


# ---------------------------------------------------------------- nest
def test_nest_without_pyclipper_is_a_typed_refusal_never_a_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyclipper", None)
    parts = [part("a", rect(600, 400), quantity=2), part("b", ELL)]
    c, r = refused(sp.layout, slab(), parts, None, 10.0, True)
    assert c == "nest_not_available" and r.detail == {"package": "pyclipper"}
    assert refused(sp.layout, slab(), parts, None, None, True)[0] == "value_unset"      # the spacing is not assumed
    with pytest.raises(MachineError, match="not both"):
        sp.layout(slab(), parts, [sp.Placement("b", 300, 300, 0.0)], 10.0, True)


def test_nest_places_every_copy_with_the_gap():
    pytest.importorskip("pyclipper", reason=NO_PYCLIPPER)
    parts = [part("a", rect(600, 400), quantity=2), part("b", ELL)]
    flaw = [(1000.0, 300.0), (1200.0, 300.0), (1200.0, 500.0), (1000.0, 500.0)]
    L = sp.layout(slab(defects=[flaw]), parts, None, 10.0, True)
    assert [i.id for i in L.instances()] == ["a#1", "a#2", "b"] and L.gap == 10.0
    assert sp.validate_layout(L, K) == []
    again = sp.layout(slab(defects=[flaw]), parts, None, 10.0, True)
    assert again.to_dict() == L.to_dict()
    c, r = refused(sp.layout, slab(outline=rect(700, 500)), parts, None, 10.0, True)
    assert c == "part_outside_slab" and r.detail["wanted"] == 3


# ---------------------------------------------------------------- the plan, the post and the read-backs
@pytest.fixture(scope="module")
def example():
    pytest.importorskip("manifold3d", reason=NO_MANIFOLD)
    j = job()
    return j, sp.plan(j["layout"], j["blade"], j["rules"], Chain.load(j["machine"]), j["policy"])


def test_acceptance_the_example_slab_plans_posts_and_reads_back_twice(example):
    """Three rectangles, one L-shaped polygon and one sink cutout on one slab, for the EXAMPLE bridge saw."""
    j, p = example
    inst = p.layout.instances()
    assert [i.id for i in inst] == ["counter", "splash", "side", "tread"] and len(inst[0].cutouts) == 1
    assert [len(i.P) for i in inst] == [4, 4, 4, 6] and "reflex" in ds.corner_types(inst[3].P)
    assert p.ok and p.refusals == [] and p.policy == "guillotine_first" and p.machine == "example_bridge_saw_5axis"
    kinds = [c.kind for c in p.cuts]
    assert len(p.cuts) == 18 and (kinds.count("shared"), kinds.count("edge"), kinds.count("mitre"),
                                  kinds.count("cutout")) == (2, 11, 1, 4)
    assert sum(len(c.passes) for c in p.cuts) == 73 and len(p.axis_cuts()) == 73
    mitre = next(c for c in p.cuts if c.kind == "mitre")
    assert mitre.bevel == -45.0 and len(mitre.passes) == 5 and mitre.serves == [{"part": "tread", "edge": 1}]
    assert all(a.a_deg == 45.0 for a in mitre.axis) and all(a.a_deg == 0.0 for c in p.cuts if c is not mitre
                                                             for a in c.axis)
    no_blade_in_a_part(p.layout, p.cuts)
    # every edge of every part and every side of the cutout is made by exactly one cut, and the kerf strip of that
    # cut lies against the edge (its middle is on the strip's boundary)
    made = sorted((v["part"], v.get("cutout", -1), v["edge"]) for c in p.cuts for v in c.serves)
    assert made == sorted([(i.id, -1, e) for i in inst for e in range(len(i.P))] + [("counter", 0, e)
                                                                                    for e in range(4)])
    by = {i.id: i for i in inst}
    for c in p.cuts:
        for v in c.serves:
            i = by[v["part"]]
            a, b = i.cutouts[v["cutout"]]["sides"][v["edge"]] if "cutout" in v else \
                (i.P[v["edge"]], i.P[(v["edge"] + 1) % len(i.P)])
            assert abs(sp._sd(np.array(c.footprint["top"]), [0.5 * (a + b)])[0]) <= 1e-6, (c.id, v)
    # every remainder is listed: in the plan, in its JSON and in the summary; every end that stops short has one
    assert len(p.remainders) == 18
    stops = sorted((c.id, e) for c in p.cuts for e in "ab" if c.ends[e]["state"] == "stop_short")
    assert stops == sorted((r.cut_id, r.end) for r in p.remainders if r.kind == "stop_short") and len(stops) == 14
    assert [r.kind for r in p.remainders].count("corner_radius") == 4
    text = p.summary()
    assert "remainders for a follow-up tool: 18" in text
    assert all("  R{}: ".format(n + 1) in text for n in range(18)) and "fabricator's review is pending" in text
    assert len(p.to_dict()["remainders"]) == 18 and all(r.length_mm > 0.0 for r in p.remainders)
    # posted for the example machine, read back twice
    out = sp.post_checked(p, j["machine"])
    assert len(out.texts) == 1
    lines = out.texts[0].splitlines()
    # 438 measured lines plus the alpha banner line every posted file carries (post.ALPHA_BANNER, owner 2026-12-07)
    assert len(lines) == 439 and post.ALPHA_BANNER in lines[2]
    assert "PLACEHOLDER" in out.texts[0] and "Simulation only" in out.texts[0]
    assert out.first.ok and out.first.matched == out.first.n == 342 and out.first.rotary_mismatch == 0
    assert out.first.max_tip_err <= 2e-3
    assert out.second.ok and out.second.lines[-1].startswith(
        "read-back 2: PASS: 73 of 73 planned cuts found once and in order, 344 motion blocks")
    assert not any(ln.startswith("FAIL") for ln in out.second.lines) and out.ok
    assert sum(1 for ln in lines if ln.startswith("G1 ")) == 3 * 73
    # the optional operator stops before the cuts through freed waste: spindle and water off, wait, on again
    stops = sp.post_checked(p, j["machine"], operator_stops=True)
    assert stops.ok and stops.texts[0].count("M0") == out.texts[0].count("M0") + 5
    assert stops.texts[0].count("M5") == out.texts[0].count("M5") + 5
    assert stops.texts[0].count("Operator stop: take the freed waste away") == 5
    # a tampered head word fails read-back 2
    turn = next(ln for ln in lines if ln.startswith("G0 C") and "A" not in ln)
    bad = [out.texts[0].replace(turn, turn.replace("C", "C1", 1) if turn[4] != "-" else turn.replace("C-", "C-1", 1),
                                1)]
    assert not bs.readback(bad, j["machine"], p.axis_cuts()).ok


def test_the_plan_json_round_trips_and_the_same_input_gives_the_same_json(example):
    j, p = example
    d = p.to_dict()
    text = json.dumps(d, sort_keys=True)
    assert d["schema"] == sp.SCHEMA and d["ok"] is True and json.loads(text) == d
    q = sp.SlabPlan.from_dict(json.loads(text))
    assert q.to_dict() == d and q.ok and q.summary() == p.summary()
    assert q.layout == p.layout and q.blade == p.blade and q.rules == p.rules
    # the reloaded plan posts the same program
    assert sp.post_checked(q, j["machine"]).texts == sp.post_checked(p, j["machine"]).texts
    # determinism: the job planned again gives the same JSON, byte for byte
    k = job()
    again = sp.plan(k["layout"], k["blade"], k["rules"], Chain.load(k["machine"]), k["policy"])
    assert json.dumps(again.to_dict(), sort_keys=True) == text
    with pytest.raises(MachineError, match="schema"):
        sp.SlabPlan.from_dict(dict(d, schema="other"))


def test_a_machine_refusal_is_listed_and_a_plan_for_another_machine_is_not_posted(example):
    j, p = example
    # a slab that reaches beyond the EXAMPLE travel of the bridge
    far = sp.Slab([(200.0, 200.0), (4300.0, 200.0), (4300.0, 1800.0), (200.0, 1800.0)], T, TOP, "TEST stone", [],
                  30.0)
    q = sp.plan(sp.layout(far, [part("a", rect(600, 400))], [sp.Placement("a", 3600, 300, 0.0)]), blade(), rules(),
                chain(), "given")
    assert not q.ok and codes(q.refusals) == ["travel_limit"] and q.refusals[0].detail["joint"] == "bridge"
    assert len(q.cuts) == 4 and q.axis_cuts() == []
    other = Chain.from_dict(dict(chain().to_dict(), id="another_saw"))
    with pytest.raises(MachineError, match="made for machine example_bridge_saw_5axis"):
        sp.to_records(p, other, None)
    assert refused(sp.to_records, p, chain(), None, operator_stops="yes")[0] == "value_out_of_range"


def test_the_picture_is_drawn_for_a_plan_and_for_a_refused_plan(example, tmp_path):
    pytest.importorskip("PySide6", reason=NO_PYSIDE)
    j, p = example
    out = sp.picture(p, tmp_path / "plan.png")
    data = out.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 20000
    bad = plan(lay((part("top", rect(1200, 700), cutouts=(sink(300, 150, 500, 250),)), 600, 500)))
    assert not bad.ok and sp.picture(bad, tmp_path / "refused.png").stat().st_size > 5000


def test_the_example_script_writes_no_program_after_a_failed_read_back(tmp_path, monkeypatch):
    """Audit 2026-12-05: examples/bridge_saw_slab.py writes slab_plan.nc only when both read-backs pass. A failed
    read-back 1 (or 2) leaves no program file, also none from an earlier run, and the exit code is 1."""
    pytest.importorskip("manifold3d", reason=NO_MANIFOLD)
    import importlib.util
    spec = importlib.util.spec_from_file_location("bridge_saw_slab_example", ROOT / "examples" / "bridge_saw_slab.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    real = sp.post_checked

    class Failed:                              # a read-back verdict that failed, the rest as measured
        ok = False

        def __init__(self, check):
            self._check = check

        def __getattr__(self, name):
            return getattr(self._check, name)

    for which in ("first", "second"):
        def failing(*a, _which=which, **k):
            p = real(*a, **k)
            setattr(p, _which, Failed(getattr(p, _which)))
            return p
        monkeypatch.setattr(sp, "post_checked", failing)
        out = tmp_path / which
        out.mkdir()
        (out / "slab_plan.nc").write_text("G0 X0 (an earlier run)\n", encoding="utf-8")
        assert ex.main(out) == 1
        assert not (out / "slab_plan.nc").exists(), which
        assert "no program file is written" in (out / "slab_plan_summary.txt").read_text(encoding="utf-8")
    monkeypatch.setattr(sp, "post_checked", real)
    assert ex.main(tmp_path / "pass") == 0 and (tmp_path / "pass" / "slab_plan.nc").stat().st_size > 0


# ---------------------------------------------------------------- the job file
def test_every_value_of_the_example_job_is_labelled_example(tmp_path):
    d = json.loads(JOB.read_text(encoding="utf-8"))
    assert d["placeholder"] is True and "EXAMPLE" in d["note"] and "Simulation only" in d["note"]
    blocks = [d["slab"], d["layout"], d["blade"], d["rules"]] + d["parts"]
    assert all(b["source"].startswith("EXAMPLE") for b in blocks)
    assert "not a cutting recommendation" in d["rules"]["source"] and "no public" in d["blade"]["source"]
    j = sp.load_job(JOB)
    assert j["blade"] == blade() and j["rules"] == rules() and j["policy"] == "guillotine_first"
    assert Path(j["machine"]) == SAW.resolve() and len(j["layout"].placements) == 4
    # a block without a source is refused; an unknown field is refused; a missing block is refused
    for name in ("slab", "layout", "blade", "rules"):
        bad = json.loads(JOB.read_text(encoding="utf-8"))
        del bad[name]["source"]
        (tmp_path / "job.json").write_text(json.dumps(bad), encoding="utf-8")
        c, r = refused(sp.load_job, tmp_path / "job.json")
        assert c == "value_unset" and r.detail["where"] == "job {} source".format(name)
        del bad[name]
        (tmp_path / "job.json").write_text(json.dumps(bad), encoding="utf-8")
        assert refused(sp.load_job, tmp_path / "job.json")[0] == "value_unset"
    bad = json.loads(JOB.read_text(encoding="utf-8"))
    del bad["parts"][1]["source"]
    (tmp_path / "job.json").write_text(json.dumps(bad), encoding="utf-8")
    assert refused(sp.load_job, tmp_path / "job.json")[0] == "value_unset"
    for change in (dict(speed=3), dict(schema="lithocam.slab_job/0")):
        (tmp_path / "job.json").write_text(json.dumps(dict(d, **change)), encoding="utf-8")
        with pytest.raises(MachineError):
            sp.load_job(tmp_path / "job.json")
    del d["rules"]["safe_height"]
    (tmp_path / "job.json").write_text(json.dumps(d), encoding="utf-8")
    assert refused(sp.load_job, tmp_path / "job.json")[0] == "value_unset"
