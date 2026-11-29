# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Disc comb roughing (lithocam.discrough): the properties docs/DISC_ROUGHING.md states, each measured.

Tolerances used here, all stated: the allowance is held to 1e-6 of the stock size (verify_cuts, exact at its
samples) and to the same value by manifold3d's own mesh distance (min_gap) on the removed solid; the volume balance
to 1e-9 of the stock volume; scale invariance to 1e-6 relative.
"""
import math
import struct

import numpy as np
import pytest

mf = pytest.importorskip("manifold3d")

from lithocam import discrough as D  # noqa: E402

BLADE = D.Blade(radius=62.5, kerf=2.0, flange_radius=20.0)          # the 125 mm example blade, flange 40
STOCK = {"xmin": -60.0, "xmax": 60.0, "ymin": -50.0, "ymax": 50.0, "zmin": 0.0, "zmax": 110.0}
SIDES = [D.Orientation.of(a, 90.0) for a in (0.0, 90.0, 180.0, 270.0)]
TOP = D.Orientation.of(0.0, 0.0)
ALLOW = 2.0


def box_like():
    """A stepped block: a base box with a narrower box on it and a notch (flat faces, convex and reflex edges)."""
    a = mf.Manifold.cube((60.0, 40.0, 50.0)).translate((-30.0, -20.0, 0.0))
    b = mf.Manifold.cube((30.0, 24.0, 40.0)).translate((-10.0, -12.0, 50.0))
    c = mf.Manifold.cube((20.0, 60.0, 12.0)).translate((-40.0, -30.0, 20.0))
    return (a + b) - c


def curved():
    """A sphere on a cone frustum: curved faces and a concave waist."""
    s = mf.Manifold.sphere(24.0, 48).translate((0.0, 0.0, 72.0))
    f = mf.Manifold.cylinder(60.0, 30.0, 12.0, 48)
    return s + f


def plan_of(model, stock=STOCK, blade=BLADE, ors=None, scale=1.0, **kw):
    if scale != 1.0:
        model = model.scale((scale,) * 3)
        stock = {k: v * scale for k, v in stock.items()}
        blade = blade.scaled(scale)
    # chips up to 1 cm3 (at scale 1) are not checked as falling pieces; the caller's choice for these shapes
    args = dict(stepdown=6.0 * scale, table_z=0.0, fragment_volume=1000.0 * scale ** 3)
    args.update(kw)
    return model, D.plan_comb(model, stock, blade, ors or SIDES + [TOP], 12.0 * scale, ALLOW * scale, **args)


@pytest.fixture(scope="module")
def plans():
    return {"box": plan_of(box_like()), "curved": plan_of(curved())}


@pytest.mark.parametrize("name", ["box", "curved"])
def test_no_cut_enters_the_allowance(plans, name):
    model, plan = plans[name]
    size = math.sqrt(120.0 ** 2 + 100.0 ** 2 + 110.0 ** 2)
    rep = D.verify_cuts(plan, model, sample=0.5)
    assert rep["cuts"] == len(plan.cuts) > 100
    assert rep["min_part_clearance"] >= ALLOW - 1e-6 * size
    assert rep["min_part_clearance"] < ALLOW + 1.0            # the cuts do come close: the rule is active
    # the same by manifold3d's mesh distance, on everything removed (kerfs, fins, slabs)
    removed = D._as_manifold(STOCK, "stock") - plan.remaining
    assert (removed ^ model).volume() <= 1e-9 * plan.stock_volume
    assert removed.min_gap(model, 3 * ALLOW) >= ALLOW - 1e-6 * size
    assert (model - plan.remaining).volume() <= 1e-9 * plan.stock_volume       # the part is whole inside the stock


@pytest.mark.parametrize("name", ["box", "curved"])
def test_removed_plus_remaining_is_the_stock(plans, name):
    _, plan = plans[name]
    assert plan.removed_volume > 0.3 * plan.stock_volume
    assert abs(plan.balance_error) <= 1e-9
    assert plan.remaining_volume == pytest.approx(plan.remaining.volume())
    assert 0.0 < plan.ground_fraction < 0.5                     # most of the stone leaves as fins, not as slurry
    for o in plan.orientations:
        assert o.removed_volume == pytest.approx(o.stock_before.volume() - o.stock_after.volume(), rel=1e-9)


@pytest.mark.parametrize("name", ["box", "curved"])
def test_depth_never_exceeds_the_flange_limit(plans, name):
    _, plan = plans[name]
    d = np.array([c.depth for c in plan.cuts])
    assert BLADE.max_depth == 42.5
    assert d.max() <= BLADE.max_depth + 1e-9
    assert d.max() > 0.8 * BLADE.max_depth                      # the limit is reached, so it is the active bound
    rep = D.verify_cuts(plan, plans[name][0], sample=2.0)
    assert rep["min_flange_clearance"] >= BLADE.flange_radius - 1e-6
    assert rep["min_table_clearance"] >= -1e-6


@pytest.mark.parametrize("make", [box_like, curved])
def test_scale_invariance(make):
    ors = [SIDES[0], SIDES[1], TOP]
    base = plan_of(make(), ors=ors)[1]
    for f in (0.1, 10.0):
        model, p = plan_of(make(), ors=ors, scale=f)
        assert [len(o.cuts) for o in p.orientations] == [len(o.cuts) for o in base.orientations]
        assert [len(o.fins) for o in p.orientations] == [len(o.fins) for o in base.orientations]
        assert p.removed_volume == pytest.approx(base.removed_volume * f ** 3, rel=1e-6)
        assert p.remaining_volume == pytest.approx(base.remaining_volume * f ** 3, rel=1e-6)
        assert max(c.depth for c in p.cuts) == pytest.approx(max(c.depth for c in base.cuts) * f, rel=1e-9)
        assert abs(p.balance_error) <= 1e-9
        rep = D.verify_cuts(p, model, sample=0.5 * f)
        assert rep["min_part_clearance"] >= ALLOW * f * (1 - 1e-6)


def test_a_cut_moved_into_the_part_is_refused_with_its_index(plans):
    model, plan = plans["box"]
    cuts = [D.Cut(**{k: getattr(c, k) for k in c.__dataclass_fields__}) for c in plan.cuts]
    rep = D.verify_cuts(plan, model, sample=1.0)
    bad = cuts[rep["min_part_clearance_cut"]]
    assert bad.index == rep["min_part_clearance_cut"]
    g = np.asarray(bad.plunge)
    bad.start = tuple(np.asarray(bad.start) + 3.0 * g)          # 3 mm deeper than planned: inside the allowance
    bad.end = tuple(np.asarray(bad.end) + 3.0 * g)
    with pytest.raises(D.CutRefused) as e:
        D.verify_cuts(plan, model, sample=1.0, cuts=cuts)
    assert e.value.cut_index == bad.index and e.value.orientation == bad.orientation
    assert "allowance" in e.value.reason


def test_a_cut_past_the_flange_limit_is_refused_with_its_index(plans):
    model, plan = plans["curved"]
    cuts = [D.Cut(**{k: getattr(c, k) for k in c.__dataclass_fields__}) for c in plan.cuts]
    bad = max(cuts, key=lambda c: c.depth)
    bad.depth = BLADE.max_depth + 0.5
    with pytest.raises(D.CutRefused) as e:
        D.verify_cuts(plan, model, sample=2.0, cuts=cuts)
    assert e.value.cut_index == bad.index and "depth" in e.value.reason
    bad.depth = 0.0                                             # a false depth does not hide the flange: measured
    g = np.asarray(bad.plunge)
    out = np.asarray(bad.lead_in) - np.asarray(bad.start)
    far = 200.0 * g                                             # the whole path, lead points too, pushed in
    for k in ("start", "end", "lead_in", "lead_out"):
        setattr(bad, k, tuple(np.asarray(getattr(bad, k)) + far))
    assert np.linalg.norm(out) > 0
    with pytest.raises(D.CutRefused) as e:
        D.verify_cuts(plan, model, sample=2.0, cuts=cuts)
    assert e.value.cut_index == bad.index


def test_a_cut_that_frees_a_slab_onto_the_blade_is_refused():
    """A horizontal blade cutting through the block above the part frees the top, which rests on the kerf."""
    model = mf.Manifold.cube((40.0, 40.0, 40.0)).translate((-20.0, -20.0, 0.0))
    stock = {"xmin": -40.0, "xmax": 40.0, "ymin": -40.0, "ymax": 40.0, "zmin": 0.0, "zmax": 100.0}
    blade = D.Blade(radius=100.0, kerf=3.0, flange_radius=15.0)
    flat = [D.Orientation.of(0.0, 90.0, 90.0)]
    with pytest.raises(D.CutRefused) as e:
        D.plan_comb(model, stock, blade, flat, 15.0, 2.0, stepdown=21.0, table_z=0.0)
    assert e.value.orientation == 0 and e.value.cut_index >= 0
    assert "rests on it" in e.value.reason
    plan = D.plan_comb(model, stock, blade, flat, 15.0, 2.0, stepdown=21.0, table_z=0.0, on_refusal="skip")
    o = plan.orientations[0]
    assert o.refused and all(isinstance(r, D.CutRefused) for r in o.refused)
    assert o.refused[0].cut_index == e.value.cut_index
    assert not o.slabs                                          # no slab was freed: the refused kerfs were not cut
    assert all(c.index not in {r.cut_index for r in o.refused} for c in o.cuts)
    assert abs(plan.balance_error) <= 1e-9
    D.verify_cuts(plan, model, sample=1.0)
    # unchecked, the same cut frees the slab and the plan lists it
    loose = D.plan_comb(model, stock, blade, flat, 15.0, 2.0, stepdown=21.0, table_z=0.0, check_slabs=False)
    assert loose.orientations[0].slabs and loose.orientations[0].slab_volume > 0
    assert abs(loose.balance_error) <= 1e-9


def test_inputs_without_a_default_must_be_given():
    m = box_like()
    with pytest.raises(TypeError):
        D.plan_comb(m, STOCK, BLADE, SIDES, 12.0, stepdown=6.0)                 # no allowance
    with pytest.raises(TypeError):
        D.plan_comb(m, STOCK, BLADE, SIDES, 12.0, ALLOW)                        # no stepdown
    with pytest.raises(ValueError):
        D.plan_comb(m, STOCK, BLADE, SIDES, 12.0, None, stepdown=6.0)
    with pytest.raises(ValueError):
        D.plan_comb(m, STOCK, BLADE, SIDES, 2.0, ALLOW, stepdown=6.0)           # pitch not above the kerf
    with pytest.raises(ValueError):
        D.plan_comb(m, STOCK, BLADE, SIDES, 12.0, ALLOW, stepdown=6.0, min_fin_thickness=11.0)
    with pytest.raises(ValueError):
        D.Blade(50.0, 2.0, 50.0)                                                # no depth left
    with pytest.raises(ValueError):
        D.Orientation((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)).frame()                 # plunge not in the blade plane


def test_orientation_frames():
    t, g, n = D.Orientation.of(0.0, 90.0).frame()                # from +x, horizontal, vertical blade
    assert np.allclose(g, [-1, 0, 0]) and np.allclose(n, [0, 1, 0]) and np.allclose(np.cross(t, g), n)
    assert abs(t[2]) == pytest.approx(1.0)                       # the blade plane holds z
    t, g, n = D.Orientation.of(0.0, 0.0).frame()                 # from above
    assert np.allclose(g, [0, 0, -1])
    t, g, n = D.Orientation.of(30.0, 90.0, 90.0).frame()         # horizontal blade
    assert abs(n[2]) == pytest.approx(1.0)
    for o in (D.Orientation.of(77.0, 55.0, 20.0), D.Orientation.of(200.0, 120.0, 70.0)):
        t, g, n = o.frame()
        assert np.allclose([t @ g, g @ n, n @ t], 0.0, atol=1e-12)
        assert np.allclose([t @ t, g @ g, n @ n], 1.0)


def test_fin_height_limit_and_break_allowance():
    model = curved()
    _, free = plan_of(model, ors=[SIDES[0]])
    _, capped = plan_of(model, ors=[SIDES[0]], max_fin_height=15.0)
    assert max(f.height for f in free.orientations[0].fins) > 30.0
    assert max(f.height for f in capped.orientations[0].fins) <= 15.0 + 1e-6      # a flat stock face: exact
    assert capped.removed_volume < free.removed_volume
    _, wide = plan_of(model, ors=[SIDES[0]], break_allowance=3.0)
    rep = D.verify_cuts(wide, model, sample=0.5)
    assert rep["min_part_clearance"] >= ALLOW + 3.0 - 1e-6
    assert wide.removed_volume < free.removed_volume
    for f in free.orientations[0].fins:
        assert f.thickness <= 12.0 - BLADE.kerf + 1e-9 and f.volume > 0


def test_guard_and_table_only_take_away():
    model = curved()
    _, plain = plan_of(model, ors=[SIDES[0]], table_z=None)
    _, table = plan_of(model, ors=[SIDES[0]])
    guarded = D.Blade(62.5, 2.0, 20.0, clearance=1.0, guard_radius=70.0, guard_half_angle_deg=100.0)
    _, g = plan_of(model, ors=[SIDES[0]], blade=guarded)
    assert table.removed_volume < plain.removed_volume           # the rim cannot reach the stock next to the table
    assert g.removed_volume < table.removed_volume
    assert max(c.depth for c in g.cuts) <= guarded.max_depth + 1e-9
    D.verify_cuts(g, model, sample=1.0)


def test_remainder_and_time_use_the_named_inputs(plans):
    model, plan = plans["curved"]
    r = D.remainder(model, plan.remaining, ALLOW, cell=2.0)
    assert r["inside_model"] == pytest.approx(plan.model_volume, rel=0.03)
    assert r["shell"] + r["excess"] == pytest.approx(r["exact_left"], rel=0.08)       # voxel measure, cell 2
    assert r["exact_left"] == pytest.approx(plan.remaining_volume - plan.model_volume)
    e = D.time_estimate(plan, feed_mm_min=1000.0, plunge_mm_min=500.0, rapid_mm_s=100.0)
    cut_len = sum(c.length + np.linalg.norm(np.subtract(c.start, c.plunge_from)) for c in plan.cuts)
    for c in plan.cuts:                                           # the feed plunge starts between lead-in and start
        a, b, f = (np.asarray(x) @ np.asarray(c.plunge) for x in (c.lead_in, c.start, c.plunge_from))
        assert a - 1e-9 <= f <= b + 1e-9
    assert e.lengths["cut_mm"] == pytest.approx(cut_len, rel=1e-6)
    assert e.seconds > 60.0 * sum(c.length for c in plan.cuts) / 1000.0              # never faster than the feed
    slow = D.time_estimate(plan, feed_mm_min=500.0, plunge_mm_min=500.0, rapid_mm_s=100.0)
    assert slow.seconds > e.seconds


def test_choose_orientations_is_greedy_on_removed_volume():
    model = curved()
    cands = [SIDES[0], SIDES[2], TOP]
    chosen, log = D.choose_orientations(model, STOCK, BLADE, cands, 12.0, ALLOW, count=2, stepdown=6.0,
                                        table_z=0.0)
    assert len(chosen) == 2 and len(log) == 2
    assert log[0]["gain"] == max(v for _, v in log[0]["candidates"])
    assert log[1]["gain"] <= log[0]["gain"]


def _read_stl(path):
    with open(path, "rb") as f:
        f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        rec = np.frombuffer(f.read(), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")], count=n)
    return rec["v"].astype(float)


def test_public_sample_statue_when_cached():
    """The Smithsonian CC0 statue of examples/statue_turntable.py, from the example's cache (skipped when the
    example has not been run on this machine). Two side orientations with a 350 mm blade."""
    from lithocam import statue as S
    p = S.cache_dir() / "si_washington" / "statue_irb6700.stl"
    if not p.exists():
        pytest.skip("the statue example cache is not on this machine")
    V, F = S.weld(_read_stl(p))
    lo, hi = V.min(0), V.max(0)
    stock = (lo - [20.0, 20.0, 0.0], hi + [20.0, 20.0, 20.0])
    blade = D.Blade(175.0, 3.2, 50.0)
    model = D._as_manifold((V, F), "statue")
    plan = D.plan_comb(model, stock, blade, [D.Orientation.of(0.0, 90.0), D.Orientation.of(180.0, 90.0)], 60.0,
                       3.0, stepdown=30.0, table_z=float(lo[2]), resolution=2.0, check_slabs=False)
    assert len(plan.cuts) > 20 and plan.removed_volume > 0
    assert abs(plan.balance_error) <= 1e-9
    assert max(c.depth for c in plan.cuts) <= blade.max_depth + 1e-9
    rep = D.verify_cuts(plan, model, sample=2.0)
    assert rep["min_part_clearance"] >= 3.0 - 1e-3
    assert (model - plan.remaining).volume() <= 1e-9 * plan.stock_volume
