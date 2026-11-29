# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cut order between wire groups (lithocam.wireplan.order) checked with lithocam.offcut: a piece that tips when the
cuts come in the wrong order, the part released only by the last cut, and the typed refusal when no order is safe."""
import pytest

np = pytest.importorskip("numpy")

from lithocam import offcut  # noqa: E402
from lithocam.wireplan.groups import Group, GroupRules, GroupRuling, adjacency_from_json, group_faces  # noqa: E402
from lithocam.wireplan.order import OrderRules, check_order, plan_order  # noqa: E402
from wireplan_shapes import prism  # noqa: E402


def _slant(gid, c, y0=0.0, y1=100.0):
    """A planar cut x + z = c across the stock (rulings along y); the outward normal of the kept body points to
    -x -z, so the wire runs on the waste side."""
    n = -np.array([1.0, 0.0, 1.0]) / np.sqrt(2)
    rs = [GroupRuling(np.array([x, y0, c - x]), np.array([x, y1, c - x]), n, gid, "face") for x in (5.0, c - 5.0)]
    return Group(gid, [gid], False, rs)


STOCK = {"xmin": 0, "xmax": 400, "ymin": 0, "ymax": 100, "zmin": 0, "zmax": 200}
STABLE = OrderRules(cell=10.0, wire_radius=3.5, remove_freed=True, require_stable=True, max_trials=20,
                    parallel_tol_deg=1.0)


def test_piece_tips_if_cut_in_the_wrong_order():
    """Cut A (x + z = 80) frees a corner wedge; cut B (x + z = 150) frees the band above it. With A first and its
    wedge removed, the band stands on x in [80, 150] with its centre of mass near x = 59: it tips away from the body.
    With B first, B frees the whole corner (centre of mass x = 50 over a base 0..150): it stands, and A cuts no
    stone."""
    A, B = _slant(0, 80.0), _slant(1, 150.0)
    none = np.zeros((0, 3))
    bad = check_order([A, B], [0, 1], STOCK, offcut.Support(table_z=0.0), STABLE, part_points=none)
    assert bad.refusal is not None and bad.refusal.code == "piece_unsupported"
    assert bad.refusal.detail["state"] == "tips" and bad.refusal.detail["position"] == 1
    good = check_order([A, B], [1, 0], STOCK, offcut.Support(table_z=0.0), STABLE, part_points=none)
    assert good.refusal is None
    assert [f["state"] for f in good.steps[0].freed] == ["stable"] and good.steps[1].freed == []
    # the template puts A first (as a profile before a feature); the check moves B before it
    plan = plan_order([A, B], STOCK, offcut.Support(table_z=0.0), STABLE, part_points=none,
                      kinds={0: "profile", 1: "feature"})
    assert plan.refusal is None and plan.order == [1, 0]
    assert any(t["code"] == "piece_unsupported" and t["order"] == [0, 1] for t in plan.tried)


def test_no_safe_order_is_a_typed_refusal():
    B = _slant(1, 150.0)
    # with a single cut that frees the tipping band (the wedge already gone from the stock), nothing is safe
    stock = offcut.Occupancy.of(STOCK, 10.0)
    st = stock.stock
    xs = st.origin[0] + st.cell * np.arange(st.shape[0])
    zs = st.origin[2] + st.cell * np.arange(st.shape[2])
    gone = (xs[:, None, None] + zs[None, None, :]) < 80.0
    st.sdf[np.broadcast_to(gone, st.sdf.shape)] = st.cell * st.band
    plan = plan_order([B], st, offcut.Support(table_z=0.0), STABLE, part_points=np.zeros((0, 3)))
    assert plan.refusal is not None and plan.refusal.code == "no_safe_order"
    assert "piece_unsupported" in plan.refusal.detail["first_reasons"]


def _box_part_groups():
    rep, adj = prism(4, radius=70.0, height=200.0, z0=50.0)
    return group_faces(rep, adjacency_from_json(adj), GroupRules(1.0, 0.05, 0.0)).groups


def test_profiles_first_release_last():
    groups = _box_part_groups()                     # G0 the side loop, G1 the top, G2 the bottom
    stock = {"xmin": -100, "xmax": 100, "ymin": -100, "ymax": 100, "zmin": 0, "zmax": 300}
    sup = offcut.Support(table_z=0.0, clamp=([-20, -20, 0], [20, 20, 10]))
    rules = OrderRules(cell=10.0, wire_radius=3.5, remove_freed=True, require_stable=False, max_trials=30,
                       parallel_tol_deg=1.0)
    plan = plan_order(groups, stock, sup, rules, keep_stock=True)
    assert plan.refusal is None
    assert plan.kinds == {0: "profile", 1: "profile", 2: "release"}
    assert plan.order == [1, 0, 2]                  # top down among the profiles, the release cut last
    assert plan.release == 2
    part = [f for s in plan.steps for f in s.freed if f["part"]]
    assert len(part) == 1 and plan.releasing[part[0]["id"]] == 2
    assert set(plan.stock_before) == {0, 1, 2}
    # releasing the part first: refused, the part would be cut while loose
    bad = check_order(groups, [2, 0, 1], stock, sup, rules)
    assert bad.refusal is not None and bad.refusal.code == "part_released_early"


def test_a_loose_piece_is_never_cut():
    groups = _box_part_groups()
    stock = {"xmin": -100, "xmax": 100, "ymin": -100, "ymax": 100, "zmin": 0, "zmax": 300}
    sup = offcut.Support(table_z=0.0, clamp=([-20, -20, 0], [20, 20, 10]))
    rules = OrderRules(cell=10.0, wire_radius=3.5, remove_freed=False, require_stable=False, max_trials=30,
                       parallel_tol_deg=1.0)
    # the top slab stays in place (not removed); the loop then cuts through it
    res = check_order(groups, [1, 0, 2], stock, sup, rules)
    assert res.refusal is not None and res.refusal.code == "loose_piece_cut"


def test_rules_must_be_stated():
    with pytest.raises(ValueError):
        OrderRules(cell=0.0, wire_radius=3.5, remove_freed=True, require_stable=True, max_trials=5,
                   parallel_tol_deg=1.0)
