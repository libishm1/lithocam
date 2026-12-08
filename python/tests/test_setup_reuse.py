# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Whole-setup reuse (studio.reuse.plan_setup, 2026-12-05): a roughing setup is reused whole when its key matches and
its stone reads the same where the stored plan read it (stock_guard.READS). Small fixtures (the mushroom station of
test_rough_close); no statue run.

* an unchanged re-plan reuses every setup and is the fresh plan bit for bit (full plan digest);
* a one-parameter change (the second setup's own stepdown) replans that setup only;
* a stone edit where a setup did not read leaves it reusable, one where it read makes it replan (real stone models,
  real queries, and the queries' answers on the edited stone are the stored ones);
* any key field changed: not reused (one case per field); the other setups' text is not a field;
* corrupted store entries are refused: a wrong plan under the right key (guard), a damaged file, a damaged region."""
import hashlib
import pickle

import numpy as np
import pytest

pytest.importorskip("lithocam.studio.core")

from lithocam import cellscene  # noqa: E402
from lithocam.studio import api, program, reuse, rough_closure as RC, sidestate, statue_ops as SO  # noqa: E402
from lithocam.studio import stock_guard as SG  # noqa: E402
from lithocam.studio.planner import make_backend  # noqa: E402

from cable_example import example_cable  # noqa: E402
from test_rough_close import HOME, ROUGH, cell  # noqa: E402,F401  (fixture)

TWO = "0,0; 0,90"
TWO_CHANGED = "0,0; 0,90,stepdown=8"           # the second setup's own stepdown: one parameter of one setup


@pytest.fixture(autouse=True, params=["compiled", "numpy"])
def paths(request, monkeypatch):
    """Every test with the compiled stone reads (StockModel._grid_bound via the core's stone_grid_bound,
    cylinder_gaps via cylinder_candidates) and with the numpy ones: the record holds every read either way."""
    v = "1" if request.param == "compiled" else "0"
    monkeypatch.setenv("LITHOCAM_STONE_BOUND_CORE", v)
    monkeypatch.setenv("LITHOCAM_CYL_CORE", v)
    if request.param == "compiled" and (SG._core_grid_bound() is None or SG._core_cyl_candidates() is None):
        pytest.skip("this core has no compiled stone reads")
    return request.param


@pytest.fixture(autouse=True)
def _clean():
    reuse.off()
    reuse.STATE.update(bypass=0, cell_key=None)
    SO._CACHE.clear()
    yield
    reuse.off()
    SG.READS = None


def _station(st, setups):
    steps = [program.Step("movej", dict(HOME)), program.Step("set_tool", {"tool": "R8"})]
    for k, su in enumerate(SO.parse_setups(setups)):
        steps += [program.Step("setup", {"yaw": su[0]}),
                  program.Step("statue_rough", dict(ROUGH, index=k, setups=setups)), program.Step("movej", dict(HOME))]
    st.programs = [program.Program("Rough", steps)]
    return st


def _plan(st, tmp, name, monkeypatch):
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")
    for c in (SO._CACHE, SO._ROUGH_MODELS, SO._REACH, SG._BOUND_CACHE, SO.REST_LAST):
        c.clear()
    sidestate.reset()
    f = tmp / "{}.lcs.json".format(name)
    example_cable(api.Session(station=st)).save(str(f))
    return RC.plan_session(f, "Rough")


def _digest(out):
    """The full plan: the roughing record, the errors and every segment's joints, feed and reached flags."""
    segs = [[np.asarray(s.q).tobytes(), np.asarray(s.feed, bool).tobytes(), np.asarray(s.ok, bool).tobytes(),
             s.label] for s in out["expansion"].segments]
    return reuse.digest([out["record"], out["errors"], segs])


def test_an_unchanged_replan_reuses_every_setup_and_is_the_fresh_plan_bit_for_bit(cell, tmp_path, monkeypatch):
    tmp, st = cell
    st = _station(st, TWO)
    fresh = _plan(st, tmp, "fresh", monkeypatch)
    reuse.configure(tmp / "store", 0, min_seconds=0.0, guard_every=10 ** 9)
    cold = _plan(st, tmp, "cold", monkeypatch)
    r0 = reuse.report(tmp / "store", 0)
    assert r0["steps_reused"] == 0 and r0["steps_replanned"] == 2, r0
    assert _digest(cold) == _digest(fresh)
    reuse.set_round(1)
    warm = _plan(st, tmp, "warm", monkeypatch)
    r1 = reuse.report(tmp / "store", 1)
    print("UNCHANGED", r1, "seconds fresh {} cold {} warm {}".format(fresh["seconds"], cold["seconds"],
                                                                     warm["seconds"]))
    assert r1["steps_reused"] == 2 and r1["steps_replanned"] == 0, r1
    assert _digest(warm) == _digest(fresh)
    assert r1["guard_mismatch"] == 0 and not reuse.disabled(tmp / "store")


def test_a_one_parameter_change_replans_only_that_setup(cell, tmp_path, monkeypatch):
    tmp, st = cell
    reuse.configure(tmp / "store", 0, min_seconds=0.0, guard_every=10 ** 9)
    _plan(_station(st, TWO), tmp, "cold", monkeypatch)
    reuse.set_round(1)
    got = _plan(_station(st, TWO_CHANGED), tmp, "changed", monkeypatch)
    r1 = reuse.report(tmp / "store", 1)
    print("ONE CHANGE", r1)
    assert r1["steps_reused"] == 1 and r1["steps_replanned"] == 1, r1
    (why, n), = r1["setups_replanned_why"].items()
    assert n == 1 and why.startswith("changed:") and "own_setup" in why, why
    reuse.off()
    fresh = _plan(_station(st, TWO_CHANGED), tmp, "fresh", monkeypatch)
    assert _digest(got) == _digest(fresh)


# ------------------------------------------------------------------------------------------------ the stone region
def _bar(edit=None, source="the bar", **kw):
    """A stone bar 600 mm long (cell 5 mm) and its model; edit(sdf) changes the stone first."""
    sdf = np.full((130, 16, 16), 20.0, np.float32)
    sdf[5:125, 5:11, 5:11] = -1.0
    if edit is not None:
        edit(sdf)
    return SG.StockModel(sdf, [0.0, 0.0, 0.0], 5.0, source=source, **kw)


def _queries(m):
    """Reads near the bar's x = 0 end only: lower bounds and a batch of cylinder gaps."""
    P = np.array([[20.0, 40.0, 40.0], [30.0, 25.0, 60.0], [10.0, 10.0, 70.0]])
    tips = np.array([[40.0, 40.0, 70.0], [30.0, 30.0, 80.0]])
    axes = np.array([[0.0, 0.0, 1.0], [0.0, 0.3, 1.0]])
    n = len(tips)
    return np.concatenate([m.lower_bound(P), SG.cylinder_gaps(m, tips, axes, np.full(n, 6.0), np.zeros(n),
                                                              np.full(n, 40.0), np.full(n, 30.0))])


def _far(sdf):
    sdf[110:120, 5:11, 5:11] = 20.0                 # stone taken away 550 mm along the bar from the reads


def _near(sdf):
    sdf[5:9, 11:14, 11:14] = -1.0                   # stone added beside the read points


def test_a_stone_edit_where_the_setup_did_not_read_keeps_it_and_one_where_it_read_does_not():
    a = _bar()
    assert reuse.model_digest(a) and "_bound" not in a.__dict__     # a digest does not build the bound grid
    with reuse.reading() as rec:
        ans = _queries(a)
    regions = reuse._regions(rec)
    assert len(regions) == 1 and not regions[0].get("whole")
    assert reuse.regions_ok(regions, lambda: [_bar()]) == (True, "")
    far = _bar(_far)
    assert reuse.model_digest(far) != reuse.model_digest(a)
    assert reuse.regions_ok(regions, lambda: [far]) == (True, "outside")
    assert _queries(far).tobytes() == ans.tobytes()          # the reads give the stored answers: the same plan follows
    near = _bar(_near)
    ok, why = reuse.regions_ok(regions, lambda: [near])
    assert not ok and why == "stone changed in the read region"
    assert _queries(near).tobytes() != ans.tobytes()
    # a model read in a way the record cannot place is compared whole: any edit replans
    with reuse.reading() as rec2:
        _queries(a)
        SG._read_other(a)
    r2 = reuse._regions(rec2)
    assert r2[0].get("whole")
    assert reuse.regions_ok(r2, lambda: [_bar()]) == (True, "")
    assert not reuse.regions_ok(r2, lambda: [far])[0]
    # a missing model, another grid, no model built
    assert reuse.regions_ok(regions, lambda: []) == (False, "stone model not found")
    shifted = SG.StockModel(np.asarray(_bar().stone, np.float32) * 0 + 20.0, [0.0, 0.0, 1.0], 5.0, source="the bar")
    assert reuse.regions_ok(regions, lambda: [shifted]) == (False, "stone grid differs")
    assert not reuse.regions_ok(regions, lambda: None)[0]
    assert reuse.regions_ok([], lambda: pytest.fail("not asked")) == (True, "")


def _edit_box(rng):
    """A random small stone edit of the bar: a box of nodes set to stone or to air."""
    lo = rng.integers(0, [128, 14, 14])
    hi = lo + rng.integers(1, 4, 3)
    v = -1.0 if rng.random() < 0.5 else 20.0

    def edit(sdf):
        sdf[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = v
    return edit


def _every_answer_changing_edit_replans(seed=7, n=60, near=24):
    """Stone edits all over the bar and near the reads: whenever a recorded setup is still reused (regions_ok), the
    reads give the stored answers bit for bit; so an edit where it read (the answers differ) always replans."""
    rng = np.random.default_rng(seed)
    a = _bar()
    with reuse.reading() as rec:
        ans = _queries(a)
    regions = reuse._regions(rec)
    changed = kept = 0
    for k in range(n + near):
        edit = _edit_box(rng)
        if k >= n:                      # near the reads (x = 0 end): edits that change the answers
            lo = rng.integers([0, 4, 6], [10, 12, 16])

            def edit(sdf, lo=lo, v=(-1.0 if k % 2 else 20.0)):
                sdf[lo[0]:lo[0] + 2, lo[1]:lo[1] + 2, lo[2]:lo[2] + 2] = v
        m = _bar(edit)
        same = _queries(m).tobytes() == ans.tobytes()
        ok, why = reuse.regions_ok(regions, lambda: [m])
        assert same or not ok, "edit {}: the answers changed and the setup is still reused ({!r})".format(k, why)
        changed += not same
        kept += ok and reuse.model_digest(m) != reuse.model_digest(a)
    assert changed >= 5 and kept >= 5, (changed, kept)     # both sides were tried


def test_a_stone_edit_where_the_setup_read_always_replans():
    _every_answer_changing_edit_replans()


def test_a_dropped_compiled_read_record_is_found(paths, monkeypatch):
    """Planted fault: the compiled reads record nothing again (as before 2026-12-06); the edit sweep finds it."""
    if paths != "compiled":
        pytest.skip("the fault is in the compiled paths")
    note, boxes = SG.StockModel._note_grid_read, SG._read_boxes

    def note_numpy_only(self, *a):
        if SG._core_grid_bound() is None:
            note(self, *a)

    def boxes_numpy_only(*a):
        if SG._core_cyl_candidates() is None:
            boxes(*a)
    monkeypatch.setattr(SG.StockModel, "_note_grid_read", note_numpy_only)
    monkeypatch.setattr(SG, "_read_boxes", boxes_numpy_only)
    with pytest.raises(AssertionError):
        _every_answer_changing_edit_replans()
    with pytest.raises(AssertionError):
        test_a_stone_edit_where_the_setup_did_not_read_keeps_it_and_one_where_it_read_does_not()


def test_stone_left_estimate_reads_are_recorded():
    """stone_left_mm3 (the trimmed end's estimate in the plan text) reads both node sets: compared whole."""
    a, b = _bar(source="before"), _bar(_near, source="after")

    class G:
        def __init__(self, m):
            self.model = m
    with reuse.reading() as rec:
        SO.stone_left_mm3(G(a), G(b), np.array([[20.0, 40.0, 40.0]]), np.array([[0.0, 0.0, 1.0]]), 6.0, 40.0)
    regions = reuse._regions(rec)
    assert len(regions) == 2 and all(r.get("whole") for r in regions)       # both models, compared whole
    assert reuse.regions_ok(regions, lambda: [_bar(source="before"), _bar(_near, source="after")]) == (True, "")
    assert reuse.regions_ok(regions, lambda: [_bar(_far, source="before"), _bar(_near, source="after")]) == \
        (False, "stone changed (model compared whole)")


# ------------------------------------------------------------------------------------------------ each read alone
# Reads in the middle of the bar (x about 300 mm, node 60), away from the x = 0 end, each recorded on its own: a drop
# of one record is not hidden by another read's region.
MID_P = np.array([[295.0, 40.0, 40.0], [301.0, 22.0, 61.0], [318.0, 58.0, 9.0], [278.0, 12.0, 47.0]])
MID_CYL = (np.array([[300.0, 40.0, 62.0], [290.0, 30.0, 75.0], [312.0, 12.0, 30.0]]),
           np.array([[0.0, 0.0, 1.0], [0.2, 0.3, 1.0], [0.0, 1.0, 0.1]]),
           np.array([4.0, 6.0, 3.0]), np.array([0.0, 2.0, -5.0]), np.array([30.0, 40.0, 25.0]),
           np.array([20.0, 25.0, 15.0]))


def _mid_lb(m):
    return m.lower_bound(MID_P)


def _mid_cyls(m):
    return SG.cylinder_gaps(m, *MID_CYL)


def _mid_cyl_one(m):
    return np.array([SG.cylinder_gap(m, *(x[j] for x in MID_CYL)) for j in range(len(MID_CYL[0]))])


def _mid_edit(rng, k):
    """A small edit near the middle reads: a 1 to 3 node box set to stone or to air."""
    if k % 3 == 0:          # stone added above the bar, beside the upright cylinder (300, 40, 62..92)
        lo, v = rng.integers([57, 5, 11], [63, 11, 14]), -1.0
    else:
        lo, v = rng.integers([50, 0, 0], [70, 15, 15]), (-1.0 if k % 2 else 20.0)
    hi = lo + rng.integers(1, 4, 3)

    def edit(sdf):
        sdf[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = v
    return edit


def _sweep(query, seed, n=48, need=3):
    """Edits near and far: whenever the record still reuses the setup, query gives the stored answer bit for bit."""
    rng = np.random.default_rng(seed)
    a = _bar()
    with reuse.reading() as rec:
        ans = query(a)
    regions = reuse._regions(rec)
    changed = kept = 0
    for k in range(n):
        m = _bar(_mid_edit(rng, k) if k % 4 else _edit_box(rng))
        same = query(m).tobytes() == ans.tobytes()
        ok, why = reuse.regions_ok(regions, lambda: [m])
        assert same or not ok, "edit {}: the answers changed and the setup is still reused ({!r})".format(k, why)
        changed += not same
        kept += ok and reuse.model_digest(m) != reuse.model_digest(a)
    assert changed >= need and kept >= need, (changed, kept)


@pytest.mark.parametrize("query", [_mid_lb, _mid_cyls, _mid_cyl_one], ids=["lower_bound", "cylinder_gaps",
                                                                          "cylinder_gap"])
def test_each_read_alone_away_from_the_end_replans_on_an_edit_where_it_read(query):
    _sweep(query, 11)


def _read_nodes_g(m, P):
    """The bound grid nodes and hot cells the numpy _grid_bound reads at P (the 8 corners of each point's cell)."""
    u = (np.asarray(P, float) - m.origin_g) / m.cell
    i0 = np.floor(u).astype(np.int64)
    inside = np.all((i0 >= 0) & (i0 < m.shape_g - 1), axis=1)
    i0 = i0[inside]
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    return (i0[:, None, :] + corners[None]).reshape(-1, 3), i0, bool((~inside).any())


def _cyl_box(m, tip, axis, r, t0, t1, reach):
    """The stone node box [i0, i1) cylinder_gap(s) reads (its formula)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    A, B = np.asarray(tip, float) + a * t0, np.asarray(tip, float) + a * t1
    lo = np.minimum(A, B) - r - reach
    hi = np.maximum(A, B) + r + reach
    i0 = np.maximum(np.floor((lo - m.origin) / m.cell).astype(int), 0)
    i1 = np.minimum(np.ceil((hi - m.origin) / m.cell).astype(int) + 1, m.shape)
    return i0, i1


def test_the_recorded_region_holds_every_node_read():
    """Region >= read, node by node: points in the last cell of a block (4k - 1: the upper corners lie in the next
    block), on block planes and outside the grid; cylinder boxes ending on and beside block planes. The recorded
    blocks (with the smear towards +x, +y, +z) hold every bound grid node and hot cell read and every stone node of
    every cylinder box; a point outside the grid records the outside bound."""
    m = _bar()
    b = SG.READ_BLOCK
    rng = np.random.default_rng(5)
    ks = rng.integers(1, 30, (40, 3))
    P = m.origin_g + (ks * b - 1 + rng.uniform(0.05, 0.95, (40, 3))) * m.cell       # cells 4k - 1
    P = np.vstack([P, m.origin_g + ks * b * m.cell, MID_P, [[-500.0, 40.0, 40.0]]])  # on block planes; outside
    P = P[np.all(P < m.hi_g + 100.0, axis=1)]
    cyl = [(np.array([300.0, 40.0, 62.0]), np.array([0.0, 0.0, 1.0]), 4.0, 0.0, 30.0, float(rr))
           for rr in (14.0, 15.0, 16.0, 19.9, 20.0, 21.0)] + [tuple(x[j] for x in MID_CYL) for j in range(3)]
    for which in ("grid", "cyls", "cyl"):
        with reuse.reading() as rec:
            if which == "grid":
                m.lower_bound(P)
            elif which == "cyls":
                SG.cylinder_gaps(m, *(np.array([c[k] for c in cyl]) for k in range(6)))
            else:
                for c in cyl:
                    SG.cylinder_gap(m, *c)
        (r,) = reuse._regions(rec)
        assert not r.get("whole")
        if which == "grid":
            nodes, cells, outside = _read_nodes_g(m, P)
            nm = reuse._nodes(reuse._unpack(r["g"]), m.g.shape)
            assert nm[tuple(nodes.T)].all(), "a bound grid node read is outside the recorded blocks"
            assert nm[:-1, :-1, :-1][tuple(cells.T)].all(), "a hot cell read is outside the recorded blocks"
            assert outside and r["border"] == [float(m.border_lb)], "the outside bound read is not recorded"
        else:
            ns = reuse._nodes(reuse._unpack(r["s"]), m.shape)
            for c in cyl:
                i0, i1 = _cyl_box(m, *c)
                assert ns[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]].all(), "a stone node read is outside the record"
            assert r["border"] == []


class _Credit:
    """A credit object (joined cubes, blank clip, swept boxes): it gives nothing, it is only there."""
    ok = True

    def bound(self, P, need=None):
        return np.full(len(P), -np.inf)

    def depth(self, P, cap):
        return np.zeros(len(P))


@pytest.mark.parametrize("kw", [dict(cuts=_Credit()), dict(blank=_Credit()), dict(swept=[(np.eye(3), _Credit())])],
                         ids=["cuts", "blank", "swept"])
def test_a_lower_bound_with_a_credit_compares_the_model_whole(kw):
    """lower_bound reads the credits (and the part) besides the grid: the record cannot place them, so the model is
    compared whole and an edit far from the read points replans."""
    a = _bar(**kw)
    with reuse.reading() as rec:
        a.lower_bound(MID_P, np.full(len(MID_P), 50.0))
    (r,) = reuse._regions(rec)
    assert r.get("whole")
    assert not reuse.regions_ok([r], lambda: [_bar(_far, **kw)])[0]


def test_two_models_of_one_source_are_refused():
    """regions_ok maps a region to its model by source: two models of one source (or two regions) are not known
    apart, so nothing is reused (the probe: model 2 wiped to air was reused)."""
    a, b = _bar(source=""), _bar(_near, source="")
    with reuse.reading() as rec:
        _mid_lb(a)
    regions = reuse._regions(rec)
    wiped = _bar(lambda s: s.__setitem__(slice(None), 20.0), source="")
    assert reuse.regions_ok(regions, lambda: [_bar(source=""), wiped]) == (False, "stone models share a source")
    with reuse.reading() as rec2:
        _mid_lb(a)
        _mid_lb(b)
    r2 = reuse._regions(rec2)
    assert reuse.regions_ok(r2, lambda: [_bar(source="")]) == (False, "stone models share a source")


def test_the_node_sets_and_bound_grid_are_read_only():
    """In-place edits cannot leave a digest, a bound grid or the node blocks stale: the arrays are read-only, and a
    new array set on a model drops what was built from the old one."""
    import pickle as _pk
    m = _bar()
    d0 = reuse.model_digest(m)
    _mid_cyls(m)                                     # builds the node blocks
    for arr in (m.stone, m.g, m.hot):
        with pytest.raises(ValueError):
            arr[0, 0, 0] = not arr[0, 0, 0] if arr.dtype == bool else 1.0
    m2 = _pk.loads(_pk.dumps(m))                     # a model sent to a worker
    for arr in (m2.stone, m2.g, m2.hot):
        assert not arr.flags.writeable
    near = _bar(_near)
    m.stone = near.stone.copy()
    assert not m.stone.flags.writeable
    assert "_bound" not in m.__dict__ and "_cyl_blocks" not in m.__dict__
    assert reuse.model_digest(m) == reuse.model_digest(near) != d0
    assert _mid_cyls(m).tobytes() == _mid_cyls(near).tobytes()
    assert m.lower_bound(MID_P).tobytes() == near.lower_bound(MID_P).tobytes()


def _box_mesh(lo, hi):
    """A closed box mesh (V, F), faces outwards."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    V = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1],
                  [x0, y1, z1]], float)
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7],
                  [2, 7, 6], [3, 0, 4], [3, 4, 7]], np.int64)
    return V, F


def _bar_with_part(edit=None):
    """The bar with a part (a box 100 mm long inside it) split off under a 2 mm allowance."""
    return _bar(edit, part=_box_mesh([100.0, 30.0, 30.0], [200.0, 45.0, 45.0]), allowance=2.0)


def _frozen_arrays(m):
    return [m.stone, m.g, m.hot] + ([m.stone_all, m.part_inside, m._part_mark, m.part_g, m.part_hot]
                                    if m.part is not None else [])


def test_no_frozen_array_can_be_written_or_unfrozen():
    """Every array a model reads is a private copy on immutable bytes: a write, a write flag set again, or a write
    through the array the caller gave all leave the model as it was (also after pickling: a worker's copy)."""
    import pickle as _pk
    for m in (_bar(), _bar_with_part()):
        m.lower_bound(MID_P)
        for mm in (m, _pk.loads(_pk.dumps(m))):
            for arr in _frozen_arrays(mm):
                assert not arr.flags.writeable
                with pytest.raises(ValueError):
                    arr.setflags(write=True)
    m = _bar()
    d0 = reuse.model_digest(m)
    given = _bar(_near).stone.copy()
    m.stone = given
    d1 = reuse.model_digest(m)
    g1 = m.g
    given[:] = False                                   # the caller's array: not the model's
    assert m.stone.any() and reuse.model_digest(m) == d1 != d0 and m.g is g1
    assert reuse.model_digest(_bar(_near)) == d1


def test_setting_a_credit_or_a_node_set_drops_what_was_built_from_the_old_one():
    """swept, cuts, blank and part set whole: the digest is built again (so the reuse compare sees the change); the
    swept list is a tuple (no edit in place); a new stone set drops the excess grids; a new part mark drops the part
    grids."""
    for name, val in (("cuts", _Credit()), ("blank", _Credit()), ("swept", [(np.eye(3), _Credit())]), ("part", None)):
        m = _bar_with_part() if name == "part" else _bar()
        d0 = reuse.model_digest(m)
        m.g
        setattr(m, name, val)
        assert "_reuse_digest" not in m.__dict__ and "_bound" not in m.__dict__, name
        assert reuse.model_digest(m) != d0, name
    m = _bar(swept=[(np.eye(3), _Credit())])
    assert isinstance(m.swept, tuple) and not m.swept[0][0].flags.writeable
    with pytest.raises(AttributeError):
        m.swept.clear()
    p = _bar_with_part()
    ex = p._excess_grid(1.0)
    assert not ex[0].flags.writeable and not ex[1].flags.writeable
    p.stone = _bar_with_part(_near).stone
    assert "_excess" not in p.__dict__                                       # built from the old stone
    pg = p.part_g
    mark = np.array(p._part_mark, copy=True)
    mark[60:80, 5:10, 5:10] = True
    p._part_mark = mark
    assert "_part_bound" not in p.__dict__ and p.part_g is not pg and not np.array_equal(p.part_g, pg)


def test_a_part_split_model_is_compared_whole():
    """The part (its coarse grid and its exact distance) is a read the record cannot place: compared whole."""
    a = _bar_with_part()
    for need in (None, np.full(len(MID_P), 50.0)):
        with reuse.reading() as rec:
            a.lower_bound(MID_P, need)
        (r,) = reuse._regions(rec)
        assert r.get("whole")
        assert not reuse.regions_ok([r], lambda: [_bar_with_part(_far)])[0]
    assert reuse.regions_ok([r], lambda: [_bar_with_part()]) == (True, "")


def test_a_stored_stage_bound_to_a_stone_model_is_computed_again_while_a_setup_records_its_reads(tmp_path):
    m = _bar()
    calls = []

    def key():
        reuse.STATE["key_models"].append(m)            # what guard_fp does for a guard's model in a key
        return reuse.stage_key("bound", None, [], [1])

    def compute():
        calls.append(1)
        return float(m.lower_bound(np.array([[20.0, 40.0, 40.0]]))[0])
    reuse.configure(tmp_path / "store", 0, min_seconds=0.0, guard_every=10 ** 9)
    v1 = reuse.stage("bound", key, compute)
    v2 = reuse.stage("bound", key, compute)
    assert len(calls) == 1 and v1 == v2                 # a hit outside a record
    with reuse.reading() as rec:
        v3 = reuse.stage("bound", key, compute)
    assert len(calls) == 2 and v3 == v1                 # inside: computed, so its reads are in the record
    assert reuse._regions(rec)[0]["source"] == "the bar"


# ------------------------------------------------------------------------------------------------ the key fields
class _L:
    def __init__(self):
        self.memory, self.cfg, self.tiers, self.guard, self.clearance, self.tool_ext_mm, self.on = \
            None, {"enabled": True}, None, None, None, 0.0, True


def test_any_key_field_changed_is_not_reused_and_the_other_setups_text_is_not_a_field(cell, monkeypatch):
    tmp, st = cell
    st = _station(st, TWO)
    s = example_cable(api.Session(station=st))
    tools = s._tool_map()
    be = make_backend(s.station, program.CELLS)
    cellscene.prepare(be, s.station)
    reuse.attach(be, reuse.cell_key(s.station, s.robot, tools, s.part))
    s.robot.tcp_offset = s.station.tool_tcp(tools["R8"])
    reuse.configure(tmp / "store", 0)
    p = dict(ROUGH, index=0, setups=TWO)
    mv = [("rapid", np.array([0.0, 0.0, 90.0]), np.array([0.0, 0.0, 1.0])),
          ("feed", np.array([5.0, 0.0, 60.0]), np.array([0.0, 0.0, 1.0]))]
    W = s.station.work_frame()
    base = dict(i=3, p=p, label="rough 1", moves=mv, reach=None, F=np.eye(4), wk=W, q=np.zeros(6), robot=s.robot,
                backend=be, links=_L(), work=W, yaw=0.0, table_mode="e1", max_feed_points=500, tool=tools["R8"],
                kind="statue_rough")

    def key(**kw):
        a = dict(base, **kw)
        f = reuse.setup_fields(**a)
        assert f is not None
        return reuse.setup_key(f), f
    k0, f0 = key()
    assert key()[0] == k0                                            # stable
    # the other setups' text is not a field: setup 1 of "0,0; 0,45" has the key of setup 1 of "0,0; 0,90"
    assert key(p=dict(p, setups="0,0; 0,45"))[0] == k0
    mv2 = [mv[0], ("feed", mv[1][1] + np.array([0.0, 0.0, 1e-6]), mv[1][2])]
    lk = _L()
    lk.cfg = {"enabled": True, "replan": "all"}
    cases = {
        "params": dict(p=dict(p, stepover=5.0)),
        "own_setup": dict(p=dict(p, setups="0,0,stepdown=8; 0,90")),
        "step": dict(i=4),
        "moves": dict(moves=mv2),
        "reach": dict(reach={"all": False, "drop": [1]}),
        "entry": dict(q=np.full(6, 1e-9)),
        "frames": dict(max_feed_points=499),
        "links": dict(links=lk),
        "tool": dict(tool=tools["B6"]),
    }
    for name, kw in cases.items():
        k, f = key(**kw)
        assert k != k0, name
        assert [x for x in reuse.SETUP_FIELDS if f[x] != f0[x]] == [name], name
    # the cell as the plan sets it before reading it: the tool mode, part placement and table angle an earlier step
    # left are not inputs (the statue re-plan of 2026-12-05 missed 4 of 8 setups on them); the step's angle is
    assert key(yaw=1.0)[0] != k0
    be.place_part(W, 1.3)
    if hasattr(be, "set_tool_mode"):
        be.set_tool_mode("wire")
    assert key()[0] == k0
    assert reuse.backend_fp(be) != reuse.backend_fp(be, (W, 0.0)) == f0["cell"]
    be.set_tool_mode("spindle")
    be.place_part(W, 0.0)
    # the setup count is in the own line's field: a third setup changes setup 1's key
    assert key(p=dict(p, setups=TWO + "; 0,180"))[1]["own_setup"] != f0["own_setup"]
    # code, switches, robot and cell
    monkeypatch.setitem(reuse.STATE, "stamp", "another code")
    assert key()[0] != k0
    monkeypatch.setitem(reuse.STATE, "stamp", None)
    monkeypatch.setenv("LITHOCAM_SOME_SWITCH", "1")
    assert [x for x in reuse.SETUP_FIELDS if key()[1][x] != f0[x]] == ["flags"]
    monkeypatch.delenv("LITHOCAM_SOME_SWITCH")
    for k in ("LITHOCAM_STAGE_DIR", "LITHOCAM_STAGE_PERIOD", "LITHOCAM_DECISIONS", "LITHOCAM_GPU_CLEAR_PROCS"):
        monkeypatch.setenv(k, "a value of this run")          # where and how fast, never what: not in the key
    assert key()[0] == k0, "a run-dependent switch is in the key (the statue benchmark of 2026-12-05)"
    tcp = s.robot.tcp_offset.copy()
    t2 = np.array(tcp, float, copy=True)
    t2[0, 3] += 1e-6
    s.robot.tcp_offset = t2
    assert [x for x in reuse.SETUP_FIELDS if key()[1][x] != f0[x]] == ["robot"]
    s.robot.tcp_offset = tcp
    reuse.attach(be, "another cell")
    assert [x for x in reuse.SETUP_FIELDS if key()[1][x] != f0[x]] == ["cell"]
    # not known: no key (planned, never reused)
    ln = _L()
    ln.memory = []
    assert reuse.setup_fields(**dict(base, links=ln)) is None
    reuse.attach(be, None)
    be.__dict__.pop("_reuse_cell_key", None)
    assert reuse.setup_fields(**base) is None


# ------------------------------------------------------------------------------------------------ the store
def test_corrupted_store_entries_are_refused(cell, tmp_path, monkeypatch):
    tmp, st = cell
    st = _station(st, TWO)
    reuse.configure(tmp / "store", 0, min_seconds=0.0, guard_every=10 ** 9)
    first = _plan(st, tmp, "cold", monkeypatch)
    files = sorted((tmp / "store").rglob("u*.pkl"))
    assert len(files) == 2
    saved = {f: f.read_bytes() for f in files}

    def rewrite(fn):
        for f in files:
            e = pickle.loads(saved[f])
            ent = pickle.loads(e["payload"])
            fn(ent)
            e["payload"] = pickle.dumps(ent, protocol=5)
            e["sha"] = hashlib.sha1(e["payload"]).hexdigest()              # the checksum still holds
            f.write_bytes(pickle.dumps(e, protocol=5))
    # a damaged region record (the stone digest where it was read): not reused, planned again
    def bad_region(ent):
        for r in ent["regions"]:
            r["full"] = "0" * 40
            r["dg"] = "0" * 40
    read = sum(1 for f in files if pickle.loads(pickle.loads(saved[f])["payload"])["regions"])
    assert read >= 1                                    # the 5-axis setup reads the stone (the 3-axis one need not)
    rewrite(bad_region)
    reuse.set_round(1)
    got1 = _plan(st, tmp, "badregion", monkeypatch)
    r1 = reuse.report(tmp / "store", 1)
    assert r1["steps_replanned"] == read and r1["steps_reused"] == 2 - read, r1
    assert r1["setups_replanned_why"] == {"stone changed in the read region": read}, r1
    assert _digest(got1) == _digest(first)
    # a damaged file is a miss
    for f in files:
        f.write_bytes(saved[f][:-20])
    reuse.set_round(2)
    got2 = _plan(st, tmp, "damaged", monkeypatch)
    r2 = reuse.report(tmp / "store", 2)
    assert r2["damaged"] >= 1 and r2["steps_reused"] == 0, r2
    assert _digest(got2) == _digest(first)
    # a wrong plan under the right key: the guard (every hit checked) plans fresh, finds it and turns reuse off

    def bad_plan(ent):
        ent["pkg"]["msgs"] = list(ent["pkg"]["msgs"]) + ["a message the plan never made"]
    rewrite(bad_plan)
    reuse.configure(tmp / "store", 3, min_seconds=0.0, guard_every=1)
    got3 = _plan(st, tmp, "badplan", monkeypatch)
    assert _digest(got3) == _digest(first)                                 # the fresh plan is the one used
    dis = reuse.disabled(tmp / "store")
    assert dis and dis["code"] == "CLOSURE_REUSE_MISMATCH" and dis["what"] == "setup plan", dis
    assert reuse.folder() is None
