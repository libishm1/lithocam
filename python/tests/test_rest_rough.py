# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Rest roughing with a long-reach tool (owner 2026-12-02, studio.statue_ops.rest_rough): after the reach-aware
roughing leaves the stone its tool cannot reach (beyond_tool_reach), the rest step cuts only inside those regions
with a longer tool, from the stone the model holds after the whole chain; every kept cut keeps the long tool's body
clearances from the stone after it; the stone the long tool cannot reach either stays and is reported; the whole
roughing is not re-planned with the long tool (the trap of the what-if)."""
import numpy as np
import pytest

from lithocam import statue as S
from lithocam.studio import statue_ops as SO, stock_guard as SG

from test_rough_floor import BLANK, CELL, FLUTE, RHO, STEPDOWN, STEPOVER, _Tool, _pocket_part

CUT = ("feed", "plunge")
STOCK = dict(zip(("xmin", "ymin", "zmin"), BLANK[0]), **dict(zip(("xmax", "ymax", "zmax"), BLANK[1])))
GP = dict(setups="0,0", index=0, stepdown=STEPDOWN, stepover=STEPOVER, allowance=3.0, cell=CELL, table_radius=0.0,
          table_height=40.0, clearance=20.0, stock_cell=CELL, facing_deg=180.0)
WIDE = [("shank", "shank", 40.0, FLUTE, 80.0)]          # the roughing tool: a wide body that meets the pocket walls
NECK = 4.0                                               # the long tool's neck radius (relieved under the cutter's)
LONG_FLUTE = 140.0
THIN = [("shank", "shank", NECK, LONG_FLUTE, 200.0)]     # the long tool: neck over the top of the stone
PART_THIN = [("shank", "shank", NECK, FLUTE, 70.0), ("holder", "holder", 40.0, 70.0, 200.0)]   # reaches part way
NEED = {"shank": 2.0, "holder": 2.0, "spindle": 2.0, "arm": 10.0}


class _Long:
    id, diameter, flute_length, shank_diameter, stickout = "L25", 20.0, LONG_FLUTE, 20.0, 150.0


class _Mid:
    id, diameter, flute_length, shank_diameter, stickout = "M70", 20.0, FLUTE, 8.0, 70.0


def _setup(monkeypatch):
    def cutter(tool, spindle=None, extension=()):
        if str(getattr(tool, "id", "")) == "L25":
            return S.Cutter("flat", RHO, RHO, LONG_FLUTE, NECK, 150.0)
        if str(getattr(tool, "id", "")) == "M70":
            return S.Cutter("flat", RHO, RHO, FLUTE, NECK, 70.0)
        return S.Cutter("flat", RHO, RHO, FLUTE, RHO, 80.0)
    monkeypatch.setattr(S, "cutter_from_tool", cutter)
    monkeypatch.setattr(SO, "_REACH", {})
    monkeypatch.setattr(SO, "_REST", {})
    V, F = _pocket_part()
    return V[F]


def _plain(stack, need, r, fl):
    return [[list(s) for s in stack], dict(need), float(r), float(fl)]


def _gp(long_stack, stepdown=10.0, flute=LONG_FLUTE):
    return dict(GP, rest_stepdown=stepdown, **{SO.REST_KEY: {
        "rough_tool": SO.tool_spec(_Tool()), "rough": _plain(WIDE, NEED, RHO, FLUTE),
        "long": _plain(long_stack, NEED, RHO, flute)}})


def _cuts(moves):
    k = [i for i, m in enumerate(moves) if m[0] in CUT]
    return k, np.array([np.asarray(moves[i][1], float)[:3] for i in k]).reshape(-1, 3), \
        np.array([np.asarray(moves[i][2], float)[:3] for i in k]).reshape(-1, 3)


def test_the_rest_step_removes_the_stone_beyond_the_roughing_reach(monkeypatch):
    tris = _setup(monkeypatch)
    _ch, _su, K = SO.reach_kept(tris, _Tool(), STOCK, GP, WIDE, NEED, RHO, FLUTE)
    assert K.any(), "the wide body leaves stone beyond its reach"
    r = SO.rest_rough(tris, _Long(), STOCK, _gp(THIN))
    rep = r["report"]
    assert rep["cut_samples"] > 0 and rep["stone_removed_mm3"] > 0
    assert rep["stone_still_beyond_reach_mm3"] < rep["stone_beyond_reach_before_mm3"]
    assert rep["beyond_long_tool_reach"] == 0
    # nothing posted inside the clearance: every kept cut keeps the long tool's bodies over their clearance from the
    # stone after the rest setup
    st = _ch["stock"]
    after = SO._stone_model(r["after"], st, "after")
    k, tips, axes = _cuts(r["moves"])
    g = SG.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, after, THIN, NEED)
    assert np.all(g.gaps_at(tips, axes)[0] >= 0)
    # every non-cutting move of the step clears the stone before it with the long tool's bodies and cutting part:
    # the plane moves sit over the stone's top
    top = r["top_mm"]
    hi = np.max([np.asarray(m[1], float)[2] for m in r["moves"]])
    assert hi == pytest.approx(top) and top > BLANK[1][2]
    # the generator's moves start and end on the plane
    assert r["moves"][0][0] == "rapid" and r["moves"][-1][0] == "rapid"
    assert np.asarray(r["moves"][0][1], float)[2] == pytest.approx(top)
    assert np.asarray(r["moves"][-1][1], float)[2] == pytest.approx(top)


def test_stone_the_long_tool_cannot_reach_stays_reported(monkeypatch):
    tris = _setup(monkeypatch)
    full = SO.rest_rough(tris, _Long(), STOCK, _gp(THIN))["report"]
    monkeypatch.setattr(SO, "_REST", {})
    r = SO.rest_rough(tris, _Mid(), STOCK, _gp(PART_THIN, flute=FLUTE))
    rep = r["report"]
    assert rep["beyond_long_tool_reach"] > 0 and rep["rows"]
    names = {row[3] for row in rep["rows"]}
    assert "holder" in names and names <= {"holder", "shank"}
    assert rep["stone_still_beyond_reach_mm3"] > full["stone_still_beyond_reach_mm3"]
    after = SO._stone_model(r["after"], SO._chain_of(tris, _Tool(), STOCK, GP)[0]["stock"], "after")
    _k, tips, axes = _cuts(r["moves"])
    g = SG.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, after, PART_THIN, NEED)
    assert np.all(g.gaps_at(tips, axes)[0] >= 0)


def test_only_the_target_is_cut(monkeypatch):
    tris = _setup(monkeypatch)
    ch, _su, K = SO.reach_kept(tris, _Tool(), STOCK, GP, WIDE, NEED, RHO, FLUTE)
    r = SO.rest_rough(tris, _Long(), STOCK, _gp(THIN))
    T = next(iter(SO._REST.values()))["T"]
    assert (T & K).sum() == K.sum(), "K is part of the target"
    K = T                                       # the region of the rest cuts is the target T (K stays in it)
    st = ch["stock"]
    h = st.cell * np.sqrt(3.0) / 2
    reg = SO.rest_region(r["moves"], K & (np.asarray(r["before"]) < h), st.origin, st.cell, RHO, LONG_FLUTE)
    k, _t, _a = _cuts(r["moves"])
    assert k and all(reg[i] for i in k), "every cut of the rest step is inside the target"
    rep = r["report"]
    assert rep["outside_region"] > 0 and rep["cut_samples"] < rep["generated_cut_samples"]
    # the trap (the whole roughing re-planned with the long tool cuts every sample it generates) does not occur: the
    # generated samples outside the regions are not cut, and no stone away from the regions is removed
    gone = (np.asarray(r["before"]) < h) & ~(np.asarray(r["after"]) < h)
    near = SO._dilate(K, int(np.ceil((2 * RHO + 2 * st.cell) / st.cell)))
    assert gone.any() and not (gone & ~near).any(), "no stone is removed away from the recorded regions"


def test_no_target_no_cut(monkeypatch):
    tris = _setup(monkeypatch)
    gp = _gp(THIN)
    gp[SO.REST_KEY]["rough"] = _plain(THIN, NEED, RHO, FLUTE)        # the roughing tool reaches everything
    # a chain that leaves no stone over the allowance: nothing is asked of the long tool
    monkeypatch.setattr(SO, "rest_target", lambda V, F, sdf, st, allowance, K=None: np.zeros(np.shape(sdf), bool))
    r = SO.rest_rough(tris, _Long(), STOCK, gp)
    assert r["report"]["cut_samples"] == 0 and r["moves"] == []
    assert r["report"]["stone_removed_mm3"] == 0 and r["report"]["stone_target_before_mm3"] == 0


def test_the_rest_record_gives_diagnostics(monkeypatch):
    from lithocam.diagnostics import records
    tris = _setup(monkeypatch)
    rep = dict(SO.rest_rough(tris, _Mid(), STOCK, _gp(PART_THIN, flute=FLUTE))["report"], step=7, unreachable=0,
               left_out=0)
    rec = {"program": "R", "chain": {}, "unreachable": 0, "errors": 0, "left_out": 0, "left_out_unknown": False,
           "rest_rough": {"steps": 1, "cut_samples": rep["cut_samples"], "setups": {"0": rep}}}
    assert SG.rough_refusal({"rough": True, "programs": ["R"], "rough_state": {"R": rec}}) is None
    out = records.from_header({"rough_record": rec})
    a = [r for r in out if r["code"] == "ROUGH_REST"]
    b = [r for r in out if r["code"] == "ROUGH_REST_BEYOND_REACH"]
    assert len(a) == 1 and a[0]["count"] == rep["cut_samples"] and a[0]["setup"] == 1 and a[0]["step"] == 7
    assert len(b) == 1 and b[0]["count"] == rep["beyond_long_tool_reach"] > 0 and "stone still" in b[0]["message"]


def test_the_depth_per_pass_has_no_default(monkeypatch):
    tris = _setup(monkeypatch)
    gp = _gp(THIN)
    gp.pop("rest_stepdown")
    with pytest.raises(ValueError, match="rest_stepdown"):
        SO.rest_rough(tris, _Long(), STOCK, gp)


# ------------------------------------------------------------------------------------------------ floors belong to a tool
def _floor_file(tmp_path, name, z):
    f = tmp_path / name
    S.Floor([-120.0, -120.0], CELL, np.full((42, 42), float(z))).save(f)
    return SO.floor_text(str(f).replace("\\", "/"))


def _spy(monkeypatch):
    """The floor each rest_setup call gets (rest_rough calls it once per setup)."""
    seen = []
    real = SO.rest_setup

    def spy(*a, **kw):
        seen.append(a[15])                      # the floor argument of rest_setup
        return real(*a, **kw)
    monkeypatch.setattr(SO, "rest_setup", spy)
    return seen


def test_the_rest_step_ignores_the_roughing_floors(monkeypatch, tmp_path):
    tris = _setup(monkeypatch)
    seen = _spy(monkeypatch)
    gp = _gp(THIN)
    gp["setups"] = "0,0,floor=" + _floor_file(tmp_path, "r20.npz", 50.0)
    # the roughing chain keeps its floor: its stone after the chain is more than without one
    ch_f = SO._chain_of(tris, _Tool(), STOCK, gp)[0]
    ch_0 = SO._chain_of(tris, _Tool(), STOCK, GP)[0]
    assert ch_f["stock_after_mm3"] > ch_0["stock_after_mm3"]
    SO.rest_rough(tris, _Long(), STOCK, gp)
    assert seen == [None], "the rest setup takes no floor from the roughing chain's setups"


def test_the_rest_step_takes_its_own_floor(monkeypatch, tmp_path):
    tris = _setup(monkeypatch)
    seen = _spy(monkeypatch)
    own = _floor_file(tmp_path, "rest.npz", 55.0)
    gp = _gp(THIN)
    gp["setups"] = "0,0,floor=" + _floor_file(tmp_path, "r20.npz", 50.0)
    gp["rest_setups"] = "0,0,floor=" + own
    r = SO.rest_rough(tris, _Long(), STOCK, gp)
    assert len(seen) == 1 and isinstance(seen[0], S.Floor) and np.all(seen[0].z == 55.0)
    # the long tool's tip never goes under its floor
    _k, tips, _a = _cuts(r["moves"])
    assert len(tips) == 0 or float(tips[:, 2].min()) >= 55.0 - 1e-6
    # another floor is another chain identity: the cache is read per floor
    seen.clear()
    gp2 = dict(gp, rest_setups="0,0,floor=" + _floor_file(tmp_path, "rest2.npz", 70.0))
    SO.rest_rough(tris, _Long(), STOCK, gp2)
    assert len(seen) == 1 and np.all(seen[0].z == 70.0)


def test_rest_setups_are_the_chains_setups(monkeypatch, tmp_path):
    tris = _setup(monkeypatch)
    gp = _gp(THIN)
    gp["rest_setups"] = "0,0; 0,90"
    with pytest.raises(ValueError, match="rest_setups"):
        SO.rest_rough(tris, _Long(), STOCK, gp)
    gp["rest_setups"] = "10,0"
    with pytest.raises(ValueError, match="rest_setups"):
        SO.rest_rough(tris, _Long(), STOCK, gp)
    assert SO.rest_setups_of("", [(0.0, 0.0), (0.0, 90.0)]) == [{}, {}]
    assert "rest_setups" in {p[0] for p in __import__("lithocam.studio.catalog", fromlist=["x"]).BY_ID[
        "statue_rest_rough"].params}


# ------------------------------------------------------------------------------------------------ the target T
def test_the_allowance_shell_is_not_a_target():
    """rest_target: stone within the allowance (and a cell) of the part is not asked for; stone beyond it is."""
    V, F = _pocket_part()
    cell, allow = CELL, 3.0
    lo = np.array([-100.0, -100.0, 0.0])
    shape = (34, 34, 22)
    zz = lo[2] + cell * np.arange(shape[2])
    st = type("St", (), {"origin": lo, "cell": cell})()

    def slab(top):                                  # stone over the pocket floor (z = 20) up to `top`
        sdf = np.full(shape, 50.0, np.float32)
        sdf[:, :, zz <= top] = -1.0
        sdf[:, :, zz <= 20.0] = 50.0                # the part itself is not stone
        return sdf
    shell = SO.rest_target(V, F, slab(20.0 + allow), st, allow)
    thick = SO.rest_target(V, F, slab(20.0 + allow + 4 * cell), st, allow)
    assert not shell.any()
    assert thick.any() and thick.sum() > 0
    z_of = zz[np.nonzero(thick)[2]]
    assert float(z_of.min()) > 20.0 + allow + 0.5 * cell        # the shell below the target stays out
    # K joins the target whatever the cell term says
    K = np.zeros(shape, bool)
    K[10, 10, 5] = True
    assert SO.rest_target(V, F, slab(20.0 + allow), st, allow, K)[10, 10, 5]


def test_the_target_covers_stone_a_roughing_floor_held(monkeypatch, tmp_path):
    """A floor of the roughing chain keeps stone the tool could reach: it is no part of K (reach), it is stone over
    the allowance: the rest target holds it, and the rest step cuts more than it does for K alone. K is kept and
    reported."""
    tris = _setup(monkeypatch)
    gp = _gp(THIN)
    gp["setups"] = "0,0,floor=" + _floor_file(tmp_path, "r20.npz", 50.0)
    ch, _su, K = SO.reach_kept(tris, _Tool(), STOCK, gp, WIDE, NEED, RHO, FLUTE)
    r = SO.rest_rough(tris, _Long(), STOCK, gp)
    T = next(iter(SO._REST.values()))["T"]
    st = ch["stock"]
    p = np.array([0.0, 0.0, 50.0])                 # over the pocket floor, under the floor's height
    g = tuple(np.rint((p - st.origin) / st.cell).astype(int))
    assert T[g] and not K[g], "stone the floor held is in T and not in K"
    assert T.sum() > K.sum()
    rep = r["report"]
    assert rep["stone_target_before_mm3"] > rep["stone_beyond_reach_before_mm3"] >= 0
    assert rep["cut_samples"] > 0 and rep["stone_removed_mm3"] > 0
    # K alone (what the step asked for until 2026-12-03) cuts less
    monkeypatch.setattr(SO, "_REST", {})
    monkeypatch.setattr(SO, "rest_target", lambda V, F, sdf, st_, allowance, K=None: np.asarray(K, bool))
    only_k = SO.rest_rough(tris, _Long(), STOCK, gp)["report"]
    assert only_k["stone_target_before_mm3"] == only_k["stone_beyond_reach_before_mm3"]
    assert rep["cut_samples"] >= only_k["cut_samples"] and rep["outside_region"] <= only_k["outside_region"]
    # a cut over the floor-held stone, away from K: out of K's region, in T's (the step's region test reads T)
    cut = [("feed", p, np.array([0.0, 0.0, 1.0]))]
    h = st.cell * np.sqrt(3.0) / 2
    stone = np.asarray(ch["stock"].sdf) < h
    assert not SO.rest_region(cut, K & stone, st.origin, st.cell, RHO, 10.0)[0]
    assert SO.rest_region(cut, T & stone, st.origin, st.cell, RHO, 10.0)[0]
    # every kept sample of the wider target still passes the body checks against the stone after the setup
    after = SO._stone_model(r["after"], st, "after")
    _k, tips, axes = _cuts(r["moves"])
    gd = SG.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, after, THIN, NEED)
    assert np.all(gd.gaps_at(tips, axes)[0] >= 0)


# ------------------------------------------------------------------------------------------------ the descent check
def _column(slab_z, lateral=0.0, cell=4.0, radius=RHO):
    """The stone before the setup as a grid: a slab over z in `slab_z`, at `lateral` mm beside the axis x = y = 0
    (within the cutting part's reach when under its radius), and the reach grid the check reads."""
    origin = np.array([-60.0, -60.0, 0.0])
    shape = (31, 31, 40)
    xyz = origin + np.stack(np.meshgrid(*[np.arange(n) * cell for n in shape], indexing="ij"), -1)
    stone = (xyz[..., 2] >= slab_z[0]) & (xyz[..., 2] <= slab_z[1]) & \
            (np.hypot(xyz[..., 0] - lateral, xyz[..., 1]) <= 3.0 * cell)
    return (SO.rest_stone_reach(stone, origin, cell, radius), stone, origin, cell, radius)


def _one_run():
    ax = np.array([0.0, 0.0, 1.0])
    return [("feed", np.array([0.0, 0.0, 30.0]), ax), ("feed", np.array([8.0, 0.0, 30.0]), ax)]


def test_a_clear_column_enters_as_before():
    moves, keep = _one_run(), [True, True]
    plain = SO.rest_moves(moves, keep, 100.0, flute=40.0)
    rep = {}
    got = SO.rest_moves(moves, keep, 100.0, flute=40.0, stone=_column((200.0, 210.0)), report=rep)
    assert rep == {} and len(got) == len(plain)
    assert all(a[0] == b[0] and np.allclose(a[1], b[1]) for a, b in zip(got, plain))
    # stone beside the column, farther than the cutting part's radius and a cell, is not in the way
    rep = {}
    got = SO.rest_moves(moves, keep, 100.0, flute=40.0, stone=_column((80.0, 90.0), lateral=40.0), report=rep)
    assert rep == {} and np.allclose(got[1][1], plain[1][1])
    # stone under the height where the rapid ends is the plunge's, not the rapid's
    rep = {}
    SO.rest_moves(moves, keep, 100.0, flute=40.0, stone=_column((32.0, 60.0)), report=rep)
    assert rep == {}


def test_a_rapid_that_meets_stone_enters_at_the_first_clear_height():
    moves, keep = _one_run(), [True, True]
    rep = {}
    got = SO.rest_moves(moves, keep, 100.0, flute=40.0, stone=_column((80.0, 90.0)), report=rep)
    assert "dropped" not in rep and len(rep["raised"]) == 1
    k, before, after = rep["raised"][0]
    assert k == 0 and before == pytest.approx(42.0) and after == pytest.approx(60.0)   # the top node z = 88 is 58 over p, and half a cell
    assert [m[0] for m in got[:3]] == ["rapid", "rapid", "plunge"]
    assert np.asarray(got[0][1])[2] == pytest.approx(100.0)                # the plane
    assert np.asarray(got[1][1])[2] == pytest.approx(30.0 + after)         # the entry start, raised
    # the tip at the new height has the cutting part over every stone node of the column
    assert 30.0 + after >= 88.0 + 2.0


def test_a_run_whose_column_is_stone_to_the_plane_is_dropped():
    moves, keep = _one_run(), [True, True]
    rep = {}
    got = SO.rest_moves(moves, keep, 100.0, flute=40.0, stone=_column((80.0, 100.0)), report=rep)
    assert got == [] and rep["dropped"] == [(0, 1)] and "raised" not in rep
    # two runs: only the one over the stone goes
    ax = np.array([0.0, 0.0, 1.0])
    mv = _one_run() + [("rapid", np.array([8.0, 0.0, 100.0]), ax), ("feed", np.array([40.0, 0.0, 30.0]), ax),
                       ("feed", np.array([48.0, 0.0, 30.0]), ax)]
    rep = {}
    got = SO.rest_moves(mv, [True, True, False, True, True], 100.0, flute=40.0, stone=_column((80.0, 100.0)),
                        report=rep)
    assert rep["dropped"] == [(0, 1)] and [m[0] for m in got[:3]] == ["rapid", "rapid", "plunge"]
    assert np.asarray(got[2][1])[0] == pytest.approx(40.0)


def test_every_entry_of_the_rest_step_is_over_the_stone_before_it(monkeypatch):
    tris = _setup(monkeypatch)
    r = SO.rest_rough(tris, _Long(), STOCK, _gp(THIN))
    rep = r["report"]
    assert rep["cut_samples"] > 0 and rep["descent_raised_runs"] >= 0
    assert rep["cut_samples"] + rep["descent_dropped_samples"] <= rep["generated_cut_samples"] - \
        rep["outside_region"] - rep["beyond_long_tool_reach"]
    st = SO._chain_of(tris, _Tool(), STOCK, GP)[0]["stock"]
    h = st.cell * np.sqrt(3.0) / 2
    P = st.origin + np.argwhere(np.asarray(r["before"]) < h) * st.cell
    mv = r["moves"]
    entries = [i for i, m in enumerate(mv) if m[0] == "plunge" and i >= 2 and mv[i - 1][0] == mv[i - 2][0] == "rapid"]
    assert entries
    for i in entries:                              # a rapid down the axis: no stone node in the cutting part's way
        tip = np.asarray(mv[i - 1][1], float)[:3]
        a = np.asarray(mv[i - 1][2], float)[:3]
        s = (P - tip) @ a
        perp = np.linalg.norm(P - tip - s[:, None] * a, axis=1)
        assert not np.any((perp <= RHO) & (s >= 0.0)), "the entry's rapid meets stone"


def test_a_run_dropped_for_its_descent_names_its_cause_and_the_closure_floors_it(monkeypatch):
    tris = _setup(monkeypatch)
    monkeypatch.setattr(SO, "rest_entry_over", lambda *a, **k: 1e9)        # stone all the way to the plane
    r = SO.rest_rough(tris, _Long(), STOCK, _gp(THIN))
    rep = r["report"]
    assert rep["cut_samples"] == 0 and r["moves"] == [] and rep["descent_dropped_samples"] > 0
    rows = r["descent_rows"]
    assert len(rows) == rep["descent_dropped_samples"] and all(x[3] == "rest_descent_in_stone" and x[4] == SO.LEDGER_ROW
                                                               for x in rows)
    from lithocam.studio import causes
    assert "rest_descent_in_stone" in causes.CAUSES and causes.CAUSES[-1] == "rest_descent_in_stone"
    # statue_rest_rough hands the rows on (the record's rest_cuts), and they were meant: the closure floors them
    SO.REST_LAST.clear()
    SO.statue_rest_rough(tris, None, _Long(), STOCK, **{k: v for k, v in _gp(THIN).items() if k != "index"})
    assert SO.REST_LAST[0]["descent_rows"] == rows
    from lithocam.studio import rough_closure as RC
    cuts = {"posted": [], "left": [list(x) for x in rows], "drop": []}
    by = {}
    for _, take, cause in RC.not_posted(r["result"], cuts, intended=r["intended"]):
        for c in cause[take]:
            by[str(c)] = by.get(str(c), 0) + 1
    assert by and set(by) == {"rest_descent_in_stone"}
