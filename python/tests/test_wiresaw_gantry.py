# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""5-axis gantry wire saw, layout xyuvc with an indexed table (lithocam.wiresaw_gantry) and the wire saw's program
reader (lithocam.wiresaw_cnc): the mapping against ruled_face_setup, its inverse through the chain, every refusal
with its numbers, the acceptance sweep with its read-back, tampered programs, and determinism.

Every size, feed and tolerance here is a test value, not a process value. The machine is the placeholder example."""
import copy
import json
import math
import re
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from lithocam import wiresaw_cnc as wc  # noqa: E402
from lithocam import wiresaw_gantry as wg  # noqa: E402
from lithocam.machine.chain import Chain  # noqa: E402
from lithocam.machine.refusal import MachineError, MachineRefused  # noqa: E402
from lithocam.wirepath import load_ruled_json  # noqa: E402
from lithocam.wireplan._common import box_sdf, mesh_sdf  # noqa: E402
from lithocam.wireplan.groups import Group, GroupRuling  # noqa: E402
from lithocam import offcut  # noqa: E402
from lithocam.wireplan.leads import LeadRules, leads  # noqa: E402
from lithocam.wireplan.order import OrderRules, plan_order  # noqa: E402
from lithocam.wireplan.pipeline import ChordRules  # noqa: E402
from lithocam.wireplan.sweep import SweepRules  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data"
EXAMPLE = ROOT / "examples" / "wiresaw_machines" / "example_gantry_xyuvc.json"
STOCK = {"xmin": -300.0, "xmax": 300.0, "ymin": -600.0, "ymax": 600.0, "zmin": 0.0, "zmax": 500.0}
FEED = 60.0                                    # mm/min, a test value

try:
    import manifold3d  # noqa: F401
    HAVE_HULL = True
except ImportError:
    HAVE_HULL = False
needs_hull = pytest.mark.skipif(not HAVE_HULL, reason="manifold3d not installed: lithocam.wireplan.hull builds the "
                                                      "hulls of the frame bodies with it")


# ---------------------------------------------------------------- helpers
def example():
    return wg.load(EXAMPLE)


def example_dict():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def rules(**kw):
    base = dict(table_candidates_deg=(0.0, 90.0), x_tol=0.05, end_margins=None, park=None,
                sweep=SweepRules(max_step=60.0, clearance=20.0, grid_step=60.0, min_grid_step=5.0),
                chord=ChordRules(sag_tol=3.5, step=4.0))
    base.update(kw)
    return wg.GantryRules(**base)


def rz(deg, t=(0.0, 0.0, 0.0)):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = t
    return T


def profile(n=13, zc=300.0, rad=2000.0, tilt_deg=0.0, x=(-300.0, 300.0), y=(-600.0, 600.0), gid=0):
    """A planar profile sweep: parallel rulings along y on a circular arc in (x, z), the part below; with tilt_deg
    every ruling rises along y by that angle."""
    s = 0.5 * (y[1] - y[0]) * math.tan(math.radians(tilt_deg))
    rs = []
    for xk in np.linspace(x[0], x[1], n):
        root = math.sqrt(rad * rad - xk * xk)
        z = zc + root - rad
        nrm = np.array([xk / root, -math.tan(math.radians(tilt_deg)), 1.0])
        rs.append(GroupRuling(np.array([xk, y[0], z - s]), np.array([xk, y[1], z + s]), nrm / np.linalg.norm(nrm),
                              gid, "face"))
    return Group(gid, [gid], False, rs)


def part_mesh(g, zmin=0.0):
    """The closed mesh of the part under a profile group: its two end polygons joined along the rulings."""
    R = g.R
    n = len(R) + 2
    ends = []
    for e in (0, 1):
        top = R[::-1, e, :]
        ends.append(np.vstack([[R[0, e, 0], R[0, e, 1], zmin], [R[-1, e, 0], R[-1, e, 1], zmin], top]))
    V = np.vstack(ends)
    F = []
    for i in range(1, n - 1):
        F += [[0, i, i + 1], [n, n + i + 1, n + i]]
    for i in range(n):
        j = (i + 1) % n
        F += [[i, n + i, n + j], [i, n + j, j]]
    return V, np.array(F)


def corners(stock=STOCK):
    return np.array([[x, y, z] for x in (stock["xmin"], stock["xmax"]) for y in (stock["ymin"], stock["ymax"])
                     for z in (stock["zmin"], stock["zmax"])])


def leads_of(g, machine, psdf, stock=STOCK):
    ld = leads(g.R, g.N, corners(stock), None, machine.wire_radius, LeadRules(clearance=120.0, step=5.0, tol=2.0),
               False, psdf, None)
    assert ld.refusal is None
    return ld


def clamp():
    """A stop block on the table beside the stone (table frame), with its box for the turning volume."""
    lo, hi = np.array([-60.0, 760.0, 0.0]), np.array([60.0, 860.0, 120.0])
    f = box_sdf(lo, hi)
    f.box = (lo, hi)
    return f


def codes(refs):
    return [r.code for r in refs]


def face_group(face, gid=0):
    return Group(gid, [gid], False, [GroupRuling(np.array(r.p0, float), np.array(r.p1, float),
                                                 np.array(r.normal, float), gid, "face") for r in face.rulings])


def frame_placement(frame, offset):
    T = np.eye(4)
    T[:3, :3] = wc._frame_matrix(frame)
    T[:3, 3] = offset
    return T


# The acceptance job: a planar profile sweep, rulings tilted 5 degrees, on a box block that stands turned by 30
# degrees on the table and 47 mm off its axis.
PLACE = rz(30.0, (40.0, -25.0, 0.0))


@pytest.fixture(scope="module")
def job():
    machine, chain = example()
    g = profile(tilt_deg=5.0)
    V, F = part_mesh(g)
    psdf = mesh_sdf(V, F)
    # the cut order of lithocam.wireplan with its voxel stock before each cut: the stone the gantry checks against
    order = plan_order([g], STOCK, offcut.Support(table_z=0.0), OrderRules(
        cell=20.0, wire_radius=machine.wire_radius, remove_freed=True, require_stable=True, max_trials=10,
        parallel_tol_deg=1.0), keep_stock=True)
    assert order.refusal is None and order.order == [0] and 0 in order.stock_before
    return {"machine": machine, "chain": chain, "group": g, "mesh": (V, F), "psdf": psdf, "order": order,
            "leads": leads_of(g, machine, psdf)}


def run_plan(job, **kw):
    a = dict(groups=[job["group"]], order=job["order"], leads={0: job["leads"]}, machine=job["machine"],
             chain=job["chain"], part_on_table=PLACE, rules=rules(), stock=STOCK, part_mesh=job["mesh"],
             fixture_sdf=clamp(), feed=FEED)
    a.update(kw)
    return wg.plan(**a)


@pytest.fixture(scope="module")
def accepted(job):
    if not HAVE_HULL:
        pytest.skip("manifold3d not installed: lithocam.wireplan.hull builds the hulls of the frame bodies with it")
    gp = run_plan(job)
    return gp, wg.write_checked(gp)


# ---------------------------------------------------------------- the example file
def test_example_file_is_a_labelled_placeholder():
    machine, chain = example()
    d = example_dict()
    assert machine.placeholder is True and machine.layout == "xyuvc"
    assert "no real machine is matched" in machine.header[0] and "No real machine is matched" in machine.notes
    assert machine.max_wire_tilt_deg == 20.0 and "READING D2" in machine.sources["max_wire_tilt_deg"]
    # every value says where it comes from, and every text is labelled EXAMPLE
    texts = list(machine.sources.values())
    for L in d["chain"]["links"]:
        s = L["joint"]["source"]
        texts += list(s.values()) if isinstance(s, dict) else [s]
        texts += [b["source"] for b in L.get("bodies", [])]
    texts += [f["source"] for f in d["chain"]["frames"].values()] + [s["source"] for s in d["chain"]["spans"]]
    texts.append(d["chain"]["park"]["source"])
    assert texts and all(t.startswith("EXAMPLE: ") for t in texts)
    assert all(("READING" in t) or ("assumed" in t) or ("not a measured value" in t) for t in texts)
    for k in ("carriage_spacing", "max_wire_yaw_deg", "end_margins", "limits"):
        assert "assumed, no public source" in machine.sources[k]
    # the chain: five axes, the span wire, the words with their xyuvc meaning
    assert [j.role for j in chain.moving()] == ["trolley", "table", "height", "trolley2", "height2"]
    a, b, rad = chain.span("wire", chain.park | {"table": 0.0})
    assert rad == machine.wire_radius and abs(np.linalg.norm(b - a) - machine.carriage_spacing) < 1e-9
    assert chain.joints["table"].endless and chain.joints["trolley"].word_map == {"X": -1.0}
    assert wc.MachineDef.from_dict(machine.to_dict()).to_dict() == machine.to_dict()


def test_xyuvc_needs_every_limit_and_source():
    d = example_dict()
    for key in ("max_wire_tilt_deg", "carriage_spacing", "end_margins", "limits", "sources"):
        bad = {k: v for k, v in d.items() if k != key}
        with pytest.raises(wc.WireSawError) as e:
            wc.MachineDef.from_dict(bad)
        assert e.value.refusal.code == "value_unset" and key in str(e.value)
    for key, val in (("max_wire_yaw_deg", None), ("max_wire_tilt_deg", None)):
        with pytest.raises(wc.WireSawError) as e:
            wc.MachineDef.from_dict(dict(d, **{key: val}))
        assert e.value.refusal.code == "value_unset" and key in str(e.value)
    for key in ("trolley", "height", "trolley2", "height2"):
        bad = dict(d, limits={k: v for k, v in d["limits"].items() if k != key})
        with pytest.raises(wc.WireSawError) as e:
            wc.MachineDef.from_dict(bad)
        assert e.value.refusal.code == "value_unset" and "limits." + key in str(e.value)
    with pytest.raises(wc.WireSawError) as e:              # a table that does not wrap needs its travel
        wc.MachineDef.from_dict(dict(d, table_unwind="continuous"))
    assert e.value.refusal.code == "value_unset" and "limits.table" in str(e.value)
    with pytest.raises(wc.WireSawError) as e:
        wc.MachineDef.from_dict(dict(d, sources={k: v for k, v in d["sources"].items() if k != "end_margins"}))
    assert e.value.refusal.code == "value_unset" and "sources.end_margins" in str(e.value)
    for key, val in (("carriage_spacing", float("nan")), ("max_wire_tilt_deg", float("inf")),
                     ("end_margins", [400.0, float("nan")]), ("wire_diameter", float("nan"))):
        with pytest.raises(wc.WireSawError) as e:
            wc.MachineDef.from_dict(dict(d, **{key: val}))
        assert e.value.refusal.code == "value_not_finite"
    with pytest.raises(wc.WireSawError, match="rewind"):
        wc.MachineDef.from_dict(dict(d, table_unwind="rewind", limits=dict(d["limits"], table=[-360.0, 360.0])))
    # a chain value without a source is the chain layer's typed refusal, carried through
    bad = copy.deepcopy(d)
    del bad["chain"]["spans"][0]["source"]
    with pytest.raises(wc.WireSawError) as e:
        wc.MachineDef.from_dict(bad)
    assert e.value.refusal.code == "value_unset"


def test_chain_must_have_the_xyuvc_structure_and_meaning():
    d = example_dict()
    bad = copy.deepcopy(d)
    bad["chain"]["links"][0]["joint"]["word_map"] = {"X": 1.0}          # the word would be the trolley, not the wire
    with pytest.raises(MachineError, match="xyuvc meaning"):
        wg._geo(Chain.from_dict(bad["chain"]))
    bad = copy.deepcopy(d)
    bad["chain"]["frames"]["work"]["origin"]["xyz"] = [50.0, 0.0, 200.0]
    with pytest.raises(MachineError, match="table axis"):
        wg._geo(Chain.from_dict(bad["chain"]))
    bad = copy.deepcopy(d)
    bad["chain"]["spans"] = []
    with pytest.raises(MachineError, match="span"):
        wg._geo(Chain.from_dict(bad["chain"]))
    bad = copy.deepcopy(d)
    bad["carriage_spacing"] = 3000.0
    m = wc.MachineDef.from_dict(bad)
    with pytest.raises(MachineError, match="carriage_spacing"):
        wg._check_machine(m, wg._geo(Chain.from_dict(m.chain)))
    with pytest.raises(MachineError, match="xyuvc"):
        wg._check_machine(wc.MachineDef(name="m", layout="xyuv", axes={"trolley": "X", "height": "Y", "height2": "V"}),
                          wg._geo(example()[1]))


# ---------------------------------------------------------------- the mapping
def test_rows_equal_ruled_face_setup_at_table_zero():
    machine, chain = example()
    geo = wg._geo(chain)
    xyuv = wc.MachineDef(name="same wire, xyuv", layout="xyuv", wire_diameter=machine.wire_diameter,
                         axes={"trolley": "X", "height": "Y", "trolley2": "U", "height2": "V"},
                         carriage_spacing=machine.carriage_spacing)
    rj = load_ruled_json(str(DATA / "ruled_json" / "twisted_column.json"))
    for i, fr in ((0, ("z", "y", "-x")), (2, ("z", "y", "-x")), (1, ("z", "x", "y")), (3, ("z", "x", "y"))):
        off = (-450.0, 30.0, 700.0)
        st = wc.ruled_face_setup(rj.faces[i], xyuv, fr, carriage_depths=geo.depth, offset=off)
        ax = wg.sweep_axes(face_group(rj.faces[i]), None, machine, chain, 0.0, frame_placement(fr, off))
        mine = ax.rows[np.argsort(ax.rows[:, 0] + ax.rows[:, 2], kind="stable")]
        assert mine.shape == (len(rj.faces[i].rulings), 5) and np.all(mine[:, 4] == 0.0)
        assert np.abs(mine[:, :4] - st.samples).max() < 1e-9
        for r, row in zip(face_group(rj.faces[i]).rulings, ax.rows):
            got = wg.wire_ends(r.p0, r.p1, r.normal, machine.wire_radius, 0.0, frame_placement(fr, off), chain)
            assert np.abs(np.array(got) - row[:4]).max() < 1e-9


def test_wire_from_words_inverts_wire_ends():
    machine, chain = example()
    rng = np.random.default_rng(20261128)
    worst = 0.0
    for _ in range(200):
        c = float(rng.uniform(0.0, 360.0))
        P = rz(float(rng.uniform(-180, 180)), rng.uniform(-200, 200, 3))
        # a line that runs mostly along the wire once it is placed and turned
        d_m = np.array([rng.uniform(-0.15, 0.15), 1.0, rng.uniform(-0.3, 0.3)])
        mid_m = rng.uniform([-800, -300, 200], [800, 300, 1200])
        to_part = np.linalg.inv(P) @ rz(-c)
        p0 = (to_part @ np.append(mid_m - 500.0 * d_m, 1.0))[:3]
        p1 = (to_part @ np.append(mid_m + 500.0 * d_m, 1.0))[:3]
        n = np.cross(p1 - p0, rng.normal(size=3))
        n /= np.linalg.norm(n)
        x0, h0, x1, h1 = wg.wire_ends(p0, p1, n, machine.wire_radius, c, P, chain)
        a, b = wg.wire_from_words({"X": x0, "Y": h0, "U": x1, "V": h1, "C": c}, machine, chain, part_on_table=P)
        q0, u = p0 + machine.wire_radius * n, (p1 - p0) / np.linalg.norm(p1 - p0)
        for e in (a, b):
            worst = max(worst, float(np.linalg.norm(np.cross(e - q0, u))))
        la, lb = wg.wire_from_words({"trolley": x0, "height": h0, "trolley2": x1, "height2": h1, "table": c},
                                    machine, chain, part_on_table=P)                       # logical axes work too
        assert np.array_equal(la, a) and np.array_equal(lb, b)
        # the two points are the wire ends: one carriage spacing apart along the wire depth
        assert abs(abs((rz(c) @ P @ np.append(b - a, 0.0))[1]) - machine.carriage_spacing) < 1e-9
    assert worst < 1e-9
    with pytest.raises(MachineError, match="program word"):
        wg.wire_from_words({"X": 0.0, "Y": 0.0, "U": 0.0, "V": 0.0}, machine, chain)      # no table word


def test_twisted_column_is_refused_at_the_example_tilt_limit():
    """The twisted column's side faces need about 28 degrees of wire tilt at the top; the EXAMPLE limit is 20."""
    machine, chain = example()
    rj = load_ruled_json(str(DATA / "ruled_json" / "twisted_column.json"))
    ax = wg.sweep_axes(face_group(rj.faces[0]), None, machine, chain, 0.0,
                       frame_placement(("z", "y", "-x"), (-450.0, 0.0, 900.0)))
    tilt = [r for r in ax.refusals if r.code == "wire_tilt_limit"]
    assert len(tilt) == 1 and tilt[0].detail["limit"] == 20.0
    assert 27.0 < tilt[0].detail["value"] < 29.0 and abs(tilt[0].detail["value"] - ax.max_tilt_deg) < 1e-12
    assert "wire_yaw_limit" not in codes(ax.refusals) and ax.max_yaw_deg < 1.0
    # the same rows are refused by the exporter with the same typed code, and no table angle rescues the face
    with pytest.raises(wc.TravelLimitError) as e:
        wc.plan_job(wc.WireJob("tw", [wc.RuledSetup(ax.rows[:, :4], table_deg=0.0, park=(0, 1800, 0, 1800),
                                                    lead_in=0.0, lead_out=0.0)], feed=FEED), machine)
    assert e.value.refusal.code == "wire_tilt_limit" and e.value.refusal.detail["limit"] == 20.0
    with pytest.raises(MachineRefused) as e:
        wg.choose_table(face_group(rj.faces[0]), None, machine, chain, rules(), None, None,
                        part_on_table=frame_placement(("z", "y", "-x"), (-450.0, 0.0, 900.0)))
    assert e.value.refusal.code == "no_table_angle"
    cands = e.value.refusal.detail["candidates"]
    assert [c["table_deg"] for c in cands] == [0.0, 90.0, 180.0] and all(not c["feasible"] for c in cands)
    assert all(any(x["code"] in ("wire_tilt_limit", "wire_yaw_limit") for x in c["refusals"]) for c in cands)


def four_axis():
    """The example without the second trolley: column 1 stands fixed and the U word is gone."""
    d = example_dict()
    del d["axes"]["trolley2"], d["limits"]["trolley2"], d["max_wire_yaw_deg"], d["sources"]["max_wire_yaw_deg"]
    col = next(L for L in d["chain"]["links"] if L["name"] == "column1")
    col["joint"] = {"type": "fixed", "origin": col["joint"]["origin"], "source": col["joint"]["source"]["origin"]}
    del d["chain"]["park"]["column1"]
    m = wc.MachineDef.from_dict(d)
    return m, Chain.from_dict(m.chain)


def test_machine_without_trolley2_refuses_a_wire_out_of_its_plane():
    m4, c4 = four_axis()
    assert not wg._geo(c4).has_u and "U" not in c4.letters
    straight = profile()
    ax = wg.sweep_axes(straight, None, m4, c4, 0.0, np.eye(4), x_tol=0.05)
    assert ax.refusals == [] and np.all(ax.rows[:, 0] == ax.rows[:, 2]) and ax.plane_diff.max() < 1e-9
    yawed = wg.sweep_axes(straight, None, m4, c4, 0.5, np.eye(4), x_tol=0.05)      # the table half a degree off
    out = [r for r in yawed.refusals if r.code == "wire_out_of_plane"]
    assert len(out) == 1 and out[0].detail["limit"] == 0.05
    assert abs(out[0].detail["value"] - 4000.0 * math.tan(math.radians(0.5))) < 1e-6
    with pytest.raises(MachineRefused) as e:                                        # no tolerance, no verdict
        wg.sweep_axes(straight, None, m4, c4, 0.0, np.eye(4))
    assert e.value.refusal.code == "value_unset"
    # the five-axis machine follows the same line with U, inside its yaw limit
    machine, chain = example()
    ok = wg.sweep_axes(straight, None, machine, chain, 0.5, np.eye(4))
    assert ok.refusals == [] and abs(ok.max_yaw_deg - 0.5) < 1e-9 and np.abs(ok.rows[:, 2] - ok.rows[:, 0]).min() > 30
    # the exporter refuses the same on the words
    with pytest.raises(wc.WireSawError) as e:
        wc.plan_job(wc.WireJob("p", [wc.RuledSetup(ok.rows[:, :4], table_deg=0.5, park=(0, 1800, 0, 1800),
                                                   lead_in=0.0, lead_out=0.0)], feed=FEED), m4)
    assert e.value.refusal.code == "wire_out_of_plane"


def test_mapping_refusals_carry_value_and_limit():
    machine, chain = example()
    g = profile()
    yaw = wg.sweep_axes(g, None, machine, chain, 12.0, np.eye(4))
    r = next(x for x in yaw.refusals if x.code == "wire_yaw_limit")
    assert abs(r.detail["value"] - 12.0) < 1e-9 and r.detail["limit"] == 8.0
    low = wg.sweep_axes(g, None, machine, chain, 0.0, rz(0.0, (0.0, 0.0, -400.0)))          # below the table top
    r = next(x for x in low.refusals if x.code == "travel_limit")
    assert r.detail["joint"] == "carriage0" and r.detail["value"] < 0.0 == r.detail["lo"]
    far = wg.sweep_axes(g, None, machine, chain, 0.0, rz(0.0, (3200.0, 0.0, 0.0)))           # beyond the rail
    assert any(x.code == "travel_limit" and x.detail.get("joint") == "trolley" for x in far.refusals)
    assert any(x.code == "travel_limit" and x.detail.get("axis") == "trolley" for x in far.refusals)
    back = Group(0, [0], False, [g.rulings[k] for k in (0, 1, 2, 5, 4, 6)])
    r = next(x for x in wg.sweep_axes(back, None, machine, chain, 0.0, np.eye(4)).refusals if x.code == "not_monotone")
    assert r.detail["row"] == 3
    square = wg.sweep_axes(g, None, machine, chain, 90.0, np.eye(4))                         # rulings along the rail
    assert not square.mapped and codes(square.refusals) == ["wire_yaw_limit"]
    assert square.refusals[0].detail["value"] == 90.0
    with pytest.raises(MachineRefused) as e:
        r0 = g.rulings[0]
        wg.wire_ends(r0.p0, r0.p1, r0.normal, machine.wire_radius, 90.0, np.eye(4), chain)
    assert e.value.refusal.code == "wire_yaw_limit"


def test_table_angle_per_row_is_data_and_a_move_in_the_cut_is_refused():
    """Layout 1 indexes the table. The rows carry their own angle; rows that differ are refused by a check."""
    machine, chain = example()
    g = profile()
    n = len(g.rulings)
    ax = wg.sweep_axes(g, None, machine, chain, np.linspace(0.0, 0.6, n), np.eye(4))
    assert ax.rows.shape == (n, 5) and np.allclose(ax.rows[:, 4], np.linspace(0.0, 0.6, n))
    assert np.allclose(ax.joints[:, 1], ax.rows[:, 4])                 # each row was mapped at its own angle
    r0 = g.rulings[-1]
    assert np.allclose(ax.rows[-1, :4], wg.wire_ends(r0.p0, r0.p1, r0.normal, machine.wire_radius, 0.6, np.eye(4),
                                                     chain))
    move = [r for r in ax.refusals if r.code == "table_move_in_cut"]
    assert len(move) == 1 and move[0].detail["to_deg"] == pytest.approx(0.05)
    # the collision checks rely on a still table: they stop at the same check
    assert codes(wg.check_sweep(ax, chain, box_sdf([0, 0, 0], [1, 1, 1]), None, None, rules())) == ["table_move_in_cut"]
    # and so does the exporter
    with pytest.raises(wc.WireSawError) as e:
        wc.plan_job(wc.WireJob("t", [wc.RuledSetup(ax.rows[:, :4], table_deg=ax.rows[:, 4], park=(0, 1800, 0, 1800),
                                                   lead_in=0.0, lead_out=0.0)], feed=FEED), machine)
    assert e.value.refusal.code == "table_move_in_cut"
    with pytest.raises(wc.WireSawError, match="one angle or one per row"):
        wc.RuledSetup(ax.rows[:, :4], table_deg=[0.0, 1.0])


def test_table_choice_takes_least_tilt_then_yaw_then_turn():
    machine, chain = example()
    g = profile(tilt_deg=5.0)
    # the block stands 30 degrees turned: 0 and 90 leave the wire yawed 30 and 60 degrees, 330 and 150 align it
    ax, ev = wg.choose_table(g, None, machine, chain, rules(), None, None, part_on_table=PLACE)
    assert [e["table_deg"] for e in ev] == [0.0, 90.0, 330.0, 150.0]
    assert [e["feasible"] for e in ev] == [False, False, True, True]
    assert [c["code"] for c in ev[0]["refusals"]] == ["wire_yaw_limit", "travel_limit"]    # 30 degrees: U out too
    assert ax.table_deg == 330.0 and abs(ax.max_tilt_deg - 5.0) < 1e-6 and ax.max_yaw_deg < 1e-6
    # equal tilt and yaw: the smaller turn from the previous angle decides
    ax, ev = wg.choose_table(g, None, machine, chain, rules(), 170.0, None, part_on_table=PLACE)
    assert ax.table_deg == 150.0 and [e["turn_deg"] for e in ev] == [170.0, 80.0, 160.0, 20.0]
    # less yaw wins over less turn. The tilt of a line does not change when the table turns about the vertical, so
    # the first criterion ties for every candidate of this machine and the yaw decides
    ax, ev = wg.choose_table(g, None, machine, chain, rules(table_candidates_deg=(333.0,)), 333.0, None,
                             part_on_table=PLACE)
    assert [e["table_deg"] for e in ev] == [333.0, 330.0, 150.0] and all(e["feasible"] for e in ev)
    assert ax.table_deg == 330.0 and [e["turn_deg"] for e in ev] == [0.0, 3.0, 177.0]
    assert abs(ev[0]["max_yaw_deg"] - 3.0) < 1e-9 and ev[1]["max_yaw_deg"] < 1e-9
    assert max(abs(e["max_tilt_deg"] - 5.0) for e in ev) < 1e-9
    # the caller's checks count: with every candidate refused by them there is no table angle
    from lithocam.machine.refusal import refuse
    with pytest.raises(MachineRefused) as e:
        wg.choose_table(g, None, machine, chain, rules(), None,
                        lambda a: [refuse("frame_hits_stone", "test")], part_on_table=PLACE)
    assert e.value.refusal.code == "no_table_angle"
    reasons = {c["table_deg"]: [x["code"] for x in c["refusals"]] for c in e.value.refusal.detail["candidates"]}
    assert reasons[330.0] == ["frame_hits_stone"] and "wire_yaw_limit" in reasons[0.0]


def test_table_with_limits_takes_the_equivalent_angle_inside_them():
    """A turntable that is not endless: 330 degrees is written as -30, and the turn is counted the long way."""
    d = example_dict()
    tab = next(L for L in d["chain"]["links"] if L["name"] == "table")["joint"]
    del tab["endless"]
    tab["limits"] = [-200.0, 200.0]
    d["table_unwind"] = "continuous"
    d["limits"]["table"] = [-200.0, 200.0]
    m = wc.MachineDef.from_dict(d)
    c = Chain.from_dict(m.chain)
    g = profile(tilt_deg=5.0)
    assert wg.table_candidates(g, m, c, rules(), PLACE) == [0.0, 90.0, -30.0, 150.0]
    ax, ev = wg.choose_table(g, None, m, c, rules(), None, None, part_on_table=PLACE)
    assert ax.table_deg == -30.0 and ax.refusals == []
    ax, ev = wg.choose_table(g, None, m, c, rules(), 150.0, None, part_on_table=PLACE)
    assert ax.table_deg == 150.0 and [e["turn_deg"] for e in ev] == [150.0, 60.0, 180.0, 0.0]
    # an angle with no equivalent inside the limits stays as asked and its rows are refused
    tab["limits"] = [-20.0, 20.0]
    d["limits"]["table"] = [-20.0, 20.0]
    m = wc.MachineDef.from_dict(d)
    c = Chain.from_dict(m.chain)
    with pytest.raises(MachineRefused) as e:
        wg.choose_table(g, None, m, c, rules(), None, None, part_on_table=PLACE)
    by = {x["table_deg"]: [r["code"] for r in x["refusals"]] for x in e.value.refusal.detail["candidates"]}
    assert by[330.0] == ["travel_limit", "travel_limit"] and by[150.0] == ["travel_limit", "travel_limit"]


# ---------------------------------------------------------------- inputs that are missing or not finite
def test_missing_and_non_finite_inputs_are_typed_refusals(job):
    machine, chain, g = job["machine"], job["chain"], job["group"]
    r0 = g.rulings[0]
    nan, inf = float("nan"), float("inf")

    def refused(code, fn, *a, **k):
        with pytest.raises(MachineRefused) as e:
            fn(*a, **k)
        assert e.value.refusal.code == code, e.value.refusal
    wr = machine.wire_radius
    refused("value_not_finite", wg.wire_ends, [nan, 0, 0], r0.p1, r0.normal, wr, 0.0, np.eye(4), chain)
    refused("value_not_finite", wg.wire_ends, r0.p0, [0, inf, 0], r0.normal, wr, 0.0, np.eye(4), chain)
    refused("value_not_finite", wg.wire_ends, r0.p0, r0.p1, [0, 0, nan], wr, 0.0, np.eye(4), chain)
    refused("value_not_finite", wg.wire_ends, r0.p0, r0.p1, r0.normal, nan, 0.0, np.eye(4), chain)
    refused("value_not_finite", wg.wire_ends, r0.p0, r0.p1, r0.normal, wr, inf, np.eye(4), chain)
    refused("value_unset", wg.wire_ends, r0.p0, r0.p1, r0.normal, wr, 0.0, None, chain)
    bad = np.eye(4)
    bad[0, 3] = nan
    refused("value_not_finite", wg.wire_ends, r0.p0, r0.p1, r0.normal, wr, 0.0, bad, chain)
    with pytest.raises(MachineError, match="rigid"):
        wg.wire_ends(r0.p0, r0.p1, r0.normal, wr, 0.0, np.diag([1.0, 1.0, -1.0, 1.0]), chain)      # mirrored
    refused("value_not_finite", wg.wire_from_words, {"X": nan, "Y": 0.0, "U": 0.0, "V": 0.0, "C": 0.0}, machine, chain)
    refused("value_not_finite", wg.sweep_axes, g, None, machine, chain, nan, np.eye(4))
    refused("value_unset", wg.sweep_axes, g, None, machine, chain, None, np.eye(4))
    broken = Group(0, [0], False, [GroupRuling(np.array([nan, 0, 0]), r0.p1, r0.normal, 0, "face")] + g.rulings[1:])
    refused("value_not_finite", wg.sweep_axes, broken, None, machine, chain, 0.0, np.eye(4))
    refused("value_not_finite", rules, table_candidates_deg=(0.0, nan))
    refused("value_not_finite", rules, x_tol=inf)
    refused("value_not_finite", rules, end_margins=(400.0, nan))
    refused("value_not_finite", rules, park={"trolley": nan})
    refused("value_unset", run_plan, job, feed=None)
    refused("value_not_finite", run_plan, job, feed=nan)
    refused("value_not_finite", run_plan, job, feed=inf)
    refused("value_unset", run_plan, job, stock=None)
    refused("value_unset", run_plan, job, stock={k: v for k, v in STOCK.items() if k != "zmax"})
    refused("value_not_finite", run_plan, job, stock=dict(STOCK, xmin=nan))
    refused("value_unset", run_plan, job, part_on_table=None)
    refused("value_unset", run_plan, job, leads=None)
    refused("value_not_finite", run_plan, job, part_mesh=(np.full((4, 3), nan), np.array([[0, 1, 2]])))
    with pytest.raises(MachineError, match="positive"):
        run_plan(job, feed=0.0)
    # a park position that names no value for a joint: the table may not turn anywhere
    d = example_dict()
    del d["chain"]["park"]["carriage1"]
    m = wc.MachineDef.from_dict(d)
    refused("value_unset", wg._geo(Chain.from_dict(m.chain)).park_q, None)
    # the exporter's own inputs
    rows = np.array([[0.0, 500.0, 0.0, 500.0], [100.0, 500.0, 100.0, 500.0]])
    park = (0.0, 1800.0, 0.0, 1800.0)

    def cnc(code, **kw):
        a = dict(samples=rows, table_deg=0.0, park=park, lead_in=0.0, lead_out=0.0)
        a.update(kw)
        with pytest.raises(wc.WireSawError) as e:
            wc.plan_job(wc.WireJob("x", [wc.RuledSetup(**a)], feed=FEED), machine)
        assert e.value.refusal is not None and e.value.refusal.code == code, e.value
    cnc("value_unset", table_deg=None)
    cnc("value_unset", park=None)
    cnc("value_not_finite", table_deg=nan)
    cnc("value_not_finite", park=(0.0, nan, 0.0, 1800.0))
    cnc("value_not_finite", samples=np.array([[0.0, 500.0, 0.0, nan], [100.0, 500.0, 100.0, 500.0]]))
    with pytest.raises(wc.WireSawError) as e:              # a NaN row no longer slips through the xyuv planner
        wc.plan_job(wc.WireJob("x", [wc.RuledSetup(np.array([[0.0, nan, 0.0, 5.0], [9.0, 5.0, 9.0, 5.0]]))],
                               feed=FEED), wc.MachineDef(name="u", layout="xyuv", carriage_spacing=1200.0, axes={
                                   "trolley": "X", "height": "Y", "trolley2": "U", "height2": "V"}))
    assert e.value.refusal.code == "value_not_finite"


def test_plan_without_leads_or_with_refused_leads_is_refused(job):
    gp = run_plan(job, leads={})
    assert codes(gp.refusals) == ["value_unset"] and not gp.ok and gp.sweeps == []
    with pytest.raises(MachineRefused) as e:
        wg.write_checked(gp)
    assert e.value.refusal.code == "value_unset"
    from lithocam.wireplan._common import Refusal
    from lithocam.wireplan.leads import LeadResult
    closed = Group(0, [0], True, job["group"].rulings)
    gp = run_plan(job, groups=[closed], leads={0: LeadResult(None, None, True, Refusal("lead_not_found", "none"))})
    assert codes(gp.refusals) == ["closed_interior"]
    gp = run_plan(job, leads={0: LeadResult(None, None, False, Refusal("lead_gouges_part", "the lead cuts"))})
    assert codes(gp.refusals) == ["lead_gouges_part"] and gp.refusals[0].detail["group"] == 0


# ---------------------------------------------------------------- collision checks
@needs_hull
def test_acceptance_planar_profile_sweep_passes_every_check_and_reads_back(job, accepted):
    gp, (texts, rb) = accepted
    assert gp.ok and gp.refusals == [] and len(gp.sweeps) == 1
    s = gp.sweeps[0]
    assert s.table_deg == 330.0 and abs(s.max_tilt_deg - 5.0) < 1e-6 and s.max_yaw_deg < 1e-6
    assert s.kinds[0] == "lead_in" and s.kinds[-1] == "lead_out" and len(s.rows) == len(job["group"].rulings) + 2
    assert [e["feasible"] for e in gp.evaluated[0]] == [False, False, True, True]
    # every check ran and reports its numbers
    rep = s.report
    assert rep["chord"]["least_distance_mm"] >= rep["chord"]["needed_mm"]
    assert rep["wire_fixture"]["least_distance_mm"] >= rep["wire_fixture"]["needed_mm"]
    assert rep["end_zones"]["least_distance_mm"] >= rep["end_zones"]["needed_mm"]
    assert set(rep["frame"]) == {"column0", "carriage0", "column1", "carriage1"}
    assert all(v["clear"] for v in rep["frame"].values())
    assert rep["bow"] == rep["lag"] == "not modelled, not compensated"
    assert gp.turn["ok"] and gp.turn["fixtures_in_volume"] and gp.turn["radius_mm"] > 860.0
    # no move is posted unchecked: the two rapids of the job were planned and proven, and nothing is flagged away
    assert "rapids_not_checked" not in gp.flags and "start" in gp.flags
    assert [t.name for t in gp.transits] == ["from the park position to the lead-in of group 0",
                                             "from the lead-out of group 0 to the park position"]
    assert [t.path for t in gp.transits] == ["travel, then heights", "heights, then travel"]
    assert gp.transits[1].tried[0]["path"] == "travel, then heights" and gp.transits[1].tried[0]["body"] == "the wire"
    assert all(b["least_distance_mm"] >= 20.0 for t in gp.transits for b in t.blocks)
    assert np.allclose(gp.transits[0].waypoints[-1], s.rows[0, :4]) and np.allclose(
        gp.transits[1].waypoints[-1], gp.park_words)
    # the planned wire lies on every ruling moved by the wire radius, by the chain's forward kinematics
    for k in range(len(s.rows)):
        a, u = s.lines[k, 0], s.lines[k, 1] - s.lines[k, 0]
        u = u / np.linalg.norm(u)
        assert max(np.linalg.norm(np.cross(e - a, u)) for e in s.ends[k]) < 1e-9
        assert chain_ok(job["chain"], s.joints[k])
    # the program: park, table, position, wire on, the rows, wire off; and the read-back
    assert len(texts) == 1 and rb.ok and rb.rows == len(s.rows) and rb.max_error <= rb.tolerance == 0.002
    assert rb.lines[0].startswith("PASS")
    body = [ln.split(" ", 1)[1] for ln in texts[0].splitlines() if ln.startswith("N")]
    park = "G0 X-2800.000 Y1800.000 U-2800.000 V1800.000"
    assert body[:4] == ["G21 G90 G94", "M8", park, "G0 C330.000"]
    on = body.index("M3")
    assert body[on - 1] == "G0 X{:.3f} Y{:.3f} U{:.3f} V{:.3f}".format(*s.rows[0, :4])
    assert all(ln.startswith("G0 ") for ln in body[4:on]) and on - 4 == len(gp.transits[0].blocks)
    assert sum(ln.startswith("G1 ") for ln in body) == len(s.rows) - 1
    # the program ends where it starts: at the park position; the start is the operator's stated precondition
    # (alpha banner at line 2 since de0267a shifts PRECONDITION to line 3)
    from lithocam import post
    assert body[-3:] == [park, "M9", "M30"] and body[body.index("M5") + 1].startswith("G0 ")
    assert post.ALPHA_BANNER in texts[0].splitlines()[2]
    head = texts[0].splitlines()[3]
    assert head.startswith("(PRECONDITION: start with the machine at the park position X-2800.000 Y1800.000")
    assert "The first move to it is not checked" in head
    assert all(ln.endswith(" F60") for ln in body if ln.startswith("G1 "))
    assert all(" C" not in ln for ln in body if ln.startswith("G1 "))          # the table stands still in the cut
    assert "PLACEHOLDER machine" in gp.summary() and "every check passed" in gp.summary()
    json.dumps(gp.to_dict())


def chain_ok(chain, q):
    return chain.check_limits(q) is None


@needs_hull
def test_tampered_program_fails_the_read_back(accepted):
    gp, (texts, rb) = accepted
    lines = texts[0].splitlines()
    cut = [i for i, ln in enumerate(lines) if " G1 " in ln]
    k = cut[len(cut) // 2]

    def with_line(i, new):
        return "\n".join(lines[:i] + [new] + lines[i + 1:]) + "\n"

    def bump(letter, by):
        m = re.search(r"\b" + letter + r"(-?\d+\.\d+)", lines[k])
        return with_line(k, lines[k].replace(m.group(0), "{}{:.3f}".format(letter, float(m.group(1)) + by)))
    assert wg.readback(gp, texts).ok
    for letter in "XYUV":
        bad = wg.readback(gp, [bump(letter, 0.01)])
        assert not bad.ok and any("row" in ln and ln.startswith("FAIL") for ln in bad.lines), letter
        assert wg.readback(gp, [bump(letter, 0.001)]).ok          # one unit of the last decimal is the tolerance
    bad = wg.readback(gp, [with_line(k, lines[k] + " C331.000")])                    # the table inside the cut
    assert not bad.ok and bad.refusal is not None and bad.refusal.code == "table_move_in_cut"
    t = next(i for i, ln in enumerate(lines) if "G0 C330.000" in ln)
    bad = wg.readback(gp, [with_line(t, lines[t].replace("C330.000", "C331.000"))])  # the wrong table angle
    assert not bad.ok and bad.max_error > 1.0
    p = next(i for i, ln in enumerate(lines) if "G0 X-2800.000" in ln)
    bad = wg.readback(gp, [with_line(p, lines[p].replace("X-2800.000", "X-1800.000"))])
    assert not bad.ok and any("park" in ln for ln in bad.lines)                      # the table turns off the park
    for word in ("G91", "G20", "G92 X0", "G28", "M7", "G1 A5 F60", "G1 Z5 F60"):
        bad = wg.readback(gp, ["\n".join(lines[:k] + [word] + lines[k:]) + "\n"])
        assert not bad.ok and bad.refusal.code == "gcode_not_modelled", word
        assert bad.refusal.detail["line"] == k + 1
    bad = wg.readback(gp, ["\n".join(lines[:k] + lines[k + 1:]) + "\n"])             # a row is gone
    assert not bad.ok
    bad = wg.readback(gp, ["\n".join(ln for ln in lines if not ln.endswith(" M3")) + "\n"])
    assert not bad.ok and "wire start" in bad.lines[0]
    extra = "G0 X0.000 Y300.000 U0.000 V300.000"                                     # a rapid through the block
    bad = wg.readback(gp, ["\n".join(lines[:t + 1] + [extra] + lines[t + 1:]) + "\n"])
    assert not bad.ok and any("motion blocks" in ln for ln in bad.lines)
    bad = wg.readback(gp, [texts[0] + extra + "\n"])                                 # motion after the program end
    assert not bad.ok and bad.refusal.code == "gcode_not_modelled"
    bad = wg.readback(gp, ["\n".join(lines[:t] + ["M3"] + lines[t:]) + "\n"])        # the wire runs in the turn
    assert not bad.ok and any("the table turns with the wire running" in ln for ln in bad.lines)
    bad = wg.readback(gp, ["\n".join(lines[:k] + ["M5"] + lines[k:] + ["M5"]) + "\n"])
    assert not bad.ok and any("a cutting block with the wire stopped" in ln for ln in bad.lines)
    m = re.search(r"V(-?\d+\.\d+)", lines[k])                                        # a carriage past its travel
    bad = wg.readback(gp, [with_line(k, lines[k].replace(m.group(0), "V1900.000"))])
    assert not bad.ok and any("carriage1" in ln and "outside its travel" in ln for ln in bad.lines)


@needs_hull
def test_read_back_compares_feed_wire_drive_water_and_stops(accepted):
    """Words that move no axis: a changed feed, a wire speed word, a coolant change, a dwell or a stop that the plan
    does not hold fails the read-back."""
    gp, (texts, _) = accepted
    lines = texts[0].splitlines()
    cut = [i for i, ln in enumerate(lines) if " G1 " in ln]
    k = cut[len(cut) // 2]

    def fails(new, word):
        bad = wg.readback(gp, ["\n".join(new) + "\n"])
        assert not bad.ok and any(word in ln for ln in bad.lines), (word, bad.lines)
    fails([ln.replace("F60", "F600") if i == k else ln for i, ln in enumerate(lines)], "F600")
    fails([ln.replace("F60", "F6000") for ln in lines], "F6000")
    fails([ln.replace("F60", "F0.001") for ln in lines], "F0.001")
    fails([ln.replace("F60", "F60.01") if i == k else ln for i, ln in enumerate(lines)], "F60.01")
    assert wg.readback(gp, ["\n".join(ln.replace("F60", "F60.001") for ln in lines) + "\n"]).ok   # its rounding
    fails([ln + " S0" if ln.endswith(" M3") else ln for ln in lines], "M3 S0")
    fails([ln + " S99999" if i == k else ln for i, ln in enumerate(lines)], "S99999")
    fails(lines[:k] + ["M9"] + lines[k:], "(M9)")
    fails([ln for ln in lines if not ln.endswith(" M8")], "M8")
    fails(lines[:k] + ["G4 P600"] + lines[k:], "G4 P600")
    fails(lines[:k] + ["M0"] + lines[k:], "(M0)")
    fails(lines[:k] + ["M5", "M3"] + lines[k:], "(M5)")                              # the wire stopped and restarted
    fails([ln.replace(" G1 ", " G0 ") if i == k else ln for i, ln in enumerate(lines)], "G0")
    fails(lines + ["M3"], "M3")                                                      # a block after the end


@needs_hull
def test_read_back_compares_the_wire_with_the_planned_ruling(accepted):
    """A mapping error would put the same wrong rows into the plan and into the program. The read-back also holds
    the wire of the posted words against the ruling itself, moved by the wire radius along its kerf normal."""
    gp, (texts, rb) = accepted
    assert "of the planned rulings" in rb.lines[-1]
    wrong = copy.deepcopy(gp)
    s = wrong.sweeps[0]
    s.rows[:, 1] += 0.05                           # as if the mapping had put carriage 0 one twentieth of a mm high
    s.ends = np.array([wg.wire_from_words(dict(zip("XYUVC", row)), gp.machine, gp.chain, gp.part_on_table)
                       for row in s.rows])
    wrong.job.setups[0].samples = s.rows[:, :4].copy()
    wrong.cnc = wc.plan_job(wrong.job, gp.machine)
    bad = wg.readback(wrong, wc.gcode_files(wrong.cnc))
    assert not bad.ok and all("off the planned ruling moved by the wire radius" in ln for ln in bad.lines)
    assert len(bad.lines) == len(s.rows)           # every row, and nothing else, fails: plan and program agree


def rapid_clearance(text, sdf):
    """The least distance of the stopped wire's centre line from `sdf` (part frame) over every rapid block of a
    program for the example machine, by the test's own arithmetic from the words: the wire ends are (X, -2000, Y)
    and (U, 2000, V) from the table axis, turned back by C and placed by PLACE. Every block is sampled along the
    straight move and with its axes out of step (each word at either end value). The first motion block starts
    from the park position (the stated precondition); table turns are left to the table turn check."""
    back = np.linalg.inv(PLACE)
    cur, mode, prev, worst, n = {}, None, None, math.inf, 0
    for ln in text.splitlines():
        body = re.sub(r"\(.*?\)", "", ln)
        moved = False
        for L, v in re.findall(r"([A-Z])(-?\d+\.?\d*)", body):
            if L == "G" and float(v) in (0.0, 1.0):
                mode = int(float(v))
            elif L in "XYUVC":
                cur[L], moved = float(v), True
        if not moved:
            continue
        if mode == 0 and prev is not None and len(prev) == 5 and prev["C"] == cur["C"]:
            n += 1
            mixes = [(a, a, a, a) for a in np.linspace(0.0, 1.0, 41)] + \
                    [(a, b, c, d) for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1)]
            for mix in mixes:
                w = {L: prev[L] + f * (cur[L] - prev[L]) for L, f in zip("XYUV", mix)}
                R = rz(-cur["C"])[:3, :3]
                e0 = back[:3, :3] @ (R @ np.array([w["X"], -2000.0, w["Y"]])) + back[:3, 3]
                e1 = back[:3, :3] @ (R @ np.array([w["U"], 2000.0, w["V"]])) + back[:3, 3]
                Q = e0 + np.linspace(0.0, 1.0, 401)[:, None] * (e1 - e0)
                worst = min(worst, float(np.min(sdf(Q))))
        prev = dict(cur)
    return worst, n


@needs_hull
def test_every_rapid_is_checked_and_a_blocked_one_is_replanned(job, accepted):
    """The reviewer's three cases: a sweep that starts on the far side of the block, two sweeps at one table angle,
    and a tall post between the park position and the block. Each rapid is planned, proven and posted; the test
    samples the posted program with its own arithmetic."""
    machine, chain = job["machine"], job["chain"]
    lo, hi = [STOCK[k] for k in ("xmin", "ymin", "zmin")], [STOCK[k] for k in ("xmax", "ymax", "zmax")]
    stock = box_sdf(lo, hi)
    need = machine.wire_radius + 20.0                # the wire's surface keeps the clearance of rules().sweep
    d, n = rapid_clearance(accepted[1][0][0], stock)
    assert d >= need

    def planned(g, **kw):
        V, F = part_mesh(g)
        psdf = mesh_sdf(V, F)
        return run_plan({"machine": machine, "chain": chain, "group": g, "mesh": (V, F), "psdf": psdf,
                         "order": [0], "leads": leads_of(g, machine, psdf)}, **kw)
    # 1. the sweep runs from +x to -x: its lead-in lies beyond the block as seen from the park position
    rev = planned(profile(tilt_deg=5.0, x=(300.0, -300.0)))
    assert rev.ok and rev.sweeps[0].rows[0, 0] > 300.0            # the first row is on the far side
    d, n = rapid_clearance(wg.write_checked(rev)[0][0], stock)
    assert d >= need, "a posted rapid takes the wire to {:.1f} mm from the stock".format(d)
    assert n == 15 and [t.path for t in rev.transits] == ["travel, then heights", "travel, then heights"]
    assert rapid_clearance(accepted[1][0][0], stock)[1] == sum(len(t.blocks) for t in accepted[0].transits)
    # 2. two sweeps at one table angle: from the lead-out of the first straight to the lead-in of the second the
    #    wire would cross the stone that the first cut left
    ga, gb = profile(tilt_deg=5.0, zc=400.0, gid=0), profile(tilt_deg=5.0, zc=300.0, gid=1)
    V, F = part_mesh(gb)
    psdf = mesh_sdf(V, F)
    two = wg.plan(groups=[ga, gb], order=[0, 1], leads={0: leads_of(ga, machine, psdf), 1: leads_of(gb, machine, psdf)},
                  machine=machine, chain=chain, part_on_table=PLACE, rules=rules(), stock=STOCK, part_mesh=(V, F),
                  fixture_sdf=clamp(), feed=FEED)
    assert two.ok and [t.name for t in two.transits][1] == "from the lead-out of group 0 to the lead-in of group 1"
    mid = two.transits[1]
    assert mid.path == "retract to the park heights, travel, descend"
    assert [x["path"] for x in mid.tried] == ["travel, then heights", "heights, then travel"]
    assert all(x["body"] == "the wire" and x["obstacle"] in ("the stone", "the part") for x in mid.tried)
    tan5 = math.tan(math.radians(5.0))

    def left_after_cut_0(Q):          # inside the stock and below the first cut's surface (its sign is what counts)
        surf = 400.0 + np.sqrt(2000.0 ** 2 - np.clip(Q[:, 0], -300.0, 300.0) ** 2) - 2000.0 + Q[:, 1] * tan5
        return np.maximum(stock(Q), Q[:, 2] - surf)
    text = wg.write_checked(two)[0][0]
    assert rapid_clearance(text, stock)[0] >= need and rapid_clearance(text, left_after_cut_0)[0] > machine.wire_radius
    # 3. a post 1.5 m tall on the table, between the park position and the block
    plo, phi = np.array([-700.0, -100.0, 0.0]), np.array([-600.0, 100.0, 1500.0])
    post = box_sdf(plo, phi)
    post.box = (plo, phi)
    tall = run_plan(job, fixture_sdf=post)
    assert tall.ok
    in_part = np.linalg.inv(PLACE)
    text = wg.write_checked(tall)[0][0]
    d, _ = rapid_clearance(text, lambda Q: post(Q @ PLACE[:3, :3].T + PLACE[:3, 3]))
    assert d >= need and rapid_clearance(text, stock)[0] >= need and in_part.shape == (4, 4)


@needs_hull
def test_rapid_with_no_clear_path_is_refused_and_nothing_is_posted(job, accepted):
    machine, chain = job["machine"], job["chain"]
    stone = box_sdf([STOCK[k] for k in ("xmin", "ymin", "zmin")], [STOCK[k] for k in ("xmax", "ymax", "zmax")])
    park = accepted[0].park_words
    row0 = accepted[0].sweeps[0].rows[0, :4]
    # a wall across the rail, higher than the park heights, between the park position and the block (the frame
    # of the rail at table angle 330, given in the table frame): no path over it, round it or under it
    rail = box_sdf([-1500.0, -3000.0, 0.0], [-1400.0, 3000.0, 3500.0])

    def wall(Q):
        return rail(np.atleast_2d(Q) @ rz(330.0)[:3, :3].T)
    tr, ref = wg.plan_transit(chain, machine, park, row0, 330.0, PLACE, stone, job["psdf"], wall, rules(),
                              "from the park position to the lead-in of group 0", (park[1], park[3]))
    assert tr is None and ref.code == "collision" and "from the park position to the lead-in of group 0" in ref.reason
    assert ref.detail["move"] == "from the park position to the lead-in of group 0"
    # two paths: from the park heights the retract is the same path as travel, then heights
    assert [t["path"] for t in ref.detail["tried"]] == list(wg.PATHS[:2])
    assert all(t["obstacle"] == "a fixture" and t["distance"] < t["needed"] for t in ref.detail["tried"])
    # the same move with the wall gone is planned; a start below the wire tilt a block may take is cut in two
    tr, ref = wg.plan_transit(chain, machine, park, row0, 330.0, PLACE, stone, job["psdf"], clamp(), rules(),
                              "x", (park[1], park[3]))
    assert ref is None and [b["kind"] for b in tr.blocks] == ["travel"] * 5 + ["heights"] * 2
    # the plan: the sweep itself is clear of the wall, the two rapids are not; the wall has no box either, so the
    # table turn cannot be checked against it. Nothing is posted.
    gp = run_plan(job, fixture_sdf=wall)
    assert codes(gp.refusals) == ["fixture_not_checked", "collision", "collision"] and not gp.ok and gp.cnc is None
    assert [r.detail["move"] for r in gp.refusals[1:]] == ["from the park position to the lead-in of group 0",
                                                          "from the lead-out of group 0 to the park position"]
    assert gp.transits == [] and "rapids_not_checked" not in gp.flags
    with pytest.raises(MachineRefused):
        wg.write_checked(gp)


@needs_hull
def test_swept_hulls_are_verified():
    """A body moved along its own axis gives collinear points; lithocam.wireplan.hull then sometimes returns a
    plane that cuts the body. The gantry checks build their hulls through a routine that leaves such points out and
    verifies the result."""
    rng = np.random.default_rng(1)
    th = 2 * math.pi * np.arange(24) / 24
    ring = np.c_[np.zeros(24), 300 * np.cos(th), 300 * np.sin(th)]
    wheel = np.vstack([ring + [-30, 0, 0], ring + [30, 0, 0]])
    for _ in range(400):
        off, d = rng.uniform(-3000, 3000, 3), rng.uniform(100, 600)
        pts = np.vstack([wheel + off, wheel + off + [d, 0, 0]])
        h = wg._hull(pts, [d, 0, 0])
        assert float(h.outside_by(pts).max()) < 1e-2 and abs(h.volume() - (60 + d) * 12 * 300 ** 2 * math.sin(
            math.pi / 12)) < 1e-3 * h.volume()
    # a flat, level cut: every carriage body moves along the rail, along its own edges
    machine, chain = example()
    flat = profile(rad=1e7)
    ax = wg.sweep_axes(flat, None, machine, chain, 0.0, np.eye(4))
    stone = box_sdf([STOCK[k] for k in ("xmin", "ymin", "zmin")], [STOCK[k] for k in ("xmax", "ymax", "zmax")])
    assert wg.check_sweep(ax, chain, stone, None, clamp(), rules())[1:] == [] and all(
        v["clear"] for v in ax.report["frame"].values())
    wall = box_sdf([-400.0, 1650.0, 0.0], [400.0, 1750.0, 900.0])
    assert "frame_hits_fixture" in codes(wg.check_sweep(ax, chain, stone, None, wall, rules()))


def test_a_bool_is_not_a_number_and_decimals_is_a_whole_number():
    machine, chain = example()
    g = profile()
    r0 = g.rulings[0]

    def refused(fn, *a, **k):
        with pytest.raises((MachineRefused, wc.WireSawError)) as e:
            fn(*a, **k)
        assert e.value.refusal is not None and e.value.refusal.code == "value_not_finite", e.value
    place = np.eye(4).tolist()
    place[0][3] = True
    refused(wg.wire_ends, r0.p0, r0.p1, r0.normal, machine.wire_radius, 0.0, place, chain)
    refused(wg.sweep_axes, g, None, machine, chain, 0.0, place)
    refused(wg.sweep_axes, g, None, machine, chain, True, np.eye(4))
    refused(wg.sweep_axes, g, None, machine, chain, [True] * len(g.rulings), np.eye(4))
    refused(wg.wire_ends, [r0.p0[0], r0.p0[1], True], r0.p1, r0.normal, machine.wire_radius, 0.0, np.eye(4), chain)
    refused(wg.wire_ends, r0.p0, r0.p1, [0.0, True, 0.0], machine.wire_radius, 0.0, np.eye(4), chain)
    refused(wg.plan_transit, chain, machine, (0.0, True, 0.0, 500.0), (0.0, 600.0, 0.0, 600.0), 0.0, np.eye(4), None,
            None, None, rules(), "x", (1800.0, 1800.0))
    d = example_dict()
    for key in ("trolley", "height"):
        refused(wc.MachineDef.from_dict, dict(d, limits=dict(d["limits"], **{key: [True, 1800.0]})))
    refused(wc.MachineDef.from_dict, dict(d, limits=dict(d["limits"], height="0 to 1800")))
    for bad in (float("nan"), float("inf"), True, 3.5, "3"):
        refused(wc.MachineDef.from_dict, dict(d, decimals=bad))
    refused(wc.MachineDef.from_dict, dict(json.loads((ROOT / "examples" / "wiresaw_machines" / "generic_xy.json")
                                                    .read_text(encoding="utf-8")), decimals=float("nan")))
    assert wc.MachineDef.from_dict(dict(d, decimals=4)).decimals == 4


@needs_hull
def test_plan_and_program_are_deterministic(job, accepted):
    gp, (texts, _) = accepted
    again = run_plan(job)
    assert json.dumps(again.to_dict(), sort_keys=True) == json.dumps(gp.to_dict(), sort_keys=True)
    assert wg.write_checked(again)[0] == texts
    # a split program restarts at the last row and still reads back
    import dataclasses
    small = dataclasses.replace(job["machine"], max_lines=22)
    sp = run_plan(job, machine=small, order=[0])       # the group ids alone: the stone is then the stock box
    parts, rb = wg.write_checked(sp)
    assert len(parts) >= 2 and rb.ok and rb.rows == len(sp.sweeps[0].rows)


@needs_hull
def test_no_fixture_and_no_part_mesh_are_refused(job, accepted):
    gp, _ = accepted
    s = copy.deepcopy(gp.sweeps[0])                    # check_sweep writes its numbers into the sweep's report
    stone = box_sdf([STOCK[k] for k in ("xmin", "ymin", "zmin")], [STOCK[k] for k in ("xmax", "ymax", "zmax")])
    assert wg.check_sweep(s, job["chain"], stone, job["psdf"], clamp(), rules()) == []
    refs = wg.check_sweep(s, job["chain"], stone, job["psdf"], None, rules())
    assert codes(refs) == ["fixture_not_checked"]
    refs = wg.check_sweep(s, job["chain"], stone, None, clamp(), rules())
    assert codes(refs) == ["sag_not_checked"]
    refs = wg.check_sweep(s, job["chain"], None, job["psdf"], clamp(), rules())
    assert codes(refs) == ["collision_not_checked"]
    # the plan says each once and still runs every other check of the sweep; nothing is posted
    bare = run_plan(job, fixture_sdf=None, part_mesh=None, rules=rules(table_candidates_deg=()))
    assert codes(bare.refusals) == ["sag_not_checked", "fixture_not_checked"] and not bare.ok and bare.cnc is None
    assert len(bare.sweeps) == 1 and bare.sweeps[0].table_deg == 330.0
    assert "chord" not in bare.sweeps[0].report and all(v["clear"] for v in bare.sweeps[0].report["frame"].values())
    with pytest.raises(MachineRefused) as e:
        wg.write_checked(bare)
    assert e.value.refusal.code == "sag_not_checked"


@needs_hull
def test_wheel_inside_the_block_and_stone_in_the_end_margins(job):
    """A machine whose columns stand 1400 mm apart, and a block 2000 mm long along the wire around a part 1000 mm
    long: both wheels run inside waste stone, and the stone fills the wire up to the wheels."""
    d = example_dict()
    d["carriage_spacing"] = 1400.0
    for L in d["chain"]["links"]:
        if L["name"] in ("column0", "column1"):
            L["joint"]["origin"]["xyz"][1] = -700.0 if L["name"] == "column0" else 700.0
        if L["name"] == "table":
            L["bodies"][0]["size"] = [500.0, 200.0]          # a turntable that fits between the narrow columns
    narrow = wc.MachineDef.from_dict(d)
    stop = box_sdf([320.0, -60.0, 0.0], [380.0, 60.0, 120.0])        # a low stop beside the block, table frame
    chain = Chain.from_dict(narrow.chain)
    g = profile(y=(-500.0, 500.0))
    ax = wg.sweep_axes(g, None, narrow, chain, 0.0, np.eye(4))
    assert ax.refusals == []
    big = box_sdf([-300.0, -1000.0, 0.0], [300.0, 1000.0, 500.0])
    refs = wg.check_sweep(ax, chain, big, job_psdf(g), stop, rules())
    assert "frame_hits_stone" in codes(refs) and "wire_span_short" in codes(refs)
    hits = [r for r in refs if r.code == "frame_hits_stone"]
    assert {b for r in hits for b in r.detail["bodies"]} >= {"carriage0.wheel", "carriage1.wheel"}
    assert all(r.detail["value"] < 0.0 and r.detail["limit"] == 20.0 for r in hits)
    assert "frame_hits_part" not in codes(refs)              # the wheels stand 200 mm past the ends of the part
    short = next(r for r in refs if r.code == "wire_span_short")
    assert short.detail["end_margins"] == [400.0, 400.0] and short.detail["value"] < short.detail["limit"]
    # the stone that ends before the end margins passes both
    fits = box_sdf([-300.0, -250.0, 0.0], [300.0, 250.0, 500.0])
    small = profile(y=(-250.0, 250.0))
    ax = wg.sweep_axes(small, None, narrow, chain, 0.0, np.eye(4))
    refs = wg.check_sweep(ax, chain, fits, job_psdf(small), stop, rules())
    assert refs == []
    # a job may ask for a larger margin, never a smaller one
    refs = wg.check_sweep(ax, chain, fits, job_psdf(small), stop, rules(end_margins=(460.0, 400.0)))
    assert codes(refs) == ["wire_span_short"]
    with pytest.raises(MachineError, match="never for less"):
        wg.check_sweep(ax, chain, fits, job_psdf(small), stop, rules(end_margins=(100.0, 400.0)))


def job_psdf(g):
    return mesh_sdf(*part_mesh(g))


@needs_hull
def test_wire_and_frame_against_part_and_fixtures(job):
    machine, chain = job["machine"], job["chain"]
    stone = box_sdf([STOCK[k] for k in ("xmin", "ymin", "zmin")], [STOCK[k] for k in ("xmax", "ymax", "zmax")])
    # too few rulings on the arc: between them the wire cuts the chord, deeper than the tolerance allows
    coarse = profile(n=3, rad=700.0)
    fine_part = job_psdf(profile(n=41, rad=700.0))
    ax = wg.sweep_axes(coarse, None, machine, chain, 0.0, np.eye(4))
    refs = wg.check_sweep(ax, chain, stone, fine_part, clamp(), rules())
    sag = next(r for r in refs if r.code == "wire_sags_into_part")
    assert sag.detail["value"] < sag.detail["limit"] and 0.0 < sag.detail["row"] < 2.0
    assert ax.report["chord"]["least_distance_mm"] == sag.detail["value"]
    # a post on the table in the wire's way, and a wall where the carriage runs
    g = profile()
    ax = wg.sweep_axes(g, None, machine, chain, 0.0, np.eye(4))
    post = box_sdf([-50.0, 900.0, 0.0], [50.0, 1000.0, 600.0])
    refs = wg.check_sweep(ax, chain, stone, job_psdf(g), post, rules())
    assert codes(refs) == ["wire_hits_fixture"] and refs[0].detail["value"] < refs[0].detail["limit"]
    wall = box_sdf([-400.0, 1650.0, 0.0], [400.0, 1750.0, 900.0])
    refs = wg.check_sweep(ax, chain, stone, job_psdf(g), wall, rules())
    assert "frame_hits_fixture" in codes(refs)
    hit = next(r for r in refs if r.code == "frame_hits_fixture")
    assert any(b.startswith("carriage1.") for b in hit.detail["bodies"])
    # the wire through the table top: the table of the chain is an obstacle without being named a fixture
    low = wg.sweep_axes(profile(zc=5.0, rad=1e6), None, machine, chain, 0.0, np.eye(4))
    refs = wg.check_sweep(low, chain, stone, None, clamp(), rules())
    assert "wire_hits_fixture" in codes(refs)


@needs_hull
def test_fixture_turns_with_the_table(job, accepted):
    """The fixture is given in the table frame. With the table at 330 degrees a block is put, by hand arithmetic,
    where wheel 1 runs: it must be found there, and not when it stands 1.5 m along the rail."""
    s = copy.deepcopy(accepted[0].sweeps[0])
    assert s.table_deg == 330.0
    x1, h1, c = s.rows[len(s.rows) // 2, 2], s.rows[len(s.rows) // 2, 3], s.rows[0, 4]
    back = rz(-c)[:3, :3]                      # from the frame of the rail at the table axis to the table frame
    stone = box_sdf([STOCK[k] for k in ("xmin", "ymin", "zmin")], [STOCK[k] for k in ("xmax", "ymax", "zmax")])
    at_wheel = back @ np.array([x1, 2000.0, h1 + 300.0])           # the wheel centre: 300 above the wire end
    refs = wg.check_sweep(s, job["chain"], stone, job["psdf"], box_sdf(at_wheel - 50.0, at_wheel + 50.0), rules())
    hit = [r for r in refs if r.code == "frame_hits_fixture"]
    assert codes(refs) == ["frame_hits_fixture"] and "carriage1.wheel" in hit[0].detail["bodies"]
    away = back @ np.array([x1 + 1500.0, 2000.0, h1 + 300.0])
    assert wg.check_sweep(s, job["chain"], stone, job["psdf"], box_sdf(away - 50.0, away + 50.0), rules()) == []
    r3 = s.rows[3]                             # on the wire of row 3, one fifth of the way from column 0
    in_wire = back @ np.array([r3[0] + 0.2 * (r3[2] - r3[0]), -1200.0, r3[1] + 0.2 * (r3[3] - r3[1])])
    refs = wg.check_sweep(s, job["chain"], stone, job["psdf"], box_sdf(in_wire - 20.0, in_wire + 20.0), rules())
    assert codes(refs) == ["wire_hits_fixture"] and abs(refs[0].detail["row"] - 3.0) <= 1.0


@needs_hull
def test_table_turn_is_checked_at_the_park_position(job):
    machine, chain = job["machine"], job["chain"]
    ref, rep = wg.table_turn_check(chain, PLACE, corners(), rules(), machine.wire_radius)
    assert ref is None and rep["ok"] and rep["park"]["trolley"] == 2800.0 and not rep["fixtures_in_volume"]
    # the turntable disc is wider than the block here; its 24-sided polygon is drawn around the circle
    assert abs(rep["radius_mm"] - 1000.0 / math.cos(math.pi / 24)) < 1e-6
    # parked under the wire with the carriages low, the wire and the wheels stand in the turning volume
    low = rules(park={"trolley": 0.0, "carriage0": 300.0, "column1": 0.0, "carriage1": 300.0})
    ref, rep = wg.table_turn_check(chain, PLACE, corners(), low, machine.wire_radius)
    assert ref.code == "table_turn_blocked" and not rep["ok"]
    assert "wire" in [b["body"] for b in ref.detail["bodies"]]
    # a block as large as the EXAMPLE maximum turns only with the trolley drawn back
    big = corners({"xmin": -1300.0, "xmax": 1300.0, "ymin": -1300.0, "ymax": 1300.0, "zmin": 0.0, "zmax": 1500.0})
    ref, _ = wg.table_turn_check(chain, np.eye(4), big, rules(), machine.wire_radius)
    assert ref is None
    up = rules(park={"trolley": 0.0, "carriage0": 1800.0, "column1": 0.0, "carriage1": 1800.0})
    ref, _ = wg.table_turn_check(chain, np.eye(4), big, up, machine.wire_radius)
    assert ref.code == "table_turn_blocked" and ref.detail["radius"] > 1800.0
    assert any(b["body"].endswith(".wheel") for b in ref.detail["bodies"])
    # a park value outside a joint's travel is a travel refusal, and the plan carries a blocked turn
    out = rules(park={"trolley": 5000.0, "carriage0": 1800.0, "column1": 0.0, "carriage1": 1800.0})
    ref, _ = wg.table_turn_check(chain, PLACE, corners(), out, machine.wire_radius)
    assert ref.code == "travel_limit" and ref.detail["joint"] == "trolley"
    gp = run_plan(job, rules=low)
    assert "table_turn_blocked" in codes(gp.refusals) and gp.cnc is None and not gp.ok


# ---------------------------------------------------------------- the wire saw's program reader
def _xy():
    m = wc.MachineDef(name="t_xy", layout="xy", axes={"trolley": "X", "height": "Y"}, wire_diameter=8.0,
                      arc_plane="G17", decimals=4)
    m.validate()
    return m


def test_reader_refuses_words_it_does_not_model():
    mc = _xy()
    prof = wc.Profile((0.0, 0.0), [wc.Seg((100.0, 0.0)), wc.Seg((150.0, 50.0), (100.0, 50.0), True)])
    text = wc.write_gcode(wc.WireJob("p", [wc.Setup2D(prof, waste="left")], feed=40.0), mc)[0]
    assert len(wc.gcode_positions(text, mc)) > 3
    wc.check_program(text, mc)
    lines = text.splitlines()
    first = next(i for i, ln in enumerate(lines) if ln.startswith("G1"))
    words = wc.readback_words(mc)
    assert 91.0 not in words["g"] and 20.0 not in words["g"] and 92.0 not in words["g"] and 93.0 not in words["g"]
    assert {0.0, 1.0, 2.0, 3.0, 17.0, 21.0, 90.0, 94.0} <= set(words["g"]) and words["work_offsets"] == []
    for word in ("G91", "G20", "G92 X0 Y0", "G28", "G53", "G93", "G18", "G81", "G1.5", "M7", "M98 P10", "T1", "H2",
                 "G1 Z5 F40", "G1 X1 X2 F40", "G0 G1 X1 F40", "G54", "#100=5", "G1 X[1+2] F40", "P5", "D1", "I5",
                 "G4 X5 P1"):
        bad = "\n".join(lines[:first] + [word] + lines[first:])
        for fn in (wc.gcode_positions, wc.check_program):
            with pytest.raises(wc.ProgramError) as e:
                fn(bad, mc)
            assert e.value.refusal.code == "gcode_not_modelled", word
            assert e.value.refusal.detail["line"] == first + 1 and e.value.refusal.detail["block"] == word
    for ok in ("G4 P2", "(a comment)", "M0", "G90", "G40", "%", "O1234", "S30", "g1 x5 f40"):
        wc.gcode_positions("\n".join(lines[:first] + [ok] + lines[first:]), mc)
    with pytest.raises(wc.ProgramError, match="program end"):                 # motion after M30
        wc.gcode_positions(text + "G0 X0 Y0\n", mc)
    with pytest.raises(wc.ProgramError, match="before any G0"):
        wc.gcode_positions("X5 Y5\n", mc)
    # a work offset is read only when the machine definition's header states it; a header word it cannot read
    # stops the writer
    import dataclasses
    g54 = dataclasses.replace(mc, header=["G54"])
    assert wc.readback_words(g54)["work_offsets"] == [54.0]
    t54 = wc.write_gcode(wc.WireJob("p", [wc.Setup2D(prof, waste="left")], feed=40.0), g54)[0]
    assert "G54" in t54 and wc.gcode_positions(t54, g54)
    with pytest.raises(wc.ProgramError) as e:
        wc.write_gcode(wc.WireJob("p", [wc.Setup2D(prof, waste="left")], feed=40.0),
                       dataclasses.replace(mc, header=["G91"]))
    assert e.value.refusal.code == "gcode_not_modelled"
    # arcs are read only for a machine definition that fits them; compensation only with kerf_mode g41
    flat = dataclasses.replace(mc, arc_plane=None)
    with pytest.raises(wc.ProgramError) as e:
        wc.gcode_positions(text, flat)
    assert e.value.refusal.detail["word"] in ("G2", "G3", "G17")
    with pytest.raises(wc.ProgramError):
        wc.gcode_positions("\n".join(lines[:first] + ["G41 D1"] + lines[first:]), mc)
    g41 = dataclasses.replace(mc, kerf_mode="g41")
    wc.gcode_positions(wc.write_gcode(wc.WireJob("p", [wc.Setup2D(prof, waste="left")], feed=40.0), g41)[0], g41)


def test_xyuvc_exporter_parks_before_every_table_move():
    machine, _ = example()
    rows = np.array([[0.0, 500.0, 0.0, 520.0], [100.0, 500.0, 100.0, 520.0], [200.0, 510.0, 210.0, 530.0]])
    park = (-2800.0, 1800.0, -2800.0, 1800.0)

    def setup(c, **kw):
        a = dict(samples=rows, table_deg=c, park=park, lead_in=0.0, lead_out=0.0)
        a.update(kw)
        return wc.RuledSetup(**a)
    pl = wc.plan_job(wc.WireJob("two", [setup(30.0), setup(30.0), setup(400.0)], feed=FEED), machine)
    roles = [(m.role, m.kind) for m in pl.moves()]
    assert roles[:3] == [("park", "rapid"), ("table", "rapid"), ("position", "rapid")]
    assert [r for r, _ in roles].count("park") == 2 and [r for r, _ in roles].count("table") == 2    # 30, 30, 40
    tables = [m.pos["table"] for m in pl.moves() if m.role == "table"]
    assert tables == [30.0, 40.0]                                              # wrap360: 400 is written as 40
    text = wc.gcode_files(pl)[0]
    rb = wc.gcode_positions(text, machine)
    assert [b.pos.get("table") for b in rb if b.kind == "line"] == [30.0] * 4 + [40.0] * 2
    assert all(m.kind == "rapid" for m in pl.moves() if "table" in m.pos)
    with pytest.raises(wc.WireSawError, match="ruled setups only"):
        wc.plan_job(wc.WireJob("p", [wc.Setup2D(wc.Profile.from_points([(0, 0), (9, 0)]), waste="left")], feed=FEED),
                    machine)
    with pytest.raises(wc.WireSawError, match="xyc"):
        wc.plan_job(wc.WireJob("t", [wc.CoordSetup(wc.Profile.from_points([(50, 0), (50, 100)]), deg_per_mm=1.0)],
                               feed=FEED), machine)
    with pytest.raises(wc.TravelLimitError):                                   # a park word outside the travel
        wc.plan_job(wc.WireJob("p", [setup(0.0, park=(-9000.0, 1800.0, -9000.0, 1800.0))], feed=FEED), machine)
    with pytest.raises(wc.WireSawError, match="xyuvc"):                        # the fields belong to xyuvc
        wc.plan_job(wc.WireJob("p", [setup(0.0)], feed=FEED), wc.MachineDef(
            name="u", layout="xyuv", carriage_spacing=1200.0,
            axes={"trolley": "X", "height": "Y", "trolley2": "U", "height2": "V"}))
