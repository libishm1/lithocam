# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Freed pieces after wire cuts (lithocam.offcut): stability with known answers, the fall zone against a robot,
the mass limit and waste slicing, and the operator stops in posted URScript and KRL programs."""
import json
import math

import pytest

np = pytest.importorskip("numpy")

from lithocam import offcut, post  # noqa: E402
from lithocam.sdfstock import SdfStock  # noqa: E402
from needs_core import needs_core  # noqa: E402

DENSITY = 2700.0     # kg/m3, a test value (the studio takes sourced rows from lithocam.materials_mechanics)


def _box_sdf(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c, h = (lo + hi) / 2, (hi - lo) / 2

    def f(x, y, z):
        qx, qy, qz = np.abs(x - c[0]) - h[0], np.abs(y - c[1]) - h[1], np.abs(z - c[2]) - h[2]
        out = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
        return out + np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0)
    return f


def _notched_slab(cell=4.0):
    """A tall slab 60 x 200 x 300 mm with its outer bottom corner cut away (x > 53, z < 40): a thin piece cut off
    at x = 44 stands only on x 48..52 while its mass sits further out."""
    st = SdfStock.from_box([0, 0, 0], [60, 200, 300], cell)
    st._cut(np.array([53.0, -20, -20]), np.array([80.0, 220, 40]), _box_sdf([53, -20, -20], [80, 220, 40]))
    return st


def _vertical_cut(x=44.0):
    return [((x, y, -50.0), (x, y, 350.0), (1.0, 0.0, 0.0)) for y in (0.0, 100.0, 200.0)]


def _top_cut(z=60.0):
    """A horizontal cut, the wire along y, sweeping along x."""
    return [((x, -50.0, z), (x, 150.0, z), (0.0, 0.0, 1.0)) for x in (0.0, 100.0, 200.0)]


BLOCK = {"xmin": 0, "xmax": 200, "ymin": 0, "ymax": 100, "zmin": 0, "zmax": 100}


# ---------------------------------------------------------------- stability, known answers
def test_horizontal_cut_top_slab_is_stable_with_half_the_smaller_width():
    seq = offcut.CutSequence(BLOCK, density=DENSITY, wire_radius=3.5, cell=5.0)
    rep = seq.cut(_top_cut())
    assert len(rep.pieces) == 1
    p = rep.pieces[0]
    assert p.stable and not p.falls and p.support == ["anchored"]
    assert p.margin_mm == pytest.approx(50.0, abs=0.5)              # half of the 100 mm width
    # the wire centre runs at z = 63.5 (the face plus the radius), so the slab is z 67 .. 100
    assert p.volume_mm3 == pytest.approx(200 * 100 * 33, rel=0.03)
    assert p.mass_kg == pytest.approx(p.volume_mm3 * 1e-9 * DENSITY)
    assert rep.closes_kerf[p.id]                                    # its weight bears on the kerf
    assert rep.zones[p.id].mode == "stays"
    # the same answer from the stable API on the cut stock
    again = offcut.analyse(seq.occ, gap_mm=seq.gap, density=DENSITY)
    assert len(again) == 1 and again[0].margin_mm == pytest.approx(50.0, abs=0.5)
    assert not again[0].slide["checked"] and "friction" in again[0].slide["reason"]


def test_vertical_cut_near_the_edge_tips_outward():
    seq = offcut.CutSequence(_notched_slab(), density=DENSITY, wire_radius=1.0)
    rep = seq.cut(_vertical_cut())
    assert len(rep.pieces) == 1
    p = rep.pieces[0]
    assert not p.stable and p.margin_mm < 0 and not p.falls
    assert p.tip_dir_world @ np.array([1.0, 0.0, 0.0]) > 0.99      # outward, away from the block
    assert p.support == ["table"]
    assert not rep.closes_kerf[p.id]
    z = rep.zones[p.id]
    assert z.mode == "tips" and z.lands_on == "table" and 60 <= z.turned_deg <= 95
    # it lands flat on the table, outside the block
    assert z.rest_points[:, 0].max() > 250 and z.rest_points[:, 2].min() > -10


def test_a_cut_that_leaves_nothing_under_the_piece_lets_it_fall():
    st = SdfStock.from_box([0, 0, 0], [200, 100, 100], 5.0)                 # an overhang: x > 120 over z < 50 is air
    st._cut(np.array([120.0, -20, -20]), np.array([260.0, 120, 50]), _box_sdf([120, -20, -20], [260, 120, 50]))
    seq = offcut.CutSequence(st, offcut.Support(0.0), density=DENSITY, wire_radius=3.5)
    rep = seq.cut([((122.0, y, -50.0), (122.0, y, 150.0), (1.0, 0.0, 0.0)) for y in (0.0, 50.0, 100.0)])
    assert len(rep.pieces) == 1
    p = rep.pieces[0]
    assert p.falls and p.margin_mm == -math.inf and not p.support
    z = rep.zones[p.id]
    assert z.mode == "falls" and z.lands_on == "table" and 40 <= z.drop_mm <= 55


def test_turntable_angle_and_tilted_gravity_change_the_tipping_direction():
    seq = offcut.CutSequence(_notched_slab(), density=DENSITY, wire_radius=1.0,
                             frame=offcut.frame_mm(np.eye(4), math.radians(90)))
    p = seq.cut(_vertical_cut()).pieces[0]
    assert p.tip_dir_world @ np.array([0.0, 1.0, 0.0]) > 0.99      # the table turned the part by 90 degrees
    assert p.tip_dir @ np.array([1.0, 0.0, 0.0]) > 0.99             # same direction in the part frame
    # a plain thin slab stands; gravity tilted 10 degrees outward tips it out; tilted inward it leans on the cut
    plain = {"xmin": 0, "xmax": 60, "ymin": 0, "ymax": 200, "zmin": 0, "zmax": 300}
    up = offcut.CutSequence(plain, density=DENSITY, wire_radius=1.0, cell=4.0).cut(_vertical_cut()).pieces[0]
    assert up.stable
    a = math.radians(10)
    out = offcut.CutSequence(plain, density=DENSITY, wire_radius=1.0, cell=4.0,
                             gravity=(math.sin(a), 0, -math.cos(a))).cut(_vertical_cut()).pieces[0]
    assert not out.stable and out.tip_dir_world[0] > 0.9
    seq_in = offcut.CutSequence(plain, density=DENSITY, wire_radius=1.0, cell=4.0, gravity=(-math.sin(a), 0,
                                                                                             -math.cos(a)))
    rep = seq_in.cut(_vertical_cut())
    assert rep.closes_kerf[rep.pieces[0].id]                       # it leans onto the block: wedges


# ---------------------------------------------------------------- fall zone
class _Post:
    """A robot reduced to one column (a capsule from the floor up) at x, y: enough to test the fall zone."""

    def __init__(self, x, y=100.0, r=60.0):
        self.a, self.b, self.r = np.array([x, y, 0.0]), np.array([x, y, 800.0]), r

    def capsules(self, q):
        return [("post", self.a, self.b, self.r)]


def test_fall_zone_hits_a_robot_on_the_tipping_side_only():
    seq = offcut.CutSequence(_notched_slab(), density=DENSITY, wire_radius=1.0)
    p = seq.cut(_vertical_cut(), analyse_fall=False).pieces[0]
    near = offcut.fall_zone(p, _Post(250.0), [np.zeros(6)], table=seq.sup, occupancy=seq.occ)
    far = offcut.fall_zone(p, _Post(-250.0), [np.zeros(6)], table=seq.sup, occupancy=seq.occ)
    assert near.contacts and near.contacts[0]["what"] == "post" and near.min_clearance_mm <= 0
    assert not far.contacts and far.min_clearance_mm > 0
    # a fence box on the tipping side is met as well
    fence = offcut.fall_zone(p, None, [], table=seq.sup, occupancy=seq.occ,
                             obstacles=[{"name": "fence", "center": [330, 100, 500], "size": [20, 2000, 1000]}])
    assert fence.contacts and fence.contacts[0]["what"] == "fence"


def test_robot_model_has_link_capsules_and_the_wire():
    from lithocam.studio import program
    robot = program.load_robot("ur10e")
    rm = offcut.RobotModel(robot, program.CELLS / "ur10e.urdf", wire=(220.0, 250.0, 3.5))
    caps = rm.capsules(program.HOME["ur10e"])
    names = {c[0] for c in caps}
    assert "wire" in names and "base_link" in names and len(caps) >= 8
    assert all(c[3] > 0 for c in caps)


# ---------------------------------------------------------------- mass limit and slicing
def test_mass_limit_counts_slices_and_split_waste_brings_pieces_under_it():
    seq = offcut.CutSequence(BLOCK, density=DENSITY, wire_radius=3.5, cell=5.0)
    p = seq.copy().cut(_top_cut(), analyse_fall=False).pieces[0]   # 1.8 kg
    n, planes = offcut.slices_for_limit(p, 0.5)
    assert n == math.ceil(p.mass_kg / 0.5) - 1 == 3 and len(planes) == 3
    assert abs(planes[0][1] @ np.array([1.0, 0, 0])) > 0.99         # across its longest axis (x, 200 mm)
    faces, lines = offcut.slice_faces(seq, _top_cut(), False, 0.5)
    assert len(faces) == 3 and lines
    for f in faces:
        seq.cut(offcut.rulings_of(f), ordered=True)
    rep = seq.cut(_top_cut())
    assert len(rep.pieces) == 4
    assert all(q.mass_kg <= 0.5 for q in rep.pieces)
    assert 0.75 * p.mass_kg < sum(q.mass_kg for q in rep.pieces) < p.mass_kg   # less three 7 mm slice kerfs


def test_wire_guard_refuses_a_heavy_piece_and_names_the_slices():
    seq = offcut.CutSequence(BLOCK, density=DENSITY, wire_radius=3.5, cell=5.0)
    g = offcut.WireGuard(seq, lambda y: offcut.frame_mm(np.eye(4), y), None, {"piece_mass_limit_kg": 0.5})
    mid = np.array([[x, 50.0, 63.5] for x in np.linspace(-50, 250, 31)])
    plan = g.face(3, 7, _top_cut(), False, mid, [False] + [True] * 30, [(np.zeros(6), 0.0)] * 31)
    assert plan.errors and "piece 1 of 1.8 kg" in plan.errors[0] and "piece_mass_limit_kg 0.5" in plan.errors[0]
    assert "3 extra planar slices" in plan.errors[0]
    # wedges at 70% of the cut (the slab closes the kerf), removal after it, no securing stop (it stands)
    (k, texts), = plan.stops.items()
    assert k == pytest.approx(0.7 * 30 + 1, abs=1) and "insert wedges in the kerf of cut 7" in texts[0]
    assert plan.after and plan.after[0].startswith("remove piece 1")
    assert plan.pieces[0]["mass_kg"] == pytest.approx(1.8, abs=0.05) and plan.pieces[0]["wedge_stop"]


# ---------------------------------------------------------------- stops in posted programs
def _station(tmp_path, robot, work, z_cut=60.0, **params):
    from lithocam.studio import program
    stock = {"xmin": -100.0, "xmax": 100.0, "ymin": -50.0, "ymax": 50.0, "zmin": 0.0, "zmax": 100.0}
    rs = [{"p0": [float(x), -90.0, z_cut], "p1": [float(x), 90.0, z_cut], "normal": [0.0, 0.0, 1.0]}
          for x in range(-120, 121, 20)]
    path = tmp_path / "cut_{}.json".format(robot)
    path.write_text(json.dumps({"faces": [{"index": 0, "label": "wire", "rulings": rs}], "rules": {}, "scale": 1.0}))
    step = dict({"faces": "all", "feed": 120.0}, **params)
    return program.Station(robot=robot, work_xyz=work, stock=stock, ruled_path=str(path), material="marble",
                           programs=[program.Program("Wire", [program.Step("wire_ruled", step)])])


@pytest.mark.parametrize("robot,work,dialect", [("ur10e", [0.6, -0.2, -0.1], "urscript"),
                                                ("kr120", [1.45, -0.45, -0.2], "krl")])
@needs_core
def test_stops_post_in_urscript_and_krl_and_read_back(tmp_path, robot, work, dialect):
    from lithocam.studio import program
    st = _station(tmp_path, robot, work, secure_pieces="always")
    ex = program.expand(st, program.load_robot(robot), st.programs[0], {})
    assert ex.pieces and ex.pieces[0]["face"] == 0
    recs = ex.records
    kinds = [r.kind for r in recs]
    stops = [k for k, r in enumerate(recs) if r.kind == "pause"]
    texts = [recs[k].data["text"] for k in stops]
    assert any(t.startswith("insert wedges in the kerf of cut 0") for t in texts)
    assert any(t.startswith("secure piece 1:") and "kg" in t for t in texts)
    assert texts[-1].startswith("remove piece 1")
    cuts = [k for k, r in enumerate(recs) if r.kind == "movel" and r.data.get("cut")]
    wedge = next(k for k in stops if recs[k].data["text"].startswith("insert wedges"))
    secure = next(k for k in stops if recs[k].data["text"].startswith("secure"))
    assert cuts[0] < wedge < secure < cuts[-1] < stops[-1]       # inside the cut, in order; removal after it
    # the wire is off at each stop and back on before the cut goes on
    for k in (wedge, secure):
        assert any(recs[j].kind == "wire" and not recs[j].data["on"] for j in range(k - 3, k))
    assert any(r.kind == "wire" and r.data["on"] for r in recs[secure:cuts[-1]])
    text = post.write(recs, dialect, allow_unknown_payload=True, **program.post_options(robot, dialect))
    if dialect == "urscript":
        assert 'popup("lithocam: insert wedges in the kerf of cut 0' in text
        assert 'popup("lithocam: remove piece 1' in text
    else:
        assert "; insert wedges in the kerf of cut 0" in text and text.count("HALT") >= 3
    back = post.joint_targets(text, dialect)
    want = [r.data["q"] for r in recs if r.kind in ("movej", "movel")]
    assert len(back) == len(want) and np.max(np.abs(np.asarray(back) - np.asarray(want))) < 1e-5
    assert "pause" in kinds


def test_stop_text_posts_in_rapid_and_gcode():
    from pathlib import Path
    T = np.diag([1.0, -1.0, -1.0, 1.0])                        # tool pointing down (a vertical tool)
    T[:3, 3] = [0.1, 0.0, 0.05]
    recs = [post.Rec("start", {"name": "t"}), post.Rec("tool", {"id": "W", "tcp": np.eye(4).tolist()}),
            post.Rec("movel", {"q": [0.0] * 6, "pose": T.tolist(), "cut": True, "v": 2.0}),
            post.Rec("pause", {"seconds": -1, "text": "remove piece 1 (cut 0): 1 1.8 kg"}),
            post.Rec("movel", {"q": [0.0] * 6, "pose": T.tolist(), "cut": True, "v": 2.0}), post.Rec("end")]
    rapid = post.write(recs, "rapid", allow_unknown_payload=True)
    assert 'TPWrite "remove piece 1 (cut 0): 1 1.8 kg";' in rapid and "    Stop;" in rapid
    mc = post.MillMachine.load(Path(__file__).resolve().parents[2] / "examples" / "gcode_machines" /
                               "generic_3axis.json")
    lines = post.write_gcode(recs, mc)[0].splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.split()[-1:] == ["M0"])   # block numbers may lead the line
    assert "remove piece 1" in lines[k - 1]


@needs_core
def test_never_and_no_removal_post_no_stops(tmp_path):
    from lithocam.studio import program
    st = _station(tmp_path, "ur10e", [0.6, -0.2, -0.1], secure_pieces="never", remove_pieces=False)
    ex = program.expand(st, program.load_robot("ur10e"), st.programs[0], {})
    assert ex.pieces and not any(r.kind == "pause" for r in ex.records)
    assert any("frees piece 1" in m for m in ex.messages)


@needs_core
def test_mass_limit_refuses_posting_through_the_api(tmp_path):
    from lithocam.studio import api
    st = _station(tmp_path, "ur10e", [0.6, -0.2, -0.1], piece_mass_limit_kg=0.5)
    s = api.Session(station=st)
    V, F = SdfStock.from_box([-90, -40, 0], [90, 40, 55], 10.0).mesh()   # the part under the cut
    offcut._write_stl(str(tmp_path / "part.stl"), V, F)
    s.load_part(tmp_path / "part.stl", keep_stock=True)
    r = s.simulate("Wire")
    assert not r.ok and any("above piece_mass_limit_kg 0.5" in e for e in r.errors)
    assert r.pieces and r.pieces[0]["mass_kg"] > 0.5
    with pytest.raises(api.ApiError):
        s.post("Wire", "urscript", collisions=False, allow_no_collisions=True)
