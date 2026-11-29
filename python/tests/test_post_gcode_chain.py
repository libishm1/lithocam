# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""G-code post with `kinematics: "chain"`: the example bridge saw machine file loads, round-trips through its URDF,
posts and reads back; a rotary hint is verified, never trusted; a linear word outside the travel is refused; the
rules of a chain machine file; the `chain` field of the wire saw machine definition.

The example file holds EXAMPLE placeholders (READING D1 of 2026-11-28). No real machine is matched."""
import copy
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from lithocam import post, wiresaw_cnc  # noqa: E402
from lithocam.machine import Chain, urdf  # noqa: E402
from lithocam.studio.kinematics import load_urdf  # noqa: E402
from test_machine_chain import saw_dict, wire_dict  # noqa: E402
from test_post_gcode import recs_from  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MACHINES = ROOT / "examples" / "gcode_machines"
SAW = MACHINES / "example_bridge_saw_5axis.json"


def saw(**kw):
    d = post.MillMachine.load(SAW).to_dict()
    d.update(kw)
    return post.MillMachine.from_dict(d)


def pose_of(T):
    """A record pose (m) for a tool frame in the work frame (mm): the tip is the frame's origin, the pose z axis is
    minus the tool axis (lithocam.post.cl_points)."""
    P = np.eye(4)
    z = -T[:3, 2]
    x = T[:3, 0]
    P[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    P[:3, 3] = T[:3, 3] / 1000.0
    return P


def recs_at(mc, joints, cut=True, hints=None, feed=1500.0):
    """Records with the blade-centre pose of each joint row (X, Y, Z, C, A) of machine `mc`."""
    ch = mc._chain()
    out = [post.Rec("start", {"name": "t"}), post.Rec("spindle", {"rpm": 2000.0, "on": True}),
           post.Rec("water", {"on": True})]
    for i, q in enumerate(joints):
        T = ch.tool_in_work(dict(zip(("bridge", "carriage", "ram", "head", "tilt"), q)))
        d = {"q": [0.0] * 6, "pose": pose_of(T).tolist(), "cut": bool(cut and i > 0), "v": feed / 60.0}
        if hints is not None and hints[i] is not None:
            d["rotary"] = list(hints[i])
        out.append(post.Rec("movel", d))
    return out + [post.Rec("spindle", {"rpm": 0.0, "on": False}), post.Rec("water", {"on": False}), post.Rec("end")]


def blocks(text, start="G1 "):
    return [dict((w[0], float(w[1:])) for w in ln.split()[1:] if w[0] in "XYZCAF")
            for ln in text.splitlines() if ln.startswith(start)]


# ---------------------------------------------------------------- the example file
def test_example_bridge_saw_loads_with_labelled_example_values():
    mc = post.MillMachine.load(SAW)
    assert mc.kinematics == "chain" and mc.five and mc.placeholder and not mc.tcp
    assert mc.axes == {"x": "X", "y": "Y", "z": "Z", "primary": "C", "secondary": "A"}
    assert mc.limits == {"X": [0.0, 3800.0], "Y": [0.0, 2450.0], "Z": [0.0, 450.0], "C": [-185.0, 185.0],
                         "A": [0.0, 90.0]}
    assert "no real machine is matched" in mc.header[0] and "No real machine is matched" in mc.notes
    ch = Chain.load(SAW)
    assert ch.id == "example_bridge_saw_5axis" and [j.name for j in ch.moving()] == ["bridge", "carriage", "ram",
                                                                                     "head", "tilt"]
    # the values of READING D1, each labelled EXAMPLE with its envelope; assumed values say so
    j = ch.joints
    assert j["bridge"].limits == (0.0, 3800.0) and "median 3785, range 3200-4000" in j["bridge"].source["limits"]
    assert j["carriage"].limits == (0.0, 2450.0) and "median 2450, range 2000-3000" in j["carriage"].source["limits"]
    assert j["ram"].limits == (0.0, 450.0) and "median 450, range 330-800" in j["ram"].source["limits"]
    assert j["head"].limits == (-185.0, 185.0) and j["tilt"].limits == (0.0, 90.0) and not j["head"].endless
    assert (j["bridge"].rapid, j["carriage"].rapid, j["ram"].rapid) == (30000.0, 30000.0, 8000.0)
    assert j["head"].rapid is None and j["tilt"].rapid is None          # no public rotary rate: not known
    top = next(b for b in ch.bodies if b.name == "top")
    assert top.size[:2] == (3500.0, 2000.0) and "READING D1" in top.source
    sources = [s for x in j.values() for s in x.source.values()] + [b.source for b in ch.bodies] + \
        [f.source for f in ch.frames.values()] + [ch.park_source]
    assert all(s.startswith("EXAMPLE: ") for s in sources) and len(sources) > 20
    assert all("no public source" in x.source["origin"] for x in j.values())
    assert "not found in any public drawing" in ch.frames["tool"].source
    # zero pose by hand: bridge (-500, 1000, 2100) + carriage (350, -1225, 0) + ram (0, 0, -925) + tilt (0, 0, -300)
    # + blade centre (0, 60, -40) = (-150, -165, 835) in the world, 5 above the work frame at z 830
    T = ch.tool_in_work([0, 0, 0, 0, 0])
    assert np.allclose(T[:3, 3], [-150.0, -165.0, 5.0], atol=1e-9)
    assert np.allclose(T[:3, 2], [0.0, 1.0, 0.0], atol=1e-12) and np.allclose(T[:3, 0], [1.0, 0.0, 0.0], atol=1e-12)
    # the blade normal n(C, A) = Rz(C) R(a0, A) s0 with a0 = x and s0 = y, and the cut tangent Rz(C) a0
    c, a = math.radians(35.0), math.radians(20.0)
    assert np.allclose(mc.axis_of(35.0, 20.0), [-math.sin(c) * math.cos(a), math.cos(c) * math.cos(a), math.sin(a)])
    assert np.allclose(ch.tool_in_work([0, 0, 0, 35.0, 20.0])[:3, 0], [math.cos(c), math.sin(c), 0.0])
    # written and read again
    again = post.MillMachine.from_dict(mc.to_dict())
    assert again.limits == mc.limits and "limits" not in mc.to_dict() and again.to_dict() == mc.to_dict()


def test_example_bridge_saw_round_trips_through_its_urdf(tmp_path):
    ch = Chain.load(SAW)
    rb = load_urdf(urdf.write_cell(ch, tmp_path), "tool0", active="all")
    assert [j.name for j in rb.active] == [j.name for j in ch.moving()] and rb.dof == 5
    rng = np.random.default_rng(4)
    for _ in range(200):
        q = [rng.uniform(*j.limits) for j in ch.moving()]
        tf = rb.link_transforms(urdf.q_si(ch, q))
        U = np.linalg.inv(tf["work"]) @ tf["tool0"]
        T = ch.tool_in_work(q)
        assert np.linalg.norm(U[:3, 3] * 1000.0 - T[:3, 3]) < 1e-9 and np.abs(U[:3, :3] - T[:3, :3]).max() < 1e-12
    # the bodies stand clear of each other at the park pose and with the ram down (Tesseract, when installed)
    pytest.importorskip("tesseract_robotics", reason="tesseract-robotics is not installed (optional extra)")
    from lithocam.machine.collide import MachineCell
    cell = MachineCell(ch, tmp_path / "cell")
    park = dict({j.name: 0.0 for j in ch.moving()}, **ch.park)
    assert cell.checked and cell.first_contact(park) is None
    assert cell.in_collision_many([[1900, 1200, 100, 0, 0], [1900, 1200, 100, 90, 45], [0, 0, 450, -185, 90],
                                   [3800, 2450, 450, 185, 0], [1900, 1200, 100, 0, 90]]).tolist() == [False] * 5
    # the ram reaches below any cut: at Z 0 the motor (radius 75, its axis 5 above the bed) stands in the bed
    r = cell.first_contact([1900, 1200, 0, 0, 0])
    assert r.code == "collision" and "tilt__motor" in (r.detail["a"], r.detail["b"])
    # a slab 30 thick under the head: the motor stands in it at Z 90 (its lowest point 20 above the bed)
    T = np.eye(4)
    T[:3, 3] = [1750.0, 1000.0, 15.0]
    cell.add_obstacle("slab", "stock", box=(3000.0, 1400.0, 30.0), frame=T, parent="work")
    r = cell.first_contact([1900, 1200, 90, 0, 0])
    assert r.code == "collision" and {r.detail["a"], r.detail["b"]} == {"tilt__motor", "slab"}
    assert cell.first_contact([1900, 1200, 115, 0, 0]) is None


HAND_PROGRAM = """(hand-written: five words per block, machine axis values of the EXAMPLE bridge saw)
G21 G90 G94
G0 Z450.000
G0 C30.0000 A45.0000
G0 X1200.000 Y800.000
G1 X1200.000 Y800.000 Z120.000 C30.0000 A45.0000 F1500
G1 X1500.000 Y973.205 Z120.000 C30.0000 A45.0000
G1 X1500.000 Y973.205 Z96.500 C-112.5000 A0.0000
G1 X2750.125 Y1900.000 Z96.500 C-112.5000 A0.0000
"""
HAND_WORDS = [(1200.0, 800.0, 120.0, 30.0, 45.0), (1500.0, 973.205, 120.0, 30.0, 45.0),
              (1500.0, 973.205, 96.5, -112.5, 0.0), (2750.125, 1900.0, 96.5, -112.5, 0.0)]


def test_hand_written_five_word_program_reads_back(tmp_path):
    """The acceptance check of stage 0: the read-back of a hand-written program equals the forward kinematics of
    the generated URDF, an independent path, within two units of the last decimal."""
    mc = post.MillMachine.load(SAW)
    ch = Chain.load(SAW)
    rb = load_urdf(urdf.write_cell(ch, tmp_path), "tool0", active="all")
    tol = 2.0 * 10.0 ** (-mc.decimals)
    got = [g for g in post.gcode_points(HAND_PROGRAM, mc) if g.kind == "line"]
    assert len(got) == len(HAND_WORDS)
    worst = 0.0
    frames = []
    for g, w in zip(got, HAND_WORDS):
        tf = rb.link_transforms(urdf.q_si(ch, w))                 # X, Y, Z, C, A are the joint values
        U = np.linalg.inv(tf["work"]) @ tf["tool0"]
        U[:3, 3] *= 1000.0
        frames.append(U)
        worst = max(worst, float(np.linalg.norm(g.tip - U[:3, 3])))
        assert np.linalg.norm(g.tip - U[:3, 3]) <= tol and post._ang_deg(g.axis, U[:3, 2]) < 1e-9
        assert g.angles == (w[3], w[4])
    assert worst < 1e-9                                           # in fact equal to rounding of the arithmetic
    # one value by hand: X 1200, Y 800, Z 120, C 30, A 45. Blade centre in the tilt frame (0, 60, -40): Rx(45)
    # gives (0, 70.711, 14.142); Rz(30) gives (-35.355, 61.237, 14.142). Pivot at (1050, 575, 995):
    # (1014.645, 636.237, 1009.142) in the world, 830 lower in the work frame.
    assert np.allclose(got[0].tip, [1014.645, 636.237, 179.142], atol=5e-4)
    # the other way: records at those blade poses post the same five words and pass the read-back gate. The turn
    # of 142.5 degrees between the second and the third is above rewind_deg: the post retracts, turns and re-enters
    recs = [post.Rec("start", {"name": "hand"})] + [
        post.Rec("movel", {"q": [0.0] * 6, "pose": pose_of(U).tolist(), "cut": True, "v": 25.0}) for U in frames]
    warn = []
    texts = post.write_gcode(recs, mc, warnings=warn)
    chk = post.compare_gcode(recs, texts, mc)
    assert chk.ok and chk.matched == 4 and chk.max_tip_err <= tol and chk.max_axis_err < 1e-6
    assert sum("rotary rewind" in w for w in warn) == 1
    last = {}
    posted = []
    for ln in texts[0].splitlines():
        if ln.startswith(("G0 ", "G1 ")):
            last.update((w[0], float(w[1:])) for w in ln.split()[1:] if w[0] in "XYZCA")
            if ln.startswith("G1 ") and len(last) == 5:
                posted.append(tuple(last[k] for k in "XYZCA"))
    assert len(posted) == 4                                       # one cutting block per record, none between
    hits = [min(max(abs(p[i] - w[i]) for i in range(5)) for p in posted) for w in HAND_WORDS]
    assert max(hits) <= 1e-3 + 1e-9                               # the hand-written words, to the last decimal
    assert "PLACEHOLDER" in texts[0] and "no real machine is matched" in texts[0] and "G43" not in texts[0]


# ---------------------------------------------------------------- write and compare
@pytest.mark.parametrize("tcp", [False, True])
def test_write_and_compare_gcode_pass_on_seeded_blade_poses(tcp):
    mc = saw(tcp=tcp)
    rng = np.random.default_rng(12)
    joints = []
    c = 0.0
    for _ in range(60):
        c = float(np.clip(c + rng.uniform(-25, 25), -180, 180))
        joints.append((rng.uniform(300, 3500), rng.uniform(300, 2100), rng.uniform(150, 300), c, rng.uniform(0, 75)))
    recs = recs_at(mc, joints)
    warn = []
    texts = post.write_gcode(recs, mc, warnings=warn)
    chk = post.compare_gcode(recs, texts, mc)
    assert chk.ok and chk.matched == 60 and chk.max_tip_err <= 2e-3 and chk.max_axis_err < 1e-3
    assert not any("pole" in w for w in warn)
    g1 = blocks(texts[0])
    if tcp:      # the blade centre in the work frame and the angles
        T = mc._chain().tool_in_work(dict(zip(("bridge", "carriage", "ram", "head", "tilt"), joints[-1])))
        assert g1[-1]["X"] == pytest.approx(T[0, 3], abs=6e-4) and "tcp on" in texts[0]
    else:        # the joint values; rotary steps above max_rotary_step_deg are split, the blade centre on the line
        assert g1[-1]["X"] == pytest.approx(joints[-1][0], abs=6e-4) and len(g1) > 59
        assert chk.skipped_blocks > 0
    # the first block of a program approaches from safe_z with the rotary axes turned before X and Y
    lines = texts[0].splitlines()
    i = lines.index("(approach)")
    assert lines[i + 1] == "G0 Z450.000" and lines[i + 2].startswith("G0 C") and lines[i + 3].startswith("G0 X")


def test_rotary_hint_is_verified_never_trusted():
    mc = saw()
    flat = (1500.0, 1000.0, 300.0, 40.0, 90.0)          # A 90: the blade normal is +z and C is undefined
    start = (1500.0, 1000.0, 300.0, 10.0, 30.0)
    # without a hint the post holds C at its last value: exact, so allowed
    texts = post.write_gcode(recs_at(mc, [start, flat]), mc)
    b = blocks(texts[0])[-1]
    assert b["A"] == 90.0 and "C" not in b              # C stays 10
    # with the hint the planner's C is posted, after forward kinematics confirmed it
    recs = recs_at(mc, [start, flat], hints=[None, (40.0, 90.0)])
    texts = post.write_gcode(recs, mc)
    assert blocks(texts[0])[-1]["C"] == 40.0 and post.compare_gcode(recs, texts, mc).ok
    # a hint picks among equal answers: C -180 and C 180 hold the same blade
    for cdeg in (-180.0, 180.0):
        recs = recs_at(mc, [(1500.0, 1000.0, 300.0, 180.0, 30.0)], cut=False, hints=[(cdeg, 30.0)])
        t = post.write_gcode(recs, mc)[0]
        assert "G0 C{:.4f} A30.0000".format(cdeg) in t
    # a hint that does not give the pose axis, or lies outside the limits, is refused
    for hint, pat in (((40.0, 80.0), "must match"), ((45.0, 90.0 + 1e-3), "must match"),
                      ((400.0, 90.0), "outside the limits"), ((40.0,), "two angles")):
        with pytest.raises(post.GcodeError, match=pat):
            post.write_gcode(recs_at(mc, [start, flat], hints=[None, hint]), mc)
    # the other head side, C + 180 and 180 - A, gives the same blade normal but lies outside both limits
    with pytest.raises(post.GcodeError, match="outside the limits"):
        post.write_gcode(recs_at(mc, [start, flat], hints=[(190.0, 150.0), None]), mc)
    # a 3-axis machine has nothing to hint
    m3 = post.MillMachine.load(MACHINES / "generic_3axis.json")
    r3 = recs_from([((0, 0, 5.0), (0, 0, 1), True)])
    r3[-4].data["rotary"] = [0.0, 0.0]
    with pytest.raises(post.GcodeError, match="rotary hint"):
        post.write_gcode(r3, m3)
    # the table machine takes a verified hint too, and refuses a wrong one
    m5 = post.MillMachine.from_dict(dict(post.MillMachine.load(MACHINES / "generic_5axis_ac.json").to_dict(),
                                         feed_mode="G94"))
    v = m5.axis_of(30.0, 200.0)
    r5 = recs_from([((0, 0, 5.0), v, True)])
    r5[-4].data["rotary"] = [30.0, 200.0]
    assert "A30.0000 C200.0000" in post.write_gcode(r5, m5)[0]
    r5[-4].data["rotary"] = [31.0, 200.0]
    with pytest.raises(post.GcodeError, match="must match"):
        post.write_gcode(r5, m5)


def test_no_nearest_fit_near_a_pole_of_a_chain_machine():
    mc = saw(pole_deg=0.5)
    near = (1500.0, 1000.0, 300.0, 40.0, 89.8)          # 0.2 deg from the pole, inside pole_deg
    start = (1500.0, 1000.0, 300.0, 10.0, 30.0)
    with pytest.raises(post.GcodeError, match="no nearest fit"):
        post.write_gcode(recs_at(mc, [start, near]), mc)
    recs = recs_at(mc, [start, near], hints=[None, (40.0, 89.8)])
    assert post.compare_gcode(recs, post.write_gcode(recs, mc), mc).ok
    exact = saw()                                       # the example's own pole_deg 0.001: solved exactly
    recs = recs_at(exact, [start, near])
    texts = post.write_gcode(recs, exact)
    assert post.compare_gcode(recs, texts, exact).ok and blocks(texts[0])[-1]["A"] == 89.8


def test_a_cut_after_an_approach_is_a_plunge_not_a_path_from_the_last_tip():
    """A cutting record right after an approach (a joint move before it, or a rewind) was split by
    max_rotary_step_deg from the last tip and the last angles, although the approach had already retracted, turned
    and moved over the new point. It is one plunge block now, on the table machine and on the chain machine."""
    from test_post_gcode import pose
    m5 = post.MillMachine.from_dict(dict(post.MillMachine.load(MACHINES / "generic_5axis_ac.json").to_dict(),
                                         feed_mode="G94"))
    assert m5.max_rotary_step_deg == 2.0
    tilt = (0.0, math.sin(math.radians(40.0)), math.cos(math.radians(40.0)))
    recs = [post.Rec("start", {"name": "t"}), post.Rec("movej", {"q": [0.0] * 6}),
            post.Rec("movel", {"q": [0.0] * 6, "pose": pose((0, 0, 5.0), (0, 0, 1)).tolist(), "cut": True, "v": 10.0}),
            post.Rec("movej", {"q": [0.0] * 6}),
            post.Rec("movel", {"q": [0.0] * 6, "pose": pose((80.0, 30.0, 5.0), tilt).tolist(), "cut": True,
                               "v": 10.0}), post.Rec("end")]
    text = post.write_gcode(recs, m5)[0]
    second = text.split("(approach)")[2].splitlines()
    assert [ln.split()[0] for ln in second if ln] == ["G0", "G0", "G0", "G1", "G0", "M30"]     # one cutting block
    assert post.compare_gcode(recs, [text], m5).ok
    # the chain machine: a turn of 150 degrees in a cut is above rewind_deg 90: retract, turn, one plunge
    mc = saw()
    recs = recs_at(mc, [(1000.0, 1000.0, 200.0, -60.0, 0.0), (1400.0, 1000.0, 200.0, -60.0, 0.0),
                        (1400.0, 1300.0, 200.0, 90.0, 0.0), (1400.0, 1700.0, 200.0, 90.0, 0.0)])
    warn = []
    text = post.write_gcode(recs, mc, warnings=warn)[0]
    assert sum("rotary rewind" in w for w in warn) == 1 and post.compare_gcode(recs, [text], mc).ok
    after = text.split("(rewind: rotary axis out of travel, retract and turn)")[1].splitlines()[1:]
    assert after[:4] == ["G0 Z450.000", "G0 C90.0000 A0.0000", "G0 X1400.000 Y1300.000", "G1 Z200.000"]
    assert after[4] == "G1 Y1700.000"


# ---------------------------------------------------------------- linear travel
def test_linear_word_outside_the_travel_is_refused():
    mc = saw()
    inside = (3790.0, 1000.0, 300.0, 0.0, 0.0)
    assert post.compare_gcode(recs_at(mc, [inside, inside]), post.write_gcode(recs_at(mc, [inside, inside]), mc),
                              mc).ok
    ch = mc._chain()
    for q, word, joint, lo, hi in (((3800.5, 1000.0, 300.0, 0.0, 0.0), "X", "bridge", 0.0, 3800.0),
                                   ((1000.0, -0.5, 300.0, 0.0, 0.0), "Y", "carriage", 0.0, 2450.0),
                                   ((1000.0, 1000.0, 450.5, 0.0, 0.0), "Z", "ram", 0.0, 450.0)):
        T = ch.tool_in_work(dict(zip(("bridge", "carriage", "ram", "head", "tilt"), q)))
        recs = [post.Rec("movel", {"q": [0.0] * 6, "pose": pose_of(T).tolist(), "cut": False})]
        with pytest.raises(post.GcodeError) as e:
            post.write_gcode(recs_at(mc, [inside])[:-3] + recs, mc)
        r = e.value.refusal
        assert r.code == "travel_limit" and r.detail["joint"] == joint and r.detail["word"] == word
        assert (r.detail["lo"], r.detail["hi"]) == (lo, hi) and r.detail["value"] == pytest.approx(
            q["XYZ".index(word)], abs=1e-3)
        assert str(e.value).startswith("travel_limit: ")
    # the same blade pose is inside the travel with TCP on or off: TCP changes the words, not the machine
    with pytest.raises(post.GcodeError, match="travel_limit"):
        post.write_gcode(recs_at(saw(tcp=True), [(3800.5, 1000.0, 300.0, 0.0, 0.0)], cut=False), saw(tcp=True))
    # the safe_z word of the approach is a machine value too
    high = saw(safe_z=460.0)
    with pytest.raises(post.GcodeError, match=r"Z460.000 \(the safe_z word\)"):
        post.write_gcode(recs_at(high, [inside], cut=False), high)
    # two ends inside the travel, the blocks between them outside: C turns from -45 to -135 in a cut, the blade
    # centre stays on its line (x constant) and the head pivot, 60 mm from it, swings 17.6 mm further out at C -90
    ends = [(10.0, 1000.0, 300.0, -45.0, 0.0), (10.0, 1000.0, 300.0, -135.0, 0.0)]
    assert all(ch.check_limits(dict(zip(("bridge", "carriage", "ram", "head", "tilt"), q))) is None for q in ends)
    with pytest.raises(post.GcodeError, match="travel_limit: record 4: X-") as e:
        post.write_gcode(recs_at(mc, ends), mc)
    assert -7.6 < e.value.refusal.detail["value"] < 0.0


def test_listed_linear_limits_are_checked_on_the_table_and_3axis_machines_too():
    d = post.MillMachine.load(MACHINES / "generic_5axis_ac.json").to_dict()
    d.update(feed_mode="G94", limits={"X": [-50.0, 50.0], "Z": [-10.0, 200.0]})
    m5 = post.MillMachine.from_dict(d)
    ok = recs_from([((40.0, 0.0, 5.0), (0, 0, 1), True)])
    assert post.compare_gcode(ok, post.write_gcode(ok, m5), m5).ok
    with pytest.raises(post.GcodeError) as e:
        post.write_gcode(recs_from([((40.0, 0.0, 5.0), (0, 0, 1), True), ((60.0, 0.0, 5.0), (0, 0, 1), True)]), m5)
    assert e.value.refusal.code == "travel_limit" and e.value.refusal.detail["word"] == "X"
    assert e.value.refusal.detail["joint"] == "X"                   # no chain: the letter names the axis
    m5.safe_z = 250.0
    with pytest.raises(post.GcodeError, match="safe_z word"):
        post.write_gcode(ok, m5)
    # 3-axis with arcs: a half circle (radius 20) whose points are all inside the Y travel and whose top is not
    d = post.MillMachine.load(MACHINES / "generic_3axis.json").to_dict()
    d.update(arcs=True, limits={"Y": [-5.0, 19.999]})
    m3 = post.MillMachine.from_dict(d)
    arc = [((20.0 * math.cos(t), 20.0 * math.sin(t), 2.0), (0, 0, 1), True) for t in np.linspace(0, math.pi, 90)]
    assert max(p[0][1] for p in arc) < 19.999
    with pytest.raises(post.GcodeError, match="travel_limit") as e:
        post.write_gcode(recs_from(arc), m3)
    assert e.value.refusal.detail["value"] == 20.0 and e.value.refusal.detail["word"] == "Y"
    d["limits"] = {"Y": [-5.0, 25.0]}
    m3 = post.MillMachine.from_dict(d)
    texts = post.write_gcode(recs_from(arc), m3)
    assert "G17 G3 X-20.000 I-20.000 J0.000" in texts[0] and post.compare_gcode(recs_from(arc), texts, m3).ok


# ---------------------------------------------------------------- the rules of a chain machine file
def _file(**kw):
    d = {"name": "t", "kinematics": "chain", "chain": saw_dict(), "safe_z": 0.0, "rewind_deg": 90.0,
         "max_rotary_step_deg": None}
    d.update(kw)
    return {k: v for k, v in d.items() if v is not ...}


def test_chain_machine_file_rules():
    mc = post.MillMachine.from_dict(_file())
    assert mc.five and mc.axes["primary"] == "C" and mc.limits["Z"] == [-400.0, 0.0]
    for k in ("safe_z", "rewind_deg", "max_rotary_step_deg"):       # each must stand in the file
        with pytest.raises(post.GcodeError, match=k):
            post.MillMachine.from_dict(_file(**{k: ...}))
    with pytest.raises(post.GcodeError, match="read from a file or a dict"):
        post.MillMachine(kinematics="chain", chain=saw_dict()).validate()
    with pytest.raises(post.GcodeError, match="may not be given twice"):
        post.MillMachine.from_dict(_file(limits={"X": [0.0, 1.0]}))
    with pytest.raises(post.GcodeError, match="axis letters come from the chain"):
        post.MillMachine.from_dict(_file(axes={"x": "X", "y": "Y", "z": "Z", "primary": "A", "secondary": "C"}))
    with pytest.raises(post.GcodeError, match="needs the chain object"):
        post.MillMachine.from_dict(_file(chain=...))
    with pytest.raises(post.GcodeError, match="only with kinematics"):
        post.MillMachine.from_dict({"kinematics": "head", "chain": saw_dict(),
                                    "axes": {"x": "X", "y": "Y", "z": "Z", "primary": "C", "secondary": "A"}})
    with pytest.raises(post.GcodeError, match="arcs"):
        post.MillMachine.from_dict(_file(arcs=True))

    def edited(fn):
        d = saw_dict()
        fn(d)
        return _file(chain=d)
    cases = [(lambda d: d["links"][1]["joint"].pop("role"), "role 'x'"),
             (lambda d: d["links"][1]["joint"].update(word_map={"X": 2.0}, word=None) or
              d["links"][1]["joint"].pop("word"), "plain word"),
             (lambda d: d["links"][5]["joint"].pop("word"), "revolute joint of the chain needs a plain word"),
             (lambda d: d["links"][4]["joint"].update(type="fixed") or [d["links"][4]["joint"].pop(k) for k in
                                                                       ("axis", "limits", "word")], "zero or two"),
             (lambda d: d["links"][5]["joint"].update(axis=[0, 0, 1]), "parallel"),
             (lambda d: d["links"][2]["joint"].update(word="G"), "must be one capital letter, not one of"),
             (lambda d: d["links"][1]["joint"].pop("source"), "value_unset"),
             (lambda d: d["links"][1]["joint"].update(colour=1), "chain: .*unknown joint field")]
    for fn, pat in cases:
        with pytest.raises(post.GcodeError, match=pat):
            post.MillMachine.from_dict(edited(fn))
    try:
        post.MillMachine.from_dict(edited(lambda d: d["links"][1]["joint"].pop("source")))
    except post.GcodeError as e:
        assert e.refusal.code == "value_unset"
    # one rotary joint under the part and one on the head: the chain solves it, the G-code post does not read it
    d = saw_dict()
    d["links"][5]["parent"] = "table"
    d["frames"]["work"]["link"] = "a"
    d["frames"]["tool"]["link"] = "c"
    with pytest.raises(post.GcodeError, match="one on each side"):
        post.MillMachine.from_dict(_file(chain=d))
    # an extra linear joint between tool and work has no word in this post
    d = saw_dict()
    d["links"].insert(4, {"name": "w", "parent": "gz", "joint": dict(d["links"][3]["joint"], word="W", role="w")})
    d["links"][5]["parent"] = "w"
    with pytest.raises(post.GcodeError, match="also moves"):
        post.MillMachine.from_dict(_file(chain=d))


def test_chain_without_rotary_joints_posts_its_fixed_tool_axis():
    """A three-joint chain: the words are the joint values, the tool axis is the chain's, not +Z."""
    d = saw_dict()
    d["links"] = [L for L in d["links"] if L["name"] not in ("c", "a")]
    d["frames"]["tool"] = dict(d["frames"]["tool"], link="gz")
    mc = post.MillMachine.from_dict(_file(chain=d, safe_z=0.0))
    assert not mc.five and np.allclose(mc.axis_of(), [0.0, 1.0, 0.0])
    with pytest.raises(post.GcodeError, match="two rotary joints"):
        post.MillMachine.from_dict(_file(chain=d, tcp=True))
    ch = mc._chain()
    pts = [ch.tool_in_work([x, 500.0, -50.0]) for x in (100.0, 400.0, 900.0)]
    recs = [post.Rec("movel", {"q": [0.0] * 6, "pose": pose_of(T).tolist(), "cut": True, "v": 10.0}) for T in pts]
    texts = post.write_gcode(recs, mc)
    chk = post.compare_gcode(recs, texts, mc)
    assert chk.ok and chk.max_tip_err < 1e-9 and blocks(texts[0])[-1]["X"] == 900.0
    # joint values, not the blade centre (100, 550, 750) in the work frame
    assert "G0 X100.000 Y500.000\nG1 Z-50.000 F600\nG1 X400.000\nG1 X900.000" in texts[0]
    tilted = pose_of(pts[0] @ np.block([[post._rotm([1.0, 0.0, 0.0], 5.0), np.zeros((3, 1))],
                                        [np.zeros((1, 3)), np.ones((1, 1))]]))
    with pytest.raises(post.GcodeError, match="fixed tool axis"):
        post.write_gcode([post.Rec("movel", {"q": [0.0] * 6, "pose": tilted.tolist(), "cut": True, "v": 10.0})], mc)
    out = pose_of(ch.tool_in_work([100.0, 500.0, -50.0]) + np.array([[0, 0, 0, 0.0]] * 2 + [[0, 0, 0, 100.0]] +
                                                                    [[0, 0, 0, 0.0]]))
    with pytest.raises(post.GcodeError, match="travel_limit: record 1: Z50.000"):     # record 0 is the start
        post.write_gcode([post.Rec("movel", {"q": [0.0] * 6, "pose": out.tolist(), "cut": False})], mc)


# ---------------------------------------------------------------- the wire saw machine definition
def test_wire_saw_machine_definition_carries_a_chain():
    base = wiresaw_cnc.MachineDef.load(ROOT / "examples" / "wiresaw_machines" / "generic_xyuv.json")
    assert base.chain is None and base.to_dict()["chain"] is None
    d = base.to_dict()
    d["chain"] = wire_dict()
    m = wiresaw_cnc.MachineDef.from_dict(copy.deepcopy(d))
    assert Chain.from_dict(m.chain).letters == ["X", "C", "Y", "U", "V"]
    assert wiresaw_cnc.MachineDef.from_dict(m.to_dict()).chain == m.chain
    bad = wire_dict()
    bad["spans"][0].pop("source")
    with pytest.raises(wiresaw_cnc.WireSawError, match="chain: value_unset"):
        wiresaw_cnc.MachineDef.from_dict(dict(d, chain=bad))
    with pytest.raises(wiresaw_cnc.WireSawError, match="unknown machine definition"):
        wiresaw_cnc.MachineDef.from_dict(dict(d, chains={}))


# ---------------------------------------------------------------- review of 2026-11-28
def test_hinted_rotary_words_are_read_back_against_the_plan_at_a_pole():
    """At A 90 the blade normal is +z whatever C is, and with TCP on the blade centre does not move with C either:
    the pose cannot show a wrong C word. The record's verified hint can. Until the review a C word changed from 40
    to 90 passed the read-back with TCP on."""
    start, flat = (1500.0, 1000.0, 300.0, 10.0, 30.0), (1500.0, 1000.0, 300.0, 40.0, 90.0)
    for tcp in (True, False):
        mc = saw(tcp=tcp)
        recs = recs_at(mc, [start, flat], hints=[None, (40.0, 90.0)])
        text = post.write_gcode(recs, mc)[0]
        assert "C40.0000" in text
        clean = post.compare_gcode(recs, [text], mc)
        assert clean.ok and clean.rotary_mismatch == 0
        bad = post.compare_gcode(recs, [text.replace("C40.0000", "C90.0000")], mc)
        assert not bad.ok and bad.matched == 1
        if tcp:
            assert bad.rotary_mismatch == 1                 # the tip and the axis matched, the word did not
        # one unit of the last rotary decimal is a mismatch too
        assert not post.compare_gcode(recs, [text.replace("C40.0000", "C40.0001")], mc).ok
        assert not post.compare_gcode(recs, [text.replace("A90.0000", "A89.9000")], mc).ok
    # a hint away from the pole is held to its words as well: the other C that gives nearly the same blade
    mc = saw(tcp=True)
    recs = recs_at(mc, [start, (1500.0, 1000.0, 300.0, 180.0, 30.0)], hints=[None, (180.0, 30.0)])
    text = post.write_gcode(recs, mc)[0]
    assert post.compare_gcode(recs, [text], mc).ok and "C180.0000" in text
    turned = post.compare_gcode(recs, [text.replace("C180.0000", "C-180.0000")], mc)
    assert not turned.ok and turned.rotary_mismatch >= 1    # the same pose, not the planned turn of the head
    # a record whose hint is not two numbers matches nothing
    recs[-4].data["rotary"] = [180.0]
    assert not post.compare_gcode(recs, [text], mc).ok
    # the table and head machines are compared as before: pose only
    m5 = post.MillMachine.from_dict(dict(post.MillMachine.load(MACHINES / "generic_5axis_ac.json").to_dict(),
                                         feed_mode="G94", tcp=True))
    r5 = recs_from([((0, 0, 5.0), (0, 0, 1), True)])
    r5[-4].data["rotary"] = [0.0, 77.0]
    t5 = post.write_gcode(r5, m5)[0]
    assert "C77.0000" in t5
    k = post.compare_gcode(r5, [t5.replace("C77.0000", "C12.0000")], m5)
    assert k.ok and k.rotary_mismatch == 0


def _g1_feeds(text):
    """(line, F) of every G1 block, in order."""
    out = []
    for ln in text.splitlines():
        ln = ln.split(" ", 1)[1] if ln.startswith("N") else ln
        if ln.startswith("G1 "):
            f = [w for w in ln.split() if w.startswith("F")]
            out.append((ln, float(f[0][1:]) if f else None))
    return out


def test_inverse_time_of_a_plunge_after_an_approach_is_the_length_of_the_posted_block():
    """G93: F is 1 / minutes of the block. A cutting block right after an approach runs from safe_z down to the
    point. Its time came from the distance to the last tip before the approach (30 mm instead of 65.453: F20, 2.2
    times the programmed feed), or from no distance at all when the program had no tip yet (F1000000)."""
    from test_post_gcode import pose

    def mv(tip, ax, cut, v=10.0):
        return post.Rec("movel", {"q": [0.0] * 6, "pose": pose(tip, ax).tolist(), "cut": cut, "v": v})

    def mj():
        return post.Rec("movej", {"q": [0.0] * 6})

    def tilt(a, c=0.0):
        a, c = math.radians(a), math.radians(c)
        return (math.sin(a) * math.sin(c), -math.sin(a) * math.cos(c), math.cos(a))
    feed = 600.0                                            # v 10 mm/s
    # the reviewer's case on the shipped table machine (G93, max_rotary_step_deg 2, safe_z 50)
    m5 = post.MillMachine.load(MACHINES / "generic_5axis_ac.json")
    assert m5.feed_mode == "G93" and m5.safe_z == 50.0
    recs = [post.Rec("start", {"name": "t"}), mj(), mv((0, 0, 20), tilt(5), False), mv((0, 0, 5), tilt(5), True),
            mv((40, 0, 5), tilt(12), True), mv((80, 0, 5), tilt(30), True), mj(),
            mv((80, 30, 5), tilt(40), True), mv((120, 30, 5), tilt(40), True), post.Rec("end")]
    text = post.write_gcode(recs, m5)[0]
    assert post.compare_gcode(recs, [text], m5).ok
    after = text.split("(approach)")[2].splitlines()
    assert after[1:4] == ["G0 Z50.000", "G0 A-40.0000 C0.0000", "G0 X80.000 Y26.195"]
    assert after[4].startswith("G1 Z-15.453 F")
    assert float(after[4].split("F")[1]) == pytest.approx(feed / (50.0 + 15.453), rel=1e-5)     # 9.1669, was 20
    assert after[5] == "G1 X120.000 F15"                    # 40 mm at 600 mm/min
    # a program whose first motion is a cut: no tip before it
    first = [post.Rec("start", {"name": "t"}), mj(), mv((10, 0, 5), tilt(0), True), post.Rec("end")]
    g = _g1_feeds(post.write_gcode(first, m5)[0])
    assert len(g) == 1 and g[0][1] == pytest.approx(feed / 45.0, rel=1e-5)                      # was 1000000
    # the 3-axis machine posts the same plunge
    m3 = post.MillMachine.from_dict(dict(post.MillMachine.load(MACHINES / "generic_3axis.json").to_dict(),
                                         feed_mode="G93"))
    z = (0, 0, 1)
    p3 = [post.Rec("start", {"name": "t"}), mj(), mv((0, 0, 20), z, False), mv((0, 0, 5), z, True),
          mv((50, 0, 5), z, True), mv((50, 40, 5), z, True), mj(), mv((90, 40, 5), z, True), mv((90, 80, 5), z, True),
          post.Rec("end")]
    g = _g1_feeds(post.write_gcode(p3, m3)[0])
    assert [ln.split(" F")[0] for ln, _ in g] == ["G1 Z5.000", "G1 X50.000", "G1 Y40.000", "G1 Z5.000", "G1 Y80.000"]
    assert [f for _, f in g] == pytest.approx([feed / 15, feed / 50, feed / 40, feed / 45, feed / 40], rel=1e-5)
    # the chain machine: the plunge after the approach and after a rotary rewind
    mc = saw(feed_mode="G93")
    J = [(1000.0, 1000.0, 200.0, -60.0, 0.0), (1400.0, 1000.0, 200.0, -60.0, 0.0),
         (1400.0, 1300.0, 200.0, 90.0, 0.0), (1400.0, 1700.0, 200.0, 90.0, 0.0)]
    recs = recs_at(mc, J, feed=feed)
    recs[3].data["cut"] = True                              # the first record is a cut as well
    g = _g1_feeds(post.write_gcode(recs, mc)[0])
    assert [ln.split(" F")[0] for ln, _ in g] == ["G1 Z200.000", "G1 X1400.000", "G1 Z200.000", "G1 Y1700.000"]
    assert [f for _, f in g] == pytest.approx([feed / 250, feed / 400, feed / 250, feed / 400], rel=1e-5)


def test_inverse_time_of_blocks_that_mix_linear_and_rotary_motion():
    """The time of a block is its tip path over the feed, also when the block turns the rotary axes, and the times
    of the blocks of a split move add up to the time of the move."""
    from test_post_gcode import pose
    feed = 600.0

    def prog(a_end):
        ax0 = (0.0, -math.sin(math.radians(10.0)), math.cos(math.radians(10.0)))
        ax1 = (0.0, -math.sin(math.radians(a_end)), math.cos(math.radians(a_end)))
        return [post.Rec("start", {"name": "t"}), post.Rec("movej", {"q": [0.0] * 6}),
                post.Rec("movel", {"q": [0.0] * 6, "pose": pose((0, 0, 20), ax0).tolist(), "cut": False}),
                post.Rec("movel", {"q": [0.0] * 6, "pose": pose((0, 0, 5), ax0).tolist(), "cut": True, "v": 10.0}),
                post.Rec("movel", {"q": [0.0] * 6, "pose": pose((48, 0, 5), ax1).tolist(), "cut": True, "v": 10.0}),
                post.Rec("end")]
    base = post.MillMachine.load(MACHINES / "generic_5axis_ac.json").to_dict()
    # one block: 48 mm and 24 degrees together
    one = post.MillMachine.from_dict(dict(base, max_rotary_step_deg=None))
    g = _g1_feeds(post.write_gcode(prog(34.0), one)[0])
    assert len(g) == 2 and "A-34.0000" in g[1][0] and g[1][1] == pytest.approx(feed / 48.0, rel=1e-5)
    # split into 12 blocks of 2 degrees and 4 mm each
    m5 = post.MillMachine.from_dict(base)
    recs = prog(34.0)
    text = post.write_gcode(recs, m5)[0]
    g = _g1_feeds(text)
    assert len(g) == 13 and post.compare_gcode(recs, [text], m5).ok
    assert [f for _, f in g[1:]] == pytest.approx([feed / 4.0] * 12, rel=1e-5)
    assert sum(1.0 / f for _, f in g[1:]) == pytest.approx(48.0 / feed, rel=1e-5)
    assert g[0][1] == pytest.approx(feed / 15.0, rel=1e-5)
    # the chain machine, split and unsplit: the blade centre path over the feed
    for step, n in ((2.0, 15), (None, 1)):
        mc = saw(feed_mode="G93", max_rotary_step_deg=step)
        J = [(1000.0, 1000.0, 200.0, 0.0, 0.0), (1000.0, 1000.0, 150.0, 0.0, 0.0), (1300.0, 1400.0, 150.0, 30.0, 0.0)]
        ch = mc._chain()
        tips = [ch.tool_in_work(dict(zip(("bridge", "carriage", "ram", "head", "tilt"), q)))[:3, 3] for q in J]
        recs = recs_at(mc, J, feed=feed)
        text = post.write_gcode(recs, mc)[0]
        g = _g1_feeds(text)
        assert len(g) == 1 + n and post.compare_gcode(recs, [text], mc).ok
        assert g[0][1] == pytest.approx(feed / 50.0, rel=1e-5)
        assert sum(1.0 / f for _, f in g[1:]) == pytest.approx(float(np.linalg.norm(tips[2] - tips[1])) / feed,
                                                                rel=1e-4)


# ---------------------------------------------------------------- the example saw reaches its own cuts
@pytest.mark.parametrize("diameter,a_deg,z_cut,z_safe", [(350.0, 0.0, 169.0, 250.0), (350.0, 45.0, 63.602, 144.602),
                                                         (625.0, 0.0, 306.5, 387.5), (625.0, 45.0, 160.829, 241.829)])
def test_example_saw_reaches_cutting_depth_and_safe_height_with_its_blades(diameter, a_deg, z_cut, z_safe):
    """The smallest and the largest blade of the EXAMPLE range (READING D1: 350 to 625 mm), vertical and at a
    45 degree mitre, over a slab 30 mm thick on the bed (TEST job values: through cut 1 mm into the bed, safe height
    50 mm above the slab). The blade's lowest point is its centre less R cos A. Until 2026-11-28 the assumed ram
    origin (-850) put the 350 mm blade at 45 degrees 11.4 mm below the ram travel: the saw could not mitre with
    its own smallest blade. The Z travel (450, from the maker envelope) is unchanged; the assumed origin is -925."""
    ch = Chain.load(SAW)
    assert ch.joints["ram"].xyz == (0.0, 0.0, -925.0) and ch.joints["ram"].limits == (0.0, 450.0)
    assert ch.joints["ram"].source["origin"].startswith("EXAMPLE: assumed, no public source")
    thickness, through, safe = 30.0, 1.0, 50.0
    R, a = diameter / 2.0, math.radians(a_deg)
    lo, hi = ch.joints["ram"].limits
    for c_deg in (0.0, 90.0, -135.0):
        n = np.array([-math.sin(math.radians(c_deg)) * math.cos(a), math.cos(math.radians(c_deg)) * math.cos(a),
                      math.sin(a)])
        rot = [s for s in ch.rotary_for_axis(n) if all(ch.fit(k, v, v) is not None for k, v in s.items())]
        assert len(rot) == 1 and rot[0]["tilt"] == pytest.approx(a_deg, abs=1e-9)
        for low, want in ((-through, z_cut), (thickness + safe, z_safe)):
            centre = np.array([1750.0, 1000.0, low + R * math.cos(a)])      # the blade centre over the table middle
            q = dict(rot[0], **ch.solve_linear(centre, rot[0]))
            assert ch.check_limits(q, where="blade {} at A {}".format(diameter, a_deg)) is None
            assert q["ram"] == pytest.approx(want, abs=1e-3)
            assert q["ram"] - lo > 60.0 and hi - q["ram"] > 60.0            # 60 mm of Z travel left either way
            T = ch.tool_in_work(q)
            assert T[2, 3] - R * math.hypot(T[0, 2], T[1, 2]) == pytest.approx(low, abs=1e-9)
    # the old origin: the same mitre is 11.4 mm below the travel and is refused
    old = ch.set_values({"ram.origin": {"value": {"xyz": [0.0, 0.0, -850.0]}, "source": "TEST: the value before"}})
    rot = {"head": 0.0, "tilt": 45.0}
    q = dict(rot, **old.solve_linear([1750.0, 1000.0, -1.0 + 175.0 * math.cos(math.radians(45.0))], rot))
    assert q["ram"] == pytest.approx(-11.398, abs=1e-3) and old.check_limits(q).code == "travel_limit"
