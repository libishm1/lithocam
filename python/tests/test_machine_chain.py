# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The machine chain: forward kinematics against hand values, exact inverse kinematics, limits, sources, program
words, values from a control, and the chain equivalent of the shipped head and table machine files.

Every number in the chains built here is a TEST value. None describes a real machine."""
import copy
import dataclasses
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from lithocam import post  # noqa: E402
from lithocam.machine import CODES, Chain, MachineError, MachineRefused, from_mill  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MACHINES = ROOT / "examples" / "gcode_machines"
SRC = "TEST value, no machine"


def o(x=0.0, y=0.0, z=0.0, r=0.0, p=0.0, yw=0.0):
    return {"xyz": [x, y, z], "rpy": [r, p, yw]}


def fixed(name, parent, origin=None, bodies=None):
    L = {"name": name, "parent": parent, "joint": {"type": "fixed", "origin": origin or o(), "source": SRC}}
    if bodies:
        L["bodies"] = bodies
    return L


def lin(name, parent, axis, limits, origin=None, **kw):
    return {"name": name, "parent": parent,
            "joint": dict({"type": "prismatic", "axis": axis, "origin": origin or o(), "limits": limits,
                           "source": SRC}, **kw)}


def rev(name, parent, axis, origin=None, limits=None, **kw):
    j = {"type": "revolute", "axis": axis, "origin": origin or o(), "source": SRC}
    if limits is None:
        j["endless"] = True
    else:
        j["limits"] = limits
    return {"name": name, "parent": parent, "joint": dict(j, **kw)}


def saw_dict():
    """A head-head gantry: X, Y, Z, C about z, A about x carried by C. Tool z is +y at the zero pose."""
    return {"schema": "lithocam.machine/1", "id": "test_saw", "links": [
        fixed("table", "world", bodies=[{"name": "top", "shape": "box", "size": [3000.0, 2000.0, 100.0],
                                         "origin": o(1500, 1000, 50), "class": "table", "source": SRC}]),
        lin("gx", "world", [1, 0, 0], [0, 3000], o(0, 0, 1000), role="x", word="X", rapid=30000.0),
        lin("gy", "gx", [0, 1, 0], [0, 2000], role="y", word="Y"),
        lin("gz", "gy", [0, 0, 1], [-400, 0], role="z", word="Z"),
        rev("c", "gz", [0, 0, 1], o(0, 0, -100), [-185, 185], word="C"),
        rev("a", "c", [1, 0, 0], o(0, 0, -200), [0, 90], word="A")],
        "frames": {"tool": {"link": "a", "origin": o(0, 50, -100, r=-90), "source": SRC},
                   "work": {"link": "table", "origin": o(0, 0, 100), "source": SRC}},
        "park": {"gz": 0.0, "source": SRC}}


def wire_dict():
    """A tree: a trolley with a turntable (part side) and two columns with a carriage each. X, Y, U, V, C."""
    return {"schema": "lithocam.machine/1", "id": "test_wire", "links": [
        lin("trolley", "world", [1, 0, 0], [-2000, 2000], word_map={"X": -1.0, "offset": 500.0}),
        rev("table", "trolley", [0, 0, 1], o(0, 0, 300), word="C"),
        fixed("col0", "world", o(0, -1500, 0)),
        lin("car0", "col0", [0, 0, 1], [0, 2500], word="Y"),
        lin("col1", "world", [1, 0, 0], [-300, 300], o(0, 1500, 0), word_map={"U": 1.0, "X": -1.0}),
        lin("car1", "col1", [0, 0, 1], [0, 2500], word="V")],
        "frames": {"tool": {"link": "car0", "origin": o(), "source": SRC},
                   "work": {"link": "table", "origin": o(), "source": SRC},
                   "wire0": {"link": "car0", "origin": o(), "source": SRC},
                   "wire1": {"link": "car1", "origin": o(), "source": SRC}},
        "spans": [{"name": "wire", "from": "wire0", "to": "wire1", "radius": 4.0, "class": "wire", "source": SRC}]}


def rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ---------------------------------------------------------------- forward kinematics
def test_forward_kinematics_matches_hand_values():
    ch = Chain.from_dict(saw_dict())
    assert [j.name for j in ch.moving()] == ["gx", "gy", "gz", "c", "a"]
    assert [ch.side(n) for n in ("gx", "c", "a", "table")] == ["tool", "tool", "tool", "part"]
    # zero pose: a at (0, 0, 1000 - 100 - 200), tool 50 along y and 100 below it; work 100 above the world
    T = ch.tool_in_work([0, 0, 0, 0, 0])
    assert np.allclose(T[:3, 3], [0.0, 50.0, 500.0], atol=1e-12)
    assert np.allclose(T[:3, 2], [0.0, 1.0, 0.0], atol=1e-12) and np.allclose(T[:3, 0], [1.0, 0.0, 0.0], atol=1e-12)
    # X 1000, Y 500, Z -100, C 90: the tool offset (0, 50, -100) turns to (-50, 0, -100) about z
    T = ch.tool_in_work({"gx": 1000, "gy": 500, "gz": -100, "c": 90, "a": 0})
    assert np.allclose(T[:3, 3], [950.0, 500.0, 400.0], atol=1e-9)
    assert np.allclose(T[:3, 2], [-1.0, 0.0, 0.0], atol=1e-12) and np.allclose(T[:3, 0], [0.0, 1.0, 0.0], atol=1e-12)
    # A 90 as well: Rx(90) (0, 50, -100) = (0, 100, 50), then Rz(90) gives (-100, 0, 50); tool z is +z
    T = ch.tool_in_work([1000, 500, -100, 90, 90])
    assert np.allclose(T[:3, 3], [900.0, 500.0, 550.0], atol=1e-9)
    assert np.allclose(T[:3, 2], [0.0, 0.0, 1.0], atol=1e-12)
    F = ch.fk([1000, 500, -100, 90, 90])
    assert np.allclose(F["c"][:3, 3], [1000.0, 500.0, 800.0]) and np.allclose(F["world"], np.eye(4))
    assert np.allclose(ch.frame("work", [0] * 5)[:3, 3], [0.0, 0.0, 100.0])
    with pytest.raises(MachineError, match="5 moving joints"):
        ch.fk([0, 0, 0])
    with pytest.raises(MachineError, match="no value"):
        ch.fk({"gx": 0.0})


def test_every_joint_may_move_in_every_sample_part_side_included():
    """A turntable that turns inside a cut: nothing is held between samples."""
    ch = Chain.from_dict(wire_dict())
    assert ch.side("table") == "part" and ch.side("trolley") == "part" and ch.side("car0") == "tool"
    assert ch.side("col1") == "none" and ch.letters == ["X", "C", "Y", "U", "V"]
    rng = np.random.default_rng(11)
    prev = None
    for _ in range(200):
        w = {"X": rng.uniform(-1000, 1000), "Y": rng.uniform(0, 2500), "U": rng.uniform(-200, 200),
             "V": rng.uniform(0, 2500), "C": rng.uniform(-720, 720)}
        w["U"] += w["X"]
        q = ch.joints_from_words(w)
        assert q == pytest.approx({"trolley": 500 - w["X"], "table": w["C"], "car0": w["Y"],
                                   "col1": w["U"] - w["X"], "car1": w["V"]})
        assert ch.check_limits(q) is None
        back = ch.words(q)
        assert all(abs(back[k] - w[k]) < 1e-9 for k in w)
        # by hand: the work frame is at (trolley, 0, 300) turned by the table; the tool is at (0, -1500, Y)
        want = rz(w["C"]).T @ (np.array([0.0, -1500.0, w["Y"]]) - np.array([q["trolley"], 0.0, 300.0]))
        T = ch.tool_in_work(q)
        assert np.allclose(T[:3, 3], want, atol=1e-9) and np.allclose(T[:3, :3], rz(w["C"]).T, atol=1e-12)
        a, b, r = ch.span("wire", q)
        assert np.allclose(a, [0.0, -1500.0, w["Y"]]) and np.allclose(b, [q["col1"], 1500.0, w["V"]]) and r == 4.0
        if prev is not None:      # the same sample again after another one: the same answer
            assert np.array_equal(ch.tool_in_work(prev[0]), prev[1])
        prev = (q, T)
    # the table past any angle is inside its (endless) travel; the trolley is not
    assert ch.check_limits(dict(q, table=1e6)) is None
    r = ch.check_limits(dict(q, trolley=2000.5), where="sample 7")
    assert r.code == "travel_limit" and r.detail["joint"] == "trolley" and r.detail["hi"] == 2000.0
    assert r.detail["value"] == 2000.5 and "sample 7" in r.reason
    with pytest.raises(MachineError, match=r"\['V'\]"):
        ch.joints_from_words({"X": 0, "Y": 0, "U": 0, "C": 0})


# ---------------------------------------------------------------- inverse kinematics
def _table_dict():
    """Both rotary joints under the part (A about x carrying C about z), pivots off the axes."""
    return {"schema": "lithocam.machine/1", "id": "test_table", "links": [
        lin("x", "world", [1, 0, 0], [-500, 500], role="x", word="X"),
        lin("y", "x", [0, 1, 0], [-500, 500], role="y", word="Y"),
        lin("z", "y", [0, 0, 1], [-500, 500], role="z", word="Z"),
        rev("ta", "world", [1, 0, 0], o(0, 30, -120), [-110, 110], word="A"),
        rev("tc", "ta", [0, 0, 1], o(5, -40, 40), word="C")],
        "frames": {"tool": {"link": "z", "origin": o(), "source": SRC},
                   "work": {"link": "tc", "origin": o(-5, 10, 80), "source": SRC}}}


def _mixed_dict():
    """One rotary joint under the part (C about z) and one on the head (B about y)."""
    return {"schema": "lithocam.machine/1", "id": "test_mixed", "links": [
        lin("x", "world", [1, 0, 0], [-500, 500], word="X"),
        lin("y", "x", [0, 1, 0], [-500, 500], word="Y"),
        lin("z", "y", [0, 0, 1], [-500, 500], word="Z"),
        rev("hb", "z", [0, 1, 0], o(0, 0, 60), [-100, 100], word="B"),
        rev("tc", "world", [0, 0, 1], o(20, -10, 0), word="C")],
        "frames": {"tool": {"link": "hb", "origin": o(3, 0, -150), "source": SRC},
                   "work": {"link": "tc", "origin": o(0, 0, 25, yw=30), "source": SRC}}}


@pytest.mark.parametrize("build,rot,lo,hi", [(saw_dict, ("c", "a"), (-185, 0.5), (185, 89.5)),
                                             (_table_dict, ("ta", "tc"), (-109, -400), (109, 400)),
                                             (_mixed_dict, ("tc", "hb"), (-400, -99), (400, 99))])
def test_inverse_kinematics_round_trips_on_seeded_poses(build, rot, lo, hi):
    ch = Chain.from_dict(build())
    rng = np.random.default_rng(20261128)
    lins = [j.name for j in ch.moving() if j.type == "prismatic"]
    n_two = 0
    for k in range(1000):
        q = {n: rng.uniform(*ch.joints[n].limits) for n in lins}
        q.update({n: rng.uniform(a, b) for n, a, b in zip(rot, lo, hi)})
        if abs(q[rot[1]]) < 0.5 and build is not saw_dict:
            q[rot[1]] = 0.5                                   # off the pole of these two machines
        T = ch.tool_in_work(q)
        sols = ch.rotary_for_axis(T[:3, 2])
        assert 1 <= len(sols) <= 2
        n_two += len(sols) == 2
        hit = False
        for s in sols:
            L = ch.solve_linear(T[:3, 3], s)
            T2 = ch.tool_in_work({**s, **L})
            assert np.linalg.norm(T2[:3, 3] - T[:3, 3]) < 1e-9 and np.linalg.norm(T2[:3, 2] - T[:3, 2]) < 1e-9
            fit = {n: ch.fit(n, s[n], q[n]) for n in rot}
            if all(v is not None and abs(v - q[n]) < 1e-9 for n, v in fit.items()):
                hit = True
                assert all(abs(L[n] - q[n]) < 1e-9 for n in lins)
                assert ch.check_limits({**fit, **L}) is None
        assert hit, "pose {}: the joints that made the pose are not among the solutions".format(k)
    assert n_two > 900


def test_inverse_kinematics_at_the_ends_of_the_rotary_travel():
    """A vertical blade (A 0) and the ends of the C travel are ordinary poses: one answer inside the limits."""
    ch = Chain.from_dict(saw_dict())
    for c in (-185.0, -180.0, -112.5, -90.0, 0.0, 30.0, 90.0, 180.0, 185.0):
        for a in (0.0, 1e-7, 45.0, 89.999):
            q = {"gx": 1500.0, "gy": 700.0, "gz": -120.0, "c": c, "a": a}
            T = ch.tool_in_work(q)
            fits = []
            for s in ch.rotary_for_axis(T[:3, 2]):
                f = {n: ch.fit(n, s[n], q[n]) for n in ("c", "a")}
                if None not in f.values():
                    fits.append(f)
            assert len(fits) == 1 and abs(fits[0]["c"] - c) < 1e-9 and abs(fits[0]["a"] - a) < 1e-9
            L = ch.solve_linear(T[:3, 3], fits[0])
            assert all(abs(L[n] - q[n]) < 1e-9 for n in L) and ch.check_limits({**fits[0], **L}) is None


def test_inverse_kinematics_refuses_instead_of_fitting():
    ch = Chain.from_dict(saw_dict())
    # tool z can never point below the horizontal with A in 0..90 turned the other way: no solution, not a near one
    assert ch.rotary_for_axis([0.0, 0.0, 1.0]) == []          # the pole: C is undefined
    assert ch.pole([0.0, 0.0, 1.0]) == "c" and ch.pole([0.0, 1.0, 1.0]) is None
    held = ch.rotary_held([0.0, 0.0, 1.0], "c", 37.0)
    assert held == pytest.approx({"c": 37.0, "a": 90.0})
    assert ch.rotary_held([0.0, 1.0, 1.0], "c", 37.0) is None     # C 37 cannot give this axis: no nearest fit
    assert ch.rotary_held([0.0, 1.0, 1.0], "c", 0.0) == pytest.approx({"c": 0.0, "a": 45.0})
    with pytest.raises(MachineError, match="non-zero"):
        ch.rotary_for_axis([0.0, 0.0, 0.0])
    with pytest.raises(MachineError, match="revolute value"):
        ch.solve_linear([0, 0, 0], {"c": 0.0})
    # two prismatic joints only: a target off their plane has a residual, and is refused with the numbers
    d = saw_dict()
    d["links"] = [L for L in d["links"] if L["name"] not in ("gz", "c", "a")]
    d["frames"]["tool"] = {"link": "gy", "origin": o(), "source": SRC}
    d.pop("park")
    flat = Chain.from_dict(d)
    assert flat.solve_linear([10.0, 20.0, 900.0], {}) == pytest.approx({"gx": 10.0, "gy": 20.0})
    with pytest.raises(MachineRefused) as e:
        flat.solve_linear([10.0, 20.0, 900.5], {})
    r = e.value.refusal
    assert r.code == "ik_residual" and r.code in CODES and r.detail["residual_mm"] == pytest.approx(0.5)
    assert r.detail["limit_mm"] < 1e-5
    # three revolute joints between tool and work are outside the exact class
    d = saw_dict()
    d["links"].append(rev("b", "a", [0, 1, 0], limits=[-10, 10]))
    d["frames"]["tool"]["link"] = "b"
    with pytest.raises(MachineError, match="at most two"):
        Chain.from_dict(d).rotary_for_axis([0, 1, 0])


# ---------------------------------------------------------------- limits
def test_every_limit_refusal():
    ch = Chain.from_dict(saw_dict())
    ok = {"gx": 0.0, "gy": 2000.0, "gz": -400.0, "c": -185.0, "a": 90.0}
    assert ch.check_limits(ok) is None
    for name, val, lo, hi in (("gx", -0.001, 0, 3000), ("gx", 3000.001, 0, 3000), ("gy", 2000.5, 0, 2000),
                              ("gz", 0.01, -400, 0), ("gz", -400.01, -400, 0), ("c", 185.01, -185, 185),
                              ("c", -186.0, -185, 185), ("a", -0.01, 0, 90), ("a", 90.01, 0, 90)):
        r = ch.check_limits(dict(ok, **{name: val}), where="here")
        assert r is not None and r.code == "travel_limit" and r.code in CODES
        assert r.detail == {"joint": name, "value": val, "lo": float(lo), "hi": float(hi), "where": "here"}
    # fit: the equivalent angle inside the limits nearest the reference, or nothing
    assert ch.fit("c", 190.0, 0.0) == pytest.approx(-170.0)
    assert ch.fit("c", 180.0, 170.0) == pytest.approx(180.0) and ch.fit("c", 180.0, -170.0) == pytest.approx(-180.0)
    assert ch.fit("a", 100.0, 0.0) is None and ch.fit("a", 405.0, 0.0) == pytest.approx(45.0)
    assert ch.fit("gx", 10.0, 0.0) == 10.0 and ch.fit("gx", 3001.0, 0.0) is None
    w = Chain.from_dict(wire_dict())
    assert w.fit("table", 10.0, 3600.0) == pytest.approx(3610.0)
    # a file that leaves a limit out, or writes a wrong one, is refused at load
    for edit, exc, pat in (
            (lambda d: d["links"][1]["joint"].pop("limits"), MachineRefused, "value_unset"),
            (lambda d: d["links"][4]["joint"].pop("limits"), MachineRefused, "endless"),
            (lambda d: d["links"][1]["joint"].update(limits=[5, 5]), MachineError, "lo < hi"),
            (lambda d: d["links"][1]["joint"].update(endless=True), MachineError, "revolute"),
            (lambda d: d["links"][4]["joint"].update(endless=True), MachineError, "one or the other"),
            (lambda d: d["park"].update(gz=1.0), MachineError, "outside its limits")):
        d = saw_dict()
        edit(d)
        with pytest.raises(exc, match=pat):
            Chain.from_dict(d)


# ---------------------------------------------------------------- sources and the file format
def test_a_value_without_a_source_is_refused():
    edits = [lambda d: d["links"][1]["joint"].pop("source"),
             lambda d: d["links"][1]["joint"].update(source="  "),
             lambda d: d["links"][1]["joint"].update(source={"origin": SRC, "limits": SRC}),      # rapid not named
             lambda d: d["links"][0]["joint"].pop("source"),
             lambda d: d["links"][0]["bodies"][0].pop("source"),
             lambda d: d["frames"]["tool"].pop("source"),
             lambda d: d["park"].pop("source")]
    for edit in edits:
        d = saw_dict()
        edit(d)
        with pytest.raises(MachineRefused) as e:
            Chain.from_dict(d)
        assert e.value.refusal.code == "value_unset" and "source" in str(e.value)
    d = wire_dict()
    d["spans"][0].pop("source")
    with pytest.raises(MachineRefused, match="value_unset"):
        Chain.from_dict(d)
    # a source per value is kept, and one text for all is written back as one text
    d = saw_dict()
    d["links"][1]["joint"]["source"] = {"origin": "a", "limits": "b", "rapid": "c"}
    ch = Chain.from_dict(d)
    assert ch.joints["gx"].source == {"origin": "a", "limits": "b", "rapid": "c"}
    assert ch.to_dict()["links"][1]["joint"]["source"] == {"origin": "a", "limits": "b", "rapid": "c"}
    assert ch.to_dict()["links"][2]["joint"]["source"] == SRC


def _same_two_letter_map(d):
    for k in (1, 2):                 # X + Y on both joints: X and Y cannot be told apart
        d["links"][k]["joint"].pop("word")
        d["links"][k]["joint"]["word_map"] = {"X": 1.0, "Y": 1.0}


def test_two_joints_on_one_word_must_agree():
    d = saw_dict()
    d["links"][2]["joint"]["word"] = "X"          # gy follows the X word as well (a slaved pair)
    ch = Chain.from_dict(d)
    assert ch.letters == ["X", "Z", "C", "A"]
    assert ch.joints_from_words({"X": 7.0, "Z": -1.0, "C": 2.0, "A": 3.0}) == pytest.approx(
        {"gx": 7.0, "gy": 7.0, "gz": -1.0, "c": 2.0, "a": 3.0})
    assert ch.words([7.0, 7.0, -1.0, 2.0, 3.0]) == pytest.approx({"X": 7.0, "Z": -1.0, "C": 2.0, "A": 3.0})
    with pytest.raises(MachineError, match="match no program words"):
        ch.words([7.0, 8.0, -1.0, 2.0, 3.0])


def test_file_round_trip_and_malformed_files(tmp_path):
    import json
    ch = Chain.from_dict(saw_dict())
    d = ch.to_dict()
    again = Chain.from_dict(d)
    assert again.to_dict() == d and again.digest() == ch.digest()
    (tmp_path / "m.json").write_text(json.dumps({"name": "m", "chain": d}), encoding="utf-8")
    (tmp_path / "bare.json").write_text(json.dumps(d), encoding="utf-8")
    (tmp_path / "none.json").write_text(json.dumps({"name": "m"}), encoding="utf-8")
    assert Chain.load(tmp_path / "m.json").digest() == ch.digest() == Chain.load(tmp_path / "bare.json").digest()
    with pytest.raises(MachineError, match="no chain"):
        Chain.load(tmp_path / "none.json")
    w = Chain.from_dict(wire_dict())
    assert Chain.from_dict(w.to_dict()).to_dict() == w.to_dict()
    bad = [(lambda d: d.update(extra=1), "unknown chain field"),
           (lambda d: d.update(schema="lithocam.machine/2"), "schema"),
           (lambda d: d.update(id="Bad Id"), "id"),
           (lambda d: d["links"][1].update(colour="red"), "unknown link field"),
           (lambda d: d["links"][1]["joint"].update(speed=1), "unknown joint field"),
           (lambda d: d["links"][1]["joint"].pop("origin"), "none is assumed"),
           (lambda d: d["links"][1]["joint"].update(axis=[0, 0, 0]), "axis is zero"),
           (lambda d: d["links"][1].update(parent="nowhere"), "not a link"),
           (lambda d: d["links"][1].update(parent="gy"), "cycle"),
           (lambda d: d["links"].append(copy.deepcopy(d["links"][1])), "two links"),
           (lambda d: d["links"][1].update(name="tool0"), "not one of"),
           (lambda d: d["links"][2]["joint"].update(role="x"), "share a role"),
           (_same_two_letter_map, "singular"),
           (lambda d: d["links"][2]["joint"].update(word="x"), "capital letter"),
           (lambda d: d["links"][2]["joint"].update(word_map={"Q": 1.0}), "not both"),
           (lambda d: d["links"][0]["bodies"][0].update(shape="mesh"), "mesh bodies are not read yet"),
           (lambda d: d["links"][0]["bodies"][0].update(size=[1.0, 2.0]), "3 numbers"),
           (lambda d: d["links"][0]["joint"].update(limits=[0, 1]), "fixed joint holds only"),
           (lambda d: d["frames"].pop("work"), "needs the frame 'work'"),
           (lambda d: d["frames"].update(gx=d["frames"]["tool"]), "frame name"),
           (lambda d: d["park"].update(table=1.0), "not a moving joint")]
    for edit, pat in bad:
        d = saw_dict()
        edit(d)
        with pytest.raises(MachineError, match=pat):
            Chain.from_dict(d)


# ---------------------------------------------------------------- values from a control
def test_set_values_overrides_named_values_with_a_source_each():
    ch = Chain.from_dict(saw_dict())
    label = "EXAMPLE control, parameter 'axis 1 software end stops', read 2026-11-28"
    new = ch.set_values({
        "gx.limits": {"value": [-10.0, 3200.0], "source": label},
        "gx.rapid": {"value": 24000.0, "source": "EXAMPLE control, parameter 'axis 1 rapid rate', read 2026-11-28"},
        "a.origin": {"value": {"xyz": [0.0, 1.5, -201.0]},
                     "source": "EXAMPLE control, parameter 'pivot offset', read 2026-11-28"},
        "c.rapid": {"value": 3600.0, "source": "EXAMPLE control, parameter 'axis 4 rapid rate', read 2026-11-28"},
        "frame.tool.origin": {"value": {"xyz": [0.0, 52.0, -100.0]},
                              "source": "EXAMPLE control, tool table entry 1, read 2026-11-28"}})
    assert new is not ch and ch.joints["gx"].limits == (0.0, 3000.0) and ch.joints["c"].rapid is None
    g = new.joints["gx"]
    assert g.limits == (-10.0, 3200.0) and g.rapid == 24000.0
    assert g.source == {"origin": SRC, "limits": label, "rapid": "EXAMPLE control, parameter 'axis 1 rapid rate', "
                                                                 "read 2026-11-28"}
    assert new.joints["a"].xyz == (0.0, 1.5, -201.0) and new.joints["a"].rpy == (0.0, 0.0, 0.0)
    assert "pivot offset" in new.joints["a"].source["origin"] and new.joints["a"].source["limits"] == SRC
    assert new.joints["c"].rapid == 3600.0 and new.frames["tool"].xyz == (0.0, 52.0, -100.0)
    assert new.frames["tool"].rpy == (-90.0, 0.0, 0.0) and "tool table" in new.frames["tool"].source
    assert new.check_limits({"gx": -5.0, "gy": 0, "gz": 0, "c": 0, "a": 0}) is None
    assert ch.check_limits({"gx": -5.0, "gy": 0, "gz": 0, "c": 0, "a": 0}).code == "travel_limit"
    # the new geometry is in the kinematics: the tool sits 1.5 + 2 further along y and 1 lower at the zero pose
    assert np.allclose(new.tool_in_work([0] * 5)[:3, 3], [0.0, 53.5, 499.0], atol=1e-12)
    assert Chain.from_dict(new.to_dict()).to_dict() == new.to_dict()
    # a limited joint may become limited where it was endless
    w = Chain.from_dict(wire_dict()).set_values({"table.limits": {"value": [-360.0, 360.0], "source": label}})
    assert w.joints["table"].limits == (-360.0, 360.0) and not w.joints["table"].endless
    # refusals: no source, an unknown name, a value the loader would refuse
    with pytest.raises(MachineRefused) as e:
        ch.set_values({"gx.limits": {"value": [0.0, 1.0]}})
    assert e.value.refusal.code == "value_unset"
    with pytest.raises(MachineRefused, match="value_unset"):
        ch.set_values({"gx.limits": {"value": [0.0, 1.0], "source": ""}})
    for name in ("gq.limits", "gx.travel", "gx", "frame.grip.origin", "table.limits", "frame.tool.limits"):
        with pytest.raises(MachineError, match="unknown value name|is fixed"):
            ch.set_values({name: {"value": [0.0, 1.0], "source": label}})
    with pytest.raises(MachineError, match="lo < hi"):
        ch.set_values({"gx.limits": {"value": [5.0, 1.0], "source": label}})
    with pytest.raises(MachineError, match="outside its limits"):
        ch.set_values({"gz.limits": {"value": [-400.0, -1.0], "source": label}})       # park gz 0 is now outside
    with pytest.raises(MachineError, match="must be"):
        ch.set_values({"gx.limits": [0.0, 1.0]})


# ---------------------------------------------------------------- the shipped head and table files
def _head(mc):
    return dataclasses.replace(
        mc, kinematics="head", primary_axis=[0.0, 0.0, 1.0], secondary_axis=[1.0, 0.0, 0.0],
        axes={"x": "X", "y": "Y", "z": "Z", "primary": "C", "secondary": "A"},
        head_pivots={"primary": [0.0, 0.0, 150.0], "secondary": [0.0, 2.0, 120.0]}, limits={"A": [-95.0, 95.0]})


@pytest.mark.parametrize("kind", ["generic_3axis", "generic_5axis_ac", "pivots", "head"])
def test_from_mill_equals_the_mill_machine(kind):
    mc = post.MillMachine.load(MACHINES / ("generic_3axis.json" if kind == "generic_3axis"
                                           else "generic_5axis_ac.json"))
    tl = 0.0
    if kind == "pivots":
        mc = dataclasses.replace(mc, table_pivots={"primary": [0.0, 30.0, -120.0], "secondary": [5.0, -10.0, -80.0]})
    elif kind == "head":
        mc, tl = _head(mc), 40.0
    mc.validate()
    assert not mc.tcp
    ch = from_mill(mc, tool_length=tl)
    assert not ch.bodies and ch.unlimited == ["x", "y", "z"]
    names = [j.name for j in ch.moving()]
    assert names == ["x", "y", "z"] + (["primary", "secondary"] if mc.five else [])
    rng = np.random.default_rng(5)
    for _ in range(300):
        X = rng.uniform(-300, 300, 3)
        a = rng.uniform(-170, 170, 2) if mc.five else np.zeros(2)
        q = dict(zip(names, list(X) + list(a)))
        T = ch.tool_in_work(q)
        assert np.linalg.norm(T[:3, 3] - mc.from_machine(X, a[0], a[1], tl)) < 1e-9
        assert np.linalg.norm(T[:3, 2] - mc.axis_of(a[0], a[1])) < 1e-12
        letters = dict(zip([mc.axes[k] for k in ("x", "y", "z")], X))
        if mc.five:
            letters.update({mc.axes["primary"]: a[0], mc.axes["secondary"]: a[1]})
            # the inverse: the chain's solutions are the post's, and its linear solve is to_machine
            v = T[:3, 2]
            mine = sorted((round(s["primary"], 7), round(s["secondary"], 7)) for s in ch.rotary_for_axis(v))
            theirs = sorted((round(s[0], 7), round(s[1], 7)) for s in mc.solutions(v))
            assert mine == theirs and len(mine) == 2
            L = ch.solve_linear(T[:3, 3], {"primary": a[0], "secondary": a[1]})
            assert np.allclose([L["x"], L["y"], L["z"]], mc.to_machine(T[:3, 3], a[0], a[1], tl), atol=1e-9)
        assert ch.joints_from_words(letters) == pytest.approx(q)
    if kind == "head":          # a listed limit is carried, an unlisted rotary axis is endless
        assert ch.joints["secondary"].limits == (-95.0, 95.0) and ch.joints["primary"].endless
        assert ch.check_limits(dict(q, secondary=96.0)).code == "travel_limit"
    # a linear axis without a listed limit is not checked, and the chain says so; written out, it is refused
    assert ch.check_limits(dict(q, x=1e9)) is None
    with pytest.raises(MachineRefused, match="value_unset"):
        Chain.from_dict(ch.to_dict())
    mc.limits = dict(mc.limits, X=[-10.0, 10.0])
    assert from_mill(mc, tl).unlimited == ["y", "z"]
    assert from_mill(mc, tl).check_limits(dict(q, x=11.0)).detail["joint"] == "x"


# ---------------------------------------------------------------- values that are not finite numbers
NAN, INF = float("nan"), float("inf")
NOT_NUMBERS = (NAN, INF, -INF, True, "5", None)


def _not_finite(call):
    with pytest.raises(MachineRefused) as e:
        call()
    assert e.value.refusal.code == "value_not_finite" and e.value.refusal.code in CODES
    return e.value.refusal


def test_a_value_that_is_not_a_finite_number_never_reads_inside():
    """NaN, infinity, a bool and a string are refused by every function that takes joint values. Until the review
    of 2026-11-28 NaN and infinity on an endless joint read as inside, and True read as 1."""
    ch, w = Chain.from_dict(saw_dict()), Chain.from_dict(wire_dict())
    ok = [100.0, 100.0, -10.0, 0.0, 10.0]
    names = [j.name for j in ch.moving()]
    for bad in NOT_NUMBERS:
        for i in range(5):
            q = list(ok)
            q[i] = bad
            for form in (q, dict(zip(names, q))):
                r = ch.check_limits(form, where="sample 3")
                assert r is not None and r.code == "value_not_finite" and names[i] in r.reason
                assert "sample 3" in r.detail["where"]
                for call in (ch.fk, ch.tool_in_work, ch.words, ch.q_dict, lambda x: ch.frame("tool", x)):
                    assert names[i] in _not_finite(lambda: call(form)).reason
        # an endless joint has no limit, and still no place for such a value
        wq = {"trolley": 0.0, "table": bad, "car0": 1.0, "col1": 0.0, "car1": 1.0}
        assert w.check_limits(wq).code == "value_not_finite" and "table" in w.check_limits(wq).reason
        _not_finite(lambda: w.span("wire", wq))
        _not_finite(lambda: w.fit("table", bad, 0.0))
        _not_finite(lambda: w.fit("table", 10.0, bad))
        _not_finite(lambda: ch.fit("c", bad, 0.0))
        _not_finite(lambda: ch.fit("gx", bad, 0.0))
        _not_finite(lambda: w.joints_from_words({"X": bad, "Y": 0.0, "U": 0.0, "V": 0.0, "C": 0.0}))
        _not_finite(lambda: ch.rotary_for_axis([bad, 0.0, 1.0]))
        _not_finite(lambda: ch.pole([0.0, bad, 1.0]))
        _not_finite(lambda: ch.rotary_held([0.0, 0.0, 1.0], "c", bad))
        _not_finite(lambda: ch.solve_linear([bad, 0.0, 0.0], {"c": 0.0, "a": 10.0}))
        _not_finite(lambda: ch.solve_linear([0.0, 0.0, 0.0], {"c": bad, "a": 10.0}))     # was a LinAlgError
        _not_finite(lambda: ch.solve_linear([0.0, 0.0, 0.0], {"c": 0.0, "a": 10.0}, tool_point=(0.0, bad, 0.0)))
    for arr in (np.array([NAN, 0.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, INF, 0.0])):
        assert ch.check_limits(arr).code == "value_not_finite"
        _not_finite(lambda: ch.fk(arr))
    with pytest.raises(MachineRefused, match="value_not_finite"):
        ch.fk(np.array([True, False, False, False, False]))
    # plain and numpy numbers are values as before
    mixed = [100, np.float64(100.0), np.int64(-10), np.float32(0.0), 10]
    assert ch.check_limits(mixed) is None and ch.check_limits(np.array(ok)) is None
    assert ch.check_limits(np.array([1, 2, -3, 4, 5])) is None
    assert np.allclose(ch.tool_in_work(mixed), ch.tool_in_work(ok))


def test_names_are_matched_whole_against_one_strict_pattern():
    """One pattern for the id and every name, matched whole. Until the review of 2026-11-28 a trailing newline
    passed ("evil\\n") and a link could take a name the URDF writer generates."""
    for bad in ("evil\n", "../evil", "_a", "a__b", "a_", "9a", "Abc", "a b", ""):
        d = saw_dict()
        d["id"] = bad
        with pytest.raises(MachineError, match="chain id"):
            Chain.from_dict(d)
    bad_names = ("gx\n", "_gx", "gx_", "g__x", "9x", "g-x", "g x", "g.x", "", 5, None)

    def edits(name):
        yield lambda d: d["links"][1].update(name=name)
        yield lambda d: d["links"][0]["bodies"][0].update(name=name)
        yield lambda d: d["links"][0]["bodies"][0].update({"class": name})
        yield lambda d: d["links"][1]["joint"].update(role=name)
        yield lambda d: d["frames"].update({name: d["frames"]["tool"]})
    for name in bad_names:
        for k, edit in enumerate(edits(name)):
            if name is None and k == 3:
                continue                                    # no role is allowed
            d = saw_dict()
            edit(d)
            with pytest.raises(MachineError, match="must be|needs a class"):
                Chain.from_dict(d)
        for key in ("name", "class"):
            d = wire_dict()
            d["spans"][0][key] = name
            with pytest.raises(MachineError, match="must be|needs a class"):
                Chain.from_dict(d)
    for reserved in ("world", "tool0"):
        for edit in (lambda d: d["links"][1].update(name=reserved),
                     lambda d: d["frames"].update({reserved: d["frames"]["tool"]})):
            d = saw_dict()
            edit(d)
            with pytest.raises(MachineError, match="not one of"):
                Chain.from_dict(d)
    for clash in ("car0", "wire0", "world"):                # a span may not take the name of a link or a frame
        d = wire_dict()
        d["spans"][0]["name"] = clash
        with pytest.raises(MachineError, match="span name"):
            Chain.from_dict(d)
    for letter in ("\u00c9", "x", "XY", "1", ""):
        d = saw_dict()
        d["links"][1]["joint"]["word"] = letter
        with pytest.raises(MachineError, match="capital letter"):
            Chain.from_dict(d)
    # names with single underscores and digits are fine, also ones that look like generated names
    d = saw_dict()
    d["links"].append(fixed("work_frame", "world"))
    d["links"].append(fixed("tool0_frame", "table"))
    d["links"].append(fixed("table_top_fixed", "gx"))
    assert {"work_frame", "tool0_frame", "table_top_fixed"} <= set(Chain.from_dict(d).joints)
    # the id that from_mill makes from a machine name follows the same pattern
    mc = post.MillMachine.load(MACHINES / "generic_3axis.json")
    for name, want in (("My  Machine (5-axis)!", "my_machine_5_axis"), ("3x", "machine_3x"), ("__", "machine"),
                       ("evil\n", "evil")):
        mc.name = name
        assert from_mill(mc).id == want
