# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The Tesseract collision cell of a machine chain: boxes that touch and boxes that clear, the cut mode, a tree with
every joint moving in every sample, and the refusal when nothing can be checked.

Risk 1 of the design is tested first: Tesseract takes a kinematic group of five joints and a group that is one
branch of a tree. Every number in the chains built here is a TEST value. None describes a real machine."""
import pytest

import tesseract_robotics  # noqa: F401  (the module is skipped where tesseract-robotics is not installed)

np = pytest.importorskip("numpy")

from lithocam.machine import Chain, MachineError, MachineRefused  # noqa: E402
from lithocam.machine.collide import MachineCell  # noqa: E402
from test_machine_chain import SRC, lin, o, saw_dict, wire_dict  # noqa: E402
from test_machine_urdf import bodied_saw_dict  # noqa: E402


def body(name, shape, size, origin, cls, cutting=False):
    return {"name": name, "shape": shape, "size": size, "origin": origin, "class": cls, "cutting": cutting,
            "source": SRC}


def bodied_wire_dict():
    """The test tree with a wheel on carriage 0 and a deck on the turntable."""
    d = wire_dict()
    by = {L["name"]: L for L in d["links"]}
    by["car0"]["bodies"] = [body("wheel", "cylinder", [150.0, 40.0], o(r=-90), "wheel")]
    by["table"]["bodies"] = [body("deck", "cylinder", [400.0, 50.0], o(0, 0, -25), "table")]
    return d


def frame(x=0.0, y=0.0, z=0.0):
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


def saw_q(gz, gx=1000.0, gy=500.0, c=0.0, a=0.0):
    return [gx, gy, gz, c, a]


# ---------------------------------------------------------------- risk 1 of the design, first
def test_risk_1_tesseract_takes_a_five_joint_group_and_a_branch_of_a_tree(tmp_path):
    saw = MachineCell(Chain.from_dict(bodied_saw_dict()), tmp_path / "saw")
    assert saw.checked and saw.cell.joint_names == ["gx", "gy", "gz", "c", "a"] and saw.cell.ext_joints == []
    # the group's forward kinematics is the chain's: X 1000, Y 500, Z -100, C 90 puts the tool at (950, 500, 500)
    T = saw.cell.fk(np.array([1.0, 0.5, -0.1, np.pi / 2, 0.0]))
    assert np.allclose(T[:3, 3], [0.95, 0.5, 0.5], atol=1e-12)
    tree = MachineCell(Chain.from_dict(bodied_wire_dict()), tmp_path / "wire")
    assert tree.checked and tree.cell.joint_names == ["car0"]            # the branch that carries tool0
    assert tree.cell.ext_joints == ["trolley", "table", "col1", "car1"]  # set by name, per sample


# ---------------------------------------------------------------- two boxes
def _two_boxes():
    return {"schema": "lithocam.machine/1", "id": "test_boxes", "links": [
        {"name": "block", "parent": "world", "joint": {"type": "fixed", "origin": o(), "source": SRC},
         "bodies": [body("box", "box", [200.0, 200.0, 200.0], o(0, 0, 100), "fixture")]},
        lin("slide", "world", [1, 0, 0], [-1000, 1000], o(0, 0, 500)),
        dict(lin("ram", "slide", [0, 0, 1], [-400, 0]),
             bodies=[body("box", "box", [100.0, 100.0, 100.0], o(0, 0, 0), "ram")])],
        "frames": {"tool": {"link": "ram", "origin": o(), "source": SRC},
                   "work": {"link": "block", "origin": o(), "source": SRC}}}


def test_two_boxes_that_touch_and_two_that_clear(tmp_path):
    cell = MachineCell(Chain.from_dict(_two_boxes()), tmp_path)
    # the ram box spans z 450 + q .. 550 + q; the block top is at 200
    assert cell.in_collision_many([[0.0, -200.0], [0.0, -260.0], [0.0, -400.0], [300.0, -400.0],
                                   [140.0, -400.0], [160.0, -400.0]]).tolist() == [False, True, True, False,
                                                                                    True, False]
    assert cell.in_collision_many([{"slide": 0.0, "ram": -260.0}]).tolist() == [True]
    assert cell.first_contact([0.0, -200.0]) is None
    r = cell.first_contact([0.0, -260.0])
    assert r.code == "collision" and {r.detail["a"], r.detail["b"]} == {"block__box", "ram__box"}
    assert {r.detail["class_a"], r.detail["class_b"]} == {"fixture", "ram"} and r.detail["cut_mode"] is False
    assert r.detail["q"] == {"slide": 0.0, "ram": -260.0} and "touches" in r.reason
    # a move across the block between two clear ends is found by the sweep, not by the two ends
    a, b = [-300.0, -400.0], [300.0, -400.0]
    assert cell.in_collision_many([a, b]).tolist() == [False, False]
    assert cell.in_collision_swept(a, b) is True
    assert cell.in_collision_swept([-300.0, -200.0], [300.0, -200.0]) is False
    assert cell.in_collision_many([]).tolist() == []


def test_obstacles_as_box_and_mesh_and_their_refusals(tmp_path):
    cell = MachineCell(Chain.from_dict(_two_boxes()), tmp_path / "cell")
    assert cell.in_collision_many([[600.0, -300.0]]).tolist() == [False]
    cell.add_obstacle("post", "fixture", box=(100.0, 100.0, 300.0), frame=frame(600.0, 0.0, 150.0))
    assert cell.in_collision_many([[600.0, -300.0], [600.0, -100.0]]).tolist() == [True, False]
    assert cell.first_contact([600.0, -300.0]).detail["class_b" if cell.first_contact(
        [600.0, -300.0]).detail["b"] == "post" else "class_a"] == "fixture"
    # the same post as an STL mesh in mm (12 triangles), on the other side
    lo, hi = np.array([-50.0, -50.0, 0.0]), np.array([50.0, 50.0, 300.0])
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    tris = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6),
            (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    stl = tmp_path / "post.stl"
    stl.write_text("solid post\n" + "".join(
        "facet normal 0 0 0\nouter loop\n" + "".join("vertex {} {} {}\n".format(*c[i]) for i in t) +
        "endloop\nendfacet\n" for t in tris) + "endsolid post\n", encoding="utf-8")
    cell.add_obstacle("mesh_post", "fixture", mesh=stl, frame=frame(-600.0, 0.0, 0.0))
    assert cell.in_collision_many([[-600.0, -300.0], [-600.0, -100.0]]).tolist() == [True, False]
    for kw, pat in (({"box": (1, 1, 1), "mesh": stl}, "one of them"), ({}, "one of them"),
                    ({"box": (1, 1, 1), "parent": "nowhere"}, "not \"world\""), ({"box": (1, -1, 1)}, "positive")):
        with pytest.raises(MachineError, match=pat):
            cell.add_obstacle("x", "fixture", **kw)
    with pytest.raises(MachineError, match="already has a link"):
        cell.add_obstacle("post", "fixture", box=(1, 1, 1))
    with pytest.raises(MachineError, match="needs a class"):
        cell.add_obstacle("y", "", box=(1, 1, 1))


# ---------------------------------------------------------------- the cut mode
def test_a_cutting_body_may_touch_stock_and_bed_only_in_cut_mode(tmp_path):
    """Heights (mm): table top 0..100, bed 100..120, work frame at 120. The disc (radius 150) has its lowest point
    at 450 + gz, the motor (radius 80) at 520 + gz."""
    cell = MachineCell(Chain.from_dict(bodied_saw_dict()), tmp_path)
    assert cell.first_contact(saw_q(-320.0)) is None                    # disc 10 above the bed
    r = cell.first_contact(saw_q(-340.0))                               # disc 10 into the bed
    assert r.code == "collision" and {r.detail["a"], r.detail["b"]} == {"a__disc", "table__bed"}
    assert {r.detail["class_a"], r.detail["class_b"]} == {"blade", "bed"}
    cell.set_cut_mode(True)
    assert cell.first_contact(saw_q(-340.0)) is None                    # the bed may be cut
    r = cell.first_contact(saw_q(-360.0))                               # 10 into the table under the bed: never
    assert {r.detail["a"], r.detail["b"]} == {"a__disc", "table__top"} and r.detail["cut_mode"] is True
    assert "cut mode on" in r.reason
    cell.set_cut_mode(False)
    assert cell.first_contact(saw_q(-340.0)).code == "collision"        # off again: the bed is a collision again
    # a slab on the work frame, 30 thick (120..150): cut only in cut mode, also when added while the mode is on
    cell.add_obstacle("slab", "stock", box=(600.0, 400.0, 30.0), frame=frame(1000.0, 500.0, 15.0), parent="work")
    assert cell.in_collision_many([saw_q(-320.0), saw_q(-280.0)]).tolist() == [True, False]
    cell.set_cut_mode(True)
    assert cell.in_collision_many([saw_q(-320.0), saw_q(-340.0), saw_q(-360.0)]).tolist() == [False, False, True]
    assert cell.in_collision_swept(saw_q(-320.0, gx=900.0), saw_q(-320.0, gx=1100.0)) is False   # the cut itself
    cell.add_obstacle("slab2", "stock", box=(600.0, 400.0, 30.0), frame=frame(2000.0, 500.0, 15.0), parent="work")
    assert cell.first_contact(saw_q(-320.0, gx=2000.0)) is None
    # a part is not stock: the blade may not touch it in any mode
    cell.add_obstacle("part", "part", box=(200.0, 200.0, 30.0), frame=frame(1000.0, 1500.0, 15.0), parent="work")
    assert cell.first_contact(saw_q(-320.0, gy=1500.0)).detail["class_b" if cell.first_contact(
        saw_q(-320.0, gy=1500.0)).detail["b"] == "part" else "class_a"] == "part"
    # the motor is not a cutting body: a tall block under it is a collision in cut mode too. The block (120..400)
    # lies under the motor only (y 340..520), clear of the disc at y 548..552
    cell.add_obstacle("tall", "stock", box=(100.0, 180.0, 280.0), frame=frame(1000.0, 430.0, 140.0), parent="work")
    r = cell.first_contact(saw_q(-150.0))
    assert r.code == "collision" and {r.detail["a"], r.detail["b"]} == {"a__motor", "tall"}
    assert cell.first_contact(saw_q(-100.0)) is None
    cell.set_cut_mode(False)
    assert cell.in_collision_many([saw_q(-320.0), saw_q(-320.0, gx=2000.0)]).tolist() == [True, True]


# ---------------------------------------------------------------- a tree, every joint moving in every sample
def test_part_side_joints_move_per_sample_in_the_collision_check(tmp_path):
    """A block 3100 long on the turntable reaches the wheel (at y -1500) only when the table stands near 90 or 270
    degrees and the trolley is near the wheel."""
    cell = MachineCell(Chain.from_dict(bodied_wire_dict()), tmp_path)
    cell.add_obstacle("block", "stock", box=(3100.0, 300.0, 400.0), frame=frame(0.0, 0.0, 200.0), parent="work")

    def q(trolley, table, car0=500.0, col1=0.0, car1=500.0):
        return {"trolley": trolley, "table": table, "car0": car0, "col1": col1, "car1": car1}
    samples = [q(0, 0), q(0, 90), q(1000, 90), q(0, 270), q(0, 90, car0=1200.0), q(0, 450), q(0, 0)]
    assert cell.in_collision_many(samples).tolist() == [False, True, False, True, False, True, False]
    r = cell.first_contact(q(0, 90))
    assert {r.detail["a"], r.detail["b"]} == {"car0__wheel", "block"} and r.detail["q"]["table"] == 90.0
    assert cell.first_contact(q(0, 0)) is None
    # the block stands on the deck (one rigid group): not a collision
    assert cell.first_contact(q(-1500, 33)) is None
    # the trolley, a joint outside the kinematic group, carries the block past the wheel between two clear samples
    assert cell.in_collision_many([q(-600, 90), q(600, 90)]).tolist() == [False, False]
    assert cell.in_collision_swept(q(-600, 90), q(600, 90)) is True
    assert cell.in_collision_swept(q(-600, 0), q(600, 0)) is False
    # the table turns inside a move (clear up to 75 degrees, where the block's corner is 90 mm from the wheel)
    assert cell.in_collision_many([q(0, 60), q(0, 70), q(0, 75)]).tolist() == [False, False, False]
    assert cell.in_collision_swept(q(0, 60), q(0, 70)) is False
    assert cell.in_collision_swept(q(0, 75), q(0, 90)) is True
    # every joint differs between the two ends of one step
    assert cell.in_collision_swept(q(-40, 60, 480.0, -10.0, 300.0), q(20, 70, 520.0, 15.0, 340.0)) is False
    assert cell.in_collision_swept(q(-300, 75, 480.0, -10.0, 300.0), q(0, 90, 520.0, 15.0, 340.0)) is True


# ---------------------------------------------------------------- nothing to check is said, never passed
def test_a_machine_without_bodies_is_not_checked_and_says_so(tmp_path):
    cell = MachineCell(Chain.from_dict(saw_dict() | {"links": [dict(L, bodies=[]) for L in saw_dict()["links"]]}),
                       tmp_path)
    assert not cell.checked and not list(tmp_path.iterdir())
    r = cell.first_contact([0, 0, 0, 0, 0])
    assert r is not None and r.code == "collision_not_checked" and "no bodies" in r.reason
    for call in (lambda: cell.in_collision_many([[0, 0, 0, 0, 0]]), lambda: cell.in_collision_swept([0] * 5, [1] * 5),
                 lambda: cell.set_cut_mode(True), lambda: cell.add_obstacle("b", "stock", box=(1, 1, 1))):
        with pytest.raises(MachineRefused) as e:
            call()
        assert e.value.refusal.code == "collision_not_checked"


def test_a_sample_that_is_not_a_finite_number_never_reads_free(tmp_path):
    """Tesseract reports no contact for a NaN pose. Until the review of 2026-11-28 `first_contact([nan] * 5)` was
    None and `in_collision_many([[nan] * 5])` was [False]."""
    nan, inf = float("nan"), float("inf")
    cell = MachineCell(Chain.from_dict(bodied_saw_dict()), tmp_path / "saw")
    tree = MachineCell(Chain.from_dict(bodied_wire_dict()), tmp_path / "wire")
    assert cell.first_contact(saw_q(-320.0)) is None
    for bad in (nan, inf, -inf, True, "1", None):
        for i in range(5):
            q = saw_q(-320.0)
            q[i] = bad
            r = cell.first_contact(q)
            assert r is not None and r.code == "value_not_finite"
            for call in (lambda: cell.in_collision_many([saw_q(-320.0), q]),
                         lambda: cell.in_collision_swept(saw_q(-320.0), q),
                         lambda: cell.in_collision_swept(q, saw_q(-320.0))):
                with pytest.raises(MachineRefused) as e:
                    call()
                assert e.value.refusal.code == "value_not_finite"
        # a joint outside the kinematic group (set by name) is held to the same rule
        tq = {"trolley": 0.0, "table": bad, "car0": 500.0, "col1": 0.0, "car1": 500.0}
        assert tree.first_contact(tq).code == "value_not_finite"
        with pytest.raises(MachineRefused, match="value_not_finite"):
            tree.in_collision_many([tq])
    for Q in (np.full((1, 5), nan), np.array([saw_q(-320.0), [0.0, 0.0, 0.0, inf, 0.0]])):
        with pytest.raises(MachineRefused, match="value_not_finite"):
            cell.in_collision_many(Q)
    bad_frame = frame(nan, 0.0, 0.0)
    with pytest.raises(MachineError, match="finite"):
        cell.add_obstacle("b", "stock", box=(1.0, 1.0, 1.0), frame=bad_frame)
    assert cell.in_collision_many([saw_q(-320.0)]).tolist() == [False]       # the cell still answers
