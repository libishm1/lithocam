# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Claim C3, the posted program is the plan: every record kind is written as motion or I/O that reads back, or the
post is refused with the record kind and its place. No writer drops a record, comments it out or downgrades it.

Each case posts a short program with and without one record. A written record must add at least one statement that is
not a comment (motions and I/O are also read back); a refused record must raise a ValueError that names its kind and
its index. Audit positioner_fix5 item 4: write_gcode turned movec, table, tool_length, io_set, io_wait and call into
comments, the native writers dropped unknown kinds, and plug-in posts commented out tool_length."""
import json
import re
from collections import Counter
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from lithocam import post, posts_compat  # noqa: E402
from lithocam.post import Rec  # noqa: E402
from lithocam.posts_compat import parsers, registry  # noqa: E402
from test_post_gcode import machine, pose  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MACHINES = ROOT / "examples" / "gcode_machines"
CELL_IO = {"urscript": ROOT / "cells" / "ur10e_io.json", "krl": ROOT / "cells" / "kr120_io.json",
           "rapid": ROOT / "cells" / "irb6700_io.json"}
PLUGINS = ["kuka_krc4", "universal_robots", "abb_rapid_irc5"]     # parsed posts of the three native families
GRIP = {"urscript": "  rg_grip({width}, {force})", "krl": "GRIP({width}, {force})",
        "rapid": "Grip {width}, {force}"}
# the cell's routines a template or call record may name (round 8: no default names)
ROUTINES = {"GRIP": ["num", "num"], "rg_grip": ["num", "num"], "CLEAN_NOZZLE": []}
Z = (0, 0, 1)
Q = [[0.1, -1.2, 1.4, -0.2, 1.57, 0.3], [0.12, -1.1, 1.3, -0.25, 1.55, 0.31],
     [0.15, -1.0, 1.2, -0.3, 1.5, 0.32], [0.2, -1.0, 1.25, -0.3, 1.5, 0.4]]
P = [pose((600, 100, 400), Z), pose((600, 100, 300), Z), pose((650, 150, 300), Z), pose((550, 0, 350), Z)]

KINDS = ["comment", "tool", "tool_length", "speed", "movej", "movel", "movec", "dwell", "pause", "io_set", "io_wait",
         "table", "table_io", "table_e1", "gripper", "call", "io_map", "spindle", "water", "tool_change", "bogus"]


def robot_rec(kind):
    return {"comment": Rec("comment", {"text": "kinds marker"}),
            "tool": Rec("tool", {"id": "T2", "tcp": pose((0, 0, 250), (0, 0, -1)), "mass": 3.0}),
            "tool_length": Rec("tool_length", {"id": "T1", "nominal_mm": 120.0, "tol_mm": 0.5,
                                               "tcp": pose((0, 0, 200), (0, 0, -1))}),
            "speed": Rec("speed", {"linear": 77.0, "joint": 0.3}),
            "movej": Rec("movej", {"q": Q[2], "pose": P[2]}),
            "movel": Rec("movel", {"q": Q[2], "pose": P[2], "v": 30.0}),
            "movec": Rec("movec", {"q_via": Q[2], "pose_via": P[2], "q": Q[3], "pose": P[3], "v": 30.0}),
            "dwell": Rec("dwell", {"seconds": 1.25}),
            "pause": Rec("pause", {"seconds": -1, "text": "check the clamp"}),
            "io_set": Rec("io_set", {"port": 5, "value": True}),
            "io_wait": Rec("io_wait", {"port": 6, "value": True}),
            "table": Rec("table", {"deg": 90.0}),
            "table_io": Rec("table", {"deg": 90.0, "driven": "io",
                                      "ops": [["do", 7, True], ["wait_di", 8, True], ["do", 7, False]]}),
            "table_e1": Rec("table", {"deg": 30.0, "driven": "e1"}),
            "gripper": Rec("gripper", {"width": 40.0, "force": 20.0}),
            "call": Rec("call", {"name": "CLEAN_NOZZLE"}),
            "io_map": Rec("io_map", {"path": "x", "io": None}),
            "spindle": Rec("spindle", {"rpm": 9000.0, "on": True}),
            "water": Rec("water", {"on": True}),
            "tool_change": Rec("tool_change", {"id": "T2", "mode": "manual"}),
            "bogus": Rec("bogus_motion", {"q": Q[2]})}[kind]


def robot_program(extra):
    e1 = any(r.kind == "table" and r.data.get("driven") == "e1" for r in extra)
    last = dict({"q": Q[1], "pose": P[1]}, **({"e1": 30.0} if e1 else {}))      # its speed: the speed record
    # a table driven as E1 declares its role on the start record (positioner fix 5: declared, never guessed)
    start = Rec("start", dict({"name": "kinds"}, **({"axes": {"e1": "turntable"}} if e1 else {})))
    return [start, Rec("tool", {"id": "T1", "tcp": np.eye(4), "mass": 2.5}),
            Rec("movej", dict({"q": Q[0], "pose": P[0]}, **({"e1": 0.0} if e1 else {})))] + extra + [Rec("movel", last),
                                                                                         Rec("end")]


def gcode_rec(kind):
    v = {"movej": Rec("movej", {"q": [0.0] * 6, "pose": pose((10, 10, 20), Z)}),
         "movel": Rec("movel", {"q": [0.0] * 6, "pose": pose((10, 0, 5), Z), "cut": True, "v": 10.0}),
         "movec": Rec("movec", {"q_via": [0.0] * 6, "pose_via": pose((10, 10, 5), Z), "q": [0.0] * 6,
                                "pose": pose((20, 0, 5), Z), "v": 10.0, "cut": True}),
         "speed": Rec("speed", {"linear": 7.0}),
         "table_io": Rec("table", {"deg": 90.0, "driven": "io", "ops": [["do", 7, True]]})}
    return v.get(kind) or robot_rec(kind)


def gcode_program(extra):
    def cut(p, v=None):
        return Rec("movel", dict({"q": [0.0] * 6, "pose": pose(p, Z), "cut": True}, **({"v": v} if v else {})))
    return [Rec("start", {"name": "kinds"}), Rec("speed", {"linear": 12.0}), Rec("tool_change", {"id": "T1"}),
            Rec("spindle", {"rpm": 8000.0, "on": True}),
            Rec("movel", {"q": [0.0] * 6, "pose": pose((0, 0, 20), Z), "cut": False}),
            cut((0, 0, 5), 10.0)] + extra + [cut((30, 0, 5)), Rec("spindle", {"rpm": 0.0, "on": False}), Rec("end")]


# what each writer must do with each kind: "w" written (and read back where a reader exists), "r" refused
NATIVE = {"comment": "w", "tool": "w", "tool_length": "w", "speed": "w", "movej": "w", "movel": "w", "movec": "r",
          "dwell": "w", "pause": "w", "io_set": "w", "io_wait": "w", "table": "w", "table_io": "w", "table_e1": "w",
          "gripper": "w", "gripper_none": "r", "call": "w", "io_map": "w", "spindle": "w", "water": "w",
          "tool_change": "w", "bogus": "r"}
EXPECT = {"krl": NATIVE, "rapid": NATIVE, "urscript": dict(NATIVE, table_e1="r"),
          # G-code: the mill's tool is the tool_change record (T word, length compensation); the robot TCP of a tool
          # record has no G-code meaning and stays a comment ("c"), the one comment this test allows
          "gcode": dict(NATIVE, tool_length="r", movec="w", io_set="r", io_wait="r", table_io="r", table_e1="r",
                        gripper="r", call="r", tool="c")}
COMMENT = {"krl": ";", "rapid": "!", "urscript": "#"}


def statements(text, dialect):
    """Lines that are not comments (KRL ;, RAPID !, URScript #, G-code (..), line numbers removed), counted."""
    out = Counter()
    for ln in text.splitlines():
        if dialect == "gcode":
            s = re.sub(r"\([^)]*\)", "", re.sub(r"^N\d+\s*", "", ln.strip())).strip()
        else:
            s = ln.split(COMMENT[dialect], 1)[0].strip()
        if s:
            out[s] += 1
    return out


def added(text, base, dialect):
    """Statements the record added: more than none, else it was dropped or written as a comment."""
    return +(statements(text, dialect) - statements(base, dialect))


def refused(call, kind, index):
    with pytest.raises(ValueError) as e:
        call()
    msg = str(e.value)
    name = "bogus_motion" if kind == "bogus" else ("table" if kind.startswith("table") else kind.split("_none")[0])
    # the record named with its index and kind ("record 3 (io_set)", or the movec refusal's "record 3 is a circular
    # move (movec)")
    assert "record {} ({})".format(index, name) in msg or \
        "record {} is a circular move ({})".format(index, name) in msg or (kind == "table_e1" and "E1" in msg), msg
    return msg


def native_case(dialect, kind):
    rk = "gripper" if kind == "gripper_none" else kind
    opt = dict({} if kind == "gripper_none" else {"gripper_call": GRIP[dialect]}, routines=ROUTINES)
    if kind in ("spindle", "water", "tool_change", "io_map"):
        opt["io"] = str(CELL_IO[dialect])
    rec = robot_rec(rk)
    if kind == "io_map":
        rec = Rec("io_map", {"path": opt.pop("io"), "io": json.loads(CELL_IO[dialect].read_text(encoding="utf-8"))})
    with_, without = robot_program([rec]), robot_program([])
    return with_, without, opt


@pytest.mark.parametrize("dialect", ["krl", "rapid", "urscript"])
@pytest.mark.parametrize("kind", KINDS + ["gripper_none"])
def test_native_writers_write_or_refuse_every_record_kind(dialect, kind):
    with_, without, opt = native_case(dialect, kind)
    if EXPECT[dialect][kind] == "r":
        refused(lambda: post.write(with_, dialect, **opt), kind, 3)
        return
    text, base = post.write(with_, dialect, **opt), post.write(without, dialect, **opt)
    if kind == "comment":
        assert "kinds marker" in text
    elif kind == "io_map":                            # the cell I/O definition: the same program as the io option
        assert text == post.write(without, dialect, io=str(CELL_IO[dialect]), **opt)
    elif kind == "table_e1":                          # the table turns with the next motion: E1 reads back
        # E1 on every motion once declared (no default): 0 before the turn, 30 deg with the next motion
        assert [e for e in post.external_axes(text, dialect) if e is not None] == [0.0, 30.0]
    else:
        assert added(text, base, dialect), "record {} dropped or commented".format(kind)
    got = [m for m in post.read_motions(text, dialect)]
    assert len(got) == len(post.read_motions(base, dialect)) + (1 if kind in ("movej", "movel") else 0)
    io = {"krl": parsers.parse_krl, "rapid": parsers.parse_rapid}.get(dialect)
    if kind in ("io_set", "io_wait") and io is not None:
        want = {"kind": "do" if kind == "io_set" else "wait_di", "port": with_[3].data["port"], "value": True}
        assert [{k: e[k] for k in want} for e in io(text) if e["kind"] in ("do", "wait_di")] == [want]


@pytest.mark.parametrize("kind", KINDS)
def test_gcode_writes_or_refuses_every_record_kind(kind):
    mc = post.MillMachine.from_dict(dict(machine("generic_3axis.json").to_dict(),
                                         arcs=True, line_numbers=False))
    rec = gcode_rec(kind)
    if kind == "io_map":
        rec = Rec("io_map", {"path": "x", "io": None})
    with_, without = gcode_program([rec]), gcode_program([])
    if EXPECT["gcode"][kind] == "r":
        refused(lambda: post.write_gcode(with_, mc), kind, 6)
        return
    text, base = post.write_gcode(with_, mc)[0], post.write_gcode(without, mc)[0]
    if kind == "comment":
        assert "kinds marker" in text
    elif EXPECT["gcode"][kind] == "c":
        assert not added(text, base, "gcode") and "(tool T2)" in text
    elif kind != "io_map":
        assert added(text, base, "gcode"), "record {} dropped or commented".format(kind)
    chk = post.compare_gcode(with_, [text], mc)
    assert chk.ok and chk.n == len(post.cl_points(with_)), (chk, text)
    if kind == "movec":                               # through (10, 10) to (20, 0): clockwise about (10, 0)
        assert "G17 G2 X20.000 I10.000 J0.000" in text.splitlines()
        assert chk.n == len(post.cl_points(without)) + 2


def test_gcode_movec_is_refused_where_no_arc_can_say_it():
    m3 = machine("generic_3axis.json")                  # arcs false
    arcs = post.MillMachine.from_dict(dict(m3.to_dict(), arcs=True, line_numbers=False))
    c = gcode_rec("movec")
    tilted = Rec("movec", dict(c.data, pose_via=pose((10, 10, 6), Z)))              # not in a principal plane
    line = Rec("movec", dict(c.data, pose_via=pose((15, 0, 5), Z)))                 # start, via, end on a line
    for mc, rec, why in ((m3, c, "arcs false"), (arcs, tilted, "plane"), (arcs, line, "one line")):
        msg = refused(lambda: post.write_gcode(gcode_program([rec]), mc), "movec", 6)
        assert why in msg
    first = [r for r in gcode_program([]) if r.kind != "movel"]                      # no start point before it
    refused(lambda: post.write_gcode(first[:4] + [c] + first[4:], arcs), "movec", 4)


@pytest.mark.parametrize("name", PLUGINS)
@pytest.mark.parametrize("kind", KINDS + ["gripper_none"])
def test_plugin_posts_write_or_refuse_every_record_kind(name, kind):
    info = registry.get(name)
    with_, without, opt = native_case(info.native, kind)
    opt = {k: v for k, v in opt.items() if k != "io"}
    if kind in ("spindle", "water", "tool_change"):
        opt["io"] = str(CELL_IO[info.native])
    if kind == "io_map":
        with_ = robot_program([Rec("io_map", {"path": "x", "io": None})])
    want = {"tool_length": "r", "bogus": "r", "gripper_none": "r", "movec": "w" if info.capabilities.get("circular")
            else "r", "table_e1": "w" if info.capabilities.get("external_axes") else "r",
            # the vendored Universal Robots post writes RunCode text as a comment ('# code'): refused
            "gripper": "r" if name == "universal_robots" else "w"}.get(kind, "w")
    if want == "r":
        refused(lambda: posts_compat.post_program(with_, name, **opt), kind, 3)
        return
    r, b = posts_compat.post_program(with_, name, **opt), posts_compat.post_program(without, name, **opt)
    assert r.readback == "PASS", r.readback                                       # motions and I/O read back
    text, base = r.text(), b.text()
    if kind == "comment":
        assert "kinds marker" in text
    elif kind == "table_e1":
        assert any(abs((e.get("e1") or 0) - 30.0) < 1e-6 for e in parsers.parse_files(
            {p: x.decode() for p, x in r.files.items()}, info.native, r.main) if e["kind"] == "movel")
    elif kind != "io_map":
        assert added(text, base, info.native), "record {} dropped or commented".format(kind)


def test_a_plugin_post_without_digital_io_refuses_io_records():
    with_ = robot_program([robot_rec("io_set")])
    refused(lambda: posts_compat.post_program(with_, "aubo"), "io_set", 3)
    refused(lambda: posts_compat.post_program(robot_program([robot_rec("io_wait")]), "aubo"), "io_wait", 3)


def test_a_tool_change_without_length_compensation_refuses_the_machine_post():
    # the shipped file lists no pockets: G43 H{pocket} cannot be written, and a wrong active tool length drives the
    # tool into the stone. Refused with the field to fill; a SIMULATION ONLY program keeps the warning
    bare = post.MillMachine.load(MACHINES / "generic_3axis.json")
    recs = gcode_program([])
    msg = refused(lambda: post.write_gcode(recs, bare), "tool_change", 2)
    assert "tool_change.pockets.T1" in msg and "SIMULATION ONLY" in msg
    sim = [Rec("start", {"name": "kinds_SIMONLY"})] + recs[1:]
    warn = []
    text = post.write_gcode(sim, bare, warnings=warn)[0]
    assert "G43" not in text and any(w.startswith("SIMULATION ONLY: no tool length") for w in warn)
    assert "G43 H1" in post.write_gcode(recs, machine("generic_3axis.json", line_numbers=False))[0].splitlines()
