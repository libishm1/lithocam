# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Enclosure check speed, round 3 (handoffs/encl_speed_round2_audit.md): a checker sees its settings edited in place
and a body removed from the cell; a cutter recorded without a noted mode, a tool recorded twice, no tool and a reused
backend; the body report and the swept pass put the cell's scene back; the IK memo keyed by the TCP; the expansion
records each tool's scene (program._expand to the swept pass and the body report). Every enclosure value is EXAMPLE
data."""
import math

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import cellscene, post  # noqa: E402
from lithocam.studio import enclosure, program  # noqa: E402
from lithocam.studio import post_validator as PV  # noqa: E402

HOME = np.asarray(program.HOME["ur10e"], float)
W = "EXAMPLE"
EXT = [(30.0, 150.0)]                 # an extension holder: 30 mm across, 150 mm long


def _backend(st):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    be = planner.make_backend(st, program.CELLS)
    if be is None:
        pytest.skip("collision checks need tesseract-robotics")
    be.set_tool_mode("spindle")
    errs, _ = cellscene.prepare(be, st)
    assert errs == [], errs
    return be


def _box(name, typ, centre_mm, size_mm, clearance=0.0):
    return {"name": name, "type": typ, "shape": "box", "size_mm": list(size_mm),
            "origin": {"xyz": list(centre_mm), "rpy": [0, 0, 0]}, "clearance_mm": clearance, "source": W}


def _tool0(q=HOME):
    return program.load_robot("ur10e").link_transforms(q)["tool0"][:3, 3] * 1000.0


def _tools():
    from lithocam.studio import api
    tm = api.Session("ur10e")._tool_map()
    return tm["S1"], tm["S2"], tm


def _bench_station(clearance=10.0, **kw):
    """A bench under the tool at HOME: S2 with the 150 mm extension reaches it, S1 does not (S1's tip 117 mm above)."""
    p = _tool0()
    bench = _box("bench", "load_station", [p[0], p[1], p[2] - 500.0], [400, 400, 200], clearance)
    return program.Station(robot="ur10e", enclosure={"bodies": [bench]}, **kw)


def _hits(rows):
    return [x for x in rows if x[5] != "sampled" or x[3] < x[4]]


def _moves(st, tid, tool, start=HOME, cutter=None):
    """A tool record (with the cutter it states, as program._expand writes it: `cutter` (extension mm, extension)) and
    two joint moves."""
    qa = start.copy()
    qa[0] -= 0.3
    rec = {"id": tid, "tcp": st.tool_tcp(tool).tolist()}
    if cutter is not None:
        rec["cutter"] = {"extension_mm": float(cutter[0]), "extension": [[float(a), float(b)] for a, b in cutter[1]],
                         "length_override": False}
    out = [post.Rec("tool", rec)] if tid else []
    return out + [post.Rec("movej", {"q": qa.tolist()}), post.Rec("movej", {"q": start.tolist()})]


# ------------------------------------------------------------------ the checker's settings and bodies
def test_settings_edited_in_place_are_checked():
    """The bench's clearance raised from 10 to 450 mm in the settings the checker holds, then a near-miss band: the
    checker builds again and gives the records of a checker built after the edit."""
    st = _bench_station()
    be = _backend(st)
    s = enclosure.settings(st)
    bc = enclosure.BodyCheck(be, s)
    Q = HOME[None]
    assert _hits(bc.path(Q)) == []
    s["obstacles"][0]["clearance_mm"] = 450.0
    want = enclosure.BodyCheck(be, s).path(Q)
    assert _hits(want) and bc.path(Q) == want
    s["near_miss_mm"] = 300.0
    want = enclosure.BodyCheck(be, s).path(Q)
    assert bc.path(Q) == want and bc.band == 300.0


def test_a_body_removed_from_the_cell_is_refused_not_passed():
    """The bench removed from the cell after the checker was built: path raises, the body report gives a
    not-checked violation, the swept pass gives no result (the validator refuses)."""
    from tesseract_robotics.tesseract_environment import RemoveLinkCommand
    s1, s2, tm = _tools()
    st = _bench_station()
    be = _backend(st)
    s = enclosure.settings(st)
    bc = enclosure.BodyCheck(be, s)
    assert bc.ok
    name = s["obstacles"][0]["name"]
    assert be.cell.env.applyCommand(RemoveLinkCommand(name))
    be.cell._mgr = None
    with pytest.raises(RuntimeError):
        bc.path(HOME[None])
    seg = program.Segment(0, "t", np.asarray([HOME]), np.zeros(1, bool), np.ones(1, bool), np.zeros((1, 3)))
    recs = enclosure.body_report(be, [seg], s)
    assert recs and recs[0]["state"] == "violation" and "not in the collision cell" in recs[0]["certificate"]
    be.note_tool_mode(s1.id, "spindle")
    be.set_cutter(s1)
    out = PV.swept_pass(st, _moves(st, s1.id, s1), program.load_robot("ur10e"), be, {s1.id: s1})
    assert out["encl_checked"] == 0 and len(out["encl_unproven"]) == 2


def test_a_change_of_the_obstacle_list_alone_builds_again(monkeypatch):
    """cell.obstacles edited without a scene command (no revision change): the checker builds again."""
    st = _bench_station()
    be = _backend(st)
    bc = enclosure.BodyCheck(be, enclosure.settings(st))
    n = [0]
    real = enclosure.BodyCheck._build

    def counted(self):
        n[0] += 1
        return real(self)
    monkeypatch.setattr(enclosure.BodyCheck, "_build", counted)
    rev = int(be.cell.env.getRevision())
    assert bc.refresh() and n[0] == 0
    be.cell.obstacles.append("not_a_body")
    try:
        assert bc.refresh() and n[0] == 1 and int(be.cell.env.getRevision()) == rev
    finally:
        be.cell.obstacles.pop()


# ------------------------------------------------------------------ the scene of each tool
def test_a_cutter_recorded_without_a_mode_is_used():
    """set_cutter alone (no note_tool_mode), long then short: tool_scene gives each cutter and the swept pass and the
    body report find the long tool's hits; a reset forgets them."""
    s1, s2, tm = _tools()
    st = _bench_station()
    be = _backend(st)
    be.reset_tool_scenes()
    be.set_cutter(s2, 150.0, EXT)
    be.set_cutter(s1)
    assert be.tool_scene(s2.id)[0] is None and be.tool_scene(s2.id)[1][0] is s2
    # the S2 record states the cutter it was planned with (orchestrator decision 2026-12-07: the record's cutter and
    # the planned scene must agree, test_the_record_and_the_scene_cutter_must_agree)
    recs = _moves(st, s1.id, s1) + _moves(st, s2.id, s2, cutter=(150.0, EXT))
    out = PV.swept_pass(st, recs, program.load_robot("ur10e"), be, {s1.id: s1, s2.id: s2})
    assert out["encl_hits"] and set(out["encl_hits"]) <= {4, 5}, out

    def seg(step, tid):
        return program.Segment(step, "t", np.asarray([HOME]), np.zeros(1, bool), np.ones(1, bool), np.zeros((1, 3)),
                               tool=tid)
    rep = enclosure.body_report(be, [seg(0, s1.id), seg(1, s2.id)], enclosure.settings(st))
    assert {r["step"] for r in rep if r["state"] == "violation"} == {1}
    be.reset_tool_scenes()
    assert be.tool_scene(s1.id) is None and be.tool_scene(s2.id) is None


def test_the_record_and_the_scene_cutter_must_agree():
    """Orchestrator decision 2026-12-07 (merge audit S2): swept_pass mounts the cutter of the planned scene
    (enclosure.mount_scene) and the one the tool record states ("cutter"); when they differ the rows get no result
    (enclosure and swept: the gate refuses), never a cast with either. When they agree the rows are checked."""
    s1, s2, tm = _tools()
    st = _bench_station()
    be = _backend(st)
    for stated, agree in (((0.0, []), False), ((150.0, [(30.0, 100.0)]), False), ((150.0, EXT), True)):
        be.reset_tool_scenes()              # the pass mounts the record's cutter too: each case from the planned scene
        be.note_tool_mode(s2.id, "spindle")
        be.set_cutter(s2, 150.0, EXT)                                 # planned with the 150 mm extension
        out = PV.swept_pass(st, _moves(st, s2.id, s2, cutter=stated), program.load_robot("ur10e"), be, {s2.id: s2})
        if agree:
            assert out["encl_checked"] == 2 and out["checked"] == 1 and not out["unproven"], out
            assert not out["encl_unproven"] and out["encl_hits"], out
        else:
            assert out["encl_checked"] == 0 and len(out["encl_unproven"]) == 2, (stated, out)
            assert out["checked"] == 0 and len(out["unproven"]) == 1, (stated, out)


def test_a_tool_recorded_with_two_cutters_is_refused():
    """S1 mounted with and without the extension: the swept pass gives its rows no result (enclosure and swept),
    the body report a not-checked violation."""
    s1, s2, tm = _tools()
    st = _bench_station()
    be = _backend(st)
    for args in ((s1, 150.0, EXT), (s1,)):
        be.note_tool_mode(s1.id, "spindle")
        be.set_cutter(*args)
    assert be.tool_scene(s1.id) is False
    out = PV.swept_pass(st, _moves(st, s1.id, s1), program.load_robot("ur10e"), be, {s1.id: s1})
    assert out["encl_checked"] == 0 and len(out["encl_unproven"]) == 2 and len(out["unproven"]) == 1
    seg = program.Segment(0, "t", np.asarray([HOME]), np.zeros(1, bool), np.ones(1, bool), np.zeros((1, 3)),
                          tool=s1.id)
    rep = enclosure.body_report(be, [seg], enclosure.settings(st))
    assert len(rep) == 1 and rep[0]["state"] == "violation" and "not known exactly" in rep[0]["certificate"]


def test_moves_without_a_tool_carry_no_cutter_and_the_scene_is_put_back():
    """The long cutter mounted last, motions before any tool record and a segment without a tool: no cutter, so no
    hit (until round 3 they carried the long cutter); the cell keeps the long cutter after both checks."""
    s1, s2, tm = _tools()
    st = _bench_station()
    be = _backend(st)
    be.note_tool_mode(s2.id, "spindle")
    be.set_cutter(s2, 150.0, EXT)
    before = be.cutter_state()
    assert _hits(enclosure.BodyCheck(be, enclosure.settings(st)).path(HOME[None]))
    out = PV.swept_pass(st, _moves(st, "", None), program.load_robot("ur10e"), be, {s2.id: s2})
    assert out["encl_checked"] == 2 and out["encl_hits"] == [] and out["hits"] == []
    assert be.cutter_state() == before
    seg = program.Segment(0, "t", np.asarray([HOME]), np.zeros(1, bool), np.ones(1, bool), np.zeros((1, 3)))
    assert [r for r in enclosure.body_report(be, [seg], enclosure.settings(st)) if r["state"] == "violation"] == []
    assert be.cutter_state() == before


def test_the_body_report_puts_the_scene_back():
    """A body report over a long-tool step with the short tool mounted: the short cutter is mounted after."""
    s1, s2, tm = _tools()
    st = _bench_station()
    be = _backend(st)
    for t, args in ((s2, (150.0, EXT)), (s1, ())):
        be.note_tool_mode(t.id, "spindle")
        be.set_cutter(t, *args)
    before = be.cutter_state()
    seg = program.Segment(0, "t", np.asarray([HOME]), np.zeros(1, bool), np.ones(1, bool), np.zeros((1, 3)),
                          tool=s2.id)
    assert [r for r in enclosure.body_report(be, [seg], enclosure.settings(st)) if r["state"] == "violation"]
    assert be.cutter_state() == before == (s1.id, 0.0, (), False)


# ------------------------------------------------------------------ the IK memo
def test_the_ik_memo_is_keyed_by_the_tcp():
    """_linear_link_point with one memo, the same ends and start joints, two TCPs (100 and 350 mm): each call gives
    the answer of a call without the memo."""
    r = program.load_robot("ur10e")
    prim = {"frame": "forearm_link", "a": np.zeros(3), "b": np.zeros(3), "r": 0.06, "label": "elbow"}
    zone = {"name": "z", "kind": "keep_out", "shape": "box", "T": np.eye(4), "half": np.array([0.05, 0.05, 0.05])}
    zone["T"][:3, 3] = r.link_transforms(HOME)["forearm_link"][:3, 3] + [0.0, 0.0, 0.35]

    def pt(F):
        A, B = enclosure._ends(F[None], prim)
        return float(enclosure.segment_value(zone, A, B)[0]) - prim["r"]
    t1, t2 = np.eye(4), np.eye(4)
    t1[2, 3], t2[2, 3] = 0.10, 0.35
    r.tcp_offset = t1
    Pa = np.asarray(r.tcp(HOME), float)
    Pb = Pa.copy()
    Pb[:3, 3] += [0.0, 0.25, -0.1]
    memo = {}
    got = [enclosure._linear_link_point(r, prim, Pa, Pb, HOME, t, pt, None, memo) for t in (t1, t2)]
    want = [enclosure._linear_link_point(r, prim, Pa, Pb, HOME, t, pt) for t in (t1, t2)]
    assert got == want and want[0] != want[1]


# ------------------------------------------------------------------ the expansion records the scenes
def test_the_expansion_records_each_tools_scene_for_the_checks():
    """program.expand of S2 with the 150 mm extension, then S1 (mounted last), each moving to HOME over the bench:
    the backend holds each tool's mode and cutter, the posted S2 motions carry enclosure hits and the S1 motions do
    not, and the body report's violations are on the S2 steps."""
    s1, s2, tm = _tools()
    st = _bench_station(tool_extensions={s2.id: 150.0})
    be = _backend(st)
    qa = HOME.copy()
    qa[0] -= 0.3
    home = np.degrees(HOME).tolist()
    away = np.degrees(qa).tolist()
    prog = program.Program("T", [program.Step("set_tool", {"tool": s2.id, "extension": "30,150"}),
                                 program.Step("movej", {"joints": away}), program.Step("movej", {"joints": home}),
                                 program.Step("set_tool", {"tool": s1.id}),
                                 program.Step("movej", {"joints": away}), program.Step("movej", {"joints": home})])
    ex = program.expand(st, program.load_robot("ur10e"), prog, tm, None, HOME, backend=be)
    assert be.tool_scene(s2.id) == ("spindle", (s2, 150.0, EXT, False))
    assert be.tool_scene(s1.id)[0] == "spindle" and be.tool_scene(s1.id)[1][:2] == (s1, 0.0)
    tool, hit = {}, []
    cur = None
    for k, x in enumerate(ex.records):
        if x.kind == "tool":
            cur = x.data.get("id")
        elif x.kind in ("movej", "movel") and x.data.get("encl") is not None:
            tool[k] = cur
            if x.data["encl"][1]:
                hit.append(k)
    assert hit and {tool[k] for k in hit} == {s2.id}, (hit, tool)
    lim = [r for r in ex.stats["limits"]["records"] if r["state"] == "violation" and r.get("sample") is not None]
    assert lim and {r["step"] for r in lim} <= {0, 1, 2}


def test_a_spindle_tool_without_a_recorded_cutter_is_refused():
    """A spindle tool the backend holds no cutter for (nothing recorded, or only its mode): its rows get no result
    and its body report step a not-checked violation, never the cutter mounted at the time."""
    s1, s2, tm = _tools()
    st = _bench_station()
    be = _backend(st)
    be.set_cutter(s2, 150.0, EXT)
    for note in (False, True):
        be.reset_tool_scenes()
        if note:
            be.note_tool_mode(s1.id, "spindle")
        out = PV.swept_pass(st, _moves(st, s1.id, s1), program.load_robot("ur10e"), be, {s1.id: s1})
        assert out["encl_checked"] == 0 and len(out["encl_unproven"]) == 2 and len(out["unproven"]) == 1, note
    seg = program.Segment(0, "t", np.asarray([HOME]), np.zeros(1, bool), np.ones(1, bool), np.zeros((1, 3)),
                          tool=s1.id)
    rep = enclosure.body_report(be, [seg], enclosure.settings(st))
    assert len(rep) == 1 and "not known exactly" in rep[0]["certificate"]


def test_a_reused_backend_records_the_later_expansion_only():
    """The same backend expands S2 with the extension, then S2 without it: the second expansion's scene is S2
    without the extension (not refused as two cutters), and its motions carry no enclosure hit."""
    s1, s2, tm = _tools()
    st = _bench_station(tool_extensions={s2.id: 150.0})
    be = _backend(st)
    home = np.degrees(HOME).tolist()
    away = np.degrees(HOME - [0.3, 0, 0, 0, 0, 0]).tolist()

    def run(ext):
        p = {"tool": s2.id, "extension": "30,150"} if ext else {"tool": s2.id}
        st.tool_extensions = {s2.id: 150.0} if ext else {}
        prog = program.Program("T", [program.Step("set_tool", p), program.Step("movej", {"joints": away}),
                                     program.Step("movej", {"joints": home})])
        return program.expand(st, program.load_robot("ur10e"), prog, tm, None, HOME, backend=be)
    run(True)
    ex = run(False)
    assert be.tool_scene(s2.id) == ("spindle", (s2, 0.0, [], False))
    assert not [x for x in ex.records if x.data.get("encl") is not None and x.data["encl"][1]]
