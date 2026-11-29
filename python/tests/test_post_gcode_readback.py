# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The G-code read-back models or refuses every word that changes where the machine goes.

Until 2026-11-28 `post.gcode_points` acted on G0 to G3 and G17 to G19 and ignored every other word: a G91 line put
before the first motion passed `compare_gcode`, although the machine would then move incrementally. The reader now
accepts the words of `post.readback_words` and refuses every other one with the typed refusal `gcode_not_modelled`.
The writer scans its own output with the same rules, so a machine file whose template holds such a word is not
posted."""
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from lithocam import post  # noqa: E402
from lithocam.machine import CODES  # noqa: E402
from test_post_gcode import ac_machine, pose, recs_from  # noqa: E402
from test_post_gcode_chain import HAND_PROGRAM, SAW, recs_at, saw  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MACHINES = ROOT / "examples" / "gcode_machines"
Z = (0, 0, 1)
CUT3 = [((0, 0, 20.0), Z, False), ((0, 0, 5.0), Z, True), ((50, 0, 5.0), Z, True), ((50, 40, 5.0), Z, True)]


def tilt(a):
    return (0.0, -math.sin(math.radians(a)), math.cos(math.radians(a)))


CUT5 = [((0, 0, 20.0), tilt(5), False), ((0, 0, 5.0), tilt(5), True), ((40, 0, 5.0), tilt(12), True),
        ((80, 0, 5.0), tilt(30), True)]


def refused(call):
    with pytest.raises(post.GcodeError) as e:
        call()
    r = e.value.refusal
    assert r.code == "gcode_not_modelled" and r.code in CODES and str(e.value).startswith("gcode_not_modelled: ")
    return r


def insert(text, line, before=None, after=None):
    """`text` with `line` put before the first line that starts with `before`, or after the last with `after`."""
    L = text.splitlines()
    if before is not None:
        i = next(k for k, ln in enumerate(L) if ln.lstrip("N0123456789 ").startswith(before))
    else:
        i = max(k for k, ln in enumerate(L) if ln.lstrip("N0123456789 ").startswith(after)) + 1
    return "\n".join(L[:i] + [line] + L[i:]) + "\n"


def programs():
    """(name, machine, records, text) for each shipped machine file."""
    m3 = post.MillMachine.load(MACHINES / "generic_3axis.json")
    m5 = post.MillMachine.load(MACHINES / "generic_5axis_ac.json")
    mc = post.MillMachine.load(SAW)
    out = []
    for name, m, recs in (("3axis", m3, recs_from(CUT3)), ("table", m5, recs_from(CUT5)),
                          ("saw", mc, recs_at(mc, [(1000.0, 1000.0, 200.0, -60.0, 0.0),
                                                   (1400.0, 1000.0, 200.0, -60.0, 0.0),
                                                   (1400.0, 1300.0, 200.0, 20.0, 30.0)]))):
        out.append((name, m, recs, post.write_gcode(recs, m)[0]))
    return out


# ---------------------------------------------------------------- the confirmed case
def test_g91_before_the_first_motion_is_refused_on_every_shipped_machine():
    for name, mc, recs, text in programs():
        assert post.compare_gcode(recs, [text], mc).ok, name
        bad = insert(text, "G91", before="G0 ")
        r = refused(lambda: post.compare_gcode(recs, [bad], mc))
        assert r.detail["word"] == "G91" and r.detail["block"] == "G91" and "G91" in r.reason, name
        assert refused(lambda: post.gcode_points(bad, mc)).detail["line"] == bad.splitlines().index("G91") + 1
        # the same word hidden on a motion line, in lower case, or with a line number
        for line in ("G91 G0 Z50.000", "g91", "N5 G91"):
            assert refused(lambda: post.gcode_points(insert(text, line, before="G0 "), mc)).detail["word"] == "G91"


# ---------------------------------------------------------------- every word that is not modelled
NOT_MODELLED = ["G20", "G92 X0 Y0 Z0", "G52 X10", "G53", "G55", "G59", "G54.1 P1", "G68 X0 Y0 R30", "G51 X0 P2",
                "G41 D1", "G42 D1", "G43 H1", "G43.4 H1", "G44 H1", "G81 Z-5 R2 F100", "G83 Z-5 Q1", "G73 Z-5",
                "G28 Z0", "G30", "G10 L2 P1 X5", "G65 P9000", "G64", "G61", "G15", "G16", "G18.1", "G90.1", "G91.1",
                "G98", "G99", "G5", "G7", "G33 Z-1", "G38.2 Z-5", "G96 S100", "G0.5", "G1.1", "G777",
                "M6", "M7", "M1", "M19", "M29", "M48", "M60", "M97 P10", "M98 P1001", "M99", "M777", "M3.5",
                "B10", "W-5", "U3", "E1", "Q2", "R5", "L3", "G1 X1 Y1 R5", "G1 I5", "I5 J5"]


@pytest.mark.parametrize("line", NOT_MODELLED)
def test_a_word_that_is_not_modelled_is_refused(line):
    mc = post.MillMachine.load(SAW)                     # no work offset, no compensation, no arcs in this file
    recs = recs_at(mc, [(1000.0, 1000.0, 200.0, -60.0, 0.0), (1400.0, 1000.0, 200.0, -60.0, 0.0)])
    text = post.write_gcode(recs, mc)[0]
    assert post.compare_gcode(recs, [text], mc).ok
    for where in ({"before": "G0 "}, {"after": "G1 "}):
        refused(lambda: post.compare_gcode(recs, [insert(text, line, **where)], mc))


def test_words_that_depend_on_the_machine_file():
    m3 = post.MillMachine.load(MACHINES / "generic_3axis.json")
    mc = post.MillMachine.load(SAW)
    assert post.readback_words(m3) == {
        "g": [0.0, 1.0, 4.0, 17.0, 18.0, 19.0, 21.0, 40.0, 80.0, 90.0, 93.0, 94.0], "work_offsets": [54.0],
        "comp_on": [43.0], "comp_off": [49.0], "m": [0.0, 2.0, 3.0, 4.0, 5.0, 8.0, 9.0, 30.0, 98.0, 99.0],
        "letters": sorted("XYZFSTHDPOIJK")}
    assert post.readback_words(mc) == {
        "g": [0.0, 1.0, 4.0, 17.0, 18.0, 19.0, 21.0, 40.0, 80.0, 90.0, 93.0, 94.0], "work_offsets": [],
        "comp_on": [], "comp_off": [], "m": [0.0, 2.0, 3.0, 4.0, 5.0, 8.0, 9.0, 30.0, 98.0, 99.0],
        "letters": sorted("XYZCAFSTHDPOIJK")}
    tcp = ac_machine(tcp=True)
    assert post.readback_words(tcp)["comp_on"] == [43.4] and 2.0 not in post.readback_words(tcp)["g"]
    recs = recs_from(CUT3)
    text = post.write_gcode(recs, m3)[0]
    # the work offset the file states, and the length compensation of its template, are accepted; others are not
    assert "G54" in text.splitlines() or any(ln.endswith("G54") for ln in text.splitlines())
    assert post.compare_gcode(recs, [insert(text, "G54", before="G0 ")], m3).ok
    assert post.compare_gcode(recs, [insert(text, "G43 H1", before="G0 ")], m3).ok
    assert post.compare_gcode(recs, [insert(text, "G4 P0.5", after="G1 ")], m3).ok
    assert post.compare_gcode(recs, [insert(text, "G90 G21 G94 G40 G80 G17", before="G0 ")], m3).ok
    for line in ("G55", "G43.4 H1", "G4 X0.5", "G19 G2 X1 Y1 J1"):
        refused(lambda: post.compare_gcode(recs, [insert(text, line, before="G0 ")], m3))
    # coolant M-codes come from the cell I/O of the file: without it they are not words of the program
    bare = post.MillMachine.from_dict(dict(m3.to_dict(), io=None))
    assert post.readback_words(bare)["m"] == [0.0, 2.0, 3.0, 4.0, 5.0, 30.0, 98.0, 99.0]
    assert refused(lambda: post.gcode_points(text, bare)).detail["word"] == "M8"
    assert len(post.gcode_points(text, bare, io=m3.io)) == len(post.gcode_points(text, m3))
    # a tool changer: T7 M6 stands in the I/O the program was written with
    io = dict(m3.io, tool_change={"mode": "changer", "actions": [{"mcode": "T{pocket} M6"}], "pockets": {"T1": 7}})
    rc = [post.Rec(r.kind, dict(r.data, mode="changer")) if r.kind == "tool_change" else r for r in recs]
    tc = post.write_gcode(rc, m3, io=io)[0]
    assert "T7 M6" in tc and post.compare_gcode(rc, [tc], m3, io=io).ok
    assert refused(lambda: post.compare_gcode(rc, [tc], m3)).detail["word"] == "M6"
    with_map = [rc[0], post.Rec("io_map", {"path": "x", "io": io})] + rc[1:]
    assert post.compare_gcode(with_map, [post.write_gcode(with_map, bare)[0]], bare).ok      # the io_map record
    # arcs are read on a file that fits arcs, and refused on one that does not
    arcs = post.MillMachine.from_dict(dict(m3.to_dict(), arcs=True))
    arc = [((20.0 * math.cos(t), 20.0 * math.sin(t), 2.0), Z, True) for t in np.linspace(0, math.pi, 90)]
    ta = post.write_gcode(recs_from(arc), arcs)[0]
    assert "G17 G3" in ta and post.compare_gcode(recs_from(arc), [ta], arcs).ok
    assert refused(lambda: post.compare_gcode(recs_from(arc), [ta], m3)).detail["word"] == "G3"


def test_motion_the_program_would_not_make_as_read():
    m3 = post.MillMachine.load(MACHINES / "generic_3axis.json")
    io = dict(m3.io, tool_change={"mode": "manual", "pockets": {"T1": 1}})
    recs = recs_from(CUT3)
    text = post.write_gcode(recs, m3, io=io)[0]
    assert "G43 H1" in text and "G49" in text and post.compare_gcode(recs, [text], m3).ok
    # the length compensation cancelled before the cut, the program ended before it, axis words with no G0 or G1
    assert refused(lambda: post.gcode_points(insert(text, "G49", before="G1 "), m3)).detail["word"] == "comp"
    assert refused(lambda: post.gcode_points(insert(text, "M30", before="G1 "), m3)).detail["word"] == "M30"
    assert refused(lambda: post.gcode_points(insert(text, "M2", before="G1 "), m3)).detail["word"] == "M2"
    assert refused(lambda: post.gcode_points("G21 G90\nX10 Y0 Z5\n", m3)).detail["word"] == "axis"
    assert post.compare_gcode(recs, [insert(text, "G49", before="G43")], m3).ok       # cancelled, then turned on


def test_subprogram_calls_must_name_the_files_that_follow():
    mc = ac_machine(max_lines=40, split="subprograms")
    pts = [((x, 0.0, 5.0), tilt(5 + 0.2 * x), True) for x in range(0, 60)]
    recs = recs_from([((0, 0, 20.0), tilt(5), False)] + pts)
    texts = post.write_gcode(recs, mc)
    assert len(texts) > 3 and post.compare_gcode(recs, texts, mc).ok
    main = texts[0].splitlines()
    calls = [k for k, ln in enumerate(main) if ln.startswith("M98")]
    swapped = list(main)
    swapped[calls[0]], swapped[calls[1]] = main[calls[1]], main[calls[0]]
    twice = main[:calls[1]] + [main[calls[0]]] + main[calls[1]:]
    for bad in (["\n".join(swapped) + "\n"] + texts[1:],                    # the calls in another order
                ["\n".join(twice) + "\n"] + texts[1:],                      # one subprogram called twice
                texts[:-1],                                                 # a subprogram file missing
                texts + [texts[-1]],                                        # a file nothing calls
                [texts[0].replace(main[calls[0]], main[calls[0]] + " L2")] + texts[1:],     # a repeat count
                [texts[0], texts[2], texts[1]] + texts[3:],                 # the files in another order
                [texts[0] + "G0 X0\n"] + texts[1:],                         # motion in the main program after a call
                [texts[0]]):                                                # the main program alone
        refused(lambda: post.compare_gcode(recs, bad, mc))
    # standalone files are read in order as before
    files = ac_machine(max_lines=60, split="files")
    tf = post.write_gcode(recs, files)
    assert len(tf) > 1 and post.compare_gcode(recs, tf, files).ok


# ---------------------------------------------------------------- the writer refuses what the reader cannot read
def test_a_machine_file_with_a_word_that_is_not_modelled_is_not_posted():
    m3 = post.MillMachine.load(MACHINES / "generic_3axis.json").to_dict()
    recs = recs_from(CUT3)
    for kw, word in (({"header": ["G91 G28 Z0", "G90"]}, "G91"), ({"header": ["G17 G21 G90 G40 G80", "G55"]}, None),
                     ({"header": ["G20"]}, "G20"), ({"header": ["G64"]}, "G64"),
                     ({"footer": ["G28 X0 Y0", "M30"]}, "G28"), ({"footer": ["M30", "G0 X0"]}, "M30"),
                     ({"length_comp": "G43 H{pocket} G92 Z0"}, "G92"),
                     ({"comp_cancel": "G49 G53"}, "G53")):
        mc = post.MillMachine.from_dict(dict(m3, **kw))
        if word is None:                                # another work offset, stated in the file: accepted
            assert post.compare_gcode(recs, post.write_gcode(recs, mc), mc).ok
            continue
        io = dict(m3["io"], tool_change={"mode": "manual", "pockets": {"T1": 1}})
        assert refused(lambda: post.write_gcode(recs, mc, io=io)).detail["word"] == word, kw
    mc = post.MillMachine.from_dict(m3)
    io = dict(m3["io"], tool_change={"mode": "changer", "actions": [{"call": "G65 P9001 T{pocket}"}],
                                     "pockets": {"T1": 7}})
    rc = [post.Rec(r.kind, dict(r.data, mode="changer")) if r.kind == "tool_change" else r for r in recs]
    assert refused(lambda: post.write_gcode(rc, mc, io=io)).detail["word"] == "G65"
    # the chain machine: a work offset is stated in the header or nowhere; a mode word is refused in any template
    one = [(1000.0, 1000.0, 200.0, 0.0, 0.0)]
    for kw, word in (({"footer": ["G55", "M30"]}, "G55"), ({"header": ["G17 G91"]}, "G91")):
        assert refused(lambda: post.write_gcode(recs_at(saw(**kw), one), saw(**kw))).detail["word"] == word
    assert post.readback_words(saw(header=["G17", "G56"]))["work_offsets"] == [56.0]


# ---------------------------------------------------------------- everything shipped still reads back
def test_shipped_machine_files_and_their_programs_read_back():
    for name, mc, recs, text in programs():
        chk = post.compare_gcode(recs, [text], mc)
        assert chk.ok and chk.matched == chk.n, name
    assert len([g for g in post.gcode_points(HAND_PROGRAM, post.MillMachine.load(SAW)) if g.kind == "line"]) == 4
    # TCP on and off, inverse time, a pause, a dwell, a tapping reverse, a split into files
    for kw in ({"tcp": True}, {"tcp": False, "feed_mode": "G93", "rotary_feed_deg_min": 3600.0},
               {"max_lines": 60, "split": "files", "feed_mode": "G93", "rotary_feed_deg_min": 3600.0}):
        mc = ac_machine(**kw)
        io = dict(mc.io, tool_change={"mode": "manual", "pockets": {"T1": 1}})
        recs = recs_from(CUT5 + [((80.0 + x, 0.0, 5.0), tilt(30), True) for x in range(1, 40)])
        recs[-3:-3] = [post.Rec("dwell", {"seconds": 0.5}), post.Rec("pause", {"seconds": -1, "text": "check"}),
                       post.Rec("spindle", {"rpm": 300.0, "on": True, "reverse": True}),
                       post.Rec("movel", {"q": [0.0] * 6, "pose": pose((119.0, 0.0, 9.0), tilt(30)).tolist(),
                                          "cut": True, "v": 5.0})]
        texts = post.write_gcode(recs, mc, io=io)
        assert any("M4 S300" in t for t in texts) and any("G4 P" in t for t in texts)
        assert post.compare_gcode(recs, texts, mc, max_skip=400).ok, kw
