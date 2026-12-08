# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Bridge saw cuts posted for the example machine file and read back twice (lithocam.bridgesaw, stage A).

Read-back 1 is lithocam.post.compare_gcode. Read-back 2 is lithocam.bridgesaw.readback: it recomputes each cut from
the posted words. The acceptance of stage A is here: the L-shaped tread of examples/disc_saw_slab.py posts for the
example machine with both read-backs PASS, with the example's own 350 mm blade at the example's own position and
with the 625 mm blade.

Every value is an EXAMPLE or a TEST value (see test_bridgesaw.py). The machine file is the EXAMPLE placeholder of
stage 0: no real machine is matched, and no program here ran on a control. numpy only; one test needs Tesseract."""
import dataclasses
import math
import re

import pytest

np = pytest.importorskip("numpy")

from lithocam import bridgesaw as bs, discsaw as ds, post  # noqa: E402
from lithocam.machine import Chain, MachineError, MachineRefused  # noqa: E402
from test_bridgesaw import (BLADE, BLADE_350, KERF, MITRE, R, SAW, T, TOP, TREAD, TREAD_OWN, blade,  # noqa: E402
                            chain, code, rules, saw_cut, tread_cuts)

TREAD_LINES = 167            # the posted program of the tread: lines of the one file, measured 2026-11-28 (166), plus
                             # the alpha banner line every posted file carries (post.ALPHA_BANNER, owner 2026-12-07)
# The acceptance cases. The example's own blade at the example's own position (a corner of the tread on the origin
# of the work frame), and the EXAMPLE 625 mm blade 800 and 600 mm from there: at the origin its mitre needs the
# carriage 73 mm below its EXAMPLE travel.
CASES = {"350 mm at the example position": (BLADE_350, TREAD_OWN), "625 mm": (BLADE, TREAD)}


def machine(**kw):
    d = post.MillMachine.load(SAW).to_dict()
    d.update(kw)
    return post.MillMachine.from_dict(d)


def posted(cuts, mc=None, bl=None, ru=None):
    """Sequence, records and program of a cut list on the example machine: (axis cuts, records, texts)."""
    mc = mc or machine()
    ru = ru or rules()
    seq = bs.sequence(Chain.from_dict(mc.chain), cuts, ru)
    recs = bs.records(Chain.from_dict(mc.chain), seq, bl or blade(), ru, None)
    warn = []
    texts = post.write_gcode(recs, mc, warnings=warn)
    assert warn == []
    return seq, recs, texts


def both(seq, recs, texts, mc=None):
    mc = mc or machine()
    return post.compare_gcode(recs, texts, mc), bs.readback(texts, mc, seq)


def swap(texts, old, new, count=1):
    assert old in texts[0]
    return [texts[0].replace(old, new, count)]


@pytest.fixture(scope="module")
def tread():
    cuts, rems = tread_cuts()
    return (cuts, rems) + posted(cuts)


# ---------------------------------------------------------------- acceptance
@pytest.mark.parametrize("case", list(CASES))
def test_acceptance_the_tread_posts_for_the_example_machine_with_both_read_backs_pass(case):
    """The L-shaped tread of examples/disc_saw_slab.py: an undercut 45 deg mitre on edge 0, five vertical edges, a
    30 mm slab on the bed top. Both blades post TREAD_LINES lines and pass both read-backs."""
    bl, P = bs.Blade(**CASES[case][0]), CASES[case][1]
    Rb, k = bl.radius, bl.kerf
    cuts, rems = tread_cuts(bl, outline=P)
    seq, recs, texts = posted(cuts, bl=bl)
    assert len(cuts) == 25 and len(seq) == 25                      # 5 passes on the mitre edge, 4 on each other edge
    # the reflex corner is left for a follow-up tool, on both of its edges
    assert sorted((r.cut_id, r.end, r.vertex) for r in rems) == [(2, "b", tuple(P[3])), (3, "a", tuple(P[3]))]
    assert all(math.isclose(r.length_mm, ds.runout(Rb, 31.0) + 2.0 - ds.runout(Rb, 1.0)) for r in rems)
    assert len(texts) == 1
    lines = texts[0].splitlines()
    assert len(lines) == TREAD_LINES
    assert "PLACEHOLDER machine definition" in texts[0] and "no real machine is matched" in texts[0]
    assert "Simulation only" in texts[0] and "(Mount blade {}, then cycle start)".format(bl.tool_id) in lines
    assert "M3" in lines and "M8" in lines and lines[-1] == "M30" and "S1500" in lines
    # read-back 1: every record reappears within two units of the last decimal, with its rotary words
    chk, rb = both(seq, recs, texts)
    assert chk.ok and chk.matched == chk.n == 118 and chk.rotary_mismatch == 0
    assert chk.max_tip_err <= 2e-3 and chk.max_axis_err <= 1e-6
    # read-back 2: every planned cut once and in order, recomputed from the words
    assert rb.ok and rb.lines[-1].startswith("read-back 2: PASS: 25 of 25 planned cuts found once and in order")
    assert not any(ln.startswith("FAIL") for ln in rb.lines) and len(rb.cuts) == 25 and rb.blocks == 120
    for row, ac in zip(rb.cuts, seq):
        c = ac.cut
        assert row["ok"] and (row["c_deg"], row["a_deg"]) == (ac.c_deg, ac.a_deg)
        assert math.isclose(row["bevel_deg"], abs(c.bevel), abs_tol=1e-9)
        assert row["line_error_mm"] < 5e-3 and row["depth_error_mm"] < 5e-3 and row["centre_error_mm"] <= 2e-3
        if c.bevel == 0.0:                                         # a vertical blade: the depth of the plan itself
            assert math.isclose(row["depth_mm"], c.depth, abs_tol=2e-3)
            a, b = P[c.edge], P[(c.edge + 1) % 6]                 # and the line is the part's edge, a kerf half away
            t = (b - a) / np.linalg.norm(b - a)
            for q in row["line_top"]:
                off = np.array(q[:2]) - a
                assert math.isclose(off[0] * t[1] - off[1] * t[0], k / 2, abs_tol=2e-3)
                assert math.isclose(q[2], TOP, abs_tol=1e-9)
    # C and A are constant inside the cutting blocks: they are posted on rapids only
    assert not any(re.search(r"\b[CA]-?\d", ln) for ln in lines if ln.startswith("G1 "))
    assert sum(1 for ln in lines if ln.startswith("G1 ")) == 3 * 25
    turning = [ln for ln in lines if re.search(r"\b[CA]-?\d", ln)]
    assert all(ln.startswith("G0") for ln in turning) and "G0 C0.0000 A45.0000" in turning
    assert lines.count("G0 A0.0000") == 1                          # one tilt back to vertical, after the mitre edge
    # the feeds: the plunge and the rise at plunge_feed, the cut at feed
    g1 = [ln for ln in lines if ln.startswith("G1 ")]
    assert g1[0].endswith("F300") and g1[1].endswith("F1500") and g1[2].endswith("F300")
    # the post scans its own output: no word that the G-code read-back does not model
    assert post.gcode_points(texts, machine())


def test_the_625_mm_blade_does_not_reach_the_mitre_at_the_example_position():
    """With a corner of the tread on the origin of the work frame, the 45 deg mitre of the 625 mm blade needs the
    carriage 73 mm below its EXAMPLE travel. That is a typed refusal, and it says nothing about a real machine: the
    pivot offsets and the table position of the example file are assumed (READING A3)."""
    cuts, _ = tread_cuts(outline=TREAD_OWN)
    with pytest.raises(MachineRefused) as e:
        bs.sequence(chain(), cuts, rules())
    d = e.value.refusal.detail
    assert code(e) == "travel_limit" and (d["joint"], d["lo"], d["cut"]) == ("carriage", 0.0, 0)
    assert -73.5 < d["value"] < -72.5
    # its vertical cuts post and read back there
    vertical = [c for c in cuts if c.bevel == 0.0]
    seq, recs, texts = posted(vertical)
    chk, rb = both(seq, recs, texts)
    assert chk.ok and rb.ok and len(seq) == 20


# ---------------------------------------------------------------- read-back 2 finds a changed program
def test_a_tampered_c_word_fails_read_back_2(tread):
    cuts, _, seq, recs, texts = tread
    # the head turn before the second edge: one degree off
    bad = swap(texts, "G0 C-90.0000", "G0 C-91.0000")
    chk, rb = both(seq, recs, bad)
    assert not rb.ok and rb.lines[-1].startswith("read-back 2: FAIL")
    assert any("cut 5: C is -91.0000, planned -90.0000 deg" in ln for ln in rb.lines)
    assert any("blade plane is 1.0000 deg off" in ln for ln in rb.lines)
    assert not chk.ok                                              # read-back 1 sees it too
    # a C word inside a cutting block
    g1 = [ln for ln in texts[0].splitlines() if ln.startswith("G1 X")][0]
    bad = swap(texts, g1, g1 + " C0.5000")
    chk, rb = both(seq, recs, bad)
    assert not rb.ok and any("rotary_in_cut" in ln for ln in rb.lines) and not chk.ok
    # an A word
    bad = swap(texts, "G0 C0.0000 A45.0000", "G0 C0.0000 A44.0000")
    chk, rb = both(seq, recs, bad)
    assert not rb.ok and any("cut 0: A is 44.0000, planned 45.0000 deg" in ln for ln in rb.lines)
    assert any("the bevel is 44.0000, planned 45.0000 deg" in ln for ln in rb.lines)


def test_read_back_2_finds_a_changed_depth_line_order_or_limit(tread):
    cuts, _, seq, recs, texts = tread
    lines = texts[0].splitlines()
    first = lines.index("(cut 5: straight edge 1 pass 0 depth 7.750 bevel 0 C -90.0000 A 0.0000)")
    nxt = lines.index("(cut 6: straight edge 1 pass 1 depth 15.500 bevel 0 C -90.0000 A 0.0000)")
    end = lines.index("(cut 7: straight edge 1 pass 2 depth 23.250 bevel 0 C -90.0000 A 0.0000)")
    plunge = next(i for i in range(first, nxt) if lines[i].startswith("G1 Z"))
    z_cut, z_lead, z_rise = seq[5].start["ram"], seq[5].lead_in["ram"], seq[5].approach[0][1]["ram"]
    x_cut = "X{:.3f}".format(seq[5].start["bridge"])
    assert lines[plunge] == "G1 Z{:.3f}".format(z_cut) and seq[5].approach[0][0] == "rise" and x_cut == "X1492.000"

    def program(new_lines):
        return ["\n".join(new_lines) + "\n"]

    # one millimetre deeper
    deep = list(lines)
    deep[plunge] = "G1 Z{:.3f}".format(z_cut - 1.0)
    rb = bs.readback(program(deep), machine(), seq)
    assert not rb.ok and any("cut 5: the depth at the kerf mid-plane is 8.7500, planned 7.7500 mm" in ln
                             for ln in rb.lines)
    assert sum(1 for r in rb.cuts if not r["ok"]) == 1
    # a cut line moved sideways by 0.01 mm
    side = [ln.replace("X1492.000", "X1492.010") for ln in lines]
    rb = bs.readback(program(side), machine(), seq)
    assert not rb.ok and any("the cut line at the slab top is 0.0100 mm off the plan" in ln for ln in rb.lines)
    # a cut removed, a cut posted twice, two cuts in the other order
    rb = bs.readback(program(lines[:nxt] + lines[end:]), machine(), seq)
    assert not rb.ok and any("holds 24 runs of cutting blocks, the plan 25 cuts" in ln for ln in rb.lines)
    rb = bs.readback(program(lines[:end] + lines[nxt:end] + lines[end:]), machine(), seq)
    assert not rb.ok and any("holds 26 runs of cutting blocks, the plan 25 cuts" in ln for ln in rb.lines)
    rb = bs.readback(program(lines[:first] + lines[nxt:end] + lines[first:nxt] + lines[end:]), machine(), seq)
    assert not rb.ok and sum(1 for r in rb.cuts if not r["ok"]) >= 2
    assert not post.compare_gcode(recs, program(lines[:first] + lines[nxt:end] + lines[first:nxt] + lines[end:]),
                                  machine()).ok
    # a block outside the travel of the chain
    out = [ln.replace("X1492.000", "X3800.500") for ln in lines]
    rb = bs.readback(program(out), machine(), seq)
    assert not rb.ok and any(ln.startswith("FAIL limits: joint bridge at 3800.5 mm is outside its travel")
                             for ln in rb.lines)
    # a turn posted too low: the rise before the head turn is taken out
    rise = next(i for i in range(first, nxt) if lines[i] == "G0 Z{:.3f}".format(z_rise))
    rb = bs.readback(program(lines[:rise] + lines[rise + 1:]), machine(), seq)
    assert not rb.ok and any("below the clearance height" in ln for ln in rb.lines)
    # a rapid that ends in the stone: the rapid down to the lead-in of the second edge, 40 mm too low
    down = next(i for i in range(first, nxt) if lines[i] == "G0 Z{:.3f}".format(z_lead))
    low = lines[:down] + ["G0 Z{:.3f}".format(z_lead - 40.0)] + lines[down + 1:]
    rb = bs.readback(program(low), machine(), seq)
    assert not rb.ok and any("a rapid ends with the blade's lowest point at z -8.000, below the lead height" in ln
                             for ln in rb.lines)
    # words that the G-code read-back of the post does not model (an arc on a machine that fits none, incremental
    # positions): the program is refused whole. A text that is no program holds no cut
    for word in ("G2 X1492.000 Y760.000 I0.000 J5.000", "G91"):
        rb = bs.readback(program(lines[:plunge] + [word] + lines[plunge:]), machine(), seq)
        assert not rb.ok and rb.blocks == 0 and rb.lines[-1] == "read-back 2: FAIL"
        assert rb.lines[0].startswith("FAIL the program cannot be read: gcode_not_modelled")
    rb = bs.readback(["(nothing)\n"], machine(), seq)
    assert not rb.ok and rb.blocks == 0
    # the plan must be a sequenced one, the machine a chain machine
    ch = chain()
    with pytest.raises(MachineError, match="not sequenced"):
        bs.readback(texts, machine(), [bs.solve_cut(ch, seq[0].cut, seq[0].c_deg, seq[0].a_deg)])
    with pytest.raises(MachineError, match="kinematics chain"):
        bs.readback(texts, post.MillMachine(), seq)
    with pytest.raises(MachineRefused) as e:
        bs.readback(texts, None, seq)
    assert code(e) == "value_unset"
    assert bs.readback(texts, SAW, seq, work_frame=np.eye(4)).ok and bs.readback(texts[0], str(SAW), seq).ok
    with pytest.raises(MachineRefused) as e:
        bs.readback(texts, SAW, seq, work_frame=[[math.nan] * 4] * 4)
    assert code(e) == "value_not_finite"


# ---------------------------------------------------------------- the pole: A = 90
def flat_cut(z=300.0):
    """TEST: a cut with a horizontal blade (A 90), built by hand: the blade plane is level, so the blade normal lies
    on the head axis and cannot show C. The cut primitives of this module make no such cut (bevels stop at 75)."""
    return ds.Cut(edge=0, pass_index=0, start=(1300.0, 900.0, z), end=(1800.0, 900.0, z), normal=(0.0, 0.0, 1.0),
                  direction=(1.0, 0.0, 0.0), depth=0.0, bevel=90.0, kind="flat", overcut_mm=0.0, uncut_mm=0.0,
                  radius=R, kerf=KERF, top=TOP, lead_in=(1300.0, 850.0, z), lead_out=(1800.0, 850.0, z))


def test_the_pole_a_90_keeps_its_c_by_the_hint_and_read_back_2_checks_it():
    ch = chain()
    cut = flat_cut()
    assert ds.blade_intrudes([cut], TREAD, T).max_intrusion <= 1e-6                   # 270 mm above the slab
    assert ch.pole(cut.normal) == "head" and ch.rotary_for_axis(cut.normal) == []     # the pose cannot show C
    # C comes from the cut direction: the two head directions, each inside -185 to 185
    assert bs.candidates(ch, cut) == [(-180.0, 90.0), (0.0, 90.0), (180.0, 90.0)]
    for tcp in (False, True):
        mc = machine(tcp=tcp)
        seq, recs, texts = posted([cut, dataclasses.replace(cut, start=cut.end, end=cut.start,
                                                            direction=(-1.0, 0.0, 0.0), lead_in=cut.lead_out,
                                                            lead_out=cut.lead_in, edge=1)], mc)
        assert [(ac.c_deg, ac.a_deg) for ac in seq] == [(0.0, 90.0), (0.0, 90.0)]
        assert all(r.data["rotary"] == [0.0, 90.0] for r in recs if r.kind == "movel")
        chk, rb = both(seq, recs, texts, mc)
        assert chk.ok and chk.rotary_mismatch == 0 and rb.ok
        assert all("horizontal blade" in ln for ln in rb.lines[:2])
        # a tampered C word at the pole: every C word of the program, so the cuts run at C 10
        assert texts[0].count("C0.0000") >= 2
        bad = swap(texts, "C0.0000", "C10.0000", -1)
        chk2, rb2 = both(seq, recs, bad, mc)
        assert not rb2.ok and any("cut 0: C is 10.0000, planned 0.0000 deg" in ln for ln in rb2.lines)
        assert not chk2.ok                                          # the hint check of read-back 1
        if tcp:
            # with TCP on the words hold the blade centre: neither the tip nor the tool axis changes with C here,
            # so only the plan's angle can show the changed word
            good, moved = post.gcode_points(texts, mc), post.gcode_points(bad, mc)
            assert all(np.allclose(g.tip, m.tip) and np.allclose(g.axis, m.axis) for g, m in zip(good, moved))
            assert chk2.rotary_mismatch > 0
    # a hint that does not give the pose axis is refused by the post: it is verified, never trusted
    seq, recs, texts = posted([cut])
    wrong = [post.Rec(r.kind, dict(r.data, rotary=[0.0, 80.0])) if r.kind == "movel" else r for r in recs]
    with pytest.raises(post.GcodeError, match="a hint must match"):
        post.write_gcode(wrong, machine())
    # and a head angle outside the travel is refused, not clamped
    far = [post.Rec(r.kind, dict(r.data, rotary=[190.0, 90.0])) if r.kind == "movel" else r for r in recs]
    with pytest.raises(post.GcodeError, match="outside the limits"):
        post.write_gcode(far, machine())


# ---------------------------------------------------------------- other cut lists
def test_cuts_of_discsaw_profile_cuts_post_and_read_back():
    """Any list of discsaw.Cut is taken: the flat tread of discsaw.profile_cuts posts and reads back. Its undercut
    mitre is refused: since the O58 fix its lead points keep the whole blade above the slab top, by the lead clearance
    measured along the tilted blade plane, which is less than the vertical lead clearance the saw rules ask."""
    kw = dict(top=TOP, thickness=T, blade_diameter=BLADE["diameter"], kerf=KERF,
              flange_diameter=BLADE["flange_diameter"], stepdown=10.0)
    flat = ds.profile_cuts(TREAD, **kw)
    assert ds.blade_intrudes(flat, TREAD, T).max_intrusion <= 1e-6
    seq, recs, texts = posted(flat)
    chk, rb = both(seq, recs, texts)
    assert chk.ok and rb.ok and len(seq) == 24 and chk.rotary_mismatch == 0
    mitred = ds.profile_cuts(TREAD, bevel_deg=MITRE, **kw)
    assert ds.blade_intrudes(mitred, TREAD, T, bevels=MITRE).max_intrusion <= 1e-6
    with pytest.raises(MachineRefused) as e:
        bs.sequence(chain(), mitred, rules())
    d = e.value.refusal.detail
    assert code(e) == "value_out_of_range" and (d["cut"], d["point"], d["lo"]) == (0, "lead_in", 2.0)
    assert math.isclose(d["value"], 2.0 * math.cos(math.pi / 4))        # above the top (it was under before O58)
    # a lead point above the top, but lower than the rules ask
    low = [dataclasses.replace(c, lead_in=tuple(np.subtract(c.lead_in, (0, 0, 1.0)))) for c in flat[:1]]
    with pytest.raises(MachineRefused, match="lead_clearance of 2 mm") as e:
        bs.sequence(chain(), low, rules())
    d = e.value.refusal.detail
    assert code(e) == "value_out_of_range" and (d["cut"], d["point"], d["lo"]) == (0, "lead_in", 2.0)
    assert math.isclose(d["value"], 1.0)


def test_tcp_on_posts_the_blade_centre_and_reads_back():
    mc = machine(tcp=True)
    cuts, _ = saw_cut((1000.0, 800.0), (1600.0, 800.0), 30.0)
    seq, recs, texts = posted(cuts, mc)
    chk, rb = both(seq, recs, texts, mc)
    assert chk.ok and rb.ok and "tcp on" in texts[0]
    # the linear words are the blade centre itself
    g1 = next(ln for ln in texts[0].splitlines() if ln.startswith("G1 X"))
    assert "X{:.3f}".format(cuts[0].end[0]) in g1
    # the same plan, read against the program of the machine without TCP, fails on the centres
    assert not bs.readback(texts, machine(), seq).ok


def test_mixed_cuts_and_a_split_into_subprograms_read_back():
    a = np.array([1500.0, 900.0])
    cuts = []
    for ang, bevel, side in ((20.0, 0.0, "right"), (110.0, 30.0, "left"), (200.0, -40.0, "right"),
                             (290.0, 0.0, "centre"), (65.0, 60.0, "right")):
        t = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
        cuts += saw_cut(a, a + 600.0 * t, bevel, side=side)[0]
    seq, recs, texts = posted(cuts)
    chk, rb = both(seq, recs, texts)
    assert chk.ok and rb.ok and len(rb.cuts) == len(cuts)
    mc = machine(max_lines=60, split="subprograms")
    seq, recs, texts = posted(cuts, mc)
    assert len(texts) > 2
    chk, rb = both(seq, recs, texts, mc)
    assert chk.ok and rb.ok


# ---------------------------------------------------------------- the blade bodies in the collision cell
def test_blade_bodies_in_the_collision_cell(tread, tmp_path):
    """The chain with the blade attached, in the Tesseract cell of stage 0, with the slab as stock: the blade
    touches the slab only in a cut, and the flange, the guard and the head stay clear of it at every planned
    point."""
    pytest.importorskip("tesseract_robotics", reason="tesseract-robotics is not installed (optional extra)")
    from lithocam.machine.collide import MachineCell
    cuts, _, seq, _, _ = tread
    ch = bs.attach_blade(chain(), blade())
    cell = MachineCell(ch, tmp_path / "cell")
    assert cell.checked
    F = np.eye(4)
    F[:3, 3] = [1750.0, 1000.0, TOP - T / 2]                        # TEST: a 3000 x 1400 x 30 mm slab on the bed
    cell.add_obstacle("slab", "stock", box=(3000.0, 1400.0, T), frame=F, parent="work")
    rapid = [q for ac in seq for _, q in ac.approach + ac.retract]
    in_cut = [q for ac in seq for q in (ac.start, ac.end)]
    assert not cell.in_collision_many(rapid).any()                  # cut mode off: nothing touches on the way
    hit = cell.first_contact(in_cut[0])
    assert hit.code == "collision" and {hit.detail["a"], hit.detail["b"]} == {"tilt__blade", "slab"}
    assert cell.in_collision_many(in_cut).all()                     # the blade in the stone is a collision ...
    cell.set_cut_mode(True)
    assert not cell.in_collision_many(in_cut).any()                 # ... except in a cut: flange and guard are clear
    # a flange that the depth rule refuses (600 mm on this blade) stands in the slab at the same points: that is a
    # collision also in a cut
    wide = blade(flange_diameter=600.0)
    with pytest.raises(MachineRefused) as e:
        saw_cut(TREAD[1], TREAD[2], blade=wide)
    assert code(e) == "blade_depth_limit"
    cell2 = MachineCell(bs.attach_blade(chain(), wide), tmp_path / "cell2")
    cell2.add_obstacle("slab", "stock", box=(3000.0, 1400.0, T), frame=F, parent="work")
    cell2.set_cut_mode(True)
    hit = cell2.first_contact(seq[8].start)                         # the full depth of the second edge
    assert hit.code == "collision" and {hit.detail["a"], hit.detail["b"]} == {"tilt__flange", "slab"}
