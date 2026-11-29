# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Bridge saw cuts (lithocam.bridgesaw, stage A): the blade and the rules, the cut primitives, the head angles and
the sequence on the example machine chain.

Every value here is an EXAMPLE or a TEST value. The machine file is the EXAMPLE placeholder of stage 0 (READING D1
of 2026-11-28): no real machine, blade or cutting recommendation is matched. numpy only."""
import dataclasses
import itertools
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from lithocam import bridgesaw as bs, discsaw as ds, post  # noqa: E402
from lithocam.machine import CODES, Chain, MachineError, MachineRefused, urdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SAW = ROOT / "examples" / "gcode_machines" / "example_bridge_saw_5axis.json"

# EXAMPLE blade. Diameter: READING D1, blade 350-625 mm (the median of the makers' largest blades is 625, range
# 400-825). Kerf, core, flange and guard: assumed, no public source (READING A3 lists one flange only, 213 mm for an
# 825 mm blade, and no guard drawing).
BLADE = dict(tool_id="EXAMPLE_625", diameter=625.0, kerf=4.0, core_thickness=3.0, flange_diameter=160.0,
             guard_radius=320.0, guard_half_angle_deg=100.0)
# The example's own blade: examples/disc_saw_slab.py, KR120 (350 mm, kerf 3.2, flange 100), which is also the
# smallest blade of READING D1 (350-625 mm). Core and guard: assumed, no public source (READING A3).
BLADE_350 = dict(tool_id="EXAMPLE_350", diameter=350.0, kerf=3.2, core_thickness=2.4, flange_diameter=100.0,
                 guard_radius=180.0, guard_half_angle_deg=100.0)
# EXAMPLE rules. stepdown: examples/disc_saw_slab.py (its 350 mm blade). clearance, corner_clearance, lead_clearance
# and through_extra: the defaults of discsaw.profile_cuts. bed_depth: the assumed 30 mm bed of the example machine
# file. safe_height: assumed, no public rule (READING A5). feed, plunge_feed and rpm: TEST values, not a cutting
# recommendation.
RULES = dict(stepdown=10.0, clearance=1.0, corner_clearance=2.0, lead_clearance=2.0, through_extra=1.0,
             bed_depth=30.0, safe_height=50.0, both_directions=True, feed=1500.0, plunge_feed=300.0, rpm=1500.0)
TOP, T = 30.0, 30.0          # TEST: a 30 mm slab lying on the bed top, which is the work frame of the example file
# the L-shaped tread of examples/disc_saw_slab.py at the example's own position (a corner on the work frame's
# origin), and laid on the table 800 mm and 600 mm from there (the 625 mm blade cannot reach the first)
TREAD_OWN = np.array([[0, 0], [600, 0], [600, 300], [300, 300], [300, 500], [0, 500]], float)
TREAD = TREAD_OWN + [800.0, 600.0]
MITRE = [-45.0, 0, 0, 0, 0, 0]
R, RF, KERF = 312.5, 80.0, 4.0


def blade(**kw):
    return bs.Blade(**dict(BLADE, **kw))


def rules(**kw):
    return bs.CutRules(**dict(RULES, **kw))


def chain():
    return Chain.load(SAW)


def code(e):
    assert e.value.refusal.code in CODES + bs.OWN_CODES
    return e.value.refusal.code


def part_beside(a, b, side, bevel=0.0, width=120.0):
    """A rectangular part whose edge 0 is the cut line, on the side away from the kerf, with the bevel of the cut."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = (b - a) / np.linalg.norm(b - a)
    left = np.array([-t[1], t[0]])
    P = np.array([a, b, b + width * left, a + width * left]) if side == "right" else \
        np.array([b, a, a - width * left, b - width * left])
    return {"outline": P, "bevels": [bevel, 0.0, 0.0, 0.0]}


def parts_at(a, b, side, bevel, kerf):
    """The parts a cut line belongs to: the part whose edge it is (side right or left), or the two parts a kerf
    apart that a vertical centre cut runs between."""
    if side != "centre":
        return [part_beside(a, b, side, bevel)]
    if bevel:
        return []
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = (b - a) / np.linalg.norm(b - a)
    h = 0.5 * kerf * np.array([-t[1], t[0]])
    return [part_beside(a + h, b + h, "right"), part_beside(a - h, b - h, "left")]


def saw_cut(a, b, bevel=0.0, **kw):
    """straight_cut or mitre_cut with the EXAMPLE blade and rules, and discsaw.blade_intrudes on the cut list against
    every keep-out body: at most 1e-6 mm. Without a keep_out the bodies are the parts the line belongs to
    (parts_at), so every cut list of these tests is checked against a part."""
    kw.setdefault("blade", blade())
    kw.setdefault("rules", rules())
    kw.setdefault("slab_top", TOP)
    kw.setdefault("thickness", T)
    kw.setdefault("side", "right")
    if "keep_out" not in kw:
        kw["keep_out"] = parts_at(a, b, kw["side"], bevel, kw["blade"].kerf)
    cuts, rem = bs.mitre_cut(a, b, bevel_deg=bevel, **kw) if bevel else bs.straight_cut(a, b, **kw)
    for body in kw.get("keep_out", ()):
        if isinstance(body, dict):
            rep = ds.blade_intrudes(cuts, body["outline"], kw["thickness"], solid=body.get("solid", "inside"),
                                    bevels=body.get("bevels"))
        else:
            rep = ds.blade_intrudes(cuts, body, kw["thickness"])
        assert rep.max_intrusion <= 1e-6
    return cuts, rem


def tread_cuts(bl=None, ru=None, outline=None):
    """The six edges of the tread: edge 0 an undercut 45 deg mitre, the others vertical. The part is the keep-out
    body of every cut, with its bevel. `outline`: TREAD (default) or TREAD_OWN."""
    P = TREAD if outline is None else outline
    body = {"outline": P, "bevels": MITRE}
    cuts, rems = [], []
    for i in range(len(P)):
        c, r = saw_cut(P[i], P[(i + 1) % len(P)], MITRE[i], keep_out=[body], blade=bl or blade(),
                       rules=ru or rules())
        cuts += [dataclasses.replace(x, edge=i) for x in c]
        rems += [dataclasses.replace(x, cut_id=i) for x in r]
    assert ds.blade_intrudes(cuts, P, T, bevels=MITRE).max_intrusion <= 1e-6
    return cuts, rems


# ---------------------------------------------------------------- the blade and the rules
def test_blade_and_rules_take_every_field_from_the_caller():
    for cls in (bs.Blade, bs.CutRules):
        assert all(f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
                   for f in dataclasses.fields(cls))
    assert [f.name for f in dataclasses.fields(bs.Blade)] == [
        "tool_id", "diameter", "kerf", "core_thickness", "flange_diameter", "guard_radius", "guard_half_angle_deg"]
    assert [f.name for f in dataclasses.fields(bs.CutRules)] == [
        "stepdown", "clearance", "corner_clearance", "lead_clearance", "through_extra", "bed_depth", "safe_height",
        "both_directions", "feed", "plunge_feed", "rpm"]
    with pytest.raises(TypeError):
        bs.Blade()
    with pytest.raises(TypeError):
        bs.CutRules(**{k: v for k, v in RULES.items() if k != "rpm"})
    b, r = blade(), rules()
    assert (b.radius, b.flange_radius) == (R, RF)
    assert bs.Blade.from_dict(b.to_dict()) == b and bs.CutRules.from_dict(r.to_dict()) == r


@pytest.mark.parametrize("cls,values", [(bs.Blade, BLADE), (bs.CutRules, RULES)])
def test_missing_and_non_finite_values_are_typed_refusals(cls, values):
    for name in values:
        d = dict(values)
        del d[name]
        with pytest.raises(MachineRefused) as e:                       # a missing field
            cls.from_dict(d)
        assert code(e) == "value_unset" and e.value.refusal.detail["value"] == name
        with pytest.raises(MachineRefused) as e:                       # a field given as nothing
            cls(**dict(values, **{name: None}))
        assert code(e) == "value_unset"
        if name in ("tool_id", "both_directions"):
            continue
        for bad in (math.nan, math.inf, -math.inf, True, False, "4"):  # not a finite number
            with pytest.raises(MachineRefused) as e:
                cls(**dict(values, **{name: bad}))
            assert code(e) == "value_not_finite"
    with pytest.raises(MachineError):
        cls.from_dict(dict(values, extra=1))
    with pytest.raises(MachineError):
        cls.from_dict([1, 2])


def test_values_out_of_range_are_typed_refusals():
    """A finite value outside its range is `value_out_of_range`, with the field, the value and the rule. The code
    is this module's own (bs.OWN_CODES): lithocam.machine.refusal.CODES has none for it yet."""
    assert bs.OWN_CODES == ("value_out_of_range",) and "value_out_of_range" not in CODES
    for name in ("diameter", "kerf", "core_thickness", "flange_diameter", "guard_radius", "guard_half_angle_deg"):
        for bad in (0.0, -1.0, -1e-9):                              # every blade size is positive
            with pytest.raises(MachineRefused) as e:
                blade(**{name: bad})
            d = e.value.refusal.detail
            assert code(e) == "value_out_of_range" and (d["where"], d["value"]) == ("blade " + name, bad)
            assert d["rule"] == "be positive" and "blade {} must be positive".format(name) in e.value.refusal.reason
    for kw, where in (({"kerf": 700.0}, "blade kerf"), ({"kerf": 625.0}, "blade kerf"),      # wider than the blade
                      ({"core_thickness": 4.5}, "blade core_thickness"),                      # wider than the kerf
                      ({"flange_diameter": 625.0}, "blade flange_diameter"), ({"flange_diameter": 700.0},
                                                                              "blade flange_diameter"),
                      ({"guard_radius": 312.5}, "blade guard_radius"), ({"guard_half_angle_deg": 181.0},
                                                                        "blade guard_half_angle_deg"),
                      ({"tool_id": 5}, "blade tool_id")):
        with pytest.raises(MachineRefused) as e:
            blade(**kw)
        d = e.value.refusal.detail
        assert code(e) == "value_out_of_range" and d["where"] == where and d["value"] == list(kw.values())[0]
    with pytest.raises(MachineRefused) as e:
        blade(kerf=700.0)
    assert e.value.refusal.detail["hi"] == 625.0 and "below the diameter 625" in e.value.refusal.reason
    with pytest.raises(MachineRefused) as e:
        blade(tool_id="  ")
    assert code(e) == "value_unset"
    assert blade(core_thickness=4.0, guard_half_angle_deg=180.0).core_thickness == 4.0    # the ends of the ranges
    # the rules: stepdown, the clearances, the safe height, the feeds and the speed are positive
    for name in ("stepdown", "clearance", "lead_clearance", "safe_height", "feed", "plunge_feed", "rpm"):
        for bad in (0.0, -5.0):
            with pytest.raises(MachineRefused) as e:
                rules(**{name: bad})
            assert code(e) == "value_out_of_range" and e.value.refusal.detail["where"] == "rule " + name
    # the overcut and stand-off, the break-through and the bed may be zero, never negative
    for name in ("corner_clearance", "through_extra", "bed_depth"):
        with pytest.raises(MachineRefused) as e:
            rules(**{name: -0.1})
        d = e.value.refusal.detail
        assert code(e) == "value_out_of_range" and (d["where"], d["rule"]) == ("rule " + name, "not be negative")
    assert rules(corner_clearance=0.0, through_extra=0.0, bed_depth=0.0).corner_clearance == 0.0
    for kw in ({"safe_height": 0.5}, {"safe_height": 1.5}, {"both_directions": 1}, {"both_directions": "yes"}):
        with pytest.raises(MachineRefused) as e:
            rules(**kw)
        assert code(e) == "value_out_of_range" and e.value.refusal.detail["where"] == "rule " + list(kw)[0]
    with pytest.raises(MachineRefused) as e:
        rules(safe_height=1.5)                                      # below the lead clearance of 2
    assert e.value.refusal.detail["lo"] == 2.0


# ---------------------------------------------------------------- the blade on the chain
def test_attach_blade_adds_blade_flange_and_guard_to_the_tilt_link(tmp_path):
    ch = chain()
    ch2 = bs.attach_blade(ch, blade())
    assert len(ch.bodies) + 3 == len(ch2.bodies) and not any(b.name == "blade" for b in ch.bodies)   # a new chain
    on = {b.name: b for b in ch2.bodies if b.link == "tilt"}
    assert set(on) == {"motor", "blade", "flange", "guard"}
    assert (on["blade"].shape, on["blade"].size, on["blade"].cls, on["blade"].cutting) == \
        ("cylinder", (R, KERF), "blade", True)
    assert (on["flange"].shape, on["flange"].size, on["flange"].cutting) == ("cylinder", (RF, KERF), False)
    assert on["guard"].shape == "box" and not on["guard"].cutting and on["guard"].cls == "guard"
    assert all("EXAMPLE_625" in on[k].source for k in ("blade", "flange", "guard"))
    assert "not in the Blade model" in on["flange"].source and "not in the Blade model" in on["guard"].source
    # the blade and the flange sit on the tool frame: the cylinder axis is the spindle
    q = [1900.0, 1200.0, 300.0, 35.0, 20.0]
    F = ch2.fk(q)
    tool = ch2.frame("tool", q)
    for k in ("blade", "flange"):
        assert np.allclose(F["tilt"] @ on[k].T, tool, atol=1e-9)
    # the guard: a box around the hull of the arc of 100 deg either side of the blade's top at radius 320, as wide
    # as the kerf along the spindle. Its y axis points up at the zero pose, its z axis is the spindle
    G = np.linalg.inv(ch2.frame("work", q)) @ F["tilt"] @ on["guard"].T
    lo = 320.0 * math.cos(math.radians(100.0))
    assert np.allclose(on["guard"].size, (640.0, 320.0 - lo, KERF))
    Tw = ch2.tool_in_work(q)
    assert np.allclose(G[:3, 2], Tw[:3, 2], atol=1e-9)
    G0 = np.linalg.inv(ch2.frame("work", [0] * 5)) @ ch2.fk([0] * 5)["tilt"] @ on["guard"].T
    T0 = ch2.tool_in_work([0] * 5)
    assert np.allclose(G0[:3, 1], [0.0, 0.0, 1.0], atol=1e-9)
    assert np.allclose(G0[:3, 3], T0[:3, 3] + [0.0, 0.0, 0.5 * (320.0 + lo)], atol=1e-9)
    # a half angle up to 90 deg: the box is the chord wide and ends at the chord
    g60 = next(b for b in bs.attach_blade(ch, blade(guard_half_angle_deg=60.0)).bodies if b.name == "guard")
    assert np.allclose(g60.size, (2 * 320.0 * math.sin(math.radians(60.0)), 160.0, KERF))
    # the chain still writes its cell files, and a second blade is refused
    assert "tilt__blade" in urdf.urdf_text(ch2) and "tilt__guard" in urdf.urdf_text(ch2)
    with pytest.raises(MachineError, match="already carries a blade"):
        bs.attach_blade(ch2, blade())
    with pytest.raises(MachineRefused) as e:
        bs.attach_blade(ch, None)
    assert code(e) == "value_unset"


def test_a_chain_that_is_not_a_bridge_saw_is_refused():
    d = chain().to_dict()
    flat = dict(d, links=[L for L in d["links"] if L["name"] != "tilt"],
                frames=dict(d["frames"], tool=dict(d["frames"]["tool"], link="head")), park={})
    with pytest.raises(MachineError, match="not a bridge saw"):
        bs.attach_blade(Chain.from_dict(flat), blade())
    lean = chain().set_values({"head.origin": {"value": {"rpy": [10.0, 0.0, 0.0]}, "source": "TEST"}})
    with pytest.raises(MachineError, match="does not turn about the z axis"):
        bs.candidates(lean, saw_cut((1000, 800), (1600, 800))[0][0])
    with pytest.raises(MachineError):
        bs.sequence("not a chain", [], rules())


# ---------------------------------------------------------------- straight cuts
def test_straight_cut_passes_offsets_and_free_ends():
    cuts, rem = saw_cut((1000.0, 800.0), (1600.0, 800.0))
    d_final = T + 1.0
    assert rem == [] and len(cuts) == math.ceil(d_final / 10.0) == 4
    depths = [c.depth for c in cuts]
    assert np.allclose(np.diff([0.0] + depths), d_final / 4) and math.isclose(depths[-1], d_final)   # equal passes
    assert math.isclose(sum(np.diff([0.0] + depths)), d_final)                                       # sum to the depth
    for j, c in enumerate(cuts):
        e = ds.runout(R, c.depth)
        assert (c.kind, c.pass_index, c.bevel, c.through, c.radius, c.kerf, c.top) == \
            ("straight", j, 0.0, True, R, KERF, TOP)
        assert np.allclose(c.normal, (0.0, -1.0, 0.0))            # the spindle axis points to the kerf side (right)
        back = j % 2 == 1                                         # both_directions: the passes alternate
        assert np.allclose(c.direction, (-1.0 if back else 1.0, 0.0, 0.0))
        x0, x1 = 1000.0 - e - 2.0, 1600.0 + e + 2.0               # free ends: overcut by e(d) + corner_clearance
        want = [(x1 if back else x0, 800.0 - KERF / 2, TOP + R - c.depth),
                (x0 if back else x1, 800.0 - KERF / 2, TOP + R - c.depth)]
        assert np.allclose([c.start, c.end], want)
        assert math.isclose(c.overcut_start, e + 2.0) and math.isclose(c.overcut_end, e + 2.0) and c.uncut_mm == 0.0
        # the plunge starts and the rise ends with the blade's lowest point lead_clearance above the top
        assert np.allclose(c.lead_in, np.add(c.start, (0, 0, c.depth + 2.0)))
        assert np.allclose(c.lead_out, np.add(c.end, (0, 0, c.depth + 2.0)))
        assert math.isclose(c.lead_in[2] - R, TOP + 2.0)
    one_way, _ = saw_cut((1000.0, 800.0), (1600.0, 800.0), rules=rules(both_directions=False))
    assert all(np.allclose(c.direction, (1.0, 0.0, 0.0)) for c in one_way)
    # the kerf side: left puts the blade on the other side, centre puts the mid-plane on the line
    left, _ = saw_cut((1000.0, 800.0), (1600.0, 800.0), side="left")
    mid, _ = saw_cut((1000.0, 800.0), (1600.0, 800.0), side="centre")
    assert np.allclose(left[0].normal, (0, 1, 0)) and math.isclose(left[0].start[1], 800.0 + KERF / 2)
    assert math.isclose(mid[0].start[1], 800.0)
    # a blind cut: the depth is the caller's, the passes are still equal
    blind, _ = saw_cut((1000.0, 800.0), (1600.0, 800.0), depth=12.0)
    assert [c.depth for c in blind] == [6.0, 12.0] and not blind[0].through
    # a slanted line
    slant, _ = saw_cut((1000.0, 800.0), (1300.0, 1200.0))
    assert np.allclose(slant[0].direction, (0.6, 0.8, 0.0)) and np.allclose(slant[0].normal, (0.8, -0.6, 0.0))


def test_mitre_cut_tilts_about_the_line_at_the_slab_top():
    for bevel in (30.0, -30.0):
        cuts, _ = saw_cut((1000.0, 800.0), (1600.0, 800.0), bevel, rules=rules(both_directions=False))
        br = math.radians(bevel)
        d_final = T / math.cos(br) + 1.0                          # depths are along the blade
        assert len(cuts) == math.ceil(d_final / 10.0) and math.isclose(cuts[-1].depth, d_final)
        for c in cuts:
            N = np.array(c.normal)
            assert c.kind == "mitre" and c.bevel == bevel
            assert np.allclose(N, (0.0, -math.cos(br), math.sin(br)))
            # the kerf face (centre - kerf/2 N) holds the line at the slab top
            face = np.array(c.start) - 0.5 * KERF * N
            assert abs(float((np.array([1000.0, 800.0, TOP]) - face) @ N)) < 1e-9
            assert abs(float((np.array([1600.0, 800.0, TOP]) - face) @ N)) < 1e-9
            # lowest point of the face plane: depth along the blade below the top
            up = np.cross(N, c.direction)
            low = face - R * up
            assert math.isclose((TOP - low[2]) / math.cos(br), c.depth)
            # the lead points: the lowest point of the blade body (the lower of its two kerf faces) is
            # lead_clearance above the top, measured vertically
            for lead, at in ((c.lead_in, c.start), (c.lead_out, c.end)):
                assert math.isclose(lead[2] - R * up[2] - 0.5 * KERF * abs(N[2]), TOP + 2.0)
                assert np.allclose(np.cross(np.subtract(lead, at), up), 0.0, atol=1e-9)     # straight up the blade
    with pytest.raises(MachineRefused) as e:                      # the cap of lithocam.discsaw stays
        bs.mitre_cut((1000.0, 800.0), (1600.0, 800.0), bevel_deg=75.5, slab_top=TOP, thickness=T, blade=blade(),
                     rules=rules(), side="right")
    assert code(e) == "tilt_limit" and e.value.refusal.detail["cap_deg"] == ds.MAX_BEVEL_DEG == 75.0
    assert saw_cut((1000.0, 800.0), (1600.0, 800.0), 75.0, rules=rules(bed_depth=30.0))[0]


def test_depth_rules_refuse_with_the_value_and_the_limit():
    line = ((1000.0, 800.0), (1600.0, 800.0))
    with pytest.raises(MachineRefused) as e:                      # the last pass goes through_extra into the bed
        saw_cut(*line, rules=rules(through_extra=5.0, bed_depth=4.0))
    assert code(e) == "bed_too_thin" and e.value.refusal.detail == {"through_extra": 5.0, "bed_depth": 4.0}
    with pytest.raises(MachineRefused) as e:                      # a blind cut deeper than the slab and the bed
        saw_cut(*line, depth=T + 30.5)
    assert code(e) == "bed_too_thin" and math.isclose(e.value.refusal.detail["into_bed"], 30.5)
    assert saw_cut(*line, depth=T + 30.0)[0]
    with pytest.raises(MachineRefused) as e:                      # the undercut face of a mitre sits lower
        saw_cut(*line, -45.0, rules=rules(through_extra=0.0, bed_depth=2.0))
    assert code(e) == "bed_too_thin"
    assert math.isclose(e.value.refusal.detail["into_bed"], KERF * math.sin(math.pi / 4))
    # the flange stays `clearance` above the slab top: R - r_flange - clearance / cos(bevel)
    small = blade(diameter=200.0, flange_diameter=150.0, guard_radius=110.0)
    with pytest.raises(MachineRefused) as e:
        saw_cut(*line, blade=small)
    d = e.value.refusal.detail
    assert code(e) == "blade_depth_limit" and d["binds"] == "flange"
    assert math.isclose(d["limit"], 100.0 - 75.0 - 1.0) and math.isclose(d["depth"], T + 1.0)
    assert saw_cut(*line, blade=small, depth=24.0)[0]
    with pytest.raises(MachineRefused) as e:
        saw_cut(*line, 60.0, blade=small, depth=23.5)
    assert code(e) == "blade_depth_limit" and math.isclose(e.value.refusal.detail["limit"], 100.0 - 75.0 - 2.0)
    assert saw_cut(*line, 60.0, blade=small, depth=23.0)[0]
    # a guard that wraps below the blade centre limits the depth before the flange does
    with pytest.raises(MachineRefused) as e:
        saw_cut(*line, blade=blade(guard_half_angle_deg=170.0))
    d = e.value.refusal.detail
    assert code(e) == "blade_depth_limit" and d["binds"] == "guard"
    assert math.isclose(d["limit"], R + 320.0 * math.cos(math.radians(170.0)) - 1.0)


def test_stop_short_remainder_is_the_run_out_difference():
    a, b = (1000.0, 800.0), (1600.0, 800.0)
    wall = np.array([[1600.0, 700.0], [1800.0, 700.0], [1800.0, 900.0], [1600.0, 900.0]])   # a body at the end b
    d = T + 1.0
    e, e_bot = ds.runout(R, d), ds.runout(R, d - T)                # h_b: the slab underside
    for cc in (0.0, 2.0):
        cuts, rem = saw_cut(a, b, keep_out=[wall], rules=rules(corner_clearance=cc, both_directions=False))
        assert len(rem) == 1
        r = rem[0]
        # the design's value e(d) - e(d - h_b) at the bottom, plus the stand-off of the top chord from the body
        assert math.isclose(r.length_mm, e - e_bot + cc) and math.isclose(r.top_mm, cc, abs_tol=1e-9)
        assert (r.vertex, r.kind, r.end, r.cut_id, r.part_id) == (b, "stop_short", "b", None, None)
        assert math.isclose(r.depth_mm, d)
        for c in cuts:                                              # each pass ends by its own run-out
            ec = ds.runout(R, c.depth)
            assert math.isclose(c.end[0], 1600.0 - ec - cc) and math.isclose(c.start[0], 1000.0 - ec - cc)
            assert c.overcut_end == 0.0 and math.isclose(c.overcut_start, ec + cc)
            assert math.isclose(c.end[0] + ec, 1600.0 - cc)         # the top chord ends cc before the body
        assert math.isclose(cuts[-1].uncut_end, r.length_mm) and cuts[-1].uncut_start == 0.0
    assert math.isclose(saw_cut(a, b, keep_out=[wall], rules=rules(corner_clearance=0.0))[1][0].length_mm, e - e_bot)
    # a blind cut leaves the whole run-out at its depth
    _, rem = saw_cut(a, b, keep_out=[wall], depth=12.0, rules=rules(corner_clearance=0.0))
    assert math.isclose(rem[0].length_mm, ds.runout(R, 12.0)) and rem[0].depth_mm == 12.0
    # a body further on: the overcut is shortened, and nothing stays when the rim still reaches the corner
    far = wall + [150.0, 0.0]
    cuts, rem = saw_cut(a, b, keep_out=[far], rules=rules(both_directions=False))
    assert rem == [] and math.isclose(cuts[-1].end[0], 1750.0 - e - 2.0) and 1600.0 < cuts[-1].end[0] < 1600.0 + e
    # a body beyond the reach of the whole overcut changes nothing
    cuts, rem = saw_cut(a, b, keep_out=[wall + [300.0, 0.0]], rules=rules(both_directions=False))
    assert rem == [] and math.isclose(cuts[-1].end[0], 1600.0 + e + 2.0)
    # a complete cut that the body forbids
    with pytest.raises(MachineRefused) as x:
        bs.straight_cut(a, b, slab_top=TOP, thickness=T, blade=blade(), rules=rules(), side="right",
                        keep_out=[wall], complete=True)
    assert code(x) == "blade_overcut" and x.value.refusal.detail["remainders"][0]["end"] == "b"
    assert bs.straight_cut(a, b, slab_top=TOP, thickness=T, blade=blade(), rules=rules(), side="right",
                           complete=True)[1] == []


def test_an_edge_shorter_than_the_two_run_outs_is_refused():
    a, b = (1000.0, 800.0), (1200.0, 800.0)
    w0 = np.array([[800.0, 700.0], [1000.0, 700.0], [1000.0, 900.0], [800.0, 900.0]])
    w1 = w0 + [400.0, 0.0]
    with pytest.raises(MachineRefused) as e:
        saw_cut(a, b, keep_out=[w0, w1])
    d = e.value.refusal.detail
    assert code(e) == "blade_runout_exceeds_edge" and d["edge_length"] == 200.0 and d["free_length"] < 0.0
    # the first two passes fit (run-out 69 and 98 mm against 200 mm less the stand-off); the third does not
    assert d["pass_index"] == 2 and math.isclose(d["runout"], ds.runout(R, 23.25))
    # a body across the middle of the line is in the way of every pass
    across = np.array([[1290.0, 700.0], [1310.0, 700.0], [1310.0, 900.0], [1290.0, 900.0]])
    with pytest.raises(MachineRefused) as e:
        saw_cut(a, (1600.0, 800.0), keep_out=[across])
    assert code(e) == "blade_runout_exceeds_edge" and e.value.refusal.detail["pass_index"] == 0
    # a body across the line near its start: the cut begins behind the body and the rest is reported
    near = across - [200.0, 0.0]
    cuts, rem = saw_cut(a, (1600.0, 800.0), keep_out=[near], rules=rules(both_directions=False))
    e31 = ds.runout(R, T + 1.0)
    assert math.isclose(cuts[-1].start[0], 1110.0 + e31 + 2.0) and [r.end for r in rem] == ["a"]
    assert math.isclose(rem[0].length_mm, 110.0 + e31 + 2.0 - ds.runout(R, 1.0))
    with pytest.raises(MachineRefused) as e:
        bs.straight_cut(a, (1600.0, 800.0), slab_top=TOP, thickness=T, blade=blade(), rules=rules(), side="right",
                        keep_out=[near], complete=True)
    assert code(e) == "blade_overcut"
    # a small blade fits between the same two walls
    small = blade(diameter=120.0, flange_diameter=40.0, guard_radius=65.0)
    cuts, rem = saw_cut(a, b, keep_out=[w0, w1], blade=small, depth=6.0)
    assert len(rem) == 2 and {r.end for r in rem} == {"a", "b"}


def test_tread_matches_discsaw_profile_cuts_without_stand_off():
    """With corner_clearance 0 the rule of this module is the rule of discsaw.profile_cuts: the same blade centres
    on every edge and pass of the tread, the mitre edge included."""
    bl, ru = blade(), rules(corner_clearance=0.0, both_directions=False)
    mine, rems = tread_cuts(bl, ru)
    ref = ds.profile_cuts(TREAD, top=TOP, thickness=T, blade_diameter=bl.diameter, kerf=bl.kerf,
                          flange_diameter=bl.flange_diameter, stepdown=ru.stepdown, bevel_deg=MITRE, clearance=1.0,
                          corner_clearance=0.0, lead_clearance=2.0, through_extra=1.0)
    assert len(mine) == len(ref) == 5 + 5 * 4
    for m, r in zip(mine, ref):
        assert (m.edge, m.pass_index) == (r.edge, r.pass_index) and math.isclose(m.depth, r.depth)
        assert np.allclose(m.start, r.start, atol=1e-9) and np.allclose(m.end, r.end, atol=1e-9)
        assert np.allclose(m.normal, r.normal) and np.allclose(m.direction, r.direction)
        assert math.isclose(m.uncut_start, r.uncut_start, abs_tol=1e-9)
        assert math.isclose(m.uncut_end, r.uncut_end, abs_tol=1e-9)
    wedges = ds.uncut_wedges(ref, TREAD)
    assert sorted((r.cut_id, round(r.length_mm, 9)) for r in rems) == \
        sorted((w["edge"], round(w["length_mm"], 9)) for w in wedges)
    # the reflex corner (vertex 3) stops both of its edges; no other corner does
    assert sorted((r.cut_id, r.end, r.vertex) for r in rems) == [(2, "b", (1100.0, 900.0)), (3, "a", (1100.0, 900.0))]


def test_cutout_cuts_stop_short_at_all_four_corners():
    hole = np.array([[1000.0, 800.0], [1420.0, 800.0], [1420.0, 1150.0], [1000.0, 1150.0]])
    body = {"outline": hole, "solid": "outside"}
    d = T + 1.0
    e, e_bot = ds.runout(R, d), ds.runout(R, d - T)
    all_cuts, n_rem = [], 0
    for i in range(4):
        a, b = hole[i], hole[(i + 1) % 4]
        cuts, rem = saw_cut(a, b, side="left", keep_out=[body], rules=rules(both_directions=False))   # the kerf inside
        L = float(np.linalg.norm(b - a))
        t = (b - a) / L
        last = cuts[-1]
        assert math.isclose((np.array(last.start[:2]) - a) @ t, e + 2.0)
        assert math.isclose((np.array(last.end[:2]) - a) @ t, L - e - 2.0)
        assert len(rem) == 2 and all(math.isclose(r.length_mm, e + 2.0 - e_bot) for r in rem)
        all_cuts += cuts
        n_rem += len(rem)
    assert n_rem == 8 and ds.blade_intrudes(all_cuts, hole, T, solid="outside").max_intrusion <= 1e-6
    # the kerf on the wrong side of the hole's edge lies in the stone around it
    with pytest.raises(MachineRefused) as x:
        saw_cut(hole[0], hole[1], side="right", keep_out=[body])
    assert code(x) == "blade_runout_exceeds_edge"
    # a hole too short for the blade
    with pytest.raises(MachineRefused) as x:
        saw_cut((1000.0, 800.0), (1200.0, 800.0), side="left",
                keep_out=[{"outline": hole * [0.5, 1.0] + [500.0, 0.0], "solid": "outside"}])
    assert code(x) == "blade_runout_exceeds_edge"
    with pytest.raises(MachineError, match="not covered"):
        saw_cut(hole[0], hole[1], side="left", keep_out=[dict(body, bevels=[10.0, 0, 0, 0])])


def test_bad_inputs_of_the_primitives_are_typed_refusals():
    ok = dict(slab_top=TOP, thickness=T, blade=blade(), rules=rules(), side="right")
    a, b = (1000.0, 800.0), (1600.0, 800.0)
    cases = [((math.nan, 800.0), b, {}, "value_not_finite"), (a, (1600.0, math.inf), {}, "value_not_finite"),
             (a, (True, 800.0), {}, "value_not_finite"), (None, b, {}, "value_unset"),
             (a, b, {"slab_top": None}, "value_unset"), (a, b, {"slab_top": True}, "value_not_finite"),
             (a, b, {"thickness": math.nan}, "value_not_finite"), (a, b, {"thickness": None}, "value_unset"),
             (a, b, {"depth": math.inf}, "value_not_finite"), (a, b, {"depth": False}, "value_not_finite"),
             (a, b, {"blade": None}, "value_unset"), (a, b, {"rules": None}, "value_unset"),
             (a, b, {"keep_out": [[[0, 0], [math.nan, 0], [1, 1]]]}, "value_not_finite")]
    for pa, pb, kw, want in cases:
        with pytest.raises(MachineRefused) as e:
            bs.straight_cut(pa, pb, **dict(ok, **kw))
        assert code(e) == want
    for bad in (math.nan, None, True, math.inf):
        with pytest.raises(MachineRefused) as e:
            bs.mitre_cut(a, b, bevel_deg=bad, **ok)
        assert code(e) in ("value_not_finite", "value_unset")
    # finite values outside their range
    for kw, where in (({"side": "up"}, "side"), ({"side": 1}, "side"), ({"thickness": 0.0}, "thickness"),
                      ({"thickness": -30.0}, "thickness"), ({"depth": -1.0}, "depth"), ({"depth": 0.0}, "depth"),
                      ({"complete": 1}, "complete"),
                      ({"keep_out": [{"outline": TREAD, "bevels": [80.0, 0, 0, 0, 0, 0]}]}, "keep_out body 0 bevel")):
        with pytest.raises(MachineRefused) as e:
            bs.straight_cut(a, b, **dict(ok, **kw))
        assert code(e) == "value_out_of_range" and e.value.refusal.detail["where"] == where
    with pytest.raises(MachineRefused) as e:
        bs.straight_cut(a, a, **ok)
    assert code(e) == "value_out_of_range" and "length of the cut line" in e.value.refusal.reason
    # inputs that are not what the call reads: no code
    for kw in ({"blade": BLADE}, {"rules": RULES}, {"keep_out": [[[0, 0], [1, 0]]]}, {"keep_out": [{"bevels": [0.0]}]},
               {"keep_out": [{"outline": TREAD, "solid": "both"}]}, {"keep_out": [TREAD[::-1]]},
               {"keep_out": TREAD}, {"keep_out": None}, {"keep_out": {"outline": TREAD}}):
        with pytest.raises(MachineError) as e:
            bs.straight_cut(a, b, **dict(ok, **kw))
        assert not isinstance(e.value, MachineRefused)
    with pytest.raises(MachineError):
        bs.straight_cut((1.0, 2.0, 3.0), b, **ok)


# ---------------------------------------------------------------- the head angles
@pytest.mark.parametrize("angle,want", [(0.0, [-180.0, 0.0, 180.0]), (90.0, [-90.0, 90.0]),
                                        (180.0, [-180.0, 0.0, 180.0]), (270.0, [-90.0, 90.0])])
def test_c_and_a_of_vertical_cuts(angle, want):
    """A vertical cut has two head directions, the spindle on either side, each repeated by 360 deg inside the C
    limits of -185 to 185 (EXAMPLE)."""
    ch = chain()
    t = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    a = np.array([1800.0, 1100.0])
    for side in ("right", "left", "centre"):
        cut = saw_cut(a, a + 500.0 * t, side=side)[0][0]
        cands = bs.candidates(ch, cut)
        assert np.allclose([c for c, _ in cands], want, atol=1e-9) and all(x == 0.0 for _, x in cands)
        for c, x in cands:
            Tw = ch.tool_in_work([0, 0, 0, c, x])
            assert abs(abs(float(Tw[:3, 2] @ cut.normal)) - 1.0) < 1e-12       # the spindle is the cut's normal
            assert abs(abs(float(Tw[:3, 0] @ cut.direction)) - 1.0) < 1e-12    # the tool x axis is the cut tangent
            ac = bs.solve_cut(ch, cut, c, x)
            assert (ac.c_deg, ac.a_deg, ac.joints, ac.index) == (c, x, ("head", "tilt"), -1)
            for k in ("lead_in", "start", "end", "lead_out"):
                q = getattr(ac, k)
                assert (q["head"], q["tilt"]) == (c, x) and ch.check_limits(q) is None
                assert np.allclose(ch.tool_in_work(q)[:3, 3], getattr(cut, k), atol=1e-9)


@pytest.mark.parametrize("angle", [0.0, 90.0, 180.0, 270.0, 33.0])
def test_c_and_a_of_mitres_of_both_signs(angle):
    """A mitre has one head direction: A is the size of the bevel, and the sign of the bevel turns the head by 180
    deg (the tilt of the EXAMPLE machine goes one way only, 0 to 90)."""
    ch = chain()
    t = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    a = np.array([1800.0, 1100.0])
    heads = {}
    for bevel in (35.0, -35.0):
        cut = saw_cut(a, a + 500.0 * t, bevel)[0][0]
        cands = bs.candidates(ch, cut)
        assert all(math.isclose(x, 35.0, abs_tol=1e-9) for _, x in cands) and 1 <= len(cands) <= 2
        assert all(abs(c1 - c0) == 360.0 for (c0, _), (c1, _) in zip(cands, cands[1:]))    # one direction
        for c, x in cands:
            n = ch.tool_in_work([0, 0, 0, c, x])[:3, 2]
            assert n[2] > 0 and abs(abs(float(n @ cut.normal)) - 1.0) < 1e-12
            assert bs.solve_cut(ch, cut, c, x).a_deg == x
        heads[bevel] = cands[0][0] % 360.0
    assert math.isclose((heads[35.0] - heads[-35.0]) % 360.0, 180.0, abs_tol=1e-9)
    # side right, bevel -35 (undercut): the motor leans over the part, the head is at the cut's own angle
    assert math.isclose(heads[-35.0], angle % 360.0, abs_tol=1e-9)


def test_solve_cut_refuses_what_it_cannot_reach_exactly():
    ch = chain()
    cut = saw_cut((1800.0, 1100.0), (2300.0, 1100.0))[0][0]
    with pytest.raises(MachineRefused) as e:                      # angles that are not the cut's plane: no nearest fit
        bs.solve_cut(ch, cut, 0.5, 0.0)
    assert code(e) == "ik_residual" and math.isclose(e.value.refusal.detail["residual_deg"], 0.5)
    with pytest.raises(MachineRefused) as e:
        bs.solve_cut(ch, cut, 0.0, 10.0)
    assert code(e) == "ik_residual"
    for c, a, want in ((190.0, 0.0, "c_windup_limit"), (0.0, -5.0, "tilt_limit"), (math.nan, 0.0, "value_not_finite"),
                       (0.0, True, "value_not_finite"), (None, 0.0, "value_unset"),
                       (0.0, math.inf, "value_not_finite")):
        with pytest.raises(MachineRefused) as e:
            bs.solve_cut(ch, cut, c, a)
        assert code(e) == want
    far = saw_cut((3600.0, 1100.0), (4200.0, 1100.0))[0][0]      # past the EXAMPLE X travel of 3800 mm
    with pytest.raises(MachineRefused) as e:
        bs.solve_cut(ch, far, 0.0, 0.0)
    d = e.value.refusal.detail
    assert code(e) == "travel_limit" and d["joint"] == "bridge" and d["value"] > d["hi"] == 3800.0
    with pytest.raises(MachineRefused) as e:
        bs.sequence(ch, [far], rules())
    assert code(e) == "travel_limit" and e.value.refusal.detail["cut"] == 0
    # a cut that is not a discsaw.Cut, or whose points leave its own blade plane
    with pytest.raises(MachineError):
        bs.solve_cut(ch, {"start": (0, 0, 0)}, 0.0, 0.0)
    with pytest.raises(MachineError, match="across its own plane"):
        bs.solve_cut(ch, dataclasses.replace(cut, end=(2300.0, 1105.0, cut.end[2])), 0.0, 0.0)
    with pytest.raises(MachineRefused) as e:
        bs.solve_cut(ch, dataclasses.replace(cut, start=(math.nan, 1098.0, 300.0)), 0.0, 0.0)
    assert code(e) == "value_not_finite"
    with pytest.raises(MachineRefused) as e:
        bs.solve_cut(ch, dataclasses.replace(cut, lead_in=()), 0.0, 0.0)
    assert code(e) == "value_unset"


def test_a_narrowed_c_range_gives_c_windup_limit_and_no_clamped_angle():
    ch = chain().set_values({"head.limits": {"value": [-10.0, 80.0], "source": "TEST: a narrowed C range"}})
    along_y = saw_cut((1800.0, 900.0), (1800.0, 1400.0))[0]      # needs C 90 or -90
    along_x = saw_cut((1800.0, 900.0), (2300.0, 900.0))[0]       # C 0 fits
    with pytest.raises(MachineRefused) as e:
        bs.candidates(ch, along_y[0])
    d = e.value.refusal.detail
    assert code(e) == "c_windup_limit" and (d["joint"], d["needed"], d["lo"], d["hi"]) == ("head", [-90.0, 90.0],
                                                                                           -10.0, 80.0)
    with pytest.raises(MachineRefused) as e:
        bs.sequence(ch, along_x + along_y, rules())
    assert code(e) == "c_windup_limit"
    seq = bs.sequence(ch, along_x, rules())
    assert [ac.c_deg for ac in seq] == [0.0] * 4
    # a narrowed tilt range refuses the mitre with the needed angle
    ch = chain().set_values({"tilt.limits": {"value": [0.0, 30.0], "source": "TEST: a narrowed A range"}})
    with pytest.raises(MachineRefused) as e:
        bs.sequence(ch, saw_cut((1800.0, 900.0), (2300.0, 900.0), 45.0)[0], rules())
    d = e.value.refusal.detail
    assert code(e) == "tilt_limit" and d["joint"] == "tilt" and (d["lo"], d["hi"]) == (0.0, 30.0)
    assert any(math.isclose(a, 45.0, abs_tol=1e-9) for a in d["needed"])


def random_cuts(n, seed):
    """n single-pass cuts on seeded random lines over the table, one in three a mitre, each with the part it is
    the edge of. EXAMPLE rules with one pass per cut."""
    rng = np.random.default_rng(seed)
    ru = rules(stepdown=60.0)
    out = []
    for i in range(n):
        a = np.array([rng.uniform(900.0, 2700.0), rng.uniform(700.0, 1500.0)])
        th = rng.uniform(0.0, 2.0 * math.pi)
        b = a + rng.uniform(300.0, 700.0) * np.array([math.cos(th), math.sin(th)])
        side = "right" if rng.random() < 0.5 else "left"
        bevel = float(rng.uniform(-45.0, 45.0)) if i % 3 == 0 else 0.0
        cuts, _ = saw_cut(a, b, bevel, side=side, rules=ru, keep_out=[part_beside(a, b, side, bevel)])
        assert len(cuts) == 1
        out.append(dataclasses.replace(cuts[0], edge=i))
    return out, ru


def test_sequence_of_40_seeded_cuts_never_leaves_the_c_limits():
    ch = chain()
    cuts, ru = random_cuts(40, seed=20261128)
    seq = bs.sequence(ch, cuts, ru)
    assert len(seq) == 40 and [ac.index for ac in seq] == list(range(40)) and all(ac.rules == ru for ac in seq)
    assert [ac.cut for ac in seq] == cuts                         # the order is the caller's
    lo, hi = ch.joints["head"].limits
    for ac in seq:
        assert lo <= ac.c_deg <= hi and 0.0 <= ac.a_deg <= 90.0
        assert (ac.c_deg, ac.a_deg) in bs.candidates(ch, ac.cut)                  # a candidate, never clamped
        points = [ac.lead_in, ac.start, ac.end, ac.lead_out] + [q for _, q in ac.approach + ac.retract]
        assert all(ch.check_limits(q) is None for q in points)
        assert all((q["head"], q["tilt"]) == (ac.c_deg, ac.a_deg) for q in points[:4])   # constant inside the cut
    assert [len(ac.retract) for ac in seq] == [0] * 39 + [1]
    # the shortest path: no other choice of candidates turns the head less (all choices of the first 7 cuts)
    head = bs.sequence(ch, cuts[:7], ru)
    total = sum(abs(b.c_deg - a.c_deg) for a, b in zip(head, head[1:]))
    best = min(sum(abs(y[0] - x[0]) for x, y in zip(pick, pick[1:]))
               for pick in itertools.product(*[bs.candidates(ch, c) for c in cuts[:7]]))
    assert math.isclose(total, best, abs_tol=1e-6)
    greedy, at = 0.0, None
    for c in cuts:
        nxt = min((x for x, _ in bs.candidates(ch, c)), key=lambda x: 0.0 if at is None else abs(x - at))
        greedy += 0.0 if at is None else abs(nxt - at)
        at = nxt
    assert sum(abs(b.c_deg - a.c_deg) for a, b in zip(seq, seq[1:])) <= greedy + 1e-6
    # the same list gives the same sequence, and the head angle before the first cut counts when it is given
    assert [(a.c_deg, a.a_deg) for a in bs.sequence(ch, cuts, ru)] == [(a.c_deg, a.a_deg) for a in seq]
    vertical = next(c for c in cuts if c.bevel == 0.0)
    for c0, _ in bs.candidates(ch, vertical):
        assert bs.sequence(ch, [vertical], ru, start={"head": c0})[0].c_deg == c0
    for bad, want in ((math.nan, "value_not_finite"), (True, "value_not_finite"), (None, "value_unset")):
        with pytest.raises(MachineRefused) as e:
            bs.sequence(ch, cuts[:2], ru, start={"head": bad})
        assert code(e) == want
    with pytest.raises(MachineError):
        bs.sequence(ch, cuts[:2], ru, start={"tilt": 0.0})
    with pytest.raises(MachineRefused) as e:
        bs.sequence(ch, cuts[:2], None)
    assert code(e) == "value_unset"
    assert bs.sequence(ch, [], ru) == []


def heights(ch, a, b, n=40):
    """Height of the blade's lowest point above the slab top along the straight joint move from a to b."""
    return [bs.lowest_point(ch, {k: a[k] + (b[k] - a[k]) * i / n for k in a}, R, KERF) - TOP for i in range(n + 1)]


def test_the_head_turns_only_at_the_safe_height():
    ch = chain()
    cuts, _ = tread_cuts()
    ru = rules()
    seq = bs.sequence(ch, cuts, ru)
    assert len(seq) == 25
    turns = 0
    for prev, ac in zip([None] + seq, seq):
        labels = [k for k, _ in ac.approach]
        if prev is None:
            assert labels == ["traverse"]
        elif ac.cut.edge == prev.cut.edge:
            # the next pass of the same line: no way points; the lead-in is in the blade plane at the lead height
            assert labels == [] and (ac.c_deg, ac.a_deg) == (prev.c_deg, prev.a_deg)
            assert min(heights(ch, prev.lead_out, ac.lead_in)) >= 2.0 - 1e-9
            d = ch.tool_in_work(ac.lead_in)[:3, 3] - ch.tool_in_work(prev.lead_out)[:3, 3]
            assert abs(float(d @ ac.cut.normal)) < 1e-9 and abs(d[2]) < 1e-9
        else:
            want = ["rise"] + (["set_a"] if ac.a_deg != prev.a_deg else []) + \
                (["set_c"] if ac.c_deg != prev.c_deg else []) + ["traverse"]
            assert labels == want                                  # rise, set A, set C, traverse; then the plunge
            way = [prev.lead_out] + [q for _, q in ac.approach]
            for (k, q), before in zip(ac.approach, way):
                moved = {n for n in q if abs(q[n] - before[n]) > 1e-9}
                if k == "set_a":
                    assert moved == {"tilt"}
                    turns += 1
                elif k == "set_c":
                    assert moved == {"head"}
                    turns += 1
                elif k == "rise":
                    assert moved <= {"ram"}
                else:
                    assert moved <= {"bridge", "carriage"}
                if k != "rise":                                    # at the safe height from the rise to the traverse
                    assert min(heights(ch, before, q)) >= ru.safe_height - 1e-6
        if ac.approach:
            last = ac.approach[-1][1]
            assert bs.lowest_point(ch, last, R, KERF) - TOP >= ru.safe_height - 1e-9
            assert {n for n in last if abs(last[n] - ac.lead_in[n]) > 1e-9} <= {"ram"}      # straight down
    assert turns >= 6
    # a lower safe height is refused by the rules, not planned
    with pytest.raises(MachineRefused) as e:
        rules(safe_height=0.5)
    assert code(e) == "value_out_of_range"
    # cuts of two blades in one list are refused
    other, _ = saw_cut((1000.0, 800.0), (1600.0, 800.0), blade=blade(kerf=5.0))
    with pytest.raises(MachineError, match="one blade per sequence"):
        bs.sequence(ch, cuts[:1] + other, ru)


def test_axis_cut_to_dict_holds_the_plan():
    ch = chain()
    cuts, _ = saw_cut((1000.0, 800.0), (1600.0, 800.0))
    d = bs.sequence(ch, cuts, rules())[0].to_dict()
    assert d["index"] == 0 and d["joints"] == ["head", "tilt"] and d["rules"] == RULES
    assert set(d["start"]) == {"bridge", "carriage", "ram", "head", "tilt"} and d["cut"]["kind"] == "straight"
    assert d["approach"][0][0] == "traverse"


# ---------------------------------------------------------------- records
def test_records_carry_the_blade_centre_pose_the_hint_and_the_feeds():
    ch = chain()
    cuts, _ = tread_cuts()
    ru, bl = rules(), blade()
    seq = bs.sequence(ch, cuts, ru)
    recs = bs.records(ch, seq, bl, ru, None)
    kinds = [r.kind for r in recs]
    assert kinds[:5] == ["start", "comment", "tool_change", "spindle", "water"]
    assert kinds[-3:] == ["spindle", "water", "end"]
    assert recs[2].data == {"id": "EXAMPLE_625", "mode": "manual"} and recs[3].data == {"rpm": 1500.0, "on": True}
    assert "Simulation only" in recs[1].data["text"]
    moves = [r for r in recs if r.kind == "movel"]
    cutting = [r for r in moves if r.data["cut"]]
    assert len(cutting) == 3 * len(seq)
    assert [r.data["v"] * 60.0 for r in cutting[:3]] == pytest.approx([300.0, 1500.0, 300.0])
    assert all("v" not in r.data for r in moves if not r.data["cut"])
    assert sum(1 for r in recs if r.kind == "comment") == 1 + len(seq)
    for r in moves:
        P, (c, a) = np.array(r.data["pose"]), r.data["rotary"]
        q = urdf.q_chain(ch, r.data["q"])
        assert (q[3], q[4]) == pytest.approx((c, a))
        Tw = ch.tool_in_work(q)
        assert np.allclose(P[:3, 3] * 1000.0, Tw[:3, 3], atol=1e-9)                # the blade centre, metres
        assert np.allclose(P[:3, 2], -Tw[:3, 2], atol=1e-12)                        # pose z = minus the spindle axis
        assert np.allclose(P[:3, :3] @ P[:3, :3].T, np.eye(3), atol=1e-12)
        assert np.linalg.det(P[:3, :3]) == pytest.approx(1.0)
    # the poses of a moved work frame post the same program
    W = np.eye(4)
    W[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    W[:3, 3] = [1.5, -0.25, 0.4]
    moved = bs.records(ch, seq, bl, ru, W)
    assert post.write_gcode(moved, SAW, work_frame=W) == post.write_gcode(recs, SAW)
    for bad in (np.eye(3), np.diag([2.0, 1.0, 1.0, 1.0]), "frame"):
        with pytest.raises(MachineError):
            bs.records(ch, seq, bl, ru, bad)
    with pytest.raises(MachineRefused) as e:
        bs.records(ch, seq, bl, ru, [[math.nan] * 4] * 4)
    assert code(e) == "value_not_finite"


def test_records_refuse_a_cut_that_would_turn_and_a_list_that_was_not_sequenced():
    ch = chain()
    cuts, _ = saw_cut((1000.0, 800.0), (1600.0, 800.0))
    ru, bl = rules(), blade()
    seq = bs.sequence(ch, cuts, ru)
    turned = [dataclasses.replace(ac) for ac in seq]
    turned[1].end = dict(turned[1].end, head=turned[1].end["head"] + 5.0)
    with pytest.raises(MachineRefused) as e:
        bs.records(ch, turned, bl, ru, None)
    d = e.value.refusal.detail
    assert code(e) == "rotary_in_cut" and (d["cut"], d["point"]) == (1, "end") and d["c_at"] == d["c_deg"] + 5.0
    tilted = [dataclasses.replace(ac) for ac in seq]
    tilted[0].start = dict(tilted[0].start, tilt=1.0)
    with pytest.raises(MachineRefused) as e:
        bs.records(ch, tilted, bl, ru, None)
    assert code(e) == "rotary_in_cut"
    alone = [bs.solve_cut(ch, c, 0.0, 0.0) for c in cuts]         # solved, never sequenced: no way to the lead-in
    with pytest.raises(MachineError, match="not sequenced"):
        bs.records(ch, alone, bl, ru, None)
    with pytest.raises(MachineError, match="not sequenced"):
        bs.records(ch, seq[::-1], bl, ru, None)
    with pytest.raises(MachineError, match="other rules"):
        bs.records(ch, seq, bl, rules(feed=900.0), None)
    with pytest.raises(MachineError, match="another blade"):
        bs.records(ch, seq, blade(kerf=3.5), ru, None)
