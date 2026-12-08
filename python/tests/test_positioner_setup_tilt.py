"""Per-setup E1 tilt on a positioner station (step 4): candidate tilts, the reach-score chooser with its counters, the program
cut at its setups and joined with coordinated, swept reorientation moves at the arm's safe pose, and the posted E1 values."""
import copy
import math
import pathlib

import numpy as np
import pytest

pytest.importorskip("lithocam.studio.core")
pytest.importorskip("tesseract_robotics")

from lithocam import post  # noqa: E402
from lithocam.studio import planner, positioner_plan as pp, program  # noqa: E402
from cable_example import EXAMPLE_BODY_CLEARANCE  # noqa: E402
from test_positioner_statue import _pos_station, _rough_steps, cell  # noqa: E402,F401

SETUPS = [(0.0, 0.0), (90.0, 0.0), (90.0, 40.0)]       # table deg, tool tilt deg of three setups (EXAMPLE)


def test_tilt_candidates_are_zero_and_steps_inside_the_range():
    st = _pos_station(pathlib.Path("."))
    assert pp.tilt_candidates(st) == [float(v) for v in range(-90, 91, 15)]
    kp2 = _pos_station(pathlib.Path("."), model="KP2-HV2600 HW")
    assert pp.tilt_candidates(kp2) == [float(v) for v in range(0, 121, 15)]
    cab = copy.deepcopy(st)
    cab.positioner["cable"]["tilt"] = {"measured_deg": 40.0, "date": "2026-12-05"}
    assert pp.tilt_candidates(cab) == [float(v) for v in range(-30, 31, 15)]              # the cable window cuts it


def test_chooser_records_candidates_and_winners_and_never_picks_worse_than_zero():
    for model, dens in (("DKP750-2 HW", 400.0), ("KP2-HV2600 HW", 2700.0)):
        st = _pos_station(pathlib.Path("."), model=model, density=dens)
        before = pp.COUNTS["candidates_tried"]
        tilts = pp.choose_setup_tilts(st, SETUPS, st.stock)
        assert len(tilts) == 3 and pp.COUNTS["candidates_tried"] - before == 3 * len(pp.tilt_candidates(st))
        for j, w in enumerate(tilts):
            row = pp.LAST["setup {}".format(j)]
            fails = dict(row["candidates"])
            assert row["winner"] == w and fails[w] == min(fails.values())
            if 0.0 in fails:
                assert fails[w] <= fails[0.0]
            print("{} setup {}: winner {:g} deg, unreachable poses {} of {} (tilt 0: {})".format(
                model, j, w, fails[w], row["targets"], fails.get(0.0)))


def test_per_setup_tilt_lowers_unreachable_stone_poses_on_the_kp2_granite_case():
    """Measured 2026-12-05 (tool axis tilted 40 deg, EXAMPLE granite on the KP2-HV2600 HW): at tilt 0 every one of the 32
    sampled tool poses is unreachable; the chooser's tilt reaches all of them. Setups the arm reaches at 0 stay at 0."""
    st = _pos_station(pathlib.Path("."), model="KP2-HV2600 HW", density=2700.0)
    tilts = pp.choose_setup_tilts(st, SETUPS, st.stock)
    row = pp.LAST["setup 2"]
    fails = dict(row["candidates"])
    assert fails[0.0] == row["targets"] and fails[tilts[2]] == 0 and tilts[2] > 0.0
    assert tilts[0] == 0.0 and tilts[1] == 0.0


def test_ramp_is_coordinated_swept_and_refused_when_it_collides():
    from lithocam import post as _post  # noqa: F401
    from lithocam.studio import planner
    st = _pos_station(pathlib.Path("."), model="KP2-HV2600 HW")
    pos = {k: v for k, v in st.positioner.items()}
    be = planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), None, positioner=pos)
    q_up = [0.0, -math.pi / 2, math.pi / 2, 0.0, 0.0, 0.0]
    recs, why = pp._ramp(be, st, q_up, (0.0, 0.0), (0.0, 0.0))
    assert recs == [] and why == ""
    recs, why = pp._ramp(be, st, q_up, (0.0, 0.0), (0.0, 40.0), max_step=5.0)             # E2 alone is clear of the robot
    assert why == "" and len(recs) == 8 and recs[-1].data["e2"] == pytest.approx(40.0) and all(r.data["q"] == q_up for r in recs)
    recs, why = pp._ramp(be, st, q_up, (0.0, 0.0), (-1.0, 0.0))
    assert "outside its range" in why                                                       # refused by the range, not clamped
    recs, why = pp._ramp(be, st, q_up, (0.0, 0.0), (60.0, 0.0))                              # KP2 tilted over the folded arm
    assert "collides (swept" in why and len(recs) < 12


@pytest.mark.xfail(strict=True, reason="KNOWN GAP (plans/KNOWN_GAPS_0.1.0a3.md, two-axis positioners, re-measured "
                   "2026-12-07 on dev/wrist-branch): the plan has no error and no unreachable sample now; the gate refuses "
                   "the reorientation ramp's movej records (robot still, E1/E2 moving) that carry no link speed (vj), so "
                   "they post at the controller's default axis speed, over the cell's 25 % link speed. a4: the joined "
                   "records go through the link-limits pass.")
def test_setup_tilts_program_joins_the_parts_with_a_reorientation_and_posts_e1(cell):
    tmp, tools, part = cell
    st = _pos_station(tmp, model="DKP750-2 HW", density=400.0)
    st.positioner["setup_tilts"] = [0.0, 30.0]
    # the cable allowance is cell data in the station key: entered before the plan (2026-12-07: set after it, the plan
    # read as stale at the gate)
    st.cable_allowance = {"axis46_sum": {"measured_deg": 220.0, "date": "2026-11-30"}}
    st.body_clearance = dict(EXAMPLE_BODY_CLEARANCE, **st.body_clearance)   # every body class entered (TEST fixture)
    prog = program.Program("R", _rough_steps())
    ex = program.expand(st, program.load_robot("kr120"), prog, tools, part)
    assert not ex.errors, ex.errors[:3]
    assert ex.stats["setup_tilts"] == [0.0, 30.0]
    mv = [r for r in ex.records if r.kind in ("movej", "movel") and r.data.get("e1") is not None]
    e1 = [r.data["e1"] for r in mv]
    assert min(e1) == 0.0 and max(e1) == 30.0 and 5.0 in e1                                  # the ramp passes 5, 10, ... 30
    assert pp.record_problems(st, ex.records) == []
    ramp = [r for r in mv if r.data["e1"] not in (0.0, 30.0)]
    assert len(ramp) == 5 and all(r.data["q"] == ramp[0].data["q"] for r in ramp)           # the arm stays at its safe pose
    for dialect in ("krl", "rapid"):
        text = post.write(ex.records, dialect, max_lines=0)
        vals = [v for v in post.external_axes(text, dialect, "E1") if v is not None]
        assert min(vals) == pytest.approx(0.0, abs=1e-3) and max(vals) == pytest.approx(30.0, abs=1e-3)
    # the post gate takes the joined plan itself (re-audit B4: no stand-in object, no allow_no_collisions), planned with
    # collisions on. Re-measured 2026-12-07 (statue_ops.reach_cut, dev/wrist-branch): the unreachable samples of the
    # EXAMPLE tool and part were all in the rapids of passes beyond the tool's reach, no longer posted; with none left the
    # joined plan posts with no allow flag (see test_positioner_statue)
    assert ex.collisions is True and ex.unreachable == 0, ex.unreachable
    out = program.gate_records(st, ex, prog=prog)
    text = [str(r.data.get("text", "")) for r in out if r.kind == "comment"]
    assert any("PLACEHOLDER" in t for t in text) and any("collision check: done" in t for t in text)
    mv = [r for r in out if r.kind in ("movej", "movel")]
    assert all(r.data.get("e1") is not None and r.data.get("e2") is not None for r in mv) and pp.record_problems(st, out) == []


def test_a_tilt_outside_the_range_is_refused_with_the_reason(cell):
    tmp, tools, part = cell
    st = _pos_station(tmp, model="KP2-HV2600 HW", density=2700.0)
    st.positioner["setup_tilts"] = [0.0, -20.0]                   # KP2 A1 is 0..120
    ex = program.expand(st, program.load_robot("kr120"), program.Program("R", _rough_steps()), tools, part)
    assert any("outside its range" in e and "tilt -20" in e for e in ex.errors), ex.errors[:3]


# ---------------------------------------------------------------- audit wave 2, B3: fail closed, counts summed (fast, fake parts)
def _fake_expand(bad_counts, collisions=(True, True)):
    parts = []

    def fn(st_k, robot, prog, tools, part, q0, mfp, progress, be, leftover, cancel, mode):
        k = len(parts)
        parts.append(k)
        ok = np.array([False] * bad_counts[k] + [True] * 4)
        q = [0.0, -math.pi / 2, math.pi / 2, 0.0, 0.0, 0.0]          # the arm folded up: clear for E2 turns and small tilts
        recs = [post.Rec("start", {"name": "p"}), post.Rec("movej", {"q": q, "e1": 10.0 * k}),
                post.Rec("movej", {"q": q, "e1": 10.0 * k + 5.0}), post.Rec("end")]
        return program.Expansion(segments=[types.SimpleNamespace(ok=ok, q=np.zeros((len(ok), 6)))], records=recs, messages=["m{}".format(k)],
                                 key="key{}".format(k), collisions=collisions[k])
    return fn


def _two_setup_program():
    return program.Program("P", [program.Step("setup", {"yaw": 0.0}), program.Step("movej", {"joints": [0] * 6}),
                                 program.Step("setup", {"yaw": 90.0}), program.Step("movej", {"joints": [0] * 6})])


import types  # noqa: E402


def _box_stl(path, sx, sy, sz):
    """EXAMPLE stone: an ASCII STL box (mm), its base on z = 0 centred on x, y (the faceplate centre)."""
    x0, x1, y0, y1 = -sx / 2.0, sx / 2.0, -sy / 2.0, sy / 2.0
    v = [(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0), (x0, y0, sz), (x1, y0, sz), (x1, y1, sz), (x0, y1, sz)]
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6),
         (3, 0, 4), (3, 4, 7)]
    with open(str(path), "w") as fh:
        fh.write("solid box\n")
        for t in f:
            fh.write("facet normal 0 0 0\nouter loop\n" + "".join("vertex {} {} {}\n".format(*v[i]) for i in t) +
                     "endloop\nendfacet\n")
        fh.write("endsolid box\n")


def _stone_station(tmp, dims=(50.0, 50.0, 50.0), **kw):
    """_pos_station with its part.stl written as an EXAMPLE box stone (the reorientation backend carries the part)."""
    _box_stl(tmp / "part.stl", *dims)
    return _pos_station(tmp, **kw)


def test_expand_per_setup_sums_unreachable_and_collision_flags_of_all_parts(tmp_path):
    st = _stone_station(tmp_path)
    st.positioner["setup_tilts"] = [0.0, 0.0]
    ex = pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None, _fake_expand([3, 5]))
    assert ex.unreachable == 8                                   # 3 from the first part and 5 from the second, none dropped
    assert ex.collisions is True and not ex.errors, ex.errors
    ex2 = pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None,
                              _fake_expand([0, 0], collisions=(True, False)))
    assert ex2.collisions is False                               # one part planned without collision checks: the plan says so


def test_expand_per_setup_fails_closed_when_the_reorientation_backend_cannot_be_built(monkeypatch, tmp_path):
    st = _stone_station(tmp_path)
    st.positioner["setup_tilts"] = [0.0, 30.0]
    real = planner.CellBackend

    def boom(*a, **k):
        if (k.get("positioner") or {}).get("fixed_tilt_deg") is None and k.get("positioner"):
            raise RuntimeError("no scene graph (test)")
        return real(*a, **k)
    monkeypatch.setattr(planner, "CellBackend", boom)
    ex = pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None, _fake_expand([0, 0]))
    assert any("reorientation before setup part 2" in e and "cannot be checked" in e and "no scene graph" in e for e in ex.errors), ex.errors
    # E2 alone also needs the sweep: still refused without a backend
    st.positioner["setup_tilts"] = [10.0, 10.0]
    ex = pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None, _fake_expand([0, 0]))
    assert any("cannot be checked" in e for e in ex.errors), ex.errors
    # a part file that is not there: Tesseract would load an empty part, so nothing is planned (typed reason and place)
    monkeypatch.setattr(planner, "CellBackend", real)
    st.part_path = str(tmp_path / "missing.stl")
    with pytest.raises(planner.PartFileMissing) as ei:
        pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None, _fake_expand([0, 0]))
    assert "missing.stl is missing" in str(ei.value) and ei.value.code == "PART_FILE_MISSING"
    assert ei.value.place == ("station", {"name": "part_path"})


def test_a_colliding_reorientation_is_an_error_not_skipped(tmp_path):
    """KP2: the arm sits folded up at its last pose; tilting to 60 deg runs into it (swept, both axes moving). Gap 2 note:
    with axis 5 at 0 (the spindle pointing up) the earlier version of this test hit only in the straight 5 deg casts from
    0 to 15 deg, never in the discrete check at any tilt; the sweep bound with halvings proves that ramp clear. With
    axis 5 at 30 the spindle meets the turn plate from 35 deg (discrete), a real contact the ramp must refuse."""
    st = _stone_station(tmp_path, model="KP2-HV2600 HW")
    be = planner.make_backend(st, program.CELLS, two_axis=True)
    be.set_tool_mode("spindle")
    pp.apply_clearance(be, st)
    up = [0.0, -math.pi / 2, math.pi / 2, 0.0, 0.0, 0.0]
    assert not any(be.in_collision(up, (math.radians(a), 0.0)) for a in range(0, 121, 5))
    q = [0.0, -math.pi / 2, math.pi / 2, 0.0, math.radians(30.0), 0.0]
    assert be.in_collision(q, (math.radians(60.0), 0.0)) is True and not be.in_collision(q, (0.0, 0.0))
    st.positioner["setup_tilts"] = [0.0, 60.0]
    ex = pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None, _fake_expand([0, 0]))
    assert not ex.errors, ex.errors                                    # axis 5 at 0: proven clear (no cast artifact)
    fn = _parts_at(q)
    ex = pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None, fn)
    assert any("reorientation before setup part 2" in e and "collides (swept" in e for e in ex.errors), ex.errors


# ---------------------------------------------------------------- re-audit (fix 3), B3: the reorientation carries the part
Q_SIDE = [-30.0, -60.0, 90.0, 0.0, 30.0, 0.0]       # EXAMPLE waiting pose of the KR 120 beside the DKP (deg)


def _parts_at(q, table=(0.0, 0.0), warnings=((), ())):
    """Fake parts: part k holds the arm at q (rad) at table angle table[k] and reports the cell warnings warnings[k]."""
    seen = []

    def fn(st_k, robot, prog, tools, part, q0, mfp, progress, be, leftover, cancel, mode):
        k = len(seen)
        seen.append(k)
        recs = [post.Rec("start", {"name": "p"}), post.Rec("movej", {"q": list(q), "e1": table[k]}), post.Rec("end")]
        return program.Expansion(segments=[types.SimpleNamespace(ok=np.array([True]), q=np.zeros((1, 6)))], records=recs,
                                 messages=[], key="k{}".format(k), collisions=True, cell_warnings=list(warnings[k]))
    return fn


def test_a_stone_that_hits_the_arm_while_tilting_is_refused(tmp_path):
    """DKP750-2 HW, the arm waiting beside it: tilting 0 -> 90 deg swings a 300 x 300 x 800 mm stone into link 3 (from about
    40 deg). The bare positioner sweeps clear; with the part on the turn link the reorientation is refused."""
    q = [math.radians(v) for v in Q_SIDE]
    big = tmp_path / "big"
    big.mkdir()
    st = _stone_station(big, dims=(300.0, 300.0, 800.0))
    st.positioner["setup_tilts"] = [0.0, 90.0]
    ex = pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None, _parts_at(q))
    assert any("reorientation before setup part 2" in e and "collides (swept" in e for e in ex.errors), ex.errors
    # control: a 50 mm stone tilts clear of the same arm pose
    st = _stone_station(tmp_path)
    st.positioner["setup_tilts"] = [0.0, 90.0]
    ex = pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None, _parts_at(q))
    assert not ex.errors, ex.errors


def _near_plate_q(st):
    """Arm pose (rad) with the spindle 0.05 mm over the DKP positioner (tool down, 250 mm off the turn axis), found by
    bisection on the height with no clearance; E2 turns leave that distance as it is."""
    be = planner.make_backend(st, program.CELLS, two_axis=True)
    be.set_tool_mode("spindle")
    W0 = pp.setup_world_frame(st, 0.0, 0.0)

    def q_at(z, seed):
        T = np.eye(4)
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = [0.25, 0.0, z]
        sols = be.cell.ik(W0 @ T, seed)
        return min(sols, key=lambda v: float(np.linalg.norm(v - seed))) if sols else None
    lo, hi = 0.0, 1.0
    qh = q_at(hi, np.radians([0.0, -90.0, 90.0, 0.0, 30.0, 0.0]))
    assert qh is not None and not be.in_collision(qh, (0.0, 0.0))
    for _ in range(40):
        m = 0.5 * (lo + hi)
        qm = q_at(m, qh)
        if qm is not None and not be.in_collision(qm, (0.0, 0.0)):
            hi, qh = m, qm
        else:
            lo = m
    q = q_at(hi + 0.05e-3, qh)
    assert not be.in_collision(q, (0.0, 0.0)) and be.in_collision(q_at(hi - 0.05e-3, qh), (0.0, 0.0))
    return [float(v) for v in q]


def test_the_reorientation_keeps_the_positioner_clearance_and_the_cell_warnings(tmp_path):
    """A 5 mm positioner clearance turns a 0.05 mm near contact during an E2 turn (0 -> 10 deg) into an error; with no
    clearance the same turn is clear. The cell warnings of every part are kept, not only the first part's."""
    q = _near_plate_q(_stone_station(tmp_path, clearance=None))
    for clearance in (None, 5.0):
        st = _stone_station(tmp_path, clearance=clearance)
        st.positioner["setup_tilts"] = [0.0, 0.0]
        ex = pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None,
                                 _parts_at(q, table=(0.0, 10.0), warnings=(["w part 1"], ["w part 2"])))
        if clearance is None:
            assert not ex.errors, ex.errors
        else:
            assert any("reorientation before setup part 2" in e and "collides (swept" in e for e in ex.errors), ex.errors
        assert ex.cell_warnings == ["w part 1", "w part 2"]


def test_setup_tilts_auto_chooses_per_setup_and_reports_the_counters(tmp_path):
    """Audit section 5: setup_tilts="auto" through expand_per_setup (fake parts, real chooser on the KP2 granite station)."""
    st = _stone_station(tmp_path, model="KP2-HV2600 HW", density=2700.0)
    st.positioner["setup_tilts"] = "auto"
    steps = [program.Step("statue_rough", {"setups": "0,0; 90,0; 90,40", "facing_deg": 180.0, "tool": "R8", "index": 0})]
    for k, y in enumerate((0.0, 90.0, 90.0)):
        steps += [program.Step("setup", {"yaw": y}), program.Step("movej", {"joints": [0] * 6})]
    before = pp.COUNTS["setups_chosen"]
    ex = pp.expand_per_setup(st, program.load_robot("kr120"), program.Program("A", steps), {}, None, _fake3())
    assert ex.stats["setup_tilts"] == [0.0, 0.0, 30.0]
    assert pp.COUNTS["setups_chosen"] - before == 3 and pp.LAST["setup 2"]["winner"] == 30.0
    assert any("positioner setup tilts (E1, deg): 0, 0, 30 (chosen by reach score)" in m for m in ex.messages)


def _fake3():
    def fn(st_k, robot, prog, tools, part, q0, mfp, progress, be, leftover, cancel, mode):
        q = [0.0, -math.pi / 2, math.pi / 2, 0.0, 0.0, 0.0]
        recs = [post.Rec("start", {"name": "p"}), post.Rec("movej", {"q": q, "e1": 0.0}), post.Rec("end")]
        return program.Expansion(segments=[types.SimpleNamespace(ok=np.array([True]), q=np.zeros((1, 6)))], records=recs,
                                 messages=[], key="k{}".format(id(prog)), collisions=True)
    return fn


# ---------------------------------------------------------------- fix 4: the full cell scene and the cutter in the reorientation
# standing on the faceplate (0.1 mm over it, within the touch tolerance of dev/touch-is-hit): declared mounted
# (orchestrator decision 2026-12-07: a fixture may touch its plate only when declared "mounted_on": "plate")
TALL_VISE = {"name": "tall_vise", "size_mm": [300, 300, 800], "origin": {"xyz": [0, 0, 400], "rpy": [0, 0, 0]},
             "on_turntable": True, "mounted_on": "plate"}


def test_a_fixture_on_the_turntable_that_hits_the_arm_while_tilting_is_refused(tmp_path):
    """Audit fix 3, item 1: expand_per_setup never prepared the cell scene of its reorientation backend, so a 300 x 300 x
    800 mm fixture on the faceplate tilting 0 -> 90 deg into the arm waiting beside the DKP passed (errors == []). The 50 mm
    stone alone tilts clear (test above); with the fixture riding on the turn link the reorientation is refused."""
    q = [math.radians(v) for v in Q_SIDE]
    st = _stone_station(tmp_path)
    st.positioner["setup_tilts"] = [0.0, 90.0]
    st.fixtures = [dict(TALL_VISE)]
    ex = pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None, _parts_at(q))
    assert any("reorientation before setup part 2" in e and "collides (swept" in e for e in ex.errors), ex.errors
    # control: a low clamp on the plate tilts clear of the same arm pose
    st.fixtures = [{"name": "clamp", "size_mm": [100, 100, 20], "origin": {"xyz": [0, 0, 10], "rpy": [0, 0, 0]},
                    "on_turntable": True, "mounted_on": "plate"}]      # on the plate: declared (decision 2026-12-07)
    ex = pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None, _parts_at(q))
    assert not ex.errors, ex.errors


def _arcs_at(q, end=0.0, via=0.0):
    """Fake parts whose only motions are circular moves (movec) holding the arm at q (rad), table angle `end` at the end
    point and `via` at the via point (both 0 by default)."""
    seen = []

    def fn(st_k, robot, prog, tools, part, q0, mfp, progress, be, leftover, cancel, mode):
        k = len(seen)
        seen.append(k)
        recs = [post.Rec("start", {"name": "p"}),
                post.Rec("movec", {"q": list(q), "q_via": list(q), "e1": float(end), "e1_via": float(via)}),
                post.Rec("end")]
        return program.Expansion(segments=[types.SimpleNamespace(ok=np.array([True]), q=np.zeros((1, 6)))], records=recs,
                                 messages=[], key="a{}".format(k), collisions=True)
    return fn


def test_a_part_of_circular_moves_is_reoriented_and_checked_too(tmp_path):
    """Audit fix 4, item 3: expand_per_setup looked for movej / movel only, so two parts whose motions are movec skipped
    the reorientation: the tall vise tilting 0 -> 90 deg into the arm passed (errors == []). Every motion kind counts."""
    q = [math.radians(v) for v in Q_SIDE]
    st = _stone_station(tmp_path)
    st.positioner["setup_tilts"] = [0.0, 90.0]
    st.fixtures = [dict(TALL_VISE)]
    ex = pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None, _arcs_at(q))
    assert any("reorientation before setup part 2" in e and "collides (swept" in e for e in ex.errors), ex.errors
    # control: a low clamp on the plate tilts clear of the same arm pose (the ramp ran and found nothing)
    st.fixtures = [{"name": "clamp", "size_mm": [100, 100, 20], "origin": {"xyz": [0, 0, 10], "rpy": [0, 0, 0]},
                    "on_turntable": True, "mounted_on": "plate"}]      # on the plate: declared (decision 2026-12-07)
    ex = pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None, _arcs_at(q))
    assert _only_movec_refused(ex.errors), ex.errors
    assert [r.data["e1"] for r in ex.records if r.kind == "movej"][-1] == 90.0     # the ramp reaches the new tilt


def _only_movec_refused(errors):
    """Positioner fix 14: a part that starts with a movec is refused always (also at the arm's last pose); the ramp
    before it found nothing."""
    return len(errors) == 1 and "arm move before setup part 2" in errors[0] and "movec" in errors[0]


def test_the_reorientation_before_a_circular_move_ends_at_its_via_point(tmp_path):
    """Positioner fix 5 audit, item 2 (survivor positioner_plan.py: the ramp target taken from the movec end point): a movec
    passes its via point first, so the reorientation before a part that starts with one ends at the via point's E2 (table
    angle 30 deg), not at its end point's (60 deg)."""
    q = [math.radians(v) for v in Q_SIDE]
    st = _stone_station(tmp_path)
    st.positioner["setup_tilts"] = [0.0, 30.0]
    ex = pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None, _arcs_at(q, end=60.0, via=30.0))
    assert _only_movec_refused(ex.errors), ex.errors
    ramp = [r for r in ex.records if r.kind == "movej"]
    assert ramp and (ramp[-1].data["e1"], ramp[-1].data["e2"]) == (30.0, 30.0), [(r.data["e1"], r.data["e2"]) for r in ramp]
    arcs = [r for r in ex.records if r.kind == "movec"]
    assert [(r.data["e2_via"], r.data["e2"]) for r in arcs] == [(30.0, 60.0), (30.0, 60.0)]


def test_a_missing_fixture_mesh_refuses_the_per_setup_plan(tmp_path):
    from lithocam import cellscene
    st = _stone_station(tmp_path)
    st.positioner["setup_tilts"] = [0.0, 30.0]
    st.fixtures = [{"name": "vise", "mesh": str(tmp_path / "vise_gone.stl"), "on_turntable": True}]
    with pytest.raises(cellscene.FixtureMeshMissing) as ei:
        pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None, _parts_at([0.0] * 6))
    assert ei.value.code == "FIXTURE_MESH_MISSING" and "vise_gone.stl is missing" in str(ei.value)


def _tools(tmp_path):
    from lithocam.studio.core import lc
    from test_statue_studio import TOOLS_CSV
    (tmp_path / "tools.csv").write_text(TOOLS_CSV)
    return {t.id: t for t in lc.read_tool_library(str(tmp_path / "tools.csv")).tools}


def _tip_over_plate_q(st, y_m, z_m):
    """Arm pose (rad): the R8 tip (EXAMPLE 40 mm stickout) pointing down at (0, y, z) m in the faceplate frame at E1 = E2 = 0."""
    be = planner.make_backend(st, program.CELLS, two_axis=True)
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [0.0, y_m, z_m]
    seed = np.radians([0.0, -90.0, 90.0, 0.0, 30.0, 0.0])
    sols = be.cell.ik(pp.setup_world_frame(st, 0.0, 0.0) @ T @ np.linalg.inv(st.spindle_model().tcp(40.0)), seed)
    return [float(v) for v in min(sols, key=lambda v: float(np.linalg.norm(v - seed)))]


def _parts_with_cutter(q, tool, mode="spindle"):
    """Fake parts at the arm pose q; part 1 ends with `tool` in the spindle (None: none) and its backend in `mode`."""
    seen = []

    def fn(st_k, robot, prog, tools, part, q0, mfp, progress, be, leftover, cancel, mode_):
        k = len(seen)
        seen.append(be)
        be.set_tool_mode(mode)
        be.set_cutter(tool)
        recs = [post.Rec("start", {"name": "p"}), post.Rec("movej", {"q": list(q), "e1": 0.0}), post.Rec("end")]
        return program.Expansion(segments=[types.SimpleNamespace(ok=np.array([True]), q=np.zeros((1, 6)))], records=recs,
                                 messages=[], key="c{}".format(k), collisions=True)
    return fn, seen


def test_the_reorientation_carries_the_cutter_of_the_part_before(tmp_path):
    """Audit fix 3, item 1 (survivor: _with_cutter replaced by the bare backend): the R8 tip 20 mm over the DKP plate,
    150 mm off the tilt axis. Tilting 0 -> 10 deg lifts the plate under it by about 30 mm: the mounted cutter meets it in
    the step 5 -> 10 deg; the bare spindle (60 mm up) stays clear. A cutter not in the tool library cannot be checked."""
    tools = _tools(tmp_path)
    st = _stone_station(tmp_path, clearance=None)
    st.positioner["setup_tilts"] = [0.0, 10.0]
    q = _tip_over_plate_q(st, 0.15, 0.02)
    prog, robot = _two_setup_program(), program.load_robot("kr120")
    fn, _ = _parts_with_cutter(q, None)
    ex = pp.expand_per_setup(st, robot, prog, tools, None, fn)
    assert not ex.errors, ex.errors                                    # the bare spindle tilts clear
    fn, seen = _parts_with_cutter(q, tools["R8"])
    ex = pp.expand_per_setup(st, robot, prog, tools, None, fn)
    assert seen[0].cutter_state()[0] == "R8"
    assert any("reorientation before setup part 2" in e and "E1 5.0->10.0" in e and "collides (swept" in e
               for e in ex.errors), ex.errors
    fn, _ = _parts_with_cutter(q, tools["R8"])
    ex = pp.expand_per_setup(st, robot, prog, {}, None, fn)            # R8 is not in the library handed to the plan
    assert any("reorientation before setup part 2" in e and "cannot be checked" in e and
               "the cutter R8 of the setup before is not in the tool library" in e for e in ex.errors), ex.errors


def test_with_cutter_hands_over_the_tool_mode_and_the_cutter_state(tmp_path):
    tools = _tools(tmp_path)
    st = _stone_station(tmp_path)
    be2 = planner.make_backend(st, program.CELLS, two_axis=True)
    be2.set_tool_mode("spindle")
    bp = planner.make_backend(st, program.CELLS)
    bp.set_tool_mode("wire")
    got, why = pp._with_cutter(be2, bp, tools)
    assert got is be2 and why == "" and be2._tool_mode == "wire" and be2.cutter_state() is None
    bp.set_tool_mode("spindle")
    bp.set_cutter(tools["B6"], 5.0)
    got, why = pp._with_cutter(be2, bp, tools)
    assert got is be2 and be2._tool_mode == "spindle" and be2.cutter_state() == bp.cutter_state() == ("B6", 5.0, (), False)
    bp.set_cutter(None)
    pp._with_cutter(be2, bp, tools)
    assert be2.cutter_state() is None                                  # the cutter taken out goes out here too
    bp.set_cutter(tools["R8"])
    got, why = pp._with_cutter(be2, bp, {"B6": tools["B6"]})
    assert got is None and "the cutter R8 of the setup before is not in the tool library" in why
    assert pp._with_cutter(None, bp, tools) == (None, "")


def test_the_tilt_chooser_sees_the_fixtures(tmp_path):
    """Every backend that plans or checks a move gets the cell scene: the reach score of a tilt counts a tool pose inside a
    fixture on the faceplate as unreachable (the 300 x 300 x 800 mm vise encloses the whole stock)."""
    st = _stone_station(tmp_path)
    pp.choose_setup_tilts(st, [(0.0, 0.0)], st.stock)
    bare = dict(pp.LAST["setup 0"]["candidates"])
    st.fixtures = [dict(TALL_VISE)]
    pp.choose_setup_tilts(st, [(0.0, 0.0)], st.stock)
    row = pp.LAST["setup 0"]
    vise = dict(row["candidates"])
    assert all(v == row["targets"] for v in vise.values()) and min(bare.values()) < row["targets"], (bare, vise)


# ---------------------------------------------------------------- fix 5: the chooser's scene, world parts across setups
def test_the_tilt_chooser_refuses_a_scene_error_and_carries_the_end_effector(tmp_path, monkeypatch):
    """Audit fix 4, item 1 (weak): choose_setup_tilts dropped the errors of cellscene.prepare, so a fixture sunk 10 mm into
    the plate (undeclared) scored every tilt fully unreachable with no reason; and it left out Station.end_effector."""
    from pathlib import Path
    import lithocam.endeffector as E
    st = _stone_station(tmp_path)
    put, real = [], E.apply_to_backend
    monkeypatch.setattr(E, "apply_to_backend", lambda be, ee: put.append((be, ee)) or real(be, ee))
    st.fixtures = [{"name": "sunk", "size_mm": [60, 60, 100], "origin": {"xyz": [100, 0, 40], "rpy": [0, 0, 0]},
                    "on_turntable": True}]
    with pytest.raises(ValueError, match="setup tilts cannot be chosen: the cell scene has errors: fixture fixture_sunk "
                                         r"overlaps the turntable plate"):
        pp.choose_setup_tilts(st, [(0.0, 0.0)], st.stock)
    st.fixtures = []
    pp.choose_setup_tilts(st, [(0.0, 0.0)], st.stock)
    assert put == []                                                 # no end-effector stated: none attached
    st.end_effector = str(Path(E.__file__).parent / "library" / "bow_saw_440.json")
    pp.choose_setup_tilts(st, [(0.0, 0.0)], st.stock)
    assert len(put) == 1 and isinstance(put[0][0], planner.CellBackend)   # the scoring backend carries the station's bodies


def test_the_tilt_chooser_scores_on_a_cell_with_the_station_clearances(tmp_path, monkeypatch):
    """Positioner fix 5 audit, item 6 (gap): choose_setup_tilts built its scoring cell with no body clearance; the planner
    sets Station.body_clearance on its backend before the cell scene. The scoring cell has the station's clearances when
    the scene is prepared and at every reach score, and a 200 mm positioner clearance never scores more poses reachable."""
    from lithocam import cellscene
    st = _stone_station(tmp_path, clearance=200.0)
    at_prepare, at_score = [], []
    real_prep, real_fails = cellscene.prepare, pp.setup_reach_fails
    monkeypatch.setattr(cellscene, "prepare", lambda be, s: at_prepare.append(dict(be.cell.body_clearance)) or real_prep(be, s))
    monkeypatch.setattr(pp, "setup_reach_fails", lambda be, s, T, t, e2: at_score.append(dict(be.cell.body_clearance))
                        or real_fails(be, s, T, t, e2))
    pp.choose_setup_tilts(st, [(0.0, 0.0)], st.stock)
    want = {("*", "positioner"): 200.0}
    assert at_prepare == [want] and at_score and all(c == want for c in at_score), (at_prepare, at_score[:2])
    tight = dict(pp.LAST["setup 0"]["candidates"])
    pp.choose_setup_tilts(_stone_station(tmp_path, clearance=None), [(0.0, 0.0)], st.stock)
    bare = dict(pp.LAST["setup 0"]["candidates"])
    assert all(tight[t] >= bare[t] for t in bare), (tight, bare)


def test_world_fixtures_and_the_table_stay_put_across_setup_tilts(tmp_path):
    """Audit fix 4, item 1 (weak): no test compared a world fixture or Station.table between two setup tilts. In the part
    backends of tilts 0 and 45 deg (as expand_per_setup builds them) both sit at the same world transform."""
    import dataclasses
    from lithocam import cellscene
    st = _stone_station(tmp_path)
    st.fixtures = [{"name": "post", "size_mm": [100, 100, 300], "origin": {"xyz": [900, 0, 150], "rpy": [0, 0, 0]}}]
    st.table = {"size_mm": [400, 400, 50], "origin": {"xyz": [0, 900, -500], "rpy": [0, 0, 0]}}
    poses = []
    for t in (0.0, 45.0):
        pk = {a: b for a, b in st.positioner.items() if a != "setup_tilts"}
        pk["tilt_deg"] = t
        st_k = dataclasses.replace(st, positioner=pk)
        eff = pp.effective_station(st_k)
        be = planner.make_backend(st_k, program.CELLS)
        cellscene.prepare(be, eff)
        s = be.cell.env.getState()
        poses.append({n: np.asarray(s.link_transforms[n].matrix()) for n in ("fixture_post", "table")})
    for n in ("fixture_post", "table"):
        assert np.allclose(poses[0][n], poses[1][n], atol=1e-9), (n, poses[0][n], poses[1][n])
