# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The cutter's collision bodies (docs/COLLISION.md section 1): the shank above the flutes, holder and extension are
checked against everything; the cutting part only against the table, fixtures and robot; no length is invented.
And the prefilter switch: on by default, LITHOCAM_COLLISION_FIELD=0 or the station setting turns it off, and the
plan records which path produced it."""
import numpy as np
import pytest

from lithocam.studio import spindles
from needs_core import needs_core  # noqa: E402


class _T:
    """A tool record with the fields studio.spindles reads (the core Tool has the same names)."""

    def __init__(self, **kw):
        self.id, self.kind = kw.pop("id", "T1"), kw.pop("kind", "FlatEndMill")
        for k in ("diameter", "flute_length", "shank_diameter", "stickout", "holder_diameter", "holder_length",
                  "neck_diameter"):
            setattr(self, k, float(kw.pop(k, 0.0)))
        assert not kw


def test_shank_from_tool_table():
    b = spindles.collision_cutter(_T(diameter=12, flute_length=30, shank_diameter=12, stickout=45))
    assert b.rigid == [("shank", 12.0, 0.0, 15.0)]
    assert b.cutting == [("flutes", "cylinder", 12.0, 15.0, 30.0)]
    assert b.notes == []


def test_ball_end_has_a_ball_at_the_tip():
    b = spindles.collision_cutter(_T(kind="BallEndMill", diameter=6, flute_length=15, shank_diameter=6, stickout=35))
    assert b.rigid == [("shank", 6.0, 0.0, 20.0)]
    assert ("ball", "sphere", 6.0, 32.0, 0.0) in b.cutting
    assert ("flutes", "cylinder", 6.0, 20.0, 12.0) in b.cutting


@pytest.mark.parametrize("kw,word", [
    (dict(diameter=12, shank_diameter=12, stickout=45), "no flute length"),
    (dict(diameter=19.05, flute_length=38.1), "no stickout"),
    (dict(diameter=12, flute_length=30, stickout=45), "no shank diameter"),
])
def test_missing_data_no_shank_and_a_note(kw, word):
    b = spindles.collision_cutter(_T(**kw))
    assert not any(n == "shank" for n, *_ in b.rigid)
    assert any(word in n for n in b.notes)


def test_no_flute_length_stickout_is_cutting_part():
    b = spindles.collision_cutter(_T(diameter=12, shank_diameter=12, stickout=45))
    assert b.cutting == [("flutes", "cylinder", 12.0, 0.0, 45.0)]


def test_holder_and_extension():
    t = _T(diameter=8, flute_length=20, shank_diameter=8, stickout=40, holder_diameter=30, holder_length=25)
    b = spindles.collision_cutter(t, extension_mm=60.0, extension=[(20.0, 35.0), (16.0, 25.0)])
    assert ("extension", 20.0, 25.0, 35.0) in b.rigid and ("extension", 16.0, 0.0, 25.0) in b.rigid
    assert ("holder", 30.0, 35.0, 25.0) in b.rigid
    assert ("shank", 8.0, 60.0, 20.0) in b.rigid
    assert b.cutting == [("flutes", "cylinder", 8.0, 80.0, 20.0)]
    # a projection without diameters, or segments that do not add up: noted, not modelled
    b2 = spindles.collision_cutter(t, extension_mm=60.0)
    assert not any(n == "extension" for n, *_ in b2.rigid) and any("no diameters" in n for n in b2.notes)
    b3 = spindles.collision_cutter(t, extension_mm=50.0, extension=[(20.0, 35.0), (16.0, 25.0)])
    assert not any(n == "extension" for n, *_ in b3.rigid) and any("add up" in n for n in b3.notes)


def test_arbor_tools_get_no_cutter_bodies():
    b = spindles.collision_cutter(_T(kind="DiscSaw", diameter=350, stickout=40))
    assert not b.rigid and not b.cutting


def test_collet_frame_is_where_solids_put_the_cutter():
    for key in ("cm_pds", "kr120_saw_head", "hx3c"):
        sp = spindles.PRESETS[key]
        solids = sp.solids([("shank", 8.0, 0.0, 10.0)])
        F = [s for s in solids if s[0] == "shank"][0][3]
        assert np.allclose(F, sp.collet_frame())


# ----------------------------------------------------------------------------- Tesseract cell
P_MM = np.array([100.0, 60.0, 120.0])        # the tip, work frame


def _box_obj(path, lo, hi):
    V = [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    with open(path, "w", encoding="ascii") as f:
        f.write("o block\n" + "".join("v {} {} {}\n".format(*v) for v in V))
        f.write("f 1 2 3\nf 1 3 4\nf 1 4 5\nf 1 5 6\nf 1 6 7\nf 1 7 8\n")


def _cell(tmp_path, lo, hi, tool, prefilter=True):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner, program
    from lithocam.studio.core import lc
    if not hasattr(lc, "build_part_field"):
        pytest.skip("core without build_part_field")
    obj = str(tmp_path / "block.obj")
    _box_obj(obj, lo, hi)
    work = np.eye(4)
    work[:3, 3] = [0.55, -0.1, 0.0]
    sp = spindles.PRESETS["cm_pds"]
    be = planner.CellBackend("ur10e", program.CELLS, sp, obj, work, None, part_convex=True, prefilter=prefilter)
    be.set_tool_mode("spindle")
    T = program.down_pose(work, P_MM) @ np.linalg.inv(sp.tcp(spindles.stickout(tool)))
    sols = be.cell.ik(T)
    assert sols, "no IK for the test pose"
    return be, work, sols[0]


def _answers(be, q, monkeypatch):
    out = []
    for flag in ("1", "0"):
        monkeypatch.setenv("LITHOCAM_COLLISION_FIELD", flag)
        be.cell._mgr = None                  # a fresh manager per mode (the pose cache is per scene)
        out.append(bool(be.in_collision(q)))
    monkeypatch.setenv("LITHOCAM_COLLISION_FIELD", "1")
    return out


R12 = dict(diameter=12, flute_length=30, shank_diameter=12, stickout=45)


@needs_core
def test_shank_only_contact_is_refused(tmp_path, monkeypatch):
    # a block beside the shank: 1 mm into it, between 33 and 42 mm above the tip (flutes end at 30, nut at 45)
    lo = P_MM + [5.0, -10.0, 33.0]
    hi = P_MM + [30.0, 10.0, 42.0]
    tool = _T(**R12)
    be, work, q = _cell(tmp_path, lo, hi, tool)
    assert _answers(be, q, monkeypatch) == [False, False]          # without the shank body: free (the gap of D1)
    assert be.set_cutter(tool) == []
    assert _answers(be, q, monkeypatch) == [True, True]            # the shank touches: refused, prefilter on and off
    be.in_collision(q)                                             # field mode again: prepares the prefilter
    pf = be.cell._field(0.0)
    assert "cutter_body" in pf.links and "cutter_tip" not in pf.links
    st = be.cell._solver
    st.setState(be.cell.joint_names, np.asarray(q, float))
    assert not pf.proven(st.getState())                            # the field does not prove the shank clear


@needs_core
def test_cutting_tip_in_the_part_is_not_a_collision(tmp_path, monkeypatch):
    # the flutes 3 mm into the stone, the shank (30 mm above the tip) clear
    lo = P_MM + [-40.0, -40.0, -50.0]
    hi = P_MM + [40.0, 40.0, 3.0]
    tool = _T(**R12)
    be, work, q = _cell(tmp_path, lo, hi, tool)
    be.set_cutter(tool)
    assert _answers(be, q, monkeypatch) == [False, False]
    # the same block as a fixture (not the part): the cutting part must not touch it
    be2, _, _ = _cell(tmp_path, P_MM + [200.0, 200.0, -60.0], P_MM + [220.0, 220.0, -50.0], tool)
    be2.set_cutter(tool)
    c = (np.asarray(work)[:3, 3] + (lo + hi) / 2000.0)
    be2.cell.add_box_obstacle("fixture", tuple((hi - lo) / 1000.0), tuple(c))
    assert _answers(be2, q, monkeypatch) == [True, True]
    be2.set_cutter(None)
    assert _answers(be2, q, monkeypatch) == [False, False]         # before D1 the cutter was not geometry at all


@needs_core
def test_tool_without_flute_length_gets_no_shank(tmp_path, monkeypatch):
    lo = P_MM + [5.0, -10.0, 33.0]
    hi = P_MM + [30.0, 10.0, 42.0]
    tool = _T(diameter=12, shank_diameter=12, stickout=45)
    be, work, q = _cell(tmp_path, lo, hi, tool)
    notes = be.set_cutter(tool)
    assert any("no flute length" in n for n in notes)
    names = {str(n) for n in be.cell.env.getLinkNames()}
    assert "cutter_body" not in names and "cutter_tip" in names
    assert _answers(be, q, monkeypatch) == [False, False]          # the stickout counts as cutting part


@needs_core
def test_wire_mode_disables_the_cutter(tmp_path, monkeypatch):
    lo = P_MM + [5.0, -10.0, 33.0]
    hi = P_MM + [30.0, 10.0, 42.0]
    tool = _T(**R12)
    be, work, q = _cell(tmp_path, lo, hi, tool)
    be.set_cutter(tool)
    be.set_tool_mode("wire")
    assert not be.cell.env.getLinkCollisionEnabled("cutter_body")
    be.set_tool_mode("spindle")
    assert _answers(be, q, monkeypatch) == [True, True]


# ----------------------------------------------------------------------------- Part B: the prefilter switch
@needs_core
def test_prefilter_default_switch_and_record(tmp_path, monkeypatch):
    from lithocam.studio import api, planner, program
    tool = _T(**R12)
    be, work, q = _cell(tmp_path, P_MM + [200.0, 200.0, -60.0], P_MM + [220.0, 220.0, -50.0], tool)
    from lithocam import collfield
    monkeypatch.delenv("LITHOCAM_COLLISION_FIELD", raising=False)
    assert collfield.enabled()                                     # on by default
    assert be.cell.part_field is not None and "prefilter ON" in be.collision_path()
    monkeypatch.setenv("LITHOCAM_COLLISION_FIELD", "0")
    assert "LITHOCAM_COLLISION_FIELD=0" in be.collision_path()
    be.cell._mgr = None
    assert be.cell._field(0.0) is None                             # the old path
    monkeypatch.setenv("LITHOCAM_COLLISION_FIELD", "1")
    off, _, _ = _cell(tmp_path, P_MM + [200.0, 200.0, -60.0], P_MM + [220.0, 220.0, -50.0], tool, prefilter=False)
    assert off.cell.part_field is None and "station setting" in off.collision_path()
    # the station setting and the API
    s = api.Session(robot="ur10e")
    assert planner.prefilter_setting(s.station)
    s.set_collision_prefilter(False)
    assert s.station.collision_part == {"prefilter": False} and not planner.prefilter_setting(s.station)
    s.set_collision_prefilter(True)
    assert s.station.collision_part is None
    assert "prefilter" in api.station_schema()["properties"]["collision_part"]["properties"]
    # the program header and the result record name the path
    st = program.Station(robot="ur10e")
    prog = program.Program("P", [program.Step("movej", {"joints": [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]})])
    ex = program.expand(st, program.load_robot("ur10e"), prog, {}, None, backend=be)
    assert "prefilter ON" in ex.collision
    assert any(r.kind == "comment" and r.data.get("text", "").startswith("collision check:") for r in ex.records[:3])
    assert "prefilter ON" in api._result(ex).collision
