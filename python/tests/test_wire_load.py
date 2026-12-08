# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Station.wire_load (owner 2026-12-02): the load of a wire tool on the bow saw, read in mount() and in the wire
step's own tool record, posted as RAPID loaddata, KRL $LOAD and URScript set_payload with the read-back passing;
absent = unknown as before; bad values refuse. And the tool mode at a change: mount() switches the collision bodies
to the mounted tool, the move to the change pose carries the old tool's."""
import json
import math

import pytest

np = pytest.importorskip("numpy")
from lithocam import post  # noqa: E402
from lithocam.studio import cog, program  # noqa: E402
from needs_core import needs_core  # noqa: E402
from cable_example import FIXTURE_NOTE, example_cable  # noqa: E402
from test_tool_change import DIALECT, TC, _expand, _program, _station, _tools  # noqa: E402

WL = {"tool": "WIRE7", "mass_kg": 64.3, "cog_mm": [-68.0, 0.0, 216.0], "note": "EXAMPLE test values"}


def test_wire_payload_values():
    assert cog.wire_payload(None, "WIRE7") == ({"mass": None}, None)
    assert cog.wire_payload(WL, "WIRE9") == ({"mass": None}, None)          # the load of another wire tool
    pl, err = cog.wire_payload(WL, "WIRE7")
    assert err is None and pl["mass"] == 64.3 and pl["cog"] == [-68.0, 0.0, 216.0] and pl["inertia"] is None
    assert pl["cog_case"] == "stated" and post.payload(pl) == (64.3, [-68.0, 0.0, 216.0], None)
    J = [[2.0, 0.1, 0.0], [0.1, 3.0, 0.0], [0.0, 0.0, 1.5]]
    pl, err = cog.wire_payload(dict(WL, inertia_kgm2=J), "WIRE7")
    assert err is None and pl["inertia"] == [2.0, 3.0, 1.5] and "not posted" in pl["inertia_text"]
    for bad in (dict(WL, mass_kg=0), dict(WL, mass_kg=-3.0), dict(WL, mass_kg=math.nan), dict(WL, mass_kg=math.inf),
                dict(WL, mass_kg="64"), dict(WL, mass_kg=True), {k: v for k, v in WL.items() if k != "mass_kg"}):
        pl, err = cog.wire_payload(bad, "WIRE7")
        assert pl == {"mass": None} and "mass_kg" in err and "positive finite" in err, bad
    for bad in (dict(WL, cog_mm=[0.0, 0.0]), dict(WL, cog_mm=[0.0, math.nan, 1.0]), dict(WL, cog_mm=None)):
        pl, err = cog.wire_payload(bad, "WIRE7")
        assert pl == {"mass": None} and "cog_mm" in err, bad
    for bad in (dict(WL, inertia_kgm2=[[1, 0, 0], [0, 1, 0]]), dict(WL, inertia_kgm2=[[1, 2, 0], [0, 1, 0], [0, 0, 1]]),
                dict(WL, inertia_kgm2=[[-1, 0, 0], [0, 1, 0], [0, 0, 1]])):
        assert "inertia_kgm2" in cog.wire_payload(bad, "WIRE7")[1], bad
    assert "unknown key" in cog.wire_payload(dict(WL, mass=1.0), "WIRE7")[1]
    assert "names no tool" in cog.wire_payload(dict(WL, tool=""), "WIRE7")[1]


def test_wire_payload_uses_the_one_real_number_check():
    """Wiresaw fixes 8, finding 2 (audit of round 7): wire_payload raised a raw OverflowError on 10**400, refused
    np.int64 and np.float32, and accepted diag([-1e-10, 1, 1]). It now uses realnum and load_diagram._bad_inertia,
    as the load check and the post do: a value is a load in all of them or in none."""
    from lithocam import load_diagram as LD
    for m in (64, 64.3, np.int64(64), np.float32(64.0)):                                       # controls
        pl, err = cog.wire_payload(dict(WL, mass_kg=m), "WIRE7")
        assert err is None and pl["mass"] == float(m), m
    pl, err = cog.wire_payload(dict(WL, cog_mm=np.array([-68.0, 0.0, 216.0])), "WIRE7")
    assert err is None and pl["cog"] == [-68.0, 0.0, 216.0]
    for m in (10 ** 400, -(10 ** 400), np.bool_(True), bytearray(b"64"), np.array(64.0), [64.0], complex(64, 0)):
        pl, err = cog.wire_payload(dict(WL, mass_kg=m), "WIRE7")                               # never a raw error
        assert pl == {"mass": None} and "mass_kg" in err, m
    for c in ([0, 0, 10 ** 400], [True, 0, 1], [0, 0, math.inf], ["1", 0, 1], [[0, 0, 1]], (0, 0, np.bool_(False))):
        pl, err = cog.wire_payload(dict(WL, cog_mm=c), "WIRE7")
        assert pl == {"mass": None} and "cog_mm" in err, c
    for J in (np.diag([-1e-10, 1.0, 1.0]).tolist(), [[10 ** 400, 0, 0], [0, 1, 0], [0, 0, 1]],
              [[True, 0, 0], [0, 1, 0], [0, 0, 1]], [[1, 0, 0], [0, 1, 0], [0, 0, math.nan]],
              [1, 0, 0, 0, 1, 0, 0, 0, 1], "bad", np.diag([-1.0, 1.0, 1.0])):
        pl, err = cog.wire_payload(dict(WL, inertia_kgm2=J), "WIRE7")
        assert pl == {"mass": None} and "inertia_kgm2" in err, J
        assert LD._bad_inertia("J", J), J                                       # the load check refuses it too
    pl, err = cog.wire_payload(dict(WL, inertia_kgm2=np.diag([2.0, 3.0, 1.5])), "WIRE7")   # a (3, 3) array counts
    assert err is None and pl["inertia"] == [2.0, 3.0, 1.5]


def test_station_key_unchanged_when_unset():
    st = program.Station()
    k = program.station_key(st, st.programs[0])
    d = json.loads(st.to_json())
    d.pop("wire_load")
    st2 = program.Station.from_json(json.dumps(d))
    assert program.station_key(st2, st2.programs[0]) == k and st2.wire_load is None
    st2.wire_load = dict(WL)
    assert program.station_key(st2, st2.programs[0]) != k


@needs_core
def test_absent_wire_load_refuses_as_before():
    ex, _ = _expand(_station(), _program("ur10e", ("WIRE7", "R20")))
    miss = [i for i in ex.typed_issues if i.code == "TOOLCHANGE_MISSING_TOOL_DATA" and i.step == 0]
    assert miss and "bow saw" in miss[0].message
    w = next(r for r in ex.records if r.kind == "tool" and r.data["id"] == "WIRE7")
    assert post.payload(w.data)[0] is None
    with pytest.raises(ValueError, match="payload"):
        post.write([post.Rec("start", {"name": "t"}), w, post.Rec("end")], "rapid")


@needs_core
def test_bad_mass_refuses():
    st = _station()
    st.wire_load = dict(WL, mass_kg=-1.0)
    ex, _ = _expand(st, _program("ur10e", ("WIRE7", "R20")))
    bad = [i for i in ex.typed_issues if i.step == 0 and i.severity == "error"]
    assert bad and bad[0].code == "TOOLCHANGE_MISSING_TOOL_DATA" and "mass_kg" in bad[0].message
    st.tool_change = None                                            # no change: the step is not ready
    ex, _ = _expand(st, _program("ur10e", ("WIRE7",)))
    assert any(i.code == "STEP_NOT_READY" and "wire_load" in i.message for i in ex.typed_issues)


def _fixture_station(robot):
    """_station(robot) with TEST fixture cell data (home and spindle source entered so cell_setup 8456b61 allows
    machine posts; keeps test_tool_change._station untouched)."""
    st = example_cable(_station(robot))
    st.home = {"joints_deg": list(st.home["joints_deg"]), "note": FIXTURE_NOTE}
    st.spindle = dict(st.spindle, source=FIXTURE_NOTE)
    st.cell_io = "default"
    return st


@needs_core
@pytest.mark.parametrize("robot", ["ur10e", "kr120", "irb6700"])
def test_wire_load_posts_and_reads_back(robot):
    st = _fixture_station(robot)
    st.wire_load = dict(WL)
    prog = _program(robot, ("WIRE7", "R20"))
    ex, r = _expand(st, prog)
    assert not ex.errors, ex.errors
    recs = program.gate_records(st, ex, allow_no_collisions=True, prog=prog)     # the program is not in st.programs
    res = program.write_checked(st, r, recs, DIALECT[robot], allow_placeholder_cog=True)
    assert any("joint targets: PASS" in ln for ln in res.readback), res.readback
    t = res.text
    if robot == "ur10e":
        assert "set_payload(64.300, [-0.068000, 0.000000, 0.216000])" in t
    elif robot == "kr120":
        assert "$LOAD = {M 64.300, CM {X -68.000, Y 0.000, Z 216.000, A 0, B 0, C 0}" in t
    else:
        ln = next(x for x in t.splitlines() if "PERS tooldata t_WIRE7" in x)
        assert "[64.300, [-68.000, 0.000, 216.000], [1, 0, 0, 0]" in ln
    if robot != "ur10e":                          # the KRL and RAPID load notes (URScript posts set_payload only)
        assert "Station.wire_load states the bow saw load of tool WIRE7" in t


@needs_core
def test_an_overloaded_wire_load_is_refused_by_the_post_gate():
    """Wiresaw fixes 9, finding 1: a valid 105 kg bow load at Lz 500 mm (Station.wire_load) on the KR120 posted;
    the gate now checks the wire tool record against the load diagram. Control: the 64.3 kg load posts."""
    st = _fixture_station("kr120")
    st.wire_load = dict(WL, mass_kg=105.0, cog_mm=[200.0, 0.0, 500.0])
    prog = _program("kr120", ("WIRE7", "R20"))
    ex, _ = _expand(st, prog)
    assert not ex.errors, ex.errors
    with pytest.raises(program.PostRefused, match="load diagram") as e:
        program.gate_records(st, ex, allow_no_collisions=True, prog=prog)
    assert "tool WIRE7" in str(e.value) and "diagram limit 90.00 kg" in str(e.value)
    st.wire_load = dict(WL)
    ex, _ = _expand(st, prog)
    head = [r.data["text"] for r in program.gate_records(st, ex, allow_no_collisions=True, prog=prog)
            if r.kind == "comment"]
    assert any(t.startswith("load diagram: tool WIRE7: mass 64.30 kg") and t.endswith(": ok") for t in head), head


@needs_core
def test_wire_step_tool_record_reads_the_wire_load(tmp_path):
    rs = [{"p0": [float(x), -90.0, 60.0], "p1": [float(x), 90.0, 60.0], "normal": [0.0, 0.0, 1.0]}
          for x in range(-120, 121, 20)]
    path = tmp_path / "cut.json"
    path.write_text(json.dumps({"faces": [{"index": 0, "label": "wire", "rulings": rs}], "rules": {}, "scale": 1.0}))
    stock = {"xmin": -100.0, "xmax": 100.0, "ymin": -50.0, "ymax": 50.0, "zmin": 0.0, "zmax": 100.0}
    st = program.Station(robot="ur10e", work_xyz=[0.6, -0.2, -0.1], stock=stock, ruled_path=str(path),
                         material="marble", wire_load=dict(WL, tool="wire"),
                         programs=[program.Program("Wire", [program.Step("wire_ruled", {"faces": "all",
                                                                                         "feed": 120.0})])])
    ex = program.expand(st, program.load_robot("ur10e"), st.programs[0], {})
    w = [rr for rr in ex.records if rr.kind == "tool"]
    assert w and w[0].data["id"] == "wire" and post.payload(w[0].data)[:2] == (64.3, [-68.0, 0.0, 216.0])
    st.wire_load = dict(WL, tool="wire", cog_mm=[0.0, 1.0])
    ex = program.expand(st, program.load_robot("ur10e"), st.programs[0], {})
    assert any("cog_mm" in e for e in ex.errors)


@needs_core
def test_change_slice_plans_links_in_the_mounted_tools_mode():
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    st = _station("irb6700")
    st.wire_load = dict(WL)
    be = planner.make_backend(st, program.CELLS)
    assert be is not None and getattr(be, "_tool_mode", None) is None   # fresh: spindle and bow both enabled
    modes = []
    orig = be.set_tool_mode

    def spy(mode):
        modes.append(mode)
        orig(mode)
    be.set_tool_mode = spy
    home = np.degrees(program.HOME["irb6700"]).tolist()
    prog = program.Program("WIRESLICE", [program.Step("movej", {"joints": home}),
                                         program.Step("set_tool", {"tool": "WIRE7"}),
                                         program.Step("movej", {"joints": [0.0, 0.0, 0.0, 0.0, 30.0, 0.0]}),
                                         program.Step("set_tool", {"tool": "R20"}),
                                         program.Step("movej", {"joints": [0.0, 0.0, 0.0, 0.0, 30.0, 0.0]})])
    ex = program.expand(st, program.load_robot("irb6700"), prog, _tools(),
                        q0=np.asarray(program.HOME["irb6700"], float), backend=be)
    assert not any("wiresaw" in e for e in ex.errors), ex.errors
    assert not ex.errors, ex.errors
    # WIRE7 mounted: the bow; the move to the change pose: still the bow; R20 mounted: the spindle
    assert modes[:1] == ["wire"] and modes[-1] == "spindle" and "wire" in modes[:modes.index("spindle")]
    assert ex.stats["tool_changes"]["changes"] == 1
