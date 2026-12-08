# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Station.machine_until (owner 2026-12-02): a statue job may stop machining after roughing or finishing; every
program is still simulated, only the programs up to the named one are posted."""
import json
from pathlib import Path

import pytest

from cable_example import example_cable  # noqa: E402

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam.diagnostics import records as R  # noqa: E402
from lithocam.studio import api, program, result  # noqa: E402

NAMES = ("WireBlank", "Rough", "Finish", "Detail")


def _session():
    s = api.Session("ur10e", material="granite")
    s.set_work_frame([0.55, 0.15, 0.05])
    home = np.degrees(program.HOME["ur10e"]).tolist()
    s.add_target("approach", joints=home)
    for n in NAMES:
        # the tool in force before the motion (tool-upright round 9: a motion with no tool record with a TCP before
        # it is refused, fail closed)
        s.program(n).add("set_tool", tool="W7")
        s.program(n).add("movej", target="approach", speed=20.0)
    return example_cable(s)


def _post(s, name):
    return s.post(name, "urscript", allow_no_collisions=True, collisions=False)


def test_absent_field_posts_every_program():
    s = _session()
    assert s.station.machine_until is None
    for n in NAMES:
        r = s.simulate(n)
        assert r.ok and not [i for i in r.issues if i.code == "PROGRAM_SIMULATED_ONLY"]
        assert _post(s, n)
    assert s.hand_finishing_allowance()["volume_mm3"] == 0.0


def test_machine_until_rough_posts_two_and_simulates_the_rest():
    s = _session()
    s.station.machine_until = "Rough"
    for n in ("WireBlank", "Rough"):
        r = s.simulate(n)
        assert r.ok and not [i for i in r.issues if i.code == "PROGRAM_SIMULATED_ONLY"]
        assert _post(s, n)
    for n in ("Finish", "Detail"):
        r = s.simulate(n)
        assert r.ok                                   # simulated like any other: no error, records kept
        assert r.expansion.segments and r.expansion.records
        info = [i for i in r.issues if i.code == "PROGRAM_SIMULATED_ONLY"]
        assert len(info) == 1 and info[0].severity == "info"
        assert "simulated only, not posted (machine_until = Rough): left for hand finishing" in info[0].message
        assert any("simulated only, not posted (machine_until = Rough)" in m for m in r.expansion.messages)
        with pytest.raises(api.ApiError, match=r"simulated only, not posted \(machine_until = Rough\)"):
            _post(s, n)
        codes = [d["code"] for d in R.from_expansion(r.expansion)]
        assert "PROGRAM_SIMULATED_ONLY" in codes
        d = [d for d in R.from_expansion(r.expansion) if d["code"] == "PROGRAM_SIMULATED_ONLY"][0]
        assert d["severity"] == "info"


def test_result_file_marks_the_simulated_only_program(tmp_path):
    s = _session()
    s.station.machine_until = "WireBlank"
    path = s.save_result("Rough", tmp_path / "r.lcr.npz")
    ex = result.open_result(path, s.station, s._prog("Rough")).expansion
    assert "machine_until = WireBlank" in ex.simulated_only
    h = R.load_header(path)
    assert "simulated only" in h["simulated_only"]
    assert "PROGRAM_SIMULATED_ONLY" in [d["code"] for d in R.from_header(h)]
    s.save_result("WireBlank", tmp_path / "w.lcr.npz")
    assert R.load_header(tmp_path / "w.lcr.npz")["simulated_only"] == ""


def test_unknown_program_name_refuses():
    s = _session()
    s.station.machine_until = "Polish"
    r = s.simulate("Rough")
    assert not r.ok
    bad = [i for i in r.issues if i.code == "MACHINE_UNTIL_UNKNOWN"]
    assert len(bad) == 1 and bad[0].severity == "error"
    assert "'Polish' is not a program of this station" in bad[0].message and "WireBlank" in bad[0].message
    with pytest.raises(api.ApiError, match="not a program of this station"):
        _post(s, "Rough")
    with pytest.raises(api.ApiError, match="not a program of this station"):
        s.hand_finishing_allowance()


def test_field_round_trips_and_keeps_old_station_keys():
    s = _session()
    prog = s._prog("Rough")
    k0 = program.station_key(s.station, prog)
    s.station.machine_until = "Rough"
    assert program.station_key(s.station, prog) != k0          # a plan made for another setting is stale
    st2 = program.Station.from_json(s.station.to_json())
    assert st2.machine_until == "Rough"
    s.station.machine_until = None
    assert program.station_key(s.station, prog) == k0          # absent field: the key of before
    assert "machine_until" in json.loads(s.station.to_json())


def test_allowance_without_stock_says_so():
    s = _session()
    s.station.machine_until = "Rough"
    a = s.hand_finishing_allowance()
    assert a["simulated_only"] == ["Finish", "Detail"] and a["volume_mm3"] is None


HEADER = ("SIMULATION ONLY - NOT FOR MACHINING - machine_until = Rough; program {} was planned and simulated by "
          "lithocam but is not approved for the machine")


def _export(s, tmp_path, dialect):
    return s.export_simulation(tmp_path, dialect, collisions=False, allow_no_collisions=True)


@pytest.mark.parametrize("dialect,prefix,suffix", [("urscript", "#", ".script")])
def test_export_simulation_writes_only_later_programs(tmp_path, dialect, prefix, suffix):
    s = _session()
    s.station.machine_until = "Rough"
    files = _export(s, tmp_path, dialect)
    assert files and all("simulation_only" in f for f in files)
    names = sorted(Path(f).name for f in files)
    assert names == ["Detail_SIMONLY" + suffix, "Finish_SIMONLY" + suffix]
    for f in files:
        text = Path(f).read_text(encoding="utf-8")
        prog = Path(f).name.split("_SIMONLY")[0]
        assert text.startswith("{} {}\n".format(prefix, HEADER.format(prog)))
        assert "SIMONLY" in text
    # nothing outside simulation_only/
    assert [p.name for p in tmp_path.iterdir()] == ["simulation_only"]
    codes = [i.code for i in s.simulation_export_issues]
    # wiresaw fixes 11: the joint moves carry the mounted default spindle, whose mass is not entered: each program
    # now also has the ruling D10 warning (PROGRAM_EXPORT_WARNING, "payload not entered"), nothing else
    warn = [i for i in s.simulation_export_issues if i.code == "PROGRAM_EXPORT_WARNING"]
    assert [c for c in codes if c != "PROGRAM_EXPORT_WARNING"] == ["PROGRAM_EXPORTED_SIMULATION_ONLY"] * 2
    assert len(warn) >= 2 and all("payload not entered" in i.message and i.severity == "warning" for i in warn), warn
    assert all(i.severity == "info" for i in s.simulation_export_issues if i.code != "PROGRAM_EXPORT_WARNING")
    # the machine post still refuses them, and the machined programs still post
    for n in ("Finish", "Detail"):
        with pytest.raises(api.ApiError, match=r"simulated only, not posted \(machine_until = Rough\)"):
            _post(s, n)
    assert _post(s, "Rough")


def test_export_gate_refuses_a_machined_program():
    s = _session()
    s.station.machine_until = "Rough"
    ex = s.simulate("Rough").expansion
    with pytest.raises(program.PostRefused, match="not simulated only"):
        program.gate_records(s.station, ex, False, True, s._tool_map(), simulation_only=True)


def test_export_without_machine_until_writes_nothing(tmp_path):
    s = _session()
    assert _export(s, tmp_path, "urscript") == []
    assert list(tmp_path.iterdir()) == []


def test_export_readback_failure_writes_nothing(tmp_path, monkeypatch):
    s = _session()
    s.station.machine_until = "Rough"
    monkeypatch.setattr(api.post, "joint_targets", lambda text, d: [])
    with pytest.raises(api.ApiError, match="not exported"):
        _export(s, tmp_path, "urscript")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("robot,dialect,prefix,suffix", [("kr120", "krl", ";", ".src"), ("irb6700", "rapid", "!", ".mod")])
def test_export_simulation_krl_and_rapid_syntax(tmp_path, robot, dialect, prefix, suffix):
    s = api.Session(robot, material="granite")
    s.set_work_frame([0.55, 0.15, 0.05])
    if dialect == "krl":
        s.set_generation("KR C4")
    home = np.degrees(program.HOME[robot]).tolist()
    s.add_target("approach", joints=home)
    for n in NAMES:
        s.program(n).add("set_tool", tool="W7")       # the tool in force (tool-upright round 9)
        s.program(n).add("movej", target="approach", speed=20.0)
    example_cable(s)
    s.station.machine_until = "Rough"
    files = s.export_simulation(tmp_path, collisions=False, allow_no_collisions=True, allow_unknown_payload=True,
                                allow_placeholder_cog=True, allow_unsplit=True)
    assert files and all(Path(f).parent == tmp_path / "simulation_only" for f in files)
    progs = sorted(Path(f).name for f in files if "_p" not in Path(f).name)
    assert any(n == "Finish_SIMONLY" + suffix for n in progs) and any(n == "Detail_SIMONLY" + suffix for n in progs)
    for f in files:
        assert Path(f).read_text(encoding="utf-8").startswith(prefix + " SIMULATION ONLY - NOT FOR MACHINING - "
                                                                "machine_until = Rough; program ")
    assert [p.name for p in tmp_path.iterdir()] == ["simulation_only"]
    with pytest.raises(api.ApiError, match="simulated only"):
        s.post("Finish", dialect, collisions=False, allow_no_collisions=True, allow_unknown_payload=True,
               allow_placeholder_cog=True, allow_unsplit=True)
