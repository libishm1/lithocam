# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Headless API: programs written from code only simulate and post like the studio's, and bad input is refused
with messages that name the valid choices."""
import math

import pytest

from cable_example import EXAMPLE_CABLE, example_cable  # noqa: E402,F401

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post  # noqa: E402
from lithocam.studio import api, program  # noqa: E402


def write_dome_stl(path, n=20, size=60.0, h=12.0):
    import struct
    xs = np.linspace(-size / 2, size / 2, n + 1)
    Z = lambda x, y: h * max(0.0, 1 - (x * x + y * y) / (size / 2) ** 2)   # noqa: E731
    tris = []
    for i in range(n):
        for j in range(n):
            a, b = (xs[i], xs[j], Z(xs[i], xs[j])), (xs[i + 1], xs[j], Z(xs[i + 1], xs[j]))
            c, d = (xs[i + 1], xs[j + 1], Z(xs[i + 1], xs[j + 1])), (xs[i], xs[j + 1], Z(xs[i], xs[j + 1]))
            tris += [(a, b, c), (a, c, d)]
    with open(path, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for t in tris:
            f.write(struct.pack("<12fH", 0, 0, 0, *[c for p in t for c in p], 0))


@pytest.mark.parametrize("robot", ["ur10e", "kr120"])
def test_program_from_code_simulates_posts_and_round_trips(tmp_path, robot):
    stl = tmp_path / "dome.stl"
    write_dome_stl(stl)
    s = api.Session(robot, material="granite")
    example_cable(s)        # EXAMPLE cable data (tests/cable_example.py)
    s.load_part(stl, stock_margin=3.0)
    s.set_work_frame([0.55, 0.15, 0.05] if robot == "ur10e" else [1.6, 0.0, 0.3])
    home = np.degrees(program.HOME[robot]).tolist()
    s.add_target("approach", joints=home)
    p = s.program("Main")
    p.add("set_tool", tool="W7")
    p.add("movej", target="approach", speed=20.0)
    p.add("raster", tool="W7", stepover=8.0, feed=600.0)
    p.add("movej", target="approach")
    r = s.simulate("Main")
    assert r.ok, r.summary() + "\n" + "\n".join(r.messages)
    native = program.ROBOTS[robot][2]
    for d in (native, "cl"):
        assert s.post("Main", d, collisions=False, allow_no_collisions=True).strip()
    other = "rapid"
    with pytest.raises(api.ApiError, match="another controller"):
        s.post("Main", other, collisions=False, allow_no_collisions=True)
    f = s.save(tmp_path / "st.lcs.json")
    s2 = api.Session.open(f)
    example_cable(s2)        # EXAMPLE cable data (tests/cable_example.py)
    assert s2.station.part_path and s2.part is not None       # relative part path resolves on open
    assert s2.simulate("Main").samples == r.samples
    assert post.write(s2.simulate("Main").expansion.records, "cl") == post.write(r.expansion.records, "cl")


def test_bad_input_names_the_valid_choices():
    s = api.Session("ur10e")
    p = s.program("Main")
    with pytest.raises(api.ApiError, match="Valid steps"):
        p.add("rasterize")
    with pytest.raises(api.ApiError, match="Did you mean: raster"):
        p.add("rast")
    with pytest.raises(api.ApiError, match="has no parameter 'step_over'.*stepover"):
        p.add("raster", tool="W7", step_over=3)
    with pytest.raises(api.ApiError, match="must be a number"):
        p.add("raster", tool="W7", stepover="3")
    with pytest.raises(api.ApiError, match="no target 'home'"):
        p.add("movej", target="home")
    with pytest.raises(api.ApiError, match="Valid robots"):
        api.Session("ur5")
    with pytest.raises(api.ApiError, match="outside the limits"):
        s.add_target("t", joints=[0, 0, 0, 0, 0, 999])
    with pytest.raises(api.ApiError, match="load a part first"):
        p.add("raster", tool="W7")
        s.simulate("Main")
    with pytest.raises(api.ApiError, match="no program"):
        s.simulate("Other")


def test_feed_error_blocks_posting(tmp_path):
    stl = tmp_path / "dome.stl"
    write_dome_stl(stl)
    s = api.Session("ur10e", material="granite")
    example_cable(s)        # EXAMPLE cable data (tests/cable_example.py)
    s.load_part(stl)
    s.set_work_frame([0.55, 0.15, 0.05])
    s.station.material = "no_such_material"           # no cutting data, the tool has no feed
    p = s.program("Main")
    p.add("raster", tool="W7", stepover=8.0)
    t = {x["id"]: x for x in s.tools()}["W7"]
    assert t["id"] == "W7"
    r = s.simulate("Main")
    if r.errors:
        with pytest.raises(api.ApiError, match="no feed"):
            s.post("Main", "urscript", collisions=False, allow_no_collisions=True)


def test_wire_cnc_export_from_a_station(tmp_path):
    from pathlib import Path
    from lithocam import wiresaw_cnc as wc
    root = Path(__file__).resolve().parents[2]
    s = api.Session.open(root / "examples" / "studio" / "wire_turntable_ur10e.lcs.json")
    res = api.export_wire_cnc(s, root / "examples" / "wiresaw_machines" / "generic_xyuv.json", tmp_path, feed=60.0)
    assert len([f for f in res["files"] if f.endswith(".nc")]) >= 4, res     # the four twisted faces
    mc = wc.MachineDef.load(root / "examples" / "wiresaw_machines" / "generic_xyuv.json")
    for f in res["files"]:
        if f.endswith(".nc"):
            assert wc.gcode_positions(Path(f).read_text(), mc)
    with pytest.raises(api.ApiError):
        api.export_wire_cnc(s, tmp_path / "missing.json", tmp_path, feed=60.0)


def test_a_wire_cnc_export_that_does_not_read_back_writes_no_file(tmp_path, monkeypatch):
    """Round 8: export_wire_cnc checked the G-code words only (check_program), not the read-back against the plan; a
    cut target moved to X999 after the writer was written as four runnable .nc files. Each face's program is read back
    against its plan (wiresaw_cnc.write_checked) and again from disk (progwrite); a moved target writes nothing."""
    import re
    from pathlib import Path
    from lithocam import wiresaw_cnc as wc
    root = Path(__file__).resolve().parents[2]
    s = api.Session.open(root / "examples" / "studio" / "wire_turntable_ur10e.lcs.json")
    mpath = root / "examples" / "wiresaw_machines" / "generic_xyuv.json"
    real = wc.gcode_files

    def moved(plan):
        texts = real(plan)
        line = next(ln for ln in texts[0].splitlines() if re.search(r"\bG0?1\b", ln) and re.search(r" X-?\d", ln))
        return [texts[0].replace(line, re.sub(r" X-?[\d.]+", " X999", line, count=1), 1)] + list(texts[1:])
    out = tmp_path / "wire"
    with monkeypatch.context() as mp:
        mp.setattr(wc, "gcode_files", moved)
        res = None
        try:
            res = api.export_wire_cnc(s, mpath, out, feed=60.0)
        except api.ApiError as e:
            assert "does not read back" in str(e), e
    # every face that planned is refused by its read-back (others are refused by their clamping, as without the fault)
    assert res is None or (res["files"] == [] and res["summary"] and
                           sum("does not read back" in r for r in res["refused"]) == len(res["summary"])), res
    assert not out.exists() or [p for p in out.iterdir() if p.suffix == ".nc"] == []
    from lithocam.studio import progwrite
    real_put = progwrite._put

    def flips(path, data):            # the disk holds other bytes than the writer gave: the read-back refuses
        return real_put(path, data.replace(b" X", b" X9", 1))
    with monkeypatch.context() as mp:
        mp.setattr(progwrite, "_put", flips)
        with pytest.raises(api.ApiError, match="not exported"):
            api.export_wire_cnc(s, mpath, out, feed=60.0)
    assert not out.exists() or [p for p in out.iterdir() if p.suffix == ".nc"] == []
    import inspect
    real_rb = wc.readback

    def disk_fails(plan, texts):      # the read-back of the bytes on disk (not the writer's) says FAIL
        if inspect.stack()[1].function != "write_checked":
            return False, ["FAIL disk TEST"]
        return real_rb(plan, texts)
    with monkeypatch.context() as mp:
        mp.setattr(wc, "readback", disk_fails)
        with pytest.raises(api.ApiError, match="not exported: .*FAIL disk TEST"):
            api.export_wire_cnc(s, mpath, out, feed=60.0)
    assert not out.exists() or [p for p in out.iterdir() if p.suffix == ".nc"] == []
    assert len([f for f in api.export_wire_cnc(s, mpath, out, feed=60.0)["files"] if f.endswith(".nc")]) >= 4


def _crash(exc):
    def f(*a, **k):
        raise exc
    return f


def test_exports_and_the_dry_run_save_through_the_writer_and_let_no_raw_exception_out(tmp_path, monkeypatch):
    """Audit 2026-12-06 round 5: export_wire_cnc wrote its .nc files directly (raw PermissionError on a read-only
    file), and raw exceptions escaped export_simulation and dry_run (N18: sim_dir.mkdir). Each is an ApiError with
    the reason, and a refused export changes no file."""
    import os
    import stat
    import sys
    from pathlib import Path
    from lithocam import post, wiresaw_cnc as wc
    from lithocam.studio import dryrun, program
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_machine_until import _session
    root = Path(__file__).resolve().parents[2]
    s = api.Session.open(root / "examples" / "studio" / "wire_turntable_ur10e.lcs.json")
    mpath = root / "examples" / "wiresaw_machines" / "generic_xyuv.json"
    out = tmp_path / "wire"
    res = api.export_wire_cnc(s, mpath, out, feed=60.0)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert sorted(before) == sorted(Path(f).name for f in res["files"]) and all(b.isascii() for b in before.values())
    last = Path(res["files"][-1])
    os.chmod(last, stat.S_IREAD)
    try:
        with pytest.raises(api.ApiError, match="not exported: .*{} is read-only".format(last.name)):
            api.export_wire_cnc(s, mpath, out, feed=60.0)
    finally:
        os.chmod(last, stat.S_IWRITE | stat.S_IREAD)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before          # all or none
    with monkeypatch.context() as mp:
        mp.setattr(wc, "gcode_files", _crash(IndexError("idx")))
        with pytest.raises(api.ApiError, match="not exported: .*IndexError: idx"):
            api.export_wire_cnc(s, mpath, out, feed=60.0)
    # export_simulation: the folder cannot be made, the read-back or the gate crashes
    m = _session()
    m.station.machine_until = "Rough"
    real_mkdir = Path.mkdir

    def mkdir(self, *a, **k):
        if self.name == "simulation_only":
            raise PermissionError(13, "denied by the test")
        return real_mkdir(self, *a, **k)
    for where, obj, k, f, why in (("mkdir", Path, "mkdir", mkdir, "denied by the test"),
                                  ("read-back", post, "joint_targets", _crash(IndexError("rb")), "IndexError: rb"),
                                  ("gate", program, "gate_records", _crash(ZeroDivisionError("zd")),
                                   "ZeroDivisionError: zd")):
        with monkeypatch.context() as mp:
            mp.setattr(obj, k, f)
            with pytest.raises(api.ApiError, match=why):
                m.export_simulation(tmp_path / where, "urscript", collisions=False, allow_no_collisions=True)
        assert not (tmp_path / where / "simulation_only").exists() or \
            list((tmp_path / where / "simulation_only").iterdir()) == []
    # dry_run: the package builder and the writer crash
    from cable_example import example_cable
    d = example_cable(api.Session("kr120"))
    with monkeypatch.context() as mp:
        mp.setattr(dryrun, "build", _crash(ZeroDivisionError("zd")))
        with pytest.raises(api.ApiError, match=r"dry run not built \(ZeroDivisionError: zd\)"):
            d.dry_run(path=tmp_path / "DRY.src")
    from lithocam.studio import pagebundle      # the package is one program folder (owner decision 2026-12-06)
    with monkeypatch.context() as mp:
        mp.setattr(pagebundle, "dry_run_bundle", _crash(KeyError("k")))
        with pytest.raises(api.ApiError, match=r"dry run not saved \(KeyError: 'k'\)"):
            d.dry_run(path=tmp_path / "DRY.src")
    assert not (tmp_path / "DRY.src").exists() and not (tmp_path / "DRY").exists()
    pkg = d.dry_run(path=tmp_path / "DRY.src")
    assert pkg.files and not (tmp_path / "DRY.src").exists()
    got = list((tmp_path / "DRY").iterdir())
    assert len(got) == len(pkg.files) and all(p.read_bytes().isascii() for p in got)


@pytest.mark.parametrize("name", ["Main\U0001F5FF", "Main\u200b", "pi\u00e8ce"])
def test_a_program_name_that_is_not_ascii_is_refused_never_rewritten(tmp_path, name):
    """Round 8: program.expand rewrote every character that is not a letter or a digit to '_' before the writer saw
    the name, so 'Main' with an emoji or a zero-width space posted as 'Main_'. The name is checked as given."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_machine_until import _session
    s = _session()
    # tool-upright round 9 (cb667c2): a station with a spindle preset needs a tool record with a TCP before motion
    s.program(name).add("set_tool", tool="W7")
    s.program(name).add("movej", target="approach", speed=20.0)
    with pytest.raises(api.ApiError, match="program name '{}' must be ASCII for URScript".format(name)):
        s.post(name, "urscript", path=tmp_path / "P.script", allow_no_collisions=True, collisions=False)
    assert list(tmp_path.iterdir()) == []


def test_catalogue_and_schema_are_complete():
    ids = [x["id"] for x in api.steps()]
    assert "raster" in ids and "movej" in ids and "wire_ruled" in ids
    sc = api.station_schema()
    assert set(sc["properties"]["programs"]["items"]["properties"]["steps"]["items"]["properties"]["kind"]["enum"]) \
        == set(ids)
    s = api.Session("kr120")
    s.add_target("a", joints=np.degrees(program.HOME["kr120"]).tolist())
    T = s.robot.tcp(np.asarray(program.HOME["kr120"]))
    T[2, 3] -= 0.1
    t = s.add_target("b", pose=T)
    assert math.isclose(np.asarray(t["pose"])[2, 3], T[2, 3], abs_tol=1e-9)
