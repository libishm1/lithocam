# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Enclosure and cone fix round 5 (handoffs/enclosure_fix4_audit.md): the plan key is stable and follows every file
reference (relative, nested at any depth, in lists, a directory, the cell's default I/O file, a program step's file,
a changed default), a file edited while a plan is made never stamps its bytes on it, no digest cache, the worker
cell key, the result signature and the cell scene follow file bytes, mesh paths load relative to the station file,
the swept key holds each of its parts, and cones with a NaN or zero axis or no common direction are refused."""
import copy
import dataclasses
import json
import math
import os

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import cellscene, post  # noqa: E402
from lithocam.studio import enclosure, link_limits, livestock, parallel, program, upright  # noqa: E402
from lithocam.studio import post_validator as PV  # noqa: E402
from test_enclosure_fix4 import _cube_stl  # noqa: E402

HOME = np.asarray(program.HOME["ur10e"], float)
PROG = program.Program("P", [program.Step("movej", {"joints": [0, -90, 90, -90, -90, 0]})])


def _key(st, prog=PROG):
    return program.station_key(st, prog, True)


def test_the_key_is_stable_and_follows_every_file_reference(tmp_path):
    """N01 a directory, N03 a JSON file's relative entry (resolved in its folder: the key is stable), N04 a mesh
    three JSON files deep, N05 a path in a list, N06 cell_io "default", N07 a program step's file."""
    deep, listed, stepf = tmp_path / "deep.stl", tmp_path / "listed.stl", tmp_path / "step.csv"
    for f in (deep, listed):
        _cube_stl(f, 20.0)
    stepf.write_text("a,b\n1,2\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.json").write_text(json.dumps({"mesh": "../deep.stl"}))
    (tmp_path / "sub" / "b.json").write_text(json.dumps({"file": "c.json"}))
    (tmp_path / "ee.json").write_text(json.dumps({"bodies": [{"name": "b", "shape": "mesh", "file": "sub/b.json"}]}))
    st = program.Station(robot="ur10e", end_effector=str(tmp_path / "ee.json"),
                         link_planning={"extra": [str(listed)]})
    prog = program.Program("P", [program.Step("movej", {"joints": [0, -90, 90, -90, -90, 0], "file": str(stepf)})])
    k = _key(st, prog)
    assert _key(st, prog) == k and enclosure.verdict_digest(st) == enclosure.verdict_digest(st)
    assert not any(v.startswith("unreadable") for v in program.referenced_files(st, prog).values())
    for edit in (lambda: _cube_stl(deep, 30.0), lambda: _cube_stl(listed, 30.0),
                 lambda: stepf.write_text("a,b\n1,3\n")):
        k = _key(st, prog)
        edit()
        assert _key(st, prog) != k
    d = program.Station(robot="ur10e", part_path=str(tmp_path))
    assert program.file_sha256(tmp_path).startswith("unreadable:") and _key(d) != _key(d)
    # a device is not a file (reading one gives empty or endless bytes): unreadable
    assert program.file_sha256("NUL" if os.name == "nt" else "/dev/null").startswith("unreadable:")
    io = program.CELLS / "ur10e_io.json"
    if not io.is_file():
        pytest.skip("no shipped ur10e_io.json")
    files = program.referenced_files(program.Station(robot="ur10e", cell_io="default"))
    assert files == {"cell_io=" + str(io): program.file_sha256(io)}


def test_a_changed_default_changes_the_key(monkeypatch):
    """N08: a field absent from a station file takes the default of the code that loads it; a changed default is in
    the key (the defaults' digest)."""
    k_old = _key(program.Station())

    @dataclasses.dataclass
    class Later(program.Station):
        rapid_speed: float = 50.0
    monkeypatch.setattr(program, "Station", Later)
    assert _key(Later()) != k_old


def test_a_large_file_rewritten_with_the_same_size_and_time_changes_its_digest(tmp_path):
    f = tmp_path / "big.stl"
    f.write_bytes(b"a" * 1_100_000)
    st = os.stat(f)
    h1 = program.file_sha256(f)
    f.write_bytes(b"b" * 1_100_000)
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert os.stat(f).st_mtime_ns == st.st_mtime_ns and program.file_sha256(f) != h1


def test_station_load_resolves_fixture_and_body_meshes_relative_to_the_file(tmp_path):
    d = {"robot": "ur10e", "fixtures": [{"name": "clamp", "mesh": "clamp.stl"}],
         "enclosure": {"bodies": [{"name": "w", "type": "wall", "shape": "mesh", "mesh": "m/wall.stl", "scale": 1.0,
                                   "origin": {"xyz": [0, 0, 0], "rpy": [0, 0, 0]}, "clearance_mm": 5,
                                   "source": "EXAMPLE"}]}}
    p = tmp_path / "cell.lcs.json"
    p.write_text(json.dumps(d))
    st = program.Station.load(p)
    assert st.fixtures[0]["mesh"] == str((tmp_path / "clamp.stl").resolve())
    assert st.enclosure["bodies"][0]["mesh"] == str((tmp_path / "m" / "wall.stl").resolve())


def test_the_worker_key_the_result_signature_and_the_cell_scene_follow_file_bytes(tmp_path):
    clamp = tmp_path / "clamp.stl"
    _cube_stl(clamp, 20.0)
    st = program.Station(robot="ur10e", fixtures=[{"name": "clamp", "mesh": str(clamp), "scale": 1.0,
                                                   "origin": {"xyz": [-2000, 0, 0], "rpy": [0, 0, 0]}}])
    r = program.load_robot("ur10e")
    part = (np.zeros((1, 3, 3)), None)
    wk, sig = parallel._station_key(st, r, {}, part)[0], livestock.signature(st, PROG)
    assert parallel._station_key(st, r, {}, part)[0] == wk and livestock.signature(st, PROG) == sig
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    be = planner.make_backend(st, program.CELLS)
    cellscene.prepare(be, st)
    sk = be.cell._scene_key
    _cube_stl(clamp, 250.0)
    assert parallel._station_key(st, r, {}, part)[0] != wk and livestock.signature(st, PROG)[0] != sig[0]
    cellscene.prepare(be, st)
    assert be.cell._scene_key != sk                      # the edited mesh is loaded again


def test_a_file_edited_while_planning_is_never_posted(tmp_path, monkeypatch):
    """The audit's TOCTOU: the fixture STL is rewritten right after the cell loads it: the plan gets an error and a
    key that never matches (until 2026-12-07 the key took the new bytes and the old plan was posted)."""
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    clamp = tmp_path / "clamp.stl"
    _cube_stl(clamp, 20.0)
    st = program.Station(robot="ur10e", fixtures=[{"name": "clamp", "mesh": str(clamp), "scale": 1.0,
                                                   "origin": {"xyz": [-2000, 0, 0], "rpy": [0, 0, 0]}}])
    be = planner.make_backend(st, program.CELLS)
    be.set_tool_mode("spindle")
    real = cellscene.prepare

    def prepare_then_edit(backend, station):
        out = real(backend, station)
        _cube_stl(clamp, 250.0)
        return out
    monkeypatch.setattr(cellscene, "prepare", prepare_then_edit)
    q1 = HOME.copy()
    q1[0] += 0.2
    prog = program.Program("M", [program.Step("movej", {"joints": np.degrees(HOME).tolist()}),
                                 program.Step("movej", {"joints": np.degrees(q1).tolist()})])
    ex = program.expand(st, program.load_robot("ur10e"), prog, {}, None, q0=HOME, backend=be)
    assert ex.has_errors and any("changed while this plan was made" in e for e in ex.errors)
    assert ex.key != _key(st, prog) and ex.key.startswith("changed while planning:")


def test_each_part_of_the_swept_key_changes_it():
    """N10, N11: the previous row's table angle and yaw, the row's yaw and its TCP each change the key alone."""
    st = program.Station(robot="ur10e")
    r = program.load_robot("ur10e")
    q1 = HOME.copy()
    q1[0] += 0.2
    recs = [post.Rec("tool", {"id": "T", "tcp": np.eye(4).tolist()}), post.Rec("movej", {"q": HOME.tolist()}),
            post.Rec("movej", {"q": q1.tolist()})]
    rows, _ = PV.walk(st, recs, r)
    n = len(rows) - 1
    k0 = PV.encl_key(rows, n, "s")
    for who, field, value in (("prev", "table_deg", 90.0), ("prev", "yaw", 1.0), ("row", "yaw", 1.0),
                              ("row", "tcp", None)):
        rr = copy.deepcopy(rows)
        tgt = rr[rr[n]["prev"]] if who == "prev" else rr[n]
        if field == "tcp":
            T = np.eye(4)
            T[2, 3] = 0.3
            tgt["tcp"] = T
        else:
            tgt[field] = value
        assert PV.encl_key(rr, n, "s") != k0, (who, field)


def _cone(ax, lim, name="c", src="cell cone"):
    a = np.asarray(ax, float)
    return upright.Cone(tuple(float(x) for x in a / np.linalg.norm(a)), float(lim), name, src)


def test_nan_zero_axis_and_bad_limits_are_refused_and_not_cached():
    n0 = len(upright._COMMON)
    for c in (upright.Cone((float("nan"), 0.0, -1.0), 30.0, "nan", "cell cone"),
              upright.Cone((0.0, 0.0, 0.0), 30.0, "zero", "cell cone"),
              upright.Cone((0.0, 0.0, -1.0), float("nan"), "nan limit", "cell cone"),
              upright.Cone((0.0, 0.0, -1.0), 0.0, "zero limit", "cell cone")):
        for cones in ((c,), (upright.RULE, c)):
            d, why = upright.common_direction(cones)
            assert d is None and c.name in why, (cones, d, why)
            with pytest.raises(upright.NoCommonDirection):
                upright.home_direction(cones)
    assert len(upright._COMMON) == n0
    assert not upright._inside((upright.RULE,), np.array([np.nan, 0.0, -1.0]))
    assert not upright._inside((_cone([0, 0, -1], 30.0),), np.array([np.nan, 0.0, -1.0]))     # np.clip keeps NaN


def test_the_validator_refuses_disjoint_cones():
    t = math.radians(40.0)
    st = program.Station(robot="ur10e", tool_direction={
        "cone": {"name": "E", "axis": [math.sin(t), 0, -math.cos(t)], "half_angle_deg": 10.0, "source": "measured"},
        "controller": {"maker": "UR", "function": "TD", "axis": [-math.sin(t), 0, -math.cos(t)],
                       "half_angle_deg": 15.0, "margin_deg": 5.0, "source": "controller screen"}})
    recs = [post.Rec("start", {"name": "x"}), post.Rec("movej", {"q": HOME.tolist()})]
    v = PV.validate(st, recs, program.load_robot("ur10e"), require_swept=False)
    assert v is not None and "no direction in common" in v[0], v


def test_a_thin_overlap_needs_the_refinement():
    """N17: two cones whose overlap (0.2 deg wide) holds no search point: found by the pattern search."""
    P = upright.fibonacci_sphere(upright.SEARCH_N)
    for k in range(40):
        a = math.radians(5.0 + 0.37 * k)
        Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        b = math.radians(50.0)                  # the overlap 50 deg from down: down lies in neither cone
        Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
        t = math.radians(9.9)
        c1 = _cone(Rz @ Ry @ [0, math.sin(t), -math.cos(t)], 10.0, "c1")
        c2 = _cone(Rz @ Ry @ [0, -math.sin(t), -math.cos(t)], 10.0, "c2")
        if float(upright._slack((c1, c2), P).max()) < 0.0:
            break
    else:
        pytest.skip("every rotation put a search point in the overlap")
    assert not any(upright._inside((c1, c2), x) for x in (np.asarray(c1.axis), np.asarray(c2.axis), [0, 0, -1.0]))
    d = upright.home_direction((c1, c2))
    for c in (c1, c2):
        assert math.degrees(math.acos(min(1.0, float(d @ np.asarray(c.axis))))) <= c.limit_deg


def test_a_cone_clipped_by_the_horizon_keeps_its_axis():
    """N18: a cone tipped 80 deg with a 20 deg limit under the rule: its axis is inside every cone and is the home
    direction (the search alone would return the point farthest inside, lower than the axis)."""
    t = math.radians(80.0)
    c = _cone([math.sin(t), 0, -math.cos(t)], 20.0, "tipped")
    assert np.allclose(upright.home_direction((upright.RULE, c)), c.axis)


def test_the_routes_fall_back_to_down_under_disjoint_cones():
    """N19, N20: link_limits._down_j5 and upright.route_poses do not raise under disjoint cones (the plan is refused by
    orientation_limits): they turn the tool straight down."""
    t = math.radians(40.0)
    dis = (_cone([math.sin(t), 0, -math.cos(t)], 10, "E"), _cone([-math.sin(t), 0, -math.cos(t)], 10, "W"))
    r = program.load_robot("ur10e")
    q1 = HOME.copy()
    q1[0] += 0.2
    with upright.using(dis):
        with upright.using((upright.RULE,)):
            want = link_limits._down_j5(r, HOME, None)
        assert link_limits._down_j5(r, HOME, None) == pytest.approx(want)
        A, B = upright.route_poses(r, HOME, q1, np.eye(4), 300.0, 20.0, turn_down=True)
    assert np.allclose(A[-1][:3, 2], [0, 0, -1], atol=1e-9) and np.allclose(B[0][:3, 2], [0, 0, -1], atol=1e-9)
