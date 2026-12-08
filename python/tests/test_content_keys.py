# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cache and reuse keys hold the BYTES of the blank STL and of the part, never their path, size or time (audit of
2026-12-06, reuse_sound_audit.md focus 5): a file rewritten in place under its name, with its size and time kept,
is another key in the roughing chain cache (statue_ops._rough_key), the stone model cache (stock_guard.model_of),
the roughing records (stock_guard.ROUGH_STATE through step_ref) and the reach stage of the store (program._rough_reach).
station_key is changed elsewhere (dev/enclosure-cone); its test here is marked until that merge."""
import dataclasses
import os

import numpy as np
import pytest

from lithocam.studio import program, reuse, statue_ops as SO, stock_guard as SG


def _rewrite_same_size_and_time(f, data: bytes) -> None:
    """Write other bytes of the same length and put the old times back (st_size and st_mtime_ns unchanged)."""
    st = os.stat(f)
    assert len(data) == st.st_size
    with open(f, "wb") as fh:
        fh.write(data)
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    st2 = os.stat(f)
    assert (st2.st_size, st2.st_mtime_ns) == (st.st_size, st.st_mtime_ns)


@pytest.fixture
def blank(tmp_path):
    f = tmp_path / "blank.stl"
    f.write_bytes(b"solid a\n" + b"x" * 200 + b"\nendsolid a\n")
    return f


def test_file_sha256_is_the_bytes(blank):
    a = SO.file_sha256(str(blank))
    _rewrite_same_size_and_time(blank, b"solid b\n" + b"y" * 200 + b"\nendsolid b\n")
    assert SO.file_sha256(str(blank)) != a
    assert SO.file_sha256("") == "" and SO.file_sha256(str(blank) + ".missing") == "unreadable"
    assert SO.blank_sha256(str(blank)) == SO.file_sha256(str(blank)) and SO.blank_sha256("") == ""


@dataclasses.dataclass
class _Cutter:
    r: float = 5.0


class _Tool:
    id, diameter = "T", 10.0


def test_the_rough_chain_key_holds_the_blank_bytes(blank):
    def key():
        return SO._rough_key("mk", _Tool(), _Cutter(), {"x": 1.0}, [], 5.0, 8.0, 1.0, 0.0, "s", 100.0, 0.0, 15.0,
                             0.0, 0.0, str(blank))
    k0 = key()
    assert key() == k0
    _rewrite_same_size_and_time(blank, b"solid b\n" + b"y" * 200 + b"\nendsolid b\n")
    assert key() != k0


class _Stock:
    sdf = np.full((6, 6, 6), 20.0, np.float32)
    origin, cell, band = np.zeros(3), 5.0, 3.0


def _model_of_setup(monkeypatch, built):
    """model_of with its builders stubbed (the key is what is tested): each build appends to `built`."""
    monkeypatch.setattr(SG, "_MODELS", {})
    monkeypatch.setattr(SG, "_tools_of", lambda station: {"T": _Tool()})
    monkeypatch.setattr(SO, "_rough_chain", lambda *a, **k: {"stock": _Stock(), "results": []})
    monkeypatch.setattr(SO, "_mesh", lambda tris: ("mk", None))
    monkeypatch.setattr(SG, "_blank_mesh", lambda b, s: None)

    class _M:
        def __init__(self, *a, **k):
            built.append(1)
    monkeypatch.setattr(SG, "StockModel", _M)


def test_the_stone_model_cache_holds_the_part_and_blank_bytes(monkeypatch, blank):
    built = []
    _model_of_setup(monkeypatch, built)
    chain = {"tool": "T", "setups": "0,0", "stepdown": 5.0, "stepover": 8.0, "allowance": 1.0, "cell": 0.0,
             "spindle": "s", "table_radius": 100.0, "table_height": 0.0, "clearance": 15.0, "stock_cell": 0.0,
             "facing_deg": 0.0, "blank": str(blank)}
    ref = {"rough": chain, "setups": 1, "steps": [], "rough_state": {}}
    station = program.Station()
    tris = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
                     [[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 1.0, 1.0]]])
    m0 = SG.model_of(ref, station, tris)
    assert SG.model_of(ref, station, tris) is m0 and len(built) == 1
    # a symmetric part edit: the same triangle count and coordinate sum (the old key: len, sum) is another model
    t2 = tris.copy()
    t2[0, 1, 0], t2[0, 2, 1] = 2.0, 1.0
    assert len(t2) == len(tris) and float(t2.sum()) == float(tris.sum())
    assert SG.model_of(ref, station, t2) is not m0 and len(built) == 2
    # the blank rewritten in place with its size and time kept
    _rewrite_same_size_and_time(blank, b"solid b\n" + b"y" * 200 + b"\nendsolid b\n")
    assert SG.model_of(ref, station, tris) is not m0 and len(built) == 3


def _rough_program(blank):
    rough = program.Step(SG.ROUGH_KIND, {"setups": "0,0", "index": 0, "blank": str(blank)})
    return program.Program("Rough", [rough, program.Step("statue_finish5", {})])


def test_a_roughing_record_stands_for_todays_blank_and_part_bytes(monkeypatch, blank, tmp_path):
    monkeypatch.setattr(SG, "ROUGH_STATE", {})
    part = tmp_path / "part.stl"
    part.write_bytes(b"solid p\n" + b"p" * 100 + b"\nendsolid p\n")
    station = program.Station()
    station.part_path = str(part)
    prog = _rough_program(blank)
    station.programs = [prog]
    rec = SG.record_rough(prog, station, 0, 0)
    assert rec["blank_sha"] == SO.file_sha256(str(blank)) and rec["part_sha"] == SO.file_sha256(str(part))
    ref = SG.step_ref(station, prog, 1, "statue_finish5")
    assert list(ref["rough_state"]) == ["Rough"] and SG.rough_refusal(ref) is None
    _rewrite_same_size_and_time(blank, b"solid b\n" + b"y" * 200 + b"\nendsolid b\n")
    ref = SG.step_ref(station, prog, 1, "statue_finish5")
    assert ref["rough_state"] == {} and SG.rough_refusal(ref)[0] == "rough_not_checked"
    SG.record_rough(prog, station, 0, 0)                                  # planned again: matches
    assert SG.rough_refusal(SG.step_ref(station, prog, 1, "statue_finish5")) is None
    _rewrite_same_size_and_time(part, b"solid q\n" + b"q" * 100 + b"\nendsolid q\n")
    assert SG.rough_refusal(SG.step_ref(station, prog, 1, "statue_finish5"))[0] == "rough_not_checked"
    # a record without a blank hash (a result file from before, or by hand) stands only for a chain without a blank
    old = dict(SG.record_rough(prog, station, 0, 0))
    old.pop("blank_sha")
    SG.ROUGH_STATE["Rough"] = old
    assert SG.rough_refusal(SG.step_ref(station, prog, 1, "statue_finish5"))[0] == "rough_not_checked"
    # ... and one without a part hash only for a station without a part file or stack (fails closed)
    old = dict(SG.record_rough(prog, station, 0, 0))
    old.pop("part_sha")
    SG.ROUGH_STATE["Rough"] = old
    assert SG.rough_refusal(SG.step_ref(station, prog, 1, "statue_finish5"))[0] == "rough_not_checked"


def test_a_roughing_record_stands_for_the_part_the_plan_reads(monkeypatch, tmp_path):
    """The part in memory (program._expand passes it to record_rough and step_ref): other triangles under the same
    station are another part. A model-stack part (no part file) is known by its stack and its source file's bytes."""
    monkeypatch.setattr(SG, "ROUGH_STATE", {})
    station = program.Station()
    prog = _rough_program("")
    station.programs = [prog]
    tris = np.arange(18.0).reshape(2, 3, 3)
    SG.record_rough(prog, station, 0, 0, part=tris)
    assert SG.rough_refusal(SG.step_ref(station, prog, 1, "statue_finish5", tris.copy())) is None
    other = tris.copy()
    other[0, 0, 0] += 1e-9
    assert SG.rough_refusal(SG.step_ref(station, prog, 1, "statue_finish5", other))[0] == "rough_not_checked"
    src = tmp_path / "source.stl"
    src.write_bytes(b"solid s\n" + b"s" * 64 + b"\nendsolid s\n")
    station.part_model = {"source": {"kind": "file", "params": {"path": str(src)}}, "modifiers": []}
    s0 = SG._station_part_sha(station)
    assert s0
    _rewrite_same_size_and_time(src, b"solid t\n" + b"t" * 64 + b"\nendsolid t\n")
    assert SG._station_part_sha(station) != s0
    SG.record_rough(prog, station, 0, 0)
    assert SG.rough_refusal(SG.step_ref(station, prog, 1, "statue_finish5")) is None
    station.part_model = dict(station.part_model, modifiers=[{"kind": "scale", "params": {"f": 2}}])
    assert SG.rough_refusal(SG.step_ref(station, prog, 1, "statue_finish5"))[0] == "rough_not_checked"


def test_the_collision_pieces_hold_the_part_file_bytes(monkeypatch, blank):
    from lithocam import statue as S
    from lithocam.studio import cam, planner
    built = []
    monkeypatch.setattr(cam, "load_stl", lambda p: np.zeros((1, 3, 3)))
    monkeypatch.setattr(S, "weld", lambda t: (np.zeros((3, 3)), np.zeros((1, 3), np.int64)))
    monkeypatch.setattr(planner, "mesh_collision_pieces", lambda *a: built.append(1) or [len(built)])
    monkeypatch.setattr(planner, "_PIECES_MEMO", {})
    a = planner.part_collision_pieces(str(blank))
    assert planner.part_collision_pieces(str(blank)) is a and len(built) == 1
    _rewrite_same_size_and_time(blank, b"solid b\n" + b"y" * 200 + b"\nendsolid b\n")
    assert planner.part_collision_pieces(str(blank)) is not a and len(built) == 2


def test_the_reference_model_and_file_stamps_hold_the_bytes(monkeypatch, blank):
    built = []
    monkeypatch.setattr(SO.cam, "load_stl", lambda p: np.zeros((1, 3, 3)))
    monkeypatch.setattr(SO.S, "weld", lambda t: (np.zeros((3, 3)), np.zeros((1, 3), np.int64)))
    monkeypatch.setattr(SO.S, "make_model", lambda *a: built.append(1) or object())
    monkeypatch.setattr(SO, "_CACHE", {})
    k0, m0 = SO._reference_model(str(blank), [1.0, 0.0, 2.0, 50.0, 0.0])
    s0 = SO._file_stamp(str(blank))
    assert SO._reference_model(str(blank), [1.0, 0.0, 2.0, 50.0, 0.0])[1] is m0 and len(built) == 1
    _rewrite_same_size_and_time(blank, b"solid b\n" + b"y" * 200 + b"\nendsolid b\n")
    k1, m1 = SO._reference_model(str(blank), [1.0, 0.0, 2.0, 50.0, 0.0])
    assert k1 != k0 and m1 is not m0 and len(built) == 2
    assert SO._file_stamp(str(blank)) != s0 and SO._file_stamp("") == []


def test_the_scan_contour_caches_hold_the_scan_file_bytes(monkeypatch, blank):
    from lithocam import scancontour as SC
    from lithocam.studio import model_api as MA
    loads, sections = [], []

    class _ES:
        def __init__(self):
            self.stats, self.params = {}, {}
    monkeypatch.setattr(MA, "_scan_file", lambda self, c: (blank, False))
    monkeypatch.setattr(SC, "load_scan", lambda p, v: loads.append(1) or {"route": "mesh", "V": None, "F": None})
    monkeypatch.setattr(SC, "contours_mesh", lambda *a, **k: _ES())

    class _Session:
        station = program.Station()
    s = _Session()
    c = {"scan": "file", "normal": [0, 0, 1], "origin": [0, 0, 0], "voxel": 0.0}
    MA.contour_es(s, c)
    MA.contour_es(s, c)
    assert len(loads) == 1
    real = MA.contour_es
    monkeypatch.setattr(MA, "contour_es", lambda self, cc, VF=None: sections.append(1) or real(self, cc, VF))
    e0 = MA._es_for(s, {"contour": c})
    assert MA._es_for(s, {"contour": c}) is e0 and len(sections) == 1
    _rewrite_same_size_and_time(blank, b"solid b\n" + b"y" * 200 + b"\nendsolid b\n")
    assert MA._es_for(s, {"contour": c}) is not e0 and len(sections) == 2 and len(loads) == 2


def test_the_reach_stage_key_holds_the_blank_and_part_bytes(monkeypatch, blank):
    keys = []

    def stage(kind, key_fn, compute, muts=(), effects=()):
        keys.append(key_fn())
        return compute()
    monkeypatch.setattr(reuse, "stage", stage)
    monkeypatch.setattr(reuse, "stage_key", lambda kind, robot, backends, *parts, moves=None: reuse.digest(
        [kind, list(parts)]))
    monkeypatch.setattr(program, "_reach_filter", lambda *a: (a[2], None))

    class _Links:
        part = np.ones((2, 3, 3))
        errors = []
    p = {SO.ROUGH_STONE_KEY: True, "blank": str(blank), "index": 0}
    mv = [("feed", np.zeros(3), np.array([0.0, 0.0, 1.0]))]
    program._rough_reach(0, p, mv, np.eye(4), None, None, _Links(), [], None)
    program._rough_reach(0, p, mv, np.eye(4), None, None, _Links(), [], None)
    assert keys[0] == keys[1]
    _rewrite_same_size_and_time(blank, b"solid b\n" + b"y" * 200 + b"\nendsolid b\n")
    program._rough_reach(0, p, mv, np.eye(4), None, None, _Links(), [], None)
    assert keys[2] != keys[0]
    lk = _Links()
    lk.part = np.full((2, 3, 3), 2.0)
    program._rough_reach(0, p, mv, np.eye(4), None, None, lk, [], None)
    assert keys[3] != keys[2]


def test_the_station_key_holds_the_referenced_files_bytes(blank, tmp_path):
    part = tmp_path / "part.stl"
    part.write_bytes(b"solid p\n" + b"p" * 100 + b"\nendsolid p\n")
    station = program.Station()
    station.part_path = str(part)
    prog = _rough_program(blank)
    ruled, lib = tmp_path / "ruled.json", tmp_path / "tools.json"
    ruled.write_bytes(b'{"ruled": 1}')
    lib.write_bytes(b'{"tools": 1}')
    station.ruled_path, station.tool_library = str(ruled), str(lib)
    keys = [program.station_key(station, prog)]
    for f, data in ((part, b"solid q\n" + b"q" * 100 + b"\nendsolid q\n"),
                    (blank, b"solid b\n" + b"y" * 200 + b"\nendsolid b\n"),
                    (ruled, b'{"ruled": 2}'), (lib, b'{"tools": 2}')):
        _rewrite_same_size_and_time(f, data)
        keys.append(program.station_key(station, prog))
    assert len(set(keys)) == len(keys), keys            # every referenced file's bytes are in the key
