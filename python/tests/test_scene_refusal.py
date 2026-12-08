# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Fail closed on a cell with set-up errors (owner decision 2026-12-06, audit of certs round 5): when
cellscene.prepare reports errors (a fixture 89 mm into the robot base), the cell gives no collision verdict and no
certificate. Before: in_collision_many(certify=True) answered [False] * 5 and issued certificates, the jog check
emitted a clear contact, workers certified clear masks and the expansion planned on. Every robot.Cell check now raises
cellscene.SceneError, and each caller stops or reports the errors."""
import numpy as np
import pytest

pytest.importorskip("tesseract_robotics")

from lithocam import cellscene, collfield, robot  # noqa: E402
from lithocam.studio import planner, program  # noqa: E402

HOME = np.array(program.HOME["kr120"], float)


def _bad_station():
    """kr120 with a 200 mm block 89 mm into its base_link (behind it, clear of the arm): prepare reports one error."""
    st = program.Station(robot="kr120")
    W = st.work_frame()
    st.fixtures = [{"name": "block", "size_mm": [200, 200, 200],
                    "origin": {"xyz": (-W[:3, 3] * 1000 + [-450.0, 0.0, -11.0]).tolist(), "rpy": [0, 0, 0]}}]
    return st


def _backend(st):
    be = planner.make_backend(st, program.CELLS)
    be.set_tool_mode("spindle")
    return be


def test_a_cell_with_setup_errors_gives_no_verdict():
    st = _bad_station()
    be = _backend(st)
    errs, _ = cellscene.prepare(be, st)
    assert len(errs) == 1 and "base_link" in errs[0] and be.cell.scene_errors == errs
    cell = be.cell
    Q = np.vstack([HOME + 0.01 * k for k in range(5)])
    collfield.COUNTS.clear()
    n0 = robot.COUNTS["collision_queries"]
    for call in (lambda: be.in_collision(HOME), lambda: be.in_collision_many(Q, certify=True),
                 lambda: be.in_collision_many(Q, certify=False), lambda: cell.in_collision_many(Q),
                 lambda: be.in_collision_swept(Q[0], Q[1]), lambda: cell.in_collision_swept_many(Q[:2], Q[1:3]),
                 lambda: cell.collision_free([HOME])):
        with pytest.raises(cellscene.SceneError, match="no collision verdict"):
            call()
    assert robot.COUNTS["collision_queries"] == n0 and collfield.COUNTS["certificates"] == 0
    # the error gone (the block moved off the base): the same cell answers again
    st.fixtures = []
    assert cellscene.prepare(be, st)[0] == [] and cell.scene_errors == []
    assert be.in_collision_many(Q).tolist() == [be.in_collision(q) for q in Q]


def test_a_failed_setup_leaves_the_cell_refused():
    """Round 6 audit: prepare ran stock_guard.apply_clearance outside its guard, so a body clearance it cannot read
    (ValueError) left scene_errors empty and the cell answered clear. Any failure of the set-up now refuses the cell;
    collision_free refuses too on a cell with no obstacles (it skipped every check there: M04), and so do empty
    batches (M02, M03)."""
    st = program.Station(robot="kr120", body_clearance={"no_such_body": 5.0})
    be = _backend(st)
    with pytest.raises(ValueError, match="unknown body class"):
        cellscene.prepare(be, st)
    cell = be.cell
    assert cell.scene_errors and "unknown body class" in cell.scene_errors[0] and not cell.obstacles
    for call in (lambda: be.in_collision(HOME), lambda: cell.collision_free([HOME]),
                 lambda: cell.in_collision_many(np.zeros((0, 6))),
                 lambda: cell.in_collision_swept_many(np.zeros((0, 6)), np.zeros((0, 6)))):
        with pytest.raises(cellscene.SceneError, match="unknown body class"):
            call()
    st.body_clearance = None
    assert cellscene.prepare(be, st)[0] == [] and cell.scene_errors == []
    assert len(cell.collision_free([HOME])) == 1 and len(cell.in_collision_many(np.zeros((0, 6)))) == 0


def test_warm_cells_and_empty_batches_refuse(tmp_path):
    """Round 6 audit (M02, M03, item 4): the batch gates were only seen on a cold cell. Here the cell, its contact
    managers and its part field are built and used first; then prepare reports an error: in_collision_many (certify on
    and off, an empty batch), in_collision_swept_many (an empty batch) and the field's own proofs (proofs_q,
    proven_clear, proven, proven_many, proven_swept, check_sequence; linkplan calls proven_swept directly) refuse."""
    from lithocam.studio.core import lc
    if not hasattr(lc, "build_part_field"):
        pytest.skip("core without build_part_field")
    obj = tmp_path / "box.obj"
    v = [[x, y, z] for x in (0, 200) for y in (0, 200) for z in (0, 40)]
    f = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]
    obj.write_text("o box\n" + "".join("v {} {} {}\n".format(*p) for p in v) +
                   "".join("f {} {} {} {}\n".format(*q) for q in f))
    st = program.Station(robot="kr120")
    be = planner.CellBackend("kr120", program.CELLS, st.spindle_model(), str(obj), st.work_frame(), None,
                             part_convex=True)
    be.set_tool_mode("spindle")
    cell = be.cell
    assert cellscene.prepare(be, st)[0] == []
    Q = np.vstack([HOME + 0.01 * k for k in range(5)])
    cell.in_collision_many(Q, certify=True)                       # warm: managers, field, certificates
    cell.in_collision_many(Q, certify=False)
    cell.in_collision_swept_many(Q[:2], Q[1:3])
    pf = cell.part_field
    assert pf is not None and pf.field is not None
    cell._solver.setState(cell.joint_names, HOME)
    s0 = cell._solver.getState()
    pf.proofs_q(Q)
    assert cellscene.prepare(be, _bad_station())[0]
    for call in (lambda: cell.in_collision_many(Q, certify=True), lambda: cell.in_collision_many(Q, certify=False),
                 lambda: cell.in_collision_many(np.zeros((0, 6))),
                 lambda: cell.in_collision_swept_many(np.zeros((0, 6)), np.zeros((0, 6))),
                 lambda: pf.proofs_q(Q), lambda: pf.proofs_q(Q, None, True), lambda: pf.proven_clear(s0),
                 lambda: pf.proven(s0), lambda: pf.proven_many([s0]), lambda: pf.proven_swept(s0, s0),
                 lambda: pf.check_sequence(Q, 0.0, np.zeros(len(Q), bool))):
        with pytest.raises(cellscene.SceneError, match="base_link"):
            call()


def test_checks_on_their_own_managers_refuse():
    """Round 6 audit item 4: paths that build their own Tesseract managers from the cell, not through Cell's checks,
    refuse too: linkplan's arm-only cast (_Checker._arm_swept, a turning table; it also calls the field's
    proven_swept) and stock_guard.cell_gaps (inf gaps read as clear)."""
    from types import SimpleNamespace
    from lithocam import linkplan
    from lithocam.studio import stock_guard
    for kind in ("static", "setup"):
        st = _bad_station() if kind == "static" else program.Station(robot="kr120")
        st.turntable = {"diameter": 0.8, "height": 0.04, "driven": "e1"}
        be = _backend(st)
        cell = be.cell
        if kind == "static":
            cell.in_collision(HOME, 0.0, [0.0])
            assert cellscene.prepare(be, st)[0]
            what = "base_link"
        else:                       # a warm cell (its managers built) whose next set-up fails: since round 9 the
            assert cellscene.prepare(be, st)[0] == []       # failure drops them, and these paths still refuse
            cell.in_collision(HOME, 0.0, [0.0])
            st.body_clearance = {"no_such_body": 5.0}
            with pytest.raises(ValueError):
                cellscene.prepare(be, st)
            assert cell._mgr is None
            what = "unknown body class"
        chk = SimpleNamespace(backend=be)
        with pytest.raises(cellscene.SceneError, match=what):
            linkplan._Checker._arm_swept(chk, HOME, HOME + 0.01, 0.0)
        with pytest.raises(cellscene.SceneError, match=what):
            stock_guard.cell_gaps(cell, HOME[None], [0.0])


def test_a_worker_placing_the_part_rechecks_a_fixture_riding_on_it(tmp_path):
    """Round 6 audit item 2, worker side: worker.tasks._scene places the part itself (ChangeJointOriginCommand, not
    place_part). Turned to pi, a clamp riding on the part lands in base_link: the worker's checks refuse."""
    import math
    import struct
    from lithocam.worker import tasks
    stl = tmp_path / "part.stl"
    h = 50.0
    v = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)])
    tris = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6),
            (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    with open(stl, "wb") as fh:
        fh.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for t in tris:
            fh.write(struct.pack("<12fH", 0, 0, 0, *v[t[0]], *v[t[1]], *v[t[2]], 0))
    st = program.Station(robot="kr120", work_xyz=[1.6, 0.0, 0.3], part_path=str(stl),
                         turntable={"diameter": 0.8, "height": 0.04, "driven": "operator"},
                         fixtures=[{"name": "clamp1", "size_mm": [200, 200, 200], "on_turntable": True,
                                    "origin": {"xyz": [1600.0, 0.0, -200.0], "rpy": [0, 0, 0]}}])
    c = tasks.Ctx.__new__(tasks.Ctx)
    c.key, c.station, c.backend, c.cell_errors, c.cell_s = "p" * 16, st, None, [], 0.0
    c.cell()
    W = st.work_frame()
    T = np.eye(4)
    T[:3, :3] = [[math.cos(math.pi), -math.sin(math.pi), 0.0], [math.sin(math.pi), math.cos(math.pi), 0.0],
                 [0.0, 0.0, 1.0]]
    T[:3, 3] = W[:3, 3]
    tasks.CTX.clear()
    tasks.CTX[c.key] = c
    try:
        with pytest.raises(cellscene.SceneError, match="fixture_clamp1"):
            tasks.check_many({"key": c.key}, {"Q": HOME[None], "placed": T.tolist(), "tool_mode": "spindle"})
        T0 = np.eye(4)
        T0[:3, 3] = W[:3, 3]
        m = tasks.check_many({"key": c.key}, {"Q": HOME[None], "placed": T0.tolist(), "tool_mode": "spindle"})
        assert m is not None
    finally:
        tasks.CTX.clear()


def test_a_worker_cell_whose_setup_raises_serves_no_job():
    """Round 6 audit (M11): Ctx.cell was only tried with static_check errors. A table kind prepare refuses
    (ValueError: an operator turntable fixture with no part) refuses every job too, the first call and the next."""
    from lithocam.worker import tasks
    st = program.Station(robot="kr120", turntable={"diameter": 0.8, "height": 0.04, "driven": "operator"},
                         fixtures=[{"name": "clamp1", "size_mm": [60, 60, 60], "on_turntable": True,
                                    "origin": {"xyz": [200.0, 0.0, 30.0], "rpy": [0, 0, 0]}}])
    c = tasks.Ctx.__new__(tasks.Ctx)
    c.key, c.station, c.backend, c.cell_errors, c.cell_s = "r" * 16, st, None, [], 0.0
    for _ in range(2):
        with pytest.raises(cellscene.SceneError, match="no part to turn with it"):
            c.cell()
    assert c.backend is not None and c.backend.cell.scene_errors


def test_an_expansion_on_a_cell_with_setup_errors_plans_nothing(monkeypatch):
    """program._expand put prepare's errors into ex.errors and planned on (certificates and ok segments issued). It
    now returns at once: the errors, no segment, no collision query."""
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")
    st = _bad_station()
    be = _backend(st)
    prog = program.Program("P", [program.Step("movej", {"joints": [0.0, -90.0, 90.0, 0.0, 28.6, 0.0]})])
    n0 = robot.COUNTS["collision_queries"]
    ex = program.expand(st, program.load_robot("kr120"), prog, {}, None, backend=be)
    assert any("base_link" in e for e in ex.errors), ex.errors
    assert ex.segments == [] and len(ex.joints()) == 0 and ex.collisions is True
    assert robot.COUNTS["collision_queries"] == n0
    # the same program on the cell without the error plans its move
    st.fixtures = []
    ex = program.expand(st, program.load_robot("kr120"), prog, {}, None, backend=be)
    assert not any("base_link" in e for e in ex.errors) and len(ex.joints()) > 0


def test_a_worker_cell_with_setup_errors_serves_no_job():
    """worker.tasks.Ctx.cell ran prepare and dropped its errors; check_many then certified clear masks."""
    from lithocam.worker import tasks
    c = tasks.Ctx.__new__(tasks.Ctx)
    c.key, c.station, c.backend, c.cell_errors, c.cell_s = "k" * 16, _bad_station(), None, [], 0.0
    for _ in range(2):                                  # the cell is built once and refuses every time
        with pytest.raises(cellscene.SceneError, match="base_link"):
            c.cell()
    assert c.backend is not None and c.cell_errors
    tasks.CTX.clear()
    tasks.CTX[c.key] = c
    try:
        with pytest.raises(cellscene.SceneError):
            tasks.check_many({"key": c.key}, {"Q": np.vstack([HOME, HOME])})
        with pytest.raises(cellscene.SceneError):
            tasks.check_swept_many({"key": c.key}, {"A": HOME[None], "B": HOME[None]})
    finally:
        tasks.CTX.clear()


def test_the_jog_check_refuses_a_cell_with_setup_errors():
    """studio.app JogChecker.check prepared the cell, dropped the errors and emitted contact False (clear)."""
    pytest.importorskip("PySide6")
    from lithocam.studio.app import JogChecker
    jc = JogChecker()
    got = []
    jc.result.connect(lambda seq, hit, text: got.append((seq, hit, text)))
    st = _bad_station()
    jc.check((1, "key1", st, HOME, 0.0, False))
    jc.check((2, "key1", None, HOME, 0.0, False))      # the same station again: still refused
    assert [g[:2] for g in got] == [(1, None), (2, None)], got
    assert all(g[2].startswith("jog collision check refused") and "base_link" in g[2] for g in got), got
    st2 = program.Station(robot="kr120")
    jc.check((3, "key2", st2, HOME, 0.0, False))
    assert got[-1][0] == 3 and got[-1][1] in (True, False), got[-1]


# ------------------------------------------------------------------ round 8: guards at the source (audit, round 7)
def _stl(path, lo, hi):
    """A binary STL box from lo to hi (mm, its own frame)."""
    import struct
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    tris = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6),
            (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    with open(path, "wb") as fh:
        fh.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for t in tris:
            fh.write(struct.pack("<12fH", 0, 0, 0, *v[t[0]], *v[t[1]], *v[t[2]], 0))
    return str(path)


def _warm_refused(tmp_path):
    """A warm cell (managers, part field and certificates built and used), then refused by prepare."""
    from lithocam.studio.core import lc
    if not hasattr(lc, "build_part_field"):
        pytest.skip("core without build_part_field")
    obj = tmp_path / "box.obj"
    v = [[x, y, z] for x in (0, 200) for y in (0, 200) for z in (0, 40)]
    f = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]
    obj.write_text("o box\n" + "".join("v {} {} {}\n".format(*p) for p in v) +
                   "".join("f {} {} {} {}\n".format(*q) for q in f))
    st = program.Station(robot="kr120")
    be = planner.CellBackend("kr120", program.CELLS, st.spindle_model(), str(obj), st.work_frame(), None,
                             part_convex=True)
    be.set_tool_mode("spindle")
    cell = be.cell
    assert cellscene.prepare(be, st)[0] == []
    Q = np.vstack([HOME + 0.01 * k for k in range(5)])
    cell.in_collision_many(Q, certify=True)
    cell._solver.setState(cell.joint_names, HOME)
    s0 = cell._solver.getState()
    pf = cell.part_field
    pf.cert_manager()
    pf.continuous()
    assert cellscene.prepare(be, _bad_station())[0]
    return be, cell, pf, s0, Q


def test_the_cell_hands_out_no_collision_resource_while_refused(tmp_path):
    """Round 7 audit: per-method guards kept leaking (contact_detail, CellChecker.distance, GpuClear, GpuSwept, the
    field's cert_manager, _pair_slack_mm, continuous). Design change: the cell guards its resources at the source.
    cell.env's discrete and continuous contact managers and the raw environment (tesseract_env) refuse while it has
    set-up errors; the GPU mirror refuses on its build and on every query; the field's managers and slack refuse.
    Every path that answered before raises cellscene.SceneError here (the caller guards stay as a second layer)."""
    from lithocam import linkplan
    from lithocam.gpu import clear as gpu_clear, swept as gpu_swept
    from lithocam.planning.checkers import CellChecker
    be, cell, pf, s0, Q = _warm_refused(tmp_path)
    for call in (cell.env.getDiscreteContactManager, cell.env.getContinuousContactManager, cell.tesseract_env,
                 lambda: linkplan._cell_detail(cell, HOME, None), lambda: CellChecker(cell).distance(HOME),
                 pf.cert_manager, pf.continuous, lambda: pf._pair_slack_mm(s0, 0.0),
                 lambda: gpu_clear.SceneMirror(cell, 0.0), lambda: gpu_clear.GpuClear(cell).clear_many(Q, None, 0.0),
                 lambda: gpu_clear.GpuClear(cell).verdicts(Q, None, 0.0),
                 lambda: gpu_clear.GpuClear(cell).self_check(s0, 0.0),
                 lambda: gpu_swept.GpuSwept(cell).certify_many(Q[:2], Q[1:3], 0.0, force=True)):
        with pytest.raises(cellscene.SceneError, match="base_link"):
            call()
    assert cellscene.prepare(be, program.Station(robot="kr120"))[0] == []
    assert cell.env.getDiscreteContactManager() is not None and cell.tesseract_env() is not None


@pytest.mark.parametrize("what", ["missing", "corrupt", "empty"])
def test_a_fixture_mesh_without_geometry_refuses_the_cell(tmp_path, what):
    """Round 7 audit: Tesseract reads a missing or corrupt STL as 0 meshes without an error, so the fixture became a
    link that collides with nothing, prepare reported nothing and the cell answered clear. Now an error: prepare
    raises and the cell refuses. The same for the part (make_backend raises)."""
    p = tmp_path / "fx.stl"
    if what == "corrupt":
        p.write_bytes(b"solid nothing here\x00\x01garbage" * 7)
    elif what == "empty":
        p.write_bytes(b"\0" * 80 + b"\0\0\0\0")
    st = program.Station(robot="kr120", fixtures=[{"name": "m", "mesh": str(p),
                                                   "origin": {"xyz": [0.0, 0.0, 0.0], "rpy": [0, 0, 0]}}])
    be = _backend(st)
    with pytest.raises(RuntimeError, match="no geometry"):
        cellscene.prepare(be, st)
    with pytest.raises(cellscene.SceneError, match="no geometry"):
        be.in_collision(HOME)
    st2 = program.Station(robot="kr120", part_path=str(p))
    with pytest.raises(RuntimeError, match="no collision geometry"):
        planner.make_backend(st2, program.CELLS)


def test_an_interrupted_prepare_leaves_the_cell_refused(monkeypatch):
    """Round 7 audit: prepare trapped Exception only; a KeyboardInterrupt half way through apply (old obstacles
    removed, the new ones not added) left a stripped cell with no errors answering clear. Any interruption now leaves
    it refused until a prepare completes, and while a prepare runs the cell hands out no verdict and no manager."""
    st = _bad_station()
    st.fixtures[0]["origin"]["xyz"][0] += 3000.0           # far from the base: a sound station
    be = _backend(st)
    cell = be.cell
    assert cellscene.prepare(be, st)[0] == []
    be.in_collision(HOME)                                  # warm
    st.fixtures[0]["size_mm"] = [210, 210, 210]            # a new scene: apply rebuilds it
    real_add = cellscene._add
    seen = []

    def interrupted(*a, **k):
        for call in (lambda: be.in_collision(HOME), cell.env.getDiscreteContactManager):
            try:
                call()
                seen.append("answered")
            except cellscene.SceneError as e:
                seen.append(str(e))
        raise KeyboardInterrupt()
    monkeypatch.setattr(cellscene, "_add", interrupted)
    with pytest.raises(KeyboardInterrupt):
        cellscene.prepare(be, st)
    assert len(seen) == 2 and all("in progress" in s for s in seen), seen
    assert "block" not in " ".join(cell.obstacles)          # stripped
    with pytest.raises(cellscene.SceneError, match="KeyboardInterrupt"):
        be.in_collision(HOME)
    with pytest.raises(cellscene.SceneError):
        cell.env.getDiscreteContactManager()
    monkeypatch.setattr(cellscene, "_add", real_add)
    assert cellscene.prepare(be, st)[0] == []
    be.in_collision(HOME)


def _turned_part_station(tmp_path, fixtures=None):
    """kr120, operator table at work (1.6, 0, 0.3) m, a part with no fixture: a 200 mm block 1.6 m out on the work x
    axis (an asymmetric part). At angle 0 it is far from the robot; turned to pi it stands in base_link."""
    stl = _stl(tmp_path / "part.stl", [1500.0, -100.0, -300.0], [1700.0, 100.0, -100.0])
    return program.Station(robot="kr120", work_xyz=[1.6, 0.0, 0.3], part_path=stl, fixtures=fixtures,
                           turntable={"diameter": 0.8, "height": 0.04, "driven": "operator"})


def test_a_part_turned_into_the_base_refuses(tmp_path):
    """Round 7 audit: recheck ran only for fixtures riding on the part, so an asymmetric part turned into base_link by
    place_part (or the worker's own placement) kept no error and answered clear. The part itself is checked again."""
    import math
    from lithocam.worker import tasks
    st = _turned_part_station(tmp_path)
    be = _backend(st)
    W = st.work_frame()
    assert cellscene.prepare(be, st)[0] == []
    be.place_part(W, math.pi)
    with pytest.raises(cellscene.SceneError, match="base_link.*part"):
        be.in_collision(HOME)
    be.place_part(W, 0.0)
    assert be.cell.scene_errors == []
    be.in_collision(HOME)
    c = tasks.Ctx.__new__(tasks.Ctx)
    c.key, c.station, c.backend, c.cell_errors, c.cell_s = "t" * 16, st, None, [], 0.0
    c.cell()
    T = np.eye(4)
    T[:3, :3] = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = W[:3, 3]
    tasks.CTX.clear()
    tasks.CTX[c.key] = c
    try:
        with pytest.raises(cellscene.SceneError, match="base_link.*part"):
            tasks.check_many({"key": c.key}, {"Q": HOME[None], "placed": T.tolist(), "tool_mode": "spindle"})
    finally:
        tasks.CTX.clear()


def test_setup_errors_survive_place_part_and_clear_on_recovery(tmp_path):
    """Round 7 audit (N02, N11, N12): a warm operator-table cell whose next prepare fails keeps that failure across
    place_part (recheck merges it); a later clean prepare clears it, and place_part brings no stale error back."""
    import math
    st = _turned_part_station(tmp_path)
    be = _backend(st)
    W = st.work_frame()
    assert cellscene.prepare(be, st)[0] == []
    be.in_collision(HOME)
    st.body_clearance = {"no_such_body": 5.0}
    with pytest.raises(ValueError, match="unknown body class"):
        cellscene.prepare(be, st)
    be.place_part(W, 0.5)
    with pytest.raises(cellscene.SceneError, match="unknown body class"):
        be.in_collision(HOME)
    st.body_clearance = None
    assert cellscene.prepare(be, st)[0] == []
    be.place_part(W, 0.25)
    assert be.cell.scene_errors == []
    be.in_collision(HOME)
    be.place_part(W, math.pi)
    assert be.cell.scene_errors and not any("unknown body class" in e for e in be.cell.scene_errors)


# ------------------------------------------------------------------ round 9: release gate (audit, round 8)
def _far_station():
    """_bad_station with its block 3 m away: a sound station whose fixture is named "block"."""
    st = _bad_station()
    st.fixtures[0]["origin"]["xyz"][0] += 3000.0
    return st


def _block_at(st, p_m, size_mm=300.0):
    """A fixture "block" of size_mm centred at p_m (robot base frame, m)."""
    o = np.linalg.inv(st.work_frame()) @ np.r_[np.asarray(p_m, float), 1.0]
    return {"name": "block", "size_mm": [size_mm] * 3, "origin": {"xyz": (o[:3] * 1000.0).tolist(), "rpy": [0, 0, 0]}}


@pytest.mark.parametrize("where", ["arm", "base"])
def test_a_recovery_prepare_rebuilds_a_partly_failed_scene(tmp_path, where):
    """Round 8 audit (S1): apply() took the old scene down and added part of the new one (a block on link_5 at HOME,
    or in base_link) before a later fixture failed, without dropping the scene key. A recovery prepare with the old
    station matched the stale key, skipped apply(), returned no errors and the cell kept the failed station's block:
    clear through the arm, or the base contact unreported. Any failed prepare now drops the scene key, the static
    check's key and the warm managers, so the next prepare builds the scene again."""
    good = _far_station()
    be = _backend(good)
    cell = be.cell
    assert cellscene.prepare(be, good)[0] == [] and not be.in_collision(HOME)
    if where == "arm":
        s = cell.env.getState(cell.joint_names, HOME)        # held: a temporary state's map is freed at once
        p = np.asarray(s.link_transforms["link_5"].matrix(), float)[:3, 3].copy()
        blk = _block_at(good, p)
    else:
        blk = _bad_station().fixtures[0]
    bad = program.Station(robot="kr120", fixtures=[blk, {"name": "zz", "mesh": str(tmp_path / "missing.stl"),
                                                         "origin": {"xyz": [0.0, 0.0, 0.0], "rpy": [0, 0, 0]}}])
    with pytest.raises(RuntimeError, match="no geometry"):
        cellscene.prepare(be, bad)
    assert "fixture_block" in cell.obstacles                 # the failed station's block stands in the cell
    with pytest.raises(cellscene.SceneError, match="no geometry"):
        be.in_collision(HOME)
    assert cellscene.prepare(be, good)[0] == [] and cell.scene_errors == []
    s = cell.env.getState()
    T = np.asarray(s.link_transforms["fixture_block"].matrix(), float).copy()
    W = good.work_frame()
    want = (W @ np.r_[np.asarray(good.fixtures[0]["origin"]["xyz"], float) / 1000.0, 1.0])[:3]
    assert np.allclose(T[:3, 3], want, atol=1e-9)            # the sound station's block, not the failed one's
    assert not be.in_collision(HOME) and cellscene.static_check(be) == []
    with pytest.raises(RuntimeError, match="no geometry"):
        cellscene.apply(be, bad)                          # apply on its own (no prepare around it) drops it too
    assert getattr(cell, "_scene_key", 0) is None and cell._mgr is None
    assert cellscene.prepare(be, good)[0] == [] and not be.in_collision(HOME)


def test_the_guarded_env_forwards_only_scene_reads_while_refused(tmp_path):
    """Round 8 audit (S2): _GuardedEnv forwarded every other name, so cell.env.clone() handed out a raw environment
    and live contact managers on a refused cell. While refused only scene reads and set-up commands are forwarded."""
    be, cell, pf, s0, Q = _warm_refused(tmp_path)
    for name in ("clone", "this", "getDiscreteContactManagerFactory", "no_such_name"):
        with pytest.raises(cellscene.SceneError, match="base_link"):
            getattr(cell.env, name)
    assert "part" in [str(n) for n in cell.env.getLinkNames()] and cell.env.getSceneGraph() is not None
    assert cellscene.prepare(be, program.Station(robot="kr120"))[0] == []
    c = cell.env.clone()
    assert c is not None and c.getDiscreteContactManager() is not None


@pytest.mark.parametrize("how", ["clearance", "carrier", "interrupt"])
def test_a_failed_prepare_drops_the_warm_managers(tmp_path, monkeypatch, how):
    """Round 8 audit (S2): a prepare failing in apply_clearance or carrier left cell._mgr warm, and the field's mgr
    (a plain attribute) answered on a refused cell. A failed prepare drops them; the field's managers refuse too."""
    be, cell, pf, s0, Q = _warm_refused(tmp_path)
    st = program.Station(robot="kr120")
    assert cellscene.prepare(be, st)[0] == []
    cell.in_collision_many(Q, certify=True)
    cell.in_collision_swept_many(Q[:2], Q[1:3])
    pf.cert_manager()
    pf.continuous()
    assert cell._mgr is not None and pf.mgr is not None
    if how == "clearance":
        st.body_clearance = {"no_such_body": 5.0}
    elif how == "carrier":
        def no_carrier(*a, **k):
            raise ValueError("on_turntable: this table kind is not known")
        monkeypatch.setattr(cellscene, "carrier", no_carrier)
    else:
        st.fixtures = [{"name": "f", "size_mm": [50, 50, 50], "origin": {"xyz": [3000.0, 0, 0], "rpy": [0, 0, 0]}}]

        def interrupted(*a, **k):
            raise KeyboardInterrupt()
        monkeypatch.setattr(cellscene, "_add", interrupted)
    with pytest.raises((ValueError, KeyboardInterrupt)):
        cellscene.prepare(be, st)
    assert cell._mgr is None and getattr(cell, "_cmgr", None) is None and getattr(cell, "_scene_key", 0) is None
    for name in ("mgr", "cmgr", "cmgr_cert"):
        with pytest.raises(cellscene.SceneError):
            getattr(pf, name)
    assert pf.__dict__.get("_m_mgr") is None and pf.__dict__.get("_m_cmgr_cert") is None and not pf.cache
    monkeypatch.undo()
    st.body_clearance, st.fixtures = None, []
    assert cellscene.prepare(be, st)[0] == []
    assert cell.in_collision_many(Q).tolist() == [be.in_collision(q) for q in Q]


def _flat_stl(path):
    """A binary STL whose vertices all lie on one line (no area)."""
    import struct
    with open(path, "wb") as fh:
        fh.write(b"\0" * 80 + struct.pack("<I", 2))
        for t in ((0, 1, 2), (1, 2, 3)):
            fh.write(struct.pack("<12fH", 0, 0, 0, *[c for k in t for c in (10.0 * k, 0.0, 0.0)], 0))
    return str(path)


@pytest.mark.parametrize("what", ["zero", "negative", "nan", "flat_mesh", "nan_mesh"])
def test_a_degenerate_fixture_refuses_the_cell(tmp_path, what):
    """Round 8 audit (S2): fixtures of size [0, 0, 0] or [-10, 100, 100] passed prepare as links that collide with
    nothing. Boxes must be finite and over 0, meshes finite with an area."""
    f = {"name": "d", "origin": {"xyz": [0.0, 0.0, 0.0], "rpy": [0, 0, 0]}}
    if what == "zero":
        f["size_mm"] = [0, 0, 0]
    elif what == "negative":
        f["size_mm"] = [-10, 100, 100]
    elif what == "nan":
        f["size_mm"] = [100, float("nan"), 100]
    elif what == "flat_mesh":
        f["mesh"] = _flat_stl(tmp_path / "flat.stl")
    else:
        f["mesh"] = _stl(tmp_path / "nan.stl", [0.0, 0.0, 0.0], [100.0, float("nan"), 100.0])
    st = program.Station(robot="kr120", fixtures=[f])
    be = _backend(st)
    with pytest.raises((ValueError, RuntimeError), match="finite|no area|not finite"):
        cellscene.prepare(be, st)
    with pytest.raises(cellscene.SceneError):
        be.in_collision(HOME)
    assert "fixture_d" not in be.cell.obstacles


def test_static_obstacles_and_part_files_are_checked(tmp_path):
    """Round 8 audit (S2): Cell._add_static checked the number of elements only, and a part file that is not an STL
    or .npz was dropped (a cell with no part). Both refuse now."""
    from tesseract_robotics.tesseract_geometry import Box
    cell = robot.Cell("kr120")
    for geoms in ([Box(0.0, 0.1, 0.1)], [Box(0.1, -0.1, 0.1)]):
        with pytest.raises(RuntimeError, match="not finite and over 0"):
            cell._add_static("bad", geoms)
    for p in (_flat_stl(tmp_path / "flat.stl"), _stl(tmp_path / "nan.stl", [0, 0, 0], [100, float("nan"), 100])):
        with pytest.raises(RuntimeError, match="unsound collision geometry"):
            cell.add_mesh_obstacle("bad", p)
    assert "bad" not in cell.obstacles and "bad" not in [str(n) for n in cell.env.getLinkNames()]
    cell.add_box_obstacle("good", (0.1, 0.1, 0.1), (3.0, 0.0, 0.0))
    obj = tmp_path / "empty.obj"
    obj.write_text("o nothing\n")
    with pytest.raises(ValueError, match="not an STL"):
        planner.make_backend(program.Station(robot="kr120", part_path=str(obj)), program.CELLS)


def test_a_large_binary_stl_is_read_in_full(tmp_path):
    """A binary STL is read in full from its file (stl_fault), so one vertex not finite anywhere refuses, as a
    fixture and as a static obstacle."""
    import struct
    n = 200
    V = np.random.default_rng(9).uniform(0.0, 100.0, (3 * n, 3))
    k = min(set(range(3 * n)) - set(np.linspace(0, 3 * n - 1, 256).astype(int).tolist()))
    V[k, 1] = float("nan")
    p = tmp_path / "big.stl"
    with open(p, "wb") as fh:
        fh.write(b"\0" * 80 + struct.pack("<I", n))
        for t in range(n):
            fh.write(struct.pack("<12fH", 0, 0, 0, *V[3 * t:3 * t + 3].ravel(), 0))
    with pytest.raises(RuntimeError, match="not finite"):
        robot.Cell("kr120").add_mesh_obstacle("big", str(p))
    st = program.Station(robot="kr120", fixtures=[{"name": "big", "mesh": str(p),
                                                   "origin": {"xyz": [3000.0, 0.0, 0.0], "rpy": [0, 0, 0]}}])
    be = _backend(st)
    with pytest.raises(RuntimeError, match="not finite"):
        cellscene.prepare(be, st)


def _ascii_stl(path, V):
    """An ASCII STL of the triangles V (3n x 3, mm); a value of 1e40 loads as inf (float overflow)."""
    lines = ["solid t"]
    for t in range(len(V) // 3):
        lines += ["facet normal 0 0 1", "outer loop"]
        lines += ["vertex {:.6g} {:.6g} {:.6g}".format(*V[3 * t + i]) for i in range(3)]
        lines += ["endloop", "endfacet"]
    path.write_text("\n".join(lines + ["endsolid t", ""]))
    return str(path)


def test_every_vertex_of_a_text_mesh_is_read(tmp_path):
    """Certs round 9 audit (S2): geometry_fault read a mesh past 60,000 vertices at a stride, so in a 60,060-vertex
    ASCII STL the unsampled corner 1000 set to 1e40 (loaded as inf/nan) passed set-up and its triangles stopped
    colliding (a false clear). Every vertex is read now: the same file refuses, as a static obstacle and a fixture."""
    V = np.random.default_rng(3).uniform(0.0, 100.0, (60060, 3))
    good = _ascii_stl(tmp_path / "good.stl", V)
    V[1000] = 1e40
    bad = _ascii_stl(tmp_path / "big.stl", V)
    robot.Cell("kr120").add_mesh_obstacle("good", good)                  # the sound file loads
    with pytest.raises(RuntimeError, match="not finite"):
        robot.Cell("kr120").add_mesh_obstacle("big", bad)
    st = program.Station(robot="kr120", fixtures=[{"name": "big", "mesh": bad,
                                                   "origin": {"xyz": [3000.0, 0.0, 0.0], "rpy": [0, 0, 0]}}])
    with pytest.raises(RuntimeError, match="not finite"):
        cellscene.prepare(_backend(st), st)


def test_a_tool_of_size_zero_and_a_fixture_scale_not_over_zero_refuse(tmp_path):
    """Certs round 9 audit (S2): Cell.attach_tool took a cylinder of size 0 (a tool that collides with nothing), and
    a fixture mesh at scale -0.001 (mirrored, inside out) passed prepare with no error. Both refuse now."""
    cell = robot.Cell("kr120")
    for cyl in ((0.0, 0.0, 0.0, 0.0, 0.0), (0.05, 0.0, 0.0, 0.0, 0.0), (float("nan"), 0.0, 0.1, 0.0, 0.0)):
        with pytest.raises(RuntimeError, match="not finite and over 0"):
            cell.attach_tool("deg", [cyl])
        assert "deg" not in [str(n) for n in cell.env.getLinkNames()]
    cell.attach_tool("ok", [(0.05, 0.0, 0.1, 0.0, 0.0)])
    box = _stl(tmp_path / "box.stl", [0.0, 0.0, 0.0], [100.0, 100.0, 100.0])
    for sc in (-1.0, 0.0, float("nan")):
        st = program.Station(robot="kr120", fixtures=[{"name": "m", "mesh": box, "scale": sc,
                                                       "origin": {"xyz": [3000.0, 0.0, 0.0], "rpy": [0, 0, 0]}}])
        be = _backend(st)
        with pytest.raises(RuntimeError, match="scale"):
            cellscene.prepare(be, st)
        with pytest.raises(cellscene.SceneError):
            be.in_collision(HOME)
    st.fixtures[0]["scale"] = 1.0
    assert cellscene.prepare(_backend(st), st)[0] == []
