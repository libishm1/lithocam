"""The two-axis positioner in the collision backend (planner.CellBackend): E1 tilt and E2 turn as two external axes; the
one-axis turntable path is unchanged."""
import copy
import math

import pytest
np = pytest.importorskip("numpy")
pytest.importorskip("tesseract_robotics")
from lithocam.studio import planner, program  # noqa: E402


def test_cell_backend_takes_the_positioner_as_two_external_axes():
    # no spindle model: the station default spindle touches the wrist at these poses, with or without a positioner
    be = planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), None,
                             positioner={"model": "KP2-HV2600 HW", "driven": "e1e2"})
    assert be.positioner_axes == 2 and be.cell.ext_joints == ["positioner_e1", "positioner_e2"]
    q_up = np.radians([0, -90, 90, 0, 0, 0])
    assert be.in_collision(q_up, (0.0, 0.0)) is False
    assert be.in_collision(q_up, (math.radians(90), 0.0)) is True       # tilted over the robot (EXAMPLE pose)
    assert be.in_collision_swept(q_up, q_up, (0.0, 0.0), (math.radians(90), 0.0)) is True
    one = planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), {"diameter": 0.8, "height": 0.04, "driven": "e1"})
    assert one.positioner_axes == 0 and one.table_axis and one.cell.ext_joints == ["turntable_e1"]


def _part_stl(tmp_path):
    from test_statue_studio import mushroom, _write_stl
    V, F = mushroom()
    p = tmp_path / "part.stl"
    _write_stl(p, V, F)
    return str(p)


def test_batched_checks_use_both_axes_and_match_the_single_checks(tmp_path):
    """Audit B2: in_collision_many and _swept_many ignored (E1, E2) when the positioner had two axes (table_axis is False)."""
    be = planner.CellBackend("kr120", program.CELLS, None, _part_stl(tmp_path), np.eye(4), None,
                             positioner={"model": "KP2-HV2600 HW", "driven": "e1e2"})
    q_up = np.radians([0, -90, 90, 0, 0, 0])
    Q = np.array([q_up, q_up + 0.05, q_up - 0.05])
    for e in ((0.0, 0.0), (math.pi / 2, 0.0), (math.pi / 2, 1.0)):
        single = [be.in_collision(q, e) for q in Q]
        many = be.in_collision_many(Q, np.tile(e, (3, 1)))
        assert list(many) == single, (e, many, single)
        sw_single = [be.in_collision_swept(q, q + 0.02, e, e) for q in Q]
        sw_many = be._swept_many(Q, Q + 0.02, np.tile(e, (3, 1)), np.tile(e, (3, 1)))
        assert list(sw_many) == sw_single, (e, sw_many, sw_single)
    m0 = list(be.in_collision_many(Q, np.zeros((3, 2))))
    m90 = list(be.in_collision_many(Q, np.tile((math.pi / 2, 0.0), (3, 1))))
    assert any(m90) and m0 != m90                              # the batched answer depends on E1 (the old one ignored it)
    be.e12 = (math.pi / 2, 0.0)                                # the default (None) is the backend's own pair, not zeros
    assert list(be.in_collision_many(Q)) == m90 == list(be.in_collision_many(Q, None))


# ---------------------------------------------------------------- re-audit (fix 3), B2: fresh backends, mixed rows, E2 matters
def _offset_slab_stl(tmp_path):
    """EXAMPLE stone 400 x 200 x 300 mm standing off the turn axis (x 100..500 mm on the faceplate): E2 swings it away."""
    v = [(x, y, z) for z in (0.0, 300.0) for x, y in ((100.0, -100.0), (500.0, -100.0), (500.0, 100.0), (100.0, 100.0))]
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6),
         (3, 0, 4), (3, 4, 7)]
    p = tmp_path / "slab.stl"
    p.write_text("solid slab\n" + "".join("facet normal 0 0 0\nouter loop\n" + "".join(
        "vertex {} {} {}\n".format(*v[i]) for i in t) + "endloop\nendfacet\n" for t in f) + "endsolid slab\n")
    return str(p)


P = math.pi
EA = [(0, -0.8), (0, -0.8), (0, 0.8), (0, P), (0, 0), (0, P), (P / 4, P), (0.2, 0)]
EB = [(0, 0.8), (0, -0.8), (0, 0.8), (0, P), (0, 0), (0, 0.9 * P), (P / 4, P), (0.2, 0)]
# measured 2026-12-05 (single calls): row 0 sweeps the slab through the flange (both ends clear), row 3 vs row 4 differ in E2 only
SWEPT = [True, False, False, False, True, False, False, True]
DISCRETE = [False, False, False, False, True, False, False, True]


def test_batched_two_axis_checks_on_fresh_backends_with_mixed_rows(tmp_path):
    """Audit B2 survivors: each batched call is the FIRST call on its backend (no single call primes the external axes),
    the rows mix (E1, E2), row 0 moves E2 from -0.8 to 0.8 rad (EA != EB) and the part is off the turn axis, so E2 changes the
    answer. Defaults (None) are the pair held; one (E1, E2) pair applies to every row; an empty batch has no answers."""
    from lithocam import positioner as pz
    stl = _offset_slab_stl(tmp_path)
    pos = {"model": "DKP750-2 HW", "driven": "e1e2"}

    def fresh():
        be = planner.CellBackend("kr120", program.CELLS, None, stl, np.eye(4), None, positioner=pos)
        be.set_tool_mode("spindle")              # no spindle model and no wire bow: the bare flange over the plate
        return be
    ref = fresh()
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [0.3, 0.0, 0.25]                  # flange pointing down, 250 mm over the plate, inside the slab at E2 = 0
    seed = np.radians([0, -90, 90, 0, 30, 0])
    sols = ref.cell.ik(pz.setup_frame(pz.load(pos["model"]), None, 0.0, 0.0) @ T, seed)
    q = min(sols, key=lambda v: float(np.linalg.norm(v - seed)))
    Q = np.tile(q, (len(EA), 1))
    sw = list(fresh()._swept_many(Q, Q, EA, EB))
    assert sw == [ref.in_collision_swept(q, q, a, b) for a, b in zip(EA, EB)] == SWEPT
    many = list(fresh().in_collision_many(Q, EA))
    assert many == [ref.in_collision(q, a) for a in EA] == DISCRETE
    for pair, hit in (((0.0, P), False), ((0.0, 0.0), True)):
        be = fresh()
        be.e12 = pair                            # None = the pair the backend holds
        assert list(be._swept_many(Q[:2], Q[:2])) == [hit] * 2 and list(be.in_collision_many(Q[:2])) == [hit] * 2
        be = fresh()                             # one (E1, E2) pair for every row
        assert list(be.in_collision_many(Q[:3], pair)) == [hit] * 3 and list(be._swept_many(Q[:3], Q[:3], pair, pair)) == [hit] * 3
    be = fresh()
    assert len(be.in_collision_many(np.zeros((0, 6)))) == 0 and len(be.in_collision_many(np.zeros((0, 6)), np.zeros((0, 2)))) == 0
    assert len(be._swept_many(np.zeros((0, 6)), np.zeros((0, 6)))) == 0
    # gap 2: a large E2 step. The slab turns from -90 to +90 deg through the flange (inside it at E2 = 0); the straight cast
    # between the two ends missed it (both ends clear, measured False before). Now the step is proven or refused.
    big_a, big_b = (0.0, -P / 2), (0.0, P / 2)
    assert not ref.in_collision(q, big_a) and not ref.in_collision(q, big_b)
    assert fresh().in_collision_swept(q, q, big_a, big_b) is True
    assert list(fresh()._swept_many(Q[:1], Q[:1], [big_a], [big_b])) == [True]
    assert fresh().in_collision_swept(q, q, (0.0, P / 2), (0.0, P)) is False            # turning away from it: proven clear
    assert fresh().in_collision_swept(q, q, (0.0, -P), (0.0, -P / 2)) is False          # the other side, 90 deg
    assert fresh().in_collision_swept(q, q, (0.0, P), (0.0, -P / 2)) is True            # 270 deg back through it
    be = fresh()
    assert be.cell.ext_sweep_bound_m(q, (0.0, 0.0), (0.0, 0.0)) == 0.0
    s1, s2 = be.cell.ext_sweep_bound_m(q, (0.0, 0.0), (0.0, 0.1)), be.cell.ext_sweep_bound_m(q, (0.0, 0.0), (0.0, 0.2))
    assert 0.0 < s1 and s2 == pytest.approx(4.0 * s1)                                    # quadratic in the step


def test_a_missing_or_unreadable_part_is_refused_not_planned_without_it(tmp_path):
    """Gap 1: Tesseract loads a missing mesh as an empty body. Every backend construction refuses it with a typed reason."""
    from lithocam.robot import Cell, MeshFileMissing
    pos = {"model": "DKP750-2 HW", "driven": "e1e2"}
    with pytest.raises(planner.PartFileMissing) as ei:
        planner.CellBackend("kr120", program.CELLS, None, str(tmp_path / "gone.stl"), np.eye(4), None, positioner=pos)
    assert ei.value.code == "PART_FILE_MISSING" and ei.value.place == ("station", {"name": "part_path"})
    for path, word in ((tmp_path / "gone.stl", "is missing"), (tmp_path / "part.obj", "is not an STL")):
        if path.suffix == ".obj":
            path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        for st in (program.Station(robot="kr120", part_path=str(path)),
                   program.Station(robot="kr120", part_path=str(path), positioner=dict(pos))):
            with pytest.raises(planner.PartFileMissing) as ei:
                planner.make_backend(st, program.CELLS)
            assert word in str(ei.value) and ei.value.code == "PART_FILE_MISSING"
    c = Cell("kr120")
    (tmp_path / "empty.stl").write_text("")
    for p, word in ((tmp_path / "gone.stl", "is missing"), (tmp_path / "empty.stl", "holds no mesh")):
        with pytest.raises(MeshFileMissing) as ei:
            c.add_mesh_obstacle("fixture", str(p))
        assert word in str(ei.value)
    with pytest.raises(MeshFileMissing):
        c.add_convex_obstacle("pieces", str(tmp_path / "gone.obj"))


def test_a_missing_or_empty_fixture_or_end_effector_mesh_is_refused(tmp_path):
    """Gap 1, the other sites: a fixture mesh (cellscene) and an end-effector mesh body (endeffector) that is missing or
    holds no mesh refuse the cell with a typed code and the place to fix, never an empty body."""
    import json
    from pathlib import Path
    from lithocam import cellscene, endeffector
    (tmp_path / "empty.stl").write_text("")
    for p, word in ((tmp_path / "gone.stl", "is missing"), (tmp_path / "empty.stl", "holds no mesh")):
        st = program.Station(robot="kr120", fixtures=[{"name": "clamp", "mesh": str(p)}])
        be = planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), None)
        with pytest.raises(cellscene.FixtureMeshMissing) as ei:
            cellscene.prepare(be, st)
        assert word in str(ei.value) and ei.value.code == "FIXTURE_MESH_MISSING"
        assert ei.value.place == ("station", {"name": "fixtures", "fixture": "fixture_clamp"})
        d = json.loads((Path(endeffector.__file__).parent / "library" / "bow_saw_440.json").read_text())
        d["bodies"].append({"name": "guard", "shape": "mesh", "file": p.name,
                            "origin": {"xyz": [0.0, 0.0, 30.0], "rpy": [0.0, 0.0, 0.0]}, "role": "rigid"})
        ee = endeffector.from_dict(d, tmp_path)
        be = planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), None)
        with pytest.raises(endeffector.EndEffectorMeshMissing) as ei:
            endeffector.apply_to_backend(be, ee)
        assert word in str(ei.value) and ei.value.code == "END_EFFECTOR_MESH_MISSING"
        assert ei.value.place == ("station", {"name": "end_effector", "body": "guard"})

# ---------------------------------------------------------------- fix 4: non-finite axes, the sweep bound itself, fixtures on the table
def _bare(pos=None):
    be = planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), None,
                             positioner=pos or {"model": "DKP750-2 HW", "driven": "e1e2"})
    be.set_tool_mode("spindle")
    return be


def test_a_non_finite_axis_or_joint_value_is_refused_before_any_cast():
    """Audit fix 3, item 2: E2 = NaN gave a bound of NaN, the cast with that gap found nothing, and the step was clear."""
    nan, inf = float("nan"), float("inf")
    q = np.radians([0, -90, 90, 0, 0, 0])
    be = _bare()
    assert be.in_collision(q, (0.0, 0.0)) is False and be.in_collision_swept(q, q, (0.0, 0.0), (0.0, 0.3)) is False
    for ea, eb in (((0.0, 0.0), (0.0, nan)), ((nan, 0.0), (0.0, 0.0)), ((0.0, 0.0), (0.0, inf)), ((0.0, -inf), (0.0, 0.0))):
        assert _bare().in_collision_swept(q, q, ea, eb) is True, (ea, eb)
        assert _bare().cell.in_collision_swept(q, q, ext_a=ea, ext_b=eb) is True, (ea, eb)
    qn = q.copy()
    qn[2] = nan
    assert _bare().in_collision_swept(q, qn, (0.0, 0.0), (0.0, 0.0)) is True and _bare().in_collision(qn, (0.0, 0.0)) is True
    assert _bare().in_collision(q, (nan, 0.0)) is True and _bare().in_collision(q, (0.0, inf)) is True
    Q = np.tile(q, (3, 1))
    E = np.array([[0.0, 0.0], [0.0, nan], [0.0, 0.3]])
    assert list(_bare().in_collision_many(Q, E)) == [False, True, False]
    assert list(_bare()._swept_many(Q, Q, np.zeros((3, 2)), E)) == [False, True, False]
    assert list(_bare().cell.in_collision_swept_many(Q, Q, ext_a=np.zeros((3, 2)), ext_b=E)) == [False, True, False]


def test_stored_axis_values_that_are_not_finite_are_never_used():
    """Audit fix 4, item 2: with ext=None a check uses the cell's stored axis values; a NaN there (or inf, or a wrong
    count) cleared in_collision, in_collision_swept and in_collision_many. Such a check is refused (True); given values
    still decide, and once a finite value is stored again the ext=None checks answer from it."""
    nan, inf = float("nan"), float("inf")
    q = np.radians([0, -90, 90, 0, 0, 0])
    Q = np.tile(q, (2, 1))
    # positioner fix 6: a string or bool store ("0.0", True) is refused too, never cast to 0 or 1 rad
    for stored in ((nan, 0.0), (0.0, inf), (0.0,), (0.0, 0.0, 0.0), ("0.0", "0.0"), (True, False)):
        c = _bare().cell
        assert c.in_collision(q) is False                          # the stored (0, 0): clear
        c.ext_values = np.array(stored)
        assert c.in_collision(q) is True, stored
        assert c.in_collision_swept(q, q) is True, stored
        assert c.in_collision_swept(q, q, ext_a=(0.0, 0.0)) is True, stored          # ext_b from the store
        assert list(c.in_collision_many(Q)) == [True, True], stored
        assert list(c.in_collision_swept_many(Q, Q)) == [True, True], stored
        assert c.in_collision(q, ext=(0.0, 0.0)) is False, stored                   # given values: answered
        assert c.in_collision_swept(q, q, ext_a=(0.0, 0.0), ext_b=(0.0, 0.0)) is False, stored
        assert list(c.in_collision_many(Q, ext=np.zeros((2, 2)))) == [False, False], stored
        assert c.in_collision(q) is False                          # the checked call stored (0, 0) again
    one = planner.CellBackend("kr120", program.CELLS, None, "", np.eye(4), {"diameter": 0.8, "height": 0.04, "driven": "e1"})
    one.cell.ext_values = np.array([nan])                          # the one-axis turntable path: the same
    assert one.cell.in_collision(q) is True and one.cell.in_collision_swept(q, q) is True


def test_axis_and_joint_values_that_are_not_real_numbers_are_refused_never_cast():
    """Positioner fix 6 audit, item 4: np.asarray(..., float64) cast explicit ext strings and bools to radians in all four
    Cell checks, and a mixed store [0.0, True] upcast to floats past _stored_ext_ok; each was answered clear. Fix 7: one
    validator (positioner.real_check) checks every element before any cast; such a check is refused with its reason."""
    q = np.radians([0, -90, 90, 0, 0, 0])
    Q = np.tile(q, (2, 1))
    for e in (["0.0", "0.0"], [True, False], [0.0, False], np.array(["0.0", "0.0"]), np.array([False, False]),
              (0.0, None), (0.0, b"0"), (0.0, np.bool_(False)), (0.0,), (0.0, 0.0, 0.0)):
        c = _bare().cell
        assert c.in_collision(q, ext=(0.0, 0.0)) is False                         # the same check with real values: clear
        assert c.in_collision(q, ext=e) is True and c.last_refusal, e
        assert c.in_collision_swept(q, q, ext_a=e, ext_b=(0.0, 0.0)) is True, e
        assert c.in_collision_swept(q, q, ext_a=(0.0, 0.0), ext_b=e) is True, e
        assert list(c.in_collision_many(Q, ext=[e, e])) == [True, True], e
        assert list(c.in_collision_swept_many(Q, Q, ext_a=[e, e], ext_b=np.zeros((2, 2)))) == [True, True], e
        assert list(c.in_collision_swept_many(Q, Q, ext_a=np.zeros((2, 2)), ext_b=[e, e])) == [True, True], e
    for qb in ([0.0, -1.5, 1.5, 0.0, 0.0, True], [0.0, -1.5, 1.5, 0.0, 0.0, "0"], q[:5]):   # the arm joints too
        c = _bare().cell
        assert c.in_collision(qb, ext=(0.0, 0.0)) is True and c.in_collision_swept(q, qb, ext_a=(0, 0), ext_b=(0, 0)) is True
    c = _bare().cell
    assert list(c.in_collision_many([list(q), list(q[:5]) + [False]], ext=np.zeros((2, 2)))) == [True, True]
    assert list(c.in_collision_swept_many(Q, [list(q), list(q[:5]) + ["0"]], ext_a=np.zeros((2, 2)),
                                          ext_b=np.zeros((2, 2)))) == [True, True]
    for stored in ([0.0, True], (0.0, False), [0, True], [0.0, "0.0"], [0.0, None]):     # a mixed store: never upcast
        c = _bare().cell
        assert c.in_collision(q) is False
        c.ext_values = stored
        assert c._stored_ext_ok() is False and c.in_collision(q) is True and "stored" in c.last_refusal, stored
        assert c.in_collision_swept(q, q) is True and list(c.in_collision_many(Q)) == [True, True], stored
        assert list(c.in_collision_swept_many(Q, Q)) == [True, True], stored
        assert c.in_collision(q, ext=[0, 0]) is False                             # int angles are real numbers: answered
    from lithocam import positioner as pz, robot
    assert list(robot._bad_rows(2, [[0.0, 0.0], [0.0, float("nan")]])) == [False, True]
    assert list(robot._bad_rows(2, [[0.0, 0.0], [0.0, True]])) == [True, True]   # checked before any cast: every row
    assert list(robot._bad_rows(2, np.array([["0", "0"], ["0", "0"]]))) == [True, True]
    with pytest.raises(pz.PositionerRangeError, match="fixed_tilt_deg"):         # E1 fixed at True is not 1 deg
        _bare({"model": "DKP750-2 HW", "driven": "e1e2", "fixed_tilt_deg": True})


def test_a_carried_body_with_no_sweep_bound_refuses_a_moving_axis_step_without_a_cast(monkeypatch):
    """Audit fix 4, item 2 survivor (robot.py _swept_ext: the infinite-bound refusal off): a carried body the sweep bound
    cannot bound (_ext_points None, e.g. an octree; Bullet itself refuses a plane) gives an infinite bound, and a step that
    moves the axes is refused before any cast. A step with the axes still is cast as before."""
    q = np.radians([0, -90, 90, 0, 0, 0])
    c = _bare().cell
    assert c.in_collision_swept(q, q, ext_a=(0.0, 0.0), ext_b=(0.0, 0.1)) is False      # bounded: cast, clear
    monkeypatch.setattr(c, "_ext_points", lambda: None)
    assert c.ext_sweep_bound_m(q, (0.0, 0.0), (0.0, 0.1)) == float("inf")
    casts, real = [], c._swept_cast
    monkeypatch.setattr(c, "_swept_cast", lambda *a, **k: casts.append(k.get("extra", 0.0)) or real(*a, **k))
    assert c.in_collision_swept(q, q, ext_a=(0.0, 0.0), ext_b=(0.0, 0.1)) is True and casts == []
    assert c.in_collision_swept(q, q, ext_a=(0.0, 0.1), ext_b=(0.0, 0.1)) is False and casts == [0.0]


def _carried_points_mm(desc, slab_mm):
    """Independent of robot.py: {link: (n, 3) mm} points bounding every body E1 and E2 carry, in the link's own frame: the
    tilt and turn link bodies (box corners, prism vertices, the bounding box of a cylinder) and the slab on the faceplate."""
    from lithocam import positioner as pz
    out = {"tilt": [], "turn": []}
    for b in desc["bodies"]:
        if b["link"] == "base":
            continue
        if b["shape"] == "cylinder":
            c, r, h = np.asarray(b["center"], float), float(b["diameter"]) / 2, float(b["length"]) / 2
            P = np.array([c + [sx * r, sy * r, sz * h] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        else:
            P = pz.body_corners(b)
        out[b["link"]].append(P)
    ua = desc["turn_axis"]
    d = np.asarray(ua["dir"], float) / np.linalg.norm(ua["dir"])
    out["turn"].append(np.asarray(slab_mm, float) + d * float(desc["faceplate"]["offset_mm"]))   # faceplate in the turn link
    return {k: np.vstack(v) for k, v in out.items()}


def _placed(pts, desc, e1_deg, e2_deg):
    """The carried points in the positioner base frame (mm) at (E1, E2), by the positioner's own forward kinematics."""
    from lithocam import positioner as pz
    F = pz.link_frames(desc, e1_deg, e2_deg)
    return np.vstack([P @ F[k][:3, :3].T + F[k][:3, 3] for k, P in pts.items()])


def test_the_external_axis_sweep_bound_is_its_formula_and_holds_on_dense_samples(tmp_path, monkeypatch):
    """Audit fix 3, item 2: the bound (r + chain) d^2 / 8 against an independent computation from the positioner data
    (r = farthest carried point from the turn link origin, chain = turn origin to tilt origin, d = |dE1| + |dE2| rad), so
    a smaller bound (/ 16) fails here; and on 2001 samples of each step no carried point leaves the straight line between
    its end positions by more than the bound (it is near tight on a pure tilt step, so / 16 also fails the sampling)."""
    from lithocam import positioner as pz
    stl = _offset_slab_stl(tmp_path)
    slab = [(x, y, z) for z in (0.0, 300.0) for x, y in ((100.0, -100.0), (500.0, -100.0), (500.0, 100.0), (100.0, 100.0))]
    q = np.radians([0, -90, 90, 0, 30, 0])
    real = pz.load

    def load(model):          # "OFFSET": the DKP with its turn axis 60 mm aside and 120 mm up (TEST ONLY): chain > 0
        if model != "OFFSET":
            return real(model)
        d = copy.deepcopy(real("DKP750-2 HW"))
        d["turn_axis"]["point"] = [0.0, 60.0, 120.0]
        return d
    monkeypatch.setattr(pz, "load", load)
    for model in ("DKP750-2 HW", "KP2-HV2600 HW", "OFFSET"):
        desc = pz.load(model)
        be = planner.CellBackend("kr120", program.CELLS, None, stl, np.eye(4), None,
                                 positioner={"model": model, "driven": "e1e2"})
        pts = _carried_points_mm(desc, slab)
        F = pz.link_frames(desc, 0.0, 0.0)
        r = float(np.max(np.linalg.norm(_placed(pts, desc, 0.0, 0.0) - F["turn"][:3, 3], axis=1))) / 1000.0
        chain = float(np.linalg.norm(F["turn"][:3, 3] - F["tilt"][:3, 3])) / 1000.0
        assert (chain > 0.1) == (model == "OFFSET"), (model, chain)
        for eb in ((0.1, 0.0), (0.0, 0.1), (0.1, 0.2), (0.5, 1.0), (-0.3, 0.4)):
            d = abs(eb[0]) + abs(eb[1])
            s = be.cell.ext_sweep_bound_m(q, (0.0, 0.0), eb)
            assert s == pytest.approx((r + chain) * d * d / 8.0, rel=1e-9), (model, eb)
            P0 = _placed(pts, desc, 0.0, 0.0)
            P1 = _placed(pts, desc, math.degrees(eb[0]), math.degrees(eb[1]))
            worst = max(float(np.max(np.linalg.norm(
                _placed(pts, desc, math.degrees(t * eb[0]), math.degrees(t * eb[1])) - ((1 - t) * P0 + t * P1), axis=1)))
                for t in np.linspace(0.0, 1.0, 2001)) / 1000.0
            assert worst <= s * (1 + 1e-9), (model, eb, worst, s)
            if model == "DKP750-2 HW" and eb == (0.1, 0.0):
                assert worst > s / 2, (worst, s)

def test_a_turntable_fixture_rides_on_the_turn_link_and_follows_e1_e2(tmp_path):
    """Audit fix 3, item 1: cellscene put an on_turntable fixture on the world on a positioner (only turntable_e1_link was
    looked for). A fixture on the faceplate at x = +200 mm and a fixed fixture over x = -200 mm meet only when E2 turns the
    plate by 180 deg (both axes free, and E1 fixed as the one-axis path plans it)."""
    from lithocam import cellscene
    from lithocam.studio import cell_limits
    # "turn" stands on the faceplate (touching it): declared mounted (orchestrator decision 2026-12-07, touch is a hit)
    fx = [{"name": "turn", "size_mm": [60, 60, 300], "origin": {"xyz": [200, 0, 150], "rpy": [0, 0, 0]}, "on_turntable": True,
           "mounted_on": "plate"},
          {"name": "fixed", "size_mm": [60, 60, 100], "origin": {"xyz": [-200, 0, 250], "rpy": [0, 0, 0]}}]
    st = program.Station(robot="kr120", positioner={"model": "DKP750-2 HW", "driven": "e1e2"}, fixtures=fx)
    q = np.radians([0, -90, 90, 0, 0, 0])
    be2 = planner.make_backend(st, program.CELLS, two_axis=True)
    be2.set_tool_mode("spindle")
    assert cellscene.prepare(be2, st)[0] == []
    assert str(be2.cell.env.getJoint("fixture_turn_joint").parent_link_name) == "positioner_turn_link"
    assert str(be2.cell.env.getJoint("fixture_fixed_joint").parent_link_name) == "world"
    assert be2.in_collision(q, (0.0, 0.0)) is False and be2.in_collision(q, (0.0, math.pi / 2)) is False
    assert be2.in_collision(q, (0.0, math.pi)) is True
    assert be2.in_collision_swept(q, q, (0.0, 0.0), (0.0, math.pi / 2)) is False
    assert be2.in_collision_swept(q, q, (0.0, math.pi / 2), (0.0, 1.5 * math.pi)) is True    # through 180 deg
    one = planner.make_backend(st, program.CELLS)            # E1 fixed at the tilt (0), E2 the table axis
    one.set_tool_mode("spindle")
    cellscene.prepare(one, st)
    assert one.table_axis and str(one.cell.env.getJoint("fixture_turn_joint").parent_link_name) == "positioner_turn_link"
    assert one.in_collision(q, 0.0) is False and one.in_collision(q, math.pi) is True
    # the fixture on the turn link is an obstacle: the arm keeps its clearance from it, it gets none of its own
    be2.cell.set_body_clearance(cell_limits.clearance_settings({"arm": 10.0})[0], None)
    m = be2.cell.pair_margins()
    assert any(o == "fixture_turn" for _, o in m) and not any(a.startswith("fixture") for a, _ in m)


def test_a_missing_relief_and_an_empty_convex_piece_file_are_refused_with_their_code(tmp_path):
    """Audit fix 3, item 1 survivors: a missing .npz part was refused only by accident downstream, and an OBJ of convex
    pieces with nothing in it raised a bare RuntimeError (no code, no place)."""
    from lithocam.robot import Cell, MeshFileMissing
    for pos in (None, {"model": "DKP750-2 HW", "driven": "e1e2"}):
        st = program.Station(robot="kr120", part_path=str(tmp_path / "relief_gone.npz"), positioner=pos)
        with pytest.raises(planner.PartFileMissing) as ei:
            planner.make_backend(st, program.CELLS)
        assert "relief_gone.npz is missing" in str(ei.value) and ei.value.code == "PART_FILE_MISSING"
    (tmp_path / "empty.obj").write_text("")
    with pytest.raises(MeshFileMissing) as ei:
        Cell("kr120").add_convex_obstacle("pieces", str(tmp_path / "empty.obj"))
    assert "holds no convex piece" in str(ei.value) and ei.value.code == "MESH_FILE_MISSING"


def test_a_fixture_into_the_plate_needs_its_mount_declared(tmp_path):
    """Orchestrator ruling (fix 4): no implicit allowance. A fixture 10 mm into the DKP plate is an error naming it (it would
    collide on every check); declared "mounted_on": "plate" its contact with the plate, that pair only, is allowed."""
    import pytest as _pt
    from lithocam import cellscene
    q = np.radians([0, -90, 90, 0, 0, 0])

    def build(**extra):
        f = dict({"name": "vise", "size_mm": [60, 60, 100], "origin": {"xyz": [100, 0, 40], "rpy": [0, 0, 0]},
                  "on_turntable": True}, **extra)
        st = program.Station(robot="kr120", positioner={"model": "DKP750-2 HW", "driven": "e1e2"}, fixtures=[f])
        be = planner.make_backend(st, program.CELLS, two_axis=True)
        be.set_tool_mode("spindle")
        return be, cellscene.prepare(be, st)[0]
    be, errs = build()
    assert len(errs) == 1 and "fixture fixture_vise overlaps the turntable plate (positioner_turn_link)" in errs[0], errs
    assert "mounted_on" in errs[0]
    # merge of dev/certs (2026-12-07): a cell with set-up errors gives no verdict at all (SceneError, stricter than the
    # contact it answered before), naming the same error
    with _pt.raises(cellscene.SceneError, match="overlaps the turntable plate"):
        be.in_collision(q, (0.0, 0.0))
    be, errs = build(mounted_on="plate")
    assert errs == [] and be.in_collision(q, (0.0, 0.0)) is False and be.in_collision(q, (0.0, math.pi)) is False
    # audit fix 4, item 5 (survivor: the tilt and base links allowed too): the plate link is the one allowed partner
    acm = be.cell.env.getAllowedCollisionMatrix()
    links = [str(n) for n in be.cell.env.getLinkNames() if str(n) != "fixture_vise"]
    assert {"positioner_tilt_link", "positioner_base_link", "positioner_turn_link"} <= set(links)
    assert [n for n in links if acm.isCollisionAllowed("fixture_vise", n)] == ["positioner_turn_link"]
    # standing on the plate surface (touching): touch is a hit (dev/touch-is-hit), so undeclared it is a set-up error
    # naming the fix (orchestrator decision 2026-12-07), declared it is allowed
    be, errs = build(origin={"xyz": [100, 0, 50], "rpy": [0, 0, 0]})
    assert len(errs) == 1 and "fixture fixture_vise touches the turntable plate (positioner_turn_link)" in errs[0], errs
    assert "mounted_on" in errs[0]
    be, errs = build(origin={"xyz": [100, 0, 50], "rpy": [0, 0, 0]}, mounted_on="plate")
    assert errs == [] and be.in_collision(q, (0.0, 0.0)) is False
    with _pt.raises(ValueError, match="mounted_on 'table' is not known"):
        build(mounted_on="table")
    with _pt.raises(ValueError, match="needs on_turntable true"):
        build(mounted_on="plate", on_turntable=False)
