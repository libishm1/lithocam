# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Real-Tesseract regression tests for robot.Cell._swept_cast per-scene cache invalidation,
cache-key completeness, and arm-to-arm early-exit soundness (task 112 / 121).

Each test queries a real Tesseract cell before and after a scene or query-parameter change,
checks that the cached path matches a cache-free reference answer, and kills the corresponding
planted fault in robot.Cell._swept_cast (F1-F10)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tesseract_robotics")

from lithocam import collfield, robot as robot_mod  # noqa: E402
from lithocam.studio import planner, program  # noqa: E402
from needs_core import needs_core  # noqa: E402

GPU_SWITCHES = ("LITHOCAM_GPU_CLEAR", "LITHOCAM_GPU_SWEPT", "LITHOCAM_GPU_SELF", "LITHOCAM_GPU_CONTACT")


@pytest.fixture(autouse=True)
def _clean_gpu_env(monkeypatch):
    for k in GPU_SWITCHES:
        monkeypatch.delenv(k, raising=False)


def _kr120():
    cell = robot_mod.Cell("kr120")
    cell.set_wire_tool(False)
    return cell


def _ur10e_spindle():
    cell = robot_mod.Cell("ur10e")
    cell.set_wire_tool(False)
    cell.attach_tool("spindle", [(0.12, 0.02, 0.45, 0.0, 0.0)])
    return cell


def _move_obstacle(cell, name: str, xyz):
    from tesseract_robotics.tesseract_environment import ChangeJointOriginCommand
    T = np.eye(4)
    T[:3, 3] = list(xyz)
    assert cell.env.applyCommand(ChangeJointOriginCommand(name + "_joint", robot_mod._iso(T)))
    cell._mgr = None


def _uncached(cell, qa, qb, margin: float = 0.0, ext_a=None, ext_b=None,
              self_step: float = math.radians(0.5), extra: float = 0.0) -> bool:
    """Cache-free reference verdict on the current scene."""
    sc = getattr(cell, "_swept_cache", None)
    if sc is not None:
        sc.clear()
    if extra > 0.0:
        return cell._swept_cast(qa, qb, margin=margin, ext_a=ext_a, ext_b=ext_b,
                                self_step=self_step, extra=extra)
    return cell.in_collision_swept(qa, qb, margin=margin, ext_a=ext_a, ext_b=ext_b, self_step=self_step)


def _kr120_sweep(deg: float = 20.0):
    q0 = np.radians([0.0, -90.0, 90.0, 0.0, 30.0, 0.0])
    qa, qb = q0.copy(), q0.copy()
    qa[0], qb[0] = np.radians(-deg), np.radians(deg)
    return q0, qa, qb


def _rotary_pillar_cell():
    """KR120 with an E1 rotary table whose pillar sits on tool0 at e1=0 and rotates clear at e1=pi."""
    cell = _kr120()
    q0, qa, qb = _kr120_sweep(15.0)
    T = cell.fk(q0)
    tbl_link = cell.add_rotary_table("turntable_e1", xyz=(T[0, 3] + 0.55, 0.0, 0.0))
    cell.add_box_obstacle("turntable_pillar", (0.20, 0.20, 0.40), (-0.55, 0.0, T[2, 3]), parent=tbl_link)
    return cell, q0, qa, qb


# ---------------------------------------------------------------------------- 2a: scene-change invalidation
def test_obstacle_added_invalidates_swept_cache():
    cell = _kr120()
    q0, qa, qb = _kr120_sweep(20.0)
    T = cell.fk(q0)

    v1 = cell.in_collision_swept(qa, qb)
    assert v1 is False and len(cell._swept_cache) >= 1
    assert v1 is _uncached(cell, qa, qb)

    cell.add_box_obstacle("wall", (0.6, 0.04, 0.6), (T[0, 3], 0.0, T[2, 3]))
    v2 = cell.in_collision_swept(qa, qb)
    ref2 = _uncached(cell, qa, qb)
    assert v2 is True and v2 is ref2


def test_obstacle_moved_invalidates_swept_cache():
    cell = _kr120()
    q0, qa, qb = _kr120_sweep(20.0)
    T = cell.fk(q0)
    cell.add_box_obstacle("wall", (0.6, 0.04, 0.6), (T[0, 3], 0.0, T[2, 3]))

    v1 = cell.in_collision_swept(qa, qb)
    assert v1 is True and len(cell._swept_cache) >= 1
    assert v1 is _uncached(cell, qa, qb)

    _move_obstacle(cell, "wall", (T[0, 3], 5.0, T[2, 3]))
    v2 = cell.in_collision_swept(qa, qb)
    ref2 = _uncached(cell, qa, qb)
    assert v2 is False and v2 is ref2


def test_margin_change_invalidates_swept_cache_and_keys_margin():
    cell = _kr120()
    q0, qa, qb = _kr120_sweep(5.0)
    T = cell.fk(q0)
    cell.add_box_obstacle("near_box", (0.10, 0.10, 0.10), (T[0, 3] + 0.05, 0.0, T[2, 3]))
    found = False
    for dx in np.linspace(0.05, 0.50, 19):
        _move_obstacle(cell, "near_box", (T[0, 3] + dx, 0.0, T[2, 3]))
        if (not cell.in_collision_swept(qa, qb, margin=0.0)) and cell.in_collision_swept(qa, qb, margin=0.12):
            found = True
            break
    assert found

    cell.drop_contact_managers()
    v1 = cell.in_collision_swept(qa, qb, margin=0.0)
    assert v1 is False and len(cell._swept_cache) == 1
    k0 = next(iter(cell._swept_cache))

    v2 = cell.in_collision_swept(qa, qb, margin=0.12)
    assert len(cell._swept_cache) == 1
    k1 = next(iter(cell._swept_cache))
    ref2 = _uncached(cell, qa, qb, margin=0.12)
    assert v2 is True and v2 is ref2
    # Defense in depth: float(margin) itself is part of skey (not relying solely on _stale rebuild)
    assert k0 != k1 and 0.12 in k1

    v3 = cell.in_collision_swept(qa, qb, margin=0.0)
    assert v3 is False and v3 is _uncached(cell, qa, qb, margin=0.0)


def test_body_clearance_change_invalidates_swept_cache():
    cell = _kr120()
    q0, qa, qb = _kr120_sweep(5.0)
    T = cell.fk(q0)
    clr = {("arm", "table"): 120.0, ("spindle", "table"): 120.0}
    cell.add_box_obstacle("turntable", (0.10, 0.10, 0.10), (T[0, 3] + 0.05, 0.0, T[2, 3]))
    found = False
    for dx in np.linspace(0.05, 0.50, 19):
        cell.set_body_clearance({})
        _move_obstacle(cell, "turntable", (T[0, 3] + dx, 0.0, T[2, 3]))
        if not cell.in_collision_swept(qa, qb):
            cell.set_body_clearance(clr)
            if cell.in_collision_swept(qa, qb):
                found = True
                break
    assert found

    cell.set_body_clearance({})
    cell.drop_contact_managers()
    v1 = cell.in_collision_swept(qa, qb)
    assert v1 is False and len(cell._swept_cache) >= 1

    cell.set_body_clearance(clr)
    v2 = cell.in_collision_swept(qa, qb)
    assert v2 is True and v2 is _uncached(cell, qa, qb)

    cell.set_body_clearance({})
    v3 = cell.in_collision_swept(qa, qb)
    assert v3 is False and v3 is _uncached(cell, qa, qb)


def test_allow_collision_invalidates_swept_cache():
    cell = _kr120()
    q0, qa, qb = _kr120_sweep(10.0)
    T = cell.fk(q0)
    cell.add_box_obstacle("wall", (0.25, 0.04, 0.25), (T[0, 3], 0.0, T[2, 3]))

    v1 = cell.in_collision_swept(qa, qb)
    assert v1 is True and len(cell._swept_cache) >= 1

    for lk in list(cell._arm_links):
        cell.allow_collision(lk, "wall", "test allow")
    v2 = cell.in_collision_swept(qa, qb)
    assert v2 is False and v2 is _uncached(cell, qa, qb)


def test_attach_tool_invalidates_swept_cache():
    cell = _kr120()
    q0, qa, qb = _kr120_sweep(15.0)
    T = cell.fk(q0)
    p_ahead = T[:3, 3] + T[:3, 2] * 0.35
    cell.add_box_obstacle("target", (0.15, 0.15, 0.15), tuple(p_ahead))

    v1 = cell.in_collision_swept(qa, qb)
    assert v1 is False and len(cell._swept_cache) >= 1

    cell.attach_tool("spindle", [(0.08, 0.0, 0.50, 0.0, 0.0)])
    v2 = cell.in_collision_swept(qa, qb)
    assert v2 is True and v2 is _uncached(cell, qa, qb)


def test_set_cutter_swap_invalidates_swept_cache():
    st = program.Station(robot="kr120")
    be = planner.make_backend(st, program.CELLS)
    be.set_tool_mode("spindle")
    qh = np.asarray(program.HOME["kr120"], dtype=float)
    qa, qb = qh.copy(), qh.copy()
    qa[0], qb[0] = qh[0] - np.radians(5.0), qh[0] + np.radians(5.0)

    B = np.asarray(be.spindle.collet_frame(), dtype=float).copy()
    B[:3, 3] /= 1000.0
    T_collet = be.cell.fk(qh) @ B
    p_bit = T_collet[:3, 3] + T_collet[:3, 2] * 0.14
    be.cell.add_box_obstacle("cutter_target", (0.08, 0.08, 0.08), tuple(p_bit))

    t_long = SimpleNamespace(
        id="long_bit", name="Long", kind="flat_end_mill", diameter=20.0,
        flute_length=40.0, shank_diameter=20.0, stickout=220.0,
        holder_diameter=50.0, holder_length=60.0, corner_radius=0.0,
        taper_angle=0.0, tip_angle=0.0, tip_diameter=0.0,
    )

    be.set_cutter(None)
    v1 = be.in_collision_swept(qa, qb)
    assert v1 is False and len(be.cell._swept_cache) >= 1

    be.set_cutter(t_long)
    v2 = be.in_collision_swept(qa, qb)
    assert v2 is True and v2 is _uncached(be.cell, qa, qb)

    be.set_cutter(None)
    v3 = be.in_collision_swept(qa, qb)
    assert v3 is False and v3 is _uncached(be.cell, qa, qb)


def test_drop_contact_managers_clears_swept_cache():
    from tesseract_robotics.tesseract_environment import ChangeJointOriginCommand

    cell = _kr120()
    q0, qa, qb = _kr120_sweep(15.0)
    T = cell.fk(q0)
    cell.add_box_obstacle("wall", (0.6, 0.04, 0.6), (T[0, 3], 0.0, T[2, 3]))

    v1 = cell.in_collision_swept(qa, qb)
    assert v1 is True and len(cell._swept_cache) >= 1

    T_far = np.eye(4)
    T_far[:3, 3] = [T[0, 3], 5.0, T[2, 3]]
    assert cell.env.applyCommand(ChangeJointOriginCommand("wall_joint", robot_mod._iso(T_far)))
    cell.drop_contact_managers()
    assert cell._swept_cache is None

    v2 = cell.in_collision_swept(qa, qb)
    assert v2 is False and v2 is _uncached(cell, qa, qb)


# ---------------------------------------------------------------------------- 2b: cache-key components & S4
def test_ext_axis_explicit_and_stored_values_key_swept_cache():
    cell, _, qa, qb = _rotary_pillar_cell()

    v1 = cell.in_collision_swept(qa, qb, ext_a=[0.0], ext_b=[0.0])
    assert v1 is True
    mgr1 = cell._mgr

    v2 = cell.in_collision_swept(qa, qb, ext_a=[math.pi], ext_b=[math.pi])
    assert cell._mgr is mgr1
    assert v2 is False and v2 is _uncached(cell, qa, qb, ext_a=[math.pi], ext_b=[math.pi])

    # Stored ext_values with ext_a=None, ext_b=None (same _mgr)
    cell.ext_values = np.array([0.0], dtype=np.float64)
    v3 = cell.in_collision_swept(qa, qb)
    assert v3 is True
    cell.ext_values = np.array([math.pi], dtype=np.float64)
    v4 = cell.in_collision_swept(qa, qb)
    assert cell._mgr is mgr1
    assert v4 is False and v4 is _uncached(cell, qa, qb)


def test_ext_axis_ea_and_eb_separately_key_swept_cache():
    """Binary-exact |eb - ea| = 0.0625 rad gives bit-identical extra=ext_sweep_bound_m, isolating ea_b and eb_b."""
    cell, q0, _, _ = _rotary_pillar_cell()

    s_away = cell.ext_sweep_bound_m(q0, [0.375], [0.4375])
    s_into = cell.ext_sweep_bound_m(q0, [0.375], [0.3125])
    assert s_away == s_into

    # Isolate eb_b: same ea=0.375 and identical extra, only eb flips clear -> hit
    mgr1 = cell._mgr
    v1 = cell.in_collision_swept(q0, q0, ext_a=[0.375], ext_b=[0.4375])
    assert v1 is False
    v2 = cell.in_collision_swept(q0, q0, ext_a=[0.375], ext_b=[0.3125])
    assert cell._mgr is mgr1
    assert v2 is True and v2 is _uncached(cell, q0, q0, ext_a=[0.375], ext_b=[0.3125])

    # Isolate ea_b: same eb=0.375 and identical extra, only ea flips clear -> hit
    v3 = cell.in_collision_swept(q0, q0, ext_a=[0.4375], ext_b=[0.375])
    assert v3 is False
    v4 = cell.in_collision_swept(q0, q0, ext_a=[0.3125], ext_b=[0.375])
    assert cell._mgr is mgr1
    assert v4 is True and v4 is _uncached(cell, q0, q0, ext_a=[0.3125], ext_b=[0.375])


def test_ext_values_stored_as_python_list_does_not_raise():
    """S4 regression: _stored_ext_problem accepts a Python list in ext_values; _swept_cast must convert via np.asarray."""
    cell, _, qa, qb = _rotary_pillar_cell()

    cell.ext_values = [0.0]
    v1 = cell.in_collision_swept(qa, qb)
    assert v1 is True and v1 is _uncached(cell, qa, qb)

    cell.ext_values = [math.pi]
    v2 = cell.in_collision_swept(qa, qb)
    assert v2 is False and v2 is _uncached(cell, qa, qb)


def test_self_step_component_keys_swept_cache():
    cell = _ur10e_spindle()
    # Arm-to-arm swept contact whose endpoints are clear and midpoint collides discretely
    qa = np.array([0.0, -1.0553, 0.9044, 2.4086, -1.4143, 0.0])
    qb = np.array([0.0, -1.0553, 0.9044, 0.0740, -2.9104, 0.0])
    assert not cell.in_collision(qa) and not cell.in_collision(qb)

    v1 = cell.in_collision_swept(qa, qb, self_step=10.0)
    assert v1 is False
    mgr1 = cell._mgr

    v2 = cell.in_collision_swept(qa, qb, self_step=0.05)
    assert cell._mgr is mgr1
    assert v2 is True and v2 is _uncached(cell, qa, qb, self_step=0.05)


def test_extra_margin_component_keys_swept_cache():
    cell = _kr120()
    q0, qa, qb = _kr120_sweep(5.0)
    T = cell.fk(q0)
    cell.add_box_obstacle("near_box", (0.10, 0.10, 0.10), (T[0, 3] + 0.05, 0.0, T[2, 3]))
    found = False
    for dx in np.linspace(0.05, 0.50, 19):
        _move_obstacle(cell, "near_box", (T[0, 3] + dx, 0.0, T[2, 3]))
        if (not cell._swept_cast(qa, qb, margin=0.0, extra=0.0)) and cell._swept_cast(qa, qb, margin=0.0, extra=0.12):
            found = True
            break
    assert found

    cell._swept_cache.clear()
    mgr1 = cell._mgr
    v1 = cell._swept_cast(qa, qb, margin=0.0, extra=0.0)
    assert v1 is False
    v2 = cell._swept_cast(qa, qb, margin=0.0, extra=0.12)
    assert cell._mgr is mgr1
    assert v2 is True and v2 is _uncached(cell, qa, qb, margin=0.0, extra=0.12)
    v3 = cell._swept_cast(qa, qb, margin=0.0, extra=0.0)
    assert v3 is False and v3 is _uncached(cell, qa, qb, margin=0.0, extra=0.0)


@needs_core
def test_prefilter_flag_keys_swept_cache(tmp_path, monkeypatch):
    from lithocam.studio.core import lc
    if not hasattr(lc, "build_part_field"):
        pytest.skip("core without build_part_field")

    cell = _kr120()
    q0, qa, qb = _kr120_sweep(5.0)
    T = cell.fk(q0)

    obj = tmp_path / "part.obj"
    verts = [(x, y, z) for x in (-100, 100) for y in (-100, 100) for z in (0, 200)]
    faces = [(1, 2, 4, 3), (5, 7, 8, 6), (1, 3, 7, 5), (2, 6, 8, 4), (1, 5, 6, 2), (3, 4, 8, 7)]
    obj.write_text("\n".join([f"v {x} {y} {z}" for x, y, z in verts] +
                             [f"f {a} {b} {c} {d}" for a, b, c, d in faces]), encoding="utf-8")
    cell.add_convex_obstacle("part", str(obj), 1e-3, xyz=(T[0, 3] + 0.8, 0.0, 0.0))

    monkeypatch.setenv("LITHOCAM_COLLISION_FIELD", "1")
    pf = collfield.attach(cell, "part")
    assert pf is not None

    v1 = cell.in_collision_swept(qa, qb)
    assert v1 is False and len(cell._swept_cache) >= 1
    mgr1 = cell._mgr

    cmgr = cell._cmgr
    orig_ct = cmgr.contactTest
    calls = []

    class _Proxy:
        def __getattr__(self, name):
            return getattr(cmgr, name)

        def contactTest(self, res, req):
            calls.append(req.type)
            return orig_ct(res, req)

    cell._cmgr = _Proxy()
    try:
        monkeypatch.setenv("LITHOCAM_COLLISION_FIELD", "0")
        v2 = cell.in_collision_swept(qa, qb)
        assert v2 is False and cell._mgr is mgr1
        assert len(calls) >= 1, "FIELD=0 reused FIELD=1 cache entry without running full contactTest"
    finally:
        cell._cmgr = cmgr
    assert v2 is _uncached(cell, qa, qb)


# ---------------------------------------------------------------------------- 2c: arm-to-arm early-True soundness
def test_arm_to_arm_only_swept_contact_does_not_early_return_true():
    cell = _ur10e_spindle()
    # Continuous cast hits arm-to-arm only (spindle vs wrist_2_link), while every discrete pose is clear
    qa = np.array([0.0, -1.0732, 1.0506, -2.1722, 1.4402, 0.0])
    qb = np.array([0.0, -1.0732, 1.0506, -1.3204, 1.5021, 0.0])
    assert not any(cell.in_collision(qa + (qb - qa) * t) for t in np.linspace(0.0, 1.0, 51))

    v1 = cell.in_collision_swept(qa, qb)
    assert v1 is False and v1 is _uncached(cell, qa, qb)
