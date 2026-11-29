# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.collfield: the distance-field prefilter never changes a Tesseract answer and never proves a pose free
whose part pair Tesseract reports in contact (docs/COLLISION.md). The large soundness runs (relief UR10e and KR120,
statue IRB 6700) are in outputs/2026-11-16/speed_collision/soundness.py; this is the small regression form."""
import math
import os

import numpy as np
import pytest

from lithocam import collfield
from needs_core import needs_core  # noqa: E402


def _inside_capsule(P, a, b, r):
    ab = b - a
    L2 = float(ab @ ab)
    s = np.clip(((P - a) @ ab) / L2, 0, 1) if L2 > 0 else np.zeros(len(P))
    return np.sqrt((((a + s[:, None] * ab) - P) ** 2).sum(1)) <= r + 1e-9


def test_bounding_capsule_contains_points():
    rng = np.random.default_rng(1)
    for _ in range(50):
        P = rng.normal(0, 1, (200, 3)) * rng.uniform(0.1, 3, 3) + rng.normal(0, 5, 3)
        a, b, r = collfield.bounding_capsule(P)
        assert _inside_capsule(P, a, b, r).all()


@pytest.mark.parametrize("R,L", [(17.5, 28.0), (35.0, 190.0), (40.0, 12.0), (10.0, 35.0), (5.0, 400.0)])
def test_cylinder_cover_contains_cylinder(R, L):
    rng = np.random.default_rng(2)
    n = 20000
    t = rng.uniform(0, 2 * math.pi, n)
    rho = R * np.sqrt(rng.uniform(0, 1, n))
    rho[: n // 4] = R                                        # side surface
    z = rng.uniform(-L / 2, L / 2, n)
    z[n // 4: n // 2] = rng.choice([-L / 2, L / 2], n // 4)   # end faces
    P = np.c_[rho * np.cos(t), rho * np.sin(t), z]
    cover = collfield.cylinder_cover(-L / 2, L / 2, R)
    inside = np.zeros(n, bool)
    for za, zb, r in cover:
        inside |= _inside_capsule(P, np.array([0, 0, za]), np.array([0, 0, zb]), r)
    assert inside.all()
    # the cover overshoots a flat end by less than one radius (a single capsule overshoots by R)
    tip = max(zb + r for za, zb, r in cover)
    assert tip - L / 2 < R


@pytest.mark.parametrize("R,L,t", [(17.5, 28.0, 6.0), (35.0, 52.0, 6.0), (40.0, 12.0, 6.0), (80.0, 330.0, 15.0),
                                   (3.0, 50.0, 6.0)])
def test_cylinder_ball_cover(R, L, t):
    rng = np.random.default_rng(6)
    n = 40000
    th = rng.uniform(0, 2 * math.pi, n)
    rho = R * np.sqrt(rng.uniform(0, 1, n))
    rho[: n // 4] = R
    z = rng.uniform(-L / 2, L / 2, n)
    z[n // 4: n // 2] = rng.choice([-L / 2, L / 2], n // 4)
    P = np.c_[rho * np.cos(th), rho * np.sin(th), z]
    balls = np.asarray(collfield.cylinder_ball_cover(R, L / 2, t))
    d = np.sqrt(((P[:, None, :] - balls[None, :, :3]) ** 2).sum(2)) <= balls[None, :, 3] + 1e-9
    assert d.any(1).all()
    # overshoot beyond the flat ends stays small
    assert (balls[:, 2] + balls[:, 3]).max() - L / 2 <= max(0.75 * t, 2.3 * min(t, R / 2)) + 1e-9


def _relief_backend(tmp_path):
    tess = pytest.importorskip("tesseract_robotics")  # noqa: F841
    from lithocam.studio import planner, program, spindles
    from lithocam.studio.core import lc
    if not hasattr(lc, "build_part_field"):
        pytest.skip("core without build_part_field")
    rng = np.random.default_rng(3)
    n = 64
    x = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, x)
    H = 15 + 12 * np.sin(6 * X) * np.cos(5 * Y) + rng.normal(0, 0.5, (n, n))
    npz = tmp_path / "relief.npz"
    np.savez(npz, heights=H, width_mm=np.float64(200.0), relief_mm=np.float64(30.0), base_mm=np.float64(20.0))
    obj = str(tmp_path / "tiles.obj")
    planner._write_pieces_obj(obj, planner.relief_collision_tiles(str(npz), 10.0))
    work = np.eye(4)
    work[:3, 3] = [0.55, -0.1, 0.0]
    sp = spindles.PRESETS["cm_pds"]
    be = planner.CellBackend("ur10e", program.CELLS, sp, obj, work, None, part_convex=True)
    be.set_tool_mode("spindle")
    return be, work, sp, program


@needs_core
def test_prefilter_equals_tesseract(tmp_path, monkeypatch):
    be, work, sp, program = _relief_backend(tmp_path)
    from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                        ContactTestType_ALL)
    cell = be.cell
    assert cell.part_field is not None
    tcp = sp.tcp(40.0)
    rng = np.random.default_rng(4)
    poses = []
    for _ in range(60):
        p = [rng.uniform(20, 180), rng.uniform(20, 180), rng.uniform(30, 90)]
        T = program.down_pose(work, p) @ np.linalg.inv(tcp)
        sols = cell.ik(T)
        if sols:
            poses.append(sols[0])
    assert len(poses) > 20
    Q = [q + rng.normal(0, s, 6) for q in poses for s in (0.0, 0.03, 0.08, 0.15)]
    stats = {"proven": 0, "contacts": 0}
    for q in Q:
        monkeypatch.setenv("LITHOCAM_COLLISION_FIELD", "0")
        old = be.in_collision(q)
        monkeypatch.setenv("LITHOCAM_COLLISION_FIELD", "1")
        new = be.in_collision(q)
        assert old == new
        cell._solver.setState(cell.joint_names, np.asarray(q, float))
        st = cell._solver.getState()
        proven = cell.part_field.proven(st)
        m = cell._mgr
        m.setCollisionObjectsTransform(st.link_transforms)
        r = ContactResultMap()
        m.contactTest(r, ContactRequest(ContactTestType_ALL))
        v = ContactResultVector()
        r.flattenMoveResults(v)
        part = any("part" in (str(v[i].link_names[0]), str(v[i].link_names[1])) for i in range(len(v)))
        assert not (proven and part), "the field proved a pose free that touches the part"
        stats["proven"] += proven
        stats["contacts"] += part
    assert stats["proven"] > len(Q) // 4 and stats["contacts"] > 0, stats
    for k in range(0, len(Q) - 1, 3):
        monkeypatch.setenv("LITHOCAM_COLLISION_FIELD", "0")
        old = be.in_collision_swept(Q[k], Q[k + 1])
        monkeypatch.setenv("LITHOCAM_COLLISION_FIELD", "1")
        assert be.in_collision_swept(Q[k], Q[k + 1]) == old
    assert collfield.COUNTS["discrete_proven"] > 0


@needs_core
def test_many_equals_single(tmp_path, monkeypatch):
    """in_collision_many (batch field proofs; safe-ball certificates on a smooth path) gives the answers of
    in_collision with the prefilter off, pose by pose; wrap variants hit the pose cache."""
    be, work, sp, program = _relief_backend(tmp_path)
    cell = be.cell
    tcp = sp.tcp(40.0)
    rng = np.random.default_rng(5)
    ends = []
    for p in ([30, 30, 60], [170, 160, 45], [100, 40, 10], [60, 170, 30]):
        sols = cell.ik(program.down_pose(work, p) @ np.linalg.inv(tcp))
        assert sols
        ends.append(sols[0])
    path = np.vstack([a + (b - a) * t for a, b in zip(ends[:-1], ends[1:]) for t in np.linspace(0, 1, 150)])
    noisy = path + rng.normal(0, 0.05, path.shape) * (rng.random(len(path)) < 0.3)[:, None]
    monkeypatch.setenv("LITHOCAM_COLLISION_FIELD", "0")
    ref_p = np.array([be.in_collision(q) for q in path])
    ref_n = np.array([be.in_collision(q) for q in noisy])
    monkeypatch.setenv("LITHOCAM_COLLISION_FIELD", "1")
    collfield.COUNTS.clear()
    assert (be.in_collision_many(path, certify=True) == ref_p).all()
    assert collfield.COUNTS["certified_skips"] > 0
    assert (be.in_collision_many(noisy, certify=True) == ref_n).all()
    cell.part_field.cache.clear()
    assert (be.in_collision_many(noisy, certify=False) == ref_n).all()
    wrapped = noisy.copy()
    wrapped[:, 5] += 2 * np.pi
    collfield.COUNTS.clear()
    assert (be.in_collision_many(wrapped, certify=False) == ref_n).all()
    assert collfield.COUNTS["pose_cache_hits"] == len(noisy)
    assert ref_n.any() and not ref_n.all()


@needs_core
def test_switch_off_skips_prefilter(tmp_path, monkeypatch):
    be, work, sp, program = _relief_backend(tmp_path)
    monkeypatch.setenv("LITHOCAM_COLLISION_FIELD", "0")
    collfield.COUNTS.clear()
    be.in_collision(np.radians([0, -90, 90, -90, -90, 0]))
    assert collfield.COUNTS["discrete_proven"] + collfield.COUNTS["discrete_fallback"] == 0
    assert os.environ["LITHOCAM_COLLISION_FIELD"] == "0"
