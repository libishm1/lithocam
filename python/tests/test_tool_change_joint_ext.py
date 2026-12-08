# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Joint motions with a manual tool change: the guards also check the tip length_tolerance_mm further along the tool
axis (studio.toolchange.LengthToleranceGuard); without tool_change nothing changes."""
import numpy as np

from lithocam.studio import toolchange


class _Robot:
    """One joint: the flange at height q (m), tool pointing down (TCP +z = world -z)."""
    dof = 1

    def __init__(self):
        T = np.eye(4)
        self.tcp_offset = T

    def tcp_many(self, Q):
        Q = np.asarray(Q, float).reshape(-1, 1)
        out = np.repeat(np.eye(4)[None], len(Q), axis=0)
        out[:, :3, :3] = np.diag([1.0, -1.0, -1.0])
        out[:, 2, 3] = Q[:, 0]
        return out @ self.tcp_offset


class _Guard:
    """The stone top at floor_mm: a tip below it is a contact."""

    def __init__(self, robot, floor_mm):
        self.robot, self.floor = robot, float(floor_mm)
        self.inner = None

    def hits(self, Q, E):
        return self.robot.tcp_many(Q)[:, 2, 3] * 1000.0 < self.floor

    def joint_moves_hit(self, QA, QB, EA, EB):
        return self.hits(QA, EA) | self.hits(QB, EB)

    def in_collision(self, q, e1=None):
        return bool(self.hits([q], [0.0])[0])

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        return bool(self.joint_moves_hit([qa], [qb], [0.0], [0.0])[0])


class _Station:
    def __init__(self, tc):
        self.tool_change = tc


TC = {"mode": "manual", "change_pose": "home", "measure": "manual", "length_tolerance_mm": 0.5}


def test_extension_from_the_station_only_with_a_tool_change():
    assert toolchange.joint_check_extension_mm(_Station(None)) == 0.0
    assert toolchange.joint_check_extension_mm(_Station(TC)) == 0.5
    bad = dict(TC)
    del bad["length_tolerance_mm"]
    assert toolchange.joint_check_extension_mm(_Station(bad)) == 0.0   # already TOOLCHANGE_SETTINGS_INVALID


def test_clearance_under_the_tolerance_is_a_contact_more_is_clear():
    r = _Robot()
    q = [0.1003]                                   # tip 0.3 mm above the stone top at 100 mm
    g = _Guard(r, 100.0)
    assert not g.in_collision(q)
    ext = toolchange.extended_backend(g, r, 0.5)
    assert isinstance(ext, toolchange.LengthToleranceGuard)
    assert ext.in_collision(q)
    assert ext.in_collision_swept([0.2], q)
    assert bool(ext.joint_moves_hit([[0.2]], [q], [0.0], [0.0])[0])
    assert toolchange.moves_hit_extended(g, r, 0.5, [[0.2]], [q], [0.0], [0.0])[0]
    assert np.allclose(r.tcp_offset, np.eye(4))   # the TCP is restored
    g2 = _Guard(r, 99.4)                           # the stone 0.6 mm lower: clears by 0.9 > 0.5 mm
    ext2 = toolchange.extended_backend(g2, r, 0.5)
    assert not ext2.in_collision(q)
    assert not ext2.in_collision_swept([0.2], q)


def test_no_extension_leaves_the_backend_alone():
    r = _Robot()
    g = _Guard(r, 100.0)
    assert toolchange.extended_backend(g, r, 0.0) is g
    assert toolchange.extended_backend(object(), r, 0.5).__class__ is object   # no guard: the cell only
    assert not toolchange.moves_hit_extended(g, r, 0.0, [[0.1003]], [[0.1003]], [0.0], [0.0]).any()


def test_setattr_goes_to_the_inner_guard():
    r = _Robot()
    g = _Guard(r, 100.0)
    ext = toolchange.LengthToleranceGuard(g, r, 0.5)
    ext.floor = 50.0
    assert g.floor == 50.0 and not ext.in_collision([0.1003])
