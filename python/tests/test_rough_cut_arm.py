# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""O71 (owner 2026-11-30): every roughing cut sample is checked, the robot's links and the rigid tool bodies (not the
cutting part), against the stone after the setup with the clearances in use (statue_ops.rough_end_check). A cut that
fails is marked not reached (left out, as a cut the robot cannot reach); the ends keep their own checks."""
import numpy as np

from lithocam.studio import statue_ops as SO


class _Robot:
    dof = 2

    def tcp_many(self, Q):
        return np.asarray(Q, float)


class _Guard:
    """A stone guard stand-in: joint row q = (body margin, arm margin) in mm; the ends and motions are clear."""

    robot = _Robot()

    def _part_poses_many(self, T, E):
        return T, np.zeros_like(T)

    def gaps_at(self, tips, axes):
        m = np.asarray(tips, float)[:, 0]
        return m, m, np.zeros(len(m), int)

    def arm_gaps(self, Q, E):
        m = np.asarray(Q, float)[:, 1]
        return m, m + 10.0, ["link_4"] * len(m)

    def hits(self, Q, E):
        return np.zeros(len(Q), bool)

    def _arm_swept(self, qa, qb, ea, eb):
        return False


def test_a_cut_with_a_link_inside_the_clearance_is_not_reached():
    kinds = ["rapid", "plunge", "feed", "feed", "feed", "rapid"]
    # the last cut: link_4 5.2 mm inside the 10 mm arm clearance (setup 5 of the record, margin -5.2)
    qs = [[50.0, 50.0], [3.0, 40.0], [3.0, 12.0], [-1.0, 30.0], [3.0, -5.2], [50.0, 50.0]]
    oks = [True] * 6
    g = _Guard()
    rep = SO.rough_end_check(g, g, kinds, qs, oks, np.zeros(6))
    assert oks == [True, True, True, False, False, True]
    assert rep["cut_body"] == 1 and rep["cut_arm"] == 1
    assert rep["leadin_start"] == rep["retract_end"] == rep["arm_leadin"] == rep["arm_retract"] == 0


def test_cuts_not_reached_already_are_not_counted_again():
    kinds = ["plunge", "feed", "feed"]
    qs = [[3.0, -1.0], [3.0, -1.0], [3.0, 1.0]]
    oks = [True, False, True]
    g = _Guard()
    rep = SO.rough_end_check(g, g, kinds, qs, oks, np.zeros(3))
    assert oks == [False, False, True] and rep["cut_arm"] == 1 and rep["cut_body"] == 0
