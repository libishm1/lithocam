# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Orchestrator decision 2026-12-07 (merge of tool-upright and ursim-check, open question d): the arm-configuration
read-back (link_limits.readback_branch) does not refuse a legitimate Cartesian cut (UR movel p[..]: ursim's short cut
under 100 um, the wire saw). With the robot, each Cartesian target's planned joints must be on the configuration of
the motion before it (the controller keeps it on a linear move); only a real configuration change refuses. A pose
target on a link (not a cut) and movej p[..] stay refused; without the robot only a cut's movep passes (the rule
before). The dome and the wire-saw posts are covered end to end in test_post_gate, test_studio_dome_demo and
test_ur_short_movep."""
import numpy as np
import pytest

from lithocam import post
from lithocam.studio import link_limits as LL
from lithocam.studio import program

HOME = np.asarray([0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])


def _recs(q1, cut=True):
    robot = program.load_robot("ur10e")
    return robot, [post.Rec("start", {"name": "P"}), post.Rec("movej", {"q": HOME.tolist()}),
                   post.Rec("movel", {"q": list(q1), "pose": robot.tcp(np.asarray(q1)).tolist(), "cut": cut}),
                   post.Rec("end")]


def _text(kind):
    return "def P():\n  movej([0, -1.5708, 1.5708, -1.5708, -1.5708, 0], a=1.0, v=0.5)\n" \
           "  {}(p[0.5, 0.1, 0.3, 0.0, 3.14, 0.0], a=0.5, v=0.1, r=0.0)\nend\n".format(kind)


def test_a_cartesian_cut_on_the_same_configuration_passes_as_movel_and_movep():
    q1 = HOME + np.radians([2.0, 1.0, -1.0, 0.5, 0.5, 3.0])
    robot, recs = _recs(q1)
    for kind in ("movel", "movep"):
        assert LL.readback_branch(recs, _text(kind), "urscript", robot) is None, kind


def test_a_real_configuration_change_is_refused():
    q1 = HOME.copy()
    q1[4] = -q1[4]                                  # the wrist flipped: axis 5 through 0
    robot, recs = _recs(q1)
    for kind in ("movel", "movep"):
        why = LL.readback_branch(recs, _text(kind), "urscript", robot)
        assert why and "configuration" in why, (kind, why)


def test_pose_targets_off_a_cut_and_without_the_robot_keep_the_old_rule():
    q1 = HOME + np.radians([2.0, 1.0, -1.0, 0.5, 0.5, 3.0])
    robot, recs = _recs(q1, cut=False)
    assert "not a cut" in LL.readback_branch(recs, _text("movel"), "urscript", robot)   # a link as a pose target
    robot, recs = _recs(q1)
    assert "re-solves" in LL.readback_branch(recs, _text("movej"), "urscript", robot)  # movej p[..]: a re-solve
    assert "re-solves" in LL.readback_branch(recs, _text("movel"), "urscript", None)   # no robot: movep only
    assert LL.readback_branch(recs, _text("movep"), "urscript", None) is None


@pytest.mark.parametrize("bad", [np.nan])
def test_a_target_without_planned_joints_is_not_proven(bad):
    robot, recs = _recs(HOME + 0.01)
    recs[2] = post.Rec("movel", dict(recs[2].data, q=[bad] * 6))
    assert LL.readback_branch(recs, _text("movel"), "urscript", robot) is not None
