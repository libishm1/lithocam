# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""post_validator.swept_pass on a wire tool before any spindle tool (rc suite 2026-12-07): the wire keeps the cutter
in force, which is the "unset" mark until a spindle tool is mounted; reading that mark as a cutter raised TypeError
(must be real number, not str) and no wire plan with a cutter-capable backend posted (S3: a crash refusing valid
programs). The wire rows are cast, the clear ones read clear and a contact reads as a hit."""
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post  # noqa: E402
from lithocam.studio import post_validator as PV  # noqa: E402
from lithocam.studio import program  # noqa: E402


class _Backend:
    """A cutter-capable backend with a continuous check: contact on any move that turns axis 1 past `hit_rad`."""
    checks_collision = True

    def __init__(self, hit_rad=None):
        self.hit_rad, self.cutters, self.modes = hit_rad, [], []

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        return self.hit_rad is not None and max(float(qa[0]), float(qb[0])) > self.hit_rad

    def set_cutter(self, *a):
        self.cutters.append(a)

    def cutter_state(self):
        return None

    def set_tool_mode(self, m):
        self.modes.append(m)


def _records(q0, q1):
    wire = SimpleNamespace(id="WIRE", kind=lc.ToolKind.DiamondWire)
    recs = [post.Rec("start", {"name": "w"}), post.Rec("tool", {"id": "WIRE", "tcp": np.eye(4).tolist()}),
            post.Rec("movej", {"q": list(q0)}), post.Rec("movej", {"q": list(q1)}), post.Rec("end")]
    return recs, {"WIRE": wire}


def test_a_wire_tool_before_any_spindle_tool_is_cast_not_a_crash():
    st = program.Station(robot="ur10e")
    robot = program.load_robot("ur10e")
    q0 = np.asarray(program.HOME["ur10e"], float)
    q1 = q0.copy()
    q1[0] += 0.3
    recs, tools = _records(q0, q1)
    out = PV.swept_pass(st, recs, robot, _Backend(), tools)
    assert out["checked"] == 1 and out["hits"] == [] and out["unproven"] == [], out
    be = _Backend(hit_rad=float(q0[0]) + 0.1)
    out = PV.swept_pass(st, _records(q0, q1)[0], robot, be, tools)
    assert out["hits"] == [3] and out["unproven"] == [], out
    assert be.cutters == [] and be.modes == ["wire"]       # the spindle's cutter is never mounted for the wire
