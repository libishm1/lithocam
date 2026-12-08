# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Touch is a hit for the enclosure bodies (audit 2026-12-07): enclosure.BodyCheck uses the cell's closed-set rule
(robot.TOUCH_TOL_MM): a Bullet distance at or under the body's clearance plus the touch tolerance is a violation, and
every contact margin carries the tolerance so such a pair is reported at all. Until 2026-12-07 the margins were the
clearance (plus the near-miss band) and the verdict was distance < clearance. Every enclosure value is EXAMPLE data."""
import pytest

np = pytest.importorskip("numpy")

from lithocam.studio import enclosure  # noqa: E402

W = "EXAMPLE"


def test_the_body_rule_is_the_closed_set_with_the_touch_tolerance():
    from lithocam.robot import TOUCH_TOL_MM
    assert enclosure.is_body_hit(50.0, 50.0)                              # at the clearance
    assert enclosure.is_body_hit(50.0 + TOUCH_TOL_MM, 50.0)               # at clearance + tolerance
    assert not enclosure.is_body_hit(50.0 + TOUCH_TOL_MM + 0.01, 50.0)
    assert enclosure.is_body_hit(0.0, 0.0) and enclosure.is_body_hit(0.2, 0.0)   # clearance 0: touching is a hit
    assert enclosure.is_body_hit(-3.0, 0.0)


def _backend(st):
    pytest.importorskip("tesseract_robotics")
    try:
        from lithocam.studio.core import lc  # noqa: F401
    except ImportError:
        pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE")
    from lithocam import cellscene
    from lithocam.studio import planner
    be = planner.make_backend(st, enclosure_cells())
    if be is None:
        pytest.skip("collision checks need tesseract-robotics")
    be.set_tool_mode("spindle")
    errs, _ = cellscene.prepare(be, st)
    assert errs == [], errs
    return be


def enclosure_cells():
    from lithocam.studio import program
    return program.CELLS


def _box(clearance):
    from lithocam.studio import program
    q0 = np.asarray(program.HOME["ur10e"], float)
    p = program.load_robot("ur10e").link_transforms(q0)["tool0"][:3, 3] * 1000.0
    return q0, {"name": "bench", "type": "load_station", "shape": "box", "size_mm": [400, 400, 200],
                "origin": {"xyz": [p[0], p[1], p[2] - 450.0], "rpy": [0, 0, 0]}, "clearance_mm": clearance,
                "source": W}


def _check(clearance, band=None):
    from lithocam.studio import program
    q0, box = _box(clearance)
    encl = {"bodies": [box]}
    if band is not None:
        encl["near_miss_mm"] = band
    st = program.Station(robot="ur10e", enclosure=encl)
    bc = enclosure.BodyCheck(_backend(st), enclosure.settings(st))
    assert bc.ok
    return bc, q0[None]


def test_a_body_within_the_touch_tolerance_beyond_its_clearance_is_a_violation():
    """The least distance d from the arm to a bench at the home pose (a 400 mm band reports it). A clearance 0.1 mm
    under d (d within the touch tolerance beyond it) is a violation: reported by the margins and refused by the verdict
    (contact). A clearance 0.1 mm beyond the tolerance under d is clear."""
    from lithocam.robot import TOUCH_TOL_MM
    probe, Q = _check(0.0, band=400.0)
    d = min(x[3] for x in probe.path(Q) if x[5] == "sampled")
    assert d > 1.0, d
    near, _ = _check(d - 0.1)
    rec = [x for x in near.path(Q) if x[5] == "sampled"]
    assert rec and min(x[3] for x in rec) > rec[0][4], rec      # the distance is above the clearance ...
    assert near.contact(Q)                                       # ... and still a hit (closed set + tolerance)
    far, _ = _check(d - TOUCH_TOL_MM - 0.1)
    assert not far.contact(Q)
