# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
"""Dip / dip direction with the 180 deg fix, and the kinematic screen (from Frahan KinematicAnalysisTests)."""
import math

import numpy as np
import pytest

from lithocam.stoneplan import orientation as O


def up_normal(dip, dd):
    d, a = math.radians(dip), math.radians(dd)
    return np.array([math.sin(d) * math.sin(a), math.sin(d) * math.cos(a), math.cos(d)])


def az_err(a, b):
    return abs((a - b + 540.0) % 360.0 - 180.0)


def test_plane_dipping_30_toward_east_is_030_090():
    """THE pinned absolute case: z = -tan(30) x descends toward east, so its dip direction is 090 (Frahan returned
    270, the pole trend)."""
    n = np.array([math.tan(math.radians(30)), 0.0, 1.0])
    assert O.dip_dipdir(n) == pytest.approx((30.0, 90.0), abs=1e-9)
    assert O.dip_dipdir(-n)[1] == pytest.approx(90.0, abs=1e-9)
    # the old formula atan2(px, py) of the lower-hemisphere pole gives 270 for the same plane
    p = O.lower_hemisphere(n)
    assert (math.degrees(math.atan2(p[0], p[1])) + 360) % 360 == pytest.approx(270.0)
    assert O.pole_trend_plunge(n) == pytest.approx((270.0, 60.0))


@pytest.mark.parametrize("dd,name", [(0, "N"), (90, "E"), (180, "S"), (270, "W")])
def test_compass_planes(dd, name):
    # build the plane from a point set: a line descending toward `dd` lies in it
    v = O.dip_vector(45.0, dd)
    h = np.cross(v, [0, 0, 1.0])
    n = np.cross(h, v)
    assert O.dip_dipdir(n) == pytest.approx((45.0, dd % 360), abs=1e-9), name
    assert v[2] < 0


def test_random_round_trip_seeded():
    rng = np.random.default_rng(20261114)
    for _ in range(5000):
        dip, dd = rng.uniform(1, 89), rng.uniform(0, 360)
        n = up_normal(dip, dd) * (1 if rng.random() < 0.5 else -1)
        gd, gdd = O.dip_dipdir(n)
        assert gd == pytest.approx(dip, abs=1e-7) and az_err(gdd, dd) < 1e-7
        p = O.normal_from_dip_dipdir(dip, dd)
        assert p[2] <= 0 and abs(abs(p @ up_normal(dip, dd)) - 1) < 1e-12
        assert abs(O.dip_vector(dip, dd) @ up_normal(dip, dd)) < 1e-12
        assert np.allclose(O.lower_hemisphere(n), O.lower_hemisphere(-n))


def test_strike_right_hand_rule():
    assert O.strike(90.0) == 0.0 and O.strike(0.0) == 270.0


def test_intersection_symmetric_planes_horizontal():
    # Frahan KinematicAnalysisTests: 30/000 and 30/180 meet in a horizontal E-W line (trend reported in [0, 180))
    pl, tr = O.intersection(30, 0, 30, 180)
    assert pl == pytest.approx(0.0, abs=1e-9) and tr == pytest.approx(90.0)


def test_intersection_identical_planes_degenerate():
    assert O.intersection(45, 90, 45, 90) == (0.0, 0.0)


def test_intersection_ranges_and_wedge_trend_absolute():
    pl, tr = O.intersection(60, 45, 35, 200)
    assert 0 <= pl <= 90 and 0 <= tr < 360
    # two planes symmetric about east, both dipping 60: the wedge line plunges toward EAST (trend 090)
    pl, tr = O.intersection(60, 45, 60, 135)
    assert tr == pytest.approx(90.0, abs=1e-9)
    assert pl == pytest.approx(math.degrees(math.atan(math.tan(math.radians(60)) * math.cos(math.radians(45)))))


def test_kinematic_planar_sliding_needs_daylighting_set():
    # face 70/090, joints 40/090 (daylight, > friction 30) and 40/270 (dips into the face)
    r = O.kinematic_screen([40, 40], [90, 270], 70, 90, 30)
    assert r["planar"][0]["feasible"] and not r["planar"][1]["feasible"]
    # an 80/270 set dips steeply into the face: flexural toppling (90 - 80) <= (70 - 30)
    r = O.kinematic_screen([80], [270], 70, 90, 30)
    assert r["toppling"][0]["feasible"]


def test_kinematic_friction_required():
    with pytest.raises(ValueError):
        O.kinematic_screen([40], [90], 70, 90, None)
