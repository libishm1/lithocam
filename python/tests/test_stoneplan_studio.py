# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Stone planning steps in the catalogue and the Session API (docs/STONE_PLANNING.md)."""
import numpy as np
import pytest

from lithocam.studio import catalog
from lithocam.studio.stoneplan_steps import STONEPLAN_IDS


def test_catalogue_has_the_planning_steps():
    for k in STONEPLAN_IDS:
        s = catalog.BY_ID[k]
        assert s.category == "Stone" and s.status == "partial"


def _session():
    api = pytest.importorskip("lithocam.studio.api")
    try:
        s = api.Session("ur10e", material="granite")
    except Exception as e:                                    # pragma: no cover - needs the robot cells
        pytest.skip("no session: {}".format(e))
    s.set_stock(0, 2000, 0, 1500, 0, 1000)
    return api, s


def test_plan_steps_through_the_api():
    api, s = _session()
    r = s.plan("slab_plan", thickness=40.0, kerf=5.0, fractures="1000,750,500,85,90")
    assert r["report"]["slabs"] > 0 and r["moves"]
    r = s.plan("guillotine_plan", block="600,500,400", kerf=8.0, beds="500,5,90", grid=10)
    assert r["report"]["blocks"] > 0 and r["report"]["separable"] == 1.0
    r = s.plan("block_cut_plan", block="600,500,400", psi_max=30.0, psi_step=15.0,
               fractures="1000,750,500,80,45")
    assert r["report"]["intact"] > 0
    pytest.importorskip("pyclipper")
    r = s.plan("nest_slab", parts="400x300, 300x300, 500x200", spacing=5.0, defects="900,600,1000,700")
    assert r["report"]["placed"] == 3 and r["report"]["valid"]
    with pytest.raises(api.ApiError):
        s.plan("slab_plan", thicknes=3)
    with pytest.raises(api.ApiError):
        s.plan("nope")


def test_joint_sets_and_kinematics_through_the_api():
    api, s = _session()
    from lithocam.stoneplan.joints import synthetic_jointed_cloud
    P = synthetic_jointed_cloud(((60.0, 90.0),), size=400.0, spacing=150.0, density=12.0, noise=0.3, seed=1)
    r = s.joint_sets(P)
    assert any(abs(x["dip"] - 60) < 2 and abs(x["dipdir"] - 90) < 2 for x in r["sets"])
    k = s.kinematic_screen([40], [90], 70, 90, 30)
    assert k["planar"][0]["feasible"]


def test_piece_equilibrium_needs_a_sourced_or_given_friction():
    api, s = _session()
    from lithocam.stoneplan.equilibrium import box_tris, sourced_friction
    piece = box_tris(0, 0, 0, 400, 300, 200)
    sup = [np.array([(0, 0, 0), (400, 0, 0), (400, 300, 0), (0, 300, 0)], float)]
    r = s.piece_equilibrium(piece, sup, mu=0.5, density=2700.0)
    assert r["stable"] and r["certified"]
    if sourced_friction("granite") is None:
        with pytest.raises(api.ApiError):
            s.piece_equilibrium(piece, sup, density=2700.0)
