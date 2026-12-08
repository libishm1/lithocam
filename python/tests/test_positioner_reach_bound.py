"""O98 on a tilted positioner plate: StockGuard._table_reach (the bound _arm_swept and arm_moves_hit use for how far any arm
point moves in the part frame per radian of table turn) must bound the true displacement for the positioner's TILTED turn
axis, and the turning assembly (plate rim, a tall part) must stay inside it too. Dense sampling over random arm poses, E2
steps of 1 and 15 deg, DKP750-2 HW at tilts 0, 30, 60, 90 and KP2-HV2600 HW at 0, 60, 120. The measured ratio true / bound
is printed (pytest -s) and must be neither above 1 nor vacuous."""
import math

import numpy as np
import pytest

pytest.importorskip("lithocam.studio.core")
pytest.importorskip("tesseract_robotics")

from lithocam import positioner as pz  # noqa: E402
from lithocam.robot import Cell  # noqa: E402
from lithocam.sdfstock import SdfStock  # noqa: E402
from lithocam.studio import positioner_plan as pp, program, stock_guard as SG  # noqa: E402

CASES = [("DKP750-2 HW", t) for t in (0.0, 30.0, 60.0, 90.0)] + [("KP2-HV2600 HW", t) for t in (0.0, 60.0, 120.0)]
FLOAT_MARGIN = 1e-9                     # relative; plus 1e-6 mm absolute
TALL_PART_MM = 1000.0                   # EXAMPLE tall part standing on the plate (bounding cylinder radius 300 mm)


def _guard(model, tilt):
    st = program.Station(robot="kr120", positioner={"model": model, "driven": "e1e2", "tilt_deg": tilt,
                                                    "cable": {"tilt": {"no_cable": True, "turned_by": "operator"},
                                                              "turn": {"no_cable": True, "turned_by": "operator"}}})
    eff = pp.effective_station(st)
    robot = program.load_robot("kr120")
    caps = SG.arm_capsules(Cell("kr120"), robot)
    box = SdfStock.from_box([-20.0, -20.0, 0.0], [20.0, 20.0, 40.0], 6.0)
    mdl = SG.StockModel(box.sdf, box.origin, box.cell, box.band)
    g = SG.StockGuard(None, robot, eff.work_frame(), np.eye(4), 0.0, mdl, [], {}, arm_caps=caps)
    return g, eff


def _arm_points(g, Q, E):
    Q = np.asarray(Q, float).reshape(-1, g.robot.dof)
    E = np.broadcast_to(np.asarray(E, float), (len(Q),))
    fr = g.arm.frames(Q)
    X = g._to_part(E)
    out = []
    for ln in g.arm.links:
        T = np.einsum("nij,njk->nik", X, fr[ln])
        out.append(np.einsum("nij,mj->nmi", T[:, :3, :3], g._arm_p[g._arm_sel[ln]]) + T[:, None, :3, 3])
    return np.concatenate(out, axis=1)


@pytest.mark.parametrize("model,tilt", CASES)
def test_table_reach_bounds_the_arm_displacement_on_the_tilted_plate(model, tilt, capfd):
    g, eff = _guard(model, tilt)
    rt = g._table_reach()
    lim = Cell("kr120").limits
    rng = np.random.default_rng(int(tilt) + 7)
    Q = lim[:, 0] + rng.random((400, len(lim))) * (lim[:, 1] - lim[:, 0])
    Q[:100, 1:3] = np.radians([-5.0, 5.0]) * rng.random((100, 2))        # stretched out poses: the worst radii
    worst = {}
    for dE_deg in (1.0, 15.0):
        dE = math.radians(dE_deg)
        a = _arm_points(g, Q, 0.0)
        b = _arm_points(g, Q, dE)
        true = float(np.linalg.norm(b - a, axis=2).max())
        bound = dE * rt
        assert true <= bound * (1 + FLOAT_MARGIN) + 1e-6, (model, tilt, dE_deg, true, bound)
        worst[dE_deg] = true / bound
    assert worst[15.0] > 0.15, worst                                       # not vacuous: the bound is the right order
    # the rotation axis of the derived work frame is the plate normal through the faceplate centre = the E2 axis
    W = eff.work_frame()
    F = pz.pose_matrix(eff.positioner.get("pose")) @ pz.faceplate_frame(pz.load(eff.positioner["model"]), tilt, 0.0)
    assert np.allclose(W[:3, 2], F[:3, 2], atol=1e-9) and np.allclose(W[:3, 3] * 1000.0, F[:3, 3], atol=1e-6)
    # the turning assembly: plate rim and a tall part (bounding cylinder), displacement per E2 step in the robot frame
    desc = pz.load(model)
    r_plate = desc["faceplate"]["diameter_mm"] / 2
    pts = np.array([[r_plate * math.cos(a), r_plate * math.sin(a), z] for a in np.linspace(0, 2 * math.pi, 72, endpoint=False)
                    for z in (0.0, TALL_PART_MM)] +
                   [[300.0 * math.cos(a), 300.0 * math.sin(a), z] for a in np.linspace(0, 2 * math.pi, 72, endpoint=False)
                    for z in (0.0, TALL_PART_MM)])
    dE = math.radians(15.0)
    Rz = np.array([[math.cos(dE), -math.sin(dE), 0], [math.sin(dE), math.cos(dE), 0], [0, 0, 1]])
    true_asm = float(np.linalg.norm(pts @ Rz.T - pts, axis=1).max())
    assert true_asm <= dE * rt * (1 + FLOAT_MARGIN)
    print("{} tilt {:g}: arm true/bound {:.3f} (1 deg {:.3f}); assembly+part true/bound {:.3f}; rt {:.0f} mm".format(
        model, tilt, worst[15.0], worst[1.0], true_asm / (dE * rt), rt))


# ---------------------------------------------------------------- audit wave 2, section 4
@pytest.mark.parametrize("model,tilt", [("DKP750-2 HW", 60.0), ("KP2-HV2600 HW", 60.0)])
def test_to_part_follows_the_plate_turn_with_the_right_sign_at_e_not_zero(model, tilt):
    """_to_part(E) is the inverse of the faceplate frame at E2 = E (sign included): the audit's sin -> -sin flipped the turn."""
    g, eff = _guard(model, tilt)
    st = program.Station(robot="kr120", positioner=eff.positioner)
    for e_deg in (0.0, 25.0, -70.0, 160.0):
        W = pp.setup_world_frame(st, tilt, e_deg)                          # m, robot base frame, faceplate at (tilt, E)
        want = np.linalg.inv(W)
        want[:3, 3] *= 1000.0
        got = g._to_part(np.array([math.radians(e_deg)]))[0]
        assert np.allclose(got, want, atol=1e-6), (model, e_deg)


def _fin_model(P0, v, half_t=0.5, radius=25.0, span=30.0):
    """A stone fin: the slab |(x - P0) . v| < half_t within `radius` of P0 (SDF lower bound on a 1 mm grid)."""
    n = int(2 * span) + 1
    o = np.asarray(P0, float) - span
    ax = np.arange(n, dtype=float)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    D = np.stack([X, Y, Z], axis=-1) + o - P0
    along = D @ np.asarray(v, float)
    perp = np.linalg.norm(D - along[..., None] * np.asarray(v, float), axis=-1)
    sdf = np.maximum(np.abs(along) - half_t, perp - radius)
    return SG.StockModel(sdf, o, 1.0, 50.0, "fin")


def test_arm_swept_catches_a_fin_across_the_arc_on_the_tilted_plate():
    """O98 on the tilted plate: a bracket ball turning with E2 steps over a 1 mm fin between two clear end poses; _arm_swept
    must see it (the audit's `_arm_swept -> False` survived)."""
    g0, eff = _guard("DKP750-2 HW", 60.0)
    robot = program.load_robot("kr120")
    q0 = np.zeros(6)
    bracket = [("link_1", np.zeros(3), np.zeros(3), 2.0)]
    ea, eb = math.radians(-0.75), math.radians(0.75)
    box = SdfStock.from_box([-20.0, -20.0, 0.0], [20.0, 20.0, 40.0], 6.0)
    probe = SG.StockGuard(None, robot, eff.work_frame(), np.eye(4), 0.0, SG.StockModel(box.sdf, box.origin, box.cell, box.band), [], {},
                          arm_caps=bracket)
    P_a, P_0, P_b = (_arm_points(probe, q0[None], e)[0, 0] for e in (ea, 0.0, eb))
    v = (P_b - P_a) / np.linalg.norm(P_b - P_a)
    assert np.linalg.norm(P_b - P_a) > 5.0                                  # the ball really moves (about 10 mm or more)
    g = SG.StockGuard(None, robot, eff.work_frame(), np.eye(4), 0.0, _fin_model(P_0, v), [], {"arm": 0.0}, arm_caps=bracket)
    assert not (g.arm_gaps(q0[None], [ea])[0][0] < 0) and not (g.arm_gaps(q0[None], [eb])[0][0] < 0)
    assert g.arm_gaps(q0[None], [0.0])[0][0] < 0                            # the fin is where the ball passes
    assert g._arm_swept(q0, q0, ea, eb) is True
    assert g._arm_swept(q0, q0, math.radians(0.5), eb) is False             # a sweep that stays on one side misses it
    hit = g.arm_moves_hit(q0[None], q0[None], [ea], [eb])
    assert bool(hit[0]) is True
