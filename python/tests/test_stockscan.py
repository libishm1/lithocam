# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Scanned stock (lithocam.stockscan): known answers for reading, health, repair, registration, the stock solids
and the fit."""
import math
import struct

import numpy as np
import pytest

from lithocam.stockscan import _geom as G
from lithocam.stockscan import shapes as S
from lithocam.stockscan.fit import fit_part, verify_placement
from lithocam.stockscan.health import health_report
from lithocam.stockscan.io import ScanReadError, bbox_report, read_scan, write_obj, write_ply, write_stl
from lithocam.stockscan.register import RegistrationRefused, fit_point_pairs, from_matrix
from lithocam.stockscan.repair import Plane, RepairRefused, repair
from lithocam.stockscan.stock import ALL_SEEN, ScannedStock, StockRefused


# ---------------------------------------------------------------- io
def _ply_ascii_colours(path, V, F):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nelement face {}\n"
                "property list uchar int vertex_indices\nend_header\n".format(len(V), len(F)))
        for v in V:
            f.write("{} {} {} 200 100 50\n".format(*v))
        for t in F:
            f.write("3 {} {} {}\n".format(*t))


def _ply_binary_colours(path, V, F):
    head = ("ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\n"
            "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {}\n"
            "property list uchar int vertex_indices\nend_header\n").format(len(V), len(F))
    with open(path, "wb") as f:
        f.write(head.encode())
        for v in V:
            f.write(struct.pack("<3f3B", *v, 1, 2, 3))
        for t in F:
            f.write(struct.pack("<B3i", 3, *t))


def _stl_ascii(path, V, F):
    with open(path, "w") as f:
        f.write("solid t\n")
        for t in F:
            f.write("facet normal 0 0 0\n outer loop\n")
            for i in t:
                f.write("  vertex {} {} {}\n".format(*V[i]))
            f.write(" endloop\nendfacet\n")
        f.write("endsolid t\n")


@pytest.mark.parametrize("kind", ["stl_bin", "stl_ascii", "ply_ascii_c", "ply_bin_c", "ply_bin", "obj"])
def test_readers_and_units(tmp_path, kind):
    V, F = S.box((0.3, 0.2, 0.1), divisions=2)                     # metres
    p = tmp_path / ("m." + kind.split("_")[0])
    {"stl_bin": lambda: write_stl(p, V, F), "stl_ascii": lambda: _stl_ascii(p, V, F),
     "ply_ascii_c": lambda: _ply_ascii_colours(p, V, F), "ply_bin_c": lambda: _ply_binary_colours(p, V, F),
     "ply_bin": lambda: write_ply(p, V, F), "obj": lambda: write_obj(p, V, F)}[kind]()
    sc = read_scan(p, unit="m")
    assert len(sc.F) == len(F)
    assert np.allclose(sc.V.max(0) - sc.V.min(0), [300, 200, 100], atol=1e-3)
    assert health_report(sc.V, sc.F).watertight
    inch = read_scan(p, unit="inch")
    assert np.allclose(inch.V.max(0) - inch.V.min(0), np.array([0.3, 0.2, 0.1]) * 25.4, atol=1e-5)


def test_unit_must_be_stated_and_cloud_refused(tmp_path):
    V, F = S.box((10, 10, 10))
    p = tmp_path / "a.ply"
    write_ply(p, V, F)
    with pytest.raises(ScanReadError) as e:
        read_scan(p, unit=None)
    assert e.value.code == "NO_UNIT"
    with pytest.raises(ScanReadError) as e:
        read_scan(p, unit="furlong")
    assert e.value.code == "BAD_UNIT"
    cloud = tmp_path / "c.ply"
    with open(cloud, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
                "end_header\n0 0 0\n1 0 0\n0 1 0\n")
    with pytest.raises(ScanReadError) as e:
        read_scan(cloud, unit="mm")
    assert e.value.code == "NO_FACES" and "mesh" in e.value.message


def test_bbox_warning_only_with_caller_thresholds(tmp_path):
    V, F = S.box((0.5, 0.4, 0.3))
    p = tmp_path / "r.stl"
    write_stl(p, V, F)
    sc = read_scan(p, unit="mm")                                   # wrong: the file is in metres
    assert bbox_report(sc)["warnings"] == []                       # no built-in threshold
    rep = bbox_report(sc, plausible_mm=(100.0, 3000.0))
    assert rep["warnings"] and "m (largest extent 500.0 mm)" in rep["warnings"][0]


# ---------------------------------------------------------------- health
def test_health_closed_box_and_damage():
    V, F = S.box((100, 80, 60), divisions=3)
    h = health_report(V, F)
    assert h.watertight and h.volume_mm3 == pytest.approx(100 * 80 * 60)
    assert len(h.components) == 1 and h.self_intersecting_pairs == 0
    assert health_report(*S.box((100, 80, 60), divisions=10)).noise["median_mm"] < 1e-9   # flat faces: no roughness
    # hole + flipped face + duplicate face + a fin (non-manifold edge)
    F2 = F[1:].copy()
    F2[0] = F2[0][::-1]
    a, b = F2[5][0], F2[5][1]
    V2 = np.vstack([V, [[0, 0, 200.0]]])
    F2 = np.vstack([F2, F2[10:11], [[a, b, len(V)]]])
    h = health_report(V2, F2)
    assert not h.watertight
    assert h.duplicate_faces == 1 and h.nonmanifold_edges >= 1 and h.inconsistent_edges >= 1
    assert len(h.loops) >= 1


def test_health_self_intersection_and_flipped_component():
    V1, F1 = S.box((100, 100, 100), divisions=2)
    V2, F2 = S.box((100, 100, 100), center=(37, 23, 11), divisions=2)
    V = np.vstack([V1, V2])
    F = np.vstack([F1, F2 + len(V1)])
    h = health_report(V, F)
    assert h.self_intersecting_pairs > 0 and "exact" in h.self_intersection_method
    h = health_report(V1, F1[:, ::-1])
    assert h.flipped_components == 1


def test_health_open_underside_loop_is_planar():
    V, F = S.ellipsoid((150, 100, 80), subdiv=4)
    Vo, Fo = S.open_underside(V, F, -60.0)
    h = health_report(Vo, Fo)
    assert len(h.loops) == 1 and h.loops[0].near_planar
    assert abs(h.loops[0].normal[2]) > 0.99


# ---------------------------------------------------------------- repair
def _open_rock(seed=0):
    V, F = S.ellipsoid((150, 100, 80), subdiv=4)
    Vo, Fo = S.open_underside(V, F, -60.0)
    Vo, Fo = S.punch_holes(Vo, Fo, [V[np.argmax(V[:, 0])]], 15.0)
    return S.add_noise(Vo, 0.3, seed), Fo


def test_underside_closed_on_table_plane_containment_holds():
    Vo, Fo = _open_rock()
    r = repair(Vo, Fo, containment_tol_mm=1e-6, underside=Plane((0, 0, -85.0), (0, 0, 1)), fill_holes_up_to_mm=200)
    assert r.health["watertight"] and r.health["self_intersecting_pairs"] == 0
    assert r.containment["passed"] and r.containment["max_signed_distance_mm"] <= 1e-6
    assert r.added_faces["underside_cap"].sum() > 0 and r.added_faces["hole_fill"].sum() > 0
    cap = r.V[r.F[r.added_faces["underside_cap"]]]
    assert np.allclose(cap[:, :, 2], -85.0)
    # unseen volume: about the cap area times the mean wall height (loop near z = -60, table at -85)
    u = r.underside
    assert 0.8 * u["cap_area_mm2"] * 24 < u["unseen_volume_added_mm3"] < 1.2 * u["cap_area_mm2"] * 27
    nrm, _ = G.face_normals(r.V, r.F[r.added_faces["underside_cap"]])
    assert np.all(nrm[:, 2] < -0.999)                                  # the cap faces down, out of the rock
    vol = G.signed_volume(r.V, r.F)
    assert vol > 0.95 * 4 / 3 * math.pi * 150 * 100 * 80


def test_fitted_plane_is_lowered_to_the_lowest_point():
    Vo, Fo = _open_rock()
    r = repair(Vo, Fo, containment_tol_mm=1e-6, underside="fit", fill_holes_up_to_mm=200)
    nrm = np.asarray(r.underside["plane_normal"])
    h = (r.V - r.underside["plane_point"]) @ nrm
    assert h.min() > -1e-6 and r.underside["shift_mm"] > 0


def test_table_plane_that_cuts_rock_is_refused():
    Vo, Fo = _open_rock()
    with pytest.raises(RepairRefused) as e:
        repair(Vo, Fo, containment_tol_mm=0.5, underside=Plane((0, 0, -50.0), (0, 0, 1)))
    assert e.value.code == "TABLE_PLANE_CUTS_SCAN" and e.value.details["max_below_mm"] > 5


def test_smoothing_that_removes_rock_is_refused_outward_only_passes():
    V, F = S.ellipsoid((150, 100, 80), subdiv=3)
    V = S.add_noise(V, 1.0, 2)
    with pytest.raises(RepairRefused) as e:
        repair(V, F, containment_tol_mm=0.05, smooth={"iterations": 5, "max_displacement_mm": 2.0})
    assert e.value.code == "SMOOTHING_REMOVES_ROCK"
    r = repair(V, F, containment_tol_mm=0.05,
               smooth={"iterations": 5, "max_displacement_mm": 2.0, "outward_only": True})
    sm = [s for s in r.steps if s.step == "smooth"][0]
    assert sm.status == "applied" and 0 < sm.max_displacement_mm <= 2.0 + 1e-9
    assert r.containment["passed"]


def test_keep_largest_declares_the_speck_and_merge_reports():
    V, F = S.ellipsoid((150, 100, 80), subdiv=3)
    sv, sf = S.box((5, 5, 5), center=(400, 0, 0))
    V2 = np.vstack([V, sv, V[:3] + 1e-4])                                # three near-duplicate vertices
    F2 = np.vstack([F, sf + len(V)])
    r = repair(V2, F2, containment_tol_mm=1e-3, merge_tol_mm=1e-3, keep="largest")
    assert r.declared_not_rock and r.declared_not_rock[0]["faces"] == len(sf)
    assert r.health["watertight"] and len(r.health["components"]) == 1
    assert r.containment["passed"]


def test_open_scan_without_closing_is_refused_not_closed():
    Vo, Fo = _open_rock()
    with pytest.raises(RepairRefused) as e:
        repair(Vo, Fo, containment_tol_mm=0.1)
    assert e.value.code == "NOT_CLOSED"


# ---------------------------------------------------------------- registration
def _pairs(n=6, sigma=0.3, seed=1):
    rng = np.random.default_rng(seed)
    A = rng.uniform(-300, 300, (n, 3))
    R = G.rotation_about((0.3, -0.2, 1.0), 0.8)
    t = np.array([1400.0, -250.0, 820.0])
    B = A @ R.T + t + rng.normal(0, sigma, (n, 3))
    return A, B, R, t


def test_registration_recovers_known_transform_with_noise():
    A, B, R, t = _pairs(8, 0.3)
    reg = fit_point_pairs(A, B, max_residual_mm=1.5, max_scale_error=0.01)
    Pt = A @ R.T + t
    assert np.abs(reg.apply(A) - Pt).max() < 3 * 0.3                  # the true points, not the noisy ones
    assert 0.1 < reg.rms_mm < 0.6 and len(reg.loo_mm) == 8 and not reg.suspect_points
    assert abs(reg.implied_scale - 1) < 0.005


def test_registration_refusals():
    A, B, R, t = _pairs(6, 0.1)
    line = np.outer(np.linspace(0, 500, 5), [1, 2, 0.5]) + np.random.default_rng(0).normal(0, 0.1, (5, 3))
    with pytest.raises(RegistrationRefused) as e:
        fit_point_pairs(line, line + 10, 1.0, 0.01)
    assert e.value.code == "COLLINEAR"
    with pytest.raises(RegistrationRefused) as e:
        fit_point_pairs(A / 1000.0, B, 1.0, 0.01)                     # scan in metres, read as mm
    assert e.value.code == "SCALE" and "1000" in e.value.message
    Bbad = B.copy()
    Bbad[2] += [6.0, 0, 0]
    with pytest.raises(RegistrationRefused) as e:
        fit_point_pairs(A, Bbad, 1.0, 0.01)
    assert e.value.code == "RESIDUAL" and 2 in e.value.details["suspect_points"]
    with pytest.raises(RegistrationRefused) as e:
        fit_point_pairs(A[:2], B[:2], 1.0, 0.01)
    assert e.value.code == "TOO_FEW"


def test_hand_placement_checked_rigid():
    T = np.eye(4)
    T[:3, :3] = G.rotation_about((0, 0, 1), 0.3)
    T[:3, 3] = (10, 20, 30)
    assert from_matrix(T).method == "by_hand"
    T2 = T.copy()
    T2[:3, :3] *= 1.001
    with pytest.raises(RegistrationRefused) as e:
        from_matrix(T2)
    assert e.value.code == "NOT_RIGID"
    T3 = T.copy()
    T3[0, 0] = np.nan
    with pytest.raises(RegistrationRefused) as e:
        from_matrix(T3)
    assert e.value.code == "NON_FINITE"
    T4 = T.copy()
    T4[:3, 0] *= -1
    with pytest.raises(RegistrationRefused) as e:
        from_matrix(T4)
    assert e.value.code == "MIRRORED"


# ---------------------------------------------------------------- stock
@pytest.fixture(scope="module")
def cube_stock():
    V, F = S.box((200, 200, 200), divisions=4)
    return ScannedStock(V, F, from_matrix(np.eye(4)), uncertainty_mm=2.0, cell_mm=5.0, unseen=ALL_SEEN)


def test_stock_inner_outer(cube_stock):
    st = cube_stock
    assert st.volume_scan_mm3 == pytest.approx(200 ** 3)
    E = st.grid_error_bound_mm()
    assert E == pytest.approx(5.0 * math.sqrt(3) / 2)
    # safe sides: INNER no larger than the scan shrunk by u, OUTER no smaller than the scan grown by u (edges round)
    assert (196 - 2 * E) ** 3 * 0.99 < st.volume("inner") <= 196 ** 3
    assert st.volume("outer") >= 204 ** 3 * 0.995
    P = np.array([[0, 0, 0], [99, 0, 0], [101, 0, 0], [0, 0, 130.0]])
    ex = st.exact_sd(P)
    assert ex == pytest.approx([-100, -1, 1, 30])
    assert np.abs(st.sd_scan(P) - ex).max() <= st.grid_error_bound_mm()
    assert st.sd_inner(P)[0] == pytest.approx(-98 + E) and st.sd_outer(P)[0] == pytest.approx(-102 - E)
    from lithocam.sdfstock import SdfStock
    assert isinstance(st.to_sdfstock("outer"), SdfStock)
    d = st.as_dict()
    assert d["flags"] == [] and d["grid"]["error_bound_mm"] == pytest.approx(E)
    assert "node_error_sample" in d["grid"]


def test_stock_needs_closed_mesh_and_flags_missing_uncertainty():
    V, F = S.box((50, 50, 50))
    st = ScannedStock(V, F, from_matrix(np.eye(4)), uncertainty_mm=None, cell_mm=5.0, unseen=ALL_SEEN)
    assert st.u == 0 and "UNCERTAINTY_NOT_GIVEN" in st.flags
    with pytest.raises(StockRefused) as e:
        ScannedStock(V, F[1:], from_matrix(np.eye(4)), uncertainty_mm=1.0, cell_mm=5.0, unseen=ALL_SEEN)
    assert e.value.code == "NOT_CLOSED"


# ---------------------------------------------------------------- fit
FAST = dict(n_axis=24, n_dirs=12, n_spins=8, top_k=4, verify_k=2)


@pytest.mark.parametrize("mode", ["fixed", "axis", "free"])
def test_cube_in_cube_closed_form(cube_stock, mode):
    pv, pf = S.box((100, 100, 100), divisions=2)
    r = fit_part(pv, pf, cube_stock, allowance_mm=5.0, rotation=mode, **FAST)
    # (200 - 100) / 2 - uncertainty 2 - allowance 5
    assert r.ok and r.least_margin_mm == pytest.approx(43.0, abs=0.2)
    assert r.volumes["remove_mm3"] == pytest.approx(200 ** 3 - 100 ** 3)
    # the true least margin (43, closed form) lies between the lower bound and the lattice minimum
    assert r.margin_lower_bound_mm <= 43.0 + 1e-6 <= r.least_margin_mm + 0.2
    assert r.margin_lower_bound_mm > 40.0


@pytest.fixture(scope="module")
def long_stock():
    V, F = S.box((100, 300, 100), divisions=4)
    return ScannedStock(V, F, from_matrix(np.eye(4)), uncertainty_mm=2.0, cell_mm=5.0, unseen=ALL_SEEN)


def test_part_that_fits_only_when_rotated(long_stock):
    bv, bf = S.box((200, 40, 40), divisions=2)
    r = fit_part(bv, bf, long_stock, allowance_mm=5.0, rotation="fixed")
    assert not r.ok and r.refusal["code"] == "DOES_NOT_FIT"
    assert r.least_margin_mm == pytest.approx(-(50 + 2) - 5, abs=0.2)
    worst = r.refusal["regions"][0]
    assert abs(worst["worst_part_point_mm"][0]) == pytest.approx(100, abs=1e-6)   # an end of the bar
    assert worst["outside_by_mm"] == pytest.approx(50, abs=0.2)
    r = fit_part(bv, bf, long_stock, allowance_mm=5.0, rotation="axis", **FAST)
    assert r.ok and r.least_margin_mm == pytest.approx(30 - 2 - 5, abs=0.2)
    R = r.placement[:3, :3]
    assert abs(R[1, 0]) == pytest.approx(1, abs=1e-3)                  # the bar turned onto y


def test_face_down_turns_the_part(long_stock):
    bv, bf = S.box((200, 40, 40), divisions=2)
    # the bar's +x end face must face down: the bar stands up; 100 mm high rock cannot hold 200 mm
    r = fit_part(bv, bf, long_stock, allowance_mm=5.0, rotation="axis", face_down=(1, 0, 0), **FAST)
    assert not r.ok
    assert np.allclose(r.placement[:3, :3] @ [1, 0, 0], [0, 0, -1], atol=1e-9)


def test_sphere_in_ellipsoid():
    V, F = S.ellipsoid((150, 100, 60), subdiv=5)
    st = ScannedStock(V, F, from_matrix(np.eye(4)), uncertainty_mm=1.0, cell_mm=4.0, unseen=ALL_SEEN)
    sv, sf = S.ellipsoid((30, 30, 30), subdiv=3)
    r = fit_part(sv, sf, st, allowance_mm=3.0, rotation="fixed")
    # c - r - u - allowance, with the polyhedral ellipsoid's facets inside the true surface by at most the chord sag
    sag = 60 * (1 - math.cos(math.radians(63.4 / 2 ** 5)))
    assert r.ok and 60 - 30 - 1 - 3 - 1.0 <= r.least_margin_mm <= 60 - 30 - 1 - 3 + 0.2 + sag
    assert abs(r.where["cell_point_mm"][2]) > 25                        # tight at the short (z) axis


def test_fit_is_deterministic(long_stock):
    bv, bf = S.box((200, 40, 40), divisions=2)
    a = fit_part(bv, bf, long_stock, allowance_mm=5.0, rotation="free", **FAST)
    b = fit_part(bv, bf, long_stock, allowance_mm=5.0, rotation="free", **FAST)
    assert np.array_equal(a.placement, b.placement) and a.least_margin_mm == b.least_margin_mm
    assert a.search["rotations"] == b.search["rotations"] and a.search["deterministic"]


def test_verify_placement_checks_scanblank_fit(cube_stock):
    from lithocam import scanblank
    pv, pf = S.box((100, 100, 100), divisions=2)
    blank = cube_stock.as_blank("inner")
    sb = scanblank.fit(pv, blank, up=(0, 0, 1))
    v = verify_placement(pv, pf, cube_stock, sb.T, allowance_mm=5.0)
    assert v.ok and v.least_margin_mm <= 43.0 + 1e-6


def test_allowance_has_no_default(cube_stock):
    pv, pf = S.box((10, 10, 10))
    from lithocam.stockscan.fit import FitError
    with pytest.raises(FitError):
        fit_part(pv, pf, cube_stock, allowance_mm=None)


# ---------------------------------------------------------------- review 2026-11-25 (findings 1 to 8 and 10)
@pytest.fixture(scope="module")
def sphere_underside():
    """Real rock: sphere r 100 on the table z = 0; the scanner saw z >= 60 only; underside closed on the table."""
    V, F = S.icosphere(4)
    V = V * 100 + [0, 0, 100]
    Vo, Fo = S.open_underside(V, F, 60.0)
    r = repair(Vo, Fo, containment_tol_mm=1e-6, underside=Plane((0, 0, 0), (0, 0, 1)))
    st = ScannedStock.from_repair(r, from_matrix(np.eye(4)), uncertainty_mm=2.0, cell_mm=5.0, recess_mm=10.0)
    return r, st


def test_unseen_underside_is_not_certain_stone(sphere_underside):
    r, st = sphere_underside
    assert r.underside["unseen_volume_added_mm3"] > 0
    assert st.as_dict()["volume_unseen_grid_mm3"] > 0.5 * r.underside["unseen_volume_added_mm3"]
    # a 10 mm cube where only unseen 'stone' is (17 mm outside the real sphere)
    cv, cf = S.box((10, 10, 10), center=(75, 0, 10))
    v = verify_placement(cv, cf, st, np.eye(4), allowance_mm=1.0)
    assert not v.ok and v.refusal["code"] == "ENTERS_UNSEEN_REGION"
    assert v.unseen["samples_entering"] > 0 and v.refusal["regions"][0]["in_unseen_region"]
    a = verify_placement(cv, cf, st, np.eye(4), allowance_mm=1.0, allow_unseen=True)
    assert a.ok and a.unseen["allowed"] and any("UNSEEN_ALLOWED" in w for w in a.as_dict()["warnings"])
    # the reviewer's box: 120 x 120 x 140 cannot fit the real sphere (the inscribed cube side is 115 mm)
    pv, pf = S.box((120, 120, 140), divisions=2)
    res = fit_part(pv, pf, st, allowance_mm=1.0, rotation="fixed")
    assert not res.ok and res.refusal["code"] in ("DOES_NOT_FIT", "ENTERS_UNSEEN_REGION")
    # a cube that fits the seen part keeps fitting
    sv, sf = S.box((60, 60, 60), divisions=2)
    ok = fit_part(sv, sf, st, allowance_mm=1.0, rotation="fixed")
    assert ok.ok
    X = G.transform_points(ok.placement, sv)
    assert (np.linalg.norm(X - [0, 0, 100], axis=1) - 100).max() < -2.0          # inside the REAL rock too


def test_ok_is_decided_on_the_lower_bound():
    V, F = S.box((200, 200, 100), center=(0, 0, 50), divisions=8)
    k = int(np.argmin(np.linalg.norm(V - [0, 0, 100], axis=1)))
    V[k] = [0.6, 0.35, 30.0]                       # a narrow dent: the rock surface dips to z = 30
    st = ScannedStock(V, F, from_matrix(np.eye(4)), uncertainty_mm=0.0, cell_mm=4.0, unseen=ALL_SEEN)
    pv, pf = S.box((100, 100, 20), center=(0, 0, 21))   # the part top at z = 31: the dent apex 1 mm inside
    v = verify_placement(pv, pf, st, np.eye(4), allowance_mm=0.0)
    true_m = -st.exact_sd(np.array([[0.6, 0.35, 31.0]]))[0]
    assert true_m < 0                                   # the true margin is negative
    assert v.margin_lower_bound_mm <= true_m <= v.least_margin_mm
    assert not v.ok and v.refusal["code"] in ("MARGIN_NOT_PROVEN", "DOES_NOT_FIT")


@pytest.mark.parametrize("shape", ["sphere", "box"])
def test_outer_and_inner_readings_are_on_the_safe_side(shape):
    V, F = S.ellipsoid((100, 100, 100), subdiv=4) if shape == "sphere" else S.box((200, 150, 100), divisions=2)
    st = ScannedStock(V, F, from_matrix(np.eye(4)), uncertainty_mm=2.0, cell_mm=8.0, unseen=ALL_SEEN)
    P = np.random.default_rng(1).uniform(V.min(0) - 12, V.max(0) + 12, (20000, 3))
    ex = st.exact_sd(P)
    assert int(((ex - st.u < 0) & (st.sd_outer(P) > 0)).sum()) == 0      # never empty where stone may be
    assert int(((ex + st.u > 0) & (st.sd_inner(P) < 0)).sum()) == 0      # never certain where stone may lack
    so = st.to_sdfstock("outer")
    X = so.origin + so.cell * np.argwhere(so.sdf >= 0)
    assert int((st.exact_sd(X) - st.u < 0).sum()) == 0


def test_negative_or_non_finite_values_are_refused(cube_stock):
    from lithocam.stockscan.fit import FitError
    pv, pf = S.box((10, 10, 10))
    for bad, code in ((-5.0, "NEGATIVE"), (float("nan"), "NON_FINITE"), (float("inf"), "NON_FINITE")):
        with pytest.raises(FitError) as e:
            fit_part(pv, pf, cube_stock, allowance_mm=bad, rotation="fixed")
        assert e.value.code == code
        with pytest.raises(FitError) as e:
            verify_placement(pv, pf, cube_stock, np.eye(4), allowance_mm=bad)
        assert e.value.code == code
        with pytest.raises(StockRefused) as e:
            ScannedStock(pv, pf, from_matrix(np.eye(4)), uncertainty_mm=bad, cell_mm=5.0, unseen=ALL_SEEN)
        assert e.value.code == code
    with pytest.raises(StockRefused) as e:
        ScannedStock(pv, pf, from_matrix(np.eye(4)), uncertainty_mm=1.0, cell_mm=5.0)      # unseen not stated
    assert e.value.code == "BAD_ARGUMENT"


def test_non_finite_and_empty_input_typed(tmp_path, cube_stock):
    from lithocam.stockscan.fit import FitError
    from lithocam.stockscan.health import HealthRefused
    V, F = S.box((10, 10, 10))
    Vn = V.copy()
    Vn[0, 0] = np.nan
    p = tmp_path / "n.ply"
    write_ply(p, Vn, F)
    with pytest.raises(ScanReadError) as e:
        read_scan(p, unit="mm")
    assert e.value.code == "NON_FINITE"
    with pytest.raises(HealthRefused) as e:
        health_report(np.zeros((0, 3)), np.zeros((0, 3), int))
    assert e.value.code == "EMPTY"
    with pytest.raises(HealthRefused) as e:
        health_report(Vn, F)
    assert e.value.code == "NON_FINITE"
    with pytest.raises(FitError) as e:
        fit_part(Vn, F, cube_stock, allowance_mm=1.0, rotation="fixed")
    assert e.value.code == "NON_FINITE"
    with pytest.raises(StockRefused) as e:
        ScannedStock(Vn, F, from_matrix(np.eye(4)), uncertainty_mm=1.0, cell_mm=5.0, unseen=ALL_SEEN)
    assert e.value.code == "NON_FINITE"
    with pytest.raises(RepairRefused) as e:
        repair(Vn, F, containment_tol_mm=0.1)
    assert e.value.code == "NON_FINITE"
    A, B, _, _ = _pairs(6, 0.1)
    B[1, 1] = np.inf
    with pytest.raises(RegistrationRefused) as e:
        fit_point_pairs(A, B, 1.0, 0.01)
    assert e.value.code == "NON_FINITE"


def test_registration_clustered_predicted_error_and_mirror():
    rock = S.ellipsoid((500, 400, 300), subdiv=3)[0]
    A = np.array([[0, 0, 300], [0.8, 0, 300], [0, 0.9, 300.2], [0.7, 0.6, 299.6]])     # four picks within 1 mm
    R = G.rotation_about((0, 0, 1), 0.4)
    B = A @ R.T + [100, 0, 0]                                        # exact picks: residual and scale pass
    with pytest.raises(RegistrationRefused) as e:
        fit_point_pairs(A, B, 1.0, 0.01, rock_points=rock, max_predicted_error_mm=2.0, pick_error_mm=0.2)
    assert e.value.code == "CLUSTERED"
    with pytest.raises(RegistrationRefused) as e:                    # spread rule off: the error bound catches it
        fit_point_pairs(A, B, 1.0, 0.01, rock_points=rock, max_predicted_error_mm=2.0, pick_error_mm=0.2,
                        min_rock_spread_ratio=0.0)
    assert e.value.code == "PREDICTED_ERROR" and e.value.details["max_mm"] > 50
    A2, B2, _, _ = _pairs(8, 0.2)
    reg = fit_point_pairs(A2, B2, 1.5, 0.01, rock_points=rock, max_predicted_error_mm=2.0, pick_error_mm=0.2)
    assert 0 < reg.predicted_error["max_mm"] < 2.0
    Bm = B2 * np.array([1, 1, -1.0])                                  # a left-handed measuring frame
    with pytest.raises(RegistrationRefused) as e:
        fit_point_pairs(A2, Bm, 1.5, 0.01)
    assert e.value.code == "MIRRORED"


def test_warnings_reach_the_fit_result():
    V, F = S.box((200, 200, 200), divisions=2)
    A, B, _, _ = _pairs(6, 0.1)
    reg = fit_point_pairs(A, A + 5.0, None, None)                     # no bounds: warnings
    st = ScannedStock(V, F, reg, uncertainty_mm=None, cell_mm=10.0, unseen=ALL_SEEN)
    pv, pf = S.box((50, 50, 50))
    r = fit_part(pv, pf, st, allowance_mm=1.0, rotation="fixed")
    d = r.as_dict()
    w = " ".join(d["warnings"])
    assert "UNCERTAINTY_NOT_GIVEN" in w and "no residual bound" in w and "no scale bound" in w
    assert "predicted-error bound" in w                                # assessed against the stock by default
    # an unstated uncertainty never gives ok unless the caller accepts it, recorded
    assert not r.ok and r.refusal["code"] == "UNCERTAINTY_NOT_GIVEN"
    a = fit_part(pv, pf, st, allowance_mm=1.0, rotation="fixed", accept_unstated_uncertainty=True)
    assert a.ok and any("UNCERTAINTY_ACCEPTED_UNSTATED" in x for x in a.warnings)


# ---------------------------------------------------------------- verification 2026-11-26 (7cb385f)
def test_unseen_dent_behind_the_main_opening_needs_a_recess_limit(sphere_underside):
    r, _ = sphere_underside
    # a 12 mm cube a little above the main opening's flat closure (loop near z = 60): the rock below was not seen
    cv, cf = S.box((12, 12, 12), center=(0, 0, 82))
    with pytest.raises(StockRefused) as e:                                  # no recess limit stated
        ScannedStock.from_repair(r, from_matrix(np.eye(4)), uncertainty_mm=2.0, cell_mm=5.0)
    assert e.value.code == "BAD_ARGUMENT" and "recess_mm" in e.value.message
    st0 = ScannedStock.from_repair(r, from_matrix(np.eye(4)), uncertainty_mm=2.0, cell_mm=5.0, recess_mm=0.0)
    v0 = verify_placement(cv, cf, st0, np.eye(4), allowance_mm=0.5)
    assert v0.ok and any("ASSUMED_SOLID_BEHIND_OPENING" in w for w in v0.as_dict()["warnings"])
    st = ScannedStock.from_repair(r, from_matrix(np.eye(4)), uncertainty_mm=2.0, cell_mm=5.0, recess_mm=20.0)
    v = verify_placement(cv, cf, st, np.eye(4), allowance_mm=0.5)
    assert not v.ok and v.refusal["code"] == "ENTERS_UNSEEN_REGION"


def test_margin_not_proven_alone(cube_stock):
    pv, pf = S.box((100, 100, 100), divisions=2)
    # true margin (200 - 100) / 2 - 2 - 47.7 = 0.3 mm, lattice minimum 0.3, covering radius about 2.9 mm
    v = verify_placement(pv, pf, cube_stock, np.eye(4), allowance_mm=47.7, spacing_mm=5.0)
    assert v.least_margin_mm == pytest.approx(0.3, abs=1e-6) and v.margin_lower_bound_mm < 0
    assert not v.ok and v.refusal["code"] == "MARGIN_NOT_PROVEN"


def test_coplanar_picks_refused_and_shape():
    rng = np.random.default_rng(4)
    A = np.column_stack([rng.uniform(-300, 300, (6, 2)), np.zeros(6)])     # picks on one plane
    B = A * np.array([1, 1, -1.0]) + [100, 0, 0]                            # mirrored frame: det +1 fit exists
    with pytest.raises(RegistrationRefused) as e:
        fit_point_pairs(A, B, 1.0, 0.01)
    assert e.value.code == "COPLANAR"
    reg = fit_point_pairs(A, A + 1.0, 1.0, 0.01, allow_coplanar=True)
    assert any("COPLANAR_ALLOWED" in w for w in reg.warnings)
    with pytest.raises(RegistrationRefused) as e:
        fit_point_pairs(A, A[:5], 1.0, 0.01)
    assert e.value.code == "SHAPE"


def test_registration_reused_on_a_larger_stock_is_assessed_again():
    small = S.box((200, 150, 120), divisions=2)
    rng = np.random.default_rng(7)
    A = rng.uniform(-90, 90, (6, 3))
    reg = fit_point_pairs(A, A + [500, 0, 0], 1.0, 0.01, rock_points=small[0], max_predicted_error_mm=5.0,
                          pick_error_mm=0.2)
    ScannedStock(*small, reg, uncertainty_mm=1.0, cell_mm=10.0, unseen=ALL_SEEN)       # fine on the 200 mm rock
    big = S.box((4000, 3000, 2000), divisions=2)
    with pytest.raises(Exception) as e:                                                  # refused on a 4 m stock
        ScannedStock(*big, reg, uncertainty_mm=1.0, cell_mm=100.0, unseen=ALL_SEEN)
    assert getattr(e.value, "code", "") in ("CLUSTERED", "PREDICTED_ERROR")


def test_stock_assesses_the_registration_by_default():
    V, F = S.box((1000, 800, 600), divisions=2)
    A = np.array([[0, 0, 300], [3, 0, 300], [0, 3, 301], [3, 2, 298.0]])   # picks within 3 mm on a 1 m rock
    reg = fit_point_pairs(A, A + [100, 0, 0], 1.0, 0.01)                    # no rock points given here
    with pytest.raises(Exception) as e:
        ScannedStock(V, F, reg, uncertainty_mm=1.0, cell_mm=40.0, unseen=ALL_SEEN)
    assert getattr(e.value, "code", "") == "CLUSTERED"
