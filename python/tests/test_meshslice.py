# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Plane-slice passes on an arbitrary mesh (lithocam.meshslice)."""
import math

import numpy as np
import pytest

from cable_example import EXAMPLE_CABLE, example_cable  # noqa: E402,F401

from lithocam import meshslice as ms


def grid_soup(f, nu, nv):
    """Triangle soup of a parametric patch f(u, v) on [0,1]^2 with nu x nv quads."""
    U, Vv = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
    P = f(U, Vv)                                               # (nu+1, nv+1, 3)
    tris = []
    for i in range(nu):
        for j in range(nv):
            a, b, c, d = P[i, j], P[i + 1, j], P[i + 1, j + 1], P[i, j + 1]
            tris += [[a, b, c], [a, c, d]]
    return np.asarray(tris)


def half_cylinder(R=100.0, H=200.0, n=72, m=20):
    """A vertical wall: not a height field along z, so polish/surfacing5 cannot lane it from above."""
    return grid_soup(lambda u, v: np.stack([R * np.cos(math.pi * u), R * np.sin(math.pi * u), H * v], -1), n, m)


def test_wall_passes_lie_on_their_planes_and_the_cylinder():
    R, H, so = 100.0, 200.0, 15.0
    passes = ms.slice_passes(half_cylinder(R, H), stepover=so, step=5.0, direction=(0, 0, 1), zigzag=False)
    assert len(passes) == math.ceil(H / so)
    chord = R * (1 - math.cos(math.pi / 72 / 2))              # facet sagitta of the 72-segment half circle
    zs = []
    for P, N in passes:
        assert np.ptp(P[:, 2]) < 1e-9                         # on one horizontal plane
        r = np.hypot(P[:, 0], P[:, 1])
        assert np.all(r <= R + 1e-9) and np.all(r >= R - chord - 1e-9)
        radial = np.stack([P[:, 0], P[:, 1], 0 * P[:, 0]], 1) / r[:, None]
        ang = np.degrees(np.arccos(np.clip(np.sum(N * radial, 1), -1, 1)))
        assert ang.max() < 3.0                                # normals follow the wall
        zs.append(P[0, 2])
    assert np.max(np.diff(sorted(zs))) <= so + 1e-9


def test_plane_through_a_hole_gives_two_passes():
    soup = grid_soup(lambda u, v: np.stack([100 * u, 100 * v, 0 * u], -1), 20, 20)
    c = soup.mean(axis=1)
    hole = (np.abs(c[:, 0] - 50) < 20) & (np.abs(c[:, 1] - 50) < 20)
    soup = soup[~hole]
    runs = {}
    for P, N in ms.slice_passes(soup, stepover=10.0, direction=(1, 0, 0), zigzag=False):
        runs.setdefault(round(P[0, 0], 6), []).append(P)
    counts = {x: len(v) for x, v in runs.items()}
    assert counts[45.0] == 2 and counts[5.0] == 1             # through the hole / beside it
    for P in runs[45.0]:
        assert not np.any((P[:, 1] > 30 + 1e-9) & (P[:, 1] < 70 - 1e-9))
    # zigzag parity is per plane: both pieces of a plane through the hole run the same way, planes alternate
    zz = ms.slice_passes(soup, stepover=10.0, direction=(1, 0, 0))
    by = {}
    for P, _ in zz:
        by.setdefault(round(P[0, 0], 6), []).append(np.sign(P[-1, 1] - P[0, 1]))
    xs = sorted(by)
    assert all(len(set(by[x])) == 1 for x in xs)
    assert all(by[a][0] == -by[b][0] for a, b in zip(xs, xs[1:]))


def test_frames_are_orthonormal_and_point_into_the_surface():
    soup = grid_soup(lambda u, v: np.stack([200 * (u - .5), 200 * (v - .5),
                                            np.sqrt(300 ** 2 - (200 * (u - .5)) ** 2 - (200 * (v - .5)) ** 2)], -1),
                     30, 30)
    passes = ms.slice_passes(soup, stepover=20.0, step=4.0)
    assert passes
    for P, N in passes:
        T = ms.frames(P, N, lean_deg=10.0)
        R = T[:, :3, :3]
        assert np.allclose(np.einsum("kij,kil->kjl", R, R), np.eye(3), atol=1e-9)
        assert np.allclose(np.linalg.det(R), 1.0, atol=1e-9)
        T0 = ms.frames(P, N)
        assert np.allclose(T0[:, :3, 2], -N, atol=1e-12)
        t = np.gradient(P, axis=0)
        assert np.all(np.sum(T0[:, :3, 0] * t, 1) > 0)        # x along the travel


def test_zigzag_alternates_and_offsets_cover_the_extent():
    soup = grid_soup(lambda u, v: np.stack([120 * u, 80 * v, 5 * np.sin(3 * u)], -1), 24, 16)
    V, F = ms.weld(soup)
    g = ms.global_normal(V, F)
    u = ms.perpendicular(g)
    off = ms.slice_offsets(V, u, 7.0)
    p = V @ u
    assert np.all(np.diff(off) <= 7.0 + 1e-9)
    assert off[0] - p.min() <= 3.5 + 1e-9 and p.max() - off[-1] <= 3.5 + 1e-9
    passes = ms.slice_passes(soup, stepover=7.0)
    t_ref = np.cross(u, g)
    signs = [np.sign((P[-1] - P[0]) @ t_ref) for P, _ in passes]
    assert all(a == -b for a, b in zip(signs, signs[1:]))


def test_region_and_excess_mask_split_the_passes():
    soup = grid_soup(lambda u, v: np.stack([100 * u, 100 * v, 0 * u], -1), 10, 10)
    full = ms.slice_passes(soup, stepover=10.0, step=2.0, direction=(0, 1, 0), zigzag=False)
    cut = ms.slice_passes(soup, stepover=10.0, step=2.0, direction=(0, 1, 0), zigzag=False,
                          region=lambda P: np.abs(P[:, 0] - 50) > 10)
    assert len(cut) == 2 * len(full)
    d = np.array([0.5, 0.05, 0.5, 0.5])
    ns = np.array([[0, 0, 1], [0, 0, 1], [0, math.sin(0.5), math.cos(0.5)], [0, 0, 1.0]])
    nd = np.tile([0, 0, 1.0], (4, 1))
    assert ms.excess_mask(d, ns, nd, min_excess=0.1, max_angle_deg=20).tolist() == [True, False, False, True]


def test_passes_feed_lithocam_polish_unchanged():
    polish = pytest.importorskip("lithocam.polish")
    passes = ms.slice_passes(half_cylinder(), stepover=20.0, step=5.0, direction=(0, 0, 1))
    moves = polish.passes_to_moves(passes, clear_z=250.0)
    feeds = [m for m in moves if m[0] == "feed"]
    assert len(feeds) == sum(len(P) - 1 for P, _ in passes)
    assert all(abs(np.linalg.norm(m[2]) - 1) < 1e-9 for m in feeds)


def test_tool_moves_lead_angle_and_links_on_a_wall():
    """The studio step: on the wall, the axis is the radial normal leaned back against the travel by the lead angle
    (within the axis-rate limit), every pass is entered and left along its axis, and links run at the clearance."""
    lead = 10.0
    moves = ms.tool_moves(half_cylinder(), stepover=20.0, step=5.0, direction="z", lead=lead, axis_rate=0.0,
                          clear_z=260.0, entry_height=5.0)
    feeds = [m for m in moves if m[0] == "feed"]
    assert feeds and moves[0][0] == "rapid" and moves[0][1][2] == 260.0
    for k, m in enumerate(moves):
        if m[0] == "plunge":
            assert np.allclose(moves[k - 1][1], m[1] + 5.0 * m[2])          # entry along the tool axis
    for (k0, p0, a0), (k1, p1, a1) in zip(moves, moves[1:]):
        if k0 in ("feed", "plunge") and k1 == "feed":
            n = np.array([p1[0], p1[1], 0.0]) / math.hypot(p1[0], p1[1])     # wall normal (outward, radial)
            f = (p1 - p0) / np.linalg.norm(p1 - p0)
            assert math.degrees(math.acos(np.clip(a1 @ n, -1, 1))) == pytest.approx(lead, abs=1.5)
            assert a1 @ f < 0                                                 # leaned back against the feed
    assert ms.tool_moves(half_cylinder(), stepover=20.0, direction="z", clear_z=260.0, region="0,0,0,1,1,1") == []


@pytest.mark.xfail(strict=True, reason="KNOWN GAP (plans/KNOWN_GAPS_0.1.0a3.md, S3, 2026-12-07): on the KR120 without a "
                   "collision backend a link between slice passes runs as a joint move that takes the TCP 18 mm under "
                   "the stock bottom; the expansion refuses it (an error: no post, machine or simulation). a4: plan "
                   "that link (linkplan) instead of the straight joint move.")
def test_studio_step_expands_on_a_part():
    """The catalogue step runs through the studio expander (cam.GENERATORS) with a pad from the library."""
    try:
        from lithocam.studio.core import lc
    except ImportError:
        pytest.skip("_lithocam not built")
    from lithocam.studio import api, cam, catalog, program
    from test_studio_ops import dome
    spec = catalog.BY_ID["slice_passes"]
    assert spec.status == "done" and "slice_passes" in cam.GENERATORS and "slice_passes" in catalog.NO_CUTTER_MODEL
    api.Session("kr120")._check_params(spec, catalog.default_params(spec))     # every parameter is known
    tools = {t.id: t for t in lc.stone_tool_library().tools}
    t = dome()
    st = program.Station(robot="kr120", work_xyz=[1.6, 0.0, 0.3], stock=cam.stock_box(t, 3.0), material="granite")
    example_cable(st, wide=True)   # EXAMPLE: the plan turns the wrist past 270 deg (tests/cable_example.py)
    prog = program.Program("Slice", [program.Step("slice_passes", {"tool": "S8", "stepover": 15.0, "lead": 5.0,
                                                                   "feed": 1200.0, "rpm": 1500.0})])
    ex = program.expand(st, program.load_robot("kr120"), prog, tools, (t, cam.trimesh(t)))
    assert not ex.errors, ex.errors
    cuts = [r for r in ex.records if r.kind == "movel" and r.data.get("cut")]
    assert cuts and {round(r.data["v"], 6) for r in cuts} >= {20.0}             # 1200 mm/min
    assert any("5-axis" in m for m in ex.messages)
