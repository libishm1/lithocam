# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The robot's links against the stone on their real collision meshes (studio.stock_guard.MeshCover, O61, owner
2026-11-30): the cover is never smaller than the mesh (every vertex and every surface point of every IRB 6700 link
mesh lies in a fine ball and in that ball's coarse ball), and the gap it reads is a lower bound of the brute-force
distance from the mesh to the stone model that is at most the fine radius plus the model's interpolation under it."""
import math
from pathlib import Path

import numpy as np
import pytest

from lithocam.studio import program
from lithocam.studio import stock_guard as SG
from needs_core import needs_core

MESHES = Path(program.CELLS) / "meshes" / "irb6700"
LINKS = ("link_1", "link_2", "link_3", "link_4", "link_5", "link_6")


def _inside(cov, P):
    """Per point: in some fine ball, and in the coarse ball of that fine ball (chunked brute force)."""
    grp = np.repeat(np.arange(len(cov.c)), np.diff(cov.start))
    ok = np.zeros(len(P), bool)
    for j in range(len(cov.c)):
        near = np.linalg.norm(P - cov.c[j], axis=1) <= cov.r[j]
        if not near.any():
            continue
        idx = np.nonzero(near & ~ok)[0]
        if not len(idx):
            continue
        fc, fr = cov.fc[grp == j], cov.fr[grp == j]
        for a in range(0, len(idx), 2000):
            ii = idx[a:a + 2000]
            d = np.linalg.norm(P[ii, None, :] - fc[None], axis=2) <= fr[None]
            ok[ii] |= d.any(axis=1)
    return ok


def test_the_link_meshes_are_convex_and_hold_their_own_vertices():
    for link in LINKS:
        T = SG.read_stl(MESHES / (link + ".stl"))
        assert SG.holds_points(T, T.reshape(-1, 3), 1e-3)
    T = SG.read_stl(MESHES / "link_3.stl")
    far = T.reshape(-1, 3).max(axis=0) + 5.0
    assert not SG.holds_points(T, far[None], 1e-3)


@pytest.mark.parametrize("link", LINKS)
def test_every_vertex_and_surface_point_of_the_link_mesh_is_in_the_cover(link):
    T = SG.read_stl(MESHES / (link + ".stl"))
    cov = SG.MeshCover(T)
    assert cov.fr.max() <= SG.ARM_MESH_FINE_MM * (1 + 1e-6)
    V = np.unique(T.reshape(-1, 3), axis=0)
    assert _inside(cov, V).all(), "a mesh vertex outside the cover"
    rng = np.random.default_rng(7)
    w = rng.dirichlet([1.0, 1.0, 1.0], size=len(T) * 4)
    P = np.einsum("kc,kcd->kd", w, np.repeat(T, 4, axis=0))
    E = np.concatenate([T[:, 0] * (1 - t) + T[:, 1] * t for t in (0.25, 0.5, 0.75)])     # points on the edges
    assert _inside(cov, np.concatenate([P, E])).all(), "a surface point outside the cover"


class _Arm:
    """ArmFK stand-in: one link at a fixed frame."""

    def __init__(self, T):
        self.links = ["link_3"]
        self.T = T
        self.reach = np.zeros(6)

    def frames(self, Q):
        return {"link_3": np.repeat(self.T[None], len(np.atleast_2d(Q)), axis=0)}


@needs_core
def test_the_mesh_gap_is_a_lower_bound_of_the_brute_force_distance_and_close_to_it():
    T = SG.read_stl(MESHES / "link_3.stl")
    cell = 6.0
    lo, hi = np.array([-300.0, -300.0, -200.0]), np.array([300.0, 300.0, 0.0])
    n = np.round((hi - lo) / cell).astype(int) + 1
    stone = np.ones(tuple(n), bool)
    m = SG.StockModel(np.where(stone, -1.0, 1.0).astype(np.float32), lo, cell)
    caps = [("link_3", a, b, r) for a, b, r in SG.profile_capsules(T.reshape(-1, 3))]
    g = SG.StockGuard(None, type("R", (), {"dof": 6})(), np.eye(4), np.eye(4), 0.0, m, [], {"arm": 10.0}, None,
                      None)
    g.arm = _Arm(np.eye(4))
    loc, rad, lk = [], [], []
    for ln, a, b, r in caps:
        L = float(np.linalg.norm(b - a))
        k = max(int(math.ceil(L / g.ARM_STEP_MM)), 1)
        for x in np.linspace(0.0, 1.0, k + 1):
            loc.append(a + (b - a) * x)
            rad.append(math.sqrt(r * r + (L / k / 2.0) ** 2))
            lk.append(ln)
    g._arm_p, g._arm_r, g._arm_l = np.asarray(loc), np.asarray(rad), np.asarray(lk)
    g._arm_sel = {"link_3": np.arange(len(loc))}
    g._arm_r_cat = g._arm_r
    g._arm_link_idx = np.zeros(len(loc), int)
    g._arm_off = np.array([0])
    g._mesh = {"link_3": SG.MeshCover(T)}
    g.arm_pad = 0.0
    g._to_part = lambda E: np.repeat(np.eye(4)[None], len(np.atleast_1d(E)), axis=0)
    # the link held above the stone top (z = 0) at heights that put its lowest point 5 to 60 mm over it
    zmin = float(T[..., 2].min())
    rng = np.random.default_rng(3)
    Vs = np.concatenate([T.reshape(-1, 3), np.einsum("kc,kcd->kd", rng.dirichlet([1, 1, 1], len(T) * 8),
                                                     np.repeat(T, 8, axis=0))])
    nodes = lo + np.argwhere(stone) * cell
    top = nodes[nodes[:, 2] >= nodes[:, 2].max() - 1e-6]     # above the top, the nearest stone node is on it
    for lift in (5.0, 12.0, 30.0, 60.0):
        M = np.eye(4)
        M[:3, 3] = [0.0, 0.0, lift - zmin]
        g.arm.T = M
        _, cap, _ = g.arm_gaps(np.zeros((1, 6)), [0.0], refine_below=1e9)
        W = Vs + M[:3, 3]
        brute = float("inf")
        for a in range(0, len(W), 200):          # distance to the model's stone: balls of h about the stone nodes
            d = np.linalg.norm(W[a:a + 200, None, :] - top[None], axis=2).min(axis=1) - m.h
            brute = min(brute, float(d.min()))
        g_mesh = float(cap[0])
        assert g_mesh <= brute + 1e-6, (lift, g_mesh, brute)
        assert g_mesh >= brute - SG.ARM_MESH_FINE_MM - cell, (lift, g_mesh, brute)
        g._mesh, keep = {}, g._mesh
        _, only_caps, _ = g.arm_gaps(np.zeros((1, 6)), [0.0], refine_below=1e9)
        g._mesh = keep
        assert g_mesh >= float(only_caps[0]) - 1e-9            # the larger of two lower bounds
