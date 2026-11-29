# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The chord check at as many fractions as a move needs (statue.chord_counts), the repair ladder's candidates and
choice (studio.statue_repair), and the patches left for hand finishing (statue.hand_finish_patches)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from lithocam import statue as S
from lithocam.studio import statue_repair as RP


def test_chord_counts_grow_with_the_move_and_each_set_holds_the_one_before():
    n = S.chord_counts([0.1, 0.5, 1.0, 3.0, 6.0, 500.0], 1.0, 0.025)
    assert list(n) == sorted(n) and n[0] == 3 and n[-1] == S.CHORD_TS_MAX
    assert set(n) <= {3, 7, 15, 31, 63}
    for a, b in ((3, 7), (7, 15), (15, 31), (31, 63)):
        fa = {round(i / (a + 1.0), 9) for i in range(1, a + 1)}
        fb = {round(i / (b + 1.0), 9) for i in range(1, b + 1)}
        assert fa <= fb
    # the spacing rule: at most sqrt(2 r tol) between two checked points
    for L, r, tol in ((2.95, 1.0, 0.025), (6.0, 8.0, 0.025), (1.5, 1.0, 0.05)):
        c = int(S.chord_counts([L], r, tol)[0])
        assert L / (c + 1) <= math.sqrt(2 * r * tol) + 1e-9 or c == S.CHORD_TS_MAX


def _plane_with_spike(x: float, h: float):
    """A plane z = 0 with a thin spike of height h at (x, 0)."""
    V = [[-5, -5, 0], [9, -5, 0], [9, 5, 0], [-5, 5, 0]]
    F = [[0, 1, 2], [0, 2, 3]]
    b = 0.02
    V += [[x - b, -b, 0], [x + b, -b, 0], [x, b, 0], [x, 0, h]]
    F += [[4, 5, 7], [5, 6, 7], [6, 4, 7]]
    return np.array(V, float), np.array(F)


def test_the_chord_check_sees_an_entry_between_the_quarter_points():
    # the case of the head and fold Detail program (2026-11-22): a 2.95 mm move of a 1 mm ball that enters the part
    # by 0.06 mm near seven eighths of the move; a quarter, a half and three quarters read nothing
    V, F = _plane_with_spike(2.58, 0.06)
    q = S.MeshQuery(V, F, 0.5)
    T0, T1 = np.array([[0.0, 0.0, 0.0]]), np.array([[2.95, 0.0, 0.0]])
    A = np.array([[0.0, 0.0, 1.0]])
    old, _ = S.chord_moves(q, T0, A, T1, A, 1.0, 1.0, ts=S.CHORD_TS)
    new, _ = S.chord_moves(q, T0, A, T1, A, 1.0, 1.0, tol=0.025)
    assert old[0] < 0.01
    assert new[0] > 0.045
    R = np.array([np.diag([1.0, -1.0, -1.0])] * 2)         # tool z down: the ball centre is 1 mm above the tip
    pen, _ = S.posted_chords(q, np.vstack([T0, T1]), R, 1.0, 1.0, tol=0.05)
    assert pen[0] > 0.045


def test_settings_off_by_default_and_on_with_the_defaults():
    assert RP.settings(None) is None and RP.settings(False) is None and RP.settings("off") is None
    assert RP.settings({"enabled": False}) is None
    c = RP.settings(True, margin=1.0, tilt_max_deg=110.0)
    assert c["tilt_deg"] == RP.DEFAULTS["tilt_deg"] and c["_step"]["tilt_max_deg"] == 110.0
    assert max(c["tilt_deg"]) <= 10.0                       # the stated largest tilt about the ball centre
    c = RP.settings({"tilt_deg": [2.0], "spin_deg": []})
    assert c["tilt_deg"] == [2.0] and c["spin_deg"] == [] and c["table_deg"] == RP.DEFAULTS["table_deg"]


def test_tilted_axes_are_at_the_tilt_and_spread_round_the_axis():
    a = np.array([0.3, -0.5, 0.8])
    a /= np.linalg.norm(a)
    A = RP.tilted_axes(a, 6.0, 8)
    assert A.shape == (8, 3)
    assert np.allclose(np.degrees(np.arccos(A @ a)), 6.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(A, axis=1), 1.0)
    assert np.linalg.norm(A.mean(axis=0) - a * math.cos(math.radians(6.0))) < 1e-9


def test_end_levels_keep_the_cut_where_it_is():
    T = np.eye(4)
    T[:3, :3] = RP._rot(np.array([0.0, 1.0, 0.0]), 2.0)     # tool z somewhere down
    T[:3, 3] = [1.2, 0.1, 0.8]
    off = 0.006
    c0 = T[:3, 3] - T[:3, 2] * off
    cfg = RP.settings(True)
    seen = set()
    for rung, value, cands in RP.end_levels(T, off, cfg, ball=True):
        seen.add(rung)
        for X, de in cands:
            assert np.allclose(X[:3, :3] @ X[:3, :3].T, np.eye(3), atol=1e-12)
            if rung == "spin":          # the tip and the tool axis stay
                assert np.allclose(X[:3, 3], T[:3, 3]) and np.allclose(X[:3, 2], T[:3, 2]) and de == 0.0
            elif rung == "tilt":        # the ball centre stays, the axis turns by the tilt
                assert np.allclose(X[:3, 3] - X[:3, 2] * off, c0, atol=1e-12)
                assert math.degrees(math.acos(min(1.0, float(X[:3, 2] @ T[:3, 2])))) == pytest.approx(value, abs=1e-6)
            else:                       # the table: the same pose, another table angle (the caller turns it)
                assert np.allclose(X, T) and abs(de) == value
    assert seen == {"spin", "tilt", "table"}
    assert "tilt" not in {r for r, _, _ in RP.end_levels(T, off, cfg, ball=False)}


def test_pick_takes_the_largest_margin_then_the_least_travel():
    robot = SimpleNamespace(lower=np.radians([-170, -65, -180, -300, -130, -360.0]),
                            upper=np.radians([170, 85, 70, 300, 130, 360.0]))
    q0 = np.radians([0, 10, -20, 0, 60, 0.0])
    near_sing = np.radians([0, 10, -20, 0, 2, 0.0])         # the wrist almost straight
    far = np.radians([5, 12, -22, 10, 70, 5.0])
    nearer = np.radians([1, 10, -20, 2, 60, 1.0])
    assert RP.worst_margin(robot, near_sing) < RP.worst_margin(robot, far)
    assert RP.pick(robot, [(near_sing,), (far,)], q0)[0] is far
    lim = np.radians([0, 84.9, -20, 0, 60, 0.0])            # joint 2 at its limit
    assert RP.pick(robot, [(lim,), (nearer,)], q0)[0] is nearer


def test_hand_finish_patches_split_what_a_tool_reaches_from_what_none_does():
    trimesh = pytest.importorskip("trimesh")
    box = trimesh.creation.box(extents=(100.0, 100.0, 100.0))
    box.apply_translation([0.0, 0.0, 50.0])
    V, F = np.asarray(box.vertices, float), np.asarray(box.faces)
    model = S.make_model(V, F, 200.0, 40.0, 4.0, 80.0)
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    top, bottom = n[:, 2] > 0.9, n[:, 2] < -0.9
    gap = np.zeros(len(F))
    gap[top | bottom] = 5.0
    cut = S.Cutter("ball", 3.0, 3.0, 10.0, 3.0, 40.0)
    res = S.hand_finish_patches(V, F, gap, [("B6", cut)], model)
    cls = res["face_class"]
    assert (cls[top] == 1).all()            # the top is open: within reach, not cut
    assert (cls[bottom] == 2).all()         # the face on the table: no tool reaches it
    assert (cls[~(top | bottom)] == 0).all()
    kinds = {p["class"]: p for p in res["patches"]}
    assert set(kinds) == {"hand finishing", "within reach, not cut"}
    assert kinds["hand finishing"]["area_cm2"] == pytest.approx(100.0, rel=1e-6)
    assert res["summary"]["hand_finishing"]["patches"] == 1
