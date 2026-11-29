# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The look of the 3D view, checked without a display (offscreen, null renderer): what the scene is given.

Lines are drawn unlit in the colours of the table (the lit material washed them to white and yellow); a dense cut
pass is blended; refused moves are dashed, marked at both ends and coloured apart from the freed pieces; freed
pieces are outlines; a near-black link is lifted so it shades; the ground, grid and path follow the look; the cell
view frames the whole robot and the work; a framed place puts the camera outside the robot."""
import math
import os

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from PySide6.QtWidgets import QApplication  # noqa: E402

from lithocam.studio import theme  # noqa: E402


@pytest.fixture(scope="module")
def view():
    from lithocam.studio import app as A
    from lithocam.studio import view3d as V
    A.offscreen_guard()
    app = QApplication.instance() or QApplication([])
    theme.set_mode("light")
    v = V.CellView()
    yield app, V, v
    theme.set_mode("light")


def _path():
    t = np.linspace(0, 1, 41)
    pts = np.c_[0.5 + 0.1 * t, 0.1 * np.sin(8 * t), 0.2 + 0.0 * t]
    feed = np.r_[np.zeros(10, bool), np.ones(25, bool), np.zeros(6, bool)]
    ok = np.ones(41, bool)
    ok[30:34] = False                                        # a refused run of moves
    return pts, feed, ok


def _ents(v, key):
    return [e for e in v._ents.get(key, []) if hasattr(e, "colours")]


def test_lines_are_unlit_and_take_the_colours_of_the_table(view):
    app, V, v = view
    from PySide6.Qt3DRender import Qt3DRender
    for look in ("light", "dark"):
        theme.set_mode(look)
        pts, feed, ok = _path()
        v.set_path(pts, feed, ok)
        cols = {tuple(np.round(c, 6)) for e in _ents(v, "path") for c in e.colours}
        want = {tuple(np.round(theme.rgb(t), 6)) for t in ("path_cut", "path_air", "path_bad")}
        assert cols == want, (look, cols)
        grid = {tuple(np.round(c, 6)) for e in _ents(v, "grid") for c in e.colours}
        assert tuple(np.round(theme.rgb("view_grid"), 6)) in grid and \
            tuple(np.round(theme.rgb("view_grid_axis"), 6)) in grid
        for e in _ents(v, "path") + _ents(v, "grid"):
            mats = [c for c in e.components() if isinstance(c, Qt3DRender.QMaterial)]
            assert mats and mats[0].objectName() == "lithocam_unlit"
            for tech in mats[0].effect().techniques():
                for rp in tech.renderPasses():
                    code = bytes(rp.shaderProgram().fragmentShaderCode()).decode()
                    assert "phong" not in code.lower() and "color.rgb" in code
    theme.set_mode("light")


def test_the_path_and_grid_follow_a_change_of_the_look(view):
    app, V, v = view
    theme.set_mode("light")
    pts, feed, ok = _path()
    v.set_path(pts, feed, ok)
    theme.set_mode("dark")                                   # no new set_path: CellView.restyle redraws
    cols = {tuple(np.round(c, 6)) for e in _ents(v, "path") for c in e.colours}
    assert tuple(np.round(theme.rgb("path_cut", "dark"), 6)) in cols
    assert tuple(np.round(theme.rgb("path_cut", "light"), 6)) not in cols
    assert v.win.defaultFrameGraph().clearColor().name() == theme.c("view_bg", "dark")
    theme.set_mode("light")
    assert v.win.defaultFrameGraph().clearColor().name() == theme.c("view_bg", "light")


def test_a_dense_cut_pass_is_blended_and_cut_and_air_differ(view):
    app, V, v = view
    from PySide6.Qt3DRender import Qt3DRender
    pts, feed, ok = _path()
    v.set_path(pts, feed, ok)
    cut = [e for e in _ents(v, "path") if np.allclose(e.colours[0], theme.rgb("path_cut"))][0]
    mat = [c for c in cut.components() if isinstance(c, Qt3DRender.QMaterial)][0]
    codes = []
    for tech in mat.effect().techniques():
        for rp in tech.renderPasses():
            prog = rp.shaderProgram()
            codes.append(bytes(prog.fragmentShaderCode()).decode())
    assert codes and all("{:.3f}".format(V.CellView.CUT_ALPHA) in c for c in codes) and V.CellView.CUT_ALPHA < 1
    for look in ("light", "dark"):
        a, b = theme.c("path_cut", look), theme.c("path_air", look)
        assert abs(theme.luminance(a) - theme.luminance(b)) > 0.02 or a[1:3] != b[1:3]
        assert theme.contrast(a, theme.c("view_bg", look)) >= 3.0 and theme.contrast(b, theme.c("view_bg", look)) >= 3


def test_refused_moves_are_dashed_marked_and_apart_from_the_freed_pieces(view):
    app, V, v = view
    pts, feed, ok = _path()
    v.set_path(pts, feed, ok)
    bad = [e for e in _ents(v, "path") if np.allclose(e.colours[0], theme.rgb("path_bad"))]
    assert len(bad) == 1
    n_bad = int((~ok[1:]).sum())
    assert len(bad[0].colours) > n_bad + 6                   # dashes and a cross at each end of the run
    assert len(V.end_marks(np.zeros((2, 3)))) == 6
    d = V.dashes(np.array([[[0, 0, 0], [0.1, 0, 0]]]), 0.01)
    assert len(d) == 5 and all(np.linalg.norm(s[1] - s[0]) < 0.011 for s in d)
    for look in ("light", "dark"):
        bad_c = np.array(theme.rgb("path_bad", look))
        for tok in ("piece_fails", "piece_contact", "piece_ok", "path_cut", "path_air"):
            assert np.abs(bad_c - np.array(theme.rgb(tok, look))).max() > 0.3, (look, tok)


def test_freed_pieces_are_outlines(view):
    app, V, v = view
    from PySide6.Qt3DExtras import Qt3DExtras
    from lithocam.studio.view3d import box_tris
    tris = np.asarray(box_tris([0.1, 0.1, 0.1])).reshape(-1, 3)
    Vt, F = np.unique(np.round(tris, 9), axis=0, return_inverse=True)
    F = F.reshape(-1, 3)
    piece = {"mesh": (Vt * 1000.0, F), "state": "tips", "contacts": [], "stable": True}
    v.set_pieces([piece], np.eye(4))
    ents = v._ents["pieces"]
    assert ents and all(hasattr(e, "colours") for e in ents)              # lines only
    assert len(ents[0].colours) == 12                                     # the cube's 12 edges, no diagonals
    for e in ents:
        assert not any(isinstance(c, (Qt3DExtras.QPhongAlphaMaterial, Qt3DExtras.QPhongMaterial))
                       for c in e.components())
    v.set_pieces([], np.eye(4))


def test_a_near_black_link_is_lifted_so_it_shades():
    from lithocam.studio import view3d as V
    assert V.link_rgb((0.05, 0.05, 0.05)) == theme.rgb("scene_dark_link")
    assert V.link_rgb((0.9, 0.4, 0.1)) == (0.9, 0.4, 0.1)


@pytest.mark.parametrize("yaw, pitch", [(-50, 25), (-90, 89), (0, 0), (120, 10), (200, 60)])
def test_framing_a_box_puts_the_camera_outside_it(yaw, pitch):
    from lithocam.studio import view3d as V
    rng = np.random.default_rng(7)
    for _ in range(20):
        lo = rng.uniform(-1, 1, 3)
        hi = lo + rng.uniform(0.05, 1.5, 3)
        c = (lo + hi) / 2
        for aspect in (0.6, 1.0, 16 / 9):
            d = V.fit_distance(0.5 * float(np.linalg.norm(hi - lo)), 40.0, aspect)
            eye = V.eye_position(c, math.radians(yaw), math.radians(pitch), d)
            assert not np.all((eye > lo) & (eye < hi))
            # the whole box is inside the view cone (its bounding sphere is)
            r = 0.5 * float(np.linalg.norm(hi - lo))
            half = min(math.radians(20), math.atan(math.tan(math.radians(20)) * aspect))
            assert r / d <= math.sin(half) + 1e-9


@pytest.fixture(scope="module")
def studio():
    from lithocam.studio import app as A
    from lithocam.studio import planner
    A.offscreen_guard()
    app = QApplication.instance() or QApplication([])
    old = planner.make_backend
    planner.make_backend = lambda station, cells: None
    w = A.Studio()
    yield app, w
    w.close()
    planner.make_backend = old


def test_the_cell_view_frames_the_whole_robot_and_the_work(studio):
    app, w = studio
    from lithocam.studio import view3d as V
    q = w.robot_panel.q
    lo, hi = w.cell_box(q)
    pts = np.array([T[:3, 3] for T in w.robot.link_transforms(q).values()])
    assert np.all(pts >= lo) and np.all(pts <= hi)
    c, diag = w._work_centre()
    assert np.all(c - diag / 2 >= lo - 1e-9) and np.all(c + diag / 2 <= hi + 1e-9)
    w._fit_part_and_robot()
    win = w.view.win
    eye = V.eye_position(win.center, win.yaw, win.pitch, win.dist)
    assert not np.all((eye > lo) & (eye < hi))
    assert win.dist >= V.fit_distance(0.5 * float(np.linalg.norm(hi - lo)), 40.0, win.aspect()) - 1e-9


def test_a_framed_place_keeps_the_camera_outside_the_robot(studio):
    app, w = studio
    from lithocam.studio import cost_util as U, view3d as V
    w.sim_q = np.array([w.robot_panel.q])                     # a result of one sample: the robot as it stands
    body = U.robot_points(w, 0)
    assert len(body) >= 6
    tcp = body[-1]
    assert U.frame_points(w, np.vstack([tcp[None], body]), pad_m=U.ROBOT_PAD_M)
    win = w.view.win
    lo, hi = body.min(0) - U.ROBOT_PAD_M, body.max(0) + U.ROBOT_PAD_M
    eye = V.eye_position(win.center, win.yaw, win.pitch, win.dist)
    assert not np.all((eye > lo) & (eye < hi))
    w.sim_q = np.zeros((0, 6))
