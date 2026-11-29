# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Gouge check and lift of V-tool trace cuts (2026-11-21, planner4 item 1): a cut sample the link guard refuses
(the same guard, the same 0.3 mm) is lifted along its own axis to the smallest lift that passes; the middle of each
cut move passes too; samples the guard passes are left where they are; a posted V cut the guard refuses is a
CUT_GOUGE error."""
import math

import numpy as np
import pytest

from lithocam import statue as S
from lithocam.studio import statue_ops as O

V30 = S.Cutter("cone", 0.1, 3.0, 12.0, 3.0, 40.0, half_angle=math.radians(15.0))
AX = np.array([0.0, 0.0, 1.0])


@pytest.fixture(scope="module")
def notch():
    """A block with a V notch along the y axis on top: the valley line is x = 0, z = 0; flanks at 30 deg."""
    h = 10.0 * math.tan(math.radians(30.0))
    sec = [(-10.0, -10.0), (10.0, -10.0), (10.0, h), (0.0, 0.0), (-10.0, h)]
    Y = 12.0
    V = np.array([[x, -Y, z] for x, z in sec] + [[x, Y, z] for x, z in sec], float)
    n = len(sec)
    F = []
    for a, b, c in ((3, 4, 0), (3, 0, 1), (3, 1, 2)):
        F.append([a, c, b])
        F.append([a + n, b + n, c + n])
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, j + n], [i, j + n, i + n]]
    F = np.array(F)
    T = V[F]
    if np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() < 0:
        F = F[:, ::-1]
    return S.make_model(V, F, table_radius=0.0, field_cell=0.25, field_max=12.0)


def _guard(model):
    return O.CutterGuard(None, None, np.eye(4), np.eye(4), 0.0, model, V30, ball_tol=0.3, body=False)


def _pass(depths):
    """A trace pass along the valley line, axis +z, the tip `depths[k]` mm under the valley line."""
    d = np.asarray(depths, float)
    tips = np.c_[np.zeros(len(d)), np.linspace(-6.0, 6.0, len(d)), -d]
    return S.Pass(tips, np.repeat(AX[None], len(d), 0), tips.copy(), "trace", False)


def test_refused_samples_rise_along_their_axis_until_the_guard_passes(notch):
    depths = [0.0, 0.0, 0.6, 0.8, 0.6, 0.0, -0.4, -0.4, 0.5]
    p = _pass(depths)
    g = _guard(notch)
    before = g.cutting_refused(p.tips, p.axes)
    assert before[2] and before[3] and before[4] and before[8] and not before[6]
    out, rep = O.trace_gouge_lift(notch, V30, [p])
    assert len(out) == 1 and len(out[0].tips) == len(depths)
    q = out[0]
    assert rep["gouge_checked"] == len(depths) and rep["gouge_over_tol"] == int(before.sum())
    assert rep["gouge_dropped"] == 0 and rep["gouge_splits"] == 0
    assert not g.cutting_refused(q.tips, q.axes).any()                    # the guard passes every sample
    m = O.LEAD_OUT_MARGIN_MM
    assert not g.cutting_refused(q.tips - q.axes * m, q.axes).any()       # and with the margin
    d = q.tips - p.tips
    lift = d @ AX
    assert np.allclose(d, lift[:, None] * AX[None])                       # moved along the tool axis only
    assert np.all(lift >= -1e-12)                                         # never deeper
    assert lift[6] == 0.0 and lift[7] == 0.0                              # clear samples stay where they were
    assert np.all(lift[[2, 3, 4, 8]] > 0)
    assert np.array_equal(q.axes, p.axes) and np.array_equal(q.centres, q.tips)
    assert rep["gouge_lifted"] == int((lift > 0).sum())
    assert rep["gouge_lift_max_mm"] == pytest.approx(float(lift.max()), abs=1e-3)
    assert rep["gouge_depth_lost_mean_mm"] == pytest.approx(float(lift.mean()), abs=1e-3)


def test_the_lift_is_the_smallest_that_passes(notch):
    p = _pass([0.7] * 5)
    g = _guard(notch)
    out, rep = O.trace_gouge_lift(notch, V30, [p])
    lift = (out[0].tips - p.tips) @ AX
    m = O.LEAD_OUT_MARGIN_MM
    low = np.maximum(lift - 2 * O.TRACE_LIFT_RES_MM, 0.0)                 # two resolution steps lower: refused
    T = p.tips + AX[None] * low[:, None]
    assert (g.cutting_refused(T, p.axes) | g.cutting_refused(T - AX[None] * m, p.axes)).all()
    assert rep["gouge_lift_median_mm"] == pytest.approx(float(np.median(lift)), abs=1e-3)


def test_passes_the_guard_passes_are_returned_untouched(notch):
    p = _pass([-0.5] * 6)                                                 # 0.5 mm above the valley line
    out, rep = O.trace_gouge_lift(notch, V30, [p])
    assert out[0] is p
    assert rep["gouge_lifted"] == 0 and rep["gouge_over_tol"] == 0 and rep["gouge_depth_lost_mean_mm"] == 0.0


def test_the_middle_of_a_cut_move_passes_too(notch):
    """After the lift no middle of a cut move (tip on the line, mean axis) is refused, on a pass of random depths."""
    rng = np.random.default_rng(3)
    depths = rng.uniform(-0.2, 0.9, 25)
    p = _pass(depths)
    g = _guard(notch)
    out, rep = O.trace_gouge_lift(notch, V30, [p])
    for q in out:
        Tm = 0.5 * (q.tips[:-1] + q.tips[1:])
        Am = q.axes[:-1] + q.axes[1:]
        Am /= np.linalg.norm(Am, axis=1, keepdims=True)
        assert not g.cutting_refused(Tm, Am).any()
        assert not g.cutting_refused(q.tips, q.axes).any()


def test_a_sample_with_no_passing_lift_is_dropped_and_the_pass_split(notch):
    """A tool lying along the flank cannot be freed by moving along its own axis within the search: the sample is
    dropped, the pass is split there, and nothing refused is returned."""
    tips = np.c_[np.full(7, 3.0), np.linspace(-6, 6, 7), np.full(7, 3.0 * math.tan(math.radians(30.0)) + 0.6)]
    axes = np.repeat(AX[None], 7, 0)
    bad_axis = np.array([-math.cos(math.radians(30.0)), 0.0, -math.sin(math.radians(30.0))])   # down the flank
    tips[3] = [3.0, 0.0, 3.0 * math.tan(math.radians(30.0)) - 0.5]
    axes[3] = bad_axis
    p = S.Pass(tips, axes, tips.copy(), "trace", False)
    g = _guard(notch)
    assert g.cutting_refused(tips, axes)[3]
    out, rep = O.trace_gouge_lift(notch, V30, [p], ladder=(0.05, 0.1))
    assert rep["gouge_dropped"] >= 1
    assert sum(len(q.tips) for q in out) == 7 - rep["gouge_dropped"]
    assert len(out) >= 2 or rep["gouge_dropped"] > 1
    for q in out:
        assert len(q.tips) >= 2 and not g.cutting_refused(q.tips, q.axes).any()


def _moves(p):
    out = [("rapid", p.tips[0] + 10 * AX, AX), ("plunge", p.tips[0], AX)]
    out += [("feed", t, a) for t, a in zip(p.tips[1:], p.axes[1:])]
    out.append(("rapid", p.tips[-1] + 10 * AX, AX))
    return out


def test_posted_v_cut_the_guard_refuses_is_a_cut_gouge_error(notch, monkeypatch):
    p = _pass([0.0, 0.6, 0.8, 0.6, 0.0])
    monkeypatch.setitem(O._LAST_STEP, "guard", {"model": "test", "cutter": O._cutter_data(V30)})
    monkeypatch.setattr(O, "_resolve_model", lambda ref: notch)
    O.take_issues()
    rep = O.posted_cone_check(_moves(p))
    assert rep["samples_checked"] == 5 and rep["over_tol"] == 3 and rep["tol_mm"] == 0.3
    iss = O.take_issues()
    assert len(iss) == 1 and iss[0]["code"] == "CUT_GOUGE" and iss[0]["severity"] == "error"
    assert iss[0]["limit"] == 0.3
    out, _ = O.trace_gouge_lift(notch, V30, [p])
    rep = O.posted_cone_check(_moves(out[0]))                             # the lifted trace: nothing to report
    assert rep["over_tol"] == 0 and O.take_issues() == []


def test_posted_check_is_for_v_tools_only(notch, monkeypatch):
    ball = S.Cutter("ball", 3.0, 3.0, 15.0, 3.0, 42.0)
    monkeypatch.setitem(O._LAST_STEP, "guard", {"model": "test", "cutter": O._cutter_data(ball)})
    assert O.posted_cone_check(_moves(_pass([0.5] * 4))) is None
    monkeypatch.setitem(O._LAST_STEP, "guard", None)
    assert O.posted_cone_check(_moves(_pass([0.5] * 4))) is None
