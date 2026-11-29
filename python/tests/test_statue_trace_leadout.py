# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Lead-out of a V-tool trace cut whose tip ends in the part (2026-11-21, planner3 item 2): the cut end the link
guard refuses gets a feed move along the tool axis to the first length the guard passes; the guard is unchanged; a
cut end the guard passes is left as it was; the lead-out never reads deeper than the cut pose."""
import math

import numpy as np
import pytest

from lithocam import statue as S
from lithocam.studio import statue_ops as O

V30 = S.Cutter("cone", 0.1, 3.0, 12.0, 3.0, 40.0, half_angle=math.radians(15.0))


@pytest.fixture(scope="module")
def notch():
    """A block with a V notch along the y axis on top: the valley line is x = 0, z = 0; its flanks rise at 30 deg
    from the horizontal (opening 120 deg, wider than the 30 deg V tool, so the tip reaches the valley bottom)."""
    h = 10.0 * math.tan(math.radians(30.0))
    sec = [(-10.0, -10.0), (10.0, -10.0), (10.0, h), (0.0, 0.0), (-10.0, h)]       # counter-clockwise in x, z
    Y = 12.0
    V = np.array([[x, -Y, z] for x, z in sec] + [[x, Y, z] for x, z in sec], float)
    n = len(sec)
    F = []
    for a, b, c in ((3, 4, 0), (3, 0, 1), (3, 1, 2)):          # the section, a fan from the notch vertex
        F.append([a, c, b])                                     # front (y = -Y), facing -y
        F.append([a + n, b + n, c + n])                         # back (y = +Y), facing +y
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, j + n], [i, j + n, i + n]]
    F = np.array(F)
    T = V[F]
    vol = np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6.0
    if vol < 0:
        F = F[:, ::-1]
    return S.make_model(V, F, table_radius=0.0, field_cell=0.25, field_max=12.0)


def _pass_moves(depth_end: float, e1: float = 30.0):
    """A trace pass along the valley, axis +z: the tip on the valley line, the last cut `depth_end` mm below it,
    then a retract 15 mm up the axis. Moves carry a table angle (as the E1 mode)."""
    a = np.array([0.0, 0.0, 1.0])
    at = {"e1": e1}
    ys = np.linspace(-6.0, 6.0, 9)
    out = [("rapid", np.array([0.0, ys[0], 15.0]), a, dict(at)), ("rapid", np.array([0.0, ys[0], 2.0]), a, dict(at)),
           ("plunge", np.array([0.0, ys[0], 0.0]), a, dict(at))]
    for y in ys[1:-1]:
        out.append(("feed", np.array([0.0, y, 0.0]), a, dict(at)))
    out.append(("feed", np.array([0.0, ys[-1], -depth_end]), a, dict(at)))
    out.append(("rapid", np.array([0.0, ys[-1], 15.0 - depth_end]), a, dict(at)))
    return out


def _guard(model):
    return O.CutterGuard(None, None, np.eye(4), np.eye(4), 0.0, model, V30, ball_tol=0.3, body=False)


def test_a_cut_ending_in_the_part_gets_a_lead_out_along_its_axis(notch):
    moves = _pass_moves(0.5)
    g = _guard(notch)
    end = moves[-2]
    assert g.cutting_refused(end[1][None], end[2][None])[0]          # the case of the head and fold: refused there
    out, rep = O.lead_outs(notch, V30, moves)
    assert rep["lead_outs"] == 1 and rep["lead_outs_not_found"] == 0
    assert len(out) == len(moves) + 1
    lo = out[-2]
    assert lo[0] == "feed" and out[-1] is moves[-1] and out[-3] is moves[-2]
    d = lo[1] - end[1]
    assert np.allclose(d / np.linalg.norm(d), end[2])                 # along the tool axis
    assert float(np.linalg.norm(d)) in O.LEAD_OUT_MM
    assert not g.cutting_refused(lo[1][None], lo[2][None])[0]        # the guard passes where the link starts
    m = O.LEAD_OUT_MARGIN_MM
    assert not g.cutting_refused(lo[1][None] - lo[2][None] * m, lo[2][None])[0]   # and with the margin
    shorter = [x for x in O.LEAD_OUT_MM if x < float(np.linalg.norm(d))]
    if shorter:                                                       # the first length that passes with it
        P = end[1][None] + end[2][None] * np.asarray(shorter)[:, None]
        A = np.repeat(end[2][None], len(P), 0)
        assert (g.cutting_refused(P, A) | g.cutting_refused(P - A * m, A)).all()
    assert lo[3] == {"e1": 30.0} and lo[3] is not end[3]             # the cut's table angle, its own dict


def test_the_lead_out_never_reads_deeper_than_the_cut_pose(notch):
    moves = _pass_moves(0.5)
    out, _ = O.lead_outs(notch, V30, moves)
    end, lo = moves[-2], out[-2]
    g = _guard(notch)
    t = np.linspace(0.0, 1.0, 41)
    P = end[1][None] + (lo[1] - end[1])[None] * t[:, None]
    b = g.pen_bound(P, np.repeat(end[2][None], len(P), 0))
    # the bound is inf (over the tolerance with a centre inside) or a finite depth: it never rises along the
    # lead-out by more than the slack between its two chains (2026-11-21: a pose with a centre inside is measured on
    # the 0.02 mm inside chain, a pose without on the 0.25 mm chain, whose bound reads up to h tan(half angle) higher)
    fin = np.where(np.isfinite(b), b, 1e9)
    slack = O.CutterGuard.FINE_STEP_MM * math.tan(V30.half_angle)
    assert np.all(np.diff(fin) <= slack + 1e-6)
    assert fin[-1] <= 0.3 and np.all(fin <= fin[0] + 1e-9)


def test_a_cut_end_the_guard_passes_is_left_as_it_was(notch):
    moves = _pass_moves(-0.5)                       # the last cut 0.5 mm above the valley line: clear
    g = _guard(notch)
    assert not g.cutting_refused(moves[-2][1][None], moves[-2][2][None])[0]
    out, rep = O.lead_outs(notch, V30, moves)
    assert rep["lead_outs"] == 0 and len(out) == len(moves)
    assert all(a is b for a, b in zip(out, moves))


def test_an_end_within_the_margin_of_a_refusal_gets_a_lead_out(notch):
    """An end the guard passes but would refuse LEAD_OUT_MARGIN_MM deeper (a tip on the surface: the guard's inside
    rule flips on a hair of depth, and the planned pose differs from the generated one by micrometres) gets the
    lead-out too; an end farther than the margin from a refusal does not."""
    g = _guard(notch)
    a = np.array([0.0, 0.0, 1.0])
    depths = np.arange(-0.5, 0.8, 0.01)
    P = np.array([[0.0, 6.0, -d] for d in depths])
    ref = g.cutting_refused(P, np.repeat(a[None], len(P), 0))
    first = float(depths[int(np.argmax(ref))])                      # the shallowest refused depth
    assert ref.any() and not ref[0]
    moves = _pass_moves(first - 0.05)                                # passes, but within 0.1 mm of a refusal
    assert not g.cutting_refused(moves[-2][1][None], a[None])[0]
    out, rep = O.lead_outs(notch, V30, moves)
    assert rep["lead_outs"] == 1 and out[-2][0] == "feed"
    out, rep = O.lead_outs(notch, V30, _pass_moves(first - 0.2))     # 0.2 mm short of a refusal: left as it is
    assert rep["lead_outs"] == 0


def test_no_passing_length_leaves_the_end_and_counts_it(notch):
    moves = _pass_moves(0.5)
    out, rep = O.lead_outs(notch, V30, moves, lengths=(0.05, 0.1))   # too short to leave the part
    assert rep["lead_outs"] == 0 and rep["lead_outs_not_found"] == 1
    assert len(out) == len(moves)
