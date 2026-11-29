# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Statue tooling options (examples/data/statue_tooling.csv: maker-datasheet holders, skipped options with reasons),
the extension in the cutter stack and the TCP, the stepped-cantilever compliance, and the coverage measured from a
posted RAPID program (ball centres back in the part frame with the table angle undone)."""
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lithocam import interaction
from lithocam import statue as S

from test_statue import grid_block
from needs_core import needs_core  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TOOLING = ROOT / "examples" / "data" / "statue_tooling.csv"


def _tool(tid, kind, d, shank, stickout=60.0, flute=20.0, **kw):
    t = dict(id=tid, kind=kind, diameter=d, flute_length=flute, shank_diameter=shank, stickout=stickout,
             corner_radius=0.0, taper_angle=0.0, tip_angle=0.0, tip_diameter=0.0)
    t.update(kw)
    return SimpleNamespace(**t)


def test_tooling_options_use_only_sourced_numbers_and_skip_with_a_reason():
    tools = {"B12": _tool("B12", "BallEndMill", 12, 12), "B16": _tool("B16", "BallEndMill", 16, 16),
             "B6": _tool("B6", "BallEndMill", 6, 6), "B6W": _tool("B6W", "BallEndMill", 6, 6, stickout=42.0,
                                                                  flute=15.0)}
    opts = {o["option"]: o for o in S.tooling_options(TOOLING, tools)}
    ext = opts["ext_erm20"]
    assert ext["status"] == "ok"
    assert ext["extension"] == [(28.0, 42.5), (16.0, 60.0)]          # head D x L1, shank D1 x (L - collet 40)
    assert ext["projection_mm"] == pytest.approx(102.5)
    assert ext["holder_part_no"] == "2616.22060" and "S1 p.56" in ext["sources"]
    assert opts["long_b16"]["status"] == "skip" and opts["long_b16"]["reason"]
    assert opts["long_b16"]["tool_overall_length"] is None             # not sourced: left empty
    # the slim ERM 11 extension and the sourced 6 mm ball on it (2026-11-16): 131 mm out of the ER32 collet face
    for k in ("ext_erm11", "ball6"):
        assert opts[k]["status"] == "ok"
        assert opts[k]["extension"] == [(16.0, 21.0), (16.0, 110.0)] and opts[k]["projection_mm"] == pytest.approx(131)
    b6 = opts["ball6"]
    assert b6["tool"] == "B6W" and b6["tool_overall_length"] == 60.0 and b6["tool_stickout_mm"] == pytest.approx(42)
    assert "accepted by the owner 2026-11-16" in b6["needs_owner"]         # the 18 mm insertion: ruled, recorded
    assert b6["wet_only"] == "yes"
    # a library stickout that does not match overall length minus insertion is refused
    o = {o["option"]: o for o in S.tooling_options(TOOLING, dict(tools, B6W=_tool("B6W", "BallEndMill", 6, 6)))}
    assert o["ball6"]["status"] == "skip" and "overall length minus insertion" in o["ball6"]["reason"]
    # a shank outside the extension collet's range is refused
    swap = {"B12": _tool("B12", "BallEndMill", 16, 16)}
    o = {o["option"]: o for o in S.tooling_options(TOOLING, swap)}["ext_erm20"]
    assert o["status"] == "skip" and "collet range" in o["reason"]


@needs_core
def test_statue_tools_mark_the_wet_only_diamond_tools():
    lib = ROOT / "examples" / "data" / "statue_tools.csv"
    c = S.tool_coolant(lib)
    from lithocam.studio.core import lc
    ids = {t.id for t in lc.read_tool_library(str(lib)).tools}           # the core reader ignores the new columns
    assert set(c) == ids
    assert all(v["wet_only"] and v["coolant_route"] == "external" for v in c.values())   # all diamond, no hole stated
    t = {x.id: x for x in lc.read_tool_library(str(lib)).tools}["B6W"]
    assert (t.diameter, t.flute_length, t.shank_diameter, t.stickout) == (6.0, 15.0, 6.0, 42.0)


def test_extension_joins_the_holder_stack_and_the_tcp():
    from lithocam.studio import program, spindles
    t = _tool("B12", "BallEndMill", 12, 12, stickout=70.0)
    sp = spindles.preset("irb6700_example")
    c0 = S.cutter_from_tool(t, sp)
    c1 = S.cutter_from_tool(t, sp, [(28.0, 42.5), (16.0, 60.0)])
    assert c1.holder[:2] == ((14.0, 42.5), (8.0, 60.0)) and c1.holder[2:] == c0.holder
    st = program.Station(robot="irb6700", spindle="irb6700_example", tool_extensions={"B12": 102.5})
    st0 = program.Station(robot="irb6700", spindle="irb6700_example")
    assert (st.tool_tcp(t)[2, 3] - st0.tool_tcp(t)[2, 3]) * 1000 == pytest.approx(102.5)
    assert S.parse_extension("28,42.5; 16,60") == [(28.0, 42.5), (16.0, 60.0)]


def test_cantilever_compliance_matches_the_two_segment_formula_and_the_cube_law():
    F, E = 10.0, 200e3
    two = interaction.stepped_cantilever_tip_deflection(F, E, 12.0, 50.0, 0.8, 20.0, 16.0)
    assert S.cantilever_compliance([(0.8 * 16.0, 20.0), (12.0, 50.0)]) * F / E == pytest.approx(two)
    a = S.cantilever_compliance([(16.0, 80.0)])
    b = S.cantilever_compliance([(16.0, 160.0)])
    assert b / a == pytest.approx(8.0)
    t = _tool("B16", "BallEndMill", 16, 16, stickout=80.0, flute=40.0)
    r = S.long_reach_check("marble", t, 160.0, (), 7.7, 3.0, 2000.0, 8000.0, baseline_stickout=80.0)
    assert r["compliance_vs_baseline"] == pytest.approx(8.0)
    assert r["force_N"] > r["force_N_low"] > 0                          # the spread of the sourced marble rows
    assert "deflection_mm" not in r and any("tool_E" in m for m in r["missing"])   # no sourced modulus: said
    r2 = S.long_reach_check("marble", t, 160.0, (), 7.7, 3.0, 2000.0, 8000.0, tool_E_gpa=200.0)
    assert r2["deflection_mm"] == pytest.approx(r2["force_N"] * S.cantilever_compliance(S.tool_beam(t, 160.0))
                                                / 200e3, rel=1e-3)


def _quat_of_z(zdir):
    """Quaternion (w, x, y, z) of a rotation whose z column is zdir."""
    z = np.asarray(zdir, float) / np.linalg.norm(zdir)
    x = np.cross([0, 1.0, 0], z) if abs(z[1]) < 0.9 else np.cross([1.0, 0, 0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.c_[x, y, z]
    tr = np.trace(R)                                                    # Shepperd: the largest of 4 w^2, 4 x^2, ...
    if tr > 0:
        w = math.sqrt(1 + tr) / 2
        return w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    v = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) / 2
    q = [0.0, 0.0, 0.0, 0.0]
    q[0] = (R[k, j] - R[j, k]) / (4 * v)
    q[1 + i] = v
    q[1 + j] = (R[j, i] + R[i, j]) / (4 * v)
    q[1 + k] = (R[k, i] + R[i, k]) / (4 * v)
    return tuple(q)


def _rapid(tips_part, axis_part, e_deg, W, tool="t_B8", posted_e=None):
    lines = ["MODULE M", "  PROC main()"]
    for p, a, e, pe in zip(tips_part, axis_part, e_deg, e_deg if posted_e is None else posted_e):
        Rz = np.eye(4)
        c, s = math.cos(math.radians(e)), math.sin(math.radians(e))
        Rz[:2, :2] = [[c, -s], [s, c]]
        M = W @ Rz
        pb = M[:3, :3] @ p + M[:3, 3]
        q = _quat_of_z(-(M[:3, :3] @ a))                                   # tool z points from the flange to the tip
        lines.append("    MoveL [[{:.3f}, {:.3f}, {:.3f}], [{:.6f}, {:.6f}, {:.6f}, {:.6f}], [0, 0, 0, 0], "
                     "[{:.4f}, 9E9, 9E9, 9E9, 9E9, 9E9]], v100, z1, {};".format(*pb, *q, pe, tool))
    return "\n".join(lines + ["  ENDPROC", "ENDMODULE"])


@needs_core
def test_coverage_from_a_posted_program_undoes_the_table_and_measures_the_passes():
    V, F = grid_block(61, 61, (60.0, 60.0), 10.0, lambda X, Y: 0.0 * X)
    W = np.eye(4)
    W[:3, 3] = [2000.0, 0.0, 300.0]
    r, s = 4.0, 6.0
    xs = np.linspace(2, 58, 57)
    tips, axes, es = [], [], []
    rng = np.random.default_rng(2)
    for y in np.arange(3.0, 58.0, s):                                     # passes 6 mm apart over the top
        e = float(rng.uniform(-180, 180))                                   # each pass at its own table angle
        tips += [np.array([x, y, 10.0]) for x in xs]
        axes += [np.array([0, 0, 1.0])] * len(xs)
        es += [e] * len(xs)
    text = _rapid(tips, axes, es, W)
    res = S.coverage_from_program([("Finish", text)], V, F, W, {"B8": r})
    C, N, A = S.face_geometry(V, F)
    top = N[:, 2] > 0.9
    assert res["programs"][0]["cutting_samples"] == len(tips)
    # every top face is within the flat mid-span value sqrt(r^2 + (s/2)^2) - r = 1 mm of a pass
    assert res["reached_6.5mm"]["cm2"] == pytest.approx(A[top].sum() / 100, rel=0.02)
    assert 0.4 * A[top].sum() / 100 < res["finished_1mm"]["cm2"] <= A[top].sum() / 100 + 1e-6
    # the down-facing bottom (z = 0, the contact face) is not part of the surface
    assert res["base_contact_excluded_cm2"] == pytest.approx(A[N[:, 2] < -0.9].sum() / 100, rel=1e-6)
    # a sub-region: the half x < 30 of the block; the area figures are of the region only, the gap is unchanged
    half = C[:, 0] < 30.0
    reg = S.coverage_from_program([("Finish", text)], V, F, W, {"B8": r}, face_mask=half)
    assert reg["region"] and reg["faces"] == int((half & ~(N[:, 2] < -0.9)).sum())
    assert reg["surface_cm2"] == pytest.approx(A[half & ~(N[:, 2] < -0.9)].sum() / 100, rel=1e-6)
    assert reg["reached_6.5mm"]["cm2"] == pytest.approx(A[top & half].sum() / 100, rel=0.02)
    assert np.array_equal(reg["gap_mm"], res["gap_mm"])
    with pytest.raises(ValueError):
        S.coverage_from_program([("Finish", text)], V, F, W, {"B8": r}, face_mask=half[:-1])
    # negative control: the same arm positions posted with the table angle 0 (the table not undone) miss the top
    bad = _rapid(tips, axes, es, W, posted_e=[0.0] * len(es))
    res_bad = S.coverage_from_program([("Finish", bad)], V, F, W, {"B8": r})
    assert res_bad["reached_6.5mm"]["cm2"] < 0.5 * res["reached_6.5mm"]["cm2"]
    # the posted straight moves over the flat top stay on it (no chord gouge)
    assert res["programs"][0]["posted_chords"]["pen_max_mm"] < 0.01


@needs_core
def test_coverage_reports_a_posted_chord_through_a_ridge():
    """Two posted targets on either side of a ridge: the straight move between them runs the ball through the
    ridge; coverage_from_program says so (posted_chords), it is never silent (2026-11-16)."""
    V, F = grid_block(61, 61, (60.0, 60.0), 10.0, lambda X, Y: 5.0 - np.abs(X - 30.0) / 3.0)
    W = np.eye(4)
    W[:3, 3] = [2000.0, 0.0, 300.0]
    z = 10.0 + 5.0 - 10.0 / 3.0
    text = _rapid([np.array([20.0, 30.0, z]), np.array([40.0, 30.0, z])], [np.array([0, 0, 1.0])] * 2, [0.0, 0.0], W)
    res = S.coverage_from_program([("Finish", text)], V, F, W, {"B8": 4.0})
    pc = res["programs"][0]["posted_chords"]
    assert pc["moves"] == 1 and pc["pen_max_mm"] > 3.0 and pc["pen_over_1mm"] == 1
