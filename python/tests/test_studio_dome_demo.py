# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The studio's built-in dome example (Examples > "Dome: raster and 5-axis finishing", Studio._demo_five_axis) and
the same dome built through the headless API plan identically, with collision checks on. Measured 2026-12-05 in
the studio: the demo had no safe height, approach, link limits, unwind pose or spindle run-down, so 3 links were
refused (UPRIGHT_LINK_REFUSED) and nothing posted, while the headless runs (with EXAMPLE data) planned clean. The
studio demo now enters the EXAMPLE values the skill examples use (link_limits.set_example_link_data). Offscreen
(QT_QPA_PLATFORM=offscreen); needs tesseract-robotics. Two plans, about 3 min."""
import copy
import math
import os

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from lithocam.studio.core import lc
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from PySide6.QtWidgets import QApplication  # noqa: E402

from lithocam.studio import api, cam, link_limits as LL, program, upright  # noqa: E402

EXAMPLE_FIELDS = ("safe_height_mm", "approach_mm", "link_limits", "unwind", "home")
A_DEMO_HOME_CODE = 0        # app.DEMO_HOME_CODE: the dome is cut in closed-form configuration 0


def _dome_tris():
    """The dome of Studio._demo: 120 mm, 25 mm high, on a 5 mm plinth."""
    n, size, h = 30, 120.0, 25.0
    xs = np.linspace(-size / 2, size / 2, n + 1)
    Z = lambda x, y: h * max(0.0, 1 - (x * x + y * y) / (size / 2) ** 2) + 5.0   # noqa: E731
    tris = []
    for i in range(n):
        for j in range(n):
            a, b = (xs[i], xs[j], Z(xs[i], xs[j])), (xs[i + 1], xs[j], Z(xs[i + 1], xs[j]))
            c, d = (xs[i + 1], xs[j + 1], Z(xs[i + 1], xs[j + 1])), (xs[i], xs[j + 1], Z(xs[i], xs[j + 1]))
            tris += [(a, b, c), (a, c, d)]
    return np.array(tris)


def _studio_plan():
    """The studio path: Examples > Dome (Studio._demo_five_axis), then Generate with Collisions on, run as the
    Generate worker runs it (Studio._simulate: a snapshot of the station and the program, Expander.run)."""
    from lithocam.studio import app as A
    QApplication.instance() or QApplication([])
    w = A.Studio()
    try:
        if not w.collisions.isEnabled():
            pytest.skip("collision checks need tesseract-robotics")
        w.collisions.setChecked(True)
        w._demo_five_axis()
        assert "EXAMPLE values" in w.log.toPlainText()
        prog = w._current_program()
        st, pg = copy.deepcopy(w.station), copy.deepcopy(prog)
        q0 = np.array(w.robot_panel.q, dtype=float)
        wk = A.Expander(st, program.load_robot(st.robot), pg, w._tools(), w.part, q0, True, None)
        out = []
        wk.done.connect(lambda gen, ex, err: out.append((ex, err)))
        wk.run()
        assert out and out[0][1] is None, out and out[0][1]
        return st, pg, q0, out[0][0]
    finally:
        w.close()


def _api_plan(comment_text, q0):
    """The headless path: the same dome and program through api.Session, the EXAMPLE link data of the skill
    examples, collisions on."""
    tris = _dome_tris()
    s = api.Session("ur10e")
    s.part = (tris, cam.trimesh(tris))
    b = cam.stock_box(tris, 5.0)
    s.set_stock(b["xmin"], b["xmax"], b["ymin"], b["ymax"], 0.0, b["zmax"])
    # EXAMPLE values, not those of any cell: the home (and unwind pose) in the dome's cutting configuration first
    assert LL.set_example_home(s.station, s.robot, A_DEMO_HOME_CODE) is not None
    LL.set_example_link_data(s.station)
    tools = s._tool_map()
    ball = next(t for t in tools.values() if t.kind == lc.ToolKind.BallEndMill and 4 <= t.diameter <= 12)
    home = list(s.station.home["joints_deg"])
    p = s.program("Program1")          # the Studio's default program name (Main -> Program1, abf573a)
    p.add("set_tool", tool="W7")
    p.add("movej", joints=home)
    p.add("comment", text=comment_text)
    p.add("rough_plane", tool="W2", stepdown=8.0, stepover=4.0, allowance=1.0, feed=600.0)
    p.add("raster", tool="W7", stepover=2.0, feed=600.0)
    p.add("surfacing5", tool=ball.id, stepover=4.0, feed=600.0)
    p.add("movej", joints=home)
    return s.station, s._prog("Program1"), s.simulate("Program1", collisions=True, q0=q0).expansion


@pytest.fixture(scope="module")
def plans():
    st_s, pg_s, q0, ex_s = _studio_plan()
    comment = next(s.params["text"] for s in pg_s.steps if s.kind == "comment")
    st_a, pg_a, ex_a = _api_plan(comment, q0)
    return (st_s, pg_s, q0, ex_s), (st_a, pg_a, ex_a)


def _canon(v):
    if isinstance(v, dict):
        return {k: _canon(x) for k, x in sorted(v.items())}
    if isinstance(v, (list, tuple)) or (isinstance(v, np.ndarray) and v.dtype != object):
        a = np.asarray(v)
        if a.dtype.kind in "fiub" and a.size:
            return np.round(a.astype(float), 9).tolist()
        return [_canon(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return round(float(v), 9)
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    return v


def test_studio_dome_demo_plans_clean_with_collisions(plans):
    """Through the studio path, collisions on: 0 errors, no refused link, every unwind planned, the link-limit and
    upright gates pass, and the program ends at its EXAMPLE home by a planned link, in one arm configuration."""
    (st, _pg, _q0, ex), _ = plans
    for f in EXAMPLE_FIELDS:
        v = getattr(st, f)
        assert isinstance(v, dict) and "EXAMPLE" in str(v.get("note", "")), (f, v)
    assert ex.errors == [], ex.errors[:3]
    codes = [i.code for i in ex.issues]
    for bad in ("UPRIGHT_LINK_REFUSED", "UNWIND_REFUSED", "UNWIND_NOT_PLANNED", "LINK_LIMITS_MISSING",
                "UPRIGHT_FIELDS_MISSING"):
        assert bad not in codes, [i for i in ex.issues if i.code == bad][:2]
    robot = program.load_robot(st.robot)
    s = ex.stats["link_limits"]
    assert s["unwinds_planned"] == s["unwinds_needed"]
    assert LL.gate_check(st, ex.records, robot) is None
    assert upright.gate_check(st, ex.records, robot) is None
    # the post gate's authority (studio.post_validator, round 5): every rule from the posted records, the swept result
    # of every non-cutting motion required
    from lithocam.studio import post_validator
    lib = {t.id: t for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)}
    assert post_validator.validate(st, ex.records, robot, tools=lib, require_swept=True) is None
    mv = [r for r in ex.records if r.kind in ("movej", "movel")]
    assert np.allclose(mv[-1].data["q"], st.home_joints(robot.dof), atol=1e-6)        # its EXAMPLE home
    # one arm configuration from home to home (owner 2026-12-06): no configuration change, no arm move anywhere
    from lithocam.studio.posture import classify_code
    codes = set(classify_code(robot, np.array([r.data["q"] for r in mv])).tolist())
    assert codes == {A_DEMO_HOME_CODE}, codes
    assert not any(r.data.get("arm_move") for r in mv)
    print("\nstudio dome issues:\n  " + "\n  ".join("{} {} {} {}".format(i.severity, i.code, i.step, i.message[:200])
                                                    for i in ex.issues))


def test_studio_and_api_plan_the_dome_identically(plans):
    """The studio's Generate and the headless API plan the same steps with the same fields into the same records.
    A field the studio demo leaves out (or enters differently) shows here."""
    (st_s, pg_s, q0, ex_s), (st_a, pg_a, ex_a) = plans
    assert np.allclose(q0, st_s.home_joints(6))
    for f in EXAMPLE_FIELDS + ("robot", "stock", "work_xyz", "material", "turntable", "link_planning"):
        assert _canon(getattr(st_s, f)) == _canon(getattr(st_a, f)), f
    assert [(s.kind, _canon(s.params)) for s in pg_s.steps] == [(s.kind, _canon(s.params)) for s in pg_a.steps]
    assert ex_s.errors == ex_a.errors
    assert [(i.code, i.step, i.message) for i in ex_s.issues] == [(i.code, i.step, i.message) for i in ex_a.issues]
    assert len(ex_s.records) == len(ex_a.records)
    for k, (a, b) in enumerate(zip(ex_s.records, ex_a.records)):
        assert a.kind == b.kind and _canon(a.data) == _canon(b.data), (k, a.kind, b.kind)
