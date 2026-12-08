# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The independent post checker (lithocam.verify.checker; plans/PLAN_INDEPENDENT_CHECKER_AND_FUZZ_2026-12-05.md part 1):
a correct plan passes and its header says the checker ran; a planner false clear (a fixture the plan's collision
verdicts call clear, and a planner whose collision checks are forced to answer clear) is caught, the post is refused and
a minimal reproducer is saved that reproduces the finding; tampered records break the limit, twist and upright rules;
the dome and a relief are verified and the checker's cost on the dome is printed (a busy machine: not a benchmark).
Needs tesseract-robotics for the plans."""
import copy
import math

import pytest

from cable_example import example_cable  # noqa: E402

np = pytest.importorskip("numpy")
pytest.importorskip("tesseract_robotics")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post  # noqa: E402
from lithocam.studio import api, program  # noqa: E402
from lithocam.verify import checker as VC  # noqa: E402

from test_studio_api import write_dome_stl  # noqa: E402


@pytest.fixture(autouse=True)
def _on(monkeypatch, tmp_path):
    monkeypatch.setenv(VC.ENV, "1")
    monkeypatch.setenv(VC.ENV_FINDINGS, str(tmp_path / "verify_findings"))


def _dome(tmp_path):
    stl = tmp_path / "dome.stl"
    write_dome_stl(stl)
    s = api.Session("ur10e", material="granite")
    s.load_part(stl, stock_margin=3.0)
    s.set_work_frame([0.55, 0.15, 0.05])
    home = np.degrees(program.HOME["ur10e"]).tolist()
    s.add_target("approach", joints=home)
    p = s.program("Main")
    p.add("set_tool", tool="W7")
    p.add("movej", target="approach", speed=20.0)
    p.add("raster", tool="W7", stepover=8.0, feed=600.0)
    p.add("movej", target="approach")
    return example_cable(s)


# a box over the dome, in the work frame: the spindle passes through it on the transits and over the cuts
FIXTURE = {"name": "planted", "size_mm": [60.0, 60.0, 10.0], "origin": {"xyz": [0.0, 0.0, 120.0], "rpy": [0, 0, 0]},
           "touches_part": False}


@pytest.fixture(scope="module")
def dome_plan(tmp_path_factory):
    import os
    # on for this module only: the checker is off by default (owner decision 2026-12-07) and the other test files
    # run the release setting (until 2026-12-07 this switch stayed on for every later file of the run)
    old = os.environ.get(VC.ENV)
    os.environ[VC.ENV] = "1"
    d = tmp_path_factory.mktemp("dome")
    s = _dome(d)
    r = s.simulate("Main", collisions=True)
    assert r.ok, r.errors[:3]
    recs = program.gate_records(s.station, r.expansion, False, False, s._tool_map())
    yield s, r, recs
    if old is None:
        os.environ.pop(VC.ENV, None)
    else:
        os.environ[VC.ENV] = old


def test_correct_plan_passes_and_the_header_says_the_checker_ran(dome_plan):
    s, r, _ = dome_plan
    text = s.post("Main", "urscript", result=r)
    assert VC.HEADER_ON in text and "independent checker result: PASS" in text     # its result (owner 2026-12-07)
    assert s.last_post.verify is not None and s.last_post.verify.ok
    assert any(x.startswith("independent checker: PASS") for x in s.last_post.readback)
    c = s.last_post.verify.cost
    assert c["motions"] > 100 and c["collision_configs"] >= c["motions"]
    print("\ndome checker cost: {}".format({k: round(v, 2) if isinstance(v, float) else v for k, v in c.items()}))


def test_header_says_when_the_checker_did_not_run(dome_plan, monkeypatch):
    s, r, _ = dome_plan
    # owner decision 2026-12-07: experimental and off by default; the header line names it so (the wording changed)
    monkeypatch.setenv(VC.ENV, "0")
    text = s.post("Main", "urscript", result=r)
    assert "independent checker: not run (experimental, off by default)" in text
    assert "independent checker result" not in text
    assert s.last_post.verify is None
    monkeypatch.delenv(VC.ENV)                      # unset: off, the release default
    assert not VC.enabled()
    text = s.post("Main", "urscript", result=r)
    assert "independent checker: not run (experimental, off by default)" in text
    assert s.last_post.verify is None


def test_a_wrong_clear_verdict_in_the_records_is_caught(dome_plan, tmp_path):
    """The records claim every motion clear (the plan's verdicts); with a fixture the planner did not see, those
    verdicts are wrong: the checker finds the contact, and its reproducer replays to the same finding."""
    s, _, recs = dome_plan
    st = copy.deepcopy(s.station)
    st.fixtures = [dict(FIXTURE)]
    done = program.write_checked(st, s.robot, recs, "urscript", production=False)
    rep = VC.run_post(st, s.robot, recs, done.files, "urscript",
                      base_frame=program.post_options("ur10e", "urscript").get("base_frame"))
    assert not rep.ok
    assert all(f["rule"] in ("collision", "collision_unproven") for f in rep.findings), rep.findings[:3]
    assert any(f["rule"] == "collision" and "fixture_planted" in f["text"] for f in rep.findings), rep.findings[:3]
    assert rep.reproducer and (tmp_path / "verify_findings").exists()
    again = VC.replay(rep.reproducer)
    f = rep.findings[0]
    assert again.findings and again.findings[0]["rule"] == f["rule"] and "fixture_planted" in again.findings[0]["text"]


def test_planted_planner_false_clear_is_refused_at_the_post(tmp_path, monkeypatch):
    """The planner's collision checks are forced to answer clear (a planted false clear) while a fixture stands over
    the dome: the plan has no errors, the gate passes, and the independent checker refuses the post."""
    from lithocam import robot as R
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")          # the patch exists in this process only
    for name in ("in_collision", "in_collision_swept"):
        monkeypatch.setattr(R.Cell, name, lambda self, *a, **k: False)
    monkeypatch.setattr(R.Cell, "in_collision_many", lambda self, Q, *a, **k: np.zeros(len(np.asarray(Q)), bool))
    monkeypatch.setattr(R.Cell, "in_collision_swept_many",
                        lambda self, QA, QB, *a, **k: np.zeros(len(np.asarray(QA)), bool), raising=False)
    s = _dome(tmp_path)
    s.station.fixtures = [dict(FIXTURE)]
    r = s.simulate("Main", collisions=True)
    assert r.ok, r.errors[:3]
    with pytest.raises(api.ApiError, match="independent checker .* disagrees with the planner"):
        s.post("Main", "urscript", result=r)
    found = list((tmp_path / "verify_findings").glob("*/reproducer.json"))
    assert len(found) == 1
    again = VC.replay(found[0].parent)
    assert again.findings and again.findings[0]["rule"] in ("collision", "collision_unproven")
    assert "fixture_planted" in again.findings[0]["text"]


def _moves(recs):
    return [k for k, r in enumerate(recs) if r.kind in ("movej", "movel")]


def test_tampered_records_break_the_rules(dome_plan):
    """Records changed after the plan (a joint past its limit, a wrist spin in a transit with the spindle on, a
    transit with the tool pointing up) are findings of the rules, without collision checks."""
    s, _, recs = dome_plan
    mv = _moves(recs)
    robot = s.robot

    def run(rs):
        return VC.check(s.station, robot, rs, None, "urscript", collisions=False)
    assert run(recs).ok
    # a joint past its limit
    rs = list(recs)
    k = mv[3]
    q = list(rs[k].data["q"])
    q[2] = float(robot.upper[2]) + 0.01
    rs[k] = post.Rec(rs[k].kind, dict(rs[k].data, q=q))
    assert any(f["rule"] == "limits" and f["record"] == k for f in run(rs).findings)
    # a full wrist spin inserted in the first transit after the spindle starts (axis 6 out and back)
    sp = next(k for k, r in enumerate(recs) if r.kind == "spindle")
    j = next(k for k in mv if k > sp and recs[k].kind == "movej")
    q0 = np.asarray(recs[j].data["q"], float)
    spin = []
    for a in (math.radians(120), math.radians(240), 0.0):
        qq = q0.copy()
        qq[5] += a if a else 0.0
        spin.append(post.Rec("movej", {"q": qq.tolist(), "vj": 0.25}))
    rs = list(recs[:j + 1]) + spin + list(recs[j + 1:])
    assert any(f["rule"] == "twist" for f in run(rs).findings)
    # a transit that tips the tool up: axis 5 turned so the tool axis points above horizontal
    qq = q0.copy()
    qq[4] += math.radians(120)
    rs = list(recs[:j + 1]) + [post.Rec("movej", {"q": qq.tolist(), "vj": 0.25}),
                               post.Rec("movej", {"q": q0.tolist(), "vj": 0.25})] + list(recs[j + 1:])
    assert any(f["rule"] == "upright" for f in run(rs).findings)


def test_studio_dome_example_is_verified(tmp_path):
    """The studio's dome example through the API (rough_plane, raster and surfacing5 with the EXAMPLE link data of
    test_studio_dome_demo), planned with collisions and posted: the checker passes; its cost is printed."""
    import test_studio_dome_demo as D
    from lithocam.studio import cam
    tris = D._dome_tris()
    s = api.Session("ur10e")
    s.part = (tris, cam.trimesh(tris))
    b = cam.stock_box(tris, 5.0)
    s.set_stock(b["xmin"], b["xmax"], b["ymin"], b["ymax"], 0.0, b["zmax"])
    assert D.LL.set_example_home(s.station, s.robot, D.A_DEMO_HOME_CODE) is not None
    D.LL.set_example_link_data(s.station)
    example_cable(s)
    tools = s._tool_map()
    ball = next(t for t in tools.values() if t.kind == lc.ToolKind.BallEndMill and 4 <= t.diameter <= 12)
    home = list(s.station.home["joints_deg"])
    p = s.program("Main")
    p.add("set_tool", tool="W7")
    p.add("movej", joints=home)
    p.add("rough_plane", tool="W2", stepdown=8.0, stepover=4.0, allowance=1.0, feed=600.0)
    p.add("raster", tool="W7", stepover=2.0, feed=600.0)
    p.add("surfacing5", tool=ball.id, stepover=4.0, feed=600.0)
    p.add("movej", joints=home)
    ex = s.simulate("Main", collisions=True, q0=s.station.home_joints(6)).expansion
    assert ex.errors == [], ex.errors[:3]
    # the EXAMPLE link data (safe height, approach) never satisfy a machine post (owner 2026-12-06): posted SIMULATION
    # ONLY, which the checker verifies too (LITHOCAM_VERIFY=1: machine and SIMULATION ONLY posts)
    recs = program.gate_records(s.station, ex, False, False, tools, cable_sim_only=True)
    done = program.write_checked(s.station, s.robot, recs, "urscript")
    assert done.verify is not None and done.verify.ok, done.verify.findings[:3]
    c = done.verify.cost
    print("\nstudio dome example checker cost: {}".format(
        {k: round(v, 2) if isinstance(v, float) else v for k, v in c.items()}))


def _relief_session(tmp_path, base_mm):
    from pathlib import Path
    import lithocam
    lib = str(Path(lithocam.__file__).resolve().parents[3] / "examples" / "data" / "temple_relief_tools.csv")
    s = api.Session("ur10e", material="granite", tool_library=lib)
    s.set_work_frame([0.55, 0.15, 0.05])
    n = 32
    x = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(x, x)
    np.savez(tmp_path / "relief.npz", heights=np.clip(1.0 - (X ** 2 + Y ** 2), 0.0, None) * 8.0,
             width_mm=np.float64(120.0), relief_mm=np.float64(8.0), base_mm=np.float64(base_mm))
    s.load_part(str(tmp_path / "relief.npz"))
    example_cable(s)
    p = s.program("Main")
    p.add("set_tool", tool="B8")
    p.add("movej", joints=[math.degrees(v) for v in program.HOME["ur10e"]])
    p.add("raster", tool="B8", stepover=8.0, feed=600.0, rpm=12000.0)
    return s


def test_relief_slab_of_20_mm_stays_refused(tmp_path):
    """The old relief geometry (slab base 20 mm): 4 of 1144 samples are in contact under the touch-is-hit rule
    (pair clearance + TOUCH_TOL_MM), so the plan is refused. This must stay refused."""
    s = _relief_session(tmp_path, 20.0)
    r = s.simulate("Main", collisions=True)
    assert not r.ok
    assert any("in contact" in m for m in r.messages), r.messages[:6]


def test_relief_is_verified(tmp_path):
    """A small synthetic relief (the BQS relief fixture: B8, 8 mm stepover, 32 px; EXAMPLE values), planned with
    collisions on the UR10e and posted: the checker passes. The slab base is 10 mm (was 20 mm): with 20 mm the
    shank is in contact with the slab's corner tile under the touch-is-hit rule (see the test above); 10 mm gives
    0 of 1143 samples in contact, so the case is genuinely clear and checks what it was written to check."""
    s = _relief_session(tmp_path, 10.0)
    r = s.simulate("Main", collisions=True)
    assert r.ok, r.errors[:3]
    text = s.post("Main", "urscript", result=r)
    assert s.last_post.verify is not None and s.last_post.verify.ok
    # the resolution rule: a gap within the read-back tolerance of its clearance is a NEAR warning in the header and
    # the report, never a silent pass (this relief: the shank grazes the slab's corner tile, clearance 0)
    if s.last_post.verify.cost.get("near_pieces"):
        assert "WARNING: independent checker: NEAR:" in text
        assert any(w.startswith("WARNING: independent checker: NEAR:") for w in s.last_post.warnings)
    print("\nrelief checker cost: {}".format({k: round(v, 2) if isinstance(v, float) else v
                                               for k, v in s.last_post.verify.cost.items()}))
