# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Body clearances on the collision cell (robot.Cell pair margins, 2026-11-24), the holder link, and the round 8
refused-link fallback of program._plan_cl (it had no unit test)."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tesseract_robotics")

from lithocam.studio import program  # noqa: E402


def _cell_with_box(gap_y_m=0.2):
    from lithocam.robot import Cell
    c = Cell("irb6700", cells_dir=program.CELLS)
    q = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.0])
    tip = c.fk(q)[:3, 3]
    c.add_box_obstacle("fixture_probe", (0.02, 0.02, 0.02), (tip[0], tip[1] + gap_y_m, tip[2]))
    return c, q


def test_pair_margin_refuses_a_link_closer_than_its_clearance():
    c, q = _cell_with_box()
    assert not c.in_collision(q)                                  # contact only: free
    c.set_body_clearance({("arm", "pedestal"): 250.0})
    assert ("link_6", "fixture_probe") in c.pair_margins()
    assert c.in_collision(q)                                      # 250 mm kept from a pedestal-class obstacle
    c.set_body_clearance({("arm", "table"): 250.0})               # another obstacle class: no effect here
    assert not c.in_collision(q)
    c.set_body_clearance({})
    assert not c.in_collision(q)


def test_margin_data_carries_the_pairs_and_the_default():
    c, _ = _cell_with_box()
    c.set_body_clearance({("arm", "pedestal"): 30.0}, {"arm": 5.0})
    assert c.pair_gap_mm("link_4", "fixture_probe") == pytest.approx(30.0)
    assert c.pair_gap_mm("cutter_tip", "fixture_probe") == 0.0     # the cutting part has no class
    d = c.margin_data(0.001)
    assert d.getMaxCollisionMargin() == pytest.approx(0.030)
    assert d.getDefaultCollisionMargin() == pytest.approx(0.001)


def test_holder_and_extension_are_their_own_link():
    from lithocam.studio import planner, spindles
    be = planner.CellBackend("irb6700", program.CELLS, spindles.preset("irb6700_example"))
    tool = SimpleNamespace(id="T", kind="BallEndMill", diameter=12.0, flute_length=30.0, shank_diameter=12.0,
                           stickout=45.0, holder_diameter=30.0, holder_length=25.0)
    be.set_cutter(tool)
    names = {str(n) for n in be.cell.env.getLinkNames()}
    assert {"cutter_body", "cutter_tip", "cutter_holder"} <= names
    assert len(be.cell.env.getLink("cutter_holder").collision) == 1
    assert len(be.cell.env.getLink("cutter_body").collision) == 1     # the shank only
    be.set_cutter(None)
    names = {str(n) for n in be.cell.env.getLinkNames()}
    assert not ({"cutter_body", "cutter_tip", "cutter_holder"} & names)


def test_refused_link_fallback_chain(monkeypatch):
    """A step whose plan refuses a link is planned again: without regions, then with one wrist branch. Only the
    refusals of the last plan stay; each replacement is noted."""
    from lithocam.studio import statue_ops
    calls = []

    def fake(i, p, label, moves, F, wk, q, robot, backend, links, *a, **k):
        cfg = p.get("arm_configuration")
        calls.append(cfg)
        refuse = len(calls) < 3
        if refuse:
            links.refused += 1
            links.errors.append("step {}: {}: link refused (not posted): try {}".format(i + 1, label, len(calls)))
        statue_ops.REPORTS["k"] = {"posture_mode": "one" if cfg is None else cfg["mode"],
                                   "posture_choice": "regions" if cfg is None else "one configuration",
                                   "posture_wrist": "fixed" if isinstance(cfg, dict) and cfg.get("wrist") else "free"}
        statue_ops._LAST_STEP["key"] = "k"
        return program.ClPlan(np.zeros(3), rmoves=[], qs=[], oks=[], e1m=np.zeros(0))
    monkeypatch.setattr(program, "_plan_steps", fake)
    links = SimpleNamespace(errors=[], refused=0, cfg={}, station=SimpleNamespace(robot="x"))
    msgs = []
    robot = SimpleNamespace(dof=3)
    program._plan_cl(4, {}, "Detail B6W", [], None, None, np.zeros(3), robot, None, links, None, 0.0, "e1", 4000,
                     msgs)
    assert calls == [None, {"mode": "single"}, {"mode": "single", "wrist": "fixed"}]
    assert links.refused == 0 and links.errors == []
    notes = [m for m in msgs if "planned again" in m]
    assert len(notes) == 2 and "its main arm configuration alone" in notes[0]
    assert "one wrist branch" in notes[1]
    assert statue_ops.REPORTS["k"]["posture_fallback_refusals"] == 2


def test_dead_ends_left_out():
    """Run A of 2026-11-25: the moves before the first cut and after the last that are not ok lead to no posted cut
    (their passes' cuts left out); no link span holds them, so they are left out with every move beyond them."""
    k = ["rapid", "rapid", "rapid", "rapid", "plunge", "feed", "rapid", "rapid", "feed", "rapid", "rapid", "rapid"]
    ok = [True, False, True, True, True, True, False, True, True, True, False, True]
    assert program._dead_ends(k, ok, ("feed", "plunge")) == (2, 10)
    assert program._dead_ends(k, [True] * len(k), ("feed", "plunge")) == (0, len(k))
    assert program._dead_ends(["rapid", "rapid"], [False, False], ("feed",)) == (0, 2)   # no cut: unchanged


def test_stock_moves_hit_matches_the_expansion():
    """The link moves are checked against the stone present before the links are planned, by the same calls the
    expansion makes after planning (joint_moves_hit, then the arm's swept capsules)."""
    calls = []

    class SG:
        robot = SimpleNamespace(dof=6)

        def joint_moves_hit(self, QA, QB, EA, EB):
            return np.array([True, False, False])

        def _arm_swept(self, qa, qb, ea, eb):
            calls.append(float(qa[0]))
            return float(qa[0]) == 2.0

    Q = np.arange(3, dtype=float)[:, None] * np.ones((3, 6))
    hb = program._stock_moves_hit(SG(), Q, Q + 0.1, np.zeros(3), np.zeros(3))
    assert hb.tolist() == [True, False, True] and calls == [1.0, 2.0]


def _empty_step_plan(monkeypatch):
    """A statue step planned with every move left not ok and no cut (the solver, guard and link checks faked)."""
    from lithocam.studio import statue_ops
    guard = SimpleNamespace(body=False, hits=lambda Q, E: np.zeros(len(Q), bool),
                            pose_moves_hit=lambda *a: np.zeros(len(a[0]), bool),
                            joint_moves_hit=lambda *a: np.zeros(len(a[0]), bool))
    q_start = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])

    def solve(robot, backend, work, F, rmoves, q, spins, e1, yaw, **k):
        n = len(rmoves)
        return ([("rapid",) + tuple(m[1:]) for m in rmoves], [q_start + 0.01 * j for j in range(n)],
                [False] * n, [0.0] * n, [np.eye(4)] * n, np.zeros(n))
    monkeypatch.setattr(statue_ops, "solve_e1_cl", solve)
    monkeypatch.setattr(statue_ops, "link_guard", lambda *a, **k: guard)
    monkeypatch.setattr(statue_ops, "fix_link_ends", lambda *a, **k: ([], {"ends_bad": 0}, {}))
    monkeypatch.setattr(statue_ops, "check_link_moves", lambda *a, **k: ({"moves_checked": 0}, {}))
    monkeypatch.setattr(statue_ops, "note_link_ends", lambda rep: None)
    moves = [("rapid", np.array([10.0 * j, 0.0, 100.0]), np.array([0.5, 0.0, 1.0]), {"e1": 0.0}) for j in range(6)]
    backend = SimpleNamespace(checks_collision=True, name="fake")
    links = SimpleNamespace(errors=[], refused=0, cfg={}, station=program.Station(), part=None,
                            report=lambda *a, **k: None, backend=backend, robot=None, on=True)
    robot = SimpleNamespace(dof=6, tcp_offset=np.eye(4))
    msgs = []
    pl = program._plan_steps(4, {}, "Finish", moves, np.eye(4), np.eye(4), q_start, robot, backend, links,
                             np.eye(4), 0.0, "e1", 4000, msgs)
    pl.msgs_ = msgs
    pl.q_start_ = q_start
    return pl


def test_a_step_with_no_posted_cut_keeps_its_guard(monkeypatch):
    """Review items 1 and 5 (2026-11-28): a statue step whose every cut is left out posts nothing and starts the next
    step where it started, and its plan stays guarded, so the moves after it (a movel, a movej) keep the cutter
    guard and the stone check (studio.program._expand reads ClPlan.guarded before it returns on done)."""
    pl = _empty_step_plan(monkeypatch)
    q_start, msgs = pl.q_start_, pl.msgs_
    assert pl.done and np.allclose(pl.q_end, q_start)
    assert pl.guarded                                     # 9163c45: False, so the moves after it ran unguarded
    assert any("no cut of the step is posted" in m for m in msgs)


def test_a_step_with_no_posted_cut_counts_its_left_out_moves(monkeypatch):
    """Re-verify item 2: the moves an empty statue step leaves out are counted (the roughing record reads them)."""
    pl = _empty_step_plan(monkeypatch)
    assert pl.left_out >= 6                   # every move the step planned (6 moves, sampled finer)


def test_only_whole_warning_texts_are_cell_warnings():
    """Re-verify minor: a message that only starts like a warning ("Step 9: ...") is not promoted."""
    from lithocam.studio import cell_limits as CL
    msgs = ["WARNING: Step 9: something unrelated", "WARNING: " + CL.warning_text("arm_not_covered", step=9)]
    assert program._cell_warnings_from(msgs) == [CL.warning_text("arm_not_covered", step=9)]


def _clean_step_plan(monkeypatch, dropped=None, stale=None):
    """A statue step with cuts, every sample ok, planned with the solver, guard and link checks faked. `dropped`: the
    points the faked split reports for this step (None: no report); `stale`: a shared REPORTS entry of an earlier
    step left under the shared key."""
    from lithocam.studio import statue_ops
    guard = SimpleNamespace(body=False, hits=lambda Q, E: np.zeros(len(Q), bool),
                            pose_moves_hit=lambda *a: np.zeros(len(a[0]), bool),
                            joint_moves_hit=lambda *a: np.zeros(len(a[0]), bool))
    q0 = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    if stale is not None:
        monkeypatch.setitem(statue_ops.REPORTS, "stale", {"reach_dropped_points": stale})
        monkeypatch.setitem(statue_ops._LAST_STEP, "key", "stale")

    def solve(robot, backend, work, F, rmoves, q, spins, e1, yaw, report_out=None, **k):
        if report_out is not None and dropped is not None:
            report_out.update(reach_dropped_points=dropped)
        n = len(rmoves)
        kinds = ["rapid"] + ["feed"] * (n - 2) + ["rapid"]
        return ([(kd,) + tuple(m[1:]) for kd, m in zip(kinds, rmoves)], [q0 + 0.001 * j for j in range(n)],
                [True] * n, [0.0] * n, [np.eye(4)] * n, np.zeros(n))
    monkeypatch.setattr(statue_ops, "solve_e1_cl", solve)
    monkeypatch.setattr(statue_ops, "link_guard", lambda *a, **k: guard)
    monkeypatch.setattr(statue_ops, "fix_link_ends", lambda *a, **k: ([], {"ends_bad": 0}, {}))
    monkeypatch.setattr(statue_ops, "check_link_moves", lambda *a, **k: ({"moves_checked": 0}, {}))
    monkeypatch.setattr(statue_ops, "note_link_ends", lambda rep: None)
    moves = [("rapid", np.array([10.0 * j, 0.0, 100.0]), np.array([0.5, 0.0, 1.0]), {"e1": 0.0}) for j in range(6)]
    backend = SimpleNamespace(checks_collision=False, name="fake")
    links = SimpleNamespace(errors=[], refused=0, cfg={}, station=program.Station(), part=None,
                            report=lambda *a, **k: None, backend=backend, robot=None, on=True,
                            spans=lambda *a, **k: [])
    robot = SimpleNamespace(dof=6, tcp_offset=np.eye(4))
    return program._plan_steps(4, {}, "Rough", moves, np.eye(4), np.eye(4), q0, robot, backend, links,
                               np.eye(4), 0.0, "e1", 4000, [])


def test_left_out_reads_the_steps_own_report_not_a_stale_one(monkeypatch):
    """Third check (2026-11-28): a clean step must not take the 7 dropped points of an earlier step's report."""
    pl = _clean_step_plan(monkeypatch, dropped=0, stale=7)
    assert pl.left_out == 0 and not pl.left_out_unknown


def test_a_missing_split_report_is_unknown_and_refuses(monkeypatch):
    """Third check: no report for the step (a worker without the shared REPORTS) is not zero: it is unknown, and
    the roughing record with it refuses the finishing steps."""
    from lithocam.studio import stock_guard as SG
    pl = _clean_step_plan(monkeypatch, dropped=None)
    assert pl.left_out_unknown
    rec = {"program": "Rough", "chain": {}, "unreachable": 0, "errors": 0, "left_out": 0, "left_out_unknown": True}
    ref = {"rough": {}, "programs": ["Rough"], "rough_state": {"Rough": rec}}
    assert SG.rough_refusal(ref)[0] == "rough_left_out"


def test_dropped_points_reach_the_parent_from_a_worker_process(tmp_path):
    """Third check: a rough step that drops points, planned in another process (as LITHOCAM_WORKERS=2 does): the
    count travels in the pickled plan, not through the process's shared REPORTS."""
    import os
    import pickle
    import subprocess
    import sys
    from pathlib import Path
    code = (
        "import pickle, sys\n"
        "sys.path.insert(0, {tests!r})\n"
        "import pytest\n"
        "from _pytest.monkeypatch import MonkeyPatch\n"
        "import test_body_clearance as T\n"
        "mp = MonkeyPatch()\n"
        "pl = T._clean_step_plan(mp, dropped=5)\n"
        "open({out!r}, 'wb').write(pickle.dumps(pl))\n").format(
        tests=str(Path(__file__).parent), out=str(tmp_path / "pl.pkl"))
    env = dict(os.environ, LITHOCAM_WORKERS="2")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    pl = pickle.loads((tmp_path / "pl.pkl").read_bytes())
    assert pl.left_out == 5 and not pl.left_out_unknown


@pytest.mark.cable_unset
@pytest.mark.parametrize("second,kept", [(4, "fixed"), (12, "first")])
def test_cable_limit_tries_one_wrist_branch(monkeypatch, second, kept):
    """Cut samples the cable allowance leaves out: the step is planned again with the wrist fixed and that plan is
    kept only when it leaves fewer out (planner preference c of round 9)."""
    from lithocam.studio import statue_ops
    calls = []

    def fake(i, p, label, moves, F, wk, q, robot, backend, links, *a, **k):
        cfg = p.get("arm_configuration")
        calls.append(cfg)
        fixed = isinstance(cfg, dict) and cfg.get("wrist") == "fixed"
        statue_ops.REPORTS["k"] = {"posture_mode": "one", "posture_choice": "one configuration",
                                   "posture_wrist": "fixed" if fixed else "free", "wrist_out_of_reach_samples": 5,
                                   "reach_dropped_points": second if fixed else 10}
        statue_ops._LAST_STEP["key"] = "k"
        return program.ClPlan(np.zeros(6), rmoves=[], qs=[], oks=[], e1m=np.zeros(0))
    monkeypatch.setattr(program, "_plan_steps", fake)
    links = SimpleNamespace(errors=[], refused=0, cfg={}, robot=None, backend=None,
                            station=SimpleNamespace(robot="irb6700", cable_allowance=None))
    msgs = []
    robot = program.load_robot("irb6700")
    program._plan_cl(2, {}, "Finish", [], None, None, np.zeros(6), robot, None, links, None, 0.0, "e1", 4000, msgs)
    assert calls == [None, {"mode": "one", "wrist": "fixed"}]
    rep = statue_ops.REPORTS["k"]
    if kept == "fixed":
        assert rep["reach_dropped_points"] == 4 and any("planned again with one wrist branch" in m for m in msgs)
    else:
        assert rep["reach_dropped_points"] == 10 and any("the first plan is kept" in m for m in msgs)
    assert any("Cable" not in m and "wrist turn limit" in m for m in msgs)      # the suggested limit was in force
