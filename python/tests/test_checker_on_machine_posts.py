"""Owner decision 2026-12-07 (0.1.0a3 ships as a simulation and dry-run alpha): the independent checker
(lithocam.verify) is EXPERIMENTAL and OFF by default; LITHOCAM_VERIFY=1 runs it on every post, machine and SIMULATION
ONLY. The header states "independent checker: not run (experimental, off by default)", or, when it ran, its result;
any disagreement refuses the post (NEAR lines stay warnings). This replaces the 2026-12-06 rule (on for every machine
post), whose integration commit 0f94ca2 is reverted. Planted faults: a checker that finds a disagreement, a checker
that gives no report, a switch that reads on but a post that would skip it."""
import pytest

from lithocam import post
from lithocam.studio import cell_setup as CS
from lithocam.studio import program
from lithocam.verify import checker as VC

Q = [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]


def _recs(name="Program1"):
    robot = program.load_robot("ur10e")
    return [post.Rec("start", {"name": name}),
            post.Rec("tool", {"id": "T1", "tcp": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "mass": 2.0}),
            post.Rec("movej", {"q": Q}), post.Rec("movel", {"q": Q, "pose": robot.tcp(Q).tolist(), "v": 10.0}),
            post.Rec("end")]


def _station():
    st = program.Station(robot="ur10e", joint_accel=2.5)
    CS.set_ur_linear_accel(st, 1.2, "data sheet (TEST fixture)")
    return st


def _post(name="Program1", **kw):
    return program.write_checked(_station(), program.load_robot("ur10e"), _recs(name), "urscript", **kw)


class _Calls:
    def __init__(self, finding=False, near=False, none=False):
        self.n, self.finding, self.near, self.none = 0, finding, near, none

    def __call__(self, *a, **k):
        self.n += 1
        if self.none:
            return None
        rep = VC.Report()
        rep.lines = ["joints: 2 motions"] + (["NEAR: record 3 gap 0.004 mm under its clearance"] if self.near else [])
        if self.finding:
            rep.findings = [{"record": 3, "kind": "movel", "rule": "collision", "text": "TEST planted"}]
        return rep


def test_the_checker_is_off_by_default_and_the_header_says_so(monkeypatch):
    calls = _Calls()
    monkeypatch.setattr(VC, "run_post", calls)
    for v in (None, "0", "off", ""):
        if v is None:
            monkeypatch.delenv(VC.ENV, raising=False)
        else:
            monkeypatch.setenv(VC.ENV, v)
        assert not VC.enabled()
        for name in ("Program1", "Program1_SIMONLY"):          # a machine post too: off, not refused
            done = _post(name)
            assert "independent checker: not run (experimental, off by default)" in done.text
            assert "independent checker result" not in done.text and done.verify is None
    assert calls.n == 0


def test_with_the_switch_on_it_runs_on_machine_and_simulation_posts_and_states_its_result(monkeypatch):
    calls = _Calls()
    monkeypatch.setattr(VC, "run_post", calls)
    for v in ("1", "on", " TRUE ", "yes"):
        monkeypatch.setenv(VC.ENV, v)
        assert VC.enabled()
    for k, name in enumerate(("Program1", "Program1_SIMONLY"), start=1):
        done = _post(name)
        assert calls.n == k
        assert VC.HEADER_ON in done.text and "independent checker result: PASS (1 check line(s))" in done.text
        assert "not run" not in done.text
        assert post.ALPHA_BANNER in done.text                      # the alpha banner stays with the checker on


def test_with_the_switch_on_a_disagreement_or_no_report_refuses_and_near_lines_are_warnings(monkeypatch):
    monkeypatch.setenv(VC.ENV, "1")
    monkeypatch.setattr(VC, "run_post", _Calls(finding=True))
    with pytest.raises(program.PostRefused, match="disagrees with the planner"):
        _post()
    monkeypatch.setattr(VC, "run_post", _Calls(none=True))       # planted fault: the checker gives no report
    with pytest.raises(program.PostRefused, match="gave no report"):
        _post()
    monkeypatch.setattr(VC, "run_post", _Calls(near=True))
    done = _post()
    assert "1 NEAR, see the warnings" in done.text
    assert any(w.startswith("WARNING: independent checker: NEAR") for w in done.warnings)


def test_the_dry_run_skips_the_checker_even_when_on(monkeypatch):
    """The controller dry run (production=False) has no header and never runs the checker (orchestrator note
    2026-12-07: fine with the checker off by default)."""
    calls = _Calls()
    monkeypatch.setattr(VC, "run_post", calls)
    monkeypatch.setenv(VC.ENV, "1")
    done = _post(production=False)
    assert calls.n == 0 and done.verify is None and "independent checker" not in done.text
    assert post.ALPHA_BANNER in done.text                          # the dry run carries the alpha banner
