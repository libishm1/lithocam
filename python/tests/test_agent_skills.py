# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The agent skills under skills/: static checks, the fix rules of lc_check, and every example run headless.

The examples need the compiled core and tesseract-robotics; without them the run tests skip. Each example is bounded
by check_skills.EXAMPLE_TIMEOUT_S.
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
from needs_core import needs_core  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SKILLS = REPO / "skills"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


check_skills = _load("check_skills", SKILLS / "tools" / "check_skills.py")
lc_check = _load("lc_check", SKILLS / "lithocam-check" / "scripts" / "lc_check.py")


def _runtime_ok():
    try:
        from lithocam.studio import api  # noqa: F401
        import tesseract_robotics  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def test_skills_static():
    errors, notes = [], []
    stats = check_skills.check_static(errors, notes)
    assert not errors, "\n".join(errors)
    names = [k for k in stats if not k.startswith("_")]
    assert len(names) >= 8
    for n in names:
        assert stats[n]["core_words"] <= check_skills.CORE_MAX_WORDS


def test_context_is_generated_from_the_cores():
    ctx = (SKILLS / "CONTEXT_SMALL.md").read_text(encoding="utf-8")
    assert ctx == check_skills.build_context()
    assert ctx.count("## Safety (always") == 1          # the shared block once, not once per skill
    for name in check_skills.ORDER:
        assert "## Skill: " + name in ctx


def test_front_matter_parser():
    fm, body = check_skills.front_matter("---\nname: a-b\ndescription: >-\n  one\n  two\n---\nbody\n")
    assert fm == {"name": "a-b", "description": "one two"} and body == "body\n"
    assert check_skills.front_matter("no front matter")[0] is None


def test_fix_rules_never_recommend_a_gate_flag():
    messages = [
        "not posted: the plan was made without collision checks. Generate it with collisions on (Tesseract), or post "
        "it with allow_no_collisions (recorded in the program header)",
        "collisions is a required choice: post(..., collisions=True) plans with Tesseract; collisions=False plans "
        "without and needs allow_no_collisions=True; or pass result= from simulate()",
        "not posted: 897 samples are unreachable or colliding (see the messages)",
        "plug-in post 'universal_robots_urp' is generated only (no read-back parser): pass allow_generated_only=True "
        "and check the program on the controller's simulator before use",
        "not posted: the KUKA controller generation is not stated for robot kr120.",
        "not posted: the program has 9000 lines in one file and this robot's controller profile has no line limit "
        "(x). Set max_lines in the controller profile or pass allow_unsplit=True to post one file",
        "not posted: the cell is not ready for machine posts (x). Link-move limits: EXAMPLE value, counts as not "
        "entered for a machine post (x). Enter them on the Cell setup page, or post SIMULATION ONLY",
    ]
    for m in messages:
        fix = lc_check.fix_for(m)
        assert not fix.startswith("read the message"), m
        assert "allow_" not in fix or "do not pass allow_" in fix, fix


@needs_core
def test_lc_check_station_with_example_values_passes_simulation_only(tmp_path, monkeypatch, capsys):
    """Owner decision 2026-12-06: a station of EXAMPLE values is refused for the machine. lc_check station then runs
    the SIMULATION ONLY post (Session.post(sim_only=True), the gate's cable_sim_only) and says both in its PASS line;
    any other refusal stays a FIX. Session.post passes sim_only to the gate, and only when asked."""
    from lithocam.studio import api, program
    seen = []

    def gate(*a, **k):
        seen.append(k.get("cable_sim_only"))
        if not k.get("cable_sim_only"):
            raise program.PostRefused("not posted: the cell is not ready for machine posts (x). Link-move limits: "
                                      "EXAMPLE value, counts as not entered for a machine post (x)")
        raise program.PostRefused("not posted: TEST stop after the gate")
    monkeypatch.setattr(program, "gate_records", gate)
    s = api.Session("ur10e")
    monkeypatch.setattr(s, "_plan_to_post", lambda *a, **k: object())
    monkeypatch.setattr(s, "_leftover_gate", lambda *a, **k: None)
    for sim in (False, True):
        with pytest.raises(api.ApiError):
            s.post("Main", sim_only=sim)
    assert seen == [False, True]
    import types

    class Fake:
        last_post = None

        def __init__(self, why=None):
            self.why, self.calls = why, []

        def programs(self):
            return ["Main"]

        def _prog(self, name):
            return program.Program(name, [])

        def simulate(self, name, collisions=True):
            return types.SimpleNamespace(issues=[], unreachable=0, samples=10, collision="Tesseract")

        def post(self, name, dialect="", sim_only=False):
            self.calls.append(sim_only)
            if not sim_only:
                raise api.ApiError(self.why)
            return "text"
    station = tmp_path / "s.lcs.json"
    station.write_text("{}", encoding="utf-8")
    ex = Fake("not posted: the cell is not ready for machine posts (x). Link-move limits: EXAMPLE value, counts as "
              "not entered for a machine post (x)")
    monkeypatch.setattr(api.Session, "open", staticmethod(lambda p: ex))
    assert lc_check.check_station(str(station)) == 0 and ex.calls == [False, True]
    line = capsys.readouterr().out.strip()
    assert line.startswith("PASS") and "SIMULATION ONLY post gate passed; machine post refused, EXAMPLE values" in line
    other = Fake("not posted: no cable allowance is entered")
    monkeypatch.setattr(api.Session, "open", staticmethod(lambda p: other))
    assert lc_check.check_station(str(station)) == 1 and other.calls == [False]       # never a SIMULATION ONLY pass
    assert capsys.readouterr().out.startswith("FIX: enter the cell's cable allowance")


def test_lc_check_prints_one_line(capsys):
    assert lc_check.main(["fix", "unknown step 'rastr'. Valid steps: movej"]) == 1
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith("FIX: ")
    assert lc_check.main([]) == 2


@pytest.mark.skipif(not _runtime_ok(), reason="needs the _lithocam core and tesseract-robotics")
def test_step_catalog_is_current():
    cat = check_skills.build_catalog()
    assert cat is not None
    assert check_skills.CATALOG.read_text(encoding="utf-8") == cat


@needs_core
@pytest.mark.skipif(not _runtime_ok(), reason="needs the _lithocam core and tesseract-robotics")
@pytest.mark.parametrize("example", check_skills.examples(), ids=lambda p: p.stem)
def test_example_runs_headless(example):
    ok, seconds, last = check_skills.run_example(example)
    assert ok, "{} ({:.1f} s): {}".format(example.name, seconds, last)


@needs_core
@pytest.mark.skipif(not _runtime_ok(), reason="needs the _lithocam core and tesseract-robotics")
def test_lc_check_passes_the_quickstart_station(tmp_path):
    ex = SKILLS / "lithocam-quickstart" / "examples" / "relief_quickstart.py"
    env_py = str(REPO / "python" / "src")
    import os
    env = dict(os.environ, PYTHONPATH=env_py + os.pathsep + os.environ.get("PYTHONPATH", ""),
               QT_QPA_PLATFORM="offscreen")
    cp = subprocess.run([sys.executable, str(ex), "--set", "OUT_DIR=" + str(tmp_path)], env=env, capture_output=True,
                        text=True, timeout=check_skills.EXAMPLE_TIMEOUT_S)
    assert cp.returncode == 0, cp.stderr[-500:]
    chk = subprocess.run([sys.executable, str(SKILLS / "lithocam-check" / "scripts" / "lc_check.py"), "station",
                          str(tmp_path / "relief.lcs.json")], env=env, capture_output=True, text=True,
                         timeout=check_skills.EXAMPLE_TIMEOUT_S)
    line = chk.stdout.strip()
    assert chk.returncode == 0 and line.startswith("PASS") and len(line.splitlines()) == 1, line + chk.stderr[-300:]
    # the quickstart holds EXAMPLE values (owner decision 2026-12-06): its machine post is refused, said in the line
    assert "SIMULATION ONLY post gate passed; machine post refused, EXAMPLE values" in line, line
