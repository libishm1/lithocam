# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Part-modelling front end (examples/parts, docs/PART_MODELLING.md).

The recipes need build123d, an optional install that lithocam's own environment does not carry. They run in a
separate process: this Python when it has build123d, else the Python named by LITHOCAM_MODEL_PYTHON; with neither,
the recipe tests are skipped. The STEP checker needs OCP the same way. The command-line checks that stop before
build123d is imported, and the plan table check (the studio API's parameter checks, no planning), run everywhere the
lithocam core loads.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PARTS = ROOT / "examples" / "parts"
SRC = ROOT / "python" / "src"
STEP_DIR = Path(__file__).resolve().parent / "data" / "step"
RECIPE_TIMEOUT_S = 300          # build123d's import alone took ~25 s on the development machine

# faces of the default part (a regression count), and the bounding box from the parameters
RECIPES = {
    "chamfered_block": (18, lambda p: (p["length"], p["width"], p["height"])),
    "cornice_moulding": (12, lambda p: (p["length"], p["depth"], p["height"])),
    "fluted_panel": (27, lambda p: (p["length"], p["width"], p["thickness"])),
    "sink_tray": (18, lambda p: (p["length"], p["width"], p["thickness"])),
    "bullnose_tread": (16, lambda p: (p["length"], p["going"], p["thickness"])),
    "voussoir": (6, lambda p: (None, p["depth"] if p["pose"] == "bed" else None, None)),
    "hypar_block": (6, lambda p: (p["length"], p["width"], max(p["h_00"], p["h_10"], p["h_01"], p["h_11"]))),
}


def _python_with(module):
    if importlib.util.find_spec(module) is not None:
        return sys.executable
    py = os.environ.get("LITHOCAM_MODEL_PYTHON", "")
    if py and Path(py).exists():
        r = subprocess.run([py, "-c", "import {}".format(module)], capture_output=True, timeout=RECIPE_TIMEOUT_S)
        if r.returncode == 0:
            return py
    return None


def _run(py, args, timeout=RECIPE_TIMEOUT_S, cwd=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([py] + [str(a) for a in args], capture_output=True, text=True, timeout=timeout, env=env,
                          cwd=cwd)


def _last(r):
    lines = r.stdout.strip().splitlines()
    return lines[-1] if lines else ""


@pytest.fixture(scope="module")
def model_python():
    py = _python_with("build123d")
    if py is None:
        pytest.skip("build123d is not installed here and LITHOCAM_MODEL_PYTHON names no Python with it")
    return py


@pytest.fixture(scope="module")
def ocp_python():
    py = _python_with("OCP")
    if py is None:
        pytest.skip("OCP is not installed here and LITHOCAM_MODEL_PYTHON names no Python with it")
    return py


def _params(name):
    r = _run(sys.executable, [PARTS / (name + ".py"), "--params"], timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads(r.stdout)


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_recipe_cli_needs_no_build123d_for_params_and_bad_input(name):
    p = _params(name)
    assert p["origin"] in ("corner", "center")
    r = _run(sys.executable, [PARTS / (name + ".py"), "--set", "no_such_key=1"], timeout=60)
    assert r.returncode == 1 and _last(r).startswith("FAIL unknown parameter 'no_such_key'")
    first = next(k for k, v in p.items() if isinstance(v, float))
    r = _run(sys.executable, [PARTS / (name + ".py"), "--set", "{}=-5".format(first)], timeout=60)
    assert r.returncode == 1 and _last(r).startswith("FAIL"), r.stdout


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_recipe_builds_a_step_and_its_pass_line(name, model_python, tmp_path):
    out = tmp_path / (name + ".step")
    r = _run(model_python, [PARTS / (name + ".py"), "--out", out])
    line = _last(r)
    assert r.returncode == 0 and line.startswith("PASS "), r.stdout + r.stderr
    _, rest = line.split(" ", 1)
    file, bbox, faces, edges = rest.rsplit(" ", 3)
    assert Path(file) == out and out.stat().st_size > 1000
    faces_want, size = RECIPES[name]
    assert int(faces) == faces_want and int(edges) > int(faces)
    got = [float(v) for v in bbox.split("x")]
    for g, w in zip(got, size(_params(name))):
        if w is not None:
            assert g == pytest.approx(w, abs=0.1)


def test_recipe_output_is_deterministic(model_python, tmp_path):
    a, b = tmp_path / "a.step", tmp_path / "b.step"
    for out in (a, b):
        r = _run(model_python, [PARTS / "voussoir.py", "--out", out, "--set", "count=7", "--set", "index=0"])
        assert r.returncode == 0, r.stdout + r.stderr
    assert a.read_bytes() == b.read_bytes()


def test_recipe_override_changes_the_part(model_python, tmp_path):
    out = tmp_path / "f.step"
    r = _run(model_python, [PARTS / "fluted_panel.py", "--out", out, "--set", "flutes=3", "--set", "pitch=80"])
    assert r.returncode == 0, r.stdout + r.stderr
    assert int(_last(r).rsplit(" ", 2)[1]) == 6 + 3 * 3          # the six box faces, three per flute


def test_check_step_on_a_shipped_step(ocp_python, tmp_path):
    step = STEP_DIR / "cladding_panel.step"
    js, stl = tmp_path / "c.json", tmp_path / "c.stl"
    r = _run(ocp_python, [PARTS / "check_step.py", step, "--json", js, "--stl", stl])
    assert r.returncode == 0 and _last(r).startswith("PASS "), r.stdout + r.stderr
    d = json.loads(js.read_text(encoding="utf-8"))
    assert d["solids"] == 1 and d["closed"] and d["valid"] and d["free_edges"] == 0
    assert d["size"] == pytest.approx([600.0, 400.0, 30.0], abs=1e-3)
    assert d["volume_mm3"] == pytest.approx(7184717, rel=1e-4)           # docs/FEATURES.md
    assert d["min_edge_mm"] == pytest.approx(3.0, abs=1e-6)              # the 3 mm kerf slot
    assert d["lithocam_loads"] and d["lithocam_triangles"] > 0
    assert stl.read_text(encoding="ascii").startswith("solid ")


def test_check_step_refuses_an_unreadable_file(ocp_python, tmp_path):
    bad = tmp_path / "bad.step"
    bad.write_text("not a step file\n", encoding="ascii")
    r = _run(ocp_python, [PARTS / "check_step.py", bad])
    # OpenCascade's own parse messages may reach stdout after the FAIL line
    assert r.returncode == 1 and any(x.startswith("FAIL") for x in r.stdout.splitlines()), r.stdout


def test_plan_table_passes_the_api_checks(tmp_path):
    """Every PLANS entry builds a valid station (step kinds, parameters, tools) on a small box part. No planning."""
    pytest.importorskip("numpy", reason="the part recipes need numpy")
    pytest.importorskip("lithocam.studio.core", reason="the _lithocam core is not built", exc_type=ImportError)
    sys.path.insert(0, str(PARTS))
    try:
        import plan_part
    finally:
        sys.path.remove(str(PARTS))
    stl = tmp_path / "box.stl"
    v = [(0, 0, 0), (100, 0, 0), (100, 80, 0), (0, 80, 0), (0, 0, 50), (100, 0, 50), (100, 80, 50), (0, 80, 50)]
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6),
         (3, 0, 4), (3, 4, 7)]
    with open(stl, "w", encoding="ascii") as fh:
        fh.write("solid box\n")
        for t in f:
            fh.write("facet normal 0 0 0\n outer loop\n")
            for i in t:
                fh.write("  vertex {} {} {}\n".format(*v[i]))
            fh.write(" endloop\nendfacet\n")
        fh.write("endsolid box\n")
    for name in plan_part.PLANS:
        s, idx = plan_part.session_for(name, str(stl), str(tmp_path / "faces.json"))
        steps = s.station.programs[0].steps
        assert steps[idx].kind == plan_part.PLANS[name]["step"][0]
    assert set(plan_part.PLANS) == set(RECIPES)
