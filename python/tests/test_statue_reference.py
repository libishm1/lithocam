# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The reference mesh of a statue step (2026-11-21, planner4 item 5; step parameter `reference`): a part planned on
a mesh that lies inside the part as scanned (what a decimation can leave). With the reference named, the cutter
guard, the posted chord check and the leftover areas are taken against the scan; the passes stay on the planning
mesh. Without it nothing changes. The small case: a sphere planned 0.8 mm inside the scanned sphere."""
import json
import math

import numpy as np
import pytest

pytest.importorskip("lithocam.studio.core")

from lithocam import statue as S  # noqa: E402
from lithocam.studio import cam, statue_ops as O  # noqa: E402
from lithocam.studio.core import lc  # noqa: E402

from test_statue_studio import TOOLS_CSV, _write_stl  # noqa: E402

R_SCAN, INSIDE = 30.0, 0.8            # the scan's radius; the planning mesh lies this far inside it
CENTRE = np.array([0.0, 0.0, 45.0])


def sphere(r, n=48):
    """A closed sphere of radius r about CENTRE (latitude rings, two poles)."""
    V = [[0.0, 0.0, r]]
    for i in range(1, n):
        th = math.pi * i / n
        for j in range(2 * n):
            ph = math.pi * j / n
            V.append([r * math.sin(th) * math.cos(ph), r * math.sin(th) * math.sin(ph), r * math.cos(th)])
    V.append([0.0, 0.0, -r])
    m = 2 * n
    F = []
    for j in range(m):
        F.append([0, 1 + j, 1 + (j + 1) % m])
    for i in range(n - 2):
        a, b = 1 + i * m, 1 + (i + 1) * m
        for j in range(m):
            F.append([a + j, b + j, b + (j + 1) % m])
            F.append([a + j, b + (j + 1) % m, a + (j + 1) % m])
    last, a = len(V) - 1, 1 + (n - 2) * m
    for j in range(m):
        F.append([a + j, last, a + (j + 1) % m])
    return np.asarray(V, float) + CENTRE, np.asarray(F)


PARAMS = {"stepover": 6.0, "step": 3.0, "families": "contour", "facing_deg": 180.0, "table_radius": 0.0,
          "field_cell": 1.0, "field_max": 30.0, "clearance": 10.0, "region": "50,70", "table": "e1",
          "chord_tol": 0.05}


@pytest.fixture()
def case(tmp_path):
    Vs, Fs = sphere(R_SCAN)
    Vp, Fp = sphere(R_SCAN - INSIDE)
    _write_stl(tmp_path / "scan.stl", Vs, Fs)
    _write_stl(tmp_path / "plan.stl", Vp, Fp)
    (tmp_path / "tools.csv").write_text(TOOLS_CSV)
    tools = {t.id: t for t in lc.read_tool_library(str(tmp_path / "tools.csv")).tools}
    return cam.load_stl(tmp_path / "plan.stl"), tools, str(tmp_path / "scan.stl")


def test_the_planning_mesh_sits_inside_the_scan(case):
    tris, tools, ref = case
    plan = O._model_of(tris, O._with_defaults("statue_finish5", dict(PARAMS)))[1]
    scan = O._check_model(tris, O._with_defaults("statue_finish5", dict(PARAMS, reference=ref)))
    assert scan is not plan and len(scan.F) == len(plan.F)
    sd, _ = scan.query.signed(plan.V[::7], 3.0)
    assert np.all(sd < 0) and np.max(np.abs(sd + INSIDE)) < 0.1          # every planning vertex 0.8 mm inside
    assert O._check_model(tris, O._with_defaults("statue_finish5", dict(PARAMS))) is plan   # no reference: as before


def test_the_guard_judges_against_the_scan(case):
    """A ball that touches the planning mesh is 0.8 mm inside the scan: the link guard of a step with a reference
    refuses it; the guard of the same step without one passes it."""
    tris, tools, ref = case
    tool = tools["B6"]
    r = 3.0
    d = np.array([1.0, 0.0, 0.5])
    d /= np.linalg.norm(d)
    tip = CENTRE + d * (R_SCAN - INSIDE + r) - d * r          # the ball touches the planning sphere; axis = d
    verdict = {}
    for name, p in (("plan", dict(PARAMS)), ("scan", dict(PARAMS, reference=ref))):
        O.statue_finish5(tris, None, tool, None, **p)
        g = O._LAST_STEP["guard"]
        assert bool(g.get("reference")) == (name == "scan")
        guard = O.CutterGuard(None, None, np.eye(4), np.eye(4), 0.0, O._guard_model(g), O._cutter_back(g["cutter"]),
                              body=False)
        verdict[name] = bool(guard.cutting_refused(tip[None], d[None])[0])
        pb = float(guard.pen_bound(tip[None], d[None])[0])
        assert pb == pytest.approx(INSIDE if name == "scan" else 0.0, abs=0.08)
    assert verdict == {"plan": False, "scan": True}


def test_the_posted_chord_check_reports_the_gouge_into_the_scan(case):
    tris, tools, ref = case
    out = {}
    for name, p in (("plan", dict(PARAMS)), ("scan", dict(PARAMS, reference=ref))):
        moves = O.statue_finish5(tris, None, tools["B6"], None, **p)
        O.take_issues()
        chk = O.posted_chord_check(moves, np.zeros(len(moves)))
        out[name] = (chk, O.take_issues(), len(moves))
    assert out["plan"][2] == out["scan"][2] > 10                  # the same passes: generated on the planning mesh
    assert out["plan"][0]["over_tol"] == 0 and out["plan"][1] == []
    chk, issues, _ = out["scan"]
    assert chk["pen_max_mm"] == pytest.approx(INSIDE, abs=0.08) and chk["over_tol"] == chk["moves_checked"] > 0
    assert [i["code"] for i in issues] == ["CHORD_GOUGE"] and issues[0]["severity"] == "error"
    key = O._LAST_STEP["key"]
    assert O.REPORTS[key]["checks_on"] == "reference"


def test_the_leftover_areas_are_measured_on_the_scan(case, tmp_path):
    """A rest step after a ball: on the planning mesh the ball left stone above the limit only at the rim of the
    region. Measured on a reference 1.5 mm inside the planning mesh the same passes leave 1.5 mm everywhere in the
    region (over the 1 mm limit); measured on the scan 0.8 mm outside they leave no more than on the planning
    mesh. The rest region itself (the passes) does not change with the reference."""
    tris, tools, ref = case
    Vi, Fi = sphere(R_SCAN - INSIDE - 1.5)
    _write_stl(tmp_path / "inner.stl", Vi, Fi)
    prev = [{"kind": "statue_finish5", "tool": O.tool_spec(tools["B6"]),
             "params": dict({k: v for k, v in PARAMS.items() if k not in ("table",)}, stepover=1.0, step=1.5)}]
    base = dict(PARAMS, previous=json.dumps(prev), leftover_tol=1.0, mode="rest", stepover=2.0, step=2.0)
    reps, moves = {}, {}
    for name, p in (("plan", base), ("scan", dict(base, reference=ref)),
                    ("inner", dict(base, reference=str(tmp_path / "inner.stl")))):
        moves[name] = O.statue_rest(tris, None, tools["TB1"], None, **p)
        reps[name] = dict(O.REPORTS[O._LAST_STEP["key"]])
    band = 2 * math.pi * (R_SCAN - INSIDE - 1.5) * 20.0 / 100.0          # the sphere's area in z 50..70, cm2
    assert "leftover_on" not in reps["plan"] and "plan_left_before_cm2" not in reps["plan"]
    assert reps["plan"]["left_before_cm2"] < 0.15 * band                 # the rim of the region only
    assert reps["scan"]["leftover_on"] == "reference"
    assert reps["scan"]["plan_left_before_cm2"] == reps["plan"]["left_before_cm2"]
    assert reps["scan"]["plan_left_after_cm2"] == reps["plan"]["left_after_cm2"]
    grow = (R_SCAN / (R_SCAN - INSIDE)) ** 2                              # the scan's faces are that much larger
    assert reps["scan"]["left_before_cm2"] <= reps["plan"]["left_before_cm2"] * grow + 0.15   # no more stone left
    assert reps["scan"]["reference_faces"] == len(sphere(R_SCAN)[1])
    assert reps["inner"]["left_before_cm2"] == pytest.approx(band, rel=0.15)
    assert reps["inner"]["plan_left_before_cm2"] == reps["plan"]["left_before_cm2"]
    assert len(moves["plan"]) == len(moves["scan"]) == len(moves["inner"])   # the passes are the planning mesh's


def test_a_missing_reference_file_is_an_error(case, tmp_path):
    tris, tools, ref = case
    with pytest.raises(ValueError, match="reference"):
        O.statue_trace(tris, None, tools["V30"], None, **dict(PARAMS, reference=str(tmp_path / "none.stl"),
                                                               min_curvature=0.001))
