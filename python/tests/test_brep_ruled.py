# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.brep.ruled (through the B-rep interface, in the worker) equals lithocam.ruled.analyse_step.

The reference runs lithocam.ruled in the Python that has OCP (this one, or LITHOCAM_MODEL_PYTHON), in a subprocess.
Tolerance: every number within 1e-9 relative or 1e-9 x the part's diagonal; strings, labels and list lengths equal.
Measured on the development machine: exactly equal (no difference at all) on the six example STEP files at the
default rules (outputs record, docs/BREP_WORKER.md).

Default rules on all six files take about 170 s per side, so the default run uses reduced sampling on every file
and the default rules on one. LITHOCAM_BREP_FULL=1 runs the default rules on all six.
"""
import json
import math
import os
import subprocess
from dataclasses import asdict, fields

import pytest

from brep_support import STEP_FILES, WORKER_PY, need_worker, ok
from lithocam.brep.client import SRC, WorkerBRep
from lithocam.brep.rules import Rules

REDUCED = {"n_rulings": 3, "plane_angles": 2, "n_samples": 16, "trim_step": 10.0, "curvature_samples": 4}
REL = 1e-9

_REF = r"""
import json, sys
from dataclasses import asdict, fields
from lithocam import ruled as R
rules = json.loads(sys.argv[1])
out = {"fields": [[f.name, f.default] for f in fields(R.Rules)], "reports": {}}
for p in sys.argv[2:]:
    out["reports"][p] = json.loads(R.analyse_step(p, R.Rules(**rules)).to_json())
print(json.dumps(out))
"""


def reference(rules, paths, timeout=280):
    env = dict(os.environ, PYTHONPATH=SRC)
    r = subprocess.run([WORKER_PY, "-c", _REF, json.dumps(rules)] + [str(p) for p in paths], capture_output=True,
                       text=True, env=env, timeout=timeout)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def differences(a, b, scale, where="", out=None):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            out.append((where, "keys", list(a), list(b)))
        for k in a:
            if k in b:
                differences(a[k], b[k], scale, where + "." + k, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((where, "length", len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            differences(x, y, scale, "{}[{}]".format(where, i), out)
    elif isinstance(a, float) and isinstance(b, float):
        if not math.isclose(a, b, rel_tol=REL, abs_tol=REL * scale):
            out.append((where, "number", a, b))
    elif a != b:
        out.append((where, "value", a, b))
    return out


@pytest.fixture(scope="module")
def worker():
    need_worker()
    w = WorkerBRep(timeout=280.0)
    yield w
    w.shutdown()


def _brep_report(w, path, rules):
    d = ok(w.open(str(path)))
    try:
        return ok(w.ruled(d.doc, **rules)).report
    finally:
        w.close(d.doc)


def test_rules_copy_matches_lithocam_ruled():
    need_worker()
    ref = reference({}, [])
    assert ref["fields"] == [[f.name, f.default] for f in fields(Rules)]


def test_ruled_json_equals_reference_reduced_rules_on_every_example(worker):
    ref = reference(REDUCED, STEP_FILES)["reports"]
    for p in STEP_FILES:
        mine = json.loads(json.dumps(_brep_report(worker, p, REDUCED)))
        theirs = ref[str(p)]
        diff = differences(mine, theirs, theirs["scale"])
        assert not diff, "{}: {} differences, first {}".format(p.name, len(diff), diff[:5])
        assert mine["rules"] == dict(asdict(Rules()), **REDUCED)


@pytest.mark.parametrize("path", STEP_FILES[:1] if os.environ.get("LITHOCAM_BREP_FULL") != "1" else STEP_FILES,
                         ids=lambda p: p.stem)
def test_ruled_json_equals_reference_default_rules(worker, path):
    theirs = reference({}, [path])["reports"][str(path)]
    mine = json.loads(json.dumps(_brep_report(worker, path, {})))
    diff = differences(mine, theirs, theirs["scale"])
    assert not diff, "{}: {} differences, first {}".format(path.name, len(diff), diff[:5])
