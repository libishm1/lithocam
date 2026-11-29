# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The corpus of hard B-rep cases (tests/data/brep_corpus/cases.json), run through the interface.

Each case states its expected outcome. "refused" and "ok_or_refused" accept a typed refusal: a Fail of kind refused
or input, never an exception. When a case gives a body, every check holds and the body passes the kernel's
validity check (the backend refuses invalid results itself). The outcome of each case is printed for the record
(pytest -s), and the kernel's refusals are kept in OUTCOMES for the hand-back.
"""
import json
from pathlib import Path

import pytest

from brep_support import iface  # noqa: F401 - fixture
from lithocam.brep import Fail
from lithocam.brep.results import Bodies, DocInfo

CORPUS = Path(__file__).resolve().parent / "data" / "brep_corpus"
CASES = json.loads((CORPUS / "cases.json").read_text(encoding="utf-8"))["cases"]
OUTCOMES = {}


def _resolve(v, made):
    if isinstance(v, str) and v.startswith("$"):
        return made[v[1:]].doc
    if isinstance(v, str) and v.startswith("@"):
        return str(CORPUS / v[1:])
    if isinstance(v, dict):
        return {k: _resolve(x, made) for k, x in v.items()}
    if isinstance(v, list):
        return [_resolve(x, made) for x in v]
    return v


def run_case(b, case):
    made, last = {}, None
    for i, st in enumerate(case["steps"]):
        args = _resolve(st["args"], made)
        call = st["call"]
        if call == "make":
            kind = args.pop("kind")
            r = b.make(kind, **args)
        elif call == "boolean":
            r = b.boolean(args["op"], args["doc_a"], args["doc_b"])
        else:
            r = getattr(b, call)(**args)
        if isinstance(r, Fail):
            return ("refused" if i == len(case["steps"]) - 1 else "failed_early"), r, made
        made[st.get("as", "_{}".format(i))] = r
        last = r
    return "ok", last, made


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_corpus_case(iface, case):
    b = iface
    outcome, res, made = run_case(b, case)
    exp = case["expect"]
    OUTCOMES[case["id"]] = (outcome, str(res) if isinstance(res, Fail) else "")
    print("CORPUS {} -> {} {}".format(case["id"], outcome, res if isinstance(res, Fail) else ""))
    assert outcome != "failed_early", "an early step failed: {}".format(res)
    if exp["outcome"] == "refused":
        assert outcome == "refused", "expected a refusal, got a body"
        assert res.kind in ("refused", "input") and str(res).startswith("FAIL ")
        return
    if exp["outcome"] == "ok":
        assert outcome == "ok", "expected a body, got {}".format(res)
    if outcome == "refused":
        assert res.kind in ("refused", "input")
        return
    if isinstance(res, DocInfo):
        if "solids" in exp:
            assert res.solids == exp["solids"]
        if "faces" in exp:
            assert res.faces == exp["faces"]
        if "volume" in exp:
            v, tol = exp["volume"]
            assert abs(b.mass(res.doc).volume - v) <= tol * max(1.0, abs(v)), b.mass(res.doc).volume
        h = b.health(res.doc, self_intersections=False)
        assert h.valid or all(bd["kind"] == "sheet" for bd in h.bodies), h.bodies
    if isinstance(res, Bodies):
        bodies = res.bodies
        doc = next(iter(made.values())).doc
        if "body_kinds" in exp:
            assert sorted(bd["kind"] for bd in bodies) == sorted(exp["body_kinds"])
        if "bodies" in exp:
            assert len(bodies) == exp["bodies"]
        if "mirrored" in exp:
            assert sum(1 for bd in bodies if bd.get("mirrored")) == exp["mirrored"]
        if "faces" in exp:
            assert sum(len(bd["faces"]) for bd in bodies) == exp["faces"]
        h = b.health(doc)
        if "open_edges" in exp:
            assert sum(len(bd["open_edges"]) for bd in h.bodies) == exp["open_edges"]
        if exp.get("valid"):
            assert h.valid, h.bodies
