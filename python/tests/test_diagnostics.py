# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.diagnostics: records from a planner header, JSON lines, redaction, the debug bundle and explain."""
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest

from lithocam.diagnostics import __main__ as CLI
from lithocam.diagnostics import bundle as B
from lithocam.diagnostics import codes as C
from lithocam.diagnostics import explain as X
from lithocam.diagnostics import records as R
from lithocam.diagnostics.redact import Redactor

DOCS = Path(__file__).resolve().parents[2] / "docs"
FAKE_USER = "zqfakeuser"
FAKE_PATH = "C:\\Users\\" + FAKE_USER + "\\private\\scans\\block7.stl"


def _header():
    from lithocam.studio import cell_limits
    warn = cell_limits.WARNINGS["stock_not_modelled"].format(step=2, why="no roughing record")
    ref = {"failure": "start invalid", "reason": "the start configuration is in collision",
           "what": "step 3: setup 2: transition to cut 14",
           "contact": {"a": "cutter_holder", "b": "stone", "depth_mm": 4.25, "gap_mm": 0.75, "clearance_mm": 5.0,
                       "source": "StockGuard"},
           "tried": [{"end": "start", "label": "spin +30", "ok": False, "why": "in collision"},
                     {"end": "start", "label": "branch 2", "ok": False, "why": "outside the joint limits"}]}
    shallow = dict(ref, what="step 3: setup 2: transition to cut 20",
                   contact={"a": "cutter", "b": "part", "depth_mm": float("nan"), "gap_mm": float("nan"),
                            "clearance_mm": float("nan"), "source": "CutterGuard"}, tried=[])
    tmo = {"failure": "timeout", "reason": "no tier found a path", "what": "step 4: transition to cut 2"}
    return {"format": "lithocam.result", "program": "statue A",
            "issues": [{"code": "CHORD_GOUGE", "severity": "error", "step": 4, "message": "step 5: CHORD_GOUGE: 3 "
                        "posted moves cut into the part", "value": 0.31, "limit": 0.1}],
            "errors": ["step 5: CHORD_GOUGE: 3 posted moves cut into the part",
                       "step 3: setup 2: transition to cut 14: link refused (not posted): start invalid: x",
                       "step 6: transition to cut 1: link refused (not posted): iteration limit: no tier",
                       "step 7: something odd at " + FAKE_PATH],
            "stats": {"link_refusals": [ref, shallow, tmo]},
            "cell_warnings": [warn],
            "rough_record": {"program": "rough", "chain": {}, "unreachable": 3, "errors": 0, "left_out": 7,
                             "left_out_unknown": False,
                             "cuts": {"0": {"posted": [], "left": [[1.0, 2.0, 3.0, "arm_stone"],
                                                                   [1.5, 2.0, 3.0, "arm_stone"],
                                                                   [9.0, 9.0, 9.0, "joint_limit"]], "drop": [[0]]}}},
            "left_out_causes": {"total": 9, "causes": {"arm_stone": 6, "joint_limit": 1, "wrist_twist": 2}}}


def _validate(r, schema, known):
    assert set(schema["required"]) <= set(r), set(schema["required"]) - set(r)
    assert set(r) <= set(schema["properties"]), set(r) - set(schema["properties"])
    assert re.match(schema["properties"]["code"]["pattern"], r["code"])
    assert r["code"] in known, r["code"]
    assert r["severity"] in ("error", "warning", "info")
    assert r["message"]
    for k in ("depth_mm", "gap_mm", "clearance_mm"):
        assert r[k] is None or (isinstance(r[k], float) and math.isfinite(r[k]))
    assert set(r["versions"]) >= {"lithocam", "commit", "python", "numpy", "platform"}


def test_records_from_header_are_typed_and_valid(tmp_path):
    recs = R.from_header(_header())
    schema = json.loads((DOCS / "diagnostics.schema.json").read_text(encoding="utf-8"))
    known = C.all_codes()
    for r in recs:
        _validate(r, schema, known)
    by = {}
    for r in recs:
        by.setdefault(r["code"], []).append(r)
    s = by["LINK_INVALID_START"]
    assert len(s) == 2                                       # two typed rows; their error text is not doubled
    deep = [r for r in s if r["depth_mm"] is not None][0]
    assert deep["pair"] == ["cutter_holder", "stone"] and deep["step"] == 3 and deep["setup"] == 2
    assert deep["clearance_mm"] == 5.0 and deep["contact_source"] == "StockGuard" and len(deep["tried"]) == 2
    assert by["LINK_TIMEOUT"][0]["step"] == 4
    assert by["LINK_ITERS_LIMIT"][0]["source"] == "errors"   # an error text without a row is still typed
    assert len(by["CHORD_GOUGE"]) == 1 and by["CHORD_GOUGE"][0]["step"] == 5
    assert by["ERROR"][0]["step"] == 7
    assert by["CELL_STOCK_NOT_MODELLED"][0]["step"] == 2
    assert by["ROUGH_UNREACHABLE"][0]["count"] == 3 and by["ROUGH_LEFT_OUT"][0]["count"] == 7
    assert by["ROUGH_DROP"][0]["setup"] == 1
    arm = by["CAUSE_ARM_STONE"]                              # 2 in setup 1 from the record, 4 more from the ledger
    assert sorted(r["count"] for r in arm) == [2, 4] and sum(r["count"] for r in arm) == 6
    assert sum(r["count"] for r in by["CAUSE_JOINT_LIMIT"]) == 1
    assert by["CAUSE_WRIST_TWIST"][0]["count"] == 2
    p = tmp_path / "d.jsonl"
    assert R.write_jsonl(p, recs) == len(recs)
    assert R.read_jsonl(p) == json.loads(json.dumps(recs))
    assert R.from_any(p) == R.read_jsonl(p)


def test_records_from_an_expansion_match_its_header():
    from types import SimpleNamespace

    from lithocam.studio.program import Issue
    h = _header()
    ex = SimpleNamespace(typed_issues=[Issue(**h["issues"][0])], errors=h["errors"], stats=h["stats"],
                         rough_record=h["rough_record"], left_out_causes=h["left_out_causes"],
                         cell_warnings=h["cell_warnings"])
    assert [r["code"] for r in R.from_expansion(ex)] == [r["code"] for r in R.from_header(h)]


def test_record_refuses_unknown_field_and_empty_message():
    with pytest.raises(KeyError):
        R.record("ERROR", "x", colour="red")
    with pytest.raises(ValueError):
        R.record("ERROR", "")


def test_redaction_removes_paths_and_user_names(tmp_path):
    red = Redactor(run_dir=str(tmp_path), users=[FAKE_USER])
    s = red.text("mesh {} and /home/{}/x.ply and /d/robot_ws/a.json and {}\\r.json by {}".format(
        FAKE_PATH, FAKE_USER, tmp_path, FAKE_USER.upper()))
    assert FAKE_USER not in s.lower() and "C:\\" not in s and "/home/" not in s and "/d/" not in s
    assert "block7.stl" in s and "./r.json" in s.replace("\\", "/")
    assert red.leaks(s) == []
    assert red.leaks(FAKE_PATH)
    o = red.obj({"k": [FAKE_PATH, 1.5], FAKE_USER: None})
    assert FAKE_USER not in json.dumps(o).lower()
    home = str(Path.home())
    assert home not in Redactor().text("at " + home + "\\x")


def _run_dir(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    ext = tmp_path / "elsewhere"
    ext.mkdir()
    mesh = ext / "block7.stl"
    mesh.write_bytes(b"solid x\nendsolid x\n" * 10)
    st = {"robot": "ur10e", "part": {"mesh": str(mesh)}, "note": "by " + FAKE_USER,
          "local": str(run / "feasmap.json"), "part_path": "dome.stl"}
    (run / "dome.stl").write_bytes(b"solid d\nendsolid d\n")
    (run / "station.lcs.json").write_text(json.dumps(st))
    h = _header()
    arrays = {"header": np.frombuffer(json.dumps(h).encode(), np.uint8),
              "records": np.frombuffer(json.dumps([["comment", {"text": FAKE_PATH}]]).encode(), np.uint8),
              "q": np.zeros((5, 6))}
    np.savez_compressed(str(run / "station.statue_A.lcr.npz"), **arrays)
    (run / "feasmap.json").write_text(json.dumps({"cells": 4, "src": FAKE_PATH}))
    (run / "feasmap.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    (run / "big_referee.json").write_text(json.dumps({"pad": "x" * 300000}))
    (run / "scan.ply").write_bytes(b"ply\n" + b"0" * 100)
    return run, mesh


def test_bundle_round_trip_is_redacted_and_complete(tmp_path):
    run, mesh = _run_dir(tmp_path)
    out = tmp_path / "b.zip"
    m = B.build(run, out, max_mb=0.1, users=[FAKE_USER])
    with zipfile.ZipFile(str(out)) as z:
        names = set(z.namelist())
        for n in ("README.md", "diagnostics.jsonl", "manifest.json", "versions.json", "run/station.lcs.json",
                  "run/station.statue_A.header.json", "run/station.statue_A.lcr.npz", "run/feasmap.json",
                  "run/feasmap.png"):
            assert n in names, n
        assert "run/big_referee.json" not in names and "run/scan.ply" not in names
        for n in names:
            if n.endswith((".json", ".jsonl", ".md")):
                t = z.read(n).decode("utf-8")
                assert FAKE_USER not in t.lower(), n
                assert "C:\\\\Users" not in t and "C:\\Users" not in t, n
                assert str(tmp_path) not in t and str(tmp_path).replace("\\", "/") not in t, n
        st = json.loads(z.read("run/station.lcs.json"))
        assert st["part"]["mesh"] == "external/block7.stl" and st["local"] == "feasmap.json"
        import io
        with np.load(io.BytesIO(z.read("run/station.statue_A.lcr.npz"))) as a:
            assert FAKE_USER not in bytes(a["header"]).decode().lower()
            assert FAKE_USER not in bytes(a["records"]).decode().lower()
            assert a["q"].shape == (5, 6)
        readme = z.read("README.md").decode()
    ex = {e["name"]: e for e in m["external"]}
    import hashlib
    assert ex["block7.stl"]["sha256"] == hashlib.sha256(mesh.read_bytes()).hexdigest()
    left = {e["name"]: e["reason"] for e in m["excluded"]}
    assert "size limit" in left["big_referee.json"] and "scan.ply" in left
    assert "lc_check.py station bundle/run/station.lcs.json" in readme and "block7.stl" in readme
    assert "LINK_INVALID_START" in readme
    recs = X.load(out)
    assert {r["code"] for r in recs} >= {"LINK_INVALID_START", "CAUSE_ARM_STONE", "CHORD_GOUGE"}
    assert "run/dome.stl" not in names and ex["dome.stl"]["in_run"] and "run/dome.stl" in readme
    assert ex["dome.stl"]["sha256"] == hashlib.sha256((run / "dome.stl").read_bytes()).hexdigest()
    m2 = B.build(run, tmp_path / "b2.zip", max_mb=0.1, allow_large=True, users=[FAKE_USER], include_inputs=True)
    assert "big_referee.json" not in {e["name"] for e in m2["excluded"]}
    assert "run/dome.stl" in {r["path"] for r in m2["included"]}
    assert "dome.stl" not in {e["name"] for e in m2["external"]}


def test_bundle_of_one_result_file(tmp_path):
    run, _ = _run_dir(tmp_path)
    m = B.build(run / "station.statue_A.lcr.npz", tmp_path / "one.zip", users=[FAKE_USER])
    assert m["records"] > 0
    paths = {r["path"] for r in m["included"]}
    assert "run/station.lcs.json" in paths and "run/feasmap.png" in paths


def test_explain_groups_by_code_with_worst_first(tmp_path, capsys):
    recs = R.from_header(_header())
    txt = X.summary(recs)
    lines = txt.splitlines()
    assert re.match(r"\d+ records, \d+ codes", lines[0])
    head = [ln for ln in lines if ln and not ln.startswith(" ")][1:]
    sev = [("[error]" in ln) for ln in head]
    assert sev == sorted(sev, reverse=True)                  # errors first
    i = lines.index(next(ln for ln in lines if ln.startswith("LINK_INVALID_START")))
    assert "2 finding(s)" in lines[i] and "steps 3" in lines[i]
    assert "depth_mm 4.250" in lines[i + 1] and "pair cutter_holder|stone" in lines[i + 1]
    assert "tried 2 (0 ok)" in lines[i + 1]
    assert any(ln.startswith("CAUSE_ARM_STONE") and "6 finding(s)" in ln for ln in lines)
    assert txt.count("  next: ") == len({r["code"] for r in recs})
    assert X.summary([]).startswith("no diagnostic records")
    p = tmp_path / "d.jsonl"
    R.write_jsonl(p, recs)
    assert CLI.main(["explain", str(p), "--worst", "1"]) == 0
    assert capsys.readouterr().out == X.summary(recs, 1)
