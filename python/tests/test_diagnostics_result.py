# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A refused link's typed row (pair, depth, postures tried) survives result save, load and explain; an older result
file without the row is still typed from its error text."""
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam.diagnostics import explain as X  # noqa: E402
from lithocam.diagnostics import records as R  # noqa: E402
from lithocam.studio import program, result  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WHAT = "step 3: setup 2: transition to cut 14"
ROW = {"failure": "goal invalid", "reason": "the goal configuration is in collision", "what": WHAT,
       "contact": {"a": "cutter_holder", "b": "stone", "depth_mm": 3.5, "gap_mm": 1.5, "clearance_mm": 5.0,
                   "source": "StockGuard"},
       "tried": [{"end": "goal", "label": "spin +30", "ok": False, "why": "in collision"}]}


def _saved(tmp_path):
    st = program.Station.load(ROOT / "examples" / "studio" / "wire_turntable_kr120.lcs.json")
    prog = program.Program("T", [program.Step("movej", {"joints": [0.0, -90.0, 90.0, 0.0, 28.6, 0.0]}),
                                 program.Step("movej", {"joints": [10.0, -80.0, 90.0, 0.0, 28.6, 0.0]})])
    st.programs = [prog]
    ex = program.expand(st, program.load_robot("kr120"), prog, {}, None)
    # the planner's row as studio.program._Links.refuse puts it (a refused link with an end in collision)
    ex.stats["link_refusals"] = [dict(ROW)]
    ex.errors.append("{}: link refused (not posted): goal invalid: {}".format(WHAT, ROW["reason"]))
    return st, result.save(tmp_path / "t.lcr.npz", st, prog, ex)


def test_link_refusal_pair_and_depth_survive_save_load_and_explain(tmp_path):
    st, f = _saved(tmp_path)
    got = result.open_result(f, st, allow_stale=True).expansion
    assert got.stats["link_refusals"] == [ROW]
    for recs in (R.from_any(f), R.from_expansion(got)):
        link = [r for r in recs if r["code"].startswith("LINK_")]
        assert len(link) == 1                                # the row, not also its error text
        r = link[0]
        assert r["code"] == "LINK_INVALID_GOAL" and r["source"] in ("link_refusals", "stats.link_refusals")
        assert r["pair"] == ["cutter_holder", "stone"] and r["depth_mm"] == 3.5 and r["clearance_mm"] == 5.0
        assert r["step"] == 3 and r["setup"] == 2 and r["tried"][0]["label"] == "spin +30"
    txt = X.summary(X.load(f))
    assert "LINK_INVALID_GOAL" in txt and "pair cutter_holder|stone" in txt and "depth_mm 3.500" in txt


def test_older_result_without_rows_is_typed_from_the_error_text(tmp_path):
    _, f = _saved(tmp_path)
    with np.load(str(f), allow_pickle=False) as a:
        arrays = {k: a[k] for k in a.files}
    h = json.loads(bytes(arrays["header"]).decode("utf-8"))
    del h["link_refusals"]                                   # as a file written before 2026-12-02
    h.pop("stats", None)          # such a file has no whole stats either (result.py writes them from 2026-12-05 on)
    arrays["header"] = np.frombuffer(json.dumps(h).encode("utf-8"), np.uint8)
    old = tmp_path / "old.lcr.npz"
    np.savez_compressed(str(old), **arrays)
    got = result.load(old).expansion
    assert "link_refusals" not in got.stats
    link = [r for r in R.from_any(old) if r["code"].startswith("LINK_")]
    assert len(link) == 1 and link[0]["code"] == "LINK_INVALID_GOAL" and link[0]["source"] == "errors"
    assert link[0]["step"] == 3 and link[0]["setup"] == 2 and link[0]["pair"] is None
