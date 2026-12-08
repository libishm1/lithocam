# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cells without an enclosure plan exactly as before the enclosure and cone build (studio.enclosure, 2026-12-06): the
studio dome with collision checks, a relief and a wire station. The digests (segments, records, errors, issues) were
taken from the tool-upright head 9548290 (private/enclosure_scratch/digest.py, base copy) and the branch gave the
same three. A later change that plans these cells differently must take them again with its own proof. 2026-12-07:
the merge of dev/tool-upright 3bbfa6c (the post validator, round 5) plans the relief and the dome differently (its
swept pass writes each non-cutting motion's result on the record); the digests were taken again from a 3bbfa6c copy
(the same digest.py) and the merge 5caa0c2 and the fix round after it gave the same three. Then dev/tool-upright
18f88cd (one arm configuration per program) plans the dome differently again: its dome digest from an 18f88cd copy
(8 errors there too), which the merge of 18f88cd gives. 2026-12-07 (rc/0.1.0a3): taken again after a diff of the
plans of 1069e45 (whose src gives the old three) and of the rc head. Segments (joints, reached, feed) and errors are
the same in all three; each other difference has its rule: the tool record names what it mounts (56ad93e, one
mounted-payload rule: wire, spindle) and its cutter (d84e8e6); the swept key holds the TCP and the cutter (f3016bb:
every swept key of the dome changed, no swept result); the cutting-run twist warning is a typed issue (8fa88df: 1 on
the relief, 2 on the dome); the test fixture enters the body clearance (75492a6, C5), so the relief's "No body
clearance is set" warning comment and issue are gone. 2026-12-07 (ed8e1e8, dev/wrist-branch: 4b721e0, 9f3a444,
dc797c5): dome digest retaken after a diff against 6af063a (whose src gives the old dome digest with 8 errors:
rough_plane flipped axis 5 from -90 to +90 deg with a 217 deg unwind). start_branch now keeps HOME's configuration
(axis 5 = -90 deg) through rough_plane and raster (6 errors, same cut counts 3495 / 4084 / 3989, 0 unreachable); wire
and relief are unchanged. The second
half: an empty enclosure and tool_direction plan the same as none. Needs tesseract-robotics for the dome; about
2 min."""
import copy
import hashlib
import json
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam.studio import api, cam, link_limits as LL, program  # noqa: E402
from cable_example import example_cable  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BASE = {"wire": "d9d303c303541bb9c3223d1db303b66a5349a09a",
        "relief": "8078999c2108a54400eff8d3c744b3b5466beb2e",
        # dome: 93a5ece... since the ladder fix (task 130, rc 39e85cb). Checked on 2026-12-08 against 5cce302 (digest
        # 289f576...): the segments, the records and the errors hash the same; only the TEXT of one PROGRAM_CONFIGURATION
        # warning changed (the reason the alternative arm configuration was rejected now names the first early-abort
        # reason, not the full re-plan's). Same 18 issues, same codes.
        "dome": "cfdcb7efbed9db314708d1f8201255b9dc98c134"}
# Signed zeros: _canon adds 0.0 so -0.0 and 0.0 hash the same (the dome records differed between Windows and Linux only by the
# sign of zeros). Pins recomputed on 2026-12-08 on Windows AND Linux (WSL), identical on both: wire unchanged, relief was
# a7c38491b5... (with -0.0 kept), dome was 93a5ece298... (with the same -0.0 effect).


def _canon(v):
    if isinstance(v, dict):
        return {str(k): _canon(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)) or (isinstance(v, np.ndarray) and v.dtype != object):
        a = np.asarray(v)
        if a.dtype.kind in "fiub" and a.size:
            return (np.round(a.astype(float), 9) + 0.0).tolist()      # + 0.0: a signed zero (-0.0) is the same number
        return [_canon(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return round(float(v), 9) + 0.0      # the sign of a zero depends on the platform's maths library (2026-12-08)
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    return v if isinstance(v, (str, int, bool, type(None))) else str(v)


def digest(ex) -> str:
    h = hashlib.sha1()
    for s in ex.segments:
        h.update(np.round(np.asarray(s.q, float), 9).tobytes())
        h.update(np.asarray(s.ok, bool).tobytes())
        h.update(np.asarray(s.feed, bool).tobytes())
    for r in ex.records:
        h.update(json.dumps([r.kind, _canon(r.data)], sort_keys=True).encode())
    h.update(json.dumps(list(ex.errors)).encode())
    h.update(json.dumps([[i.code, i.severity, i.step, i.message] for i in ex.issues]).encode())
    return h.hexdigest()


def _dome(extra=None):
    n, size, hh = 30, 120.0, 25.0
    xs = np.linspace(-size / 2, size / 2, n + 1)
    Z = lambda x, y: hh * max(0.0, 1 - (x * x + y * y) / (size / 2) ** 2) + 5.0   # noqa: E731
    tris = []
    for i in range(n):
        for j in range(n):
            a, b = (xs[i], xs[j], Z(xs[i], xs[j])), (xs[i + 1], xs[j], Z(xs[i + 1], xs[j]))
            c, d = (xs[i + 1], xs[j + 1], Z(xs[i + 1], xs[j + 1])), (xs[i], xs[j + 1], Z(xs[i], xs[j + 1]))
            tris += [(a, b, c), (a, c, d)]
    tris = np.array(tris)
    s = api.Session("ur10e")
    s.part = (tris, cam.trimesh(tris))
    b = cam.stock_box(tris, 5.0)
    s.set_stock(b["xmin"], b["xmax"], b["ymin"], b["ymax"], 0.0, b["zmax"])
    LL.set_example_link_data(s.station)
    for k, v in (extra or {}).items():
        setattr(s.station, k, copy.deepcopy(v))
    tools = s._tool_map()
    ball = next(t for t in tools.values() if t.kind == lc.ToolKind.BallEndMill and 4 <= t.diameter <= 12)
    home = [math.degrees(v) for v in program.HOME["ur10e"]]
    p = s.program("Main")
    p.add("set_tool", tool="W7")
    p.add("movej", joints=home)
    p.add("rough_plane", tool="W2", stepdown=8.0, stepover=4.0, allowance=1.0, feed=600.0)
    p.add("raster", tool="W7", stepover=2.0, feed=600.0)
    p.add("surfacing5", tool=ball.id, stepover=4.0, feed=600.0)
    p.add("movej", joints=home)
    return s.simulate("Main", collisions=True, q0=program.HOME["ur10e"]).expansion


def _relief(extra=None):
    s = api.Session.open(ROOT / "examples" / "studio" / "temple_relief_kr120.lcs.json")
    example_cable(s)
    for k, v in (extra or {}).items():
        setattr(s.station, k, copy.deepcopy(v))
    s.load_part(s.station.part_path, keep_stock=True, stride=16)
    p = s.program("Relief")
    keep = [i for i, x in enumerate(p.list()) if x["kind"] in ("set_tool", "movej", "rough_plane")]
    for i in reversed(range(len(p.list()))):
        if i not in keep:
            p.remove(i)
    for i, x in enumerate(p.list()):
        if x["kind"] == "rough_plane":
            p.set(i, stepover=60.0)
    return s.simulate("Relief").expansion


def _wire(tmp, extra=None):
    rs = [{"p0": [float(x), -90.0, 60.0], "p1": [float(x), 90.0, 60.0], "normal": [0.0, 0.0, 1.0]}
          for x in range(-120, 121, 20)]
    path = Path(tmp) / "cut.json"
    path.write_text(json.dumps({"faces": [{"index": 0, "label": "wire", "rulings": rs}], "rules": {}, "scale": 1.0}))
    stock = {"xmin": -100.0, "xmax": 100.0, "ymin": -50.0, "ymax": 50.0, "zmin": 0.0, "zmax": 100.0}
    st = program.Station(robot="ur10e", work_xyz=[0.6, -0.2, -0.1], stock=stock, ruled_path=str(path),
                         material="marble", **copy.deepcopy(extra or {}),
                         programs=[program.Program("Wire", [program.Step("wire_ruled", {"faces": "all",
                                                                                         "feed": 120.0})])])
    return program.expand(st, program.load_robot("ur10e"), st.programs[0], {})


EMPTY = {"enclosure": {}, "tool_direction": {}}


def test_wire_and_relief_cells_plan_as_before(tmp_path):
    assert digest(_wire(tmp_path)) == BASE["wire"]
    assert digest(_wire(tmp_path, EMPTY)) == BASE["wire"]
    assert digest(_relief()) == BASE["relief"]
    assert digest(_relief(EMPTY)) == BASE["relief"]


def test_the_dome_with_collisions_plans_as_before():
    pytest.importorskip("tesseract_robotics")
    assert digest(_dome()) == BASE["dome"]
    assert digest(_dome(EMPTY)) == BASE["dome"]
