# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam-plan M3 over an in-memory MCP client: the WRITE tier (numbered station files, expected key, undo) and the POST
tier (post_write: exact sha256 and plan key, posted/ only, the studio's post gate, tier off = not listed). These are the
post safety tests the owner reviews before LITHOCAM_MCP_POST_ENABLE=1 is set."""
import hashlib
import json
import shutil

import pytest

pytest.importorskip("mcp.server.fastmcp")
np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam.mcp.plan import build_app, post_enabled  # noqa: E402
from lithocam.mcp.plan import writetools  # noqa: E402

from test_mcp_plan import call, drive, ws as _shared_ws  # noqa: E402,F401

ON = {"LITHOCAM_MCP_POST_ENABLE": "1"}
WRITE_TOOLS = {"station_set", "station_reopen"}


@pytest.fixture()
def wsw(_shared_ws, tmp_path):
    """A private copy of the shared fixture workspace: writes and posts here touch nothing else."""
    for n in ("dome.stl", "good.lcs.json", "far.lcs.json"):
        shutil.copy(_shared_ws / n, tmp_path / n)
    return tmp_path


def _files(root):
    return {str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*") if p.is_file()
            and "mcp_audit" not in p.parts}


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


async def _key(c):
    err, env, _ = await call(c, "station_summary")
    assert not err
    return env["station_key"]


def _audit(app):
    return [json.loads(x) for x in app.audit.path.read_text(encoding="utf-8").splitlines()]


# ---------------------------------------------------------------- tiers: a tool outside them is not listed
def test_write_and_post_tools_are_listed_only_in_their_tiers(wsw):
    def tools(**kw):
        out = {}

        async def go(c):
            out["n"] = {t.name for t in (await c.list_tools()).tools}
        drive(build_app(wsw, **kw), go)
        return out["n"]

    base = tools()
    assert not base & (WRITE_TOOLS | {"post_write"}) and "station_versions" in base          # versions are READ
    assert tools(read_only=True) & {"station_versions"} and not tools(read_only=True) & WRITE_TOOLS
    assert tools(allow_write=True) >= WRITE_TOOLS and "post_write" not in tools(allow_write=True)
    # --allow-post alone is not enough: the environment opt-in is the second key
    assert "post_write" not in tools(allow_post=True, env={})
    assert "post_write" not in tools(allow_post=True, env={"LITHOCAM_MCP_POST_ENABLE": "0"})
    assert "post_write" not in tools(allow_post=False, env=ON)
    assert "post_write" in tools(allow_post=True, env=ON)
    assert not post_enabled(True, {}) and post_enabled(True, ON) and not post_enabled(False, ON)
    with pytest.raises(ValueError):
        build_app(wsw, read_only=True, allow_write=True)
    with pytest.raises(ValueError):
        build_app(wsw, read_only=True, allow_post=True, env=ON)


def test_calling_a_tool_of_an_off_tier_is_refused(wsw):
    app = build_app(wsw)

    async def go(c):
        for name, args in (("station_set", {"expected_station_key": "x", "changes": {"material": "granite"}}),
                           ("station_reopen", {"version": 1, "expected_station_key": "x"}),
                           ("post_write", {"program": "Main", "collisions": False, "sha256": "0" * 64, "plan_key": "x"})):
            r = await c.call_tool(name, args)
            assert r.isError and name in r.content[0].text
        assert _files(wsw) == {"dome.stl", "good.lcs.json", "far.lcs.json"}

    drive(app, go)


# ---------------------------------------------------------------- WRITE
def test_station_set_numbers_versions_never_overwrites_and_undo_reopens(wsw):
    app = build_app(wsw, allow_write=True)

    async def go(c):
        await call(c, "session_open", path="good.lcs.json")
        k0 = await _key(c)
        err, env, _ = await call(c, "station_set", expected_station_key=k0,
                                 changes={"work_frame": {"xyz_m": [0.56, 0.15, 0.05], "rpy_deg": [0, 0, 0]}})
        assert not err and env["data"]["version"] == 1 and env["data"]["file"] == "station_v001.lcs.json"
        k1 = env["station_key"]
        assert k1 != k0 and env["data"]["previous_station_key"] == k0 and env["data"]["station_key_after"] == k1
        assert env["data"]["station"]["work_frame"]["xyz_m"] == [0.56, 0.15, 0.05]
        v1 = _sha(wsw / "station_v001.lcs.json")
        assert (wsw / "good.lcs.json").read_text() == (wsw / "good.lcs.json").read_text()
        err, env, _ = await call(c, "station_set", expected_station_key=k1, changes={"close_rounds": 3, "material": "marble"})
        assert not err and env["data"]["version"] == 2 and env["data"]["changed"] == ["material", "close_rounds"]
        assert _sha(wsw / "station_v001.lcs.json") == v1                       # v001 is untouched
        # a file already at the next number is never written over: the number after the highest is used
        (wsw / "station_v003.lcs.json").write_text("{}", encoding="utf-8")
        k2 = env["station_key"]
        err, env, _ = await call(c, "station_set", expected_station_key=k2, changes={"close_rounds": None})
        assert not err and env["data"]["version"] == 4
        assert (wsw / "station_v003.lcs.json").read_text() == "{}"
        # versions are listed with their keys; the open one is marked
        err, env, _ = await call(c, "station_versions")
        vs = {v["version"]: v for v in env["data"]["versions"]}
        assert sorted(vs) == [1, 2, 3, 4] and vs[1]["station_key"] == k1 and vs[2]["station_key"] == k2
        assert vs[4]["open"] is True and not vs[1]["open"] and vs[3]["station_key"] not in (k1, k2)
        # undo: reopen v001 (needs the current key), then write: numbered after the highest, not over v002
        k4 = env["station_key"]
        err, env, _ = await call(c, "station_reopen", version=1, expected_station_key=k4)
        assert not err and env["data"]["station"]["work_frame"]["xyz_m"] == [0.56, 0.15, 0.05]
        assert env["station_key"] == k1 and env["data"]["station"]["material"].count("granite") == 1
        v2 = _sha(wsw / "station_v002.lcs.json")
        err, env, _ = await call(c, "station_set", expected_station_key=k1, changes={"close_rounds": 1})
        assert not err and env["data"]["version"] == 5 and _sha(wsw / "station_v002.lcs.json") == v2
        err, env, _ = await call(c, "station_reopen", version=9, expected_station_key=env["station_key"])
        assert err and env["code"] == "NO_VERSION" and "1, 2, 3, 4, 5" in env["error"]["message"]

    drive(app, go)
    recs = [r for r in _audit(app) if r["event"] == "call" and r["tool"] == "station_set"]
    assert [r["recorded"]["version"] for r in recs if r["code"] == "OK"] == [1, 2, 4, 5]
    assert all("expected_station_key" in r["recorded"] for r in recs)


def test_station_set_fails_closed_and_writes_nothing_when_refused(wsw):
    app = build_app(wsw, allow_write=True)
    before = _files(wsw)

    async def go(c):
        await call(c, "session_open", path="good.lcs.json")
        k = await _key(c)
        ok_changes = {"close_rounds": 2}
        cases = [
            ({"expected_station_key": "stale", "changes": ok_changes}, "STATION_KEY_MISMATCH"),
            ({"expected_station_key": "", "changes": ok_changes}, "STATION_KEY_MISMATCH"),
            ({"expected_station_key": k, "changes": {}}, "BAD_CHANGES"),
            ({"expected_station_key": k, "changes": {"part_path": "..\\x.stl"}}, "BAD_FIELD"),      # no path field is settable
            ({"expected_station_key": k, "changes": {"robot": "kr120"}}, "BAD_FIELD"),
            ({"expected_station_key": k, "changes": {"work_frame": {"xyz_m": [0, 0, 0]}}}, "BAD_VALUE"),   # no silent rpy
            ({"expected_station_key": k, "changes": {"close_rounds": True}}, "BAD_VALUE"),
            ({"expected_station_key": k, "changes": {"close_rounds": -1}}, "BAD_VALUE"),
            ({"expected_station_key": k, "changes": {"stock_mm": {"xmin": 1, "xmax": 0, "ymin": 0, "ymax": 1, "zmin": 0,
                                                                   "zmax": 1}}}, "API_REFUSED"),
            ({"expected_station_key": k, "changes": {"material": "no_such_stone"}}, "API_REFUSED"),
            ({"expected_station_key": k, "changes": {"machine_until": "Nope"}}, "BAD_VALUE"),
            ({"expected_station_key": k, "changes": {"turntable": {"diameter_m": 0.8}}}, "BAD_VALUE"),   # no default height
            ({"expected_station_key": k, "changes": {"cable_allowance": {"wrist": "much"}}}, "API_REFUSED"),
            # one bad field refuses the whole call: the good one is not written either
            ({"expected_station_key": k, "changes": {"close_rounds": 2, "material": "no_such_stone"}}, "API_REFUSED"),
        ]
        for args, code in cases:
            err, env, _ = await call(c, "station_set", **args)
            assert err and env["code"] == code, (args, env)
        assert await _key(c) == k
        err, env, _ = await call(c, "station_set", expected_station_key=k, changes=ok_changes)      # and it still works
        assert not err

    drive(app, go)
    assert _files(wsw) - before == {"station_v001.lcs.json"}


def test_station_reopen_checks_key_and_paths(wsw):
    app = build_app(wsw, allow_write=True)

    async def go(c):
        await call(c, "session_open", path="good.lcs.json")
        k = await _key(c)
        await call(c, "station_set", expected_station_key=k, changes={"close_rounds": 1})
        k1 = await _key(c)
        err, env, _ = await call(c, "station_reopen", version=1, expected_station_key=k)           # the old key
        assert err and env["code"] == "STATION_KEY_MISMATCH"
        d = json.loads((wsw / "station_v001.lcs.json").read_text(encoding="utf-8"))
        d["part_path"] = "../elsewhere/dome.stl"                                                    # a version edited by hand
        (wsw / "station_v001.lcs.json").write_text(json.dumps(d), encoding="utf-8")
        err, env, _ = await call(c, "station_reopen", version=1, expected_station_key=k1)
        assert err and env["code"] == "PATH_REFUSED"

    drive(app, go)


# ---------------------------------------------------------------- POST
async def _preview(c, allow=None, collisions=False, program="Main"):
    args = {"program": program, "collisions": collisions}
    if allow is not None:
        args["allow_no_collisions"] = allow
    return await call(c, "post_preview", **args)


def test_allow_no_collisions_defaults_to_false_and_is_recorded(wsw):
    app = build_app(wsw)

    async def go(c):
        await call(c, "session_open", path="good.lcs.json")
        err, env, _ = await _preview(c)                                  # the default: a plan without collision checks is refused
        assert err and env["code"] != "OK" and "collision" in env["error"]["message"].lower()
        err, env, text = await _preview(c, allow=True)
        assert not err and env["data"]["allow_no_collisions"] is True
        assert "collision" in env["data"]["text"].lower()                  # the post writes the choice into the program header
        err, env, _ = await _preview(c, allow=False)
        assert err and env["code"] != "OK"

    drive(app, go)
    calls = [r for r in _audit(app) if r["event"] == "call" and r["tool"] == "post_preview"]
    assert [(r["recorded"]["allow_no_collisions"] if "allow_no_collisions" in r["recorded"] else False, r["code"] == "OK")
            for r in calls] == [(False, False), (True, True), (False, False)]
    assert calls[1]["recorded"]["sha256"] and calls[1]["recorded"]["plan_key"]


def test_post_write_writes_the_previewed_text_only_into_posted(wsw):
    app = build_app(wsw, allow_post=True, env=ON)
    before = _files(wsw)

    async def go(c):
        await call(c, "session_open", path="good.lcs.json")
        err, pv, _ = await _preview(c, allow=True)
        assert not err
        d = pv["data"]
        err, env, _ = await call(c, "post_write", program="Main", collisions=False, sha256=d["sha256"], plan_key=d["plan_key"])
        assert not err and env["ok"] and env["data"]["written_to_disk"] is True and env["data"]["sha256"] == d["sha256"]
        f = wsw / env["data"]["file"]
        assert env["data"]["file"].startswith("posted/") and f.is_file()
        assert hashlib.sha256(f.read_text(encoding="utf-8").encode("utf-8")).hexdigest() == d["sha256"]
        assert env["data"]["allow_no_collisions"] is True                  # the preview's recorded choice, not a new one
        # the same post again: a new folder is never made over the old one
        err, env2, _ = await call(c, "post_write", program="Main", collisions=False, sha256=d["sha256"], plan_key=d["plan_key"])
        assert err and env2["code"] == "OUT_EXISTS"
        return env["data"]["file"]

    rel = drive(app, go)
    new = _files(wsw) - before
    assert new and all(n.startswith("posted/") for n in new) and rel in new          # nothing outside posted/
    rec = [r for r in _audit(app) if r["event"] == "call" and r["tool"] == "post_write" and r["code"] == "OK"][0]
    assert len(rec["recorded"]["sha256"]) == 64 and rec["recorded"]["plan_key"] and rec["recorded"]["written_to_disk"]
    assert rec["recorded"]["file"] == rel and "recorded" in rec


def test_post_write_refusals(wsw, monkeypatch):
    app = build_app(wsw, allow_write=True, allow_post=True, env=ON)
    before = _files(wsw)

    async def go(c):
        await call(c, "session_open", path="good.lcs.json")
        w = lambda **kw: call(c, "post_write", program="Main", collisions=False, **kw)           # noqa: E731
        err, env, _ = await w(sha256="0" * 64, plan_key="x")                     # nothing planned, nothing previewed
        assert err and env["code"] == "STALE_PLAN_KEY"
        err, pv, _ = await _preview(c, allow=True)
        d = pv["data"]
        # a sha256 that no preview returned (a made-up or altered one)
        err, env, _ = await w(sha256="f" * 64, plan_key=d["plan_key"])
        assert err and env["code"] == "SHA_NOT_PREVIEWED"
        err, env, _ = await w(sha256=d["sha256"][:-1] + ("0" if d["sha256"][-1] != "0" else "1"), plan_key=d["plan_key"])
        assert err and env["code"] == "SHA_NOT_PREVIEWED"
        # a plan key that is not the current plan's
        err, env, _ = await w(sha256=d["sha256"], plan_key="deadbeef")
        assert err and env["code"] == "STALE_PLAN_KEY"
        # a preview for another dialect or collisions choice does not authorise this post
        err, env, _ = await call(c, "post_write", program="Main", collisions=True, sha256=d["sha256"], plan_key=d["plan_key"])
        assert err and env["code"] == "STALE_PLAN_KEY"
        err, env, _ = await call(c, "post_write", program="Main", collisions=False, dialect="cl", sha256=d["sha256"],
                                 plan_key=d["plan_key"])
        assert err and env["code"] == "SHA_NOT_PREVIEWED"
        # the text made now differs from the previewed one
        real = writetools._post_text
        monkeypatch.setattr(writetools, "_post_text", lambda *a, **k: real(*a, **k) + "\n; changed")
        err, env, _ = await w(sha256=d["sha256"], plan_key=d["plan_key"])
        assert err and env["code"] == "SHA_MISMATCH"
        monkeypatch.setattr(writetools, "_post_text", real)
        # an INSPECT plan is never posted, even with a previewed sha256 and the key of the earlier PROVE plan
        err, env, _ = await call(c, "plan_run", program="Main", mode="inspect", collisions=False)
        err, env, _ = await w(sha256=d["sha256"], plan_key=d["plan_key"])
        assert err and env["code"] == "POST_REFUSED_INSPECT_MODE"
        # a stale plan key: the station changed after the preview
        err, pv, _ = await _preview(c, allow=True)
        d = pv["data"]
        err, env, _ = await call(c, "station_set", expected_station_key=pv["station_key"], changes={"close_rounds": 1})
        assert not err
        err, env, _ = await w(sha256=d["sha256"], plan_key=d["plan_key"])
        assert err and env["code"] == "STALE_PLAN_KEY"
        # the post gate is not bypassed: without the cable allowance nothing posts, preview or write
        err, env, _ = await call(c, "station_set", expected_station_key=env["station_key"], changes={"cable_allowance": None})
        assert not err
        err, pv, _ = await _preview(c, allow=True)
        assert err and "cable" in pv["error"]["message"].lower()
        err, env, _ = await w(sha256=d["sha256"], plan_key=d["plan_key"])
        assert err and env["code"] != "OK"

    drive(app, go)
    assert not [n for n in _files(wsw) - before if n.startswith("posted")]       # not one refusal wrote a program


def test_post_write_refuses_a_text_the_post_gate_changed_after_the_preview(wsw, monkeypatch):
    """The SHA-256 lock itself: the studio's post now makes a different text, and its last_post holds that same text (as a
    real post would), so only the sha256 of the preview stands between the change and the file."""
    import types
    from lithocam.studio import api as A
    app = build_app(wsw, allow_post=True, env=ON)
    before = _files(wsw)
    real = A.Session.post

    def changed_post(self, *a, **k):
        text = real(self, *a, **k) + "\n; changed after the preview"
        lp = self.last_post
        files = list(lp.files)
        files[0] = files[0] + "\n; changed after the preview"
        self.last_post = types.SimpleNamespace(**{**{n: getattr(lp, n) for n in dir(lp) if not n.startswith("_")},
                                                  "text": text, "files": files})
        return text

    async def go(c):
        await call(c, "session_open", path="good.lcs.json")
        err, pv, _ = await _preview(c, allow=True)
        assert not err
        d = pv["data"]
        monkeypatch.setattr(A.Session, "post", changed_post)
        err, env, _ = await call(c, "post_write", program="Main", collisions=False, sha256=d["sha256"], plan_key=d["plan_key"])
        assert err and env["code"] == "SHA_MISMATCH", env
        monkeypatch.setattr(A.Session, "post", real)
        # the lock refused only the changed text: the previewed one still posts
        err, env, _ = await call(c, "post_write", program="Main", collisions=False, sha256=d["sha256"], plan_key=d["plan_key"])
        assert not err and env["data"]["sha256"] == d["sha256"]
        return env["data"]["files"]

    files = drive(app, go)
    new = _files(wsw) - before
    assert new == set(files)                                                    # only the previewed text was written
    assert all("changed after the preview" not in (wsw / f).read_text(encoding="utf-8") for f in files)


def test_post_write_refuses_a_preview_made_before_station_reopen(wsw):
    """station_reopen makes every earlier preview invalid: the same station planned again gives the same plan key and
    text, and still the old sha256 is refused until it is previewed again."""
    app = build_app(wsw, allow_write=True, allow_post=True, env=ON)
    before = _files(wsw)

    async def go(c):
        await call(c, "session_open", path="good.lcs.json")
        err, env, _ = await call(c, "station_set", expected_station_key=await _key(c), changes={"close_rounds": 1})
        assert not err and env["data"]["version"] == 1
        k1 = env["station_key"]
        err, pv, _ = await _preview(c, allow=True)
        assert not err
        d = pv["data"]
        err, env, _ = await call(c, "station_reopen", version=1, expected_station_key=k1)          # the same version
        assert not err and env["station_key"] == k1
        err, env, _ = await call(c, "plan_run", program="Main", mode="prove", collisions=False)
        assert env["data"]["plan_key"] == d["plan_key"]                     # same plan, so only the cleared preview refuses
        err, env, _ = await call(c, "post_write", program="Main", collisions=False, sha256=d["sha256"], plan_key=d["plan_key"])
        assert err and env["code"] == "SHA_NOT_PREVIEWED", env
        err, pv2, _ = await _preview(c, allow=True)
        assert not err and pv2["data"]["sha256"] == d["sha256"]
        err, env, _ = await call(c, "post_write", program="Main", collisions=False, sha256=d["sha256"], plan_key=d["plan_key"])
        assert not err                                                      # previewed again: it posts

    drive(app, go)
    assert len([n for n in _files(wsw) - before if n.startswith("posted/")]) >= 1


def test_post_gate_refuses_an_unreachable_plan_and_post_write_cannot_override(wsw):
    app = build_app(wsw, allow_post=True, env=ON)

    async def go(c):
        await call(c, "session_open", path="far.lcs.json")
        err, pv, _ = await _preview(c, allow=True)
        assert err and pv["code"] != "OK" and "text" not in pv.get("data", {})
        # post_write has no override argument at all
        err, env, _ = await call(c, "post_write", program="Main", collisions=False, sha256="a" * 64, plan_key="k",
                                 allow_unreachable=True)
        assert err                                                              # unknown argument: refused by the schema

    drive(app, go)
    assert not (wsw / "posted").exists()
