# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Controller profile (H1, 2026-11-16): suggestions from data, the state machine, the lock, header lines, the dry run
package, import and export, and the profile driving the split of KRL and RAPID programs."""
import json
import re
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import controller, post  # noqa: E402
from lithocam.studio import api, dryrun, program  # noqa: E402

from test_post_gate import _dome_session  # noqa: E402

VENDOR = Path(post.__file__).parent / "posts_compat" / "vendor"


def _short_records(session, n=40):
    return dryrun.records(session.station, session.robot, n)


# ---------------------------------------------------------------- suggestions are data with a source
def test_every_suggestion_names_its_vendored_file_and_matches_it():
    t = controller.table()
    rows = dict(t["robots"])
    rows.update({"generation " + g: row for g, row in t["kuka_generations"].items()})
    seen = 0
    for robot, row in rows.items():
        if row.get("generations"):          # a KUKA robot row holds no limits: they belong to the generation
            assert "max_lines" not in row, robot           # (the test default KR C4 is set by conftest)
            continue
        if row["max_lines"] is None:
            assert not row["source"], robot
            continue
        text = (VENDOR / row["source_file"]).read_text(encoding="utf-8", errors="replace").splitlines()
        m = re.search(r"line (\d+)", row["source"])
        assert m and row["source_file"] in row["source"], robot
        line = text[int(m.group(1)) - 1]
        assert row["source_symbol"] in line and re.search(r"=\s*{}\b".format(row["max_lines"]), line), (robot, line)
        seen += 1
    assert seen == 3 and t["confidence_label"].startswith("suggested, from the open post")    # KR C4, KR C2, IRB 6700


def test_default_profile_carries_source_and_label_and_no_suggestion_says_so():
    p = controller.default_profile("kr120", "krl")
    assert (p["max_lines"], p["state"]) == (1400, "suggested")
    assert "KUKA_KRC4.py" in p["suggestion_source"]
    assert controller.confidence(p) == "suggested, from the open post for this controller family, not verified on a controller"
    ur = controller.default_profile("ur10e", "urscript")
    assert ur["max_lines"] is None and controller.confidence(ur) == "no suggestion: set for your controller"
    assert not controller.uses_limits("urscript")
    unknown = controller.default_profile("not_a_robot", "krl")        # a KRL robot not in the table: no generation yet
    assert unknown["max_lines"] is None and controller.confidence(unknown) == "controller generation not chosen"
    unknown5 = controller.default_profile("not_a_robot", "krl", "KR C5")
    assert unknown5["max_lines"] is None and controller.confidence(unknown5) == controller.NO_SUGGESTION


# ---------------------------------------------------------------- state transitions and the lock
def test_editing_is_locked_without_the_flag_and_records_the_change():
    s = api.Session("kr120")
    assert s.controller["state"] == "suggested" and s.station.controller is None
    with pytest.raises(api.ApiError, match="allow_change_limits"):
        s.set_controller(max_lines=900)
    assert s.controller["max_lines"] == 1400 and s.controller["state"] == "suggested"
    p = s.set_controller(max_lines=900, allow_change_limits=True, change_note="from the cell manual")
    assert (p["state"], p["max_lines"]) == ("edited", 900)
    h = p["history"][-1]
    assert (h["field"], h["old"], h["new"], h["note"], h["kind"]) == ("max_lines", 1400, 900, "from the cell manual",
                                                                     "edit")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", h["date"])
    n = len(s.controller["history"])
    s.set_controller(max_lines=900, allow_change_limits=True)          # the same value is not an edit
    assert len(s.controller["history"]) == n
    with pytest.raises(api.ApiError, match="at least 20"):
        s.set_controller(max_lines=5, allow_change_limits=True)
    with pytest.raises(api.ApiError, match=r"\{k\}"):
        s.set_controller(module_naming="part", allow_change_limits=True)
    with pytest.raises(api.ApiError, match="valid routine or module name"):
        s.set_controller(module_naming="1{k}", allow_change_limits=True)


def test_restore_returns_to_the_suggestion_and_keeps_the_history():
    s = api.Session("irb6700")
    s.set_controller(max_lines=1000, max_bytes=60000, allow_change_limits=True)
    p = s.restore_controller()
    assert (p["state"], p["max_lines"], p["max_bytes"]) == ("suggested", 5000, None)
    assert p["history"][-1]["kind"] == "restore" and len(p["history"]) >= 3


def test_state_follows_a_dry_run_and_returns_to_edited_on_a_change():
    s = api.Session("kr120")
    with pytest.raises(api.ApiError, match="no dry run package"):
        s.record_dry_run("loaded and ran", "OfficeLite")
    s.set_controller(max_lines=250, allow_change_limits=True)
    s.dry_run()
    with pytest.raises(api.ApiError, match="where"):
        s.record_dry_run("loaded and ran", "  ")
    p = s.record_dry_run("refused", "OfficeLite", module=2, note="module 2 too long")
    assert p["state"] == "edited" and p["history"][-1]["outcome" if False else "new"] == "refused at module 2"
    p = s.record_dry_run("loaded and ran", "KUKA OfficeLite", note="all parts ran")
    assert p["state"] == "dry-run passed"
    assert p["dry_run"]["where"] == "KUKA OfficeLite" and p["dry_run"]["program"] == "DRY_RUN_kr120_KRC4"
    assert p["dry_run"]["signature"] == controller.signature(p)
    p = s.set_controller(max_lines=260, allow_change_limits=True)
    assert p["state"] == "edited" and p["dry_run"] is None
    assert any(h["kind"] == "dry-run cleared" for h in p["history"])
    with pytest.raises(api.ApiError, match="changed after the dry run package"):
        s.record_dry_run("loaded and ran", "OfficeLite")


def test_a_pass_on_the_untouched_suggestion_is_a_pass():
    s = api.Session("kr120")
    s.dry_run()
    p = s.record_dry_run("loaded and ran", "controller KRC4")
    assert p["state"] == "dry-run passed" and p["max_lines"] == 1400


def test_the_profile_is_saved_in_the_station_file(tmp_path):
    s = api.Session("kr120")
    s.set_controller(max_lines=700, note="shop limit", allow_change_limits=True)
    f = tmp_path / "st.lcs.json"
    s.save(f)
    t = api.Session.open(f)
    assert t.controller["max_lines"] == 700 and t.controller["state"] == "edited" and t.controller["note"] == "shop limit"
    assert "controller" in api.station_schema()["properties"]


# ---------------------------------------------------------------- the profile drives the split
def test_a_profile_changes_the_split_and_the_names():
    s = api.Session("kr120")
    recs = _short_records(s, 400)
    a = program.write_checked(s.station, s.robot, recs, "krl", production=False)
    assert len(a.files) == 1                                   # about 410 lines, under the suggested 1400
    s.set_controller(max_lines=150, module_naming="{name}_part{k}", allow_change_limits=True)
    b = program.write_checked(s.station, s.robot, recs, "krl", production=False)
    assert len(b.files) >= 4 and all(f.count("\n") <= 150 for f in b.files)
    assert "DRY_RUN_kr120_KRC4_part1()" in b.files[0] and "DRY_RUN_kr120_KRC4_part1" in b.files[1].splitlines()[1]
    calls = re.findall(r"^\s+(DRY_RUN_kr120_KRC4_part\d+)\(\)", b.files[0], re.M)
    assert calls == ["DRY_RUN_kr120_KRC4_part{}".format(k) for k in range(1, len(b.files))]
    assert "Cartesian targets: PASS" in " ".join(b.readback)
    s.set_controller(max_lines=0, allow_change_limits=True)    # no limit set: one file again
    assert len(program.write_checked(s.station, s.robot, recs, "krl", production=False,
                                     ).files) == 1


def test_max_bytes_splits_and_is_checked():
    s = api.Session("kr120")
    recs = _short_records(s, 400)
    s.set_controller(max_bytes=6000, allow_change_limits=True)
    d = program.write_checked(s.station, s.robot, recs, "krl", production=False)
    assert len(d.files) >= 3 and all(len(f.encode()) <= 6000 for f in d.files)
    with pytest.raises(ValueError, match="no point where the robot stands still"):
        post.write_files(recs, "krl", max_lines=0, max_bytes=400)


def test_the_rapid_module_naming_and_limits_follow_the_profile():
    s = api.Session("irb6700")
    s.set_controller(max_lines=120, module_naming="PART_{k}_{name}", allow_change_limits=True)
    d = program.write_checked(s.station, s.robot, _short_records(s, 300), "rapid", production=False)
    assert len(d.files) >= 3 and all(f.count("\n") <= 120 for f in d.files)
    assert "MODULE PART_1_DRY_RUN_irb6700" in d.files[1] and "PART_2_DRY_RUN_irb6700;" in d.files[0]


# ---------------------------------------------------------------- header lines and the acknowledgement
def _post_head(s, **opt):
    d = program.write_checked(s.station, s.robot, _short_records(s, 20), "krl", **opt)
    return d, "\n".join(d.files)


def test_header_says_suggested_default_not_verified():
    s = api.Session("kr120")
    d, text = _post_head(s)
    assert "controller limits: suggested default, not verified on this controller" in text
    assert d.controller and "KUKA_KRC4.py" in " ".join(d.controller)
    assert d.controller[0].startswith("controller generation KR C4: stated by the robot kr120")


def test_edited_without_dry_run_needs_an_acknowledgement_written_in_the_header():
    s = api.Session("kr120")
    s.set_controller(max_lines=900, allow_change_limits=True)
    with pytest.raises(program.PostRefused, match="edited on .* no dry run is recorded"):
        _post_head(s)
    d, text = _post_head(s, allow_unverified_controller=True)
    assert re.search(r"controller limits edited on \d{4}-\d{2}-\d{2}, dry run not recorded", text)
    assert "max_lines 1400 -> 900" in text


def test_dry_run_passed_header_has_date_and_place_and_needs_no_acknowledgement():
    s = api.Session("kr120")
    s.set_controller(max_lines=900, allow_change_limits=True)
    s.dry_run()
    s.record_dry_run("loaded and ran", "KUKA OfficeLite 8.6")
    d, text = _post_head(s)
    assert re.search(r"controller limits: dry run passed on \d{4}-\d{2}-\d{2} at KUKA OfficeLite 8\.6 \(program "
                     r"DRY_RUN_kr120_KRC4\)", text)


def test_a_limit_passed_in_the_options_overrides_the_profile_and_the_header_says_so():
    s = api.Session("kr120")
    s.set_controller(max_lines=900, allow_change_limits=True)          # edited, but the override is stated instead
    d, text = _post_head(s, max_lines=300)
    assert "overridden for this post (max_lines 300)" in text and "edited on" not in text


def test_urscript_does_not_use_the_profile():
    s = api.Session("ur10e")
    # the robot data a URScript machine post needs, entered as a user would (joint and tool acceleration: no physical
    # default, rc 2b75b27; tests/cable_example.fixture_robot labels them a TEST fixture)
    from cable_example import fixture_robot
    fixture_robot(s)
    recs = _short_records(s, 20)
    d = program.write_checked(s.station, s.robot, recs, "urscript")
    assert d.controller == [] and "controller limits" not in d.text
    with pytest.raises(api.ApiError, match="one file"):
        s.dry_run()


def test_no_suggestion_asks_for_a_value_before_a_long_program(monkeypatch):
    rows = dict(controller.table()["robots"])
    rows["irb6700"] = dict(rows["irb6700"], max_lines=None, source="")
    monkeypatch.setattr(controller, "_TABLE", dict(controller.table(), robots=rows))
    s = api.Session("irb6700")
    assert controller.confidence(s.controller) == controller.NO_SUGGESTION and s.controller["max_lines"] is None
    short = program.write_checked(s.station, s.robot, _short_records(s, 100), "rapid")
    assert len(short.files) == 1 and "no suggestion: set for your controller" in short.text
    long_recs = _short_records(s, post.MAX_LINES_DEFAULT["rapid"] + 200)
    with pytest.raises(program.PostRefused, match="no line limit"):
        program.write_checked(s.station, s.robot, long_recs, "rapid")
    assert len(program.write_checked(s.station, s.robot, long_recs, "rapid", allow_unsplit=True).files) == 1
    s.set_controller(max_lines=4000, allow_change_limits=True)
    assert len(program.write_checked(s.station, s.robot, long_recs, "rapid", allow_unverified_controller=True
                                     ).files) >= 2


# ---------------------------------------------------------------- the dry run package
@pytest.mark.parametrize("robot,dialect,limit", [("kr120", "krl", 220), ("irb6700", "rapid", 260)])
def test_dry_run_package_is_safe_split_and_read_back(tmp_path, robot, dialect, limit):
    s = api.Session(robot)
    s.set_controller(max_lines=limit, allow_change_limits=True)
    d = s.dry_run(path=tmp_path / ("dry" + post.EXTENSIONS[dialect]))
    assert d.parts >= 3 and len(d.files) == d.parts + 1
    assert all(f.count("\n") <= limit for f in d.files)
    # saved as one program folder with the bundle header, every file within the limit (owner decision 2026-12-06)
    saved = sorted((tmp_path / "dry").iterdir())
    assert len(saved) == len(d.files) and all(p.read_bytes().count(b"\n") <= limit for p in saved)
    assert s.last_bundle.message().startswith("Posted: {} pages + wrapper".format(d.parts))
    assert any("Cartesian targets: PASS" in r for r in d.readback) and any("joint targets: PASS" in r for r in d.readback)
    text = "\n".join(d.files)
    assert "DRY RUN" in d.files[0] and "DRY RUN: controller limit test package" in text and d.name == "DRY_RUN_" + robot + ("_KRC4" if dialect == "krl" else "")
    # the main program calls the parts in order, none cuts, no process output, no tool load
    calls = re.findall(r"^\s+(DRY_RUN_\w+?_p\d+)\(\)|^\s+(DRY_RUN_\w+?_p\d+);", d.files[0], re.M)
    assert [a or b for a, b in calls] == ["{}_p{}".format(d.name, k) for k in range(1, d.parts + 1)]
    recs = dryrun.records(s.station, s.robot, 30)
    assert {r.kind for r in recs} <= {"start", "comment", "speed", "movej", "movel", "end"}
    assert not [r for r in recs if r.kind in post.PROCESS_KINDS or r.kind == "tool"]
    assert "$OUT" not in text and "$LOAD" not in text and "SetDO" not in text and "tooldata" not in text.replace(
        "t_", "") or dialect == "rapid"
    # reduced speed
    lin = [r.data["linear"] for r in recs if r.kind == "speed"]
    assert lin == [dryrun.DRY_LINEAR_MM_S] and recs[[r.kind for r in recs].index("speed")].data["joint"] <= 0.1
    # joint moves stay within a few degrees of home
    home = np.asarray(program.HOME[robot])
    qs = np.array([r.data["q"] for r in recs if r.kind in ("movej", "movel")])
    assert float(np.max(np.abs(qs - home))) <= np.radians(dryrun.WAYPOINT_DEG) + 1e-9
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dry"]  # one program folder, nothing loose beside it
    names = sorted(p.name for p in (tmp_path / "dry").iterdir())
    assert len(names) == d.parts + 1 and all("DRY_RUN" in n for n in names)   # every file named after its routine
    assert s.controller["package"]["parts"] == d.parts


def test_dry_run_needs_a_limit_to_test(monkeypatch):
    s = api.Session("kr120")
    s.set_controller(max_lines=0, allow_change_limits=True)
    with pytest.raises(api.ApiError, match="no limit to test"):
        s.dry_run()


# ---------------------------------------------------------------- export and import
def test_export_import_round_trip_keeps_state_and_history(tmp_path):
    a = api.Session("kr120")
    a.set_controller(max_lines=500, note="shop A", source="KUKA manual (user), page 12", allow_change_limits=True)
    a.dry_run()
    a.record_dry_run("loaded and ran", "OfficeLite")
    f = tmp_path / "shop.json"
    a.export_controller(f)
    d = json.loads(f.read_text())
    assert d["schema"] == controller.SCHEMA and d["state"] == "dry-run passed" and d["history"]
    b = api.Session("kr120")
    with pytest.raises(api.ApiError, match="allow_change_limits"):
        b.import_controller(f)
    p = b.import_controller(f, allow_change_limits=True)
    assert (p["max_lines"], p["note"], p["source"], p["state"]) == (500, "shop A", "KUKA manual (user), page 12",
                                                                   "dry-run passed")
    assert [h["kind"] for h in p["history"]][-1] == "import" and p["dry_run"]["where"] == "OfficeLite"


def test_import_sets_edited_unless_the_file_has_a_pass_for_this_model_and_dialect(tmp_path):
    a = api.Session("kr120")
    a.set_controller(max_lines=500, allow_change_limits=True)
    a.dry_run()
    a.record_dry_run("loaded and ran", "OfficeLite")
    passed = tmp_path / "passed.json"
    a.export_controller(passed)
    other = api.Session("kr500_r2830_mt")                     # same dialect, another robot model
    assert other.import_controller(passed, allow_change_limits=True)["state"] == "edited"
    assert any(h["kind"] == "dry-run cleared" for h in other.controller["history"])
    with pytest.raises(api.ApiError, match="krl programs|posts rapid"):
        api.Session("irb6700").import_controller(passed, allow_change_limits=True)
    edited = tmp_path / "edited.json"                         # an edited file without a pass stays edited
    b = api.Session("kr120")
    b.set_controller(max_lines=450, allow_change_limits=True)
    b.export_controller(edited)
    assert api.Session("kr120").import_controller(edited, allow_change_limits=True)["state"] == "edited"
    suggested = tmp_path / "suggested.json"                   # even a suggested file imports as edited
    api.Session("kr120").export_controller(suggested)
    assert api.Session("kr120").import_controller(suggested, allow_change_limits=True)["state"] == "edited"
    forged = json.loads(passed.read_text())
    forged["max_lines"] = 900                                 # a pass for other limits does not carry
    fp = tmp_path / "forged.json"
    fp.write_text(json.dumps(forged))
    assert api.Session("kr120").import_controller(fp, allow_change_limits=True)["state"] == "edited"
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    with pytest.raises(api.ApiError, match="not a controller profile"):
        api.Session("kr120").import_controller(bad, allow_change_limits=True)


def test_import_with_a_max_lines_override(tmp_path):
    a = api.Session("kr120")
    f = tmp_path / "p.json"
    a.export_controller(f)
    b = api.Session("kr120")
    p = b.import_controller(f, allow_change_limits=True, max_lines=777)
    assert p["max_lines"] == 777 and p["state"] == "edited"


# ---------------------------------------------------------------- Session.post and the CLI use the profile
def test_session_post_uses_the_profile_and_the_header(tmp_path):
    s = _dome_session(tmp_path, "kr120")
    s.simulate("Main")
    s.set_controller(max_lines=300, allow_change_limits=True)
    with pytest.raises(api.ApiError, match="dry run is recorded"):
        s.post("Main", "krl", allow_no_collisions=True, collisions=False)
    out = tmp_path / "prog" / "Main.src"
    out.parent.mkdir()
    text = s.post("Main", "krl", path=out, allow_no_collisions=True, allow_unverified_controller=True)
    # a paged program is one program folder prog/Main/ (owner decision 2026-12-06)
    assert [p.name for p in out.parent.iterdir()] == ["Main"]
    files = list((out.parent / "Main").iterdir())
    assert len(files) >= 3 and "controller limits edited on" in text
    assert all(len(p.read_text().splitlines()) <= 300 for p in files)


def test_cli_loads_a_profile_and_overrides_max_lines(tmp_path, capsys):
    s = _dome_session(tmp_path, "kr120")
    st = tmp_path / "st.lcs.json"
    s.save(st)
    prof = tmp_path / "shop.json"
    api.Session("kr120").export_controller(prof)
    out = tmp_path / "o" / "Main.src"
    out.parent.mkdir()
    rc = api.main(["post", str(st), "Main", "krl", str(out), "--no-collisions", "--controller-profile=" + str(prof),
                   "--max-lines=350", "--allow-unverified-controller"])
    assert rc in (0, None)
    assert [p.name for p in out.parent.iterdir()] == ["Main"]       # one program folder (owner decision 2026-12-06)
    files = list((out.parent / "Main").iterdir())
    assert len(files) >= 3 and "controller limits edited on" in "\n".join(p.read_text() for p in files)
    assert all(len(p.read_text().splitlines()) <= 350 for p in files)
