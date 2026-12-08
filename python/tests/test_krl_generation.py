# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""KUKA controller generations KR C2 and KR C4 (H5, 2026-11-16): the profile per generation, the selector state rules,
the forced choice before a KRL post, the header lines, the conformance table of the native KRL post against the two
open posts, the plug-in post registry and the read-back for both generations."""
import json
import re
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import cell_io, controller, post, posts_compat  # noqa: E402
from lithocam.posts_compat import registry  # noqa: E402
from lithocam.studio import api, dryrun, program  # noqa: E402

from test_post_gate import _dome_session  # noqa: E402

VENDOR = Path(post.__file__).parent / "posts_compat" / "vendor"
GENS = ("KR C2", "KR C4")


def _vendor(name):
    return (VENDOR / name).read_text(encoding="utf-8", errors="replace")


def _code(text):
    """The program lines without comment-only lines (a header may name a construct it does not write)."""
    return [ln for ln in text.splitlines() if not ln.strip().startswith(";")]


def _records(call=True, e1=False, with_tool=True):
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    P = T.copy()
    P[:3, 3] = [0.6, 0.0, 0.3]
    q = [0.0, -1.2, 1.4, -1.8, -1.57, 0.0]
    recs = [post.Rec("start", dict({"name": "conf"}, **({"axes": {"e1": "turntable"}} if e1 else {})))]   # declared (fix 5)
    if with_tool:
        recs.append(post.Rec("tool", {"id": "W7", "tcp": np.eye(4).tolist(), "mass": 4.0}))
    recs += [post.Rec("speed", {"joint": 0.2, "linear": 100.0}),
             post.Rec("movej", dict({"q": q}, **({"e1": 0.5} if e1 else {}))),
             post.Rec("movel", dict({"q": q, "pose": P.tolist(), "r": 0.002}, **({"e1": 0.6} if e1 else {}))),
             post.Rec("io_set", {"port": 3, "value": True}), post.Rec("io_wait", {"port": 4, "value": True})]
    if call:
        recs.append(post.Rec("call", {"name": "SpindleOn"}))
        # round 8: a call names a declared routine of the cell (the cell I/O definition's routine list)
        recs.append(post.Rec("io_map", {"path": "test", "io": {"schema": cell_io.SCHEMA, "name": "test cell",
                                                               "controller": "krl", "routines": {"SpindleOn": []}}}))
    recs.append(post.Rec("end"))
    return recs


# ---------------------------------------------------------------- 1. the profile per generation
def test_each_generation_has_its_suggestion_with_the_vendored_line_cited():
    c4 = controller.default_profile("kr120", "krl", "KR C4")
    c2 = controller.default_profile("kr120", "krl", "KR C2")
    assert (c4["max_lines"], c2["max_lines"]) == (1400, 2500)
    assert "KUKA_KRC4.py line 113" in c4["suggestion_source"] and "KUKA_KRC2.py line 108" in c2["suggestion_source"]
    for p, f, n in ((c4, "KUKA_KRC4.py", 1400), (c2, "KUKA_KRC2.py", 2500)):
        line = _vendor(f).splitlines()[int(re.search(r"line (\d+)", p["suggestion_source"]).group(1)) - 1]
        assert "MAX_LINES_X_PROG" in line and re.search(r"=\s*{}\b".format(n), line)
        assert controller.confidence(p).startswith("suggested, from the open post")
    assert controller.options(c2, "krl")["krl_generation"] == "KR C2" and controller.options(c2, "krl")["max_lines"] == 2500
    assert controller.options(c4, "krl")["krl_generation"] == "KR C4"


def test_kr_c5_has_no_suggestion_until_sourced():
    p = controller.default_profile("kr120", "krl", "KR C5")
    assert p["generation"] == "KR C5" and p["max_lines"] is None and p["suggestion_source"] == ""
    assert controller.confidence(p) == controller.NO_SUGGESTION and "no suggestion" in p["note"]
    with pytest.raises(ValueError, match="no plug-in post is sourced"):
        registry.post_for_generation("KR C5")
    # the writer posts it as before and the header says no rule is sourced
    text = post.write(_records(call=False), "krl", krl_generation="KR C5")
    assert "no rule for KR C5 is sourced" in text and "PTP {AXIS: A1" in text
    with pytest.raises(controller.ControllerError, match="unknown controller generation"):
        controller.default_profile("kr120", "krl", "KR C9")
    assert controller.generations("kr120", "krl") == ["KR C4", "KR C2", "KR C5"]
    assert controller.generations("ur10e", "urscript") == [] and controller.generations("irb6700", "rapid") == []


def test_spelling_of_the_generation_is_normalised():
    for spell in ("KR C2", "kr c2", "KRC2", "krc2", "KR_C2", "kr-c2"):
        assert controller.normalise_generation(spell, "kr120", "krl") == "KR C2"
        assert post.krl_generation({"krl_generation": spell}) == "KR C2"
    with pytest.raises(ValueError, match="must name a KUKA controller generation"):
        post.krl_generation({"krl_generation": "controller 4"})


# ---------------------------------------------------------------- the selector state rules
@pytest.mark.generation_unset
def test_a_kuka_station_has_no_generation_until_one_is_chosen():
    s = api.Session("kr120")
    p = s.controller
    assert p["generation"] is None and p["max_lines"] is None
    assert controller.generation_missing(p) and controller.confidence(p) == "controller generation not chosen"
    assert not controller.generation_missing(api.Session("ur10e").controller)
    assert "generation" not in api.Session("irb6700").controller


@pytest.mark.generation_unset
def test_choosing_loads_the_suggestion_and_records_the_switch():
    s = api.Session("kr120")
    p = s.set_generation("KR C4")
    assert (p["generation"], p["max_lines"], p["state"]) == ("KR C4", 1400, "suggested")
    assert p["history"][-1]["kind"] == "generation" and (p["history"][-1]["old"], p["history"][-1]["new"]) == (None, "KR C4")
    p = s.set_generation("KR C2")
    assert (p["generation"], p["max_lines"], p["state"]) == ("KR C2", 2500, "suggested")
    assert [h["kind"] for h in p["history"]] == ["generation", "generation"]
    assert (p["history"][-1]["old"], p["history"][-1]["new"]) == ("KR C4", "KR C2")
    assert "KR C4" in p["history"][-1]["note"] and "max_lines=1400" in p["history"][-1]["note"]
    assert s.set_generation("KR C2")["history"] == p["history"]           # the same generation again changes nothing
    with pytest.raises(api.ApiError, match="unknown controller generation"):
        s.set_generation("KR C9")
    with pytest.raises(api.ApiError, match="no generations"):
        api.Session("irb6700").set_generation("KR C2")


@pytest.mark.generation_unset
def test_a_switch_clears_a_dry_run_passed_for_the_other_generation():
    s = api.Session("kr120")
    s.set_generation("KR C4")
    s.dry_run()
    p = s.record_dry_run("loaded and ran", "KUKA OfficeLite 8.6")
    assert p["state"] == "dry-run passed" and p["dry_run"]["generation"] == "KR C4"
    p = s.set_generation("KR C2")
    assert p["state"] == "suggested" and p["dry_run"] is None and p["max_lines"] == 2500
    kinds = [h["kind"] for h in p["history"]]
    assert kinds[-2:] == ["dry-run cleared", "generation"] and "KR C4" in p["history"][-2]["note"]
    assert p["package"] is None
    with pytest.raises(api.ApiError, match="no dry run package"):
        s.record_dry_run("loaded and ran", "KUKA OfficeLite 8.6")           # the KR C4 package does not count
    s.set_generation("KR C4")                                               # back: the earlier pass is not restored
    assert s.controller["state"] == "suggested" and s.controller["dry_run"] is None


@pytest.mark.generation_unset
def test_a_switch_from_edited_limits_loads_the_suggestion_and_keeps_them_in_the_history():
    s = api.Session("kr120")
    s.set_generation("KR C4")
    s.set_controller(max_lines=900, allow_change_limits=True)
    assert s.controller["state"] == "edited"
    p = s.set_generation("KR C2")
    assert p["state"] == "suggested" and p["max_lines"] == 2500
    assert "max_lines=900" in p["history"][-1]["note"] and "state edited" in p["history"][-1]["note"]
    p = s.restore_controller()                                                # restore keeps the generation
    assert p["generation"] == "KR C2" and p["max_lines"] == 2500


@pytest.mark.generation_unset
def test_the_generation_is_saved_with_the_station_and_a_dry_run_package_is_per_generation(tmp_path):
    s = api.Session("kr120")
    s.set_generation("KR C2")
    d2 = s.dry_run()
    assert d2.generation == "KR C2" and d2.name == "DRY_RUN_kr120_KRC2" and d2.signature.endswith("generation=KR C2")
    assert "DRY_RUN_kr120_KRC2_p1()" in d2.files[0] and "EXT DRY_RUN_kr120_KRC2_p1()" in d2.files[0]
    assert "posted for KR C2" in d2.files[0] and "controller generation KR C2" in d2.text
    assert all("PTP {A1" in f for f in d2.files[1:2]) and "PTP {AXIS:" not in d2.text
    f = tmp_path / "st.lcs.json"
    s.save(f)
    t = api.Session.open(f)
    assert t.controller["generation"] == "KR C2" and t.controller["max_lines"] == 2500
    t.set_generation("KR C4")
    d4 = t.dry_run()
    assert d4.generation == "KR C4" and d4.name == "DRY_RUN_kr120_KRC4" and "EXT " not in d4.text
    assert "PTP {AXIS: A1" in d4.text and d4.signature != d2.signature
    assert d4.parts >= 3 and d2.parts >= 3
    assert any("Cartesian targets: PASS" in r for r in d2.readback + d4.readback)


# ---------------------------------------------------------------- a robot or a cell may state the default
def test_a_robot_row_may_state_the_default_generation(monkeypatch):
    row = controller.table()["robots"]["kr120"]
    monkeypatch.setitem(row, "default_generation", "KR C2")
    p = api.Session("kr120").controller
    assert p["generation"] == "KR C2" and p["max_lines"] == 2500 and "stated by the robot kr120" in p["generation_source"]
    assert controller.header_lines(p, "krl")[0].startswith("controller generation KR C2: stated by the robot kr120")


@pytest.mark.generation_unset
def test_a_cell_io_file_may_state_the_default_generation(tmp_path):
    d = json.loads((Path(cell_io.__file__).parents[3] / "cells" / "kr120_io.json").read_text(encoding="utf-8"))
    d["controller_generation"] = "KR C2"
    f = tmp_path / "kr120_c2_io.json"
    f.write_text(json.dumps(d), encoding="utf-8")
    cell_io.validate(d)
    s = api.Session("kr120")
    s.station.cell_io = str(f)
    p = s.controller
    assert p["generation"] == "KR C2" and "cell I/O file kr120_c2_io.json" in p["generation_source"]
    s.set_generation("KR C4")                      # the user's choice wins over the cell's default
    assert s.controller["generation"] == "KR C4" and "chosen by the user" in s.controller["generation_source"]
    bad = dict(d, controller_generation="KUKA 2")
    with pytest.raises(cell_io.CellIOError, match="controller_generation"):
        cell_io.validate(bad)
    with pytest.raises(cell_io.CellIOError, match="only a krl cell"):
        cell_io.validate(dict(json.loads((Path(cell_io.__file__).parents[3] / "cells" / "ur10e_io.json").read_text(
            encoding="utf-8")), controller_generation="KR C2"))


# ---------------------------------------------------------------- 4. no silent assumption: the forced choice
@pytest.mark.generation_unset
def test_a_krl_post_is_refused_until_the_generation_is_chosen_and_says_why(tmp_path):
    s = _dome_session(tmp_path, "kr120")
    s.simulate("Main")
    with pytest.raises(api.ApiError) as e:
        s.post("Main", "krl", allow_no_collisions=True)
    msg = str(e.value)
    assert "KUKA controller generation is not stated for robot kr120" in msg
    assert "KR C2 and KR C4 take different KRL" in msg and "KR C4 1400, KR C2 2500" in msg
    assert "Choose KR C4 or KR C2" in msg and "default_generation" in msg and "controller_generation" in msg
    with pytest.raises(api.ApiError, match="generation is not stated"):
        s.dry_run()
    with pytest.raises(program.PostRefused, match="generation is not stated"):
        program.write_checked(s.station, s.robot, dryrun.records(s.station, s.robot, 40), "krl", production=False)
    with pytest.raises(api.ApiError, match="generation is not stated"):
        s.post("Main", "kuka_krc4", allow_no_collisions=True)                  # a plug-in KRL post too
    # the CLI flag is the explicit choice
    st = tmp_path / "st.lcs.json"
    s.save(st)
    out = tmp_path / "o.src"
    assert api.main(["post", str(st), "Main", "krl", str(out), "--no-collisions", "--generation=KR_C2"]) in (0, None)
    assert "posted for KR C2" in out.read_text(encoding="utf-8")
    # URScript and RAPID are not asked
    assert api.Session("ur10e").controller.get("generation", "none") == "none"


def test_the_generation_is_a_station_setting_not_a_post_option(tmp_path):
    s = api.Session("kr120")
    with pytest.raises(program.PostRefused, match="station setting"):
        program.write_checked(s.station, s.robot, dryrun.records(s.station, s.robot, 30), "krl", krl_generation="KR C2")


def test_both_generations_post_through_the_session_and_read_back(tmp_path):
    s = _dome_session(tmp_path, "kr120")
    s.simulate("Main")
    texts = {}
    for g in GENS:
        s.set_generation(g)
        out = tmp_path / g.replace(" ", "") / "Main.src"
        out.parent.mkdir()
        s.post("Main", "krl", path=out, allow_no_collisions=True)
        done = s.last_post
        assert any("joint targets: PASS" in r for r in done.readback) and any("Cartesian targets: PASS" in r
                                                                               for r in done.readback)
        texts[g] = "\n".join(p.read_text(encoding="utf-8") for p in sorted(out.parent.iterdir()))
        assert done.controller[0].startswith("controller generation " + g + ": chosen by the user")
    assert "KUKA controller generation: KR C2" in texts["KR C2"] and "unverified for KR C2" in texts["KR C2"]
    assert "KUKA controller generation: KR C4" in texts["KR C4"] and "unverified for KR C2" not in texts["KR C4"]
    assert "PTP {AXIS:" in texts["KR C4"] and "PTP {AXIS:" not in texts["KR C2"] and "PTP {A1" in texts["KR C2"]
    assert "EXT BAS" in texts["KR C2"] and "EXT BAS" not in texts["KR C4"]


# ---------------------------------------------------------------- 5. the headers
def test_headers_state_the_generation_the_program_was_posted_for():
    recs = _records()
    none = post.write(recs, "krl")
    assert "KUKA controller generation: not stated" in none and "matches the open KR C4 post" in none
    c4 = post.write(recs, "krl", krl_generation="KR C4")
    assert "KUKA controller generation: KR C4 (posted for KR C4" in c4 and "unverified for" not in c4
    c2 = post.write(recs, "krl", krl_generation="KR C2")
    assert "KUKA controller generation: KR C2 (posted for KR C2" in c2
    head = [ln for ln in c2.splitlines() if ln.startswith("  ;   - ")]
    assert len(head) == len(post.KRL_C2_UNVERIFIED) == 8 and "unverified for KR C2" in c2
    assert all(t in c2 for t in post.KRL_C2_UNVERIFIED)
    # the header is a comment: it adds no motion for the read-back
    for t in (none, c4, c2):
        assert len(post.joint_targets(t, "krl")) == 2 and len(post.read_motions(t, "krl")) == 2


def test_a_split_kr_c2_program_states_the_generation_in_every_part_and_declares_every_routine():
    recs = _records()
    for k in range(40):
        recs.insert(-1, post.Rec("movej", {"q": [0.0, -1.2 + 0.001 * k, 1.4, -1.8, -1.57, 0.0]}))
    files = post.write_files(recs, "krl", krl_generation="KR C2", max_lines=40)
    assert len(files) > 2 and all(f.count("\n") <= 40 for f in files)
    main = files[0]
    parts = re.findall(r"^  (conf_p\d+)\(\)", main, re.M)
    assert len(parts) == len(files) - 1
    assert all("  EXT {}()".format(p) in main for p in parts) and "  EXT BAS" in main
    assert all("posted for KUKA controller generation KR C2" in f for f in files[1:])
    assert sum("  EXT SpindleOn()" in f for f in files) == 1                  # only the part that calls it
    assert sum("  SpindleOn()" in f for f in files) == 1                      # the call is in one part only
    c4 = post.write_files(recs, "krl", krl_generation="KR C4", max_lines=40)
    assert not any("EXT " in f for f in c4) and all("posted for KUKA controller generation KR C4" in f for f in c4[1:])


# ---------------------------------------------------------------- 5b. rules from the KUKA documents (H6)
# Sources, cited by title and section only (the documents are not in the repo): KUKA System Software 5.5 Operating and
# Programming Instructions for System Integrators (KR C2); Robot Programming 2, KUKA System Software 8.5 (KR C4).
def test_krl_names_are_at_most_24_characters_for_both_generations():
    """KSS 5.5 System Integrators manual, section 10.3.3; Robot Programming 2 (KSS 8.5), section 8.2.1."""
    assert post.KRL_NAME_MAX == 24
    ok, long_ = "P" * 24, "P" * 25
    for gen in GENS:
        recs = _records(call=False)
        recs[0] = post.Rec("start", {"name": ok})
        assert "DEF {}()".format(ok) in post.write(recs, "krl", krl_generation=gen)
        recs[0] = post.Rec("start", {"name": long_})
        with pytest.raises(ValueError, match=r"at most 24 characters \(it has 25\).*section 10\.3\.3.*section 8\.2\.1"):
            post.write(recs, "krl", krl_generation=gen)
        recs = _records(call=False)
        recs.insert(-1, post.Rec("call", {"name": "Spindle_on_with_a_long_name"}))
        with pytest.raises(ValueError, match="called routine name"):
            post.write(recs, "krl", krl_generation=gen)
        recs = _records(call=False)
        for k in range(40):
            recs.insert(-1, post.Rec("movej", {"q": [0.0, -1.2 + 0.001 * k, 1.4, -1.8, -1.57, 0.0]}))
        with pytest.raises(ValueError, match="part name"):
            post.write_files(recs, "krl", krl_generation=gen, max_lines=40, part_name="{name}_part_of_the_program_{k}")
    recs = _records(call=False)
    recs[0] = post.Rec("start", {"name": long_})
    assert "DEF {}()".format(long_) in post.write(recs, "krl")       # no generation stated: as before, unchecked


@pytest.mark.generation_unset
def test_the_dry_run_name_of_a_long_robot_name_fits_the_krl_name_rule():
    """kr480_r3330_mt gave DRY_RUN_kr480_r3330_mt_KRC2 (27 characters, 30 with _p1): invalid KRL on both generations."""
    for gen in GENS:
        s = api.Session("kr480_r3330_mt")
        s.set_generation(gen)
        s.set_controller(max_lines=200, allow_change_limits=True)
        d = s.dry_run()
        tag = "C2" if gen == "KR C2" else "C4"
        assert d.name == "DRY_kr480_r3330_mt_" + tag and d.parts >= 3
        names = re.findall(r"^DEF (\w+)\(", "\n".join(d.files), re.M)
        assert len(names) == d.parts + 1 and all(len(n) <= post.KRL_NAME_MAX for n in names)
    s = api.Session("kr120")
    s.set_generation("KR C4")
    assert dryrun.dry_name(s.station) == "DRY_RUN_kr120_KRC4"                           # a short name is unchanged


def test_kr_c2_ptp_followed_by_lin_gets_c_dis_with_c_ptp():
    """KSS 5.5 System Integrators manual, section 10.5.1: C_PTP alone approximates PTP-PTP; PTP-CP also needs C_DIS.
    KR C4 is unchanged (Robot Programming 2 states no such rule)."""
    recs = _records()
    recs.insert(4, post.Rec("movej", {"q": [0.1, -1.2, 1.4, -1.8, -1.57, 0.0]}))      # PTP, PTP, LIN
    c2 = post.write(recs, "krl", krl_generation="KR C2", cptp_pct=50, cptp_source="the cell setting")
    c4 = post.write(recs, "krl", krl_generation="KR C4", cptp_pct=50, cptp_source="the cell setting")
    ptp2 = [ln for ln in c2.splitlines() if ln.startswith("  PTP ")]
    assert ptp2[0].endswith("} C_PTP") and ptp2[1].endswith("} C_PTP C_DIS")
    assert all(ln.endswith("} C_PTP") for ln in c4.splitlines() if ln.startswith("  PTP "))
    assert len(post.joint_targets(c2, "krl")) == 3 and len(post.read_motions(c2, "krl")) == 3
    no = post.write(recs, "krl", krl_generation="KR C2")                                 # no C_PTP: no C_DIS either
    assert not any(ln.startswith("  PTP ") and "C_" in ln for ln in no.splitlines())


def test_kr_c2_needs_a_ptp_as_the_first_motion():
    """KSS 5.5 System Integrators manual, section 7.3: the first motion is a complete PTP. KR C4 unchanged."""
    recs = [r for r in _records() if r.kind != "movej"]                                  # the LIN comes first
    with pytest.raises(ValueError, match=r"first motion of a KR C2 program is a LIN.*section 7\.3"):
        post.write(recs, "krl", krl_generation="KR C2")
    assert "LIN {X" in post.write(recs, "krl", krl_generation="KR C4")
    assert "LIN {X" in post.write(_records(), "krl", krl_generation="KR C2")             # PTP first: accepted


def test_kr_c2_analog_output_is_a_fraction_of_10_volts():
    """KSS 5.5 System Integrators manual, section 10.8.2: $ANOUT from -1.0 to +1.0 (-10 V to +10 V)."""
    def recs(v):
        r = _records(call=False)
        r.insert(-1, post.Rec("table", {"driven": "io", "ops": [("ao", 2, v)]}))
        return r
    assert "$ANOUT[2] = 0.5000" in post.write(recs(0.5), "krl", krl_generation="KR C2")
    assert "$ANOUT[2] = -1.0000" in post.write(recs(-1.0), "krl", krl_generation="KR C2")
    with pytest.raises(ValueError, match=r"outside -1\.0 \.\. \+1\.0.*section 10\.8\.2"):
        post.write(recs(7.5), "krl", krl_generation="KR C2")
    assert "$ANOUT[2] = 7.5000" in post.write(recs(7.5), "krl", krl_generation="KR C4")  # KR C4: no source, as before


def test_kr_c2_header_lists_only_what_no_source_settles():
    """Items the KSS 5.5 manual settles left the KR C2 header list: the main program calling the parts (section
    10.3.2), $ADVANCE (7.5.2), the &REL and &PARAM lines (7.1.2) and the E6AXIS target syntax (10.3.4, 10.5.1)."""
    c2 = post.write(_records(), "krl", krl_generation="KR C2")
    head = "\n".join(ln for ln in c2.splitlines() if ln.startswith("  ;   - "))
    for gone in ("main program calling the parts", "$ADVANCE", "&REL", "&PARAM"):
        assert gone not in head
    for kept in ("$LOAD component names", "$VEL_AXIS", "external axis set-up", "$APO.CPTP", "EXT declarations",
                 "&ACCESS RVP", "first E6AXIS move"):
        assert kept in head


# ---------------------------------------------------------------- 2. the conformance table (native KRL post)
# construct -> (KR C2 writes it, KR C4 writes it, where the open posts establish it)
CONFORMANCE = [
    # difference between the open posts, implemented
    ("PTP axis target without a type tag: PTP {A1 ..}", r"^  PTP \{A1 ", True, False, "KUKA_KRC2.py angles_2_str"),
    ("PTP axis target with the AXIS tag: PTP {AXIS: A1 ..}", r"^  PTP \{AXIS: A1 ", False, True,
     "KUKA_KRC4.py angles_2_str"),
    ("EXT BAS declaration", r"^  EXT BAS \(BAS_COMMAND :IN,REAL :IN \)$", True, False, "KUKA_KRC2.py HEADER"),
    ("EXT declaration of a called routine", r"^  EXT SpindleOn\(\)$", True, False, "KUKA_KRC2.py progsave, RunCode"),
    # the same in both open posts, written the same for both
    ("BAS(#INITMOV) in the INI fold", r"^  BAS\(#INITMOV, 0\)$", True, True, "both HEADER"),
    ("$TOOL aggregate", r"^  \$TOOL = \{X ", True, True, "both setTool"),
    ("$BASE aggregate", r"^  \$BASE = \{X 0", True, True, "both setFrame"),
    ("$VEL.CP", r"^  \$VEL\.CP = ", True, True, "both setSpeed"),
    ("LIN with C_DIS approximation", r"^  LIN \{X .*\} C_DIS\s+; q ", True, True, "both MoveL, setZoneData"),
    ("$APO.CDIS", r"^  \$APO\.CDIS = ", True, True, "both setZoneData"),
    ("$OUT assignment", r"^  \$OUT\[3\] = TRUE$", True, True, "both setDO"),
    ("WAIT FOR $IN", r"^  WAIT FOR \$IN\[4\] == TRUE$", True, True, "both waitDI"),
    ("no C_PTP without a sourced $APO.CPTP", r"C_PTP", False, False, "lithocam rule D9"),
    # lithocam writes it, the open posts do not: unverified for KR C2 (and for KR C4)
    ("$LOAD (neither open post writes it)", r"^  \$LOAD = \{M 4\.000", True, True, "unverified"),
    ("$VEL_AXIS (the open posts write $VEL.ORI1)", r"^  \$VEL_AXIS\[1\] = 20$", True, True, "unverified"),
    # the open posts write it, lithocam does not (as before): not written for either generation
    ("$ADVANCE", r"^\s*\$ADVANCE", False, False, "both HEADER, not written"),
    ("STARTPOS fold", r"STARTPOS", False, False, "both HEADER, not written"),
    ("&REL and &PARAM lines", r"^&(REL|PARAM)", False, False, "both progsave, not written"),
    ("DEFDAT file", r"DEFDAT", False, False, "the DAT posts, lithocam writes inline targets"),
]


@pytest.mark.parametrize("construct,pattern,c2,c4,source", CONFORMANCE, ids=[c[0][:40] for c in CONFORMANCE])
def test_conformance_table_native_krl_per_generation(construct, pattern, c2, c4, source):
    recs = _records()
    for gen, expected in (("KR C2", c2), ("KR C4", c4)):
        text = "\n".join(_code(post.write(recs, "krl", krl_generation=gen, cptp_pct=None)))
        found = re.search(pattern, text, re.M) is not None
        assert found == expected, "{} for {}: {} ({})".format(construct, gen, "written" if found else "absent", source)


def test_cptp_with_a_source_is_written_for_both_generations():
    recs = _records()
    for gen in GENS:
        text = post.write(recs, "krl", krl_generation=gen, cptp_pct=50, cptp_source="the cell setting")
        assert "$APO.CPTP = 50" in text and re.search(r"PTP \{[^}]*\} C_PTP", text)


def test_the_table_claims_hold_in_the_vendored_posts():
    """The differences the writer implements are the ones the two open posts establish."""
    c2, c4 = _vendor("KUKA_KRC2.py"), _vendor("KUKA_KRC4.py")
    assert "EXT BAS (BAS_COMMAND :IN,REAL :IN )" in c2 and "EXT BAS" not in c4
    assert 'EXT %s()' in c2 and 'EXT %s()' not in c4                       # called routines declared (KR C2)
    assert re.search(r"def angles_2_str.*?str = ''", c2, re.S) and re.search(r"def angles_2_str.*?str = 'AXIS: '", c4, re.S)
    assert "$ADVANCE = 5" in c2 and "$ADVANCE = 5" in c4 and "STARTPOS" in c2 and "STARTPOS" in c4
    assert "&REL 1" in c2 and "&REL 1" in c4
    assert re.search(r'^\s*fid\.write\("&COMMENT', c4, re.M) and not re.search(r'^\s*fid\.write\("&COMMENT', c2, re.M)
    assert "$LOAD" not in c2 and "$LOAD" not in c4 and "$VEL.ORI1" in c2 and "$VEL.ORI1" in c4
    assert "MAX_LINES_X_PROG = 2500" in c2 and "MAX_LINES_X_PROG = 1400" in c4
    d2, d4 = _vendor("KUKA_KRC2_DAT.py"), _vendor("KUKA_KRC4_DAT.py")
    assert "%R 5.5.31" in d2 and "%R 8.3.42" in d4 and "APO_MODE #CPTP" in d2 and "GEAR_JERK" in d4


# ---------------------------------------------------------------- read-back for both generations
@pytest.mark.parametrize("gen", GENS)
def test_read_back_of_both_generations_with_and_without_the_turntable(gen):
    for e1 in (False, True):
        text = post.write(_records(call=False, e1=e1), "krl", krl_generation=gen, blend_mm=1.0)
        q = [0.0, -1.2, 1.4, -1.8, -1.57, 0.0]
        jt = post.joint_targets(text, "krl")
        assert len(jt) == 2 and np.allclose(jt[0], q, atol=1e-5) and np.allclose(jt[1], q, atol=1e-5)
        mot = post.read_motions(text, "krl")
        assert [m.cartesian for m in mot] == [False, True] and np.allclose(mot[1].pose[:3, 3], [0.6, 0.0, 0.3])
        ex = post.external_axes(text, "krl")
        assert ex == ([0.5, 0.6] if e1 else [None, None])
        if e1:
            assert "PTP {E6AXIS: A1" in text         # unverified for both generations (neither open post writes it)


@pytest.mark.parametrize("gen", GENS)
def test_read_back_of_a_split_program(gen):
    recs = _records()
    for k in range(60):
        recs.insert(-1, post.Rec("movej", {"q": [0.0, -1.2 + 0.001 * k, 1.4, -1.8, -1.57, 0.0]}))
    files = post.write_files(recs, "krl", krl_generation=gen, max_lines=50)
    assert len(files) > 2
    back = post.joint_targets("".join(files), "krl")
    want = [r.data["q"] for r in recs if r.kind in ("movej", "movel")]
    assert len(back) == len(want) and np.allclose(back, want, atol=1e-5)


# ---------------------------------------------------------------- 3. plug-in posts: both families, the registry maps
def test_both_kuka_families_are_selectable_and_the_registry_maps_the_generation():
    names = set(posts_compat.names())
    for g, fam in registry.GENERATION_POSTS.items():
        assert all(n in names for n in fam.values()), g
        for variant, n in fam.items():
            assert registry.post_for_generation(g, variant) == n and registry.generation_of(n) == g
            assert posts_compat.info(n).generation == g and posts_compat.info(n).native == "krl"
    assert registry.post_for_generation("KR C2") == "kuka_krc2" and registry.post_for_generation("KR C4") == "kuka_krc4"
    assert registry.post_for_generation("KR C2", "dat") == "kuka_krc2_dat"
    with pytest.raises(ValueError, match="no variant"):
        registry.post_for_generation("KR C4", "arc")
    c2_list = registry.for_generation("krl", "KR C2")
    c4_list = registry.for_generation("krl", "KR C4")
    assert "kuka_krc2" in c2_list and "kuka_krc4" not in c2_list and "kuka_krc4" in c4_list and "kuka_krc2" not in c4_list
    assert "kuka_custom" in c2_list and "kuka_custom" in c4_list                # names no generation
    assert set(registry.for_generation("krl", None)) == set(registry.for_native("krl"))
    # the controller profile points at the post of its generation
    t = controller.table()["kuka_generations"]
    assert t["KR C4"]["post"] == "kuka_krc4" and t["KR C2"]["post"] == "kuka_krc2" and t["KR C5"]["post"] == ""


def test_kuka_plugin_posts_keep_their_validation_level_and_generate_for_both_families():
    recs = _records(call=False, with_tool=False)
    for n in ("kuka_krc2", "kuka_krc4", "kuka_krc2_dat", "kuka_krc4_dat"):
        i = posts_compat.info(n)
        assert i.validation in ("parsed", "generated only")               # read-back exists; no simulator check
        r = posts_compat.post_program(recs, n)
        assert r.files and (i.parser is None or r.readback == "PASS"), (n, r.readback)
    # round 11: write hands out SIMULATION ONLY text only; the program text of the inspection is the same check
    assert "EXT BAS" in posts_compat.post_program(recs, "kuka_krc2").text() and \
        "EXT BAS" not in posts_compat.post_program(recs, "kuka_krc4").text()


@pytest.mark.generation_unset
def test_a_plugin_post_of_the_other_generation_is_refused(tmp_path):
    s = _dome_session(tmp_path, "kr120")
    s.simulate("Main")
    s.set_generation("KR C2")
    with pytest.raises(api.ApiError, match="written for KR C4, this station is set to KR C2"):
        s.post("Main", "kuka_krc4", allow_no_collisions=True)
    with pytest.raises(api.ApiError, match="not yet verified for machine use"):          # owner decision 2026-12-06
        s.post("Main", "kuka_krc2", allow_no_collisions=True)
    text = s.post("Main", "kuka_krc2", allow_no_collisions=True, simulation_only=True)
    assert "EXT BAS" in text
