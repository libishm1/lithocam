# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Owner decision 2026-12-07: 0.1.0a3 ships as a simulation and dry-run alpha. Every posted program (every dialect,
every file of a paged, split or folder post, native and plug-in) carries post.ALPHA_BANNER in its header block; the
read-backs (write_checked, the bundle, the G-code accounting, the wire saw CNC read-back, the plug-in marks) require
it; the Studio shows it on the save dialog of every post. Planted faults: a writer that drops it, a file without it."""
import os

import pytest

np = pytest.importorskip("numpy")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post, posts_compat  # noqa: E402
from lithocam.posts_compat import adapter  # noqa: E402
from lithocam.studio import api, dryrun, pagebundle, program  # noqa: E402
from test_checker_on_machine_posts import _post as _ur_post  # noqa: E402
from test_post_fanuc import OPTS as FANUC_OPTS, _records as _fanuc_records, fanuc  # noqa: E402,F401

A = post.ALPHA_BANNER
SOURCE = "Shop limit sheet rev B, page 2"


def test_the_banner_text_is_the_owners():
    assert A == ("lithocam 0.1.0a3.post1 ALPHA: not verified on hardware. Check this program in the robot maker's "
                 "simulator and dry-run it with the spindle off before any cut.")


def test_the_banner_and_the_package_version_agree():
    """The banner names the release lithocam.__version__ says, and the package metadata (pyproject.toml) says the
    same (until 2026-12-07 __version__ was still 0.1.0a2 under a 0.1.0a3 banner)."""
    import re
    from pathlib import Path

    import lithocam
    assert A.startswith("lithocam {} ALPHA:".format(lithocam.__version__)), (lithocam.__version__, A)
    toml = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', toml, re.M)
    assert m and m.group(1) == lithocam.__version__, (m and m.group(1), lithocam.__version__)


def test_carries_alpha_reads_comments_of_the_header_block_only():
    assert post.carries_alpha("DEF P()\n  ; {}\n  PTP XHOME\nEND\n".format(A))
    # FANUC TP pieces with line numbers, and an XML-escaped .urp comment, carry it
    pieces = [A[i:i + 29] for i in range(0, len(A), 29)]
    ls = "/MN\n" + "".join("{:4d}:  !{} ;\n".format(k + 1, p) for k, p in enumerate(pieces)) + "   9:J P[1] 10% FINE ;\n"
    assert post.carries_alpha(ls)
    assert post.carries_alpha('<Comment comment="{}"/>'.format(A.replace("'", "&#x27;")), header_only=False)
    # after the first motion, in a code line, or cut short: not carried
    assert not post.carries_alpha("DEF P()\n  PTP XHOME\n  ; {}\nEND\n".format(A))
    assert not post.carries_alpha("def p():\n  textmsg(\"{}\")\n  movej([0,0,0,0,0,0])\nend\n".format(A))
    assert not post.carries_alpha("  ; {}\n".format(A[:-20]))
    assert post.alpha_refusal(["; " + A + "\n", "; nothing\n"]).startswith("file 2 lacks the alpha banner")


def test_urscript_machine_and_simulation_posts_and_the_dry_run_carry_it():
    for name, kw in (("Program1", {}), ("Program1_SIMONLY", {}), ("Program1", {"production": False})):
        done = _ur_post(name, **kw)
        assert len(done.files) == 1 and post.carries_alpha(done.files[0]) and A in done.text


@pytest.mark.parametrize("dialect,robot", [("krl", "kr120"), ("rapid", "irb6700")])
def test_every_file_of_a_split_post_and_of_its_bundle_carries_it(tmp_path, dialect, robot):
    s = api.Session(robot)
    if dialect == "krl":
        s.set_generation("KR C4")
    s.set_controller(max_lines=150, source=SOURCE, allow_change_limits=True)
    recs = dryrun.records(s.station, s.robot, 300)
    done = program.write_checked(s.station, s.robot, recs, dialect, production=False, bundle_header=True)
    assert len(done.files) >= 3 and all(post.carries_alpha(f) for f in done.files)
    b = pagebundle.post_bundle(s.station, s.robot, recs, done, dialect, tmp_path / "Main", "f" * 40)
    on_disk = sorted((tmp_path / "Main").iterdir())
    assert len(on_disk) == len(done.files) and len(b.pages) == len(done.files) - 1
    assert all(post.carries_alpha(p.read_text(encoding="ascii")) for p in on_disk)


@pytest.mark.parametrize("dialect,robot", [("krl", "kr120"), ("rapid", "irb6700")])
def test_a_bundle_whose_files_lack_it_is_refused(tmp_path, dialect, robot):
    """Planted fault: the writer's files without the banner (records that skipped write_checked) are refused by the
    bundle read-back, and no folder is left."""
    s = api.Session(robot)
    if dialect == "krl":
        s.set_generation("KR C4")
    s.set_controller(max_lines=150, source=SOURCE, allow_change_limits=True)
    ml, mb, src = pagebundle.limit_source(s.station, dialect, {})
    recs = dryrun.records(s.station, s.robot, 300)
    files = post.write_files(recs, dialect, max_lines=ml, bundle_header=True)
    assert len(files) >= 3 and not any(post.carries_alpha(f) for f in files)
    with pytest.raises(program.PostRefused, match="lacks the alpha banner"):
        pagebundle.write(tmp_path / "Main", files, dialect, "f" * 40, pagebundle.inputs_digest(recs), "0", ml, mb,
                         src, lambda text: [])
    assert not (tmp_path / "Main").exists()


def test_write_checked_refuses_a_writer_that_drops_it(monkeypatch):
    monkeypatch.setattr(post, "with_alpha", lambda recs: list(recs))       # planted fault: the banner is not added
    with pytest.raises(program.PostRefused, match="lacks the alpha banner"):
        _ur_post()


def test_fanuc_native_post_carries_it_in_pieces(fanuc):  # noqa: F811
    s = api.Session(fanuc)
    done = program.write_checked(s.station, s.robot, _fanuc_records(s), "fanuc", production=False, **FANUC_OPTS)
    assert all(post.carries_alpha(f) for f in done.files)


def test_every_gcode_file_carries_it_and_the_accounting_requires_it():
    from test_post_record_kinds import gcode_program, machine, pose
    mc = post.MillMachine.from_dict(dict(machine("generic_3axis.json").to_dict(), line_numbers=False, max_lines=60,
                                         split="files"))
    cuts = [post.Rec("movel", {"q": [0.0] * 6, "pose": pose((10 + k, (k % 2) * 10, 5), (0, 0, 1)), "cut": True})
            for k in range(80)]
    recs = gcode_program(cuts)
    texts = post.write_gcode(recs, mc)
    assert len(texts) >= 3 and all(post._gc_comment(A) in t for t in texts)
    assert post.compare_gcode(recs, texts, mc, account=True).unaccounted == ""
    bad = texts[:-1] + [texts[-1].replace(post._gc_comment(A) + "\n", "", 1)]
    assert "lacks the alpha banner" in post.compare_gcode(recs, bad, mc, account=True).unaccounted


def test_wire_saw_cnc_files_carry_it_and_the_read_back_requires_it():
    from lithocam import wiresaw_cnc as wc
    from test_wiresaw_cnc import mach, rounded_rect
    plan = wc.plan_job(wc.WireJob("k", [wc.Setup2D(rounded_rect())], feed=100.0), mach("xy"))
    texts = wc.write_checked(plan)
    assert texts and all(post.carries_alpha(t) for t in texts)
    ok, lines = wc.readback(plan, [t.replace(wc._comment(A) + "\n", "", 1) for t in texts])
    assert not ok and "lacks the alpha banner" in lines[0]


@pytest.mark.parametrize("name", ["kuka_krc4", "abb_rapid_irc5", "universal_robots_urp"])
def test_plug_in_simulation_posts_carry_it_in_every_program_file(name):
    from test_posts_compat import fixture, opts
    r = posts_compat.post_program(posts_compat.simulation_only(fixture(), name), name, **opts(name))
    assert not r.sim_folder
    prog = {p: b for p, b in r.files.items() if os.path.splitext(p)[1].lower() not in adapter.DATA_KINDS}
    assert prog and all(post.carries_alpha(adapter._payload(p, b), header_only=False) for p, b in prog.items())
    # a program file without it loses the marks: such a post would save in folder mode only
    p0 = next(iter(prog))
    cut = dict(r.files, **{p0: adapter._payload(p0, r.files[p0]).replace(A, "").encode("utf-8")})
    if os.path.splitext(p0)[1].lower() != ".urp":
        assert "does not carry the alpha banner" in adapter.sim_lost(cut)


def test_a_folder_mode_warning_file_carries_it():
    assert A in posts_compat.sim_file_text("fanuc_r30ia", "f" * 40, "0.1.0a3", ["P_SIMONLY/P.LS"])
    assert posts_compat.sim_file_listed(posts_compat.sim_file_text("x", None, "0", ["a", "b"])) == ["a", "b"]


def test_the_studio_shows_it_on_the_save_dialog_of_a_post(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from lithocam.studio import app as Ap
    from test_studio_gui_gate import _studio_with_plan
    w = _studio_with_plan(Ap, tmp_path, monkeypatch)
    seen = []
    monkeypatch.setattr(Ap.QFileDialog, "getSaveFileName",
                        lambda parent, caption, *a, **k: seen.append(caption) or (str(tmp_path / "posted.out"), ""))
    try:
        monkeypatch.setattr(w, "_confirm", lambda title, text: True)
        w._post()
        assert seen and A in seen[-1], w.log.toPlainText()[-2000:]
        assert A in w.log.toPlainText() and A in w.output.toPlainText()
    finally:
        w.close()


def test_a_cutter_location_file_carries_the_banner_as_its_comment_record():
    """rc suite 2026-12-07: the CL file writes one record per line (kind, then JSON), so its comment record never read
    as a whole-line comment and every CL post was refused (test_pointing). The banner as a comment record before the
    first motion carries it; one after the first motion or none does not."""
    q = [0.0, -1.57, 1.57, -1.57, -1.57, 0.0]
    head = [post.Rec("start", {"name": "p"}), post.Rec("comment", {"text": A})]
    moves = [post.Rec("movej", {"q": q}), post.Rec("end")]
    assert post.alpha_refusal([post.write(head + moves, "cl")]) == ""
    assert post.alpha_refusal([post.write(head[:1] + moves, "cl")])
    late = head[:1] + moves[:1] + head[1:] + moves[1:]
    assert post.alpha_refusal([post.write(late, "cl")]) and post.carries_alpha(post.write(late, "cl"), False)
