# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Encoding of posted programs (round 7, decision 1; audit 2026-12-06 round 5 item 2).

Program names and identifiers are ASCII in every dialect, else the post is refused with the reason. Comment and
message text is written in ASCII (degree sign as "deg", accented letters as their base letter); motion is unchanged
and each changed comment is logged in the warnings. The writers give LF line ends; progwrite writes the bytes
exactly and reads them back (test_progwrite)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_post_gcode import machine, recs_from  # noqa: E402
from test_posts_compat import fixture  # noqa: E402

from lithocam import post, posts_compat  # noqa: E402

ROBOT = ("urscript", "krl", "rapid")
NAMES = {"urscript": "URScript", "krl": "KRL", "rapid": "RAPID", "gcode": "G-code"}


def _robot(name="fixture", comment="fixture: joint and linear moves", **extra):
    recs = fixture()
    recs[0] = post.Rec("start", dict(recs[0].data, name=name))
    recs[1] = post.Rec("comment", {"text": comment})
    for k, v in extra.items():
        recs.insert(2, post.Rec(k, v))
    return recs


def _gcode(name="t", comment="cut"):
    g = recs_from([([0, 0, 0], [0, 0, 1], False), ([10, 0, 0], [0, 0, 1], True)])
    g[0] = post.Rec("start", {"name": name})
    g.insert(1, post.Rec("comment", {"text": comment}))
    return g


def _texts(dialect, recs, warn):
    if dialect == "gcode":
        return post.write_files(recs, "gcode", machine=machine("generic_3axis.json"), warnings=warn)
    return post.write_files(recs, dialect, warnings=warn, allow_unknown_payload=True) + \
        [post.write(recs, dialect, allow_unknown_payload=True)]


def test_ascii_text_names_the_letters():
    assert post.ascii_text("90° café") == "90deg cafe"
    assert post.ascii_text("Ø 12 ± 0.1 mm, Straße, 中") == "O 12 +/- 0.1 mm, Strasse, ?"
    assert post.ascii_text("plain") == "plain"


@pytest.mark.parametrize("dialect", ROBOT + ("gcode",))
def test_a_non_ascii_program_name_is_refused(dialect):
    recs = _gcode("pièce") if dialect == "gcode" else _robot("pièce")
    why = "program name 'pièce' must be ASCII for {}".format(NAMES[dialect])
    with pytest.raises(ValueError, match=why):
        _texts(dialect, recs, [])
    if dialect == "gcode":
        with pytest.raises(post.GcodeError, match=why):
            post.write(recs, "gcode", machine=machine("generic_3axis.json"))


@pytest.mark.parametrize("dialect", ROBOT + ("gcode",))
def test_comments_are_written_in_ascii_and_logged(dialect):
    recs = _gcode(comment="90° café") if dialect == "gcode" else _robot(comment="90° café")
    plain = _gcode(comment="90deg cafe") if dialect == "gcode" else _robot(comment="90deg cafe")
    warn = []
    texts = _texts(dialect, recs, warn)
    for t in texts:
        assert t.isascii() and "\r" not in t and "90deg cafe" in t, t[:300]
    assert texts == _texts(dialect, plain, [])          # only the comment changed: same motion, same bytes
    assert "comment written in ASCII for {}: '90° café' as '90deg cafe'".format(NAMES[dialect]) in warn


@pytest.mark.parametrize("dialect", ROBOT)
def test_an_operator_message_is_written_in_ascii(dialect):
    recs = _robot(pause={"seconds": -1, "text": "turn the block 90°, then continue"})
    t = post.write(recs, dialect, allow_unknown_payload=True)
    assert t.isascii() and "turn the block 90deg, then continue" in t


def test_a_non_ascii_identifier_is_refused():
    recs = fixture()
    recs[2] = post.Rec("tool", dict(recs[2].data, id="Fräse"))
    with pytest.raises(ValueError, match="outside a comment or a string; identifiers .* must be ASCII"):
        post.write(recs, "rapid", allow_unknown_payload=True)
    # round 8: an emoji or a zero-width space is not a letter (isalnum() False); it must refuse, never become '_'
    for tid in ("W\U0001F5FF", "W\u200b7"):
        recs[2] = post.Rec("tool", dict(recs[2].data, id=tid))
        with pytest.raises(ValueError, match="outside a comment or a string; identifiers .* must be ASCII"):
            post.write(recs, "rapid", allow_unknown_payload=True)
    with pytest.raises(ValueError, match="line 1 of the KRL program 'DEF pièce\\(\\)' has 'è' outside"):
        post.ascii_program('DEF pièce()\n; café\nEND', "krl")
    assert post.ascii_program('DEF p()\n; café\nMsg("°")\nEND', "krl") == 'DEF p()\n; cafe\nMsg("deg")\nEND'
    assert post.ascii_program("(café) G0 X1 ; °", "gcode") == "(cafe) G0 X1 ; deg"
    with pytest.raises(ValueError, match="must be ASCII"):
        post.ascii_program("(cafe) G0 Xé1", "gcode")


def test_a_plug_in_post_refuses_a_non_ascii_program_name_and_writes_comments_in_ascii():
    with pytest.raises(ValueError, match="program name 'pièce' must be ASCII for kuka_krc4"):
        posts_compat.post_program(_robot("pièce"), "kuka_krc4")
    r = posts_compat.post_program(_robot(comment="90° café"), "kuka_krc4")
    assert all(b.isascii() for b in r.files.values()) and "90deg cafe" in r.text()


@pytest.mark.parametrize("dialect", ("krl", "rapid"))
def test_a_linear_move_without_a_pose_is_refused_not_posted_as_a_joint_move(dialect):
    """Round 8 (claim C3): KRL wrote a movel without a pose as PTP and RAPID as MoveAbsJ, another path than the
    straight line. The record is refused, naming it."""
    recs = fixture()
    recs[5] = post.Rec("movel", {k: v for k, v in recs[5].data.items() if k != "pose"})
    with pytest.raises(post.RecordNotPosted, match=r"record 5 \(movel\) is a linear move without a TCP pose") as e:
        post.write(recs, dialect, allow_unknown_payload=True)
    assert (e.value.index, e.value.kind) == (5, "movel")
