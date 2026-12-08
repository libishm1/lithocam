# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""examples/spindles/my_spindle.json, the template a user copies for a milling head (docs/SPINDLE_TEMPLATE.md).

It loads with spindles.from_dict, passes the existing checks (the stated-mass check, the end-effector validator), is the
same as its commented twin, and every value in it is an EXAMPLE: the cell checklist marks the spindle EXAMPLE and the
machine post is refused until the user's own source replaces the word EXAMPLE. Planted fault: a template whose source
does not say EXAMPLE would let a machine post through."""
import json
import re
from pathlib import Path

import pytest

from lithocam import endeffector
from lithocam.studio import cell_setup as cs, cog, program, spindles
from test_cell_setup import comments, post_gate, ready_station

EX = Path(__file__).resolve().parents[2] / "examples" / "spindles"
PLAIN, COMMENTED = EX / "my_spindle.json", EX / "my_spindle.commented.jsonc"


def _plain():
    return json.loads(PLAIN.read_text(encoding="utf-8"))


def test_the_template_loads_with_from_dict_and_every_field_is_a_spindle_field():
    d = _plain()
    sp = spindles.from_dict(d)
    assert sp.id == "my_spindle" and sp.collet == "ER20"
    assert set(d) <= set(spindles.to_dict(sp))
    # every geometry field of the plain stack is in the file, so the user sees each one
    for k in ("plate_thickness", "plate_diameter", "body_diameter", "body_length", "nose_diameter", "nose_length",
              "axis_offset", "collet", "max_collet_mm", "max_rpm", "power_w", "mass_kg", "control", "source"):
        assert k in d, k
    assert sp.gauge() == pytest.approx(d["plate_thickness"] + d["body_length"] + d["nose_length"])
    assert all(float(d[k]) > 0 for k in ("plate_thickness", "plate_diameter", "body_diameter", "body_length",
                                         "nose_diameter", "nose_length", "max_collet_mm"))


def test_the_template_passes_the_existing_checks():
    sp = spindles.from_dict(_plain())
    assert cog._payload_problems(sp, None, None) == []            # mass not stated (0) is no problem; it is not a value
    ee = endeffector.from_dict(endeffector.from_spindle(sp))       # the spindle as an end-effector file: schema, then rules
    rep = endeffector.validate(ee)
    assert rep.ok, rep.errors


def _strip(text):
    return "\n".join(re.sub(r"\s//.*$|^//.*$", "", ln) for ln in text.splitlines())


def test_the_commented_twin_is_the_same_file_with_a_note_on_every_field():
    text = COMMENTED.read_text(encoding="utf-8")
    assert json.loads(_strip(text)) == _plain()
    for ln in text.splitlines():
        m = re.match(r'\s+"(\w+)":', ln)
        if m and m.group(1) != "source":
            assert "//" in ln, m.group(1)
    for ln in text.splitlines():
        assert "\u2014" not in ln and "\u2013" not in ln            # no dashes of the long kind


def test_every_value_is_an_example_and_machine_posts_stay_blocked():
    d = _plain()
    assert d["source"].startswith("EXAMPLE") and "data sheet" in d["source"] and "Replace" in d["source"]
    assert d["name"].startswith("EXAMPLE") and d["control"].startswith("EXAMPLE")
    assert d["max_rpm"] == d["power_w"] == d["mass_kg"] == 0.0     # no invented speed, power or mass
    st = ready_station()
    st.spindle = d
    it = {i.key: i for i in cs.checklist(st)}["spindle"]
    assert it.state == cs.EXAMPLE and it.blocks
    with pytest.raises(program.PostRefused, match="Spindle and end effector: EXAMPLE value"):
        post_gate(st)
    head = comments(post_gate(st, sim=True))
    assert any(t.startswith("SIMULATION ONLY") for t in head)
    # only the user's own source frees it: the same values with a source of their own are ready
    st.spindle = dict(d, source="data sheet HEAD-1 2026-12-07, measured by the user")
    it = {i.key: i for i in cs.checklist(st)}["spindle"]
    assert it.state == cs.READY
    st.spindle = dict(d, source="  example size")                  # any case or spacing still blocks
    assert {i.key: i for i in cs.checklist(st)}["spindle"].state == cs.EXAMPLE