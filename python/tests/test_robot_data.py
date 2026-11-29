# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Robot data against the makers' documents (docs/ROBOT_DATA.md): every library descriptor and every shipped cell
has a maker record; no robot has a speed of zero; a descriptor's maker values reach the URDF lithocam loads."""
import csv
import importlib.util
import warnings
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from lithocam import robotlib
from lithocam.robotlib import lint as rlint

ROOT = Path(__file__).resolve().parents[2]
CELLS = ROOT / "cells"
STATUS = {"verified", "verified in part", "not verified"}
DOC_KEYS = {"title", "number", "revision", "date", "page", "url"}


def _cell_names():
    return sorted(p.stem for p in CELLS.glob("*.urdf"))


def _maker_module():
    spec = importlib.util.spec_from_file_location("robot_maker_data", str(ROOT / "python" / "tools" /
                                                                        "robot_maker_data.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("rid", robotlib.ids())
def test_every_descriptor_has_a_maker_record(rid):
    d = robotlib.get(rid)
    m = d.get("maker_data")
    assert m is not None, "{}: no maker_data record".format(rid)
    assert m["status"] in STATUS and m["variant"] and m["date_checked"] == "2026-11-24"
    if m["status"] != "not verified" or m.get("basis"):
        assert m["documents"], "{}: status {} with no maker document".format(rid, m["status"])
    for doc in m["documents"]:
        assert DOC_KEYS <= set(doc), doc
    if m["status"] != "verified":            # what is not verified is said, axis by axis
        assert m.get("axis_notes"), "{}: {} without axis notes".format(rid, m["status"])
    assert m.get("cable_options"), "{}: say what the documents state about cable or dress pack options".format(rid)
    # the source values are kept where a maker value replaced them, and only there
    up = m.get("upstream_limits")
    if up is not None:
        assert [j["name"] for j in up] == [j["name"] for j in d["joint_limits"]] and up != d["joint_limits"]


def test_every_library_robot_is_in_the_maker_table():
    assert set(_maker_module().MAKER) == set(robotlib.ids())


def test_every_shipped_cell_has_a_maker_record_matching_its_urdf():
    data = json.loads((CELLS / "maker_data.json").read_text(encoding="utf-8"))
    assert set(data["cells"]) == set(_cell_names())
    for name, rec in data["cells"].items():
        assert rec["status"] in STATUS and rec["variant"] and rec["documents"], name
        for doc in rec["documents"]:
            assert DOC_KEYS <= set(doc), (name, doc)
        root = ET.parse(CELLS / (name + ".urdf")).getroot()
        urdf = {j.get("name"): j.find("limit") for j in root.findall("joint") if j.get("type") == "revolute"}
        assert [j["name"] for j in rec["joint_limits"]] == list(urdf), name
        for j in rec["joint_limits"]:
            lim = urdf[j["name"]]
            assert [float(lim.get(k)) for k in ("lower", "upper", "velocity")] == \
                [j["lower"], j["upper"], j["velocity"]], (name, j["name"])


@pytest.mark.parametrize("name,joint,lower,upper,speed", [
    # the corrected shipped values (deg, deg/s), read from the maker documents named in cells/maker_data.json
    ("kr120", "joint_a2", -140, -5, 130), ("kr120", "joint_a3", -120, 155, 120), ("kr120", "joint_a5", -125, 125, 258),
    ("kr120", "joint_a6", -350, 350, 284), ("kr500_r2830_mt", "joint_a1", -185, 185, 45),
    ("kr480_r3330_mt", "joint_a3", -100, 144, 45), ("ur10e", "elbow_joint", -160, 160, 180),
    ("irb6700", "joint_6", -360, 360, 210),
])
def test_shipped_cells_hold_the_maker_values(name, joint, lower, upper, speed):
    lim = ET.parse(CELLS / (name + ".urdf")).getroot().find("joint[@name='{}']/limit".format(joint))
    got = [math.degrees(float(lim.get(k))) for k in ("lower", "upper", "velocity")]
    assert got == pytest.approx([lower, upper, speed], abs=1e-4)


def test_no_library_robot_has_a_zero_speed():
    for rid in robotlib.ids():
        for j in robotlib.get(rid)["joint_limits"]:
            assert j["velocity"] is None or j["velocity"] > 0, (rid, j["name"])


def test_a_zero_speed_is_an_error_in_the_descriptor_and_in_the_urdf():
    d = robotlib.get("kuka_kr16_2")
    d["joint_limits"][0]["velocity"] = 0.0
    assert any("speed of zero" in e for e in robotlib.validate(d))
    urdf = ("<robot name='x'><link name='a'/><link name='b'/><joint name='j' type='revolute'><parent link='a'/>"
            "<child link='b'/><axis xyz='0 0 1'/><limit lower='-1' upper='1' effort='1' velocity='{}'/></joint></robot>")
    bad = [f for f in rlint.lint_text(urdf.format(0)) if f.code == "L-LIMIT-VEL"]
    assert bad and bad[0].severity == "error"
    assert not [f for f in rlint.lint_text(urdf.format(1.5)) if f.code == "L-LIMIT-VEL"]


def test_descriptor_limits_reach_the_loaded_urdf():
    """normalise_urdf writes the descriptor's (maker) limits over the source's; a continuous joint given a range
    becomes revolute; joints whose values agree are left as the source wrote them."""
    src = ("<robot name='s'><link name='base_link'/><link name='l1'/><link name='l2'/>"
           "<joint name='j1' type='revolute'><parent link='base_link'/><child link='l1'/><axis xyz='0 0 1'/>"
           "<limit lower='-3.0' upper='3.0' effort='1' velocity='30'/></joint>"
           "<joint name='j2' type='continuous'><parent link='l1'/><child link='l2'/><axis xyz='0 1 0'/></joint></robot>")
    d = {"id": "t", "name": "t", "source": {"files": [], "repo": "https://github.com/a/b", "commit": "0" * 40,
                                           "urdf": "x.urdf"},
         "licence": {"spdx": "MIT"}, "kinematics": {"tip_link": "l2"},
         "joint_limits": [{"name": "j1", "lower": -2.0, "upper": 2.0, "velocity": 0.5},
                          {"name": "j2", "lower": -1.0, "upper": 1.5, "velocity": None}]}
    root = ET.fromstring(robotlib.normalise_urdf(d, src).split("\n", 2)[2])
    j1, j2 = root.find("joint[@name='j1']"), root.find("joint[@name='j2']")
    assert [float(j1.find("limit").get(k)) for k in ("lower", "upper", "velocity")] == [-2.0, 2.0, 0.5]
    assert j2.get("type") == "revolute"
    assert [float(j2.find("limit").get(k)) for k in ("lower", "upper")] == [-1.0, 1.5]
    same = dict(d, joint_limits=[{"name": "j1", "lower": -3.0, "upper": 3.0, "velocity": 30.0}])
    assert "lower='-3.0'" in src and 'lower="-3.0"' in robotlib.normalise_urdf(same, src)


def test_robot_data_page_lists_every_robot():
    text = (ROOT / "docs" / "ROBOT_DATA.md").read_text(encoding="utf-8")
    for rid in robotlib.ids() + _cell_names():
        assert re.search(r"`{}`".format(re.escape(rid)), text), rid


# tests/data/robot_corrections.csv: the 89 values corrected on 2026-11-25 (copy of
# outputs/2026-11-24/robot_limits/CORRECTIONS.csv), each with the maker document and page it was read from. The
# Comau rows name their own catalogue column (NJ-220-2.7 on PDF page 4, NS-16-1.65 on PDF page 3).
CORRECTIONS = Path(__file__).resolve().parent / "data" / "robot_corrections.csv"


def _corrections():
    with CORRECTIONS.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _library_value(row) -> float:
    """The value lithocam holds now for the row's robot, axis and field, in the row's unit (deg or deg/s)."""
    path = row["file"].split(" ")[0]
    if path.startswith("cells/"):
        lim = ET.parse(ROOT / path).getroot().find("joint[@name='{}']/limit".format(row["axis"]))
        assert lim is not None, (path, row["axis"])
        v = float(lim.get(row["field"]))
    else:
        assert Path(path).stem == row["robot"], path
        joints = {j["name"]: j for j in robotlib.get(row["robot"])["joint_limits"]}
        v = joints[row["axis"]][row["field"]]
    return math.degrees(v)


def test_the_corrections_table_is_complete():
    rows = _corrections()
    assert len(rows) == 89
    assert len({(r["robot"], r["axis"], r["field"]) for r in rows}) == 89
    for r in rows:
        assert r["field"] in ("lower", "upper", "velocity") and r["unit"] in ("deg", "deg/s"), r
        assert r["maker document"].strip() and r["page"].strip(), r
        assert float(r["old"]) != float(r["new"]), r
        if r["robot"].startswith("comau_"):
            col = {"comau_nj220_foundry": "NJ-220-2.7", "comau_ns16hand": "NS-16-1.65"}[r["robot"]]
            assert "column " + col in r["page"] and r["page"].count("column") == 1, r


@pytest.mark.parametrize("row", _corrections(), ids=lambda r: "{}-{}-{}".format(r["robot"], r["axis"], r["field"]))
def test_every_corrected_value_is_in_the_library(row):
    """The shipped cell URDF or the library descriptor holds the corrected value, not the old one."""
    assert _library_value(row) == pytest.approx(float(row["new"]), abs=1e-3), \
        "{} {} {}: maker value {} {} ({}, {})".format(row["robot"], row["axis"], row["field"], row["new"], row["unit"],
                                                     row["maker document"], row["page"])


def test_known_unverified_is_every_not_verified_robot():
    assert set(robotlib.KNOWN_UNVERIFIED) == {r for r in robotlib.ids()
                                             if robotlib.get(r)["maker_data"]["status"] == "not verified"}


@pytest.mark.parametrize("rid", sorted(robotlib.KNOWN_UNVERIFIED))
@pytest.mark.xfail(strict=True, reason="no maker document confirms this robot's ranges and speeds (KNOWN_UNVERIFIED)")
def test_unverified_robot_is_verified(rid):
    """Passes (and so fails strict) once a maker document is recorded: then take the robot off KNOWN_UNVERIFIED."""
    assert robotlib.get(rid)["maker_data"]["status"] == "verified"


@pytest.mark.parametrize("rid", sorted(robotlib.UNSETTLED_RANGES))
def test_unsettled_ranges_are_the_ones_the_maker_record_names(rid):
    d = robotlib.get(rid)
    names = {j["name"] for j in d["joint_limits"]}
    notes = " ".join(d["maker_data"]["axis_notes"])
    for j in robotlib.UNSETTLED_RANGES[rid]:
        assert j in names, (rid, j)
        assert re.search(r"{}: convention not established".format(re.escape(j)), notes), (rid, j)


@pytest.mark.parametrize("rid", sorted(robotlib.UNSETTLED_RANGES))
@pytest.mark.xfail(strict=True, reason="joint convention against the maker drawing not established (UNSETTLED_RANGES)")
def test_unsettled_range_is_settled(rid):
    notes = " ".join(robotlib.get(rid)["maker_data"]["axis_notes"])
    assert "convention not established" not in notes


def test_loading_an_unverified_robot_warns(monkeypatch):
    pytest.importorskip("numpy", reason="lithocam.studio.kinematics needs numpy")
    from lithocam.studio import kinematics
    monkeypatch.setattr(robotlib, "urdf_path", lambda rid: Path(rid + ".urdf"))
    monkeypatch.setattr(kinematics, "load_urdf", lambda path, tcp: path)
    for rid, words in (("staubli_tx90", "not verified"), ("nachi_mz07", "J2, J3 not settled")):
        with pytest.warns(robotlib.RobotDataWarning, match=words):
            robotlib.load_robot(rid)
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        robotlib.load_robot("kuka_kr16_2")
    assert not [w for w in got if issubclass(w.category, robotlib.RobotDataWarning)]
    assert robotlib.data_warnings("kuka_kr16_2") == []
