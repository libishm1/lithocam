# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The cost panels of the studio, offscreen Qt (studio.time_ui, studio.problems_ui, studio.ready_ui,
studio.postchecks): the time panel's totals are the existing estimate; one problem of each kind gives the right row
and jump; the "Ready to post?" list says what the studio's Post itself does (same refusals, same questions)."""
import copy
import os
import types

import pytest

from cable_example import EXAMPLE_CABLE, example_cable  # noqa: E402,F401

np = pytest.importorskip("numpy")
pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import controller, estimate as EST, leftovermap as LM, materials, post  # noqa: E402
from lithocam.studio import api, postchecks as PC, problems_ui, process, program, ready_ui, time_ui  # noqa: E402
from lithocam.studio import cost_util as U  # noqa: E402
from lithocam.studio import states as SMod  # noqa: E402

WORK = {"ur10e": [0.55, 0.15, 0.05], "kr120": [1.6, 0.0, 0.3]}



@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    from lithocam.studio import app as A
    A.offscreen_guard()
    return QApplication.instance() or QApplication([])


def _session(tmp, robot):
    from test_studio_api import write_dome_stl
    stl = tmp / "dome_{}.stl".format(robot)
    write_dome_stl(stl)
    s = api.Session(robot, material="granite")
    example_cable(s)        # EXAMPLE cable data (tests/cable_example.py)
    s.load_part(stl, stock_margin=3.0)
    s.set_work_frame(WORK[robot])
    s.add_target("approach", joints=np.degrees(program.HOME[robot]).tolist())
    p = s.program("Main")
    p.add("set_tool", tool="W7")
    p.add("movej", target="approach", speed=20.0)
    p.add("raster", tool="W7", stepover=8.0, feed=600.0)
    p.add("raster", tool="W7", stepover=12.0, feed=900.0)
    p.add("movej", target="approach")
    r = s.simulate("Main")
    assert r.ok, r.summary()
    return s, r


@pytest.fixture(scope="module")
def plans(tmp_path_factory):
    """{robot: (session, result)}: the dome program planned once per robot, without collision checks."""
    tmp = tmp_path_factory.mktemp("cost")
    return {robot: _session(tmp, robot) for robot in ("ur10e", "kr120")}


@pytest.fixture(scope="module")
def windows(qapp):
    """One Studio per robot, made on first use and closed at the end of the module."""
    from lithocam.studio import app as A
    made = {}

    def get(robot):
        if robot not in made:
            w = A.Studio()
            if robot != "ur10e":
                w._set_robot(robot)
            for mod in (time_ui, problems_ui, ready_ui):
                mod.attach(w)
            made[robot] = w
        return made[robot]
    yield get
    for w in made.values():
        for th, _ in w._threads:
            th.quit()
            th.wait(5000)
        w.close()


_POST_DIR = []


def _post_file(name):
    """Where the save dialog of Post points in these tests: a file in a folder of its own. The studio's Post counts
    as Posted only after the file is written (ruling F.7), so the dialog must return a path."""
    import tempfile
    from pathlib import Path
    if not _POST_DIR:
        _POST_DIR.append(Path(tempfile.mkdtemp(prefix="lithocam_cost_post_")))
    return str(_POST_DIR[0] / Path(name).name)


def _load(windows, plans, robot, monkeypatch, checked=False):
    """The window of `robot` holding a fresh copy of its plan. checked=True marks the plan as made with collision
    checks (the test stands in for the collision backend) so that Post has nothing to ask about it."""
    from lithocam.studio import app as A
    s, r = plans[robot]
    w = windows(robot)
    w.station = copy.deepcopy(s.station)
    w.station.robot = robot
    ex = copy.deepcopy(r.expansion)
    prog = w.station.programs[0]
    if checked:
        ex.collisions = True
        ex.key = program.station_key(w.station, prog, True)
    else:
        ex.key = program.station_key(w.station, prog, False)
    w.expansion, w._expanded_prog = ex, prog
    w.stock_run, w.step_feeds, w.leftover, w._posted_key = None, {}, None, None
    w._rebuild_tree()
    w.log.clear()
    # the user chooses a file: Post writes it (and only then is the program Posted)
    monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda _parent, _title, name, *a, **k: (_post_file(name), ""))
    return w, ex, prog


def _post(w, monkeypatch, answer=True):
    """Run the studio's Post. Returns (titles of the questions it asked, posted)."""
    asked = []

    def confirm(title, text):
        asked.append(title)
        return answer
    monkeypatch.setattr(w, "_confirm", confirm)
    w._posted_key = None
    w._post()
    return asked, w._posted_key is not None and w._posted_key == w.expansion.key


def _agree(w, monkeypatch):
    """The ready list against Post: the same questions in the same order, and posted exactly when no row is
    blocked. Returns (rows, asked, posted)."""
    rows = ready_ui.rows_of(w)
    asked, posted = _post(w, monkeypatch)
    want = [r.ask[0] for r in rows if r.state == PC.CHECK and r.ask]
    if any(r.state == PC.BLOCKED for r in rows):
        assert not posted, [(r.key, r.state) for r in rows]
        assert asked == want[:len(asked)]             # Post stops at the refusal; what it asked before is the same
    else:
        assert posted, w.log.toPlainText()
        assert asked == want
    return rows, asked, posted


def _state(rows, key):
    return next(r.state for r in rows if r.key == key)


# ---------------------------------------------------------------- time panel
def test_time_totals_are_the_existing_estimate(plans):
    s, r = plans["ur10e"]
    ex, prog = r.expansion, s.station.programs[0]
    rep = time_ui.report(s.station, ex, prog, None)
    want = EST.estimate(ex.records, "Main", time_ui.limits_of(s.station))
    assert rep.total.seconds == pytest.approx(want.seconds) and rep.total.seconds > 0
    assert rep.total.seconds_stop_go == pytest.approx(want.seconds_stop_go)
    assert rep.total.seconds == pytest.approx(s.estimate("Main")["seconds"])      # what the API reports
    # the steps add up to the total: time, its parts, the path and the counted events
    assert sum(t.seconds for t in rep.steps) + rep.join_s == pytest.approx(want.seconds)
    assert abs(rep.join_s) < 0.02
    assert sum(t.cut_s for t in rep.steps) == pytest.approx(want.motion["cut_s"], abs=0.02)
    assert sum(t.air_s for t in rep.steps) == pytest.approx(want.motion["link_s"] + want.motion["joint_s"], abs=0.02)
    assert sum(t.wait_s for t in rep.steps) == pytest.approx(want.motion["dwell_s"], abs=0.02)
    assert sum(t.seconds_stop_go for t in rep.steps) == pytest.approx(want.seconds_stop_go, abs=0.05)
    assert sum(t.cut_mm for t in rep.steps) == pytest.approx(want.lengths["cut_mm"], abs=0.02)
    assert sum(t.air_mm for t in rep.steps) == pytest.approx(want.lengths["link_mm"], abs=0.02)
    for k, n in want.events.items():
        assert sum(t.events.get(k, 0) for t in rep.steps) == n
    # the two raster steps are rows, each with its own feed; the finer one cuts the longer path
    by = {t.step: t for t in rep.steps}
    assert by[2].feed == 600.0 and by[3].feed == 900.0
    assert by[2].cut_mm > by[3].cut_mm > 0 and by[2].cut_s > by[3].cut_s > 0
    assert "estimate" in by[2].basis.lower() and "600" in by[2].basis and "rapid speed" in by[2].basis
    assert "Limits used" in rep.basis and rep.removed_mm3 is None and by[2].removed_mm3 is None


def test_record_slices_cover_the_records_in_step_order(plans):
    _, r = plans["ur10e"]
    ex = r.expansion
    sl = time_ui.record_slices(ex)
    assert sl[0][1] == 0 and sl[-1][2] == len(ex.records)
    assert all(a[2] == b[1] for a, b in zip(sl, sl[1:]))
    steps = [s for s, _a, _b in sl]
    assert steps == sorted(steps) and {2, 3} <= set(steps)
    # every cutting record lies in the slice of a cutting step
    for step, a, b in sl:
        if any(x.kind == "movel" and x.data.get("cut") for x in ex.records[a:b]):
            assert step in (2, 3)


def test_time_removed_volume_comes_from_the_stock_run(plans):
    s, r = plans["ur10e"]
    ex, prog = r.expansion, s.station.programs[0]
    seg = {st: next(k for k, sg in enumerate(ex.segments) if sg.step == st and sg.feed.any()) for st in (2, 3)}
    cuts = [types.SimpleNamespace(segment=seg[2], removed=1500.0), types.SimpleNamespace(segment=seg[2], removed=500.0),
            types.SimpleNamespace(segment=seg[3], removed=250.0)]
    run = types.SimpleNamespace(steps=cuts, total_removed=2250.0)
    rep = time_ui.report(s.station, ex, prog, None, run)
    by = {t.step: t for t in rep.steps}
    assert by[2].removed_mm3 == 2000.0 and by[3].removed_mm3 == 250.0 and rep.removed_mm3 == 2250.0
    assert sum(t.removed_mm3 or 0.0 for t in rep.steps) == rep.removed_mm3


def test_time_panel_shows_the_report_and_a_click_selects_the_step(qapp, windows, plans, monkeypatch):
    w, ex, prog = _load(windows, plans, "ur10e", monkeypatch)
    time_ui.refresh(w, force=True)
    p = w.time_panel
    rep = p.report
    assert U.fmt_time(rep.total.seconds) in p.total.text() and "estimate" in p.total_word.text()
    assert p.detail.text().startswith("Estimate.") and "Limits used" in p.total.toolTip()
    assert "Cutting" in p.detail.text() and "moving in air" in p.detail.text()
    assert p.table.rowCount() == len(rep.steps) == len(p.bars.rows) == len(p.bars.bars)
    row = next(k for k, t in enumerate(rep.steps) if t.step == 3)
    assert p.table.item(row, 0).text().startswith("Step 4")
    assert p.table.item(row, 1).toolTip() == rep.steps[row].basis
    p.table.cellClicked.emit(row, 0)
    assert w.current_step() is prog.steps[3] and p.bars.current == 3
    p.bars.buttons[2].click()                                      # the step's link beside its bar
    assert w.current_step() is prog.steps[2] and p.bars.current == 2
    assert p.bars.buttons[2].text().startswith("3. ") and p.bars.buttons[2].font().bold()
    assert not p.bars.buttons[3].font().bold() and not p.bars.buttons[2].icon().isNull()      # the step's badge
    from lithocam.studio import catalog
    assert p.bars.bars[row].colour == catalog.CATEGORY_COLOUR[prog.steps[3].spec.category]   # the step's colour
    # the bars: the widths are in the ratio of the times, and the longest step has the longest bar
    rects = p.bars.bar_rects(600.0)
    width = [sum(wd for _n, _x, wd in parts) for parts in rects]
    k = max(range(len(rep.steps)), key=lambda i: rep.steps[i].seconds)
    assert width[k] == pytest.approx(600.0) and width[k] == max(width)
    for i, t in enumerate(rep.steps):
        assert width[i] / width[k] == pytest.approx(t.seconds / rep.steps[k].seconds, abs=1e-6)
        assert [n for n, _x, _w in rects[i]] == ["cut_s", "air_s", "wait_s"]
        assert rects[i][0][2] == pytest.approx(600.0 * t.cut_s / rep.steps[k].seconds)
    assert "cutting" in p.bars.bars[k].accessibleName() and "moving in air" in p.bars.bars[k].accessibleName()
    # selecting a step in the work tree marks its row
    U.select_step(w, 3)
    assert p.bars.current == 3
    # a step that spends more than a third of its time in air gets a line with a jump
    airy = [t for t in rep.steps if t.step >= 0 and t.cut_s > 0 and t.air_s > t.seconds / 3]
    assert p.hint.isHidden() == (not airy)
    if airy:
        assert "more than a third of its time moving in air" in p.hint.text()
    # the panel names its program; on a narrow panel the bars and the numbers take turns
    assert p.program.text() == "Program 'Main'."
    assert p.fit(1200) is False and not p.table.isHidden() and not p._bars_area.isHidden() and p.toggle.isHidden()
    assert p.fit(700) is True and p.table.isHidden() and not p._bars_area.isHidden() and not p.toggle.isHidden()
    p._numbers_wanted = True
    assert p.fit(700) is True and not p.table.isHidden() and p._bars_area.isHidden()
    assert p.toggle.text() == "Show the bars"
    p._numbers_wanted = False
    p.fit(1200)
    # the bars, the names and the times fit a narrow panel: a long name is shortened, the full one is in the tooltip
    assert p.bars.minimumSizeHint().width() <= 560
    assert all(b.toolTip().split("\n")[0].startswith("{}. ".format(s + 1)) for s, b in p.bars.buttons.items()
               if s >= 0)
    # no result: the panel says so
    w.expansion = None
    time_ui.refresh(w, force=True)
    assert p.total.text() == "No estimate yet" and p.table.rowCount() == 0 and not p.bars.bars


# ---------------------------------------------------------------- problem list
def _leftover_map(coarse=False):
    """A two-triangle leftover map: a gouge of 4 T at (10, 10, 5) and stock of 30 T left at (40, 40, 8). coarse: the
    stock cell is 10 T, too coarse to confirm anything at this stage."""
    T_, bands = LM.stage_bands(None, "finish")
    gouge_mm, cell = 4 * T_, (10 * T_ if coarse else T_ / 2)
    tris = np.array([[[10.0, 10, 5], [12, 10, 5], [10, 12, 5]], [[40.0, 40, 8], [42, 40, 8], [40, 42, 8]]])
    values = np.array([[-gouge_mm, 0.0, 0.0], [T_ * 30, 0.0, 0.0]])
    lm = LM.LeftoverMap(tris, values, bands, "finish", T_, "test", cell, 50.0, 1.0, 1.0, "test")
    for b in bands:
        b.samples, b.share, b.area_mm2 = 0, 0.0, 0.0
    idx = lm.band_index(values)
    for k in idx.ravel():
        bands[int(k)].samples += 1
    for k in (int(idx[0, 0]), int(idx[1, 0])):
        bands[k].share, bands[k].area_mm2 = 0.5, 2.0
    lm.issues.append({"severity": "error", "code": "LEFTOVER_GOUGE", "value": gouge_mm, "limit": T_,
                      "message": "gouge beyond the finish tolerance: up to {:.3f} mm into the part".format(gouge_mm)})
    return lm


def _synthetic(plans):
    """The UR plan with one problem of each kind written into a copy of it."""
    s, r = plans["ur10e"]
    st = copy.deepcopy(s.station)
    prog = st.programs[0]
    ex = copy.deepcopy(r.expansion)
    k3 = next(k for k, sg in enumerate(ex.segments) if sg.step == 3 and sg.feed.sum() > 12)
    ex.segments[k3].ok[5:9] = False                                   # 4 samples in a row, in a cut
    link = "step 3: raster: link 12 -> 20: link refused (not posted): tier 1: the direct move collides | " \
           "tier 3: no path found in 400 extends"
    ex.errors.append(link)
    ex.messages.append("step 4: 4 of 80 points unreachable, at a singularity or colliding")
    ex.messages.append("step 3: edge 2 pass 1 left uncut: the blade does not reach")
    ex.messages.append("WARNING: turntable E1 e1_speed_deg_s are PLACEHOLDER values (e1_speed_deg_s 30): set them "
                       "for your cell")
    ex.typed_issues.append(program.Issue("CHORD_GOUGE", "error", 2, "7 posted cutting moves enter the part by more "
                                         "than the chord tolerance 0.05 mm (deepest 0.310 mm)", 0.31, 0.05))
    for rec in ex.records:
        if rec.kind == "tool":
            rec.data.update(mass=7.5, cog=[0.0, 0.0, 120.0], cog_case="placeholder")
    feeds = {id(prog.steps[2]): process.StepFeed(2, 600.0, 9000.0, 1000.0, 500.0,
                                                 materials.FeedLimit(400.0, "power"))}
    at = int(U.sample_starts(ex)[k3])
    return st, prog, ex, feeds, (at + 5, at + 8), link


def test_one_problem_of_each_kind_gives_the_right_rows(plans):
    st, prog, ex, feeds, span, link = _synthetic(plans)
    lm = _leftover_map()
    rows = problems_ui.collect(st, prog, ex, None, None, feeds, lm, "rapid")
    by = {}
    for p in rows:
        by.setdefault(p.kind, []).append(p)
    assert set(by) >= {"refused_link", "unreachable", "feed_over", "gouge", "uncut", "placeholder"}

    p = by["refused_link"][0]
    assert p.severity == problems_ui.STOPS and p.step == 2 and p.detail == link
    assert p.title == "A move between two cuts was refused" and p.state == "blocked"
    assert p.where == "between cut move 11 and cut move 21" and "no path found in 400 extends" in p.fact
    assert p.numbers["from_move"] == 11 and p.numbers["to_move"] == 21
    assert "direct move (the direct move collides)" in p.numbers["tried"]

    p = by["unreachable"][0]
    assert p.step == 3 and p.severity == problems_ui.ASKS and p.span == span and p.sample == span[0]
    assert p.numbers["count"] == 4 and p.numbers["cutting"] is True
    assert p.title == "4 points out of reach or touching" and p.state == "check"
    assert "while cutting" in p.where and "points" in p.where
    assert "4 of 80 points unreachable" in p.fact                      # the recorded cause of that step

    p = by["feed_over"][0]
    assert p.step == 2 and p.severity == problems_ui.ADVICE
    assert p.numbers["feed_mm_min"] == 600.0 and p.numbers["limit_mm_min"] == 400.0
    assert p.numbers["over_percent"] == pytest.approx(50.0)
    assert p.title == "Feed is 50 % over the power limit" and "600 mm/min" in p.fact and "400 mm/min" in p.fact

    chord = next(q for q in by["gouge"] if q.numbers.get("code") == "CHORD_GOUGE")
    assert chord.step == 2 and chord.severity == problems_ui.STOPS and "0.310 mm" in chord.text
    assert chord.numbers["limit_mm"] == 0.05
    left = next(q for q in by["gouge"] if "depth_mm" in q.numbers and "code" not in q.numbers)
    assert left.severity == problems_ui.STOPS and left.numbers["depth_mm"] == pytest.approx(4 * left.numbers["limit_mm"])
    assert left.point_mm == (10.0, 10.0, 5.0)                          # the deepest sample of the map

    patch = next(q for q in by["uncut"] if q.point_mm is not None)
    assert patch.point_mm == (40.0, 40.0, 8.0) and patch.numbers["share_percent"] == pytest.approx(50.0)
    assert any("left uncut" in q.detail and q.step == 2 for q in by["uncut"])

    titles = [q.title for q in by["placeholder"]]
    assert "Centre of gravity is a placeholder" in titles and "A value is a placeholder" in titles
    assert any("W7" in q.fact for q in by["placeholder"]) and any("E1" in q.fact for q in by["placeholder"])
    assert all(q.severity == problems_ui.ASKS for q in by["placeholder"])
    assert not any("Centre of gravity" in q.title for q in problems_ui.collect(st, prog, ex, dialect="urscript"))
    # plain words: no planner jargon in what the rows say
    for q in rows:
        for word in ("tier", "sample", "expansion", " IK"):
            assert word not in q.title and word not in q.where, (word, q.title, q.where)

    # every kind says what the user can do, and the repair extension point proposes nothing yet
    for q in rows:
        assert q.actions and problems_ui.repair_suggestions(q) == []
        assert len(q.title.split()) <= 8, q.title                       # a short title
    # only the fixes of the row: the controller generation row offers the generation, nothing else
    gen = problems_ui.Problem("placeholder", problems_ui.STOPS, None, "The controller generation is not chosen")
    assert [f.place for f in problems_ui.fixes_of(gen)] == [("station", {"name": "ctl_generation"})]
    assert problems_ui.fixes_of(gen)[0].text.endswith("Station page, Advanced: controller limits, Controller "
                                                      "generation.")
    weight = next(q for q in by["placeholder"] if q.title.startswith("Centre of gravity"))
    assert [f.place[0] for f in problems_ui.fixes_of(weight)] == ["tools_load", "spindle"]
    for q in rows:                                                      # no fix weakens a check of Post
        for f in problems_ui.fixes_of(q):
            assert not any(w in f.text.lower() for w in ("anyway", "skip", "ignore", "accept", "untick"))
    # sorted by severity; grouped by step with the worst group first
    assert [q.severity for q in rows] == sorted(q.severity for q in rows)
    groups = problems_ui.grouped(rows)
    assert [g[1][0].severity for g in groups] == sorted(g[1][0].severity for g in groups)
    assert all(len({q.step for q in g[1]}) == 1 for g in groups)
    assert all([q.severity for q in g[1]] == sorted(q.severity for q in g[1]) for g in groups)
    # a coarse stock cell cannot confirm the gouge: it does not stop posting, as the post gate says
    coarse = problems_ui.collect(st, prog, ex, leftover=_leftover_map(coarse=True))
    g = next(q for q in coarse if q.kind == "gouge" and "code" not in q.numbers)
    assert g.severity == problems_ui.ASKS and not LM.post_gate(_leftover_map(coarse=True))["blocks"]


def test_problem_rows_jump_to_the_step_and_the_place(qapp, windows, plans, monkeypatch):
    w, _ex, _prog = _load(windows, plans, "ur10e", monkeypatch)
    st, prog, ex, feeds, span, _link = _synthetic(plans)
    w.station, w._expanded_prog = st, prog
    w._rebuild_tree()
    monkeypatch.setattr(w, "_post", lambda *a, **k: None)             # the preview after Generate is not under test
    w._show_loaded(ex, prog=prog)                                     # the result on screen: path, simulation bar
    w.step_feeds = feeds
    w.leftover = _leftover_map()
    problems_ui.refresh(w, force=True)
    p = w.problems_panel
    nb, nc = problems_ui.counts(p.problems)
    assert p.head.text() == "{} blocked, {} to check".format(nb, nc) and nb >= 2 and nc >= 3
    assert len(p.cards) == len(p.problems)
    # the first row is blocked and open; every row has a mark and a word at the left, a short title, what happened
    # and where, and How to fix as a numbered list with an Open link for every place that can be opened
    assert p.cards[0].state == "blocked" and p.cards[0].word.text() == "Blocked" and p.cards[0].expanded
    assert sum(1 for c in p.cards if c.expanded) == 1                  # the others show the title and one sentence
    for card, q in zip(p.cards, p.shown):
        assert card.word.text() == {"blocked": "Blocked", "check": "Check"}[q.state]
        assert card.title_text == q.title and card.where_text.startswith(("Step ", "Whole program"))
        first = card.layout().itemAt(0).layout()                       # the row starts with the mark and the word
        assert first is not None and first.itemAt(1).widget() is card.word
        fx = problems_ui.fixes_of(q, w)
        assert card.fix_texts == [f.text for f in fx] and card.fixes_text == ""
        assert [b is not None for b in card.fix_links] == [f.place is not None for f in fx]
        assert card.link.text() == "Show" and card.accessibleName().startswith(card.word.text())
    blocked = [q for q in p.shown if q.state == "blocked"]
    assert p.shown[:len(blocked)] == blocked or p.shown.index(blocked[-1]) < len(p.shown)   # Blocked groups first
    # the points out of reach: the step is selected, the bar is on the first point, the camera is on the place
    un = next(q for q in p.problems if q.kind == "unreachable")
    w.view.win.center = np.array([9.0, 9.0, 9.0])
    done = p.jump_to(un)
    assert done == {"step": True, "sample": span[0], "framed": True}
    assert w.current_step() is prog.steps[3] and w.sim.value() == span[0] and not w.btn_play.isChecked()
    pts = U.sample_points(ex, *span)
    # framed from outside: the place and the robot's pose at it (padded), the camera outside that box
    both = np.vstack([pts, U.robot_points(w, span[0])])
    lo, hi = both.min(0) - U.ROBOT_PAD_M, both.max(0) + U.ROBOT_PAD_M
    assert np.allclose(w.view.win.center, (lo + hi) / 2, atol=1e-9)
    from lithocam.studio import view3d as V
    eye = V.eye_position(w.view.win.center, w.view.win.yaw, w.view.win.pitch, w.view.win.dist)
    assert not np.all((eye > lo) & (eye < hi))
    # the leftover gouge has no step: the camera goes to its place on the part
    left = next(q for q in p.problems if q.kind == "gouge" and q.point_mm is not None)
    done = p.jump_to(left)
    W = w._scene_work()
    assert done["framed"] and np.allclose(w.view.win.center, W[:3, :3] @ (np.array(left.point_mm) / 1000) + W[:3, 3])
    # a click on the row, its Show link and Enter on the row all make the same jump
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    card = p.card_of(un)
    assert any(t.startswith("Move the work frame") for t in card.fix_texts) and "Step 4" in card.where_text
    for act in (lambda: QTest.mouseClick(card, Qt.LeftButton), card.link.click,
                lambda: QTest.keyClick(card, Qt.Key_Return), lambda: QTest.keyClick(card, Qt.Key_Space)):
        w.sim.setValue(0)
        act()
        assert w.sim.value() == span[0]
    # How to fix: every line with a place opens it, with the focus on its control (no place is invented)
    w.resize(1600, 1000)
    w.show()                                                          # a hidden toolbar control takes no focus
    qapp.processEvents()
    for q in list(p.shown):
        for f in problems_ui.fixes_of(q, w):
            if f.place is not None:
                got = problems_ui.open_fix(w, q, f)
                assert got is not None and w.focusWidget() in (got, got.focusProxy()), (q.kind, f.text)
    # the Open link of the row's line: the Station page, the focus on Work frame x; the row stays selected and
    # open, and the Problems tab brings it back with the focus on it
    problems_ui.refresh(w, force=True)
    card = p.card_of(next(q for q in p.shown if q.kind == "unreachable"))
    card.set_expanded(True)
    k = next(i for i, t in enumerate(card.fix_texts) if t.startswith("Move the work frame"))
    card.fix_links[k].click()
    assert w.tree.currentItem() is w.tree.topLevelItem(0) and p.last_fix is not None
    assert w.focusWidget() in (p.last_fix, p.last_fix.focusProxy())
    assert "Back to the problem" in w.statusBar().currentMessage()
    qapp.processEvents()
    w.show_problems()
    assert w.bottom_tabs.currentWidget() is p and p.current is not None and p.current.kind == "unreachable"
    back = p.card_of(next(q for q in p.shown if q.key == p.current.key))
    assert back.selected and back.expanded and w.focusWidget() is back
    w.hide()
    # a repair feature that returns fixes gets them shown in the row; without one the line is absent
    monkeypatch.setattr(problems_ui, "repair_suggestions",
                        lambda q: [types.SimpleNamespace(text="Back out 20 mm first"),
                                   types.SimpleNamespace(text="Turn the table 6 deg")] if q.kind == "refused_link"
                        else [])
    problems_ui.refresh(w, force=True)
    link = next(q for q in p.problems if q.kind == "refused_link")
    assert p.card_of(link).fixes_text.startswith("Fixes that pass every check: Back out 20 mm first")
    assert "Turn the table 6 deg" in p.card_of(link).fixes_text
    assert all(c.fixes_text == "" for c, q in zip(p.cards, p.shown) if q.kind != "refused_link")
    w.btn_play.setChecked(False)
    # the list names its program
    assert p.program.text() == "Program 'Main'."
    # a Check row can be accepted: it stays, marked Accepted, after the open rows; a Blocked row cannot
    monkeypatch.setattr(problems_ui, "repair_suggestions", lambda q: [])
    problems_ui.refresh(w, force=True)
    un = next(q for q in p.problems if q.kind == "unreachable")
    blocked = next(q for q in p.problems if q.severity == problems_ui.STOPS)
    nb0, nc0 = problems_ui.counts(p.problems)
    assert p.card_of(un).link2.text() == "Accept" and p.card_of(blocked).link2 is None
    assert p.accept(blocked) is False and not blocked.accepted
    before = [(r.key, r.state) for r in ready_ui.rows(w, write=False)]
    p.card_of(un).link2.click()
    un = next(q for q in p.problems if q.kind == "unreachable")
    assert un.accepted and un.state == "accepted" and p.card_of(un).word.text() == "Accepted"
    assert p.card_of(un).link2.text() == "Undo accept"
    assert problems_ui.counts(p.problems) == (nb0, nc0 - 1) and p.head.text().endswith("1 accepted")
    assert p.shown[-1] is un or all(q.accepted for q in p.shown[p.shown.index(un):] if q.step == un.step)
    assert [(r.key, r.state) for r in ready_ui.rows(w, write=False)] == before      # the post gate is unchanged
    problems_ui.refresh(w, force=True)                                 # the mark is kept with the result
    assert next(q for q in p.problems if q.kind == "unreachable").accepted
    assert w.expansion.stats["accepted_problems"]
    p.card_of(next(q for q in p.problems if q.kind == "unreachable")).link2.click()
    assert not next(q for q in p.problems if q.kind == "unreachable").accepted
    # no problems and no result have their own words
    p.show_problems([])
    assert p.head.text() == "No problems" and not p.cards
    p.show_problems([], have_result=False)
    assert p.head.text() == "No result yet"


# ---------------------------------------------------------------- ready to post
def test_ready_list_agrees_with_post_when_all_is_ready(qapp, windows, plans, monkeypatch):
    w, _ex, _prog = _load(windows, plans, "ur10e", monkeypatch, checked=True)
    rows, asked, posted = _agree(w, monkeypatch)
    assert posted and asked == [] and all(r.state == PC.READY for r in rows)
    assert PC.summary(rows) == (PC.READY, "Ready to post")
    assert "joint targets: PASS" in next(r.reason for r in rows if r.key == "write")
    assert "No leftover check was run" in next(r.reason for r in rows if r.key == "leftover")


def test_ready_list_agrees_on_unreachable_and_no_collision_check(qapp, windows, plans, monkeypatch):
    w, ex, _prog = _load(windows, plans, "ur10e", monkeypatch)
    rows, asked, posted = _agree(w, monkeypatch)
    assert asked == ["No collision check"] and posted and _state(rows, "collisions") == PC.CHECK
    assert PC.summary(rows)[0] == PC.CHECK and ready_ui.pill_text(rows) == "Check: Post asks 1 question"
    assert next(r.title for r in rows if r.key == "collisions") == "Contact with table, robot or part was not checked"
    k = next(k for k, sg in enumerate(ex.segments) if sg.feed.any())
    ex.segments[k].ok[3] = False
    rows, asked, posted = _agree(w, monkeypatch)
    assert asked == ["Unreachable samples", "No collision check"] and posted
    assert _state(rows, "unreachable") == PC.CHECK
    # a No to the question: Post refuses, and the row said it would ask
    asked, posted = _post(w, monkeypatch, answer=False)
    assert not posted and asked[0] == "Unreachable samples"


def test_ready_list_agrees_on_a_placeholder_centre_of_gravity(qapp, windows, plans, monkeypatch):
    w, ex, _prog = _load(windows, plans, "kr120", monkeypatch, checked=True)
    assert w.post_box.currentData() == "krl"
    for rec in ex.records:
        if rec.kind == "tool":
            rec.data.update(mass=7.5, cog=[0.0, 0.0, 120.0], cog_case="placeholder")
    rows, asked, posted = _agree(w, monkeypatch)
    assert asked == ["Centre of gravity is a placeholder"] and posted
    assert _state(rows, "cog") == PC.CHECK and _state(rows, "payload") == PC.READY
    # a placeholder is Check, never Blocked: Post asks for a recorded Yes and then posts
    assert ready_ui.post_reason(w) == "" and ready_ui.step_states(w)["post"][0] == "check"
    assert ready_ui.headline(ready_ui.rows(w)) == "Check: Post asks 1 question"
    for rec in ex.records:                                             # an unknown mass: the other question
        if rec.kind == "tool":
            rec.data.update(mass=None, cog_case="")
    rows, asked, posted = _agree(w, monkeypatch)
    assert asked == ["Payload unknown"] and posted and _state(rows, "payload") == PC.CHECK


def test_ready_list_agrees_on_edited_limits_without_a_dry_run(qapp, windows, plans, monkeypatch):
    w, ex, _prog = _load(windows, plans, "kr120", monkeypatch, checked=True)
    for rec in ex.records:
        if rec.kind == "tool":
            rec.data.update(mass=7.5, cog=[0.0, 0.0, 120.0], cog_case="given")
    base, asked, posted = _agree(w, monkeypatch)
    assert asked == [] and posted and _state(base, "controller") == PC.READY
    prof = controller.of_station(w.station)
    w.station.controller = controller.change(prof, {"max_lines": 900}, allow_change_limits=True)
    rows, asked, posted = _agree(w, monkeypatch)
    assert asked == ["Controller limits not verified"] and posted
    assert _state(rows, "controller") == PC.CHECK and "dry run" in next(r.reason for r in rows if r.key == "controller")


@pytest.mark.generation_unset
def test_ready_list_agrees_on_a_krl_controller_generation_that_is_not_chosen(qapp, windows, plans, monkeypatch):
    """The KRL writer refuses a program whose controller generation is not chosen (controller.resolve). The row is
    Blocked, and the text beside Post says so without writing the program."""
    w, ex, _prog = _load(windows, plans, "kr120", monkeypatch, checked=True)
    for rec in ex.records:
        if rec.kind == "tool":
            rec.data.update(mass=7.5, cog=[0.0, 0.0, 120.0], cog_case="given")
    w.station.controller = None
    assert controller.generation_missing(controller.of_station(w.station))
    rows, asked, posted = _agree(w, monkeypatch)
    assert not posted and asked == [] and _state(rows, "controller") == PC.BLOCKED
    assert "generation" in w.log.toPlainText() and not any(r.key == "write" for r in rows)
    assert ready_ui.post_reason(w).startswith("Post is off: the controller generation is not chosen.")
    assert ready_ui.step_states(w, write=False)["post"][0] == PC.BLOCKED
    probs = problems_ui.collect(w.station, _prog, ex, dialect="krl")
    assert any(p.severity == problems_ui.STOPS and "generation" in p.title for p in probs)


def test_ready_list_agrees_on_a_feed_over_its_limit(qapp, windows, plans, monkeypatch):
    """Post has no rule for a feed over its limit: the ready list has none either, and the problem list shows it."""
    w, _ex, prog = _load(windows, plans, "ur10e", monkeypatch, checked=True)
    before = [(r.key, r.state) for r in ready_ui.rows_of(w)]
    w.step_feeds = {id(prog.steps[2]): process.StepFeed(2, 600.0, 9000.0, 1000.0, 500.0,
                                                       materials.FeedLimit(400.0, "power"))}
    rows, asked, posted = _agree(w, monkeypatch)
    assert posted and asked == [] and [(r.key, r.state) for r in rows] == before
    problems_ui.refresh(w, force=True)
    probs = w.problems_panel.problems
    assert [p.kind for p in probs if p.step == 2] == ["feed_over"]
    assert all(p.severity == problems_ui.ADVICE for p in probs)        # nothing that stops posting or asks
    rp = w.ready_panel
    rp.show_rows(rows)
    assert rp.head.text() == "Ready" and rp.foot.text() == "Nothing is blocked. Post goes on without a question."
    assert rp.more.text().startswith("{} more thing".format(len(probs))) and not rp.more.isHidden()
    assert all(c.word.text() == "Ready" for c in rp.cards) and rp.program.text().startswith("Program 'Main'")
    # the plain functions the checklist uses for its rows 7 to 9
    given = ready_ui.rows(w)
    assert [(r.key, r.state) for r in given] == before and {r.step for r in given} == {"gen", "check", "post"}
    assert all(r.word == "Ready" for r in given) and ready_ui.post_reason(w) == ""
    assert [r.step for r in given if r.key in ("generate", "fresh")] == ["gen", "gen"]
    assert [r.key for r in given if r.step == "post"] == ["write"]
    states = ready_ui.step_states(given=given)
    assert {k: v[0] for k, v in states.items()} == {"gen": "ready", "check": "ready", "post": "ready"}
    assert set(rp.headings) == {"gen", "check", "post"} and rp.headings["gen"].text().startswith("7")
    assert rp.headings["post"].text().endswith("Posted.")              # _agree posted it
    # an accepted row no longer counts as something to look at
    w.problems_panel.accept(probs[0])
    rp.show_rows(rows)
    assert rp.more.isHidden() == (len(probs) == 1)


def test_ready_list_agrees_on_a_refused_link(qapp, windows, plans, monkeypatch):
    w, ex, _prog = _load(windows, plans, "ur10e", monkeypatch, checked=True)
    ex.errors.append("step 3: raster: link 12 -> 20: link refused (not posted): tier 3: no path found")
    rows, asked, posted = _agree(w, monkeypatch)
    assert not posted and asked == [] and _state(rows, "errors") == PC.BLOCKED
    assert "error(s) must be fixed first" in w.log.toPlainText()
    assert "link refused" in next(r.reason for r in rows if r.key == "errors")
    assert not any(r.key == "write" for r in rows)                     # Post stops there: nothing is written
    p = w.ready_panel
    p.show_rows(rows)
    assert p.head.text() == "Not yet: 1 blocked"
    assert ready_ui.post_reason(w).startswith("Post is off: 1 move between cuts was refused.")
    assert ready_ui.step_states(w)["check"][0] == "blocked" and "post" not in ready_ui.step_states(w)
    assert p.foot.text().startswith("Post is off: 1 move between cuts was refused.")   # the reason, in words
    k = next(k for k, r in enumerate(rows) if r.key == "errors")
    card = p.cards[k]
    assert card.state == "blocked" and card.word.text() == "Blocked"            # a mark and a word
    assert card.title_text == "1 move between cuts was refused" and card.link.text() == "Show"
    card.link.click()
    assert p.last_jump == "problems" and w.current_step() is w._expanded_prog.steps[2]
    assert w.bottom_tabs.currentWidget() is w.problems_panel


def test_ready_list_agrees_on_a_change_since_generate_and_no_result(qapp, windows, plans, monkeypatch):
    w, _ex, prog = _load(windows, plans, "ur10e", monkeypatch, checked=True)
    prog.steps[2].params["stepover"] = 9.0                             # edited after Generate
    rows, asked, posted = _agree(w, monkeypatch)
    assert not posted and asked == [] and [r.key for r in rows] == ["generate", "fresh"]
    assert _state(rows, "fresh") == PC.BLOCKED and "changed" in w.log.toPlainText()
    p = w.ready_panel
    p.show_rows(rows)
    assert p.cards[1].title_text == "Result is out of date" and p.cards[1].link.text() == "Generate"
    started = []
    monkeypatch.setattr(w, "_simulate", lambda *a, **k: started.append(1))
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    QTest.mouseClick(p.cards[1], Qt.LeftButton)                         # a click on the row does not start Generate
    assert started == []
    p.cards[1].link.click()                                            # its Generate link does
    assert started == [1]
    w.expansion = None
    rows = ready_ui.rows_of(w)
    assert [(r.key, r.state) for r in rows] == [("generate", PC.BLOCKED)]
    w._post()
    assert "Simulate first" in w.log.toPlainText()


def test_ready_list_agrees_on_a_leftover_gouge(qapp, windows, plans, monkeypatch):
    w, _ex, _prog = _load(windows, plans, "ur10e", monkeypatch, checked=True)
    w.leftover = _leftover_map()
    rows, asked, posted = _agree(w, monkeypatch)
    assert not posted and _state(rows, "leftover") == PC.BLOCKED
    w.leftover = _leftover_map(coarse=True)                               # too coarse to confirm: not a refusal
    rows, asked, posted = _agree(w, monkeypatch)
    assert posted and _state(rows, "leftover") == PC.READY and "not a check" in \
        next(r.reason for r in rows if r.key == "leftover")
    w.leftover = None


# ---------------------------------------------------------------- window.post_gate() says what Post does
def _preview_is_post(w, monkeypatch, expect=None):
    """window.post_gate() and checklist row 9 before Post, then Post itself: Ready = posts without a question;
    Check = asks for a recorded Yes (as many questions as the preview lists), then posts; Blocked = refuses (after
    the questions the preview lists, if any). Returns the preview."""
    w._gate_cache = None
    w._posted_key = None
    w._update_checklist()
    g = w.post_gate()
    row = next(r for r in w.checklist_rows() if r["key"] == "post")
    if "gate" in row:                                      # a current result: row 9 carries the preview
        assert row["gate"] == g["state"] and row["word"] == {"ready": "Ready", "check": "Check",
                                                              "blocked": "Blocked"}[g["state"]]
    asked, posted = _post(w, monkeypatch)
    assert len(asked) == len(g["asks"]), (g, asked)
    if g["state"] == "blocked":
        assert not posted, g
    else:
        assert posted, (g, w.log.toPlainText()[-600:])
        assert (g["state"] == "check") == bool(asked), (g, asked)
    if expect is not None:
        assert g["state"] == expect, g
    return g


def test_the_preview_of_post_is_what_post_does_on_every_branch(qapp, windows, plans, monkeypatch):
    """Every refusal and question of Post that a test can reach: the preview (window.post_gate and checklist row
    9) gives the state Post then shows. The gate itself is not changed by this test or the preview."""
    w, ex, prog = _load(windows, plans, "ur10e", monkeypatch, checked=True)
    _preview_is_post(w, monkeypatch, "ready")
    w.leftover = _leftover_map(coarse=True)                 # too coarse to confirm a gouge: not a refusal
    _preview_is_post(w, monkeypatch, "ready")
    w.leftover = _leftover_map()                            # a gouge the stock cell confirms: refused
    _preview_is_post(w, monkeypatch, "blocked")
    w.leftover = None
    w, ex, prog = _load(windows, plans, "ur10e", monkeypatch)   # no collision check: one question
    _preview_is_post(w, monkeypatch, "check")
    k = next(k for k, sg in enumerate(ex.segments) if sg.feed.any())
    ex.segments[k].ok[3] = False                            # points out of reach: a second question
    assert len(_preview_is_post(w, monkeypatch, "check")["asks"]) == 2
    w, ex, prog = _load(windows, plans, "ur10e", monkeypatch, checked=True)
    ex.errors.append("step 3: raster: link 12 -> 20: link refused (not posted): no path found")
    w.expansion = ex                                        # installed with its errors (as Generate does)
    _preview_is_post(w, monkeypatch, "blocked")
    w, ex, prog = _load(windows, plans, "ur10e", monkeypatch, checked=True)
    prog.steps[2].params["stepover"] = 9.5                  # edited after Generate
    _preview_is_post(w, monkeypatch, "blocked")
    w, ex, prog = _load(windows, plans, "ur10e", monkeypatch, checked=True)
    w.machine.fire(SMod.Event.GEN_STARTED)                  # a Generate in flight
    _preview_is_post(w, monkeypatch, "blocked")
    w.machine.fire(SMod.Event.GEN_STOPPED)
    w.expansion = None                                      # no result
    _preview_is_post(w, monkeypatch, "blocked")
    # KRL: the load data and the controller limits
    w, ex, prog = _load(windows, plans, "kr120", monkeypatch, checked=True)
    for rec in ex.records:
        if rec.kind == "tool":
            rec.data.update(mass=7.5, cog=[0.0, 0.0, 120.0], cog_case="given")
    _preview_is_post(w, monkeypatch, "ready")
    for rec in ex.records:
        if rec.kind == "tool":
            rec.data.update(cog_case="placeholder")
    _preview_is_post(w, monkeypatch, "check")
    for rec in ex.records:
        if rec.kind == "tool":
            rec.data.update(mass=None, cog_case="")
    _preview_is_post(w, monkeypatch, "check")
    for rec in ex.records:
        if rec.kind == "tool":
            rec.data.update(mass=7.5, cog=[0.0, 0.0, 120.0], cog_case="given")
    w.station.controller = controller.change(controller.of_station(w.station), {"max_lines": 900},
                                             allow_change_limits=True)
    _preview_is_post(w, monkeypatch, "check")


@pytest.mark.generation_unset
def test_the_preview_of_post_is_blocked_when_the_krl_generation_is_not_chosen(qapp, windows, plans, monkeypatch):
    """The KRL writer refuses a program whose controller generation is not chosen. The preview says Blocked with
    the writer's reason, and keeps the questions Post asks before it refuses."""
    w, ex, _prog = _load(windows, plans, "kr120", monkeypatch, checked=True)
    for rec in ex.records:
        if rec.kind == "tool":
            rec.data.update(mass=7.5, cog=[0.0, 0.0, 120.0], cog_case="given")
    w.station.controller = None
    g = _preview_is_post(w, monkeypatch, "blocked")
    assert g["asks"] == [] and "controller generation is not stated" in g["why"]
    w, ex, _prog = _load(windows, plans, "kr120", monkeypatch)            # without a collision check
    for rec in ex.records:
        if rec.kind == "tool":
            rec.data.update(mass=7.5, cog=[0.0, 0.0, 120.0], cog_case="given")
    w.station.controller = None
    g = _preview_is_post(w, monkeypatch, "blocked")
    assert g["asks"] == ["the plan was made without a collision check"]
    w._update_checklist()
    assert next(r for r in w.checklist_rows() if r["key"] == "check")["word"] == "Check"   # row 8: Post asks


def test_panels_attach_once_and_name_what_they_need(qapp, windows):
    w = windows("ur10e")
    assert U.missing_attributes(w) == []
    assert time_ui.attach(w) is w.time_panel and problems_ui.attach(w) is w.problems_panel
    assert ready_ui.attach(w) is w.ready_panel
    assert len(w._cost_watch.callbacks) == 3
    assert {"generated", "selection_changed", "station_changed"} <= set(w._cost_watch.signals)
    tabs = w.bottom_tabs
    titles = {tabs.tabText(tabs.indexOf(p)) for p in (w.time_panel, w.problems_panel)}
    assert titles == {"Time", "Problems"}                               # tabs of the bottom area
    assert tabs.indexOf(w.ready_panel) < 0 and w.ready_panel.placed == "none"   # no panel of its own
    # each panel says where it was put and which old view it takes the place of once the window has the hooks
    assert w.time_panel.placed == "tab" or hasattr(w, "replace_tab")
    assert "Issues" in w.problems_panel.supersedes and "rows 7 to 9" in w.ready_panel.supersedes
    from PySide6.QtWidgets import QLabel
    from lithocam.studio import cost_look
    # the hook of the window: replace_tab(old_title, widget, where="bottom", new_title=None) -> tab index or -1
    calls = []

    def hook(old_title, widget, where="bottom", new_title=None):
        calls.append((old_title, where, new_title))
        return 0 if old_title == "Issues" else -1

    # a bottom area of its own with an Issues tab: the window's Issues tab is taken by the Problems panel already
    from PySide6.QtWidgets import QListWidget, QTabWidget
    old_tabs, old_list = QTabWidget(), QListWidget()
    old_tabs.addTab(old_list, "Issues (3)")
    stub = types.SimpleNamespace(replace_tab=hook, bottom_tabs=old_tabs, add_tab=lambda *a: calls.append("tab"))
    new = QLabel("x")
    assert cost_look.add_panel(stub, "Problems", new, supersedes="Issues") == "replaced"
    assert calls == [("Issues", "bottom", "Problems")]
    calls.clear()                                       # the old tab's widget: its title, without the count
    assert cost_look.add_panel(stub, "Problems", new, supersedes=old_list) == "replaced"
    assert calls == [("Issues", "bottom", "Problems")]
    calls.clear()                                       # no such tab: a tab of its own
    assert cost_look.add_panel(stub, "Problems", new, supersedes="Nothing") == "tab"
    assert calls == [("Nothing", "bottom", "Problems"), "tab"]
    # no style sheet anywhere in the panels: the studio's own style, font and palette
    for pnl in (w.time_panel, w.problems_panel, w.ready_panel):
        assert pnl.styleSheet() == "" and all(c.styleSheet() == "" for c in pnl.findChildren(QLabel))
    # the problem list holds what the Issues list shows (it can take its place)
    assert problems_ui.from_issue_rows([("error", "Error     [SELECTION] selection 'rim' does not resolve", 1),
                                        ("check", "Check     step 2: 3 of 9 points unreachable", 1)], [])[0].step == 1
    extra = problems_ui.from_issue_rows([("error", "Error     [SELECTION] selection 'rim' does not resolve", 1),
                                         ("check", "Check     step 2: 3 of 9 points unreachable", 1)], [])
    assert len(extra) == 1 and extra[0].severity == problems_ui.STOPS and "rim" in extra[0].fact
    # the window's own signal refreshes the panels (studio.panels contract)
    seen = []
    w._cost_watch.callbacks.append(lambda: seen.append(1))
    w._cost_watch.last = None
    w.generated.emit(w.expansion)
    qapp.processEvents()
    assert seen
    w._cost_watch.callbacks.pop()


@pytest.mark.generation_unset
def test_a_refused_post_shows_its_problem_and_the_interface_can_be_walked(qapp, windows, plans, monkeypatch):
    """A refused Post: the reason beside Post with the cross mark, the Problems tab in front with its first
    Blocked row selected, open and focused (no dialog, no red fill). Then a walk with keyboard and mouse through
    the checklist, the problem rows, a How to fix link and back, the Tab order, Enter on a row and Esc on a
    floated panel. The walk is printed as (from, action, lands on, works) for the report."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDockWidget, QFormLayout, QToolBar
    from lithocam.studio import cost_look as LK, op_cards_ui as O
    w, ex, prog = _load(windows, plans, "kr120", monkeypatch)
    for rec in ex.records:
        if rec.kind == "tool":
            rec.data.update(mass=7.5, cog=[0.0, 0.0, 120.0], cog_case="given")
    w.station.controller = None
    k = next(k for k, sg in enumerate(ex.segments) if sg.feed.any())
    ex.segments[k].ok[3] = False                              # a place with a step, for the jump to the 3D view
    w.resize(1366, 768)
    w.show()
    qapp.processEvents()
    p = w.problems_panel
    w.bottom_tabs.setCurrentWidget(w.log)

    def has_focus(x):
        f = w.focusWidget()
        return f is not None and (f is x or x.isAncestorOf(f) or f is x.focusProxy())
    asked, posted = _post(w, monkeypatch)
    assert not posted and asked == ["Unreachable samples", "No collision check"]
    first = next(q for q in p.shown if q.severity == problems_ui.STOPS)
    card = p.card_of(first)
    assert w.bottom_tabs.currentWidget() is p and first.title == "The controller generation is not chosen"
    assert card.selected and card.expanded and has_focus(card)
    assert w.why_label.text().startswith("✘ Not posted") and w.why_label.styleSheet() == ""
    walk = []
    # checklist row 3 (Work frame) -> the Station page, the focus on Work frame x
    w._checklist_go(w.checklist.item(2))
    f = w.props.form
    frame = next(f.itemAt(r, QFormLayout.FieldRole).widget() for r in range(f.rowCount())
                 if f.itemAt(r, QFormLayout.LabelRole) is not None and f.itemAt(r, QFormLayout.LabelRole).widget()
                 is not None and f.itemAt(r, QFormLayout.LabelRole).widget().text().startswith("Work frame x"))
    walk.append(("Checklist row 3", "double click", "Station page, Work frame x focused", has_focus(frame)))
    # checklist row 8 -> the Problems tab with its row
    w._checklist_go(w.checklist.item(7))
    walk.append(("Checklist row 8", "double click", "Problems tab, the selected row focused",
                 w.bottom_tabs.currentWidget() is p and isinstance(w.focusWidget(), LK.ProblemCard)))
    # a problem row -> its step and the 3D view on the place
    un = next(q for q in p.shown if q.kind == "unreachable")
    QTest.keyClick(p.card_of(un), Qt.Key_Return)
    walk.append(("Problems row with a step", "Enter", "step selected, bar on the point, 3D view framed",
                 bool(p.last_jump["framed"]) and w.current_step() is prog.steps[un.step]))
    # a How to fix link -> the setting, focused
    card = p.reveal(first)
    card.fix_links[0].click()
    gen = p.last_fix
    walk.append(("How to fix, line 1", "Open", "Station page, Controller generation focused",
                 gen is not None and gen.objectName() == "ctl_generation" and has_focus(gen)))
    # back to the problem
    w.show_problems()
    back = p.card_of(next(q for q in p.shown if q.key == first.key))
    walk.append(("Controller generation", "Problems tab", "the same row, selected, open, focused",
                 back.selected and back.expanded and has_focus(back)))
    # the Tab order reaches the left column, the toolbar and the problem rows
    # Qt's Tab chain holds every widget of a window: a visible, enabled widget of the main window that takes the
    # focus by Tab is reached by Tab. (Walking nextInFocusChain from Python wraps Qt's own inner widgets and
    # crashes the interpreter at its exit, so the test reads the conditions instead.)
    tb = w.findChild(QToolBar, "Station")
    ops = w.operations_panel
    w.objects_tabs.setCurrentWidget(ops)
    qapp.processEvents()
    targets = {"checklist strip": w.checklist_strip.btn_all,
               "Generate on the toolbar": tb.widgetForAction(w.act_generate), "Post language": w.post_box,
               "an operation card": next(iter(ops.grid_widget.findChildren(O.OpCard)), None),
               "a problem row": next(iter(p.cards), None)}
    for name, t in targets.items():
        walk.append(("Work tree", "Tab, Tab, ...", name, t is not None and t.window() is w and t.isVisible()
                     and t.isEnabled() and bool(t.focusPolicy() & Qt.TabFocus)))
    # Esc on a floated panel puts it back
    d = w.findChild(QDockWidget, "Properties")
    d.setFloating(True)
    qapp.processEvents()
    on = d.esc_shortcut.isEnabled()
    d.esc_shortcut.activated.emit()
    qapp.processEvents()
    walk.append(("Floated Properties", "Esc", "back in its place", on and not d.isFloating()))
    walk.append(("Docked Properties", "Esc", "Cancel stays the Esc of the window", not d.esc_shortcut.isEnabled()))
    print("\nWALK")
    for row in walk:
        print(" | ".join(str(c) for c in row))
    assert all(r[3] for r in walk), [r for r in walk if not r[3]]
    w.hide()
