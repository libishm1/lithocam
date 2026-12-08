# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The journeys and the step runner.

A journey is a list of steps. A step calls what the user's click or key calls (a toolbar QAction's trigger(), a
menu action, a card's double-click signal, the tree menu's slot), waits on Qt events, and returns notes. After every
step the runner reads the log, stderr and sys.excepthook, runs the window checks (checks.window_checks), grabs the
window, and stores the step record.

Families
    a  ex:<stem>    each example of the Examples menu (built-in dome first)
    b  op:<id>      each operation of the catalogue (api.steps(): 73), on a new program of a fitting station
    c  menu:<cat>   each of the 10 categories: the Machining toolbar menu and the Operations panel badge

Settings of a station are never changed to make a journey pass. A post question is answered No (refusal path) or,
for the SIMULATION ONLY post, Yes; the answers are in the record."""
from __future__ import annotations

import re
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import checks
from .driver import DialogPilot, FileDialogs, find_action, focus_widget, grab, settle, tool_button, wait_until

HEAVY = ("statue_irb6700", "statue_ur10e")
STATUE_SKIP = "skipped: heavy, quiet window only"


class Skip(Exception):
    """The step does not apply (no plan, control off): recorded as SKIP with the reason."""


@dataclass
class Step:
    name: str
    fn: Callable[["Ctx"], Optional[dict]]


@dataclass
class Journey:
    id: str
    family: str
    title: str
    steps: List[Step] = field(default_factory=list)


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)[:60]


class Ctx:
    """What a step reaches: the window, the run folder, the dialog pilot, the file dialogs, the findings of the
    step and the journey's state (plan on screen, saved file)."""

    def __init__(self, app, window, out: Path, visible: bool, size, timeout: float, heavy: bool = False):
        self.app, self.w, self.out = app, window, Path(out)
        self.visible, self.size, self.timeout, self.heavy = visible, size, timeout, heavy
        self.png_dir = self.out / "png"
        self.png_dir.mkdir(parents=True, exist_ok=True)
        self.pilot = DialogPilot(self.png_dir)
        self.files = FileDialogs(self.out / "files")
        self.hook = checks.ExceptionHook()
        import sys
        self.tee = checks.Tee(sys.stderr)
        sys.stderr = self.tee
        self.findings: List[dict] = []
        self.state: Dict[str, object] = {}
        self.extra_png: List[str] = []

    def add(self, check: str, where: str, detail: str) -> None:
        self.findings.append({"check": check, "where": where, "detail": detail})

    def close(self):
        import sys
        self.pilot.stop()
        self.files.restore()
        self.hook.remove()
        if sys.stderr is self.tee:
            sys.stderr = self.tee.stream


# ---------------------------------------------------------------- runner
def run_step(ctx: Ctx, j: Journey, k: int, st: Step) -> dict:
    w = ctx.w
    log0, err0, hk0 = len(w.log.toPlainText()), len(ctx.tee.text()), len(ctx.hook.seen)
    ctx.findings, ctx.extra_png = [], []
    base = "{}_{:02d}_{}".format(safe(j.id), k, safe(st.name))
    ctx.pilot.set(prefix=base + "_dialog")
    t0 = time.monotonic()
    status, notes, error = "PASS", {}, None
    try:
        notes = st.fn(ctx) or {}
    except Skip as e:
        status, notes = "SKIP", {"skipped": str(e)}
    except Exception:   # noqa: BLE001 - recorded: a studio method that raised is a finding
        error = traceback.format_exc()
        status = "ERROR"
    settle(150)
    dt = time.monotonic() - t0
    log_new = w.log.toPlainText()[log0:]
    findings = list(ctx.findings)
    findings += checks.exceptions(log_new, ctx.tee.text()[err0:], ctx.hook.seen[hk0:])
    if error:
        findings.append({"check": "exception", "where": "step '{}'".format(st.name),
                         "detail": checks.short(error.strip().splitlines()[-1], 160)})
    findings += checks.window_checks(w, ctx.size[0], ctx.size[1])
    png = base + ".png"
    ok = grab(w, ctx.png_dir / png, ctx.visible)
    if status == "PASS" and findings:
        status = "FAIL"
    return {"step": st.name, "status": status, "seconds": round(dt, 2), "png": png if ok else None,
            "extra_png": list(ctx.extra_png), "visual_evidence": bool(ctx.visible and ok),
            "notes": notes, "error": error, "findings": findings, "dialogs": ctx.pilot.take(),
            "file_dialogs": ctx.files.take(), "log_tail": log_new.strip().splitlines()[-25:]}


def run_journey(ctx: Ctx, j: Journey, on_step=None) -> dict:
    t0 = time.monotonic()
    ctx.state = {}
    steps = []
    for k, st in enumerate(j.steps):
        rec = run_step(ctx, j, k, st)
        steps.append(rec)
        if on_step:
            on_step(j, rec)
        if rec["status"] == "ERROR" and st.name in ("open", "station"):
            break
    _quiet(ctx)
    sts = [s["status"] for s in steps]
    status = "FAIL" if any(s in ("FAIL", "ERROR") for s in sts) else ("SKIP" if all(s == "SKIP" for s in sts)
                                                                      else "PASS")
    return {"id": j.id, "family": j.family, "title": j.title, "status": status,
            "seconds": round(time.monotonic() - t0, 1), "steps": steps}


def _quiet(ctx: Ctx):
    """Between journeys: nothing runs (a Generate or stock run in flight is cancelled) and no menu is open."""
    w = ctx.w
    from PySide6.QtWidgets import QApplication, QMenu
    for m in QApplication.topLevelWidgets():
        if isinstance(m, QMenu) and m.isVisible():
            m.close()
    if not _gen_idle(w) or _stock_busy(w):
        ctx.pilot.set([("Cancel", "Yes")], "accept")
        w._cancel_any()
        wait_until(lambda: _gen_idle(w) and not _stock_busy(w), 120)
    if w.btn_play.isChecked():
        w.btn_play.setChecked(False)


# ---------------------------------------------------------------- shared step bodies
def _sm():
    from lithocam.studio import states as SM
    return SM


def _gen_idle(w) -> bool:
    SM = _sm()
    return w._gen_flight is None and w._gen_wait is None and w.machine.is_in(SM.Generate, SM.Generate.IDLE)


def _stock_busy(w) -> bool:
    SM = _sm()
    return w.machine.is_in(SM.Stock, SM.Stock.RUNNING, SM.Stock.CANCELLING)


def _examples_button(w):
    return tool_button(w, "Examples")


def example_list(w) -> List[tuple]:
    """[(stem, menu text)] of the Examples menu, the built-in dome first, in menu order."""
    from lithocam.studio import app as A
    acts = [a for a in _examples_button(w).menu().actions() if not a.isSeparator()]
    files = [f for f in sorted(A._examples_dir().glob("*.lcs.json"))
             if f.name[:-len(".lcs.json")] not in A.PULLED_EXAMPLES]        # not in the menu of this release
    out = [("dome", acts[0].text())]
    for f, a in zip(files, acts[1:]):
        out.append((f.name[:-len(".lcs.json")], a.text()))
    return out


def open_example(ctx: Ctx, stem: str) -> dict:
    """The Examples menu entry, triggered (the user's click), then wait until Generate is allowed."""
    w = ctx.w
    menu = _examples_button(w).menu()
    title = dict(example_list(w)).get(stem)
    act = find_action(menu, "^" + re.escape(title) + "$") if title else None
    if act is None:
        raise RuntimeError("no Examples entry for {}".format(stem))
    act.trigger()
    ready = wait_until(lambda: w.allowed("GENERATE")[0], 120)
    st = w.station
    return {"menu": title, "robot": st.robot, "part": w.part is not None,
            "programs": [(p.name, len(p.steps)) for p in st.programs],
            "generate_allowed": ready, "why_not": "" if ready else w.allowed("GENERATE")[1]}


def generate(ctx: Ctx, what: str = "Generate") -> dict:
    """Generate (F5) as the toolbar does; wait for the plan or the failure; the focus check on its end."""
    w = ctx.w
    SM = _sm()
    if not w.act_generate.isEnabled():
        why = w.why_label.text() or w.act_generate.toolTip()
        f, info = checks.refusal_place(w, "Generate refused: " + why)
        ctx.findings += f
        ctx.state["plan"] = False
        return {"outcome": "Generate is off", "why": why, **info}
    w.activateWindow()
    w.tree.setFocus()
    settle(50)
    before = focus_widget()
    n_log = len(w.log.toPlainText())
    gen0 = w._gen_count
    t0 = time.monotonic()
    w.act_generate.trigger()
    started = w._gen_count > gen0 or not _gen_idle(w)
    if not started:
        new = w.log.toPlainText()[n_log:]
        f, info = checks.refusal_place(w, new)
        ctx.findings += f
        ctx.state["plan"] = False
        return {"outcome": "refused", "log": checks.short(new, 300), **info}
    done = wait_until(lambda: _gen_idle(w), ctx.timeout)
    secs = time.monotonic() - t0
    out = {"seconds": round(secs, 1), "focus_before": checks.focus_name(before),
           "focus_after": checks.focus_name(focus_widget())}
    if not done:
        ctx.pilot.set([("Cancel", "Yes")], "accept")
        w.act_cancel.trigger()
        wait_until(lambda: _gen_idle(w), 120)
        ctx.add("incomplete", what, "Generate did not finish in {:.0f} s; cancelled".format(ctx.timeout))
        ctx.state["plan"] = False
        out["outcome"] = "timeout"
        return out
    if not ctx.pilot.seen:
        ctx.findings += checks.focus_moved(before, focus_widget(), what)
    new = w.log.toPlainText()[n_log:]
    ex = w.expansion
    ok = ex is not None and w.machine.is_in(SM.Result, SM.Result.FRESH, SM.Result.BLOCKED) and "Generate failed" \
        not in new
    ctx.state["plan"] = ok
    out["outcome"] = "plan" if ok else "failed"
    if ok:
        out.update({"samples": int(len(ex.joints())), "unreachable": int(ex.unreachable),
                    "errors": len(ex.errors), "result": w.machine.state(SM.Result).value})
    else:
        fail = new[new.find("Generate failed"):] if "Generate failed" in new else new[-400:]
        out["failure"] = checks.short(fail, 400)
    return out


def need_plan(ctx: Ctx):
    if not ctx.state.get("plan"):
        raise Skip("no plan on screen (Generate did not give one)")


def play_to_end(ctx: Ctx) -> dict:
    need_plan(ctx)
    w = ctx.w
    k = w.sim_speed.findData(100)
    if k >= 0:
        w.sim_speed.setCurrentIndex(k)
    if not w.btn_play.isChecked() and w.sim.value() < w.sim.maximum():
        w.btn_play.click()
    done = wait_until(lambda: w.sim.value() >= w.sim.maximum() and not w.btn_play.isChecked(), 600)
    if not done:
        ctx.add("incomplete", "simulation bar", "play did not reach the end in 600 s")
    return {"samples": w.sim.maximum() + 1, "at": w.sim.value(), "label": w.sim_label.text()}


def stock_run(ctx: Ctx) -> dict:
    need_plan(ctx)
    w = ctx.w
    SM = _sm()
    if not w.stock_box.isEnabled():
        raise Skip("Stock box is off: " + w.stock_box.toolTip())
    w.activateWindow()
    w.tree.setFocus()
    settle(50)
    before = focus_widget()
    n_log = len(w.log.toPlainText())
    if not w.stock_box.isChecked():
        w.stock_box.click()
    done = wait_until(lambda: not _stock_busy(w), ctx.timeout)
    if not done:
        ctx.add("incomplete", "Stock", "the stock run did not finish in {:.0f} s".format(ctx.timeout))
    elif not ctx.pilot.seen:
        ctx.findings += checks.focus_moved(before, focus_widget(), "the stock run")
    new = w.log.toPlainText()[n_log:]
    return {"stock": w.machine.state(SM.Stock).value, "has_run": w.stock_run is not None,
            "log": checks.short(new, 300)}


def leftover_map(ctx: Ctx) -> dict:
    need_plan(ctx)
    w = ctx.w
    box = w.leftover_box
    if not box.isEnabled() or box.count() < 2:
        raise Skip("Leftover map not offered: " + box.toolTip()[:120])
    if w.stock_run is None:
        raise Skip("no stock run: " + checks.plain(w.leftover_legend.text())[:160])
    stages = [box.itemData(i) for i in range(box.count())]
    k = next((i for i, s in enumerate(stages) if s and "finish" in str(s).lower()), 1)
    box.setCurrentIndex(k)
    wait_until(lambda: not _stock_busy(w), 120)
    settle(300)
    w.show_tab(w.leftover_legend)
    return {"stage": stages[k], "map": w.leftover is not None,
            "legend": checks.short(checks.plain(w.leftover_legend.text()), 300)}


def setup_sheet(ctx: Ctx) -> dict:
    need_plan(ctx)
    w = ctx.w
    if not w.act_sheet.isEnabled():
        raise Skip("Setup sheet is off: " + w.act_sheet.toolTip()[:160])
    w.act_sheet.trigger()
    calls = list(ctx.files.calls)
    fn = next((c["answer"] for c in reversed(calls) if c["kind"] == "save"), None)
    if fn is None or not Path(fn).exists():
        ctx.add("incomplete", "Setup sheet", "no sheet was written")
        return {"file": fn}
    text = Path(fn).read_text(encoding="utf-8", errors="replace")
    return {"file": Path(fn).name, "lines": text.count("\n"), "first": checks.short(text.splitlines()[0], 120)}


def post_refusal(ctx: Ctx) -> dict:
    """Post with every question answered No (or Cancel): the refusal path. The refusal must show its place."""
    need_plan(ctx)
    w = ctx.w
    ctx.pilot.set([], "decline", ctx.pilot.prefix)
    if not w.act_post.isEnabled():
        why = w.why_label.text() or w.act_post.toolTip()
        f, info = checks.refusal_place(w, "Not posted: " + why)
        ctx.findings += f
        return {"outcome": "Post is off", "why": why, **info}
    n_log = len(w.log.toPlainText())
    w.act_post.trigger()
    settle(300)
    new = w.log.toPlainText()[n_log:]
    f, info = checks.refusal_place(w, new)
    ctx.findings += f
    written = [c["answer"] for c in ctx.files.calls if c["kind"] == "save" and Path(c["answer"]).exists()]
    out = {"outcome": "refused" if info["refusals"] else ("posted" if written else "nothing"),
           "questions": [d.get("title") for d in ctx.pilot.seen], **info}
    return out


def post_sim_only(ctx: Ctx) -> dict:
    """Post again; the cable question answered "Post SIMULATION ONLY", the other questions Yes. Then the banner
    must be on the file, the Posted program tab, the save dialog and the log."""
    need_plan(ctx)
    w = ctx.w
    ctx.pilot.set([("Cable allowance", "SIMULATION ONLY"), ("Cancel", "No")], "accept", ctx.pilot.prefix)
    if not w.act_post.isEnabled():
        raise Skip("Post is off: " + (w.why_label.text() or w.act_post.toolTip())[:160])
    n_log = len(w.log.toPlainText())
    w.act_post.trigger()
    settle(300)
    new = w.log.toPlainText()[n_log:]
    cable = next((d for d in ctx.pilot.seen if "Cable allowance" in (d.get("title") or "")), None)
    save = next((c for c in reversed(ctx.files.calls) if c["kind"] == "save"), None)
    out = {"questions": [(d.get("title"), d.get("clicked")) for d in ctx.pilot.seen],
           "file": Path(save["answer"]).name if save else None}
    if cable is not None and "SIMULATION ONLY" in (cable.get("clicked") or ""):
        text = Path(save["answer"]).read_text(errors="replace") if save and Path(save["answer"]).exists() else None
        ctx.findings += checks.sim_only_banner(text, w.output.toPlainText(), save["caption"] if save else "", new)
        out["outcome"] = "SIMULATION ONLY" if text is not None else "SIMULATION ONLY chosen, then refused"
        out["first_line"] = checks.short(text.splitlines()[0], 160) if text else None
        if text is None:                     # refused after the choice: that refusal must show its place too
            f, info = checks.refusal_place(w, new)
            ctx.findings += f
            out.update(info)
    else:
        f, info = checks.refusal_place(w, new)
        ctx.findings += f
        out["outcome"] = "no SIMULATION ONLY offer: " + ("refused" if info["refusals"] else
                                                          ("posted" if save else "nothing"))
        out.update(info)
    return out


def save_station(ctx: Ctx) -> dict:
    w = ctx.w
    act = next((a for a in w.findChildren(type(w.act_post)) if a.text() == "Save"), None)
    if act is None:
        raise RuntimeError("no Save action")
    act.trigger()
    save = next((c for c in reversed(ctx.files.calls) if c["kind"] == "save"), None)
    if save is None or not Path(save["answer"]).exists():
        ctx.add("incomplete", "Save", "no station file was written")
        return {}
    ctx.state["saved"] = save["answer"]
    return {"file": Path(save["answer"]).name, "bytes": Path(save["answer"]).stat().st_size}


def reopen_station(ctx: Ctx) -> dict:
    w = ctx.w
    fn = ctx.state.get("saved")
    if not fn:
        raise Skip("nothing was saved")
    before = {"part": w.part is not None, "programs": [(p.name, len(p.steps)) for p in w.station.programs]}
    ctx.files.open_next = fn
    act = next((a for a in w.findChildren(type(w.act_post)) if a.text() == "Open"), None)
    act.trigger()
    wait_until(lambda: w.allowed("GENERATE")[0], 120)
    after = {"part": w.part is not None, "programs": [(p.name, len(p.steps)) for p in w.station.programs]}
    same = Path(fn).read_text() == w.station.to_json()
    return {"before": before, "after": after, "json_same": same}


# ---------------------------------------------------------------- family a: examples
def example_journeys(w, heavy: bool) -> List[Journey]:
    out = []
    for stem, title in example_list(w):
        j = Journey("ex:" + stem, "a", title)
        j.steps.append(Step("open", lambda c, s=stem: open_example(c, s)))
        if stem in HEAVY and not heavy:
            def skip(_c):
                raise Skip(STATUE_SKIP)
            j.steps.append(Step("full plan", skip))
        else:
            j.steps += [Step("generate", generate), Step("simulate to end", play_to_end),
                        Step("stock", stock_run), Step("leftover map", leftover_map),
                        Step("setup sheet", setup_sheet), Step("post refusal", post_refusal),
                        Step("post SIMULATION ONLY", post_sim_only), Step("save", save_station),
                        Step("reopen", reopen_station)]
        out.append(j)
    return out


# ---------------------------------------------------------------- family b: operations
DOME_CATS = ("Robot", "Setup", "2.5-axis", "3-axis", "5-axis", "Holes", "Finishing", "Printing", "Drawing")


def station_for(spec) -> str:
    """The small station an operation is tried on (an example stem, or "dome")."""
    if spec.category in DOME_CATS:
        return "dome"
    if spec.id.startswith("wire_"):
        return "wire_turntable_ur10e"
    if spec.id.startswith("disc_"):
        return "disc_saw_kr120"
    if spec.id in ("chisel", "pointing", "bush_hammer", "edge_profile"):
        return "temple_relief_ur10e"
    return "disc_saw_kr120"


def new_program(ctx: Ctx) -> dict:
    """The work tree's menu "Add program", then a click on the new program (Generate works on the selection's
    program)."""
    w = ctx.w
    from lithocam.studio.app import ROLE
    n = len(w.station.programs)
    w._add_program()
    prog = w.station.programs[-1]
    item = None
    stack = [w.tree.topLevelItem(i) for i in range(w.tree.topLevelItemCount())]
    while stack:
        it = stack.pop()
        if it.data(0, ROLE + 1) == "program" and it.data(0, ROLE + 2) is prog:
            item = it
            break
        stack += [it.child(i) for i in range(it.childCount())]
    if item is None:
        raise RuntimeError("the new program is not in the work tree")
    w.tree.setCurrentItem(item)
    w.tree.scrollToItem(item)
    ctx.state["prog"] = prog
    return {"programs_before": n, "program": prog.name, "selected": w._current_program() is prog}


def ops_panel_card(ctx: Ctx, sid: str) -> dict:
    w = ctx.w
    from lithocam.studio import catalog
    spec = catalog.BY_ID[sid]
    w.show_tab(w.palette)
    ops = w.operations_panel
    if not w._ready(spec) and not w.roadmap_box.isChecked():
        w.roadmap_box.setChecked(True)           # the user ticks "Show roadmap" to see a planned operation
    ops.search.clear()
    ops.buttons[spec.category].click()
    settle(150)
    card = next((c for c in getattr(ops, "_cards", []) if getattr(c, "step_id", None) == sid), None)
    out = {"category": spec.category, "shown": len(ops.shown), "hidden": checks.short(ops.lbl_hidden.text(), 200)}
    if card is None:
        out["card"] = "not in the grid"
        ok, why = ops.fit(spec)
        out["state"] = "ready" if ok else "Off: " + why
    else:
        ops.area.ensureWidgetVisible(card)
        mark, words = card.status() if hasattr(card, "status") else ("?", "")
        out.update({"card": type(card).__name__, "state": words, "mark": mark})
    ctx.state["card"] = card
    ctx.state["off"] = out["state"] if str(out.get("mark")) == "blocked" or str(out["state"]).startswith("Off") \
        else ""
    return out


def add_op(ctx: Ctx, sid: str) -> dict:
    """The card's double click (OpCard.activated -> window._add_step), then the parameter page it opens."""
    w = ctx.w
    prog = ctx.state.get("prog") or w._current_program()
    n = len(prog.steps)
    card = ctx.state.get("card")
    if card is not None and hasattr(card, "activated"):
        card.activated.emit(sid)
        how = "card double click"
    else:
        w._add_step(sid)
        how = "window._add_step (no card)"
    settle(200)
    added = len(prog.steps) == n + 1 and prog.steps[-1].kind == sid
    from PySide6.QtWidgets import QLabel
    labels = [checks.short(checks.plain(lb.text()), 60) for lb in w.props.findChildren(QLabel)
              if checks.shown(lb) and lb.text().strip()]
    if not added:
        ctx.add("incomplete", "Operations panel", "{} did not add the step to '{}'".format(how, prog.name))
    return {"how": how, "added": added, "steps": [s.kind for s in prog.steps],
            "page_visible": checks.shown(w.props), "page": labels[:10]}


def problems(ctx: Ctx) -> dict:
    w = ctx.w
    w.show_problems()
    settle(200)
    pp = getattr(w, "problems_panel", None)
    if pp is None:
        return {"panel": "none", "issues": [w.issues.item(i).text() for i in range(min(5, w.issues.count()))]}
    rows = [(p.state if hasattr(p, "state") else "", checks.short(p.title, 100), checks.short(getattr(p, "where", ""),
                                                                                              60))
            for p in pp.shown[:6]]
    return {"head": pp.head.text(), "rows": rows, "count": len(pp.shown)}


def op_journeys() -> List[Journey]:
    from lithocam.studio import catalog
    out = []
    # the dome first: Examples > Dome keeps the tool library of the station opened before it (a disc or wire
    # example leaves no milling tool), so the milling operations run before any example is opened
    for spec in sorted(catalog.STEPS, key=lambda s: station_for(s) != "dome"):
        stem = station_for(spec)
        j = Journey("op:" + spec.id, "b", "{} ({}) on {}".format(spec.label, spec.category, stem))
        j.steps = [Step("station", lambda c, s=stem: open_example(c, s)),
                   Step("new program", new_program),
                   Step("operations card", lambda c, i=spec.id: ops_panel_card(c, i)),
                   Step("add + parameters", lambda c, i=spec.id: add_op(c, i)),
                   Step("generate", generate),
                   Step("problems", problems)]
        out.append(j)
    return out


# ---------------------------------------------------------------- family c: category menus
def toolbar_menu(ctx: Ctx, cat: str) -> dict:
    w = ctx.w
    from lithocam.studio import catalog
    if w.roadmap_box.isChecked():
        w.roadmap_box.setChecked(False)          # as shipped: only operations with a generator
    want = [s.label for s in catalog.steps_in(cat) if w._ready(s)]
    btn = dict(getattr(w, "_op_buttons", [])).get(cat)
    if btn is None:
        act = next((a for a in w.findChildren(type(w.act_post)) if a.text() == cat), None)
        if act is not None:
            ctx.add("menu", "Machining toolbar", "'{}' is a single action, not a menu: {} of {} operations reachable "
                    "from the toolbar ({})".format(cat, 1, len(want), ", ".join(want)))
            return {"kind": "action", "want": want}
        ctx.add("menu", "Machining toolbar", "no toolbar menu for '{}' ({} operations: {})".format(
            cat, len(want), ", ".join(want)))
        return {"kind": "none", "want": want}
    if not btn.isEnabled():
        ctx.add("menu", "Machining toolbar", "the '{}' menu is off".format(cat))
        return {"kind": "menu", "enabled": False}
    got = {}
    from PySide6.QtCore import QTimer

    def look():
        m = btn.menu()
        got["items"] = [a.text() for a in m.actions() if not a.isSeparator()]
        got["visible"] = m.isVisible()
        png = "{}_menu.png".format(safe("menu_" + cat))
        if ctx.visible:
            grab_menu = m.screen().grabWindow(0, m.x() - m.screen().geometry().x(),
                                              m.y() - m.screen().geometry().y(), m.width(), m.height())
        else:
            grab_menu = m.grab()
        if grab_menu.save(str(ctx.png_dir / png)):
            ctx.extra_png.append(png)
        got["panel_category"] = w.operations_panel.category
        m.close()
    QTimer.singleShot(400, look)
    QTimer.singleShot(5000, lambda: btn.menu().close())          # never left open
    btn.showMenu()
    items = got.get("items", [])
    missing = [x for x in want if x not in items]
    extra = [x for x in items if x not in want]
    if not got.get("visible"):
        ctx.add("menu", "Machining toolbar", "the '{}' menu did not open".format(cat))
    if missing:
        ctx.add("menu", "Machining toolbar", "'{}' menu lacks {}".format(cat, ", ".join(missing)))
    if got.get("panel_category") not in (None, cat):
        ctx.add("menu", "Operations panel", "opening the '{}' menu left the panel on '{}'".format(
            cat, got.get("panel_category")))
    return {"kind": "menu", "items": items, "missing": missing, "extra": extra,
            "panel_category": got.get("panel_category")}


def panel_badge(ctx: Ctx, cat: str) -> dict:
    w = ctx.w
    from lithocam.studio import catalog
    w.show_tab(w.palette)
    ops = w.operations_panel
    ops.search.clear()
    ops.buttons[cat].click()
    settle(150)
    want = [s.id for s in catalog.steps_in(cat) if w._ready(s)]
    missing = [x for x in want if x not in ops.shown]
    if missing:
        ctx.add("menu", "Operations panel", "'{}' badge does not show {}".format(cat, ", ".join(missing)))
    return {"shown": ops.shown, "hidden": checks.short(ops.lbl_hidden.text(), 200)}


def menu_journeys() -> List[Journey]:
    from lithocam.studio import catalog
    out = []
    for cat, _ in catalog.CATEGORIES:
        j = Journey("menu:" + cat, "c", "Category " + cat)
        j.steps = [Step("station", lambda c: open_example(c, "dome")),
                   Step("toolbar menu", lambda c, k=cat: toolbar_menu(c, k)),
                   Step("panel badge", lambda c, k=cat: panel_badge(c, k))]
        out.append(j)
    return out


def select(journeys: List[Journey], only: Optional[str]) -> List[Journey]:
    """--only: families ("a,c"), ids ("ex:dome,op:drill"), or id prefixes ending in '*' ("op:print*")."""
    if not only:
        return journeys
    keys = [k.strip() for k in only.split(",") if k.strip()]
    out = []
    for j in journeys:
        for k in keys:
            if k == j.family or k == j.id or (k.endswith("*") and j.id.startswith(k[:-1])):
                out.append(j)
                break
    return out


__all__ = ["Ctx", "Journey", "Step", "Skip", "run_journey", "run_step", "example_journeys", "op_journeys",
           "menu_journeys", "select", "station_for", "HEAVY", "STATUE_SKIP"]
