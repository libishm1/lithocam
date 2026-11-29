# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The panel modules of the studio's main window, and the one call that attaches them.

A panel module is a module of `lithocam.studio` with a function

    attach(window) -> object

called once, at the end of the main window's construction (studio.app.Studio.__init__), in the GUI thread. It adds
its widgets to the window and connects to the window's signals. What it returns is kept in
`window.attached_panels[name]`. A module that fails to import or to attach is skipped: its name and the error go to
the studio log (window.say) and the window opens without it.

To add a panel: write the module, add its name to PANELS. Nothing else in studio.app changes.

What `window` (studio.app.Studio, a QMainWindow) offers a panel. These names are the contract:

  data
    window.station                    program.Station: the cell, the part path, the programs (station.programs)
    window.current_program()          program.Program the work tree's selection is in
    window.current_step()             the selected program.Step, or None
    window.expansion                  program.Expansion of the last Generate (or loaded result), None before one
    window.part                       (triangles mm, TriMesh) of the part, or None
    window.stock_run                  process.StockRun of the last stock simulation, or None
  widgets
    window.view                       the 3D view (view3d.CellView)
    window.say(text)                  a line (or lines) in the Log tab; the first line also in the status bar
    window.statusBar()                the QStatusBar
    window.add_dock(title, widget, area=Qt.RightDockWidgetArea, scroll=False) -> QDockWidget
    window.add_tab(widget, title, where="bottom") -> int      where: "bottom" (Output dock) or "objects"
    window.centre_layout              the QVBoxLayout of the centre: index 0 is the 3D view, the last item the
                                      simulation bar; a panel may insert a row between them
    window.progress_panel             progress_ui.ProgressPanel: begin(operation, steps=0, step_keys=None,
                                      on_cancel=None, keep_summary=True) -> operation; on_event(event);
                                      end(operation, how="finish" | "cancel" | "fail", facts=None, note="")
  signals
    window.generated(object)          after a Generate or a loaded result is on screen; the argument is the Expansion
    window.selection_changed()        after the work tree's current item changed
    window.station_changed()          after a station was opened or made new, or its settings were edited

  additions of 2026-11-23 (nothing above changed)
    states
      window.machine                  states.Machine: the operation states (docs/STUDIO_STATES.md). Read only:
                                      machine.state(states.Result), machine.is_in(region, *states)
      window.allowed(action)          (True, "") or (False, the reason in plain words) for a states.Action or
                                      its name: "GENERATE", "POST", "STOCK_RUN", "PROCESS_CHECK", "SETUP_SHEET",
                                      "SAVE_RESULT", "LEFTOVER_MAP", "PLAY". The reason is the text shown beside
                                      the control that is off: show the same text, do not write another
      window.state_html(mark, word, text="")   a state as a mark and a word (marks: "ready", "check", "blocked",
                                      "running", "finished", "cancelled", "none"), as rich text
      window.states_changed()         signal: after the operation states changed
    extending the existing views (extend, do not duplicate)
      window.replace_tab(old_title, widget, where="bottom"|"objects", new_title=None) -> int
                                      put a panel in the place of an existing tab ("Issues", "Operations",
                                      "Tools", ...). The old widget stays alive and filled, reachable as
                                      window.replaced_tabs[old_title]; the window shows the new one wherever it
                                      showed the old one (window.show_tab). -1 when no tab has that title
      window.show_tab(widget)         bring a tab (or the panel that replaced it) to the front
      window.show_problems()          open the tab named "Problems" when a panel added one, else Issues
      window.issues_rows()            the rows of the Issues tab as data: [(severity, text, step or None)]
      window.issues_changed()         signal: after those rows changed
      window.checklist_rows()         the nine "Part to program" steps as data: [{key, text, state, mark, word,
                                      reason, tip, jump}]; state True = done, False = needs a look, None = to do.
                                      The steps and their conditions are the window's (the source of truth)
      window.set_checklist_hook(fn)   fn(rows) -> rows: change text, word, reason and jump of the rows, or add
                                      rows after them, before the window's list is filled; None removes it
      window.checklist_changed()      signal: after the rows changed
      window.frame_view(which=None)   frame the 3D view: "iso", "top", "front", "right", None = fit all
      window.frame_cut()              frame the 3D view on the cut (stock and robot)
      window.select_step(step, seek=False) -> bool   select a program.Step (or its index in the generated
                                      program) in the work tree; with seek the simulation bar goes to it
    progress panel
      window.progress_panel.end(operation, how, facts=None, note="", check=0, on_show=None, summary=None)
                                      check: things left to look at ("Finished, 3 to check"); on_show: what
                                      "Show problems" opens; summary: replaces the summary line
    the left column (studio.left_ui)
      window.checklist_strip          the collapsed form of the "Part to program" list; window.checklist is the
                                      open form (one checklist: a panel words its rows with set_checklist_hook)
      window.operations_panel         the Operations tab: set_cards(make_card, fits) lets a card module supply the
                                      cards (make_card(spec, ok, reason) -> QWidget, fits(spec) -> (bool, reason));
                                      set_category(name); .shown (ids in the grid), .hidden ((label, reason))
      window.palette                  the old accordion, alive and filled (window.replaced_tabs["Operations"])
      window.left_dock_weights        [strip, tree, objects] proportions of the default split of the left column
      window.reset_left_split()       back to the default split (a double click on a left-column handle does it)
      window.post_gate()              what Post would do now: {"state": "ready" | "check" | "blocked", "asks",
                                      "why"}; rows 8 and 9 of checklist_rows() carry it as row["gate"]
    actions with a handle
      window.act_generate, act_cancel, act_post, act_process, act_sheet      QAction; enabled and tooltip are
                                      set by the window from window.allowed: do not set them from a panel

A panel must not block the GUI thread: long work goes to a worker thread and reports to window.progress_panel.
A panel must not change window.expansion, window.stock_run or the machine: ask the window (its actions).
"""
from __future__ import annotations

import importlib
import traceback
from typing import Dict, Optional, Sequence

# Module names relative to lithocam.studio, attached in this order.
PANELS = (
    "progress_ui",
    "left_ui",          # the "Part to program" strip and the Operations grid (window.operations_panel.set_cards)
    "op_cards_ui",      # fills the Operations grid of left_ui with drawn cards
    "tool_grid_ui",     # the "Tool cards" tab
    "time_ui",          # the "Time" tab of the output area
    "problems_ui",      # replaces the Issues tab (window.replace_tab)
)


def attach_all(window, names: Optional[Sequence[str]] = None) -> Dict[str, object]:
    """Import each module of `names` (default PANELS) and call its attach(window). Returns {name: what attach
    returned} for the ones attached. A failure is logged with the module's name and skipped."""
    out: Dict[str, object] = {}
    for name in (PANELS if names is None else names):
        try:
            mod = importlib.import_module("." + name, __package__)
            out[name] = mod.attach(window)
        except Exception as e:   # noqa: BLE001 - a broken panel never stops the window
            text = "Panel '{}' was skipped: {}: {}".format(name, type(e).__name__, e)
            try:
                window.say(text + "\n" + traceback.format_exc(limit=3).rstrip())
            except Exception:   # noqa: BLE001 - no log yet: the console
                print(text)
    return out


__all__ = ["PANELS", "attach_all"]
