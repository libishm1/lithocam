# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The operation states of the studio as one explicit state machine (no Qt here).

The method is the statechart: parallel regions, each in exactly one state. An event is offered to every region;
a guard reads the states the other regions had BEFORE the event. The tables below are data. docs/STUDIO_STATES.md
shows the same tables (`python -m lithocam.studio.states` prints them; a test compares).

    m = Machine()
    out = m.fire(Event.GEN_STARTED)        # Outcome: changes, actions, says, or a refusal with its reason
    ok, why = m.allowed(Action.POST)       # may the user do this now, and if not, why not (plain words)

Every (region, state, event) has one cell. A cell is one of
    go      a transition: next state, actions for the window to run, a line to say
    ignore  nothing changes, on purpose; the reason is in the table
    refuse  the user asked for something that is not possible now; nothing changes; the reason is shown
    never   cannot happen; if it does, nothing changes in that region and the outcome reports it
An event that a user request stands behind is bound to an Action (REQUEST): fire() asks allowed() first, so the
reason on a disabled control and the reason of the refusal are the same text.

The window (studio.app.Studio) is the only caller. It holds the data (the plan, the stock run, the worker handles);
this module holds which of them count.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Tuple


# ---------------------------------------------------------------- regions and their states
class Window(Enum):
    STARTING = "starting"
    READY = "ready"
    CLOSING = "closing"
    CLOSED = "closed"


class Generate(Enum):
    IDLE = "idle"
    PREPARING = "preparing"          # waits for a detection its selections need; starts when that is done
    RUNNING = "running"
    CANCELLING = "cancelling"


class Result(Enum):
    NONE = "none"
    FRESH = "fresh"                  # current: made from exactly what is on screen, no errors
    BLOCKED = "blocked"              # current, with errors: never posted
    STALE = "stale"                  # the station or the program was edited since (undoing the edit brings it back)
    OUTDATED = "outdated"            # the part or the tool library was replaced: only a new Generate helps
    REPLAY = "replay"                # a replayed posted program or a stale saved result: shown, never posted


class Stock(Enum):
    NONE = "none"
    RUNNING = "running"
    CANCELLING = "cancelling"
    DONE = "done"
    STALE = "stale"                  # the inputs were edited since: shown, marked, not used


class Process(Enum):
    NONE = "none"
    WAITING_STOCK = "waiting for the stock run"
    RUNNING = "running"
    CANCELLING = "cancelling"
    DONE = "done"
    STALE = "stale"


class Model(Enum):
    IDLE = "idle"
    PENDING = "edit pending"         # an edit waits a moment before the evaluation starts
    EVALUATING = "evaluating"
    CANCELLING = "cancelling"
    RESTARTING = "restarting"        # edited while evaluating: stops, then evaluates the newest stack


class Detect(Enum):
    IDLE = "idle"
    RUNNING = "running"


class Jog(Enum):
    NOT_LOADED = "not loaded"
    LOADING = "loading"
    READY = "ready"
    UNAVAILABLE = "not installed"
    FAILED = "failed"


class Post(Enum):
    NOT_POSTED = "not posted"
    POSTED = "posted"


class Document(Enum):
    SAVED = "saved"                  # the station on screen is the one last opened, made new or saved
    CHANGED = "changed"              # it was edited since: New, Open and closing ask first


class Undo(Enum):
    CLEAN = "no undo since the result"
    UNDONE = "undone or redone since the result"   # the result stays changed until a new one is on screen


REGIONS = (Window, Generate, Result, Stock, Process, Model, Detect, Jog, Post, Document, Undo)
INITIAL = {Document: Document.SAVED, Window: Window.STARTING, Generate: Generate.IDLE, Result: Result.NONE, Stock: Stock.NONE,
           Process: Process.NONE, Model: Model.IDLE, Detect: Detect.IDLE, Jog: Jog.NOT_LOADED,
           Post: Post.NOT_POSTED, Undo: Undo.CLEAN}
REGION_TITLES = {Window: "Window", Generate: "Generate", Result: "Program result", Stock: "Stock run",
                 Process: "Process check", Model: "Model evaluation", Detect: "Detection",
                 Jog: "Jog collision cell", Post: "Posting", Document: "Station file", Undo: "Undo"}


class Event(Enum):
    # window
    STARTED = "start-up finished"
    CLOSE = "window close asked"
    CLOSED = "workers stopped, window closed"
    # inputs
    INPUTS_EDITED = "station or program edited (key differs)"
    INPUTS_RESTORED = "edited back (key matches again)"
    UNDONE = "an edit undone or redone (Edit menu)"
    PART_REPLACED = "part replaced"
    TOOLS_REPLACED = "tool library replaced"
    STATION_REPLACED = "station opened or made new"
    ROBOT_CHANGED = "robot changed"
    TABLE_MODE_CHANGED = "table drive changed"
    # result
    RESULT_LOADED = "saved result opened"
    REPLAY_LOADED = "replay opened"
    RESULT_ADOPTED = "plan assigned from outside"
    RESULT_DROPPED = "plan removed from outside"
    RESULT_HAS_ERRORS = "the new plan has errors"
    # generate
    GEN_WAIT = "Generate asked, a detection is needed first"
    GEN_STARTED = "Generate started"
    GEN_PREP_FAILED = "the detection gave nothing"
    CANCEL_GENERATE = "Cancel Generate"
    GEN_FINISHED = "Generate worker: plan ready"
    GEN_FAILED = "Generate worker: failed"
    GEN_STOPPED = "Generate worker: stopped"
    # stock
    STOCK_STARTED = "stock run started"
    CANCEL_STOCK = "Cancel stock run"
    STOCK_FINISHED = "stock worker: run ready"
    STOCK_FAILED = "stock worker: failed"
    STOCK_STOPPED = "stock worker: stopped"
    STOCK_LOADED = "stock run loaded"
    STOCK_CLEARED = "stock run cleared"
    # process check
    PROCESS_WAIT = "process check asked, no stock run yet"
    PROCESS_STARTED = "process check started"
    PROCESS_DECLINED = "constants dialog closed without a check"
    CANCEL_PROCESS = "Cancel process check"
    PROCESS_FINISHED = "process worker: report ready"
    PROCESS_FAILED = "process worker: failed"
    PROCESS_STOPPED = "process worker: stopped"
    # model
    MODEL_EDITED = "model stack edited"
    MODEL_STARTED = "model evaluation started"
    MODEL_RESTART = "model edited while evaluating"
    CANCEL_MODEL = "Cancel model evaluation"
    MODEL_FINISHED = "model worker: part ready"
    MODEL_FAILED = "model worker: failed"
    MODEL_STOPPED = "model worker: stopped, or nothing to evaluate"
    # detection
    DETECT_STARTED = "detection started"
    DETECT_FINISHED = "detection ended"
    # jog collision cell
    JOG_LOADING = "jog cell: loading"
    JOG_LOADED = "jog cell: built"
    JOG_ANSWERED = "jog check answered"
    JOG_UNAVAILABLE = "jog check: collision library not installed"
    JOG_FAILED = "jog check failed"
    # posting
    POSTED = "program posted, read back and written"
    # station file
    DOC_CHANGED = "station differs from the saved one"
    DOC_SAVED = "station saved, or equal to the saved one again"


class Act(Enum):
    """What the window does after a transition. The value orders them: clears before installs."""
    SET_GEN_CANCEL = 10
    DROP_GEN_START = 11
    SET_STOCK_CANCEL = 12
    SET_PROCESS_CANCEL = 13
    ABANDON_PROCESS = 20             # its reply no longer counts; the worker is told to stop
    CLEAR_PROCESS = 21               # the report goes from the screen
    CLEAR_STOCK = 22                 # the run goes from the screen; a worker in flight is abandoned
    CLEAR_RESULT = 23                # the plan goes from the screen
    INSTALL_RESULT = 40
    INSTALL_STOCK = 41
    INSTALL_PROCESS = 42
    ASK_PROCESS_CONSTANTS = 50       # the stock run a process check waited for is in


class Action(Enum):
    """What a user can ask for. allowed(Action) answers whether, and why not."""
    GENERATE = "Generate"
    CANCEL_GENERATE = "Cancel Generate"
    POST = "Post"
    STOCK_RUN = "Stock run"
    CANCEL_STOCK = "Cancel the stock run"
    PROCESS_CHECK = "Process check"
    PROCESS_START = "Start the process check"
    CANCEL_PROCESS = "Cancel the process check"
    CANCEL_MODEL = "Cancel the model evaluation"
    SETUP_SHEET = "Setup sheet"
    SAVE_RESULT = "Save result"
    LEFTOVER_MAP = "Leftover map"
    PLAY = "Play"
    CHANGE_STATION = "Open, New, Part, Tools, Results"
    UNDO = "Undo, Redo"


# ---------------------------------------------------------------- cells
GO, IGNORE, REFUSE, NEVER = "go", "ignore", "refuse", "never"
ALL = "*"                # a cell for every state of the region
HISTORY = "history"      # next state: the one remembered when the region left it (see REMEMBER)


@dataclass(frozen=True)
class Cell:
    kind: str
    next: object = None                      # a state, or HISTORY
    actions: Tuple[Act, ...] = ()
    why: str = ""                            # reason (ignore, refuse, never) or the line to say (go)
    when: Tuple[Tuple[type, FrozenSet], ...] = ()   # guard: every named region is in one of the states


def go(nxt, *actions, say: str = "", when=None) -> Cell:
    return Cell(GO, nxt, tuple(actions), say, _when(when))


def ign(why: str, when=None) -> Cell:
    return Cell(IGNORE, None, (), why, _when(when))


def refuse(why: str) -> Cell:
    return Cell(REFUSE, None, (), why)


def never(why: str) -> Cell:
    return Cell(NEVER, None, (), why)


def _when(w) -> tuple:
    if not w:
        return ()
    return tuple((r, frozenset(s if isinstance(s, (tuple, list, set, frozenset)) else (s,))) for r, s in w.items())


G, R, S, P, M, W, U = Generate, Result, Stock, Process, Model, Window, Undo
GEN_RUNS = {G: G.RUNNING}                    # the reply of a Generate counts only while it runs (not cancelled)
PLAN_CURRENT = {R: (R.FRESH, R.BLOCKED)}
PLAN_STALE = {R: R.STALE}
NO_UNDO = {U: U.CLEAN}                       # an undo or redo since the result never makes it current again

# States a region remembers when it leaves them for a detour, and returns to on HISTORY.
REMEMBER = {Result: (R.FRESH, R.BLOCKED), Process: (P.NONE, P.DONE)}

_W_BUSY = "The window is closing."
_SNAP = "Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives."
_KEEP = "The previous result stays."
_DROP_GEN = "Generate was cancelled: the previous result stays."
_NEW_PLAN = (Event.RESULT_LOADED, Event.REPLAY_LOADED, Event.STATION_REPLACED, Event.ROBOT_CHANGED,
             Event.PART_REPLACED, Event.TOOLS_REPLACED, Event.TABLE_MODE_CHANGED)
_GEN_ENDERS = {Event.STATION_REPLACED: "The station was replaced", Event.ROBOT_CHANGED: "The robot changed",
               Event.PART_REPLACED: "The part changed", Event.TOOLS_REPLACED: "The tool library changed",
               Event.RESULT_LOADED: "A saved result was opened", Event.REPLAY_LOADED: "A replay was opened",
               Event.CLOSE: "The window is closing"}

TABLE: Dict[type, Dict[Event, Dict[object, List[Cell]]]] = {r: {} for r in REGIONS}


def _put(region, event, cells: Dict[object, object]) -> None:
    if event in TABLE[region]:
        raise ValueError("{} {} defined twice".format(region.__name__, event.name))
    TABLE[region][event] = {k: (v if isinstance(v, list) else [v]) for k, v in cells.items()}


# ---- Window
_put(W, Event.STARTED, {W.STARTING: go(W.READY), W.READY: never("Start-up ends once."),
                        W.CLOSING: ign(_W_BUSY), W.CLOSED: ign(_W_BUSY)})
_put(W, Event.CLOSE, {W.STARTING: go(W.CLOSING), W.READY: go(W.CLOSING), W.CLOSING: ign("Already closing."),
                      W.CLOSED: ign("Already closed.")})
_put(W, Event.CLOSED, {W.CLOSING: go(W.CLOSED), W.CLOSED: ign("Already closed."),
                       W.STARTING: never("Closed is reported only after a close was asked."),
                       W.READY: never("Closed is reported only after a close was asked.")})

# ---- Generate
_put(G, Event.GEN_WAIT, {G.IDLE: go(G.PREPARING), G.PREPARING: ign("Already waiting for the detection."),
                         G.RUNNING: refuse("A Generate is running. Wait for it, or cancel it (Esc)."),
                         G.CANCELLING: refuse("The cancelled Generate is still stopping. Wait a moment.")})
_put(G, Event.GEN_STARTED, {G.IDLE: go(G.RUNNING), G.PREPARING: go(G.RUNNING),
                            G.RUNNING: refuse("A Generate is running. Wait for it, or cancel it (Esc)."),
                            G.CANCELLING: refuse("The cancelled Generate is still stopping. Wait a moment.")})
_put(G, Event.GEN_PREP_FAILED, {G.PREPARING: go(G.IDLE), ALL: never("Only a waiting Generate has a detection.")})
_put(G, Event.CANCEL_GENERATE, {
    G.RUNNING: go(G.CANCELLING, Act.SET_GEN_CANCEL, say="Cancelling Generate ..."),
    G.PREPARING: go(G.IDLE, Act.DROP_GEN_START, say="Generate cancelled before it started. " + _KEEP),
    G.IDLE: refuse("No Generate is running."), G.CANCELLING: refuse("Generate is already stopping.")})
_put(G, Event.GEN_FINISHED, {G.RUNNING: go(G.IDLE), G.CANCELLING: go(G.IDLE, say=_DROP_GEN),
                             ALL: never("A worker replies only while its Generate runs.")})
_put(G, Event.GEN_FAILED, {G.RUNNING: go(G.IDLE), G.CANCELLING: go(G.IDLE),
                           ALL: never("A worker replies only while its Generate runs.")})
_put(G, Event.GEN_STOPPED, {G.RUNNING: go(G.IDLE), G.CANCELLING: go(G.IDLE),
                            ALL: never("A worker replies only while its Generate runs.")})
for _e, _t in _GEN_ENDERS.items():
    _put(G, _e, {G.RUNNING: go(G.CANCELLING, Act.SET_GEN_CANCEL,
                               say=_t + ": the running Generate was cancelled."),
                 G.PREPARING: go(G.IDLE, Act.DROP_GEN_START, say=_t + ": the waiting Generate was dropped."),
                 G.IDLE: ign("No Generate to stop."), G.CANCELLING: ign("Generate is already stopping.")})
for _e in (Event.INPUTS_EDITED, Event.INPUTS_RESTORED, Event.UNDONE):
    _put(G, _e, {ALL: ign(_SNAP)})
for _e in (Event.RESULT_ADOPTED, Event.RESULT_DROPPED, Event.RESULT_HAS_ERRORS, Event.TABLE_MODE_CHANGED):
    _put(G, _e, {ALL: ign("Does not touch a Generate. " + _SNAP)})

# ---- Program result
_put(R, Event.GEN_FINISHED, {ALL: [go(R.FRESH, Act.INSTALL_RESULT, when=GEN_RUNS),
                                   ign("Dropped: the Generate was cancelled. " + _KEEP)]})
_put(R, Event.RESULT_LOADED, {ALL: go(R.FRESH, Act.INSTALL_RESULT)})
_put(R, Event.REPLAY_LOADED, {ALL: go(R.REPLAY, Act.INSTALL_RESULT)})
_put(R, Event.RESULT_ADOPTED, {ALL: go(R.FRESH)})
_put(R, Event.RESULT_DROPPED, {ALL: go(R.NONE)})
_put(R, Event.RESULT_HAS_ERRORS, {R.FRESH: go(R.BLOCKED), R.BLOCKED: ign("Already blocked."),
                                  ALL: never("Errors are reported right after a plan is installed.")})
_put(R, Event.INPUTS_EDITED, {
    R.FRESH: go(R.STALE), R.BLOCKED: go(R.STALE), R.STALE: ign("Already marked as changed."),
    R.NONE: ign("No result to mark."), R.OUTDATED: ign("Already outdated."),
    R.REPLAY: ign("A replay belongs to no station: it is never current.")})
_put(R, Event.UNDONE, {
    R.FRESH: go(R.STALE), R.BLOCKED: go(R.STALE), R.STALE: ign("Already marked as changed."),
    R.NONE: ign("No result to mark."), R.OUTDATED: ign("Already outdated."),
    R.REPLAY: ign("A replay belongs to no station: it is never current.")})
_UNDO_KEEPS = "An undo or redo never makes a result current again. Generate again (F5)."
_put(R, Event.INPUTS_RESTORED, {R.STALE: [go(HISTORY, when=NO_UNDO), ign(_UNDO_KEEPS)],
                                ALL: ign("Only a changed result can match again.")})
for _e, _t in ((Event.PART_REPLACED, "The part was replaced"), (Event.TOOLS_REPLACED, "The tool library was replaced")):
    _put(R, _e, {R.FRESH: go(R.OUTDATED, say=_t + ": the result no longer belongs to it. Generate again (F5)."),
                 R.BLOCKED: go(R.OUTDATED), R.STALE: go(R.OUTDATED), R.OUTDATED: ign("Already outdated."),
                 R.NONE: ign("No result to mark."), R.REPLAY: ign("A replay is never current.")})
for _e in (Event.STATION_REPLACED, Event.ROBOT_CHANGED):
    _put(R, _e, {R.NONE: ign("No result to clear."), ALL: go(R.NONE, Act.CLEAR_RESULT)})
for _e in (Event.GEN_WAIT, Event.GEN_STARTED, Event.GEN_PREP_FAILED, Event.CANCEL_GENERATE, Event.GEN_FAILED,
           Event.GEN_STOPPED):
    _put(R, _e, {ALL: ign(_KEEP)})
_put(R, Event.TABLE_MODE_CHANGED, {ALL: ign("The key holds the table drive: 'edited' follows if it differs.")})

# ---- Posting
_put(Post, Event.POSTED, {ALL: go(Post.POSTED)})
_put(Post, Event.GEN_FINISHED, {ALL: [go(Post.NOT_POSTED, when=GEN_RUNS), ign("Dropped with its Generate.")]})
for _e in _NEW_PLAN + (Event.RESULT_ADOPTED, Event.RESULT_DROPPED, Event.UNDONE):
    _put(Post, _e, {ALL: go(Post.NOT_POSTED)})

# ---- Stock run
_NO_STOCK = "No stock run is running."
_put(S, Event.STOCK_STARTED, {S.NONE: go(S.RUNNING), S.RUNNING: refuse("The stock run is already running."),
                              S.CANCELLING: refuse("The cancelled stock run is still stopping."),
                              S.DONE: refuse("The stock run exists."),
                              S.STALE: refuse("Generate again first: the program changed.")})
_put(S, Event.CANCEL_STOCK, {S.RUNNING: go(S.CANCELLING, Act.SET_STOCK_CANCEL, say="Cancelling the stock run ..."),
                             S.CANCELLING: refuse("The stock run is already stopping."), ALL: refuse(_NO_STOCK)})
_put(S, Event.STOCK_FINISHED, {
    S.RUNNING: [go(S.STALE, Act.INSTALL_STOCK, when=PLAN_STALE), go(S.DONE, Act.INSTALL_STOCK)],
    S.CANCELLING: go(S.NONE, say="Stock run cancelled: nothing changed. No cut stock is shown."),
    ALL: never("A stock worker replies only while its run is the current one.")})
for _e in (Event.STOCK_FAILED, Event.STOCK_STOPPED):
    _put(S, _e, {S.RUNNING: go(S.NONE), S.CANCELLING: go(S.NONE),
                 ALL: never("A stock worker replies only while its run is the current one.")})
_put(S, Event.STOCK_LOADED, {ALL: [go(S.STALE, when=PLAN_STALE), go(S.DONE)]})
_put(S, Event.STOCK_CLEARED, {ALL: go(S.NONE, Act.CLEAR_STOCK)})
_put(S, Event.GEN_FINISHED, {ALL: [go(S.NONE, Act.CLEAR_STOCK, when=GEN_RUNS),
                                   ign("Dropped with its Generate: the stock run of the previous result stays.")]})
for _e in _NEW_PLAN:
    _put(S, _e, {ALL: go(S.NONE, Act.CLEAR_STOCK)})
for _e in (Event.INPUTS_EDITED, Event.UNDONE):
    _put(S, _e, {S.DONE: [go(S.STALE, when=PLAN_CURRENT), ign("The plan was not current.")],
                 S.RUNNING: ign("Marked when the run arrives."), ALL: ign("No finished run to mark.")})
_put(S, Event.INPUTS_RESTORED, {S.STALE: [go(S.DONE, when=NO_UNDO), ign(_UNDO_KEEPS)],
                                ALL: ign("Only a marked run is unmarked.")})
for _e in (Event.RESULT_ADOPTED, Event.RESULT_DROPPED):
    _put(S, _e, {S.STALE: go(S.DONE), ALL: ign("Only a marked run is unmarked.")})
_put(S, Event.CLOSE, {S.RUNNING: go(S.CANCELLING, Act.SET_STOCK_CANCEL), ALL: ign("No stock run to stop.")})
for _e in (Event.RESULT_HAS_ERRORS, Event.GEN_WAIT, Event.GEN_STARTED, Event.GEN_PREP_FAILED,
           Event.CANCEL_GENERATE, Event.GEN_FAILED, Event.GEN_STOPPED):
    _put(S, _e, {ALL: ign("The stock run belongs to the result on screen, which stays.")})

# ---- Process check
_NO_PROC = "No process check is running."
_put(P, Event.PROCESS_WAIT, {P.NONE: go(P.WAITING_STOCK), P.WAITING_STOCK: ign("Already waiting for the stock run."),
                             P.RUNNING: refuse("A process check is running."),
                             P.CANCELLING: refuse("The cancelled process check is still stopping."),
                             P.DONE: refuse("The stock run exists: the check can start at once."),
                             P.STALE: refuse("Generate again first: the program changed.")})
_put(P, Event.PROCESS_STARTED, {P.NONE: go(P.RUNNING), P.DONE: go(P.RUNNING), P.WAITING_STOCK: go(P.RUNNING),
                                P.RUNNING: refuse("A process check is running."),
                                P.CANCELLING: refuse("The cancelled process check is still stopping."),
                                P.STALE: refuse("Generate again first: the program changed.")})
_put(P, Event.PROCESS_DECLINED, {P.WAITING_STOCK: go(P.NONE), P.NONE: ign("Nothing waited."),
                                 P.DONE: ign("The previous report stays."), P.STALE: ign("Nothing waited."),
                                 ALL: never("The dialog is closed before a check runs.")})
_put(P, Event.CANCEL_PROCESS, {
    P.RUNNING: go(P.CANCELLING, Act.SET_PROCESS_CANCEL, say="Cancelling the process check ..."),
    P.WAITING_STOCK: go(P.NONE, say="Process check cancelled before it started. The stock run goes on."),
    P.CANCELLING: refuse("The process check is already stopping."), ALL: refuse(_NO_PROC)})
_put(P, Event.PROCESS_FINISHED, {
    P.RUNNING: [go(P.STALE, Act.INSTALL_PROCESS, when=PLAN_STALE), go(P.DONE, Act.INSTALL_PROCESS)],
    P.CANCELLING: go(HISTORY, say="Process check cancelled: nothing changed. The previous report stays."),
    ALL: never("A process worker replies only while its check is the current one.")})
for _e in (Event.PROCESS_FAILED, Event.PROCESS_STOPPED):
    _put(P, _e, {P.RUNNING: go(HISTORY), P.CANCELLING: go(HISTORY),
                 ALL: never("A process worker replies only while its check is the current one.")})
_put(P, Event.STOCK_FINISHED, {
    P.WAITING_STOCK: [go(P.WAITING_STOCK, Act.ASK_PROCESS_CONSTANTS, when={S: S.RUNNING}),
                      go(P.NONE, say="Process check not started: the stock run was cancelled.")],
    ALL: ign("No check waits for the stock run.")})
for _e in (Event.STOCK_FAILED, Event.STOCK_STOPPED):
    _put(P, _e, {P.WAITING_STOCK: go(P.NONE, say="Process check not started: the stock run did not finish."),
                 ALL: ign("No check waits for the stock run.")})
_P_CLEAR = {P.NONE: ign("No report to clear."),
            P.WAITING_STOCK: go(P.NONE, say="Process check not started: the result it was asked for is gone."),
            P.RUNNING: go(P.NONE, Act.ABANDON_PROCESS), P.CANCELLING: go(P.NONE, Act.ABANDON_PROCESS),
            P.DONE: go(P.NONE, Act.CLEAR_PROCESS), P.STALE: go(P.NONE, Act.CLEAR_PROCESS)}
for _e in _NEW_PLAN + (Event.STOCK_CLEARED, Event.STOCK_LOADED):
    _put(P, _e, dict(_P_CLEAR))
_put(P, Event.GEN_FINISHED, {
    P.NONE: ign("No report to clear."),
    P.WAITING_STOCK: [go(P.NONE, when=GEN_RUNS, say="Process check not started: a new result arrived."),
                      ign("Dropped with its Generate.")],
    P.RUNNING: [go(P.NONE, Act.ABANDON_PROCESS, when=GEN_RUNS), ign("Dropped with its Generate.")],
    P.CANCELLING: [go(P.NONE, Act.ABANDON_PROCESS, when=GEN_RUNS), ign("Dropped with its Generate.")],
    P.DONE: [go(P.NONE, Act.CLEAR_PROCESS, when=GEN_RUNS), ign("Dropped with its Generate.")],
    P.STALE: [go(P.NONE, Act.CLEAR_PROCESS, when=GEN_RUNS), ign("Dropped with its Generate.")]})
for _e in (Event.INPUTS_EDITED, Event.UNDONE):
    _put(P, _e, {P.DONE: [go(P.STALE, when=PLAN_CURRENT), ign("The plan was not current.")],
                 P.RUNNING: ign("Marked when the report arrives."),
                 ALL: ign("No finished report to mark.")})
_put(P, Event.INPUTS_RESTORED, {P.STALE: [go(P.DONE, when=NO_UNDO), ign(_UNDO_KEEPS)],
                                ALL: ign("Only a marked report is unmarked.")})
for _e in (Event.RESULT_ADOPTED, Event.RESULT_DROPPED):
    _put(P, _e, {P.STALE: go(P.DONE), ALL: ign("Only a marked report is unmarked.")})
_put(P, Event.CLOSE, {P.RUNNING: go(P.CANCELLING, Act.SET_PROCESS_CANCEL), P.WAITING_STOCK: go(P.NONE),
                      ALL: ign("No process check to stop.")})
for _e in (Event.RESULT_HAS_ERRORS, Event.GEN_WAIT, Event.GEN_STARTED, Event.GEN_PREP_FAILED,
           Event.CANCEL_GENERATE, Event.GEN_FAILED, Event.GEN_STOPPED, Event.STOCK_STARTED, Event.CANCEL_STOCK):
    _put(P, _e, {ALL: ign("The report belongs to the stock run on screen, which stays.")})

# ---- Model evaluation (the model controller reports; this region mirrors it for the guards of the others)
_put(M, Event.MODEL_EDITED, {M.IDLE: go(M.PENDING), ALL: ign("An evaluation is already due or running.")})
_put(M, Event.MODEL_STARTED, {M.IDLE: go(M.EVALUATING), M.PENDING: go(M.EVALUATING),
                              M.RESTARTING: go(M.EVALUATING),
                              ALL: never("One evaluation runs at a time.")})
_put(M, Event.MODEL_RESTART, {M.EVALUATING: go(M.RESTARTING), M.CANCELLING: go(M.RESTARTING),
                              M.RESTARTING: ign("Already restarting."),
                              ALL: never("A restart needs a running evaluation.")})
_put(M, Event.CANCEL_MODEL, {M.EVALUATING: go(M.CANCELLING), M.CANCELLING: refuse("Already stopping."),
                             M.RESTARTING: refuse("The model is evaluated again after your edit."),
                             ALL: refuse("No model evaluation is running.")})
_put(M, Event.MODEL_FINISHED, {M.EVALUATING: go(M.IDLE), M.CANCELLING: go(M.IDLE), M.RESTARTING: go(M.IDLE),
                               ALL: never("A model worker replies only while it runs.")})
_put(M, Event.MODEL_FAILED, {M.EVALUATING: go(M.IDLE), M.CANCELLING: go(M.IDLE), M.RESTARTING: go(M.IDLE),
                             ALL: never("A model worker replies only while it runs.")})
_put(M, Event.MODEL_STOPPED, {M.IDLE: ign("Nothing ran."), ALL: go(M.IDLE)})
_put(M, Event.CLOSE, {M.EVALUATING: go(M.CANCELLING), M.RESTARTING: go(M.CANCELLING), M.PENDING: go(M.IDLE),
                      ALL: ign("No evaluation to stop.")})

# ---- Detection
_put(Detect, Event.DETECT_STARTED, {Detect.IDLE: go(Detect.RUNNING),
                                    Detect.RUNNING: never("One detection runs at a time; more jobs queue.")})
_put(Detect, Event.DETECT_FINISHED, {Detect.RUNNING: go(Detect.IDLE),
                                     Detect.IDLE: never("A detection ends only after it started.")})

# ---- Jog collision cell
_put(Jog, Event.JOG_LOADING, {Jog.LOADING: ign("Already loading."), ALL: go(Jog.LOADING)})
_put(Jog, Event.JOG_LOADED, {Jog.LOADING: go(Jog.READY), ALL: never("A cell is built only after loading began.")})
_put(Jog, Event.JOG_ANSWERED, {Jog.READY: ign("Still ready."), ALL: go(Jog.READY)})
_put(Jog, Event.JOG_UNAVAILABLE, {Jog.UNAVAILABLE: ign("Still not installed."), ALL: go(Jog.UNAVAILABLE)})
_put(Jog, Event.JOG_FAILED, {Jog.FAILED: ign("Still failed."), ALL: go(Jog.FAILED)})

# ---- Station file
_put(Document, Event.DOC_CHANGED, {Document.SAVED: go(Document.CHANGED), Document.CHANGED: ign("Already changed.")})
_put(Document, Event.DOC_SAVED, {Document.CHANGED: go(Document.SAVED), Document.SAVED: ign("Already saved.")})
_put(Document, Event.STATION_REPLACED, {Document.CHANGED: go(Document.SAVED),
                                        Document.SAVED: ign("The new station is the saved one.")})

# ---- Undo (an undo or redo since the result on screen: that result stays changed until a new one replaces it)
_put(U, Event.UNDONE, {U.CLEAN: go(U.UNDONE), U.UNDONE: ign("Already undone since the result.")})
_put(U, Event.GEN_FINISHED, {U.UNDONE: [go(U.CLEAN, when=GEN_RUNS), ign("Dropped with its Generate.")],
                             U.CLEAN: ign("No undo to forget.")})
for _e in _NEW_PLAN + (Event.RESULT_ADOPTED, Event.RESULT_DROPPED):
    _put(U, _e, {U.UNDONE: go(U.CLEAN), U.CLEAN: ign("No undo to forget.")})

# Every event a region has no row for is foreign to it: ignored in every state, with this reason.
FOREIGN = "Belongs to another region; this region does not depend on it."
for _r in REGIONS:
    for _e in Event:
        if _e not in TABLE[_r]:
            TABLE[_r][_e] = {ALL: [Cell(IGNORE, None, (), FOREIGN)]}
OWN_EVENTS = {r: tuple(e for e in Event if TABLE[r][e].get(ALL, [None])[0] is None
                       or TABLE[r][e][ALL][0].why != FOREIGN or len(TABLE[r][e]) > 1) for r in REGIONS}


# ---------------------------------------------------------------- what the user may do
@dataclass(frozen=True)
class Need:
    region: type
    ok: FrozenSet
    why: Dict[object, str] = field(default_factory=dict)     # state -> reason; ALL -> the default reason


def _need(region, ok, **why_by_name) -> Need:
    why = {(ALL if k == "default" else region[k]): v for k, v in why_by_name.items()}
    return Need(region, frozenset(ok if isinstance(ok, (tuple, list, set, frozenset)) else (ok,)), why)


_N_WINDOW = _need(W, (W.STARTING, W.READY), default=_W_BUSY)
_N_GEN_IDLE = _need(G, G.IDLE, PREPARING="Generate is waiting for a detection.",
                    RUNNING="Generate is running.", CANCELLING="The cancelled Generate is still stopping.")
_N_MODEL_IDLE = _need(M, M.IDLE, default="The part model is being evaluated.")
_PLAN_WHY = dict(NONE="There is no result yet. Generate first (F5).",
                 STALE="The program changed since it was generated. Generate again (F5).",
                 OUTDATED="The part or the tools were replaced. Generate again (F5).")
_N_PLAN_USABLE = _need(R, (R.FRESH, R.BLOCKED, R.REPLAY), **_PLAN_WHY)
_N_PLAN_OWN = _need(R, (R.FRESH, R.BLOCKED), REPLAY="This is a replay. Generate the program first (F5).",
                    **_PLAN_WHY)

REQUIRES: Dict[Action, Tuple[Need, ...]] = {
    Action.GENERATE: (
        _N_WINDOW,
        _need(G, (G.IDLE, G.PREPARING), RUNNING="Generate is running. Wait for it, or cancel it (Esc).",
              CANCELLING="The cancelled Generate is still stopping. Wait a moment."),
        _need(M, M.IDLE, default="The part model is being evaluated. Generate when it is done.")),
    Action.CANCEL_GENERATE: (
        _need(G, (G.PREPARING, G.RUNNING), IDLE="No Generate is running.",
              CANCELLING="Generate is already stopping."),),
    Action.POST: (
        _N_WINDOW, _N_GEN_IDLE, _N_MODEL_IDLE,
        _need(R, R.FRESH, BLOCKED="The result has errors. The Problems tab lists them.",
              REPLAY="This is a replay. It is shown, not posted. Generate, then post.", **_PLAN_WHY),
        _need(S, (S.NONE, S.DONE, S.STALE),
              RUNNING="The stock run is still working, and Post reads its leftover check. Wait, or cancel it.",
              CANCELLING="The stock run is still stopping.")),
    Action.STOCK_RUN: (
        _N_WINDOW,
        _need(G, G.IDLE, default="Generate is running. The stock is cut when it has finished."),
        _N_PLAN_USABLE,
        _need(S, S.NONE, RUNNING="The stock run is already running.",
              CANCELLING="The cancelled stock run is still stopping.", DONE="The stock run exists.",
              STALE="Generate again first: the program changed.")),
    Action.CANCEL_STOCK: (
        _need(S, S.RUNNING, CANCELLING="The stock run is already stopping.", default=_NO_STOCK),),
    Action.PROCESS_CHECK: (
        _N_WINDOW, _N_GEN_IDLE, _N_PLAN_USABLE,
        _need(S, (S.NONE, S.RUNNING, S.DONE), CANCELLING="The stock run is still stopping.",
              STALE="Generate again first: the program changed."),
        _need(P, (P.NONE, P.DONE), WAITING_STOCK="A process check already waits for the stock run.",
              RUNNING="A process check is running. Wait for it, or cancel it (Esc).",
              CANCELLING="The cancelled process check is still stopping.",
              STALE="Generate again first: the program changed.")),
    Action.PROCESS_START: (
        _N_WINDOW, _N_GEN_IDLE, _N_PLAN_USABLE,
        _need(S, S.DONE, default="The process check needs a finished stock run."),
        _need(P, (P.NONE, P.DONE, P.WAITING_STOCK), RUNNING="A process check is running.",
              CANCELLING="The cancelled process check is still stopping.",
              STALE="Generate again first: the program changed.")),
    Action.CANCEL_PROCESS: (
        _need(P, (P.WAITING_STOCK, P.RUNNING), CANCELLING="The process check is already stopping.",
              default=_NO_PROC),),
    Action.CANCEL_MODEL: (
        _need(M, M.EVALUATING, CANCELLING="Already stopping.",
              RESTARTING="The model is evaluated again after your edit.",
              default="No model evaluation is running."),),
    Action.SETUP_SHEET: (_N_PLAN_OWN,),
    Action.SAVE_RESULT: (_N_GEN_IDLE, _N_PLAN_OWN),
    Action.LEFTOVER_MAP: (
        _need(S, S.DONE, NONE="There is no stock run. Generate (F5) and tick Stock.",
              RUNNING="The stock run is still working.", CANCELLING="The stock run is still stopping.",
              STALE="The stock run belongs to the program before your edit. Generate again (F5)."),),
    Action.PLAY: (_need(R, (R.FRESH, R.BLOCKED, R.STALE, R.OUTDATED, R.REPLAY),
                        NONE="There is nothing to play. Generate first (F5)."),),
    Action.CHANGE_STATION: (_N_WINDOW,),
    # an undo or redo changes the program: not while something works from it
    Action.UNDO: (
        _N_WINDOW,
        _need(G, G.IDLE, PREPARING="Generate is waiting for a detection. Undo when it has run, or cancel it (Esc).",
              RUNNING="Generate is running. Undo when it has finished, or cancel it (Esc).",
              CANCELLING="The cancelled Generate is still stopping. Wait a moment."),
        _need(S, (S.NONE, S.DONE, S.STALE),
              RUNNING="The stock run is working. Undo when it has finished, or cancel it (Esc).",
              CANCELLING="The cancelled stock run is still stopping. Wait a moment."),
        _need(P, (P.NONE, P.DONE, P.STALE),
              WAITING_STOCK="A process check waits for the stock run. Undo when it has run, or cancel it (Esc).",
              RUNNING="The process check is running. Undo when it has finished, or cancel it (Esc).",
              CANCELLING="The cancelled process check is still stopping. Wait a moment."),
        _need(M, M.IDLE, default="The part model is being evaluated. Undo when it is done.")),
}

# An event a user request stands behind: fire() asks allowed() first.
REQUEST: Dict[Event, Action] = {
    Event.GEN_WAIT: Action.GENERATE, Event.GEN_STARTED: Action.GENERATE,
    Event.CANCEL_GENERATE: Action.CANCEL_GENERATE, Event.STOCK_STARTED: Action.STOCK_RUN,
    Event.CANCEL_STOCK: Action.CANCEL_STOCK, Event.PROCESS_WAIT: Action.PROCESS_CHECK,
    Event.PROCESS_STARTED: Action.PROCESS_START, Event.CANCEL_PROCESS: Action.CANCEL_PROCESS,
    Event.CANCEL_MODEL: Action.CANCEL_MODEL, Event.POSTED: Action.POST, Event.UNDONE: Action.UNDO,
}

# What can be cancelled, by region: (the running states, the action). Detection has no cancel; it says why.
CANCELLABLE = {Generate: ((G.PREPARING, G.RUNNING), Action.CANCEL_GENERATE),
               Stock: ((S.RUNNING,), Action.CANCEL_STOCK),
               Process: ((P.WAITING_STOCK, P.RUNNING), Action.CANCEL_PROCESS),
               Model: ((M.EVALUATING,), Action.CANCEL_MODEL)}
NOT_CANCELLABLE = {
    (Detect, Detect.RUNNING): "A detection cannot be stopped. It ends by itself.",
    (Jog, Jog.LOADING): "Loading the collision cell is one call into the collision library. It ends by itself.",
    (Model, M.RESTARTING): "The model stops by itself and is evaluated again after your edit.",
    (Model, M.PENDING): "The evaluation has not started yet.",
}
STOPPING = {Generate: (G.CANCELLING,), Stock: (S.CANCELLING,), Process: (P.CANCELLING,), Model: (M.CANCELLING,)}
WORKING = {Generate: (G.PREPARING, G.RUNNING, G.CANCELLING), Stock: (S.RUNNING, S.CANCELLING),
           Process: (P.WAITING_STOCK, P.RUNNING, P.CANCELLING),
           Model: (M.PENDING, M.EVALUATING, M.CANCELLING, M.RESTARTING), Detect: (Detect.RUNNING,),
           Jog: (Jog.LOADING,)}

# ---------------------------------------------------------------- words on screen
# mark: one of "ready", "check", "blocked", "running", "cancelled", "finished", "none". A mark always comes with
# its word (never colour alone). The sentence says the fact, then the way forward.
WORDS: Dict[object, Tuple[str, str, str]] = {
    R.NONE: ("none", "No result", "Generate program (F5)."),
    R.FRESH: ("ready", "Ready", "Result is current."),
    R.BLOCKED: ("blocked", "Blocked", "The result has errors. The Problems tab lists them."),
    R.STALE: ("check", "Check", "The program changed since it was generated. Generate again (F5)."),
    R.OUTDATED: ("check", "Check", "The part or the tools were replaced. Generate again (F5)."),
    R.REPLAY: ("check", "Check", "Replay only. It is shown, not posted."),
    G.IDLE: ("none", "", ""), G.PREPARING: ("running", "Running", "Generate waits for a detection."),
    G.RUNNING: ("running", "Running", "Generate is running."),
    G.CANCELLING: ("running", "Stopping", "Generate is stopping at the next safe point."),
    S.NONE: ("none", "No stock run", ""), S.RUNNING: ("running", "Running", "The stock is being cut."),
    S.CANCELLING: ("running", "Stopping", "The stock run is stopping."),
    S.DONE: ("finished", "Finished", "The cut stock belongs to the result on screen."),
    S.STALE: ("check", "Check", "The cut stock belongs to the program before your edit."),
    P.NONE: ("none", "No report", ""), P.WAITING_STOCK: ("running", "Running", "Waiting for the stock run."),
    P.RUNNING: ("running", "Running", "The process check is running."),
    P.CANCELLING: ("running", "Stopping", "The process check is stopping."),
    P.DONE: ("finished", "Finished", "The report belongs to the result on screen."),
    P.STALE: ("check", "Check", "The report belongs to the program before your edit."),
    Post.NOT_POSTED: ("none", "Not posted", ""), Post.POSTED: ("finished", "Posted", "The program was posted."),
    Jog.NOT_LOADED: ("none", "not loaded", ""), Jog.LOADING: ("running", "loading", ""),
    Jog.READY: ("ready", "ready", ""), Jog.UNAVAILABLE: ("check", "not installed", ""),
    Jog.FAILED: ("check", "failed", ""),
    Document.SAVED: ("none", "", ""), Document.CHANGED: ("check", "Not saved", "The station has unsaved changes."),
}


# ---------------------------------------------------------------- the machine
@dataclass
class Outcome:
    event: Event
    refused: str = ""                                   # the user's request is not possible now: the reason
    changes: Dict[type, Tuple[object, object]] = field(default_factory=dict)   # region -> (before, after)
    actions: List[Act] = field(default_factory=list)    # in the order to run them
    says: List[str] = field(default_factory=list)
    impossible: List[str] = field(default_factory=list)  # "never" cells that were hit (a defect to report)
    ignored: Dict[type, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.refused and not self.impossible

    def has(self, act: Act) -> bool:
        return act in self.actions


class Machine:
    """The configuration (one state per region) and the two calls: fire(event) and allowed(action)."""

    def __init__(self, config: Optional[Dict[type, object]] = None):
        self.config: Dict[type, object] = dict(INITIAL)
        if config:
            self.config.update(config)
        self.history: Dict[type, object] = {r: s[0] for r, s in REMEMBER.items()}
        self.seq = 0                                      # counts accepted events
        self.started: Dict[type, int] = {}                # region -> seq at which it last began to work
        self.log: List[Tuple[Event, str]] = []            # refusals and impossible events (the last 200)

    def state(self, region):
        return self.config[region]

    def is_in(self, region, *states) -> bool:
        return self.config[region] in states

    # ---- queries
    def allowed(self, action: Action) -> Tuple[bool, str]:
        """(True, "") or (False, the reason in plain words)."""
        for n in REQUIRES[action]:
            s = self.config[n.region]
            if s not in n.ok:
                return False, n.why.get(s) or n.why.get(ALL) or "{}: {}.".format(REGION_TITLES[n.region], s.value)
        return True, ""

    def cancel_target(self) -> Optional[Tuple[type, Action]]:
        """The running operation Cancel (Esc) stops: the one that began last. None when nothing can be cancelled."""
        best = None
        for region, (states, action) in CANCELLABLE.items():
            if self.config[region] in states and (best is None or self.started.get(region, 0) > best[0]):
                best = (self.started.get(region, 0), region, action)
        return None if best is None else (best[1], best[2])

    def cancel_reason(self) -> str:
        """Why Cancel is off, in words: what runs that cannot be stopped, or that nothing runs."""
        for region, states in STOPPING.items():
            if self.config[region] in states:
                return "{} is stopping at the next safe point.".format(REGION_TITLES[region])
        for (region, state), why in NOT_CANCELLABLE.items():
            if self.config[region] is state:
                return why
        return "Nothing is running."

    def working(self) -> List[type]:
        """The regions that work now (running, stopping or waiting), oldest first."""
        out = [r for r, states in WORKING.items() if self.config[r] in states]
        return sorted(out, key=lambda r: self.started.get(r, 0))

    # ---- the one way to change state
    def cell(self, region, event: Event, config: Optional[Dict[type, object]] = None) -> Cell:
        """The cell that applies to `region` for `event` in `config` (default: now). KeyError when the table has
        none (the tests prove it never has none)."""
        cfg = self.config if config is None else config
        row = TABLE[region][event]
        alts = row.get(cfg[region]) or row[ALL]
        for c in alts:
            if all(cfg[r] in states for r, states in c.when):
                return c
        raise KeyError("no alternative applies: {} {} {}".format(region.__name__, cfg[region].name, event.name))

    def fire(self, event: Event) -> Outcome:
        out = Outcome(event)
        act = REQUEST.get(event)
        if act is not None:
            ok, why = self.allowed(act)
            if not ok:
                out.refused = why
                self._note(event, "refused: " + why)
                return out
        pre = dict(self.config)
        cells = {r: self.cell(r, event, pre) for r in REGIONS}
        for r, c in cells.items():
            if c.kind == REFUSE:                          # one region refuses: nothing changes anywhere
                out.refused = c.why
                self._note(event, "refused: " + c.why)
                return out
        self.seq += 1
        for r in REGIONS:
            c = cells[r]
            if c.kind == NEVER:
                text = "{} in state '{}' got '{}': {}".format(REGION_TITLES[r], pre[r].value, event.value, c.why)
                out.impossible.append(text)
                self._note(event, "impossible: " + text)
            elif c.kind == IGNORE:
                out.ignored[r] = c.why
            else:
                nxt = self._resolve(r, c.next, pre)
                if pre[r] in REMEMBER.get(r, ()) and nxt is not pre[r]:
                    self.history[r] = pre[r]
                if nxt is not pre[r]:
                    out.changes[r] = (pre[r], nxt)
                    if nxt in WORKING.get(r, ()) and pre[r] not in WORKING.get(r, ()):
                        self.started[r] = self.seq
                self.config[r] = nxt
                out.actions.extend(a for a in c.actions if a not in out.actions)
                if c.why:
                    out.says.append(c.why)
        out.actions.sort(key=lambda a: a.value)
        return out

    def _resolve(self, region, nxt, pre):
        if nxt is not HISTORY:
            return nxt
        s = self.history[region]
        if region is Process and s is P.DONE and pre[R] is R.STALE:
            return P.STALE                                # the report it returns to was marked meanwhile
        return s

    def _note(self, event: Event, text: str) -> None:
        self.log.append((event, text))
        del self.log[:-200]


# ---------------------------------------------------------------- the tables as text (docs/STUDIO_STATES.md)
def _cell_text(alts: List[Cell]) -> str:
    out = []
    for c in alts:
        g = ""
        if c.when:
            g = " when " + " and ".join("{} is {}".format(REGION_TITLES[r], " or ".join(sorted(s.value for s in ss)))
                                        for r, ss in c.when)
        if c.kind == GO:
            t = "to {}".format("the remembered state" if c.next is HISTORY else c.next.value.upper())
            if c.actions:
                t += " [" + ", ".join(a.name for a in c.actions) + "]"
        elif c.kind == IGNORE:
            t = "ignored ({})".format(c.why)
        elif c.kind == REFUSE:
            t = "refused: {}".format(c.why)
        else:
            t = "CANNOT HAPPEN: {}".format(c.why)
        out.append(t + g)
    return "; else ".join(out)


def tables_markdown() -> str:
    """Every region's table: one row per (event, state) the region reacts to. Events a region ignores in every
    state because they belong to another region are counted, not listed."""
    lines: List[str] = []
    for r in REGIONS:
        lines += ["### {}".format(REGION_TITLES[r]), "",
                  "States: {}. Initial: {}.".format(", ".join(s.value.upper() for s in r), INITIAL[r].value.upper()),
                  "", "| Event | State | What happens |", "|---|---|---|"]
        foreign = 0
        for e in Event:
            row = TABLE[r][e]
            if len(row) == 1 and ALL in row and row[ALL][0].why == FOREIGN:
                foreign += 1
                continue
            for s in r:
                alts = row.get(s) or row[ALL]
                lines.append("| {} | {} | {} |".format(e.value, s.value.upper(), _cell_text(alts)))
        lines += ["", "{} other events are ignored in every state: they belong to other regions.".format(foreign),
                  ""]
    lines += ["### What the user may do", "", "| Action | Possible when | Reason shown when not |", "|---|---|---|"]
    for a, needs in REQUIRES.items():
        for n in needs:
            ok = " or ".join(s.value.upper() for s in n.region if s in n.ok)
            why = "; ".join("{}: {}".format("else" if k is ALL else k.value.upper(), v) for k, v in n.why.items())
            lines.append("| {} | {} is {} | {} |".format(a.value, REGION_TITLES[n.region], ok, why))
    return "\n".join(lines) + "\n"


def counts() -> Dict[str, int]:
    """Sizes of the tables: regions, states, events, cells by kind."""
    kinds = {GO: 0, IGNORE: 0, REFUSE: 0, NEVER: 0, "foreign": 0}
    cells = 0
    for r in REGIONS:
        for e in Event:
            row = TABLE[r][e]
            for s in r:
                alts = row.get(s) or row.get(ALL)
                cells += 1
                if alts[0].why == FOREIGN:
                    kinds["foreign"] += 1
                else:
                    kinds[alts[0].kind] += 1
    return dict(regions=len(REGIONS), states=sum(len(r) for r in REGIONS), events=len(Event), cells=cells, **kinds)


if __name__ == "__main__":      # python -m lithocam.studio.states  ->  the tables of docs/STUDIO_STATES.md
    import sys
    sys.stdout.write(tables_markdown())

__all__ = ["Machine", "Outcome", "Event", "Action", "Act", "Window", "Generate", "Result", "Stock", "Process",
           "Model", "Detect", "Jog", "Post", "Document", "Undo", "REGIONS", "REGION_TITLES", "TABLE", "REQUIRES", "REQUEST", "WORDS",
           "CANCELLABLE", "NOT_CANCELLABLE", "INITIAL", "tables_markdown", "counts"]
