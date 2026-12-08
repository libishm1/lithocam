# Studio operation states

What the studio may do at any moment is decided by one explicit state machine, `lithocam.studio.states` (no Qt).
The window (`studio.app.Studio`) holds the data: the plan, the stock run, the report, the worker handles. The
machine holds which of them count, what runs, and what the user may do. Before this, the same facts lived in
scattered flags that could disagree.

Size: 11 regions, 43 states, 54 events. 2322 cells (state x event), every one defined:
296 transitions, 309 ignored on purpose with a reason, 29 refusals with a reason, 53 declared
impossible, 1635 that belong to another region.

## The method

The machine is a statechart. The regions are parallel: each is in exactly one state. An event is offered to every
region. A guard reads the states the other regions had before the event. Two calls are the whole interface:

    out = window.machine.fire(Event.GEN_STARTED)     # Outcome: changes, actions, lines to say, or a refusal
    ok, why = window.allowed("POST")                 # may the user do this now; if not, why (plain words)

A cell of the table is one of four kinds.

| Kind | Meaning |
|---|---|
| go | A transition: the next state, the actions the window runs, a line for the log. |
| ignore | Nothing changes, on purpose. The table says why. |
| refuse | The user asked for something that is not possible now. Nothing changes anywhere. The reason is shown. |
| never | Cannot happen. If it does, that region does not change and the log gets an "Internal state error" line. |

An event that a user request stands behind is bound to an action (`REQUEST`). `fire` asks `allowed` first. So the
reason beside a control that is off and the reason of the refusal are the same text. The window shows that text
beside Generate and Post ("Post is off: ..."), in the tooltip of every action it turns off, and in the log.

A region may remember a state and return to it (`HISTORY`): a result that was edited and then restored returns to
"fresh" or "blocked", whichever it was; a process check that was cancelled returns to "none" or "done".

## The regions

| Region | What it tracks | Where the data is |
|---|---|---|
| Window | starting, ready, closing, closed | the window itself |
| Generate | idle, preparing (waits for a detection), running, cancelling | `_expander`, `_gen_flight` |
| Program result | none, fresh, blocked (has errors), stale (edited since), outdated (part or tools replaced), replay | `expansion`, `_expanded_prog` |
| Stock run | none, running, cancelling, done, stale | `stock_run`, `_stock_worker` |
| Process check | none, waiting for the stock run, running, cancelling, done, stale | `process_report`, `_process_worker` |
| Model evaluation | idle, edit pending, evaluating, cancelling, restarting | `studio.model_ui.ModelController` reports it |
| Detection | idle, running | the same controller |
| Jog collision cell | not loaded, loading, ready, not installed, failed | the jog checker thread |
| Posting | not posted, posted (set only after the file is written) | `_posted_key` |
| Station file | saved, changed (the station differs from the one last opened, made new or saved) | `_saved_json` |
| Undo | clean, undone (an Undo or Redo since the result on screen: it stays changed until a new result) | `_undo` (studio.undo.UndoStack) |

New, Open and closing the window ask before unsaved changes are lost, and deleting a step or a program asks
first, in interactive runs (`Studio.ask_before_discard`, set by `main()`; off for windows made by code and tests).

The post gate is not part of the machine and is unchanged: its conditions, its questions and the recorded Yes are
in `Studio._post_run`. `Studio.post_gate()` reads the same conditions without posting and says what Post would do:
ready (it posts), check (it asks for a recorded Yes), blocked (it refuses). Rows 8 and 9 of the "Part to program"
list show that state.

## The invariants

1. At most one Generate, one stock run and one process check run at a time.
2. Post is possible only on a fresh result, and only while nothing that feeds it runs: no Generate (running,
   cancelling or preparing), no model evaluation (pending or running), no stock run (running or cancelling).
3. A result is fresh only if it was planned from a snapshot of exactly the station, program, part and tools on
   screen. Generate plans on a deep copy of the station and the program; the key of the plan is the key of that
   copy. An edit ends "fresh" at once (stale; editing it back brings it back, an Undo or Redo does not). A replaced part or tool library
   makes it outdated; only a new Generate helps.
4. A cancelled or failed operation leaves the previous result untouched and says so. A result that arrives after
   Cancel was pressed is dropped.
5. Every running operation can be cancelled, or the Cancel button says why not.
6. A stock run and a process report never outlive the result they were made from, and are marked when their
   inputs were edited.
7. Closing the window tells every worker to stop and waits for it.
8. Nothing is posted, saved as a result, or written to a setup sheet from a stale, outdated or replayed result.
9. Every refusal has a reason in words; the same words are on screen beside the control that is off.
10. No (state, event) pair is undefined.

`tests/test_studio_states.py` checks 1 to 6 and 8 to 10 on the machine under random event sequences;
`tests/test_studio_states_gui.py` checks the window against the machine, 7 included.

## Cancel

Cancel (Esc, the toolbar button, the progress panel's button) stops the running operation that began last.

| Operation | Where the token is checked | What is never interrupted |
|---|---|---|
| Generate | every program step, every wait on a worker process; its worker processes are stopped | loading the collision cell (one call) |
| Stock run | before every cut (CPU path), before every batch (GPU path) | one cut, one snapshot mesh, the forward kinematics of one segment, one GPU batch |
| Process check | every cut step, between the stages, every iteration of the part check's solver | building the voxel model of the part check, the tool wear and feed limit tables (one call each) |
| Model evaluation | every modifier of the stack | one modifier |
| Detection | not cancellable; it ends by itself and the panel says so | all of it |

A cancelled stock run leaves no cut stock (a run starts only when there is none). A cancelled process check leaves
the previous report in place.

## How to add a state, an event or an operation

1. Add the state to its region's `Enum`, or the event to `Event`, in `studio/states.py`.
2. Give every region a cell for a new event with `_put(region, event, {state: cell})`. A region that does not
   care needs no row: it gets the "belongs to another region" cell. For a new state, add its cell to every row of
   its region that does not use `ALL`.
3. If the user can ask for it, add an `Action`, its `REQUIRES` (each need with its reason in plain words), and
   bind the request event in `REQUEST`.
4. For a new long operation: a region with running and cancelling states, an entry in `CANCELLABLE` (or in
   `NOT_CANCELLABLE` with the reason), `WORKING` and `STOPPING`; a worker with a cancel token; in the window a
   start method that fires the start event first, a done method that maps the worker's reply to finished, failed
   or stopped, and an install method the machine's action calls.
5. Run `python -m lithocam.studio.states` and paste its output over the tables below, or run
   `tests/test_studio_states.py`: it fails while a pair is undefined, a state is unreachable or has no way out,
   an invariant breaks, or this document differs from the code.

The window never sets a flag to say what runs. It fires an event and runs the actions that come back.

## The tables (generated from the code)

### Window

States: STARTING, READY, CLOSING, CLOSED. Initial: STARTING.

| Event | State | What happens |
|---|---|---|
| start-up finished | STARTING | to READY |
| start-up finished | READY | CANNOT HAPPEN: Start-up ends once. |
| start-up finished | CLOSING | ignored (The window is closing.) |
| start-up finished | CLOSED | ignored (The window is closing.) |
| window close asked | STARTING | to CLOSING |
| window close asked | READY | to CLOSING |
| window close asked | CLOSING | ignored (Already closing.) |
| window close asked | CLOSED | ignored (Already closed.) |
| workers stopped, window closed | STARTING | CANNOT HAPPEN: Closed is reported only after a close was asked. |
| workers stopped, window closed | READY | CANNOT HAPPEN: Closed is reported only after a close was asked. |
| workers stopped, window closed | CLOSING | to CLOSED |
| workers stopped, window closed | CLOSED | ignored (Already closed.) |

51 other events are ignored in every state: they belong to other regions.

### Generate

States: IDLE, PREPARING, RUNNING, CANCELLING. Initial: IDLE.

| Event | State | What happens |
|---|---|---|
| window close asked | IDLE | ignored (No Generate to stop.) |
| window close asked | PREPARING | to IDLE [DROP_GEN_START] |
| window close asked | RUNNING | to CANCELLING [SET_GEN_CANCEL] |
| window close asked | CANCELLING | ignored (Generate is already stopping.) |
| station or program edited (key differs) | IDLE | ignored (Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| station or program edited (key differs) | PREPARING | ignored (Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| station or program edited (key differs) | RUNNING | ignored (Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| station or program edited (key differs) | CANCELLING | ignored (Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| edited back (key matches again) | IDLE | ignored (Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| edited back (key matches again) | PREPARING | ignored (Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| edited back (key matches again) | RUNNING | ignored (Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| edited back (key matches again) | CANCELLING | ignored (Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| an edit undone or redone (Edit menu) | IDLE | ignored (Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| an edit undone or redone (Edit menu) | PREPARING | ignored (Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| an edit undone or redone (Edit menu) | RUNNING | ignored (Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| an edit undone or redone (Edit menu) | CANCELLING | ignored (Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| part replaced | IDLE | ignored (No Generate to stop.) |
| part replaced | PREPARING | to IDLE [DROP_GEN_START] |
| part replaced | RUNNING | to CANCELLING [SET_GEN_CANCEL] |
| part replaced | CANCELLING | ignored (Generate is already stopping.) |
| tool library replaced | IDLE | ignored (No Generate to stop.) |
| tool library replaced | PREPARING | to IDLE [DROP_GEN_START] |
| tool library replaced | RUNNING | to CANCELLING [SET_GEN_CANCEL] |
| tool library replaced | CANCELLING | ignored (Generate is already stopping.) |
| station opened or made new | IDLE | ignored (No Generate to stop.) |
| station opened or made new | PREPARING | to IDLE [DROP_GEN_START] |
| station opened or made new | RUNNING | to CANCELLING [SET_GEN_CANCEL] |
| station opened or made new | CANCELLING | ignored (Generate is already stopping.) |
| robot changed | IDLE | ignored (No Generate to stop.) |
| robot changed | PREPARING | to IDLE [DROP_GEN_START] |
| robot changed | RUNNING | to CANCELLING [SET_GEN_CANCEL] |
| robot changed | CANCELLING | ignored (Generate is already stopping.) |
| table drive changed | IDLE | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| table drive changed | PREPARING | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| table drive changed | RUNNING | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| table drive changed | CANCELLING | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| saved result opened | IDLE | ignored (No Generate to stop.) |
| saved result opened | PREPARING | to IDLE [DROP_GEN_START] |
| saved result opened | RUNNING | to CANCELLING [SET_GEN_CANCEL] |
| saved result opened | CANCELLING | ignored (Generate is already stopping.) |
| replay opened | IDLE | ignored (No Generate to stop.) |
| replay opened | PREPARING | to IDLE [DROP_GEN_START] |
| replay opened | RUNNING | to CANCELLING [SET_GEN_CANCEL] |
| replay opened | CANCELLING | ignored (Generate is already stopping.) |
| plan assigned from outside | IDLE | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| plan assigned from outside | PREPARING | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| plan assigned from outside | RUNNING | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| plan assigned from outside | CANCELLING | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| plan removed from outside | IDLE | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| plan removed from outside | PREPARING | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| plan removed from outside | RUNNING | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| plan removed from outside | CANCELLING | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| the new plan has errors | IDLE | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| the new plan has errors | PREPARING | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| the new plan has errors | RUNNING | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| the new plan has errors | CANCELLING | ignored (Does not touch a Generate. Generate works on a snapshot taken at its start. The result is compared with the screen when it arrives.) |
| Generate asked, a detection is needed first | IDLE | to PREPARING |
| Generate asked, a detection is needed first | PREPARING | ignored (Already waiting for the detection.) |
| Generate asked, a detection is needed first | RUNNING | refused: A Generate is running. Wait for it, or cancel it (Esc). |
| Generate asked, a detection is needed first | CANCELLING | refused: The cancelled Generate is still stopping. Wait a moment. |
| Generate started | IDLE | to RUNNING |
| Generate started | PREPARING | to RUNNING |
| Generate started | RUNNING | refused: A Generate is running. Wait for it, or cancel it (Esc). |
| Generate started | CANCELLING | refused: The cancelled Generate is still stopping. Wait a moment. |
| the detection gave nothing | IDLE | CANNOT HAPPEN: Only a waiting Generate has a detection. |
| the detection gave nothing | PREPARING | to IDLE |
| the detection gave nothing | RUNNING | CANNOT HAPPEN: Only a waiting Generate has a detection. |
| the detection gave nothing | CANCELLING | CANNOT HAPPEN: Only a waiting Generate has a detection. |
| Cancel Generate | IDLE | refused: No Generate is running. |
| Cancel Generate | PREPARING | to IDLE [DROP_GEN_START] |
| Cancel Generate | RUNNING | to CANCELLING [SET_GEN_CANCEL] |
| Cancel Generate | CANCELLING | refused: Generate is already stopping. |
| Generate worker: plan ready | IDLE | CANNOT HAPPEN: A worker replies only while its Generate runs. |
| Generate worker: plan ready | PREPARING | CANNOT HAPPEN: A worker replies only while its Generate runs. |
| Generate worker: plan ready | RUNNING | to IDLE |
| Generate worker: plan ready | CANCELLING | to IDLE |
| Generate worker: failed | IDLE | CANNOT HAPPEN: A worker replies only while its Generate runs. |
| Generate worker: failed | PREPARING | CANNOT HAPPEN: A worker replies only while its Generate runs. |
| Generate worker: failed | RUNNING | to IDLE |
| Generate worker: failed | CANCELLING | to IDLE |
| Generate worker: stopped | IDLE | CANNOT HAPPEN: A worker replies only while its Generate runs. |
| Generate worker: stopped | PREPARING | CANNOT HAPPEN: A worker replies only while its Generate runs. |
| Generate worker: stopped | RUNNING | to IDLE |
| Generate worker: stopped | CANCELLING | to IDLE |

33 other events are ignored in every state: they belong to other regions.

### Program result

States: NONE, FRESH, BLOCKED, STALE, OUTDATED, REPLAY. Initial: NONE.

| Event | State | What happens |
|---|---|---|
| station or program edited (key differs) | NONE | ignored (No result to mark.) |
| station or program edited (key differs) | FRESH | to STALE |
| station or program edited (key differs) | BLOCKED | to STALE |
| station or program edited (key differs) | STALE | ignored (Already marked as changed.) |
| station or program edited (key differs) | OUTDATED | ignored (Already outdated.) |
| station or program edited (key differs) | REPLAY | ignored (A replay belongs to no station: it is never current.) |
| edited back (key matches again) | NONE | ignored (Only a changed result can match again.) |
| edited back (key matches again) | FRESH | ignored (Only a changed result can match again.) |
| edited back (key matches again) | BLOCKED | ignored (Only a changed result can match again.) |
| edited back (key matches again) | STALE | to the remembered state when Undo is no undo since the result; else ignored (An undo or redo never makes a result current again. Generate again (F5).) |
| edited back (key matches again) | OUTDATED | ignored (Only a changed result can match again.) |
| edited back (key matches again) | REPLAY | ignored (Only a changed result can match again.) |
| an edit undone or redone (Edit menu) | NONE | ignored (No result to mark.) |
| an edit undone or redone (Edit menu) | FRESH | to STALE |
| an edit undone or redone (Edit menu) | BLOCKED | to STALE |
| an edit undone or redone (Edit menu) | STALE | ignored (Already marked as changed.) |
| an edit undone or redone (Edit menu) | OUTDATED | ignored (Already outdated.) |
| an edit undone or redone (Edit menu) | REPLAY | ignored (A replay belongs to no station: it is never current.) |
| part replaced | NONE | ignored (No result to mark.) |
| part replaced | FRESH | to OUTDATED |
| part replaced | BLOCKED | to OUTDATED |
| part replaced | STALE | to OUTDATED |
| part replaced | OUTDATED | ignored (Already outdated.) |
| part replaced | REPLAY | ignored (A replay is never current.) |
| tool library replaced | NONE | ignored (No result to mark.) |
| tool library replaced | FRESH | to OUTDATED |
| tool library replaced | BLOCKED | to OUTDATED |
| tool library replaced | STALE | to OUTDATED |
| tool library replaced | OUTDATED | ignored (Already outdated.) |
| tool library replaced | REPLAY | ignored (A replay is never current.) |
| station opened or made new | NONE | ignored (No result to clear.) |
| station opened or made new | FRESH | to NONE [CLEAR_RESULT] |
| station opened or made new | BLOCKED | to NONE [CLEAR_RESULT] |
| station opened or made new | STALE | to NONE [CLEAR_RESULT] |
| station opened or made new | OUTDATED | to NONE [CLEAR_RESULT] |
| station opened or made new | REPLAY | to NONE [CLEAR_RESULT] |
| robot changed | NONE | ignored (No result to clear.) |
| robot changed | FRESH | to NONE [CLEAR_RESULT] |
| robot changed | BLOCKED | to NONE [CLEAR_RESULT] |
| robot changed | STALE | to NONE [CLEAR_RESULT] |
| robot changed | OUTDATED | to NONE [CLEAR_RESULT] |
| robot changed | REPLAY | to NONE [CLEAR_RESULT] |
| table drive changed | NONE | ignored (The key holds the table drive: 'edited' follows if it differs.) |
| table drive changed | FRESH | ignored (The key holds the table drive: 'edited' follows if it differs.) |
| table drive changed | BLOCKED | ignored (The key holds the table drive: 'edited' follows if it differs.) |
| table drive changed | STALE | ignored (The key holds the table drive: 'edited' follows if it differs.) |
| table drive changed | OUTDATED | ignored (The key holds the table drive: 'edited' follows if it differs.) |
| table drive changed | REPLAY | ignored (The key holds the table drive: 'edited' follows if it differs.) |
| saved result opened | NONE | to FRESH [INSTALL_RESULT] |
| saved result opened | FRESH | to FRESH [INSTALL_RESULT] |
| saved result opened | BLOCKED | to FRESH [INSTALL_RESULT] |
| saved result opened | STALE | to FRESH [INSTALL_RESULT] |
| saved result opened | OUTDATED | to FRESH [INSTALL_RESULT] |
| saved result opened | REPLAY | to FRESH [INSTALL_RESULT] |
| replay opened | NONE | to REPLAY [INSTALL_RESULT] |
| replay opened | FRESH | to REPLAY [INSTALL_RESULT] |
| replay opened | BLOCKED | to REPLAY [INSTALL_RESULT] |
| replay opened | STALE | to REPLAY [INSTALL_RESULT] |
| replay opened | OUTDATED | to REPLAY [INSTALL_RESULT] |
| replay opened | REPLAY | to REPLAY [INSTALL_RESULT] |
| plan assigned from outside | NONE | to FRESH |
| plan assigned from outside | FRESH | to FRESH |
| plan assigned from outside | BLOCKED | to FRESH |
| plan assigned from outside | STALE | to FRESH |
| plan assigned from outside | OUTDATED | to FRESH |
| plan assigned from outside | REPLAY | to FRESH |
| plan removed from outside | NONE | to NONE |
| plan removed from outside | FRESH | to NONE |
| plan removed from outside | BLOCKED | to NONE |
| plan removed from outside | STALE | to NONE |
| plan removed from outside | OUTDATED | to NONE |
| plan removed from outside | REPLAY | to NONE |
| the new plan has errors | NONE | CANNOT HAPPEN: Errors are reported right after a plan is installed. |
| the new plan has errors | FRESH | to BLOCKED |
| the new plan has errors | BLOCKED | ignored (Already blocked.) |
| the new plan has errors | STALE | CANNOT HAPPEN: Errors are reported right after a plan is installed. |
| the new plan has errors | OUTDATED | CANNOT HAPPEN: Errors are reported right after a plan is installed. |
| the new plan has errors | REPLAY | CANNOT HAPPEN: Errors are reported right after a plan is installed. |
| Generate asked, a detection is needed first | NONE | ignored (The previous result stays.) |
| Generate asked, a detection is needed first | FRESH | ignored (The previous result stays.) |
| Generate asked, a detection is needed first | BLOCKED | ignored (The previous result stays.) |
| Generate asked, a detection is needed first | STALE | ignored (The previous result stays.) |
| Generate asked, a detection is needed first | OUTDATED | ignored (The previous result stays.) |
| Generate asked, a detection is needed first | REPLAY | ignored (The previous result stays.) |
| Generate started | NONE | ignored (The previous result stays.) |
| Generate started | FRESH | ignored (The previous result stays.) |
| Generate started | BLOCKED | ignored (The previous result stays.) |
| Generate started | STALE | ignored (The previous result stays.) |
| Generate started | OUTDATED | ignored (The previous result stays.) |
| Generate started | REPLAY | ignored (The previous result stays.) |
| the detection gave nothing | NONE | ignored (The previous result stays.) |
| the detection gave nothing | FRESH | ignored (The previous result stays.) |
| the detection gave nothing | BLOCKED | ignored (The previous result stays.) |
| the detection gave nothing | STALE | ignored (The previous result stays.) |
| the detection gave nothing | OUTDATED | ignored (The previous result stays.) |
| the detection gave nothing | REPLAY | ignored (The previous result stays.) |
| Cancel Generate | NONE | ignored (The previous result stays.) |
| Cancel Generate | FRESH | ignored (The previous result stays.) |
| Cancel Generate | BLOCKED | ignored (The previous result stays.) |
| Cancel Generate | STALE | ignored (The previous result stays.) |
| Cancel Generate | OUTDATED | ignored (The previous result stays.) |
| Cancel Generate | REPLAY | ignored (The previous result stays.) |
| Generate worker: plan ready | NONE | to FRESH [INSTALL_RESULT] when Generate is running; else ignored (Dropped: the Generate was cancelled. The previous result stays.) |
| Generate worker: plan ready | FRESH | to FRESH [INSTALL_RESULT] when Generate is running; else ignored (Dropped: the Generate was cancelled. The previous result stays.) |
| Generate worker: plan ready | BLOCKED | to FRESH [INSTALL_RESULT] when Generate is running; else ignored (Dropped: the Generate was cancelled. The previous result stays.) |
| Generate worker: plan ready | STALE | to FRESH [INSTALL_RESULT] when Generate is running; else ignored (Dropped: the Generate was cancelled. The previous result stays.) |
| Generate worker: plan ready | OUTDATED | to FRESH [INSTALL_RESULT] when Generate is running; else ignored (Dropped: the Generate was cancelled. The previous result stays.) |
| Generate worker: plan ready | REPLAY | to FRESH [INSTALL_RESULT] when Generate is running; else ignored (Dropped: the Generate was cancelled. The previous result stays.) |
| Generate worker: failed | NONE | ignored (The previous result stays.) |
| Generate worker: failed | FRESH | ignored (The previous result stays.) |
| Generate worker: failed | BLOCKED | ignored (The previous result stays.) |
| Generate worker: failed | STALE | ignored (The previous result stays.) |
| Generate worker: failed | OUTDATED | ignored (The previous result stays.) |
| Generate worker: failed | REPLAY | ignored (The previous result stays.) |
| Generate worker: stopped | NONE | ignored (The previous result stays.) |
| Generate worker: stopped | FRESH | ignored (The previous result stays.) |
| Generate worker: stopped | BLOCKED | ignored (The previous result stays.) |
| Generate worker: stopped | STALE | ignored (The previous result stays.) |
| Generate worker: stopped | OUTDATED | ignored (The previous result stays.) |
| Generate worker: stopped | REPLAY | ignored (The previous result stays.) |

34 other events are ignored in every state: they belong to other regions.

### Stock run

States: NONE, RUNNING, CANCELLING, DONE, STALE. Initial: NONE.

| Event | State | What happens |
|---|---|---|
| window close asked | NONE | ignored (No stock run to stop.) |
| window close asked | RUNNING | to CANCELLING [SET_STOCK_CANCEL] |
| window close asked | CANCELLING | ignored (No stock run to stop.) |
| window close asked | DONE | ignored (No stock run to stop.) |
| window close asked | STALE | ignored (No stock run to stop.) |
| station or program edited (key differs) | NONE | ignored (No finished run to mark.) |
| station or program edited (key differs) | RUNNING | ignored (Marked when the run arrives.) |
| station or program edited (key differs) | CANCELLING | ignored (No finished run to mark.) |
| station or program edited (key differs) | DONE | to STALE when Program result is blocked or fresh; else ignored (The plan was not current.) |
| station or program edited (key differs) | STALE | ignored (No finished run to mark.) |
| edited back (key matches again) | NONE | ignored (Only a marked run is unmarked.) |
| edited back (key matches again) | RUNNING | ignored (Only a marked run is unmarked.) |
| edited back (key matches again) | CANCELLING | ignored (Only a marked run is unmarked.) |
| edited back (key matches again) | DONE | ignored (Only a marked run is unmarked.) |
| edited back (key matches again) | STALE | to DONE when Undo is no undo since the result; else ignored (An undo or redo never makes a result current again. Generate again (F5).) |
| an edit undone or redone (Edit menu) | NONE | ignored (No finished run to mark.) |
| an edit undone or redone (Edit menu) | RUNNING | ignored (Marked when the run arrives.) |
| an edit undone or redone (Edit menu) | CANCELLING | ignored (No finished run to mark.) |
| an edit undone or redone (Edit menu) | DONE | to STALE when Program result is blocked or fresh; else ignored (The plan was not current.) |
| an edit undone or redone (Edit menu) | STALE | ignored (No finished run to mark.) |
| part replaced | NONE | to NONE [CLEAR_STOCK] |
| part replaced | RUNNING | to NONE [CLEAR_STOCK] |
| part replaced | CANCELLING | to NONE [CLEAR_STOCK] |
| part replaced | DONE | to NONE [CLEAR_STOCK] |
| part replaced | STALE | to NONE [CLEAR_STOCK] |
| tool library replaced | NONE | to NONE [CLEAR_STOCK] |
| tool library replaced | RUNNING | to NONE [CLEAR_STOCK] |
| tool library replaced | CANCELLING | to NONE [CLEAR_STOCK] |
| tool library replaced | DONE | to NONE [CLEAR_STOCK] |
| tool library replaced | STALE | to NONE [CLEAR_STOCK] |
| station opened or made new | NONE | to NONE [CLEAR_STOCK] |
| station opened or made new | RUNNING | to NONE [CLEAR_STOCK] |
| station opened or made new | CANCELLING | to NONE [CLEAR_STOCK] |
| station opened or made new | DONE | to NONE [CLEAR_STOCK] |
| station opened or made new | STALE | to NONE [CLEAR_STOCK] |
| robot changed | NONE | to NONE [CLEAR_STOCK] |
| robot changed | RUNNING | to NONE [CLEAR_STOCK] |
| robot changed | CANCELLING | to NONE [CLEAR_STOCK] |
| robot changed | DONE | to NONE [CLEAR_STOCK] |
| robot changed | STALE | to NONE [CLEAR_STOCK] |
| table drive changed | NONE | to NONE [CLEAR_STOCK] |
| table drive changed | RUNNING | to NONE [CLEAR_STOCK] |
| table drive changed | CANCELLING | to NONE [CLEAR_STOCK] |
| table drive changed | DONE | to NONE [CLEAR_STOCK] |
| table drive changed | STALE | to NONE [CLEAR_STOCK] |
| saved result opened | NONE | to NONE [CLEAR_STOCK] |
| saved result opened | RUNNING | to NONE [CLEAR_STOCK] |
| saved result opened | CANCELLING | to NONE [CLEAR_STOCK] |
| saved result opened | DONE | to NONE [CLEAR_STOCK] |
| saved result opened | STALE | to NONE [CLEAR_STOCK] |
| replay opened | NONE | to NONE [CLEAR_STOCK] |
| replay opened | RUNNING | to NONE [CLEAR_STOCK] |
| replay opened | CANCELLING | to NONE [CLEAR_STOCK] |
| replay opened | DONE | to NONE [CLEAR_STOCK] |
| replay opened | STALE | to NONE [CLEAR_STOCK] |
| plan assigned from outside | NONE | ignored (Only a marked run is unmarked.) |
| plan assigned from outside | RUNNING | ignored (Only a marked run is unmarked.) |
| plan assigned from outside | CANCELLING | ignored (Only a marked run is unmarked.) |
| plan assigned from outside | DONE | ignored (Only a marked run is unmarked.) |
| plan assigned from outside | STALE | to DONE |
| plan removed from outside | NONE | ignored (Only a marked run is unmarked.) |
| plan removed from outside | RUNNING | ignored (Only a marked run is unmarked.) |
| plan removed from outside | CANCELLING | ignored (Only a marked run is unmarked.) |
| plan removed from outside | DONE | ignored (Only a marked run is unmarked.) |
| plan removed from outside | STALE | to DONE |
| the new plan has errors | NONE | ignored (The stock run belongs to the result on screen, which stays.) |
| the new plan has errors | RUNNING | ignored (The stock run belongs to the result on screen, which stays.) |
| the new plan has errors | CANCELLING | ignored (The stock run belongs to the result on screen, which stays.) |
| the new plan has errors | DONE | ignored (The stock run belongs to the result on screen, which stays.) |
| the new plan has errors | STALE | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate asked, a detection is needed first | NONE | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate asked, a detection is needed first | RUNNING | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate asked, a detection is needed first | CANCELLING | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate asked, a detection is needed first | DONE | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate asked, a detection is needed first | STALE | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate started | NONE | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate started | RUNNING | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate started | CANCELLING | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate started | DONE | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate started | STALE | ignored (The stock run belongs to the result on screen, which stays.) |
| the detection gave nothing | NONE | ignored (The stock run belongs to the result on screen, which stays.) |
| the detection gave nothing | RUNNING | ignored (The stock run belongs to the result on screen, which stays.) |
| the detection gave nothing | CANCELLING | ignored (The stock run belongs to the result on screen, which stays.) |
| the detection gave nothing | DONE | ignored (The stock run belongs to the result on screen, which stays.) |
| the detection gave nothing | STALE | ignored (The stock run belongs to the result on screen, which stays.) |
| Cancel Generate | NONE | ignored (The stock run belongs to the result on screen, which stays.) |
| Cancel Generate | RUNNING | ignored (The stock run belongs to the result on screen, which stays.) |
| Cancel Generate | CANCELLING | ignored (The stock run belongs to the result on screen, which stays.) |
| Cancel Generate | DONE | ignored (The stock run belongs to the result on screen, which stays.) |
| Cancel Generate | STALE | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate worker: plan ready | NONE | to NONE [CLEAR_STOCK] when Generate is running; else ignored (Dropped with its Generate: the stock run of the previous result stays.) |
| Generate worker: plan ready | RUNNING | to NONE [CLEAR_STOCK] when Generate is running; else ignored (Dropped with its Generate: the stock run of the previous result stays.) |
| Generate worker: plan ready | CANCELLING | to NONE [CLEAR_STOCK] when Generate is running; else ignored (Dropped with its Generate: the stock run of the previous result stays.) |
| Generate worker: plan ready | DONE | to NONE [CLEAR_STOCK] when Generate is running; else ignored (Dropped with its Generate: the stock run of the previous result stays.) |
| Generate worker: plan ready | STALE | to NONE [CLEAR_STOCK] when Generate is running; else ignored (Dropped with its Generate: the stock run of the previous result stays.) |
| Generate worker: failed | NONE | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate worker: failed | RUNNING | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate worker: failed | CANCELLING | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate worker: failed | DONE | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate worker: failed | STALE | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate worker: stopped | NONE | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate worker: stopped | RUNNING | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate worker: stopped | CANCELLING | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate worker: stopped | DONE | ignored (The stock run belongs to the result on screen, which stays.) |
| Generate worker: stopped | STALE | ignored (The stock run belongs to the result on screen, which stays.) |
| stock run started | NONE | to RUNNING |
| stock run started | RUNNING | refused: The stock run is already running. |
| stock run started | CANCELLING | refused: The cancelled stock run is still stopping. |
| stock run started | DONE | refused: The stock run exists. |
| stock run started | STALE | refused: Generate again first: the program changed. |
| Cancel stock run | NONE | refused: No stock run is running. |
| Cancel stock run | RUNNING | to CANCELLING [SET_STOCK_CANCEL] |
| Cancel stock run | CANCELLING | refused: The stock run is already stopping. |
| Cancel stock run | DONE | refused: No stock run is running. |
| Cancel stock run | STALE | refused: No stock run is running. |
| stock worker: run ready | NONE | CANNOT HAPPEN: A stock worker replies only while its run is the current one. |
| stock worker: run ready | RUNNING | to STALE [INSTALL_STOCK] when Program result is stale; else to DONE [INSTALL_STOCK] |
| stock worker: run ready | CANCELLING | to NONE |
| stock worker: run ready | DONE | CANNOT HAPPEN: A stock worker replies only while its run is the current one. |
| stock worker: run ready | STALE | CANNOT HAPPEN: A stock worker replies only while its run is the current one. |
| stock worker: failed | NONE | CANNOT HAPPEN: A stock worker replies only while its run is the current one. |
| stock worker: failed | RUNNING | to NONE |
| stock worker: failed | CANCELLING | to NONE |
| stock worker: failed | DONE | CANNOT HAPPEN: A stock worker replies only while its run is the current one. |
| stock worker: failed | STALE | CANNOT HAPPEN: A stock worker replies only while its run is the current one. |
| stock worker: stopped | NONE | CANNOT HAPPEN: A stock worker replies only while its run is the current one. |
| stock worker: stopped | RUNNING | to NONE |
| stock worker: stopped | CANCELLING | to NONE |
| stock worker: stopped | DONE | CANNOT HAPPEN: A stock worker replies only while its run is the current one. |
| stock worker: stopped | STALE | CANNOT HAPPEN: A stock worker replies only while its run is the current one. |
| stock run loaded | NONE | to STALE when Program result is stale; else to DONE |
| stock run loaded | RUNNING | to STALE when Program result is stale; else to DONE |
| stock run loaded | CANCELLING | to STALE when Program result is stale; else to DONE |
| stock run loaded | DONE | to STALE when Program result is stale; else to DONE |
| stock run loaded | STALE | to STALE when Program result is stale; else to DONE |
| stock run cleared | NONE | to NONE [CLEAR_STOCK] |
| stock run cleared | RUNNING | to NONE [CLEAR_STOCK] |
| stock run cleared | CANCELLING | to NONE [CLEAR_STOCK] |
| stock run cleared | DONE | to NONE [CLEAR_STOCK] |
| stock run cleared | STALE | to NONE [CLEAR_STOCK] |

26 other events are ignored in every state: they belong to other regions.

### Process check

States: NONE, WAITING FOR THE STOCK RUN, RUNNING, CANCELLING, DONE, STALE. Initial: NONE.

| Event | State | What happens |
|---|---|---|
| window close asked | NONE | ignored (No process check to stop.) |
| window close asked | WAITING FOR THE STOCK RUN | to NONE |
| window close asked | RUNNING | to CANCELLING [SET_PROCESS_CANCEL] |
| window close asked | CANCELLING | ignored (No process check to stop.) |
| window close asked | DONE | ignored (No process check to stop.) |
| window close asked | STALE | ignored (No process check to stop.) |
| station or program edited (key differs) | NONE | ignored (No finished report to mark.) |
| station or program edited (key differs) | WAITING FOR THE STOCK RUN | ignored (No finished report to mark.) |
| station or program edited (key differs) | RUNNING | ignored (Marked when the report arrives.) |
| station or program edited (key differs) | CANCELLING | ignored (No finished report to mark.) |
| station or program edited (key differs) | DONE | to STALE when Program result is blocked or fresh; else ignored (The plan was not current.) |
| station or program edited (key differs) | STALE | ignored (No finished report to mark.) |
| edited back (key matches again) | NONE | ignored (Only a marked report is unmarked.) |
| edited back (key matches again) | WAITING FOR THE STOCK RUN | ignored (Only a marked report is unmarked.) |
| edited back (key matches again) | RUNNING | ignored (Only a marked report is unmarked.) |
| edited back (key matches again) | CANCELLING | ignored (Only a marked report is unmarked.) |
| edited back (key matches again) | DONE | ignored (Only a marked report is unmarked.) |
| edited back (key matches again) | STALE | to DONE when Undo is no undo since the result; else ignored (An undo or redo never makes a result current again. Generate again (F5).) |
| an edit undone or redone (Edit menu) | NONE | ignored (No finished report to mark.) |
| an edit undone or redone (Edit menu) | WAITING FOR THE STOCK RUN | ignored (No finished report to mark.) |
| an edit undone or redone (Edit menu) | RUNNING | ignored (Marked when the report arrives.) |
| an edit undone or redone (Edit menu) | CANCELLING | ignored (No finished report to mark.) |
| an edit undone or redone (Edit menu) | DONE | to STALE when Program result is blocked or fresh; else ignored (The plan was not current.) |
| an edit undone or redone (Edit menu) | STALE | ignored (No finished report to mark.) |
| part replaced | NONE | ignored (No report to clear.) |
| part replaced | WAITING FOR THE STOCK RUN | to NONE |
| part replaced | RUNNING | to NONE [ABANDON_PROCESS] |
| part replaced | CANCELLING | to NONE [ABANDON_PROCESS] |
| part replaced | DONE | to NONE [CLEAR_PROCESS] |
| part replaced | STALE | to NONE [CLEAR_PROCESS] |
| tool library replaced | NONE | ignored (No report to clear.) |
| tool library replaced | WAITING FOR THE STOCK RUN | to NONE |
| tool library replaced | RUNNING | to NONE [ABANDON_PROCESS] |
| tool library replaced | CANCELLING | to NONE [ABANDON_PROCESS] |
| tool library replaced | DONE | to NONE [CLEAR_PROCESS] |
| tool library replaced | STALE | to NONE [CLEAR_PROCESS] |
| station opened or made new | NONE | ignored (No report to clear.) |
| station opened or made new | WAITING FOR THE STOCK RUN | to NONE |
| station opened or made new | RUNNING | to NONE [ABANDON_PROCESS] |
| station opened or made new | CANCELLING | to NONE [ABANDON_PROCESS] |
| station opened or made new | DONE | to NONE [CLEAR_PROCESS] |
| station opened or made new | STALE | to NONE [CLEAR_PROCESS] |
| robot changed | NONE | ignored (No report to clear.) |
| robot changed | WAITING FOR THE STOCK RUN | to NONE |
| robot changed | RUNNING | to NONE [ABANDON_PROCESS] |
| robot changed | CANCELLING | to NONE [ABANDON_PROCESS] |
| robot changed | DONE | to NONE [CLEAR_PROCESS] |
| robot changed | STALE | to NONE [CLEAR_PROCESS] |
| table drive changed | NONE | ignored (No report to clear.) |
| table drive changed | WAITING FOR THE STOCK RUN | to NONE |
| table drive changed | RUNNING | to NONE [ABANDON_PROCESS] |
| table drive changed | CANCELLING | to NONE [ABANDON_PROCESS] |
| table drive changed | DONE | to NONE [CLEAR_PROCESS] |
| table drive changed | STALE | to NONE [CLEAR_PROCESS] |
| saved result opened | NONE | ignored (No report to clear.) |
| saved result opened | WAITING FOR THE STOCK RUN | to NONE |
| saved result opened | RUNNING | to NONE [ABANDON_PROCESS] |
| saved result opened | CANCELLING | to NONE [ABANDON_PROCESS] |
| saved result opened | DONE | to NONE [CLEAR_PROCESS] |
| saved result opened | STALE | to NONE [CLEAR_PROCESS] |
| replay opened | NONE | ignored (No report to clear.) |
| replay opened | WAITING FOR THE STOCK RUN | to NONE |
| replay opened | RUNNING | to NONE [ABANDON_PROCESS] |
| replay opened | CANCELLING | to NONE [ABANDON_PROCESS] |
| replay opened | DONE | to NONE [CLEAR_PROCESS] |
| replay opened | STALE | to NONE [CLEAR_PROCESS] |
| plan assigned from outside | NONE | ignored (Only a marked report is unmarked.) |
| plan assigned from outside | WAITING FOR THE STOCK RUN | ignored (Only a marked report is unmarked.) |
| plan assigned from outside | RUNNING | ignored (Only a marked report is unmarked.) |
| plan assigned from outside | CANCELLING | ignored (Only a marked report is unmarked.) |
| plan assigned from outside | DONE | ignored (Only a marked report is unmarked.) |
| plan assigned from outside | STALE | to DONE |
| plan removed from outside | NONE | ignored (Only a marked report is unmarked.) |
| plan removed from outside | WAITING FOR THE STOCK RUN | ignored (Only a marked report is unmarked.) |
| plan removed from outside | RUNNING | ignored (Only a marked report is unmarked.) |
| plan removed from outside | CANCELLING | ignored (Only a marked report is unmarked.) |
| plan removed from outside | DONE | ignored (Only a marked report is unmarked.) |
| plan removed from outside | STALE | to DONE |
| the new plan has errors | NONE | ignored (The report belongs to the stock run on screen, which stays.) |
| the new plan has errors | WAITING FOR THE STOCK RUN | ignored (The report belongs to the stock run on screen, which stays.) |
| the new plan has errors | RUNNING | ignored (The report belongs to the stock run on screen, which stays.) |
| the new plan has errors | CANCELLING | ignored (The report belongs to the stock run on screen, which stays.) |
| the new plan has errors | DONE | ignored (The report belongs to the stock run on screen, which stays.) |
| the new plan has errors | STALE | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate asked, a detection is needed first | NONE | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate asked, a detection is needed first | WAITING FOR THE STOCK RUN | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate asked, a detection is needed first | RUNNING | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate asked, a detection is needed first | CANCELLING | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate asked, a detection is needed first | DONE | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate asked, a detection is needed first | STALE | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate started | NONE | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate started | WAITING FOR THE STOCK RUN | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate started | RUNNING | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate started | CANCELLING | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate started | DONE | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate started | STALE | ignored (The report belongs to the stock run on screen, which stays.) |
| the detection gave nothing | NONE | ignored (The report belongs to the stock run on screen, which stays.) |
| the detection gave nothing | WAITING FOR THE STOCK RUN | ignored (The report belongs to the stock run on screen, which stays.) |
| the detection gave nothing | RUNNING | ignored (The report belongs to the stock run on screen, which stays.) |
| the detection gave nothing | CANCELLING | ignored (The report belongs to the stock run on screen, which stays.) |
| the detection gave nothing | DONE | ignored (The report belongs to the stock run on screen, which stays.) |
| the detection gave nothing | STALE | ignored (The report belongs to the stock run on screen, which stays.) |
| Cancel Generate | NONE | ignored (The report belongs to the stock run on screen, which stays.) |
| Cancel Generate | WAITING FOR THE STOCK RUN | ignored (The report belongs to the stock run on screen, which stays.) |
| Cancel Generate | RUNNING | ignored (The report belongs to the stock run on screen, which stays.) |
| Cancel Generate | CANCELLING | ignored (The report belongs to the stock run on screen, which stays.) |
| Cancel Generate | DONE | ignored (The report belongs to the stock run on screen, which stays.) |
| Cancel Generate | STALE | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate worker: plan ready | NONE | ignored (No report to clear.) |
| Generate worker: plan ready | WAITING FOR THE STOCK RUN | to NONE when Generate is running; else ignored (Dropped with its Generate.) |
| Generate worker: plan ready | RUNNING | to NONE [ABANDON_PROCESS] when Generate is running; else ignored (Dropped with its Generate.) |
| Generate worker: plan ready | CANCELLING | to NONE [ABANDON_PROCESS] when Generate is running; else ignored (Dropped with its Generate.) |
| Generate worker: plan ready | DONE | to NONE [CLEAR_PROCESS] when Generate is running; else ignored (Dropped with its Generate.) |
| Generate worker: plan ready | STALE | to NONE [CLEAR_PROCESS] when Generate is running; else ignored (Dropped with its Generate.) |
| Generate worker: failed | NONE | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate worker: failed | WAITING FOR THE STOCK RUN | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate worker: failed | RUNNING | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate worker: failed | CANCELLING | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate worker: failed | DONE | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate worker: failed | STALE | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate worker: stopped | NONE | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate worker: stopped | WAITING FOR THE STOCK RUN | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate worker: stopped | RUNNING | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate worker: stopped | CANCELLING | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate worker: stopped | DONE | ignored (The report belongs to the stock run on screen, which stays.) |
| Generate worker: stopped | STALE | ignored (The report belongs to the stock run on screen, which stays.) |
| stock run started | NONE | ignored (The report belongs to the stock run on screen, which stays.) |
| stock run started | WAITING FOR THE STOCK RUN | ignored (The report belongs to the stock run on screen, which stays.) |
| stock run started | RUNNING | ignored (The report belongs to the stock run on screen, which stays.) |
| stock run started | CANCELLING | ignored (The report belongs to the stock run on screen, which stays.) |
| stock run started | DONE | ignored (The report belongs to the stock run on screen, which stays.) |
| stock run started | STALE | ignored (The report belongs to the stock run on screen, which stays.) |
| Cancel stock run | NONE | ignored (The report belongs to the stock run on screen, which stays.) |
| Cancel stock run | WAITING FOR THE STOCK RUN | ignored (The report belongs to the stock run on screen, which stays.) |
| Cancel stock run | RUNNING | ignored (The report belongs to the stock run on screen, which stays.) |
| Cancel stock run | CANCELLING | ignored (The report belongs to the stock run on screen, which stays.) |
| Cancel stock run | DONE | ignored (The report belongs to the stock run on screen, which stays.) |
| Cancel stock run | STALE | ignored (The report belongs to the stock run on screen, which stays.) |
| stock worker: run ready | NONE | ignored (No check waits for the stock run.) |
| stock worker: run ready | WAITING FOR THE STOCK RUN | to WAITING FOR THE STOCK RUN [ASK_PROCESS_CONSTANTS] when Stock run is running; else to NONE |
| stock worker: run ready | RUNNING | ignored (No check waits for the stock run.) |
| stock worker: run ready | CANCELLING | ignored (No check waits for the stock run.) |
| stock worker: run ready | DONE | ignored (No check waits for the stock run.) |
| stock worker: run ready | STALE | ignored (No check waits for the stock run.) |
| stock worker: failed | NONE | ignored (No check waits for the stock run.) |
| stock worker: failed | WAITING FOR THE STOCK RUN | to NONE |
| stock worker: failed | RUNNING | ignored (No check waits for the stock run.) |
| stock worker: failed | CANCELLING | ignored (No check waits for the stock run.) |
| stock worker: failed | DONE | ignored (No check waits for the stock run.) |
| stock worker: failed | STALE | ignored (No check waits for the stock run.) |
| stock worker: stopped | NONE | ignored (No check waits for the stock run.) |
| stock worker: stopped | WAITING FOR THE STOCK RUN | to NONE |
| stock worker: stopped | RUNNING | ignored (No check waits for the stock run.) |
| stock worker: stopped | CANCELLING | ignored (No check waits for the stock run.) |
| stock worker: stopped | DONE | ignored (No check waits for the stock run.) |
| stock worker: stopped | STALE | ignored (No check waits for the stock run.) |
| stock run loaded | NONE | ignored (No report to clear.) |
| stock run loaded | WAITING FOR THE STOCK RUN | to NONE |
| stock run loaded | RUNNING | to NONE [ABANDON_PROCESS] |
| stock run loaded | CANCELLING | to NONE [ABANDON_PROCESS] |
| stock run loaded | DONE | to NONE [CLEAR_PROCESS] |
| stock run loaded | STALE | to NONE [CLEAR_PROCESS] |
| stock run cleared | NONE | ignored (No report to clear.) |
| stock run cleared | WAITING FOR THE STOCK RUN | to NONE |
| stock run cleared | RUNNING | to NONE [ABANDON_PROCESS] |
| stock run cleared | CANCELLING | to NONE [ABANDON_PROCESS] |
| stock run cleared | DONE | to NONE [CLEAR_PROCESS] |
| stock run cleared | STALE | to NONE [CLEAR_PROCESS] |
| process check asked, no stock run yet | NONE | to WAITING FOR THE STOCK RUN |
| process check asked, no stock run yet | WAITING FOR THE STOCK RUN | ignored (Already waiting for the stock run.) |
| process check asked, no stock run yet | RUNNING | refused: A process check is running. |
| process check asked, no stock run yet | CANCELLING | refused: The cancelled process check is still stopping. |
| process check asked, no stock run yet | DONE | refused: The stock run exists: the check can start at once. |
| process check asked, no stock run yet | STALE | refused: Generate again first: the program changed. |
| process check started | NONE | to RUNNING |
| process check started | WAITING FOR THE STOCK RUN | to RUNNING |
| process check started | RUNNING | refused: A process check is running. |
| process check started | CANCELLING | refused: The cancelled process check is still stopping. |
| process check started | DONE | to RUNNING |
| process check started | STALE | refused: Generate again first: the program changed. |
| constants dialog closed without a check | NONE | ignored (Nothing waited.) |
| constants dialog closed without a check | WAITING FOR THE STOCK RUN | to NONE |
| constants dialog closed without a check | RUNNING | CANNOT HAPPEN: The dialog is closed before a check runs. |
| constants dialog closed without a check | CANCELLING | CANNOT HAPPEN: The dialog is closed before a check runs. |
| constants dialog closed without a check | DONE | ignored (The previous report stays.) |
| constants dialog closed without a check | STALE | ignored (Nothing waited.) |
| Cancel process check | NONE | refused: No process check is running. |
| Cancel process check | WAITING FOR THE STOCK RUN | to NONE |
| Cancel process check | RUNNING | to CANCELLING [SET_PROCESS_CANCEL] |
| Cancel process check | CANCELLING | refused: The process check is already stopping. |
| Cancel process check | DONE | refused: No process check is running. |
| Cancel process check | STALE | refused: No process check is running. |
| process worker: report ready | NONE | CANNOT HAPPEN: A process worker replies only while its check is the current one. |
| process worker: report ready | WAITING FOR THE STOCK RUN | CANNOT HAPPEN: A process worker replies only while its check is the current one. |
| process worker: report ready | RUNNING | to STALE [INSTALL_PROCESS] when Program result is stale; else to DONE [INSTALL_PROCESS] |
| process worker: report ready | CANCELLING | to the remembered state |
| process worker: report ready | DONE | CANNOT HAPPEN: A process worker replies only while its check is the current one. |
| process worker: report ready | STALE | CANNOT HAPPEN: A process worker replies only while its check is the current one. |
| process worker: failed | NONE | CANNOT HAPPEN: A process worker replies only while its check is the current one. |
| process worker: failed | WAITING FOR THE STOCK RUN | CANNOT HAPPEN: A process worker replies only while its check is the current one. |
| process worker: failed | RUNNING | to the remembered state |
| process worker: failed | CANCELLING | to the remembered state |
| process worker: failed | DONE | CANNOT HAPPEN: A process worker replies only while its check is the current one. |
| process worker: failed | STALE | CANNOT HAPPEN: A process worker replies only while its check is the current one. |
| process worker: stopped | NONE | CANNOT HAPPEN: A process worker replies only while its check is the current one. |
| process worker: stopped | WAITING FOR THE STOCK RUN | CANNOT HAPPEN: A process worker replies only while its check is the current one. |
| process worker: stopped | RUNNING | to the remembered state |
| process worker: stopped | CANCELLING | to the remembered state |
| process worker: stopped | DONE | CANNOT HAPPEN: A process worker replies only while its check is the current one. |
| process worker: stopped | STALE | CANNOT HAPPEN: A process worker replies only while its check is the current one. |

19 other events are ignored in every state: they belong to other regions.

### Model evaluation

States: IDLE, EDIT PENDING, EVALUATING, CANCELLING, RESTARTING. Initial: IDLE.

| Event | State | What happens |
|---|---|---|
| window close asked | IDLE | ignored (No evaluation to stop.) |
| window close asked | EDIT PENDING | to IDLE |
| window close asked | EVALUATING | to CANCELLING |
| window close asked | CANCELLING | ignored (No evaluation to stop.) |
| window close asked | RESTARTING | to CANCELLING |
| model stack edited | IDLE | to EDIT PENDING |
| model stack edited | EDIT PENDING | ignored (An evaluation is already due or running.) |
| model stack edited | EVALUATING | ignored (An evaluation is already due or running.) |
| model stack edited | CANCELLING | ignored (An evaluation is already due or running.) |
| model stack edited | RESTARTING | ignored (An evaluation is already due or running.) |
| model evaluation started | IDLE | to EVALUATING |
| model evaluation started | EDIT PENDING | to EVALUATING |
| model evaluation started | EVALUATING | CANNOT HAPPEN: One evaluation runs at a time. |
| model evaluation started | CANCELLING | CANNOT HAPPEN: One evaluation runs at a time. |
| model evaluation started | RESTARTING | to EVALUATING |
| model edited while evaluating | IDLE | CANNOT HAPPEN: A restart needs a running evaluation. |
| model edited while evaluating | EDIT PENDING | CANNOT HAPPEN: A restart needs a running evaluation. |
| model edited while evaluating | EVALUATING | to RESTARTING |
| model edited while evaluating | CANCELLING | to RESTARTING |
| model edited while evaluating | RESTARTING | ignored (Already restarting.) |
| Cancel model evaluation | IDLE | refused: No model evaluation is running. |
| Cancel model evaluation | EDIT PENDING | refused: No model evaluation is running. |
| Cancel model evaluation | EVALUATING | to CANCELLING |
| Cancel model evaluation | CANCELLING | refused: Already stopping. |
| Cancel model evaluation | RESTARTING | refused: The model is evaluated again after your edit. |
| model worker: part ready | IDLE | CANNOT HAPPEN: A model worker replies only while it runs. |
| model worker: part ready | EDIT PENDING | CANNOT HAPPEN: A model worker replies only while it runs. |
| model worker: part ready | EVALUATING | to IDLE |
| model worker: part ready | CANCELLING | to IDLE |
| model worker: part ready | RESTARTING | to IDLE |
| model worker: failed | IDLE | CANNOT HAPPEN: A model worker replies only while it runs. |
| model worker: failed | EDIT PENDING | CANNOT HAPPEN: A model worker replies only while it runs. |
| model worker: failed | EVALUATING | to IDLE |
| model worker: failed | CANCELLING | to IDLE |
| model worker: failed | RESTARTING | to IDLE |
| model worker: stopped, or nothing to evaluate | IDLE | ignored (Nothing ran.) |
| model worker: stopped, or nothing to evaluate | EDIT PENDING | to IDLE |
| model worker: stopped, or nothing to evaluate | EVALUATING | to IDLE |
| model worker: stopped, or nothing to evaluate | CANCELLING | to IDLE |
| model worker: stopped, or nothing to evaluate | RESTARTING | to IDLE |

46 other events are ignored in every state: they belong to other regions.

### Detection

States: IDLE, RUNNING. Initial: IDLE.

| Event | State | What happens |
|---|---|---|
| detection started | IDLE | to RUNNING |
| detection started | RUNNING | CANNOT HAPPEN: One detection runs at a time; more jobs queue. |
| detection ended | IDLE | CANNOT HAPPEN: A detection ends only after it started. |
| detection ended | RUNNING | to IDLE |

52 other events are ignored in every state: they belong to other regions.

### Jog collision cell

States: NOT LOADED, LOADING, READY, NOT INSTALLED, FAILED. Initial: NOT LOADED.

| Event | State | What happens |
|---|---|---|
| jog cell: loading | NOT LOADED | to LOADING |
| jog cell: loading | LOADING | ignored (Already loading.) |
| jog cell: loading | READY | to LOADING |
| jog cell: loading | NOT INSTALLED | to LOADING |
| jog cell: loading | FAILED | to LOADING |
| jog cell: built | NOT LOADED | CANNOT HAPPEN: A cell is built only after loading began. |
| jog cell: built | LOADING | to READY |
| jog cell: built | READY | CANNOT HAPPEN: A cell is built only after loading began. |
| jog cell: built | NOT INSTALLED | CANNOT HAPPEN: A cell is built only after loading began. |
| jog cell: built | FAILED | CANNOT HAPPEN: A cell is built only after loading began. |
| jog check answered | NOT LOADED | to READY |
| jog check answered | LOADING | to READY |
| jog check answered | READY | ignored (Still ready.) |
| jog check answered | NOT INSTALLED | to READY |
| jog check answered | FAILED | to READY |
| jog check: collision library not installed | NOT LOADED | to NOT INSTALLED |
| jog check: collision library not installed | LOADING | to NOT INSTALLED |
| jog check: collision library not installed | READY | to NOT INSTALLED |
| jog check: collision library not installed | NOT INSTALLED | ignored (Still not installed.) |
| jog check: collision library not installed | FAILED | to NOT INSTALLED |
| jog check failed | NOT LOADED | to FAILED |
| jog check failed | LOADING | to FAILED |
| jog check failed | READY | to FAILED |
| jog check failed | NOT INSTALLED | to FAILED |
| jog check failed | FAILED | ignored (Still failed.) |

49 other events are ignored in every state: they belong to other regions.

### Posting

States: NOT POSTED, POSTED. Initial: NOT POSTED.

| Event | State | What happens |
|---|---|---|
| an edit undone or redone (Edit menu) | NOT POSTED | to NOT POSTED |
| an edit undone or redone (Edit menu) | POSTED | to NOT POSTED |
| part replaced | NOT POSTED | to NOT POSTED |
| part replaced | POSTED | to NOT POSTED |
| tool library replaced | NOT POSTED | to NOT POSTED |
| tool library replaced | POSTED | to NOT POSTED |
| station opened or made new | NOT POSTED | to NOT POSTED |
| station opened or made new | POSTED | to NOT POSTED |
| robot changed | NOT POSTED | to NOT POSTED |
| robot changed | POSTED | to NOT POSTED |
| table drive changed | NOT POSTED | to NOT POSTED |
| table drive changed | POSTED | to NOT POSTED |
| saved result opened | NOT POSTED | to NOT POSTED |
| saved result opened | POSTED | to NOT POSTED |
| replay opened | NOT POSTED | to NOT POSTED |
| replay opened | POSTED | to NOT POSTED |
| plan assigned from outside | NOT POSTED | to NOT POSTED |
| plan assigned from outside | POSTED | to NOT POSTED |
| plan removed from outside | NOT POSTED | to NOT POSTED |
| plan removed from outside | POSTED | to NOT POSTED |
| Generate worker: plan ready | NOT POSTED | to NOT POSTED when Generate is running; else ignored (Dropped with its Generate.) |
| Generate worker: plan ready | POSTED | to NOT POSTED when Generate is running; else ignored (Dropped with its Generate.) |
| program posted, read back and written | NOT POSTED | to POSTED |
| program posted, read back and written | POSTED | to POSTED |

42 other events are ignored in every state: they belong to other regions.

### Station file

States: SAVED, CHANGED. Initial: SAVED.

| Event | State | What happens |
|---|---|---|
| station opened or made new | SAVED | ignored (The new station is the saved one.) |
| station opened or made new | CHANGED | to SAVED |
| station differs from the saved one | SAVED | to CHANGED |
| station differs from the saved one | CHANGED | ignored (Already changed.) |
| station saved, or equal to the saved one again | SAVED | ignored (Already saved.) |
| station saved, or equal to the saved one again | CHANGED | to SAVED |

51 other events are ignored in every state: they belong to other regions.

### Undo

States: NO UNDO SINCE THE RESULT, UNDONE OR REDONE SINCE THE RESULT. Initial: NO UNDO SINCE THE RESULT.

| Event | State | What happens |
|---|---|---|
| an edit undone or redone (Edit menu) | NO UNDO SINCE THE RESULT | to UNDONE OR REDONE SINCE THE RESULT |
| an edit undone or redone (Edit menu) | UNDONE OR REDONE SINCE THE RESULT | ignored (Already undone since the result.) |
| part replaced | NO UNDO SINCE THE RESULT | ignored (No undo to forget.) |
| part replaced | UNDONE OR REDONE SINCE THE RESULT | to NO UNDO SINCE THE RESULT |
| tool library replaced | NO UNDO SINCE THE RESULT | ignored (No undo to forget.) |
| tool library replaced | UNDONE OR REDONE SINCE THE RESULT | to NO UNDO SINCE THE RESULT |
| station opened or made new | NO UNDO SINCE THE RESULT | ignored (No undo to forget.) |
| station opened or made new | UNDONE OR REDONE SINCE THE RESULT | to NO UNDO SINCE THE RESULT |
| robot changed | NO UNDO SINCE THE RESULT | ignored (No undo to forget.) |
| robot changed | UNDONE OR REDONE SINCE THE RESULT | to NO UNDO SINCE THE RESULT |
| table drive changed | NO UNDO SINCE THE RESULT | ignored (No undo to forget.) |
| table drive changed | UNDONE OR REDONE SINCE THE RESULT | to NO UNDO SINCE THE RESULT |
| saved result opened | NO UNDO SINCE THE RESULT | ignored (No undo to forget.) |
| saved result opened | UNDONE OR REDONE SINCE THE RESULT | to NO UNDO SINCE THE RESULT |
| replay opened | NO UNDO SINCE THE RESULT | ignored (No undo to forget.) |
| replay opened | UNDONE OR REDONE SINCE THE RESULT | to NO UNDO SINCE THE RESULT |
| plan assigned from outside | NO UNDO SINCE THE RESULT | ignored (No undo to forget.) |
| plan assigned from outside | UNDONE OR REDONE SINCE THE RESULT | to NO UNDO SINCE THE RESULT |
| plan removed from outside | NO UNDO SINCE THE RESULT | ignored (No undo to forget.) |
| plan removed from outside | UNDONE OR REDONE SINCE THE RESULT | to NO UNDO SINCE THE RESULT |
| Generate worker: plan ready | NO UNDO SINCE THE RESULT | ignored (No undo to forget.) |
| Generate worker: plan ready | UNDONE OR REDONE SINCE THE RESULT | to NO UNDO SINCE THE RESULT when Generate is running; else ignored (Dropped with its Generate.) |

43 other events are ignored in every state: they belong to other regions.

### What the user may do

| Action | Possible when | Reason shown when not |
|---|---|---|
| Generate | Window is STARTING or READY | else: The window is closing. |
| Generate | Generate is IDLE or PREPARING | RUNNING: Generate is running. Wait for it, or cancel it (Esc).; CANCELLING: The cancelled Generate is still stopping. Wait a moment. |
| Generate | Model evaluation is IDLE | else: The part model is being evaluated. Generate when it is done. |
| Cancel Generate | Generate is PREPARING or RUNNING | IDLE: No Generate is running.; CANCELLING: Generate is already stopping. |
| Post | Window is STARTING or READY | else: The window is closing. |
| Post | Generate is IDLE | PREPARING: Generate is waiting for a detection.; RUNNING: Generate is running.; CANCELLING: The cancelled Generate is still stopping. |
| Post | Model evaluation is IDLE | else: The part model is being evaluated. |
| Post | Program result is FRESH | BLOCKED: The result has errors. The Problems tab lists them.; REPLAY: This is a replay. It is shown, not posted. Generate, then post.; NONE: There is no result yet. Generate first (F5).; STALE: The program changed since it was generated. Generate again (F5).; OUTDATED: The part or the tools were replaced. Generate again (F5). |
| Post | Stock run is NONE or DONE or STALE | RUNNING: The stock run is still working, and Post reads its leftover check. Wait, or cancel it.; CANCELLING: The stock run is still stopping. |
| Stock run | Window is STARTING or READY | else: The window is closing. |
| Stock run | Generate is IDLE | else: Generate is running. The stock is cut when it has finished. |
| Stock run | Program result is FRESH or BLOCKED or REPLAY | NONE: There is no result yet. Generate first (F5).; STALE: The program changed since it was generated. Generate again (F5).; OUTDATED: The part or the tools were replaced. Generate again (F5). |
| Stock run | Stock run is NONE | RUNNING: The stock run is already running.; CANCELLING: The cancelled stock run is still stopping.; DONE: The stock run exists.; STALE: Generate again first: the program changed. |
| Cancel the stock run | Stock run is RUNNING | CANCELLING: The stock run is already stopping.; else: No stock run is running. |
| Process check | Window is STARTING or READY | else: The window is closing. |
| Process check | Generate is IDLE | PREPARING: Generate is waiting for a detection.; RUNNING: Generate is running.; CANCELLING: The cancelled Generate is still stopping. |
| Process check | Program result is FRESH or BLOCKED or REPLAY | NONE: There is no result yet. Generate first (F5).; STALE: The program changed since it was generated. Generate again (F5).; OUTDATED: The part or the tools were replaced. Generate again (F5). |
| Process check | Stock run is NONE or RUNNING or DONE | CANCELLING: The stock run is still stopping.; STALE: Generate again first: the program changed. |
| Process check | Process check is NONE or DONE | WAITING FOR THE STOCK RUN: A process check already waits for the stock run.; RUNNING: A process check is running. Wait for it, or cancel it (Esc).; CANCELLING: The cancelled process check is still stopping.; STALE: Generate again first: the program changed. |
| Start the process check | Window is STARTING or READY | else: The window is closing. |
| Start the process check | Generate is IDLE | PREPARING: Generate is waiting for a detection.; RUNNING: Generate is running.; CANCELLING: The cancelled Generate is still stopping. |
| Start the process check | Program result is FRESH or BLOCKED or REPLAY | NONE: There is no result yet. Generate first (F5).; STALE: The program changed since it was generated. Generate again (F5).; OUTDATED: The part or the tools were replaced. Generate again (F5). |
| Start the process check | Stock run is DONE | else: The process check needs a finished stock run. |
| Start the process check | Process check is NONE or WAITING FOR THE STOCK RUN or DONE | RUNNING: A process check is running.; CANCELLING: The cancelled process check is still stopping.; STALE: Generate again first: the program changed. |
| Cancel the process check | Process check is WAITING FOR THE STOCK RUN or RUNNING | CANCELLING: The process check is already stopping.; else: No process check is running. |
| Cancel the model evaluation | Model evaluation is EVALUATING | CANCELLING: Already stopping.; RESTARTING: The model is evaluated again after your edit.; else: No model evaluation is running. |
| Setup sheet | Program result is FRESH or BLOCKED | REPLAY: This is a replay. Generate the program first (F5).; NONE: There is no result yet. Generate first (F5).; STALE: The program changed since it was generated. Generate again (F5).; OUTDATED: The part or the tools were replaced. Generate again (F5). |
| Save result | Generate is IDLE | PREPARING: Generate is waiting for a detection.; RUNNING: Generate is running.; CANCELLING: The cancelled Generate is still stopping. |
| Save result | Program result is FRESH or BLOCKED | REPLAY: This is a replay. Generate the program first (F5).; NONE: There is no result yet. Generate first (F5).; STALE: The program changed since it was generated. Generate again (F5).; OUTDATED: The part or the tools were replaced. Generate again (F5). |
| Leftover map | Stock run is DONE | NONE: There is no stock run. Generate (F5) and tick Stock.; RUNNING: The stock run is still working.; CANCELLING: The stock run is still stopping.; STALE: The stock run belongs to the program before your edit. Generate again (F5). |
| Play | Program result is FRESH or BLOCKED or STALE or OUTDATED or REPLAY | NONE: There is nothing to play. Generate first (F5). |
| Open, New, Part, Tools, Results | Window is STARTING or READY | else: The window is closing. |
| Undo, Redo | Window is STARTING or READY | else: The window is closing. |
| Undo, Redo | Generate is IDLE | PREPARING: Generate is waiting for a detection. Undo when it has run, or cancel it (Esc).; RUNNING: Generate is running. Undo when it has finished, or cancel it (Esc).; CANCELLING: The cancelled Generate is still stopping. Wait a moment. |
| Undo, Redo | Stock run is NONE or DONE or STALE | RUNNING: The stock run is working. Undo when it has finished, or cancel it (Esc).; CANCELLING: The cancelled stock run is still stopping. Wait a moment. |
| Undo, Redo | Process check is NONE or DONE or STALE | WAITING FOR THE STOCK RUN: A process check waits for the stock run. Undo when it has run, or cancel it (Esc).; RUNNING: The process check is running. Undo when it has finished, or cancel it (Esc).; CANCELLING: The cancelled process check is still stopping. Wait a moment. |
| Undo, Redo | Model evaluation is IDLE | else: The part model is being evaluated. Undo when it is done. |
