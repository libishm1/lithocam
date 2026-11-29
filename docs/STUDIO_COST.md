# Studio: know the cost before you post

Three panels of the studio read the last Generate result. They say what it costs in time, what needs attention and
what stands in the way of posting. They change no plan, no check, no tolerance and no default. Every number and
every condition comes from code the studio already runs.

| Panel | What it is | Where it sits |
|---|---|---|
| **Time** | a new Output tab | bottom area |
| **Problems** | the Issues tab, upgraded | bottom area; it takes the place of the Issues tab once the window offers the hook, and is a tab beside it until then |
| **Ready to post** | rows 7 to 9 of the "Part to program" checklist | no panel of its own: `ready_ui.rows(window)` supplies the words, reasons and jumps of those rows to the checklist |

Time and Problems name the program they show. They fit a 1366 x 768 screen: the rows wrap, and on a narrow Time
panel the bars and the numbers take turns ("Show the numbers", "Show the bars").

| Piece | File |
|---|---|
| Time panel and its model `report` | `python/src/lithocam/studio/time_ui.py` |
| Problem list and its model `collect` | `python/src/lithocam/studio/problems_ui.py` |
| Ready list | `python/src/lithocam/studio/ready_ui.py` |
| The checks of Post as rows, no Qt | `python/src/lithocam/studio/postchecks.py` |
| Formats, jumps, refresh watch | `python/src/lithocam/studio/cost_util.py` |
| State marks, row card, placement | `python/src/lithocam/studio/cost_look.py` |
| Tests | `python/tests/test_studio_cost.py` |

## Look and wording

The panels use the studio's own style: the standard widgets, the system font, the palette's colours, no style
sheet. A step carries its lettered badge and its category colour, as in the work tree and the palette.

Every state has a mark and a word, never colour alone: a tick and **Ready**, an exclamation mark and **Check**, a
cross and **Blocked**. Each row says what happened and where, then the facts, then what can be done, and it has a
jump. Every row and link is reached with Tab and activates with Enter or Space.

The words are a stone worker's: "a move between two cuts", "points out of reach", "stone left", "tool weight".
Lengths are in millimetres, the one length unit on screen, and removed stone in cm3. Numbers carry thousands
separators.

## Time

The panel shows the estimated time of the program as its one headline number, marked "total, estimate". It is a
range: the shorter time is with smooth corners, the longer with a stop at every point (`docs/ESTIMATE.md`: the
blended law and stop-and-go). The line at the foot gives cutting time, time moving in air, waiting, path cut, path
in air and stone removed. Tool changes, table turns and operator stops are counted and shown as "not timed": a
result holds no duration for them, and lithocam has no sourced duration.

One stacked bar per step shows which steps take longest. The bar has the colour of the step's category. Cutting is
drawn solid, moving in air light, waiting hatched; a legend says so. The step's name beside the bar is a link with
the step's badge. A table gives the numbers per step: total, cutting, moving in air, waiting, path cut, path in
air, stone removed, feed, and the events that are not timed.

A click on a step's link or on a table row selects that step in the work tree. Properties then shows it. Selecting
a step in the work tree marks its row.

When a step spends more than a third of its time moving in air, a line says so and "Show the step" selects the
step and frames its path in the 3D view.

Hover a row for the basis: the feed and spindle speed used, the tool, the rapid speed for moves in air, the feed
limit of the step when a stock run exists, and the events that are not timed. Hover the total for the motion limits
used and the rate check that Generate applied.

### Where the numbers come from

- Time and path: `lithocam.estimate.estimate` on the result's post records, with the limits that
  `Session.estimate` uses. The total of the panel is the number `Session.estimate` returns.
- Per step: the same estimator on the records of each step. The records carry no step number, so
  `time_ui.record_slices` finds the step of each motion record from the joint values of the result's segments.
  Each slice is estimated with the state the estimator has at that point (speed, tool, position). The steps add up
  to the total. A difference appears only when one run of linear moves crosses a step boundary; the report keeps it
  in `join_s`.
- Feed, spindle speed and tool: `studio.sheet.step_rows`, the values the setup sheet prints.
- Stone removed: the stock run, per step. Without a stock run the panel says so. Tick **Stock** to get one.
- Feed limit: the badge of the work tree (`studio.process.StepFeed`).

The setup sheet uses a simpler law (every move at its feed, no acceleration). Its times can be lower than the
panel's. The panel follows `docs/ESTIMATE.md`.

### Limits of the estimate

The estimator models no jerk limit and no controller look-ahead. The default limits are the values the URScript
writer posts, with a corner blend of 0 mm where a move carries none. Events have no duration. Calibrate with a
measured job before you trust an absolute time.

## Problems

One list holds everything in the last result that needs attention. It holds what the Issues list shows (its rows
come in through `problems_ui.from_issue_rows`) and adds the place, the numbers and the way forward. Rows are
grouped by step. The group with the worst problem comes first. The header counts them: "1 blocked, 2 to check".

| Row | Read from | Numbers in the row |
|---|---|---|
| A move between two cuts was refused | the result's errors "link refused (not posted)" | the two cut moves, the check that refused it, every way that was tried |
| Points on the path are out of reach or touch something | path points with `ok` false in the segments | count, first and last point, in a cut or in air, the recorded cause |
| Feed is over a limit | the feed-limit badges of the stock run | feed, limit, percent over, the binding check |
| A cut goes into the part beyond tolerance | issues `CHORD_GOUGE`, `CUT_GOUGE`, and the leftover map's gouge | depth and tolerance |
| Stone is left | the leftover map's bands above the stage tolerance; "left uncut" messages | share of the part, area, thickest leftover |
| A value is a placeholder | tool weight, centre of gravity, controller limits, controller generation, table values | the tools or the value |
| Other errors and warnings | `Expansion.issues`, the model's rows, the Issues list's "Check" rows | code, value, limit |

**Blocked** means Post refuses the program until the row is fixed. **Check** means Post asks first, a value is a
placeholder, or the row is advice and posting goes on.

A click on a row, its **Show** link, or Enter on the row selects the step, puts the simulation bar on the first
point of the place and frames the 3D view on it. A row of the leftover map frames the place on the part. A refused
move has no points of its own: the jump goes to the first red point of its step, else to the start of the step.

Each row has a line "What can be done". It lists only actions the studio has today, for example "Lower the step's
feed in Properties" or "Move the work frame on the Station page". The lists are in `problems_ui.ACTIONS`.

A cause is shown only when the result records one. A row without a recorded cause says so.

A step with more than six places out of reach lists the six longest and one row for the rest.

### Accepted rows

A Check row has **Accept**. Use it for a row you have looked at and chosen to keep. The row stays in the list,
marked with a ringed tick and the word **Accepted**, after the open rows, and it leaves the "to check" count.
**Undo accept** takes the mark off. The marks are kept with the result: a new Generate or another loaded result
starts without them. A Blocked row cannot be accepted. Accepting changes nothing about posting: Post asks what it
asks.

### Extension point for fixes

`problems_ui.repair_suggestions(problem)` returns the fixes for a row. It returns an empty list today, and the row
shows no fixes line. A later feature fills it. The row then shows "Fixes that pass every check: ..." with the
`text` of each item; an item may carry `apply(window)`.

## Ready to post

There is one checklist, "Part to program". The post gate is not changed: `ready_ui` only says earlier, and in
words, what Post will do. It supplies the open form of the checklist's rows 7 to 9:

- `ready_ui.rows(window)` returns the rows, each with its checklist step (`gen`, `check`, `post`), state, word,
  title, reason, the word of its jump and, for a Check row, the question Post will ask;
- `ready_ui.step_states(window)` returns the worst row of each of the three steps;
- `ready_ui.post_reason(window)` returns the text beside the Post action: empty, or "Post is off: ...";
- `ready_ui.jump(window, row)` goes where the row's reason is fixed.

`ready_ui.ReadyList` is an optional widget with the same rows, for tests and for a look at the wording. It has no
Post button. `ready_ui.attach(window)` adds nothing visible unless called with `show=True`.

The rows are the checks Post applies, in the order Post applies them, for the dialect chosen in the Post box:

| Step | Row | The existing function behind it |
|---|---|---|
| 7 Generated | A result exists | the busy state of Generate; a replayed or stale result |
| 7 | Result is current | `program.station_key` |
| 8 Reach and collisions | No errors | `Expansion.has_errors` |
| 8 | No cut into the part beyond tolerance | `leftovermap.post_gate` |
| 8 | Every point on the path is in reach | `Expansion.unreachable` |
| 8 | No contact with table, robot or part | `Expansion.collisions` |
| 8 | Water and cell outputs are set | `program.gate_records` |
| 9 Posted | Tool weight is known (KRL, RAPID) | `program.unknown_payload_tools` |
| 9 | Centre of gravity is set (KRL, RAPID) | `program.placeholder_cog_tools` |
| 9 | Controller generation is chosen (KRL) | `controller.generation_missing`: the writer refuses without one (`controller.resolve`) |
| 9 | Controller limits are verified (KRL, RAPID) | `controller.needs_ack` |
| 9 | Program reads back the same as the result | `program.write_checked`, `post.compare_gcode`, `posts_compat.post_program` |

**Ready**: Post goes on without a word. **Check**: Post will ask for a recorded Yes (default No): points out of
reach, no collision check, a placeholder tool weight or centre of gravity on the controllers that ask for it,
edited controller limits without a dry run. **Blocked**: Post refuses the program for this reason. A row's state
is the state the existing gate gives; the tests compare them case by case. When a row is blocked, the rows Post
would not reach are not shown.

The list adds no rule. A feed over its limit does not stop posting in the studio and Post does not ask about it,
so it is not a row here. It is a row of the problem list. The same holds for a leftover check that was not run:
the row says that nothing was checked and that this does not stop Post.

A row's jump goes where its reason is fixed: the Station page, the problem and its step, the first point out of
reach, the Check collisions box, the Leftover tab or the Posted program tab. Generate starts only from an explicit
**Generate** link, never from a click on a row.

The last row writes the program in memory and reads it back, as the preview after Generate does. Nothing is saved.
`rows(window, write=False)` leaves it out. A controller generation that is not chosen has its own row, so the text
beside Post names it without writing the program. Post itself asks its questions first and then refuses.

## For developers

Each panel module has `attach(window)` and `refresh(window)`. `attach` adds the panel, registers it with the
window's refresh watch and returns the panel. The modules follow the contract of `studio/panels.py`; the names
for `PANELS` are `problems_ui` and `time_ui`. `ready_ui` is not a panel: the checklist calls its functions.

`cost_look.add_panel(window, title, widget, supersedes="Issues")` calls the window's `replace_tab(old_title,
widget, where="bottom", new_title=title)` when the window has it and the tab exists. Otherwise it uses the window's `add_tab`. Each panel records where it went in
`panel.placed` ("replaced", "tab" or "dock") and which old view it stands for in `panel.supersedes`.

The watch (`cost_util.Watch`) connects to the window's signals `generated`, `selection_changed` and
`station_changed`. The stock run, the leftover map and a finished post have no signal today, so the watch also
compares a small fingerprint of the window's state every 0.8 s. With signals `stock_changed` and `posted` the timer
could go.

`cost_util.WINDOW_ATTRIBUTES` lists the window attributes the panels use. `cost_util.missing_attributes(window)`
names the ones a window lacks.

`postchecks.post_checks(station, program, expansion, tools, dialect, ...)` returns the rows without Qt. The tests
compare them with what Post itself does: the same refusals, the same questions in the same order.

## Checks

`test_studio_cost.py`, offscreen Qt:

- the time total is `estimate.estimate` of the records and equals `Session.estimate`; the steps add up to it in
  time, path and events; the removed volume per step is the stock run's;
- a click on a step selects it; the bar widths are in the ratio of the times; a bar has its step's colour;
- a result with one problem of each kind gives the right rows, numbers and states; a click, the Show link and
  Enter select the step, move the simulation bar and frame the camera; fixes show only when the extension point
  returns some;
- the ready list agrees with Post on: all ready, points out of reach, no collision check, a placeholder centre of
  gravity, an unknown tool weight, edited limits without a dry run, a KRL controller generation that is not
  chosen, a feed over its limit, a refused move, a change
  since Generate, no result, and a leftover gouge; a placeholder is Check, never Blocked;
- a Check row can be accepted and a Blocked row cannot; accepting leaves the rows of the post gate as they were;
- the panels name their program, use no style sheet, and the Time panel has a narrow form.
