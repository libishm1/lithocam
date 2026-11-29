# See before you choose: tool cards and operation cards

The Objects dock of the studio has two tabs for choosing by sight: **Tool cards** and **Operation cards**. They
show the same tool library and the same operations as the Tools and Operations tabs.

Nothing here changes a plan, a check or a default. The cards read the station. They add no limit of their own.

The cards keep the studio's look: the standard widgets, the system font, the colours of the system palette, the
lettered badges and the category colours of the operations.

## How a card shows its state

Every card ends with a state line: a mark and words. The state is never shown by colour alone.

| Mark | Words | Meaning |
|---|---|---|
| tick | Ready, or Fits this step | nothing stands in the way |
| dot | In use: step 3 | the tool is used by that step of the program |
| exclamation mark | Check. ... | usable; the words say what to look at |
| cross | Blocked. ... (tools), Off: ... (operations) | cannot be used now; the words say why |

A card that is blocked or off has a dashed frame, a lighter badge and a washed-out picture. Its reason is written
on the card. The tooltip lists every reason.

Keyboard: Tab moves from card to card. On a tool card, Space selects and Enter uses the tool for the selected
step. On an operation card, Enter or Space adds the step.

## Tool cards

One card per tool of the station's tool library.

**The picture.** It is drawn from the tool's own data, to scale inside the card. The bar under it gives the scale.
No photograph and no image file is used, so the picture cannot be out of date. The badge at the top left carries
the letters of the tool's kind (Fl flat, Ba ball, Bu bull nose, TB tapered ball, V, D disc, W wire).

| Drawn | From the tool table |
|---|---|
| Cutter profile | `kind`: flat, ball, bull nose (`corner_radius`), tapered ball (`corner_radius`, `taper_angle`), V tool and chamfer (`tip_angle`, `tip_diameter`), drill point (`tip_angle`), core bit (`bore_diameter`) |
| Cutting part, dark outline | `diameter`, `flute_length` |
| Shank, lighter | `shank_diameter`, from the flutes up to the reach |
| Dotted line | the collet face: the reach (`stickout`) is measured from it |
| Holder, darker | `holder_diameter`, `holder_length` |
| Disc saw | face view with the bore, and the blade edge on, its cut width (`kerf`) wide |
| Wire | a length of wire and its cross-section, both `diameter` wide |

A value the table does not state is not invented. Without a shank diameter the shank is dashed. Without a flute
length and a reach the cutter is dashed and the tooltip says the length is not to scale. Without a diameter there
is no picture.

**The text.** Id and name, diameter, reach, flute length, shank, and the operations the tool suits. "Reach not
stated" means the tool table has no `stickout`.

**Find a tool.** Search by name, id, kind or material. Filter by operation, by material (tools for stone, tools
for wood, or the cutting material) and by a diameter range. Sort by name, id, diameter, reach or kind, or put the
tools that are not blocked first.

**Fits this step.** A tool that is blocked for the selected step stays visible, dashed, with its reason. Switch
**Fits this step** on to hide those. The line under the list then says how many are hidden.

**Narrow and wide.** In a docked panel the tools are a list: one row per tool with the badge, the name, diameter
and reach and the state word, and the reason on a second line. Once a tool is selected, the detail area under the
list shows its drawn picture, or the picture of the tool under the mouse. Before that the detail area is one line
of text, so a short dock keeps room for the list. When the panel is wide enough for three cards in a row (a wide
dock or a floated panel) the tools are a grid of cards, each with its picture.

**Choose a tool.** Click a card to select it. The same tool is selected in the Tools tab. To set the tool on a
step: drag the card onto the step in the work tree, or select the step and double click the card, or press **Use
for selected step**. All three use the action of the Tools tab's button, so a tool that does not fit is refused
the same way. When the button is off, the words beside it say why: no tool is selected, or no step is.

**Reasons.** Select a step in the work tree.

| Words on the card | State | The check it repeats |
|---|---|---|
| Not for this step: it needs a tool for ... | Blocked | the step's tool family is not among the tool's operations (the Tools tab refuses the same) |
| Not for this step: it needs a ball tool; a flat or bull nose tool; a V tool with a tip angle | Blocked | the step's path generator refuses the tool (pencil, adaptive raster, 5-axis surfacing; flat lands; chamfer and engraving by width) |
| Not for this step: the tool has no cutter shape the path can be worked out from | Blocked | the step computes its path from a cutter model and the tool has none |
| The saw data lacks a diameter or a cut width | Blocked | the disc steps refuse a blade without them |
| Shank ... mm does not fit the ... collet | Check | the collet message of Generate |
| Too short: this region is ... mm deep | Check | geometry, see below |
| No feed data for the material. Set the feed on the step | Check | the step, the tool and the cutting data give no feed: the step would be marked "no feed" |
| Needs water. This station has no water output | Check | a wet-only tool on stone, and the station has no cell I/O: posting is refused |

With no step selected only the last four apply, without the depth check.

**Reach against depth.** The depth is known in two cases. A hole step: its `depth`. A vertical-axis milling step
in a setup without tilt: from the stock top to the lowest point of the part inside the step's `boundary`, or of
the whole part without one. The reach is the tool's `stickout` plus the station's extension holder for it. The
card says "Too short" when the reach is less than the depth. It is a check, not a refusal: whether the holder
meets the stone depends on the walls around the tool, and the collision check of Generate decides that. A tool
without a stated reach gets no such line. Tilted setups, 5-axis steps, saws and wires get none either.

## Operation cards

One card per operation the studio can run, in one grid, in the order of the families. An operation with no
toolpath yet has no card.

**Find an operation.** The row of ten lettered badges is the family filter: press one to see that family, press it
again to see all. Search by name or by what the operation needs. An operation that is off stays visible, dashed,
with its reason. Switch **Fits this part** on to hide those; the line under the grid then says how many are hidden
and names the first two with their reasons.

**Narrow and wide.** In a docked panel the operations are small tiles, two per row: badge, name, and what the
operation needs or why it is off. The path sketch, Needs and Leaves of the tile under the mouse are in the detail
area under the tiles. A wide panel shows the full cards.

**The picture.** A small path sketch drawn by code from a synthetic example: the stone in grey, the path in the
colour of the operation's family, thin lines for wire positions or tool axes. The operation's lettered badge sits
at the top left, as on the Operations tab. Move the mouse over a card, or reach it with Tab, and a dot runs along
the path. An instruction with no motion to show (set tool, pause, comment) shows its badge alone.

**Needs** and **Leaves.** One line each: what the operation takes (a mesh part, ruled faces, hole points, a tool
kind) and what it leaves behind (stone left on, small ridges, a saw cut, a hole). Numbers in these lines are the
defaults of the step, read from the catalogue.

**Add an operation.** Drag a card onto a program or a step in the work tree. The drag carries the same data as an
item of the Operations tab. A double click, or Enter, adds the step after the selected one.

**Cards that are off.**

| Words on the card | The check it repeats |
|---|---|
| Off: this part has no ruled faces | the wire step and the disc step on ruled faces need the ruled-face file of the part |
| Off: no part is loaded | a path step with no part is "not ready" at Generate |
| Off: no stock is set | the same, and the disc saw steps |
| Off: the tool library has no ... | no tool of the library passes the blocking checks of the tool cards for this operation |
| Off: the table is set to turn with the robot, and this robot has no such axis | the table is driven as an external axis and the robot has none |

A card that is off can still be dragged. The Operations tab does not refuse a step either. The reason says what to
fix first.

"Check." is a note, not a refusal. Example: a statue step on a robot without an external axis can use the table
index.

When the station's table settings stop every program, a line above the cards says so.

## For developers

- `studio/tool_grid_ui.py`: `tool_shape(tool)` (the geometry of the picture, mm), `layout_tool`, `paint_tool`,
  `render_tool`; `tool_issues(tool, Context)` (the reasons; each rule names the code it repeats); `ToolCard`,
  `ToolGrid`; `drop_tool_on_item`; `attach(window)`.
- `studio/op_cards_ui.py`: `schematic(step_id)`, `op_needs`, `op_leaves`, `op_state(spec, station, tools,
  part_loaded)`; `OpCard`, `OpCards`; `attach(window)`.
- `studio/cards_common.py`: the card frame, the state marks, the badge, the palette roles of the drawings, the flow
  layout, the station watcher.
- Both `attach(window)` follow the panel contract of `studio/panels.py`. They add a tab to the Objects dock and
  return the panel. They also set `window.tool_grid` and `window.op_cards`.
- When the window's Operations tab is one grid with the hook `operations_panel.set_cards(make_card, fits)`,
  `op_cards_ui.attach` gives that grid its cards (`op_cards_ui.card_hooks(window)`) and adds no tab: the grid's
  own badge row, search and "Fits this part" stay, and the reasons come from `op_state`. A grid too narrow for
  two full cards gets the tile form. The tool grid installs an event filter
  on the work tree's viewport that handles only drags of a tool card.
- Tests: `python/tests/test_studio_choose.py`.
