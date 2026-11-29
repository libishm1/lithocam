# Machines: one JSON file per CNC machine

Date: 2026-11-28
Status: implemented and tested in Python. Simulation only. No program from this layer ran on a control or a machine.
Every value in the shipped example file is an EXAMPLE placeholder. No real machine is matched.

`lithocam.machine` is the shared layer for CNC machines that are not robot arms: a bridge saw, a gantry wire saw, a
5-axis mill. The JSON machine file is the only source of a machine's geometry. The URDF, the SRDF and the plugin
file that the studio viewer and Tesseract read are generated from it into the user cache. They are never edited and
never committed.

## 1. The chain

A machine file holds a `chain` object, schema `lithocam.machine/1`. Lengths are mm and angles are degrees, in the
file and in every function of `lithocam.machine.chain`.

```json
{"schema": "lithocam.machine/1", "id": "my_machine",
 "links": [
   {"name": "bridge", "parent": "world",
    "joint": {"type": "prismatic", "axis": [1, 0, 0], "origin": {"xyz": [0, 0, 0], "rpy": [0, 0, 0]},
              "limits": [0, 1000], "role": "x", "word": "X", "rapid": 30000,
              "source": "where these numbers come from"},
    "bodies": [{"name": "beam", "shape": "box", "size": [300, 3000, 400],
                "origin": {"xyz": [0, 0, 0], "rpy": [0, 0, 0]}, "class": "bridge", "cutting": false,
                "source": "where the size comes from"}]}],
 "frames": {"tool": {"link": "bridge", "origin": {"xyz": [0, 0, 0], "rpy": [0, 0, 0]}, "source": "..."},
            "work": {"link": "world", "origin": {"xyz": [0, 0, 0], "rpy": [0, 0, 0]}, "source": "..."}},
 "spans": [], "park": {}}
```

| Key | Meaning |
|---|---|
| `links` | A tree. The root is `world`, which is not listed. Each link has one joint to its parent. The joint is named after the link it moves |
| `joint.type` | `prismatic`, `revolute` or `fixed` |
| `joint.axis` | Direction in the joint frame. Positive motion follows it (a turn by the right-hand rule) |
| `joint.origin` | The joint frame in the parent link: `xyz` in mm, `rpy` in degrees, R = Rz(yaw) Ry(pitch) Rx(roll). Required. No origin is assumed |
| `joint.limits` | `[lo, hi]`. Required for every moving joint, except a revolute joint with `"endless": true` |
| `joint.role` | A logical name that planners look up (`x`, `y`, `z`, `trolley`, `height`, ...) |
| `joint.word` | The program letter whose value is the joint value |
| `joint.word_map` | `{letter: coefficient, "offset": value}`: joint value = sum of coefficient times word, plus the offset. For axes that are programmed relative to another (a wire end relative to the table) |
| `joint.rapid` | Rapid rate, mm/min or deg/min. Absent means not known |
| `bodies` | Collision and display shapes on the link. `box` size is `[x, y, z]`. `cylinder` size is `[radius, length]`, along the body z axis, centred. `class` names the kind of body. `cutting: true` marks a blade rim or a wire. Mesh bodies are not read yet |
| `frames` | Named frames on links. `tool` and `work` are required |
| `spans` | A straight body between two frames or links (the wire): `name`, `from`, `to`, `radius`, `class`, `source`. A span is not a URDF link. Planners check it in numpy |
| `park` | `{joint: value, "source": text}`: where the axes wait for a table turn or a tool change |

Unknown keys are refused. A link named `world` or `tool0` is refused.

Names follow one pattern, matched whole: a letter, then letters and digits in groups joined by single underscores.
It holds for links, bodies, frames, spans, roles and classes. The `id` is the same in lower case. A name may not
start or end with an underscore, hold two in a row, or hold any other character. Link, frame and span names are
unique among each other. The names the URDF writer generates hold a double underscore, so they can never equal a
name of the file. Program words are one letter A to Z.

### Tool side and part side

Moving joints on the path from `world` to the `tool` frame only are tool side. Those on the path to the `work` frame
only are part side. A joint on both paths, or on neither, moves neither against the other (`Chain.side`).

The tool axis is the z axis of the `tool` frame. For a milling tool it points from the tip to the holder. For a saw
blade it is the spindle axis, the blade normal.

A machine file with a chain posts G-code through `lithocam.post` with `kinematics: "chain"`. The rules of that post,
the rotary hint and the travel check are in docs/CELL_IO.md, section 3, "Chain kinematics".

### Sources

Every physical value says where it comes from. A joint's `source` is one text for all its values, or an object with
one text per value: `origin`, `limits`, `rapid`, `offset`. Bodies, frames, spans and park values carry a `source`
too. A value without one is refused with `value_unset`. The code holds no physical default.

Example files write `EXAMPLE: <where the number comes from>` and state the range it was taken from, or
`EXAMPLE: assumed, no public source`.

## 2. Functions

```python
from lithocam.machine import Chain, from_mill

ch = Chain.load("examples/gcode_machines/example_bridge_saw_5axis.json")
ch.moving()                         # the moving joints, in q order
T = ch.tool_in_work(q)              # 4x4, the tool frame in the work frame, mm
F = ch.fk(q)                        # every link frame in the world
sols = ch.rotary_for_axis(n)        # 0, 1 or 2 settings of the revolute joints, degrees
lin = ch.solve_linear(p, sols[0])   # the prismatic values; raises MachineRefused
refusal = ch.check_limits({**sols[0], **lin}, where="cut 3 start")
```

- `q` is a sequence in `moving()` order, or a mapping that names every moving joint.
- Nothing is stored between calls. Forward kinematics, limit checks and the word mapping take one sample at a time.
  Every joint may change from one sample to the next, part-side revolute joints included. A turntable that is
  indexed between cuts and a turntable that turns inside a cut use the same functions.
- Inverse kinematics is exact. It covers chains with any prismatic joints and at most two revolute joints between
  `tool` and `work`: both on the tool side, both on the part side, or one on each. `rotary_for_axis` solves the
  revolute joints for a tool axis given in the work frame (Paden-Kahan subproblem 2). `solve_linear` then solves the
  prismatic joints by one linear solve. Each answer is checked by forward kinematics. A residual above 1e-9 times the
  scale is refused with `ik_residual`. No nearest fit is returned.
- At a pole one revolute angle is undefined and `rotary_for_axis` returns nothing. `pole` names the joint.
  `rotary_held` solves the other joint with that one held, when the result is exact.
- At a pole the rotary word is checked against the plan, because the pose alone cannot show it. The tool axis does
  not change with the undefined angle, and with TCP on the tool point does not move either. The planner gives the
  record its angle as a `rotary` hint. The post verifies the hint and posts it, and the read-back
  (`post.compare_gcode`) accepts a block for that record only when its rotary words are the hint, within half a unit
  of the last rotary decimal. A bridge saw at A 90 keeps its C this way.
- A value that is not a finite number is refused with `value_not_finite`: NaN, infinity, a bool, a string. This
  holds for joint values, points, axes, angles and program words, in every function. `check_limits` returns that
  refusal, also for an endless joint. Such a value never reads as inside a limit.
- `fit(joint, deg, ref)` gives the equivalent angle inside the limits nearest a reference, or `None`.
- `check_limits(q)` returns `None` or a `travel_limit` refusal with the joint, the value, `lo` and `hi`.
- `joints_from_words(words)` and `words(q)` map program words to joint values and back.
- `span(name, q)` gives the two end points and the radius of a span.
- `from_mill(mill_machine, tool_length)` builds the chain of an existing `head`, `table` or `3axis` machine file
  (`lithocam.post.MillMachine`). Its forward kinematics equals the post's. A rotary axis without a listed limit
  becomes endless, as in the post. A linear axis without a listed limit is not checked and is listed in
  `Chain.unlimited`. These chains have no bodies, so collision is not checked for them.

## 3. Values from a machine's control

A machine's control holds many of the numbers a chain needs. They can be copied into the machine file by hand, or
set in code with `Chain.set_values`. Which chain value matches what a control normally holds:

| Chain value | What a control normally holds |
|---|---|
| `<joint>.limits` of a prismatic joint | The axis travel limits, also called software end stops or soft limits, per axis |
| `<joint>.limits` of a revolute joint | The rotary axis range. A control may also say that the axis is endless (modulo) |
| `<joint>.rapid` | The rapid traverse rate per axis. Controls often show it in m/min or deg/s: convert to mm/min or deg/min |
| `<joint>.origin` of a rotary joint | The pivot offsets of the head or table kinematics: the distances between the rotary axes and from the last axis to the spindle reference point |
| `frame.tool.origin` | The tool length offset of the active tool, from the tool table |
| `frame.work.origin` | The work offset (the program zero on the table) |

Rules:

1. A value copied from a control is labelled with the control, the parameter name or number, and the date it was
   read. Example of the form: `"<control maker and model>, parameter <name or number>, read 2026-11-28"`.
2. The sign and the zero of a control parameter are the control's own. Check each against the chain's joint axis
   and joint origin before use. A pivot offset in a control is often measured from a different reference point.
3. No importer for a specific control exists yet. lithocam does not know the parameter numbers of any control and
   lists none.

```python
new = ch.set_values({
    "bridge.limits": {"value": [0.0, 3790.0], "source": "<control>, parameter <name>, read 2026-11-28"},
    "bridge.rapid": {"value": 28000.0, "source": "<control>, parameter <name>, read 2026-11-28"},
    "tilt.origin": {"value": {"xyz": [0.0, 0.0, -251.2]}, "source": "<control>, parameter <name>, read 2026-11-28"},
    "frame.tool.origin": {"value": {"xyz": [0.0, 60.0, -120.0]}, "source": "<control>, tool table, read 2026-11-28"}})
```

`set_values` returns a new chain and leaves the old one unchanged. Names are `<joint>.limits`, `<joint>.origin`,
`<joint>.rapid` and `frame.<name>.origin`. An origin value may give `xyz`, `rpy` or both. Every value needs its own
`source`: one without it is refused with `value_unset`. An unknown name is refused. The result is validated like a
file. An importer for one control reads the control's backup or parameter list and calls `set_values`. It does not
touch the chain code.

## 4. Generated cell files and the studio

`lithocam.machine.urdf` writes the files that the studio viewer and Tesseract read. They are derived from the chain.

```python
from lithocam.machine import urdf

path = urdf.write_cell(ch)             # <cache>/machines/<id>/<id>.urdf, .srdf, _plugins.yaml, .stamp
rid = urdf.register("my_machine.json") # program.ROBOTS[id], program.HOME[id], program.MACHINES[id]
robot = urdf.load_robot(rid)           # studio.kinematics.Robot, every moving joint active
qs = urdf.q_si(ch, q)                  # mm and deg to m and rad, in the URDF joint order
```

- The URDF is in metres and radians. Its root link is `world`. Each chain link is a link, and its joint carries the
  same name. The joints appear in the chain's order, so `q_si(chain, q)` is the joint vector of the URDF.
- Each body is a link of its own, `<link>__<body>`, fixed to its chain link by the joint `<link>__<body>__fixed`.
  A collision rule can then name one body: the blade and the guard sit on the same chain link and are still told
  apart.
- The `tool` frame is the link `tool0`. Every other frame is a link of its own name (`work`, `wire0`, ...). Their
  joints are `tool0__frame`, `work__frame`, and so on. The writer refuses any link or joint name used twice.
- An endless revolute joint is a `continuous` joint. A joint without a rapid rate gets velocity 0 and a comment.
- A chain with a moving joint without limits is not written (`value_unset`).
- The SRDF holds the group `manipulator` (the chain `world` to `tool0`) and the pairs that are never checked: bodies
  of one rigid group, and bodies of two groups joined by one moving joint.
- `write_cell` generates the texts on every call and compares them byte for byte with the files. When all are equal
  it writes nothing. A changed chain, a missing file and an edited or damaged file write every file again. An edit
  to a cache file therefore never survives. `<id>.stamp` is a record: the digest of the chain, the writer version and
  the hash of each file.
- `studio.kinematics.load_urdf(path, active="all")` makes every moving joint active, in file order. The default,
  `active="chain"`, is unchanged: the moving joints from the root to the TCP link. A machine whose joints form a
  tree needs `"all"`.
- `home(chain)` is a display start pose: the park value of each joint that has one, else the value nearest zero
  inside its limits.

## 5. Collision

`lithocam.machine.collide.MachineCell` checks the bodies of a chain in Tesseract. It needs `tesseract-robotics`. It
loads the generated cell files into a `lithocam.robot.Cell`, the collision path of the robot cells.

```python
from lithocam.machine.collide import MachineCell

cell = MachineCell(ch)
cell.add_obstacle("slab", "stock", box=(3000, 1400, 30), frame=T_in_work, parent="work")
cell.set_cut_mode(True)
hits = cell.in_collision_many(Q)          # one bool per row of joint values, mm and deg
moved = cell.in_collision_swept(qa, qb)   # between two samples
refusal = cell.first_contact(q)           # None, or `collision` with the two links and their classes
```

- Joint values are the chain's: mm and degrees, in `moving()` order or as a mapping. `MachineCell` converts them.
- The moving joints from `world` to `tool0` form the cell's kinematic group. Every other moving joint (a trolley, a
  turntable, a second column) is set by name with each sample. A part-side joint may move inside a cut.
- Never checked: bodies of one rigid group and of adjacent groups (the SRDF pairs).
- A body with `cutting: true` may touch the classes `stock` and `bed` only while the cut mode is on. With the cut
  mode off, that contact is a collision. A cutting body may never touch any other class.
- An obstacle is fixed to `world`, a chain link or a frame (`parent`), and moves with it. It is not checked against
  the bodies and obstacles of the rigid group it is fixed to: it stands on them. Sizes and the frame are in mm.
- A chain without bodies is not checked. The same holds when Tesseract does not load the cell files.
  `first_contact` then returns `collision_not_checked` and the other calls raise it. No call answers "free".
- A sample with a value that is not a finite number is refused with `value_not_finite` before Tesseract sees it.
  Tesseract reports no contact for a NaN pose. `first_contact` returns the refusal and the other calls raise it.
- The sweep casts each moving shape in a straight line between its two poses. Use it for short steps.

Tested 2026-11-28 with tesseract_robotics 0.35.0: Tesseract accepts a kinematic group of five joints and a group
that is one branch of a tree (risk 1 of the design). The fallback without a kinematic group was not needed.

## 6. Refusals

`lithocam.machine.refusal` holds the typed refusals. `Refusal` is the wire planner's type: `code`, `reason` and
`detail` with the value and the limit. `MachineRefused` is a `ValueError` that carries one. `MachineError` is a
`ValueError` for a file that cannot be read as written. `CODES` lists the codes of this layer and of the planners
built on it. Stage 0 raises these:

| Code | Raised when |
|---|---|
| `value_unset` | A physical value has no source, or a moving joint has no limits |
| `travel_limit` | A joint value is outside its limits |
| `ik_residual` | The exact inverse kinematics has no solution within 1e-9 times the scale |
| `value_not_finite` | A joint value, point, axis, angle or program word is not a finite number |
| `collision`, `collision_not_checked` | See the collision section |

## 7. Limits of this layer

- No value in an example file comes from a drawing or a measurement of a real machine. A clean limit or collision
  result says nothing about a real machine.
- Three or more revolute joints between tool and work are outside the exact inverse kinematics.
- Mesh bodies are not read. Bodies are boxes and cylinders.
- Rapid rates are stored and written to the URDF. Nothing here plans with them.
- Axis acceleration, backlash, squareness and thermal error are not modelled.
