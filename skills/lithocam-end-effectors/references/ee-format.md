# End-effector file format and tool library (large models)

## End-effector file (`lithocam.end_effector/1`)

The authority is `python/src/lithocam/endeffector/schema.json` (JSON Schema draft 2020-12). The module
`lithocam.endeffector` loads and checks files. The shipped examples are in
`python/src/lithocam/endeffector/library/`: two bow saws and one spindle exported from the presets.

| Key | Required | Content |
|---|---|---|
| `schema` | yes | `"lithocam.end_effector/1"` |
| `id` | yes | `[a-z0-9_]+` |
| `name`, `source` | yes | text. `source` says where the numbers come from |
| `kind` | yes | `spindle`, `wire_saw` or `other` |
| `units` | yes | `{"length": "mm", "angle": "deg", "mass": "kg"}`, fixed |
| `bodies` | yes | list of `{name, shape: box, cylinder, sphere or mesh, size or diameter+length, file+scale, origin, role: rigid or cutting, mass_kg, density_kg_m3}` |
| `tcp` | yes | list of `{name, origin, note}` |
| `mount` | no | `origin` (moves the whole tool) and `allow_links` (`[{link, reason}]`, contacts allowed with a reason) |
| `spindle` | for spindles | `collet_frame` (required), `collet`, `max_collet_mm`, `min_rpm`, `max_rpm`, `stickout_min_mm`, `stickout_max_mm`, `control` |
| `wire` | for wire saws | `guide_a`, `guide_b`, `travel` (required), `diameter_mm`, `span_mm`, `guide_bodies`, `tcp` |
| `mass` | no | `total_kg`, `cog_mm`, `density_kg_m3`, `source` |
| `io` | no | `requires`: the cell I/O sections the tool needs |

A frame is xyz (mm) followed by rpy (deg). The rotation is roll about x, then pitch about y, then yaw about z, all
about fixed axes: R = Rz(yaw) Ry(pitch) Rx(roll), the URDF convention.

### Collision rules (from the module docstring)

- **Rigid bodies** are checked against everything: part, table, turntable, fixtures and the robot. Excepted are
  the tool's own bodies, tool0, the flange and the link the flange sits on.
- **Cutting bodies** are checked against everything except the part. The CAM kernel and the stock simulation own
  that contact.
- **The wire** of a wire saw is a cutting cylinder between the guides. Without a diameter it is checked as its
  centre line, and the validator warns.

### Calls

| Call | Use |
|---|---|
| `endeffector.load(path)` | read and schema-check. `EndEffectorError` lists every problem |
| `endeffector.validate(ee, robot=None, cell_io=None)` | a `Report` with `errors` and `warnings`: closed meshes, TCP within reach, mass, wire |
| `endeffector.self_test(ee, robot, samples=400)` | the tool against the robot at home and over sampled wrist poses. Returns `home_free`, `home_pairs` and `pairs` with counts |
| `endeffector.from_spindle(spindle)`, `from_bow(robot)` | export a shipped preset as a file to start from |
| `endeffector.write(d, path)` | write a dict as a file |
| `Station.end_effector` | path to a file. The planner attaches its bodies to the collision cell (`planner.make_backend`) |

### Mass

The mass of the tool stack feeds the KRL `$LOAD` and the RAPID tool load. An unknown mass is refused at post on
those dialects. A placeholder centre of gravity is refused too (docs/POSTPROCESSORS.md "Payload", "Centre of
gravity"). Ask the owner for the maker's figure. Do not compute one from guessed densities.

## Tool library (CSV)

- The built-in library holds 63 survey tools: `stone_tool_library()` and `wood_tool_library()`, documented in
  docs/TOOLING.md.
- A CSV library replaces it per station: `Session(..., tool_library=csv)` or `s.load_tools(csv)`.
- The header is the column list (see `examples/data/statue_tools.csv`). Comment lines start with `#`.
- Columns used by the gates:
  - `wet_only`: yes or no;
  - `coolant_route`;
  - `mass_kg`, `holder_mass_kg`;
  - `stickout`, `flute_length`, `shank_diameter`: these make the shank collision body (docs/COLLISION.md
    section 1);
  - `holder_diameter`, `holder_length`.
- A missing shank field means no shank body, and the plan carries a WARNING naming the field. Fill it from the
  tool's drawing.

## Presets

Spindle and saw-head presets are in `lithocam.studio.spindles.PRESETS`. The ones marked "example size" are example
sizes, not datasheets. Saw heads (`ur10e_saw_head`, `kr120_saw_head`) mount the spindle at 90 degrees to the
flange, which keeps the wrist away from its singularity on disc cuts.
