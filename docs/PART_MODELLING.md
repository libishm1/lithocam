# Part modelling: making the part lithocam machines

lithocam reads parts (STEP, STL, OBJ, PLY, GLB, E57, XYZ, DXF, 3MF) but does not model them. This page gives two
optional routes to a part, for people and for AI agents:

1. **Parametric code.** Python recipes in `examples/parts/` build stone parts with build123d from named parameters and
   write STEP with exact edges and faces. A checker loads the STEP with lithocam's own reader, and a planning script
   plans one lithocam operation on it, headless, with collision checks.
2. **Blender through an agent.** An agent drives Blender through an MCP server, models or cleans a mesh, exports STL
   or OBJ, and lithocam loads it. This route is documentation only: lithocam ships no code from it and installs
   nothing for it.

Neither route is a lithocam dependency. Both write a file; lithocam reads the file in its own process.

Since 2026-11-21 lithocam also has a small built-in modeller, the **model stack** (docs/MODEL_STACK.md): primitives,
booleans, cuts by plane, arrays, extrude and revolve, offsets, shells and scan cleanup, on the mesh kernel already
installed. It has no fillet, chamfer, loft or sweep and writes no STEP. The two routes below remain the way to
those.

## Which route

| You have or want | Route |
|---|---|
| A dimensioned part: block, moulding, panel, tread, sink, arch stone, ruled surface | Parametric code. Exact faces, repeatable, every size a named number |
| A part to change by numbers ("make the tread 1200 long") | Parametric code: `--set length=1200` |
| Ruled faces for the wire saw or the disc saw (`wire_ruled`, `disc_ruled`) | Parametric code. `lithocam.ruled` reads the exact B-rep; a mesh has no rulings |
| Feature recognition (`lithocam.features`, quiddity) | Parametric code. quiddity needs a B-rep STEP |
| A free form: a sculpture, a carved ornament, a scan to repair or simplify | Blender through an agent, exported as STL |
| A scan to compare against the design (`Session.compare`) | Either; the scan side reads STL, OBJ, PLY, GLB, XYZ |

The milling steps plan on a triangle mesh in both routes. A STEP part is tessellated by `lithocam.mesh` (chord error
0.05 mm by default); a Blender part arrives as triangles already.

## Route 1: parametric recipes (build123d)

### Install (optional, a separate environment)

build123d brings a large OpenCascade wheel. Keep it out of the studio environment:

```text
python -m venv model_env
model_env/Scripts/python -m pip install build123d      # Windows; model_env/bin/python elsewhere
```

The development machine used an existing environment that already had it: build123d 0.13.0 with
cadquery-ocp-novtk 8.0.1.1.0 (OCP, the OpenCascade bindings) and Pillow 13.0.0, Python 3.12.7. Nothing was
installed into the studio environment. The recipe writes STEP; lithocam reads STEP. The two never share a process.

### Run a recipe

```text
python examples/parts/voussoir.py --params                         # the parameters as JSON (needs no build123d)
python examples/parts/voussoir.py --set span=1500 --set count=11 --out arch/k.step
```

Every recipe takes `--set KEY=VALUE` (repeatable), `--out FILE.step` and `--params`. The last printed line is

```text
PASS <file> <LxWxH mm> <faces> <edges>          e.g. PASS arch/k.step 205.7x254.0x300.0 6 12
FAIL <reason>                                   exit status 1, e.g. FAIL rise 900 must be at most span / 2 = 750
```

Units are mm. Parts are built in the pose they are machined in, on z = 0. `origin` = `corner` puts the minimum corner
at 0,0,0; `center` puts the xy centre on 0,0 (the turntable axis). The STEP header carries a fixed time stamp, so the
same parameters give the same bytes. The edge count leaves out degenerate edges (sphere poles).

### Recipes

All dimensions are example values, not taken from a standard. The tread defaults follow lithocam's own test part
(`python/tests/data/make_parts.py`, stair tread 1000 x 300 x 40 with 5 x 3 grooves). Geometry formulas are plane
geometry only; no recipe uses a physical constant.

| Recipe | Parameters (default) | Faces / edges | lithocam operation planned |
|---|---|---|---|
| `chamfered_block.py` | length 400, width 250, height 150, chamfer 10, chamfer_vertical true, chamfer_bottom false, origin corner | 18 / 36 | `waterline`, ball D8 |
| `cornice_moulding.py` | length 1000, depth 200, height 150, band 30, ogee_radius 35, fillet 15, quirk 10, cove_radius 25, origin corner | 12 / 30 | `steep_shallow`, ball D8 |
| `fluted_panel.py` | length 600, width 400, thickness 40, flutes 7, flute_radius 12, flute_depth 10, pitch 50, end_margin 60, origin corner | 27 / 68 | `raster` along the flutes, ball D8 |
| `sink_tray.py` | length 500, width 350, thickness 50, pocket_length 400, pocket_width 250, pocket_depth 20, corner_radius 30, groove_radius 8, groove_depth 6, groove_start 40, drain_diameter 40, drain_offset 50, origin corner | 18 / 46 | `rough_plane`, flat D12, 1 mm left |
| `bullnose_tread.py` | length 1000, going 300, thickness 40, nose_radius 20, grooves 2, groove_width 5, groove_depth 3, groove_offset 30, groove_pitch 15, groove_end_margin 50, origin corner | 16 / 36 | `steep_shallow`: waterline on the nosing, raster on the top, ball D8 |
| `voussoir.py` | span 1200, rise 300, ring 250, depth 300, count 9, index -1 (middle), pose bed, origin center | 6 / 12 | `wire_ruled`, diamond wire, turntable |
| `hypar_block.py` | length 400, width 300, h_00 150, h_10 250, h_01 250, h_11 150, origin center | 6 / 12 | `wire_ruled`, diamond wire, turntable |

Notes per recipe:

- **Cornice.** The stone lies on its back with the profile up, and the profile is a single-valued height, so a 3-axis
  or robot spindle reaches all of it. The sweep is a straight extrusion (a sweep along a line), which keeps the faces
  analytic: planes and cylinders.
- **Fluted panel.** Each flute is the trace of a ball of `flute_radius`: a circular segment in section with spherical
  ends, what a ball mill of that radius leaves.
- **Sink tray.** The drain groove is round-bottomed and runs along the pocket's centre line into the drain hole. The
  floor is flat; a fall to the drain is not modelled.
- **Bullnose tread.** `nose_radius` = thickness / 2 gives a full half round. Its lower half faces down: from the top
  setup no 3-axis tool reaches it (see Limits).
- **Voussoir.** Intrados radius R = (span^2 / 4 + rise^2) / (2 rise), half angle a with sin a = span / (2 R); the arch is
  cut into `count` equal angles by radial joints. With `pose` = `bed` (default) the stone stands on its lower joint and
  the intrados and extrados rulings run horizontally through the wall depth, where a bow saw reaches them. With
  `pose` = `face` it lies on its arch face; every ruling of the curved faces is then vertical and ends on the table, and
  the wire plan of that pose cut only the two joints.
- **Hypar block.** The top is the ruled loft between the straight top edges at x = 0 and x = length:
  z = h_00 + (h_10 - h_00) u + (h_01 - h_00) v + (h_00 - h_10 - h_01 + h_11) u v. It is straight along every line of
  constant u and of constant v, so a wire cuts it in straight sweeps.

### Check the STEP

```text
PYTHONPATH=python/src model_env/Scripts/python examples/parts/check_step.py part.step \
    --json part.check.json --stl part.stl [--ruled part.ruled.json]
```

It reports one solid, valid (BRepCheck), closed (every edge on two faces), positive volume, face and edge counts, the
bounding box, the smallest edge length, and whether lithocam's reader (`lithocam.ruled.read_step`) loads it and
`lithocam.mesh` tessellates it. `--stl` writes that tessellation for `Session.load_part`; `--ruled` writes the face
analysis of `lithocam.ruled` for `Station.ruled_path` (the `wire_ruled` and `disc_ruled` steps). The last line is
`PASS <file> <LxWxH> <faces> <edges> min_edge=<mm>` or `FAIL <reasons>`. A smallest edge far below the tool radius
or the wire diameter is a sign of a modelling sliver.

The checked STEP can also go straight into the studio's model stack without the command line: source `step`, run by
the B-rep worker in this same modelling environment (`LITHOCAM_MODEL_PYTHON`), with face ids per triangle, the
ruled-face JSON from `ModelHandle.ruled()` and STEP out (docs/BREP_WORKER.md).

### Plan it in lithocam

```text
PYTHONPATH=python/src studio_env/Scripts/python examples/parts/plan_part.py voussoir part.stl \
    --ruled part.ruled.json --out-dir out
```

`plan_part.py` runs in the studio environment (the `_lithocam` core, tesseract-robotics for collisions; no build123d,
no OCP). `PLANS` at its top names per recipe the robot (UR10e), the work frame, the tool library
(`examples/data/temple_relief_tools.csv`) and one step. Feeds and spindle speeds are example values copied from
`examples/studio/temple_relief_ur10e.lcs.json`, not cutting data. It simulates with collisions on (`--no-collisions`
to skip) and writes the station (`<recipe>.lcs.json`, which the studio opens), the result (`.plan.json`) and the
planned path in the part frame (`.path.npz`: the TCP, the wire at each cutting sample of a wire step, and the
unreachable or colliding samples). The last line is `PASS <recipe> <summary>` or `FAIL <recipe> <summary>`; for a wire
step it adds per face the rulings cut (`k/n`), `none reachable` or `faces the table`. A wire plan can be OK while some
faces got no ruling, so read that list.

The milling plans set the step's `boundary` to the convex hull of the part's footprint grown by 3 mm (`boundary_grow`).
The D8 ball (radius 4) then reaches the edges of the top features but never runs down the sawn outer faces. Those
faces are deeper than the tool's 20 mm flute length, and the first plans without a boundary were refused there: the
shank rubbed the wall (up to 1694 colliding samples on the 150 mm block). The temple relief stations use a boundary
for the same reason.

`render_part.py PART.step OUT.png [--path PATH.npz]` draws the part, and with a path the planned cuts beside it, with
a numpy z-buffer (modelling environment; Pillow). `make_all.py OUT_DIR --model-python ... --lithocam-python ...`
runs all four scripts for every recipe and writes `summary.md`.

### How an AI agent uses the recipes

1. Pick the recipe closest to the part. Read its docstring and `--params`.
2. Copy it if the shape needs new code; otherwise change only named parameters with `--set`.
3. Run it in the modelling environment. Read the last line. On `FAIL`, the reason names the parameter and its bound:
   correct that parameter and run again. Do not edit the command-line block at the bottom; it is the same in every
   recipe.
4. Run `check_step.py` on the file. Accept only `PASS`. Compare the bounding box with the size you meant.
5. Plan with `plan_part.py` (add an entry to `PLANS` for a new recipe), or load the STL in your own
   `lithocam.studio.api.Session`. Read `r.summary()`, `r.errors` and the issues; a plan with unreachable or colliding
   samples is not a proof.
6. Render it and give the PNG to a person. The truth criterion is visual: a person checks the part and the path.

A new recipe keeps the contract: a `PARAMS` dict at the top with a comment per entry, a `check(p)` that raises
`ValueError` naming the parameter, a `build(p)` that returns one solid, and the shared command-line block.

## Route 2: Blender through an agent

[MCP for Blender](https://github.com/ahujasid/blender-mcp) (MIT licence) connects an MCP client to a running Blender:
an add-on opens a socket server inside Blender (localhost, port 9876 by default), and an MCP server forwards the
agent's tool calls to it. As read from its README on 2026-11-21: the package is `mcp-for-blender`, started by the
client with `uvx mcp-for-blender`; `uvx mcp-for-blender install-addon` installs the add-on, which is then enabled in
Blender's add-on preferences; the add-on's server is started from the "MCP for Blender" tab of the 3D view's side
panel (N). Its tools include `get_scene_info`, `look` (viewport and render views) and `execute_blender_code` (runs
Python inside Blender). Check the README for the current names; they have changed between versions.

Workflow:

1. Set the scene to millimetres before modelling: Scene Properties, Units, Unit Scale 0.001 and Length Millimeters.
   One Blender unit is then 1 mm, which is what lithocam reads from an STL.
2. Model or clean the part through the agent: remesh, close holes, remove loose parts, apply modifiers, set the
   base on z = 0 with z up.
3. Export STL (milling and the studio's part) or OBJ (scan comparison) with modifiers applied and a scale of 1. From
   Python, recent Blender versions export with `bpy.ops.wm.stl_export` and `bpy.ops.wm.obj_export`; have the agent run
   `help(bpy.ops.wm.stl_export)` in that Blender for the option names of its version.
4. Check the mesh in the studio environment before planning:

   ```python
   from lithocam.studio.cam import load_stl
   from lithocam.meshslice import weld
   from lithocam.meshfix import check_closed, fill_holes
   V, F = weld(load_stl("part.stl"), 1e-6)
   print(check_closed(V, F))          # closed, oriented, boundary_edges, volume, manifold_ok (needs manifold3d)
   ```

   An open mesh is closed with `fill_holes(V, F)` or back in Blender. Read the bounding box: a part 1000 times too
   small or too large was exported in metres.
5. Load it: `Session.load_part("part.stl")`, then add steps and `simulate(..., collisions=True)` as in
   `docs/STUDIO.md`. A mesh has no B-rep, so `wire_ruled`, `disc_ruled` and `lithocam.features` do not apply.

Cautions:

- `execute_blender_code` runs any Python in Blender, and the add-on's socket has no authentication. Save the file
  first, keep the port on localhost, and read what the agent runs.
- The README states that a minimal anonymous usage record is collected unless `DISABLE_TELEMETRY=true` is set, and
  that collecting your content is opt-in. Set the variable for private parts.
- The server can also fetch assets and generated models from third-party services. Their licences are not
  lithocam's; do not put such a model in a shared station without checking its licence.

## Limits

- The recipes cover prismatic, extruded, lofted and ruled parts. Freeform carving belongs to route 2 or to a scan.
- Each recipe plans one operation as a proof that the part is machinable input. That is not a process plan: roughing,
  the faces the step does not reach, tool choice and feeds are left to the user.
- From the top setup no 3-axis step reaches faces that point down: the lower half of a full bullnose, a bottom
  chamfer, an overhanging cornice in its installed pose. Turn the part (a second setup) or use a profile wheel.
- A 3-axis drop-cutter leaves material where the tool is wider than the feature: the D8 ball does not reach the floor
  of the 5 mm tread grooves; a narrower tool or a saw cuts them.
- The wire plans read the ruled faces of the exact B-rep. A ruling longer than the wire bow is labelled `flank` or
  `point` by `lithocam.ruled` (`--wire-length-max`), not cut by the wire. A vertical face whose rulings end on the
  table (the sawn sides of the hypar block, the arch faces of the voussoir) gets no ruling from the bow saw: the bow
  would pass under the stone. Those faces come from the sawn block.
- The milling boundary keeps the ball off the sawn outer faces; those faces, and the vertical chamfers of the block,
  are left to the saw.
- Dimensions are example values. Check the sizes of a real part against its drawing and the applicable product
  standard.
- build123d's import took 6 to 25 s per process on the development machine (longer under load), so each recipe run
  costs that much.

## Licences

- build123d: Apache-2.0. OCP (the OpenCascade Python bindings, the `cadquery-ocp` wheels): Apache-2.0. OpenCascade
  Technology: LGPL-2.1 with the OCCT exception. All three are a separate, optional install in their own environment;
  lithocam does not bundle them, and the recipes run in their own process.
- MCP for Blender: MIT. Blender: GPL. Not installed, bundled or imported by lithocam; this page only describes their
  use.
- The recipes, `check_step.py`, `plan_part.py`, `render_part.py` and `make_all.py`: Apache-2.0, like lithocam.
