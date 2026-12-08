# Collision checking: what is checked, and how its cost is cut

Status 2026-11-16 (branch dev/collision); section 1b 2026-11-17 (branch dev/end-effector); section 5 2026-11-24 (branch dev/planner9). Measurements and soundness runs: outputs/2026-11-16/speed_collision/
REPORT.txt in the author's workspace. Not visually validated.

## 1. What the collision system covers

Two different precision needs, two different checks.

- The cutter's cutting part against the target surface is the CAM kernel's job, at machining tolerance: the
  drop-cutter and path kernels keep the cutter profile on or above the part (docs/VERIFICATION.md rows 10 to 14) and
  the stock simulation verifies it (docs/STOCK_SIMULATION.md). Collision checks are not spent on it.
- The collision system covers the bodies that must never touch: the cutter shank above the flutes, the tool's
  holder, an extension holder, collet nut, spindle body, wrist and arm links, the wire bow, against the part, the
  table and the cell (robot.Cell, Tesseract).

`studio.planner.CellBackend` attaches the spindle stack (`Spindle.solids()`) as link `spindle`, and on every tool
mount (`program.expand`, `CellBackend.set_cutter`) the mounted tool as two more links on tool0, built from the tool
table by `studio.spindles.collision_cutter` and placed from the spindle's collet face (`Spindle.collet_frame()`):

| link | bodies | checked against | allowed (not checked) |
|---|---|---|---|
| `cutter_body` | shank above the flutes (from the flute length to the gauge line), the tool's holder (`holder_diameter` x `holder_length` behind the tool's collet face), an extension holder (its segments) | the part, the table, fixtures, the robot links; in the prefilter too (ball cover of each cylinder) | spindle, tool0 / flange / wrist link it is mounted on, `cutter_tip` |
| `cutter_tip` | the cutting part: the flutes over the flute length; a ball end mill as a ball at the tip plus the flutes above it | the table, fixtures, the robot links | the part (the CAM kernel and the stock simulation own that contact), spindle, mounting links, `cutter_body` |

Decided 2026-11-16 (D1). No length is invented. The shank body needs the tool's flute length, shank diameter and
its own stickout (the TCP's default stickout of flute + 15 mm when the tool has none is a planning default, not a
measured length). When one is missing the shank body is not created and the plan carries a `WARNING` issue naming
the tool and the missing field. Without a flute length the whole stated stickout counts as cutting part. A holder
needs both of its numbers. An extension holder needs its segments (a statue step's `extension` field) adding up to
the station's projection (`tool_extensions`); a projection alone has no diameters and gives a warning. Tools with
a neck of unstated length (T-slot, keyhole, dovetail) get no shank body. Arbor-mounted and non-rotary kinds
(`spindles.NO_COLLET_KINDS`: saws, wires, pads, pens, chisels, ...) get no cutter bodies, as before. With the
station's tool length override the collet face is unknown, so no cutter bodies either. In wire mode the cutter
links are off with the spindle; print and calibration steps remove them.

Statue links (2026-11-16, docs/STATUE_MILLING.md): on a link the cutting part must not touch the part either, and
the cell allows that contact. `studio.statue_ops.CutterGuard` checks it (ball and flutes against the exact part
mesh); the rigid bodies stay the cell's when the cell holds them (`CellBackend.holds_cutter_body()`). The guard
checks them on a voxel field only when the cell does not hold them. Worker processes (SP3) get the same cutter
state as the parent's cell (`CellBackend.cutter_state()`, compared before a worker's plan or check is used).

Measured on the benchmark plans (2026-11-16, under load; outputs/2026-11-16/collision_shank/ in the author's
workspace). Every sample of the coarse relief plans checked with and without the cutter bodies: UR10e 21 of 91,095
and KR120 21 of 89,331 poses are now rejected, all in the B3 rest pass (B3: 3 mm shank from 8 mm above the tip),
all `cutter_body` against the part; 20 of the 21 touch the raw relief mesh too (the shank really rubs the stone),
1 touches only the tiles' hull. No pose was freed. The KR120 tool S1 has no stickout in the tool data, so it has no
shank body (warning). Statue sample (IRB 6700, B16, 4,000 IK poses near the surface): 63 change status, 58 of them
also on the raw mesh; 1,000 joint steps: 26 change. Soundness with the cutter attached (8,000 poses and 2,000
segments per relief, 4,000 and 1,000 on the statue): 0 proven poses or segments in contact on the tiles or the raw
mesh in these sampled sets only, and the final answers with the prefilter on and off are equal everywhere. Cost: the shank sits close to the
stone, so about 6 percent of the real relief samples now fall back to the full check (before: 0.03 percent UR10e,
0.5 percent KR120); a batched check went from 0.19 to 0.22 ms (UR10e) and 0.31 to 0.37 ms (KR120) per pose.

## 1b. Round 2 (2026-11-17): the gaps of the coverage audit closed

The design rule: no contact is allowed with the table, the turntable, the wire or bow, or the robot itself. The checks enforce it sample by sample when they are switched on (off by default), so a posted program is not shown to be free of collisions. The audit
(python/tests/test_collision_coverage.py, outputs/2026-11-17/end_effector/COVERAGE_MATRIX.md in the author's
workspace) found pairs nothing checked. What changed:

- The wire is a collision body. cells/make_cells.py adds `wiresaw_wire`, a cylinder on the wire's centre line between
  the pulley bottoms (`WIRE_LINE_RADIUS`, 0.1 mm across: a line, not a wire size). A wire step gives it the wire
  tool's diameter (`robot.Cell.set_wire_diameter`; workers get the same through `parallel.PooledBackend._scene`).
  `Cell.set_wire_tool(True)` allows its contact with the part (the cut). Against the table, the turntable, the
  robot, fixtures and the floor it is checked. Not built: the cut intent (contact with the part only along the
  ruling being cut, none on link moves); the test file keeps it as a strict xfail.
- Self-collision exclusions are sampled (make_cells.py `SELF_COLLISION`): adjacent links and the bolted bow stay
  excluded; the pairs the old rule excluded (links two apart, the bow with the link before the last) are checked
  unless they never met in 10,000 seeded samples (numpy default_rng(20261117)) within the joint limits. Pairs three
  or more apart are always checked. A candidate that meets in every sample is a hull too fat for its link: it is
  checked, not excluded (the KR 480 and KR 500 primitive wrists). Newly checked: UR10e upper_arm/wrist_1,
  forearm/shoulder, forearm/wrist_2; KR120 base_link/link_2, link_1/link_3; KR 480 link_1/link_3; IRB 6700
  link_4/link_6. Where their hulls meet, the official triangle meshes meet too (92 to 100 percent of 3,000 seeded
  poses), so these are real contacts of the meshes, not hull artefacts.
- Station obstacles (lithocam.cellscene): a fixed table (`Station.table`, or the stock footprint with its top
  `BELOW_STOCK_MM` under the stock bottom when there is a stock and no turntable), a floor (`Station.floor_z_mm`),
  and fixtures (`Station.fixtures`). Their contact with the part is allowed. `cellscene.prepare` adds them and runs
  a one-time static check of the robot base against every fixed obstacle (Bullet checks no pair of two static
  links). It is called where a backend is built (program._expand, worker.tasks, studio app and api).
- Arbor tools (spindles.ARBOR_KINDS, disc saws included) have a head body: a blade of the tool's diameter, kerf
  thick, centred on the TCP, or a head of its diameter and length up to the TCP; a cutting body. A missing
  dimension leaves it out with a WARNING on the plan, as for a cutter (ruling D1).
- A side-mounted spindle given by its TCP (Spindle.tcp_flange) has a body when it has geometry
  (`Spindle.body_cylinders`; the Q-LAB KR 500 preset: the cylinder enclosing its own mesh, read at run time). Without
  geometry the plan says the spindle body is not collision geometry.
- The station key carries `program.COLLISION_MODEL`, so a plan checked before these changes never stands in for one
  checked now.

Open: better link shapes for the KR 480 and KR 500 cells (their primitive link_3 and link_6 always overlap, so the
cells refuse every pose) need the arms' own geometry, which neither the repository nor the robot library holds.

## 2. Why the check cost grew with the tile count (diagnosis)

A relief is one Tesseract link `part` made of 3,249 convex tiles (10 mm), a statue up to 8,000 convex cells. The
contact managers are Bullet's BVH managers (cells/contact_manager_plugins.yaml). The link becomes one
`btCompoundShape` with a dynamic AABB tree, so the broad phase is not missing. The cause is the size of the boxes in
that tree:

- Tesseract builds each convex mesh as a `btConvexHullShape` and calls `addPoint` per vertex
  (tesseract `collision/bullet/src/bullet_utils.cpp`, `createShapePrimitive(ConvexMesh)`, tag 0.35.0). Every
  `addPoint` recomputes the cached local box with the shape's margin at that moment, Bullet's default 0.04 m
  (`btConvexInternalShape` constructor, `CONVEX_DISTANCE_MARGIN`; `btPolyhedralConvexAabbCachingShape::
  recalcLocalAabb` adds `m_collisionMargin`). Tesseract then sets the margin to 0, which does not recompute the box.
- So every tile, and every robot link hull, carries a box 40 mm larger on each side. Every tile within about 40 mm
  of a link's (rotated) box is a narrow-phase candidate and costs a GJK distance query (the manager asks for closest
  points). The UR10e upper arm hull has 927 vertices: about 10 us per candidate.

Measured (relief_ur10e real samples, under load): the time of a single-link check correlates with the number of
candidate tiles under the inflated boxes (upper arm r = 0.91, 9.8 us per candidate; spindle r = 0.72, 2.2 us per
candidate; with exact boxes the spindle has 0 candidates on average). Moving the part 100 m away, or disabling it,
brings a check back to 0.07 to 0.09 ms. More, smaller tiles put more candidates in the same inflated region, hence
the linear growth with tile count. The FCL discrete manager (no cached margin) gave the same answers on 2,000
perturbed poses at about half the mean time, with the same heavy tail (it is not in the shipped plugin list).

The fix in Tesseract itself is one line (recompute the local box after `setMargin(0)`, or set the margin before
adding points). That is an upstream change; lithocam does not patch the wheel.

## 3. Distance-field prefilter (`include/lithocam/partfield.hpp`, `python/src/lithocam/collfield.py`)

Field. The part is the union S of the convex pieces Tesseract checks (the same hulls: vertices and faces read from
the part link). Nodes of a grid of spacing `cell` (2 mm default) are marked when they may lie within cell sqrt(3)/2
of a piece, using half spaces of the hull's face normals (any direction set gives a valid lower bound of the
distance, `dist(x, P) >= n.x - h_P(n)`). The exact squared Euclidean distance transform (Felzenszwalb and
Huttenlocher 2012) gives D, the distance to the nearest marked node, stored rounded down to float32. Then

    dist(x, S) >= D(x) - cell sqrt(3)/2 >= trilinear(D)(x) - cell sqrt(sum t(1 - t)) - cell sqrt(3)/2 - eps,

with t the fractional coordinates of x in its cell (D is 1-Lipschitz; the weighted mean of |x - g_c| is at most the
root of the weighted mean of |x - g_c|^2). The bound loses at most cell sqrt(3) + eps (3.46 mm at 2 mm). Outside
the grid the distance to the pieces' bounding box is used.

Bodies. Each collision element of a link that Tesseract pairs with the part (active, enabled, not allowed in the
ACM) is covered by capsules or balls whose union contains it: a capsule and a sphere exactly; a cylinder or cone by
balls hugging it (layers and annular sectors; the in-plane distance from a ball centre to its sector is largest at a
sector corner, so a corner check bounds it; overshoot about 0.6 of the step, step max(6 mm, R/5)); a box by one
capsule along its longest axis; a mesh by one capsule around all its vertices (it contains their convex hull, so
the mesh). A single capsule per cylinder overshoots a flat end by its radius: on the reliefs 16 percent of the real
UR10e samples were then not proven because of the 17.5 mm nut; with the ball cover 2 of 3,000 (KR120: 13 of 3,000).

Proof. A capsule (segment a b, radius r) is proven clear with margin m by sphere tracing (Hart 1996): at a point x of
the segment with c = lower_bound(x) - r - m > 0, every point within c of x keeps distance >= r + m, so the walk
advances by c. This is Proposition 1 of Zaragoza Chichell et al. (2024) for a shank axis, with a lower bound in place
of the exact signed distance. A walk step below 0.05 cell, or a point within the bound, means not proven.

Swept. Tesseract's continuous check casts each link as the convex hull of its two placements. The hull of a capsule
at two placements (axis ends a0 a1 and b0 b1) lies in the capsule around the midpoint segment
((a0+b0)/2, (a1+b1)/2) with radius r + max(|a0 - b0|, |a1 - b1|)/2 (the four corners lie in that convex set). That
capsule is proven as above.

Decision. A discrete check proves every body of the pose. If proven, Tesseract runs on a manager with the part
disabled (self-collision, table, other obstacles); otherwise the full check runs. A swept check does the same with
the cast model, and `linkplan`'s fast arm cast too. So every answer is Tesseract's answer; the field only decides
when the part pair may be skipped, and only when it proves clearance. The prefilter applies to parts made of convex
pieces (reliefs, statues in `collision_part` mode `pieces`); a raw triangle-mesh part keeps the full check.

## 4. Fewer checks

- Pose cache (one check per pose geometry). Revolute joints repeat every 2 pi; the ladder keeps up to two winds per
  IK branch, and a lazy re-solve often lands on the other wind. Answers are cached per scene by the pose with each
  turning joint (revolute, continuous) wrapped to [-pi, pi) and every other joint (a slide, in metres) at its own value,
  rounded to 1e-12 (collfield.pose_key; before 2026-12-05 a slide was wrapped too, so slide poses 2 pi m apart shared
  one answer). The tool stack does not depend on the IK branch, but the arm does, so a whole
  pose answer can only be shared between winds; the tool stack's own field proof is a few microseconds and is not
  cached separately.
- Batch (`Cell.in_collision_many`, `CellBackend.in_collision_many`): one C++ call proves the part pair for an array
  of poses on `LITHOCAM_THREADS` threads (default 8); program.expand's 3-axis sample check uses it.
- Safe-ball certificates (`PartFieldPrefilter.check_sequence`). A free pose q_c whose part clearance c_p is
  certified by the field (the walk at half steps returns min over bodies of distance minus radius) and whose
  nearest other pair is d apart (Tesseract with contact distance 20 mm; d = 20 mm when no pair is closer)
  certifies every later pose q with sum_j |q_j - q_c,j| R_j < min(c_p - m, (d - 1 mm - m)/2), m the contact
  margin. Two bodies approach each other by at most twice the largest point motion, hence the half. When attempts
  keep failing (16 in a row), the next 512 poses are checked without trying. R_j bounds the distance of any moving body
  point from joint j's axis in every configuration (sum of the joint-origin offsets down the chain plus the body
  cover's reach), so no point moved farther than that sum (the joint-space bound of Schwarzer, Saha and Latombe
  2005), no pair distance dropped below the contact margin, and the pose is free without a check (Zaragoza Chichell
  et al. 2024, Proposition 1, applied to whole bodies and joint steps).
- Certificates with body clearances and external axes (2026-12-05). Per-pair margins: the certificate manager
  reports each pair with a gap up to its contact margin M (max(m, gap), `Cell.margin_data`) plus 20 mm, and the
  pair slack is s = min over the reported pairs of d - M (20 mm - m for a pair not reported). A certificate needs
  s > 1 mm and the part proof; the part's capsules carry each link's gap, so c_p - m keeps the part pairs' gaps.
  External axes (a turntable driven as E1, each axis of a positioner, a slide): Rx_k bounds the move of any body
  point that hangs on axis k per unit of the axis. A body joined to the axis's child frame by fixed joints only is
  taken at its exact radius about the axis line (its points turn on circles); a body with another moving joint in
  between (the turn axis of a tilt-turn positioner, seen from the tilt axis) by its reach from its own origin plus
  the joint-origin offsets on the way up (plus a slide's larger end of travel); a slide moves every point by its own
  move. With dq = sum_j |dq_j| R_j and de = sum_k |de_k| Rx_k, a later pose is covered when
  dq + 2 de < c_p - m and dq + de < (s - 1 mm) / 2: every body moves at most dq + de, the part at most de, and a
  pair closes by at most the sum of its bodies' moves. A sequence issues no certificate when an arm joint or an
  external axis has no bound (arm_reach, ext_reach), a driven slide whose travel enters a bound is outside its limits
  in a row (ext_reach: the bound holds only inside that travel), the part hangs on an arm joint
  (part_moves_with_arm), or a link's contact margin with the part exceeds its capsule gap plus m (part_margin). The
  terms are tested against values made apart from the prefilter (tests/test_certs_terms.py and the boundary set in
  tests/test_certs.py: radii by hand, dense arm levers, distances from a separate wide query checked against
  lithocam.verify.exactdist). The GPU swept clear
  (`gpu/swept.py`) already carries both terms: its pair thresholds are the cell's margins and its link rates walk
  every joint above a link, the table's included. Tests: `python/tests/test_certs.py` (equivalence with Tesseract
  alone, dense displacement bounds on the E1 cell and a tilt-turn positioner, a boundary set at 0.999 and 1.001 of
  each certificate edge, and a planted fault per term).
- Coherence between neighbouring poses (warm start of the walk from the last failing point, or the last nearest
  witness): designed, not implemented (REPORT.txt).

## 4b. The acceptance check of a planned link keeps every posted waypoint (2026-11-22)

A planned link (`lithocam.linkplan`, tiers 2, 3, 5 and 6) is accepted only by `_Checker.verify`: joint steps,
limits, the floor under the stock, a discrete collision check at every sample, then the continuous check
(`swept_free`: the cast of the arm, the tool bodies and, on a statue step, the cutter guard) between kept samples.
The samples are thinned for the continuous check so that no joint and no driven table moves more than one check
step between two kept samples (`_Checker.decimate`). Until 2026-11-22 the thinning looked at the step size only.
A kept pair could then lie on two different legs of the path, and the segment checked was the chord across the
waypoint between them: a motion the robot does not make. Two errors followed. A path whose every leg is free was
refused for the chord (4 of the 35 refused links of the head and fold on the one-sided mesh, 3 of 23 on the
decimated mesh). And a chord could be free where a leg is not; no such case was found, but the check did not
exclude it.

Now `verify(Q, E, must=...)` takes the sample indices of the posted waypoints and `decimate` keeps each of them
(and the sample before it when the step to it would otherwise exceed the check step). Every checked segment then
lies on one leg of the posted path, between two samples of that leg. The retreat link (tier 5) also keeps every
sample of its two straight retreats, which are Cartesian lines and not joint chords. The change has no switch
(owner's ruling of 2026-11-22): it only adds kept samples, so the continuous check runs on more and shorter
segments, each on the posted path. Cost on the head and fold benchmark: within the run-to-run spread (Finish 806 s
and 796 s on the two runs after the change, 845 s before). Tests: `python/tests/test_linkplan_retreat_reuse.py`.
What it does not do: it does not check the controller's own path between two waypoints of a joint move (the
planner assumes the joint-linear interpolation it samples). Body clearances: section 5.

## 5. Body clearances and the stone present (2026-11-24, planner round 9)

Until round 8 the cell held the finished part only, with contact as the test (margin 0). A spindle body could pass
through rough stock not cut yet (gap check of 2026-11-24 in the author's workspace: 13 Finish and 32 Detail posted
samples of the statue by its strict count).

**Body clearance per class** (`Station.body_clearance`, `studio.cell_limits`). Body classes: `shank` (link
`cutter_body`: the shank above the flutes), `holder` (link `cutter_holder`: the tool's holder and an extension
holder, split from `cutter_body` for this), `spindle` (link `spindle`: nose, body, plate), `arm` (the robot's links).
Obstacle classes: `stock` (the part link, and the stone present below), `table` (turntable, fixed work table),
`pedestal` (every other fixed obstacle: a pedestal, fixtures, the floor). The cutting part (`cutter_tip`) has no
class. The value is cell data set by the user: `{class: mm}` or `{class: {obstacle: mm}}`. There is no built-in
value, from a paper or otherwise: a class without one keeps 0 mm, and every result and posted header carries
`WARNINGS["no_body_clearance"]`. The clearances are Tesseract pair margins (`robot.Cell.margin_data`; every contact
manager of the cell, the prefilter and the link planner's cast is built with them), and the distance-field
prefilter grows each link's capsules by the link's gap from the part, so a proof keeps it. Safe-ball certificates
keep each pair's gap (section 4, 2026-12-05).

**The stone present before a step** (`studio.stock_guard`). For a finishing-type statue step (statue_finish5,
statue_rest, statue_trace) the stone present is the stock the station's earlier roughing leaves: the SdfStock of the
statue_rough chain, simulated from the roughing steps' own data (blank, setups, tool, stepdown, stepover, allowance,
stock cell; about 20 s on the statue). Earlier means the programs before this one and the steps before it, in the
station's order; every setup of the chain must be before the step, otherwise the step is planned against the
finished part only and says so (`WARNINGS["stock_not_modelled"]`). The stone only gets less, so this bounds the
stone before every later step from the safe side: the Finish and Detail cuts made since are counted as not made.

Stone model and bound. Carving keeps the SdfStock values lower bounds only (in cleared air they stay a few mm above
0), so they are not used as distances. The stone is the union of the balls of half a cell diagonal h about the nodes
with value 0 or less (the simulation's own resolution). Near the part it is replaced by the part grown by the
roughing allowance plus h: a stone point within that of the part is in the grown part (exact signed mesh distance,
the angle-weighted pseudo-normal sign of the cutter guard); every other stone point has its node farther than the
allowance from the part, and those nodes form the voxel set. The voxel set's distance is a separable distance
transform on a grid padded with air (exact up to 250 mm, capped there), less h, interpolated trilinearly with the
error term of section 8 statement 3; a cell with a stone corner reads as stone. On the statue the near band is 3 mm
+ 5.2 mm: a rigid body keeps 8.2 mm from the finished surface plus its clearance where no other stone is near.

**The roughing as posted** (2026-11-28, planner round 10). The chain above is the roughing as generated. A roughing
cut the planner did not post removed no stone, so a planned roughing program writes a record (`record_rough`, kept
in the result file) and a finishing step reads it:

- What the record counts. `unreachable`: posted samples that are not ok. `errors`: the program's errors (a refused
  link is one). `left_out`: the cut samples generated and not posted, one per roughing step that posts no cut, AND
  the non-cutting moves the planner trimmed at the ends of a step. `left_out_unknown`: a step whose report was
  missing. For the reader the record also gives the two parts of `left_out` apart: `left_out_cuts`, and
  `trimmed_moves` (the samples, and per stretch where it is, its move kinds, its first and last tool tip and how far
  along the last cut's tool axis it lies). On the statue the trimmed moves are mostly the last retract of a setup
  along the tool axis to the safe height, of which the cell reaches the first 5 mm.
- The rule (`rough_refusal`). A finishing step is refused when any roughing program of its chain has `unreachable`,
  `errors`, `left_out` or `left_out_unknown` set, or has no record. It reads `left_out` whole: trimmed non-cutting
  moves refuse too, because a move's kind is not a proof that the tool meets no stone on it. `left_out_cuts` and
  `trimmed_moves` are a report and change nothing in the rule.
- What the stone model credits. Beside the grid, the model takes the depth of a body point inside the boxes the
  roughing tool's flutes sweep (`statue.SweptBoxes`). The boxes are those of the posted cuts only, per cut: the
  record lists per setup the pieces of its cuts that are posted, by position (`cuts`, "posted"), and a generated
  cut pixel is credited when its centre lies on such a piece at its level (`statue_ops.rough_cover`,
  `rough_credit`, `stock_guard.swept_of`). A left-out, dropped, refused or unreached cut is in no list and is
  credited nothing; a chain with no record, a record without the list, or a setup without an entry is credited
  nothing. The credit does not wait for a clean record; whether the step may post is the rule's question. The grid
  itself is still carved by the chain as generated, which only the rule guards.
- The joined credit (2026-11-29, planner round 11; `stock_guard.CutSolids`, `FreeCubes`, `cuts_of`). The depth of
  a point inside one swept solid is at most the tool radius, under any body radius plus its clearance, so the free
  space is joined. A credited solid is the cutting part of the tool (the full disc from `statue.cutter_full_disc`
  up to the flute length the tool states; none stated, no credit), eroded by the roughing's path tolerance plus the
  record's rounding, swept along one posted piece that lies on a generated level and normal to the setup axis: a
  stadium prism. A posted piece that a dropped run lies on is left out. Two prisms of one setup whose lines are
  closer than two radii add a pair box (in the frame of piece i, piece j on one side with its ends at v = va, vb,
  max <= 2 r: u in the common range, v in [-r, min(va, vb) + r], w in the common range lies in their union; the
  statue's rows are 18 mm apart with a 20 mm tool, so two sweeps overlap by 2 mm only). A cube of a 2.5 mm lattice
  is free when its 8 corners lie in one solid, or when its centre is outside the blank (all three ray parities, and
  near the surface the pseudo-normal sign, agree) and farther than half its diagonal from the blank's surface. The
  bound is the distance to the cubes that are not free, by statement 8, exact up to 120 mm and capped there. It
  holds against all stone, the part included, so the model takes the larger of it and the bound above, where a
  caller needs more. A path tolerance that is not a number, a value that is not a number: no credit.
- The clip to the blank (2026-11-29, planner round 11, model skin; `stock_guard.BlankClip`). All stone lies in the
  blank the roughing starts from (the blank STL as the job states it, else the stock box), so outside it the
  distance to the stone is at least the exact distance to the blank. Where a caller needs more, a point outside the
  blank takes the larger of the bound and that distance. Outside needs the pseudo-normal sign at the closest point
  and the parity of a +z ray to agree, farther than 1e-3 mm from the surface; a blank mesh that is not closed and
  consistently oriented, or has a face of no area, gives no credit. Inside the blank nothing changes, so the fin
  rule of the grid stays binding there. Without it, the grid's balls of radius h about the stone nodes and the
  cubes that straddle the blank face read as stone up to about h outside the blank (the model-only skin).
- Closing the roughing on what it posts (`tools/rough_close.py`). A setup of the chain may name a floor,
  `table,tilt,floor=<file>#<sha256>,stepdown=<mm>`: a height map in the setup frame that the tool tip never goes
  under (`statue.Floor`). The tool raises the floor of a setup, to the level above, at every generated cut pixel that
  was not posted, and at the cuts that hang on a move that was not posted. The chain is generated again and the
  stone of those cuts stays in the stock. The floor's file and hash are part of the setups text, so the chain's
  identity and the record carry them; a missing or changed file is an error. No floor shortens a retract after the
  last posted cut: trimmed moves stay in `left_out`.

What is checked against it (`StockGuard`, wrapped round the step's backend for the ladder, the link-end repair, the
link planner and the moves the expansion adds; the cutter guard wraps it): the tool's rigid bodies as coaxial
cylinders along the tool axis (sampled every half cell, or every quarter radius for a wide body, each sample a ball
covering its slice), and the robot's links (short capsules, 30 mm long, that follow each convex collision mesh's
radius profile along its principal axis: the distance from the axis is convex, so the upper concave envelope of the
vertices' distances bounds every point of the hull; the forearm of the IRB 6700 cell gets radii of 160 to 216 mm, so
the arm check is coarse there). The exact part query (statue.MeshQuery, 12 mm grid) runs only for the tool bodies,
where the coarse bound cannot decide. A body is refused when the bound is under its class clearance against
`stock`. Motions between samples: the tool bodies at <= 1 mm tip travel and <= 0.25 deg axis turn, the arm at <= 4
mm point motion (joint reach bounds), each body grown by half its motion between samples; the
discrete checks keep the same growth (up to 1.5 mm on the tool stack, 2 mm on the arm), so a pose that passes is a
valid end of a motion check (without it the link-end repair of the first trial ran 150 times more checks).

**Per-sample gaps in the result file** (`StockGuard`'s measure, `studio.stock_guard.measure`): for every posted
sample of a statue step with the stone modelled, `gap_stock_mm` (the least gap of a tool body or robot link to the
stone present, the bound the planner keeps), `gap_part_mm` (tool bodies to the finished part, signed mesh distance)
and `gap_table_mm` (tool bodies to the table top), each with `gap_<x>_body` (index into header
`body_gaps.names`), and `gap_need_mm` (the clearance in use for the body of gap_stock). Gaps over 50 mm are inf. A
posted sample with `gap_stock_mm` under its clearance is an error: the program does not post. The post gate is not
relaxed anywhere.

Not done: the stone between two Finish or Detail steps (the cuts already made are not carved); stone thinner than a
roughing cell between two nodes; the controller's own path between two posted waypoints. The voxel resolution costs
clearance near the part (the h term); a finer roughing stock cell narrows it.

## 6. GPU contract (speed programme item SP4)

The batch call is the contract: capsules as a flat float64 (k, 8) array [link, a, b, r], link transforms as
(n, links, 3, 4), the field as a dense float32 grid with origin, cell and box, results as a uint8 mask plus a float64
clearance per pose. A GPU backend must implement `lower_bound` (trilinear on the float32 grid with the same error
terms) and the walk. Its results are checked against the CPU path on the same arrays: never 1 where the CPU gives 0
except where the CPU walk failed by less than the float32 rounding of a node (about 1e-4 mm at 1 m), and its
clearance never above the CPU clearance plus that rounding.

## 7. Switches and counters

The prefilter is on by default (D2, 2026-11-16). `LITHOCAM_COLLISION_FIELD=0`: the old path for every station
(full Tesseract scene on every check, no cache, no certificates), for equivalence runs. One station: station setting
`collision_part {"prefilter": false}` (studio: station form, "Collision check" checkbox; API:
`Session.set_collision_prefilter(False)`; station schema `collision_part.prefilter`). The path that produced a plan
is written to the program header as a comment (`collision check: ...`), to `Expansion.collision`, to the result
file header (`collision`) and to `api.Result.collision`. `collfield.COUNTS`: discrete_proven, discrete_fallback, swept_proven, swept_fallback,
pose_cache_hits, certificates, certified_skips, cert_near_pairs, field_builds, field_build_ms; the C++ counters
(`field_counters`) give poses, proven, capsules and field lookups. python/tools/bench_speed.py prints them.
`LITHOCAM_CERT=0` turns the safe-ball certificates off (every pose of a sequence checked), for equivalence runs.
Certificate counters (bench.json `counters.collfield`): cert_poses (poses that entered a certified sequence),
certified_skips (covered, no check), cert_checked (checked in a certified sequence), certificates (issued), and
`cert_refused.<reason>`: per pose checked without a certificate issued (part_not_proven, near_pair,
pair_no_distance, backoff) and per pose of a batch that could not use certificates (off, no_field, arm_reach,
ext_reach, part_moves_with_arm, part_margin). `collfield.cert_share()` = certified_skips / (certified_skips +
cert_checked + batch refusals).

## 8. Lean-ready statements

1. Half-space bound: for a finite V, unit n and x, `n.x - max_{v in V} n.v <= dist(x, conv V)`.
2. Marking: if every point of S is within h of a marked node and D is the distance to the marked set, then
   `dist(x, S) >= D(x) - h`.
3. Interpolation: for 1-Lipschitz D on R^3 and trilinear weights w_c of x in a cell of side s,
   `D(x) >= sum_c w_c D(g_c) - s sqrt(sum_axes t (1 - t))`.
4. Sphere tracing: if f is 1-Lipschitz, f(x_i) - r - m = c_i > 0 and the balls B(x_i, c_i) cover the segment, then
   `f(y) >= r + m` on the segment, hence the capsule of radius r has clearance >= m.
5. Swept hull: `conv{a0, a1, b0, b1}` lies within `max(|a0 - b0|, |a1 - b1|)/2` of the segment between the
   midpoints.
6. Safe ball: if every point of a rigid body moves by less than delta and its distance to an obstacle was at least
   d > delta, the distance stays above d - delta (Zaragoza Chichell et al. 2024, Prop. 1, generalised).
7. Joint step: for a revolute chain with |p - axis_j| <= R_j for every point p below joint j in every configuration,
   a joint step dq moves every point by at most `sum_j |dq_j| R_j`.
8. Concave interpolation (the joined credit of section 5): for a closed set C, D its distance, a cap c and trilinear
   weights w_k of x over the corners g_k of a cell of side s, `min(D(x), c)^2 >= sum_k w_k min(D(g_k), c)^2 -
   s^2 sum_axes t (1 - t)`, because `min(D^2, c^2) - |x|^2` is the minimum of the affine `|y|^2 - 2 x.y` (y in C)
   and the concave `c^2 - |x|^2`, so concave, and
   `sum_k w_k |g_k|^2 - |x|^2 = s^2 sum_axes t (1 - t)`.

## References

- Bullet Physics, `btPolyhedralConvexShape.cpp` (recalcLocalAabb), `btConvexInternalShape.cpp`,
  `btCollisionMargin.h`, github.com/bulletphysics/bullet3 (read 2026-11-16).
- Tesseract 0.35.0, `collision/bullet/src/bullet_utils.cpp`, `tesseract_compound_collision_algorithm.cpp`,
  `bullet_discrete_bvh_manager.cpp`, github.com/tesseract-robotics/tesseract (read 2026-11-16).
- P. F. Felzenszwalb and D. P. Huttenlocher, Distance transforms of sampled functions, Theory of Computing 8, 2012.
- J. C. Hart, Sphere tracing: a geometric method for the antialiased ray tracing of implicit surfaces, The Visual
  Computer 12, 1996.
- F. Schwarzer, M. Saha and J.-C. Latombe, Adaptive dynamic collision checking for single and multiple articulated
  robots in complex environments, IEEE Transactions on Robotics 21(3), 2005.
- J. Zaragoza Chichell, A. Reckova, M. Bizzarri and M. Barton, Collision-free tool motion planning for 5-axis CNC
  machining with toroidal cutters, preprint, 27 June 2024 (Definition 3, Propositions 1 and 2).

Bibliographic details of Hart, Felzenszwalb and Schwarzer are from memory and were not re-checked online in this
round; the Bullet and Tesseract sources and the Zaragoza Chichell preprint were read.
