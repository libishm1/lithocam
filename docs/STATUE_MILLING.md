# Statue milling on a robot with a turntable

Date: 2026-11-15. Status: implemented (`python/src/lithocam/statue.py`, `python/src/lithocam/studio/statue_ops.py`),
tested on synthetic shapes (`python/tests/test_statue.py`, `python/tests/test_statue_studio.py`) and run in simulation
on one statue (`examples/statue_turntable.py`). Not run on a robot, a controller simulator or stone. No accuracy claim
is made before a measured cut. The plan has no cable limit and the tool body is in uncut stone at 45 samples, so it cannot be milled as it stands.

A full statue has undercuts: under the chin, the arms, the drapery. A turntable and a tilted tool reach most of it.
The steps below go from roughing to fine detail. Each follows a published method, cited by DOI; the implementation is
a simplification of it, stated in each section.

## Frames

Millimetres. The part frame is the work frame with the table at 0 degrees: z up, the table top at z = 0, the table
axis through the origin. A setup is a table angle and a tool tilt. The robot holds the tool tilted from vertical towards
itself; the table turns the part so the side to cut faces the robot. `facing_deg` is the direction from the table axis
to the robot base. The tool axis of a setup in the part frame is `Rz(-table) (sin(tilt) u + cos(tilt) z)`, with
`u` the horizontal unit vector towards the robot.

## 0. Diamond-wire blank first

The block is first cut down by diamond wire to a blank: the side and front silhouettes of the statue, closed by the
wire radius plus 2 mm and offset by a clearance, each cut as one ordered ruled face from the table over the top (the
two-view blank of `examples/bunny_wire_and_mill.py`, planned by the `wire_ruled` step with the turntable). Roughing
then starts from that blank (`statue_rough` parameter `blank`), not from the block. Why: in robotic sculpture
roughing a diamond wire removed stone 1.37 times as fast as a disc saw and 2.30 times as fast as grinding, with 1.47 %
of grinding's dust (Zhang 2024, 10.1093/jcde/qwae094). The ABB IRB 6700 cell carries the same example bow as the
KR120 cell (800 mm wire span, `cells/make_cells.py` WIRE_TOOLS). Only two views are cut; more views would need more
faces and planning time.

Each face is cut with the table turned so the wire points at the robot: the pieces a cut frees lie left and right of
the robot's line of sight, not between the stone and the robot. After each wire face of the stock simulation the
example calls `lithocam.offcut.analyse` and `offcut.fall_zone` on the stock (a separate module; when it is not
installed the summary says the check is pending) and reports the freed pieces.

## 1. Setup planner (`statue.plan_setups`)

Candidates are every table angle (30 degrees apart in the example) times every tilt (0, 30, 50, 70, 90, 105 and 120
degrees; above 90 the tool comes from below). For each candidate a face is accessible when the angle between its
normal and the axis is at most 75 degrees and every part of the tool body clears the part and the table: the flutes
above the ball centre, the shank, the collet nut and the spindle body (`statue.Cutter.stack`, from the spindle preset).
The check is a z-buffer of the part seen along the axis, dilated by each body part's radius and compared at that
part's height. The holder grows with height, so a face in sight can still be out of reach. Setups are then chosen by
greedy set cover of the face area; the uncovered area is reported.

This cover is a planning estimate, computed once before any toolpath with 3+2 fixed axes (12 at most), a 5 mm
z-buffer and the base contact face counted as surface. It is not what the programs cut: the finishing is 5-axis with
an axis per point. The example labels it so in `statue_summary.json` (`setup_plan_label`) and reports the cut as
`coverage_posted` (section 9). On the coarse IRB 6700 run of 2026-11-15 the cover said 48 % uncovered; split by cause
in outputs/2026-11-15/statue_uncovered_split/REPORT.txt, 18.7 points of it were artefacts of the estimate.

Follows: a small set of directions covers a sculpture (Vergeest 1999, 10.1007/978-0-387-35392-0_26); accessibility
cones (Dhaliwal 2003, 10.1115/1.1606475); setup from the machinable space of a table and a tool cone (Isnaini 2014,
10.1016/j.procir.2014.03.008); setup choice as an optimisation over workpiece placement (Liao 2021,
10.1109/tmech.2021.3068599). Simplification: a discrete candidate set and a greedy cover, no stiffness term.

## 2. Roughing in any setup frame (`statue.rough_setup`, step `statue_rough`)

Z-level roughing in the setup's own frame (z' along the tool axis) on the leftover voxel stock (`SdfStock`), carved in
place after each setup, so a later setup only cuts what the earlier ones left. The flat-bottomed tool (a bull nose is
treated as flat, which is conservative) stands where the z-buffer of the part and the table, dilated by the tool
radius plus the allowance, lies at or below the level: the undercut of that setup stays for another setup. Passes are
rows `stepover` apart; links stay at the level when the straight move is gouge free, else they rise just above the
part, the standing stock and the holder's need along the link. Every cut sample of the bottom disc and the side is
checked against the part mesh with the exact point-to-triangle distance (`gouge_mm`, `min_clearance_mm`).

Follows: indexed roughing leaves stairs that later setups and finishing remove (Lefebvre 2005,
10.1080/16864360.2005.10738359); multi-axis roughing levels (Chen 2017, 10.1016/j.cja.2017.07.004; Cai 2025,
10.1016/j.cad.2025.104028). Simplification: planar levels per setup, no morphed levels.

## 3. Shank and holder against the stock being cut

Per level, the collet nut and the spindle body must clear the part and the stock still standing (the stock top after
the levels above); the shank must clear them above the flutes. A wanted position that fails is refused (left for
another setup) and its area reported; the step also reports the shortest stickout that would cut every wanted position
(`safe_stickout_mm`). Finishing reports the same quantity from `statue.holder_need`: the shortest stickout at which
every holder part, at its offset above the collet face, keeps its radius from the part along its length.

Follows: collision-free tool orientations against the holder (Wang 2020, 10.1016/j.cja.2020.05.032); a longer overhang
lowers rigidity, so the shortest safe stickout is the one to use (Ji 2024, 10.1038/s41598-024-76165-8).

## 4. 5-axis ball finishing on the mesh (`statue.finish_passes`, step `statue_finish5`)

Not a height field. Contact points come from iso-planar slices of the mesh: horizontal planes on faces steeper than 45
degrees (contours round the table axis), vertical planes on the shallower faces, overlapping by 5 degrees. The ball
centre starts at the contact plus the radius along the normal and is pushed off the mesh with the exact distance until
no triangle is nearer than the radius (in a concave corner it settles against both sides); a centre that cannot be
freed is not cut. The axis is the normal leaned towards +z, or the nearest candidate on cones about it that keeps the
body clear (an accessibility cone per point), within 75 degrees of the normal and 110 degrees of vertical. Along each
pass the axes are smoothed (moving average) and rate limited (degrees per mm); where the smoothed axis would collide
the raw clear one is kept, and a turn far above the limit splits the pass. Points with no clear axis are dropped and
counted. Links leave along the axis to a safe cylinder about the table axis and go round it.

**Stepover from a cusp target** (parameter `scallop`, mm; the example sets 1 mm). The slices are not a fixed
`stepover` apart. The surface stepover of the ball comes from the scallop formula, `s = 2 sqrt(h (2R - h))` on a flat
face (7.75 mm for R = 8 mm and h = 1 mm), in the exact two-circle form of `studio.ops.local_stepover` (Vickers and
Quan 1989, `statue.scallop_stepover`). Two planes `d` apart cross a plane face of normal `n` `d / sqrt(1 - (n.e)^2)`
apart on the surface (`e` the plane normal), so each face allows a plane spacing of `s sqrt(1 - (n.e)^2)`
(`statue.face_plane_spacing`). Each family's planes are then placed by `statue.plane_levels`: the next plane is the
farthest one whose strip holds no face that allows less, the strip rule of `ops.adaptive_raster_paths`. This holds for
the contours on steep faces and the vertical slices on shallow faces alike (the steep and shallow split, 45 degrees
with 5 degrees of overlap), so no strip is left between passes on a plane face; on the coarse run of 2026-11-15 the
24 mm stepover, wider than the 16 mm ball, left 7,400 cm2 of strips untouched. Within a family the slope factor runs
from 0.64 to 1, so the planes are 5.0 to 7.75 mm apart for the 1 mm target. Limits: the flat formula is used by
default; on convex faces the cusp is larger than the target (`curvature_aware` uses the normal curvature across the
passes from `statue.curvature`, noisy on a scan); a tapered ball uses its tip radius, so its target must be below it.

The table angle is a variable. With the table as a coordinated axis (E1, ABB and KUKA) each move carries the angle
that turns its tool axis towards the robot (held while the axis is near vertical), unwrapped, smoothed, rate limited
and shifted by whole turns to stay inside the E1 limits; contours alternate direction so the table swings back and
forth. Where the rate-limited table falls more than 45 degrees behind, the pass is cut and the next piece starts facing
again. A link that turns the table more than 60 degrees, or is blocked, holds the tool still in the cell while the
table turns. With
an indexed table (UR10e) each point goes to the nearest table index (sectors of 45 degrees in the example) and the
program has one setup step and one finishing step per index.

Follows: tool orientation planning in multi-axis machining (Liang 2020, 10.1080/00207543.2020.1786187); smoothing of
the tool axis inside the feasible region (Wu 2024, 10.1109/tmech.2024.3510852); curvature-adapted finishing (Barton
2021, 10.1145/3450626.3459837) for the choice of a stepover per tool. Simplification: a discrete cone search and a
moving average with a rate limit instead of a convex corridor and B-splines.
In the terms of the review of Lasemi, Xue and Gu (2010, 10.1016/j.cad.2010.04.002): iso-planar paths on a
polyhedral model, a steep and shallow split by the face normal (an isophote partition with two regions), a
sampled orientation space per point, and orientation smoothing in the part frame. Not done here, from the same
review: curvature-matched flat or fillet cutters, iso-scallop passes offset along the surface, orientation
smoothing in machine coordinates, automatic choice of the tool sequence.

## 5. The tool ladder: rest and pencil where the balls before left stone (step `statue_rest`, `previous`)

Each tool after the finishing ball works only where the tools before it left stone. The step's `previous` parameter
lists the earlier finishing-type steps (kind, tool geometry, parameters). Their passes are generated again (cached)
and their ball centres densified to a quarter radius; per face the stone left above it along the normal is the depth
to the first ball the normal enters (`statue.envelope_gap`, metric "normal"; between two passes `s` apart on a flat
face that is the cusp `R - sqrt(R^2 - (s/2)^2)`). Faces with more than `leftover_tol` (the example: 1 mm), grown by
two rings, are the region; inside it the tool slices with its own cusp target and runs pencil passes along the valley
lines. The step reports the area left before and after it in its region (`left_before_cm2`, `left_after_cm2`). The
example's ladder runs over the whole statue (no height limit; the coarse run's rest step ran only above 880 mm, so
4,970 of the 4,990 cm2 too narrow for the 16 mm ball were never worked): IRB 6700 B16 finish, B12 on the extension
holder (section 7), the 6 mm ball B6W on the slim ERM 11 extension (section 7, option ball6), then the long tapered
ball TB2L; UR10e B6 finish, then TB1L. Trace (section 6) runs over the whole statue, on the valleys still left after
the ladder. Limits: the leftover comes from the generated passes, so a cut the planner later drops (reach,
collisions) still counts as cut; the posted coverage (section 9) is the check. The tools are example sizes except
B6W (a reseller page for the Nicolai Diamant 6 mm electroplated round head, section 7).

**Sub-region mode** (example `--region-z Z --region-box x0,y0,z0,x1,y1,z1`, IRB 6700 only). Finish, rest and detail
run only on the faces above Z and inside the box (one step per region, the step parameter `region`); WireBlank and
Rough stay in the station but are not solved. Finish and Detail are expanded once with collision checks, posted and
saved as result files (`studio.result`, replay without planning); coverage is measured from the posted programs on
the region's faces (`statue.coverage_from_program(..., face_mask=...)`); the stock simulation starts from the planned
rough stock (the roughing chain of the Rough steps from the wire blank, no robot solve; cached as
`statue_<robot>_rough_stock.npz`, `--rough-stock` loads one). It is a fast check loop, not a production program.

Without `previous` the old rule applies: a concave-radius map selects where the small tool goes: per vertex the smallest concave radius from the normal change
along each edge, `k_e = (n_j - n_i).(p_j - p_i) / |p_j - p_i|^2`. Faces with a vertex below the previous ball's radius
(eyes, nostrils, mouth, hair, the creases of the hand) are finished again with the tapered ball, with the same slicing,
push-out and axis search; pencil passes run along the valley lines (section 6) with the ball touching both sides.
The taper's cone is part of the body that must clear the part.

Follows: pencil-cut planning (Zhu 2004, 10.1016/j.cad.2004.01.013; Ren 2004, 10.1016/j.cad.2004.10.003); taper ball
geometry (Kountanya 2014, 10.1016/j.cirp.2014.03.082). Tapered balls are stiffer than straight balls of the same tip
(the review's industry source I13, not verified here).

## 6. Feature tracing with a V tool (`statue.feature_lines`, `statue.trace_passes`, step `statue_trace`)

Ridges and valleys are curvature extrema across the line (Ohtake 2004, 10.1145/1015706.1015768). Principal curvatures
come from a least-squares shape operator of the normal changes over each vertex's edges; a valley vertex has its
smallest curvature below the threshold and no neighbour across the line with a more negative one (non-maximum
suppression instead of the paper's extremality zero crossings); marked vertices are chained along edges that run with
the line. The V tool's tip goes on the valley line with its axis along the smoothed normal (the valley's bisector),
moved inside the clear cone when the holder needs it, and is lifted along its axis until its flanks clear the valley's
flanks (`statue.cone_lift`, exact signed distance). Where the valley is wider than the cone the tip reaches the bottom;
where it is narrower the depth follows from the cone angle: for a V groove of width `w` and half-opening `b`, a cone of
half-angle `a > b` stops `D - (w/2) / tan(a)` above the bottom, `D = (w/2) / tan(b)` (a test checks this). The step
reports the valley opening measured from the flank normals and the depth the V tool reaches below the fillet the
finishing ball left, `R (1 / sin(b) - 1) - lift`. Ridges are found and counted, not cut: a V tool along a ridge would
cut a groove into it.

Follows: 5-axis engraving (Fan 2019, 10.1080/21681015.2019.1701108); robotic stone carving with adaptive tools
(Shaked 2021, 10.1016/j.autcon.2021.103809).

## Robot solve of the statue steps

Statue moves carry their table angle (`{"e1": deg}`). `studio.program.expand` hands such moves to
`statue_ops.solve_e1_moves`: each move is turned into the frame of the table at the setup's angle, so the arm pose is
the one the part needs at that table angle. With a collision backend the ladder carries the table angle per rung, so
the collision checks turn the part with it. Without one a bounded damped-least-squares search runs: the spin of the
move before and its two neighbours, from the previous joints; a solution must stay within 20 degrees per joint, take
the nearest wind of each joint, and keep the joint path between two samples on the straight line (3 mm plus 2 % of the step), since links
post as linear moves. Moves are solved chain by chain (a link and the pass it leads to): when a chain cannot be
followed from the present joints, its first unsolved move is tried with every spin from the present joints and from
seeded restarts, and the start that carries furthest is kept; a start that is a reconfiguration is counted as not
reachable and is taken only if the joint move keeps the tool above the table. The table angle is posted per move
only with the table driven as E1.

## One arm configuration per step, the table doing the turning (`studio.posture`, 2026-11-23)

Until 2026-11-23 the ladder solved the samples of a step one after the other and, where its path broke, took the
node nearest the joints before. Two neighbouring passes could so end in different arm configurations: the wrist
centre in front of joint 1 or behind it, with the other elbow branch. The link between them turned joint 1 by about
180 degrees while the tool tips were millimetres apart. Such plans passed every collision check. The owner rejected
them after a visual check: large moves between neighbouring cuts look wrong for milling.

Station `link_planning.arm_configuration` (the step parameter of the same name overrides it):

- **`one` (default).** One arm configuration per step, chosen from a view of the whole step. A configuration is the
  class of a closed-form IK branch: the side of joint 1 the wrist centre is on and the elbow branch. The wrist branch
  (the sign of joint 5) is free. The main configuration is the one that reaches the most cut samples of the step by
  IK and joint limits (ties: the configuration the step starts in). The ladder solves the whole step in it alone.
  The turntable and the spin about the tool axis do the turning. A pass the main configuration does not cut
  completely is solved again in the same configuration with the table turned by a constant offset over the pass (10,
  20, 30 or 45 degrees, both signs, on the existing E1 axis inside the step's `e1_min`, `e1_max`). Each offset first
  gets an upper bound from the IK alone, and the ladder runs on the offsets in the order of that bound until none
  left can do better; the offset that cuts the most, then the smallest, is kept.
- **Regions (the escalation).** For a pass still not cut completely, the other configurations whose IK bound could
  cut more of it are solved too. When one cuts at least `min_gain_samples` more cut samples of a pass (default 1),
  the passes it wins form a second region. The regions are cut one after the other, each in its passes' order, and
  the links between passes whose order changed are made again by the step's link generator. Between two regions
  the arm makes one **repositioning move**: the link from the last retract of one region to the first approach of
  the next, planned and verified by `lithocam.linkplan` like every other link. It is named in the step's messages
  and report (`posture_repositioning_moves`). Inside a region the configuration never changes between neighbouring
  cuts; the repair ladder's "config" rung then only offers the other wrist branch.
- **`single`.** One configuration and no regions, whatever it leaves out. For measurement.
- **`wrist`** (a key of the dict form, e.g. `{"mode": "one", "wrist": "fixed"}`): `free` (default) lets the wrist
  branch differ between passes; `fixed` keeps one closed-form branch code through the step, so the wrist never
  flips between passes (the repair ladder keeps it too).
- **`free`.** The ladder's own choice per sample (the behaviour until 2026-11-23). Kept for comparison and tests.

Before each ladder run on a pass with a table offset or in another configuration, the cut samples the main
configuration leaves out are checked for a collision-free node of that try (the ladder's own collision check). A try
that cannot beat the best so far is skipped, so the result is the one of trying them all, with fewer ladder runs.
Inside a region of another configuration the passes are cut in the order of their joint 1 angle, and the region is
split where joint 1 jumps more than `region_j1_gap_deg` (90 degrees, a preference); each split is a named
repositioning move.

**A refused link.** When the link planner refuses a link of a posture plan, the step is planned again: first without
regions (the main configuration alone), then also with the wrist branch fixed. The refusal of a replaced plan is not
kept; the last plan's own refusals are errors, and nothing is posted. A plan without a refused link is never planned
again. The step's messages name each such replan. On the statue example (2026-11-23) one fold step needed both: its
regions plan and its one-configuration plan each had a link that flipped the wrist next to the stone.

The offsets, `min_gain_samples` and `region_j1_gap_deg` are planning preferences, not physical constants. No check, clearance or
tolerance changed: the ladder's 10 degree joint step, the collision cell (robot, spindle, tool, part, table, wire),
`split_unfollowed`, the link-end repair, the cutter guard, the link planner's verification and the post gate run as
before on the sequence this module returns. The arm configuration needs the closed-form IK (`studio.analytic_ik`);
without it, and for an indexed table, the ladder's own choice stands.

Papers read for the project that keep one posture through an operation: a prescribed inverse-kinematics
configuration kept through the whole task, with one redundancy angle per surface region (Mathematics 14, 3940,
2026, doi 10.3390/math14213940); a switch between neighbouring waypoints forbidden (Malhan et al., IEEE Transactions
on Automation Science and Engineering, doi 10.1109/TASE.2022.3144673).

**Wrist turn limit** (`link_planning.wrist_turn_limit`, the step parameter of the same name, or the cell's entry in
`studio.program.WRIST_TURN_LIMITS`). The water hose and the cables are fixed along the arm. Twist at the wrist (axes
4 and 6) is what tangles them; the turntable carries none of them. The setting is a dict: `axis4_deg` and
`axis6_deg` (degrees each way from a neutral angle), `neutral4_deg` and `neutral6_deg` (default 0), an optional
`axis5_deg` range `[low, high]` and an optional combined limit `axis46_sum_deg`: |(q4 - neutral4) + (q6 -
neutral6)| at most this.

Since 2026-11-24 the cell's **cable allowance** (`Station.cable_allowance`, `studio.cell_limits`) feeds this limit
on every step of a six-axis arm. Owner's ruling of 2026-11-24: with no cable data entered, nothing is posted.
Posting needs (a) a limit the user measured on the cell, the first choice (`"wrist": {"measured_deg": v, "date":
"YYYY-MM-DD"}`, or a table against axis 5, `"wrist": {"by_axis5": [[axis 5 deg, limit deg], ...], "date": ...}`,
linear between rows and refused outside them; per-axis `axis4`, `axis6`, `axis46_sum` measured limits also count;
jog slowly and watch the clamp nearest the spindle), or (b) the five tape measurements of the dressing (`"geometry":
{"free_length_m": L, "clamp_distance_m": D0, "forearm_radius_m": R, "pack_radius_m": r, "bend_height_m": h}`,
optionally `torsion_deg_per_m` and `outside_bend_sign`, the sign of axis 5 that puts the pack on the outside of the
bend) through the rule of the cable study of 2026-11-24 (its "Axis 5 follow-up"), evaluated at every sample with its
own axis 5 bend b:

    allowed max(|j4|, |j6|, |j4 + j6|) = 0.75 x min(rating x L, (180/pi) x (L - D0 - h x b+) / (R + r))

with b+ the bend (radians) when the pack is on the outside, 0 when the bend is toward the pack, and a bend toward the
pack beyond 55 deg refused. With no sign stated, both senses count as toward the pack. The 0.75
(`AXIS5_SAFETY_FACTOR`) and the 55 deg (`AXIS5_INSIDE_CAP_DEG`) come from the study's simulation sweep, not from
geometry or a source; the report prints them. Without a rating the vendor figure `VENDOR_TORSION_DEG_PER_M` (180
deg/m) is used and flagged. The rule is conservative: at a 90 deg bend it often allows nothing (the study's examples:
16 deg at L 1.5 m, 0 deg at L 1.0 m), so the report gives the cut samples the check left out and their axis 5 range.
The result names the source of the allowance in use: measured limit, derived from geometry, or simulation
placeholder. A turntable needs its own entry: a measured limit, or the user's statement that no cable turns with it
(`"table": {"no_cable": true, "turned_by": "operator" | "continuous axis"}`).

With no data the program is still planned and simulated, with `SIMULATION_PLACEHOLDER_DEG` on axis 4, axis 6 and
their sum, flagged `cable_not_entered`; with no table entry, `table_turn_not_checked`. Both are red warnings in the
messages, the result file (`cell_warnings`) and the interface (texts in `studio.cell_limits.WARNINGS`), and the Post
gate refuses with the list of what to enter (`cell_limits.post_refusal`). A plan made with the placeholder is
refused even when data are entered later (generate it again). The cable study found a flat 180 deg too much in 118
of 244 straight-wrist cases: the placeholder is not an allowance.

A posted sample beyond the allowance in use is refused like any wrist limit sample (below); a table sample beyond a
table allowance is an error of the program. A limit measured on axis 4, axis 6 or |axis 4 + axis 6| is checked at
every posted sample too. Each of these is the typed issue `CABLE_ALLOWANCE`, and the Post gate refuses it.

Known gap (2026-11-28): the disc saw steps (`disc_cut`, `disc_comb`) are not planned inside the wrist window; their
cable allowance is only checked at the Post gate (`CABLE_ALLOWANCE`). A disc plan whose wrist turns past the
allowance is therefore refused, not replanned. On the robot data of integrate 0074aea the disc saw example
(`skills/lithocam-operations/examples/ops_disc_saw.py`) stays inside its EXAMPLE limit of 270 deg; on the earlier
data it did not (axis 6 to -341 deg, 991 samples over). When it is refused the example prints `NOT POSTED` with the
reason.

Planner order when a pass would go beyond the allowance: the table turns first (posture offsets), then the other
arm configurations (posture), then the step is planned once more with one wrist branch (`"wrist": "fixed"`), kept
when it leaves fewer cut samples out with no refused link (station `link_planning.cable_wrist_fixed`, default on);
then a named unwind; what is still out of reach is left out and reported with the limit named. An unwind ends at a
wind inside the window, so within the allowance of neutral; each program's cable report gives the end angles.

**Cable report** (`studio.cell_limits.cable_report`, result header `cable`, messages "cable: ..."): per program the
peak turn from neutral and the range of axis 4, axis 5, axis 6, their sum and the table, each with its sample; the
wrist rule's allowance over the posted samples (lowest, highest), the samples over it and the least margin with its
axis 5; the largest axis 5 bend while the wrist uses over half its allowance; the cut samples the cable check left
out and the axis 5 range of their solutions; and every named move (a link between two cut runs that unwinds the wrist over half a turn, or turns joint
1 over 90 deg) with the absolute angles of axes 4, 5, 6 and the table before and after and the end's distance from
neutral.

The statue example (`examples/statue_turntable.py`, `EXAMPLE_CABLE`) carries EXAMPLE cable data so it can post: L
1.4 m and r 43 mm (the dress pack of Hermansson et al. 2016, as example sizes), D0 0.9 m, R 100 mm and h 153 mm
(round example values), 150.2 deg at a straight wrist, no outside sign stated; the table declared to carry no cable.
It is not a measurement of any real cell.

The 270 deg value below is one paper's example for another robot and dress pack. It is never a default.


Example robot data checked (2026-11-24): the IRB 6700 cell (`cells/irb6700.urdf`) has axis 4 +/-300, axis 5 +/-130
and axis 6 +/-360 deg. The maker's data sheet (ABB, IRB 6700 data sheet, library.e.abb.com, read 2026-11-24) gives
the same for the standard variant, and axis 5 +/-120 and axis 6 +/-220 deg with the LeanID option. No value changed.

The combined limit is the joint restriction of Carlson, Kressin, Hermansson, Bohlin, Sundbäck and Hansson (2016),
"Robot Station Optimization for Minimizing Dress Pack Problems", Procedia CIRP 44, 389-394, doi
10.1016/j.procir.2016.01.022. In their station the dress pack twisted round the arm when joints 4 and 6 turned in a
certain combined way, and they kept |j4 + j6| at most 270 degrees. That value is theirs, for their robot and their
dress pack. It is cell-specific and is not a default here.

With a limit set:

- The step is planned with copies of the robot, its closed-form IK and a view of the collision cell that carry the
  limit as joint limits of axes 4, 5 and 6, and the combined limit as a further limit (`studio.posture.wrist_scope`).
  The shared robot, IK and cell are never changed, so a failure inside a step cannot leave the limit in place. The
  ladder, the re-entries after a split, the link-end repair, the repair ladder and the link planner all keep the
  wrist inside it.
- The turntable comes first. When the main configuration cannot follow a pass inside the limit, or enters it with an
  unwind, the pass is solved again with the table turned (the offsets above) before an unwind is accepted.
- Where the wrist would still have to turn further, the ladder's path breaks; inside a cut the pass is split there.
  The link that follows turns the wrist back at a retract: an **unwind wrist** move, planned and verified like every
  link, named in the step's messages ("unwind wrist N") and counted in the step's report (`wrist_unwind_moves`). An
  unwind is a link between two cut runs whose net turn of axis 4, axis 6 or their sum is over half a turn with the
  wrist branch kept (a reporting definition: the spin about an axisymmetric tool never needs more). The same count
  is reported without a limit, where the robot's own joint limits force the unwinds.
- A cut sample with no solution inside the limit but one inside the robot's joint limits is left out and reported
  as out of reach, with the limit named (`wrist_out_of_reach_samples`). The limit is never relaxed.
- Afterwards every posted joint sample of the step is checked against the limit. A sample outside it is an error,
  and the program is not posted.

The collision cell, the cutter guard and the post gate do not change with the limit.

**Swing measure.** For every link (the non-cut samples between two cut runs) the configuration at its two ends, the
largest change of each joint and the excursion of joint 1 inside it are read from the posted joints. A large swing is
a link whose ends differ in shoulder or elbow, or whose joint 1 turns more than 90 degrees. The threshold is a
reporting threshold read from the data: on the head and fold plans of 2026-11-22 no link turned joint 1 between 58
and 120 degrees (8,129 links below 58, 297 above 120), and every link above 120 also changed shoulder and elbow.

## Reach, links and the machinable part

- **Facing offset.** The table turns each tool axis `facing_offset` degrees off the robot direction (50 in the
  example). Aimed straight at the robot, a near-horizontal axis lines the forearm up with the tool and puts the wrist
  at its singularity, where damped least squares stalls. On one IRB 6700 finishing band (1200 samples) the share of
  unreachable samples fell from 17 % at 0 degrees to 4 % at 25, 1.5 % at 40 and 0.9 % at 55; on the UR10e indexed
  finishing from 6.2 % to 3.2 % at 50. Roughing setups take the same offset on their table angle.
- **Links.** Retracts, approaches and lifted links back away along the tool axis, or along its horizontal part when
  the axis points down, and no link point goes below the table top. In the example the wire faces are separate
  steps with the robot home between them; a joint move from home into a face that would take the wire or the bow
  under the table is planned by the link planner. Each face starts and ends with six lead rulings rising to 180 mm
  above its first and last ruling (with the bow rolled down the UR10e flange sits up to about 150 mm under the
  wire). The finishing bands are separate steps with the robot home between them: the joint moves between them
  otherwise swung the bow or the spindle through the table.
- **Machinable part** (`statue.machinable`, example `--machinable [R]`). A morphological closing of the voxel model
  of the part by R (default the rest tool radius) fills tunnels and folds narrower than 2 R; the filled voxels are
  meshed, smoothed and united with the scan, which keeps its triangles elsewhere. The programs are planned on it and
  the leftover is reported against both parts.
- The finishing report holds one entry per height band or table index.
- **Cuts the arm cannot follow** (`statue_ops.solve_e1_cl`, `split_unfollowed`). A cut sample out of reach used to
  hold the joints while the table kept turning, so the held tool swept through the stone (the deep gouges of the
  first IRB 6700 coarse run), and the next reached sample was a joint jump. Now such a pass is split: a retract along
  the tool axis after the last cut that follows, the unfollowed cuts left out and counted (`reach_dropped_points`,
  `reach_dropped_mm`), and an approach, entry and plunge at the next cut that is reached. The motion between them is
  marked for the link planner (`lithocam.linkplan`), so it is planned, never posted as a jump. A cut sample reached
  only by a joint step over 10 degrees counts as not followed, as `studio.program` marks it; before a pass is split
  there, the straight cut between the two samples is sampled finer (up to 16 pieces) and kept when every piece
  follows under the limit (`reach_subdivided`).
- **The cutter on the links** (`statue_ops.CutterGuard`, `fix_link_ends`; 2026-11-16). One body, one check. The
  cutting part (ball and flutes, as spheres of the cutting radius every 2 mm up the axis) is checked by the guard
  against the exact part mesh on every link sample and replanned link, 0.3 mm tolerance; the collision cell allows it
  to touch the part, so only the guard sees it there. The rigid bodies (shank above the flutes, extension holder,
  collet nut, spindle) are the cell's when it holds the mounted tool's cutter bodies (`CellBackend.set_cutter`,
  docs/COLLISION.md); only when it does not (a tool without flute length or shank data) does the guard check them on
  the step's voxel field, and the step's messages say which. Before a link is planned, its two ends (the first sample
  after a cut, on the retract, and the entry above the next cut) are checked: reached, within 10 degrees of their
  cut's joints, the cutter and the cell clear at the end and on the straight move from the cut. A bad end is solved
  again from the cut's joints, the retract lifted along the tool axis (1 to 6 times its distance, 5 to 90 mm), the
  entry put 2, 4 or 8 mm above the cut; the span is then planned again between the new ends. An end nothing frees is
  left; its link is refused (an error), never posted. Counts per step: `link_ends` in the finishing report.
- **Lead-out of a V-tool trace cut** (`statue_ops.lead_outs`; 2026-11-21). A trace cut can end with the V tip in the
  part (on the head and fold, 10 pass ends 0.1 to 0.7 mm inside): the guard refuses the cut pose itself, so every
  retract from it failed at its first sample, whatever its direction. Such a cut now leaves along its tool axis at
  feed to the first of 0.25, 0.5, 1, 1.5, 2, 3, 4 or 6 mm where the guard passes; a cone moved up its own axis stays
  inside the cone it left, so the lead-out cuts no stone the cut pose did not. The link starts there. The guard and
  its 0.3 mm tolerance are unchanged. An end counts when the guard refuses it at the cut or 0.1 mm deeper (a tip on
  the surface flips the guard's inside rule on micrometres, and the planned pose differs from the generated one by
  that much); the lead-out end must pass with the same 0.1 mm. The same lead-out is added where a pass is split after
  the last cut the arm follows (`split_unfollowed`, `reach_lead_outs`). Counts: `lead_outs`, `lead_out_mm_max`,
  `lead_outs_not_found` in the report.
- **Gouge check and lift of V-tool cuts** (`statue_ops.trace_gouge_lift`, `posted_cone_check`; 2026-11-21). Nothing
  checked a V-tool cut against the part: `cone_lift` keeps eleven rings of the flank within 0.02 mm and lets the tip
  touch, and the posted chord check covers balls. Now every trace cut sample is given to the link guard (the same
  guard, the same 0.3 mm). A sample it refuses rises along its own tool axis to the smallest lift that passes at the
  lift and 0.1 mm deeper (a ladder to the flute length, then bisection to 0.01 mm); the middle of each straight move
  between two samples must pass too, else both ends rise in 0.05 mm steps; a sample with no passing lift is dropped
  and its pass split. The trace cuts shallower there; nothing is loosened. Step parameter `gouge_lift` (default
  on). The posted V cuts are checked again after simplification and splits; a refused sample is a `CUT_GOUGE`
  error and the program is not posted. On the head and fold (277 trace cut samples): the guard refused 83, 111
  were lifted (margin and middles included), the largest lift 1.81 mm, the median lift 0.34 mm (head) and 0.46 mm
  (fold), the mean engraving depth lost 0.14 mm and 0.26 mm of a mean 1.48 and 1.46 mm below the ball finish; 0
  refused after. Report keys: `gouge_checked`, `gouge_over_tol`, `gouge_lifted`, `gouge_lift_max_mm`,
  `gouge_lift_median_mm`, `gouge_depth_lost_mean_mm`, `gouge_dropped`, `gouge_splits`, `posted_cone`.
- **The guard's inside rule** (`CutterGuard.INSIDE_RULE`, "depth"; 2026-11-21). Until then a chain centre the mesh
  confirmed inside the stone refused its pose whatever its depth, so a V tip 0.05 mm under the surface was refused
  although its penetration (tip radius plus depth) is under the tolerance. Now such a centre gets its exact depth,
  and the penetration there is the depth plus the tool's radius at that height, against the same 0.3 mm. A pose
  with a centre whose radius plus depth is over the tolerance is refused at once (every ball: its radius alone is
  over it). Otherwise the pose is measured on a chain at 0.02 mm up to 0.5 mm above its highest inside centre: the
  depth along the axis is 1-Lipschitz, so the bound between two centres exceeds radius plus depth by at most
  h / 2 + h tan(half angle) (0.015 mm for the 30 degree V tool). A centre with no surface within two field cells
  stays refused. Inside is decided by the mesh sign of every centre whose closest point is known, not only of the
  centres in an occupied voxel of the 4 mm field: a point up to about a cell under the surface can sit in a free
  voxel, and the old rule read it as outside at its distance. So the new rule also refuses poses the old one
  passed. "strict" keeps the old rule for comparison.
  The side is the exact one (`statue_ops.guard_side`, 2026-11-22): the angle-weighted pseudo-normal of the closest
  face, edge or vertex (Baerentzen and Aanaes 2005). The first version of the rule took the sign from vertex
  normals interpolated over the closest face (`MeshQuery.signed`), which beside sharp folds calls points 1 to 3 mm
  outside the stone inside: on the head and fold it refused 16 tapered-ball cut poses and, with them, 5 links
  (the tapered ball's refused links went from 4 to 9); none of the 219 chain centres it read as inside is inside
  by ray parity. With the exact side the depth rule refuses none of the 19,462 cut samples of that step.
- **The guard's mesh query, compiled** (`bindings/meshquery_nanobind.cpp`, module `_lithocam_meshquery`, optional;
  2026-11-21). The guard spent 77 % of tier 3 in `statue.MeshQuery.closest` (numpy). The compiled query reads the
  same candidate triangles (the grid cells MeshQuery reads, found with an AABB tree), follows
  `statue._closest_on_tris` operation by operation and breaks ties to the lowest face. Only the guard calls it;
  every other caller keeps the numpy query. Without the module, or with `LITHOCAM_GUARD_NATIVE=0`, the guard uses
  numpy. Build: `cmake -S bindings -B build_py -DLITHOCAM_MESHQUERY=ON`, target `_lithocam_meshquery`; Python finds
  it in `LITHOCAM_MESHQUERY_CORE`, `LITHOCAM_CORE` or the repo's `build_py`. Measured on the example statue: 80,000
  points at four radii, distance, point, face and weights bitwise equal to numpy (numpy 2.5.4, x86-64; another
  numpy may sum three products in another order, which changes a value by one rounding) and 18 to 117 times faster
  on one thread. One Finish band planned in one process, serial: tier 3 918 s with numpy, 209 s compiled; link
  planning 993 s and 254 s; the guard check the expansion runs after planning 153 s and 12 s; the plans bitwise
  equal. Every pose the guard checked in that band (3,970,178 poses in 198,787 batches, recorded) was replayed
  through both queries: 0 verdicts differ.
- **Reference mesh** (step parameter `reference`, `statue_ops._check_model`; 2026-11-21). A statue is planned on a
  decimated mesh, and the decimated mesh is not the part. On the example statue (150,000 scan triangles, planning
  mesh of the head and fold station 199,894 triangles after decimation at 0.6 mm and the machinable closing) 5.6 %
  of the scan's vertices lie more than 0.3 mm outside the planning mesh (the planning mesh is inside the part there:
  cutting to it gouges), 15 % more than 0.05 mm, the 99th percentile 0.54 mm; scan vertices lie up to 1.153 mm inside
  the planning mesh (stone left). The side was checked with a second method (ray parity): 5,997 of 6,000 sampled
  vertices agree. With `reference` (the path of an STL of the part as scanned, same frame, mm; `${LITHOCAM_DATA}`
  allowed) the verdicts are for the scan: the cutter guard of the links, lead-outs and the V-tool gouge lift, the
  posted chord check, and the leftover areas a rest step reports (`left_before_cm2`, `left_after_cm2`, with the
  planning-mesh values kept as `plan_left_*`). The passes, their axes and the rest region stay on the planning mesh.
  Without the parameter nothing changes. The example writes the scan beside the station and names it in the
  finishing, rest and trace steps (`--check-on planning` restores the old reading). Measured on the head and fold
  Finish program (ball D16, 8 workers, 2026-11-21): against the planning mesh 2 of 27,539 posted cut moves enter the
  part by more than the 0.05 mm chord tolerance (deepest 0.074 mm) and 3 links are refused; against the scan 4,945
  of the same 27,539 moves do (18 %; deepest 0.746 mm, 99th percentile 0.39 and 0.40 mm on the two bands) and 22
  links are refused (their retract starts with the ball in the scan). Planning took 847 s against 834 s; the
  reference model builds in 13 s. A program planned on this decimated mesh is not postable against the scan. The
  leftover areas are read at face centres: the scan's median edge is 5.3 mm, the planning mesh's 2.7 mm.
- **One-sided planning mesh** (`statue.main_body`; example `--plan-mesh one-sided`, the default; 2026-11-22). The
  planning mesh must never lie inside the scan. Two ways were measured on the example statue. Pushing the
  decimated mesh outward (vertices moved along their normals, then towards the closest scan point, 60 rounds) did
  not converge in narrow folds: 273 samples stayed up to 1.4 mm inside and 1,021 faces turned over; it is not in
  the code. Not decimating at all does: the scan has 150,000 triangles, the decimation at 0.6 mm leaves 103,676,
  and after the machinable closing the planning mesh has 199,894 with the decimation and 193,484 without. So the
  one-sided planning mesh is the scan itself with the closing (which only adds material and keeps the scan's
  triangles elsewhere) and without the loose pieces the closing leaves: about 2,400 fill pieces that do not
  reach the part, under 4 cm3 together, most of them floating in grooves; `main_body` keeps the largest body.
  Measured against the scan (`meshsimplify.measure`, 3.8 million samples per direction, sampled maximum):
  inside 0.0001 mm (the float32 of the union), outside at most 3.09 mm (the closing's fill, radius 3 mm; the
  root mean square 0.085 mm), where the decimated mesh was 1.29 mm inside. Head and fold with the scan as
  reference, 8 workers (2026-11-22): Finish 845 s, 0 of 27,038 posted cut moves over the 0.05 mm chord tolerance
  against the scan (deepest 0.039 mm; on the decimated mesh 4,945 of 27,539, deepest 0.746 mm), 1 refused link
  (22), 6 unreachable samples (54). Detail 2,025 s: 1 of 71,202 ball moves over the tolerance (0.062 mm, a tapered
  ball move in the fold), 0 of 150 V cut samples over 0.3 mm, 34 refused links. The stock the one-sided mesh
  leaves is the closing's fill only; the tolerance profile's mesh share is not spent by it elsewhere.
- **Pass plans shared between processes** (`statue_ops._shared`, `LITHOCAM_PLAN_CACHE`; 2026-11-22). The steps of
  a program are generated in separate worker processes, and each rest and trace step generated the passes of all
  the tools before it again to get their leftover (34 % of the worker seconds of the head and fold Detail). The
  pass plan of a step and the leftover of a chain are now also kept as files, keyed on the plan's cache key, the
  cutter's whole geometry, the reference file's size and time, and a stamp of the code (the bytes of statue.py and
  statue_ops.py and the core module's file). A process that needs a plan another one is making waits for it. A
  plan read back equals the plan computed bit for bit (float64 arrays as they are). `LITHOCAM_PLAN_CACHE` names
  the folder, "0" turns the files off; unset, the folder is `lithocam_plan_cache` in the system temp folder; files
  older than 7 days are removed. Measured: the eight statue steps of Detail generated in eight processes started
  together, an empty folder: the moves of every step equal (hash of kinds, points, axes, table angles), process
  seconds 8,035 s to 2,495 s (3.2 times), CPU seconds 7,983 s to 886 s (9.0 times), wall 1,156 s to 384 s.
- **Indexed finishing from N table positions: experimental, stopped** (`statue_ops.indexed_program`,
  `indexed_steps`, `sector_report`; example `--finishing-index N`; off by default; 2026-11-21). Measured once (the
  table below) and not developed further: it is not faster by the factor asked for and it refuses about ten times
  the links of the E1 mode. The code stays behind the option; do not plan production work with it. The passes of a finishing step are made once; each
  point goes to the table position (of N) nearest the angle that turns its tool axis to the robot, and one step per
  used position cuts its share with the table standing still. The link planner then works in six coordinates with
  the arm-only continuous check. The cost: every pass that crosses a sector border is cut there (a retract and a
  re-entry in the cut surface, counted as `seams`), and inside a sector the tool axis is up to half a sector plus
  5 degrees off the facing direction. The step between two sectors' cuts depends on the table's indexing accuracy,
  which is the cell owner's number; none is assumed. Measured on the head and fold Finish program (8 workers, one
  process, 2026-11-22; the table as E1 on the same code: 834 s, 3 refused links, 30 unreachable samples):

  | positions | steps | planning s | refused links | unreachable samples | seams | pass points lost |
  |---|---|---|---|---|---|---|
  | 4 | 8 | 763 | 27 | 1,333 | 234 | 8 |
  | 8 | 16 | 723 | 37 | 581 | 493 | 17 |
  | 12 | 23 | 557 | 32 | 589 | 733 | 18 |
  | 36 | 65 | 1,141 | 27 | 2,518 | 2,190 | 67 |

  No count is twice as fast, and every count refuses about ten times the links of the E1 mode. The option stays
  off (decision of 2026-11-22: stop). Coverage of the indexed programs was not measured.
- **Clearance links: parked** (station `link_planning.clearance_links`, off by default; 2026-11-21). On the head and
  fold they cost 5.5 to 7 % more air travel and 12 to 16 % more post records than the search alone; the code stays
  behind the option, no further work.
- **Refused links, diagnosed; reuse and retreat links** (`lithocam.linkplan` tiers 6 and 5, station
  `link_planning.reuse_links`, `retreat_links`, both off by default; 2026-11-22). The 35 refused links of the head
  and fold on the one-sided mesh and the 23 on the decimated mesh were planned again one by one with the planner's
  own cell and guard. For all 35 and for 21 of the 23 a link between the same two ends passes the verification
  with every sample kept: the refusals were search outcomes. Causes: 26 of 35 join two cuts solved in different
  arm configurations (joint 1 turned by about 180 degrees; 10 to 17 % of a step's links, 40 to 60 % of its link
  planning seconds); 29 of 35 start turning the table with the tool 5 to 15 mm off the surface, and the
  continuous checks refuse that first or last segment; the search tree's 10 degree steps cannot leave such an
  end. Three changes. (1) The verification keeps every posted waypoint: until then the continuous check ran on
  samples thinned to one check step and a chord could cut across a waypoint, which refused 4 paths that were free
  edge by edge and could pass a chord where a leg is not free. (2) Retreat link, tried after a search that
  failed: both ends back away along their own tool axis (a straight move, the table still) by the first of 10,
  20, 40, 80, 160 mm whose middle part tier 1 or tier 3 plans; the whole motion is verified with every waypoint
  and every sample of the two retreats kept. The lengths are a search ladder, not clearances. (3) Reuse link,
  tried before the search: the waypoints of the nearest accepted links of the same step (ends within 30 degrees
  per joint and table, either direction) between the new ends, accepted only by the verification. Measured, head
  and fold, one-sided mesh, scan reference, 8 workers, load 26 %: Finish 796 s, 0 refused links (845 s, 1);
  Detail 2,195 s, 0 refused links (2,025 s, 34), unreachable samples 15 (2,189); 240 links by reuse, 27 by
  retreat. The Detail program still has one error: the tapered ball move 0.062 mm into the scan. Stone left over
  1 mm along the normal after Finish and Detail, from the planned cuts on the scan: head 2.8 % of 1,433 cm2,
  fold 7.5 % of 304 cm2 (worst measured 22 mm; the V tool not counted). Not changed, for the owner: the fast arm
  cast of the link planner refuses on a cast contact between two arm links, where the cell's own swept check
  decides such a contact by discrete checks (option `arm_cast_split`, off).
- **Ladder in pieces.** With collision checks the ladder runs on pieces of whole chains (at least 600 rungs), each
  seeded where the one before ended. Its lazy collision loop re-solves the graph after removing the colliding nodes
  on the best path; over a whole UR10e roughing setup (20 k rungs, 64 nodes each) one re-solve took 15 to 20 s and
  setups with colliding nodes along them needed hundreds, which held the coarse UR10e run in Rough for 6 hours. In
  pieces the same setup (19 k colliding nodes rejected) solves in 11 minutes.
- **Wire breaks.** A wire face's ruling candidates whose wire or bow would be under the stock bottom are left out
  when the ruling has others, and a break between rulings whose joint move would take the wire or bow under the
  stock bottom, or collide, is planned by the link planner (a refusal is an error).
- **Why points are dropped.** Each finishing report splits its dropped area: `dropped_no_axis_cm2` (no clear axis
  for the body, holder and spindle within the cone: line of sight with this tool on this cell),
  `dropped_narrow_cm2` (a gap narrower than the ball: the rest tool's work) and `dropped_short_cm2` (a run too short
  to cut after the splits: a planner refusal). The axis search tries cones about the normal leaned up, then wider
  cones about the normal itself (30 to 70 degrees, 16 azimuths); gaps of up to three points between clear axes are
  bridged where the blended axis is clear. The statue steps keep runs of two points or more (`min_points`). The setup
  plan splits its uncovered area the same way: `uncovered_line_of_sight_cm2` (no candidate setup reaches it) and
  `uncovered_setup_cap_cm2` (a candidate reaches it, the twelve-setup cap left it out).

Follows (the sampling tier of `lithocam.linkplan`, tier 3): rapidly-exploring random trees (LaValle 1998, TR 98-11,
Iowa State University) and the two-tree RRT-Connect planner (Kuffner and LaValle 2000, 10.1109/ROBOT.2000.844730).
As in the paper, one tree takes a single step towards a random configuration, the other tree steps towards the new
node until it arrives or is stopped, and the trees swap. Differences: the paper tests the new configuration of a
step, here the whole step is tested (limits, below-stock guard, collision at samples at most 2 degrees apart); the
first search samples only within 90 degrees of the start and goal joint values; the search ends at a count of edge
checks. The paper's probabilistic completeness holds for an unbounded number of iterations and comes with no
convergence rate, so a refused link is not a proof that no link exists. The path is then shortcut (Geraerts and
Overmars 2007, 10.1177/0278364907079280) and accepted only by the continuous verification.

## Stock simulation of the detail tools

`studio.process` cuts tapered balls and V tools as a round cone between the tip sphere and the flank
(`statue.cone_model`, `statue.cut_cone`). Grooves narrower than the voxel cell do not show in the voxel stock; their
removed volume is still counted.

## Scope on a UR10e

No public stone statue milling on a UR was found in the review; the supported scope is foam or soft stone at light
cuts. lithocam's material list has no foam, so the UR10e demo uses sandstone, a soft stone (a sandstone relief was
milled by robot to within 2 mm and finished by hand: Hayes 2015, 10.5194/isprsannals-ii-5-w3-97-2015). Robots are used
mainly for roughing and semi-finishing; their stiffness limits accuracy (Wu 2022, 10.3390/app12178719).

## 7. Tooling options for reach (`examples/data/statue_tooling.csv`, `statue.tooling_options`)

Holder and extension geometry comes from maker datasheets only; an empty value was not found on one, and an option
that needs it is skipped with the reason. Read 2026-11-15:

| Option | Geometry (mm) | Status | Source |
|---|---|---|---|
| ext_erm20: extension holder, ER32 nut and spindle body kept back | REGO-FIX CYL 16 x 100/ERM 20, 2616.22060: head D 28 x L1 42.5, shank D1 16 x L 100; ERM 20 nut 28 x 19; ER 20 collets 1.0-13.0; in the spindle's ER32 collet (40 long) the shank projects 60, so the tool's collet face sits 102.5 further out | used: B12 on it in the IRB 6700 ladder (the TCP grows by 102.5 through station `tool_extensions`) | REGO-FIX ER System catalog 12/2016 pp.55-56, 121, collet sets; LEUCO 470E/ER32 (ID 173648) |
| ext_erm11: slim extension, 16 mm over its length | REGO-FIX CYL 16 x 150/ERM 11, 2616.21190: D 16 x L1 21, D1 16 x L 150; ER 11 collets 0.5-7.0; projects 131 out of the ER32 collet face | usable with a shank of 7 mm or less (2026-11-16) | same |
| long_b16: 16 mm ball at 120-160 mm stickout | parts only (Amastone: Diamar round tip 16 mm R8, M10 finger bit, 1/2 Gas adapters) | skipped: adapter length and body, finger bit and tip overall length, thread genders not stated | Amastone pages (reseller); Diamut, Marmoelettromeccanica, Tyrolit read |
| ball6: 6 mm ball for detail | Nicolai Diamant AFE00025 electroplated round head, 6 mm shank, useful height 15, total 60, wet; on ext_erm11; library row B6W, stickout 42 = 60 - 18 mm insertion | used: IRB 6700 ladder rung after B12 (feed 300 mm/min, 10000 rpm: the top of the page's ranges). NEEDS THE OWNER: the 18 mm insertion (full ER 11 collet length, DIN 6499 nominal) and the 3 mm ball radius are assumptions; the page is a reseller's | Amastone product page (secondary); REGO-FIX as above |

Coolant (ruling 2026-11-16, plain water): `examples/data/statue_tools.csv` marks every diamond tool `wet_only = yes`,
`coolant_route = external` (no through-tool hole is stated); `statue.tool_coolant` reads the two columns for a
water check. The lithocam core reader ignores them.

The REGO-FIX column letters were read from the CYL / ER drawing (p.55): D the head (nut) diameter, D1 the shank, L
the shank length, L1 the head length. The collet's recess inside the ER32 nut is not given, so the modelled
extension projects a few mm further than the real one. The extension joins the cutter's holder stack
(`statue.cutter_from_tool(..., extension)`, step parameter `extension`), which the axis search and `holder_need`
check against the part. It is not Tesseract collision geometry (neither is the cutter); its clearance is the
planner's voxel check.

**Long-reach deflection check** (`statue.long_reach_check`, summary `tooling.long_reach`). The force comes from
lithocam's sourced marble rows: the specific milling energy and the force ratio Fn/Ft, highest and lowest
(Yan 2019, CVD diamond-coated 6 mm ball: 3.983 J/mm3 and 4.60; Oz and Ozkan 2025: 0.224 J/mm3; Turchetta 2012:
2.3), with `Ft = u ae ap vf / vc` and the full cross-section a pass removes (stepover times the roughing allowance),
so the force is an upper estimate. The stiffness is a stepped round cantilever from the tip to the spindle collet
(flutes at their nominal diameter, shank, extension head and shank; `statue.cantilever_compliance`). The tip
deflection in mm needs the modulus of the tool and the extension: lithocam has no sourced row for it, so the check
reports the force, the compliance relative to the tool's own stickout (modulus free) and says the modulus is
missing. A 16 mm ball at 120 and 160 mm stickout is 3.4 and 8.0 times as compliant as at 80 mm; the B12 on the
ext_erm20 extension is 4.5 times as compliant as the B12 alone. Not modelled: clamping compliance of the two
collets, chatter, the robot's own compliance (studio.process covers that).

## 8. Collision geometry of the statue (`planner.mesh_collision_pieces`, station `collision_part`)

With `"collision_part": {"mode": "pieces", "cell_mm": 25}` the STL part goes to Tesseract as convex pieces, not as one
triangle mesh. The bounding box is cut into 25 mm voxel cells; a piece is the solid in one cell, and its collision
shape is the convex hull of the triangles clipped to the cell (exact polygons) and the cell corners inside the solid.
The extreme points of the piece lie among those points, so each hull contains its piece: the pieces cover the whole
surface and the solid. A hull fills its cell's hollows, at most one cell diagonal (43 mm) beyond the surface, so a
few free poses near deep folds are rejected. Cells with no surface and a corner inside are boxes, one per run along
x. A count budget (8,000) and a point budget (3 million) grow the cell when exceeded. Measured with
`python/tools/bench_statue_pieces.py` on a synthetic dense closed part (an icosphere 600 x 700 mm with folds), IRB
6700 with the example spindle, configurations from tool poses near the surface:

| Part | Pieces | Discrete check, mesh / pieces | Swept check (2 deg per joint), mesh / pieces | Contacts the pieces freed |
|---|---|---|---|---|
| 81,920 triangles | 3,865 (2.2 s to build) | 16.8 / 1.59 ms (10.6x) | 153 / 14.4 ms (10.6x) | 0 of 206 discrete, 0 of 271 swept (600 samples each); 2 extra rejects |
| 327,680 triangles | 3,946 (5.1 s) | 46.4 / 1.45 ms (32x) | 596 / 17.1 ms (35x) | 0 of 148 discrete, 0 of 200 swept (400 samples each); 0 extra |

The cost of the pieces barely grows with the mesh, so the gain grows with the triangle count (the statue planning
mesh has 199,894 triangles). The after-planning collision count of the example runs on the same pieces, a
conservative count (no contact the mesh finds is missed on the samples above).

## 9. Coverage measured from the posted program (`statue.coverage_from_program`)

The summary quotes the surface the posted ball reached, measured from the posted RAPID, not the 3+2 estimate. Each
MoveL target is taken back to the part frame (`(W Rz(eax_a))^-1 p`, the table angle undone), the ball centre is the
tip plus r along minus the tool z; targets whose ball touches the part (within 1 mm of r) are cutting samples,
joined every 2 mm within a run. Per face: the distance from its centroid to the nearest ball centre on its outer
side, minus r. Finished: within 1 mm. Reached: within 6.5 mm, the mid-span value of two 24 mm passes of an 8 mm ball
(`sqrt(12^2 + 8^2) - 8`). The base contact face (facing down within 12 mm of the bottom) is left out. RAPID only.

Related: point-vector verification of NC programs (Jerard et al. 1989, 10.1109/38.20331): surface points, each with
a direction vector that the swept tool cuts back, the points chosen from surface curvature and tool radius for a
stated simulation error. Here the points are the face centroids and the ball is sampled every 2 mm along a move,
so the figures carry no such bound (the spacing rule is in `docs/TOLERANCE.md`).

On the posted Finish and Detail of the coarse IRB 6700 run of 2026-11-15 (outputs/2026-11-15/statue_coarse3b_irb6700,
planning part, 22,828.2 cm2 without 3,150.2 cm2 of base contact face): finished 5,625.6 cm2 (24.6 %), reached 16,013.9
cm2 (70.2 %); by height third (finished / reached of the third's area): z -1 to 333 mm 2,811 / 7,517 of 10,418;
333 to 667 mm 2,016 / 6,351 of 9,936; 667 to 1001 mm 798 / 2,146 of 2,475. This repeats the numbers of
outputs/2026-11-15/statue_uncovered_split/REPORT.txt exactly. The run predates the cusp spacing, the ladder and the
extension holder; the next run's summary carries its own `coverage_posted`.

## 10. Expected time of the next coarse IRB 6700 run (estimate, not run)

From the sample-count change against the coarse run of 2026-11-15 (17,564 s in all; Finish 784 s with collision
checks off and 13,644 s on, 172 k samples). Slicing the same planning part (slices only, no axes) gives 15,622 slice
points in 2,850 slices at the 24 mm stepover and 75,301 points in 14,538 slices at the 1 mm cusp: 4.8 times the
points, 5.1 times the passes, 4.7 times the cut length. Finish with checks off scales to about 3,800 s. The
collision share of Finish (12,860 s) times 4.9 would be 63,000 s on the triangle mesh; on the pieces, at the measured
10 to 32 times per check, 2,000 to 6,300 s. The ladder's regions are not known before its passes are generated
(about 5,000 to 8,000 cm2 for B12 from the split of 2026-11-15, where the old rest step worked 188 cm2 in 951 s):
6,000 to 9,000 s with checks on and about 3,000 s off. Rough, wire, the stock simulation (4 to 5 times the cuts) and
the coverage read add about 3,000 s. Total: about 22,000 to 29,000 s, 6 to 8 hours; without the pieces more than 30
hours. The ladder term is the least certain; 10 hours is possible.

## Planner benchmark (`python/tools/bench_planner.py`)

`micro` times named cases on a station's own links (warm-up, repeats, median and spread, one JSON); `full` plans
the programs in a child process and, with the stage timers of `python/tools/stage_poll` (counts and accumulated
seconds per phase and mechanism, about one microsecond per wrapped call), writes `status.json` every 30 s while
the run goes and the ranked tables at the end. Measured overhead of the timers on the head and fold programs
(8 workers): Finish 836.1 s against 834.4 s, Detail 2,585.4 s against 2,568.8 s (under 1 %). On that run
(2026-11-22, commit e8bd00c, the compiled guard query) the seconds of the wrapped functions, summed over the
parent and the workers, split as follows. Finish (1,315 s): the collision cell's discrete test 21 %, pass generation
19 %, the cell's continuous cast 13 %, the cutter guard 18 % (of which its mesh query 5 %), the ladder 9 %, the
joint solution outside the ladder 9 %, field proofs 6 %. Detail (12,320 s): pass generation 34 % (six steps, each
with the leftover of the tools before it), the cell's discrete test 15 %, its continuous cast 12 %, the cutter
guard 15 % (its mesh query 3.5 %), the ladder 9 %, the joint solution 7 %, field proofs 6 %.

The same station on 2026-11-22 (commit 04fb613, the core folder of that day, plan files from an empty folder, exact
side in the guard; 8 workers, load 28 %): Finish 855 s, Detail 1,972 s (2,569 s the day before), refused links 3
and 20 (25 the day before, 5 of them false refusals of the first inside sign). Detail's pass generation fell from
4,199 to 995 worker seconds (34 % to 11 % of 8,866 s); the largest shares are now the cell's discrete test 20 %,
its continuous cast 17 %, the cutter guard 21 %, the ladder 11 %.

## The example

`python examples/statue_turntable.py --fetch OUT` builds both demos (see the file's docstring and
`docs/STUDIO.md`). It writes `OUT/statue_summary.json` with, per program: samples, unreachable or colliding samples
with collision checks off and on, colliding samples of the unchecked plan, the planner's reports, the cycle time
estimate, the posted file and its read-back; and per stage of the stock simulation: removed volume, leftover outside
the part (volume, largest and mean thickness) and gouge.

## Still partial

- The cusp target uses the flat formula unless `curvature_aware` is set; no hand-finish allowance (review item 7).
- No stiffness-aware table angle or chatter check; the long-reach deflection check gives forces and compliance
  ratios, not millimetres (no sourced tool modulus); the cycle time has no acceleration (item 8).
- The ladder's region comes from the generated passes of the tools before, not the posted ones.
- The setup cover is greedy over a fixed candidate set; faces hidden from every candidate stay uncovered (reported).
- Roughing levels are planar per setup; roughing from below the horizontal is not done (those setups are finishing
  only).
- The voxel distance field that checks the tool body is accurate to about a third of its cell; a margin covers it.
- The chord and simplification tolerances are fixed per step unless a tolerance profile derives them from a stated
  machining tolerance (opt-in, `docs/TOLERANCE.md`, example `--tolerance-profile`).
