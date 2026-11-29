# Cell calibration

lithocam plans in a model of the cell: the robot's kinematics, the tool centre point (TCP) and the work frame of
the stone. Each of these differs from the real cell by some millimetres until it is measured. This page covers the
four measurements lithocam supports, the code behind each, and what is not covered.

| Measurement | Code | Studio step | api (`lithocam.studio.api.Session`) |
|---|---|---|---|
| Robot kinematics from the controller's calibration | `lithocam.urcal` | - | `set_calibration(path)` |
| Tool centre point from pin touches | `lithocam.calib.tcp_pivot`, `tcp_sphere` | `cal_tcp` | `calibrate_tcp(poses)` |
| Work frame (or base frame) from probed points | `lithocam.calib.work_frame_from_points`, `base_from_points` | `cal_frame` | `calibrate_work_frame(...)` |
| Scan poses for scan comparison | `lithocam.scanpose` | `cal_scan` | `scan_poses(...)` |

The joint-space time law used for the setup sheet's joint moves is in `lithocam.timelaw` (last section).

Robot calibration in general (kinematic model, measurement, identification, compensation) is laid out in Roth,
Mooring and Ravani (1987) and in the book by Mooring, Roth and Driels (1991); Hollerbach and Wampler (1996) classify
the methods. lithocam does not identify kinematic parameters itself: it uses the ones the robot controller already
holds, and it measures the TCP and the work frame.

## 1. Kinematics with the controller's calibration (UR10e)

Every Universal Robots arm leaves the factory calibrated. The controller stores offsets ("deltas") to its nominal
Denavit-Hartenberg (DH) parameters in `calibration.conf`:

```
[mounting]
delta_theta = [ ... six values, rad ... ]
delta_a = [ ... m ... ]
delta_d = [ ... m ... ]
delta_alpha = [ ... rad ... ]
```

and computes the tool pose from the calibrated chain T = prod_i Rz(theta_i + q_i) Tz(d_i) Tx(a_i) Rx(alpha_i)
(standard DH, Denavit and Hartenberg 1955), parameters = nominal + delta. The nominal UR10e table is the `[DH]`
section of the controller's `urcontrol.conf` (a, d, alpha).

Why it matters: on the author's UR10e cell the nominal model missed the controller's logged TCP by 2.17 mm on
average and 2.81 mm at most; the chain built from the cabinet's `calibration.conf` matched it to 0.003 mm
(simulation replay of the logged runs). A program planned on the nominal model is therefore off by about 2 mm
wherever it sends joint targets.

What lithocam does with a calibration file (see `lithocam/urcal.py`):

- `urcal.read_calibration(path)` reads the deltas; `Calibration.fk(q)` is the calibrated flange pose in the
  controller base frame.
- `Calibration.apply_to_robot(robot)` puts the calibrated chain into the studio's UR10e model
  (`cells/ur10e.urdf`). `Session.set_calibration(path)` does this for a session, so `simulate` and `post` plan on
  the calibrated arm. The Tesseract collision cell stays nominal (millimetres do not change a collision verdict
  with the cell's clearances; state your own if they are tighter).
- `post.write(records, "urscript", calibration=path)` corrects a program planned on the nominal model instead:
  every joint target q becomes the q' for which the calibrated flange is where the nominal model put it
  (`Calibration.correct`, Newton steps on the calibrated chain).
- `Calibration.ros_kinematics()` writes the per-link `kinematics` dictionary of the ROS `ur_calibration` tool
  (its `correctAxis` on axes 1 and 2, then a ZYX extraction that round-trips).

`examples/data/ur10e_calibration_synthetic.conf` is a made-up file in the controller's format (about 1.9 mm mean
difference from nominal). The cell's own calibration file is site data and is not in the repository.

Checks:

- `tests/test_urcal.py`: a synthetic "logged TCP set" made by a separate textbook DH product from the synthetic
  file. lithocam's calibrated FK, and the studio model with the calibration applied, match it to below 1e-6 mm;
  the nominal model misses it by 1 to 4 mm. The ROS-format links reproduce the chain to 1e-12. A posted program
  with `calibration=` reaches the nominal plan on the calibrated chain.
- URSim (`python -m lithocam.ursim --kinematics`): reads `urcontrol.conf` and `calibration.conf` from the URSim
  container, asks the controller for `get_forward_kin` at 12 random joint sets (the arm does not move) and compares.
  On URSim e-Series 5.26 (UR10e; no `calibration.conf`, so nominal) both lithocam's DH chain and the studio URDF
  model matched to 0.00008 mm and 0.000004 deg, the resolution of the reported numbers. URSim cannot test non-zero
  deltas without placing a calibration file in the container, which was not done.

Port notes. The extractor this was ported from (`calibration/apply_calibration_quaternion.py` in the author's
UR10e stacking repository) lists the nominal a and alpha one joint late and intersects the next axis with an
unnormalised direction; lithocam uses the controller's table and the unit axis, as `ur_calibration` does. The
nominal-versus-calibrated numbers above come from the earlier validation, not from this port.

## 2. Tool centre point (pin method)

The tool tip touches one fixed point (a pin) from four or more flange orientations. With flange poses (R_i, p_i)
in the base frame, the tip t (flange frame) and the pin c (base frame) satisfy R_i t + p_i = c:

- **pivot** (`calib.tcp_pivot`): linear least squares on [R_i, -I][t; c] = -p_i (Yaniv 2015 compares this
  formulation with the alternatives);
- **sphere** (`calib.tcp_sphere`): the flange origins lie on a sphere about the pin of radius |t|; an algebraic
  least-squares sphere fit (Pratt 1987) gives c, then t = mean R_i^T (c - p_i). It needs flange origins that are
  not coplanar, so the tilts must differ, not only their directions.

The orientations must differ by rotations about two axes; both functions refuse poses that do not fix the tip.
Tests (`tests/test_calib.py`) recover the tip exactly from noiseless poses and to within 0.5 mm with 0.05 mm of
pose noise.

The `cal_tcp` step posts the pin poses (tilts alternating 0.6x and 1x the set tilt so that the sphere fit works),
stopping `standoff` above the pin with an operator stop at each. The operator jogs the last millimetres and reads
the flange pose on the pendant with a zero TCP. Pasting those poses into the step (or calling
`Session.calibrate_tcp`) gives the tip, its residuals and the pin. The result is reported, not applied: enter it
in the spindle preset or `Station.tool_length`. Only the TCP position is calibrated; its orientation is not.

The joints of the posted poses are chosen inside the cell's cable allowance (`studio.wrist_poses`; the allowance is
`Station.cable_allowance`). Per pose the candidates are every IK branch, every whole turn of axis 4 and of axis 6
inside the joint limits, and every spin about the tool axis (the tip touches a point, so the spin is free). One
candidate per pose is taken so that the joint moves travel least, and the pin poses are visited in the order of
least travel (the fit does not depend on the order; the stops keep their pose numbers). The same choice serves the
probe points of `cal_frame` (in the order given, because the fits `pairs` and `three` read it) and the scan views of
`cal_scan` (in ring order).

Every joint move of a choice is checked against the allowance before the choice is taken: at its ends, on the 2 deg
grid of the posted samples and at every axis 5 angle between its ends where the cable rule has a corner (the rows
of a `by_axis5` table). Between two corners the rule is linear or concave and the turn is convex along the move, so
this is exact and a dip of the table narrower than the 2 deg sampling is not missed. Only the corners a move passes
are evaluated, so the time does not grow with the number of rows of the table. With a collision backend a solution
that collides at the pose is never used, and every sample of the posted joint moves is checked and marked.

The collision scene of the three steps is selected as a machining step selects it: the bow saw for a wire tool,
else the spindle with the mounted cutter, and the part at the table angle. The tool is the one in force at the
step, else the first tool a step of the program names. No collision pair is switched off for a calibration.

Inputs are checked before anything is planned and never corrected (`CAL_INPUT`): every number finite; `cal_tcp`
poses a whole number of 4 or more, tilt over 0 and under 90 deg, standoff over 0; `cal_frame` standoff over 0;
`cal_scan` standoff over 0, ring elevations over -90 and under 90 deg, views per ring 1 or more, sector over 0 and
at most 360 deg, clearance 0 or more, capture 0 or more or -1. A stop is always short of the pin or the point: the
operator jogs the rest.

The pin, the probe points and the scan views are given in the station's work frame, which is the frame with the
table at 0 deg (`calibrate_work_frame` sets that frame). With the table at another angle a step that would post
motion is refused (`TABLE_ANGLE`); put a `setup` step with yaw 0 before it.

A pin pose or a probe point that is not posted is always an error that names it and its cause, never a message
only: `CABLE_ALLOWANCE` (no solution inside the allowance, with the solution nearest it and its axis 4, axis 6 and
axis 5 angles; or solutions inside it that no joint move reaches without leaving it), `POSE_UNREACHABLE` (no
solution inside the joint limits), `POSE_COLLISION` (every solution collides at the pose). Fewer than 4 pin poses,
fewer than 3 probe points (exactly 3 for `three`) or probe points on one line are `CAL_TOO_FEW` and
`CAL_DEGENERATE`. A scan view out of reach or colliding is left out and counted, as before; a scan view the cable
allowance refuses is an error.

A joint on the limit is inside; one beyond it is outside by however little, and no margin is added to a limit. The
UR10e home pose is typed as -1.5708 rad, which is -90.0002 deg: a 90 deg limit on axis 4 refuses a program that
starts there, and the step says by how much. The station's `wrist_turn_limit` entries must be finite numbers in
range, like the cable entries. The table is not turned by these steps: the pin and the probed points must stay
where they are in the robot base. No cable value is assumed; without cable data the simulation placeholder applies
and the Post gate refuses the program, as for every step.

## 3. Work frame and base frame from probed points

Points with known coordinates in the wanted frame (stock corners from the CAD, fixture spheres) are probed by the
robot. The frame is the best-fit rigid transform:

- **pairs** (`calib.fit_rigid`): Horn's closed-form unit-quaternion solution (Horn 1987), always a proper
  rotation; it agrees with the SVD solution in `lithocam.scanreg.kabsch` to 1e-9 (tested);
- **icp** (`calib.fit_icp`): when the probing order is unknown, iterative closest point (Besl and McKay 1992) from
  the 24 rotations of the cube, one-to-one matching for equal counts. It is a local method; the 24 starts cover
  axis-aligned orientation differences, not every symmetric layout;
- **three** (`calib.frame_3point`): origin, a point on +x, a point in the xy plane.

Every fit reports per-point residuals, their RMS and maximum, and the similarity scale of the same points
(Umeyama 1991). A scale above 1 (for example 1.0025) with mm residuals is the signature of a probe-tip radius that
was not compensated; the test `test_probe_tip_bias_shows_as_similarity_scale` reproduces it.

Points read on the UR pendant are in the controller base frame, which is turned 180 degrees about z from the
studio's `base_link` (`program.CONTROLLER_BASE`); the step and `calibrate_work_frame` convert them unless
`probed_frame="studio"`. `base_from_points` gives the robot base in a world frame from points measured in both
(for example with a tracker).

The `cal_frame` step posts approach moves `standoff` above each nominal point with operator stops, or, with probed
points pasted in, logs the fitted frame. `Session.calibrate_work_frame(..., apply=True)` sets the station's work
frame.

## 4. Scan poses for scan comparison

To compare a cut part with its design (docs/SCAN_COMPARE.md), a sensor on the robot views the part. `cal_scan` and
`Session.scan_poses` put viewpoints on rings at chosen elevations around the part's bounding sphere, `standoff`
from it, looking at its centre (the fixed view-sphere layout described by Scott, Roth and Rivest 2003; it is not a
next-best-view planner). Each viewpoint is solved with the studio IK, trying rolls about the optical axis, and kept
when it is inside the joint limits and collision free: with a Tesseract backend against the cell meshes, without
one against the part box grown by `clearance` and the floor (a coarse check of points along the arm). The step
posts a joint move and a capture dwell (or operator stop) per reached view and logs how many were out of reach,
colliding or outside the cable allowance (status `cable`; section 2 describes the choice of the joints).
`scanpose.coverage` estimates which design points the reached poses see (field-of-view cone, range, incidence); it
does not test self-occlusion, so it is an upper bound. Hand-eye calibration of the sensor
(Tsai and Lenz 1989) is not part of lithocam: give the sensor frame in tool0 from your own calibration.

## 5. Joint-space time law

`lithocam.timelaw` gives rest-to-rest durations with closed forms: the trapezoid (T = D/v + v/a, or 2 sqrt(D/a)
for a triangle), the synchronised trapezoid (every joint stretched to the slowest), the UR `movej` time (a and v
of the leading joint), and the quintic s = 10 tau^3 - 15 tau^4 + 6 tau^5 (peaks 15/8 and 10/sqrt(3); Lynch and
Park 2017, section 9.2; Biagiotti and Melchiorri 2009). The setup sheet adds the `movej` moves of a UR program at
the posted a and v. Neither law limits jerk and the controller blends, so the times are estimates. Tests compare
each law with its closed form and with sampled velocity and acceleration limits. Ruckig (Berscheid and Kroeger
2021, MIT, a test-only extra: `pip install lithocam[test]`) is an independent oracle in
`python/tests/test_timelaw_ruckig.py`, using its local offline calculation only. Rest to rest, with 200 seeded
single-joint and 200 seeded six-joint cases plus edge cases: with a jerk limit of 1e9 Ruckig reproduces the trapezoid
duration to 1e-6 relative; with a finite jerk limit Ruckig is never faster than the trapezoid, so the trapezoid is an
optimistic bound; Ruckig's six-joint duration is never longer than the phase-synchronised trapezoid, which pays for
the straight joint line (median 0.5 %, up to 21 % in the seeded set); a quintic is never faster than Ruckig run at the
quintic's own peak jerk. Both profiles stay inside the velocity and acceleration limits when sampled. TOPP-RA (Pham
and Pham 2018) is not installed and is not compared. timelaw has no jerk-limited law and no nonzero boundary
velocities, so those Ruckig features are not exercised.

## Open item: TCP Z between the pendant and RTDE

On the author's cell (UR10e with the OnRobot RG6) the pendant's Move screen showed TCP z = -122.5 mm while RTDE
`actual_TCP_pose` reported +277.491 mm in the base frame for the same state: a gap of about 400 mm, unexplained.
Three hypotheses were tested and rejected (a double-wired offset, a component bug, the URCap not setting the
system TCP). The open diagnostics are: print `get_actual_tcp_pose()` and `get_tcp_offset()` from a program, check
the Feature selector on the Move screen, check that the active TCP survives a reboot, and compare RTDE
`actual_tool_flange_pose` with `actual_TCP_pose`. Until this is resolved, a TCP or work frame measured on that cell
is not validated, and lithocam's results above are validated on synthetic data and URSim only.

## References

- Roth, Z. S., Mooring, B. W., Ravani, B. (1987). An overview of robot calibration. IEEE Journal on Robotics and
  Automation 3(5). doi:10.1109/JRA.1987.1087124
- Mooring, B. W., Roth, Z. S., Driels, M. R. (1991). Fundamentals of Manipulator Calibration. Wiley.
  ISBN 0-471-50864-0
- Hollerbach, J. M., Wampler, C. W. (1996). The calibration index and taxonomy for robot kinematic calibration
  methods. International Journal of Robotics Research 15(6). doi:10.1177/027836499601500604
- Denavit, J., Hartenberg, R. S. (1955). A kinematic notation for lower-pair mechanisms based on matrices.
  Journal of Applied Mechanics 22(2). doi:10.1115/1.4011045
- Horn, B. K. P. (1987). Closed-form solution of absolute orientation using unit quaternions. JOSA A 4(4).
  doi:10.1364/JOSAA.4.000629
- Umeyama, S. (1991). Least-squares estimation of transformation parameters between two point patterns. IEEE
  TPAMI 13(4). doi:10.1109/34.88573
- Besl, P. J., McKay, N. D. (1992). A method for registration of 3-D shapes. IEEE TPAMI 14(2).
  doi:10.1109/34.121791
- Yaniv, Z. (2015). Which pivot calibration? Proc. SPIE 9415. doi:10.1117/12.2081348
- Pratt, V. (1987). Direct least-squares fitting of algebraic surfaces. ACM SIGGRAPH Computer Graphics 21(4).
  doi:10.1145/37402.37420
- Scott, W. R., Roth, G., Rivest, J.-F. (2003). View planning for automated three-dimensional object
  reconstruction and inspection. ACM Computing Surveys 35(1). doi:10.1145/641865.641868
- Tsai, R. Y., Lenz, R. K. (1989). A new technique for fully autonomous and efficient 3D robotics hand/eye
  calibration. IEEE Transactions on Robotics and Automation 5(3). doi:10.1109/70.34770
- Lynch, K. M., Park, F. C. (2017). Modern Robotics: Mechanics, Planning, and Control. Cambridge University Press.
  ISBN 978-1-107-15630-2
- Biagiotti, L., Melchiorri, C. (2009). Trajectory Planning for Automatic Machines and Robots. Springer.
  doi:10.1007/978-3-540-85629-0
- Berscheid, L., Kroeger, T. (2021). Jerk-limited real-time trajectory generation with arbitrary target states.
  Robotics: Science and Systems XVII. doi:10.15607/RSS.2021.XVII.015
- Pham, H., Pham, Q.-C. (2018). A new approach to time-optimal path parameterization based on reachability
  analysis. IEEE Transactions on Robotics. doi:10.1109/TRO.2018.2819195

DOIs checked against Crossref and the two ISBNs against Open Library on 2026-11-14.
