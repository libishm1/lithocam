# Freed-piece removal with the RG6 gripper

After a wire or disc cut frees a piece (lithocam.offcut), the UR10e with RG6 gripper can lift it out. lithocam plans
the grasp, checks it against the gripper and robot limits, and writes the pick and place for simulation.

HARDWARE DORMANT: the output is URScript text for URSim and a YAML export of the poses. Nothing is sent.

| Piece | Where |
|---|---|
| Grasp candidates, checks, poses, records, URScript, MoveIt 2 YAML | `python/src/lithocam/pickup.py` |
| Tests | `python/tests/test_pickup.py` |

Ported in part from RG6-URCAP-GH and UR-10e_RG6_stacking_ROS2_wsl_gh (same author), relicensed under Apache-2.0 by the
author: the grasp sequence (approach, descent, grip, retreat, place, release; Mecha `GraspSequence`), the RG6 limits,
the URCap call form and the MoveIt 2 names (`base_link`, `tool0`, `ur_manipulator`, Pilz PTP / LIN).

## Limits and sources

| Value | | Source |
|---|---|---|
| RG6 payload | 6 kg force fit, 10 kg form fit | OnRobot RG6 datasheet v1.6, as recorded in RG6-URCAP-GH `wiki/mecha/rg6_gripper.md` |
| RG6 stroke, grip force | 150 mm, 25-120 N | same |
| Measured width range of one cell's RG6 | 1.16-153.17 mm | UR-10e_RG6_stacking `config/rg6_width_calibration.yaml` (a measurement, not a datasheet value) |
| UR10e payload | 12.5 kg | UR10e datasheet (AGENTS.md robotics rules) |
| Finger 60 x 12 x 24 mm | PLACEHOLDER | Mecha `Rg6Tool` default; set the real fingers |
| Gripper mass, friction coefficient | no default | not in the sources |

The TCP has no default because the sources disagree: UR-10e_RG6_stacking uses 241 mm along tool0 z (bracket 51 mm +
grasp frame 190 mm), RG6-URCAP-GH records the OnRobot default single TCP p[0, 0, 0.2786, 0, 0, 1.5708]. Pass the
cell's value to `tcp_transform(tcp_mm, tcp_yaw_deg)`.

## Grasp

Vertical approach against gravity, jaws closing horizontally (along the TCP y axis). For each closing direction (every
`yaw_step_deg`) the contact band is the piece's samples within `grip_depth` (default the finger width) of its top and
within half a finger width of the vertical plane through the centre of mass. Checks per candidate:

- width: object width >= the gripper's smallest width, opening (width + 2 `open_clearance`) <= the stroke;
- force within 25-120 N;
- payload: piece <= 6 kg (force fit) or 10 kg (`form_fit=True`), piece + gripper (when given) <= 12.5 kg; an unknown
  mass (no density in offcut) fails the check;
- friction (2 mu F >= m g) only with `friction` given;
- clearance: no sample of the other material (`obstacles`, e.g. the anchored stock) in the finger paths from the
  approach height down to the band bottom. A wire kerf is far narrower than a finger, so a piece is usually gripped
  across the cut faces only where the fingers have room.

Candidates are ranked: passing first, then the larger smaller contact patch, the smaller centre-of-mass offset.

## Program

`plan_removal(grasp, place_mm, work, robot)`: approach (above the grasp), grasp, retreat, above the place, place,
leave; joint values by the studio's IK from the previous pose. `records` makes lithocam.post records (open, approach,
close, retreat, place, open, leave); `urscript` writes them with each gripper record as a cell I/O PLACEHOLDER comment
plus the OnRobot URCap call `rg_grip(width, force, tool_index=0, blocking=True, ...)` as a comment. The URCap call is
only valid on a pendant with the URCap installed and the tool I/O owned by it (UR-10e_RG6_stacking
`wiki/rg6_control_mechanisms.md`, `wiki/rg6_urcap_hardware_pitfalls.md`).

`moveit_yaml(plans, tcp)`: per waypoint the TCP pose and the tool0 pose in `base_link` (position m, quaternion x y z
w), the joints with the UR joint names, the planner (PTP for joint moves, LIN for linear ones) and the gripper events.
For a MoveGroup / Pilz client on MoveIt 2 mock hardware; no ROS package is needed to write it.

## Checks

`test_pickup.py`: the limits are the recorded datasheet values; grip widths follow the closing direction; a 160 mm
piece, a 7.6 kg piece (force fit), a 150 N force and a low friction are refused, form fit allows the heavy piece; a
3 mm kerf blocks the fingers on that side and the other direction ranks first; a piece freed by a wire cut in an
SdfStock gets a valid grasp; the UR10e solves every waypoint (FK equals the pose), the URScript carries the
placeholders and the URCap comments and reads back the planned joints, the YAML's tool0 is 241 mm above the TCP.
URSim validation (V3) is open.
