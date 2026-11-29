# Time and cost estimate across routes

One part can be cut by wire, disc, milling, printing (for cast or printed stone), drawing or chisel. lithocam estimates
the time of each program from its posted records and the cost from the rates you give, and ranks the routes.

| Piece | Where |
|---|---|
| Estimator, routes, Markdown table | `python/src/lithocam/estimate.py` |
| Time laws (trapezoid, synchronised trapezoid, UR movej, quintic) | `python/src/lithocam/timelaw.py` |
| API: `Session.estimate`, `api.compare_routes` | `studio/stone_api.py` |
| Tests | `python/tests/test_estimate.py` |

## Time

The input is the record stream of an expanded program (`Session.simulate(...).expansion.records`), the same for every
route.

- `movej`: the controller's trapezoid on the leading joint (`timelaw.movej_time`, Lynch and Park 2017, Modern
  Robotics, section 9.2) at the posted joint speed and acceleration. A 90 deg move at 1 rad/s and 1 rad/s2 takes
  pi/2 + 1 s.
- `movel`: consecutive linear moves at one speed form a run. Two bounds:
  - blended (lower): the run is one trapezoid over its length (the controller blends through every point);
  - stop-and-go (upper): every move is its own trapezoid.
  Every move also takes at least its largest joint step over the joint speed and, when the table turns with it (E1),
  its table step over the E1 speed.
- dwell and timed pauses: their seconds.

### Corners, tool rotation and joint rates (2026-11-14, from the Pilz comparison)

- Corner speed (`Limits.corner_speed`, on by default): a blend of radius r at a corner that turns the path by theta
  is an arc of radius rho = r / tan(theta / 2); the speed on it is at most sqrt(a_lin rho), and with
  `corner_joint_accel` also the joint limit over the arc. r = 0 is an exact stop. The radius is the record's "r",
  else `blend_mm` (what the post writes: UR10e 0.5 mm, KUKA and ABB cells exact stop), else `link_blend_mm` on links.
  `assign_blends(recs, cut_mm, link_mm)` writes per-move radii (40 % rule of `post.blend_radii`);
  `LINK_BLEND_EXAMPLE_MM` (20 mm) is an example, not a controller default.
- Tool rotation (`Limits.rot_speed`, rad/s, off by default): a linear move counts the longer of its translation and
  its rotation as an arc of radius v / rot_speed (`timelaw.lin_time`).
- Joint rates: `lithocam.ratecheck` checks a timed joint path sample by sample against the joint velocity and
  acceleration limits and stretches time locally where one binds (`slow_down`; `check_records` on a record stream
  lowers "v" on the slowed moves). Joint velocities come from the cell URDF; URDFs carry no acceleration, so
  `robot_limits` uses a given value or a marked example (3 rad/s2).
- URSim (UR10e e-Series 5.26, link up 150 / across 400 / down 150 mm at 250 mm/s, 0.5 m/s2): corners-only link with
  0.5 mm blends, corner speed 15.3 mm/s measured vs 15.8 estimated, link 4.18 s measured vs 4.18 s estimated (3.30 s
  before the corner speed); 20 mm blends, 99.9 vs 100 mm/s, 3.70 vs 3.66 s. With the link posted as samples every
  5 mm the controller never exceeds 41 mm/s (27 at 2.5 mm, 61 at 10 mm, 90 at 20 mm, 148 at 50 mm) and the link
  takes 23.1 s: the estimator does not model this cap of the controller on short blended moves.

`Limits` defaults are the values lithocam's URScript writer posts when a program sets none (joint acceleration
1 rad/s2, linear acceleration 0.5 m/s2, joint speed scale 1 rad/s, half of it for joint moves, 100 mm/s linear); set
the controller's own. The E1 speed comes from the station's table settings when they give one.

## Events

Tool changes, table indexes (operator or PLC), operator stops, spindle starts and process switches are counted. Each
takes time only with a duration in `Events` (tool_change_s, index_s, stop_s, spindle_start_s, setup_s); otherwise the
estimate lists it as untimed. lithocam has no sourced duration for any of them.

## Cost

Only from `Rates` you give: machine time per hour (on the blended total), operator time per hour (on the timed
events), tool wear per metre of cutting path per tool id, power (kW) times energy price, fixed items (a blank,
transport). A line without its rate is listed under `not_costed`. No rate is built in.

## Routes

`compare({"wire": recs, "disc": recs, ...})` or `api.compare_routes(session, {"wire": "WireProgram", ...})` returns
the estimates fastest first and a Markdown table (time range, cut and link length, events, cost, untimed and
not-costed items).

## Limits of the model

Neither law limits jerk; a controller's blending and look-ahead differ from both bounds; the cutting speed of a wire
or disc is the posted feed, not a removal-rate model. The route and time-law studies named in the gap audit
(doi 10.1038/s41598-025-92941-6; doi 10.3390/pr10040695; doi 10.52842/conf.acadia.2014.579) were not read in full for
this module and are not reproduced: lithocam has no measured job of the same part on several routes. Calibrate with a measured job before trusting
absolute times.

## Checks

`test_estimate.py`: the 90 deg move is the trapezoid within 1 % and a short move the triangle; a linear run is one
trapezoid (blended) and ten (stop-and-go); joint and E1 limits slow a linear move; events stay untimed and costs
absent without values; given durations and rates give the expected seconds and cost lines; routes rank by time; the
API estimates a program and compares two.
