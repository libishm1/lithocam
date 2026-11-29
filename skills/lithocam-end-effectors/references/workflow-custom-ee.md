# Workflow: a custom end effector (large models)

1. **Get the drawing.** Ask the owner for the maker's drawing or measured sizes and the mass with its centre of
   gravity. Without them, build the file with `null` mass and say that the KRL and RAPID posts will refuse it.
2. **Start from a file.** Use `skills/lithocam-end-effectors/examples/my_spindle.json`, or export the nearest
   preset (`endeffector.from_spindle(spindles.PRESETS[key])` or `endeffector.from_bow(robot)`), then write it with
   `endeffector.write`.
3. **Model the bodies.**
   - Plate, body and nose as cylinders or boxes along the flange z axis.
   - Use a closed mesh (`shape: mesh`, `file`, `scale`) only when primitives cannot hold the shape.
   - Mark only the cutting part `cutting`.
4. **Frames.**
   - Spindles: `spindle.collet_frame` is the collet face. The cutter's stickout is added by the tool.
   - Wire saws: give `wire.guide_a`, `guide_b` and `travel`, and the wire diameter when known.
5. **Check.**
   - `lc_check.py ee FILE --robot R` must PASS.
   - Then run `ee_custom.py --set EE_FILE=FILE --set ROBOT=R`. Its self test must show `home free = True`.
   - Contact pairs over the sampled wrist poses are normal for long tools. They name the wrist angles the planner
     must avoid. A pair at home is a modelling error.
6. **Plan.** Mount the file on the station (`s.station.end_effector`), plan a real operation with collisions, and
   run `lc_check.py station`.
7. **Hand over.** Report the file, the check lines, the self-test pairs and the open values (mass, centre of
   gravity). Ask for the check by eye in the studio: the tool is drawn and its collision bodies can be shown.

Never place bodies to dodge a collision report. Move a body only when the drawing says it is there.
