# Part modelling

Status on 2026-11-21. Parts come from:

- an STL in mm with z up (`Session.load_part`);
- a height-field `.npz` (`heights`, `width_mm`, `relief_mm`, optionally `base_mm`);
- a model stack (`Session.model`): primitives, booleans, cuts, arrays, offsets, shells, scan sources. See the skill
  `lithocam-model` and docs/MODEL_STACK.md;
- a B-rep recipe run in a separate interpreter (docs/PART_MODELLING.md) for fillets, chamfers, lofts and sweeps.
  The model stack has none of these.
