# Edge rules: chipping-driven chamfers, lead-in and lead-out arcs

| Piece | Where |
|---|---|
| Chipping rows, formulas, width rules, lead arcs | `python/src/lithocam/edge_rules.py` |
| Chamfer check and lead arcs in the studio | `studio/stone_ops.py` (wraps `chamfer`, `face`, `rough_plane`, `raster`, `waterline`, `steep_shallow`); parameters in `studio/stone_steps.py` |
| Tests | `python/tests/test_edge_rules.py` |

## Chamfer width from measured chipping

Source: Galos M, Gyurika IG (2014), Quality measuring numbers of milled edges of granite surfaces, Periodica
Polytechnica Civil Engineering 58(2) 121-129, doi 10.3311/PPci.2158 (Creative Commons Attribution). The paper defines:

- maximal edge chipping depth Mmax = max over the chips of the depths measured on the two faces of the edge (Eq. 5),
  "suitable for defining the minimally needed rounding radius";
- average edge chipping rate Mavg = 4 sum(V) / (pi L), the chipped volume over a 1 mm quarter cylinder (Eq. 4);
- the tapered shell V = pi a b h / 6 as the chip's replacement body (Eq. 6), within 3 % of the scanned volumes.

Sourced rows only. `CHIP_ROWS["galos2014_G1"]` holds the seven chips of their Table 1 (Gallio Farfalla granite, up-cut
face milling with a 100 mm, 22-segment face mill at 188 m/min, 1 mm deep): Mmax = 2.1522 mm. Their Table 2 mean
volumes of all eight surfaces are in `MEAN_VOLUMES`; they carry no depth and set no width. No other stone, tool or
speed is assumed: measure Mmax on your own test edge and give it to the step.

Chamfer step parameters: `chip_depth` (measured Mmax, mm; 0 = no check), `chip_row` (a sourced row instead),
`chip_rule`:

- `mmax` (the paper): each chamfer leg at least Mmax; the top width is max(Mmax, Mmax tan(half angle)).
- `shell` (derived here from the paper's replacement body): the chip's cross-section is a quarter ellipse with
  semi-axes a and b on the two faces; it lies inside a chamfer with legs w and v when (a/w)^2 + (b/v)^2 <= 1, so
  w >= sqrt(a^2 + (b tan t)^2) per chip. Stricter than `mmax`; needs the chips, not only Mmax.

A width below the rule's value refuses the step with the numbers in the message.

## Lead-in and lead-out arcs

A robot marble-milling study removed the edge chipping it saw with vertical entries by entering and leaving
tangentially (Pappos and Symeonidou 2026, Digital Marble, eCAADe 2026, doi 10.52842/conf.ecaade.2026.2.555; no
numbers reported). The milling steps take `lead_arc` (mm radius, 0 = off):

- the plunge at a pass start moves to the start of a horizontal quarter arc that ends tangent to the pass; the rapids
  above move with it;
- after the pass end a mirrored quarter arc leaves tangentially, and the retract moves to its end;
- every arc point must lie at or above the part's drop-cutter height (plus the step's allowance) and above the stock
  bottom. The preferred side is tried, then the other, then half and a quarter of the radius; otherwise the pass keeps
  its plunge and the report (`stone_ops.REPORTS[step]`) counts it.

The arcs are at the pass height, so on a z-level pass they stay on that level. A skim link between passes (cam.py)
moves its ends to the arc ends; the skim height was computed for the original link, a difference of at most the arc
radius in plan.

## Checks

`test_edge_rules.py`: Table 1 tapered-shell volumes and the 98.97 % ratio reproduce; Mmax = 2.1522 mm; widths below
the rule are refused; arcs are tangent (last chord along the pass), move the plunge and rapids, avoid a wall by
switching sides, keep the plunge when nothing fits; on a dome slab the face, raster, z-level and waterline steps with
arcs add no gouge and stay above the floor; the studio chamfer refuses a width below a measured chip depth.
