# Leftover colour map

Date: 2026-11-21. Status: implemented, tested headless and offscreen on a synthetic block. Not yet visually
validated by the owner. Not run on the statue. No timing taken.

The stock left on the part after a stock simulation, shown as colours on the part. The user sees where material
remains and where a cut went into the part.

| Piece | Where |
|---|---|
| Values, bands, legend, issues | `python/src/lithocam/leftovermap.py` |
| Headless: `Session.stock_run`, `Session.leftover_map` | `python/src/lithocam/studio/model_api.py` |
| Studio: the "Leftover map" box, the Leftover tab, Issues rows | `python/src/lithocam/studio/app.py` |
| Tests | `python/tests/test_leftovermap.py` |

## The value

The stock simulation (`studio.process.simulate_stock`) keeps a signed distance grid, `SdfStock`: negative inside
the material, in mm. The leftover at a point p of the part surface is `-stock(p)`, read by trilinear
interpolation.

- Positive: stock remains. The value is the distance from p to the stock surface.
- Negative: a gouge. The value is how deep the cutter went into the part.
- The grid is clamped at `band x cell` (3 cells by default). A reading at the clamp means "at least that much".
  It gets its own band. It is never put in a band it may exceed. A gouge deeper than the clamp reads as the clamp
  too (`max_gouge_is_clamped`).
- A sample outside the grid has no value: band "no stock data", with a warning.
- The value is as good as the grid: about one stock cell.

## Samples

The part's own vertices, or with `sample_mm` the triangles split at their edge midpoints until no edge is longer.
There is no default spacing in the headless call. The result states the spacing it has: median and longest edge.
The studio samples at the stock cell, because the map cannot show anything finer than the grid it is read from.

## Bands

Fixed. Every band edge is a machining tolerance T of the tolerance profile (docs/TOLERANCE.md). No other threshold
exists. The caller names the stage; there is no default stage. With the suggested profile and stage `finish`:

| Band | Range | Colour |
|---|---|---|
| gouge beyond tolerance | value < -0.3 mm | magenta, used for nothing else |
| within tolerance | -0.3 to +0.3 mm | green |
| stock up to the semi tolerance | 0.3 to 1 mm | light blue |
| stock up to the rough tolerance | 1 to 2 mm | blue |
| stock above the coarsest tolerance | above 2 mm | dark blue |
| stock at least the clamp | a clamped reading | darkest blue |
| no stock data | outside the grid | grey |

A stage with no coarser stage in the profile (rough) has no steps: gouge, within, above.

A triangle counts, for the area share, in the band of its worst corner (the lowest value).

## What it is not

When the stock cell is coarser than the stage's T the map cannot confirm that stage. The legend then says
"NOT A CHECK AT THIS STAGE" and a warning is listed (`LEFTOVER_CELL_COARSE`). A map on a 2 mm cell is a picture
of where stock remains. It is not a finish check.

## Issues

- `LEFTOVER_GOUGE`, error: a gouge beyond the tolerance. The message gives the depth, the limit, the area, the
  stock cell and the sample spacing.
- `LEFTOVER_CELL_COARSE`, warning: see above.
- `LEFTOVER_NO_DATA`, warning: samples outside the stock grid.

The studio lists them in the Issues tab. They do not replace the posted-chord gouge gate (CHORD_GOUGE), which
checks every posted move exactly.

## Post gate (added 2026-11-22)

A gouge beyond the stage tolerance blocks posting. `leftovermap.post_gate(map)` gives the verdict; `Session.post`
and the studio's Post apply it. No flag overrides it.

| Case | Posting | What is said |
|---|---|---|
| The current map shows a gouge beyond T, on a cell that resolves T | refused | the depth, the limit, the area, the stock cell, the sample spacing |
| The current map shows none, on a cell that resolves T | not blocked | "leftover check passed" with the stage, the cell and the spacing |
| No stock run, or no map made from it | not blocked by this gate | "no leftover check was run" |
| The stock run is stale (station, program or plan changed) | not blocked by this gate | "no leftover check was run", and that the run is stale |
| The stock cell is coarser than T | not blocked by this gate | "no leftover check was run": the map is not a check; a gouge it shows is named as unconfirmed |

The other post gates stand in every case. Headless the verdict of the last post is in
`Session.last_leftover_check`; `Session.leftover_check(program)` gives it without posting. In the studio the map
on screen belongs to the generated program (a new Generate clears it); the verdict is written to the log at Post.

## Headless

```python
r = s.simulate("Program1")
s.stock_run("Program1", cell_mm=1.0)                    # the stock grid cell is the caller's; no default
m = s.leftover_map("Program1", stage="finish", sample_mm=1.0)
m["max_leftover_mm"], m["max_gouge_mm"], m["bands"], m["issues"], m["legend"]
m["values"]                                         # (triangles, 3) signed mm at every triangle corner
m["triangles"]                                      # (triangles, 3, 3) the sample triangles, mm, part frame
```

Without a stock run for the program: `ApiError` "no stock run for program ...". After the station or the program
changed: `ApiError` "stale".

## Studio

1. Generate the program. Tick **Stock**.
2. Choose a stage in **Leftover map** on the toolbar. Nothing is preselected.
3. The part is drawn in the band colours. The cut stock and the plain part are hidden while the map is on.
4. The **Leftover** tab holds the legend: the stage and its T, the stock cell, the sample spacing, the clamp, the
   bands with their area share, the largest leftover and the deepest gouge.
5. A gouge beyond the tolerance is an error row in Issues.

Without a stock run the box says so in the log and the legend, and draws nothing. Clearing the stock run removes
the map.

## Measured

Synthetic block, `python/tests/test_leftovermap.py`: a 100 x 60 x 40 mm part, 3 mm of stock on its top, a 6 mm
ball groove 1 mm into the part. Stock cell 0.5 mm, samples every 2 mm.

- Leftover on the flat top: 3.0 mm within 0.05 mm.
- Groove centre line: -1.0 mm within 0.1 mm.
- Sides cut to size: 0 within 0.05 mm.

## Limits

- The stock grid's distance is exact near the stock surface and a bound farther in. Read the map near zero; far
  from zero trust the band, not the digit.
- The map is of the final stock. It does not follow the time slider.
- A turntable program: the stock grid is in the part frame, as the part is. Not tested with a turntable here.
- Offscreen on Windows the 3D view draws nothing; the map was checked as overlay data and in a drawn figure.
- A fine sample spacing on a large part is refused above `finestock.max_voxels()` triangles.
