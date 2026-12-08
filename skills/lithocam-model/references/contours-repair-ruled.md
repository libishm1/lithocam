# Scan contours, selection repair, the ruled-face file

Full pages: docs/EDGE_DETECT.md ("Scan contours"), docs/SELECTION.md, docs/MODEL_STACK.md. Units are mm.

## Scan contours

```python
rep = s.scan_contours(normal=(0, 0, 1), origin=(0, 0, 0), spacing=20.0,     # planes every 20 mm through the origin
                      cell=1.0, coverage="support", scan="scan.ply")        # a point cloud file
es = s.detect("contours", normal=(0, 0, 1), origin=(0, 0, 0), spacing=20.0)  # the part mesh, sliced exactly
s.select("level40", where={"kind": "section", "offset_mm": 40.0, "closed": True},
         method="contours", normal=(0, 0, 1), origin=(0, 0, 0), spacing=20.0)
```

| Parameter | Meaning | Default |
|---|---|---|
| `normal`, `origin` | the slice plane | none: required |
| `spacing` | distance between parallel planes | one plane |
| `cell` or `stage` | slice grid of a point cloud; a stage gives its T | none: an error for a cloud |
| `coverage` | mm, or `support` (measured from the cloud) | none: an error for a cloud |
| `scan` | `part`, `source` (the stack's scan file) or a file | `part` |

- A vertex farther than `coverage` from every scan point is masked. The contour ends there. It is never closed.
- Read per contour: `closed`, `zero_dev_max_mm`, `masked_length_mm`, `end_gap_mm`. Report them to the owner.
- A section drives `disc_cut`, `engrave` or a boundary only when its plane is normal to z.
- Never raise `coverage` to make a contour close. A gap is where the scan has no data.

## Repair a selection

```python
res = s.resolve_selection("rim")
if not res["ok"]:
    print(res["nearest"], res["ambiguous"])        # show the owner: id, mismatch, moved mm per lost id
    # only after the owner names the id:
    s.repair_selection("rim", candidate=OWNER_CHOSEN_ID)
```

- `repair_selection` without `candidate` applies nothing. An agent never fills `candidate` from the list itself.
- Two equally near candidates (`ambiguous`): the owner must choose between them.
- The record keeps `repairs`: old ids, new ids, distance moved. `simulate` stays refused until it resolves.

## The ruled-face file

- `s.set_ruled_path(PATH)` binds a ruled-face JSON to the current part.
- A stack that changes the triangles clears `Station.ruled_path` (kept in `Station.ruled_cleared`). `wire_ruled`
  and `disc_ruled` then error: "ruled faces must be recomputed for the modelled part".
- FIX: make the faces again for the modelled part, then `s.set_ruled_path(NEW)`.
- `s.restore_ruled_path()` works only when the part is again the geometry the file belongs to. There is no
  override.

## Leftover map (docs/LEFTOVER_MAP.md)

```python
s.simulate("Program1")
s.stock_run("Program1", cell_mm=1.0)                      # the stock cell is the owner's number; no default
m = s.leftover_map("Program1", stage="finish", sample_mm=1.0)
print(m["legend"]); print(m["issues"])
```

- Signed mm on the part: + stock remains, - a gouge. Bands are the tolerance profile's T values only.
- A gouge beyond the tolerance is an error in `m["issues"]` and `s.post` refuses. FIX the toolpath; never widen
  the tolerance or coarsen the stock cell to post.
- After a post read `s.last_leftover_check["message"]`. "no leftover check was run" must be told to the owner.
- `resolves_tolerance` False: the stock cell is coarser than T. Say so to the owner; the map is not a check then.
- Always report the stock cell and the sample spacing with the numbers.
