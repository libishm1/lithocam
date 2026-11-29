# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Three stone parts built from nothing through the model stack's exact B-rep kernel (docs/BREP_WORKER.md):

- a baluster: a profile of lines, an arc and a spline, revolved (brep_revolve);
- a moulding: a cove profile swept along a straight run and a quarter bend (brep_sweep), its top arrises filleted
  (brep_fillet);
- a voussoir: the arch block outline extruded (brep_extrude), its two joint faces drafted (brep_draft).

For each part it writes into OUT_DIR: NAME.step, NAME.brep.json (the body record), NAME_ruled.json (lithocam.ruled's
JSON through the B-rep interface), NAME.png (faces coloured by surface kind) and NAME.report.json (the stack report).

    python brep_stone_parts.py OUT_DIR

Runs where OCP imports (the B-rep backend in this process) or, with LITHOCAM_MODEL_PYTHON set, through the worker.
Needs numpy and Pillow for the pictures, and lithocam on the path (PYTHONPATH = <repo>/python/src).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from render_part import Raster, view_matrix  # noqa: E402

from lithocam import modelstack as MS  # noqa: E402
from lithocam.brep import ruled as BR  # noqa: E402
from lithocam.brep import stack as BS  # noqa: E402

KIND_COLOUR = {"plane": (0.80, 0.78, 0.74), "cylinder": (0.55, 0.70, 0.90), "cone": (0.55, 0.85, 0.65),
               "sphere": (0.95, 0.70, 0.45), "torus": (0.85, 0.55, 0.85), "revolution": (0.95, 0.85, 0.45),
               "extrusion": (0.60, 0.85, 0.85), "bspline": (0.95, 0.55, 0.55), "bezier": (0.95, 0.55, 0.55),
               "offset": (0.70, 0.70, 0.70), "other": (0.50, 0.50, 0.50)}


def baluster():
    prof = [{"line": [[0, 0], [60, 0]]}, {"line": [[60, 0], [60, 40]]}, {"line": [[60, 40], [40, 40]]},
            {"spline": [[40, 40], [52, 90], [55, 140], [42, 220], [28, 280]]}, {"line": [[28, 280], [28, 330]]},
            {"arc": [[28, 330], [40, 345], [28, 360]]}, {"line": [[28, 360], [50, 360]]},
            {"line": [[50, 360], [50, 380]]}, {"line": [[50, 380], [0, 380]]}, {"line": [[0, 380], [0, 0]]}]
    m = MS.Model.primitive("brep_revolve", profile=prof, angle=360.0)
    return m.to_dict()


def moulding():
    prof = [{"line": [[0, 0], [60, 0]]}, {"line": [[60, 0], [60, 15]]},
            {"arc": [[60, 15], [60 - 20 * (1 - math.cos(math.pi / 4)), 15 + 20 * math.sin(math.pi / 4)], [40, 35]]},
            {"line": [[40, 35], [40, 60]]}, {"line": [[40, 60], [0, 60]]}, {"line": [[0, 60], [0, 0]]}]
    r = 300.0
    path = [{"kind": "line", "points": [[0, 0, 0], [400, 0, 0]]},
            {"kind": "arc", "points": [[400, 0, 0], [400 + r * math.sin(math.pi / 4), r - r * math.cos(math.pi / 4), 0],
                                       [400 + r, r, 0]]}]
    m = MS.Model.primitive("brep_sweep", profile=prof, path=path, frenet=False)
    return m.to_dict()


def voussoir():
    r_in, r_out, a0, a1 = 600.0, 850.0, math.radians(78), math.radians(96)
    am = (a0 + a1) / 2

    def pt(r, a):
        return [r * math.cos(a), r * math.sin(a) - 560.0]       # the block near z = 0 for the picture

    prof = [{"line": [pt(r_in, a0), pt(r_out, a0)]}, {"arc": [pt(r_out, a0), pt(r_out, am), pt(r_out, a1)]},
            {"line": [pt(r_out, a1), pt(r_in, a1)]}, {"arc": [pt(r_in, a1), pt(r_in, am), pt(r_in, a0)]}]
    m = MS.Model.primitive("brep_extrude", profile=prof, plane="xz", depth=250.0)
    return m.to_dict()


def faces_where(state, selector):
    b = BS.shared()
    r = b.select_faces(BS.doc_of(state), selector)
    return [] if not r else r.edges


def render(res, out_png: Path, title: str, az=-60.0, el=28.0, size=(900, 640)):
    from PIL import Image, ImageDraw
    b = BS.shared()
    doc = BS.doc_of(res.brep)
    kinds = {}
    for f in sorted(set(res.face_id.tolist())):
        kinds[f] = b.face(doc, f).kind
    tris = res.V[res.F]
    V = view_matrix(az, el)
    R = Raster(tris, V, size)
    img = np.ones((R.H, R.W, 3))
    z = np.full((R.H, R.W), -np.inf)
    T = R.project(tris.reshape(-1, 3)).reshape(-1, 3, 3)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    light = V.T @ np.array([-0.35, 0.55, 0.76])
    shade = 0.35 + 0.65 * np.abs(n @ (light / np.linalg.norm(light)))
    cols = np.array([KIND_COLOUR.get(kinds[f], (0.5, 0.5, 0.5)) for f in res.face_id])
    for t, sh, c in zip(T, shade, cols):
        x0, x1 = max(int(np.floor(t[:, 0].min())), 0), min(int(np.ceil(t[:, 0].max())), R.W - 1)
        y0, y1 = max(int(np.floor(t[:, 1].min())), 0), min(int(np.ceil(t[:, 1].max())), R.H - 1)
        if x1 < x0 or y1 < y0:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        (ax, ay, az_), (bx, by, bz), (cx, cy, cz) = t
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        w0 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / den
        w1 = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / den
        w2 = 1 - w0 - w1
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        zz = w0 * az_ + w1 * bz + w2 * cz
        sub = z[y0:y1 + 1, x0:x1 + 1]
        m &= zz > sub
        sub[m] = zz[m]
        img[y0:y1 + 1, x0:x1 + 1][m] = c * sh
    im = Image.fromarray((img * 255).astype(np.uint8))
    canvas = Image.new("RGB", (size[0], size[1] + 70), (255, 255, 255))
    canvas.paste(im, (0, 70))
    d = ImageDraw.Draw(canvas)
    d.text((10, 6), title, fill=(0, 0, 0))
    x = 10
    counts = {}
    for k in kinds.values():
        counts[k] = counts.get(k, 0) + 1
    for k, nk in sorted(counts.items()):
        c = tuple(int(255 * v) for v in KIND_COLOUR.get(k, (0.5, 0.5, 0.5)))
        d.rectangle([x, 30, x + 14, 44], fill=c, outline=(0, 0, 0))
        d.text((x + 20, 31), "{} ({} faces)".format(k, nk), fill=(0, 0, 0))
        x += 150
    d.text((10, 50), "{} triangles, chord 0.05 mm; colour = B-rep surface kind of each face".format(len(res.F)),
           fill=(80, 80, 80))
    canvas.save(out_png)


def build(name, model, out: Path, az: float = -60.0, el: float = 28.0):
    t0 = time.time()
    res = MS.evaluate(model)
    if res.brep is None:
        raise SystemExit("{}: the stack is not pure B-rep".format(name))
    rep = res.report()
    BS.write_step(res.brep, str(out / (name + ".step")))
    BS.write_record(res.brep, str(out / (name + ".brep.json")))
    ruled = BS.ruled_report(res.brep, {})
    BR.write_json(ruled, str(out / (name + "_ruled.json")))
    render(res, out / (name + ".png"), "{}: exact B-rep from the model stack".format(name), az, el)
    rep["ruled_counts"] = BR.counts(ruled)
    rep["model"] = model
    rep["seconds_total"] = round(time.time() - t0, 2)
    (out / (name + ".report.json")).write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print("PASS {} faces {} triangles {} volume {} ruled {} {:.1f} s".format(
        name, rep["steps"][-1].get("brep_faces"), rep["triangles"], rep["volume_mm3"], rep["ruled_counts"],
        rep["seconds_total"]))
    return res


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 2
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    import importlib.util  # noqa: PLC0415
    if importlib.util.find_spec("OCP") is not None:
        from lithocam.brep import connect  # noqa: PLC0415
        BS.shared(connect("direct"))
    build("baluster", baluster(), out)
    m = moulding()
    first = MS.evaluate(m)
    top = faces_where(first.brep, "normal:0,0,1")
    if not top:
        raise SystemExit("moulding: no top face found")
    m["modifiers"].append({"kind": "brep_fillet", "enabled": True, "label": "arris",
                           "params": {"radius": 3.0, "edges": "face:{}:convex".format(top[0])}})
    build("moulding", m, out, az=120.0, el=30.0)
    v = voussoir()
    v["modifiers"].append({"kind": "brep_draft", "enabled": True, "label": "joints",
                           "params": {"faces": "side:0,1,0", "angle": 2.0, "pull": "0,-1,0", "neutral": "0,0,0"}})
    build("voussoir", v, out, az=-75.0, el=20.0)
    BS.shared().shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
