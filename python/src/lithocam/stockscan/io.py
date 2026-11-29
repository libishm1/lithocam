# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Read a scanned stone (STL, PLY, OBJ) into vertices and faces in millimetres, with the unit STATED.

    scan = read_scan("rock.ply", unit="m")          # the caller states the file's unit: mm, cm, m or inch
    rep = bbox_report(scan, plausible_mm=(150.0, 2500.0))   # thresholds are the caller's; without them, numbers only

The files are parsed by the existing readers of lithocam.scanreg (read_stl, read_obj, read_ply: PLY ascii and
binary little-endian; big-endian is refused there; colours are not read). This module adds the rules of the
scanned-stock route:
- The unit is never guessed. `unit` is required; the coordinates are multiplied by its size in mm (mm 1, cm 10,
  m 1000, inch 25.4 by definition).
- A file without faces (a point cloud) is refused with `ScanReadError` code NO_FACES: this route needs a mesh. The
  cloud route of lithocam.scanblank (load_blank, blank_from_cloud) makes clouds solid; it is a different method.
- STL repeats each corner per facet: corners with bit-identical coordinates are joined (scanreg.weld; no tolerance,
  nothing moves). Near-coincident vertices are left to the health report and `repair.merge_vertices`.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

UNITS_MM: Dict[str, float] = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "inch": 25.4}
_UNIT_ALIASES = {"millimetre": "mm", "millimeter": "mm", "centimetre": "cm", "centimeter": "cm", "metre": "m",
                 "meter": "m", "in": "inch", "inches": "inch"}


class ScanReadError(ValueError):
    """A scan file that cannot become a mesh. `code`: NO_UNIT, BAD_UNIT, NO_FACES, FORMAT, EMPTY, NON_FINITE."""

    def __init__(self, code: str, message: str):
        super().__init__("{}: {}".format(code, message))
        self.code = code
        self.message = message


@dataclass
class ScanMesh:
    V: np.ndarray                       # (n, 3) mm
    F: np.ndarray                       # (m, 3)
    unit: str                           # the unit the caller stated for the file
    path: str = ""
    format: str = ""
    notes: List[str] = field(default_factory=list)
    raw_vertices: int = 0               # vertex records in the file (STL: 3 per facet)
    polygons_split: int = 0             # faces with more than three corners, split into fans

    def as_dict(self) -> dict:
        return {"path": self.path, "format": self.format, "unit_stated": self.unit, "to_mm": UNITS_MM[self.unit],
                "vertices": int(len(self.V)), "faces": int(len(self.F)), "raw_vertex_records": int(self.raw_vertices),
                "polygons_split": int(self.polygons_split),
                "notes": list(self.notes)}


def unit_scale(unit: Optional[str]) -> Tuple[str, float]:
    if unit is None or str(unit).strip() == "":
        raise ScanReadError("NO_UNIT", "state the unit of the file (mm, cm, m or inch); lithocam does not guess it")
    u = str(unit).strip().lower()
    u = _UNIT_ALIASES.get(u, u)
    if u not in UNITS_MM:
        raise ScanReadError("BAD_UNIT", "unit '{}' is not one of mm, cm, m, inch".format(unit))
    return u, UNITS_MM[u]


# ---------------------------------------------------------------- entry point
def read_scan(path, unit: Optional[str]) -> ScanMesh:
    """Read STL, PLY or OBJ; coordinates converted from the stated `unit` to mm."""
    u, s = unit_scale(unit)
    p = Path(path)
    suf = p.suffix.lower()
    notes = []
    polys = 0
    from .. import scanreg
    try:
        if suf == ".stl":
            tris = scanreg.read_stl(p)
            V, F = scanreg.weld(tris)
            fmt, raw = "stl", 3 * len(tris)
            notes.append("STL: {} corner records joined into {} vertices (bit-identical coordinates only)".format(
                raw, len(V)))
        elif suf == ".ply":
            V, F, _ = scanreg.read_ply(p)
            fmt, raw = "ply", 0 if V is None else len(V)
        elif suf == ".obj":
            V, F = scanreg.read_obj(p)
            fmt, raw = "obj", len(V)
        else:
            raise ScanReadError("FORMAT", "unknown suffix '{}': STL, PLY or OBJ".format(suf))
    except ScanReadError:
        raise
    except (ValueError, KeyError, IndexError, struct.error) as e:
        raise ScanReadError("FORMAT", "{}: {}".format(p.name, e))
    if V is None or len(V) == 0:
        raise ScanReadError("EMPTY", "{} has no vertices".format(p.name))
    if F is None or len(F) == 0:
        raise ScanReadError("NO_FACES", "{} has {} points and no faces: a point cloud. The stock needs a mesh; mesh "
                                        "the cloud first (a surface reconstruction), then load the mesh".format(p.name, len(V)))
    if F.min() < 0 or F.max() >= len(V):
        raise ScanReadError("FORMAT", "face index out of range in {}".format(p.name))
    if not np.all(np.isfinite(V)):
        raise ScanReadError("NON_FINITE", "{} has {} non-finite vertex coordinates".format(
            p.name, int((~np.isfinite(V)).sum())))
    return ScanMesh(np.asarray(V, np.float64) * s, np.asarray(F, np.int64), u, str(p), fmt, notes, raw, polys)


def from_arrays(V, F, unit: Optional[str], name: str = "arrays") -> ScanMesh:
    """A mesh given as arrays, with its unit stated like a file."""
    u, s = unit_scale(unit)
    V = np.asarray(V, dtype=np.float64).reshape(-1, 3)
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    if len(V) == 0:
        raise ScanReadError("EMPTY", "no vertices")
    if len(F) == 0:
        raise ScanReadError("NO_FACES", "no faces: a point cloud. The stock needs a mesh")
    if not np.all(np.isfinite(V)):
        raise ScanReadError("NON_FINITE", "non-finite vertex coordinates")
    if F.min() < 0 or F.max() >= len(V):
        raise ScanReadError("FORMAT", "face index out of range")
    return ScanMesh(V * s, F, u, name, "arrays")


def bbox_report(scan: ScanMesh, plausible_mm: Optional[Sequence[float]] = None) -> dict:
    """Bounding box in mm and in the stated unit. `plausible_mm` = (smallest, largest) extent the caller expects for
    a stone on the cell; when given, each extent outside it gives a warning naming the unit factors that would bring
    the largest extent inside. Without it there is no warning (no built-in threshold)."""
    lo, hi = scan.V.min(0), scan.V.max(0)
    ext = hi - lo
    s = UNITS_MM[scan.unit]
    rep = {"unit_stated": scan.unit, "min_mm": lo.tolist(), "max_mm": hi.tolist(), "extent_mm": ext.tolist(),
           "extent_in_stated_unit": (ext / s).tolist(), "thresholds_mm": None, "warnings": []}
    if plausible_mm is not None:
        a, b = float(plausible_mm[0]), float(plausible_mm[1])
        rep["thresholds_mm"] = [a, b]
        big = float(ext.max())
        if big < a or big > b:
            alts = []
            for other, so in UNITS_MM.items():
                if other == scan.unit:
                    continue
                e = big / s * so
                if a <= e <= b:
                    alts.append("{} (largest extent {:.1f} mm)".format(other, e))
            rep["warnings"].append("largest extent {:.3f} mm is outside the stated plausible range {:.1f} .. {:.1f} mm "
                                   "for a stone on this cell; check the unit '{}'{}".format(
                                       big, a, b, scan.unit, "; it fits if the file is in " + " or ".join(alts) if alts else ""))
    return rep


def write_ply(path, V, F, binary: bool = True) -> None:
    """Write a triangle mesh as PLY (used for working copies; coordinates as given)."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    head = ("ply\nformat {} 1.0\nelement vertex {}\nproperty double x\nproperty double y\nproperty double z\n"
            "element face {}\nproperty list uchar int vertex_indices\nend_header\n").format(
        "binary_little_endian" if binary else "ascii", len(V), len(F))
    with open(path, "wb") as f:
        f.write(head.encode("ascii"))
        if binary:
            f.write(V.astype("<f8").tobytes())
            rec = np.zeros(len(F), dtype=[("c", "u1"), ("i", "<i4", 3)])
            rec["c"] = 3
            rec["i"] = F
            f.write(rec.tobytes())
        else:
            for v in V:
                f.write("{:.9g} {:.9g} {:.9g}\n".format(*v).encode())
            for t in F:
                f.write("3 {} {} {}\n".format(*t).encode())


def write_stl(path, V, F) -> None:
    V = np.asarray(V, np.float64)
    T = V[np.asarray(F, np.int64)]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 0, n / np.where(ln > 0, ln, 1), 0)
    rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, T
    with open(path, "wb") as f:
        f.write(b"lithocam stockscan".ljust(80, b" "))
        f.write(np.uint32(len(T)).tobytes())
        f.write(rec.tobytes())


def write_obj(path, V, F) -> None:
    with open(path, "w", encoding="ascii") as f:
        for v in np.asarray(V, float):
            f.write("v {:.9g} {:.9g} {:.9g}\n".format(*v))
        for t in np.asarray(F, np.int64) + 1:
            f.write("f {} {} {}\n".format(*t))
