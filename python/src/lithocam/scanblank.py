# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported in part from Frahan StonePack (same author), relicensed under Apache-2.0 by the author: the streaming voxel
# downsampler (StreamingCloudReader, VoxelGridSink), the LAS reader's scope (LazCloudReader) and the marker reader
# (MarkerFileReader). The LAS and E57 decoders are new (numpy only).
"""A scanned blank as the stock: read a scan of an irregular block, clean it, make it a solid (SdfStock) and fit the
design inside it.

Readers (no package beyond numpy):
  * every lithocam.scanreg format (STL, OBJ, PLY, GLB, XYZ, PTS, CSV, TXT);
  * LAS 1.0-1.4, point formats 0-10, uncompressed: X, Y, Z (int32) x scale + offset from the header. LAZ (compressed
    LAS) is refused with a message: it needs a LAZ decoder (lazrs, Apache-2.0/MIT, or LASzip, LGPL), not bundled;
  * E57 (ASTM E2807): the XML section, every data3D scan, cartesian or spherical coordinates stored as Float or
    ScaledInteger / Integer with the bitpack codec, the scan pose applied, invalid points dropped. Pages are read
    with their CRC words skipped; the CRC is not checked. Other codecs are refused;
  * marker / ground-control files (Frahan MarkerFileReader): CSV 'label, wx, wy, wz[, mx, my, mz]', Metashape DXF
    POINT entities, Metashape chunk XML <markers>; `marker_transform` fits the rigid (or similarity) transform.
Streaming: `stream_cloud` reads PLY, XYZ-like text, LAS and E57 in chunks and folds the points into a voxel grid as
they arrive (one centroid per occupied voxel; Frahan VoxelGridSink), so memory grows with the occupied voxels, not
the point count.

Cleaning (`clean`): statistical outliers (mean distance to the k nearest neighbours above mean + std_ratio x std;
Rusu et al. 2008, doi 10.1016/j.robot.2008.08.005), radius outliers (fewer than min_neighbours within radius) and small
components (connected pieces of the voxelised cloud below a share of the largest).

Solid (`Blank`): a closed mesh becomes an SdfStock directly (SdfStock.from_mesh). A cloud becomes one by default
through lithocam.pointsdf.sdf_stock ("pat": the signed distance of the points themselves, `floor_z` closing an open
scan as a box cut). The voxel routes remain: the cloud is voxelised at `cell` and the inside found by "closing"
(dilate the shell `close` cells, flood the outside from the grid border, the rest is solid, erode back) or "columns"
(each vertical column solid between its lowest and highest shell voxel, or from `floor_z` up: a block scanned from
above standing on the ground; the fallback of "pat", with a warning: it loses volume where the scan is sparser than
the cell). Their narrow-band distance is the city-block voxel distance within the band (sign exact, magnitude
approximate to a cell).

Fit (`fit`): a rigid placement of the design inside the blank that maximises the fit margin, the smallest signed
clearance of the design to the blank surface (+ inside), also against given joint or vein planes (the design must
stay on one side of each plane, `plane_clearance` mm away). Starts: 24 axis-aligned rotations of the design's
principal frame onto the blank's (or 12 turns about the up axis when `up` is fixed), each refined by a pattern search
on a distance grid; the best is re-measured exactly on every design vertex (nearest-sample distance, sign from the
solid). `margin` per vertex is the margin map. The result is a local optimum of a non-smooth objective; a negative
margin means the design does not fit in any placement tried.
"""
from __future__ import annotations

import math
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from . import scanreg
from . import surfcompare as sc
from .sdfstock import SdfStock

TEXT_SUFFIXES = (".xyz", ".pts", ".csv", ".txt", ".asc")


# ---------------------------------------------------------------- streamed voxel downsampling
class VoxelSink:
    """Running centroid per occupied voxel (Frahan VoxelGridSink); voxel <= 0 keeps every point."""

    def __init__(self, voxel: float = 0.0):
        self.voxel = float(voxel or 0.0)
        self.n_in = 0
        self.lo = np.full(3, np.inf)
        self.hi = np.full(3, -np.inf)
        self._keys = np.zeros((0, 3), np.int64)
        self._sum = np.zeros((0, 3))
        self._cnt = np.zeros(0, np.int64)
        self._raw: List[np.ndarray] = []

    def add(self, P: np.ndarray):
        P = np.asarray(P, float).reshape(-1, 3)
        P = P[np.all(np.isfinite(P), axis=1)]
        if not len(P):
            return
        self.n_in += len(P)
        self.lo = np.minimum(self.lo, P.min(0))
        self.hi = np.maximum(self.hi, P.max(0))
        if self.voxel <= 0:
            self._raw.append(P)
            return
        K = np.floor(P / self.voxel).astype(np.int64)
        K = np.vstack([self._keys, K])
        S = np.vstack([self._sum, P])
        C = np.concatenate([self._cnt, np.ones(len(P), np.int64)])
        u, inv = np.unique(K, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        s = np.zeros((len(u), 3))
        np.add.at(s, inv, S)
        self._keys, self._sum, self._cnt = u, s, np.bincount(inv, weights=C, minlength=len(u)).astype(np.int64)

    def points(self) -> np.ndarray:
        if self.voxel <= 0:
            return np.vstack(self._raw) if self._raw else np.zeros((0, 3))
        return self._sum / self._cnt[:, None]

    def info(self) -> Dict[str, object]:
        return {"points_in": int(self.n_in), "points_out": int(len(self.points())), "voxel_mm": self.voxel,
                "bbox_min": self.lo.tolist(), "bbox_max": self.hi.tolist()}


# ---------------------------------------------------------------- LAS
def las_header(path) -> Dict[str, object]:
    b = Path(path).open("rb").read(375)
    if b[:4] != b"LASF":
        raise ValueError("{}: not a LAS file (no LASF signature)".format(Path(path).name))
    vmaj, vmin = b[24], b[25]
    hsize, = struct.unpack_from("<H", b, 94)
    off, = struct.unpack_from("<I", b, 96)
    fmt = b[104]
    rlen, = struct.unpack_from("<H", b, 105)
    n, = struct.unpack_from("<I", b, 107)
    scale = struct.unpack_from("<3d", b, 131)
    offset = struct.unpack_from("<3d", b, 155)
    if vmin >= 4 and hsize >= 375:
        n64, = struct.unpack_from("<Q", b, 247)
        n = n64 or n
    return {"version": "{}.{}".format(vmaj, vmin), "offset": off, "format": fmt & 0x3F, "compressed": bool(fmt & 0xC0),
            "record_length": rlen, "count": int(n), "scale": scale, "offset_xyz": offset}


def iter_las(path, chunk: int = 1_000_000) -> Iterator[np.ndarray]:
    h = las_header(path)
    if h["compressed"] or str(path).lower().endswith(".laz"):
        raise ValueError("{}: LAZ (compressed LAS) needs a LAZ decoder (lazrs, Apache-2.0/MIT; or LASzip, LGPL) that "
                         "lithocam does not bundle. Convert it to LAS or PLY first (PDAL: pdal translate in.laz "
                         "out.las; CloudCompare; las2las)".format(Path(path).name))
    if h["format"] > 10:
        raise ValueError("{}: LAS point format {} is not defined".format(Path(path).name, h["format"]))
    dt = np.dtype([("xyz", "<i4", (3,)), ("rest", "V{}".format(h["record_length"] - 12))])
    mm = np.memmap(path, dtype=dt, mode="r", offset=h["offset"], shape=(h["count"],))
    s, o = np.asarray(h["scale"]), np.asarray(h["offset_xyz"])
    for a in range(0, h["count"], chunk):
        yield mm["xyz"][a:a + chunk].astype(float) * s + o


def read_las(path, voxel: float = 0.0) -> Tuple[np.ndarray, Dict[str, object]]:
    sink = VoxelSink(voxel)
    for P in iter_las(path):
        sink.add(P)
    return sink.points(), dict(sink.info(), **{"format": "LAS " + las_header(path)["version"]})


# ---------------------------------------------------------------- E57
class _E57:
    def __init__(self, path):
        self.f = open(path, "rb")
        h = self.f.read(48)
        sig, self.major, self.minor, self.length, xoff, xlen, self.page = struct.unpack("<8sIIQQQQ", h)
        if sig != b"ASTM-E57":
            raise ValueError("{}: not an E57 file".format(Path(path).name))
        self.root = ET.fromstring(self.read(xoff, xlen).decode("utf-8"))

    def read(self, phys: int, n: int) -> bytes:
        """n logical bytes from a physical offset (each page ends with a 4-byte CRC, skipped)."""
        out = bytearray()
        pos, data = int(phys), self.page - 4
        while len(out) < n:
            pg = pos // self.page * self.page
            start = pos - pg
            if start >= data:
                pos = pg + self.page
                continue
            self.f.seek(pos)
            take = min(data - start, n - len(out))
            out += self.f.read(take)
            pos = pg + self.page
        return bytes(out)

    def advance(self, phys: int, n: int) -> int:
        """Physical offset n logical bytes after `phys`."""
        data = self.page - 4
        pg, start = divmod(int(phys), self.page)
        lg = pg * data + start + n
        q, r = divmod(lg, data)
        return q * self.page + r

    def close(self):
        self.f.close()


def _tag(e) -> str:
    return e.tag.split("}")[-1]


def _child(e, name):
    for c in e:
        if _tag(c) == name:
            return c
    return None


def _num(e, default=0.0) -> float:
    return float(e.text) if e is not None and e.text and e.text.strip() else default


def _fields(proto) -> List[Dict[str, object]]:
    out = []
    for c in proto:
        t = c.get("type")
        f = {"name": _tag(c), "type": t}
        if t == "Float":
            f["bytes"] = 4 if c.get("precision") == "single" else 8
        elif t in ("Integer", "ScaledInteger"):
            lo, hi = int(c.get("minimum", "0")), int(c.get("maximum", "0"))
            f.update(min=lo, bits=int(math.ceil(math.log2(hi - lo + 1))) if hi > lo else 0,
                     scale=float(c.get("scale", "1")), offset=float(c.get("offset", "0")))
        else:
            raise ValueError("E57 field {} of type {} is not read".format(f["name"], t))
        out.append(f)
    return out


def _unpack_bits(buf: bytes, bits: int, count: int, bit0: int = 0) -> np.ndarray:
    """count values of `bits` bits, LSB first, from a little-endian bit stream starting at bit0."""
    if bits == 0:
        return np.zeros(count, np.int64)
    a = np.frombuffer(buf, np.uint8)
    pos = bit0 + bits * np.arange(count, dtype=np.int64)
    byte = pos >> 3
    sh = (pos & 7).astype(np.uint64)
    nb = (bits + 7 + 7) // 8                                     # bytes that can hold the value at any shift
    pad = np.concatenate([a, np.zeros(nb + 8, np.uint8)])
    v = np.zeros(count, np.uint64)
    for k in range(min(nb, 8)):
        v |= pad[byte + k].astype(np.uint64) << np.uint64(8 * k)
    v >>= sh
    if bits < 64:
        v &= np.uint64((1 << bits) - 1)
    if nb > 8:                                                   # 57..64 bit values shifted past one word
        hi = pad[byte + 8].astype(np.uint64)
        v |= (hi << (np.uint64(64) - sh)) & np.where(sh > 0, np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64(0))
    return v.astype(np.int64)


def _decode(f, raw: bytes, count: int) -> Tuple[np.ndarray, int]:
    """(values, bytes used) of `count` records of field f from its concatenated bytestream."""
    if f["type"] == "Float":
        n = f["bytes"]
        return np.frombuffer(raw[:n * count], "<f4" if n == 4 else "<f8", count).astype(float), n * count
    v = _unpack_bits(raw, f["bits"], count) + f["min"]
    if f["type"] == "ScaledInteger":
        v = v * f["scale"] + f["offset"]
    return v.astype(float), (f["bits"] * count + 7) // 8


def _quat(w, x, y, z) -> np.ndarray:
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def e57_scans(path) -> List[Dict[str, object]]:
    """Scans of an E57 file: name, record count, fields, pose (4x4), cartesian bounds."""
    e = _E57(path)
    try:
        return [_scan_info(s) for s in _data3d(e)]
    finally:
        e.close()


def _data3d(e):
    d = _child(e.root, "data3D")
    return [] if d is None else list(d)


def _scan_info(s) -> Dict[str, object]:
    pts = _child(s, "points")
    if pts is None or pts.get("type") != "CompressedVector":
        raise ValueError("E57 scan without a points CompressedVector")
    T = np.eye(4)
    pose = _child(s, "pose")
    if pose is not None:
        r, t = _child(pose, "rotation"), _child(pose, "translation")
        if r is not None:
            T[:3, :3] = _quat(*[_num(_child(r, k), 1.0 if k == "w" else 0.0) for k in "wxyz"])
        if t is not None:
            T[:3, 3] = [_num(_child(t, k)) for k in "xyz"]
    codecs = _child(pts, "codecs")
    if codecs is not None and len(codecs):
        raise ValueError("E57 codecs other than bitpack are not read")
    nm = _child(s, "name")
    cb = _child(s, "cartesianBounds")
    bounds = None if cb is None else [[_num(_child(cb, k + "Minimum")) for k in "xyz"],
                                      [_num(_child(cb, k + "Maximum")) for k in "xyz"]]
    return {"name": (nm.text or "") if nm is not None else "", "records": int(pts.get("recordCount", "0")),
            "offset": int(pts.get("fileOffset", "0")), "fields": _fields(_child(pts, "prototype")), "pose": T,
            "bounds": bounds}


def iter_e57(path, scans: Optional[Sequence[int]] = None, apply_pose: bool = True, max_points: int = 0,
             columns: bool = False) -> Iterator[np.ndarray]:
    """Points (n, 3) in the file's units (E57: metres), packet by packet. columns=True yields dicts of every field."""
    e = _E57(path)
    try:
        for si, s in enumerate(_data3d(e)):
            if scans is not None and si not in scans:
                continue
            info = _scan_info(s)
            fl = info["fields"]
            names = [f["name"] for f in fl]
            cart = all(k in names for k in ("cartesianX", "cartesianY", "cartesianZ"))
            sph = all(k in names for k in ("sphericalRange", "sphericalAzimuth", "sphericalElevation"))
            if not (cart or sph or columns):
                raise ValueError("E57 scan {} has no cartesian or spherical coordinates".format(si))
            sec = e.read(info["offset"], 32)
            if sec[0] != 1:
                raise ValueError("E57 scan {}: not a compressed vector section".format(si))
            _, data_off, _ = struct.unpack_from("<QQQ", sec, 8)
            pos, left, done = int(data_off), info["records"], 0
            carry = [b""] * len(fl)
            bit0 = [0] * len(fl)                      # bit offset into carry of an integer field
            got = [0] * len(fl)                       # records decoded per field (they may run ahead of each other)
            vals: List[List[np.ndarray]] = [[] for _ in fl]
            while left > 0:
                hd = e.read(pos, 6)
                ptype, _, lm1, nstreams = struct.unpack("<BBHH", hd)
                plen = lm1 + 1
                if ptype == 1:
                    body = e.read(pos, plen)
                    lens = struct.unpack_from("<{}H".format(nstreams), body, 6)
                    off = 6 + 2 * nstreams
                    for k, f in enumerate(fl):
                        carry[k] += body[off:off + lens[k]]
                        off += lens[k]
                        need = info["records"] - got[k]
                        if f["type"] == "Float":
                            n = min(len(carry[k]) // f["bytes"], need)
                            if n > 0:
                                v, used = _decode(f, carry[k], n)
                                carry[k] = carry[k][used:]
                        else:
                            b = f["bits"]
                            n = need if b == 0 else min((len(carry[k]) * 8 - bit0[k]) // b, need)
                            if n > 0:
                                v = _unpack_bits(carry[k], b, n, bit0[k]) + f["min"]
                                if f["type"] == "ScaledInteger":
                                    v = v * f["scale"] + f["offset"]
                                v = v.astype(float)
                                used_bits = bit0[k] + b * n
                                carry[k] = carry[k][used_bits // 8:]
                                bit0[k] = used_bits % 8
                        if n > 0:
                            vals[k].append(v)
                            got[k] += n
                ready = min(got)
                if ready > done:
                    cols = {}
                    for k, f in enumerate(fl):
                        allv = np.concatenate(vals[k]) if vals[k] else np.zeros(0)
                        cols[f["name"]] = allv[:ready - done]
                        vals[k] = [allv[ready - done:]]
                    yield _points(cols, info, apply_pose) if not columns else cols
                    left -= ready - done
                    done = ready
                    if max_points and done >= max_points:
                        break
                pos = e.advance(pos, plen)
                if ptype not in (0, 1, 2):
                    raise ValueError("E57 scan {}: bad packet type {}".format(si, ptype))
    finally:
        e.close()


def _points(cols, info, apply_pose) -> np.ndarray:
    if "cartesianX" in cols:
        P = np.column_stack([cols["cartesianX"], cols["cartesianY"], cols["cartesianZ"]])
        bad = cols.get("cartesianInvalidState")
    else:
        r, az, el = cols["sphericalRange"], cols["sphericalAzimuth"], cols["sphericalElevation"]
        P = np.column_stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)])
        bad = cols.get("sphericalInvalidState")
    if bad is not None:
        P = P[np.asarray(bad) == 0]
    if apply_pose:
        T = info["pose"]
        P = P @ T[:3, :3].T + T[:3, 3]
    return P


def read_e57(path, voxel: float = 0.0, scale: float = 1000.0, scans=None, max_points: int = 0
             ) -> Tuple[np.ndarray, Dict[str, object]]:
    """Points of an E57 file in mm (E57 stores metres: scale 1000), streamed into a voxel sink (voxel in mm)."""
    sink = VoxelSink(voxel)
    for P in iter_e57(path, scans, True, max_points):
        sink.add(P * scale)
    return sink.points(), dict(sink.info(), format="E57")


# ---------------------------------------------------------------- PLY and text, streamed
def _iter_text(path, chunk=500_000) -> Iterator[np.ndarray]:
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            t = line.replace(",", " ").replace(";", " ").split()
            if len(t) < 3:
                continue
            try:
                rows.append((float(t[0]), float(t[1]), float(t[2])))
            except ValueError:
                continue
            if len(rows) >= chunk:
                yield np.asarray(rows, float)
                rows = []
    if rows:
        yield np.asarray(rows, float)


def _iter_ply(path, chunk=1_000_000) -> Iterator[np.ndarray]:
    data = Path(path).open("rb")
    head = b""
    while not head.endswith(b"end_header\n") and not head.endswith(b"end_header\r\n"):
        c = data.read(1)
        if not c:
            raise ValueError("{}: no end_header".format(Path(path).name))
        head += c
    body_off = len(head)
    lines = head.decode("ascii", "replace").splitlines()
    fmt, elements = "", []
    for line in lines:
        t = line.split()
        if not t:
            continue
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element":
            elements.append([t[1], int(t[2]), []])
        elif t[0] == "property" and elements:
            elements[-1][2].append(t[1:])
    data.close()
    if not elements or elements[0][0] != "vertex":
        # vertices after list elements cannot be found without reading those: fall back to the whole-file reader
        V, _, _ = scanreg.read_ply(path)
        yield V
        return
    name, count, props = elements[0]
    names = [p[-1] for p in props]
    if fmt == "ascii":
        with open(path, "r", encoding="ascii", errors="replace") as f:
            f.seek(body_off)
            ix = [names.index(c) for c in "xyz"]
            rows = []
            for k, line in enumerate(f):
                if k >= count:
                    break
                t = line.split()
                rows.append([float(t[i]) for i in ix])
                if len(rows) >= chunk:
                    yield np.asarray(rows)
                    rows = []
            if rows:
                yield np.asarray(rows)
        return
    end = "<" if fmt == "binary_little_endian" else ">"
    if any(p[0] == "list" for p in props):
        raise ValueError("{}: list property in the vertex element".format(Path(path).name))
    dt = np.dtype([(p[1], end + scanreg._PLY_TYPES[p[0]]) for p in props])
    mm = np.memmap(path, dtype=dt, mode="r", offset=body_off, shape=(count,))
    for a in range(0, count, chunk):
        b = mm[a:a + chunk]
        yield np.column_stack([b["x"], b["y"], b["z"]]).astype(float)


def stream_cloud(path, voxel: float = 0.0, e57_scale: float = 1000.0) -> Tuple[np.ndarray, Dict[str, object]]:
    """Points (mm) of a cloud file read in chunks and voxel-downsampled on the fly (voxel mm; 0 = keep all).
    LAS and PLY/text coordinates are taken in the file's units (lithocam works in mm); E57 metres become mm."""
    p = Path(path)
    s = p.suffix.lower()
    if s in (".las", ".laz"):
        return read_las(p, voxel)
    if s == ".e57":
        return read_e57(p, voxel, e57_scale)
    sink = VoxelSink(voxel)
    it = _iter_ply(p) if s == ".ply" else _iter_text(p) if s in TEXT_SUFFIXES else None
    if it is None:
        raise ValueError("stream_cloud reads .las, .e57, .ply and {} (got '{}')".format(" ".join(TEXT_SUFFIXES),
                                                                                      p.name))
    for P in it:
        sink.add(P)
    return sink.points(), dict(sink.info(), format=s.lstrip(".").upper())


# ---------------------------------------------------------------- markers (Frahan MarkerFileReader)
@dataclass
class Marker:
    label: str
    world: np.ndarray
    model: Optional[np.ndarray] = None


def _f(s) -> Optional[float]:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def parse_marker_lines(lines: Sequence[str]) -> List[Marker]:
    out, auto = [], 0
    for raw in lines:
        line = (raw or "").strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        toks = [t for t in line.replace(",", " ").replace(";", " ").replace("\t", " ").split(" ") if t]
        if len(toks) < 3:
            continue
        if _f(toks[0]) is not None:
            label, start = "M{:03d}".format(auto), 0
            auto += 1
        else:
            label, start = toks[0], 1
        nums = []
        for t in toks[start:]:
            v = _f(t)
            if v is None:
                break
            nums.append(v)
        if len(nums) < 3:
            continue
        out.append(Marker(label, np.array(nums[:3]), np.array(nums[3:6]) if len(nums) >= 6 else None))
    return out


def parse_marker_dxf(lines: Sequence[str]) -> List[Marker]:
    out, auto = [], 0
    in_ent = in_pt = False
    lab, x, y, z, sx, sy = None, 0.0, 0.0, 0.0, False, False

    def flush():
        nonlocal auto
        if in_pt and sx and sy:
            out.append(Marker(lab or "M{:03d}".format(auto), np.array([x, y, z])))
            if not lab:
                auto += 1
    i = 0
    while i + 1 < len(lines):
        code = lines[i].strip()
        val = lines[i + 1]
        if not code.lstrip("-").isdigit():
            i += 1
            continue
        c = int(code)
        if c == 0:
            flush()
            in_pt, lab, x, y, z, sx, sy = False, None, 0.0, 0.0, 0.0, False, False
            ent = val.strip()
            if ent == "ENDSEC":
                in_ent = False
            elif ent == "POINT":
                in_pt = True
        elif c == 2 and val.strip() == "ENTITIES":
            in_ent = True
        elif in_pt and in_ent:
            if c in (1, 8) and not lab:
                lab = val.strip()
            elif c == 10 and _f(val) is not None:
                x, sx = float(val), True
            elif c == 20 and _f(val) is not None:
                y, sy = float(val), True
            elif c == 30 and _f(val) is not None:
                z = float(val)
        i += 2
    flush()
    return out


def parse_marker_xml(text: str) -> List[Marker]:
    root = ET.fromstring(text)
    out, auto = [], 0
    for m in root.iter():
        if _tag(m) != "marker":
            continue
        ref = next((c for c in m if _tag(c) == "reference"), None)
        if ref is None:
            continue
        v = [_f(ref.get(k)) for k in "xyz"]
        if None in v:
            continue
        lab = m.get("label") or "M{:03d}".format(auto)
        auto += 0 if m.get("label") else 1
        out.append(Marker(lab, np.array(v)))
    return out


def read_markers(path) -> List[Marker]:
    """Markers / ground control points of a CSV-like text, a Metashape DXF or a Metashape chunk XML file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    s = p.suffix.lower()
    if s == ".dxf":
        return parse_marker_dxf(text.splitlines())
    if s == ".xml":
        return parse_marker_xml(text)
    return parse_marker_lines(text.splitlines())


def marker_transform(markers: Sequence[Marker], scale: bool = False) -> Tuple[np.ndarray, Dict[str, object]]:
    """4x4 taking the model (scan) coordinates of the markers onto their world coordinates: Kabsch (rigid) or
    Umeyama 1991 (similarity, scale=True). Needs 3+ markers with both coordinates. Returns (T, residual report)."""
    pairs = [(m.model, m.world) for m in markers if m.model is not None]
    if len(pairs) < 3:
        raise ValueError("need 3 or more markers with model and world coordinates (got {})".format(len(pairs)))
    A = np.array([p[0] for p in pairs], float)
    B = np.array([p[1] for p in pairs], float)
    if not scale:
        T = scanreg.kabsch(A, B)
        s_ = 1.0
    else:
        a, b = A.mean(0), B.mean(0)
        H = (A - a).T @ (B - b) / len(A)
        U, S, Vt = np.linalg.svd(H)
        D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        s_ = float(np.trace(np.diag(S) @ D) / (np.sum((A - a) ** 2) / len(A)))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = s_ * R, b - s_ * R @ a
    r = np.linalg.norm(A @ T[:3, :3].T + T[:3, 3] - B, axis=1)
    return T, {"markers": len(A), "scale": s_, "rms_mm": float(np.sqrt(np.mean(r ** 2))), "max_mm": float(r.max()),
               "residuals": {m.label: float(x) for m, x in zip([m for m in markers if m.model is not None], r)}}


# ---------------------------------------------------------------- cleaning
def _neighbour_dists(P: np.ndarray, h: float, chunk: int = 20000) -> Iterator[Tuple[slice, np.ndarray]]:
    """For chunks of points: distances (m, K) to every point in the 27 voxels of size h around each (inf padded;
    the point itself included at distance 0). Vectorised over points, looped over neighbour slots."""
    o = P.min(0) - 2 * h
    C = np.floor((P - o) / h).astype(np.int64) + 1
    key = (C[:, 0] << 42) | (C[:, 1] << 21) | C[:, 2]
    order = np.argsort(key, kind="stable")
    u, st, ct = np.unique(key[order], return_index=True, return_counts=True)
    mx = int(ct.max())
    offs = [(dx << 42) + (dy << 21) + dz for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    for a in range(0, len(P), chunk):
        sl = slice(a, min(a + chunk, len(P)))
        kk = key[sl]
        cols = []
        for d in offs:
            j = np.searchsorted(u, kk + d)
            j = np.minimum(j, len(u) - 1)
            hit = u[j] == kk + d
            s0, c0 = st[j], np.where(hit, ct[j], 0)
            for m in range(mx):
                ok = m < c0
                idx = order[np.minimum(s0 + m, len(order) - 1)]
                dd = np.linalg.norm(P[idx] - P[sl], axis=1)
                cols.append(np.where(ok, dd, np.inf))
        yield sl, np.column_stack(cols)


def _knn_mean(P: np.ndarray, k: int) -> np.ndarray:
    """Mean distance to the k nearest other points, searched within the 27 voxels around each point (voxel size
    from the mean spacing, large enough to hold about k neighbours); fewer found: inf."""
    h = sc._spacing(P) * max(1.0, (k / 4.0) ** (1 / 3)) * 1.5
    out = np.empty(len(P))
    for sl, D in _neighbour_dists(P, h):
        if D.shape[1] <= k:
            out[sl] = np.inf
            continue
        part = np.partition(D, k, axis=1)[:, :k + 1]
        part.sort(axis=1)
        out[sl] = part[:, 1:k + 1].mean(1)
    return out


def statistical_outliers(P: np.ndarray, k: int = 16, std_ratio: float = 2.0) -> np.ndarray:
    """Keep mask: mean distance to the k nearest neighbours <= mean + std_ratio x std over the cloud (Rusu 2008)."""
    P = np.asarray(P, float)
    m = _knn_mean(P, int(k))
    fin = np.isfinite(m)
    mu, sd = m[fin].mean(), m[fin].std()
    return fin & (m <= mu + float(std_ratio) * sd)


def radius_outliers(P: np.ndarray, radius: float, min_neighbours: int = 4) -> np.ndarray:
    """Keep mask: at least min_neighbours other points within `radius`."""
    P = np.asarray(P, float)
    cnt = np.zeros(len(P), np.int64)
    for sl, D in _neighbour_dists(P, float(radius)):
        cnt[sl] = np.sum(D <= float(radius), axis=1)
    return (cnt - 1) >= int(min_neighbours)


def _label(occ: np.ndarray) -> Tuple[np.ndarray, int]:
    from .offcut import label
    return label(occ)


def small_components(P: np.ndarray, cell: float, min_share: float = 0.05) -> np.ndarray:
    """Keep mask: points in connected pieces (voxels of `cell` mm, 6-connected after one dilation) holding at least
    min_share of the largest piece's points."""
    P = np.asarray(P, float)
    o = P.min(0) - 2 * cell
    C = np.floor((P - o) / cell).astype(np.int64)
    shape = tuple(C.max(0) + 3)
    occ = np.zeros(shape, bool)
    occ[C[:, 0], C[:, 1], C[:, 2]] = True
    lab, n = _label(_dilate(occ, 1))                    # labels 0 .. n-1, -1 empty (lithocam.offcut.label)
    pl = lab[C[:, 0], C[:, 1], C[:, 2]]
    if n <= 1:
        return np.ones(len(P), bool)
    cnt = np.bincount(pl, minlength=n)
    return cnt[pl] >= float(min_share) * cnt.max()


def clean(P: np.ndarray, k: int = 16, std_ratio: float = 2.0, radius: float = 0.0, min_neighbours: int = 4,
          component_cell: float = 0.0, min_share: float = 0.05) -> Tuple[np.ndarray, Dict[str, int]]:
    """Statistical outliers (k, std_ratio; k = 0 skips), radius outliers (radius > 0), small components
    (component_cell > 0). Returns (kept points, counts removed per filter)."""
    P = np.asarray(P, float)
    rep = {"points_in": int(len(P))}
    if k and len(P) > k + 1:
        m = statistical_outliers(P, k, std_ratio)
        rep["statistical"] = int((~m).sum())
        P = P[m]
    if radius and radius > 0:
        m = radius_outliers(P, radius, min_neighbours)
        rep["radius"] = int((~m).sum())
        P = P[m]
    if component_cell and component_cell > 0:
        m = small_components(P, component_cell, min_share)
        rep["components"] = int((~m).sum())
        P = P[m]
    rep["points_out"] = int(len(P))
    return P, rep


# ---------------------------------------------------------------- solid
def _shift(a: np.ndarray, ax: int, d: int) -> np.ndarray:
    out = np.zeros_like(a)
    sl_src = [slice(None)] * 3
    sl_dst = [slice(None)] * 3
    if d > 0:
        sl_src[ax], sl_dst[ax] = slice(0, -d), slice(d, None)
    else:
        sl_src[ax], sl_dst[ax] = slice(-d, None), slice(0, d)
    out[tuple(sl_dst)] = a[tuple(sl_src)]
    return out


def _dilate(a: np.ndarray, k: int) -> np.ndarray:
    for _ in range(int(k)):
        b = a.copy()
        for ax in range(3):
            b |= _shift(a, ax, 1) | _shift(a, ax, -1)
        a = b
    return a


def _erode(a: np.ndarray, k: int) -> np.ndarray:
    return ~_dilate(~a, k)


def _flood_outside(shell: np.ndarray) -> np.ndarray:
    out = np.zeros_like(shell)
    out[0, :, :] = out[-1, :, :] = True
    out[:, 0, :] = out[:, -1, :] = True
    out[:, :, 0] = out[:, :, -1] = True
    out &= ~shell
    while True:
        grow = out.copy()
        for ax in range(3):
            grow |= _shift(out, ax, 1) | _shift(out, ax, -1)
        grow &= ~shell
        if grow.sum() == out.sum():
            return out
        out = grow


def occupancy(P: np.ndarray, cell: float, method: str = "closing", close: int = 2, floor_z: Optional[float] = None,
              pad: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """(solid voxels, grid origin) of a closed scan cloud: see the module text."""
    P = np.asarray(P, float)
    cell = float(cell)
    lo = P.min(0)
    if floor_z is not None:
        lo[2] = min(lo[2], float(floor_z))
    pad = max(int(pad), int(close) + 2)
    o = lo - pad * cell
    C = np.floor((P - o) / cell + 0.5).astype(np.int64)
    shape = tuple(C.max(0) + pad + 1)
    shell = np.zeros(shape, bool)
    shell[C[:, 0], C[:, 1], C[:, 2]] = True
    if method == "columns":
        idx = np.arange(shape[2])[None, None, :]
        has = shell.any(2)
        top = np.where(has, shape[2] - 1 - np.argmax(shell[:, :, ::-1], axis=2), -1)
        bot = np.where(has, np.argmax(shell, axis=2), shape[2])
        if floor_z is not None:
            bot = np.where(has, int(round((float(floor_z) - o[2]) / cell)), bot)
        solid = (idx >= bot[:, :, None]) & (idx <= top[:, :, None])
    elif method == "closing":
        thick = _dilate(shell, close)
        solid = ~_flood_outside(thick)
        solid = _erode(solid, close) | shell
    else:
        raise ValueError("method must be 'closing' or 'columns' (got '{}')".format(method))
    return solid, o


def sdf_from_occupancy(solid: np.ndarray, origin, cell: float, band: float = 3.0) -> SdfStock:
    """Narrow-band SdfStock of a voxel solid: city-block distance in cells within the band, sign exact."""
    nb = int(math.ceil(band)) + 1
    d_in = np.full(solid.shape, float(nb))
    d_out = np.full(solid.shape, float(nb))
    cur = solid.copy()
    for k in range(1, nb + 1):
        er = _erode(cur, 1)
        d_in[cur & ~er] = np.minimum(d_in[cur & ~er], k)
        cur = er
    cur = ~solid
    for k in range(1, nb + 1):
        er = _erode(cur, 1)
        d_out[cur & ~er] = np.minimum(d_out[cur & ~er], k)
        cur = er
    # the scan surface passes through the centres of the solid's boundary voxels (the shell): distance 0 there
    s = np.where(solid, -(d_in - 1.0), d_out) * cell
    return SdfStock(np.clip(s, -band * cell, band * cell), origin, cell, band)


@dataclass
class Blank:
    """A scanned blank: the solid (SdfStock), its surface samples (mm) and how it was made."""
    stock: SdfStock
    surface: np.ndarray
    info: Dict[str, object] = field(default_factory=dict)

    def inside(self, Q: np.ndarray) -> np.ndarray:
        s = self.stock
        idx = np.floor((np.asarray(Q, float) - s.origin) / s.cell + 0.5).astype(np.int64)
        ok = np.all((idx >= 0) & (idx < np.array(s.shape)), axis=1)
        out = np.zeros(len(idx), bool)
        i = idx[ok]
        out[ok] = s.sdf[i[:, 0], i[:, 1], i[:, 2]] <= 0
        return out

    def clearance(self, Q: np.ndarray, nn: Optional[sc.GridNN] = None) -> np.ndarray:
        """Signed distance (mm) of points to the blank surface samples: + inside the blank, - outside."""
        nn = nn or self._nn()
        d, _ = nn.query(np.asarray(Q, float))
        return np.where(self.inside(Q), d, -d)

    def _nn(self) -> sc.GridNN:
        if getattr(self, "_nn_", None) is None:
            self._nn_ = sc.GridNN(self.surface, max(sc._spacing(self.surface), self.stock.cell / 2))
        return self._nn_

    def box(self) -> Dict[str, float]:
        lo, hi = self.surface.min(0), self.surface.max(0)
        return {"xmin": lo[0], "xmax": hi[0], "ymin": lo[1], "ymax": hi[1], "zmin": lo[2], "zmax": hi[2]}

    def transformed_mesh(self, T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(V, F) of the blank's surface-nets mesh moved by T (4x4, mm)."""
        V, F = self.stock.mesh()
        T = np.asarray(T, float)
        return V @ T[:3, :3].T + T[:3, 3], F


CLOUD_METHODS = ("pat", "closing", "columns")
COLUMNS_NOTE = ("the voxel 'columns' route underestimates the volume where the scan is sparser than the cell (empty "
                "columns: -41 % at 1 mm and -85 % at 0.5 mm cells on a 0.8 mm-spaced relief scan, "
                "outputs/2026-11-14/scan_n_plan/STUDY.txt 2.3 (c))")


def blank_from_cloud(P: np.ndarray, cell: float, method: str = "pat", close: int = 2,
                     floor_z: Optional[float] = None, normals: Optional[np.ndarray] = None,
                     viewpoint: Optional[Sequence[float]] = None, k_fit: int = 32) -> Blank:
    """A solid blank from a scan cloud (mm) on a `cell` grid.

    method "pat" (default): lithocam.pointsdf.sdf_stock, the signed distance of the cloud itself (each sample a
    torus fitted to its neighbourhood, jet forms, k_fit neighbours; normals given, or estimated and oriented toward
    `viewpoint`), the floor (floor_z: a block standing on the ground, scanned from above) closing it as a box cut.
    The distance comes from the samples, not from voxel occupancy, so the volume holds at cells finer than the scan
    spacing (relief scan: +0.11 % at 1 mm, +0.73 % at 0.5 mm, STUDY.txt 2.3 (c)). "closing" and "columns": voxel
    occupancy (module text). "columns" is the fallback when the point route cannot run (fewer than 7 points, out of
    memory); either way a warning goes into info["warnings"] and Python's warnings."""
    import warnings
    P = np.asarray(P, float)
    if method not in CLOUD_METHODS:
        raise ValueError("method must be one of {} (got '{}')".format(", ".join(CLOUD_METHODS), method))
    warns: List[str] = []
    if method == "pat":
        try:
            from . import pointsdf
            f = pointsdf.PointSdf(P, normals, k_fit=int(k_fit), viewpoint=viewpoint)
            lo, hi = P.min(0).copy(), P.max(0).copy()
            box = None
            if floor_z is not None:
                lo[2] = min(lo[2], float(floor_z))
                big = float(np.max(hi - lo)) + 10.0 * float(cell)
                box = ((lo[0] - big, lo[1] - big, float(floor_z)), (hi[0] + big, hi[1] + big, hi[2] + big))
            st, inf = pointsdf.sdf_stock(f, float(cell), lo, hi, box=box)
            return Blank(st, P, {"source": "cloud", "method": "pat", "cell_mm": float(cell), "points": int(len(P)),
                                 "volume_mm3": st.volume(), "floor_z": floor_z, "warnings": warns,
                                 "pointsdf": {k: inf[k] for k in ("band_voxels_evaluated", "voxels",
                                                                  "far_voxels_signed_by_growth", "seconds")}})
        except (ValueError, MemoryError, np.linalg.LinAlgError) as e:
            warns.append("WARNING: the point route (pointsdf.sdf_stock) could not build the stock ({}); the stock "
                         "comes from the fallback: {}".format(e, COLUMNS_NOTE))
            method = "columns"
    elif method == "columns":
        warns.append("WARNING: " + COLUMNS_NOTE + "; method 'pat' builds the stock from the points")
    for w in warns:
        warnings.warn(w, RuntimeWarning, stacklevel=2)
    solid, o = occupancy(P, cell, method, close, floor_z)
    st = sdf_from_occupancy(solid, o, cell)
    return Blank(st, P, {"source": "cloud", "method": method, "cell_mm": float(cell), "points": int(len(P)),
                         "volume_mm3": st.volume(), "warnings": warns})


def blank_from_mesh(V: np.ndarray, F: np.ndarray, cell: float) -> Blank:
    st = SdfStock.from_mesh(V, F, cell)
    s = scanreg.mesh_surface(V=V, F=F)
    return Blank(st, s.points, {"source": "mesh", "cell_mm": float(cell), "triangles": int(len(F)),
                                "volume_mm3": st.volume()})


def load_blank(path, cell: float = 5.0, voxel: float = 0.0, clean_args: Optional[dict] = None,
               method: str = "pat", close: int = 2, floor_z: Optional[float] = None) -> Blank:
    """A scanned blank from a file: a mesh with faces (STL, OBJ, PLY with faces, GLB) is used as a closed mesh; a
    cloud (LAS, E57, PLY points, XYZ-like text) is streamed (voxel mm), cleaned (clean_args for `clean`, None = the
    defaults, {} = no cleaning) and made solid (blank_from_cloud: method "pat" = pointsdf.sdf_stock by default,
    close, floor_z)."""
    p = Path(path)
    s = p.suffix.lower()
    if s in (".stl", ".glb", ".obj") or (s == ".ply" and _ply_has_faces(p)):
        surf = scanreg.load_surface(p)
        if surf.F is None or not len(surf.F):
            P = surf.points
        else:
            b = blank_from_mesh(surf.V, surf.F, cell)
            b.info["file"] = str(p)
            return b
    else:
        P, rd = stream_cloud(p, voxel)
    P, cr = clean(P, **({} if clean_args is None else clean_args)) if clean_args != {} else (P, {})
    b = blank_from_cloud(P, cell, method, close, floor_z)
    b.info.update(file=str(p), cleaning=cr)
    return b


def _ply_has_faces(p: Path) -> bool:
    with p.open("rb") as f:
        head = f.read(4096).split(b"end_header")[0].decode("ascii", "replace")
    for line in head.splitlines():
        t = line.split()
        if len(t) >= 3 and t[0] == "element" and t[1] == "face":
            return int(t[2]) > 0
    return False


# ---------------------------------------------------------------- fit
@dataclass
class Plane:
    """A joint or vein plane of the blank (point and normal, blank coordinates, mm)."""
    point: np.ndarray
    normal: np.ndarray

    def margin(self, Q: np.ndarray) -> float:
        n = np.asarray(self.normal, float)
        n = n / np.linalg.norm(n)
        s = (np.asarray(Q, float) - np.asarray(self.point, float)) @ n
        if s.min() >= 0 or s.max() <= 0:
            return float(min(np.abs(s).min(), np.inf))
        return -float(min(s.max(), -s.min()))      # crossing: the smaller side's depth


@dataclass
class FitResult:
    T: np.ndarray                      # 4x4 design -> blank (mm)
    margin_mm: float                   # the fit margin at T (exact, all design vertices)
    clearance_mm: float                # smallest clearance to the blank surface
    plane_margins_mm: List[float]
    margin: np.ndarray                 # per design vertex clearance (the margin map)
    starts: int
    evaluations: int

    @property
    def fits(self) -> bool:
        return self.margin_mm >= 0

    def report(self) -> Dict[str, object]:
        m = self.margin
        return {"fits": self.fits, "margin_mm": round(self.margin_mm, 3), "clearance_mm": round(self.clearance_mm, 3),
                "plane_margins_mm": [round(v, 3) for v in self.plane_margins_mm],
                "margin_p5_mm": round(float(np.percentile(m, 5)), 3), "margin_median_mm": round(float(np.median(m)), 3),
                "T": np.round(self.T, 6).tolist(), "starts": self.starts, "evaluations": self.evaluations}


def _rotv(w: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _align(a, b) -> np.ndarray:
    a, b = np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        if c > 0:
            return np.eye(3)
        p = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        return _rotv(np.cross(a, p) / np.linalg.norm(np.cross(a, p)) * math.pi)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _cube_rotations() -> List[np.ndarray]:
    out = []
    import itertools
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            for i, j in enumerate(perm):
                R[i, j] = sg[i]
            if np.linalg.det(R) > 0:
                out.append(R)
    return out


class _Field:
    """Signed clearance on the blank grid (trilinear), from the surface samples: fast for the search."""

    def __init__(self, blank: Blank, step: int = 1):
        s = blank.stock
        self.o, self.h = s.origin, s.cell * step
        n = ((np.array(s.shape) - 1) // step) + 1
        g = [self.o[k] + self.h * np.arange(n[k]) for k in range(3)]
        G = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
        self.D = blank.clearance(G).reshape(tuple(n))
        self.n = n

    def __call__(self, Q: np.ndarray) -> np.ndarray:
        f = (Q - self.o) / self.h
        i0 = np.floor(f).astype(np.int64)
        out = np.any((i0 < 0) | (i0 >= self.n - 1), axis=1)
        i0 = np.clip(i0, 0, self.n - 2)
        t = np.clip(f - i0, 0, 1)
        v = np.zeros(len(Q))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * \
                        (t[:, 2] if dz else 1 - t[:, 2])
                    v += w * self.D[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
        return np.where(out, -1e9, v)


def fit(design_V: np.ndarray, blank: Blank, up: Optional[Sequence[float]] = None, planes: Sequence[Plane] = (),
        plane_clearance: float = 0.0, samples: int = 2000, refine: int = 4, seed: int = 0) -> FitResult:
    """Rigid placement of the design (vertices, mm) inside the blank maximising the fit margin (module text).
    up: the blank direction the design's +z must keep (None = any rotation)."""
    V = np.asarray(design_V, float).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    S = V if len(V) <= samples else V[rng.choice(len(V), samples, replace=False)]
    cd = V.mean(0)
    occ_pts = blank.stock.origin + np.argwhere(blank.stock.sdf < 0) * blank.stock.cell
    cb = occ_pts.mean(0) if len(occ_pts) else blank.surface.mean(0)
    fld = _Field(blank)
    planes = list(planes)
    evals = [0]

    def score(R, t, P=S, exact=False):
        Q = (P - cd) @ R.T + t
        evals[0] += 1
        c = float((blank.clearance(Q) if exact else fld(Q)).min())
        pm = [pl.margin(Q) - float(plane_clearance) for pl in planes]
        return min([c] + pm), c, pm

    if up is not None:
        R0 = _align([0, 0, 1], up)
        u = np.asarray(up, float) / np.linalg.norm(up)
        starts = [_rotv(u * a) @ R0 for a in np.radians(np.arange(0, 360, 30))]
    else:
        def pca(P):
            w, E = np.linalg.eigh(np.cov((P - P.mean(0)).T))
            E = E[:, ::-1]
            if np.linalg.det(E) < 0:
                E[:, 2] *= -1
            return E
        Ed, Eb = pca(V), pca(occ_pts if len(occ_pts) > 3 else blank.surface)
        starts = [Eb @ C @ Ed.T for C in _cube_rotations()]
    ext = float(np.max(V.max(0) - V.min(0)))

    def search(R, t):
        best = score(R, t)[0]
        st, ang = ext / 8, math.radians(10)
        while st > blank.stock.cell / 8 or ang > math.radians(0.25):
            improved = False
            for k in range(3):
                for sgn in (1, -1):
                    tt = t.copy()
                    tt[k] += sgn * st
                    v = score(R, tt)[0]
                    if v > best + 1e-9:
                        best, t, improved = v, tt, True
            axes = [np.asarray(up, float) / np.linalg.norm(up)] if up is not None else list(np.eye(3))
            for a in axes:
                for sgn in (1, -1):
                    RR = _rotv(a * sgn * ang) @ R
                    v = score(RR, t)[0]
                    if v > best + 1e-9:
                        best, R, improved = v, RR, True
            if not improved:
                st, ang = st / 2, ang / 2
        return best, R, t

    ranked = sorted(((score(R, cb.copy())[0], i) for i, R in enumerate(starts)), reverse=True)
    results = [search(starts[i], cb.copy()) for _, i in ranked[:max(1, int(refine))]]
    best, R, t = max(results, key=lambda r: r[0])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t - R @ cd
    Q = V @ R.T + T[:3, 3]
    m = blank.clearance(Q)
    pm = [pl.margin(Q) for pl in planes]
    margin = min([float(m.min())] + [x - float(plane_clearance) for x in pm])
    return FitResult(T, margin, float(m.min()), pm, m, len(starts), evals[0])
