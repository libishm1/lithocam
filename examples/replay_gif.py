# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A GIF of a statue run, built from the posted programs and the stock simulation. No screen capture.

    python examples/replay_gif.py RUN_DIR [--out docs/media/statue_replay_irb6700.gif]
                                          [--sheet docs/media/statue_replay_sheet.png]
                                          [--width 720] [--cell 6] [--frames 170]

RUN_DIR is an output folder of examples/statue_turntable.py: the station (<stem>.lcs.json), its posted programs
(<stem>_<Program>.mod for RAPID, .src for KRL, .script for URScript), the ruled wire cuts (Station.ruled_path) and the
tool library the station names. The statue mesh is not read and never part of this repository (CC0, fetched at run
time by statue_turntable.py).

Every robot pose comes from replaying a posted program (lithocam.studio.replay: the joints and E1 the program holds).
The stock is cut along those poses, seen from the part: each tool pose is taken into the part frame by undoing the
table angle E1 of its sample (studio.process._turned_work), and the cut stock is drawn turned by the same angle.

  1. wire saw   the station's stock block minus the kerf of the wire, ruling by ruling, as the replayed wire reaches
                each ruling (the wire's end points from the bow geometry, studio.process.wire_ends, matched to the
                nearest ruling of the face); when a face is done its offcut (the block outside the closed silhouette
                profile) is taken away. Manifold (manifold3d) booleans, as in lithocam.meshsim: the kerf of two
                consecutive rulings is the convex hull of the two wire cylinders.
  2. roughing   the wire blank as an SDF stock (lithocam.sdfstock, `--cell` mm), cut at every feed sample with the
  3. finishing  tool models of studio.process.tool_model (flat, ball, tapered ball and V tools).

Which samples cut: a linear move programmed below the station's link speed is a cut (studio.replay). The rate check
also slows links that swing the table, so speed alone does not tell them from cuts, and the replay draws a move
between two targets as a joint move, not as the controller's line. A feed sample whose table step is over
`--max-cut-table-step` (0.5 deg) is therefore not cut. That keeps slowed links out of the stock; it also leaves out
real cuts that turn the table faster, so the GIF's stock is an approximation of the run's own stock simulation.

Rendering is a small numpy z-buffer rasteriser (flat shading, a fixed palette) and a GIF89a writer (LZW, changed
rectangle per frame), so it needs numpy, manifold3d and PySide6 (only for the caption text and the PNG sheet), all
offscreen. A coarse cell keeps the run to minutes; the GIF shows the plan, not a finish quality.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python" / "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32":     # the offscreen platform finds no fonts on Windows unless told where they are
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts"))

from lithocam import viz  # noqa: E402
from lithocam.sdfstock import SdfStock  # noqa: E402
from lithocam.studio import process, program, replay, spindles  # noqa: E402

# ---------------------------------------------------------------- palette
BG, TEXT, TEXT_DIM, WIRE, GRID, BAR, MARK = 0, 1, 2, 3, 4, 5, 6
FIXED = {BG: (34, 38, 46), TEXT: (240, 240, 236), TEXT_DIM: (160, 166, 176), WIRE: (255, 206, 48),
         GRID: (66, 72, 84), BAR: (230, 140, 50), MARK: (255, 206, 48)}
LEVELS = 30
MATERIALS = {"robot": (236, 234, 228), "robot_dark": (92, 96, 104), "table": (120, 126, 138),
             "stock": (206, 184, 150), "offcut": (204, 96, 70), "spindle": (70, 74, 82), "cutter": (176, 180, 190),
             "floor": (54, 59, 70)}
MAT_ID = {k: i for i, k in enumerate(MATERIALS)}
MAT0 = 8
TRANSPARENT = 255


def palette() -> np.ndarray:
    pal = np.zeros((256, 3), np.uint8)
    for i, c in FIXED.items():
        pal[i] = c
    for m, rgb in enumerate(MATERIALS.values()):
        for lv in range(LEVELS):
            s = 0.28 + 0.82 * lv / (LEVELS - 1)
            pal[MAT0 + m * LEVELS + lv] = np.clip(np.asarray(rgb, float) * s, 0, 255).astype(np.uint8)
    return pal


# ---------------------------------------------------------------- rasteriser
class Raster:
    """Perspective z-buffer of palette indices. World units metres, z up."""

    def __init__(self, W, H, eye, target, fov_deg=36.0, light=(-0.45, -0.6, 0.66)):
        self.W, self.H = int(W), int(H)
        self.eye = np.asarray(eye, float)
        f = np.asarray(target, float) - self.eye
        f /= np.linalg.norm(f)
        r = np.cross(f, [0.0, 0.0, 1.0])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        self.R = np.stack([r, u, f])                       # rows: screen right, screen up, forward
        self.f = (self.H / 2) / math.tan(math.radians(fov_deg) / 2)
        L = np.asarray(light, float)
        self.light = L / np.linalg.norm(L)
        self.clear()

    def clear(self):
        self.z = np.full(self.W * self.H, np.inf, np.float32)
        self.img = np.full(self.W * self.H, BG, np.uint8)

    def snapshot(self):
        return self.z.copy(), self.img.copy()

    def restore(self, snap):
        self.z, self.img = snap[0].copy(), snap[1].copy()

    def project(self, P):
        c = (np.asarray(P, float).reshape(-1, 3) - self.eye) @ self.R.T
        d = c[:, 2]
        x = self.W / 2 + self.f * c[:, 0] / np.maximum(d, 1e-6)
        y = self.H / 2 - self.f * c[:, 1] / np.maximum(d, 1e-6)
        return x, y, d

    def tris(self, T, material: str, cull: bool = False, offset: float = 0.0):
        T = np.asarray(T, float).reshape(-1, 3, 3)
        if not len(T):
            return
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        ln = np.linalg.norm(n, axis=1)
        good = ln > 1e-15
        T, n = T[good], n[good] / ln[good, None]
        view = self.eye - T.mean(1)
        facing = np.einsum("ij,ij->i", n, view) >= 0
        if cull:
            T, n, view, facing = T[facing], n[facing], view[facing], facing[facing]
        n = np.where(facing[:, None], n, -n)                # two-sided
        lam = np.clip(n @ self.light, 0, 1)
        rim = np.clip(np.einsum("ij,ij->i", n, view / np.linalg.norm(view, axis=1)[:, None]), 0, 1)
        s = np.clip(0.18 + 0.62 * lam + 0.2 * rim, 0, 1)
        col = (MAT0 + MAT_ID[material] * LEVELS + np.round(s * (LEVELS - 1))).astype(np.uint8)
        x, y, d = self.project(T)
        x, y, d = x.reshape(-1, 3), y.reshape(-1, 3), d.reshape(-1, 3) + offset
        ok = (d.min(1) > 0.05) & (x.max(1) >= 0) & (x.min(1) < self.W) & (y.max(1) >= 0) & (y.min(1) < self.H)
        self._raster(x[ok], y[ok], d[ok], col[ok])

    def _raster(self, x, y, d, col):
        for _ in range(12):                                   # split big triangles until every one is <= 32 px
            ext = np.maximum(x.max(1) - x.min(1), y.max(1) - y.min(1))
            big = ext > 32
            if not big.any():
                break
            xb, yb, db, cb = x[big], y[big], d[big], col[big]
            x, y, d, col = x[~big], y[~big], d[~big], col[~big]
            mx = (xb + np.roll(xb, -1, 1)) / 2
            my = (yb + np.roll(yb, -1, 1)) / 2
            md = (db + np.roll(db, -1, 1)) / 2              # m0 = mid(0,1), m1 = mid(1,2), m2 = mid(2,0)
            nx = [np.stack([xb[:, 0], mx[:, 0], mx[:, 2]], 1), np.stack([mx[:, 0], xb[:, 1], mx[:, 1]], 1),
                  np.stack([mx[:, 2], mx[:, 1], xb[:, 2]], 1), np.stack([mx[:, 0], mx[:, 1], mx[:, 2]], 1)]
            ny = [np.stack([yb[:, 0], my[:, 0], my[:, 2]], 1), np.stack([my[:, 0], yb[:, 1], my[:, 1]], 1),
                  np.stack([my[:, 2], my[:, 1], yb[:, 2]], 1), np.stack([my[:, 0], my[:, 1], my[:, 2]], 1)]
            nd = [np.stack([db[:, 0], md[:, 0], md[:, 2]], 1), np.stack([md[:, 0], db[:, 1], md[:, 1]], 1),
                  np.stack([md[:, 2], md[:, 1], db[:, 2]], 1), np.stack([md[:, 0], md[:, 1], md[:, 2]], 1)]
            x = np.concatenate([x] + nx)
            y = np.concatenate([y] + ny)
            d = np.concatenate([d] + nd)
            col = np.concatenate([col] + [cb] * 4)
            keep = (x.max(1) >= 0) & (x.min(1) < self.W) & (y.max(1) >= 0) & (y.min(1) < self.H)
            x, y, d, col = x[keep], y[keep], d[keep], col[keep]
        ext = np.maximum(x.max(1) - x.min(1), y.max(1) - y.min(1))
        lo = 0.0
        for lim in (2, 4, 8, 16, 32):                         # bucket by size: a g x g candidate grid each
            sel = (ext > lo) & (ext <= lim) if lo > 0 else ext <= lim
            if sel.any():
                self._raster_small(x[sel], y[sel], d[sel], col[sel], lim + 1)
            lo = lim

    def _raster_small(self, x, y, d, col, g):
        """Triangles whose bounding box fits a g x g pixel grid: every candidate pixel centre at once."""
        oy, ox = np.mgrid[0:g, 0:g]
        ox, oy = ox.ravel(), oy.ravel()
        chunk = max(1, 2_000_000 // (g * g))
        for s in range(0, len(x), chunk):
            X, Y, D, C = x[s:s + chunk], y[s:s + chunk], d[s:s + chunk], col[s:s + chunk]
            bx = np.floor(X.min(1)).astype(np.int64)
            by = np.floor(Y.min(1)).astype(np.int64)
            px = bx[:, None] + ox[None, :]
            py = by[:, None] + oy[None, :]
            cx, cy = px + 0.5, py + 0.5
            x0, x1, x2 = X[:, 0:1], X[:, 1:2], X[:, 2:3]
            y0, y1, y2 = Y[:, 0:1], Y[:, 1:2], Y[:, 2:3]
            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            w0 = (x1 - cx) * (y2 - cy) - (x2 - cx) * (y1 - cy)
            w1 = (x2 - cx) * (y0 - cy) - (x0 - cx) * (y2 - cy)
            w2 = area - w0 - w1
            sg = np.sign(area)
            inside = (w0 * sg >= 0) & (w1 * sg >= 0) & (w2 * sg >= 0) & (np.abs(area) > 1e-12)
            inside &= (px >= 0) & (px < self.W) & (py >= 0) & (py < self.H)
            if not inside.any():
                continue
            dep = (w0 * D[:, 0:1] + w1 * D[:, 1:2] + w2 * D[:, 2:3]) / np.where(np.abs(area) > 1e-12, area, 1.0)
            ii = np.nonzero(inside)
            pix = (py[ii] * self.W + px[ii]).astype(np.int64)
            self._merge(pix, dep[ii].astype(np.float32), np.broadcast_to(C[:, None], inside.shape)[ii])

    def _merge(self, pix, dep, col):
        order = np.lexsort((dep, pix))
        pix, dep, col = pix[order], dep[order], col[order]
        first = np.ones(len(pix), bool)
        first[1:] = pix[1:] != pix[:-1]
        pix, dep, col = pix[first], dep[first], col[first]
        win = dep < self.z[pix]
        self.z[pix[win]] = dep[win]
        self.img[pix[win]] = col[win]

    def lines(self, P0, P1, color: int, width: int = 2, bias: float = 0.004):
        """3D segments drawn over surfaces within `bias` metres in front of them."""
        P0, P1 = np.asarray(P0, float).reshape(-1, 3), np.asarray(P1, float).reshape(-1, 3)
        pix_all, dep_all = [], []
        for a, b in zip(P0, P1):
            xa, ya, da = self.project(a)
            xb, yb, db = self.project(b)
            if da[0] <= 0.05 or db[0] <= 0.05:
                continue
            n = int(max(abs(xb[0] - xa[0]), abs(yb[0] - ya[0])) * 1.5) + 2
            t = np.linspace(0, 1, n)
            xs, ys, ds = xa[0] + (xb[0] - xa[0]) * t, ya[0] + (yb[0] - ya[0]) * t, da[0] + (db[0] - da[0]) * t
            for ox in range(width):
                for oy in range(width):
                    px, py = np.floor(xs).astype(np.int64) + ox, np.floor(ys).astype(np.int64) + oy
                    ok = (px >= 0) & (px < self.W) & (py >= 0) & (py < self.H)
                    pix_all.append(py[ok] * self.W + px[ok])
                    dep_all.append(ds[ok] - bias)
        if pix_all:
            pix = np.concatenate(pix_all)
            dep = np.concatenate(dep_all).astype(np.float32)
            self._merge(pix, dep, np.full(len(pix), color, np.uint8))

    def frame(self) -> np.ndarray:
        return self.img.reshape(self.H, self.W).copy()


# ---------------------------------------------------------------- geometry
def cylinder_tris(r, length, segs=24, z0=0.0):
    a = np.linspace(0, 2 * math.pi, segs + 1)[:-1]
    ring = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    lo, hi = z0, z0 + length
    t = []
    for i in range(segs):
        p0, p1 = ring[i], ring[(i + 1) % segs]
        t += [((*p0, lo), (*p1, lo), (*p1, hi)), ((*p0, lo), (*p1, hi), (*p0, hi)),
              ((0, 0, hi), (*p0, hi), (*p1, hi)), ((0, 0, lo), (*p1, lo), (*p0, lo))]
    return np.array(t, float)


def apply(T, tris):
    return (np.asarray(tris).reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]).reshape(-1, 3, 3)


def link_meshes(robot, cell=0.012):
    """Per link [(triangles in the link frame, material)] from the URDF visuals (as studio.view3d.link_meshes)."""
    out = {}
    for link, visuals in robot.visuals.items():
        parts = []
        for v in visuals:
            try:
                if v.mesh:
                    loaded = viz.read_dae(v.mesh) if v.mesh.lower().endswith(".dae") else \
                        [(viz.read_stl(v.mesh) * np.asarray(v.scale), (0.7, 0.7, 0.72))]
                    for tris, rgb in loaded:
                        parts.append(apply(v.origin, viz.decimate(tris, cell)))
                elif v.box:
                    sx, sy, sz = (s / 2 for s in v.box)
                    c = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
                    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
                         (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
                    parts.append(apply(v.origin, c[np.array(f)]))
                elif v.cylinder:
                    r, L = v.cylinder
                    parts.append(apply(v.origin, cylinder_tris(r, L, 20, -L / 2)))
            except Exception:   # noqa: BLE001 - a missing visual must not stop the frames
                continue
        if parts:
            out[link] = np.concatenate(parts)
    return out


def turned_work(station, e):
    """The work frame turned by the table angle e (radians): the part frame in the robot base."""
    return process._turned_work(station, e)


# ---------------------------------------------------------------- wire phase (Manifold)
def wire_cylinder(mf, p0, p1, r, segments=16):
    """lithocam.meshsim.wire_cylinder (meshsim itself needs OCP for its B-rep input; the cylinder does not)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    z = d / L
    a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(a, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return mf.Manifold.cylinder(L, r, r, segments).transform(np.column_stack([x, y, z, p0]))


class WireFace:
    """One ordered ruled face of the wire cuts: the kerf hull per pair of rulings and the kept prism (the region on
    the inside of the silhouette path, closed outward and below the block)."""

    def __init__(self, mf, face, r, lo, hi):
        R = face["rulings"]
        self.P0 = np.array([x["p0"] for x in R], float)
        self.P1 = np.array([x["p1"] for x in R], float)
        self.N = np.array([x["normal"] for x in R], float)
        d = self.P1[0] - self.P0[0]
        self.d = d / np.linalg.norm(d)
        self.mf, self.r, self.lo, self.hi = mf, r, lo, hi
        self.index = face.get("index", 0)
        ext = float(np.linalg.norm(hi - lo))
        self.cyl = [wire_cylinder(mf, a + n * r - self.d * ext, b + n * r + self.d * ext, r)
                    for a, b, n in zip(self.P0, self.P1, self.N)]

    def kerf(self, i0, i1):
        """Union of the kerf hulls of rulings i0..i1 (inclusive pairs i, i + 1 for i in [i0, i1))."""
        hulls = [self.mf.Manifold.batch_hull([self.cyl[i], self.cyl[i + 1]]) for i in range(i0, min(i1, len(self.cyl) - 1))]
        return self.mf.Manifold.batch_boolean(hulls, self.mf.OpType.Add) if hulls else None

    def kept(self):
        up = np.array([0.0, 0.0, 1.0])
        v = up - self.d * (up @ self.d)
        v /= np.linalg.norm(v)
        u = np.cross(v, self.d)                   # u x v = d: extrude along +d
        a, b = self.P0 @ u, self.P0 @ v
        c0 = (self.lo + self.hi) / 2
        ac = c0 @ u
        big = 10.0 * float(np.linalg.norm(self.hi - self.lo))
        s_last = 1.0 if a[-1] >= ac else -1.0
        s_first = 1.0 if a[0] >= ac else -1.0
        bmin = min(b.min(), self.lo @ v if abs(v[2]) > 0 else b.min()) - big
        poly = [(x, y) for x, y in zip(a, b)]
        poly += [(a[-1] + s_last * big, b[-1]), (a[-1] + s_last * big, bmin), (a[0] + s_first * big, bmin),
                 (a[0] + s_first * big, b[0])]
        cs = self.mf.CrossSection([np.asarray(poly, float)], self.mf.FillRule.EvenOdd)
        L = 4.0 * float(np.linalg.norm(self.hi - self.lo))
        m = self.mf.Manifold.extrude(cs, L).translate((0.0, 0.0, -L / 2))
        w = (self.lo + self.hi) / 2 @ self.d
        M = np.column_stack([u, v, self.d, self.d * w])
        return m.transform(M)

    def nearest(self, m_mm, w_dir):
        """(ruling index, distance mm) of the wire midpoint m_mm (part frame) to this face, or None when the wire
        does not run along the rulings."""
        if abs(float(w_dir @ self.d)) < 0.9:
            return None
        rel = m_mm - self.P0
        rel -= np.outer(rel @ self.d, self.d)
        dist = np.linalg.norm(rel, axis=1)
        k = int(np.argmin(dist))
        return k, float(dist[k])


def to_world_tris(V_mm, F, W):
    V = np.asarray(V_mm, float) / 1000.0 @ W[:3, :3].T + W[:3, 3]
    return V[np.asarray(F, np.int64)]


def manifold_tris(m, W):
    mesh = m.to_mesh()
    V = np.asarray(mesh.vert_properties)[:, :3]
    F = np.asarray(mesh.tri_verts)
    return to_world_tris(V, F, W) if len(F) else np.zeros((0, 3, 3))


# ---------------------------------------------------------------- GIF89a
def _lzw(data: bytes, min_size: int = 8) -> bytes:
    clear, eoi = 1 << min_size, (1 << min_size) + 1
    out = bytearray()
    acc = nbits = 0
    size = min_size + 1

    def emit(code):
        nonlocal acc, nbits
        acc |= code << nbits
        nbits += size
        while nbits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            nbits -= 8

    table = {}
    nxt = eoi + 1
    emit(clear)
    if not data:
        emit(eoi)
        if nbits:
            out.append(acc & 0xFF)
        return bytes(out)
    w = data[0]
    for k in data[1:]:
        key = (w << 8) | k
        c = table.get(key)
        if c is not None:
            w = c
            continue
        emit(w)
        if nxt < 4096:
            table[key] = nxt
            nxt += 1
            if nxt > (1 << size) and size < 12:
                size += 1
        else:
            emit(clear)
            table.clear()
            nxt = eoi + 1
            size = min_size + 1
        w = k
    emit(w)
    emit(eoi)
    if nbits:
        out.append(acc & 0xFF)
    return bytes(out)


def write_gif(path, frames, pal, delays_cs):
    """GIF89a: global palette, looping, each frame the changed rectangle with unchanged pixels transparent."""
    H, W = frames[0].shape
    out = bytearray(b"GIF89a")
    out += struct.pack("<HHBBB", W, H, 0xF7, BG, 0)
    out += pal.astype(np.uint8).tobytes()
    out += b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00"
    prev = None
    pending = 0
    items = []
    for f, dl in zip(frames, delays_cs):
        if prev is not None:
            ch = f != prev
            if not ch.any():
                items[-1][1] += dl
                continue
            ys, xs = np.nonzero(ch)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            sub = f[y0:y1, x0:x1].copy()
            sub[~ch[y0:y1, x0:x1]] = TRANSPARENT
            items.append([(x0, y0, sub, True), dl])
        else:
            items.append([(0, 0, f, False), dl])
        prev = f
    for (x0, y0, sub, transp), dl in items:
        out += b"\x21\xF9\x04" + bytes([(1 << 2) | (1 if transp else 0)]) + struct.pack("<H", int(dl)) + \
            bytes([TRANSPARENT if transp else 0, 0])
        h, w = sub.shape
        out += b"\x2C" + struct.pack("<HHHHB", int(x0), int(y0), w, h, 0)
        out += b"\x08"
        data = _lzw(sub.tobytes())
        for i in range(0, len(data), 255):
            blk = data[i:i + 255]
            out += bytes([len(blk)]) + blk
        out += b"\x00"
    out += b"\x3B"
    Path(path).write_bytes(bytes(out))
    return len(items)


# ---------------------------------------------------------------- captions and the sheet (Qt, offscreen)
class Captions:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.ok = False
        try:
            from PySide6.QtGui import QFont, QGuiApplication, QImage, QPainter, QColor
            self.app = QGuiApplication.instance() or QGuiApplication(["replay_gif"])
            self.QFont, self.QImage, self.QPainter, self.QColor = QFont, QImage, QPainter, QColor
            self.ok = True
        except Exception as e:   # noqa: BLE001 - captions are optional
            print("captions off:", e)

    def mask(self, lines):
        """[(x, y, text, size_px, bold, palette index)] -> per-pixel palette index (255 = none)."""
        out = np.full((self.H, self.W), 255, np.uint8)
        if not self.ok:
            return out
        for x, y, text, size, bold, idx in lines:
            img = self.QImage(self.W, self.H, self.QImage.Format_ARGB32)
            img.fill(0)
            p = self.QPainter(img)
            f = self.QFont("Segoe UI")
            f.setPixelSize(int(size))
            f.setBold(bool(bold))
            f.setStyleStrategy(self.QFont.NoAntialias)
            p.setFont(f)
            p.setPen(self.QColor(255, 255, 255))
            p.drawText(int(x), int(y), text)
            p.end()
            a = np.frombuffer(img.constBits(), np.uint8).reshape(self.H, self.W, 4)[:, :, 3]
            out[a > 128] = idx
        return out


def write_png_sheet(path, frames, pal, cols=3, scale=0.5):
    from PySide6.QtGui import QImage
    H, W = frames[0].shape
    h, w = int(H * scale), int(W * scale)
    ys = (np.arange(h) / scale).astype(int)
    xs = (np.arange(w) / scale).astype(int)
    rows = int(math.ceil(len(frames) / cols))
    gap = 6
    sheet = np.full((rows * h + (rows + 1) * gap, cols * w + (cols + 1) * gap), BG, np.uint8)
    for k, f in enumerate(frames):
        r, c = divmod(k, cols)
        y0, x0 = gap + r * (h + gap), gap + c * (w + gap)
        sheet[y0:y0 + h, x0:x0 + w] = f[ys][:, xs]
    rgb = np.ascontiguousarray(pal[sheet])
    img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format_RGB888)
    img.copy().save(str(path))


# ---------------------------------------------------------------- the run
def find_program(run: Path, stem: str, name: str):
    for suf in (".mod", ".src", ".script"):
        p = run / "{}_{}{}".format(stem, name, suf)
        if p.exists():
            return p
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="statue run folder (examples/statue_turntable.py output)")
    ap.add_argument("--out", default=str(HERE.parent / "docs" / "media" / "statue_replay_irb6700.gif"))
    ap.add_argument("--sheet", default=str(HERE.parent / "docs" / "media" / "statue_replay_sheet.png"))
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--cell", type=float, default=6.0, help="voxel stock cell, mm (roughing and finishing)")
    ap.add_argument("--frames", type=int, default=170, help="about this many frames in all")
    ap.add_argument("--delay", type=int, default=8, help="frame delay, 1/100 s")
    ap.add_argument("--max-cut-table-step", type=float, default=0.5,
                    help="deg per sample: a feed sample with a larger table step is not cut (see the module text)")
    ap.add_argument("--limit-cuts", type=int, default=0, help="check runs: cut only the first N samples per phase")
    ap.add_argument("--dump", default="", help="also write every frame as DIR/frame_NNN.png (review)")
    a = ap.parse_args(argv)
    import manifold3d as mf
    from lithocam.studio.core import lc

    t_start = time.perf_counter()
    run = Path(a.run)
    st_path = sorted(run.glob("*.lcs.json"))[0]
    stem = st_path.name[:-len(".lcs.json")]
    station = program.Station.load(st_path)
    robot = program.load_robot(station.robot)
    tools = {t.id: t for t in lc.read_tool_library(station.tool_library).tools}
    W0 = station.work_frame()
    s = station.stock
    lo = np.array([s["xmin"], s["ymin"], s["zmin"]], float)
    hi = np.array([s["xmax"], s["ymax"], s["zmax"]], float)
    progs = []
    for p in station.programs:
        f = find_program(run, stem, p.name)
        if f is None:
            print("no posted program for", p.name)
            continue
        ex = replay.load_program(f, station, robot)
        kinds = {getattr(tools.get(sg.tool), "kind", None) for sg in ex.segments if sg.feed.any()}
        wire = bool(kinds) and all(k in (lc.ToolKind.DiamondWire, lc.ToolKind.MultiWireSaw) for k in kinds)
        progs.append((p.name, f, ex, wire))
        print("{}: {} samples ({})".format(f.name, len(ex.joints()), ex.messages[0]))
    wire_progs = [x for x in progs if x[3]]
    mill_progs = [x for x in progs if not x[3]]
    rough, finish = mill_progs[:1], mill_progs[1:]

    # ------------------------------------------------ scene
    Wpx = int(a.width)
    Hpx = int(round(Wpx * 2 / 3))
    pal = palette()
    wc = W0[:3, 3]
    eye = wc + np.array([1.45, -3.35, 1.75])
    rast = Raster(Wpx, Hpx, eye, wc + np.array([-0.78, 0.05, 0.55]), fov_deg=40.0)
    caps = Captions(Wpx, Hpx)
    meshes = link_meshes(robot)
    floor = np.array([[[-1.0, -2.0, 0.0], [3.6, -2.0, 0.0], [3.6, 2.0, 0.0]],
                      [[-1.0, -2.0, 0.0], [3.6, 2.0, 0.0], [-1.0, 2.0, 0.0]]])
    rast.tris(floor, "floor")
    g0 = [[x, -2.0, 0.001] for x in np.arange(-1.0, 3.61, 0.5)] + [[-1.0, y, 0.001] for y in np.arange(-2.0, 2.01, 0.5)]
    g1 = [[x, 2.0, 0.001] for x in np.arange(-1.0, 3.61, 0.5)] + [[3.6, y, 0.001] for y in np.arange(-2.0, 2.01, 0.5)]
    rast.lines(g0, g1, GRID, width=1, bias=0.0)
    background = rast.snapshot()
    tt = station.turntable or {}
    table_tris = cylinder_tris(float(tt.get("diameter", 0.8)) / 2, float(tt.get("height", 0.04)), 48,
                               -float(tt.get("height", 0.04)) - 0.002)
    pedestal = cylinder_tris(0.18, wc[2] - 0.04, 24, -wc[2])
    half, depth, _src = process.wire_bow_geometry(station.robot, robot)
    sp = station.spindle_model()

    def draw_cell(state, e, wire_on, stock_tris, extra=None, tool=None):
        rast.restore(background)
        W = turned_work(station, e)
        rast.tris(apply(W0, pedestal), "table")
        rast.tris(apply(W, table_tris), "table")
        r_t = float(tt.get("diameter", 0.8)) / 2
        rast.lines([W[:3, 3] + W[:3, :3] @ [0.0, 0.0, 0.001]], [W[:3, 3] + W[:3, :3] @ [r_t, 0.0, 0.001]], MARK)
        for link, tris in meshes.items():
            if link.startswith("wiresaw") and not wire_on:
                continue
            if link in state["links"]:
                rast.tris(apply(state["links"][link], tris), "robot_dark" if link.startswith("wiresaw") or
                          link == "base_link" else "robot")
        if tool is not None:
            F = state["links"][robot.tcp_link]
            for name, dmm, length, Fm in sp.solids(spindles.cutter_parts(tool, spindles.stickout(tool))):
                t = cylinder_tris(dmm / 2000, length / 1000, 20, 0.0)
                t = t @ Fm[:3, :3].T + Fm[:3, 3] / 1000
                rast.tris(apply(F, t), "cutter" if name in ("flutes", "shank") else "spindle")
        if stock_tris is not None and len(stock_tris):
            rast.tris(stock_tris, "stock", cull=True)
        if extra is not None:
            extra()
        if wire_on:
            T = state["links"][robot.tcp_link]
            pa = T[:3, :3] @ np.array([-half, 0, depth]) / 1000 + T[:3, 3]
            pb = T[:3, :3] @ np.array([half, 0, depth]) / 1000 + T[:3, 3]
            rast.lines([pa], [pb], WIRE, width=2, bias=0.003)

    frames, delays, sheet_pick = [], [], []
    title = "ABB IRB 6700 with a turntable as E1: a 1 m statue, replayed from the posted RAPID programs"

    def caption(phase_text, sub, progress):
        f = rast.frame()
        m = caps.mask([(12, 22, title, 15, True, TEXT), (12, 42, phase_text, 14, False, TEXT),
                       (12, Hpx - 14, sub, 12, False, TEXT_DIM)])
        f[m != 255] = m[m != 255]
        bar = int(round((Wpx - 24) * min(max(progress, 0.0), 1.0)))
        f[Hpx - 6:Hpx - 3, 12:12 + bar] = BAR
        return f

    def add(f, delay=None):
        frames.append(f)
        delays.append(a.delay if delay is None else delay)

    n_total = max(int(a.frames), 60)
    n_wire = int(n_total * 0.36) if wire_progs else 0
    n_rough = int((n_total - n_wire) * 0.48) if rough else 0
    n_fin = n_total - n_wire - n_rough
    sub_note = "coarse planning run: 24 mm finishing stepover, about 25% of the surface finished to 1 mm"

    # ------------------------------------------------ 1. wire saw
    blank_mf = mf.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))
    for name, f, ex, _w in wire_progs:
        cuts = json.loads(Path(station.ruled_path).read_text(encoding="utf-8"))
        wt = next((tools[sg.tool] for sg in ex.segments if sg.feed.any() and sg.tool in tools), None)
        r = (float(wt.diameter) / 2) if wt is not None else 3.6
        faces = [WireFace(mf, fc, r, lo, hi) for fc in cuts["faces"] if fc.get("label", "wire") == "wire"]
        pl = replay.Player(ex, robot)
        # per sample: which face and ruling the wire is on (part frame), from the replayed joints and E1
        on = []
        for i in range(len(pl)):
            stt = pl.state(i)
            if not stt["feed"]:
                on.append(None)
                continue
            T = np.linalg.inv(turned_work(station, stt["e1"])) @ stt["links"][robot.tcp_link]
            T[:3, 3] *= 1000
            wa, wb = process.wire_ends({"half": half, "depth": depth}, T)
            wdir = (wb - wa) / np.linalg.norm(wb - wa)
            best = None
            for fi, wf in enumerate(faces):
                h_ = wf.nearest((wa + wb) / 2, wdir)
                if h_ is not None and h_[1] < 40.0 and (best is None or h_[1] < best[2]):
                    best = (fi, h_[0], h_[1])
            on.append(best)
        face_samples = {fi: [i for i, o in enumerate(on) if o is not None and o[0] == fi] for fi in range(len(faces))}
        print("wire: samples on faces", {fi: len(v) for fi, v in face_samples.items()})
        order = sorted((v[0], fi) for fi, v in face_samples.items() if v)
        stock = blank_mf
        per_face = max(4, (n_wire - 6 * len(order)) // max(len(order), 1))
        for fno, (_first, fi) in enumerate(order):
            wf = faces[fi]
            idx = face_samples[fi]
            done = 0
            pick = [idx[int(round(k))] for k in np.linspace(0, len(idx) - 1, per_face)]
            for j, i in enumerate(pick):
                reach = max(on[k][1] for k in idx if k <= i)
                if reach > done:
                    kf = wf.kerf(done, reach)
                    if kf is not None:
                        stock = stock - kf
                    done = reach
                stt = pl.state(i)
                W = turned_work(station, stt["e1"])
                draw_cell(stt, stt["e1"], True, manifold_tris(stock, W))
                add(caption("1/3  Wire saw: face {} of {}, ruling {} of {} ({}, table {:.0f} deg)".format(
                    fno + 1, len(order), done + 1, len(wf.P0), f.name, math.degrees(stt["e1"])), sub_note,
                    (fno + (j + 1) / len(pick)) / len(order) / 3))
                if j == len(pick) // 2:
                    sheet_pick.append(len(frames) - 1)
            # the face is cut through: the offcut falls away
            keep = wf.kept()
            off = stock - keep
            stock = mf.Manifold.batch_boolean([stock, keep], mf.OpType.Intersect)
            pieces = off.decompose() if not off.is_empty() else []
            vol = sum(pc.volume() for pc in pieces)
            pieces = [pc for pc in pieces if pc.volume() > 0.02 * vol]     # slivers between kerf hulls: not drawn
            stt = pl.state(idx[-1])
            W = turned_work(station, stt["e1"])
            c0 = (lo + hi) / 2
            for t in range(1, 5):
                moved = []
                for pc in pieces:
                    bb = np.asarray(pc.bounding_box(), float).reshape(2, 3)
                    out_dir = (bb.mean(0) - c0) * np.array([1.0, 1.0, 0.0])
                    nrm = np.linalg.norm(out_dir)
                    out_dir = out_dir / nrm if nrm > 1e-9 else np.array([1.0, 0.0, 0.0])
                    off_v = out_dir * 140.0 * t + np.array([0.0, 0.0, -30.0 * t * t])
                    moved.append(manifold_tris(pc.translate(tuple(off_v)), W))
                draw_cell(stt, stt["e1"], True, manifold_tris(stock, W),
                          extra=lambda m=moved: [rast.tris(x, "offcut", cull=True) for x in m])
                add(caption("1/3  Wire saw: face {} cut through, the offcut is taken away".format(fno + 1),
                            sub_note, (fno + 1) / len(order) / 3), a.delay + 4)
        blank_mf = stock
    mesh_bl = blank_mf.to_mesh()
    V_bl, F_bl = np.asarray(mesh_bl.vert_properties)[:, :3], np.asarray(mesh_bl.tri_verts)
    print("blank: {:.1f} dm3 of a {:.1f} dm3 block, {:.0f} s".format(
        blank_mf.volume() / 1e6, float(np.prod(hi - lo)) / 1e6, time.perf_counter() - t_start))
    if frames:
        add(frames[-1], 60)
        sheet_pick.append(len(frames) - 1)

    # ------------------------------------------------ 2 and 3. milling on the voxel stock
    sdf = SdfStock.from_mesh(V_bl, F_bl, float(a.cell))
    print("voxel stock {} cells of {:g} mm, {:.0f} s".format("x".join(str(v) for v in sdf.shape), a.cell,
                                                            time.perf_counter() - t_start))
    models = {}
    for phase, plist, nfr, label in ((2, rough, n_rough, "Roughing"), (3, finish, n_fin, "Finishing")):
        if not plist:
            continue
        # every feed sample of the phase in order: (program, segment, k)
        cuts_all = []
        for name, f, ex, _w in plist:
            for si, sg in enumerate(ex.segments):
                if sg.feed.any():
                    cuts_all += [(f, ex, si, k) for k in range(len(sg.q)) if sg.feed[k]]
        if a.limit_cuts > 0:
            cuts_all = cuts_all[:a.limit_cuts]
        n = len(cuts_all)
        if not n:
            continue
        stops = sorted(set(int(round(v)) for v in np.linspace(0, n - 1, nfr)))
        tool_names = []
        for name, f, ex, _w in plist:
            for sg in ex.segments:
                if sg.feed.any() and sg.tool not in tool_names:
                    tool_names.append(sg.tool)
        poses = {}

        def part_poses(ex, si):
            key = (id(ex), si)
            if key not in poses:
                poses.clear()
                sg = ex.segments[si]
                keep = robot.tcp_offset.copy()
                robot.tcp_offset = sg.tcp_offset
                T = robot.tcp_many(sg.q)
                robot.tcp_offset = keep
                e = sg.e1 if sg.e1 is not None else np.full(len(sg.q), sg.yaw)
                Winv = np.linalg.inv(W0)
                c, s_ = np.cos(-e), np.sin(-e)
                Rz = np.tile(np.eye(4), (len(e), 1, 1))
                Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1] = c, -s_, s_, c
                P = Rz @ (Winv @ T)
                P[:, :3, 3] *= 1000.0
                poses[key] = P
            return poses[key]

        at = 0
        skipped = 0
        t_ph = time.perf_counter()
        for j, stop in enumerate(stops):
            while at <= stop:
                f, ex, si, k = cuts_all[at]
                sg = ex.segments[si]
                swing = sg.e1 is not None and k > 0 and                     abs(float(sg.e1[k] - sg.e1[k - 1])) > math.radians(a.max_cut_table_step)
                skipped += 1 if swing else 0
                if k > 0 and sg.feed[k - 1] and sg.tool in tools and not swing:
                    if sg.tool not in models:
                        try:
                            models[sg.tool] = process.tool_model(tools[sg.tool], station.robot, robot)
                        except ValueError as e:
                            print("no stock model for", sg.tool, e)
                            models[sg.tool] = None
                    m = models[sg.tool]
                    if m is not None:
                        P = part_poses(ex, si)
                        process.cut_step(sdf, m, P[k - 1], P[k])
                at += 1
            f, ex, si, k = cuts_all[stop]
            sg = ex.segments[si]
            pl = replay.Player(ex, robot)
            gi = int(pl.ends[si - 1]) + k if si > 0 else k
            stt = pl.state(gi)
            V, F = sdf.mesh()
            W = turned_work(station, stt["e1"])
            draw_cell(stt, stt["e1"], False, to_world_tris(V, F, W), tool=tools.get(sg.tool))
            add(caption("{}/3  {} with {} ({}, table {:.0f} deg)".format(
                phase, label, sg.tool, f.name, math.degrees(stt["e1"]) % 360), sub_note,
                (phase - 1 + (j + 1) / len(stops)) / 3))
            if j in (len(stops) // 2,):
                sheet_pick.append(len(frames) - 1)
            if j % 10 == 0:
                print("  {} frame {}/{}: {} of {} cuts, {:.0f} s".format(label, j + 1, len(stops), at, n,
                                                                       time.perf_counter() - t_ph))
        print("  {}: {} feed samples, {} not cut (table step over {:g} deg), stock now {:.1f} dm3".format(
            label, n, skipped, a.max_cut_table_step, sdf.volume() / 1e6))
        add(frames[-1], 120 if phase == 3 else 50)
        sheet_pick.append(len(frames) - 1)

    if a.dump:
        Path(a.dump).mkdir(parents=True, exist_ok=True)
        for k, f in enumerate(frames):
            write_png_sheet(Path(a.dump) / "frame_{:03d}.png".format(k), [f], pal, cols=1, scale=1.0)
    n_written = write_gif(a.out, frames, pal, delays)
    size = Path(a.out).stat().st_size
    pick = sorted(set(sheet_pick))
    if len(pick) > 6:
        pick = [pick[int(round(v))] for v in np.linspace(0, len(pick) - 1, 6)]
    write_png_sheet(a.sheet, [frames[i] for i in pick], pal)
    print("GIF {}: {} frames ({} stored), {:.2f} MB, {}x{}; sheet {} ({} frames); {:.0f} s".format(
        a.out, len(frames), n_written, size / 1e6, Wpx, Hpx, a.sheet, len(pick), time.perf_counter() - t_start))
    return 0


if __name__ == "__main__":
    sys.exit(main())
