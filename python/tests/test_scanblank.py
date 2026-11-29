# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Scanned blank as stock (lithocam.scanblank): LAS and E57 readers against files written here to the format
specifications, streamed voxel downsampling, marker files, cloud cleaning, the solid and the fit of a design inside
the blank (margin, fixed up direction, joint planes)."""
import math
import os
import struct

import numpy as np
import pytest

from lithocam import scanblank as SB


# ---------------------------------------------------------------- writers (format specifications)
def write_las(path, P, scale=0.001, offset=(0.0, 0.0, 0.0), fmt=0, minor=2):
    """Minimal LAS 1.minor file: public header block (227 bytes, 375 for 1.4), no VLRs, point format fmt."""
    rlen = {0: 20, 1: 28, 2: 26, 3: 34, 6: 30}[fmt]
    hsize = 375 if minor >= 4 else 227
    X = np.round((np.asarray(P) - offset) / scale).astype("<i4")
    h = bytearray(hsize)
    h[0:4] = b"LASF"
    h[24], h[25] = 1, minor
    struct.pack_into("<H", h, 94, hsize)
    struct.pack_into("<I", h, 96, hsize)
    h[104] = fmt
    struct.pack_into("<H", h, 105, rlen)
    struct.pack_into("<I", h, 107, 0 if minor >= 4 else len(P))
    struct.pack_into("<3d", h, 131, scale, scale, scale)
    struct.pack_into("<3d", h, 155, *offset)
    if minor >= 4:
        struct.pack_into("<Q", h, 247, len(P))
    rec = np.zeros(len(P), dtype=[("xyz", "<i4", (3,)), ("rest", "V{}".format(rlen - 12))])
    rec["xyz"] = X
    with open(path, "wb") as f:
        f.write(bytes(h))
        f.write(rec.tobytes())


def _pack_bits(vals, bits):
    out, acc, n = bytearray(), 0, 0
    for v in vals:
        acc |= int(v) << n
        n += bits
        while n >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            n -= 8
    if n:
        out.append(acc & 0xFF)
    return bytes(out)


def write_e57(path, P, mode="scaled", page=1024, per_packet=300, pose=None):
    """E57 (ASTM E2807) with one data3D scan: cartesian X, Y, Z as ScaledInteger (0.1 mm, bitpack) or double Float,
    an Integer row index and an invalid state; points split over several data packets; pages with CRC slots."""
    P = np.asarray(P, float)
    n = len(P)
    lo = np.floor(P.min() / 1e-4) - 2
    hi = np.ceil(P.max() / 1e-4) + 2
    bits = int(math.ceil(math.log2(hi - lo + 1)))
    rows = np.arange(n) % 37
    inv = np.zeros(n, int)
    inv[::50] = 1                                   # every 50th point invalid
    streams = []
    for a in range(0, n, per_packet):
        b = min(n, a + per_packet)
        bufs = []
        for k in range(3):
            if mode == "scaled":
                bufs.append(("int", np.round(P[a:b, k] / 1e-4).astype(np.int64) - int(lo), bits))
            else:
                bufs.append(("raw", P[a:b, k].astype("<f8").tobytes(), 0))
        bufs.append(("int", rows[a:b], 6))
        bufs.append(("int", inv[a:b], 2))
        streams.append(bufs)
    # bit streams are continuous per field across packets: pack all, then cut per packet in bytes
    fields = []
    for k in range(5):
        if streams[0][k][0] == "raw":
            fields.append([s[k][1] for s in streams])
        else:
            allv = np.concatenate([s[k][1] for s in streams])
            blob = _pack_bits(allv, streams[0][k][2])
            cuts = np.linspace(0, len(blob), len(streams) + 1).astype(int)
            fields.append([blob[cuts[i]:cuts[i + 1]] for i in range(len(streams))])
    packets = []
    for i in range(len(streams)):
        bl = [f[i] for f in fields]
        body = struct.pack("<{}H".format(len(bl)), *[len(x) for x in bl]) + b"".join(bl)
        L = 6 + len(body)
        L += (-L) % 4
        pk = struct.pack("<BBHH", 1, 0, L - 1, len(bl)) + body
        packets.append(pk + b"\0" * (L - len(pk)))
    data = b"".join(packets)
    logical = bytearray()
    sec_off_logical = 48
    data_logical = sec_off_logical + 32
    phys = lambda lg: (lg // (page - 4)) * page + lg % (page - 4)      # noqa: E731
    section = struct.pack("<B7xQQQ", 1, 32 + len(data), phys(data_logical), 0)
    logical += b"\0" * 48 + section + data
    proto = ("<cartesianX type=\"ScaledInteger\" minimum=\"{lo}\" maximum=\"{hi}\" scale=\"1e-4\"/>"
             "<cartesianY type=\"ScaledInteger\" minimum=\"{lo}\" maximum=\"{hi}\" scale=\"1e-4\"/>"
             "<cartesianZ type=\"ScaledInteger\" minimum=\"{lo}\" maximum=\"{hi}\" scale=\"1e-4\"/>"
             ).format(lo=int(lo), hi=int(hi)) if mode == "scaled" else \
        "".join("<cartesian{} type=\"Float\"/>".format(c) for c in "XYZ")
    proto += ("<rowIndex type=\"Integer\" minimum=\"0\" maximum=\"36\"/>"
              "<cartesianInvalidState type=\"Integer\" minimum=\"0\" maximum=\"2\"/>")
    w, x, y, z, tx, ty, tz = pose if pose is not None else (1, 0, 0, 0, 0, 0, 0)
    xml = ("<?xml version=\"1.0\"?><e57Root type=\"Structure\" xmlns=\"http://www.astm.org/COMMIT/E57/2010-e57-v1.0\">"
           "<data3D type=\"Vector\"><vectorChild type=\"Structure\"><name type=\"String\">test</name>"
           "<pose type=\"Structure\"><rotation type=\"Structure\"><w type=\"Float\">{}</w><x type=\"Float\">{}</x>"
           "<y type=\"Float\">{}</y><z type=\"Float\">{}</z></rotation><translation type=\"Structure\">"
           "<x type=\"Float\">{}</x><y type=\"Float\">{}</y><z type=\"Float\">{}</z></translation></pose>"
           "<points type=\"CompressedVector\" fileOffset=\"{}\" recordCount=\"{}\"><prototype type=\"Structure\">{}"
           "</prototype><codecs type=\"Vector\"/></points></vectorChild></data3D></e57Root>").format(
        w, x, y, z, tx, ty, tz, phys(sec_off_logical), n, proto).encode()
    xml_logical = len(logical)
    logical += xml
    out = bytearray()
    for a in range(0, len(logical), page - 4):
        out += logical[a:a + page - 4].ljust(page - 4, b"\0") + b"\0\0\0\0"
    struct.pack_into("<8sIIQQQQ", out, 0, b"ASTM-E57", 1, 0, len(out), phys(xml_logical), len(xml), page)
    with open(path, "wb") as f:
        f.write(bytes(out))


def _box_cloud(lo, hi, step, rng=None):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    pts = []
    for ax in range(3):
        o = [k for k in range(3) if k != ax]
        u = np.arange(lo[o[0]], hi[o[0]] + 1e-9, step)
        v = np.arange(lo[o[1]], hi[o[1]] + 1e-9, step)
        U, Vv = np.meshgrid(u, v)
        for side in (lo[ax], hi[ax]):
            Q = np.zeros((U.size, 3))
            Q[:, ax], Q[:, o[0]], Q[:, o[1]] = side, U.ravel(), Vv.ravel()
            pts.append(Q)
    P = np.unique(np.round(np.vstack(pts), 6), axis=0)
    if rng is not None:
        P = P + rng.normal(0, 0.05, P.shape)
    return P


# ---------------------------------------------------------------- readers
@pytest.mark.parametrize("minor,fmt", [(2, 0), (2, 3), (4, 6)])
def test_las_reader_round_trips(tmp_path, minor, fmt):
    rng = np.random.default_rng(1)
    P = rng.uniform(-50, 50, (5000, 3)) + [1000.0, 2000.0, 30.0]
    f = tmp_path / "c.las"
    write_las(f, P, 0.001, (1000.0, 2000.0, 0.0), fmt, minor)
    Q, info = SB.read_las(f)
    assert len(Q) == 5000 and np.max(np.abs(Q - P)) <= 0.0005 + 1e-9
    Qd, info = SB.stream_cloud(f, voxel=10.0)
    assert info["points_in"] == 5000 and 100 < len(Qd) < 5000
    lz = tmp_path / "c.laz"
    lz.write_bytes(f.read_bytes())
    with pytest.raises(ValueError, match="LAZ"):
        SB.read_las(lz)


@pytest.mark.parametrize("mode", ["scaled", "float"])
def test_e57_reader_round_trips_across_packets_and_pages(tmp_path, mode):
    rng = np.random.default_rng(2)
    P = rng.uniform(-2.0, 3.0, (2000, 3))
    f = tmp_path / "s.e57"
    c, s = math.cos(0.3), math.sin(0.3)                       # pose: 0.6 rad about z, then a translation
    write_e57(f, P, mode, pose=(c, 0, 0, s, 1.5, -2.0, 0.25))
    info = SB.e57_scans(f)
    assert len(info) == 1 and info[0]["records"] == 2000
    cols = {}
    for ch in SB.iter_e57(f, columns=True):
        for k, v in ch.items():
            cols.setdefault(k, []).append(v)
    cols = {k: np.concatenate(v) for k, v in cols.items()}
    tol = 0.5e-4 + 1e-9 if mode == "scaled" else 1e-12
    assert np.max(np.abs(np.column_stack([cols["cartesian" + a] for a in "XYZ"]) - P)) <= tol
    assert np.array_equal(cols["rowIndex"], np.arange(2000) % 37)
    Q, inf = SB.read_e57(f)                                    # mm, invalid dropped, pose applied
    R = np.array([[math.cos(0.6), -math.sin(0.6), 0], [math.sin(0.6), math.cos(0.6), 0], [0, 0, 1]])
    want = (P[np.arange(2000) % 50 != 0] @ R.T + [1.5, -2.0, 0.25]) * 1000.0
    assert len(Q) == len(want) and np.max(np.abs(Q - want)) <= tol * 1000 * 2


@pytest.mark.skipif(not os.environ.get("LITHOCAM_E57_SAMPLE"), reason="set LITHOCAM_E57_SAMPLE to a scanner E57")
def test_e57_reader_on_a_scanner_file():
    p = os.environ["LITHOCAM_E57_SAMPLE"]
    s = SB.e57_scans(p)[0]
    cols = {}
    for ch in SB.iter_e57(p, scans=[0], columns=True):
        for k, v in ch.items():
            cols.setdefault(k, []).append(v)
    cols = {k: np.concatenate(v) for k, v in cols.items()}
    P = np.column_stack([cols["cartesian" + a] for a in "XYZ"])
    ok = cols.get("cartesianInvalidState", np.zeros(len(P))) == 0
    assert len(P) == s["records"]
    if s["bounds"]:
        assert np.all((P[ok] >= np.array(s["bounds"][0]) - 1e-4) & (P[ok] <= np.array(s["bounds"][1]) + 1e-4))


def test_streamed_text_and_ply_match_the_whole_file(tmp_path):
    rng = np.random.default_rng(3)
    P = rng.uniform(0, 100, (3000, 3))
    t = tmp_path / "c.xyz"
    np.savetxt(t, np.column_stack([P, rng.uniform(0, 1, 3000)]))
    ply = tmp_path / "c.ply"
    head = "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\n" \
           "property float z\nproperty uchar red\nend_header\n".format(len(P))
    rec = np.zeros(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1")])
    rec["x"], rec["y"], rec["z"] = P.T
    ply.write_bytes(head.encode() + rec.tobytes())
    for f in (t, ply):
        Q, info = SB.stream_cloud(f, voxel=0.0)
        assert np.allclose(np.sort(Q, axis=0), np.sort(P, axis=0), atol=1e-4)
        D, info = SB.stream_cloud(f, voxel=20.0)
        assert info["points_in"] == 3000 and len(D) <= 6 * 6 * 6
    sink = SB.VoxelSink(20.0)
    for a in range(0, 3000, 700):                              # chunked = one pass
        sink.add(P[a:a + 700])
    one = SB.VoxelSink(20.0)
    one.add(P)
    assert np.allclose(np.sort(sink.points(), axis=0), np.sort(one.points(), axis=0))


def test_marker_files_and_transform(tmp_path):
    csv = tmp_path / "m.csv"
    rng = np.random.default_rng(4)
    W = rng.uniform(0, 1000, (5, 3))
    th = 0.4
    R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    M = (W - [10, 20, 30]) @ R                                 # model = R^T (W - t)
    lines = ["# label, world, model"] + ["T{}, {}, {}, {}, {}, {}, {}".format(i, *W[i], *M[i]) for i in range(5)]
    lines.append("1.0 2.0 3.0")
    csv.write_text("\n".join(lines))
    mk = SB.read_markers(csv)
    assert [m.label for m in mk][:2] == ["T0", "T1"] and mk[-1].label == "M000" and mk[-1].model is None
    T, rep = SB.marker_transform(mk)
    assert rep["rms_mm"] < 1e-6 and np.allclose(T[:3, :3], R)
    Ts, reps = SB.marker_transform([SB.Marker(m.label, m.world, m.model / 2) for m in mk[:5]], scale=True)
    assert reps["scale"] == pytest.approx(2.0) and reps["rms_mm"] < 1e-6
    dxf = tmp_path / "m.dxf"
    dxf.write_text("0\nSECTION\n2\nENTITIES\n0\nPOINT\n8\ntarget 1\n10\n1.5\n20\n2.5\n30\n3.5\n0\nPOINT\n10\n4\n20\n5\n"
                   "0\nENDSEC\n0\nEOF\n")
    d = SB.read_markers(dxf)
    assert d[0].label == "target 1" and np.allclose(d[0].world, [1.5, 2.5, 3.5]) and np.allclose(d[1].world, [4, 5, 0])
    xml = tmp_path / "doc.xml"
    xml.write_text("<document><chunk><markers><marker id='0' label='A'><reference x='1' y='2' z='3' enabled='1'/>"
                   "</marker><marker id='1' label='B'/></markers></chunk></document>")
    x = SB.read_markers(xml)
    assert len(x) == 1 and x[0].label == "A" and np.allclose(x[0].world, [1, 2, 3])
    with pytest.raises(ValueError, match="3 or more"):
        SB.marker_transform(d)


def test_cleaning_removes_outliers_and_islands():
    rng = np.random.default_rng(5)
    P = _box_cloud([0, 0, 0], [100, 80, 60], 4.0, rng)
    noise = rng.uniform(-200, 300, (40, 3))
    noise = noise[np.all((noise < -20) | (noise > 120), axis=1)]
    island = rng.normal([300, 300, 300], 2.0, (30, 3))
    Q, rep = SB.clean(np.vstack([P, noise, island]), k=8, std_ratio=2.0, radius=0.0, component_cell=8.0,
                      min_share=0.05)
    assert rep["points_out"] >= 0.99 * len(P)                 # a few box corners may go (fewer neighbours)
    assert not np.any(np.linalg.norm(Q - [300, 300, 300], axis=1) < 20)
    assert np.all(np.all((Q > -10) & (Q < 130), axis=1))
    keep = SB.radius_outliers(np.vstack([P, [[500.0, 500, 500]]]), radius=6.0, min_neighbours=2)
    assert not keep[-1] and keep[:-1].mean() > 0.99


# ---------------------------------------------------------------- blank and fit
def _box_mesh(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    V = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return V, F


def _design(lx, ly, lz, n=6):
    """Points on the surface of a box centred at the origin (the design's vertices)."""
    return _box_cloud([-lx / 2, -ly / 2, -lz / 2], [lx / 2, ly / 2, lz / 2], min(lx, ly, lz) / n)


@pytest.mark.parametrize("method", ["pat", "closing", "columns"])
def test_blank_from_a_box_scan_is_solid(method):
    P = _box_cloud([0, 0, 0], [100, 80, 60], 2.5)
    b = SB.blank_from_cloud(P, 5.0, method)
    assert b.info["volume_mm3"] == pytest.approx(100 * 80 * 60, rel=0.12)
    assert b.inside(np.array([[50, 40, 30.0]]))[0] and not b.inside(np.array([[150, 40, 30.0]]))[0]
    c = b.clearance(np.array([[50, 40, 30.0], [50, 40, 70.0]]))
    assert c[0] == pytest.approx(30.0, abs=1.5) and c[1] == pytest.approx(-10.0, abs=1.5)
    V, F = b.stock.mesh()
    assert len(F) > 0


def test_the_point_route_keeps_the_volume_at_cells_finer_than_the_scan():
    """A block scanned from above (top and sides, no bottom) at 2.5 mm spacing on a 1.5 mm grid: the default point
    route (pointsdf.sdf_stock, floor as a box cut) keeps the volume; the voxel 'columns' route loses most of it
    (empty columns between the samples) and says so in a warning."""
    P = _box_cloud([0, 0, 0], [100, 80, 60], 2.5)
    P = P[P[:, 2] > 1e-6]                                    # open at the bottom: the block stands on the floor
    true = 100 * 80 * 60
    b = SB.blank_from_cloud(P, 1.5, floor_z=0.0)
    assert b.info["method"] == "pat" and not b.info["warnings"]
    assert b.info["volume_mm3"] == pytest.approx(true, rel=0.03)
    with pytest.warns(RuntimeWarning, match="columns"):
        c = SB.blank_from_cloud(P, 1.5, "columns", floor_z=0.0)
    assert c.info["warnings"] and c.info["volume_mm3"] < 0.8 * true
    assert abs(b.info["volume_mm3"] - true) < abs(c.info["volume_mm3"] - true)


def test_the_columns_route_is_the_fallback_with_a_warning():
    """Too few points for the point route: the columns route builds the stock and the warning says why."""
    P = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 10, 5.0], [5, 5, 8.0]])
    with pytest.warns(RuntimeWarning, match="could not build"):
        b = SB.blank_from_cloud(P, 2.0, floor_z=0.0)
    assert b.info["method"] == "columns" and "PointSdf" in b.info["warnings"][0]
    with pytest.raises(ValueError, match="method"):
        SB.blank_from_cloud(P, 2.0, "voxels")


def test_fit_centres_the_design_and_reports_the_margin_map():
    P = _box_cloud([0, 0, 0], [100, 80, 60], 2.5)
    b = SB.blank_from_cloud(P, 4.0, "closing")
    D = _design(60, 40, 30) + [500, -300, 20]                 # far away and off-centre: the fit moves it
    r = SB.fit(D, b, up=(0, 0, 1), samples=800, refine=2)
    assert r.fits and r.margin_mm == pytest.approx(15.0, abs=2.5)
    assert len(r.margin) == len(D) and r.report()["margin_p5_mm"] >= r.margin_mm - 1e-3
    Q = D @ r.T[:3, :3].T + r.T[:3, 3]
    assert np.allclose(r.T[:3, :3] @ [0, 0, 1], [0, 0, 1], atol=1e-9)        # up kept
    assert np.all(b.inside(Q))
    huge = SB.fit(_design(200, 40, 30), b, up=(0, 0, 1), samples=600, refine=1)
    assert not huge.fits and huge.margin_mm < 0


def test_fit_keeps_the_design_off_a_joint_plane():
    P = _box_cloud([0, 0, 0], [100, 80, 60], 2.5)
    b = SB.blank_from_cloud(P, 4.0, "closing")
    joint = SB.Plane(np.array([45.0, 0, 0]), np.array([1.0, 0, 0]))   # a joint across x at 45 mm
    r = SB.fit(_design(36, 30, 30), b, up=(0, 0, 1), planes=[joint], plane_clearance=2.0, samples=600)
    Q = _design(36, 30, 30) @ r.T[:3, :3].T + r.T[:3, 3]
    s = Q[:, 0] - 45.0
    assert (s.min() >= 2.0 - 1.0) or (s.max() <= -2.0 + 1.0)              # one side, 2 mm off
    assert r.plane_margins_mm[0] >= 1.0 and r.fits


def test_load_blank_from_files(tmp_path):
    V, F = _box_mesh([0, 0, 0], [100, 80, 60])
    import struct as st
    f = tmp_path / "blank.stl"
    with open(f, "wb") as fh:
        fh.write(b"\0" * 80 + st.pack("<I", len(F)))
        for t in F:
            fh.write(st.pack("<12fH", 0, 0, 0, *V[t].ravel(), 0))
    b = SB.load_blank(f, cell=4.0)
    assert b.info["source"] == "mesh" and b.info["volume_mm3"] == pytest.approx(480000, rel=0.05)
    las = tmp_path / "blank.las"
    write_las(las, _box_cloud([0, 0, 0], [100, 80, 60], 2.5))
    b2 = SB.load_blank(las, cell=4.0, voxel=2.0, clean_args={"k": 8, "std_ratio": 3.0})
    assert b2.info["source"] == "cloud" and b2.info["volume_mm3"] == pytest.approx(480000, rel=0.15)


try:
    from lithocam.studio.core import lc  # noqa: F401
    HAVE_CORE = True
except ImportError:
    HAVE_CORE = False


@pytest.mark.skipif(not HAVE_CORE, reason="_lithocam not built")
def test_api_blank_fit_and_stock(tmp_path):
    from lithocam.studio import api
    from test_studio_api import write_dome_stl
    stl = tmp_path / "dome.stl"
    write_dome_stl(stl, size=60.0, h=12.0)                    # 60 x 60 x 12 mm design, z from 0
    las = tmp_path / "blank.las"
    write_las(las, _box_cloud([1000, 2000, 0], [1100, 2090, 40], 2.5))
    s = api.Session("ur10e", material="granite")
    s.load_part(stl)
    info = s.load_blank(las, cell=4.0, clean={})
    assert info["source"] == "cloud" and info["box"]["xmin"] == pytest.approx(1000, abs=0.01)
    rep = s.fit_blank(up=(0, 0, 1), samples=600, refine=2)
    assert rep["fits"] and rep["margin_mm"] > 5.0
    out = s.use_blank(tmp_path / "blank_part.stl")
    st = out["stock"]
    assert st["xmin"] <= -30 and st["xmax"] >= 30 and st["zmin"] <= 0 and st["zmax"] >= 12   # blank holds the part
    assert (tmp_path / "blank_part.stl").stat().st_size > 84
    with pytest.raises(api.ApiError, match="not found"):
        s.load_blank(tmp_path / "missing.e57")
