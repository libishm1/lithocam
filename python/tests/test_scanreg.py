# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
"""lithocam.scanreg: readers, the C++ kernels against the numpy reference on the same inputs, registration from
far starts and from picked pairs, the comparison and its colour map."""
import json
import math
import struct

import numpy as np
import pytest

from lithocam import scanreg as sr
from lithocam import surfcompare as sc

needs_core = pytest.mark.skipif(sr.core() is None, reason="_lithocam without the registration kernels")


def _terrain(n=90, step=1.0):
    x = np.arange(n) * step
    X, Y = np.meshgrid(x, x)
    Z = 6 * np.sin(X / 13.0) * np.cos(Y / 19.0) + 2 * np.sin((X + 0.4 * Y) / 7.0) + 0.03 * X
    return Z


def _motion(deg, t, axis=(0.3, -0.5, 0.8)):
    a = np.asarray(axis, float)
    T = np.eye(4)
    T[:3, :3] = sc._rot(a / np.linalg.norm(a) * math.radians(deg))
    T[:3, 3] = t
    return T


def _cube_tris(s=10.0):
    c = np.array([[x, y, z] for x in (0, s) for y in (0, s) for z in (0, s)], float)
    f = [(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4), (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2),
         (1, 3, 7), (1, 7, 5)]
    return c[np.array(f)][:, ::-1]                       # outward winding


# ---------------------------------------------------------------- readers
def test_readers_stl_obj_ply_points_glb(tmp_path):
    tris = _cube_tris()
    # STL ascii and binary
    asc = tmp_path / "a.stl"
    with open(asc, "w") as f:
        f.write("solid t\n")
        for t in tris:
            f.write(" facet normal 0 0 0\n  outer loop\n")
            for v in t:
                f.write("   vertex {} {} {}\n".format(*v))
            f.write("  endloop\n endfacet\n")
        f.write("endsolid t\n")
    binp = tmp_path / "b.stl"
    with open(binp, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for t in tris:
            f.write(struct.pack("<12fH", 0, 0, 0, *t.ravel(), 0))
    for p in (asc, binp):
        s = sr.load_surface(p)
        assert len(s.V) == 8 and len(s.F) == 12 and s.kind == "mesh"
        # every vertex normal of a cube points away from the centre
        assert np.all(np.einsum("ij,ij->i", s.normals[:8], s.V - 5.0) > 0)
    # OBJ with a quad, slashes and negative indices
    obj = tmp_path / "q.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvn 0 0 1\nf 1//1 2//1 3//1 4//1\nf -4 -3 -2\n")
    V, F = sr.read_obj(obj)
    assert V.shape == (4, 3) and F.tolist() == [[0, 1, 2], [0, 2, 3], [0, 1, 2]]
    # PLY ascii (normals, a quad) and binary little-endian (triangles only, an extra element skipped)
    ply = tmp_path / "a.ply"
    ply.write_text("ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
                   "property float nx\nproperty float ny\nproperty float nz\nelement face 1\n"
                   "property list uchar int vertex_indices\nend_header\n"
                   "0 0 0 0 0 1\n1 0 0 0 0 1\n1 1 0 0 0 1\n0 1 0 0 0 1\n4 0 1 2 3\n")
    V, F, N = sr.read_ply(ply)
    assert V.shape == (4, 3) and F.tolist() == [[0, 1, 2], [0, 2, 3]] and np.allclose(N[:, 2], 1)
    Vb, Fb = sr.weld(tris)
    plyb = tmp_path / "b.ply"
    head = ("ply\nformat binary_little_endian 1.0\ncomment test\nelement vertex {}\nproperty double x\n"
            "property double y\nproperty double z\nproperty uchar red\nelement extra 2\nproperty int a\n"
            "element face {}\nproperty list uchar int vertex_indices\nend_header\n").format(len(Vb), len(Fb))
    with open(plyb, "wb") as f:
        f.write(head.encode("ascii"))
        for v in Vb:
            f.write(struct.pack("<dddB", *v, 7))
        f.write(struct.pack("<ii", 1, 2))
        for t in Fb:
            f.write(struct.pack("<Biii", 3, *t))
    V, F, N = sr.read_ply(plyb)
    assert np.allclose(V, Vb) and np.array_equal(F, Fb) and N is None
    # point clouds: xyz with a header, csv with extra columns, pts with a count line
    P = np.random.default_rng(0).uniform(0, 5, (50, 3))
    (tmp_path / "c.xyz").write_text("x y z\n" + "\n".join("{} {} {}".format(*p) for p in P))
    (tmp_path / "c.csv").write_text("x,y,z,i\n" + "\n".join("{},{},{},9".format(*p) for p in P))
    (tmp_path / "c.pts").write_text("50\n" + "\n".join("{} {} {} 1 2 3 4".format(*p) for p in P))
    for n in ("c.xyz", "c.csv", "c.pts"):
        assert np.allclose(sr.read_points(tmp_path / n), P)
    # GLB: one triangle primitive with indices, node translation 1, 2, 3
    pos = Vb.astype(np.float32).tobytes()
    idx = Fb.astype(np.uint32).tobytes()
    js = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
          "nodes": [{"mesh": 0, "translation": [1, 2, 3]}],
          "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
          "buffers": [{"byteLength": len(pos) + len(idx)}],
          "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                          {"buffer": 0, "byteOffset": len(pos), "byteLength": len(idx)}],
          "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(Vb), "type": "VEC3"},
                        {"bufferView": 1, "componentType": 5125, "count": Fb.size, "type": "SCALAR"}]}
    j = json.dumps(js).encode()
    j += b" " * (-len(j) % 4)
    b = pos + idx
    b += b"\0" * (-len(b) % 4)
    glb = tmp_path / "m.glb"
    glb.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(j) + 8 + len(b)) + struct.pack("<II", len(j), 0x4E4F534A)
                    + j + struct.pack("<II", len(b), 0x004E4942) + b)
    s = sr.load_surface(glb)
    assert len(s.V) == 8 and np.allclose(s.V.min(0), [1, 2, 3])


def test_zmap_run_and_heightfield_display(tmp_path):
    H = _terrain(40)
    run = tmp_path / "run.npz"
    np.savez(run, cell=np.float64(0.5), x0=np.float64(1.0), y0=np.float64(2.0), target=H,
             heights=np.stack([H + 1.0, H + 0.1]).astype(np.float32), names=np.array(["step 1", "step 2"]))
    m = sr.zmap_surface(run)
    t = sr.zmap_surface(run, which="target")
    assert m.kind == "heightfield" and len(m.points) == H.size
    assert np.allclose(m.points[:, 2] - t.points[:, 2], 0.1, atol=1e-6)
    assert np.allclose(m.V[:, :2].min(0), [1.0, 2.0])
    C = sr.display_colors(m, np.full(len(m.points), 0.05), 0.1)
    assert C.shape == (len(m.V), 3) and np.allclose(C, 1.0)        # all within tolerance: white


# ---------------------------------------------------------------- C++ against numpy
@needs_core
def test_cpp_nearest_equals_numpy_gridnn():
    lc = sr.core()
    rng = np.random.default_rng(3)
    P = rng.uniform(0, 50, (5000, 3))
    Q = np.vstack([rng.uniform(-5, 55, (2000, 3)), rng.uniform(300, 400, (50, 3))])
    d0, _ = sc.GridNN(P, 2.0).query(Q)
    r = lc.nearest_all(lc.GridNN(sr._flat(P), 0.0), sr._flat(Q))
    d1 = np.asarray(r.distance)
    i1 = np.asarray(r.index)
    assert np.allclose(d0, d1, rtol=0, atol=1e-12)
    assert np.allclose(np.linalg.norm(P[i1] - Q, axis=1), d0, atol=1e-12)


@needs_core
def test_cpp_and_numpy_compare_agree(monkeypatch):
    H = _terrain(80)
    B = sr.heightfield_surface(H, 1.0, name="design")
    A = sr.heightfield_surface(H + 0.2 * np.exp(-((np.arange(80) - 40.0) ** 2)[None, :] / 30.0), 1.0, name="cut")
    c = sr.compare(A, B, 0.05)
    monkeypatch.setenv("LITHOCAM_SCANREG", "numpy")
    assert sr.engine() == "numpy"
    n = sr.compare(A, B, 0.05)
    for d in ("result_to_reference", "reference_to_result"):
        for k in ("max", "mean", "rms", "p95", "p99", "max_above", "max_below"):
            assert c[d][k] == pytest.approx(n[d][k], abs=1e-9), (d, k)
    assert c["hausdorff"] == pytest.approx(n["hausdorff"], abs=1e-9)
    assert np.allclose(c["_signed_result"], n["_signed_result"], atol=1e-9)


@needs_core
def test_cpp_and_numpy_icp_recover_the_same_motion(monkeypatch):
    H = _terrain(100)
    B = sr.heightfield_surface(H, 1.0, name="design")
    M = _motion(1.5, [0.8, -0.6, 0.4])
    S = sr.Surface("scan", sr._apply(M, B.points[::3]), B.normals[::3] @ M[:3, :3].T, "cloud")
    truth = np.linalg.inv(M)
    rc = sr.register(S, B, "icp")
    monkeypatch.setenv("LITHOCAM_SCANREG", "numpy")
    rn = sr.register(S, B, "icp", max_iterations=80)
    probe = B.points[::50]
    for r in (rc, rn):
        err = np.abs(sr._apply(r.T, probe) - sr._apply(truth, probe)).max()
        assert err < 0.02, (r.engine, err)
    assert np.abs(sr._apply(rc.T, probe) - sr._apply(rn.T, probe)).max() < 0.02
    assert rc.engine == "c++" and rn.engine == "numpy"


# ---------------------------------------------------------------- registration
@needs_core
def test_auto_registration_from_a_far_start():
    H = _terrain(90)
    H[30:60, 50:70] += 5.0                                   # a block breaks the near-symmetry of the terrain
    B = sr.heightfield_surface(H, 1.0, name="design")
    M = _motion(35.0, [120.0, -40.0, 25.0])
    rng = np.random.default_rng(5)
    keep = rng.uniform(size=len(B.points)) > 0.3            # holes
    P = sr._apply(M, B.points[keep]) + rng.normal(0, 0.05, (keep.sum(), 3))
    S = sr.cloud_surface(P, name="scan")
    r = sr.register(S, B, "auto")
    probe = B.points[::40]
    err = np.abs(sr._apply(r.T @ M, probe) - probe).max()
    assert err < 0.1, err
    assert r.rms_after < 0.1 < r.rms_before


def test_pairs_registration_and_kabsch():
    H = _terrain(60)
    B = sr.heightfield_surface(H, 1.0, name="design")
    M = _motion(60.0, [300.0, 20.0, -10.0])
    S = sr.Surface("scan", sr._apply(M, B.points), B.normals @ M[:3, :3].T, "cloud")
    rng = np.random.default_rng(2)
    picks = rng.choice(len(B.points), 4, replace=False)
    pairs = [(S.points[i] + rng.normal(0, 0.3, 3), B.points[i]) for i in picks]     # picked by hand: 0.3 mm off
    r = sr.register(S, B, "pairs", pairs=pairs)
    assert r.pairs_rms < 1.5
    err = np.abs(sr._apply(r.T, S.points[::30]) - B.points[::30]).max()
    assert err < 0.02, err
    with pytest.raises(ValueError):
        sr.kabsch([[0, 0, 0], [1, 1, 1], [2, 2, 2]], [[0, 0, 0], [1, 1, 1], [2, 2, 2]])
    with pytest.raises(ValueError):
        sr.register(S, B, "pairs", pairs=pairs[:2])


# ---------------------------------------------------------------- comparison and colours
def test_compare_offset_and_cover():
    H = _terrain(60)
    B = sr.heightfield_surface(H, 1.0, name="design")
    A = sr.heightfield_surface(H[:, :30] + 0.3, 1.0, name="half scan")      # half the part, 0.3 above
    res = sr.compare(A, B, 0.1)
    st = res["result_to_reference"]
    assert st["mean"] == pytest.approx(0.3, abs=0.02) and st["max_below"] < 1e-9
    assert res["reference_samples_outside_cover"] > 0.3 * len(B.points)      # the unscanned half is left out
    assert res["reference_to_result"]["max"] < 1.0
    assert res["within_tolerance"] < 0.05


def test_colors_bands():
    C = sr.colors(np.array([0.0, 0.05, -0.05, 0.5, -0.5, np.nan]), 0.1, 0.5)
    assert np.allclose(C[:3], 1.0)
    assert np.allclose(C[3], [1, 0, 0]) and np.allclose(C[4], [0, 0, 1]) and np.allclose(C[5], 0.55)


def test_report_files(tmp_path):
    H = _terrain(30)
    B = sr.heightfield_surface(H, 1.0, name="design")
    A = sr.heightfield_surface(H + 0.02, 1.0, name="scan")
    res = {"scan vs design": sr.compare(A, B, 0.05)}
    md, js = sr.write_report(tmp_path / "r.md", "test", res, notes=["synthetic"])
    text = open(md, encoding="utf-8").read()
    assert "scan vs design" in text and "Hausdorff" in text
    data = json.load(open(js, encoding="utf-8"))
    assert "_signed_result" not in data["comparisons"]["scan vs design"]


# ---------------------------------------------------------------- studio API
@needs_core
def test_session_scan_api(tmp_path):
    from lithocam.studio import api
    H = _terrain(70)
    H[20:40, 30:50] += 4.0
    D = sr.heightfield_surface(H, 1.0)
    stl = tmp_path / "part.stl"
    T = D.V[D.F]
    with open(stl, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(T)))
        for t in T:
            f.write(struct.pack("<12fH", 0, 0, 0, *t.ravel(), 0))
    s = api.Session("ur10e")
    s.load_part(stl)
    M = _motion(3.0, [5.0, -3.0, 2.0])
    P = sr._apply(M, D.points)
    ply = tmp_path / "scan.ply"
    with open(ply, "wb") as f:
        f.write("ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\n"
                "property float z\nend_header\n".format(len(P)).encode("ascii"))
        f.write(P.astype(np.float32).tobytes())
    with pytest.raises(api.ApiError):
        s.register_scan()                                    # no scan yet
    s.load_scan(ply)
    r = s.register_scan("auto")
    assert np.abs(np.asarray(r["T"]) @ M - np.eye(4)).max() < 1e-3
    c = s.compare("scan", "design", 0.05)
    assert c["result_to_reference"]["p99"] < 0.05 and "_signed_result" not in c
    with pytest.raises(api.ApiError):
        s.compare("scan", "scan")
    with pytest.raises(api.ApiError):
        s.compare("milled", "design")                         # no milled result loaded
    json.dumps(r, allow_nan=False)                            # plain JSON (no NaN)
