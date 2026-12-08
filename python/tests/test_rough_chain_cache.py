# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The roughing chain made cheaper with the same results (2026-12-04): statue._shift_max by doubling windows gives
the values of the 2 r shifted passes it replaced (every dtype, axis, radius, the ends); the chain shared between
processes as a plan file (statue_ops._rough_chain, _shared) reads back bit for bit (every array, every field), also
on the statue station; its keys change with every input; the file reader builds nothing but lithocam classes and
numpy arrays."""
import dataclasses
import math
import os
import pickle
import struct
from pathlib import Path

import numpy as np
import pytest

from lithocam import statue as S
from lithocam.studio import statue_ops as SO

from test_rough_floor import BLANK, CELL, FLUTE, RHO, STEPDOWN, STEPOVER, _Tool, _pocket_part
from test_rough_ends import STICKOUT


def _shift_max_shifted(A, r, axis, op=np.maximum):
    """statue._shift_max as it was until 2026-12-04 (2 r shifted passes): the reference."""
    out = A.copy()
    n = A.shape[axis]
    for s in range(1, min(int(r), n - 1) + 1):
        lo = [slice(None)] * A.ndim
        hi = [slice(None)] * A.ndim
        lo[axis], hi[axis] = slice(0, n - s), slice(s, n)
        lo, hi = tuple(lo), tuple(hi)
        out[lo] = op(out[lo], A[hi])
        out[hi] = op(out[hi], A[lo])
    return out


def test_shift_max_by_doubling_equals_the_shifted_passes():
    rng = np.random.default_rng(7)
    for shape in ((1, 1), (1, 6), (6, 1), (2, 3), (13, 9), (40, 33), (5, 7, 4)):
        for dt in (np.float64, np.float32, bool):
            if dt is bool:
                A, op = rng.random(shape) < 0.1, np.logical_or
            else:
                A, op = np.round(rng.normal(size=shape) * 4).astype(dt), np.maximum     # ties
                A[rng.random(shape) < 0.2] = -np.inf
            arrays = [A]
            if dt is not bool:                            # -0.0 next to 0.0, NaN, and neither
                Ab = np.abs(A)
                An = A.copy()
                An[rng.random(shape) < 0.1] = np.nan
                arrays += [Ab, An]
            for A_ in arrays:
                for axis in range(len(shape)):
                    for r in list(range(0, 18)) + [40, 1000]:
                        a, b = S._shift_max(A_, r, axis, op), _shift_max_shifted(A_, r, axis, op)
                        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), \
                            (shape, dt, r)
    for r in (0.0, 2.5, 7.9, 12.0):                       # dilate over its four rectangles, float and bool
        A = rng.normal(size=(31, 27))
        D = S.dilate(A, r)
        S_ = S._shift_max
        try:
            S._shift_max = _shift_max_shifted
            D0 = S.dilate(A, r)
            B0 = S.dilate(A > 1.0, r)
        finally:
            S._shift_max = S_
        assert D.tobytes() == D0.tobytes() and S.dilate(A > 1.0, r).tobytes() == B0.tobytes()


# ------------------------------------------------------------------------------------------------ bit for bit
def _same(a, b, path="chain"):
    """Every array (dtype, shape, bytes), every float (its bits), every field of every object, recursively."""
    assert type(a) is type(b), path
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), path
    elif isinstance(a, (float, np.floating)):
        assert struct.pack("<d", float(a)) == struct.pack("<d", float(b)), path
    elif isinstance(a, dict):
        assert list(a) == list(b), path
        for k in a:
            _same(a[k], b[k], "{}[{!r}]".format(path, k))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, "{}[{}]".format(path, i))
    elif dataclasses.is_dataclass(a) or hasattr(a, "__dict__"):
        _same(vars(a), vars(b), path + "." + type(a).__name__)
    else:
        assert a == b, path


@pytest.fixture()
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(SO, "_CACHE", {})
    monkeypatch.setattr(SO, "_plan_state", {})
    for k in SO.PLAN_CACHE_COUNTS:
        monkeypatch.setitem(SO.PLAN_CACHE_COUNTS, k, 0)
    return tmp_path / "plans"


def _three_ways(monkeypatch, cache, call):
    """The chain as before (files off, the shifted passes, zbuffer_max / dilate / dilate_square / gouge_flat /
    SweptBoxes.depth as they were on 2026-12-04 before the speed-up), computed and stored, and read from the file."""
    monkeypatch.setenv("LITHOCAM_PLAN_CACHE", "0")
    new = {k: getattr(S, k) for k in _REFS}
    new_depth = S.SweptBoxes.depth
    monkeypatch.setattr(S, "_shift_max", _shift_max_shifted)
    for k, f in _REFS.items():
        monkeypatch.setattr(S, k, f)
    monkeypatch.setattr(S.SweptBoxes, "depth", _depth_ref)
    before = call()
    for k, f in new.items():
        monkeypatch.setattr(S, k, f)
    monkeypatch.setattr(S.SweptBoxes, "depth", new_depth)
    monkeypatch.setattr(S, "_shift_max", _NEW_SHIFT_MAX)
    monkeypatch.setenv("LITHOCAM_PLAN_CACHE", str(cache))
    SO._CACHE.clear()
    SO._plan_state.clear()
    made = call()
    assert SO.PLAN_CACHE_COUNTS["made"] >= 1 and SO.PLAN_CACHE_COUNTS["hits"] == 0
    SO._CACHE.clear()                                    # as another process: nothing in memory
    read = call()
    assert SO.PLAN_CACHE_COUNTS["hits"] == 1
    assert not list(Path(cache).glob("*.lock"))
    return before, made, read


_NEW_SHIFT_MAX = S._shift_max


def test_the_chain_read_back_is_the_chain_computed(files, monkeypatch):
    monkeypatch.setattr(S, "cutter_from_tool", lambda tool, spindle=None, extension=(): S.Cutter(
        "flat", RHO, RHO, FLUTE, RHO, STICKOUT))
    V, F = _pocket_part()
    stock = dict(zip(("xmin", "ymin", "zmin"), BLANK[0]), **dict(zip(("xmax", "ymax", "zmax"), BLANK[1])))
    call = lambda: SO._rough_chain(V[F], _Tool(), stock, SO.parse_setups("30,0; 120,60"), STEPDOWN,  # noqa: E731
                                   STEPOVER, 3.0, CELL, "", 0.0, 40.0, 20.0, CELL, 180.0)
    before, made, read = _three_ways(monkeypatch, files, call)
    assert sum(len(r.moves) for r in before["results"]) > 0
    _same(before, made)
    _same(before, read)


ROOT = Path(__file__).resolve().parents[2]
STATION = ROOT / "examples" / "studio" / "statue_irb6700.lcs.json"
PART = ROOT / "examples" / "data" / "wire_pipeline" / "twisted_column.stl"


def _statue_inputs():
    """(tris, tool, stock, params) of the statue Rough program, from repo files only: the first statue_rough step of
    examples/studio/statue_irb6700.lcs.json (11 setups, the R20 tool, its parameters) on the repo's twisted column
    (910 mm tall, stock margin 10 mm) in place of the downloaded statue, and without its wire blank (a file in the user
    data cache). Until 2026-12-07 the tests read a machine-local station of planner round 10 (planner10_runs/...)."""
    from lithocam.studio import program, stock_guard as SG
    from lithocam.studio.api import Session
    st = program.Station.load(STATION)
    gp = [dict(x.params) for p in st.programs if p.name == "Rough" for x in p.steps if x.kind == "statue_rough"][0]
    gp.pop("blank")
    tool = SG._tools_of(st)[str(gp["tool"])]
    s = Session("irb6700")
    s.load_part(PART, stock_margin=10.0)
    return s.part[0], tool, s.station.stock, gp


def test_the_statue_station_chain_is_bit_identical(files, monkeypatch):
    """The statue Rough program's chain (11 setups): as before, computed now, read back."""
    pytest.importorskip("lithocam.studio.core")
    tris, tool, stock, gp = _statue_inputs()
    before, made, read = _three_ways(monkeypatch, files, lambda: SO._chain_of(tris, tool, stock, gp)[0])
    assert len(before["results"]) == 11
    _same(before, made)
    _same(before, read)


# ------------------------------------------------------------------------------------------------ the keys
class _T:
    def __init__(self, id_="R20", diameter=40.0):
        self.id, self.diameter = id_, diameter


def test_the_keys_change_with_every_input(tmp_path, monkeypatch):
    monkeypatch.setattr(SO, "_plan_state", {})
    V, F = _pocket_part()
    blank = tmp_path / "blank.stl"
    blank.write_bytes(b"a" * 64)
    other = tmp_path / "other.stl"
    other.write_bytes(b"a" * 64)
    cut = S.Cutter("flat", 20.0, 20.0, 60.0, 10.0, 90.0, holder=((30.0, 40.0),), name="R20")
    base = dict(mk=SO._mesh(V[F])[0], tool=_T(), cutter=cut, stock={"xmin": 0.0, "xmax": 1.0},
                setups=SO.parse_setups("0,50,floor=f.npz#" + "a" * 64 + "; 180,50"), stepdown=25.0, stepover=16.0,
                allowance=3.0, cell=0.0, spindle="irb6700_example", table_radius=478.26, table_height=40.0,
                clearance=20.0, stock_cell=6.0, facing_deg=-180.0, blank=str(blank))
    V2 = V.copy()
    V2[0, 0] += 1e-9
    changes = dict(mk=SO._mesh(V2[F])[0], tool=_T("R21"), stock={"xmin": 0.0, "xmax": 2.0},
                   setups=SO.parse_setups("0,50,floor=f.npz#" + "b" * 64 + "; 180,50"), stepdown=20.0,
                   stepover=15.0, allowance=2.0, cell=4.0, spindle="other", table_radius=470.0, table_height=41.0,
                   clearance=21.0, stock_cell=5.0, facing_deg=180.0, blank=str(other))
    k0 = SO._rough_key(**base)
    assert SO._rough_key(**base) == k0
    for name, v in changes.items():
        assert SO._rough_key(**dict(base, **{name: v})) != k0, name
    assert SO._rough_key(**dict(base, tool=_T(diameter=41.0))) != k0
    for f in ("kind", "r", "radius", "flute", "shank_r", "stickout", "half_angle", "corner", "holder", "name"):
        v = getattr(cut, f)
        v2 = v + "x" if isinstance(v, str) else ((30.0, 41.0),) if isinstance(v, tuple) else v + 1.0
        assert SO._rough_key(**dict(base, cutter=dataclasses.replace(cut, **{f: v2}))) != k0, f
    # the blank's bytes: the same path rewritten (same size; its time may not change on a coarse clock)
    f0 = SO._rough_file_key(k0, str(blank))
    st = os.stat(blank)
    blank.write_bytes(b"b" * 64)
    os.utime(blank, ns=(st.st_atime_ns, st.st_mtime_ns))
    # both keys hold the bytes: the in-process key reads blank_sha256 too since the merge (statue_ops._rough_key), so
    # a rewritten blank misses the in-process cache as well as the plan file
    assert SO._rough_key(**base) != k0 and SO._rough_file_key(k0, str(blank)) != f0
    assert SO._rough_file_key("another", str(blank)) != SO._rough_file_key(k0, str(blank))
    # the code: another stamp is another file
    f1 = SO._rough_file_key(k0, str(blank))
    SO._plan_state["chain_stamp"] = "another version"
    assert SO._rough_file_key(k0, str(blank)) != f1
    # the blank's time and size are in the in-process key
    blank.write_bytes(b"b" * 65)
    assert SO._rough_key(**base) != k0


def test_the_stamp_reads_every_lithocam_file(monkeypatch):
    monkeypatch.setattr(SO, "_plan_state", {})
    a = SO._chain_stamp()
    monkeypatch.setattr(SO, "_plan_state", {"stamp": "another core"})
    assert SO._chain_stamp() != a
    monkeypatch.setattr(SO, "_plan_state", {})
    monkeypatch.setattr(np, "__version__", np.__version__ + ".x")
    assert SO._chain_stamp() != a


def test_the_stamp_changes_with_a_py_file_of_the_package(tmp_path, monkeypatch):
    """_chain_stamp hashes every .py file under the lithocam package (S.__file__'s folder): on a copy of a small
    package, editing a .py file, adding one or renaming one changes the stamp; a file that is not .py does not."""
    pkg = tmp_path / "lithocam"
    (pkg / "studio").mkdir(parents=True)
    (pkg / "statue.py").write_text("A = 1\n")
    (pkg / "studio" / "ops.py").write_text("B = 2\n")
    (pkg / "notes.txt").write_text("x\n")
    monkeypatch.setattr(SO.S, "__file__", str(pkg / "statue.py"))

    def stamp():
        SO._plan_state.pop("chain_stamp", None)
        return SO._chain_stamp()
    monkeypatch.setattr(SO, "_plan_state", {})
    a = stamp()
    assert stamp() == a
    (pkg / "notes.txt").write_text("y\n")
    assert stamp() == a                                          # not a .py file
    (pkg / "studio" / "ops.py").write_text("B = 3\n")
    b = stamp()
    assert b != a                                                # a nested .py file edited
    (pkg / "studio" / "new.py").write_text("")
    c = stamp()
    assert c != b                                                # a .py file added (even empty)
    (pkg / "studio" / "new.py").rename(pkg / "studio" / "renamed.py")
    assert stamp() != c                                          # the same bytes under another name


def test_a_refused_chain_file_is_computed_again_and_rewritten(files, monkeypatch):
    """A plan file whose chain the reader refuses (a pickle naming os.system) is not used: _rough_chain computes the
    chain again (the same chain), replaces the file, and the next process reads the new one."""
    monkeypatch.setattr(S, "cutter_from_tool", lambda tool, spindle=None, extension=(): S.Cutter(
        "flat", RHO, RHO, FLUTE, RHO, STICKOUT))
    monkeypatch.setenv("LITHOCAM_PLAN_CACHE", str(files))
    V, F = _pocket_part()
    stock = dict(zip(("xmin", "ymin", "zmin"), BLANK[0]), **dict(zip(("xmax", "ymax", "zmax"), BLANK[1])))
    call = lambda: SO._rough_chain(V[F], _Tool(), stock, SO.parse_setups("30,0"), STEPDOWN,  # noqa: E731
                                   STEPOVER, 3.0, CELL, "", 0.0, 40.0, 20.0, CELL, 180.0)
    made = call()
    assert SO.PLAN_CACHE_COUNTS["made"] == 1
    (fp,) = list(Path(files).glob("*.npz"))
    with open(fp, "wb") as f:
        np.savez(f, chain=np.frombuffer(pickle.dumps(os.system), np.uint8))
    SO._CACHE.clear()
    again = call()
    assert SO.PLAN_CACHE_COUNTS["made"] == 2 and SO.PLAN_CACHE_COUNTS["hits"] == 0
    _same(made, again)
    SO._CACHE.clear()
    read = call()
    assert SO.PLAN_CACHE_COUNTS["hits"] == 1 and SO.PLAN_CACHE_COUNTS["made"] == 2
    _same(made, read)


def test_the_chain_reader_refuses_other_names():
    for obj in (os.system, S.dilate, math.sqrt):
        z = {"chain": np.frombuffer(pickle.dumps(obj), np.uint8)}
        with pytest.raises(pickle.UnpicklingError):
            SO._load_chain(z)
    ok = {"a": np.arange(3.0), "c": S.Cutter("flat", 1.0, 1.0, 2.0, 1.0, 3.0), "f": np.float64(2.5)}
    _same(ok, SO._load_chain(SO._dump_chain(ok)))


# ------------------------------------------------------------------------------------------------ 2026-12-04 refs
# zbuffer_max, dilate and dilate_square as they were at d6db831 (dilate on the shifted passes): the references
# the faster versions are compared with, bit for bit
def _zbuffer_max_ref(P, F, grid) -> np.ndarray:
    """The highest z of the triangles (P in the view frame) over each pixel's closed square (side grid.cell about
    its centre); -inf where no triangle comes. A conservative raster: z is linear on a triangle, so its highest point
    over a square is a corner of the triangle's piece in the square, which is a triangle vertex in the square, a
    square corner in the triangle, or a triangle edge crossing a square side; all three are taken (inclusive by 1e-9
    of a cell, and the value rounded up). A triangle seen edge on (vertical) has no square corner inside; its highest
    point over the square is a vertex or an edge crossing a side's plane. So no point of a triangle stands over a
    square higher than the square's value (zbuffer samples the centres only)."""
    P = np.asarray(P, float)
    F = np.asarray(F, np.int64)
    nx, ny = grid.shape
    H = np.full(nx * ny, -np.inf)
    if not len(F):
        return H.reshape(nx, ny)
    e = 1e-9
    u = (P[:, 0] - grid.lo[0]) / grid.cell
    v = (P[:, 1] - grid.lo[1]) / grid.cell
    pu, pv, pz = u[F], v[F], P[F, 2]
    i0 = np.maximum(np.ceil(pu.min(1) - 0.5 - e).astype(np.int64), 0)
    i1 = np.minimum(np.floor(pu.max(1) + 0.5 + e).astype(np.int64), nx - 1)
    j0 = np.maximum(np.ceil(pv.min(1) - 0.5 - e).astype(np.int64), 0)
    j1 = np.minimum(np.floor(pv.max(1) + 0.5 + e).astype(np.int64), ny - 1)
    # the plane z = z0 + gu (u - u0) + gv (v - v0) and barycentric weights, for triangles seen from above
    du1, dv1, dz1 = pu[:, 1] - pu[:, 0], pv[:, 1] - pv[:, 0], pz[:, 1] - pz[:, 0]
    du2, dv2, dz2 = pu[:, 2] - pu[:, 0], pv[:, 2] - pv[:, 0], pz[:, 2] - pz[:, 0]
    det = du1 * dv2 - du2 * dv1
    flat = np.abs(det) > 1e-9 * np.maximum(np.abs(du1 * dv2) + np.abs(du2 * dv1), 1e-300)
    dsafe = np.where(flat, det, 1.0)
    wi, wj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
    cnt = wi * wj
    tri = np.nonzero(cnt > 0)[0]
    if len(tri):
        csum = np.cumsum(cnt[tri])
        start = 0
        while start < len(tri):
            base = csum[start - 1] if start else 0
            stop = max(int(np.searchsorted(csum, base + 1_000_000, side="right")), start + 1)
            tt = tri[start:stop]
            c = cnt[tt]
            rep = np.repeat(np.arange(len(tt)), c)
            loc = np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
            t_ = tt[rep]
            ii = (i0[t_] + loc // wj[t_]).astype(float)
            jj = (j0[t_] + loc % wj[t_]).astype(float)
            U, W, Z = pu[t_], pv[t_], pz[t_]
            z = np.full(len(t_), -np.inf)
            for k in range(3):                                   # triangle vertices in the square
                ok = (np.abs(U[:, k] - ii) <= 0.5 + e) & (np.abs(W[:, k] - jj) <= 0.5 + e)
                z = np.where(ok, np.maximum(z, Z[:, k]), z)
            fl, ds = flat[t_], dsafe[t_]
            for su in (-0.5, 0.5):                               # square corners in the triangle
                for sv in (-0.5, 0.5):
                    cu, cv = ii + su - U[:, 0], jj + sv - W[:, 0]
                    w1 = (cu * dv2[t_] - du2[t_] * cv) / ds
                    w2 = (du1[t_] * cv - cu * dv1[t_]) / ds
                    ok = fl & (w1 >= -e) & (w2 >= -e) & (w1 + w2 <= 1 + e)
                    z = np.where(ok, np.maximum(z, Z[:, 0] + w1 * dz1[t_] + w2 * dz2[t_]), z)
            for a, b in ((0, 1), (1, 2), (2, 0)):                # triangle edges across the square sides
                for A_, B_, C_, D_ in ((U, W, ii, jj), (W, U, jj, ii)):
                    d = A_[:, b] - A_[:, a]
                    dd = np.where(np.abs(d) > 1e-15, d, 1.0)
                    for side in (-0.5, 0.5):
                        t = (C_ + side - A_[:, a]) / dd
                        o = B_[:, a] + t * (B_[:, b] - B_[:, a])
                        ok = (np.abs(d) > 1e-15) & (t >= -e) & (t <= 1 + e) & (np.abs(o - D_) <= 0.5 + e)
                        tc = np.clip(t, 0.0, 1.0)
                        z = np.where(ok, np.maximum(z, Z[:, a] + tc * (Z[:, b] - Z[:, a])), z)
            m = np.isfinite(z)
            z[m] += 1e-9 * (1.0 + np.abs(z[m]))                  # rounding stays on the high side
            np.maximum.at(H, (ii[m] * ny + jj[m]).astype(np.int64), z[m])
            start = stop
    return H.reshape(nx, ny)


def _dilate_ref(A: np.ndarray, radius_cells: float) -> np.ndarray:
    """Max of a 2D grid over a disc of `radius_cells` (float or bool). The disc is covered by four rectangles (a
    staircase outside the circle), so the result is conservative by under 8 % of the radius at the diagonals."""
    r = float(radius_cells)
    if r <= 0:
        return A.copy()
    op = np.logical_or if A.dtype == bool else np.maximum
    out = None
    m = 4
    for k in range(m):
        a = int(math.ceil(r * math.cos(math.radians(90.0 * k / m)) - 1e-9))
        b = int(math.ceil(r * math.sin(math.radians(90.0 * (k + 1) / m)) - 1e-9))
        D = _shift_max_shifted(_shift_max_shifted(A, a, 0, op), b, 1, op)
        out = D if out is None else op(out, D)
    return out


def _dilate_square_ref(A: np.ndarray, radius_cells: float) -> np.ndarray:
    """Max of a 2D float grid over every pixel whose closed square lies within `radius_cells` of the closed square
    of the pixel itself: offsets (di, dj) with hypot(max(|di| - 1, 0), max(|dj| - 1, 0)) <= radius. Exact for a
    point anywhere in the one square and a point anywhere in the other (no staircase, no extra cell)."""
    R = float(radius_cells)
    if R < 0:
        return A.copy()
    K = int(math.floor(R + 1e-12)) + 1
    out = np.full(A.shape, -np.inf)
    n1 = A.shape[1]
    for dj in range(-K, K + 1):
        e = max(abs(dj) - 1, 0)
        if e > R + 1e-12:
            continue
        w = 1 + int(math.floor(math.sqrt(max(R * R - e * e, 0.0)) + 1e-12))
        D = _shift_max_shifted(A, w, 0)
        if dj >= 0:
            out[:, :n1 - dj] = np.maximum(out[:, :n1 - dj], D[:, dj:])
        else:
            out[:, -dj:] = np.maximum(out[:, -dj:], D[:, :n1 + dj])
    return out


_REFS = {"zbuffer_max": _zbuffer_max_ref, "dilate": _dilate_ref, "dilate_square": _dilate_square_ref,
         "gouge_flat": lambda *a, **k: _gouge_flat_ref(*a, **k)}
_frame_z = S.frame_z


def _bits(a, b, what):
    assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), what


def _random_meshes(rng):
    """(P, F, grid) cases: tiny, large, sliver, vertical and repeated triangles, vertices on square sides and corners
    (half-integer pixel coordinates), z ties, -0.0, NaN and inf, nothing, 1x1 / 1xn grids, triangles off the grid."""
    for n_t, cell, shape in ((0, 1.0, (4, 5)), (1, 1.0, (1, 1)), (5, 2.0, (1, 9)), (7, 1.5, (9, 1)),
                             (60, 1.0, (12, 10)), (400, 0.7, (30, 25)), (300, 3.0, (8, 40))):
        g = S.Grid2(rng.normal(size=2) * 3, cell, shape)
        span = np.array(shape, float) * cell
        for kind in ("plain", "halves", "big", "special"):
            if n_t == 0:
                yield np.zeros((0, 3)), np.zeros((0, 3), np.int64), g
                break
            nv = max(3, n_t)
            P = np.c_[g.lo + rng.uniform(-0.3, 1.3, size=(nv, 2)) * span, np.round(rng.normal(size=nv) * 3, 1)]
            if kind == "halves":                         # on square sides / corners exactly
                P[:, :2] = g.lo + (np.round(rng.uniform(-1, np.array(shape) + 1, size=(nv, 2)) * 2) / 2) * cell
            F = rng.integers(0, nv, size=(n_t, 3))
            if kind == "plain":                          # small triangles about a vertex
                F = np.c_[F[:, 0], (F[:, 0] + 1) % nv, (F[:, 0] + 2) % nv]
                P[1::3, :2] = P[0::3, :2][:len(P[1::3])] + rng.normal(size=(len(P[1::3]), 2)) * 0.3 * cell
            if kind == "big":
                P[:3, :2] = g.lo + np.array([[-2.0, -2.0], [span[0] + 2, 0.5], [0.3, span[1] + 2]])
                F[0] = (0, 1, 2)
            if kind == "special":
                F[:5] = np.array([[0, 0, 1], [0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])[:len(F)] % nv
                P[2, :2] = P[0, :2] + 2.0 * (P[1, :2] - P[0, :2])           # collinear: seen edge on
                P[rng.random(nv) < 0.1, 2] = -0.0
                P[rng.random(nv) < 0.1, 2] = 0.0
                P[3 % nv, 2] = np.nan
                P[4 % nv, 0] = np.nan
                P[5 % nv, 2] = np.inf
                P[6 % nv, 2] = -np.inf
                P[7 % nv, 1] = -np.inf
            yield P, F, g


def test_zbuffer_max_is_bit_identical_on_random_meshes():
    rng = np.random.default_rng(11)
    n = 0
    with np.errstate(all="ignore"):
        for seed in range(6):
            for P, F, g in _random_meshes(np.random.default_rng(seed)):
                _bits(S.zbuffer_max(P, F, g), _zbuffer_max_ref(P, F, g), (seed, len(F), g.shape))
                n += 1
        P = rng.normal(size=(3000, 3)) * 40                # many triangles, chunked
        F = rng.integers(0, 3000, size=(6000, 3))
        g = S.Grid2.around(P[:, :2].min(0), P[:, :2].max(0), 2.0)
        _bits(S.zbuffer_max(P, F, g), _zbuffer_max_ref(P, F, g), "large")
    assert n > 40


def test_dilate_and_dilate_square_are_bit_identical():
    rng = np.random.default_rng(5)
    for shape in ((1, 1), (1, 7), (7, 1), (2, 3), (19, 23), (40, 31)):
        A = np.round(rng.normal(size=shape) * 3)
        A[rng.random(shape) < 0.2] = -np.inf
        Az = np.abs(A) * np.where(rng.random(shape) < 0.5, -1.0, 1.0)              # -0.0 and 0.0
        An = A.copy()
        An[rng.random(shape) < 0.1] = np.nan
        for A_ in (A, Az, An, A.astype(np.float32), rng.random(shape) < 0.15):
            for r in (-1.0, 0.0, 0.3, 0.75, 1.0, 1.5, 2.5, 3.2, 4.49, 7.9, 12.0, 60.0):
                _bits(S.dilate(A_, r), _dilate_ref(A_, r), ("dilate", shape, A_.dtype, r))
                if A_.dtype != bool:
                    try:
                        ref = _dilate_square_ref(A_, r)
                    except ValueError:                   # a radius over the grid's width: it raised before too
                        with pytest.raises(ValueError):
                            S.dilate_square(A_, r)
                        continue
                    _bits(S.dilate_square(A_, r), ref, ("square", shape, A_.dtype, r))


def test_the_statue_station_parts_are_bit_identical(files, monkeypatch):
    """zbuffer_max, dilate and dilate_square on the statue station's own grids (the 11 setups' rasters)."""
    pytest.importorskip("lithocam.studio.core")
    tris, tool, stock, gp = _statue_inputs()
    seen = []
    zb = S.zbuffer_max

    def spy(P, F, g):
        out = zb(P, F, g)
        seen.append(1)
        _bits(out, _zbuffer_max_ref(P, F, g), ("zbuffer_max", len(seen)))
        Hc = _dilate_ref(out, 4.3)
        _bits(S.dilate(out, 4.3), Hc, "dilate")
        _bits(S.dilate_square(out, 3.9), _dilate_square_ref(out, 3.9), "dilate_square")
        return out
    dep, gf = S.SweptBoxes.depth, S.gouge_flat

    def spy_depth(self, P, cap):
        out = dep(self, P, cap)
        seen.append(2)
        _bits(out, _depth_ref(self, P, cap), "depth")
        return out

    def spy_gouge(*a, **k):
        out = gf(*a, **k)
        seen.append(3)
        ref = _gouge_flat_ref(*a, **k)
        assert [struct.pack("<d", v) for v in out] == [struct.pack("<d", v) for v in ref], "gouge_flat"
        return out
    monkeypatch.setenv("LITHOCAM_PLAN_CACHE", "0")
    monkeypatch.setattr(S, "zbuffer_max", spy)
    monkeypatch.setattr(S.SweptBoxes, "depth", spy_depth)
    monkeypatch.setattr(S, "gouge_flat", spy_gouge)
    SO._chain_of(tris, tool, stock, gp)
    assert seen.count(1) == 11 and seen.count(2) >= 1 and seen.count(3) >= 1


def _depth_ref(self, P, cap):
    # SweptBoxes.depth as it was at d6db831
    """Distance (mm, at most `cap`) from the points P (n, 3) to the outside of the boxes' union; 0 outside it."""
    P = np.asarray(P, float).reshape(-1, 3)
    out = np.zeros(len(P))
    if not self.ok or not len(P):
        return out
    b, sy, ybot = self.b, self.sy, self.ybot
    ytop = ybot + self.nq * sy
    sel = np.nonzero((P[:, 2] > b[0]) & (P[:, 2] < b[-1]) & (P[:, 1] > ybot) & (P[:, 1] < ytop) &
                     (P[:, 0] > self.xmin) & (P[:, 0] < self.xmin + self.span))[0]
    if not len(sel):
        return out
    x, y, z = P[sel, 0], P[sel, 1], P[sel, 2]
    t0 = np.clip(np.searchsorted(b, z, side="right") - 1, 0, self.nt - 1)
    q0 = np.clip(np.floor((y - ybot) / sy).astype(np.int64), 0, self.nq - 1)
    D = np.minimum(self._dx(t0 * self.nq + q0, x), float(cap))
    D = np.minimum(D, np.minimum(np.minimum(z - b[0], b[-1] - z), np.minimum(y - ybot, ytop - y)))
    D = np.maximum(D, 0.0)
    live = np.nonzero(D > 0)[0]
    wt = int(max(np.searchsorted(b, b + cap, side="right") - np.arange(len(b)))) + 1
    wq = int(math.ceil(cap / sy)) + 1
    for dt in range(-wt, wt + 1):
        if not len(live):
            break
        t = t0[live] + dt
        okt = (t >= 0) & (t < self.nt)
        tc = np.clip(t, 0, self.nt - 1)
        dz = np.maximum(np.maximum(b[tc] - z[live], z[live] - b[tc + 1]), 0.0)
        okt &= dz < D[live]
        if not okt.any():
            continue
        lv, tc, dz = live[okt], tc[okt], dz[okt]
        for dq in range(-wq, wq + 1):
            if dt == 0 and dq == 0:
                continue
            q = q0[lv] + dq
            okq = (q >= 0) & (q < self.nq)
            qk = np.clip(q, 0, self.nq - 1)
            yl = ybot + qk * sy
            dy = np.maximum(np.maximum(yl - y[lv], y[lv] - (yl + sy)), 0.0)
            okq &= dz * dz + dy * dy < D[lv] ** 2
            if not okq.any():
                continue
            j = lv[okq]
            dx = self._dx(tc[okq] * self.nq + qk[okq], x[j])
            D[j] = np.minimum(D[j], np.sqrt(dz[okq] ** 2 + dy[okq] ** 2 + dx * dx))
        live = live[D[live] > 0]
    out[sel] = D
    return out


def _gouge_flat_ref(moves, cutter, query, allowance: float, step: float, field=None):
    """(deepest penetration into the part, nearest approach) of a flat or bull cutter along the feed moves: samples
    of the bottom disc (rings at 0, r/2, r) and of the side (every `step` up the flutes) along each move, exact signed
    distance to the mesh. Penetration counts below 0, the approach is the smallest signed distance."""
    pts = []
    for a, b in zip(moves, moves[1:]):
        if b[0] not in ("feed", "plunge"):
            continue
        L = float(np.linalg.norm(b[1] - a[1]))
        n = max(int(math.ceil(L / step)), 1)
        for t in np.linspace(0.0, 1.0, n + 1):
            pts.append((a[1] + (b[1] - a[1]) * t, b[2]))
    if not pts:
        return 0.0, math.inf
    tips = np.array([p for p, _ in pts])
    axes = np.array([a for _, a in pts])
    r = cutter.radius
    if field is not None:                     # only samples whose tool can come near the part need the exact check
        near = field.dist(tips) < r + cutter.flute + allowance + 2.0 * field.cell
        tips, axes = tips[near], axes[near]
        if not len(tips):
            return 0.0, math.inf
    R0 = _frame_z(axes[0])
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = np.r_[[[0.0, 0.0]], np.c_[0.5 * r * np.cos(ang[::2]), 0.5 * r * np.sin(ang[::2])],
                 np.c_[r * np.cos(ang), r * np.sin(ang)]]
    hs = np.arange(0.0, cutter.flute + 1e-9, max(step, 1.0))
    loc = np.vstack([np.c_[ring, np.zeros(len(ring))]] +
                    [np.c_[r * np.cos(ang), r * np.sin(ang), np.full(len(ang), h)] for h in hs[1:]])
    same = np.allclose(axes, axes[0])
    if same:
        S = tips[:, None, :] + (loc @ R0)[None, :, :]
    else:
        S = np.stack([t + loc @ _frame_z(a) for t, a in zip(tips, axes)])
    S = S.reshape(-1, 3)
    deep = 0.0
    if field is not None:
        # the field is a lower bound of the distance: samples it puts beyond the allowance cannot gouge and are not
        # the nearest approach; the exact check runs on the rest (keep at most 200000 of the nearest)
        fd = field.dist(S)
        if np.any(fd < -0.5 * field.cell):
            deep = field.cell                                  # a sample deep inside: at least a cell of gouge
        near = np.nonzero(fd < allowance + 0.5 * field.cell)[0]
        if len(near) > 200000:
            near = near[np.argsort(fd[near])[:200000]]
        S = S[near]
    d, _ = query.signed(S, query.h) if len(S) else (np.zeros(0), None)
    d = d[np.isfinite(d)]
    if not len(d):
        return deep, math.inf
    return float(max(deep, -d.min(), 0.0)), float(d.min())


def test_depth_and_gouge_flat_are_bit_identical_on_random_cases():
    rng = np.random.default_rng(3)
    n = 0
    for k in range(12):                                   # SweptBoxes.depth
        nx, ny = int(rng.integers(1, 30)), int(rng.integers(1, 30))
        g = S.Grid2(rng.normal(size=2) * 5, float(rng.choice([1.0, 2.5, 6.0])), (nx, ny))
        levels = [(float(z), rng.random((nx, ny)) < 0.4) for z in np.cumsum(-rng.uniform(1, 9, size=rng.integers(1, 6)))]
        sw = S.SweptBoxes(g, int(rng.integers(1, 4)), levels, float(rng.uniform(1, 12)), float(rng.uniform(2, 30)),
                          float(rng.choice([0.0, 1.0])), int(rng.integers(1, 3)))
        if not sw.ok:
            continue
        lo = np.array([sw.xmin, sw.ybot, sw.b[0]]) - 3.0
        hi = np.array([sw.xmin + sw.span, sw.ybot + sw.nq * sw.sy, sw.b[-1]]) + 3.0
        P = rng.uniform(lo, hi, size=(4000, 3))
        P[:200, 2] = rng.choice(sw.b, 200)                # on the height breaks, strip lines and box ends
        P[200:400, 1] = sw.ybot + rng.integers(0, sw.nq + 1, 200) * sw.sy
        P[400:600, 0] = rng.choice(np.r_[sw.X0, sw.X1], 200)
        P[600:620] = np.nan
        P[620:640, 0] = -0.0
        P[640:660, 2] = np.inf
        for cap in (0.0, 0.5, 3.0, 18.0):
            _bits(sw.depth(P, cap), _depth_ref(sw, P, cap), ("depth", k, cap))
            _bits(sw.depth(P[:0], cap), _depth_ref(sw, P[:0], cap), "depth empty")
            n += 1
    assert n >= 20
    V, F = _pocket_part()
    query = S.MeshQuery(V, F)
    lo, hi = V.min(0), V.max(0)
    field = S.mesh_field(V, F, 4.0, 40.0, margin=20.0)
    for k in range(6):                                    # gouge_flat
        cut = S.Cutter("flat", 6.0, 6.0, float(rng.uniform(5, 15)), 6.0, 60.0)
        m = int(rng.integers(0, 9))
        kinds = rng.choice(["feed", "plunge", "rapid"], m)
        pts = rng.uniform(lo - 10, hi + 10, size=(m, 3))
        if k % 2:
            ax = rng.normal(size=(m, 3))
            ax /= np.linalg.norm(ax, axis=1)[:, None]
        else:
            ax = np.tile([0.0, 0.0, 1.0], (m, 1))
        moves = [(str(kd), p, a) for kd, p, a in zip(kinds, pts, ax)]
        if m > 1:
            moves[1] = ("feed", moves[0][1].copy(), moves[1][2])          # a move of length 0
        for fld in (None, field):
            for step in (2.5, 4.0):
                a = S.gouge_flat(moves, cut, query, 2.0, step, fld)
                b = _gouge_flat_ref(moves, cut, query, 2.0, step, fld)
                assert [struct.pack("<d", v) for v in a] == [struct.pack("<d", v) for v in b], (k, step)
