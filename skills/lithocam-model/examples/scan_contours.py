# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Contours of a scan: level sections of a point cloud on a family of planes, with the measured deviation and the
masked length, and one section saved as a named selection that fills a saw outline.

The cloud is synthetic (a dome scanned from above: the underside has no data), written to a PLY file first, so the
example needs no scan of yours. Point SCAN at your own file to use it.

    python scan_contours.py
    python scan_contours.py --set SPACING_MM=10 --set CELL_MM=1.0

Edit only PARAMS (or --set KEY=VALUE). Sizes are EXAMPLE values. CELL_MM and COVERAGE have no default in lithocam:
they are the caller's. An open scan gives open contours; a gap is where the scan has no data, never closed.
"""
PARAMS = {
    "ROBOT": "ur10e",
    "SCAN": "",                               # a scan file (mesh or point cloud, mm); "" = the synthetic dome
    "DOME_RADIUS_MM": 80.0,                   # synthetic dome only
    "DOME_POINTS": 6000,
    "PLANE_NORMAL": [0.0, 0.0, 1.0],          # level sections
    "PLANE_ORIGIN_MM": [0.0, 0.0, 0.0],
    "SPACING_MM": 20.0,                       # one plane every SPACING_MM through the origin
    "CELL_MM": 2.0,                           # slice grid of a point cloud (EXAMPLE; yours to set)
    "COVERAGE": "support",                    # mm, or "support" (measured from the cloud)
    "OUT_DIR": "",
}


def _bootstrap():
    import sys
    from pathlib import Path
    try:
        import lithocam  # noqa: F401
        return
    except ImportError:
        pass
    for p in Path(__file__).resolve().parents:
        if (p / "python" / "src" / "lithocam").is_dir():
            sys.path.insert(0, str(p / "python" / "src"))
            return
    raise SystemExit("FIX: lithocam is not importable: set PYTHONPATH to <lithocam>/python/src")


def _params(defaults):
    import argparse
    import ast
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    out = dict(defaults)
    for kv in ap.parse_args().set:
        k, _, v = kv.partition("=")
        k = k.strip().upper()
        if k not in out:
            raise SystemExit("FIX: unknown parameter {}. Parameters: {}".format(k, ", ".join(out)))
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def _dome(path, radius, n):
    """A synthetic scan: the upper part of a sphere standing on z = 0, points with outward normals, as ASCII PLY."""
    import numpy as np
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    t = np.pi * (1 + 5 ** 0.5) * i
    N = np.stack([r * np.cos(t), r * np.sin(t), z], 1)
    N = N[N[:, 2] > -0.25]                                  # nothing below: the scanner did not see the underside
    P = radius * N + [0.0, 0.0, 0.25 * radius]
    head = ("ply\nformat ascii 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\n"
            "property float nx\nproperty float ny\nproperty float nz\nend_header\n").format(len(P))
    path.write_text(head + "\n".join(" ".join("{:.6f}".format(v) for v in (*p, *q)) for p, q in zip(P, N)) + "\n",
                    encoding="ascii")
    return len(P)


def main():
    P = _params(PARAMS)
    _bootstrap()
    import tempfile
    import time
    from pathlib import Path
    from lithocam.studio import api

    t0 = time.perf_counter()
    out = Path(P["OUT_DIR"] or tempfile.mkdtemp(prefix="lithocam_contours_"))
    out.mkdir(parents=True, exist_ok=True)
    try:
        scan = P["SCAN"]
        if not scan:
            scan = out / "dome_scan.ply"
            n = _dome(scan, float(P["DOME_RADIUS_MM"]), int(P["DOME_POINTS"]))
            print("synthetic scan: {} points, {}".format(n, scan))
        s = api.Session(P["ROBOT"], material="granite")
        kw = dict(normal=P["PLANE_NORMAL"], origin=P["PLANE_ORIGIN_MM"], spacing=float(P["SPACING_MM"]),
                  cell=float(P["CELL_MM"]), coverage=P["COVERAGE"], scan=str(scan))
        rep = s.scan_contours(**kw)                           # the report: totals and one row per contour
        print("route {}: {} planes, cell {} mm, coverage {} mm ({})".format(
            rep["route"], rep["planes"], rep["cell_mm"], rep["coverage_mm"] and round(rep["coverage_mm"], 3),
            rep.get("coverage_from")))
        for c in rep["contours"]:
            print("  {}  level {:>2}  offset {:>7.2f} mm  {}  length {:>8.2f} mm  from the zero set {:.2g} mm  "
                  "masked {:.2f} mm".format(c["id"], c["level"], c["offset_mm"], "closed" if c["closed"] else "OPEN  ",
                                            c["length_mm"], c["zero_dev_max_mm"], c["masked_length_mm"]))
        if not rep["contours"]:
            raise SystemExit("FIX: no plane meets the scan; check PLANE_ORIGIN_MM and SPACING_MM (extent in mm)")
        closed = [c for c in rep["contours"] if c["closed"] and c["plan_section"]]
        if not closed:
            raise SystemExit("FIX: no closed level section; the scan is open on every plane (masked {} mm). Use "
                             "planes that the scan covers all round".format(rep["masked_length_mm"]))
        widest = max(closed, key=lambda c: c["length_mm"])
        # the widest closed level section as a named selection; it fills the outline of a saw cut
        s.select("widest_level", ids=[widest["id"]], kind="closed_loop", op="disc_cut", method="contours", **kw)
        p = s.program("Program1")
        p.add("disc_cut", selection="widest_level")
        filled = s.apply_selections("Program1")
        npts = filled[0]["filled"]["outline"].count(";") + 1
        station = s.save(str(out / "scan_contours.lcs.json"))
    except api.ApiError as e:
        raise SystemExit("FIX: " + str(e).splitlines()[0])
    print("PASS scan_contours: {} contours on {} planes ({} open), masked {:.1f} mm of {:.1f} mm traced, largest "
          "deviation from the zero set {:.2g} mm; selection 'widest_level' fills a {}-point outline; {:.1f} s. "
          "Station {}".format(len(rep["contours"]), rep["planes"], rep["open"], rep["masked_length_mm"],
                              rep["traced_length_mm"], rep["zero_dev_max_mm"], npts, time.perf_counter() - t0,
                              station))


if __name__ == "__main__":
    main()
