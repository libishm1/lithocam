# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.ruled through the B-rep interface: the same RuledReport JSON, computed only with backend-neutral calls.

    from lithocam import brep
    b = brep.connect()
    d = b.open("part.step")
    r = b.ruled(d.doc, wire_diameter=7.0)          # RuledResult; r.report is lithocam.ruled's asdict(RuledReport)
    brep.ruled.write_json(r.report, "part_ruled.json")

The algorithm is lithocam.ruled's, step for step (exact ruled test by surface kind and degree, iso-curve
straightness, rulings clipped to the trim by classification and bisection, access by line-solid intersection,
labels, wire metrics). It uses these calls only: document, topology, face, evaluate, classify_uv, classify_point,
intersect_line.
A second backend that implements them gets the ruled analysis unchanged. lithocam.ruled itself stays as it is
(it reads the kernel directly); tests/test_brep_ruled.py proves the two agree.

This module needs no kernel package. It runs where the BRep it is given runs its calls: inside the worker when
called through WorkerBRep.ruled (one request), or in this process with DirectBRep.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, fields
from typing import Dict, List, Optional, Tuple

from .results import Fail, RuledResult

RANK = {"wire": 2, "flank": 1, "point": 0}


def _rules(given: Dict[str, object]):
    """lithocam.ruled.Rules defaults, overridden by `given`. Rules is a plain dataclass; it is copied here so this
    module does not import lithocam.ruled (which imports the kernel)."""
    from .rules import Rules  # noqa: PLC0415
    known = {f.name for f in fields(Rules)}
    bad = sorted(set(given) - known)
    if bad:
        raise ValueError("unknown rule(s) {}; known: {}".format(", ".join(bad), ", ".join(sorted(known))))
    return Rules(**given)


class _Calls:
    """The interface calls the analysis makes, with failures raised as _Stop (turned into one Fail at the end)."""

    def __init__(self, b, doc: str):
        self.b, self.doc = b, doc

    def __call__(self, name, *a, **kw):
        r = getattr(self.b, name)(self.doc, *a, **kw)
        if isinstance(r, Fail):
            raise _Stop(r)
        return r


class _Stop(Exception):
    def __init__(self, fail: Fail):
        super().__init__(str(fail))
        self.fail = fail


# ---------------------------------------------------------------- ruled detection


def _iso_deviation(call, face: int, family: str, uv) -> float:
    umin, umax, vmin, vmax = uv
    q = []
    for i in range(7):
        s = (i + 0.5) / 7
        for j in range(17):
            t = j / 16
            q.append((umin + s * (umax - umin), vmin + t * (vmax - vmin)) if family == "v" else
                     (umin + t * (umax - umin), vmin + s * (vmax - vmin)))
    P = call("evaluate", face, q).points.tolist()
    worst = 0.0
    for i in range(7):
        pts = [tuple(p) for p in P[17 * i:17 * (i + 1)]]
        p, qq = pts[0], pts[-1]
        d = [qq[k] - p[k] for k in range(3)]
        dl = math.sqrt(sum(x * x for x in d))
        for x in pts[1:-1]:
            w = [x[k] - p[k] for k in range(3)]
            if dl < 1e-12:
                dist = math.sqrt(sum(c * c for c in w))
            else:
                c = [w[1] * d[2] - w[2] * d[1], w[2] * d[0] - w[0] * d[2], w[0] * d[1] - w[1] * d[0]]
                dist = math.sqrt(sum(cc * cc for cc in c)) / dl
            worst = max(worst, dist)
    return worst


def ruled_families(call, face: int, fi, uv, rules, scale: float):
    """(ruled, deviation, families) from the surface kind and degree, else from iso-curve straightness."""
    k = fi.kind
    if k == "plane":
        return "exact", 0.0, ["plane:{:g}".format(180.0 * j / rules.plane_angles) for j in range(rules.plane_angles)]
    if k in ("cylinder", "cone", "extrusion"):
        return "exact", 0.0, ["v"]
    fams = []
    if k in ("bspline", "bezier"):
        p = fi.params
        if p["v_degree"] == 1 and p["nb_v_poles"] == 2:
            fams.append("v")
        if p["u_degree"] == 1 and p["nb_u_poles"] == 2:
            fams.append("u")
        if fams:
            return "exact", 0.0, fams
    devs = {f: _iso_deviation(call, face, f, uv) for f in ("u", "v")}
    ok = sorted((d, f) for f, d in devs.items() if d <= rules.ruled_tol)
    if ok:
        return ("exact" if ok[0][0] <= 1e-9 * scale else "approx"), ok[0][0], [f for _, f in ok]
    return "no", min(devs.values()), []


# ---------------------------------------------------------------- rulings and trimming


def _clip(call, face: int, uv0, uv1, n: int, tol: float, step: float = 0.0) -> List[Tuple[float, float]]:
    def at(t):
        return (uv0[0] + t * (uv1[0] - uv0[0]), uv0[1] + t * (uv1[1] - uv0[1]))

    def inside(t):
        return int(call("classify_uv", face, [at(t)], tol).state[0]) != 0

    def edge(a, b, a_in):
        for _ in range(30):
            m = 0.5 * (a + b)
            if inside(m) == a_in:
                a = m
            else:
                b = m
        return 0.5 * (a + b)

    n = max(n, int(math.ceil(math.dist(uv0, uv1) / step)) + 1) if step else n
    ts = [i / (n - 1) for i in range(n)]
    st = [int(s) != 0 for s in call("classify_uv", face, [at(t) for t in ts], tol).state]
    out, start = [], (0.0 if st[0] else None)
    for i in range(1, n):
        if st[i] and not st[i - 1]:
            start = edge(ts[i - 1], ts[i], False)
        elif not st[i] and st[i - 1] and start is not None:
            out.append((start, edge(ts[i - 1], ts[i], True)))
            start = None
    if start is not None:
        out.append((start, 1.0))
    return [iv for iv in out if iv[1] - iv[0] > 1e-9]


def _box_clip(p, q, uv):
    umin, umax, vmin, vmax = uv
    t0, t1 = 0.0, 1.0
    dx, dy = q[0] - p[0], q[1] - p[1]
    for pk, qk in ((-dx, p[0] - umin), (dx, umax - p[0]), (-dy, p[1] - vmin), (dy, vmax - p[1])):
        if abs(pk) < 1e-15:
            if qk < 0:
                return None
            continue
        r = qk / pk
        if pk < 0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
        if t0 > t1:
            return None
    return ((p[0] + t0 * dx, p[1] + t0 * dy), (p[0] + t1 * dx, p[1] + t1 * dy))


def _param_lines(family: str, uv, n: int):
    umin, umax, vmin, vmax = uv
    lines = []
    if family == "v":
        for i in range(n):
            u = umin + (i + 0.5) / n * (umax - umin)
            lines.append(((u, vmin), (u, vmax)))
    elif family == "u":
        for i in range(n):
            v = vmin + (i + 0.5) / n * (vmax - vmin)
            lines.append(((umin, v), (umax, v)))
    else:
        th = math.radians(float(family.split(":")[1]))
        d = (math.cos(th), math.sin(th))
        nrm = (-d[1], d[0])
        cu, cv = 0.5 * (umin + umax), 0.5 * (vmin + vmax)
        corners = [(umin, vmin), (umin, vmax), (umax, vmin), (umax, vmax)]
        offs = [(c[0] - cu) * nrm[0] + (c[1] - cv) * nrm[1] for c in corners]
        half = 0.5 * math.dist((umin, vmin), (umax, vmax)) + 1e-9
        for i in range(n):
            o = min(offs) + (i + 0.5) / n * (max(offs) - min(offs))
            c = (cu + o * nrm[0], cv + o * nrm[1])
            seg = _box_clip((c[0] - half * d[0], c[1] - half * d[1]), (c[0] + half * d[0], c[1] + half * d[1]), uv)
            if seg:
                lines.append(seg)
    return lines


class _Access:
    def __init__(self, call, scale: float):
        self.call = call
        self.scale = scale
        self.eps = 1e-6 * scale

    def free_sides(self, p0, p1, n, r):
        L = math.dist(p0, p1)
        if L < self.eps:
            return (False, False)
        d = [(p1[k] - p0[k]) / L for k in range(3)]
        b = [d[1] * n[2] - d[2] * n[1], d[2] * n[0] - d[0] * n[2], d[0] * n[1] - d[1] * n[0]]
        s = r * (1 - 1e-3)
        res = []
        for o in ([0.0, 0.0, 0.0], [s * x for x in b], [-s * x for x in b], [s * x for x in n]):
            res.append(self._line_free([p0[k] + n[k] * (r + self.eps) + o[k] for k in range(3)],
                                       [p1[k] + n[k] * (r + self.eps) + o[k] for k in range(3)]))
        return res[0], (all(x[0] for x in res), all(x[1] for x in res))

    def _line_free(self, a, b):
        d = [b[k] - a[k] for k in range(3)]
        L = math.sqrt(sum(x * x for x in d))
        mid = [(a[k] + b[k]) / 2 for k in range(3)]
        if int(self.call("classify_point", [mid], 1e-7 * self.scale).state[0]) == 1:
            return (False, False)
        hits = self.call("intersect_line", a, d, -2 * self.scale, L + 2 * self.scale, 1e-7 * self.scale)
        f0 = f1 = True
        for t in hits.params.tolist():
            if t <= L / 2:
                f0 = False
            else:
                f1 = False
        return (f0, f1)


def _ruling(p0, p1, length, normal, wc, tc, wr, tr):
    return {"p0": list(p0), "p1": list(p1), "length": length, "normal": list(normal), "wire_free": list(wc),
            "tool_free": list(tc), "wire_room": list(wr), "tool_room": list(tr)}


def _rulings(call, face: int, family: str, uv, rules, acc: _Access):
    out, lines, crossed = [], [], set()
    tol = 1e-7 * acc.scale
    for li, (uv0, uv1) in enumerate(_param_lines(family, uv, rules.n_rulings)):
        ivs = _clip(call, face, uv0, uv1, rules.n_samples, tol, rules.trim_step if family.startswith("plane") else 0.0)
        if ivs:
            crossed.add(li)
        for t0, t1 in ivs:
            q0 = (uv0[0] + t0 * (uv1[0] - uv0[0]), uv0[1] + t0 * (uv1[1] - uv0[1]))
            q1 = (uv0[0] + t1 * (uv1[0] - uv0[0]), uv0[1] + t1 * (uv1[1] - uv0[1]))
            qm = (0.5 * (q0[0] + q1[0]), 0.5 * (q0[1] + q1[1]))
            ev = call("evaluate", face, [q0, q1, qm])
            p0, p1 = tuple(ev.points[0].tolist()), tuple(ev.points[1].tolist())
            ln = math.dist(p0, p1)
            if ln < 1e-4 * acc.scale:
                continue
            n = tuple(ev.normal[2].tolist())
            wc, wr = acc.free_sides(p0, p1, n, rules.wire_diameter / 2)
            tc, tr = acc.free_sides(p0, p1, n, rules.tool_radius)
            out.append(_ruling(p0, p1, ln, n, wc, tc, wr, tr))
            lines.append(li)
    return out, lines, crossed


def _label(rulings, rules) -> Tuple[str, str]:
    if not rulings:
        return "point", "no ruling long enough on the face"
    longest = max(r["length"] for r in rulings)
    flank_ok = all(any(r["tool_free"]) for r in rulings) and any(any(r["tool_room"]) for r in rulings)
    if all(all(r["wire_free"]) for r in rulings) and any(all(r["wire_room"]) for r in rulings):
        if rules.wire_length_max is not None and longest > rules.wire_length_max:
            return ("flank" if flank_ok else "point"), \
                "rulings longer than the wire bow ({:.1f} > {:.1f})".format(longest, rules.wire_length_max)
        return "wire", "every ruling is free on both sides; corners keep the wire radius"
    if flank_ok:
        return "flank", "every ruling is free on one side at the tool radius"
    blocked = sum(1 for r in rulings if not any(r["tool_free"]))
    return "point", "{} of {} rulings blocked on both sides".format(blocked, len(rulings))


# ---------------------------------------------------------------- wire metrics


def gaussian_scaled(call, face: int, fi, uv, rules) -> float:
    umin, umax, vmin, vmax = uv
    n = max(2, rules.curvature_samples)
    L = fi.diagonal
    tol = 1e-7 * max(L, 1e-300)
    q = [(umin + (i + 0.5) / n * (umax - umin), vmin + (j + 0.5) / n * (vmax - vmin))
         for i in range(n) for j in range(n)]
    st = call("classify_uv", face, q, tol).state
    keep = [p for p, s in zip(q, st) if int(s) != 0]
    kmax = 0.0
    if keep:
        ev = call("evaluate", face, keep)
        for ok, g in zip(ev.curvature_defined.tolist(), ev.gaussian.tolist()):
            if ok:
                kmax = max(kmax, abs(g))
    return kmax * L * L


def _wire_metrics(call, face, fi, uv, rulings, lines, crossed, rules) -> dict:
    from ..ruledmesh import kerf_offset, max_twist_deg  # noqa: PLC0415
    tw = max_twist_deg([[r["p1"][k] - r["p0"][k] for k in range(3)] for r in rulings])
    g = gaussian_scaled(call, face, fi, uv, rules)
    nl = len(set(lines))
    nc = len(crossed) or nl
    return {"twist_deg": tw, "gaussian_scaled": g, "developable": g <= rules.developable_tol,
            "kerf_offset": kerf_offset(rules.wire_diameter, rules.vibration), "coverage": (nl / nc) if nc else 0.0}


# ---------------------------------------------------------------- driver


def report(b, doc: str, rules: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """The RuledReport as a dict (the same keys and order as asdict(lithocam.ruled.RuledReport)). Raises _Stop on a
    failed call and ValueError on unknown rules."""
    from ..ruledmesh import kerf_offset  # noqa: PLC0415
    rl = _rules(dict(rules or {}))
    call = _Calls(b, doc)
    topo = call("topology")
    scale = call("document").diagonal
    acc = _Access(call, scale)
    faces = []
    for i in range(len(topo.faces)):
        fi = call("face", i)
        uv = tuple(fi.uv_bounds)
        ruled, dev, fams = ruled_families(call, i, fi, uv, rl, scale)
        name = fi.kind
        if not fams:
            g = gaussian_scaled(call, i, fi, uv, rl)
            faces.append(_face(i, name, ruled, dev, None, "point", "not ruled (iso-curve deviation {:.4g})".format(dev),
                               gaussian_scaled=g, developable=g <= rl.developable_tol,
                               kerf_offset=kerf_offset(rl.wire_diameter, rl.vibration)))
            continue
        best = None
        for fam in fams:
            rs, lines, crossed = _rulings(call, i, fam, uv, rl, acc)
            label, reason = _label(rs, rl)
            longest = max((r["length"] for r in rs), default=0.0)
            key = (RANK[label], bool(rs), -longest)
            if best is None or key > best[0]:
                best = (key, fam, label, reason, rs, longest, lines, crossed)
        _, fam, label, reason, rs, longest, lines, crossed = best
        wm = _wire_metrics(call, i, fi, uv, rs, lines, crossed, rl)
        faces.append(_face(i, name, ruled, dev, fam, label, reason, longest, rs, **wm))
    return {"faces": faces, "rules": asdict(rl), "scale": scale}


def _face(index, surface, ruled, deviation, family, label, reason, max_ruling=0.0, rulings=None, twist_deg=0.0,
          gaussian_scaled=None, developable=None, kerf_offset=0.0, coverage=0.0):
    return {"index": index, "surface": surface, "ruled": ruled, "deviation": deviation, "family": family,
            "label": label, "reason": reason, "max_ruling": max_ruling, "rulings": list(rulings or []),
            "twist_deg": twist_deg, "gaussian_scaled": gaussian_scaled, "developable": developable,
            "kerf_offset": kerf_offset, "coverage": coverage}


def analyse(b, doc: str, rules: Optional[Dict[str, object]] = None):
    """RuledResult or Fail. The entry of BRep.ruled."""
    try:
        return RuledResult(report(b, doc, rules))
    except _Stop as s:
        return Fail("ruled: {}".format(s.fail.reason), s.fail.kind, "ruled")
    except ValueError as e:
        return Fail("ruled: {}".format(e), "input", "ruled")


def to_json(rep: Dict[str, object]) -> str:
    """The text lithocam.ruled.RuledReport.to_json writes (json.dumps(asdict(...), indent=1))."""
    return json.dumps(rep, indent=1)


def write_json(rep: Dict[str, object], path: str) -> str:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(to_json(rep))
    return str(path)


def counts(rep: Dict[str, object]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for f in rep["faces"]:
        out[f["label"]] = out.get(f["label"], 0) + 1
    return out
