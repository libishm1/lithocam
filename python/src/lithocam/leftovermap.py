# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Leftover colour map: the stock left on the part after a stock simulation, per sample of the part surface
(numpy only; docs/LEFTOVER_MAP.md).

    lm = leftover_map(run.stock, part_tris, stage="finish")          # run: studio.process.StockRun
    lm.values            # (n,) signed leftover at the sample vertices, mm: + stock remains, - a gouge
    lm.summary()         # max leftover, max gouge, area share per band, the cell and the sample spacing
    lm.vertex_colors()   # (n, 3) one colour per sample vertex, by band

Value. The stock simulation keeps a signed distance grid (lithocam.sdfstock.SdfStock: negative inside the
material, mm). The leftover at a point p of the part surface is -stock(p), read by trilinear interpolation
(lithocam.pointsdf.sample_grid): where material still covers p it is the distance from p up to the stock surface;
where the cutter went into the part it is negative, the depth of the gouge. The grid is clamped at band x cell
(SdfStock.band, 3 cells by default), so a leftover above that reads as the clamp. Such a reading is "at least the
clamp" and gets a band of its own (stock_clamped): it is never put in a band whose upper edge it may exceed. A
gouge deeper than the clamp reads as the clamp too (max_gouge_is_clamped). A sample outside the grid has no value
("no stock data"). The value is as good as the grid: about one stock cell.

Samples. The part's own vertices, or with sample_mm the triangles split until no edge is longer (1 to 4 midpoint
splits). There is no default spacing: the result states the spacing it has (median and longest edge).

Bands. Fixed, from the tolerance profile (lithocam.studio.tolerance; docs/TOLERANCE.md), for the stage asked:
  gouge beyond tolerance      value < -T(stage)                      an error (`issues`)
  within tolerance            -T(stage) <= value <= T(stage)
  stock, up to a coarser T    one band per coarser stage of the profile whose T is larger, up to that T
  stock above the coarsest    above the largest T of the profile
  stock at least the clamp    a clamped reading (see Value)
No threshold is made up here: every band edge is a machining tolerance T of the profile. When the stock cell is
coarser than T(stage) the map cannot confirm that stage: `resolves_tolerance` is False and the legend says so.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

GOUGE_RGB = (1.0, 0.0, 1.0)            # magenta: used for nothing else in the studio's stock or part colours
WITHIN_RGB = (0.25, 0.75, 0.30)
NO_DATA_RGB = (0.45, 0.45, 0.45)
# stock remaining, from little to much: light to dark blue (as many as the profile has coarser stages, plus one)
STOCK_RGB = ((0.70, 0.86, 1.0), (0.42, 0.68, 0.96), (0.20, 0.47, 0.85), (0.08, 0.27, 0.62), (0.03, 0.12, 0.38))


class LeftoverError(ValueError):
    """A leftover map that cannot be made; the text says what is missing."""


@dataclass
class Band:
    key: str                     # gouge, within, stock_<stage>, stock_above, stock_clamped, no_data
    label: str
    lo: float                    # value range (lo, hi], mm; -inf / inf at the ends
    hi: float
    rgb: Tuple[float, float, float]
    area_mm2: float = 0.0
    share: float = 0.0           # of the sampled area
    samples: int = 0


def refine(tris: np.ndarray, max_edge: float, max_tris: int) -> np.ndarray:
    """Triangles (m, 3, 3) split 1 to 4 at the edge midpoints until no edge is longer than max_edge. Only the
    triangles that need it are split, so neighbours may meet at a midpoint (the surface is unchanged)."""
    T = np.asarray(tris, float).reshape(-1, 3, 3)
    if not (max_edge > 0 and math.isfinite(max_edge)):
        raise LeftoverError("sample_mm must be > 0 (got {!r})".format(max_edge))
    done = []
    while len(T):
        E = np.linalg.norm(T - np.roll(T, -1, axis=1), axis=2).max(1)
        big = E > max_edge
        done.append(T[~big])
        T = T[big]
        if not len(T):
            break
        if sum(len(d) for d in done) + 4 * len(T) > max_tris:
            raise LeftoverError("sampling the part every {:g} mm needs more than {} triangles; use a larger "
                                "sample_mm".format(max_edge, max_tris))
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        T = np.concatenate([np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1), np.stack([ca, bc, c], 1),
                            np.stack([ab, bc, ca], 1)])
    return np.concatenate(done) if done else np.zeros((0, 3, 3))


def stage_bands(profile, stage: str) -> Tuple[float, List[Band]]:
    """(T of the stage, the bands) from a tolerance profile (a ToleranceProfile, its dict, or None for the suggested
    one). LeftoverError when the profile states no T for the stage."""
    from .studio.tolerance import STAGES, ToleranceProfile
    prof = profile if profile is not None else ToleranceProfile.suggested()
    if isinstance(prof, dict):
        prof = ToleranceProfile.from_dict(prof)
    if stage not in STAGES:
        raise LeftoverError("choose the stage whose tolerance the map is read against: one of {} (got {!r}); there "
                            "is no default".format(", ".join(STAGES), stage))
    T = prof.derive(stage)["T_mm"]
    if not T or T <= 0:
        raise LeftoverError("the tolerance profile '{}' states no machining tolerance for stage '{}'".format(
            prof.name, stage))
    T = float(T)
    coarser = sorted({(float(prof.derive(s)["T_mm"]), s) for s in STAGES
                      if prof.derive(s)["T_mm"] and float(prof.derive(s)["T_mm"]) > T})
    bands = [Band("gouge", "gouge beyond the {} tolerance (deeper than {:g} mm)".format(stage, T), -math.inf, -T,
                  GOUGE_RGB),
             Band("within", "within the {} tolerance (+/- {:g} mm)".format(stage, T), -T, T, WITHIN_RGB)]
    lo = T
    for k, (Tc, s) in enumerate(coarser):
        bands.append(Band("stock_" + s, "stock {:g} to {:g} mm (up to the {} tolerance)".format(lo, Tc, s), lo, Tc,
                          STOCK_RGB[min(k, len(STOCK_RGB) - 3)]))
        lo = Tc
    bands.append(Band("stock_above", "stock above {:g} mm".format(lo), lo, math.inf, STOCK_RGB[-1]))
    bands.append(Band("no_data", "no stock data (outside the stock grid)", math.nan, math.nan, NO_DATA_RGB))
    return T, bands


@dataclass
class LeftoverMap:
    tris: np.ndarray                 # (m, 3, 3) the sample triangles, mm, part frame
    values: np.ndarray               # (m, 3) signed leftover at every triangle corner, mm (nan: no stock data)
    bands: List[Band]
    stage: str
    T_mm: float
    profile: str
    cell_mm: float
    clamp_mm: float
    sample_median_mm: float
    sample_max_mm: float
    sample_from: str
    issues: List[Dict[str, object]] = field(default_factory=list)

    @property
    def resolves_tolerance(self) -> bool:
        """Whether the stock cell is fine enough to say anything at this stage's tolerance (cell <= T)."""
        return self.cell_mm <= self.T_mm

    def band_index(self, values: np.ndarray) -> np.ndarray:
        """Index into `bands` for values (any shape); nan goes to the no-data band."""
        v = np.asarray(values, float)
        out = np.full(v.shape, len(self.bands) - 1, np.int64)
        for k, b in enumerate(self.bands[:-1]):
            if b.key == "stock_clamped":
                continue
            if b.key == "gouge":
                m = v < b.hi
            elif b.key == "within":
                m = (v >= b.lo) & (v <= b.hi)
            else:
                m = (v > b.lo) & (v <= b.hi)
            out[m] = k
        keys = [b.key for b in self.bands]
        if "stock_clamped" in keys:              # a clamped reading is "at least": its own band
            out[v >= self.clamp_mm * (1.0 - 1e-4)] = keys.index("stock_clamped")
        return out

    def corner_colors(self) -> np.ndarray:
        """(m, 3, 3) a colour per triangle corner by its band (what lithocam.studio.view3d.colored_mesh_entity
        takes)."""
        rgb = np.array([b.rgb for b in self.bands])
        return rgb[self.band_index(self.values)]

    def summary(self) -> Dict[str, object]:
        v = self.values[np.isfinite(self.values)]
        top = float(v.max()) if len(v) else None
        return {"units": "mm", "stage": self.stage, "T_mm": self.T_mm, "profile": self.profile,
                "stock_cell_mm": self.cell_mm, "clamp_mm": self.clamp_mm,
                "sample_spacing_median_mm": round(self.sample_median_mm, 6),
                "sample_spacing_max_mm": round(self.sample_max_mm, 6), "sample_from": self.sample_from,
                "samples": int(self.values.size), "triangles": int(len(self.tris)),
                "max_leftover_mm": None if top is None else round(max(top, 0.0), 6),
                "max_leftover_is_clamped": bool(top is not None and top >= self.clamp_mm * (1 - 1e-6)),
                "max_gouge_mm": round(max(-float(v.min()), 0.0), 6) if len(v) else None,
                "max_gouge_is_clamped": bool(len(v) and -float(v.min()) >= self.clamp_mm * (1 - 1e-4)),
                "resolves_tolerance": self.resolves_tolerance,
                "bands": [{"key": b.key, "label": b.label, "rgb": list(b.rgb), "area_mm2": round(b.area_mm2, 3),
                           "area_share": round(b.share, 6), "samples": b.samples} for b in self.bands],
                "issues": [dict(i) for i in self.issues], "legend": self.legend()}

    def legend(self) -> List[str]:
        """The legend as text lines: what the map was computed at first, then one line per band."""
        out = ["Leftover on the part, mm (+ stock remains, - gouge), against the {} tolerance T = {:g} mm "
               "(profile '{}')".format(self.stage, self.T_mm, self.profile),
               "stock cell {:g} mm; samples every {:.3g} mm (median), {:.3g} mm at most ({}); readings above "
               "{:g} mm are clamped".format(self.cell_mm, self.sample_median_mm, self.sample_max_mm,
                                            self.sample_from, self.clamp_mm)]
        if not self.resolves_tolerance:
            out.append("NOT A CHECK AT THIS STAGE: the stock cell ({:g} mm) is coarser than T ({:g} mm)".format(
                self.cell_mm, self.T_mm))
        for b in self.bands:
            out.append("{:5.1f} %  {}".format(100.0 * b.share, b.label))
        return out


def leftover_map(stock, tris, stage: str, profile=None, sample_mm: Optional[float] = None,
                 max_tris: Optional[int] = None) -> LeftoverMap:
    """The leftover map of a part (triangles (m, 3, 3), mm, the frame of the stock grid) on a simulated stock (an
    SdfStock, e.g. StockRun.stock). stage: the tolerance stage the bands are read against (required). sample_mm:
    split the triangles to this edge length first (None: the part's own vertices). See the module text."""
    from . import pointsdf
    T = np.asarray(tris, float).reshape(-1, 3, 3)
    if not len(T):
        raise LeftoverError("the part has no triangles")
    Tmm, bands = stage_bands(profile, stage)
    from .studio.tolerance import ToleranceProfile
    pname = (profile.name if hasattr(profile, "name") else (profile or {}).get("name", "")) if profile is not None \
        else ToleranceProfile.suggested().name
    if sample_mm is not None:
        if max_tris is None:
            from . import finestock
            max_tris = int(finestock.max_voxels())
        T = refine(T, float(sample_mm), max_tris)
        how = "the part split to sample_mm = {:g} mm".format(float(sample_mm))
    else:
        how = "the part's own vertices"
    E = np.linalg.norm(T - np.roll(T, -1, axis=1), axis=2)
    vals = -pointsdf.sample_grid(stock, T.reshape(-1, 3)).reshape(-1, 3)
    cell = float(stock.cell)
    bands.insert(len(bands) - 1, Band("stock_clamped", "stock at least {:g} mm (clamped reading: the stock grid "
                                      "stores no more)".format(float(stock.band) * cell), math.nan, math.nan,
                                      STOCK_RGB[-1]))
    for b in bands:
        if b.key == "stock_above":
            b.rgb = STOCK_RGB[-2]
    lm = LeftoverMap(T, vals, bands, stage, Tmm, pname, cell, float(stock.band) * cell, float(np.median(E)),
                     float(E.max()), how)
    # area share per band: a triangle goes to the band of its worst corner (the lowest value; no data if any is nan)
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    worst = np.where(np.isnan(vals).any(1), np.nan, np.nanmin(np.where(np.isnan(vals), np.inf, vals), axis=1))
    tb = lm.band_index(worst)
    cb = lm.band_index(vals)
    total = float(area.sum())
    for k, b in enumerate(bands):
        b.area_mm2 = float(area[tb == k].sum())
        b.share = b.area_mm2 / total if total > 0 else 0.0
        b.samples = int((cb == k).sum())
    g = bands[0]
    if g.samples:
        deep = float(-np.nanmin(vals))
        lm.issues.append({"severity": "error", "code": "LEFTOVER_GOUGE", "value": round(deep, 6), "limit": Tmm,
                          "message": "gouge beyond the {} tolerance: up to {:.3f} mm into the part (limit {:g} mm) "
                                     "over {:.1f} mm2, {:.2f} % of the sampled area; read on a {:g} mm stock cell, "
                                     "samples every {:.3g} mm".format(stage, deep, Tmm, g.area_mm2, 100 * g.share,
                                                                      cell, lm.sample_median_mm)})
    if not lm.resolves_tolerance:
        lm.issues.append({"severity": "warning", "code": "LEFTOVER_CELL_COARSE", "value": cell, "limit": Tmm,
                          "message": "the leftover map is not a check at the {} stage: the stock cell ({:g} mm) is "
                                     "coarser than its tolerance ({:g} mm); run the stock at a finer cell".format(
                                         stage, cell, Tmm)})
    if bands[-1].samples:
        lm.issues.append({"severity": "warning", "code": "LEFTOVER_NO_DATA", "value": bands[-1].samples,
                          "limit": 0, "message": "{} samples of the part lie outside the stock grid: no leftover "
                                                 "there".format(bands[-1].samples)})
    return lm


NO_CHECK = "no leftover check was run"


def post_gate(lm: Optional[LeftoverMap]) -> Dict[str, object]:
    """What a leftover map means for posting: {"status", "blocks", "message"}.
      "none"         no map: nothing was checked; posting is not blocked by this gate, and the message says so
      "not_a_check"  the stock cell is coarser than the stage tolerance: the map cannot confirm the stage, so it
                     does not block, and the message says so (a gouge it shows is named, as unconfirmed)
      "blocked"      a gouge beyond the stage tolerance on a cell that resolves it: posting is refused; the
                     message names the depth, the area and the stock cell it was read at
      "passed"       a map that resolves the tolerance and shows no gouge beyond it
    A stale stock run is the caller's to detect; it is no check (status "none")."""
    if lm is None:
        return {"status": "none", "blocks": False, "message": NO_CHECK}
    gouge = next((i for i in lm.issues if i["code"] == "LEFTOVER_GOUGE"), None)
    if not lm.resolves_tolerance:
        return {"status": "not_a_check", "blocks": False,
                "message": "{}: the leftover map at the {} stage is not a check, its stock cell ({:g} mm) is "
                           "coarser than the tolerance ({:g} mm){}".format(
                               NO_CHECK, lm.stage, lm.cell_mm, lm.T_mm,
                               "; it shows a gouge that this cell cannot confirm" if gouge else "")}
    if gouge is not None:
        return {"status": "blocked", "blocks": True, "depth_mm": gouge["value"], "limit_mm": gouge["limit"],
                "cell_mm": lm.cell_mm, "message": "not posted: " + gouge["message"]}
    return {"status": "passed", "blocks": False,
            "message": "leftover check passed at the {} stage (T {:g} mm): no gouge beyond tolerance; stock cell "
                       "{:g} mm, samples every {:.3g} mm".format(lm.stage, lm.T_mm, lm.cell_mm, lm.sample_median_mm)}
