# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Headless API additions (registered on api.Session by api.py): the scanned blank as the stock (lithocam.scanblank;
docs/SCANNED_BLANK.md) and the time and cost estimate of programs and routes (lithocam.estimate; docs/ESTIMATE.md).

    s.load_blank("block.e57", cell=5.0, voxel=2.0)        # read, clean, make solid; numbers back
    s.fit_blank(up=(0, 0, 1), planes=[((x, y, z), (nx, ny, nz))], plane_clearance=5.0)
    s.use_blank("blank_in_part_frame.stl")                 # the stock box and the blank STL follow the fit
    s.estimate("Program1", events={"tool_change_s": 60}, rates={"machine_per_h": 40, "currency": "EUR"})
    api.compare_routes(s, {"wire": "Wire", "milling": "Mill"}, rates={"wire": {...}, "milling": {...}})

Units: mm in the part (work) frame. The fit moves the blank onto the design (the design never moves), so programs
keep their frame.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from .. import estimate as EST
from .. import scanblank as SB


def _err(msg):
    from .api import ApiError
    return ApiError(msg)


def load_blank(self, path, cell: float = 5.0, voxel: float = 0.0, clean: Optional[dict] = None,
               method: str = "pat", close: int = 2, floor_z: Optional[float] = None) -> Dict[str, object]:
    """A scanned blank (mesh or cloud: LAS, E57, PLY, XYZ, ...; E57 metres become mm), cleaned and made solid on a
    `cell` mm grid (a cloud: scanblank.blank_from_cloud, method "pat" = pointsdf.sdf_stock by default). clean:
    arguments of scanblank.clean (None = defaults, {} = none)."""
    p = Path(path)
    if not p.exists():
        raise _err("blank file not found: {}".format(p))
    try:
        self.blank = SB.load_blank(p, float(cell), float(voxel), clean, method, int(close), floor_z)
    except ValueError as e:
        raise _err(str(e)) from None
    self.blank_T = None
    self.blank_fit = None
    return dict(self.blank.info, box=self.blank.box())


def fit_blank(self, up: Optional[Sequence[float]] = (0.0, 0.0, 1.0), planes: Sequence = (),
              plane_clearance: float = 0.0, samples: int = 2000, refine: int = 4) -> Dict[str, object]:
    """Place the design inside the blank with the largest fit margin (scanblank.fit). planes: joint or vein planes
    of the blank as (point, normal) in blank coordinates. Returns the fit report; the margin map is
    Session.blank_fit.margin (one value per design vertex)."""
    if getattr(self, "blank", None) is None:
        raise _err("load a blank first (load_blank)")
    if self.part is None:
        raise _err("no design: load_part first")
    V = np.unique(np.asarray(self.part[0], float).reshape(-1, 3), axis=0)
    pl = [p if isinstance(p, SB.Plane) else SB.Plane(np.asarray(p[0], float), np.asarray(p[1], float))
          for p in planes]
    r = SB.fit(V, self.blank, up, pl, plane_clearance, samples, refine)
    self.blank_fit, self.blank_T = r, np.linalg.inv(r.T)          # blank -> part frame
    self._blank_V = V
    return r.report()


def use_blank(self, stl_path=None) -> Dict[str, object]:
    """After fit_blank: the stock box becomes the fitted blank's box in the part frame; with stl_path the blank's
    mesh in the part frame is written (for the statue_rough step's 'blank' parameter and for viewing)."""
    if getattr(self, "blank_T", None) is None:
        raise _err("fit the design first (fit_blank)")
    V, F = self.blank.transformed_mesh(self.blank_T)
    lo, hi = V.min(0), V.max(0)
    self.station.stock = dict(xmin=float(lo[0]), xmax=float(hi[0]), ymin=float(lo[1]), ymax=float(hi[1]),
                              zmin=float(lo[2]), zmax=float(hi[2]))
    out = {"stock": self.station.stock, "triangles": int(len(F))}
    if stl_path:
        import struct
        T = V[F]
        with open(stl_path, "wb") as f:
            f.write(b"lithocam scanned blank in the part frame".ljust(80, b" ") + struct.pack("<I", len(T)))
            for t in T:
                n = np.cross(t[1] - t[0], t[2] - t[0])
                n = n / (np.linalg.norm(n) or 1.0)
                f.write(struct.pack("<12fH", *n, *t.ravel(), 0))
        out["stl"] = str(stl_path)
    return out


def _events(e):
    return e if isinstance(e, EST.Events) or e is None else EST.Events(**e)


def _rates(r):
    return r if isinstance(r, EST.Rates) or r is None else EST.Rates(**r)


def _limits(self, limits):
    if isinstance(limits, EST.Limits):
        return limits
    from . import program
    d = dict(limits or {})
    tt = program.table_settings(getattr(self.station, "turntable", None)) if getattr(self.station, "turntable",
                                                                                   None) else {}
    if "e1_speed_deg_s" not in d and tt.get("e1_speed_deg_s"):
        d["e1_speed_deg_s"] = float(tt["e1_speed_deg_s"])
    return EST.Limits(**d)


def estimate(self, program_name: str = "Program1", events=None, rates=None, limits=None) -> Dict[str, object]:
    """Time (blended .. stop-and-go) and cost of a program (lithocam.estimate). events, rates, limits: dicts of
    estimate.Events, Rates, Limits fields (or the objects)."""
    r = self.simulate(program_name)
    e = EST.estimate(r.expansion.records, program_name, _limits(self, limits), _events(events), _rates(rates))
    return e.to_dict()


def compare_routes(session, routes: Dict[str, str], events=None, rates: Optional[Dict[str, object]] = None,
                   limits=None) -> Dict[str, object]:
    """Routes of one part (name -> program name), fastest first, with a Markdown table."""
    recs = {}
    for name, prog in routes.items():
        recs[name] = session.simulate(prog).expansion.records
    ests = EST.compare(recs, _limits(session, limits), _events(events),
                       {k: _rates(v) for k, v in (rates or {}).items()})
    return {"routes": [e.to_dict() for e in ests], "table": EST.table_markdown(ests)}


def register(Session, api_module):
    for f in (load_blank, fit_blank, use_blank, estimate):
        if not hasattr(Session, f.__name__):
            setattr(Session, f.__name__, f)
    if not hasattr(api_module, "compare_routes"):
        api_module.compare_routes = compare_routes
