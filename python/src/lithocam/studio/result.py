# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Result files: the solved plan of a program, saved next to its station and replayed later without planning again.

A result file (`<station>.<program>.lcr.npz`) is one compressed numpy archive:

  header      UTF-8 JSON: format "lithocam.result", version, robot, program name, station key, the per-step
              signature (studio.livestock.signature), per segment its program step, label, tool id, table angle at
              its start, sample count, link flag (a joint move between two steps, "transition to ..."), and the
              expansion's messages, errors, ops (per cutting step: feed, rpm, time), freed pieces and the
              collision path that produced the plan ("collision", program.Expansion.collision; "" = none)
  q           (n, dof) joints, radians, every sample of every segment in order
  feed, ok    (n,) cutting move, IK converged and collision free
  tcp         (n, 3) TCP positions, metres, robot base frame
  e1          (n,) table angle per sample, radians (NaN where a segment has none)
  track       (n,) linear track position, metres, only when a segment carries one (no shipped cell has a track)
  seg_end     (segments,) cumulative sample counts; tcp_offset (segments, 4, 4) active TCP in the flange frame
  guard*      below-stock guard points of wire segments
  records     UTF-8 JSON of the post records [[kind, data], ...]: the posted program can be written again
  stock_*     the stock run (studio.process.StockRun) when one was saved: snapshot meshes, per-cut records and the
              final SDF grid

The guard: a result belongs to one station and one program. `open_result` compares the saved signature with the
signature of the station and program at hand. On any difference it raises StaleResult, or, with allow_stale, loads
it marked stale: the expansion's key is then "" so it is replayed but never posted (the studio and Session.post
compare that key with the station before posting).
"""
from __future__ import annotations

import datetime
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .. import post
from ..sdfstock import SdfStock
from . import program

FORMAT = "lithocam.result"
VERSION = 1
SUFFIX = ".lcr.npz"


class StaleResult(ValueError):
    """The result was made from another station or program than the one it is opened against."""


@dataclass
class Loaded:
    expansion: program.Expansion
    stock_run: Optional[object]            # studio.process.StockRun or None
    header: Dict[str, object]
    signature: List[str]
    stale: bool = False
    reasons: List[str] = field(default_factory=list)   # why it is stale ("" when fresh)

    @property
    def program_name(self) -> str:
        return str(self.header.get("program", ""))


def default_path(station_path, program_name: str) -> Path:
    """`<station stem>.<program>.lcr.npz` beside the station file (station.lcs.json -> station.Main.lcr.npz)."""
    p = Path(station_path)
    stem = p.name
    for suf in (".lcs.json", ".json"):
        if stem.endswith(suf):
            stem = stem[:-len(suf)]
            break
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in program_name) or "program"
    return p.with_name("{}.{}{}".format(stem, safe, SUFFIX))


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, Path):
        return str(v)
    raise TypeError("not JSON serialisable: {}".format(type(v).__name__))


def _blob(obj) -> np.ndarray:
    return np.frombuffer(json.dumps(obj, default=_jsonable).encode("utf-8"), dtype=np.uint8)


def _unblob(a) -> object:
    return json.loads(bytes(np.asarray(a, dtype=np.uint8)).decode("utf-8"))


def _is_link(label: str) -> bool:
    return label.startswith("transition to ")


# ---------------------------------------------------------------- save
def save(path, station: "program.Station", prog: "program.Program", expansion: "program.Expansion",
         stock_run=None, signature: Optional[List[str]] = None) -> str:
    """Write the result file. `signature`: what the expansion was made from (studio.livestock.signature); None =
    the signature of `station` and `prog` now (call right after planning). Returns the path written."""
    from . import livestock
    sig = list(signature) if signature is not None else livestock.signature(station, prog)
    segs = expansion.segments
    dof = segs[0].q.shape[1] if segs and segs[0].q.ndim == 2 else 6
    n = [len(s.q) for s in segs]
    N = int(sum(n))
    arrays: Dict[str, np.ndarray] = {}
    arrays["q"] = np.vstack([np.asarray(s.q, float).reshape(-1, dof) for s in segs]) if N else np.zeros((0, dof))
    arrays["feed"] = np.concatenate([np.asarray(s.feed, bool) for s in segs]) if N else np.zeros(0, bool)
    arrays["ok"] = np.concatenate([np.asarray(s.ok, bool) for s in segs]) if N else np.zeros(0, bool)
    arrays["tcp"] = np.vstack([np.asarray(s.tcp, float).reshape(-1, 3) for s in segs]) if N else np.zeros((0, 3))
    e1 = []
    for s, k in zip(segs, n):
        e = getattr(s, "e1", None)
        e1.append(np.asarray(e, float) if e is not None and len(e) == k else np.full(k, np.nan))
    arrays["e1"] = np.concatenate(e1) if N else np.zeros(0)
    if any(getattr(s, "track", None) is not None for s in segs):
        arrays["track"] = np.concatenate([np.asarray(s.track, float) if getattr(s, "track", None) is not None
                                          else np.full(k, np.nan) for s, k in zip(segs, n)])
    arrays["seg_end"] = np.cumsum(n).astype(np.int64)
    arrays["tcp_offset"] = np.stack([np.asarray(s.tcp_offset, float) for s in segs]) if segs else np.zeros((0, 4, 4))
    gn = [0 if s.guard is None else len(s.guard) for s in segs]
    if any(gn):
        arrays["guard"] = np.vstack([np.asarray(s.guard, float).reshape(-1, 3) for s in segs if s.guard is not None])
        arrays["guard_n"] = np.asarray([-1 if s.guard is None else len(s.guard) for s in segs], np.int64)
    arrays["records"] = _blob([[r.kind, r.data] for r in expansion.records])
    header = {
        "format": FORMAT, "version": VERSION,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "robot": station.robot, "program": prog.name, "dof": int(dof), "samples": N,
        "station_key": expansion.key, "signature": sig,
        "collisions": getattr(expansion, "collisions", None),     # planned with collision checks (None = unknown)
        "units": {"q": "rad", "tcp": "m, robot base", "e1": "rad", "track": "m", "tcp_offset": "m, flange frame",
                  "stock": "mm, work frame"},
        "segments": [{"step": int(s.step), "label": s.label, "tool": s.tool, "yaw": float(s.yaw), "n": k,
                      "link": _is_link(s.label)} for s, k in zip(segs, n)],
        "messages": list(expansion.messages), "errors": list(expansion.errors),
        "ops": list(getattr(expansion, "ops", []) or []), "pieces": list(getattr(expansion, "pieces", []) or []),
        # the typed issues (program.Issue as dicts: code, severity, step, message, value, limit), e.g. CHORD_GOUGE
        "issues": [i.to_dict() for i in (getattr(expansion, "typed_issues", None) or [])],
        "collision": str(getattr(expansion, "collision", "") or ""),
        "stock": None,
        # the cell data warnings (studio.cell_limits.WARNINGS texts) and the cable report of the program
        "cell_warnings": list(getattr(expansion, "cell_warnings", None) or []),
        "cable": getattr(expansion, "cable", None),
        "body_gaps": None,
        # the roughing as planned (studio.stock_guard.record_rough): another session reads it back
        "rough_record": getattr(expansion, "rough_record", None),
        # the left-out cut samples of the statue steps, one first cause each (studio.causes.ledger)
        "left_out_causes": getattr(expansion, "left_out_causes", None),
        # Station.machine_until: the text when this program is simulated only, not posted ("" = posted)
        "simulated_only": str(getattr(expansion, "simulated_only", "") or ""),
        # every refused link, typed (linkplan.FAIL_*, the body pair and depth of an end in collision, the postures
        # tried): Expansion.stats["link_refusals"], for lithocam.diagnostics (2026-12-02; absent in older files)
        "link_refusals": list((getattr(expansion, "stats", None) or {}).get("link_refusals") or []),
        # every Expansion.stats entry (2026-12-05): the post gate reads "wire_stock_missing" (claim C5), so a reloaded
        # wire plan without its stock box is refused as in the session that planned it (wiresaw fixes 4, finding 1)
        "stats": dict(getattr(expansion, "stats", None) or {}),
        # "prove" or "inspect" (studio.inspect_mode; an INSPECT plan is never posted) and its marks
        "mode": str(getattr(expansion, "mode", "prove") or "prove"),
        "inspect": getattr(expansion, "inspect", None),
        # sha256 of the input files the plan read (program.inputs_digest, claim C9): a loaded result whose input
        # files changed since is refused by the post gate ("" = not recorded)
        "inputs_digest": str(getattr(expansion, "inputs_digest", "") or ""),
    }
    gaps = getattr(expansion, "body_gaps", None)
    if gaps is not None and len(gaps.get("stock", ())) == N:
        # per sample (studio.stock_guard.measure): gap_<obstacle>_mm the least rigid-body gap (inf = farther than
        # the band, NaN = not measured), gap_<obstacle>_body the body (index into header body_gaps.names, -1 = none),
        # gap_need_mm the clearance in use against the stone for the body of gap_stock
        for k in ("stock", "part", "table"):
            arrays["gap_{}_mm".format(k)] = np.asarray(gaps[k], np.float32)
            arrays["gap_{}_body".format(k)] = np.asarray(gaps[k + "_body"], np.int16)
        arrays["gap_need_mm"] = np.asarray(gaps["need"], np.float32)
        header["body_gaps"] = {"names": list(gaps["names"]), "summary": gaps["summary"],
                               "obstacles": {"stock": "the stone present before the step (studio.stock_guard)",
                                             "part": "the finished part (signed mesh distance)",
                                             "table": "the turntable top"}}
    if stock_run is not None:
        header["stock"] = _put_stock(arrays, stock_run)
    arrays["header"] = _blob(header)
    path = Path(path)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    path.write_bytes(buf.getvalue())
    return str(path)


def _put_stock(arrays: Dict[str, np.ndarray], run) -> Dict[str, object]:
    fr = run.frames
    arrays["stock_frame_index"] = np.asarray([f[0] for f in fr], np.int64)
    arrays["stock_frame_nv"] = np.asarray([len(f[1]) for f in fr], np.int64)
    arrays["stock_frame_nf"] = np.asarray([len(f[2]) for f in fr], np.int64)
    arrays["stock_frame_V"] = np.vstack([np.asarray(f[1], np.float32).reshape(-1, 3) for f in fr]) if fr else \
        np.zeros((0, 3), np.float32)
    arrays["stock_frame_F"] = np.vstack([np.asarray(f[2], np.int32).reshape(-1, 3) for f in fr]) if fr else \
        np.zeros((0, 3), np.int32)
    arrays["stock_frame_volumes"] = np.asarray(run.frame_volumes, float)
    st = run.steps
    tools = sorted({c.tool for c in st})
    kinds = sorted({c.kind for c in st})
    arrays["stock_cut_index"] = np.asarray([c.index for c in st], np.int64)
    arrays["stock_cut_segment"] = np.asarray([c.segment for c in st], np.int64)
    arrays["stock_cut_tool"] = np.asarray([tools.index(c.tool) for c in st], np.int32)
    arrays["stock_cut_kind"] = np.asarray([kinds.index(c.kind) for c in st], np.int32)
    for name in ("removed", "length", "contact", "wire_span"):
        arrays["stock_cut_" + name] = np.asarray([getattr(c, name) for c in st], float)
    for name in ("p0", "p1", "axis"):
        arrays["stock_cut_" + name] = np.asarray([getattr(c, name) for c in st], float).reshape(-1, 3)
    arrays["stock_cut_q"] = np.asarray([c.q for c in st], float).reshape(len(st), -1)
    arrays["stock_cut_ok"] = np.asarray([c.ok for c in st], bool)
    arrays["stock_removed"] = np.asarray(run.removed, float)
    arrays["stock_sdf"] = np.asarray(run.stock.sdf, np.float32)
    return {"tools": tools, "kinds": kinds, "cell": float(run.cell), "seconds": float(run.seconds),
            "initial_volume": float(run.initial_volume), "total_removed": float(run.total_removed),
            "messages": list(run.messages), "sdf_origin": [float(v) for v in run.stock.origin],
            "sdf_cell": float(run.stock.cell), "sdf_band": float(run.stock.band),
            "device": str(getattr(run, "device", "cpu"))}         # what cut the stock: cpu or the GPU (gpu.stock)


# ---------------------------------------------------------------- load
def load(path) -> Loaded:
    """Read a result file as it was saved (no station check: see open_result)."""
    with np.load(str(path), allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    if "header" not in a:
        raise ValueError("{}: not a lithocam result file (no header)".format(path))
    h = _unblob(a["header"])
    if h.get("format") != FORMAT:
        raise ValueError("{}: format '{}', expected '{}'".format(path, h.get("format"), FORMAT))
    if int(h.get("version", 0)) > VERSION:
        raise ValueError("{}: result version {} is newer than this lithocam reads ({})".format(
            path, h.get("version"), VERSION))
    ends = np.asarray(a["seg_end"], np.int64)
    starts = np.r_[0, ends[:-1]] if len(ends) else ends
    guard_n = a.get("guard_n")
    g_at = 0
    segs: List[program.Segment] = []
    for k, sh in enumerate(h["segments"]):
        i0, i1 = int(starts[k]), int(ends[k])
        e = a["e1"][i0:i1]
        g = None
        if guard_n is not None and guard_n[k] >= 0:
            g = a["guard"][g_at:g_at + int(guard_n[k])].copy()
            g_at += int(guard_n[k])
        seg = program.Segment(int(sh["step"]), sh["label"], a["q"][i0:i1].copy(), a["feed"][i0:i1].copy(),
                              a["ok"][i0:i1].copy(), a["tcp"][i0:i1].copy(), a["tcp_offset"][k].copy(),
                              sh["tool"], float(sh["yaw"]), None if np.isnan(e).any() else e.copy(), g)
        if "track" in a and not np.isnan(a["track"][i0:i1]).any():
            seg.track = a["track"][i0:i1].copy()
        segs.append(seg)
    recs = [post.Rec(kind, data) for kind, data in _unblob(a["records"])]
    ex = program.Expansion(segs, recs, list(h.get("messages", [])), list(h.get("errors", [])),
                           str(h.get("station_key", "")), list(h.get("ops", [])), list(h.get("pieces", [])),
                           origin="result {}".format(path), collisions=h.get("collisions"),
                           collision=str(h.get("collision", "") or ""),
                           typed_issues=[program.Issue(**{k: d.get(k) for k in program.Issue.__dataclass_fields__})
                                         for d in h.get("issues", []) if isinstance(d, dict) and "code" in d])
    ex.cable = h.get("cable")
    ex.cell_warnings = list(h.get("cell_warnings", []) or [])
    ex.rough_record = h.get("rough_record")
    ex.left_out_causes = h.get("left_out_causes")
    ex.simulated_only = str(h.get("simulated_only") or "")
    ex.mode = str(h.get("mode") or "prove")             # files before 2026-12-02 are PROVE plans
    ex.inspect = h.get("inspect")
    ex.inputs_digest = str(h.get("inputs_digest") or "")    # files before 2026-12-05 have none: taken at the post
    if isinstance(h.get("stats"), dict):     # files of 2026-12-05 on: every stats entry, the gate's inputs among them
        ex.stats.update(h["stats"])
    if h.get("link_refusals") is not None:   # files of 2026-12-02 on; older ones have none (diagnostics then types
        ex.stats["link_refusals"] = list(h["link_refusals"])     # the refusals from their error text)
    if ex.rough_record:                  # the roughing as planned in that session, for the finishing steps here
        from . import stock_guard
        stock_guard.register_rough(ex.rough_record)
    if h.get("body_gaps") and "gap_stock_mm" in a:
        ex.body_gaps = {k: a["gap_{}_mm".format(k)].copy() for k in ("stock", "part", "table")}
        ex.body_gaps.update({k + "_body": a["gap_{}_body".format(k)].copy() for k in ("stock", "part", "table")})
        ex.body_gaps.update(need=a["gap_need_mm"].copy(), names=list(h["body_gaps"]["names"]),
                            summary=h["body_gaps"]["summary"])
    run = _get_stock(a, h["stock"]) if h.get("stock") else None
    return Loaded(ex, run, h, list(h.get("signature", [])))


def _get_stock(a: Dict[str, np.ndarray], m: Dict[str, object]):
    from . import process
    fr = []
    v_at = f_at = 0
    for idx, nv, nf in zip(a["stock_frame_index"], a["stock_frame_nv"], a["stock_frame_nf"]):
        fr.append((int(idx), a["stock_frame_V"][v_at:v_at + nv].astype(float),
                   a["stock_frame_F"][f_at:f_at + nf].astype(np.int64)))
        v_at += int(nv)
        f_at += int(nf)
    tools, kinds = m["tools"], m["kinds"]
    steps = [process.StepCut(int(a["stock_cut_index"][i]), int(a["stock_cut_segment"][i]),
                             tools[int(a["stock_cut_tool"][i])], kinds[int(a["stock_cut_kind"][i])],
                             float(a["stock_cut_removed"][i]), float(a["stock_cut_length"][i]),
                             a["stock_cut_p0"][i].copy(), a["stock_cut_p1"][i].copy(), a["stock_cut_axis"][i].copy(),
                             a["stock_cut_q"][i].copy(), float(a["stock_cut_contact"][i]),
                             float(a["stock_cut_wire_span"][i]), bool(a["stock_cut_ok"][i]))
             for i in range(len(a["stock_cut_index"]))]
    stock = SdfStock(a["stock_sdf"], m["sdf_origin"], m["sdf_cell"], m["sdf_band"])
    return process.StockRun(fr, [float(v) for v in a["stock_frame_volumes"]], steps, a["stock_removed"].copy(),
                            float(m["total_removed"]), stock, float(m["initial_volume"]), float(m["cell"]),
                            float(m["seconds"]), list(m.get("messages", [])), str(m.get("device", "cpu")))


# ---------------------------------------------------------------- guard
def differences(saved: List[str], now: List[str]) -> List[str]:
    """What changed between two signatures (studio.livestock.signature): the station, and which steps."""
    out = []
    if not saved or not now:
        return ["no signature to compare"]
    if saved[0] != now[0]:
        out.append("the station changed (robot, work frame, part, stock, tools, table or cell settings)")
    a, b = saved[1:], now[1:]
    changed = [i + 1 for i in range(min(len(a), len(b))) if a[i] != b[i]]
    if changed:
        out.append("program step(s) {} changed".format(", ".join(str(i) for i in changed[:12]) +
                                                       (" ..." if len(changed) > 12 else "")))
    if len(a) != len(b):
        out.append("the program has {} steps, the result {}".format(len(b), len(a)))
    return out


def open_result(path, station: "program.Station", prog: Optional["program.Program"] = None,
                allow_stale: bool = False) -> Loaded:
    """Load a result for replay against the station and program at hand (prog None: the station's program of the
    saved name). Raises StaleResult when either differs from what the result was made from, unless allow_stale:
    then the result is marked stale, its expansion key is "" (it is never posted) and the reasons are in
    Loaded.reasons and the expansion's messages."""
    from . import livestock
    res = load(path)
    if station.robot != res.header.get("robot"):
        raise StaleResult("{}: made for the {}, the station has the {}".format(path, res.header.get("robot"),
                                                                              station.robot))
    if prog is None:
        prog = next((p for p in station.programs if p.name == res.program_name), None)
    if prog is None:
        reasons = ["the station has no program '{}'".format(res.program_name)]
    else:
        reasons = differences(res.signature, livestock.signature(station, prog))
    if reasons:
        if not allow_stale:
            raise StaleResult("{}: stale result: {}".format(path, "; ".join(reasons)))
        res.stale = True
        res.reasons = reasons
        res.expansion.key = ""
        res.expansion.messages.insert(0, "STALE result (replay only, not posted): " + "; ".join(reasons))
    return res
