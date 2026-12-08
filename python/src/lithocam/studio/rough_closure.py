# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The roughing closure loop as a library (owner plan 2026-12-02, O82 one-button planning).

Moved from python/tools/rough_close.py (planner round 10, stage 2 row 2), which keeps its command line and calls
close_loop. The loop:

1. Plan the roughing program with collision checks. Its roughing record lists, per setup, the cuts the plan posts by
   position ("posted"), its left-out cut samples with their causes ("left") and the posted runs that hang on a move
   that is not posted ("drop") (studio.statue_ops.rough_cut_report).
2. Per setup, every generated cut pixel that no posted piece passes, and every pixel of a "drop" run, raises the
   setup's floor at that pixel to the level above (statue.Floor). The floor is written as a new file and named in
   the setups text by file and sha256, so the chain's identity carries it.
3. The chain is generated again. The stone of a cut that is taken out STAYS in the stock model.

close_loop stops on the first of (end_code):
  CLOSURE_CLEAN       the roughing record is clean (0 unreachable, 0 errors, 0 left out);
  CLOSURE_NO_CHANGE   nothing changes between two rounds: no cut to take out, no floor pixel rises and no setup
                      leaves the chain, or the same record (counts and posted list) twice;
  CLOSURE_BUDGET      the round budget: the caller's `rounds`, else Station.close_rounds (job data), else the chain's
                      level count (the most stepdown levels of a setup), stated as derived;
  CLOSURE_CANCELLED   the cancel token (an object with is_set()) is set: checked before each round and inside the
                      planner (program.expand); the last round that finished is kept (last_good).
steps=REST (2026-12-03, per-tool floors P2) closes the statue_rest_rough steps in the same way: the rest cuts the plan
posts, leaves out (with causes) or hangs on a move that is not posted are read from the roughing record's "rest_cuts",
a rest cut the step meant to make and the plan does not post raises the floor of its rest setup (one floor per setup,
the long tool's own, written into the steps' rest_setups text), by the rest step-down. The roughing chain's setups
and their floors are not read or written by a rest round (they define the stone after the chain); no rest setup is
taken out of the program; the record is clean when no rest sample is unreachable or left out and no error stands.
Per round `progress(dict)` is called with round, unreachable, errors, left_out, seconds, taken_out and clean. The
summary ends with the causes of the last record (lithocam.diagnostics explain). Nothing is posted and no check is
changed."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

ROUGH = "statue_rough"
REST = "statue_rest_rough"        # the closure of the rest steps (2026-12-03, per-tool floors P2): steps=REST
NO_CAUSE = "not posted (no cause recorded)"
END_TEXT = {"CLOSURE_CLEAN": "clean", "CLOSURE_NO_CHANGE": "nothing changes between two rounds, record not clean",
            "CLOSURE_BUDGET": "round limit", "CLOSURE_CANCELLED": "cancelled"}


def plan_session(station_path, program_name: str, cancel=None) -> dict:
    """plan_full with the expansion kept (in memory, key "expansion") and the cancel token passed to the planner."""
    from lithocam.studio import api, statue_ops as SO
    s = api.Session.open(str(station_path))
    SO.REST_LAST.clear()                  # the rest steps of this plan only (rest mode reads them)
    t0 = time.time()
    ex = s.simulate(program_name, collisions=True, cancel=cancel).expansion
    got = _got(ex, time.time() - t0)
    got["expansion"] = ex
    return got


def _got(ex, seconds: float) -> dict:
    from lithocam.studio import statue_ops as SO
    return {"rest": dict(SO.REST_LAST), "record": ex.rough_record, "errors": [str(e) for e in ex.errors], "seconds": round(seconds, 1),
            "not_ok": int(sum(int((~np.asarray(g.ok, bool)).sum()) for g in ex.segments)),
            "cut_posted": int(sum(int((np.asarray(g.feed, bool) & np.asarray(g.ok, bool)).sum())
                                  for g in ex.segments))}


def budget_of(rounds: Optional[int], station_dict: dict, ch=None) -> dict:
    """{"rounds", "source"} of the closure's round budget: the caller's, the job's (Station.close_rounds) or the
    chain's level count (derived; needs the chain `ch`)."""
    if rounds is not None:
        return {"rounds": int(rounds), "source": "caller"}
    if station_dict.get("close_rounds") is not None:
        return {"rounds": int(station_dict["close_rounds"]), "source": "job (Station.close_rounds)"}
    lv = [len(r.row_cuts[2]) for r in ((ch or {}).get("results") or []) if getattr(r, "row_cuts", None)]
    return {"rounds": max(lv) if lv else 1, "source": "derived: the most stepdown levels of a setup ({})".format(
        max(lv) if lv else "none")}


def cause_summary(rec: Optional[dict], errors=()) -> dict:
    """{"text": lithocam.diagnostics explain of the record, "counts": {code: findings}}."""
    from lithocam.diagnostics import explain, records as R
    recs = R.from_header({"rough_record": rec or None, "errors": list(errors or [])}) if rec else []
    counts: dict = {}
    for r in recs:
        counts[r["code"]] = counts.get(r["code"], 0) + int(r.get("count") or 1)
    return {"text": explain.summary(recs), "counts": dict(sorted(counts.items()))}


def _cancelled(cancel) -> bool:
    return cancel is not None and bool(cancel.is_set())


def close_loop(station, out_dir, program_name: str = "Rough", rounds: Optional[int] = None,
               plan: Optional[Callable] = None, cancel=None, progress: Optional[Callable] = None, only=None,
               log=print, plane=None, lift=None, steps: str = ROUGH, reuse: bool = False,
               guard_every: Optional[int] = None, min_seconds: Optional[float] = None) -> dict:
    """close_loop of the module text. `reuse` (W4, studio.reuse): planned pieces and roughing step plans are kept in
    OUT_DIR/reuse between rounds and reused when every input is the same; a deterministic sample of the reused pieces
    (`guard_every`, default studio.reuse.GUARD_EVERY, an EXAMPLE share) is planned fresh and compared, a difference
    turns reuse off for the run (CLOSURE_REUSE_MISMATCH). Each round row and the summary carry "reuse": pieces and
    steps reused and replanned and the seconds saved (an estimate). `min_seconds`: pieces that planned faster are not
    stored (default studio.reuse.MIN_SECONDS). Off by default."""
    if not reuse:
        return _close_loop(station, out_dir, program_name, rounds, plan, cancel, progress, only, log, plane, lift,
                           steps, None)
    from lithocam.studio import reuse as RU
    prev = RU.configure(Path(out_dir) / "reuse", 0, guard_every, min_seconds)
    try:
        return _close_loop(station, out_dir, program_name, rounds, plan, cancel, progress, only, log, plane, lift,
                           steps, RU)
    finally:
        RU.adopt(prev)


def _close_loop(station, out_dir, program_name, rounds, plan, cancel, progress, only, log, plane, lift, steps,
                RU) -> dict:
    """Run the closure loop on the station file `station` into `out_dir` (module text). `plan(station_path,
    program_name, setup indexes, round dir) -> dict` plans one round (default: plan_session, the full program with
    collision checks). `steps`: ROUGH (the roughing steps' floors) or REST (the rest steps' own floors, the roughing
    chain left as it stands). Returns the summary (also written to close.json without the expansion): rounds, end,
    end_code, budget, last_good ({"round", "station", "record_file", "clean"}; with the default plan also
    "expansion", in memory only), causes, cause_counts, final_station, removed_setups."""
    from lithocam.studio import program as P, statue_ops as SO_
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "floors").mkdir(exist_ok=True)
    if plan is None:
        def plan(cur, pn, idxs, rdir):
            return plan_session(cur, pn, cancel)
    d = json.loads(Path(station).read_text())
    for key in ("part_path", "ruled_path", "tool_library", "cell_io", "end_effector"):
        # the copies live in OUT_DIR: the paths a station file gives relative to itself (program.Station.load)
        v = d.get(key)
        if v and v != "default" and "${LITHOCAM_DATA}" not in v and not Path(v).is_absolute():
            d[key] = str((Path(station).parent / v).resolve())
    if steps not in (ROUGH, REST):
        raise SystemExit("steps is {} or {} (got {!r})".format(ROUGH, REST, steps))
    rest = steps == REST
    if rest and (plane is not None or lift is not None):
        raise SystemExit("--plane and --lift write the roughing chain's setups: not with the rest steps")
    summary = {"station": str(station), "program": program_name, "steps": steps, "rounds": [], "removed_setups": []}
    if lift is not None and plane is None:
        raise SystemExit("--lift needs --plane (the plane a long link lifts to)")
    if plane is not None:
        d, dropped = with_plane(d, program_name, plane, lift)
        summary.update(plane_mm=float(plane), lift_mm=None if lift is None else float(lift),
                       options_taken_out=dropped)
        log("plane {} mm (EXAMPLE){} written in every setup; taken out: {}".format(
            plane, "" if lift is None else ", lift {} mm".format(lift), dropped or "none"))
    cur = out_dir / "round_00.lcs.json"
    cur.write_text(json.dumps(d, indent=1))
    budget = None if rounds is None and d.get("close_rounds") is None else budget_of(rounds, d)
    last_good, prev_sig, end_code, last_rec, last_err = None, None, None, None, []
    rnd = 0
    while True:
        if _cancelled(cancel):
            end_code = "CLOSURE_CANCELLED"
            break
        from lithocam.studio import api
        c, setups, ch = (rest_chain_of if rest else chain_of)(api.Session.open(str(cur)), program_name)
        if budget is None:
            budget = budget_of(None, d, ch)
            log("round budget {} ({})".format(budget["rounds"], budget["source"]))
        n = len(setups)
        idxs = [k for k in (c["indexes"] if rest else range(n)) if only is None or k in only]
        rdir = out_dir / "round_{:02d}".format(rnd)
        rdir.mkdir(exist_ok=True)
        if RU is not None:
            RU.set_round(rnd)
        try:
            got = plan(cur, program_name, idxs, rdir)
        except P.Cancelled:
            end_code = "CLOSURE_CANCELLED"
            break
        rec = got["record"] or {}
        key = "rest_cuts" if rest else "cuts"
        if key not in rec or any(str(k) not in rec[key] for k in idxs):
            raise SystemExit("the roughing record holds no list of posted {}cuts for every {}setup: nothing is taken "
                             "out on a record that does not say what was posted".format(
                                 "rest " if rest else "", "rest " if rest else ""))
        cuts = rec[key]
        if rest and any(k not in (got.get("rest") or {}) for k in idxs):
            raise SystemExit("the plan returned no rest results (the cuts each rest setup meant to make): the rest "
                             "closure needs a plan made in this process (statue_ops.REST_LAST)")
        rec_file = out_dir / "round_{:02d}.record.json".format(rnd)
        rec_file.write_text(json.dumps(rec))     # with the piece lists
        rr_ = rec.get("rest_rough") or {}
        row = {"round": rnd, "station": str(cur), "steps": steps,
               "unreachable": rr_.get("unreachable") if rest else rec.get("unreachable"), "errors": rec.get("errors"),
               "left_out": rr_.get("left_out") if rest else rec.get("left_out"),
               "left_out_unknown": rec.get("left_out_unknown"),
               "error_texts": got["errors"][:20], "samples_not_ok": got["not_ok"],
               "cut_samples_posted": got["cut_posted"], "seconds": got["seconds"], "setups": {},
               "per_setup": got.get("per_setup")}
        if RU is not None:
            row["reuse"] = RU.report(out_dir / "reuse", rnd)
            log("round {} reuse: {} pieces reused, {} replanned, {} steps reused, {} replanned, {} links reused, {} "
                "replanned, {} stage results reused, {} recomputed, about {} s saved (estimate){}".format(
                    rnd, row["reuse"]["pieces_reused"], row["reuse"]["pieces_replanned"],
                    row["reuse"]["steps_reused"], row["reuse"]["steps_replanned"], row["reuse"]["links_reused"],
                    row["reuse"]["links_replanned"], row["reuse"]["stages_reused"], row["reuse"]["stages_recomputed"],
                    row["reuse"]["seconds_saved_estimate"],
                    "; REUSE OFF: " + RU.MISMATCH_CODE if row["reuse"].get("disabled") else ""))
        floors, taken_total, empty, rose = {}, 0, set(), False
        for k in idxs:
            r = got["rest"][k]["result"] if rest else ch["results"][k]
            want = got["rest"][k]["intended"] if rest else None      # rest: only the cuts the step meant to make
            opt = dict(setups[k][2]) if len(setups[k]) > 2 else {}
            old = _floor_state(opt["floor"]) if "floor" in opt else None
            taken = not_posted(r, cuts.get(str(k)) or {}, intended=want)
            # the boundary passes (round 11, rind): their pixels, one pixel lattice, taken out on their own pixel
            taken_p = not_posted(r, cuts.get(str(k)) or {}, r.pass_cuts, intended=want) \
                if getattr(r, "pass_cuts", None) else []
            by = {}
            for _, take, cause in taken + taken_p:
                for cz in cause[take]:
                    by[str(cz)] = by.get(str(cz), 0) + 1
            n_take = int(sum(by.values()))
            gen = int(sum(int(np.asarray(m).sum()) for rc_ in (r.row_cuts, getattr(r, "pass_cuts", None)) if rc_
                          for _, m in rc_[2]))
            if rest:                          # the cuts the rest step meant to make: the pixels a kept sample passes
                gen = int(sum(int(m.sum()) for rc_ in (r.row_cuts, getattr(r, "pass_cuts", None)) if rc_
                              for m in SO_.rough_cover(rc_, np.asarray(r.setup.frame, float), want, travel=False)))
            row["setups"][str(k + 1)] = {
                "generated_cut_pixels": gen, "taken_out_pixels": n_take, "taken_out_by_cause": by,
                "floor_skipped_cm2": None if r.floor_skipped_mm2 is None else round(r.floor_skipped_mm2 / 100, 1),
                "skipped_cm2_by_cause": skipped_by_cause(r, old), "moves": len(r.moves), "ends": ends_of(r, k, rec)}
            taken_total += n_take
            if n_take:
                sd = float(c["rest_stepdown"]) if rest else float(opt.get("stepdown", c["stepdown"]))
                floors[k] = raise_floor(r, taken, sd, old)
                if taken_p:
                    floors[k] = raise_floor(r, taken_p, sd, floors[k], rows=1)
                if old is None or floors[k][0].z.shape != old[0].z.shape or \
                        bool(np.any(floors[k][0].z != old[0].z)):
                    rose = True
            if not rest and (gen == 0 or n_take == gen):
                empty.add(k)                  # nothing generated, or all of it taken out: the setup posts no cut
        row["clean"] = clean(rec, REST if rest else ROUGH) and only is None
        row["taken_out_pixels"] = taken_total
        row["floor_rose"] = rose
        summary["rounds"].append(row)
        (out_dir / "round_{:02d}.json".format(rnd)).write_text(json.dumps(row, indent=1))
        log("round {}: unreachable {}, left out {}, errors {}, taken out {} cut pixels{}".format(
            rnd, rec.get("unreachable"), rec.get("left_out"), rec.get("errors"), taken_total,
            " (clean)" if row["clean"] else ""))
        last_good = {"round": rnd, "station": str(cur), "record_file": str(rec_file), "clean": row["clean"]}
        if "expansion" in got:
            last_good["expansion"] = got["expansion"]
        last_rec, last_err = rec, got["errors"]
        if progress is not None:
            progress({"round": rnd, "unreachable": rec.get("unreachable"), "errors": rec.get("errors"),
                      "left_out": rec.get("left_out"), "seconds": got["seconds"], "taken_out": taken_total,
                      "clean": row["clean"]})
        sig = (rec.get("unreachable"), rec.get("errors"), rec.get("left_out"), rec.get("left_out_unknown"),
               rec.get("rest_cuts_sha") if rest else rec.get("cuts_sha"), taken_total)
        if row["clean"]:
            end_code = "CLOSURE_CLEAN"
        elif not taken_total or (not rose and not (empty and only is None)) or sig == prev_sig:
            end_code = "CLOSURE_NO_CHANGE"
        elif rnd >= budget["rounds"]:
            end_code = "CLOSURE_BUDGET"
        if end_code:
            break
        prev_sig = sig
        new = list(setups)
        for k, (fl, names, code) in floors.items():
            f = out_dir / "floors" / "setup_{:02d}_round_{:02d}.npz".format(k + 1, rnd + 1)
            fl.save(f, cause=code, cause_names=np.array(names or [""], dtype=np.str_))
            opt = dict(new[k][2]) if len(new[k]) > 2 else {}
            from lithocam.studio import statue_ops as SO
            opt["floor"] = SO.floor_text(str(f).replace("\\", "/"))
            new[k] = (new[k][0], new[k][1], tuple((o, opt[o]) for o in SO.SETUP_OPTIONS if o in opt))
        if empty and only is None:
            summary["removed_setups"] += [{"round": rnd, "setup": k + 1, "table_deg": setups[k][0],
                                           "tilt_deg": setups[k][1]} for k in sorted(empty)]
        if rest:
            d = rewrite_rest(json.loads(cur.read_text()), program_name, new)
        else:
            d = rewrite(json.loads(cur.read_text()), program_name, new, empty if only is None else set())
        if only is not None:
            only = {k - sum(1 for e in empty if e < k) for k in only}
        cur = out_dir / "round_{:02d}.lcs.json".format(rnd + 1)
        cur.write_text(json.dumps(d, indent=1))
        rnd += 1
    if RU is not None:
        rows = [r["reuse"] for r in summary["rounds"] if "reuse" in r]
        summary["reuse"] = {k: sum(r[k] for r in rows) for k in
                            ("pieces_reused", "pieces_replanned", "steps_reused", "steps_replanned",
                             "links_reused", "links_replanned", "stages_reused", "stages_recomputed",
                             "guard_checked")}
        summary["reuse"]["seconds_saved_estimate"] = round(sum(r["seconds_saved_estimate"] for r in rows), 1)
        summary["reuse"]["disabled"] = RU.disabled(out_dir / "reuse")
    summary["end_code"] = end_code
    summary["end"] = END_TEXT[end_code]
    summary["budget"] = budget
    summary["last_good"] = last_good
    cs = cause_summary(last_rec, last_err)
    summary["causes"], summary["cause_counts"] = cs["text"], cs["counts"]
    summary["final_station"] = str(cur) if end_code != "CLOSURE_CANCELLED" or last_good is None \
        else last_good["station"]
    (out_dir / "close.json").write_text(json.dumps(
        dict(summary, last_good=None if last_good is None else {k: v for k, v in last_good.items()
                                                                if k != "expansion"}), indent=1, default=str))
    return summary


# ------------------------------------------------------------------------------------------------ the chain
def chain_of(session, program_name: str):
    """(chain parameters, parsed setups, the chain) of the program's roughing steps, generated as the stone model
    generates it (studio.stock_guard.model_of)."""
    from lithocam.studio import catalog, statue_ops as SO, stock_guard as SG
    st = session.station
    steps = [s for s in session._prog(program_name).steps if s.kind == ROUGH]
    if not steps:
        raise SystemExit("program '{}' holds no {} step".format(program_name, ROUGH))
    spec = catalog.BY_ID.get(ROUGH)
    ps = [dict(catalog.default_params(spec), **s.params) for s in steps]
    c = {k: ps[0].get(k) for k in SG.CHAIN_KEYS}
    if any({k: p.get(k) for k in SG.CHAIN_KEYS} != c for p in ps[1:]):
        raise SystemExit("the roughing steps of '{}' are not one chain".format(program_name))
    part = session.part
    tris = np.asarray(part[0] if isinstance(part, (tuple, list)) else part, float).reshape(-1, 3, 3)
    setups = SO.parse_setups(c["setups"])
    ch = SO._rough_chain(tris, SG._tools_of(st)[str(c["tool"])], st.stock, setups, c["stepdown"], c["stepover"],
                         c["allowance"], c.get("cell") or 0.0, c["spindle"], c["table_radius"], c["table_height"],
                         c["clearance"], c.get("stock_cell") or 0.0, c["facing_deg"], c.get("blank") or "")
    return c, setups, ch


def rest_chain_of(session, program_name: str):
    """(parameters, rest setups, None) of the program's rest steps (statue_rest_rough). The parameters are those the
    steps share (they must agree) with "indexes", the setup indexes the steps cut, and the rest setups are the
    parse_setups tuples of the rest tool's own setups: the roughing chain's table and tilt, and the rest tool's own
    options (rest_setups: its floors). The roughing chain's setups are not returned or changed. The results of the
    rest setups exist only after a plan (statue_ops.REST_LAST), so the third item is None."""
    from lithocam.studio import catalog, statue_ops as SO
    steps = [s for s in session._prog(program_name).steps if s.kind == REST]
    if not steps:
        raise SystemExit("program '{}' holds no {} step".format(program_name, REST))
    spec = catalog.BY_ID.get(REST)
    ps = [dict(catalog.default_params(spec), **s.params) for s in steps]
    keys = ("setups", "rest_setups", "rest_stepdown", "rest_order", "rough_tool", "stepdown", "stepover", "allowance",
            "stock_cell", "facing_deg", "table_radius", "table_height", "blank", "spindle")
    c = {k: ps[0].get(k) for k in keys}
    if any({k: p.get(k) for k in keys} != c for p in ps[1:]):
        raise SystemExit("the rest steps of '{}' do not state one chain, one rest floors text and one rest "
                         "step-down".format(program_name))
    if not float(c["rest_stepdown"] or 0) > 0:
        raise SystemExit("the rest steps state no rest step-down (job data): the floors rise by it")
    su = SO.parse_setups(c["setups"])
    own = SO.rest_setups_of(c["rest_setups"], su)
    c["indexes"] = sorted({int(p.get("index", 0) or 0) for p in ps})
    return c, [(s[0], s[1], tuple((o, opt[o]) for o in SO.SETUP_OPTIONS if o in opt)) for s, opt in zip(su, own)], None


def not_posted(result, cuts: dict, rc=None, intended=None):
    """Per level of a setup's generated cut rows: (mask of the row pixels to take out, cause per such pixel).
    A pixel is taken out when no posted piece passes it, or when a "drop" run does (studio.statue_ops.rough_cover,
    plain cover). The cause is that of the nearest left-out sample of the level within two pixels, else "link" for
    a drop run, else that of the nearest left-out sample on the pixel's own row, else NO_CAUSE. `cuts`: the setup's entry of the roughing record ({} = nothing posted).
    `rc`: the rows to read (None: result.row_cuts; result.pass_cuts for the boundary passes, one pixel apart).
    `intended` (rest mode): the pieces of the cuts the step meant to make (statue_ops.rest_setup "intended"); only the
    generated pixels they pass are asked about: a pixel the rest step gave up itself (outside its target, beyond the
    long tool's reach) is not taken out, it was never to be cut."""
    from lithocam.studio import statue_ops as SO
    rc = result.row_cuts if rc is None else rc
    out = []
    if rc is None:
        return out
    g, rows, levels = rc[0], int(rc[1]), rc[2]
    R = np.asarray(result.setup.frame, float)
    posted = SO.rough_cover(rc, R, cuts.get("posted") or [], travel=False)
    drop = SO.rough_cover(rc, R, cuts.get("drop") or [], travel=False)
    meant = None if intended is None else SO.rough_cover(rc, R, intended, travel=False)
    left = [(np.asarray(a[:3], float) @ R.T, str(a[3]) or NO_CAUSE) for a in (cuts.get("left") or [])]
    for k, (z, m) in enumerate(levels):
        m = np.asarray(m, bool)
        take = m & (~posted[k] | drop[k])
        if meant is not None:
            take &= meant[k]
        cause = np.full(m.shape, "", dtype=object)
        if take.any():
            near = [(p, c) for p, c in left if abs(p[2] - z) <= 0.5]
            for i, r in zip(*np.nonzero(take)):
                x, y = g.lo[0] + i * g.cell, g.lo[1] + r * rows * g.cell
                best, why = 2.0 * g.cell, ""
                for p, c in near:
                    d = float(np.hypot(p[0] - x, p[1] - y))
                    if d <= best:
                        best, why = d, c
                if not why and not drop[k][i, r]:
                    # farther along the same row: a left-out sample ends a posted move, and the row pixels from
                    # the last posted point up to it are not passed either
                    best = np.inf
                    for p, c in near:
                        if abs(p[1] - y) <= 0.5 * g.cell and abs(p[0] - x) < best:
                            best, why = abs(p[0] - x), c
                cause[i, r] = why or ("link" if drop[k][i, r] else NO_CAUSE)
        out.append((float(z), take, cause))
    return out


def raise_floor(result, taken, stepdown: float, old, rows=None):
    """(statue.Floor, cause names, cause index per floor pixel) of a setup after the cuts `taken` (not_posted) are
    taken out: each raises its pixel to its level plus the setup's stepdown (the level above). `old`: the setup's
    floor so far with its cause arrays, or None. The floor keeps its lattice; one made here takes the grid's.
    `rows`: the lattice of `taken` (None: the setup's rows; 1: its boundary passes, statue.RoughResult.pass_cuts)."""
    from lithocam import statue as S
    g, rows = result.row_cuts[0], int(result.row_cuts[1] if rows is None else rows)
    if old is None:
        pad = 8                              # pixels around the grid, should the grid of a later round be larger
        shape = (g.shape[0] + 2 * pad, g.shape[1] + 2 * pad)
        fl = S.Floor(np.asarray(g.lo, float) - pad * g.cell, g.cell, np.full(shape, -np.inf))
        names, code = [], np.full(shape, -1, np.int32)
    else:
        fl, names, code = old
        fl = S.Floor(fl.lo.copy(), fl.cell, fl.z.copy())
        names, code = list(names), code.copy()
    for z, take, cause in taken:
        for i, r in zip(*np.nonzero(take)):
            p = np.array([g.lo[0] + i * g.cell, g.lo[1] + r * rows * g.cell])
            u = np.rint((p - fl.lo) / fl.cell).astype(int)
            if not (0 <= u[0] < fl.z.shape[0] and 0 <= u[1] < fl.z.shape[1]):
                raise SystemExit("a cut to take out lies outside its setup's floor lattice (the grid moved by more "
                                 "than the lattice holds): start again from a station without floors")
            new = float(z) + float(stepdown)
            if new > fl.z[u[0], u[1]]:
                fl.z[u[0], u[1]] = new
                c = str(cause[i, r])
                if c not in names:
                    names.append(c)
                code[u[0], u[1]] = names.index(c)
    return fl, names, code


def skipped_by_cause(result, floor_state) -> dict:
    """{cause: cm2} of the wanted, gouge-free tool positions on the rows that the setup's floor keeps the tip from
    in the chain as generated now (statue.RoughResult.floor_rows), each row pixel counted as one pixel along the
    row times the row spacing, by the cause that raised its floor pixel."""
    out: dict = {}
    if floor_state is None or not getattr(result, "floor_rows", None):
        return out
    fl, names, code = floor_state
    g, rows = result.row_cuts[0], int(result.row_cuts[1])
    a = g.cell * g.cell * rows / 100.0
    for _, m in result.floor_rows:
        for i, r in zip(*np.nonzero(m)):
            p = np.array([g.lo[0] + i * g.cell, g.lo[1] + r * rows * g.cell])
            u = np.clip(np.rint((p - fl.lo) / fl.cell).astype(int), 0, np.array(fl.z.shape) - 1)
            c = names[code[u[0], u[1]]] if code[u[0], u[1]] >= 0 else "beside a floored pixel"
            out[c] = out.get(c, 0.0) + a
    return {k: round(v, 1) for k, v in sorted(out.items())}


def plan_full(station_path: Path, program_name: str) -> dict:
    from lithocam.studio import api, statue_ops as SO
    s = api.Session.open(str(station_path))
    SO.REST_LAST.clear()
    t0 = time.time()
    ex = s.simulate(program_name, collisions=True).expansion
    return _got(ex, time.time() - t0)


def clean(rec, which: str = "all") -> bool:
    """The record is clean. `which`: ROUGH (the roughing steps: no sample unreachable, no error, nothing left out),
    REST (the rest steps: none of theirs unreachable or left out, and no error) or "all" (both; a record without a
    rest report has no rest to be clean about). A rest step's samples are in none of the roughing counts
    (studio.program: the roughing record's "rest_rough")."""
    if not rec:
        return False
    rr = rec.get("rest_rough") or {}
    rest_ok = not (rr.get("unreachable") or rr.get("left_out"))
    rough_ok = not (rec.get("unreachable") or rec.get("errors") or rec.get("left_out") or rec.get("left_out_unknown"))
    if which == REST:
        return bool(rr) and rest_ok and not rec.get("errors")
    return rough_ok if which == ROUGH else (rough_ok and rest_ok)


def rewrite(d: dict, program_name: str, setups, removed) -> dict:
    """The station with the chain's setups text replaced in every roughing step of the program, and the setups
    `removed` (indexes into the old chain) taken out with their setup step and their roughing step; a joint move
    right after a removed roughing step goes with it. The remaining steps keep their order and get their new index."""
    from lithocam.studio import statue_ops as SO
    d = copy.deepcopy(d)
    prog = next(p for p in d["programs"] if p["name"] == program_name)
    keep = [k for k in range(len(setups)) if k not in removed]
    new_of = {k: j for j, k in enumerate(keep)}
    text = SO.setups_text([setups[k] for k in keep])
    out, skip = [], 0
    steps = prog["steps"]
    for i, s in enumerate(steps):
        if skip:
            skip -= 1
            continue
        nxt = steps[i + 1] if i + 1 < len(steps) else None
        if s["kind"] == "setup" and nxt is not None and nxt["kind"] == ROUGH and \
                int(nxt["params"].get("index", 0)) in removed:
            skip = 2 if i + 2 < len(steps) and steps[i + 2]["kind"] == "movej" else 1
            continue
        if s["kind"] == ROUGH:
            k = int(s["params"].get("index", 0))
            if k in removed:
                continue
            s = dict(s, params=dict(s["params"], setups=text, index=new_of[k]))
        out.append(s)
    prog["steps"] = out
    return d


def rewrite_rest(d: dict, program_name: str, setups) -> dict:
    """The station with the rest setups text `setups` (rest_chain_of tuples, each with the rest tool's floor) in every
    rest step of the program. Nothing else changes: not the roughing chain's setups text, not a step."""
    from lithocam.studio import statue_ops as SO
    d = copy.deepcopy(d)
    prog = next(p for p in d["programs"] if p["name"] == program_name)
    text = SO.setups_text(list(setups))
    for s in prog["steps"]:
        if s["kind"] == REST:
            s["params"] = dict(s["params"], rest_setups=text)
    return d


def _floor_state(spec: str):
    from lithocam import statue as S
    from lithocam.studio import statue_ops as SO
    fl = SO.load_floor(spec)
    with np.load(S.expand_data_path(SO._floor_parts(spec)[0]), allow_pickle=False) as z:
        names = [str(x) for x in z["cause_names"]] if "cause_names" in z.files else []
        code = z["cause"].astype(np.int32) if "cause" in z.files else np.full(fl.z.shape, -1, np.int32)
    return fl, names, code


def with_plane(d: dict, program_name: str, plane: float, lift=None):
    """(the station with `plane=` (and `lift=`) in every setup of the program's roughing chain, the options taken
    out): a setup's `retract=` and `leadin=` go, as they would stand in place of the plane; a `lift=` goes when no
    lift is given. The plane and the lift are the caller's stated values (EXAMPLE), never a default."""
    from lithocam.studio import statue_ops as SO
    prog = next(p for p in d["programs"] if p["name"] == program_name)
    texts = {s["params"].get("setups") for s in prog["steps"] if s["kind"] == ROUGH}
    if len(texts) != 1 or None in texts:
        raise SystemExit("the roughing steps of '{}' do not state one setups text".format(program_name))
    out, dropped = [], []
    for k, su in enumerate(SO.parse_setups(texts.pop())):
        opt = dict(su[2]) if len(su) > 2 else {}
        for o in ("retract", "leadin") + (() if lift is not None else ("lift",)):
            if o in opt:
                dropped.append({"setup": k + 1, o: opt.pop(o)})
        opt["plane"] = float(plane)
        if lift is not None:
            opt["lift"] = float(lift)
        out.append((su[0], su[1], tuple((o, opt[o]) for o in SO.SETUP_OPTIONS if o in opt)))
    return rewrite(d, program_name, out, set()), dropped


def ends_of(result, k: int, rec: dict) -> dict:
    """The two ends of setup k (0-based) as generated (statue.RoughResult) and the record's trimmed rows of it."""
    def r3(v):
        return None if v is None else round(float(v), 3)
    out = {x: r3(getattr(result, x, None)) for x in ("leadin_mm", "leadin_min_mm", "retract_mm", "retract_clear_mm",
                                                     "plane_mm")}
    out["lifted_links"] = int(getattr(result, "lifted_links", 0) or 0)
    rows = ((rec.get("trimmed_moves") or {}).get("rows") or [])
    out["trimmed"] = [{x: t.get(x) for x in ("where", "samples", "not_reached", "along_tool_axis_mm") if x in t}
                      for t in rows if int(t.get("setup") or 0) == k + 1]
    return out


