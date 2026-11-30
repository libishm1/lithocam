# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Close a statue roughing program on the cuts it posts (planner round 10, stage 2 row 2).

    python tools/rough_close.py STATION.lcs.json OUT_DIR [--program Rough] [--rounds 12] [--per-setup]
                                [--timeout 600] [--setups 1,9]

Run from python/ (src on the path), with the core as for the studio (LITHOCAM_CORE).

A roughing program that leaves cuts out cannot stand for the stone it removes: the finishing steps after it are
refused by the roughing-record rule (studio.stock_guard.rough_refusal), which this tool does not touch. The loop:

1. Plan the program with collision checks. Its roughing record lists, per setup, the cuts the plan posts by position
   ("posted"), its left-out cut samples with their causes ("left") and the posted runs that hang on a move that is
   not posted, e.g. a refused link ("drop") (studio.statue_ops.rough_cut_report).
2. Per setup, every generated cut pixel that no posted piece passes, and every pixel of a "drop" run, raises the
   setup's floor at that pixel to the level above (statue.Floor: the tool tip never goes under it). The floor is
   written as a new file and named in the setups text by file and sha256, so the chain's identity carries it.
3. The chain is generated again. The stone of a cut that is taken out STAYS in the stock model: a later setup may
   reach it, and the stone model never credits it. A floor only rises, so the cuts a setup is asked for only
   shrink, and the loop ends: a clean record (0 samples unreachable, 0 errors, 0 left out), no cut to take out
   (reported: the record is then not clean for another reason), or --rounds.

A setup left with no cut is taken out of the chain with its steps (reported), because a roughing step that posts
no cut counts as left out.

--per-setup plans every setup as its own program (home, tool, setup, roughing step, home), one process each, and
adds the records up: for a shared machine and for a look at one setup (--setups, 1-based). The moves between two
setups of the full program are then not planned: the full program is the last word.

Files in OUT_DIR: round_NN.lcs.json (the station of round N), floors/setup_KK_round_NN.npz, round_NN.json (the
record without the piece lists, what was taken out per setup and cause), round_NN.record.json (the roughing record
with its piece lists) and close.json (all rounds, the skipped area per cause from the last chain). Nothing is posted
and no check is changed."""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROUGH = "statue_rough"
NO_CAUSE = "not posted (no cause recorded)"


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


# ------------------------------------------------------------------------------------------------ what to take out
def not_posted(result, cuts: dict):
    """Per level of a setup's generated cut rows: (mask of the row pixels to take out, cause per such pixel).
    A pixel is taken out when no posted piece passes it, or when a "drop" run does (studio.statue_ops.rough_cover,
    plain cover). The cause is that of the nearest left-out sample of the level within two pixels, else "link" for
    a drop run, else that of the nearest left-out sample on the pixel's own row, else NO_CAUSE. `cuts`: the setup's entry of the roughing record ({} = nothing posted)."""
    from lithocam.studio import statue_ops as SO
    rc = result.row_cuts
    out = []
    if rc is None:
        return out
    g, rows, levels = rc[0], int(rc[1]), rc[2]
    R = np.asarray(result.setup.frame, float)
    posted = SO.rough_cover(rc, R, cuts.get("posted") or [], travel=False)
    drop = SO.rough_cover(rc, R, cuts.get("drop") or [], travel=False)
    left = [(np.asarray(a[:3], float) @ R.T, str(a[3]) or NO_CAUSE) for a in (cuts.get("left") or [])]
    for k, (z, m) in enumerate(levels):
        m = np.asarray(m, bool)
        take = m & (~posted[k] | drop[k])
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


def raise_floor(result, taken, stepdown: float, old):
    """(statue.Floor, cause names, cause index per floor pixel) of a setup after the cuts `taken` (not_posted) are
    taken out: each raises its pixel to its level plus the setup's stepdown (the level above). `old`: the setup's
    floor so far with its cause arrays, or None. The floor keeps its lattice; one made here takes the grid's."""
    from lithocam import statue as S
    g, rows = result.row_cuts[0], int(result.row_cuts[1])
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


# ------------------------------------------------------------------------------------------------ planning
def plan_full(station_path: Path, program_name: str) -> dict:
    from lithocam.studio import api
    s = api.Session.open(str(station_path))
    t0 = time.time()
    ex = s.simulate(program_name, collisions=True).expansion
    return {"record": ex.rough_record, "errors": [str(e) for e in ex.errors], "seconds": round(time.time() - t0, 1),
            "not_ok": int(sum(int((~np.asarray(g.ok, bool)).sum()) for g in ex.segments)),
            "cut_posted": int(sum(int((np.asarray(g.feed, bool) & np.asarray(g.ok, bool)).sum())
                                  for g in ex.segments))}


def one_setup_station(d: dict, program_name: str, index: int) -> dict:
    """The station with `program_name` cut down to one roughing setup: the program's first joint move (home), its
    first tool change, the setup step before the roughing step of `index`, that step, and home again."""
    d = copy.deepcopy(d)
    prog = next(p for p in d["programs"] if p["name"] == program_name)
    steps = prog["steps"]
    k = next(i for i, s in enumerate(steps) if s["kind"] == ROUGH and int(s["params"].get("index", 0)) == index)
    if steps[k - 1]["kind"] != "setup":
        raise SystemExit("the roughing step of setup {} has no setup step before it".format(index + 1))
    home = next(s for s in steps if s["kind"] == "movej")
    tool = next(s for s in steps if s["kind"] == "set_tool")
    d["programs"] = [{"name": program_name, "steps": [home, tool, steps[k - 1], steps[k], copy.deepcopy(home)]}]
    return d


def plan_per_setup(station_path: Path, program_name: str, indexes, out_dir: Path, timeout: float) -> dict:
    """Every setup of `indexes` planned alone, one process each (resumed from its file when it is there); the
    records added up."""
    d = json.loads(station_path.read_text())
    tot = {"record": None, "errors": [], "seconds": 0.0, "not_ok": 0, "cut_posted": 0, "per_setup": {}}
    for k in indexes:
        f = out_dir / "setup_{:02d}.json".format(k + 1)
        if not f.is_file():
            sf = out_dir / "setup_{:02d}.lcs.json".format(k + 1)
            sf.write_text(json.dumps(one_setup_station(d, program_name, k)))
            cmd = [sys.executable, str(Path(__file__).resolve()), "--plan-one", str(sf), program_name, str(f)]
            try:
                subprocess.run(cmd, timeout=timeout, check=False, stdout=subprocess.DEVNULL,
                               stderr=open(str(f) + ".err", "w"))
            except subprocess.TimeoutExpired:
                pass
        if not f.is_file():
            raise SystemExit("setup {}: no plan within {:.0f} s (see {}.err); run it again or raise --timeout".format(
                k + 1, timeout, f))
        one = json.loads(f.read_text())
        rec = one["record"] or {}
        tot["per_setup"][str(k + 1)] = {x: one.get(x) for x in ("seconds", "not_ok", "cut_posted")}
        tot["per_setup"][str(k + 1)].update(unreachable=rec.get("unreachable"), left_out=rec.get("left_out"),
                                            errors=one["errors"][:4])
        tot["errors"] += ["setup {}: {}".format(k + 1, e) for e in one["errors"]]
        for x in ("seconds", "not_ok", "cut_posted"):
            tot[x] += one[x]
        if tot["record"] is None:
            tot["record"] = dict(rec, cuts=dict(rec.get("cuts") or {}))
        else:
            r0 = tot["record"]
            for x in ("unreachable", "errors", "left_out"):
                r0[x] = int(r0.get(x) or 0) + int(rec.get(x) or 0)
            r0["left_out_unknown"] = bool(r0.get("left_out_unknown")) or bool(rec.get("left_out_unknown"))
            r0["cuts"].update(rec.get("cuts") or {})
            if "left_out_cuts" in rec or "left_out_cuts" in r0:        # the report's two numbers add up too
                r0["left_out_cuts"] = int(r0.get("left_out_cuts") or 0) + int(rec.get("left_out_cuts") or 0)
            if rec.get("trimmed_moves"):
                t0 = r0.get("trimmed_moves") or {"samples": 0, "counted_in_left_out": True, "rows": []}
                r0["trimmed_moves"] = {"samples": int(t0["samples"]) + int(rec["trimmed_moves"]["samples"]),
                                       "counted_in_left_out": True,
                                       "rows": list(t0["rows"]) + list(rec["trimmed_moves"]["rows"])}
    if tot["record"] is not None:           # the hash of the added-up lists, as studio.stock_guard.record_rough makes it
        import hashlib
        tot["record"]["cuts_sha"] = hashlib.sha1(json.dumps(tot["record"]["cuts"], sort_keys=True,
                                                            default=str).encode()).hexdigest()
    return tot


def clean(rec) -> bool:
    return bool(rec) and not (rec.get("unreachable") or rec.get("errors") or rec.get("left_out") or
                              rec.get("left_out_unknown"))


# ------------------------------------------------------------------------------------------------ the station text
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


def _floor_state(spec: str):
    from lithocam import statue as S
    from lithocam.studio import statue_ops as SO
    fl = SO.load_floor(spec)
    with np.load(S.expand_data_path(SO._floor_parts(spec)[0]), allow_pickle=False) as z:
        names = [str(x) for x in z["cause_names"]] if "cause_names" in z.files else []
        code = z["cause"].astype(np.int32) if "cause" in z.files else np.full(fl.z.shape, -1, np.int32)
    return fl, names, code


def close(station: Path, out_dir: Path, program_name: str = "Rough", rounds: int = 12, per_setup: bool = False,
          timeout: float = 600.0, only=None, log=print) -> dict:
    from lithocam.studio import api, statue_ops as SO
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "floors").mkdir(exist_ok=True)
    d = json.loads(Path(station).read_text())
    for key in ("part_path", "ruled_path", "tool_library", "cell_io", "end_effector"):
        # the copies live in OUT_DIR: the paths a station file gives relative to itself (program.Station.load)
        v = d.get(key)
        if v and v != "default" and "${LITHOCAM_DATA}" not in v and not Path(v).is_absolute():
            d[key] = str((Path(station).parent / v).resolve())
    summary = {"station": str(station), "program": program_name, "rounds": [], "removed_setups": []}
    cur = out_dir / "round_00.lcs.json"
    cur.write_text(json.dumps(d, indent=1))
    for rnd in range(rounds + 1):
        s = api.Session.open(str(cur))
        c, setups, ch = chain_of(s, program_name)
        n = len(setups)
        idxs = [k for k in range(n) if only is None or k in only]
        rdir = out_dir / "round_{:02d}".format(rnd)
        rdir.mkdir(exist_ok=True)
        got = plan_per_setup(cur, program_name, idxs, rdir, timeout) if per_setup else plan_full(cur, program_name)
        rec = got["record"] or {}
        if "cuts" not in rec or any(str(k) not in rec["cuts"] for k in idxs):
            raise SystemExit("the roughing record holds no list of posted cuts for every setup: nothing is taken "
                             "out on a record that does not say what was posted")
        cuts = rec["cuts"]
        (out_dir / "round_{:02d}.record.json".format(rnd)).write_text(json.dumps(rec))     # with the piece lists
        row = {"round": rnd, "station": str(cur), "unreachable": rec.get("unreachable"), "errors": rec.get("errors"),
               "left_out": rec.get("left_out"), "left_out_unknown": rec.get("left_out_unknown"),
               "error_texts": got["errors"][:20], "samples_not_ok": got["not_ok"],
               "cut_samples_posted": got["cut_posted"], "seconds": got["seconds"], "setups": {},
               "per_setup": got.get("per_setup")}
        floors, taken_total, empty = {}, 0, set()
        for k in idxs:
            r = ch["results"][k]
            opt = dict(setups[k][2]) if len(setups[k]) > 2 else {}
            old = _floor_state(opt["floor"]) if "floor" in opt else None
            taken = not_posted(r, cuts.get(str(k)) or {})
            by = {}
            for _, take, cause in taken:
                for cz in cause[take]:
                    by[str(cz)] = by.get(str(cz), 0) + 1
            n_take = int(sum(by.values()))
            gen = int(sum(int(np.asarray(m).sum()) for _, m in (r.row_cuts[2] if r.row_cuts else [])))
            row["setups"][str(k + 1)] = {
                "generated_cut_pixels": gen, "taken_out_pixels": n_take, "taken_out_by_cause": by,
                "floor_skipped_cm2": None if r.floor_skipped_mm2 is None else round(r.floor_skipped_mm2 / 100, 1),
                "skipped_cm2_by_cause": skipped_by_cause(r, old), "moves": len(r.moves)}
            taken_total += n_take
            if n_take:
                floors[k] = raise_floor(r, taken, float(opt.get("stepdown", c["stepdown"])), old)
            if gen == 0 or n_take == gen:
                empty.add(k)                  # nothing generated, or all of it taken out: the setup posts no cut
        row["clean"] = clean(rec) and only is None
        row["taken_out_pixels"] = taken_total
        summary["rounds"].append(row)
        (out_dir / "round_{:02d}.json".format(rnd)).write_text(json.dumps(row, indent=1))
        log("round {}: unreachable {}, left out {}, errors {}, taken out {} cut pixels{}".format(
            rnd, rec.get("unreachable"), rec.get("left_out"), rec.get("errors"), taken_total,
            " (clean)" if row["clean"] else ""))
        if row["clean"] or not taken_total or rnd == rounds:
            summary["end"] = "clean" if row["clean"] else "nothing to take out, record not clean" \
                if not taken_total else "round limit"
            break
        new = list(setups)
        for k, (fl, names, code) in floors.items():
            f = out_dir / "floors" / "setup_{:02d}_round_{:02d}.npz".format(k + 1, rnd + 1)
            fl.save(f, cause=code, cause_names=np.array(names or [""], dtype=np.str_))
            opt = dict(new[k][2]) if len(new[k]) > 2 else {}
            opt["floor"] = SO.floor_text(str(f).replace("\\", "/"))
            new[k] = (new[k][0], new[k][1], tuple((o, opt[o]) for o in SO.SETUP_OPTIONS if o in opt))
        if empty and only is None:
            summary["removed_setups"] += [{"round": rnd, "setup": k + 1, "table_deg": setups[k][0],
                                           "tilt_deg": setups[k][1]} for k in sorted(empty)]
        d = rewrite(json.loads(cur.read_text()), program_name, new, empty if only is None else set())
        if only is not None:
            only = {k - sum(1 for e in empty if e < k) for k in only}
        cur = out_dir / "round_{:02d}.lcs.json".format(rnd + 1)
        cur.write_text(json.dumps(d, indent=1))
    summary["final_station"] = str(cur)
    (out_dir / "close.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--plan-one":                       # the child of --per-setup
        got = plan_full(Path(argv[1]), argv[2])
        Path(argv[3]).write_text(json.dumps(got))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("station")
    ap.add_argument("out_dir")
    ap.add_argument("--program", default="Rough")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--per-setup", action="store_true")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--setups", default="", help="1-based setup numbers to look at (with --per-setup)")
    a = ap.parse_args(argv)
    only = {int(x) - 1 for x in a.setups.split(",") if x.strip()} or None
    if only is not None and not a.per_setup:
        ap.error("--setups needs --per-setup")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    s = close(Path(a.station), Path(a.out_dir), a.program, a.rounds, a.per_setup, a.timeout, only)
    print(json.dumps({k: v for k, v in s.items() if k != "rounds"}, indent=1))
    return 0 if s.get("end") == "clean" else 1


if __name__ == "__main__":
    raise SystemExit(main())
