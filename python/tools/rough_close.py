# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Close a statue roughing program on the cuts it posts (planner round 10, stage 2 row 2).

    python tools/rough_close.py STATION.lcs.json OUT_DIR [--program Rough] [--rounds 12] [--per-setup]
                                [--timeout 600] [--setups 1,9] [--plane MM [--lift MM]]

With --rest the loop closes the program's statue_rest_rough steps instead (studio.rough_closure, steps=REST): their
own floors (rest_setups) rise on the rest cuts the plan does not post; the roughing chain's setups and floors are not
touched.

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

--plane D (mm, an EXAMPLE value the caller states; nothing is written without it): before the first round every
setup gets `plane=D` (and `lift=L` with --lift L), the local retract plane of statue.rough_setup (O67(a)): its last
retract and its lead-in end where the tool stands D outside everything standing, sideways and above, instead of at
the setup's safe height. A `retract=` or `leadin=` the station states is taken out then (it would stand in place of
the plane; reported), so the generator sets both ends from the stock of the chain it plans, round by round, also
after a floor changes the first or last cut. The plane is not the link rule's clear height plus D: the stone guard
(studio.statue_ops.RoughStoneGuard) reads stone beside the tool as well as under it, and a retract of
retract_clear_mm + D can end beside a wall that the guard refuses (tests/test_rough_plane.py). Per round and setup the
round file reports the two ends (lengths, the link rule's least values, the lifted links) and the record's trimmed
rows of that setup: a lead-in or retract the robot does not reach stays left out, and the record stays not clean.

--per-setup plans every setup as its own program (home, tool, setup, roughing step, home), one process each, and
adds the records up: for a shared machine and for a look at one setup (--setups, 1-based). The moves between two
setups of the full program are then not planned: the full program is the last word.

Files in OUT_DIR: round_NN.lcs.json (the station of round N), floors/setup_KK_round_NN.npz, round_NN.json (the
record without the piece lists, what was taken out per setup and cause), round_NN.record.json (the roughing record
with its piece lists) and close.json (all rounds, the skipped area per cause from the last chain). Nothing is posted
and no check is changed.

The loop and its helpers live in lithocam.studio.rough_closure (close_loop, Session.plan_closed: the one-button
planning of the studio, which also stops when nothing changes between two rounds, at the job's round budget
Station.close_rounds and on a cancel token). This tool keeps its command line and the per-setup planning."""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

from lithocam.studio.rough_closure import (  # noqa: F401 - the helpers, as this tool had them
    NO_CAUSE, REST, ROUGH, chain_of, rest_chain_of, rewrite_rest, clean, close_loop, ends_of, not_posted, plan_full, raise_floor, rewrite,
    skipped_by_cause, with_plane, _floor_state)


# ------------------------------------------------------------------------------------------------ planning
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


def close(station: Path, out_dir: Path, program_name: str = "Rough", rounds: int = 12, per_setup: bool = False,
          timeout: float = 600.0, only=None, log=print, plane=None, lift=None, steps: str = ROUGH,
          reuse: bool = False, guard_every=None) -> dict:
    """rough_closure.close_loop with this tool's planning: the full program (plan_full) or, with per_setup, every
    setup in its own process (plan_per_setup)."""
    def plan(cur, program_name_, idxs, rdir):
        return plan_per_setup(cur, program_name_, idxs, rdir, timeout) if per_setup else plan_full(cur, program_name_)
    return close_loop(station, out_dir, program_name, rounds, plan=plan, only=only, log=log, plane=plane, lift=lift,
                      steps=steps, reuse=reuse, guard_every=guard_every)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--plan-one":                       # the child of --per-setup
        got = plan_full(Path(argv[1]), argv[2])
        got.pop("rest", None)                                  # objects, not data: the rest closure plans in-process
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
    ap.add_argument("--rest", action="store_true",
                    help="close the statue_rest_rough steps (their own floors, rest_setups) instead of the roughing "
                         "steps; the roughing chain is left as it stands (not with --per-setup, --plane)")
    ap.add_argument("--plane", type=float, default=None,
                    help="mm, EXAMPLE: the local retract plane written in every setup (plane=); none = not written")
    ap.add_argument("--lift", type=float, default=None,
                    help="mm, EXAMPLE: a link between runs longer than this lifts to the plane (lift=; needs --plane)")
    ap.add_argument("--reuse", action="store_true",
                    help="W4: keep planned pieces and roughing step plans in OUT_DIR/reuse and reuse them when every "
                         "input is the same; a sample is replanned fresh and compared (studio.reuse)")
    ap.add_argument("--guard-every", type=int, default=None,
                    help="with --reuse: one reused piece in N is planned fresh and compared (EXAMPLE default 8)")
    a = ap.parse_args(argv)
    only = {int(x) - 1 for x in a.setups.split(",") if x.strip()} or None
    if only is not None and not a.per_setup:
        ap.error("--setups needs --per-setup")
    if a.rest and (a.per_setup or a.plane is not None or a.lift is not None):
        ap.error("--rest is planned in this process, and writes no plane: not with --per-setup, --plane or --lift")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    s = close(Path(a.station), Path(a.out_dir), a.program, a.rounds, a.per_setup, a.timeout, only, plane=a.plane,
              lift=a.lift, steps=REST if a.rest else ROUGH, reuse=a.reuse, guard_every=a.guard_every)
    print(json.dumps({k: v for k, v in s.items() if k != "rounds"}, indent=1))
    return 0 if s.get("end") == "clean" else 1


if __name__ == "__main__":
    raise SystemExit(main())
