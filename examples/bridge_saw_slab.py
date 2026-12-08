# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Slab workflow on the EXAMPLE 5-axis bridge saw: three rectangles, one L-shaped polygon and one sink cutout on one
slab are planned, posted and read back twice (docs/SLAB_WORKFLOW.md).

Every value of the job file examples/data/slab_job_example.json is an EXAMPLE or an assumption. The machine file is
the EXAMPLE placeholder: no real machine, blade, job or shop practice is matched. The cut order, the plunge and the
overcut are named heuristics (the reading found no public rule); a fabricator's review is pending. Simulation only.

Usage: python examples/bridge_saw_slab.py OUTDIR [JOB.json]
Writes OUTDIR/slab_plan.json (the plan), slab_plan_summary.txt (every cut, remainder, freed piece and warning),
slab_plan.png (the picture for the check by eye) and, when the plan holds, slab_plan_readback.txt (both read-backs)
and, only when both read-backs pass, slab_plan.nc (the program). Exit code 0 only when the plan holds and both
read-backs pass.
Needs numpy and manifold3d (the freed pieces: without it the plan is refused); PySide6 for the picture.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
from lithocam import slabplan  # noqa: E402
from lithocam.machine import Chain  # noqa: E402


def main(out_dir, job_path=None) -> int:
    """_main; any exception is a printed refusal and exit code 1, never raw (audit 2026-12-06 round 5)."""
    try:
        return _main(out_dir, job_path)
    except Exception as e:      # noqa: BLE001
        print("not posted: {}: {}".format(type(e).__name__, e))
        return 1


def _main(out_dir, job_path=None) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prog_file = out / "slab_plan.nc"
    if prog_file.exists():     # an older run's program is never left beside a refused plan or a failed read-back
        prog_file.unlink()
    job =slabplan.load_job(job_path or ROOT / "examples" / "data" / "slab_job_example.json")
    plan = slabplan.plan(job["layout"], job["blade"], job["rules"], Chain.load(job["machine"]), job["policy"])
    (out / "slab_plan.json").write_text(json.dumps(plan.to_dict(), indent=1), encoding="utf-8")
    lines = [plan.summary()]
    ok = plan.ok
    if plan.ok:
        posted = slabplan.post_checked(plan, job["machine"])
        saved = ""
        if posted.ok:          # only a program that read back twice is written; a failed one leaves no program file
            from lithocam.studio import program, progwrite      # the one program writer (round 4)
            try:
                progwrite.write_files([(prog_file, "\n".join(posted.texts))], "slab_plan")
            except program.PostRefused as e:
                saved = str(e)
        first, second = posted.first, posted.second
        report = ["read-back 1 (lithocam.post.compare_gcode): {}: {} of {} records, largest tip error {:.4f} mm, "
                  "{} rotary mismatches".format("PASS" if first.ok else "FAIL", first.matched, first.n,
                                                first.max_tip_err, first.rotary_mismatch)] + second.lines
        (out / "slab_plan_readback.txt").write_text("\n".join(report), encoding="utf-8")
        lines += ["program: {} lines in {} file(s)".format(sum(len(t.splitlines()) for t in posted.texts),
                                                           len(posted.texts)), report[0], second.lines[-1]]
        if not posted.ok:
            lines.append("not posted: a read-back failed, so no program file is written")
        if saved:
            lines.append(saved)
        ok = posted.ok and not saved
    else:
        lines.append("not posted: the plan is refused")
    try:
        lines.append("picture: {}".format(slabplan.picture(plan, out / "slab_plan.png")))
    except ImportError as e:
        lines.append("no picture: {}".format(e))
    lines.append("Green checks are not acceptance: the owner checks the picture and the program by eye.")
    text = "\n".join(lines)
    (out / "slab_plan_summary.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
