# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Link (or copy) the lithocam skills into an agent's skill folder. Works on Windows and Linux.

    python skills/tools/install_skills.py --target ~/.agents/skills          # links each skills/lithocam-* folder
    python skills/tools/install_skills.py --target ~/.agents/skills --copy   # copies instead of linking
    python skills/tools/install_skills.py --target DIR --dry-run

A link keeps the skill inside this repo, so the examples find lithocam (python/src) and a `git pull` updates them.
A copy needs lithocam importable (PYTHONPATH or an installed package). Existing entries are never overwritten.
On Windows a directory junction is used when a symbolic link is not allowed.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

SKILLS = Path(__file__).resolve().parents[1]


def link(src: Path, dst: Path) -> str:
    try:
        os.symlink(src, dst, target_is_directory=True)
        return "linked"
    except OSError:
        if sys.platform == "win32":
            subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)], check=True, capture_output=True)
            return "junction"
        raise


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="the agent's skill folder")
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    target = Path(os.path.expanduser(a.target))
    if not a.dry_run:
        target.mkdir(parents=True, exist_ok=True)
    for src in sorted(p for p in SKILLS.iterdir() if p.is_dir() and (p / "SKILL.md").is_file()):
        dst = target / src.name
        if dst.exists() or dst.is_symlink():
            print("skip (exists):", dst)
            continue
        if a.dry_run:
            print("would {}: {} -> {}".format("copy" if a.copy else "link", src.name, dst))
            continue
        if a.copy:
            shutil.copytree(src, dst)
            how = "copied"
        else:
            how = link(src, dst)
        print("{}: {} -> {}".format(how, src.name, dst))
    print("The condensed context for small models is {}; the recipes are {}.".format(
        SKILLS / "CONTEXT_SMALL.md", SKILLS / "RECIPES.md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
