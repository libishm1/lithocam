# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Plug-in posts: controller dialects written by post files with the RobotPost interface.

    from lithocam.posts_compat import names, info, post_program
    r = post_program(records, "fanuc_r30ia")       # PostResult: files, main, warnings, readback
    print(r.text())

lithocam.post.write(records, "fanuc_r30ia") gives the main program text, post.write_files every file. The vendored
posts come from ros-industrial-attic/robodk_postprocessors (Apache-2.0, vendor/NOTICE). A post without a read-back
parser is "generated only": check its programs on the controller's simulator before use. docs/POSTPROCESSORS.md,
"Plug-in posts".
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from . import parsers, registry
from .adapter import PostResult, PostSandboxError, run_post
from .registry import (PostInfo, by_maker, for_generation, for_native, generation_of, names, post_for_generation)


def is_post(dialect: str) -> bool:
    return isinstance(dialect, str) and dialect in registry.discover()


def info(dialect: str) -> PostInfo:
    return registry.get(dialect)


def post_program(recs: Sequence, dialect: str, check: bool = True, **options) -> PostResult:
    """Post the records with a plug-in post. With `check` and a read-back parser, the program is read back and
    compared with the records (joints, poses, external axis); the result is in PostResult.readback ("PASS",
    "FAIL: ...", or "none" for a generated-only post)."""
    i = registry.get(dialect)
    recs = list(recs)
    if options.get("calibration") is not None and i.native == "urscript":   # the read-back compares calibrated joints
        from ..urcal import calibrated_records
        recs = calibrated_records(recs, options.pop("calibration"))
    r = run_post(i, recs, **options)
    r.readback = "none"
    if check and i.parser:
        ok, msg = parsers.roundtrip(list(recs), r, i.parser, base_frame=options.get("base_frame"),
                                    fk=options.get("fk"), pulses_per_deg=options.get("pulses_per_deg"))
        r.readback = "PASS" if ok else "FAIL: " + msg
        if not ok:
            r.warnings.append("read-back check failed: " + msg)
    return r


def write(recs: Sequence, dialect: str, **options) -> str:
    """Main program text."""
    return post_program(recs, dialect, **options).text()


def write_files(recs: Sequence, dialect: str, **options) -> List[str]:
    """Text of every saved file, main program first."""
    return post_program(recs, dialect, **options).texts()


def extension(dialect: str) -> str:
    e = registry.get(dialect).extension
    return "." + e if e else ".txt"


def joint_targets(text: str, dialect: str) -> List[List[float]]:
    """Joint targets (radians) read back from a plug-in post's program; [] when the post has no parser. Poses of
    Cartesian moves are not joints: use parsers.parse for every motion."""
    i = registry.get(dialect)
    if not i.parser:
        return []
    return [m["q"] for m in parsers.parse(text, i.parser) if m.get("q") is not None]


__all__ = ["PostInfo", "PostResult", "PostSandboxError", "by_maker", "extension", "for_generation", "for_native",
           "generation_of", "post_for_generation", "info", "is_post",
           "joint_targets", "names", "post_program", "write", "write_files"]
