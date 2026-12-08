# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Workspace path rules: everything under the workspace. Refused: '..', UNC and device paths, NUL, an absolute path
outside the workspace. Read-only inputs (meshes, tool libraries) may also come from allowlisted folders."""
from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Iterable, List, Optional


class PathRefused(ValueError):
    code = "PATH_REFUSED"


IS_WINDOWS = os.name == "nt"
_DRIVE = re.compile(r"^[A-Za-z]:")


def refuse_foreign(s: str, windows: Optional[bool] = None) -> None:
    """The form rules, the same on every operating system: a station file moves between machines, so a path is judged by
    how it is written, not by what the host's os.path would make of it. Refused: empty, NUL, '..' as a component (either
    slash), UNC and device forms (\\\\server, //server, \\\\?\\), drive-relative (C:foo), and a Windows drive path (C:\\x,
    C:/x) on a host that is not Windows, where it cannot name a file in the workspace. `windows` simulates the host."""
    win = IS_WINDOWS if windows is None else windows
    if not str(s).strip():
        raise PathRefused("empty path")
    if "\x00" in s:
        raise PathRefused("path has a NUL character")
    norm = s.replace("\\", "/")
    if norm.startswith("//"):
        raise PathRefused("UNC and device paths are refused: {!r}".format(s[:80]))
    if ".." in PurePosixPath(norm).parts or ".." in PureWindowsPath(s).parts:
        raise PathRefused("'..' is refused in paths: {!r}".format(s[:80]))
    if _DRIVE.match(s.strip()):
        if not re.match(r"^[A-Za-z]:[\\/]", s.strip()):
            raise PathRefused("drive-relative path refused: {!r}".format(s[:80]))
        if not win:
            raise PathRefused("a Windows drive path cannot name a file in the workspace on this system: {!r}".format(s[:80]))


def _inside(p: Path, root: Path) -> bool:
    try:
        p.relative_to(root)
        return True
    except ValueError:
        return False


class Workspace:
    def __init__(self, root, read_allow: Iterable = ()):
        r = Path(root)
        if not r.is_dir():
            raise PathRefused("workspace '{}' is not a folder".format(root))
        self.root = r.resolve()
        self.read_allow: List[Path] = [Path(a).resolve() for a in read_allow]

    def resolve(self, path, read_only: bool = False) -> Path:
        """The absolute path of `path` (relative paths are taken from the workspace). With read_only=True a path
        inside an allowlisted folder is also accepted. Raises PathRefused."""
        s = str(path)
        refuse_foreign(s)
        p = Path(s)
        full = (p if p.is_absolute() else self.root / p).resolve()     # resolve follows links: a link out is caught
        if _inside(full, self.root):
            return full
        if read_only and any(_inside(full, a) for a in self.read_allow):
            return full
        raise PathRefused("path is outside the workspace{}: {!r}".format(
            " and the read-only allowlist" if read_only else "", s[:80]))

    def rel(self, full) -> str:
        try:
            return str(Path(full).resolve().relative_to(self.root)).replace(os.sep, "/")
        except ValueError:
            return str(full)
