# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The privacy pass of a debug bundle: absolute local paths, user names and the host name out of every text.

Order: the known roots first (the run folder becomes ".", the source tree "<repo>", the home folder "<home>"), then
user and host names ("<user>", "<host>"), then any absolute path left (Windows drive, UNC, MSYS /c/..., POSIX home,
/tmp, /mnt, ...) becomes "<abs>/<its last name>". `leaks(text)` finds what would still identify the machine; the
bundle refuses to write while it finds any."""
from __future__ import annotations

import getpass
import os
import re
import socket
from pathlib import Path
from typing import Iterable, List, Optional

_ABS = re.compile(r"(?:(?<![\w<])[A-Za-z]:[\\/]|\\\\[\w.$-]+[\\/]|(?<![\w.<>])/(?:home|Users|mnt|tmp|var|opt|root|"
                  r"media|srv|[a-z])/)[^\s\"'|*?,;:()\[\]{}]*")


def user_names(extra: Iterable[str] = ()) -> List[str]:
    """The names that identify the person on this machine: the login, USERNAME/USER, the home folder's name and
    each of its words of 3 letters or more; longest first."""
    names = set()
    for v in [os.environ.get("USERNAME"), os.environ.get("USER"), Path.home().name] + list(extra):
        if v:
            names.add(v)
    try:
        names.add(getpass.getuser())
    except Exception:  # noqa: BLE001 - no login name on this platform
        pass
    for n in list(names):
        names.update(w for w in re.split(r"[\s._-]+", n) if len(w) >= 3)
    return sorted((n for n in names if len(n) >= 3), key=len, reverse=True)


def _forms(p: str) -> List[str]:
    """A path as Windows, forward-slash and MSYS (/d/...) text."""
    p = str(p).rstrip("\\/")
    if not p:
        return []
    out = {p, p.replace("\\", "/"), p.replace("/", "\\")}
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if m:
        rest = m.group(2).replace("\\", "/")
        out.add("/{}/{}".format(m.group(1).lower(), rest))
        out.add("/{}/{}".format(m.group(1).upper(), rest))
    return sorted(out, key=len, reverse=True)


class Redactor:
    def __init__(self, run_dir: Optional[str] = None, repo: Optional[str] = None, users: Iterable[str] = (),
                 extra_roots: Iterable[str] = ()):
        self.roots = []                                   # (text form, replacement), longest first
        for p, rep in ([(run_dir, ".")] if run_dir else []) + ([(repo, "<repo>")] if repo else []) + \
                [(str(Path.home()), "<home>")] + [(r, "<abs>") for r in extra_roots]:
            for f in _forms(str(Path(p).resolve()) if p else ""):
                self.roots.append((f, rep))
            for f in _forms(str(p) if p else ""):
                self.roots.append((f, rep))
        self.roots.sort(key=lambda t: len(t[0]), reverse=True)
        self.users = user_names(users)
        try:
            h = socket.gethostname()
        except OSError:
            h = ""
        self.hosts = [h] if len(h) >= 3 else []

    def text(self, s: str) -> str:
        for f, rep in self.roots:
            s = re.sub(re.escape(f), lambda _m: rep, s, flags=re.I)
        for u in self.users:
            s = re.sub(r"(?<![A-Za-z0-9])" + re.escape(u) + r"(?![A-Za-z0-9])", "<user>", s, flags=re.I)
        for h in self.hosts:
            s = re.sub(re.escape(h), "<host>", s, flags=re.I)
        return _ABS.sub(lambda m: "<abs>/" + re.split(r"[\\/]", m.group(0).rstrip("\\/"))[-1], s)

    def obj(self, o):
        """A JSON value with every string redacted (keys too)."""
        if isinstance(o, str):
            return self.text(o)
        if isinstance(o, dict):
            return {self.text(str(k)): self.obj(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [self.obj(v) for v in o]
        return o

    def leaks(self, s: str) -> List[str]:
        """What in `s` still names a local path, the user or the host."""
        out = [m.group(0) for m in _ABS.finditer(s)]
        for u in self.users + self.hosts:
            if re.search(r"(?<![A-Za-z0-9])" + re.escape(u) + r"(?![A-Za-z0-9])", s, flags=re.I):
                out.append("<name of length {}>".format(len(u)))
        return out
