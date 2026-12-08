# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The one writer of posted program files (audit 2026-12-05 round 4).

Every program lithocam saves (Session.post, the Studio's Post, the dry run package, the simulation-only export,
printing.render.save_run) goes through `write_files`:

  1. every file of the post is written into a fresh folder the writer owns, beside the target files;
  2. each file is read back and must equal the bytes of the program that passed its read-back (and `check`);
  3. only then are the files moved into place by rename, all or none: an older file at a target is moved aside
     first (a locked file refuses here), and any failure puts every older file back;
  4. the writer's folder is removed in every case.

A paged program (studio.pagebundle) goes through `write_folder`: the same steps, with the whole program folder
staged, read back from disk by the bundle check, and moved into place by one rename.

A read-only or locked target, a full disk, a missing folder or any other error is a refusal (program.PostRefused) with
the reason and the note on the older program left at the path (program.older_program_note). No file is left half
written and no other exception escapes.
"""
from __future__ import annotations

import os
import re
import shutil
import stat
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from .program import PostRefused, older_program_note

Data = Union[str, bytes, bytearray]


def file_bytes(data: Data) -> bytes:
    """The bytes a program file holds, exactly: bytes as given; text as UTF-8 with its own line ends. No newline
    translation (audit 2026-12-06 round 5: CRLF text became \\r\\r\\n on Windows). The writer of each dialect gives
    its line ends (post.py); byte_check reads them back."""
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    return str(data).encode("utf-8")


# Encoding and line ends a controller needs, by file extension (round 7, decision 1). Identifiers must be ASCII in
# every dialect and comments are written in ASCII (post.ascii_text), so every byte is ASCII. Line ends:
#   URScript  LF only (orchestrator decision; no UR document found that states it)
#   G-code    LF or CR LF, one kind per file (LinuxCNC G-code overview, section 2.4 "End of Line Marker": "any
#             combination of carriage return or line feed", linuxcnc.org/docs/html/gcode/overview.html)
#   KRL       unknown: no public KUKA document found; LF or CR LF, one kind per file
#   RAPID     unknown: no public ABB document found (RAPID strings are ISO 8859-1, 3HAC050947-001); one kind per file
# A bare CR and a doubled CR (\r\r\n) are refused in every dialect. The files of a plug-in post (an extension of a
# registered post, posts_compat.registry, that is not above) follow the same rule with LF or CR LF (round 8: Main.LS
# of fanuc_r30ia was saved as raw UTF-8); the gzip .urp of Universal_Robots_URP is not text. Other extensions are not
# checked (unknown).
#   FANUC TP  LF only: lithocam's writer writes LF and its read-back (post_fanuc.parse) refuses a CR (.LS, any case)
# Control bytes other than tab and the line ends are refused in every kind (post.check_text_bytes).
BYTE_RULES = {".script": ("URScript", ("\n",)),
              ".nc": ("G-code", ("\n", "\r\n")), ".ngc": ("G-code", ("\n", "\r\n")),
              ".tap": ("G-code", ("\n", "\r\n")), ".gcode": ("G-code", ("\n", "\r\n")),
              ".src": ("KRL", ("\n", "\r\n")), ".dat": ("KRL", ("\n", "\r\n")), ".sub": ("KRL", ("\n", "\r\n")),
              ".mod": ("RAPID", ("\n", "\r\n")), ".sys": ("RAPID", ("\n", "\r\n")),
              ".ls": ("FANUC TP", ("\n",))}
PLUGIN_RULE = ("a plug-in post", ("\n", "\r\n"))
NOT_TEXT = {".urp"}


def _plugin_extensions() -> set:
    try:
        from ..posts_compat import registry
        return {"." + i.extension.lower() for i in registry.discover().values() if i.extension}
    except Exception:       # noqa: BLE001 - no registry: no plug-in extension is known, the table above still holds
        return set()


def _plugin_kind(path, own_ext: str = ""):
    """The kind of a plug-in post's file (posts_compat.adapter.file_kind: the vendored posts' files, a registered
    post's extension), or None. Round 9: the Staubli, Nachi and OTC files (no PROG_EXT) were not checked."""
    ext = os.path.splitext(os.fspath(path))[1].lower()
    try:
        from ..posts_compat import adapter
        if not own_ext and ext[1:] and ext in _plugin_extensions():
            own_ext = ext[1:]
        return adapter.file_kind(path, own_ext)
    except Exception:       # noqa: BLE001 - no plug-in package: no plug-in kind is known, BYTE_RULES still holds
        return None


def byte_rule(path):
    """(dialect, line ends) for the file at `path` when it is text, or None (not text, or not checked: byte_check)."""
    ext = os.path.splitext(os.fspath(path))[1].lower()
    if ext in BYTE_RULES:
        return BYTE_RULES[ext]
    if ext and _plugin_kind(path) in ("text", "xml"):
        return PLUGIN_RULE
    return None


def byte_check(path, data: bytes, plugin: str = "") -> str:
    """"" when the bytes of `path` suit its controller (BYTE_RULES by extension) or, for a plug-in post's file, its
    kind (text, XML or gzip: posts_compat.adapter.check_file), else the reason. `plugin`: the plug-in post that wrote
    the file; its files of an unknown extension refuse (round 9), other writers' unknown files are not checked."""
    from ..post import check_text_bytes
    name = os.path.basename(os.fspath(path))
    ext = os.path.splitext(name)[1].lower()
    # a plug-in post's own file (fanuc_r30ia writes its .LS with CR LF) follows the plug-in rule; the native FANUC TP
    # writer's LF-only rule (.ls in BYTE_RULES) is for lithocam's own files (merge of fanuc-fix2 with plug-in posts)
    if ext in BYTE_RULES and not (plugin and ext == ".ls"):
        rule = BYTE_RULES[ext]
        return check_text_bytes(name, data, rule[0], rule[1])
    if plugin or _plugin_kind(path) is not None:
        from ..posts_compat import adapter
        own = ext[1:] if ext[1:] and ext in _plugin_extensions() else ""
        return adapter.check_file(path, data, plugin, own)
    return ""


def _put(path: Path, data: bytes) -> None:
    """Write one new file of the writer's folder (a full disk raises OSError ENOSPC here)."""
    with open(path, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _get(path: Path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _make_writable(root: Path) -> None:
    """Make a folder tree removable: a folder gets read, write and search (0o700), a file read and write. A folder
    must keep its search bit: with 0o600 a normal user on Linux cannot enter it, list it or remove what is inside (root
    can, which hid this in every run as root). Top-down: each folder is opened up before it is listed."""
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            os.chmod(d, stat.S_IRWXU)
        except OSError:
            continue
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            try:
                if e.is_dir(follow_symlinks=False):
                    stack.append(Path(e.path))
                else:
                    os.chmod(e.path, stat.S_IWRITE | stat.S_IREAD)
            except OSError:
                pass


def _remove(folder: Optional[Path]) -> bool:
    """Remove the writer's folder (read-only files too, retried while Windows holds a handle). True when gone."""
    if folder is None:
        return True
    for k in range(5):
        if not os.path.lexists(folder):
            return True
        _make_writable(folder)
        shutil.rmtree(folder, ignore_errors=True)
        if not os.path.lexists(folder):
            return True
        time.sleep(0.05 * (k + 1))
    return False


def write_files(entries: Sequence[Tuple[object, Data]], name: str = "",
                check: Optional[Callable[[List[bytes]], str]] = None, plugin: str = "") -> List[str]:
    """Write the files of one post, all or none. `entries`: (target path, text or bytes), the main program first.
    `name`: the program name (older_program_note). `check`: a read-back of the written bytes (one per entry) that
    returns "" on PASS, else the reason. `plugin`: the plug-in post that made the files (byte_check: a file of an
    unknown kind refuses). After the final move every file is read again at its place and must hold the bytes that
    passed (round 9, TOCTOU); else the move is undone. Returns the written paths. Raises PostRefused on any failure."""
    entries = list(entries)
    main = entries[0][0] if entries else None
    try:
        return _write(entries, check, plugin)
    except PostRefused as e:
        reason = str(e)
    except Exception as e:          # noqa: BLE001 - every error of a write is a refusal with its reason
        reason = "{}: {}".format(type(e).__name__, e)
    try:
        note = older_program_note(main, name) if main is not None else ""
    except Exception:               # noqa: BLE001 - the note is a courtesy; the refusal stands without it
        note = ""
    raise PostRefused("not posted: the program could not be saved ({}). {}".format(
        reason, note or "Nothing was written.")) from None


def _write(entries, check, plugin: str = "") -> List[str]:
    if not entries:
        raise PostRefused("no file to write")
    items = [(os.path.abspath(os.fspath(t)), file_bytes(d)) for t, d in entries]
    targets = [t for t, _ in items]
    keys = [os.path.normcase(t) for t in targets]
    if len(set(keys)) != len(keys):
        raise PostRefused("two files of the program have the same name")
    base = Path(os.path.commonpath([os.path.dirname(t) for t in targets]))
    if not base.is_dir():
        raise PostRefused("the folder {} does not exist".format(base))
    for t in targets:
        if os.path.isdir(t):
            raise PostRefused("{} is a folder".format(t))
        if os.path.lexists(t) and not os.access(t, os.W_OK):
            raise PostRefused("{} is read-only".format(t))
    tmp: Optional[Path] = None
    staged: List[Path] = []
    aside: List[Tuple[Path, str]] = []
    placed: List[str] = []
    made: List[str] = []
    try:
        tmp = Path(tempfile.mkdtemp(prefix=".lithocam_write_", dir=str(base)))
        for k, (_t, data) in enumerate(items):
            staged.append(tmp / "new{}".format(k))
            _put(staged[-1], data)
        back = [_get(s) for s in staged]
        for (t, data), got in zip(items, back):
            if got != data:
                raise PostRefused("{} reads back different from the program ({} of {} bytes)".format(
                    t, len(got), len(data)))
        why = "; ".join(w for w in (byte_check(t, got, plugin) for t, got in zip(targets, back)) if w)
        if why:
            raise PostRefused("read-back FAIL: {}".format(why))
        why = check(back) if check is not None else ""
        if why:
            raise PostRefused("read-back FAIL: {}".format(why))
        for k, t in enumerate(targets):
            d = os.path.dirname(t)
            if not os.path.isdir(d):            # a plug-in post's file in a subfolder of the main file's folder
                new = []                        # every level made here, outermost first (_undo removes them all)
                up = d
                while not os.path.isdir(up):
                    new.insert(0, up)
                    up = os.path.dirname(up)
                os.makedirs(d)
                made.extend(new)
            if os.path.lexists(t):              # an older file goes aside first: a locked file refuses here
                old = tmp / "old{}".format(k)
                os.replace(t, old)
                aside.append((old, t))
        for s, t in zip(staged, targets):
            os.replace(s, t)
            placed.append(t)
        _same_at_place([(t, data) for t, data in items])
    except BaseException:
        kept = _undo(placed, aside, made)
        if kept:            # an older file could not be put back: it stays in the writer's folder, named
            raise PostRefused("the older files {} could not be put back; they are in {}".format(
                ", ".join(kept), tmp)) from None
        _remove(tmp)
        raise
    _remove(tmp)
    return [str(Path(os.fspath(t))) for t, _ in entries]


def write_folder(folder, entries: Sequence[Tuple[str, Data]], name: str = "",
                 check: Optional[Callable[[Dict[str, bytes]], str]] = None,
                 keep_suffixes: Sequence[str] = (), subdirs: bool = False) -> List[str]:
    """Write a program bundle (studio.pagebundle) as one folder, all or none. `entries`: (file name, text or bytes),
    plain names inside `folder` (with `subdirs`, relative paths a/b.pgx below it: a plug-in post's project folders,
    SIMULATION ONLY folder mode). The files are written into a fresh folder of the writer beside `folder`, read back
    byte for byte and by byte_check, then `check` gets every file read back from disk ({name: bytes}) and returns ""
    on PASS, else the reason. Only then the folder is moved into place by one rename. An older folder at the path is
    moved aside first and removed after the rename; it may hold files with `keep_suffixes` only (an older bundle),
    else the write is refused (nothing of the user's is removed). After the move every file is hashed at its place
    and the folder listed again (round 10). Any failure puts the older folder back and leaves no new folder. Returns
    the written paths. Raises PostRefused on any failure."""
    try:
        return _write_folder(Path(os.path.abspath(os.fspath(folder))), list(entries), check,
                             tuple(s.lower() for s in keep_suffixes), subdirs)
    except PostRefused as e:
        reason = str(e)
    except Exception as e:          # noqa: BLE001 - every error of a write is a refusal with its reason
        reason = "{}: {}".format(type(e).__name__, e)
    note = ""
    if os.path.isdir(os.fspath(folder)):
        note = "The older program folder {} is left as it was.".format(os.path.abspath(os.fspath(folder)))
    raise PostRefused("not posted: the program could not be saved ({}). {}".format(
        reason, note or "Nothing was written.")) from None


def _plain_path(n: str, subdirs: bool) -> bool:
    if subdirs:
        parts = n.split("/")
        return bool(n) and "\\" not in n and ":" not in n and not n.startswith("/") and \
            all(p and p not in (".", "..") for p in parts)
    return bool(n) and n == os.path.basename(n) and n not in (".", "..")


def _listing(root: Path) -> List[str]:
    """Every entry below `root` as a relative posix path, a folder with a trailing '/' (round 11: an empty folder
    planted after the hashing was not listed); a link, a junction or another kind of entry is listed as such so that
    it never matches a program file (_expected)."""
    out = []
    for p in root.rglob("*"):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink() or _is_link(p) or not (p.is_file() or p.is_dir()):
            out.append(rel + " (not a regular file)")
        elif p.is_dir():
            out.append(rel + "/")
        else:
            out.append(rel)
    return sorted(out)


def _expected(names: Sequence[str]) -> List[str]:
    """The listing (_listing) of a folder holding exactly `names`: the files and the folders above them."""
    dirs = {"/".join(n.split("/")[:k]) + "/" for n in names for k in range(1, len(n.split("/")))}
    return sorted(list(names) + list(dirs))


def _write_folder(folder: Path, entries, check, keep, subdirs: bool = False) -> List[str]:
    if not entries:
        raise PostRefused("no file to write")
    names = [str(n) for n, _ in entries]
    for n in names:
        if not _plain_path(n, subdirs):
            raise PostRefused("{!r} is not a plain file name inside the program folder".format(n))
    if len({n.lower() for n in names}) != len(names):
        raise PostRefused("two files of the program have the same name")
    base = folder.parent
    if not base.is_dir():
        raise PostRefused("the folder {} does not exist".format(base))
    if os.path.lexists(folder):
        if _is_link(folder):    # round 11: a symbolic link or a Windows junction is never replaced
            raise PostRefused("{} is a link or a junction, not a program folder".format(folder))
        if not folder.is_dir():
            raise PostRefused("{} is a file, not a program folder".format(folder))
        other = [p.name for p in (folder.rglob("*") if subdirs else folder.iterdir())
                 if (p.is_dir() and not subdirs) or (p.is_file() and p.suffix.lower() not in keep) or p.is_symlink()
                 or _is_link(p)]    # round 11: a junction inside (subfolder mode took it for a folder)
        if other:
            raise PostRefused("the folder {} holds other files ({}): choose another folder".format(
                folder, ", ".join(sorted(other)[:5])))
    data = [file_bytes(d) for _, d in entries]
    tmp: Optional[Path] = None
    moved_old = False
    placed = False
    try:
        tmp = Path(tempfile.mkdtemp(prefix=".lithocam_write_", dir=str(base)))
        new = tmp / "bundle"
        os.mkdir(new)
        for n, b in zip(names, data):
            (new / n).parent.mkdir(parents=True, exist_ok=True)
            _put(new / n, b)
        back = {n: _get(new / n) for n in names}
        found = _listing(new)
        if found != _expected(names):
            raise PostRefused("the staged folder holds {} instead of {}".format(found, _expected(names)))
        for n, b in zip(names, data):
            if back[n] != b:
                raise PostRefused("{} reads back different from the program ({} of {} bytes)".format(
                    n, len(back[n]), len(b)))
        why = "; ".join(w for w in (byte_check(n, back[n]) for n in names) if w)
        if why:
            raise PostRefused("read-back FAIL: {}".format(why))
        why = check(back) if check is not None else ""
        if why:
            raise PostRefused("read-back FAIL: {}".format(why))
        if os.path.lexists(folder):         # the older bundle goes aside first: a held file refuses here
            os.replace(folder, tmp / "old")
            moved_old = True
        os.replace(new, folder)
        placed = True
        _same_at_place([(str(folder / n), b) for n, b in zip(names, data)])
        found = _listing(folder)        # round 10: listed after the hashing (a file added before or meanwhile)
        if found != _expected(names):
            raise PostRefused("the program folder holds {} after the move instead of {}".format(found,
                                                                                         _expected(names)))
    except BaseException:
        if placed:
            shutil.rmtree(folder, ignore_errors=True)
            if os.path.lexists(folder):     # round 11: never claim a removal that did not happen
                left = "; the new folder {} could not be removed: delete it, it is not a checked program".format(
                    folder)
                if moved_old:
                    left += " (the older folder is in {})".format(tmp / "old")
                raise PostRefused("the program folder failed its check after the move" + left) from None
        if moved_old:
            try:
                os.replace(tmp / "old", folder)
            except OSError:
                raise PostRefused("the older program folder could not be put back; it is in {}".format(
                    tmp / "old")) from None
        _remove(tmp)
        raise
    _remove(tmp)
    return [str(folder / n) for n in names]


def _is_link(path) -> bool:
    """A symbolic link, or a reparse point such as a Windows directory junction."""
    p = os.fspath(path)
    if os.path.islink(p) or (hasattr(os.path, "isjunction") and os.path.isjunction(p)):
        return True
    attrs = getattr(os.lstat(p), "st_file_attributes", 0)
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _same_at_place(items: Sequence[Tuple[str, bytes]]) -> None:
    """Round 9 (TOCTOU): the bytes handed out are the bytes that passed. Each file is read again where it now
    stands, after the final move, and compared by SHA-256 with the bytes that passed the read-back; a file changed
    between the read-back and the move refuses (the caller undoes the move)."""
    import hashlib
    for t, data in items:
        try:
            st = os.lstat(t)    # round 10: a link (symbolic, or a hard link a later write would follow) refuses
        except FileNotFoundError:
            raise PostRefused("{} is missing after the move into place".format(t)) from None
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise PostRefused("{} is not a single regular file after the move ({} links{}); a write to another "
                              "name could change it".format(t, st.st_nlink,
                                                            ", a symbolic link" if stat.S_ISLNK(st.st_mode) else ""))
        got = _get(Path(t))
        if hashlib.sha256(got).digest() != hashlib.sha256(data).digest():
            raise PostRefused("{} changed between its read-back and the move into place ({} of {} bytes); the "
                              "bytes that passed are not the bytes at the path".format(t, len(got), len(data)))


def _undo(placed: List[str], aside: List[Tuple[Path, str]], made: List[str]) -> List[str]:
    """Take the new files out and put every older file back. Returns the targets whose older file stays aside."""
    for t in reversed(placed):
        try:
            os.remove(t)
        except OSError:
            pass
    kept = []
    for old, t in reversed(aside):
        try:
            os.replace(old, t)
        except OSError:
            kept.append(t)
    for d in reversed(made):
        try:
            os.rmdir(d)
        except OSError:
            pass
    return kept
