# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Program bundle: a paged program written as one folder and read back whole (plan 2026-12-05, owner approved).

A KRL or RAPID program longer than the controller profile's limit is split by lithocam's writer (post._krl_files,
post._rapid_files) at exact stops into pages called in order from a wrapper (the main program). The bundle is:

  <folder>/<wrapper><ext>       the wrapper: KRL DEF <name>() calling <page>() in order; RAPID MODULE <name> whose
                                PROC main() calls <page>; in order (main-calls-pages: every module is loaded into the
                                task, no Load/StartLoad/UnLoad and no controller disk path; the calls are read back)
  <folder>/<page><ext>          one file per page, named after its routine (KRL) or module (RAPID: MODULE <part>_m
                                holding PROC <part>(), so a module and a routine never share a name)

Every file carries a header in the dialect's comment syntax, right after its DEF or MODULE line, and no other
LITHOCAM line (audit 2026-12-06: an added LITHOCAM line would be outside the page hash):

  ; LITHOCAM BUNDLE v1 pages=N plan=<plan key> inputs=<sha256 of the posted records> lithocam=<version>
  ; LITHOCAM LIMIT max_lines=<n> max_bytes=<n> source=<source>        (wrapper only: the limit and its source)
  ; LITHOCAM PAGE k/N <page> sha256=<sha256 of the page>              (wrapper: every page; a page: its own)

The SHA-256 of a page is over its bytes without its LITHOCAM header lines. The folder is written by
progwrite.write_folder (a writer-owned folder, read back, one rename, all or none) and `verify` reads it back from
disk: the files are exactly the wrapper and the pages of the header; every header agrees on the count, the plan key,
the inputs digest and the version; the LIMIT line states the limit and source posted at; each page hash matches;
the wrapper calls every page once in the header's order (names compared case-insensitively) and no call the writer
did not write; no page calls a page, the wrapper or main, or a name made at run time; every file ends with a line
end and is within the limit (lines counted as lines, not line ends); and the pages joined in the call order read back equal to the plan sample for sample
(program.readback_lines). Any difference refuses the post and no folder is left.

Page limits (owner rule: never a guessed number). No public KUKA or ABB controller document states a per-file line
limit (search 2026-12-06: only forum posts and blogs, which disagree). The limit is the controller profile's
(lithocam.controller): its suggestions are the documented values of the vendored Apache-2.0 robodk posts
(KUKA_KRC4.py MAX_LINES_X_PROG = 1400, KUKA_KRC2.py 2500, ABB_RAPID_IRC5.py 5000), each with its file and line in the
profile's source; a shop sets its own with its source. The LIMIT line states it. A profile limit without a source
refuses paging. URScript, G-code and plug-in posts are not paged here (see `paging_refusal`).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .. import post
from .program import PostRefused

FORMAT = "v1"
COMMENT = {"krl": ";", "rapid": "!"}
SUFFIXES = {"krl": (".src", ".dat"), "rapid": (".mod",)}
TAG = " LITHOCAM "
MAX_SOURCE = 200
_DEF = {"krl": re.compile(r"^\s*(?:GLOBAL\s+)?DEF\s+(\w+)\s*\("), "rapid": re.compile(r"^\s*MODULE\s+(\w+)")}
_CALL = {"krl": re.compile(r"^\s*(\w+)\s*\(\s*\)\s*(?:;.*)?$"), "rapid": re.compile(r"^\s*(\w+)\s*;\s*(?:!.*)?$")}


@dataclass
class Page:
    name: str
    file: str
    sha256: str
    lines: int
    bytes: int


@dataclass
class Bundle:
    """A bundle written and read back."""
    folder: str
    dialect: str
    wrapper: str                      # file name of the wrapper
    pages: List[Page]
    plan_key: str
    inputs: str
    version: str
    max_lines: Optional[int]
    max_bytes: Optional[int]
    source: str
    readback: List[str] = field(default_factory=list)

    def message(self) -> str:
        return "Posted: {} pages + wrapper in {}".format(len(self.pages), self.folder)

    def sheet(self) -> str:
        """Markdown section for the setup sheet: the pages and their checksums."""
        out = ["## Program pages", "",
               "{} pages + wrapper {} in {}. Limit: max_lines {}, max_bytes {} (source: {}). Plan key {}, "
               "inputs {}, lithocam {}.".format(len(self.pages), self.wrapper, self.folder, self.max_lines,
                                                self.max_bytes, self.source, self.plan_key, self.inputs,
                                                self.version), "",
               "| page | file | lines | bytes | SHA-256 |", "|---|---|---|---|---|"]
        out += ["| {} {} | {} | {} | {} | `{}` |".format(k, p.name, p.file, p.lines, p.bytes, p.sha256)
                for k, p in enumerate(self.pages, start=1)]
        return "\n".join(out) + "\n"


def paging_refusal(dialect: str) -> str:
    """"" when `dialect` is paged as a bundle, else why not."""
    if dialect in COMMENT:
        return ""
    return ("paging is refused for {}: lithocam pages only KRL and RAPID (its own writers, split at exact stops). The "
            "vendored plug-in posts page by a line count alone (KUKA_KRC4.py addline: a page breaks when nLines > "
            "MAX_LINES_X_PROG, so a page holds more lines than its stated limit) and are refused paged "
            "(posts_compat._paged_note)".format(dialect))


def inputs_digest(records: Sequence[post.Rec]) -> str:
    """SHA-256 of the posted records (kind and data, canonical JSON)."""
    def enc(v):
        if hasattr(v, "tolist"):
            return v.tolist()
        return str(v)
    blob = json.dumps([[r.kind, r.data] for r in records], sort_keys=True, default=enc, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _prefix(dialect: str) -> str:
    return COMMENT[dialect] + TAG


def page_sha(data: bytes, dialect: str) -> str:
    """SHA-256 of a file's bytes without its LITHOCAM header lines."""
    pre = _prefix(dialect).encode("ascii")
    return hashlib.sha256(b"".join(ln for ln in data.splitlines(keepends=True)
                                   if not ln.startswith(pre))).hexdigest()


def _eol(text: str) -> str:
    """The one line end of a writer's text (round 7: one kind per file; KRL and RAPID line ends are "unknown" in the
    public documents, so the writers' LF stays and CR LF input is kept as it is). Mixed or a bare CR: refused."""
    crlf = text.count("\r\n")
    if text.count("\r") != crlf or (crlf and text.count("\n") != crlf):
        raise PostRefused("not posted: a page has mixed line ends or a carriage return alone")
    return "\r\n" if crlf else "\n"


def _insert(text: str, head: List[str], dialect: str) -> str:
    """`text` with the header lines right after its DEF or MODULE line, in the text's own line end."""
    eol = _eol(text)
    lines = text.split(eol)
    at = next((k for k, ln in enumerate(lines) if _DEF[dialect].match(ln)), None)
    if at is None:
        raise PostRefused("not posted: a page has no {} line to put the bundle header after".format(
            "DEF" if dialect == "krl" else "MODULE"))
    return eol.join(lines[:at + 1] + head + lines[at + 1:])


# Calls (audit 2026-12-06, finding 2). KRL: a statement `name(...)` that is not a keyword. RAPID: the first word of
# every statement inside a PROC (an instruction is a procedure call), and late binding (%"..."% or CallByVar) as
# "%late". Names compare case-insensitively (KRL and RAPID identifiers are not case-sensitive).
_KRL_CALL = re.compile(r"^\s*(\w+)\s*\(")
_KRL_NOT_CALL = {"DEF", "GLOBAL", "DEFFCT", "DEFDAT", "EXT", "EXTFCT", "DECL", "IF", "WHILE", "UNTIL", "SWITCH",
                 "CASE", "ELSE", "RETURN", "REPEAT", "FOR", "LOOP", "WAIT", "TRIGGER", "INTERRUPT", "ANIN", "ANOUT",
                 "PTP", "LIN", "CIRC", "HALT", "END"}
_RAPID_PROC = re.compile(r"^\s*(?:LOCAL\s+)?PROC\s+(\w+)\s*\(", re.I)
LATE = "%late"


def entry(text: str, dialect: str) -> str:
    """The routine a page runs when called: KRL its DEF name, RAPID its (first) PROC name; "" if none."""
    if dialect == "rapid":
        m = next((_RAPID_PROC.match(ln) for ln in text.splitlines() if _RAPID_PROC.match(ln)), None)
        return m.group(1) if m else ""
    return post.program_name(text, dialect)


def calls(text: str, dialect: str) -> List[str]:
    """The called names (lower case) of a program text, in order (see the note above)."""
    out: List[str] = []
    if dialect == "krl":
        for ln in text.splitlines():
            m = _KRL_CALL.match(ln.split(";", 1)[0])
            if m and m.group(1).upper() not in _KRL_NOT_CALL:
                out.append(m.group(1).lower())
        return out
    inside = False
    for ln in text.splitlines():
        s = ln.split("!", 1)[0].strip()
        if not s:
            continue
        if _RAPID_PROC.match(s):
            inside = True
            continue
        if s.upper().startswith("ENDPROC"):
            inside = False
            continue
        if not inside:
            continue
        if "%" in s or "CALLBYVAR" in s.upper():
            out.append(LATE)
            continue
        m = re.match(r"(\w+)", s)
        if m:
            out.append(m.group(1).lower())
    return out


def _ascii(s: str) -> str:
    s = post.ascii_text(str(s)).replace("\n", " ").strip()
    return s if len(s) <= MAX_SOURCE else s[:MAX_SOURCE - 3] + "..."


def build(files: Sequence[str], dialect: str, plan_key: str, inputs: str, version: str,
          max_lines: Optional[int], max_bytes: Optional[int], source: str) -> List[Tuple[str, str]]:
    """(file name, text) of a bundle from the writer's files (wrapper first, then the pages in call order)."""
    if paging_refusal(dialect):
        raise PostRefused("not posted: " + paging_refusal(dialect))
    if len(files) < 2:
        raise PostRefused("not posted: a bundle needs a wrapper and at least one page")
    if source_refusal(dialect, max_lines, max_bytes, source):
        raise PostRefused(source_refusal(dialect, max_lines, max_bytes, source))
    pre = _prefix(dialect)
    ext = post.EXTENSIONS[dialect]
    names = [post.program_name(t, dialect) for t in files]
    if not all(names):
        raise PostRefused("not posted: a file of the split program names no routine or module")
    for t in files:
        if not t.isascii():
            raise PostRefused("not posted: a page is not ASCII")
        if any(ln.startswith(pre) for ln in t.split("\n")):
            raise PostRefused("not posted: a program line starts with the bundle header mark '{}'".format(pre))
    n = len(files) - 1
    shas = [page_sha(t.encode("ascii"), dialect) for t in files[1:]]
    top = "{}BUNDLE {} pages={} plan={} inputs={} lithocam={}".format(pre, FORMAT, n, plan_key, inputs, version)
    lim = limit_line(dialect, max_lines, max_bytes, source)
    plines = ["{}PAGE {}/{} {} sha256={}".format(pre, k, n, nm, s)
              for k, (nm, s) in enumerate(zip(names[1:], shas), start=1)]
    out = [(names[0] + ext, _insert(files[0], [top, lim] + plines, dialect))]
    for k, (nm, t) in enumerate(zip(names[1:], files[1:])):
        out.append((nm + ext, _insert(t, [top, plines[k]], dialect)))
    return out


def source_refusal(dialect: str, max_lines: Optional[int], max_bytes: Optional[int], source: str) -> str:
    """"" when a program of `dialect` may page at this limit (a paged dialect, a limit with a source), else the
    refusal. Used by build and by Session.post with or without a path (audit 2026-12-06: a KR C5 station paged into
    7 files without a source when no path was given)."""
    if paging_refusal(dialect):
        return "not posted: " + paging_refusal(dialect)
    if not str(source).strip():
        return ("not posted: paging refused for {}: the page limit (max_lines {}, max_bytes {}) has no source. Enter "
                "the source of the limit in the controller profile (Station, Controller), or cite it for this post "
                "(option limit_source)".format(dialect.upper(), max_lines, max_bytes))
    return source_form_refusal(source, dialect, max_lines, max_bytes)


# Round 8 (audit paged_round7_audit.md: build(source="x") and set_controller(source="x") paged): a source that
# reaches build is a shipped controller profile source (controller_profiles.json), a user citation in the form
# limit_source prints, or the caller's smaller limit within one of those. Anything else refuses.
_USER_CITED = re.compile(r"USER-CITED PAGE LIMIT: (.+), verify on the controller")
_WITHIN = re.compile(r"given by the (?:caller for this post|controller profile), within the (?:controller profile's|shipped) "
                     r"max_lines \S+ max_bytes \S+ \(source: (.+)\)")


def _shipped_sources() -> Dict[str, List[Tuple[str, Optional[int], Optional[int]]]]:
    """{shipped source: [(dialect, max_lines, max_bytes)]} of controller_profiles.json (round 9: a shipped source
    holds only for its own dialect and limit)."""
    from .. import controller
    t = controller.table()
    out: Dict[str, List[Tuple[str, Optional[int], Optional[int]]]] = {}
    rows = [("krl", r) for r in (t.get("kuka_generations") or {}).values()]
    rows += [(str(r.get("dialect", "")), r) for r in (t.get("robots") or {}).values()]
    for d, r in rows:
        s = str(r.get("source") or "").strip()
        if s:
            out.setdefault(s, []).append((d, r.get("max_lines"), r.get("max_bytes")))
    return out


def source_form_refusal(source: str, dialect: str = "", max_lines: Optional[int] = None,
                        max_bytes: Optional[int] = None) -> str:
    """"" when `source` is a shipped profile source for this dialect and limit (or the caller's smaller limit within
    it), or a user citation (see above), else the refusal."""
    s = str(source).strip()
    pml, pmb = max_lines, max_bytes
    m = _WITHIN.fullmatch(s)
    while m:                                   # "within" another limit and its source, possibly nested
        lim = re.match(r"given by the (?:caller for this post|controller profile), within the (?:controller "
                       r"profile's|shipped) max_lines (\S+) max_bytes (\S+)", s)
        oml, omb = (None if v == "None" else int(v) for v in lim.groups())
        if (pml is not None and (oml is None or pml > oml)) or (pmb is not None and (omb is None or pmb > omb)):
            return "not posted: the page limit (max_lines {}, max_bytes {}) is above the limit its source cites ({}, " \
                   "{})".format(pml, pmb, oml, omb)
        s, pml, pmb = m.group(1), oml, omb
        m = _WITHIN.fullmatch(s)
    shipped = _shipped_sources()
    if s in shipped:
        if not dialect or any(d == dialect and ml == pml and mb == pmb for d, ml, mb in shipped[s]):
            return ""
        return ("not posted: the page limit source {!r} is the shipped source of another dialect or limit ({}), not "
                "of {} max_lines {} max_bytes {}".format(s, shipped[s], dialect.upper(), pml, pmb))
    m = _USER_CITED.fullmatch(s)
    try:
        citation(m.group(1) if m else s)
    except PostRefused as e:
        return "{} (page limit source {!r}: a shipped controller profile source or a citation)".format(e, source)
    return "" if m else ("not posted: the page limit source {!r} is a citation but not marked USER-CITED PAGE LIMIT "
                         "(use limit_source or the controller profile)".format(source))


def limit_line(dialect: str, max_lines: Optional[int], max_bytes: Optional[int], source: str) -> str:
    """The wrapper's LIMIT header line: the limit the pages were cut at and its cited source."""
    return "{}LIMIT max_lines={} max_bytes={} source={}".format(_prefix(dialect), max_lines, max_bytes,
                                                                _ascii(source))


def page_calls(files: Sequence[str], dialect: str) -> Dict[str, List[str]]:
    """{page name (lower case): its calls} as the writer wrote them (ledger PP-03: every call of every page is
    accounted for; the read-back refuses a page whose calls differ)."""
    return {post.program_name(t, dialect).lower(): calls(t, dialect) for t in files[1:]}


def other_calls(files: Sequence[str], dialect: str) -> List[str]:
    """The calls of the writer's wrapper that are not page calls (KRL BAS, ...): the read-back allows exactly these."""
    pages = {entry(t, dialect).lower() for t in files[1:]}
    return [c for c in calls(files[0], dialect) if c not in pages]


def _fields(line: str) -> Dict[str, str]:
    return dict(w.split("=", 1) for w in line.split() if "=" in w)


def _header(lines: List[str], dialect: str, n_head: int, what: str, fail) -> int:
    """Index of the DEF or MODULE line; the LITHOCAM lines must be exactly the n_head lines right after it."""
    pre = _prefix(dialect)
    at = next((k for k, ln in enumerate(lines) if _DEF[dialect].match(ln)), None)
    if at is None:
        fail("{} has no {} line".format(what, "DEF" if dialect == "krl" else "MODULE"))
    marked = [k for k, ln in enumerate(lines) if ln.startswith(pre)]
    if marked != list(range(at + 1, at + 1 + n_head)):
        fail("{}: its LITHOCAM lines are not exactly the {} header lines after its {} line (a line added, moved or "
             "removed)".format(what, n_head, "DEF" if dialect == "krl" else "MODULE"))
    return at


def verify(found: Dict[str, bytes], dialect: str, wrapper: str, plan_key: str, inputs: str, version: str,
           max_lines: Optional[int], max_bytes: Optional[int],
           motion_check: Callable[[str], Sequence[str]], source: str = "",
           wrapper_other_calls: Sequence[str] = (),
           expected_page_calls: Optional[Dict[str, List[str]]] = None,
           writer_files: Optional[Dict[str, str]] = None) -> Tuple[List[Page], List[str]]:
    """Read back a bundle ({file name: bytes} of the folder). Returns (pages, read-back PASS lines); raises
    PostRefused naming the first difference. `source`: the cited source the LIMIT line must state.
    `wrapper_other_calls`: the wrapper's calls that are not page calls, as the writer wrote them (other_calls).
    `motion_check` gets the wrapper and the pages joined in call order and raises PostRefused on a difference with
    the plan (program.readback_lines)."""
    def fail(why):
        raise PostRefused("not posted: bundle read-back FAIL: " + why)
    pre = _prefix(dialect)
    if wrapper not in found:
        fail("the wrapper {} is missing".format(wrapper))
    text = {}
    for nm, b in found.items():
        try:
            text[nm] = b.decode("ascii")
        except UnicodeDecodeError:
            fail("{} is not ASCII".format(nm))
        if not b.endswith(b"\n"):
            fail("{} does not end with a line end".format(nm))
    wl = text[wrapper].splitlines()
    tops = [ln for ln in wl if ln.startswith(pre + "BUNDLE ")]
    if len(tops) != 1:
        fail("the wrapper has {} BUNDLE lines, not 1".format(len(tops)))
    top = tops[0]
    f = _fields(top)
    if top[len(pre):].split()[1:2] != [FORMAT]:
        fail("the wrapper's bundle format is not {}".format(FORMAT))
    for k, v in (("plan", plan_key), ("inputs", inputs), ("lithocam", version)):
        if f.get(k) != v:
            fail("the wrapper's {} is {!r}, expected {!r}".format(k, f.get(k), v))
    try:
        n = int(f.get("pages", ""))
    except ValueError:
        fail("the wrapper's page count is not a number")
    plines = [ln for ln in wl if ln.startswith(pre + "PAGE ")]
    if len(plines) != n:
        fail("the wrapper's header says pages={} and lists {} pages".format(n, len(plines)))
    at = _header(wl, dialect, n + 2, "the wrapper", fail)
    if wl[at + 1] != top:
        fail("the wrapper's first header line is not its BUNDLE line")
    if wl[at + 2] != limit_line(dialect, max_lines, max_bytes, source):
        fail("the wrapper's LIMIT line {!r} is not the limit and source posted at ({!r})".format(
            wl[at + 2], limit_line(dialect, max_lines, max_bytes, source)))
    order, shas = [], []
    for k, ln in enumerate(plines, start=1):
        w = ln[len(pre):].split()
        if len(w) != 4 or w[1] != "{}/{}".format(k, n) or not w[3].startswith("sha256="):
            fail("the wrapper's page line {} is not 'PAGE {}/{} <name> sha256=<hex>'".format(k, k, n))
        order.append(w[2])
        shas.append(w[3][7:])
    if len({o.lower() for o in order}) != n:
        fail("the wrapper lists a page twice")
    ext = post.EXTENSIONS[dialect]
    expect = {wrapper} | {nm + ext for nm in order}
    missing = sorted(expect - set(found))
    extra = sorted(set(found) - expect)
    if missing:
        fail("page file(s) {} missing".format(", ".join(missing)))
    if extra:
        fail("file(s) {} in the folder are not pages of the wrapper".format(", ".join(extra)))
    # each page: its name, its own header, its hash, then its routine (the call target)
    entries = []
    for k, nm in enumerate(order):
        fn = nm + ext
        pl = text[fn].splitlines()
        if post.program_name(text[fn], dialect) != nm:
            fail("{} defines {!r}, not {}".format(fn, post.program_name(text[fn], dialect), nm))
        pat = _header(pl, dialect, 2, fn, fail)
        if pl[pat + 1] != top:
            fail("{}: its BUNDLE line differs from the wrapper's (page count, plan key, inputs or version)".format(fn))
        if pl[pat + 2] != plines[k]:
            fail("{}: its PAGE line {!r} differs from the wrapper's {!r}".format(fn, pl[pat + 2], plines[k]))
        got = page_sha(found[fn], dialect)
        if got != shas[k]:
            fail("{}: SHA-256 {} differs from the header's {} (the page was changed)".format(fn, got, shas[k]))
        e = entry(text[fn], dialect)
        if not e:
            fail("{} has no routine to call".format(fn))
        entries.append(e.lower())
    if len(set(entries)) != n:
        fail("two pages have the same routine")
    # the wrapper calls each page once, in the header's order, and nothing else than the writer wrote
    wcalls = calls(text[wrapper], dialect)
    page_calls = [c for c in wcalls if c in entries]
    if page_calls != entries:
        fail("the wrapper calls the pages {} and its header lists {}".format(page_calls, entries))
    others = [c for c in wcalls if c not in entries]
    if others != [c.lower() for c in wrapper_other_calls]:
        fail("the wrapper makes calls {} that the writer did not write ({})".format(others, list(wrapper_other_calls)))
    # no page calls a page, the wrapper or main, and no page calls by a name made at run time
    banned = set(entries) | {o.lower() for o in order} | {wrapper[:-len(ext)].lower(), "main",
                                                          entry(text[wrapper], dialect).lower()}
    for nm in order:
        got_calls = calls(text[nm + ext], dialect)
        bad = [c for c in got_calls if c in banned or c == LATE]
        if bad:
            fail("{} calls {} (a page, the wrapper or a run-time name): each page runs once, from the wrapper".format(
                nm + ext, bad))
        # PP-03: every call of the page is one the writer wrote, in its order (an unknown call refuses)
        want_calls = (expected_page_calls or {}).get(nm.lower())
        if want_calls is None or got_calls != want_calls:
            extra_c = [c for c in got_calls if c not in (want_calls or [])]
            fail("{}: its calls are not the writer's ({}{})".format(
                nm + ext, "unexpected {}".format(extra_c) if extra_c else "changed or reordered",
                "" if want_calls is not None else "; no page of that name was written"))
    pages = []
    for nm in [wrapper] + [o + ext for o in order]:
        nl, nb = len(found[nm].splitlines()), len(found[nm])
        if max_lines is not None and nl > max_lines:
            fail("{} has {} lines, more than max_lines {}".format(nm, nl, max_lines))
        if max_bytes is not None and nb > max_bytes:
            fail("{} has {} bytes, more than max_bytes {}".format(nm, nb, max_bytes))
        if nm != wrapper:
            pages.append(Page(nm[:-len(ext)], nm, page_sha(found[nm], dialect), nl, nb))
    # round 9 (owner rule): the plan's header comment block (banners, PLACEHOLDER, payload and WARNING lines) is on
    # the wrapper and on every page; a file that lacks one of its lines refuses
    hdr = post.header_block((writer_files or {}).get(wrapper, text[wrapper]), dialect)
    for nm in [wrapper] + [o + ext for o in order]:
        have = set(post.header_block(text[nm], dialect))
        miss = [h for h in hdr if h not in have]
        if miss:
            fail("{} lacks the plan's header line {!r} (the wrapper and every page carry the whole header comment "
                 "block)".format(nm, miss[0]))
    # the alpha banner (owner decision 2026-12-07) in the header block of the wrapper and of every page
    for nm in [wrapper] + [o + ext for o in order]:
        if not post.carries_alpha(text[nm]):
            fail("{} lacks the alpha banner in its header block ({!r})".format(nm, post.ALPHA_BANNER))
    joined = text[wrapper] + "".join(text[o + ext] for o in order)
    lines = list(motion_check(joined))              # the motions against the plan, sample for sample
    # then every statement of every file is accounted for: it is one the writer emitted for the plan's records
    # (motion, I/O, waits, assignments, calls, its own comments), in its order; anything else refuses (2026-12-06)
    if writer_files is None:
        fail("no writer text to account the statements against")
    for nm in [wrapper] + [o + ext for o in order]:
        if nm not in writer_files:
            fail("{} was not written by the writer".format(nm))
        why = _unaccounted(text[nm], writer_files[nm], dialect)
        if why:
            fail("{} {}".format(nm, why))
    return pages, ["bundle: PASS ({} pages + wrapper, headers, LIMIT, SHA-256, calls, every statement the "
                   "writer's)".format(n)] + lines


def statements(text: str, dialect: str) -> List[Tuple[int, str]]:
    """(line number, statement) of every non-blank line that is not a LITHOCAM header line: motions, I/O, waits,
    assignments, calls, declarations and comments alike."""
    pre = _prefix(dialect)
    return [(k, ln.strip()) for k, ln in enumerate(text.splitlines(), start=1) if ln.strip() and
            not ln.startswith(pre)]


def _unaccounted(got_text: str, want_text: str, dialect: str) -> str:
    """"" when the file's statements are the writer's, in order; else the first difference, named."""
    got, want = statements(got_text, dialect), statements(want_text, dialect)
    for (k, g), w in zip(got, want):
        if g != w[1]:
            return "line {}: {!r} is not the writer's statement {!r} for the plan's records".format(k, g, w[1])
    if len(got) > len(want):
        k, g = got[len(want)]
        return "line {}: {!r} was not emitted by the writer for the plan's records".format(k, g)
    if len(got) < len(want):
        return "lacks the writer's statement {!r}".format(want[len(got)][1])
    return ""


def write(folder, files: Sequence[str], dialect: str, plan_key: str, inputs: str, version: str,
          max_lines: Optional[int], max_bytes: Optional[int], source: str,
          motion_check: Callable[[str], Sequence[str]], name: str = "",
          _plant: Optional[Callable[[List[Tuple[str, str]]], List[Tuple[str, str]]]] = None) -> Bundle:
    """Build the bundle of the writer's files and write it as `folder`, all or none, read back from disk (verify).
    `_plant`: tests only, changes the entries after build (a planted fault). Raises PostRefused."""
    from . import progwrite
    entries = build(files, dialect, plan_key, inputs, version, max_lines, max_bytes, source)
    wrapper = entries[0][0]
    others = other_calls(files, dialect)          # from the writer's own files, before any planted fault
    expected = page_calls(files, dialect)
    emitted = {post.program_name(t, dialect) + post.EXTENSIONS[dialect]: t for t in files}   # the writer's texts
    if _plant is not None:
        entries = _plant(list(entries))
    done: Dict[str, object] = {}

    def check(back: Dict[str, bytes]) -> str:
        try:
            done["pages"], done["readback"] = verify(back, dialect, wrapper, plan_key, inputs, version, max_lines,
                                                     max_bytes, motion_check, source, others, expected,
                                                     emitted)
        except PostRefused as e:
            return str(e).replace("not posted: ", "", 1)
        return ""
    progwrite.write_folder(folder, entries, name, check, keep_suffixes=SUFFIXES[dialect])
    return Bundle(str(Path(folder)), dialect, wrapper, list(done["pages"]), plan_key, inputs, version, max_lines,
                  max_bytes, _ascii(source), list(done["readback"]))


def post_bundle(station, robot, records: Sequence[post.Rec], posted, dialect: str, folder, plan_key: str,
                options: Optional[Dict[str, object]] = None, unreachable_ok: int = 0, name: str = "",
                _plant=None, files: Optional[Sequence[str]] = None) -> Bundle:
    """Write a split program (program.write_checked's Posted of `records`, posted with bundle_header) as a bundle
    folder and read it back whole against the plan. `files`: the texts to write when they differ from posted.files
    (export_simulation's banner lines). Raises PostRefused."""
    from .. import __version__
    from . import program
    ml, mb, src = limit_source(station, dialect, dict(options or {}))

    wfiles = list(files) if files is not None else list(posted.files)
    pages = [entry(t, dialect) for t in wfiles[1:]] + [post.program_name(wfiles[0], dialect)]   # round 9: the only
    #                                                                     routines the joined text may define

    def motion_check(text: str) -> List[str]:
        return program.readback_lines(robot, list(records), text, dialect, getattr(posted, "base_frame", None),
                                      unreachable_ok, getattr(posted, "io", None),
                                      getattr(posted, "gripper_call", None),
                                      getattr(posted, "speed", None) or program.readback_speed(
                                          station, robot if robot is not None else program.load_robot(station.robot),
                                          dialect), pages=pages, opts=getattr(posted, "options", None))
    texts = with_file_banners(wfiles, dialect, station, records)
    return write(folder, texts, dialect, plan_key, inputs_digest(records), __version__, ml, mb, src, motion_check,
                 name, _plant)


def with_file_banners(files: List[str], dialect: str, station, records=None) -> List[str]:
    """Every file of the bundle (the wrapper the operator starts and each page) with the cell setup's banner lines on
    top (cell_setup.file_banners: STARTER VALUES, EXAMPLE VALUES; audit 2026-12-06 round 2: only the first page had
    them), after a SIMULATION ONLY line a file already starts with. The writer kept room for them
    (program.write_checked: extra_lines_per_file). The read-back accounts for them as the texts written."""
    from . import cell_setup
    lines = cell_setup.file_banners(station, records)
    if not lines:
        return list(files)
    pre = COMMENT[dialect] + " "
    out = []
    for f in files:
        eol = _eol(f)
        first, sep, rest = f.partition(eol)
        own_sim = first.startswith(pre + "SIMULATION ONLY") and sep
        # a file that starts with its own SIMULATION ONLY line (export_simulation) keeps it; else every file gets ours
        head = "".join(pre + post.ascii_text(b) + eol for b in lines
                       if not (own_sim and b == cell_setup.SIM_FILE_BANNER))
        if own_sim:
            out.append(first + sep + head + rest)
        else:
            out.append(head + f)
    return out


def dry_run_bundle(station, robot, d, folder) -> Bundle:
    """The dry run package (studio.dryrun.DryRun, always paged) as a bundle folder. Its records are rebuilt
    (dryrun.records is deterministic) for the read-back; the plan key is "dryrun-" and 40 hex of the SHA-256 of the
    profile signature (the package has no plan of a station program)."""
    from . import dryrun
    recs = dryrun.records(station, robot, d.moves)
    key = "dryrun-" + hashlib.sha256(str(d.signature).encode("utf-8")).hexdigest()[:40]

    class _Files:
        files, base_frame = list(d.files), None
    return post_bundle(station, robot, recs, _Files, d.dialect, folder, key, {}, 0, d.name)


def paged_refusal(dialect: str, n_files: int) -> str:
    """The refusal of a paged program asked for without its bundle (owner decision 2026-12-06: one program folder)."""
    return ("not posted: the {} program pages into a wrapper and {} pages; a paged program is written only as one "
            "program folder (bundle=True, the default), never as loose files".format(dialect.upper(), n_files - 1))


# A caller's page limit source (option limit_source) is a citation, not any text (round 7, audit
# paged_round6_audit.md finding 5: limit_source="x" paged KR C5). The rule: a document (its title or id) and a place
# in it, "<document>, <section|page|chapter|table|figure|line> <locator>", or the mapping {"document": ..., one of
# those keys: ...}. The document has at least 8 characters with 3 letters and is two words or more, or one id that
# mixes letters and digits (3HAC050947-001); the locator starts with a letter or digit and holds a digit; printable
# ASCII on one line, at most CITATION_MAX characters. lithocam cannot check the document: the bundle header prints
# "USER-CITED PAGE LIMIT: <citation>, verify on the controller".
CITATION_PLACES = ("section", "page", "chapter", "table", "figure", "line")
CITATION_MAX = 120
_CITATION = re.compile(r"(?P<doc>.+?)\s*,\s*(?P<kind>" + "|".join(CITATION_PLACES) +
                       r")\s+(?P<at>[A-Za-z0-9][A-Za-z0-9.\-/]*)", re.I)


def citation(value) -> str:
    """The caller's limit_source as '<document>, <place> <locator>' (the rule above), or PostRefused stating it."""
    if isinstance(value, dict):
        places = [k for k in CITATION_PLACES if str(value.get(k) or "").strip()]
        doc = str(value.get("document") or "").strip()
        text = "{}, {} {}".format(doc, places[0], str(value[places[0]]).strip()) if len(places) == 1 else ""
    else:
        text = str(value).strip()
    m = _CITATION.fullmatch(text) if text.isascii() and text.isprintable() and len(text) <= CITATION_MAX else None
    doc = m.group("doc").strip() if m else ""
    words = doc.split()
    ok = m and len(doc) >= 8 and sum(c.isalpha() for c in doc) >= 3 and any(c.isdigit() for c in m.group("at")) \
        and (len(words) >= 2 or (any(c.isalpha() for c in doc) and any(c.isdigit() for c in doc)))
    if not ok:
        raise PostRefused(
            "not posted: limit_source {!r} is not a citation. Give the document and the place that states the page "
            "limit: '<document title or id>, <{}> <locator>' (e.g. 'Shop controller sheet rev B, page 2') or "
            "{{'document': ..., 'page': ...}}; the document at least 8 characters, two words or an id with letters "
            "and digits; the locator with a digit; one line of ASCII, at most {} characters".format(
                value, "|".join(CITATION_PLACES), CITATION_MAX))
    return "{}, {} {}".format(doc, m.group("kind").lower(), m.group("at"))


def limit_source(station, dialect: str, options: Dict[str, object]) -> Tuple[Optional[int], Optional[int], str]:
    """(max_lines, max_bytes, source) a post of the station pages at. Without caller limits: the controller profile
    and its source. A caller's max_lines or max_bytes (options) has a source only when (a) the caller cites one
    (option limit_source, a citation by the rule of `citation`, else PostRefused; the source is then "USER-CITED
    PAGE LIMIT: <citation>, verify on the controller"), or (b) each given value is at most the profile's value of the same kind and that profile
    value has a source: a smaller page also keeps the cited limit. Else the source is "" and build refuses paging
    (audit 2026-12-06: a KR C5 station, whose profile has no sourced limit, paged on a caller's max_lines)."""
    from .. import controller
    p = controller.of_station(station)
    pml = int(p["max_lines"]) if p.get("max_lines") else None
    pmb = int(p["max_bytes"]) if p.get("max_bytes") else None
    psrc = str(p.get("source") or "").strip()
    if psrc and psrc != str(p.get("suggestion_source") or "").strip():    # entered by the user (a citation, round 8)
        psrc = "USER-CITED PAGE LIMIT: {}, verify on the controller".format(psrc)
    elif psrc and (pml, pmb) != tuple(controller.shipped_limits(p)):
        # round 9: a profile limit below the shipped one keeps the shipped source, said as "within" it
        sml, smb = controller.shipped_limits(p)
        psrc = "given by the controller profile, within the shipped max_lines {} max_bytes {} (source: {})".format(
            sml, smb, psrc)
    if "max_lines" in options or "max_bytes" in options:
        ml = post.max_lines(dict(options), dialect) if "max_lines" in options else None
        mb = post.max_bytes(dict(options))
        if str(options.get("limit_source") or "").strip():
            return ml, mb, "USER-CITED PAGE LIMIT: {}, verify on the controller".format(
                citation(options["limit_source"]))
        within = psrc and (ml is not None or mb is not None) and \
            (ml is None or (pml is not None and ml <= pml)) and (mb is None or (pmb is not None and mb <= pmb))
        if within:
            return ml, mb, "given by the caller for this post, within the controller profile's max_lines {} " \
                           "max_bytes {} (source: {})".format(pml, pmb, psrc)
        return ml, mb, ""
    return pml, pmb, psrc
