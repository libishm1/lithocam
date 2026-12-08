# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A debug bundle: one zip that lets an agent with only the public repo reproduce and inspect one planner failure.

    python -m lithocam.diagnostics bundle RUN_DIR|RESULT.lcr.npz|RECORD.json -o bundle.zip [--max-mb 20]
                                          [--allow-large] [--user NAME ...]

Inside the zip (every text redacted, diagnostics.redact):
  README.md            what failed (the explain summary), how to reproduce, what is not inside and why
  diagnostics.jsonl    the records (docs/diagnostics.schema.json)
  manifest.json        included files with size and sha256; excluded files with the reason; external inputs (files
                       the station names outside the run folder, e.g. the scan mesh) by name, size and sha256
  versions.json        lithocam version, git commit, python, numpy, platform
  run/...              the run folder's station (*.lcs.json, paths made relative), result headers (header.json per
                       result), the result files themselves (re-packed with a redacted header) when under the size
                       limit, the record JSON and JSONL files, feasmap and referee PNG/JSON

Only files inside the run folder go in. A file over the limit is left out and listed unless --allow-large. The
files the station names (the part or scan mesh, inside the run folder or outside it) are private inputs: they are
listed by name, size and sha256 and shipped only with --include-inputs (inside the run folder, under the limit).
The bundle is refused (ValueError) when a redacted text still names a local path, the user or the host."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from . import records as R
from .redact import Redactor

TEXT_EXT = (".json", ".jsonl", ".md", ".txt", ".csv", ".log")
DERIVED = ("feasmap", "referee", "diag", "record", "refusal", "ledger")
REPO = Path(__file__).resolve().parents[4]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(str(p), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _candidates(src: Path):
    """(run folder, files to consider, the inputs the records come from)."""
    if src.is_dir():
        run = src
        files = sorted(p for p in run.iterdir() if p.is_file())
        inputs = [p for p in files if p.name.endswith(".lcr.npz") or p.suffix == ".jsonl"
                  or (p.suffix == ".json" and not p.name.endswith(".lcs.json")
                      and any(k in p.name.lower() for k in ("record", "refusal", "ledger", "diag", "result")))]
    else:
        run = src.parent
        inputs = [src]
        files = [src] + sorted(p for p in run.iterdir() if p.is_file() and p != src and (
            p.name.endswith(".lcs.json") or any(k in p.name.lower() for k in ("feasmap", "referee"))))
    return run, files, inputs


def _strings(o, out: List[str]):
    if isinstance(o, str):
        out.append(o)
    elif isinstance(o, dict):
        for v in o.values():
            _strings(v, out)
    elif isinstance(o, list):
        for v in o:
            _strings(v, out)


def _relativise(o, run: Path, ext: Dict[str, dict]):
    """Station JSON with absolute paths made relative to the run folder; a path outside it becomes
    "external/<name>" and is listed in `ext` with its sha256 when the file is readable here."""
    if isinstance(o, dict):
        return {k: _relativise(v, run, ext) for k, v in o.items()}
    if isinstance(o, list):
        return [_relativise(v, run, ext) for v in o]
    if isinstance(o, str) and len(o) < 400 and (Path(o).is_absolute() or (len(o) > 2 and o[1] == ":")):
        p = Path(o)
        try:
            return p.resolve().relative_to(run.resolve()).as_posix()
        except (ValueError, OSError):
            pass
        name = p.name
        if name not in ext:
            row = {"name": name, "exists_here": p.is_file()}
            if p.is_file():
                row.update(bytes=p.stat().st_size, sha256=_sha(p))
            ext[name] = row
        return "external/" + name
    return o


def _repack_npz(p: Path, red: Redactor) -> bytes:
    import numpy as np
    with np.load(str(p), allow_pickle=False) as a:
        arrays = {k: a[k] for k in a.files}
    for k in ("header", "records"):
        if k in arrays:
            o = json.loads(bytes(np.asarray(arrays[k], dtype=np.uint8)).decode("utf-8"))
            arrays[k] = np.frombuffer(json.dumps(red.obj(o)).encode("utf-8"), dtype=np.uint8)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _rerun(stations: List[str], programs: List[str]) -> str:
    st = stations[0] if stations else "run/STATION.lcs.json"
    pr = programs[0] if programs else "PROGRAM"
    return ("# from the repo root, the bundle unpacked to ./bundle\n"
            "export PYTHONPATH=python/src      # PowerShell: $env:PYTHONPATH=\"python/src\"\n"
            "python skills/lithocam-check/scripts/lc_check.py station bundle/{} \"{}\"\n"
            "python -m lithocam.diagnostics explain bundle/diagnostics.jsonl").format(st, pr)


def build(src, out, max_mb: float = 20.0, allow_large: bool = False, users: Iterable[str] = (),
          include_inputs: bool = False) -> dict:
    """Write the bundle of run folder or record `src` to `out`; returns the manifest. `include_inputs`: ship the
    files the station names inside the run folder (under the size limit); without it they are listed by hash."""
    src, out = Path(src), Path(out)
    run, files, inputs = _candidates(src)
    red = Redactor(run_dir=str(run), repo=str(REPO), users=users)
    limit = int(max_mb * 1024 * 1024)
    ver = R.versions()
    ver["gpu"] = _gpu_versions()
    recs, included, excluded, ext = [], [], [], {}
    blobs: Dict[str, bytes] = {}
    stations, programs = [], []
    for p in inputs:
        try:
            recs += R.from_any(p)
            h = R.load_header(p)
            if h and h.get("program"):
                programs.append(str(h["program"]))
        except Exception as ex:  # noqa: BLE001 - an input that cannot be read is listed, not fatal
            excluded.append({"name": red.text(p.name), "reason": "not readable as a record: " +
                             red.text(type(ex).__name__ + ": " + str(ex))[:200]})
    # the files a station names inside the run folder (the part mesh, a tool library, ...): inputs, shipped only
    # with include_inputs (a scan of the owner's stone is private), else referenced by hash
    st_inputs = set()
    for p in files:
        if p.name.endswith(".lcs.json"):
            names: List[str] = []
            _strings(json.loads(p.read_text(encoding="utf-8")), names)
            for s in names:
                if s and len(s) < 400 and not Path(s).is_absolute() and (run / s).is_file():
                    st_inputs.add((run / s).resolve())
    files = files + sorted(q for q in st_inputs if q not in {f.resolve() for f in files})
    for p in files:
        name, size = red.text(p.name), p.stat().st_size
        arc = "run/" + name
        if p.resolve() in st_inputs:
            if include_inputs and (size <= limit or allow_large):
                blobs[arc] = p.read_bytes()
                continue
            ext[name] = {"name": name, "exists_here": True, "bytes": size, "sha256": _sha(p), "in_run": True}
            excluded.append({"name": name, "bytes": size, "reason": "an input the station names (--include-inputs "
                             "to ship it{})".format("" if size <= limit else "; over the size limit")})
            continue
        if p.name.endswith(".lcs.json"):
            st = json.loads(p.read_text(encoding="utf-8"))
            data = json.dumps(red.obj(_relativise(st, run, ext)), indent=1).encode("utf-8")
            stations.append(arc)
        elif p.name.endswith(".lcr.npz"):
            h = R.load_header(p)
            blobs["run/" + name[:-len(".lcr.npz")] + ".header.json"] = json.dumps(red.obj(h), indent=1).encode()
            if size > limit and not allow_large:
                excluded.append({"name": name, "bytes": size, "sha256": _sha(p),
                                 "reason": "over the size limit ({:g} MB; --allow-large to include)".format(max_mb)})
                continue
            data = _repack_npz(p, red)
        elif p.suffix.lower() in TEXT_EXT:
            if size > limit and not allow_large:
                excluded.append({"name": name, "bytes": size, "sha256": _sha(p),
                                 "reason": "over the size limit ({:g} MB)".format(max_mb)})
                continue
            data = red.text(p.read_text(encoding="utf-8", errors="replace")).encode("utf-8")
        elif p.suffix.lower() == ".png" and any(k in p.name.lower() for k in DERIVED):
            if size > limit and not allow_large:
                excluded.append({"name": name, "bytes": size, "sha256": _sha(p),
                                 "reason": "over the size limit ({:g} MB)".format(max_mb)})
                continue
            data = p.read_bytes()
        else:
            excluded.append({"name": name, "bytes": size, "sha256": _sha(p) if size <= 4 * limit else None,
                             "reason": "not a station, result, record or derived artefact (meshes, scans and "
                                       "other inputs are referenced by hash, not shipped)"})
            continue
        blobs[arc] = data
    recs = [red.obj(r) for r in recs]
    for r in recs:
        r["versions"] = ver
    diag = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in recs).encode("utf-8")
    blobs["diagnostics.jsonl"] = diag
    blobs["versions.json"] = json.dumps(ver, indent=1).encode("utf-8")
    for arc, data in sorted(blobs.items()):
        included.append({"path": arc, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    from .explain import summary
    manifest = {"format": "lithocam.debug_bundle", "version": 1, "versions": ver, "included": included,
                "excluded": excluded, "external": sorted(ext.values(), key=lambda r: r["name"]),
                "records": len(recs), "rerun": _rerun(stations, programs)}
    manifest = red.obj(manifest)
    blobs["manifest.json"] = json.dumps(manifest, indent=1).encode("utf-8")
    blobs["README.md"] = red.text(_readme(manifest, summary(recs))).encode("utf-8")
    for arc, data in blobs.items():
        if arc.endswith(TEXT_EXT):
            bad = red.leaks(data.decode("utf-8", errors="replace"))
            if bad:
                raise ValueError("bundle refused: {} still names {} (first: {})".format(arc, len(bad), bad[0][:60]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(out), "w", zipfile.ZIP_DEFLATED) as z:
        for arc in sorted(blobs):
            z.writestr(arc, blobs[arc])
    return manifest


def _gpu_versions() -> dict:
    """The GPU block of the bundle (lithocam.gpu.devices, asked in a child process): the status line, the devices
    by name, architecture and memory, the chosen one, driver and toolkit. No uuid and no bus id (hardware ids)."""
    try:
        from ..gpu import devices as GD
        p = GD.probe(timeout=60.0)
        i = p.get("info") or {}
        keep = ("name", "arch", "sm_count", "total_memory", "free_memory", "ordinal")
        slim = lambda d: {k: d.get(k) for k in keep} if d else None  # noqa: E731
        return {"status": p.get("status"), "driver": i.get("driver"), "toolkit": i.get("toolkit"),
                "devices": [slim(d) for d in i.get("devices") or []], "chosen": slim(i.get("chosen")),
                "choice_reason": i.get("choice_reason"), "cpu_path_reason": i.get("cpu_path_reason"),
                "error": i.get("error")}
    except Exception as e:  # noqa: BLE001 - a bundle is never refused for the GPU block
        return {"status": "GPU: unknown ({})".format(e)}


def _readme(m: dict, summ: str) -> str:
    ext = m["external"]
    lines = ["# lithocam debug bundle", "",
             "lithocam {} at commit {}; python {}, numpy {}, {}.".format(
                 m["versions"].get("lithocam"), m["versions"].get("commit") or "(not a git checkout)",
                 m["versions"].get("python"), m["versions"].get("numpy"), m["versions"].get("platform")),
             (m["versions"].get("gpu") or {}).get("status") or "", "",
             "## What failed", "", "```text", summ.rstrip(), "```", "",
             "Codes: docs/ERRORS.md in the repo. Records: diagnostics.jsonl (docs/diagnostics.schema.json).", "",
             "## Reproduce", "", "1. Check out the commit above of the public lithocam repo; build or install the "
             "C++ core (bindings/README.md).",
             "2. Unpack this zip to `bundle/` in the repo root.",
             "3. Put the inputs below where the station names them: `bundle/run/<name>` for an input of the run "
             "folder, `bundle/run/external/<name>` for one outside it. Check each sha256 (`sha256sum`).",
             "4. Run:", "", "```text", m["rerun"], "```", "",
             "## What is not inside", ""]
    if ext:
        lines += ["Inputs the station names that are not in this zip (private data such as the part or scan mesh):",
                  ""]
        lines += ["- `{}` {}: {} bytes, sha256 {}{}".format(
            e["name"], "run/" + e["name"] if e.get("in_run") else "run/external/" + e["name"], e.get("bytes", "?"),
            e.get("sha256", "?"), "" if e.get("exists_here") else " (not found when bundled)") for e in ext]
        lines += ["", "Without them the plan cannot be run again. What still works: the records "
                      "(diagnostics.jsonl, explain), the result headers (run/*.header.json) and the result files "
                      "(run/*.lcr.npz: joints, TCP, table angles, posted records, body gaps) for replay and reading."]
    else:
        lines += ["Every input the station names is inside this zip."]
    if m["excluded"]:
        lines += ["", "Left out of the zip:", ""]
        lines += ["- `{}`: {}".format(e["name"], e["reason"]) for e in m["excluded"]]
    lines += ["", "Every text was redacted: absolute local paths, the user and host names are replaced by `<abs>`, "
                  "`<home>`, `<repo>`, `<user>`, `<host>`; the run folder is `.`.", ""]
    return "\n".join(lines)
