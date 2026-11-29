# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Motif corpus fetch (lithocam.motifs): one member read out of a ZIP by byte ranges, inflated, checked (size, CRC-32,
SHA-256) and cached outside the repository. Offline: the archive is built here in memory; nothing is downloaded."""
import hashlib
import io
import zipfile

import pytest

from lithocam import motifs as M


def _archive(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            with z.open(name, "w", force_zip64=True) as f:
                f.write(data)
    return buf.getvalue()


def _ranges(blob, log):
    def get(a, b):
        out = blob[a:b + 1]
        log.append(len(out))
        return out
    return get


def test_member_by_ranges(tmp_path):
    import random
    rnd = random.Random(0)
    payload = bytes(rnd.getrandbits(8) for _ in range(100000)) + b"solid relief"
    other = bytes(rnd.getrandbits(8) for _ in range(300000))          # incompressible: its bytes would show
    blob = _archive({"site/readme.txt": b"x" * 1000, "site/relief.stl": payload, "site/other.stl": other})
    log = []
    got = M.extract_member(_ranges(blob, log), len(blob), "site/relief.stl", tmp_path / "r.stl", chunk=4096)
    assert (tmp_path / "r.stl").read_bytes() == payload
    assert got["sha256"] == hashlib.sha256(payload).hexdigest().upper()
    assert sum(log) < len(blob) - 200000           # the other member was not read (the 64 kB tail read aside)
    with pytest.raises(KeyError):
        M.extract_member(_ranges(blob, []), len(blob), "site/missing.stl", tmp_path / "m.stl")


def test_fetch_checks_the_catalogue_and_reuses_the_cache(tmp_path, monkeypatch):
    pytest.importorskip("numpy", reason="the cache folder comes from lithocam.statue, which needs numpy")
    payload = b"\x00" * 84 + b"relief" * 1000
    blob = _archive({"c/p.stl": payload})
    monkeypatch.setenv("LITHOCAM_DATA", str(tmp_path / "cache"))
    sha = hashlib.sha256(payload).hexdigest().upper()
    monkeypatch.setitem(M.CATALOG, "test_panel", {"zip": "c.zip", "member": "c/p.stl", "size": len(payload),
                                                  "crc32": None, "sha256": sha})
    log = []
    p = M.fetch("test_panel", _ranges(blob, log), len(blob))
    assert p.read_bytes() == payload and p.parent == tmp_path / "cache" / "motif_corpus"
    n = len(log)
    assert M.fetch("test_panel", _ranges(blob, log), len(blob)) == p and len(log) == n   # cached: no reads
    monkeypatch.setitem(M.CATALOG, "bad_panel", {"zip": "c.zip", "member": "c/p.stl", "size": len(payload),
                                                 "crc32": None, "sha256": "0" * 64})
    with pytest.raises(IOError, match="sha256"):
        M.fetch("bad_panel", _ranges(blob, []), len(blob))
    assert not (tmp_path / "cache" / "motif_corpus" / "bad_panel.stl").exists()


def test_catalogue_is_credited_and_checksummed():
    assert M.DOI == "10.5281/zenodo.19846595" and M.LICENSE == "CC BY 4.0" and "CC BY 4.0" in M.CREDIT
    for k, e in M.CATALOG.items():
        assert e["zip"].endswith(".zip") and e["member"].endswith(".stl")
        assert e["sha256"] and len(e["sha256"]) == 64 and e["crc32"] is not None, k
